# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Tests for USD curve-deformable (cable) import: topology, materials, masses, normals,
transforms, instancing, graph welding, and curve-to-curve junctions."""

import math
import unittest
import warnings

import numpy as np
import warp as wp

import newton
from newton import ShapeFlags
from newton.tests._usd_deformable_test_utils import (
    _add_cable_curve,
    _add_physics_attachment,
    _apply_deformable_body_api,
    _author_cable_rest_shape,
    _author_deformable_element_array,
    _author_newton_curve_damping,
    _bind_deformable_material,
    _deformable_stage,
    group_labels,
    group_range,
)
from newton.tests.unittest_utils import get_test_devices, requires
from newton.usd import SchemaResolverPhysx


@requires("pxr.Usd", "newton_usd_schemas")
class TestUSDDeformableCable(unittest.TestCase):
    """Curve-deformable (cable) parsing into capsule bodies joined by rod joints."""

    @staticmethod
    def _assert_matches_native_rod(native, native_bodies, builder, bodies):
        """Compare imported cable segment mass, inertia and inverse inertia with a native rod."""
        for attribute in ("body_mass", "body_inertia", "body_inv_inertia"):
            np.testing.assert_allclose(
                np.asarray(getattr(native, attribute))[native_bodies],
                np.asarray(getattr(builder, attribute))[bodies],
                rtol=1e-6,
                atol=1e-9,
            )

    @staticmethod
    def _author_attached_cable_pair(*, gap, stiffness=None, damping=None):
        """Two 4-point cables separated by ``gap`` in y with a point->point attachment
        (P0 of B onto P0 of A); returns the stage."""
        stage = _deformable_stage()
        pts_a = [(0.0, 0.0, 1.0), (0.1, 0.0, 1.0), (0.2, 0.0, 1.0), (0.3, 0.0, 1.0)]
        pts_b = [(0.0, gap, 1.0), (0.1, gap, 1.0), (0.2, gap, 1.0), (0.3, gap, 1.0)]
        _add_cable_curve(stage, "/World/CableA", pts_a)
        _add_cable_curve(stage, "/World/CableB", pts_b)
        _add_physics_attachment(
            stage,
            "/World/Junction",
            src0="/World/CableA",
            src1="/World/CableB",
            type0="point",
            type1="point",
            indices0=[0],
            indices1=[0],
            stiffness=stiffness,
            damping=damping,
        )
        return stage

    def test_cable_contact_material_matches_rigid_collider(self):
        """Apply the same resolved contact parameters to cables and rigid colliders."""
        from pxr import Sdf, UsdGeom, UsdPhysics, UsdShade

        expected_authored = {
            "mu": 0.35,
            "restitution": 0.2,
            "mu_torsional": 0.15,
            "mu_rolling": 0.08,
            "ke": 5000.0,
            "kd": 200.0,
            "kf": 800.0,
            "ka": 0.01,
        }
        defaults = {
            "mu": 0.73,
            "restitution": 0.41,
            "mu_torsional": 0.12,
            "mu_rolling": 0.04,
            "ke": 1234.0,
            "kd": 56.0,
            "kf": 789.0,
            "ka": 0.03,
        }
        for welded in (False, True):
            for mode in ("authored", "unauthored", "unbound"):
                with self.subTest(welded=welded, mode=mode):
                    if welded:
                        stage = self._author_attached_cable_pair(gap=0.0)
                        paths = ("/World/CableA", "/World/CableB")
                    else:
                        stage = _deformable_stage()
                        _add_cable_curve(stage, "/World/Cable", [(0, 0, 1), (0.1, 0, 1), (0.2, 0, 1)])
                        paths = ("/World/Cable",)
                    collider = UsdGeom.Cube.Define(stage, "/World/Collider").GetPrim()
                    UsdPhysics.CollisionAPI.Apply(collider)
                    if mode != "unbound":
                        attrs = (
                            {"dynamicFriction": 0.35, "staticFriction": 0.6, "restitution": 0.2}
                            if mode == "authored"
                            else {}
                        )
                        material = _bind_deformable_material(
                            stage, stage.GetPrimAtPath(paths[0]), "/World/Material", **attrs
                        )
                        for path in paths[1:]:
                            UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath(path)).Bind(
                                material, materialPurpose="physics"
                            )
                        UsdShade.MaterialBindingAPI.Apply(collider).Bind(material, materialPurpose="physics")
                        if mode == "authored":
                            material.GetPrim().ApplyAPI("NewtonMaterialAPI")
                            for name, value in {
                                "torsionalFriction": 0.15,
                                "rollingFriction": 0.08,
                                "contactStiffness": 5000.0,
                                "contactDamping": 200.0,
                                "contactFrictionGain": 800.0,
                                "contactAdhesion": 0.01,
                            }.items():
                                material.GetPrim().CreateAttribute(f"newton:{name}", Sdf.ValueTypeNames.Float).Set(
                                    value
                                )
                    builder = newton.ModelBuilder()
                    for name, value in defaults.items():
                        setattr(builder.default_shape_cfg, name, value)
                    result = builder.add_usd(stage)
                    rigid_shape = result["path_shape_map"]["/World/Collider"]
                    cable_shapes = [i for i in range(builder.shape_count) if i != rigid_shape]
                    self.assertEqual(len(cable_shapes), 6 if welded else 2)
                    for name, expected in expected_authored.items():
                        values = getattr(builder, f"shape_material_{name}")
                        if mode == "authored":
                            self.assertAlmostEqual(values[rigid_shape], expected)
                        elif mode == "unbound" or name not in ("mu", "restitution"):
                            self.assertAlmostEqual(values[rigid_shape], defaults[name])
                        for shape in cable_shapes:
                            self.assertAlmostEqual(values[shape], values[rigid_shape])
                    # Authored rolling friction selects the rolling friction mode on both.
                    modes = builder.shape_material_friction_mode
                    expected_mode = (
                        newton.ShapeFrictionMode.SLIDING_TORSIONAL_ROLLING if mode == "authored" else modes[rigid_shape]
                    )
                    self.assertEqual({modes[shape] for shape in (rigid_shape, *cable_shapes)}, {expected_mode})

    def test_welded_cable_contact_material_difference_warns(self):
        """Warn and use one representative contact material for welded capsules."""
        from pxr import Sdf

        stage = self._author_attached_cable_pair(gap=0.0)
        for suffix, friction in (("A", 0.15), ("B", 0.35)):
            material = _bind_deformable_material(
                stage, stage.GetPrimAtPath(f"/World/Cable{suffix}"), f"/World/Material{suffix}"
            )
            material.GetPrim().ApplyAPI("NewtonMaterialAPI")
            material.GetPrim().CreateAttribute("newton:rollingFriction", Sdf.ValueTypeNames.Float).Set(friction)
        builder = newton.ModelBuilder()
        with self.assertWarnsRegex(UserWarning, "differing .*contact properties"):
            builder.add_usd(stage)
        self.assertEqual(builder.shape_count, 6)
        for value in builder.shape_material_mu_rolling:
            self.assertAlmostEqual(value, 0.15)

    @staticmethod
    def _filtered(builder, body_a, body_b):
        s1, s2 = builder.body_shapes[body_a][0], builder.body_shapes[body_b][0]
        return (min(s1, s2), max(s1, s2)) in set(builder.shape_collision_filter_pairs)

    def test_welded_cable_relaxation_material(self):
        """Use the first welded curve's relaxation material and share it with a separate cable."""
        from pxr import Gf, Sdf, UsdShade

        stage = self._author_attached_cable_pair(gap=0.0)
        for suffix, ratio in (("A", 2.0), ("B", 3.0)):
            prim = stage.GetPrimAtPath(f"/World/Cable{suffix}")
            material = _bind_deformable_material(stage, prim, f"/World/Material{suffix}").GetPrim()
            material.AddAppliedSchema("NewtonVbdCurvesMaterialAPI")
            material.CreateAttribute("newton:vbd:rod:stretchRelaxationRatio", Sdf.ValueTypeNames.Float4).Set(
                Gf.Vec4f(ratio, 0, 0, 0)
            )
            material.CreateAttribute("newton:vbd:rod:relaxationTime", Sdf.ValueTypeNames.Float4).Set(
                Gf.Vec4f(0.5, 0, 0, 0)
            )
        single = _add_cable_curve(stage, "/World/Bundle/SingleCable", [(0, 2, 1), (0.1, 2, 1), (0.2, 2, 1)]).GetPrim()
        shared_material = UsdShade.Material.Get(stage, "/World/MaterialA")
        UsdShade.MaterialBindingAPI.Apply(single.GetParent()).Bind(shared_material, materialPurpose="physics")
        shared_material.GetPrim().CreateAttribute("newton:vbd:rod:bendRelaxationRatio", Sdf.ValueTypeNames.Float4).Set(
            Gf.Vec4f(4.0, 0, 0, 0), 1.0
        )
        builder = newton.ModelBuilder()
        newton.solvers.SolverVBD.register_custom_attributes(builder)
        with self.assertLogs("newton._src.utils.import_usd_deformable_cable", level="WARNING") as logs:
            result = builder.add_usd(stage, return_deformable_results=True)
        self.assertIn("differing rod material attributes", logs.output[0])
        for path, ratio in (("/World/CableA", 2.0), ("/World/CableB", 3.0), (str(single.GetPath()), 2.0)):
            material = result["path_cable_attrs"][path]["material"]
            self.assertEqual(material["vbd:rod:stretchRelaxationRatio"], (ratio, 0.0, 0.0, 0.0))
            self.assertNotIn("vbd:rod:bendRelaxationRatio", material)  # Time sample only.
        model = builder.finalize(device="cpu")
        single_joints = result["path_cable_map"][str(single.GetPath())][1]
        rods = model.joint_type.numpy() == newton.JointType.ROD
        self.assertTrue(single_joints)
        self.assertGreater(np.count_nonzero(rods), len(single_joints))
        np.testing.assert_array_equal(model.joint_rod_material.numpy()[rods], 0)
        np.testing.assert_array_equal(model.joint_rod_material.numpy()[~rods], -1)
        np.testing.assert_array_equal(model.vbd.rod_material_stretch_relaxation_ratio.numpy(), [[2.0, 0.0, 0.0, 0.0]])
        np.testing.assert_array_equal(model.vbd.rod_material_relaxation_time.numpy(), [[0.5, 0.0, 0.0, 0.0]])
        np.testing.assert_array_equal(model.vbd.rod_material_bend_relaxation_ratio.numpy(), 0.0)
        state = model.state()
        np.testing.assert_array_equal(state.vbd.relaxation_twist_reference.numpy(), 0.0)
        np.testing.assert_array_equal(state.vbd.relaxation_history.numpy(), 0.0)

        # Compare defaults in float32, including 0.1, and preserve the authored zero in metadata.
        second = stage.GetPrimAtPath("/World/MaterialB")
        second.GetAttribute("newton:vbd:rod:stretchRelaxationRatio").Set(Gf.Vec4f(2, 0, 0, 0))
        second.CreateAttribute("newton:vbd:rod:bendRelaxationRatio", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(0))
        second.CreateAttribute("newton:vbd:rod:twistRelaxationRatio", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(0.1))
        with self.assertNoLogs("newton._src.utils.import_usd_deformable_cable", level="WARNING"):
            builder = newton.ModelBuilder()
            newton.solvers.SolverVBD.register_custom_attributes(builder)
            builder.custom_attributes["vbd:rod_material_twist_relaxation_ratio"].default = (0.1,) * 4
            result = builder.add_usd(stage, return_deformable_results=True)
        metadata = result["path_cable_attrs"]
        self.assertNotIn("vbd:rod:bendRelaxationRatio", metadata["/World/CableA"]["material"])
        self.assertEqual(metadata["/World/CableB"]["material"]["vbd:rod:bendRelaxationRatio"], (0.0,) * 4)

    def test_cable_relaxation_material_reserves_only_authored_values(self):
        """Reserve a relaxation row only for nonzero default-time coefficients on a bound material."""
        from pxr import Gf, Sdf

        stage = _deformable_stage()
        curve = _add_cable_curve(stage, "/World/Cable", [(0, 0, 1), (0.1, 0, 1), (0.2, 0, 1)]).GetPrim()
        material = _bind_deformable_material(stage, curve, "/World/Material").GetPrim()
        material.AddAppliedSchema("NewtonVbdCurvesMaterialAPI")
        name = "newton:vbd:rod:relaxationTime"
        curve.CreateAttribute(name, Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(1.0))
        material.CreateAttribute("newton:vbd:rod:bendRelaxationRatio", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2), 1.0)
        material.CreateAttribute("newton:vbd:rod:twistRelaxationRatio", Sdf.ValueTypeNames.Float4).Block()
        for author_zero in (False, True):
            with self.subTest(author_zero=author_zero):
                if author_zero:
                    material.CreateAttribute(name, Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(0.0))
                builder = newton.ModelBuilder()
                newton.solvers.SolverVBD.register_custom_attributes(builder)
                with self.assertLogs("newton", level="WARNING") as logs:
                    result = builder.add_usd(stage, return_deformable_results=True)
                self.assertEqual(len(logs.records), 1)
                self.assertIn(f"/World/Cable: rod material property '{name}'", logs.output[0])
                metadata = result["path_cable_attrs"]["/World/Cable"]["material"]
                self.assertNotIn("vbd:rod:twistRelaxationRatio", metadata)
                self.assertEqual(metadata.get("vbd:rod:relaxationTime"), (0.0,) * 4 if author_zero else None)
                self.assertEqual(builder.rod_material_count, 0)

        # Like damping, the coefficients need the Newton material API, and an invalid value counts as unauthored.
        curve.RemoveProperty(name)
        material.RemoveAppliedSchema("NewtonVbdCurvesMaterialAPI")
        builder = newton.ModelBuilder()
        newton.solvers.SolverVBD.register_custom_attributes(builder)
        builder.add_usd(stage)
        self.assertEqual(builder.rod_material_count, 0)
        material.AddAppliedSchema("NewtonVbdCurvesMaterialAPI")
        material.GetAttribute(name).Set(Gf.Vec4f(0.5, 0.0, -1.0, 0.0))
        ratio = "newton:vbd:rod:stretchRelaxationRatio"
        material.CreateAttribute(ratio, Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(0.125, 0, 0, 0))
        builder = newton.ModelBuilder()
        newton.solvers.SolverVBD.register_custom_attributes(builder)
        with self.assertLogs("newton", level="WARNING") as logs:
            result = builder.add_usd(stage, return_deformable_results=True)
        self.assertEqual(len(logs.records), 1)
        self.assertRegex(logs.output[0], rf"/World/Material: invalid {name} .*four finite values >= 0.*unauthored")
        metadata = result["path_cable_attrs"]["/World/Cable"]["material"]
        self.assertNotIn("vbd:rod:relaxationTime", metadata)
        self.assertEqual(metadata["vbd:rod:stretchRelaxationRatio"], (0.125, 0.0, 0.0, 0.0))
        material.RemoveProperty(ratio)

        # Author the wrong type before applying the schema, as in a layer written by an older client.
        for dtype, value in (
            (Sdf.ValueTypeNames.Float, 0.5),
            (Sdf.ValueTypeNames.StringArray, ["1", "2", "3", "4"]),
            (Sdf.ValueTypeNames.Color4f, Gf.Vec4f(1)),
        ):
            with self.subTest(dtype=dtype):
                material.RemoveProperty(name)
                material.RemoveAppliedSchema("NewtonVbdCurvesMaterialAPI")
                material.CreateAttribute(name, dtype).Set(value)
                material.AddAppliedSchema("NewtonVbdCurvesMaterialAPI")
                if dtype == Sdf.ValueTypeNames.Color4f and hasattr(Sdf, "AnimationBlock"):
                    # A stronger layer blocks animation but leaves the color4f default in effect.
                    spec = Sdf.CreatePrimInLayer(stage.GetSessionLayer(), material.GetPath())
                    Sdf.AttributeSpec(spec, name, Sdf.ValueTypeNames.Float4).default = Sdf.AnimationBlock()
                builder = newton.ModelBuilder()
                newton.solvers.SolverVBD.register_custom_attributes(builder)
                with self.assertLogs("newton", level="WARNING") as logs:
                    builder.add_usd(stage)
                self.assertEqual(len(logs.records), 1)
                self.assertRegex(
                    logs.output[0], rf"/World/Material: invalid {name} \(expected float4, got .*unauthored"
                )
                self.assertEqual(builder.rod_material_count, 0)

    def test_cable_material_indices_require_a_binding(self):
        """Keep an unbound cable and an ordinary joint free of builder material rows and authored VBD history."""
        from pxr import Gf, Sdf, UsdGeom, UsdPhysics

        stage = _deformable_stage()
        curve = _add_cable_curve(stage, "/World/Cable", [(0, 0, 0), (0, 0, 1), (0, 0, 2)])
        body = UsdGeom.Xform.Define(stage, "/World/Body").GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(body)
        hinge = UsdPhysics.RevoluteJoint.Define(stage, "/World/Hinge")
        hinge.CreateBody1Rel().SetTargets([body.GetPath()])
        # VBD owns its history; finalize() rejects per-joint values, so the importer must not read them.
        prim = hinge.GetPrim()
        prim.CreateAttribute("newton:vbd:relaxation_twist_reference", Sdf.ValueTypeNames.Float).Set(2.5)
        prim.CreateAttribute("newton:vbd:relaxation_history", Sdf.ValueTypeNames.Matrix4d).Set(Gf.Matrix4d(3.0))
        builder = newton.ModelBuilder()
        newton.solvers.SolverVBD.register_custom_attributes(builder)
        builder.add_rod_material(
            custom_attributes={
                "vbd:rod_material_relaxation_time": (1, 0, 0, 0),
            }
        )
        # Only joint prims supply per-joint attributes. A cable curve is not a joint prim.
        builder.add_custom_attribute(
            builder.CustomAttribute(name="tag", dtype=wp.int32, frequency=newton.Model.AttributeFrequency.JOINT)
        )
        curve.GetPrim().CreateAttribute("newton:tag", Sdf.ValueTypeNames.Int).Set(1)
        prim.CreateAttribute("newton:tag", Sdf.ValueTypeNames.Int).Set(2)
        builder.add_usd(stage)
        model = builder.finalize(device="cpu")
        self.assertEqual(model.tag.numpy()[builder.joint_label.index("/World/Hinge")], 2)
        self.assertEqual(model.tag.numpy()[builder.joint_type.index(newton.JointType.ROD)], 0)
        np.testing.assert_array_equal(model.joint_rod_material.numpy(), -1)

    def test_cable_custom_rod_material(self):
        """Read custom defaults on welded materials without masking structural metadata."""
        from pxr import Gf, Sdf, UsdPhysics

        stage = self._author_attached_cable_pair(gap=0.0)
        for suffix in ("A", "B"):
            prim = stage.GetPrimAtPath(f"/World/Cable{suffix}")
            material = _bind_deformable_material(
                stage, prim, f"/World/Material{suffix}", curvesStretchStiffness=500.0
            ).GetPrim()
            material.CreateAttribute("newton:curvesStretchStiffness", Sdf.ValueTypeNames.Int).Set(0)
            material.CreateAttribute("curvesStretchStiffness", Sdf.ValueTypeNames.Int).Set(1)
            material.CreateAttribute("newton:batch", Sdf.ValueTypeNames.String).Set("braid")
            UsdPhysics.MaterialAPI.Apply(material).CreateStaticFrictionAttr().Set(0.9, 1.0)
            material.CreateAttribute("newton:sample", Sdf.ValueTypeNames.Float).Set(1.0, 1.0)
        # The scalar default fills all three components. The flat matrix default matches nested rows.
        first = stage.GetPrimAtPath("/World/MaterialA")
        second = stage.GetPrimAtPath("/World/MaterialB")
        first.CreateAttribute("newton:axis", Sdf.ValueTypeNames.Float3).Set(Gf.Vec3f(0.1))
        second.CreateAttribute("newton:frame", Sdf.ValueTypeNames.Matrix2d).Set(Gf.Matrix2d(1))

        builder = newton.ModelBuilder()
        frequency = newton.Model.AttributeFrequency.ROD_MATERIAL
        for spec in (
            builder.CustomAttribute(
                name="grade",
                dtype=wp.int32,
                default=9,
                frequency=frequency,
                usd_attribute_name="newton:curvesStretchStiffness",
            ),
            builder.CustomAttribute(
                name="bare", dtype=wp.int32, frequency=frequency, usd_attribute_name="curvesStretchStiffness"
            ),
            builder.CustomAttribute(name="batch", dtype=str, default="", frequency=frequency),
            builder.CustomAttribute(
                name="friction",
                dtype=wp.float32,
                default=0.5,
                frequency=frequency,
                usd_attribute_name="physics:staticFriction",
            ),
            builder.CustomAttribute(
                name="sample",
                dtype=wp.float32,
                default=0.25,
                frequency=frequency,
                usd_value_transformer=lambda value, _: float(value),
            ),
            builder.CustomAttribute(
                name="axis",
                dtype=wp.vec3,
                default=0.1,
                frequency=frequency,
                usd_value_transformer=lambda value, _: np.asarray(value),
            ),
            builder.CustomAttribute(
                name="frame",
                dtype=wp.mat22,
                default=(1, 0, 0, 1),
                frequency=frequency,
                usd_value_transformer=lambda value, _: tuple(map(tuple, value)),
            ),
        ):
            builder.add_custom_attribute(spec)
        with self.assertNoLogs("newton._src.utils.import_usd_deformable_cable", level="WARNING"):
            result = builder.add_usd(stage, return_deformable_results=True)
        metadata = result["path_cable_attrs"]["/World/CableA"]["material"]
        self.assertEqual(metadata["curvesStretchStiffness"], 500.0)
        self.assertEqual(metadata["newton:curvesStretchStiffness"], 0)
        self.assertEqual(result["path_cable_attrs"]["/World/CableB"]["material"]["frame"], ((1, 0), (0, 1)))
        self.assertNotIn("physics:staticFriction", metadata)  # Only a time sample, so ignore the USD fallback.
        model = builder.finalize(device="cpu")
        self.assertEqual(model.rod_material_label, ["/World/MaterialA"])
        self.assertEqual(model.batch, ["braid"])
        np.testing.assert_array_equal(model.grade.numpy(), [0])
        np.testing.assert_array_equal(model.bare.numpy(), [1])
        np.testing.assert_array_equal(model.friction.numpy(), [0.5])
        np.testing.assert_array_equal(model.sample.numpy(), [0.25])
        np.testing.assert_array_equal(model.axis.numpy(), np.full((1, 3), 0.1, dtype=np.float32))
        np.testing.assert_array_equal(model.frame.numpy(), [[[1, 0], [0, 1]]])
        np.testing.assert_array_equal(
            model.joint_rod_material.numpy()[model.joint_type.numpy() == newton.JointType.ROD], 0
        )

        # A malformed override on discarded material B must not abort the comparison.
        second.CreateAttribute("newton:axis", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(1, 0))
        with self.assertLogs("newton._src.utils.import_usd_deformable_cable", level="WARNING") as logs:
            builder.add_usd(stage)
        self.assertIn("differing rod material attributes", logs.output[0])

        second.RemoveProperty("newton:axis")
        second.RemoveProperty("newton:batch")
        second.CreateAttribute("newton:batch", Sdf.ValueTypeNames.Int).Set(1)
        with self.assertLogs("newton._src.utils.import_usd_deformable_cable", level="WARNING") as logs:
            builder.add_usd(stage)
        self.assertIn("differing rod material attributes", logs.output[-1])
        first.RemoveProperty("newton:batch")
        first.CreateAttribute("newton:batch", Sdf.ValueTypeNames.Int).Set(1)
        with self.assertRaisesRegex(TypeError, "MaterialA.newton:batch must be a string"):
            builder.add_usd(stage)

    def test_cable_relaxation_material_per_import(self):
        """Keep materials with the same prim path in different imports independent."""
        from pxr import Gf, Sdf

        builder = newton.ModelBuilder()
        newton.solvers.SolverVBD.register_custom_attributes(builder)
        # Omitted and explicitly matching bend ratios produce identical values.
        builder.custom_attributes["vbd:rod_material_relaxation_time"].default = wp.vec4(1, 0, 0, 0)
        builder.custom_attributes["vbd:rod_material_bend_relaxation_ratio"].default = wp.vec4(0.25, 0, 0, 0)
        for ratio in (None, 0.25, 0.5):
            stage = _deformable_stage()
            curve = _add_cable_curve(stage, "/World/Cable", [(0, 0, 0), (0, 0, 1), (0, 0, 2)]).GetPrim()
            material = _bind_deformable_material(stage, curve, "/World/Material").GetPrim()
            material.AddAppliedSchema("NewtonVbdCurvesMaterialAPI")
            if ratio is None:
                # The omitted time and bend ratio come from the registered defaults.
                material.CreateAttribute("newton:vbd:rod:stretchRelaxationRatio", Sdf.ValueTypeNames.Float4).Set(
                    Gf.Vec4f(0)
                )
            else:
                material.CreateAttribute("newton:vbd:rod:bendRelaxationRatio", Sdf.ValueTypeNames.Float4).Set(
                    Gf.Vec4f(ratio, 0, 0, 0)
                )
            builder.add_usd(stage)
        # A new default applies only to the material that omitted the stretch ratio.
        builder.custom_attributes["vbd:rod_material_stretch_relaxation_ratio"].default = wp.vec4(2, 0, 0, 0)
        model = builder.finalize(device="cpu")
        np.testing.assert_array_equal(model.vbd.rod_material_stretch_relaxation_ratio.numpy()[:, 0], [0, 2, 2])
        rods = model.joint_type.numpy() == newton.JointType.ROD
        np.testing.assert_array_equal(model.joint_rod_material.numpy()[rods], [0, 1, 2])
        np.testing.assert_array_equal(model.vbd.rod_material_bend_relaxation_ratio.numpy()[:, 0], [0.25, 0.25, 0.5])

    def test_cable_self_collision_flag(self):
        """Verify that an authored newton:selfCollisionEnabled overrides enable_self_collisions per curve."""
        from pxr import Sdf

        points = [(0.1 * i, y, 1.0) for y in (0.0, 1.0) for i in range(4)]
        for authored, default, expect_filtered in (
            (None, True, False),
            (None, False, True),
            (False, True, True),
            (True, False, False),
        ):
            with self.subTest(authored=authored, default=default):
                stage = _deformable_stage()
                curves = _add_cable_curve(stage, "/World/Cable", points)
                curves.CreateCurveVertexCountsAttr([4, 4])
                if authored is not None:
                    curves.GetPrim().CreateAttribute("newton:selfCollisionEnabled", Sdf.ValueTypeNames.Bool).Set(
                        authored
                    )
                builder = newton.ModelBuilder()
                result = builder.add_usd(stage, enable_self_collisions=default, return_deformable_results=True)
                bodies = result["path_cable_map"]["/World/Cable"][0]
                self.assertEqual(len(bodies), 6)
                self.assertEqual(self._filtered(builder, bodies[0], bodies[2]), expect_filtered)
                # Sibling curves are separate articulations, so they are never filtered.
                self.assertFalse(self._filtered(builder, bodies[0], bodies[3]))

    def test_welded_cable_self_collision_flag(self):
        """Verify that any welded member authoring self-collision off disables it for the whole graph."""
        from pxr import Sdf

        for author_a, author_b, default, expect_filtered in (
            (False, None, True, True),
            (False, True, True, True),
            (True, None, False, False),
        ):
            with self.subTest(author_a=author_a, author_b=author_b, default=default):
                stage = self._author_attached_cable_pair(gap=0.0)
                for path, authored in (("/World/CableA", author_a), ("/World/CableB", author_b)):
                    if authored is not None:
                        stage.GetPrimAtPath(path).CreateAttribute(
                            "newton:selfCollisionEnabled", Sdf.ValueTypeNames.Bool
                        ).Set(authored)
                builder = newton.ModelBuilder()
                if author_b is None:
                    with self.assertNoLogs("newton", level="WARNING"):
                        result = builder.add_usd(stage, enable_self_collisions=default, return_deformable_results=True)
                else:
                    with self.assertLogs("newton", level="WARNING") as logs:
                        result = builder.add_usd(stage, enable_self_collisions=default, return_deformable_results=True)
                    self.assertIn("differing self-collision settings", "\n".join(logs.output))
                self.assertEqual(builder.articulation_count, 1)
                bodies_a = result["path_cable_map"]["/World/CableA"][0]
                bodies_b = result["path_cable_map"]["/World/CableB"][0]
                self.assertEqual(self._filtered(builder, bodies_a[2], bodies_b[2]), expect_filtered)

    def test_rooted_cable_self_collision_flag(self):
        """Verify that a world-rooted cable honors its authored flag and a rigid-rooted one does not."""
        from pxr import Sdf, UsdGeom, UsdPhysics

        for target, expect_filtered in (("", True), ("/World/Plug", False)):
            with self.subTest(target=target):
                stage = _deformable_stage()
                plug = UsdGeom.Cube.Define(stage, "/World/Plug")
                UsdPhysics.RigidBodyAPI.Apply(plug.GetPrim())
                UsdPhysics.CollisionAPI.Apply(plug.GetPrim())
                points = [(0.1 * i, 0.0, 1.0) for i in range(4)]
                curves = _add_cable_curve(stage, "/World/Cable", points)
                curves.GetPrim().CreateAttribute("newton:selfCollisionEnabled", Sdf.ValueTypeNames.Bool).Set(False)
                _add_physics_attachment(
                    stage,
                    "/World/Pin",
                    src0="/World/Cable",
                    src1=target,
                    type0="point",
                    indices0=[0],
                    coords1=[points[0]],
                )
                builder = newton.ModelBuilder()
                result = builder.add_usd(stage, enable_self_collisions=True, return_deformable_results=True)
                bodies = result["path_cable_map"]["/World/Cable"][0]
                self.assertEqual(self._filtered(builder, bodies[0], bodies[2]), expect_filtered)

    def test_attachment_weld_policy_rejects_compliant_or_apart(self):
        """A curve-to-curve attachment welds only when hard AND coincident: a compliant
        (zero or finite stiffness) or spatially-apart junction leaves two independent
        cables, moves no geometry, and preserves the attachment as unsupported."""
        cases = (
            # (name, fixture kwargs, warning regex, CableB stays at the authored gap)
            ("zero_stiffness", {"gap": 10.0, "stiffness": 0.0}, "not welded", True),
            ("finite_stiffness", {"gap": 0.0, "stiffness": 1.0e4}, "not welded", False),
            ("hard_apart", {"gap": 10.0}, "not coincident", True),
        )
        for name, kwargs, regex, check_gap in cases:
            with self.subTest(case=name):
                stage = self._author_attached_cable_pair(**kwargs)

                builder = newton.ModelBuilder()
                with self.assertWarnsRegex(UserWarning, regex):
                    result = builder.add_usd(stage, return_deformable_results=True)
                # Two independent cables in their own articulations.
                self.assertEqual(len(group_labels(builder, "cable")), 2)
                self.assertEqual(len(builder.articulation_label), 2)
                if check_gap:
                    # The rejected junction must not snap the cables together: CableB stays at y=10.
                    bb0, _ = group_range(builder, "cable", "/World/CableB", "body")
                    self.assertAlmostEqual(float(builder.body_q[bb0][1]), 10.0, places=4)
                # The attachment is preserved as unsupported, not silently consumed.
                attrs = result["path_attachment_attrs"]["/World/Junction"]
                self.assertIn("unsupported_reason", attrs)
                if name == "zero_stiffness":
                    self.assertEqual(attrs["stiffness"], 0.0)

    def test_attachment_weld_policy_rejects_invalid_gains(self):
        """Reject invalid attachment gains without raising or consuming the junction as a weld."""
        from pxr import Sdf

        cases = (
            ("malformed_stiffness", "stiffness", "bad", Sdf.ValueTypeNames.Token),
            ("malformed_damping", "damping", "bad", Sdf.ValueTypeNames.Token),
            ("negative_damping", "damping", -1.0, Sdf.ValueTypeNames.Float),
        )
        for case, name, value, value_type in cases:
            with self.subTest(case=case):
                stage = self._author_attached_cable_pair(gap=0.0)
                attachment = stage.GetPrimAtPath("/World/Junction")
                attachment.CreateAttribute(f"physics:{name}", value_type).Set(value)

                builder = newton.ModelBuilder()
                with self.assertWarnsRegex(UserWarning, "invalid PhysicsAttachment"):
                    result = builder.add_usd(stage, return_deformable_results=True)

                self.assertEqual(len(builder.articulation_label), 2)
                self.assertNotIn("graph_component", result["path_cable_attrs"]["/World/CableA"])
                attrs = result["path_attachment_attrs"]["/World/Junction"]
                self.assertEqual(attrs[name], value)
                self.assertIn("unsupported_reason", attrs)

    def test_weld_tolerance_uses_attachment_point_radii(self):
        """Use the attached points' radii, independent of the first segment, to decide welding."""
        gap = 5.0e-4
        points_a = [(0.0, 0.0, 1.0), (0.1, 0.0, 1.0), (0.2, 0.0, 1.0), (0.3, 0.0, 1.0)]
        points_b = [(0.3, gap, 1.0), (0.4, gap, 1.0), (0.5, gap, 1.0), (0.6, gap, 1.0)]
        cases = (
            ("thin_first_thick_attachment", [0.002, 0.002, 0.02, 0.02], True),
            ("thick_first_thin_attachment", [0.02, 0.02, 0.002, 0.002], False),
        )
        for name, thicknesses_a, should_weld in cases:
            with self.subTest(case=name):
                stage = _deformable_stage()
                cable_a = _add_cable_curve(stage, "/World/CableA", points_a, thickness=None)
                cable_b = _add_cable_curve(stage, "/World/CableB", points_b, thickness=None)
                _author_deformable_element_array(cable_a.GetPrim(), "thicknesses", thicknesses_a, "point")
                _author_deformable_element_array(cable_b.GetPrim(), "thicknesses", [0.02] * 4, "point")
                _add_physics_attachment(
                    stage,
                    "/World/Junction",
                    src0="/World/CableA",
                    src1="/World/CableB",
                    type0="point",
                    type1="point",
                    indices0=[3],
                    indices1=[0],
                )

                builder = newton.ModelBuilder()
                if should_weld:
                    result = builder.add_usd(stage, return_deformable_results=True)
                else:
                    with self.assertWarnsRegex(UserWarning, "not coincident"):
                        result = builder.add_usd(stage, return_deformable_results=True)

                self.assertEqual(builder.articulation_count, 1 if should_weld else 2)
                self.assertEqual(
                    "graph_component" in result["path_cable_attrs"]["/World/CableA"],
                    should_weld,
                )

    def test_weld_collapsing_a_segment_rejects_weld(self):
        """Welding that merges both endpoints of an authored segment into one graph node
        rejects the whole weld instead of silently deleting the segment (which would import
        different topology than authored): the curves import individually and the junction
        is preserved as unsupported metadata."""
        stage = _deformable_stage()
        pts_a = [(0.0, 0.0, 1.0), (0.1, 0.0, 1.0), (0.2, 0.0, 1.0), (0.3, 0.0, 1.0)]
        # B's first segment is short but valid (1.6e-3 long); both its endpoints sit within
        # the weld coincidence tolerance (0.1 * radius = 1e-3) of A's point 0, so welding
        # them both onto A0 merges the segment's endpoints into one node.
        pts_b = [(0.0008, 0.0, 1.0), (-0.0008, 0.0, 1.0), (-0.0008, 0.1, 1.0)]
        _add_cable_curve(stage, "/World/CableA", pts_a)
        _add_cable_curve(stage, "/World/CableB", pts_b)
        _add_physics_attachment(
            stage,
            "/World/Junction",
            src0="/World/CableB",
            src1="/World/CableA",
            type0="point",
            type1="point",
            indices0=[0, 1],
            indices1=[0, 0],
        )

        builder = newton.ModelBuilder()
        with self.assertWarnsRegex(UserWarning, "collapses segment 0 of '/World/CableB'"):
            result = builder.add_usd(stage, return_deformable_results=True)

        # Both curves import individually with all their authored segments.
        self.assertEqual(len(builder.articulation_label), 2)
        ba0, ba1 = group_range(builder, "cable", "/World/CableA", "body")
        bb0, bb1 = group_range(builder, "cable", "/World/CableB", "body")
        self.assertEqual(ba1 - ba0, 3)
        self.assertEqual(bb1 - bb0, 2)
        # The junction is preserved as unsupported, not silently consumed by the weld.
        self.assertIn("unsupported_reason", result["path_attachment_attrs"]["/World/Junction"])

    def test_damped_hard_junction_welds(self):
        """A coincident junction with +inf stiffness and nonzero damping is still hard:
        the proposal's damping attribute only applies when the constraint is not hard,
        so authored damping must not disqualify the weld."""
        stage = self._author_attached_cable_pair(gap=0.0, stiffness=math.inf, damping=5.0)

        builder = newton.ModelBuilder()
        result = builder.add_usd(stage, return_deformable_results=True)

        # One welded component: single articulation, shared graph component, junction consumed.
        self.assertEqual(len(builder.articulation_label), 1)
        self.assertEqual(
            result["path_cable_attrs"]["/World/CableA"]["graph_component"],
            result["path_cable_attrs"]["/World/CableB"]["graph_component"],
        )
        self.assertNotIn("/World/Junction", result["path_attachment_attrs"])

    def test_hard_coincident_junction_welds_rod_graph(self):
        """A hard, coincident curve-to-curve attachment welds the curves into one rod graph.

        The junction is topology, not a runtime constraint: it is consumed by the graph build
        (absent from the attachment maps), the curves share one graph_component, and the welded
        component comes back pre-wrapped in a single articulation that finalizes.
        """
        with self.subTest(weld="end_to_end"):
            stage = self._author_attached_cable_pair(gap=0.0)

            builder = newton.ModelBuilder()
            # Welded cables import solid and massive even under an inherited hollow, zero-thickness default.
            builder.default_shape_cfg.is_solid = False
            result = builder.add_usd(stage, return_deformable_results=True)
            self.assertTrue(all(builder.shape_is_solid))
            self.assertTrue(all(mass > 0.0 for mass in builder.body_mass))
            self.assertEqual(len(builder.articulation_label), 1)
            self.assertEqual(
                result["path_cable_attrs"]["/World/CableA"]["graph_component"],
                result["path_cable_attrs"]["/World/CableB"]["graph_component"],
            )
            self.assertNotIn("/World/Junction", result["path_attachment_attrs"])
            graph_label = result["path_cable_attrs"]["/World/CableA"]["graph_component"]
            self.assertEqual(group_labels(builder, "cable"), [graph_label])
            self.assertEqual(len(result["path_cable_map"]), 2)

        with self.subTest(weld="branch_onto_interior_point"):
            stage = _deformable_stage()
            # Trunk along x (3 segments); branch goes +y from the trunk's interior point 1.
            trunk_pts = [(0.0, 0.0, 1.0), (0.1, 0.0, 1.0), (0.2, 0.0, 1.0), (0.3, 0.0, 1.0)]
            branch_pts = [(0.1, 0.0, 1.0), (0.1, 0.1, 1.0), (0.1, 0.2, 1.0)]
            _add_cable_curve(stage, "/World/Trunk", trunk_pts)
            _add_cable_curve(stage, "/World/Branch", branch_pts)
            # Weld branch point 0 to trunk point 1 (curve-to-curve junction).
            _add_physics_attachment(
                stage,
                "/World/Junction",
                src0="/World/Branch",
                src1="/World/Trunk",
                type0="point",
                type1="point",
                indices0=[0],
                indices1=[1],
            )

            builder = newton.ModelBuilder()
            result = builder.add_usd(stage, return_deformable_results=True)

            # Both curves import as one welded component; the junction is consumed as topology.
            graph_label = result["path_cable_attrs"]["/World/Trunk"]["graph_component"]
            self.assertEqual(group_labels(builder, "cable"), [graph_label])
            self.assertNotIn("/World/Junction", result["path_attachment_map"])
            self.assertNotIn("/World/Junction", result["path_attachment_attrs"])

            trunk_bodies, trunk_joints = result["path_cable_map"]["/World/Trunk"]
            branch_bodies, branch_joints = result["path_cable_map"]["/World/Branch"]
            self.assertEqual(len(trunk_bodies), 3, "trunk has 3 segments")
            self.assertEqual(len(branch_bodies), 2, "branch has 2 segments")
            self.assertEqual((trunk_joints, branch_joints), ([], []))
            for kind in ("body", "joint"):
                self.assertEqual(group_range(builder, "cable", graph_label, kind), (0, 5))
            self.assertEqual(builder.articulation_count, 1, "the welded component is one articulation")

            model = builder.finalize()
            self.assertEqual(model.body_count, 5)

    def test_welded_cable_material_maps_to_rod_graph_gains(self):
        """Verify a welded cable graph discretizes material gains with local rest lengths."""
        from pxr import Sdf, UsdGeom

        stage = self._author_attached_cable_pair(gap=0.0)
        cable_a = UsdGeom.BasisCurves(stage.GetPrimAtPath("/World/CableA"))
        cable_a.GetPointsAttr().Set([(0.0, 0.0, 1.0), (0.2, 0.0, 1.0), (0.3, 0.0, 1.0), (0.4, 0.0, 1.0)])
        cable_a.GetPrim().CreateAttribute("physics:restShapePoints", Sdf.ValueTypeNames.Point3fArray).Set(
            [(0.0, 0.0, 1.0), (0.1, 0.0, 1.0), (0.3, 0.0, 1.0), (0.6, 0.0, 1.0)]
        )
        stiffnesses = (200.0, 300.0, 4.0, 5.0)
        dampings = (20.0, 30.0, 0.4, 0.5)
        for suffix in ("A", "B"):
            mat = _bind_deformable_material(
                stage,
                stage.GetPrimAtPath(f"/World/Cable{suffix}"),
                f"/World/CableMat{suffix}",
                curvesStretchStiffness=stiffnesses[0],
                curvesShearStiffness=stiffnesses[1],
                curvesBendStiffness=stiffnesses[2],
                curvesTwistStiffness=stiffnesses[3],
            )
            _author_newton_curve_damping(
                mat,
                curvesStretchDamping=dampings[0],
                curvesShearDamping=dampings[1],
                curvesBendDamping=dampings[2],
                curvesTwistDamping=dampings[3],
            )

        builder = newton.ModelBuilder()
        result = builder.add_usd(stage, return_deformable_results=True)
        self.assertIn("graph_component", result["path_cable_attrs"]["/World/CableA"])

        body_lengths = {}
        for path, lengths in (
            ("/World/CableA", (0.1, 0.2, 0.3)),
            ("/World/CableB", (0.1, 0.1, 0.1)),
        ):
            bodies, _ = result["path_cable_map"][path]
            body_lengths.update(zip(bodies, lengths, strict=True))
        rod_joints = [
            joint_idx for joint_idx, joint_type in enumerate(builder.joint_type) if joint_type == newton.JointType.ROD
        ]
        self.assertGreater(len(rod_joints), 0)
        for joint_idx in rod_joints:
            joint_length = 0.5 * (
                body_lengths[builder.joint_parent[joint_idx]] + body_lengths[builder.joint_child[joint_idx]]
            )
            expected_ke = tuple(
                value / joint_length
                for value in (
                    stiffnesses[1],
                    stiffnesses[1],
                    stiffnesses[0],
                    stiffnesses[2],
                    stiffnesses[2],
                    stiffnesses[3],
                )
            )
            expected_kd = tuple(
                value / joint_length
                for value in (dampings[1], dampings[1], dampings[0], dampings[2], dampings[2], dampings[3])
            )
            dof_start = builder.joint_qd_start[joint_idx]
            np.testing.assert_allclose(builder.joint_target_ke[dof_start : dof_start + 6], expected_ke, rtol=1.0e-3)
            np.testing.assert_allclose(builder.joint_target_kd[dof_start : dof_start + 6], expected_kd, rtol=1.0e-3)
            self.assertEqual(
                builder.joint_target_mode[dof_start : dof_start + 6],
                [int(newton.JointTargetMode.NONE)] * 6,
            )

    def test_cable_material_maps_to_rod_stiffness(self):
        """Verify four cable material moduli map to six per-axis joint stiffness slots.

        Authored zero stiffness is preserved, direct values override the volumetric fallback,
        material stiffness does not enable generic joint actuation, and all authored material
        values remain available in ``path_cable_attrs``.
        """
        # Graded segment lengths exercise per-joint dual-length normalization.
        pts = [(0.0, 0.0, 1.0), (0.2, 0.0, 1.0), (0.3, 0.0, 1.0), (0.6, 0.0, 1.0)]

        with self.subTest(material="full_structural_stiffnesses"):
            stage = _deformable_stage(up_axis="y")
            curves = _add_cable_curve(stage, "/World/Cable", pts, thickness=None)
            thickness, stretch, shear, bend, twist = 0.02, 200.0, 300.0, 4.0, 5.0
            _bind_deformable_material(
                stage,
                curves.GetPrim(),
                "/World/CableMat",
                density=1000.0,
                curvesStretchStiffness=stretch,
                curvesBendStiffness=bend,
                curvesShearStiffness=shear,
                curvesTwistStiffness=twist,
            )
            _author_deformable_element_array(curves.GetPrim(), "thicknesses", [thickness], "constant")

            builder = newton.ModelBuilder()
            result = builder.add_usd(stage, return_deformable_results=True)
            b0, b1 = group_range(builder, "cable", "/World/Cable", "body")
            joints = result["path_cable_map"]["/World/Cable"][1]
            self.assertEqual(b1 - b0, 3)

            # Rod DOFs use local XYZ order, with +Z as the material tangent.
            ke = builder.joint_target_ke
            for joint, joint_length in zip(joints, (0.15, 0.2), strict=True):
                dof0 = builder.joint_qd_start[joint]
                expected = tuple(value / joint_length for value in (shear, shear, stretch, bend, bend, twist))
                np.testing.assert_allclose(ke[dof0 : dof0 + 6], expected, rtol=1.0e-3)
                self.assertEqual(
                    builder.joint_target_mode[dof0 : dof0 + 6],
                    [int(newton.JointTargetMode.NONE)] * 6,
                )

            # The as-authored material is also preserved in the import metadata.
            attrs = result["path_cable_attrs"]["/World/Cable"]
            mat = attrs["material"]
            self.assertAlmostEqual(mat["curvesShearStiffness"], shear, places=5)
            self.assertAlmostEqual(mat["curvesTwistStiffness"], twist, places=5)
            self.assertAlmostEqual(mat["curvesBendStiffness"], bend, places=2)
            self.assertFalse(attrs["closed"])
            self.assertIsNotNone(attrs["resolved_density"])

        with self.subTest(material="mixed_explicit_and_volumetric_fallback"):
            stage = _deformable_stage(up_axis="y")
            curves = _add_cable_curve(stage, "/World/Cable", pts, thickness=None)
            thickness, youngs, poissons, stretch = 0.02, 2.0e6, 0.25, 200.0
            _bind_deformable_material(
                stage,
                curves.GetPrim(),
                "/World/CableMat",
                youngsModulus=youngs,
                poissonsRatio=poissons,
                curvesStretchStiffness=stretch,
            )
            _author_deformable_element_array(curves.GetPrim(), "thicknesses", [thickness], "constant")

            builder = newton.ModelBuilder()
            result = builder.add_usd(stage, return_deformable_results=True)
            joints = result["path_cable_map"]["/World/Cable"][1]
            radius = 0.5 * thickness
            area = math.pi * radius**2
            area_moment = 0.25 * math.pi * radius**4
            polar_moment = 0.5 * math.pi * radius**4
            shear_modulus = youngs / (2.0 * (1.0 + poissons))
            structural = (
                stretch,
                0.9 * shear_modulus * area,
                youngs * area_moment,
                shear_modulus * polar_moment,
            )
            for joint, joint_length in zip(joints, (0.15, 0.2), strict=True):
                dof0 = builder.joint_qd_start[joint]
                stretch, shear, bend, twist = structural
                expected = tuple(value / joint_length for value in (shear, shear, stretch, bend, bend, twist))
                np.testing.assert_allclose(builder.joint_target_ke[dof0 : dof0 + 6], expected, rtol=1.0e-3)

        with self.subTest(material="effective_defaults"):
            stage = _deformable_stage(up_axis="y")
            curves = _add_cable_curve(stage, "/World/Cable", pts, thickness=None)
            _bind_deformable_material(stage, curves.GetPrim(), "/World/CableMat")

            builder = newton.ModelBuilder()
            result = builder.add_usd(stage, return_deformable_results=True)
            joints = result["path_cable_map"]["/World/Cable"][1]
            radius, youngs, poissons = 0.0005, 1.0e6, 0.3
            area = math.pi * radius**2
            area_moment = 0.25 * math.pi * radius**4
            polar_moment = 0.5 * math.pi * radius**4
            shear_modulus = youngs / (2.0 * (1.0 + poissons))
            structural = (
                youngs * area,
                0.9 * shear_modulus * area,
                youngs * area_moment,
                shear_modulus * polar_moment,
            )
            self.assertAlmostEqual(float(builder.shape_scale[0][0]), radius, places=7)
            for joint, joint_length in zip(joints, (0.15, 0.2), strict=True):
                dof0 = builder.joint_qd_start[joint]
                stretch, shear, bend, twist = structural
                expected = tuple(value / joint_length for value in (shear, shear, stretch, bend, bend, twist))
                np.testing.assert_allclose(builder.joint_target_ke[dof0 : dof0 + 6], expected, rtol=1.0e-3)

        with self.subTest(material="legacy_modulus_compatibility"):
            stage = _deformable_stage(up_axis="y")
            curves = _add_cable_curve(stage, "/World/Cable", pts, thickness=None)
            thickness, stretch_modulus, bend_modulus = 0.02, 2.0e6, 3.0e5
            _bind_deformable_material(
                stage,
                curves.GetPrim(),
                "/World/CableMat",
                thickness=thickness,
                stretchStiffness=stretch_modulus,
                bendStiffness=bend_modulus,
            )

            builder = newton.ModelBuilder()
            with self.assertWarnsRegex(DeprecationWarning, "unprefixed curve material attributes"):
                result = builder.add_usd(stage, return_deformable_results=True)
            joints = result["path_cable_map"]["/World/Cable"][1]
            radius = 0.5 * thickness
            stretch = stretch_modulus * math.pi * radius**2
            bend = bend_modulus * 0.25 * math.pi * radius**4
            for joint, joint_length in zip(joints, (0.15, 0.2), strict=True):
                dof0 = builder.joint_qd_start[joint]
                expected = (stretch, stretch, stretch, bend, bend, bend)
                np.testing.assert_allclose(
                    builder.joint_target_ke[dof0 : dof0 + 6],
                    tuple(value / joint_length for value in expected),
                    rtol=1.0e-3,
                )

        with self.subTest(material="authored_zero_stiffness"):
            stage = _deformable_stage(up_axis="y")
            curves = _add_cable_curve(stage, "/World/Cable", pts, thickness=None)
            _bind_deformable_material(
                stage,
                curves.GetPrim(),
                "/World/CableMat",
                curvesStretchStiffness=0.0,
                curvesBendStiffness=4.0,
            )
            _author_deformable_element_array(curves.GetPrim(), "thicknesses", [0.02], "constant")

            builder = newton.ModelBuilder()
            result = builder.add_usd(stage, return_deformable_results=True)
            joint = result["path_cable_map"]["/World/Cable"][1][0]
            # The stretch-slot target_ke is the authored 0.0, not add_rod's 1.0e5 default.
            dof0 = builder.joint_qd_start[joint]
            self.assertEqual(builder.joint_target_ke[dof0 + 2], 0.0)
            self.assertEqual(builder.joint_target_mode[dof0 + 2], int(newton.JointTargetMode.NONE))
            self.assertEqual(result["path_cable_attrs"]["/World/Cable"]["material"]["curvesStretchStiffness"], 0.0)

    def test_rod_material_gain_setter_rejects_incompatible_joint(self):
        """Verify that local rod material-gain assignment rejects incompatible joints."""
        builder = newton.ModelBuilder()
        rod = builder.add_joint_rod(-1, builder.add_link())
        fixed = builder.add_joint_fixed(-1, builder.add_link())
        stiffnesses = {
            "stretch_stiffness": 1.0,
            "shear_stiffness": 1.0,
            "bend_stiffness": 1.0,
            "twist_stiffness": 1.0,
        }

        with self.assertRaisesRegex(ValueError, "expected the six-DOF ROD layout"):
            builder._set_joint_rod_material_gains(fixed, **stiffnesses)

        builder.joint_dof_dim[rod] = (2, 2)
        with self.assertRaisesRegex(ValueError, "expected the six-DOF ROD layout"):
            builder._set_joint_rod_material_gains(rod, **stiffnesses)

    def test_curve_damping_import_is_per_mode_and_honors_sentinel(self):
        """Verify independent damping import, sentinel/default preservation, local discretization, and target modes."""
        pts = [(0.0, 0.0, 1.0), (0.2, 0.0, 1.0), (0.3, 0.0, 1.0), (0.6, 0.0, 1.0)]
        stage = _deformable_stage(up_axis="y")
        curves = _add_cable_curve(stage, "/World/Cable", pts, thickness=0.02)
        mat = _bind_deformable_material(
            stage,
            curves.GetPrim(),
            "/World/CableMat",
            curvesStretchStiffness=0.0,
            curvesShearStiffness=0.0,
            curvesBendStiffness=0.0,
            curvesTwistStiffness=0.0,
        )
        _author_newton_curve_damping(
            mat,
            curvesStretchDamping=6.0,
            curvesBendDamping=-math.inf,
            curvesTwistDamping=8.0,
        )

        builder = newton.ModelBuilder()
        result = builder.add_usd(stage, return_deformable_results=True)
        joints = result["path_cable_map"]["/World/Cable"][1]
        for joint, joint_length in zip(joints, (0.15, 0.2), strict=True):
            dof0 = builder.joint_qd_start[joint]
            expected = (0.0, 0.0, 6.0 / joint_length, 0.0, 0.0, 8.0 / joint_length)
            np.testing.assert_allclose(builder.joint_target_kd[dof0 : dof0 + 6], expected, rtol=1.0e-3)
            self.assertEqual(
                builder.joint_target_mode[dof0 : dof0 + 6],
                [int(newton.JointTargetMode.NONE)] * 6,
            )

        material = result["path_cable_attrs"]["/World/Cable"]["material"]
        self.assertEqual(material["curvesStretchDamping"], 6.0)
        self.assertEqual(material["curvesTwistDamping"], 8.0)
        self.assertNotIn("curvesShearDamping", material)
        self.assertNotIn("curvesBendDamping", material)

    def test_cable_rest_shape_preserves_initial_pose_and_sets_mass(self):
        """Use initial lengths when rest points are absent, preserving initial segment centers."""
        for rest, lengths in ((None, [0.4, 0.4]), ([(0, 0, 0), (0, 0, 0.1), (0, 0, 0.3)], [0.1, 0.2])):
            with self.subTest(rest=rest):
                stage = _deformable_stage()
                curves = _add_cable_curve(stage, "/World/Cable", [(0, 0, 0), (0, 0, 0.4), (0, 0, 0.8)], density=1000.0)
                _author_cable_rest_shape(curves, points=rest)
                builder = newton.ModelBuilder()
                with warnings.catch_warnings():
                    warnings.simplefilter("error", UserWarning)
                    result = builder.add_usd(stage, return_deformable_results=True)
                bodies, joints = result["path_cable_map"]["/World/Cable"]
                np.testing.assert_allclose(
                    np.asarray(builder.body_q)[bodies, :3], [(0, 0, 0.2), (0, 0, 0.6)], atol=1e-6
                )
                shapes = [builder.body_shapes[body][0] for body in bodies]
                np.testing.assert_allclose(
                    np.asarray(builder.shape_scale)[shapes, 1], 0.5 * np.array(lengths), atol=1e-6
                )
                np.testing.assert_allclose(
                    np.asarray(builder.body_mass)[bodies], 0.1 * math.pi * np.array(lengths), rtol=1e-6
                )
                joint = joints[0]
                self.assertAlmostEqual(float(builder.joint_X_p[joint][2]), 0.5 * lengths[0], places=6)
                self.assertAlmostEqual(float(builder.joint_X_c[joint][2]), -0.5 * lengths[1], places=6)

    def test_cable_rest_normals_and_usd_fallback(self):
        """Import rest twist and use USD normals against the rest tangents when omitted."""
        from pxr import Usd, UsdGeom

        initial = [(0, 0, 0), (0, 0, 0.1), (0, 0, 0.2)]
        bent = [(0, 0, 0), (0, 0, 0.1), (0.1, 0, 0.1)]
        initial_frame = wp.quat_from_axis_angle(wp.vec3(0, 0, 1), -math.pi / 4)
        turn = wp.quat_from_axis_angle(wp.vec3(0, 1, 0), math.pi / 2)
        bent_frame = wp.quat_from_axis_angle(wp.vec3(1, 0, 0), math.pi / 2) * turn
        twisted_frame = wp.quat_from_axis_angle(wp.vec3(0, 0, 1), -math.pi / 2)
        cases = (
            ("absent", None, None, [initial_frame] * 2),
            ("explicit", bent, [(0, 1, 0), (0, 0, 1), (0, 0, 0)], [wp.quat_identity(), bent_frame]),
            ("fallback", bent, None, [initial_frame, turn]),
            ("normals_only", None, [(0, 1, 0), (1, 0, 0), (0, 0, 0)], [wp.quat_identity(), twisted_frame]),
        )
        for mode, rest, normals, rest_frames in cases:
            with self.subTest(mode=mode):
                stage = _deformable_stage()
                curves = _add_cable_curve(stage, "/World/Cable", initial)
                curves.CreateNormalsAttr([(1, 1, 0)] * 3)
                curves.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
                _author_cable_rest_shape(curves, points=rest, normals=normals)
                if normals is not None:
                    curves.GetPrim().GetAttribute("physics:restNormals").Set([(0, 1, 0)] * 3, Usd.TimeCode(1))
                native = newton.ModelBuilder()
                _, native_joints = native.add_rod(
                    rod=newton.Rod(
                        initial,
                        quaternions=[initial_frame] * 2,
                        rest_points=initial if rest is None else rest,
                        rest_quaternions=rest_frames,
                        radius=0.01,
                    )
                )
                builder = newton.ModelBuilder()
                result = builder.add_usd(stage, return_deformable_results=True)
                bodies, joints = result["path_cable_map"]["/World/Cable"]
                np.testing.assert_allclose(np.asarray(builder.body_q)[bodies], np.asarray(native.body_q), atol=1e-6)
                q = builder.joint_q_start[joints[0]]
                nq = native.joint_q_start[native_joints[0]]
                np.testing.assert_allclose(builder.joint_rest_q[q : q + 7], native.joint_rest_q[nq : nq + 7], atol=1e-6)
                imported_model = builder.finalize(device="cpu")
                native_model = native.finalize(device="cpu")
                np.testing.assert_allclose(
                    imported_model.joint_rest_q.numpy(), native_model.joint_rest_q.numpy(), atol=1e-6
                )

    def test_welded_cables_keep_rest_vectors_and_frames(self):
        """Weld translated rest shapes without changing their lengths or material frames."""
        from pxr import UsdGeom

        stage = self._author_attached_cable_pair(gap=0.0)
        for name, rest, normal in (
            ("CableA", [(10, 0, 1), (10.1, 0, 1), (10.3, 0, 1), (10.6, 0, 1)], (0, 1, 0)),
            ("CableB", [(0, 20, 1), (0, 20.2, 1), (0, 20.4, 1), (0, 20.6, 1)], (0, 0, 1)),
        ):
            curves = UsdGeom.BasisCurves(stage.GetPrimAtPath(f"/World/{name}"))
            curves.CreateNormalsAttr([normal] * 4)
            curves.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
            _author_cable_rest_shape(curves, points=rest, normals=[normal] * 4)
        builder = newton.ModelBuilder()
        result = builder.add_usd(stage, return_deformable_results=True)
        self.assertIn("graph_component", result["path_cable_attrs"]["/World/CableA"])
        a = result["path_cable_map"]["/World/CableA"][0]
        b = result["path_cable_map"]["/World/CableB"][0]
        lengths = [2 * float(builder.shape_scale[builder.body_shapes[body][0]][1]) for body in a + b]
        np.testing.assert_allclose(lengths, [0.1, 0.2, 0.3, 0.2, 0.2, 0.2], atol=2e-6)
        np.testing.assert_allclose(
            np.asarray(builder.body_mass)[a + b], math.pi * np.array([0.01, 0.02, 0.03, 0.02, 0.02, 0.02]), atol=1e-6
        )

        turn = wp.quat_from_axis_angle(wp.vec3(0, 1, 0), math.pi / 2)
        initial_b = wp.quat_from_axis_angle(wp.vec3(1, 0, 0), math.pi / 2) * turn
        rest_b = wp.quat_from_matrix(wp.mat33(-1, 0, 0, 0, 0, 1, 0, 1, 0))
        native = newton.ModelBuilder()
        native.add_rod(
            rod=newton.Rod(
                [(0, 0, 1), (0.1, 0, 1), (0.2, 0, 1), (0.3, 0, 1), (0.1, 0, 1), (0.2, 0, 1), (0.3, 0, 1)],
                edges=[(0, 1), (1, 2), (2, 3), (0, 4), (4, 5), (5, 6)],
                quaternions=[turn] * 3 + [initial_b] * 3,
                rest_points=[(0, 0, 0), (0.1, 0, 0), (0.3, 0, 0), (0.6, 0, 0), (0, 0.2, 0), (0, 0.4, 0), (0, 0.6, 0)],
                rest_quaternions=[turn] * 3 + [rest_b] * 3,
                radius=0.01,
            )
        )
        np.testing.assert_allclose(builder.body_q, native.body_q, atol=1e-6)
        np.testing.assert_allclose(builder.joint_rest_q, native.joint_rest_q, atol=1e-6)

    def test_welded_cable_normals_follow_merged_tangents(self):
        """Keep authored normals when an accepted weld moves one endpoint slightly."""
        from pxr import UsdGeom

        stage = self._author_attached_cable_pair(gap=0.0009)
        for name, y in (("CableA", 0.0), ("CableB", 0.0009)):
            curves = UsdGeom.BasisCurves(stage.GetPrimAtPath(f"/World/{name}"))
            curves.GetPointsAttr().Set([(x, y, 1.0) for x in (0.0, 0.005, 0.01, 0.015)])
            curves.CreateNormalsAttr([(0, 0, 1)] * 4)
            curves.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        builder = newton.ModelBuilder()
        result = builder.add_usd(stage, return_deformable_results=True)
        bodies = result["path_cable_map"]["/World/CableB"][0]
        self.assertIn("graph_component", result["path_cable_attrs"]["/World/CableB"])
        rotation = wp.transform_get_rotation(builder.body_q[bodies[0]])
        np.testing.assert_allclose(
            wp.quat_rotate(rotation, wp.vec3(0, 0, 1)), wp.normalize(wp.vec3(0.005, 0.0009, 0)), atol=1e-6
        )
        np.testing.assert_allclose(wp.quat_rotate(rotation, wp.vec3(0, 1, 0)), [0, 0, 1], atol=1e-6)

    def test_welded_cable_does_not_hide_nonfinite_source_points(self):
        """Skip a bad source curve even when its invalid point would be merged away."""
        from pxr import UsdGeom

        stage = self._author_attached_cable_pair(gap=0.0)
        UsdGeom.BasisCurves(stage.GetPrimAtPath("/World/CableB")).GetPointsAttr().Set(
            [(math.nan, 0, 1), (0.1, 0, 1), (0.2, 0, 1), (0.3, 0, 1)]
        )
        builder = newton.ModelBuilder()
        with self.assertWarnsRegex(UserWarning, "CableB.*non-finite"):
            result = builder.add_usd(stage, return_deformable_results=True)
        self.assertEqual(builder.body_count, 3)
        self.assertIn("/World/CableA", result["path_cable_map"])
        self.assertNotIn("/World/CableB", result["path_cable_map"])

    def test_cable_bad_initial_normal_keeps_other_authored_frames(self):
        """Keep per-segment normal fallbacks silent on cables without rest attributes."""
        from pxr import UsdGeom

        for mode in ("single", "periodic", "rooted", "welded", "mixed_rest"):
            for bad_normal in ((0, 0, 0), (0, 0, 1)):
                with self.subTest(mode=mode, normal=bad_normal):
                    stage = _deformable_stage()
                    curves = _add_cable_curve(
                        stage, "/World/Cable", [(0, 0, 0), (0, 0, 0.1), (0, 0, 0.2)], periodic=mode == "periodic"
                    )
                    curves.CreateNormalsAttr([(1, 0, 0), bad_normal, (0, 1, 0)])
                    curves.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
                    if mode == "rooted":
                        _add_physics_attachment(
                            stage,
                            "/World/Anchor",
                            src0="/World/Cable",
                            type0="point",
                            indices0=[0],
                            coords1=[(0, 0, 0)],
                        )
                    elif mode in ("welded", "mixed_rest"):
                        other = _add_cable_curve(stage, "/World/Other", [(0, 0, 0), (0.1, 0, 0), (0.2, 0, 0)])
                        if mode == "mixed_rest":
                            _author_cable_rest_shape(
                                other, points=[(0, 0, 0), (0.05, 0, 0), (0.1, 0, 0)], normals=[(0, 0, 1)] * 3
                            )
                        _add_physics_attachment(
                            stage,
                            "/World/Weld",
                            src0="/World/Cable",
                            type0="point",
                            indices0=[0],
                            src1="/World/Other",
                            type1="point",
                            indices1=[0],
                        )
                    builder = newton.ModelBuilder()
                    with warnings.catch_warnings():
                        warnings.simplefilter("error", UserWarning)
                        result = builder.add_usd(stage, return_deformable_results=True)
                    if mode in ("welded", "mixed_rest"):
                        self.assertIn("graph_component", result["path_cable_attrs"]["/World/Cable"])
                        other_bodies = result["path_cable_map"]["/World/Other"][0]
                        shapes = [builder.body_shapes[body][0] for body in other_bodies]
                        np.testing.assert_allclose(
                            np.asarray(builder.shape_scale)[shapes, 1],
                            0.025 if mode == "mixed_rest" else 0.05,
                            atol=1e-6,
                        )
                    elif mode == "rooted":
                        joint = result["path_attachment_map"]["/World/Anchor"][0]
                        self.assertGreaterEqual(builder.joint_articulation[joint], 0)
                    bodies = result["path_cable_map"]["/World/Cable"][0]
                    for body, expected in zip(bodies[:2], ([1, 0, 0], [0, 1, 0]), strict=True):
                        rotation = wp.transform_get_rotation(builder.body_q[body])
                        np.testing.assert_allclose(wp.quat_rotate(rotation, wp.vec3(0, 1, 0)), expected, atol=1e-6)
                    joint = next(j for j, child in enumerate(builder.joint_child) if child == bodies[1])
                    q = builder.joint_q_start[joint]
                    np.testing.assert_allclose(
                        builder.joint_rest_q[q : q + 7], [0, 0, 0, 0, 0, math.sqrt(0.5), math.sqrt(0.5)], atol=1e-6
                    )

    def test_cable_rest_volume_mass_precedence(self):
        """Use rest volumes for mass weights while preserving explicit segment masses."""
        for mode, values, expected in (
            ("constant", [6.0], [2.0, 4.0]),
            ("curve", [9.0], [3.0, 6.0]),
            ("segment", [4.0, 5.0], [4.0, 5.0]),
            ("point", [1.0, 2.0, 3.0], [5.0 / 3.0, 13.0 / 3.0]),
            ("body", [12.0], [4.0, 8.0]),
        ):
            with self.subTest(mode=mode):
                stage = _deformable_stage()
                curves = _add_cable_curve(stage, "/World/Cable", [(0, 0, 0), (0, 0, 0.4), (0, 0, 0.8)])
                _author_cable_rest_shape(curves, points=[(0, 0, 0), (0, 0, 0.1), (0, 0, 0.3)])
                _apply_deformable_body_api(curves.GetPrim(), mass=12.0, density=500.0)
                if mode != "body":
                    _author_deformable_element_array(curves.GetPrim(), "masses", values, mode)
                builder = newton.ModelBuilder()
                result = builder.add_usd(stage, return_deformable_results=True)
                bodies = result["path_cable_map"]["/World/Cable"][0]
                np.testing.assert_allclose(np.asarray(builder.body_mass)[bodies], expected, rtol=1e-6)
                self.assertTrue(np.isfinite(np.asarray(builder.body_inertia)[bodies]).all())
                self.assertTrue(np.isfinite(np.asarray(builder.body_inv_inertia)[bodies]).all())

    def test_periodic_cable_rest_shape_matches_native_rod(self):
        """Keep the closing segment and its rest rotation on a stretched periodic cable."""
        from pxr import UsdGeom

        stage = _deformable_stage()
        initial = [(0, 0, 0), (0, 0, 0.2), (0.2, 0, 0)]
        rest = [(0, 0, 0), (0, 0, 0.1), (0.1, 0, 0)]
        curves = _add_cable_curve(stage, "/World/Cable", initial, periodic=True)
        curves.CreateNormalsAttr([(0, 1, 0)] * 3)
        curves.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        _author_cable_rest_shape(curves, points=rest)
        frames = [wp.quat_from_axis_angle(wp.vec3(0, 1, 0), angle) for angle in (0.0, 3 * math.pi / 4, -math.pi / 2)]
        native = newton.ModelBuilder()
        _, native_joints = native.add_rod(
            rod=newton.Rod(
                [*initial, initial[0]],
                quaternions=frames,
                rest_points=[*rest, rest[0]],
                rest_quaternions=frames,
                radius=0.01,
                closed=True,
            )
        )
        builder = newton.ModelBuilder()
        result = builder.add_usd(stage, return_deformable_results=True)
        bodies, joints = result["path_cable_map"]["/World/Cable"]
        self.assertEqual(len(bodies), 3)
        self.assertEqual(len(joints), 3)
        self.assertEqual(builder.joint_articulation[joints[-1]], -1)
        np.testing.assert_allclose(builder.body_q, native.body_q, atol=1e-6)
        np.testing.assert_allclose(builder.shape_scale, native.shape_scale, atol=1e-6)
        np.testing.assert_allclose(builder.joint_rest_q, native.joint_rest_q, atol=1e-6)
        np.testing.assert_allclose(builder.joint_X_p[joints[-1]], native.joint_X_p[native_joints[-1]], atol=1e-6)

    def test_cable_rest_arrays_keep_multi_curve_offsets(self):
        """Keep later rest points, normals, and masses aligned after skipping a curve."""

        stage = _deformable_stage()
        curves = _add_cable_curve(stage, "/World/Cable", [(0, 0, 0)] * 2 + [(0, 0, 0), (0, 0, 0.4), (0, 0, 0.8)])
        curves.CreateCurveVertexCountsAttr([2, 3])
        _author_cable_rest_shape(
            curves,
            points=[(0, 0, 0)] * 2 + [(0, 0, 0), (0, 0, 0.1), (0, 0, 0.3)],
            normals=[(0, 0, 0)] * 2 + [(0, 1, 0), (1, 0, 0), (0, 0, 0)],
        )
        _author_deformable_element_array(curves.GetPrim(), "masses", [99, 2, 3], "segment")
        builder = newton.ModelBuilder()
        with self.assertWarnsRegex(UserWarning, "curve 0 has 2 points"):
            result = builder.add_usd(stage, return_deformable_results=True)
        bodies, joints = result["path_cable_map"]["/World/Cable"]
        np.testing.assert_allclose(np.asarray(builder.body_mass)[bodies], [2, 3])
        shapes = [builder.body_shapes[body][0] for body in bodies]
        np.testing.assert_allclose(np.asarray(builder.shape_scale)[shapes, 1], [0.05, 0.1], atol=1e-6)
        q = builder.joint_q_start[joints[0]]
        np.testing.assert_allclose(
            builder.joint_rest_q[q : q + 7], [0, 0, 0, 0, 0, -math.sqrt(0.5), math.sqrt(0.5)], atol=1e-6
        )

    def test_cable_bad_rest_normals_preserve_rest_points(self):
        """Keep valid rest lengths when rest normals need a fallback."""
        from pxr import Sdf, UsdGeom

        for bad in ([(0, 1, 0)], [(0, 0, 0)] * 3, [(0, 0, 1)] * 3, [(math.nan, 1, 0)] * 3, ["abc"] * 3):
            with self.subTest(normals=bad):
                stage = _deformable_stage()
                curves = _add_cable_curve(stage, "/World/Cable", [(0, 0, 0), (0, 0, 0.4), (0, 0, 0.8)])
                curves.CreateNormalsAttr([(0, 1, 0)] * 3)
                curves.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
                _author_cable_rest_shape(curves, points=[(0, 0, 0), (0, 0, 0.1), (0, 0, 0.3)])
                normal_type = (
                    Sdf.ValueTypeNames.StringArray if isinstance(bad[0], str) else Sdf.ValueTypeNames.Normal3fArray
                )
                curves.GetPrim().CreateAttribute("physics:restNormals", normal_type).Set(bad)
                builder = newton.ModelBuilder()
                with self.assertWarnsRegex(UserWarning, "restNormals"):
                    result = builder.add_usd(stage, return_deformable_results=True)
                bodies, joints = result["path_cable_map"]["/World/Cable"]
                shapes = [builder.body_shapes[body][0] for body in bodies]
                np.testing.assert_allclose(np.asarray(builder.shape_scale)[shapes, 1], [0.05, 0.1], atol=1e-6)
                q = builder.joint_q_start[joints[0]]
                np.testing.assert_allclose(builder.joint_rest_q[q : q + 7], [0, 0, 0, 0, 0, 0, 1], atol=1e-6)

    def test_cable_rest_shape_uses_full_affine_transform(self):
        """Match baked rest geometry under scale, shear, reflection, and an import transform."""
        from pxr import Gf, Sdf, UsdGeom

        transform = Gf.Matrix4d(2, 0, 0.3, 0, 0, -3, 0, 0, 0, 0.5, 4, 0, 1, 2, 3, 1)
        initial = [(0, 0, 0), (0, 0, 0.2), (0, 0, 0.4)]
        rest = [(0, 0, 0), (0.1, 0, 0), (0.1, 0.2, 0)]
        transformed_rest = np.array([transform.Transform(Gf.Vec3d(*p)) for p in rest])
        # Non-unit stage metadata warns; it does not scale imported points.
        expected_lengths = np.linalg.norm(np.diff(transformed_rest, axis=0), axis=1)
        for explicit_rest_normals in (False, True):
            with self.subTest(explicit_rest_normals=explicit_rest_normals):
                director = np.array(transform.TransformDir(Gf.Vec3d(0, 0, 1) if explicit_rest_normals else Gf.Vec3d(1)))
                frames = []
                for segment in np.diff(transformed_rest, axis=0):
                    tangent = segment / np.linalg.norm(segment)
                    x_axis = np.cross(director, tangent)
                    x_axis /= np.linalg.norm(x_axis)
                    frames.append(np.column_stack((x_axis, np.cross(tangent, x_axis), tangent)))
                expected_rotation = frames[0].T @ frames[1]
                builders = []
                for baked in (False, True):
                    stage = _deformable_stage(up_axis="y")
                    UsdGeom.SetStageMetersPerUnit(stage, 0.01)
                    parent = UsdGeom.Xform.Define(stage, "/World")
                    if not baked:
                        parent.AddTransformOp().Set(transform)
                    points = [tuple(transform.Transform(Gf.Vec3d(*p))) for p in initial] if baked else initial
                    rest_points = [tuple(transform.Transform(Gf.Vec3d(*p))) for p in rest] if baked else rest
                    normal = tuple(transform.TransformDir(Gf.Vec3d(1, 1, 1))) if baked else (1, 1, 1)
                    rest_normal = tuple(transform.TransformDir(Gf.Vec3d(0, 0, 1))) if baked else (0, 0, 1)
                    curves = _add_cable_curve(stage, "/World/Cable", points, density=1000.0)
                    primvar = UsdGeom.PrimvarsAPI(curves).CreatePrimvar(
                        "normals", Sdf.ValueTypeNames.Normal3fArray, UsdGeom.Tokens.vertex
                    )
                    primvar.Set([normal])
                    primvar.SetIndices([0, 0, 0])
                    _author_cable_rest_shape(
                        curves, points=rest_points, normals=[rest_normal] * 3 if explicit_rest_normals else None
                    )
                    builder = newton.ModelBuilder()
                    with self.assertWarnsRegex(UserWarning, "non-unit linear units"):
                        result = builder.add_usd(
                            stage,
                            xform=wp.transform(wp.vec3(0.2, -0.3, 0.4), wp.quat_from_axis_angle(wp.vec3(0, 0, 1), 0.3)),
                            return_deformable_results=True,
                        )
                    builders.append(builder)
                    np.testing.assert_allclose(
                        2 * np.asarray(builder.shape_scale)[:, 1], expected_lengths, rtol=2e-5, atol=1e-8
                    )
                    joint = result["path_cable_map"]["/World/Cable"][1][0]
                    q = builder.joint_q_start[joint]
                    rotation = wp.quat_to_matrix(wp.quat(*builder.joint_rest_q[q + 3 : q + 7]))
                    np.testing.assert_allclose(np.asarray(rotation).reshape(3, 3), expected_rotation, atol=2e-5)
                for attribute in ("body_q", "shape_scale", "body_mass", "joint_rest_q", "joint_X_p", "joint_X_c"):
                    np.testing.assert_allclose(
                        getattr(builders[0], attribute), getattr(builders[1], attribute), atol=2e-5, err_msg=attribute
                    )

    def test_cable_rest_shape_recovers_in_vbd(self):
        """Relax individual and welded cables while leaving a rest-state control still."""
        from pxr import UsdGeom, UsdPhysics, UsdShade

        bend, twist = 0.25, 0.2
        rest = [(0, 0, 0), (0, 0, 0.1), (0.1 * math.sin(bend), 0, 0.1 + 0.1 * math.cos(bend))]
        rest_rotation = wp.quat_from_axis_angle(wp.vec3(0, 1, 0), bend) * wp.quat_from_axis_angle(
            wp.vec3(0, 0, 1), twist
        )
        rest_normals = [(0, 1, 0), tuple(wp.quat_rotate(rest_rotation, wp.vec3(0, 1, 0))), (0, 1, 0)]
        for device in get_test_devices():
            for relaxed, welded in ((False, False), (True, False), (False, True)):
                with self.subTest(device=device, relaxed=relaxed, welded=welded):
                    stage = _deformable_stage()
                    UsdPhysics.Scene.Get(stage, "/PhysicsScene").CreateGravityMagnitudeAttr(0.0)
                    initial = rest if relaxed else [(0, 0, 0), (0, 0, 0.12), (0, 0, 0.24)]
                    curves = _add_cable_curve(stage, "/World/Cable", initial, collision=False)
                    curves.CreateNormalsAttr(rest_normals if relaxed else [(0, 1, 0)] * 3)
                    curves.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
                    _author_cable_rest_shape(curves, points=rest, normals=rest_normals)
                    material = _bind_deformable_material(
                        stage,
                        curves.GetPrim(),
                        "/World/Material",
                        density=1000.0,
                        curvesStretchStiffness=10.0,
                        curvesShearStiffness=10.0,
                        curvesBendStiffness=0.02,
                        curvesTwistStiffness=0.02,
                    )
                    _author_newton_curve_damping(
                        material,
                        curvesStretchDamping=0.1,
                        curvesShearDamping=0.1,
                        curvesBendDamping=0.001,
                        curvesTwistDamping=0.001,
                    )
                    if welded:
                        branch = _add_cable_curve(
                            stage, "/World/Branch", [(x, -z, y) for x, y, z in initial], collision=False
                        )
                        branch.CreateNormalsAttr([(0, 0, 1)] * 3)
                        branch.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
                        _author_cable_rest_shape(
                            branch,
                            points=[(x, -z, y) for x, y, z in rest],
                            normals=[(x, -z, y) for x, y, z in rest_normals],
                        )
                        UsdShade.MaterialBindingAPI.Apply(branch.GetPrim()).Bind(material, materialPurpose="physics")
                        _add_physics_attachment(
                            stage,
                            "/World/Weld",
                            src0="/World/Cable",
                            type0="point",
                            indices0=[0],
                            src1="/World/Branch",
                            type1="point",
                            indices1=[0],
                        )
                    builder = newton.ModelBuilder()
                    result = builder.add_usd(stage, return_deformable_results=True)
                    bodies = result["path_cable_map"]["/World/Cable"][0]
                    if welded:
                        self.assertIn("graph_component", result["path_cable_attrs"]["/World/Cable"])
                    joints = [j for j, kind in enumerate(builder.joint_type) if kind == newton.JointType.ROD]
                    builder.color()
                    model = builder.finalize(device=device)
                    state, next_state = model.state(), model.state()
                    control = model.control()
                    solver = newton.solvers.SolverVBD(model, iterations=5)
                    initial_body_q = state.body_q.numpy().copy()
                    for _ in range(1 if relaxed else 120):
                        state.clear_forces()
                        solver.step(state, next_state, control, None, 1.0 / 240.0)
                        state, next_state = next_state, state
                    poses = state.body_q.numpy()
                    self.assertTrue(np.isfinite(poses).all())
                    if relaxed:
                        np.testing.assert_allclose(poses, initial_body_q, atol=2e-5)
                    else:
                        for joint in joints:
                            parent = wp.transform(*poses[builder.joint_parent[joint]]) * builder.joint_X_p[joint]
                            child = wp.transform(*poses[builder.joint_child[joint]]) * builder.joint_X_c[joint]
                            gap = wp.length(wp.transform_get_translation(child) - wp.transform_get_translation(parent))
                            self.assertLess(float(gap), 0.005)
                        joint = next(j for j in joints if builder.joint_child[j] == bodies[1])
                        parent = wp.transform(*poses[bodies[0]]) * builder.joint_X_p[joint]
                        child = wp.transform(*poses[bodies[1]]) * builder.joint_X_c[joint]
                        relative = wp.quat_inverse(wp.transform_get_rotation(parent)) * wp.transform_get_rotation(child)
                        error = wp.quat_inverse(rest_rotation) * relative
                        self.assertLess(float(wp.length(wp.vec3(error[0], error[1], error[2]))), 0.04)

    def test_cable_rest_length_from_rest_shape_points(self):
        """Verify ``restShapePoints`` supplies each rod joint's local dual rest length.

        A degenerate rest segment discards the whole curve's rest shape with a warning, leaving
        the joints normalized by their current lengths.
        """
        from pxr import Sdf, Usd

        stage = _deformable_stage(up_axis="y")
        # Current points: 0.2-long segments (a stretched state).
        pts = [(0.0, 0.0, 1.0), (0.2, 0.0, 1.0), (0.4, 0.0, 1.0), (0.6, 0.0, 1.0)]
        curves = _add_cable_curve(stage, "/World/Cable", pts)
        # Rest centerline: graded 0.1/0.2/0.3 segments, so each joint's dual length is distinct
        # and differs from the rest mean (0.2) as well as from the deformed lengths.
        rest = [(0.0, 0.0, 1.0), (0.1, 0.0, 1.0), (0.3, 0.0, 1.0), (0.6, 0.0, 1.0)]
        curves.GetPrim().CreateAttribute("physics:restShapePoints", Sdf.ValueTypeNames.Point3fArray).Set(rest)
        curves.GetPrim().GetAttribute("physics:restShapePoints").Set(
            [(0.0, 0.0, 1.0), (0.4, 0.0, 1.0), (0.8, 0.0, 1.0), (1.2, 0.0, 1.0)],
            Usd.TimeCode(1.0),
        )
        stretch = 200.0
        _bind_deformable_material(
            stage,
            curves.GetPrim(),
            "/World/CableMat",
            curvesStretchStiffness=stretch,
        )

        builder = newton.ModelBuilder()
        result = builder.add_usd(stage, return_deformable_results=True)
        joints = result["path_cable_map"]["/World/Cable"][1]
        # Dual lengths of the rest polyline. Both differ from the 0.2 deformed segments and from
        # the 0.2 rest mean, so this also pins the normalization to each joint's own neighbors.
        for joint, joint_length in zip(joints, (0.15, 0.25), strict=True):
            expected = stretch / joint_length
            dof0 = builder.joint_qd_start[joint]
            self.assertAlmostEqual(builder.joint_target_ke[dof0 + 2], expected, delta=expected * 1.0e-3)

        # An invalid rest segment cannot normalize stiffness, so the curve falls back to its
        # current lengths (a uniform 0.2 here) and reports the discard.
        malformed_rest_shapes = {
            "zero_length": [(0.0, 0.0, 1.0), (0.1, 0.0, 1.0), (0.1, 0.0, 1.0), (0.4, 0.0, 1.0)],
            "non_finite": [(0.0, 0.0, 1.0), (math.nan, 0.0, 1.0), (0.2, 0.0, 1.0), (0.4, 0.0, 1.0)],
        }
        for case, malformed_rest in malformed_rest_shapes.items():
            with self.subTest(rest_shape=case):
                stage = _deformable_stage(up_axis="y")
                curves = _add_cable_curve(stage, "/World/Flat", pts)
                curves.GetPrim().CreateAttribute("physics:restShapePoints", Sdf.ValueTypeNames.Point3fArray).Set(
                    malformed_rest
                )
                _bind_deformable_material(
                    stage,
                    curves.GetPrim(),
                    "/World/FlatMat",
                    curvesStretchStiffness=stretch,
                )
                builder = newton.ModelBuilder()
                with self.assertWarnsRegex(UserWarning, "non-finite or zero-length segment"):
                    result = builder.add_usd(stage, return_deformable_results=True)
                joints = result["path_cable_map"]["/World/Flat"][1]
                expected = stretch / 0.2
                for joint in joints:
                    dof0 = builder.joint_qd_start[joint]
                    self.assertAlmostEqual(builder.joint_target_ke[dof0 + 2], expected, delta=expected * 1.0e-3)

    def test_non_linear_curve_is_skipped(self):
        """A non-linear (cubic) curve-deformable warns and is skipped (cable import is linear-only)."""
        from pxr import UsdGeom

        stage = _deformable_stage(up_axis="y")
        curves = UsdGeom.BasisCurves.Define(stage, "/World/Cubic")
        curves.CreateTypeAttr().Set(UsdGeom.Tokens.cubic)
        curves.CreatePointsAttr([(0.0, 0.0, 1.0), (0.1, 0.0, 1.0), (0.2, 0.0, 1.0), (0.3, 0.0, 1.0)])
        curves.CreateCurveVertexCountsAttr([4])
        curves.GetPrim().AddAppliedSchema("PhysicsCurvesDeformableSimAPI")

        builder = newton.ModelBuilder()
        with self.assertWarnsRegex(UserWarning, "non-linear"):
            builder.add_usd(stage)
        self.assertEqual(group_labels(builder, "cable"), [])
        self.assertEqual(builder.body_count, 0)

    def test_cable_material_without_family_api_is_ignored(self):
        """Verify that a physics-bound material without the curve family API is ignored.

        Require PhysicsCurvesDeformableMaterialAPI before reading cable material values or
        Newton curve damping or relaxation.
        """
        from pxr import Gf, Sdf, UsdShade

        stage = _deformable_stage(up_axis="y")
        pts = [(0.0, 0.0, 1.0), (0.1, 0.0, 1.0), (0.2, 0.0, 1.0), (0.3, 0.0, 1.0)]
        curves = _add_cable_curve(stage, "/World/Cable", pts, thickness=None)
        # Material carries cable-shaped attributes but does NOT declare the family API.
        mat = UsdShade.Material.Define(stage, "/World/Mat")
        mat.GetPrim().AddAppliedSchema("NewtonCurvesDeformableMaterialAPI")
        mat.GetPrim().CreateAttribute("physics:curvesStretchStiffness", Sdf.ValueTypeNames.Float).Set(200.0)
        mat.GetPrim().CreateAttribute("physics:curvesThickness", Sdf.ValueTypeNames.Float).Set(0.02)
        mat.GetPrim().CreateAttribute("newton:curvesStretchDamping", Sdf.ValueTypeNames.Float).Set(20.0)
        mat.GetPrim().AddAppliedSchema("NewtonVbdCurvesMaterialAPI")
        relaxation_time = mat.GetPrim().CreateAttribute("newton:vbd:rod:relaxationTime", Sdf.ValueTypeNames.Float4)
        relaxation_time.Set(Gf.Vec4f(0.25, 0, 0, 0))
        UsdShade.MaterialBindingAPI.Apply(curves.GetPrim()).Bind(mat, materialPurpose="physics")
        second = _add_cable_curve(stage, "/World/Second", pts, thickness=None)
        UsdShade.MaterialBindingAPI.Apply(second.GetPrim()).Bind(mat, materialPurpose="physics")

        builder = newton.ModelBuilder()
        newton.solvers.SolverVBD.register_custom_attributes(builder)
        with self.assertLogs("newton", level="WARNING") as logs:
            result = builder.add_usd(stage, return_deformable_results=True)
        self.assertEqual(len(logs.records), 1)
        self.assertIn("/World/Mat: ignoring newton:vbd:rod:relaxationTime", logs.output[0])
        self.assertIn("Apply PhysicsCurvesDeformableMaterialAPI", logs.output[0])
        # Without the family API the material is ignored: no attrs, default rod stiffness.
        self.assertEqual(result["path_cable_attrs"]["/World/Cable"]["material"], {})
        self.assertEqual(builder.rod_material_count, 0)
        joint = result["path_cable_map"]["/World/Cable"][1][0]
        dof0 = builder.joint_qd_start[joint]
        self.assertEqual(builder.joint_target_ke[dof0 + 2], 1.0e5)  # add_rod default stretch stiffness
        self.assertEqual(builder.joint_target_kd[dof0 + 2], 0.0)

        relaxation_time.Block()
        builder = newton.ModelBuilder()
        newton.solvers.SolverVBD.register_custom_attributes(builder)
        with self.assertNoLogs("newton", level="WARNING"):
            builder.add_usd(stage)

    def test_geometry_authored_material_attrs_warn_on_standalone_import(self):
        """Verify that standalone import warns about and ignores geometry-authored material attributes."""
        from pxr import Sdf

        stage = _deformable_stage(up_axis="y")
        pts = [(0.0, 0.0, 1.0), (0.1, 0.0, 1.0), (0.2, 0.0, 1.0), (0.3, 0.0, 1.0)]
        curves = _add_cable_curve(stage, "/World/Cable", pts)
        # curvesStretchStiffness belongs on the bound material, not the curve geometry.
        curves.GetPrim().CreateAttribute("physics:curvesStretchStiffness", Sdf.ValueTypeNames.Float).Set(500.0)
        curves.GetPrim().CreateAttribute("newton:curvesStretchDamping", Sdf.ValueTypeNames.Float).Set(50.0)

        builder = newton.ModelBuilder()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            builder.add_usd(stage)
        messages = [str(item.message) for item in caught]
        self.assertTrue(any("physics:curvesStretchStiffness" in message for message in messages))
        self.assertTrue(any("newton:curvesStretchDamping" in message for message in messages))

    def test_geometry_authored_material_attrs_warn_on_welded_import(self):
        """Verify that welded import warns about and ignores geometry-authored material attributes."""
        from pxr import Sdf

        stage = self._author_attached_cable_pair(gap=0.0)
        prim = stage.GetPrimAtPath("/World/CableA")
        prim.CreateAttribute("physics:curvesStretchStiffness", Sdf.ValueTypeNames.Float).Set(500.0)
        prim.CreateAttribute("newton:curvesStretchDamping", Sdf.ValueTypeNames.Float).Set(50.0)

        builder = newton.ModelBuilder()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = builder.add_usd(stage, return_deformable_results=True)

        messages = [str(item.message) for item in caught]
        self.assertTrue(any("physics:curvesStretchStiffness" in message for message in messages))
        self.assertTrue(any("newton:curvesStretchDamping" in message for message in messages))
        self.assertIn("graph_component", result["path_cable_attrs"]["/World/CableA"])

    def test_cable_resolved_density_reports_proposal_fallback(self):
        """Report the proposal's final density fallback when density is unauthored."""
        stage = _deformable_stage(up_axis="y")
        pts = [(0.0, 0.0, 1.0), (0.1, 0.0, 1.0), (0.2, 0.0, 1.0), (0.3, 0.0, 1.0)]
        _add_cable_curve(stage, "/World/Cable", pts)

        builder = newton.ModelBuilder()
        result = builder.add_usd(stage, return_deformable_results=True)
        attrs = result["path_cable_attrs"]["/World/Cable"]
        self.assertEqual(attrs["resolved_density"], 1000.0)

    @staticmethod
    def _author_two_curve_prim_with_masses(vertex_counts, masses):
        """Author a two-curve BasisCurves prim (one 2-point curve the importer skips, one
        4-point curve) with a physics:masses array; returns the stage."""
        from pxr import Sdf, UsdGeom

        stage = _deformable_stage()
        curves = UsdGeom.BasisCurves.Define(stage, "/World/Cable")
        curves.CreateTypeAttr().Set(UsdGeom.Tokens.linear)
        short = [(0.0, 1.0, 1.0), (0.1, 1.0, 1.0)]
        long = [(0.0, 0.0, 1.0), (0.1, 0.0, 1.0), (0.2, 0.0, 1.0), (0.3, 0.0, 1.0)]
        pts = long + short if vertex_counts == [4, 2] else short + long
        curves.CreatePointsAttr(pts)
        curves.CreateCurveVertexCountsAttr(vertex_counts)
        curves.GetPrim().AddAppliedSchema("PhysicsCurvesDeformableSimAPI")
        curves.GetPrim().CreateAttribute("physics:masses", Sdf.ValueTypeNames.FloatArray).Set(masses)
        curves.GetPrim().CreateAttribute("physics:masses:elementType", Sdf.ValueTypeNames.Token).Set("point")
        return stage

    def test_skipped_first_curve_masses_use_absolute_offsets(self):
        """Use absolute authored offsets when converting point masses on a retained curve."""

        # The imported curve's points are authored at offsets 2..5.
        stage = self._author_two_curve_prim_with_masses([2, 4], [9.0, 9.0, 1.0, 2.0, 2.0, 1.0])

        builder = newton.ModelBuilder()
        with self.assertWarnsRegex(UserWarning, "skipping that curve"):
            builder.add_usd(stage)
        b0, b1 = group_range(builder, "cable", "/World/Cable", "body")
        # The full-length array is converted for the retained curve. Its uniform segment volumes
        # produce [2, 2, 2]; the 9.0 entries belong to the skipped curve and must not leak in.
        masses = [builder.body_mass[b] for b in range(b0, b1)]
        np.testing.assert_allclose(masses, [2.0, 2.0, 2.0], atol=1e-6)

    def test_cable_masses_malformed_length_warns_and_ignored(self):
        """Verify that wrong-length point masses warn and use the density fallback.

        Reject arrays sized against only retained curve points or any count other than
        the authored point count, without raising IndexError.
        """
        from pxr import Sdf

        with self.subTest(malformed="matches_imported_count_only"):
            # Length 4 matches the imported curve's points but not the 6 authored points, so
            # it cannot be indexed by authored offset and is rejected with a warning.
            stage = self._author_two_curve_prim_with_masses([2, 4], [1.0] * 4)

            builder = newton.ModelBuilder()
            with self.assertWarnsRegex(UserWarning, r"element type 'point' count 6"):
                builder.add_usd(stage)
            b0, b1 = group_range(builder, "cable", "/World/Cable", "body")
            self.assertEqual(b1 - b0, 3)

        with self.subTest(malformed="simple_length_mismatch"):

            def total_cable_mass(masses=None):
                stage = _deformable_stage(up_axis="y")
                pts = [(0.0, 0.0, 1.0), (0.1, 0.0, 1.0), (0.2, 0.0, 1.0), (0.3, 0.0, 1.0)]  # 4 points
                curves = _add_cable_curve(stage, "/World/Cable", pts)
                if masses is not None:
                    curves.GetPrim().CreateAttribute("physics:masses", Sdf.ValueTypeNames.FloatArray).Set(masses)
                    curves.GetPrim().CreateAttribute("physics:masses:elementType", Sdf.ValueTypeNames.Token).Set(
                        "point"
                    )
                builder = newton.ModelBuilder()
                builder.add_usd(stage)
                b0, b1 = group_range(builder, "cable", "/World/Cable", "body")
                return sum(builder.body_mass[b] for b in range(b0, b1))

            baseline = total_cable_mass()
            with self.assertWarnsRegex(UserWarning, r"element type 'point' count 4"):
                mismatched = total_cable_mass(masses=[1.0, 2.0, 3.0])  # length 3 != 4 points
            self.assertAlmostEqual(mismatched, baseline, places=6)

    def test_cable_per_point_masses_lump_onto_segments(self):
        """Convert point masses through segment volumes while preserving their total."""
        from pxr import Sdf

        stage = _deformable_stage(up_axis="y")
        pts = [(0.0, 0.0, 1.0), (0.1, 0.0, 1.0), (0.2, 0.0, 1.0), (0.3, 0.0, 1.0)]  # 4 points -> 3 segments
        curves = _add_cable_curve(stage, "/World/Cable", pts)
        masses = [10.0, 1.0, 1.0, 1.0]  # front-heavy, length == points
        curves.GetPrim().CreateAttribute("physics:masses", Sdf.ValueTypeNames.FloatArray).Set(masses)
        curves.GetPrim().CreateAttribute("physics:masses:elementType", Sdf.ValueTypeNames.Token).Set("point")

        builder = newton.ModelBuilder()
        builder.add_usd(stage)
        b0, b1 = group_range(builder, "cable", "/World/Cable", "body")
        seg_masses = [builder.body_mass[b] for b in range(b0, b1)]
        # For uniform segment volumes, the proposal's point-to-element conversion is equivalent
        # to splitting interior control-volume mass between adjacent segments.
        self.assertEqual(len(seg_masses), 3)
        self.assertAlmostEqual(seg_masses[0], 10.0 + 0.5, places=4)
        self.assertAlmostEqual(seg_masses[1], 0.5 + 0.5, places=4)
        self.assertAlmostEqual(seg_masses[2], 0.5 + 1.0, places=4)
        # Total is preserved and the front-heavy profile survives (not flattened).
        self.assertAlmostEqual(sum(seg_masses), sum(masses), places=4)
        self.assertGreater(seg_masses[0], seg_masses[2])

    def test_cable_untyped_masses_keep_deprecated_point_lumping(self):
        """Warn and preserve direct point lumping for masses without an element type."""
        from pxr import Sdf

        stage = _deformable_stage(up_axis="y")
        curves = _add_cable_curve(
            stage,
            "/World/Cable",
            [(0.0, 0.0, 1.0), (0.1, 0.0, 1.0), (0.3, 0.0, 1.0), (0.6, 0.0, 1.0)],
        )
        curves.GetPrim().CreateAttribute("physics:masses", Sdf.ValueTypeNames.FloatArray).Set([1.0, 2.0, 3.0, 4.0])

        builder = newton.ModelBuilder()
        with self.assertWarnsRegex(
            DeprecationWarning,
            r"direct point interpretation.*strictly positive.*volume-weighted conversion.*total mass.*distribution",
        ):
            builder.add_usd(stage)
        b0, b1 = group_range(builder, "cable", "/World/Cable", "body")
        np.testing.assert_allclose([builder.body_mass[body] for body in range(b0, b1)], [2.0, 2.5, 5.5])

    def test_cable_body_mass_rescales_total(self):
        """Match a native solid rod for USD body mass, whatever the default shape solidity."""
        stage = _deformable_stage(up_axis="y")
        pts = [(0.0, 0.0, 1.0), (0.1, 0.0, 1.0), (0.2, 0.0, 1.0), (0.3, 0.0, 1.0)]
        curves = _add_cable_curve(stage, "/World/Cable", pts)
        _apply_deformable_body_api(curves.GetPrim(), mass=2.5)
        native = newton.ModelBuilder()
        bodies, _ = native.add_rod(rod=newton.Rod(pts, radius=0.01), total_mass=2.5)

        for is_solid, margin in ((True, 0.0), (False, 0.002), (False, 0.0)):
            with self.subTest(is_solid=is_solid, margin=margin):
                builder = newton.ModelBuilder()
                builder.default_shape_cfg.is_solid = is_solid
                builder.default_shape_cfg.margin = margin
                builder.add_usd(stage)
                b0, b1 = group_range(builder, "cable", "/World/Cable", "body")
                self.assertAlmostEqual(sum(builder.body_mass[b] for b in range(b0, b1)), 2.5, places=4)
                # Cables import solid, keep the requested contact margin, and leave the defaults alone.
                shapes = [builder.body_shapes[b][0] for b in range(b0, b1)]
                self.assertTrue(all(builder.shape_is_solid[shape] for shape in shapes))
                self.assertEqual([builder.shape_margin[shape] for shape in shapes], [margin] * len(shapes))
                self.assertEqual(
                    (builder.default_shape_cfg.is_solid, builder.default_shape_cfg.margin), (is_solid, margin)
                )
                self._assert_matches_native_rod(native, bodies, builder, list(range(b0, b1)))

    def test_per_point_masses_override_proposal_density_with_finite_inertia(self):
        """Apply per-point masses ahead of the proposal density and keep inertia finite."""
        from pxr import Sdf

        stage = _deformable_stage()
        pts = [(0.0, 0.0, 1.0), (0.1, 0.0, 1.0), (0.2, 0.0, 1.0), (0.3, 0.0, 1.0)]
        curves = _add_cable_curve(stage, "/World/Cable", pts)
        curves.GetPrim().CreateAttribute("physics:masses", Sdf.ValueTypeNames.FloatArray).Set([1.0, 1.0, 1.0, 1.0])
        curves.GetPrim().CreateAttribute("physics:masses:elementType", Sdf.ValueTypeNames.Token).Set("point")

        builder = newton.ModelBuilder()
        builder.default_shape_cfg.density = 0.0
        builder.add_usd(stage)

        b0, b1 = group_range(builder, "cable", "/World/Cable", "body")
        self.assertEqual(b1 - b0, 3)
        for b in range(b0, b1):
            self.assertGreater(builder.body_mass[b], 0.0)
            inv = np.array(builder.body_inv_inertia[b])
            self.assertTrue(np.all(np.isfinite(inv)), f"body {b} inv inertia not finite: {inv}")
            self.assertGreater(np.linalg.det(np.array(builder.body_inertia[b]).reshape(3, 3)), 0.0)

    def test_malformed_material_values_warn_and_use_fallbacks(self):
        """Verify that malformed AOUSD and Newton material values warn and use documented fallbacks."""
        stage = _deformable_stage(up_axis="y")
        pts = [(0.0, 0.0, 1.0), (0.1, 0.0, 1.0), (0.2, 0.0, 1.0), (0.3, 0.0, 1.0)]
        curves = _add_cable_curve(stage, "/World/Cable", pts, thickness=None)
        _bind_deformable_material(stage, curves.GetPrim(), "/World/Mat", curvesThickness=-1.0)

        builder = newton.ModelBuilder()
        with self.assertWarnsRegex(UserWarning, "invalid physics:curvesThickness"):
            builder.add_usd(stage)
        self.assertAlmostEqual(float(builder.shape_scale[0][0]), 0.0005, places=6)

        stage = _deformable_stage(up_axis="y")
        curves = _add_cable_curve(stage, "/World/Cable", pts, thickness=None)
        mat = _bind_deformable_material(
            stage,
            curves.GetPrim(),
            "/World/Mat",
            youngsModulus=-1.0,
            curvesStretchStiffness=math.nan,
        )
        _author_deformable_element_array(curves.GetPrim(), "thicknesses", [0.02], "constant")
        _author_newton_curve_damping(
            mat,
            curvesStretchDamping=-1.0,
            curvesShearDamping=math.inf,
            curvesBendDamping=-math.inf,
        )
        builder = newton.ModelBuilder()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            builder.add_usd(stage)
        messages = [str(item.message) for item in caught]
        self.assertTrue(any("invalid physics:youngsModulus" in message for message in messages))
        self.assertTrue(any("invalid physics:curvesStretchStiffness" in message for message in messages))
        self.assertTrue(any("invalid newton:curvesStretchDamping" in message for message in messages))
        self.assertTrue(any("invalid newton:curvesShearDamping" in message for message in messages))
        self.assertFalse(any("invalid newton:curvesBendDamping" in message for message in messages))
        self.assertTrue(all(math.isfinite(value) for value in builder.joint_target_ke))
        self.assertTrue(all(value == 0.0 for value in builder.joint_target_kd))

    def test_non_numeric_material_scalar_warns_and_uses_fallback(self):
        """Warn and derive cable stiffness when a material scalar is non-numeric."""
        from pxr import Sdf

        stage = _deformable_stage()
        curves = _add_cable_curve(
            stage,
            "/World/Cable",
            [(0.0, 0.0, 1.0), (0.1, 0.0, 1.0), (0.2, 0.0, 1.0), (0.3, 0.0, 1.0)],
        )
        material = _bind_deformable_material(stage, curves.GetPrim(), "/World/Mat")
        material.GetPrim().CreateAttribute("physics:youngsModulus", Sdf.ValueTypeNames.Token).Set("bad")

        builder = newton.ModelBuilder()
        with self.assertWarnsRegex(UserWarning, r"/World/Mat.*physics:youngsModulus.*numeric"):
            result = builder.add_usd(stage, return_deformable_results=True)

        cable_joints = result["path_cable_map"]["/World/Cable"][1]
        cable_stiffness = []
        for joint in cable_joints:
            dof_start = builder.joint_qd_start[joint]
            dof_end = builder.joint_qd_start[joint + 1] if joint + 1 < builder.joint_count else len(builder.joint_qd)
            cable_stiffness.extend(builder.joint_target_ke[dof_start:dof_end])
        self.assertTrue(cable_stiffness)
        self.assertTrue(all(math.isfinite(value) and value > 0.0 for value in cable_stiffness))

    def test_cable_density_segment_mass_is_cylinder_not_capsule(self):
        """Match native cylinder-volume mass without counting overlapping capsule caps."""
        r = 0.05
        for rho in (1000.0, 2000.0):
            with self.subTest(density=rho):
                stage = _deformable_stage()
                # Nonuniform segment lengths 0.1 and 0.2; short, thick segments make the
                # spherical-cap bias large (4r/3L = 0.667 -> +67% on the first segment).
                pts = [(0.0, 0.0, 1.0), (0.1, 0.0, 1.0), (0.3, 0.0, 1.0)]
                _add_cable_curve(stage, "/World/Cable", pts, thickness=2.0 * r, density=rho)

                builder = newton.ModelBuilder()
                builder.add_usd(stage)
                b0, b1 = group_range(builder, "cable", "/World/Cable", "body")
                self.assertEqual(b1 - b0, 2)
                for b, seg_len in zip(range(b0, b1), (0.1, 0.2), strict=True):
                    cylinder = rho * math.pi * r * r * seg_len
                    capsule = cylinder + rho * (4.0 / 3.0) * math.pi * r**3
                    self.assertAlmostEqual(builder.body_mass[b], cylinder, delta=cylinder * 1e-3)
                    self.assertNotAlmostEqual(builder.body_mass[b], capsule, delta=cylinder * 1e-2)
                # A 2x-longer segment has exactly 2x the mass (no constant-cap bias in the ratio).
                self.assertAlmostEqual(builder.body_mass[b0 + 1] / builder.body_mass[b0], 2.0, places=3)
                native = newton.ModelBuilder()
                bodies, _ = native.add_rod(rod=newton.Rod(pts, radius=r), cfg=native.ShapeConfig(density=rho))
                self._assert_matches_native_rod(native, bodies, builder, list(range(b0, b1)))

    def test_cable_constant_geometry_thickness_controls_physics(self):
        """Apply constant simulation thickness to cable radius, mass, and derived stiffness."""
        from pxr import Sdf, UsdGeom

        stage = _deformable_stage()
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        curves = _add_cable_curve(
            stage,
            "/World/Cable",
            [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.0, 0.0, 0.0)],
            thickness=None,
        )
        _bind_deformable_material(
            stage,
            curves.GetPrim(),
            "/World/Mat",
            density=1000.0,
            youngsModulus=1.0e6,
            poissonsRatio=0.3,
        )
        curves.GetPrim().CreateAttribute("physics:thicknesses", Sdf.ValueTypeNames.FloatArray).Set([0.02])
        curves.GetPrim().CreateAttribute("physics:thicknesses:elementType", Sdf.ValueTypeNames.Token).Set("constant")

        builder = newton.ModelBuilder()
        result = builder.add_usd(stage, return_deformable_results=True)

        b0, b1 = group_range(builder, "cable", "/World/Cable", "body")
        for body in range(b0, b1):
            shape = builder.body_shapes[body][0]
            self.assertAlmostEqual(float(builder.shape_scale[shape][0]), 0.01, places=7)
            self.assertAlmostEqual(builder.body_mass[body], 1000.0 * math.pi * 0.01**2, places=5)

        (joint,) = result["path_cable_map"]["/World/Cable"][1]
        dof = builder.joint_qd_start[joint]
        shear_modulus = 1.0e6 / (2.0 * (1.0 + 0.3))
        stretch = 1.0e6 * math.pi * 0.01**2
        shear = 0.9 * shear_modulus * math.pi * 0.01**2
        bend = 1.0e6 * math.pi * 0.01**4 / 4.0
        twist = shear_modulus * math.pi * 0.01**4 / 2.0
        expected = (
            shear,
            shear,
            stretch,
            bend,
            bend,
            twist,
        )
        np.testing.assert_allclose(builder.joint_target_ke[dof : dof + 6], expected, rtol=1.0e-5)

    def test_cable_material_thickness_is_a_deprecated_fallback(self):
        """Prefer geometry thickness while warning for the removed material attribute."""
        stage = _deformable_stage()
        curves = _add_cable_curve(
            stage,
            "/World/Cable",
            [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.0, 0.0, 0.0)],
            thickness=0.02,
        )
        _bind_deformable_material(stage, curves.GetPrim(), "/World/Mat", curvesThickness=0.1)

        builder = newton.ModelBuilder()
        with self.assertWarnsRegex(DeprecationWarning, r"curvesThickness.*thicknesses = \[d\].*constant"):
            builder.add_usd(stage)

        for body in range(builder.body_count):
            shape = builder.body_shapes[body][0]
            self.assertAlmostEqual(float(builder.shape_scale[shape][0]), 0.01, places=7)

    def test_cable_segment_thickness_controls_local_physics(self):
        """Apply segment thicknesses to local radius, density mass, and derived stiffness."""
        from pxr import Sdf, UsdGeom

        stage = _deformable_stage()
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        curves = _add_cable_curve(
            stage,
            "/World/Cable",
            [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.0, 0.0, 0.0)],
            thickness=None,
        )
        material = _bind_deformable_material(stage, curves.GetPrim(), "/World/Mat", density=1000.0, youngsModulus=1.0e6)
        _author_newton_curve_damping(material, curvesStretchDamping=10.0)
        curves.GetPrim().CreateAttribute("physics:thicknesses", Sdf.ValueTypeNames.FloatArray).Set([0.02, 0.04])
        curves.GetPrim().CreateAttribute("physics:thicknesses:elementType", Sdf.ValueTypeNames.Token).Set("segment")

        builder = newton.ModelBuilder()
        result = builder.add_usd(stage, return_deformable_results=True)

        b0, b1 = group_range(builder, "cable", "/World/Cable", "body")
        radii = [0.01, 0.02]
        for body, radius in zip(range(b0, b1), radii, strict=True):
            shape = builder.body_shapes[body][0]
            self.assertAlmostEqual(float(builder.shape_scale[shape][0]), radius, places=7)
            self.assertAlmostEqual(builder.shape_collision_radius[shape], 0.5 + radius, places=7)
            self.assertAlmostEqual(builder.body_mass[body], 1000.0 * math.pi * radius**2, places=5)

        (joint,) = result["path_cable_map"]["/World/Cable"][1]
        dof = builder.joint_qd_start[joint]
        section_stiffnesses = [1.0e6 * math.pi * radius**2 for radius in radii]
        expected_stretch = 1.0 / (0.5 / section_stiffnesses[0] + 0.5 / section_stiffnesses[1])
        self.assertAlmostEqual(builder.joint_target_ke[dof + 2], expected_stretch, delta=expected_stretch * 1.0e-5)
        self.assertAlmostEqual(builder.joint_target_kd[dof + 2], 10.0)

        model = builder.finalize(device="cpu")
        model_collision_radii = model.shape_collision_radius.numpy()
        for body, radius in zip(range(b0, b1), radii, strict=True):
            shape = builder.body_shapes[body][0]
            self.assertAlmostEqual(float(model_collision_radii[shape]), 0.5 + radius, places=7)

        tapered_stage = _deformable_stage()
        UsdGeom.SetStageMetersPerUnit(tapered_stage, 1.0)
        tapered_curves = _add_cable_curve(
            tapered_stage,
            "/World/TaperedCable",
            [(i * 0.005, 0.0, 0.0) for i in range(6)],
            thickness=None,
        )
        tapered_curves.GetPrim().CreateAttribute("physics:thicknesses", Sdf.ValueTypeNames.FloatArray).Set(
            [0.020, 0.002, 0.002, 0.002, 0.002]
        )
        tapered_curves.GetPrim().CreateAttribute("physics:thicknesses:elementType", Sdf.ValueTypeNames.Token).Set(
            "segment"
        )
        tapered_builder = newton.ModelBuilder()
        tapered_builder.add_usd(tapered_stage)
        tb0, _ = group_range(tapered_builder, "cable", "/World/TaperedCable", "body")
        self.assertTrue(self._filtered(tapered_builder, tb0 + 0, tb0 + 2))
        self.assertTrue(self._filtered(tapered_builder, tb0 + 0, tb0 + 3))
        self.assertFalse(self._filtered(tapered_builder, tb0 + 0, tb0 + 4))
        self.assertFalse(self._filtered(tapered_builder, tb0 + 1, tb0 + 3))
        self.assertFalse(self._filtered(tapered_builder, tb0 + 2, tb0 + 4))

    def test_cable_point_thickness_samples_segments_and_vertex(self):
        """Average point thickness on segments and sample the shared point for bend."""
        stage = _deformable_stage()
        curves = _add_cable_curve(
            stage,
            "/World/Cable",
            [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.0, 0.0, 0.0)],
            thickness=None,
        )
        _bind_deformable_material(stage, curves.GetPrim(), "/World/Mat", youngsModulus=1.0e6)
        _author_deformable_element_array(curves.GetPrim(), "thicknesses", [0.02, 0.06, 0.02], "point")

        builder = newton.ModelBuilder()
        result = builder.add_usd(stage, return_deformable_results=True)

        for body in range(builder.body_count):
            shape = builder.body_shapes[body][0]
            self.assertAlmostEqual(float(builder.shape_scale[shape][0]), 0.02, places=7)
        (joint,) = result["path_cable_map"]["/World/Cable"][1]
        dof = builder.joint_qd_start[joint]
        expected_stretch = 1.0e6 * math.pi * 0.02**2
        expected_bend = 1.0e6 * math.pi * 0.03**4 / 4.0
        self.assertAlmostEqual(builder.joint_target_ke[dof + 2], expected_stretch, delta=expected_stretch * 1.0e-5)
        self.assertAlmostEqual(builder.joint_target_ke[dof + 3], expected_bend, delta=expected_bend * 1.0e-5)

    def test_cable_mass_element_types_map_to_segments(self):
        """Map constant, curve, segment, and point masses to rigid cable segments."""
        from pxr import Sdf, UsdGeom

        cases = (
            ("constant", [12.0], [4.0, 8.0]),
            ("curve", [12.0], [4.0, 8.0]),
            ("segment", [2.0, 5.0], [2.0, 5.0]),
            ("point", [2.0, 4.0, 8.0], [10.0 / 3.0, 32.0 / 3.0]),
        )
        for element_type, masses, expected in cases:
            with self.subTest(element_type=element_type):
                stage = _deformable_stage()
                UsdGeom.SetStageMetersPerUnit(stage, 1.0)
                curves = _add_cable_curve(
                    stage,
                    "/World/Cable",
                    [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (3.0, 0.0, 0.0)],
                    thickness=None,
                )
                curves.GetPrim().CreateAttribute("physics:thicknesses", Sdf.ValueTypeNames.FloatArray).Set([0.02])
                curves.GetPrim().CreateAttribute("physics:thicknesses:elementType", Sdf.ValueTypeNames.Token).Set(
                    "constant"
                )
                curves.GetPrim().CreateAttribute("physics:masses", Sdf.ValueTypeNames.FloatArray).Set(masses)
                curves.GetPrim().CreateAttribute("physics:masses:elementType", Sdf.ValueTypeNames.Token).Set(
                    element_type
                )

                builder = newton.ModelBuilder()
                builder.add_usd(stage)
                b0, b1 = group_range(builder, "cable", "/World/Cable", "body")
                np.testing.assert_allclose([builder.body_mass[body] for body in range(b0, b1)], expected, rtol=1.0e-6)

    def test_cable_curve_element_arrays_stay_per_curve(self):
        """Distribute curve thickness and mass independently across multiple curves."""
        from pxr import UsdGeom

        stage = _deformable_stage()
        curves = UsdGeom.BasisCurves.Define(stage, "/World/Cable")
        curves.CreateTypeAttr().Set(UsdGeom.Tokens.linear)
        curves.CreateCurveVertexCountsAttr([3, 3])
        curves.CreatePointsAttr(
            [
                (0.0, 0.0, 0.0),
                (1.0, 0.0, 0.0),
                (2.0, 0.0, 0.0),
                (0.0, 1.0, 0.0),
                (1.0, 1.0, 0.0),
                (2.0, 1.0, 0.0),
            ]
        )
        curves.GetPrim().AddAppliedSchema("PhysicsCurvesDeformableSimAPI")
        _author_deformable_element_array(curves.GetPrim(), "thicknesses", [0.02, 0.04], "curve")
        _author_deformable_element_array(curves.GetPrim(), "masses", [6.0, 10.0], "curve")

        builder = newton.ModelBuilder()
        builder.add_usd(stage)
        b0, b1 = group_range(builder, "cable", "/World/Cable", "body")
        self.assertEqual(b1 - b0, 4)
        radii = [float(builder.shape_scale[builder.body_shapes[body][0]][0]) for body in range(b0, b1)]
        np.testing.assert_allclose(radii, [0.01, 0.01, 0.02, 0.02])
        np.testing.assert_allclose([builder.body_mass[body] for body in range(b0, b1)], [3.0, 3.0, 5.0, 5.0])

    def test_cable_default_radius_scales_with_stage_units(self):
        """Scale the proposal's default one-millimeter diameter with stage units."""
        from pxr import UsdGeom

        def capsule_radius(meters_per_unit):
            stage = _deformable_stage(up_axis="y")
            UsdGeom.SetStageMetersPerUnit(stage, meters_per_unit)
            pts = [(0.0, 0.0, 1.0), (0.1, 0.0, 1.0), (0.2, 0.0, 1.0), (0.3, 0.0, 1.0)]
            _add_cable_curve(stage, "/World/Cable", pts, thickness=None)  # exercise unauthored thickness
            builder = newton.ModelBuilder()
            if meters_per_unit == 1.0:
                builder.add_usd(stage)
            else:
                with self.assertWarnsRegex(UserWarning, "non-unit linear units are not supported"):
                    builder.add_usd(stage)
            return float(builder.shape_scale[0][0])  # capsule radius is stored as scale.x

        self.assertAlmostEqual(capsule_radius(1.0), 0.0005, places=6)
        self.assertAlmostEqual(capsule_radius(0.01), 0.05, places=5)

    def test_duplicate_consecutive_points_skips_curve(self):
        """A curve with a zero-length segment is warned and skipped, not aborting the import."""
        from pxr import UsdGeom

        stage = _deformable_stage()
        curves = UsdGeom.BasisCurves.Define(stage, "/World/Cable")
        curves.CreateTypeAttr().Set(UsdGeom.Tokens.linear)
        # A valid 4-point curve, then a 3-point curve with a duplicate consecutive point.
        curves.CreatePointsAttr(
            [
                (0.0, 0.0, 1.0),
                (0.1, 0.0, 1.0),
                (0.2, 0.0, 1.0),
                (0.3, 0.0, 1.0),
                (0.0, 1.0, 1.0),
                (0.0, 1.0, 1.0),
                (0.2, 1.0, 1.0),
            ]
        )
        curves.CreateCurveVertexCountsAttr([4, 3])
        curves.GetPrim().AddAppliedSchema("PhysicsCurvesDeformableSimAPI")

        builder = newton.ModelBuilder()
        with self.assertWarnsRegex(UserWarning, "duplicate consecutive points"):
            builder.add_usd(stage)
        # The valid curve still imports (4 points -> 3 bodies); the degenerate one is skipped.
        b0, b1 = group_range(builder, "cable", "/World/Cable", "body")
        self.assertEqual(b1 - b0, 3)

    def test_vendor_namespace_material_needs_resolver(self):
        """Verify that only a compatibility resolver reads omniphysics material attributes.

        The base parser targets the canonical ``physics:`` schema as written; the
        omniphysics fallback is opt-in via a schema resolver that declares it
        (mirroring how rigid-body vendor namespaces are remapped).
        """
        stage = _deformable_stage(up_axis="y")
        pts = [(0.0, 0.0, 1.0), (0.1, 0.0, 1.0), (0.2, 0.0, 1.0), (0.3, 0.0, 1.0)]
        curves = _add_cable_curve(stage, "/World/Cable", pts)
        _bind_deformable_material(
            stage,
            curves.GetPrim(),
            "/World/CableMat",
            namespace="omniphysics",
            curvesStretchStiffness=77.0,
            density=1234.0,
        )

        def cable_stretch(builder, result):
            joint = result["path_cable_map"]["/World/Cable"][1][0]
            return builder.joint_target_ke[builder.joint_qd_start[joint] + 2]

        # Default resolvers ignore the vendor value, so the current material derives from E/nu defaults.
        builder_default = newton.ModelBuilder()
        result_default = builder_default.add_usd(stage, return_deformable_results=True)
        expected_default = 1.0e6 * math.pi * 0.01**2 / 0.1
        self.assertAlmostEqual(
            cable_stretch(builder_default, result_default), expected_default, delta=expected_default * 1.0e-5
        )

        # The PhysX resolver admits the deformable vendor namespace.
        builder_compat = newton.ModelBuilder()
        result_compat = builder_compat.add_usd(
            stage, schema_resolvers=[SchemaResolverPhysx()], return_deformable_results=True
        )
        self.assertAlmostEqual(cable_stretch(builder_compat, result_compat), 770.0, delta=1.0e-3)

    def test_deformable_ignores_generic_physx_namespaces(self):
        """Verify that deformable materials ignore generic PhysX namespaces.

        Read only the vendor namespaces declared specifically for deformables.
        """

        def cable_stretch(namespace):
            stage = _deformable_stage(up_axis="y")
            pts = [(0.0, 0.0, 1.0), (0.1, 0.0, 1.0), (0.2, 0.0, 1.0), (0.3, 0.0, 1.0)]
            curves = _add_cable_curve(stage, "/World/Cable", pts)
            _bind_deformable_material(
                stage, curves.GetPrim(), "/World/Mat", namespace=namespace, curvesStretchStiffness=77.0
            )
            builder = newton.ModelBuilder()
            result = builder.add_usd(stage, schema_resolvers=[SchemaResolverPhysx()], return_deformable_results=True)
            joint = result["path_cable_map"]["/World/Cable"][1][0]
            return builder.joint_target_ke[builder.joint_qd_start[joint] + 2]

        self.assertAlmostEqual(cable_stretch("omniphysics"), 770.0, delta=1.0e-3)
        expected_default = 1.0e6 * math.pi * 0.01**2 / 0.1
        self.assertAlmostEqual(cable_stretch("physxScene"), expected_default, delta=expected_default * 1.0e-5)

    def test_cable_normals_orient_segments(self):
        """Authored normals set each segment's cross-section frame: +Z -> tangent, +Y -> normal."""
        from pxr import UsdGeom

        stage = _deformable_stage()
        pts = [(0.0, 0.0, 1.0), (0.1, 0.0, 1.0), (0.2, 0.0, 1.0), (0.3, 0.0, 1.0)]  # tangent +X
        curves = _add_cable_curve(stage, "/World/Cable", pts)
        normals = curves.GetNormalsAttr()
        if not normals:
            normals = curves.CreateNormalsAttr()
        normals.Set([(0.0, 1.0, 0.0)] * len(pts))  # cross-section frame: +Y
        curves.SetNormalsInterpolation(UsdGeom.Tokens.vertex)

        builder = newton.ModelBuilder()
        builder.add_usd(stage)
        b0, b1 = group_range(builder, "cable", "/World/Cable", "body")

        for body in range(b0, b1):
            t = builder.body_q[body]
            q = wp.quat(float(t[3]), float(t[4]), float(t[5]), float(t[6]))
            z_world = np.array(wp.quat_rotate(q, wp.vec3(0.0, 0.0, 1.0)), dtype=np.float32)
            y_world = np.array(wp.quat_rotate(q, wp.vec3(0.0, 1.0, 0.0)), dtype=np.float32)
            np.testing.assert_allclose(z_world, [1.0, 0.0, 0.0], atol=1e-5)  # +Z -> tangent +X
            np.testing.assert_allclose(y_world, [0.0, 1.0, 0.0], atol=1e-5)  # +Y -> normal

    def test_cable_normals_transform_by_full_linear_map(self):
        """Curve normals are material-frame directors that co-deform with the segment
        tangent, so they transform by the full linear block M like the points, not by the
        covector rule M^-T. Under a non-uniform scale + shear the two rules give visibly
        different cross-section rolls; under a pure rotation they agree (regression guard)."""
        from pxr import Gf, UsdGeom

        def _import_frame_y(m):
            """Author a +X cable with +Y normals under transform ``m``; return each body's world +Y."""
            stage = _deformable_stage()
            pts = [(i * 0.1, 0.0, 1.0) for i in range(4)]
            curves = _add_cable_curve(stage, "/World/Cable", pts)
            curves.CreateNormalsAttr([(0.0, 1.0, 0.0)] * len(pts))
            curves.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
            UsdGeom.Xformable(curves).AddTransformOp().Set(m)
            builder = newton.ModelBuilder()
            builder.add_usd(stage)
            b0, b1 = group_range(builder, "cable", "/World/Cable", "body")
            frames = []
            for body in range(b0, b1):
                t = builder.body_q[body]
                q = wp.quat(float(t[3]), float(t[4]), float(t[5]), float(t[6]))
                frames.append(np.array(wp.quat_rotate(q, wp.vec3(0.0, 1.0, 0.0)), dtype=np.float32))
            return frames

        with self.subTest(xform="scale_and_shear"):
            # Row-vector Gf matrix: scale y by 2 with shear z += 0.75*y. The tangent (+X) is
            # unaffected, so the frame's +Y is the normalized transformed normal directly:
            # the full map sends +Y to (0, 2, 0.75); the inverse-transpose sends it to
            # (0, 0.5, 0), i.e. it loses the shear tilt this asserts.
            s = 0.75
            m = Gf.Matrix4d(1.0, 0.0, 0.0, 0.0, 0.0, 2.0, s, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0)
            expected = np.array([0.0, 2.0, s]) / np.linalg.norm([0.0, 2.0, s])
            for y_world in _import_frame_y(m):
                np.testing.assert_allclose(y_world, expected, atol=1e-5)

        with self.subTest(xform="pure_rotation"):
            # Rotate 90 degrees about X: the normal +Y must land exactly on +Z (M^-T equals
            # M for rotations, so this pins the behavior the fix must not change).
            m = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(1.0, 0.0, 0.0), 90.0))
            for y_world in _import_frame_y(m):
                np.testing.assert_allclose(y_world, [0.0, 0.0, 1.0], atol=1e-5)

    def test_cable_normals_source_selection(self):
        """Indexed primvars:normals take precedence over the schema normals attribute, and
        normals with non-per-point interpolation are warned and ignored, not misapplied."""
        from pxr import Sdf, UsdGeom, Vt

        pts = [(0.0, 0.0, 1.0), (0.1, 0.0, 1.0), (0.2, 0.0, 1.0), (0.3, 0.0, 1.0)]  # tangent +X

        with self.subTest(normals="primvar_precedence"):
            stage = _deformable_stage()
            curves = _add_cable_curve(stage, "/World/Cable", pts)
            # Schema normals say +Z; the indexed primvars:normals (+Y) must win.
            curves.CreateNormalsAttr([(0.0, 0.0, 1.0)] * len(pts))
            curves.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
            pv = UsdGeom.PrimvarsAPI(curves.GetPrim()).CreatePrimvar(
                "normals", Sdf.ValueTypeNames.Normal3fArray, UsdGeom.Tokens.vertex
            )
            pv.Set([(0.0, 1.0, 0.0)])  # one unique value...
            pv.SetIndices(Vt.IntArray([0, 0, 0, 0]))  # ...indexed to all 4 points

            builder = newton.ModelBuilder()
            builder.add_usd(stage)
            b0, b1 = group_range(builder, "cable", "/World/Cable", "body")
            for body in range(b0, b1):
                t = builder.body_q[body]
                q = wp.quat(float(t[3]), float(t[4]), float(t[5]), float(t[6]))
                y_world = np.array(wp.quat_rotate(q, wp.vec3(0.0, 1.0, 0.0)), dtype=np.float32)
                # +Y comes from primvars:normals; if the schema +Z had won it would be ~[0,0,1].
                np.testing.assert_allclose(y_world, [0.0, 1.0, 0.0], atol=1e-5)

        with self.subTest(normals="non_per_point_ignored"):
            stage = _deformable_stage()
            curves = _add_cable_curve(stage, "/World/Cable", pts)
            curves.CreateNormalsAttr([(0.0, 1.0, 0.0)])
            curves.SetNormalsInterpolation(UsdGeom.Tokens.constant)  # not per-point

            builder = newton.ModelBuilder()
            with self.assertWarnsRegex(UserWarning, "not per-point"):
                builder.add_usd(stage)
            # The cable still imports (normals ignored, default segment orientation used).
            b0, b1 = group_range(builder, "cable", "/World/Cable", "body")
            self.assertEqual(b1 - b0, 3)

    def test_cable_full_affine_xform_is_exact(self):
        """Verify that cable import preserves the full affine world transform.

        Under a reflected and sheared transform, body positions preserve reflection parity,
        authored normals use the full linear block, and stiffness-normalization rest lengths
        measure the full linear map. A rotation and per-axis-scale decomposition would drop
        both the reflection and the shear.
        """
        from pxr import Gf, Sdf, UsdGeom

        stage = _deformable_stage()
        # The shear maps a +X segment to length L*sqrt(1+k^2).
        seg_len, thickness, stretch, k = 0.1, 0.02, 200.0, 0.75
        # Curve along +X at y=0.5 so the Y reflection visibly mirrors positions.
        pts = [(i * seg_len, 0.5, 1.0) for i in range(4)]
        curves = _add_cable_curve(stage, "/World/Cable", pts, thickness=None)
        curves.CreateNormalsAttr([(0.0, 1.0, 0.0)] * len(pts))  # local cross-section normal +Y
        curves.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        _bind_deformable_material(
            stage,
            curves.GetPrim(),
            "/World/Mat",
            curvesStretchStiffness=stretch,
        )
        _author_deformable_element_array(curves.GetPrim(), "thicknesses", [thickness], "constant")
        # Rest centerline == authored points, so rest length equals the transformed segment length.
        curves.GetPrim().CreateAttribute("physics:restShapePoints", Sdf.ValueTypeNames.Point3fArray).Set(
            [tuple(p) for p in pts]
        )
        # Row-major Gf matrix: reflect across Y (y -> -y) and shear world z += k * x --
        # neither is expressible as a rotation + per-axis scale.
        m = Gf.Matrix4d(1.0, 0.0, k, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0)
        UsdGeom.Xformable(curves).AddTransformOp().Set(m)

        builder = newton.ModelBuilder()
        result = builder.add_usd(stage, return_deformable_results=True)
        b0, b1 = group_range(builder, "cable", "/World/Cable", "body")
        joint = result["path_cable_map"]["/World/Cable"][1][0]
        self.assertEqual(b1 - b0, 3)

        tangent = np.array([1.0, 0.0, k]) / math.sqrt(1.0 + k * k)
        for i, body in enumerate(range(b0, b1)):
            t = builder.body_q[body]
            # Positions: segment midpoints under the full map, with y mirrored to -0.5.
            mid_x = (i + 0.5) * seg_len
            expected_origin = [mid_x, -0.5, 1.0 + k * mid_x]
            np.testing.assert_allclose(np.array(t[:3], dtype=np.float32), expected_origin, atol=1e-5)
            q = wp.quat(float(t[3]), float(t[4]), float(t[5]), float(t[6]))
            # Normals: the full linear block maps +Y -> -Y (reflection parity); a
            # rot/scale decomposition would drop the reflection and keep +Y.
            y_world = np.array(wp.quat_rotate(q, wp.vec3(0.0, 1.0, 0.0)), dtype=np.float32)
            np.testing.assert_allclose(y_world, [0.0, -1.0, 0.0], atol=1e-5)
            # The segment frame's +Z tracks the sheared tangent.
            z_world = np.array(wp.quat_rotate(q, wp.vec3(0.0, 0.0, 1.0)), dtype=np.float32)
            np.testing.assert_allclose(z_world, tangent, atol=1e-5)

        # Rest lengths: the shear stretches each segment to L * sqrt(1 + k^2), lowering
        # per-joint stretch stiffness accordingly; a decomposed scale cannot represent this.
        rest_len = seg_len * math.sqrt(1.0 + k * k)
        expected_ke = stretch / rest_len
        dof0 = builder.joint_qd_start[joint]
        self.assertAlmostEqual(builder.joint_target_ke[dof0 + 2], expected_ke, delta=expected_ke * 1e-3)

    def test_instanced_cable_imports_proxies_not_prototype(self):
        """Instanced cables import once per instance proxy; the prototype master is skipped."""
        from pxr import UsdGeom

        stage = _deformable_stage()
        pts = [(0.0, 0.0, 1.0), (0.1, 0.0, 1.0), (0.2, 0.0, 1.0), (0.3, 0.0, 1.0)]
        stage.CreateClassPrim("/Proto")  # template in a class, not the rendered scene
        _add_cable_curve(stage, "/Proto/Cable", pts)
        for name in ("A", "B"):
            inst = UsdGeom.Xform.Define(stage, f"/World/{name}")
            inst.GetPrim().GetReferences().AddInternalReference("/Proto")
            inst.GetPrim().SetInstanceable(True)

        builder = newton.ModelBuilder()
        builder.add_usd(stage)
        # Two instance proxies import; the prototype master (/__Prototype_*) is not.
        self.assertEqual(set(group_labels(builder, "cable")), {"/World/A/Cable", "/World/B/Cable"})

    def test_periodic_cable_imports_closing_segment(self):
        """Verify that a periodic curve builds and locally normalizes its closing segment."""
        stage = _deformable_stage(up_axis="y")
        # The three segment lengths are 0.3, 0.4, and 0.5, including the wrap segment.
        pts = [(0.0, 0.0, 1.0), (0.3, 0.0, 1.0), (0.3, 0.4, 1.0)]
        curves = _add_cable_curve(stage, "/World/Cable", pts, thickness=None, periodic=True)
        stretch = 200.0
        _bind_deformable_material(
            stage,
            curves.GetPrim(),
            "/World/CableMat",
            curvesStretchStiffness=stretch,
        )
        _author_deformable_element_array(curves.GetPrim(), "thicknesses", [0.02], "constant")

        builder = newton.ModelBuilder()
        result = builder.add_usd(stage, return_deformable_results=True)
        b0, b1 = group_range(builder, "cable", "/World/Cable", "body")
        joints = result["path_cable_map"]["/World/Cable"][1]
        self.assertEqual(b1 - b0, 3, "expected one body per segment, incl. the closing segment")
        self.assertEqual(len(joints), 3, "expected 2 chain joints + 1 loop joint")
        self.assertEqual(group_range(builder, "cable", "/World/Cable", "joint"), (0, 4))
        # The importer wraps the closed cable; add_rod keeps the loop-closing joint out of the tree.
        self.assertIn("/World/Cable_articulation", builder.articulation_label)
        # The closing joint is appended last and pairs the 0.5 and 0.3 segments.
        for joint, joint_length in zip(joints, (0.35, 0.45, 0.4), strict=True):
            expected = stretch / joint_length
            dof0 = builder.joint_qd_start[joint]
            self.assertAlmostEqual(builder.joint_target_ke[dof0 + 2], expected, delta=expected * 1.0e-3)

    def test_welded_graph_degenerate_segment_skips_component(self):
        """A welded curve with a zero-length segment is rejected with a warning instead of aborting
        the whole import; the component's curves fall back to the per-curve pass."""
        stage = _deformable_stage()
        trunk_pts = [(0.0, 0.0, 1.0), (0.1, 0.0, 1.0), (0.2, 0.0, 1.0), (0.3, 0.0, 1.0)]
        # The branch has a duplicate consecutive point -> a zero-length segment.
        branch_pts = [(0.1, 0.0, 1.0), (0.1, 0.1, 1.0), (0.1, 0.1, 1.0)]
        _add_cable_curve(stage, "/World/Trunk", trunk_pts)
        _add_cable_curve(stage, "/World/Branch", branch_pts)
        _add_physics_attachment(
            stage,
            "/World/Junction",
            src0="/World/Branch",
            src1="/World/Trunk",
            type0="point",
            type1="point",
            indices0=[0],
            indices1=[1],
        )

        builder = newton.ModelBuilder()
        with self.assertWarnsRegex(UserWarning, "zero-length segment"):
            result = builder.add_usd(stage, return_deformable_results=True)
        # The import did not abort; the valid trunk imported as a single (unwrapped) cable.
        self.assertIn("/World/Trunk", group_labels(builder, "cable"))
        j0, j1 = group_range(builder, "cable", "/World/Trunk", "joint")
        self.assertNotEqual(j1 - j0, 0, "the skipped component leaves the trunk as a single cable")
        self.assertNotIn("graph_component", result["path_cable_attrs"]["/World/Trunk"])
        # The junction must not be silently consumed by the failed weld: it reaches the
        # attachment pass, which preserves the authored constraint as unsupported.
        self.assertNotIn("/World/Junction", result["path_attachment_map"])
        junction = result["path_attachment_attrs"]["/World/Junction"]
        self.assertIn("unsupported_reason", junction)

    def test_cable_collision_gating(self):
        """Collision participation follows the rigid semantics: an enabled
        PhysicsCollisionAPI collides, an explicitly disabled one does not, and
        an unmarked curve simulates dynamics without collision (proposal)."""
        from pxr import Sdf

        collide = int(ShapeFlags.COLLIDE_SHAPES | ShapeFlags.COLLIDE_PARTICLES)
        pts = [(0.0, 0.0, 1.0), (0.1, 0.0, 1.0), (0.2, 0.0, 1.0), (0.3, 0.0, 1.0)]
        for case, expected_colliding in (("none", False), ("enabled", True), ("disabled", False)):
            with self.subTest(case=case):
                stage = _deformable_stage()
                curve = _add_cable_curve(stage, "/World/Cable", pts, collision=False)
                if case != "none":
                    curve.GetPrim().AddAppliedSchema("PhysicsCollisionAPI")
                    if case == "disabled":
                        curve.GetPrim().CreateAttribute("physics:collisionEnabled", Sdf.ValueTypeNames.Bool).Set(False)
                builder = newton.ModelBuilder()
                builder.add_usd(stage)
                # Dynamics are intact either way; only the collision flags differ.
                self.assertEqual(builder.body_count, 3)
                self.assertEqual(builder.joint_count, 3)
                for i in range(builder.shape_count):
                    is_colliding = bool(int(builder.shape_flags[i]) & collide)
                    self.assertEqual(is_colliding, expected_colliding, f"shape {i}")
                builder.finalize()

    def test_neg_inf_junction_stiffness_does_not_weld(self):
        """-inf is the material sentinel, not the attachment one (+inf = hard): a
        junction authoring -inf stiffness is nonconforming and must not weld the
        curves into shared topology."""
        stage = _deformable_stage()
        pts_a = [(0.0, 0.0, 1.0), (0.1, 0.0, 1.0), (0.2, 0.0, 1.0)]
        pts_b = [(0.0, 0.0, 1.0), (0.0, 0.1, 1.0), (0.0, 0.2, 1.0)]
        _add_cable_curve(stage, "/World/CableA", pts_a)
        _add_cable_curve(stage, "/World/CableB", pts_b)
        _add_physics_attachment(
            stage,
            "/World/Junction",
            src0="/World/CableA",
            type0="point",
            indices0=[0],
            src1="/World/CableB",
            type1="point",
            indices1=[0],
            stiffness=float("-inf"),
        )
        builder = newton.ModelBuilder()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            builder.add_usd(stage)
        messages = [str(w.message) for w in caught]
        self.assertTrue(any("not welded" in m or "invalid PhysicsAttachment" in m for m in messages))
        # Two independent cables (two articulations), not one welded graph.
        self.assertEqual(builder.articulation_count, 2)

    def test_welded_graph_mixed_collision_collides_and_warns(self):
        """A welded graph mixing collision-enabled and unmarked curves collides
        as a whole (one rod graph has one shape config) and warns."""
        stage = _deformable_stage()
        pts_a = [(0.0, 0.0, 1.0), (0.1, 0.0, 1.0), (0.2, 0.0, 1.0), (0.3, 0.0, 1.0)]
        a = _add_cable_curve(stage, "/World/CableA", pts_a, collision=False)
        a.GetPrim().AddAppliedSchema("PhysicsCollisionAPI")
        pts_b = [(0.0, 0.0, 1.0), (0.0, 0.1, 1.0), (0.0, 0.2, 1.0), (0.0, 0.3, 1.0)]
        _add_cable_curve(stage, "/World/CableB", pts_b, collision=False)
        _add_physics_attachment(
            stage,
            "/World/Junction",
            src0="/World/CableA",
            type0="point",
            indices0=[0],
            src1="/World/CableB",
            type1="point",
            indices1=[0],
        )
        builder = newton.ModelBuilder()
        with self.assertWarnsRegex(UserWarning, "mix collision"):
            builder.add_usd(stage)
        collide = int(ShapeFlags.COLLIDE_SHAPES | ShapeFlags.COLLIDE_PARTICLES)
        for i in range(builder.shape_count):
            self.assertTrue(int(builder.shape_flags[i]) & collide, f"shape {i}")

    def test_curve_vertex_counts_partition_validation(self):
        """curveVertexCounts that do not partition points (a mismatched total or a negative
        count) warn and skip the whole prim before any builder mutation, instead of raising
        out of add_usd(); a valid cable later in the stage still imports."""
        pts2 = [(0.0, 0.0, 1.0), (0.1, 0.0, 1.0)]
        pts4 = [(0.0, 0.0, 1.0), (0.1, 0.0, 1.0), (0.2, 0.0, 1.0), (0.3, 0.0, 1.0)]
        pts5 = [*pts4, (0.4, 0.0, 1.0)]
        cases = (
            ("counts_exceed_points", pts2, [3]),
            ("counts_below_points", pts4, [3]),
            ("negative_count", pts4, [-2, 6]),
            ("multi_curve_mismatch", pts5, [3, 3]),
        )
        for label, points, counts in cases:
            with self.subTest(kind=label):
                stage = _deformable_stage()
                bad = _add_cable_curve(stage, "/World/Bad", points)
                bad.GetCurveVertexCountsAttr().Set(counts)
                _add_cable_curve(
                    stage, "/World/Good", [(0.0, 1.0, 1.0), (0.1, 1.0, 1.0), (0.2, 1.0, 1.0), (0.3, 1.0, 1.0)]
                )
                builder = newton.ModelBuilder()
                with self.assertWarnsRegex(UserWarning, "/World/Bad.*curveVertexCounts"):
                    result = builder.add_usd(stage, return_deformable_results=True)
                # The malformed prim mutates nothing; the valid cable is unaffected.
                self.assertEqual(group_labels(builder, "cable"), ["/World/Good"])
                self.assertNotIn("/World/Bad", result["path_cable_map"])
                self.assertNotIn("/World/Bad", result["path_cable_attrs"])
                self.assertEqual(builder.body_count, 3)
                self.assertEqual(builder.joint_count, 3)
                builder.finalize()

    def test_malformed_curve_is_excluded_from_weld_prepass(self):
        """A malformed curve cannot become a weld candidate: the graph prepass excludes it
        before union-find, so the valid peer imports as an ordinary cable and the proposed
        coincident junction is not realized as a weld or an attachment joint."""
        stage = _deformable_stage()
        bad = _add_cable_curve(stage, "/World/Bad", [(0.0, 0.0, 1.0), (0.1, 0.0, 1.0)])
        bad.GetCurveVertexCountsAttr().Set([3])
        _add_cable_curve(stage, "/World/Good", [(0.0, 0.0, 1.0), (0.0, 0.1, 1.0), (0.0, 0.2, 1.0), (0.0, 0.3, 1.0)])
        _add_physics_attachment(
            stage,
            "/World/Junction",
            src0="/World/Bad",
            type0="point",
            indices0=[0],
            src1="/World/Good",
            type1="point",
            indices1=[0],
        )
        builder = newton.ModelBuilder()
        with self.assertWarnsRegex(UserWarning, "/World/Bad.*curveVertexCounts"):
            result = builder.add_usd(stage, return_deformable_results=True)
        self.assertEqual(group_labels(builder, "cable"), ["/World/Good"])
        self.assertNotIn("/World/Bad", result["path_cable_attrs"])
        # The valid peer stays an independent cable rather than entering a welded graph.
        self.assertNotIn("graph_component", result["path_cable_attrs"]["/World/Good"])
        self.assertNotIn("/World/Junction", result["path_attachment_map"])
        # The junction was a valid weld candidate (proposal-conformant "point" sites); it is
        # preserved as unsupported metadata because its src0 was never imported, proving the
        # rejection happened at the malformed cable, not at the attachment's own fields.
        junction = result["path_attachment_attrs"]["/World/Junction"]
        self.assertEqual((junction["type0"], junction["type1"]), ("point", "point"))
        self.assertIn("/World/Bad", junction["unsupported_reason"])
        self.assertIn("not an imported cable", junction["unsupported_reason"])
        builder.finalize()

    def test_two_point_curves(self):
        """Verify open two-point curves are skipped and periodic curves warn on parallel joints."""
        from pxr import Gf, Sdf

        with self.subTest(wrap="open"):
            stage = _deformable_stage()
            curve = _add_cable_curve(stage, "/World/Two", [(0.0, 0.0, 1.0), (0.2, 0.0, 1.0)])
            material = _bind_deformable_material(stage, curve.GetPrim(), "/World/Material").GetPrim()
            # A skipped curve's malformed custom value must not prevent importing a viable cable.
            material.CreateAttribute("newton:grade", Sdf.ValueTypeNames.Float3).Set(Gf.Vec3f(1))
            _add_cable_curve(stage, "/World/Viable", [(0, 0, 0), (0, 0, 1), (0, 0, 2)])
            builder = newton.ModelBuilder()
            builder.add_custom_attribute(
                builder.CustomAttribute(
                    name="grade", dtype=wp.vec4, frequency=newton.Model.AttributeFrequency.ROD_MATERIAL
                )
            )
            with self.assertWarnsRegex(UserWarning, "need >= 3"):
                builder.add_usd(stage)
            self.assertEqual(group_labels(builder, "cable"), ["/World/Viable"])
            self.assertEqual(builder.body_count, 2)
            self.assertEqual(builder.rod_material_count, 0)

        with self.subTest(wrap="periodic"):
            stage = _deformable_stage()
            _add_cable_curve(stage, "/World/Loop2", [(0.0, 0.0, 1.0), (0.2, 0.0, 1.0)], periodic=True)
            builder = newton.ModelBuilder()
            with self.assertWarnsRegex(
                UserWarning,
                r"Parallel joints between the same pair of bodies have undefined semantics",
            ):
                result = builder.add_usd(stage, return_deformable_results=True)
            b0, b1 = group_range(builder, "cable", "/World/Loop2", "body")
            self.assertEqual(b1 - b0, 2, "two segments after closure")
            self.assertEqual(
                len(result["path_cable_map"]["/World/Loop2"][1]), 2, "one chain joint plus the loop-closing joint"
            )
            builder.finalize()

    def test_welded_periodic_curve_rejects_cycle_and_falls_back(self):
        """Welding a branch onto a periodic curve creates a cycle that wrapped graph assembly cannot
        close; importing it as a graph would silently open the authored loop. The component
        is rejected with a warning, both curves import individually (the loop keeps its
        closing joint), and the junction is preserved as unsupported."""
        stage = _deformable_stage()
        loop_pts = [(0.0, 0.0, 1.0), (0.3, 0.0, 1.0), (0.15, 0.3, 1.0)]
        _add_cable_curve(stage, "/World/Loop", loop_pts, periodic=True)
        _add_cable_curve(stage, "/World/Branch", [(0.0, 0.0, 1.0), (0.0, -0.2, 1.0), (0.0, -0.4, 1.0)])
        _add_physics_attachment(
            stage,
            "/World/Junction",
            src0="/World/Branch",
            src1="/World/Loop",
            type0="point",
            type1="point",
            indices0=[0],
            indices1=[0],
        )

        builder = newton.ModelBuilder()
        with self.assertWarnsRegex(UserWarning, "cycle"):
            result = builder.add_usd(stage, return_deformable_results=True)

        # Both curves import individually: 3 loop bodies + 2 branch bodies, two articulations.
        lb0, lb1 = group_range(builder, "cable", "/World/Loop", "body")
        self.assertEqual(lb1 - lb0, 3)
        self.assertEqual(
            len(result["path_cable_map"]["/World/Loop"][1]), 3, "the periodic loop keeps its closing joint"
        )
        bb0, bb1 = group_range(builder, "cable", "/World/Branch", "body")
        self.assertEqual(bb1 - bb0, 2)
        self.assertEqual(builder.articulation_count, 2)
        # The junction is preserved as unsupported, not consumed by the failed weld.
        self.assertNotIn("/World/Junction", result["path_attachment_map"])
        self.assertIn("unsupported_reason", result["path_attachment_attrs"]["/World/Junction"])
        builder.finalize()

    def test_rejected_weld_applies_authored_masses(self):
        """Reject a collapsing weld before applying the branch's typed segment masses."""
        from pxr import Sdf

        stage = _deformable_stage()
        trunk_pts = [(0.0, 0.0, 1.0), (0.1, 0.0, 1.0), (0.2, 0.0, 1.0), (0.3, 0.0, 1.0)]
        # Branch points 0 and 1 both sit within the weld coincidence tolerance of trunk
        # point 1, so welding them both onto that node would collapse branch edge (0, 1).
        branch_pts = [(0.1, 0.0, 1.0), (0.1, 0.0005, 1.0), (0.1, 0.1, 1.0), (0.1, 0.15, 1.0)]
        _add_cable_curve(stage, "/World/Trunk", trunk_pts)
        branch = _add_cable_curve(stage, "/World/Branch", branch_pts)
        branch.GetPrim().CreateAttribute("physics:masses", Sdf.ValueTypeNames.FloatArray).Set([1.5, 1.0, 1.5])
        branch.GetPrim().CreateAttribute("physics:masses:elementType", Sdf.ValueTypeNames.Token).Set("segment")
        _add_physics_attachment(
            stage,
            "/World/Junction",
            src0="/World/Branch",
            src1="/World/Trunk",
            type0="point",
            type1="point",
            indices0=[0, 1],
            indices1=[1, 1],
        )

        builder = newton.ModelBuilder()
        with self.assertWarnsRegex(UserWarning, "collapses segment 0 of '/World/Branch'"):
            result = builder.add_usd(stage, return_deformable_results=True)
        # No welded graph: both curves import individually with their own articulations.
        self.assertNotIn("graph_component", result["path_cable_attrs"]["/World/Trunk"])
        self.assertNotIn("graph_component", result["path_cable_attrs"]["/World/Branch"])
        # The branch's authored segment masses survive the rejected graph prepass.
        bb0, bb1 = group_range(builder, "cable", "/World/Branch", "body")
        np.testing.assert_allclose([builder.body_mass[b] for b in range(bb0, bb1)], [1.5, 1.0, 1.5], atol=1e-6)
        self.assertEqual(builder.finalize().body_count, builder.body_count)

    def test_ignored_curve_to_curve_junction_does_not_weld(self):
        """An ``ignore_paths`` junction must not alter topology: the curves stay independent.

        Without honoring ``ignore_paths`` in the graph pre-pass, an ignored junction would
        still weld its curves into a pre-wrapped rod graph (and silently vanish from the
        attachment maps).
        """
        stage = _deformable_stage()
        trunk_pts = [(0.0, 0.0, 1.0), (0.1, 0.0, 1.0), (0.2, 0.0, 1.0), (0.3, 0.0, 1.0)]
        branch_pts = [(0.1, 0.0, 1.0), (0.1, 0.1, 1.0), (0.1, 0.2, 1.0)]
        _add_cable_curve(stage, "/World/Trunk", trunk_pts)
        _add_cable_curve(stage, "/World/Branch", branch_pts)
        _add_physics_attachment(
            stage,
            "/World/Junction",
            src0="/World/Branch",
            src1="/World/Trunk",
            type0="point",
            type1="point",
            indices0=[0],
            indices1=[1],
        )

        builder = newton.ModelBuilder()
        result = builder.add_usd(stage, ignore_paths=["/World/Junction"], return_deformable_results=True)

        # Both curves still import, but as independent single cables (not a welded graph):
        # single cables expose their rod joints for the caller to wrap, so joints are non-empty.
        tb0, tb1 = group_range(builder, "cable", "/World/Trunk", "body")
        tj0, tj1 = group_range(builder, "cable", "/World/Trunk", "joint")
        bj0, bj1 = group_range(builder, "cable", "/World/Branch", "joint")
        self.assertEqual(tb1 - tb0, 3)
        self.assertNotEqual(tj1 - tj0, 0, "an ignored junction must leave the cable unwelded")
        self.assertNotEqual(bj1 - bj0, 0, "an ignored junction must leave the cable unwelded")
        self.assertNotIn("graph_component", result["path_cable_attrs"]["/World/Trunk"])
        # The ignored junction is consumed by nothing: it is absent from the attachment maps.
        self.assertNotIn("/World/Junction", result["path_attachment_map"])
        self.assertNotIn("/World/Junction", result["path_attachment_attrs"])

    def test_malformed_junction_warns_and_skips_weld(self):
        """A malformed curve-to-curve junction (out-of-range index, or index arrays that differ
        in length) warns and skips the weld -- both curves import independently -- instead of
        raising an IndexError or silently reusing indices1[0]."""
        trunk_pts = [(0.0, 0.0, 1.0), (0.1, 0.0, 1.0), (0.2, 0.0, 1.0), (0.3, 0.0, 1.0)]
        branch_pts = [(0.1, 0.0, 1.0), (0.1, 0.1, 1.0), (0.1, 0.2, 1.0)]
        cases = (
            # 99 is out of range for the 3-point branch.
            ("out_of_range_index", [99], [1], "out of range"),
            # Two sites on the branch but only one partner index on the trunk.
            ("mismatched_index_lengths", [0, 1], [1], "differ in length"),
        )
        for name, indices0, indices1, regex in cases:
            with self.subTest(junction=name):
                stage = _deformable_stage()
                _add_cable_curve(stage, "/World/Trunk", trunk_pts)
                _add_cable_curve(stage, "/World/Branch", branch_pts)
                _add_physics_attachment(
                    stage,
                    "/World/Junction",
                    src0="/World/Branch",
                    src1="/World/Trunk",
                    type0="point",
                    type1="point",
                    indices0=indices0,
                    indices1=indices1,
                )

                builder = newton.ModelBuilder()
                with self.assertWarnsRegex(UserWarning, regex):
                    result = builder.add_usd(stage, return_deformable_results=True)

                # The malformed junction does not weld: both curves import independently.
                tj0, tj1 = group_range(builder, "cable", "/World/Trunk", "joint")
                self.assertIn("/World/Branch", group_labels(builder, "cable"))
                self.assertNotEqual(tj1 - tj0, 0)
                self.assertNotIn("graph_component", result["path_cable_attrs"]["/World/Trunk"])

    def test_heterogeneous_welded_cable_materials_warn(self):
        """Warn when welded curves use one stiffness material but retain local density.

        A welded graph flattens stiffness to the first curve's material, while density and
        geometry thickness remain local to each curve's segments.
        """
        stage = _deformable_stage()
        trunk_pts = [(0.0, 0.0, 1.0), (0.1, 0.0, 1.0), (0.2, 0.0, 1.0), (0.3, 0.0, 1.0)]
        branch_pts = [(0.1, 0.0, 1.0), (0.1, 0.1, 1.0), (0.1, 0.2, 1.0)]
        trunk = _add_cable_curve(stage, "/World/Trunk", trunk_pts, thickness=0.02)
        branch = _add_cable_curve(stage, "/World/Branch", branch_pts, thickness=0.06)
        _bind_deformable_material(stage, trunk.GetPrim(), "/World/TrunkMat", density=1000.0, youngsModulus=1.0e6)
        _bind_deformable_material(stage, branch.GetPrim(), "/World/BranchMat", density=2000.0, youngsModulus=2.0e6)
        _add_physics_attachment(
            stage,
            "/World/Junction",
            src0="/World/Branch",
            src1="/World/Trunk",
            type0="point",
            type1="point",
            indices0=[0],
            indices1=[1],
        )

        builder = newton.ModelBuilder()
        with self.assertWarnsRegex(UserWarning, "differing stiffness"):
            result = builder.add_usd(stage, return_deformable_results=True)

        # Still welded into one graph; each curve keeps its authored material and thickness metadata.
        self.assertIn("graph_component", result["path_cable_attrs"]["/World/Trunk"])
        self.assertIn("graph_component", result["path_cable_attrs"]["/World/Branch"])
        np.testing.assert_allclose(
            result["path_cable_attrs"]["/World/Trunk"]["simulation"]["thicknesses"]["values"], [0.02]
        )
        np.testing.assert_allclose(
            result["path_cable_attrs"]["/World/Branch"]["simulation"]["thicknesses"]["values"], [0.06]
        )
        self.assertEqual(result["path_cable_attrs"]["/World/Trunk"]["resolved_density"], 1000.0)
        self.assertEqual(result["path_cable_attrs"]["/World/Branch"]["resolved_density"], 2000.0)
        self.assertEqual(result["path_cable_attrs"]["/World/Trunk"]["material"]["density"], 1000.0)
        self.assertEqual(result["path_cable_attrs"]["/World/Branch"]["material"]["density"], 2000.0)
        # The branch keeps both its local geometry radius and its local density.
        bb0 = result["path_cable_map"]["/World/Branch"][0][0]
        self.assertAlmostEqual(float(builder.body_mass[bb0]), 2000.0 * math.pi * 0.03**2 * 0.1, delta=1e-3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
