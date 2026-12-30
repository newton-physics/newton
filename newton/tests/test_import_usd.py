# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import builtins
import hashlib
import itertools
import logging
import math
import os
import posixpath
import tempfile
import types
import unittest
import warnings
from contextlib import nullcontext
from functools import partial
from http.server import HTTPServer, SimpleHTTPRequestHandler
from threading import Thread
from typing import ClassVar
from unittest import mock
from urllib.parse import urlparse

import numpy as np
import warp as wp

import newton
import newton.examples
import newton.usd as usd
from newton import BodyFlags, JointType
from newton._src.geometry.flags import ShapeFlags
from newton._src.geometry.utils import transform_points
from newton._src.solvers.mujoco.constants import (
    SOLREF_MODE_FORCE_SPACE,
    SOLREF_MODE_MJCF_DEFAULT,
    SOLREF_MODE_RAW,
)
from newton._src.solvers.mujoco.utils import MjcEqualityTargetKind
from newton._src.usd import utils as usd_utils
from newton._src.usd._mesh_loading import _UdimTexture
from newton._src.utils.color import ColorSpace, color_linear_to_srgb
from newton.math import quat_between_axes
from newton.selection import ArticulationView
from newton.solvers import SolverMuJoCo
from newton.tests._usd_import_test_utils import _expect_jointless_articulation_warning
from newton.tests.unittest_utils import (
    MUJOCO_MODULES,
    add_function_test,
    assert_np_equal,
    get_cuda_test_devices,
    get_test_devices,
    patch_sys_module,
    requires,
)

devices = get_test_devices()


_PARTIAL_EQ_SOLREF_WARNING = r"Custom attribute 'mujoco:eq_solref' has \d+ values but frequency"


class TestImportUsdPhysics(unittest.TestCase):
    @requires("pxr.Usd")
    def test_nonfinite_contact_materials_rejected_at_finalize(self):
        """Reject imported non-finite contact materials while preserving finite values and shape labels."""
        from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        material = UsdShade.Material.Define(stage, "/World/Material")
        physics_material = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
        friction = physics_material.CreateDynamicFrictionAttr(0.4)
        restitution = physics_material.CreateRestitutionAttr(0.2)
        for path in ("/World/Valid", "/World/Invalid"):
            cube = UsdGeom.Cube.Define(stage, path)
            UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
            if path == "/World/Invalid":
                UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(material, materialPurpose="physics")
                kh = cube.GetPrim().CreateAttribute("newton:hydroelasticStiffness", Sdf.ValueTypeNames.Float)
                kh.Set(1.0e5)

        builder = newton.ModelBuilder()
        result = builder.add_usd(stage, load_visual_shapes=False)
        shape = result["path_shape_map"]["/World/Invalid"]
        model = builder.finalize(device="cpu")
        self.assertAlmostEqual(model.shape_material_mu.numpy()[shape], 0.4, places=6)
        self.assertAlmostEqual(model.shape_material_restitution.numpy()[shape], 0.2, places=6)
        self.assertEqual(model.shape_material_kh.numpy()[shape], 1.0e5)

        for usd_attr, attribute in (
            (friction, "shape_material_mu"),
            (restitution, "shape_material_restitution"),
            (kh, "shape_material_kh"),
        ):
            original = usd_attr.Get()
            for value in (float("nan"), float("inf")):
                with self.subTest(attribute=attribute, value=value):
                    usd_attr.Set(value)
                    builder = newton.ModelBuilder()
                    result = builder.add_usd(stage, load_visual_shapes=False)
                    shape = result["path_shape_map"]["/World/Invalid"]
                    self.assertFalse(math.isfinite(getattr(builder, attribute)[shape]))
                    with self.assertRaisesRegex(ValueError, rf"{attribute}.*shape {shape}.*/World/Invalid.*finite"):
                        builder.finalize(device="cpu")
            usd_attr.Set(original)

    @requires("pxr.Usd")
    def test_material_binding_outside_import_root(self):
        """Import shared physics materials without importing unrelated bodies."""
        from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

        root_path = "/World/envs/env_0"
        for material_root in (root_path, "/World"):
            with self.subTest(material_root=material_root):
                stage = Usd.Stage.CreateInMemory()
                UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
                UsdGeom.SetStageMetersPerUnit(stage, 1.0)
                UsdGeom.Xform.Define(stage, root_path)
                material = UsdShade.Material.Define(stage, f"{material_root}/PhysicsMaterials/Shared")
                physics_material = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
                physics_material.CreateStaticFrictionAttr(0.7)
                physics_material.CreateDynamicFrictionAttr(0.4)
                physics_material.CreateRestitutionAttr(0.2)

                for path in (f"{root_path}/Body0", f"{root_path}/Body1", "/World/envs/env_1/Body"):
                    body = UsdGeom.Cube.Define(stage, path)
                    UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
                    UsdPhysics.MassAPI.Apply(body.GetPrim()).CreateMassAttr(1.0)
                    UsdPhysics.CollisionAPI.Apply(body.GetPrim())
                    UsdShade.MaterialBindingAPI.Apply(body.GetPrim()).Bind(material, materialPurpose="physics")

                builder = newton.ModelBuilder()
                result = builder.add_usd(stage, root_path=root_path, load_visual_shapes=False)
                self.assertEqual(set(result["path_body_map"]), {f"{root_path}/Body0", f"{root_path}/Body1"})
                self.assertEqual(set(result["path_shape_map"]), {f"{root_path}/Body0", f"{root_path}/Body1"})
                self.assertEqual(builder.body_count, 2)
                self.assertEqual(builder.shape_count, 2)
                for shape in result["path_shape_map"].values():
                    self.assertAlmostEqual(builder.shape_material_mu[shape], 0.4, places=6)
                    self.assertAlmostEqual(builder.shape_material_restitution[shape], 0.2, places=6)

    @requires("pxr.Usd")
    def test_per_import_shape_defaults(self):
        """Keep unbound material and shape defaults independent between imports."""
        from pxr import Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdPhysics.Scene.Define(stage, "/physicsScene")
        cube = UsdGeom.Cube.Define(stage, "/Body")
        UsdPhysics.RigidBodyAPI.Apply(cube.GetPrim())
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())

        for scale in (1.0, 2.0):
            with self.subTest(scale=scale):
                builder = newton.ModelBuilder()
                defaults = builder.default_shape_cfg
                defaults.mu = scale * 0.1
                defaults.mu_torsional = scale * 0.2
                defaults.mu_rolling = scale * 0.3
                defaults.restitution = scale * 0.4
                defaults.density = scale * 123.0
                defaults.ke = scale * 1000.0
                defaults.kd = scale * 10.0
                defaults.margin = scale * 0.01
                defaults.sdf_max_resolution = int(scale) * 32
                result = builder.add_usd(stage)
                shape = result["path_shape_map"]["/Body"]
                for key in ("mu", "mu_torsional", "mu_rolling", "restitution", "ke", "kd"):
                    self.assertAlmostEqual(getattr(builder, f"shape_material_{key}")[shape], getattr(defaults, key))
                self.assertAlmostEqual(builder.shape_margin[shape], defaults.margin)
                self.assertEqual(builder.shape_sdf_max_resolution[shape], defaults.sdf_max_resolution)
                self.assertAlmostEqual(builder.body_mass[result["path_body_map"]["/Body"]], defaults.density * 8.0)

    @requires("pxr.Usd")
    def test_rigid_body_velocity(self):
        """Import rigid-body velocities correctly with either body ordering."""
        for bodies_follow_joint_ordering in (False, True):
            with self.subTest(bodies_follow_joint_ordering=bodies_follow_joint_ordering):
                self._check_rigid_body_velocity(bodies_follow_joint_ordering=bodies_follow_joint_ordering)

    def _check_rigid_body_velocity(self, **import_kwargs):
        """Import a rotated body and check its body and joint velocities."""
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.Xform.Define(stage, "/World")
        body = UsdGeom.Cube.Define(stage, "/World/Body")
        body.AddRotateYOp().Set(90.0)
        UsdPhysics.ArticulationRootAPI.Apply(body.GetPrim())
        rigid_body = UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
        rigid_body.CreateVelocityAttr().Set(Gf.Vec3f(1.0, 2.0, 3.0))
        rigid_body.CreateAngularVelocityAttr().Set(Gf.Vec3f(90.0, 0.0, 0.0))
        UsdPhysics.CollisionAPI.Apply(body.GetPrim())
        mass = UsdPhysics.MassAPI.Apply(body.GetPrim())
        mass.CreateMassAttr().Set(1.0)
        mass.CreateCenterOfMassAttr().Set(Gf.Vec3f(0.0, 1.0, 0.0))
        mass.CreateDiagonalInertiaAttr().Set(Gf.Vec3f(1.0))

        scene_xform = wp.transform(
            (10.0, 20.0, 30.0),
            wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 0.5 * wp.pi),
        )
        builder = newton.ModelBuilder()
        result = builder.add_usd(stage, xform=scene_xform, **import_kwargs)
        body_id = result["path_body_map"]["/World/Body"]
        model = builder.finalize()
        expected = np.asarray((-2.0, 3.0, -1.0, 0.0, 0.0, -0.5 * np.pi))

        assert_np_equal(model.body_qd.numpy()[body_id], expected, tol=1.0e-5)
        assert_np_equal(model.joint_qd.numpy(), expected, tol=1.0e-5)

        state = model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state)
        assert_np_equal(state.body_qd.numpy()[body_id], expected, tol=1.0e-5)

    @requires("pxr.Usd")
    def test_physx_joint_state_velocity_units(self):
        """PhysX joint-state angular velocities are authored in deg/s and imported in rad/s."""
        from pxr import Sdf, Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        def connect(joint, body_name):
            # Each joint attaches its own body to the world.
            body = UsdGeom.Xform.Define(stage, f"/World/{body_name}")
            UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
            UsdPhysics.MassAPI.Apply(body.GetPrim()).CreateMassAttr().Set(1.0)
            joint.CreateBody1Rel().SetTargets([body.GetPath()])
            return joint.GetPrim()

        def set_state(prim, axis, position, velocity):
            for quantity, value in (("position", position), ("velocity", velocity)):
                prim.CreateAttribute(f"state:{axis}:physics:{quantity}", Sdf.ValueTypeNames.Float).Set(value)

        revolute = UsdPhysics.RevoluteJoint.Define(stage, "/World/Revolute")
        revolute.CreateAxisAttr().Set(UsdPhysics.Tokens.z)
        set_state(connect(revolute, "Hinge"), "angular", 90.0, 180.0)

        prismatic = UsdPhysics.PrismaticJoint.Define(stage, "/World/Prismatic")
        prismatic.CreateAxisAttr().Set(UsdPhysics.Tokens.x)
        set_state(connect(prismatic, "Slider"), "linear", 0.25, 0.5)

        d6 = connect(UsdPhysics.Joint.Define(stage, "/World/D6"), "Gimbal")
        # Keep rotX as the only DOF by explicitly locking the other five axes.
        for axis in ("transX", "transY", "transZ", "rotY", "rotZ"):
            locked = UsdPhysics.LimitAPI.Apply(d6, axis)
            locked.CreateLowAttr(0.0)
            locked.CreateHighAttr(0.0)
        limit = UsdPhysics.LimitAPI.Apply(d6, "rotX")
        limit.CreateLowAttr().Set(-180.0)
        limit.CreateHighAttr().Set(180.0)
        set_state(d6, "rotX", 90.0, 180.0)

        # Two world joints on one body are merged into a single D6 (linear DOFs first).
        merged_slide = UsdPhysics.PrismaticJoint.Define(stage, "/World/MergedSlide")
        merged_slide.CreateAxisAttr().Set(UsdPhysics.Tokens.x)
        set_state(connect(merged_slide, "Merged"), "linear", 0.25, 0.5)
        merged_hinge = UsdPhysics.RevoluteJoint.Define(stage, "/World/MergedHinge")
        merged_hinge.CreateAxisAttr().Set(UsdPhysics.Tokens.z)
        merged_hinge.CreateBody1Rel().SetTargets(["/World/Merged"])
        set_state(merged_hinge.GetPrim(), "angular", 90.0, 180.0)

        builder = newton.ModelBuilder()
        result = builder.add_usd(stage, schema_resolvers=[usd.SchemaResolverPhysx()])
        joint_q, joint_qd = np.asarray(builder.joint_q), np.asarray(builder.joint_qd)
        for path, offset, position, velocity in (
            ("/World/Revolute", 0, 0.5 * np.pi, np.pi),
            ("/World/Prismatic", 0, 0.25, 0.5),
            ("/World/D6", 0, 0.5 * np.pi, np.pi),
        ):
            with self.subTest(joint=path):
                joint = result["path_joint_map"][path]
                self.assertAlmostEqual(joint_q[builder.joint_q_start[joint] + offset], position, places=5)
                self.assertAlmostEqual(joint_qd[builder.joint_qd_start[joint] + offset], velocity, places=5)

        merged = result["path_joint_map"]["/World/MergedHinge"]
        self.assertEqual(result["path_joint_map"]["/World/MergedSlide"], merged)
        qd_start = builder.joint_qd_start[merged]
        np.testing.assert_allclose(joint_qd[qd_start : qd_start + 2], [0.5, np.pi], atol=1e-5)

    @requires("pxr.Usd")
    def test_rigid_body_velocity_with_collapsed_fixed_joint(self):
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        articulation = UsdGeom.Xform.Define(stage, "/World")
        UsdPhysics.ArticulationRootAPI.Apply(articulation.GetPrim())

        def add_body(path, position, center_of_mass, velocity):
            body = UsdGeom.Cube.Define(stage, path)
            body.AddTranslateOp().Set(position)
            rigid_body = UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
            rigid_body.CreateVelocityAttr().Set(velocity)
            rigid_body.CreateAngularVelocityAttr().Set(Gf.Vec3f(0.0, 0.0, 90.0))
            UsdPhysics.CollisionAPI.Apply(body.GetPrim())
            mass = UsdPhysics.MassAPI.Apply(body.GetPrim())
            mass.CreateMassAttr().Set(1.0)
            mass.CreateCenterOfMassAttr().Set(center_of_mass)
            mass.CreateDiagonalInertiaAttr().Set(Gf.Vec3f(1.0))
            return body

        root = add_body("/World/Root", Gf.Vec3d(0.0), Gf.Vec3f(0.0), Gf.Vec3f(0.0))
        child = add_body(
            "/World/Child",
            Gf.Vec3d(2.0, 0.0, 0.0),
            Gf.Vec3f(0.5, 0.0, 0.0),
            Gf.Vec3f(0.0, 1.25 * np.pi, 0.0),
        )
        joint = UsdPhysics.FixedJoint.Define(stage, "/World/Joint")
        joint.CreateBody0Rel().SetTargets([root.GetPath()])
        joint.CreateBody1Rel().SetTargets([child.GetPath()])
        joint.CreateLocalPos0Attr().Set(Gf.Vec3f(2.0, 0.0, 0.0))

        builder = newton.ModelBuilder()
        result = builder.add_usd(stage, collapse_fixed_joints=True)
        body_id = result["path_body_map"]["/World/Root"]
        self.assertEqual(body_id, result["path_body_map"]["/World/Child"])
        model = builder.finalize()
        expected = np.asarray((0.0, 0.625 * np.pi, 0.0, 0.0, 0.0, 0.5 * np.pi))

        assert_np_equal(model.body_com.numpy()[body_id], np.asarray((1.25, 0.0, 0.0)), tol=1.0e-6)
        assert_np_equal(model.body_qd.numpy()[body_id], expected, tol=1.0e-6)
        assert_np_equal(model.joint_qd.numpy(), expected, tol=1.0e-6)

        state = model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state)
        assert_np_equal(state.body_qd.numpy()[body_id], expected, tol=1.0e-6)

    @requires("pxr.Usd")
    def test_mass_calculations(self):
        builder = newton.ModelBuilder()

        _ = builder.add_usd(
            os.path.join(os.path.dirname(__file__), "assets", "ant.usda"),
            collapse_fixed_joints=True,
        )

        np.testing.assert_allclose(
            np.array(builder.body_mass),
            np.array(
                [
                    0.09677605,
                    0.00783155,
                    0.01351844,
                    0.00783155,
                    0.01351844,
                    0.00783155,
                    0.01351844,
                    0.00783155,
                    0.01351844,
                ]
            ),
            rtol=1e-5,
            atol=1e-7,
        )

    @requires("pxr.Usd")
    def test_mass_fallback_instanced_colliders(self):
        """Regression test: bodies with PhysicsMassAPI but no authored mass properties
        and instanceable collision shapes must get positive mass from shape accumulation.

        When collision shapes live inside instanceable prims, USD's
        ComputeMassProperties cannot traverse into them and returns invalid results
        (mass < 0). The importer must fall back to the mass properties already
        accumulated by the builder during add_shape_*() calls, and respect the
        body-level authored density instead of the builder's default shape density.
        """
        from pxr import Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        # Create a prototype with a collision sphere (outside the body hierarchy).
        stage.OverridePrim("/Prototype_Collisions")
        radius = 0.5
        sphere = UsdGeom.Sphere.Define(stage, "/Prototype_Collisions/sphere")
        sphere.CreateRadiusAttr().Set(radius)
        UsdPhysics.CollisionAPI.Apply(sphere.GetPrim())

        # Create a rigid body with MassAPI applied and only density authored.
        body_density = 5.0
        body_xform = UsdGeom.Xform.Define(stage, "/World/Body")
        body_prim = body_xform.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(body_prim)
        mass_api = UsdPhysics.MassAPI.Apply(body_prim)
        mass_api.CreateDensityAttr().Set(body_density)

        # Reference the collision prototype as an instanceable prim.
        collisions = stage.DefinePrim("/World/Body/collisions")
        collisions.GetReferences().AddInternalReference("/Prototype_Collisions")
        collisions.SetInstanceable(True)

        builder = newton.ModelBuilder()
        builder.add_usd(stage)

        self.assertEqual(builder.body_count, 1)
        # Expected mass = body_density * sphere_volume = 5 * (4/3 * pi * 0.5^3).
        expected_mass = body_density * (4.0 / 3.0 * np.pi * radius**3)
        np.testing.assert_allclose(builder.body_mass[0], expected_mass, rtol=1e-5)
        # Verify inertia is also positive (not garbage).
        inertia = np.array(builder.body_inertia[0]).reshape(3, 3)
        self.assertGreater(np.trace(inertia), 0.0, "Body inertia trace must be positive")

    @requires("pxr.Usd")
    def test_mass_fallback_instanced_collider_massapi_without_body_massapi(self):
        """Test collider MassAPI fallback through instance proxies without body MassAPI."""
        from pxr import Usd, UsdGeom, UsdPhysics

        radius = 0.5
        sphere_volume = (4.0 / 3.0) * np.pi * radius**3
        cases = {
            "mass": (3.0, None, 3.0),
            "density": (None, 5.0, 5.0 * sphere_volume),
        }
        for name, (mass, density, expected_mass) in cases.items():
            with self.subTest(name=name):
                stage = Usd.Stage.CreateInMemory()
                UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
                UsdGeom.SetStageMetersPerUnit(stage, 1.0)
                UsdPhysics.Scene.Define(stage, "/physicsScene")

                stage.OverridePrim("/Prototype_Collisions")
                sphere = UsdGeom.Sphere.Define(stage, "/Prototype_Collisions/sphere")
                sphere.CreateRadiusAttr().Set(radius)
                sphere_prim = sphere.GetPrim()
                UsdPhysics.CollisionAPI.Apply(sphere_prim)
                mass_api = UsdPhysics.MassAPI.Apply(sphere_prim)
                if mass is not None:
                    mass_api.CreateMassAttr().Set(mass)
                if density is not None:
                    mass_api.CreateDensityAttr().Set(density)

                body = UsdGeom.Xform.Define(stage, "/World/Body")
                UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
                collisions = stage.DefinePrim("/World/Body/collisions")
                collisions.GetReferences().AddInternalReference("/Prototype_Collisions")
                collisions.SetInstanceable(True)

                builder = newton.ModelBuilder()
                builder.add_usd(stage)

                self.assertAlmostEqual(builder.body_mass[0], expected_mass, places=5)
                expected_inertia = (2.0 / 5.0) * expected_mass * radius**2
                np.testing.assert_allclose(
                    np.array(builder.body_inertia[0]).reshape(3, 3),
                    np.diag([expected_inertia, expected_inertia, expected_inertia]),
                    rtol=1e-5,
                    atol=1e-6,
                )

    @requires("pxr.Usd")
    def test_kinematic_enabled_flag(self):
        """USD bodies with physics:kinematicEnabled=true get BodyFlags.KINEMATIC."""
        from pxr import Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        # Kinematic root body
        kin_xform = UsdGeom.Xform.Define(stage, "/World/Kinematic")
        kin_prim = kin_xform.GetPrim()
        rb_api = UsdPhysics.RigidBodyAPI.Apply(kin_prim)
        rb_api.CreateKinematicEnabledAttr().Set(True)
        mass_api = UsdPhysics.MassAPI.Apply(kin_prim)
        mass_api.CreateMassAttr().Set(1.0)
        sphere = UsdGeom.Sphere.Define(stage, "/World/Kinematic/Sphere")
        UsdPhysics.CollisionAPI.Apply(sphere.GetPrim())

        # Dynamic body
        dyn_xform = UsdGeom.Xform.Define(stage, "/World/Dynamic")
        dyn_prim = dyn_xform.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(dyn_prim)
        mass_api2 = UsdPhysics.MassAPI.Apply(dyn_prim)
        mass_api2.CreateMassAttr().Set(1.0)
        sphere2 = UsdGeom.Sphere.Define(stage, "/World/Dynamic/Sphere")
        UsdPhysics.CollisionAPI.Apply(sphere2.GetPrim())

        builder = newton.ModelBuilder()
        builder.add_usd(stage)

        kin_idx = builder.body_label.index("/World/Kinematic")
        dyn_idx = builder.body_label.index("/World/Dynamic")
        self.assertTrue(builder.body_flags[kin_idx] & int(BodyFlags.KINEMATIC))
        self.assertEqual(builder.body_flags[dyn_idx], int(BodyFlags.DYNAMIC))

        model = builder.finalize()
        flags = model.body_flags.numpy()
        self.assertTrue(flags[kin_idx] & int(BodyFlags.KINEMATIC))
        self.assertEqual(flags[dyn_idx], int(BodyFlags.DYNAMIC))

    @requires("pxr.Usd")
    def test_kinematic_enabled_articulation(self):
        """Kinematic flag is parsed for articulation root bodies from USD."""
        builder = newton.ModelBuilder()
        builder.add_usd(os.path.join(os.path.dirname(__file__), "assets", "actuator_test.usda"))

        base_idx = builder.body_label.index("/World/Robot/Base")
        self.assertTrue(builder.body_flags[base_idx] & int(BodyFlags.KINEMATIC))

        # Non-root links should be dynamic
        link1_idx = builder.body_label.index("/World/Robot/Link1")
        link2_idx = builder.body_label.index("/World/Robot/Link2")
        self.assertEqual(builder.body_flags[link1_idx], int(BodyFlags.DYNAMIC))
        self.assertEqual(builder.body_flags[link2_idx], int(BodyFlags.DYNAMIC))

    @requires("pxr.Usd")
    def test_import_cube_cylinder_joint_count(self):
        builder = newton.ModelBuilder()
        import_results = builder.add_usd(
            os.path.join(os.path.dirname(__file__), "assets", "cube_cylinder.usda"),
            collapse_fixed_joints=True,
        )
        self.assertEqual(builder.body_count, 1)
        # Two colliders, each of which keeps its authored topology as a visual shape
        # because its collision geometry is approximated.
        self.assertEqual(builder.shape_count, 4)
        self.assertEqual(builder.joint_count, 1)

        usd_path_to_shape = import_results["path_shape_map"]
        expected = {
            "/World/Cylinder_dynamic/cylinder_reverse/mesh_0": {"mu": 0.2, "restitution": 0.3},
            "/World/Cube_static/cube2/mesh_0": {"mu": 0.75, "restitution": 0.3},
        }
        # Reverse mapping: shape index -> USD path. Visual copies are not in the map.
        shape_idx_to_usd_path = {v: k for k, v in usd_path_to_shape.items()}
        for shape_idx in range(builder.shape_count):
            usd_path = shape_idx_to_usd_path.get(shape_idx)
            if usd_path in expected:
                self.assertAlmostEqual(builder.shape_material_mu[shape_idx], expected[usd_path]["mu"], places=5)
                self.assertAlmostEqual(
                    builder.shape_material_restitution[shape_idx], expected[usd_path]["restitution"], places=5
                )

    @requires("pxr.Usd", "scipy")
    def test_mesh_approximation(self):
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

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
            return (vertices, indices)

        def create_collision_mesh(name, vertices, indices, approximation_method):
            mesh = UsdGeom.Mesh.Define(stage, name)
            UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())

            mesh.CreateFaceVertexCountsAttr().Set([3] * (len(indices) // 3))
            mesh.CreateFaceVertexIndicesAttr().Set(indices.tolist())
            mesh.CreatePointsAttr().Set([Gf.Vec3f(*p) for p in vertices.tolist()])
            mesh.CreateDoubleSidedAttr().Set(False)

            prim = mesh.GetPrim()
            meshColAPI = UsdPhysics.MeshCollisionAPI.Apply(prim)
            meshColAPI.GetApproximationAttr().Set(approximation_method)
            return prim

        def npsorted(x):
            return np.array(sorted(x))

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        self.assertTrue(stage)

        scene = UsdPhysics.Scene.Define(stage, "/physicsScene")
        self.assertTrue(scene)

        scale = wp.vec3(1.0, 3.0, 0.2)
        tf = wp.transform(wp.vec3(1.0, 2.0, 3.0), wp.quat_identity())
        vertices, indices = box_mesh(scale=scale, transform=tf)

        create_collision_mesh("/meshOriginal", vertices, indices, UsdPhysics.Tokens.none)
        create_collision_mesh("/meshConvexHull", vertices, indices, UsdPhysics.Tokens.convexHull)
        create_collision_mesh("/meshBoundingSphere", vertices, indices, UsdPhysics.Tokens.boundingSphere)
        create_collision_mesh("/meshBoundingCube", vertices, indices, UsdPhysics.Tokens.boundingCube)

        builder = newton.ModelBuilder()
        builder.add_usd(stage, mesh_maxhullvert=4)

        self.assertEqual(builder.body_count, 0)
        # The three approximated colliders each keep their authored topology as an
        # appended visual shape; the unapproximated one needs no copy. Collider
        # indices are unchanged, so the positional assertions below still hold.
        self.assertEqual(builder.shape_count, 7)
        self.assertEqual(
            builder.shape_type,
            [
                newton.GeoType.MESH,
                newton.GeoType.CONVEX_MESH,
                newton.GeoType.SPHERE,
                newton.GeoType.BOX,
                newton.GeoType.MESH,
                newton.GeoType.MESH,
                newton.GeoType.MESH,
            ],
        )
        for collider, visual in ((1, 4), (2, 5), (3, 6)):
            self.assertFalse(builder.shape_flags[collider] & ShapeFlags.VISIBLE)
            self.assertTrue(builder.shape_flags[collider] & ShapeFlags.COLLIDE_SHAPES)
            self.assertTrue(builder.shape_flags[visual] & ShapeFlags.VISIBLE)
            self.assertFalse(builder.shape_flags[visual] & ShapeFlags.COLLIDE_SHAPES)
            # The visual keeps the authored mesh, not the approximation.
            assert_np_equal(builder.shape_source[visual].vertices, vertices)
            assert_np_equal(builder.shape_source[visual].indices, indices)

        # original mesh
        mesh_original = builder.shape_source[0]
        self.assertEqual(mesh_original.vertices.shape, (8, 3))
        assert_np_equal(mesh_original.vertices, vertices)
        assert_np_equal(mesh_original.indices, indices)

        # convex hull
        mesh_convex_hull = builder.shape_source[1]
        self.assertEqual(mesh_convex_hull.vertices.shape, (4, 3))
        self.assertEqual(builder.shape_type[1], newton.GeoType.CONVEX_MESH)

        # bounding sphere
        self.assertIsNone(builder.shape_source[2])
        self.assertEqual(builder.shape_type[2], newton.GeoType.SPHERE)
        self.assertAlmostEqual(builder.shape_scale[2][0], wp.length(scale))
        assert_np_equal(np.array(builder.shape_transform[2].p), np.array(tf.p), tol=1.0e-4)

        # bounding box
        assert_np_equal(npsorted(builder.shape_scale[3]), npsorted(scale), tol=1.0e-5)
        # only compare the position since the rotation is not guaranteed to be the same
        assert_np_equal(np.array(builder.shape_transform[3].p), np.array(tf.p), tol=1.0e-4)

    @requires("pxr.Usd", "scipy")
    def test_mesh_approximation_cfg(self):
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        def create_collision_mesh(name, approximation_method):
            box = newton.Mesh.create_box(
                1.0,
                1.0,
                1.0,
                duplicate_vertices=False,
                compute_normals=False,
                compute_uvs=False,
                compute_inertia=False,
            )
            mesh = UsdGeom.Mesh.Define(stage, name)
            UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
            mesh.CreateFaceVertexCountsAttr().Set([3] * (len(box.indices) // 3))
            mesh.CreateFaceVertexIndicesAttr().Set(box.indices.tolist())
            mesh.CreatePointsAttr().Set([Gf.Vec3f(*p) for p in box.vertices.tolist()])
            meshColAPI = UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim())
            meshColAPI.GetApproximationAttr().Set(approximation_method)

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdPhysics.Scene.Define(stage, "/physicsScene")
        create_collision_mesh("/meshDecomposition", UsdPhysics.Tokens.convexDecomposition)
        create_collision_mesh("/meshConvexHull", UsdPhysics.Tokens.convexHull)

        self.assertEqual(newton.ModelBuilder().default_mesh_approximation_cfg.coacd_threshold, 0.05)

        captured = {}
        fake_coacd = types.ModuleType("coacd")
        fake_coacd.Mesh = lambda vertices, indices: (vertices, indices)

        def run_coacd(cmesh, **kwargs):
            captured.update(kwargs)
            return [cmesh]

        fake_coacd.run_coacd = run_coacd

        with patch_sys_module("coacd", fake_coacd), mock.patch.object(newton.config, "cache_dir_meshes", None):
            builder = newton.ModelBuilder()
            builder.add_usd(stage)
            self.assertEqual(captured["threshold"], 0.05)

            captured.clear()
            builder = newton.ModelBuilder()
            builder.default_mesh_approximation_cfg.coacd_threshold = 0.5
            builder.add_usd(stage)
            self.assertEqual(captured["threshold"], 0.5)

    @requires("pxr.Usd", "scipy")
    def test_physx_convex_decomposition_limits(self):
        """Import opt-in PhysX limits without merging disconnected components."""
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

        class LaterHullResolver(usd.SchemaResolver):
            name = "later"
            mapping: ClassVar[dict] = {
                usd.PrimType.SHAPE: {"max_hull_vertices": usd.SchemaResolver.SchemaAttribute("later:hullVertexLimit")}
            }

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdPhysics.Scene.Define(stage, "/physicsScene")
        source = newton.Mesh.create_sphere(
            num_latitudes=8, num_longitudes=12, compute_normals=False, compute_uvs=False, compute_inertia=False
        )
        for name in ("/Plain", "/Physx", "/Default", "/Other", "/Hull"):
            vertices, indices = source.vertices, source.indices
            if name == "/Physx":
                vertices = np.concatenate((vertices, vertices + np.array([10.0, 0.0, 0.0])))
                indices = np.concatenate((indices, indices + len(source.vertices)))
            mesh = UsdGeom.Mesh.Define(stage, name)
            mesh.CreateFaceVertexCountsAttr().Set([3] * (len(indices) // 3))
            mesh.CreateFaceVertexIndicesAttr().Set(indices.tolist())
            mesh.CreatePointsAttr().Set([Gf.Vec3f(*point) for point in vertices.tolist()])
            prim = mesh.GetPrim()
            prim.CreateAttribute("later:hullVertexLimit", Sdf.ValueTypeNames.Int).Set(12)
            UsdPhysics.CollisionAPI.Apply(prim)
            approximation = UsdPhysics.Tokens.convexHull if name == "/Hull" else UsdPhysics.Tokens.convexDecomposition
            UsdPhysics.MeshCollisionAPI.Apply(prim).GetApproximationAttr().Set(approximation)
            if name != "/Plain":
                prim.AddAppliedSchema("PhysxConvexDecompositionCollisionAPI")
            if name in ("/Plain", "/Physx", "/Other", "/Hull"):
                hulls, vertices = (1, 8) if name == "/Physx" else (2, 16)
                prim.CreateAttribute("physxConvexDecompositionCollision:maxConvexHulls", Sdf.ValueTypeNames.Int).Set(
                    hulls
                )
                prim.CreateAttribute("physxConvexDecompositionCollision:hullVertexLimit", Sdf.ValueTypeNames.Int).Set(
                    vertices
                )
                prim.CreateAttribute("physxConvexHullCollision:hullVertexLimit", Sdf.ValueTypeNames.Int).Set(
                    4 if name == "/Other" else 32
                )
        calls = []
        fake_coacd = types.ModuleType("coacd")
        fake_coacd.Mesh = lambda vertices, indices: (vertices, indices)

        def run_coacd(cmesh, **kwargs):
            calls.append(kwargs)
            return [cmesh]

        fake_coacd.run_coacd = run_coacd
        for physx_resolver, later_resolver in ((False, False), (True, False), (True, True)):
            for load_visual_shapes in (False, True):
                with self.subTest(
                    physx_resolver=physx_resolver, later_resolver=later_resolver, load_visual_shapes=load_visual_shapes
                ):
                    calls.clear()
                    builder = newton.ModelBuilder()
                    resolvers = [usd.SchemaResolverPhysx()] if physx_resolver else []
                    if later_resolver:
                        resolvers.append(LaterHullResolver())
                    with patch_sys_module("coacd", fake_coacd):
                        builder.add_usd(
                            stage,
                            load_visual_shapes=load_visual_shapes,
                            schema_resolvers=resolvers,
                        )
                    merged = [call for call in calls if call["merge"]]
                    self.assertEqual(
                        sorted(call["max_convex_hull"] for call in merged), [1, 1, 2, 32] if physx_resolver else []
                    )
                    self.assertTrue(all(not call.get("decimate", False) for call in calls))
                    self.assertTrue(all("max_ch_vertex" not in call for call in calls))
                    hulls = [i for i, kind in enumerate(builder.shape_type) if kind == newton.GeoType.CONVEX_MESH]
                    self.assertEqual(len(hulls), 6)
                    expected = {"/Plain": 32, "/Physx": 8, "/Default": 64, "/Other": 16, "/Hull": 32}
                    if later_resolver:
                        expected["/Default"] = 12
                    for shape in hulls:
                        label = builder.shape_label[shape]
                        path = next(path for path in expected if label.startswith(path))
                        limit = expected[path] if physx_resolver else newton.Mesh.MAX_HULL_VERTICES
                        self.assertEqual(builder.shape_source[shape].maxhullvert, limit)
                        self.assertLessEqual(len(builder.shape_source[shape].vertices), limit)
                        if path == "/Physx":
                            # Each separated component keeps its own hull, even with a budget of one.
                            extent = builder.shape_source[shape].vertices[:, 0]
                            self.assertLess(float(np.ptp(extent)), 3.0)
                    for device in devices:
                        with self.subTest(device=device):
                            model = builder.finalize(device=device)
                            self.assertEqual(model.shape_count, builder.shape_count)
                            self.assertTrue(np.isfinite(model.shape_scale.numpy()).all())

    @requires("pxr.Usd", "scipy")
    def test_instanced_mesh_colliders_share_geometry(self):
        """Share instanced USD meshes and their approximations, keeping per-instance materials."""
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdPhysics.Scene.Define(stage, "/physicsScene")
        box = newton.Mesh.create_box(
            0.5,
            0.5,
            0.5,
            duplicate_vertices=False,
            compute_normals=False,
            compute_uvs=False,
            compute_inertia=False,
        )
        UsdGeom.Xform.Define(stage, "/Prototype")
        mesh = UsdGeom.Mesh.Define(stage, "/Prototype/Mesh")
        mesh.CreatePointsAttr().Set([Gf.Vec3f(*point) for point in box.vertices.tolist()])
        mesh.CreateFaceVertexCountsAttr().Set([3] * (len(box.indices) // 3))
        mesh.CreateFaceVertexIndicesAttr().Set(box.indices.tolist())
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr().Set("convexHull")

        material = UsdShade.Material.Define(stage, "/Looks/Red")
        shader = UsdShade.Shader.Define(stage, "/Looks/Red/Shader")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(1.0, 0.0, 0.0))
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")

        UsdGeom.Xform.Define(stage, "/World")
        for index in range(3):
            instance = UsdGeom.Xform.Define(stage, f"/World/Instance{index}")
            instance.AddTranslateOp().Set(Gf.Vec3d(2.0 * index, 0.0, 0.0))
            instance.GetPrim().GetReferences().AddInternalReference("/Prototype")
            instance.GetPrim().SetInstanceable(True)
        # A binding on the instance root reaches the instance's prototype mesh.
        instance2 = stage.GetPrimAtPath("/World/Instance2")
        UsdShade.MaterialBindingAPI.Apply(instance2).Bind(material)
        self.assertTrue(stage.GetPrimAtPath("/World/Instance0/Mesh").IsInstanceProxy())

        builder = newton.ModelBuilder()
        result = builder.add_usd(stage, root_path="/World")
        shapes = [result["path_shape_map"][f"/World/Instance{index}/Mesh"] for index in range(3)]
        sources = [builder.shape_source[shape] for shape in shapes]

        for shape in shapes:
            self.assertEqual(builder.shape_type[shape], newton.GeoType.CONVEX_MESH)
        # Identical instances share one approximated mesh instead of one copy per instance.
        self.assertIs(sources[0], sources[1])
        # An instance with a different resolved material keeps its own mesh and color.
        self.assertIsNot(sources[0], sources[2])
        np.testing.assert_allclose(sources[2].color, (1.0, 0.0, 0.0), atol=1e-6)
        self.assertIsNone(sources[0].color)

        visual_sources = {
            index: builder.shape_source[builder.shape_label.index(f"/World/Instance{index}/Mesh_visual")]
            for index in range(3)
        }
        self.assertIs(visual_sources[0], visual_sources[1])
        self.assertIsNot(visual_sources[0], visual_sources[2])
        np.testing.assert_allclose(visual_sources[2].color, (1.0, 0.0, 0.0), atol=1e-6)

    @requires("pxr.Usd")
    def test_instanced_colliders_keep_per_instance_properties(self):
        """Give every instance proxy its prototype collider's attributes and physics material."""
        from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

        from newton._src.usd.schemas import SchemaResolverNewton  # noqa: PLC0415

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdPhysics.Scene.Define(stage, "/physicsScene")
        UsdGeom.Xform.Define(stage, "/Prototype")
        cube = UsdGeom.Cube.Define(stage, "/Prototype/Cube")
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        cube.GetPrim().CreateAttribute("newton:contactMargin", Sdf.ValueTypeNames.Float).Set(0.01)

        slippery = UsdShade.Material.Define(stage, "/Physics/Slippery")
        UsdPhysics.MaterialAPI.Apply(slippery.GetPrim()).CreateDynamicFrictionAttr().Set(0.2)

        binding = UsdShade.MaterialBindingAPI.Apply(cube.GetPrim())
        binding.Bind(slippery, materialPurpose="physics")

        UsdGeom.Xform.Define(stage, "/World")
        paths = []
        for index in range(3):
            instance = UsdGeom.Xform.Define(stage, f"/World/Instance{index}")
            instance.GetPrim().GetReferences().AddInternalReference("/Prototype")
            instance.GetPrim().SetInstanceable(True)
            paths.append(f"/World/Instance{index}/Cube")
        self.assertTrue(stage.GetPrimAtPath(paths[0]).IsInstanceProxy())

        builder = newton.ModelBuilder()
        result = builder.add_usd(stage, root_path="/World", schema_resolvers=[SchemaResolverNewton()])
        shapes = [result["path_shape_map"][path] for path in paths]

        for shape in shapes:
            self.assertAlmostEqual(builder.shape_margin[shape], 0.01, places=6)
            self.assertAlmostEqual(builder.shape_material_mu[shape], 0.2, places=6)
        # Every instance path keeps its collected schema attributes.
        newton_attrs = result["schema_attrs"]["newton"]
        for path in paths:
            self.assertAlmostEqual(newton_attrs[path]["newton:contactMargin"], 0.01, places=6)

        # A custom resolver may read the instance root, so its values stay per instance.
        class InstanceRootMarginResolver(usd.SchemaResolver):
            name = "instance_root_margin"
            mapping: ClassVar[dict] = {
                usd.PrimType.SHAPE: {
                    "margin": usd.SchemaResolver.SchemaAttribute(
                        "test:margin", usd_value_getter=lambda prim: prim.GetParent().GetAttribute("test:margin").Get()
                    )
                }
            }

        for index in range(3):
            root = stage.GetPrimAtPath(f"/World/Instance{index}")
            root.CreateAttribute("test:margin", Sdf.ValueTypeNames.Float).Set(0.02 * (index + 1))
        builder = newton.ModelBuilder()
        resolvers = [InstanceRootMarginResolver(), SchemaResolverNewton()]
        result = builder.add_usd(stage, root_path="/World", schema_resolvers=resolvers)
        for index, path in enumerate(paths):
            self.assertAlmostEqual(builder.shape_margin[result["path_shape_map"][path]], 0.02 * (index + 1), places=6)

    @requires("pxr.Usd")
    def test_instanced_material_subsets_share_render_meshes(self):
        """Share material-subset render meshes across instances with per-instance labels."""
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        box = newton.Mesh.create_box(
            0.5,
            0.5,
            0.5,
            duplicate_vertices=False,
            compute_normals=False,
            compute_uvs=False,
            compute_inertia=False,
        )
        UsdGeom.Xform.Define(stage, "/Prototype")
        mesh = UsdGeom.Mesh.Define(stage, "/Prototype/Mesh")
        mesh.CreatePointsAttr().Set([Gf.Vec3f(*point) for point in box.vertices.tolist()])
        face_count = len(box.indices) // 3
        mesh.CreateFaceVertexCountsAttr().Set([3] * face_count)
        mesh.CreateFaceVertexIndicesAttr().Set(box.indices.tolist())

        colors = {"Red": (1.0, 0.0, 0.0), "Blue": (0.0, 0.0, 1.0)}
        for name, face_indices in (("Red", range(4)), ("Blue", range(4, 8))):
            material = UsdShade.Material.Define(stage, f"/Looks/{name}")
            shader = UsdShade.Shader.Define(stage, f"/Looks/{name}/Shader")
            shader.CreateIdAttr("UsdPreviewSurface")
            shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*colors[name]))
            material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
            subset = UsdGeom.Subset.CreateGeomSubset(
                mesh, name, UsdGeom.Tokens.face, list(face_indices), familyName="materialBind"
            )
            UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(material)

        UsdGeom.Xform.Define(stage, "/World")
        for index in range(3):
            instance = UsdGeom.Xform.Define(stage, f"/World/Instance{index}")
            instance.GetPrim().GetReferences().AddInternalReference("/Prototype")
            instance.GetPrim().SetInstanceable(True)

        builder = newton.ModelBuilder()
        result = builder.add_usd(stage, root_path="/World")
        shape_map = result["path_shape_map"]

        meshes = {}
        for index in range(3):
            for name, color in colors.items():
                path = f"/World/Instance{index}/Mesh/{name}"
                shape = shape_map[path]
                self.assertEqual(builder.shape_label[shape], path)
                np.testing.assert_allclose(builder.shape_source[shape].color, color, atol=1e-6)
                meshes[index, name] = builder.shape_source[shape]
            # The faces outside both subsets keep the parent mesh as their own render mesh.
            fallback = shape_map[f"/World/Instance{index}/Mesh"]
            meshes[index, None] = builder.shape_source[fallback]
            self.assertEqual(len(meshes[index, None].indices) // 3, face_count - 8)
        for name in (*colors, None):
            self.assertIs(meshes[0, name], meshes[1, name])
            self.assertIs(meshes[0, name], meshes[2, name])

    @requires("pxr.Usd")
    def test_instanced_meshes_keep_inherited_display_colors(self):
        """Keep displayColor inherited from each instance root while sharing geometry."""
        from pxr import Gf, Sdf, Usd, UsdGeom

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        box = newton.Mesh.create_box(
            0.5,
            0.5,
            0.5,
            duplicate_vertices=False,
            compute_normals=False,
            compute_uvs=False,
            compute_inertia=False,
        )
        UsdGeom.Xform.Define(stage, "/Prototype")
        mesh = UsdGeom.Mesh.Define(stage, "/Prototype/Mesh")
        mesh.CreatePointsAttr().Set([Gf.Vec3f(*point) for point in box.vertices.tolist()])
        mesh.CreateFaceVertexCountsAttr().Set([3] * (len(box.indices) // 3))
        mesh.CreateFaceVertexIndicesAttr().Set(box.indices.tolist())

        UsdGeom.Xform.Define(stage, "/World")
        colors = [(1.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)]
        for index, color in enumerate(colors):
            instance = UsdGeom.Xform.Define(stage, f"/World/Instance{index}")
            instance.GetPrim().GetReferences().AddInternalReference("/Prototype")
            instance.GetPrim().SetInstanceable(True)
            # Constant primvars authored on the instance root are inherited by the prototype mesh.
            primvar = UsdGeom.PrimvarsAPI(instance.GetPrim()).CreatePrimvar(
                "displayColor", Sdf.ValueTypeNames.Color3fArray, UsdGeom.Tokens.constant
            )
            primvar.Set([Gf.Vec3f(*color)])

        builder = newton.ModelBuilder()
        result = builder.add_usd(stage, root_path="/World")
        sources = [builder.shape_source[result["path_shape_map"][f"/World/Instance{i}/Mesh"]] for i in range(3)]

        for source, color in zip(sources, colors, strict=True):
            np.testing.assert_allclose(source.color, color, atol=1e-6)
        self.assertIs(sources[0], sources[1])
        self.assertIsNot(sources[0], sources[2])
        np.testing.assert_array_equal(sources[0].vertices, sources[2].vertices)

    @requires("pxr.Usd")
    def test_instanced_meshes_keep_material_selected_uv_sets(self):
        """Load each instance's UV set from the material bound to that instance."""
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.Xform.Define(stage, "/Prototype")
        mesh = UsdGeom.Mesh.Define(stage, "/Prototype/Mesh")
        mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)])
        mesh.CreateFaceVertexCountsAttr([4])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        primvars = UsdGeom.PrimvarsAPI(mesh.GetPrim())
        uv_sets = {
            "st": [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)],
            "st1": [(0.5, 0.5), (0.25, 0.5), (0.25, 0.25), (0.5, 0.25)],
        }
        for name, values in uv_sets.items():
            primvar = primvars.CreatePrimvar(name, Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
            primvar.Set(Vt.Vec2fArray(values))

        UsdGeom.Xform.Define(stage, "/World")
        for index, varname in enumerate(uv_sets):
            material = UsdShade.Material.Define(stage, f"/Looks/Material{index}")
            surface = UsdShade.Shader.Define(stage, f"/Looks/Material{index}/Surface")
            surface.CreateIdAttr("UsdPreviewSurface")
            texture = UsdShade.Shader.Define(stage, f"/Looks/Material{index}/Texture")
            texture.CreateIdAttr("UsdUVTexture")
            texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set("albedo.png")
            reader = UsdShade.Shader.Define(stage, f"/Looks/Material{index}/Reader")
            reader.CreateIdAttr("UsdPrimvarReader_float2")
            reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set(varname)
            texture.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
            surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
                texture.ConnectableAPI(), "rgb"
            )
            material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")

            instance = UsdGeom.Xform.Define(stage, f"/World/Instance{index}")
            instance.AddTranslateOp().Set(Gf.Vec3d(3.0 * index, 0.0, 0.0))
            instance.GetPrim().GetReferences().AddInternalReference("/Prototype")
            instance.GetPrim().SetInstanceable(True)
            binding = UsdShade.MaterialBindingAPI.Apply(instance.GetPrim())
            binding.Bind(material, UsdShade.Tokens.strongerThanDescendants)

        builder = newton.ModelBuilder()
        result = builder.add_usd(stage, root_path="/World")

        for index, values in enumerate(uv_sets.values()):
            source = builder.shape_source[result["path_shape_map"][f"/World/Instance{index}/Mesh"]]
            np.testing.assert_allclose(source.uvs, values)

    @requires("pxr.Usd")
    def test_disabled_mesh_collider_skips_approximation(self):
        """Preserve the authored mesh for a disabled collider."""
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdPhysics.Scene.Define(stage, "/physicsScene")
        body = UsdGeom.Xform.Define(stage, "/Body")
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
        box = newton.Mesh.create_box(
            1.0,
            1.0,
            1.0,
            duplicate_vertices=False,
            compute_normals=False,
            compute_uvs=False,
            compute_inertia=False,
        )
        mesh = UsdGeom.Mesh.Define(stage, "/Body/Mesh")
        mesh.CreatePointsAttr().Set([Gf.Vec3f(*point) for point in box.vertices.tolist()])
        mesh.CreateFaceVertexIndicesAttr().Set(box.indices.tolist())
        mesh.CreateFaceVertexCountsAttr().Set([3] * (len(box.indices) // 3))
        collision = UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
        collision.GetCollisionEnabledAttr().Set(False)
        UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).GetApproximationAttr().Set(
            UsdPhysics.Tokens.convexDecomposition
        )

        builder = newton.ModelBuilder()
        with mock.patch.object(builder, "approximate_meshes") as approximate_meshes:
            shape = builder.add_usd(stage, load_visual_shapes=False)["path_shape_map"]["/Body/Mesh"]

        approximate_meshes.assert_not_called()
        self.assertEqual(builder.shape_count, 1)
        self.assertEqual(builder.shape_type[shape], newton.GeoType.MESH)
        assert_np_equal(builder.shape_source[shape].vertices, box.vertices)
        assert_np_equal(builder.shape_source[shape].indices, box.indices)
        self.assertFalse(builder.shape_flags[shape] & ShapeFlags.COLLIDE_SHAPES)
        self.assertFalse(builder.shape_flags[shape] & ShapeFlags.COLLIDE_PARTICLES)

    @requires("pxr.Usd")
    def test_visual_match_collision_shapes(self):
        builder = newton.ModelBuilder()
        builder.add_usd(newton.examples.get_asset("humanoid.usda"))
        self.assertEqual(builder.shape_count, 38)
        self.assertEqual(builder.body_count, 16)
        visual_shape_keys = [k for k in builder.shape_label if "visuals" in k]
        collision_shape_keys = [k for k in builder.shape_label if "collisions" in k]
        self.assertEqual(len(visual_shape_keys), 19)
        self.assertEqual(len(collision_shape_keys), 19)
        visual_shapes = [i for i, k in enumerate(builder.shape_label) if "visuals" in k]
        # corresponding collision shapes
        collision_shapes = [builder.shape_label.index(k.replace("visuals", "collisions")) for k in visual_shape_keys]
        # ensure that the visual and collision shapes match
        for i in range(len(visual_shapes)):
            vi = visual_shapes[i]
            ci = collision_shapes[i]
            self.assertEqual(builder.shape_type[vi], builder.shape_type[ci])
            self.assertEqual(builder.shape_source[vi], builder.shape_source[ci])
            assert_np_equal(np.array(builder.shape_transform[vi]), np.array(builder.shape_transform[ci]), tol=1e-5)
            assert_np_equal(np.array(builder.shape_scale[vi]), np.array(builder.shape_scale[ci]), tol=1e-5)
            self.assertFalse(builder.shape_flags[vi] & newton.ShapeFlags.COLLIDE_SHAPES)
            self.assertTrue(builder.shape_flags[ci] & newton.ShapeFlags.COLLIDE_SHAPES)

    @requires("pxr.Usd")
    def test_axial_visual_scale_matches_collision(self):
        from pxr import Usd

        for shape in ("Capsule", "Cylinder", "Cone"):
            for axis in ("X", "Y", "Z"):
                with self.subTest(shape=shape, axis=axis):
                    stage = Usd.Stage.CreateInMemory()
                    stage.GetRootLayer().ImportFromString(
                        f"""#usda 1.0
def Xform "World" {{
    def Xform "link" (prepend apiSchemas = ["PhysicsRigidBodyAPI"]) {{
        def {shape} "visual" {{
            uniform token axis = "{axis}"
            double radius = 0.1
            double height = 0.5
            float3 xformOp:scale = (2, 3, 4)
            uniform token[] xformOpOrder = ["xformOp:scale"]
        }}
        def {shape} "collision" (prepend apiSchemas = ["PhysicsCollisionAPI"]) {{
            uniform token axis = "{axis}"
            double radius = 0.1
            double height = 0.5
            float3 xformOp:scale = (2, 3, 4)
            uniform token[] xformOpOrder = ["xformOp:scale"]
        }}
    }}
}}
"""
                    )

                    builder = newton.ModelBuilder()
                    builder.add_usd(stage)

                    visual = builder.shape_label.index("/World/link/visual")
                    collision = builder.shape_label.index("/World/link/collision")
                    np.testing.assert_allclose(builder.shape_scale[visual], builder.shape_scale[collision])

    @requires("pxr.Usd")
    def test_axial_visual_default_dims_match_collision(self):
        from pxr import Usd

        # (radius, half_height) from the UsdGeom schema fallbacks resolved by UsdPhysics.
        expected = {
            "Capsule": (0.5, 0.5),
            "Cylinder": (1.0, 1.0),
            "Cone": (1.0, 1.0),
        }
        for shape, dims in expected.items():
            with self.subTest(shape=shape):
                stage = Usd.Stage.CreateInMemory()
                stage.GetRootLayer().ImportFromString(
                    f"""#usda 1.0
def Xform "World" {{
    def Xform "link" (prepend apiSchemas = ["PhysicsRigidBodyAPI"]) {{
        def {shape} "visual" {{
        }}
        def {shape} "collision" (prepend apiSchemas = ["PhysicsCollisionAPI"]) {{
        }}
    }}
}}
"""
                )

                builder = newton.ModelBuilder()
                builder.add_usd(stage)

                visual = builder.shape_label.index("/World/link/visual")
                collision = builder.shape_label.index("/World/link/collision")
                np.testing.assert_allclose(builder.shape_scale[visual], builder.shape_scale[collision])
                np.testing.assert_allclose(builder.shape_scale[collision][:2], dims)

    @requires("pxr.Usd")
    def test_planar_visual_scale_follows_axis(self):
        from pxr import Usd

        # UsdGeomPlane aligns width to Z for X-axis planes and length to Z for Y-axis planes.
        cases = {
            "X": (2.0 * 4.0, 3.0 * 3.0),
            "Y": (2.0 * 2.0, 3.0 * 4.0),
            "Z": (2.0 * 2.0, 3.0 * 3.0),
        }
        for axis, dims in cases.items():
            with self.subTest(axis=axis):
                stage = Usd.Stage.CreateInMemory()
                stage.GetRootLayer().ImportFromString(
                    f"""#usda 1.0
def Xform "World" {{
    def Xform "link" (prepend apiSchemas = ["PhysicsRigidBodyAPI"]) {{
        def Plane "visual" {{
            uniform token axis = "{axis}"
            double width = 2.0
            double length = 3.0
            float3 xformOp:scale = (2, 3, 4)
            uniform token[] xformOpOrder = ["xformOp:scale"]
        }}
    }}
}}
"""
                )

                builder = newton.ModelBuilder()
                builder.add_usd(stage)

                plane = builder.shape_label.index("/World/link/visual")
                np.testing.assert_allclose(builder.shape_scale[plane][:2], dims)
                normal = wp.quat_rotate(builder.shape_transform[plane].q, wp.vec3(0.0, 0.0, 1.0))
                np.testing.assert_allclose(normal, newton.Axis.from_string(axis).to_vec3(), atol=1e-7)

    @requires("pxr.Usd")
    def test_non_symmetric_inertia(self):
        """Test importing USD with inertia specified in principal axes that don't align with body frame."""
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        # Create USD stage
        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)

        # Create box and apply physics APIs
        box = UsdGeom.Cube.Define(stage, "/World/Box")
        UsdPhysics.CollisionAPI.Apply(box.GetPrim())
        UsdPhysics.RigidBodyAPI.Apply(box.GetPrim())
        mass_api = UsdPhysics.MassAPI.Apply(box.GetPrim())

        # Set mass
        mass_api.CreateMassAttr().Set(1.0)

        # Set diagonal inertia in principal axes frame
        # Principal moments: [2, 4, 6] kg⋅m²
        mass_api.CreateDiagonalInertiaAttr().Set(Gf.Vec3f(2.0, 4.0, 6.0))

        # Set principal axes rotated from body frame
        # Rotate 45° around Z, then 30° around Y
        # Hardcoded quaternion values for this rotation
        q = wp.quat(0.1830127, 0.1830127, 0.6830127, 0.6830127)
        R = np.array(wp.quat_to_matrix(q)).reshape(3, 3)

        # Set principal axes using quaternion
        mass_api.CreatePrincipalAxesAttr().Set(Gf.Quatf(q.w, q.x, q.y, q.z))

        # Parse USD
        builder = newton.ModelBuilder()
        builder.add_usd(stage)

        # Verify parsing
        self.assertEqual(builder.body_count, 1)
        self.assertEqual(builder.shape_count, 1)
        self.assertAlmostEqual(builder.body_mass[0], 1.0, places=6)
        self.assertEqual(builder.body_label[0], "/World/Box")
        self.assertEqual(builder.shape_label[0], "/World/Box")

        # Ensure the body has a free joint assigned and is in an articulation.
        self.assertEqual(builder.joint_count, 1)
        self.assertEqual(builder.joint_type[0], newton.JointType.FREE)
        self.assertEqual(builder.joint_parent[0], -1)
        self.assertEqual(builder.joint_child[0], 0)
        self.assertEqual(builder.articulation_count, 1)
        self.assertEqual(builder.articulation_label[0], "/World/Box")
        self.assertEqual(builder.joint_articulation, [0])

        # Get parsed inertia tensor
        inertia_parsed = np.array(builder.body_inertia[0])

        # Calculate expected inertia tensor in body frame
        # I_body = R * I_principal * R^T
        I_principal = np.diag([2.0, 4.0, 6.0])
        I_body_expected = R @ I_principal @ R.T

        # Verify the parsed inertia matches our calculated body frame inertia. The expected
        # tensor uses a float32 rotation, so its off-diagonal zeros carry float32 rounding.
        np.testing.assert_allclose(inertia_parsed.reshape(3, 3), I_body_expected, rtol=1e-5, atol=1e-6)

    @requires("pxr.Usd")
    def test_force_limits(self):
        """Test importing USD with force limits specified."""
        from pxr import Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        self.assertTrue(stage)

        bodies = {}
        for name, is_root in [
            ("A", True),
            ("B", False),
            ("C", False),
            ("D", False),
            ("E", False),
            ("F", False),
            ("G", False),
            ("H", False),
        ]:
            path = f"/{name}"
            body = UsdGeom.Xform.Define(stage, path)
            UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
            if is_root:
                UsdPhysics.ArticulationRootAPI.Apply(body.GetPrim())
            mass_api = UsdPhysics.MassAPI.Apply(body.GetPrim())
            mass_api.CreateMassAttr().Set(1.0)
            mass_api.CreateDiagonalInertiaAttr().Set((1.0, 1.0, 1.0))
            bodies[name] = body

        # Common drive parameters
        default_stiffness = 100.0
        default_damping = 10.0

        joint_configs = {
            "/joint_AB": {
                "type": UsdPhysics.RevoluteJoint,
                "bodies": ["A", "B"],
                "drive_type": "angular",
                "max_force": 24.0,
            },
            "/joint_AC": {
                "type": UsdPhysics.PrismaticJoint,
                "bodies": ["A", "C"],
                "axis": "Z",
                "drive_type": "linear",
                "max_force": 15.0,
            },
            "/joint_AD": {
                "type": UsdPhysics.Joint,
                "bodies": ["A", "D"],
                "limits": {"transX": {"low": -1.0, "high": 1.0}},
                "drive_type": "transX",
                "max_force": 30.0,
            },
            # Unlimited effort: a drive without maxForce, or a D6 axis without a drive.
            "/joint_AE": {"type": UsdPhysics.RevoluteJoint, "bodies": ["A", "E"], "drive_type": "angular"},
            "/joint_AF": {
                "type": UsdPhysics.Joint,
                "bodies": ["A", "F"],
                "limits": {"transX": {"low": -1.0, "high": 1.0}},
                "drive_type": "transX",
            },
            "/joint_AG": {
                "type": UsdPhysics.Joint,
                "bodies": ["A", "G"],
                "limits": {"transX": {"low": -1.0, "high": 1.0}},
            },
            # Two joints between the same bodies merge into one D6 joint.
            "/joint_AH1": {"type": UsdPhysics.RevoluteJoint, "bodies": ["A", "H"], "axis": "X"},
            "/joint_AH2": {"type": UsdPhysics.RevoluteJoint, "bodies": ["A", "H"], "axis": "Y"},
        }

        joints = {}
        for path, config in joint_configs.items():
            joint = config["type"].Define(stage, path)

            if "axis" in config:
                joint.CreateAxisAttr().Set(config["axis"])

            if "limits" in config:
                for dof, limits in config["limits"].items():
                    limit_api = UsdPhysics.LimitAPI.Apply(joint.GetPrim(), dof)
                    limit_api.CreateLowAttr().Set(limits["low"])
                    limit_api.CreateHighAttr().Set(limits["high"])

            # Set bodies using names from config
            joint.CreateBody0Rel().SetTargets([bodies[config["bodies"][0]].GetPrim().GetPath()])
            joint.CreateBody1Rel().SetTargets([bodies[config["bodies"][1]].GetPrim().GetPath()])

            if "drive_type" in config:
                drive_api = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), config["drive_type"])
                drive_api.CreateStiffnessAttr().Set(default_stiffness)
                drive_api.CreateDampingAttr().Set(default_damping)
                if "max_force" in config:
                    drive_api.CreateMaxForceAttr().Set(config["max_force"])

            joints[path] = joint

        builder = newton.ModelBuilder()
        builder.add_usd(stage)

        model = builder.finalize()

        # Test revolute joint (A-B)
        joint_idx = model.joint_label.index("/joint_AB")
        self.assertEqual(model.joint_type.numpy()[joint_idx], newton.JointType.REVOLUTE)
        joint_dof_idx = model.joint_qd_start.numpy()[joint_idx]
        self.assertEqual(model.joint_effort_limit.numpy()[joint_dof_idx], 24.0)

        # Test prismatic joint (A-C)
        joint_idx_AC = model.joint_label.index("/joint_AC")
        self.assertEqual(model.joint_type.numpy()[joint_idx_AC], newton.JointType.PRISMATIC)
        joint_dof_idx_AC = model.joint_qd_start.numpy()[joint_idx_AC]
        self.assertEqual(model.joint_effort_limit.numpy()[joint_dof_idx_AC], 15.0)

        # Test D6 joint (A-D) - check transX DOF
        joint_idx_AD = model.joint_label.index("/joint_AD")
        self.assertEqual(model.joint_type.numpy()[joint_idx_AD], newton.JointType.D6)
        joint_dof_idx_AD = model.joint_qd_start.numpy()[joint_idx_AD]
        self.assertEqual(model.joint_effort_limit.numpy()[joint_dof_idx_AD], 30.0)

        qd_start = model.joint_qd_start.numpy()
        for path in ("/joint_AE", "/joint_AF", "/joint_AG", "/joint_AH1"):
            with self.subTest(joint=path):
                j = model.joint_label.index(path)
                np.testing.assert_array_equal(
                    model.joint_effort_limit.numpy()[qd_start[j] : qd_start[j + 1]], np.float32(newton.MAXVAL)
                )

    @requires("pxr.Usd")
    def test_solimplimit_parsing(self):
        """Test that solimplimit attribute is parsed correctly from USD."""
        from pxr import Usd

        # Create USD stage with multiple single-DOF revolute joints
        usd_content = """#usda 1.0
(
    upAxis = "Z"
)

def PhysicsScene "physicsScene"
{
}

def Xform "Articulation" (
    prepend apiSchemas = ["PhysicsArticulationRootAPI"]
)
{
    def Xform "Body1" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI"]
    )
    {
        double3 xformOp:translate = (0, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]

        def Cube "Collision1" (
            prepend apiSchemas = ["PhysicsCollisionAPI"]
        )
        {
            double size = 0.2
        }
    }

    def PhysicsRevoluteJoint "Joint1" (
        prepend apiSchemas = ["PhysicsDriveAPI:angular"]
    )
    {
        rel physics:body0 = </Articulation/Body1>
        point3f physics:localPos0 = (0, 0, 0)
        point3f physics:localPos1 = (0, 0, 0)
        quatf physics:localRot0 = (1, 0, 0, 0)
        quatf physics:localRot1 = (1, 0, 0, 0)
        token physics:axis = "X"
        float physics:lowerLimit = -90
        float physics:upperLimit = 90

        # MuJoCo solimplimit attribute (5 elements)
        uniform double[] mjc:solimplimit = [0.89, 0.9, 0.01, 2.1, 1.8]
    }

    def Xform "Body2" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI"]
    )
    {
        double3 xformOp:translate = (1, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]

        def Sphere "Collision2" (
            prepend apiSchemas = ["PhysicsCollisionAPI"]
        )
        {
            double radius = 0.1
        }
    }

    def PhysicsRevoluteJoint "Joint2" (
        prepend apiSchemas = ["PhysicsDriveAPI:angular"]
    )
    {
        rel physics:body0 = </Articulation/Body1>
        rel physics:body1 = </Articulation/Body2>
        point3f physics:localPos0 = (0, 0, 0)
        point3f physics:localPos1 = (0, 0, 0)
        quatf physics:localRot0 = (1, 0, 0, 0)
        quatf physics:localRot1 = (1, 0, 0, 0)
        token physics:axis = "Z"
        float physics:lowerLimit = -180
        float physics:upperLimit = 180

        # No solimplimit - should use defaults
    }
}
"""
        stage = Usd.Stage.CreateInMemory()
        stage.GetRootLayer().ImportFromString(usd_content)

        builder = newton.ModelBuilder()
        SolverMuJoCo.register_custom_attributes(builder)
        builder.add_usd(stage)
        model = builder.finalize()

        # Check if solimplimit custom attribute exists
        self.assertTrue(hasattr(model, "mujoco"), "Model should have mujoco namespace for custom attributes")
        self.assertTrue(hasattr(model.mujoco, "solimplimit"), "Model should have solimplimit attribute")

        solimplimit = model.mujoco.solimplimit.numpy()

        # Should have 2 joints: Joint1 (world to Body1) and Joint2 (Body1 to Body2)
        self.assertEqual(model.joint_count, 2, "Should have 2 single-DOF joints")

        # Helper to check if two arrays match within tolerance
        def arrays_match(arr, expected, tol=1e-4):
            return all(abs(arr[i] - expected[i]) < tol for i in range(len(expected)))

        # Expected values
        expected_joint1 = [0.89, 0.9, 0.01, 2.1, 1.8]  # from Joint1
        expected_joint2 = [0.9, 0.95, 0.001, 0.5, 2.0]  # from Joint2 (default values)

        # Check that both expected solimplimit values are present in the model
        num_dofs = solimplimit.shape[0]
        found_values = [solimplimit[i, :].tolist() for i in range(num_dofs)]

        found_joint1 = any(arrays_match(val, expected_joint1) for val in found_values)
        found_joint2 = any(arrays_match(val, expected_joint2) for val in found_values)

        self.assertTrue(found_joint1, f"Expected solimplimit {expected_joint1} not found in model")
        self.assertTrue(found_joint2, f"Expected default solimplimit {expected_joint2} not found in model")

    @requires("pxr.Usd")
    def test_solreflimit_parsing(self):
        """Verify that native MuJoCo limit response does not replace generic Newton gains."""
        from pxr import Usd

        from newton._src.usd.schemas import SchemaResolverMjc  # noqa: PLC0415

        # Joint1 authors mjc:solreflimit = [0.08, 1]. Joint2 applies MjcJointAPI but omits
        # solreflimit. Joint3 has no MjcJointAPI. Joint4 authors the raw [0, 0] sentinel.
        usd_content = """#usda 1.0
(
    upAxis = "Z"
)

def PhysicsScene "physicsScene"
{
}

def Xform "Articulation" (
    prepend apiSchemas = ["PhysicsArticulationRootAPI"]
)
{
    def Xform "Body1" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI"]
    )
    {
        def Cube "Collision1" (
            prepend apiSchemas = ["PhysicsCollisionAPI"]
        )
        {
            double size = 0.2
        }
    }

    def PhysicsPrismaticJoint "Joint1" (
        prepend apiSchemas = ["MjcJointAPI"]
    )
    {
        rel physics:body0 = </Articulation/Body1>
        token physics:axis = "X"
        float physics:lowerLimit = -1
        float physics:upperLimit = 1

        uniform double[] mjc:solreflimit = [0.08, 1]
    }

    def Xform "Body2" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI"]
    )
    {
        double3 xformOp:translate = (1, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]

        def Sphere "Collision2" (
            prepend apiSchemas = ["PhysicsCollisionAPI"]
        )
        {
            double radius = 0.1
        }
    }

    def PhysicsPrismaticJoint "Joint2" (
        prepend apiSchemas = ["MjcJointAPI"]
    )
    {
        rel physics:body0 = </Articulation/Body1>
        rel physics:body1 = </Articulation/Body2>
        token physics:axis = "Z"
        float physics:lowerLimit = -1
        float physics:upperLimit = 1
    }

    def Xform "Body3" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI"]
    )
    {
        double3 xformOp:translate = (2, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]

        def Sphere "Collision3" (
            prepend apiSchemas = ["PhysicsCollisionAPI"]
        )
        {
            double radius = 0.1
        }
    }

    def PhysicsPrismaticJoint "Joint3"
    {
        rel physics:body0 = </Articulation/Body2>
        rel physics:body1 = </Articulation/Body3>
        token physics:axis = "Y"
        float physics:lowerLimit = -1
        float physics:upperLimit = 1
    }

    def Xform "Body4" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI"]
    )
    {
        double3 xformOp:translate = (3, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]

        def Sphere "Collision4" (
            prepend apiSchemas = ["PhysicsCollisionAPI"]
        )
        {
            double radius = 0.1
        }
    }

    def PhysicsPrismaticJoint "Joint4" (
        prepend apiSchemas = ["MjcJointAPI"]
    )
    {
        rel physics:body0 = </Articulation/Body3>
        rel physics:body1 = </Articulation/Body4>
        token physics:axis = "X"
        float physics:lowerLimit = -1
        float physics:upperLimit = 1

        uniform double[] mjc:solreflimit = [0, 0]
    }
}
"""
        stage = Usd.Stage.CreateInMemory()
        stage.GetRootLayer().ImportFromString(usd_content)

        builder = newton.ModelBuilder()
        builder.default_joint_cfg.limit_ke = 4321.0
        builder.default_joint_cfg.limit_kd = 43.0
        SolverMuJoCo.register_custom_attributes(builder)
        builder.add_usd(stage, schema_resolvers=[SchemaResolverMjc()])
        model = builder.finalize()

        joint1_idx = model.joint_label.index("/Articulation/Joint1")
        joint2_idx = model.joint_label.index("/Articulation/Joint2")
        joint3_idx = model.joint_label.index("/Articulation/Joint3")
        joint4_idx = model.joint_label.index("/Articulation/Joint4")
        joint_qd_start = model.joint_qd_start.numpy()
        limit_ke = model.joint_limit_ke.numpy()
        limit_kd = model.joint_limit_kd.numpy()
        raw_solreflimit = model.mujoco.solreflimit.numpy()
        solreflimit_mode = model.mujoco.solreflimit_mode.numpy()

        # Native MuJoCo values stay separate from the configured generic gains.
        dof1 = joint_qd_start[joint1_idx]
        self.assertAlmostEqual(float(limit_ke[dof1]), builder.default_joint_cfg.limit_ke, places=4)
        self.assertAlmostEqual(float(limit_kd[dof1]), builder.default_joint_cfg.limit_kd, places=4)
        self.assertEqual(int(solreflimit_mode[dof1]), SOLREF_MODE_RAW)

        # Configured builder gains override the implicit MuJoCo default.
        dof2 = joint_qd_start[joint2_idx]
        self.assertAlmostEqual(float(limit_ke[dof2]), builder.default_joint_cfg.limit_ke, places=4)
        self.assertAlmostEqual(float(limit_kd[dof2]), builder.default_joint_cfg.limit_kd, places=4)
        self.assertEqual(int(solreflimit_mode[dof2]), SOLREF_MODE_FORCE_SPACE)

        # Joint3: no MjcJointAPI -> customized ModelBuilder defaults
        dof3 = joint_qd_start[joint3_idx]
        self.assertAlmostEqual(float(limit_ke[dof3]), builder.default_joint_cfg.limit_ke, places=4)
        self.assertAlmostEqual(float(limit_kd[dof3]), builder.default_joint_cfg.limit_kd, places=4)
        self.assertEqual(int(solreflimit_mode[dof3]), SOLREF_MODE_FORCE_SPACE)

        # Joint4: authored raw [0, 0] remains raw even though it cannot be converted to gains.
        dof4 = joint_qd_start[joint4_idx]
        self.assertAlmostEqual(float(limit_ke[dof4]), builder.default_joint_cfg.limit_ke, places=4)
        self.assertAlmostEqual(float(limit_kd[dof4]), builder.default_joint_cfg.limit_kd, places=4)
        np.testing.assert_array_equal(raw_solreflimit[dof4], [0.0, 0.0])
        self.assertEqual(int(solreflimit_mode[dof4]), SOLREF_MODE_RAW)

    @requires("pxr.Usd")
    def test_solreflimit_keeps_generic_authored_gains(self):
        """Keep native MuJoCo solref and generic Newton gains independently."""
        from pxr import Sdf, Usd

        from newton._src.usd.schemas import SchemaResolverMjc, SchemaResolverNewton  # noqa: PLC0415

        usd_content = """#usda 1.0
(
    upAxis = "Z"
)

def Xform "Articulation" (
    prepend apiSchemas = ["PhysicsArticulationRootAPI"]
)
{
    def Xform "Body1" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI"]
    )
    {
        def Sphere "Collision1" (
            prepend apiSchemas = ["PhysicsCollisionAPI"]
        )
        {
            double radius = 0.1
        }
    }

    def Xform "Body2" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI"]
    )
    {
        double3 xformOp:translate = (1, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]

        def Sphere "Collision2" (
            prepend apiSchemas = ["PhysicsCollisionAPI"]
        )
        {
            double radius = 0.1
        }
    }

    def PhysicsPrismaticJoint "Joint" (
        prepend apiSchemas = ["MjcJointAPI"]
    )
    {
        rel physics:body0 = </Articulation/Body1>
        rel physics:body1 = </Articulation/Body2>
        token physics:axis = "X"
        float physics:lowerLimit = -1
        float physics:upperLimit = 1
        uniform double[] mjc:solreflimit = [0.08, 1]
    }
}
"""
        stage = Usd.Stage.CreateInMemory()
        stage.GetRootLayer().ImportFromString(usd_content)
        joint_prim = stage.GetPrimAtPath("/Articulation/Joint")
        joint_prim.CreateAttribute("newton:limitStiffness", Sdf.ValueTypeNames.Float, custom=True).Set(2500.0)
        joint_prim.CreateAttribute("newton:limitDamping", Sdf.ValueTypeNames.Float, custom=True).Set(100.0)

        builder = newton.ModelBuilder()
        SolverMuJoCo.register_custom_attributes(builder)
        builder.add_usd(stage, schema_resolvers=[SchemaResolverMjc(), SchemaResolverNewton()])
        model = builder.finalize()

        joint_idx = model.joint_label.index("/Articulation/Joint")
        dof = model.joint_qd_start.numpy()[joint_idx]
        self.assertAlmostEqual(float(model.joint_limit_ke.numpy()[dof]), 2500.0, places=4)
        self.assertAlmostEqual(float(model.joint_limit_kd.numpy()[dof]), 100.0, places=4)
        np.testing.assert_allclose(model.mujoco.solreflimit.numpy()[dof], [0.08, 1.0], rtol=1.0e-6, atol=0.0)
        self.assertEqual(int(model.mujoco.solreflimit_mode.numpy()[dof]), SOLREF_MODE_RAW)

    @requires("pxr.Usd")
    def test_solreflimit_mode_declared_on_physics_scene(self):
        """Verify that a PhysicsScene declaration exposes imported joint modes."""
        from pxr import Usd

        from newton._src.usd.schemas import SchemaResolverMjc  # noqa: PLC0415

        usd_content = """#usda 1.0
(
    upAxis = "Z"
)

def PhysicsScene "physicsScene"
{
    custom int newton:mujoco:solreflimit_mode = 0 (
        customData = {
            string assignment = "model"
            string frequency = "joint_dof"
        }
    )
}

def Xform "Articulation" (
    prepend apiSchemas = ["PhysicsArticulationRootAPI"]
)
{
    def Xform "Body1" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI"]
    )
    {
        def Sphere "Collision1" (
            prepend apiSchemas = ["PhysicsCollisionAPI"]
        )
        {
            double radius = 0.1
        }
    }

    def Xform "Body2" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI"]
    )
    {
        double3 xformOp:translate = (1, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]

        def Sphere "Collision2" (
            prepend apiSchemas = ["PhysicsCollisionAPI"]
        )
        {
            double radius = 0.1
        }
    }

    def PhysicsPrismaticJoint "Joint" (
        prepend apiSchemas = ["MjcJointAPI"]
    )
    {
        rel physics:body0 = </Articulation/Body1>
        rel physics:body1 = </Articulation/Body2>
        token physics:axis = "X"
        float physics:lowerLimit = -1
        float physics:upperLimit = 1
    }
}
"""
        stage = Usd.Stage.CreateInMemory()
        stage.GetRootLayer().ImportFromString(usd_content)

        builder = newton.ModelBuilder()
        builder.add_usd(stage, schema_resolvers=[SchemaResolverMjc()])
        self.assertIn("mujoco:solreflimit_mode", builder.custom_attributes)
        model = builder.finalize()

        joint_idx = model.joint_label.index("/Articulation/Joint")
        dof = model.joint_qd_start.numpy()[joint_idx]
        self.assertAlmostEqual(float(model.joint_limit_ke.numpy()[dof]), builder.default_joint_cfg.limit_ke, places=4)
        self.assertAlmostEqual(float(model.joint_limit_kd.numpy()[dof]), builder.default_joint_cfg.limit_kd, places=4)
        self.assertEqual(int(model.mujoco.solreflimit_mode.numpy()[dof]), SOLREF_MODE_MJCF_DEFAULT)

    @requires("pxr.Usd")
    def test_physics_scene_declaration_keeps_solver_notify_flags(self):
        """Merge a PhysicsScene declaration of a solver attribute with its registration, in either order."""
        from pxr import Usd

        usd_content = """#usda 1.0
(
    upAxis = "Z"
)

def PhysicsScene "physicsScene"
{
    custom float newton:mujoco:gravcomp = 0 (
        customData = {
            string assignment = "model"
            string frequency = "body"
        }
    )
}

def Xform "Body" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI"]
)
{
    def Sphere "Collision" (
        prepend apiSchemas = ["PhysicsCollisionAPI"]
    )
    {
        double radius = 0.1
    }
}
"""
        stage = Usd.Stage.CreateInMemory()
        stage.GetRootLayer().ImportFromString(usd_content)
        for register_first in (True, False):
            with self.subTest(register_first=register_first):
                builder = newton.ModelBuilder()
                if register_first:
                    SolverMuJoCo.register_custom_attributes(builder)
                builder.add_usd(stage)
                if not register_first:
                    SolverMuJoCo.register_custom_attributes(builder)
                model = builder.finalize(device="cpu")
                self.assertEqual(
                    model.get_attribute_notify_flags("mujoco:gravcomp"), newton.ModelFlags.BODY_INERTIAL_PROPERTIES
                )

    @requires("pxr.Usd", *MUJOCO_MODULES)
    def test_unauthored_usd_solreflimit_uses_mujoco_default(self):
        """Preserve MuJoCo's implicit limit response for an unauthored USD joint."""
        from pxr import Usd

        from newton._src.usd.schemas import SchemaResolverMjc  # noqa: PLC0415

        usd_content = """#usda 1.0
(
    upAxis = "Z"
)

def Xform "Articulation" (
    prepend apiSchemas = ["PhysicsArticulationRootAPI"]
)
{
    def Xform "Base" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
    )
    {
        point3f physics:centerOfMass = (0, 0, 0)
        float3 physics:diagonalInertia = (0.1, 0.1, 0.1)
        float physics:mass = 1
    }

    def Xform "Link" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
    )
    {
        point3f physics:centerOfMass = (0, 0, 0)
        float3 physics:diagonalInertia = (0.1, 0.1, 0.1)
        float physics:mass = 1
        double3 xformOp:translate = (0, 0, 1)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }

    def PhysicsRevoluteJoint "Joint" (
        prepend apiSchemas = ["MjcJointAPI"]
    )
    {
        rel physics:body0 = </Articulation/Base>
        rel physics:body1 = </Articulation/Link>
        token physics:axis = "Y"
        float physics:lowerLimit = -45
        float physics:upperLimit = 45
    }
}
"""

        for use_mujoco_cpu in (False, True):
            with self.subTest(use_mujoco_cpu=use_mujoco_cpu):
                stage = Usd.Stage.CreateInMemory()
                stage.GetRootLayer().ImportFromString(usd_content)

                builder = newton.ModelBuilder()
                SolverMuJoCo.register_custom_attributes(builder)
                builder.add_usd(stage, schema_resolvers=[SchemaResolverMjc()])
                model = builder.finalize(device="cpu")

                joint = model.joint_label.index("/Articulation/Joint")
                dof = int(model.joint_qd_start.numpy()[joint])
                self.assertEqual(int(model.mujoco.solreflimit_mode.numpy()[dof]), SOLREF_MODE_MJCF_DEFAULT)
                np.testing.assert_allclose(
                    [model.joint_limit_ke.numpy()[dof], model.joint_limit_kd.numpy()[dof]],
                    [builder.default_joint_cfg.limit_ke, builder.default_joint_cfg.limit_kd],
                    rtol=0.0,
                    atol=0.0,
                )

                solver = SolverMuJoCo(
                    model,
                    iterations=1,
                    disable_contacts=True,
                    use_mujoco_cpu=use_mujoco_cpu,
                )
                mjc_joints = np.flatnonzero(solver.mjc_jnt_to_newton_dof.numpy()[0] == dof)
                self.assertEqual(len(mjc_joints), 1)
                mjc_joint = int(mjc_joints[0])
                np.testing.assert_allclose(
                    solver.mjw_model.jnt_solref.numpy()[0, mjc_joint],
                    [0.02, 1.0],
                    rtol=1.0e-6,
                    atol=1.0e-6,
                )
                np.testing.assert_allclose(
                    solver.mj_model.jnt_solref[mjc_joint],
                    [0.02, 1.0],
                    rtol=1.0e-6,
                    atol=1.0e-6,
                )

    @requires("pxr.Usd")
    def test_solreflimit_parsing_revolute(self):
        """Verify that revolute MuJoCo solref stays separate from generic Newton gains."""
        from pxr import Usd

        from newton._src.usd.schemas import SchemaResolverMjc  # noqa: PLC0415

        usd_content = """#usda 1.0
(
    upAxis = "Z"
)

def PhysicsScene "physicsScene"
{
}

def Xform "Articulation" (
    prepend apiSchemas = ["PhysicsArticulationRootAPI"]
)
{
    def Xform "Body1" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI"]
    )
    {
        def Cube "Collision1" (
            prepend apiSchemas = ["PhysicsCollisionAPI"]
        )
        {
            double size = 0.2
        }
    }

    def Xform "Body2" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI"]
    )
    {
        double3 xformOp:translate = (1, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]

        def Sphere "Collision2" (
            prepend apiSchemas = ["PhysicsCollisionAPI"]
        )
        {
            double radius = 0.1
        }
    }

    def PhysicsRevoluteJoint "Joint1" (
        prepend apiSchemas = ["MjcJointAPI"]
    )
    {
        rel physics:body0 = </Articulation/Body1>
        rel physics:body1 = </Articulation/Body2>
        token physics:axis = "X"
        float physics:lowerLimit = -45
        float physics:upperLimit = 45

        uniform double[] mjc:solreflimit = [0.08, 1]
    }

    def Xform "Body3" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI"]
    )
    {
        double3 xformOp:translate = (2, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]

        def Sphere "Collision3" (
            prepend apiSchemas = ["PhysicsCollisionAPI"]
        )
        {
            double radius = 0.1
        }
    }

    def PhysicsRevoluteJoint "Joint2" (
        prepend apiSchemas = ["MjcJointAPI"]
    )
    {
        rel physics:body0 = </Articulation/Body2>
        rel physics:body1 = </Articulation/Body3>
        token physics:axis = "Y"
        float physics:lowerLimit = -45
        float physics:upperLimit = 45
    }
}
"""
        stage = Usd.Stage.CreateInMemory()
        stage.GetRootLayer().ImportFromString(usd_content)

        builder = newton.ModelBuilder()
        SolverMuJoCo.register_custom_attributes(builder)
        builder.add_usd(stage, schema_resolvers=[SchemaResolverMjc()])
        model = builder.finalize()

        joint1_idx = model.joint_label.index("/Articulation/Joint1")
        joint2_idx = model.joint_label.index("/Articulation/Joint2")
        joint_qd_start = model.joint_qd_start.numpy()
        dof1 = joint_qd_start[joint1_idx]
        dof2 = joint_qd_start[joint2_idx]
        solreflimit_mode = model.mujoco.solreflimit_mode.numpy()

        self.assertAlmostEqual(float(model.joint_limit_ke.numpy()[dof1]), builder.default_joint_cfg.limit_ke, places=3)
        self.assertAlmostEqual(float(model.joint_limit_kd.numpy()[dof1]), builder.default_joint_cfg.limit_kd, places=3)
        self.assertEqual(int(solreflimit_mode[dof1]), SOLREF_MODE_RAW)

        self.assertAlmostEqual(float(model.joint_limit_ke.numpy()[dof2]), builder.default_joint_cfg.limit_ke, places=3)
        self.assertAlmostEqual(float(model.joint_limit_kd.numpy()[dof2]), builder.default_joint_cfg.limit_kd, places=3)
        self.assertEqual(int(solreflimit_mode[dof2]), SOLREF_MODE_MJCF_DEFAULT)

    @requires("pxr.Usd")
    def test_limit_margin_parsing(self):
        """Test importing limit_margin from USD with mjc:margin on joint."""
        from pxr import Sdf, Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)

        # Create first body with joint
        body1_path = "/body1"
        shape1 = UsdGeom.Cube.Define(stage, body1_path)
        prim1 = shape1.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(prim1)
        UsdPhysics.ArticulationRootAPI.Apply(prim1)
        UsdPhysics.CollisionAPI.Apply(prim1)

        joint1_path = "/joint1"
        joint1 = UsdPhysics.RevoluteJoint.Define(stage, joint1_path)
        joint1.CreateAxisAttr().Set("Z")
        joint1.CreateBody0Rel().SetTargets([body1_path])
        joint1_prim = joint1.GetPrim()
        joint1_prim.CreateAttribute("mjc:margin", Sdf.ValueTypeNames.Double).Set(0.01)

        # Create second body with joint
        body2_path = "/body2"
        shape2 = UsdGeom.Cube.Define(stage, body2_path)
        prim2 = shape2.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(prim2)
        UsdPhysics.CollisionAPI.Apply(prim2)

        joint2_path = "/joint2"
        joint2 = UsdPhysics.RevoluteJoint.Define(stage, joint2_path)
        joint2.CreateAxisAttr().Set("Z")
        joint2.CreateBody0Rel().SetTargets([body1_path])
        joint2.CreateBody1Rel().SetTargets([body2_path])
        joint2_prim = joint2.GetPrim()
        joint2_prim.CreateAttribute("mjc:margin", Sdf.ValueTypeNames.Double).Set(0.02)

        # Create third body with joint (no margin, should default to 0.0)
        body3_path = "/body3"
        shape3 = UsdGeom.Cube.Define(stage, body3_path)
        prim3 = shape3.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(prim3)
        UsdPhysics.CollisionAPI.Apply(prim3)

        joint3_path = "/joint3"
        joint3 = UsdPhysics.RevoluteJoint.Define(stage, joint3_path)
        joint3.CreateAxisAttr().Set("Z")
        joint3.CreateBody0Rel().SetTargets([body2_path])
        joint3.CreateBody1Rel().SetTargets([body3_path])

        builder = newton.ModelBuilder()
        SolverMuJoCo.register_custom_attributes(builder)
        builder.add_usd(stage)
        model = builder.finalize()

        self.assertTrue(hasattr(model, "mujoco"))
        self.assertTrue(hasattr(model.mujoco, "limit_margin"))
        np.testing.assert_allclose(model.mujoco.limit_margin.numpy(), [0.01, 0.02, 0.0])

    @requires("pxr.Usd")
    def test_solreffriction_parsing(self):
        """Test that solreffriction attribute is parsed correctly from USD."""
        from pxr import Usd

        # Create USD stage with multiple single-DOF revolute joints
        usd_content = """#usda 1.0
(
    upAxis = "Z"
)

def PhysicsScene "physicsScene"
{
}

def Xform "Articulation" (
    prepend apiSchemas = ["PhysicsArticulationRootAPI"]
)
{
    def Xform "Body1" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI"]
    )
    {
        double3 xformOp:translate = (0, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]

        def Cube "Collision1" (
            prepend apiSchemas = ["PhysicsCollisionAPI"]
        )
        {
            double size = 0.2
        }
    }

    def PhysicsRevoluteJoint "Joint1" (
        prepend apiSchemas = ["PhysicsDriveAPI:angular"]
    )
    {
        rel physics:body0 = </Articulation/Body1>
        point3f physics:localPos0 = (0, 0, 0)
        point3f physics:localPos1 = (0, 0, 0)
        quatf physics:localRot0 = (1, 0, 0, 0)
        quatf physics:localRot1 = (1, 0, 0, 0)
        token physics:axis = "X"
        float physics:lowerLimit = -90
        float physics:upperLimit = 90

        # MuJoCo solreffriction attribute (2 elements)
        uniform double[] mjc:solreffriction = [0.01, 0.5]
    }

    def Xform "Body2" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI"]
    )
    {
        double3 xformOp:translate = (1, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]

        def Sphere "Collision2" (
            prepend apiSchemas = ["PhysicsCollisionAPI"]
        )
        {
            double radius = 0.1
        }
    }

    def PhysicsRevoluteJoint "Joint2" (
        prepend apiSchemas = ["PhysicsDriveAPI:angular"]
    )
    {
        rel physics:body0 = </Articulation/Body1>
        rel physics:body1 = </Articulation/Body2>
        point3f physics:localPos0 = (0, 0, 0)
        point3f physics:localPos1 = (0, 0, 0)
        quatf physics:localRot0 = (1, 0, 0, 0)
        quatf physics:localRot1 = (1, 0, 0, 0)
        token physics:axis = "Z"
        float physics:lowerLimit = -180
        float physics:upperLimit = 180

        # No solreffriction - should use defaults
    }
}
"""
        stage = Usd.Stage.CreateInMemory()
        stage.GetRootLayer().ImportFromString(usd_content)

        builder = newton.ModelBuilder()
        SolverMuJoCo.register_custom_attributes(builder)
        builder.add_usd(stage)
        model = builder.finalize()

        # Check if solreffriction custom attribute exists
        self.assertTrue(hasattr(model, "mujoco"), "Model should have mujoco namespace for custom attributes")
        self.assertTrue(hasattr(model.mujoco, "solreffriction"), "Model should have solreffriction attribute")

        solreffriction = model.mujoco.solreffriction.numpy()

        # Should have 2 joints: Joint1 (world to Body1) and Joint2 (Body1 to Body2)
        self.assertEqual(model.joint_count, 2, "Should have 2 single-DOF joints")

        # Helper to check if two arrays match within tolerance
        def arrays_match(arr, expected, tol=1e-4):
            return all(abs(arr[i] - expected[i]) < tol for i in range(len(expected)))

        # Expected values
        expected_joint1 = [0.01, 0.5]  # from Joint1
        expected_joint2 = [0.02, 1.0]  # from Joint2 (default values)

        # Check that both expected solreffriction values are present in the model
        num_dofs = solreffriction.shape[0]
        found_values = [solreffriction[i, :].tolist() for i in range(num_dofs)]

        found_joint1 = any(arrays_match(val, expected_joint1) for val in found_values)
        found_joint2 = any(arrays_match(val, expected_joint2) for val in found_values)

        self.assertTrue(found_joint1, f"Expected solreffriction {expected_joint1} not found in model")
        self.assertTrue(found_joint2, f"Expected default solreffriction {expected_joint2} not found in model")

    @requires("pxr.Usd")
    def test_geom_solimp_parsing(self):
        """Test that geom_solimp attribute is parsed correctly from USD."""
        from pxr import Usd

        usd_content = """#usda 1.0
(
    upAxis = "Z"
)

def PhysicsScene "physicsScene"
{
}

def Xform "Body1" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsArticulationRootAPI"]
)
{
    double3 xformOp:translate = (0, 0, 1)
    uniform token[] xformOpOrder = ["xformOp:translate"]

    def Cube "Collision1" (
        prepend apiSchemas = ["PhysicsCollisionAPI"]
    )
    {
        double size = 0.2
        # MuJoCo solimp attribute (5 elements)
        uniform double[] mjc:solimp = [0.8, 0.9, 0.002, 0.4, 3.0]
    }
}

def Xform "Body2" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI"]
)
{
    double3 xformOp:translate = (1, 0, 1)
    uniform token[] xformOpOrder = ["xformOp:translate"]

    def Sphere "Collision2" (
        prepend apiSchemas = ["PhysicsCollisionAPI"]
    )
    {
        double radius = 0.1
        # No solimp - should use defaults
    }
}

def PhysicsRevoluteJoint "Joint1"
{
    rel physics:body0 = </Body1>
    rel physics:body1 = </Body2>
    point3f physics:localPos0 = (0, 0, 0)
    point3f physics:localPos1 = (0, 0, 0)
    quatf physics:localRot0 = (1, 0, 0, 0)
    quatf physics:localRot1 = (1, 0, 0, 0)
    token physics:axis = "Z"
}

def Xform "Body3" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI"]
)
{
    double3 xformOp:translate = (2, 0, 1)
    uniform token[] xformOpOrder = ["xformOp:translate"]

    def Capsule "Collision3" (
        prepend apiSchemas = ["PhysicsCollisionAPI"]
    )
    {
        double radius = 0.05
        double height = 0.2
        # Different solimp values
        uniform double[] mjc:solimp = [0.7, 0.85, 0.003, 0.6, 2.5]
    }
}

def PhysicsRevoluteJoint "Joint2"
{
    rel physics:body0 = </Body2>
    rel physics:body1 = </Body3>
    point3f physics:localPos0 = (0, 0, 0)
    point3f physics:localPos1 = (0, 0, 0)
    quatf physics:localRot0 = (1, 0, 0, 0)
    quatf physics:localRot1 = (1, 0, 0, 0)
    token physics:axis = "Y"
}
"""
        stage = Usd.Stage.CreateInMemory()
        stage.GetRootLayer().ImportFromString(usd_content)

        builder = newton.ModelBuilder()
        SolverMuJoCo.register_custom_attributes(builder)
        builder.add_usd(stage)
        model = builder.finalize()

        self.assertTrue(hasattr(model, "mujoco"), "Model should have mujoco namespace for custom attributes")
        self.assertTrue(hasattr(model.mujoco, "geom_solimp"), "Model should have geom_solimp attribute")

        geom_solimp = model.mujoco.geom_solimp.numpy()

        def arrays_match(arr, expected, tol=1e-4):
            return all(abs(arr[i] - expected[i]) < tol for i in range(len(expected)))

        # Check that we have shapes with expected values
        expected_explicit_1 = [0.8, 0.9, 0.002, 0.4, 3.0]
        expected_default = [0.9, 0.95, 0.001, 0.5, 2.0]  # default
        expected_explicit_2 = [0.7, 0.85, 0.003, 0.6, 2.5]

        # Find shapes matching each expected value
        found_explicit_1 = any(arrays_match(geom_solimp[i], expected_explicit_1) for i in range(model.shape_count))
        found_default = any(arrays_match(geom_solimp[i], expected_default) for i in range(model.shape_count))
        found_explicit_2 = any(arrays_match(geom_solimp[i], expected_explicit_2) for i in range(model.shape_count))

        self.assertTrue(found_explicit_1, f"Expected solimp {expected_explicit_1} not found in model")
        self.assertTrue(found_default, f"Expected default solimp {expected_default} not found in model")
        self.assertTrue(found_explicit_2, f"Expected solimp {expected_explicit_2} not found in model")

    @requires("pxr.Usd")
    def test_geom_solmix_parsing(self):
        """Test that geom_solmix attribute is parsed correctly from USD."""
        from pxr import Usd

        usd_content = """#usda 1.0
(
    upAxis = "Z"
)

def PhysicsScene "physicsScene"
{
}

def Xform "Body1" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsArticulationRootAPI"]
)
{
    double3 xformOp:translate = (0, 0, 1)
    uniform token[] xformOpOrder = ["xformOp:translate"]

    def Cube "Collision1" (
        prepend apiSchemas = ["PhysicsCollisionAPI"]
    )
    {
        double size = 0.2
        # MuJoCo solmix attribute (1 float)
        double mjc:solmix = 0.8
    }
}

def Xform "Body2" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI"]
)
{
    double3 xformOp:translate = (1, 0, 1)
    uniform token[] xformOpOrder = ["xformOp:translate"]

    def Sphere "Collision2" (
        prepend apiSchemas = ["PhysicsCollisionAPI"]
    )
    {
        double radius = 0.1
        # No solmix - should use defaults
    }
}

def PhysicsRevoluteJoint "Joint1"
{
    rel physics:body0 = </Body1>
    rel physics:body1 = </Body2>
    point3f physics:localPos0 = (0, 0, 0)
    point3f physics:localPos1 = (0, 0, 0)
    quatf physics:localRot0 = (1, 0, 0, 0)
    quatf physics:localRot1 = (1, 0, 0, 0)
    token physics:axis = "Z"
}

def Xform "Body3" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI"]
)
{
    double3 xformOp:translate = (2, 0, 1)
    uniform token[] xformOpOrder = ["xformOp:translate"]

    def Capsule "Collision3" (
        prepend apiSchemas = ["PhysicsCollisionAPI"]
    )
    {
        double radius = 0.05
        double height = 0.2
        # Different solmix values
        double mjc:solmix = 0.7
    }
}

def PhysicsRevoluteJoint "Joint2"
{
    rel physics:body0 = </Body2>
    rel physics:body1 = </Body3>
    point3f physics:localPos0 = (0, 0, 0)
    point3f physics:localPos1 = (0, 0, 0)
    quatf physics:localRot0 = (1, 0, 0, 0)
    quatf physics:localRot1 = (1, 0, 0, 0)
    token physics:axis = "Y"
}
"""
        stage = Usd.Stage.CreateInMemory()
        stage.GetRootLayer().ImportFromString(usd_content)

        builder = newton.ModelBuilder()
        SolverMuJoCo.register_custom_attributes(builder)
        builder.add_usd(stage)
        model = builder.finalize()

        self.assertTrue(hasattr(model, "mujoco"), "Model should have mujoco namespace for custom attributes")
        self.assertTrue(hasattr(model.mujoco, "geom_solmix"), "Model should have geom_solmix attribute")

        geom_solmix = model.mujoco.geom_solmix.numpy()

        def floats_match(arr, expected, tol=1e-4):
            return abs(arr - expected) < tol

        # Check that we have shapes with expected values
        expected_explicit_1 = 0.8
        expected_default = 1.0  # default
        expected_explicit_2 = 0.7

        # Find shapes matching each expected value
        found_explicit_1 = any(floats_match(geom_solmix[i], expected_explicit_1) for i in range(model.shape_count))
        found_default = any(floats_match(geom_solmix[i], expected_default) for i in range(model.shape_count))
        found_explicit_2 = any(floats_match(geom_solmix[i], expected_explicit_2) for i in range(model.shape_count))

        self.assertTrue(found_explicit_1, f"Expected solmix {expected_explicit_1} not found in model")
        self.assertTrue(found_default, f"Expected default solmix {expected_default} not found in model")
        self.assertTrue(found_explicit_2, f"Expected solmix {expected_explicit_2} not found in model")

    @requires("pxr.Usd")
    def test_shape_gap_from_usd(self):
        """Test that mjc:gap attribute is parsed into shape_gap from USD."""
        from pxr import Usd

        usd_content = """#usda 1.0
(
    upAxis = "Z"
)

def PhysicsScene "physicsScene"
{
}

def Xform "Body1" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsArticulationRootAPI"]
)
{
    double3 xformOp:translate = (0, 0, 1)
    uniform token[] xformOpOrder = ["xformOp:translate"]

    def Cube "Collision1" (
        prepend apiSchemas = ["PhysicsCollisionAPI"]
    )
    {
        double size = 0.2
        # MuJoCo gap attribute (1 float)
        double mjc:gap = 0.8
    }
}

def Xform "Body2" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI"]
)
{
    double3 xformOp:translate = (1, 0, 1)
    uniform token[] xformOpOrder = ["xformOp:translate"]

    def Sphere "Collision2" (
        prepend apiSchemas = ["PhysicsCollisionAPI"]
    )
    {
        double radius = 0.1
        # No gap - should use defaults
    }
}

def PhysicsRevoluteJoint "Joint1"
{
    rel physics:body0 = </Body1>
    rel physics:body1 = </Body2>
    point3f physics:localPos0 = (0, 0, 0)
    point3f physics:localPos1 = (0, 0, 0)
    quatf physics:localRot0 = (1, 0, 0, 0)
    quatf physics:localRot1 = (1, 0, 0, 0)
    token physics:axis = "Z"
}

def Xform "Body3" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI"]
)
{
    double3 xformOp:translate = (2, 0, 1)
    uniform token[] xformOpOrder = ["xformOp:translate"]

    def Capsule "Collision3" (
        prepend apiSchemas = ["PhysicsCollisionAPI"]
    )
    {
        double radius = 0.05
        double height = 0.2
        # Different gap values
        double mjc:gap = 0.7
    }
}

def PhysicsRevoluteJoint "Joint2"
{
    rel physics:body0 = </Body2>
    rel physics:body1 = </Body3>
    point3f physics:localPos0 = (0, 0, 0)
    point3f physics:localPos1 = (0, 0, 0)
    quatf physics:localRot0 = (1, 0, 0, 0)
    quatf physics:localRot1 = (1, 0, 0, 0)
    token physics:axis = "Y"
}
"""
        stage = Usd.Stage.CreateInMemory()
        stage.GetRootLayer().ImportFromString(usd_content)

        from newton._src.usd.schemas import SchemaResolverMjc  # noqa: PLC0415

        builder = newton.ModelBuilder()
        SolverMuJoCo.register_custom_attributes(builder)
        builder.add_usd(stage, schema_resolvers=[SchemaResolverMjc()])
        model = builder.finalize()

        shape_gap = model.shape_gap.numpy()

        def floats_match(arr, expected, tol=1e-4):
            return abs(arr - expected) < tol

        # Check that we have shapes with expected values
        expected_explicit_1 = 0.8
        expected_explicit_2 = 0.7

        # Find shapes matching each expected value
        found_explicit_1 = any(floats_match(shape_gap[i], expected_explicit_1) for i in range(model.shape_count))
        found_explicit_2 = any(floats_match(shape_gap[i], expected_explicit_2) for i in range(model.shape_count))

        self.assertTrue(found_explicit_1, f"Expected gap {expected_explicit_1} not found in model")
        self.assertTrue(found_explicit_2, f"Expected gap {expected_explicit_2} not found in model")

    @requires("pxr.Usd")
    def test_margin_gap_combined_conversion(self):
        """Test legacy MuJoCo->Newton conversion via legacy_margin_gap=True.

        Verifies that newton_margin = mjc_margin - mjc_gap when legacy_margin_gap
        is enabled.  Also tests the case where only mjc:margin is authored
        (gap defaults to 0, so no subtraction effect).
        """
        from pxr import Sdf, Usd, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        # Body 1: both mjc:margin and mjc:gap authored
        prim1 = stage.DefinePrim("/Body1", "Xform")
        UsdPhysics.RigidBodyAPI.Apply(prim1)
        UsdPhysics.ArticulationRootAPI.Apply(prim1)
        col1 = stage.DefinePrim("/Body1/Collision1", "Cube")
        UsdPhysics.CollisionAPI.Apply(col1)
        col1.GetAttribute("size").Set(0.2)
        col1.CreateAttribute("mjc:margin", Sdf.ValueTypeNames.Double).Set(0.5)
        col1.CreateAttribute("mjc:gap", Sdf.ValueTypeNames.Double).Set(0.2)
        col1.CreateAttribute("newton:contactMargin", Sdf.ValueTypeNames.Double).Set(0.7)

        # Body 2: only mjc:margin authored (gap defaults to 0)
        prim2 = stage.DefinePrim("/Body2", "Xform")
        UsdPhysics.RigidBodyAPI.Apply(prim2)
        col2 = stage.DefinePrim("/Body2/Collision2", "Sphere")
        UsdPhysics.CollisionAPI.Apply(col2)
        col2.GetAttribute("radius").Set(0.1)
        col2.CreateAttribute("mjc:margin", Sdf.ValueTypeNames.Double).Set(0.4)

        # Joint connecting them
        joint = UsdPhysics.RevoluteJoint.Define(stage, "/Joint1")
        joint.GetBody0Rel().SetTargets(["/Body1"])
        joint.GetBody1Rel().SetTargets(["/Body2"])
        joint.GetAxisAttr().Set("Z")

        from newton._src.usd.schemas import SchemaResolverMjc, SchemaResolverNewton  # noqa: PLC0415

        builder = newton.ModelBuilder()
        SolverMuJoCo.register_custom_attributes(builder)
        with self.assertWarnsRegex(newton.NewtonDeprecationWarning, "legacy_margin_gap=True is deprecated"):
            builder.add_usd(
                stage,
                schema_resolvers=[SchemaResolverMjc(), SchemaResolverNewton()],
                legacy_margin_gap=True,
            )
        model = builder.finalize()

        shape_margin = model.shape_margin.numpy()
        shape_gap = model.shape_gap.numpy()

        # Body 1: mjc_margin=0.5, mjc_gap=0.2 -> newton_margin = 0.5 - 0.2 = 0.3
        found_combined = any(
            abs(float(shape_margin[i]) - 0.3) < 1e-4 and abs(float(shape_gap[i]) - 0.2) < 1e-4
            for i in range(model.shape_count)
        )
        self.assertTrue(found_combined, "Expected margin=0.3, gap=0.2 from combined legacy conversion")

        # Body 2: mjc_margin=0.4, mjc_gap not authored -> gap defaults to 0.0
        # from SchemaResolverMjc, so newton_margin = 0.4 - 0 = 0.4, gap = 0.0
        found_margin_only = any(
            abs(float(shape_margin[i]) - 0.4) < 1e-4 and abs(float(shape_gap[i])) < 1e-4
            for i in range(model.shape_count)
        )
        self.assertTrue(found_margin_only, "Expected margin=0.4 with gap=0.0 when only margin authored")

        builder = newton.ModelBuilder()
        SolverMuJoCo.register_custom_attributes(builder)
        with self.assertWarnsRegex(newton.NewtonDeprecationWarning, "legacy_margin_gap=True is deprecated"):
            builder.add_usd(
                stage,
                schema_resolvers=[SchemaResolverNewton(), SchemaResolverMjc()],
                legacy_margin_gap=True,
            )
        shape_idx = builder.shape_label.index("/Body1/Collision1")
        self.assertAlmostEqual(builder.shape_margin[shape_idx], 0.7)

    @requires("pxr.Usd")
    def test_usd_margin_gap_identity_import(self):
        """USD import of mjc:margin and mjc:gap is identity under MuJoCo 3.9
        semantics (margin/gap mean the same as Newton's shape_margin/shape_gap)."""
        from pxr import Sdf, Usd, UsdGeom, UsdPhysics

        from newton._src.usd.schemas import SchemaResolverMjc  # noqa: PLC0415

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        body = stage.DefinePrim("/Body", "Xform")
        UsdPhysics.RigidBodyAPI.Apply(body)
        UsdPhysics.ArticulationRootAPI.Apply(body)
        col = stage.DefinePrim("/Body/Collision", "Cube")
        UsdPhysics.CollisionAPI.Apply(col)
        col.GetAttribute("size").Set(0.2)
        col.CreateAttribute("mjc:margin", Sdf.ValueTypeNames.Float).Set(0.5)
        col.CreateAttribute("mjc:gap", Sdf.ValueTypeNames.Float).Set(0.2)

        builder = newton.ModelBuilder()
        SolverMuJoCo.register_custom_attributes(builder)
        builder.add_usd(stage, schema_resolvers=[SchemaResolverMjc()])
        model = builder.finalize()

        shape_margin = model.shape_margin.numpy()
        shape_gap = model.shape_gap.numpy()
        found = any(
            abs(float(shape_margin[i]) - 0.5) < 1e-5 and abs(float(shape_gap[i]) - 0.2) < 1e-5
            for i in range(model.shape_count)
        )
        self.assertTrue(found, "Expected identity: margin=0.5, gap=0.2 (MuJoCo 3.9 default semantics)")

    @requires("pxr.Usd")
    def test_actuator_mode_inference_from_drive(self):
        """Test that JointTargetMode is correctly inferred from USD joint drives."""
        from pxr import Usd

        from newton._src.sim.enums import JointTargetMode  # noqa: PLC0415

        usd_content = """#usda 1.0
(
    upAxis = "Z"
)

def PhysicsScene "PhysicsScene"
{
}

def Xform "Root" (
    prepend apiSchemas = ["PhysicsArticulationRootAPI"]
)
{
    def Xform "Body0" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI"]
    )
    {
        double3 xformOp:translate = (0, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
        def Cube "Collision0" (
            prepend apiSchemas = ["PhysicsCollisionAPI"]
        )
        {
            double size = 0.2
        }
    }

    def Xform "Body1" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI"]
    )
    {
        double3 xformOp:translate = (1, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
        def Cube "Collision1" (
            prepend apiSchemas = ["PhysicsCollisionAPI"]
        )
        {
            double size = 0.2
        }
    }

    def Xform "Body2" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI"]
    )
    {
        double3 xformOp:translate = (2, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
        def Cube "Collision2" (
            prepend apiSchemas = ["PhysicsCollisionAPI"]
        )
        {
            double size = 0.2
        }
    }

    def Xform "Body3" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI"]
    )
    {
        double3 xformOp:translate = (3, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
        def Cube "Collision3" (
            prepend apiSchemas = ["PhysicsCollisionAPI"]
        )
        {
            double size = 0.2
        }
    }

    def Xform "Body4" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI"]
    )
    {
        double3 xformOp:translate = (4, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
        def Cube "Collision4" (
            prepend apiSchemas = ["PhysicsCollisionAPI"]
        )
        {
            double size = 0.2
        }
    }

    def Xform "Body5" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI"]
    )
    {
        double3 xformOp:translate = (5, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
        def Cube "Collision5" (
            prepend apiSchemas = ["PhysicsCollisionAPI"]
        )
        {
            double size = 0.2
        }
    }

    def PhysicsRevoluteJoint "joint_effort" (
        prepend apiSchemas = ["PhysicsDriveAPI:angular"]
    )
    {
        rel physics:body0 = </Root/Body0>
        rel physics:body1 = </Root/Body1>
        float drive:angular:physics:stiffness = 0.0
        float drive:angular:physics:damping = 0.0
    }

    def PhysicsRevoluteJoint "joint_passive"
    {
        rel physics:body0 = </Root/Body1>
        rel physics:body1 = </Root/Body2>
    }

    def PhysicsRevoluteJoint "joint_position" (
        prepend apiSchemas = ["PhysicsDriveAPI:angular"]
    )
    {
        rel physics:body0 = </Root/Body2>
        rel physics:body1 = </Root/Body3>
        float drive:angular:physics:stiffness = 100.0
        float drive:angular:physics:damping = 0.0
    }

    def PhysicsRevoluteJoint "joint_velocity" (
        prepend apiSchemas = ["PhysicsDriveAPI:angular"]
    )
    {
        rel physics:body0 = </Root/Body3>
        rel physics:body1 = </Root/Body4>
        float drive:angular:physics:stiffness = 0.0
        float drive:angular:physics:damping = 10.0
    }

    def PhysicsRevoluteJoint "joint_both_gains" (
        prepend apiSchemas = ["PhysicsDriveAPI:angular"]
    )
    {
        rel physics:body0 = </Root/Body4>
        rel physics:body1 = </Root/Body5>
        float drive:angular:physics:stiffness = 100.0
        float drive:angular:physics:damping = 10.0
    }
}
"""
        stage = Usd.Stage.CreateInMemory()
        stage.GetRootLayer().ImportFromString(usd_content)

        builder = newton.ModelBuilder()
        builder.add_usd(stage)

        def get_qd_start(b, joint_name):
            joint_idx = b.joint_label.index(joint_name)
            return sum(b.joint_dof_dim[i][0] + b.joint_dof_dim[i][1] for i in range(joint_idx))

        self.assertEqual(
            builder.joint_target_mode[get_qd_start(builder, "/Root/joint_effort")],
            int(JointTargetMode.EFFORT),
        )
        self.assertEqual(
            builder.joint_target_mode[get_qd_start(builder, "/Root/joint_passive")],
            int(JointTargetMode.NONE),
        )
        self.assertEqual(
            builder.joint_target_mode[get_qd_start(builder, "/Root/joint_position")],
            int(JointTargetMode.POSITION),
        )
        self.assertEqual(
            builder.joint_target_mode[get_qd_start(builder, "/Root/joint_velocity")],
            int(JointTargetMode.VELOCITY),
        )
        self.assertEqual(
            builder.joint_target_mode[get_qd_start(builder, "/Root/joint_both_gains")],
            int(JointTargetMode.POSITION),
        )

        stage2 = Usd.Stage.CreateInMemory()
        stage2.GetRootLayer().ImportFromString(usd_content)

        builder2 = newton.ModelBuilder()
        builder2.add_usd(stage2, force_position_velocity_actuation=True)

        self.assertEqual(
            builder2.joint_target_mode[get_qd_start(builder2, "/Root/joint_both_gains")],
            int(JointTargetMode.POSITION_VELOCITY),
        )
        self.assertEqual(
            builder2.joint_target_mode[get_qd_start(builder2, "/Root/joint_position")],
            int(JointTargetMode.POSITION),
        )
        self.assertEqual(
            builder2.joint_target_mode[get_qd_start(builder2, "/Root/joint_velocity")],
            int(JointTargetMode.VELOCITY),
        )

    def test_add_base_joint_default(self):
        """Test add_base_joint with default parameters creates a free joint."""
        builder = newton.ModelBuilder()
        body0 = builder.add_link(xform=wp.transform((1.0, 2.0, 3.0), wp.quat_identity()))
        builder.body_mass[body0] = 1.0  # Set mass

        joint_id = builder._add_base_joint(body0)

        self.assertEqual(builder.joint_count, 1)
        self.assertEqual(builder.joint_type[joint_id], newton.JointType.FREE)
        self.assertEqual(builder.joint_child[joint_id], body0)
        self.assertEqual(builder.joint_parent[joint_id], -1)

    def test_add_base_joint_fixed(self):
        """Test add_base_joint with floating=False creates a fixed joint."""
        builder = newton.ModelBuilder()
        body0 = builder.add_link(xform=wp.transform((1.0, 2.0, 3.0), wp.quat_identity()))
        builder.body_mass[body0] = 1.0

        joint_id = builder._add_base_joint(body0, floating=False)

        self.assertEqual(builder.joint_count, 1)
        self.assertEqual(builder.joint_type[joint_id], newton.JointType.FIXED)
        self.assertEqual(builder.joint_child[joint_id], body0)
        self.assertEqual(builder.joint_parent[joint_id], -1)

    def test_add_base_joint_dict(self):
        """Test _add_base_joint with base_joint dict creates a D6 joint."""
        builder = newton.ModelBuilder()
        body0 = builder.add_link(xform=wp.transform((1.0, 2.0, 3.0), wp.quat_identity()))
        builder.body_mass[body0] = 1.0

        joint_id = builder._add_base_joint(
            body0,
            base_joint={
                "joint_type": newton.JointType.D6,
                "linear_axes": [
                    newton.ModelBuilder.JointDofConfig(axis=[1.0, 0.0, 0.0]),
                    newton.ModelBuilder.JointDofConfig(axis=[0.0, 1.0, 0.0]),
                ],
                "angular_axes": [newton.ModelBuilder.JointDofConfig(axis=[0.0, 0.0, 1.0])],
            },
        )

        self.assertEqual(builder.joint_count, 1)
        self.assertEqual(builder.joint_type[joint_id], newton.JointType.D6)
        self.assertEqual(builder.joint_child[joint_id], body0)
        self.assertEqual(builder.joint_parent[joint_id], -1)

    def test_add_base_joint_dict_revolute(self):
        """Test _add_base_joint with base_joint dict creates a revolute joint with custom axis."""
        builder = newton.ModelBuilder()
        body0 = builder.add_link(xform=wp.transform((1.0, 2.0, 3.0), wp.quat_identity()))
        builder.body_mass[body0] = 1.0

        joint_id = builder._add_base_joint(
            body0,
            base_joint={
                "joint_type": newton.JointType.REVOLUTE,
                "angular_axes": [newton.ModelBuilder.JointDofConfig(axis=(0, 0, 1))],
            },
        )

        self.assertEqual(builder.joint_count, 1)
        self.assertEqual(builder.joint_type[joint_id], newton.JointType.REVOLUTE)
        self.assertEqual(builder.joint_child[joint_id], body0)
        self.assertEqual(builder.joint_parent[joint_id], -1)

    def test_add_base_joint_custom_label(self):
        """Test add_base_joint with custom label."""
        builder = newton.ModelBuilder()
        body0 = builder.add_link(xform=wp.transform((1.0, 2.0, 3.0), wp.quat_identity()))
        builder.body_mass[body0] = 1.0

        joint_id = builder._add_base_joint(body0, label="my_custom_joint")

        self.assertEqual(builder.joint_count, 1)
        self.assertEqual(builder.joint_label[joint_id], "my_custom_joint")

    @requires("pxr.Usd")
    def test_cameras_import_with_render_product_resolution(self):
        """Import UsdGeom.Camera prims and resolve render-product resolutions through RenderSettings."""
        from pxr import Usd

        from newton._src.utils.import_usd import _usd_render_product_resolutions  # noqa: PLC0415

        stage = Usd.Stage.CreateInMemory()
        stage.GetRootLayer().ImportFromString(
            """#usda 1.0
(
    metersPerUnit = 1
    upAxis = "Z"
)

def Xform "World"
{
    def Xform "Body" (prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"])
    {
        double3 xformOp:translate = (0, 0, 1)
        uniform token[] xformOpOrder = ["xformOp:translate"]
        float physics:mass = 1

        def Xform "Mount"
        {
            double3 xformOp:translate = (0.5, 0, 0)
            uniform token[] xformOpOrder = ["xformOp:translate"]

            def Camera "Inherited"
            {
                float focalLength = 24
                float horizontalAperture = 36
                float verticalAperture = 24
                float2 clippingRange = (0.05, 20)
            }
        }
    }

    def Camera "Overridden" {}
    def Camera "Standalone" {}
    def Camera "Unauthored" {}
    def Camera "Elsewhere" {}
    def Camera "Shared" {}
    def Camera "Agreeing" {}
    def Camera "WidePixels" {}
    def Camera "Stretched" {}
}

def Scope "Render"
{
    def RenderSettings "Settings"
    {
        rel camera = </World/Inherited>
        int2 resolution = (320, 240)
        rel products = [</Render/Inherits>, </Render/Overrides>]
    }

    def RenderProduct "Inherits"
    {
        rel camera = </World/Body/Mount/Inherited>
    }

    def RenderProduct "Overrides"
    {
        rel camera = </World/Overridden>
        int2 resolution = (64, 48)
        uniform token aspectRatioConformPolicy = "adjustApertureWidth"
    }

    def RenderProduct "Alone"
    {
        rel camera = </World/Standalone>
        int2 resolution = (200, 100)
    }

    def RenderProduct "NoResolution"
    {
        rel camera = </World/Unauthored>
    }

    def RenderProduct "SharedSmall"
    {
        rel camera = </World/Shared>
        int2 resolution = (640, 480)
        uniform token aspectRatioConformPolicy = "cropAperture"
    }

    def RenderProduct "SharedLarge"
    {
        rel camera = </World/Shared>
        int2 resolution = (1920, 1080)
    }

    def RenderProduct "AgreeingA"
    {
        rel camera = </World/Agreeing>
        int2 resolution = (200, 100)
    }

    def RenderProduct "AgreeingB"
    {
        rel camera = </World/Agreeing>
        int2 resolution = (200, 100)
    }

    def RenderProduct "Wide"
    {
        rel camera = </World/WidePixels>
        int2 resolution = (100, 100)
        float pixelAspectRatio = 2
    }

    def RenderProduct "Stretch"
    {
        rel camera = </World/Stretched>
        int2 resolution = (100, 100)
        uniform token aspectRatioConformPolicy = "adjustPixelAspectRatio"
    }
}

def Scope "Elsewhere"
{
    def RenderProduct "Product"
    {
        rel camera = </World/Elsewhere>
        int2 resolution = (32, 16)
    }
}
"""
        )
        builder = newton.ModelBuilder()
        with self.assertLogs("newton", level="WARNING") as logs:
            builder.add_usd(stage)
        cameras = {label: index for index, label in enumerate(builder.camera_label)}
        several = [line for line in logs.output if "several RenderProducts" in line]
        self.assertEqual(len(several), 1)
        self.assertIn("/World/Shared", several[0])

        mounted = cameras["/World/Body/Mount/Inherited"]
        self.assertEqual(builder.camera_body[mounted], 0)
        np.testing.assert_allclose(np.asarray(builder.camera_transform[mounted])[:3], [0.5, 0.0, 0.0], atol=1e-6)
        # Lens lengths are tenths of a scene unit; the clip range is in scene units.
        self.assertAlmostEqual(builder.camera_focal_length[mounted], 2.4, places=5)
        # The 36 x 24 aperture is expanded to the 4:3 product resolution (expandAperture fallback).
        np.testing.assert_allclose(builder.camera_aperture[mounted], (3.6, 2.7), atol=1e-6)
        np.testing.assert_allclose(builder.camera_clipping_range[mounted], (0.05, 20.0), atol=1e-6)

        # A product inherits an unauthored resolution from its settings, authored product values take
        # precedence, standalone products use their own values, and schema fallbacks are ignored. Render
        # products are found anywhere in the stage, not only below /Render.
        formats = _usd_render_product_resolutions(stage)
        self.assertEqual(formats["/World/Body/Mount/Inherited"][0], (320, 240))
        self.assertEqual(formats["/World/Overridden"][0], (64, 48))
        self.assertEqual(formats["/World/Standalone"][0], (200, 100))
        self.assertNotIn("/World/Unauthored", formats)
        self.assertEqual(formats["/World/Elsewhere"][0], (32, 16))
        # The resolution only conforms the aperture; the model stores the product's pixel shape.
        np.testing.assert_allclose(builder.camera_aperture[cameras["/World/Elsewhere"]], (3.05816, 1.52908), rtol=1e-5)
        for label, index in cameras.items():
            if label not in ("/World/WidePixels", "/World/Stretched"):
                self.assertAlmostEqual(builder.camera_pixel_aspect_ratio[index], 1.0, places=5, msg=label)

        # Apertures are conformed to the product's image format with its conform policy; without a
        # resolution the authored (here fallback) aperture is kept.
        fallback = (2.0955, 1.52908)
        np.testing.assert_allclose(
            builder.camera_aperture[cameras["/World/Overridden"]], (fallback[1] * 4.0 / 3.0, fallback[1]), rtol=1e-5
        )
        np.testing.assert_allclose(
            builder.camera_aperture[cameras["/World/Standalone"]], (fallback[1] * 2.0, fallback[1]), rtol=1e-5
        )
        np.testing.assert_allclose(builder.camera_aperture[cameras["/World/Unauthored"]], fallback, rtol=1e-5)

        # Products with different image formats leave the authored aperture and no resolution; products
        # that agree are used like one product.
        self.assertIsNone(formats["/World/Shared"])
        np.testing.assert_allclose(builder.camera_aperture[cameras["/World/Shared"]], fallback, rtol=1e-5)
        self.assertEqual(formats["/World/Agreeing"][0], (200, 100))
        np.testing.assert_allclose(
            builder.camera_aperture[cameras["/World/Agreeing"]], (fallback[1] * 2.0, fallback[1]), rtol=1e-5
        )

        # An authored pixelAspectRatio is stored, and the conformed aperture spans the image with it.
        # adjustPixelAspectRatio keeps the aperture and stretches the pixels instead.
        wide = cameras["/World/WidePixels"]
        self.assertAlmostEqual(builder.camera_pixel_aspect_ratio[wide], 2.0, places=5)
        np.testing.assert_allclose(builder.camera_aperture[wide], (fallback[1] * 2.0, fallback[1]), rtol=1e-5)
        stretched = cameras["/World/Stretched"]
        self.assertAlmostEqual(builder.camera_pixel_aspect_ratio[stretched], fallback[0] / fallback[1], places=5)
        np.testing.assert_allclose(builder.camera_aperture[stretched], fallback, rtol=1e-5)

        # An unauthored clippingRange keeps the USD fallback (1, 1e6) in scene units.
        np.testing.assert_allclose(builder.camera_clipping_range[cameras["/World/Shared"]], (1.0, 1.0e6), rtol=1e-6)

    def test_conform_usd_aperture_policies(self):
        """Conform a 3:2 aperture to a 1:1 image under each UsdRender aspect-ratio policy."""
        from newton._src.utils.import_usd import _conform_usd_aperture  # noqa: PLC0415

        expected = {
            "expandAperture": (36.0, 36.0),
            "cropAperture": (24.0, 24.0),
            "adjustApertureWidth": (24.0, 24.0),
            "adjustApertureHeight": (36.0, 36.0),
            "adjustPixelAspectRatio": (36.0, 24.0),
        }
        for policy, aperture in expected.items():
            with self.subTest(policy=policy):
                np.testing.assert_allclose(_conform_usd_aperture(36.0, 24.0, (64, 64), policy, 1.0), aperture)
        # Pixels twice as wide as tall make a square pixel grid a 2:1 image.
        np.testing.assert_allclose(_conform_usd_aperture(36.0, 24.0, (64, 64), "expandAperture", 2.0), (48.0, 24.0))


def verify_usdphysics_parser(test, file, model, compare_min_max_coords, floating):
    """Verify model based on the UsdPhysics Parsing Utils"""
    # [1] https://openusd.org/release/api/usd_physics_page_front.html
    from pxr import Gf, Sdf, Usd, UsdPhysics

    stage = Usd.Stage.Open(file)
    parsed = usd_utils.load_physics_from_range(stage, ["/"])
    # since the key is generated from USD paths we can assume that keys are unique
    body_key_to_idx = dict(zip(model.body_label, range(model.body_count), strict=False))
    shape_key_to_idx = dict(zip(model.shape_label, range(model.shape_count), strict=False))

    parsed_bodies = list(zip(*parsed.get(UsdPhysics.ObjectType.RigidBody, ()), strict=False))

    # body presence
    for body_path, _ in parsed_bodies:
        assert body_key_to_idx.get(str(body_path), None) is not None
    test.assertEqual(len(parsed_bodies), model.body_count)

    # body colliders
    # TODO: exclude or handle bodies that have child shapes
    for body_path, body_desc in parsed_bodies:
        body_idx = body_key_to_idx.get(str(body_path), None)

        model_collisions = {model.shape_label[sk] for sk in model.body_shapes[body_idx]}
        parsed_collisions = {str(collider) for collider in body_desc.collisions}
        test.assertEqual(parsed_collisions, model_collisions)

    # body mass properties
    body_mass = model.body_mass.numpy()
    body_inertia = model.body_inertia.numpy()
    # in newton, only rigid bodies have mass
    for body_path, _body_desc in parsed_bodies:
        body_idx = body_key_to_idx.get(str(body_path), None)
        prim = stage.GetPrimAtPath(body_path)
        if prim.HasAPI(UsdPhysics.MassAPI):
            mass_api = UsdPhysics.MassAPI(prim)
            # Parents' effective total masses override mass properties further down the subtree. [1]
            mass = mass_api.GetMassAttr().Get()
            if mass is not None and math.isfinite(mass) and mass > 0.0:
                test.assertAlmostEqual(body_mass[body_idx], mass, places=5)
            diag_inertia = mass_api.GetDiagonalInertiaAttr().Get()
            if (
                diag_inertia is not None
                and any(v != 0.0 for v in diag_inertia)
                and all(math.isfinite(v) and v >= 0.0 for v in diag_inertia)
            ):
                principal_axes = mass_api.GetPrincipalAxesAttr().Get()
                if principal_axes is None or principal_axes == Gf.Quatf(0.0):
                    principal_axes = Gf.Quatf(1.0)
                else:
                    principal_axes = principal_axes.GetNormalized()
                p = np.array(wp.quat_to_matrix(wp.quat(*principal_axes.imaginary, principal_axes.real))).reshape((3, 3))
                inertia = p @ np.diag(diag_inertia) @ p.T
                assert_np_equal(body_inertia[body_idx], inertia, tol=1e-5)
    # Rigid bodies without effective mass and inertia values will not be checked.
    # TODO: check bodies with CollisionAPI children that have MassAPI specified

    joint_mapping = {
        JointType.PRISMATIC: UsdPhysics.ObjectType.PrismaticJoint,
        JointType.REVOLUTE: UsdPhysics.ObjectType.RevoluteJoint,
        JointType.BALL: UsdPhysics.ObjectType.SphericalJoint,
        JointType.FIXED: UsdPhysics.ObjectType.FixedJoint,
        # JointType.FREE: None,
        JointType.DISTANCE: UsdPhysics.ObjectType.DistanceJoint,
        JointType.D6: UsdPhysics.ObjectType.D6Joint,
    }

    joint_key_to_idx = dict(zip(model.joint_label, range(model.joint_count), strict=False))
    model_joint_type = model.joint_type.numpy()
    joints_found = []

    for joint_type, joint_objtype in joint_mapping.items():
        for joint_path, _joint_desc in list(zip(*parsed.get(joint_objtype, ()), strict=False)):
            joint_idx = joint_key_to_idx.get(str(joint_path), None)
            joints_found.append(joint_idx)
            assert joint_key_to_idx.get(str(joint_path), None) is not None
            assert model_joint_type[joint_idx] == joint_type

    # the parser will insert free joints as parents to floating bodies with nonzero mass
    expected_model_joints = len(joints_found) + 1 if floating else len(joints_found)
    test.assertEqual(model.joint_count, expected_model_joints)

    body_q_array = model.body_q.numpy()
    joint_dof_dim_array = model.joint_dof_dim.numpy()
    body_positions = [body_q_array[i, 0:3].tolist() for i in range(body_q_array.shape[0])]
    body_quaternions = [body_q_array[i, 3:7].tolist() for i in range(body_q_array.shape[0])]

    total_dofs = 0
    for j in range(model.joint_count):
        lin = int(joint_dof_dim_array[j][0])
        ang = int(joint_dof_dim_array[j][1])
        total_dofs += lin + ang
        jt = int(model_joint_type[j])

        if jt == JointType.REVOLUTE:
            test.assertEqual((lin, ang), (0, 1), f"{model.joint_label[j]} DOF dim mismatch")
        elif jt == JointType.FIXED:
            test.assertEqual((lin, ang), (0, 0), f"{model.joint_label[j]} DOF dim mismatch")
        elif jt == JointType.FREE:
            test.assertGreater(lin + ang, 0, f"{model.joint_label[j]} expected nonzero DOFs for free joint")
        elif jt == JointType.PRISMATIC:
            test.assertEqual((lin, ang), (1, 0), f"{model.joint_label[j]} DOF dim mismatch")
        elif jt == JointType.BALL:
            test.assertEqual((lin, ang), (0, 3), f"{model.joint_label[j]} DOF dim mismatch")

    test.assertEqual(int(total_dofs), int(model.joint_axis.numpy().shape[0]))
    joint_enabled = model.joint_enabled.numpy()
    test.assertTrue(all(joint_enabled))

    axis_vectors = {
        "X": [1.0, 0.0, 0.0],
        "Y": [0.0, 1.0, 0.0],
        "Z": [0.0, 0.0, 1.0],
    }

    drive_gain_scale = 1.0
    scene = UsdPhysics.Scene.Get(stage, Sdf.Path("/physicsScene"))
    if scene:
        attr = scene.GetPrim().GetAttribute("newton:joint_drive_gains_scaling")
        if attr and attr.HasAuthoredValue():
            drive_gain_scale = float(attr.Get())

    for j, key in enumerate(model.joint_label):
        prim = stage.GetPrimAtPath(key)
        if not prim:
            continue

        dof_index = 0 if j <= 0 else sum(int(joint_dof_dim_array[i][0] + joint_dof_dim_array[i][1]) for i in range(j))

        p_rel = prim.GetRelationship("physics:body0")
        c_rel = prim.GetRelationship("physics:body1")
        p_targets = p_rel.GetTargets() if p_rel and p_rel.HasAuthoredTargets() else []
        c_targets = c_rel.GetTargets() if c_rel and c_rel.HasAuthoredTargets() else []

        if len(p_targets) == 1 and len(c_targets) == 1:
            p_path = str(p_targets[0])
            c_path = str(c_targets[0])
            if p_path in body_key_to_idx and c_path in body_key_to_idx:
                test.assertEqual(int(model.joint_parent.numpy()[j]), body_key_to_idx[p_path])
                test.assertEqual(int(model.joint_child.numpy()[j]), body_key_to_idx[c_path])

        if prim.IsA(UsdPhysics.RevoluteJoint) or prim.IsA(UsdPhysics.PrismaticJoint):
            axis_attr = prim.GetAttribute("physics:axis")
            axis_tok = axis_attr.Get() if axis_attr and axis_attr.HasAuthoredValue() else None
            if axis_tok:
                expected_axis = axis_vectors[str(axis_tok)]
                actual_axis = model.joint_axis.numpy()[dof_index].tolist()

                test.assertTrue(
                    all(abs(actual_axis[i] - expected_axis[i]) < 1e-6 for i in range(3))
                    or all(abs(actual_axis[i] - (-expected_axis[i])) < 1e-6 for i in range(3))
                )

            lower_attr = prim.GetAttribute("physics:lowerLimit")
            upper_attr = prim.GetAttribute("physics:upperLimit")
            lower = lower_attr.Get() if lower_attr and lower_attr.HasAuthoredValue() else None
            upper = upper_attr.Get() if upper_attr and upper_attr.HasAuthoredValue() else None

            if prim.IsA(UsdPhysics.RevoluteJoint):
                if lower is not None:
                    test.assertAlmostEqual(
                        float(model.joint_limit_lower.numpy()[dof_index]), math.radians(lower), places=5
                    )
                if upper is not None:
                    test.assertAlmostEqual(
                        float(model.joint_limit_upper.numpy()[dof_index]), math.radians(upper), places=5
                    )
            else:
                if lower is not None:
                    test.assertAlmostEqual(float(model.joint_limit_lower.numpy()[dof_index]), float(lower), places=5)
                if upper is not None:
                    test.assertAlmostEqual(float(model.joint_limit_upper.numpy()[dof_index]), float(upper), places=5)

        if prim.IsA(UsdPhysics.RevoluteJoint):
            ke_attr = prim.GetAttribute("drive:angular:physics:stiffness")
            kd_attr = prim.GetAttribute("drive:angular:physics:damping")
        elif prim.IsA(UsdPhysics.PrismaticJoint):
            ke_attr = prim.GetAttribute("drive:linear:physics:stiffness")
            kd_attr = prim.GetAttribute("drive:linear:physics:damping")
        else:
            ke_attr = kd_attr = None

        if ke_attr:
            ke_val = ke_attr.Get() if ke_attr.HasAuthoredValue() else None
            if ke_val is not None:
                ke = float(ke_val)
                test.assertAlmostEqual(
                    float(model.joint_target_ke.numpy()[dof_index]), ke * math.degrees(drive_gain_scale), places=2
                )

        if kd_attr:
            kd_val = kd_attr.Get() if kd_attr.HasAuthoredValue() else None
            if kd_val is not None:
                kd = float(kd_val)
                test.assertAlmostEqual(
                    float(model.joint_target_kd.numpy()[dof_index]), kd * math.degrees(drive_gain_scale), places=2
                )

    if compare_min_max_coords:
        joint_X_p_array = model.joint_X_p.numpy()
        joint_X_c_array = model.joint_X_c.numpy()
        joint_X_p_positions = [joint_X_p_array[i, 0:3].tolist() for i in range(joint_X_p_array.shape[0])]
        joint_X_p_quaternions = [joint_X_p_array[i, 3:7].tolist() for i in range(joint_X_p_array.shape[0])]
        joint_X_c_positions = [joint_X_c_array[i, 0:3].tolist() for i in range(joint_X_c_array.shape[0])]
        joint_X_c_quaternions = [joint_X_c_array[i, 3:7].tolist() for i in range(joint_X_c_array.shape[0])]

        for j in range(model.joint_count):
            p = int(model.joint_parent.numpy()[j])
            c = int(model.joint_child.numpy()[j])
            if p < 0 or c < 0:
                continue

            parent_tf = wp.transform(wp.vec3(*body_positions[p]), wp.quat(*body_quaternions[p]))
            child_tf = wp.transform(wp.vec3(*body_positions[c]), wp.quat(*body_quaternions[c]))
            joint_parent_tf = wp.transform(wp.vec3(*joint_X_p_positions[j]), wp.quat(*joint_X_p_quaternions[j]))
            joint_child_tf = wp.transform(wp.vec3(*joint_X_c_positions[j]), wp.quat(*joint_X_c_quaternions[j]))

            lhs_tf = wp.transform_multiply(parent_tf, joint_parent_tf)
            rhs_tf = wp.transform_multiply(child_tf, joint_child_tf)

            lhs_p = wp.transform_get_translation(lhs_tf)
            rhs_p = wp.transform_get_translation(rhs_tf)
            lhs_q = wp.transform_get_rotation(lhs_tf)
            rhs_q = wp.transform_get_rotation(rhs_tf)

            test.assertTrue(
                all(abs(lhs_p[i] - rhs_p[i]) < 1e-6 for i in range(3)),
                f"Joint {j} ({model.joint_label[j]}) position mismatch: expected={rhs_p}, Newton={lhs_p}",
            )

            q_diff = lhs_q * wp.quat_inverse(rhs_q)
            angle_diff = 2.0 * math.acos(min(1.0, abs(q_diff[3])))
            test.assertLessEqual(
                angle_diff,
                3e-3,
                f"Joint {j} ({model.joint_label[j]}) rotation mismatch: expected={rhs_q}, Newton={lhs_q}, angle_diff={math.degrees(angle_diff)}°",
            )

    model.shape_body.numpy()
    shape_type_array = model.shape_type.numpy()
    shape_transform_array = model.shape_transform.numpy()
    shape_scale_array = model.shape_scale.numpy()
    shape_flags_array = model.shape_flags.numpy()

    shape_to_path = {}
    usd_shape_specs = {}

    shape_type_mapping = {
        newton.GeoType.BOX: UsdPhysics.ObjectType.CubeShape,
        newton.GeoType.SPHERE: UsdPhysics.ObjectType.SphereShape,
        newton.GeoType.CAPSULE: UsdPhysics.ObjectType.CapsuleShape,
        newton.GeoType.CYLINDER: UsdPhysics.ObjectType.CylinderShape,
        newton.GeoType.CONE: UsdPhysics.ObjectType.ConeShape,
        newton.GeoType.MESH: UsdPhysics.ObjectType.MeshShape,
        newton.GeoType.PLANE: UsdPhysics.ObjectType.PlaneShape,
        newton.GeoType.CONVEX_MESH: UsdPhysics.ObjectType.MeshShape,
    }

    for _shape_type, shape_objtype in shape_type_mapping.items():
        if shape_objtype not in parsed:
            continue
        for xpath, shape_spec in zip(*parsed[shape_objtype], strict=False):
            path = str(xpath)
            if path in shape_key_to_idx:
                sid = shape_key_to_idx[path]
                # Skip if already processed (e.g., CONVEX_MESH already matched via MESH)
                if sid in shape_to_path:
                    continue
                shape_to_path[sid] = path
                usd_shape_specs[sid] = shape_spec
                # Check that Newton's shape type maps to the correct USD type
                newton_type = newton.GeoType(shape_type_array[sid])
                expected_usd_type = shape_type_mapping.get(newton_type)
                test.assertEqual(
                    expected_usd_type,
                    shape_objtype,
                    f"Shape {sid} type mismatch: Newton type {newton_type} should map to USD {expected_usd_type}, but found {shape_objtype}",
                )

    def quaternions_match(q1, q2, tolerance=1e-5):
        return all(abs(q1[i] - q2[i]) < tolerance for i in range(4)) or all(
            abs(q1[i] + q2[i]) < tolerance for i in range(4)
        )

    for sid, path in shape_to_path.items():
        prim = stage.GetPrimAtPath(path)
        shape_spec = usd_shape_specs[sid]
        newton_type = shape_type_array[sid]
        newton_transform = shape_transform_array[sid]
        newton_scale = shape_scale_array[sid]
        newton_flags = shape_flags_array[sid]

        collision_enabled_usd = True
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            attr = prim.GetAttribute("physics:collisionEnabled")
            if attr and attr.HasAuthoredValue():
                collision_enabled_usd = attr.Get()

        collision_enabled_newton = bool(newton_flags & int(newton.ShapeFlags.COLLIDE_SHAPES))
        test.assertEqual(
            collision_enabled_newton,
            collision_enabled_usd,
            f"Shape {sid} collision mismatch: USD={collision_enabled_usd}, Newton={collision_enabled_newton}",
        )

        usd_quat = usd.value_to_warp(shape_spec.localRot)
        newton_pos = newton_transform[:3]
        newton_quat = wp.quat(*newton_transform[3:7])

        for i, (n_pos, u_pos) in enumerate(zip(newton_pos, shape_spec.localPos, strict=False)):
            test.assertAlmostEqual(
                n_pos, u_pos, places=5, msg=f"Shape {sid} position[{i}]: USD={u_pos}, Newton={n_pos}"
            )

        if newton_type in {newton.GeoType.CAPSULE, newton.GeoType.CYLINDER, newton.GeoType.CONE}:
            usd_axis = int(shape_spec.axis) if hasattr(shape_spec, "axis") else 2
            axis_quat = (
                quat_between_axes(newton.Axis.Z, newton.Axis.X)
                if usd_axis == 0
                else quat_between_axes(newton.Axis.Z, newton.Axis.Y)
                if usd_axis == 1
                else wp.quat_identity()
            )
            expected_quat = wp.mul(usd_quat, axis_quat)
        else:
            expected_quat = usd_quat

        if not quaternions_match(newton_quat, expected_quat):
            q_diff = wp.mul(newton_quat, wp.quat_inverse(expected_quat))
            angle_diff = 2.0 * math.acos(min(1.0, abs(q_diff[3])))
            test.fail(
                f"Shape {sid} rotation mismatch: expected={expected_quat}, Newton={newton_quat}, angle_diff={math.degrees(angle_diff)}°"
            )

        if newton_type == newton.GeoType.CAPSULE:
            test.assertAlmostEqual(newton_scale[0], shape_spec.radius, places=5)
            test.assertAlmostEqual(newton_scale[1], shape_spec.halfHeight, places=5)
        elif newton_type == newton.GeoType.BOX:
            for i, (n_scale, u_extent) in enumerate(zip(newton_scale, shape_spec.halfExtents, strict=False)):
                test.assertAlmostEqual(
                    n_scale, u_extent, places=5, msg=f"Box {sid} extent[{i}]: USD={u_extent}, Newton={n_scale}"
                )
        elif newton_type == newton.GeoType.SPHERE:
            test.assertAlmostEqual(newton_scale[0], shape_spec.radius, places=5)
        elif newton_type == newton.GeoType.CYLINDER:
            test.assertAlmostEqual(newton_scale[0], shape_spec.radius, places=5)
            test.assertAlmostEqual(newton_scale[1], shape_spec.halfHeight, places=5)


class TestImportSampleAssetsBasic(unittest.TestCase):
    @requires("pxr.Usd")
    def test_ant(self):
        builder = newton.ModelBuilder()

        asset_path = newton.examples.get_asset("ant.usda")
        builder.add_usd(
            asset_path,
            collapse_fixed_joints=False,
            enable_self_collisions=False,
            load_sites=False,
            load_visual_shapes=False,
        )
        model = builder.finalize()
        verify_usdphysics_parser(self, asset_path, model, compare_min_max_coords=True, floating=True)

    @requires("pxr.Usd")
    def test_anymal(self):
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        asset_root = newton.utils.download_asset("anybotics_anymal_d/usd")
        stage_path = None
        for root, _, files in os.walk(asset_root):
            if "anymal_d.usda" in files:
                stage_path = os.path.join(root, "anymal_d.usda")
                break
        if not stage_path or not os.path.exists(stage_path):
            raise unittest.SkipTest(f"Stage file not found: {stage_path}")

        builder.add_usd(
            stage_path,
            collapse_fixed_joints=False,
            enable_self_collisions=False,
            load_sites=False,
            load_visual_shapes=False,
        )
        model = builder.finalize()
        verify_usdphysics_parser(self, stage_path, model, True, floating=True)

    @requires("pxr.Usd")
    def test_cartpole(self):
        builder = newton.ModelBuilder()

        asset_path = newton.examples.get_asset("cartpole.usda")
        builder.add_usd(
            asset_path,
            collapse_fixed_joints=False,
            enable_self_collisions=False,
            load_sites=False,
            load_visual_shapes=False,
        )
        model = builder.finalize()
        verify_usdphysics_parser(self, asset_path, model, compare_min_max_coords=True, floating=False)

    @requires("pxr.Usd", "scipy")
    def test_g1(self):
        builder = newton.ModelBuilder()
        asset_path = str(newton.utils.download_asset("unitree_g1/usd") / "g1_isaac.usd")

        builder.add_usd(
            asset_path,
            collapse_fixed_joints=False,
            enable_self_collisions=False,
            load_sites=False,
            load_visual_shapes=False,
        )
        model = builder.finalize()
        verify_usdphysics_parser(self, asset_path, model, compare_min_max_coords=False, floating=True)

    @requires("pxr.Usd", "scipy")
    def test_h1(self):
        builder = newton.ModelBuilder()
        asset_path = str(newton.utils.download_asset("unitree_h1/usd") / "h1_minimal.usda")

        builder.add_usd(
            asset_path,
            collapse_fixed_joints=False,
            enable_self_collisions=False,
            load_sites=False,
            load_visual_shapes=False,
        )
        model = builder.finalize()
        verify_usdphysics_parser(self, asset_path, model, compare_min_max_coords=True, floating=True)

    @requires("pxr.Usd")
    def test_static_visual_shapes_loading_flag(self):
        """Load static visual instance proxies by default with an explicit opt-out."""
        from pxr import Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        asset = UsdGeom.Xform.Define(stage, "/Asset")
        UsdGeom.Cube.Define(stage, "/Asset/VisualCube")

        UsdGeom.Xform.Define(stage, "/World")
        static_instance = stage.DefinePrim("/World/Static", "Xform")
        static_instance.GetReferences().AddInternalReference(asset.GetPath())
        static_instance.SetInstanceable(True)
        static_visual_path = "/World/Static/VisualCube"
        self.assertTrue(stage.GetPrimAtPath(static_visual_path).IsInstanceProxy())

        static_collider = UsdGeom.Cube.Define(stage, "/World/StaticCollider")
        UsdPhysics.CollisionAPI.Apply(static_collider.GetPrim())

        body = UsdGeom.Cube.Define(stage, "/World/Body")
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
        UsdPhysics.CollisionAPI.Apply(body.GetPrim())
        body_visual = UsdGeom.Sphere.Define(stage, "/World/Body/VisualSphere")

        builder_default = newton.ModelBuilder()
        result_default = builder_default.add_usd(stage, root_path="/World")
        self.assertIn(static_visual_path, result_default["path_shape_map"])
        default_static_shape = result_default["path_shape_map"][static_visual_path]
        self.assertEqual(builder_default.shape_body[default_static_shape], -1)
        self.assertIn(body_visual.GetPath().pathString, result_default["path_shape_map"])
        self.assertIn(static_collider.GetPath().pathString, result_default["path_shape_map"])

        builder_disabled = newton.ModelBuilder()
        result_disabled = builder_disabled.add_usd(
            stage,
            root_path="/World",
            load_static_visual_shapes=False,
        )
        self.assertNotIn(static_visual_path, result_disabled["path_shape_map"])
        self.assertIn(body_visual.GetPath().pathString, result_disabled["path_shape_map"])
        self.assertIn(static_collider.GetPath().pathString, result_disabled["path_shape_map"])

        builder_no_visuals = newton.ModelBuilder()
        result_no_visuals = builder_no_visuals.add_usd(
            stage,
            root_path="/World",
            load_visual_shapes=False,
            load_static_visual_shapes=True,
        )
        self.assertNotIn(static_visual_path, result_no_visuals["path_shape_map"])
        self.assertNotIn(body_visual.GetPath().pathString, result_no_visuals["path_shape_map"])
        self.assertIn(static_collider.GetPath().pathString, result_no_visuals["path_shape_map"])

    @requires("pxr.Usd")
    def test_static_visual_scout_excludes_ignored_prims(self):
        """Exclude ignored prims from static visual scout buckets."""
        from pxr import Usd, UsdGeom

        from newton._src.utils.import_usd_deformable_utils import _scout_deformable_prims  # noqa: PLC0415

        stage = Usd.Stage.CreateInMemory()
        root = UsdGeom.Xform.Define(stage, "/World")
        UsdGeom.Cube.Define(stage, "/World/Kept")
        UsdGeom.Cube.Define(stage, "/World/Ignored")

        buckets = _scout_deformable_prims(
            root.GetPrim(),
            ignore_paths=["/World/Ignored"],
            collect_static_visuals=True,
        )

        self.assertEqual([str(prim.GetPath()) for prim in buckets.static_visuals], ["/World/Kept"])

    @requires("pxr.Usd")
    def test_static_gaussian_respects_loading_flag(self):
        """Control static Gaussian splats with the static visual loading flag."""
        from pxr import Sdf, Usd, UsdGeom

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.Xform.Define(stage, "/World")
        gaussian = stage.DefinePrim("/World/Gaussian", "ParticleField3DGaussianSplat")
        gaussian.CreateAttribute("positions", Sdf.ValueTypeNames.Point3fArray).Set([(0.0, 0.0, 0.0)])

        builder_default = newton.ModelBuilder()
        result_default = builder_default.add_usd(stage, root_path="/World")
        self.assertIn(gaussian.GetPath().pathString, result_default["path_shape_map"])

        builder_disabled = newton.ModelBuilder()
        result_disabled = builder_disabled.add_usd(
            stage,
            root_path="/World",
            load_static_visual_shapes=False,
        )
        self.assertNotIn(gaussian.GetPath().pathString, result_disabled["path_shape_map"])

        builder_no_visuals = newton.ModelBuilder()
        result_no_visuals = builder_no_visuals.add_usd(
            stage,
            root_path="/World",
            load_visual_shapes=False,
            load_static_visual_shapes=True,
        )
        self.assertNotIn(gaussian.GetPath().pathString, result_no_visuals["path_shape_map"])

    @requires("pxr.Usd")
    def test_gaussian_under_mirrored_parent_keeps_its_transform(self):
        """Leave Gaussian splats on the plain decomposition under a mirrored parent.

        The builder drops the sign of a Gaussian's scale, so the axis flip that carries the mirror of
        other visual shapes would only turn the cloud about its origin.
        """
        from pxr import Gf, Sdf, Usd, UsdGeom

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        mirrored = UsdGeom.Xform.Define(stage, "/World")
        mirrored.AddScaleOp().Set(Gf.Vec3f(1.0, -1.0, 1.0))
        gaussian = stage.DefinePrim("/World/Gaussian", "ParticleField3DGaussianSplat")
        gaussian.CreateAttribute("positions", Sdf.ValueTypeNames.Point3fArray).Set([(1.0, 0.0, 0.0)])

        builder = newton.ModelBuilder()
        result = builder.add_usd(stage)
        shape = result["path_shape_map"][gaussian.GetPath().pathString]

        center = wp.transform_point(builder.shape_transform[shape], wp.vec3(1.0, 0.0, 0.0))
        np.testing.assert_allclose(np.array(center), [1.0, 0.0, 0.0], atol=1.0e-6)

    @staticmethod
    def _define_gaussian_prim(
        stage,
        path,
        *,
        attribute_color_space=None,
        prim_type="ParticleField3DGaussianSplat",
        half=False,
        radiance=(0.0, 0.0, 0.0),
    ):
        """Define a one-splat Gaussian prim, optionally tagging its SH coefficient attribute's color space."""
        from pxr import Sdf

        prim = stage.GetPrimAtPath(path) or stage.DefinePrim(path, prim_type)
        prim.CreateAttribute("positions", Sdf.ValueTypeNames.Point3fArray).Set([(0.0, 0.0, 0.0)])
        name = "radiance:sphericalHarmonicsCoefficients" + ("h" if half else "")
        value_type = Sdf.ValueTypeNames.Half3Array if half else Sdf.ValueTypeNames.Float3Array
        sh = prim.CreateAttribute(name, value_type)
        sh.Set([radiance])
        if attribute_color_space is not None:
            sh.SetColorSpace(attribute_color_space)
        return prim

    @requires("pxr.Usd")
    def test_gaussian_sh_color_space_follows_usd_schema(self):
        """Resolve the SH color space from the coefficient attribute and ignore prim and inherited color spaces."""
        from pxr import Usd

        color_space = newton.utils.ColorSpace
        stage = Usd.Stage.CreateInMemory()
        for name, token, expected in (
            ("Untagged", None, color_space.SRGB),
            ("Display", "srgb_rec709_scene", color_space.SRGB),
            ("DisplayReferred", "srgb_rec709_display", color_space.SRGB),
            ("Linear", "lin_rec709_scene", color_space.LINEAR),
            ("Raw", "raw", color_space.LINEAR),
        ):
            with self.subTest(name=name):
                prim = self._define_gaussian_prim(stage, f"/World/{name}", attribute_color_space=token)
                # Missing and supported color spaces import silently.
                with self.assertNoLogs("newton._src.usd.utils", level="WARNING"):
                    gaussian = newton.Gaussian.create_from_usd(prim)
                self.assertEqual(gaussian.sh_color_space, expected)

        # A color space applied on the prim or inherited from a parent does not apply to the coefficients.
        parent = stage.DefinePrim("/Scene", "Xform")
        Usd.ColorSpaceAPI.Apply(parent).CreateColorSpaceNameAttr().Set("lin_rec709_scene")
        for prim_type in ("ParticleField", "ParticleField3DGaussianSplat"):
            with self.subTest(prim_type=prim_type):
                prim = self._define_gaussian_prim(stage, f"/Scene/Inherited{prim_type}", prim_type=prim_type)
                self.assertEqual(newton.Gaussian.create_from_usd(prim).sh_color_space, color_space.SRGB)
                prim = self._define_gaussian_prim(stage, f"/World/PrimTagged{prim_type}", prim_type=prim_type)
                Usd.ColorSpaceAPI.Apply(prim).CreateColorSpaceNameAttr().Set("lin_rec709_scene")
                self.assertEqual(newton.Gaussian.create_from_usd(prim).sh_color_space, color_space.SRGB)
                # The coefficient attribute's own color space still wins over the prim's.
                prim = self._define_gaussian_prim(
                    stage,
                    f"/World/AttributeTagged{prim_type}",
                    prim_type=prim_type,
                    attribute_color_space="lin_rec709_scene",
                )
                Usd.ColorSpaceAPI.Apply(prim).CreateColorSpaceNameAttr().Set("srgb_rec709_display")
                self.assertEqual(newton.Gaussian.create_from_usd(prim).sh_color_space, color_space.LINEAR)

        prim = self._define_gaussian_prim(stage, "/World/AP1", attribute_color_space="lin_ap1_scene")
        with self.assertLogs("newton._src.usd.utils", level="WARNING") as logs:
            gaussian = newton.Gaussian.create_from_usd(prim)
        self.assertEqual(gaussian.sh_color_space, color_space.LINEAR)
        self.assertIn("lin_ap1_scene", logs.output[0])
        self.assertIn("/World/AP1", logs.output[0])

    @requires("pxr.Usd")
    def test_gaussian_sh_color_space_follows_the_loaded_coefficient_attribute(self):
        """Use the color space of the single- or half-precision coefficient attribute that supplies the radiance."""
        from pxr import Usd

        color_space = newton.utils.ColorSpace
        stage = Usd.Stage.CreateInMemory()
        single_radiance, half_radiance = (1.0, 2.0, 3.0), (4.0, 5.0, 6.0)

        # Only the half-precision attribute is authored: its color space and values are used.
        prim = self._define_gaussian_prim(
            stage, "/World/HalfOnly", attribute_color_space="lin_rec709_scene", half=True, radiance=half_radiance
        )
        gaussian = newton.Gaussian.create_from_usd(prim)
        self.assertEqual(gaussian.sh_color_space, color_space.LINEAR)
        np.testing.assert_allclose(gaussian.sh_coeffs, [half_radiance])

        # Both are authored: the single-precision attribute supplies the radiance and its color space wins.
        for name, single_cs, half_cs, expected in (
            ("SingleLinear", "lin_rec709_scene", "srgb_rec709_scene", color_space.LINEAR),
            ("SingleSrgb", "srgb_rec709_scene", "lin_rec709_scene", color_space.SRGB),
        ):
            with self.subTest(name=name):
                path = f"/World/{name}"
                self._define_gaussian_prim(stage, path, attribute_color_space=single_cs, radiance=single_radiance)
                prim = self._define_gaussian_prim(
                    stage, path, attribute_color_space=half_cs, half=True, radiance=half_radiance
                )
                gaussian = newton.Gaussian.create_from_usd(prim)
                self.assertEqual(gaussian.sh_color_space, expected)
                np.testing.assert_allclose(gaussian.sh_coeffs, [single_radiance])

    @requires("pxr.Usd")
    def test_gaussian_sh_color_space_allowlist(self):
        """Map supported Rec.709 color-space names exactly and warn for every other name."""
        from pxr import Usd

        color_space = newton.utils.ColorSpace
        supported = {
            "srgb_rec709_scene": color_space.SRGB,
            "srgb_rec709_display": color_space.SRGB,
            "sRGB": color_space.SRGB,
            "srgb_texture": color_space.SRGB,
            "lin_rec709_scene": color_space.LINEAR,
            "lin_rec709": color_space.LINEAR,
            "lin_srgb": color_space.LINEAR,
            "raw": color_space.LINEAR,
            "data": color_space.LINEAR,
            "identity": color_space.LINEAR,
            "linear": color_space.LINEAR,
        }
        unsupported = {
            "lin_ap1_scene": color_space.LINEAR,
            "acescg": color_space.LINEAR,
            "srgb_ap1_scene": color_space.SRGB,
            "g22_rec709_scene": color_space.SRGB,
        }

        stage = Usd.Stage.CreateInMemory()

        for token, expected in supported.items():
            with self.subTest(token=token):
                prim = self._define_gaussian_prim(stage, f"/World/{token}", attribute_color_space=token)
                with self.assertNoLogs("newton._src.usd.utils", level="WARNING"):
                    gaussian = newton.Gaussian.create_from_usd(prim)
                self.assertEqual(gaussian.sh_color_space, expected)

        for token, expected in unsupported.items():
            with self.subTest(token=token):
                prim = self._define_gaussian_prim(stage, f"/World/{token}", attribute_color_space=token)
                with self.assertLogs("newton._src.usd.utils", level="WARNING") as logs:
                    gaussian = newton.Gaussian.create_from_usd(prim)
                self.assertEqual(gaussian.sh_color_space, expected)
                self.assertIn(token, logs.output[0])

    @requires("pxr.Usd")
    def test_gaussian_with_non_rec709_linear_radiance_does_not_abort_import(self):
        """Import every splat of a stage whose radiance is tagged with a non-Rec.709 linear color space."""
        from pxr import Usd, UsdGeom

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.Xform.Define(stage, "/World")
        for name in ("A", "B"):
            self._define_gaussian_prim(stage, f"/World/{name}", attribute_color_space="lin_ap1_scene")

        with self.assertLogs("newton._src.usd.utils", level="WARNING"):
            result = newton.ModelBuilder().add_usd(stage, root_path="/World")
        self.assertIn("/World/A", result["path_shape_map"])
        self.assertIn("/World/B", result["path_shape_map"])

    @requires("pxr.Usd")
    def test_disabled_static_collider_has_no_collision_flags(self):
        """Disable shape and particle collisions regardless of visual loading."""
        from pxr import Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        collider = UsdGeom.Cube.Define(stage, "/DisabledCollider")
        collider.CreatePurposeAttr(UsdGeom.Tokens.guide)
        UsdPhysics.CollisionAPI.Apply(collider.GetPrim()).CreateCollisionEnabledAttr(False)

        builder = newton.ModelBuilder()
        result = builder.add_usd(stage, force_show_colliders=True)
        flags = builder.shape_flags[result["path_shape_map"][collider.GetPath().pathString]]

        self.assertFalse(flags & ShapeFlags.COLLIDE_SHAPES)
        self.assertFalse(flags & ShapeFlags.COLLIDE_PARTICLES)
        self.assertFalse(flags & ShapeFlags.VISIBLE)

        headless_builder = newton.ModelBuilder()
        headless_result = headless_builder.add_usd(stage, load_visual_shapes=False)
        headless_flags = headless_builder.shape_flags[headless_result["path_shape_map"][collider.GetPath().pathString]]
        self.assertFalse(headless_flags & ShapeFlags.COLLIDE_SHAPES)
        self.assertFalse(headless_flags & ShapeFlags.COLLIDE_PARTICLES)

    @requires("pxr.Usd")
    def test_granular_loading_flags(self):
        """Test the granular control over sites and visual shapes loading."""
        from pxr import Usd

        # Create USD stage in memory with sites, collision, and visual shapes
        usd_content = """#usda 1.0
(
    upAxis = "Z"
)

def PhysicsScene "physicsScene"
{
}

def Xform "TestBody" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI"]
)
{
    double3 xformOp:translate = (0, 0, 1)
    uniform token[] xformOpOrder = ["xformOp:translate"]

    def Cube "CollisionBox" (
        prepend apiSchemas = ["PhysicsCollisionAPI"]
    )
    {
        double size = 1.0
    }

    def Sphere "VisualSphere"
    {
        double radius = 0.3
        double3 xformOp:translate = (1, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }

    def Sphere "Site1" (
        prepend apiSchemas = ["MjcSiteAPI"]
    )
    {
        double radius = 0.1
        double3 xformOp:translate = (0, 1, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }

    def Cube "Site2" (
        prepend apiSchemas = ["MjcSiteAPI"]
    )
    {
        double size = 0.2
        double3 xformOp:translate = (0, -1, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }
}
"""
        stage = Usd.Stage.CreateInMemory()
        stage.GetRootLayer().ImportFromString(usd_content)

        # Test 1: Load all (default behavior)
        builder_all = newton.ModelBuilder()
        builder_all.add_usd(stage)
        count_all = builder_all.shape_count
        self.assertEqual(count_all, 4, "Should load all shapes: 1 collision + 2 sites + 1 visual = 4")

        # Test 2: Load sites only, no visual shapes
        builder_sites_only = newton.ModelBuilder()
        builder_sites_only.add_usd(stage, load_sites=True, load_visual_shapes=False)
        count_sites_only = builder_sites_only.shape_count
        self.assertEqual(count_sites_only, 3, "Should load collision + sites: 1 collision + 2 sites = 3")

        # Test 3: Load visual shapes only, no sites
        builder_visuals_only = newton.ModelBuilder()
        builder_visuals_only.add_usd(stage, load_sites=False, load_visual_shapes=True)
        count_visuals_only = builder_visuals_only.shape_count
        self.assertEqual(count_visuals_only, 2, "Should load collision + visuals: 1 collision + 1 visual = 2")

        # Test 4: Load neither (physics collision shapes only)
        builder_physics_only = newton.ModelBuilder()
        builder_physics_only.add_usd(stage, load_sites=False, load_visual_shapes=False)
        count_physics_only = builder_physics_only.shape_count
        self.assertEqual(count_physics_only, 1, "Should load collision only: 1 collision = 1")

        # Verify that each filter actually reduces the count
        self.assertLess(count_sites_only, count_all, "Excluding visuals should reduce shape count")
        self.assertLess(count_visuals_only, count_all, "Excluding sites should reduce shape count")
        self.assertLess(count_physics_only, count_all, "Excluding both should reduce shape count most")

    @requires("pxr.Usd")
    def test_granular_loading_with_sites(self):
        """Test loading control specifically for files with sites."""
        from pxr import Usd

        # Create USD stage in memory with sites (MjcSiteAPI)
        usd_content = """#usda 1.0
(
    upAxis = "Z"
)

def PhysicsScene "physicsScene"
{
}

def Xform "TestBody" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI"]
)
{
    double3 xformOp:translate = (0, 0, 1)
    uniform token[] xformOpOrder = ["xformOp:translate"]

    def Cube "CollisionBox" (
        prepend apiSchemas = ["PhysicsCollisionAPI"]
    )
    {
        double size = 1.0
    }

    def Sphere "VisualSphere"
    {
        double radius = 0.3
        double3 xformOp:translate = (1, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }

    def Sphere "Site1" (
        prepend apiSchemas = ["MjcSiteAPI"]
    )
    {
        double radius = 0.1
        double3 xformOp:translate = (0, 1, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }

    def Cube "Site2" (
        prepend apiSchemas = ["MjcSiteAPI"]
    )
    {
        double size = 0.2
        double3 xformOp:translate = (0, -1, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }
}
"""
        stage = Usd.Stage.CreateInMemory()
        stage.GetRootLayer().ImportFromString(usd_content)

        # Load everything and count shape types
        builder_all = newton.ModelBuilder()
        builder_all.add_usd(stage)

        collision_count = sum(
            1
            for i in range(builder_all.shape_count)
            if builder_all.shape_flags[i] & int(newton.ShapeFlags.COLLIDE_SHAPES)
        )
        site_count = sum(
            1 for i in range(builder_all.shape_count) if builder_all.shape_flags[i] & int(newton.ShapeFlags.SITE)
        )
        visual_count = builder_all.shape_count - collision_count - site_count

        # Verify the test asset has all three types
        self.assertGreater(collision_count, 0, "Test asset should have collision shapes")
        self.assertGreater(site_count, 0, "Test asset should have sites")
        self.assertGreater(visual_count, 0, "Test asset should have visual-only shapes")

        # Test sites-only loading
        builder_sites = newton.ModelBuilder()
        builder_sites.add_usd(stage, load_sites=True, load_visual_shapes=False)
        sites_in_result = sum(
            1 for i in range(builder_sites.shape_count) if builder_sites.shape_flags[i] & int(newton.ShapeFlags.SITE)
        )
        self.assertEqual(sites_in_result, site_count, "load_sites=True should load all sites")
        self.assertEqual(builder_sites.shape_count, collision_count + site_count, "Should have collision + sites only")

        # Test visuals-only loading (no sites)
        builder_visuals = newton.ModelBuilder()
        builder_visuals.add_usd(stage, load_sites=False, load_visual_shapes=True)
        sites_in_visuals = sum(
            1
            for i in range(builder_visuals.shape_count)
            if builder_visuals.shape_flags[i] & int(newton.ShapeFlags.SITE)
        )
        self.assertEqual(sites_in_visuals, 0, "load_sites=False should not load any sites")
        self.assertEqual(
            builder_visuals.shape_count, collision_count + visual_count, "Should have collision + visuals only"
        )

    @requires("pxr.Usd")
    def test_granular_loading_with_newton_sites(self):
        """Verify that prims with NewtonSiteAPI are recognized as sites, in parity with MjcSiteAPI."""
        from pxr import Usd

        # Same shape mix as test_granular_loading_with_sites, but the two Site* prims
        # carry NewtonSiteAPI (from newton-usd-schemas) instead of MjcSiteAPI.
        usd_content = """#usda 1.0
(
    upAxis = "Z"
)

def PhysicsScene "physicsScene"
{
}

def Xform "TestBody" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI"]
)
{
    double3 xformOp:translate = (0, 0, 1)
    uniform token[] xformOpOrder = ["xformOp:translate"]

    def Cube "CollisionBox" (
        prepend apiSchemas = ["PhysicsCollisionAPI"]
    )
    {
        double size = 1.0
    }

    def Sphere "VisualSphere"
    {
        double radius = 0.3
        double3 xformOp:translate = (1, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }

    def Sphere "Site1" (
        prepend apiSchemas = ["NewtonSiteAPI"]
    )
    {
        double radius = 0.1
        double3 xformOp:translate = (0, 1, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }

    def Cube "Site2" (
        prepend apiSchemas = ["NewtonSiteAPI"]
    )
    {
        double size = 0.2
        double3 xformOp:translate = (0, -1, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }
}
"""
        stage = Usd.Stage.CreateInMemory()
        stage.GetRootLayer().ImportFromString(usd_content)

        # load_sites=True, load_visual_shapes=False -> collision + sites only
        builder_sites = newton.ModelBuilder()
        builder_sites.add_usd(stage, load_sites=True, load_visual_shapes=False)
        site_flag = int(newton.ShapeFlags.SITE)
        sites_in_result = sum(1 for i in range(builder_sites.shape_count) if builder_sites.shape_flags[i] & site_flag)
        self.assertEqual(sites_in_result, 2, "NewtonSiteAPI prims should be loaded as sites")
        self.assertEqual(
            builder_sites.shape_count,
            3,
            "Should load 1 collision + 2 NewtonSiteAPI sites with load_visual_shapes=False",
        )

        # load_sites=False -> NewtonSiteAPI prims must be skipped entirely (not loaded as plain visual shapes)
        builder_no_sites = newton.ModelBuilder()
        builder_no_sites.add_usd(stage, load_sites=False)
        sites_in_no_sites = sum(
            1 for i in range(builder_no_sites.shape_count) if builder_no_sites.shape_flags[i] & site_flag
        )
        self.assertEqual(sites_in_no_sites, 0, "load_sites=False should skip NewtonSiteAPI prims")
        self.assertEqual(
            builder_no_sites.shape_count,
            2,
            "load_sites=False should leave 1 collision + 1 visual shape, with NewtonSiteAPI prims excluded entirely",
        )

    @requires("pxr.Usd")
    def test_newton_mass_api_parsing(self):
        """Exhaustive test of NewtonMassAPI mass/inertia combinations.

        Axes tested:
          Mass source:    explicit physics:mass  vs  density-derived
          Inertia source: newton:inertia  vs  physics:diagonalInertia  vs  density-derived
          Shape mode:     solid  vs  shell+thickness  vs  shell+margin-fallback
        """
        from pxr import Usd

        R = 0.5
        density = 1000.0
        shell_t = 0.05
        margin_t = 0.03
        authored_mass = 10.0

        solid_mass = 4.0 / 3.0 * np.pi * R**3 * density
        solid_I = 2.0 / 5.0 * solid_mass * R**2

        def _shell_mass(t):
            return 4.0 / 3.0 * np.pi * (R**3 - (R - t) ** 3) * density

        def _shell_I(t):
            m_outer = solid_mass
            m_inner = 4.0 / 3.0 * np.pi * (R - t) ** 3 * density
            return 2.0 / 5.0 * m_outer * R**2 - 2.0 / 5.0 * m_inner * (R - t) ** 2

        def _scaled_I(shape_I, shape_mass, target_mass):
            return shape_I * target_mass / shape_mass

        usd_content = """#usda 1.0
(
    upAxis = "Z"
)

def PhysicsScene "physicsScene"
{
}

# 1) Shell + thickness + authored mass, no inertia → shell-derived inertia scaled to mass
def Xform "ShellThicknessMass" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
)
{
    double3 xformOp:translate = (0, 0, 1)
    uniform token[] xformOpOrder = ["xformOp:translate"]

    float physics:mass = 10.0

    def Sphere "Collider" (
        prepend apiSchemas = ["PhysicsCollisionAPI", "NewtonMassAPI"]
    )
    {
        double radius = 0.5
        uniform token newton:massModel = "shell"
        float newton:shellThickness = 0.05
    }
}

# 2) Shell + margin fallback + authored mass, no inertia → margin used as thickness
def Xform "ShellMarginMass" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
)
{
    double3 xformOp:translate = (2, 0, 1)
    uniform token[] xformOpOrder = ["xformOp:translate"]

    float physics:mass = 10.0

    def Sphere "Collider" (
        prepend apiSchemas = ["PhysicsCollisionAPI", "NewtonCollisionAPI", "NewtonMassAPI"]
    )
    {
        double radius = 0.5
        uniform token newton:massModel = "shell"
        float newton:contactMargin = 0.03
    }
}

# 3) Solid + authored mass, no inertia → solid inertia scaled to mass
def Xform "SolidMass" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
)
{
    double3 xformOp:translate = (4, 0, 1)
    uniform token[] xformOpOrder = ["xformOp:translate"]

    float physics:mass = 10.0

    def Sphere "Collider" (
        prepend apiSchemas = ["PhysicsCollisionAPI"]
    )
    {
        double radius = 0.5
    }
}

# 4) Explicit mass + newton:inertia tensor + shell collider
def Xform "ExplicitTensor" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI", "NewtonMassAPI"]
)
{
    double3 xformOp:translate = (6, 0, 1)
    uniform token[] xformOpOrder = ["xformOp:translate"]

    float physics:mass = 5.0
    double[] newton:inertia = [1.0, 2.0, 3.0, 0.1, 0.2, 0.3]
    float3 physics:diagonalInertia = (9.0, 9.0, 9.0)

    def Sphere "Collider" (
        prepend apiSchemas = ["PhysicsCollisionAPI", "NewtonMassAPI"]
    )
    {
        double radius = 0.5
        uniform token newton:massModel = "shell"
        float newton:shellThickness = 0.01
    }
}

# 5) Explicit mass + diagonalInertia (no newton:inertia)
def Xform "ExplicitDiag" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
)
{
    double3 xformOp:translate = (8, 0, 1)
    uniform token[] xformOpOrder = ["xformOp:translate"]

    float physics:mass = 3.0
    float3 physics:diagonalInertia = (0.5, 1.0, 1.5)

    def Sphere "Collider" (
        prepend apiSchemas = ["PhysicsCollisionAPI"]
    )
    {
        double radius = 0.5
    }
}

# 6) Solid, no authored mass or inertia (all density-derived via mass computer)
def Xform "SolidDensity" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
)
{
    double3 xformOp:translate = (10, 0, 1)
    uniform token[] xformOpOrder = ["xformOp:translate"]

    def Sphere "Collider" (
        prepend apiSchemas = ["PhysicsCollisionAPI"]
    )
    {
        double radius = 0.5
    }
}

# 7) Shell, no authored mass or inertia (all density-derived via mass computer)
def Xform "ShellDensity" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
)
{
    double3 xformOp:translate = (12, 0, 1)
    uniform token[] xformOpOrder = ["xformOp:translate"]

    def Sphere "Collider" (
        prepend apiSchemas = ["PhysicsCollisionAPI", "NewtonMassAPI"]
    )
    {
        double radius = 0.5
        uniform token newton:massModel = "shell"
        float newton:shellThickness = 0.05
    }
}

# 8) Shell with negative thickness → warning, falls back to margin
def Xform "NegativeThickness" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
)
{
    double3 xformOp:translate = (14, 0, 1)
    uniform token[] xformOpOrder = ["xformOp:translate"]

    float physics:mass = 10.0

    def Sphere "Collider" (
        prepend apiSchemas = ["PhysicsCollisionAPI", "NewtonMassAPI", "NewtonCollisionAPI"]
    )
    {
        double radius = 0.5
        uniform token newton:massModel = "shell"
        float newton:shellThickness = -0.5
        float newton:contactMargin = 0.03
    }
}

# 9) Singular PSD inertia tensor (valid but non-invertible)
def Xform "SingularTensor" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI", "NewtonMassAPI"]
)
{
    double3 xformOp:translate = (16, 0, 1)
    uniform token[] xformOpOrder = ["xformOp:translate"]

    float physics:mass = 2.0
    double[] newton:inertia = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]

    def Sphere "Collider" (
        prepend apiSchemas = ["PhysicsCollisionAPI"]
    )
    {
        double radius = 0.5
    }
}

# 10) newton:inertia without physics:diagonalInertia
def Xform "TensorOnly" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI", "NewtonMassAPI", "PhysicsMassAPI"]
)
{
    double3 xformOp:translate = (18, 0, 1)
    uniform token[] xformOpOrder = ["xformOp:translate"]

    float physics:mass = 4.0
    double[] newton:inertia = [1.0, 2.0, 3.0, 0.1, 0.2, 0.3]

    def Sphere "Collider" (
        prepend apiSchemas = ["PhysicsCollisionAPI"]
    )
    {
        double radius = 0.5
    }
}
"""
        stage = Usd.Stage.CreateInMemory()
        stage.GetRootLayer().ImportFromString(usd_content)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            builder = newton.ModelBuilder()
            builder.add_usd(stage)

        self.assertEqual(builder.body_count, 10)
        self.assertEqual(builder.shape_count, 10)

        # --- 1) Shell + thickness + authored mass: inertia from shell geometry, scaled ---
        body_id = builder.body_label.index("/ShellThicknessMass")
        shape_idx = builder.shape_label.index("/ShellThicknessMass/Collider")
        self.assertFalse(builder.shape_is_solid[shape_idx])
        self.assertAlmostEqual(builder.body_mass[body_id], authored_mass, places=5)
        inertia = np.array(builder.body_inertia[body_id]).reshape(3, 3)
        expected_shell_I = _scaled_I(_shell_I(shell_t), _shell_mass(shell_t), authored_mass)
        np.testing.assert_allclose(np.diag(inertia), [expected_shell_I] * 3, rtol=1e-4)

        # --- 2) Shell + margin fallback: different thickness → different inertia ---
        body_id = builder.body_label.index("/ShellMarginMass")
        shape_idx = builder.shape_label.index("/ShellMarginMass/Collider")
        self.assertFalse(builder.shape_is_solid[shape_idx])
        self.assertAlmostEqual(builder.body_mass[body_id], authored_mass, places=5)
        inertia2 = np.array(builder.body_inertia[body_id]).reshape(3, 3)
        expected_margin_I = _scaled_I(_shell_I(margin_t), _shell_mass(margin_t), authored_mass)
        np.testing.assert_allclose(np.diag(inertia2), [expected_margin_I] * 3, rtol=1e-4)
        # Thinner shell → higher I/m ratio → different inertia than body 1
        self.assertFalse(
            np.allclose(np.diag(inertia), np.diag(inertia2), atol=1e-3),
            "Shell thickness vs margin fallback should produce different inertia",
        )

        # --- 3) Solid + authored mass: solid inertia, scaled ---
        body_id = builder.body_label.index("/SolidMass")
        shape_idx = builder.shape_label.index("/SolidMass/Collider")
        self.assertTrue(builder.shape_is_solid[shape_idx])
        self.assertAlmostEqual(builder.body_mass[body_id], authored_mass, places=5)
        inertia3 = np.array(builder.body_inertia[body_id]).reshape(3, 3)
        expected_solid_I = _scaled_I(solid_I, solid_mass, authored_mass)
        np.testing.assert_allclose(np.diag(inertia3), [expected_solid_I] * 3, rtol=1e-4)
        # Shell inertia/mass ratio > solid inertia/mass ratio at same authored mass
        self.assertGreater(np.diag(inertia)[0], np.diag(inertia3)[0])

        # --- 4) Explicit mass + newton:inertia tensor + shell collider ---
        body_id = builder.body_label.index("/ExplicitTensor")
        shape_idx = builder.shape_label.index("/ExplicitTensor/Collider")
        self.assertFalse(builder.shape_is_solid[shape_idx])
        self.assertAlmostEqual(builder.body_mass[body_id], 5.0, places=5)
        inertia = np.array(builder.body_inertia[body_id]).reshape(3, 3)
        expected = np.array([[1.0, 0.1, 0.2], [0.1, 2.0, 0.3], [0.2, 0.3, 3.0]])
        np.testing.assert_allclose(inertia, expected, atol=1e-5)

        # --- 5) Explicit mass + diagonalInertia ---
        body_id = builder.body_label.index("/ExplicitDiag")
        self.assertAlmostEqual(builder.body_mass[body_id], 3.0, places=5)
        inertia = np.array(builder.body_inertia[body_id]).reshape(3, 3)
        np.testing.assert_allclose(np.diag(inertia), [0.5, 1.0, 1.5], atol=1e-5)
        np.testing.assert_allclose(inertia - np.diag(np.diag(inertia)), np.zeros((3, 3)), atol=1e-7)

        # --- 6) Solid, density-derived mass & inertia (no authored values) ---
        body_id = builder.body_label.index("/SolidDensity")
        shape_idx = builder.shape_label.index("/SolidDensity/Collider")
        self.assertTrue(builder.shape_is_solid[shape_idx])
        self.assertGreater(builder.body_mass[body_id], 0.0)
        inertia = np.array(builder.body_inertia[body_id]).reshape(3, 3)
        self.assertGreater(np.trace(inertia), 0.0)

        # --- 7) Shell, density-derived mass & inertia (no authored values) ---
        body_id = builder.body_label.index("/ShellDensity")
        shape_idx = builder.shape_label.index("/ShellDensity/Collider")
        self.assertFalse(builder.shape_is_solid[shape_idx])
        solid_density_id = builder.body_label.index("/SolidDensity")
        self.assertLess(builder.body_mass[body_id], builder.body_mass[solid_density_id])
        inertia = np.array(builder.body_inertia[body_id]).reshape(3, 3)
        self.assertGreater(np.trace(inertia), 0.0)

        # --- 8) Negative shell thickness: warning, falls back to margin, inertia matches margin path ---
        body_id = builder.body_label.index("/NegativeThickness")
        shape_idx = builder.shape_label.index("/NegativeThickness/Collider")
        self.assertFalse(builder.shape_is_solid[shape_idx])
        self.assertAlmostEqual(builder.body_mass[body_id], 10.0, places=5)
        inertia_neg = np.array(builder.body_inertia[body_id]).reshape(3, 3)
        expected_neg_I = _scaled_I(_shell_I(margin_t), _shell_mass(margin_t), 10.0)
        np.testing.assert_allclose(np.diag(inertia_neg), [expected_neg_I] * 3, rtol=1e-4)
        warning_messages = [str(w.message) for w in caught]
        self.assertTrue(any("negative shell thickness" in m and "NegativeThickness" in m for m in warning_messages))

        # --- 9) Singular PSD tensor: valid but non-invertible, inv_inertia set to zero ---
        body_id = builder.body_label.index("/SingularTensor")
        self.assertAlmostEqual(builder.body_mass[body_id], 2.0, places=5)
        inertia = np.array(builder.body_inertia[body_id]).reshape(3, 3)
        expected = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        np.testing.assert_allclose(inertia, expected, atol=1e-5)
        inv_inertia = np.array(builder.body_inv_inertia[body_id]).reshape(3, 3)
        np.testing.assert_allclose(inv_inertia, np.zeros((3, 3)), atol=1e-7)

        # --- 10) newton:inertia without physics:diagonalInertia ---
        body_id = builder.body_label.index("/TensorOnly")
        self.assertAlmostEqual(builder.body_mass[body_id], 4.0, places=5)
        inertia = np.array(builder.body_inertia[body_id]).reshape(3, 3)
        expected = np.array([[1.0, 0.1, 0.2], [0.1, 2.0, 0.3], [0.2, 0.3, 3.0]])
        np.testing.assert_allclose(inertia, expected, atol=1e-5)

    @requires("pxr.Usd")
    def test_newton_inertia_tensor_validation(self):
        """Malformed newton:inertia tensors emit warnings and fall back to shape-derived values."""
        from pxr import Usd

        usd_content = """#usda 1.0
(
    upAxis = "Z"
)

def PhysicsScene "physicsScene"
{
}

def Xform "NonFinite" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI", "NewtonMassAPI"]
)
{
    double3 xformOp:translate = (0, 0, 1)
    uniform token[] xformOpOrder = ["xformOp:translate"]

    double[] newton:inertia = [1.0, 2.0, inf, 0.0, 0.0, 0.0]

    def Sphere "Collider" (
        prepend apiSchemas = ["PhysicsCollisionAPI"]
    )
    {
        double radius = 0.5
    }
}

def Xform "NegativeDiag" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI", "NewtonMassAPI"]
)
{
    double3 xformOp:translate = (2, 0, 1)
    uniform token[] xformOpOrder = ["xformOp:translate"]

    double[] newton:inertia = [-1.0, 2.0, 3.0, 0.0, 0.0, 0.0]

    def Sphere "Collider" (
        prepend apiSchemas = ["PhysicsCollisionAPI"]
    )
    {
        double radius = 0.5
    }
}

def Xform "WrongLength" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI", "NewtonMassAPI"]
)
{
    double3 xformOp:translate = (4, 0, 1)
    uniform token[] xformOpOrder = ["xformOp:translate"]

    double[] newton:inertia = [1.0, 2.0, 3.0]

    def Sphere "Collider" (
        prepend apiSchemas = ["PhysicsCollisionAPI"]
    )
    {
        double radius = 0.5
    }
}

def Xform "NotPSD" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI", "NewtonMassAPI"]
)
{
    double3 xformOp:translate = (6, 0, 1)
    uniform token[] xformOpOrder = ["xformOp:translate"]

    double[] newton:inertia = [1.0, 1.0, 1.0, 5.0, 5.0, 5.0]

    def Sphere "Collider" (
        prepend apiSchemas = ["PhysicsCollisionAPI"]
    )
    {
        double radius = 0.5
    }
}
"""
        stage = Usd.Stage.CreateInMemory()
        stage.GetRootLayer().ImportFromString(usd_content)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            builder = newton.ModelBuilder()
            builder.add_usd(stage)

        self.assertEqual(builder.body_count, 4)

        body_id = builder.body_label.index("/NonFinite")
        self.assertGreater(builder.body_mass[body_id], 0.0)

        body_id = builder.body_label.index("/NegativeDiag")
        self.assertGreater(builder.body_mass[body_id], 0.0)

        body_id = builder.body_label.index("/WrongLength")
        self.assertGreater(builder.body_mass[body_id], 0.0)

        body_id = builder.body_label.index("/NotPSD")
        self.assertGreater(builder.body_mass[body_id], 0.0)

        warning_messages = [str(w.message) for w in caught]
        self.assertTrue(any("non-finite" in m and "NonFinite" in m for m in warning_messages))
        self.assertTrue(any("negative diagonal" in m and "NegativeDiag" in m for m in warning_messages))
        self.assertTrue(any("expected 6" in m and "WrongLength" in m for m in warning_messages))
        self.assertTrue(any("not positive semidefinite" in m and "NotPSD" in m for m in warning_messages))

    @requires("pxr.Usd")
    def test_newton_inertia_tolerance_matches_schema_validator(self):
        """newton:inertia accepts rounding noise within 1e-9 of its largest element, like newton-usd-schemas."""
        from pxr import Usd

        usd_content = """#usda 1.0
(
    upAxis = "Z"
)

def PhysicsScene "physicsScene"
{
}

def Xform "RoundingDiag" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI", "NewtonMassAPI"]
)
{
    double3 xformOp:translate = (0, 0, 1)
    uniform token[] xformOpOrder = ["xformOp:translate"]

    float physics:mass = 2.0
    double[] newton:inertia = [1.0, 1.0, -1e-12, 0.0, 0.0, 0.0]

    def Sphere "Collider" (
        prepend apiSchemas = ["PhysicsCollisionAPI"]
    )
    {
        double radius = 0.5
    }
}

def Xform "RoundingEigenvalue" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI", "NewtonMassAPI"]
)
{
    double3 xformOp:translate = (2, 0, 1)
    uniform token[] xformOpOrder = ["xformOp:translate"]

    float physics:mass = 2.0
    double[] newton:inertia = [1.0, 1.0, 1.0, 1.000000000001, 0.0, 0.0]

    def Sphere "Collider" (
        prepend apiSchemas = ["PhysicsCollisionAPI"]
    )
    {
        double radius = 0.5
    }
}

def Xform "NegativeDiagBeyondTolerance" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI", "NewtonMassAPI"]
)
{
    double3 xformOp:translate = (4, 0, 1)
    uniform token[] xformOpOrder = ["xformOp:translate"]

    float physics:mass = 2.0
    double[] newton:inertia = [1.0, 1.0, -1e-6, 0.0, 0.0, 0.0]

    def Sphere "Collider" (
        prepend apiSchemas = ["PhysicsCollisionAPI"]
    )
    {
        double radius = 0.5
    }
}

def Xform "NegativeEigenvalueBeyondTolerance" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI", "NewtonMassAPI"]
)
{
    double3 xformOp:translate = (6, 0, 1)
    uniform token[] xformOpOrder = ["xformOp:translate"]

    float physics:mass = 2.0
    double[] newton:inertia = [1.0, 1.0, 1.0, 1.000001, 0.0, 0.0]

    def Sphere "Collider" (
        prepend apiSchemas = ["PhysicsCollisionAPI"]
    )
    {
        double radius = 0.5
    }
}

def Xform "TinyScaleNegativeDiag" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI", "NewtonMassAPI"]
)
{
    double3 xformOp:translate = (8, 0, 1)
    uniform token[] xformOpOrder = ["xformOp:translate"]

    float physics:mass = 2.0
    double[] newton:inertia = [1e-6, 1e-6, -1e-12, 0.0, 0.0, 0.0]

    def Sphere "Collider" (
        prepend apiSchemas = ["PhysicsCollisionAPI"]
    )
    {
        double radius = 0.5
    }
}
"""
        stage = Usd.Stage.CreateInMemory()
        stage.GetRootLayer().ImportFromString(usd_content)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            builder = newton.ModelBuilder()
            builder.add_usd(stage)

        warning_messages = [str(w.message) for w in caught]

        def inertia_of(name):
            return np.array(builder.body_inertia[builder.body_label.index(name)]).reshape(3, 3)

        # Within tolerance: the authored tensor is used and nothing is warned about.
        np.testing.assert_allclose(inertia_of("/RoundingDiag"), np.diag([1.0, 1.0, -1e-12]), rtol=0.0, atol=1e-14)
        np.testing.assert_allclose(
            inertia_of("/RoundingEigenvalue"),
            np.array([[1.0, 1.000000000001, 0.0], [1.000000000001, 1.0, 0.0], [0.0, 0.0, 1.0]]),
            rtol=0.0,
            atol=1e-6,
        )
        for name in ("RoundingDiag", "RoundingEigenvalue"):
            self.assertFalse(any(f"/{name}:" in m for m in warning_messages), name)

        # Beyond tolerance, including a small tensor where an absolute 1e-9 would wrongly accept: warned and ignored.
        for name, text in (
            ("NegativeDiagBeyondTolerance", "negative diagonal"),
            ("NegativeEigenvalueBeyondTolerance", "not positive semidefinite"),
            ("TinyScaleNegativeDiag", "negative diagonal"),
        ):
            self.assertTrue(any(text in m and f"/{name}:" in m for m in warning_messages), name)
            self.assertGreater(builder.body_mass[builder.body_label.index(f"/{name}")], 0.0)
            self.assertGreaterEqual(np.linalg.eigvalsh(inertia_of(f"/{name}")).min(), 0.0, name)

    @requires("pxr.Usd")
    def test_newton_inertia_empty_is_no_opinion(self):
        """An authored empty newton:inertia defers to physics:diagonalInertia without a warning."""
        from pxr import Usd

        usd_content = """#usda 1.0
(
    upAxis = "Z"
)

def PhysicsScene "physicsScene"
{
}

def Xform "EmptyTensor" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI", "NewtonMassAPI"]
)
{
    double3 xformOp:translate = (0, 0, 1)
    uniform token[] xformOpOrder = ["xformOp:translate"]

    float physics:mass = 3.0
    float3 physics:diagonalInertia = (0.5, 1.0, 1.5)
    double[] newton:inertia = []

    def Sphere "Collider" (
        prepend apiSchemas = ["PhysicsCollisionAPI"]
    )
    {
        double radius = 0.5
    }
}
"""
        stage = Usd.Stage.CreateInMemory()
        stage.GetRootLayer().ImportFromString(usd_content)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            builder = newton.ModelBuilder()
            builder.add_usd(stage)

        warning_messages = [str(w.message) for w in caught]
        self.assertFalse(any("newton:inertia" in m for m in warning_messages), warning_messages)

        body_id = builder.body_label.index("/EmptyTensor")
        self.assertAlmostEqual(builder.body_mass[body_id], 3.0, places=5)
        inertia = np.array(builder.body_inertia[body_id]).reshape(3, 3)
        np.testing.assert_allclose(inertia, np.diag([0.5, 1.0, 1.5]), atol=1e-5)

    @requires("pxr.Usd")
    def test_import_usd_gravcomp(self):
        """Test parsing of gravcomp from USD"""
        from pxr import Sdf, Usd, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        # Body 1 with gravcomp
        body1_path = "/Body1"
        prim1 = stage.DefinePrim(body1_path, "Xform")
        UsdPhysics.RigidBodyAPI.Apply(prim1)
        attr1 = prim1.CreateAttribute("mjc:gravcomp", Sdf.ValueTypeNames.Float)
        attr1.Set(0.5)

        # Body 2 without gravcomp
        body2_path = "/Body2"
        prim2 = stage.DefinePrim(body2_path, "Xform")
        UsdPhysics.RigidBodyAPI.Apply(prim2)

        builder = newton.ModelBuilder()
        SolverMuJoCo.register_custom_attributes(builder)
        builder.add_usd(stage)
        model = builder.finalize()

        self.assertTrue(hasattr(model, "mujoco"))
        self.assertTrue(hasattr(model.mujoco, "gravcomp"))

        gravcomp = model.mujoco.gravcomp.numpy()
        self.assertEqual(len(gravcomp), 2)

        # Check that we have one body with 0.5 and one with 0.0
        # Use assertIn/list checking since order is not strictly guaranteed without path map
        self.assertTrue(np.any(np.isclose(gravcomp, 0.5)))
        self.assertTrue(np.any(np.isclose(gravcomp, 0.0)))

    @requires("pxr.Usd")
    def test_import_usd_gravity_scale(self):
        """Import PhysX gravity exclusions as body gravity scales, leaving native gravcomp unchanged."""
        from pxr import Sdf, Usd, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdPhysics.Scene.Define(stage, "/physicsScene")
        authored = {
            "Disabled": {"physxRigidBody:disableGravity": True},
            "Enabled": {"physxRigidBody:disableGravity": False},
            "Gravcomp": {"physxRigidBody:disableGravity": True, "mjc:gravcomp": 0.5},
            "Default": {},
        }
        for i, (name, attributes) in enumerate(authored.items()):
            prim = stage.DefinePrim(f"/{name}", "Xform")
            prim.CreateAttribute("xformOp:translate", Sdf.ValueTypeNames.Double3).Set((2.0 * i, 0.0, 0.0))
            prim.CreateAttribute("xformOpOrder", Sdf.ValueTypeNames.TokenArray).Set(["xformOp:translate"])
            UsdPhysics.RigidBodyAPI.Apply(prim)
            mass = UsdPhysics.MassAPI.Apply(prim)
            mass.CreateMassAttr(1.0)
            mass.CreateDiagonalInertiaAttr((0.01, 0.01, 0.01))
            for attribute, value in attributes.items():
                value_type = Sdf.ValueTypeNames.Bool if isinstance(value, bool) else Sdf.ValueTypeNames.Float
                prim.CreateAttribute(attribute, value_type).Set(value)

        resolvers = {
            "newton": (None, {}),
            "newton_physx": (
                [newton.usd.SchemaResolverNewton(), newton.usd.SchemaResolverPhysx()],
                {"Disabled": 0.0, "Gravcomp": 0.0},
            ),
        }
        for case, (schema_resolvers, expected) in resolvers.items():
            with self.subTest(resolvers=case):
                builder = newton.ModelBuilder()
                SolverMuJoCo.register_custom_attributes(builder)
                builder.add_usd(stage, schema_resolvers=schema_resolvers)
                model = builder.finalize(device="cpu")
                scales = dict(zip(model.body_label, model.body_gravity_scale.numpy(), strict=True))
                gravcomp = dict(zip(model.body_label, model.mujoco.gravcomp.numpy(), strict=True))
                for name in authored:
                    self.assertEqual(scales[f"/{name}"], expected.get(name, 1.0), name)
                    self.assertEqual(gravcomp[f"/{name}"], 0.5 if name == "Gravcomp" else 0.0, name)

                # The imported scales reach the dynamics: one Featherstone step from rest.
                state_0, state_1 = model.state(), model.state()
                newton.solvers.SolverFeatherstone(model).step(state_0, state_1, None, None, 0.01)
                gravity = model.gravity.numpy()[0]
                for body, label in enumerate(model.body_label):
                    expected_velocity = 0.01 * expected.get(label[1:], 1.0) * gravity
                    np.testing.assert_allclose(state_1.body_qd.numpy()[body, :3], expected_velocity, atol=1.0e-5)

    def _make_joint_stiffness_damping_model(self):
        """Build the shared USD joint-gains fixture."""
        from pxr import Usd

        usd_content = """#usda 1.0
(
    upAxis = "Z"
)

def PhysicsScene "physicsScene"
{
}

def Xform "Articulation" (
    prepend apiSchemas = ["PhysicsArticulationRootAPI"]
)
{
    def Xform "Body1" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI"]
    )
    {
        double3 xformOp:translate = (0, 0, 1)
        uniform token[] xformOpOrder = ["xformOp:translate"]

        def Cube "Collision1" (
            prepend apiSchemas = ["PhysicsCollisionAPI"]
        )
        {
            double size = 0.2
        }
    }

    def PhysicsRevoluteJoint "Joint1" (
        prepend apiSchemas = ["PhysicsDriveAPI:angular"]
    )
    {
        rel physics:body0 = </Articulation/Body1>
        point3f physics:localPos0 = (0, 0, 0)
        point3f physics:localPos1 = (0, 0, 0)
        quatf physics:localRot0 = (1, 0, 0, 0)
        quatf physics:localRot1 = (1, 0, 0, 0)
        token physics:axis = "Z"
        float physics:lowerLimit = -45
        float physics:upperLimit = 45
        float mjc:stiffness = 0.05
        float mjc:damping = 0.5
        float drive:angular:physics:stiffness = 10000.0
        float drive:angular:physics:damping = 2000.0
    }

    def Xform "Body2" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI"]
    )
    {
        double3 xformOp:translate = (1, 0, 1)
        uniform token[] xformOpOrder = ["xformOp:translate"]

        def Sphere "Collision2" (
            prepend apiSchemas = ["PhysicsCollisionAPI"]
        )
        {
            double radius = 0.1
        }
    }

    def PhysicsRevoluteJoint "Joint2" (
        prepend apiSchemas = ["PhysicsDriveAPI:angular"]
    )
    {
        rel physics:body0 = </Articulation/Body1>
        rel physics:body1 = </Articulation/Body2>
        point3f physics:localPos0 = (0, 0, 0)
        point3f physics:localPos1 = (0, 0, 0)
        quatf physics:localRot0 = (1, 0, 0, 0)
        quatf physics:localRot1 = (1, 0, 0, 0)
        token physics:axis = "Y"
        float physics:lowerLimit = -30
        float physics:upperLimit = 30
        float drive:angular:physics:stiffness = 5000.0
        float drive:angular:physics:damping = 1000.0
        uniform double[] mjc:springdamper = [0.2, 1.5]
    }

    def Xform "Body3" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI"]
    )
    {
        double3 xformOp:translate = (2, 0, 1)
        uniform token[] xformOpOrder = ["xformOp:translate"]

        def Sphere "Collision3" (
            prepend apiSchemas = ["PhysicsCollisionAPI"]
        )
        {
            double radius = 0.1
        }
    }

    def PhysicsRevoluteJoint "Joint3"
    {
        rel physics:body0 = </Articulation/Body2>
        rel physics:body1 = </Articulation/Body3>
        point3f physics:localPos0 = (0, 0, 0)
        point3f physics:localPos1 = (0, 0, 0)
        quatf physics:localRot0 = (1, 0, 0, 0)
        quatf physics:localRot1 = (1, 0, 0, 0)
        token physics:axis = "X"
        float physics:lowerLimit = -60
        float physics:upperLimit = 60
        float mjc:stiffness = 0.1
        float mjc:damping = 0.8
    }
}
"""
        stage = Usd.Stage.CreateInMemory()
        stage.GetRootLayer().ImportFromString(usd_content)

        builder = newton.ModelBuilder()
        SolverMuJoCo.register_custom_attributes(builder)
        self.assertNotIn("mujoco:dof_passive_damping", builder.custom_attributes)
        # mjc:damping resolves through SchemaResolverMjc into joint_damping;
        # mjc:stiffness resolves into core joint_stiffness.
        builder.add_usd(stage, schema_resolvers=[usd.SchemaResolverNewton(), usd.SchemaResolverMjc()])
        return builder.finalize()

    @requires("pxr.Usd")
    def test_joint_stiffness_damping(self):
        """Verify joint stiffness and damping are parsed correctly from USD."""
        model = self._make_joint_stiffness_damping_model()
        self.assertTrue(hasattr(model, "mujoco"))
        self.assertFalse(hasattr(model.mujoco, "dof_passive_damping"))

        joint_names = model.joint_label
        joint_qd_start = model.joint_qd_start.numpy()
        joint_stiffness = model.joint_stiffness.numpy()
        joint_damping = model.joint_damping.numpy()
        joint_target_ke = model.joint_target_ke.numpy()
        joint_target_kd = model.joint_target_kd.numpy()

        import math  # noqa: PLC0415

        angular_gain_unit_scale = math.degrees(1.0)
        expected_values = {
            "/Articulation/Joint1": {
                "stiffness": 0.05,
                "damping": 0.5,
                "target_ke": 10000.0 * angular_gain_unit_scale,
                "target_kd": 2000.0 * angular_gain_unit_scale,
            },
            "/Articulation/Joint2": {
                "stiffness": 0.0,
                "damping": 0.0,
                "target_ke": 5000.0 * angular_gain_unit_scale,
                "target_kd": 1000.0 * angular_gain_unit_scale,
            },
            "/Articulation/Joint3": {"stiffness": 0.1, "damping": 0.8, "target_ke": 0.0, "target_kd": 0.0},
        }

        for joint_name, expected in expected_values.items():
            joint_idx = joint_names.index(joint_name)
            dof_idx = joint_qd_start[joint_idx]
            self.assertAlmostEqual(joint_stiffness[dof_idx], expected["stiffness"], places=4)
            self.assertAlmostEqual(joint_damping[dof_idx], expected["damping"], places=4)
            self.assertAlmostEqual(joint_target_ke[dof_idx], expected["target_ke"], places=1)
            self.assertAlmostEqual(joint_target_kd[dof_idx], expected["target_kd"], places=1)

        springdamper = model.mujoco.dof_springdamper.numpy()
        expected_springdamper = np.zeros_like(springdamper)
        expected_springdamper[joint_qd_start[joint_names.index("/Articulation/Joint2")]] = [0.2, 1.5]
        np.testing.assert_allclose(springdamper, expected_springdamper)

    @requires("pxr.Usd", *MUJOCO_MODULES)
    def test_usd_springdamper_core_gains(self):
        """Resolve the authored USD springdamper to the same gains as native MuJoCo."""
        mujoco, _ = SolverMuJoCo.import_mujoco()
        model = self._make_joint_stiffness_damping_model()
        with tempfile.TemporaryDirectory() as directory:
            filename = f"{directory}/model.xml"
            solver = SolverMuJoCo(model, use_mujoco_cpu=True, disable_contacts=True, save_to_mjcf=filename)
            native_spec = mujoco.MjSpec.from_file(filename)
        dof = model.joint_qd_start.numpy()[model.joint_label.index("/Articulation/Joint2")]
        joint = np.flatnonzero(solver.mjc_jnt_to_newton_dof.numpy()[0] == dof)[0]
        native_spec.joints[joint].springdamper[:] = [0.2, 1.5]
        native = native_spec.compile()
        np.testing.assert_allclose(
            [model.joint_stiffness.numpy()[dof], solver.mj_model.jnt_stiffness[joint]],
            native.jnt_stiffness[joint],
            rtol=2e-5,
        )
        mjc_dof = native.jnt_dofadr[joint]
        np.testing.assert_allclose(
            [model.joint_damping.numpy()[dof], solver.mj_model.dof_damping[mjc_dof]],
            native.dof_damping[mjc_dof],
            rtol=2e-5,
        )

    @requires("pxr.Usd")
    def test_joint_damping_respects_schema_resolver_priority(self):
        """Honor resolver priority when multiple damping schemas are authored."""
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        articulation = UsdGeom.Xform.Define(stage, "/World/Articulation")
        UsdPhysics.ArticulationRootAPI.Apply(articulation.GetPrim())

        parent = UsdGeom.Xform.Define(stage, "/World/Articulation/Parent")
        child = UsdGeom.Xform.Define(stage, "/World/Articulation/Child")
        UsdPhysics.RigidBodyAPI.Apply(parent.GetPrim())
        UsdPhysics.RigidBodyAPI.Apply(child.GetPrim())

        joint = UsdPhysics.RevoluteJoint.Define(stage, "/World/Articulation/Joint")
        joint.CreateBody0Rel().SetTargets([parent.GetPath()])
        joint.CreateBody1Rel().SetTargets([child.GetPath()])
        joint.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0))
        joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0))
        joint.GetPrim().CreateAttribute("newton:damping", Sdf.ValueTypeNames.Float, custom=True).Set(2.0)
        joint.GetPrim().CreateAttribute("mjc:damping", Sdf.ValueTypeNames.Float, custom=True).Set(7.0)

        cases = (
            ((usd.SchemaResolverNewton, usd.SchemaResolverMjc), math.degrees(2.0)),
            ((usd.SchemaResolverMjc, usd.SchemaResolverNewton), 7.0),
        )
        for resolver_types, expected_damping in cases:
            with self.subTest(resolvers=[resolver_type.name for resolver_type in resolver_types]):
                builder = newton.ModelBuilder()
                SolverMuJoCo.register_custom_attributes(builder)
                builder.add_usd(stage, schema_resolvers=[resolver_type() for resolver_type in resolver_types])
                model = builder.finalize()

                joint_index = model.joint_label.index("/World/Articulation/Joint")
                dof_start = int(model.joint_qd_start.numpy()[joint_index])
                self.assertAlmostEqual(float(model.joint_damping.numpy()[dof_start]), expected_damping, places=5)

    @requires("pxr.Usd")
    def test_mjc_damping_from_spherical_joint_via_schema_resolver(self):
        """Verify MuJoCo USD damping reaches every spherical-joint DOF."""
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        articulation = UsdGeom.Xform.Define(stage, "/World/Articulation")
        UsdPhysics.ArticulationRootAPI.Apply(articulation.GetPrim())

        parent = UsdGeom.Xform.Define(stage, "/World/Articulation/Parent")
        child = UsdGeom.Xform.Define(stage, "/World/Articulation/Child")
        UsdPhysics.RigidBodyAPI.Apply(parent.GetPrim())
        UsdPhysics.RigidBodyAPI.Apply(child.GetPrim())

        joint = UsdPhysics.SphericalJoint.Define(stage, "/World/Articulation/Joint")
        joint.CreateBody0Rel().SetTargets([parent.GetPath()])
        joint.CreateBody1Rel().SetTargets([child.GetPath()])
        joint.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0))
        joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0))
        joint.GetPrim().CreateAttribute("mjc:damping", Sdf.ValueTypeNames.Float, custom=True).Set(0.75)

        builder = newton.ModelBuilder()
        builder.default_joint_cfg.damping = 99.0
        SolverMuJoCo.register_custom_attributes(builder)
        builder.add_usd(stage, schema_resolvers=[usd.SchemaResolverMjc()])
        model = builder.finalize()

        joint_index = model.joint_label.index("/World/Articulation/Joint")
        dof_start = int(model.joint_qd_start.numpy()[joint_index])
        np.testing.assert_allclose(model.joint_damping.numpy()[dof_start : dof_start + 3], [0.75] * 3)
        self.assertFalse(hasattr(model.mujoco, "dof_passive_damping"))

    @requires("pxr.Usd", *MUJOCO_MODULES)
    def test_spherical_joint_armature_and_friction_via_schema_resolver(self):
        """Verify schema-resolved armature and friction reach every spherical-joint DOF."""
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        articulation = UsdGeom.Xform.Define(stage, "/World/Articulation")
        UsdPhysics.ArticulationRootAPI.Apply(articulation.GetPrim())

        parent = UsdGeom.Xform.Define(stage, "/World/Articulation/Parent")
        child = UsdGeom.Xform.Define(stage, "/World/Articulation/Child")
        UsdPhysics.RigidBodyAPI.Apply(parent.GetPrim())
        UsdPhysics.RigidBodyAPI.Apply(child.GetPrim())
        child_mass = UsdPhysics.MassAPI.Apply(child.GetPrim())
        child_mass.CreateMassAttr().Set(1.0)
        child_mass.CreateDiagonalInertiaAttr().Set(Gf.Vec3f(0.1))

        # Fix the parent to the world so the ball joint is the only MuJoCo joint.
        root = UsdPhysics.FixedJoint.Define(stage, "/World/Articulation/Root")
        root.CreateBody1Rel().SetTargets([parent.GetPath()])

        joint = UsdPhysics.SphericalJoint.Define(stage, "/World/Articulation/Joint")
        joint.CreateBody0Rel().SetTargets([parent.GetPath()])
        joint.CreateBody1Rel().SetTargets([child.GetPath()])
        joint.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0))
        joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0))
        for name, value in (
            ("newton:armature", 0.25),
            ("newton:friction", 0.5),
            ("mjc:armature", 0.125),
            ("mjc:frictionloss", 0.375),
            ("physxJoint:armature", 0.0625),
        ):
            joint.GetPrim().CreateAttribute(name, Sdf.ValueTypeNames.Float, custom=True).Set(value)

        # SchemaResolverPhysx maps armature only, so friction keeps the builder default.
        cases = (
            (usd.SchemaResolverNewton, 0.25, 0.5),
            (usd.SchemaResolverMjc, 0.125, 0.375),
            (usd.SchemaResolverPhysx, 0.0625, 0.0),
        )
        for resolver_type, armature, friction in cases:
            with self.subTest(resolver=resolver_type.name):
                builder = newton.ModelBuilder()
                SolverMuJoCo.register_custom_attributes(builder)
                builder.add_usd(stage, schema_resolvers=[resolver_type()])
                model = builder.finalize(device="cpu")

                joint_index = model.joint_label.index("/World/Articulation/Joint")
                dof_start = int(model.joint_qd_start.numpy()[joint_index])
                dofs = slice(dof_start, dof_start + 3)
                np.testing.assert_allclose(model.joint_armature.numpy()[dofs], [armature] * 3)
                np.testing.assert_allclose(model.joint_friction.numpy()[dofs], [friction] * 3)

                solver = SolverMuJoCo(model, iterations=1, disable_contacts=True, use_mujoco_cpu=True)
                np.testing.assert_allclose(solver.mj_model.dof_armature, [armature] * 3)
                np.testing.assert_allclose(solver.mj_model.dof_frictionloss, [friction] * 3)

    @requires("pxr.Usd")
    def test_mjc_damping_from_d6_joint_via_schema_resolver(self):
        """Verify MuJoCo USD damping reaches linear and angular D6 DOFs."""
        from pxr import Sdf, Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        articulation = UsdGeom.Xform.Define(stage, "/World/Articulation")
        UsdPhysics.ArticulationRootAPI.Apply(articulation.GetPrim())

        parent = UsdGeom.Xform.Define(stage, "/World/Articulation/Parent")
        child = UsdGeom.Xform.Define(stage, "/World/Articulation/Child")
        UsdPhysics.RigidBodyAPI.Apply(parent.GetPrim())
        UsdPhysics.RigidBodyAPI.Apply(child.GetPrim())

        joint = UsdPhysics.Joint.Define(stage, "/World/Articulation/Joint")
        joint.CreateBody0Rel().SetTargets([parent.GetPath()])
        joint.CreateBody1Rel().SetTargets([child.GetPath()])
        for axis in ("transX", "transY", "transZ", "rotX", "rotY", "rotZ"):
            limit = UsdPhysics.LimitAPI.Apply(joint.GetPrim(), axis)
            free = axis in ("transX", "rotZ")
            limit.CreateLowAttr().Set(-1.0 if free else 0.0)
            limit.CreateHighAttr().Set(1.0 if free else 0.0)
        joint.GetPrim().CreateAttribute("mjc:damping", Sdf.ValueTypeNames.Float, custom=True).Set(0.75)

        builder = newton.ModelBuilder()
        builder.default_joint_cfg.damping = 99.0
        builder.add_usd(stage, schema_resolvers=[usd.SchemaResolverMjc()])
        model = builder.finalize()

        joint_index = model.joint_label.index("/World/Articulation/Joint")
        self.assertEqual(builder.joint_dof_dim[joint_index], (1, 1))
        dof_start = int(model.joint_qd_start.numpy()[joint_index])
        np.testing.assert_allclose(model.joint_damping.numpy()[dof_start : dof_start + 2], [0.75, 0.75])

    @requires("pxr.Usd", *MUJOCO_MODULES)
    def test_mjc_actuatorfrcrange_from_joint_via_schema_resolver(self):
        """Verify a MuJoCo USD joint actuator force range becomes the joint effort limit."""
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

        default_effort_limit = newton.ModelBuilder().default_joint_cfg.effort_limit
        # (case, actuatorfrcrange, actuatorfrclimited, drive maxForce, expected effort limit)
        cases = (
            ("symmetric", (-7.0, 7.0), None, None, 7.0),
            ("asymmetric", (-2.0, 4.0), None, None, 4.0),
            ("not_limited", (-7.0, 7.0), "false", None, default_effort_limit),
            ("tighter_drive", (-7.0, 7.0), None, 5.0, 5.0),
            ("looser_drive", (-7.0, 7.0), None, 10.0, 7.0),
            ("empty_auto", (0.0, 0.0), None, None, default_effort_limit),
        )
        for case, force_range, limited, max_force, expected in cases:
            with self.subTest(case=case):
                stage = Usd.Stage.CreateInMemory()
                UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
                UsdPhysics.Scene.Define(stage, "/physicsScene")

                articulation = UsdGeom.Xform.Define(stage, "/World/Articulation")
                UsdPhysics.ArticulationRootAPI.Apply(articulation.GetPrim())

                parent = UsdGeom.Xform.Define(stage, "/World/Articulation/Parent")
                child = UsdGeom.Xform.Define(stage, "/World/Articulation/Child")
                UsdPhysics.RigidBodyAPI.Apply(parent.GetPrim())
                UsdPhysics.RigidBodyAPI.Apply(child.GetPrim())
                child_mass = UsdPhysics.MassAPI.Apply(child.GetPrim())
                child_mass.CreateMassAttr().Set(1.0)
                child_mass.CreateDiagonalInertiaAttr().Set(Gf.Vec3f(0.1))

                # Fix the parent to the world so the revolute joint is the only MuJoCo joint.
                root = UsdPhysics.FixedJoint.Define(stage, "/World/Articulation/Root")
                root.CreateBody1Rel().SetTargets([parent.GetPath()])

                joint = UsdPhysics.RevoluteJoint.Define(stage, "/World/Articulation/Joint")
                joint.CreateBody0Rel().SetTargets([parent.GetPath()])
                joint.CreateBody1Rel().SetTargets([child.GetPath()])
                prim = joint.GetPrim()
                prim.CreateAttribute("mjc:actuatorfrcrange:min", Sdf.ValueTypeNames.Double, True).Set(force_range[0])
                prim.CreateAttribute("mjc:actuatorfrcrange:max", Sdf.ValueTypeNames.Double, True).Set(force_range[1])
                if limited is not None:
                    prim.CreateAttribute("mjc:actuatorfrclimited", Sdf.ValueTypeNames.Token, True).Set(limited)
                if max_force is not None:
                    drive = UsdPhysics.DriveAPI.Apply(prim, "angular")
                    drive.CreateStiffnessAttr(1.0)
                    drive.CreateMaxForceAttr(max_force)

                builder = newton.ModelBuilder()
                SolverMuJoCo.register_custom_attributes(builder)
                builder.add_usd(stage, schema_resolvers=[usd.SchemaResolverMjc(), usd.SchemaResolverNewton()])
                model = builder.finalize(device="cpu")

                dof = int(model.joint_qd_start.numpy()[model.joint_label.index("/World/Articulation/Joint")])
                self.assertAlmostEqual(float(model.joint_effort_limit.numpy()[dof]), expected, places=5)

                solver = SolverMuJoCo(model, iterations=1, disable_contacts=True, use_mujoco_cpu=True)
                np.testing.assert_allclose(solver.mj_model.jnt_actfrcrange, [[-expected, expected]])

    @requires("pxr.Usd")
    def test_geom_priority_parsing(self):
        """Test that geom_priority attribute is parsed correctly from USD."""
        from pxr import Usd

        usd_content = """#usda 1.0
(
    upAxis = "Z"
)

def PhysicsScene "physicsScene"
{
}

def Xform "Articulation" (
    prepend apiSchemas = ["PhysicsArticulationRootAPI"]
)
{
    def Xform "Body1" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI"]
    )
    {
        double3 xformOp:translate = (0, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]

        def Cube "Collision1" (
            prepend apiSchemas = ["PhysicsCollisionAPI"]
        )
        {
            double size = 0.2
            int mjc:priority = 1
        }
    }

    def PhysicsRevoluteJoint "Joint1"
    {
        rel physics:body0 = </Articulation/Body1>
        point3f physics:localPos0 = (0, 0, 0)
        point3f physics:localPos1 = (0, 0, 0)
        quatf physics:localRot0 = (1, 0, 0, 0)
        quatf physics:localRot1 = (1, 0, 0, 0)
        token physics:axis = "Z"
    }

    def Xform "Body2" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI"]
    )
    {
        double3 xformOp:translate = (1, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]

        def Sphere "Collision2" (
            prepend apiSchemas = ["PhysicsCollisionAPI"]
        )
        {
            double radius = 0.1
            # No priority - should use default (0)
        }
    }

    def PhysicsRevoluteJoint "Joint2"
    {
        rel physics:body0 = </Articulation/Body1>
        rel physics:body1 = </Articulation/Body2>
        point3f physics:localPos0 = (0, 0, 0)
        point3f physics:localPos1 = (0, 0, 0)
        quatf physics:localRot0 = (1, 0, 0, 0)
        quatf physics:localRot1 = (1, 0, 0, 0)
        token physics:axis = "Y"
    }
}
"""
        stage = Usd.Stage.CreateInMemory()
        stage.GetRootLayer().ImportFromString(usd_content)

        builder = newton.ModelBuilder()
        SolverMuJoCo.register_custom_attributes(builder)
        builder.add_usd(stage)
        model = builder.finalize()

        self.assertTrue(hasattr(model, "mujoco"))
        self.assertTrue(hasattr(model.mujoco, "geom_priority"))

        geom_priority = model.mujoco.geom_priority.numpy()

        # Should have 2 shapes
        self.assertEqual(model.shape_count, 2)

        # Find the values - one should be 1, one should be 0
        self.assertTrue(np.any(geom_priority == 1))
        self.assertTrue(np.any(geom_priority == 0))

    @requires("pxr.Usd")
    def test_shape_solref_mode_from_usd(self):
        """Explicit USD contact modes override inference without discarding the raw pair."""
        from pxr import Sdf, Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        cases = (
            ("/ImplicitDefault", None, False, SOLREF_MODE_MJCF_DEFAULT),
            ("/ImplicitRaw", None, True, SOLREF_MODE_RAW),
            ("/ForceSpace", SOLREF_MODE_FORCE_SPACE, False, SOLREF_MODE_FORCE_SPACE),
            ("/ForceOverRaw", SOLREF_MODE_FORCE_SPACE, True, SOLREF_MODE_FORCE_SPACE),
            ("/ExplicitRaw", SOLREF_MODE_RAW, True, SOLREF_MODE_RAW),
            ("/DefaultOverRaw", SOLREF_MODE_MJCF_DEFAULT, True, SOLREF_MODE_MJCF_DEFAULT),
        )
        raw_solref = [0.01, 0.5]
        for path, mode, has_raw, _ in cases:
            prim = UsdGeom.Cube.Define(stage, path).GetPrim()
            UsdPhysics.CollisionAPI.Apply(prim)
            if mode is not None:
                prim.CreateAttribute("newton:mujoco:solref_mode", Sdf.ValueTypeNames.Int).Set(mode)
            if has_raw:
                prim.CreateAttribute("mjc:solref", Sdf.ValueTypeNames.DoubleArray).Set(raw_solref)

        builder = newton.ModelBuilder()
        SolverMuJoCo.register_custom_attributes(builder)
        shapes = builder.add_usd(stage, load_visual_shapes=False)["path_shape_map"]
        model = builder.finalize(device="cpu")
        modes = model.mujoco.solref_mode.numpy()
        solrefs = model.mujoco.solref.numpy()
        for path, _, has_raw, expected in cases:
            with self.subTest(path=path):
                self.assertEqual(modes[shapes[path]], expected)
                if has_raw:
                    np.testing.assert_array_equal(solrefs[shapes[path]], np.float32(raw_solref))

    @requires("pxr.Usd")
    def test_invalid_shape_solref_mode_from_usd(self):
        """Reject unsupported contact modes and raw mode without a per-shape solref."""
        from pxr import Sdf, Usd, UsdGeom, UsdPhysics

        for usd_type, value in (
            (Sdf.ValueTypeNames.Int, 3),
            (Sdf.ValueTypeNames.Float, 0.0),
            (Sdf.ValueTypeNames.Int, SOLREF_MODE_RAW),
        ):
            with self.subTest(value=value, usd_type=usd_type):
                stage = Usd.Stage.CreateInMemory()
                prim = UsdGeom.Cube.Define(stage, "/Box").GetPrim()
                UsdPhysics.CollisionAPI.Apply(prim)
                prim.CreateAttribute("newton:mujoco:solref_mode", usd_type).Set(value)
                builder = newton.ModelBuilder()
                SolverMuJoCo.register_custom_attributes(builder)
                with self.assertRaisesRegex(ValueError, r"/Box\.newton:mujoco:solref_mode"):
                    builder.add_usd(stage, load_visual_shapes=False)

    @requires("pxr.Usd", *MUJOCO_MODULES)
    def test_geom_group_parsing_and_conversion(self):
        """Test USD geom groups are imported and converted to MuJoCo."""
        from pxr import Usd

        stage = Usd.Stage.CreateInMemory()
        stage.GetRootLayer().ImportFromString(
            """#usda 1.0
(
    upAxis = "Z"
)

def Xform "Body" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI"]
)
{
    def Sphere "Collision" (
        prepend apiSchemas = ["PhysicsCollisionAPI"]
    )
    {
        double radius = 0.1
        int mjc:group = 3
    }
}
"""
        )

        builder = newton.ModelBuilder()
        SolverMuJoCo.register_custom_attributes(builder)
        builder.add_usd(stage)
        model = builder.finalize(device="cpu")
        solver = SolverMuJoCo(model, iterations=1, disable_contacts=True)

        np.testing.assert_array_equal(model.mujoco.geom_group.numpy(), [3])
        np.testing.assert_array_equal(solver.mj_model.geom_group, [3])
        np.testing.assert_array_equal(solver.mjw_model.geom_group.numpy(), [3])


class TestImportSampleAssetsParsing(unittest.TestCase):
    @requires("pxr.Usd")
    def test_add_usd_mjc_schemas_without_mujoco(self):
        asset_path = os.path.join(os.path.dirname(__file__), "assets", "mjc_schema_import.usda")
        original_import = builtins.__import__
        optional_runtime_imports = []

        def track_optional_runtime_imports(name, *args, **kwargs):
            if name.partition(".")[0] in {"mujoco", "mujoco_warp"}:
                optional_runtime_imports.append(name)
            return original_import(name, *args, **kwargs)

        for register_mujoco, convert_equalities in (
            (False, False),
            (False, True),
            (True, False),
            (True, True),
        ):
            with self.subTest(register_mujoco=register_mujoco, convert_equalities=convert_equalities):
                builder = newton.ModelBuilder()
                if register_mujoco:
                    SolverMuJoCo.register_custom_attributes(builder)

                optional_runtime_imports.clear()
                with warnings.catch_warnings():
                    if convert_equalities:
                        warnings.filterwarnings(
                            "ignore",
                            message=r"Adding a BALL joint between parent \d+ and child \d+ "
                            r"\(label: '/World/Articulation/Link2'\).*undefined semantics",
                            category=UserWarning,
                        )
                    with mock.patch.object(builtins, "__import__", side_effect=track_optional_runtime_imports):
                        builder.add_usd(
                            asset_path,
                            convert_mjc_equality_constraints=convert_equalities,
                            schema_resolvers=[usd.SchemaResolverMjc()],
                        )
                self.assertEqual(optional_runtime_imports, [])

                model = builder.finalize()
                self.assertEqual(model.mujoco.equality_constraint_count, 3)
                self.assertEqual(model.custom_frequency_counts.get("mujoco:actuator", 0), int(register_mujoco))

                if register_mujoco:
                    np.testing.assert_array_equal(model.mujoco.actuator_dyntype.numpy(), [0])
                    np.testing.assert_array_equal(model.mujoco.actuator_gaintype.numpy(), [0])
                    np.testing.assert_array_equal(model.mujoco.actuator_biastype.numpy(), [1])
                    self.assertIn(int(newton.JointTargetMode.POSITION), builder.joint_target_mode)
                    self.assertEqual(
                        set(model.mujoco.solreflimit_mode.numpy().tolist()),
                        {SOLREF_MODE_FORCE_SPACE, SOLREF_MODE_RAW, SOLREF_MODE_MJCF_DEFAULT},
                    )

    @requires("pxr.Usd")
    def test_jnt_actgravcomp_parsing(self):
        """Test that jnt_actgravcomp attribute is parsed correctly from USD."""
        from pxr import Usd

        usd_content = """#usda 1.0
(
    upAxis = "Z"
)

def PhysicsScene "physicsScene"
{
}

def Xform "Articulation" (
    prepend apiSchemas = ["PhysicsArticulationRootAPI"]
)
{
    def Xform "Body1" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI"]
    )
    {
        double3 xformOp:translate = (0, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]

        def Cube "Collision1" (
            prepend apiSchemas = ["PhysicsCollisionAPI"]
        )
        {
            double size = 0.2
        }
    }

    def PhysicsRevoluteJoint "Joint1"
    {
        rel physics:body0 = </Articulation/Body1>
        point3f physics:localPos0 = (0, 0, 0)
        point3f physics:localPos1 = (0, 0, 0)
        quatf physics:localRot0 = (1, 0, 0, 0)
        quatf physics:localRot1 = (1, 0, 0, 0)
        token physics:axis = "Z"

        # MuJoCo actuatorgravcomp attribute
        bool mjc:actuatorgravcomp = true
    }

    def Xform "Body2" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI"]
    )
    {
        double3 xformOp:translate = (1, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]

        def Sphere "Collision2" (
            prepend apiSchemas = ["PhysicsCollisionAPI"]
        )
        {
            double radius = 0.1
        }
    }

    def PhysicsRevoluteJoint "Joint2"
    {
        rel physics:body0 = </Articulation/Body1>
        rel physics:body1 = </Articulation/Body2>
        point3f physics:localPos0 = (0, 0, 0)
        point3f physics:localPos1 = (0, 0, 0)
        quatf physics:localRot0 = (1, 0, 0, 0)
        quatf physics:localRot1 = (1, 0, 0, 0)
        token physics:axis = "Y"

        # No actuatorgravcomp - should use default (0.0)
    }
}
"""
        stage = Usd.Stage.CreateInMemory()
        stage.GetRootLayer().ImportFromString(usd_content)

        builder = newton.ModelBuilder()
        SolverMuJoCo.register_custom_attributes(builder)
        builder.add_usd(stage)
        model = builder.finalize()

        self.assertTrue(hasattr(model, "mujoco"))
        self.assertTrue(hasattr(model.mujoco, "jnt_actgravcomp"))

        jnt_actgravcomp = model.mujoco.jnt_actgravcomp.numpy()

        # Should have 2 joints
        self.assertEqual(model.joint_count, 2)

        # Find the values - one should be True, one should be False
        self.assertTrue(np.any(jnt_actgravcomp))
        self.assertTrue(np.any(~jnt_actgravcomp))

    @requires("pxr.Usd")
    def test_option_scalar_world_parsing(self):
        """Test parsing of WORLD frequency scalar options from USD PhysicsScene (6 options)."""
        from pxr import Usd

        test_cases = [
            ("impratio", "1.5", 1.5, 6),
            ("tolerance", "1e-6", 1e-6, 10),
            ("ls_tolerance", "0.001", 0.001, 6),
            ("ccd_tolerance", "1e-5", 1e-5, 10),
            ("density", "1.225", 1.225, 6),
            ("viscosity", "1.8e-5", 1.8e-5, 10),
        ]

        for option_name, usd_value, expected, places in test_cases:
            with self.subTest(option=option_name):
                usd_content = f"""#usda 1.0
(
    defaultPrim = "World"
    metersPerUnit = 1.0
    upAxis = "Z"
)

def Xform "World"
{{
    def PhysicsScene "PhysicsScene" (
        prepend apiSchemas = ["MjcSceneAPI"]
    )
    {{
        float mjc:option:{option_name} = {usd_value}
    }}

    def Xform "Articulation" (
        prepend apiSchemas = ["PhysicsArticulationRootAPI"]
    )
    {{
        def Xform "Body1" (
            prepend apiSchemas = ["PhysicsRigidBodyAPI"]
        )
        {{
            double3 xformOp:translate = (0, 0, 1)
            uniform token[] xformOpOrder = ["xformOp:translate"]

            def Sphere "Collision" (
                prepend apiSchemas = ["PhysicsCollisionAPI"]
            )
            {{
                double radius = 0.1
            }}
        }}

        def PhysicsRevoluteJoint "Joint"
        {{
            rel physics:body0 = </World/Articulation/Body1>
            point3f physics:localPos0 = (0, 0, 0)
            quatf physics:localRot0 = (1, 0, 0, 0)
            token physics:axis = "Z"
        }}
    }}
}}
"""
                stage = Usd.Stage.CreateInMemory()
                stage.GetRootLayer().ImportFromString(usd_content)

                builder = newton.ModelBuilder()
                SolverMuJoCo.register_custom_attributes(builder)
                builder.add_usd(stage)
                model = builder.finalize()

                self.assertTrue(hasattr(model, "mujoco"))
                self.assertTrue(hasattr(model.mujoco, option_name))
                value = getattr(model.mujoco, option_name).numpy()
                self.assertEqual(len(value), model.world_count + 1)  # Local worlds and the global world
                # Options imported outside a world context belong to global world -1.
                self.assertAlmostEqual(value[-1], expected, places=places)

    @requires("pxr.Usd")
    def test_option_vector_world_parsing(self):
        """Test parsing of WORLD frequency vector options from USD PhysicsScene (2 options)."""
        from pxr import Usd

        test_cases = [
            ("wind", "(1, 0.5, -0.5)", [1.0, 0.5, -0.5]),
            ("magnetic", "(0, -1, 0.5)", [0.0, -1.0, 0.5]),
        ]

        for option_name, usd_value, expected in test_cases:
            with self.subTest(option=option_name):
                usd_content = f"""#usda 1.0
(
    defaultPrim = "World"
    metersPerUnit = 1.0
    upAxis = "Z"
)

def Xform "World"
{{
    def PhysicsScene "PhysicsScene" (
        prepend apiSchemas = ["MjcSceneAPI"]
    )
    {{
        float3 mjc:option:{option_name} = {usd_value}
    }}

    def Xform "Articulation" (
        prepend apiSchemas = ["PhysicsArticulationRootAPI"]
    )
    {{
        def Xform "Body1" (
            prepend apiSchemas = ["PhysicsRigidBodyAPI"]
        )
        {{
            double3 xformOp:translate = (0, 0, 1)
            uniform token[] xformOpOrder = ["xformOp:translate"]

            def Sphere "Collision" (
                prepend apiSchemas = ["PhysicsCollisionAPI"]
            )
            {{
                double radius = 0.1
            }}
        }}

        def PhysicsRevoluteJoint "Joint"
        {{
            rel physics:body0 = </World/Articulation/Body1>
            point3f physics:localPos0 = (0, 0, 0)
            quatf physics:localRot0 = (1, 0, 0, 0)
            token physics:axis = "Z"
        }}
    }}
}}
"""
                stage = Usd.Stage.CreateInMemory()
                stage.GetRootLayer().ImportFromString(usd_content)

                builder = newton.ModelBuilder()
                SolverMuJoCo.register_custom_attributes(builder)
                builder.add_usd(stage)
                model = builder.finalize()

                self.assertTrue(hasattr(model, "mujoco"))
                self.assertTrue(hasattr(model.mujoco, option_name))
                value = getattr(model.mujoco, option_name).numpy()
                self.assertEqual(len(value), model.world_count + 1)  # Local worlds and the global world
                # Options imported outside a world context belong to global world -1.
                self.assertTrue(np.allclose(value[-1], expected))

    @requires("pxr.Usd")
    def test_option_numeric_once_parsing(self):
        """Test parsing of ONCE frequency numeric options from USD PhysicsScene (7 options)."""
        from pxr import Usd

        test_cases = [
            ("iterations", "int", "30", 30),
            ("ls_iterations", "int", "15", 15),
            ("ccd_iterations", "int", "25", 25),
            ("sdf_iterations", "int", "20", 20),
            ("sdf_initpoints", "int", "50", 50),
            ("noslip_iterations", "int", "5", 5),
            ("noslip_tolerance", "float", "1e-10", 1e-10),
        ]

        for option_name, usd_type, usd_value, expected in test_cases:
            with self.subTest(option=option_name):
                usd_content = f"""#usda 1.0
(
    defaultPrim = "World"
    metersPerUnit = 1.0
    upAxis = "Z"
)

def Xform "World"
{{
    def PhysicsScene "PhysicsScene" (
        prepend apiSchemas = ["MjcSceneAPI"]
    )
    {{
        {usd_type} mjc:option:{option_name} = {usd_value}
    }}

    def Xform "Articulation" (
        prepend apiSchemas = ["PhysicsArticulationRootAPI"]
    )
    {{
        def Xform "Body1" (
            prepend apiSchemas = ["PhysicsRigidBodyAPI"]
        )
        {{
            double3 xformOp:translate = (0, 0, 1)
            uniform token[] xformOpOrder = ["xformOp:translate"]

            def Sphere "Collision" (
                prepend apiSchemas = ["PhysicsCollisionAPI"]
            )
            {{
                double radius = 0.1
            }}
        }}

        def PhysicsRevoluteJoint "Joint"
        {{
            rel physics:body0 = </World/Articulation/Body1>
            point3f physics:localPos0 = (0, 0, 0)
            quatf physics:localRot0 = (1, 0, 0, 0)
            token physics:axis = "Z"
        }}
    }}
}}
"""
                stage = Usd.Stage.CreateInMemory()
                stage.GetRootLayer().ImportFromString(usd_content)

                builder = newton.ModelBuilder()
                SolverMuJoCo.register_custom_attributes(builder)
                builder.add_usd(stage)
                model = builder.finalize()

                self.assertTrue(hasattr(model, "mujoco"))
                self.assertTrue(hasattr(model.mujoco, option_name))
                value = getattr(model.mujoco, option_name).numpy()
                self.assertEqual(len(value), 1)  # ONCE frequency
                np.testing.assert_allclose(value[0], expected, rtol=1e-6)

    @requires("pxr.Usd")
    def test_option_enum_once_parsing(self):
        """Test parsing of ONCE frequency enum options from USD PhysicsScene (4 options)."""
        from pxr import Usd

        test_cases = [
            ("integrator", "int", "0", 0),  # Euler
            ("integrator", "uniform token", '"discrete"', 4),
            ("solver", "int", "2", 2),  # Newton
            ("cone", "int", "1", 1),  # elliptic
            ("jacobian", "int", "1", 1),  # sparse
        ]

        for option_name, usd_type, usd_value, expected_int in test_cases:
            with self.subTest(option=option_name, value=usd_value):
                usd_content = f"""#usda 1.0
(
    defaultPrim = "World"
    metersPerUnit = 1.0
    upAxis = "Z"
)

def Xform "World"
{{
    def PhysicsScene "PhysicsScene" (
        prepend apiSchemas = ["MjcSceneAPI"]
    )
    {{
        {usd_type} mjc:option:{option_name} = {usd_value}
    }}

    def Xform "Articulation" (
        prepend apiSchemas = ["PhysicsArticulationRootAPI"]
    )
    {{
        def Xform "Body1" (
            prepend apiSchemas = ["PhysicsRigidBodyAPI"]
        )
        {{
            double3 xformOp:translate = (0, 0, 1)
            uniform token[] xformOpOrder = ["xformOp:translate"]

            def Sphere "Collision" (
                prepend apiSchemas = ["PhysicsCollisionAPI"]
            )
            {{
                double radius = 0.1
            }}
        }}

        def PhysicsRevoluteJoint "Joint"
        {{
            rel physics:body0 = </World/Articulation/Body1>
            point3f physics:localPos0 = (0, 0, 0)
            quatf physics:localRot0 = (1, 0, 0, 0)
            token physics:axis = "Z"
        }}
    }}
}}
"""
                stage = Usd.Stage.CreateInMemory()
                stage.GetRootLayer().ImportFromString(usd_content)

                builder = newton.ModelBuilder()
                SolverMuJoCo.register_custom_attributes(builder)
                builder.add_usd(stage)
                model = builder.finalize()

                self.assertTrue(hasattr(model, "mujoco"))
                self.assertTrue(hasattr(model.mujoco, option_name))
                value = getattr(model.mujoco, option_name).numpy()
                self.assertEqual(len(value), 1)  # ONCE frequency
                self.assertEqual(value[0], expected_int)

    @requires("pxr.Usd")
    def test_parse_mujoco_options_disabled(self):
        """Test that MuJoCo options from PhysicsScene are not parsed when parse_mujoco_options=False."""
        from pxr import Usd

        usd_content = """
#usda 1.0
(
    defaultPrim = "World"
    metersPerUnit = 1.0
    upAxis = "Z"
)
def Xform "World"
{
    def PhysicsScene "PhysicsScene"
    {
        float mjc:option:impratio = 99.0
    }

    def Xform "Articulation"
    {
        def Xform "Body1" (
            prepend apiSchemas = ["PhysicsRigidBodyAPI"]
        )
        {
            double3 xformOp:translate = (0, 0, 1)
            uniform token[] xformOpOrder = ["xformOp:translate"]

            def Sphere "Collision" (
                prepend apiSchemas = ["PhysicsCollisionAPI"]
            )
            {
                double radius = 0.1
            }
        }
    }
}
"""
        stage = Usd.Stage.CreateInMemory()
        stage.GetRootLayer().ImportFromString(usd_content)

        builder = newton.ModelBuilder()
        SolverMuJoCo.register_custom_attributes(builder)
        builder.add_usd(stage, parse_mujoco_options=False)
        model = builder.finalize()

        # impratio should remain at default (1.0), not the USD value (99.0)
        self.assertAlmostEqual(model.mujoco.impratio.numpy()[0], 1.0, places=4)

    @requires("pxr.Usd")
    def test_ref_attribute_parsing(self):
        """Interpret an unauthored-angle revolute ``mjc:ref`` in degrees."""
        from pxr import Usd

        usd_content = """#usda 1.0
(
    metersPerUnit = 1.0
    upAxis = "Z"
)

def Xform "Articulation" (
    prepend apiSchemas = ["PhysicsArticulationRootAPI"]
)
{
    def Cube "base" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsCollisionAPI"]
    )
    {
        double3 xformOp:translate = (0, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }

    def Cube "child1" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsCollisionAPI"]
    )
    {
        double3 xformOp:translate = (0, 0, 1)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }

    def PhysicsRevoluteJoint "revolute_joint"
    {
        token physics:axis = "Y"
        rel physics:body0 = </Articulation/base>
        rel physics:body1 = </Articulation/child1>
        float mjc:ref = 90.0
    }
}
"""
        stage = Usd.Stage.CreateInMemory()
        stage.GetRootLayer().ImportFromString(usd_content)

        builder = newton.ModelBuilder()
        SolverMuJoCo.register_custom_attributes(builder)
        builder.add_usd(stage)
        model = builder.finalize()

        # Verify custom attribute parsing
        self.assertTrue(hasattr(model, "mujoco"))
        self.assertTrue(hasattr(model.mujoco, "dof_ref"))
        dof_ref = model.mujoco.dof_ref.numpy()
        qd_start = model.joint_qd_start.numpy()

        revolute_joint_idx = model.joint_label.index("/Articulation/revolute_joint")
        self.assertAlmostEqual(dof_ref[qd_start[revolute_joint_idx]], np.deg2rad(90.0), places=4)

    @requires("pxr.Usd")
    def test_ref_does_not_change_usd_drive_target(self):
        """Keep a standard USD drive target unchanged when ``mjc:ref`` is present."""
        from pxr import Usd

        usd_content = """#usda 1.0
(
    upAxis = "Z"
)

def PhysicsScene "physicsScene"
{
}

def Xform "Articulation" (
    prepend apiSchemas = ["PhysicsArticulationRootAPI"]
)
{
    def Cube "base" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsCollisionAPI"]
    )
    {
    }

    def Cube "child" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsCollisionAPI"]
    )
    {
        double3 xformOp:translate = (0, 0, 1)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }

    def PhysicsRevoluteJoint "joint" (
        prepend apiSchemas = ["PhysicsDriveAPI:angular"]
    )
    {
        token physics:axis = "Y"
        rel physics:body0 = </Articulation/base>
        rel physics:body1 = </Articulation/child>
        float drive:angular:physics:stiffness = 10.0
        float drive:angular:physics:targetPosition = 20.0
        float mjc:ref = 30.0
    }
}
"""
        stage = Usd.Stage.CreateInMemory()
        stage.GetRootLayer().ImportFromString(usd_content)

        builder = newton.ModelBuilder()
        SolverMuJoCo.register_custom_attributes(builder)
        builder.add_usd(stage)
        model = builder.finalize()

        joint_idx = model.joint_label.index("/Articulation/joint")
        target_idx = model.joint_target_q_start.numpy()[joint_idx]
        self.assertAlmostEqual(model.joint_target_q.numpy()[target_idx], np.deg2rad(20.0), places=5)

    @requires("pxr.Usd")
    def test_springref_compiler_angle_units(self):
        """Convert revolute springrefs using compiler units, including merged D6 joints, and keep stiffness per radian."""
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

        # path, body, axis, angular, ref, springref, stiffness
        joints = (
            ("Revolute", "Hinge", "X", True, 15.0, 30.0, 3.0),
            ("Prismatic", "Slider", "X", False, 0.1, 0.25, 4.0),
            ("MergedHinge", "Merged", "X", True, 15.0, 30.0, 5.0),
            ("MergedTwist", "Merged", "Y", True, 20.0, 50.0, 6.0),
            ("MergedSlide", "Merged", "X", False, 0.1, 0.25, 7.0),
        )
        for angle_units in (None, "degree", "radian", "no_scene"):
            stage = Usd.Stage.CreateInMemory()
            UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
            if angle_units != "no_scene":
                scene = UsdPhysics.Scene.Define(stage, "/physicsScene")
                if angle_units is not None:
                    scene.GetPrim().CreateAttribute("mjc:compiler:angle", Sdf.ValueTypeNames.Token).Set(angle_units)

            for path in ("Hinge", "Slider", "Merged"):
                body = UsdGeom.Xform.Define(stage, f"/World/{path}")
                UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
                mass = UsdPhysics.MassAPI.Apply(body.GetPrim())
                mass.CreateMassAttr(1.0)
                mass.CreateDiagonalInertiaAttr(Gf.Vec3f(0.1))

            for path, body, axis, angular, ref, springref, stiffness in joints:
                joint_schema = UsdPhysics.RevoluteJoint if angular else UsdPhysics.PrismaticJoint
                joint = joint_schema.Define(stage, f"/World/{path}")
                joint.CreateBody1Rel().SetTargets([f"/World/{body}"])
                joint.CreateAxisAttr().Set(axis)
                prim = joint.GetPrim()
                prim.CreateAttribute("mjc:ref", Sdf.ValueTypeNames.Float).Set(ref)
                prim.CreateAttribute("mjc:springref", Sdf.ValueTypeNames.Float).Set(springref)
                prim.CreateAttribute("mjc:stiffness", Sdf.ValueTypeNames.Double).Set(stiffness)

            builder = newton.ModelBuilder()
            SolverMuJoCo.register_custom_attributes(builder)
            with self.subTest(angle_units=angle_units):
                result = builder.add_usd(stage)
                model = builder.finalize(device="cpu")
                rest_q = model.joint_rest_q.numpy()
                reference = model.mujoco.dof_ref.numpy()
                joint_stiffness = model.joint_stiffness.numpy()
                angular_factor = 1.0 if angle_units == "radian" else np.pi / 180.0
                offsets = {"MergedSlide": 0, "MergedHinge": 1, "MergedTwist": 2}

                for path, _body, _axis, angular, ref, springref, stiffness in joints:
                    factor = angular_factor if angular else 1.0
                    joint = result["path_joint_map"][f"/World/{path}"]
                    dof = builder.joint_qd_start[joint] + offsets.get(path, 0)
                    coord = builder.joint_q_start[joint] + offsets.get(path, 0)
                    self.assertAlmostEqual(rest_q[coord], (springref - ref) * factor, places=5)
                    self.assertAlmostEqual(reference[dof], ref * factor, places=5)
                    self.assertAlmostEqual(joint_stiffness[dof], stiffness, places=5)

    @requires("pxr.Usd")
    def test_springref_attribute_parsing(self):
        """Test that 'mjc:springref' attribute is parsed for revolute and prismatic joints."""
        from pxr import Usd

        usd_content = """#usda 1.0
(
    upAxis = "Z"
)

def PhysicsScene "physicsScene"
{
}

def Xform "Articulation" (
    prepend apiSchemas = ["PhysicsArticulationRootAPI"]
)
{
    def Xform "Body0" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI"]
    )
    {
        double3 xformOp:translate = (0, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
        def Cube "Collision0" (
            prepend apiSchemas = ["PhysicsCollisionAPI"]
        )
        {
            double size = 0.2
        }
    }

    def Xform "Body1" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI"]
    )
    {
        double3 xformOp:translate = (1, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
        def Cube "Collision1" (
            prepend apiSchemas = ["PhysicsCollisionAPI"]
        )
        {
            double size = 0.2
        }
    }

    def Xform "Body2" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI"]
    )
    {
        double3 xformOp:translate = (2, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
        def Cube "Collision2" (
            prepend apiSchemas = ["PhysicsCollisionAPI"]
        )
        {
            double size = 0.2
        }
    }

    def PhysicsRevoluteJoint "revolute_joint" (
        prepend apiSchemas = ["PhysicsDriveAPI:angular"]
    )
    {
        rel physics:body0 = </Articulation/Body0>
        rel physics:body1 = </Articulation/Body1>
        float mjc:springref = 30.0
    }

    def PhysicsPrismaticJoint "prismatic_joint"
    {
        token physics:axis = "Z"
        rel physics:body0 = </Articulation/Body1>
        rel physics:body1 = </Articulation/Body2>
        float mjc:springref = 0.25
    }
}
"""
        stage = Usd.Stage.CreateInMemory()
        stage.GetRootLayer().ImportFromString(usd_content)

        builder = newton.ModelBuilder()
        SolverMuJoCo.register_custom_attributes(builder)
        builder.add_usd(stage)
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            model = builder.finalize()

        rest_q = model.joint_rest_q.numpy()
        q_start = model.joint_q_start.numpy()

        revolute_joint_idx = model.joint_label.index("/Articulation/revolute_joint")
        self.assertAlmostEqual(rest_q[q_start[revolute_joint_idx]], np.deg2rad(30.0), places=4)

        prismatic_joint_idx = model.joint_label.index("/Articulation/prismatic_joint")
        self.assertAlmostEqual(rest_q[q_start[prismatic_joint_idx]], 0.25, places=4)

    @requires("pxr.Usd")
    def test_converter_degree_joint_angles_are_converted(self):
        """Convert declared degree refs and springrefs while preserving prismatic lengths.

        Both are native MuJoCo scalar joint coordinates, so ``mjc:compiler:angle = "degree"`` authors them in
        degrees. Prismatic values are lengths and must stay unchanged.
        """
        from pxr import Usd

        usd_content = """#usda 1.0
(
    upAxis = "Z"
)

def PhysicsScene "physicsScene"
{
    uniform token mjc:compiler:angle = "degree"
}

def Xform "Articulation" (
    prepend apiSchemas = ["PhysicsArticulationRootAPI"]
)
{
    def Xform "Body0" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI"]
    )
    {
        double3 xformOp:translate = (0, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
        def Cube "Collision0" (
            prepend apiSchemas = ["PhysicsCollisionAPI"]
        )
        {
            double size = 0.2
        }
    }

    def Xform "Body1" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI"]
    )
    {
        double3 xformOp:translate = (1, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
        def Cube "Collision1" (
            prepend apiSchemas = ["PhysicsCollisionAPI"]
        )
        {
            double size = 0.2
        }
    }

    def Xform "Body2" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI"]
    )
    {
        double3 xformOp:translate = (2, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
        def Cube "Collision2" (
            prepend apiSchemas = ["PhysicsCollisionAPI"]
        )
        {
            double size = 0.2
        }
    }

    def PhysicsRevoluteJoint "revolute_joint"
    {
        token physics:axis = "Y"
        rel physics:body0 = </Articulation/Body0>
        rel physics:body1 = </Articulation/Body1>
        float mjc:ref = 30.0
        float mjc:springref = 45.0
    }

    def PhysicsPrismaticJoint "prismatic_joint"
    {
        token physics:axis = "Z"
        rel physics:body0 = </Articulation/Body1>
        rel physics:body1 = </Articulation/Body2>
        float mjc:ref = 0.5
        float mjc:springref = 0.25
    }
}
"""
        stage = Usd.Stage.CreateInMemory()
        stage.GetRootLayer().ImportFromString(usd_content)

        builder = newton.ModelBuilder()
        SolverMuJoCo.register_custom_attributes(builder)
        builder.add_usd(stage)
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            model = builder.finalize()

        qd_start = model.joint_qd_start.numpy()
        dof_ref = model.mujoco.dof_ref.numpy()
        rest_q = model.joint_rest_q.numpy()
        q_start = model.joint_q_start.numpy()
        revolute_coord = q_start[model.joint_label.index("/Articulation/revolute_joint")]
        prismatic_coord = q_start[model.joint_label.index("/Articulation/prismatic_joint")]

        revolute_dof = qd_start[model.joint_label.index("/Articulation/revolute_joint")]
        prismatic_dof = qd_start[model.joint_label.index("/Articulation/prismatic_joint")]

        for name, value, expected in (
            ("revolute dof_ref", dof_ref[revolute_dof], np.deg2rad(30.0)),
            ("revolute rest_q", rest_q[revolute_coord], np.deg2rad(45.0 - 30.0)),
            ("prismatic dof_ref", dof_ref[prismatic_dof], 0.5),
            ("prismatic rest_q", rest_q[prismatic_coord], 0.25 - 0.5),
        ):
            with self.subTest(name):
                self.assertAlmostEqual(value, expected, places=5)

    @requires("pxr.Usd")
    def test_unbound_collider_uses_default_mu_static(self):
        """A collider without a bound material takes mu_static from the builder defaults like mu (#3560)."""
        from pxr import Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        body = UsdGeom.Xform.Define(stage, "/Body")
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
        collider = UsdGeom.Cube.Define(stage, "/Body/Collider")
        UsdPhysics.CollisionAPI.Apply(collider.GetPrim())

        for mu_static, expected in ((0.9, 0.9), (None, 0.4)):
            with self.subTest(mu_static=mu_static):
                builder = newton.ModelBuilder()
                builder.default_shape_cfg.mu = 0.4
                builder.default_shape_cfg.mu_static = mu_static
                result = builder.add_usd(stage)
                model = builder.finalize(device="cpu")
                shape_idx = result["path_shape_map"]["/Body/Collider"]
                self.assertAlmostEqual(float(model.shape_material_mu.numpy()[shape_idx]), 0.4, places=5)
                self.assertAlmostEqual(float(model.shape_material_mu_static.numpy()[shape_idx]), expected, places=5)

    @requires("pxr.Usd")
    def test_material_parsing(self):
        """Test that material attributes are parsed correctly from USD."""
        from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        # Create a physics material with all relevant properties
        material_path = "/Materials/TestMaterial"
        material = UsdShade.Material.Define(stage, material_path)
        material_prim = material.GetPrim()
        material_prim.ApplyAPI("NewtonMaterialAPI")
        physics_material = UsdPhysics.MaterialAPI.Apply(material_prim)
        physics_material.GetStaticFrictionAttr().Set(0.6)
        physics_material.GetDynamicFrictionAttr().Set(0.5)
        physics_material.GetRestitutionAttr().Set(0.3)
        physics_material.GetDensityAttr().Set(1500.0)
        material_prim.GetAttribute("newton:torsionalFriction").Set(0.15)
        material_prim.GetAttribute("newton:rollingFriction").Set(0.08)

        # Create a free-floating body with a collider (no joints, so no articulation)
        UsdGeom.Xform.Define(stage, "/Articulation")

        body = UsdGeom.Xform.Define(stage, "/Articulation/Body")
        body_prim = body.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(body_prim)

        # Create a collider and bind the material
        collider = UsdGeom.Cube.Define(stage, "/Articulation/Body/Collider")
        collider_prim = collider.GetPrim()
        UsdPhysics.CollisionAPI.Apply(collider_prim)
        binding_api = UsdShade.MaterialBindingAPI.Apply(collider_prim)
        binding_api.Bind(material, "physics")

        # Import the USD
        builder = newton.ModelBuilder()
        result = builder.add_usd(stage)
        model = builder.finalize()

        # Verify the material properties were parsed correctly
        shape_idx = result["path_shape_map"]["/Articulation/Body/Collider"]

        # Check friction (mu is dynamicFriction)
        self.assertAlmostEqual(model.shape_material_mu.numpy()[shape_idx], 0.5, places=4)
        # staticFriction above dynamicFriction is kept as the static coefficient
        self.assertAlmostEqual(model.shape_material_mu_static.numpy()[shape_idx], 0.6, places=4)

        # Check restitution
        self.assertAlmostEqual(model.shape_material_restitution.numpy()[shape_idx], 0.3, places=4)

        # Check torsional friction
        torsional = model.shape_material_mu_torsional.numpy()[shape_idx]
        self.assertAlmostEqual(torsional, 0.15, places=4)

        # Check rolling friction
        rolling = model.shape_material_mu_rolling.numpy()[shape_idx]
        self.assertAlmostEqual(rolling, 0.08, places=4)

    @requires("pxr.Usd")
    def test_shape_friction_mode_parsing(self):
        """Select the shape friction mode from authored MuJoCo, PhysX, and Newton attributes."""
        from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

        from newton._src.usd.schemas import (  # noqa: PLC0415
            SchemaResolverMjc,
            SchemaResolverNewton,
            SchemaResolverPhysx,
        )

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        def define_material(name, attributes):
            material = UsdShade.Material.Define(stage, f"/Materials/{name}")
            UsdPhysics.MaterialAPI.Apply(material.GetPrim())
            material.GetPrim().ApplyAPI("NewtonMaterialAPI")
            for attribute, value in attributes.items():
                material.GetPrim().CreateAttribute(attribute, Sdf.ValueTypeNames.Float).Set(value)
            return material

        materials = {
            "torsional": define_material("Torsional", {"newton:torsionalFriction": 0.02}),
            "rolling": define_material("Rolling", {"newton:rollingFriction": 0.01}),
            "both": define_material("Both", {"newton:torsionalFriction": 0.02, "newton:rollingFriction": 0.01}),
        }
        mode = newton.ShapeFrictionMode
        cases = {
            "Default": ({}, None, mode.SLIDING),
            "MjcFrictionless": ({"mjc:condim": 1}, None, mode.NONE),
            "MjcRolling": ({"mjc:condim": 6}, None, mode.SLIDING_TORSIONAL_ROLLING),
            "PhysxPatchRadius": ({"physxCollision:minTorsionalPatchRadius": 0.01}, None, mode.SLIDING_TORSIONAL),
            "NewtonTorsional": ({}, "torsional", mode.SLIDING_TORSIONAL),
            "NewtonRolling": ({}, "rolling", mode.SLIDING_ROLLING),
            "NewtonBoth": ({}, "both", mode.SLIDING_TORSIONAL_ROLLING),
            "PhysxPatchRadiusRolling": (
                {"physxCollision:minTorsionalPatchRadius": 0.01},
                "rolling",
                mode.SLIDING_TORSIONAL_ROLLING,
            ),
            "MjcColliderKeepsCondim": ({"mjc:condim": 4}, "rolling", mode.SLIDING_TORSIONAL),
            "MjcColliderIgnoresPhysxRadius": (
                {"mjc:condim": 3, "physxCollision:minTorsionalPatchRadius": 0.01},
                None,
                mode.SLIDING,
            ),
            "MaterialRaisesMode": ({"mjc:condim": 1}, "torsional", mode.SLIDING_TORSIONAL),
        }
        for i, (name, (attributes, material, _expected)) in enumerate(cases.items()):
            body = UsdGeom.Xform.Define(stage, f"/World/{name}")
            body.AddTranslateOp().Set((float(i), 0.0, 0.0))
            UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
            collider = UsdGeom.Cube.Define(stage, f"/World/{name}/Collider")
            UsdPhysics.CollisionAPI.Apply(collider.GetPrim())
            for attribute, value in attributes.items():
                value_type = Sdf.ValueTypeNames.Int if isinstance(value, int) else Sdf.ValueTypeNames.Float
                collider.GetPrim().CreateAttribute(attribute, value_type).Set(value)
            if name.startswith("MjcCollider"):
                collider.GetPrim().AddAppliedSchema("MjcCollisionAPI")
            if material is not None:
                UsdShade.MaterialBindingAPI.Apply(collider.GetPrim()).Bind(materials[material], "physics")

        builder = newton.ModelBuilder()
        result = builder.add_usd(
            stage, schema_resolvers=[SchemaResolverNewton(), SchemaResolverMjc(), SchemaResolverPhysx()]
        )
        model = builder.finalize()

        friction_mode = model.shape_material_friction_mode.numpy()
        for name, (_attributes, _material, expected) in cases.items():
            with self.subTest(name):
                shape = result["path_shape_map"][f"/World/{name}/Collider"]
                self.assertEqual(friction_mode[shape], expected)

        # The PhysX patch radius r sets the torsional coefficient to mu * r, also next to an authored rolling one
        for name in ("PhysxPatchRadius", "PhysxPatchRadiusRolling"):
            shape = result["path_shape_map"][f"/World/{name}/Collider"]
            self.assertAlmostEqual(
                float(model.shape_material_mu_torsional.numpy()[shape]),
                0.01 * float(model.shape_material_mu.numpy()[shape]),
                places=6,
            )

    @requires("pxr.Usd")
    def test_bound_material_supplies_the_friction_pair(self):
        """A bound material sets mu and mu_static together: staticFriction counts only above dynamicFriction,
        an unauthored one (UsdPhysics default 0) does not fall back to the builder default mu_static, and an
        authored one below the dynamic coefficient is dropped with one warning (#3560)."""
        from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

        cases = (
            # (authored staticFriction, builder default mu_static, expected mu_static, warns)
            (0.6, None, 0.6, False),
            (0.5, None, 0.5, False),
            (None, 0.9, 0.5, False),
            (0.3, 0.9, 0.5, True),
        )
        for static_friction, default_mu_static, expected, warns in cases:
            with self.subTest(static_friction=static_friction, default_mu_static=default_mu_static):
                stage = Usd.Stage.CreateInMemory()
                UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
                material = UsdShade.Material.Define(stage, "/Materials/Rubber")
                physics_material = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
                physics_material.GetDynamicFrictionAttr().Set(0.5)
                if static_friction is not None:
                    physics_material.GetStaticFrictionAttr().Set(static_friction)
                body = UsdGeom.Xform.Define(stage, "/Body")
                UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
                collider = UsdGeom.Cube.Define(stage, "/Body/Collider")
                UsdPhysics.CollisionAPI.Apply(collider.GetPrim())
                UsdShade.MaterialBindingAPI.Apply(collider.GetPrim()).Bind(material, materialPurpose="physics")

                builder = newton.ModelBuilder()
                builder.default_shape_cfg.mu = 0.4
                builder.default_shape_cfg.mu_static = default_mu_static
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    result = builder.add_usd(stage)
                model = builder.finalize(device="cpu")

                shape_idx = result["path_shape_map"]["/Body/Collider"]
                self.assertAlmostEqual(float(model.shape_material_mu.numpy()[shape_idx]), 0.5, places=5)
                self.assertAlmostEqual(float(model.shape_material_mu_static.numpy()[shape_idx]), expected, places=5)
                dropped = [w for w in caught if "staticFriction below" in str(w.message)]
                self.assertEqual(len(dropped), 1 if warns else 0)

    @requires("pxr.Usd")
    def test_visual_mesh_material_subsets_create_separate_visual_shapes(self):
        """Test that visual mesh material subsets import as separate colored shapes."""
        from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        body = UsdGeom.Xform.Define(stage, "/Body")
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())

        mesh = UsdGeom.Mesh.Define(stage, "/Body/VisualMesh")
        mesh.CreatePointsAttr().Set(
            [
                (-0.5, -0.5, 0.0),
                (0.5, -0.5, 0.0),
                (0.5, 0.5, 0.0),
                (-0.5, 0.5, 0.0),
            ]
        )
        mesh.CreateFaceVertexCountsAttr().Set([3, 3])
        mesh.CreateFaceVertexIndicesAttr().Set([0, 1, 2, 0, 2, 3])
        st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
        st.Set([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])

        grey_material = UsdShade.Material.Define(stage, "/Materials/Grey")
        grey_shader = UsdShade.Shader.Define(stage, "/Materials/Grey/PreviewSurface")
        grey_shader.CreateIdAttr("UsdPreviewSurface")
        grey_shader.CreateInput("baseColor", Sdf.ValueTypeNames.Color3f).Set((0.5, 0.5, 0.5))
        grey_material.CreateSurfaceOutput().ConnectToSource(grey_shader.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(grey_material)

        red_material = UsdShade.Material.Define(stage, "/Materials/Red")
        red_shader = UsdShade.Shader.Define(stage, "/Materials/Red/PreviewSurface")
        red_shader.CreateIdAttr("UsdPreviewSurface")
        red_shader.CreateInput("baseColor", Sdf.ValueTypeNames.Color3f).Set((1.0, 0.0, 0.0))
        red_material.CreateSurfaceOutput().ConnectToSource(red_shader.ConnectableAPI(), "surface")

        blue_material = UsdShade.Material.Define(stage, "/Materials/Blue")
        blue_shader = UsdShade.Shader.Define(stage, "/Materials/Blue/PreviewSurface")
        blue_shader.CreateIdAttr("UsdPreviewSurface")
        blue_texture = UsdShade.Shader.Define(stage, "/Materials/Blue/DiffuseTexture")
        blue_texture.CreateIdAttr("UsdUVTexture")
        blue_texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("blue.png"))
        blue_texture.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        blue_shader.CreateInput("baseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
            blue_texture.ConnectableAPI(), "rgb"
        )
        blue_material.CreateSurfaceOutput().ConnectToSource(blue_shader.ConnectableAPI(), "surface")

        red_subset = UsdGeom.Subset.Define(stage, "/Body/VisualMesh/red")
        red_subset.CreateElementTypeAttr().Set(UsdGeom.Tokens.face)
        red_subset.CreateFamilyNameAttr().Set("materialBind")
        red_subset.CreateIndicesAttr().Set(Vt.IntArray([0]))
        UsdShade.MaterialBindingAPI.Apply(red_subset.GetPrim()).Bind(red_material)

        blue_subset = UsdGeom.Subset.Define(stage, "/Body/VisualMesh/blue")
        blue_subset.CreateElementTypeAttr().Set(UsdGeom.Tokens.face)
        blue_subset.CreateFamilyNameAttr().Set("materialBind")
        blue_subset.CreateIndicesAttr().Set(Vt.IntArray([1]))
        UsdShade.MaterialBindingAPI.Apply(blue_subset.GetPrim()).Bind(blue_material)

        builder = newton.ModelBuilder()
        result = builder.add_usd(stage)

        self.assertIn("/Body/VisualMesh/red", result["path_shape_map"])
        self.assertIn("/Body/VisualMesh/blue", result["path_shape_map"])

        red_shape = result["path_shape_map"]["/Body/VisualMesh/red"]
        blue_shape = result["path_shape_map"]["/Body/VisualMesh/blue"]

        self.assertEqual(builder.shape_count, 2)
        self.assertEqual(builder.shape_label[red_shape], "/Body/VisualMesh/red")
        self.assertEqual(builder.shape_label[blue_shape], "/Body/VisualMesh/blue")

        red_mesh = builder.shape_source[red_shape]
        blue_mesh = builder.shape_source[blue_shape]
        self.assertEqual(len(red_mesh.indices), 3)
        self.assertEqual(len(blue_mesh.indices), 3)
        np.testing.assert_allclose(np.array(red_mesh.color), np.array([1.0, 0.0, 0.0]), atol=1e-6, rtol=1e-6)
        self.assertIsNotNone(blue_mesh.uvs)
        self.assertEqual(blue_mesh.texture, "blue.png")
        np.testing.assert_allclose(np.array(blue_mesh.color), np.array([1.0, 1.0, 1.0]), atol=1e-6, rtol=1e-6)

    @requires("pxr.Usd")
    def test_visual_mesh_generates_sharp_normals(self):
        """Resolve non-smoothing USD visuals to ordinary per-vertex normals."""
        from pxr import Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        body = UsdGeom.Xform.Define(stage, "/Body")
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
        mesh = UsdGeom.Mesh.Define(stage, "/Body/VisualMesh")
        mesh.CreatePointsAttr().Set([(-0.5, -0.5, 0.0), (0.5, -0.5, 0.0), (0.5, 0.5, 0.0)])
        mesh.CreateFaceVertexCountsAttr().Set([3])
        mesh.CreateFaceVertexIndicesAttr().Set([0, 1, 2])
        mesh.CreateSubdivisionSchemeAttr().Set(UsdGeom.Tokens.bilinear)

        builder = newton.ModelBuilder()
        result = builder.add_usd(stage)

        shape = result["path_shape_map"]["/Body/VisualMesh"]
        np.testing.assert_allclose(builder.shape_source[shape].normals, [(0, 0, 1)] * 3)

    @requires("pxr.Usd")
    def test_visual_polygon_mesh_preserves_authored_normals(self):
        """Preserve authored normals on imported polygonal visual meshes."""
        from pxr import Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        body = UsdGeom.Xform.Define(stage, "/Body")
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
        mesh = UsdGeom.Mesh.Define(stage, "/Body/VisualMesh")
        mesh.CreatePointsAttr().Set([(-0.5, -0.5, 0.0), (0.5, -0.5, 0.0), (0.5, 0.5, 0.0)])
        mesh.CreateFaceVertexCountsAttr().Set([3])
        mesh.CreateFaceVertexIndicesAttr().Set([0, 1, 2])
        mesh.CreateSubdivisionSchemeAttr().Set(UsdGeom.Tokens.none)
        mesh.CreateNormalsAttr().Set([(0.0, 1.0, 0.0)] * 3)
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)

        builder = newton.ModelBuilder()
        with mock.patch.object(usd_utils, "get_mesh", wraps=usd_utils.get_mesh) as get_mesh:
            result = builder.add_usd(stage)

        shape = result["path_shape_map"]["/Body/VisualMesh"]
        visual_mesh = builder.shape_source[shape]
        self.assertEqual(get_mesh.call_count, 1)
        np.testing.assert_allclose(visual_mesh.normals, np.array([(0.0, 1.0, 0.0)] * 3), atol=1e-6, rtol=1e-6)

    @requires("pxr.Usd", "PIL")
    def test_visual_mesh_material_subset_with_loaded_texture_array(self):
        """Import a material-subset mesh whose subset texture decodes to an image array.

        Regression test: a subset texture that resolves to a decoded image (a
        linear-encoded texture that exists on disk) must be tested with
        ``is not None`` rather than truthiness, which raises ``ValueError`` on a
        multi-element array.
        """
        from PIL import Image
        from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

        with tempfile.TemporaryDirectory() as tmpdir:
            texture_path = os.path.join(tmpdir, "tex.png")
            Image.fromarray(np.full((4, 4, 4), (10, 20, 30, 255), dtype=np.uint8)).save(texture_path)

            stage = Usd.Stage.CreateInMemory()
            UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
            UsdGeom.SetStageMetersPerUnit(stage, 1.0)
            UsdPhysics.Scene.Define(stage, "/physicsScene")

            body = UsdGeom.Xform.Define(stage, "/Body")
            UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())

            mesh = UsdGeom.Mesh.Define(stage, "/Body/VisualMesh")
            mesh.CreatePointsAttr().Set([(-0.5, -0.5, 0.0), (0.5, -0.5, 0.0), (0.5, 0.5, 0.0), (-0.5, 0.5, 0.0)])
            mesh.CreateFaceVertexCountsAttr().Set([3, 3])
            mesh.CreateFaceVertexIndicesAttr().Set([0, 1, 2, 0, 2, 3])
            st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
                "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex
            )
            st.Set([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])

            red_material = UsdShade.Material.Define(stage, "/Materials/Red")
            red_shader = UsdShade.Shader.Define(stage, "/Materials/Red/PreviewSurface")
            red_shader.CreateIdAttr("UsdPreviewSurface")
            red_shader.CreateInput("baseColor", Sdf.ValueTypeNames.Color3f).Set((1.0, 0.0, 0.0))
            red_material.CreateSurfaceOutput().ConnectToSource(red_shader.ConnectableAPI(), "surface")

            # A linear ("raw") texture that exists on disk decodes to a numpy array.
            tex_material = UsdShade.Material.Define(stage, "/Materials/Tex")
            tex_shader = UsdShade.Shader.Define(stage, "/Materials/Tex/PreviewSurface")
            tex_shader.CreateIdAttr("UsdPreviewSurface")
            albedo = UsdShade.Shader.Define(stage, "/Materials/Tex/Albedo")
            albedo.CreateIdAttr("UsdUVTexture")
            albedo.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(texture_path))
            albedo.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
            albedo.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
            tex_shader.CreateInput("baseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
                albedo.ConnectableAPI(), "rgb"
            )
            tex_material.CreateSurfaceOutput().ConnectToSource(tex_shader.ConnectableAPI(), "surface")

            red_subset = UsdGeom.Subset.Define(stage, "/Body/VisualMesh/red")
            red_subset.CreateElementTypeAttr().Set(UsdGeom.Tokens.face)
            red_subset.CreateFamilyNameAttr().Set("materialBind")
            red_subset.CreateIndicesAttr().Set(Vt.IntArray([0]))
            UsdShade.MaterialBindingAPI.Apply(red_subset.GetPrim()).Bind(red_material)

            tex_subset = UsdGeom.Subset.Define(stage, "/Body/VisualMesh/tex")
            tex_subset.CreateElementTypeAttr().Set(UsdGeom.Tokens.face)
            tex_subset.CreateFamilyNameAttr().Set("materialBind")
            tex_subset.CreateIndicesAttr().Set(Vt.IntArray([1]))
            UsdShade.MaterialBindingAPI.Apply(tex_subset.GetPrim()).Bind(tex_material)

            builder = newton.ModelBuilder()
            result = builder.add_usd(stage)

        self.assertIn("/Body/VisualMesh/tex", result["path_shape_map"])
        tex_mesh = builder.shape_source[result["path_shape_map"]["/Body/VisualMesh/tex"]]
        self.assertIsInstance(tex_mesh.texture, np.ndarray)
        self.assertEqual(np.asarray(tex_mesh.texture).shape[-1], 4)

    @requires("pxr.Usd")
    def test_textured_visual_mesh_uses_white_base_color(self):
        """A textured full mesh with no scalar color imports with a white base color.

        Regression test: the renderer tints textures by the shape's base color, so
        a textured mesh must default to white ``(1, 1, 1)``; otherwise the default
        per-shape palette color stains the texture. Mirrors the material-subset
        behavior for the non-subset mesh path.
        """
        from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        body = UsdGeom.Xform.Define(stage, "/Body")
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())

        mesh = UsdGeom.Mesh.Define(stage, "/Body/VisualMesh")
        mesh.CreatePointsAttr().Set([(-0.5, -0.5, 0.0), (0.5, -0.5, 0.0), (0.5, 0.5, 0.0), (-0.5, 0.5, 0.0)])
        mesh.CreateFaceVertexCountsAttr().Set([3, 3])
        mesh.CreateFaceVertexIndicesAttr().Set([0, 1, 2, 0, 2, 3])
        st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
        st.Set([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])

        material = UsdShade.Material.Define(stage, "/Materials/Tex")
        shader = UsdShade.Shader.Define(stage, "/Materials/Tex/PreviewSurface")
        shader.CreateIdAttr("UsdPreviewSurface")
        albedo = UsdShade.Shader.Define(stage, "/Materials/Tex/Albedo")
        albedo.CreateIdAttr("UsdUVTexture")
        albedo.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("albedo.png"))
        albedo.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        albedo.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(albedo.ConnectableAPI(), "rgb")
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)

        builder = newton.ModelBuilder()
        result = builder.add_usd(stage)

        shape = result["path_shape_map"]["/Body/VisualMesh"]
        src = builder.shape_source[shape]
        self.assertIsNotNone(src.texture)
        np.testing.assert_allclose(np.array(src.color), np.array([1.0, 1.0, 1.0]))
        # The viewer reads shape_color, and ModelBuilder prefers it over src.color, so the
        # white has to survive there too or the shader multiplies it into every texel.
        np.testing.assert_allclose(np.array(builder.shape_color[shape]), np.array([1.0, 1.0, 1.0]))

    @staticmethod
    def _build_uvless_textured_visual_mesh_stage(*, material_subset: bool):
        """Build a textured visual mesh without authored UVs."""
        from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        body = UsdGeom.Xform.Define(stage, "/Body")
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())

        mesh = UsdGeom.Mesh.Define(stage, "/Body/VisualMesh")
        mesh.CreatePointsAttr().Set([(-0.5, -0.5, 0.0), (0.5, -0.5, 0.0), (0.5, 0.5, 0.0), (-0.5, 0.5, 0.0)])
        mesh.CreateFaceVertexCountsAttr().Set([3, 3])
        mesh.CreateFaceVertexIndicesAttr().Set([0, 1, 2, 0, 2, 3])

        material = UsdShade.Material.Define(stage, "/Materials/Textured")
        material.CreateInput("base_color", Sdf.ValueTypeNames.Color3f).Set((0.25, 0.5, 0.75))
        shader = UsdShade.Shader.Define(stage, "/Materials/Textured/PreviewSurface")
        shader.CreateIdAttr("UsdPreviewSurface")
        albedo = UsdShade.Shader.Define(stage, "/Materials/Textured/Albedo")
        albedo.CreateIdAttr("UsdUVTexture")
        albedo.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("albedo.png"))
        albedo.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(albedo.ConnectableAPI(), "rgb")
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")

        if material_subset:
            subset = UsdGeom.Subset.Define(stage, "/Body/VisualMesh/textured")
            subset.CreateElementTypeAttr().Set(UsdGeom.Tokens.face)
            subset.CreateFamilyNameAttr().Set("materialBind")
            subset.CreateIndicesAttr().Set(Vt.IntArray([0, 1]))
            UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(material)
            shape_path = "/Body/VisualMesh/textured"
        else:
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
            shape_path = "/Body/VisualMesh"

        return stage, shape_path

    @requires("pxr.Usd", "PIL")
    def test_horizontal_udim_texture(self):
        """Pack the referenced layer's tiles and compose the atlas transform for both mesh import paths."""
        from PIL import Image
        from pxr import Sdf, Usd, UsdGeom, UsdShade

        stage, shape_path = self._build_uvless_textured_visual_mesh_stage(material_subset=False)
        mesh = UsdGeom.Mesh.Get(stage, shape_path)
        coords = [(0, 0), (1, 0), (1, 1), (0, 1)]
        UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex).Set(
            coords
        )
        albedo = UsdShade.Shader.Get(stage, "/Materials/Textured/Albedo")
        albedo.GetInput("file").Set(Sdf.AssetPath("albedo.<UDIM>.png"))
        albedo.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
        transform = UsdShade.Shader.Define(stage, "/Materials/Textured/Transform")
        transform.CreateIdAttr("UsdTransform2d")
        transform.CreateInput("scale", Sdf.ValueTypeNames.Float2).Set((0.5, 2))
        transform.CreateInput("rotation", Sdf.ValueTypeNames.Float).Set(90)
        transform.CreateInput("translation", Sdf.ValueTypeNames.Float2).Set((3, 0.25))
        albedo.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
            transform.CreateOutput("result", Sdf.ValueTypeNames.Float2)
        )
        layer = stage.GetRootLayer()
        Sdf.CopySpec(layer, mesh.GetPath(), layer, "/Body/Other")
        other = UsdGeom.Mesh.Get(stage, "/Body/Other")
        UsdGeom.PrimvarsAPI(other).GetPrimvar("st").Set([(0, 0.5), (1, 0.5), (1, 1), (0, 1)])

        with tempfile.TemporaryDirectory() as directory:
            source = os.path.join(directory, "source")
            os.mkdir(source)
            stage.GetRootLayer().Export(os.path.join(source, "mesh.usda"))
            for tile, red in ((1002, 0), (1003, 128)):
                Image.new("RGBA", (4, 2), (red, 0, 255, 127)).save(os.path.join(source, f"albedo.{tile}.png"))
            composed = Usd.Stage.CreateNew(os.path.join(directory, "scene.usda"))
            composed.GetRootLayer().subLayerPaths.append("source/mesh.usda")
            composed.GetAttributeAtPath(albedo.GetInput("file").GetAttr().GetPath()).SetDocumentation(
                "Metadata override"
            )
            builder = newton.ModelBuilder()
            result = builder.add_usd(composed)
            full = builder.shape_source[result["path_shape_map"][shape_path]]
            self.assertIs(full.texture, builder.shape_source[result["path_shape_map"]["/Body/Other"]].texture)
            # Mesh approximation copies meshes; the read-only atlas must stay shared.
            self.assertIs(full.copy().texture, full.texture)
            prim = composed.GetPrimAtPath(shape_path)
            material_color = color_linear_to_srgb((0.25, 0.5, 0.75))
            # get_mesh() chooses the tiles from the material's UVs even when it does not return them, and
            # keeps the material's color instead of the importer's white display color.
            for imported, expected_uvs, expected_color in (
                (full, coords, (1.0, 1.0, 1.0)),
                (usd.get_mesh(prim, load_uvs=True), coords, material_color),
                (usd.get_mesh(prim), None, material_color),
            ):
                self.assertIsInstance(imported.texture, np.ndarray)
                self.assertEqual(imported.texture.shape, (2, 8, 4))
                np.testing.assert_array_equal(imported.texture[0, [1, 5]], [[0, 0, 255, 127], [188, 0, 255, 127]])
                np.testing.assert_allclose(imported.texture_transform, ((0, -1, 1), (0.5, 0, 0.25)), atol=1e-7)
                if expected_uvs is None:
                    self.assertIsNone(imported.uvs)
                else:
                    np.testing.assert_allclose(imported.uvs, expected_uvs)
                np.testing.assert_allclose(imported.color, expected_color, rtol=1e-6)

            # UVs just inside a tile's right edge select that tile, and small outer overshoot is admitted.
            Image.new("RGBA", (2, 2), (255, 0, 0, 255)).save(os.path.join(source, "edge.1001.png"))
            edge = _UdimTexture(os.path.join(source, "edge.<UDIM>.png"), ColorSpace.SRGB)
            for edge_uvs in ([(0.99992, 0), (0.99994, 0), (0.99994, 1)], [(-1e-5, 0), (1, 0), (1, 1)]):
                triangle = newton.Mesh(
                    np.eye(3, dtype=np.float32), np.array([0, 1, 2]), uvs=np.array(edge_uvs), compute_inertia=False
                )
                self.assertEqual(edge.apply_to([triangle]), {id(triangle)}, edge_uvs)

            os.remove(os.path.join(source, "albedo.1003.png"))
            with self.assertLogs("newton", level="WARNING") as logs:
                builder = newton.ModelBuilder()
                result = builder.add_usd(composed)
            self.assertTrue(any("albedo.1003.png" in line for line in logs.output))
            skipped = result["path_shape_map"][shape_path]
            other = result["path_shape_map"]["/Body/Other"]
            self.assertIsNone(builder.shape_source[skipped].texture)
            np.testing.assert_array_equal(builder.shape_source[other].texture[0, 0], (0, 0, 255, 127))
            # Shapes take their color from the atlas pass: the material's base color without the texture,
            # white with it.
            np.testing.assert_allclose(builder.shape_color[skipped], color_linear_to_srgb((0.25, 0.5, 0.75)), rtol=1e-6)
            np.testing.assert_allclose(builder.shape_color[other], (1.0, 1.0, 1.0))

    @requires("pxr.Usd", "PIL")
    def test_horizontal_udim_http_subset(self):
        """Load numbered HTTP tiles for a material subset and bound the resulting atlas size."""
        from PIL import Image
        from pxr import Sdf, UsdGeom, UsdShade

        stage, shape_path = self._build_uvless_textured_visual_mesh_stage(material_subset=True)
        mesh = UsdGeom.Mesh.Get(stage, "/Body/VisualMesh")
        uv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
        uv.Set([(0, 0), (2, 0), (2, 1), (0, 1)])
        with tempfile.TemporaryDirectory() as directory:
            for tile, color in ((1001, "red"), (1002, "blue")):
                Image.new("RGB", (2050, 4), color).save(os.path.join(directory, f"tile.{tile}.png"))
            handler = partial(SimpleHTTPRequestHandler, directory=directory)
            with HTTPServer(("127.0.0.1", 0), handler) as server:
                albedo = UsdShade.Shader.Get(stage, "/Materials/Textured/Albedo")
                albedo.GetInput("file").Set(Sdf.AssetPath(f"http://127.0.0.1:{server.server_port}/tile.<UDIM>.png"))
                thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
                thread.start()
                try:
                    builder = newton.ModelBuilder()
                    result = builder.add_usd(stage)
                finally:
                    server.shutdown()
                    thread.join()
        imported = builder.shape_source[result["path_shape_map"][shape_path]]
        self.assertEqual(imported.texture.shape[1], 4096)
        np.testing.assert_array_equal(imported.texture[0, [0, 4095]], [[255, 0, 0, 255], [0, 0, 255, 255]])
        np.testing.assert_allclose(imported.texture_transform, ((0.5, 0, 0), (0, 1, 0)))

        uv.Set([(0, 0), (2, 0), (2, 2), (0, 2)])
        with self.assertLogs("newton", level="WARNING") as logs:
            builder = newton.ModelBuilder()
            result = builder.add_usd(stage)
        self.assertTrue(any("1001-1010" in line for line in logs.output))
        self.assertIsNone(builder.shape_source[result["path_shape_map"][shape_path]].texture)

    @requires("pxr.Usd")
    def test_uvless_textured_visual_mesh_disables_uv_sampling(self):
        """Verify a full visual mesh retains its texture when UVs are unavailable."""
        stage, shape_path = self._build_uvless_textured_visual_mesh_stage(material_subset=False)
        builder = newton.ModelBuilder()

        with self.assertLogs("newton", level=logging.DEBUG) as log_ctx:
            result = builder.add_usd(stage)

        mesh = builder.shape_source[result["path_shape_map"][shape_path]]
        self.assertIsNotNone(mesh.texture)
        self.assertIsNone(mesh.uvs)
        np.testing.assert_allclose(np.asarray(mesh.color), np.ones(3))
        self.assertEqual(
            {r.levelno for r in log_ctx.records if "texture sampling is disabled" in r.getMessage()}, {logging.DEBUG}
        )

    @requires("pxr.Usd")
    def test_uvless_textured_visual_mesh_subset_disables_uv_sampling(self):
        """Verify a material subset retains its texture when UVs are unavailable."""
        stage, shape_path = self._build_uvless_textured_visual_mesh_stage(material_subset=True)
        builder = newton.ModelBuilder()

        with self.assertLogs("newton", level=logging.DEBUG) as log_ctx:
            result = builder.add_usd(stage)

        mesh = builder.shape_source[result["path_shape_map"][shape_path]]
        self.assertIsNotNone(mesh.texture)
        self.assertIsNone(mesh.uvs)
        np.testing.assert_allclose(np.asarray(mesh.color), np.ones(3))
        self.assertEqual(
            {r.levelno for r in log_ctx.records if "texture sampling is disabled" in r.getMessage()}, {logging.DEBUG}
        )

    def _build_custom_shader_mesh_stage(self, *, with_diffuse: bool):
        """Build a stage whose mesh binds a non-UsdPreviewSurface shader with map inputs.

        The surface shader always wires a single-channel roughness map (a scalar
        data map that must not be treated as the base color) and optionally a
        multi-channel diffuse color map. Exercises the fallback texture search in
        ``_extract_shader_properties``, which selects the base-color texture by
        the connected ``UsdUVTexture`` output type *and* a base-color input name.
        """
        from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        body = UsdGeom.Xform.Define(stage, "/Body")
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())

        mesh = UsdGeom.Mesh.Define(stage, "/Body/VisualMesh")
        mesh.CreatePointsAttr().Set([(-0.5, -0.5, 0.0), (0.5, -0.5, 0.0), (0.5, 0.5, 0.0), (-0.5, 0.5, 0.0)])
        mesh.CreateFaceVertexCountsAttr().Set([3, 3])
        mesh.CreateFaceVertexIndicesAttr().Set([0, 1, 2, 0, 2, 3])
        st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
        st.Set([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])

        material = UsdShade.Material.Define(stage, "/M")
        surface = UsdShade.Shader.Define(stage, "/M/Surface")
        surface.CreateIdAttr("MyCustomShader")  # not UsdPreviewSurface -> hits the fallback

        def _uv_texture(name, asset):
            tex = UsdShade.Shader.Define(stage, f"/M/{name}")
            tex.CreateIdAttr("UsdUVTexture")
            tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(asset))
            tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
            tex.CreateOutput("r", Sdf.ValueTypeNames.Float)
            return tex

        # Scalar data map: consumed from the single-channel ``r`` output.
        roughness_tex = _uv_texture("RoughTex", "roughness.png")
        surface.CreateInput("roughness", Sdf.ValueTypeNames.Float).ConnectToSource(roughness_tex.ConnectableAPI(), "r")

        if with_diffuse:
            # Color map: consumed from the multi-channel ``rgb`` output.
            diffuse_tex = _uv_texture("DiffuseTex", "diffuse.png")
            surface.CreateInput("diffuse_color_constant", Sdf.ValueTypeNames.Color3f).ConnectToSource(
                diffuse_tex.ConnectableAPI(), "rgb"
            )

        material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
        return stage

    @requires("pxr.Usd")
    def test_fallback_texture_ignores_scalar_data_maps(self):
        """A shader wiring only a single-channel data map imports no base-color texture.

        Regression test: the fallback texture search must not mistake a scalar data
        map (here a roughness map consumed from the ``r`` output) for the diffuse
        texture. Selection is by the connected ``UsdUVTexture`` output type.
        """
        stage = self._build_custom_shader_mesh_stage(with_diffuse=False)
        builder = newton.ModelBuilder()
        result = builder.add_usd(stage)
        src = builder.shape_source[result["path_shape_map"]["/Body/VisualMesh"]]
        self.assertIsNone(src.texture)

    @requires("pxr.Usd")
    def test_fallback_texture_prefers_color_output(self):
        """The fallback texture search selects the color (``rgb``) map over a scalar data map."""
        stage = self._build_custom_shader_mesh_stage(with_diffuse=True)
        builder = newton.ModelBuilder()
        result = builder.add_usd(stage)
        src = builder.shape_source[result["path_shape_map"]["/Body/VisualMesh"]]
        self.assertIsInstance(src.texture, str)
        self.assertTrue(src.texture.endswith("diffuse.png"), src.texture)

    @requires("pxr.Usd")
    def test_fallback_texture_ignores_connected_normal_map(self):
        """A normal map connected via the ``rgb`` output must not be read as the base color.

        Regression test: a normal map is conventionally wired as
        ``UsdUVTexture.outputs:rgb -> shader.inputs:normal`` — a 3-channel
        connection identical in shape to a diffuse map. Output-channel count
        alone can't distinguish them, so a non-color input name must exclude it.
        """
        from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        body = UsdGeom.Xform.Define(stage, "/Body")
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())

        mesh = UsdGeom.Mesh.Define(stage, "/Body/VisualMesh")
        mesh.CreatePointsAttr().Set([(-0.5, -0.5, 0.0), (0.5, -0.5, 0.0), (0.5, 0.5, 0.0), (-0.5, 0.5, 0.0)])
        mesh.CreateFaceVertexCountsAttr().Set([3, 3])
        mesh.CreateFaceVertexIndicesAttr().Set([0, 1, 2, 0, 2, 3])
        # UVs present so that any selected texture would actually attach — the
        # normal map must still be rejected on its own merits, not for lack of UVs.
        st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
        st.Set([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])

        material = UsdShade.Material.Define(stage, "/M")
        surface = UsdShade.Shader.Define(stage, "/M/Surface")
        surface.CreateIdAttr("MyCustomShader")  # not UsdPreviewSurface -> hits the fallback

        normal_tex = UsdShade.Shader.Define(stage, "/M/NormalTex")
        normal_tex.CreateIdAttr("UsdUVTexture")
        normal_tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("normal.png"))
        normal_tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        surface.CreateInput("normal", Sdf.ValueTypeNames.Float3).ConnectToSource(normal_tex.ConnectableAPI(), "rgb")

        material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)

        builder = newton.ModelBuilder()
        result = builder.add_usd(stage)
        src = builder.shape_source[result["path_shape_map"]["/Body/VisualMesh"]]
        self.assertIsNone(src.texture)

    def _build_mdl_shader_mesh_stage(self, texture_inputs: dict):
        """Build a stage whose mesh binds an MDL-style shader with direct asset parameters.

        MDL materials wire textures as direct asset inputs (e.g. ``diffuse_texture``)
        rather than connected ``UsdUVTexture`` nodes, so the base-color parameter can
        only be recognized by name. ``texture_inputs`` maps input name -> asset path.
        """
        from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        body = UsdGeom.Xform.Define(stage, "/Body")
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())

        mesh = UsdGeom.Mesh.Define(stage, "/Body/VisualMesh")
        mesh.CreatePointsAttr().Set([(-0.5, -0.5, 0.0), (0.5, -0.5, 0.0), (0.5, 0.5, 0.0), (-0.5, 0.5, 0.0)])
        mesh.CreateFaceVertexCountsAttr().Set([3, 3])
        mesh.CreateFaceVertexIndicesAttr().Set([0, 1, 2, 0, 2, 3])
        st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
        st.Set([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])

        material = UsdShade.Material.Define(stage, "/M")
        shader = UsdShade.Shader.Define(stage, "/M/Mdl")
        shader.SetSourceAsset(Sdf.AssetPath("OmniPBR.mdl"), "mdl")
        shader.SetSourceAssetSubIdentifier("OmniPBR", "mdl")
        for name, asset in texture_inputs.items():
            shader.CreateInput(name, Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(asset))
        material.CreateOutput("mdl:surface", Sdf.ValueTypeNames.Token).ConnectToSource(shader.ConnectableAPI(), "out")
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
        return stage

    @requires("pxr.Usd")
    def test_mdl_direct_asset_selects_diffuse_texture(self):
        """An MDL shader's direct ``diffuse_texture`` parameter imports as the base color.

        Regression test: MDL wires textures as direct asset parameters (no
        ``UsdUVTexture`` node), so the base-color parameter is recognized by name;
        a ``normalmap_texture`` must not be selected instead.
        """
        stage = self._build_mdl_shader_mesh_stage(
            {"normalmap_texture": "normal.png", "diffuse_texture": "albedo.png", "reflectionroughness_texture": "r.png"}
        )
        builder = newton.ModelBuilder()
        result = builder.add_usd(stage)
        src = builder.shape_source[result["path_shape_map"]["/Body/VisualMesh"]]
        self.assertIsInstance(src.texture, str)
        self.assertTrue(src.texture.endswith("albedo.png"), src.texture)

    @requires("pxr.Usd")
    def test_mdl_direct_asset_ignores_non_color_maps(self):
        """An MDL shader wiring only a normal map imports no base-color texture."""
        stage = self._build_mdl_shader_mesh_stage({"normalmap_texture": "normal.png"})
        builder = newton.ModelBuilder()
        result = builder.add_usd(stage)
        src = builder.shape_source[result["path_shape_map"]["/Body/VisualMesh"]]
        self.assertIsNone(src.texture)

    @requires("pxr.Usd")
    def test_usd_transform2d_mapping_is_preserved(self):
        """Preserve standard UsdTransform2d order and its upstream primvar reader."""
        from pxr import Sdf, UsdGeom, UsdShade

        stage, shape_path = self._build_uvless_textured_visual_mesh_stage(material_subset=False)
        mesh = UsdGeom.Mesh(stage.GetPrimAtPath(shape_path))
        st_1 = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
            "st_1", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex
        )
        authored_uvs = [(0.1, 0.2), (1.1, 0.2), (1.1, 1.2), (0.1, 1.2)]
        st_1.Set(authored_uvs)

        reader = UsdShade.Shader.Define(stage, "/Materials/Textured/TexcoordReader")
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st_1")
        reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)

        transform = UsdShade.Shader.Define(stage, "/Materials/Textured/Transform2d")
        transform.CreateIdAttr("UsdTransform2d")
        transform.CreateInput("in", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
        transform.CreateInput("scale", Sdf.ValueTypeNames.Float2).Set((0.5, 2.0))
        transform.CreateInput("rotation", Sdf.ValueTypeNames.Float).Set(30.0)
        transform.CreateInput("translation", Sdf.ValueTypeNames.Float2).Set((0.25, -0.75))
        transform.CreateOutput("result", Sdf.ValueTypeNames.Float2)

        texture = UsdShade.Shader(stage.GetPrimAtPath("/Materials/Textured/Albedo"))
        texture.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(transform.ConnectableAPI(), "result")

        builder = newton.ModelBuilder()
        result = builder.add_usd(stage)
        src = builder.shape_source[result["path_shape_map"][shape_path]]
        np.testing.assert_allclose(src.uvs, authored_uvs, atol=1.0e-7)
        np.testing.assert_allclose(
            src.texture_transform,
            (
                (0.5 * math.cos(math.pi / 6), -2.0 * math.sin(math.pi / 6), 0.25),
                (0.5 * math.sin(math.pi / 6), 2.0 * math.cos(math.pi / 6), -0.75),
            ),
            atol=1.0e-7,
        )

    @requires("pxr.Usd")
    def test_get_mesh_loads_alternate_texcoord_set(self):
        """``get_mesh`` loads UVs from an alternate texcoord set name (``st_0``), not just ``st``.

        Regression test: assets exported from DCC tools often name their UV set
        ``st_0`` rather than ``st``, and only looking for ``st`` drops the UVs
        entirely (scrambling any texture mapping).
        """
        from pxr import Sdf, Usd, UsdGeom

        stage = Usd.Stage.CreateInMemory()
        mesh = UsdGeom.Mesh.Define(stage, "/Mesh")
        mesh.CreatePointsAttr().Set([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0)])
        mesh.CreateFaceVertexCountsAttr().Set([4])
        mesh.CreateFaceVertexIndicesAttr().Set([0, 1, 2, 3])
        # No "st"; the only texcoord set is "st_0" (faceVarying float2), as authored by many DCC exporters.
        uv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st_0", Sdf.ValueTypeNames.Float2Array, UsdGeom.Tokens.faceVarying)
        uv.Set([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])

        result = usd.get_mesh(mesh.GetPrim(), load_uvs=True)
        self.assertIsNotNone(result.uvs, "UVs from the st_0 set should be loaded")
        self.assertEqual(len(result.uvs), len(result.vertices))

    @requires("pxr.Usd")
    def test_get_mesh_uses_material_texcoord_set(self):
        """``get_mesh`` loads the texcoord set the bound material references, not just the first ``st*``.

        A ``UsdUVTexture`` names its primvar via a connected ``UsdPrimvarReader_float2``'s
        ``varname``; ``get_mesh`` must honor that over the conventional ``st`` set when a
        mesh carries several UV sets.
        """
        from pxr import Sdf, Usd, UsdGeom, UsdShade

        stage = Usd.Stage.CreateInMemory()
        mesh = UsdGeom.Mesh.Define(stage, "/Mesh")
        mesh.CreatePointsAttr().Set([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0)])
        mesh.CreateFaceVertexCountsAttr().Set([4])
        mesh.CreateFaceVertexIndicesAttr().Set([0, 1, 2, 3])
        api = UsdGeom.PrimvarsAPI(mesh)
        # Decoy "st" (all zeros) and the real set "st_1" (distinct, non-zero values).
        decoy = api.CreatePrimvar("st", Sdf.ValueTypeNames.Float2Array, UsdGeom.Tokens.faceVarying)
        decoy.Set([(0.0, 0.0)] * 4)
        st1 = api.CreatePrimvar("st_1", Sdf.ValueTypeNames.Float2Array, UsdGeom.Tokens.faceVarying)
        st1.Set([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])

        material = UsdShade.Material.Define(stage, "/Mat")
        shader = UsdShade.Shader.Define(stage, "/Mat/Surface")
        shader.CreateIdAttr("UsdPreviewSurface")
        texture = UsdShade.Shader.Define(stage, "/Mat/Tex")
        texture.CreateIdAttr("UsdUVTexture")
        texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("a.png"))
        texture.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        reader = UsdShade.Shader.Define(stage, "/Mat/Reader")
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st_1")
        reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
        texture.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(texture.ConnectableAPI(), "rgb")
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)

        result = usd.get_mesh(mesh.GetPrim(), load_uvs=True)
        self.assertIsNotNone(result.uvs)
        # Must load st_1 (has non-zero corners), not the all-zero "st" decoy the naive path would pick.
        self.assertGreater(float(np.asarray(result.uvs).max()), 0.0)

    @requires("pxr.Usd")
    def test_get_mesh_uses_mdl_uv_space_index_texcoord_set(self):
        """``get_mesh`` resolves an MDL/OmniPBR ``uv_space_index`` to the ``st_<index>`` set.

        Unlike ``UsdPreviewSurface`` (which wires a ``UsdPrimvarReader``), OmniPBR and
        other MDL shaders select the texcoord set by integer index via
        ``inputs:uv_space_index``. get_mesh must map that to ``st_<index>`` and prefer
        it over the conventional ``st`` set.
        """
        from pxr import Sdf, Usd, UsdGeom, UsdShade

        stage = Usd.Stage.CreateInMemory()
        mesh = UsdGeom.Mesh.Define(stage, "/Mesh")
        mesh.CreatePointsAttr().Set([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0)])
        mesh.CreateFaceVertexCountsAttr().Set([4])
        mesh.CreateFaceVertexIndicesAttr().Set([0, 1, 2, 3])
        api = UsdGeom.PrimvarsAPI(mesh)
        # Decoy "st" (all zeros) and the real set "st_1" referenced by uv_space_index=1.
        decoy = api.CreatePrimvar("st", Sdf.ValueTypeNames.Float2Array, UsdGeom.Tokens.faceVarying)
        decoy.Set([(0.0, 0.0)] * 4)
        st1 = api.CreatePrimvar("st_1", Sdf.ValueTypeNames.Float2Array, UsdGeom.Tokens.faceVarying)
        st1.Set([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])

        material = UsdShade.Material.Define(stage, "/Mat")
        shader = UsdShade.Shader.Define(stage, "/Mat/OmniPBR")
        shader.SetSourceAsset(Sdf.AssetPath("OmniPBR.mdl"), "mdl")
        shader.SetSourceAssetSubIdentifier("OmniPBR", "mdl")
        shader.CreateInput("uv_space_index", Sdf.ValueTypeNames.Int).Set(1)
        material.CreateOutput("mdl:surface", Sdf.ValueTypeNames.Token).ConnectToSource(shader.ConnectableAPI(), "out")
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)

        result = usd.get_mesh(mesh.GetPrim(), load_uvs=True)
        self.assertIsNotNone(result.uvs)
        # Must load st_1 (non-zero corners), not the all-zero "st" decoy.
        self.assertGreater(float(np.asarray(result.uvs).max()), 0.0)

    @requires("pxr.Usd")
    def test_subset_splitting_is_independent_of_material_vocabulary(self):
        """Subsets binding unrecognized materials split identically to recognized ones.

        Import topology must depend only on the authored binding structure: a mesh whose
        subsets bind materials Newton cannot resolve (e.g. an unknown MDL shader) must import
        with the same shape count as an identical mesh bound to UsdPreviewSurface materials —
        the unrecognized submeshes are simply unshaded. Otherwise rebinding one articulation
        variant to such a material changes its shape count and breaks multi-world validation.
        """
        from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        def define_unknown_material(path: str, connect_surface: bool) -> UsdShade.Material:
            """An MDL-style material whose shader inputs Newton does not recognize.

            With ``connect_surface`` the shader is wired to an ``mdl:surface`` output like a
            real MDL material (resolved through the surface-output branch); without it the
            shader is found through the material child-scan fallback. Both branches must
            yield the same topology.
            """
            material = UsdShade.Material.Define(stage, path)
            shader = UsdShade.Shader.Define(stage, f"{path}/Shader")
            shader.CreateInput("mystery_tint", Sdf.ValueTypeNames.Color3f).Set((0.2, 0.6, 0.9))
            shader.CreateInput("mystery_response", Sdf.ValueTypeNames.Float).Set(0.35)
            if connect_surface:
                material.CreateOutput("mdl:surface", Sdf.ValueTypeNames.Token).ConnectToSource(
                    shader.CreateOutput("out", Sdf.ValueTypeNames.Token)
                )
            return material

        def define_known_material(path: str, color) -> UsdShade.Material:
            material = UsdShade.Material.Define(stage, path)
            shader = UsdShade.Shader.Define(stage, f"{path}/PreviewSurface")
            shader.CreateIdAttr("UsdPreviewSurface")
            shader.CreateInput("baseColor", Sdf.ValueTypeNames.Color3f).Set(color)
            material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
            return material

        def define_body(name: str, materials) -> None:
            body = UsdGeom.Xform.Define(stage, f"/{name}")
            UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
            mesh = UsdGeom.Mesh.Define(stage, f"/{name}/VisualMesh")
            mesh.CreatePointsAttr().Set([(-0.5, -0.5, 0.0), (0.5, -0.5, 0.0), (0.5, 0.5, 0.0), (-0.5, 0.5, 0.0)])
            mesh.CreateFaceVertexCountsAttr().Set([3, 3])
            mesh.CreateFaceVertexIndicesAttr().Set([0, 1, 2, 0, 2, 3])
            for i, material in enumerate(materials):
                subset = UsdGeom.Subset.Define(stage, f"/{name}/VisualMesh/part_{i}")
                subset.CreateElementTypeAttr().Set(UsdGeom.Tokens.face)
                subset.CreateFamilyNameAttr().Set("materialBind")
                subset.CreateIndicesAttr().Set(Vt.IntArray([i]))
                UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(material)

        define_body(
            "Known",
            [
                define_known_material("/Materials/Red", (1.0, 0.0, 0.0)),
                define_known_material("/Materials/Blue", (0.0, 0.0, 1.0)),
            ],
        )
        define_body(
            "Unknown",
            [
                define_unknown_material("/Materials/MysteryA", connect_surface=False),
                define_unknown_material("/Materials/MysteryB", connect_surface=False),
            ],
        )
        define_body(
            "UnknownMdl",
            [
                define_unknown_material("/Materials/MysteryMdlA", connect_surface=True),
                define_unknown_material("/Materials/MysteryMdlB", connect_surface=True),
            ],
        )

        builder = newton.ModelBuilder()
        result = builder.add_usd(stage)

        for name in ("Known", "Unknown", "UnknownMdl"):
            labels = sorted(label for label in builder.shape_label if label.startswith(f"/{name}/"))
            # exactly the two authored subsets, one submesh each — no parent-mesh fallback entry,
            # so no faces were dropped out of the subsets into the fallback path
            self.assertEqual(
                labels,
                [f"/{name}/VisualMesh/part_0", f"/{name}/VisualMesh/part_1"],
                f"{name}: unrecognized materials must not change import topology",
            )
            self.assertIn(f"/{name}/VisualMesh/part_0", result["path_shape_map"])
            # full coverage: each subset owns one of the mesh's two triangles
            for label in labels:
                submesh = builder.shape_source[result["path_shape_map"][label]]
                self.assertEqual(len(submesh.indices), 3)

    @requires("pxr.Usd")
    def test_uv_length_mismatch_uses_info_logging(self):
        """Verify UV fallback diagnostics use `logger.info`, not `warnings.warn`."""
        import logging as _logging  # noqa: PLC0415
        import warnings as _warnings  # noqa: PLC0415

        from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        body = UsdGeom.Xform.Define(stage, "/Body")
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())

        mesh = UsdGeom.Mesh.Define(stage, "/Body/VisualMesh")
        mesh.CreatePointsAttr().Set(
            [
                (-0.5, -0.5, 0.0),
                (0.5, -0.5, 0.0),
                (0.5, 0.5, 0.0),
                (-0.5, 0.5, 0.0),
            ]
        )
        mesh.CreateFaceVertexCountsAttr().Set([3, 3])
        mesh.CreateFaceVertexIndicesAttr().Set([0, 1, 2, 0, 2, 3])
        # Author a single face-varying `st` primvar whose length does not match the mesh's
        # face-corner count, so the importer must drop the UVs and project the bound texture.
        UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
            "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying
        ).Set([(0.0, 0.0)])

        material = UsdShade.Material.Define(stage, "/Materials/Tex")
        shader = UsdShade.Shader.Define(stage, "/Materials/Tex/PreviewSurface")
        shader.CreateIdAttr("UsdPreviewSurface")
        tex = UsdShade.Shader.Define(stage, "/Materials/Tex/DiffuseTexture")
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("ignored.png"))
        tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        shader.CreateInput("baseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), "rgb")
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)

        builder = newton.ModelBuilder()
        with (
            _warnings.catch_warnings(record=True) as caught,
            self.assertLogs("newton", level=_logging.DEBUG) as log_ctx,
        ):
            _warnings.simplefilter("always")
            builder.add_usd(stage)
        uv_warnings = [
            w for w in caught if "UV primvar length" in str(w.message) or "has a texture but no UVs" in str(w.message)
        ]
        self.assertEqual(uv_warnings, [], f"unexpected UV warnings: {[str(w.message) for w in uv_warnings]}")

        for text in ("UV primvar length", "texture sampling is disabled"):
            self.assertEqual({r.levelno for r in log_ctx.records if text in r.getMessage()}, {_logging.DEBUG})

    @requires("pxr.Usd")
    def test_massapi_openusd_parity(self):
        """Compare mass, center of mass and the full tensor with explicit and omitted stage units."""
        from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade

        def shape_information(prim):
            # Bodies are untransformed. Derive callback inputs from USD independently of add_usd.
            transform = Gf.Transform(UsdGeom.Xformable(prim).GetLocalTransformation())
            if prim.IsA(UsdGeom.Capsule):
                capsule = UsdGeom.Capsule(prim)
                self.assertEqual(capsule.GetAxisAttr().Get(), UsdGeom.Tokens.x)
                scale = (capsule.GetRadiusAttr().Get(), capsule.GetHeightAttr().Get() * 0.5, 0.0)
                volume, center, tensor = newton.geometry.compute_inertia_shape(newton.GeoType.CAPSULE, scale, None, 1.0)
                # The capsule's symmetry axis is +Z in Newton and +X in this prim.
                tensor = np.asarray(tensor).reshape(3, 3)[::-1, ::-1]
            else:
                half_extents = np.abs(transform.GetScale()) * (0.5 * UsdGeom.Cube(prim).GetSizeAttr().Get())
                volume, center, tensor = newton.geometry.compute_inertia_shape(
                    newton.GeoType.BOX, half_extents, None, 1.0
                )
            info = UsdPhysics.RigidBodyAPI.MassInformation()
            info.volume = volume
            info.centerOfMass = Gf.Vec3f(*center)
            info.inertia = Gf.Matrix3f(*np.asarray(tensor).flatten().tolist())
            info.localPos = Gf.Vec3f(transform.GetTranslation())
            info.localRot = Gf.Quatf(transform.GetRotation().GetQuat())
            return info

        def author(prim, **attributes):
            UsdPhysics.MassAPI.Apply(prim)
            for name, value in attributes.items():
                prim.GetAttribute(f"physics:{name}").Set(value)

        axes = Gf.Quatf(Gf.Rotation(Gf.Vec3d.ZAxis(), 30.0).GetQuat())
        diagonal = Gf.Vec3f(1, 2, 3)
        offset = Gf.Vec3f(0.25, 0.125, 0)
        # Unsafe inputs are tested separately, without calling OpenUSD on uninitialized data.
        # Blocked attributes: https://github.com/PixarAnimationStudios/OpenUSD/issues/4155
        # Rejected colliders: https://github.com/PixarAnimationStudios/OpenUSD/issues/4246
        # Instance proxies: https://github.com/PixarAnimationStudios/OpenUSD/issues/3845
        # Expected differences from OpenUSD. Assert Newton's result instead of skipping these cases.
        # Tiny (discarded inertia): https://github.com/PixarAnimationStudios/OpenUSD/issues/4410
        # Complete (uninitialized axes): https://github.com/PixarAnimationStudios/OpenUSD/issues/4411
        expected_diagonals = {
            "Tiny": (1e-6, 2e-6, 3e-6),  # Only exact zero is the schema sentinel, not a norm below 1e-5.
            "Roundoff": (0, 2, 2),  # Clamp negative roundoff on a rank-deficient tensor.
            "Negative": (1, 1, 1),  # Reject negative collider moments. A 6 kg unit cube has I = 1.
            "Complete": (1, 2, 3),  # No aggregate. OpenUSD can return uninitialized axes, use identity.
            "NoUnits": (1000.0 / 6.0,) * 3,  # Newton assumes meters, so a unit cube weighs 1000 kg.
        }

        def check_stage(meters_per_unit):
            stage = Usd.Stage.CreateInMemory()
            if meters_per_unit is not None:
                UsdGeom.SetStageMetersPerUnit(stage, meters_per_unit)
            UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
            UsdPhysics.Scene.Define(stage, "/physicsScene")
            bodies = {}

            def add_body(name, **values):
                prim = UsdGeom.Xform.Define(stage, f"/{name}").GetPrim()
                bodies[name] = UsdPhysics.RigidBodyAPI.Apply(prim)
                if values:
                    author(prim, **values)
                return prim

            def add_box(body, x=0, y=0, scale=(1, 1, 1), **values):
                box = UsdGeom.Cube.Define(stage, body.GetPath().AppendChild("B" if x else "A"))
                box.CreateSizeAttr(1.0)
                box.AddTranslateOp().Set(Gf.Vec3d(x, y, 0))
                box.AddScaleOp().Set(Gf.Vec3f(*scale))
                UsdPhysics.CollisionAPI.Apply(box.GetPrim())
                if values:
                    author(box.GetPrim(), **values)
                return box.GetPrim()

            def bind(prim, name, density=None):
                material = UsdShade.Material.Define(stage, f"/Materials/{name}")
                api = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
                if density is not None:
                    api.CreateDensityAttr(density)
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, materialPurpose="physics")

            if meters_per_unit is None:
                add_box(add_body("NoUnits"))
                # An empty body MassAPI still inherits the material's authored stage density.
                body = add_body("MaterialWithMassAPI")
                author(body)
                bind(add_box(body, scale=(2, 2, 2)), "Dense", 250.0)
            else:
                add_box(add_body("Default"))
                bind(add_box(add_body("Material")), "Dense", 250.0)
                bind(add_box(add_body("NoDensity")), "Empty")

            if meters_per_unit == 1.0:
                # The native shape descriptor can omit a material inherited from the body (OpenUSD #4309).
                for body in (add_body("Inherited"), add_body("InheritedWithCOM", centerOfMass=offset)):
                    bind(body, "Dense", 250.0)
                    add_box(body)

                # Two offset cubes give a non-diagonal aggregate. Each partial override must keep
                # the missing quantity from the aggregate, including the order of principal moments.
                for name, values in (
                    ("Axes", {"principalAxes": axes}),
                    ("Diagonal", {"diagonalInertia": diagonal}),
                    ("Shift", {"mass": 10.0, "centerOfMass": offset}),
                    ("Density", {"density": 500.0}),
                    ("MassDensity", {"mass": 10.0, "density": 500.0}),
                ):
                    body = add_body(name, **values)
                    bind(add_box(body), "First", 1000.0)
                    bind(add_box(body, 1, 1), "Second", 4000.0)

                # Descending moments ensure an ascending eigensolver cannot silently swap axes.
                add_box(add_body("Unsorted", principalAxes=axes), scale=(1, 2, 3))
                add_box(add_body("ColliderAxes"), scale=(1, 2, 3), principalAxes=axes)
                # Use different prim and shape frames so applying the axes in the wrong frame is observable.
                body = add_body("CapsuleAxes")
                capsule = UsdGeom.Capsule.Define(stage, body.GetPath().AppendChild("Collider"))
                capsule.CreateAxisAttr(UsdGeom.Tokens.x)
                capsule.CreateRadiusAttr(0.5)
                capsule.CreateHeightAttr(2.0)
                UsdPhysics.CollisionAPI.Apply(capsule.GetPrim())
                author(capsule.GetPrim(), principalAxes=axes, centerOfMass=offset)

                add_box(add_body("ColliderDensity", density=500.0), density=250.0)
                add_box(add_body("Scaled"), scale=(2, 3, 4), centerOfMass=offset, mass=3.0)
                add_box(add_body("Reflected"), scale=(-2, 2, 2), centerOfMass=offset, mass=3.0)
                add_box(add_body("Rescaled", mass=3.0), mass=2.0, diagonalInertia=diagonal, principalAxes=axes)
                add_box(add_body("Tiny", mass=0.01, diagonalInertia=Gf.Vec3f(1e-6, 2e-6, 3e-6)))
                add_box(add_body("Roundoff", diagonalInertia=Gf.Vec3f(-1e-10, 2, 2)))
                add_box(add_body("Negative"), mass=6.0, diagonalInertia=Gf.Vec3f(-1, 2, 3))
                add_box(add_body("Complete", mass=3.0, diagonalInertia=diagonal, centerOfMass=offset), mass=20.0)
            elif meters_per_unit == 0.01:
                add_body("Bare", mass=3.0, principalAxes=Gf.Quatf(1.0))
                partial = add_body("Partial")
                author(partial)
                add_box(partial)

            builder = newton.ModelBuilder()
            if meters_per_unit is None:
                result = builder.add_usd(stage)
                self.assertEqual(result["linear_unit"], 1.0)
            else:
                warning = "diagonalInertia must have finite" if meters_per_unit == 1.0 else "non-unit linear units"
                with self.assertWarnsRegex(newton.NewtonWarning, warning):
                    result = builder.add_usd(stage)
                self.assertEqual(result["linear_unit"], meters_per_unit)
            for name, rigid in bodies.items():
                with self.subTest(case=name, meters_per_unit=meters_per_unit):
                    idx = result["path_body_map"][f"/{name}"]
                    if name == "Complete":
                        # Avoid reading an uninitialized GfQuatf even in the Python wrapper.
                        mass, center = 3.0, offset
                    else:
                        mass, moments, center, rotation = rigid.ComputeMassProperties(shape_information)
                    if name == "NoUnits":
                        self.assertAlmostEqual(mass, 0.001)  # OpenUSD assumes centimeters.
                        mass = 1000.0
                    elif name == "MaterialWithMassAPI":
                        # Independently check the analytic result for a solid cube of side 2.
                        self.assertAlmostEqual(mass, 250.0 * 8.0)
                        np.testing.assert_allclose(moments, [mass * 4.0 / 6.0] * 3, rtol=1e-6)
                    if name in expected_diagonals:
                        expected = np.diag(expected_diagonals[name])
                    else:
                        frame = np.asarray(Gf.Matrix3f(rotation))
                        expected = frame.T @ np.diag(moments) @ frame
                    np.testing.assert_allclose(builder.body_mass[idx], mass, rtol=1e-6)
                    np.testing.assert_allclose(builder.body_com[idx], center, atol=1e-6)
                    np.testing.assert_allclose(
                        np.asarray(builder.body_inertia[idx]).reshape(3, 3), expected, rtol=2e-6, atol=1e-12
                    )

        check_stage(1.0)
        check_stage(0.01)
        check_stage(None)

    @requires("pxr.Usd")
    def test_massapi_authored_mass_with_non_unit_mass_unit_warns(self):
        """Test unsupported kilogramsPerUnit warning and unscaled authored mass."""
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdPhysics.SetStageKilogramsPerUnit(stage, 0.001)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        body = UsdGeom.Xform.Define(stage, "/World/Body")
        body_prim = body.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(body_prim)
        body_mass_api = UsdPhysics.MassAPI.Apply(body_prim)
        body_mass_api.CreateMassAttr().Set(3.0)
        body_mass_api.CreateDiagonalInertiaAttr().Set(Gf.Vec3f(0.1, 0.2, 0.3))

        collider = UsdGeom.Cube.Define(stage, "/World/Body/Collider")
        collider_prim = collider.GetPrim()
        UsdPhysics.CollisionAPI.Apply(collider_prim)

        default = UsdGeom.Cube.Define(stage, "/World/Default")
        default.CreateSizeAttr(0.1)
        UsdPhysics.RigidBodyAPI.Apply(default.GetPrim())
        UsdPhysics.CollisionAPI.Apply(default.GetPrim())

        builder = newton.ModelBuilder()
        with self.assertWarnsRegex(UserWarning, "non-unit mass units are not supported"):
            result = builder.add_usd(stage)

        # A 0.1 m cube at 1000 kg/m^3 weighs 1 kg, or 1000 stage mass units.
        self.assertAlmostEqual(builder.body_mass[result["path_body_map"]["/World/Default"]], 1000.0, places=3)
        self.assertAlmostEqual(result["mass_unit"], 0.001, places=7)
        body_idx = result["path_body_map"]["/World/Body"]
        self.assertAlmostEqual(builder.body_mass[body_idx], 3.0, places=6)
        inertia = np.array(builder.body_inertia[body_idx]).reshape(3, 3)
        np.testing.assert_allclose(np.diag(inertia), np.array([0.1, 0.2, 0.3]), atol=1e-6, rtol=1e-6)

    @requires("pxr.Usd")
    def test_collider_massapi_without_body_massapi(self):
        """Test collider MassAPI aggregation when the rigid body has no MassAPI."""
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        def import_body(collider_specs, *, load_visual_shapes):
            stage = Usd.Stage.CreateInMemory()
            UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
            UsdGeom.SetStageMetersPerUnit(stage, 1.0)
            UsdPhysics.Scene.Define(stage, "/physicsScene")

            body = UsdGeom.Xform.Define(stage, "/World/Body")
            UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())

            for index, (mass, density, enabled) in enumerate(collider_specs):
                collider = UsdGeom.Cube.Define(stage, f"/World/Body/Collider{index}")
                collider.CreateSizeAttr().Set(0.2)
                collider_prim = collider.GetPrim()
                collision_api = UsdPhysics.CollisionAPI.Apply(collider_prim)
                collision_api.CreateCollisionEnabledAttr().Set(enabled)
                if not enabled:
                    collider.AddTranslateOp().Set(Gf.Vec3d(0.4, 0.0, 0.0))
                if mass is not None or density is not None:
                    mass_api = UsdPhysics.MassAPI.Apply(collider_prim)
                    if mass is not None:
                        mass_api.CreateMassAttr().Set(mass)
                    if density is not None:
                        mass_api.CreateDensityAttr().Set(density)

            builder = newton.ModelBuilder()
            result = builder.add_usd(stage, load_visual_shapes=load_visual_shapes)
            body_idx = result["path_body_map"]["/World/Body"]
            inertia = np.array(builder.body_inertia[body_idx]).reshape(3, 3)
            return builder.body_mass[body_idx], np.array(builder.body_com[body_idx]), inertia

        cases = {
            "authored mass": ([(0.05, None, True)], 0.05),
            "authored density": ([(None, 500.0, True)], 4.0),
            "zero mass falls back to density": ([(0.0, 500.0, True)], 4.0),
            "disabled collider mass": ([(0.05, None, False), (None, None, True)], 8.0),
            "disabled collider density": ([(None, 500.0, False), (None, None, True)], 8.0),
            "disabled mass with MassAPI sibling": ([(0.05, None, False), (0.05, None, True)], 0.05),
        }
        for name, (collider_specs, expected_mass) in cases.items():
            for load_visual_shapes in (True, False):
                with self.subTest(name=name, load_visual_shapes=load_visual_shapes):
                    mass, com, inertia = import_body(collider_specs, load_visual_shapes=load_visual_shapes)
                    self.assertAlmostEqual(mass, expected_mass, places=5)
                    np.testing.assert_allclose(com, np.zeros(3), atol=1e-7)
                    expected_diag = (1.0 / 6.0) * expected_mass * (0.2**2)
                    np.testing.assert_allclose(
                        inertia,
                        np.diag([expected_diag, expected_diag, expected_diag]),
                        atol=1e-6,
                        rtol=1e-5,
                    )

    @requires("pxr.Usd")
    def test_disabled_rigid_bodies_match_parsed_collider_ownership(self):
        """Load a disabled rigid body only while the parser still assigns it colliders.

        OpenUSD 26.11 treats ``physics:rigidBodyEnabled = false`` as if ``RigidBodyAPI`` were
        not applied, so a disabled body's colliders move to the nearest enabled ancestor body or
        become static. Its visuals and sites must follow its colliders, and every loaded body
        must own exactly the colliders its mass comes from.
        """
        from pxr import Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        def define_body(path, enabled, collider_mass=None, *, visual_and_site=False):
            body = UsdGeom.Xform.Define(stage, path)
            UsdPhysics.RigidBodyAPI.Apply(body.GetPrim()).CreateRigidBodyEnabledAttr().Set(enabled)
            if collider_mass is not None:
                collider = UsdGeom.Cube.Define(stage, f"{path}/Collider")
                collider.CreateSizeAttr().Set(0.2)
                UsdPhysics.CollisionAPI.Apply(collider.GetPrim())
                UsdPhysics.MassAPI.Apply(collider.GetPrim()).CreateMassAttr().Set(collider_mass)
            if visual_and_site:
                UsdGeom.Cube.Define(stage, f"{path}/Visual").CreateSizeAttr().Set(0.1)
                site = UsdGeom.Sphere.Define(stage, f"{path}/Site")
                site.CreateRadiusAttr().Set(0.01)
                site.GetPrim().AddAppliedSchema("NewtonSiteAPI")

        define_body("/World/Disabled", False, 1.0, visual_and_site=True)
        define_body("/World/Outer", True, 2.0)
        define_body("/World/Outer/Inner", False, 3.0, visual_and_site=True)
        define_body("/World/Empty", True)
        define_body("/World/Empty/Inner", False, 4.0)

        def owned_by(owner, *paths):
            return dict.fromkeys(paths, owner)

        if Usd.GetVersion() >= (0, 26, 11):
            ancestor_owned = (
                {"/World/Outer": 5.0, "/World/Empty": 4.0},
                {
                    **owned_by(None, "/World/Disabled/Collider", "/World/Disabled/Visual", "/World/Disabled/Site"),
                    **owned_by(
                        "/World/Outer",
                        "/World/Outer/Collider",
                        "/World/Outer/Inner/Collider",
                        "/World/Outer/Inner/Visual",
                        "/World/Outer/Inner/Site",
                    ),
                    **owned_by("/World/Empty", "/World/Empty/Inner/Collider"),
                },
            )
            expected = {False: ancestor_owned, True: ancestor_owned}
        else:
            expected = {
                False: (
                    {
                        "/World/Disabled": 1.0,
                        "/World/Outer": 2.0,
                        "/World/Outer/Inner": 3.0,
                        "/World/Empty": 0.0,
                        "/World/Empty/Inner": 4.0,
                    },
                    {
                        **owned_by(
                            "/World/Disabled",
                            "/World/Disabled/Collider",
                            "/World/Disabled/Visual",
                            "/World/Disabled/Site",
                        ),
                        **owned_by("/World/Outer", "/World/Outer/Collider"),
                        **owned_by(
                            "/World/Outer/Inner",
                            "/World/Outer/Inner/Collider",
                            "/World/Outer/Inner/Visual",
                            "/World/Outer/Inner/Site",
                        ),
                        **owned_by("/World/Empty/Inner", "/World/Empty/Inner/Collider"),
                    },
                ),
                # Skipped bodies keep their colliders as static shapes but not their visuals or sites.
                True: (
                    {"/World/Outer": 2.0, "/World/Empty": 0.0},
                    {
                        **owned_by(None, "/World/Disabled/Collider", "/World/Outer/Inner/Collider"),
                        **owned_by(None, "/World/Empty/Inner/Collider"),
                        **owned_by("/World/Outer", "/World/Outer/Collider"),
                    },
                ),
            }

        for only_enabled, (expected_masses, expected_owners) in expected.items():
            with self.subTest(only_load_enabled_rigid_bodies=only_enabled):
                builder = newton.ModelBuilder()
                result = builder.add_usd(stage, only_load_enabled_rigid_bodies=only_enabled)
                masses = {path: builder.body_mass[body] for path, body in result["path_body_map"].items()}
                self.assertEqual(set(masses), set(expected_masses))
                for path, mass in expected_masses.items():
                    self.assertAlmostEqual(masses[path], mass, places=5, msg=path)
                owners = {
                    label: builder.body_label[body] if body >= 0 else None
                    for label, body in zip(builder.shape_label, builder.shape_body, strict=True)
                }
                self.assertEqual(owners, expected_owners)

    @requires("pxr.Usd")
    def test_collider_massapi_aggregates_material_density_sibling(self):
        """Combine collider MassAPI mass with sibling material density."""
        from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        body = UsdGeom.Xform.Define(stage, "/World/Body")
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())

        explicit_mass = 0.05
        mass_collider = UsdGeom.Cube.Define(stage, "/World/Body/MassCollider")
        mass_collider.CreateSizeAttr().Set(0.2)
        mass_collider_prim = mass_collider.GetPrim()
        UsdPhysics.CollisionAPI.Apply(mass_collider_prim)
        UsdPhysics.MassAPI.Apply(mass_collider_prim).CreateMassAttr().Set(explicit_mass)

        material_density = 250.0
        density_collider = UsdGeom.Cube.Define(stage, "/World/Body/DensityCollider")
        density_collider.CreateSizeAttr().Set(0.2)
        density_collider_prim = density_collider.GetPrim()
        UsdPhysics.CollisionAPI.Apply(density_collider_prim)
        material = UsdShade.Material.Define(stage, "/World/Materials/Dense")
        UsdPhysics.MaterialAPI.Apply(material.GetPrim()).CreateDensityAttr().Set(material_density)
        UsdShade.MaterialBindingAPI.Apply(density_collider_prim).Bind(material, "physics")

        builder = newton.ModelBuilder()
        result = builder.add_usd(stage)

        body_idx = result["path_body_map"]["/World/Body"]
        expected_mass = explicit_mass + material_density * 0.2**3
        self.assertAlmostEqual(builder.body_mass[body_idx], expected_mass, places=5)

    @requires("pxr.Usd")
    def test_massapi_density_precedence_in_recorded_fallback(self):
        """Honor collider, body, and material density precedence in fallback aggregation."""
        from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

        material_density = 250.0
        body_density = 500.0
        cases = {
            "body over material": (None, body_density),
            "collider over body": (750.0, 750.0),
        }
        for name, (collider_density, expected_density) in cases.items():
            with self.subTest(name=name):
                stage = Usd.Stage.CreateInMemory()
                UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
                UsdGeom.SetStageMetersPerUnit(stage, 1.0)
                UsdPhysics.Scene.Define(stage, "/physicsScene")

                body = UsdGeom.Xform.Define(stage, "/World/Body")
                body_prim = body.GetPrim()
                UsdPhysics.RigidBodyAPI.Apply(body_prim)
                body_mass_api = UsdPhysics.MassAPI.Apply(body_prim)
                body_mass_api.CreateDensityAttr().Set(body_density)
                body_mass_api.GetPrincipalAxesAttr().Block()

                collider = UsdGeom.Cube.Define(stage, "/World/Body/Collider")
                collider.CreateSizeAttr().Set(2.0)
                collider_prim = collider.GetPrim()
                UsdPhysics.CollisionAPI.Apply(collider_prim)
                if collider_density is not None:
                    UsdPhysics.MassAPI.Apply(collider_prim).CreateDensityAttr().Set(collider_density)

                material = UsdShade.Material.Define(stage, "/World/Materials/Dense")
                UsdPhysics.MaterialAPI.Apply(material.GetPrim()).CreateDensityAttr().Set(material_density)
                UsdShade.MaterialBindingAPI.Apply(collider_prim).Bind(material, "physics")

                builder = newton.ModelBuilder()
                result = builder.add_usd(stage)

                body_idx = result["path_body_map"]["/World/Body"]
                expected_mass = expected_density * 8.0
                self.assertAlmostEqual(builder.body_mass[body_idx], expected_mass, places=4)
                expected_diag = (1.0 / 6.0) * expected_mass * (2.0**2)
                inertia = np.array(builder.body_inertia[body_idx]).reshape(3, 3)
                np.testing.assert_allclose(
                    inertia,
                    np.diag([expected_diag, expected_diag, expected_diag]),
                    atol=1e-5,
                    rtol=1e-5,
                )

    @requires("pxr.Usd")
    def test_massapi_density_without_colliders_keeps_zero_properties(self):
        """Keep builder mass properties zero when density has no collider volume."""
        from pxr import Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        body = UsdGeom.Xform.Define(stage, "/World/Body")
        body_prim = body.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(body_prim)
        UsdPhysics.MassAPI.Apply(body_prim).CreateDensityAttr().Set(2000.0)

        builder = newton.ModelBuilder()
        with self.assertWarnsRegex(UserWarning, "zero mass and zero inertia"):
            result = builder.add_usd(stage)

        body_idx = result["path_body_map"]["/World/Body"]
        self.assertEqual(builder.body_mass[body_idx], 0.0)
        np.testing.assert_array_equal(builder.body_com[body_idx], np.zeros(3))
        np.testing.assert_array_equal(np.array(builder.body_inertia[body_idx]).reshape(3, 3), np.zeros((3, 3)))
        np.testing.assert_array_equal(np.array(builder.body_inv_inertia[body_idx]).reshape(3, 3), np.zeros((3, 3)))

    @requires("pxr.Usd")
    def test_material_without_density_uses_default_shape_density(self):
        """Test that bound materials without authored density fall back to default shape density."""
        from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        body = UsdGeom.Xform.Define(stage, "/World/Body")
        body_prim = body.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(body_prim)
        # Intentionally do NOT apply MassAPI here.

        collider = UsdGeom.Cube.Define(stage, "/World/Body/Collider")
        collider.CreateSizeAttr().Set(2.0)  # side length = 2.0 -> volume = 8.0
        collider_prim = collider.GetPrim()
        UsdPhysics.CollisionAPI.Apply(collider_prim)

        # Bind a physics material but do not author density.
        material = UsdShade.Material.Define(stage, "/World/Materials/NoDensity")
        UsdPhysics.MaterialAPI.Apply(material.GetPrim())
        UsdShade.MaterialBindingAPI.Apply(collider_prim).Bind(material, "physics")

        builder = newton.ModelBuilder()
        builder.default_shape_cfg.density = 123.0
        result = builder.add_usd(stage)

        body_idx = result["path_body_map"]["/World/Body"]
        expected_mass = builder.default_shape_cfg.density * 8.0
        self.assertAlmostEqual(builder.body_mass[body_idx], expected_mass, places=4)

        # For a solid cube with side length a: I = (1/6) * m * a^2 on each axis.
        expected_diag = (1.0 / 6.0) * expected_mass * (2.0**2)
        inertia = np.array(builder.body_inertia[body_idx]).reshape(3, 3)
        np.testing.assert_allclose(np.diag(inertia), np.array([expected_diag, expected_diag, expected_diag]), rtol=1e-4)
        np.testing.assert_allclose(
            inertia - np.diag(np.diag(inertia)),
            np.zeros((3, 3), dtype=np.float32),
            atol=1e-6,
        )

    @requires("pxr.Usd")
    def test_massapi_authored_com_matches_scaled_collider_frame(self):
        """Authored body COM uses the same scaled frame as collider offsets."""
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        cases = (
            ("Nonuniform", (2.0, 3.0, 4.0), 45.0, (0.3, 0.0, 0.0), True),
            ("Negative", (-2.0, 3.0, 4.0), 30.0, (0.3, 0.2, 0.1), False),
        )
        mass_cases = (("Complete", True), ("Partial", False))

        for case_name, scale, angle, com, include_partial in cases:
            parent = UsdGeom.Xform.Define(stage, f"/World/{case_name}")
            parent.AddScaleOp().Set(Gf.Vec3d(*scale))
            for mass_name, author_all_mass_properties in mass_cases if include_partial else mass_cases[:1]:
                body_path = f"/World/{case_name}/{mass_name}"
                body = UsdGeom.Xform.Define(stage, body_path)
                body.AddRotateZOp().Set(angle)
                body_prim = body.GetPrim()
                UsdPhysics.RigidBodyAPI.Apply(body_prim)
                mass_api = UsdPhysics.MassAPI.Apply(body_prim)
                mass_api.CreateCenterOfMassAttr().Set(Gf.Vec3f(*com))
                if author_all_mass_properties:
                    mass_api.CreateMassAttr().Set(1.0)
                    mass_api.CreateDiagonalInertiaAttr().Set(Gf.Vec3f(0.01))

                collider = UsdGeom.Cube.Define(stage, f"{body_path}/Collider")
                collider.AddTranslateOp().Set(Gf.Vec3d(*com))
                UsdPhysics.CollisionAPI.Apply(collider.GetPrim())

        builder = newton.ModelBuilder()
        result = builder.add_usd(stage)

        for case_name, _scale, _angle, _com, include_partial in cases:
            for mass_name, _author_all_mass_properties in mass_cases if include_partial else mass_cases[:1]:
                with self.subTest(case=case_name, mass=mass_name):
                    body_path = f"/World/{case_name}/{mass_name}"
                    body_idx = result["path_body_map"][body_path]
                    shape_idx = result["path_shape_map"][f"{body_path}/Collider"]
                    shape_pos = builder.shape_transform[shape_idx].p
                    np.testing.assert_allclose(builder.body_com[body_idx], shape_pos, atol=1e-6, rtol=1e-6)

    @requires("pxr.Usd")
    def test_massapi_authored_com_survives_failed_mass_computation(self):
        """Authored body COM keeps descriptor scale when mass properties cannot be computed."""
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        parent = UsdGeom.Xform.Define(stage, "/World/Scaled")
        parent.AddScaleOp().Set(Gf.Vec3d(2.0))

        body = UsdGeom.Xform.Define(stage, "/World/Scaled/Body")
        body_prim = body.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(body_prim)
        mass_api = UsdPhysics.MassAPI.Apply(body_prim)
        mass_api.CreateCenterOfMassAttr().Set(Gf.Vec3f(0.3, 0.0, 0.0))

        builder = newton.ModelBuilder()
        with self.assertWarnsRegex(UserWarning, "zero mass and zero inertia"):
            result = builder.add_usd(stage)

        body_idx = result["path_body_map"]["/World/Scaled/Body"]
        np.testing.assert_allclose(builder.body_com[body_idx], [0.6, 0.0, 0.0], atol=1e-6, rtol=1e-6)

    @requires("pxr.Usd")
    def test_massapi_fallback_values_are_ignored(self):
        """Explicitly authored MassAPI schema fallbacks behave like unauthored values."""
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        fallback_authors = {
            "Mass": lambda api: api.CreateMassAttr().Set(0.0),
            "Density": lambda api: api.CreateDensityAttr().Set(0.0),
            "Inertia": lambda api: api.CreateDiagonalInertiaAttr().Set(Gf.Vec3f(0.0)),
            "CenterOfMass": lambda api: api.CreateCenterOfMassAttr().Set(Gf.Vec3f(-math.inf)),
            "PrincipalAxes": lambda api: api.CreatePrincipalAxesAttr().Set(Gf.Quatf(0.0)),
        }

        body_pairs = []
        for name, author_fallback in fallback_authors.items():
            pair = []
            for suffix in ("Unauthored", "Authored"):
                body_path = f"/World/{name}{suffix}"
                body = UsdGeom.Xform.Define(stage, body_path)
                UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
                mass_api = UsdPhysics.MassAPI.Apply(body.GetPrim())
                if suffix == "Authored":
                    author_fallback(mass_api)

                collider = UsdGeom.Cube.Define(stage, f"{body_path}/Collider")
                collider.CreateSizeAttr().Set(0.2)
                UsdPhysics.CollisionAPI.Apply(collider.GetPrim())
                pair.append(body_path)
            body_pairs.append((name, pair))

        builder = newton.ModelBuilder()
        result = builder.add_usd(stage)

        for name, (unauthored_path, authored_path) in body_pairs:
            with self.subTest(attribute=name):
                unauthored = result["path_body_map"][unauthored_path]
                authored = result["path_body_map"][authored_path]
                self.assertAlmostEqual(builder.body_mass[authored], builder.body_mass[unauthored], places=6)
                np.testing.assert_allclose(
                    builder.body_inertia[authored], builder.body_inertia[unauthored], atol=1e-6, rtol=1e-6
                )
                np.testing.assert_allclose(
                    builder.body_com[authored], builder.body_com[unauthored], atol=1e-6, rtol=1e-6
                )

    @requires("pxr.Usd")
    def test_massapi_zero_inertia_with_authored_mass_scales_accumulated(self):
        """A zero diagonalInertia sentinel must not disable inertia scaling to authored mass."""
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        for name, author_zero_inertia in (("MassOnly", False), ("MassAndZeroInertia", True)):
            body = UsdGeom.Xform.Define(stage, f"/World/{name}")
            UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
            mass_api = UsdPhysics.MassAPI.Apply(body.GetPrim())
            mass_api.CreateMassAttr().Set(5.0)
            if author_zero_inertia:
                mass_api.CreateDiagonalInertiaAttr().Set(Gf.Vec3f(0.0))

            collider = UsdGeom.Cube.Define(stage, f"/World/{name}/Collider")
            collider.CreateSizeAttr().Set(0.2)
            UsdPhysics.CollisionAPI.Apply(collider.GetPrim())

        builder = newton.ModelBuilder()
        result = builder.add_usd(stage)

        mass_only = result["path_body_map"]["/World/MassOnly"]
        zero_inertia = result["path_body_map"]["/World/MassAndZeroInertia"]
        self.assertAlmostEqual(builder.body_mass[zero_inertia], builder.body_mass[mass_only], places=6)
        np.testing.assert_allclose(
            builder.body_inertia[zero_inertia], builder.body_inertia[mass_only], atol=1e-6, rtol=1e-6
        )

    @requires("pxr.Usd")
    def test_massapi_non_finite_mass_and_density_are_ignored(self):
        """Non-finite authored body mass/density values fall back like the 0.0 sentinel."""
        from pxr import Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        invalid_authors = {
            "Mass": lambda api: api.CreateMassAttr().Set(math.inf),
            "Density": lambda api: api.CreateDensityAttr().Set(math.inf),
        }

        body_pairs = []
        for name, author_invalid in invalid_authors.items():
            pair = []
            for suffix in ("Unauthored", "Authored"):
                body_path = f"/World/{name}{suffix}"
                body = UsdGeom.Xform.Define(stage, body_path)
                UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
                mass_api = UsdPhysics.MassAPI.Apply(body.GetPrim())
                if suffix == "Authored":
                    author_invalid(mass_api)

                collider = UsdGeom.Cube.Define(stage, f"{body_path}/Collider")
                collider.CreateSizeAttr().Set(0.2)
                UsdPhysics.CollisionAPI.Apply(collider.GetPrim())
                pair.append(body_path)
            body_pairs.append((name, pair))

        builder = newton.ModelBuilder()
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            result = builder.add_usd(stage)

        for name, (unauthored_path, authored_path) in body_pairs:
            with self.subTest(attribute=name):
                unauthored = result["path_body_map"][unauthored_path]
                authored = result["path_body_map"][authored_path]
                self.assertAlmostEqual(builder.body_mass[authored], builder.body_mass[unauthored], places=6)
                np.testing.assert_allclose(
                    builder.body_inertia[authored], builder.body_inertia[unauthored], atol=1e-6, rtol=1e-6
                )

    @requires("pxr.Usd")
    def test_non_finite_material_density_uses_default(self):
        """A non-finite physics material density warns and falls back to the importer default."""
        from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

        for invalid_density in (math.inf, math.nan):
            with self.subTest(density=invalid_density):
                stage = Usd.Stage.CreateInMemory()
                UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
                UsdGeom.SetStageMetersPerUnit(stage, 1.0)
                UsdPhysics.Scene.Define(stage, "/physicsScene")

                body = UsdGeom.Xform.Define(stage, "/World/Body")
                UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())

                collider = UsdGeom.Cube.Define(stage, "/World/Body/Collider")
                collider.CreateSizeAttr().Set(2.0)  # side length = 2.0 -> volume = 8.0
                collider_prim = collider.GetPrim()
                UsdPhysics.CollisionAPI.Apply(collider_prim)

                material = UsdShade.Material.Define(stage, "/World/Materials/Invalid")
                UsdPhysics.MaterialAPI.Apply(material.GetPrim()).CreateDensityAttr().Set(invalid_density)
                UsdShade.MaterialBindingAPI.Apply(collider_prim).Bind(material, materialPurpose="physics")

                builder = newton.ModelBuilder()
                with self.assertWarnsRegex(UserWarning, r"material density must be finite"):
                    result = builder.add_usd(stage)

                body_idx = result["path_body_map"]["/World/Body"]
                expected_mass = builder.default_shape_cfg.density * 8.0
                self.assertAlmostEqual(builder.body_mass[body_idx], expected_mass, places=4)

    @requires("pxr.Usd")
    def test_collider_massapi_invalid_mass_warns_and_uses_geometry(self):
        """Invalid non-fallback collider mass warns; the 0.0 fallback stays silent."""
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        def make_stage(collider_mass, collider_diag):
            stage = Usd.Stage.CreateInMemory()
            UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
            UsdGeom.SetStageMetersPerUnit(stage, 1.0)
            UsdPhysics.Scene.Define(stage, "/physicsScene")

            body = UsdGeom.Xform.Define(stage, "/World/Body")
            UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
            UsdPhysics.MassAPI.Apply(body.GetPrim())  # incomplete -> compute fallback

            collider = UsdGeom.Cube.Define(stage, "/World/Body/Collider")
            collider.CreateSizeAttr().Set(0.2)
            UsdPhysics.CollisionAPI.Apply(collider.GetPrim())
            collider_mass_api = UsdPhysics.MassAPI.Apply(collider.GetPrim())
            collider_mass_api.CreateMassAttr().Set(collider_mass)
            collider_mass_api.CreateDiagonalInertiaAttr().Set(collider_diag)
            return stage

        for invalid_mass in (-1.0, math.inf, math.nan):
            with self.subTest(mass=invalid_mass):
                with self.assertWarnsRegex(UserWarning, r"mass must be positive and finite"):
                    builder = newton.ModelBuilder()
                    result = builder.add_usd(make_stage(invalid_mass, Gf.Vec3f(0.1)))
                # The collider falls back to geometry-derived mass information.
                body_idx = result["path_body_map"]["/World/Body"]
                expected_mass = builder.default_shape_cfg.density * 0.2**3
                self.assertAlmostEqual(builder.body_mass[body_idx], expected_mass, places=4)

        # Invalid mass warns even when the authored diagonal inertia is the zero fallback.
        with self.assertWarnsRegex(UserWarning, r"mass must be positive and finite"):
            newton.ModelBuilder().add_usd(make_stage(-1.0, Gf.Vec3f(0.0)))

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            newton.ModelBuilder().add_usd(make_stage(0.0, Gf.Vec3f(0.1)))
        self.assertFalse([w for w in caught if "must be positive and finite" in str(w.message)])

    @requires("pxr.Usd")
    def test_massapi_invalid_diag_inertia_is_unspecified_and_warns(self):
        """Reject invalid body and collider moments, but clamp only relative rounding noise."""
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        cases = {"Control": None, "Negative": -1e-6, "Inf": math.inf, "NaN": math.nan, "Roundoff": -1e-15}
        invalid_paths = []
        for owner in ("Body", "Collider"):
            for name, moment in cases.items():
                path = f"/{owner}{name}"
                body = UsdGeom.Xform.Define(stage, path).GetPrim()
                UsdPhysics.RigidBodyAPI.Apply(body)
                api = UsdPhysics.MassAPI.Apply(body)
                cube = UsdGeom.Cube.Define(stage, f"{path}/Box")
                cube.CreateSizeAttr(0.2)
                UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
                if owner == "Collider":
                    api = UsdPhysics.MassAPI.Apply(cube.GetPrim())
                else:
                    api.CreateCenterOfMassAttr(Gf.Vec3f(0.01, 0.02, 0.03))
                api.CreateMassAttr(5.0)
                if moment is not None:
                    api.CreateDiagonalInertiaAttr(Gf.Vec3f(moment, 2e-6, 2e-6))
                    if name != "Roundoff":
                        invalid_paths.append(str(api.GetPrim().GetPath()))

        builder = newton.ModelBuilder()
        with self.assertWarnsRegex(
            newton.NewtonWarning, "diagonalInertia must have finite, nonnegative components"
        ) as w:
            indices = builder.add_usd(stage)["path_body_map"]
        self.assertCountEqual(
            [str(item.message).split(":")[0] for item in w.warnings if "diagonalInertia" in str(item.message)],
            invalid_paths,
        )
        for owner in ("Body", "Collider"):
            control = indices[f"/{owner}Control"]
            for name in cases:
                with self.subTest(owner=owner, case=name):
                    idx = indices[f"/{owner}{name}"]
                    self.assertAlmostEqual(builder.body_mass[idx], 5.0)
                    expected = np.diag([0, 2e-6, 2e-6]) if name == "Roundoff" else builder.body_inertia[control]
                    np.testing.assert_allclose(
                        np.asarray(builder.body_inertia[idx]).reshape(3, 3),
                        np.asarray(expected).reshape(3, 3),
                        rtol=1e-6,
                    )

    @requires("pxr.Usd")
    def test_massapi_blocked_attributes_are_unspecified(self):
        """Blocked MassAPI attributes resolve to no value and behave like unauthored ones."""
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        for name in ("Unauthored", "Blocked", "BlockedCom", "BlockedCollider"):
            body_path = f"/World/{name}"
            body = UsdGeom.Xform.Define(stage, body_path)
            UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
            mass_api = UsdPhysics.MassAPI.Apply(body.GetPrim())
            if name in ("Blocked", "BlockedCom"):
                mass_api.CreateMassAttr().Set(5.0)
                mass_api.CreateDensityAttr().Set(2000.0)
                mass_api.CreateDiagonalInertiaAttr().Set(Gf.Vec3f(1.0))
                mass_api.CreatePrincipalAxesAttr().Set(Gf.Quatf(1.0))
                blocked_attrs = [
                    mass_api.GetMassAttr(),
                    mass_api.GetDensityAttr(),
                    mass_api.GetDiagonalInertiaAttr(),
                    mass_api.GetPrincipalAxesAttr(),
                ]
                if name == "BlockedCom":
                    mass_api.CreateCenterOfMassAttr().Set(Gf.Vec3f(1.0, 0.0, 0.0))
                    blocked_attrs.append(mass_api.GetCenterOfMassAttr())
                for attr in blocked_attrs:
                    attr.Block()

            collider = UsdGeom.Cube.Define(stage, f"{body_path}/Collider")
            collider.CreateSizeAttr().Set(0.2)
            UsdPhysics.CollisionAPI.Apply(collider.GetPrim())
            if name == "BlockedCollider":
                collider_mass_api = UsdPhysics.MassAPI.Apply(collider.GetPrim())
                collider_mass_api.CreateMassAttr().Set(5.0)
                collider_mass_api.GetMassAttr().Block()

        builder = newton.ModelBuilder()
        result = builder.add_usd(stage)

        unauthored = result["path_body_map"]["/World/Unauthored"]
        for name in ("Blocked", "BlockedCom", "BlockedCollider"):
            body_idx = result["path_body_map"][f"/World/{name}"]
            self.assertAlmostEqual(builder.body_mass[body_idx], builder.body_mass[unauthored], places=6)
            np.testing.assert_allclose(
                builder.body_inertia[body_idx], builder.body_inertia[unauthored], atol=1e-6, rtol=1e-6
            )
            np.testing.assert_allclose(builder.body_com[body_idx], builder.body_com[unauthored], atol=1e-6, rtol=1e-6)

    @requires("pxr.Usd")
    def test_massapi_blocked_attribute_preserves_mass_precedence(self):
        """A blocked fallback must not let density rescale inertia when mass wins."""
        from pxr import Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        for name, block_principal_axes in (("Control", False), ("Blocked", True)):
            body_path = f"/World/{name}"
            body = UsdGeom.Xform.Define(stage, body_path)
            UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
            mass_api = UsdPhysics.MassAPI.Apply(body.GetPrim())
            mass_api.CreateMassAttr().Set(5.0)
            mass_api.CreateDensityAttr().Set(2000.0)
            if block_principal_axes:
                mass_api.CreatePrincipalAxesAttr().Block()

            collider = UsdGeom.Cube.Define(stage, f"{body_path}/Collider")
            collider.CreateSizeAttr().Set(0.2)
            UsdPhysics.CollisionAPI.Apply(collider.GetPrim())

        builder = newton.ModelBuilder()
        result = builder.add_usd(stage)

        control = result["path_body_map"]["/World/Control"]
        blocked = result["path_body_map"]["/World/Blocked"]
        self.assertAlmostEqual(builder.body_mass[blocked], builder.body_mass[control], places=6)
        np.testing.assert_allclose(builder.body_inertia[blocked], builder.body_inertia[control], atol=1e-6, rtol=1e-6)

    @requires("pxr.Usd")
    def test_massapi_invalid_scalar_values_warn(self):
        """Warn once per invalid mass or density and fall back to the same unmodified geometry."""
        from pxr import Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        expected = {}
        for owner, attribute in (("Body", "mass"), ("Body", "density"), ("Collider", "density")):
            for label, value in (("Negative", -1.0), ("Inf", math.inf), ("NaN", math.nan)):
                path = f"/{owner}_{attribute}_{label}"
                body = UsdGeom.Xform.Define(stage, path).GetPrim()
                UsdPhysics.RigidBodyAPI.Apply(body)
                UsdPhysics.MassAPI.Apply(body)
                cube = UsdGeom.Cube.Define(stage, f"{path}/Box")
                cube.CreateSizeAttr(0.2)
                UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
                prim = body if owner == "Body" else cube.GetPrim()
                if owner == "Collider":
                    UsdPhysics.MassAPI.Apply(prim)
                prim.GetAttribute(f"physics:{attribute}").Set(value)
                expected[path] = (
                    f"Body {path}: authored mass is not positive and finite"
                    if attribute == "mass"
                    else f"{prim.GetPath()}: authored MassAPI density must be positive and finite"
                )

        builder = newton.ModelBuilder()
        with self.assertWarns(newton.NewtonWarning) as caught:
            indices = builder.add_usd(stage)["path_body_map"]
        messages = [str(w.message) for w in caught.warnings if issubclass(w.category, newton.NewtonWarning)]
        self.assertEqual(len(messages), len(expected))
        mass = builder.default_shape_cfg.density * 0.2**3
        for path, warning in expected.items():
            with self.subTest(path=path):
                self.assertTrue(any(warning in message for message in messages), warning)
                idx = indices[path]
                self.assertAlmostEqual(builder.body_mass[idx], mass, places=5)
                np.testing.assert_allclose(
                    np.asarray(builder.body_inertia[idx]).reshape(3, 3), np.eye(3) * mass * 0.2**2 / 6, rtol=1e-6
                )

    @requires("pxr.Usd")
    def test_massapi_density_rescale_keeps_inverse_inertia_consistent(self):
        """Keep inertia and its inverse consistent when falling back to body density."""
        from pxr import Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        body = UsdGeom.Xform.Define(stage, "/World/Body")
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
        UsdPhysics.MassAPI.Apply(body.GetPrim()).CreateDensityAttr().Set(2000.0)

        # An invalid collider mass must fall back to the inherited body density.
        collider = UsdGeom.Cube.Define(stage, "/World/Body/Collider")
        collider.CreateSizeAttr().Set(0.2)
        UsdPhysics.CollisionAPI.Apply(collider.GetPrim())
        UsdPhysics.MassAPI.Apply(collider.GetPrim()).CreateMassAttr().Set(math.inf)

        builder = newton.ModelBuilder()
        with self.assertWarnsRegex(newton.NewtonWarning, "mass must be positive and finite"):
            result = builder.add_usd(stage)

        body_idx = result["path_body_map"]["/World/Body"]
        self.assertAlmostEqual(builder.body_mass[body_idx], 2000.0 * 0.2**3, places=4)
        inertia = np.array(builder.body_inertia[body_idx]).reshape(3, 3)
        inv_inertia = np.array(builder.body_inv_inertia[body_idx]).reshape(3, 3)
        np.testing.assert_allclose(inertia @ inv_inertia, np.eye(3), atol=1e-5, rtol=1e-5)

    @requires("pxr.Usd")
    def test_massapi_authored_mass_without_colliders_uses_small_sphere_inertia(self):
        """Authored mass without inertia or colliders gets OpenUSD's small-sphere inertia.

        Bodies with colliders keep the collider inertia scaled to the authored mass.
        """
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdPhysics.Scene.Define(stage, "/physicsScene")
        for name, mass, geometry, diagonal_inertia in (
            ("Bare", 2.0, None, None),
            ("VisualOnly", 1.0, "visual", None),
            ("Cube", 1.0, "collider", None),
            ("Authored", 1.0, None, Gf.Vec3f(1.0, 2.0, 3.0)),
            ("InvalidInertia", 1.0, None, Gf.Vec3f(-1.0, 1.0, 1.0)),
        ):
            body = UsdGeom.Xform.Define(stage, f"/World/{name}")
            UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
            mass_api = UsdPhysics.MassAPI.Apply(body.GetPrim())
            mass_api.CreateMassAttr().Set(mass)
            if diagonal_inertia is not None:
                mass_api.CreateDiagonalInertiaAttr().Set(diagonal_inertia)
            if geometry is not None:
                cube = UsdGeom.Cube.Define(stage, f"/World/{name}/Geom")
                cube.CreateSizeAttr().Set(2.0)
                if geometry == "collider":
                    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())

        builder = newton.ModelBuilder()
        with self.assertWarnsRegex(UserWarning, "diagonalInertia must have finite, nonnegative components"):
            result = builder.add_usd(stage)

        def inertia(name):
            return np.array(builder.body_inertia[result["path_body_map"][f"/World/{name}"]]).reshape(3, 3)

        # Solid sphere of radius 0.1 m: I = 0.4 * m * r**2.
        np.testing.assert_allclose(inertia("Bare"), np.eye(3) * 0.4 * 2.0 * 0.1**2, rtol=1e-6)
        np.testing.assert_allclose(inertia("VisualOnly"), np.eye(3) * 0.4 * 1.0 * 0.1**2, rtol=1e-6)
        # Solid cube of unit mass and edge 2: I = m * s**2 / 6.
        np.testing.assert_allclose(inertia("Cube"), np.eye(3) * 2.0**2 / 6.0, rtol=1e-5)
        np.testing.assert_allclose(np.diag(inertia("Authored")), [1.0, 2.0, 3.0], rtol=1e-6)
        # Invalid diagonal inertia is unspecified, as if only the mass were authored.
        np.testing.assert_allclose(inertia("InvalidInertia"), np.eye(3) * 0.4 * 1.0 * 0.1**2, rtol=1e-6)

    @requires("pxr.Usd")
    def test_massapi_authored_mass_without_inertia_scales_to_uniform_density(self):
        """Authored mass without inertia should produce inertia consistent with a uniform-density body.

        Two identical 0.1 [m] cube bodies that should both end up with 8 [kg]
        mass and inertia I_diag = (1/6) * m * s^2 [kg*m^2]:
          A - density 8000 [kg/m^3] on the collider shape
          B - mass 8 [kg] on the body only, inertia via scaling
        """
        from pxr import Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        density = 8000.0
        size = 0.1
        mass = density * size**3
        expected_i = (1.0 / 6.0) * mass * size**2

        def create_body(name):
            body = UsdGeom.Xform.Define(stage, f"/World/{name}")
            UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
            collider = UsdGeom.Cube.Define(stage, f"/World/{name}/Collider")
            collider.CreateSizeAttr().Set(size)
            UsdPhysics.CollisionAPI.Apply(collider.GetPrim())
            return body.GetPrim(), collider.GetPrim()

        # A: density on the collider shape derives mass and inertia.
        body_prim, collider_prim = create_body("A")
        UsdPhysics.MassAPI.Apply(body_prim)
        UsdPhysics.MassAPI.Apply(collider_prim).CreateDensityAttr().Set(density)

        # B: only mass authored on body, inertia scaled from shape accumulation.
        body_prim, _ = create_body("B")
        UsdPhysics.MassAPI.Apply(body_prim).CreateMassAttr().Set(mass)

        builder = newton.ModelBuilder()
        result = builder.add_usd(stage)
        idx_a = result["path_body_map"]["/World/A"]
        idx_b = result["path_body_map"]["/World/B"]

        for idx, name in ((idx_a, "A"), (idx_b, "B")):
            self.assertAlmostEqual(builder.body_mass[idx], mass, places=5, msg=f"Body {name} mass")
            inertia = np.array(builder.body_inertia[idx]).reshape(3, 3)
            np.testing.assert_allclose(
                np.diag(inertia), [expected_i] * 3, atol=1e-5, rtol=1e-5, err_msg=f"Body {name} inertia"
            )

    @requires("pxr.Usd")
    def test_massapi_authored_mass_scales_recorded_collider_inertia(self):
        """Scale recorded collider inertia from the recorded mass when only body mass is authored.

        A disabled collider with MassAPI routes the body through the recorded-collider fallback.
        Its inertia reflects the enabled 0.2 [m] cube's authored 2 [kg], not the 8 [kg] that
        default density gives the shape, so the authored 10 [kg] must rescale it from 2 [kg].
        """
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        body = UsdGeom.Xform.Define(stage, "/World/Body")
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
        UsdPhysics.MassAPI.Apply(body.GetPrim()).CreateMassAttr().Set(10.0)
        for name, mass, enabled in (("Collider", 2.0, True), ("DisabledCollider", 1.0, False)):
            collider = UsdGeom.Cube.Define(stage, f"/World/Body/{name}")
            collider.CreateSizeAttr().Set(0.2)
            UsdPhysics.CollisionAPI.Apply(collider.GetPrim()).CreateCollisionEnabledAttr().Set(enabled)
            UsdPhysics.MassAPI.Apply(collider.GetPrim()).CreateMassAttr().Set(mass)
            if not enabled:
                collider.AddTranslateOp().Set(Gf.Vec3d(0.4, 0.0, 0.0))

        builder = newton.ModelBuilder()
        result = builder.add_usd(stage)
        body_idx = result["path_body_map"]["/World/Body"]

        self.assertAlmostEqual(builder.body_mass[body_idx], 10.0, places=5)
        inertia = np.array(builder.body_inertia[body_idx]).reshape(3, 3)
        expected_i = (1.0 / 6.0) * 10.0 * 0.2**2
        np.testing.assert_allclose(inertia, np.diag([expected_i] * 3), atol=1e-6, rtol=1e-5)

    @requires("pxr.Usd")
    def test_massapi_partial_body_applies_axis_rotation_in_compute_callback(self):
        """Compute fallback must rotate cone/capsule/cylinder mass frame for non-Z axes."""
        from pxr import Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        body = UsdGeom.Xform.Define(stage, "/World/Body")
        body_prim = body.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(body_prim)
        # Partial body MassAPI requires geometry-derived properties.
        UsdPhysics.MassAPI.Apply(body_prim).CreateMassAttr().Set(1.0)

        # Cone inertia/computation is defined in the local +Z frame; use +X axis to require
        # axis correction in the callback mass_info.localRot.
        cone = UsdGeom.Cone.Define(stage, "/World/Body/Collider")
        cone.CreateRadiusAttr().Set(0.5)
        cone.CreateHeightAttr().Set(2.0)
        cone.CreateAxisAttr().Set(UsdGeom.Tokens.x)
        collider_prim = cone.GetPrim()
        UsdPhysics.CollisionAPI.Apply(collider_prim)

        builder = newton.ModelBuilder()
        result = builder.add_usd(stage)
        body_idx = result["path_body_map"]["/World/Body"]

        # For cone mass m=1, radius r=0.5, height h=2.0:
        # Ia = Iyy = Izz = 3/20*m*r^2 + 3/80*m*h^2 = 0.1875 (about transverse axes)
        # Ib = Ixx = 3/10*m*r^2 = 0.075 (about symmetry axis along +X)
        inertia = np.array(builder.body_inertia[body_idx]).reshape(3, 3)
        expected_diag = np.array([0.075, 0.1875, 0.1875], dtype=np.float32)
        np.testing.assert_allclose(np.diag(inertia), expected_diag, atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(
            inertia - np.diag(np.diag(inertia)),
            np.zeros((3, 3), dtype=np.float32),
            atol=1e-6,
        )

        # Cone COM should also rotate from local -Z to world -X.
        body_com = np.array(builder.body_com[body_idx], dtype=np.float32)
        np.testing.assert_allclose(body_com, np.array([-0.5, 0.0, 0.0], dtype=np.float32), atol=1e-5, rtol=1e-5)

    @requires("pxr.Usd")
    def test_massapi_body_mass_scales_collider_mass_properties(self):
        """An authored body mass rescales the colliders' own mass properties.

        Collider MassAPI values are in the collider prim's frame, also for axial shapes,
        including when the collider inherits a reflection from its body.
        """
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        axial = UsdGeom.Xform.Define(stage, "/World/Axial")
        UsdPhysics.RigidBodyAPI.Apply(axial.GetPrim())
        UsdPhysics.MassAPI.Apply(axial.GetPrim()).CreateMassAttr().Set(2.0)
        capsule = UsdGeom.Capsule.Define(stage, "/World/Axial/Collider")
        capsule.CreateRadiusAttr().Set(0.05)
        capsule.CreateHeightAttr().Set(0.2)
        capsule.CreateAxisAttr().Set(UsdGeom.Tokens.x)
        UsdPhysics.CollisionAPI.Apply(capsule.GetPrim())
        collider_mass = UsdPhysics.MassAPI.Apply(capsule.GetPrim())
        collider_mass.CreateMassAttr().Set(1.0)
        collider_mass.CreateDiagonalInertiaAttr().Set(Gf.Vec3f(0.01, 0.02, 0.03))
        collider_mass.CreateCenterOfMassAttr().Set(Gf.Vec3f(0.05, 0.0, 0.0))

        # Collider newton:inertia overrides its diagonal inertia; a zero-thickness shell keeps
        # its authored mass and inertia although its shell has no volume.
        names = ("Tensor", "Shell", "Mirrored", "MirroredBody")
        for name, geometry in zip(names, (UsdGeom.Cube, UsdGeom.Sphere, UsdGeom.Cube, UsdGeom.Cube), strict=True):
            body_prim = UsdGeom.Xform.Define(stage, f"/World/{name}").GetPrim()
            UsdPhysics.RigidBodyAPI.Apply(body_prim)
            collider_prim = geometry.Define(stage, f"/World/{name}/Collider").GetPrim()
            UsdPhysics.CollisionAPI.Apply(collider_prim)
            collider_mass = UsdPhysics.MassAPI.Apply(collider_prim)
            collider_mass.CreateMassAttr().Set(1.0)
            collider_mass.CreateDiagonalInertiaAttr().Set(Gf.Vec3f(0.5, 0.5, 0.5))
            collider_prim.AddAppliedSchema("NewtonMassAPI")
            if name == "Tensor":
                collider_prim.CreateAttribute("newton:inertia", Sdf.ValueTypeNames.DoubleArray).Set(
                    [0.1, 0.2, 0.3, 0.0, 0.0, 0.0]
                )
            elif name == "Shell":
                collider_prim.CreateAttribute("newton:massModel", Sdf.ValueTypeNames.Token).Set("shell")
                collider_prim.CreateAttribute("newton:shellThickness", Sdf.ValueTypeNames.Float).Set(0.0)
            elif name == "Mirrored":
                # A mirrored collider keeps its authored center of mass in its own frame.
                UsdGeom.Xformable(collider_prim).AddScaleOp().Set(Gf.Vec3f(-1.0, 1.0, 1.0))
                collider_mass.CreateCenterOfMassAttr().Set(Gf.Vec3f(0.0, 0.25, 0.0))
            else:
                # So does a collider that inherits a reflection and a scale from its body.
                UsdGeom.Xformable(body_prim).AddScaleOp().Set(Gf.Vec3f(-2.0, -2.0, -2.0))
                collider_mass.CreateCenterOfMassAttr().Set(Gf.Vec3f(0.25, 0.0, 0.0))

        builder = newton.ModelBuilder()
        result = builder.add_usd(stage)

        for name, com in (("Mirrored", [0.0, 0.25, 0.0]), ("MirroredBody", [-0.5, 0.0, 0.0])):
            idx = result["path_body_map"][f"/World/{name}"]
            np.testing.assert_allclose(np.array(builder.body_com[idx]), com, atol=1e-6, err_msg=name)
        diagonals = {"Tensor": [0.1, 0.2, 0.3], "Shell": [0.5] * 3, "Mirrored": [0.5] * 3, "MirroredBody": [0.5] * 3}
        for name, diagonal in diagonals.items():
            idx = result["path_body_map"][f"/World/{name}"]
            self.assertAlmostEqual(builder.body_mass[idx], 1.0, places=6, msg=name)
            np.testing.assert_allclose(
                np.array(builder.body_inertia[idx]).reshape(3, 3), np.diag(diagonal), atol=1e-6, err_msg=name
            )

        axial_idx = result["path_body_map"]["/World/Axial"]
        self.assertAlmostEqual(builder.body_mass[axial_idx], 2.0, places=6)
        np.testing.assert_allclose(np.array(builder.body_com[axial_idx]), [0.05, 0.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(
            np.array(builder.body_inertia[axial_idx]).reshape(3, 3), np.diag([0.02, 0.04, 0.06]), atol=1e-6
        )

    @requires("pxr.Usd")
    def test_massapi_partial_body_mesh_uses_cached_mesh_loading(self):
        """Mesh collider mass fallback should not reload the same USD mesh multiple times."""
        from pxr import Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        body = UsdGeom.Xform.Define(stage, "/World/Body")
        body_prim = body.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(body_prim)
        # Partial body MassAPI requires geometry-derived properties.
        UsdPhysics.MassAPI.Apply(body_prim).CreateMassAttr().Set(1.0)

        mesh = UsdGeom.Mesh.Define(stage, "/World/Body/Collider")
        mesh_prim = mesh.GetPrim()
        UsdPhysics.CollisionAPI.Apply(mesh_prim)

        # Closed tetrahedron mesh so inertia/mass can be derived.
        mesh.CreatePointsAttr().Set(
            [
                (-1.0, -1.0, -1.0),
                (1.0, -1.0, 1.0),
                (-1.0, 1.0, 1.0),
                (1.0, 1.0, -1.0),
            ]
        )
        mesh.CreateFaceVertexCountsAttr().Set([3, 3, 3, 3])
        mesh.CreateFaceVertexIndicesAttr().Set(
            [
                0,
                2,
                1,
                0,
                1,
                3,
                0,
                3,
                2,
                1,
                2,
                3,
            ]
        )

        import newton._src.utils.import_usd as import_usd_module  # noqa: PLC0415

        original_get_mesh = import_usd_module.usd.get_mesh
        get_mesh_call_count = 0

        def _counting_get_mesh(*args, **kwargs):
            nonlocal get_mesh_call_count
            get_mesh_call_count += 1
            return original_get_mesh(*args, **kwargs)

        with mock.patch(
            "newton._src.utils.import_usd.usd.get_mesh",
            side_effect=_counting_get_mesh,
        ):
            builder = newton.ModelBuilder()
            builder.add_usd(stage)

        self.assertEqual(get_mesh_call_count, 1)

    @requires("pxr.Usd")
    def test_massapi_partial_body_warns_and_skips_noncontributing_collider(self):
        """Fallback compute warns and skips colliders that cannot provide positive mass info."""
        from pxr import Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        body = UsdGeom.Xform.Define(stage, "/World/Body")
        body_prim = body.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(body_prim)
        # Partial body MassAPI -> triggers compute fallback.
        UsdPhysics.MassAPI.Apply(body_prim).CreateMassAttr().Set(1.0)

        collider = UsdGeom.Cube.Define(stage, "/World/Body/Collider")
        collider.CreateSizeAttr().Set(0.0)
        UsdPhysics.CollisionAPI.Apply(collider.GetPrim())
        # Intentionally no MassAPI and zero geometric size -> non-contributing collider.

        builder = newton.ModelBuilder()
        with self.assertWarnsRegex(UserWarning, r"Skipping collider .* mass aggregation"):
            builder.add_usd(stage)

    @requires("pxr.Usd")
    def test_contact_margin_parsing(self):
        """Test that newton:contactMargin is parsed into shape margin [m]."""
        from pxr import Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        UsdGeom.Xform.Define(stage, "/Articulation")
        body = UsdGeom.Xform.Define(stage, "/Articulation/Body")
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())

        collider1 = UsdGeom.Cube.Define(stage, "/Articulation/Body/Collider1")
        collider1_prim = collider1.GetPrim()
        collider1_prim.ApplyAPI("NewtonCollisionAPI")
        UsdPhysics.CollisionAPI.Apply(collider1_prim)
        collider1_prim.GetAttribute("newton:contactMargin").Set(0.05)

        collider2 = UsdGeom.Sphere.Define(stage, "/Articulation/Body/Collider2")
        collider2_prim = collider2.GetPrim()
        UsdPhysics.CollisionAPI.Apply(collider2_prim)

        builder = newton.ModelBuilder()
        builder.default_shape_cfg.margin = 1e-5
        builder.default_shape_cfg.gap = 0.01
        builder.rigid_gap = 0.01
        result = builder.add_usd(stage)
        model = builder.finalize()

        shape1_idx = result["path_shape_map"]["/Articulation/Body/Collider1"]
        shape2_idx = result["path_shape_map"]["/Articulation/Body/Collider2"]
        self.assertAlmostEqual(model.shape_margin.numpy()[shape1_idx], 0.05, places=4)
        self.assertAlmostEqual(model.shape_margin.numpy()[shape2_idx], 1e-5, places=6)

    @requires("pxr.Usd")
    def test_contact_gap_parsing(self):
        """Test that newton:contactGap is parsed into shape gap [m]."""
        from pxr import Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        UsdGeom.Xform.Define(stage, "/Articulation")
        body = UsdGeom.Xform.Define(stage, "/Articulation/Body")
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())

        collider1 = UsdGeom.Cube.Define(stage, "/Articulation/Body/Collider1")
        collider1_prim = collider1.GetPrim()
        collider1_prim.ApplyAPI("NewtonCollisionAPI")
        UsdPhysics.CollisionAPI.Apply(collider1_prim)
        collider1_prim.GetAttribute("newton:contactGap").Set(0.02)

        collider2 = UsdGeom.Sphere.Define(stage, "/Articulation/Body/Collider2")
        collider2_prim = collider2.GetPrim()
        UsdPhysics.CollisionAPI.Apply(collider2_prim)

        builder = newton.ModelBuilder()
        builder.default_shape_cfg.margin = 0.0
        builder.default_shape_cfg.gap = 0.01
        builder.rigid_gap = 0.01
        result = builder.add_usd(stage)
        model = builder.finalize()

        shape1_idx = result["path_shape_map"]["/Articulation/Body/Collider1"]
        shape2_idx = result["path_shape_map"]["/Articulation/Body/Collider2"]
        self.assertAlmostEqual(model.shape_gap.numpy()[shape1_idx], 0.02, places=4)
        self.assertAlmostEqual(model.shape_gap.numpy()[shape2_idx], 0.01, places=4)

    @requires("pxr.Usd")
    def test_contact_response_parsing(self):
        """Test ke/kd/kf/ka parsed from NewtonMaterialAPI on bound material."""
        from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        # Material with all contact response attrs authored
        mat_all = UsdShade.Material.Define(stage, "/Materials/AllAuthored")
        mat_all_prim = mat_all.GetPrim()
        mat_all_prim.ApplyAPI("NewtonMaterialAPI")
        UsdPhysics.MaterialAPI.Apply(mat_all_prim)
        mat_all_prim.GetAttribute("newton:contactStiffness").Set(5000.0)
        mat_all_prim.GetAttribute("newton:contactDamping").Set(200.0)
        mat_all_prim.GetAttribute("newton:contactFrictionGain").Set(800.0)
        mat_all_prim.GetAttribute("newton:contactAdhesion").Set(0.01)

        # Material with only ke/kd authored (kf/ka use builder defaults)
        mat_partial = UsdShade.Material.Define(stage, "/Materials/PartialAuthored")
        mat_partial_prim = mat_partial.GetPrim()
        mat_partial_prim.ApplyAPI("NewtonMaterialAPI")
        UsdPhysics.MaterialAPI.Apply(mat_partial_prim)
        mat_partial_prim.GetAttribute("newton:contactStiffness").Set(3000.0)
        mat_partial_prim.GetAttribute("newton:contactDamping").Set(150.0)

        UsdGeom.Xform.Define(stage, "/Articulation")
        body = UsdGeom.Xform.Define(stage, "/Articulation/Body")
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())

        # Shape bound to full material
        col1 = UsdGeom.Cube.Define(stage, "/Articulation/Body/ColAll")
        col1_prim = col1.GetPrim()
        UsdPhysics.CollisionAPI.Apply(col1_prim)
        UsdShade.MaterialBindingAPI.Apply(col1_prim).Bind(mat_all, "physics")

        # Shape bound to partial material
        col2 = UsdGeom.Cube.Define(stage, "/Articulation/Body/ColPartial")
        col2_prim = col2.GetPrim()
        UsdPhysics.CollisionAPI.Apply(col2_prim)
        UsdShade.MaterialBindingAPI.Apply(col2_prim).Bind(mat_partial, "physics")

        # Shape with no material binding
        col3 = UsdGeom.Cube.Define(stage, "/Articulation/Body/ColNone")
        col3_prim = col3.GetPrim()
        UsdPhysics.CollisionAPI.Apply(col3_prim)

        builder = newton.ModelBuilder()
        result = builder.add_usd(stage)
        model = builder.finalize()

        idx_all = result["path_shape_map"]["/Articulation/Body/ColAll"]
        idx_partial = result["path_shape_map"]["/Articulation/Body/ColPartial"]
        idx_none = result["path_shape_map"]["/Articulation/Body/ColNone"]

        # Full material: all four attrs from material
        self.assertAlmostEqual(model.shape_material_ke.numpy()[idx_all], 5000.0, places=1)
        self.assertAlmostEqual(model.shape_material_kd.numpy()[idx_all], 200.0, places=1)
        self.assertAlmostEqual(model.shape_material_kf.numpy()[idx_all], 800.0, places=1)
        self.assertAlmostEqual(model.shape_material_ka.numpy()[idx_all], 0.01, places=4)

        # Partial material: ke/kd from material, kf/ka from builder defaults
        self.assertAlmostEqual(model.shape_material_ke.numpy()[idx_partial], 3000.0, places=1)
        self.assertAlmostEqual(model.shape_material_kd.numpy()[idx_partial], 150.0, places=1)
        self.assertAlmostEqual(model.shape_material_kf.numpy()[idx_partial], builder.default_shape_cfg.kf, places=1)
        self.assertAlmostEqual(model.shape_material_ka.numpy()[idx_partial], builder.default_shape_cfg.ka, places=4)

        # No material: all from builder defaults
        self.assertAlmostEqual(model.shape_material_ke.numpy()[idx_none], builder.default_shape_cfg.ke, places=1)
        self.assertAlmostEqual(model.shape_material_kd.numpy()[idx_none], builder.default_shape_cfg.kd, places=1)
        self.assertAlmostEqual(model.shape_material_kf.numpy()[idx_none], builder.default_shape_cfg.kf, places=1)
        self.assertAlmostEqual(model.shape_material_ka.numpy()[idx_none], builder.default_shape_cfg.ka, places=4)

    @requires("pxr.Usd")
    def test_contact_response_inf_sentinel(self):
        """Test that -inf authored on material attrs yields builder defaults."""
        from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        mat = UsdShade.Material.Define(stage, "/Materials/InfMat")
        mat_prim = mat.GetPrim()
        mat_prim.ApplyAPI("NewtonMaterialAPI")
        UsdPhysics.MaterialAPI.Apply(mat_prim)
        mat_prim.GetAttribute("newton:contactStiffness").Set(float("-inf"))
        mat_prim.GetAttribute("newton:contactDamping").Set(float("-inf"))
        mat_prim.GetAttribute("newton:contactFrictionGain").Set(float("-inf"))
        mat_prim.GetAttribute("newton:contactAdhesion").Set(float("-inf"))

        UsdGeom.Xform.Define(stage, "/Articulation")
        body = UsdGeom.Xform.Define(stage, "/Articulation/Body")
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())

        col = UsdGeom.Cube.Define(stage, "/Articulation/Body/Col")
        col_prim = col.GetPrim()
        UsdPhysics.CollisionAPI.Apply(col_prim)
        UsdShade.MaterialBindingAPI.Apply(col_prim).Bind(mat, "physics")

        builder = newton.ModelBuilder()
        result = builder.add_usd(stage)
        model = builder.finalize()

        idx = result["path_shape_map"]["/Articulation/Body/Col"]
        self.assertAlmostEqual(model.shape_material_ke.numpy()[idx], builder.default_shape_cfg.ke, places=1)
        self.assertAlmostEqual(model.shape_material_kd.numpy()[idx], builder.default_shape_cfg.kd, places=1)
        self.assertAlmostEqual(model.shape_material_kf.numpy()[idx], builder.default_shape_cfg.kf, places=1)
        self.assertAlmostEqual(model.shape_material_ka.numpy()[idx], builder.default_shape_cfg.ka, places=4)

    @requires("pxr.Usd")
    def test_contact_response_legacy_shape_fallback(self):
        """Test deprecated newton:contact_ke/kd/kf/ka on shape prim with exact warnings."""
        from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        # Material with NO contact response attrs
        mat_plain = UsdShade.Material.Define(stage, "/Materials/PlainMat")
        mat_plain_prim = mat_plain.GetPrim()
        mat_plain_prim.ApplyAPI("NewtonMaterialAPI")
        UsdPhysics.MaterialAPI.Apply(mat_plain_prim)

        # Material WITH all contact attrs authored
        mat_authored = UsdShade.Material.Define(stage, "/Materials/AuthoredMat")
        mat_authored_prim = mat_authored.GetPrim()
        mat_authored_prim.ApplyAPI("NewtonMaterialAPI")
        UsdPhysics.MaterialAPI.Apply(mat_authored_prim)
        mat_authored_prim.GetAttribute("newton:contactStiffness").Set(4000.0)
        mat_authored_prim.GetAttribute("newton:contactDamping").Set(100.0)
        mat_authored_prim.GetAttribute("newton:contactFrictionGain").Set(600.0)
        mat_authored_prim.GetAttribute("newton:contactAdhesion").Set(0.02)

        UsdGeom.Xform.Define(stage, "/Articulation")
        body = UsdGeom.Xform.Define(stage, "/Articulation/Body")
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())

        # Legacy ke/kd/kf/ka on shape, plain material -> legacy used as fallback
        col_legacy = UsdGeom.Cube.Define(stage, "/Articulation/Body/ColLegacy")
        col_legacy_prim = col_legacy.GetPrim()
        UsdPhysics.CollisionAPI.Apply(col_legacy_prim)
        UsdShade.MaterialBindingAPI.Apply(col_legacy_prim).Bind(mat_plain, "physics")
        col_legacy_prim.CreateAttribute("newton:contact_ke", Sdf.ValueTypeNames.Float).Set(9999.0)
        col_legacy_prim.CreateAttribute("newton:contact_kd", Sdf.ValueTypeNames.Float).Set(777.0)
        col_legacy_prim.CreateAttribute("newton:contact_kf", Sdf.ValueTypeNames.Float).Set(500.0)
        col_legacy_prim.CreateAttribute("newton:contact_ka", Sdf.ValueTypeNames.Float).Set(0.05)

        # Legacy on shape AND material authored -> material wins over legacy
        col_both = UsdGeom.Cube.Define(stage, "/Articulation/Body/ColBoth")
        col_both_prim = col_both.GetPrim()
        UsdPhysics.CollisionAPI.Apply(col_both_prim)
        UsdShade.MaterialBindingAPI.Apply(col_both_prim).Bind(mat_authored, "physics")
        col_both_prim.CreateAttribute("newton:contact_ke", Sdf.ValueTypeNames.Float).Set(1111.0)
        col_both_prim.CreateAttribute("newton:contact_kd", Sdf.ValueTypeNames.Float).Set(222.0)
        col_both_prim.CreateAttribute("newton:contact_kf", Sdf.ValueTypeNames.Float).Set(333.0)
        col_both_prim.CreateAttribute("newton:contact_ka", Sdf.ValueTypeNames.Float).Set(0.09)

        builder = newton.ModelBuilder()
        with warnings.catch_warnings(record=True) as w:
            # Record only the deprecation warnings this test asserts on; leave every
            # other warning subject to the ambient policy so --strict-warnings still
            # fails on an unexpected newton.* warning here.
            warnings.filterwarnings("always", category=DeprecationWarning)
            result = builder.add_usd(stage)
            dep_warnings = [x for x in w if issubclass(x.category, DeprecationWarning)]
            dep_msgs = [str(x.message) for x in dep_warnings]

        model = builder.finalize()

        idx_legacy = result["path_shape_map"]["/Articulation/Body/ColLegacy"]
        idx_both = result["path_shape_map"]["/Articulation/Body/ColBoth"]

        # Legacy fallback used when material has no contact attrs
        self.assertAlmostEqual(model.shape_material_ke.numpy()[idx_legacy], 9999.0, places=1)
        self.assertAlmostEqual(model.shape_material_kd.numpy()[idx_legacy], 777.0, places=1)
        self.assertAlmostEqual(model.shape_material_kf.numpy()[idx_legacy], 500.0, places=1)
        self.assertAlmostEqual(model.shape_material_ka.numpy()[idx_legacy], 0.05, places=4)

        # Material value wins over legacy attr
        self.assertAlmostEqual(model.shape_material_ke.numpy()[idx_both], 4000.0, places=1)
        self.assertAlmostEqual(model.shape_material_kd.numpy()[idx_both], 100.0, places=1)
        self.assertAlmostEqual(model.shape_material_kf.numpy()[idx_both], 600.0, places=1)
        self.assertAlmostEqual(model.shape_material_ka.numpy()[idx_both], 0.02, places=4)

        # Each legacy attr emits an exact migration message naming its replacement;
        # both shapes author all four, so each message must appear exactly twice.
        legacy_to_material = {
            "newton:contact_ke": "newton:contactStiffness",
            "newton:contact_kd": "newton:contactDamping",
            "newton:contact_kf": "newton:contactFrictionGain",
            "newton:contact_ka": "newton:contactAdhesion",
        }
        for legacy_attr, material_attr in legacy_to_material.items():
            expected_msg = (
                f"'{legacy_attr}' on shape prim is deprecated; "
                f"author '{material_attr}' on the bound NewtonMaterialAPI material instead."
            )
            self.assertEqual(
                dep_msgs.count(expected_msg), 2, f"expected exactly two {legacy_attr!r} deprecation warnings"
            )

    @requires("pxr.Usd")
    def test_contact_response_solref_over_material(self):
        """Test per-geom mjc:solref fills ke/kd only when SolverMuJoCo would rebuild solref from them."""
        from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

        from newton._src.usd.schemas import SchemaResolverMjc, SchemaResolverNewton  # noqa: PLC0415

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        mat = UsdShade.Material.Define(stage, "/Materials/Mat")
        mat_prim = mat.GetPrim()
        mat_prim.ApplyAPI("NewtonMaterialAPI")
        UsdPhysics.MaterialAPI.Apply(mat_prim)
        mat_prim.GetAttribute("newton:contactStiffness").Set(4000.0)
        mat_prim.GetAttribute("newton:contactDamping").Set(100.0)

        UsdGeom.Xform.Define(stage, "/Articulation")
        body = UsdGeom.Xform.Define(stage, "/Articulation/Body")
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())

        col = UsdGeom.Cube.Define(stage, "/Articulation/Body/Col")
        col_prim = col.GetPrim()
        UsdPhysics.CollisionAPI.Apply(col_prim)
        UsdShade.MaterialBindingAPI.Apply(col_prim).Bind(mat, "physics")
        col_prim.CreateAttribute("mjc:solref", Sdf.ValueTypeNames.DoubleArray).Set([0.01, 0.5])

        bare = UsdGeom.Cube.Define(stage, "/Articulation/Body/Bare")
        UsdPhysics.CollisionAPI.Apply(bare.GetPrim())
        bare.GetPrim().CreateAttribute("mjc:solref", Sdf.ValueTypeNames.DoubleArray).Set([0.01, 0.5])

        # An explicit selector takes this collider out of raw mode despite its mjc:solref.
        explicit = UsdGeom.Cube.Define(stage, "/Articulation/Body/ExplicitDefault").GetPrim()
        UsdPhysics.CollisionAPI.Apply(explicit)
        explicit.CreateAttribute("mjc:solref", Sdf.ValueTypeNames.DoubleArray).Set([0.01, 0.5])
        explicit.CreateAttribute("newton:mujoco:solref_mode", Sdf.ValueTypeNames.Int).Set(SOLREF_MODE_MJCF_DEFAULT)

        # With the MuJoCo attributes registered the shapes are in SOLREF_MODE_RAW: SolverMuJoCo
        # uses the raw solref, and its per-unit-mass gains (40000 / 200) are not stored in the
        # force-space fields. The material applies, or the builder defaults without one.
        builder = newton.ModelBuilder()
        SolverMuJoCo.register_custom_attributes(builder)
        result = builder.add_usd(stage, schema_resolvers=[SchemaResolverMjc(), SchemaResolverNewton()])
        model = builder.finalize()
        idx = result["path_shape_map"]["/Articulation/Body/Col"]
        bare_idx = result["path_shape_map"]["/Articulation/Body/Bare"]

        self.assertAlmostEqual(model.shape_material_ke.numpy()[idx], 4000.0, places=1)
        self.assertAlmostEqual(model.shape_material_kd.numpy()[idx], 100.0, places=1)
        self.assertAlmostEqual(model.shape_material_ke.numpy()[bare_idx], builder.default_shape_cfg.ke, places=1)
        self.assertAlmostEqual(model.shape_material_kd.numpy()[bare_idx], builder.default_shape_cfg.kd, places=1)
        for shape in (idx, bare_idx):
            self.assertEqual(model.mujoco.solref_mode.numpy()[shape], SOLREF_MODE_RAW)
            assert_np_equal(model.mujoco.solref.numpy()[shape], np.array([0.01, 0.5]), tol=1e-6)
        self.assertAlmostEqual(model.shape_material_kf.numpy()[idx], builder.default_shape_cfg.kf, places=1)
        self.assertAlmostEqual(model.shape_material_ka.numpy()[idx], builder.default_shape_cfg.ka, places=4)

        # Outside raw mode SolverMuJoCo rebuilds solref from ke/kd, so they keep the solref-derived values.
        explicit_idx = result["path_shape_map"]["/Articulation/Body/ExplicitDefault"]
        self.assertEqual(model.mujoco.solref_mode.numpy()[explicit_idx], SOLREF_MODE_MJCF_DEFAULT)
        self.assertAlmostEqual(model.shape_material_ke.numpy()[explicit_idx], 1.0 / (0.01**2 * 0.5**2), places=1)
        self.assertAlmostEqual(model.shape_material_kd.numpy()[explicit_idx], 2.0 / 0.01, places=1)

        # Without solref_mode, SolverMuJoCo rebuilds solref from ke/kd, so the solref-derived
        # values of the MuJoCo resolver still win over the material.
        builder_legacy = newton.ModelBuilder()
        result_legacy = builder_legacy.add_usd(stage, schema_resolvers=[SchemaResolverMjc(), SchemaResolverNewton()])
        self.assertNotIn("mujoco:solref_mode", builder_legacy.custom_attributes)
        for path in ("/Articulation/Body/Col", "/Articulation/Body/Bare"):
            legacy_idx = result_legacy["path_shape_map"][path]
            self.assertAlmostEqual(builder_legacy.shape_material_ke[legacy_idx], 1.0 / (0.01**2 * 0.5**2), places=1)
            self.assertAlmostEqual(builder_legacy.shape_material_kd[legacy_idx], 2.0 / 0.01, places=1)

        # Newton resolver first -> material wins over solref
        builder2 = newton.ModelBuilder()
        SolverMuJoCo.register_custom_attributes(builder2)
        result2 = builder2.add_usd(stage, schema_resolvers=[SchemaResolverNewton(), SchemaResolverMjc()])
        model2 = builder2.finalize()
        idx2 = result2["path_shape_map"]["/Articulation/Body/Col"]

        self.assertAlmostEqual(model2.shape_material_ke.numpy()[idx2], 4000.0, places=1)
        self.assertAlmostEqual(model2.shape_material_kd.numpy()[idx2], 100.0, places=1)

    @requires("pxr.Usd")
    def test_mimic_constraint_parsing(self):
        """Verify NewtonMimicAPI is parsed into joint-owned mimic metadata."""
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        articulation = UsdGeom.Xform.Define(stage, "/World/Articulation")
        UsdPhysics.ArticulationRootAPI.Apply(articulation.GetPrim())

        root = UsdGeom.Xform.Define(stage, "/World/Articulation/Root")
        UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
        link1 = UsdGeom.Xform.Define(stage, "/World/Articulation/Link1")
        UsdPhysics.RigidBodyAPI.Apply(link1.GetPrim())
        link2 = UsdGeom.Xform.Define(stage, "/World/Articulation/Link2")
        UsdPhysics.RigidBodyAPI.Apply(link2.GetPrim())

        fixed = UsdPhysics.FixedJoint.Define(stage, "/World/Articulation/RootToWorld")
        fixed.CreateBody0Rel().SetTargets([root.GetPath()])
        fixed.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        fixed.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        fixed.CreateLocalRot0Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        fixed.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))

        joint1 = UsdPhysics.RevoluteJoint.Define(stage, "/World/Articulation/Joint1")
        joint1.CreateBody0Rel().SetTargets([root.GetPath()])
        joint1.CreateBody1Rel().SetTargets([link1.GetPath()])
        joint1.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        joint1.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        joint1.CreateLocalRot0Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        joint1.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        joint1.CreateAxisAttr().Set("Z")

        joint2 = UsdPhysics.RevoluteJoint.Define(stage, "/World/Articulation/Joint2")
        joint2.CreateBody0Rel().SetTargets([link1.GetPath()])
        joint2.CreateBody1Rel().SetTargets([link2.GetPath()])
        joint2.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        joint2.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        joint2.CreateLocalRot0Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        joint2.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        joint2.CreateAxisAttr().Set("Z")
        joint2_prim = joint2.GetPrim()
        joint2_prim.ApplyAPI("NewtonMimicAPI")
        joint2_prim.GetRelationship("newton:mimicJoint").SetTargets([joint1.GetPrim().GetPath()])
        joint2_prim.GetAttribute("newton:mimicCoef0").Set(0.5)
        joint2_prim.GetAttribute("newton:mimicCoef1").Set(2.0)

        builder = newton.ModelBuilder()
        result = builder.add_usd(stage)
        model = builder.finalize()

        path_joint_map = result["path_joint_map"]
        joint1_idx = path_joint_map["/World/Articulation/Joint1"]
        joint2_idx = path_joint_map["/World/Articulation/Joint2"]
        self.assertEqual(model.joint_mimic_joint.numpy()[joint2_idx], joint1_idx)
        # newton:mimicCoef0 is authored in degrees for an angular follower; Newton
        # mimic metadata uses joint coordinates, so it arrives in radians.
        self.assertAlmostEqual(model.joint_mimic_coeffs.numpy()[joint2_idx, 0], math.radians(0.5), places=6)
        # coef1 is dimensionless and is passed through unscaled.
        self.assertAlmostEqual(model.joint_mimic_coeffs.numpy()[joint2_idx, 1], 2.0, places=5)

    @requires("pxr.Usd")
    def test_mimic_coef0_units_follow_the_follower_joint(self):
        """newton:mimicCoef0 is degrees for an angular follower and distance for a linear one.

        NewtonMimicAPI documents the offset in the follower's position units. Newton mimic
        constraints operate on joint coordinates, so an angular follower is converted to
        radians while a prismatic one passes through. The leader's type is irrelevant.
        """
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        def build(leader_cls, follower_cls):
            stage = Usd.Stage.CreateInMemory()
            UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
            UsdGeom.SetStageMetersPerUnit(stage, 1.0)
            UsdPhysics.Scene.Define(stage, "/physicsScene")

            root = UsdGeom.Xform.Define(stage, "/World/Root").GetPrim()
            UsdPhysics.ArticulationRootAPI.Apply(root)
            links = []
            for name in ("Link1", "Link2"):
                link = UsdGeom.Cube.Define(stage, f"/World/Root/{name}").GetPrim()
                UsdPhysics.RigidBodyAPI.Apply(link)
                UsdPhysics.CollisionAPI.Apply(link)
                links.append(link)

            def joint(joint_cls, path, body0, body1):
                j = joint_cls.Define(stage, path)
                if body0 is not None:
                    j.CreateBody0Rel().SetTargets([body0.GetPath()])
                j.CreateBody1Rel().SetTargets([body1.GetPath()])
                j.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
                j.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
                j.CreateLocalRot0Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
                j.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
                j.CreateAxisAttr().Set("Z")
                return j

            leader = joint(leader_cls, "/World/Root/Leader", root, links[0])
            follower = joint(follower_cls, "/World/Root/Follower", links[0], links[1])
            prim = follower.GetPrim()
            prim.ApplyAPI("NewtonMimicAPI")
            prim.GetRelationship("newton:mimicJoint").SetTargets([leader.GetPrim().GetPath()])
            prim.GetAttribute("newton:mimicCoef0").Set(0.5)

            builder = newton.ModelBuilder()
            builder.add_usd(stage)
            return builder.finalize()

        revolute = UsdPhysics.RevoluteJoint
        prismatic = UsdPhysics.PrismaticJoint

        # Cross the pairs so a conversion keyed on the leader would fail here.
        for leader_cls, follower_cls, expected in (
            (revolute, revolute, math.radians(0.5)),
            (prismatic, revolute, math.radians(0.5)),
            (prismatic, prismatic, 0.5),
            (revolute, prismatic, 0.5),
        ):
            with self.subTest(leader=leader_cls.__name__, follower=follower_cls.__name__):
                model = build(leader_cls, follower_cls)
                followers = np.flatnonzero(model.joint_mimic_joint.numpy() >= 0)
                self.assertEqual(len(followers), 1)
                self.assertAlmostEqual(model.joint_mimic_coeffs.numpy()[followers[0], 0], expected, places=6)

    @requires("pxr.Usd")
    def test_mimic_rejects_dimension_change_from_joint_merging(self):
        """Reject a scalar leader when joint merging makes the follower multi-DOF.

        Single-DOF prims sharing a body pair are merged into one D6 joint, so the
        follower has two coordinates while the leader has one.
        """
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        root = UsdGeom.Xform.Define(stage, "/World/Root").GetPrim()
        UsdPhysics.ArticulationRootAPI.Apply(root)
        links = []
        for name in ("Link1", "Link2"):
            link = UsdGeom.Cube.Define(stage, f"/World/Root/{name}").GetPrim()
            UsdPhysics.RigidBodyAPI.Apply(link)
            UsdPhysics.CollisionAPI.Apply(link)
            links.append(link)

        def joint(joint_cls, path, body0, body1, axis):
            j = joint_cls.Define(stage, path)
            j.CreateBody0Rel().SetTargets([body0.GetPath()])
            j.CreateBody1Rel().SetTargets([body1.GetPath()])
            j.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
            j.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
            j.CreateLocalRot0Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
            j.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
            j.CreateAxisAttr().Set(axis)
            return j

        leader = joint(UsdPhysics.RevoluteJoint, "/World/Root/Leader", root, links[0], "Z")
        # Two single-DOF prims on the same body pair are merged into one D6.
        follower = joint(UsdPhysics.RevoluteJoint, "/World/Root/Follower", links[0], links[1], "Z")
        joint(UsdPhysics.PrismaticJoint, "/World/Root/FollowerSlide", links[0], links[1], "X")

        prim = follower.GetPrim()
        prim.ApplyAPI("NewtonMimicAPI")
        prim.GetRelationship("newton:mimicJoint").SetTargets([leader.GetPrim().GetPath()])
        prim.GetAttribute("newton:mimicCoef0").Set(0.5)

        builder = newton.ModelBuilder()
        with self.assertWarnsRegex(UserWarning, "merged into a multi-DOF joint"):
            with self.assertRaisesRegex(ValueError, "matching position and velocity dimensions"):
                builder.add_usd(stage)

    @requires("pxr.Usd")
    def test_mimic_coef0_warns_for_multi_dof_follower(self):
        """Warn and preserve the offset for a supported D6 follower with mixed coordinate units."""
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        root = UsdGeom.Xform.Define(stage, "/World/Root").GetPrim()
        UsdPhysics.ArticulationRootAPI.Apply(root)
        links = []
        for name in ("Link1", "Link2"):
            link = UsdGeom.Cube.Define(stage, f"/World/Root/{name}").GetPrim()
            UsdPhysics.RigidBodyAPI.Apply(link)
            UsdPhysics.CollisionAPI.Apply(link)
            links.append(link)

        def joint(path, body0, body1):
            j = UsdPhysics.Joint.Define(stage, path)
            j.CreateBody0Rel().SetTargets([body0.GetPath()])
            j.CreateBody1Rel().SetTargets([body1.GetPath()])
            j.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
            j.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
            j.CreateLocalRot0Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
            j.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
            for axis in ("transX", "transY", "transZ", "rotX", "rotY", "rotZ"):
                limit = UsdPhysics.LimitAPI.Apply(j.GetPrim(), axis)
                free = axis in ("transX", "rotZ")
                limit.CreateLowAttr().Set(-1.0 if free else 0.0)
                limit.CreateHighAttr().Set(1.0 if free else 0.0)
            return j

        leader = joint("/World/Root/Leader", root, links[0])
        follower = joint("/World/Root/Follower", links[0], links[1])
        prim = follower.GetPrim()
        prim.ApplyAPI("NewtonMimicAPI")
        prim.GetRelationship("newton:mimicJoint").SetTargets([leader.GetPrim().GetPath()])
        prim.GetAttribute("newton:mimicCoef0").Set(0.5)

        builder = newton.ModelBuilder()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = builder.add_usd(stage)
        model = builder.finalize()

        # Mixed linear/angular coordinates have no single scalar unit for the offset.
        leader_idx = result["path_joint_map"]["/World/Root/Leader"]
        follower_idx = result["path_joint_map"]["/World/Root/Follower"]
        self.assertEqual(builder.joint_type[follower_idx], newton.JointType.D6)
        self.assertEqual(builder.joint_dof_dim[follower_idx], (1, 1))
        self.assertEqual(model.joint_mimic_joint.numpy()[follower_idx], leader_idx)
        self.assertAlmostEqual(model.joint_mimic_coeffs.numpy()[follower_idx, 0], 0.5, places=6)
        self.assertTrue(
            any("no defined unit" in str(w.message) for w in caught),
            "expected a warning that the offset has no defined unit for a multi-DOF follower",
        )

    @requires("pxr.Usd")
    def test_mjc_equality_joint_parsing(self):
        """Test that MjcEqualityJointAPI on a joint is parsed into an equality constraint."""
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        articulation = UsdGeom.Xform.Define(stage, "/World/Articulation")
        UsdPhysics.ArticulationRootAPI.Apply(articulation.GetPrim())

        root = UsdGeom.Xform.Define(stage, "/World/Articulation/Root")
        UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
        link1 = UsdGeom.Xform.Define(stage, "/World/Articulation/Link1")
        UsdPhysics.RigidBodyAPI.Apply(link1.GetPrim())
        link2 = UsdGeom.Xform.Define(stage, "/World/Articulation/Link2")
        UsdPhysics.RigidBodyAPI.Apply(link2.GetPrim())

        fixed = UsdPhysics.FixedJoint.Define(stage, "/World/Articulation/RootToWorld")
        fixed.CreateBody0Rel().SetTargets([root.GetPath()])
        fixed.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        fixed.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        fixed.CreateLocalRot0Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        fixed.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))

        joint1 = UsdPhysics.RevoluteJoint.Define(stage, "/World/Articulation/Joint1")
        joint1.CreateBody0Rel().SetTargets([root.GetPath()])
        joint1.CreateBody1Rel().SetTargets([link1.GetPath()])
        joint1.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        joint1.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        joint1.CreateLocalRot0Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        joint1.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        joint1.CreateAxisAttr().Set("Z")

        joint2 = UsdPhysics.RevoluteJoint.Define(stage, "/World/Articulation/Joint2")
        joint2.CreateBody0Rel().SetTargets([link1.GetPath()])
        joint2.CreateBody1Rel().SetTargets([link2.GetPath()])
        joint2.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        joint2.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        joint2.CreateLocalRot0Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        joint2.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        joint2.CreateAxisAttr().Set("Z")

        joint1_prim = joint1.GetPrim()
        joint1_prim.SetMetadata("apiSchemas", Sdf.TokenListOp.Create(prependedItems=["MjcEqualityJointAPI"]))
        joint1_prim.CreateRelationship("mjc:target").SetTargets([joint2.GetPrim().GetPath()])

        joint2_prim = joint2.GetPrim()
        joint2_prim.SetMetadata("apiSchemas", Sdf.TokenListOp.Create(prependedItems=["MjcEqualityJointAPI"]))
        joint2_prim.CreateRelationship("mjc:target").SetTargets([joint1.GetPrim().GetPath()])
        joint2_prim.CreateAttribute("mjc:coef0", Sdf.ValueTypeNames.Double).Set(0.5)
        joint2_prim.CreateAttribute("mjc:coef1", Sdf.ValueTypeNames.Double).Set(1.5)
        joint2_prim.CreateAttribute("mjc:coef2", Sdf.ValueTypeNames.Double).Set(0.1)
        joint2_prim.CreateAttribute("mjc:coef3", Sdf.ValueTypeNames.Double).Set(0.05)
        joint2_prim.CreateAttribute("mjc:coef4", Sdf.ValueTypeNames.Double).Set(0.02)
        joint2_prim.CreateAttribute("mjc:solref", Sdf.ValueTypeNames.DoubleArray).Set([0.03, 0.8])
        joint2_prim.CreateAttribute("mjc:solimp", Sdf.ValueTypeNames.DoubleArray).Set([0.8, 0.9, 0.002, 0.6, 3.0])

        builder = newton.ModelBuilder()
        SolverMuJoCo.register_custom_attributes(builder)
        result = builder.add_usd(stage, convert_mjc_equality_constraints=False)
        model = builder.finalize()

        self.assertEqual(model.mujoco.equality_constraint_count, 2)
        eq_by_label = {label: i for i, label in enumerate(model.mujoco.equality_constraint_label)}
        joint1_eq = eq_by_label["/World/Articulation/Joint1"]
        joint2_eq = eq_by_label["/World/Articulation/Joint2"]
        joint1_idx = result["path_joint_map"]["/World/Articulation/Joint1"]
        joint2_idx = result["path_joint_map"]["/World/Articulation/Joint2"]
        self.assertEqual(model.mujoco.equality_constraint_joint1.numpy()[joint1_eq], joint1_idx)
        self.assertEqual(model.mujoco.equality_constraint_joint2.numpy()[joint1_eq], joint2_idx)
        self.assertEqual(model.mujoco.equality_constraint_joint1.numpy()[joint2_eq], joint2_idx)
        self.assertEqual(model.mujoco.equality_constraint_joint2.numpy()[joint2_eq], joint1_idx)
        np.testing.assert_allclose(
            model.mujoco.equality_constraint_polycoef.numpy()[joint1_eq],
            np.array([0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float32),
            rtol=1e-6,
            atol=1e-6,
        )
        np.testing.assert_allclose(
            model.mujoco.equality_constraint_polycoef.numpy()[joint2_eq],
            np.array([0.5, 1.5, 0.1, 0.05, 0.02], dtype=np.float32),
            rtol=1e-6,
            atol=1e-6,
        )
        np.testing.assert_allclose(model.mujoco.eq_solref.numpy()[joint2_eq], np.array([0.03, 0.8], dtype=np.float32))
        np.testing.assert_allclose(
            model.mujoco.eq_solimp.numpy()[joint2_eq],
            np.array([0.8, 0.9, 0.002, 0.6, 3.0], dtype=np.float32),
        )

    @requires("pxr.Usd")
    def test_mjc_equality_joint_parsing_newton_mimic_properties(self):
        """Test that MjcEqualityJointAPI is parsed from the NewtonMimicAPI properties.

        MjcEqualityJointAPI builds on NewtonMimicAPI, which supersedes the deprecated
        mjc:target, mjc:coef0, and mjc:coef1. An asset authoring only the newton:mimic
        properties must still yield an equality constraint, with the offset converted
        from the degrees a revolute follower is authored in.
        """
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        articulation = UsdGeom.Xform.Define(stage, "/World/Articulation")
        UsdPhysics.ArticulationRootAPI.Apply(articulation.GetPrim())

        root = UsdGeom.Xform.Define(stage, "/World/Articulation/Root")
        UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
        link1 = UsdGeom.Xform.Define(stage, "/World/Articulation/Link1")
        UsdPhysics.RigidBodyAPI.Apply(link1.GetPrim())
        link2 = UsdGeom.Xform.Define(stage, "/World/Articulation/Link2")
        UsdPhysics.RigidBodyAPI.Apply(link2.GetPrim())

        fixed = UsdPhysics.FixedJoint.Define(stage, "/World/Articulation/RootToWorld")
        fixed.CreateBody0Rel().SetTargets([root.GetPath()])
        fixed.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        fixed.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        fixed.CreateLocalRot0Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        fixed.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))

        joint1 = UsdPhysics.RevoluteJoint.Define(stage, "/World/Articulation/Joint1")
        joint1.CreateBody0Rel().SetTargets([root.GetPath()])
        joint1.CreateBody1Rel().SetTargets([link1.GetPath()])
        joint1.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        joint1.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        joint1.CreateLocalRot0Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        joint1.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        joint1.CreateAxisAttr().Set("Z")

        joint2 = UsdPhysics.RevoluteJoint.Define(stage, "/World/Articulation/Joint2")
        joint2.CreateBody0Rel().SetTargets([link1.GetPath()])
        joint2.CreateBody1Rel().SetTargets([link2.GetPath()])
        joint2.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        joint2.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        joint2.CreateLocalRot0Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        joint2.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        joint2.CreateAxisAttr().Set("Z")

        # Author only the current properties: no mjc:target, mjc:coef0, or mjc:coef1.
        joint2_prim = joint2.GetPrim()
        joint2_prim.SetMetadata(
            "apiSchemas", Sdf.TokenListOp.Create(prependedItems=["MjcEqualityJointAPI", "NewtonMimicAPI"])
        )
        joint2_prim.CreateRelationship("newton:mimicJoint").SetTargets([joint1.GetPrim().GetPath()])
        joint2_prim.CreateAttribute("newton:mimicCoef0", Sdf.ValueTypeNames.Float).Set(90.0)
        joint2_prim.CreateAttribute("newton:mimicCoef1", Sdf.ValueTypeNames.Float).Set(1.5)
        joint2_prim.CreateAttribute("mjc:coef2", Sdf.ValueTypeNames.Double).Set(0.1)

        builder = newton.ModelBuilder()
        SolverMuJoCo.register_custom_attributes(builder)
        result = builder.add_usd(stage, convert_mjc_equality_constraints=False)
        model = builder.finalize()

        self.assertEqual(model.mujoco.equality_constraint_count, 1)
        joint1_idx = result["path_joint_map"]["/World/Articulation/Joint1"]
        joint2_idx = result["path_joint_map"]["/World/Articulation/Joint2"]
        self.assertEqual(model.mujoco.equality_constraint_joint1.numpy()[0], joint2_idx)
        self.assertEqual(model.mujoco.equality_constraint_joint2.numpy()[0], joint1_idx)
        np.testing.assert_allclose(
            model.mujoco.equality_constraint_polycoef.numpy()[0],
            np.array([np.pi / 2.0, 1.5, 0.1, 0.0, 0.0], dtype=np.float32),
            rtol=1e-6,
            atol=1e-6,
        )

    @requires("pxr.Usd")
    def test_mjc_equality_joint_parsing_honors_mimic_enabled(self):
        """Test that newton:mimicEnabled disables an MjcEqualityJointAPI constraint.

        MjcEqualityJointAPI builds on NewtonMimicAPI, so the opt-out has to govern both
        spellings. The plain mimic loop skips prims carrying MjcEqualityJointAPI, so the
        equality path is the only place that can honor it.
        """
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

        def build_stage():
            stage = Usd.Stage.CreateInMemory()
            UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
            UsdGeom.SetStageMetersPerUnit(stage, 1.0)
            UsdPhysics.Scene.Define(stage, "/physicsScene")

            articulation = UsdGeom.Xform.Define(stage, "/World/Articulation")
            UsdPhysics.ArticulationRootAPI.Apply(articulation.GetPrim())

            links = []
            for name in ("Root", "Link1", "Link2"):
                link = UsdGeom.Xform.Define(stage, f"/World/Articulation/{name}")
                UsdPhysics.RigidBodyAPI.Apply(link.GetPrim())
                links.append(link)

            fixed = UsdPhysics.FixedJoint.Define(stage, "/World/Articulation/RootToWorld")
            fixed.CreateBody0Rel().SetTargets([links[0].GetPath()])
            fixed.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
            fixed.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
            fixed.CreateLocalRot0Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
            fixed.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))

            for index in (1, 2):
                joint = UsdPhysics.RevoluteJoint.Define(stage, f"/World/Articulation/Joint{index}")
                joint.CreateBody0Rel().SetTargets([links[index - 1].GetPath()])
                joint.CreateBody1Rel().SetTargets([links[index].GetPath()])
                joint.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
                joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
                joint.CreateLocalRot0Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
                joint.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
                joint.CreateAxisAttr().Set("Z")

            follower = stage.GetPrimAtPath("/World/Articulation/Joint2")
            follower.SetMetadata(
                "apiSchemas", Sdf.TokenListOp.Create(prependedItems=["MjcEqualityJointAPI", "NewtonMimicAPI"])
            )
            follower.CreateRelationship("newton:mimicJoint").SetTargets(["/World/Articulation/Joint1"])
            follower.CreateAttribute("newton:mimicEnabled", Sdf.ValueTypeNames.Bool).Set(False)
            return stage

        # The MuJoCo-native path authors the equality row directly.
        builder = newton.ModelBuilder()
        SolverMuJoCo.register_custom_attributes(builder)
        builder.add_usd(build_stage(), convert_mjc_equality_constraints=False)
        model = builder.finalize()

        self.assertEqual(model.mujoco.equality_constraint_count, 1)
        self.assertFalse(bool(model.mujoco.equality_constraint_enabled.numpy()[0]))

        # The default path authors the same row.
        builder = newton.ModelBuilder()
        SolverMuJoCo.register_custom_attributes(builder)
        builder.add_usd(build_stage(), convert_mjc_equality_constraints=True)
        model = builder.finalize()

        self.assertEqual(model.mujoco.equality_constraint_count, 1)
        self.assertFalse(bool(model.mujoco.equality_constraint_enabled.numpy()[0]))

    @requires("pxr.Usd", *MUJOCO_MODULES)
    def test_mjc_equality_connect_between_articulations(self):
        """Preserve body ownership when CONNECT endpoints span articulations."""
        import mujoco
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

        def make_stage(mjc_connect):
            stage = Usd.Stage.CreateInMemory()
            UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
            UsdGeom.SetStageMetersPerUnit(stage, 1.0)
            UsdPhysics.Scene.Define(stage, "/physicsScene")
            bodies = []
            for name in ("First", "Second"):
                body = UsdGeom.Xform.Define(stage, f"/World/{name}")
                UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
                UsdPhysics.ArticulationRootAPI.Apply(body.GetPrim())
                mass = UsdPhysics.MassAPI.Apply(body.GetPrim())
                mass.CreateMassAttr(0.00951247)
                mass.CreateCenterOfMassAttr(Gf.Vec3f(0.0))
                mass.CreateDiagonalInertiaAttr(Gf.Vec3f(5.0e-6, 5.0e-6, 2.0e-7))
                helper = UsdGeom.Xform.Define(stage, f"{body.GetPath()}/Frame")
                UsdPhysics.RigidBodyAPI.Apply(helper.GetPrim())
                fixed = UsdPhysics.FixedJoint.Define(stage, f"{helper.GetPath()}/Fixed")
                fixed.CreateBody0Rel().SetTargets([body.GetPath()])
                fixed.CreateBody1Rel().SetTargets([helper.GetPath()])
                bodies.append(body)

            connect = UsdPhysics.SphericalJoint.Define(stage, "/World/Connect")
            connect.CreateBody0Rel().SetTargets([bodies[0].GetPath()])
            connect.CreateBody1Rel().SetTargets([bodies[1].GetPath()])
            connect.CreateExcludeFromArticulationAttr(True)
            if mjc_connect:
                connect.GetPrim().SetMetadata(
                    "apiSchemas", Sdf.TokenListOp.Create(prependedItems=["MjcEqualityConnectAPI"])
                )
            return stage, bodies

        stage, bodies = make_stage(mjc_connect=True)
        for ordered in (False, True):
            for convert in (False, True):
                with self.subTest(ordered=ordered, convert=convert):
                    builder = newton.ModelBuilder()
                    SolverMuJoCo.register_custom_attributes(builder)
                    result = builder.add_usd(
                        stage,
                        bodies_follow_joint_ordering=ordered,
                        convert_mjc_equality_constraints=convert,
                        schema_resolvers=[usd.SchemaResolverMjc()],
                    )
                    self.assertEqual(builder.body_count, 4)
                    self.assertEqual(len(set(builder.body_label)), 4)
                    for body in bodies:
                        body_id = result["path_body_map"][str(body.GetPath())]
                        self.assertAlmostEqual(builder.body_mass[body_id], 0.00951247)
                        np.testing.assert_allclose(
                            np.diag(np.array(builder.body_inertia[body_id]).reshape(3, 3)),
                            [5.0e-6, 5.0e-6, 2.0e-7],
                            rtol=1.0e-6,
                        )
                    model = builder.finalize(device="cpu")
                    self.assertEqual(
                        model.mujoco.equality_constraint_body1.numpy()[0],
                        result["path_body_map"]["/World/First"],
                    )
                    self.assertEqual(
                        model.mujoco.equality_constraint_body2.numpy()[0],
                        result["path_body_map"]["/World/Second"],
                    )
                    if convert:
                        joint_id = result["path_joint_map"]["/World/Connect"]
                        self.assertEqual(builder.joint_parent[joint_id], result["path_body_map"]["/World/First"])
                        self.assertEqual(builder.joint_child[joint_id], result["path_body_map"]["/World/Second"])
                    solver = SolverMuJoCo(model, use_mujoco_cpu=True, njmax=16, nconmax=0)
                    self.assertEqual(model.mujoco.equality_constraint_count, 1)
                    # The solver also adds inactive welds for dynamic roots.
                    self.assertEqual(np.count_nonzero(solver.mj_model.eq_type == mujoco.mjtEq.mjEQ_CONNECT), 1)
                    self.assertEqual(solver.mj_model.nv, 12)

        # Plain excluded joints also list their far endpoint in articulatedBodies.
        stage, bodies = make_stage(mjc_connect=False)
        for ordered in (False, True):
            with self.subTest(excluded_only=True, ordered=ordered):
                builder = newton.ModelBuilder()
                result = builder.add_usd(stage, bodies_follow_joint_ordering=ordered)
                self.assertEqual(builder.body_count, 4)
                self.assertEqual(len(set(builder.body_label)), 4)
                for body in bodies:
                    body_id = result["path_body_map"][str(body.GetPath())]
                    self.assertAlmostEqual(builder.body_mass[body_id], 0.00951247)

        # A free body nested under the articulation root, tied in only by the CONNECT.
        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdPhysics.Scene.Define(stage, "/physicsScene")
        root = UsdGeom.Xform.Define(stage, "/World/First")
        root.AddTranslateOp().Set(Gf.Vec3d(10.0, 0.0, 0.0))
        root.GetPrim().CreateAttribute("newton:articulation_test", Sdf.ValueTypeNames.Float).Set(3.75)
        UsdPhysics.ArticulationRootAPI.Apply(root.GetPrim())
        for path in ("/World/First", "/World/First/Frame", "/World/First/Floater"):
            prim = stage.GetPrimAtPath(path) if path == "/World/First" else UsdGeom.Xform.Define(stage, path).GetPrim()
            UsdPhysics.RigidBodyAPI.Apply(prim)
            mass = UsdPhysics.MassAPI.Apply(prim)
            mass.CreateMassAttr(0.5)
            mass.CreateDiagonalInertiaAttr(Gf.Vec3f(0.004))
        UsdGeom.Xformable(stage.GetPrimAtPath("/World/First/Floater")).AddTranslateOp().Set(Gf.Vec3d(2.0, 0.0, 0.0))
        revolute = UsdPhysics.RevoluteJoint.Define(stage, "/World/First/Frame/Revolute")
        revolute.CreateBody0Rel().SetTargets(["/World/First"])
        revolute.CreateBody1Rel().SetTargets(["/World/First/Frame"])
        revolute.CreateAxisAttr("Z")
        connect = UsdPhysics.SphericalJoint.Define(stage, "/World/First/Connect")
        connect.CreateBody0Rel().SetTargets(["/World/First/Frame"])
        connect.CreateBody1Rel().SetTargets(["/World/First/Floater"])
        connect.CreateExcludeFromArticulationAttr(True)
        connect.GetPrim().SetMetadata("apiSchemas", Sdf.TokenListOp.Create(prependedItems=["MjcEqualityConnectAPI"]))
        for ordered, override in itertools.product((False, True), repeat=2):
            with self.subTest(nested_floater=True, ordered=ordered, override=override):
                builder = newton.ModelBuilder()
                SolverMuJoCo.register_custom_attributes(builder)
                builder.add_custom_attribute(
                    newton.ModelBuilder.CustomAttribute(
                        name="articulation_test",
                        dtype=wp.float32,
                        frequency=newton.Model.AttributeFrequency.ARTICULATION,
                        default=-1.0,
                    )
                )
                result = builder.add_usd(
                    stage,
                    xform=wp.transform((5, 0, 0), wp.quat_identity()),
                    override_root_xform=override,
                    bodies_follow_joint_ordering=ordered,
                    convert_mjc_equality_constraints=False,
                    schema_resolvers=[usd.SchemaResolverMjc()],
                )
                self.assertEqual(builder.body_count, 3)
                self.assertEqual(len(set(builder.body_label)), 3)
                model = builder.finalize(device="cpu")
                root_id = result["path_body_map"]["/World/First"]
                floater_id = result["path_body_map"]["/World/First/Floater"]
                root_x = 5.0 if override else 15.0
                np.testing.assert_allclose(builder.body_q[root_id].p, (root_x, 0.0, 0.0))
                np.testing.assert_allclose(builder.body_q[floater_id].p, (root_x + 2.0, 0.0, 0.0))
                base = next(i for i, child in enumerate(builder.joint_child) if child == floater_id)
                articulation = builder.joint_articulation[base]
                self.assertEqual(builder.articulation_label[articulation], "/World/First/Floater")
                self.assertAlmostEqual(model.articulation_test.numpy()[articulation], 3.75)
                self.assertEqual(model.mujoco.equality_constraint_count, 1)
                self.assertEqual(
                    model.mujoco.equality_constraint_body1.numpy()[0], result["path_body_map"]["/World/First/Frame"]
                )
                self.assertEqual(
                    model.mujoco.equality_constraint_body2.numpy()[0], result["path_body_map"]["/World/First/Floater"]
                )

        # A local endpoint retains its native CONNECT when a parent articulation
        # and an unrelated orphan world joint are imported together.
        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdPhysics.Scene.Define(stage, "/physicsScene")
        root = UsdGeom.Xform.Define(stage, "/World/Rig")
        UsdPhysics.ArticulationRootAPI.Apply(root.GetPrim())
        child = UsdGeom.Xform.Define(stage, "/World/Rig/Child")
        orphan = UsdGeom.Xform.Define(stage, "/World/Orphan")
        for body in (root, child, orphan):
            UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
            mass = UsdPhysics.MassAPI.Apply(body.GetPrim())
            mass.CreateMassAttr(1.0)
            mass.CreateCenterOfMassAttr(Gf.Vec3f(0.0))
            mass.CreateDiagonalInertiaAttr(Gf.Vec3f(0.004))
        connect = UsdPhysics.SphericalJoint.Define(stage, "/World/Rig/Connect")
        connect.CreateBody0Rel().SetTargets([root.GetPath()])
        connect.CreateBody1Rel().SetTargets([child.GetPath()])
        connect.CreateExcludeFromArticulationAttr(True)
        connect.GetPrim().SetMetadata("apiSchemas", Sdf.TokenListOp.Create(prependedItems=["MjcEqualityConnectAPI"]))
        orphan_joint = UsdPhysics.FixedJoint.Define(stage, "/World/OrphanJoint")
        orphan_joint.CreateBody1Rel().SetTargets([orphan.GetPath()])
        builder = newton.ModelBuilder()
        SolverMuJoCo.register_custom_attributes(builder)
        parent = builder.add_link(label="Parent", mass=1.0, inertia=wp.mat33(np.eye(3)))
        builder.add_articulation([builder.add_joint_free(parent)])
        result = builder.add_usd(stage, parent_body=parent, convert_mjc_equality_constraints=False)
        orphan_articulation = builder.joint_articulation[result["path_joint_map"]["/World/OrphanJoint"]]
        self.assertEqual(builder.articulation_label[orphan_articulation], "/World/Orphan")
        model = builder.finalize(device="cpu")
        solver = SolverMuJoCo(model, use_mujoco_cpu=True, njmax=16, nconmax=0)
        mj_model = solver.mj_model
        connect_ids = np.flatnonzero(mj_model.eq_type == mujoco.mjtEq.mjEQ_CONNECT)
        self.assertEqual(len(connect_ids), 1)
        connect_id = connect_ids[0]
        self.assertTrue(mj_model.eq_active0[connect_id])
        native_bodies = [
            mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_BODY, body_id)
            for body_id in (mj_model.eq_obj1id[connect_id], mj_model.eq_obj2id[connect_id])
        ]
        self.assertEqual(native_bodies, ["_World_Rig", "_World_Rig_Child"])

    @requires("pxr.Usd")
    def test_excluded_joint_single_body_articulations(self):
        """Keep each excluded-joint endpoint in its own articulation."""
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdPhysics.Scene.Define(stage, "/physicsScene")
        for path in ("/World/A", "/World/B"):
            prim = UsdGeom.Xform.Define(stage, path).GetPrim()
            UsdPhysics.RigidBodyAPI.Apply(prim)
            UsdPhysics.ArticulationRootAPI.Apply(prim)
            mass = UsdPhysics.MassAPI.Apply(prim)
            mass.CreateMassAttr(1.0)
            mass.CreateDiagonalInertiaAttr(Gf.Vec3f(0.004))
        joint = UsdPhysics.SphericalJoint.Define(stage, "/World/Connect")
        joint.CreateBody0Rel().SetTargets(["/World/A"])
        joint.CreateBody1Rel().SetTargets(["/World/B"])
        joint.CreateExcludeFromArticulationAttr(True)
        for ordered in (False, True):
            with self.subTest(ordered=ordered):
                builder = newton.ModelBuilder()
                result = builder.add_usd(stage, bodies_follow_joint_ordering=ordered)
                self.assertEqual(builder.body_count, 2)
                self.assertEqual(builder.articulation_count, 2)
                self.assertNotEqual(result["path_body_map"]["/World/A"], result["path_body_map"]["/World/B"])
                for path in ("/World/A", "/World/B"):
                    body_id = result["path_body_map"][path]
                    joint_id = next(
                        i
                        for i, child in enumerate(builder.joint_child)
                        if child == body_id and builder.joint_articulation[i] >= 0
                    )
                    self.assertEqual(builder.articulation_label[builder.joint_articulation[joint_id]], path)

        # An excluded-only connection must not give a non-rigid root ownership
        # of another articulation's endpoint.
        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdPhysics.Scene.Define(stage, "/physicsScene")
        first_root = UsdGeom.Xform.Define(stage, "/World/First")
        UsdPhysics.ArticulationRootAPI.Apply(first_root.GetPrim())
        first_body = UsdGeom.Xform.Define(stage, "/World/First/Body")
        second_body = UsdGeom.Xform.Define(stage, "/World/Second")
        UsdPhysics.ArticulationRootAPI.Apply(second_body.GetPrim())
        for body in (first_body, second_body):
            UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
            mass = UsdPhysics.MassAPI.Apply(body.GetPrim())
            mass.CreateMassAttr(1.0)
            mass.CreateCenterOfMassAttr(Gf.Vec3f(0.0))
            mass.CreateDiagonalInertiaAttr(Gf.Vec3f(0.004))
        connect = UsdPhysics.SphericalJoint.Define(stage, "/World/Connect")
        connect.CreateBody0Rel().SetTargets([first_body.GetPath()])
        connect.CreateBody1Rel().SetTargets([second_body.GetPath()])
        connect.CreateExcludeFromArticulationAttr(True)
        connect.GetPrim().SetMetadata("apiSchemas", Sdf.TokenListOp.Create(prependedItems=["MjcEqualityConnectAPI"]))
        for ordered in (False, True):
            for convert in (False, True):
                with self.subTest(nonrigid_root=True, ordered=ordered, convert=convert):
                    builder = newton.ModelBuilder()
                    SolverMuJoCo.register_custom_attributes(builder)
                    result = builder.add_usd(
                        stage,
                        bodies_follow_joint_ordering=ordered,
                        convert_mjc_equality_constraints=convert,
                    )
                    bodies = result["path_body_map"]
                    self.assertEqual(set(bodies), {"/World/First/Body", "/World/Second"})
                    self.assertEqual(builder.body_count, 2)
                    self.assertEqual(len(set(builder.body_label)), 2)
                    self.assertNotEqual(bodies["/World/First/Body"], bodies["/World/Second"])
                    model = builder.finalize(device="cpu")
                    self.assertEqual(model.mujoco.equality_constraint_body1.numpy()[0], bodies["/World/First/Body"])
                    self.assertEqual(model.mujoco.equality_constraint_body2.numpy()[0], bodies["/World/Second"])
                    if convert:
                        joint_id = result["path_joint_map"]["/World/Connect"]
                        self.assertEqual(builder.joint_parent[joint_id], bodies["/World/First/Body"])
                        self.assertEqual(builder.joint_child[joint_id], bodies["/World/Second"])

    @requires("pxr.Usd")
    def test_single_body_world_joints_keep_existing_import_path(self):
        """Preserve world joints on single-body articulation roots and nested bodies."""
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        for nested, root_joint, ordered, floating in itertools.product((False, True), repeat=4):
            if not nested and not root_joint:
                continue
            with self.subTest(nested=nested, root_joint=root_joint, ordered=ordered, floating=floating):
                stage = Usd.Stage.CreateInMemory()
                UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
                UsdPhysics.Scene.Define(stage, "/physicsScene")
                root = UsdGeom.Xform.Define(stage, "/World/base")
                UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
                UsdPhysics.ArticulationRootAPI.Apply(root.GetPrim())
                mass = UsdPhysics.MassAPI.Apply(root.GetPrim())
                mass.CreateMassAttr(1.0)
                mass.CreateDiagonalInertiaAttr(Gf.Vec3f(0.004))
                if root_joint:
                    hinge = UsdPhysics.RevoluteJoint.Define(stage, "/World/base/hinge")
                    hinge.CreateBody1Rel().SetTargets([root.GetPath()])
                if nested:
                    post = UsdGeom.Xform.Define(stage, "/World/base/post")
                    UsdPhysics.RigidBodyAPI.Apply(post.GetPrim())
                    mass = UsdPhysics.MassAPI.Apply(post.GetPrim())
                    mass.CreateMassAttr(1.0)
                    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(0.004))
                    fixed = UsdPhysics.FixedJoint.Define(stage, "/World/base/fix")
                    fixed.CreateBody1Rel().SetTargets([post.GetPath()])

                builder = newton.ModelBuilder()
                result = builder.add_usd(stage, bodies_follow_joint_ordering=ordered, floating=floating)
                bodies = result["path_body_map"]
                self.assertEqual(set(bodies), {"/World/base", "/World/base/post"} if nested else {"/World/base"})
                self.assertEqual(builder.body_count, len(bodies))
                expected_joints = {}
                if root_joint:
                    expected_joints["/World/base/hinge"] = ("/World/base", newton.JointType.REVOLUTE)
                if nested:
                    expected_joints["/World/base/fix"] = ("/World/base/post", newton.JointType.FIXED)
                self.assertEqual(set(result["path_joint_map"]), set(expected_joints))
                for path, (body, joint_type) in expected_joints.items():
                    joint_id = result["path_joint_map"][path]
                    self.assertEqual(builder.joint_type[joint_id], joint_type)
                    self.assertEqual(builder.joint_parent[joint_id], -1)
                    self.assertEqual(builder.joint_child[joint_id], bodies[body])

    @requires("pxr.Usd")
    def test_native_equality_preserves_external_articulation_with_orphan(self):
        """Keep the external tree's regular joints and metadata under its declared root."""
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

        for equality, attached, ordered in itertools.product(("connect", "weld"), (False, True), (False, True)):
            with self.subTest(equality=equality, attached=attached, ordered=ordered):
                stage = Usd.Stage.CreateInMemory()
                UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
                UsdPhysics.Scene.Define(stage, "/physicsScene")
                rig = UsdGeom.Xform.Define(stage, "/World/Rig")
                external = UsdGeom.Xform.Define(stage, "/World/External")
                tip = UsdGeom.Xform.Define(stage, "/World/SharedTip")
                orphan_body = UsdGeom.Xform.Define(stage, "/World/Orphan")
                for body in (rig, external, tip, orphan_body):
                    UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
                    mass = UsdPhysics.MassAPI.Apply(body.GetPrim())
                    mass.CreateMassAttr(1.0)
                    mass.CreateCenterOfMassAttr(Gf.Vec3f(0.0))
                    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(0.004))
                for body, value in ((rig, 3.75), (external, 7.25)):
                    UsdPhysics.ArticulationRootAPI.Apply(body.GetPrim())
                    body.GetPrim().CreateAttribute("newton:articulation_test", Sdf.ValueTypeNames.Float).Set(value)
                tree = UsdPhysics.FixedJoint.Define(stage, "/World/External/Tree")
                tree.CreateBody0Rel().SetTargets([external.GetPath()])
                tree.CreateBody1Rel().SetTargets([tip.GetPath()])
                joint_type = UsdPhysics.SphericalJoint if equality == "connect" else UsdPhysics.FixedJoint
                loop = joint_type.Define(stage, "/World/Rig/Equality")
                loop.CreateBody0Rel().SetTargets([rig.GetPath()])
                loop.CreateBody1Rel().SetTargets([tip.GetPath()])
                loop.CreateExcludeFromArticulationAttr(True)
                api = "MjcEqualityConnectAPI" if equality == "connect" else "MjcEqualityWeldAPI"
                loop.GetPrim().SetMetadata("apiSchemas", Sdf.TokenListOp.Create(prependedItems=[api]))
                orphan = UsdPhysics.FixedJoint.Define(stage, "/World/OrphanJoint")
                orphan.CreateBody1Rel().SetTargets([orphan_body.GetPath()])

                builder = newton.ModelBuilder()
                SolverMuJoCo.register_custom_attributes(builder)
                builder.add_custom_attribute(
                    newton.ModelBuilder.CustomAttribute(
                        name="articulation_test",
                        dtype=wp.float32,
                        frequency=newton.Model.AttributeFrequency.ARTICULATION,
                        default=-1.0,
                    )
                )
                parent = -1
                if attached:
                    parent = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)), label="Parent")
                    builder.add_articulation([builder.add_joint_free(parent)], label="ParentArticulation")
                result = builder.add_usd(
                    stage,
                    parent_body=parent,
                    floating=False,
                    bodies_follow_joint_ordering=ordered,
                    convert_mjc_equality_constraints=False,
                )
                bodies = result["path_body_map"]
                rig_id, external_id, tip_id = (bodies[str(body.GetPath())] for body in (rig, external, tip))
                external_bases = [i for i, child in enumerate(builder.joint_child) if child == external_id]
                self.assertEqual(len(external_bases), 1)
                base = external_bases[0]
                self.assertEqual(builder.joint_parent[base], parent)
                external_articulation = builder.joint_articulation[base]
                tree_joint = result["path_joint_map"]["/World/External/Tree"]
                self.assertEqual(builder.joint_parent[tree_joint], external_id)
                self.assertEqual(builder.joint_child[tree_joint], tip_id)
                self.assertEqual(builder.joint_articulation[tree_joint], external_articulation)
                orphan_joint = result["path_joint_map"]["/World/OrphanJoint"]
                orphan_articulation = builder.joint_articulation[orphan_joint]
                self.assertEqual(builder.articulation_label[orphan_articulation], "/World/Orphan")
                self.assertEqual(builder.joint_child[orphan_joint], bodies["/World/Orphan"])
                model = builder.finalize(device="cpu")
                self.assertEqual(model.mujoco.equality_constraint_count, 1)
                self.assertEqual(model.mujoco.equality_constraint_body1.numpy()[0], rig_id)
                self.assertEqual(model.mujoco.equality_constraint_body2.numpy()[0], tip_id)
                if attached:
                    self.assertEqual(external_articulation, 0)
                    self.assertEqual(builder.articulation_label[0], "ParentArticulation")
                else:
                    self.assertEqual(builder.articulation_label[external_articulation], "/World/External")
                    self.assertAlmostEqual(model.articulation_test.numpy()[external_articulation], 7.25)
                    rig_articulation = ArticulationView(model, pattern="/World/Rig").articulation_ids.numpy()[0, 0]
                    self.assertNotEqual(rig_articulation, external_articulation)
                    self.assertAlmostEqual(model.articulation_test.numpy()[rig_articulation], 3.75)

    @requires("pxr.Usd", "newton_usd_schemas", *MUJOCO_MODULES)
    def test_mjc_equality_loop_collision_filtering(self):
        """Apply USD joint and scene collision settings to converted equality loops."""
        import mujoco
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

        def build_stage(kind, torquescale, endpoint, collision_enabled, scene_filter_parent):
            stage = Usd.Stage.CreateInMemory()
            UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
            UsdGeom.SetStageMetersPerUnit(stage, 1.0)
            stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
            if scene_filter_parent is not None:
                scene = UsdPhysics.Scene.Define(stage, "/physicsScene")
                scene.GetPrim().CreateAttribute("mjc:flag:filterparent", Sdf.ValueTypeNames.Bool).Set(
                    scene_filter_parent
                )

            if endpoint == "body":
                for name, x in (("A", 0.0), ("B", 0.05)):
                    body = UsdGeom.Xform.Define(stage, f"/World/{name}")
                    body.AddTranslateOp().Set(Gf.Vec3d(x, 0.0, 0.0))
                    UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
                    sphere = UsdGeom.Sphere.Define(stage, f"/World/{name}/Shape")
                    sphere.CreateRadiusAttr(0.1)
                    UsdPhysics.CollisionAPI.Apply(sphere.GetPrim())
                targets = ("/World/A", "/World/B")
            else:
                static = UsdGeom.Sphere.Define(stage, "/World/Static")
                static.CreateRadiusAttr(0.1)
                UsdPhysics.CollisionAPI.Apply(static.GetPrim())
                body = UsdGeom.Xform.Define(stage, "/World/Body")
                body.AddTranslateOp().Set(Gf.Vec3d(0.05, 0.0, 0.0))
                UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
                sphere = UsdGeom.Sphere.Define(stage, "/World/Body/Shape")
                sphere.CreateRadiusAttr(0.1)
                UsdPhysics.CollisionAPI.Apply(sphere.GetPrim())
                targets = ("/World", "/World/Body") if endpoint == "world0" else ("/World/Body", "/World")

            if kind == "connect":
                joint = UsdPhysics.SphericalJoint.Define(stage, "/World/Equality")
                schema = "MjcEqualityConnectAPI"
            else:
                joint = UsdPhysics.FixedJoint.Define(stage, "/World/Equality")
                schema = "MjcEqualityWeldAPI"
                joint.GetPrim().CreateAttribute("mjc:torqueScale", Sdf.ValueTypeNames.Double).Set(torquescale)
            joint.GetPrim().SetMetadata("apiSchemas", Sdf.TokenListOp.Create(prependedItems=[schema]))
            joint.CreateBody0Rel().SetTargets([targets[0]])
            joint.CreateBody1Rel().SetTargets([targets[1]])
            joint.CreateExcludeFromArticulationAttr(True)
            if collision_enabled is not None:
                joint.CreateCollisionEnabledAttr(collision_enabled)
            return stage

        for kind, torquescale, expected_joint in (
            ("connect", None, JointType.BALL),
            ("weld", 1.0, JointType.FIXED),
            ("weld", 0.0, JointType.BALL),
        ):
            # The scene flag affects unauthored BALL loops, but not FIXED loops.
            cases = [
                ("body", None, False, True, expected_joint == JointType.FIXED),
                ("body", True, None, True, False),
                ("body", False, False, True, True),
            ]
            if kind == "connect":
                cases.extend(
                    [
                        ("body", None, None, True, True),
                        ("body", None, False, False, True),
                    ]
                )
            # World-facing loops never filter the body against unrelated static shapes.
            endpoint = "world1" if torquescale == 0.0 else "world0"
            world_collision = None if expected_joint == JointType.FIXED else False
            cases.append((endpoint, world_collision, None, True, False))

            for endpoint, collision_enabled, scene_filter_parent, parse_options, filtered in cases:
                with self.subTest(
                    kind=kind,
                    torquescale=torquescale,
                    endpoint=endpoint,
                    collision_enabled=collision_enabled,
                    scene_filter_parent=scene_filter_parent,
                    parse_mujoco_options=parse_options,
                ):
                    stage = build_stage(kind, torquescale, endpoint, collision_enabled, scene_filter_parent)
                    builder = newton.ModelBuilder()
                    SolverMuJoCo.register_custom_attributes(builder)
                    if endpoint == "body":
                        result = builder.add_usd(stage, enable_self_collisions=True, parse_mujoco_options=parse_options)
                    else:
                        with self.assertWarnsRegex(newton.NewtonWarning, "another joint already connects"):
                            result = builder.add_usd(
                                stage, enable_self_collisions=True, parse_mujoco_options=parse_options
                            )
                    joint_id = result["path_joint_map"]["/World/Equality"]
                    self.assertEqual(builder.joint_type[joint_id], expected_joint)
                    self.assertEqual(builder.joint_collision_filter_parent[joint_id], filtered)
                    model = builder.finalize(device="cpu")
                    solver = SolverMuJoCo(model, use_mujoco_cpu=True, use_mujoco_contacts=True)
                    eq_map = solver.mjc_eq_to_newton_eq.numpy()[0]
                    self.assertEqual(sum(target >= 0 for target in eq_map), 1)
                    mujoco.mj_forward(solver.mj_model, solver.mj_data)
                    self.assertEqual(solver.mj_data.ncon, 0 if filtered else 1)

        # Equalities kept native filter only an explicit collisionEnabled=false between two bodies.
        for kind in ("connect", "weld"):
            for endpoint in ("body", "world0", "world1"):
                for collision_enabled in (None, True, False, "sampled") if endpoint == "body" else (False,):
                    with self.subTest(native=True, kind=kind, endpoint=endpoint, collision_enabled=collision_enabled):
                        sampled = collision_enabled == "sampled"
                        stage = build_stage(kind, 1.0, endpoint, None if sampled else collision_enabled, True)
                        if sampled:
                            # Time samples alone are not a default-time value.
                            joint = UsdPhysics.Joint(stage.GetPrimAtPath("/World/Equality"))
                            joint.CreateCollisionEnabledAttr().Set(True, 1.0)
                        builder = newton.ModelBuilder()
                        SolverMuJoCo.register_custom_attributes(builder)
                        result = builder.add_usd(
                            stage, enable_self_collisions=True, convert_mjc_equality_constraints=False
                        )
                        self.assertNotIn("/World/Equality", result["path_joint_map"])
                        # A shape added after import is filtered too.
                        body = result["path_body_map"]["/World/A" if endpoint == "body" else "/World/Body"]
                        builder.add_shape_sphere(body, radius=0.1)
                        model = builder.finalize(device="cpu")
                        solver = SolverMuJoCo(model, use_mujoco_cpu=True, use_mujoco_contacts=True)
                        mujoco.mj_forward(solver.mj_model, solver.mj_data)
                        filtered = endpoint == "body" and collision_enabled is False
                        self.assertEqual(solver.mj_data.ncon, 0 if filtered else 2)

    @requires("pxr.Usd", "newton_usd_schemas")
    def test_mjc_equality_connect_site_parsing(self):
        """Test that MjcEqualityConnectAPI on a spherical joint is parsed as a connect equality constraint."""
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        world = UsdGeom.Xform.Define(stage, "/World")
        stage.SetDefaultPrim(world.GetPrim())

        body0 = UsdGeom.Cube.Define(stage, "/World/Body0")
        body0.CreateSizeAttr(0.2)
        body0.AddTranslateOp().Set(Gf.Vec3d(100.123456789, 50.0, 3.123456789))
        body0_prim = body0.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(body0_prim)
        UsdPhysics.CollisionAPI.Apply(body0_prim)

        body1 = UsdGeom.Cube.Define(stage, "/World/Body1")
        body1.CreateSizeAttr(0.2)
        body1.AddTranslateOp().Set(Gf.Vec3f(1.0, 0.0, 0.0))
        body1_prim = body1.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(body1_prim)
        UsdPhysics.CollisionAPI.Apply(body1_prim)

        site0 = UsdGeom.Xform.Define(stage, "/World/Body0/Site0")
        site0.AddTranslateOp().Set(Gf.Vec3f(0.1, 0.0, 0.0))
        site0.GetPrim().SetMetadata("apiSchemas", Sdf.TokenListOp.Create(prependedItems=["MjcSiteAPI"]))
        site1 = UsdGeom.Xform.Define(stage, "/World/Body1/Site1")
        site1.AddTranslateOp().Set(Gf.Vec3f(-0.2, 0.0, 0.0))
        site1.GetPrim().SetMetadata("apiSchemas", Sdf.TokenListOp.Create(prependedItems=["MjcSiteAPI"]))

        connect = UsdPhysics.SphericalJoint.Define(stage, "/World/EqualityConnect")
        connect.CreateBody0Rel().SetTargets([site0.GetPath()])
        connect.CreateBody1Rel().SetTargets([site1.GetPath()])
        connect.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        connect.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        connect.CreateLocalRot0Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        connect.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        connect.CreateExcludeFromArticulationAttr().Set(True)
        connect_prim = connect.GetPrim()
        connect_prim.SetMetadata("apiSchemas", Sdf.TokenListOp.Create(prependedItems=["MjcEqualityConnectAPI"]))
        connect_prim.CreateAttribute("mjc:solref", Sdf.ValueTypeNames.DoubleArray).Set([0.04, 0.7])

        connect_world = UsdPhysics.SphericalJoint.Define(stage, "/World/EqualityConnectBodyToWorld")
        connect_world.CreateBody0Rel().SetTargets([body0.GetPath()])
        # The MJCF-to-USD converter represents world with the non-rigid default
        # prim instead of leaving the relationship target empty.
        connect_world.CreateBody1Rel().SetTargets([world.GetPath()])
        connect_world.CreateLocalPos0Attr().Set(Gf.Vec3f(0.25, -0.1, 0.3))
        connect_world.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        connect_world.CreateLocalRot0Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        connect_world.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        connect_world.CreateExcludeFromArticulationAttr().Set(True)
        connect_world_prim = connect_world.GetPrim()
        connect_world_prim.SetMetadata("apiSchemas", Sdf.TokenListOp.Create(prependedItems=["MjcEqualityConnectAPI"]))

        builder = newton.ModelBuilder()
        SolverMuJoCo.register_custom_attributes(builder)
        result = builder.add_usd(
            stage,
            load_sites=False,
            schema_resolvers=[usd.SchemaResolverMjc()],
            convert_mjc_equality_constraints=False,
        )
        self.assertEqual(builder.body_count, 2)
        self.assertEqual(builder.joint_count, 2)
        self.assertEqual(builder.joint_type.count(newton.JointType.FREE), 2)
        self.assertEqual(builder.joint_dof_count, 12)
        self.assertEqual(builder.joint_coord_count, 14)
        with warnings.catch_warnings(record=True) as caught:
            # The body-to-world row intentionally omits solref to exercise the
            # registered default, which must not be reported as a missed row.
            warnings.filterwarnings("always", message=_PARTIAL_EQ_SOLREF_WARNING, category=UserWarning)
            model = builder.finalize()

        self.assertEqual(caught, [])

        self.assertNotIn("/World/EqualityConnect", result["path_joint_map"])
        self.assertNotIn("/World/EqualityConnectBodyToWorld", result["path_joint_map"])
        self.assertIn("/World/EqualityConnect", result["schema_attrs"]["mjc"])
        np.testing.assert_allclose(
            result["schema_attrs"]["mjc"]["/World/EqualityConnect"]["mjc:solref"],
            np.array([0.04, 0.7]),
        )
        self.assertEqual(model.joint_count, 2)
        self.assertEqual(model.joint_dof_count, 12)
        self.assertEqual(model.joint_coord_count, 14)
        self.assertEqual(model.mujoco.equality_constraint_count, 2)
        eq_by_label = {label: i for i, label in enumerate(model.mujoco.equality_constraint_label)}
        site_eq = eq_by_label["/World/EqualityConnect"]
        world_eq = eq_by_label["/World/EqualityConnectBodyToWorld"]
        body0_idx = result["path_body_map"]["/World/Body0"]
        body1_idx = result["path_body_map"]["/World/Body1"]
        self.assertEqual(model.mujoco.equality_constraint_body1.numpy()[site_eq], body0_idx)
        self.assertEqual(model.mujoco.equality_constraint_body2.numpy()[site_eq], body1_idx)
        np.testing.assert_array_equal(
            model.mujoco.equality_constraint_anchor.numpy()[site_eq],
            np.array([0.1, 0.0, 0.0], dtype=np.float32),
        )
        self.assertEqual(model.mujoco.equality_constraint_body1.numpy()[world_eq], body0_idx)
        self.assertEqual(model.mujoco.equality_constraint_body2.numpy()[world_eq], -1)
        np.testing.assert_allclose(
            model.mujoco.equality_constraint_anchor.numpy()[world_eq],
            np.array([0.25, -0.1, 0.3], dtype=np.float32),
            rtol=1e-6,
            atol=1e-6,
        )
        np.testing.assert_allclose(model.mujoco.eq_solref.numpy()[site_eq], np.array([0.04, 0.7], dtype=np.float32))
        np.testing.assert_allclose(model.mujoco.eq_solref.numpy()[world_eq], np.array([0.02, 1.0], dtype=np.float32))
        np.testing.assert_allclose(
            model.mujoco.eq_solimp.numpy()[site_eq],
            np.array([0.9, 0.95, 0.001, 0.5, 2.0], dtype=np.float32),
        )

    @staticmethod
    def _static_xform_connect_stage(*, static_first=False, enabled=True, target="body"):
        """Build a CONNECT with coincident authored anchors on a body and a static frame."""
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdPhysics.Scene.Define(stage, "/physicsScene")
        world = UsdGeom.Xform.Define(stage, "/World")
        stage.SetDefaultPrim(world.GetPrim())

        body = UsdGeom.Xform.Define(stage, "/World/Body")
        body.AddTranslateOp().Set(Gf.Vec3d(1.5, -0.25, 1.0))
        body.AddRotateZOp().Set(-90.0)
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
        mass = UsdPhysics.MassAPI.Apply(body.GetPrim())
        mass.CreateMassAttr(1.0)
        mass.CreateDiagonalInertiaAttr(Gf.Vec3f(0.1))

        body_target = body.GetPath()
        body_pos = (0.25, 0.0, 0.25)
        if target != "body":
            frame = UsdGeom.Xform.Define(stage, "/World/Body/Frame")
            frame.AddTranslateOp().Set(Gf.Vec3d(*(body_pos if target == "descendant_unset" else (0.15, -0.3, 0.15))))
            frame.AddRotateZOp().Set(90.0)
            frame.AddScaleOp().Set(Gf.Vec3f(2.0, 1.0, 0.5))
            body_target = frame.GetPath()
            body_pos = None if target == "descendant_unset" else (0.15, -0.1, 0.2)

        support = UsdGeom.Xform.Define(stage, "/World/Support")
        support.AddTranslateOp().Set(Gf.Vec3d(2.0, -1.0, 0.5))
        support.AddRotateZOp().Set(90.0)
        support.AddScaleOp().Set(Gf.Vec3f(2.0, 1.0, 1.0))
        anchor = UsdGeom.Xform.Define(stage, "/World/Support/Anchor")
        static_pos = (0.25, 0.5, 0.75)
        if target == "descendant_unset":
            anchor.AddTranslateOp().Set(Gf.Vec3d(*static_pos))
            static_pos = None

        connect = UsdPhysics.SphericalJoint.Define(stage, "/World/Connect")
        targets = (anchor.GetPath(), body_target) if static_first else (body_target, anchor.GetPath())
        positions = (static_pos, body_pos) if static_first else (body_pos, static_pos)
        connect.CreateBody0Rel().SetTargets([targets[0]])
        connect.CreateBody1Rel().SetTargets([targets[1]])
        if positions[0] is not None:
            connect.CreateLocalPos0Attr().Set(Gf.Vec3f(*positions[0]))
        if positions[1] is not None:
            connect.CreateLocalPos1Attr().Set(Gf.Vec3f(*positions[1]))
        connect.CreateExcludeFromArticulationAttr(True)
        connect.CreateJointEnabledAttr(enabled)
        connect.GetPrim().SetMetadata("apiSchemas", Sdf.TokenListOp.Create(prependedItems=["MjcEqualityConnectAPI"]))
        connect.GetPrim().CreateAttribute("mjc:solref", Sdf.ValueTypeNames.DoubleArray).Set([0.04, 0.7])
        return stage

    @requires("pxr.Usd", *MUJOCO_MODULES)
    def test_mjc_equality_connect_static_xform_native_anchors(self):
        """Preserve authored static and rigid-frame anchors in both solvers and endpoint orders."""
        import mujoco

        placement = wp.transform(wp.vec3(4.0, 2.0, 3.0), wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), math.pi / 2))
        for target in ("body", "descendant", "descendant_unset"):
            for static_first in (False, True):
                for placed in (False, True):
                    for native_only in (False, True):
                        with self.subTest(
                            target=target, static_first=static_first, placed=placed, native_only=native_only
                        ):
                            builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
                            SolverMuJoCo.register_custom_attributes(builder)
                            kwargs = {"convert_mjc_equality_constraints": False} if native_only else {}
                            expected_warning = (
                                nullcontext()
                                if native_only
                                else self.assertWarnsRegex(newton.NewtonWarning, "A FREE joint parallel")
                            )
                            with expected_warning:
                                result = builder.add_usd(
                                    self._static_xform_connect_stage(static_first=static_first, target=target),
                                    xform=placement if placed else None,
                                    load_visual_shapes=False,
                                    load_sites=False,
                                    schema_resolvers=[usd.SchemaResolverMjc()],
                                    **kwargs,
                                )
                            model = builder.finalize(device="cpu")
                            self.assertEqual(model.mujoco.equality_constraint_count, 1)
                            eq = model.mujoco.equality_constraint_label.index("/World/Connect")
                            body_id = result["path_body_map"]["/World/Body"]
                            expected_bodies = (-1, body_id) if static_first else (body_id, -1)
                            self.assertEqual(
                                int(model.mujoco.equality_constraint_body1.numpy()[eq]), expected_bodies[0]
                            )
                            self.assertEqual(
                                int(model.mujoco.equality_constraint_body2.numpy()[eq]), expected_bodies[1]
                            )
                            expected_world = np.array([4.5, 3.5, 4.25] if placed else [1.5, -0.5, 1.25])
                            expected_anchor = expected_world if static_first else [0.25, 0.0, 0.25]
                            np.testing.assert_allclose(
                                model.mujoco.equality_constraint_anchor.numpy()[eq], expected_anchor, atol=1e-6
                            )
                            np.testing.assert_allclose(model.mujoco.eq_solref.numpy()[eq], [0.04, 0.7], atol=1e-6)

                            kind = int(model.mujoco.equality_constraint_target_kind.numpy()[eq])
                            if native_only:
                                self.assertNotIn("/World/Connect", result["path_joint_map"])
                                self.assertEqual(kind, int(MjcEqualityTargetKind.NONE))
                                if target == "descendant" and placed:
                                    with self.assertRaisesRegex(NotImplementedError, "not enforce MuJoCo equality"):
                                        newton.solvers.SolverSteel(model)
                            else:
                                joint = result["path_joint_map"]["/World/Connect"]
                                self.assertEqual(kind, int(MjcEqualityTargetKind.JOINT))
                                self.assertEqual(int(model.mujoco.equality_constraint_target.numpy()[eq]), joint)
                                self.assertEqual(int(model.joint_type.numpy()[joint]), int(JointType.BALL))
                                self.assertEqual(int(model.joint_parent.numpy()[joint]), -1)
                                self.assertEqual(int(model.joint_child.numpy()[joint]), body_id)
                                parent_anchor = model.joint_X_p.numpy()[joint, :3]
                                child_anchor = model.joint_X_c.numpy()[joint, :3]
                                body_q = model.body_q.numpy()[body_id]
                                body_tf = wp.transform(wp.vec3(*body_q[:3]), wp.quat(*body_q[3:]))
                                np.testing.assert_allclose(parent_anchor, expected_world, atol=1e-6)
                                np.testing.assert_allclose(
                                    np.array(wp.transform_point(body_tf, wp.vec3(*child_anchor))),
                                    expected_world,
                                    atol=1e-6,
                                )
                                if target == "descendant" and placed:
                                    steel = newton.solvers.SolverSteel(model)
                                    self.assertEqual(steel._connect_count, 1)
                                    state_0, state_1, control = model.state(), model.state(), model.control()
                                    for _ in range(20):
                                        state_0.clear_forces()
                                        steel.step(state_0, state_1, control, None, 1.0 / 240.0)
                                        state_0, state_1 = state_1, state_0
                                    end_q = state_0.body_q.numpy()[body_id]
                                    end_tf = wp.transform(wp.vec3(*end_q[:3]), wp.quat(*end_q[3:]))
                                    end_anchor = wp.transform_point(end_tf, wp.vec3(*child_anchor))
                                    np.testing.assert_allclose(np.array(end_anchor), expected_world, atol=2e-3)
                                    self.assertGreater(np.linalg.norm(end_q[:3] - body_q[:3]), 1e-4)

                            solver = SolverMuJoCo(model, use_mujoco_cpu=True, disable_contacts=True)
                            native = solver.mj_model
                            self.assertEqual(
                                int(np.count_nonzero(native.eq_type == int(SolverMuJoCo.EqType.CONNECT))), 1
                            )
                            native_eq = int(np.flatnonzero(solver.mjc_eq_to_newton_eq.numpy()[0] == eq)[0])
                            obj1, obj2 = int(native.eq_obj1id[native_eq]), int(native.eq_obj2id[native_eq])
                            self.assertEqual(obj1 == 0, static_first)
                            self.assertEqual(obj2 == 0, not static_first)
                            data = mujoco.MjData(native)
                            mujoco.mj_forward(native, data)
                            self.assertEqual(int(native.eq_type[native_eq]), int(SolverMuJoCo.EqType.CONNECT))
                            self.assertTrue(bool(native.eq_active0[native_eq]))
                            np.testing.assert_allclose(native.eq_solref[native_eq], [0.04, 0.7], atol=1e-6)
                            for obj, local in (
                                (obj1, native.eq_data[native_eq, :3]),
                                (obj2, native.eq_data[native_eq, 3:6]),
                            ):
                                world_point = data.xpos[obj] + data.xmat[obj].reshape(3, 3) @ local
                                np.testing.assert_allclose(world_point, expected_world, atol=1e-5)

    @requires("pxr.Usd", *MUJOCO_MODULES)
    def test_mjc_equality_connect_static_collider_descriptor(self):
        """Import static collider owners without confusing them with missing rigid bodies."""
        import mujoco
        from pxr import Gf, UsdGeom, UsdPhysics

        placement = wp.transform(wp.vec3(4.0, 2.0, 3.0), wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), math.pi / 2))
        for default_collider in (False, True):
            for static_first in (False, True):
                stage = self._static_xform_connect_stage(static_first=static_first, target="descendant")
                joint = UsdPhysics.Joint(stage.GetPrimAtPath("/World/Connect"))
                if default_collider:
                    collider = UsdGeom.Cube.Define(stage, "/World")
                    collider.AddTranslateOp().Set(Gf.Vec3d(3.0, 4.0, 5.0))
                    collider.AddRotateZOp().Set(90.0)
                    static_rel = joint.GetBody0Rel() if static_first else joint.GetBody1Rel()
                    static_pos = joint.GetLocalPos0Attr() if static_first else joint.GetLocalPos1Attr()
                    static_rel.SetTargets([collider.GetPath()])
                    static_pos.Set(Gf.Vec3f(1.5, -0.5, 1.25))
                    expected_stage = [3.5, 5.5, 6.25]
                    expected_placed = [-1.5, 5.5, 9.25]
                else:
                    collider = UsdGeom.Cube.Define(stage, "/World/Support")
                    expected_stage = [1.5, -0.5, 1.25]
                    expected_placed = [4.5, 3.5, 4.25]
                UsdPhysics.CollisionAPI.Apply(collider.GetPrim())

                descriptions = usd_utils.load_physics_from_range(stage, ["/"])
                descriptor = descriptions[UsdPhysics.ObjectType.SphericalJoint][1][0]
                static_owner = str(descriptor.body0 if static_first else descriptor.body1)
                dynamic_owner = str(descriptor.body1 if static_first else descriptor.body0)
                self.assertEqual(static_owner, str(collider.GetPath()))
                self.assertEqual(dynamic_owner, "/World/Body")

                for placed in (False, True):
                    for native_only in (False, True):
                        with self.subTest(
                            default_collider=default_collider,
                            static_first=static_first,
                            placed=placed,
                            native_only=native_only,
                        ):
                            builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
                            SolverMuJoCo.register_custom_attributes(builder)
                            with warnings.catch_warnings(record=True) as caught:
                                warnings.simplefilter("always", newton.NewtonWarning)
                                result = builder.add_usd(
                                    stage,
                                    xform=placement if placed else None,
                                    convert_mjc_equality_constraints=not native_only,
                                    load_visual_shapes=False,
                                    load_sites=False,
                                    schema_resolvers=[usd.SchemaResolverMjc()],
                                )
                            messages = [str(w.message) for w in caught]
                            self.assertEqual(len(messages), int(not native_only), messages)
                            if not native_only:
                                self.assertIn("A FREE joint parallel", messages[0])
                            self.assertEqual(builder.shape_body[result["path_shape_map"][static_owner]], -1)
                            model = builder.finalize(device="cpu")
                            self.assertEqual(model.mujoco.equality_constraint_count, 1)
                            eq = model.mujoco.equality_constraint_label.index("/World/Connect")
                            body_id = result["path_body_map"]["/World/Body"]
                            expected_bodies = (-1, body_id) if static_first else (body_id, -1)
                            self.assertEqual(
                                (
                                    int(model.mujoco.equality_constraint_body1.numpy()[eq]),
                                    int(model.mujoco.equality_constraint_body2.numpy()[eq]),
                                ),
                                expected_bodies,
                            )
                            expected_world = expected_placed if placed else expected_stage
                            expected_anchor = expected_world if static_first else [0.25, 0.0, 0.25]
                            np.testing.assert_allclose(
                                model.mujoco.equality_constraint_anchor.numpy()[eq],
                                expected_anchor,
                                atol=1e-6,
                                rtol=0.0,
                            )
                            kind = int(model.mujoco.equality_constraint_target_kind.numpy()[eq])
                            if native_only:
                                self.assertNotIn("/World/Connect", result["path_joint_map"])
                                self.assertEqual(kind, int(MjcEqualityTargetKind.NONE))
                            else:
                                joint_id = result["path_joint_map"]["/World/Connect"]
                                self.assertEqual(kind, int(MjcEqualityTargetKind.JOINT))
                                self.assertEqual(int(model.mujoco.equality_constraint_target.numpy()[eq]), joint_id)
                                self.assertEqual(int(model.joint_type.numpy()[joint_id]), int(JointType.BALL))
                                self.assertEqual(int(model.joint_parent.numpy()[joint_id]), -1)
                                self.assertEqual(int(model.joint_child.numpy()[joint_id]), body_id)
                                np.testing.assert_allclose(
                                    model.joint_X_p.numpy()[joint_id, :3], expected_world, atol=1e-6, rtol=0.0
                                )
                                body_q = model.body_q.numpy()[body_id]
                                body_tf = wp.transform(wp.vec3(*body_q[:3]), wp.quat(*body_q[3:]))
                                child_anchor = model.joint_X_c.numpy()[joint_id, :3]
                                np.testing.assert_allclose(
                                    np.array(wp.transform_point(body_tf, wp.vec3(*child_anchor))),
                                    expected_world,
                                    atol=1e-6,
                                    rtol=0.0,
                                )

                            solver = SolverMuJoCo(model, use_mujoco_cpu=True, disable_contacts=True)
                            native = solver.mj_model
                            native_eq = int(np.flatnonzero(solver.mjc_eq_to_newton_eq.numpy()[0] == eq)[0])
                            obj1, obj2 = int(native.eq_obj1id[native_eq]), int(native.eq_obj2id[native_eq])
                            self.assertEqual(obj1 == 0, static_first)
                            self.assertEqual(obj2 == 0, not static_first)
                            self.assertEqual(int(native.eq_type[native_eq]), int(SolverMuJoCo.EqType.CONNECT))
                            self.assertTrue(bool(native.eq_active0[native_eq]))
                            data = mujoco.MjData(native)
                            mujoco.mj_forward(native, data)
                            for obj, local in (
                                (obj1, native.eq_data[native_eq, :3]),
                                (obj2, native.eq_data[native_eq, 3:6]),
                            ):
                                world_point = data.xpos[obj] + data.xmat[obj].reshape(3, 3) @ local
                                np.testing.assert_allclose(world_point, expected_world, atol=1e-5, rtol=0.0)

    @requires("pxr.Usd", *MUJOCO_MODULES)
    def test_mjc_equality_connect_blocked_local_pos(self):
        """Preserve the CONNECT material point for blocked, unset, and explicit local positions."""
        import mujoco
        from pxr import Gf, UsdGeom, UsdPhysics

        placement = wp.transform(wp.vec3(4.0, 2.0, 3.0), wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), math.pi / 2))
        # The first two cases target a transformed static default-prim collider and its
        # descendant. The third targets a transformed rigid descendant opposite a static frame.
        expected_points = {
            "collider": ([0.0, 5.0, 8.0], [-0.5, 5.5, 8.75]),
            "collider_descendant": ([-4.0, 6.0, 8.5], [-5.0, 5.5, 9.25]),
            "rigid_descendant": ([4.4, 3.2, 4.15], [4.9, 3.7, 4.525]),
            "world_empty": ([0.0, 0.0, 0.0], [0.25, -0.5, 0.75]),
            "world_default": ([3.0, 4.0, 5.0], [3.5, 4.5, 5.75]),
        }
        for target, points in expected_points.items():
            for position in ("blocked", "unset", "explicit"):
                rigid_first = target == "rigid_descendant"
                placed = target in ("collider", "collider_descendant", "rigid_descendant")
                stage = self._static_xform_connect_stage(static_first=not rigid_first, target="descendant")
                joint = UsdPhysics.Joint(stage.GetPrimAtPath("/World/Connect"))
                if not rigid_first:
                    if target.startswith("collider"):
                        world = UsdGeom.Cube.Define(stage, "/World")
                        UsdPhysics.CollisionAPI.Apply(world.GetPrim())
                    else:
                        world = UsdGeom.Xform(stage.GetPrimAtPath("/World"))
                    world.AddTranslateOp().Set(Gf.Vec3d(3.0, 4.0, 5.0))
                    world.AddRotateZOp().Set(90.0)
                    world.AddScaleOp().Set(Gf.Vec3f(2.0, 1.0, 1.0))
                    UsdGeom.Xform(stage.GetPrimAtPath("/World/Body")).SetResetXformStack(True)
                    if target in ("collider", "world_default"):
                        joint.GetBody0Rel().SetTargets([world.GetPath()])
                    elif target == "world_empty":
                        joint.GetBody0Rel().SetTargets([])

                local_pos = joint.GetLocalPos0Attr()
                local_pos.Clear()
                if position == "blocked":
                    local_pos.Block()
                    self.assertIsNone(local_pos.Get())
                elif position == "explicit":
                    local_pos.Set(Gf.Vec3f(0.25, -0.5, 0.75))
                expected_world = points[position == "explicit"]
                expected_anchor = expected_world
                if rigid_first:
                    expected_anchor = [0.65, 0.2, 0.525] if position == "explicit" else [0.15, -0.3, 0.15]

                for native_only in (False, True):
                    with self.subTest(target=target, position=position, native_only=native_only):
                        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
                        with warnings.catch_warnings(record=True) as caught:
                            warnings.simplefilter("always", newton.NewtonWarning)
                            result = builder.add_usd(
                                stage,
                                xform=placement if placed else None,
                                convert_mjc_equality_constraints=not native_only,
                                load_visual_shapes=False,
                                load_sites=False,
                            )
                        messages = [str(w.message) for w in caught]
                        self.assertEqual(len(messages), int(not native_only), messages)
                        if not native_only:
                            self.assertIn("A FREE joint parallel", messages[0])
                        model = builder.finalize(device="cpu")
                        self.assertEqual(model.mujoco.equality_constraint_count, 1)
                        eq = model.mujoco.equality_constraint_label.index("/World/Connect")
                        body = result["path_body_map"]["/World/Body"]
                        expected_bodies = (body, -1) if rigid_first else (-1, body)
                        actual_bodies = (
                            int(model.mujoco.equality_constraint_body1.numpy()[eq]),
                            int(model.mujoco.equality_constraint_body2.numpy()[eq]),
                        )
                        self.assertEqual(actual_bodies, expected_bodies)
                        np.testing.assert_allclose(
                            model.mujoco.equality_constraint_anchor.numpy()[eq], expected_anchor, atol=1e-6, rtol=0.0
                        )
                        if native_only:
                            self.assertNotIn("/World/Connect", result["path_joint_map"])
                        else:
                            joint_id = result["path_joint_map"]["/World/Connect"]
                            self.assertEqual(int(model.joint_type.numpy()[joint_id]), int(JointType.BALL))
                            np.testing.assert_allclose(
                                model.joint_X_p.numpy()[joint_id, :3], expected_world, atol=1e-6, rtol=0.0
                            )
                            body_q = model.body_q.numpy()[body]
                            body_tf = wp.transform(wp.vec3(*body_q[:3]), wp.quat(*body_q[3:]))
                            child_anchor = model.joint_X_c.numpy()[joint_id, :3]
                            np.testing.assert_allclose(
                                np.array(wp.transform_point(body_tf, wp.vec3(*child_anchor))),
                                expected_world,
                                atol=1e-5,
                                rtol=0.0,
                            )

                        solver = SolverMuJoCo(model, use_mujoco_cpu=True, disable_contacts=True)
                        native = solver.mj_model
                        native_eq = int(np.flatnonzero(solver.mjc_eq_to_newton_eq.numpy()[0] == eq)[0])
                        self.assertEqual(int(native.eq_type[native_eq]), int(SolverMuJoCo.EqType.CONNECT))
                        self.assertTrue(bool(native.eq_active0[native_eq]))
                        data = mujoco.MjData(native)
                        mujoco.mj_forward(native, data)
                        for obj, local in (
                            (int(native.eq_obj1id[native_eq]), native.eq_data[native_eq, :3]),
                            (int(native.eq_obj2id[native_eq]), native.eq_data[native_eq, 3:6]),
                        ):
                            world_point = data.xpos[obj] + data.xmat[obj].reshape(3, 3) @ local
                            np.testing.assert_allclose(world_point, expected_world, atol=1e-5, rtol=0.0)

                if target in ("world_empty", "world_default"):
                    # Ordinary orphan joints reconstruct the world frame from the child pose.
                    with self.subTest(target=target, position=position, joint="ordinary"):
                        joint.GetPrim().ClearMetadata("apiSchemas")
                        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
                        result = builder.add_usd(stage, load_visual_shapes=False, load_sites=False)
                        joint_id = result["path_joint_map"]["/World/Connect"]
                        self.assertEqual(builder.joint_parent[joint_id], -1)
                        self.assertEqual(builder.joint_type[joint_id], JointType.BALL)
                        np.testing.assert_allclose(
                            np.array(builder.joint_X_p[joint_id].p), [1.5, -0.5, 1.25], atol=1e-6, rtol=0.0
                        )

    @requires("pxr.Usd", *MUJOCO_MODULES)
    def test_mjc_equality_connect_static_xform_large_coordinates(self):
        """Preserve small anchor offsets when placement moves a distant body near the origin."""
        import mujoco
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

        far = 16_777_216.0
        placement = wp.transform(wp.vec3(-far, 0.0, 0.0), wp.quat_identity())
        for descendant in (False, True):
            expected_x = 2.0 if descendant else 1.0
            for static_first in (False, True):
                for native_only in (False, True):
                    with self.subTest(descendant=descendant, static_first=static_first, native_only=native_only):
                        stage = Usd.Stage.CreateInMemory()
                        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
                        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
                        UsdPhysics.Scene.Define(stage, "/physicsScene")
                        world = UsdGeom.Xform.Define(stage, "/World")
                        stage.SetDefaultPrim(world.GetPrim())
                        body = UsdGeom.Xform.Define(stage, "/World/Body")
                        body.AddTranslateOp().Set(Gf.Vec3d(far, 0.0, 0.0))
                        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
                        mass = UsdPhysics.MassAPI.Apply(body.GetPrim())
                        mass.CreateMassAttr(1.0)
                        mass.CreateDiagonalInertiaAttr(Gf.Vec3f(0.1))
                        target = body.GetPath()
                        if descendant:
                            frame = UsdGeom.Xform.Define(stage, "/World/Body/Frame")
                            frame.AddTranslateOp().Set(Gf.Vec3d(1.0, 0.0, 0.0))
                            target = frame.GetPath()
                        support = UsdGeom.Xform.Define(stage, "/World/Support")
                        support.AddTranslateOp().Set(Gf.Vec3d(far + expected_x, 0.0, 0.0))
                        connect = UsdPhysics.SphericalJoint.Define(stage, "/World/Connect")
                        targets = (support.GetPath(), target) if static_first else (target, support.GetPath())
                        positions = ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0))
                        if not static_first:
                            positions = positions[::-1]
                        connect.CreateBody0Rel().SetTargets([targets[0]])
                        connect.CreateBody1Rel().SetTargets([targets[1]])
                        connect.CreateLocalPos0Attr().Set(Gf.Vec3f(*positions[0]))
                        connect.CreateLocalPos1Attr().Set(Gf.Vec3f(*positions[1]))
                        connect.CreateExcludeFromArticulationAttr(True)
                        connect.GetPrim().SetMetadata(
                            "apiSchemas", Sdf.TokenListOp.Create(prependedItems=["MjcEqualityConnectAPI"])
                        )
                        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
                        expected_warning = (
                            nullcontext()
                            if native_only
                            else self.assertWarnsRegex(newton.NewtonWarning, "A FREE joint parallel")
                        )
                        with expected_warning:
                            result = builder.add_usd(
                                stage,
                                xform=placement,
                                convert_mjc_equality_constraints=not native_only,
                                load_visual_shapes=False,
                                load_sites=False,
                            )
                        model = builder.finalize(device="cpu")
                        eq = model.mujoco.equality_constraint_label.index("/World/Connect")
                        np.testing.assert_allclose(
                            model.mujoco.equality_constraint_anchor.numpy()[eq],
                            [expected_x, 0.0, 0.0],
                            atol=1e-6,
                            rtol=0.0,
                        )
                        if not native_only:
                            joint = result["path_joint_map"]["/World/Connect"]
                            np.testing.assert_allclose(
                                model.joint_X_p.numpy()[joint, :3], [expected_x, 0.0, 0.0], atol=1e-6, rtol=0.0
                            )
                            np.testing.assert_allclose(
                                model.joint_X_c.numpy()[joint, :3], [expected_x, 0.0, 0.0], atol=1e-6, rtol=0.0
                            )
                        solver = SolverMuJoCo(model, use_mujoco_cpu=True, disable_contacts=True)
                        native = solver.mj_model
                        native_eq = int(np.flatnonzero(solver.mjc_eq_to_newton_eq.numpy()[0] == eq)[0])
                        data = mujoco.MjData(native)
                        mujoco.mj_forward(native, data)
                        for obj, local in (
                            (int(native.eq_obj1id[native_eq]), native.eq_data[native_eq, :3]),
                            (int(native.eq_obj2id[native_eq]), native.eq_data[native_eq, 3:6]),
                        ):
                            world_point = data.xpos[obj] + data.xmat[obj].reshape(3, 3) @ local
                            np.testing.assert_allclose(world_point, [expected_x, 0.0, 0.0], atol=1e-6, rtol=0.0)

    @requires("pxr.Usd")
    def test_mjc_equality_connect_static_xform_without_body_is_logged(self):
        """Skip CONNECT constraints with no rigid endpoint even when warnings are errors."""
        from pxr import UsdPhysics

        anchor = "/World/Support/Anchor"
        for targets in (
            (None, anchor),
            (anchor, None),
            ("/World", anchor),
            (anchor, "/World"),
            ("/World/Support", anchor),
            (anchor, "/World/Support"),
        ):
            for native_only in (False, True):
                with self.subTest(targets=targets, native_only=native_only):
                    stage = self._static_xform_connect_stage()
                    joint = UsdPhysics.Joint(stage.GetPrimAtPath("/World/Connect"))
                    joint.GetBody0Rel().SetTargets([targets[0]] if targets[0] else [])
                    joint.GetBody1Rel().SetTargets([targets[1]] if targets[1] else [])
                    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
                    with self.assertLogs("newton._src.utils.import_usd", level="WARNING") as caught:
                        with warnings.catch_warnings():
                            warnings.simplefilter("error", newton.NewtonWarning)
                            result = builder.add_usd(
                                stage,
                                convert_mjc_equality_constraints=not native_only,
                                load_visual_shapes=False,
                                load_sites=False,
                            )
                    self.assertEqual(
                        [record.getMessage() for record in caught.records],
                        ["MuJoCo equality '/World/Connect' has no dynamic body; skipping."],
                    )
                    self.assertNotIn("/World/Connect", result["path_joint_map"])
                    model = builder.finalize(device="cpu")
                    self.assertEqual(model.mujoco.equality_constraint_count, 0)

    @requires("pxr.Usd")
    def test_mjc_equality_connect_static_xform_disabled_joint(self):
        """Apply the existing enabled-joint filter to a static-Xform CONNECT."""
        for static_first in (False, True):
            for only_enabled in (False, True):
                for native_only in (False, True):
                    with self.subTest(static_first=static_first, only_enabled=only_enabled, native_only=native_only):
                        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
                        expected_warning = (
                            self.assertWarnsRegex(newton.NewtonWarning, "A FREE joint parallel")
                            if not only_enabled and not native_only
                            else nullcontext()
                        )
                        with expected_warning:
                            result = builder.add_usd(
                                self._static_xform_connect_stage(static_first=static_first, enabled=False),
                                only_load_enabled_joints=only_enabled,
                                convert_mjc_equality_constraints=not native_only,
                                load_visual_shapes=False,
                                load_sites=False,
                            )
                        model = builder.finalize(device="cpu")
                        self.assertEqual(model.mujoco.equality_constraint_count, 0 if only_enabled else 1)
                        if not only_enabled:
                            self.assertFalse(bool(model.mujoco.equality_constraint_enabled.numpy()[0]))
                        if not only_enabled and not native_only:
                            joint = result["path_joint_map"]["/World/Connect"]
                            self.assertFalse(bool(model.joint_enabled.numpy()[joint]))
                        else:
                            self.assertNotIn("/World/Connect", result["path_joint_map"])

    @requires("pxr.Usd")
    def test_mjc_equality_connect_respects_native_nested_body_owner(self):
        """A filtered nested body must not turn a CONNECT into an ancestor-to-world pin."""
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

        outer_path = "/World/Outer"
        inner_path = f"{outer_path}/Inner"
        for descendant in (False, True):
            for static_first in (False, True):
                stage = Usd.Stage.CreateInMemory()
                UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
                UsdGeom.SetStageMetersPerUnit(stage, 1.0)
                UsdPhysics.Scene.Define(stage, "/physicsScene")
                world = UsdGeom.Xform.Define(stage, "/World")
                stage.SetDefaultPrim(world.GetPrim())
                outer = UsdGeom.Xform.Define(stage, outer_path)
                outer.AddTranslateOp().Set(Gf.Vec3d(2.0, 0.0, 0.0))
                inner = UsdGeom.Xform.Define(stage, inner_path)
                inner.SetResetXformStack(True)
                inner.AddTranslateOp().Set(Gf.Vec3d(4.0, 0.0, 0.0))
                for body, enabled in ((outer, True), (inner, False)):
                    UsdPhysics.RigidBodyAPI.Apply(body.GetPrim()).CreateRigidBodyEnabledAttr(enabled)
                    mass = UsdPhysics.MassAPI.Apply(body.GetPrim())
                    mass.CreateMassAttr(1.0)
                    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(0.1))

                target = inner.GetPath()
                local_pos = Gf.Vec3f(0.25, 0.0, 0.0)
                if descendant:
                    frame = UsdGeom.Xform.Define(stage, f"{inner_path}/Frame")
                    frame.AddTranslateOp().Set(Gf.Vec3d(0.25, 0.0, 0.0))
                    target = frame.GetPath()
                    local_pos = Gf.Vec3f(0.0)
                support = UsdGeom.Xform.Define(stage, "/World/Support")
                support.AddTranslateOp().Set(Gf.Vec3d(4.25, 0.0, 0.0))
                connect = UsdPhysics.SphericalJoint.Define(stage, "/World/Connect")
                targets = (support.GetPath(), target) if static_first else (target, support.GetPath())
                positions = (Gf.Vec3f(0.0), local_pos) if static_first else (local_pos, Gf.Vec3f(0.0))
                connect.CreateBody0Rel().SetTargets([targets[0]])
                connect.CreateBody1Rel().SetTargets([targets[1]])
                connect.CreateLocalPos0Attr().Set(positions[0])
                connect.CreateLocalPos1Attr().Set(positions[1])
                connect.CreateExcludeFromArticulationAttr(True)
                connect.GetPrim().SetMetadata(
                    "apiSchemas", Sdf.TokenListOp.Create(prependedItems=["MjcEqualityConnectAPI"])
                )

                descriptions = usd_utils.load_physics_from_range(stage, ["/"])
                descriptor = descriptions[UsdPhysics.ObjectType.SphericalJoint][1][0]
                owner = str(descriptor.body1 if static_first else descriptor.body0)
                self.assertIn(owner, (inner_path, outer_path))
                self.assertEqual(str(descriptor.body0 if static_first else descriptor.body1), "")
                for only_enabled in (False, True):
                    for native_only in (False, True):
                        with self.subTest(
                            descendant=descendant,
                            static_first=static_first,
                            only_enabled=only_enabled,
                            native_only=native_only,
                            owner=owner,
                        ):
                            builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
                            with warnings.catch_warnings(record=True) as caught:
                                warnings.simplefilter("always", newton.NewtonWarning)
                                result = builder.add_usd(
                                    stage,
                                    only_load_enabled_rigid_bodies=only_enabled,
                                    convert_mjc_equality_constraints=not native_only,
                                    load_visual_shapes=False,
                                    load_sites=False,
                                )
                            model = builder.finalize(device="cpu")
                            skipped = only_enabled and owner == inner_path
                            messages = [str(w.message) for w in caught]
                            self.assertEqual(len(messages), int(skipped or not native_only), messages)
                            if skipped:
                                self.assertRegex(messages[0], r"/World/Connect.*references unresolved body target")
                            elif not native_only:
                                self.assertIn("A FREE joint parallel", messages[0])
                            self.assertEqual(model.mujoco.equality_constraint_count, 0 if skipped else 1)
                            if skipped:
                                self.assertNotIn("/World/Connect", result["path_joint_map"])
                                continue

                            owner_idx = result["path_body_map"][owner]
                            expected_bodies = (-1, owner_idx) if static_first else (owner_idx, -1)
                            actual_bodies = (
                                int(model.mujoco.equality_constraint_body1.numpy()[0]),
                                int(model.mujoco.equality_constraint_body2.numpy()[0]),
                            )
                            self.assertEqual(actual_bodies, expected_bodies)
                            expected_x = 4.25 if static_first else (0.25 if owner == inner_path else 2.25)
                            np.testing.assert_allclose(
                                model.mujoco.equality_constraint_anchor.numpy()[0],
                                [expected_x, 0.0, 0.0],
                                atol=1e-6,
                                rtol=0.0,
                            )
                            if not native_only:
                                joint = result["path_joint_map"]["/World/Connect"]
                                np.testing.assert_allclose(
                                    model.joint_X_p.numpy()[joint, :3], [4.25, 0.0, 0.0], atol=1e-6, rtol=0.0
                                )

    @requires("pxr.Usd")
    def test_mjc_equality_weld_respects_native_nested_body_owner(self):
        """The shared equality resolver also respects filtered WELD endpoints."""
        from pxr import Gf, Sdf, UsdGeom, UsdPhysics

        outer_path = "/World/Body"
        inner_path = f"{outer_path}/Inner"
        for world_first in (False, True):
            stage = self._static_xform_connect_stage()
            inner = UsdGeom.Xform.Define(stage, inner_path)
            inner.SetResetXformStack(True)
            UsdPhysics.RigidBodyAPI.Apply(inner.GetPrim()).CreateRigidBodyEnabledAttr(False)
            mass = UsdPhysics.MassAPI.Apply(inner.GetPrim())
            mass.CreateMassAttr(1.0)
            mass.CreateDiagonalInertiaAttr(Gf.Vec3f(0.1))
            target = UsdGeom.Xform.Define(stage, f"{inner_path}/Frame").GetPath()
            stage.RemovePrim("/World/Connect")
            weld = UsdPhysics.FixedJoint.Define(stage, "/World/Weld")
            targets = ("/World", target) if world_first else (target, "/World")
            weld.CreateBody0Rel().SetTargets([targets[0]])
            weld.CreateBody1Rel().SetTargets([targets[1]])
            weld.CreateExcludeFromArticulationAttr(True)
            weld.GetPrim().SetMetadata("apiSchemas", Sdf.TokenListOp.Create(prependedItems=["MjcEqualityWeldAPI"]))
            descriptions = usd_utils.load_physics_from_range(stage, ["/"])
            descriptor = descriptions[UsdPhysics.ObjectType.FixedJoint][1][0]
            owner = str(descriptor.body1 if world_first else descriptor.body0)
            self.assertIn(owner, (inner_path, outer_path))
            for only_enabled in (False, True):
                for native_only in (False, True):
                    with self.subTest(
                        world_first=world_first, only_enabled=only_enabled, native_only=native_only, owner=owner
                    ):
                        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
                        with warnings.catch_warnings(record=True) as caught:
                            warnings.simplefilter("always", newton.NewtonWarning)
                            result = builder.add_usd(
                                stage,
                                only_load_enabled_rigid_bodies=only_enabled,
                                convert_mjc_equality_constraints=not native_only,
                                load_visual_shapes=False,
                                load_sites=False,
                            )
                        model = builder.finalize(device="cpu")
                        skipped = only_enabled and owner == inner_path
                        messages = [str(w.message) for w in caught]
                        self.assertEqual(len(messages), int(skipped or not native_only), messages)
                        if skipped:
                            self.assertRegex(messages[0], r"/World/Weld.*references unresolved body target")
                        elif not native_only:
                            self.assertIn("A FREE joint parallel", messages[0])
                        self.assertEqual(model.mujoco.equality_constraint_count, 0 if skipped else 1)
                        if skipped:
                            self.assertNotIn("/World/Weld", result["path_joint_map"])
                            continue
                        body = result["path_body_map"][owner]
                        expected = (-1, body) if world_first else (body, -1)
                        actual = (
                            int(model.mujoco.equality_constraint_body1.numpy()[0]),
                            int(model.mujoco.equality_constraint_body2.numpy()[0]),
                        )
                        self.assertEqual(actual, expected)

    @requires("pxr.Usd", *MUJOCO_MODULES)
    def test_mjc_equality_weld_default_collider_descriptor(self):
        """A default-prim collider remains a world endpoint for WELD."""
        import mujoco
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

        for world_first in (False, True):
            stage = Usd.Stage.CreateInMemory()
            UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
            UsdGeom.SetStageMetersPerUnit(stage, 1.0)
            UsdPhysics.Scene.Define(stage, "/physicsScene")
            world = UsdGeom.Cube.Define(stage, "/World")
            stage.SetDefaultPrim(world.GetPrim())
            UsdPhysics.CollisionAPI.Apply(world.GetPrim())
            body = UsdGeom.Xform.Define(stage, "/World/Body")
            body.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 2.0))
            UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
            mass = UsdPhysics.MassAPI.Apply(body.GetPrim())
            mass.CreateMassAttr(1.0)
            mass.CreateDiagonalInertiaAttr(Gf.Vec3f(0.1))
            weld = UsdPhysics.FixedJoint.Define(stage, "/World/Weld")
            targets = (world.GetPath(), body.GetPath()) if world_first else (body.GetPath(), world.GetPath())
            world_pos, body_pos = Gf.Vec3f(0.0, 0.0, 2.0), Gf.Vec3f(0.0)
            positions = (world_pos, body_pos) if world_first else (body_pos, world_pos)
            weld.CreateBody0Rel().SetTargets([targets[0]])
            weld.CreateBody1Rel().SetTargets([targets[1]])
            weld.CreateLocalPos0Attr().Set(positions[0])
            weld.CreateLocalPos1Attr().Set(positions[1])
            weld.CreateExcludeFromArticulationAttr(True)
            weld.GetPrim().SetMetadata("apiSchemas", Sdf.TokenListOp.Create(prependedItems=["MjcEqualityWeldAPI"]))

            descriptions = usd_utils.load_physics_from_range(stage, ["/"])
            descriptor = descriptions[UsdPhysics.ObjectType.FixedJoint][1][0]
            self.assertEqual(str(descriptor.body0 if world_first else descriptor.body1), "/World")
            self.assertEqual(str(descriptor.body1 if world_first else descriptor.body0), "/World/Body")
            for native_only in (False, True):
                with self.subTest(world_first=world_first, native_only=native_only):
                    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always", newton.NewtonWarning)
                        result = builder.add_usd(
                            stage,
                            convert_mjc_equality_constraints=not native_only,
                            load_visual_shapes=False,
                            load_sites=False,
                        )
                    messages = [str(w.message) for w in caught]
                    self.assertEqual(len(messages), int(not native_only), messages)
                    if not native_only:
                        self.assertIn("A FREE joint parallel", messages[0])
                    self.assertEqual(builder.shape_body[result["path_shape_map"]["/World"]], -1)
                    model = builder.finalize(device="cpu")
                    self.assertEqual(model.mujoco.equality_constraint_count, 1)
                    eq = model.mujoco.equality_constraint_label.index("/World/Weld")
                    body_id = result["path_body_map"]["/World/Body"]
                    expected = (-1, body_id) if world_first else (body_id, -1)
                    actual = (
                        int(model.mujoco.equality_constraint_body1.numpy()[eq]),
                        int(model.mujoco.equality_constraint_body2.numpy()[eq]),
                    )
                    self.assertEqual(actual, expected)
                    if native_only:
                        self.assertNotIn("/World/Weld", result["path_joint_map"])
                    else:
                        joint_id = result["path_joint_map"]["/World/Weld"]
                        self.assertEqual(int(model.joint_type.numpy()[joint_id]), int(JointType.FIXED))
                    solver = SolverMuJoCo(model, use_mujoco_cpu=True, disable_contacts=True)
                    native = solver.mj_model
                    native_eq = int(np.flatnonzero(solver.mjc_eq_to_newton_eq.numpy()[0] == eq)[0])
                    self.assertEqual(int(native.eq_type[native_eq]), int(SolverMuJoCo.EqType.WELD))
                    data = mujoco.MjData(native)
                    mujoco.mj_forward(native, data)
                    residual = data.efc_pos[data.efc_id == native_eq]
                    self.assertEqual(len(residual), 6)
                    np.testing.assert_allclose(residual, 0.0, atol=1e-6, rtol=0.0)

    @requires("pxr.Usd")
    def test_mjc_equality_connect_static_xform_rejects_unresolved_targets(self):
        """Do not turn missing, filtered, disabled, or out-of-root targets into world."""
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

        for kind in (
            "missing",
            "scope",
            "ignored",
            "ignored_collider",
            "ignored_default_collider",
            "ignored_nested_body",
            "disabled_body",
            "external",
        ):
            for static_first in (False, True):
                with self.subTest(kind=kind, static_first=static_first):
                    stage = Usd.Stage.CreateInMemory()
                    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
                    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
                    UsdPhysics.Scene.Define(stage, "/World/Imported/physicsScene")
                    body = UsdGeom.Xform.Define(stage, "/World/Imported/Body")
                    UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
                    mass = UsdPhysics.MassAPI.Apply(body.GetPrim())
                    mass.CreateMassAttr(1.0)
                    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(0.1))
                    target = "/World/Imported/Target"
                    ignore_paths = []
                    if kind == "scope":
                        UsdGeom.Scope.Define(stage, target)
                    elif kind in ("ignored", "ignored_collider"):
                        ignored = (
                            UsdGeom.Cube.Define(stage, "/World/Imported/Ignored")
                            if kind == "ignored_collider"
                            else UsdGeom.Xform.Define(stage, "/World/Imported/Ignored")
                        )
                        if kind == "ignored_collider":
                            UsdPhysics.CollisionAPI.Apply(ignored.GetPrim())
                        target = "/World/Imported/Ignored/Target"
                        UsdGeom.Xform.Define(stage, target)
                        ignore_paths = ["/World/Imported/Ignored"]
                    elif kind == "ignored_default_collider":
                        ignored = UsdGeom.Cube.Define(stage, "/Ignored")
                        stage.SetDefaultPrim(ignored.GetPrim())
                        UsdPhysics.CollisionAPI.Apply(ignored.GetPrim())
                        target = "/Ignored"
                        ignore_paths = [target]
                    elif kind == "ignored_nested_body":
                        nested = UsdGeom.Xform.Define(stage, "/World/Imported/Body/Ignored")
                        nested.SetResetXformStack(True)
                        UsdPhysics.RigidBodyAPI.Apply(nested.GetPrim())
                        target = "/World/Imported/Body/Ignored/Target"
                        UsdGeom.Xform.Define(stage, target)
                        ignore_paths = ["/World/Imported/Body/Ignored"]
                    elif kind == "disabled_body":
                        prim = UsdGeom.Xform.Define(stage, target).GetPrim()
                        UsdPhysics.RigidBodyAPI.Apply(prim).CreateRigidBodyEnabledAttr(False)
                    elif kind == "external":
                        target = "/World/Outside/Target"
                        UsdGeom.Xform.Define(stage, target)
                    connect = UsdPhysics.SphericalJoint.Define(stage, "/World/Imported/Connect")
                    other_target = str(body.GetPath())
                    if kind == "ignored_nested_body":
                        other_target = "/World/Imported/Support"
                        UsdGeom.Xform.Define(stage, other_target)
                    targets = (target, other_target) if static_first else (other_target, target)
                    connect.CreateBody0Rel().SetTargets([targets[0]])
                    connect.CreateBody1Rel().SetTargets([targets[1]])
                    connect.CreateExcludeFromArticulationAttr(True)
                    connect.GetPrim().SetMetadata(
                        "apiSchemas", Sdf.TokenListOp.Create(prependedItems=["MjcEqualityConnectAPI"])
                    )
                    for native_only in (False, True):
                        with self.subTest(native_only=native_only):
                            builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
                            with warnings.catch_warnings(record=True) as caught:
                                warnings.filterwarnings(
                                    "always",
                                    message="MjcEqualityConnectAPI on .* references unresolved body target",
                                    category=newton.NewtonWarning,
                                )
                                result = builder.add_usd(
                                    stage,
                                    root_path="/World/Imported",
                                    ignore_paths=ignore_paths,
                                    only_load_enabled_rigid_bodies=True,
                                    convert_mjc_equality_constraints=not native_only,
                                    load_visual_shapes=False,
                                    load_sites=False,
                                )
                            expected = (
                                "MjcEqualityConnectAPI on '/World/Imported/Connect' references unresolved body "
                                f"target(s) physics:body{0 if static_first else 1}='{target}'; skipping."
                            )
                            matching = []
                            for warning in caught:
                                if (
                                    isinstance(warning.message, newton.NewtonWarning)
                                    and str(warning.message) == expected
                                ):
                                    matching.append(warning)
                                else:
                                    warnings.warn_explicit(
                                        warning.message, warning.category, warning.filename, warning.lineno
                                    )
                            self.assertEqual(len(matching), 1)
                            self.assertEqual(builder.body_count, 1)
                            self.assertNotIn("/World/Imported/Connect", result["path_joint_map"])
                            model = builder.finalize(device="cpu")
                            self.assertEqual(model.mujoco.equality_constraint_count, 0)

    @requires("pxr.Usd")
    def test_mjc_equality_disabled_connect_filtering(self):
        """Test that disabled MjcEqualityConnectAPI prims honor only_load_enabled_joints."""
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        body0 = UsdGeom.Cube.Define(stage, "/World/Body0")
        body0.CreateSizeAttr(0.2)
        UsdPhysics.RigidBodyAPI.Apply(body0.GetPrim())
        UsdPhysics.CollisionAPI.Apply(body0.GetPrim())

        body1 = UsdGeom.Cube.Define(stage, "/World/Body1")
        body1.CreateSizeAttr(0.2)
        UsdPhysics.RigidBodyAPI.Apply(body1.GetPrim())
        UsdPhysics.CollisionAPI.Apply(body1.GetPrim())

        connect = UsdPhysics.SphericalJoint.Define(stage, "/World/DisabledEqualityConnect")
        connect.CreateBody0Rel().SetTargets([body0.GetPath()])
        connect.CreateBody1Rel().SetTargets([body1.GetPath()])
        connect.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        connect.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        connect.CreateLocalRot0Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        connect.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        connect.CreateJointEnabledAttr().Set(False)
        connect_prim = connect.GetPrim()
        connect_prim.SetMetadata("apiSchemas", Sdf.TokenListOp.Create(prependedItems=["MjcEqualityConnectAPI"]))

        builder = newton.ModelBuilder()
        SolverMuJoCo.register_custom_attributes(builder)
        builder.add_usd(stage, convert_mjc_equality_constraints=False)
        model = builder.finalize()

        self.assertEqual(model.mujoco.equality_constraint_count, 0)

        builder = newton.ModelBuilder()
        SolverMuJoCo.register_custom_attributes(builder)
        builder.add_usd(stage, only_load_enabled_joints=False, convert_mjc_equality_constraints=False)
        model = builder.finalize()

        self.assertEqual(model.mujoco.equality_constraint_count, 1)
        self.assertFalse(bool(model.mujoco.equality_constraint_enabled.numpy()[0]))

    @requires("pxr.Usd")
    def test_mjc_equality_weld_parsing(self):
        """Test that MjcEqualityWeldAPI on a fixed joint is parsed as a weld equality constraint."""
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        world = UsdGeom.Xform.Define(stage, "/World")
        stage.SetDefaultPrim(world.GetPrim())

        body0 = UsdGeom.Cube.Define(stage, "/World/Body0")
        body0.CreateSizeAttr(0.2)
        body0_prim = body0.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(body0_prim)
        UsdPhysics.CollisionAPI.Apply(body0_prim)

        body1 = UsdGeom.Cube.Define(stage, "/World/Body1")
        body1.CreateSizeAttr(0.2)
        body1.AddTranslateOp().Set(Gf.Vec3f(1.0, 0.0, 0.0))
        body1_prim = body1.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(body1_prim)
        UsdPhysics.CollisionAPI.Apply(body1_prim)

        site1 = UsdGeom.Xform.Define(stage, "/World/Body1/Site1")
        site1.AddTranslateOp().Set(Gf.Vec3f(0.2, -0.1, 0.3))
        site1.GetPrim().SetMetadata("apiSchemas", Sdf.TokenListOp.Create(prependedItems=["MjcSiteAPI"]))

        sqrt_half = math.sqrt(0.5)
        weld = UsdPhysics.FixedJoint.Define(stage, "/World/EqualityWeld")
        weld.CreateBody0Rel().SetTargets([body0.GetPath()])
        weld.CreateBody1Rel().SetTargets([site1.GetPath()])
        weld.CreateLocalPos0Attr().Set(Gf.Vec3f(0.25, -0.2, 0.1))
        weld.CreateLocalPos1Attr().Set(Gf.Vec3f(0.1, 0.3, -0.2))
        weld.CreateLocalRot0Attr().Set(Gf.Quatf(sqrt_half, 0.0, 0.0, sqrt_half))
        weld.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        weld.CreateExcludeFromArticulationAttr().Set(True)
        weld_prim = weld.GetPrim()
        weld_prim.SetMetadata("apiSchemas", Sdf.TokenListOp.Create(prependedItems=["MjcEqualityWeldAPI"]))
        weld_prim.CreateAttribute("mjc:torqueScale", Sdf.ValueTypeNames.Float).Set(2.5)

        weld_world = UsdPhysics.FixedJoint.Define(stage, "/World/EqualityWeldBodyToWorld")
        weld_world.CreateBody0Rel().SetTargets([body0.GetPath()])
        weld_world.CreateBody1Rel().SetTargets([world.GetPath()])
        weld_world.CreateLocalPos0Attr().Set(Gf.Vec3f(0.4, 0.5, 0.6))
        weld_world.CreateLocalPos1Attr().Set(Gf.Vec3f(0.1, 0.2, 0.3))
        weld_world.CreateLocalRot0Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        weld_world.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        weld_world.CreateExcludeFromArticulationAttr().Set(True)
        weld_world.GetPrim().SetMetadata("apiSchemas", Sdf.TokenListOp.Create(prependedItems=["MjcEqualityWeldAPI"]))

        builder = newton.ModelBuilder()
        SolverMuJoCo.register_custom_attributes(builder)
        result = builder.add_usd(
            stage,
            load_sites=False,
            schema_resolvers=[usd.SchemaResolverMjc()],
            convert_mjc_equality_constraints=False,
        )
        self.assertEqual(builder.body_count, 2)
        self.assertEqual(builder.joint_count, 2)
        self.assertEqual(builder.joint_type.count(newton.JointType.FREE), 2)
        self.assertEqual(builder.joint_dof_count, 12)
        self.assertEqual(builder.joint_coord_count, 14)
        model = builder.finalize()

        self.assertNotIn("/World/EqualityWeld", result["path_joint_map"])
        self.assertNotIn("/World/EqualityWeldBodyToWorld", result["path_joint_map"])
        self.assertEqual(model.joint_count, 2)
        self.assertEqual(model.joint_dof_count, 12)
        self.assertEqual(model.joint_coord_count, 14)
        self.assertEqual(model.mujoco.equality_constraint_count, 2)
        weld_eq = model.mujoco.equality_constraint_label.index("/World/EqualityWeld")
        world_eq = model.mujoco.equality_constraint_label.index("/World/EqualityWeldBodyToWorld")
        body0_idx = result["path_body_map"]["/World/Body0"]
        body1_idx = result["path_body_map"]["/World/Body1"]
        self.assertEqual(model.mujoco.equality_constraint_body1.numpy()[weld_eq], body0_idx)
        self.assertEqual(model.mujoco.equality_constraint_body2.numpy()[weld_eq], body1_idx)
        np.testing.assert_allclose(
            model.mujoco.equality_constraint_anchor.numpy()[weld_eq],
            np.array([0.2, -0.1, 0.3], dtype=np.float32),
            rtol=1e-6,
            atol=1e-6,
        )
        # relpose.p is where the anchor sits in body0's frame when the joint frames coincide:
        # localPos0 + Rz(90) * (site - (site + localPos1)) = (0.25, -0.2, 0.1) + (0.3, -0.1, 0.2).
        np.testing.assert_allclose(
            model.mujoco.equality_constraint_relpose.numpy()[weld_eq],
            np.array([0.55, -0.3, 0.3, 0.0, 0.0, sqrt_half, sqrt_half], dtype=np.float32),
            rtol=1e-6,
            atol=1e-6,
        )
        np.testing.assert_allclose(
            model.mujoco.equality_constraint_torquescale.numpy()[weld_eq], np.array(2.5), rtol=1e-6, atol=1e-6
        )
        np.testing.assert_allclose(model.mujoco.eq_solref.numpy()[weld_eq], np.array([0.02, 1.0], dtype=np.float32))
        np.testing.assert_allclose(
            model.mujoco.eq_solimp.numpy()[weld_eq],
            np.array([0.9, 0.95, 0.001, 0.5, 2.0], dtype=np.float32),
        )
        self.assertEqual(model.mujoco.equality_constraint_body1.numpy()[world_eq], body0_idx)
        self.assertEqual(model.mujoco.equality_constraint_body2.numpy()[world_eq], -1)
        np.testing.assert_allclose(
            model.mujoco.equality_constraint_anchor.numpy()[world_eq],
            np.array([0.1, 0.2, 0.3], dtype=np.float32),
            rtol=1e-6,
            atol=1e-6,
        )
        np.testing.assert_allclose(
            model.mujoco.equality_constraint_relpose.numpy()[world_eq],
            np.array([0.4, 0.5, 0.6, 0.0, 0.0, 0.0, 1.0], dtype=np.float32),
            rtol=1e-6,
            atol=1e-6,
        )

    @staticmethod
    def _authored_weld_stage(target, closed_loop=False):
        """Build a USD weld whose two frames coincide at the authored poses.

        ``target`` is ``"body"``, ``"site"`` or ``"rotated site"`` (the weld's body1 side). With ``closed_loop``, body0
        hangs from a world hinge and body1 from body0 on a ball joint inside one articulation, so the weld closes a
        loop and locks the ball, under gravity; otherwise both bodies are free and gravity is off. Returns the stage
        and the weld's frames in body0 and body1.
        """
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

        def rotation(axis, angle):
            return wp.quat_from_axis_angle(wp.normalize(wp.vec3(*axis)), angle)

        def gf_quat(q):
            return Gf.Quatf(float(q[3]), float(q[0]), float(q[1]), float(q[2]))

        def gf_vec(v):
            return Gf.Vec3f(*(float(x) for x in v))

        body0_pose = wp.transform(wp.vec3(0.1, -0.3, 1.0), rotation((0.0, 1.0, 1.0), 0.4))
        frame0 = wp.transform(wp.vec3(0.25, -0.2, 0.1), rotation((0.0, 0.0, 1.0), 0.5 * math.pi))
        local_pose1 = wp.transform(wp.vec3(0.1, 0.3, -0.2), rotation((1.0, 2.0, 3.0), 0.7))
        site_rot = rotation((3.0, -1.0, 2.0), 0.9) if target == "rotated site" else wp.quat_identity()
        site_xform = wp.transform(wp.vec3(0.2, -0.1, 0.3), site_rot)
        frame1 = local_pose1 if target == "body" else site_xform * local_pose1
        body1_pose = body0_pose * frame0 * wp.transform_inverse(frame1)

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        scene = UsdPhysics.Scene.Define(stage, "/physicsScene")
        if not closed_loop:
            scene.CreateGravityMagnitudeAttr(0.0)
        world = UsdGeom.Xform.Define(stage, "/World")
        stage.SetDefaultPrim(world.GetPrim())
        bodies = []
        for name, pose in (("Body0", body0_pose), ("Body1", body1_pose)):
            body = UsdGeom.Xform.Define(stage, f"/World/{name}")
            body.AddTranslateOp().Set(Gf.Vec3d(*(float(x) for x in wp.transform_get_translation(pose))))
            body.AddOrientOp().Set(gf_quat(wp.transform_get_rotation(pose)))
            UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
            mass = UsdPhysics.MassAPI.Apply(body.GetPrim())
            mass.CreateMassAttr(1.0)
            mass.CreateCenterOfMassAttr(Gf.Vec3f(0.0, 0.15, -0.1))
            mass.CreateDiagonalInertiaAttr(Gf.Vec3f(0.01, 0.02, 0.03))
            bodies.append(body)
        if closed_loop:
            UsdPhysics.ArticulationRootAPI.Apply(world.GetPrim())
            hinge = UsdPhysics.RevoluteJoint.Define(stage, "/World/Hinge")
            hinge.CreateBody1Rel().SetTargets([bodies[0].GetPath()])
            hinge.CreateAxisAttr("X")
            hinge.CreateLocalPos0Attr().Set(gf_vec(wp.transform_get_translation(body0_pose)))
            hinge.CreateLocalRot0Attr().Set(gf_quat(wp.transform_get_rotation(body0_pose)))
            ball_frame = wp.transform_inverse(body0_pose) * body1_pose
            ball = UsdPhysics.SphericalJoint.Define(stage, "/World/Ball")
            ball.CreateBody0Rel().SetTargets([bodies[0].GetPath()])
            ball.CreateBody1Rel().SetTargets([bodies[1].GetPath()])
            ball.CreateLocalPos0Attr().Set(gf_vec(wp.transform_get_translation(ball_frame)))
            ball.CreateLocalRot0Attr().Set(gf_quat(wp.transform_get_rotation(ball_frame)))
        target1 = bodies[1].GetPath()
        if target != "body":
            site = UsdGeom.Xform.Define(stage, "/World/Body1/Site1")
            site.AddTranslateOp().Set(gf_vec(wp.transform_get_translation(site_xform)))
            if target == "rotated site":
                site.AddOrientOp().Set(gf_quat(site_rot))
            site.GetPrim().SetMetadata("apiSchemas", Sdf.TokenListOp.Create(prependedItems=["MjcSiteAPI"]))
            target1 = site.GetPath()
        weld = UsdPhysics.FixedJoint.Define(stage, "/World/EqualityWeld")
        weld.CreateBody0Rel().SetTargets([bodies[0].GetPath()])
        weld.CreateBody1Rel().SetTargets([target1])
        weld.CreateLocalPos0Attr().Set(gf_vec(wp.transform_get_translation(frame0)))
        weld.CreateLocalRot0Attr().Set(gf_quat(wp.transform_get_rotation(frame0)))
        weld.CreateLocalPos1Attr().Set(gf_vec(wp.transform_get_translation(local_pose1)))
        weld.CreateLocalRot1Attr().Set(gf_quat(wp.transform_get_rotation(local_pose1)))
        weld.CreateExcludeFromArticulationAttr().Set(True)
        weld.GetPrim().SetMetadata("apiSchemas", Sdf.TokenListOp.Create(prependedItems=["MjcEqualityWeldAPI"]))
        return stage, frame0, frame1

    @requires("pxr.Usd")
    def test_converted_world_weld_frames_follow_the_import_xform(self):
        """Hold a USD weld's body at the weld's target, placed by the import transform, in the converted frames."""
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

        def gf_quat(q):
            return Gf.Quatf(float(q[3]), float(q[0]), float(q[1]), float(q[2]))

        pose0 = wp.transform(
            wp.vec3(0.3, -0.2, 1.1), wp.quat_from_axis_angle(wp.normalize(wp.vec3(1.0, 1.0, 0.0)), 0.5)
        )
        pose1 = wp.transform(wp.vec3(0.1, 0.2, -0.05), wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 0.3))
        xform = wp.transform(wp.vec3(1.0, 2.0, 3.0), wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 0.7))
        for world_side in ("body0", "body1"):
            with self.subTest(world_side=world_side):
                stage = Usd.Stage.CreateInMemory()
                UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
                UsdGeom.SetStageMetersPerUnit(stage, 1.0)
                UsdPhysics.Scene.Define(stage, "/physicsScene")
                world = UsdGeom.Xform.Define(stage, "/World")
                stage.SetDefaultPrim(world.GetPrim())
                body = UsdGeom.Xform.Define(stage, "/World/Body")
                body.AddTranslateOp().Set(Gf.Vec3d(0.5, 0.0, 1.0))
                UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
                mass = UsdPhysics.MassAPI.Apply(body.GetPrim())
                mass.CreateMassAttr(1.0)
                mass.CreateDiagonalInertiaAttr(Gf.Vec3f(0.01, 0.01, 0.01))
                # The weld's frames don't coincide at the authored pose, so the body has a target to move to.
                weld = UsdPhysics.FixedJoint.Define(stage, "/World/Weld")
                world_pose, body_pose = (pose0, pose1) if world_side == "body0" else (pose1, pose0)
                rel_world, rel_body = ("Body0", "Body1") if world_side == "body0" else ("Body1", "Body0")
                weld.GetPrim().GetRelationship(f"physics:{rel_body.lower()}").SetTargets([body.GetPath()])
                weld.GetPrim().CreateRelationship(f"physics:{rel_world.lower()}")
                for side, pose in ((rel_world, world_pose), (rel_body, body_pose)):
                    index = side[-1]
                    weld.GetPrim().GetAttribute(f"physics:localPos{index}").Set(Gf.Vec3f(*pose.p))
                    weld.GetPrim().GetAttribute(f"physics:localRot{index}").Set(gf_quat(pose.q))
                weld.CreateExcludeFromArticulationAttr().Set(True)
                weld.GetPrim().SetMetadata("apiSchemas", Sdf.TokenListOp.Create(prependedItems=["MjcEqualityWeldAPI"]))

                builder = newton.ModelBuilder()
                SolverMuJoCo.register_custom_attributes(builder)
                with self.assertWarnsRegex(newton.NewtonWarning, "another joint already connects"):
                    builder.add_usd(stage, xform=xform, schema_resolvers=[usd.SchemaResolverMjc()])
                j = builder.joint_label.index("/World/Weld")
                self.assertEqual(builder.joint_parent[j], -1)
                # The two frames coincide when the body sits at xform * world_pose * inverse(body_pose).
                implied = builder.joint_X_p[j] * wp.transform_inverse(builder.joint_X_c[j])
                target = xform * world_pose * wp.transform_inverse(body_pose)
                np.testing.assert_allclose(np.array(implied.p), np.array(target.p), atol=1e-5)
                q_a, q_e = np.array(implied.q), np.array(target.q)
                np.testing.assert_allclose(q_a * np.sign(q_a @ q_e), q_e, atol=1e-5)

    @requires("pxr.Usd", *MUJOCO_MODULES)
    def test_mjc_equality_weld_holds_its_authored_pose(self):
        """Verify SolverMuJoCo holds two free bodies still under a USD weld authored at a satisfied pose."""
        for target in ("body", "site", "rotated site"):
            for convert in (False, True):
                with self.subTest(target=target, convert=convert):
                    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
                    SolverMuJoCo.register_custom_attributes(builder)
                    builder.add_usd(
                        self._authored_weld_stage(target)[0],
                        load_sites=False,
                        schema_resolvers=[usd.SchemaResolverMjc()],
                        convert_mjc_equality_constraints=convert,
                    )
                    model = builder.finalize()
                    solver = SolverMuJoCo(model)
                    # The imported weld is the only active row; the others are inactive kinematic-root welds.
                    active = np.flatnonzero(solver.mj_model.eq_active0)
                    self.assertEqual(len(active), 1)
                    self.assertEqual(int(solver.mj_model.eq_type[active[0]]), int(SolverMuJoCo.EqType.WELD))
                    state_0, state_1, control = model.state(), model.state(), model.control()
                    start = state_0.body_q.numpy().copy()
                    for _ in range(50):
                        solver.step(state_0, state_1, control, None, 1.0e-3)
                        state_0, state_1 = state_1, state_0
                    # A satisfied weld applies no impulse, so neither body moves.
                    np.testing.assert_allclose(state_0.body_q.numpy()[:, :3], start[:, :3], atol=1.0e-5)
                    np.testing.assert_allclose(state_0.body_qd.numpy(), 0.0, atol=1.0e-4)

    @requires("pxr.Usd", *MUJOCO_MODULES)
    def test_mjc_equality_conversion_roundtrips_to_mujoco(self):
        """Converted USD MJC equalities recreate the same MuJoCo equality constraints."""
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

        def build_stage():
            stage = Usd.Stage.CreateInMemory()
            UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
            UsdGeom.SetStageMetersPerUnit(stage, 1.0)
            UsdPhysics.Scene.Define(stage, "/physicsScene")

            articulation = UsdGeom.Xform.Define(stage, "/World/Articulation")
            UsdPhysics.ArticulationRootAPI.Apply(articulation.GetPrim())

            root = UsdGeom.Cube.Define(stage, "/World/Articulation/Root")
            root.CreateSizeAttr(0.2)
            UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
            UsdPhysics.CollisionAPI.Apply(root.GetPrim())

            link1 = UsdGeom.Cube.Define(stage, "/World/Articulation/Link1")
            link1.CreateSizeAttr(0.2)
            UsdPhysics.RigidBodyAPI.Apply(link1.GetPrim())
            UsdPhysics.CollisionAPI.Apply(link1.GetPrim())

            link2 = UsdGeom.Cube.Define(stage, "/World/Articulation/Link2")
            link2.CreateSizeAttr(0.2)
            UsdPhysics.RigidBodyAPI.Apply(link2.GetPrim())
            UsdPhysics.CollisionAPI.Apply(link2.GetPrim())

            fixed = UsdPhysics.FixedJoint.Define(stage, "/World/Articulation/RootToWorld")
            fixed.CreateBody0Rel().SetTargets([root.GetPath()])
            fixed.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
            fixed.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
            fixed.CreateLocalRot0Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
            fixed.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))

            joint1 = UsdPhysics.RevoluteJoint.Define(stage, "/World/Articulation/Joint1")
            joint1.CreateBody0Rel().SetTargets([root.GetPath()])
            joint1.CreateBody1Rel().SetTargets([link1.GetPath()])
            joint1.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
            joint1.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
            joint1.CreateLocalRot0Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
            joint1.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
            joint1.CreateAxisAttr().Set("Z")

            joint2 = UsdPhysics.RevoluteJoint.Define(stage, "/World/Articulation/Joint2")
            joint2.CreateBody0Rel().SetTargets([link1.GetPath()])
            joint2.CreateBody1Rel().SetTargets([link2.GetPath()])
            joint2.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
            joint2.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
            joint2.CreateLocalRot0Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
            joint2.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
            joint2.CreateAxisAttr().Set("Z")
            joint2_prim = joint2.GetPrim()
            joint2_prim.SetMetadata("apiSchemas", Sdf.TokenListOp.Create(prependedItems=["MjcEqualityJointAPI"]))
            joint2_prim.CreateRelationship("mjc:target").SetTargets([joint1.GetPrim().GetPath()])
            joint2_prim.CreateAttribute("mjc:coef0", Sdf.ValueTypeNames.Double).Set(0.5)
            joint2_prim.CreateAttribute("mjc:coef1", Sdf.ValueTypeNames.Double).Set(1.5)
            joint2_prim.CreateAttribute("mjc:coef2", Sdf.ValueTypeNames.Double).Set(0.1)
            joint2_prim.CreateAttribute("mjc:coef3", Sdf.ValueTypeNames.Double).Set(0.05)
            joint2_prim.CreateAttribute("mjc:coef4", Sdf.ValueTypeNames.Double).Set(0.02)
            joint2_prim.CreateAttribute("mjc:solref", Sdf.ValueTypeNames.DoubleArray).Set([0.03, 0.8])
            joint2_prim.CreateAttribute("mjc:solimp", Sdf.ValueTypeNames.DoubleArray).Set([0.6, 0.7, 0.004, 0.5, 1.5])

            connect = UsdPhysics.SphericalJoint.Define(stage, "/World/Articulation/EqualityConnect")
            connect.CreateBody0Rel().SetTargets([root.GetPath()])
            connect.CreateBody1Rel().SetTargets([link2.GetPath()])
            connect.CreateLocalPos0Attr().Set(Gf.Vec3f(0.1, 0.2, 0.3))
            connect.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
            connect.CreateLocalRot0Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
            connect.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
            connect.CreateExcludeFromArticulationAttr().Set(True)
            connect_prim = connect.GetPrim()
            connect_prim.SetMetadata("apiSchemas", Sdf.TokenListOp.Create(prependedItems=["MjcEqualityConnectAPI"]))
            connect_prim.CreateAttribute("mjc:solref", Sdf.ValueTypeNames.DoubleArray).Set([0.04, 0.7])
            connect_prim.CreateAttribute("mjc:solimp", Sdf.ValueTypeNames.DoubleArray).Set([0.8, 0.9, 0.002, 0.6, 3.0])

            sqrt_half = math.sqrt(0.5)
            weld = UsdPhysics.FixedJoint.Define(stage, "/World/Articulation/EqualityWeld")
            weld.CreateBody0Rel().SetTargets([link2.GetPath()])
            weld.CreateLocalPos0Attr().Set(Gf.Vec3f(0.2, 0.3, 0.4))
            weld.CreateLocalPos1Attr().Set(Gf.Vec3f(0.05, -0.1, 0.2))
            weld.CreateLocalRot0Attr().Set(Gf.Quatf(sqrt_half, 0.0, 0.0, sqrt_half))
            weld.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
            weld.CreateExcludeFromArticulationAttr().Set(True)
            weld.CreateJointEnabledAttr().Set(False)
            weld_prim = weld.GetPrim()
            weld_prim.SetMetadata("apiSchemas", Sdf.TokenListOp.Create(prependedItems=["MjcEqualityWeldAPI"]))
            weld_prim.CreateAttribute("mjc:torqueScale", Sdf.ValueTypeNames.Float).Set(2.5)
            weld_prim.CreateAttribute("mjc:solref", Sdf.ValueTypeNames.DoubleArray).Set([0.05, 1.2])
            weld_prim.CreateAttribute("mjc:solimp", Sdf.ValueTypeNames.DoubleArray).Set([0.7, 0.8, 0.003, 0.4, 2.0])
            return stage

        legacy_builder = newton.ModelBuilder()
        SolverMuJoCo.register_custom_attributes(legacy_builder)
        legacy_builder.add_usd(
            build_stage(),
            only_load_enabled_joints=False,
            convert_mjc_equality_constraints=False,
        )
        legacy_model = legacy_builder.finalize()
        legacy_solver = SolverMuJoCo(legacy_model)

        converted_builder = newton.ModelBuilder()
        SolverMuJoCo.register_custom_attributes(converted_builder)
        converted_builder.add_usd(build_stage(), only_load_enabled_joints=False)
        converted_model = converted_builder.finalize()
        converted_solver = SolverMuJoCo(converted_model)

        self.assertEqual(converted_model.mujoco.equality_constraint_count, 3)
        eq_types = converted_model.mujoco.equality_constraint_type.numpy()
        target_kinds = converted_model.mujoco.equality_constraint_target_kind.numpy()
        self.assertEqual(eq_types.tolist().count(int(newton.solvers.SolverMuJoCo.EqType.CONNECT)), 1)
        self.assertEqual(eq_types.tolist().count(int(newton.solvers.SolverMuJoCo.EqType.WELD)), 1)
        self.assertEqual(eq_types.tolist().count(int(newton.solvers.SolverMuJoCo.EqType.JOINT)), 1)
        self.assertEqual(target_kinds.tolist().count(int(MjcEqualityTargetKind.JOINT)), 2)
        joint_eq = int(np.flatnonzero(eq_types == int(newton.solvers.SolverMuJoCo.EqType.JOINT))[0])
        self.assertEqual(target_kinds[joint_eq], int(MjcEqualityTargetKind.NONE))
        np.testing.assert_allclose(
            converted_model.mujoco.equality_constraint_polycoef.numpy()[joint_eq],
            np.array([0.5, 1.5, 0.1, 0.05, 0.02], dtype=np.float32),
        )

        self.assertEqual(converted_solver.mj_model.neq, legacy_solver.mj_model.neq)

        def equality_rows(solver):
            rows = []
            for i in range(solver.mj_model.neq):
                rows.append(
                    (
                        int(solver.mj_model.eq_type[i]),
                        bool(solver.mj_model.eq_active0[i]),
                        int(solver.mj_model.eq_obj1id[i]),
                        int(solver.mj_model.eq_obj2id[i]),
                        np.array(solver.mj_model.eq_data[i], dtype=np.float32),
                        np.array(solver.mj_model.eq_solref[i], dtype=np.float32),
                        np.array(solver.mj_model.eq_solimp[i], dtype=np.float32),
                    )
                )
            return sorted(rows, key=lambda row: (row[0], row[1], row[2], row[3], tuple(np.round(row[4], 8))))

        for converted_row, legacy_row in zip(
            equality_rows(converted_solver),
            equality_rows(legacy_solver),
            strict=True,
        ):
            self.assertEqual(converted_row[:4], legacy_row[:4])
            np.testing.assert_allclose(converted_row[4], legacy_row[4], atol=1e-6)
            np.testing.assert_allclose(converted_row[5], legacy_row[5], atol=1e-6)
            np.testing.assert_allclose(converted_row[6], legacy_row[6], atol=1e-6)

    @requires("pxr.Usd")
    @_expect_jointless_articulation_warning
    def test_joint_ordering_cycle_raises(self):
        """Reject invalid joint graphs and propagate topological sort errors."""
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        articulation = UsdGeom.Xform.Define(stage, "/World/Articulation")
        UsdPhysics.ArticulationRootAPI.Apply(articulation.GetPrim())

        base = UsdGeom.Cube.Define(stage, "/World/Articulation/Base")
        base.CreateSizeAttr(0.2)
        UsdPhysics.RigidBodyAPI.Apply(base.GetPrim())
        UsdPhysics.CollisionAPI.Apply(base.GetPrim())

        child = UsdGeom.Cube.Define(stage, "/World/Articulation/Child")
        child.CreateSizeAttr(0.2)
        UsdPhysics.RigidBodyAPI.Apply(child.GetPrim())
        UsdPhysics.CollisionAPI.Apply(child.GetPrim())

        joint_x = UsdPhysics.PrismaticJoint.Define(stage, "/World/Articulation/JointX")
        joint_x.CreateBody0Rel().SetTargets([base.GetPath()])
        joint_x.CreateBody1Rel().SetTargets([child.GetPath()])
        joint_x.CreateAxisAttr().Set("X")
        joint_x.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        joint_x.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        joint_x.CreateLocalRot0Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        joint_x.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))

        with mock.patch(
            "newton._src.utils.topology.topological_sort_undirected",
            side_effect=ValueError("Joint graph contains a cycle at body 0"),
        ):
            builder = newton.ModelBuilder()
            with self.assertRaises(ValueError):
                builder.add_usd(stage, joint_ordering="dfs", load_visual_shapes=False, load_sites=False)

        joint_x = UsdPhysics.FixedJoint.Define(stage, joint_x.GetPath())
        frame0 = UsdGeom.Xform.Define(stage, "/World/Articulation/Base/Frame0")
        frame1 = UsdGeom.Xform.Define(stage, "/World/Articulation/Base/Frame1")
        for articulated in (True, False):
            if not articulated:
                articulation.GetPrim().RemoveAPI(UsdPhysics.ArticulationRootAPI)
            for body0, body1 in ((base, base), (frame0, frame1)):
                joint_x.CreateBody0Rel().SetTargets([body0.GetPath()])
                joint_x.CreateBody1Rel().SetTargets([body1.GetPath()])
                for joint_ordering in ("dfs", "bfs", None):
                    for enabled, only_load_enabled in ((True, True), (False, False)):
                        with self.subTest(
                            articulated=articulated,
                            body0=body0.GetPath(),
                            body1=body1.GetPath(),
                            joint_ordering=joint_ordering,
                            enabled=enabled,
                        ):
                            joint_x.CreateJointEnabledAttr().Set(enabled)
                            builder = newton.ModelBuilder()
                            with self.assertRaisesRegex(
                                ValueError,
                                r"/World/Articulation/JointX.*same rigid body /World/Articulation/Base",
                            ):
                                builder.add_usd(
                                    stage,
                                    joint_ordering=joint_ordering,
                                    only_load_enabled_joints=only_load_enabled,
                                    load_visual_shapes=False,
                                    load_sites=False,
                                )

            for enabled, ignore_paths in (
                (False, []),
                (True, ["/World/Articulation/Joint.*"]),
                (True, ["/World/Articulation/Base.*"]),
            ):
                with self.subTest(articulated=articulated, enabled=enabled, ignore_paths=ignore_paths):
                    joint_x.CreateJointEnabledAttr().Set(enabled)
                    builder = newton.ModelBuilder()
                    result = builder.add_usd(
                        stage, ignore_paths=ignore_paths, load_visual_shapes=False, load_sites=False
                    )
                    self.assertNotIn(str(joint_x.GetPath()), result["path_joint_map"])

    @requires("pxr.Usd")
    def test_scene_path(self):
        """Return the selected scene path without parsing the physics range again."""
        from pxr import Usd, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        scene = UsdPhysics.Scene.Define(stage, "/Scene")
        scene.CreateGravityMagnitudeAttr(2.0)

        # Patch Newton's compat wrapper rather than the OpenUSD entry point, whose name
        # differs across OpenUSD versions.
        load_physics = usd_utils.load_physics_from_range
        with mock.patch.object(usd_utils, "load_physics_from_range", wraps=load_physics) as load_physics_mock:
            result = newton.ModelBuilder().add_usd(stage)

        load_physics_mock.assert_called_once()
        self.assertEqual(result["physics_scene_path"], "/Scene")
        self.assertEqual(result["scene_attributes"]["physics:gravityMagnitude"], 2.0)

    @requires("pxr.Usd")
    def test_scene_honors_ignore_paths(self):
        """Skip an ignored scene, whether or not the pattern is a plain path."""
        from pxr import Usd, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdPhysics.Scene.Define(stage, "/Ignored/Scene").CreateGravityMagnitudeAttr(2.0)
        UsdPhysics.Scene.Define(stage, "/Kept").CreateGravityMagnitudeAttr(3.0)

        for ignore_paths in (["/Ignored"], ["/Ignored.*"], [".*/Scene$"]):
            with self.subTest(ignore_paths=ignore_paths):
                builder = newton.ModelBuilder()
                result = builder.add_usd(stage, ignore_paths=ignore_paths)
                self.assertEqual(result["physics_scene_path"], "/Kept")
                self.assertAlmostEqual(float(wp.length(builder.gravity)), 3.0, places=5)

        builder = newton.ModelBuilder()
        default_gravity = builder.gravity
        result = builder.add_usd(stage, ignore_paths=[".*Scene", "/Kept.*"])
        self.assertIsNone(result["physics_scene_path"])
        self.assertEqual(builder.gravity, default_gravity)

    @requires("pxr.Usd")
    def test_scene_gravity_enabled_parsing(self):
        """Test that gravity_enabled is parsed correctly from USD scene."""
        from pxr import Usd, UsdGeom, UsdPhysics

        # Test with gravity enabled (default)
        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        body = UsdGeom.Cube.Define(stage, "/Body")
        body_prim = body.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(body_prim)
        UsdPhysics.CollisionAPI.Apply(body_prim)

        builder = newton.ModelBuilder()
        builder.add_usd(stage)

        # Gravity should be enabled (non-zero)
        self.assertGreater(np.linalg.norm(np.asarray(builder.gravity)), 0.0)

        # Test with gravity disabled via newton:gravityEnabled
        stage2 = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage2, UsdGeom.Tokens.z)
        scene = UsdPhysics.Scene.Define(stage2, "/physicsScene")
        scene_prim = scene.GetPrim()
        scene_prim.ApplyAPI("NewtonSceneAPI")
        scene_prim.GetAttribute("newton:gravityEnabled").Set(False)

        body2 = UsdGeom.Cube.Define(stage2, "/Body")
        body2_prim = body2.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(body2_prim)
        UsdPhysics.CollisionAPI.Apply(body2_prim)

        builder2 = newton.ModelBuilder()
        builder2.add_usd(stage2)

        # Gravity should be disabled (zero)
        np.testing.assert_allclose(builder2.gravity, (0.0, 0.0, 0.0))

    @requires("pxr.Usd")
    def test_scene_gravity_non_unit_linear_unit(self):
        """Test non-unit linear unit warning and unscaled PhysicsScene gravity."""
        from pxr import Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 0.01)
        scene = UsdPhysics.Scene.Define(stage, "/physicsScene")
        scene.CreateGravityMagnitudeAttr().Set(12.34)

        body = UsdGeom.Cube.Define(stage, "/Body")
        body_prim = body.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(body_prim)
        UsdPhysics.CollisionAPI.Apply(body_prim)

        builder = newton.ModelBuilder()
        with self.assertWarnsRegex(UserWarning, "non-unit linear units are not supported"):
            builder.add_usd(stage)

        np.testing.assert_allclose(builder.gravity, (0.0, 0.0, -12.34), atol=1.0e-6)

    @requires("pxr.Usd")
    def test_scene_gravity_direction(self):
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        scene = UsdPhysics.Scene.Define(stage, "/physicsScene")
        scene.CreateGravityDirectionAttr().Set(Gf.Vec3f(3.0, 4.0, 0.0))
        scene.CreateGravityMagnitudeAttr().Set(10.0)

        body = UsdGeom.Cube.Define(stage, "/Body")
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
        UsdPhysics.CollisionAPI.Apply(body.GetPrim())

        builder = newton.ModelBuilder()
        builder.add_usd(stage)
        np.testing.assert_allclose(builder.gravity, (6.0, 8.0, 0.0), atol=1.0e-6)

        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        builder.begin_world()
        builder.add_usd(
            stage,
            xform=wp.transform(wp.vec3(), wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 0.5 * wp.pi)),
        )
        np.testing.assert_allclose(builder.world_gravity[0], (6.0, 8.0, 0.0), atol=1.0e-5)

        builder = newton.ModelBuilder()
        builder.add_usd(
            stage,
            xform=wp.transform(wp.vec3(), wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 0.5 * wp.pi)),
            override_root_xform=True,
        )
        np.testing.assert_allclose(builder.gravity, (6.0, 8.0, 0.0), atol=1.0e-5)

        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
        scene.GetGravityDirectionAttr().Set(Gf.Vec3f(0.0, -1.0, 0.0))
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        builder.add_usd(stage)
        np.testing.assert_allclose(builder.gravity, (0.0, 0.0, -10.0), atol=1.0e-5)

        # Unauthored direction/magnitude sentinels resolve to standard gravity along -up_axis
        stage2 = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage2, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage2, 1.0)
        UsdPhysics.Scene.Define(stage2, "/physicsScene")
        body2 = UsdGeom.Cube.Define(stage2, "/Body")
        UsdPhysics.RigidBodyAPI.Apply(body2.GetPrim())
        UsdPhysics.CollisionAPI.Apply(body2.GetPrim())
        builder = newton.ModelBuilder()
        builder.add_usd(stage2)
        np.testing.assert_allclose(builder.gravity, (0.0, 0.0, -9.81), atol=1.0e-5)

    @requires("pxr.Usd")
    def test_scene_time_steps_per_second_parsing(self):
        """Test that time_steps_per_second is parsed correctly from USD scene."""
        from pxr import Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        scene = UsdPhysics.Scene.Define(stage, "/physicsScene")
        scene_prim = scene.GetPrim()
        scene_prim.ApplyAPI("NewtonSceneAPI")

        body = UsdGeom.Cube.Define(stage, "/Body")
        body_prim = body.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(body_prim)
        UsdPhysics.CollisionAPI.Apply(body_prim)

        builder = newton.ModelBuilder()
        result = builder.add_usd(stage)
        # default physics_dt should be 1/1000 = 0.001
        self.assertAlmostEqual(result["physics_dt"], 0.001, places=6)

        scene_prim.GetAttribute("newton:timeStepsPerSecond").Set(500)
        builder = newton.ModelBuilder()
        result = builder.add_usd(stage)
        # physics_dt should be 1/500 = 0.002
        self.assertAlmostEqual(result["physics_dt"], 0.002, places=6)

        # explicit bad value should be ignored and use the default fallback instead
        scene_prim.GetAttribute("newton:timeStepsPerSecond").Set(0)
        builder = newton.ModelBuilder()
        result = builder.add_usd(stage)
        # physics_dt should be 0.001
        self.assertAlmostEqual(result["physics_dt"], 0.001, places=6)

    @requires("pxr.Usd")
    def test_scene_max_solver_iterations_parsing(self):
        """Test that max_solver_iterations is parsed correctly from USD scene."""
        from pxr import Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        scene = UsdPhysics.Scene.Define(stage, "/physicsScene")
        scene_prim = scene.GetPrim()
        scene_prim.ApplyAPI("NewtonSceneAPI")

        body = UsdGeom.Cube.Define(stage, "/Body")
        body_prim = body.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(body_prim)
        UsdPhysics.CollisionAPI.Apply(body_prim)

        # default max_solver_iterations should be -1
        builder = newton.ModelBuilder()
        result = builder.add_usd(stage)
        self.assertEqual(result["max_solver_iterations"], -1)

        scene_prim.GetAttribute("newton:maxSolverIterations").Set(200)
        builder = newton.ModelBuilder()
        result = builder.add_usd(stage)
        # max_solver_iterations should be 200
        self.assertEqual(result["max_solver_iterations"], 200)

    @requires("pxr.Usd")
    def test_mesh_max_hull_vertices_parsing(self):
        """Test that max_hull_vertices is parsed correctly from mesh collision."""
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        # Create a simple tetrahedron mesh
        vertices = [
            Gf.Vec3f(0, 0, 0),
            Gf.Vec3f(1, 0, 0),
            Gf.Vec3f(0.5, 1, 0),
            Gf.Vec3f(0.5, 0.5, 1),
        ]
        indices = [0, 1, 2, 0, 1, 3, 1, 2, 3, 0, 2, 3]

        mesh = UsdGeom.Mesh.Define(stage, "/Mesh")
        mesh_prim = mesh.GetPrim()
        mesh.CreateFaceVertexCountsAttr().Set([3, 3, 3, 3])
        mesh.CreateFaceVertexIndicesAttr().Set(indices)
        mesh.CreatePointsAttr().Set(vertices)

        UsdPhysics.RigidBodyAPI.Apply(mesh_prim)
        UsdPhysics.CollisionAPI.Apply(mesh_prim)
        mesh_prim.ApplyAPI("NewtonMeshCollisionAPI")

        # Default max_hull_vertices comes from the builder
        builder = newton.ModelBuilder()
        builder.add_usd(stage, mesh_maxhullvert=20)
        self.assertEqual(builder.shape_source[0].maxhullvert, 20)

        # Set max_hull_vertices to 32 on the mesh prim
        mesh_prim.GetAttribute("newton:maxHullVertices").Set(32)
        builder = newton.ModelBuilder()
        builder.add_usd(stage, mesh_maxhullvert=20)
        # the authored value should override the builder value
        self.assertEqual(builder.shape_source[0].maxhullvert, 32)


class TestImportSampleAssetsComposition(unittest.TestCase):
    @requires("pxr.Usd")
    def test_custom_frequency_usd_defaults_when_no_authored_attrs(self):
        """Test that custom frequency counts increment for prims with no authored custom attributes.

        Regression test: when a usd_prim_filter returns True for prims that have no authored custom attributes,
        the frequency count should still increment for each prim, and default values should be applied.
        """
        from pxr import Usd, UsdGeom, UsdPhysics

        # Create a minimal USD stage with physics scene and two custom prims
        # under the imported root, plus a matching sibling outside it.
        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        # Define two Xform prims that will be matched by our custom filter
        # These prims have NO authored custom attributes
        UsdGeom.Xform.Define(stage, "/World/RobotA/CustomItem0")
        UsdGeom.Xform.Define(stage, "/World/RobotA/CustomItem1")
        UsdGeom.Xform.Define(stage, "/World/RobotB/CustomItem0")

        # Define a prim filter that matches these custom items
        def is_custom_item(prim, context):
            return prim.GetName().startswith("CustomItem")

        builder = newton.ModelBuilder()

        # Register custom frequency with the prim filter
        builder.add_custom_frequency(
            newton.ModelBuilder.CustomFrequency(
                name="item",
                namespace="test",
                usd_prim_filter=is_custom_item,
            )
        )

        # Add a custom attribute with a non-zero default value
        default_value = 42.0
        builder.add_custom_attribute(
            newton.ModelBuilder.CustomAttribute(
                name="item_value",
                frequency="test:item",
                dtype=wp.float32,
                default=default_value,
                namespace="test",
            )
        )
        builder.add_custom_attribute(
            newton.ModelBuilder.CustomAttribute(
                name="item_world",
                frequency="test:item",
                dtype=wp.int32,
                default=99,
                namespace="test",
                references="world",
            )
        )

        # Parse one subtree - this should find the 2 prims under RobotA and increment count
        builder.add_usd(stage, root_path="/World/RobotA")

        # Finalize and verify
        model = builder.finalize()

        # Verify the custom frequency count equals the number of prims found
        self.assertEqual(model.get_custom_frequency_count("test:item"), 2)

        # Verify the attribute array has the correct length and default values
        self.assertTrue(hasattr(model, "test"), "Model should have 'test' namespace")
        self.assertTrue(hasattr(model.test, "item_value"), "Model should have 'item_value' attribute")

        item_values = model.test.item_value.numpy()
        self.assertEqual(len(item_values), 2)
        self.assertAlmostEqual(item_values[0], default_value, places=5)
        self.assertAlmostEqual(item_values[1], default_value, places=5)
        np.testing.assert_array_equal(model.test.item_world.numpy(), [-1, -1])

    @requires("pxr.Usd")
    def test_custom_frequency_honors_ignore_paths(self):
        """Test that custom frequency parsing skips prims matching ignore_paths.

        Regression test: every other traversal in parse_usd honors ignore_paths,
        but the custom-frequency traversal visited ignored subtrees and registered
        spurious rows for prims that were excluded from the import.
        """
        from pxr import Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        # Two matching prims in the kept subtree, two more under an ignored subtree.
        UsdGeom.Xform.Define(stage, "/World/RobotA/CustomItem0")
        UsdGeom.Xform.Define(stage, "/World/RobotA/CustomItem1")
        UsdGeom.Xform.Define(stage, "/World/envs/env_0/CustomItem0")
        UsdGeom.Xform.Define(stage, "/World/envs/env_1/CustomItem0")

        def is_custom_item(prim, context):
            return prim.GetName().startswith("CustomItem")

        builder = newton.ModelBuilder()
        builder.add_custom_frequency(
            newton.ModelBuilder.CustomFrequency(
                name="item",
                namespace="test",
                usd_prim_filter=is_custom_item,
            )
        )
        builder.add_custom_attribute(
            newton.ModelBuilder.CustomAttribute(
                name="item_value",
                frequency="test:item",
                dtype=wp.float32,
                default=42.0,
                namespace="test",
            )
        )

        builder.add_usd(stage, ignore_paths=["/World/envs"])

        model = builder.finalize()

        # Only the two prims outside the ignored subtree may contribute rows.
        self.assertEqual(model.get_custom_frequency_count("test:item"), 2)
        self.assertEqual(len(model.test.item_value.numpy()), 2)

    @requires("pxr.Usd")
    def test_custom_frequency_instance_proxy_traversal(self):
        """Test that custom frequency parsing traverses instance proxy prims.

        Regression test: prims under instanceable prims should be visited during
        custom frequency USD parsing via TraverseInstanceProxies predicate.
        """
        from pxr import Sdf, Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        # Create a prototype prim with a child that will be matched by our filter
        _proto_root = UsdGeom.Xform.Define(stage, "/Prototypes/MyProto")
        proto_child = UsdGeom.Xform.Define(stage, "/Prototypes/MyProto/CustomChild")
        proto_child_prim = proto_child.GetPrim()
        # Author a custom attribute on the prototype child
        # The USD attribute name defaults to "newton:<namespace>:<name>" = "newton:test:child_value"
        proto_child_prim.CreateAttribute("newton:test:child_value", Sdf.ValueTypeNames.Float).Set(99.0)

        # Create two instanceable prims that reference the prototype
        for i in range(2):
            instance = UsdGeom.Xform.Define(stage, f"/World/Instance{i}")
            instance_prim = instance.GetPrim()
            instance_prim.GetReferences().AddInternalReference("/Prototypes/MyProto")
            instance_prim.SetInstanceable(True)

        # Define a filter that matches prims named "CustomChild" (excluding the prototype)
        def is_custom_child(prim, context):
            path = prim.GetPath().pathString
            return prim.GetName() == "CustomChild" and not path.startswith("/Prototypes")

        builder = newton.ModelBuilder()

        # Register custom frequency with the prim filter
        builder.add_custom_frequency(
            newton.ModelBuilder.CustomFrequency(
                name="child",
                namespace="test",
                usd_prim_filter=is_custom_child,
            )
        )

        # Add a custom attribute
        builder.add_custom_attribute(
            newton.ModelBuilder.CustomAttribute(
                name="child_value",
                frequency="test:child",
                dtype=wp.float32,
                default=0.0,
                namespace="test",
            )
        )

        # Parse the USD stage - should find CustomChild under each instance proxy
        builder.add_usd(stage)

        # Finalize and verify
        model = builder.finalize()

        # Should have 2 entries (one per instance proxy)
        self.assertEqual(model.get_custom_frequency_count("test:child"), 2)

        child_values = model.test.child_value.numpy()
        self.assertEqual(len(child_values), 2)
        # Both should have the authored value from the prototype
        self.assertAlmostEqual(child_values[0], 99.0, places=5)
        self.assertAlmostEqual(child_values[1], 99.0, places=5)

    @requires("pxr.Usd")
    def test_floating_true_creates_free_joint(self):
        """Test that floating=True creates a free joint for the root body."""
        from pxr import Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        body = UsdGeom.Cube.Define(stage, "/Body")
        body_prim = body.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(body_prim)
        UsdPhysics.CollisionAPI.Apply(body_prim)

        builder = newton.ModelBuilder()
        builder.add_usd(stage, floating=True)
        model = builder.finalize()

        self.assertEqual(model.joint_count, 1)
        self.assertEqual(model.joint_type.numpy()[0], newton.JointType.FREE)
        self.assertEqual(model.articulation_count, 1)
        self.assertEqual(model.joint_articulation.numpy().tolist(), [0])

    @requires("pxr.Usd")
    def test_custom_frequency_wildcard_usd_attribute(self):
        """Test that usd_attribute_name='*' transforms every matching prim."""
        from pxr import Sdf, Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        sensor_positions = [(1.0, 2.0, 3.0), (4.0, 5.0, 6.0), (7.0, 8.0, 9.0)]
        for i, pos in enumerate(sensor_positions):
            xform = UsdGeom.Xform.Define(stage, f"/World/Sensor{i}")
            prim = xform.GetPrim()
            # Store the position as a custom (non-newton) attribute on the prim
            attr = prim.CreateAttribute("sensor:position", Sdf.ValueTypeNames.Float3)
            attr.Set(pos)

        # Filter that matches our sensor prims
        def is_sensor_prim(prim, context):
            return prim.GetName().startswith("Sensor")

        builder = newton.ModelBuilder()

        # Register the custom frequency
        builder.add_custom_frequency(
            newton.ModelBuilder.CustomFrequency(
                name="sensor",
                namespace="test",
                usd_prim_filter=is_sensor_prim,
            )
        )

        # Transformer that reads the prim's "sensor:position" attribute and computes
        # the Euclidean distance from the origin
        def compute_distance_from_origin(value, context):
            prim = context["prim"]
            pos = prim.GetAttribute("sensor:position").Get()
            return wp.float32(float(np.sqrt(pos[0] ** 2 + pos[1] ** 2 + pos[2] ** 2)))

        # Register a wildcard custom attribute: no specific USD attribute name,
        # the transformer is called for every prim matching this frequency
        builder.add_custom_attribute(
            newton.ModelBuilder.CustomAttribute(
                name="distance",
                frequency="test:sensor",
                dtype=wp.float32,
                default=0.0,
                namespace="test",
                usd_attribute_name="*",
                usd_value_transformer=compute_distance_from_origin,
            )
        )

        # Also add a second wildcard attribute that extracts the raw position
        def extract_position(value, context):
            prim = context["prim"]
            pos = prim.GetAttribute("sensor:position").Get()
            return wp.vec3(float(pos[0]), float(pos[1]), float(pos[2]))

        builder.add_custom_attribute(
            newton.ModelBuilder.CustomAttribute(
                name="position",
                frequency="test:sensor",
                dtype=wp.vec3,
                default=wp.vec3(0.0, 0.0, 0.0),
                namespace="test",
                usd_attribute_name="*",
                usd_value_transformer=extract_position,
            )
        )

        # Parse the USD stage
        builder.add_usd(stage)

        # Finalize and verify
        model = builder.finalize()

        # Should have found all 3 sensor prims
        self.assertEqual(model.get_custom_frequency_count("test:sensor"), 3)

        # Verify the distance attribute
        distances = model.test.distance.numpy()
        self.assertEqual(len(distances), 3)
        for i, pos in enumerate(sensor_positions):
            expected = np.sqrt(pos[0] ** 2 + pos[1] ** 2 + pos[2] ** 2)
            self.assertAlmostEqual(float(distances[i]), expected, places=4)

        # Verify the position attribute
        positions = model.test.position.numpy()
        self.assertEqual(len(positions), 3)
        for i, pos in enumerate(sensor_positions):
            assert_np_equal(positions[i], np.array(pos, dtype=np.float32), tol=1e-5)

    def test_custom_frequency_wildcard_without_transformer_raises(self):
        """Test that usd_attribute_name='*' without a usd_value_transformer raises ValueError."""
        builder = newton.ModelBuilder()
        builder.add_custom_frequency(
            newton.ModelBuilder.CustomFrequency(
                name="sensor",
                namespace="test",
            )
        )

        with self.assertRaises(ValueError) as ctx:
            builder.add_custom_attribute(
                newton.ModelBuilder.CustomAttribute(
                    name="bad_attr",
                    frequency="test:sensor",
                    dtype=wp.float32,
                    default=0.0,
                    namespace="test",
                    usd_attribute_name="*",
                    # No usd_value_transformer provided
                )
            )
        self.assertIn("usd_attribute_name='*'", str(ctx.exception))
        self.assertIn("usd_value_transformer", str(ctx.exception))

    @requires("pxr.Usd")
    def test_floating_false_creates_fixed_joint(self):
        """Test that floating=False creates a fixed joint for the root body."""
        from pxr import Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        body = UsdGeom.Cube.Define(stage, "/Body")
        body_prim = body.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(body_prim)
        UsdPhysics.CollisionAPI.Apply(body_prim)

        builder = newton.ModelBuilder()
        builder.add_usd(stage, floating=False)
        model = builder.finalize()

        self.assertEqual(model.joint_count, 1)
        self.assertEqual(model.joint_type.numpy()[0], newton.JointType.FIXED)
        self.assertEqual(model.articulation_count, 1)
        self.assertEqual(model.joint_articulation.numpy().tolist(), [0])

    @requires("pxr.Usd")
    def test_base_joint_dict_creates_d6_joint(self):
        """Test that base_joint dict with linear and angular axes creates a D6 joint."""
        from pxr import Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        body = UsdGeom.Cube.Define(stage, "/Body")
        body_prim = body.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(body_prim)
        UsdPhysics.CollisionAPI.Apply(body_prim)

        builder = newton.ModelBuilder()
        builder.add_usd(
            stage,
            base_joint={
                "joint_type": newton.JointType.D6,
                "linear_axes": [
                    newton.ModelBuilder.JointDofConfig(axis=[1.0, 0.0, 0.0]),
                    newton.ModelBuilder.JointDofConfig(axis=[0.0, 1.0, 0.0]),
                ],
                "angular_axes": [newton.ModelBuilder.JointDofConfig(axis=[0.0, 0.0, 1.0])],
            },
        )
        model = builder.finalize()

        self.assertEqual(model.joint_count, 1)
        self.assertEqual(model.joint_type.numpy()[0], newton.JointType.D6)
        self.assertEqual(model.articulation_count, 1)
        self.assertEqual(model.joint_articulation.numpy().tolist(), [0])

    @requires("pxr.Usd")
    def test_base_joint_dict_creates_custom_joint(self):
        """Test that base_joint dict with JointType.REVOLUTE creates a revolute joint with custom axis."""
        from pxr import Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        body = UsdGeom.Cube.Define(stage, "/Body")
        body_prim = body.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(body_prim)
        UsdPhysics.CollisionAPI.Apply(body_prim)

        builder = newton.ModelBuilder()
        builder.add_usd(
            stage,
            base_joint={
                "joint_type": newton.JointType.REVOLUTE,
                "angular_axes": [newton.ModelBuilder.JointDofConfig(axis=(0, 0, 1))],
            },
        )
        model = builder.finalize()

        self.assertEqual(model.joint_count, 1)
        self.assertEqual(model.joint_type.numpy()[0], newton.JointType.REVOLUTE)
        self.assertEqual(model.articulation_count, 1)
        self.assertEqual(model.joint_articulation.numpy().tolist(), [0])

    @requires("pxr.Usd")
    def test_floating_and_base_joint_mutually_exclusive(self):
        """Test that specifying both floating and base_joint raises an error."""
        from pxr import Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        body = UsdGeom.Cube.Define(stage, "/Body")
        body_prim = body.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(body_prim)
        UsdPhysics.CollisionAPI.Apply(body_prim)

        # Specifying both floating and base_joint should raise an error
        builder = newton.ModelBuilder()
        with self.assertRaises(ValueError) as ctx:
            builder.add_usd(
                stage,
                floating=True,
                base_joint={
                    "joint_type": newton.JointType.D6,
                    "linear_axes": [
                        newton.ModelBuilder.JointDofConfig(axis=[1.0, 0.0, 0.0]),
                        newton.ModelBuilder.JointDofConfig(axis=[0.0, 1.0, 0.0]),
                    ],
                },
            )
        self.assertIn("Cannot specify both", str(ctx.exception))

    @requires("pxr.Usd")
    def test_custom_frequency_usd_entry_expander_multiple_rows(self):
        """Test that usd_entry_expander can emit multiple rows per matched prim."""
        from pxr import Sdf, Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        item_counts = [2, 1]
        for i, count in enumerate(item_counts):
            prim = UsdGeom.Xform.Define(stage, f"/World/Emitter{i}").GetPrim()
            prim.CreateAttribute("test:count", Sdf.ValueTypeNames.Int).Set(count)

        def is_emitter(prim, context):
            return prim.GetPath().pathString.startswith("/World/Emitter")

        def expand_rows(prim, context):
            count = int(prim.GetAttribute("test:count").Get())
            return [{"test:item_value": float(i + 1)} for i in range(count)]

        builder = newton.ModelBuilder()
        builder.add_custom_frequency(
            newton.ModelBuilder.CustomFrequency(
                name="item",
                namespace="test",
                usd_prim_filter=is_emitter,
                usd_entry_expander=expand_rows,
            )
        )
        builder.add_custom_attribute(
            newton.ModelBuilder.CustomAttribute(
                name="item_value",
                frequency="test:item",
                dtype=wp.float32,
                default=0.0,
                namespace="test",
            )
        )

        builder.add_usd(stage)
        model = builder.finalize()

        self.assertEqual(model.get_custom_frequency_count("test:item"), sum(item_counts))
        values = model.test.item_value.numpy()
        self.assertEqual(len(values), 3)
        assert_np_equal(values, np.array([1.0, 2.0, 1.0], dtype=np.float32), tol=1e-6)

    @requires("pxr.Usd")
    def test_base_joint_respects_import_xform(self):
        """Test that base joints with parent == -1 use the import xform."""
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        # Create body at position (1, 0, 0)
        body_xform = UsdGeom.Xform.Define(stage, "/FloatingBody")
        body_xform.AddTranslateOp().Set(Gf.Vec3d(1.0, 0.0, 0.0))
        body_prim = body_xform.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(body_prim)

        # Add collision shape
        cube = UsdGeom.Cube.Define(stage, "/FloatingBody/Collision")
        cube.GetSizeAttr().Set(0.2)
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        UsdPhysics.MassAPI.Apply(cube.GetPrim()).GetMassAttr().Set(1.0)

        # Create import xform: translate + 90° Z rotation
        import_pos = wp.vec3(10.0, 20.0, 30.0)
        import_quat = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), np.pi / 2)  # 90° Z
        import_xform = wp.transform(import_pos, import_quat)

        # Use base_joint to create a D6 joint
        builder = newton.ModelBuilder()
        builder.add_usd(
            stage,
            xform=import_xform,
            base_joint={
                "joint_type": newton.JointType.D6,
                "linear_axes": [
                    newton.ModelBuilder.JointDofConfig(axis=[1.0, 0.0, 0.0]),
                    newton.ModelBuilder.JointDofConfig(axis=[0.0, 1.0, 0.0]),
                    newton.ModelBuilder.JointDofConfig(axis=[0.0, 0.0, 1.0]),
                ],
            },
        )
        model = builder.finalize()

        # Verify body transform after forward kinematics
        state = model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state)

        body_idx = next((i for i, name in enumerate(model.body_label) if "FloatingBody" in name), None)
        self.assertIsNotNone(body_idx, "Expected a body with 'FloatingBody' in its label")
        body_q = state.body_q.numpy()[body_idx]

        # Expected position: import_pos + rotate_90z(body_pos)
        # = (10, 20, 30) + rotate_90z(1, 0, 0) = (10, 20, 30) + (0, 1, 0) = (10, 21, 30)
        np.testing.assert_allclose(
            body_q[:3],
            [10.0, 21.0, 30.0],
            atol=1e-5,
            err_msg="Body position should include import xform",
        )

        # Expected orientation: 90° Z rotation
        # In xyzw format: [0, 0, sin(45°), cos(45°)] = [0, 0, 0.7071, 0.7071]
        expected_quat = np.array([0, 0, 0.7071068, 0.7071068])
        actual_quat = body_q[3:7]
        quat_match = np.allclose(actual_quat, expected_quat, atol=1e-5) or np.allclose(
            actual_quat, -expected_quat, atol=1e-5
        )
        self.assertTrue(quat_match, f"Body orientation should include import xform. Got {actual_quat}")

    @requires("pxr.Usd")
    @_expect_jointless_articulation_warning
    def test_parent_body_attaches_to_existing_body(self):
        """Test that parent_body attaches the USD root to an existing body."""
        from pxr import Usd, UsdGeom, UsdPhysics

        # Create first stage: a simple robot arm
        robot_stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(robot_stage, UsdGeom.Tokens.z)
        UsdPhysics.Scene.Define(robot_stage, "/physicsScene")

        # Create articulation
        articulation = UsdGeom.Xform.Define(robot_stage, "/Articulation")
        UsdPhysics.ArticulationRootAPI.Apply(articulation.GetPrim())

        # Base link (fixed to world)
        base_link = UsdGeom.Cube.Define(robot_stage, "/Articulation/BaseLink")
        base_link.GetSizeAttr().Set(0.2)
        UsdPhysics.RigidBodyAPI.Apply(base_link.GetPrim())
        UsdPhysics.CollisionAPI.Apply(base_link.GetPrim())

        # End effector
        ee_link = UsdGeom.Cube.Define(robot_stage, "/Articulation/EndEffector")
        ee_link.GetSizeAttr().Set(0.1)
        ee_link.AddTranslateOp().Set((1.0, 0.0, 0.0))
        UsdPhysics.RigidBodyAPI.Apply(ee_link.GetPrim())
        UsdPhysics.CollisionAPI.Apply(ee_link.GetPrim())

        # Revolute joint between base and end effector
        joint = UsdPhysics.RevoluteJoint.Define(robot_stage, "/Articulation/ArmJoint")
        joint.CreateBody0Rel().SetTargets(["/Articulation/BaseLink"])
        joint.CreateBody1Rel().SetTargets(["/Articulation/EndEffector"])
        joint.CreateLocalPos0Attr().Set((0.5, 0.0, 0.0))
        joint.CreateLocalPos1Attr().Set((-0.5, 0.0, 0.0))
        joint.CreateAxisAttr().Set("Z")

        # Create second stage: a gripper
        gripper_stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(gripper_stage, UsdGeom.Tokens.z)
        UsdPhysics.Scene.Define(gripper_stage, "/physicsScene")

        gripper_art = UsdGeom.Xform.Define(gripper_stage, "/Gripper")
        UsdPhysics.ArticulationRootAPI.Apply(gripper_art.GetPrim())

        gripper_body = UsdGeom.Cube.Define(gripper_stage, "/Gripper/GripperBase")
        gripper_body.GetSizeAttr().Set(0.05)
        UsdPhysics.RigidBodyAPI.Apply(gripper_body.GetPrim())
        UsdPhysics.CollisionAPI.Apply(gripper_body.GetPrim())

        # First, load the robot
        builder = newton.ModelBuilder()
        usd_result = builder.add_usd(robot_stage, floating=False)

        # Get the end effector body index
        ee_body_idx = usd_result["path_body_map"]["/Articulation/EndEffector"]

        # Remember counts before adding gripper
        robot_body_count = builder.body_count
        robot_joint_count = builder.joint_count

        # Now load the gripper attached to the end effector
        builder.add_usd(gripper_stage, parent_body=ee_body_idx)

        model = builder.finalize()

        # Verify body counts
        self.assertEqual(model.body_count, robot_body_count + 1)  # Robot + gripper

        # Verify the gripper's base joint has the end effector as parent
        gripper_joint_idx = robot_joint_count  # First joint after robot
        self.assertEqual(model.joint_parent.numpy()[gripper_joint_idx], ee_body_idx)

        # Verify all joints belong to the same articulation
        joint_articulations = model.joint_articulation.numpy()
        robot_articulation = joint_articulations[0]
        gripper_articulation = joint_articulations[gripper_joint_idx]
        self.assertEqual(robot_articulation, gripper_articulation)

    @requires("pxr.Usd")
    @_expect_jointless_articulation_warning
    def test_parent_body_with_base_joint_creates_d6(self):
        """Test that parent_body with base_joint creates a D6 joint to parent."""
        from pxr import Usd, UsdGeom, UsdPhysics

        # Create robot stage
        robot_stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(robot_stage, UsdGeom.Tokens.z)
        UsdPhysics.Scene.Define(robot_stage, "/physicsScene")

        robot_art = UsdGeom.Xform.Define(robot_stage, "/Robot")
        UsdPhysics.ArticulationRootAPI.Apply(robot_art.GetPrim())

        robot_body = UsdGeom.Cube.Define(robot_stage, "/Robot/Base")
        robot_body.GetSizeAttr().Set(0.2)
        UsdPhysics.RigidBodyAPI.Apply(robot_body.GetPrim())
        UsdPhysics.CollisionAPI.Apply(robot_body.GetPrim())

        # Create gripper stage
        gripper_stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(gripper_stage, UsdGeom.Tokens.z)
        UsdPhysics.Scene.Define(gripper_stage, "/physicsScene")

        gripper_art = UsdGeom.Xform.Define(gripper_stage, "/Gripper")
        UsdPhysics.ArticulationRootAPI.Apply(gripper_art.GetPrim())

        gripper_body = UsdGeom.Cube.Define(gripper_stage, "/Gripper/GripperBase")
        gripper_body.GetSizeAttr().Set(0.05)
        UsdPhysics.RigidBodyAPI.Apply(gripper_body.GetPrim())
        UsdPhysics.CollisionAPI.Apply(gripper_body.GetPrim())

        builder = newton.ModelBuilder()
        builder.add_usd(robot_stage, floating=False)
        robot_body_idx = 0

        # Attach gripper with a D6 joint (rotation around Z)
        builder.add_usd(
            gripper_stage,
            parent_body=robot_body_idx,
            base_joint={
                "joint_type": newton.JointType.D6,
                "angular_axes": [newton.ModelBuilder.JointDofConfig(axis=[0.0, 0.0, 1.0])],
            },
        )

        model = builder.finalize()

        # The second joint should be a D6 connecting to the robot body
        self.assertEqual(model.joint_count, 2)  # Fixed base + D6
        self.assertEqual(model.joint_type.numpy()[1], newton.JointType.D6)
        self.assertEqual(model.joint_parent.numpy()[1], robot_body_idx)

    @requires("pxr.Usd")
    @_expect_jointless_articulation_warning
    def test_parent_body_creates_joint_to_parent(self):
        """Test that parent_body creates a joint connecting to the parent body."""
        from pxr import Usd, UsdGeom, UsdPhysics

        robot_stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(robot_stage, UsdGeom.Tokens.z)
        UsdPhysics.Scene.Define(robot_stage, "/physicsScene")

        robot_art = UsdGeom.Xform.Define(robot_stage, "/Robot")
        UsdPhysics.ArticulationRootAPI.Apply(robot_art.GetPrim())

        base_body = UsdGeom.Cube.Define(robot_stage, "/Robot/Base")
        base_body.GetSizeAttr().Set(0.2)
        UsdPhysics.RigidBodyAPI.Apply(base_body.GetPrim())
        UsdPhysics.CollisionAPI.Apply(base_body.GetPrim())
        UsdPhysics.MassAPI.Apply(base_body.GetPrim()).GetMassAttr().Set(1.0)

        gripper_stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(gripper_stage, UsdGeom.Tokens.z)
        UsdPhysics.Scene.Define(gripper_stage, "/physicsScene")

        gripper_art = UsdGeom.Xform.Define(gripper_stage, "/Gripper")
        UsdPhysics.ArticulationRootAPI.Apply(gripper_art.GetPrim())

        gripper_body = UsdGeom.Cube.Define(gripper_stage, "/Gripper/GripperBase")
        gripper_body.GetSizeAttr().Set(0.05)
        UsdPhysics.RigidBodyAPI.Apply(gripper_body.GetPrim())
        UsdPhysics.CollisionAPI.Apply(gripper_body.GetPrim())
        UsdPhysics.MassAPI.Apply(gripper_body.GetPrim()).GetMassAttr().Set(0.2)

        builder = newton.ModelBuilder()
        builder.add_usd(robot_stage, floating=False)

        base_body_idx = 0
        initial_joint_count = builder.joint_count

        builder.add_usd(gripper_stage, parent_body=base_body_idx)

        self.assertEqual(builder.joint_count, initial_joint_count + 1)
        self.assertEqual(builder.joint_parent[initial_joint_count], base_body_idx)

        model = builder.finalize()
        joint_articulation = model.joint_articulation.numpy()
        self.assertEqual(joint_articulation[0], joint_articulation[initial_joint_count])

    @requires("pxr.Usd")
    @_expect_jointless_articulation_warning
    def test_floating_true_with_parent_body_raises_error(self):
        """Test that floating=True with parent_body raises an error."""
        from pxr import Usd, UsdGeom, UsdPhysics

        # Create robot stage
        robot_stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(robot_stage, UsdGeom.Tokens.z)
        UsdPhysics.Scene.Define(robot_stage, "/physicsScene")

        robot_art = UsdGeom.Xform.Define(robot_stage, "/Robot")
        UsdPhysics.ArticulationRootAPI.Apply(robot_art.GetPrim())

        base_body = UsdGeom.Cube.Define(robot_stage, "/Robot/Base")
        base_body.GetSizeAttr().Set(0.2)
        UsdPhysics.RigidBodyAPI.Apply(base_body.GetPrim())
        UsdPhysics.CollisionAPI.Apply(base_body.GetPrim())
        UsdPhysics.MassAPI.Apply(base_body.GetPrim()).GetMassAttr().Set(1.0)

        # Create gripper stage
        gripper_stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(gripper_stage, UsdGeom.Tokens.z)
        UsdPhysics.Scene.Define(gripper_stage, "/physicsScene")

        gripper_body = UsdGeom.Cube.Define(gripper_stage, "/GripperBase")
        gripper_body.GetSizeAttr().Set(0.05)
        UsdPhysics.RigidBodyAPI.Apply(gripper_body.GetPrim())
        UsdPhysics.CollisionAPI.Apply(gripper_body.GetPrim())
        UsdPhysics.MassAPI.Apply(gripper_body.GetPrim()).GetMassAttr().Set(0.2)

        builder = newton.ModelBuilder()
        builder.add_usd(robot_stage, floating=False)
        base_body_idx = 0

        # Attempting to use floating=True with parent_body should raise ValueError
        with self.assertRaises(ValueError) as cm:
            builder.add_usd(gripper_stage, parent_body=base_body_idx, floating=True)
        self.assertIn("FREE joint", str(cm.exception))
        self.assertIn("parent_body", str(cm.exception))

    @requires("pxr.Usd")
    @_expect_jointless_articulation_warning
    def test_floating_false_with_parent_body_succeeds(self):
        """Test that floating=False with parent_body is explicitly allowed."""
        from pxr import Usd, UsdGeom, UsdPhysics

        # Create robot stage
        robot_stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(robot_stage, UsdGeom.Tokens.z)
        UsdPhysics.Scene.Define(robot_stage, "/physicsScene")

        robot_art = UsdGeom.Xform.Define(robot_stage, "/Robot")
        UsdPhysics.ArticulationRootAPI.Apply(robot_art.GetPrim())

        base_body = UsdGeom.Cube.Define(robot_stage, "/Robot/Base")
        base_body.GetSizeAttr().Set(0.2)
        UsdPhysics.RigidBodyAPI.Apply(base_body.GetPrim())
        UsdPhysics.CollisionAPI.Apply(base_body.GetPrim())
        UsdPhysics.MassAPI.Apply(base_body.GetPrim()).GetMassAttr().Set(1.0)

        # Create gripper stage
        gripper_stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(gripper_stage, UsdGeom.Tokens.z)
        UsdPhysics.Scene.Define(gripper_stage, "/physicsScene")

        gripper_body = UsdGeom.Cube.Define(gripper_stage, "/GripperBase")
        gripper_body.GetSizeAttr().Set(0.05)
        UsdPhysics.RigidBodyAPI.Apply(gripper_body.GetPrim())
        UsdPhysics.CollisionAPI.Apply(gripper_body.GetPrim())
        UsdPhysics.MassAPI.Apply(gripper_body.GetPrim()).GetMassAttr().Set(0.2)

        builder = newton.ModelBuilder()
        builder.add_usd(robot_stage, floating=False)
        base_body_idx = 0

        # Explicitly using floating=False with parent_body should succeed
        builder.add_usd(gripper_stage, parent_body=base_body_idx, floating=False)
        model = builder.finalize()

        self.assertTrue(any("GripperBase" in key for key in builder.body_label))
        self.assertEqual(model.articulation_count, 1)

    @requires("pxr.Usd")
    @_expect_jointless_articulation_warning
    def test_non_sequential_articulation_attachment(self):
        """Test that attaching to a non-sequential articulation raises an error."""
        from pxr import Usd, UsdGeom, UsdPhysics

        def create_robot_stage():
            stage = Usd.Stage.CreateInMemory()
            UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
            UsdPhysics.Scene.Define(stage, "/physicsScene")
            art = UsdGeom.Xform.Define(stage, "/Robot")
            UsdPhysics.ArticulationRootAPI.Apply(art.GetPrim())
            body = UsdGeom.Cube.Define(stage, "/Robot/Base")
            body.GetSizeAttr().Set(0.2)
            UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
            UsdPhysics.CollisionAPI.Apply(body.GetPrim())
            UsdPhysics.MassAPI.Apply(body.GetPrim()).GetMassAttr().Set(1.0)
            return stage

        builder = newton.ModelBuilder()
        builder.add_usd(create_robot_stage(), floating=False)
        robot1_body_idx = 0

        # Add more robots to make robot1_body_idx not part of the most recent articulation
        builder.add_usd(create_robot_stage(), floating=False)
        builder.add_usd(create_robot_stage(), floating=False)

        # Attempting to attach to a non-sequential articulation should raise ValueError
        gripper_stage = create_robot_stage()
        with self.assertRaises(ValueError) as cm:
            builder.add_usd(gripper_stage, parent_body=robot1_body_idx)
        self.assertIn("most recent", str(cm.exception))

    @requires("pxr.Usd")
    def test_parent_body_not_in_articulation_raises_error(self):
        """Test that attaching to a body not in any articulation raises an error."""
        from pxr import Usd, UsdGeom, UsdPhysics

        builder = newton.ModelBuilder()

        # Create a standalone body (not in any articulation)
        standalone_body = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
        builder.add_shape_sphere(
            body=standalone_body,
            radius=0.1,
        )

        # Create a simple USD stage with a floating body
        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        body = UsdGeom.Cube.Define(stage, "/Robot")
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
        UsdPhysics.CollisionAPI.Apply(body.GetPrim())
        UsdPhysics.MassAPI.Apply(body.GetPrim()).GetMassAttr().Set(1.0)

        # Attempting to attach to standalone body should raise ValueError
        with self.assertRaises(ValueError) as cm:
            builder.add_usd(stage, parent_body=standalone_body, floating=False)

        self.assertIn("not part of any articulation", str(cm.exception))

    @requires("pxr.Usd")
    @_expect_jointless_articulation_warning
    def test_three_level_hierarchical_composition(self):
        """Test attaching multiple levels: arm → gripper → sensor."""
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        def create_simple_articulation(name, num_links):
            """Helper to create a simple chain articulation."""
            stage = Usd.Stage.CreateInMemory()
            UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
            UsdPhysics.Scene.Define(stage, "/physicsScene")

            # Create articulation root
            root = UsdGeom.Xform.Define(stage, f"/{name}")
            UsdPhysics.ArticulationRootAPI.Apply(root.GetPrim())

            # Create chain of bodies
            for i in range(num_links):
                body = UsdGeom.Xform.Define(stage, f"/{name}/Link{i}")
                UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
                UsdPhysics.MassAPI.Apply(body.GetPrim()).GetMassAttr().Set(1.0)

                if i > 0:
                    # Create joint connecting to previous link
                    joint = UsdPhysics.RevoluteJoint.Define(stage, f"/{name}/Joint{i}")
                    joint.CreateBody0Rel().SetTargets([f"/{name}/Link{i - 1}"])
                    joint.CreateBody1Rel().SetTargets([f"/{name}/Link{i}"])
                    joint.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
                    joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
                    joint.CreateLocalRot0Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
                    joint.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
                    joint.CreateAxisAttr().Set("Z")

            return stage

        builder = newton.ModelBuilder()

        # Level 1: Add arm (3 links)
        arm_stage = create_simple_articulation("Arm", 3)
        builder.add_usd(arm_stage, floating=False)
        ee_idx = next((i for i, name in enumerate(builder.body_label) if "Link2" in name), None)
        self.assertIsNotNone(ee_idx, "Expected a body with 'Link2' in its label")

        # Level 2: Attach gripper to end effector (2 links)
        gripper_stage = create_simple_articulation("Gripper", 2)
        builder.add_usd(gripper_stage, parent_body=ee_idx, floating=False)
        finger_idx = next(
            (i for i, name in enumerate(builder.body_label) if "Gripper" in name and "Link1" in name), None
        )
        self.assertIsNotNone(finger_idx, "Expected a Gripper body with 'Link1' in its label")

        # Level 3: Attach sensor to gripper finger (1 link)
        sensor_stage = create_simple_articulation("Sensor", 1)
        builder.add_usd(sensor_stage, parent_body=finger_idx, floating=False)

        model = builder.finalize()

        self.assertEqual(model.articulation_count, 1)
        self.assertEqual(model.joint_count, 6)

    @requires("pxr.Usd")
    def test_xform_relative_to_parent_body(self):
        """Test that xform is interpreted relative to parent_body when attaching."""
        from pxr import Usd, UsdGeom, UsdPhysics

        def create_simple_body_stage(name):
            """Create a stage with a single rigid body."""
            stage = Usd.Stage.CreateInMemory()
            UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
            UsdPhysics.Scene.Define(stage, "/physicsScene")

            body = UsdGeom.Cube.Define(stage, f"/{name}")
            body.CreateSizeAttr().Set(0.1)
            UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
            UsdPhysics.MassAPI.Apply(body.GetPrim()).GetMassAttr().Set(1.0)

            return stage

        builder = newton.ModelBuilder()
        parent_stage = create_simple_body_stage("parent")
        builder.add_usd(parent_stage, xform=wp.transform((0.0, 0.0, 2.0), wp.quat_identity()), floating=False)

        parent_body_idx = builder.body_label.index("/parent")

        child_stage = create_simple_body_stage("child")
        builder.add_usd(
            child_stage, parent_body=parent_body_idx, xform=wp.transform((0.0, 0.0, 0.5), wp.quat_identity())
        )

        child_body_idx = builder.body_label.index("/child")

        model = builder.finalize()
        state = model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state)

        body_q = state.body_q.numpy()
        parent_world_pos = body_q[parent_body_idx, :3]
        child_world_pos = body_q[child_body_idx, :3]

        np.testing.assert_allclose(parent_world_pos, [0.0, 0.0, 2.0], atol=1e-5)
        np.testing.assert_allclose(child_world_pos, parent_world_pos + np.array([0.0, 0.0, 0.5]), atol=1e-5)

    @requires("pxr.Usd")
    def test_many_independent_articulations(self):
        """Test creating many (5) independent articulations and verifying indexing."""
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        def create_robot_stage():
            """Helper to create a simple 2-link robot."""
            stage = Usd.Stage.CreateInMemory()
            UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
            UsdPhysics.Scene.Define(stage, "/physicsScene")

            root = UsdGeom.Xform.Define(stage, "/Robot")
            UsdPhysics.ArticulationRootAPI.Apply(root.GetPrim())

            base = UsdGeom.Xform.Define(stage, "/Robot/Base")
            UsdPhysics.RigidBodyAPI.Apply(base.GetPrim())
            UsdPhysics.MassAPI.Apply(base.GetPrim()).GetMassAttr().Set(1.0)

            link = UsdGeom.Xform.Define(stage, "/Robot/Link")
            UsdPhysics.RigidBodyAPI.Apply(link.GetPrim())
            UsdPhysics.MassAPI.Apply(link.GetPrim()).GetMassAttr().Set(0.5)

            joint = UsdPhysics.RevoluteJoint.Define(stage, "/Robot/Joint")
            joint.CreateBody0Rel().SetTargets(["/Robot/Base"])
            joint.CreateBody1Rel().SetTargets(["/Robot/Link"])
            joint.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
            joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
            joint.CreateLocalRot0Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
            joint.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
            joint.CreateAxisAttr().Set("Z")

            return stage

        builder = newton.ModelBuilder()

        # Add 5 independent robots
        for i in range(5):
            builder.add_usd(
                create_robot_stage(),
                xform=wp.transform(wp.vec3(float(i * 2), 0.0, 0.0), wp.quat_identity()),
                floating=False,
            )

        model = builder.finalize()

        self.assertEqual(model.articulation_count, 5)
        self.assertEqual(model.joint_count, 10)

    @requires("pxr.Usd")
    def test_custom_frequency_usd_filter_and_expander_context_unified(self):
        """Test that usd_prim_filter and usd_entry_expander receive the same context contract."""
        from pxr import Sdf, Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdPhysics.Scene.Define(stage, "/physicsScene")
        prim = UsdGeom.Xform.Define(stage, "/World/Emitter0").GetPrim()
        prim.CreateAttribute("test:count", Sdf.ValueTypeNames.Int).Set(1)

        captured_filter_contexts = []
        captured_expander_contexts = []

        def is_emitter(prim, context):
            if not prim.GetPath().pathString.startswith("/World/Emitter"):
                return False
            captured_filter_contexts.append(context)
            return True

        def expand_rows(prim, context):
            captured_expander_contexts.append(context)
            count = int(prim.GetAttribute("test:count").Get())
            return [{"test:item_value": float(i + 1)} for i in range(count)]

        builder = newton.ModelBuilder()
        builder.add_custom_frequency(
            newton.ModelBuilder.CustomFrequency(
                name="item",
                namespace="test",
                usd_prim_filter=is_emitter,
                usd_entry_expander=expand_rows,
            )
        )
        builder.add_custom_attribute(
            newton.ModelBuilder.CustomAttribute(
                name="item_value",
                frequency="test:item",
                dtype=wp.float32,
                default=0.0,
                namespace="test",
            )
        )

        import_result = builder.add_usd(stage)
        model = builder.finalize()

        self.assertEqual(model.get_custom_frequency_count("test:item"), 1)
        self.assertEqual(len(captured_filter_contexts), 1)
        self.assertEqual(len(captured_expander_contexts), 1)

        filter_ctx = captured_filter_contexts[0]
        expander_ctx = captured_expander_contexts[0]

        self.assertIs(filter_ctx["builder"], builder)
        self.assertIs(expander_ctx["builder"], builder)
        self.assertIs(filter_ctx["result"], import_result)
        self.assertIs(expander_ctx["result"], import_result)
        self.assertEqual(filter_ctx["prim"].GetPath(), prim.GetPath())
        self.assertEqual(expander_ctx["prim"].GetPath(), prim.GetPath())
        self.assertEqual(set(filter_ctx.keys()), {"prim", "builder", "result"})
        self.assertEqual(set(expander_ctx.keys()), {"prim", "builder", "result"})

    @requires("pxr.Usd")
    def test_custom_frequency_usd_ordering_producer_before_consumer(self):
        """Test deterministic custom-frequency ordering for producer/consumer dependencies."""
        from pxr import Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdPhysics.Scene.Define(stage, "/physicsScene")
        UsdGeom.Xform.Define(stage, "/World/Item0")
        UsdGeom.Xform.Define(stage, "/World/Item1")
        UsdGeom.Xform.Define(stage, "/World/Item2")

        def is_item(prim, context):
            return prim.GetPath().pathString.startswith("/World/Item")

        def expand_producer_rows(prim, context):
            return [{"test:producer_value": 1.0}]

        def read_producer_count(_value, context):
            builder = context["builder"]
            producer_attr = builder.custom_attributes["test:producer_value"]
            if not isinstance(producer_attr.values, list):
                return 0
            return int(len(producer_attr.values))

        builder = newton.ModelBuilder()
        builder.add_custom_frequency(
            newton.ModelBuilder.CustomFrequency(
                name="producer",
                namespace="test",
                usd_prim_filter=is_item,
                usd_entry_expander=expand_producer_rows,
            )
        )
        builder.add_custom_frequency(
            newton.ModelBuilder.CustomFrequency(
                name="consumer",
                namespace="test",
                usd_prim_filter=is_item,
            )
        )

        builder.add_custom_attribute(
            newton.ModelBuilder.CustomAttribute(
                name="producer_value",
                frequency="test:producer",
                dtype=wp.float32,
                default=0.0,
                namespace="test",
            )
        )
        builder.add_custom_attribute(
            newton.ModelBuilder.CustomAttribute(
                name="consumer_seen_producer_count",
                frequency="test:consumer",
                dtype=wp.int32,
                default=0,
                namespace="test",
                usd_attribute_name="*",
                usd_value_transformer=read_producer_count,
            )
        )

        builder.add_usd(stage)
        model = builder.finalize()

        self.assertEqual(model.get_custom_frequency_count("test:producer"), 3)
        self.assertEqual(model.get_custom_frequency_count("test:consumer"), 3)
        seen_counts = model.test.consumer_seen_producer_count.numpy()
        assert_np_equal(seen_counts, np.array([1, 2, 3], dtype=np.int32), tol=0)

    @requires("pxr.Usd")
    def test_base_joint_dict_conflicting_keys_fails(self):
        """Test that base_joint dict with conflicting keys raises ValueError."""
        from pxr import Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        body = UsdGeom.Cube.Define(stage, "/Body")
        body_prim = body.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(body_prim)
        UsdPhysics.CollisionAPI.Apply(body_prim)
        UsdPhysics.MassAPI.Apply(body_prim).GetMassAttr().Set(1.0)

        builder = newton.ModelBuilder()

        with self.assertRaises(ValueError) as ctx:
            builder.add_usd(stage, base_joint={"joint_type": newton.JointType.REVOLUTE, "parent": 5})
        self.assertIn("cannot specify", str(ctx.exception))
        self.assertIn("parent", str(ctx.exception))

        with self.assertRaises(ValueError) as ctx:
            builder.add_usd(stage, base_joint={"joint_type": newton.JointType.REVOLUTE, "child": 3})
        self.assertIn("cannot specify", str(ctx.exception))
        self.assertIn("child", str(ctx.exception))

        with self.assertRaises(ValueError) as ctx:
            builder.add_usd(
                stage,
                base_joint={"joint_type": newton.JointType.REVOLUTE, "parent_xform": wp.transform_identity()},
            )
        self.assertIn("cannot specify", str(ctx.exception))
        self.assertIn("parent_xform", str(ctx.exception))

    @requires("pxr.Usd")
    def test_base_joint_valid_dict_variations(self):
        """Test that various valid base_joint dict formats work correctly."""
        from pxr import Usd, UsdGeom, UsdPhysics

        def create_stage():
            stage = Usd.Stage.CreateInMemory()
            UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
            UsdPhysics.Scene.Define(stage, "/physicsScene")
            body = UsdGeom.Cube.Define(stage, "/Body")
            body_prim = body.GetPrim()
            UsdPhysics.RigidBodyAPI.Apply(body_prim)
            UsdPhysics.CollisionAPI.Apply(body_prim)
            UsdPhysics.MassAPI.Apply(body_prim).GetMassAttr().Set(1.0)
            return stage

        # Test linear with 'l' prefix
        builder = newton.ModelBuilder()
        builder.add_usd(
            create_stage(),
            base_joint={
                "joint_type": newton.JointType.D6,
                "linear_axes": [
                    newton.ModelBuilder.JointDofConfig(axis=[1.0, 0.0, 0.0]),
                    newton.ModelBuilder.JointDofConfig(axis=[0.0, 1.0, 0.0]),
                    newton.ModelBuilder.JointDofConfig(axis=[0.0, 0.0, 1.0]),
                ],
            },
        )
        model = builder.finalize()
        self.assertEqual(model.joint_type.numpy()[0], newton.JointType.D6)
        self.assertEqual(model.joint_dof_count, 3)  # 3 linear axes

        # Test positional with 'p' prefix
        builder = newton.ModelBuilder()
        builder.add_usd(
            create_stage(),
            base_joint={
                "joint_type": newton.JointType.D6,
                "linear_axes": [
                    newton.ModelBuilder.JointDofConfig(axis=[1.0, 0.0, 0.0]),
                    newton.ModelBuilder.JointDofConfig(axis=[0.0, 1.0, 0.0]),
                    newton.ModelBuilder.JointDofConfig(axis=[0.0, 0.0, 1.0]),
                ],
            },
        )
        model = builder.finalize()
        self.assertEqual(model.joint_type.numpy()[0], newton.JointType.D6)
        self.assertEqual(model.joint_dof_count, 3)  # 3 positional axes

        # Test angular with 'a' prefix
        builder = newton.ModelBuilder()
        builder.add_usd(
            create_stage(),
            base_joint={
                "joint_type": newton.JointType.D6,
                "angular_axes": [
                    newton.ModelBuilder.JointDofConfig(axis=[1.0, 0.0, 0.0]),
                    newton.ModelBuilder.JointDofConfig(axis=[0.0, 1.0, 0.0]),
                    newton.ModelBuilder.JointDofConfig(axis=[0.0, 0.0, 1.0]),
                ],
            },
        )
        model = builder.finalize()
        self.assertEqual(model.joint_type.numpy()[0], newton.JointType.D6)
        self.assertEqual(model.joint_dof_count, 3)  # 3 angular axes

        # Test rotational with 'r' prefix
        builder = newton.ModelBuilder()
        builder.add_usd(
            create_stage(),
            base_joint={
                "joint_type": newton.JointType.D6,
                "angular_axes": [
                    newton.ModelBuilder.JointDofConfig(axis=[1.0, 0.0, 0.0]),
                    newton.ModelBuilder.JointDofConfig(axis=[0.0, 1.0, 0.0]),
                    newton.ModelBuilder.JointDofConfig(axis=[0.0, 0.0, 1.0]),
                ],
            },
        )
        model = builder.finalize()
        self.assertEqual(model.joint_type.numpy()[0], newton.JointType.D6)
        self.assertEqual(model.joint_dof_count, 3)  # 3 rotational axes

    @requires("pxr.Usd")
    def test_collision_shape_visibility_flags(self):
        """Collider visibility follows USD purpose, with explicit import overrides.

        A collider whose ``purpose`` resolves to ``default`` is viewport geometry and
        carries VISIBLE even when its body also has separate visual shapes; ``guide``
        is how an asset marks geometry as collision-only. ``force_show_colliders`` and
        ``hide_collision_shapes`` remain the explicit overrides either way.
        """
        from pxr import Usd, UsdGeom

        usd_content = """#usda 1.0
(
    upAxis = "Z"
)

def PhysicsScene "physicsScene"
{
}

def Xform "BodyWithVisuals" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI"]
)
{
    double3 xformOp:translate = (0, 0, 1)
    uniform token[] xformOpOrder = ["xformOp:translate"]

    def Cube "CollisionBox" (
        prepend apiSchemas = ["PhysicsCollisionAPI"]
    )
    {
        double size = 1.0
    }

    def Sphere "VisualSphere"
    {
        double radius = 0.3
    }
}

def Xform "BodyWithoutVisuals" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI"]
)
{
    double3 xformOp:translate = (2, 0, 1)
    uniform token[] xformOpOrder = ["xformOp:translate"]

    def Sphere "CollisionSphere" (
        prepend apiSchemas = ["PhysicsCollisionAPI"]
    )
    {
        double radius = 0.5
    }
}
"""
        stage = Usd.Stage.CreateInMemory()
        stage.GetRootLayer().ImportFromString(usd_content)

        # Default: collision shapes on bodies WITH visuals should NOT have VISIBLE
        builder = newton.ModelBuilder()
        result = builder.add_usd(stage)
        path_shape_map = result["path_shape_map"]

        collision_with_visual = path_shape_map["/BodyWithVisuals/CollisionBox"]
        flags_with_visual = builder.shape_flags[collision_with_visual]
        self.assertTrue(flags_with_visual & ShapeFlags.COLLIDE_SHAPES)
        # Drawable per USD: purpose composes to "default" and it is not invisible.
        self.assertTrue(flags_with_visual & ShapeFlags.VISIBLE)

        # Likewise on a body with no separate visual shapes.
        collision_no_visual = path_shape_map["/BodyWithoutVisuals/CollisionSphere"]
        flags_no_visual = builder.shape_flags[collision_no_visual]
        self.assertTrue(flags_no_visual & ShapeFlags.COLLIDE_SHAPES)
        self.assertTrue(flags_no_visual & ShapeFlags.VISIBLE)

        # A guide-purpose collider is not viewport geometry, so it is not drawn.
        UsdGeom.Imageable(stage.GetPrimAtPath("/BodyWithVisuals/CollisionBox")).CreatePurposeAttr(UsdGeom.Tokens.guide)
        guide_builder = newton.ModelBuilder()
        guide_shape = guide_builder.add_usd(stage)["path_shape_map"]["/BodyWithVisuals/CollisionBox"]
        guide_flags = guide_builder.shape_flags[guide_shape]
        self.assertTrue(guide_flags & ShapeFlags.COLLIDE_SHAPES)
        self.assertFalse(guide_flags & ShapeFlags.VISIBLE)
        UsdGeom.Imageable(stage.GetPrimAtPath("/BodyWithVisuals/CollisionBox")).CreatePurposeAttr(
            UsdGeom.Tokens.default_
        )

        # force_show_colliders=True: collision shapes always get VISIBLE
        builder2 = newton.ModelBuilder()
        result2 = builder2.add_usd(stage, force_show_colliders=True)
        path_shape_map2 = result2["path_shape_map"]

        collision_with_visual2 = path_shape_map2["/BodyWithVisuals/CollisionBox"]
        flags_forced = builder2.shape_flags[collision_with_visual2]
        self.assertTrue(flags_forced & ShapeFlags.COLLIDE_SHAPES)
        self.assertTrue(flags_forced & ShapeFlags.VISIBLE)

        # hide_collision_shapes=True keeps colliders hidden by default.
        builder3 = newton.ModelBuilder()
        result3 = builder3.add_usd(stage, hide_collision_shapes=True)
        path_shape_map3 = result3["path_shape_map"]

        flags_hidden_with_visual = builder3.shape_flags[path_shape_map3["/BodyWithVisuals/CollisionBox"]]
        self.assertTrue(flags_hidden_with_visual & ShapeFlags.COLLIDE_SHAPES)
        self.assertFalse(flags_hidden_with_visual & ShapeFlags.VISIBLE)

        # hide_collision_shapes only fires where the body has other visual shapes, so
        # this body -- whose collider is its only geometry -- is not left invisible.
        flags_fallback_no_visual = builder3.shape_flags[path_shape_map3["/BodyWithoutVisuals/CollisionSphere"]]
        self.assertTrue(flags_fallback_no_visual & ShapeFlags.COLLIDE_SHAPES)
        self.assertTrue(flags_fallback_no_visual & ShapeFlags.VISIBLE)

        # load_visual_shapes=False: collision shapes remain visible because no
        # visual geometry is loaded for this import.
        builder4 = newton.ModelBuilder()
        result4 = builder4.add_usd(stage, load_visual_shapes=False)
        path_shape_map4 = result4["path_shape_map"]

        collision_no_load = path_shape_map4["/BodyWithVisuals/CollisionBox"]
        flags_no_load = builder4.shape_flags[collision_no_load]
        self.assertTrue(flags_no_load & ShapeFlags.COLLIDE_SHAPES)
        self.assertTrue(flags_no_load & ShapeFlags.VISIBLE)

    @requires("pxr.Usd")
    def test_shared_collision_visual_geometry_is_visible(self):
        """Keep renderable USD colliders visible when geometry is shared.

        From @eric-heiden's PR #3697. One default-purpose prim serving as both the
        visual and the collider stays visible even though another body authors
        separate visual geometry, while that body's dedicated guide collider does not.
        """
        from pxr import Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()

        shared_body = UsdGeom.Xform.Define(stage, "/World/SharedGeometryBody").GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(shared_body)
        shared_geometry = UsdGeom.Cube.Define(stage, "/World/SharedGeometryBody/SharedGeometry").GetPrim()
        UsdPhysics.CollisionAPI.Apply(shared_geometry)

        separate_body = UsdGeom.Xform.Define(stage, "/World/SeparateGeometryBody").GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(separate_body)
        guide_collider = UsdGeom.Cube.Define(stage, "/World/SeparateGeometryBody/Collider").GetPrim()
        UsdPhysics.CollisionAPI.Apply(guide_collider)
        UsdGeom.Imageable(guide_collider).CreatePurposeAttr().Set(UsdGeom.Tokens.guide)
        UsdGeom.Sphere.Define(stage, "/World/SeparateGeometryBody/Visual")

        builder = newton.ModelBuilder()
        result = builder.add_usd(stage)
        path_shape_map = result["path_shape_map"]

        shared_flags = builder.shape_flags[path_shape_map["/World/SharedGeometryBody/SharedGeometry"]]
        self.assertTrue(shared_flags & ShapeFlags.COLLIDE_SHAPES)
        self.assertTrue(shared_flags & ShapeFlags.VISIBLE)

        guide_flags = builder.shape_flags[path_shape_map["/World/SeparateGeometryBody/Collider"]]
        self.assertTrue(guide_flags & ShapeFlags.COLLIDE_SHAPES)
        self.assertFalse(guide_flags & ShapeFlags.VISIBLE)

        visual_flags = builder.shape_flags[path_shape_map["/World/SeparateGeometryBody/Visual"]]
        self.assertFalse(visual_flags & ShapeFlags.COLLIDE_SHAPES)
        self.assertTrue(visual_flags & ShapeFlags.VISIBLE)

    @requires("pxr.Usd")
    def test_collision_only_asset_keeps_colliders_visible(self):
        """Collision-only USD assets must remain visible by default."""
        from pxr import Usd

        usd_content = """#usda 1.0

def PhysicsScene "physicsScene"
{
}

def Xform "Body" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI"]
)
{
    def Sphere "CollisionSphere" (
        prepend apiSchemas = ["PhysicsCollisionAPI"]
    )
    {
        double radius = 0.5
    }
}
"""
        stage = Usd.Stage.CreateInMemory()
        stage.GetRootLayer().ImportFromString(usd_content)

        builder = newton.ModelBuilder()
        result = builder.add_usd(stage)
        collision_flags = builder.shape_flags[result["path_shape_map"]["/Body/CollisionSphere"]]
        self.assertTrue(collision_flags & ShapeFlags.COLLIDE_SHAPES)
        self.assertTrue(collision_flags & ShapeFlags.VISIBLE)

    @requires("pxr.Usd")
    def test_guide_only_asset_draws_nothing_by_default(self):
        """An asset whose every prim is guide has no render geometry.

        Collision-only imports used to have all their colliders forced visible so the
        viewport would not come up blank, which overrode the one thing such an asset
        states. ``guide`` means the geometry is not viewport geometry; nothing visible
        is the correct depiction, and ``force_show_colliders`` is how it is inspected.
        """
        from pxr import Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdPhysics.Scene.Define(stage, "/physicsScene")
        body = UsdGeom.Xform.Define(stage, "/Body")
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
        collider = UsdGeom.Sphere.Define(stage, "/Body/Collider").GetPrim()
        UsdPhysics.CollisionAPI.Apply(collider)
        UsdGeom.Imageable(collider).CreatePurposeAttr().Set(UsdGeom.Tokens.guide)

        builder = newton.ModelBuilder()
        shape = builder.add_usd(stage)["path_shape_map"]["/Body/Collider"]
        flags = builder.shape_flags[shape]
        self.assertTrue(flags & ShapeFlags.COLLIDE_SHAPES)
        self.assertFalse(flags & ShapeFlags.VISIBLE)

        forced = newton.ModelBuilder()
        forced_shape = forced.add_usd(stage, force_show_colliders=True)["path_shape_map"]["/Body/Collider"]
        self.assertTrue(forced.shape_flags[forced_shape] & ShapeFlags.VISIBLE)

    @requires("pxr.Usd")
    def test_guide_purpose_shapes_not_visible(self):
        """Guide-purpose prims (e.g. collision geometry authored by MuJoCo-USD
        converters) should not be loaded as visible visual shapes."""
        from pxr import Usd

        usd_content = """#usda 1.0
(
    upAxis = "Z"
)

def PhysicsScene "physicsScene"
{
}

def Xform "Body" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI"]
)
{
    double3 xformOp:translate = (0, 0, 1)
    uniform token[] xformOpOrder = ["xformOp:translate"]

    def Sphere "VisualSphere"
    {
        double radius = 0.3
    }

    def Sphere "ProxySphere"
    {
        uniform token purpose = "proxy"
        double radius = 0.3
    }

    def Sphere "RenderSphere"
    {
        uniform token purpose = "render"
        double radius = 0.3
    }

    def Sphere "GuideVisualSphere"
    {
        uniform token purpose = "guide"
        double radius = 0.3
    }

    def Cube "GuideCollisionBox" (
        prepend apiSchemas = ["PhysicsCollisionAPI"]
    )
    {
        uniform token purpose = "guide"
        bool physics:collisionEnabled = false
        double size = 1.0
    }

    def Cube "EnabledGuideCollisionBox" (
        prepend apiSchemas = ["PhysicsCollisionAPI"]
    )
    {
        uniform token purpose = "guide"
        double size = 1.0
    }
}
"""
        stage = Usd.Stage.CreateInMemory()
        stage.GetRootLayer().ImportFromString(usd_content)

        builder = newton.ModelBuilder()
        result = builder.add_usd(stage)
        path_shape_map = result["path_shape_map"]

        # Regular visual shapes stay visible.
        flags_visual = builder.shape_flags[path_shape_map["/Body/VisualSphere"]]
        self.assertTrue(flags_visual & ShapeFlags.VISIBLE)

        # Proxy-purpose prims are the intended preview representation and stay visible.
        flags_proxy = builder.shape_flags[path_shape_map["/Body/ProxySphere"]]
        self.assertTrue(flags_proxy & ShapeFlags.VISIBLE)

        # Render-purpose prims are offline-renderer content: viewports (which Newton's
        # viewer is) draw default + proxy and hide guide + render.
        flags_render = builder.shape_flags[path_shape_map["/Body/RenderSphere"]]
        self.assertFalse(flags_render & ShapeFlags.VISIBLE)

        # The most direct case: a pure visual guide mesh, no collision API involved.
        flags_guide_visual = builder.shape_flags[path_shape_map["/Body/GuideVisualSphere"]]
        self.assertFalse(flags_guide_visual & ShapeFlags.COLLIDE_SHAPES)
        self.assertFalse(flags_guide_visual & ShapeFlags.VISIBLE)

        # A disabled guide-purpose collider is loaded as a visual-only shape but must not be drawn.
        flags_guide = builder.shape_flags[path_shape_map["/Body/GuideCollisionBox"]]
        self.assertFalse(flags_guide & ShapeFlags.COLLIDE_SHAPES)
        self.assertFalse(flags_guide & ShapeFlags.VISIBLE)

        # An enabled guide-purpose collider still collides; its display keeps following
        # the collider policy (hidden here because the body has visual shapes).
        flags_enabled_guide = builder.shape_flags[path_shape_map["/Body/EnabledGuideCollisionBox"]]
        self.assertTrue(flags_enabled_guide & ShapeFlags.COLLIDE_SHAPES)
        self.assertFalse(flags_enabled_guide & ShapeFlags.VISIBLE)

        # force_show_colliders still reveals guide-purpose colliders for debugging. A
        # *disabled* guide collider is no collider at all (it imported as guide visual
        # content), so the collider policy does not apply and it stays hidden — like any
        # USD viewport would hide it; reveal it by changing purpose/visibility on the stage.
        builder2 = newton.ModelBuilder()
        result2 = builder2.add_usd(stage, force_show_colliders=True)
        flags_forced = builder2.shape_flags[result2["path_shape_map"]["/Body/EnabledGuideCollisionBox"]]
        self.assertTrue(flags_forced & ShapeFlags.VISIBLE)
        flags_disabled_forced = builder2.shape_flags[result2["path_shape_map"]["/Body/GuideCollisionBox"]]
        self.assertFalse(flags_disabled_forced & ShapeFlags.VISIBLE)

    @staticmethod
    def _create_stage_with_pbr_collision_mesh(color, roughness, metallic, *, add_visual_sphere=False, opacity=None):
        """Create a stage with a rigid body containing a collision mesh with PBR material."""
        from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        body = UsdGeom.Xform.Define(stage, "/Body")
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())

        if add_visual_sphere:
            visual_sphere = UsdGeom.Sphere.Define(stage, "/Body/VisualSphere")
            visual_sphere.CreateRadiusAttr().Set(0.1)

        collision_mesh = UsdGeom.Mesh.Define(stage, "/Body/CollisionMesh")
        collision_mesh_prim = collision_mesh.GetPrim()
        UsdPhysics.CollisionAPI.Apply(collision_mesh_prim)
        collision_mesh.CreatePointsAttr().Set(
            [
                (-0.5, 0.0, 0.0),
                (0.5, 0.0, 0.0),
                (0.0, 0.5, 0.0),
                (0.0, 0.0, 0.5),
            ]
        )
        collision_mesh.CreateFaceVertexCountsAttr().Set([3, 3, 3, 3])
        collision_mesh.CreateFaceVertexIndicesAttr().Set([0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3])

        material = UsdShade.Material.Define(stage, "/Materials/PBR")
        shader = UsdShade.Shader.Define(stage, "/Materials/PBR/PreviewSurface")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("baseColor", Sdf.ValueTypeNames.Color3f).Set(color)
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
        if opacity is not None:
            shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(opacity)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(collision_mesh_prim).Bind(material)

        return stage

    @requires("pxr.Usd")
    def test_visible_collision_mesh_inherits_visual_material_properties(self):
        """Visible fallback collider meshes should carry resolved visual material data."""
        stage = self._create_stage_with_pbr_collision_mesh(color=(0.2, 0.4, 0.6), roughness=0.35, metallic=0.75)

        builder = newton.ModelBuilder()
        result = builder.add_usd(stage, hide_collision_shapes=True)
        collision_shape = result["path_shape_map"]["/Body/CollisionMesh"]

        flags = builder.shape_flags[collision_shape]
        self.assertTrue(flags & ShapeFlags.COLLIDE_SHAPES)
        self.assertTrue(flags & ShapeFlags.VISIBLE)

        mesh = builder.shape_source[collision_shape]
        self.assertIsNotNone(mesh)
        np.testing.assert_allclose(
            np.array(mesh.color),
            np.array(newton.utils.color_linear_to_srgb((0.2, 0.4, 0.6))),
            atol=1e-6,
            rtol=1e-6,
        )
        self.assertAlmostEqual(mesh.roughness, 0.35, places=6)
        self.assertAlmostEqual(mesh.metallic, 0.75, places=6)

    @requires("pxr.Usd")
    def test_visible_collision_mesh_texture_does_not_change_body_mass(self):
        """Render-only UV loading must not perturb collider mass or inertia."""
        stage = self._create_stage_with_pbr_collision_mesh(color=(0.2, 0.4, 0.6), roughness=0.35, metallic=0.75)

        base_vertices = np.array(
            [
                (-0.5, 0.0, 0.0),
                (0.5, 0.0, 0.0),
                (0.0, 0.5, 0.0),
                (0.0, 0.0, 0.5),
            ],
            dtype=np.float32,
        )
        indices = np.array([0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3], dtype=np.int32)
        physics_mesh = newton.Mesh(base_vertices, indices)
        render_mesh = newton.Mesh(base_vertices * 4.0, indices)
        render_mesh._uvs = np.zeros((render_mesh.vertices.shape[0], 2), dtype=np.float32)
        render_mesh.mass = physics_mesh.mass
        render_mesh.com = physics_mesh.com
        render_mesh.inertia = physics_mesh.inertia
        render_mesh.has_inertia = physics_mesh.has_inertia

        def _mock_get_mesh(_prim, *, load_uvs=False, load_normals=False, load_visual_materials=True):
            del load_normals, load_visual_materials
            return render_mesh if load_uvs else physics_mesh

        with (
            mock.patch(
                "newton._src.utils.import_usd.usd.resolve_material_properties_for_prim",
                return_value={
                    "color": None,
                    "roughness": 0.35,
                    "metallic": 0.75,
                    "texture": "dummy.png",
                },
            ),
            mock.patch(
                "newton._src.utils.import_usd.usd.get_mesh",
                side_effect=_mock_get_mesh,
            ) as get_mesh,
        ):
            builder = newton.ModelBuilder()
            result = builder.add_usd(stage, hide_collision_shapes=True)

        body_idx = result["path_body_map"]["/Body"]
        collision_shape = result["path_shape_map"]["/Body/CollisionMesh"]
        expected_density = builder.default_shape_cfg.density

        self.assertEqual(get_mesh.call_count, 1)
        self.assertAlmostEqual(builder.body_mass[body_idx], physics_mesh.mass * expected_density, places=6)

        mesh = builder.shape_source[collision_shape]
        self.assertIsNotNone(mesh)
        self.assertEqual(mesh.texture, "dummy.png")
        self.assertIsNotNone(mesh.uvs)
        np.testing.assert_allclose(mesh.vertices, render_mesh.vertices, atol=1e-6, rtol=1e-6)
        self.assertAlmostEqual(mesh.mass, physics_mesh.mass, places=6)

    @requires("pxr.Usd")
    def test_hide_collision_shapes_overrides_visual_material(self):
        """hide_collision_shapes=True hides colliders even when they have visual material data."""
        stage = self._create_stage_with_pbr_collision_mesh(
            color=(0.9, 0.1, 0.2), roughness=0.55, metallic=0.25, add_visual_sphere=True
        )

        builder = newton.ModelBuilder()
        result = builder.add_usd(stage, hide_collision_shapes=True)
        path_shape_map = result["path_shape_map"]

        self.assertIn("/Body/VisualSphere", path_shape_map)
        visual_shape = path_shape_map["/Body/VisualSphere"]
        self.assertFalse(builder.shape_flags[visual_shape] & ShapeFlags.COLLIDE_SHAPES)

        collision_shape = path_shape_map["/Body/CollisionMesh"]
        flags = builder.shape_flags[collision_shape]
        self.assertTrue(flags & ShapeFlags.COLLIDE_SHAPES)
        self.assertFalse(flags & ShapeFlags.VISIBLE)

    @requires("pxr.Usd", "scipy")
    def test_hide_collision_shapes_suppresses_approximated_visual_copy(self):
        """Verify hide_collision_shapes=True also suppresses the visual split off by approximation.

        Approximating a viewport-drawn collider preserves its authored topology as a
        separate visual shape. That copy carries VISIBLE without COLLIDE_SHAPES, so the
        viewer's collision toggle cannot reach it. ``hide_collision_shapes`` must
        suppress it too, otherwise the flag silently does nothing for exactly those
        colliders that carry ``physics:approximation``.
        """
        from pxr import UsdPhysics

        stage = self._create_stage_with_pbr_collision_mesh(
            color=(0.9, 0.1, 0.2), roughness=0.55, metallic=0.25, add_visual_sphere=True
        )
        collision_prim = stage.GetPrimAtPath("/Body/CollisionMesh")
        UsdPhysics.MeshCollisionAPI.Apply(collision_prim).GetApproximationAttr().Set("convexHull")

        builder = newton.ModelBuilder()
        result = builder.add_usd(stage, hide_collision_shapes=True)
        path_shape_map = result["path_shape_map"]

        collision_shape = path_shape_map["/Body/CollisionMesh"]
        flags = builder.shape_flags[collision_shape]
        self.assertTrue(flags & ShapeFlags.COLLIDE_SHAPES)
        self.assertFalse(flags & ShapeFlags.VISIBLE)

        # The copy must not be produced at all, not merely produced and hidden: only the
        # visual sphere and the collider itself remain, matching the same asset without
        # ``physics:approximation``.
        self.assertEqual(builder.shape_count, 2)
        drawn = [s for s in range(builder.shape_count) if builder.shape_flags[s] & ShapeFlags.VISIBLE]
        self.assertEqual(drawn, [path_shape_map["/Body/VisualSphere"]])

    @requires("pxr.Usd")
    def test_unmaterialed_visual_shape_uses_neutral_color(self):
        """Verify a visual prim with no bound material gets the neutral default, not the palette.

        ModelBuilder colors an uncolored shape from a per-shape debug palette, which suits
        procedurally built scenes but makes an imported stage render in colors the asset
        never authored. USD renderers draw an unmaterialed prim in UsdPreviewSurface's
        ``diffuseColor`` default instead, so the importer supplies that.
        """
        from pxr import Usd, UsdGeom

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.Xform.Define(stage, "/World")
        UsdGeom.Cube.Define(stage, "/World/Bare")

        builder = newton.ModelBuilder()
        result = builder.add_usd(stage, load_visual_shapes=True)
        shape = result["path_shape_map"]["/World/Bare"]

        self.assertTrue(builder.shape_flags[shape] & ShapeFlags.VISIBLE)
        color = builder.shape_color[shape]
        # 0.18 linear, display-encoded the same way an authored color would be.
        expected = color_linear_to_srgb((0.18, 0.18, 0.18))
        for channel, want in zip(color, expected, strict=True):
            self.assertAlmostEqual(channel, want, places=5)
        # Guard the actual defect: the palette varies with shape index, a neutral does not.
        self.assertAlmostEqual(color[0], color[1], places=6)
        self.assertAlmostEqual(color[1], color[2], places=6)

    @requires("pxr.Usd")
    def test_display_color_used_without_bound_material(self):
        """Verify primvars:displayColor is honored on a prim that binds no material.

        displayColor was only consulted once a material had been resolved but supplied no
        color, so it never reached prims with no material at all -- the case where it is
        the only color the prim carries.
        """
        from pxr import Usd, UsdGeom

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.Xform.Define(stage, "/World")
        cube = UsdGeom.Cube.Define(stage, "/World/Colored")
        cube.GetDisplayColorAttr().Set([(0.463, 0.725, 0.0)])

        builder = newton.ModelBuilder()
        result = builder.add_usd(stage, load_visual_shapes=True)
        color = builder.shape_color[result["path_shape_map"]["/World/Colored"]]

        expected = color_linear_to_srgb((0.463, 0.725, 0.0))
        for channel, want in zip(color, expected, strict=True):
            self.assertAlmostEqual(channel, want, places=5)

    @requires("pxr.Usd")
    def test_display_color_inherited_from_ancestor(self):
        """Verify a constant displayColor authored on an ancestor reaches its descendants.

        Constant primvars inherit down the hierarchy, so authoring one on an Xform is a
        legitimate way to color a whole subtree. ``GetPrimvar`` only inspects the prim
        itself and returns a primvar whose value is None, which reads as "no color".
        """
        from pxr import Sdf, Usd, UsdGeom

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        group = UsdGeom.Xform.Define(stage, "/World")
        primvar = UsdGeom.PrimvarsAPI(group.GetPrim()).CreatePrimvar(
            "displayColor", Sdf.ValueTypeNames.Color3fArray, UsdGeom.Tokens.constant
        )
        primvar.Set([(0.1, 0.2, 0.3)])
        UsdGeom.Cube.Define(stage, "/World/Inheriting")

        builder = newton.ModelBuilder()
        result = builder.add_usd(stage, load_visual_shapes=True)
        color = builder.shape_color[result["path_shape_map"]["/World/Inheriting"]]

        expected = color_linear_to_srgb((0.1, 0.2, 0.3))
        for channel, want in zip(color, expected, strict=True):
            self.assertAlmostEqual(channel, want, places=5)

    @requires("pxr.Usd")
    def test_uniform_indexed_normals_are_expanded(self):
        """Verify indexed uniform normals survive import rather than being dropped.

        A flat-shaded mesh commonly authors one normal per face, indexed so each distinct
        direction is stored once. Only faceVarying was handled, so the raw value count was
        compared against the vertex and corner counts, matched neither, and the normals
        were discarded with a warning.
        """
        from pxr import Sdf, Usd, UsdGeom, Vt

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        mesh = UsdGeom.Mesh.Define(stage, "/Mesh")
        # Two quads meeting at a right angle, so the two face normals differ.
        mesh.CreatePointsAttr().Set([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (1, 0, 1), (0, 1, 1)])
        mesh.CreateFaceVertexCountsAttr().Set([4, 4])
        mesh.CreateFaceVertexIndicesAttr().Set([0, 1, 2, 3, 1, 4, 5, 2])
        normals = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
            "normals", Sdf.ValueTypeNames.Normal3fArray, UsdGeom.Tokens.uniform
        )
        normals.Set(Vt.Vec3fArray([(0, 0, 1), (1, 0, 0)]))
        normals.SetIndices(Vt.IntArray([0, 1]))
        # Authored normals are only loaded for meshes carrying material subsets, so the
        # subsets are what makes this reachable at all.
        for name, face in (("a", 0), ("b", 1)):
            subset = UsdGeom.Subset.Define(stage, f"/Mesh/{name}")
            subset.CreateElementTypeAttr().Set(UsdGeom.Tokens.face)
            subset.CreateIndicesAttr().Set(Vt.IntArray([face]))
            subset.CreateFamilyNameAttr().Set("materialBind")

        builder = newton.ModelBuilder()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = builder.add_usd(stage, load_visual_shapes=True)
        self.assertFalse([w for w in caught if "normals" in str(w.message).lower()])

        directions = set()
        for path, shape in result["path_shape_map"].items():
            if not path.startswith("/Mesh"):
                continue
            source = builder.shape_source[shape]
            self.assertIsNotNone(source.normals, f"{path} lost its normals")
            imported = np.asarray(source.normals)
            self.assertEqual(len(imported), len(source.vertices))
            np.testing.assert_allclose(np.linalg.norm(imported, axis=1), 1.0, atol=1e-6)
            directions.update(tuple(np.round(n, 4)) for n in imported)
        # Both authored directions must survive; dropping the indices would collapse them.
        self.assertIn((0.0, 0.0, 1.0), directions)
        self.assertIn((1.0, 0.0, 0.0), directions)

    @requires("pxr.Usd")
    def test_hide_collision_shapes_fallback_with_material(self):
        """Colliders with material stay visible when the body has no other visual shapes."""
        stage = self._create_stage_with_pbr_collision_mesh(
            color=(0.2, 0.4, 0.6), roughness=0.35, metallic=0.75, add_visual_sphere=False
        )

        builder = newton.ModelBuilder()
        result = builder.add_usd(stage, hide_collision_shapes=True)
        collision_shape = result["path_shape_map"]["/Body/CollisionMesh"]

        flags = builder.shape_flags[collision_shape]
        self.assertTrue(flags & ShapeFlags.COLLIDE_SHAPES)
        self.assertTrue(flags & ShapeFlags.VISIBLE)

    @requires("pxr.Usd")
    def test_guide_purpose_collider_with_material_is_not_visible(self):
        """A guide-purpose collider does not inherit VISIBLE from its render material.

        ``guide`` is the conventional purpose for authored collision geometry. Such a
        collider is not viewport geometry, so binding a render material to it must not
        set VISIBLE: viewers draw on ``(COLLIDE and show_collision) or (VISIBLE and
        show_visual)``, and a VISIBLE collider cannot be hidden by the collision toggle.
        """
        from pxr import UsdGeom

        stage = self._create_stage_with_pbr_collision_mesh(
            color=(0.9, 0.1, 0.2), roughness=0.55, metallic=0.25, add_visual_sphere=True
        )
        UsdGeom.Imageable(stage.GetPrimAtPath("/Body/CollisionMesh")).CreatePurposeAttr(UsdGeom.Tokens.guide)

        builder = newton.ModelBuilder()
        collision_shape = builder.add_usd(stage)["path_shape_map"]["/Body/CollisionMesh"]
        flags = builder.shape_flags[collision_shape]
        self.assertTrue(flags & ShapeFlags.COLLIDE_SHAPES)
        self.assertFalse(flags & ShapeFlags.VISIBLE)

        # force_show_colliders is an explicit display policy and still reveals it.
        forced = newton.ModelBuilder()
        forced_shape = forced.add_usd(stage, force_show_colliders=True)["path_shape_map"]["/Body/CollisionMesh"]
        self.assertTrue(forced.shape_flags[forced_shape] & ShapeFlags.VISIBLE)

    @requires("pxr.Usd", "scipy")
    def test_approximated_viewport_collider_keeps_its_render_mesh(self):
        """Approximating a drawable collider splits it into a collider and a visual.

        ``physics:approximation`` is scoped to collision, so it must not change what is
        drawn. Whether a prim is drawable follows USD purpose and visibility alone: an
        unauthored ``purpose`` composes to ``default`` and is drawable, and no material
        needs to be bound. A prim that is not drawable, or whose collision geometry is
        not approximated, has nothing to preserve and stays a single shape.
        """
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        def build(approximation, purpose=None, visible=True):
            stage = Usd.Stage.CreateInMemory()
            UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
            UsdGeom.SetStageMetersPerUnit(stage, 1.0)
            UsdPhysics.Scene.Define(stage, "/physicsScene")
            body = UsdGeom.Xform.Define(stage, "/Body")
            UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
            box = newton.Mesh.create_box(
                1.0, 1.0, 1.0, duplicate_vertices=False, compute_normals=False, compute_uvs=False, compute_inertia=False
            )
            # Deliberately no material bound: drawability is a purpose/visibility question.
            mesh = UsdGeom.Mesh.Define(stage, "/Body/Mesh")
            mesh.CreatePointsAttr().Set([Gf.Vec3f(*p) for p in box.vertices.tolist()])
            mesh.CreateFaceVertexIndicesAttr().Set(box.indices.tolist())
            mesh.CreateFaceVertexCountsAttr().Set([3] * (len(box.indices) // 3))
            if purpose is not None:
                mesh.CreatePurposeAttr().Set(purpose)
            if not visible:
                mesh.CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
            UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
            if approximation is not None:
                UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).GetApproximationAttr().Set(approximation)
            builder = newton.ModelBuilder()
            builder.add_usd(stage)
            return builder

        # Drawable and approximated: collider carries the hull, visual the authored box.
        # purpose is left unauthored so it composes to "default".
        builder = build(UsdPhysics.Tokens.convexHull)
        self.assertEqual(builder.shape_count, 2)
        collider, visual = 0, 1
        self.assertEqual(builder.shape_type[collider], newton.GeoType.CONVEX_MESH)
        self.assertTrue(builder.shape_flags[collider] & ShapeFlags.COLLIDE_SHAPES)
        self.assertFalse(builder.shape_flags[collider] & ShapeFlags.VISIBLE)
        self.assertEqual(builder.shape_type[visual], newton.GeoType.MESH)
        self.assertTrue(builder.shape_flags[visual] & ShapeFlags.VISIBLE)
        self.assertFalse(builder.shape_flags[visual] & ShapeFlags.COLLIDE_SHAPES)

        # Nothing to preserve: collision geometry is the authored geometry.
        for approximation in (None, UsdPhysics.Tokens.none):
            self.assertEqual(build(approximation).shape_count, 1, f"approximation={approximation}")

        # Not viewport geometry: no render role, so no visual is synthesized.
        self.assertEqual(build(UsdPhysics.Tokens.convexHull, purpose=UsdGeom.Tokens.guide).shape_count, 1)
        self.assertEqual(build(UsdPhysics.Tokens.convexHull, visible=False).shape_count, 1)

    @requires("pxr.Usd")
    def test_invisible_collision_shape_is_hidden(self):
        """Effective USD invisibility clears VISIBLE on colliders while preserving collision."""
        from pxr import Usd

        usd_content = """#usda 1.0

def PhysicsScene "physicsScene"
{
}

def Xform "Body" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI"]
)
{
    double3 xformOp:translate = (0, 0, 1)
    uniform token[] xformOpOrder = ["xformOp:translate"]

    def Cube "CollisionBox" (
        prepend apiSchemas = ["PhysicsCollisionAPI"]
    )
    {
        token visibility = "invisible"
        double size = 1.0
    }
}
"""
        stage = Usd.Stage.CreateInMemory()
        stage.GetRootLayer().ImportFromString(usd_content)

        builder = newton.ModelBuilder()
        result = builder.add_usd(stage)
        collision_shape = result["path_shape_map"]["/Body/CollisionBox"]

        flags = builder.shape_flags[collision_shape]
        self.assertTrue(flags & ShapeFlags.COLLIDE_SHAPES)
        self.assertFalse(flags & ShapeFlags.VISIBLE)

    @requires("pxr.Usd")
    def test_inherited_invisible_body_hides_collider_and_visual(self):
        """Parent invisibility propagates to child colliders and visual-only geometry."""
        from pxr import Usd

        usd_content = """#usda 1.0

def PhysicsScene "physicsScene"
{
}

def Xform "Body" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI"]
)
{
    token visibility = "invisible"
    double3 xformOp:translate = (0, 0, 1)
    uniform token[] xformOpOrder = ["xformOp:translate"]

    def Cube "CollisionBox" (
        prepend apiSchemas = ["PhysicsCollisionAPI"]
    )
    {
        double size = 1.0
    }

    def Sphere "VisualSphere"
    {
        double radius = 0.3
    }
}
"""
        stage = Usd.Stage.CreateInMemory()
        stage.GetRootLayer().ImportFromString(usd_content)

        builder = newton.ModelBuilder()
        result = builder.add_usd(stage)
        path_shape_map = result["path_shape_map"]

        collision_shape = path_shape_map["/Body/CollisionBox"]
        flags = builder.shape_flags[collision_shape]
        self.assertTrue(flags & ShapeFlags.COLLIDE_SHAPES)
        self.assertFalse(flags & ShapeFlags.VISIBLE)
        self.assertIn("/Body/VisualSphere", path_shape_map)
        visual_shape = path_shape_map["/Body/VisualSphere"]
        self.assertFalse(builder.shape_flags[visual_shape] & ShapeFlags.COLLIDE_SHAPES)
        self.assertFalse(builder.shape_flags[visual_shape] & ShapeFlags.VISIBLE)

    @requires("pxr.Usd")
    def test_invisible_visual_sibling_does_not_suppress_collider_visibility(self):
        """An invisible visual shape must not suppress fallback-visible colliders."""
        from pxr import Usd

        usd_content = """#usda 1.0

def PhysicsScene "physicsScene"
{
}

def Xform "Body" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI"]
)
{
    double3 xformOp:translate = (0, 0, 1)
    uniform token[] xformOpOrder = ["xformOp:translate"]

    def Cube "CollisionBox" (
        prepend apiSchemas = ["PhysicsCollisionAPI"]
    )
    {
        double size = 1.0
    }

    def Sphere "InvisibleVisual"
    {
        token visibility = "invisible"
        double radius = 0.3
    }
}
"""
        stage = Usd.Stage.CreateInMemory()
        stage.GetRootLayer().ImportFromString(usd_content)

        builder = newton.ModelBuilder()
        result = builder.add_usd(stage)
        path_shape_map = result["path_shape_map"]

        # The invisible visual should still be imported (as hidden).
        self.assertIn("/Body/InvisibleVisual", path_shape_map)
        vis_shape = path_shape_map["/Body/InvisibleVisual"]
        self.assertFalse(builder.shape_flags[vis_shape] & ShapeFlags.VISIBLE)

        # The collider remains visible because the import has no effectively
        # visible visual shapes.
        collision_shape = path_shape_map["/Body/CollisionBox"]
        flags = builder.shape_flags[collision_shape]
        self.assertTrue(flags & ShapeFlags.COLLIDE_SHAPES)
        self.assertTrue(flags & ShapeFlags.VISIBLE)

    @requires("pxr.Usd")
    def test_visible_collision_mesh_inherits_visual_material_opacity(self):
        """Preserve resolved opacity on visible collider meshes."""
        stage = self._create_stage_with_pbr_collision_mesh(
            color=(0.2, 0.4, 0.6), roughness=0.35, metallic=0.75, opacity=0.42
        )

        builder = newton.ModelBuilder()
        result = builder.add_usd(stage, hide_collision_shapes=True)
        collision_shape = result["path_shape_map"]["/Body/CollisionMesh"]

        mesh = builder.shape_source[collision_shape]
        self.assertIsNotNone(mesh)
        self.assertAlmostEqual(mesh.opacity, 0.42, places=6)
        self.assertAlmostEqual(builder.shape_opacity[collision_shape], 0.42, places=6)

    @requires("pxr.Usd")
    def test_display_opacity_primvar_loads_as_mesh_opacity(self):
        """Load a mesh displayOpacity primvar as opacity."""
        from pxr import Sdf, Usd, UsdGeom

        stage = Usd.Stage.CreateInMemory()
        mesh = UsdGeom.Mesh.Define(stage, "/VisualMesh")
        mesh.CreatePointsAttr().Set(
            [
                (-0.5, 0.0, 0.0),
                (0.5, 0.0, 0.0),
                (0.0, 0.5, 0.0),
                (0.0, 0.0, 0.5),
            ]
        )
        mesh.CreateFaceVertexCountsAttr().Set([3, 3, 3, 3])
        mesh.CreateFaceVertexIndicesAttr().Set([0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3])
        UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
            "displayOpacity", Sdf.ValueTypeNames.FloatArray, UsdGeom.Tokens.constant, 1
        ).Set([0.33])

        loaded_mesh = usd.get_mesh(mesh.GetPrim())

        self.assertAlmostEqual(loaded_mesh.opacity, 0.33, places=6)

    @requires("pxr.Usd")
    def test_display_color_array_does_not_create_opacity(self):
        """Keep RGB displayColor arrays from becoming opacity values."""
        from pxr import Sdf, Usd, UsdGeom

        stage = Usd.Stage.CreateInMemory()
        mesh = UsdGeom.Mesh.Define(stage, "/VisualMesh")
        mesh.CreatePointsAttr().Set([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)])
        mesh.CreateFaceVertexCountsAttr().Set([3])
        mesh.CreateFaceVertexIndicesAttr().Set([0, 1, 2])
        UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
            "displayColor", Sdf.ValueTypeNames.Color3fArray, UsdGeom.Tokens.vertex
        ).Set([(0.1, 0.2, 0.3), (0.4, 0.5, 0.6), (0.7, 0.8, 0.9)])

        loaded_mesh = usd.get_mesh(mesh.GetPrim())

        self.assertIsNone(loaded_mesh.opacity)

    @requires("pxr.Usd")
    def test_display_primvars_only_fill_what_the_material_lacks(self):
        """Read displayColor and displayOpacity only where a bound material leaves color or opacity unset."""
        from pxr import Sdf, Usd, UsdGeom, UsdShade

        def load(material_color, material_opacity, display_color, display_opacity):
            stage = Usd.Stage.CreateInMemory()
            mesh = UsdGeom.Mesh.Define(stage, "/VisualMesh")
            mesh.CreatePointsAttr().Set([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)])
            mesh.CreateFaceVertexCountsAttr().Set([3])
            mesh.CreateFaceVertexIndicesAttr().Set([0, 1, 2])
            primvars = UsdGeom.PrimvarsAPI(mesh)
            primvars.CreatePrimvar("displayColor", Sdf.ValueTypeNames.Color3fArray, UsdGeom.Tokens.constant, 1).Set(
                [display_color]
            )
            primvars.CreatePrimvar("displayOpacity", Sdf.ValueTypeNames.FloatArray, UsdGeom.Tokens.constant, 1).Set(
                [display_opacity]
            )
            material = UsdShade.Material.Define(stage, "/Look")
            shader = UsdShade.Shader.Define(stage, "/Look/PreviewSurface")
            shader.CreateIdAttr("UsdPreviewSurface")
            if material_color is not None:
                shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(material_color)
            if material_opacity is not None:
                shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(material_opacity)
            material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
            # The overridden primvar holds an invalid value, so reading it would log a warning.
            with self.assertNoLogs("newton", level="WARNING"):
                return usd.get_mesh(mesh.GetPrim())

        nan = float("nan")
        with self.subTest(name="material_sets_both"):
            loaded_mesh = load((0.8, 0.2, 0.1), 0.37, (1.5, 0.5, 0.5), nan)
            np.testing.assert_allclose(loaded_mesh.color, color_linear_to_srgb((0.8, 0.2, 0.1)), atol=1e-6, rtol=1e-6)
            self.assertAlmostEqual(loaded_mesh.opacity, 0.37, places=6)
        with self.subTest(name="material_sets_color"):
            loaded_mesh = load((0.8, 0.2, 0.1), None, (1.5, 0.5, 0.5), 0.5)
            np.testing.assert_allclose(loaded_mesh.color, color_linear_to_srgb((0.8, 0.2, 0.1)), atol=1e-6, rtol=1e-6)
            self.assertAlmostEqual(loaded_mesh.opacity, 0.5, places=6)
        with self.subTest(name="material_sets_opacity"):
            loaded_mesh = load(None, 0.37, (0.2, 0.4, 0.6), nan)
            np.testing.assert_allclose(loaded_mesh.color, color_linear_to_srgb((0.2, 0.4, 0.6)), atol=1e-6, rtol=1e-6)
            self.assertAlmostEqual(loaded_mesh.opacity, 0.37, places=6)

    @requires("pxr.Usd")
    def test_varying_display_opacity_uses_first_value_and_warns(self):
        """Log a warning and use the first varying displayOpacity value."""
        from pxr import Sdf, Usd, UsdGeom

        stage = Usd.Stage.CreateInMemory()
        mesh = UsdGeom.Mesh.Define(stage, "/VisualMesh")
        mesh.CreatePointsAttr().Set([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)])
        mesh.CreateFaceVertexCountsAttr().Set([3])
        mesh.CreateFaceVertexIndicesAttr().Set([0, 1, 2])
        UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
            "displayOpacity", Sdf.ValueTypeNames.FloatArray, UsdGeom.Tokens.vertex
        ).Set([0.2, 0.6, 0.8])

        with self.assertLogs("newton", level="WARNING") as caught:
            loaded_mesh = usd.get_mesh(mesh.GetPrim())
        self.assertTrue(any("using the first value" in m for m in caught.output), caught.output)

        self.assertAlmostEqual(loaded_mesh.opacity, 0.2, places=6)

    @requires("pxr.Usd")
    def test_tet_mesh_display_appearance_imports_to_surface_triangles(self):
        """Import TetMesh display color and opacity onto surface triangles, clamping or dropping an invalid color."""
        from pxr import Sdf, Usd, UsdGeom

        cases = (
            ("valid", (0.2, 0.4, 0.6), None, color_linear_to_srgb((0.2, 0.4, 0.6))),
            ("out_of_range", (1.5, -0.25, 0.5), "clamping imported color", color_linear_to_srgb((1.0, 0.0, 0.5))),
            # A dropped color leaves the builder's default triangle color.
            ("non_finite", (float("nan"), 0.5, 0.5), "ignoring non-finite imported color", (0.7, 0.5, 0.3)),
        )
        for name, authored_color, message, expected_color in cases:
            with self.subTest(name=name):
                stage = Usd.Stage.CreateInMemory()
                tet_mesh = UsdGeom.TetMesh.Define(stage, "/SoftTet")
                tet_mesh.CreatePointsAttr().Set(
                    [
                        (0.0, 0.0, 0.0),
                        (1.0, 0.0, 0.0),
                        (0.0, 1.0, 0.0),
                        (0.0, 0.0, 1.0),
                    ]
                )
                tet_mesh.CreateTetVertexIndicesAttr().Set([(0, 1, 2, 3)])
                UsdGeom.PrimvarsAPI(tet_mesh).CreatePrimvar(
                    "displayOpacity", Sdf.ValueTypeNames.FloatArray, UsdGeom.Tokens.constant, 1
                ).Set([0.44])
                UsdGeom.PrimvarsAPI(tet_mesh).CreatePrimvar(
                    "displayColor", Sdf.ValueTypeNames.Color3fArray, UsdGeom.Tokens.constant, 1
                ).Set([authored_color])

                builder = newton.ModelBuilder()
                if message is None:
                    loaded_mesh = usd.get_tetmesh(tet_mesh.GetPrim())
                    with self.assertNoLogs("newton", level="WARNING"):
                        builder.add_usd(stage)
                    self.assertFalse(hasattr(loaded_mesh, "opacity"))
                    self.assertNotIn("displayOpacity", loaded_mesh.custom_attributes)
                    self.assertNotIn("displayColor", loaded_mesh.custom_attributes)
                else:
                    with self.assertLogs("newton", level="WARNING") as caught:
                        builder.add_usd(stage)
                    self.assertIn(f"/SoftTet.primvars:displayColor: {message}", "\n".join(caught.output))

                self.assertEqual(builder.tri_count, 4)
                np.testing.assert_allclose(builder.tri_color, np.tile(expected_color, (4, 1)), atol=1e-6, rtol=1e-6)
                np.testing.assert_allclose(builder.tri_opacity, np.full(4, 0.44), atol=1e-6, rtol=1e-6)

    @requires("pxr.Usd")
    def test_primitive_collider_drawability_follows_purpose_not_material(self):
        """A collider's drawability comes from USD purpose, not from a bound material.

        A primitive collider whose ``purpose`` resolves to ``default`` is viewport
        geometry and is drawn, with or without a material bound. Marking it ``guide``
        is how an asset states the geometry is collision-only.
        """
        from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

        usd_content = """#usda 1.0

def PhysicsScene "physicsScene"
{
}

def Xform "Body" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI"]
)
{
    double3 xformOp:translate = (0, 0, 1)
    uniform token[] xformOpOrder = ["xformOp:translate"]

    def Sphere "VisualSphere"
    {
        double radius = 0.3
    }
}
"""
        stage = Usd.Stage.CreateInMemory()
        stage.GetRootLayer().ImportFromString(usd_content)

        # Add a collision box with a roughness-only PBR material.
        box_prim = UsdGeom.Cube.Define(stage, "/Body/CollisionBox").GetPrim()
        UsdPhysics.CollisionAPI.Apply(box_prim)
        material = UsdShade.Material.Define(stage, "/Materials/RoughnessOnly")
        shader = UsdShade.Shader.Define(stage, "/Materials/RoughnessOnly/PreviewSurface")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.8)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(box_prim).Bind(material)

        builder = newton.ModelBuilder()
        # Default hide_collision_shapes=False so the MeshShape guard
        # is the deciding factor, not the unconditional hide override.
        result = builder.add_usd(stage)
        path_shape_map = result["path_shape_map"]

        collision_shape = path_shape_map["/Body/CollisionBox"]
        flags = builder.shape_flags[collision_shape]
        self.assertTrue(flags & ShapeFlags.COLLIDE_SHAPES)
        # Drawable per USD, so drawn -- the material is beside the point.
        self.assertTrue(flags & ShapeFlags.VISIBLE)

        # Marking it guide is the way to say "collision only".
        UsdGeom.Imageable(box_prim).CreatePurposeAttr(UsdGeom.Tokens.guide)
        guide_builder = newton.ModelBuilder()
        guide_shape = guide_builder.add_usd(stage)["path_shape_map"]["/Body/CollisionBox"]
        guide_flags = guide_builder.shape_flags[guide_shape]
        self.assertTrue(guide_flags & ShapeFlags.COLLIDE_SHAPES)
        self.assertFalse(guide_flags & ShapeFlags.VISIBLE)


class TestImportUsdMimicJoint(unittest.TestCase):
    """Tests for PhysxMimicJointAPI parsing during USD import."""

    @requires("pxr.Usd")
    def test_reciprocal_mimic_schemas_preserve_one_relation(self):
        """Deduplicate equivalent reciprocal declarations and reject conflicting cycles."""
        from pxr import Sdf, Usd, UsdGeom, UsdPhysics

        for schemas in (("Newton", "Physx"), ("Physx", "Newton"), ("Newton", "Newton"), ("Physx", "Physx")):
            for offset, multiplier in ((0.0, 1.0), (0.125, -2.0), (0.15, 0.3), (0.0, 3.0)):
                for conflict in (None, "offset", "multiplier", *(("rounded_multiplier",) if multiplier == 3.0 else ())):
                    with self.subTest(schemas=schemas, offset=offset, multiplier=multiplier, conflict=conflict):
                        stage = Usd.Stage.CreateInMemory()
                        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
                        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
                        UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
                        root = stage.DefinePrim("/Robot", "Xform")
                        stage.SetDefaultPrim(root)
                        UsdPhysics.ArticulationRootAPI.Apply(root)
                        for name in ("base", "left", "right"):
                            body = stage.DefinePrim(f"/Robot/{name}", "Cube")
                            UsdPhysics.RigidBodyAPI.Apply(body)
                            mass = UsdPhysics.MassAPI.Apply(body)
                            mass.CreateMassAttr(1.0)
                            mass.CreateDiagonalInertiaAttr((0.1, 0.1, 0.1))
                        fixed = UsdPhysics.FixedJoint.Define(stage, "/Robot/fixed")
                        fixed.CreateBody1Rel().SetTargets(["/Robot/base"])
                        joints = []
                        for name in ("left", "right"):
                            joint = UsdPhysics.PrismaticJoint.Define(stage, f"/Robot/{name}_joint")
                            joint.CreateAxisAttr("X")
                            joint.CreateBody0Rel().SetTargets(["/Robot/base"])
                            joint.CreateBody1Rel().SetTargets([f"/Robot/{name}"])
                            joints.append(joint.GetPrim())
                        reverse_offset = -offset / multiplier + (0.01 if conflict == "offset" else 0.0)
                        reverse_multiplier = 1.0 / multiplier + (0.01 if conflict == "multiplier" else 0.0)
                        if conflict == "rounded_multiplier":
                            reverse_multiplier = 0.3333
                        for i, (schema, coefficients) in enumerate(
                            zip(schemas, ((reverse_offset, reverse_multiplier), (offset, multiplier)), strict=True)
                        ):
                            follower, leader = joints[i], joints[1 - i]
                            coef0, coef1 = coefficients
                            if schema == "Newton":
                                follower.ApplyAPI("NewtonMimicAPI")
                                follower.GetRelationship("newton:mimicJoint").SetTargets([leader.GetPath()])
                                follower.GetAttribute("newton:mimicCoef0").Set(coef0)
                                follower.GetAttribute("newton:mimicCoef1").Set(coef1)
                            else:
                                follower.SetMetadata(
                                    "apiSchemas", Sdf.TokenListOp.Create(prependedItems=["PhysxMimicJointAPI:transX"])
                                )
                                follower.CreateRelationship("physxMimicJoint:transX:referenceJoint").SetTargets(
                                    [leader.GetPath()]
                                )
                                follower.CreateAttribute("physxMimicJoint:transX:offset", Sdf.ValueTypeNames.Float).Set(
                                    -coef0
                                )
                                follower.CreateAttribute(
                                    "physxMimicJoint:transX:gearing", Sdf.ValueTypeNames.Float
                                ).Set(-coef1)
                        builder = newton.ModelBuilder()
                        if conflict is not None:
                            with self.assertRaisesRegex(
                                ValueError, "Conflicting reciprocal USD mimic declarations.*left_joint.*right_joint"
                            ):
                                builder.add_usd(stage)
                            continue
                        result = builder.add_usd(stage)
                        left, right = (result["path_joint_map"][str(joint.GetPath())] for joint in joints)
                        followers = [i for i, reference in enumerate(builder.joint_mimic_joint) if reference >= 0]
                        self.assertEqual(len(followers), 1)
                        follower = followers[0]
                        self.assertEqual(follower, right if schemas == ("Physx", "Newton") else left)
                        leader = builder.joint_mimic_joint[follower]
                        self.assertEqual({follower, leader}, {left, right})
                        self.assertEqual(builder.joint_mimic_joint[leader], -1)
                        expected = (
                            (offset, multiplier) if follower == right else (-offset / multiplier, 1.0 / multiplier)
                        )
                        np.testing.assert_allclose(
                            builder.joint_mimic_coeffs[follower], expected, rtol=0.0, atol=1.0e-7
                        )
                        for device in devices:
                            with self.subTest(device=device):
                                model = builder.finalize(device=device)
                                self.assertEqual(model.joint_mimic_joint.numpy()[follower], leader)
                                state = model.state()
                                positions = np.linspace(0.2, 1.1, model.joint_coord_count, dtype=np.float32)
                                velocities = np.linspace(-0.7, 0.8, model.joint_dof_count, dtype=np.float32)
                                state.joint_q.assign(positions)
                                state.joint_qd.assign(velocities)
                                newton.eval_mimic(model, state)
                                result_q, result_qd = state.joint_q.numpy(), state.joint_qd.numpy()
                                follower_q, leader_q = builder.joint_q_start[follower], builder.joint_q_start[leader]
                                follower_qd, leader_qd = (
                                    builder.joint_qd_start[follower],
                                    builder.joint_qd_start[leader],
                                )
                                self.assertAlmostEqual(
                                    result_q[follower_q], expected[0] + expected[1] * positions[leader_q], places=6
                                )
                                self.assertAlmostEqual(
                                    result_qd[follower_qd], expected[1] * velocities[leader_qd], places=6
                                )
                                self.assertEqual(result_q[leader_q], positions[leader_q])
                                self.assertEqual(result_qd[leader_qd], velocities[leader_qd])

    @requires("pxr.Usd")
    def test_physx_mimic_joint_basic(self):
        """Verify PhysxMimicJointAPI creates joint-owned mimic metadata."""
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)

        root = stage.DefinePrim("/Root", "Xform")
        stage.SetDefaultPrim(root)

        art = stage.DefinePrim("/Root/Robot", "Xform")
        UsdPhysics.ArticulationRootAPI.Apply(art)

        # base body
        base = stage.DefinePrim("/Root/Robot/base", "Cube")
        UsdPhysics.RigidBodyAPI.Apply(base)
        UsdPhysics.MassAPI.Apply(base).CreateMassAttr(1.0)

        # link1
        link1 = stage.DefinePrim("/Root/Robot/link1", "Cube")
        UsdPhysics.RigidBodyAPI.Apply(link1)
        UsdPhysics.MassAPI.Apply(link1).CreateMassAttr(1.0)

        # link2
        link2 = stage.DefinePrim("/Root/Robot/link2", "Cube")
        UsdPhysics.RigidBodyAPI.Apply(link2)
        UsdPhysics.MassAPI.Apply(link2).CreateMassAttr(1.0)

        # leader joint: base -> link1
        leader = UsdPhysics.RevoluteJoint.Define(stage, "/Root/Robot/Joints/leader")
        leader.CreateAxisAttr("Z")
        leader.CreateBody0Rel().SetTargets(["/Root/Robot/base"])
        leader.CreateBody1Rel().SetTargets(["/Root/Robot/link1"])
        leader.CreateLocalPos0Attr().Set(Gf.Vec3f(0, 0, 0.5))
        leader.CreateLocalPos1Attr().Set(Gf.Vec3f(0, 0, -0.5))
        leader.CreateLocalRot0Attr().Set(Gf.Quatf(1, 0, 0, 0))
        leader.CreateLocalRot1Attr().Set(Gf.Quatf(1, 0, 0, 0))

        # follower joint: base -> link2
        follower = UsdPhysics.RevoluteJoint.Define(stage, "/Root/Robot/Joints/follower")
        follower.CreateAxisAttr("Z")
        follower.CreateBody0Rel().SetTargets(["/Root/Robot/base"])
        follower.CreateBody1Rel().SetTargets(["/Root/Robot/link2"])
        follower.CreateLocalPos0Attr().Set(Gf.Vec3f(0.5, 0, 0.5))
        follower.CreateLocalPos1Attr().Set(Gf.Vec3f(0, 0, -0.5))
        follower.CreateLocalRot0Attr().Set(Gf.Quatf(1, 0, 0, 0))
        follower.CreateLocalRot1Attr().Set(Gf.Quatf(1, 0, 0, 0))

        # Apply PhysxMimicJointAPI:rotZ to follower via metadata
        # (PhysxMimicJointAPI is not in usd-core, so use raw metadata)
        follower_prim = follower.GetPrim()
        from pxr import Sdf

        follower_prim.SetMetadata("apiSchemas", Sdf.TokenListOp.Create(prependedItems=["PhysxMimicJointAPI:rotZ"]))
        follower_prim.CreateRelationship("physxMimicJoint:rotZ:referenceJoint").SetTargets(
            ["/Root/Robot/Joints/leader"]
        )
        follower_prim.CreateAttribute("physxMimicJoint:rotZ:gearing", Sdf.ValueTypeNames.Float).Set(-2.0)

        # Reuse the stage to cover default values and each combination of coordinate units.
        for follower_type, leader_type, offset, expected_offset, expected_gearing in (
            ("PhysicsRevoluteJoint", "PhysicsRevoluteJoint", None, 0.0, 2.0),
            ("PhysicsRevoluteJoint", "PhysicsRevoluteJoint", 10.0, -math.radians(10.0), 2.0),
            ("PhysicsPrismaticJoint", "PhysicsPrismaticJoint", 10.0, -10.0, 2.0),
            ("PhysicsRevoluteJoint", "PhysicsPrismaticJoint", 10.0, -math.radians(10.0), math.radians(2.0)),
            ("PhysicsPrismaticJoint", "PhysicsRevoluteJoint", 10.0, -10.0, math.degrees(2.0)),
        ):
            with self.subTest(follower=follower_type, leader=leader_type, offset=offset):
                follower_prim.SetTypeName(follower_type)
                leader.GetPrim().SetTypeName(leader_type)
                if offset is not None:
                    follower_prim.CreateAttribute("physxMimicJoint:rotZ:offset", Sdf.ValueTypeNames.Float).Set(offset)

                builder = newton.ModelBuilder()
                builder.add_usd(stage)
                model = builder.finalize()

                follower_idx = model.joint_label.index("/Root/Robot/Joints/follower")
                leader_idx = model.joint_label.index("/Root/Robot/Joints/leader")

                self.assertEqual(model.joint_mimic_joint.numpy()[follower_idx], leader_idx)
                # PhysX: follower + gearing * reference + offset = 0.
                # Newton coefficients negate both terms and use radians for angles.
                self.assertAlmostEqual(model.joint_mimic_coeffs.numpy()[follower_idx, 0], expected_offset, places=5)
                self.assertAlmostEqual(model.joint_mimic_coeffs.numpy()[follower_idx, 1], expected_gearing, places=5)

    @requires("pxr.Usd")
    def test_physx_mimic_joint_no_api_no_constraint(self):
        """Joints without PhysxMimicJointAPI produce no mimic constraints."""
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)

        root = stage.DefinePrim("/Root", "Xform")
        stage.SetDefaultPrim(root)

        art = stage.DefinePrim("/Root/Robot", "Xform")
        UsdPhysics.ArticulationRootAPI.Apply(art)

        base = stage.DefinePrim("/Root/Robot/base", "Cube")
        UsdPhysics.RigidBodyAPI.Apply(base)
        UsdPhysics.MassAPI.Apply(base).CreateMassAttr(1.0)

        link1 = stage.DefinePrim("/Root/Robot/link1", "Cube")
        UsdPhysics.RigidBodyAPI.Apply(link1)
        UsdPhysics.MassAPI.Apply(link1).CreateMassAttr(1.0)

        joint = UsdPhysics.RevoluteJoint.Define(stage, "/Root/Robot/Joints/joint1")
        joint.CreateAxisAttr("Z")
        joint.CreateBody0Rel().SetTargets(["/Root/Robot/base"])
        joint.CreateBody1Rel().SetTargets(["/Root/Robot/link1"])
        joint.CreateLocalPos0Attr().Set(Gf.Vec3f(0, 0, 0.5))
        joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0, 0, -0.5))
        joint.CreateLocalRot0Attr().Set(Gf.Quatf(1, 0, 0, 0))
        joint.CreateLocalRot1Attr().Set(Gf.Quatf(1, 0, 0, 0))

        builder = newton.ModelBuilder()
        builder.add_usd(stage)

        self.assertTrue(all(reference == -1 for reference in builder.joint_mimic_joint))


class TestHasAppliedApiSchema(unittest.TestCase):
    """Test the has_applied_api_schema helper in newton.usd.utils."""

    @requires("pxr.Usd")
    def test_unregistered_schema_via_metadata(self):
        from pxr import Usd

        stage = Usd.Stage.CreateInMemory()
        stage.GetRootLayer().ImportFromString(
            """#usda 1.0
def Sphere "WithSiteAPI" (
    prepend apiSchemas = ["MjcSiteAPI"]
)
{
    double radius = 0.1
}

def Sphere "WithoutSiteAPI"
{
    double radius = 0.1
}
"""
        )

        prim_with = stage.GetPrimAtPath("/WithSiteAPI")
        prim_without = stage.GetPrimAtPath("/WithoutSiteAPI")

        self.assertTrue(usd.has_applied_api_schema(prim_with, "MjcSiteAPI"))
        self.assertFalse(usd.has_applied_api_schema(prim_without, "MjcSiteAPI"))
        self.assertFalse(usd.has_applied_api_schema(prim_with, "NonExistentAPI"))

    @requires("pxr.Usd")
    def test_registered_schema_via_has_api(self):
        from pxr import Usd, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        prim = stage.DefinePrim("/Body", "Xform")
        UsdPhysics.RigidBodyAPI.Apply(prim)

        self.assertTrue(usd.has_applied_api_schema(prim, "PhysicsRigidBodyAPI"))
        self.assertFalse(usd.has_applied_api_schema(prim, "PhysicsMassAPI"))

    @requires("pxr.Usd")
    def test_appended_and_explicit_items(self):
        from pxr import Usd

        stage = Usd.Stage.CreateInMemory()
        stage.GetRootLayer().ImportFromString(
            """#usda 1.0
def Sphere "AppendedSchema" (
    append apiSchemas = ["MjcSiteAPI"]
)
{
    double radius = 0.1
}
"""
        )

        prim = stage.GetPrimAtPath("/AppendedSchema")
        self.assertTrue(usd.has_applied_api_schema(prim, "MjcSiteAPI"))


class TestPhysicsSceneAccessor(unittest.TestCase):
    @requires("pxr.Usd")
    def test_scenes(self):
        """Return all physics scenes in parser order."""
        from pxr import Usd, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        first = UsdPhysics.Scene.Define(stage, "/World/FirstScene")
        first.CreateGravityMagnitudeAttr(2.0)
        second = UsdPhysics.Scene.Define(stage, "/World/SecondScene")

        load_physics = usd_utils.load_physics_from_range
        with mock.patch.object(usd_utils, "load_physics_from_range", wraps=load_physics) as load_physics_mock:
            scenes = usd.get_physics_scenes(stage)

        load_physics_mock.assert_called_once()
        self.assertEqual([scene.GetPrim() for scene in scenes], [first.GetPrim(), second.GetPrim()])
        self.assertEqual(scenes[0].GetGravityMagnitudeAttr().Get(), 2.0)

    @requires("pxr.Usd")
    def test_no_scene(self):
        """Return an empty list when no physics scenes exist."""
        from pxr import Usd

        stage = Usd.Stage.CreateInMemory()
        stage.DefinePrim("/World", "Xform")

        self.assertEqual(usd.get_physics_scenes(stage), [])

    @requires("pxr.Usd")
    def test_range(self):
        """Restrict physics scene discovery to requested ranges."""
        from pxr import Usd, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdPhysics.Scene.Define(stage, "/Excluded/Scene")
        included = UsdPhysics.Scene.Define(stage, "/Included/Scene")

        scenes = usd.get_physics_scenes(stage, root_path="/Included")
        self.assertEqual([scene.GetPrim() for scene in scenes], [included.GetPrim()])

        scenes = usd.get_physics_scenes(stage, exclude_paths=["/Excluded"])
        self.assertEqual([scene.GetPrim() for scene in scenes], [included.GetPrim()])

    @requires("pxr.Usd")
    def test_instance_proxy(self):
        """Find physics scenes beneath instanceable prims."""
        from pxr import Usd, UsdPhysics

        asset = Usd.Stage.CreateInMemory()
        asset_root = asset.DefinePrim("/Asset", "Xform")
        asset.SetDefaultPrim(asset_root)
        UsdPhysics.Scene.Define(asset, "/Asset/Scene")

        stage = Usd.Stage.CreateInMemory()
        instance = stage.DefinePrim("/Instance", "Xform")
        instance.GetReferences().AddReference(asset.GetRootLayer().identifier, "/Asset")
        instance.SetInstanceable(True)

        scenes = usd.get_physics_scenes(stage)

        self.assertEqual(len(scenes), 1)
        scene_prim = scenes[0].GetPrim()
        self.assertEqual(str(scene_prim.GetPath()), "/Instance/Scene")
        self.assertTrue(scene_prim.IsInstanceProxy())


class TestOverrideRootXform(unittest.TestCase):
    """Tests for override_root_xform parameter in the USD importer."""

    @staticmethod
    def _make_stage_with_root_offset():
        """Create a USD stage with an articulation under a translated ancestor."""
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        env = UsdGeom.Xform.Define(stage, "/World/env")
        env.AddTranslateOp().Set(Gf.Vec3d(100.0, 200.0, 0.0))

        root = UsdGeom.Xform.Define(stage, "/World/env/Robot")
        UsdPhysics.ArticulationRootAPI.Apply(root.GetPrim())

        base = UsdGeom.Xform.Define(stage, "/World/env/Robot/Base")
        UsdPhysics.RigidBodyAPI.Apply(base.GetPrim())
        UsdPhysics.MassAPI.Apply(base.GetPrim()).GetMassAttr().Set(1.0)

        link = UsdGeom.Xform.Define(stage, "/World/env/Robot/Link")
        link.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 1.0))
        UsdPhysics.RigidBodyAPI.Apply(link.GetPrim())
        UsdPhysics.MassAPI.Apply(link.GetPrim()).GetMassAttr().Set(0.5)

        joint = UsdPhysics.RevoluteJoint.Define(stage, "/World/env/Robot/Joint")
        joint.CreateBody0Rel().SetTargets(["/World/env/Robot/Base"])
        joint.CreateBody1Rel().SetTargets(["/World/env/Robot/Link"])
        joint.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0, 0.0, 1.0))
        joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        joint.CreateLocalRot0Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        joint.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        joint.CreateAxisAttr().Set("Z")

        return stage

    @requires("pxr.Usd")
    def test_default_xform_is_relative(self):
        """With override_root_xform=False (default), xform composes with ancestor transforms."""
        stage = self._make_stage_with_root_offset()

        builder = newton.ModelBuilder()
        builder.add_usd(stage, xform=wp.transform((5.0, 0.0, 0.0), wp.quat_identity()), floating=False)

        model = builder.finalize()
        state = model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state)

        body_q = state.body_q.numpy()
        base_idx = builder.body_label.index("/World/env/Robot/Base")
        # xform (5,0,0) composed with ancestor (100,200,0) => (105, 200, 0)
        np.testing.assert_allclose(body_q[base_idx, :3], [105.0, 200.0, 0.0], atol=1e-4)

    @requires("pxr.Usd")
    def test_override_places_at_xform(self):
        """With override_root_xform=True, root body is placed at exactly xform."""
        stage = self._make_stage_with_root_offset()

        builder = newton.ModelBuilder()
        builder.add_usd(
            stage,
            xform=wp.transform((5.0, 0.0, 0.0), wp.quat_identity()),
            floating=False,
            override_root_xform=True,
        )

        model = builder.finalize()
        state = model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state)

        body_q = state.body_q.numpy()
        base_idx = builder.body_label.index("/World/env/Robot/Base")
        np.testing.assert_allclose(body_q[base_idx, :3], [5.0, 0.0, 0.0], atol=1e-4)

    @requires("pxr.Usd")
    def test_override_preserves_child_offset(self):
        """With override_root_xform=True, child body keeps its relative offset from root."""
        stage = self._make_stage_with_root_offset()

        builder = newton.ModelBuilder()
        builder.add_usd(
            stage,
            xform=wp.transform((5.0, 0.0, 0.0), wp.quat_identity()),
            floating=False,
            override_root_xform=True,
        )

        model = builder.finalize()
        state = model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state)

        body_q = state.body_q.numpy()
        link_idx = builder.body_label.index("/World/env/Robot/Link")
        np.testing.assert_allclose(body_q[link_idx, :3], [5.0, 0.0, 1.0], atol=1e-4)

    @requires("pxr.Usd")
    def test_override_with_rotation(self):
        """override_root_xform=True with a non-identity rotation correctly rotates the articulation."""
        stage = self._make_stage_with_root_offset()
        angle = np.pi / 2
        quat = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), angle)

        builder = newton.ModelBuilder()
        builder.add_usd(
            stage,
            xform=wp.transform((5.0, 0.0, 0.0), quat),
            floating=False,
            override_root_xform=True,
        )

        model = builder.finalize()
        state = model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state)

        body_q = state.body_q.numpy()
        base_idx = builder.body_label.index("/World/env/Robot/Base")
        link_idx = builder.body_label.index("/World/env/Robot/Link")

        np.testing.assert_allclose(body_q[base_idx, :3], [5.0, 0.0, 0.0], atol=1e-4)
        np.testing.assert_allclose(body_q[base_idx, 3:], [*quat], atol=1e-4)
        # Link is at (0,0,1) relative to root; Z-rotation doesn't affect Z offset
        np.testing.assert_allclose(body_q[link_idx, :3], [5.0, 0.0, 1.0], atol=1e-4)

    @requires("pxr.Usd", *MUJOCO_MODULES)
    def test_override_static_connect_coincident_anchors(self):
        """Preserve coincident CONNECT anchors through an articulation root override in either endpoint order."""
        import mujoco
        from pxr import Gf, Sdf, UsdGeom, UsdPhysics

        for override in (False, True):
            for target in ("body", "descendant"):
                for static_first in (False, True):
                    for native_only in (False, True):
                        with self.subTest(
                            override=override, target=target, static_first=static_first, native_only=native_only
                        ):
                            stage = self._make_stage_with_root_offset()
                            env = UsdGeom.Xformable(stage.GetPrimAtPath("/World/env"))
                            env.ClearXformOpOrder()
                            env.AddRotateZOp().Set(90.0)
                            body_path = "/World/env/Robot/Base"
                            body = UsdGeom.Xformable(stage.GetPrimAtPath(body_path))
                            body.AddTranslateOp().Set(Gf.Vec3d(1.0, 0.0, 0.0))
                            for name in ("Base", "Link"):
                                mass = UsdPhysics.MassAPI(stage.GetPrimAtPath(f"/World/env/Robot/{name}"))
                                mass.CreateDiagonalInertiaAttr(Gf.Vec3f(0.1))
                            revolute = UsdPhysics.Joint(stage.GetPrimAtPath("/World/env/Robot/Joint"))
                            revolute.CreateLocalPos0Attr().Set(Gf.Vec3f(-1.0, 0.0, 1.0))

                            body_target = body_path
                            body_pos = (-1.0, 0.0, 1.0)
                            if target == "descendant":
                                frame = UsdGeom.Xform.Define(stage, f"{body_path}/Frame")
                                frame.AddTranslateOp().Set(Gf.Vec3d(-0.8, -0.3, 0.9))
                                frame.AddRotateZOp().Set(90.0)
                                frame.AddScaleOp().Set(Gf.Vec3f(2.0, 1.0, 0.5))
                                body_target = str(frame.GetPath())
                                body_pos = (0.15, 0.2, 0.2)
                            support = UsdGeom.Xform.Define(stage, "/World/Support")
                            support.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 1.0))
                            connect = UsdPhysics.SphericalJoint.Define(stage, "/World/Connect")
                            targets = (
                                ("/World/Support", body_target) if static_first else (body_target, "/World/Support")
                            )
                            positions = ((0.0, 0.0, 0.0), body_pos) if static_first else (body_pos, (0.0, 0.0, 0.0))
                            connect.CreateBody0Rel().SetTargets([targets[0]])
                            connect.CreateBody1Rel().SetTargets([targets[1]])
                            connect.CreateLocalPos0Attr().Set(Gf.Vec3f(*positions[0]))
                            connect.CreateLocalPos1Attr().Set(Gf.Vec3f(*positions[1]))
                            connect.CreateExcludeFromArticulationAttr(True)
                            connect.GetPrim().SetMetadata(
                                "apiSchemas", Sdf.TokenListOp.Create(prependedItems=["MjcEqualityConnectAPI"])
                            )
                            builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
                            SolverMuJoCo.register_custom_attributes(builder)
                            expected_warning = (
                                nullcontext()
                                if native_only
                                else self.assertWarnsRegex(newton.NewtonWarning, "A FREE joint parallel")
                            )
                            with expected_warning:
                                result = builder.add_usd(
                                    stage,
                                    xform=wp.transform((5.0, 0.0, 0.0), wp.quat_identity()),
                                    override_root_xform=override,
                                    convert_mjc_equality_constraints=not native_only,
                                    load_visual_shapes=False,
                                    load_sites=False,
                                )
                            model = builder.finalize(device="cpu")
                            body_id = result["path_body_map"][body_path]
                            expected_body = (6.0, 0.0, 0.0) if override else (5.0, 1.0, 0.0)
                            np.testing.assert_allclose(builder.body_q[body_id].p, expected_body, atol=1e-6)
                            self.assertEqual(model.mujoco.equality_constraint_count, 1)
                            eq = model.mujoco.equality_constraint_label.index("/World/Connect")
                            expected_world = np.array([5.0, 0.0, 1.0])
                            expected_anchor = expected_world if static_first else [-1.0, 0.0, 1.0]
                            np.testing.assert_allclose(
                                model.mujoco.equality_constraint_anchor.numpy()[eq], expected_anchor, atol=1e-6
                            )
                            if native_only:
                                self.assertNotIn("/World/Connect", result["path_joint_map"])
                            else:
                                joint = result["path_joint_map"]["/World/Connect"]
                                parent_anchor = model.joint_X_p.numpy()[joint, :3]
                                child_anchor = model.joint_X_c.numpy()[joint, :3]
                                np.testing.assert_allclose(parent_anchor, expected_world, atol=1e-6)
                                np.testing.assert_allclose(
                                    wp.transform_point(builder.body_q[body_id], wp.vec3(*child_anchor)),
                                    expected_world,
                                    atol=1e-6,
                                )
                            solver = SolverMuJoCo(model, use_mujoco_cpu=True, disable_contacts=True)
                            native = solver.mj_model
                            native_eq = int(np.flatnonzero(solver.mjc_eq_to_newton_eq.numpy()[0] == eq)[0])
                            data = mujoco.MjData(native)
                            mujoco.mj_forward(native, data)
                            for obj, local in (
                                (native.eq_obj1id[native_eq], native.eq_data[native_eq, :3]),
                                (native.eq_obj2id[native_eq], native.eq_data[native_eq, 3:6]),
                            ):
                                world_point = data.xpos[obj] + data.xmat[obj].reshape(3, 3) @ local
                                np.testing.assert_allclose(world_point, expected_world, atol=1e-5)

    @requires("pxr.Usd")
    def test_override_cloning(self):
        """Cloning the same articulation at multiple positions with override_root_xform=True."""
        stage = self._make_stage_with_root_offset()

        builder = newton.ModelBuilder()
        clone_positions = [(0.0, 0.0, 0.0), (2.0, 0.0, 0.0), (4.0, 0.0, 0.0)]
        for pos in clone_positions:
            builder.add_usd(
                stage, xform=wp.transform(pos, wp.quat_identity()), floating=False, override_root_xform=True
            )

        model = builder.finalize()
        state = model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state)

        body_q = state.body_q.numpy()
        base_indices = [j for j, lbl in enumerate(builder.body_label) if lbl.endswith("/Robot/Base")]
        for i, expected_pos in enumerate(clone_positions):
            np.testing.assert_allclose(
                body_q[base_indices[i], :3],
                list(expected_pos),
                atol=1e-4,
                err_msg=f"Clone {i} not at expected position",
            )

    @staticmethod
    def _make_two_articulation_stage():
        """Create a USD stage with two articulations at different positions."""
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        for name, offset in [("RobotA", (10.0, 0.0, 0.0)), ("RobotB", (0.0, 20.0, 0.0))]:
            root_path = f"/World/{name}"
            root = UsdGeom.Xform.Define(stage, root_path)
            root.AddTranslateOp().Set(Gf.Vec3d(*offset))
            UsdPhysics.ArticulationRootAPI.Apply(root.GetPrim())

            base = UsdGeom.Xform.Define(stage, f"{root_path}/Base")
            UsdPhysics.RigidBodyAPI.Apply(base.GetPrim())
            UsdPhysics.MassAPI.Apply(base.GetPrim()).GetMassAttr().Set(1.0)

            link = UsdGeom.Xform.Define(stage, f"{root_path}/Link")
            link.AddTranslateOp().Set(Gf.Vec3d(offset[0], offset[1], offset[2] + 1.0))
            UsdPhysics.RigidBodyAPI.Apply(link.GetPrim())
            UsdPhysics.MassAPI.Apply(link.GetPrim()).GetMassAttr().Set(0.5)

            joint = UsdPhysics.RevoluteJoint.Define(stage, f"{root_path}/Joint")
            joint.CreateBody0Rel().SetTargets([f"{root_path}/Base"])
            joint.CreateBody1Rel().SetTargets([f"{root_path}/Link"])
            joint.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0, 0.0, 1.0))
            joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
            joint.CreateLocalRot0Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
            joint.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
            joint.CreateAxisAttr().Set("Z")

        return stage

    @requires("pxr.Usd")
    def test_multiple_articulations_default_keeps_relative(self):
        """Without override, multiple articulations keep their relative positions shifted by xform."""
        stage = self._make_two_articulation_stage()

        shift = (1.0, 2.0, 3.0)
        builder = newton.ModelBuilder()
        builder.add_usd(stage, xform=wp.transform(shift, wp.quat_identity()), floating=False)

        model = builder.finalize()
        state = model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state)

        body_q = state.body_q.numpy()
        offsets = {"RobotA": (10.0, 0.0, 0.0), "RobotB": (0.0, 20.0, 0.0)}
        for name, offset in offsets.items():
            idx = next(j for j, lbl in enumerate(builder.body_label) if f"{name}/Base" in lbl)
            expected = [shift[k] + offset[k] for k in range(3)]
            np.testing.assert_allclose(
                body_q[idx, :3],
                expected,
                atol=1e-4,
                err_msg=f"{name} should be at xform + original offset",
            )

    @requires("pxr.Usd")
    def test_override_without_xform_raises(self):
        """override_root_xform=True without providing xform should raise a ValueError."""
        stage = self._make_stage_with_root_offset()
        builder = newton.ModelBuilder()
        with self.assertRaises(ValueError):
            builder.add_usd(stage, floating=False, override_root_xform=True)

    @staticmethod
    def _make_stage_with_visual():
        """Create a USD stage with a visual-only cube under a rigid body beneath a translated ancestor."""
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        env = UsdGeom.Xform.Define(stage, "/World/env")
        env.AddTranslateOp().Set(Gf.Vec3d(100.0, 200.0, 0.0))

        root = UsdGeom.Xform.Define(stage, "/World/env/Robot")
        UsdPhysics.ArticulationRootAPI.Apply(root.GetPrim())

        base = UsdGeom.Xform.Define(stage, "/World/env/Robot/Base")
        UsdPhysics.RigidBodyAPI.Apply(base.GetPrim())
        UsdPhysics.MassAPI.Apply(base.GetPrim()).GetMassAttr().Set(1.0)

        UsdGeom.Cube.Define(stage, "/World/env/Robot/Base/Visual").GetSizeAttr().Set(0.1)

        link = UsdGeom.Xform.Define(stage, "/World/env/Robot/Link")
        link.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 1.0))
        UsdPhysics.RigidBodyAPI.Apply(link.GetPrim())
        UsdPhysics.MassAPI.Apply(link.GetPrim()).GetMassAttr().Set(0.5)

        joint = UsdPhysics.RevoluteJoint.Define(stage, "/World/env/Robot/Joint")
        joint.CreateBody0Rel().SetTargets(["/World/env/Robot/Base"])
        joint.CreateBody1Rel().SetTargets(["/World/env/Robot/Link"])
        joint.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0, 0.0, 1.0))
        joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        joint.CreateLocalRot0Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        joint.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        joint.CreateAxisAttr().Set("Z")

        return stage

    @requires("pxr.Usd")
    def test_visual_shape_aligned_with_body(self):
        """Visual shapes stay aligned with their rigid body with default override_root_xform=False."""
        stage = self._make_stage_with_visual()

        builder = newton.ModelBuilder()
        builder.add_usd(
            stage,
            xform=wp.transform((5.0, 0.0, 0.0), wp.quat_identity()),
            floating=False,
        )

        base_idx = builder.body_label.index("/World/env/Robot/Base")
        visual_shapes = [i for i, b in enumerate(builder.shape_body) if b == base_idx]
        self.assertGreater(len(visual_shapes), 0, "Expected at least one visual shape on Base")

        for sid in visual_shapes:
            shape_tf = builder.shape_transform[sid]
            np.testing.assert_allclose(
                shape_tf.p, [0.0, 0.0, 0.0], atol=1e-4, err_msg="Visual shape position should be at body origin"
            )
            np.testing.assert_allclose(
                shape_tf.q, [0.0, 0.0, 0.0, 1.0], atol=1e-4, err_msg="Visual shape rotation should be identity"
            )

    @requires("pxr.Usd")
    def test_override_visual_shape_aligned_with_body(self):
        """Visual shapes stay aligned with their rigid body when override_root_xform=True
        strips a non-identity ancestor transform."""
        stage = self._make_stage_with_visual()

        builder = newton.ModelBuilder()
        builder.add_usd(
            stage,
            xform=wp.transform((5.0, 0.0, 0.0), wp.quat_identity()),
            floating=False,
            override_root_xform=True,
        )

        base_idx = builder.body_label.index("/World/env/Robot/Base")
        visual_shapes = [i for i, b in enumerate(builder.shape_body) if b == base_idx]
        self.assertGreater(len(visual_shapes), 0, "Expected at least one visual shape on Base")

        for sid in visual_shapes:
            shape_tf = builder.shape_transform[sid]
            np.testing.assert_allclose(
                shape_tf.p, [0.0, 0.0, 0.0], atol=1e-4, err_msg="Visual shape position should be at body origin"
            )
            np.testing.assert_allclose(
                shape_tf.q, [0.0, 0.0, 0.0, 1.0], atol=1e-4, err_msg="Visual shape rotation should be identity"
            )

    @staticmethod
    def _make_stage_with_loop_joint():
        """Create a USD stage with a 3-body chain and an excludeFromArticulation loop joint."""
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        env = UsdGeom.Xform.Define(stage, "/World/env")
        env.AddTranslateOp().Set(Gf.Vec3d(100.0, 200.0, 0.0))

        root = UsdGeom.Xform.Define(stage, "/World/env/Robot")
        UsdPhysics.ArticulationRootAPI.Apply(root.GetPrim())

        for name, pos in [("Base", (0, 0, 0)), ("Mid", (0, 0, 1)), ("Tip", (0, 0, 2))]:
            body = UsdGeom.Xform.Define(stage, f"/World/env/Robot/{name}")
            body.AddTranslateOp().Set(Gf.Vec3d(*pos))
            UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
            UsdPhysics.MassAPI.Apply(body.GetPrim()).GetMassAttr().Set(1.0)

        for jname, b0, b1 in [("J1", "Base", "Mid"), ("J2", "Mid", "Tip")]:
            j = UsdPhysics.RevoluteJoint.Define(stage, f"/World/env/Robot/{jname}")
            j.CreateBody0Rel().SetTargets([f"/World/env/Robot/{b0}"])
            j.CreateBody1Rel().SetTargets([f"/World/env/Robot/{b1}"])
            j.CreateLocalPos0Attr().Set(Gf.Vec3f(0, 0, 1))
            j.CreateLocalPos1Attr().Set(Gf.Vec3f(0, 0, 0))
            j.CreateLocalRot0Attr().Set(Gf.Quatf(1, 0, 0, 0))
            j.CreateLocalRot1Attr().Set(Gf.Quatf(1, 0, 0, 0))
            j.CreateAxisAttr().Set("Z")

        loop = UsdPhysics.FixedJoint.Define(stage, "/World/env/Robot/LoopJoint")
        loop.CreateBody0Rel().SetTargets(["/World/env/Robot/Base"])
        loop.CreateBody1Rel().SetTargets(["/World/env/Robot/Tip"])
        loop.CreateLocalPos0Attr().Set(Gf.Vec3f(0, 0, 2))
        loop.CreateLocalPos1Attr().Set(Gf.Vec3f(0, 0, 0))
        loop.CreateLocalRot0Attr().Set(Gf.Quatf(1, 0, 0, 0))
        loop.CreateLocalRot1Attr().Set(Gf.Quatf(1, 0, 0, 0))
        from pxr import Sdf

        loop.GetPrim().CreateAttribute("physics:excludeFromArticulation", Sdf.ValueTypeNames.Bool).Set(True)

        return stage

    @requires("pxr.Usd")
    def test_loop_joint_default(self):
        """Loop joint body positions are correct with default xform (relative)."""
        stage = self._make_stage_with_loop_joint()
        shift = (5.0, 0.0, 0.0)

        builder = newton.ModelBuilder()
        builder.add_usd(stage, xform=wp.transform(shift, wp.quat_identity()), floating=False)

        model = builder.finalize()
        state = model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state)

        body_q = state.body_q.numpy()
        # Default: xform composes with ancestor (100,200,0)
        base_idx = builder.body_label.index("/World/env/Robot/Base")
        tip_idx = builder.body_label.index("/World/env/Robot/Tip")
        np.testing.assert_allclose(body_q[base_idx, :3], [105.0, 200.0, 0.0], atol=1e-4)
        np.testing.assert_allclose(body_q[tip_idx, :3], [105.0, 200.0, 2.0], atol=1e-4)

        # Loop joint should exist and not be part of the articulation
        loop_idx = builder.joint_label.index("/World/env/Robot/LoopJoint")
        self.assertEqual(builder.joint_articulation[loop_idx], -1)

    @requires("pxr.Usd")
    def test_loop_joint_override(self):
        """Loop joint body positions are correct with override_root_xform=True."""
        stage = self._make_stage_with_loop_joint()
        shift = (5.0, 0.0, 0.0)

        builder = newton.ModelBuilder()
        builder.add_usd(stage, xform=wp.transform(shift, wp.quat_identity()), floating=False, override_root_xform=True)

        model = builder.finalize()
        state = model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state)

        body_q = state.body_q.numpy()
        # Override: ancestor stripped, bodies at xform + internal offsets
        base_idx = builder.body_label.index("/World/env/Robot/Base")
        tip_idx = builder.body_label.index("/World/env/Robot/Tip")
        np.testing.assert_allclose(body_q[base_idx, :3], [5.0, 0.0, 0.0], atol=1e-4)
        np.testing.assert_allclose(body_q[tip_idx, :3], [5.0, 0.0, 2.0], atol=1e-4)

        loop_idx = builder.joint_label.index("/World/env/Robot/LoopJoint")
        self.assertEqual(builder.joint_articulation[loop_idx], -1)

    @staticmethod
    def _make_stage_with_world_joint():
        """Create a USD stage where a fixed joint connects a non-body prim to the root body.

        This exercises the root-joint code path (first_joint_parent == -1) where
        ``world_body_xform`` is derived from the non-body side of the joint.
        """
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        env = UsdGeom.Xform.Define(stage, "/World/env")
        env.AddTranslateOp().Set(Gf.Vec3d(100.0, 200.0, 0.0))

        root = UsdGeom.Xform.Define(stage, "/World/env/Robot")
        UsdPhysics.ArticulationRootAPI.Apply(root.GetPrim())

        ground = UsdGeom.Xform.Define(stage, "/World/env/Ground")
        ground.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.5))

        base = UsdGeom.Xform.Define(stage, "/World/env/Robot/Base")
        UsdPhysics.RigidBodyAPI.Apply(base.GetPrim())
        UsdPhysics.MassAPI.Apply(base.GetPrim()).GetMassAttr().Set(1.0)

        fixed = UsdPhysics.FixedJoint.Define(stage, "/World/env/Robot/WorldJoint")
        fixed.CreateBody0Rel().SetTargets(["/World/env/Ground"])
        fixed.CreateBody1Rel().SetTargets(["/World/env/Robot/Base"])
        fixed.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        fixed.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        fixed.CreateLocalRot0Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        fixed.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))

        link = UsdGeom.Xform.Define(stage, "/World/env/Robot/Link")
        link.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 1.0))
        UsdPhysics.RigidBodyAPI.Apply(link.GetPrim())
        UsdPhysics.MassAPI.Apply(link.GetPrim()).GetMassAttr().Set(0.5)

        rev = UsdPhysics.RevoluteJoint.Define(stage, "/World/env/Robot/RevJoint")
        rev.CreateBody0Rel().SetTargets(["/World/env/Robot/Base"])
        rev.CreateBody1Rel().SetTargets(["/World/env/Robot/Link"])
        rev.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0, 0.0, 1.0))
        rev.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        rev.CreateLocalRot0Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        rev.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        rev.CreateAxisAttr().Set("Z")

        return stage

    @staticmethod
    def _make_stage_with_empty_world_body0_joint():
        """Create a USD stage where a root fixed joint leaves physics:body0 empty."""
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        env = UsdGeom.Xform.Define(stage, "/World/env")
        env.AddTranslateOp().Set(Gf.Vec3d(100.0, 200.0, 0.0))

        root = UsdGeom.Xform.Define(stage, "/World/env/Robot")
        UsdPhysics.ArticulationRootAPI.Apply(root.GetPrim())

        base = UsdGeom.Xform.Define(stage, "/World/env/Robot/Base")
        base.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.5))
        base.AddOrientOp().Set(
            Gf.Quatf(0.70710677, 0.18898223, 0.37796447, 0.5669467)
        )  # 90-deg rotation around normalized axis (1,2,3)
        UsdPhysics.RigidBodyAPI.Apply(base.GetPrim())
        UsdPhysics.MassAPI.Apply(base.GetPrim()).GetMassAttr().Set(1.0)

        fixed = UsdPhysics.FixedJoint.Define(stage, "/World/env/Robot/WorldJointEmpty")
        fixed.CreateBody1Rel().SetTargets(["/World/env/Robot/Base"])
        fixed.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        fixed.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        fixed.CreateLocalRot0Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        fixed.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))

        link = UsdGeom.Xform.Define(stage, "/World/env/Robot/Link")
        link.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 1.0))
        UsdPhysics.RigidBodyAPI.Apply(link.GetPrim())
        UsdPhysics.MassAPI.Apply(link.GetPrim()).GetMassAttr().Set(0.5)

        rev = UsdPhysics.RevoluteJoint.Define(stage, "/World/env/Robot/RevJoint")
        rev.CreateBody0Rel().SetTargets(["/World/env/Robot/Base"])
        rev.CreateBody1Rel().SetTargets(["/World/env/Robot/Link"])
        rev.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0, 0.0, 1.0))
        rev.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        rev.CreateLocalRot0Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        rev.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        rev.CreateAxisAttr().Set("Z")

        return stage

    @requires("pxr.Usd")
    def test_world_joint_default_xform(self):
        """Root joint from non-body prim: default xform composes with ancestor transforms."""
        stage = self._make_stage_with_world_joint()

        builder = newton.ModelBuilder()
        builder.add_usd(stage, xform=wp.transform((5.0, 0.0, 0.0), wp.quat_identity()))

        self.assertIn("/World/env/Robot/WorldJoint", builder.joint_label)

        model = builder.finalize()
        state = model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state)

        body_q = state.body_q.numpy()
        base_idx = builder.body_label.index("/World/env/Robot/Base")
        # xform (5,0,0) composed with Ground world xform (100,200,0.5) => (105, 200, 0.5)
        np.testing.assert_allclose(body_q[base_idx, :3], [105.0, 200.0, 0.5], atol=1e-4)

    @requires("pxr.Usd")
    def test_world_joint_empty_body0_uses_child_pose(self):
        """Root fixed joint with empty body0 keeps joint_X_p aligned with imported root pose."""
        stage = self._make_stage_with_empty_world_body0_joint()

        builder = newton.ModelBuilder()
        builder.add_usd(stage, xform=wp.transform((5.0, 0.0, 0.0), wp.quat_identity()))

        self.assertIn("/World/env/Robot/WorldJointEmpty", builder.joint_label)
        root_joint_idx = builder.joint_label.index("/World/env/Robot/WorldJointEmpty")
        base_idx = builder.body_label.index("/World/env/Robot/Base")
        assert_np_equal(
            np.array(builder.joint_X_p[root_joint_idx].p),
            np.array(builder.body_q[base_idx].p),
            tol=1e-4,
        )

        model = builder.finalize()
        state = model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state)
        body_q = state.body_q.numpy()
        np.testing.assert_allclose(body_q[base_idx, :3], [105.0, 200.0, 0.5], atol=1e-4)
        # Verify rotation is preserved (sign-invariant: q and -q are equivalent)
        # Gf.Quatf stores (w, x, y, z); body_q uses xyzw.
        expected_quat = np.array([0.18898223, 0.37796447, 0.5669467, 0.70710677])
        actual_quat = body_q[base_idx, 3:]
        if np.dot(actual_quat, expected_quat) < 0:
            actual_quat = -actual_quat
        np.testing.assert_allclose(
            actual_quat,
            expected_quat,
            atol=1e-4,
            err_msg="Root body rotation must match USD prim orientation",
        )

    @requires("pxr.Usd")
    def test_world_d6_articulation_root(self):
        """Keep an unauthored D6 articulation root fixed and preserve authored motion."""
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        root = UsdGeom.Xform.Define(stage, "/Robot")
        UsdPhysics.ArticulationRootAPI.Apply(root.GetPrim())
        body = UsdGeom.Xform.Define(stage, "/Robot/Base")
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
        mass = UsdPhysics.MassAPI.Apply(body.GetPrim())
        mass.CreateMassAttr(1.0)
        mass.CreateDiagonalInertiaAttr(Gf.Vec3f(0.1))
        joint = UsdPhysics.Joint.Define(stage, "/Robot/RootJoint")
        joint.CreateBody1Rel().SetTargets([body.GetPath()])

        for driven, expected in ((False, (0, 0)), (True, (3, 3))):
            with self.subTest(driven=driven):
                if driven:
                    UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "transX").CreateStiffnessAttr(10.0)
                builder = newton.ModelBuilder()
                result = builder.add_usd(stage)
                index = result["path_joint_map"][str(joint.GetPath())]
                self.assertEqual(builder.joint_dof_dim[index], expected)

    @requires("pxr.Usd")
    def test_world_joint_override_root_xform(self):
        """Root joint from non-body prim: override_root_xform places root at xform."""
        stage = self._make_stage_with_world_joint()

        builder = newton.ModelBuilder()
        builder.add_usd(
            stage,
            xform=wp.transform((5.0, 0.0, 0.0), wp.quat_identity()),
            override_root_xform=True,
        )

        self.assertIn("/World/env/Robot/WorldJoint", builder.joint_label)

        model = builder.finalize()
        state = model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state)

        body_q = state.body_q.numpy()
        base_idx = builder.body_label.index("/World/env/Robot/Base")
        # override rebases at xform; Ground z=0.5 offset from articulation root is preserved
        np.testing.assert_allclose(body_q[base_idx, :3], [5.0, 0.0, 0.5], atol=1e-4)

    @requires("pxr.Usd")
    def test_world_joint_override_with_rotation(self):
        """Root joint from non-body prim: override with rotation rebases correctly."""
        stage = self._make_stage_with_world_joint()
        angle = np.pi / 2
        quat = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), angle)

        builder = newton.ModelBuilder()
        builder.add_usd(
            stage,
            xform=wp.transform((5.0, 0.0, 0.0), quat),
            override_root_xform=True,
        )

        self.assertIn("/World/env/Robot/WorldJoint", builder.joint_label)

        model = builder.finalize()
        state = model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state)

        body_q = state.body_q.numpy()
        base_idx = builder.body_label.index("/World/env/Robot/Base")
        # override rebases at xform; Ground z=0.5 offset preserved
        np.testing.assert_allclose(body_q[base_idx, :3], [5.0, 0.0, 0.5], atol=1e-4)

        link_idx = builder.body_label.index("/World/env/Robot/Link")
        # Link at Z+1 from Base; 90° Z-rotation doesn't affect Z offset
        np.testing.assert_allclose(body_q[link_idx, :3], [5.0, 0.0, 1.5], atol=1e-4)


class TestImportUsdMeshNormals(unittest.TestCase):
    """Tests for loading mesh normals from USD files."""

    # A simple quad (two triangles) with faceVarying normals that should be
    # smoothed across shared positions after vertex splitting.
    QUAD_WITH_FACEVARYING_NORMALS = """#usda 1.0
(
    upAxis = "Y"
)

def Mesh "quad"
{
    int[] faceVertexCounts = [3, 3]
    int[] faceVertexIndices = [0, 1, 2, 2, 1, 3]
    point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)]
    normal3f[] primvars:normals = [(0, 0, 1), (0, 0, 1), (0, 0, 1), (0, 0, 1), (0, 0, 1), (0, 0, 1)] (
        interpolation = "faceVarying"
    )
}
"""

    # A cube with faceVarying normals — each face has its own flat normal,
    # but vertices at the same position should be clustered by the vertex
    # splitting algorithm where normals are within the angle threshold.
    CUBE_WITH_FACEVARYING_NORMALS = """#usda 1.0
(
    upAxis = "Y"
)

def Mesh "cube"
{
    int[] faceVertexCounts = [4, 4, 4, 4, 4, 4]
    int[] faceVertexIndices = [0,1,3,2, 4,6,7,5, 0,4,5,1, 2,3,7,6, 0,2,6,4, 1,5,7,3]
    point3f[] points = [
        (-0.5, -0.5, -0.5), (0.5, -0.5, -0.5),
        (-0.5, 0.5, -0.5), (0.5, 0.5, -0.5),
        (-0.5, -0.5, 0.5), (0.5, -0.5, 0.5),
        (-0.5, 0.5, 0.5), (0.5, 0.5, 0.5)
    ]
    normal3f[] primvars:normals = [
        (0,0,-1),(0,0,-1),(0,0,-1),(0,0,-1),
        (0,0,1),(0,0,1),(0,0,1),(0,0,1),
        (0,-1,0),(0,-1,0),(0,-1,0),(0,-1,0),
        (0,1,0),(0,1,0),(0,1,0),(0,1,0),
        (-1,0,0),(-1,0,0),(-1,0,0),(-1,0,0),
        (1,0,0),(1,0,0),(1,0,0),(1,0,0)
    ] (
        interpolation = "faceVarying"
    )
}
"""

    @staticmethod
    def _define_two_triangle_mesh():
        from pxr import Usd, UsdGeom

        stage = Usd.Stage.CreateInMemory()
        mesh = UsdGeom.Mesh.Define(stage, "/Mesh")
        mesh.CreatePointsAttr().Set([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0)])
        mesh.CreateFaceVertexCountsAttr().Set([3, 3])
        mesh.CreateFaceVertexIndicesAttr().Set([0, 1, 2, 0, 2, 3])
        return stage, mesh

    @staticmethod
    def _create_stage_with_texture(texture_asset: str, source_color_space: str | None = None):
        from pxr import Sdf, Usd, UsdGeom, UsdShade

        stage = Usd.Stage.CreateInMemory()
        mesh = UsdGeom.Mesh.Define(stage, "/TexturedMesh")
        mesh.CreatePointsAttr().Set([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)])
        mesh.CreateFaceVertexCountsAttr().Set([3])
        mesh.CreateFaceVertexIndicesAttr().Set([0, 1, 2])

        material = UsdShade.Material.Define(stage, "/Materials/PBR")
        preview = UsdShade.Shader.Define(stage, "/Materials/PBR/PreviewSurface")
        preview.CreateIdAttr("UsdPreviewSurface")
        texture = UsdShade.Shader.Define(stage, "/Materials/PBR/Albedo")
        texture.CreateIdAttr("UsdUVTexture")
        texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(texture_asset))
        if source_color_space is not None:
            texture.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set(source_color_space)
        preview.CreateInput("baseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(texture.ConnectableAPI(), "rgb")
        material.CreateSurfaceOutput().ConnectToSource(preview.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
        return stage, mesh.GetPrim()

    @requires("pxr.Usd", "PIL")
    def test_get_mesh_converts_linear_texture_to_display_space(self):
        """Decode a ``raw``-color-space texture and convert its RGB to sRGB, leaving alpha unchanged."""
        from PIL import Image

        source_rgba = np.array([[[64, 128, 255, 200]]], dtype=np.uint8)
        with tempfile.TemporaryDirectory() as tmpdir:
            texture_path = os.path.join(tmpdir, "linear.png")
            Image.fromarray(source_rgba).save(texture_path)

            _stage, prim = self._create_stage_with_texture(texture_path, source_color_space="raw")
            mesh = usd.get_mesh(prim)

        self.assertIsInstance(mesh.texture, np.ndarray)
        texture = np.asarray(mesh.texture)
        linear_rgb = source_rgba[0, 0, :3].astype(np.float32) / 255.0
        expected_rgb = np.where(
            linear_rgb <= 0.0031308,
            linear_rgb * 12.92,
            1.055 * np.power(linear_rgb, 1.0 / 2.4) - 0.055,
        )
        expected_rgb = np.clip(np.round(expected_rgb * 255.0), 0.0, 255.0).astype(np.uint8)
        np.testing.assert_array_equal(texture[0, 0, :3], expected_rgb)
        self.assertEqual(texture[0, 0, 3], source_rgba[0, 0, 3])

    @requires("pxr.Usd")
    def test_get_mesh_leaves_display_texture_paths_lazy(self):
        """Keep an ``sRGB``-color-space texture as an unresolved path instead of decoding it."""
        _stage, prim = self._create_stage_with_texture("display.png", source_color_space="sRGB")

        mesh = usd.get_mesh(prim)

        self.assertEqual(mesh.texture, "display.png")

    @requires("pxr.Usd")
    def test_get_mesh_loads_normals_when_requested(self):
        """get_mesh with load_normals=True produces a Mesh with non-None normals."""
        from pxr import Usd

        stage = Usd.Stage.CreateInMemory()
        stage.GetRootLayer().ImportFromString(self.QUAD_WITH_FACEVARYING_NORMALS)
        prim = stage.GetPrimAtPath("/quad")

        mesh_with = usd.get_mesh(prim, load_normals=True)
        self.assertIsNotNone(mesh_with.normals, "Normals should be loaded when load_normals=True")

        mesh_without = usd.get_mesh(prim, load_normals=False)
        self.assertIsNone(mesh_without.normals, "Normals should be None when load_normals=False")

    @requires("pxr.Usd")
    def test_get_mesh_broadcasts_constant_normals(self):
        """Broadcast constant normals to every mesh vertex."""
        from pxr import UsdGeom

        _stage, mesh_prim = self._define_two_triangle_mesh()
        mesh_prim.CreateNormalsAttr().Set([(0.0, 0.0, 1.0)])
        mesh_prim.SetNormalsInterpolation(UsdGeom.Tokens.constant)

        mesh = usd.get_mesh(mesh_prim.GetPrim(), load_normals=True, compute_inertia=False)

        self.assertEqual(len(mesh.normals), len(mesh.vertices))
        np.testing.assert_allclose(mesh.normals, np.tile((0.0, 0.0, 1.0), (4, 1)), atol=1e-6, rtol=1e-6)

    @requires("pxr.Usd")
    def test_get_mesh_expands_uniform_normals(self):
        """Split vertices where uniform face normals disagree."""
        from pxr import UsdGeom

        _stage, mesh_prim = self._define_two_triangle_mesh()
        physics_mesh = usd.get_mesh(mesh_prim.GetPrim())
        mesh_prim.CreateNormalsAttr().Set([(0.0, 0.0, 1.0), (0.0, 1.0, 0.0)])
        mesh_prim.SetNormalsInterpolation(UsdGeom.Tokens.uniform)

        mesh = usd.get_mesh(mesh_prim.GetPrim(), load_normals=True)

        self.assertEqual(len(mesh.normals), len(mesh.vertices))
        corner_normals = np.asarray(mesh.normals)[np.asarray(mesh.indices)]
        expected = np.array([(0.0, 0.0, 1.0)] * 3 + [(0.0, 1.0, 0.0)] * 3)
        np.testing.assert_allclose(corner_normals, expected, atol=1e-6, rtol=1e-6)
        self.assertEqual(mesh.mass, physics_mesh.mass)
        np.testing.assert_array_equal(np.asarray(mesh.com), np.asarray(physics_mesh.com))
        np.testing.assert_array_equal(np.asarray(mesh.inertia), np.asarray(physics_mesh.inertia))

    @requires("pxr.Usd")
    def test_get_mesh_expands_indexed_vertex_normals(self):
        """Expand indexed vertex normals before constructing the mesh."""
        from pxr import Sdf, UsdGeom

        _stage, mesh_prim = self._define_two_triangle_mesh()
        normals = UsdGeom.PrimvarsAPI(mesh_prim).CreatePrimvar(
            "normals", Sdf.ValueTypeNames.Normal3fArray, UsdGeom.Tokens.vertex
        )
        normals.Set([(0.0, 0.0, 1.0), (0.0, 1.0, 0.0)])
        normals.SetIndices([0, 0, 1, 1])

        mesh = usd.get_mesh(mesh_prim.GetPrim(), load_normals=True, compute_inertia=False)

        self.assertEqual(len(mesh.normals), len(mesh.vertices))
        expected = np.array([(0.0, 0.0, 1.0)] * 2 + [(0.0, 1.0, 0.0)] * 2)
        np.testing.assert_allclose(mesh.normals, expected, atol=1e-6, rtol=1e-6)

    @requires("pxr.Usd")
    def test_facevarying_normals_produce_correct_directions(self):
        """faceVarying normals on a flat quad should all point in +Z."""
        from pxr import Usd

        stage = Usd.Stage.CreateInMemory()
        stage.GetRootLayer().ImportFromString(self.QUAD_WITH_FACEVARYING_NORMALS)
        prim = stage.GetPrimAtPath("/quad")

        mesh = usd.get_mesh(prim, load_normals=True)
        normals = np.asarray(mesh.normals)
        expected_z = np.array([0.0, 0.0, 1.0])
        for i, n in enumerate(normals):
            np.testing.assert_allclose(
                n,
                expected_z,
                atol=1e-5,
                err_msg=f"Normal {i} should point in +Z for a flat quad",
            )

    @requires("pxr.Usd")
    def test_cube_facevarying_normals_vertex_splitting(self):
        """Cube with 90-degree face angles should be split (hard edges)."""
        from pxr import Usd

        stage = Usd.Stage.CreateInMemory()
        stage.GetRootLayer().ImportFromString(self.CUBE_WITH_FACEVARYING_NORMALS)
        prim = stage.GetPrimAtPath("/cube")

        physics_mesh = usd.get_mesh(prim)
        mesh = usd.get_mesh(prim, load_normals=True)
        # The default 25-degree threshold should split all cube edges (90 degrees).
        # Each of the 6 faces has 4 corners, triangulated to 6 indices.
        # With all edges split, we expect 6*4=24 unique vertices.
        self.assertEqual(len(mesh.vertices), 24)
        # Each normal should be unit-length and axis-aligned
        normals = np.asarray(mesh.normals)
        lengths = np.linalg.norm(normals, axis=1)
        np.testing.assert_allclose(lengths, 1.0, atol=1e-5)
        self.assertEqual(mesh.mass, physics_mesh.mass)
        np.testing.assert_array_equal(np.asarray(mesh.com), np.asarray(physics_mesh.com))
        np.testing.assert_array_equal(np.asarray(mesh.inertia), np.asarray(physics_mesh.inertia))

    @staticmethod
    def _define_facevarying_quad(uv_values):
        """Build a two-triangle quad with +Z faceVarying normals and given faceVarying UVs.

        The two corners at vertex 2 (positions (0,1,0)) share a smooth +Z normal,
        so they cluster together on normals alone; ``uv_values`` controls whether
        they also form a UV seam.
        """
        from pxr import Sdf, Usd, UsdGeom

        stage = Usd.Stage.CreateInMemory()
        mesh = UsdGeom.Mesh.Define(stage, "/quad")
        mesh.CreatePointsAttr().Set([(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)])
        mesh.CreateFaceVertexCountsAttr().Set([3, 3])
        # Corners: c0->v0, c1->v1, c2->v2, c3->v2, c4->v1, c5->v3.
        mesh.CreateFaceVertexIndicesAttr().Set([0, 1, 2, 2, 1, 3])
        api = UsdGeom.PrimvarsAPI(mesh)
        normals = api.CreatePrimvar("normals", Sdf.ValueTypeNames.Normal3fArray, UsdGeom.Tokens.faceVarying)
        normals.Set([(0, 0, 1)] * 6)
        uvs = api.CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
        uvs.Set(uv_values)
        return stage, mesh.GetPrim()

    @requires("pxr.Usd")
    def test_vertex_splitting_preserves_uv_seams(self):
        """Corners sharing a smooth normal but different faceVarying UVs split into separate vertices.

        Regression test: the faceVarying-normal vertex-splitting path keyed
        clusters on normal direction only, so a texture seam (same position and
        normal, two UVs) collapsed onto one vertex and one UV was dropped.
        """
        # Corner c3 (at vertex 2) carries a UV distinct from c2 -> a seam at vertex 2.
        # Corners c1 and c4 (at vertex 1) share a UV -> no seam there.
        _stage, prim = self._define_facevarying_quad([(0, 0), (1, 0), (0, 1), (0.5, 0.5), (1, 0), (1, 1)])
        mesh = usd.get_mesh(prim, load_normals=True, load_uvs=True)

        vertices = np.asarray(mesh.vertices)
        uvs = np.asarray(mesh.uvs)
        # Vertex 2's seam adds one extra vertex (5 instead of the 4 originals).
        self.assertEqual(len(vertices), 5)
        self.assertEqual(len(uvs), 5)
        # Both UVs authored at the seam position (0,1,0) survive.
        seam = np.all(np.isclose(vertices, (0, 1, 0)), axis=1)
        seam_uvs = {tuple(np.round(uv, 3)) for uv in uvs[seam]}
        self.assertEqual(seam_uvs, {(0.0, 1.0), (0.5, 0.5)})
        # Normals stay unit +Z everywhere.
        np.testing.assert_allclose(np.asarray(mesh.normals), np.tile((0, 0, 1), (5, 1)), atol=1e-5)

    @requires("pxr.Usd")
    def test_vertex_splitting_drops_mismatched_facevarying_uvs(self):
        """faceVarying UVs whose length != corner count are dropped, not indexed out of bounds.

        Regression test: with ``load_normals`` and ``load_uvs`` both set, the
        vertex-splitting path indexed faceVarying UVs per corner without checking
        their length, raising ``IndexError`` on assets whose UV set doesn't match
        the mesh topology.
        """
        # 4 UV values for a 6-corner mesh -> a length mismatch that must not crash.
        _stage, prim = self._define_facevarying_quad([(0, 0), (1, 0), (0, 1), (1, 1)])

        mesh = usd.get_mesh(prim, load_normals=True, load_uvs=True)

        self.assertIsNone(mesh.uvs)
        self.assertIsNotNone(mesh.normals)

    @staticmethod
    def _define_facevarying_fan(corner_angles_deg):
        """Build three triangles sharing vertex 0, tilting that vertex's corner normal per triangle.

        Every other vertex is referenced by exactly one corner, so the split count at
        vertex 0 is ``len(mesh.vertices) - 6``.
        """
        from pxr import Sdf, Usd, UsdGeom

        stage = Usd.Stage.CreateInMemory()
        mesh = UsdGeom.Mesh.Define(stage, "/fan")
        points = [(0.0, 0.0, 0.0)]
        indices = []
        for triangle in range(3):
            points += [(1.0, float(triangle), 0.0), (1.0, float(triangle) + 1.0, 0.0)]
            indices += [0, 1 + 2 * triangle, 2 + 2 * triangle]
        mesh.CreatePointsAttr().Set(points)
        mesh.CreateFaceVertexCountsAttr().Set([3, 3, 3])
        mesh.CreateFaceVertexIndicesAttr().Set(indices)

        # Only vertex 0's corners are tilted; they rotate about +Y away from +Z.
        corner_normals = []
        for angle in corner_angles_deg:
            radians = np.deg2rad(angle)
            corner_normals += [(float(np.sin(radians)), 0.0, float(np.cos(radians))), (0, 0, 1), (0, 0, 1)]
        normals = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
            "normals", Sdf.ValueTypeNames.Normal3fArray, UsdGeom.Tokens.faceVarying
        )
        normals.Set(corner_normals)
        return stage, mesh.GetPrim()

    @requires("pxr.Usd")
    def test_vertex_splitting_clusters_against_the_running_mean(self):
        """Corners cluster by angle to their cluster's running mean, not to their spread about it.

        ``(0, 24, 48)`` is the discriminating case: the three corners sit within the
        25-degree threshold of their overall mean, yet the 48-degree corner is 36 degrees
        off the running mean of the first two and must start a second cluster.
        """
        for corner_angles, expected_clusters in (((0, 12, 24), 1), ((0, 20, 40), 2), ((0, 24, 48), 2)):
            with self.subTest(corner_angles=corner_angles):
                _stage, prim = self._define_facevarying_fan(corner_angles)

                mesh = usd.get_mesh(prim, load_normals=True)

                # Six single-corner vertices plus one output vertex per cluster at vertex 0.
                self.assertEqual(len(mesh.vertices), 6 + expected_clusters)
                np.testing.assert_allclose(np.linalg.norm(np.asarray(mesh.normals), axis=1), 1.0, atol=1e-5)

    @requires("pxr.Usd")
    def test_vertex_splitting_merges_corners_exactly_at_half_the_threshold(self):
        """Corners exactly half the threshold off their mean stay one vertex.

        ``(0, 12.5, 25)`` at a 25-degree threshold puts the outer corners exactly at half
        the threshold from their mean, the boundary of the test that decides a vertex needs
        no clustering. Both that test and the sequential clustering it stands in for must
        keep the corners together, since the outer two are 25 degrees apart.
        """
        _stage, prim = self._define_facevarying_fan((0, 12.5, 25))

        mesh = usd.get_mesh(prim, load_normals=True)

        self.assertEqual(len(mesh.vertices), 6 + 1)


class TestTetMesh(unittest.TestCase):
    def test_tetmesh_basic(self):
        """Test TetMesh construction from raw arrays."""
        vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]], dtype=np.float32)
        tet_indices = np.array([0, 1, 2, 3, 1, 2, 3, 4], dtype=np.int32)
        tm = newton.TetMesh(vertices, tet_indices)

        self.assertEqual(tm.vertex_count, 5)
        self.assertEqual(tm.tet_count, 2)
        self.assertEqual(tm.vertices.shape, (5, 3))
        self.assertEqual(len(tm.tet_indices), 8)
        self.assertIsNone(tm.k_mu)
        self.assertIsNone(tm.density)

    def test_tetmesh_surface_triangles(self):
        """Test that surface triangles are correctly extracted from a single tet."""
        vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
        tet_indices = np.array([0, 1, 2, 3], dtype=np.int32)
        tm = newton.TetMesh(vertices, tet_indices)

        # A single tet has 4 boundary faces = 4 surface triangles
        self.assertEqual(len(tm.surface_tri_indices), 4 * 3)

    def test_tetmesh_surface_triangles_shared_face(self):
        """Test that shared faces between adjacent tets are eliminated."""
        vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]], dtype=np.float32)
        tet_indices = np.array([0, 1, 2, 3, 1, 2, 3, 4], dtype=np.int32)
        tm = newton.TetMesh(vertices, tet_indices)

        # 2 tets * 4 faces = 8 total, minus 2 shared (face 1-2-3 appears in both) = 6 boundary
        self.assertEqual(len(tm.surface_tri_indices), 6 * 3)

        # Verify original winding is preserved (not lexicographically sorted)
        tris = tm.surface_tri_indices.reshape(-1, 3)
        sorted_tris = np.sort(tris, axis=1)
        has_unsorted = np.any(tris != sorted_tris)
        self.assertTrue(has_unsorted, "Surface triangles should preserve winding, not be sorted")

    def test_tetmesh_material_scalar_broadcast(self):
        """Test that scalar material values are broadcast to per-element arrays."""
        vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]], dtype=np.float32)
        tet_indices = np.array([0, 1, 2, 3, 1, 2, 3, 4], dtype=np.int32)
        tm = newton.TetMesh(vertices, tet_indices, k_mu=1000.0, k_lambda=2000.0, k_damp=5.0, density=1.0)

        self.assertEqual(tm.k_mu.shape, (2,))
        assert_np_equal(tm.k_mu, np.array([1000.0, 1000.0], dtype=np.float32))
        assert_np_equal(tm.k_lambda, np.array([2000.0, 2000.0], dtype=np.float32))
        assert_np_equal(tm.k_damp, np.array([5.0, 5.0], dtype=np.float32))
        self.assertEqual(tm.density, 1.0)

    def test_tetmesh_material_per_element(self):
        """Test per-element material arrays."""
        vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]], dtype=np.float32)
        tet_indices = np.array([0, 1, 2, 3, 1, 2, 3, 4], dtype=np.int32)
        k_mu = np.array([1000.0, 5000.0], dtype=np.float32)
        tm = newton.TetMesh(vertices, tet_indices, k_mu=k_mu)

        assert_np_equal(tm.k_mu, k_mu)

    def test_tetmesh_invalid_tet_indices_length(self):
        """Test that non-multiple-of-4 tet_indices raises ValueError."""
        vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
        with self.assertRaises(ValueError):
            newton.TetMesh(vertices, np.array([0, 1, 2], dtype=np.int32))

    @requires("pxr.Usd")
    def test_get_tetmesh(self):
        from pxr import Usd

        stage = Usd.Stage.Open(os.path.join(os.path.dirname(__file__), "assets", "tetmesh_simple.usda"))
        prim = stage.GetPrimAtPath("/SimpleTetMesh")
        tm = usd.get_tetmesh(prim)

        self.assertEqual(tm.vertex_count, 5)
        self.assertEqual(tm.tet_count, 2)
        self.assertEqual(tm.vertices.dtype, np.float32)
        self.assertEqual(tm.tet_indices.dtype, np.int32)

        # Check vertices
        assert_np_equal(tm.vertices[0], np.array([0.0, 0.0, 0.0], dtype=np.float32))
        assert_np_equal(tm.vertices[4], np.array([1.0, 1.0, 1.0], dtype=np.float32))

        # Check tet indices (flattened)
        assert_np_equal(tm.tet_indices[:4], np.array([0, 1, 2, 3], dtype=np.int32))
        assert_np_equal(tm.tet_indices[4:], np.array([1, 2, 3, 4], dtype=np.int32))

    @requires("pxr.Usd")
    def test_get_tetmesh_left_handed(self):
        """Test that left-handed TetMesh orientation flips winding order."""
        from pxr import Usd

        stage = Usd.Stage.CreateInMemory()
        stage.GetRootLayer().ImportFromString(
            """#usda 1.0
def TetMesh "LeftHandedTet" ()
{
    uniform token orientation = "leftHanded"
    point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 1)]
    int4[] tetVertexIndices = [(0, 1, 2, 3), (1, 2, 3, 4)]
}
"""
        )
        prim = stage.GetPrimAtPath("/LeftHandedTet")
        tm = usd.get_tetmesh(prim)

        # Indices 1 and 2 of each tet should be swapped compared to the original
        assert_np_equal(tm.tet_indices[:4], np.array([0, 2, 1, 3], dtype=np.int32))
        assert_np_equal(tm.tet_indices[4:], np.array([1, 3, 2, 4], dtype=np.int32))

    @requires("pxr.Usd")
    def test_tetmesh_create_from_usd(self):
        """Test TetMesh.create_from_usd() static factory method."""
        from pxr import Usd

        stage = Usd.Stage.Open(os.path.join(os.path.dirname(__file__), "assets", "tetmesh_simple.usda"))
        prim = stage.GetPrimAtPath("/SimpleTetMesh")
        tm = newton.TetMesh.create_from_usd(prim)

        self.assertIsInstance(tm, newton.TetMesh)
        self.assertEqual(tm.tet_count, 2)
        self.assertEqual(tm.vertex_count, 5)

    @requires("pxr.Usd")
    def test_get_tetmesh_missing_points(self):
        from pxr import Usd

        stage = Usd.Stage.CreateInMemory()
        stage.GetRootLayer().ImportFromString(
            """#usda 1.0
def TetMesh "Empty" ()
{
    int4[] tetVertexIndices = [(0, 1, 2, 3)]
}
"""
        )
        prim = stage.GetPrimAtPath("/Empty")
        with self.assertRaises(ValueError):
            usd.get_tetmesh(prim)

    @requires("pxr.Usd")
    def test_get_tetmesh_missing_tet_indices(self):
        from pxr import Usd

        stage = Usd.Stage.CreateInMemory()
        stage.GetRootLayer().ImportFromString(
            """#usda 1.0
def TetMesh "NoTets" ()
{
    point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
}
"""
        )
        prim = stage.GetPrimAtPath("/NoTets")
        with self.assertRaises(ValueError):
            usd.get_tetmesh(prim)

    @requires("pxr.Usd")
    def test_find_tetmesh_prims(self):
        from pxr import Usd

        stage = Usd.Stage.Open(os.path.join(os.path.dirname(__file__), "assets", "tetmesh_multi.usda"))
        prims = usd.find_tetmesh_prims(stage)

        # Should find TetA and TetB, but not NotATetMesh
        self.assertEqual(len(prims), 2)
        paths = sorted(str(p.GetPath()) for p in prims)
        self.assertEqual(paths, ["/Root/TetA", "/Root/TetB"])

    @requires("pxr.Usd")
    def test_find_tetmesh_prims_load_all(self):
        """Test loading all TetMesh prims from a multi-mesh stage."""
        from pxr import Usd

        stage = Usd.Stage.Open(os.path.join(os.path.dirname(__file__), "assets", "tetmesh_multi.usda"))
        prims = usd.find_tetmesh_prims(stage)
        tetmeshes = [usd.get_tetmesh(p) for p in prims]

        self.assertEqual(len(tetmeshes), 2)
        # TetA: 4 verts, 1 tet; TetB: 5 verts, 2 tets
        counts = sorted((tm.vertex_count, tm.tet_count) for tm in tetmeshes)
        self.assertEqual(counts, [(4, 1), (5, 2)])

    @requires("pxr.Usd")
    def test_find_tetmesh_prims_empty_stage(self):
        from pxr import Usd

        stage = Usd.Stage.CreateInMemory()
        stage.GetRootLayer().ImportFromString(
            """#usda 1.0
def Mesh "JustAMesh" ()
{
    point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
    int[] faceVertexCounts = [3]
    int[] faceVertexIndices = [0, 1, 2]
}
"""
        )
        prims = usd.find_tetmesh_prims(stage)
        self.assertEqual(len(prims), 0)

    @requires("pxr.Usd")
    def test_get_tetmesh_with_material(self):
        """Test that physics material properties are read from USD."""
        from pxr import Usd

        stage = Usd.Stage.Open(os.path.join(os.path.dirname(__file__), "assets", "tetmesh_with_material.usda"))
        prim = stage.GetPrimAtPath("/World/SoftBody")
        tm = usd.get_tetmesh(prim, compat_namespaces=())

        # E = 300000, nu = 0.3
        # k_mu = E / (2 * (1 + nu)) = 300000 / 2.6 = 115384.615...
        # k_lambda = E * nu / ((1 + nu) * (1 - 2*nu)) = 90000 / (1.3 * 0.4) = 173076.923...
        self.assertIsNotNone(tm.k_mu)
        self.assertIsNotNone(tm.k_lambda)
        self.assertAlmostEqual(tm.k_mu[0], 300000.0 / (2.0 * 1.3), places=0)
        self.assertAlmostEqual(tm.k_lambda[0], 300000.0 * 0.3 / (1.3 * 0.4), places=0)
        self.assertAlmostEqual(tm.density, 40.0)

    @requires("pxr.Usd")
    def test_get_tetmesh_vendor_namespace_legacy_recovery(self):
        """Vendor-namespaced material reads follow the ``compat_namespaces`` opt-in.

        Canonical-only (the default and ``compat_namespaces=()``) reads moduli only from a
        ``physics:`` material that applies ``PhysicsVolumeDeformableMaterialAPI``; only the
        default warns about the attributes it ignores. ``DEFORMABLE_LEGACY_NAMESPACES`` reads
        vendor namespaces off any bound material.
        """
        from pxr import Usd

        # Legacy-style asset: a vendor-namespaced material with no PhysicsVolumeDeformableMaterialAPI.
        usda = """#usda 1.0
(
    defaultPrim = "World"
    metersPerUnit = 1
    upAxis = "Y"
)
def Xform "World" ()
{
    def TetMesh "SoftBody" (
        prepend apiSchemas = ["MaterialBindingAPI"]
    )
    {
        point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
        int4[] tetVertexIndices = [(0, 1, 2, 3)]
        rel material:binding:physics = </World/PhysicsMaterial>
    }
    def Material "PhysicsMaterial"
    {
        float omniphysics:density = 40
        float omniphysics:youngsModulus = 300000
        float omniphysics:poissonsRatio = 0.3
    }
    def TetMesh "CanonicalBody" (
        prepend apiSchemas = ["MaterialBindingAPI"]
    )
    {
        point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
        int4[] tetVertexIndices = [(0, 1, 2, 3)]
        rel material:binding:physics = </World/CanonicalMaterial>
    }
    def Material "CanonicalMaterial" (
        prepend apiSchemas = ["PhysicsVolumeDeformableMaterialAPI"]
    )
    {
        custom float physics:density = 40
        custom float physics:youngsModulus = 300000
        custom float physics:poissonsRatio = 0.3
    }
    def TetMesh "UnscopedBody" (
        prepend apiSchemas = ["MaterialBindingAPI"]
    )
    {
        point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
        int4[] tetVertexIndices = [(0, 1, 2, 3)]
        rel material:binding:physics = </World/UnscopedMaterial>
    }
    def Material "UnscopedMaterial"
    {
        custom float physics:density = 40
        custom float physics:youngsModulus = 300000
        custom float physics:poissonsRatio = 0.3
    }
    def TetMesh "VendorApiBody" (
        prepend apiSchemas = ["MaterialBindingAPI"]
    )
    {
        point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
        int4[] tetVertexIndices = [(0, 1, 2, 3)]
        rel material:binding:physics = </World/VendorApiMaterial>
    }
    def Material "VendorApiMaterial" (
        prepend apiSchemas = ["PhysicsVolumeDeformableMaterialAPI"]
    )
    {
        float omniphysics:density = 40
        float omniphysics:youngsModulus = 300000
        float omniphysics:poissonsRatio = 0.3
    }
    def TetMesh "BaseDensityBody" (
        prepend apiSchemas = ["MaterialBindingAPI"]
    )
    {
        point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
        int4[] tetVertexIndices = [(0, 1, 2, 3)]
        rel material:binding:physics = </World/BaseDensityMaterial>
    }
    def Material "BaseDensityMaterial" (
        prepend apiSchemas = ["PhysicsMaterialAPI"]
    )
    {
        float physics:density = 40
    }
    def TetMesh "TimeSampledBody" (
        prepend apiSchemas = ["MaterialBindingAPI"]
    )
    {
        point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
        int4[] tetVertexIndices = [(0, 1, 2, 3)]
        rel material:binding:physics = </World/TimeSampledMaterial>
    }
    def Material "TimeSampledMaterial" (
        prepend apiSchemas = ["PhysicsVolumeDeformableMaterialAPI"]
    )
    {
        float omniphysics:density.timeSamples = {
            1: 40,
        }
    }
}
"""
        stage = Usd.Stage.CreateInMemory()
        stage.GetRootLayer().ImportFromString(usda)

        # Vendor moduli, and canonical moduli on a material WITHOUT the deformable material
        # API, are ignored: silently with explicit (), with a warning by default.
        for path in ("/World/SoftBody", "/World/UnscopedBody"):
            with self.subTest(path=path):
                ignored = stage.GetPrimAtPath(path)
                with warnings.catch_warnings():
                    warnings.simplefilter("error")
                    tm_canonical = usd.get_tetmesh(ignored, compat_namespaces=())
                with self.assertWarnsRegex(newton.NewtonWarning, f"{path}: ignoring .*:youngsModulus"):
                    tm_default = usd.get_tetmesh(ignored)
                for tm in (tm_canonical, tm_default):
                    self.assertIsNone(tm.k_mu)
                    self.assertIsNone(tm.density)

                # Explicit legacy namespaces read them off any bound material.
                with warnings.catch_warnings():
                    warnings.simplefilter("error")
                    tm_legacy = usd.get_tetmesh(ignored, compat_namespaces=usd.DEFORMABLE_LEGACY_NAMESPACES)
                self.assertAlmostEqual(tm_legacy.k_mu[0], 300000.0 / (2.0 * 1.3), places=0)
                self.assertAlmostEqual(tm_legacy.density, 40.0)

        # Vendor values on a material WITH the API never warned before, so the default keeps
        # reading them for a deprecation window; explicit () ignores them.
        vendor_api = stage.GetPrimAtPath("/World/VendorApiBody")
        with self.assertWarnsRegex(newton.NewtonDeprecationWarning, "reading omniphysics:youngsModulus"):
            tm_vendor_api = usd.get_tetmesh(vendor_api)
        self.assertAlmostEqual(tm_vendor_api.k_mu[0], 300000.0 / (2.0 * 1.3), places=0)
        self.assertAlmostEqual(tm_vendor_api.density, 40.0)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            self.assertIsNone(usd.get_tetmesh(vendor_api, compat_namespaces=()).density)
            # A vendor value authored only as time samples is read by neither default.
            self.assertIsNone(usd.get_tetmesh(stage.GetPrimAtPath("/World/TimeSampledBody")).density)

        # A canonical material, and base-material density, are read by default and must NOT warn.
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            tm_canonical_default = usd.get_tetmesh(stage.GetPrimAtPath("/World/CanonicalBody"))
            tm_base_density = usd.get_tetmesh(stage.GetPrimAtPath("/World/BaseDensityBody"))
        self.assertAlmostEqual(tm_canonical_default.density, 40.0)
        self.assertIsNotNone(tm_canonical_default.k_mu)
        self.assertAlmostEqual(tm_base_density.density, 40.0)

    @requires("pxr.Usd")
    def test_get_tetmesh_no_material(self):
        """Test that TetMesh without material binding has None material properties."""
        from pxr import Usd

        stage = Usd.Stage.Open(os.path.join(os.path.dirname(__file__), "assets", "tetmesh_simple.usda"))
        prim = stage.GetPrimAtPath("/SimpleTetMesh")
        tm = usd.get_tetmesh(prim)

        self.assertIsNone(tm.k_mu)
        self.assertIsNone(tm.k_lambda)
        self.assertIsNone(tm.density)

    @requires("pxr.Usd")
    def test_get_tetmesh_warns_on_geometry_authored_moduli(self):
        """A material modulus authored on the TetMesh geometry instead of the bound material warns,
        pointing to the deformable material API, instead of being dropped silently."""
        from pxr import Usd

        stage = Usd.Stage.CreateInMemory()
        stage.GetRootLayer().ImportFromString(
            """#usda 1.0
def TetMesh "Soft" ()
{
    point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
    int4[] tetVertexIndices = [(0, 1, 2, 3)]
    custom float physics:youngsModulus = 300000
}
"""
        )
        prim = stage.GetPrimAtPath("/Soft")
        with self.assertWarnsRegex(UserWarning, "authored on the geometry"):
            usd.get_tetmesh(prim, compat_namespaces=())

    @requires("pxr.Usd")
    def test_add_usd_imports_tetmesh(self):
        """Test that add_usd imports TetMesh prims as soft meshes."""
        asset_path = os.path.join(os.path.dirname(__file__), "assets", "tetmesh_with_material.usda")

        builder = newton.ModelBuilder()
        builder.add_usd(asset_path)

        self.assertEqual(len(builder.particle_q), 4)
        self.assertEqual(len(builder.tet_indices), 1)
        self.assertEqual(len(builder.tri_indices), 4)
        self.assertAlmostEqual(builder.tet_materials[0][0], 300000.0 / (2.0 * 1.3), places=0)
        self.assertAlmostEqual(builder.tet_materials[0][1], 300000.0 * 0.3 / (1.3 * 0.4), places=0)
        self.assertAlmostEqual(sum(builder.particle_mass), 40.0 / 6.0, places=5)

    @requires("pxr.Usd")
    def test_add_usd_imports_instanced_tetmesh_once_per_instance(self):
        """Test that instance proxies import one TetMesh per instance."""
        from pxr import Sdf, Usd, UsdGeom

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)

        world = UsdGeom.Xform.Define(stage, "/World")
        stage.SetDefaultPrim(world.GetPrim())

        # Author the template as a class prim (abstract, excluded by the default
        # traversal predicate) so only the per-instance proxies are imported.
        stage.CreateClassPrim("/TetProto")
        tetmesh = stage.DefinePrim("/TetProto/SoftBody", "TetMesh")
        tetmesh.CreateAttribute("points", Sdf.ValueTypeNames.Point3fArray).Set(
            [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
        )
        tetmesh.CreateAttribute("tetVertexIndices", Sdf.ValueTypeNames.Int4Array).Set([(0, 1, 2, 3)])

        for i in range(2):
            instance = UsdGeom.Xform.Define(stage, f"/World/Instance{i}")
            instance_prim = instance.GetPrim()
            instance_prim.GetReferences().AddInternalReference("/TetProto")
            instance_prim.SetInstanceable(True)

        builder = newton.ModelBuilder()
        builder.add_usd(stage)

        self.assertEqual(len(builder.particle_q), 8)
        self.assertEqual(len(builder.tet_indices), 2)
        self.assertEqual(len(builder.tri_indices), 8)

    @requires("pxr.Usd")
    def test_add_usd_imports_tetmesh_with_transforms(self):
        """Test that add_usd applies TetMesh rotation and non-uniform scale transforms."""
        from pxr import Usd

        stage = Usd.Stage.CreateInMemory()
        stage.GetRootLayer().ImportFromString(
            """#usda 1.0
(
    defaultPrim = "World"
    upAxis = "Z"
)

def Xform "World"
{
    double3 xformOp:translate = (1, 2, 3)
    float xformOp:rotateZ = 90
    float3 xformOp:scale = (2, 3, 4)
    uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateZ", "xformOp:scale"]

    def Xform "Offset"
    {
        double3 xformOp:translate = (0.5, -1, 2)
        uniform token[] xformOpOrder = ["xformOp:translate"]

        def TetMesh "SoftBody" ()
        {
            point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
            int4[] tetVertexIndices = [(0, 1, 2, 3)]
        }
    }
}
"""
        )

        import_quat = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), np.pi)
        builder = newton.ModelBuilder()
        builder.add_usd(stage, xform=wp.transform((4.0, 5.0, 6.0), import_quat))

        positions = np.array(builder.particle_q, dtype=np.float32)
        expected = np.array(
            [
                [0.0, 2.0, 17.0],
                [0.0, 0.0, 17.0],
                [3.0, 2.0, 17.0],
                [0.0, 2.0, 21.0],
            ],
            dtype=np.float32,
        )
        np.testing.assert_allclose(positions, expected, atol=1e-6)

    def test_tetmesh_save_load_npz(self):
        """Test TetMesh round-trip save/load via .npz."""

        vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
        tet_indices = np.array([0, 1, 2, 3], dtype=np.int32)
        tm = newton.TetMesh(vertices, tet_indices, k_mu=1000.0, k_lambda=2000.0, density=40.0)

        with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as f:
            path = f.name

        try:
            tm.save(path)
            tm2 = newton.TetMesh.create_from_file(path)

            assert_np_equal(tm2.vertices, tm.vertices)
            assert_np_equal(tm2.tet_indices, tm.tet_indices)
            assert_np_equal(tm2.k_mu, tm.k_mu)
            assert_np_equal(tm2.k_lambda, tm.k_lambda)
            self.assertAlmostEqual(tm2.density, 40.0)
        finally:
            os.unlink(path)

    @requires("meshio")
    def test_tetmesh_save_load_vtk(self):
        """Test TetMesh round-trip save/load via .vtk (meshio)."""

        vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]], dtype=np.float32)
        tet_indices = np.array([0, 1, 2, 3, 1, 2, 3, 4], dtype=np.int32)
        per_tet_region = np.array([10, 20], dtype=np.int32)
        third_party_opacity = np.array([0.2, 0.8], dtype=np.float32)
        per_vertex_temp = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32)
        tm = newton.TetMesh(
            vertices,
            tet_indices,
            k_mu=1000.0,
            k_lambda=2000.0,
            density=40.0,
            custom_attributes={
                "regionId": per_tet_region,
                "newton_opacity": third_party_opacity,
                "temperature": per_vertex_temp,
            },
        )

        with tempfile.NamedTemporaryFile(suffix=".vtk", delete=False) as f:
            path = f.name

        try:
            tm.save(path)
            tm2 = newton.TetMesh.create_from_file(path)

            self.assertEqual(tm2.vertex_count, 5)
            self.assertEqual(tm2.tet_count, 2)
            assert_np_equal(tm2.tet_indices[:4], np.array([0, 1, 2, 3], dtype=np.int32))
            assert_np_equal(tm2.tet_indices[4:], np.array([1, 2, 3, 4], dtype=np.int32))

            # Material arrays round-trip
            self.assertIsNotNone(tm2.k_mu)
            assert_np_equal(tm2.k_mu, np.array([1000.0, 1000.0], dtype=np.float32))
            assert_np_equal(tm2.k_lambda, np.array([2000.0, 2000.0], dtype=np.float32))
            self.assertAlmostEqual(tm2.density, 40.0)

            # Custom attributes round-trip (check values, not just keys)
            self.assertIn("regionId", tm2.custom_attributes)
            self.assertIn("newton_opacity", tm2.custom_attributes)
            self.assertIn("temperature", tm2.custom_attributes)
            region_arr, _region_freq = tm2.custom_attributes["regionId"]
            opacity_arr, _opacity_freq = tm2.custom_attributes["newton_opacity"]
            temp_arr, _temp_freq = tm2.custom_attributes["temperature"]
            assert_np_equal(region_arr.flatten(), per_tet_region)
            assert_np_equal(opacity_arr.flatten(), third_party_opacity)
            assert_np_equal(temp_arr.flatten(), per_vertex_temp)
        finally:
            os.unlink(path)

    def test_tetmesh_custom_attributes_reserved_name(self):
        """Test that reserved custom attribute names are rejected."""
        vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
        tet_indices = np.array([0, 1, 2, 3], dtype=np.int32)

        for reserved in (
            "vertices",
            "tet_indices",
            "k_mu",
            "k_lambda",
            "k_damp",
            "density",
            "__custom_names__",
            "__custom_freqs__",
        ):
            with self.assertRaisesRegex(ValueError, "reserved", msg=f"Should reject reserved name '{reserved}'"):
                newton.TetMesh(vertices, tet_indices, custom_attributes={reserved: np.array([1.0])})

    def test_tetmesh_custom_attributes_constructor(self):
        """Test TetMesh stores custom attributes passed at construction."""
        vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
        tet_indices = np.array([0, 1, 2, 3], dtype=np.int32)
        temperature = np.array([100.0, 200.0, 300.0, 400.0], dtype=np.float32)
        region_id = np.array([7], dtype=np.int32)

        # Single tet: vertex_count == tri_count == 4, so temperature needs explicit frequency.
        # regionId also needs explicit frequency because tet_count == 1 is ambiguous with ONCE.
        tm = newton.TetMesh(
            vertices,
            tet_indices,
            custom_attributes={
                "temperature": (temperature, newton.Model.AttributeFrequency.PARTICLE),
                "regionId": (region_id, newton.Model.AttributeFrequency.TETRAHEDRON),
            },
        )

        self.assertIn("temperature", tm.custom_attributes)
        self.assertIn("regionId", tm.custom_attributes)
        arr, freq = tm.custom_attributes["temperature"]
        assert_np_equal(arr, temperature)
        self.assertEqual(freq, newton.Model.AttributeFrequency.PARTICLE)
        arr, freq = tm.custom_attributes["regionId"]
        assert_np_equal(arr, region_id)
        self.assertEqual(freq, newton.Model.AttributeFrequency.TETRAHEDRON)

    def test_tetmesh_custom_attributes_infer_once(self):
        """Test that length-1 arrays are inferred as ONCE when unambiguous."""
        vertices = np.array(
            [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0.5, 0.5, 0.5]],
            dtype=np.float32,
        )
        tet_indices = np.array([0, 1, 2, 3, 0, 1, 2, 4], dtype=np.int32)
        constant = np.array([42.0], dtype=np.float32)

        tm = newton.TetMesh(
            vertices,
            tet_indices,
            custom_attributes={"constant": constant},
        )

        arr, freq = tm.custom_attributes["constant"]
        assert_np_equal(arr, constant)
        self.assertEqual(freq, newton.Model.AttributeFrequency.ONCE)

    def test_tetmesh_custom_attributes_ambiguous_once(self):
        """Test that length-1 arrays raise when tet_count is also 1."""
        vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
        tet_indices = np.array([0, 1, 2, 3], dtype=np.int32)

        with self.assertRaisesRegex(ValueError, "ONCE"):
            newton.TetMesh(
                vertices,
                tet_indices,
                custom_attributes={"ambig": np.array([1.0], dtype=np.float32)},
            )

    def test_tetmesh_custom_attributes_empty_by_default(self):
        """Test TetMesh has empty custom_attributes when none are provided."""
        vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
        tet_indices = np.array([0, 1, 2, 3], dtype=np.int32)
        tm = newton.TetMesh(vertices, tet_indices)
        self.assertEqual(len(tm.custom_attributes), 0)

    @requires("pxr.Usd")
    def test_tetmesh_custom_attributes_from_usd(self):
        """Test that custom primvars are parsed from USD into custom_attributes."""
        from pxr import Usd

        assets_dir = os.path.join(os.path.dirname(__file__), "assets")
        stage = Usd.Stage.Open(os.path.join(assets_dir, "tetmesh_custom_attrs.usda"))
        prim = stage.GetPrimAtPath("/TetMeshWithAttrs")
        tm = newton.TetMesh.create_from_usd(prim)

        self.assertEqual(tm.vertex_count, 5)
        self.assertEqual(tm.tet_count, 2)

        # Per-vertex temperature primvar
        self.assertIn("temperature", tm.custom_attributes)
        arr, freq = tm.custom_attributes["temperature"]
        assert_np_equal(arr, np.array([100, 200, 300, 400, 500], dtype=np.float32))
        self.assertEqual(freq, newton.Model.AttributeFrequency.PARTICLE)

        # Per-tet regionId primvar
        self.assertIn("regionId", tm.custom_attributes)
        arr, freq = tm.custom_attributes["regionId"]
        assert_np_equal(arr, np.array([0, 1], dtype=np.int32))
        self.assertEqual(freq, newton.Model.AttributeFrequency.TETRAHEDRON)

        # Per-vertex vector primvar
        self.assertIn("velocityField", tm.custom_attributes)
        arr, freq = tm.custom_attributes["velocityField"]
        self.assertEqual(arr.shape, (5, 3))
        self.assertEqual(freq, newton.Model.AttributeFrequency.PARTICLE)

    def test_tetmesh_custom_attributes_npz_roundtrip(self):
        """Test custom attributes survive save/load via .npz."""
        vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
        tet_indices = np.array([0, 1, 2, 3], dtype=np.int32)
        temperature = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float32)
        region_id = np.array([3], dtype=np.int32)

        # Single tet: vertex_count == tri_count == 4, so temperature needs explicit frequency.
        # regionId also needs explicit frequency because tet_count == 1 is ambiguous with ONCE.
        tm = newton.TetMesh(
            vertices,
            tet_indices,
            custom_attributes={
                "temperature": (temperature, newton.Model.AttributeFrequency.PARTICLE),
                "regionId": (region_id, newton.Model.AttributeFrequency.TETRAHEDRON),
            },
        )

        with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as f:
            path = f.name

        try:
            tm.save(path)
            tm2 = newton.TetMesh.create_from_file(path)

            self.assertIn("temperature", tm2.custom_attributes)
            arr, freq = tm2.custom_attributes["temperature"]
            assert_np_equal(arr, temperature)
            self.assertEqual(freq, newton.Model.AttributeFrequency.PARTICLE)
            self.assertIn("regionId", tm2.custom_attributes)
            arr, freq = tm2.custom_attributes["regionId"]
            assert_np_equal(arr, region_id)
            self.assertEqual(freq, newton.Model.AttributeFrequency.TETRAHEDRON)
        finally:
            os.unlink(path)

    def test_tetmesh_custom_attributes_to_model(self):
        """Test custom attributes flow from TetMesh through add_soft_mesh into the finalized Model."""
        vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]], dtype=np.float32)
        tet_indices = np.array([0, 1, 2, 3, 1, 2, 3, 4], dtype=np.int32)

        # Per-vertex attribute (5 vertices)
        temperature = np.array([100.0, 200.0, 300.0, 400.0, 500.0], dtype=np.float32)
        # Per-tet attribute (2 tets)
        region_id = np.array([0, 1], dtype=np.int32)

        tm = newton.TetMesh(
            vertices,
            tet_indices,
            custom_attributes={
                "temperature": temperature,
                "regionId": region_id,
            },
        )

        builder = newton.ModelBuilder()

        # Register custom attributes before calling add_soft_mesh
        builder.add_custom_attribute(
            newton.ModelBuilder.CustomAttribute(
                name="temperature",
                dtype=wp.float32,
                frequency=newton.Model.AttributeFrequency.PARTICLE,
            )
        )
        builder.add_custom_attribute(
            newton.ModelBuilder.CustomAttribute(
                name="regionId",
                dtype=wp.int32,
                frequency=newton.Model.AttributeFrequency.TETRAHEDRON,
            )
        )

        builder.add_soft_mesh(
            mesh=tm,
            pos=(0.0, 0.0, 0.0),
            rot=wp.quat_identity(),
            scale=1.0,
            vel=(0.0, 0.0, 0.0),
        )

        model = builder.finalize()

        # Verify per-vertex attribute (PARTICLE frequency)
        self.assertTrue(hasattr(model, "temperature"))
        temp_arr = model.temperature.numpy()
        self.assertEqual(len(temp_arr), model.particle_count)
        np.testing.assert_allclose(temp_arr, temperature)

        # Verify per-tet attribute (TETRAHEDRON frequency)
        self.assertTrue(hasattr(model, "regionId"))
        region_arr = model.regionId.numpy()
        self.assertEqual(len(region_arr), model.tet_count)
        np.testing.assert_array_equal(region_arr, region_id)

    @requires("pxr.Usd")
    def test_add_usd_does_not_mutate_loaded_tetmesh_custom_attributes(self):
        """Test that add_usd filters TetMesh custom attributes without mutating the loaded mesh."""
        from pxr import Usd

        stage = Usd.Stage.CreateInMemory()
        stage.GetRootLayer().ImportFromString(
            """#usda 1.0
(
    defaultPrim = "World"
)

def Xform "World"
{
    def TetMesh "SoftBody" ()
    {
        point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
        int4[] tetVertexIndices = [(0, 1, 2, 3)]
    }
}
"""
        )

        source_tetmesh = newton.TetMesh(
            vertices=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32),
            tet_indices=np.array([0, 1, 2, 3], dtype=np.int32),
            custom_attributes={
                "temperature": (
                    np.array([100.0, 200.0, 300.0, 400.0], dtype=np.float32),
                    newton.Model.AttributeFrequency.PARTICLE,
                ),
                "regionId": (
                    np.array([7], dtype=np.int32),
                    newton.Model.AttributeFrequency.TETRAHEDRON,
                ),
            },
        )

        builder = newton.ModelBuilder()
        builder.add_custom_attribute(
            newton.ModelBuilder.CustomAttribute(
                name="temperature",
                dtype=wp.float32,
                frequency=newton.Model.AttributeFrequency.PARTICLE,
            )
        )

        with mock.patch("newton._src.utils.import_usd.usd._get_tetmesh", return_value=source_tetmesh):
            builder.add_usd(stage)

        self.assertEqual(set(source_tetmesh.custom_attributes), {"temperature", "regionId"})
        model = builder.finalize()
        self.assertTrue(hasattr(model, "temperature"))
        self.assertFalse(hasattr(model, "regionId"))

    @requires("trimesh")
    def test_mesh_create_from_file_obj(self):
        """Test Mesh.create_from_file with an OBJ file."""

        # Write a minimal OBJ file (single triangle)
        obj_content = "v 0.0 0.0 0.0\nv 1.0 0.0 0.0\nv 0.0 1.0 0.0\nf 1 2 3\n"

        with tempfile.NamedTemporaryFile(suffix=".obj", delete=False, mode="w") as f:
            f.write(obj_content)
            path = f.name

        try:
            mesh = newton.Mesh.create_from_file(path)

            self.assertIsInstance(mesh, newton.Mesh)
            self.assertEqual(len(mesh.vertices), 3)
            self.assertEqual(len(mesh.indices), 3)
        finally:
            os.unlink(path)

    @requires("trimesh")
    def test_mesh_create_from_file_glb_scene_transforms(self):
        """Test Mesh.create_from_file applies glTF scene-graph node transforms.

        A multi-node glb stores each part's vertices in node-local space;
        the authored placement lives in the scene graph. The loader must
        compose those transforms, otherwise all parts collapse onto the
        origin as overlapping local geometry.
        """
        import trimesh

        scene = trimesh.Scene()
        part = trimesh.creation.box(extents=[2.0, 2.0, 2.0])
        scene.add_geometry(
            part,
            node_name="part_right",
            geom_name="part_right",
            transform=trimesh.transformations.translation_matrix([10.0, 0.0, 0.0]),
        )
        scene.add_geometry(
            part,
            node_name="part_left",
            geom_name="part_left",
            transform=trimesh.transformations.translation_matrix([-10.0, 0.0, 0.0]),
        )

        with tempfile.NamedTemporaryFile(suffix=".glb", delete=False) as f:
            scene.export(f.name)
            path = f.name

        try:
            mesh = newton.Mesh.create_from_file(path)
            vertices = np.asarray(mesh.vertices)

            # Both parts must land at their authored offsets: the merged
            # bounding box spans the ~22-unit separation. Without transform
            # composition the two parts overlap at the origin and no axis
            # exceeds 2 units.
            span = vertices.max(axis=0) - vertices.min(axis=0)
            self.assertGreater(float(span.max()), 20.0)
        finally:
            os.unlink(path)

    def test_mesh_create_from_file_not_found(self):
        """Test Mesh.create_from_file raises on missing file."""
        with self.assertRaises(FileNotFoundError):
            newton.Mesh.create_from_file("nonexistent_file.obj")

    def test_tetmesh_create_from_file_not_found(self):
        """Test TetMesh.create_from_file raises on missing file."""
        with self.assertRaises(FileNotFoundError):
            newton.TetMesh.create_from_file("nonexistent_file.vtk")

    # ------------------------------------------------------------------
    # add_soft_mesh(mesh=TetMesh) builder integration
    # ------------------------------------------------------------------

    def _make_two_tet_mesh(self, **kwargs):
        """Helper: 5 vertices, 2 tets sharing face (1,2,3)."""
        vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]], dtype=np.float32)
        tet_indices = np.array([0, 1, 2, 3, 1, 2, 3, 4], dtype=np.int32)
        return newton.TetMesh(vertices, tet_indices, **kwargs)

    def test_add_soft_mesh_with_tetmesh(self):
        """Test add_soft_mesh accepts a TetMesh and populates the builder."""
        tm = self._make_two_tet_mesh()
        builder = newton.ModelBuilder()
        builder.add_soft_mesh(
            pos=(0.0, 0.0, 0.0),
            rot=wp.quat_identity(),
            scale=1.0,
            vel=(0.0, 0.0, 0.0),
            mesh=tm,
        )
        self.assertEqual(len(builder.particle_q), 5)
        self.assertEqual(len(builder.tet_indices), 2)
        # 6 boundary triangles (2 tets * 4 faces - 2 shared)
        self.assertEqual(len(builder.tri_indices), 6)

    def test_add_soft_mesh_tetmesh_density_override(self):
        """Test that explicit density overrides TetMesh density."""
        tm = self._make_two_tet_mesh(density=10.0)

        # Build with TetMesh density (10.0)
        builder_base = newton.ModelBuilder()
        builder_base.add_soft_mesh(
            pos=(0.0, 0.0, 0.0),
            rot=wp.quat_identity(),
            scale=1.0,
            vel=(0.0, 0.0, 0.0),
            mesh=tm,
        )
        mass_base = sum(builder_base.particle_mass)

        # Build with overridden density (99.0)
        builder_override = newton.ModelBuilder()
        builder_override.add_soft_mesh(
            pos=(0.0, 0.0, 0.0),
            rot=wp.quat_identity(),
            scale=1.0,
            vel=(0.0, 0.0, 0.0),
            mesh=tm,
            density=99.0,
        )
        mass_override = sum(builder_override.particle_mass)

        # Mass should scale with density ratio
        self.assertGreater(mass_base, 0.0)
        self.assertAlmostEqual(mass_override / mass_base, 99.0 / 10.0, places=4)

    def test_add_soft_mesh_tetmesh_per_element_materials(self):
        """Test per-element material arrays flow through to the builder."""
        tm = self._make_two_tet_mesh(
            k_mu=np.array([100.0, 200.0], dtype=np.float32),
            k_lambda=np.array([300.0, 400.0], dtype=np.float32),
            k_damp=np.array([0.1, 0.2], dtype=np.float32),
        )
        builder = newton.ModelBuilder()
        builder.add_soft_mesh(
            pos=(0.0, 0.0, 0.0),
            rot=wp.quat_identity(),
            scale=1.0,
            vel=(0.0, 0.0, 0.0),
            mesh=tm,
        )
        # Verify per-element values are stored
        self.assertAlmostEqual(builder.tet_materials[0][0], 100.0)
        self.assertAlmostEqual(builder.tet_materials[1][0], 200.0)
        self.assertAlmostEqual(builder.tet_materials[0][1], 300.0)
        self.assertAlmostEqual(builder.tet_materials[1][1], 400.0)

    def test_add_soft_mesh_backward_compat(self):
        """Test raw vertices/indices still work (backward compatibility)."""
        vertices = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
        indices = [0, 1, 2, 3]
        builder = newton.ModelBuilder()
        builder.add_soft_mesh(
            pos=(0.0, 0.0, 0.0),
            rot=wp.quat_identity(),
            scale=1.0,
            vel=(0.0, 0.0, 0.0),
            vertices=vertices,
            indices=indices,
            density=1.0,
            k_mu=1000.0,
            k_lambda=1000.0,
            k_damp=0.0,
        )
        self.assertEqual(len(builder.particle_q), 4)
        self.assertEqual(len(builder.tet_indices), 1)
        self.assertEqual(len(builder.tri_indices), 4)

    def test_add_soft_mesh_no_input_raises(self):
        """Test ValueError when neither mesh nor vertices/indices provided."""
        builder = newton.ModelBuilder()
        with self.assertRaises(ValueError):
            builder.add_soft_mesh(
                pos=(0.0, 0.0, 0.0),
                rot=wp.quat_identity(),
                scale=1.0,
                vel=(0.0, 0.0, 0.0),
            )

    def test_add_soft_mesh_invalid_mesh_type(self):
        """Test TypeError when mesh is not a TetMesh."""
        builder = newton.ModelBuilder()
        with self.assertRaises(TypeError):
            builder.add_soft_mesh(
                pos=(0.0, 0.0, 0.0),
                rot=wp.quat_identity(),
                scale=1.0,
                vel=(0.0, 0.0, 0.0),
                mesh="not_a_tetmesh",
            )

    def test_add_soft_mesh_instancing(self):
        """Test adding the same TetMesh twice creates independent instances."""
        tm = self._make_two_tet_mesh(k_mu=500.0, k_lambda=500.0, density=1.0)
        builder = newton.ModelBuilder()
        builder.add_soft_mesh(
            pos=(0.0, 0.0, 0.0),
            rot=wp.quat_identity(),
            scale=1.0,
            vel=(0.0, 0.0, 0.0),
            mesh=tm,
        )
        builder.add_soft_mesh(
            pos=(2.0, 0.0, 0.0),
            rot=wp.quat_identity(),
            scale=1.0,
            vel=(0.0, 0.0, 0.0),
            mesh=tm,
        )
        self.assertEqual(len(builder.particle_q), 10)
        self.assertEqual(len(builder.tet_indices), 4)
        self.assertEqual(len(builder.tri_indices), 12)


class TestResolveUsdFromUrl(unittest.TestCase):
    """Tests for recursive USD reference resolution in :func:`resolve_usd_from_url`."""

    @staticmethod
    def _cache_path_for_absolute_reference(url: str) -> str:
        """Return the expected safe cache-relative path for an absolute URL."""
        parsed = urlparse(url)
        basename = posixpath.basename(parsed.path) or "reference.usd"
        digest = hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]
        return posixpath.join("_external_usd", digest, basename)

    def _run_resolve(
        self,
        url_to_layer,
        base_url="https://example.com/assets/scene.usd",
        prepare_target=None,
    ):
        """Run resolve_usd_from_url with mocked network and USD stage I/O.

        Args:
            url_to_layer: mapping from URL to USDA layer string content.
            base_url: the top-level URL passed to resolve_usd_from_url.
            prepare_target: Optional callback invoked with the cache directory
                before resolution begins.

        Returns:
            Tuple of (result_path, target_dir, downloaded_urls).
        """
        downloaded_urls = []

        def fake_get(url, **_kwargs):
            downloaded_urls.append(url)
            resp = mock.MagicMock()
            resp.url = url
            resp.headers = {}
            layer = url_to_layer.get(url)
            if isinstance(layer, tuple) and layer[0] == "redirect":
                resp.status_code = 302
                resp.headers = {"Location": layer[1]}
                resp.content = b""
                return resp
            if layer is None:
                resp.status_code = 404
                return resp
            resp.status_code = 200
            resp.content = layer.encode("utf-8")
            return resp

        # Map cache-relative path -> layer string so the mock stage can return it.
        file_to_layer = {}
        # The resolver canonicalizes the cache directory. Mirror that here so
        # mocked file lookups remain stable across symlinked temporary roots.
        tmpdir = os.path.realpath(tempfile.mkdtemp())
        if prepare_target is not None:
            prepare_target(tmpdir)

        # Precompute exact local-key -> layer mapping from URLs.
        base_url_dir = base_url.rsplit("/", 1)[0]
        local_key_to_layer = {}

        for url, layer in url_to_layer.items():
            if isinstance(layer, str) and url.startswith(base_url_dir + "/"):
                local_key_to_layer[url[len(base_url_dir) + 1 :]] = layer
            if isinstance(layer, str) and url.startswith("https://"):
                local_key_to_layer[self._cache_path_for_absolute_reference(url)] = layer

        def _local_key(path):
            return os.path.relpath(path, tmpdir).replace(os.sep, "/")

        def fake_stage_open(path, _load_policy):
            layer_str = file_to_layer.get(_local_key(path), "")
            stage = mock.MagicMock()
            stage.GetRootLayer().ExportToString.return_value = layer_str
            return stage

        # Track writes so we can populate file_to_layer when the function
        # writes a downloaded file to disk.
        real_open = open

        def tracking_open(path, mode="r", **kwargs):
            fh = real_open(path, mode, **kwargs)
            if "w" in mode or "b" in mode:
                key = _local_key(path)
                if key in local_key_to_layer:
                    file_to_layer[key] = local_key_to_layer[key]
            return fh

        mock_requests = mock.MagicMock()
        mock_requests.get = fake_get

        mock_usd = mock.MagicMock()
        mock_usd.Stage.Open = fake_stage_open
        mock_usd.Stage.LoadNone = None

        mock_pxr = mock.MagicMock()
        mock_pxr.Usd = mock_usd

        from newton._src.utils.import_usd import resolve_usd_from_url  # noqa: PLC0415

        with (
            patch_sys_module("requests", mock_requests),
            patch_sys_module("pxr", mock_pxr),
            patch_sys_module("pxr.Usd", mock_usd),
            mock.patch("builtins.open", tracking_open),
        ):
            result = resolve_usd_from_url(base_url, target_folder_name=tmpdir)

        return result, tmpdir, downloaded_urls

    def test_single_level_references(self):
        """References in the root stage are downloaded."""
        url_to_layer = {
            "https://example.com/assets/scene.usd": "references = @./child_a.usd@\nreferences = @./child_b.usd@",
            "https://example.com/assets/child_a.usd": "",
            "https://example.com/assets/child_b.usd": "",
        }
        _result, tmpdir, downloaded_urls = self._run_resolve(url_to_layer)
        self.assertIn("https://example.com/assets/child_a.usd", downloaded_urls)
        self.assertIn("https://example.com/assets/child_b.usd", downloaded_urls)
        self.assertTrue(os.path.exists(os.path.join(tmpdir, "child_a.usd")))
        self.assertTrue(os.path.exists(os.path.join(tmpdir, "child_b.usd")))

    def test_recursive_references(self):
        """References in child stages are resolved recursively."""
        url_to_layer = {
            "https://example.com/assets/scene.usd": "references = @./robot.usd@",
            "https://example.com/assets/robot.usd": "references = @./collisions.usd@",
            "https://example.com/assets/collisions.usd": "",
        }
        _result, tmpdir, downloaded_urls = self._run_resolve(url_to_layer)
        self.assertIn("https://example.com/assets/robot.usd", downloaded_urls)
        self.assertIn("https://example.com/assets/collisions.usd", downloaded_urls)
        self.assertTrue(os.path.exists(os.path.join(tmpdir, "collisions.usd")))

    def test_deep_recursive_references(self):
        """Three levels of nesting are resolved."""
        url_to_layer = {
            "https://example.com/assets/scene.usd": "references = @./level1.usd@",
            "https://example.com/assets/level1.usd": "references = @./level2.usd@",
            "https://example.com/assets/level2.usd": "references = @./level3.usd@",
            "https://example.com/assets/level3.usd": "",
        }
        _result, tmpdir, downloaded_urls = self._run_resolve(url_to_layer)
        self.assertIn("https://example.com/assets/level3.usd", downloaded_urls)
        self.assertTrue(os.path.exists(os.path.join(tmpdir, "level3.usd")))

    def test_no_duplicate_downloads(self):
        """The same reference appearing in multiple stages is downloaded only once."""
        url_to_layer = {
            "https://example.com/assets/scene.usd": "references = @./a.usd@\nreferences = @./b.usd@",
            "https://example.com/assets/a.usd": "references = @./shared.usd@",
            "https://example.com/assets/b.usd": "references = @./shared.usd@",
            "https://example.com/assets/shared.usd": "",
        }
        _result, _tmpdir, downloaded_urls = self._run_resolve(url_to_layer)
        shared_downloads = [u for u in downloaded_urls if u.endswith("shared.usd")]
        self.assertEqual(len(shared_downloads), 1)

    def test_cyclic_references(self):
        """Cyclic references (including back to root) do not cause infinite recursion."""
        url_to_layer = {
            "https://example.com/assets/scene.usd": "references = @./a.usd@",
            "https://example.com/assets/a.usd": "references = @./b.usd@",
            "https://example.com/assets/b.usd": "references = @./scene.usd@",
        }
        _result, _tmpdir, downloaded_urls = self._run_resolve(url_to_layer)
        # Root URL is fetched once at the top level; recursive refs back to it must not re-download.
        self.assertEqual(downloaded_urls.count("https://example.com/assets/scene.usd"), 1)
        self.assertEqual(downloaded_urls.count("https://example.com/assets/a.usd"), 1)
        self.assertEqual(downloaded_urls.count("https://example.com/assets/b.usd"), 1)

    def test_nested_subdirectory_references(self):
        """References in subdirectories preserve correct local paths."""
        url_to_layer = {
            "https://example.com/assets/scene.usd": "references = @robots/robot.usd@",
            "https://example.com/assets/robots/robot.usd": "references = @./collisions.usd@",
            "https://example.com/assets/robots/collisions.usd": "",
        }
        _result, tmpdir, downloaded_urls = self._run_resolve(url_to_layer)
        self.assertIn("https://example.com/assets/robots/collisions.usd", downloaded_urls)
        # collisions.usd must be inside robots/, not at cache root
        self.assertTrue(os.path.exists(os.path.join(tmpdir, "robots", "collisions.usd")))
        self.assertFalse(os.path.exists(os.path.join(tmpdir, "collisions.usd")))

    def test_nested_parent_reference_stays_within_cache(self):
        """Resolve a nested parent reference that remains inside the cache."""
        url_to_layer = {
            "https://example.com/assets/scene.usd": "references = @robots/robot.usd@",
            "https://example.com/assets/robots/robot.usd": "references = @../common.usd@",
            "https://example.com/assets/common.usd": "",
        }
        _result, tmpdir, downloaded_urls = self._run_resolve(url_to_layer)
        self.assertIn("https://example.com/assets/common.usd", downloaded_urls)
        self.assertTrue(os.path.exists(os.path.join(tmpdir, "common.usd")))

    def test_path_traversal_rejected(self):
        """Reject references that escape the target folder."""
        url_to_layer = {
            "https://example.com/assets/scene.usd": "references = @../secret.usd@",
        }
        with self.assertRaisesRegex(ValueError, "escapes the target folder"):
            self._run_resolve(url_to_layer)

    def test_reference_list_preserves_internal_references(self):
        """Preserve internal references while resolving asset references in a list."""
        safe_url = "https://example.com/assets/safe.usd"
        url_to_layer = {
            "https://example.com/assets/scene.usd": """#usda 1.0
def Xform "Root" (
    references = [</Local>, @safe.usd@</Remote>]
)
{
}
""",
            safe_url: "",
        }

        result, _tmpdir, downloaded_urls = self._run_resolve(url_to_layer)

        self.assertEqual(
            downloaded_urls,
            ["https://example.com/assets/scene.usd", safe_url],
        )
        with open(result) as f:
            layer_str = f.read()
        self.assertIn("</Local>", layer_str)
        self.assertIn("@safe.usd@</Remote>", layer_str)

    def test_reference_list_rejects_escaping_entries(self):
        """Reject an escaping asset reference in a mixed reference list."""
        safe_url = "https://example.com/assets/safe.usd"
        url_to_layer = {
            "https://example.com/assets/scene.usd": """#usda 1.0
def Xform "Root" (
    references = [</Local>, @safe.usd@, @../secret.usd@]
)
{
}
""",
            safe_url: "",
        }

        with self.assertRaisesRegex(ValueError, "escapes the target folder"):
            self._run_resolve(url_to_layer)

    def test_reference_with_prim_path_escape_is_rejected(self):
        """Reject an escaping asset reference that includes a prim path."""
        url_to_layer = {
            "https://example.com/assets/scene.usd": """#usda 1.0
def Xform "Root" (
    references = @../secret.usd@</Root>
)
{
}
""",
        }

        with self.assertRaisesRegex(ValueError, "escapes the target folder"):
            self._run_resolve(url_to_layer)

    def test_windows_reference_escapes_are_rejected(self):
        """Reject Windows and mixed-separator references that escape the cache."""
        malicious_references = (
            (r"..\..\escape.usd", r"https://example.com/assets/..\..\escape.usd"),
            (r"safe\..\..\escape.usd", r"https://example.com/assets/safe\..\..\escape.usd"),
            (r"\\server\share\escape.usd", r"https://example.com/assets/\\server\share\escape.usd"),
            (r"C:\escape.usd", r"C:\escape.usd"),
        )

        for raw_ref, resolved_url in malicious_references:
            with self.subTest(raw_ref=raw_ref):
                url_to_layer = {
                    "https://example.com/assets/scene.usd": f"references = @{raw_ref}@",
                    resolved_url: "",
                }
                with self.assertRaises(ValueError):
                    self._run_resolve(url_to_layer)

    def test_nested_windows_reference_escapes_are_rejected(self):
        """Reject rooted Windows references found in nested layers."""
        malicious_references = (r"C:\escape.usd", r"\\server\share\escape.usd")

        for raw_ref in malicious_references:
            with self.subTest(raw_ref=raw_ref):
                url_to_layer = {
                    "https://example.com/assets/scene.usd": "references = @robots/robot.usd@",
                    "https://example.com/assets/robots/robot.usd": f"references = @{raw_ref}@",
                }
                with self.assertRaises(ValueError):
                    self._run_resolve(url_to_layer)

    @unittest.skipUnless(hasattr(os, "symlink"), "Requires symlink support")
    def test_reference_symlink_escape_is_rejected(self):
        """Reject a reference whose canonical path leaves the cache through a symlink."""
        child_url = "https://example.com/assets/link/escape.usd"
        url_to_layer = {
            "https://example.com/assets/scene.usd": "references = @link/escape.usd@",
            child_url: "",
        }

        with tempfile.TemporaryDirectory() as outside_dir:

            def prepare_target(cache_dir):
                try:
                    os.symlink(outside_dir, os.path.join(cache_dir, "link"))
                except OSError as exc:
                    if getattr(exc, "winerror", None) == 1314:
                        raise unittest.SkipTest("Requires permission to create symlinks") from exc
                    raise

            with self.assertRaisesRegex(ValueError, "escapes the target folder"):
                self._run_resolve(
                    url_to_layer,
                    prepare_target=prepare_target,
                )
            self.assertFalse(os.path.exists(os.path.join(outside_dir, "escape.usd")))

    def test_cleartext_top_level_url_rejected(self):
        """Top-level USD downloads must use HTTPS."""
        with self.assertRaisesRegex(ValueError, "USD URL downloads require HTTPS"):
            self._run_resolve({}, base_url="http://example.com/assets/scene.usd")

    def test_cleartext_reference_url_rejected(self):
        """Absolute HTTP references are rejected before download."""
        url_to_layer = {
            "https://example.com/assets/scene.usd": "references = @http://example.com/assets/child.usd@",
        }
        with self.assertRaisesRegex(ValueError, "USD URL downloads require HTTPS"):
            self._run_resolve(url_to_layer)

    def test_absolute_https_reference_cached_safely(self):
        """Absolute HTTPS references are cached under a relative path."""
        child_url = "https://cdn.example.com/assets/child.usd"
        url_to_layer = {
            "https://example.com/assets/scene.usd": f"references = @{child_url}@",
            child_url: "",
        }
        result, tmpdir, downloaded_urls = self._run_resolve(url_to_layer)
        local_ref = self._cache_path_for_absolute_reference(child_url)

        self.assertIn(child_url, downloaded_urls)
        self.assertTrue(os.path.exists(os.path.join(tmpdir, local_ref)))
        with open(result) as f:
            rewritten_layer = f.read()
        self.assertIn(f"@{local_ref}@", rewritten_layer)
        self.assertNotIn(child_url, rewritten_layer)

    def test_cleartext_redirect_url_rejected(self):
        """Redirects to HTTP targets are rejected before following them."""
        url_to_layer = {
            "https://example.com/assets/scene.usd": ("redirect", "http://example.com/assets/scene.usd"),
        }
        with self.assertRaisesRegex(ValueError, "USD URL downloads require HTTPS"):
            self._run_resolve(url_to_layer)

    def test_https_redirect_url_followed(self):
        """Redirects to HTTPS targets are followed."""
        url_to_layer = {
            "https://example.com/assets/scene.usd": ("redirect", "https://cdn.example.com/assets/scene.usd"),
            "https://cdn.example.com/assets/scene.usd": "",
        }
        _result, _tmpdir, downloaded_urls = self._run_resolve(url_to_layer)
        self.assertEqual(
            downloaded_urls,
            ["https://example.com/assets/scene.usd", "https://cdn.example.com/assets/scene.usd"],
        )


class TestUsdMaterialColorSpaces(unittest.TestCase):
    def test_texture_color_space_auto_uses_file_attribute_fallback(self):
        from newton._src.usd.utils import _get_texture_source_color_space  # noqa: PLC0415

        shader = mock.Mock()
        source_color_space_input = mock.Mock()
        source_color_space_input.Get.return_value = "auto"
        shader.GetInput.return_value = source_color_space_input

        file_attr = mock.Mock()
        file_attr.GetColorSpace.return_value = "raw"

        self.assertEqual(_get_texture_source_color_space(shader, file_attr), "raw")

    @requires("pxr.Usd")
    def test_preview_surface_color_is_converted_to_display_space(self):
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

        stage = Usd.Stage.CreateInMemory()
        mesh = UsdGeom.Mesh.Define(stage, "/World/Mesh")
        mesh.GetPointsAttr().Set(
            [
                Gf.Vec3f(0.0, 0.0, 0.0),
                Gf.Vec3f(1.0, 0.0, 0.0),
                Gf.Vec3f(0.0, 1.0, 0.0),
            ]
        )
        mesh.GetFaceVertexCountsAttr().Set([3])
        mesh.GetFaceVertexIndicesAttr().Set([0, 1, 2])

        material = UsdShade.Material.Define(stage, "/World/Looks/Material")
        shader = UsdShade.Shader.Define(stage, "/World/Looks/Material/PreviewSurface")
        shader.CreateIdAttr("UsdPreviewSurface")
        linear_color = (0.25, 0.5, 0.75)
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*linear_color))
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI(mesh).Bind(material)

        from newton._src.usd.utils import resolve_material_properties_for_prim  # noqa: PLC0415

        material_props = resolve_material_properties_for_prim(mesh.GetPrim())

        np.testing.assert_allclose(
            material_props["color"],
            newton.utils.color_linear_to_srgb(linear_color),
            atol=1e-6,
        )

    @requires("pxr.Usd")
    def test_invalid_color_and_opacity_are_clamped_or_dropped_with_source(self):
        """Clamp or drop invalid primvar and shader values, logging the attribute each came from."""
        from pxr import Sdf, Usd, UsdGeom, UsdShade

        from newton._src.usd.utils import resolve_material_properties_for_prim  # noqa: PLC0415

        nan = float("nan")
        cases = (
            ("primvar", "color", (1.5, -0.25, 0.5), color_linear_to_srgb((1.0, 0.0, 0.5)), "clamping imported color"),
            ("primvar", "color", (nan, 0.5, 0.5), None, "ignoring non-finite imported color"),
            ("primvar", "opacity", 1.5, 1.0, "clamping imported opacity"),
            ("shader", "color", (1.5, 0.5, 0.5), color_linear_to_srgb((1.0, 0.5, 0.5)), "clamping imported color"),
            ("shader", "opacity", nan, None, "ignoring non-finite imported opacity"),
        )
        for source, key, value, expected, message in cases:
            with self.subTest(source=source, key=key, value=value):
                stage = Usd.Stage.CreateInMemory()
                mesh = UsdGeom.Mesh.Define(stage, "/World/Mesh")
                mesh.CreatePointsAttr().Set([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)])
                mesh.CreateFaceVertexCountsAttr().Set([3])
                mesh.CreateFaceVertexIndicesAttr().Set([0, 1, 2])
                if source == "primvar":
                    name = "displayColor" if key == "color" else "displayOpacity"
                    type_name = Sdf.ValueTypeNames.Color3fArray if key == "color" else Sdf.ValueTypeNames.FloatArray
                    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(name, type_name, UsdGeom.Tokens.constant, 1).Set([value])
                    attr_path = f"/World/Mesh.primvars:{name}"
                else:
                    name = "diffuseColor" if key == "color" else "opacity"
                    type_name = Sdf.ValueTypeNames.Color3f if key == "color" else Sdf.ValueTypeNames.Float
                    material = UsdShade.Material.Define(stage, "/World/Looks/Material")
                    shader = UsdShade.Shader.Define(stage, "/World/Looks/Material/PreviewSurface")
                    shader.CreateIdAttr("UsdPreviewSurface")
                    shader.CreateInput(name, type_name).Set(value)
                    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
                    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
                    attr_path = f"/World/Looks/Material/PreviewSurface.inputs:{name}"

                with self.assertLogs("newton", level="WARNING") as caught:
                    material_props = resolve_material_properties_for_prim(mesh.GetPrim())

                self.assertIn(f"{attr_path}: {message}", "\n".join(caught.output))
                if expected is None:
                    self.assertIsNone(material_props[key])
                else:
                    np.testing.assert_allclose(material_props[key], expected, atol=1e-6, rtol=1e-6)

    @requires("pxr.Usd")
    def test_uniform_display_primvars_resolve_per_face(self):
        """Resolve uniform display primvars per face, clamping or dropping invalid values."""
        from pxr import Sdf, Usd, UsdGeom, UsdShade, Vt

        from newton._src.usd.utils import resolve_material_properties_for_prim  # noqa: PLC0415

        srgb = color_linear_to_srgb
        uniform, vertex = UsdGeom.Tokens.uniform, UsdGeom.Tokens.vertex
        color_path = "/World/Mesh.primvars:displayColor"
        opacity_path = "/World/Mesh.primvars:displayOpacity"
        nan = float("nan")
        two_colors = [(0.2, 0.4, 0.6), (0.6, 0.4, 0.2)]
        # (name, interpolation, displayColor, displayOpacity, bind, color, opacity, expected logs)
        cases = (
            ("per_face", uniform, two_colors, [0.25, 0.75], False,
             [srgb((0.2, 0.4, 0.6)), srgb((0.6, 0.4, 0.2))], [0.25, 0.75], ()),
            ("out_of_range", uniform, [(1.5, 0.4, 0.6), (0.6, 0.4, 0.2)], [0.25, 1.5], False,
             [srgb((1.0, 0.4, 0.6)), srgb((0.6, 0.4, 0.2))], [0.25, 1.0],
             (f"{color_path}: clamping 1 of 2 imported face colors to [0, 1].",
              f"{opacity_path}: clamping 1 of 2 imported face opacities to [0, 1].")),
            ("non_finite", uniform, [(nan, 0.4, 0.6), (0.6, 0.4, 0.2)], [0.25, 0.75], False,
             [(nan, nan, nan), srgb((0.6, 0.4, 0.2))], [0.25, 0.75],
             (f"{color_path}: ignoring imported face colors: 1 of 2 are non-finite; those faces use the default.",)),
            ("all_non_finite", uniform, [(nan, 0.4, 0.6), (nan, 0.4, 0.2)], [0.25, 0.75], False,
             None, [0.25, 0.75], (f"{color_path}: ignoring imported face colors: all 2 are non-finite.",)),
            # Both indexed to one value: the fallbacks are the flattened first values, not the first authored ones.
            ("single_value", uniform, two_colors, [0.25, 0.75], False, srgb((0.6, 0.4, 0.2)), 0.75,
             (f"{color_path}: uniform primvar length 1 does not match 2 faces",
              f"{opacity_path}: uniform primvar length 1 does not match 2 faces")),
            ("wrong_count", uniform, [*two_colors, (0.1, 0.1, 0.1)], [0.25, 0.75, 0.5], False,
             srgb((0.2, 0.4, 0.6)), 0.25,
             (f"{color_path}: uniform primvar length 3 does not match 2 faces",
              f"{opacity_path}: uniform primvar length 3 does not match 2 faces")),
            ("vertex_stays_scalar", vertex, [*two_colors, *two_colors], [0.25, 0.75, 0.25, 0.75], False,
             srgb((0.2, 0.4, 0.6)), 0.25, (f"{opacity_path}: opacity data contains 4 values",)),
            ("material_color_wins", uniform, two_colors, [0.25, 0.75], True,
             srgb((0.8, 0.2, 0.1)), [0.25, 0.75], ()),
        )  # fmt: skip
        for name, interpolation, colors, opacities, bind, expected_color, expected_opacity, messages in cases:
            with self.subTest(name=name):
                stage = Usd.Stage.CreateInMemory()
                mesh = UsdGeom.Mesh.Define(stage, "/World/Mesh")
                mesh.CreatePointsAttr().Set([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0)])
                mesh.CreateFaceVertexCountsAttr().Set([3, 3])
                mesh.CreateFaceVertexIndicesAttr().Set([0, 1, 2, 0, 2, 3])
                primvars = UsdGeom.PrimvarsAPI(mesh)
                color = primvars.CreatePrimvar("displayColor", Sdf.ValueTypeNames.Color3fArray, interpolation)
                color.Set(colors)
                opacity = primvars.CreatePrimvar("displayOpacity", Sdf.ValueTypeNames.FloatArray, interpolation)
                opacity.Set(opacities)
                if name == "single_value":
                    color.SetIndices(Vt.IntArray([1]))
                    opacity.SetIndices(Vt.IntArray([1]))
                if bind:
                    material = UsdShade.Material.Define(stage, "/World/Looks/Material")
                    shader = UsdShade.Shader.Define(stage, "/World/Looks/Material/PreviewSurface")
                    shader.CreateIdAttr("UsdPreviewSurface")
                    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set((0.8, 0.2, 0.1))
                    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
                    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)

                if not messages:
                    with self.assertNoLogs("newton", level="WARNING"):
                        props = resolve_material_properties_for_prim(mesh.GetPrim(), face_count=2)
                else:
                    with self.assertLogs("newton", level="WARNING") as caught:
                        props = resolve_material_properties_for_prim(mesh.GetPrim(), face_count=2)
                    self.assertEqual(len(caught.output), len(messages), caught.output)
                    for message in messages:
                        self.assertIn(message, "\n".join(caught.output))

                if expected_color is None:
                    self.assertIsNone(props["color"])
                else:
                    np.testing.assert_allclose(props["color"], expected_color, atol=1e-6, rtol=1e-6)
                np.testing.assert_allclose(props["opacity"], expected_opacity, atol=1e-6, rtol=1e-6)

    @requires("pxr.Usd")
    def test_ancestor_binding_overrides_unapplied_mesh_binding(self):
        """An ancestor bind with strongerThanDescendants wins over a mesh's own binding.

        Many assets author ``material:binding`` on meshes without applying MaterialBindingAPI;
        resolution must still honor a stronger ancestor override (e.g. domain-randomization
        material rebinding on the asset root).
        """
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

        stage = Usd.Stage.CreateInMemory()
        root = UsdGeom.Xform.Define(stage, "/World/Visuals")
        mesh = UsdGeom.Mesh.Define(stage, "/World/Visuals/Mesh")
        mesh.GetPointsAttr().Set([Gf.Vec3f(0, 0, 0), Gf.Vec3f(1, 0, 0), Gf.Vec3f(0, 1, 0)])
        mesh.GetFaceVertexCountsAttr().Set([3])
        mesh.GetFaceVertexIndicesAttr().Set([0, 1, 2])

        def define_material(path: str, color: tuple[float, float, float]) -> UsdShade.Material:
            material = UsdShade.Material.Define(stage, path)
            shader = UsdShade.Shader.Define(stage, f"{path}/PreviewSurface")
            shader.CreateIdAttr("UsdPreviewSurface")
            shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
            material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
            return material

        original = define_material("/World/Looks/Original", (1.0, 0.0, 0.0))
        override = define_material("/World/Looks/Override", (0.0, 1.0, 0.0))

        # mesh's own binding: a bare relationship, MaterialBindingAPI deliberately NOT applied
        mesh.GetPrim().CreateRelationship("material:binding").SetTargets([original.GetPrim().GetPath()])
        # ancestor override with descendant-winning strength
        ancestor_binding = UsdShade.MaterialBindingAPI.Apply(root.GetPrim())
        ancestor_binding.Bind(override, bindingStrength=UsdShade.Tokens.strongerThanDescendants)

        from newton._src.usd.utils import resolve_material_properties_for_prim  # noqa: PLC0415

        material_props = resolve_material_properties_for_prim(mesh.GetPrim())

        np.testing.assert_allclose(
            material_props["color"],
            newton.utils.color_linear_to_srgb((0.0, 1.0, 0.0)),
            atol=1e-6,
        )

    @requires("pxr.Usd")
    def test_ancestor_binding_overrides_applied_mesh_binding_across_depth(self):
        """A grandparent strongerThanDescendants bind wins over a mesh's properly applied binding."""
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

        stage = Usd.Stage.CreateInMemory()
        grandparent = UsdGeom.Xform.Define(stage, "/World/Robot")
        UsdGeom.Xform.Define(stage, "/World/Robot/link")
        mesh = UsdGeom.Mesh.Define(stage, "/World/Robot/link/Mesh")
        mesh.GetPointsAttr().Set([Gf.Vec3f(0, 0, 0), Gf.Vec3f(1, 0, 0), Gf.Vec3f(0, 1, 0)])
        mesh.GetFaceVertexCountsAttr().Set([3])
        mesh.GetFaceVertexIndicesAttr().Set([0, 1, 2])

        def define_material(path: str, color: tuple[float, float, float]) -> UsdShade.Material:
            material = UsdShade.Material.Define(stage, path)
            shader = UsdShade.Shader.Define(stage, f"{path}/PreviewSurface")
            shader.CreateIdAttr("UsdPreviewSurface")
            shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
            material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
            return material

        original = define_material("/World/Looks/Original", (1.0, 0.0, 0.0))
        override = define_material("/World/Looks/Override", (0.0, 1.0, 0.0))

        # mesh's own binding: MaterialBindingAPI properly applied this time
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(original)
        # override two levels up, exercising resolution beyond the immediate parent
        UsdShade.MaterialBindingAPI.Apply(grandparent.GetPrim()).Bind(
            override, bindingStrength=UsdShade.Tokens.strongerThanDescendants
        )

        from newton._src.usd.utils import resolve_material_properties_for_prim  # noqa: PLC0415

        material_props = resolve_material_properties_for_prim(mesh.GetPrim())

        np.testing.assert_allclose(
            material_props["color"],
            newton.utils.color_linear_to_srgb((0.0, 1.0, 0.0)),
            atol=1e-6,
        )

    @requires("pxr.Usd")
    def test_collection_based_ancestor_binding_resolves(self):
        """Collection-based ancestor rebinds resolve through canonical ComputeBoundMaterial."""
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

        stage = Usd.Stage.CreateInMemory()
        root = UsdGeom.Xform.Define(stage, "/World/Robot")
        mesh = UsdGeom.Mesh.Define(stage, "/World/Robot/Mesh")
        mesh.GetPointsAttr().Set([Gf.Vec3f(0, 0, 0), Gf.Vec3f(1, 0, 0), Gf.Vec3f(0, 1, 0)])
        mesh.GetFaceVertexCountsAttr().Set([3])
        mesh.GetFaceVertexIndicesAttr().Set([0, 1, 2])

        material = UsdShade.Material.Define(stage, "/World/Looks/CollectionBound")
        shader = UsdShade.Shader.Define(stage, "/World/Looks/CollectionBound/PreviewSurface")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.0, 0.0, 1.0))
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")

        collection = Usd.CollectionAPI.Apply(root.GetPrim(), "blueParts")
        collection.CreateIncludesRel().AddTarget(mesh.GetPrim().GetPath())
        UsdShade.MaterialBindingAPI.Apply(root.GetPrim()).Bind(
            collection, material, "blueParts", bindingStrength=UsdShade.Tokens.strongerThanDescendants
        )

        from newton._src.usd.utils import resolve_material_properties_for_prim  # noqa: PLC0415

        material_props = resolve_material_properties_for_prim(mesh.GetPrim())

        np.testing.assert_allclose(
            material_props["color"],
            newton.utils.color_linear_to_srgb((0.0, 0.0, 1.0)),
            atol=1e-6,
        )

    @requires("pxr.Usd")
    def test_preview_surface_color_space_api_display_color_is_not_converted(self):
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

        stage = Usd.Stage.CreateInMemory()
        mesh = UsdGeom.Mesh.Define(stage, "/World/Mesh")
        mesh.GetPointsAttr().Set(
            [
                Gf.Vec3f(0.0, 0.0, 0.0),
                Gf.Vec3f(1.0, 0.0, 0.0),
                Gf.Vec3f(0.0, 1.0, 0.0),
            ]
        )
        mesh.GetFaceVertexCountsAttr().Set([3])
        mesh.GetFaceVertexIndicesAttr().Set([0, 1, 2])

        material = UsdShade.Material.Define(stage, "/World/Looks/Material")
        shader = UsdShade.Shader.Define(stage, "/World/Looks/Material/PreviewSurface")
        shader.CreateIdAttr("UsdPreviewSurface")
        display_color = (0.25, 0.5, 0.75)
        color_input = shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f)
        color_input.Set(Gf.Vec3f(*display_color))
        Usd.ColorSpaceAPI.Apply(shader.GetPrim()).CreateColorSpaceNameAttr().Set("srgb_rec709_scene")
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI(mesh).Bind(material)

        from newton._src.usd.utils import resolve_material_properties_for_prim  # noqa: PLC0415

        self.assertEqual(
            Usd.ColorSpaceAPI.ComputeColorSpaceName(color_input.GetAttr(), None),
            "srgb_rec709_scene",
        )

        material_props = resolve_material_properties_for_prim(mesh.GetPrim())

        np.testing.assert_allclose(
            material_props["color"],
            display_color,
            atol=1e-6,
        )

    @staticmethod
    def _define_material_mesh(stage, name: str, color_space: str, *, texture_asset: str | None = None):
        """Define a mesh bound to a preview surface whose color or texture file is tagged with ``color_space``."""
        from pxr import Gf, Sdf, UsdGeom, UsdShade

        mesh = UsdGeom.Mesh.Define(stage, f"/World/{name}")
        mesh.GetPointsAttr().Set([Gf.Vec3f(0.0, 0.0, 0.0), Gf.Vec3f(1.0, 0.0, 0.0), Gf.Vec3f(0.0, 1.0, 0.0)])
        mesh.GetFaceVertexCountsAttr().Set([3])
        mesh.GetFaceVertexIndicesAttr().Set([0, 1, 2])

        material = UsdShade.Material.Define(stage, f"/World/Looks/{name}")
        shader = UsdShade.Shader.Define(stage, f"/World/Looks/{name}/PreviewSurface")
        shader.CreateIdAttr("UsdPreviewSurface")
        color_input = shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f)
        if texture_asset is None:
            color_input.Set(Gf.Vec3f(0.25, 0.5, 0.75))
            color_input.GetAttr().SetColorSpace(color_space)
        else:
            texture = UsdShade.Shader.Define(stage, f"/World/Looks/{name}/Albedo")
            texture.CreateIdAttr("UsdUVTexture")
            file_input = texture.CreateInput("file", Sdf.ValueTypeNames.Asset)
            file_input.Set(Sdf.AssetPath(texture_asset))
            file_input.GetAttr().SetColorSpace(color_space)
            color_input.ConnectToSource(texture.ConnectableAPI(), "rgb")
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
        return mesh.GetPrim()

    @requires("pxr.Usd", "PIL")
    def test_acescg_color_and_texture_are_converted_from_linear(self):
        """Treat ``acescg`` scalar colors and textures as linear and convert them to display/sRGB."""
        from PIL import Image
        from pxr import Usd

        from newton._src.usd.utils import resolve_material_properties_for_prim  # noqa: PLC0415

        stage = Usd.Stage.CreateInMemory()
        for token in ("acescg", "ACEScg"):
            with self.subTest(token=token):
                prim = self._define_material_mesh(stage, f"Color_{token}", token)
                with self.assertLogs("newton._src.usd.utils", level="WARNING"):
                    material_props = resolve_material_properties_for_prim(prim)
                np.testing.assert_allclose(material_props["color"], color_linear_to_srgb((0.25, 0.5, 0.75)), atol=1e-6)

        source_rgba = np.array([[[64, 128, 255, 200]]], dtype=np.uint8)
        with tempfile.TemporaryDirectory() as tmpdir:
            texture_path = os.path.join(tmpdir, "acescg.png")
            Image.fromarray(source_rgba).save(texture_path)
            prim = self._define_material_mesh(stage, "Texture", "acescg", texture_asset=texture_path)
            with self.assertLogs("newton._src.usd.utils", level="WARNING"):
                mesh = usd.get_mesh(prim)

        self.assertIsInstance(mesh.texture, np.ndarray)
        expected_rgb = np.round(np.asarray(color_linear_to_srgb(source_rgba[0, 0, :3] / 255.0)) * 255.0)
        np.testing.assert_array_equal(np.asarray(mesh.texture)[0, 0, :3], expected_rgb.astype(np.uint8))

    @requires("pxr.Usd", "PIL")
    def test_non_rec709_color_spaces_warn_for_colors_textures_and_gaussians(self):
        """Log the same warning for scalar colors, textures and Gaussians in spaces Newton does not convert."""
        from PIL import Image
        from pxr import Sdf, Usd

        from newton._src.usd.utils import resolve_material_properties_for_prim  # noqa: PLC0415

        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        texture_path = os.path.join(tmpdir.name, "texture.png")
        Image.fromarray(np.zeros((1, 1, 4), dtype=np.uint8)).save(texture_path)

        stage = Usd.Stage.CreateInMemory()
        for token in ("lin_ap1_scene", "srgb_ap1_scene"):
            color_prim = self._define_material_mesh(stage, f"Color_{token}", token)
            texture_prim = self._define_material_mesh(stage, f"Texture_{token}", token, texture_asset=texture_path)
            gaussian_prim = stage.DefinePrim(f"/World/Gaussian_{token}", "ParticleField3DGaussianSplat")
            gaussian_prim.CreateAttribute("positions", Sdf.ValueTypeNames.Point3fArray).Set([(0.0, 0.0, 0.0)])
            sh = gaussian_prim.CreateAttribute(
                "radiance:sphericalHarmonicsCoefficients", Sdf.ValueTypeNames.Float3Array
            )
            sh.Set([(0.0, 0.0, 0.0)])
            sh.SetColorSpace(token)

            for what, load in (
                ("Color", lambda prim=color_prim: resolve_material_properties_for_prim(prim)),
                ("Color texture", lambda prim=texture_prim: usd.get_mesh(prim)),
                ("Gaussian SH radiance", lambda prim=gaussian_prim: newton.Gaussian.create_from_usd(prim)),
            ):
                with self.subTest(token=token, what=what):
                    with self.assertLogs("newton._src.usd.utils", level="WARNING") as logs:
                        load()
                    self.assertEqual(len(logs.output), 1)
                    self.assertIn(f"{what} of ", logs.output[0])
                    self.assertIn(f"unsupported color space '{token}'", logs.output[0])

        prim = self._define_material_mesh(stage, "Supported", "lin_rec709_scene")
        with self.assertNoLogs("newton._src.usd.utils", level="WARNING"):
            resolve_material_properties_for_prim(prim)
        # Omniverse assets tag texture files with ``auto``, which means untagged.
        prim = self._define_material_mesh(stage, "Auto", "auto", texture_asset=texture_path)
        with self.assertNoLogs("newton._src.usd.utils", level="WARNING"):
            self.assertEqual(usd.get_mesh(prim).texture, texture_path)


def test_converted_mjc_equality_weld_closes_its_loop_in_steel(test, device):
    """Hold a USD weld's own frames together in SolverSteel through the loop joint converted from it."""
    steps = 300
    for target in ("body", "site", "rotated site"):
        with test.subTest(target=target):
            stage, frame0, frame1 = TestImportSampleAssetsParsing._authored_weld_stage(target, closed_loop=True)
            builder = newton.ModelBuilder()
            SolverMuJoCo.register_custom_attributes(builder)
            with test.assertWarnsRegex(newton.NewtonWarning, "another joint already connects"):
                builder.add_usd(stage, load_sites=False, schema_resolvers=[usd.SchemaResolverMjc()])
            model = builder.finalize(device=device)
            solver = newton.solvers.SolverSteel(model)
            test.assertEqual(solver._connect_count, 1)
            state_0, state_1, control = model.state(), model.state(), model.control()
            n = model.body_count
            history = wp.empty(steps * n, dtype=wp.transform, device=device)
            for i in range(steps):
                solver.step(state_0, state_1, control, None, 1.0e-3)
                state_0, state_1 = state_1, state_0
                wp.copy(history, state_0.body_q, dest_offset=i * n, count=n)
            body_q = history.numpy().reshape(steps, n, 7).astype(np.float64)
            gap, angle = 0.0, 0.0
            for q in body_q:
                w0 = wp.transform(wp.vec3(*q[0, :3]), wp.quat(*q[0, 3:])) * frame0
                w1 = wp.transform(wp.vec3(*q[1, :3]), wp.quat(*q[1, 3:])) * frame1
                gap = max(gap, float(wp.length(wp.transform_get_translation(w0) - wp.transform_get_translation(w1))))
                rel = wp.quat_inverse(wp.transform_get_rotation(w0)) * wp.transform_get_rotation(w1)
                angle = max(angle, 2.0 * math.asin(min(1.0, float(wp.length(wp.vec3(rel[0], rel[1], rel[2]))))))
            # The loop swings under gravity, and the weld's frames stay together throughout.
            test.assertGreater(np.linalg.norm(body_q[-1, 1, :3] - model.body_q.numpy()[1, :3]), 0.1)
            test.assertLess(gap, 1.0e-5)
            test.assertLess(math.degrees(angle), 1.0e-3)


add_function_test(
    TestImportSampleAssetsParsing,
    "test_converted_mjc_equality_weld_closes_its_loop_in_steel",
    test_converted_mjc_equality_weld_closes_its_loop_in_steel,
    devices=get_cuda_test_devices(),
    requires=("pxr.Usd",),
)


class TestUsdMjcMeshInertia(unittest.TestCase):
    """USD ``mjc:inertia`` modes on ``MjcMeshCollisionAPI`` meshes match native MuJoCo."""

    # Two disjoint tetrahedra: legacy, exact, convex, and shell all produce distinct mass properties.
    VERTICES = np.concatenate(
        (
            np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
            np.array([[3.0, 0.5, 0.0], [4.0, 0.5, 0.0], [3.0, 1.5, 0.0], [3.0, 0.5, 1.0]]),
        )
    )
    FACES = (
        np.concatenate((np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]),) * 2) + np.repeat([0, 4], 4)[:, None]
    )

    @staticmethod
    def _build_usd_mesh_stage(
        vertices: np.ndarray,
        faces: np.ndarray | None,
        *,
        apply_mjc_api: bool = True,
        inertia_mode: str | None = None,
        approximation: str | None = None,
        maxhullvert: int | None = None,
        scale: tuple[float, float, float] | None = None,
        collider_mass: float | None = None,
        collider_density: float | None = None,
        body_mass: float | None = None,
        visible: bool = False,
    ):
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdPhysics.Scene.Define(stage, "/PhysicsScene")

        body = UsdGeom.Xform.Define(stage, "/Body")
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
        if body_mass is not None:
            UsdPhysics.MassAPI.Apply(body.GetPrim()).CreateMassAttr().Set(float(body_mass))

        mesh = UsdGeom.Mesh.Define(stage, "/Body/Mesh")
        if not visible:
            mesh.CreatePurposeAttr(UsdGeom.Tokens.guide)
        mesh.CreatePointsAttr([Gf.Vec3f(*map(float, v)) for v in vertices])
        if faces is None or len(faces) == 0:
            mesh.CreateFaceVertexCountsAttr([])
            mesh.CreateFaceVertexIndicesAttr([])
        else:
            mesh.CreateFaceVertexCountsAttr([3] * len(faces))
            mesh.CreateFaceVertexIndicesAttr([int(idx) for idx in np.asarray(faces).reshape(-1)])
        if scale is not None:
            mesh.AddScaleOp().Set(Gf.Vec3f(*map(float, scale)))

        prim = mesh.GetPrim()
        UsdPhysics.CollisionAPI.Apply(prim)
        mesh_collision_api = UsdPhysics.MeshCollisionAPI.Apply(prim)
        if approximation is not None:
            mesh_collision_api.CreateApproximationAttr().Set(approximation)
        if apply_mjc_api:
            prim.AddAppliedSchema("MjcMeshCollisionAPI")
        if inertia_mode is not None:
            prim.CreateAttribute("mjc:inertia", Sdf.ValueTypeNames.Token).Set(inertia_mode)
        if maxhullvert is not None:
            prim.CreateAttribute("mjc:maxhullvert", Sdf.ValueTypeNames.Int).Set(int(maxhullvert))
        if collider_mass is not None:
            UsdPhysics.MassAPI.Apply(prim).CreateMassAttr().Set(float(collider_mass))
        if collider_density is not None:
            UsdPhysics.MassAPI.Apply(prim).CreateDensityAttr().Set(float(collider_density))
        return stage

    @staticmethod
    def _import_stage(stage, resolvers=None) -> newton.ModelBuilder:
        builder = newton.ModelBuilder()
        SolverMuJoCo.register_custom_attributes(builder)
        if resolvers is None:
            resolvers = [usd.SchemaResolverMjc(), usd.SchemaResolverNewton()]
        builder.add_usd(stage, schema_resolvers=resolvers)
        return builder

    def _assert_matches_native_mjcf(
        self,
        builder: newton.ModelBuilder,
        mjcf: str,
        *,
        body_idx: int = 0,
        mj_body_idx: int = 1,
    ) -> None:
        mujoco, _ = SolverMuJoCo.import_mujoco()
        native = mujoco.MjModel.from_xml_string(mjcf)
        rotation = np.zeros(9)
        mujoco.mju_quat2Mat(rotation, native.body_iquat[mj_body_idx])
        rotation = rotation.reshape(3, 3)
        expected_inertia = rotation @ np.diag(native.body_inertia[mj_body_idx]) @ rotation.T
        np.testing.assert_allclose(builder.body_mass[body_idx], native.body_mass[mj_body_idx], rtol=1e-5)
        np.testing.assert_allclose(builder.body_com[body_idx], native.body_ipos[mj_body_idx], atol=1e-5)
        inertia_atol = max(1e-6, 1e-6 * float(np.max(np.abs(expected_inertia))))
        np.testing.assert_allclose(
            np.array(builder.body_inertia[body_idx]).reshape(3, 3),
            expected_inertia,
            rtol=1e-5,
            atol=inertia_atol,
        )

    def _inline_mjcf(
        self,
        *,
        mesh_attributes: str = "",
        geom_attributes: str = "",
        vertices: np.ndarray | None = None,
        faces: np.ndarray | None = (),
    ) -> str:
        verts = self.VERTICES if vertices is None else vertices
        vertex_str = " ".join(map(str, verts.flat))
        if faces is None:
            face_attr = ""
        else:
            face_arr = self.FACES if isinstance(faces, tuple) else faces
            face_attr = f'face="{" ".join(map(str, face_arr.flat))}"'
        return f"""<mujoco><asset>
          <mesh name="mesh" vertex="{vertex_str}" {face_attr} {mesh_attributes}/></asset>
          <worldbody><body name="body"><freejoint/><geom type="mesh" mesh="mesh" {geom_attributes}/></body></worldbody>
        </mujoco>"""

    @requires("pxr.Usd", "scipy", *MUJOCO_MODULES)
    def test_mjc_mesh_inertia_modes_and_non_mjc_default(self):
        """MjcMeshCollisionAPI defaults match MuJoCo's decoder and support all 4 modes; plain USD meshes stay exact."""
        for mode in (None, "legacy", "exact", "convex", "shell"):
            for visible in (False, True):
                with self.subTest(mode=mode, visible=visible):
                    stage = self._build_usd_mesh_stage(self.VERTICES, self.FACES, inertia_mode=mode, visible=visible)
                    builder = self._import_stage(stage)
                    expected_mode = "exact" if mode is None else mode
                    mjcf = self._inline_mjcf(mesh_attributes=f'inertia="{expected_mode}"')
                    self._assert_matches_native_mjcf(builder, mjcf)
                    self.assertEqual(builder.shape_is_solid[0], mode != "shell")

        with self.subTest(mode="convexHull_fallback"):
            convex_stage = self._build_usd_mesh_stage(
                self.VERTICES, self.FACES, inertia_mode=None, approximation="convexHull"
            )
            convex_builder = self._import_stage(convex_stage)
            self._assert_matches_native_mjcf(convex_builder, self._inline_mjcf(mesh_attributes='inertia="convex"'))
            self.assertTrue(convex_builder.shape_is_solid[0])

        # MuJoCo's decoder also infers the mode for meshes with only NewtonMeshCollisionAPI, which is what
        # mujoco-usd-converter writes for convex inertia.
        with self.subTest(mode="convexHull_fallback_newton_mesh_collision_api"):
            newton_api_stage = self._build_usd_mesh_stage(
                self.VERTICES, self.FACES, apply_mjc_api=False, approximation="convexHull"
            )
            newton_api_stage.GetPrimAtPath("/Body/Mesh").AddAppliedSchema("NewtonMeshCollisionAPI")
            newton_api_builder = self._import_stage(newton_api_stage)
            self._assert_matches_native_mjcf(newton_api_builder, self._inline_mjcf(mesh_attributes='inertia="convex"'))
            self.assertTrue(newton_api_builder.shape_is_solid[0])

        # Ordinary USD meshes without MjcMeshCollisionAPI must keep exact inertia even with SchemaResolverMjc.
        plain_stage = self._build_usd_mesh_stage(self.VERTICES, self.FACES, apply_mjc_api=False)
        plain_builder = self._import_stage(plain_stage)
        self._assert_matches_native_mjcf(plain_builder, self._inline_mjcf(mesh_attributes='inertia="exact"'))

        # Authored mjc:shellinertia=true (with no mjc:inertia) on an MjcMeshCollisionAPI mesh must preserve
        # Newton's shell mass model and shell thickness rather than falling back to solid legacy inertia.
        from pxr import Sdf

        shell_api_stage = self._build_usd_mesh_stage(self.VERTICES[:4], self.FACES[:4])
        mesh_prim = shell_api_stage.GetPrimAtPath("/Body/Mesh")
        mesh_prim.CreateAttribute("mjc:shellinertia", Sdf.ValueTypeNames.Bool).Set(True)
        mesh_prim.ApplyAPI("NewtonMassAPI")
        mesh_prim.CreateAttribute("newton:shellThickness", Sdf.ValueTypeNames.Float).Set(0.02)
        shell_api_builder = self._import_stage(shell_api_stage)
        ref_stage = self._build_usd_mesh_stage(self.VERTICES[:4], self.FACES[:4], apply_mjc_api=False)
        ref_prim = ref_stage.GetPrimAtPath("/Body/Mesh")
        ref_prim.ApplyAPI("NewtonMassAPI")
        ref_prim.CreateAttribute("newton:massModel", Sdf.ValueTypeNames.Token).Set("shell")
        ref_prim.CreateAttribute("newton:shellThickness", Sdf.ValueTypeNames.Float).Set(0.02)
        ref_builder = self._import_stage(ref_stage)
        self.assertFalse(shell_api_builder.shape_is_solid[0])
        self.assertAlmostEqual(shell_api_builder.body_mass[0], ref_builder.body_mass[0], places=5)

    @requires("pxr.Usd", "scipy", *MUJOCO_MODULES)
    def test_mjc_mesh_inertia_scales_mass_overrides_and_point_clouds(self):
        """Apply mjc:inertia after shape scale (picking limited hulls before scale) and through MassAPI."""
        from pxr import Gf, UsdGeom
        from scipy.spatial import ConvexHull

        # 60-vertex irregular cloud where limited hull selection depends on running qhull before scale.
        index = np.arange(60)
        z = 1.0 - (2.0 * index + 1.0) / 60.0
        azimuth = index * np.pi * (3.0 - np.sqrt(5.0))
        radius = 0.7 + 0.3 * ((index * 0.618034) % 1.0)
        rho = np.sqrt(1.0 - z**2)
        cloud_vertices = (radius[:, None] * np.stack((rho * np.cos(azimuth), rho * np.sin(azimuth), z), axis=1)).astype(
            np.float32
        )
        cloud_faces = ConvexHull(cloud_vertices.astype(np.float64)).simplices

        for scale in ((0.5, 0.5, 0.5), (2.0, 0.5, 1.5), (-2.0, 0.5, 1.5)):
            scale_str = f"{scale[0]} {scale[1]} {scale[2]}"
            for mode in ("legacy", "exact", "convex", "shell"):
                with self.subTest(scale=scale, mode=mode):
                    stage = self._build_usd_mesh_stage(self.VERTICES, self.FACES, inertia_mode=mode, scale=scale)
                    builder = self._import_stage(stage)
                    self._assert_matches_native_mjcf(
                        builder,
                        self._inline_mjcf(mesh_attributes=f'inertia="{mode}" scale="{scale_str}"'),
                    )

            with self.subTest(scale=scale, limited_hull=12):
                stage = self._build_usd_mesh_stage(
                    cloud_vertices, cloud_faces, inertia_mode="convex", maxhullvert=12, scale=scale
                )
                builder = self._import_stage(stage)
                self._assert_matches_native_mjcf(
                    builder,
                    self._inline_mjcf(
                        mesh_attributes=f'inertia="convex" maxhullvert="12" scale="{scale_str}"',
                        vertices=cloud_vertices,
                        faces=cloud_faces,
                    ),
                )

        # A drawn prism with flat faceVarying normals splits its vertices; the limited hull must not see that.
        angles = np.arange(16) * 2.0 * np.pi / 16.0
        ring = np.stack((np.cos(angles), np.sin(angles)), axis=1)
        prism_vertices = np.concatenate((np.c_[ring, -np.ones(16)], np.c_[ring, np.ones(16)])).astype(np.float32)
        prism_faces = ConvexHull(prism_vertices.astype(np.float64)).simplices.copy()
        triangles = prism_vertices[prism_faces].astype(np.float64)
        normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        inward = np.einsum("fi,fi->f", normals, triangles[:, 0]) < 0.0
        prism_faces[inward] = prism_faces[inward][:, ::-1]
        normals[inward] *= -1.0
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        for visible in (False, True):
            with self.subTest(limited_hull=6, visible=visible):
                stage = self._build_usd_mesh_stage(
                    prism_vertices, prism_faces, inertia_mode="convex", maxhullvert=6, visible=visible
                )
                mesh = UsdGeom.Mesh(stage.GetPrimAtPath("/Body/Mesh"))
                mesh.CreateNormalsAttr([Gf.Vec3f(*map(float, n)) for n in np.repeat(normals, 3, axis=0)])
                mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
                builder = self._import_stage(stage)
                self._assert_matches_native_mjcf(
                    builder,
                    self._inline_mjcf(
                        mesh_attributes='inertia="convex" maxhullvert="6"', vertices=prism_vertices, faces=prism_faces
                    ),
                )

        # Collider MassAPI mass and density overrides on legacy and shell modes.
        for mode in ("legacy", "shell"):
            with self.subTest(mode=mode, override="collider_mass"):
                stage = self._build_usd_mesh_stage(
                    self.VERTICES, self.FACES, inertia_mode=mode, scale=(2.0, 0.5, 1.5), collider_mass=3.0
                )
                builder = self._import_stage(stage)
                self._assert_matches_native_mjcf(
                    builder,
                    self._inline_mjcf(
                        mesh_attributes=f'inertia="{mode}" scale="2.0 0.5 1.5"', geom_attributes='mass="3.0"'
                    ),
                )
            with self.subTest(mode=mode, override="collider_density"):
                stage = self._build_usd_mesh_stage(
                    self.VERTICES, self.FACES, inertia_mode=mode, scale=(2.0, 0.5, 1.5), collider_density=500.0
                )
                builder = self._import_stage(stage)
                self._assert_matches_native_mjcf(
                    builder,
                    self._inline_mjcf(
                        mesh_attributes=f'inertia="{mode}" scale="2.0 0.5 1.5"', geom_attributes='density="500.0"'
                    ),
                )
            with self.subTest(mode=mode, override="body_mass"):
                stage = self._build_usd_mesh_stage(
                    self.VERTICES, self.FACES, inertia_mode=mode, scale=(2.0, 0.5, 1.5), body_mass=5.0
                )
                builder = self._import_stage(stage)
                self._assert_matches_native_mjcf(
                    builder,
                    self._inline_mjcf(
                        mesh_attributes=f'inertia="{mode}" scale="2.0 0.5 1.5"', geom_attributes='mass="5.0"'
                    ),
                )

        # 0-face point-cloud USD mesh builds hull faces via MuJoCo's hull rules.
        for mode, hullvert in (("legacy", None), ("shell", None), ("convex", 12)):
            with self.subTest(point_cloud_mode=mode, hullvert=hullvert):
                stage = self._build_usd_mesh_stage(
                    cloud_vertices,
                    None,
                    inertia_mode=mode,
                    maxhullvert=hullvert,
                    scale=(2.0, 0.5, 1.5),
                    collider_density=1.0,
                )
                builder = self._import_stage(stage)
                hull_attr = f'maxhullvert="{hullvert}"' if hullvert else ""
                self._assert_matches_native_mjcf(
                    builder,
                    self._inline_mjcf(
                        mesh_attributes=f'inertia="{mode}" {hull_attr} scale="2.0 0.5 1.5"',
                        geom_attributes='density="1.0"',
                        vertices=cloud_vertices,
                        faces=None,
                    ),
                )

    @requires("pxr.Usd", "scipy", *MUJOCO_MODULES)
    def test_mjc_mesh_inertia_with_complete_body_mass(self):
        """Keep the authored body mass properties without computing the collider hull."""
        from pxr import Gf, UsdPhysics

        from newton._src.utils import import_mjcf  # noqa: PLC0415

        stage = self._build_usd_mesh_stage(self.VERTICES, self.FACES, approximation="convexHull", body_mass=5.0)
        mass_api = UsdPhysics.MassAPI(stage.GetPrimAtPath("/Body"))
        mass_api.CreateCenterOfMassAttr().Set(Gf.Vec3f(0.25, 0.5, 0.75))
        mass_api.CreateDiagonalInertiaAttr().Set(Gf.Vec3f(2.0, 3.0, 4.0))

        with mock.patch.object(
            import_mjcf, "_mesh_mass_properties", wraps=import_mjcf._mesh_mass_properties
        ) as inertia:
            builder = self._import_stage(stage)

        self.assertAlmostEqual(builder.body_mass[0], 5.0)
        np.testing.assert_allclose(builder.body_com[0], [0.25, 0.5, 0.75])
        np.testing.assert_allclose(np.array(builder.body_inertia[0]).reshape(3, 3), np.diag([2.0, 3.0, 4.0]))
        inertia.assert_not_called()

    @requires("pxr.Usd", "scipy", *MUJOCO_MODULES)
    def test_mjc_mesh_inertia_instancing_and_cache(self):
        """Instance proxies sharing a prototype support distinct scales while caching equal scales."""
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdPhysics.Scene.Define(stage, "/PhysicsScene")

        proto = stage.CreateClassPrim("/Proto")
        mesh = UsdGeom.Mesh.Define(stage, "/Proto/Mesh")
        mesh.CreatePointsAttr([Gf.Vec3f(*map(float, v)) for v in self.VERTICES])
        mesh.CreateFaceVertexCountsAttr([3] * len(self.FACES))
        mesh.CreateFaceVertexIndicesAttr([int(idx) for idx in self.FACES.reshape(-1)])
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim())
        mesh.GetPrim().AddAppliedSchema("MjcMeshCollisionAPI")
        mesh.GetPrim().CreateAttribute("mjc:inertia", Sdf.ValueTypeNames.Token).Set("shell")

        scales = ((1.0, 1.0, 1.0), (2.0, 0.5, 1.5), (2.0, 0.5, 1.5))
        for i, s in enumerate(scales):
            body = UsdGeom.Xform.Define(stage, f"/Body{i}")
            UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
            inst = stage.DefinePrim(f"/Body{i}/Inst", "Xform")
            inst.GetReferences().AddInternalReference(proto.GetPath())
            inst.SetInstanceable(True)
            UsdGeom.Xformable(inst).AddScaleOp().Set(Gf.Vec3f(*s))

        builder = self._import_stage(stage)
        for i, s in enumerate(scales):
            self._assert_matches_native_mjcf(
                builder,
                self._inline_mjcf(mesh_attributes=f'inertia="shell" scale="{s[0]} {s[1]} {s[2]}"'),
                body_idx=i,
            )

        mesh.GetPrim().GetAttribute("mjc:inertia").Set("exact")
        exact_builder = self._import_stage(stage)
        for i, s in enumerate(scales):
            self._assert_matches_native_mjcf(
                exact_builder,
                self._inline_mjcf(mesh_attributes=f'inertia="exact" scale="{s[0]} {s[1]} {s[2]}"'),
                body_idx=i,
            )

    @requires("pxr.Usd", "scipy", *MUJOCO_MODULES)
    def test_mjc_mesh_inertia_warnings_and_validation(self):
        """Reject unknown modes, warn on zero-volume meshes, and warn on inconsistent exact orientation."""
        bad_stage = self._build_usd_mesh_stage(self.VERTICES, self.FACES, inertia_mode="solid")
        with self.assertRaisesRegex(ValueError, "unsupported mjc:inertia 'solid'"):
            self._import_stage(bad_stage)

        # Flat square away from origin: legacy and convex warn and add no mass; shell matches MuJoCo.
        square = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0]])
        triangles = np.array([[0, 1, 2], [0, 2, 3]])
        for mode in ("legacy", "convex"):
            for collider_density in (None, 500.0):
                with self.subTest(mode=mode, collider_density=collider_density):
                    stage = self._build_usd_mesh_stage(
                        square, triangles, inertia_mode=mode, collider_density=collider_density
                    )
                    with self.assertLogs("newton", level="WARNING") as logs:
                        builder = self._import_stage(stage)
                    self.assertIn("adds no mass", "\n".join(logs.output))
                    self.assertEqual(builder.body_mass[0], 0.0)

        shell_stage = self._build_usd_mesh_stage(square, triangles, inertia_mode="shell")
        shell_builder = self._import_stage(shell_stage)
        self._assert_matches_native_mjcf(
            shell_builder,
            self._inline_mjcf(
                mesh_attributes='inertia="shell"',
                geom_attributes='contype="0" conaffinity="0"',
                vertices=square,
                faces=triangles,
            ),
        )

        # Inconsistent orientation warns on exact, stays silent on legacy.
        flipped = self.FACES[:4].copy()
        flipped[3] = flipped[3][::-1]
        exact_stage = self._build_usd_mesh_stage(self.VERTICES[:4], flipped, inertia_mode="exact")
        with self.assertLogs("newton", level="WARNING") as logs:
            self._import_stage(exact_stage)
        self.assertIn("inconsistent orientation", "\n".join(logs.output))

        legacy_stage = self._build_usd_mesh_stage(self.VERTICES[:4], flipped, inertia_mode="legacy")
        with self.assertNoLogs("newton", level="WARNING"):
            self._import_stage(legacy_stage)


if __name__ == "__main__":
    unittest.main(verbosity=2, failfast=False)
