# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import math
import os
import unittest
import warnings

import numpy as np
import warp as wp

import newton
import newton.examples
from newton import JointType
from newton._src.solvers.mujoco.equality import _add_equality_constraint
from newton._src.usd.utils import get_transform
from newton._src.utils.import_usd import _is_uniform_scale
from newton.solvers import SolverMuJoCo
from newton.tests._usd_import_test_utils import _expect_jointless_articulation_warning
from newton.tests.unittest_utils import MUJOCO_MODULES, assert_np_equal, requires
from newton.usd import SchemaResolverPhysx


class TestImportUsdArticulation(unittest.TestCase):
    @requires("pxr.Usd")
    def test_import_usd_raises_on_stage_errors(self):
        """Reject a USD stage with composition errors."""
        from pxr import Usd

        usd_text = """#usda 1.0
def Xform "Root" (
    references = @does_not_exist.usda@
)
{
}
"""
        stage = Usd.Stage.CreateInMemory()
        stage.GetRootLayer().ImportFromString(usd_text)

        builder = newton.ModelBuilder()
        with self.assertRaises(RuntimeError) as exc_info:
            builder.add_usd(stage)

        self.assertIn("composition errors", str(exc_info.exception))

    @requires("pxr.Usd")
    def test_import_articulation(self):
        """Import the ant articulation with its bodies, joints, shapes, and path maps."""
        builder = newton.ModelBuilder()

        results = builder.add_usd(
            os.path.join(os.path.dirname(__file__), "assets", "ant.usda"),
            collapse_fixed_joints=True,
        )
        self.assertEqual(builder.body_count, 9)
        self.assertEqual(builder.shape_count, 26)
        self.assertEqual(len(builder.shape_label), len(set(builder.shape_label)))
        self.assertEqual(len(builder.body_label), len(set(builder.body_label)))
        self.assertEqual(len(builder.joint_label), len(set(builder.joint_label)))
        # 8 joints + 1 free joint for the root body
        self.assertEqual(builder.joint_count, 9)
        self.assertEqual(builder.joint_dof_count, 14)
        self.assertEqual(builder.joint_coord_count, 15)
        self.assertEqual(builder.joint_type, [newton.JointType.FREE] + [newton.JointType.REVOLUTE] * 8)
        self.assertEqual(len(results["path_body_map"]), 9)
        self.assertEqual(len(results["path_shape_map"]), 26)

        collision_shapes = [
            i for i in range(builder.shape_count) if builder.shape_flags[i] & int(newton.ShapeFlags.COLLIDE_SHAPES)
        ]
        self.assertEqual(len(collision_shapes), 13)

    @requires("pxr.Usd")
    def test_mirrored_body_transform_imports_without_warning(self):
        """Import a rigid body with a negative-determinant (mirrored) transform silently.

        The body frame takes the ``Gf.Transform`` rotation and the reflection is
        carried by a negative shape scale, which collision (winding swap), mass
        properties and the viewer already support (see ``test_negative_scaling``).
        Joint frames stay consistent; see ``test_mirrored_body_joint_frames_consistent``.
        """
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        body = UsdGeom.Xform.Define(stage, "/World/Body")
        body.AddScaleOp().Set(Gf.Vec3f(-1.0, -1.0, -1.0))
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
        UsdPhysics.ArticulationRootAPI.Apply(body.GetPrim())
        mass = UsdPhysics.MassAPI.Apply(body.GetPrim())
        mass.GetMassAttr().Set(1.0)
        mass.GetCenterOfMassAttr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        mass.GetDiagonalInertiaAttr().Set(Gf.Vec3f(1.0, 1.0, 1.0))

        joint = UsdPhysics.RevoluteJoint.Define(stage, "/World/Joint")
        joint.CreateBody1Rel().SetTargets([body.GetPath()])
        joint.CreateAxisAttr().Set("Z")

        builder = newton.ModelBuilder()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            builder.add_usd(stage, load_visual_shapes=False)
        self.assertEqual([str(w.message) for w in caught if "mirrored" in str(w.message)], [])

    @requires("pxr.Usd")
    def test_mirrored_body_joint_frames_consistent(self):
        """Keep joint frames on a mirrored body consistent with the imported body poses.

        The UsdPhysics parser absorbs the reflection of a negative-determinant transform
        into a negative uniform scale. ``usd.get_transform()`` must pick the same rotation,
        otherwise the importer rebases joint frames by the difference and a child link is
        rotated away from its authored pose by forward kinematics (issue #3653).
        """
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        for scale in ((-1.0, -1.0, -1.0), (-1.0, 1.0, 1.0), (1.0, -2.0, 0.5)):
            with self.subTest(scale=scale):
                stage = Usd.Stage.CreateInMemory()
                UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
                UsdPhysics.Scene.Define(stage, "/physicsScene")

                base = UsdGeom.Xform.Define(stage, "/World/Base")
                base.AddTranslateOp().Set(Gf.Vec3d(0.5, 0.0, 1.0))
                base.AddRotateXYZOp().Set(Gf.Vec3f(30.0, 20.0, 10.0))
                base.AddScaleOp().Set(Gf.Vec3f(*scale))
                UsdPhysics.ArticulationRootAPI.Apply(base.GetPrim())
                link = UsdGeom.Xform.Define(stage, "/World/Base/Link")
                link.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 1.0))
                for prim in (base.GetPrim(), link.GetPrim()):
                    UsdPhysics.RigidBodyAPI.Apply(prim)
                    mass = UsdPhysics.MassAPI.Apply(prim)
                    mass.GetMassAttr().Set(1.0)
                    mass.GetDiagonalInertiaAttr().Set(Gf.Vec3f(1.0, 1.0, 1.0))

                root = UsdPhysics.FixedJoint.Define(stage, "/World/Root")
                root.CreateBody1Rel().SetTargets([base.GetPath()])
                hinge = UsdPhysics.RevoluteJoint.Define(stage, "/World/Hinge")
                hinge.CreateBody0Rel().SetTargets([base.GetPath()])
                hinge.CreateBody1Rel().SetTargets([link.GetPath()])
                hinge.CreateAxisAttr().Set("Z")
                hinge.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0, 0.0, 1.0))
                hinge.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))

                builder = newton.ModelBuilder()
                builder.add_usd(stage, load_visual_shapes=False)

                base_id = builder.body_label.index("/World/Base")
                link_id = builder.body_label.index("/World/Base/Link")
                base_matrix = UsdGeom.XformCache().GetLocalToWorldTransform(base.GetPrim())
                base_rot = Gf.Transform(base_matrix).GetRotation().GetQuat()
                expected_rot = np.array([*base_rot.GetImaginary(), base_rot.GetReal()])
                actual_rot = np.array(builder.body_q[base_id][3:])
                self.assertAlmostEqual(abs(float(np.dot(expected_rot, actual_rot))), 1.0, places=5)

                model = builder.finalize(device="cpu")
                state = model.state()
                authored_link = state.body_q.numpy()[link_id].copy()
                newton.eval_fk(model, model.joint_q, model.joint_qd, state)
                fk_link = state.body_q.numpy()[link_id]
                np.testing.assert_allclose(fk_link[:3], authored_link[:3], atol=1e-5)
                self.assertAlmostEqual(abs(float(np.dot(fk_link[3:], authored_link[3:]))), 1.0, places=5)

    @requires("pxr.Usd")
    def test_get_transform_matches_gf_for_inherited_nonuniform_scale(self):
        """Match Gf.Transform when a rotated child inherits a nonuniform scale.

        A child rotation under a nonuniform parent scale yields a sheared world
        matrix. Negating a mirrored basis and using Warp's decompose does not
        recover the UsdPhysics rotation; ``usd.get_transform()`` must follow
        ``Gf.Transform`` so imported body poses stay consistent with joint descs.
        """
        from pxr import Gf, Usd, UsdGeom

        for scale in ((-1.0, 2.0, 0.5), (1.0, 2.0, 0.5)):
            with self.subTest(scale=scale):
                stage = Usd.Stage.CreateInMemory()
                UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
                parent = UsdGeom.Xform.Define(stage, "/World/Parent")
                parent.AddScaleOp().Set(Gf.Vec3f(*scale))
                child = UsdGeom.Xform.Define(stage, "/World/Parent/Child")
                child.AddTranslateOp().Set(Gf.Vec3d(0.5, 0.0, 1.0))
                child.AddRotateXYZOp().Set(Gf.Vec3f(30.0, 20.0, 10.0))

                cache = UsdGeom.XformCache()
                world = cache.GetLocalToWorldTransform(child.GetPrim())
                expected = Gf.Transform(world)
                expected_rot = expected.GetRotation().GetQuat()
                expected_q = np.array([*expected_rot.GetImaginary(), expected_rot.GetReal()])
                expected_p = np.array(expected.GetTranslation(), dtype=np.float64)

                actual = np.array(get_transform(child.GetPrim(), local=False, xform_cache=cache))
                np.testing.assert_allclose(actual[:3], expected_p, atol=1e-6)
                self.assertAlmostEqual(abs(float(np.dot(actual[3:], expected_q))), 1.0, places=6)

    @requires("pxr.Usd")
    def test_imported_body_matches_gf_under_inherited_nonuniform_scale(self):
        """Import a rotated body under a nonuniform parent scale with Gf.Transform's rotation."""
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        for scale in ((-1.0, 2.0, 0.5), (1.0, 2.0, 0.5)):
            with self.subTest(scale=scale):
                stage = Usd.Stage.CreateInMemory()
                UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
                UsdPhysics.Scene.Define(stage, "/physicsScene")

                parent = UsdGeom.Xform.Define(stage, "/World/Parent")
                parent.AddScaleOp().Set(Gf.Vec3f(*scale))
                body = UsdGeom.Xform.Define(stage, "/World/Parent/Body")
                body.AddTranslateOp().Set(Gf.Vec3d(0.5, 0.0, 1.0))
                body.AddRotateXYZOp().Set(Gf.Vec3f(30.0, 20.0, 10.0))
                UsdPhysics.ArticulationRootAPI.Apply(body.GetPrim())
                UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
                mass = UsdPhysics.MassAPI.Apply(body.GetPrim())
                mass.GetMassAttr().Set(1.0)
                mass.GetDiagonalInertiaAttr().Set(Gf.Vec3f(1.0, 1.0, 1.0))

                root = UsdPhysics.FixedJoint.Define(stage, "/World/Root")
                root.CreateBody1Rel().SetTargets([body.GetPath()])

                builder = newton.ModelBuilder()
                builder.add_usd(stage, load_visual_shapes=False)

                body_id = builder.body_label.index("/World/Parent/Body")
                world = UsdGeom.XformCache().GetLocalToWorldTransform(body.GetPrim())
                expected_rot = Gf.Transform(world).GetRotation().GetQuat()
                expected_q = np.array([*expected_rot.GetImaginary(), expected_rot.GetReal()])
                actual_q = np.array(builder.body_q[body_id][3:])
                self.assertAlmostEqual(abs(float(np.dot(expected_q, actual_q))), 1.0, places=5)

    @requires("pxr.Usd")
    def test_import_body_newton_armature_ignored(self):
        """Ignore body-level newton:armature without warnings or changes to inertia.

        Body-level armature was removed; joint-level armature remains supported.
        """
        from pxr import Sdf, Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        body = UsdGeom.Xform.Define(stage, "/World/Body")
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
        body.GetPrim().CreateAttribute("newton:armature", Sdf.ValueTypeNames.Float, True).Set(0.125)

        collider = UsdGeom.Cube.Define(stage, "/World/Body/Collision")
        UsdPhysics.CollisionAPI.Apply(collider.GetPrim())

        builder = newton.ModelBuilder()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            builder.add_usd(stage)

        self.assertFalse(
            any("newton:armature" in str(w.message) for w in caught if issubclass(w.category, DeprecationWarning)),
            "body newton:armature should be ignored silently",
        )

        # Authored armature is ignored: inertia is shape-only (default cube:
        # half-extents (1,1,1), density 1000 → mass 8000, diagonal = 16000/3).
        inertia = builder.body_inertia[0]
        expected_diag = 16000.0 / 3.0
        for j in range(3):
            self.assertAlmostEqual(float(inertia[j, j]), expected_diag, places=2)

    @requires("pxr.Usd")
    def test_import_non_articulated_joints(self):
        """Import a rootless four-bar mechanism without creating an articulation."""
        builder = newton.ModelBuilder()

        asset_path = newton.examples.get_asset("boxes_fourbar.usda")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            builder.add_usd(asset_path)
        self.assertFalse(any("articulation" in str(item.message).lower() for item in caught))

        self.assertEqual(builder.body_count, 4)
        self.assertEqual(builder.joint_type.count(newton.JointType.REVOLUTE), 4)
        self.assertEqual(builder.joint_type.count(newton.JointType.FREE), 0)
        self.assertTrue(all(art_id == -1 for art_id in builder.joint_articulation))

        # Non-root orphan joints still require opting out of articulation validation.
        model = builder.finalize(skip_validation_joints=True)
        self.assertEqual(model.body_count, 4)
        self.assertEqual(model.joint_type.list().count(newton.JointType.REVOLUTE), 4)
        self.assertEqual(model.joint_type.list().count(newton.JointType.FREE), 0)
        self.assertTrue(all(art_id == -1 for art_id in model.joint_articulation.numpy()))

    @requires("pxr.Usd")
    def test_multiple_world_facing_joints_keep_import_placement(self):
        """Keep every world-facing joint at its imported pose through forward kinematics."""
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        support = UsdGeom.Xform.Define(stage, "/Support")
        support.AddTranslateOp().Set(Gf.Vec3d(3.0, -2.0, 1.0))
        support.AddRotateZOp().Set(32.0)
        UsdPhysics.ArticulationRootAPI.Apply(support.GetPrim())

        local_positions = {"Left": (0.5, 0.0, 0.0), "Right": (-0.5, 0.0, 0.0), "Tip": (0.5, 0.0, 0.5)}
        for name, position in local_positions.items():
            body = UsdGeom.Xform.Define(stage, f"/Support/{name}")
            body.AddTranslateOp().Set(Gf.Vec3d(*position))
            UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
            mass = UsdPhysics.MassAPI.Apply(body.GetPrim())
            mass.CreateMassAttr(1.0)
            mass.CreateDiagonalInertiaAttr(Gf.Vec3f(0.1))

        for name, parent, child, position in (
            ("LeftJoint", "/Support", "/Support/Left", (0.5, 0.0, 0.0)),
            ("RightJoint", "/Support", "/Support/Right", (-0.5, 0.0, 0.0)),
            ("TipJoint", "/Support/Left", "/Support/Tip", (0.0, 0.0, 0.5)),
        ):
            joint = UsdPhysics.RevoluteJoint.Define(stage, f"/Support/{name}")
            joint.CreateBody0Rel().SetTargets([parent])
            joint.CreateBody1Rel().SetTargets([child])
            joint.CreateLocalPos0Attr().Set(Gf.Vec3f(*position))
            joint.CreateAxisAttr().Set("Y")

        import_translation = Gf.Vec3d(4.0, 5.0, 6.0)
        import_rotation = Gf.Rotation(Gf.Vec3d(0.0, 1.0, 0.0), -25.0)
        support_rotation = Gf.Rotation(Gf.Vec3d(0.0, 0.0, 1.0), 32.0)
        import_xform = wp.transform(
            tuple(import_translation), wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), math.radians(-25.0))
        )
        mobility_cases = (
            ("authored", {}, JointType.REVOLUTE),
            ("fixed", {"floating": False}, JointType.FIXED),
            ("free", {"floating": True}, JointType.FREE),
            (
                "configured",
                {
                    "base_joint": {
                        "joint_type": JointType.D6,
                        "linear_axes": [newton.ModelBuilder.JointDofConfig(axis=(1.0, 0.0, 0.0))],
                    }
                },
                JointType.D6,
            ),
        )
        for override in (False, True):
            for ordered in (False, True):
                for mobility, options, expected_root_type in mobility_cases:
                    with self.subTest(override=override, ordered=ordered, mobility=mobility):
                        builder = newton.ModelBuilder()
                        result = builder.add_usd(
                            stage,
                            xform=import_xform,
                            override_root_xform=override,
                            bodies_follow_joint_ordering=ordered,
                            load_visual_shapes=False,
                            **options,
                        )
                        body_ids = {name: result["path_body_map"][f"/Support/{name}"] for name in local_positions}
                        joint_ids = {name: builder.joint_child.index(body) for name, body in body_ids.items()}
                        self.assertEqual(builder.joint_parent[joint_ids["Left"]], -1)
                        self.assertEqual(builder.joint_parent[joint_ids["Right"]], -1)
                        self.assertEqual(builder.joint_parent[joint_ids["Tip"]], body_ids["Left"])
                        self.assertEqual(builder.joint_type[joint_ids["Right"]], JointType.REVOLUTE)
                        self.assertEqual(builder.joint_type[joint_ids["Tip"]], JointType.REVOLUTE)
                        # Root mobility replacement must not alter either other joint.
                        self.assertEqual(builder.joint_type[joint_ids["Left"]], expected_root_type)

                        model = builder.finalize(device="cpu")
                        state = model.state()
                        initial = state.body_q.numpy().copy()
                        newton.eval_fk(model, model.joint_q, model.joint_qd, state)
                        fk = state.body_q.numpy().copy()
                        for name, position in local_positions.items():
                            expected_position = Gf.Vec3d(*position)
                            if not override:
                                expected_position = support_rotation.TransformDir(expected_position) + Gf.Vec3d(
                                    3.0, -2.0, 1.0
                                )
                            expected_position = import_rotation.TransformDir(expected_position) + import_translation
                            body = body_ids[name]
                            np.testing.assert_allclose(initial[body, :3], expected_position, atol=1.0e-5)
                            np.testing.assert_allclose(fk[body, :3], expected_position, atol=1.0e-5)
                            for basis in (Gf.Vec3d(1.0, 0.0, 0.0), Gf.Vec3d(0.0, 1.0, 0.0)):
                                expected_axis = support_rotation.TransformDir(basis) if not override else basis
                                expected_axis = import_rotation.TransformDir(expected_axis)
                                actual_axis = wp.quat_rotate(wp.quat(*fk[body, 3:]), wp.vec3(*basis))
                                np.testing.assert_allclose(actual_axis, expected_axis, atol=1.0e-5)

                        joint_q = model.joint_q.numpy().copy()
                        joint_q[model.joint_q_start.numpy()[joint_ids["Right"]]] += 0.4
                        newton.eval_fk(model, wp.array(joint_q, dtype=wp.float32, device="cpu"), model.joint_qd, state)
                        moved = state.body_q.numpy()
                        right = body_ids["Right"]
                        np.testing.assert_allclose(moved[right, :3], fk[right, :3], atol=1.0e-5)
                        self.assertLess(abs(float(np.dot(moved[right, 3:], fk[right, 3:]))), 0.999)
                        right_rotation = Gf.Rotation(Gf.Vec3d(0.0, 1.0, 0.0), math.degrees(0.4))
                        for basis in (Gf.Vec3d(1.0, 0.0, 0.0), Gf.Vec3d(0.0, 0.0, 1.0)):
                            expected_axis = right_rotation.TransformDir(basis)
                            if not override:
                                expected_axis = support_rotation.TransformDir(expected_axis)
                            expected_axis = import_rotation.TransformDir(expected_axis)
                            actual_axis = wp.quat_rotate(wp.quat(*moved[right, 3:]), wp.vec3(*basis))
                            np.testing.assert_allclose(actual_axis, expected_axis, atol=1.0e-5)
                        for name in ("Left", "Tip"):
                            body = body_ids[name]
                            np.testing.assert_allclose(moved[body, :3], fk[body, :3], atol=1.0e-5)
                            self.assertAlmostEqual(abs(float(np.dot(moved[body, 3:], fk[body, 3:]))), 1.0, places=5)

    @requires("pxr.Usd")
    def test_merged_world_facing_joints_keep_import_placement(self):
        """Keep both axes of merged root joints in their placed frames."""
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        support = UsdGeom.Xform.Define(stage, "/Support")
        support.AddTranslateOp().Set(Gf.Vec3d(3.0, -2.0, 1.0))
        support.AddRotateZOp().Set(32.0)
        UsdPhysics.ArticulationRootAPI.Apply(support.GetPrim())

        positions = {"Left": (0.5, 0.0, 0.0), "Right": (-0.5, 0.0, 0.0), "Tip": (0.5, 0.0, 0.5)}
        for name, position in positions.items():
            body = UsdGeom.Xform.Define(stage, f"/Support/{name}")
            body.AddTranslateOp().Set(Gf.Vec3d(*position))
            UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
            mass = UsdPhysics.MassAPI.Apply(body.GetPrim())
            mass.CreateMassAttr(1.0)
            mass.CreateDiagonalInertiaAttr(Gf.Vec3f(0.1))

        slide_frame = Gf.Rotation(Gf.Vec3d(0.0, 0.0, 1.0), 30.0)
        hinge_frame = Gf.Rotation(Gf.Vec3d(1.0, 0.0, 0.0), 50.0)
        for name in ("Left", "Right"):
            for suffix, joint_class, axis, frame in (
                ("Slide", UsdPhysics.PrismaticJoint, "X", slide_frame),
                ("Hinge", UsdPhysics.RevoluteJoint, "Y", hinge_frame),
            ):
                joint = joint_class.Define(stage, f"/Support/{name}{suffix}")
                joint.CreateBody0Rel().SetTargets([support.GetPath()])
                joint.CreateBody1Rel().SetTargets([f"/Support/{name}"])
                joint.CreateLocalPos0Attr().Set(Gf.Vec3f(*positions[name]))
                joint.CreateLocalRot0Attr().Set(Gf.Quatf(frame.GetQuat()))
                joint.CreateLocalRot1Attr().Set(Gf.Quatf(frame.GetQuat()))
                joint.CreateAxisAttr().Set(axis)

        tip_joint = UsdPhysics.RevoluteJoint.Define(stage, "/Support/TipJoint")
        tip_joint.CreateBody0Rel().SetTargets(["/Support/Left"])
        tip_joint.CreateBody1Rel().SetTargets(["/Support/Tip"])
        tip_joint.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0, 0.0, 0.5))
        tip_joint.CreateAxisAttr().Set("Y")

        import_translation = Gf.Vec3d(4.0, 5.0, 6.0)
        import_rotation = Gf.Rotation(Gf.Vec3d(0.0, 1.0, 0.0), -25.0)
        support_rotation = Gf.Rotation(Gf.Vec3d(0.0, 0.0, 1.0), 32.0)
        import_xform = wp.transform(
            tuple(import_translation), wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), math.radians(-25.0))
        )
        mobility_cases = (
            ("authored", {}, JointType.D6),
            ("fixed", {"floating": False}, JointType.FIXED),
            ("free", {"floating": True}, JointType.FREE),
            (
                "configured",
                {
                    "base_joint": {
                        "joint_type": JointType.D6,
                        "linear_axes": [newton.ModelBuilder.JointDofConfig(axis=(1.0, 0.0, 0.0))],
                    }
                },
                JointType.D6,
            ),
        )
        for override in (False, True):
            for ordered in (False, True):
                for mobility, options, expected_root_type in mobility_cases:
                    case = {"override": override, "ordered": ordered, "mobility": mobility}
                    with self.subTest(**case):
                        builder = newton.ModelBuilder()
                        with warnings.catch_warnings(record=True) as caught:
                            warnings.simplefilter("always")
                            result = builder.add_usd(
                                stage,
                                xform=import_xform,
                                override_root_xform=override,
                                bodies_follow_joint_ordering=ordered,
                                load_visual_shapes=False,
                                **options,
                            )
                        body_ids = {name: result["path_body_map"][f"/Support/{name}"] for name in positions}
                        joint_ids = {name: builder.joint_child.index(body) for name, body in body_ids.items()}
                        self.assertEqual(builder.joint_parent[joint_ids["Left"]], -1)
                        self.assertEqual(builder.joint_parent[joint_ids["Right"]], -1)
                        self.assertEqual(builder.joint_parent[joint_ids["Tip"]], body_ids["Left"])
                        self.assertEqual(builder.joint_type[joint_ids["Left"]], expected_root_type)
                        self.assertEqual(builder.joint_type[joint_ids["Right"]], JointType.D6)
                        self.assertEqual(result["path_joint_map"]["/Support/RightSlide"], joint_ids["Right"])
                        self.assertEqual(result["path_joint_map"]["/Support/RightHinge"], joint_ids["Right"])

                        model = builder.finalize(device="cpu")
                        state = model.state()
                        initial = state.body_q.numpy().copy()
                        newton.eval_fk(model, model.joint_q, model.joint_qd, state)
                        fk = state.body_q.numpy().copy()
                        for name, position in positions.items():
                            expected_position = Gf.Vec3d(*position)
                            if not override:
                                expected_position = support_rotation.TransformDir(expected_position) + Gf.Vec3d(
                                    3.0, -2.0, 1.0
                                )
                            expected_position = import_rotation.TransformDir(expected_position) + import_translation
                            body = body_ids[name]
                            np.testing.assert_allclose(initial[body, :3], expected_position, atol=1.0e-5)
                            np.testing.assert_allclose(fk[body, :3], expected_position, atol=1.0e-5)

                        with self.subTest(**case, check="anchor_warning"):
                            self.assertEqual([str(w.message) for w in caught], [])

                        for name in ("Left", "Right") if mobility == "authored" else ("Right",):
                            for motion, offset, frame, axis in (
                                ("slide", 0, slide_frame, Gf.Vec3d(1.0, 0.0, 0.0)),
                                ("hinge", 1, hinge_frame, Gf.Vec3d(0.0, 1.0, 0.0)),
                            ):
                                with self.subTest(**case, root=name, motion=motion):
                                    direction = frame.TransformDir(axis)
                                    if not override:
                                        direction = support_rotation.TransformDir(direction)
                                    direction = import_rotation.TransformDir(direction)
                                    joint_q = model.joint_q.numpy().copy()
                                    joint_q[model.joint_q_start.numpy()[joint_ids[name]] + offset] += 0.4
                                    newton.eval_fk(
                                        model,
                                        wp.array(joint_q, dtype=wp.float32, device="cpu"),
                                        model.joint_qd,
                                        state,
                                    )
                                    moved = state.body_q.numpy()
                                    body = body_ids[name]
                                    if motion == "slide":
                                        np.testing.assert_allclose(
                                            moved[body, :3], fk[body, :3] + 0.4 * np.array(direction), atol=1.0e-5
                                        )
                                        self.assertAlmostEqual(
                                            abs(float(np.dot(moved[body, 3:], fk[body, 3:]))), 1.0, places=5
                                        )
                                    else:
                                        np.testing.assert_allclose(moved[body, :3], fk[body, :3], atol=1.0e-5)
                                        rotation = Gf.Rotation(direction, math.degrees(0.4))
                                        for basis in (wp.vec3(1.0, 0.0, 0.0), wp.vec3(0.0, 0.0, 1.0)):
                                            before = wp.quat_rotate(wp.quat(*fk[body, 3:]), basis)
                                            after = wp.quat_rotate(wp.quat(*moved[body, 3:]), basis)
                                            expected = rotation.TransformDir(Gf.Vec3d(*before))
                                            np.testing.assert_allclose(after, expected, atol=1.0e-5)
                                    other = body_ids["Right" if name == "Left" else "Left"]
                                    np.testing.assert_allclose(moved[other], fk[other], atol=1.0e-5)

        # Translation alone must not turn coincident anchors into a mismatch.
        translation_only = wp.transform(tuple(import_translation), wp.quat_identity())
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            newton.ModelBuilder().add_usd(stage, xform=translation_only, load_visual_shapes=False)
        self.assertEqual([str(w.message) for w in caught], [])

        # A real discrepancy on either side must still produce the warning.
        slide = UsdPhysics.PrismaticJoint.Get(stage, "/Support/RightSlide")
        for side in ("parent", "child"):
            with self.subTest(mismatched_anchor=side):
                attr = slide.GetLocalPos0Attr() if side == "parent" else slide.GetLocalPos1Attr()
                original = attr.Get()
                attr.Set(original + Gf.Vec3f(0.125, 0.0, 0.0))
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    newton.ModelBuilder().add_usd(stage, xform=import_xform, load_visual_shapes=False)
                attr.Set(original)
                self.assertTrue(any("different anchor positions" in str(w.message) for w in caught))

        # An imported subtree may inherit an additional prim transform above its
        # articulation root. The authored sibling frames must remain relative.
        nested_stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(nested_stage, UsdGeom.Tokens.z)
        instance = UsdGeom.Xform.Define(nested_stage, "/Instance")
        instance.AddTranslateOp().Set(Gf.Vec3d(-2.0, 1.0, 0.75))
        instance.AddRotateZOp().Set(-21.0)
        nested_root = nested_stage.OverridePrim("/Instance/Support")
        nested_root.GetReferences().AddReference(stage.GetRootLayer().identifier, "/Support")
        cache = UsdGeom.XformCache()
        root_world = cache.GetLocalToWorldTransform(nested_root)
        root_rotation = Gf.Transform(root_world).GetRotation()
        placement_matrix = Gf.Matrix4d(1.0).SetRotate(import_rotation)
        placement_matrix.SetTranslateOnly(import_translation)
        for override in (False, True):
            with self.subTest(subtree=True, override=override):
                builder = newton.ModelBuilder()
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    result = builder.add_usd(
                        nested_stage,
                        root_path="/Instance/Support",
                        xform=import_xform,
                        override_root_xform=override,
                        load_visual_shapes=False,
                    )
                self.assertEqual([str(w.message) for w in caught], [])
                right = result["path_body_map"]["/Instance/Support/Right"]
                right_joint = result["path_joint_map"]["/Instance/Support/RightSlide"]
                self.assertEqual(result["path_joint_map"]["/Instance/Support/RightHinge"], right_joint)
                model = builder.finalize(device="cpu")
                state = model.state()
                newton.eval_fk(model, model.joint_q, model.joint_qd, state)
                initial = state.body_q.numpy()[right].copy()
                source_body = cache.GetLocalToWorldTransform(nested_stage.GetPrimAtPath("/Instance/Support/Right"))
                if override:
                    source_body = source_body * root_world.GetInverse()
                expected_body = Gf.Transform(source_body * placement_matrix)
                np.testing.assert_allclose(initial[:3], expected_body.GetTranslation(), atol=1.0e-5)
                for axis in (Gf.Vec3d(1.0, 0.0, 0.0), Gf.Vec3d(0.0, 1.0, 0.0)):
                    actual_axis = wp.quat_rotate(wp.quat(*initial[3:]), wp.vec3(*axis))
                    np.testing.assert_allclose(actual_axis, expected_body.GetRotation().TransformDir(axis), atol=1.0e-5)
                for motion, offset, frame, axis in (
                    ("slide", 0, slide_frame, Gf.Vec3d(1.0, 0.0, 0.0)),
                    ("hinge", 1, hinge_frame, Gf.Vec3d(0.0, 1.0, 0.0)),
                ):
                    direction = frame.TransformDir(axis)
                    if not override:
                        direction = root_rotation.TransformDir(direction)
                    direction = import_rotation.TransformDir(direction)
                    q = model.joint_q.numpy().copy()
                    q[model.joint_q_start.numpy()[right_joint] + offset] = 0.4
                    newton.eval_fk(model, wp.array(q, dtype=wp.float32, device="cpu"), model.joint_qd, state)
                    moved = state.body_q.numpy()[right]
                    if motion == "slide":
                        np.testing.assert_allclose(moved[:3], initial[:3] + 0.4 * np.array(direction), atol=1.0e-5)
                    else:
                        np.testing.assert_allclose(moved[:3], initial[:3], atol=1.0e-5)
                        hinge_rotation = Gf.Rotation(direction, math.degrees(0.4))
                        for basis in (wp.vec3(1.0, 0.0, 0.0), wp.vec3(0.0, 0.0, 1.0)):
                            before = wp.quat_rotate(wp.quat(*initial[3:]), basis)
                            after = wp.quat_rotate(wp.quat(*moved[3:]), basis)
                            np.testing.assert_allclose(
                                after, hinge_rotation.TransformDir(Gf.Vec3d(*before)), atol=1.0e-5
                            )

    @requires("pxr.Usd")
    def test_world_joint_placement_preserves_zero_and_initial_motion(self):
        """Keep world anchors fixed while placing body poses and resolving joint state."""
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

        def add_body(stage, name, pose):
            body = UsdGeom.Xform.Define(stage, f"/Root/{name}")
            body.AddTranslateOp().Set(Gf.Vec3d(*pose.p))
            body.AddOrientOp().Set(Gf.Quatf(pose.q[3], Gf.Vec3f(*pose.q[:3])))
            UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
            mass = UsdPhysics.MassAPI.Apply(body.GetPrim())
            mass.CreateMassAttr(1.0)
            mass.CreateDiagonalInertiaAttr(Gf.Vec3f(0.1))
            return body.GetPath()

        def attach(joint, body, reverse):
            (joint.CreateBody0Rel() if reverse else joint.CreateBody1Rel()).SetTargets([body])

        def assert_pose(actual, expected):
            np.testing.assert_allclose(actual[:3], expected.p, atol=1.0e-5)
            self.assertAlmostEqual(abs(float(np.dot(actual[3:], expected.q))), 1.0, places=5)

        identity = wp.transform_identity()
        placed = wp.transform((2.0, -1.0, 3.0), wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), 0.5))
        spin = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), 0.4)
        cases = (
            (JointType.PRISMATIC, ("X",), (0.4, 0.0, 0.0), identity.q),
            (JointType.REVOLUTE, ("X",), (0.0, 0.0, 0.0), spin),
            (JointType.D6, ("X", "Y"), (0.4, 0.25, 0.0), identity.q),
            (JointType.BALL, (), (0.0, 0.0, 0.0), spin),
            (JointType.DISTANCE, (), (0.4, 0.0, 0.0), spin),
        )
        for kind, axes, position, rotation in cases:
            # Exercise reversed endpoints, both distance root positions, and a
            # merged joint whose source axes are not orthogonal.
            for variant in (False, True):
                first = kind == JointType.DISTANCE and variant
                reverse = kind in (JointType.PRISMATIC, JointType.REVOLUTE, JointType.BALL) and variant
                skewed = kind == JointType.D6 and variant
                secondary_frame = Gf.Rotation(Gf.Vec3d(0.0, 0.0, 1.0), -30.0 if skewed else 0.0)
                y_offset = secondary_frame.TransformDir(Gf.Vec3d(0.0, position[1], 0.0))
                sign = -1.0 if reverse else 1.0
                for authored in (False, True):
                    stage = Usd.Stage.CreateInMemory()
                    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
                    UsdPhysics.Scene.Define(stage, "/Scene")
                    root = UsdGeom.Xform.Define(stage, "/Root")
                    UsdPhysics.ArticulationRootAPI.Apply(root.GetPrim())
                    if not first:
                        support = add_body(stage, "Support", wp.transform((0.0, 2.0, 0.0), identity.q))
                        fixed = UsdPhysics.FixedJoint.Define(stage, "/Root/A")
                        attach(fixed, support, False)
                        fixed.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0, 2.0, 0.0))

                    pose = wp.transform(tuple(Gf.Vec3d(position[0], 0.0, position[2]) + y_offset), rotation)
                    body = add_body(stage, "Moved", pose)
                    tip_local = wp.transform((0.0, 0.0, 0.5), identity.q)
                    tip = UsdPhysics.FixedJoint.Define(stage, "/Root/TipJoint")
                    tip.CreateBody0Rel().SetTargets([body])
                    tip.CreateBody1Rel().SetTargets([add_body(stage, "Tip", pose * tip_local)])
                    tip.CreateLocalPos0Attr().Set(Gf.Vec3f(*tip_local.p))

                    expected_limits = ([], [])
                    if axes:
                        angular = kind == JointType.REVOLUTE
                        joint_class = UsdPhysics.RevoluteJoint if angular else UsdPhysics.PrismaticJoint
                        initial = [sign * 0.4, 0.25][: len(axes)]
                        expected_limits = ([min(0.0, sign)] * len(axes), [max(0.0, sign)] * len(axes))
                        for i, axis in enumerate(axes):
                            joint = joint_class.Define(stage, f"/Root/B{i}")
                            attach(joint, body, reverse)
                            joint.CreateAxisAttr(axis)
                            if skewed and i == 1:
                                joint.CreateLocalRot0Attr(Gf.Quatf(secondary_frame.GetQuat()))
                                joint.CreateLocalRot1Attr(Gf.Quatf(secondary_frame.GetQuat()))
                            scale = 180.0 / math.pi if angular else 1.0
                            joint.CreateLowerLimitAttr(expected_limits[0][i] * scale)
                            joint.CreateUpperLimitAttr(expected_limits[1][i] * scale)
                            state = "angular" if angular else "linear"
                            UsdPhysics.DriveAPI.Apply(joint.GetPrim(), state).CreateStiffnessAttr(10.0)
                            if authored and i == 0:
                                # Authored zero wins over the offset in the body pose.
                                joint.GetPrim().CreateAttribute(
                                    f"state:{state}:physics:position", Sdf.ValueTypeNames.Float, custom=True
                                ).Set(0.0)
                                initial[0] = 0.0
                        expected = pose
                        if authored:
                            expected = wp.transform(tuple(y_offset), identity.q)
                        zero = [0.0] * len(axes)
                    else:
                        joint_class = UsdPhysics.SphericalJoint if kind == JointType.BALL else UsdPhysics.DistanceJoint
                        joint = joint_class.Define(stage, "/Root/B0")
                        attach(joint, body, reverse)
                        if authored:
                            # The scalar PhysX state property does not encode ball/distance motion.
                            joint.GetPrim().CreateAttribute(
                                "state:angular:physics:position", Sdf.ValueTypeNames.Float, custom=True
                            ).Set(80.0)
                        if kind == JointType.BALL:
                            initial, zero = list(rotation), list(identity.q)
                        else:
                            joint.CreateMinDistanceAttr(0.2)
                            joint.CreateMaxDistanceAttr(0.8)
                            expected_limits = ([0.2], [0.8])
                            initial, zero = list(pose), list(identity)
                        expected = pose

                    for placement in (identity, placed):
                        with self.subTest(kind=kind, variant=variant, authored=authored, placed=placement):
                            builder = newton.ModelBuilder()
                            result = builder.add_usd(
                                stage,
                                xform=placement,
                                schema_resolvers=[SchemaResolverPhysx()],
                                load_visual_shapes=False,
                            )
                            joint_id = result["path_joint_map"]["/Root/B0"]
                            self.assertEqual(builder.joint_parent[joint_id], -1)
                            self.assertEqual(builder.joint_type[joint_id], kind)
                            if first:
                                self.assertEqual(joint_id, 0)
                            else:
                                self.assertGreater(joint_id, result["path_joint_map"]["/Root/A"])
                            assert_pose(builder.joint_X_p[joint_id], placement)
                            model = builder.finalize(device="cpu")
                            q = model.joint_q.numpy()
                            start = builder.joint_q_start[joint_id]
                            offset = builder.joint_qd_start[joint_id]
                            dofs = slice(offset, offset + len(expected_limits[0]))
                            np.testing.assert_allclose(q[start : start + len(initial)], initial, atol=1.0e-5)
                            np.testing.assert_allclose(model.joint_limit_lower.numpy()[dofs], expected_limits[0])
                            np.testing.assert_allclose(model.joint_limit_upper.numpy()[dofs], expected_limits[1])
                            if axes:
                                np.testing.assert_allclose(model.joint_target_q.numpy()[dofs], 0.0)
                            state = model.state()
                            moved = result["path_body_map"]["/Root/Moved"]
                            tip_id = result["path_body_map"]["/Root/Tip"]
                            assert_pose(state.body_q.numpy()[moved], placement * pose)
                            newton.eval_fk(model, model.joint_q, model.joint_qd, state)
                            actual = state.body_q.numpy()
                            assert_pose(actual[moved], placement * expected)
                            assert_pose(actual[tip_id], placement * expected * tip_local)
                            q[start : start + len(zero)] = zero
                            newton.eval_fk(model, wp.array(q, dtype=wp.float32, device="cpu"), model.joint_qd, state)
                            actual = state.body_q.numpy()
                            assert_pose(actual[moved], placement)
                            assert_pose(actual[tip_id], placement * tip_local)

    @staticmethod
    def _world_ball_stage(*, first, reverse, offset_frames):
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        def quat(axis, angle):
            return wp.quat_from_axis_angle(wp.vec3(*axis), angle)

        def usd_quat(q):
            return Gf.Quatf(float(q[3]), Gf.Vec3f(float(q[0]), float(q[1]), float(q[2])))

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdPhysics.Scene.Define(stage, "/Scene")
        root = UsdGeom.Xform.Define(stage, "/Root")
        UsdPhysics.ArticulationRootAPI.Apply(root.GetPrim())
        root_pose = wp.transform((2.0, -1.0, 0.5), quat((1.0, 0.0, 0.0), 0.2))
        root.AddTranslateOp().Set(Gf.Vec3d(*root_pose.p))
        root.AddOrientOp().Set(usd_quat(root_pose.q))
        parent_anchor = wp.transform_identity()
        child_anchor = wp.transform_identity()
        if offset_frames:
            parent_anchor = wp.transform((0.3, -0.2, 0.4), quat((1.0, 0.0, 0.0), 0.3))
            child_anchor = wp.transform((0.2, 0.1, -0.3), quat((0.0, 1.0, 0.0), -0.25))
        initial_rotation = quat((0.0, 0.0, 1.0), 0.7)
        body_pose = parent_anchor * wp.transform(wp.vec3(), initial_rotation) * wp.transform_inverse(child_anchor)

        def add_body(name, world_pose):
            local_pose = wp.transform_inverse(root_pose) * world_pose
            body = UsdGeom.Xform.Define(stage, f"/Root/{name}")
            body.AddTranslateOp().Set(Gf.Vec3d(*local_pose.p))
            body.AddOrientOp().Set(usd_quat(local_pose.q))
            UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
            mass = UsdPhysics.MassAPI.Apply(body.GetPrim())
            mass.CreateMassAttr(1.0)
            mass.CreateDiagonalInertiaAttr(Gf.Vec3f(0.1))

        add_body("Right", body_pose)
        add_body("RightTip", body_pose * wp.transform((0.0, 0.0, 0.8), wp.quat_identity()))
        if not first:
            left_pose = root_pose * wp.transform((-1.0, 0.0, 0.0), wp.quat_identity())
            add_body("Left", left_pose)
            add_body("Tip", left_pose * wp.transform((0.0, 0.0, 1.0), wp.quat_identity()))
            left = UsdPhysics.RevoluteJoint.Define(stage, "/Root/First")
            left.CreateBody1Rel().SetTargets(["/Root/Left"])
            left.CreateLocalPos0Attr().Set(Gf.Vec3f(*left_pose.p))
            left.CreateLocalRot0Attr().Set(usd_quat(left_pose.q))
            tip = UsdPhysics.FixedJoint.Define(stage, "/Root/TipJoint")
            tip.CreateBody0Rel().SetTargets(["/Root/Left"])
            tip.CreateBody1Rel().SetTargets(["/Root/Tip"])
            tip.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0, 0.0, 1.0))

        ball = UsdPhysics.SphericalJoint.Define(stage, "/Root/RightJoint")
        body_side, world_side = (0, 1) if reverse else (1, 0)
        ball.GetPrim().GetRelationship(f"physics:body{body_side}").SetTargets(["/Root/Right"])
        for side, anchor in ((world_side, parent_anchor), (body_side, child_anchor)):
            ball.GetPrim().GetAttribute(f"physics:localPos{side}").Set(Gf.Vec3f(*anchor.p))
            ball.GetPrim().GetAttribute(f"physics:localRot{side}").Set(usd_quat(anchor.q))
        tip = UsdPhysics.FixedJoint.Define(stage, "/Root/RightTipJoint")
        tip.CreateBody0Rel().SetTargets(["/Root/Right"])
        tip.CreateBody1Rel().SetTargets(["/Root/RightTip"])
        tip.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0, 0.0, 0.8))
        return stage, root_pose, parent_anchor, child_anchor, initial_rotation, body_pose

    @requires("pxr.Usd")
    def test_world_ball_preserves_authored_frame_and_initial_rotation(self):
        """Keep a world ball's zero frame and initial pose independent of import ordering."""
        placed = wp.transform((4.0, -3.0, 2.0), wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), 0.5))
        for first in (True, False):
            for reverse in (False, True):
                for offset_frames in (False, True):
                    stage, root_pose, parent_anchor, child_anchor, initial_rotation, body_pose = self._world_ball_stage(
                        first=first, reverse=reverse, offset_frames=offset_frames
                    )
                    for placement, override in ((wp.transform_identity(), False), (placed, False), (placed, True)):
                        for ordered in (False, True):
                            with self.subTest(
                                first=first, reverse=reverse, offset=offset_frames, override=override, ordered=ordered
                            ):
                                builder = newton.ModelBuilder()
                                result = builder.add_usd(
                                    stage,
                                    xform=placement,
                                    override_root_xform=override,
                                    bodies_follow_joint_ordering=ordered,
                                    load_visual_shapes=False,
                                )
                                joint = result["path_joint_map"]["/Root/RightJoint"]
                                right = result["path_body_map"]["/Root/Right"]
                                tip = result["path_body_map"]["/Root/RightTip"]
                                self.assertEqual(builder.joint_parent[joint], -1)
                                self.assertEqual(builder.joint_type[joint], JointType.BALL)
                                if first:
                                    self.assertEqual(joint, 0)
                                else:
                                    self.assertGreater(joint, result["path_joint_map"]["/Root/First"])
                                world_placement = placement * (
                                    wp.transform_inverse(root_pose) if override else wp.transform_identity()
                                )
                                expected_anchor = world_placement * parent_anchor
                                np.testing.assert_allclose(builder.joint_X_p[joint].p, expected_anchor.p, atol=1.0e-5)
                                self.assertAlmostEqual(
                                    abs(float(np.dot(builder.joint_X_p[joint].q, expected_anchor.q))), 1.0, places=5
                                )
                                model = builder.finalize(device="cpu")
                                start = int(model.joint_q_start.numpy()[joint])
                                q = model.joint_q.numpy().copy()
                                self.assertAlmostEqual(
                                    abs(float(np.dot(q[start : start + 4], initial_rotation))), 1.0, places=5
                                )
                                np.testing.assert_allclose(model.joint_rest_q.numpy()[start : start + 4], [0, 0, 0, 1])
                                state = model.state()

                                def assert_pose(actual, expected):
                                    np.testing.assert_allclose(actual[:3], expected.p, atol=1.0e-5)
                                    self.assertAlmostEqual(abs(float(np.dot(actual[3:], expected.q))), 1.0, places=5)

                                expected_body = world_placement * body_pose
                                assert_pose(state.body_q.numpy()[right], expected_body)
                                newton.eval_fk(model, model.joint_q, model.joint_qd, state)
                                assert_pose(state.body_q.numpy()[right], expected_body)
                                expected_tip = expected_body * wp.transform((0.0, 0.0, 0.8), wp.quat_identity())
                                assert_pose(state.body_q.numpy()[tip], expected_tip)
                                for rotation in (
                                    wp.quat_identity(),
                                    wp.quat_from_axis_angle(wp.normalize(wp.vec3(1.0, 2.0, 3.0)), 0.45),
                                ):
                                    q[start : start + 4] = rotation
                                    newton.eval_fk(
                                        model, wp.array(q, dtype=wp.float32, device="cpu"), model.joint_qd, state
                                    )
                                    expected = (
                                        expected_anchor
                                        * wp.transform(wp.vec3(), rotation)
                                        * wp.transform_inverse(child_anchor)
                                    )
                                    assert_pose(state.body_q.numpy()[right], expected)

    @requires("pxr.Usd", *MUJOCO_MODULES)
    def test_world_ball_spring_rest_is_authored_zero_not_initial_pose(self):
        """Distinguish a ball's initial orientation from its spring rest in native MuJoCo."""
        for first in (True, False):
            for rest_at_initial in (False, True):
                with self.subTest(first=first, rest_at_initial=rest_at_initial):
                    stage, _, _, _, initial_rotation, _ = self._world_ball_stage(
                        first=first, reverse=False, offset_frames=False
                    )
                    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
                    builder.default_joint_cfg.stiffness = 8.0
                    result = builder.add_usd(stage, load_visual_shapes=False)
                    joint = result["path_joint_map"]["/Root/RightJoint"]
                    right = result["path_body_map"]["/Root/Right"]
                    q_start = builder.joint_q_start[joint]
                    if rest_at_initial:
                        builder.joint_rest_q[q_start : q_start + 4] = list(initial_rotation)
                    model = builder.finalize(device="cpu")
                    qd_start = int(model.joint_qd_start.numpy()[joint])
                    expected_rest = initial_rotation if rest_at_initial else wp.quat_identity()
                    np.testing.assert_allclose(model.joint_rest_q.numpy()[q_start : q_start + 4], expected_rest)
                    solver = SolverMuJoCo(model, use_mujoco_cpu=True, disable_contacts=True)
                    state, out = model.state(), model.state()
                    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
                    solver.step(state, out, model.control(), None, 0.001)
                    initial_velocity = float(out.joint_qd.numpy()[qd_start + 2])
                    if rest_at_initial:
                        self.assertAlmostEqual(initial_velocity, 0.0, places=7)
                    else:
                        self.assertLess(initial_velocity, -1.0e-4)

                    q = model.joint_q.numpy().copy()
                    q[q_start : q_start + 4] = [0.0, 0.0, 0.0, 1.0]
                    state = model.state()
                    state.joint_q.assign(q)
                    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
                    solver.step(state, out, model.control(), None, 0.001)
                    if rest_at_initial:
                        self.assertGreater(float(out.joint_qd.numpy()[qd_start + 2]), 1.0e-4)
                    else:
                        np.testing.assert_allclose(out.joint_qd.numpy()[qd_start : qd_start + 3], 0.0, atol=1.0e-7)
                    self.assertAlmostEqual(abs(float(out.body_q.numpy()[right, 6])), 1.0, places=5)

    @requires("pxr.Usd")
    def test_world_distance_joint_preserves_authored_anchor_and_pose(self):
        """Preserve both distance anchors and the imported link poses through FK."""
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        def rotation(axis, angle):
            return wp.quat_from_axis_angle(wp.vec3(*axis), math.radians(angle))

        def usd_quat(q):
            return Gf.Quatf(float(q[3]), Gf.Vec3f(float(q[0]), float(q[1]), float(q[2])))

        def assert_pose(actual, expected):
            np.testing.assert_allclose(actual[:3], expected.p, atol=1.0e-5)
            self.assertAlmostEqual(abs(float(np.dot(actual[3:], expected.q))), 1.0, places=5)

        placed = wp.transform((4.0, -3.0, 2.0), rotation((0.0, 1.0, 0.0), 27.0))
        placements = ((wp.transform_identity(), False), (placed, False), (placed, True))
        cases = (
            ("separated", (1.0, 0.0, 0.0), 0.0, (0.0, 0.0, 0.0), 0.0, (0.0, 0.0, 0.0), 0.0),
            ("coincident", (0.0, 0.0, 0.0), 30.0, (0.0, 0.0, 0.0), 0.0, (0.0, 0.0, 0.0), 0.0),
            ("offset", (1.1, -0.7, 0.5), 35.0, (0.3, -0.2, 0.4), 25.0, (-0.2, 0.15, 0.1), -20.0),
        )
        for first in (True, False):
            for case, position, body_angle, parent_pos, parent_angle, child_pos, child_angle in cases:
                for reversed_endpoints in (False, True):
                    stage = Usd.Stage.CreateInMemory()
                    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
                    UsdPhysics.Scene.Define(stage, "/Scene")
                    root = UsdGeom.Xform.Define(stage, "/Root")
                    UsdPhysics.ArticulationRootAPI.Apply(root.GetPrim())
                    root_pos = (2.0, -1.0, 0.5) if case == "offset" else (0.0, 0.0, 0.0)
                    root_angle = -20.0 if case == "offset" else 0.0
                    root.AddTranslateOp().Set(Gf.Vec3d(*root_pos))
                    root.AddRotateZOp().Set(root_angle)
                    root_pose = wp.transform(root_pos, rotation((0.0, 0.0, 1.0), root_angle))
                    local_pose = wp.transform(position, rotation((0.0, 0.0, 1.0), body_angle))
                    parent_anchor = wp.transform(parent_pos, rotation((1.0, 0.0, 0.0), parent_angle))
                    child_anchor = wp.transform(child_pos, rotation((0.0, 1.0, 0.0), child_angle))

                    bodies = [
                        ("Right", position, body_angle),
                        ("RightTip", (position[0], position[1], position[2] + 0.8), body_angle),
                    ]
                    if not first:
                        bodies += [("Left", (-1.0, 0.0, 0.0), 0.0), ("Tip", (-1.0, 0.0, 1.0), 0.0)]
                    for name, body_pos, angle in bodies:
                        body = UsdGeom.Xform.Define(stage, f"/Root/{name}")
                        body.AddTranslateOp().Set(Gf.Vec3d(*body_pos))
                        body.AddRotateZOp().Set(angle)
                        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
                        mass = UsdPhysics.MassAPI.Apply(body.GetPrim())
                        mass.CreateMassAttr(1.0)
                        mass.CreateDiagonalInertiaAttr(Gf.Vec3f(0.1))

                    if not first:
                        left = UsdPhysics.RevoluteJoint.Define(stage, "/Root/LeftJoint")
                        left.CreateBody1Rel().SetTargets(["/Root/Left"])
                        left.CreateLocalPos0Attr().Set(
                            Gf.Vec3f(*wp.transform_point(root_pose, wp.vec3(-1.0, 0.0, 0.0)))
                        )
                        left.CreateLocalRot0Attr().Set(usd_quat(root_pose.q))
                        tip = UsdPhysics.RevoluteJoint.Define(stage, "/Root/TipJoint")
                        tip.CreateBody0Rel().SetTargets(["/Root/Left"])
                        tip.CreateBody1Rel().SetTargets(["/Root/Tip"])
                        tip.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0, 0.0, 1.0))

                    distance = UsdPhysics.DistanceJoint.Define(stage, "/Root/RightJoint")
                    if reversed_endpoints:
                        distance.CreateBody0Rel().SetTargets(["/Root/Right"])
                        distance.CreateLocalPos0Attr().Set(Gf.Vec3f(*child_pos))
                        distance.CreateLocalRot0Attr().Set(usd_quat(child_anchor.q))
                        distance.CreateLocalPos1Attr().Set(Gf.Vec3f(*parent_pos))
                        distance.CreateLocalRot1Attr().Set(usd_quat(parent_anchor.q))
                    else:
                        distance.CreateBody1Rel().SetTargets(["/Root/Right"])
                        distance.CreateLocalPos0Attr().Set(Gf.Vec3f(*parent_pos))
                        distance.CreateLocalRot0Attr().Set(usd_quat(parent_anchor.q))
                        distance.CreateLocalPos1Attr().Set(Gf.Vec3f(*child_pos))
                        distance.CreateLocalRot1Attr().Set(usd_quat(child_anchor.q))
                    distance.CreateMinDistanceAttr(0.0)
                    distance.CreateMaxDistanceAttr(3.0)
                    tip = UsdPhysics.FixedJoint.Define(stage, "/Root/RightTipJoint")
                    tip.CreateBody0Rel().SetTargets(["/Root/Right"])
                    tip.CreateBody1Rel().SetTargets(["/Root/RightTip"])
                    tip.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0, 0.0, 0.8))

                    for placement, override in placements:
                        for ordered in (False, True):
                            with self.subTest(
                                first=first,
                                case=case,
                                reversed=reversed_endpoints,
                                override=override,
                                ordered=ordered,
                                placement=placement,
                            ):
                                builder = newton.ModelBuilder()
                                result = builder.add_usd(
                                    stage,
                                    xform=placement,
                                    override_root_xform=override,
                                    bodies_follow_joint_ordering=ordered,
                                    load_visual_shapes=False,
                                )
                                joint = result["path_joint_map"]["/Root/RightJoint"]
                                right = result["path_body_map"]["/Root/Right"]
                                right_tip = result["path_body_map"]["/Root/RightTip"]
                                self.assertEqual(builder.joint_parent[joint], -1)
                                self.assertEqual(builder.joint_type[joint], JointType.DISTANCE)
                                if first:
                                    self.assertEqual(joint, 0)
                                else:
                                    self.assertGreater(joint, result["path_joint_map"]["/Root/LeftJoint"])

                                world_placement = placement * (
                                    wp.transform_inverse(root_pose) if override else wp.transform_identity()
                                )
                                expected_parent = world_placement * parent_anchor
                                expected_body = world_placement * root_pose * local_pose
                                expected_tip = expected_body * wp.transform((0.0, 0.0, 0.8), wp.quat_identity())
                                assert_pose(builder.joint_X_p[joint], expected_parent)
                                assert_pose(builder.joint_X_c[joint], child_anchor)
                                model = builder.finalize(device="cpu")
                                state = model.state()
                                assert_pose(state.body_q.numpy()[right], expected_body)
                                assert_pose(state.body_q.numpy()[right_tip], expected_tip)
                                newton.eval_fk(model, model.joint_q, model.joint_qd, state)
                                poses = state.body_q.numpy().copy()
                                assert_pose(poses[right], expected_body)
                                assert_pose(poses[right_tip], expected_tip)
                                expected_motion = wp.transform_inverse(expected_parent) * expected_body * child_anchor
                                start = int(model.joint_q_start.numpy()[joint])
                                q = model.joint_q.numpy().copy()
                                assert_pose(q[start : start + 7], expected_motion)
                                self.assertAlmostEqual(float(np.linalg.norm(q[start + 3 : start + 7])), 1.0, places=5)
                                q[start] += 0.125
                                newton.eval_fk(
                                    model, wp.array(q, dtype=wp.float32, device="cpu"), model.joint_qd, state
                                )
                                moved = state.body_q.numpy()
                                delta = wp.quat_rotate(expected_parent.q, wp.vec3(0.125, 0.0, 0.0))
                                np.testing.assert_allclose(moved[right, :3], poses[right, :3] + delta, atol=1.0e-5)
                                np.testing.assert_allclose(
                                    moved[right_tip, :3], poses[right_tip, :3] + delta, atol=1.0e-5
                                )

    @requires("pxr.Usd")
    def test_later_world_joint_initial_coordinates_preserve_zero_frame(self):
        """Apply authored initial coordinates once, including on merged and reversed joints."""
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

        translation = Gf.Vec3d(4.0, 5.0, 6.0)
        rotation = Gf.Rotation(Gf.Vec3d(0.0, 0.0, 1.0), 32.0)
        placement = wp.transform(
            tuple(translation), wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), math.radians(32.0))
        )
        for kind in ("slide", "hinge", "merged", "placed_merged", "placed_merged_override"):
            for reverse in (False, True):
                for ordered in (False, True):
                    with self.subTest(kind=kind, reverse=reverse, ordered=ordered):
                        stage = Usd.Stage.CreateInMemory()
                        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
                        UsdPhysics.Scene.Define(stage, "/Scene")
                        root = UsdGeom.Xform.Define(stage, "/Root")
                        UsdPhysics.ArticulationRootAPI.Apply(root.GetPrim())
                        root_angle = -20.0 if kind.startswith("placed_") else 0.0
                        root_translation = Gf.Vec3d(2.0, -1.0, 0.5) if root_angle else Gf.Vec3d(0.0)
                        root_rotation = Gf.Rotation(Gf.Vec3d(0.0, 0.0, 1.0), root_angle)
                        root.AddTranslateOp().Set(root_translation)
                        root.AddRotateZOp().Set(root_angle)
                        override = kind.endswith("_override")
                        sign = -1.0 if reverse else 1.0
                        slide = 0.0 if kind == "hinge" else 0.4
                        slide_axis = "Z" if reverse and kind not in ("slide", "hinge") else "X"
                        slide_position = (
                            Gf.Vec3d(0.0, 0.0, sign * slide) if slide_axis == "Z" else Gf.Vec3d(sign * slide, 0.0, 0.0)
                        )
                        angle = 0.0 if kind == "slide" else 0.3
                        for name, position, rotation_z in (
                            ("Left", (-1.0, 0.0, 0.0), 0.0),
                            ("Tip", (-1.0, 0.0, 1.0), 0.0),
                            ("Right", slide_position, math.degrees(sign * angle)),
                        ):
                            body = UsdGeom.Xform.Define(stage, f"/Root/{name}")
                            body.AddTranslateOp().Set(Gf.Vec3d(*position))
                            body.AddRotateZOp().Set(rotation_z)
                            UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
                            mass = UsdPhysics.MassAPI.Apply(body.GetPrim())
                            mass.CreateMassAttr(1.0)
                            mass.CreateDiagonalInertiaAttr(Gf.Vec3f(0.1))

                        first = UsdPhysics.RevoluteJoint.Define(stage, "/Root/First")
                        first.CreateBody1Rel().SetTargets(["/Root/Left"])
                        first_position = root_rotation.TransformDir(Gf.Vec3d(-1.0, 0.0, 0.0)) + root_translation
                        first.CreateLocalPos0Attr().Set(Gf.Vec3f(first_position))
                        first.CreateLocalRot0Attr().Set(Gf.Quatf(root_rotation.GetQuat()))
                        tip = UsdPhysics.RevoluteJoint.Define(stage, "/Root/TipJoint")
                        tip.CreateBody0Rel().SetTargets(["/Root/Left"])
                        tip.CreateBody1Rel().SetTargets(["/Root/Tip"])
                        tip.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0, 0.0, 1.0))
                        for suffix, joint_class, axis, state_name, value in (
                            ("Slide", UsdPhysics.PrismaticJoint, slide_axis, "linear", slide),
                            ("Hinge", UsdPhysics.RevoluteJoint, "Z", "angular", math.degrees(angle)),
                        ):
                            if (suffix == "Slide" and kind == "hinge") or (suffix == "Hinge" and kind == "slide"):
                                continue
                            joint = joint_class.Define(stage, f"/Root/Right{suffix}")
                            relationship = joint.CreateBody0Rel() if reverse else joint.CreateBody1Rel()
                            relationship.SetTargets(["/Root/Right"])
                            # The empty endpoint's anchor is authored in stage world space.
                            world_side = int(reverse)
                            joint.GetPrim().GetAttribute(f"physics:localPos{world_side}").Set(
                                Gf.Vec3f(root_translation)
                            )
                            joint.GetPrim().GetAttribute(f"physics:localRot{world_side}").Set(
                                Gf.Quatf(root_rotation.GetQuat())
                            )
                            joint.CreateAxisAttr().Set(axis)
                            joint.GetPrim().CreateAttribute(
                                f"state:{state_name}:physics:position", Sdf.ValueTypeNames.Float, custom=True
                            ).Set(value)

                        builder = newton.ModelBuilder()
                        result = builder.add_usd(
                            stage,
                            xform=placement,
                            override_root_xform=override,
                            schema_resolvers=[SchemaResolverPhysx()],
                            bodies_follow_joint_ordering=ordered,
                            load_visual_shapes=False,
                        )
                        right = result["path_body_map"]["/Root/Right"]
                        joint_id = builder.joint_child.index(right)
                        self.assertEqual(builder.joint_parent[joint_id], -1)
                        self.assertGreater(joint_id, builder.joint_child.index(result["path_body_map"]["/Root/Left"]))

                        model = builder.finalize(device="cpu")
                        state = model.state()
                        newton.eval_fk(model, model.joint_q, model.joint_qd, state)
                        actual = state.body_q.numpy()[right]
                        reference_rotation = Gf.Rotation() if override else root_rotation
                        reference_translation = Gf.Vec3d(0.0) if override else root_translation
                        expected_position = (
                            rotation.TransformDir(
                                reference_rotation.TransformDir(slide_position) + reference_translation
                            )
                            + translation
                        )
                        np.testing.assert_allclose(actual[:3], expected_position, atol=1.0e-5)
                        source_rotation = Gf.Rotation(Gf.Vec3d(0.0, 0.0, 1.0), math.degrees(sign * angle))
                        for axis in (Gf.Vec3d(1.0, 0.0, 0.0), Gf.Vec3d(0.0, 1.0, 0.0)):
                            actual_axis = wp.quat_rotate(wp.quat(*actual[3:]), wp.vec3(*axis))
                            expected_axis = rotation.TransformDir(
                                reference_rotation.TransformDir(source_rotation.TransformDir(axis))
                            )
                            np.testing.assert_allclose(actual_axis, expected_axis, atol=1.0e-5)

                        q = model.joint_q.numpy().copy()
                        start = int(model.joint_q_start.numpy()[joint_id])
                        count = sum(builder.joint_dof_dim[joint_id])
                        q[start : start + count] = 0.0
                        newton.eval_fk(model, wp.array(q, dtype=wp.float32, device="cpu"), model.joint_qd, state)
                        zero = state.body_q.numpy()[right]
                        expected_zero = rotation.TransformDir(reference_translation) + translation
                        np.testing.assert_allclose(zero[:3], expected_zero, atol=1.0e-5)
                        for axis in (Gf.Vec3d(1.0, 0.0, 0.0), Gf.Vec3d(0.0, 1.0, 0.0)):
                            actual_axis = wp.quat_rotate(wp.quat(*zero[3:]), wp.vec3(*axis))
                            expected_axis = rotation.TransformDir(reference_rotation.TransformDir(axis))
                            np.testing.assert_allclose(actual_axis, expected_axis, atol=1.0e-5)

    @requires("pxr.Usd")
    def test_later_merged_world_joint_initial_multi_axis_rotation(self):
        """Recover the zero frame for compound joints with multiple angular coordinates."""
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

        for count in (2, 3):
            with self.subTest(angular_axes=count):
                stage = Usd.Stage.CreateInMemory()
                UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
                UsdPhysics.Scene.Define(stage, "/Scene")
                root = UsdGeom.Xform.Define(stage, "/Root")
                UsdPhysics.ArticulationRootAPI.Apply(root.GetPrim())
                values = (0.25, -0.35, 0.2)[:count]
                for name, position in (
                    ("Left", (-1.0, 0.0, 0.0)),
                    ("Tip", (-1.0, 0.0, 1.0)),
                    ("Right", (0.0, 0.0, 0.0)),
                ):
                    body = UsdGeom.Xform.Define(stage, f"/Root/{name}")
                    body.AddTranslateOp().Set(Gf.Vec3d(*position))
                    if name == "Right":
                        for add_rotation, value in zip(
                            (body.AddRotateXOp, body.AddRotateYOp, body.AddRotateZOp), values, strict=False
                        ):
                            add_rotation().Set(math.degrees(value))
                    UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
                    mass = UsdPhysics.MassAPI.Apply(body.GetPrim())
                    mass.CreateMassAttr(1.0)
                    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(0.1))

                first = UsdPhysics.RevoluteJoint.Define(stage, "/Root/First")
                first.CreateBody1Rel().SetTargets(["/Root/Left"])
                first.CreateLocalPos0Attr().Set(Gf.Vec3f(-1.0, 0.0, 0.0))
                tip = UsdPhysics.RevoluteJoint.Define(stage, "/Root/TipJoint")
                tip.CreateBody0Rel().SetTargets(["/Root/Left"])
                tip.CreateBody1Rel().SetTargets(["/Root/Tip"])
                tip.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0, 0.0, 1.0))
                for axis, value in zip(("X", "Y", "Z"), values, strict=False):
                    joint = UsdPhysics.RevoluteJoint.Define(stage, f"/Root/Right{axis}")
                    joint.CreateBody1Rel().SetTargets(["/Root/Right"])
                    joint.CreateAxisAttr().Set(axis)
                    joint.GetPrim().CreateAttribute(
                        "state:angular:physics:position", Sdf.ValueTypeNames.Float, custom=True
                    ).Set(math.degrees(value))

                placement = wp.transform(wp.vec3(4.0, 5.0, 6.0), wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 0.5))
                builder = newton.ModelBuilder()
                result = builder.add_usd(
                    stage, xform=placement, schema_resolvers=[SchemaResolverPhysx()], load_visual_shapes=False
                )
                right = result["path_body_map"]["/Root/Right"]
                joint_id = result["path_joint_map"]["/Root/RightX"]
                self.assertEqual(builder.joint_dof_dim[joint_id], (0, count))
                model = builder.finalize(device="cpu")
                state = model.state()
                imported = state.body_q.numpy()[right].copy()
                q = model.joint_q.numpy().copy()
                start = int(model.joint_q_start.numpy()[joint_id])
                np.testing.assert_allclose(q[start : start + count], values, atol=1.0e-6)
                newton.eval_fk(model, model.joint_q, model.joint_qd, state)
                actual = state.body_q.numpy()[right]
                np.testing.assert_allclose(actual[:3], imported[:3], atol=1.0e-5)
                self.assertAlmostEqual(abs(float(np.dot(actual[3:], imported[3:]))), 1.0, places=5)
                q[start : start + count] = 0.0
                newton.eval_fk(model, wp.array(q, dtype=wp.float32, device="cpu"), model.joint_qd, state)
                zero = state.body_q.numpy()[right]
                np.testing.assert_allclose(zero[:3], placement.p, atol=1.0e-5)
                self.assertAlmostEqual(abs(float(np.dot(zero[3:], placement.q))), 1.0, places=5)

    @requires("pxr.Usd")
    def test_later_merged_world_joint_initial_motion_matches_fk_axis_counts(self):
        """Keep the authored anchor when FK cannot represent every merged coordinate."""
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

        placed = wp.transform(wp.vec3(4.0, -3.0, 2.0), wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 0.5))
        cases = (
            # The fourth X coordinate is accepted but not evaluated by D6 FK.
            ("four_linear", "XYZX", (0.0, 0.0, 0.0, 0.2), "", (), (0.2, 0.0, 0.0), 0.0, (0.0, 0.0, 0.0), 0.0, 3),
            ("one_linear", "X", (0.1,), "Z", (0.3,), (0.1, 0.0, 0.0), 0.3, (0.1, 0.0, 0.0), 0.3, None),
            ("two_linear", "XY", (0.1, -0.15), "Z", (0.3,), (0.1, -0.15, 0.0), 0.3, (0.1, -0.15, 0.0), 0.3, None),
            (
                "three_linear",
                "XYZ",
                (0.1, -0.15, 0.25),
                "Z",
                (0.3,),
                (0.1, -0.15, 0.25),
                0.3,
                (0.1, -0.15, 0.25),
                0.3,
                None,
            ),
            (
                "four_linear_mixed",
                "XYZX",
                (0.1, -0.15, 0.25, 0.2),
                "Z",
                (0.3,),
                (0.3, -0.15, 0.25),
                0.3,
                (0.1, -0.15, 0.25),
                0.3,
                3,
            ),
            (
                "four_linear_hinge",
                "XYZX",
                (0.0, 0.0, 0.0, 0.0),
                "Z",
                (0.3,),
                (0.0, 0.0, 0.0),
                0.3,
                (0.0, 0.0, 0.0),
                0.3,
                3,
            ),
            # FK leaves rotation at identity when more than three angular axes exist.
            (
                "four_angular",
                "X",
                (0.1,),
                "XYZX",
                (0.2, -0.15, 0.25, 0.4),
                (0.3, 0.0, 0.0),
                0.3,
                (0.1, 0.0, 0.0),
                0.0,
                1,
            ),
        )
        for (
            name,
            linear_axes,
            linear_q,
            angular_axes,
            angular_q,
            position,
            angle,
            fk_position,
            fk_angle,
            ignored,
        ) in cases:
            with self.subTest(case=name):
                stage = Usd.Stage.CreateInMemory()
                UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
                UsdPhysics.Scene.Define(stage, "/Scene")
                root = UsdGeom.Xform.Define(stage, "/Root")
                UsdPhysics.ArticulationRootAPI.Apply(root.GetPrim())
                for body_name, body_pos in (
                    ("Left", (-1.0, 0.0, 0.0)),
                    ("Tip", (-1.0, 0.0, 1.0)),
                    ("Right", position),
                ):
                    body = UsdGeom.Xform.Define(stage, f"/Root/{body_name}")
                    body.AddTranslateOp().Set(Gf.Vec3d(*body_pos))
                    if body_name == "Right":
                        body.AddRotateZOp().Set(math.degrees(angle))
                    UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
                    mass = UsdPhysics.MassAPI.Apply(body.GetPrim())
                    mass.CreateMassAttr(1.0)
                    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(0.1))

                first = UsdPhysics.RevoluteJoint.Define(stage, "/Root/First")
                first.CreateBody1Rel().SetTargets(["/Root/Left"])
                first.CreateLocalPos0Attr().Set(Gf.Vec3f(-1.0, 0.0, 0.0))
                tip = UsdPhysics.RevoluteJoint.Define(stage, "/Root/TipJoint")
                tip.CreateBody0Rel().SetTargets(["/Root/Left"])
                tip.CreateBody1Rel().SetTargets(["/Root/Tip"])
                tip.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0, 0.0, 1.0))
                for prefix, joint_class, axes, values, state_name in (
                    ("Slide", UsdPhysics.PrismaticJoint, linear_axes, linear_q, "linear"),
                    ("Hinge", UsdPhysics.RevoluteJoint, angular_axes, angular_q, "angular"),
                ):
                    for index, (axis, value) in enumerate(zip(axes, values, strict=True)):
                        joint = joint_class.Define(stage, f"/Root/Right{prefix}{index}")
                        joint.CreateBody1Rel().SetTargets(["/Root/Right"])
                        joint.CreateAxisAttr().Set(axis)
                        joint.GetPrim().CreateAttribute(
                            f"state:{state_name}:physics:position", Sdf.ValueTypeNames.Float, custom=True
                        ).Set(math.degrees(value) if state_name == "angular" else value)

                placement = wp.transform_identity() if name == "four_linear" else placed
                builder = newton.ModelBuilder()
                result = builder.add_usd(
                    stage, xform=placement, schema_resolvers=[SchemaResolverPhysx()], load_visual_shapes=False
                )
                right = result["path_body_map"]["/Root/Right"]
                joint_id = result["path_joint_map"]["/Root/RightSlide0"]
                self.assertEqual(builder.joint_parent[joint_id], -1)
                self.assertGreater(joint_id, builder.joint_child.index(result["path_body_map"]["/Root/Left"]))
                self.assertEqual(builder.joint_dof_dim[joint_id], (len(linear_axes), len(angular_axes)))
                model = builder.finalize(device="cpu")
                state = model.state()
                start = int(model.joint_q_start.numpy()[joint_id])
                q = model.joint_q.numpy().copy()
                count = len(linear_q) + len(angular_q)
                np.testing.assert_allclose(q[start : start + count], linear_q + angular_q, atol=1.0e-6)

                def assert_pose(actual, source_pos, source_angle, placement):
                    expected_pos = wp.transform_point(placement, wp.vec3(*source_pos))
                    source_rot = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), source_angle)
                    expected_rot = placement.q * source_rot
                    np.testing.assert_allclose(actual[:3], expected_pos, atol=1.0e-5)
                    self.assertAlmostEqual(abs(float(np.dot(actual[3:], expected_rot))), 1.0, places=5)

                assert_pose(state.body_q.numpy()[right], position, angle, placement)
                newton.eval_fk(model, model.joint_q, model.joint_qd, state)
                initial = state.body_q.numpy()[right].copy()
                assert_pose(initial, fk_position, fk_angle, placement)

                changed = q.copy()
                changed[start + (ignored if ignored is not None else 0)] += 0.125
                newton.eval_fk(model, wp.array(changed, dtype=wp.float32, device="cpu"), model.joint_qd, state)
                moved = state.body_q.numpy()[right]
                expected_pos = initial[:3]
                if ignored is None:
                    expected_pos = expected_pos + 0.125 * np.array(wp.quat_rotate(placement.q, wp.vec3(1.0, 0.0, 0.0)))
                np.testing.assert_allclose(moved[:3], expected_pos, atol=1.0e-5)
                self.assertAlmostEqual(abs(float(np.dot(moved[3:], initial[3:]))), 1.0, places=5)

                q[start : start + count] = 0.0
                newton.eval_fk(model, wp.array(q, dtype=wp.float32, device="cpu"), model.joint_qd, state)
                assert_pose(state.body_q.numpy()[right], (0.0, 0.0, 0.0), 0.0, placement)

    @requires("pxr.Usd")
    def test_import_placement_does_not_move_body_relative_joint_frames(self):
        """Keep imported dynamic-parent anchors body-relative for single and merged joints."""
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        for merged in (False, True):
            with self.subTest(merged=merged):
                stage = Usd.Stage.CreateInMemory()
                UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
                UsdPhysics.Scene.Define(stage, "/Scene")
                for name, x in (("Parent", 0.0), ("Child", 1.0)):
                    body = UsdGeom.Xform.Define(stage, f"/{name}")
                    body.AddTranslateOp().Set(Gf.Vec3d(x, 0.0, 0.0))
                    UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
                    mass = UsdPhysics.MassAPI.Apply(body.GetPrim())
                    mass.CreateMassAttr(1.0)
                    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(0.1))
                kinds = [(UsdPhysics.PrismaticJoint, "Slide")]
                if merged:
                    kinds.append((UsdPhysics.RevoluteJoint, "Hinge"))
                for joint_class, name in kinds:
                    joint = joint_class.Define(stage, f"/{name}")
                    joint.CreateBody0Rel().SetTargets(["/Parent"])
                    joint.CreateBody1Rel().SetTargets(["/Child"])
                    joint.CreateLocalPos0Attr().Set(Gf.Vec3f(1.0, 0.0, 0.0))
                    joint.CreateAxisAttr().Set("X" if name == "Slide" else "Z")
                placement = wp.transform(wp.vec3(4.0, 5.0, 6.0), wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 0.5))
                builder = newton.ModelBuilder()
                result = builder.add_usd(stage, xform=placement, load_visual_shapes=False)
                joint_id = result["path_joint_map"]["/Slide"]
                self.assertEqual(builder.joint_parent[joint_id], result["path_body_map"]["/Parent"])
                if merged:
                    self.assertEqual(result["path_joint_map"]["/Hinge"], joint_id)
                parent_frame = builder.body_q[builder.joint_parent[joint_id]] * builder.joint_X_p[joint_id]
                child_frame = builder.body_q[builder.joint_child[joint_id]] * builder.joint_X_c[joint_id]
                np.testing.assert_allclose(parent_frame.p, child_frame.p, atol=1.0e-5)
                self.assertAlmostEqual(abs(float(np.dot(parent_frame.q, child_frame.q))), 1.0, places=5)

    def _make_rootless_fixed_stage(self, *, with_child_joint: bool):
        """Build a rootless USD mechanism with an optional articulated child."""
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        base = UsdGeom.Xform.Define(stage, "/World/Base")
        UsdPhysics.RigidBodyAPI.Apply(base.GetPrim())
        base_mass = UsdPhysics.MassAPI.Apply(base.GetPrim())
        base_mass.GetMassAttr().Set(1.0)
        base_mass.GetCenterOfMassAttr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        base_mass.GetDiagonalInertiaAttr().Set(Gf.Vec3f(1.0, 1.0, 1.0))

        fixed = UsdPhysics.FixedJoint.Define(stage, "/World/RootJoint")
        fixed.CreateBody1Rel().SetTargets([base.GetPath()])
        fixed.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        fixed.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        fixed.CreateLocalRot0Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        fixed.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))

        if with_child_joint:
            link = UsdGeom.Xform.Define(stage, "/World/Link")
            link.AddTranslateOp().Set(Gf.Vec3d(1.0, 0.0, 0.0))
            UsdPhysics.RigidBodyAPI.Apply(link.GetPrim())
            link_mass = UsdPhysics.MassAPI.Apply(link.GetPrim())
            link_mass.GetMassAttr().Set(1.0)
            link_mass.GetCenterOfMassAttr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
            link_mass.GetDiagonalInertiaAttr().Set(Gf.Vec3f(1.0, 1.0, 1.0))

            child_joint = UsdPhysics.RevoluteJoint.Define(stage, "/World/ChildJoint")
            child_joint.CreateBody0Rel().SetTargets([base.GetPath()])
            child_joint.CreateBody1Rel().SetTargets([link.GetPath()])
            child_joint.CreateLocalPos0Attr().Set(Gf.Vec3f(0.5, 0.0, 0.0))
            child_joint.CreateLocalPos1Attr().Set(Gf.Vec3f(-0.5, 0.0, 0.0))
            child_joint.CreateLocalRot0Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
            child_joint.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
            child_joint.CreateAxisAttr().Set("Z")

        return stage

    @requires("pxr.Usd")
    def test_body_to_world_fixed_joint_without_articulation_root_is_wrapped(self):
        """Wrap a rootless fixed joint to world in an articulation named after its body."""
        stage = self._make_rootless_fixed_stage(with_child_joint=False)
        builder = newton.ModelBuilder()
        builder.add_usd(stage, load_visual_shapes=False)

        self.assertEqual(builder.articulation_label, ["/World/Base"])
        self.assertEqual(builder.joint_count, 1)
        root_joint_idx = builder.joint_label.index("/World/RootJoint")
        self.assertEqual(builder.joint_parent[root_joint_idx], -1)
        self.assertEqual(builder.joint_articulation[root_joint_idx], 0)

        model = builder.finalize()
        self.assertEqual(model.articulation_count, 1)

    @requires("pxr.Usd", *MUJOCO_MODULES)
    def test_rootless_world_joint_body_state_follows_joint(self):
        """Keep the body state of a rootless world joint in sync with its coordinates (issue #4544)."""
        from pxr import Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        prim = UsdGeom.Cube.Define(stage, "/body").GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(prim)
        UsdPhysics.CollisionAPI.Apply(prim)
        UsdPhysics.MassAPI.Apply(prim).CreateMassAttr().Set(1.0)
        joint = UsdPhysics.PrismaticJoint.Define(stage, "/joint")
        joint.CreateAxisAttr().Set("Z")
        joint.CreateBody1Rel().SetTargets(["/body"])

        builder = newton.ModelBuilder()
        builder.add_usd(stage)
        model = builder.finalize()
        self.assertEqual(model.articulation_count, 1)

        solver = newton.solvers.SolverMuJoCo(model, disable_contacts=True)
        state_0, state_1, control = model.state(), model.state(), model.control()
        for _ in range(50):
            solver.step(state_0, state_1, control, None, 0.005)
            state_0, state_1 = state_1, state_0

        joint_z = float(state_0.joint_q.numpy()[0])
        self.assertLess(joint_z, -0.1)
        self.assertAlmostEqual(float(state_0.body_q.numpy()[0][2]), joint_z, places=4)

    @requires("pxr.Usd", *MUJOCO_MODULES)
    def test_rootless_world_joint_connect_anchor(self):
        """Compute CONNECT anchors on the body of a rootless world joint from its world-side frame."""
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        for joint_type in (UsdPhysics.FixedJoint, UsdPhysics.RevoluteJoint):
            with self.subTest(joint_type=joint_type.__name__):
                stage = Usd.Stage.CreateInMemory()
                UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
                for path, x in (("/root", 1.0), ("/other", 2.0)):
                    cube = UsdGeom.Cube.Define(stage, path)
                    cube.AddTranslateOp().Set(Gf.Vec3d(x, 0.0, 0.0))
                    UsdPhysics.RigidBodyAPI.Apply(cube.GetPrim())
                    UsdPhysics.MassAPI.Apply(cube.GetPrim()).CreateMassAttr().Set(1.0)
                joint = joint_type.Define(stage, "/joint")
                joint.CreateBody1Rel().SetTargets(["/root"])
                joint.CreateLocalPos0Attr().Set(Gf.Vec3f(1.0, 0.0, 0.0))

                builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
                newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
                builder.add_usd(stage)
                root, other = builder.body_label.index("/root"), builder.body_label.index("/other")
                _add_equality_constraint(
                    builder,
                    constraint_type=newton.solvers.SolverMuJoCo.EqType.CONNECT,
                    body1=root,
                    body2=other,
                    anchor=wp.vec3(0.5, 0.0, 0.0),
                )
                model = builder.finalize()
                solver = newton.solvers.SolverMuJoCo(model, disable_contacts=True)

                eq_data = solver.mjw_model.eq_data.numpy()[0, 0]
                np.testing.assert_allclose(eq_data[3:6], [-0.5, 0.0, 0.0], atol=1.0e-5)

    @requires("pxr.Usd")
    def test_rootless_mechanism_root_and_child_joints_stay_orphan(self):
        """Keep root and child joints outside articulations without ArticulationRootAPI."""
        stage = self._make_rootless_fixed_stage(with_child_joint=True)
        builder = newton.ModelBuilder()
        builder.add_usd(stage, load_visual_shapes=False)

        self.assertEqual(builder.articulation_count, 0)
        self.assertEqual(set(builder.joint_label), {"/World/RootJoint", "/World/ChildJoint"})
        root_joint_idx = builder.joint_label.index("/World/RootJoint")
        child_joint_idx = builder.joint_label.index("/World/ChildJoint")
        self.assertEqual(builder.joint_parent[root_joint_idx], -1)
        self.assertEqual(builder.joint_parent[child_joint_idx], builder.body_label.index("/World/Base"))
        self.assertEqual(builder.joint_articulation[root_joint_idx], -1)
        self.assertEqual(builder.joint_articulation[child_joint_idx], -1)

        model = builder.finalize(skip_validation_joints=True)
        self.assertEqual(model.articulation_count, 0)
        model_joint_articulation = model.joint_articulation.numpy().tolist()
        self.assertEqual(model_joint_articulation[root_joint_idx], -1)
        self.assertEqual(model_joint_articulation[child_joint_idx], -1)

    @requires("pxr.Usd")
    def test_rootless_parallel_world_joints_close_a_loop(self):
        """Wrap the first world joint of a body and keep the others as loop closures."""
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        body = UsdGeom.Cube.Define(stage, "/World/Body")
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
        UsdPhysics.MassAPI.Apply(body.GetPrim()).CreateMassAttr().Set(1.0)
        for name, y in (("a", 0.5), ("b", -0.5)):
            joint = UsdPhysics.SphericalJoint.Define(stage, f"/World/{name}")
            joint.CreateBody1Rel().SetTargets([body.GetPath()])
            joint.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0, y, 0.0))
            joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, y, 0.0))

        builder = newton.ModelBuilder()
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Adding a BALL joint between parent -1")
            builder.add_usd(stage)
        self.assertEqual(builder.joint_articulation, [0, -1])
        self.assertEqual(builder.finalize().articulation_count, 1)

    @requires("pxr.Usd")
    def test_rootless_multi_joint_body_is_merged(self):
        """Retain all MJCF DOFs when merging multiple world joints on one orphan body."""
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        body = UsdGeom.Cube.Define(stage, "/World/Body")
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
        UsdPhysics.CollisionAPI.Apply(body.GetPrim())

        slide = UsdPhysics.PrismaticJoint.Define(stage, "/World/Body/slide")
        slide.CreateBody1Rel().SetTargets([body.GetPath()])
        slide.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        slide.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        slide.CreateLocalRot0Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        slide.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        slide.CreateAxisAttr().Set("X")

        hinge = UsdPhysics.RevoluteJoint.Define(stage, "/World/Body/hinge")
        hinge.CreateBody1Rel().SetTargets([body.GetPath()])
        hinge.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        hinge.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        hinge.CreateLocalRot0Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        hinge.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        hinge.CreateAxisAttr().Set("Z")

        builder = newton.ModelBuilder()
        result = builder.add_usd(stage, load_visual_shapes=False)
        self.assertEqual(builder.articulation_count, 1)
        self.assertEqual(builder.joint_count, 1)
        self.assertEqual(builder.joint_type, [newton.JointType.D6])
        self.assertEqual(builder.joint_dof_dim, [(1, 1)])
        self.assertEqual(builder.joint_articulation, [0])
        self.assertEqual(result["path_joint_map"][slide.GetPath().pathString], 0)
        self.assertEqual(result["path_joint_map"][hinge.GetPath().pathString], 0)

        model = builder.finalize()
        self.assertEqual(model.articulation_count, 1)
        self.assertEqual(model.joint_dof_count, 2)

    @requires("pxr.Usd")
    def test_import_disabled_joints_create_free_joints(self):
        """Create free joints for floating bodies when all authored joints are disabled."""
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        # Regression test: if all joints are disabled (or filtered out), we still
        # need to create free joints for floating bodies so each body has DOFs.
        def define_body(path):
            body = UsdGeom.Cube.Define(stage, path)
            UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
            # Adding CollisionAPI triggers mass computation from geometry (density * volume).
            # Bodies need positive mass to receive auto-inserted base joints.
            UsdPhysics.CollisionAPI.Apply(body.GetPrim())
            return body

        body0 = define_body("/World/Body0")
        body1 = define_body("/World/Body1")

        # The only joint in the stage is explicitly disabled.
        joint = UsdPhysics.RevoluteJoint.Define(stage, "/World/DisabledJoint")
        joint.CreateBody0Rel().SetTargets([body0.GetPath()])
        joint.CreateBody1Rel().SetTargets([body1.GetPath()])
        joint.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        joint.CreateLocalRot0Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        joint.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        joint.CreateAxisAttr().Set("Z")
        joint.CreateJointEnabledAttr().Set(False)

        builder = newton.ModelBuilder()
        builder.add_usd(stage)

        # With no enabled joints, we should still get one free joint per body.
        self.assertEqual(builder.body_count, 2)
        self.assertEqual(builder.joint_count, 2)
        self.assertEqual(builder.joint_type.count(newton.JointType.FREE), 2)
        # Because the stage has no enabled mechanism joints, each body is treated
        # as standalone and receives its own articulation.
        self.assertEqual(builder.articulation_count, 2)
        self.assertEqual(set(builder.joint_articulation), {0, 1})

        model = builder.finalize()
        self.assertEqual(model.articulation_count, 2)
        self.assertEqual(set(model.joint_articulation.numpy().tolist()), {0, 1})

    @requires("pxr.Usd")
    def test_unrelated_floating_body_gets_single_body_articulation(self):
        """Create standalone articulations for floating bodies outside authored articulations."""
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        robot = UsdGeom.Xform.Define(stage, "/World/Robot")
        UsdPhysics.ArticulationRootAPI.Apply(robot.GetPrim())

        robot_base = UsdGeom.Cube.Define(stage, "/World/Robot/Base")
        UsdPhysics.RigidBodyAPI.Apply(robot_base.GetPrim())
        UsdPhysics.CollisionAPI.Apply(robot_base.GetPrim())

        robot_link = UsdGeom.Cube.Define(stage, "/World/Robot/Link")
        robot_link.AddTranslateOp().Set(Gf.Vec3d(1.0, 0.0, 0.0))
        UsdPhysics.RigidBodyAPI.Apply(robot_link.GetPrim())
        UsdPhysics.CollisionAPI.Apply(robot_link.GetPrim())

        robot_joint = UsdPhysics.RevoluteJoint.Define(stage, "/World/Robot/Joint")
        robot_joint.CreateBody0Rel().SetTargets([robot_base.GetPath()])
        robot_joint.CreateBody1Rel().SetTargets([robot_link.GetPath()])
        robot_joint.CreateLocalPos0Attr().Set(Gf.Vec3f(0.5, 0.0, 0.0))
        robot_joint.CreateLocalPos1Attr().Set(Gf.Vec3f(-0.5, 0.0, 0.0))
        robot_joint.CreateLocalRot0Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        robot_joint.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        robot_joint.CreateAxisAttr().Set("Z")

        loose_body = UsdGeom.Cube.Define(stage, "/World/LooseBody")
        UsdPhysics.RigidBodyAPI.Apply(loose_body.GetPrim())
        UsdPhysics.CollisionAPI.Apply(loose_body.GetPrim())

        builder = newton.ModelBuilder()
        builder.add_usd(stage, floating=False)

        self.assertEqual(builder.body_count, 3)
        self.assertEqual(builder.joint_count, 3)
        self.assertEqual(builder.articulation_count, 2)

        robot_base_joint = next(
            i for i, child in enumerate(builder.joint_child) if builder.body_label[child] == "/World/Robot/Base"
        )
        loose_joint = next(
            i for i, child in enumerate(builder.joint_child) if builder.body_label[child] == "/World/LooseBody"
        )

        self.assertEqual(builder.joint_articulation[robot_base_joint], 0)
        self.assertEqual(builder.joint_articulation[builder.joint_label.index("/World/Robot/Joint")], 0)
        self.assertEqual(builder.joint_articulation[loose_joint], 1)

        model = builder.finalize()
        self.assertEqual(model.articulation_count, 2)
        self.assertEqual(model.joint_articulation.numpy().tolist()[loose_joint], 1)

    @requires("pxr.Usd")
    def test_import_orphan_joints_with_articulation_present(self):
        """Import joints outside articulations alongside an authored articulation.

        This test creates a stage with an articulation and a separate revolute joint outside it,
        and verifies that both are parsed correctly.
        """
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        # Articulation: two bodies connected by a fixed joint and a revolute joint
        arm = UsdGeom.Xform.Define(stage, "/World/Arm")
        UsdPhysics.ArticulationRootAPI.Apply(arm.GetPrim())

        body_a = UsdGeom.Xform.Define(stage, "/World/Arm/BodyA")
        UsdPhysics.RigidBodyAPI.Apply(body_a.GetPrim())
        body_a.AddTranslateOp().Set(Gf.Vec3d(0, 0, 0))
        col_a = UsdGeom.Cube.Define(stage, "/World/Arm/BodyA/Collision")
        UsdPhysics.CollisionAPI.Apply(col_a.GetPrim())

        body_b = UsdGeom.Xform.Define(stage, "/World/Arm/BodyB")
        UsdPhysics.RigidBodyAPI.Apply(body_b.GetPrim())
        body_b.AddTranslateOp().Set(Gf.Vec3d(1, 0, 0))
        col_b = UsdGeom.Cube.Define(stage, "/World/Arm/BodyB/Collision")
        UsdPhysics.CollisionAPI.Apply(col_b.GetPrim())

        fixed_joint = UsdPhysics.FixedJoint.Define(stage, "/World/Arm/FixedJoint")
        fixed_joint.CreateBody1Rel().SetTargets([body_a.GetPath()])
        fixed_joint.CreateLocalPos0Attr().Set(Gf.Vec3f(0, 0, 0))
        fixed_joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0, 0, 0))
        fixed_joint.CreateLocalRot0Attr().Set(Gf.Quatf(1, 0, 0, 0))
        fixed_joint.CreateLocalRot1Attr().Set(Gf.Quatf(1, 0, 0, 0))

        rev_joint = UsdPhysics.RevoluteJoint.Define(stage, "/World/Arm/RevoluteJoint")
        rev_joint.CreateBody0Rel().SetTargets([body_a.GetPath()])
        rev_joint.CreateBody1Rel().SetTargets([body_b.GetPath()])
        rev_joint.CreateLocalPos0Attr().Set(Gf.Vec3f(0.5, 0, 0))
        rev_joint.CreateLocalPos1Attr().Set(Gf.Vec3f(-0.5, 0, 0))
        rev_joint.CreateLocalRot0Attr().Set(Gf.Quatf(1, 0, 0, 0))
        rev_joint.CreateLocalRot1Attr().Set(Gf.Quatf(1, 0, 0, 0))
        rev_joint.CreateAxisAttr().Set("Z")

        # Separate bodies connected by a revolute joint, outside any articulation
        body_c = UsdGeom.Xform.Define(stage, "/World/BodyC")
        UsdPhysics.RigidBodyAPI.Apply(body_c.GetPrim())
        body_c.AddTranslateOp().Set(Gf.Vec3d(5, 0, 0))
        col_c = UsdGeom.Cube.Define(stage, "/World/BodyC/Collision")
        UsdPhysics.CollisionAPI.Apply(col_c.GetPrim())

        body_d = UsdGeom.Xform.Define(stage, "/World/BodyD")
        UsdPhysics.RigidBodyAPI.Apply(body_d.GetPrim())
        body_d.AddTranslateOp().Set(Gf.Vec3d(6, 0, 0))
        col_d = UsdGeom.Cube.Define(stage, "/World/BodyD/Collision")
        UsdPhysics.CollisionAPI.Apply(col_d.GetPrim())

        orphan_joint = UsdPhysics.RevoluteJoint.Define(stage, "/World/OrphanJoint")
        orphan_joint.CreateBody0Rel().SetTargets([body_c.GetPath()])
        orphan_joint.CreateBody1Rel().SetTargets([body_d.GetPath()])
        orphan_joint.CreateLocalPos0Attr().Set(Gf.Vec3f(0.5, 0, 0))
        orphan_joint.CreateLocalPos1Attr().Set(Gf.Vec3f(-0.5, 0, 0))
        orphan_joint.CreateLocalRot0Attr().Set(Gf.Quatf(1, 0, 0, 0))
        orphan_joint.CreateLocalRot1Attr().Set(Gf.Quatf(1, 0, 0, 0))
        orphan_joint.CreateAxisAttr().Set("Z")

        # A standalone world joint must also remain an orphan when another
        # authored articulation is present in the stage.
        body_e = UsdGeom.Cube.Define(stage, "/World/BodyE")
        UsdPhysics.RigidBodyAPI.Apply(body_e.GetPrim())
        UsdPhysics.CollisionAPI.Apply(body_e.GetPrim())
        body_e.AddTranslateOp().Set(Gf.Vec3d(8, 0, 0))
        root_slide = UsdPhysics.PrismaticJoint.Define(stage, "/World/RootSlide")
        root_slide.CreateBody1Rel().SetTargets([body_e.GetPath()])
        root_slide.CreateLocalPos0Attr().Set(Gf.Vec3f(0, 0, 0))
        root_slide.CreateLocalPos1Attr().Set(Gf.Vec3f(0, 0, 0))
        root_slide.CreateLocalRot0Attr().Set(Gf.Quatf(1, 0, 0, 0))
        root_slide.CreateLocalRot1Attr().Set(Gf.Quatf(1, 0, 0, 0))
        root_slide.CreateAxisAttr().Set("X")

        builder = newton.ModelBuilder()
        builder.add_usd(stage)

        self.assertIn("/World/Arm/RevoluteJoint", builder.joint_label)
        self.assertIn("/World/OrphanJoint", builder.joint_label)
        self.assertIn("/World/RootSlide", builder.joint_label)

        art_idx = builder.joint_label.index("/World/Arm/RevoluteJoint")
        orphan_idx = builder.joint_label.index("/World/OrphanJoint")
        self.assertEqual(builder.joint_type[art_idx], newton.JointType.REVOLUTE)
        self.assertEqual(builder.joint_type[orphan_idx], newton.JointType.REVOLUTE)

        # orphan joint stays without an articulation
        self.assertEqual(builder.joint_articulation[orphan_idx], -1)
        root_slide_idx = builder.joint_label.index("/World/RootSlide")
        self.assertEqual(builder.joint_type[root_slide_idx], newton.JointType.PRISMATIC)
        self.assertEqual(builder.joint_parent[root_slide_idx], -1)
        # a world joint of a body outside the authored articulation gets its own articulation
        root_slide_articulation = builder.joint_articulation[root_slide_idx]
        self.assertNotIn(root_slide_articulation, (-1, builder.joint_articulation[art_idx]))

        model = builder.finalize(skip_validation_joints=True)
        self.assertEqual(model.body_count, 5)

    @requires("pxr.Usd")
    def test_stray_joint_does_not_strip_unrelated_floating_bodies(self):
        """Preserve base joints for unrelated floating bodies when importing a stray joint.

        Regression test for issue #3002.
        """
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        def define_body(path, pos):
            body = UsdGeom.Cube.Define(stage, path)
            UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
            # CollisionAPI gives the body positive mass so it is eligible for a base joint.
            UsdPhysics.CollisionAPI.Apply(body.GetPrim())
            body.AddTranslateOp().Set(Gf.Vec3d(*pos))
            return body

        define_body("/World/FreeBody", (0, 0, 0))

        prop_a = define_body("/World/PropA", (5, 0, 0))
        prop_b = define_body("/World/PropB", (6, 0, 0))
        stray = UsdPhysics.FixedJoint.Define(stage, "/World/StrayFixedJoint")
        stray.CreateBody0Rel().SetTargets([prop_a.GetPath()])
        stray.CreateBody1Rel().SetTargets([prop_b.GetPath()])
        stray.CreateLocalPos0Attr().Set(Gf.Vec3f(0, 0, 0))
        stray.CreateLocalPos1Attr().Set(Gf.Vec3f(0, 0, 0))
        stray.CreateLocalRot0Attr().Set(Gf.Quatf(1, 0, 0, 0))
        stray.CreateLocalRot1Attr().Set(Gf.Quatf(1, 0, 0, 0))

        builder = newton.ModelBuilder()
        builder.add_usd(stage)

        self.assertEqual(builder.body_count, 3)

        free_idx = builder.body_label.index("/World/FreeBody")
        self.assertIn(free_idx, builder.joint_child)
        free_joint = builder.joint_child.index(free_idx)
        self.assertEqual(builder.joint_type[free_joint], JointType.FREE)
        self.assertNotEqual(builder.joint_articulation[free_joint], -1)

        # The authored joint must remain orphaned (no articulation), unchanged by the fix.
        stray_joint = builder.joint_label.index("/World/StrayFixedJoint")
        self.assertEqual(builder.joint_type[stray_joint], JointType.FIXED)
        self.assertEqual(builder.joint_articulation[stray_joint], -1)

    @requires("pxr.Usd")
    def test_body_to_world_fixed_joint(self):
        """Import a body-to-world PhysicsFixedJoint as FIXED without creating an articulation."""
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        # Main articulation: two bodies with a revolute joint.
        arm = UsdGeom.Xform.Define(stage, "/World/Arm")
        UsdPhysics.ArticulationRootAPI.Apply(arm.GetPrim())

        base = UsdGeom.Xform.Define(stage, "/World/Arm/Base")
        UsdPhysics.RigidBodyAPI.Apply(base.GetPrim())
        base.AddTranslateOp().Set(Gf.Vec3d(0, 0, 0))
        col_base = UsdGeom.Cube.Define(stage, "/World/Arm/Base/Collision")
        UsdPhysics.CollisionAPI.Apply(col_base.GetPrim())

        link1 = UsdGeom.Xform.Define(stage, "/World/Arm/Link1")
        UsdPhysics.RigidBodyAPI.Apply(link1.GetPrim())
        link1.AddTranslateOp().Set(Gf.Vec3d(1, 0, 0))
        col_link1 = UsdGeom.Cube.Define(stage, "/World/Arm/Link1/Collision")
        UsdPhysics.CollisionAPI.Apply(col_link1.GetPrim())

        rev = UsdPhysics.RevoluteJoint.Define(stage, "/World/Arm/RevJoint")
        rev.CreateBody0Rel().SetTargets([base.GetPath()])
        rev.CreateBody1Rel().SetTargets([link1.GetPath()])
        rev.CreateLocalPos0Attr().Set(Gf.Vec3f(0.5, 0, 0))
        rev.CreateLocalPos1Attr().Set(Gf.Vec3f(-0.5, 0, 0))
        rev.CreateLocalRot0Attr().Set(Gf.Quatf(1, 0, 0, 0))
        rev.CreateLocalRot1Attr().Set(Gf.Quatf(1, 0, 0, 0))
        rev.CreateAxisAttr().Set("Z")

        # world_link: a rigid body fixed-jointed to the world (body0 unset = world).
        wl = UsdGeom.Xform.Define(stage, "/World/WorldLink")
        UsdPhysics.RigidBodyAPI.Apply(wl.GetPrim())
        wl.AddTranslateOp().Set(Gf.Vec3d(0, 0, 0))
        col_wl = UsdGeom.Cube.Define(stage, "/World/WorldLink/Collision")
        UsdPhysics.CollisionAPI.Apply(col_wl.GetPrim())

        fixed = UsdPhysics.FixedJoint.Define(stage, "/World/WorldLink/FixedJoint")
        fixed.CreateBody1Rel().SetTargets([wl.GetPath()])
        fixed.CreateLocalPos0Attr().Set(Gf.Vec3f(0, 0, 0))
        fixed.CreateLocalPos1Attr().Set(Gf.Vec3f(0, 0, 0))
        fixed.CreateLocalRot0Attr().Set(Gf.Quatf(1, 0, 0, 0))
        fixed.CreateLocalRot1Attr().Set(Gf.Quatf(1, 0, 0, 0))

        builder = newton.ModelBuilder()
        builder.add_usd(stage)

        # 3 bodies: Base, Link1, WorldLink.
        self.assertEqual(builder.body_count, 3)
        self.assertEqual(builder.articulation_count, 2)

        wl_body_idx = builder.body_label.index("/World/WorldLink")
        wl_joint_idx = next(i for i in range(builder.joint_count) if builder.joint_child[i] == wl_body_idx)

        # world_link must have a FIXED joint, not a FREE joint.
        self.assertEqual(builder.joint_type[wl_joint_idx], newton.JointType.FIXED)
        # Parent is -1 (world).
        self.assertEqual(builder.joint_parent[wl_joint_idx], -1)
        rev_joint_idx = builder.joint_label.index("/World/Arm/RevJoint")
        arm_art = builder.joint_articulation[rev_joint_idx]
        self.assertNotEqual(arm_art, -1)
        # The world-fixed joint gets its own articulation next to the authored arm.
        self.assertNotIn(builder.joint_articulation[wl_joint_idx], (-1, arm_art))

        # Model must finalize without errors (no orphan joint issues).
        model = builder.finalize()
        self.assertEqual(model.body_count, 3)

    @requires("pxr.Usd")
    def test_orphan_world_fixed_joint_respects_env_offset_and_xform(self):
        """Preserve environment offsets and spawn transforms for orphan body-to-world fixed joints."""
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        local_pose0 = wp.transform(wp.vec3(0.1, 0.2, 0.3), wp.quat(0.0, 0.0, 0.7071068, 0.7071068))  # 90deg about z
        local_pose1 = wp.transform(wp.vec3(-0.2, 0.05, 0.4), wp.quat(0.7071068, 0.0, 0.0, 0.7071068))  # 90deg about x

        for side in ["body0", "body1"]:  # Test the world being on either body0 or body1
            with self.subTest(side=side):
                stage = Usd.Stage.CreateInMemory()
                UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
                UsdPhysics.Scene.Define(stage, "/physicsScene")

                env = UsdGeom.Xform.Define(stage, "/World/env")
                env.AddTranslateOp().Set(Gf.Vec3d(100.0, 200.0, 0.0))

                link = UsdGeom.Xform.Define(stage, "/World/env/PinnedLink")
                UsdPhysics.RigidBodyAPI.Apply(link.GetPrim())

                fixed = UsdPhysics.FixedJoint.Define(stage, "/World/env/PinnedLink/FixedJoint")
                if side == "body0":
                    fixed.CreateBody0Rel().SetTargets([link.GetPath()])
                else:
                    fixed.CreateBody1Rel().SetTargets([link.GetPath()])
                p0, q0 = local_pose0.p, local_pose0.q
                p1, q1 = local_pose1.p, local_pose1.q
                fixed.CreateLocalPos0Attr().Set(Gf.Vec3f(float(p0[0]), float(p0[1]), float(p0[2])))
                fixed.CreateLocalRot0Attr().Set(Gf.Quatf(float(q0[3]), float(q0[0]), float(q0[1]), float(q0[2])))
                fixed.CreateLocalPos1Attr().Set(Gf.Vec3f(float(p1[0]), float(p1[1]), float(p1[2])))
                fixed.CreateLocalRot1Attr().Set(Gf.Quatf(float(q1[3]), float(q1[0]), float(q1[1]), float(q1[2])))

                builder = newton.ModelBuilder()
                builder.add_usd(stage, xform=wp.transform(wp.vec3(5.0, 0.0, 0.0), wp.quat_identity()))

                link_idx = builder.body_label.index("/World/env/PinnedLink")
                joint_idx = builder.joint_label.index("/World/env/PinnedLink/FixedJoint")
                self.assertEqual(builder.articulation_label, ["/World/env/PinnedLink"])
                self.assertEqual(builder.joint_type[joint_idx], newton.JointType.FIXED)
                self.assertEqual(builder.joint_parent[joint_idx], -1)
                self.assertEqual(builder.joint_articulation[joint_idx], 0)

                # Check the fixed joint frame by validating the joint_X_c.
                expected_X_c = local_pose0 if side == "body0" else local_pose1
                joint_X_c = builder.joint_X_c[joint_idx]
                assert_np_equal(np.array(joint_X_c.p), np.array(expected_X_c.p), tol=1e-4)
                # Compare rotations by the angle between them (q and -q are equal).
                q_err = joint_X_c.q * wp.quat_inverse(expected_X_c.q)
                self.assertLessEqual(2.0 * math.acos(min(1.0, abs(q_err[3]))), 1e-4)

                # Check that the body is imported at spawn * USD child world pose
                # (env origin + spawn translation, identity rotation).
                body_q = builder.body_q[link_idx]
                assert_np_equal(np.array(body_q.p), np.array([105.0, 200.0, 0.0]), tol=1e-4)
                q_err = body_q.q * wp.quat_inverse(wp.quat_identity())
                self.assertLessEqual(2.0 * math.acos(min(1.0, abs(q_err[3]))), 1e-4)

                model = builder.finalize()
                self.assertEqual(model.articulation_count, 1)

    @requires("pxr.Usd")
    def test_collapse_fixed_joints_preserves_orphan_joints(self):
        """Preserve orphan joints and their bodies when collapsing fixed joints."""
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        # Three bodies connected by revolute joints, NO articulation root
        body_a = UsdGeom.Xform.Define(stage, "/World/BodyA")
        UsdPhysics.RigidBodyAPI.Apply(body_a.GetPrim())
        body_a.AddTranslateOp().Set(Gf.Vec3d(0, 0, 0))
        col_a = UsdGeom.Cube.Define(stage, "/World/BodyA/Collision")
        UsdPhysics.CollisionAPI.Apply(col_a.GetPrim())

        body_b = UsdGeom.Xform.Define(stage, "/World/BodyB")
        UsdPhysics.RigidBodyAPI.Apply(body_b.GetPrim())
        body_b.AddTranslateOp().Set(Gf.Vec3d(1, 0, 0))
        col_b = UsdGeom.Cube.Define(stage, "/World/BodyB/Collision")
        UsdPhysics.CollisionAPI.Apply(col_b.GetPrim())

        body_c = UsdGeom.Xform.Define(stage, "/World/BodyC")
        UsdPhysics.RigidBodyAPI.Apply(body_c.GetPrim())
        body_c.AddTranslateOp().Set(Gf.Vec3d(2, 0, 0))
        col_c = UsdGeom.Cube.Define(stage, "/World/BodyC/Collision")
        UsdPhysics.CollisionAPI.Apply(col_c.GetPrim())

        # Revolute: BodyA -> BodyB (body-to-body, no world connection)
        rev1 = UsdPhysics.RevoluteJoint.Define(stage, "/World/RevJoint1")
        rev1.CreateBody0Rel().SetTargets([body_a.GetPath()])
        rev1.CreateBody1Rel().SetTargets([body_b.GetPath()])
        rev1.CreateLocalPos0Attr().Set(Gf.Vec3f(0.5, 0, 0))
        rev1.CreateLocalPos1Attr().Set(Gf.Vec3f(-0.5, 0, 0))
        rev1.CreateLocalRot0Attr().Set(Gf.Quatf(1, 0, 0, 0))
        rev1.CreateLocalRot1Attr().Set(Gf.Quatf(1, 0, 0, 0))
        rev1.CreateAxisAttr().Set("Z")

        # Revolute: BodyB -> BodyC
        rev2 = UsdPhysics.RevoluteJoint.Define(stage, "/World/RevJoint2")
        rev2.CreateBody0Rel().SetTargets([body_b.GetPath()])
        rev2.CreateBody1Rel().SetTargets([body_c.GetPath()])
        rev2.CreateLocalPos0Attr().Set(Gf.Vec3f(0.5, 0, 0))
        rev2.CreateLocalPos1Attr().Set(Gf.Vec3f(-0.5, 0, 0))
        rev2.CreateLocalRot0Attr().Set(Gf.Quatf(1, 0, 0, 0))
        rev2.CreateLocalRot1Attr().Set(Gf.Quatf(1, 0, 0, 0))
        rev2.CreateAxisAttr().Set("Z")

        builder = newton.ModelBuilder()
        builder.add_usd(stage, collapse_fixed_joints=True)

        # All three bodies and both revolute joints must survive collapse
        self.assertEqual(builder.body_count, 3)
        self.assertEqual(builder.joint_count, 2)
        self.assertIn("/World/RevJoint1", builder.joint_label)
        self.assertIn("/World/RevJoint2", builder.joint_label)

    @requires("pxr.Usd")
    @_expect_jointless_articulation_warning
    def test_import_articulation_parent_offset(self):
        """Combine articulation parent offsets with the import transform."""
        from pxr import Usd

        usd_text = """#usda 1.0
(
    upAxis = "Z"
)
def "World"
{
    def Xform "Env_0"
    {
        double3 xformOp:translate = (0, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]

        def Xform "Robot" (
            apiSchemas = ["PhysicsArticulationRootAPI"]
        )
        {
            def Xform "Body" (
                apiSchemas = ["PhysicsRigidBodyAPI"]
            )
            {
                double3 xformOp:translate = (0, 0, 0)
                uniform token[] xformOpOrder = ["xformOp:translate"]
            }
        }
    }

    def Xform "Env_1"
    {
        double3 xformOp:translate = (2.5, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]

        def Xform "Robot" (
            apiSchemas = ["PhysicsArticulationRootAPI"]
        )
        {
            def Xform "Body" (
                apiSchemas = ["PhysicsRigidBodyAPI"]
            )
            {
                double3 xformOp:translate = (0, 0, 0)
                uniform token[] xformOpOrder = ["xformOp:translate"]
            }
        }
    }
}
"""
        stage = Usd.Stage.CreateInMemory()
        stage.GetRootLayer().ImportFromString(usd_text)

        builder = newton.ModelBuilder()
        results = builder.add_usd(stage, xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()))

        body_0 = results["path_body_map"]["/World/Env_0/Robot/Body"]
        body_1 = results["path_body_map"]["/World/Env_1/Robot/Body"]

        pos_0 = np.array(builder.body_q[body_0].p)
        pos_1 = np.array(builder.body_q[body_1].p)

        np.testing.assert_allclose(pos_0, np.array([0.0, 0.0, 1.0]), atol=1e-5)
        np.testing.assert_allclose(pos_1, np.array([2.5, 0.0, 1.0]), atol=1e-5)

    @requires("pxr.Usd")
    def test_import_scale_ops_units_resolve(self):
        """Combine authored and unitsResolve scale operations for collider dimensions."""
        from pxr import Usd

        usd_text = """#usda 1.0
(
    upAxis = "Z"
)
def PhysicsScene "physicsScene"
{
}
def Xform "World"
{
    def Xform "Body" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI"]
    )
    {
        def Xform "Scaled"
        {
            float3 xformOp:scale = (2, 2, 2)
            double xformOp:rotateX:unitsResolve = 90
            double3 xformOp:scale:unitsResolve = (0.01, 0.01, 0.01)
            uniform token[] xformOpOrder = ["xformOp:scale", "xformOp:rotateX:unitsResolve", "xformOp:scale:unitsResolve"]

            def Cube "Collision" (
                prepend apiSchemas = ["PhysicsCollisionAPI"]
            )
            {
                double size = 2
            }
        }
    }
}
"""
        stage = Usd.Stage.CreateInMemory()
        stage.GetRootLayer().ImportFromString(usd_text)

        builder = newton.ModelBuilder()
        results = builder.add_usd(stage)

        shape_id = results["path_shape_map"]["/World/Body/Scaled/Collision"]
        assert_np_equal(np.array(builder.shape_scale[shape_id]), np.array([0.02, 0.02, 0.02]), tol=1e-5)

    @requires("pxr.Usd")
    def test_import_scale_ops_nested_xforms(self):
        """Combine nested transform scales for collider dimensions."""
        from pxr import Usd

        usd_text = """#usda 1.0
(
    upAxis = "Z"
)
def PhysicsScene "physicsScene"
{
}
def Xform "World"
{
    def Xform "Body" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI"]
    )
    {
        def Xform "Parent"
        {
            float3 xformOp:scale = (2, 3, 4)
            uniform token[] xformOpOrder = ["xformOp:scale"]

            def Xform "Child"
            {
                float3 xformOp:scale = (0.5, 2, 1.5)
                uniform token[] xformOpOrder = ["xformOp:scale"]

                def Cube "Collision" (
                    prepend apiSchemas = ["PhysicsCollisionAPI"]
                )
                {
                    double size = 2
                }
            }
        }
    }
}
"""
        stage = Usd.Stage.CreateInMemory()
        stage.GetRootLayer().ImportFromString(usd_text)

        builder = newton.ModelBuilder()
        results = builder.add_usd(stage)

        shape_id = results["path_shape_map"]["/World/Body/Parent/Child/Collision"]
        assert_np_equal(np.array(builder.shape_scale[shape_id]), np.array([1.0, 6.0, 6.0]), tol=1e-5)

    def test_import_sphere_scale_uniformity_tolerance(self):
        """Treat scales within a relative tolerance as uniform, and larger spreads as non-uniform."""
        # The single-precision transform decomposition emits these for an exactly uniform
        # scale composed through a nested transform chain; they differ by one float32 ULP.
        self.assertTrue(_is_uniform_scale((0.9999999403953552, 0.9999999403953552, 1.0)))
        self.assertTrue(_is_uniform_scale((0.9999999403953552, 1.0, 0.9999999403953552)))
        self.assertTrue(_is_uniform_scale((1.0, 1.0, 1.0)))
        self.assertTrue(_is_uniform_scale((0.0, 0.0, 0.0)))
        # Genuinely non-uniform scales must still be reported.
        self.assertFalse(_is_uniform_scale((1.0, 1.0, 2.0)))
        self.assertFalse(_is_uniform_scale((1.0, 1.0, 1.001)))

    @requires("pxr.Usd")
    def test_import_sphere_near_uniform_scale_does_not_warn(self):
        """Import spheres whose scale is uniform to within float32 round-off without warning.

        Both the collision and the visual code path guard against non-uniform sphere scaling.
        A scale that is exactly uniform in the source asset can still reach those guards with
        its components a ULP apart, which an exact equality comparison reports as non-uniform.
        """
        from pxr import Usd

        usd_text = """#usda 1.0
(
    upAxis = "Z"
)
def PhysicsScene "physicsScene"
{
}
def Xform "World"
{
    def Xform "Body" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI"]
    )
    {
        def Sphere "NearUniformCollision" (
            prepend apiSchemas = ["PhysicsCollisionAPI"]
        )
        {
            double radius = 0.5
            float3 xformOp:scale = (0.99999994, 0.99999994, 1)
            uniform token[] xformOpOrder = ["xformOp:scale"]
        }

        def Sphere "NearUniformVisual"
        {
            double radius = 0.5
            double3 xformOp:translate = (2, 0, 0)
            float3 xformOp:scale = (0.99999994, 0.99999994, 1)
            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]
        }
    }
}
"""
        stage = Usd.Stage.CreateInMemory()
        stage.GetRootLayer().ImportFromString(usd_text)

        builder = newton.ModelBuilder()
        with self.assertNoLogs("newton", level="WARNING"):
            builder.add_usd(stage)

    @requires("pxr.Usd")
    def test_import_sphere_non_uniform_scale_warns(self):
        """Warn, and name the prim, when a sphere really is scaled non-uniformly."""
        from pxr import Usd

        usd_text = """#usda 1.0
(
    upAxis = "Z"
)
def PhysicsScene "physicsScene"
{
}
def Xform "World"
{
    def Xform "Body" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI"]
    )
    {
        def Sphere "SquashedCollision" (
            prepend apiSchemas = ["PhysicsCollisionAPI"]
        )
        {
            double radius = 0.5
            float3 xformOp:scale = (1, 1, 2)
            uniform token[] xformOpOrder = ["xformOp:scale"]
        }
    }
}
"""
        stage = Usd.Stage.CreateInMemory()
        stage.GetRootLayer().ImportFromString(usd_text)

        builder = newton.ModelBuilder()
        with self.assertLogs("newton", level="WARNING") as logs:
            builder.add_usd(stage)

        output = "\n".join(logs.output)
        self.assertIn("Non-uniform scaling of spheres", output)
        self.assertIn("/World/Body/SquashedCollision", output)

    @requires("pxr.Usd")
    def test_import_articulation_no_visuals(self):
        """Import the ant articulation with collision shapes but no visuals or sites."""
        builder = newton.ModelBuilder()

        results = builder.add_usd(
            os.path.join(os.path.dirname(__file__), "assets", "ant.usda"),
            collapse_fixed_joints=True,
            load_sites=False,
            load_visual_shapes=False,
        )
        self.assertEqual(builder.body_count, 9)
        self.assertEqual(builder.shape_count, 13)
        self.assertEqual(len(builder.shape_label), len(set(builder.shape_label)))
        self.assertEqual(len(builder.body_label), len(set(builder.body_label)))
        self.assertEqual(len(builder.joint_label), len(set(builder.joint_label)))
        # 8 joints + 1 free joint for the root body
        self.assertEqual(builder.joint_count, 9)
        self.assertEqual(builder.joint_dof_count, 14)
        self.assertEqual(builder.joint_coord_count, 15)
        self.assertEqual(builder.joint_type, [newton.JointType.FREE] + [newton.JointType.REVOLUTE] * 8)
        self.assertEqual(len(results["path_body_map"]), 9)
        self.assertEqual(len(results["path_shape_map"]), 13)

        collision_shapes = [
            i for i in range(builder.shape_count) if builder.shape_flags[i] & newton.ShapeFlags.COLLIDE_SHAPES
        ]
        self.assertEqual(len(collision_shapes), 13)

    @requires("pxr.Usd", "scipy")
    def test_import_articulation_with_mesh(self):
        """Import an articulation containing a mesh without errors."""
        builder = newton.ModelBuilder()

        _ = builder.add_usd(
            os.path.join(os.path.dirname(__file__), "assets", "simple_articulation_with_mesh.usda"),
            collapse_fixed_joints=True,
        )

    @requires("pxr.Usd")
    def test_import_revolute_articulation(self):
        """Connect body0 to the world when a fixed joint has no body1.

        This tests the behavior where:
        - Normally: body0 is parent, body1 is child
        - When body1 is missing: body0 becomes child, world (-1) becomes parent

        The test USD file contains a FixedJoint inside CenterPivot that only
        specifies body0 (itself) but no body1, which should result in the joint
        connecting CenterPivot to the world.
        """
        builder = newton.ModelBuilder()

        results = builder.add_usd(
            os.path.join(os.path.dirname(__file__), "assets", "revolute_articulation.usda"),
            collapse_fixed_joints=False,  # Don't collapse to see all joints
        )

        # The articulation has 2 bodies
        self.assertEqual(builder.body_count, 2)
        self.assertEqual(set(builder.body_label), {"/Articulation/Arm", "/Articulation/CenterPivot"})

        # Should have 2 joints:
        # 1. Fixed joint with only body0 specified (CenterPivot to world)
        # 2. Revolute joint between CenterPivot and Arm (normal joint with both bodies)
        self.assertEqual(builder.joint_count, 2)

        # Find joints by their keys to make test robust to ordering changes
        fixed_joint_idx = builder.joint_label.index("/Articulation/CenterPivot/FixedJoint")
        revolute_joint_idx = builder.joint_label.index("/Articulation/Arm/RevoluteJoint")

        # Verify joint types
        self.assertEqual(builder.joint_type[revolute_joint_idx], newton.JointType.REVOLUTE)
        self.assertEqual(builder.joint_type[fixed_joint_idx], newton.JointType.FIXED)

        # The key test: verify the FixedJoint connects CenterPivot to world
        # because body1 was missing in the USD file
        self.assertEqual(builder.joint_parent[fixed_joint_idx], -1)  # Parent is world (-1)
        # Child should be CenterPivot (which was body0 in the USD)
        center_pivot_idx = builder.body_label.index("/Articulation/CenterPivot")
        self.assertEqual(builder.joint_child[fixed_joint_idx], center_pivot_idx)

        # Verify the import results mapping
        self.assertEqual(len(results["path_body_map"]), 2)
        self.assertEqual(len(results["path_shape_map"]), 1)


if __name__ == "__main__":
    unittest.main()
