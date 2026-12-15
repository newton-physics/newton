# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import unittest
import warnings
from contextlib import nullcontext
from itertools import product

import numpy as np
import warp as wp

import newton
from newton.solvers import SolverFeatherstone, SolverMuJoCo, SolverSemiImplicit, SolverSteel
from newton.solvers.experimental.coupled import ModelView, SolverCoupled
from newton.tests.unittest_utils import (
    MUJOCO_MODULES,
    add_function_test,
    get_cuda_test_devices,
    get_test_devices,
    requires,
)
from newton.usd import SchemaResolverMjc, SchemaResolverNewton

# Construction arguments of each solver on the CPU.
CPU_SOLVER_KWARGS = {
    SolverFeatherstone: {},
    SolverSemiImplicit: {},
    SolverMuJoCo: {"use_mujoco_cpu": True},
    SolverSteel: {},
}


def _slider_builder(*, register=False):
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    if register:
        SolverMuJoCo.register_custom_attributes(builder)
    builder.add_mjcf("""<mujoco>
      <compiler angle="radian"/>
      <worldbody><body name="slider">
        <joint type="slide" axis="1 0 0" ref="0.1" springref="0.35" stiffness="2"/>
        <geom type="sphere" size="0.1" mass="1"/>
      </body></worldbody>
    </mujoco>""")
    return builder


class TestJointSprings(unittest.TestCase):
    def test_import_without_solver_registration(self):
        """Import passive springs into core fields without explicit solver registration."""
        model = _slider_builder().finalize(device="cpu")
        np.testing.assert_allclose(model.joint_stiffness.numpy(), [2.0])
        np.testing.assert_allclose(model.joint_rest_q.numpy(), [0.25])

    def test_config_names_and_preload(self):
        """Keep spring preload outside limits while exposing the canonical target names."""
        cfg = newton.ModelBuilder.JointDofConfig(
            stiffness=3.0, rest_q=2.0, target_q=0.2, target_qd=0.4, limit_lower=-1.0, limit_upper=1.0
        )
        self.assertEqual(cfg.rest_q, 2.0)
        self.assertEqual(cfg.target_q, 0.2)
        with self.assertWarns(DeprecationWarning):
            self.assertEqual(cfg.target_pos, cfg.target_q)
        with self.assertWarns(DeprecationWarning):
            cfg.target_vel = 0.8
        self.assertEqual(cfg.target_qd, 0.8)

    def test_mjcf_reference_units_and_defaults(self):
        """Convert scalar references once, including an omitted spring reference."""
        for angle, ref, springref, expected in (
            ("degree", 30.0, 45.0, np.pi / 12),
            ("radian", 0.4, 0.7, 0.3),
            ("degree", 30.0, None, -np.pi / 6),
        ):
            with self.subTest(angle=angle, springref=springref):
                spring = f'springref="{springref}"' if springref is not None else ""
                builder = newton.ModelBuilder()
                builder.add_mjcf(f'''<mujoco><compiler angle="{angle}"/><worldbody><body>
                    <joint type="hinge" ref="{ref}" {spring} stiffness="3"/>
                    <geom type="sphere" size="0.1" mass="1"/>
                </body></worldbody></mujoco>''')
                model = builder.finalize(device="cpu")
                np.testing.assert_allclose(model.joint_rest_q.numpy(), [expected], atol=1e-7)
                np.testing.assert_allclose(model.joint_stiffness.numpy(), [3])

    def test_mjcf_hinge_to_ball_spring_conversion(self):
        """Report lost scalar spring references during the optional hinge-to-ball approximation."""
        builder = newton.ModelBuilder()
        with self.assertWarnsRegex(UserWarning, "identity spring rest orientation") as warning:
            builder.add_mjcf(
                """<mujoco><worldbody><body>
                    <joint axis="1 0 0" ref="10" stiffness="2"/>
                    <joint axis="0 1 0" ref="20" stiffness="2"/>
                    <joint axis="0 0 1" ref="30" stiffness="2"/>
                    <geom type="sphere" size="0.1" mass="1"/>
                </body></worldbody></mujoco>""",
                convert_3d_hinge_to_ball_joints=True,
            )
        self.assertEqual(warning.filename, __file__)
        model = builder.finalize(device="cpu")
        np.testing.assert_allclose(model.joint_rest_q.numpy(), [0, 0, 0, 1])
        np.testing.assert_allclose(model.joint_stiffness.numpy(), [2, 2, 2])

    def test_mjcf_scaled_spring_rest_coordinates(self):
        """Scale imported linear spring rest coordinates while preserving angular coordinates."""
        for scale in (0.25, 2.0):
            with self.subTest(scale=scale):
                builder = newton.ModelBuilder()
                builder.add_mjcf(
                    """<mujoco><compiler angle="degree"/><worldbody><body>
                        <joint type="slide" axis="1 0 0" ref="0.1" springref="0.35" stiffness="2"/>
                        <joint type="hinge" axis="0 0 1" ref="30" springref="45" stiffness="3"/>
                        <geom type="sphere" size="0.1" mass="1"/>
                    </body></worldbody></mujoco>""",
                    scale=scale,
                )
                model = builder.finalize(device="cpu")
                np.testing.assert_allclose(model.joint_rest_q.numpy(), [0.25 * scale, np.pi / 12], atol=1e-7)

    def test_mjcf_hinge_to_ball_without_springs(self):
        """Avoid spring approximation warnings for hinges without passive stiffness."""
        builder = newton.ModelBuilder()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            builder.add_mjcf(
                """<mujoco><worldbody><body>
                    <joint axis="1 0 0" ref="10"/>
                    <joint axis="0 1 0" ref="20"/>
                    <joint axis="0 0 1" ref="30"/>
                    <geom type="sphere" size="0.1" mass="1"/>
                </body></worldbody></mujoco>""",
                convert_3d_hinge_to_ball_joints=True,
            )
        np.testing.assert_allclose(builder.joint_rest_q, [0, 0, 0, 1])

    @requires("pxr.Usd", "newton_usd_schemas")
    def test_usd_without_solver_registration(self):
        """Read MuJoCo USD spring properties into core fields without solver registration."""
        from pxr import Sdf, Usd, UsdPhysics

        for angle, ref, springref, rest in (("degree", 30, 45, np.pi / 12), ("radian", 0.4, 0.7, 0.3)):
            for register, merged in ((False, False), (True, False), (False, True), (True, True)):
                with self.subTest(angle=angle, register=register, merged=merged):
                    stage = Usd.Stage.CreateInMemory()
                    stage.GetRootLayer().ImportFromString(f'''#usda 1.0
                    def PhysicsScene "scene" (prepend apiSchemas = ["MjcSceneAPI"]) {{
                        uniform token mjc:compiler:angle = "{angle}"
                    }}
                    def Xform "root" (prepend apiSchemas = ["PhysicsArticulationRootAPI"]) {{
                        def Cube "body" (prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]) {{
                            float physics:mass = 1
                            float3 physics:diagonalInertia = (0.01, 0.01, 0.01)
                            double size = 0.1
                        }}
                        def PhysicsRevoluteJoint "hinge" (prepend apiSchemas = ["MjcJointAPI"]) {{
                            rel physics:body1 = </root/body>
                            token physics:axis = "Z"
                            float physics:lowerLimit = -30
                            float physics:upperLimit = 30
                            float mjc:ref = {ref}
                            float mjc:springref = {springref}
                            double mjc:stiffness = 3
                        }}
                    }}''')
                    if merged:
                        slide = UsdPhysics.PrismaticJoint.Define(stage, "/root/slide")
                        slide.CreateBody1Rel().SetTargets(["/root/body"])
                        slide.CreateAxisAttr().Set("X")
                        prim = slide.GetPrim()
                        prim.AddAppliedSchema("MjcJointAPI")
                        prim.CreateAttribute("mjc:stiffness", Sdf.ValueTypeNames.Double).Set(5)
                        prim.CreateAttribute("mjc:ref", Sdf.ValueTypeNames.Float).Set(0.1)
                        prim.CreateAttribute("mjc:springref", Sdf.ValueTypeNames.Float).Set(0.3)
                    builder = newton.ModelBuilder()
                    if register:
                        SolverMuJoCo.register_custom_attributes(builder)
                    with warnings.catch_warnings():
                        warnings.simplefilter("error", DeprecationWarning)
                        if register and not merged:
                            builder.add_usd(stage)
                        else:
                            builder.add_usd(stage, schema_resolvers=[SchemaResolverMjc(), SchemaResolverNewton()])
                        model = builder.finalize(device="cpu")
                    np.testing.assert_allclose(model.joint_stiffness.numpy(), [5, 3] if merged else [3])
                    np.testing.assert_allclose(model.joint_rest_q.numpy(), [0.2, rest] if merged else [rest], atol=1e-6)
                    offset = np.deg2rad(ref) if angle == "degree" else ref
                    np.testing.assert_allclose(model.joint_limit_lower.numpy()[-1], -np.pi / 6 - offset, atol=1e-6)
                    np.testing.assert_allclose(model.joint_limit_upper.numpy()[-1], np.pi / 6 - offset, atol=1e-6)

    @requires("pxr.Usd", "newton_usd_schemas")
    def test_usd_subtree_import_uses_stage_scene_angle_units(self):
        """Resolve MuJoCo angle units from the stage scene when the imported subtree has none.

        Units come from scenes on the composed stage, not from uncomposed referenced prims.
        """
        from pxr import Sdf, Usd, UsdPhysics

        def scene(angle):
            units = f'uniform token mjc:compiler:angle = "{angle}"' if angle is not None else ""
            return (
                f'def PhysicsScene "physicsScene" (prepend apiSchemas = ["MjcSceneAPI"]) {{\n'
                f"{units}\nfloat physics:gravityMagnitude = 3.0\n}}"
            )

        cases = [
            (f"{angle}-{register}-{merged}", scene(angle), [], angle, register, merged)
            for angle in ("degree", "radian", None)
            for register in (False, True)
            for merged in ((False, True) if angle == "radian" else (False,))
        ]
        cases.append(("no-scene", "", [], "degree", False, False))
        # Explicitly ignored scenes stay ignored, and scenes below instanceable prims are found.
        ignored_scene = f'def Xform "Ignored" {{\n{scene("radian")}\n}}'
        cases.append(("ignored", ignored_scene, ["/Ignored"], "degree", True, False))
        # An end-anchored pattern can match an ancestor without matching the scene itself.
        cases.append(("ignored-anchored-ancestor", ignored_scene, ["/Ignored(?:_[^/]+)?$"], "degree", True, False))
        cases.append(("ignored-scene", ignored_scene, ["/Ignored.*/physicsScene$"], "degree", True, False))
        ignored_degree = f'def Xform "Ignored" {{\n{scene("degree")}\n}}'
        later_radian = f'def Xform "Later" {{\n{scene("radian")}\n}}'
        scenes = f"{ignored_degree}\n{later_radian}"
        cases.extend(
            [
                ("ignored-anchored-next", scenes, ["/Ignored(?:_[^/]+)?$"], "radian", True, False),
                ("selected-subtree", scene("radian"), [], "degree", True, False),
                ("ignored-subtree", scene("radian"), ["/World/root/localScene.*"], "radian", True, False),
                ("full-stage", scene("radian"), [], "radian", True, False),
                ("full-stage-skips-ignored", scenes, ["/Ignored.*"], "radian", True, False),
                (
                    "full-stage-all-ignored",
                    f"{ignored_scene}\n{later_radian}",
                    ["/Ignored.*", "/Later.*"],
                    "degree",
                    True,
                    False,
                ),
            ]
        )
        instanced = f"""class Xform "Prototype" {{\n{scene("radian")}\n}}
        def Xform "Instance" (\ninstanceable = true\nprepend references = </Prototype>\n) {{\n}}"""
        cases.append(("instanced", instanced, [], "radian", True, False))
        instanced_degree = f"""class Xform "Prototype" {{\n{scene("degree")}\n}}
        def Xform "Instance" (\ninstanceable = true\nprepend references = </Prototype>\n) {{\n}}
        def Xform "Later" {{\n{scene("radian")}\n}}"""
        cases.append(("instanced-first", instanced_degree, [], "degree", True, False))
        for name, scene_layer, ignore_paths, angle, register, merged in cases:
            ref, springref, rest = (0.4, 0.7, 0.3) if angle == "radian" else (30, 45, np.pi / 12)
            with self.subTest(case=name):
                stage = Usd.Stage.CreateInMemory()
                stage.GetRootLayer().ImportFromString(f"""#usda 1.0
                {scene_layer}
                def Xform "World" {{
                    def Xform "root" (prepend apiSchemas = ["PhysicsArticulationRootAPI"]) {{
                        def Cube "body" (prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]) {{
                            float physics:mass = 1
                            float3 physics:diagonalInertia = (0.01, 0.01, 0.01)
                            double size = 0.1
                        }}
                        def PhysicsRevoluteJoint "hinge" (prepend apiSchemas = ["MjcJointAPI"]) {{
                            rel physics:body1 = </World/root/body>
                            token physics:axis = "Z"
                            float physics:lowerLimit = -30
                            float physics:upperLimit = 30
                            float mjc:ref = {ref}
                            float mjc:springref = {springref}
                            double mjc:stiffness = 3
                        }}
                    }}
                }}""")
                if name in ("selected-subtree", "ignored-subtree"):
                    local_scene = UsdPhysics.Scene.Define(stage, "/World/root/localScene")
                    local_scene.CreateGravityMagnitudeAttr(5.0)
                    local_prim = local_scene.GetPrim()
                    local_prim.AddAppliedSchema("MjcSceneAPI")
                    local_prim.CreateAttribute("mjc:compiler:angle", Sdf.ValueTypeNames.Token).Set("degree")
                if merged:
                    slide = UsdPhysics.PrismaticJoint.Define(stage, "/World/root/slide")
                    slide.CreateBody1Rel().SetTargets(["/World/root/body"])
                    slide.CreateAxisAttr().Set("X")
                    prim = slide.GetPrim()
                    prim.AddAppliedSchema("MjcJointAPI")
                    prim.CreateAttribute("mjc:stiffness", Sdf.ValueTypeNames.Double).Set(5)
                    prim.CreateAttribute("mjc:ref", Sdf.ValueTypeNames.Float).Set(0.1)
                    prim.CreateAttribute("mjc:springref", Sdf.ValueTypeNames.Float).Set(0.3)
                builder = newton.ModelBuilder(gravity=(0.0, 0.0, -4.0))
                if register:
                    SolverMuJoCo.register_custom_attributes(builder)
                result = builder.add_usd(
                    stage,
                    root_path="/" if name.startswith("full-stage") else "/World/root",
                    ignore_paths=ignore_paths,
                    schema_resolvers=[SchemaResolverMjc(), SchemaResolverNewton()],
                )
                expected_scene_path = {
                    "selected-subtree": "/World/root/localScene",
                    "full-stage": "/physicsScene",
                    "full-stage-skips-ignored": "/Later/physicsScene",
                }.get(name)
                self.assertEqual(result["physics_scene_path"], expected_scene_path)
                if expected_scene_path is None:
                    self.assertEqual(result["scene_attributes"], {})
                    self.assertIsNone(result["physics_dt"])
                    np.testing.assert_allclose(builder.gravity, (0.0, 0.0, -4.0))
                else:
                    self.assertEqual(result["scene_attributes"]["mjc:compiler:angle"], angle)
                    self.assertIsNotNone(result["physics_dt"])
                    self.assertAlmostEqual(
                        float(wp.length(builder.gravity)), 5.0 if name == "selected-subtree" else 3.0, places=5
                    )
                model = builder.finalize(device="cpu")
                np.testing.assert_allclose(model.joint_rest_q.numpy(), [0.2, rest] if merged else [rest], atol=1e-6)
                offset = ref if angle == "radian" else np.deg2rad(ref)
                np.testing.assert_allclose(model.joint_limit_lower.numpy()[-1], -np.pi / 6 - offset, atol=1e-6)
                np.testing.assert_allclose(model.joint_limit_upper.numpy()[-1], np.pi / 6 - offset, atol=1e-6)

    def test_legacy_spring_runtime_compatibility(self):
        """Keep stiffness edits live through the warning alias."""
        model = _slider_builder(register=True).finalize(device="cpu")
        view = ModelView(model, "spring")
        view.joint_stiffness = wp.clone(model.joint_stiffness)
        for owner in (model, view):
            with self.subTest(owner=type(owner).__name__):
                with self.assertWarnsRegex(DeprecationWarning, "joint_stiffness") as warning:
                    self.assertIs(owner.mujoco.dof_passive_stiffness, owner.joint_stiffness)
                self.assertEqual(warning.filename, __file__)
                with self.assertWarns(DeprecationWarning):
                    owner.mujoco.dof_passive_stiffness.assign([4.0])
                np.testing.assert_array_equal(owner.joint_stiffness.numpy(), [4.0])
                with self.assertWarns(DeprecationWarning):
                    owner.mujoco.dof_passive_stiffness = [5.0]
                np.testing.assert_array_equal(owner.joint_stiffness.numpy(), [5.0])
        view.joint_stiffness.assign([7.0])
        namespace = view.mujoco
        del owner, view
        with self.assertWarns(DeprecationWarning), self.assertRaises(ReferenceError):
            namespace.dof_passive_stiffness = [9.0]
        np.testing.assert_array_equal(model.joint_stiffness.numpy(), [5.0])
        self.assertTrue(model._attribute_spec("mujoco:dof_passive_stiffness").deprecated)
        self.assertNotIn("mujoco:dof_passive_stiffness", dict(model._iter_attribute_specs()))
        self.assertIsNone(model._attribute_spec("mujoco:dof_springref"))

    def test_legacy_springref_alias(self):
        """Alias springref to joint_rest_q only when both share layout and values."""
        for ball in (False, True):
            with self.subTest(ball=ball):
                builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
                SolverMuJoCo.register_custom_attributes(builder)
                body = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)), label="arm/link")
                joint = builder.add_joint_prismatic(-1, body, stiffness=2.0, rest_q=0.3, label="arm/slide")
                joints = [joint]
                if ball:
                    child = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
                    joints.append(builder.add_joint_ball(body, child))
                builder.add_articulation(joints, label="arm")
                model = builder.finalize(device="cpu")
                if ball:
                    self.assertFalse(hasattr(model.mujoco, "dof_springref"))
                    continue
                view = ModelView(model, "spring")
                for owner in (model, view):
                    with self.assertWarnsRegex(DeprecationWarning, "joint_rest_q") as warning:
                        self.assertIs(owner.mujoco.dof_springref, owner.joint_rest_q)
                    self.assertEqual(warning.filename, __file__)
                view.joint_rest_q = wp.array([0.25], dtype=wp.float32, device="cpu")
                with self.assertWarns(DeprecationWarning):
                    self.assertIs(view.mujoco.dof_springref, view.joint_rest_q)
                with self.assertWarns(DeprecationWarning):
                    model.mujoco.dof_springref = [0.5]
                np.testing.assert_allclose(model.joint_rest_q.numpy(), [0.5])
                articulations = newton.selection.ArticulationView(model, "arm")
                with self.assertWarns(DeprecationWarning) as warning:
                    rest = articulations.get_attribute("mujoco.dof_springref", model)
                self.assertEqual(warning.filename, __file__)
                np.testing.assert_allclose(rest.numpy().ravel(), [0.5])

    def test_builder_composition_and_coordinate_layout(self):
        """Preserve spring data through fixed-joint collapse and world replication with quaternion joints."""
        builder = newton.ModelBuilder()
        root = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
        free = builder.add_joint_free(root)
        ball_body = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
        ball = builder.add_joint_ball(root, ball_body)
        fixed_body = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
        fixed = builder.add_joint_fixed(ball_body, fixed_body)
        slider_body = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
        slider = builder.add_joint_prismatic(fixed_body, slider_body, stiffness=4.0, rest_q=0.6)
        rod_body = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
        rod_rest = wp.quat_from_axis_angle(wp.normalize(wp.vec3(1, 2, 3)), 0.4)
        rod = builder.add_joint_rod(slider_body, rod_body, rest_rotation=rod_rest)
        builder.add_articulation([free, ball, fixed, slider, rod])
        builder.collapse_fixed_joints()
        expected_rest = np.array([0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0.6, 0, 0, 0, *rod_rest])
        combined = newton.ModelBuilder()
        combined.replicate(builder, 2)
        model = combined.finalize(device="cpu")
        self.assertEqual(model.joint_rest_q.shape, model.joint_q.shape)
        np.testing.assert_allclose(model.joint_rest_q.numpy(), np.tile(expected_rest, 2))
        np.testing.assert_allclose(model.joint_stiffness.numpy(), np.tile([0] * 9 + [4] + [0] * 6, 2))

    def test_target_keyword_alias_conflicts(self):
        """Accept deprecated targets and reject contradictory old and new keyword values."""
        with self.assertWarns(DeprecationWarning):
            cfg = newton.ModelBuilder.JointDofConfig(target_pos=0.4, target_vel=0.8)
        self.assertEqual(cfg.target_q, 0.4)
        self.assertEqual(cfg.target_qd, 0.8)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            with self.assertRaisesRegex(ValueError, "Conflicting target_q"):
                newton.ModelBuilder.JointDofConfig(target_q=0.0, target_pos=0.4)
        for method in ("add_joint_revolute", "add_joint_prismatic"):
            builder = newton.ModelBuilder()
            body = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
            with self.assertWarns(DeprecationWarning):
                joint = getattr(builder, method)(-1, body, target_pos=0.4, target_vel=0.8)
            builder.add_articulation([joint])
            model = builder.finalize(device="cpu")
            np.testing.assert_allclose(model.joint_target_q.numpy(), [0.4])
            np.testing.assert_allclose(model.joint_target_qd.numpy(), [0.8])

    def test_explicit_zero_rest_conflicts(self):
        """Distinguish an authored zero from an omitted rest value during legacy conversion."""
        for use_default, springref in product((False, True), (0.2, 0.5)):
            with self.subTest(use_default=use_default, springref=springref):
                builder = newton.ModelBuilder()
                SolverMuJoCo.register_custom_attributes(builder)
                if use_default:
                    builder.default_joint_cfg.rest_q = 0.0
                parent = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
                body = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
                fixed = builder.add_joint_fixed(-1, parent)
                joint = builder.add_joint_prismatic(
                    parent,
                    body,
                    rest_q=None if use_default else 0.0,
                    custom_attributes={"mujoco:dof_ref": 0.2, "mujoco:dof_springref": springref},
                )
                builder.add_articulation([fixed, joint])
                builder.collapse_fixed_joints()
                combined = newton.ModelBuilder()
                combined.replicate(builder, 2)
                with self.assertWarns(DeprecationWarning):
                    if springref == 0.5:
                        with self.assertRaisesRegex(ValueError, "Conflicting core joint spring value"):
                            combined.finalize(device="cpu")
                    else:
                        model = combined.finalize(device="cpu")
                        np.testing.assert_allclose(model.joint_rest_q.numpy(), [0.0, 0.0], atol=1e-7)

    @requires(*MUJOCO_MODULES)
    def test_imported_core_edits_are_authoritative(self):
        """Allow core edits after registered import and preserve the rest pose when only ref changes."""
        builder = _slider_builder(register=True)
        builder.joint_stiffness[0] = 5.0
        builder.joint_rest_q[0] = 0.6
        model = builder.finalize(device="cpu")
        solver = SolverMuJoCo(model, use_mujoco_cpu=True)
        model.mujoco.dof_ref.assign([0.4])
        solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_PROPERTIES)
        np.testing.assert_allclose(model.joint_rest_q.numpy(), [0.6])
        np.testing.assert_allclose(solver.mj_model.qpos_spring, [1.0], atol=1e-6)
        np.testing.assert_allclose(solver.mj_model.jnt_stiffness, [5.0])

    @requires(*MUJOCO_MODULES)
    def test_legacy_authored_values_and_conflicts(self):
        """Convert legacy inputs once, preserve them through replication, and reject core conflicts."""
        for conflict in (None, "stiffness", "rest_q"):
            builder = newton.ModelBuilder()
            SolverMuJoCo.register_custom_attributes(builder)
            body = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
            joint = builder.add_joint_revolute(
                -1,
                body,
                stiffness=5 if conflict == "stiffness" else 0,
                rest_q=0.25 if conflict == "rest_q" else None,
                custom_attributes={
                    "mujoco:dof_passive_stiffness": 3.0,
                    "mujoco:dof_springref": 0.7,
                    "mujoco:dof_ref": 0.2,
                },
            )
            builder.add_articulation([joint])
            if conflict:
                with (
                    self.assertWarns(DeprecationWarning),
                    self.assertRaisesRegex(ValueError, "Conflicting core joint spring"),
                ):
                    builder.finalize(device="cpu")
            else:
                with self.assertWarnsRegex(DeprecationWarning, "joint_stiffness") as warning:
                    model = builder.finalize(device="cpu")
                self.assertEqual(warning.filename, __file__)
                np.testing.assert_allclose(model.joint_stiffness.numpy(), [3])
                np.testing.assert_allclose(model.joint_rest_q.numpy(), [0.5])
                solver = SolverMuJoCo(model, use_mujoco_cpu=True)
                model.mujoco.dof_ref.assign([0.3])
                solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_PROPERTIES)
                np.testing.assert_allclose(model.joint_rest_q.numpy(), [0.5], atol=1e-7)
                np.testing.assert_allclose(solver.mj_model.qpos_spring, [0.8], atol=1e-7)
                combined = newton.ModelBuilder()
                combined.replicate(builder, 2)
                with self.assertWarns(DeprecationWarning):
                    replicated = combined.finalize(device="cpu")
                np.testing.assert_allclose(replicated.joint_stiffness.numpy(), [3, 3])
                np.testing.assert_allclose(replicated.joint_rest_q.numpy(), [0.5, 0.5], atol=1e-7)

    @requires(*MUJOCO_MODULES)
    def test_legacy_springref_default(self):
        """Default legacy springref to zero without changing core-authored rest coordinates."""
        for joint_type, legacy, rest_q in product(("revolute", "prismatic"), (False, True), (None, 0.0, 0.4)):
            with self.subTest(joint_type=joint_type, legacy=legacy, rest_q=rest_q):
                builder = newton.ModelBuilder()
                SolverMuJoCo.register_custom_attributes(builder)
                ball_body = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
                builder.add_articulation([builder.add_joint_ball(-1, ball_body)])
                body = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
                attributes = {"mujoco:dof_ref": 0.2}
                if legacy:
                    attributes["mujoco:dof_passive_stiffness"] = 3.0
                joint = getattr(builder, "add_joint_" + joint_type)(
                    -1, body, stiffness=0 if legacy else 3, rest_q=rest_q, custom_attributes=attributes
                )
                builder.add_articulation([joint])
                expected_rest = (-0.2 if legacy else 0.0) if rest_q is None else rest_q
                with self.assertWarns(DeprecationWarning) if legacy else nullcontext():
                    model = builder.finalize(device="cpu")
                np.testing.assert_allclose(model.joint_rest_q.numpy(), [0, 0, 0, 1, expected_rest], atol=1e-7)
                solver = SolverMuJoCo(model, use_mujoco_cpu=True)
                np.testing.assert_allclose(solver.mj_model.qpos_spring[-1], expected_rest + 0.2, atol=1e-7)
                combined = newton.ModelBuilder()
                combined.replicate(builder, 2)
                with self.assertWarns(DeprecationWarning) if legacy else nullcontext():
                    replicated = combined.finalize(device="cpu")
                np.testing.assert_allclose(
                    replicated.joint_rest_q.numpy(), np.tile([0, 0, 0, 1, expected_rest], 2), atol=1e-7
                )

    @requires("pxr.Usd", "newton_usd_schemas", *MUJOCO_MODULES)
    def test_usd_legacy_springref_default(self):
        """Preserve MuJoCo's omitted springref with default USD schema resolvers."""
        from pxr import Usd

        stage = Usd.Stage.CreateInMemory()
        stage.GetRootLayer().ImportFromString("""#usda 1.0
        def Xform "root" {
            def Cube "body" (prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]) {
                float physics:mass = 1
                float3 physics:diagonalInertia = (0.01, 0.01, 0.01)
                double size = 0.1
            }
            def PhysicsPrismaticJoint "slider" (prepend apiSchemas = ["MjcJointAPI"]) {
                rel physics:body1 = </root/body>
                token physics:axis = "X"
                float mjc:ref = 0.2
                double mjc:stiffness = 3
            }
        }""")
        builder = newton.ModelBuilder()
        SolverMuJoCo.register_custom_attributes(builder)
        builder.add_usd(stage)
        builder.add_articulation([0])
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            model = builder.finalize(device="cpu")
        np.testing.assert_allclose(model.joint_stiffness.numpy(), [3])
        np.testing.assert_allclose(model.joint_rest_q.numpy(), [-0.2], atol=1e-7)
        solver = SolverMuJoCo(model, use_mujoco_cpu=True)
        np.testing.assert_allclose(solver.mj_model.qpos_spring, [0], atol=1e-7)


class TestJointSpringDynamics(unittest.TestCase):
    def _check_imported_spring_force(self, solver_cls, **kwargs):
        model = _slider_builder(register=True).finalize(device="cpu")
        solver = solver_cls(model, **kwargs)
        state, out = model.state(), model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state)
        solver.step(state, out, model.control(), None, 0.001)
        newton.eval_ik(model, out, out.joint_q, out.joint_qd)
        np.testing.assert_allclose(out.joint_qd.numpy(), [0.0005], rtol=1e-4, atol=1e-7)

    def test_imported_spring_force(self):
        """Accelerate an undriven unit-mass slider using its imported spring."""
        for solver_cls, kwargs in CPU_SOLVER_KWARGS.items():
            if solver_cls is not SolverMuJoCo:
                with self.subTest(solver=solver_cls.__name__):
                    self._check_imported_spring_force(solver_cls, **kwargs)

    @requires(*MUJOCO_MODULES)
    def test_imported_spring_force_mujoco(self):
        """Accelerate an undriven unit-mass slider using its imported spring in MuJoCo."""
        self._check_imported_spring_force(SolverMuJoCo, **CPU_SOLVER_KWARGS[SolverMuJoCo])

    @requires(*MUJOCO_MODULES)
    def test_coupled_spring_updates(self):
        """Apply core rest edits to compacted solvers with core or legacy builder inputs."""
        for solver_cls, legacy in product(CPU_SOLVER_KWARGS, (False, True)):
            with self.subTest(solver=solver_cls.__name__, legacy=legacy):
                builder = newton.ModelBuilder(gravity=(0, 0, 0))
                SolverMuJoCo.register_custom_attributes(builder)
                builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)))
                body = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
                attributes = {"mujoco:dof_ref": 0.1}
                if legacy:
                    attributes.update({"mujoco:dof_passive_stiffness": 2, "mujoco:dof_springref": 0.35})
                joint = builder.add_joint_prismatic(
                    -1,
                    body,
                    stiffness=0 if legacy else 2,
                    rest_q=None if legacy else 0.25,
                    custom_attributes=attributes,
                )
                builder.add_articulation([joint])
                with self.assertWarns(DeprecationWarning) if legacy else nullcontext():
                    model = builder.finalize(device="cpu")

                def factory(view, solver_cls=solver_cls):
                    return solver_cls(view, **CPU_SOLVER_KWARGS[solver_cls])

                solver = SolverCoupled(
                    model, entries=[SolverCoupled.Entry(name="slider", solver=factory, bodies=[body], joints=[joint])]
                )
                stiffness = model.joint_stiffness.numpy()
                stiffness[-1] = 4.0
                if legacy:
                    with self.assertWarns(DeprecationWarning):
                        model.mujoco.dof_passive_stiffness.assign(stiffness)
                else:
                    model.joint_stiffness.assign(stiffness)
                if solver_cls == SolverMuJoCo:
                    compact_view = solver._entries["slider"].view
                    with self.assertWarns(DeprecationWarning):
                        self.assertIs(compact_view.mujoco.dof_passive_stiffness, compact_view.joint_stiffness)
                    with self.assertWarns(DeprecationWarning):
                        compact_view.mujoco.dof_passive_stiffness = [3.0]
                    np.testing.assert_allclose(model.joint_stiffness.numpy()[-1], 4.0)
                rest = model.joint_rest_q.numpy()
                rest[-1] = 0.5
                model.joint_rest_q.assign(rest)
                solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_PROPERTIES)
                state, out = model.state(), model.state()
                newton.eval_fk(model, model.joint_q, model.joint_qd, state)
                solver.step(state, out, model.control(), None, 0.001)
                newton.eval_ik(model, out, out.joint_q, out.joint_qd)
                np.testing.assert_allclose(out.joint_qd.numpy()[-1], 0.002, atol=1e-7)

    def test_passive_spring_preload_and_drive(self):
        """Apply passive spring and damping forces independently of drive suppression at a joint limit."""
        for solver_cls, joint_type, outside in product(
            (SolverFeatherstone, SolverSemiImplicit), ("revolute", "prismatic"), (False, True)
        ):
            with self.subTest(solver=solver_cls.__name__, joint_type=joint_type, outside=outside):
                builder = newton.ModelBuilder(gravity=(0, 0, 0))
                body = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)), lock_inertia=True)
                joint = getattr(builder, "add_joint_" + joint_type)(
                    -1,
                    body,
                    stiffness=2,
                    rest_q=2,
                    damping=0.5,
                    target_q=0.5,
                    target_qd=0.0,
                    target_ke=3,
                    target_kd=0,
                    limit_lower=-1,
                    limit_upper=1,
                    limit_ke=0,
                    limit_kd=0,
                )
                builder.add_articulation([joint])
                q = 1.2 if outside else 0.2
                builder.joint_q[0] = q
                builder.joint_qd[0] = 0.1
                model = builder.finalize(device="cpu")
                solver = solver_cls(model, angular_damping=0.0)
                state, out = model.state(), model.state()
                newton.eval_fk(model, model.joint_q, model.joint_qd, state)
                solver.step(state, out, model.control(), None, 0.001)
                newton.eval_ik(model, out, out.joint_q, out.joint_qd)
                force = 2 * (2 - q) - 0.5 * 0.1 + (0 if outside else 3 * (0.5 - q))
                np.testing.assert_allclose(out.joint_qd.numpy(), [0.1 + 0.001 * force], atol=1e-6)

    @requires(*MUJOCO_MODULES)
    def test_d6_springs_after_quaternion_joint(self):
        """Index D6 rest coordinates correctly after a ball joint changes the coordinate offset."""
        for solver_cls, kwargs in CPU_SOLVER_KWARGS.items():
            with self.subTest(solver=solver_cls.__name__):
                builder = newton.ModelBuilder(gravity=(0, 0, 0))
                ball = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)), lock_inertia=True)
                builder.add_articulation([builder.add_joint_ball(-1, ball)])
                body = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)), lock_inertia=True)
                joint = builder.add_joint_d6(
                    -1,
                    body,
                    linear_axes=[
                        newton.ModelBuilder.JointDofConfig(axis=newton.Axis.X, stiffness=2, rest_q=0.3),
                        newton.ModelBuilder.JointDofConfig(axis=newton.Axis.Y, stiffness=4, rest_q=0.2),
                    ],
                    angular_axes=[
                        newton.ModelBuilder.JointDofConfig(axis=newton.Axis.X, stiffness=2, rest_q=0.1),
                        newton.ModelBuilder.JointDofConfig(axis=newton.Axis.Y, stiffness=4, rest_q=-0.2),
                        newton.ModelBuilder.JointDofConfig(axis=newton.Axis.Z, stiffness=5, rest_q=0.3),
                    ],
                )
                builder.add_articulation([joint])
                model = builder.finalize(device="cpu")
                solver = solver_cls(model, **kwargs)
                state, out = model.state(), model.state()
                newton.eval_fk(model, model.joint_q, model.joint_qd, state)
                solver.step(state, out, model.control(), None, 0.001)
                newton.eval_ik(model, out, out.joint_q, out.joint_qd)
                np.testing.assert_allclose(
                    out.joint_qd.numpy()[3:], [0.0006, 0.0008, 0.0002, -0.0008, 0.0015], atol=1e-7
                )

    def test_spring_parameter_gradients(self):
        """Differentiate a slider's acceleration with respect to its stiffness and rest coordinate."""
        model = _slider_builder().finalize(device="cpu", requires_grad=True)
        solver = SolverFeatherstone(model)
        state, out = model.state(), model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state)
        with wp.Tape() as tape:
            solver.step(state, out, model.control(), None, 0.001)
        tape.backward(grads={out.joint_qd: wp.ones(1, dtype=float, device="cpu")})
        np.testing.assert_allclose(model.joint_stiffness.grad.numpy(), [0.00025], atol=1e-7)
        np.testing.assert_allclose(model.joint_rest_q.grad.numpy(), [0.002], atol=1e-7)

    @requires(*MUJOCO_MODULES)
    def test_spring_equilibrium(self):
        """Keep scalar joints at their spring rest coordinates without installing drives."""
        for solver_cls, joint_type in product(CPU_SOLVER_KWARGS, ("revolute", "prismatic")):
            with self.subTest(solver=solver_cls.__name__, joint_type=joint_type):
                builder = newton.ModelBuilder(gravity=(0, 0, 0))
                body = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)), lock_inertia=True)
                joint = getattr(builder, "add_joint_" + joint_type)(-1, body, stiffness=3, rest_q=0.4)
                builder.add_articulation([joint])
                builder.joint_q[0] = 0.4
                model = builder.finalize(device="cpu")
                solver = solver_cls(model, **CPU_SOLVER_KWARGS[solver_cls])
                state, out = model.state(), model.state()
                newton.eval_fk(model, model.joint_q, model.joint_qd, state)
                solver.step(state, out, model.control(), None, 0.001)
                newton.eval_ik(model, out, out.joint_q, out.joint_qd)
                np.testing.assert_allclose(out.joint_q.numpy(), [0.4], atol=1e-7)
                np.testing.assert_allclose(out.joint_qd.numpy(), [0.0], atol=1e-7)


def test_angular_spring_quaternion_sign_and_preload(test, device):
    """Preserve scalar preload and quaternion-sign invariance while reusing each joint model."""
    for joint_type in ("revolute", "d6"):
        builder = newton.ModelBuilder(gravity=(0, 0, 0))
        body = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)), lock_inertia=True)
        if joint_type == "revolute":
            joint = builder.add_joint_revolute(-1, body, axis=newton.Axis.Z, stiffness=10.0)
        else:
            joint = builder.add_joint_d6(
                -1,
                body,
                angular_axes=[newton.ModelBuilder.JointDofConfig(axis=newton.Axis.Z, stiffness=10.0)],
            )
        builder.add_articulation([joint])
        model = builder.finalize(device=device)
        solver = SolverSemiImplicit(model, angular_damping=0.0)
        state, out = model.state(), model.state()
        control = model.control()
        for negative, (angle, rest) in product((False, True), ((0.4, 0.4), (-2.8, 3.0), (2.8, -3.0), (0.4, 7.0))):
            with test.subTest(joint_type=joint_type, negative=negative, angle=angle, rest=rest):
                model.joint_rest_q.assign([rest])
                state.joint_q.assign([angle])
                state.joint_qd.zero_()
                state.clear_forces()
                newton.eval_fk(model, state.joint_q, state.joint_qd, state)
                if negative:
                    poses = state.body_q.numpy()
                    poses[:, 3:] *= -1.0
                    state.body_q.assign(poses)
                solver.step(state, out, control, None, 0.001)
                newton.eval_ik(model, out, out.joint_q, out.joint_qd)
                np.testing.assert_allclose(out.joint_qd.numpy(), [0.01 * (rest - angle)], atol=1e-6)


@requires(*MUJOCO_MODULES)
def test_cuda_graph_runtime_updates(test, device):
    """Apply core spring updates to already captured solver steps."""
    for solver_cls in (SolverFeatherstone, SolverSemiImplicit, SolverMuJoCo, SolverSteel):
        with test.subTest(solver=solver_cls.__name__):
            model = _slider_builder(register=True).finalize(device=device)
            kwargs = {"use_mujoco_cpu": False} if solver_cls == SolverMuJoCo else {}
            solver = solver_cls(model, **kwargs)
            state, out = model.state(), model.state()
            newton.eval_fk(model, model.joint_q, model.joint_qd, state)
            control = model.control()
            solver.step(state, out, control, None, 0.001)
            with wp.ScopedCapture(device=model.device) as capture:
                solver.step(state, out, control, None, 0.001)
            model.joint_stiffness.assign([4.0])
            model.joint_rest_q.assign([0.5])
            solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_PROPERTIES)
            wp.capture_launch(capture.graph)
            newton.eval_ik(model, out, out.joint_q, out.joint_qd)
            np.testing.assert_allclose(out.joint_qd.numpy(), [0.002], atol=2e-6)
            model.joint_rest_q.assign([0.75])
            solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_PROPERTIES)
            wp.capture_launch(capture.graph)
            newton.eval_ik(model, out, out.joint_q, out.joint_qd)
            np.testing.assert_allclose(out.joint_qd.numpy(), [0.003], atol=2e-6)


add_function_test(
    TestJointSpringDynamics,
    "test_angular_spring_quaternion_sign_and_preload",
    test_angular_spring_quaternion_sign_and_preload,
    devices=get_test_devices(),
)
add_function_test(
    TestJointSpringDynamics,
    "test_cuda_graph_runtime_updates",
    test_cuda_graph_runtime_updates,
    devices=get_cuda_test_devices(),
)


if __name__ == "__main__":
    unittest.main()
