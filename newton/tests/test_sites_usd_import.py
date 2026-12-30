# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Tests for site parsing from USD files."""

import unittest

import numpy as np
import warp as wp

import newton
from newton import GeoType, ShapeFlags
from newton.sensors import SensorCamera
from newton.tests.unittest_utils import requires


@requires("pxr.Usd")
class TestUSDSiteImport(unittest.TestCase):
    """Test parsing sites from USD files."""

    def _create_usd_stage(self, usd_content: str):
        """Create a USD stage in memory from the given content.

        Uses ImportFromString() instead of programmatic stage construction to allow
        applying unregistered API schemas (like MjcSiteAPI) without requiring schema plugins.
        """
        from pxr import Usd

        stage = Usd.Stage.CreateInMemory()
        stage.GetRootLayer().ImportFromString(usd_content)
        return stage

    def test_parse_simple_site(self):
        """Test parsing a simple site from USD."""
        usd_content = """#usda 1.0
(
    upAxis = "Z"
)

def Xform "World"
{
    def Xform "link1" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
    )
    {
        float physics:mass = 1.0
        float3 physics:diagonalInertia = (0.1, 0.1, 0.1)

        def Sphere "sensor_site" (
            prepend apiSchemas = ["MjcSiteAPI"]
        )
        {
            double radius = 0.02
            double3 xformOp:translate = (0.1, 0, 0)
            uniform token[] xformOpOrder = ["xformOp:translate"]
        }

        def Cube "visual" (
            prepend apiSchemas = ["PhysicsCollisionAPI"]
        )
        {
            double size = 0.2
        }
    }
}
"""
        stage = self._create_usd_stage(usd_content)

        builder = newton.ModelBuilder()
        builder.add_usd(stage)
        model = builder.finalize()

        # Find site
        shape_flags = model.shape_flags.numpy()
        shape_keys = model.shape_label
        shape_types = model.shape_type.numpy()

        site_idx = None
        for i in range(model.shape_count):
            if "sensor_site" in shape_keys[i] and (shape_flags[i] & ShapeFlags.SITE):
                site_idx = i
                break

        self.assertIsNotNone(site_idx, "Site not found")
        self.assertEqual(shape_types[site_idx], GeoType.SPHERE)

        # Check transform
        xform = wp.transform(*model.shape_transform.numpy()[site_idx])
        pos = wp.transform_get_translation(xform)
        np.testing.assert_allclose([pos[0], pos[1], pos[2]], [0.1, 0, 0], atol=1e-5)

    def test_site_visibility_and_purpose(self):
        """USD draw policy must not change site identity or physical properties."""
        from pxr import Sdf, UsdGeom, UsdShade

        for schema in ("NewtonSiteAPI", "MjcSiteAPI"):
            with self.subTest(schema=schema), wp.ScopedDevice("cpu"):
                stage = self._create_usd_stage(
                    """#usda 1.0
def Xform "World" {
    def Xform "body" (prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]) {
        float physics:mass = 1.0
        float3 physics:diagonalInertia = (0.1, 0.1, 0.1)
    }
}
"""
                )
                root = "/World/body"
                hidden_parent = UsdGeom.Xform.Define(stage, root + "/hidden_parent")
                hidden_parent.CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
                guide_parent = UsdGeom.Xform.Define(stage, root + "/guide_parent")
                guide_parent.CreatePurposeAttr().Set(UsdGeom.Tokens.guide)

                cases = (
                    ("visible", UsdGeom.Sphere, None, None, True),
                    ("proxy", UsdGeom.Sphere, UsdGeom.Tokens.proxy, None, True),
                    ("hidden", UsdGeom.Sphere, None, UsdGeom.Tokens.invisible, False),
                    ("guide", UsdGeom.Cube, UsdGeom.Tokens.guide, None, False),
                    ("render", UsdGeom.Capsule, UsdGeom.Tokens.render, None, False),
                    ("hidden_parent/child", UsdGeom.Cylinder, None, UsdGeom.Tokens.inherited, False),
                    ("guide_parent/child", UsdGeom.Cone, None, None, False),
                    ("guide_parent/proxy", UsdGeom.Sphere, UsdGeom.Tokens.proxy, None, True),
                    ("plane", UsdGeom.Plane, None, None, True),
                    ("guide_parent/plane", UsdGeom.Plane, None, None, False),
                    ("hidden_parent/mesh", UsdGeom.Mesh, None, None, False),
                    ("guide_parent/mesh", UsdGeom.Mesh, None, None, False),
                )
                expected = {}
                for name, geometry, purpose, visibility, visible in cases:
                    path = root + "/" + name
                    geom = geometry.Define(stage, path)
                    geom.GetPrim().SetMetadata("apiSchemas", Sdf.TokenListOp.Create(prependedItems=[schema]))
                    if purpose is not None:
                        geom.CreatePurposeAttr().Set(purpose)
                    if visibility is not None:
                        geom.CreateVisibilityAttr().Set(visibility)
                    expected[path] = visible
                    if geometry == UsdGeom.Mesh:
                        geom.CreatePointsAttr().Set([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)])
                        geom.CreateFaceVertexCountsAttr().Set([3, 3])
                        geom.CreateFaceVertexIndicesAttr().Set([0, 1, 2, 0, 2, 3])
                        if name == "guide_parent/mesh":
                            subset = UsdGeom.Subset.Define(stage, path + "/subset")
                            subset.CreateElementTypeAttr().Set(UsdGeom.Tokens.face)
                            subset.CreateFamilyNameAttr().Set("materialBind")
                            subset.CreateIndicesAttr().Set([0])
                            material = UsdShade.Material.Define(stage, "/World/material")
                            UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(material)
                            expected[path + "/subset"] = visible

                builder = newton.ModelBuilder()
                result = builder.add_usd(stage, load_visual_shapes=False)
                model = builder.finalize(device="cpu")
                flags = model.shape_flags.numpy()
                self.assertAlmostEqual(float(model.body_mass.numpy()[0]), 1.0)
                for path, visible in expected.items():
                    with self.subTest(path=path):
                        index = result["path_shape_map"][path]
                        self.assertTrue(flags[index] & ShapeFlags.SITE)
                        self.assertEqual(bool(flags[index] & ShapeFlags.VISIBLE), visible)
                        self.assertFalse(flags[index] & ShapeFlags.COLLIDE_SHAPES)
                        self.assertFalse(flags[index] & ShapeFlags.COLLIDE_PARTICLES)
                        self.assertEqual(builder.shape_collision_group[index], 0)

                no_sites = newton.ModelBuilder()
                no_sites.add_usd(stage, load_sites=False, load_visual_shapes=False)
                self.assertFalse(any(flags & ShapeFlags.SITE for flags in no_sites.shape_flags))

    def test_hidden_sites_do_not_occlude_cameras_and_remain_frames(self):
        """Multiple camera views see through hidden sites, which still provide sensor frames."""
        from pxr import Gf, Sdf, UsdGeom

        with wp.ScopedDevice("cpu"):
            stage = self._create_usd_stage(
                """#usda 1.0
(
    upAxis = "Z"
)
def Xform "World" {
    def Xform "body" (prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]) {
        float physics:mass = 1.0
        float3 physics:diagonalInertia = (0.1, 0.1, 0.1)
    }
}
"""
            )
            root = "/World/body"
            UsdGeom.Xform.Define(stage, root + "/hidden_parent").CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
            UsdGeom.Xform.Define(stage, root + "/guide_parent").CreatePurposeAttr().Set(UsdGeom.Tokens.guide)
            cases = (
                ("guide", "MjcSiteAPI", "guide", None, False),
                ("hidden_parent/child", "NewtonSiteAPI", None, None, False),
                ("hidden", "MjcSiteAPI", None, "invisible", False),
                ("visible", "NewtonSiteAPI", "proxy", None, True),
                ("guide_parent/child", "NewtonSiteAPI", None, None, False),
            )
            for i, (name, schema, purpose, visibility, _) in enumerate(cases):
                site = UsdGeom.Sphere.Define(stage, root + "/" + name)
                site.GetPrim().SetMetadata("apiSchemas", Sdf.TokenListOp.Create(prependedItems=[schema]))
                site.CreateRadiusAttr().Set(0.5)
                site.AddTranslateOp().Set(Gf.Vec3d(3 * i, 0, -2))
                if purpose is not None:
                    site.CreatePurposeAttr().Set(purpose)
                if visibility is not None:
                    site.CreateVisibilityAttr().Set(visibility)
                background = UsdGeom.Sphere.Define(stage, root + f"/background_{i}")
                background.CreateRadiusAttr().Set(0.5)
                background.AddTranslateOp().Set(Gf.Vec3d(3 * i, 0, -4))

            builder = newton.ModelBuilder()
            path_map = builder.add_usd(stage)["path_shape_map"]
            model = builder.finalize(device="cpu")
            state = model.state()
            camera = SensorCamera(model)
            rays = SensorCamera.compute_camera_rays_pinhole(1, 1, fov=0.5, device="cpu")
            transforms = wp.array(
                [wp.transform((3 * i, 0, z), wp.quat_identity()) for z in (0, 1) for i in range(len(cases))],
                dtype=wp.transform,
                device="cpu",
            )
            view_count = len(transforms)
            indices = camera.allocate_image_shape_index(view_count, 1, 1)
            camera.update(
                state,
                transforms,
                rays,
                shape_index_image=indices,
                world_indices=wp.zeros(view_count, dtype=wp.int32, device="cpu"),
            )
            expected = [
                path_map[root + "/" + name] if visible else path_map[root + f"/background_{i}"]
                for i, (name, _, _, _, visible) in enumerate(cases)
            ]
            np.testing.assert_array_equal(indices.numpy().reshape(-1), expected * 2)

            site_index = path_map[root + "/guide"]
            bound = SensorCamera(model, sites=[site_index], width=1, height=1)
            bound.set_camera_rays(rays)
            site_view = bound.allocate_image_shape_index(1, 1, 1)
            bound.update(state, shape_index_image=site_view)
            self.assertEqual(int(site_view.numpy()[0, 0, 0]), path_map[root + "/background_0"])

    def test_body_local_site_position_rounds_only_after_world_subtraction(self):
        """Retain small authored site offsets on translated and rotated bodies."""
        from pxr import Gf, Sdf, UsdGeom

        local_position = (0.123456789, -0.234567891, 0.3456789)
        translations = ((1.25, -2.5, 3.75), (12345.125, -23456.25, 34567.5))
        for schema in ("NewtonSiteAPI", "MjcSiteAPI"):
            for translation in translations:
                for rotation in (0.0, 90.0):
                    with self.subTest(schema=schema, translation=translation, rotation=rotation):
                        stage = self._create_usd_stage(
                            """#usda 1.0
(
    upAxis = "Z"
)
def Xform "World" {
    def Xform "body" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
    ) {
        float physics:mass = 1.0
        float3 physics:diagonalInertia = (0.1, 0.1, 0.1)
        def Sphere "site" {
            double radius = 0.01
        }
    }
}
"""
                        )
                        body = UsdGeom.Xformable(stage.GetPrimAtPath("/World/body"))
                        body.AddTranslateOp().Set(Gf.Vec3d(*translation))
                        body.AddRotateZOp().Set(rotation)
                        site = stage.GetPrimAtPath("/World/body/site")
                        site.SetMetadata("apiSchemas", Sdf.TokenListOp.Create(prependedItems=[schema]))
                        UsdGeom.Xformable(site).AddTranslateOp().Set(Gf.Vec3d(*local_position))
                        builder = newton.ModelBuilder()
                        builder.add_usd(stage, load_visual_shapes=False)
                        model = builder.finalize(device="cpu")
                        site_id = model.shape_label.index("/World/body/site")
                        np.testing.assert_array_equal(
                            model.shape_transform.numpy()[site_id, :3],
                            np.asarray(local_position, dtype=np.float32),
                        )
                        # A rotated incoming transform moves the body, not the site's body-local offset.
                        incoming = wp.transform((3.0, -1.0, 2.0), wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 0.7))
                        builder = newton.ModelBuilder()
                        builder.add_usd(stage, xform=incoming, load_visual_shapes=False)
                        model = builder.finalize(device="cpu")
                        np.testing.assert_allclose(
                            model.shape_transform.numpy()[site_id, :3], local_position, atol=1.0e-7, rtol=0.0
                        )

    def test_site_frame_cache_is_per_body(self):
        """Multiple sites on different bodies retain their own local offsets."""
        from pxr import Gf, Sdf, UsdGeom, UsdPhysics

        stage = self._create_usd_stage('#usda 1.0\n(upAxis = "Z")\ndef Xform "World" {}')
        offsets = ((0.125, -0.25, 0.375), (-0.3125, 0.1875, 0.4375))
        for index, angle in enumerate((0.0, 90.0)):
            path = f"/World/body{index}"
            body = UsdGeom.Xform.Define(stage, path)
            body.AddTranslateOp().Set(Gf.Vec3d(12345.0 + index * 100, -23456.0, 34567.0))
            body.AddRotateZOp().Set(angle)
            UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
            mass = UsdPhysics.MassAPI.Apply(body.GetPrim())
            mass.CreateMassAttr(1.0)
            mass.CreateDiagonalInertiaAttr(Gf.Vec3f(0.1))
            for site_index, offset in enumerate(offsets):
                site = UsdGeom.Sphere.Define(stage, f"{path}/site{site_index}")
                site.CreateRadiusAttr(0.01)
                site.AddTranslateOp().Set(Gf.Vec3d(*offset))
                site.GetPrim().SetMetadata("apiSchemas", Sdf.TokenListOp.Create(prependedItems=["MjcSiteAPI"]))

        builder = newton.ModelBuilder()
        builder.add_usd(stage, load_visual_shapes=False)
        model = builder.finalize(device="cpu")
        transforms = model.shape_transform.numpy()
        for index in range(2):
            for site_index, offset in enumerate(offsets):
                site_id = model.shape_label.index(f"/World/body{index}/site{site_index}")
                np.testing.assert_allclose(transforms[site_id, :3], offset, atol=1.0e-7, rtol=0.0)

    def test_site_matches_colocated_visual_on_sheared_articulated_body(self):
        """A site and a visual at the same place share the builder's body frame under ancestor shear."""
        stage = self._create_usd_stage(
            """#usda 1.0
(
    upAxis = "Z"
)
def Xform "World" {
    double3 xformOp:scale = (2, 3, 4)
    uniform token[] xformOpOrder = ["xformOp:scale"]
    def Xform "body" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI", "PhysicsArticulationRootAPI"]
    ) {
        float physics:mass = 1.0
        float3 physics:diagonalInertia = (0.1, 0.1, 0.1)
        double3 xformOp:translate = (0.5, -1.5, 2)
        float xformOp:rotateZ = 45
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateZ"]
        def Sphere "site" (
            prepend apiSchemas = ["MjcSiteAPI"]
        ) {
            double radius = 0.01
            double3 xformOp:translate = (0.1, 0.2, 0.3)
            uniform token[] xformOpOrder = ["xformOp:translate"]
        }
        def Sphere "visual" {
            double radius = 0.01
            double3 xformOp:translate = (0.1, 0.2, 0.3)
            uniform token[] xformOpOrder = ["xformOp:translate"]
        }
        def Xform "child" (
            prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
        ) {
            float physics:mass = 1.0
            float3 physics:diagonalInertia = (0.1, 0.1, 0.1)
            double3 xformOp:translate = (0, 0, 0.5)
            uniform token[] xformOpOrder = ["xformOp:translate"]
        }
    }
    def PhysicsRevoluteJoint "hinge" {
        rel physics:body0 = </World/body>
        rel physics:body1 = </World/body/child>
        point3f physics:localPos0 = (0, 0, 0.5)
        uniform token physics:axis = "Z"
    }
}
"""
        )
        builder = newton.ModelBuilder()
        builder.add_usd(stage)
        model = builder.finalize(device="cpu")
        site_id = model.shape_label.index("/World/body/site")
        visual_id = model.shape_label.index("/World/body/visual")
        transforms = model.shape_transform.numpy()
        np.testing.assert_allclose(transforms[site_id], transforms[visual_id], atol=1.0e-6, rtol=0.0)

    def test_parse_multiple_sites(self):
        """Test parsing multiple sites from USD."""
        usd_content = """#usda 1.0
(
    upAxis = "Z"
)

def Xform "World"
{
    def Xform "torso" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
    )
    {
        float physics:mass = 1.0
        float3 physics:diagonalInertia = (0.1, 0.1, 0.1)
        def Sphere "site1" (
            prepend apiSchemas = ["MjcSiteAPI"]
        )
        {
            double radius = 0.01
            double3 xformOp:translate = (0.1, 0, 0)
            uniform token[] xformOpOrder = ["xformOp:translate"]
        }

        def Sphere "site2" (
            prepend apiSchemas = ["MjcSiteAPI"]
        )
        {
            double radius = 0.01
            double3 xformOp:translate = (0, 0.1, 0)
            uniform token[] xformOpOrder = ["xformOp:translate"]
        }

        def Sphere "site3" (
            prepend apiSchemas = ["MjcSiteAPI"]
        )
        {
            double radius = 0.01
            double3 xformOp:translate = (0, 0, 0.1)
            uniform token[] xformOpOrder = ["xformOp:translate"]
        }

        def Cube "torso_geom" (
            prepend apiSchemas = ["PhysicsCollisionAPI"]
        )
        {
            double size = 0.2
        }
    }
}
"""
        stage = self._create_usd_stage(usd_content)

        builder = newton.ModelBuilder()
        builder.add_usd(stage)
        model = builder.finalize()

        site_names = ["site1", "site2", "site3"]
        found_sites = []

        shape_flags = model.shape_flags.numpy()
        shape_keys = model.shape_label

        for i in range(model.shape_count):
            if shape_flags[i] & ShapeFlags.SITE:
                key = shape_keys[i]
                # Check if any of the expected site names is in the key
                for name in site_names:
                    if name in key and key not in [s for s, _ in found_sites]:
                        found_sites.append((key, name))
                        break

        self.assertEqual(len(found_sites), 3)
        # Verify we found all expected site names
        found_names = {name for _, name in found_sites}
        self.assertEqual(found_names, set(site_names))

    def test_parse_site_types(self):
        """Test parsing sites with different types."""
        usd_content = """#usda 1.0
(
    upAxis = "Z"
)

def Xform "World"
{
    def Xform "link" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
    )
    {
        float physics:mass = 1.0
        float3 physics:diagonalInertia = (0.1, 0.1, 0.1)

        def Sphere "sphere_site" (
            prepend apiSchemas = ["MjcSiteAPI"]
        )
        {
            double radius = 0.01
        }

        def Cube "box_site" (
            prepend apiSchemas = ["MjcSiteAPI"]
        )
        {
            double size = 0.02
        }

        def Capsule "capsule_site" (
            prepend apiSchemas = ["MjcSiteAPI"]
        )
        {
            double radius = 0.01
            double height = 0.05
        }

        def Cylinder "cylinder_site" (
            prepend apiSchemas = ["MjcSiteAPI"]
        )
        {
            double radius = 0.01
            double height = 0.05
        }
    }
}
"""
        stage = self._create_usd_stage(usd_content)

        builder = newton.ModelBuilder()
        builder.add_usd(stage)
        model = builder.finalize()

        expected_types = {
            "sphere_site": GeoType.SPHERE,
            "box_site": GeoType.BOX,
            "capsule_site": GeoType.CAPSULE,
            "cylinder_site": GeoType.CYLINDER,
        }

        shape_flags = model.shape_flags.numpy()
        shape_keys = model.shape_label
        shape_types = model.shape_type.numpy()

        site_types = {
            shape_keys[i].rsplit("/", 1)[-1]: int(shape_types[i])
            for i in range(model.shape_count)
            if shape_flags[i] & ShapeFlags.SITE
        }
        self.assertEqual(site_types, {name: int(geo_type) for name, geo_type in expected_types.items()})

    def test_parse_site_orientations(self):
        """Test parsing sites with different orientations."""
        usd_content = """#usda 1.0
(
    upAxis = "Z"
)

def Xform "World"
{
    def Xform "link" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
    )
    {
        float physics:mass = 1.0
        float3 physics:diagonalInertia = (0.1, 0.1, 0.1)

        def Sphere "identity_site" (
            prepend apiSchemas = ["MjcSiteAPI"]
        )
        {
            double radius = 0.01
        }

        def Sphere "rotated_site" (
            prepend apiSchemas = ["MjcSiteAPI"]
        )
        {
            double radius = 0.01
            quatd xformOp:orient = (0.7071068, 0, 0, 0.7071068)
            uniform token[] xformOpOrder = ["xformOp:orient"]
        }
    }
}
"""
        stage = self._create_usd_stage(usd_content)

        builder = newton.ModelBuilder()
        builder.add_usd(stage)
        model = builder.finalize()

        shape_flags = model.shape_flags.numpy()
        shape_keys = model.shape_label
        shape_transforms = model.shape_transform.numpy()

        # Find sites and check orientations
        found_sites = {}
        for i in range(model.shape_count):
            if shape_flags[i] & ShapeFlags.SITE:
                key = shape_keys[i]
                # Extract the site name from the full path
                for site_name in ["identity_site", "rotated_site"]:
                    if site_name in key:
                        xform = wp.transform(*shape_transforms[i])
                        quat = wp.transform_get_rotation(xform)
                        found_sites[site_name] = [quat.w, quat.x, quat.y, quat.z]
                        break

        # Check both sites were found
        self.assertEqual(len(found_sites), 2, "Expected to find 2 sites with orientations")

        # identity_site should have identity quaternion
        np.testing.assert_allclose(
            found_sites["identity_site"], [1, 0, 0, 0], atol=1e-5, err_msg="Identity quaternion mismatch"
        )

        # rotated_site should have 90° Z rotation
        np.testing.assert_allclose(
            found_sites["rotated_site"],
            [0.7071068, 0, 0, 0.7071068],
            atol=1e-5,
            err_msg="Rotated quaternion mismatch",
        )

    def test_site_loading_is_independent_of_visual_shapes(self):
        stage = self._create_usd_stage(
            """#usda 1.0
def Xform "World" {
    def Xform "link" (prepend apiSchemas = ["PhysicsRigidBodyAPI"]) {
        def Xform "frame" {
            def Sphere "site" (prepend apiSchemas = ["NewtonSiteAPI"]) {
                double radius = 0.1
            }
            def Sphere "visual" {
                double radius = 0.1
            }
        }
    }
}
"""
        )

        builder = newton.ModelBuilder()
        builder.add_usd(stage, load_sites=True, load_visual_shapes=False)
        model = builder.finalize()

        site = model.shape_label.index("/World/link/frame/site")
        self.assertTrue(model.shape_flags.numpy()[site] & ShapeFlags.SITE)
        self.assertNotIn("/World/link/frame/visual", model.shape_label)

    def test_site_beneath_collider_is_loaded(self):
        stage = self._create_usd_stage(
            """#usda 1.0
def Xform "World" {
    def Xform "link" (prepend apiSchemas = ["PhysicsRigidBodyAPI"]) {
        def Cube "collider" (prepend apiSchemas = ["PhysicsCollisionAPI"]) {
            def Sphere "site" (prepend apiSchemas = ["NewtonSiteAPI"]) {
                double radius = 0.1
            }
            def Sphere "visual" {
                double radius = 0.1
            }
        }
    }
}
"""
        )

        builder = newton.ModelBuilder()
        builder.add_usd(stage)
        model = builder.finalize()

        site = model.shape_label.index("/World/link/collider/site")
        collider = model.shape_label.index("/World/link/collider")
        self.assertTrue(model.shape_flags.numpy()[site] & ShapeFlags.SITE)
        self.assertFalse(model.shape_flags.numpy()[collider] & ShapeFlags.SITE)
        self.assertNotIn("/World/link/collider/visual", model.shape_label)

    def test_site_beneath_instance_is_loaded(self):
        stage = self._create_usd_stage(
            """#usda 1.0
def Xform "SitePrototype" {
    def Sphere "site" (prepend apiSchemas = ["NewtonSiteAPI"]) {
        double radius = 0.1
    }
}
def Xform "World" {
    def Xform "link" (prepend apiSchemas = ["PhysicsRigidBodyAPI"]) {
        def Xform "siteInstance" (
            instanceable = true
            prepend references = </SitePrototype>
        ) {
        }
    }
}
"""
        )

        builder = newton.ModelBuilder()
        builder.add_usd(stage)
        model = builder.finalize()

        site = model.shape_label.index("/World/link/siteInstance/site")
        self.assertTrue(model.shape_flags.numpy()[site] & ShapeFlags.SITE)

    def test_site_on_typed_instance_is_loaded(self):
        stage = self._create_usd_stage(
            """#usda 1.0
def Sphere "SitePrototype" (prepend apiSchemas = ["NewtonSiteAPI"]) {
    double radius = 0.1
}
def Xform "World" {
    def Xform "link" (prepend apiSchemas = ["PhysicsRigidBodyAPI"]) {
        def Sphere "siteInstance" (
            instanceable = true
            prepend references = </SitePrototype>
        ) {
        }
    }
}
"""
        )

        builder = newton.ModelBuilder()
        builder.add_usd(stage)
        model = builder.finalize()

        site = model.shape_label.index("/World/link/siteInstance")
        self.assertTrue(model.shape_flags.numpy()[site] & ShapeFlags.SITE)

    def test_site_beneath_instanceable_rigid_body_is_loaded(self):
        stage = self._create_usd_stage(
            """#usda 1.0
def Xform "LinkPrototype" {
    def Sphere "site" (prepend apiSchemas = ["NewtonSiteAPI"]) {
        double radius = 0.1
    }
}
def Xform "World" {
    def Xform "link" (
        instanceable = true
        prepend apiSchemas = ["PhysicsRigidBodyAPI"]
        prepend references = </LinkPrototype>
    ) {
    }
}
"""
        )

        builder = newton.ModelBuilder()
        builder.add_usd(stage)
        model = builder.finalize()

        site = model.shape_label.index("/World/link/site")
        self.assertTrue(model.shape_flags.numpy()[site] & ShapeFlags.SITE)

    def test_site_without_mjcsite_api(self):
        """Test that shapes without MjcSiteAPI are not treated as sites."""
        usd_content = """#usda 1.0
(
    upAxis = "Z"
)

def Xform "World"
{
    def Xform "link" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
    )
    {
        float physics:mass = 1.0
        float3 physics:diagonalInertia = (0.1, 0.1, 0.1)

        def Sphere "regular_sphere"
        {
            double radius = 0.01
        }

        def Sphere "site_sphere" (
            prepend apiSchemas = ["MjcSiteAPI"]
        )
        {
            double radius = 0.01
        }
    }
}
"""
        stage = self._create_usd_stage(usd_content)

        builder = newton.ModelBuilder()
        builder.add_usd(stage)
        model = builder.finalize()

        shape_flags = model.shape_flags.numpy()
        shape_keys = model.shape_label

        # Count sites
        site_count = 0
        regular_is_site = False
        site_is_site = False

        for i in range(model.shape_count):
            if shape_flags[i] & ShapeFlags.SITE:
                site_count += 1
                if "regular_sphere" in shape_keys[i]:
                    regular_is_site = True
                if "site_sphere" in shape_keys[i]:
                    site_is_site = True

        # Should have exactly 1 site
        self.assertEqual(site_count, 1, "Should have exactly 1 site")
        self.assertFalse(regular_is_site, "regular_sphere should not be a site")
        self.assertTrue(site_is_site, "site_sphere should be a site")

    def test_axial_site_scale_uses_authored_axis(self):
        cases = (
            ("X", (2, 3, 4), (0.4, 0.5, 0.0)),
            ("Y", (2, 4, 3), (0.3, 1.0, 0.0)),
            ("Z", (3, 4, 2), (0.4, 0.5, 0.0)),
        )
        for shape in ("Capsule", "Cylinder", "Cone"):
            for axis, scale, expected in cases:
                with self.subTest(shape=shape, axis=axis):
                    stage = self._create_usd_stage(
                        f"""#usda 1.0
def Xform "World" {{
    def Xform "link" (prepend apiSchemas = ["PhysicsRigidBodyAPI"]) {{
        def {shape} "site" (prepend apiSchemas = ["NewtonSiteAPI"]) {{
            uniform token axis = "{axis}"
            double radius = 0.1
            double height = 0.5
            float3 xformOp:scale = {scale}
            uniform token[] xformOpOrder = ["xformOp:scale"]
        }}
    }}
}}
"""
                    )

                    builder = newton.ModelBuilder()
                    builder.add_usd(stage)
                    model = builder.finalize()

                    site = model.shape_label.index("/World/link/site")
                    np.testing.assert_allclose(model.shape_scale.numpy()[site], expected)


if __name__ == "__main__":
    unittest.main()
