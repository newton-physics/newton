# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Tests for negative-scale (mirroring) support in the collision pipeline.

Symmetric primitives (sphere, box, capsule, cylinder, ellipsoid, plane) accept
negative scale components silently (treated as magnitudes). Cones absorb
negative radial components (rotational symmetry around the height axis) but
reject a negative height. Heightfields reject negative components. Mesh-class
shapes (mesh, convex hull) carry signed scale natively through the narrow
phase, with triangle winding, AABBs, and SDF/soft-contact heuristics all
corrected for ``det(scale) < 0``.
"""

import os
import unittest

import numpy as np
import warp as wp

import newton
from newton import GeoType, Mesh
from newton._src.geometry.utils import compute_shape_radius, transform_points
from newton.tests.unittest_utils import assert_np_equal, requires


def _build_mesh_pair(scale_a, scale_b, body_pos_a=(-0.5, 0.0, 1.0), body_pos_b=(0.5, 0.0, 1.0)):
    """Build a two-body model with axis-aligned cube meshes at the given scales."""
    cube = Mesh.create_box(0.5, 0.5, 0.5, compute_inertia=True)
    builder = newton.ModelBuilder()
    body_a = builder.add_body(xform=wp.transform(wp.vec3(*body_pos_a), wp.quat_identity()))
    builder.add_shape_mesh(body=body_a, mesh=cube, scale=scale_a)
    body_b = builder.add_body(xform=wp.transform(wp.vec3(*body_pos_b), wp.quat_identity()))
    builder.add_shape_mesh(body=body_b, mesh=cube, scale=scale_b)
    builder.add_ground_plane()
    return builder.finalize()


def _run_pipeline(model):
    """Run a single collide() pass and return the contact arrays."""
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=200)
    contacts = pipeline.contacts()
    state = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    pipeline.collide(state, contacts)
    return pipeline, contacts


class TestBuilderNormalization(unittest.TestCase):
    """Symmetric primitives absorb negative scale components via abs() in the builder."""

    def test_sphere_negative_radius_absorbed(self):
        builder = newton.ModelBuilder()
        body = builder.add_body()
        shape = builder.add_shape_sphere(body=body, radius=-2.0)
        scale = builder.shape_scale[shape]
        # Sphere stores radius only in scale[0]; the y/z components are unused.
        self.assertEqual(scale[0], 2.0)

    def test_box_negative_extents_absorbed(self):
        builder = newton.ModelBuilder()
        body = builder.add_body()
        shape = builder.add_shape_box(body=body, hx=-1.0, hy=2.0, hz=-3.0)
        scale = builder.shape_scale[shape]
        self.assertEqual(tuple(scale), (1.0, 2.0, 3.0))

    def test_capsule_negative_absorbed(self):
        builder = newton.ModelBuilder()
        body = builder.add_body()
        shape = builder.add_shape_capsule(body=body, radius=-0.3, half_height=-0.5)
        scale = builder.shape_scale[shape]
        np.testing.assert_allclose(scale[:2], (0.3, 0.5), rtol=1e-6)

    def test_cylinder_negative_absorbed(self):
        builder = newton.ModelBuilder()
        body = builder.add_body()
        shape = builder.add_shape_cylinder(body=body, radius=-0.4, half_height=-0.6)
        scale = builder.shape_scale[shape]
        np.testing.assert_allclose(scale, (0.4, 0.6, 0.0), rtol=1e-6)

    def test_cylinder_barrel_radius_stored(self):
        """Verify cylinders store the barrel radius in the third scale component."""
        builder = newton.ModelBuilder()
        body = builder.add_body()
        shape = builder.add_shape_cylinder(body=body, radius=0.4, half_height=0.6, barrel_radius=1.0)
        np.testing.assert_allclose(builder.shape_scale[shape], (0.4, 0.6, 1.0), rtol=1e-6)

    def test_cylinder_barrel_radius_rejects_short_arc(self):
        """Verify a barrel arc spans the full cylinder height."""
        builder = newton.ModelBuilder()
        body = builder.add_body()
        with self.assertRaises(ValueError):
            builder.add_shape_cylinder(body=body, half_height=0.6, barrel_radius=0.5)

    def test_ellipsoid_negative_absorbed(self):
        builder = newton.ModelBuilder()
        body = builder.add_body()
        shape = builder.add_shape_ellipsoid(body=body, rx=-1.0, ry=-2.0, rz=-3.0)
        scale = builder.shape_scale[shape]
        self.assertEqual(tuple(scale), (1.0, 2.0, 3.0))

    def test_generic_add_shape_plane_negative_absorbed(self):
        builder = newton.ModelBuilder()
        body = builder.add_body()
        shape = builder.add_shape(
            body=body,
            type=GeoType.PLANE,
            scale=(-2.0, -3.0, 0.0),
        )
        scale = builder.shape_scale[shape]
        self.assertEqual(tuple(scale), (2.0, 3.0, 0.0))

    def test_cone_negative_radius_absorbed(self):
        builder = newton.ModelBuilder()
        body = builder.add_body()
        shape = builder.add_shape_cone(body=body, radius=-0.5, half_height=1.0)
        scale = builder.shape_scale[shape]
        np.testing.assert_allclose((scale[0], scale[1]), (0.5, 1.0), rtol=1e-6)

    def test_cone_negative_half_height_rejected(self):
        builder = newton.ModelBuilder()
        body = builder.add_body()
        with self.assertRaises(ValueError):
            builder.add_shape_cone(body=body, radius=0.5, half_height=-1.0)

    def test_heightfield_negative_rejected(self):
        builder = newton.ModelBuilder()
        body = builder.add_body()
        with self.assertRaises(ValueError):
            builder.add_shape(
                body=body,
                type=GeoType.HFIELD,
                scale=(-1.0, 1.0, 1.0),
            )

    def test_mesh_negative_scale_preserved(self):
        cube = Mesh.create_box(0.5, 0.5, 0.5, compute_inertia=True)
        builder = newton.ModelBuilder()
        body = builder.add_body()
        shape = builder.add_shape_mesh(body=body, mesh=cube, scale=(-1.0, 1.0, 1.0))
        scale = builder.shape_scale[shape]
        self.assertEqual(tuple(scale), (-1.0, 1.0, 1.0))


class TestComputeShapeRadius(unittest.TestCase):
    """``compute_shape_radius`` must use magnitudes so envelopes stay positive."""

    def test_sphere_radius_uses_magnitude(self):
        # The builder normally absorbs the sign first; verify the radius helper
        # is independently safe so direct callers (e.g. importer warm-up paths)
        # cannot regress.
        self.assertEqual(compute_shape_radius(GeoType.SPHERE, (-2.0, -2.0, -2.0), None), 2.0)

    def test_box_radius_uses_magnitude(self):
        np.testing.assert_allclose(
            compute_shape_radius(GeoType.BOX, (-1.0, -2.0, -2.0), None),
            np.linalg.norm([1.0, 2.0, 2.0]),
        )

    def test_capsule_radius_uses_magnitude(self):
        self.assertEqual(
            compute_shape_radius(GeoType.CAPSULE, (-0.5, -1.0, 0.0), None),
            1.5,
        )

    def test_ellipsoid_radius_uses_magnitude(self):
        self.assertEqual(
            compute_shape_radius(GeoType.ELLIPSOID, (-1.0, -2.0, -3.0), None),
            3.0,
        )

    def test_plane_finite_with_signed_scale(self):
        # Mixed signs on a finite plane should still classify as finite, not infinite.
        radius = compute_shape_radius(GeoType.PLANE, (-2.0, 1.0, 0.0), None)
        np.testing.assert_allclose(radius, np.linalg.norm([2.0, 1.0, 0.0]) * 0.5)

    def test_mesh_radius_tracks_scale_and_vertex_updates(self):
        """Follow each shape's signed scale and replaced vertices with cached mesh bounds."""
        rng = np.random.default_rng(3)
        mesh = newton.Mesh(rng.uniform(-1.0, 2.0, size=(32, 3)), np.arange(30), compute_inertia=False)
        for scale in ((1.0, 1.0, 1.0), (-2.0, 0.5, 3.0)):
            verts = mesh.vertices.astype(np.float64) * np.asarray(scale)
            expected = 0.5 * np.linalg.norm(verts.max(axis=0) - verts.min(axis=0))
            np.testing.assert_allclose(compute_shape_radius(GeoType.MESH, scale, mesh), expected, rtol=1e-12)

        mesh.vertices = mesh.vertices * 4.0
        verts = mesh.vertices.astype(np.float64)
        expected = 0.5 * np.linalg.norm(verts.max(axis=0) - verts.min(axis=0))
        np.testing.assert_allclose(compute_shape_radius(GeoType.CONVEX_MESH, (1.0, 1.0, 1.0), mesh), expected)


class TestMeshMirrorContacts(unittest.TestCase):
    """Mesh-mesh narrow phase produces the expected contact count under mirroring."""

    def _count_contacts(self, contacts):
        return int(contacts.rigid_contact_count.numpy()[0])

    def test_unmirrored_baseline_generates_contacts(self):
        # Two unit cubes overlapping along x produce >0 contacts.
        model = _build_mesh_pair(scale_a=(1.0, 1.0, 1.0), scale_b=(1.0, 1.0, 1.0))
        _, contacts = _run_pipeline(model)
        self.assertGreater(self._count_contacts(contacts), 0)

    def test_single_axis_mirror_generates_contacts(self):
        # Mirror cube B along x: still a unit cube geometrically, contacts should
        # still form.
        model = _build_mesh_pair(scale_a=(1.0, 1.0, 1.0), scale_b=(-1.0, 1.0, 1.0))
        _, contacts = _run_pipeline(model)
        self.assertGreater(
            self._count_contacts(contacts),
            0,
            "Single-axis mirrored mesh should still produce contacts (winding swap fixes back-face cull)",
        )

    def test_handed_mirror_generates_contacts(self):
        # All three axes negated (det < 0): point-symmetric reflection.
        model = _build_mesh_pair(scale_a=(1.0, 1.0, 1.0), scale_b=(-1.0, -1.0, -1.0))
        _, contacts = _run_pipeline(model)
        self.assertGreater(self._count_contacts(contacts), 0)

    def test_two_axis_mirror_equivalent_to_rotation(self):
        # Two axes negated (det > 0): equivalent to a 180-degree rotation,
        # winding is preserved without a swap. Should still produce contacts.
        model = _build_mesh_pair(scale_a=(1.0, 1.0, 1.0), scale_b=(-1.0, -1.0, 1.0))
        _, contacts = _run_pipeline(model)
        self.assertGreater(self._count_contacts(contacts), 0)

    def test_mirrored_mesh_aabb_is_positive_volume(self):
        # Sanity: the broadphase AABB of a mirrored mesh must still be a proper
        # box (lower <= upper componentwise).
        model = _build_mesh_pair(scale_a=(-1.0, 1.0, -1.0), scale_b=(1.0, 1.0, 1.0))
        pipeline, _ = _run_pipeline(model)
        lo = pipeline.narrow_phase.shape_aabb_lower.numpy()[0]
        hi = pipeline.narrow_phase.shape_aabb_upper.numpy()[0]
        self.assertTrue(np.all(hi >= lo), f"AABB inverted under mirror: lo={lo}, hi={hi}")


class TestSharedMeshAcrossSignedScales(unittest.TestCase):
    """A single ``Mesh`` instance can be shared across shapes with different
    signed scales without re-baking. Mirroring is handled at kernel time by
    ``get_triangle_shape_from_mesh`` (winding swap when ``det(scale) < 0``).
    """

    def test_shared_mesh_signed_scales_both_collide(self):
        # One Mesh, two shapes with opposite-handed scales colliding with a
        # third reference cube. Both should produce contacts using the same
        # mesh data — no per-shape vertex baking is required.
        cube = Mesh.create_box(0.5, 0.5, 0.5, compute_inertia=True)
        builder = newton.ModelBuilder()

        body_pos = builder.add_body(xform=wp.transform(wp.vec3(-0.5, 0.0, 1.0), wp.quat_identity()))
        builder.add_shape_mesh(body=body_pos, mesh=cube, scale=(1.0, 1.0, 1.0))

        body_neg = builder.add_body(xform=wp.transform(wp.vec3(0.5, 0.0, 1.0), wp.quat_identity()))
        builder.add_shape_mesh(body=body_neg, mesh=cube, scale=(-1.0, 1.0, 1.0))

        body_ref = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()))
        builder.add_shape_mesh(body=body_ref, mesh=cube, scale=(1.0, 1.0, 1.0))

        builder.add_ground_plane()
        model = builder.finalize()

        # Crucial: the same source Mesh object is reused for all three shapes;
        # nothing about the loader/builder should clone or re-bake vertices.
        self.assertIs(builder.shape_source[0], cube)
        self.assertIs(builder.shape_source[1], cube)
        self.assertIs(builder.shape_source[2], cube)

        _, contacts = _run_pipeline(model)
        self.assertGreater(int(contacts.rigid_contact_count.numpy()[0]), 0)


class TestUsdNegativeScale(unittest.TestCase):
    """USDA imports with authored negative scale follow builder semantics."""

    @staticmethod
    def _asset_path(name):
        return os.path.join(os.path.dirname(__file__), "assets", name)

    @requires("pxr.Usd")
    def test_import_cube_with_negative_scale(self):
        builder = newton.ModelBuilder()
        result = builder.add_usd(self._asset_path("negative_scale_cube.usda"))

        shape_id = result["path_shape_map"]["/World/Body/collision_cube"]
        self.assertEqual(builder.shape_type[shape_id], GeoType.BOX)
        assert_np_equal(
            np.array(result["path_shape_scale"]["/World/Body/collision_cube"]),
            np.array([-1.0, 0.5, -1.5]),
            tol=1e-6,
        )
        assert_np_equal(np.array(builder.shape_scale[shape_id]), np.array([0.5, 0.25, 0.75]), tol=1e-6)

    @requires("pxr.Usd")
    def test_import_sphere_with_negative_scale(self):
        builder = newton.ModelBuilder()
        result = builder.add_usd(self._asset_path("negative_scale_sphere.usda"))

        shape_id = result["path_shape_map"]["/World/Body/collision_sphere"]
        self.assertEqual(builder.shape_type[shape_id], GeoType.SPHERE)
        assert_np_equal(
            np.array(result["path_shape_scale"]["/World/Body/collision_sphere"]),
            np.array([-1.0, -1.0, -1.0]),
            tol=1e-6,
        )
        assert_np_equal(np.array(builder.shape_scale[shape_id]), np.array([1.0, 0.0, 0.0]), tol=1e-6)

    @requires("pxr.Usd")
    def test_import_mesh_with_negative_scale_generates_contacts(self):
        builder = newton.ModelBuilder()
        result = builder.add_usd(self._asset_path("negative_scale_mesh_pair.usda"))

        mirrored_shape_id = result["path_shape_map"]["/World/MirroredBody/collision_mesh"]
        self.assertEqual(builder.shape_type[mirrored_shape_id], GeoType.MESH)
        assert_np_equal(
            np.array(result["path_shape_scale"]["/World/MirroredBody/collision_mesh"]),
            np.array([-1.0, 1.0, 1.0]),
            tol=1e-6,
        )
        self.assertLess(np.prod(np.array(builder.shape_scale[mirrored_shape_id])), 0.0)

        model = builder.finalize()
        _, contacts = _run_pipeline(model)
        self.assertGreater(
            int(contacts.rigid_contact_count.numpy()[0]),
            0,
            "USD-imported mirrored mesh should still generate contacts",
        )

    @requires("pxr.Usd")
    def test_import_asymmetric_mesh_negative_scale_transform_matches_usd(self):
        """Preserve mirrored triangle positions despite normal-driven vertex splitting."""
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        body = UsdGeom.Xform.Define(stage, "/World/Body")
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
        mass_api = UsdPhysics.MassAPI.Apply(body.GetPrim())
        mass_api.CreateMassAttr().Set(1.0)
        mass_api.CreateDiagonalInertiaAttr().Set(Gf.Vec3f(1.0, 1.0, 1.0))
        mass_api.CreateCenterOfMassAttr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        mass_api.CreatePrincipalAxesAttr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))

        vertices = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 2.0, 0.0],
                [0.0, 0.0, 3.0],
            ],
            dtype=np.float32,
        )
        mesh = UsdGeom.Mesh.Define(stage, "/World/Body/Collision")
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
        mesh_col_api = UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim())
        mesh_col_api.GetApproximationAttr().Set(UsdPhysics.Tokens.none)
        mesh.CreateSubdivisionSchemeAttr().Set(UsdGeom.Tokens.none)
        mesh.CreatePointsAttr().Set([Gf.Vec3f(float(p[0]), float(p[1]), float(p[2])) for p in vertices])
        mesh.CreateFaceVertexCountsAttr().Set([3, 3, 3, 3])
        mesh.CreateFaceVertexIndicesAttr().Set([0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3])
        mesh.AddScaleOp().Set(Gf.Vec3d(-1.0, 1.0, 1.0))

        builder = newton.ModelBuilder()
        result = builder.add_usd(stage)

        shape_id = result["path_shape_map"]["/World/Body/Collision"]
        imported_mesh = builder.shape_source[shape_id]
        imported_vertices = transform_points(
            imported_mesh.vertices,
            builder.shape_transform[shape_id],
            scale=builder.shape_scale[shape_id],
        )
        expected_vertices = vertices * np.array([-1.0, 1.0, 1.0], dtype=np.float32)
        # Sharp shading may split vertices; compare triangle corners, including winding.
        source_indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
        assert_np_equal(imported_vertices[imported_mesh.indices], expected_vertices[source_indices], tol=1e-6)

    @requires("pxr.Usd")
    def test_import_asymmetric_mesh_negative_scale_from_parent_xform(self):
        """Preserve mirrored triangle positions under a scaled parent."""
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        body = UsdGeom.Xform.Define(stage, "/World/Body")
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
        mass_api = UsdPhysics.MassAPI.Apply(body.GetPrim())
        mass_api.CreateMassAttr().Set(1.0)
        mass_api.CreateDiagonalInertiaAttr().Set(Gf.Vec3f(1.0, 1.0, 1.0))
        mass_api.CreateCenterOfMassAttr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        mass_api.CreatePrincipalAxesAttr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))

        parent = UsdGeom.Xform.Define(stage, "/World/Body/Parent")
        parent.AddScaleOp().Set(Gf.Vec3d(-1.0, 2.0, 3.0))

        vertices = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 2.0, 0.0],
                [0.0, 0.0, 3.0],
            ],
            dtype=np.float32,
        )
        mesh = UsdGeom.Mesh.Define(stage, "/World/Body/Parent/Collision")
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
        mesh_col_api = UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim())
        mesh_col_api.GetApproximationAttr().Set(UsdPhysics.Tokens.none)
        mesh.CreateSubdivisionSchemeAttr().Set(UsdGeom.Tokens.none)
        mesh.CreatePointsAttr().Set([Gf.Vec3f(float(p[0]), float(p[1]), float(p[2])) for p in vertices])
        mesh.CreateFaceVertexCountsAttr().Set([3, 3, 3, 3])
        mesh.CreateFaceVertexIndicesAttr().Set([0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3])

        builder = newton.ModelBuilder()
        result = builder.add_usd(stage)

        shape_path = "/World/Body/Parent/Collision"
        shape_id = result["path_shape_map"][shape_path]
        assert_np_equal(np.array(result["path_shape_scale"][shape_path]), np.array([-1.0, 2.0, 3.0]), tol=1e-6)

        imported_mesh = builder.shape_source[shape_id]
        imported_vertices = transform_points(
            imported_mesh.vertices,
            builder.shape_transform[shape_id],
            scale=builder.shape_scale[shape_id],
        )
        expected_vertices = vertices * np.array([-1.0, 2.0, 3.0], dtype=np.float32)
        source_indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
        assert_np_equal(imported_vertices[imported_mesh.indices], expected_vertices[source_indices], tol=1e-6)

    @requires("pxr.Usd")
    def test_import_visual_shapes_under_mirrored_parent_match_usd(self):
        """Verify visual shapes under a mirrored parent keep their USD world-space geometry."""
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

        tet_points = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]])
        tet_indices = [0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3]
        corners = np.array([[x, y, z] for x in (-1.0, 1.0) for y in (-1.0, 1.0) for z in (-1.0, 1.0)])
        x_axis, y_axis, z_axis = np.eye(3)
        # Gprim, its axis, its points in the USD prim frame, and whether their order is fixed.
        # The mesh corners and the cone's apex and base are ordered; a box or capsule maps onto
        # itself in more than one way.
        cases = (
            ("Mesh", None, tet_points[tet_indices], True),
            ("Cube", None, corners, False),
            ("Capsule", "X", np.array([0.5 * x_axis, -0.5 * x_axis]), False),
            ("Cone", "X", np.array([x_axis, -x_axis]), True),
            ("Cone", "Y", np.array([y_axis, -y_axis]), True),
            ("Cone", "Z", np.array([z_axis, -z_axis]), True),
        )

        for mounted in (False, True):
            for type_name, axis, usd_points, ordered in cases:
                with self.subTest(type=type_name, axis=axis, mounted=mounted):
                    stage = Usd.Stage.CreateInMemory()
                    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
                    mirror = UsdGeom.Xform.Define(stage, "/World/Mirror")
                    mirror.AddTranslateOp().Set(Gf.Vec3d(1.0, 2.0, 3.0))
                    mirror.AddScaleOp().Set(Gf.Vec3f(-1.0, 1.0, 1.0))
                    if mounted:
                        UsdPhysics.RigidBodyAPI.Apply(mirror.GetPrim())
                    gprim = getattr(UsdGeom, type_name).Define(stage, "/World/Mirror/Visual")
                    if type_name == "Mesh":
                        gprim.CreatePointsAttr().Set([Gf.Vec3f(*p) for p in tet_points.tolist()])
                        gprim.CreateFaceVertexCountsAttr().Set([3, 3, 3, 3])
                        gprim.CreateFaceVertexIndicesAttr().Set(tet_indices)
                    if axis is not None:
                        gprim.CreateAxisAttr().Set(axis)
                    else:
                        # These gprims have no axis: an attribute of that name is not read.
                        gprim.GetPrim().CreateAttribute("axis", Sdf.ValueTypeNames.Token).Set("unused")
                    gprim.AddTranslateOp().Set(Gf.Vec3d(0.5, 0.25, -0.75))
                    gprim.AddRotateXYZOp().Set(Gf.Vec3f(10.0, 20.0, 30.0))
                    gprim.AddScaleOp().Set(Gf.Vec3f(2.0, 2.0, 2.0))

                    builder = newton.ModelBuilder()
                    shape_id = builder.add_usd(stage)["path_shape_map"]["/World/Mirror/Visual"]

                    scale = np.array(builder.shape_scale[shape_id])
                    if type_name == "Mesh":
                        source = builder.shape_source[shape_id]
                        shape_points = (np.asarray(source.vertices) * scale)[source.indices]
                    elif type_name == "Cube":
                        shape_points = corners * scale
                    else:
                        shape_points = np.array([scale[1] * z_axis, -scale[1] * z_axis])
                    body = builder.shape_body[shape_id]
                    self.assertEqual(body >= 0, mounted)
                    xform = builder.shape_transform[shape_id]
                    if mounted:
                        xform = builder.body_q[body] * xform
                    imported = np.array([wp.transform_point(xform, wp.vec3(*p)) for p in shape_points.tolist()])

                    to_world = gprim.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
                    expected = np.array([to_world.Transform(Gf.Vec3d(*p)) for p in usd_points.tolist()])
                    if ordered:
                        assert_np_equal(imported, expected, tol=1e-5)
                    else:
                        distances = np.linalg.norm(imported[:, None] - expected[None], axis=2)
                        self.assertLess(distances.min(axis=0).max(), 1e-5)
                        self.assertLess(distances.min(axis=1).max(), 1e-5)


if __name__ == "__main__":
    unittest.main()
