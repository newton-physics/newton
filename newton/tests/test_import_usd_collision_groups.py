# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import itertools
import re
import unittest
import warnings
from unittest import mock

import numpy as np

import newton
from newton.tests._usd_deformable_test_utils import _add_cable_curve
from newton.tests.unittest_utils import requires


@requires("pxr.Usd")
class TestImportUsdCollisionGroups(unittest.TestCase):
    @staticmethod
    def _make_stage(shape_names):
        from pxr import Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        shapes = {}
        for name in shape_names:
            shape = UsdGeom.Cube.Define(stage, f"/{name}")
            UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
            UsdPhysics.RigidBodyAPI.Apply(shape.GetPrim())
            shapes[name] = shape
        return stage, shapes

    @staticmethod
    def _add_group(stage, name, shapes, *, filtered=(), inverted=False, merge_group=""):
        from pxr import UsdPhysics

        group = UsdPhysics.CollisionGroup.Define(stage, f"/{name}")
        includes = group.GetCollidersCollectionAPI().CreateIncludesRel()
        for shape in shapes:
            includes.AddTarget(shape.GetPath())
        for filtered_group in filtered:
            group.CreateFilteredGroupsRel().AddTarget(filtered_group.GetPath())
        if inverted:
            group.CreateInvertFilteredGroupsAttr().Set(True)
        if merge_group:
            group.CreateMergeGroupNameAttr().Set(merge_group)
        return group

    def _assert_filtered_pairs(self, stage, shapes, expected_filtered, *, default_collision_group=1):
        builder = newton.ModelBuilder()
        builder.default_shape_cfg.collision_group = default_collision_group
        builder.add_usd(stage)

        shape_ids = {name: builder.shape_label.index(str(shape.GetPath())) for name, shape in shapes.items()}
        expected_filtered = {
            tuple(sorted((shape_ids[name_a], shape_ids[name_b]))) for name_a, name_b in expected_filtered
        }
        model = builder.finalize(device="cpu")
        contact_pairs = {tuple(pair) for pair in model.shape_contact_pairs.numpy()}
        for name_a, shape_a in shape_ids.items():
            for name_b, shape_b in shape_ids.items():
                if shape_a >= shape_b:
                    continue
                pair = (shape_a, shape_b)
                self.assertEqual(
                    pair in contact_pairs,
                    pair not in expected_filtered,
                    f"collision mismatch for {name_a}-{name_b}",
                )
        return builder, shape_ids

    def test_unfiltered_and_ungrouped_colliders(self):
        """Preserve collisions between unfiltered groups and ungrouped colliders."""
        stage, shapes = self._make_stage(("A", "B", "Ungrouped"))
        self._add_group(stage, "GroupA", (shapes["A"],))
        self._add_group(stage, "GroupB", (shapes["B"],))

        self._assert_filtered_pairs(stage, shapes, ())

    def test_ungrouped_import_skips_stage_group_table(self):
        """Skip stage-wide group work when imported colliding shapes have no memberships."""
        from pxr import UsdPhysics

        stage, shapes = self._make_stage(("Imported/A", "Imported/B", "Imported/Disabled", "Outside"))
        UsdPhysics.CollisionAPI(shapes["Imported/Disabled"].GetPrim()).GetCollisionEnabledAttr().Set(False)
        self._add_group(stage, "InvertedGroup", (shapes["Imported/Disabled"], shapes["Outside"]), inverted=True)
        shapes["Imported/A"].GetPrim().CreateRelationship("physics:filteredPairs").AddTarget(
            shapes["Imported/B"].GetPath()
        )

        builder = newton.ModelBuilder()
        with mock.patch.object(
            UsdPhysics.CollisionGroup,
            "ComputeCollisionGroupTable",
            wraps=UsdPhysics.CollisionGroup.ComputeCollisionGroupTable,
        ) as compute_table:
            builder.add_usd(stage, root_path="/Imported", load_visual_shapes=False)
        compute_table.assert_not_called()
        self.assertEqual(builder.shape_count, 3)
        shape_ids = {name: builder.shape_label.index(f"/Imported/{name}") for name in ("A", "B", "Disabled")}
        self.assertFalse(builder.shape_flags[shape_ids["Disabled"]] & newton.ShapeFlags.COLLIDE_SHAPES)
        self.assertEqual(
            set(builder.shape_collision_filter_pairs),
            {tuple(sorted((shape_ids["A"], shape_ids["B"])))},
        )

    def test_nonpositive_builder_collision_groups(self):
        """Preserve non-positive builder collision defaults on imported shapes."""
        stage, shapes = self._make_stage(("A", "B", "C", "D", "E"))

        for default_collision_group in (0, -1):
            with self.subTest(default_collision_group=default_collision_group):
                builder = newton.ModelBuilder()
                builder.default_shape_cfg.collision_group = default_collision_group
                builder.add_usd(stage)

                self.assertEqual(builder.shape_collision_group, [default_collision_group] * len(shapes))
                model = builder.finalize(device="cpu")
                self.assertEqual(model.shape_contact_pair_count, 0)
                self.assertEqual(len(model.shape_contact_pairs), 0)

    def test_normal_and_inverted_filtering(self):
        """Preserve self, cross-group, and inverted collision filtering."""
        stage, shapes = self._make_stage(("A0", "A1", "B", "C", "Ungrouped"))
        group_a = self._add_group(stage, "GroupA", (shapes["A0"], shapes["A1"]))
        group_b = self._add_group(stage, "GroupB", (shapes["B"],))
        group_c = self._add_group(stage, "GroupC", (shapes["C"],))
        group_a.CreateFilteredGroupsRel().SetTargets([group_a.GetPath(), group_b.GetPath()])
        group_c.CreateFilteredGroupsRel().AddTarget(group_b.GetPath())
        group_c.CreateInvertFilteredGroupsAttr().Set(True)

        self._assert_filtered_pairs(
            stage,
            shapes,
            (("A0", "A1"), ("A0", "B"), ("A1", "B"), ("A0", "C"), ("A1", "C"), ("C", "Ungrouped")),
        )

    def test_merged_groups_and_multiple_memberships(self):
        """Preserve merged collision groups and colliders with multiple memberships."""
        stage, shapes = self._make_stage(("MergedA", "MergedB", "Multi", "Filtered", "Other"))
        filtered_group = self._add_group(stage, "FilteredGroup", (shapes["Filtered"],))
        self._add_group(
            stage,
            "MergedGroupA",
            (shapes["MergedA"],),
            filtered=(filtered_group,),
            merge_group="shared",
        )
        self._add_group(stage, "MergedGroupB", (shapes["MergedB"],), merge_group="shared")
        self._add_group(stage, "MultiGroupA", (shapes["Multi"],), filtered=(filtered_group,))
        self._add_group(stage, "MultiGroupB", (shapes["Multi"], shapes["Other"]))

        self._assert_filtered_pairs(
            stage,
            shapes,
            (("MergedA", "Filtered"), ("MergedB", "Filtered"), ("Multi", "Filtered")),
        )

    def test_group_filters_compose_with_filtered_pairs(self):
        """Disable a pair when either group or pair filtering requests it."""
        stage, shapes = self._make_stage(("PairA", "PairB", "GroupA", "GroupB"))
        shapes["PairA"].GetPrim().CreateRelationship("physics:filteredPairs").AddTarget(shapes["PairB"].GetPath())
        group_a = self._add_group(stage, "GroupAFilter", (shapes["GroupA"],))
        group_b = self._add_group(stage, "GroupBFilter", (shapes["GroupB"],))
        group_a.CreateFilteredGroupsRel().AddTarget(group_b.GetPath())

        builder, shape_ids = self._assert_filtered_pairs(stage, shapes, (("PairA", "PairB"), ("GroupA", "GroupB")))
        filtered_pairs = set(builder.shape_collision_filter_pairs)
        self.assertIn(tuple(sorted((shape_ids["PairA"], shape_ids["PairB"]))), filtered_pairs)
        self.assertIn(tuple(sorted((shape_ids["GroupA"], shape_ids["GroupB"]))), filtered_pairs)

    def test_collision_groups_exclude_disabled_shapes(self):
        """Keep group filters between enabled colliders only."""
        from pxr import UsdPhysics

        stage, shapes = self._make_stage(("EnabledA", "DisabledA", "EnabledB", "DisabledB"))
        for name in ("DisabledA", "DisabledB"):
            UsdPhysics.CollisionAPI(shapes[name].GetPrim()).GetCollisionEnabledAttr().Set(False)
        group_a = self._add_group(stage, "GroupA", (shapes["EnabledA"], shapes["DisabledA"]))
        group_b = self._add_group(stage, "GroupB", (shapes["EnabledB"], shapes["DisabledB"]))
        group_a.CreateFilteredGroupsRel().AddTarget(group_b.GetPath())

        for load_visual_shapes in (False, True):
            with self.subTest(load_visual_shapes=load_visual_shapes):
                builder = newton.ModelBuilder()
                builder.add_usd(stage, load_visual_shapes=load_visual_shapes)
                shape_ids = {
                    name: builder.shape_label.index(f"/{name}")
                    for name in ("EnabledA", "DisabledA", "EnabledB", "DisabledB")
                }
                enabled = {shape_ids[name] for name in ("EnabledA", "EnabledB")}
                self.assertEqual(
                    {i for i, flags in enumerate(builder.shape_flags) if flags & newton.ShapeFlags.COLLIDE_SHAPES},
                    enabled,
                )
                self.assertEqual(set(builder.shape_collision_filter_pairs), {tuple(sorted(enabled))})

    def test_filtered_pairs_exclude_disabled_shapes(self):
        """Keep authored collider and body filters between enabled shapes only."""
        from pxr import Usd, UsdGeom, UsdPhysics

        for endpoint_kind in ("collider", "body"):
            for load_visual_shapes in (False, True):
                with self.subTest(endpoint_kind=endpoint_kind, load_visual_shapes=load_visual_shapes):
                    stage = Usd.Stage.CreateInMemory()
                    for body_name in ("A", "B"):
                        body = UsdGeom.Xform.Define(stage, f"/{body_name}")
                        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
                        for name, enabled in (("Enabled", True), ("Disabled", False)):
                            shape = UsdGeom.Cube.Define(stage, f"/{body_name}/{name}")
                            collision = UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
                            collision.GetCollisionEnabledAttr().Set(enabled)
                    if endpoint_kind == "body":
                        stage.GetPrimAtPath("/A").CreateRelationship("physics:filteredPairs").AddTarget("/B")
                    else:
                        for name in ("Enabled", "Disabled"):
                            stage.GetPrimAtPath(f"/A/{name}").CreateRelationship("physics:filteredPairs").SetTargets(
                                ["/B/Enabled", "/B/Disabled"]
                            )

                    builder = newton.ModelBuilder()
                    if endpoint_kind == "body":
                        builder.add_usd(stage, load_visual_shapes=load_visual_shapes)
                    else:
                        # Relationships on or to a disabled collider import nothing and warn.
                        with self.assertWarnsRegex(newton.NewtonWarning, "disabled or visual-only"):
                            builder.add_usd(stage, load_visual_shapes=load_visual_shapes)
                    shape_ids = {
                        f"/{body_name}/{shape_name}": builder.shape_label.index(f"/{body_name}/{shape_name}")
                        for body_name in ("A", "B")
                        for shape_name in ("Enabled", "Disabled")
                    }
                    enabled = {shape_ids[f"/{body_name}/Enabled"] for body_name in ("A", "B")}
                    self.assertEqual(
                        {i for i, flags in enumerate(builder.shape_flags) if flags & newton.ShapeFlags.COLLIDE_SHAPES},
                        enabled,
                    )
                    self.assertEqual(set(builder.shape_collision_filter_pairs), {tuple(sorted(enabled))})

    def test_mjcf_import_after_usd(self):
        """Preserve compact collision filters for a subsequent MJCF import."""
        stage, _ = self._make_stage(("UsdShape",))
        builder = newton.ModelBuilder()
        newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
        builder.add_usd(stage)

        builder.add_mjcf(
            """
            <mujoco>
                <worldbody>
                    <body name="mjcf_body">
                        <geom name="mjcf_shape" type="sphere" size="0.1"/>
                    </body>
                </worldbody>
            </mujoco>
            """
        )

        self.assertEqual(builder.shape_count, 2)


_ROBOT_A = ("/World/robotA/base/collider", "/World/robotA/link1/collider")
_ROBOT_B = ("/World/robotB/base/collider", "/World/robotB/link1/collider")
_TABLE = ("/World/table/top", "/World/table/leg")
_WALL = "/World/wall"


def _cube(stage, path, pos):
    from pxr import Gf, UsdGeom, UsdPhysics

    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(0.1)
    UsdGeom.XformCommonAPI(cube).SetTranslate(Gf.Vec3d(*pos))
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())


def _add_robot(stage, root, x, root_api_on, link_names=("base", "link1")):
    """Add a fixed-base serial arm and return the prim that carries ``ArticulationRootAPI``.

    ``root_api_on`` is ``"joint"`` (the fixed root joint), ``"body"`` (the base link) or ``"ancestor"``
    (the arm's Xform).
    """
    from pxr import Gf, UsdGeom, UsdPhysics

    UsdGeom.Xform.Define(stage, root)
    links = []
    for i, name in enumerate(link_names):
        link = UsdGeom.Xform.Define(stage, f"{root}/{name}")
        UsdGeom.XformCommonAPI(link).SetTranslate(Gf.Vec3d(x, 0.0, 0.5 + 0.3 * i))
        UsdPhysics.RigidBodyAPI.Apply(link.GetPrim())
        _cube(stage, f"{root}/{name}/collider", (0.0, 0.0, 0.0))
        links.append(link)
    root_joint = UsdPhysics.FixedJoint.Define(stage, f"{root}/root_joint")
    root_joint.CreateBody1Rel().SetTargets([links[0].GetPath()])
    root_joint.CreateLocalPos0Attr(Gf.Vec3f(x, 0.0, 0.5))
    for i in range(1, len(links)):
        joint = UsdPhysics.RevoluteJoint.Define(stage, f"{root}/joint{i}")
        joint.CreateBody0Rel().SetTargets([links[i - 1].GetPath()])
        joint.CreateBody1Rel().SetTargets([links[i].GetPath()])
        joint.CreateAxisAttr("X")
        joint.CreateLocalPos0Attr(Gf.Vec3f(0.0, 0.0, 0.15))
        joint.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, -0.15))
    prim = {"joint": root_joint.GetPrim(), "body": links[0].GetPrim(), "ancestor": stage.GetPrimAtPath(root)}
    UsdPhysics.ArticulationRootAPI.Apply(prim[root_api_on])
    return prim[root_api_on]


def _make_stage(root_api_on="joint"):
    """Two arms, a table Xform holding two static colliders, and an unrelated static wall."""
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdPhysics.Scene.Define(stage, "/physicsScene")
    root_a = _add_robot(stage, "/World/robotA", 0.0, root_api_on)
    _add_robot(stage, "/World/robotB", 1.0, "joint")
    UsdGeom.Xform.Define(stage, "/World/table")
    _cube(stage, _TABLE[0], (0.5, 0.0, 0.2))
    _cube(stage, _TABLE[1], (0.5, 0.0, 0.05))
    _cube(stage, _WALL, (3.0, 0.0, 0.5))
    return stage, root_a


def _add_excluded_joint(stage, body0, body1):
    from pxr import UsdPhysics

    joint = UsdPhysics.SphericalJoint.Define(stage, "/World/excluded_joint")
    joint.CreateBody0Rel().SetTargets([body0])
    joint.CreateBody1Rel().SetTargets([body1])
    joint.CreateExcludeFromArticulationAttr(True)


def _filter(prim, *targets):
    from pxr import Sdf, UsdPhysics

    UsdPhysics.FilteredPairsAPI.Apply(prim)
    prim.GetRelationship("physics:filteredPairs").SetTargets([Sdf.Path(target) for target in targets])


def _import(stage, **kwargs):
    """Import with Newton warnings raised as errors, so a test sees any unexpected warning."""
    builder = newton.ModelBuilder()
    with warnings.catch_warnings():
        warnings.simplefilter("error", newton.NewtonWarning)
        builder.add_usd(stage, **kwargs)
    return builder


def _label_pairs(builder):
    labels = builder.shape_label
    return {tuple(sorted((labels[a], labels[b]))) for a, b in builder.shape_collision_filter_pairs}


def _filtered_pairs_warning(path):
    """Match a filteredPairs warning that names ``path``."""
    return rf"^(?=.*physics:filteredPairs).*{re.escape(path)}"


def _cross(paths_a, paths_b):
    return {tuple(sorted(pair)) for pair in itertools.product(paths_a, paths_b)}


def _new_stage():
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdPhysics.Scene.Define(stage, "/physicsScene")
    return stage


def _floating_stage():
    """A floating articulation whose root API sits on /World/A, a rigid body that is also a collider.

    /World/B hangs off /World/A by a revolute joint and has its collider below it; there is no world joint.
    The static cube /World/C touches both links and the static cube /World/D touches /World/B.
    """
    from pxr import Gf, UsdGeom, UsdPhysics

    stage = _new_stage()
    _cube(stage, "/World/A", (0.0, 0.0, 0.05))
    a = stage.GetPrimAtPath("/World/A")
    UsdPhysics.RigidBodyAPI.Apply(a)
    UsdPhysics.ArticulationRootAPI.Apply(a)
    b = UsdGeom.Xform.Define(stage, "/World/B")
    UsdGeom.XformCommonAPI(b).SetTranslate(Gf.Vec3d(0.2, 0.0, 0.05))
    UsdPhysics.RigidBodyAPI.Apply(b.GetPrim())
    _cube(stage, "/World/B/collider", (0.0, 0.0, 0.0))
    joint = UsdPhysics.RevoluteJoint.Define(stage, "/World/A_B")
    joint.CreateBody0Rel().SetTargets(["/World/A"])
    joint.CreateBody1Rel().SetTargets(["/World/B"])
    joint.CreateAxisAttr("Y")
    joint.CreateLocalPos0Attr(Gf.Vec3f(0.1, 0.0, 0.0))
    joint.CreateLocalPos1Attr(Gf.Vec3f(-0.1, 0.0, 0.0))
    c = UsdGeom.Cube.Define(stage, "/World/C")
    c.CreateSizeAttr(1.0)
    UsdGeom.XformCommonAPI(c).SetTranslate(Gf.Vec3d(0.1, 0.0, -0.49))
    UsdPhysics.CollisionAPI.Apply(c.GetPrim())
    _cube(stage, "/World/D", (0.2, 0.09, 0.05))
    return stage


def _contact_label_pairs(builder):
    """Shape label pairs in contact after one CPU collision pass of the finalized model."""
    model = builder.finalize(device="cpu")
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    state = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    pipeline.collide(state, contacts)
    count = int(contacts.rigid_contact_count.numpy()[0])
    shape0 = contacts.rigid_contact_shape0.numpy()[:count]
    shape1 = contacts.rigid_contact_shape1.numpy()[:count]
    labels = model.shape_label
    return model, {tuple(sorted((labels[a], labels[b]))) for a, b in zip(shape0, shape1, strict=True)}


def _caught_filtered_pair_warnings(stage, **kwargs):
    builder = newton.ModelBuilder()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        builder.add_usd(stage, **kwargs)
    messages = [str(w.message) for w in caught if "physics:filteredPairs" in str(w.message)]
    categories = {w.category for w in caught if "physics:filteredPairs" in str(w.message)}
    return builder, messages, categories


def _robot_asset_layer(filter_block=False):
    """An anonymous layer whose default prim /Robot is a two-link arm with a static /Robot/block collider."""
    from pxr import Sdf

    asset = _new_stage()
    root = _add_robot(asset, "/Robot", 0.0, "joint")
    _cube(asset, "/Robot/block", (0.5, 0.0, 0.2))
    if filter_block:
        _filter(root, "/Robot/block")
    asset.SetDefaultPrim(asset.GetPrimAtPath("/Robot"))
    layer = Sdf.Layer.CreateAnonymous(".usda")
    layer.TransferContent(asset.GetRootLayer())
    return layer


def _instance(stage, path, layer, pos):
    from pxr import Gf, UsdGeom

    prim = stage.DefinePrim(path, "Xform")
    prim.GetReferences().AddReference(layer.identifier)
    prim.SetInstanceable(True)
    UsdGeom.XformCommonAPI(prim).SetTranslate(Gf.Vec3d(*pos))


_FLOATING = ("/World/A", "/World/B/collider")


@requires("pxr.Usd")
class TestImportUsdFilteredPairs(unittest.TestCase):
    def test_articulation_endpoint_covers_every_link(self):
        """Filter every link of an articulation whose root API is on its root joint, its root body or an ancestor."""
        for root_api_on in ("joint", "body", "ancestor"):
            with self.subTest(root_api_on=root_api_on):
                baseline = _label_pairs(_import(_make_stage(root_api_on)[0]))
                stage, root_a = _make_stage(root_api_on)
                _filter(root_a, _TABLE[0], "/World/robotB/root_joint")
                pairs = _label_pairs(_import(stage))
                self.assertEqual(pairs - baseline, _cross(_ROBOT_A, (_TABLE[0], *_ROBOT_B)))
                self.assertLessEqual(baseline, pairs)
            with self.subTest(root_api_on=root_api_on, excluded_joint_to="/World/robotB/link1"):
                # OpenUSD lists the far endpoint of an excluded joint among robotA's articulatedBodies.
                stage, root_a = _make_stage(root_api_on)
                _add_excluded_joint(stage, "/World/robotA/link1", "/World/robotB/link1")
                baseline = _label_pairs(_import(stage))
                _filter(root_a, _TABLE[0])
                pairs = _label_pairs(_import(stage))
                self.assertEqual(pairs - baseline, _cross(_ROBOT_A, (_TABLE[0],)))

    def test_articulation_target_covers_every_link(self):
        """Filter a collider against every link of a target articulation, authored on either endpoint."""
        for source in ("collider", "articulation"):
            with self.subTest(source=source):
                stage, _ = _make_stage()
                baseline = _label_pairs(_import(_make_stage()[0]))
                if source == "collider":
                    _filter(stage.GetPrimAtPath(_WALL), "/World/robotB/root_joint")
                else:
                    _filter(stage.GetPrimAtPath("/World/robotB/root_joint"), _WALL)
                self.assertEqual(_label_pairs(_import(stage)) - baseline, _cross(_ROBOT_B, (_WALL,)))

    def test_articulation_pairs_stay_per_world(self):
        """Keep articulation filter pairs within each world after ``add_world`` and ``replicate``."""
        stage, root_a = _make_stage()
        _filter(root_a, _TABLE[0])
        template = _import(stage)
        template_pairs = set(template.shape_collision_filter_pairs)
        table = template.shape_label.index(_TABLE[0])
        robot = [template.shape_label.index(path) for path in _ROBOT_A]
        self.assertTrue({tuple(sorted((shape, table))) for shape in robot} <= template_pairs)
        for compose in ("add_world", "replicate"):
            with self.subTest(compose=compose):
                scene = newton.ModelBuilder()
                if compose == "add_world":
                    for _ in range(3):
                        scene.add_world(template)
                else:
                    scene.replicate(template, 3)
                model = scene.finalize(device="cpu")
                shape_world = model.shape_world.numpy()
                pairs = set(model.shape_collision_filter_pairs)
                self.assertEqual(len(pairs), 3 * len(template_pairs))
                for world in range(3):
                    offset = world * template.shape_count
                    for shape in robot:
                        self.assertIn(tuple(sorted((shape + offset, table + offset))), pairs)
                for a, b in pairs:
                    self.assertEqual(shape_world[a], shape_world[b])
                self.assertEqual(sorted(np.unique(shape_world).tolist()), [0, 1, 2])

    def test_unsupported_endpoints_warn(self):
        """Warn for a filteredPairs relationship that names or sits on a prim with no collision participant."""
        cases = {
            # An Xform that groups colliders is not a collider, body or articulation.
            "container target": ("/World/robotA/root_joint", "/World/table", "/World/table"),
            # A joint that is not an articulation root.
            "non-root joint source": ("/World/robotA/joint1", _WALL, "/World/robotA/joint1"),
            "plain Xform source": ("/World/table", _WALL, "/World/table"),
        }
        for name, (source, target, reported) in cases.items():
            with self.subTest(name):
                stage, _ = _make_stage()
                _filter(stage.GetPrimAtPath(source), target)
                with self.assertWarnsRegex(newton.NewtonWarning, _filtered_pairs_warning(reported)):
                    newton.ModelBuilder().add_usd(stage)

    def test_noncolliding_endpoints_warn_at_the_caller(self):
        """Warn, from the add_usd() call, for an endpoint whose shapes are all disabled or visual-only."""
        from pxr import UsdGeom, UsdPhysics

        def disable(path):
            def mutate(stage):
                UsdPhysics.CollisionAPI(stage.GetPrimAtPath(path)).GetCollisionEnabledAttr().Set(False)

            return mutate

        def add_visual_body(stage):
            UsdPhysics.RigidBodyAPI.Apply(UsdGeom.Xform.Define(stage, "/World/V").GetPrim())
            UsdGeom.Cube.Define(stage, "/World/V/mesh")

        cases = {
            "disabled target": (disable("/World/D"), "/World/C", "/World/D", "/World/D"),
            "disabled source": (disable("/World/C"), "/World/C", "/World/D", "/World/C"),
            "visual-only body target": (add_visual_body, "/World/C", "/World/V", "/World/V"),
        }
        for name, (mutate, source, target, reported) in cases.items():
            with self.subTest(name):
                stage = _floating_stage()
                mutate(stage)
                baseline = set(_import(stage, load_visual_shapes=True).shape_collision_filter_pairs)
                _filter(stage.GetPrimAtPath(source), target)
                builder = newton.ModelBuilder()
                with self.assertWarnsRegex(newton.NewtonWarning, _filtered_pairs_warning(reported)) as caught:
                    builder.add_usd(stage, load_visual_shapes=True)
                self.assertIn("disabled or visual-only", str(caught.warning))
                self.assertEqual(caught.filename, __file__)
                self.assertEqual(set(builder.shape_collision_filter_pairs), baseline)

    def test_target_outside_the_import_warns(self):
        """Warn when a filteredPairs target exists on the stage but lies outside the imported ``root_path``."""
        stage, root_a = _make_stage()
        _filter(root_a, _TABLE[0])
        with self.assertWarnsRegex(newton.NewtonWarning, _filtered_pairs_warning(_TABLE[0])):
            newton.ModelBuilder().add_usd(stage, root_path="/World/robotA")

    def test_unrelated_pairs_and_self_collision_are_unchanged(self):
        """Leave unrelated pairs colliding and keep each articulation's self-collision filters."""
        for enable_self_collisions in (True, False):
            with self.subTest(enable_self_collisions=enable_self_collisions):
                baseline = _label_pairs(_import(_make_stage()[0], enable_self_collisions=enable_self_collisions))
                stage, root_a = _make_stage()
                _filter(root_a, _TABLE[0])
                builder = _import(stage, enable_self_collisions=enable_self_collisions)
                pairs = _label_pairs(builder)
                self.assertEqual(pairs - baseline, _cross(_ROBOT_A, (_TABLE[0],)))
                # Self-collision filters of both arms are the baseline's.
                for robot in (_ROBOT_A, _ROBOT_B):
                    internal = _cross(robot[:1], robot[1:])
                    self.assertEqual(pairs & internal, baseline & internal)
                untouched = _cross(_ROBOT_A, (_TABLE[1], _WALL)) | _cross(_ROBOT_B, (*_TABLE, _WALL))
                self.assertFalse(pairs & untouched)

    def test_floating_articulation_on_a_collider_covers_every_link(self):
        """A floating articulation root that is also a collider and a body filters both links, either direction."""
        baseline = _label_pairs(_import(_floating_stage()))
        for direction in ("from root", "to root", "both"):
            with self.subTest(direction=direction):
                stage = _floating_stage()
                if direction in ("from root", "both"):
                    _filter(stage.GetPrimAtPath("/World/A"), "/World/C")
                if direction in ("to root", "both"):
                    _filter(stage.GetPrimAtPath("/World/C"), "/World/A")
                builder = _import(stage)
                self.assertEqual(_label_pairs(builder) - baseline, _cross(_FLOATING, ("/World/C",)))
                pairs = builder.shape_collision_filter_pairs
                self.assertEqual(len(pairs), len(set(pairs)))

    def test_collocated_root_migration_keeps_one_shape(self):
        """The documented migrations for a root that is also a collider filter only the root link."""

        def move_root_api_to_ancestor(stage):
            from pxr import UsdPhysics

            stage.GetPrimAtPath("/World/A").RemoveAPI(UsdPhysics.ArticulationRootAPI)
            UsdPhysics.ArticulationRootAPI.Apply(stage.GetPrimAtPath("/World"))
            return "/World/A"

        def move_collider_to_child(stage):
            from pxr import UsdPhysics

            stage.GetPrimAtPath("/World/A").RemoveAPI(UsdPhysics.CollisionAPI)
            _cube(stage, "/World/A/collider", (0.0, 0.0, 0.0))
            return "/World/A/collider"

        for migrate in (move_root_api_to_ancestor, move_collider_to_child):
            with self.subTest(migrate.__name__):
                stage = _floating_stage()
                collider = migrate(stage)
                baseline = _label_pairs(_import(stage))
                _filter(stage.GetPrimAtPath(collider), "/World/C")
                self.assertEqual(_label_pairs(_import(stage)) - baseline, {(collider, "/World/C")})

    def test_collider_endpoint_stays_one_shape(self):
        """A collider that is not an articulation root filters only itself."""
        baseline = _label_pairs(_import(_floating_stage()))
        stage = _floating_stage()
        _filter(stage.GetPrimAtPath("/World/B/collider"), "/World/C")
        self.assertEqual(_label_pairs(_import(stage)) - baseline, {("/World/B/collider", "/World/C")})

    def test_filtered_pair_suppresses_contact_and_control_survives(self):
        """The finalized CPU model holds the pairs, and collision skips them while the control pair still touches."""
        stage = _floating_stage()
        _filter(stage.GetPrimAtPath("/World/A"), "/World/C")
        _, unfiltered = _contact_label_pairs(_import(_floating_stage()))
        self.assertLessEqual(_cross(_FLOATING, ("/World/C",)) | {("/World/B/collider", "/World/D")}, unfiltered)
        builder = _import(stage)
        model, touching = _contact_label_pairs(builder)
        labels = model.shape_label
        index = {label: i for i, label in enumerate(labels)}
        for pair in _cross(_FLOATING, ("/World/C",)):
            self.assertIn(tuple(sorted(index[p] for p in pair)), model.shape_collision_filter_pairs)
        self.assertFalse(touching & _cross(_FLOATING, ("/World/C",)))
        self.assertIn(("/World/B/collider", "/World/D"), touching)

    def test_articulation_with_no_colliding_shape_warns(self):
        """Name an articulation endpoint whose links have no colliding shape."""
        stage, root_a = _make_stage()
        for path in _ROBOT_A:
            stage.GetPrimAtPath(path).GetAttribute("physics:collisionEnabled").Set(False)
        _filter(root_a, _WALL)
        _, messages, categories = _caught_filtered_pair_warnings(stage)
        self.assertEqual(categories, {newton.NewtonWarning})
        self.assertTrue(any("/World/robotA/root_joint" in m and "no colliding shapes" in m for m in messages), messages)

    def test_root_filtering_its_own_member_keeps_other_self_pairs(self):
        """A root targeting its last link filters it against the others and leaves a nonadjacent control pair alone."""
        links = ("base", "link1", "link2", "link3")
        paths = [f"/World/arm/{name}/collider" for name in links]

        def stage_with(filtered):
            stage = _new_stage()
            root = _add_robot(stage, "/World/arm", 0.0, "joint", link_names=links)
            if filtered:
                _filter(root, paths[3])
            return stage

        baseline = _label_pairs(_import(stage_with(False), enable_self_collisions=True))
        pairs = _label_pairs(_import(stage_with(True), enable_self_collisions=True))
        self.assertEqual(pairs - baseline, _cross(paths[3:], paths[:2]))
        self.assertIn(tuple(sorted(paths[2:])), pairs)
        self.assertNotIn(tuple(sorted((paths[0], paths[2]))), pairs)

    def test_ignored_link_and_collapsed_joints(self):
        """An ignored link drops out of the expansion; collapsing fixed joints keeps the pairs on the same shapes."""
        stage, root_a = _make_stage()
        _filter(root_a, _TABLE[0])
        builder = _import(stage, ignore_paths=["/World/robotA/link1"])
        self.assertEqual(
            {pair for pair in _label_pairs(builder) if _TABLE[0] in pair}, _cross(_ROBOT_A[:1], (_TABLE[0],))
        )
        stage, root_a = _make_stage()
        _filter(root_a, _TABLE[0])
        collapsed = _label_pairs(_import(stage, collapse_fixed_joints=True))
        self.assertLessEqual(_cross(_ROBOT_A, (_TABLE[0],)), collapsed)

    def test_directed_sources_report_each_lost_relationship(self):
        """A supported A -> unsupported X and X -> valid B warn for both relationships; empty relationships stay quiet."""
        from pxr import UsdGeom

        stage, _ = _make_stage()
        UsdGeom.Xform.Define(stage, "/World/X")
        _filter(stage.GetPrimAtPath(_WALL), "/World/X")
        _filter(stage.GetPrimAtPath("/World/X"), _TABLE[0])
        _filter(stage.GetPrimAtPath(_TABLE[1]))
        stage.GetPrimAtPath(_ROBOT_B[0]).CreateRelationship("physics:filteredPairs").ClearTargets(True)
        _, messages, categories = _caught_filtered_pair_warnings(stage)
        self.assertEqual(categories, {newton.NewtonWarning})
        self.assertTrue(any(m.startswith(f"{_WALL} <-> /World/X:") for m in messages), messages)
        self.assertTrue(any(m.startswith(f"/World/X <-> {_TABLE[0]}:") for m in messages), messages)
        self.assertEqual(len(messages), 2, messages)
        self.assertFalse(any(_TABLE[1] in m or _ROBOT_B[0] in m for m in messages), messages)

    def test_unresolved_target_reasons_are_distinct(self):
        """Missing, outside-root and present-but-unsupported targets warn with different reasons, once per source."""
        stage, root_a = _make_stage()
        _filter(root_a, "/World/missing", _TABLE[0], "/World/robotA", *(f"/World/missing{i}" for i in range(6)))
        _, messages, _ = _caught_filtered_pair_warnings(stage, root_path="/World/robotA")
        self.assertEqual(len(messages), 1, messages)
        (message,) = messages
        self.assertIn("does not exist", message)
        self.assertIn(f"{_TABLE[0]} (it is outside the imported root_path /World/robotA)", message)
        self.assertIn("/World/robotA (it produced no collision participant", message)
        self.assertIn("9 of 9 targets", message)
        self.assertIn("and 5 more", message)

    def test_one_skipped_target_among_imported_ones_is_counted(self):
        """Count a single skipped target alongside the targets that were imported."""
        stage, root_a = _make_stage()
        _filter(root_a, _TABLE[0], "/World/missing", _WALL)
        builder, messages, categories = _caught_filtered_pair_warnings(stage)
        self.assertEqual(categories, {newton.NewtonWarning})
        self.assertEqual(
            messages,
            [
                "/World/robotA/root_joint <-> /World/missing: physics:filteredPairs was not imported because "
                "/World/missing: the target path does not exist. 1 of 3 targets of /World/robotA/root_joint were skipped."
            ],
        )
        self.assertLessEqual(_cross(_ROBOT_A, (_TABLE[0], _WALL)), _label_pairs(builder))

    def test_env_copies_resolve_by_path(self):
        """One import of two env copies filters each robot against its own table, and an explicit path crosses envs."""
        stage = _new_stage()
        roots = []
        for env in range(2):
            roots.append(_add_robot(stage, f"/World/envs/env_{env}/robot", 2.0 * env, "joint"))
            _cube(stage, f"/World/envs/env_{env}/table", (2.0 * env + 0.5, 0.0, 0.2))
        robot = [[f"/World/envs/env_{env}/robot/{name}/collider" for name in ("base", "link1")] for env in range(2)]
        table = [f"/World/envs/env_{env}/table" for env in range(2)]
        for env in range(2):
            _filter(roots[env], table[env])
        pairs = _label_pairs(_import(stage))
        self.assertLessEqual(_cross(robot[0], table[:1]) | _cross(robot[1], table[1:]), pairs)
        self.assertFalse(pairs & (_cross(robot[0], table[1:]) | _cross(robot[1], table[:1])))
        _filter(roots[1], table[1], table[0])
        self.assertLessEqual(_cross(robot[1], table[:1]), _label_pairs(_import(stage)))

    def test_separately_imported_root_warns_and_needs_an_explicit_pair(self):
        """A target in another import warns; the caller adds the pair after composition from the returned maps."""
        stage = _new_stage()
        root = _add_robot(stage, "/World/envs/env_1/robot", 2.0, "joint")
        _cube(stage, "/World/envs/env_0/table", (0.5, 0.0, 0.2))
        _filter(root, "/World/envs/env_0/table")
        builder = newton.ModelBuilder()
        table_result = builder.add_usd(stage, root_path="/World/envs/env_0")
        with self.assertWarnsRegex(newton.NewtonWarning, r"outside the imported root_path /World/envs/env_1"):
            robot_result = builder.add_usd(stage, root_path="/World/envs/env_1")
        table_shape = table_result["path_shape_map"]["/World/envs/env_0/table"]
        self.assertFalse([pair for pair in builder.shape_collision_filter_pairs if table_shape in pair])
        robot_body = robot_result["path_body_map"]["/World/envs/env_1/robot/link1"]
        for shape in builder.body_shapes[robot_body]:
            builder.add_shape_collision_filter_pair(shape, table_shape)
        model = builder.finalize(device="cpu")
        self.assertIn(
            tuple(sorted((builder.body_shapes[robot_body][0], table_shape))), model.shape_collision_filter_pairs
        )

    def test_articulation_and_cable_endpoints(self):
        """An articulation endpoint against a cable filters every link against every cable segment."""
        stage, root_a = _make_stage()
        _add_cable_curve(stage, "/World/Cable", [(0.0, 2.0, 1.0), (0.1, 2.0, 1.0), (0.2, 2.0, 1.0)])
        _filter(root_a, "/World/Cable")
        builder = newton.ModelBuilder()
        builder.add_usd(stage)
        robot = {builder.shape_label.index(path) for path in _ROBOT_A}
        cable = {i for i, label in enumerate(builder.shape_label) if label.startswith("/World/Cable")}
        self.assertEqual(len(cable), 2)
        expected = {(min(a, c), max(a, c)) for a in robot for c in cable}
        self.assertLessEqual(expected, set(builder.shape_collision_filter_pairs))

    def test_deformable_owner_above_root_path_keeps_its_filters(self):
        """A deformable body prim above root_path filters its cable as authoring on the cable does."""
        from pxr import UsdGeom

        def import_cable(source):
            stage = _new_stage()
            owner = UsdGeom.Xform.Define(stage, "/World/Owner").GetPrim()
            owner.AddAppliedSchema("PhysicsDeformableBodyAPI")
            cable = _add_cable_curve(stage, "/World/Owner/Cable", [(0.1 * i, 0.0, 1.0) for i in range(4)]).GetPrim()
            if source == "owner":
                _filter(owner, "/World/Owner/Cable")
            elif source == "cable":
                _filter(cable, "/World/Owner")
            return _label_pairs(_import(stage, root_path="/World/Owner/Cable"))

        nonadjacent = ("/World/Owner/Cable_edge_capsule_0", "/World/Owner/Cable_edge_capsule_2")
        self.assertNotIn(nonadjacent, import_cable(None))
        self.assertIn(nonadjacent, import_cable("owner"))
        self.assertEqual(import_cable("owner"), import_cable("cable"))

    def test_instanced_articulation_target(self):
        """A collider targeting an instanced articulation through its instance proxy path filters every link."""
        stage = _new_stage()
        _instance(stage, "/World/robot", _robot_asset_layer(), (0.0, 0.0, 0.0))
        _cube(stage, _WALL, (3.0, 0.0, 0.5))
        self.assertTrue(stage.GetPrimAtPath("/World/robot/root_joint").IsInstanceProxy())
        baseline = _label_pairs(_import(stage))
        _filter(stage.GetPrimAtPath(_WALL), "/World/robot/root_joint")
        links = [f"/World/robot/{name}/collider" for name in ("base", "link1")]
        self.assertEqual(_label_pairs(_import(stage)) - baseline, _cross(links, (_WALL,)))

    def test_relationship_inside_an_instanced_asset_stays_in_its_instance(self):
        """Each instance of an asset whose root filters an internal block filters only its own block."""
        layer = _robot_asset_layer(filter_block=True)
        stage = _new_stage()
        for env in range(2):
            _instance(stage, f"/World/env_{env}/robot", layer, (2.0 * env, 0.0, 0.0))
        self.assertEqual(
            [
                str(t)
                for t in stage.GetPrimAtPath("/World/env_1/robot/root_joint")
                .GetRelationship("physics:filteredPairs")
                .GetTargets()
            ],
            ["/World/env_1/robot/block"],
        )
        pairs = _label_pairs(_import(stage))
        links = [[f"/World/env_{env}/robot/{name}/collider" for name in ("base", "link1")] for env in range(2)]
        blocks = [f"/World/env_{env}/robot/block" for env in range(2)]
        self.assertLessEqual(_cross(links[0], blocks[:1]) | _cross(links[1], blocks[1:]), pairs)
        self.assertFalse(pairs & (_cross(links[0], blocks[1:]) | _cross(links[1], blocks[:1])))


if __name__ == "__main__":
    unittest.main(verbosity=2, failfast=False)
