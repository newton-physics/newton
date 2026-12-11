# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import re
import unittest

import numpy as np
import warp as wp

import newton
from newton._src.viewer.viewer_file import depointer_as_key, pointer_as_key, transfer_to_model
from newton.tests.unittest_utils import add_function_test, get_test_devices, requires

ShapeConfig = newton.ModelBuilder.ShapeConfig
VISIBLE = newton.ShapeFlags.VISIBLE
COLLIDE_SHAPES = newton.ShapeFlags.COLLIDE_SHAPES

# (label, top height [m], visible, colliding, groups) of boxes stacked below a downward ray.
_STACK = (
    ("robot/visual", 1.6, True, False, ("robot",)),
    ("robot/collider", 1.4, False, True, ("robot",)),
    ("prop", 1.0, True, True, ("props",)),
    ("marker", 0.8, True, False, ("markers", "props")),
)
_TERRAIN = (
    ("terrain/a", 0.5, True, True, ("terrain",)),
    ("terrain/b", 0.3, True, True, ("terrain",)),
)

_RAY_FILTERS = (
    newton.ShapeFilter(groups=["terrain"]),
    newton.ShapeFilter(flags=COLLIDE_SHAPES),
    newton.ShapeFilter(flags=COLLIDE_SHAPES, exclude_shapes="robot/*"),
    newton.ShapeFilter(flags=VISIBLE, exclude_groups=["robot"]),
    newton.ShapeFilter(groups=["markers"]),
    newton.ShapeFilter(groups=["props"], exclude_groups=["markers"]),
    newton.ShapeFilter(shapes=["robot/visual"]),
    newton.ShapeFilter(shapes=["ground"]),
)


def _stack_world(stack) -> newton.ModelBuilder:
    """A body holding boxes whose tops are at the heights of ``stack``."""
    builder = newton.ModelBuilder()
    body = builder.add_body(label="robot")
    for label, top, visible, colliding, groups in stack:
        cfg = ShapeConfig(
            is_visible=visible, has_shape_collision=colliding, has_particle_collision=colliding, groups=groups
        )
        builder.add_shape_box(
            body, xform=wp.transform((0.0, 0.0, top - 0.05), wp.quat_identity()), hx=0.5, hy=0.5, hz=0.05,
            cfg=cfg, label=label,
        )  # fmt: skip
    return builder


def _scene() -> newton.ModelBuilder:
    """Worlds that differ in shapes, shape counts, and group registration order, over a global ground."""
    builder = newton.ModelBuilder()
    builder.add_ground_plane(cfg=ShapeConfig(groups=("terrain",)), label="ground")
    for stack in (_STACK, (*reversed(_STACK[2:]), _TERRAIN[0]), (*_STACK[:2], *_TERRAIN), ()):
        builder.add_world(_stack_world(stack))
    return builder


def _cast_down(model: newton.Model, shape_filter: int | None, device) -> tuple[np.ndarray, np.ndarray]:
    """Hit distances and shapes of one ray per world cast straight down from z = 3 m."""
    count = model.world_count
    dist = wp.empty(count, dtype=float, device=device)
    shape_id = wp.empty(count, dtype=wp.int32, device=device)
    newton.intersect_ray(
        model,
        ray_origins=wp.full(count, wp.vec3(0.0, 0.0, 3.0), dtype=wp.vec3, device=device),
        ray_directions=wp.full(count, wp.vec3(0.0, 0.0, -1.0), dtype=wp.vec3, device=device),
        ray_worlds=wp.array(np.arange(count), dtype=wp.int32, device=device),
        shape_filter=shape_filter,
        out_dist=dist,
        out_shape_id=shape_id,
    )
    return dist.numpy(), shape_id.numpy()


class TestShapeGroups(unittest.TestCase):
    def test_groups_from_config_patterns_and_merges(self):
        """Assign groups by config and pattern, and keep them by name across merges."""
        sub = newton.ModelBuilder()
        sub.add_shape_group("tools")
        body = sub.add_body()
        sub.add_shape_sphere(body, radius=0.1, label="gripper_left", cfg=ShapeConfig(groups=("robot",)))
        sub.add_shape_sphere(body, radius=0.1, label="gripper_right")
        sub.add_shape_sphere(body, radius=0.1, label="base")
        sub.add_shape_group("gripper", shapes=re.compile(r"gripper_.*"))
        np.testing.assert_array_equal(sub.shape_groups, [0b110, 0b100, 0])
        self.assertEqual(sub.shape_group_names, ["tools", "robot", "gripper"])

        scene = newton.ModelBuilder()
        scene.add_ground_plane(cfg=ShapeConfig(groups=("gripper", "terrain")))
        scene.replicate(sub, 2)
        self.assertEqual(scene.shape_group_names, ["gripper", "terrain", "tools", "robot"])
        np.testing.assert_array_equal(scene.shape_groups, [0b11] + [0b1001, 0b1, 0] * 2)

        model = scene.finalize(device="cpu")
        self.assertEqual(model.shape_group_names, ["gripper", "terrain", "tools", "robot"])
        np.testing.assert_array_equal(model.shape_groups.numpy(), scene.shape_groups)
        with self.assertWarns(newton.NewtonDeprecationWarning):
            self.assertIs(model.shape_filter, model.shape_groups)

    @requires("scipy")
    def test_groups_follow_mesh_approximation(self):
        """Copy groups to the visual and convex shapes of an approximated mesh."""
        builder = newton.ModelBuilder()
        shape = builder.add_shape_mesh(
            builder.add_body(), mesh=newton.Mesh.create_box(0.2), cfg=ShapeConfig(groups=("robot",))
        )
        builder.approximate_meshes(method="convex_hull", shape_indices=[shape], keep_visual_shapes=True)
        self.assertEqual(builder.shape_count, 2)
        np.testing.assert_array_equal(builder.shape_groups, [1, 1])

    def test_groups_from_mjcf_geom_groups(self):
        """Map MJCF geom groups to shape groups only when asked."""
        mjcf = """
        <mujoco>
          <default>
            <default class="collision"><geom group="3"/></default>
          </default>
          <worldbody>
            <geom name="floor" type="plane" size="1 1 0.1"/>
            <body name="robot">
              <freejoint/>
              <geom name="visual" type="sphere" size="0.1" group="1" contype="0" conaffinity="0"/>
              <geom name="collider" class="collision" type="box" size="0.1 0.1 0.1"/>
            </body>
          </worldbody>
        </mujoco>
        """
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf, geom_groups_as_shape_groups=True)
        groups = {
            label.rpartition("/")[2]: [builder.shape_group_names[i] for i in range(32) if bits >> i & 1]
            for label, bits in zip(builder.shape_label, builder.shape_groups, strict=True)
        }
        self.assertEqual(
            groups, {"floor": ["mujoco_group_0"], "visual": ["mujoco_group_1"], "collider": ["mujoco_group_3"]}
        )

        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf)
        self.assertEqual(builder.shape_group_names, [])

    @requires("pxr.Usd")
    def test_groups_from_usd(self):
        """Read ``newton:shapeGroups`` from a prim and its ancestors."""
        from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdPhysics.Scene.Define(stage, "/physicsScene")

        def author_groups(prim, groups):
            prim.CreateAttribute("newton:shapeGroups", Sdf.ValueTypeNames.TokenArray).Set(Vt.TokenArray(groups))

        robot = UsdGeom.Xform.Define(stage, "/World/Robot").GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(robot)
        author_groups(robot, ["robot"])
        collider = UsdGeom.Cube.Define(stage, "/World/Robot/collider").GetPrim()
        UsdPhysics.CollisionAPI.Apply(collider)
        author_groups(collider, ["colliders", "robot"])
        UsdGeom.Sphere.Define(stage, "/World/Robot/visual")
        panel = UsdGeom.Mesh.Define(stage, "/World/Robot/panel")
        panel.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)])
        panel.CreateFaceVertexCountsAttr([3, 3])
        panel.CreateFaceVertexIndicesAttr([0, 1, 2, 0, 2, 3])
        paint = UsdGeom.Subset.CreateGeomSubset(panel, "paint", UsdGeom.Tokens.face, Vt.IntArray([0]), "materialBind")
        author_groups(paint.GetPrim(), ["paint"])
        material = UsdShade.Material.Define(stage, "/World/Paint")
        shader = UsdShade.Shader.Define(stage, "/World/Paint/Surface")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set((1.0, 0.0, 0.0))
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(paint.GetPrim()).Bind(material)
        ground = UsdGeom.Cube.Define(stage, "/World/ground").GetPrim()
        UsdPhysics.CollisionAPI.Apply(ground)
        author_groups(ground, ["terrain"])

        builder = newton.ModelBuilder()
        builder.add_usd(stage)
        groups = {
            label: {name for i, name in enumerate(builder.shape_group_names) if bits >> i & 1}
            for label, bits in zip(builder.shape_label, builder.shape_groups, strict=True)
        }
        self.assertEqual(
            groups,
            {
                "/World/Robot/visual": {"robot"},
                "/World/Robot/panel": {"robot"},
                "/World/Robot/panel/paint": {"robot", "paint"},
                "/World/Robot/collider": {"robot", "colliders"},
                "/World/ground": {"terrain"},
            },
        )

    def test_filters_select_and_validate(self):
        """Select shapes by every filter criterion and reject invalid groups, filters, and ids."""
        builder = _scene()
        terrain = builder.add_shape_filter(newton.ShapeFilter(groups=["terrain"]))
        self.assertEqual(terrain, 1)
        self.assertEqual(builder.add_shape_filter(newton.ShapeFilter(groups=("terrain",))), terrain)
        builder.add_shape_filter(newton.ShapeFilter(exclude_shapes=re.compile(r"robot/.*")))
        model = builder.finalize(device="cpu")

        cases = {
            newton.ShapeFilter(): range(model.shape_count),
            newton.ShapeFilter(flags=VISIBLE): [0, 1, 3, 4, 5, 6, 7, 8, 10, 11],
            newton.ShapeFilter(flags=COLLIDE_SHAPES, exclude_shapes="robot/*"): [0, 3, 6, 7, 10, 11],
            newton.ShapeFilter(groups=["props"], exclude_groups=["markers"]): [3, 6],
            newton.ShapeFilter(flags=VISIBLE, shapes=["robot/*", "marker"]): [1, 4, 5, 8],
            newton.ShapeFilter(shapes=[0, 2]): [0, 2],
        }
        for shape_filter, expected in cases.items():
            with self.subTest(shape_filter=shape_filter):
                np.testing.assert_array_equal(shape_filter.select(model), list(expected))

        with self.assertRaisesRegex(ValueError, "Unknown shape group 'missing'"):
            newton.ShapeFilter(exclude_groups=["missing"]).select(model)
        with self.assertRaisesRegex(TypeError, "sequence of group names"):
            newton.ShapeFilter(groups="terrain")
        with self.assertRaisesRegex(ValueError, "registered shape filters"):
            newton.ModelBuilder().add_builder(builder)
        rays = {
            "ray_origins": wp.zeros(1, dtype=wp.vec3, device="cpu"),
            "ray_directions": wp.zeros(1, dtype=wp.vec3, device="cpu"),
            "ray_worlds": wp.zeros(1, dtype=wp.int32, device="cpu"),
        }
        with self.assertRaisesRegex(ValueError, "Unknown shape filter id 3"):
            newton.intersect_ray(model, **rays, shape_filter=3)
        with self.assertRaisesRegex(ValueError, "shape_filter requires backend='warp'"):
            newton.intersect_ray(model, **rays, shape_filter=terrain, backend="optix")

        with self.assertRaisesRegex(ValueError, "counterpart_shapes: .* selected no shapes"):
            newton.sensors.SensorContact(
                model, sensing_shapes=[1], counterpart_shapes=newton.ShapeFilter(groups=["terrain"], shapes=[1])
            )

        # Recordings keep registered filters, so filter ids stay valid on playback.
        played = newton.Model()
        played.shape_group_names = ["old"]
        transfer_to_model(depointer_as_key(pointer_as_key({"model": model}))["model"], played)
        self.assertEqual(played.shape_group_names, model.shape_group_names)
        self.assertEqual(played._shape_filters, model._shape_filters)

        limited = newton.ModelBuilder()
        for i in range(32):
            limited.add_shape_group(f"group_{i}")
        with self.assertRaisesRegex(ValueError, "at most 32 shape groups"):
            limited.add_shape_group("one_too_many")
        source = newton.ModelBuilder()
        source.add_particle((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 1.0)
        source.add_shape_sphere(-1, radius=0.1, cfg=ShapeConfig(groups=("one_too_many",)))
        with self.assertRaisesRegex(ValueError, "at most 32 shape groups"):
            limited.add_builder(source)
        self.assertEqual((len(limited.particle_q), len(limited.particle_qd), limited.shape_count), (0, 0, 0))
        with self.assertRaisesRegex(TypeError, "sequence of shape group names"):
            limited.add_shape_sphere(-1, radius=0.1, cfg=ShapeConfig(groups="group_0"))


def test_intersect_ray_shape_filters(test: TestShapeGroups, device):
    """Hit the nearest shape each filter selects, through the BVH and the direct single-shape path."""
    tops = {"ground": 0.0, **{label: top for label, top, *_ in (*_STACK, *_TERRAIN)}}

    def assert_nearest_hits(model, filters):
        for shape_filter, shape_filter_id in filters:
            with test.subTest(shape_filter=shape_filter):
                selected = shape_filter.select(model)
                worlds = model.shape_world.numpy()[selected]
                expected = [
                    max(selected[(worlds == w) | (worlds == -1)], key=lambda s: tops[model.shape_label[s]], default=-1)
                    for w in range(model.world_count)
                ]
                dist, shape_id = _cast_down(model, shape_filter_id, device)
                np.testing.assert_array_equal(shape_id, expected)
                expected_dist = [3.0 - tops[model.shape_label[s]] if s >= 0 else -1.0 for s in expected]
                np.testing.assert_allclose(dist, expected_dist, atol=1.0e-5)

    default_filter = newton.ShapeFilter(flags=VISIBLE)
    unfiltered = _scene().finalize(device=device)
    test.assertEqual(unfiltered.bvh_shapes_group_roots.shape[0], unfiltered.world_count + 1)
    assert_nearest_hits(unfiltered, [(default_filter, None)])

    builder = _scene()
    ids = [builder.add_shape_filter(shape_filter) for shape_filter in _RAY_FILTERS]
    model = builder.finalize(device=device)
    # Filters, in select() as in ray queries, treat a fully transparent shape as not VISIBLE.
    opacity = model.shape_opacity.numpy()
    opacity[model.shape_label.index("robot/visual")] = 0.0
    model.shape_opacity.assign(opacity)
    model.bvh_build_shapes(model.state())
    test.assertGreater(model._bvh_shape_class_count, 1)
    direct = [model._bvh_shape_filter(shape_filter).world_leaves is not None for shape_filter in ids]
    test.assertEqual(direct, [False] * 4 + [True] * 4)
    assert_nearest_hits(model, [(default_filter, None), *zip(_RAY_FILTERS, ids, strict=True)])

    if wp.get_device(device).is_cuda:
        # A captured refit and query see world 1's prop lifted by 0.5 m.
        state, count = model.state(), model.world_count
        rays = {
            "ray_origins": wp.full(count, wp.vec3(0.0, 0.0, 3.0), dtype=wp.vec3, device=device),
            "ray_directions": wp.full(count, wp.vec3(0.0, 0.0, -1.0), dtype=wp.vec3, device=device),
            "ray_worlds": wp.array(np.arange(count), dtype=wp.int32, device=device),
            "out_dist": wp.empty(count, dtype=float, device=device),
            "out_shape_id": wp.empty(count, dtype=wp.int32, device=device),
        }
        model.bvh_refit_shapes(state)
        with wp.ScopedCapture(device) as capture:
            model.bvh_refit_shapes(state)
            newton.intersect_ray(model, **rays, shape_filter=ids[5])
        body_q = state.body_q.numpy()
        body_q[1, 2] += 0.5
        state.body_q.assign(body_q)
        wp.capture_launch(capture.graph)
        np.testing.assert_allclose(rays["out_dist"].numpy(), [2.0, 1.5, -1.0, -1.0], atol=1.0e-5)


def test_intersect_ray_shape_filter_variant_rows(test: TestShapeGroups, device):
    """Keep a variant row's leaf while it holds a shape, and apply only the flags a filter sets."""

    def variant(with_site: bool) -> newton.ModelBuilder:
        builder = newton.ModelBuilder()
        body = builder.add_body()
        builder.add_shape_box(body, hx=0.2, hy=0.2, hz=0.2)
        if with_site:
            site = builder.add_site(body, xform=wp.transform((0.0, 0.0, 0.5), wp.quat_identity()), scale=(0.1,) * 3)
            builder.add_shape_group("markers", shapes=[site])
        return builder

    env = newton.ModelBuilder()
    env.add_body_variants(env.add_body(), [variant(True), variant(False)])
    builder = newton.ModelBuilder()
    builder.replicate(env, 2)
    filters = [
        builder.add_shape_filter(newton.ShapeFilter(groups=["markers"])),
        builder.add_shape_filter(newton.ShapeFilter(flags=newton.ShapeFlags.SITE)),
    ]
    model = builder.finalize(device=device)
    model.select_body_variants(wp.array([0, 1], dtype=wp.int32, device=device))
    model.bvh_refit_shapes(model.state())
    site_row = newton.ShapeFilter(groups=["markers"]).select(model)[0]
    for shape_filter in filters:
        with test.subTest(shape_filter=shape_filter):
            np.testing.assert_array_equal(_cast_down(model, shape_filter, device)[1], [site_row, -1])


devices = get_test_devices()
add_function_test(
    TestShapeGroups, "test_intersect_ray_shape_filters", test_intersect_ray_shape_filters, devices=devices
)
add_function_test(
    TestShapeGroups,
    "test_intersect_ray_shape_filter_variant_rows",
    test_intersect_ray_shape_filter_variant_rows,
    devices=devices,
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
