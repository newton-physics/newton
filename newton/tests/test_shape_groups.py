# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import re
import unittest

import numpy as np
import warp as wp

import newton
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
_TOPS = {"ground": 0.0, **{label: top for label, top, *_ in (*_STACK, *_TERRAIN)}}

# Queried groups, defined over the scene's assigned groups ("robot", "props", "markers", "terrain").
_QUERY_GROUPS = {
    "colliders": {"flags": COLLIDE_SHAPES},
    "lidar": {"flags": COLLIDE_SHAPES, "exclude_shapes": "robot/*"},
    "camera": {"flags": VISIBLE, "exclude_groups": ["robot"]},
    "props_only": {"groups": ["props"], "exclude_groups": ["markers"]},
    "robot_visual": {"shapes": ["robot/visual"]},
    "ground_only": {"shapes": re.compile("ground")},
}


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
    """Worlds that differ in shapes, shape counts, and group order, over a global ground."""
    builder = newton.ModelBuilder()
    builder.add_ground_plane(cfg=ShapeConfig(groups=("terrain",)), label="ground")
    for stack in (_STACK, (*reversed(_STACK[2:]), _TERRAIN[0]), (*_STACK[:2], *_TERRAIN), ()):
        builder.add_world(_stack_world(stack))
    return builder


def _group_shapes(model: newton.Model, name: str) -> list[int]:
    return model._shape_groups[name].shapes.tolist()


def _cast_down(model: newton.Model, shape_group: str | None, device) -> tuple[np.ndarray, np.ndarray]:
    """Hit distances and shapes of one ray per world cast straight down from z = 3 m."""
    count = model.world_count
    dist = wp.empty(count, dtype=float, device=device)
    shape_id = wp.empty(count, dtype=wp.int32, device=device)
    newton.intersect_ray(
        model,
        ray_origins=wp.full(count, wp.vec3(0.0, 0.0, 3.0), dtype=wp.vec3, device=device),
        ray_directions=wp.full(count, wp.vec3(0.0, 0.0, -1.0), dtype=wp.vec3, device=device),
        ray_worlds=wp.array(np.arange(count), dtype=wp.int32, device=device),
        shape_group=shape_group,
        out_dist=dist,
        out_shape_id=shape_id,
    )
    return dist.numpy(), shape_id.numpy()


class TestShapeGroups(unittest.TestCase):
    def test_groups_from_config_criteria_and_merges(self):
        """Assign groups by config and criteria, before or after replication, and keep them across merges."""
        env = newton.ModelBuilder()
        body = env.add_body()
        env.add_shape_sphere(body, radius=0.1, label="gripper_left", cfg=ShapeConfig(groups=("robot",)))
        env.add_shape_sphere(body, radius=0.1, label="gripper_right")
        env.add_shape_sphere(body, radius=0.1, label="base", cfg=ShapeConfig(is_visible=False))
        # Defined before the shape it selects; resolved when env is replicated.
        env.add_shape_group("tools", groups=["gripper"])
        env.add_shape_group("gripper", shapes=re.compile(r"gripper_.*"))
        env.add_shape_group("unused")
        env.add_shape_sphere(body, radius=0.1, label="gripper_tip")

        scene = newton.ModelBuilder()
        scene.add_ground_plane(cfg=ShapeConfig(groups=("terrain", "gripper")))
        scene.replicate(env, 2)
        scene.add_world(_stack_world(_STACK))
        # Defined after replication, so it covers every world.
        scene.add_shape_group("visible_robot", flags=VISIBLE, groups=["robot", "tools"], exclude_shapes=[2])
        scene.add_shape_group("not_terrain", exclude_groups=["terrain", "unused"])

        model = scene.finalize(device="cpu")
        groups = {name: _group_shapes(model, name) for name in model._shape_groups}
        self.assertEqual(
            groups,
            {
                "terrain": [0],
                "gripper": [0, 1, 2, 4, 5, 6, 8],
                "robot": [1, 5, 9, 10],
                "tools": [1, 2, 4, 5, 6, 8],
                "unused": [],
                "props": [11, 12],
                "markers": [12],
                "visible_robot": [1, 4, 5, 6, 8, 9],
                "not_terrain": list(range(1, 13)),
            },
        )

    def test_group_criteria_validate(self):
        """Reject malformed definitions and queries, and unknown groups before changing the destination."""
        builder = newton.ModelBuilder()
        builder.add_shape_group("a", groups=["b"])
        with self.assertRaisesRegex(ValueError, "cannot depend on itself"):
            builder.add_shape_group("b", exclude_groups=["a"])
        with self.assertRaisesRegex(ValueError, "'a' is already defined"):
            builder.add_shape_group("a", flags=VISIBLE)
        builder.add_shape_group("a")  # a group without criteria declares the name only
        with self.assertRaisesRegex(ValueError, "at least one ShapeFlags"):
            builder.add_shape_group("c", flags=0)
        with self.assertRaisesRegex(TypeError, "got the string 'b'"):
            builder.add_shape_group("c", groups="b")
        with self.assertRaisesRegex(TypeError, "Expected a glob string"):
            builder.add_shape_group("c", shapes=("x",))
        with self.assertRaisesRegex(ValueError, "non-empty strings"):
            builder.add_shape_sphere(-1, radius=0.1, cfg=ShapeConfig(groups=("",)))

        # "b" is unknown, so neither a merge nor finalize can resolve "a".
        scene = newton.ModelBuilder()
        builder.add_shape_sphere(-1, radius=0.1)
        with self.assertRaisesRegex(ValueError, "Unknown shape group 'b'"):
            scene.add_builder(builder)
        self.assertEqual((scene.shape_count, scene._shape_group_rules), (0, {}))
        with self.assertRaisesRegex(ValueError, "Unknown shape group 'b'"):
            builder.finalize(device="cpu")

        builder = _scene()
        builder.default_bvh_cfg.shape_groups = ("missing",)
        with self.assertRaisesRegex(ValueError, "Unknown shape group 'missing'"):
            builder.finalize(device="cpu")
        builder.default_bvh_cfg.shape_groups = ("terrain",)
        model = builder.finalize(device="cpu")
        rays = {
            "ray_origins": wp.zeros(1, dtype=wp.vec3, device="cpu"),
            "ray_directions": wp.zeros(1, dtype=wp.vec3, device="cpu"),
            "ray_worlds": wp.zeros(1, dtype=wp.int32, device="cpu"),
        }
        with self.assertRaisesRegex(ValueError, "'robot' is not in the shape BVH"):
            newton.intersect_ray(model, **rays, shape_group="robot")
        with self.assertRaisesRegex(ValueError, "OptiX backend does not support shape_group"):
            newton.intersect_ray(model, **rays, shape_group="terrain", backend="optix")
        with self.assertRaisesRegex(ValueError, "shape_groups requires backend='warp'"):
            model.bvh_build_shapes(model.state(), shape_groups=["terrain"], backend="optix")

    @requires("scipy")
    def test_groups_follow_mesh_approximation(self):
        """Copy groups to the visual and convex shapes of an approximated mesh."""
        builder = newton.ModelBuilder()
        shape = builder.add_shape_mesh(
            builder.add_body(), mesh=newton.Mesh.create_box(0.2), cfg=ShapeConfig(groups=("robot",))
        )
        builder.approximate_meshes(method="convex_hull", shape_indices=[shape], keep_visual_shapes=True)
        self.assertEqual(builder._shape_groups, [("robot",), ("robot",)])

    def test_merged_group_flags_must_match(self):
        """Reject a group of the same name defined with other flags, in either order of definition and merge."""
        env = newton.ModelBuilder()
        env.add_shape_group("camera", flags=newton.ShapeFlags.VISIBLE)
        builder = newton.ModelBuilder()
        builder.add_shape_group("camera", flags=newton.ShapeFlags.COLLIDE_SHAPES)
        with self.assertRaisesRegex(ValueError, "different flags"):
            builder.add_builder(env)
        builder = newton.ModelBuilder()
        builder.add_builder(env)
        with self.assertRaisesRegex(ValueError, "different flags"):
            builder.add_shape_group("camera", flags=newton.ShapeFlags.COLLIDE_SHAPES)

    def test_groups_from_mjcf_geom_groups(self):
        """Put each MJCF geom in the shape group of its MuJoCo geom group."""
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
        builder.add_mjcf(mjcf)
        groups = {
            label.rpartition("/")[2]: g for label, g in zip(builder.shape_label, builder._shape_groups, strict=True)
        }
        self.assertEqual(
            groups, {"floor": ("mujoco_group_0",), "visual": ("mujoco_group_1",), "collider": ("mujoco_group_3",)}
        )


def test_intersect_ray_shape_groups(test: TestShapeGroups, device):
    """Hit the nearest shape of each queried group, in worlds that differ, also from a captured refit."""
    builder = _scene()
    for name, criteria in _QUERY_GROUPS.items():
        builder.add_shape_group(name, **criteria)
    # Groups defined by VISIBLE, like the default BVH, treat a fully transparent shape as not visible.
    builder.shape_opacity[builder.shape_label.index("marker")] = 0.0
    builder.default_bvh_cfg.shape_groups = ("terrain", "robot", "markers", *_QUERY_GROUPS)
    model = builder.finalize(device=device)

    for name in (None, *builder.default_bvh_cfg.shape_groups):
        with test.subTest(shape_group=name):
            if name is None:
                flags = np.where(model.shape_opacity.numpy() > 0.0, model.shape_flags.numpy(), 0)
                selected = np.flatnonzero(flags & VISIBLE)
            else:
                selected = np.asarray(_group_shapes(model, name), dtype=np.int64)
            worlds = model.shape_world.numpy()[selected]
            expected = [
                max(selected[(worlds == w) | (worlds == -1)], key=lambda s: _TOPS[model.shape_label[s]], default=-1)
                for w in range(model.world_count)
            ]
            dist, shape_id = _cast_down(model, name, device)
            np.testing.assert_array_equal(shape_id, expected)
            expected_dist = [3.0 - _TOPS[model.shape_label[s]] if s >= 0 else -1.0 for s in expected]
            np.testing.assert_allclose(dist, expected_dist, atol=1.0e-5)

    # Rebuilding replaces the queryable groups.
    model.bvh_build_shapes(model.state(), shape_groups=["ground_only", "terrain"])
    with test.assertRaisesRegex(ValueError, "'camera' is not in the shape BVH"):
        _cast_down(model, "camera", device)

    if wp.get_device(device).is_cuda:
        # A captured refit and query see world 1's body lifted by 0.5 m.
        model.bvh_build_shapes(model.state(), shape_groups=["props_only"])
        state, count = model.state(), model.world_count
        rays = {
            "ray_origins": wp.full(count, wp.vec3(0.0, 0.0, 3.0), dtype=wp.vec3, device=device),
            "ray_directions": wp.full(count, wp.vec3(0.0, 0.0, -1.0), dtype=wp.vec3, device=device),
            "ray_worlds": wp.array(np.arange(count), dtype=wp.int32, device=device),
            "out_dist": wp.empty(count, dtype=float, device=device),
        }
        model.bvh_refit_shapes(state)
        with wp.ScopedCapture(device) as capture:
            model.bvh_refit_shapes(state)
            newton.intersect_ray(model, **rays, shape_group="props_only")
        body_q = state.body_q.numpy()
        body_q[1, 2] += 0.5
        state.body_q.assign(body_q)
        wp.capture_launch(capture.graph)
        np.testing.assert_allclose(rays["out_dist"].numpy(), [2.0, 1.5, -1.0, -1.0], atol=1.0e-5)


def test_intersect_ray_shape_group_variant_rows(test: TestShapeGroups, device):
    """Keep a variant row in the groups of its variants, and skip it while it is empty or lacks the group's flags."""

    def variant(with_site: bool) -> newton.ModelBuilder:
        builder = newton.ModelBuilder()
        body = builder.add_body()
        builder.add_shape_box(body, hx=0.2, hy=0.2, hz=0.2)
        if with_site:
            builder.add_site(body, xform=wp.transform((0.0, 0.0, 0.5), wp.quat_identity()), scale=(0.1,) * 3)
            builder.add_shape_group("markers", flags=newton.ShapeFlags.SITE)
        return builder

    env = newton.ModelBuilder()
    env.add_body_variants(env.add_body(), [variant(True), variant(False)])
    builder = newton.ModelBuilder()
    builder.replicate(env, 2)
    builder.add_shape_group("sites", flags=newton.ShapeFlags.SITE)
    builder.default_bvh_cfg.shape_groups = ("markers", "sites")
    model = builder.finalize(device=device)
    site_row = _group_shapes(model, "markers")[0]
    test.assertEqual(_group_shapes(model, "sites"), [site_row, site_row + 2])
    model.select_body_variants(wp.array([0, 1], dtype=wp.int32, device=device))
    model.bvh_refit_shapes(model.state())
    for name in ("markers", "sites"):
        with test.subTest(shape_group=name):
            np.testing.assert_array_equal(_cast_down(model, name, device)[1], [site_row, -1])


def test_intersect_ray_shape_group_variant_flags_after_merge(test: TestShapeGroups, device):
    """Keep skipping a populated variant row that lacks a group's flags after the group's builder is merged."""

    def collider(visible: bool) -> newton.ModelBuilder:
        builder = newton.ModelBuilder()
        body = builder.add_body()
        builder.add_shape_box(body, hx=0.2, hy=0.2, hz=0.2, cfg=newton.ModelBuilder.ShapeConfig(is_visible=visible))
        builder.add_shape_group("seen", flags=newton.ShapeFlags.VISIBLE)
        return builder

    env = newton.ModelBuilder()
    env.add_body_variants(env.add_body(), [collider(True), collider(False)])
    env.add_shape_group("camera", flags=newton.ShapeFlags.VISIBLE)
    robot = newton.ModelBuilder()
    robot.add_builder(env)
    builder = newton.ModelBuilder()
    builder.replicate(robot, 2)
    builder.default_bvh_cfg.shape_flags |= newton.ShapeFlags.COLLIDE_SHAPES
    builder.default_bvh_cfg.shape_groups = ("camera", "seen")
    model = builder.finalize(device=device)
    rows = _group_shapes(model, "camera")
    test.assertEqual(_group_shapes(model, "seen"), rows)
    model.select_body_variants(wp.array([0, 1], dtype=wp.int32, device=device))
    model.bvh_refit_shapes(model.state())
    for name in ("camera", "seen"):
        with test.subTest(shape_group=name):
            np.testing.assert_array_equal(_cast_down(model, name, device)[1], [rows[0], -1])
    # Both rows hold a collider, so the group skips the second for its flags, not for being empty.
    np.testing.assert_array_equal(_cast_down(model, None, device)[1], rows)


def test_intersect_ray_shape_group_composed_variant_groups(test: TestShapeGroups, device):
    """Make a group that includes or excludes a flags group follow that group's hits through variant swaps."""

    def collider(visible: bool) -> newton.ModelBuilder:
        builder = newton.ModelBuilder()
        body = builder.add_body()
        builder.add_shape_box(body, hx=0.2, hy=0.2, hz=0.2, cfg=newton.ModelBuilder.ShapeConfig(is_visible=visible))
        return builder

    def scene(merge: bool) -> newton.Model:
        env = newton.ModelBuilder()
        env.add_body_variants(env.add_body(), [collider(True), collider(False)])
        if merge:
            env.add_shape_group("seen", flags=VISIBLE)
            env.add_shape_group("camera", groups=["seen"])
            env.add_shape_group("hidden", exclude_groups=["seen"])
            robot = newton.ModelBuilder()
            robot.add_builder(env)
            env = robot
        builder = newton.ModelBuilder()
        builder.replicate(env, 2)
        if not merge:
            builder.add_shape_group("seen", flags=VISIBLE)
            builder.add_shape_group("camera", groups=["seen"])
            builder.add_shape_group("hidden", exclude_groups=["seen"])
        builder.default_bvh_cfg.shape_flags |= COLLIDE_SHAPES
        builder.default_bvh_cfg.shape_groups = ("seen", "camera", "hidden")
        model = builder.finalize(device=device)
        model.select_body_variants(wp.array([0, 1], dtype=wp.int32, device=device))
        model.bvh_refit_shapes(model.state())
        return model

    for merge in (False, True):
        model = scene(merge)
        rows = _group_shapes(model, "seen")
        for name, expected in (("seen", [rows[0], -1]), ("camera", [rows[0], -1]), ("hidden", [-1, rows[1]])):
            with test.subTest(shape_group=name, merge=merge):
                test.assertEqual(_group_shapes(model, name), rows)
                np.testing.assert_array_equal(_cast_down(model, name, device)[1], expected)


def test_shape_group_labels_follow_variant_shape_order(test: TestShapeGroups, device):
    """Select the same variant shape by label as by config when collapsing reorders the body's shapes."""

    def variant(tagged: bool) -> newton.ModelBuilder:
        builder = newton.ModelBuilder()
        root = builder.add_link(label="root")
        second, first = builder.add_link(label="second"), builder.add_link(label="first")
        joints = [builder.add_joint_free(root)]
        joints += [builder.add_joint_fixed(root, link) for link in (second, first)]
        builder.add_articulation(joints)
        for body, x, label in ((root, 0.0, "s0"), (first, 1.0, "s1_tool"), (second, 2.0, "s2")):
            cfg = ShapeConfig(groups=("tool",) if tagged and label == "s1_tool" else ())
            builder.add_shape_box(
                body, xform=wp.transform((x, 0.0, 0.0), wp.quat_identity()), hx=0.1, hy=0.1, hz=0.1, cfg=cfg, label=label
            )  # fmt: skip
        builder.collapse_fixed_joints()
        if not tagged:
            builder.add_shape_group("tool", shapes="s1_tool")
        return builder

    held = {}
    for tagged in (True, False):
        env = newton.ModelBuilder()
        env.add_body_variants(env.add_body(), [variant(tagged)])
        model = env.finalize(device=device)
        (row,) = _group_shapes(model, "tool")
        held[tagged] = model._variant_shape_geometry["shape_transform"].numpy()[
            model._shape_variant_shape.numpy()[row], 0
        ]
    test.assertAlmostEqual(held[True], 1.0)
    test.assertAlmostEqual(held[False], held[True])


devices = get_test_devices()
add_function_test(TestShapeGroups, "test_intersect_ray_shape_groups", test_intersect_ray_shape_groups, devices=devices)
add_function_test(
    TestShapeGroups,
    "test_intersect_ray_shape_group_variant_rows",
    test_intersect_ray_shape_group_variant_rows,
    devices=devices,
)
add_function_test(
    TestShapeGroups,
    "test_intersect_ray_shape_group_variant_flags_after_merge",
    test_intersect_ray_shape_group_variant_flags_after_merge,
    devices=devices,
)
add_function_test(
    TestShapeGroups,
    "test_intersect_ray_shape_group_composed_variant_groups",
    test_intersect_ray_shape_group_composed_variant_groups,
    devices=devices,
)
add_function_test(
    TestShapeGroups,
    "test_shape_group_labels_follow_variant_shape_order",
    test_shape_group_labels_follow_variant_shape_order,
    devices=devices,
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
