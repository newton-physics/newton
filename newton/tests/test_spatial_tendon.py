# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import unittest
import warnings

import numpy as np

import newton
from newton.selection import ArticulationView
from newton.solvers import SolverMuJoCo
from newton.tests.unittest_utils import MUJOCO_MODULES, requires


class TestMujocoSpatialTendon(unittest.TestCase):
    # Minimal MJCF with a spatial tendon connecting two bodies via sites and a wrapping geom
    SPATIAL_TENDON_MJCF = """<?xml version="1.0" ?>
<mujoco model="spatial_tendon_test">
  <option timestep="0.002" gravity="0 0 -9.81"/>

  <worldbody>
    <body name="base" pos="0 0 1">
      <joint name="j1" type="hinge" axis="0 1 0"/>
      <geom type="capsule" size="0.02 0.1"/>
      <site name="s0" pos="0.1 0 0"/>
      <geom name="wrap_cyl" type="cylinder" size="0.03 0.01" pos="0 0 0.05"
            contype="0" conaffinity="0" rgba="0.5 0.5 0.5 0.3"/>
      <site name="side0" pos="0.05 0 0.05"/>

      <body name="link2" pos="0 0 0.2">
        <joint name="j2" type="hinge" axis="0 1 0"/>
        <geom type="capsule" size="0.02 0.1"/>
        <site name="s1" pos="0.1 0 0"/>
      </body>
    </body>
  </worldbody>

  <tendon>
    <spatial name="sp1" stiffness="500" damping="50">
      <site site="s0"/>
      <geom geom="wrap_cyl" sidesite="side0"/>
      <site site="s1"/>
    </spatial>
  </tendon>
</mujoco>
"""

    def test_spatial_tendon_parsing(self):
        """Verify that spatial tendon attributes are parsed correctly from MJCF."""
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        builder.add_mjcf(self.SPATIAL_TENDON_MJCF)
        model = builder.finalize()

        mujoco_attrs = model.mujoco

        # Verify tendon-level attributes
        tendon_type = mujoco_attrs.tendon_type.numpy()
        self.assertEqual(len(tendon_type), 1)
        self.assertEqual(tendon_type[0], 1)  # spatial

        tendon_stiffness = mujoco_attrs.tendon_stiffness.numpy()
        self.assertAlmostEqual(tendon_stiffness[0], 500.0)

        tendon_damping = mujoco_attrs.tendon_damping.numpy()
        self.assertAlmostEqual(tendon_damping[0], 50.0)

        # Fixed tendon arrays should be empty for spatial tendons
        tendon_joint_num = mujoco_attrs.tendon_joint_num.numpy()
        self.assertEqual(tendon_joint_num[0], 0)

        # Verify wrap path
        tendon_wrap_num = mujoco_attrs.tendon_wrap_num.numpy()
        self.assertEqual(tendon_wrap_num[0], 3)  # site + geom + site

        wrap_type = mujoco_attrs.tendon_wrap_type.numpy()
        self.assertEqual(wrap_type[0], 0)  # site
        self.assertEqual(wrap_type[1], 1)  # geom
        self.assertEqual(wrap_type[2], 0)  # site

        # Verify shape references point to valid shapes
        wrap_shape = mujoco_attrs.tendon_wrap_shape.numpy()
        self.assertGreaterEqual(wrap_shape[0], 0)  # s0
        self.assertGreaterEqual(wrap_shape[1], 0)  # wrap_cyl
        self.assertGreaterEqual(wrap_shape[2], 0)  # s1

        # Verify sidesite is set only on the geom wrap entry
        wrap_sidesite = mujoco_attrs.tendon_wrap_sidesite.numpy()
        self.assertEqual(wrap_sidesite[0], -1)  # no sidesite for site
        self.assertGreaterEqual(wrap_sidesite[1], 0)  # side0 for geom
        self.assertEqual(wrap_sidesite[2], -1)  # no sidesite for site

    def test_spatial_tendon_site_names(self):
        """Preserve hyphens and underscores in spatial tendon site references."""
        # Minimal reproduction by M-Colley: https://github.com/newton-physics/newton/issues/4566
        mjcf = """<mujoco>
  <worldbody>
    <body name="upper">
      <geom type="capsule" fromto="0 0 0 0 0 -0.3" size="0.03"/>
      <site name="m-origin" pos="0.02 0 -0.05"/>
      <body name="lower" pos="0 0 -0.3">
        <joint name="elbow" axis="0 1 0"/>
        <geom type="capsule" fromto="0 0 0 0 0 -0.25" size="0.025"/>
        <site name="m-insertion" pos="0.02 0 -0.05"/>
      </body>
    </body>
  </worldbody>
  <tendon>
    <spatial name="flexor">
      <site site="m-origin"/>
      <site site="m-insertion"/>
    </spatial>
  </tendon>
</mujoco>"""
        for separator in ("-", "_"):
            with self.subTest(separator=separator):
                builder = newton.ModelBuilder()
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    builder.add_mjcf(mjcf.replace("m-", f"m{separator}"))
                self.assertEqual([str(w.message) for w in caught], [])
                model = builder.finalize(device="cpu")
                np.testing.assert_array_equal(model.mujoco.tendon_wrap_num.numpy(), [2])
                route = model.mujoco.tendon_wrap_shape.numpy()
                self.assertEqual(
                    [model.shape_label[i] for i in route],
                    [f"worldbody/upper/m{separator}origin", f"worldbody/upper/lower/m{separator}insertion"],
                )

    def test_spatial_tendon_names_across_imports(self):
        """Resolve distinct raw names and shape types within each MJCF import."""
        mjcf = """<mujoco model="{model_name}">
  <worldbody><body name="base">
    <site name="prefix/g-cyl" pos="-0.1 0 0"/>
    <site name="g-cyl" pos="-0.1 0 0.05"/>
    <geom name="g_cyl" type="cylinder" size="0.03 0.01" pos="0 1 0"/>
    <geom name="g-cyl" type="cylinder" size="0.03 0.01" pos="0 0 0.05"/>
    <site name="side_site" pos="-0.05 0 0.05"/>
    <site name="side-site" pos="0 0.05 0.05"/>
    <body name="link2" pos="0 0 0.05"><site name="g_cyl" pos="0.1 0 0"/></body>
  </body></worldbody>
  <tendon><spatial name="sp1">
    <site site="g-cyl"/><geom geom="g-cyl" sidesite="side-site"/><site site="g_cyl"/>
  </spatial></tendon>
</mujoco>"""
        builder = newton.ModelBuilder()
        expected_shapes = []
        expected_sidesites = []
        # Reuse both short names and an entire model prefix in one builder.
        for model_name in ("first", "second", "second"):
            start_shape = builder.shape_count
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                builder.add_mjcf(mjcf.format(model_name=model_name))
            self.assertEqual([str(w.message) for w in caught], [])
            shapes = {
                (builder.shape_label[i], bool(builder.shape_flags[i] & newton.ShapeFlags.SITE)): i
                for i in range(start_shape, builder.shape_count)
            }
            prefix = f"{model_name}/worldbody/base"
            expected_shapes.extend(
                [
                    shapes[(f"{prefix}/g-cyl", True)],
                    shapes[(f"{prefix}/g-cyl", False)],
                    shapes[(f"{prefix}/link2/g_cyl", True)],
                ]
            )
            expected_sidesites.extend([-1, shapes[(f"{prefix}/side-site", True)], -1])

        model = builder.finalize(device="cpu")
        np.testing.assert_array_equal(model.mujoco.tendon_wrap_adr.numpy(), [0, 3, 6])
        np.testing.assert_array_equal(model.mujoco.tendon_wrap_num.numpy(), [3, 3, 3])
        np.testing.assert_array_equal(model.mujoco.tendon_wrap_type.numpy(), [0, 1, 0] * 3)
        np.testing.assert_array_equal(model.mujoco.tendon_wrap_shape.numpy(), expected_shapes)
        np.testing.assert_array_equal(model.mujoco.tendon_wrap_sidesite.numpy(), expected_sidesites)

    def test_spatial_tendon_missing_sites_across_imports(self):
        """Warn for missing sites without resolving aliases or earlier imports."""
        mjcf = """<mujoco model="spatial_tendon_test">
  <worldbody><body name="base">
    <site name="{endpoint_name}" pos="0.1 0 0"/>
    <geom name="wrap_cyl" type="cylinder" size="0.03 0.01" pos="0 0 0.05"/>
    <site name="{sidesite_name}" pos="0.05 0 0.05"/>
    <body name="link2" pos="0 0 0.2"><site name="s1" pos="0.1 0 0"/></body>
  </body></worldbody>
  <tendon><spatial name="sp1">
    <site site="a-b"/><geom geom="wrap_cyl" sidesite="side-site"/><site site="s1"/>
  </spatial></tendon>
</mujoco>"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf.format(endpoint_name="a-b", sidesite_name="side-site"))
        # Leave the tendon references unchanged, with only underscore aliases in this import.
        start_shape = builder.shape_count
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            builder.add_mjcf(mjcf.format(endpoint_name="a_b", sidesite_name="side_site"))
        self.assertEqual(
            [str(w.message) for w in caught],
            [
                "Spatial tendon 'sp1' references unknown site 'a-b', skipping element.",
                "Spatial tendon 'sp1' sidesite 'side-site' not found.",
            ],
        )
        model = builder.finalize(device="cpu")
        np.testing.assert_array_equal(model.mujoco.tendon_wrap_num.numpy(), [3, 2])
        route = model.mujoco.tendon_wrap_shape.numpy()[3:]
        self.assertTrue(np.all(route >= start_shape))
        self.assertEqual(
            [model.shape_label[i] for i in route],
            ["spatial_tendon_test/worldbody/base/wrap_cyl", "spatial_tendon_test/worldbody/base/link2/s1"],
        )
        np.testing.assert_array_equal(model.mujoco.tendon_wrap_sidesite.numpy()[3:], [-1, -1])

    def test_spatial_tendon_missing_geoms_across_imports(self):
        """Reject missing wrapping geoms without resolving aliases or earlier imports."""
        mjcf = """<mujoco model="spatial_tendon_test">
  <worldbody><body name="base">
    <site name="s0" pos="0.1 0 0"/>
    <geom name="{geom_name}" type="cylinder" size="0.03 0.01" pos="0 0 0.05"/>
    <site name="side0" pos="0.05 0 0.05"/>
    <body name="link2" pos="0 0 0.2"><site name="s1" pos="0.1 0 0"/></body>
  </body></worldbody>
  <tendon><spatial name="sp1">
    <site site="s0"/><geom {geom_attribute} sidesite="side0"/><site site="s1"/>
  </spatial></tendon>
</mujoco>"""
        for geom_attribute in ('geom="g-cyl"', ""):
            with self.subTest(geom_attribute=geom_attribute):
                builder = newton.ModelBuilder()
                builder.add_mjcf(mjcf.format(geom_name="g-cyl", geom_attribute='geom="g-cyl"'))
                start_shape = builder.shape_count
                name = "g-cyl" if geom_attribute else ""
                with self.assertWarnsRegex(UserWarning, f"references unknown geom '{name}', skipping element"):
                    builder.add_mjcf(mjcf.format(geom_name="g_cyl", geom_attribute=geom_attribute))
                model = builder.finalize(device="cpu")
                np.testing.assert_array_equal(model.mujoco.tendon_wrap_num.numpy(), [3, 2])
                np.testing.assert_array_equal(model.mujoco.tendon_wrap_type.numpy()[3:], [0, 0])
                route = model.mujoco.tendon_wrap_shape.numpy()[3:]
                self.assertTrue(np.all(route >= start_shape))
                self.assertEqual(
                    [model.shape_label[i] for i in route],
                    ["spatial_tendon_test/worldbody/base/s0", "spatial_tendon_test/worldbody/base/link2/s1"],
                )

    def test_spatial_tendon_geom_suffix_names(self):
        """Resolve complete geom names independently of matching suffixes."""
        prefixed = '<geom name="prefix/wrap" type="cylinder" size="0.05 0.1" pos="0.1 0 0"/>'
        plain = '<geom name="wrap" type="cylinder" size="0.05 0.1" pos="0.3 0 0"/>'
        for prefixed_first in (True, False):
            with self.subTest(prefixed_first=prefixed_first):
                geoms = prefixed + plain if prefixed_first else plain + prefixed
                mjcf = f"""<mujoco><worldbody><body name="base">
                  {geoms}<site name="start" pos="-0.2 0 0"/><site name="end" pos="0.5 0 0"/>
                </body></worldbody><tendon>
                  <spatial name="prefixed"><site site="start"/><geom geom="prefix/wrap"/><site site="end"/></spatial>
                  <spatial name="plain"><site site="start"/><geom geom="wrap"/><site site="end"/></spatial>
                </tendon></mujoco>"""
                builder = newton.ModelBuilder()
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    builder.add_mjcf(mjcf)
                self.assertEqual([str(w.message) for w in caught], [])
                model = builder.finalize(device="cpu")
                route = model.mujoco.tendon_wrap_shape.numpy()
                np.testing.assert_array_equal(model.mujoco.tendon_wrap_type.numpy(), [0, 1, 0] * 2)
                start = model.shape_label.index("worldbody/base/start")
                end = model.shape_label.index("worldbody/base/end")
                for name, offset, position in (("prefix/wrap", 0, [0.1, 0, 0]), ("wrap", 3, [0.3, 0, 0])):
                    with self.subTest(name=name):
                        expected = model.shape_label.index(f"worldbody/base/{name}")
                        np.testing.assert_array_equal(route[offset : offset + 3], [start, expected, end])
                        np.testing.assert_allclose(model.shape_transform.numpy()[route[offset + 1], :3], position)

    def test_spatial_tendon_explicit_geom_names(self):
        """Keep explicit geom names independent of unnamed geoms' generated labels."""
        upper = '<body name="upper"><geom name="lower_geom_0" type="cylinder" size="0.05 0.1" pos="0.1 0 0"/></body>'
        lower = '<body name="lower"><geom type="cylinder" size="0.05 0.1" pos="0.3 0 0"/></body>'
        for named_first in (True, False):
            with self.subTest(named_first=named_first):
                bodies = upper + lower if named_first else lower + upper
                mjcf = f"""<mujoco><worldbody>
                  <site name="start" pos="-0.2 0 0"/><site name="end" pos="0.5 0 0"/>{bodies}
                </worldbody><tendon><spatial name="wrapped">
                  <site site="start"/><geom geom="lower_geom_0"/><site site="end"/>
                </spatial></tendon></mujoco>"""
                builder = newton.ModelBuilder()
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    builder.add_mjcf(mjcf)
                self.assertEqual([str(w.message) for w in caught], [])
                model = builder.finalize(device="cpu")
                route = model.mujoco.tendon_wrap_shape.numpy()
                expected = model.shape_label.index("worldbody/upper/lower_geom_0")
                unnamed = model.shape_label.index("worldbody/lower/lower_geom_0")
                self.assertNotEqual(expected, unnamed)
                self.assertFalse(model.shape_flags.numpy()[unnamed] & newton.ShapeFlags.SITE)
                self.assertEqual(model.body_label[model.shape_body.numpy()[unnamed]], "worldbody/lower")
                np.testing.assert_allclose(model.shape_transform.numpy()[unnamed, :3], [0.3, 0, 0])
                np.testing.assert_array_equal(model.mujoco.tendon_wrap_type.numpy(), [0, 1, 0])
                np.testing.assert_array_equal(
                    route,
                    [model.shape_label.index("worldbody/start"), expected, model.shape_label.index("worldbody/end")],
                )
                self.assertEqual(model.body_label[model.shape_body.numpy()[route[1]]], "worldbody/upper")
                np.testing.assert_allclose(model.shape_transform.numpy()[route[1], :3], [0.1, 0, 0])

    def test_spatial_tendon_unmatched_geom_names(self):
        """Reject generated labels and suffix aliases without reusing earlier imports."""
        mjcf = """<mujoco><worldbody><body name="lower">
          <geom {name_attribute} type="cylinder" size="0.05 0.1" pos="0.3 0 0"/>
          <site name="start" pos="-0.2 0 0"/><site name="end" pos="0.5 0 0"/>
        </body></worldbody><tendon><spatial name="wrapped">
          <site site="start"/><geom geom="{reference}"/><site site="end"/>
        </spatial></tendon></mujoco>"""
        for name_attribute, reference, label in (
            ("", "lower_geom_0", "lower_geom_0"),
            ('name="prefix/wrap"', "wrap", "prefix/wrap"),
        ):
            with self.subTest(reference=reference):
                builder = newton.ModelBuilder()
                builder.add_mjcf(mjcf.format(name_attribute=f'name="{reference}"', reference=reference))
                start_shape = builder.shape_count
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    builder.add_mjcf(mjcf.format(name_attribute=name_attribute, reference=reference))
                self.assertEqual(
                    [str(w.message) for w in caught],
                    [f"Spatial tendon 'wrapped' references unknown geom '{reference}', skipping element."],
                )
                model = builder.finalize(device="cpu")
                retained = model.shape_label.index(f"worldbody/lower/{label}", start_shape)
                self.assertFalse(model.shape_flags.numpy()[retained] & newton.ShapeFlags.SITE)
                np.testing.assert_allclose(model.shape_transform.numpy()[retained, :3], [0.3, 0, 0])
                np.testing.assert_array_equal(model.mujoco.tendon_wrap_num.numpy(), [3, 2])
                np.testing.assert_array_equal(model.mujoco.tendon_wrap_type.numpy()[3:], [0, 0])
                np.testing.assert_array_equal(
                    model.mujoco.tendon_wrap_shape.numpy()[3:],
                    [
                        model.shape_label.index("worldbody/lower/start", start_shape),
                        model.shape_label.index("worldbody/lower/end", start_shape),
                    ],
                )

    def test_spatial_tendon_explicit_site_names(self):
        """Keep explicit endpoint and sidesite names independent of generated labels."""
        # Cover mzamoramora-nvidia's explicit/generated-name collision in both body orders.
        upper = '<body name="upper"><site name="lower_site_0" pos="0.1 0 0"/></body>'
        lower = '<body name="lower" pos="0 0 1"><site pos="0.3 0 0"/><site name="end" pos="0.2 0 0"/></body>'
        for named_first in (True, False):
            with self.subTest(named_first=named_first):
                bodies = upper + lower if named_first else lower + upper
                mjcf = f"""<mujoco><worldbody>
                  <site name="start" pos="-0.2 0 0"/>
                  <geom name="wrap" type="cylinder" size="0.05 0.1"/>
                  {bodies}
                </worldbody><tendon>
                  <spatial name="direct"><site site="lower_site_0"/><site site="end"/></spatial>
                  <spatial name="wrapped"><site site="start"/>
                    <geom geom="wrap" sidesite="lower_site_0"/><site site="end"/>
                  </spatial>
                </tendon></mujoco>"""
                builder = newton.ModelBuilder()
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    builder.add_mjcf(mjcf)
                self.assertEqual([str(w.message) for w in caught], [])
                model = builder.finalize(device="cpu")
                route = model.mujoco.tendon_wrap_shape.numpy()
                sidesites = model.mujoco.tendon_wrap_sidesite.numpy()
                expected = model.shape_label.index("worldbody/upper/lower_site_0")
                unnamed = model.shape_label.index("worldbody/lower/lower_site_0")
                self.assertNotEqual(expected, unnamed)
                self.assertTrue(model.shape_flags.numpy()[unnamed] & newton.ShapeFlags.SITE)
                self.assertEqual(model.body_label[model.shape_body.numpy()[unnamed]], "worldbody/lower")
                np.testing.assert_allclose(model.shape_transform.numpy()[unnamed, :3], [0.3, 0, 0])
                np.testing.assert_array_equal(model.mujoco.tendon_wrap_type.numpy(), [0, 0, 0, 1, 0])
                for reference, actual in (("endpoint", route[0]), ("sidesite", sidesites[3])):
                    with self.subTest(reference=reference):
                        self.assertEqual(actual, expected)
                        self.assertEqual(model.body_label[model.shape_body.numpy()[actual]], "worldbody/upper")
                        np.testing.assert_allclose(model.shape_transform.numpy()[actual, :3], [0.1, 0, 0])

    def test_spatial_tendon_unnamed_sites(self):
        """Preserve unnamed sites without accepting generated or empty tendon references."""
        for name_attribute, reference in (("", "lower_site_0"), ('name=""', "lower_site_0"), ('name=""', "")):
            with self.subTest(name_attribute=name_attribute, reference=reference):
                mjcf = f"""<mujoco><worldbody><body name="lower">
                  <site {name_attribute} pos="0.3 0 0"/><site name="end" pos="0.2 0 0"/>
                  <geom name="wrap" type="cylinder" size="0.05 0.1"/>
                </body></worldbody><tendon><spatial name="sp1">
                  <site site="{reference}"/><geom geom="wrap" sidesite="{reference}"/><site site="end"/>
                </spatial></tendon></mujoco>"""
                builder = newton.ModelBuilder()
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    builder.add_mjcf(mjcf)
                model = builder.finalize(device="cpu")
                shape_flags = model.shape_flags.numpy()
                shape_bodies = model.shape_body.numpy()
                shape_transforms = model.shape_transform.numpy()
                lower = model.body_label.index("worldbody/lower")
                unnamed_sites = [
                    i
                    for i in range(model.shape_count)
                    if shape_flags[i] & newton.ShapeFlags.SITE
                    and shape_bodies[i] == lower
                    and np.allclose(shape_transforms[i, :3], [0.3, 0, 0])
                ]
                self.assertEqual(len(unnamed_sites), 1)
                messages = [str(w.message) for w in caught]
                route = model.mujoco.tendon_wrap_shape.numpy()
                wrap_type = model.mujoco.tendon_wrap_type.numpy()
                sidesites = model.mujoco.tendon_wrap_sidesite.numpy()
                with self.subTest(reference="endpoint"):
                    self.assertIn(
                        f"Spatial tendon 'sp1' references unknown site '{reference}', skipping element.", messages
                    )
                    np.testing.assert_array_equal(model.mujoco.tendon_wrap_num.numpy(), [2])
                    np.testing.assert_array_equal(wrap_type, [1, 0])
                    self.assertEqual(
                        [model.shape_label[i] for i in route], ["worldbody/lower/wrap", "worldbody/lower/end"]
                    )
                with self.subTest(reference="sidesite"):
                    if reference:
                        self.assertIn(f"Spatial tendon 'sp1' sidesite '{reference}' not found.", messages)
                    np.testing.assert_array_equal(sidesites, [-1] * len(route))
                self.assertNotIn(unnamed_sites[0], route)
                self.assertNotIn(unnamed_sites[0], sidesites)
                self.assertEqual(len(messages), 2 if reference else 1)

    @requires(*MUJOCO_MODULES)
    def test_spatial_tendon_simulation(self):
        """Verify that a spatial tendon with stiffness exerts forces and moves joints."""
        # Use an explicit springlength shorter than the initial tendon length
        # so the spring pulls the joints from the start.
        mjcf = """<?xml version="1.0" ?>
<mujoco model="spatial_tendon_spring_test">
  <option timestep="0.002" gravity="0 0 0"/>
  <worldbody>
    <body name="base" pos="0 0 1">
      <joint name="j1" type="hinge" axis="0 1 0"/>
      <geom type="capsule" size="0.02 0.1"/>
      <site name="s0" pos="0.1 0 0"/>
      <body name="link2" pos="0 0 0.2">
        <joint name="j2" type="hinge" axis="0 1 0"/>
        <geom type="capsule" size="0.02 0.1"/>
        <site name="s1" pos="0.1 0 0"/>
      </body>
    </body>
  </worldbody>
  <tendon>
    <spatial name="sp1" stiffness="500" damping="50" springlength="0.01">
      <site site="s0"/>
      <site site="s1"/>
    </spatial>
  </tendon>
</mujoco>
"""
        individual_builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        individual_builder.add_mjcf(mjcf, ignore_inertial_definitions=True, parse_sites=True)

        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        for _ in range(2):
            builder.add_world(individual_builder)
        model = builder.finalize()

        state_in = model.state()
        state_out = model.state()
        control = model.control()
        collision_pipeline = newton.CollisionPipeline(model)
        contacts = collision_pipeline.contacts()
        collision_pipeline.collide(state_in, contacts)
        newton.eval_fk(model, model.joint_q, model.joint_qd, state_in)
        solver = SolverMuJoCo(model, iterations=10, ls_iterations=10)

        self.assertEqual(solver.mj_model.ntendon, 1)

        q_initial = state_in.joint_q.numpy().copy()

        # Run simulation — spring rest length (0.01) is much shorter than
        # the initial tendon length, so the spring pulls the joints.
        dt = 0.002
        for _ in range(500):
            solver.step(state_in=state_in, state_out=state_out, contacts=contacts, control=control, dt=dt)
            state_in, state_out = state_out, state_in

        joint_q = state_in.joint_q.numpy()

        # Verify joints moved from initial position
        max_displacement = np.max(np.abs(joint_q - q_initial))
        self.assertGreater(max_displacement, 0.001, "Tendon spring should have moved joints")

        # Verify all positions are finite
        self.assertTrue(np.all(np.isfinite(joint_q)), "Joint positions should be finite")

        # Verify both worlds have identical states
        num_dofs_per_world = len(joint_q) // 2
        for d in range(num_dofs_per_world):
            self.assertAlmostEqual(
                joint_q[d],
                joint_q[d + num_dofs_per_world],
                places=3,
                msg=f"World 0 dof {d} ({joint_q[d]}) != World 1 dof {d} ({joint_q[d + num_dofs_per_world]})",
            )

    @requires(*MUJOCO_MODULES)
    def test_spatial_tendon_with_actuator(self):
        """Verify that an actuator can target a spatial tendon."""
        mjcf = """<?xml version="1.0" ?>
<mujoco model="spatial_tendon_actuator">
  <option timestep="0.002" gravity="0 0 0"/>

  <worldbody>
    <body name="base" pos="0 0 0.5">
      <joint name="j1" type="hinge" axis="0 1 0"/>
      <geom type="capsule" size="0.02 0.1"/>
      <site name="s0" pos="0.1 0 0"/>

      <body name="link2" pos="0 0 0.2">
        <joint name="j2" type="hinge" axis="0 1 0"/>
        <geom type="capsule" size="0.02 0.1"/>
        <site name="s1" pos="0.1 0 0"/>
      </body>
    </body>
  </worldbody>

  <tendon>
    <spatial name="sp_act" damping="10">
      <site site="s0"/>
      <site site="s1"/>
    </spatial>
  </tendon>

  <actuator>
    <position name="act1" tendon="sp_act" kp="1000"/>
  </actuator>
</mujoco>
"""
        individual_builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        individual_builder.add_mjcf(mjcf, ignore_inertial_definitions=True)

        model = individual_builder.finalize()
        state_in = model.state()
        state_out = model.state()
        control = model.control()
        collision_pipeline = newton.CollisionPipeline(model)
        contacts = collision_pipeline.contacts()
        collision_pipeline.collide(state_in, contacts)
        newton.eval_fk(model, model.joint_q, model.joint_qd, state_in)
        solver = SolverMuJoCo(model, iterations=10, ls_iterations=10)

        # Verify the MuJoCo model has both tendon and actuator
        self.assertEqual(solver.mj_model.ntendon, 1)
        self.assertEqual(solver.mj_model.nu, 1)

        # Run simulation with actuator control
        dt = 0.002
        for _ in range(200):
            solver.step(state_in=state_in, state_out=state_out, contacts=contacts, control=control, dt=dt)
            state_in, state_out = state_out, state_in

        # The simulation should complete without errors (actuator drives tendon)
        joint_q = state_in.joint_q.numpy()
        self.assertTrue(np.all(np.isfinite(joint_q)), "Joint positions should be finite")

    @requires(*MUJOCO_MODULES)
    def test_mixed_fixed_and_spatial_tendons(self):
        """Verify that fixed and spatial tendons coexist correctly."""
        mjcf = """<?xml version="1.0" ?>
<mujoco model="mixed_tendons">
  <option timestep="0.002" gravity="0 0 0"/>

  <worldbody>
    <body name="base" pos="0 0 0.5">
      <joint name="j1" type="hinge" axis="0 1 0"/>
      <geom type="capsule" size="0.02 0.1"/>
      <site name="s0" pos="0.1 0 0"/>

      <body name="link2" pos="0 0 0.2">
        <joint name="j2" type="hinge" axis="0 1 0"/>
        <geom type="capsule" size="0.02 0.1"/>
        <site name="s1" pos="0.1 0 0"/>
      </body>
    </body>
  </worldbody>

  <tendon>
    <fixed name="fixed_t" stiffness="100">
      <joint joint="j1" coef="1"/>
      <joint joint="j2" coef="-1"/>
    </fixed>
    <spatial name="spatial_t" stiffness="200" damping="10">
      <site site="s0"/>
      <site site="s1"/>
    </spatial>
  </tendon>
</mujoco>
"""
        individual_builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        individual_builder.add_mjcf(mjcf, ignore_inertial_definitions=True)

        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        for _ in range(2):
            builder.add_world(individual_builder)
        model = builder.finalize()

        # Verify tendon types
        mujoco_attrs = model.mujoco
        tendon_type = mujoco_attrs.tendon_type.numpy()
        # Each world has 2 tendons, so 4 total
        self.assertEqual(len(tendon_type), 4)
        self.assertEqual(tendon_type[0], 0)  # fixed
        self.assertEqual(tendon_type[1], 1)  # spatial
        self.assertEqual(tendon_type[2], 0)  # fixed (world 1)
        self.assertEqual(tendon_type[3], 1)  # spatial (world 1)

        state_in = model.state()
        state_out = model.state()
        control = model.control()
        collision_pipeline = newton.CollisionPipeline(model)
        contacts = collision_pipeline.contacts()
        collision_pipeline.collide(state_in, contacts)
        newton.eval_fk(model, model.joint_q, model.joint_qd, state_in)
        solver = SolverMuJoCo(model, iterations=10, ls_iterations=10)

        # MuJoCo should have 2 tendons (template world only)
        self.assertEqual(solver.mj_model.ntendon, 2)

        # Run simulation
        dt = 0.002
        for _ in range(200):
            solver.step(state_in=state_in, state_out=state_out, contacts=contacts, control=control, dt=dt)
            state_in, state_out = state_out, state_in

        joint_q = state_in.joint_q.numpy()
        self.assertTrue(np.all(np.isfinite(joint_q)), "Joint positions should be finite")

    def test_spatial_tendon_default_class(self):
        """Verify that MJCF default class inheritance works for spatial tendons."""
        mjcf = """<?xml version="1.0" ?>
<mujoco model="spatial_tendon_defaults">
  <option timestep="0.002" gravity="0 0 0"/>

  <default>
    <tendon stiffness="333" damping="44"/>
  </default>

  <worldbody>
    <body name="base" pos="0 0 0.5">
      <joint name="j1" type="hinge" axis="0 1 0"/>
      <geom type="capsule" size="0.02 0.1"/>
      <site name="s0" pos="0.1 0 0"/>

      <body name="link2" pos="0 0 0.2">
        <joint name="j2" type="hinge" axis="0 1 0"/>
        <geom type="capsule" size="0.02 0.1"/>
        <site name="s1" pos="0.1 0 0"/>
      </body>
    </body>
  </worldbody>

  <tendon>
    <spatial name="sp_default">
      <site site="s0"/>
      <site site="s1"/>
    </spatial>
    <spatial name="sp_override" stiffness="999">
      <site site="s0"/>
      <site site="s1"/>
    </spatial>
  </tendon>
</mujoco>
"""
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        builder.add_mjcf(mjcf)
        model = builder.finalize()

        mujoco_attrs = model.mujoco
        stiffness = mujoco_attrs.tendon_stiffness.numpy()
        damping = mujoco_attrs.tendon_damping.numpy()

        # First tendon: inherits from defaults
        self.assertAlmostEqual(stiffness[0], 333.0, places=1)
        self.assertAlmostEqual(damping[0], 44.0, places=1)

        # Second tendon: stiffness overridden, damping inherited
        self.assertAlmostEqual(stiffness[1], 999.0, places=1)
        self.assertAlmostEqual(damping[1], 44.0, places=1)

    @requires(*MUJOCO_MODULES)
    def test_spatial_tendon_lengths_follow_import_scale(self):
        """Scale the range, margin, and spring length of a spatial tendon with the imported geometry."""
        mjcf = """<?xml version="1.0" ?>
<mujoco model="spatial_tendon_scale">
  <worldbody>
    <body name="base" pos="0 0 0.5">
      <joint name="j1" type="hinge" axis="0 1 0"/>
      <geom type="capsule" size="0.02 0.1"/>
      <site name="s0" pos="0.1 0 0"/>

      <body name="link2" pos="0 0 0.2">
        <joint name="j2" type="hinge" axis="0 1 0"/>
        <geom type="capsule" size="0.02 0.1"/>
        <site name="s1" pos="0.1 0 0"/>
      </body>
    </body>
  </worldbody>

  <tendon>
    <spatial name="dead_band" limited="true" range="0.1 0.3" margin="0.01" springlength="0.15 0.25" stiffness="100">
      <site site="s0"/>
      <site site="s1"/>
    </spatial>
    <spatial name="rest_length" springlength="0.15" stiffness="100">
      <site site="s0"/>
      <site site="s1"/>
    </spatial>
    <spatial name="reference_length" stiffness="100">
      <site site="s0"/>
      <site site="s1"/>
    </spatial>
  </tendon>
</mujoco>
"""
        for scale in (1.0, 2.0):
            with self.subTest(scale=scale):
                builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
                builder.add_mjcf(mjcf, scale=scale)
                model = builder.finalize()

                mujoco_attrs = model.mujoco
                np.testing.assert_allclose(
                    mujoco_attrs.tendon_range.numpy(), [[0.1 * scale, 0.3 * scale], [0.0, 0.0], [0.0, 0.0]], rtol=1e-6
                )
                np.testing.assert_allclose(mujoco_attrs.tendon_margin.numpy(), [0.01 * scale, 0.0, 0.0], rtol=1e-6)
                # -1 is not a length: it selects the single rest length or the length at the reference pose.
                np.testing.assert_allclose(
                    mujoco_attrs.tendon_springlength.numpy(),
                    [[0.15 * scale, 0.25 * scale], [0.15 * scale, -1.0], [-1.0, -1.0]],
                    rtol=1e-6,
                )

                # The compiled tendons keep the same proportions to their own length at every scale.
                mj_model = SolverMuJoCo(model, use_mujoco_cpu=True).mj_model
                length = 0.2 * scale
                np.testing.assert_allclose(mj_model.tendon_length0, [length] * 3, rtol=1e-5)
                np.testing.assert_allclose(mj_model.tendon_range[0], [0.1 * scale, 0.3 * scale], rtol=1e-6)
                np.testing.assert_allclose(
                    mj_model.tendon_lengthspring,
                    [[0.15 * scale, 0.25 * scale], [0.15 * scale, 0.15 * scale], [length, length]],
                    rtol=1e-5,
                )

    def test_spatial_tendon_pulley(self):
        """Verify that spatial tendons with pulley elements parse correctly."""
        mjcf = """<?xml version="1.0" ?>
<mujoco model="spatial_tendon_pulley">
  <option timestep="0.002" gravity="0 0 0"/>

  <worldbody>
    <body name="base" pos="0 0 0.5">
      <joint name="j1" type="hinge" axis="0 1 0"/>
      <geom type="capsule" size="0.02 0.1"/>
      <site name="s0" pos="0.1 0 0"/>
      <site name="s1" pos="-0.1 0 0"/>
      <site name="s2" pos="0 0 0.1"/>
    </body>
  </worldbody>

  <tendon>
    <spatial name="pulley_t">
      <site site="s0"/>
      <pulley divisor="2"/>
      <site site="s1"/>
      <site site="s2"/>
    </spatial>
  </tendon>
</mujoco>
"""
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        builder.add_mjcf(mjcf)
        model = builder.finalize()

        mujoco_attrs = model.mujoco
        wrap_type = mujoco_attrs.tendon_wrap_type.numpy()
        wrap_prm = mujoco_attrs.tendon_wrap_prm.numpy()

        # Wrap path: site, pulley, site, site
        self.assertEqual(len(wrap_type), 4)
        self.assertEqual(wrap_type[0], 0)  # site
        self.assertEqual(wrap_type[1], 2)  # pulley
        self.assertEqual(wrap_type[2], 0)  # site
        self.assertEqual(wrap_type[3], 0)  # site
        self.assertAlmostEqual(wrap_prm[1], 2.0)  # pulley divisor

        np.testing.assert_array_equal(mujoco_attrs.tendon_wrap_articulation.numpy(), [0, 0, 0, 0])
        view = ArticulationView(model, "*")
        self.assertEqual(view.custom_frequency_counts["mujoco:tendon_wrap"], 4)
        np.testing.assert_array_equal(
            view.get_attribute("mujoco.tendon_wrap_type", model).numpy(),
            [[[0, 2, 0, 0]]],
        )

    def test_spatial_tendon_pulley_preserves_world_site_owner(self):
        """Verify that pulley ownership does not propagate to a world site."""
        mjcf = """<?xml version="1.0" ?>
<mujoco model="spatial_tendon_world_site">
  <option timestep="0.002" gravity="0 0 0"/>

  <worldbody>
    <site name="world_site" pos="0.2 0 0.5"/>
    <body name="base" pos="0 0 0.5">
      <joint name="j1" type="hinge" axis="0 1 0"/>
      <geom type="capsule" size="0.02 0.1"/>
      <site name="body_site" pos="0.1 0 0"/>
    </body>
  </worldbody>

  <tendon>
    <spatial name="pulley_t">
      <site site="body_site"/>
      <pulley divisor="2"/>
      <site site="world_site"/>
    </spatial>
  </tendon>
</mujoco>
"""
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        builder.add_mjcf(mjcf)
        model = builder.finalize()

        np.testing.assert_array_equal(model.mujoco.tendon_wrap_articulation.numpy(), [0, 0, -1])

    @requires(*MUJOCO_MODULES)
    def test_spatial_tendon_site_geom_disambiguation(self):
        """Verify that sites and geoms sharing the same name are correctly disambiguated."""
        mjcf = """<?xml version="1.0" ?>
<mujoco model="disambiguation_test">
  <option timestep="0.002" gravity="0 0 0"/>

  <worldbody>
    <body name="base" pos="0 0 0.5">
      <joint name="j1" type="hinge" axis="0 1 0"/>
      <geom type="capsule" size="0.02 0.1"/>
      <!-- Geom and site share the same name "shared_name" -->
      <geom name="shared_name" type="cylinder" size="0.03 0.01" pos="0 0 0.05"
            contype="0" conaffinity="0"/>
      <site name="shared_name" pos="0.1 0 0"/>

      <body name="link2" pos="0 0 0.2">
        <joint name="j2" type="hinge" axis="0 1 0"/>
        <geom type="capsule" size="0.02 0.1"/>
        <site name="s1" pos="0.1 0 0"/>
      </body>
    </body>
  </worldbody>

  <tendon>
    <spatial name="disambig_tendon">
      <site site="shared_name"/>
      <geom geom="shared_name"/>
      <site site="s1"/>
    </spatial>
  </tendon>
</mujoco>
"""
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        builder.add_mjcf(mjcf, parse_sites=True)
        model = builder.finalize()

        mujoco_attrs = model.mujoco

        # Verify we got exactly one spatial tendon
        tendon_type = mujoco_attrs.tendon_type.numpy()
        self.assertEqual(len(tendon_type), 1)
        self.assertEqual(tendon_type[0], 1)

        # Verify wrap path has 3 elements: site, geom, site
        wrap_type = mujoco_attrs.tendon_wrap_type.numpy()
        self.assertEqual(len(wrap_type), 3)
        self.assertEqual(wrap_type[0], 0)  # site
        self.assertEqual(wrap_type[1], 1)  # geom
        self.assertEqual(wrap_type[2], 0)  # site

        # Verify the site and geom references point to different shapes
        wrap_shape = mujoco_attrs.tendon_wrap_shape.numpy()
        self.assertNotEqual(wrap_shape[0], wrap_shape[1])  # site != geom

        # Verify the MuJoCo model compiles and simulates correctly
        state = model.state()
        collision_pipeline = newton.CollisionPipeline(model)
        contacts = collision_pipeline.contacts()
        collision_pipeline.collide(state, contacts)
        newton.eval_fk(model, model.joint_q, model.joint_qd, state)
        solver = SolverMuJoCo(model, iterations=10, ls_iterations=10)
        self.assertEqual(solver.mj_model.ntendon, 1)
        self.assertGreater(solver.mj_model.nwrap, 0)

    def test_spatial_tendon_multi_world_wrap_offsets(self):
        """Verify that wrap address and shape references are offset correctly across worlds."""
        individual_builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        individual_builder.add_mjcf(self.SPATIAL_TENDON_MJCF, parse_sites=True)

        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        for _ in range(3):
            builder.add_world(individual_builder)
        model = builder.finalize()

        mujoco_attrs = model.mujoco
        wrap_adr = mujoco_attrs.tendon_wrap_adr.numpy()
        wrap_num = mujoco_attrs.tendon_wrap_num.numpy()
        wrap_shape = mujoco_attrs.tendon_wrap_shape.numpy()
        tendon_type = mujoco_attrs.tendon_type.numpy()

        # 3 worlds x 1 tendon = 3 tendons total
        self.assertEqual(len(tendon_type), 3)

        # Each tendon should have the same number of wrap elements
        self.assertEqual(wrap_num[0], wrap_num[1])
        self.assertEqual(wrap_num[1], wrap_num[2])

        # Wrap addresses should be offset: [0, N, 2N]
        n = wrap_num[0]
        self.assertEqual(wrap_adr[0], 0)
        self.assertEqual(wrap_adr[1], n)
        self.assertEqual(wrap_adr[2], 2 * n)

        # Shape references in each world should be different (offset by shapes per world)
        shapes_w0 = wrap_shape[wrap_adr[0] : wrap_adr[0] + n]
        shapes_w1 = wrap_shape[wrap_adr[1] : wrap_adr[1] + n]
        shapes_w2 = wrap_shape[wrap_adr[2] : wrap_adr[2] + n]
        # All shape indices should be non-negative
        self.assertTrue(np.all(shapes_w0 >= 0))
        self.assertTrue(np.all(shapes_w1 >= 0))
        # World 1 shapes should be offset from world 0
        self.assertTrue(np.all(shapes_w1 > shapes_w0))
        # World 2 shapes should be offset from world 1
        self.assertTrue(np.all(shapes_w2 > shapes_w1))

    def test_spatial_tendon_warning_missing_site(self):
        """Verify warning when a spatial tendon references a non-existent site."""
        mjcf = """<?xml version="1.0" ?>
<mujoco model="missing_site_test">
  <option timestep="0.002" gravity="0 0 0"/>
  <worldbody>
    <body name="base" pos="0 0 0.5">
      <joint name="j1" type="hinge" axis="0 1 0"/>
      <geom type="capsule" size="0.02 0.1"/>
      <site name="s0" pos="0.1 0 0"/>
    </body>
  </worldbody>
  <tendon>
    <spatial name="bad_tendon">
      <site site="s0"/>
      <site site="nonexistent_site"/>
    </spatial>
  </tendon>
</mujoco>
"""
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            builder.add_mjcf(mjcf, parse_sites=True)

            # Should have warned about the unknown site
            site_warnings = [x for x in w if "unknown site" in str(x.message)]
            self.assertGreater(len(site_warnings), 0, "Expected a warning about unknown site 'nonexistent_site'")

        model = builder.finalize()

        # The tendon was created with only 1 valid wrap element (s0), the unknown site was dropped.
        mujoco_attrs = model.mujoco
        tendon_type = mujoco_attrs.tendon_type.numpy()
        self.assertEqual(len(tendon_type), 1)
        wrap_num = mujoco_attrs.tendon_wrap_num.numpy()
        self.assertEqual(wrap_num[0], 1)  # only the valid site

    @requires(*MUJOCO_MODULES)
    def test_spatial_tendon_warning_out_of_bounds_wrap(self):
        """Verify that out-of-bounds wrap ranges produce a warning during solver init."""
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        builder.add_mjcf(self.SPATIAL_TENDON_MJCF, parse_sites=True)

        # Corrupt the wrap address to be out of bounds
        wrap_adr_attr = builder.custom_attributes.get("mujoco:tendon_wrap_adr")
        if wrap_adr_attr and wrap_adr_attr.values:
            wrap_adr_attr.values[0] = 9999  # out of bounds

        model = builder.finalize()
        state = model.state()
        collision_pipeline = newton.CollisionPipeline(model)
        contacts = collision_pipeline.contacts()
        collision_pipeline.collide(state, contacts)
        newton.eval_fk(model, model.joint_q, model.joint_qd, state)

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            solver = SolverMuJoCo(model, iterations=10, ls_iterations=10)
            # Should have warned about out-of-bounds wrap range
            wrap_warnings = [x for x in w if "out of bounds" in str(x.message)]
            self.assertGreater(len(wrap_warnings), 0, "Expected a warning about out-of-bounds wrap range")
            # The tendon should have been skipped
            self.assertEqual(solver.mj_model.ntendon, 0)


if __name__ == "__main__":
    unittest.main()
