# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""
Custom attributes tests for ModelBuilder kwargs functionality.

Tests the ability to add custom attributes via **kwargs to ModelBuilder
add_* functions (add_body, add_shape, add_joint, etc.).
"""

import unittest
import warnings

import numpy as np
import warp as wp

import newton
from newton import Model, ModelBuilder
from newton._src.usd import utils as usd_utils
from newton._src.utils.import_utils import parse_custom_attributes
from newton._src.utils.selection import ArticulationView

AttributeAssignment = Model.AttributeAssignment
AttributeFrequency = Model.AttributeFrequency


class TestCustomAttributes(unittest.TestCase):
    """Test custom attributes functionality via ModelBuilder kwargs."""

    def setUp(self):
        """Set up test fixtures."""
        self.device = wp.get_device()

    def _add_test_robot(self, builder: ModelBuilder, add_articulation: bool = True) -> dict[str, int]:
        """Build a simple 2-bar linkage robot without custom attributes.

        Args:
            builder: Model builder that receives the robot.
            add_articulation: Whether to register the fixture joints in an articulation. If False, the joints remain
                unregistered for later composition.
        """
        base = builder.add_link(xform=wp.transform([0.0, 0.0, 0.0], wp.quat_identity()), mass=1.0)
        builder.add_shape_box(base, hx=0.1, hy=0.1, hz=0.1)

        link1 = builder.add_link(xform=wp.transform([0.0, 0.0, 0.5], wp.quat_identity()), mass=0.5)
        builder.add_shape_capsule(link1, radius=0.05, half_height=0.2)

        joint1 = builder.add_joint_revolute(
            parent=base,
            child=link1,
            parent_xform=wp.transform([0.0, 0.0, 0.1], wp.quat_identity()),
            child_xform=wp.transform([0.0, 0.0, -0.2], wp.quat_identity()),
            axis=[0.0, 1.0, 0.0],
        )

        link2 = builder.add_link(xform=wp.transform([0.0, 0.0, 0.9], wp.quat_identity()), mass=0.3)
        builder.add_shape_capsule(link2, radius=0.03, half_height=0.15)

        joint2 = builder.add_joint_revolute(
            parent=link1,
            child=link2,
            parent_xform=wp.transform([0.0, 0.0, 0.2], wp.quat_identity()),
            child_xform=wp.transform([0.0, 0.0, -0.15], wp.quat_identity()),
            axis=[0.0, 1.0, 0.0],
        )

        if add_articulation:
            builder.add_articulation([joint1, joint2])

        return {"base": base, "link1": link1, "link2": link2, "joint1": joint1, "joint2": joint2}

    def test_body_custom_attributes(self):
        """Test BODY frequency custom attributes with multiple data types and assignments."""
        builder = ModelBuilder()

        # Declare MODEL assignment attributes
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                "custom_float",
                wp.float32,
                AttributeFrequency.BODY,
                AttributeAssignment.MODEL,
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="custom_int",
                frequency=AttributeFrequency.BODY,
                dtype=wp.int32,
                assignment=AttributeAssignment.MODEL,
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                "custom_bool",
                frequency=AttributeFrequency.BODY,
                dtype=wp.bool,
                assignment=AttributeAssignment.MODEL,
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                "custom_vec3",
                frequency=AttributeFrequency.BODY,
                dtype=wp.vec3,
                assignment=AttributeAssignment.MODEL,
            )
        )

        # Declare STATE assignment attributes
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="velocity_limit",
                frequency=AttributeFrequency.BODY,
                dtype=wp.vec3,
                assignment=AttributeAssignment.STATE,
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="is_active",
                frequency=AttributeFrequency.BODY,
                dtype=wp.bool,
                assignment=AttributeAssignment.STATE,
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="energy",
                frequency=AttributeFrequency.BODY,
                dtype=wp.float32,
                assignment=AttributeAssignment.STATE,
            )
        )

        # Declare CONTROL assignment attributes
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="gain",
                frequency=AttributeFrequency.BODY,
                dtype=wp.float32,
                assignment=AttributeAssignment.CONTROL,
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="mode",
                frequency=AttributeFrequency.BODY,
                dtype=wp.int32,
                assignment=AttributeAssignment.CONTROL,
            )
        )

        robot_entities = self._add_test_robot(builder)

        body1 = builder.add_body(
            mass=1.0,
            custom_attributes={
                "custom_float": 25.5,
                "custom_int": 42,
                "custom_bool": True,
                "custom_vec3": [1.0, 0.5, 0.0],
                "velocity_limit": [2.0, 2.0, 2.0],
                "is_active": True,
                "energy": 100.5,
                "gain": 1.5,
                "mode": 3,
            },
        )

        body2 = builder.add_body(
            mass=2.0,
            custom_attributes={
                "custom_float": 30.0,
                "custom_int": 7,
                "custom_bool": False,
                "custom_vec3": [0.0, 1.0, 0.5],
                "velocity_limit": [3.0, 3.0, 3.0],
                "is_active": False,
                "energy": 200.0,
                "gain": 2.0,
                "mode": 5,
            },
        )

        model = builder.finalize(device=self.device)
        state = model.state()
        control = model.control()

        # Verify MODEL attributes
        float_numpy = model.custom_float.numpy()
        self.assertAlmostEqual(float_numpy[body1], 25.5, places=5)
        self.assertAlmostEqual(float_numpy[body2], 30.0, places=5)

        int_numpy = model.custom_int.numpy()
        self.assertEqual(int_numpy[body1], 42)
        self.assertEqual(int_numpy[body2], 7)

        bool_numpy = model.custom_bool.numpy()
        self.assertEqual(bool_numpy[body1], 1)
        self.assertEqual(bool_numpy[body2], 0)

        vec3_numpy = model.custom_vec3.numpy()
        np.testing.assert_array_almost_equal(vec3_numpy[body1], [1.0, 0.5, 0.0], decimal=5)
        np.testing.assert_array_almost_equal(vec3_numpy[body2], [0.0, 1.0, 0.5], decimal=5)

        # Verify STATE attributes
        velocity_limit_numpy = state.velocity_limit.numpy()
        np.testing.assert_array_almost_equal(velocity_limit_numpy[body1], [2.0, 2.0, 2.0], decimal=5)
        np.testing.assert_array_almost_equal(velocity_limit_numpy[body2], [3.0, 3.0, 3.0], decimal=5)

        is_active_numpy = state.is_active.numpy()
        self.assertEqual(is_active_numpy[body1], 1)
        self.assertEqual(is_active_numpy[body2], 0)

        energy_numpy = state.energy.numpy()
        self.assertAlmostEqual(energy_numpy[body1], 100.5, places=5)
        self.assertAlmostEqual(energy_numpy[body2], 200.0, places=5)

        # Verify CONTROL attributes
        gain_numpy = control.gain.numpy()
        self.assertAlmostEqual(gain_numpy[body1], 1.5, places=5)
        self.assertAlmostEqual(gain_numpy[body2], 2.0, places=5)

        mode_numpy = control.mode.numpy()
        self.assertEqual(mode_numpy[body1], 3)
        self.assertEqual(mode_numpy[body2], 5)

        # Verify default values on robot entities (should be zeros for all assignments)
        self.assertAlmostEqual(float_numpy[robot_entities["base"]], 0.0, places=5)
        self.assertEqual(int_numpy[robot_entities["link1"]], 0)
        self.assertEqual(bool_numpy[robot_entities["link2"]], 0)
        np.testing.assert_array_almost_equal(velocity_limit_numpy[robot_entities["base"]], [0.0, 0.0, 0.0], decimal=5)
        self.assertEqual(is_active_numpy[robot_entities["link1"]], 0)
        self.assertAlmostEqual(energy_numpy[robot_entities["link2"]], 0.0, places=5)
        self.assertAlmostEqual(gain_numpy[robot_entities["base"]], 0.0, places=5)
        self.assertEqual(mode_numpy[robot_entities["link1"]], 0)

    def test_shape_custom_attributes(self):
        """Test SHAPE frequency custom attributes with multiple data types."""
        builder = ModelBuilder()

        # Declare custom attributes before use
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="custom_float",
                frequency=AttributeFrequency.SHAPE,
                dtype=wp.float32,
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="custom_int",
                frequency=AttributeFrequency.SHAPE,
                dtype=wp.int32,
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="custom_bool",
                frequency=AttributeFrequency.SHAPE,
                dtype=wp.bool,
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="custom_vec2",
                frequency=AttributeFrequency.SHAPE,
                dtype=wp.vec2,
            )
        )

        robot_entities = self._add_test_robot(builder)

        shape1 = builder.add_shape_box(
            body=robot_entities["base"],
            hx=0.05,
            hy=0.05,
            hz=0.05,
            custom_attributes={
                "custom_float": 0.8,
                "custom_int": 3,
                "custom_bool": False,
                "custom_vec2": [0.2, 0.4],
            },
        )

        shape2 = builder.add_shape_sphere(
            body=robot_entities["link1"],
            radius=0.02,
            custom_attributes={
                "custom_float": 0.3,
                "custom_int": 1,
                "custom_bool": True,
                "custom_vec2": [0.8, 0.6],
            },
        )

        model = builder.finalize(device=self.device)

        # Verify authored values
        float_numpy = model.custom_float.numpy()
        self.assertAlmostEqual(float_numpy[shape1], 0.8, places=5)
        self.assertAlmostEqual(float_numpy[shape2], 0.3, places=5)

        int_numpy = model.custom_int.numpy()
        self.assertEqual(int_numpy[shape1], 3)
        self.assertEqual(int_numpy[shape2], 1)

        # Verify default values on robot shapes
        self.assertAlmostEqual(float_numpy[0], 0.0, places=5)
        self.assertEqual(int_numpy[1], 0)

    def test_joint_dof_coord_attributes(self):
        """Test JOINT_DOF and JOINT_COORD frequency attributes with list requirements."""
        builder = ModelBuilder()

        # Declare custom attributes before use
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="custom_float_dof",
                frequency=AttributeFrequency.JOINT_DOF,
                dtype=wp.float32,
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="custom_int_dof",
                frequency=AttributeFrequency.JOINT_DOF,
                dtype=wp.int32,
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="custom_float_coord",
                frequency=AttributeFrequency.JOINT_COORD,
                dtype=wp.float32,
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="custom_int_coord",
                frequency=AttributeFrequency.JOINT_COORD,
                dtype=wp.int32,
            )
        )

        robot_entities = self._add_test_robot(builder, add_articulation=False)

        body = builder.add_link(mass=1.0)
        joint3 = builder.add_joint_revolute(
            parent=robot_entities["link2"],
            child=body,
            axis=[0.0, 0.0, 1.0],
            custom_attributes={
                "custom_float_dof": [0.05],
                "custom_int_dof": [15],
                "custom_float_coord": [0.5],
                "custom_int_coord": [12],
            },
        )
        builder.add_articulation([robot_entities["joint1"], robot_entities["joint2"], joint3])

        model = builder.finalize(device=self.device)

        # Verify DOF attributes
        dof_float_numpy = model.custom_float_dof.numpy()
        self.assertAlmostEqual(dof_float_numpy[2], 0.05, places=5)
        self.assertAlmostEqual(dof_float_numpy[0], 0.0, places=5)

        dof_int_numpy = model.custom_int_dof.numpy()
        self.assertEqual(dof_int_numpy[2], 15)
        self.assertEqual(dof_int_numpy[1], 0)

        # Verify coordinate attributes
        coord_float_numpy = model.custom_float_coord.numpy()
        self.assertAlmostEqual(coord_float_numpy[2], 0.5, places=5)
        self.assertAlmostEqual(coord_float_numpy[0], 0.0, places=5)

        coord_int_numpy = model.custom_int_coord.numpy()
        self.assertEqual(coord_int_numpy[2], 12)
        self.assertEqual(coord_int_numpy[1], 0)

    def test_joint_constraint_attributes(self):
        """Test JOINT_CONSTRAINT frequency attributes with list requirements."""
        builder = ModelBuilder()

        # Declare custom attributes before use
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="custom_float_cts",
                frequency=AttributeFrequency.JOINT_CONSTRAINT,
                dtype=wp.float32,
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="custom_int_cts",
                frequency=AttributeFrequency.JOINT_CONSTRAINT,
                dtype=wp.int32,
            )
        )

        robot_entities = self._add_test_robot(builder, add_articulation=False)

        body = builder.add_link(mass=1.0)
        joint3 = builder.add_joint_revolute(
            parent=robot_entities["link2"],
            child=body,
            axis=[0.0, 0.0, 1.0],
            custom_attributes={
                "custom_float_cts": [0.01, 0.02, 0.03, 0.04, 0.05],
                "custom_int_cts": [1, 2, 3, 4, 5],
            },
        )
        builder.add_articulation([robot_entities["joint1"], robot_entities["joint2"], joint3])

        model = builder.finalize(device=self.device)

        # Verify constraint attributes
        cts_float_numpy = model.custom_float_cts.numpy()
        self.assertEqual(len(cts_float_numpy), 15)  # 10 from previous joints + 5 from this joint
        np.testing.assert_allclose(cts_float_numpy[0:10], np.zeros(10, dtype=np.float32))
        np.testing.assert_allclose(cts_float_numpy[10:15], np.array([0.01, 0.02, 0.03, 0.04, 0.05], dtype=np.float32))

        cts_int_numpy = model.custom_int_cts.numpy()
        self.assertEqual(len(cts_int_numpy), 15)  # 10 from previous joints + 5 from this joint
        np.testing.assert_allclose(cts_int_numpy[0:10], np.zeros(10, dtype=np.int32))
        np.testing.assert_allclose(cts_int_numpy[10:15], np.array([1, 2, 3, 4, 5], dtype=np.int32))

    def test_multi_dof_joint_individual_values(self):
        """Test D6 joint with individual values per DOF and coordinate."""
        builder = ModelBuilder()

        # Declare custom attributes before use
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="custom_float_dof",
                frequency=AttributeFrequency.JOINT_DOF,
                dtype=wp.float32,
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="custom_int_coord",
                frequency=AttributeFrequency.JOINT_COORD,
                dtype=wp.int32,
            )
        )

        robot_entities = self._add_test_robot(builder, add_articulation=False)
        cfg = ModelBuilder.JointDofConfig

        body = builder.add_link(mass=1.0)
        joint3 = builder.add_joint_d6(
            parent=robot_entities["link2"],
            child=body,
            linear_axes=[cfg(axis=newton.Axis.X), cfg(axis=newton.Axis.Y)],
            angular_axes=[cfg(axis=[0, 0, 1])],
            custom_attributes={
                "custom_float_dof": [0.1, 0.2, 0.3],
                "custom_int_coord": [100, 200, 300],
            },
        )
        builder.add_articulation([robot_entities["joint1"], robot_entities["joint2"], joint3])

        model = builder.finalize(device=self.device)

        # Verify individual DOF values
        dof_float_numpy = model.custom_float_dof.numpy()
        self.assertAlmostEqual(dof_float_numpy[2], 0.1, places=5)
        self.assertAlmostEqual(dof_float_numpy[3], 0.2, places=5)
        self.assertAlmostEqual(dof_float_numpy[4], 0.3, places=5)
        self.assertAlmostEqual(dof_float_numpy[0], 0.0, places=5)

        # Verify individual coordinate values
        coord_int_numpy = model.custom_int_coord.numpy()
        self.assertEqual(coord_int_numpy[2], 100)
        self.assertEqual(coord_int_numpy[3], 200)
        self.assertEqual(coord_int_numpy[4], 300)
        self.assertEqual(coord_int_numpy[1], 0)

    def test_multi_dof_joint_constraint_individual_values(self):
        """Test D6 joint with individual values per constraint."""
        builder = ModelBuilder()

        # Declare custom attributes before use
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="custom_float_cts",
                frequency=AttributeFrequency.JOINT_CONSTRAINT,
                dtype=wp.float32,
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="custom_int_cts",
                frequency=AttributeFrequency.JOINT_CONSTRAINT,
                dtype=wp.int32,
            )
        )

        robot_entities = self._add_test_robot(builder, add_articulation=False)
        cfg = ModelBuilder.JointDofConfig

        body = builder.add_link(mass=1.0)
        joint3 = builder.add_joint_d6(
            parent=robot_entities["link2"],
            child=body,
            linear_axes=[cfg(axis=newton.Axis.X), cfg(axis=newton.Axis.Y)],
            angular_axes=[cfg(axis=[0, 0, 1])],
            custom_attributes={
                "custom_float_cts": [0.01, 0.02, 0.03],
                "custom_int_cts": [1, 2, 3],
            },
        )
        builder.add_articulation([robot_entities["joint1"], robot_entities["joint2"], joint3])

        model = builder.finalize(device=self.device)

        # Verify constraint attributes
        cts_float_numpy = model.custom_float_cts.numpy()
        self.assertEqual(len(cts_float_numpy), 13)  # 10 from previous joints + 3 from this joint
        np.testing.assert_allclose(cts_float_numpy[0:10], np.zeros(10, dtype=np.float32))
        np.testing.assert_allclose(cts_float_numpy[10:13], np.array([0.01, 0.02, 0.03], dtype=np.float32))

        cts_int_numpy = model.custom_int_cts.numpy()
        self.assertEqual(len(cts_int_numpy), 13)  # 10 from previous joints + 3 from this joint
        np.testing.assert_allclose(cts_int_numpy[0:10], np.zeros(10, dtype=np.int32))
        np.testing.assert_allclose(cts_int_numpy[10:13], np.array([1, 2, 3], dtype=np.int32))

    def test_multi_dof_joint_vector_attributes(self):
        """Test D6 joint with vector attributes (list of lists)."""
        builder = ModelBuilder()

        # Declare custom attributes before use
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="custom_vec2_dof",
                frequency=AttributeFrequency.JOINT_DOF,
                dtype=wp.vec2,
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="custom_vec3_coord",
                frequency=AttributeFrequency.JOINT_COORD,
                dtype=wp.vec3,
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="custom_vec3_cts",
                frequency=AttributeFrequency.JOINT_CONSTRAINT,
                dtype=wp.vec3,
            )
        )

        robot_entities = self._add_test_robot(builder, add_articulation=False)
        cfg = ModelBuilder.JointDofConfig

        body = builder.add_link(mass=1.0)
        joint3 = builder.add_joint_d6(
            parent=robot_entities["link2"],
            child=body,
            linear_axes=[cfg(axis=newton.Axis.X), cfg(axis=newton.Axis.Y)],
            angular_axes=[cfg(axis=[0, 0, 1])],
            custom_attributes={
                "custom_vec2_dof": [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
                "custom_vec3_coord": [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9]],
                "custom_vec3_cts": [[0.01, 0.02, 0.03], [0.04, 0.05, 0.06], [0.07, 0.08, 0.09]],
            },
        )
        builder.add_articulation([robot_entities["joint1"], robot_entities["joint2"], joint3])

        model = builder.finalize(device=self.device)

        # Verify DOF vector values
        dof_vec2_numpy = model.custom_vec2_dof.numpy()
        np.testing.assert_array_almost_equal(dof_vec2_numpy[2], [1.0, 2.0], decimal=5)
        np.testing.assert_array_almost_equal(dof_vec2_numpy[3], [3.0, 4.0], decimal=5)
        np.testing.assert_array_almost_equal(dof_vec2_numpy[4], [5.0, 6.0], decimal=5)
        np.testing.assert_array_almost_equal(dof_vec2_numpy[0], [0.0, 0.0], decimal=5)

        # Verify coordinate vector values
        coord_vec3_numpy = model.custom_vec3_coord.numpy()
        np.testing.assert_array_almost_equal(coord_vec3_numpy[2], [0.1, 0.2, 0.3], decimal=5)
        np.testing.assert_array_almost_equal(coord_vec3_numpy[3], [0.4, 0.5, 0.6], decimal=5)
        np.testing.assert_array_almost_equal(coord_vec3_numpy[4], [0.7, 0.8, 0.9], decimal=5)
        np.testing.assert_array_almost_equal(coord_vec3_numpy[1], [0.0, 0.0, 0.0], decimal=5)

        # Verify constraint vector values
        cts_vec3_numpy = model.custom_vec3_cts.numpy()
        self.assertEqual(len(cts_vec3_numpy), 13)  # 10 from previous joints + 3 from this joint
        np.testing.assert_allclose(cts_vec3_numpy[0:10], np.zeros((10, 3), dtype=np.float32))
        np.testing.assert_array_almost_equal(cts_vec3_numpy[10], [0.01, 0.02, 0.03], decimal=5)
        np.testing.assert_array_almost_equal(cts_vec3_numpy[11], [0.04, 0.05, 0.06], decimal=5)
        np.testing.assert_array_almost_equal(cts_vec3_numpy[12], [0.07, 0.08, 0.09], decimal=5)

    def test_dof_coord_cts_list_requirements(self):
        """Test that DOF and coordinate attributes must be lists with correct lengths."""
        builder = ModelBuilder()

        # Declare custom attributes before use
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="custom_float_dof",
                frequency=AttributeFrequency.JOINT_DOF,
                dtype=wp.float32,
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="custom_float_coord",
                frequency=AttributeFrequency.JOINT_COORD,
                dtype=wp.float32,
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="custom_float_cts",
                frequency=AttributeFrequency.JOINT_CONSTRAINT,
                dtype=wp.float32,
            )
        )

        robot_entities = self._add_test_robot(builder)
        cfg = ModelBuilder.JointDofConfig

        # Test wrong DOF list length (value error)
        body2 = builder.add_body(mass=1.0)
        with self.assertRaises(ValueError):
            builder.add_joint_d6(
                parent=robot_entities["link2"],
                child=body2,
                linear_axes=[cfg(axis=newton.Axis.X), cfg(axis=newton.Axis.Y)],
                angular_axes=[cfg(axis=[0, 0, 1])],
                custom_attributes={"custom_float_dof": [0.1, 0.2]},  # 2 values for 3-DOF joint
            )

        # Test wrong coordinate list length (value error) - wrong number of values
        body3 = builder.add_body(mass=1.0)
        with self.assertRaises(ValueError):
            builder.add_joint_d6(
                parent=robot_entities["link2"],
                child=body3,
                linear_axes=[cfg(axis=newton.Axis.X), cfg(axis=newton.Axis.Y)],
                angular_axes=[cfg(axis=[0, 0, 1])],
                custom_attributes={"custom_float_coord": [0.1, 0.2]},  # 2 values for 3-coord joint
            )

        # Test scalar broadcast for multi-coord joint (should succeed, not raise)
        body3b = builder.add_body(mass=1.0)
        builder.add_joint_d6(
            parent=robot_entities["link2"],
            child=body3b,
            linear_axes=[cfg(axis=newton.Axis.X), cfg(axis=newton.Axis.Y)],
            angular_axes=[cfg(axis=[0, 0, 1])],
            custom_attributes={"custom_float_coord": 0.5},  # Scalar broadcast to all coords
        )

        # Test wrong constraint list length (value error)
        body4 = builder.add_body(mass=1.0)
        with self.assertRaises(ValueError):
            builder.add_joint_d6(
                parent=robot_entities["link2"],
                child=body4,
                linear_axes=[cfg(axis=newton.Axis.X), cfg(axis=newton.Axis.Y)],
                angular_axes=[cfg(axis=[0, 0, 1])],
                custom_attributes={"custom_float_cts": [0.1, 0.2]},  # 2 values for 3-constraint joint
            )

        # Test scalar broadcast for multi-constraint joint (should succeed, not raise)
        body5 = builder.add_body(mass=1.0)
        builder.add_joint_d6(
            parent=robot_entities["link2"],
            child=body5,
            linear_axes=[cfg(axis=newton.Axis.X), cfg(axis=newton.Axis.Y)],
            angular_axes=[cfg(axis=[0, 0, 1])],
            custom_attributes={"custom_float_cts": 0.5},  # Scalar broadcast to all constraints
        )

    def test_vector_type_inference(self):
        """Test automatic dtype inference for vector types."""
        builder = ModelBuilder()

        # Declare custom attributes before use
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="custom_vec2",
                frequency=AttributeFrequency.BODY,
                dtype=wp.vec2,
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="custom_vec3",
                frequency=AttributeFrequency.BODY,
                dtype=wp.vec3,
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="custom_vec4",
                frequency=AttributeFrequency.BODY,
                dtype=wp.vec4,
            )
        )

        body = builder.add_body(
            mass=1.0,
            custom_attributes={
                "custom_vec2": [1.0, 2.0],
                "custom_vec3": [1.0, 2.0, 3.0],
                "custom_vec4": [1.0, 2.0, 3.0, 4.0],
            },
        )

        custom_attrs = builder.custom_attributes
        self.assertEqual(custom_attrs["custom_vec2"].dtype, wp.vec2)
        self.assertEqual(custom_attrs["custom_vec3"].dtype, wp.vec3)
        self.assertEqual(custom_attrs["custom_vec4"].dtype, wp.vec4)

        model = builder.finalize(device=self.device)

        vec2_numpy = model.custom_vec2.numpy()
        np.testing.assert_array_almost_equal(vec2_numpy[body], [1.0, 2.0])

        vec3_numpy = model.custom_vec3.numpy()
        np.testing.assert_array_almost_equal(vec3_numpy[body], [1.0, 2.0, 3.0])

    def test_string_attributes_handling(self):
        """Test that undeclared attributes and incorrect frequency/assignment are rejected."""
        builder = ModelBuilder()
        robot_entities = self._add_test_robot(builder)

        # Test 1: Undeclared string attribute should raise AttributeError
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="custom_float",
                frequency=AttributeFrequency.BODY,
                dtype=wp.float32,
            )
        )

        with self.assertRaises(AttributeError):
            builder.add_body(
                mass=1.0,
                custom_attributes={"custom_string": "test_body", "custom_float": 25.0},
            )

        # But using only declared attribute should work
        builder.add_body(mass=1.0, custom_attributes={"custom_float": 25.0})

        custom_attrs = builder.custom_attributes
        self.assertIn("custom_float", custom_attrs)
        self.assertNotIn("custom_string", custom_attrs)

        # Test 2: Attribute with wrong frequency should raise ValueError
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="body_only_attr",
                frequency=AttributeFrequency.BODY,
                dtype=wp.float32,
            )
        )

        # Trying to use BODY frequency attribute on a shape should fail
        with self.assertRaises(ValueError) as context:
            builder.add_shape_box(
                body=robot_entities["base"],
                hx=0.1,
                hy=0.1,
                hz=0.1,
                custom_attributes={"body_only_attr": 1.0},
            )
        self.assertIn("frequency", str(context.exception).lower())

        # Test 3: Using SHAPE frequency attribute on a body should fail
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="shape_only_attr",
                frequency=AttributeFrequency.SHAPE,
                dtype=wp.float32,
            )
        )

        with self.assertRaises(ValueError) as context:
            builder.add_body(mass=1.0, custom_attributes={"shape_only_attr": 2.0})
        self.assertIn("frequency", str(context.exception).lower())

        # Test 4: Using attributes with correct frequency should work
        builder.add_body(mass=1.0, custom_attributes={"body_only_attr": 1.5})
        builder.add_shape_box(
            body=robot_entities["base"],
            hx=0.1,
            hy=0.1,
            hz=0.1,
            custom_attributes={"shape_only_attr": 2.5},
        )

        # Verify attributes were created with correct assignments
        self.assertEqual(custom_attrs["custom_float"].assignment, AttributeAssignment.MODEL)
        self.assertEqual(custom_attrs["body_only_attr"].assignment, AttributeAssignment.MODEL)

        model = builder.finalize(device=self.device)
        self.assertTrue(hasattr(model, "custom_float"))
        self.assertFalse(hasattr(model, "custom_string"))

    def test_assignment_types(self):
        """Test custom attribute assignment to MODEL objects."""
        builder = ModelBuilder()

        # Declare custom attribute before use
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="custom_float",
                frequency=AttributeFrequency.BODY,
                dtype=wp.float32,
            )
        )

        builder.add_body(mass=1.0, custom_attributes={"custom_float": 25.0})

        custom_attrs = builder.custom_attributes
        self.assertEqual(custom_attrs["custom_float"].assignment, AttributeAssignment.MODEL)

        model = builder.finalize(device=self.device)
        state = model.state()
        control = model.control()

        self.assertTrue(hasattr(model, "custom_float"))
        self.assertFalse(hasattr(state, "custom_float"))
        self.assertFalse(hasattr(control, "custom_float"))

    def test_value_dtype_compatibility(self):
        """Test that values work correctly with declared dtypes."""
        builder = ModelBuilder()

        # Declare attributes with different dtypes
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="scalar_attr",
                frequency=AttributeFrequency.BODY,
                dtype=wp.float32,
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="vec3_attr",
                frequency=AttributeFrequency.BODY,
                dtype=wp.vec3,
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="int_attr",
                frequency=AttributeFrequency.BODY,
                dtype=wp.int32,
            )
        )

        # Create bodies with appropriate values
        body = builder.add_body(
            mass=1.0,
            custom_attributes={
                "scalar_attr": 42.5,
                "vec3_attr": [1.0, 2.0, 3.0],
                "int_attr": 7,
            },
        )

        # Verify values are stored and converted correctly by Warp
        model = builder.finalize(device=self.device)
        scalar_val = model.scalar_attr.numpy()
        vec3_val = model.vec3_attr.numpy()
        int_val = model.int_attr.numpy()

        self.assertAlmostEqual(scalar_val[body], 42.5, places=5)
        np.testing.assert_array_almost_equal(vec3_val[body], [1.0, 2.0, 3.0], decimal=5)
        self.assertEqual(int_val[body], 7)

    def test_custom_attributes_with_multi_builders(self):
        """Test that custom attributes are preserved when using add_world()."""
        # Create a sub-builder with custom attributes
        sub_builder = ModelBuilder()

        # Declare attributes with different frequencies and assignments
        sub_builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="robot_id",
                frequency=AttributeFrequency.BODY,
                dtype=wp.int32,
                assignment=AttributeAssignment.MODEL,
            )
        )
        sub_builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="temperature",
                frequency=AttributeFrequency.BODY,
                dtype=wp.float32,
                assignment=AttributeAssignment.STATE,
            )
        )
        sub_builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="custom_shape_color",
                frequency=AttributeFrequency.SHAPE,
                dtype=wp.vec3,
                assignment=AttributeAssignment.MODEL,
            )
        )
        sub_builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="gain_dof",
                frequency=AttributeFrequency.JOINT_DOF,
                dtype=wp.float32,
                assignment=AttributeAssignment.CONTROL,
            )
        )

        # Create a simple robot in sub-builder
        body1 = sub_builder.add_link(
            mass=1.0,
            custom_attributes={"robot_id": 100, "temperature": 37.5},
        )
        sub_builder.add_shape_sphere(body1, radius=0.1, custom_attributes={"custom_shape_color": [1.0, 0.0, 0.0]})

        body2 = sub_builder.add_link(
            mass=0.5,
            custom_attributes={"robot_id": 200, "temperature": 38.0},
        )
        sub_builder.add_shape_box(
            body2,
            hx=0.05,
            hy=0.05,
            hz=0.05,
            custom_attributes={"custom_shape_color": [0.0, 1.0, 0.0]},
        )

        sub_joint = sub_builder.add_joint_revolute(
            parent=body1,
            child=body2,
            axis=[0, 0, 1],
            custom_attributes={"gain_dof": [1.5]},
        )
        sub_builder.add_articulation([sub_joint])

        # Create main builder and add sub-builder multiple times
        main_builder = ModelBuilder()

        # Add some entities to the main builder, so the custom attribute
        # values added through the sub builder will need to be merged
        # and their indices need to be adjusted.
        body3 = main_builder.add_link(mass=1.0)
        body4 = main_builder.add_link(mass=1.0)
        main_builder.add_shape_sphere(body3, radius=0.1)
        main_builder.add_shape_sphere(body4, radius=0.1)
        main_joint = main_builder.add_joint_revolute(parent=body3, child=body4, axis=[0, 0, 1])
        main_builder.add_articulation([main_joint])

        # Add first instance
        main_builder.add_world(sub_builder)  # World 0
        # Add second instance
        main_builder.add_world(sub_builder)  # World 1

        # Verify custom attributes were merged
        self.assertIn("robot_id", main_builder.custom_attributes)
        self.assertIn("temperature", main_builder.custom_attributes)
        self.assertIn("custom_shape_color", main_builder.custom_attributes)
        self.assertIn("gain_dof", main_builder.custom_attributes)

        # Verify frequencies and assignments
        self.assertEqual(main_builder.custom_attributes["robot_id"].frequency, AttributeFrequency.BODY)
        self.assertEqual(main_builder.custom_attributes["robot_id"].assignment, AttributeAssignment.MODEL)
        self.assertEqual(main_builder.custom_attributes["temperature"].assignment, AttributeAssignment.STATE)
        self.assertEqual(main_builder.custom_attributes["custom_shape_color"].frequency, AttributeFrequency.SHAPE)
        self.assertEqual(main_builder.custom_attributes["gain_dof"].frequency, AttributeFrequency.JOINT_DOF)

        # Build model and verify values
        model = main_builder.finalize(device=self.device)
        state = model.state()
        control = model.control()

        # Verify BODY attributes (2 bodies per instance, 2 instances = 4 bodies total)
        robot_ids = model.robot_id.numpy()
        temperatures = state.temperature.numpy()

        # Verify BODY attributes
        np.testing.assert_array_almost_equal(robot_ids, [0, 0, 100, 200, 100, 200], decimal=5)
        np.testing.assert_array_almost_equal(temperatures, [0.0, 0.0, 37.5, 38.0, 37.5, 38.0], decimal=5)

        # Verify SHAPE attributes
        shape_colors = model.custom_shape_color.numpy()

        np.testing.assert_array_almost_equal(shape_colors[0], [0.0, 0.0, 0.0], decimal=5)
        np.testing.assert_array_almost_equal(shape_colors[1], [0.0, 0.0, 0.0], decimal=5)
        np.testing.assert_array_almost_equal(shape_colors[2], [1.0, 0.0, 0.0], decimal=5)
        np.testing.assert_array_almost_equal(shape_colors[3], [0.0, 1.0, 0.0], decimal=5)
        np.testing.assert_array_almost_equal(shape_colors[4], [1.0, 0.0, 0.0], decimal=5)
        np.testing.assert_array_almost_equal(shape_colors[5], [0.0, 1.0, 0.0], decimal=5)

        # Verify JOINT_DOF attributes
        dof_gains = control.gain_dof.numpy()

        np.testing.assert_array_almost_equal(dof_gains, [0.0, 1.5, 1.5], decimal=5)

    def test_namespaced_attributes(self):
        """Test namespaced custom attributes with hierarchical organization."""
        builder = ModelBuilder()

        # Declare attributes in different namespaces
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="damping",
                frequency=AttributeFrequency.BODY,
                dtype=wp.float32,
                assignment=AttributeAssignment.MODEL,
                namespace="mujoco",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="enable_ccd",
                frequency=AttributeFrequency.BODY,
                dtype=wp.bool,
                assignment=AttributeAssignment.STATE,
                namespace="physx",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="custom_id",
                frequency=AttributeFrequency.SHAPE,
                dtype=wp.int32,
                assignment=AttributeAssignment.MODEL,
                namespace="mujoco",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="temperature",
                frequency=AttributeFrequency.BODY,
                dtype=wp.float32,
                assignment=AttributeAssignment.MODEL,
            )
        )

        robot_entities = self._add_test_robot(builder)

        # Create bodies with namespaced attributes
        body1 = builder.add_body(
            mass=1.0,
            custom_attributes={
                "mujoco:damping": 0.1,
                "physx:enable_ccd": True,
                "temperature": 37.5,
            },
        )

        body2 = builder.add_body(
            mass=2.0,
            custom_attributes={
                "mujoco:damping": 0.2,
                "physx:enable_ccd": False,
                "temperature": 40.0,
            },
        )

        # Create shapes with namespaced attributes
        shape1 = builder.add_shape_box(
            body=body1,
            hx=0.1,
            hy=0.1,
            hz=0.1,
            custom_attributes={"mujoco:custom_id": 100},
        )

        shape2 = builder.add_shape_sphere(
            body=body2,
            radius=0.05,
            custom_attributes={"mujoco:custom_id": 200},
        )

        model = builder.finalize(device=self.device)
        state = model.state()

        # Verify namespaced attributes exist on correct objects
        self.assertTrue(hasattr(model, "mujoco"))
        self.assertTrue(hasattr(state, "physx"))
        self.assertTrue(hasattr(model, "temperature"))  # default namespace

        # Verify mujoco namespace attributes
        mujoco_damping = model.mujoco.damping.numpy()
        self.assertAlmostEqual(mujoco_damping[body1], 0.1, places=5)
        self.assertAlmostEqual(mujoco_damping[body2], 0.2, places=5)
        self.assertAlmostEqual(mujoco_damping[robot_entities["base"]], 0.0, places=5)  # default value

        mujoco_custom_id = model.mujoco.custom_id.numpy()
        self.assertEqual(mujoco_custom_id[shape1], 100)
        self.assertEqual(mujoco_custom_id[shape2], 200)

        # Verify physx namespace attributes
        physx_enable_ccd = state.physx.enable_ccd.numpy()
        self.assertEqual(physx_enable_ccd[body1], 1)  # True
        self.assertEqual(physx_enable_ccd[body2], 0)  # False
        self.assertEqual(physx_enable_ccd[robot_entities["link1"]], 0)  # default False

        # Verify default namespace attribute
        temperatures = model.temperature.numpy()
        self.assertAlmostEqual(temperatures[body1], 37.5, places=5)
        self.assertAlmostEqual(temperatures[body2], 40.0, places=5)

    def test_attribute_uniqueness_constraints(self):
        """Test uniqueness constraints for custom attributes based on full identifier (namespace:name)."""

        # Test 1: Same name in different namespaces with different assignments - SHOULD WORK
        # Key "float_attr" vs "namespace_a:float_attr" are different
        builder1 = ModelBuilder()
        builder1.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="float_attr",
                frequency=AttributeFrequency.BODY,
                dtype=wp.float32,
                assignment=AttributeAssignment.MODEL,
            )
        )
        builder1.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="float_attr",
                frequency=AttributeFrequency.BODY,
                dtype=wp.float32,
                assignment=AttributeAssignment.STATE,
                namespace="namespace_a",
            )
        )
        # Should work - different full keys
        body = builder1.add_body(
            mass=1.0,
            custom_attributes={
                "float_attr": 1.0,  # MODEL
                "namespace_a:float_attr": 2.0,  # STATE, namespaced
            },
        )
        model1 = builder1.finalize(device=self.device)
        state1 = model1.state()

        self.assertAlmostEqual(model1.float_attr.numpy()[body], 1.0, places=5)
        self.assertAlmostEqual(state1.namespace_a.float_attr.numpy()[body], 2.0, places=5)

        # Test 2: Same name (no namespace) with different assignments - SHOULD FAIL
        # Both use key "float_attr"
        builder2 = ModelBuilder()
        builder2.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="float_attr",
                frequency=AttributeFrequency.BODY,
                dtype=wp.float32,
                assignment=AttributeAssignment.MODEL,
            )
        )
        with self.assertRaises(ValueError) as context:
            builder2.add_custom_attribute(
                ModelBuilder.CustomAttribute(
                    name="float_attr",
                    frequency=AttributeFrequency.BODY,
                    dtype=wp.float32,
                    assignment=AttributeAssignment.STATE,
                )
            )
        self.assertIn("already exists", str(context.exception))
        self.assertIn("incompatible spec", str(context.exception))

        # Test 3: Same namespace:name with different assignments - SHOULD FAIL
        # Both use key "namespace_a:float_attr"
        builder3 = ModelBuilder()
        builder3.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="float_attr",
                frequency=AttributeFrequency.BODY,
                dtype=wp.float32,
                assignment=AttributeAssignment.MODEL,
                namespace="namespace_a",
            )
        )
        with self.assertRaises(ValueError) as context:
            builder3.add_custom_attribute(
                ModelBuilder.CustomAttribute(
                    name="float_attr",
                    frequency=AttributeFrequency.BODY,
                    dtype=wp.float32,
                    assignment=AttributeAssignment.STATE,
                    namespace="namespace_a",
                )
            )
        self.assertIn("already exists", str(context.exception))

        # Test 4: Same name in different namespaces with same assignment - SHOULD WORK
        # Keys "namespace_a:float_attr" and "namespace_b:float_attr" are different
        builder4 = ModelBuilder()
        builder4.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                "float_attr",
                frequency=AttributeFrequency.BODY,
                dtype=wp.float32,
                assignment=AttributeAssignment.MODEL,
                namespace="namespace_a",
            )
        )
        builder4.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                "float_attr",
                frequency=AttributeFrequency.BODY,
                dtype=wp.float32,
                assignment=AttributeAssignment.MODEL,
                namespace="namespace_b",
            )
        )
        # Should work - different namespaces create different keys
        body = builder4.add_body(
            mass=1.0,
            custom_attributes={
                "namespace_a:float_attr": 10.0,
                "namespace_b:float_attr": 20.0,
            },
        )
        model4 = builder4.finalize(device=self.device)

        self.assertAlmostEqual(model4.namespace_a.float_attr.numpy()[body], 10.0, places=5)
        self.assertAlmostEqual(model4.namespace_b.float_attr.numpy()[body], 20.0, places=5)

        # Test 5: Idempotent declaration - declaring same attribute twice with identical params - SHOULD WORK
        builder5 = ModelBuilder()
        builder5.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="float_attr",
                frequency=AttributeFrequency.BODY,
                dtype=wp.float32,
                assignment=AttributeAssignment.MODEL,
            )
        )
        # Declaring again with same parameters should be allowed
        builder5.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="float_attr",
                frequency=AttributeFrequency.BODY,
                dtype=wp.float32,
                assignment=AttributeAssignment.MODEL,
            )
        )
        # Should still work. ModelBuilder.__init__ also auto-registers the canonical
        # ``mujoco:equality_constraint_*`` CustomAttributes, so account for those alongside the
        # single attribute declared by this test.
        baseline = len(ModelBuilder().custom_attributes)
        self.assertEqual(len(builder5.custom_attributes), baseline + 1)

        # Test 6: Same key with different frequency - SHOULD FAIL
        builder6 = ModelBuilder()
        builder6.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="float_attr",
                frequency=AttributeFrequency.BODY,
                dtype=wp.float32,
                assignment=AttributeAssignment.MODEL,
            )
        )
        with self.assertRaises(ValueError) as context:
            builder6.add_custom_attribute(
                ModelBuilder.CustomAttribute(
                    name="float_attr",
                    frequency=AttributeFrequency.SHAPE,
                    dtype=wp.float32,
                    assignment=AttributeAssignment.MODEL,
                )
            )
        self.assertIn("already exists", str(context.exception))
        self.assertIn("incompatible spec", str(context.exception))

        # Test 7: Same key with different references - SHOULD FAIL
        builder7 = ModelBuilder()
        # Register custom frequency before adding attributes
        builder7.add_custom_frequency(ModelBuilder.CustomFrequency(name="item", namespace="test"))
        builder7.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="ref_attr",
                frequency="test:item",
                dtype=wp.int32,
                namespace="test",
                references="body",
            )
        )
        with self.assertRaises(ValueError) as context:
            builder7.add_custom_attribute(
                ModelBuilder.CustomAttribute(
                    name="ref_attr",
                    frequency="test:item",
                    dtype=wp.int32,
                    namespace="test",
                    references="shape",  # Different references
                )
            )
        self.assertIn("already exists", str(context.exception))
        self.assertIn("incompatible spec", str(context.exception))

    def test_mixed_free_and_articulated_bodies(self):
        """Test BODY and ARTICULATION frequency custom attributes with mixed free and articulated bodies."""
        builder = ModelBuilder()

        # Declare custom attributes
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="temperature",
                frequency=AttributeFrequency.BODY,
                dtype=wp.float32,
                assignment=AttributeAssignment.MODEL,
                default=20.0,
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="density",
                frequency=AttributeFrequency.BODY,
                dtype=wp.float32,
                assignment=AttributeAssignment.STATE,
                default=1.0,
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="articulation_stiffness",
                frequency=AttributeFrequency.ARTICULATION,
                dtype=wp.float32,
                assignment=AttributeAssignment.MODEL,
                default=100.0,
            )
        )

        # Create free bodies (no articulation)
        free_body_ids = []
        for i in range(3):
            body = builder.add_link(
                xform=wp.transform([float(i), 0.0, 0.0], wp.quat_identity()),
                mass=1.0,
                custom_attributes={
                    "temperature": 25.0 + float(i) * 5.0,
                    "density": 0.5 + float(i) * 0.1,
                }
                if i > 0
                else None,
            )
            builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
            free_body_ids.append(body)

        # Create articulations with bodies and joints
        arctic_body_ids = []
        for i in range(2):
            # Create 2-link articulation
            # Temperature NOT assigned to articulated bodies (use defaults)
            # Density assigned with different values than free bodies
            base = builder.add_link(
                xform=wp.transform([3.0 + float(i), 0.0, 0.0], wp.quat_identity()),
                mass=1.0,
                custom_attributes={"density": 2.0 + float(i) * 0.5},
            )
            builder.add_shape_box(base, hx=0.1, hy=0.1, hz=0.1)

            link = builder.add_link(
                xform=wp.transform([3.0 + float(i), 0.0, 0.5], wp.quat_identity()),
                mass=0.5,
                custom_attributes={"density": 3.0 + float(i) * 0.5},
            )
            builder.add_shape_capsule(link, radius=0.05, half_height=0.2)

            # Connect base to world with a free joint
            j_base = builder.add_joint_free(child=base)
            j_revolute = builder.add_joint_revolute(
                parent=base,
                child=link,
                parent_xform=wp.transform([0.0, 0.0, 0.1], wp.quat_identity()),
                child_xform=wp.transform([0.0, 0.0, -0.2], wp.quat_identity()),
                axis=[0.0, 1.0, 0.0],
            )

            # Create articulation from joints
            builder.add_articulation(
                [j_base, j_revolute],
                custom_attributes={
                    "articulation_stiffness": 100.0 + float(i) * 50.0,
                },
            )
            arctic_body_ids.extend([base, link])

        # Finalize and verify
        model = builder.finalize(device=self.device)
        state = model.state()

        # Check temperature attribute (MODEL assignment)
        temps = model.temperature.numpy()

        # Free bodies: first uses default, rest use custom values
        self.assertAlmostEqual(temps[free_body_ids[0]], 20.0, places=5)  # Default
        self.assertAlmostEqual(temps[free_body_ids[1]], 30.0, places=5)  # Custom
        self.assertAlmostEqual(temps[free_body_ids[2]], 35.0, places=5)  # Custom

        # Articulated bodies: all use default (temperature not assigned)
        self.assertAlmostEqual(temps[arctic_body_ids[0]], 20.0, places=5)  # arctic1 base - default
        self.assertAlmostEqual(temps[arctic_body_ids[1]], 20.0, places=5)  # arctic1 link - default
        self.assertAlmostEqual(temps[arctic_body_ids[2]], 20.0, places=5)  # arctic2 base - default
        self.assertAlmostEqual(temps[arctic_body_ids[3]], 20.0, places=5)  # arctic2 link - default

        # Check density attribute (STATE assignment)
        densities = state.density.numpy()

        # Free bodies: first uses default, rest use custom values (different from articulated)
        self.assertAlmostEqual(densities[free_body_ids[0]], 1.0, places=5)  # Default
        self.assertAlmostEqual(densities[free_body_ids[1]], 0.6, places=5)  # Custom (0.5 + 1*0.1)
        self.assertAlmostEqual(densities[free_body_ids[2]], 0.7, places=5)  # Custom (0.5 + 2*0.1)

        # Articulated bodies: all use custom values (different range from free bodies)
        self.assertAlmostEqual(densities[arctic_body_ids[0]], 2.0, places=5)  # arctic1 base
        self.assertAlmostEqual(densities[arctic_body_ids[1]], 3.0, places=5)  # arctic1 link
        self.assertAlmostEqual(densities[arctic_body_ids[2]], 2.5, places=5)  # arctic2 base
        self.assertAlmostEqual(densities[arctic_body_ids[3]], 3.5, places=5)  # arctic2 link

        # Check ARTICULATION attributes
        arctic_stiff = model.articulation_stiffness.numpy()
        self.assertEqual(len(arctic_stiff), 2)
        self.assertAlmostEqual(arctic_stiff[0], 100.0, places=5)
        self.assertAlmostEqual(arctic_stiff[1], 150.0, places=5)

    def test_usd_value_transformer_none_uses_default(self):
        """Test that USD transformers returning None leave attributes undefined."""
        builder = ModelBuilder()

        custom_attr = ModelBuilder.CustomAttribute(
            name="usd_default",
            frequency=AttributeFrequency.BODY,
            dtype=wp.float32,
            default=7.0,
            usd_value_transformer=lambda _value, _context: None,
        )
        builder.add_custom_attribute(custom_attr)

        class DummyUsdAttr:
            def __init__(self, value):
                self._value = value

            def HasAuthoredValue(self):
                return True

            def Get(self):
                return self._value

        class DummyPrim:
            def __init__(self, attributes):
                self._attributes = attributes

            def GetAttribute(self, name):
                return self._attributes.get(name)

        prim = DummyPrim({custom_attr.usd_attribute_name: DummyUsdAttr(123.0)})
        custom_attrs = usd_utils.get_custom_attribute_values(prim, [custom_attr])
        self.assertEqual(custom_attrs, {})

        body = builder.add_body(mass=1.0, custom_attributes=custom_attrs)
        model = builder.finalize(device=self.device)
        values = model.usd_default.numpy()
        self.assertAlmostEqual(values[body], 7.0, places=5)

    def test_mjcf_and_urdf_value_transformer_none_uses_default(self):
        """Test that MJCF/URDF transformers returning None leave attributes undefined."""
        builder = ModelBuilder()

        mjcf_attr = ModelBuilder.CustomAttribute(
            name="mjcf_default",
            frequency=AttributeFrequency.BODY,
            dtype=wp.float32,
            default=3.0,
            mjcf_value_transformer=lambda _value, _context: None,
        )
        urdf_attr = ModelBuilder.CustomAttribute(
            name="urdf_default",
            frequency=AttributeFrequency.BODY,
            dtype=wp.float32,
            default=5.0,
            urdf_value_transformer=lambda _value, _context: None,
        )
        builder.add_custom_attribute(mjcf_attr)
        builder.add_custom_attribute(urdf_attr)

        mjcf_values = parse_custom_attributes(
            {mjcf_attr.mjcf_attribute_name or mjcf_attr.name: "1.23"}, [mjcf_attr], "mjcf"
        )
        urdf_values = parse_custom_attributes(
            {urdf_attr.urdf_attribute_name or urdf_attr.name: "4.56"}, [urdf_attr], "urdf"
        )
        self.assertEqual(mjcf_values, {})
        self.assertEqual(urdf_values, {})

        body = builder.add_body(
            mass=1.0,
            custom_attributes={**mjcf_values, **urdf_values},
        )
        model = builder.finalize(device=self.device)
        self.assertAlmostEqual(model.mjcf_default.numpy()[body], 3.0, places=5)
        self.assertAlmostEqual(model.urdf_default.numpy()[body], 5.0, places=5)


class TestCustomFrequencyAttributes(unittest.TestCase):
    """Test custom attributes with custom frequencies."""

    def setUp(self):
        """Set up test fixtures."""
        self.device = wp.get_device()

    def test_custom_frequency_basic(self):
        """Test basic custom frequency attributes with add_custom_values()."""
        builder = ModelBuilder()

        # Register custom frequency before adding attributes
        builder.add_custom_frequency(ModelBuilder.CustomFrequency(name="pair", namespace="test"))

        # Declare attributes with custom frequency
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="pair_world",
                frequency="test:pair",
                dtype=wp.int32,
                default=0,
                namespace="test",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="pair_value",
                frequency="test:pair",
                dtype=wp.float32,
                default=1.0,
                namespace="test",
            )
        )

        # Add values using add_custom_values()
        indices = builder.add_custom_values(
            **{
                "test:pair_world": 0,
                "test:pair_value": 10.5,
            }
        )
        self.assertEqual(indices["test:pair_world"], 0)
        self.assertEqual(indices["test:pair_value"], 0)

        indices = builder.add_custom_values(
            **{
                "test:pair_world": 0,
                "test:pair_value": 20.5,
            }
        )
        self.assertEqual(indices["test:pair_world"], 1)
        self.assertEqual(indices["test:pair_value"], 1)

        model = builder.finalize(device=self.device)

        # Verify values
        world_arr = model.test.pair_world.numpy()
        value_arr = model.test.pair_value.numpy()

        self.assertEqual(len(world_arr), 2)
        self.assertEqual(len(value_arr), 2)
        self.assertEqual(world_arr[0], 0)
        self.assertEqual(world_arr[1], 0)
        self.assertAlmostEqual(value_arr[0], 10.5, places=5)
        self.assertAlmostEqual(value_arr[1], 20.5, places=5)

        # Verify custom frequency count is stored
        self.assertEqual(model.get_custom_frequency_count("test:pair"), 2)

    def test_custom_frequency_requires_registration(self):
        """Test that using an unregistered custom frequency raises ValueError."""
        builder = ModelBuilder()

        # Try to add attribute with unregistered custom frequency - should fail
        with self.assertRaises(ValueError) as context:
            builder.add_custom_attribute(
                ModelBuilder.CustomAttribute(
                    name="unregistered_attr",
                    frequency="test:unregistered",
                    dtype=wp.int32,
                    namespace="test",
                )
            )
        self.assertIn("not registered", str(context.exception))
        self.assertIn("test:unregistered", str(context.exception))

    def test_unsupported_frequency_raises_on_finalize(self):
        """Verify finalize() raises for a non-string frequency outside Model.AttributeFrequency."""
        builder = ModelBuilder()
        builder.add_body(mass=1.0)
        # 8 was the value of the removed AttributeFrequency.EQUALITY_CONSTRAINT.
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(name="bogus", frequency=8, dtype=wp.float32, namespace="test")
        )
        with self.assertRaisesRegex(ValueError, "Unsupported attribute frequency: 8"):
            builder.finalize(device=self.device)

    def test_custom_frequency_add_custom_values_batch(self):
        """Test batched custom frequency row insertion."""
        builder = ModelBuilder()
        builder.add_custom_frequency(ModelBuilder.CustomFrequency(name="row", namespace="test"))
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="row_id",
                frequency="test:row",
                dtype=wp.int32,
                default=0,
                namespace="test",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="row_value",
                frequency="test:row",
                dtype=wp.float32,
                default=0.0,
                namespace="test",
            )
        )

        indices = builder.add_custom_values_batch(
            [
                {"test:row_id": 10, "test:row_value": 1.5},
                {"test:row_id": 11, "test:row_value": 2.5},
            ]
        )
        self.assertEqual(indices[0]["test:row_id"], 0)
        self.assertEqual(indices[1]["test:row_id"], 1)

        model = builder.finalize(device=self.device)
        np.testing.assert_array_equal(model.test.row_id.numpy(), [10, 11])
        np.testing.assert_array_almost_equal(model.test.row_value.numpy(), [1.5, 2.5], decimal=6)

    def test_custom_frequency_world_reference_inference(self):
        """Test that custom-frequency rows infer omitted world references."""
        builder = ModelBuilder()
        builder.add_custom_frequency(ModelBuilder.CustomFrequency(name="item", namespace="test"))
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="item_world",
                frequency="test:item",
                dtype=wp.int32,
                default=99,
                namespace="test",
                references="world",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="item_value",
                frequency="test:item",
                dtype=wp.int32,
                namespace="test",
            )
        )

        global_indices = builder.add_custom_values(**{"test:item_value": 10})
        self.assertEqual(global_indices["test:item_world"], 0)

        builder.begin_world()
        world_zero_indices = builder.add_custom_values(**{"test:item_value": 20})
        self.assertEqual(world_zero_indices["test:item_world"], 1)
        builder.add_custom_values(**{"test:item_value": 30, "test:item_world": -1})
        builder.end_world()

        builder.begin_world()
        batch_indices = builder.add_custom_values_batch(
            [
                {"test:item_value": 40},
                {"test:item_value": 50, "test:item_world": None},
                {"test:item_value": 60, "test:item_world": 0},
            ]
        )
        builder.end_world()

        self.assertEqual([indices["test:item_world"] for indices in batch_indices], [3, 4, 5])

        model = builder.finalize(device=self.device)
        np.testing.assert_array_equal(model.test.item_world.numpy(), [-1, 0, -1, 1, 1, 0])
        np.testing.assert_array_equal(model.test.item_value.numpy(), [10, 20, 30, 40, 50, 60])

    def test_custom_frequency_inferred_world_remaps_during_merge(self):
        """Test that inferred world references remap when builders are merged."""
        template = ModelBuilder()
        template.add_custom_frequency(ModelBuilder.CustomFrequency(name="item", namespace="test"))
        template.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="item_world",
                frequency="test:item",
                dtype=wp.int32,
                default=99,
                namespace="test",
                references="world",
            )
        )
        template.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="item_value",
                frequency="test:item",
                dtype=wp.int32,
                namespace="test",
            )
        )
        template.add_custom_values(**{"test:item_value": 7})

        builder = ModelBuilder()
        builder.add_world(template)
        builder.add_world(template)
        builder.add_custom_values(**{"test:item_value": 8})

        model = builder.finalize(device=self.device)
        np.testing.assert_array_equal(model.test.item_world.numpy(), [0, 1, -1])
        np.testing.assert_array_equal(model.test.item_value.numpy(), [7, 7, 8])

    def test_custom_frequency_registration_methods(self):
        """Test different ways to register custom frequencies."""
        builder = ModelBuilder()

        # Test 1: Register with CustomFrequency (namespace + name)
        builder.add_custom_frequency(ModelBuilder.CustomFrequency(name="freq1", namespace="ns"))
        self.assertIn("ns:freq1", builder.custom_frequencies)

        # Test 2: Register with CustomFrequency object
        builder.add_custom_frequency(ModelBuilder.CustomFrequency(name="freq2", namespace="ns"))
        self.assertIn("ns:freq2", builder.custom_frequencies)

        # Test 3: Register without namespace
        builder.add_custom_frequency(ModelBuilder.CustomFrequency(name="global_freq"))
        self.assertIn("global_freq", builder.custom_frequencies)

        # Test 4: Duplicate registration should be silently ignored (idempotent)
        # ModelBuilder.__init__ auto-registers the canonical ``mujoco:equality_constraint``
        # custom frequency, so take a baseline from a freshly-constructed builder.
        baseline = len(ModelBuilder().custom_frequencies)
        builder.add_custom_frequency(ModelBuilder.CustomFrequency(name="freq1", namespace="ns"))  # Should not raise
        self.assertEqual(len(builder.custom_frequencies), baseline + 3)

    def test_custom_frequency_metadata_names_follow_convention(self):
        """Reject owner and label attributes that do not follow the frequency naming convention."""
        with self.assertRaisesRegex(ValueError, "test:item_articulation"):
            ModelBuilder.CustomFrequency(
                name="item",
                namespace="test",
                articulation_owner_attribute="test:owner",
            )

        with self.assertRaisesRegex(ValueError, "test:item_label"):
            ModelBuilder.CustomFrequency(
                name="item",
                namespace="test",
                label_attribute="test:label",
            )

    def test_custom_frequency_validation_inconsistent_counts(self):
        """Test that inconsistent counts for same custom frequency are handled gracefully with warnings."""
        builder = ModelBuilder()

        # Register custom frequency before adding attributes
        builder.add_custom_frequency(ModelBuilder.CustomFrequency(name="pair", namespace="test"))

        # Declare attributes with same custom frequency
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="pair_a",
                frequency="test:pair",
                dtype=wp.int32,
                namespace="test",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="pair_b",
                frequency="test:pair",
                dtype=wp.int32,
                namespace="test",
            )
        )

        # Add different counts - pair_a has 2 values, pair_b has 1 value
        builder.add_custom_values(**{"test:pair_a": 1})
        builder.add_custom_values(**{"test:pair_a": 2})
        builder.add_custom_values(**{"test:pair_b": 10})  # Only 1 value for pair_b

        # This should now succeed with warnings and pad missing values with defaults
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            model = builder.finalize(device=self.device)

            # Should have warned about pair_a having fewer values (since pair_b expanded the frequency count)
            warning_messages = [str(warning.message) for warning in w]
            self.assertTrue(any("pair_a" in msg and "missing values" in msg.lower() for msg in warning_messages))

        # Verify that arrays were created with correct counts (authoritative count expanded to 3 by pair_b)
        self.assertEqual(len(model.test.pair_a.numpy()), 3)
        self.assertEqual(len(model.test.pair_b.numpy()), 3)

        # Verify values: pair_a should have [1, 2, 0] (padded), pair_b should have [0, 0, 10]
        np.testing.assert_array_equal(model.test.pair_a.numpy(), [1, 2, 0])  # 0 is default for int32
        np.testing.assert_array_equal(model.test.pair_b.numpy(), [0, 0, 10])  # None values replaced with defaults

    def test_custom_frequency_owner_resolver_validates_row_count(self):
        """Reject owner resolver output that does not cover every frequency row."""
        builder = ModelBuilder()
        builder.add_custom_frequency(
            ModelBuilder.CustomFrequency(
                name="item",
                namespace="test",
                articulation_owner_attribute="test:item_articulation",
                articulation_owner_resolver=lambda _builder: [],
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="item_articulation",
                namespace="test",
                frequency="test:item",
                dtype=wp.int32,
                references="articulation",
            )
        )
        builder.add_custom_values(**{"test:item_articulation": -1})

        with self.assertRaisesRegex(ValueError, "returned 0 values, expected 1"):
            builder.finalize(device=self.device)

        with self.subTest("global owner replaces the default"):
            # Reference validation runs on resolved owners, not on the implicit default of 0.
            builder = ModelBuilder()
            builder.add_custom_frequency(
                ModelBuilder.CustomFrequency(
                    name="item",
                    namespace="test",
                    articulation_owner_attribute="test:item_articulation",
                    articulation_owner_resolver=lambda _builder: [-1],
                )
            )
            builder.add_custom_attribute(
                ModelBuilder.CustomAttribute(
                    name="item_articulation",
                    namespace="test",
                    frequency="test:item",
                    dtype=wp.int32,
                    references="articulation",
                )
            )
            builder.add_custom_attribute(
                ModelBuilder.CustomAttribute(name="item_value", namespace="test", frequency="test:item", dtype=wp.int32)
            )
            builder.add_custom_values(**{"test:item_value": 1})
            model = builder.finalize(device=self.device)
            np.testing.assert_array_equal(model.test.item_articulation.numpy(), [-1])

    def test_custom_frequency_add_custom_values_rejects_enum_frequency(self):
        """Test that add_custom_values() rejects enum frequency attributes."""
        builder = ModelBuilder()

        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="body_attr",
                frequency=AttributeFrequency.BODY,
                dtype=wp.float32,
            )
        )

        with self.assertRaises(TypeError) as context:
            builder.add_custom_values(**{"body_attr": 1.0})
        self.assertIn("custom frequency", str(context.exception).lower())

    def test_custom_frequency_multi_world_merging(self):
        """Test custom frequency attributes are correctly offset during add_world() merging."""
        # Create sub-builder with custom frequency attributes
        sub_builder = ModelBuilder()

        # Register custom frequency before adding attributes
        sub_builder.add_custom_frequency(ModelBuilder.CustomFrequency(name="item", namespace="test"))

        sub_builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="item_id",
                frequency="test:item",
                dtype=wp.int32,
                namespace="test",
            )
        )
        sub_builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="item_value",
                frequency="test:item",
                dtype=wp.float32,
                namespace="test",
            )
        )

        # Add items to sub-builder
        sub_builder.add_custom_values(
            **{
                "test:item_id": 100,
                "test:item_value": 1.0,
            }
        )
        sub_builder.add_custom_values(
            **{
                "test:item_id": 200,
                "test:item_value": 2.0,
            }
        )

        # Create main builder and merge sub-builder twice
        main_builder = ModelBuilder()
        main_builder.add_world(sub_builder)  # World 0: items 0, 1
        main_builder.add_world(sub_builder)  # World 1: items 2, 3

        model = main_builder.finalize(device=self.device)

        # Verify merged values
        item_ids = model.test.item_id.numpy()
        item_values = model.test.item_value.numpy()

        self.assertEqual(len(item_ids), 4)
        # Values should be replicated (not offset, since item_id doesn't have references)
        np.testing.assert_array_equal(item_ids, [100, 200, 100, 200])
        np.testing.assert_array_almost_equal(item_values, [1.0, 2.0, 1.0, 2.0], decimal=5)

        # Verify custom frequency count
        self.assertEqual(model.get_custom_frequency_count("test:item"), 4)

    def test_custom_frequency_references_offset(self):
        """Test that custom frequency can be used as references for offsetting."""
        # Create sub-builder
        sub_builder = ModelBuilder()

        # Register custom frequencies before adding attributes
        sub_builder.add_custom_frequency(ModelBuilder.CustomFrequency(name="entity", namespace="test"))
        sub_builder.add_custom_frequency(ModelBuilder.CustomFrequency(name="ref", namespace="test"))

        # Entity attributes
        sub_builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="entity_data",
                frequency="test:entity",
                dtype=wp.int32,
                namespace="test",
            )
        )

        # Reference attribute that references the entity frequency
        sub_builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="ref_to_entity",
                frequency="test:ref",
                dtype=wp.int32,
                namespace="test",
                references="test:entity",  # Reference to custom frequency
            )
        )

        # Add entities
        sub_builder.add_custom_values(**{"test:entity_data": 100})
        sub_builder.add_custom_values(**{"test:entity_data": 200})

        # Add references (index into entity array)
        sub_builder.add_custom_values(**{"test:ref_to_entity": 0})  # References entity 0
        sub_builder.add_custom_values(**{"test:ref_to_entity": 1})  # References entity 1

        # Merge twice
        main_builder = ModelBuilder()
        main_builder.add_world(sub_builder)  # World 0
        main_builder.add_world(sub_builder)  # World 1

        model = main_builder.finalize(device=self.device)

        # Verify entity data is replicated
        entity_data = model.test.entity_data.numpy()
        np.testing.assert_array_equal(entity_data, [100, 200, 100, 200])

        # Verify references are offset by entity count
        refs = model.test.ref_to_entity.numpy()
        # World 0: refs point to 0, 1
        # World 1: refs should be offset by 2 (entity count from world 0), so 2, 3
        np.testing.assert_array_equal(refs, [0, 1, 2, 3])

    def test_custom_frequency_reference_value_transformer(self):
        """Remap row-dependent references with one batch transformer call per copied builder."""
        calls = []

        def remap(values, context):
            calls.append((list(values), list(context["row_indices"]), context["world"]))
            kinds = context["builder"].custom_attributes["test:target_kind"].values
            offsets = {0: context["entity_offsets"]["body"], 1: context["entity_offsets"]["shape"]}
            return [None if value is None else value + offsets[kinds[row]] for row, value in enumerate(values)]

        sub_builder = ModelBuilder()
        sub_builder.add_custom_frequency(ModelBuilder.CustomFrequency(name="target", namespace="test"))
        sub_builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(name="target_kind", frequency="test:target", dtype=wp.int32, namespace="test")
        )
        sub_builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="target_index",
                frequency="test:target",
                dtype=wp.int32,
                default=-1,
                namespace="test",
                reference_value_transformer=remap,
            )
        )
        body = sub_builder.add_body(mass=1.0)
        shape0 = sub_builder.add_shape_sphere(body, radius=0.1)
        shape1 = sub_builder.add_shape_sphere(body, radius=0.1)
        sub_builder.add_custom_values(**{"test:target_kind": 1})
        sub_builder.add_custom_values(**{"test:target_kind": 0, "test:target_index": body})
        sub_builder.add_custom_values(**{"test:target_kind": 1, "test:target_index": shape1})

        main_builder = ModelBuilder()
        main_builder.add_world(sub_builder)
        main_builder.add_world(sub_builder)
        model = main_builder.finalize(device=self.device)

        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0], ([None, body, shape1], [0, 1, 2], 0))
        self.assertEqual(calls[1][2], 1)
        np.testing.assert_array_equal(model.test.target_index.numpy(), [-1, body, shape1, -1, body + 1, shape1 + 2])
        self.assertEqual((body, shape0, shape1), (0, 0, 1))

        def prefix_reference(values, context):
            return [f"{context['label_prefix']}/{value}" for value in values]

        sub_builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="target_label",
                frequency="test:target",
                dtype=str,
                default="",
                namespace="test",
                values=["a", "b", "c"],
                reference_value_transformer=prefix_reference,
            )
        )
        sub_builder.custom_frequencies["test:target"].label_attribute = "test:target_label"
        replicated = ModelBuilder()
        sequential = ModelBuilder()
        prefixes = ["left", "right"]
        replicated.replicate(sub_builder, 2, label_prefixes=prefixes)
        for prefix in prefixes:
            sequential.add_world(sub_builder, label_prefix=prefix)
        expected = sequential.finalize(device=self.device)
        actual = replicated.finalize(device=self.device)
        self.assertEqual(actual.test.target_label, expected.test.target_label)
        self.assertEqual(actual.test.target_label[:3], ["left/left/a", "left/left/b", "left/left/c"])

    def test_custom_frequency_reference_value_transformer_length_mismatch(self):
        """Reject a reference transformer that drops rows."""
        sub_builder = ModelBuilder()
        sub_builder.add_custom_frequency(ModelBuilder.CustomFrequency(name="target", namespace="test"))
        sub_builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="target_index",
                frequency="test:target",
                dtype=wp.int32,
                namespace="test",
                reference_value_transformer=lambda values, _context: values[:-1],
            )
        )
        sub_builder.add_custom_values(**{"test:target_index": 0})

        with self.assertRaisesRegex(ValueError, "returned 0 values, expected 1"):
            ModelBuilder().add_builder(sub_builder)

    def test_reference_transformer_rejects_builtin_references(self):
        """A transformer must not silently override a declared reference type."""
        with self.assertRaisesRegex(ValueError, "references.*reference_value_transformer"):
            ModelBuilder.CustomAttribute(
                name="target",
                frequency=AttributeFrequency.BODY,
                dtype=wp.int32,
                references="body",
                reference_value_transformer=lambda values, _context: values,
            )

    def test_custom_frequency_unknown_references_raises_error(self):
        """Test that unknown references value raises ValueError during add_world."""
        sub_builder = ModelBuilder()
        # Register custom frequency before adding attributes
        sub_builder.add_custom_frequency(ModelBuilder.CustomFrequency(name="item", namespace="test"))
        sub_builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="bad_ref",
                frequency="test:item",
                dtype=wp.int32,
                namespace="test",
                references="shapes",  # Typo: should be "shape"
            )
        )
        sub_builder.add_custom_values(**{"test:bad_ref": 0})

        main_builder = ModelBuilder()
        with self.assertRaisesRegex(ValueError, "Unknown references value 'shapes'"):
            main_builder.add_world(sub_builder)

    def test_custom_frequency_different_frequencies_independent(self):
        """Test that different custom frequencies are independent."""
        builder = ModelBuilder()

        # Register custom frequencies before adding attributes
        builder.add_custom_frequency(ModelBuilder.CustomFrequency(name="type_a", namespace="test"))
        builder.add_custom_frequency(ModelBuilder.CustomFrequency(name="type_b", namespace="test"))

        # Two different custom frequencies
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="type_a_data",
                frequency="test:type_a",
                dtype=wp.int32,
                namespace="test",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="type_b_data",
                frequency="test:type_b",
                dtype=wp.int32,
                namespace="test",
            )
        )

        # Add different counts for each frequency
        builder.add_custom_values(**{"test:type_a_data": 1})
        builder.add_custom_values(**{"test:type_a_data": 2})
        builder.add_custom_values(**{"test:type_a_data": 3})

        builder.add_custom_values(**{"test:type_b_data": 10})

        model = builder.finalize(device=self.device)

        # Verify independent counts
        type_a = model.test.type_a_data.numpy()
        type_b = model.test.type_b_data.numpy()

        self.assertEqual(len(type_a), 3)
        self.assertEqual(len(type_b), 1)

        self.assertEqual(model.get_custom_frequency_count("test:type_a"), 3)
        self.assertEqual(model.get_custom_frequency_count("test:type_b"), 1)

    def test_custom_frequency_empty(self):
        """Test that empty custom frequency attributes don't create arrays."""
        builder = ModelBuilder()

        # Register custom frequency before adding attributes
        builder.add_custom_frequency(ModelBuilder.CustomFrequency(name="empty", namespace="test"))

        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="empty_attr",
                frequency="test:empty",
                dtype=wp.int32,
                namespace="test",
            )
        )

        model = builder.finalize(device=self.device)

        # Empty frequency shouldn't create a namespace or attribute
        self.assertFalse(hasattr(model, "test"))
        self.assertEqual(model.get_custom_frequency_count("test:empty"), 0)

    def test_merge_empty_reference_frequency(self):
        """Keep empty reference declarations without adding rows or losing populated defaults."""
        sources = []
        for tags in ((), (10, 20)):
            source = ModelBuilder()
            source.add_body(mass=1.0)
            source.add_custom_frequency(ModelBuilder.CustomFrequency(name="sensor"))
            source.add_custom_attribute(
                ModelBuilder.CustomAttribute(name="sensor_tag", frequency="sensor", dtype=wp.int32)
            )
            for tag in tags:
                source.add_custom_values(sensor_tag=tag)
            # Both sources have no explicit references; only one has sensor rows.
            source.add_custom_attribute(
                ModelBuilder.CustomAttribute(
                    name="sensor_body",
                    frequency="sensor",
                    dtype=wp.int32,
                    references=AttributeFrequency.BODY,
                    default=0,
                )
            )
            sources.append(source)
        empty, populated = sources

        for method in ("add_builder", "replicate"):
            with self.subTest(method=method):
                builder = ModelBuilder()
                for source in (empty, populated, empty, populated):
                    if method == "add_builder":
                        builder.add_builder(source)
                    else:
                        builder.replicate(source, 1)
                    self.assertIn("sensor", builder.custom_frequencies)
                    self.assertIn("sensor_body", builder.custom_attributes)
                    if builder.body_count == 1:
                        self.assertEqual(builder.custom_attributes["sensor_body"].values, [])
                model = builder.finalize(device=self.device)
                self.assertEqual(model.get_custom_frequency_count("sensor"), 4)
                np.testing.assert_array_equal(model.sensor_tag.numpy(), [10, 20, 10, 20])
                np.testing.assert_array_equal(model.sensor_body.numpy(), [1, 1, 3, 3])
        for source in sources:
            self.assertEqual(source.custom_attributes["sensor_body"].values, [])

    def test_merge_unused_reference_registered_later(self):
        """Allow unused reference declarations, then validate and offset their rows."""
        for method in ("add_builder", "replicate"):
            with self.subTest(method=method):
                source = ModelBuilder()
                source.add_custom_frequency(ModelBuilder.CustomFrequency(name="sensor"))
                source.add_custom_attribute(
                    ModelBuilder.CustomAttribute(name="sensor_tag", frequency="sensor", dtype=wp.int32)
                )
                source.add_custom_attribute(
                    ModelBuilder.CustomAttribute(
                        name="sensor_target", frequency="sensor", dtype=wp.int32, references="marker", default=0
                    )
                )
                builder = ModelBuilder()
                merge = getattr(builder, method)
                args = (source,) if method == "add_builder" else (source, 1)
                for _ in range(3):
                    merge(*args)
                model = builder.finalize(device="cpu")
                self.assertEqual(model.get_custom_frequency_count("sensor"), 0)
                self.assertFalse(hasattr(model, "sensor_target"))

                # Adding a row must invalidate the deferred check, even when
                # the reference itself still has only a default value.
                source.add_custom_values(sensor_tag=10)
                with self.assertRaisesRegex(ValueError, "Unknown references value 'marker'"):
                    merge(*args)

                source.add_custom_frequency(ModelBuilder.CustomFrequency(name="marker"))
                source.add_custom_attribute(
                    ModelBuilder.CustomAttribute(name="marker_tag", frequency="marker", dtype=wp.int32)
                )
                source.add_custom_values(marker_tag=20)
                merge(*args)
                merge(*args)
                model = builder.finalize(device="cpu")
                np.testing.assert_array_equal(model.sensor_target.numpy(), [0, 1])
                np.testing.assert_array_equal(model.sensor_tag.numpy(), [10, 10])
                np.testing.assert_array_equal(model.marker_tag.numpy(), [20, 20])

    def test_custom_frequency_unknown_raises_keyerror(self):
        """Test that get_custom_frequency_count raises KeyError for unknown frequencies."""
        builder = ModelBuilder()
        # Register custom frequency before adding attributes
        builder.add_custom_frequency(ModelBuilder.CustomFrequency(name="known", namespace="test"))
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="item",
                frequency="test:known",
                dtype=wp.int32,
                namespace="test",
            )
        )
        model = builder.finalize(device=self.device)

        # Known frequency works
        self.assertEqual(model.get_custom_frequency_count("test:known"), 0)

        # Unknown frequency raises KeyError
        with self.assertRaisesRegex(KeyError, "unknown"):
            model.get_custom_frequency_count("test:unknown")

    def test_custom_frequency_articulation_view_rejects_unscoped_rows(self):
        """Reject custom-frequency rows without articulation ownership."""

        builder = ModelBuilder()

        # Create an articulation
        body = builder.add_link(mass=1.0)
        joint = builder.add_joint_free(child=body)
        builder.add_articulation([joint], label="robot")

        # Register custom frequency before adding attributes
        builder.add_custom_frequency(ModelBuilder.CustomFrequency(name="item"))

        # Add a custom string frequency attribute (no namespace for simpler access)
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="item_data",
                frequency="item",  # Custom string frequency
                dtype=wp.int32,
            )
        )
        builder.add_custom_values(**{"item_data": 42})

        model = builder.finalize(device=self.device)

        # Create ArticulationView
        view = ArticulationView(model, "robot")

        # Accessing a custom string frequency attribute should raise AttributeError
        with self.assertRaises(AttributeError) as context:
            view._get_attribute_array("item_data", model)

        self.assertIn("custom frequency", str(context.exception).lower())
        self.assertIn("item", str(context.exception))

    def test_custom_frequency_articulation_view_uses_declared_owners(self):
        """Expose every attribute whose custom frequency declares articulation owners."""
        robot = ModelBuilder()
        body = robot.add_link(mass=1.0)
        joint = robot.add_joint_revolute(parent=-1, child=body)
        robot.add_articulation([joint], label="robot")

        def resolve_item_owners(builder: ModelBuilder) -> list[int]:
            item_joints = builder.custom_attributes["test:item_joint"].values
            return [int(builder.joint_articulation[int(item_joint)]) for item_joint in item_joints]

        robot.add_custom_frequency(
            ModelBuilder.CustomFrequency(
                name="item",
                namespace="test",
                articulation_owner_attribute="test:item_articulation",
                articulation_owner_resolver=resolve_item_owners,
                label_attribute="test:item_label",
            )
        )
        robot.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="item_articulation",
                namespace="test",
                frequency="test:item",
                dtype=wp.int32,
                references="articulation",
            )
        )
        robot.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="item_joint",
                namespace="test",
                frequency="test:item",
                dtype=wp.int32,
                references="joint",
            )
        )
        robot.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="item_label",
                namespace="test",
                frequency="test:item",
                dtype=str,
            )
        )
        robot.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="item_value",
                namespace="test",
                frequency="test:item",
                dtype=wp.float32,
            )
        )
        robot.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="item_control",
                namespace="test",
                frequency="test:item",
                assignment=AttributeAssignment.CONTROL,
                dtype=wp.float32,
            )
        )
        robot.add_custom_values(
            **{
                "test:item_joint": joint,
                "test:item_label": "tool/item",
                "test:item_value": 42.0,
                "test:item_control": 3.0,
            }
        )

        world = ModelBuilder()
        world.add_builder(robot, label_prefix="left")
        world.add_builder(robot, label_prefix="right")
        scene = ModelBuilder()
        scene.replicate(world, copy_count=2)
        model = scene.finalize(device=self.device)
        control = model.control()

        view = ArticulationView(model, "*/robot")
        self.assertEqual(view.custom_frequency_counts["test:item"], 1)
        self.assertEqual(view.custom_frequency_labels["test:item"], ["item"])
        np.testing.assert_array_equal(model.custom_frequency_articulation["test:item"].numpy(), [0, 1, 2, 3])
        np.testing.assert_array_equal(model.test.item_joint.numpy(), [0, 1, 2, 3])
        self.assertEqual(
            model.test.item_label,
            ["left/tool/item", "right/tool/item", "left/tool/item", "right/tool/item"],
        )
        np.testing.assert_allclose(view.get_attribute("test.item_value", model).numpy(), 42.0)
        np.testing.assert_allclose(view.get_attribute("test.item_control", control).numpy(), 3.0)

        values = np.arange(4, dtype=np.float32).reshape(2, 2, 1)
        view.set_attribute("test.item_control", control, values)
        np.testing.assert_allclose(view.get_attribute("test.item_control", control).numpy(), values)

    def test_custom_frequency_articulation_view_handles_sparse_rows(self):
        """Expose non-contiguous rows owned by one articulation."""
        builder = ModelBuilder()
        body = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
        joint = builder.add_joint_revolute(parent=-1, child=body)
        builder.add_articulation([joint], label="robot")
        builder.add_custom_frequency(
            ModelBuilder.CustomFrequency(
                name="item",
                namespace="test",
                articulation_owner_attribute="test:item_articulation",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="item_articulation",
                namespace="test",
                frequency="test:item",
                dtype=wp.int32,
                references="articulation",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="item_value",
                namespace="test",
                frequency="test:item",
                dtype=wp.float32,
            )
        )

        for owner, value in ((0, 10.0), (-1, 20.0), (0, 30.0)):
            builder.add_custom_values(
                **{
                    "test:item_articulation": owner,
                    "test:item_value": value,
                }
            )

        model = builder.finalize(device=self.device)
        view = ArticulationView(model, "robot")

        self.assertEqual(view.custom_frequency_counts["test:item"], 2)
        self.assertEqual(view.frequency_layouts["test:item"].value_count, 3)
        np.testing.assert_allclose(view.get_attribute("test.item_value", model).numpy(), [[[10.0, 30.0]]])

        view.set_attribute("test.item_value", model, np.array([[[11.0, 31.0]]], dtype=np.float32))
        np.testing.assert_allclose(model.test.item_value.numpy(), [11.0, 20.0, 31.0])

    def test_once_reference_defaults_preserve_destination(self):
        """Keep a global reference unless the source explicitly overrides it."""
        source = ModelBuilder()
        source.add_body()
        source.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="root_body",
                dtype=wp.int32,
                frequency=AttributeFrequency.ONCE,
                references="body",
                default=0,
            )
        )
        self.assertEqual(source.custom_attributes["root_body"].references, "body")
        for values, expected in ((None, 2), ({}, 0), ({0: 1}, 1)):
            with self.subTest(destination_values=values):
                scene = ModelBuilder()
                scene.add_body()
                scene.add_body()
                if values is not None:
                    scene.add_custom_attribute(
                        ModelBuilder.CustomAttribute(
                            name="root_body",
                            dtype=wp.int32,
                            frequency=AttributeFrequency.ONCE,
                            references=AttributeFrequency.BODY,
                            default=0,
                            values=values.copy(),
                        )
                    )
                scene.add_builder(source)
                scene.replicate(source, 2)
                model = scene.finalize(device=self.device)
                np.testing.assert_array_equal(model.root_body.numpy(), [expected])

        source.custom_attributes["root_body"].values[0] = 0
        scene.add_builder(source)
        np.testing.assert_array_equal(scene.finalize(device=self.device).root_body.numpy(), [5])

    def test_world_frequency_merge_add_world(self):
        """Copy world rows, and write a global merge to the global-world entry instead of world 0."""
        sub = ModelBuilder()
        sub.add_body()
        sub.add_body()
        sub.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="world_data",
                dtype=wp.int32,
                frequency=AttributeFrequency.WORLD,
                namespace="test",
                default=-999,
            )
        )
        # Manually set value at index 0 for the sub-builder's world
        sub.custom_attributes["test:world_data"].values = {0: 42}

        ground = ModelBuilder()
        ground.add_body()
        ground.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="world_data",
                dtype=wp.int32,
                frequency=AttributeFrequency.WORLD,
                namespace="test",
                default=-999,
            )
        )
        # Ground's own world entry describes its entities, which become global.
        ground.custom_attributes["test:world_data"].values = {0: 7}
        for builder in (sub, ground):
            builder.add_custom_attribute(
                ModelBuilder.CustomAttribute(
                    name="world_root_body",
                    dtype=wp.int32,
                    frequency=AttributeFrequency.WORLD,
                    references="body",
                    default=0,
                )
            )
        for method in ("add_world", "replicate"):
            with self.subTest(method=method):
                main = ModelBuilder()
                if method == "add_world":
                    main.add_world(sub)
                    main.add_world(sub)
                else:
                    main.replicate(sub, 2)
                main.add_builder(ground)
                # A second global merge keeps the global entry rather than its own reference default.
                main.add_builder(ground)
                model = main.finalize(device=self.device)
                self.assertEqual(model.world_count, 2)
                # The global merge writes only the global-world entry, which follows the local
                # worlds; ground's root-body default references its own body 4.
                np.testing.assert_array_equal(model.test.world_data.numpy(), [42, 42, 7])
                np.testing.assert_array_equal(model.world_root_body.numpy(), [0, 2, 4])

        # A merge places all source entities in one world: agreeing source values merge, and
        # different ones raise before any entity is copied.
        sub.custom_attributes["test:world_data"].values = {0: 5, 1: 5}
        merged = ModelBuilder()
        merged.add_builder(sub)
        np.testing.assert_array_equal(merged.finalize(device=self.device).test.world_data.numpy(), [5, 5])
        sub.custom_attributes["test:world_data"].values = {-1: 5, 1: 6}
        rejected = ModelBuilder()
        with self.assertRaisesRegex(ValueError, "different values for source worlds \\[-1, 1\\]"):
            rejected.add_world(sub)
        self.assertEqual((rejected.body_count, rejected.world_count), (0, 0))

    def test_custom_attribute_model_finalizer_rejects_conflicting_registration(self):
        builder = ModelBuilder()

        def finalizer_a(_builder, _model, _custom_attr):
            pass

        def finalizer_b(_builder, _model, _custom_attr):
            pass

        builder._add_custom_attribute_model_finalizer("test:value", finalizer_a)
        builder._add_custom_attribute_model_finalizer("test:value", finalizer_a)

        with self.assertRaisesRegex(ValueError, "test:value"):
            builder._add_custom_attribute_model_finalizer("test:value", finalizer_b)

    def test_add_builder_rejects_conflicting_custom_attribute_model_finalizers(self):
        main = ModelBuilder()
        sub = ModelBuilder()

        def finalizer_a(_builder, _model, _custom_attr):
            pass

        def finalizer_b(_builder, _model, _custom_attr):
            pass

        main._add_custom_attribute_model_finalizer("test:value", finalizer_a)
        sub._add_custom_attribute_model_finalizer("test:value", finalizer_b)

        with self.assertRaisesRegex(ValueError, "test:value"):
            main.add_builder(sub)

    def test_transform_value_list_and_sentinel_shape_refs(self):
        """Preserve negative shape references across supported integer-vector inputs."""
        main = ModelBuilder()

        # Register custom frequency before adding attributes
        main.add_custom_frequency(ModelBuilder.CustomFrequency(name="pair", namespace="test"))

        # Declare a custom frequency attribute with shape references
        main.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="pair_geoms",
                dtype=wp.vec2i,
                frequency="test:pair",
                namespace="test",
                references="shape",
            )
        )

        # Create sub-builder with a shape and pair data
        sub = ModelBuilder()
        # Register custom frequency before adding attributes
        sub.add_custom_frequency(ModelBuilder.CustomFrequency(name="pair", namespace="test"))
        sub.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="pair_geoms",
                dtype=wp.vec2i,
                frequency="test:pair",
                namespace="test",
                references="shape",
            )
        )
        body = sub.add_body(mass=1.0)
        sub.add_shape_sphere(body, radius=0.1)  # shape 0
        for value in ([0, -1], (0, -1), wp.vec2i(0, -1), np.array([0, -1], dtype=np.int32)):
            sub.add_custom_values(**{"test:pair_geoms": value})

        # Add main's own shape first
        main_body = main.add_body(mass=1.0)
        main.add_shape_sphere(main_body, radius=0.1)  # shape 0 in main

        # Merge sub as new world - shape offset should be 1
        main.add_world(sub)

        model = main.finalize(device=self.device)
        arr = model.test.pair_geoms.numpy()

        np.testing.assert_array_equal(arr, [[1, -1], [1, -1], [1, -1], [1, -1]])

    def test_merge_custom_attribute_default_only_no_crash(self):
        """Test add_builder does not crash when sub-builder has default-only attribute (no overrides)."""
        # Sub-builder declares a BODY-frequency custom attribute with default but no overrides
        sub = ModelBuilder()
        sub.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="foo",
                frequency=AttributeFrequency.BODY,
                dtype=wp.int32,
                default=7,
                namespace="ns",
            )
        )
        sub.add_body()  # no custom override for 'ns:foo'

        # Main builder merges sub-builder as a new world
        main = ModelBuilder()
        main.add_world(sub)

        # Should not raise; should build an array of size == body_count with default 7
        model = main.finalize(device=self.device)
        arr = model.ns.foo.numpy().tolist()
        self.assertEqual(len(arr), model.body_count)
        self.assertTrue(all(v == 7 for v in arr))

    def test_build_array_half_precision_dtypes(self):
        """Ensure bfloat16 and float16 CustomAttribute.build_array preserve numeric values."""
        vec2bf = wp.types.vector(2, wp.bfloat16)
        vec2h = wp.types.vector(2, wp.float16)

        bf16_enum = ModelBuilder.CustomAttribute(
            name="bf16_val",
            dtype=wp.bfloat16,
            frequency=AttributeFrequency.BODY,
            default=1.0,
            values={0: 2.0},
        )
        bf16_enum_arr = bf16_enum.build_array(2, device=self.device)
        np.testing.assert_allclose([float(x) for x in bf16_enum_arr.list()], [2.0, 1.0], atol=1e-2)

        bf16_cf = ModelBuilder.CustomAttribute(
            name="bf16_cf",
            dtype=wp.bfloat16,
            frequency="test:bf16_freq",
            default=1.0,
            values=[2.0, None],
        )
        bf16_cf_arr = bf16_cf.build_array(2, device=self.device)
        np.testing.assert_allclose([float(x) for x in bf16_cf_arr.list()], [2.0, 1.0], atol=1e-2)

        vec2bf_attr = ModelBuilder.CustomAttribute(
            name="vec2bf_val",
            dtype=vec2bf,
            frequency=AttributeFrequency.BODY,
            default=[1.0, 3.0],
            values={0: [2.0, 4.0]},
        )
        vec2bf_arr = vec2bf_attr.build_array(2, device=self.device)
        np.testing.assert_allclose(
            [[float(y) for y in x] for x in vec2bf_arr.list()], [[2.0, 4.0], [1.0, 3.0]], atol=1e-2
        )

        f16_attr = ModelBuilder.CustomAttribute(
            name="f16_val",
            dtype=wp.float16,
            frequency=AttributeFrequency.BODY,
            default=1.0,
            values={0: 2.0},
        )
        np.testing.assert_allclose(f16_attr.build_array(2, device=self.device).numpy(), [2.0, 1.0], atol=1e-3)

        vec2h_attr = ModelBuilder.CustomAttribute(
            name="vec2h_val",
            dtype=vec2h,
            frequency=AttributeFrequency.BODY,
            default=vec2h(1.0, 3.0),
            values={0: vec2h(2.0, 4.0)},
        )
        np.testing.assert_allclose(
            vec2h_attr.build_array(2, device=self.device).numpy(), [[2.0, 4.0], [1.0, 3.0]], atol=1e-3
        )

    def test_build_array_mixed_warp_value_rows(self):
        """Warp value objects mixed with other row types keep their component values and shape."""
        vec2bf = wp.types.vector(2, wp.bfloat16)
        cases = (
            # Half-precision objects next to lists, which NumPy read as bit patterns before Warp 1.20.
            (wp.vec2h, {0: wp.vec2h(1.0, 2.0), 1: [3.0, 4.0]}, [[1.0, 2.0], [3.0, 4.0], [0.0, 0.0]]),
            # Objects of another Warp type than the attribute dtype.
            (wp.vec3f, {0: wp.vec3h(1.5, 2.0, 3.0), 2: (4.0, 5.0, 6.0)}, [[1.5, 2.0, 3.0], [0.0] * 3, [4.0, 5.0, 6.0]]),
            # Matrices next to nested lists, which NumPy read as flat rows.
            (
                wp.mat22,
                {0: wp.mat22(1.0, 2.0, 3.0, 4.0), 1: [[5.0, 6.0], [7.0, 8.0]]},
                [[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]], [[0.0, 0.0], [0.0, 0.0]]],
            ),
            # Flat matrix rows next to default rows and Warp matrices.
            (
                wp.mat22,
                {0: [1.0, 2.0, 3.0, 4.0], 2: wp.mat22(5.0, 6.0, 7.0, 8.0)},
                [[[1.0, 2.0], [3.0, 4.0]], [[0.0, 0.0], [0.0, 0.0]], [[5.0, 6.0], [7.0, 8.0]]],
            ),
            # The default identity quaternion is not a wp.quath object.
            (wp.quath, {0: [0.0, 1.0, 0.0, 0.0]}, [[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]]),
            # bfloat16 rows take the general path.
            (vec2bf, {0: vec2bf(1.5, 2.0), 1: [3.0, 4.0]}, [[1.5, 2.0], [3.0, 4.0], [0.0, 0.0]]),
        )
        for dtype, values, expected in cases:
            with self.subTest(dtype=dtype):
                for frequency, stored in (
                    (AttributeFrequency.BODY, values),
                    ("test:rows", [values.get(i) for i in range(len(expected))]),
                ):
                    attr = ModelBuilder.CustomAttribute(name="x", dtype=dtype, frequency=frequency, values=stored)
                    arr = attr.build_array(len(expected), device=self.device)
                    if dtype is vec2bf:
                        # bfloat16 arrays have no NumPy counterpart; read their elements.
                        result = [[float(v) for v in row] for row in arr.list()]
                    else:
                        result = arr.numpy()
                    np.testing.assert_allclose(result, expected)

    def test_build_array_world_global_singleton_sequence(self):
        """Ensure singleton sequence global WORLD values preserve their trailing dimension."""
        attr = ModelBuilder.CustomAttribute(
            name="world_seq",
            dtype=wp.float32,
            frequency=AttributeFrequency.WORLD,
            default=0.0,
            values={-1: [4.0]},
        )
        arr = attr.build_array(3, device=self.device)
        self.assertEqual(arr.shape, (3, 1))
        np.testing.assert_allclose(arr.numpy(), [[4.0], [4.0], [4.0]])

        ref_attr = ModelBuilder.CustomAttribute(
            name="world_ref_seq",
            dtype=wp.float32,
            frequency=AttributeFrequency.WORLD,
            references="body",
            default=[0.0],
            values={-1: [4.0]},
        )
        ref_arr = ref_attr.build_array(3, device=self.device)
        self.assertEqual(ref_arr.shape, (3, 1))
        np.testing.assert_allclose(ref_arr.numpy(), [[0.0], [0.0], [4.0]])

    def test_build_array_nested_vector_rows(self):
        """Preserve the extra array dimension in nested vector defaults and overrides."""
        row = [[4.0, 5.0, 6.0]]
        attr = ModelBuilder.CustomAttribute(
            name="nested_vector",
            dtype=wp.vec3,
            frequency=AttributeFrequency.WORLD,
            default=row,
            values={0: [[1.0, 2.0, 3.0]]},
        )
        arr = attr.build_array(2, device=self.device)
        self.assertEqual(arr.shape, (2, 1))
        np.testing.assert_array_equal(arr.numpy(), [[[1.0, 2.0, 3.0]], row])

        attr.default = wp.vec3(0.0)
        attr.values = {-1: row}
        arr = attr.build_array(2, device=self.device)
        self.assertEqual(arr.shape, (2, 1))
        np.testing.assert_array_equal(arr.numpy(), [row, row])

    def test_build_array_ignores_unmatched_override_keys(self):
        """Keep dictionary row matching for keys that cannot be narrowed to integers."""
        for key in (2**64, 1.5):
            with self.subTest(key=key):
                attr = ModelBuilder.CustomAttribute(
                    name="sparse_override",
                    dtype=wp.float32,
                    frequency=AttributeFrequency.BODY,
                    default=0.0,
                    values={0: 4.0, key: 9.0},
                )
                np.testing.assert_array_equal(attr.build_array(2, device=self.device).numpy(), [4.0, 0.0])

    @staticmethod
    def _add_world_item_frequency(
        builder: ModelBuilder, namespace: str | None = "test", **world_overrides
    ) -> tuple[str, str]:
        """Register an ``item`` frequency that declares a world attribute; return its world and value keys."""
        prefix = f"{namespace}:" if namespace else ""
        builder.add_custom_frequency(
            ModelBuilder.CustomFrequency(name="item", namespace=namespace, world_attribute=f"{prefix}item_world")
        )
        world_spec = {"dtype": wp.int32, "references": "world", **world_overrides}
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="item_world", frequency=f"{prefix}item", namespace=namespace, **world_spec
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="item_value", frequency=f"{prefix}item", namespace=namespace, dtype=wp.int32
            )
        )
        return f"{prefix}item_world", f"{prefix}item_value"

    def test_custom_frequency_world_attribute_publishes_world_starts(self):
        """Publish per-world starts and counts for frequencies that declare a world attribute."""
        template = ModelBuilder()
        _world_key, value_key = self._add_world_item_frequency(template)
        template.add_custom_values(**{value_key: 1})
        template.add_custom_values(**{value_key: 2})
        self._add_world_item_frequency(template, namespace=None)

        main = ModelBuilder()
        self._add_world_item_frequency(main)
        main.add_custom_values(**{value_key: 0})
        main.replicate(template, 2)
        main.add_world(template)
        main.add_custom_values(**{value_key: 3})

        model = main.finalize(device=self.device)
        self.assertEqual(model.test.item_count, 8)
        np.testing.assert_array_equal(model.test.item_world.numpy(), [-1, 0, 0, 1, 1, 2, 2, -1])
        # [leading globals, world 0 end, world 1 end, world 2 end (trailing-global start), total]
        np.testing.assert_array_equal(model.test.item_world_start.numpy(), [1, 3, 5, 7, 8])
        self.assertEqual(model.test.item_world_start.dtype, wp.int32)

        # A frequency without a namespace publishes on the model and still does so with zero rows.
        self.assertEqual(model.item_count, 0)
        np.testing.assert_array_equal(model.item_world_start.numpy(), [0, 0, 0, 0, 0])
        self.assertFalse(hasattr(model, "item_world"))

    def test_custom_frequency_world_attribute_validates_world_ordering(self):
        """Reject out-of-range or unordered world indices of frequencies that declare a world attribute."""
        cases = {
            "out of range": ([0, 2], "Invalid world index in test:item_world"),
            "decreasing": ([1, 0], "test:item_world"),
            "global in middle": ([0, -1, 1], "Invalid world ordering in test:item_world"),
        }
        for name, (worlds, message) in cases.items():
            with self.subTest(name):
                builder = ModelBuilder()
                world_key, _value_key = self._add_world_item_frequency(builder)
                for _ in range(2):
                    builder.begin_world()
                    builder.add_body()
                    builder.end_world()
                builder.add_custom_values_batch([{world_key: world} for world in worlds])
                with self.assertRaisesRegex(ValueError, message):
                    builder.finalize(device=self.device)

        # Ordering is only enforced for frequencies that opt in through ``world_attribute``.
        builder = ModelBuilder()
        builder.add_custom_frequency(ModelBuilder.CustomFrequency(name="item", namespace="test"))
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="item_world", frequency="test:item", namespace="test", dtype=wp.int32, references="world"
            )
        )
        for _ in range(2):
            builder.begin_world()
            builder.add_body()
            builder.end_world()
        builder.add_custom_values_batch([{"test:item_world": 1}, {"test:item_world": 0}])
        model = builder.finalize(device=self.device)
        np.testing.assert_array_equal(model.test.item_world.numpy(), [1, 0])
        self.assertFalse(hasattr(model.test, "item_world_start"))

    def test_custom_frequency_publish_empty(self):
        """Publish zero-length arrays for an empty frequency only when it opts in."""
        for publish_empty in (False, True):
            with self.subTest(publish_empty=publish_empty):
                builder = ModelBuilder()
                builder.add_custom_frequency(
                    ModelBuilder.CustomFrequency(name="item", namespace="test", publish_empty=publish_empty)
                )
                builder.add_custom_attribute(
                    ModelBuilder.CustomAttribute(
                        name="item_point", frequency="test:item", namespace="test", dtype=wp.vec3
                    )
                )
                model = builder.finalize(device=self.device)
                if publish_empty:
                    self.assertEqual(model.test.item_point.shape, (0,))
                    self.assertEqual(model.test.item_point.dtype, wp.vec3)
                else:
                    self.assertFalse(hasattr(model, "test") and hasattr(model.test, "item_point"))

        builder = ModelBuilder()
        builder.add_custom_frequency(ModelBuilder.CustomFrequency(name="item", namespace="test"))
        with self.assertRaisesRegex(ValueError, "already registered"):
            builder.add_custom_frequency(
                ModelBuilder.CustomFrequency(name="item", namespace="test", publish_empty=True)
            )

    def test_custom_frequency_world_attribute_rejects_invalid_declarations(self):
        """Reject world attributes with the wrong name, frequency, assignment, dtype, or references."""
        with self.assertRaisesRegex(ValueError, "test:item_world"):
            ModelBuilder.CustomFrequency(name="item", namespace="test", world_attribute="test:world")
        # The world and publish options are keyword-only.
        with self.assertRaises(TypeError):
            ModelBuilder.CustomFrequency("item", "test", None, None, None, None, None, "test:item_world")

        builder = ModelBuilder()
        builder.add_custom_frequency(
            ModelBuilder.CustomFrequency(name="item", namespace="test", world_attribute="test:item_world")
        )
        with self.assertRaisesRegex(ValueError, "already registered"):
            builder.add_custom_frequency(ModelBuilder.CustomFrequency(name="item", namespace="test"))
        with self.assertRaisesRegex(ValueError, "unknown world attribute 'test:item_world'"):
            builder.finalize(device=self.device)

        cases = {
            "dtype": ({"dtype": wp.float32}, "dtype wp.int32"),
            "unsigned dtype": ({"dtype": wp.uint8}, "dtype wp.int32"),
            "narrow dtype": ({"dtype": wp.int8}, "dtype wp.int32"),
            "references": ({"references": None}, "references='world'"),
            "assignment": ({"assignment": AttributeAssignment.STATE}, "assigned to Model"),
        }
        for name, (overrides, message) in cases.items():
            with self.subTest(name):
                builder = ModelBuilder()
                self._add_world_item_frequency(builder, **overrides)
                with self.assertRaisesRegex(ValueError, message):
                    builder.finalize(device=self.device)

        with self.subTest("frequency"):
            builder = ModelBuilder()
            builder.add_custom_frequency(
                ModelBuilder.CustomFrequency(name="item", namespace="test", world_attribute="test:item_world")
            )
            builder.add_custom_frequency(ModelBuilder.CustomFrequency(name="other", namespace="test"))
            builder.add_custom_attribute(
                ModelBuilder.CustomAttribute(
                    name="item_world", frequency="test:other", namespace="test", dtype=wp.int32, references="world"
                )
            )
            with self.assertRaisesRegex(ValueError, "uses frequency 'test:other'"):
                builder.finalize(device=self.device)

        with self.subTest("name collision"):
            builder = ModelBuilder()
            self._add_world_item_frequency(builder)
            builder.add_custom_attribute(
                ModelBuilder.CustomAttribute(
                    name="item_count", frequency=AttributeFrequency.ONCE, namespace="test", dtype=wp.int32
                )
            )
            with self.assertRaisesRegex(ValueError, r"model\.test\.item_count"):
                builder.finalize(device=self.device)

        with self.subTest("nullable model field"):
            builder = ModelBuilder()
            self._add_world_item_frequency(builder, namespace="particle_grid")
            with self.assertRaisesRegex(ValueError, "model.particle_grid is not an attribute namespace"):
                builder.finalize(device=self.device)

        with self.subTest("registered after rows"):
            builder = ModelBuilder()
            builder.add_custom_frequency(
                ModelBuilder.CustomFrequency(name="item", namespace="test", world_attribute="test:item_world")
            )
            builder.add_custom_attribute(
                ModelBuilder.CustomAttribute(name="item_value", frequency="test:item", namespace="test", dtype=wp.int32)
            )
            builder.add_custom_values(**{"test:item_value": 1})
            with self.assertRaisesRegex(ValueError, "existing rows have no world"):
                builder.add_custom_attribute(
                    ModelBuilder.CustomAttribute(
                        name="item_world", frequency="test:item", namespace="test", dtype=wp.int32, references="world"
                    )
                )

        with self.subTest("non-integer world"):
            builder = ModelBuilder()
            world_key, value_key = self._add_world_item_frequency(builder)
            builder.add_custom_values(**{value_key: 1})
            builder.custom_attributes[world_key].values[0] = 0.5
            with self.assertRaisesRegex(ValueError, "non-integer world 0.5 at row 0"):
                builder.finalize(device=self.device)

    def test_custom_attribute_references_are_validated(self):
        """Reject custom-attribute references to missing bodies, joints, shapes, articulations, or particles."""

        def make_builder() -> ModelBuilder:
            builder = ModelBuilder()
            builder.add_custom_frequency(
                ModelBuilder.CustomFrequency(name="link", namespace="test", label_attribute="test:link_label")
            )
            builder.add_custom_attribute(
                ModelBuilder.CustomAttribute(
                    name="link_label", frequency="test:link", namespace="test", dtype=str, default=""
                )
            )
            for entity in ("body", "joint", "shape", "articulation", "particle"):
                builder.add_custom_attribute(
                    ModelBuilder.CustomAttribute(
                        name=f"link_{entity}",
                        frequency="test:link",
                        namespace="test",
                        dtype=wp.int32,
                        default=-1,
                        references=entity,
                    )
                )
            builder.add_custom_attribute(
                ModelBuilder.CustomAttribute(
                    name="shape_pair",
                    frequency=AttributeFrequency.BODY,
                    namespace="test",
                    dtype=wp.vec2i,
                    default=wp.vec2i(-1, -1),
                    references="shape",
                )
            )
            body = builder.add_link(label="link_body")
            builder.add_shape_sphere(body, radius=0.1)
            joint = builder.add_joint_revolute(parent=-1, child=body)
            builder.add_articulation([joint])
            builder.add_particle(pos=(0.0, 0.0, 1.0), vel=(0.0, 0.0, 0.0), mass=1.0)
            entities = ("body", "joint", "shape", "articulation", "particle")
            builder.add_custom_values_batch(
                [
                    {"test:link_label": label, **{f"test:link_{entity}": index for entity in entities}}
                    for label, index in (("first", 0), ("second", -1), ("", -1))
                ]
            )
            return builder

        # Valid indices and the -1 sentinel are accepted.
        model = make_builder().finalize(device=self.device)
        np.testing.assert_array_equal(model.test.link_body.numpy(), [0, -1, -1])

        for entity in ("body", "joint", "shape", "articulation", "particle"):
            with self.subTest(entity):
                builder = make_builder()
                builder.custom_attributes[f"test:link_{entity}"].values[1] = 1
                with self.assertRaises(ValueError) as context:
                    builder.finalize(device=self.device)
                message = str(context.exception)
                self.assertIn(f"Invalid {entity} reference in custom attribute 'test:link_{entity}'", message)
                self.assertIn("row 1 ('second')", message)
                self.assertIn(f"{entity}_count is 1", message)

        with self.subTest("unlabeled row"):
            builder = make_builder()
            builder.custom_attributes["test:link_body"].values[2] = 4
            with self.assertRaisesRegex(ValueError, r"row 2 \('link_2'\) references body 4"):
                builder.finalize(device=self.device)

        with self.subTest("floating-point index"):
            # Building the array casts floats to the integer dtype, so they are range-checked too.
            builder = make_builder()
            builder.custom_attributes["test:link_body"].values[1] = 1.0
            with self.assertRaisesRegex(ValueError, r"row 1 \('second'\) references body 1"):
                builder.finalize(device=self.device)

        with self.subTest("negative sentinel"):
            # Merging preserves negative references, so values below -1 remain valid sentinels.
            builder = make_builder()
            builder.custom_attributes["test:link_body"].values[2] = -2
            model = builder.finalize(device=self.device)
            np.testing.assert_array_equal(model.test.link_body.numpy(), [0, -1, -2])

        for frequency, values, row in (
            (AttributeFrequency.ONCE, {0: 3}, "row 0"),
            (AttributeFrequency.WORLD, {0: 0, -1: 4}, r"row -1 \('global'\)"),
        ):
            with self.subTest(frequency=frequency.name):
                builder = ModelBuilder()
                builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)))
                builder.add_custom_attribute(
                    ModelBuilder.CustomAttribute(
                        name="anchor_body",
                        frequency=frequency,
                        namespace="test",
                        dtype=wp.int32,
                        default=-1,
                        references="body",
                        values=values,
                    )
                )
                with self.assertRaisesRegex(ValueError, rf"'test:anchor_body': {row} .*references body [34]"):
                    builder.finalize(device=self.device)
                builder.custom_attributes["test:anchor_body"].values = {0: 0, -1: -1}
                builder.finalize(device=self.device)

        with self.subTest("WORLD global default"):
            builder = ModelBuilder()
            builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)))
            builder.add_custom_attribute(
                ModelBuilder.CustomAttribute(
                    name="anchor_body",
                    frequency=AttributeFrequency.WORLD,
                    namespace="test",
                    dtype=wp.int32,
                    default=1,
                    references="body",
                    values={0: 0},
                )
            )
            with self.assertRaisesRegex(ValueError, r"row -1 \('global'\) references body 1"):
                builder.finalize(device=self.device)
            builder.custom_attributes["test:anchor_body"].values[-1] = -1
            builder.finalize(device=self.device)

        with self.subTest("unsigned vector reference"):
            builder = ModelBuilder()
            builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)))
            builder.add_custom_frequency(ModelBuilder.CustomFrequency(name="pair", namespace="test"))
            builder.add_custom_attribute(
                ModelBuilder.CustomAttribute(
                    name="pair_body",
                    frequency="test:pair",
                    namespace="test",
                    dtype=wp.types.vector(2, wp.uint64),
                    references="body",
                )
            )
            # A large unsigned index must not wrap to a negative sentinel.
            builder.add_custom_values(**{"test:pair_body": np.array([0, 2**63], dtype=np.uint64)})
            with self.assertRaisesRegex(ValueError, f"references body {2**63}"):
                builder.finalize(device=self.device)

        with self.subTest("overflowing reference"):
            builder = ModelBuilder()
            builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)))
            builder.add_custom_frequency(ModelBuilder.CustomFrequency(name="pair", namespace="test"))
            builder.add_custom_attribute(
                ModelBuilder.CustomAttribute(
                    name="pair_body", frequency="test:pair", namespace="test", dtype=wp.int64, references="body"
                )
            )
            builder.add_custom_values_batch([{"test:pair_body": 0}, {"test:pair_body": 2**64}])
            with self.assertRaisesRegex(ValueError, rf"'test:pair_body': row 1 .*references body {2**64}"):
                builder.finalize(device=self.device)

        with self.subTest("vector reference on built-in frequency"):
            builder = make_builder()
            builder.custom_attributes["test:shape_pair"].values = {0: wp.vec2i(0, 3)}
            with self.assertRaisesRegex(ValueError, r"'test:shape_pair': row 0 \('link_body'\) references shape 3"):
                builder.finalize(device=self.device)

    @staticmethod
    def _add_link_frequency(builder, target_transformer=None, **hooks):
        """Register a ``test:link`` frequency whose target index depends on the row's kind.

        ``hooks`` are passed to the ``test:link_kind`` attribute.
        """
        builder.add_custom_frequency(ModelBuilder.CustomFrequency(name="link", namespace="test"))
        for name, dtype, default, references, extra in (
            ("link_kind", wp.int32, 0, None, hooks),
            ("link_target", wp.int32, -1, None, {"reference_value_transformer": target_transformer}),
            ("link_body", wp.int32, -1, "body", {}),
            ("link_joint", wp.int32, -1, "joint", {}),
            ("link_point", wp.vec3, wp.vec3(), None, {}),
        ):
            builder.add_custom_attribute(
                ModelBuilder.CustomAttribute(
                    name=name,
                    frequency="test:link",
                    dtype=dtype,
                    default=default,
                    namespace="test",
                    references=references,
                    **extra,
                )
            )

    def test_custom_attribute_hook_validation(self):
        """Reject non-callable hooks, misplaced body preservation, and re-registration with other hooks."""
        for name in ("merge_handler", "collapse_fixed_joints_handler", "loop_joint_resolver"):
            with self.subTest(hook=name), self.assertRaisesRegex(TypeError, name):
                ModelBuilder.CustomAttribute(name="a", frequency=AttributeFrequency.BODY, dtype=wp.int32, **{name: "x"})
        with self.assertRaisesRegex(ValueError, "preserve_referenced_bodies requires references='body'"):
            ModelBuilder.CustomAttribute(
                name="a",
                frequency=AttributeFrequency.BODY,
                dtype=wp.int32,
                references="joint",
                preserve_referenced_bodies=True,
            )

        builder = ModelBuilder()
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="a", frequency=AttributeFrequency.BODY, dtype=wp.int32, merge_handler=lambda *_args: None
            )
        )
        with self.assertRaisesRegex(ValueError, "incompatible spec"):
            builder.add_custom_attribute(
                ModelBuilder.CustomAttribute(
                    name="a", frequency=AttributeFrequency.BODY, dtype=wp.int32, merge_handler=lambda *_args: None
                )
            )

    def test_custom_attribute_kind_dependent_reference_transformer(self):
        """Remap kind-dependent indices with a reference transformer across add_builder and replicate."""
        contexts = []

        def remap(values, context):
            contexts.append(dict(context))
            kinds = context["builder"].custom_attributes["test:link_kind"].values
            offsets = {0: context["entity_offsets"]["body"], 1: context["entity_offsets"]["joint"]}
            return [
                target + offsets[kinds[row]] if target is not None and target >= 0 else target
                for row, target in zip(context["row_indices"], values, strict=True)
            ]

        sub = ModelBuilder()
        self._add_link_frequency(sub, target_transformer=remap)
        sub.add_body(mass=1.0)
        body1 = sub.add_body(mass=1.0)
        sub.add_custom_values(**{"test:link_kind": 0, "test:link_target": body1})
        sub.add_custom_values(**{"test:link_kind": 1, "test:link_target": 0})
        # Sparse row: the target list stays shorter than the row count or holds None.
        sub.add_custom_values(**{"test:link_kind": 1})
        source_targets = list(sub.custom_attributes["test:link_target"].values)

        # The destination does not register the frequency; the transformer comes from the source.
        scene = ModelBuilder()
        scene.add_body(mass=1.0)
        scene.add_builder(sub)
        scene.replicate(sub, 2)

        self.assertEqual(len(contexts), 3)
        self.assertEqual([context["entity_offsets"]["body"] for context in contexts], [1, 3, 5])
        self.assertEqual([context["world"] for context in contexts], [-1, 0, 1])
        self.assertEqual(sub.custom_attributes["test:link_target"].values, source_targets)
        targets = list(scene.custom_attributes["test:link_target"].values)
        targets += [None] * (9 - len(targets))
        self.assertEqual(targets, [2, 1, None, 4, 3, None, 6, 5, None])

    def test_custom_attribute_merge_handler(self):
        """Call each distinct merge handler once per merge, after all copies are merged."""
        calls = []

        def on_merge(destination, context):
            rows = destination.custom_attributes["test:link_kind"].values
            calls.append((destination, dict(context), len(rows)))

        sub = ModelBuilder()
        # Declaring the same handler on two attributes still runs it once per merge.
        self._add_link_frequency(sub, merge_handler=on_merge)
        sub.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="link_extra", frequency="test:link", dtype=wp.float32, namespace="test", merge_handler=on_merge
            )
        )
        sub.add_body(mass=1.0)
        sub.add_shape_sphere(0, radius=0.1)
        sub.add_custom_values(**{"test:link_kind": 0})

        scene = ModelBuilder()
        scene.add_body(mass=1.0)
        scene.add_builder(sub, xform=wp.transform((1.0, 0.0, 0.0), wp.quat_identity()), label_prefix="a")
        shift = wp.transform((0.0, 2.0, 0.0), wp.quat_identity())
        scene.replicate(sub, 3, spacing=(0.0, 0.0, 0.0))
        scene.add_world(sub, xform=shift)

        self.assertEqual(len(calls), 3)
        for destination, context, _ in calls:
            self.assertIs(destination, scene)
            self.assertIs(context["builder"], sub)
        _, first, rows = calls[0]
        self.assertEqual(rows, 1)
        self.assertEqual(first["copy_count"], 1)
        np.testing.assert_array_equal(first["worlds"], [-1])
        self.assertEqual(list(first["label_prefixes"]), ["a"])
        np.testing.assert_array_equal(first["entity_starts"]["body"], [1])
        np.testing.assert_array_equal(first["entity_starts"]["shape"], [0])
        np.testing.assert_array_equal(first["custom_frequency_starts"]["test:link"], [0])
        self.assertEqual(first["entity_counts"]["body"], 1)
        self.assertEqual(first["entity_counts"]["shape"], 1)
        self.assertEqual(first["custom_frequency_counts"]["test:link"], 1)
        np.testing.assert_array_equal(first["moved_copies"], [0])
        np.testing.assert_allclose(first["moved_xforms"], [[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]])

        _, replicated, rows = calls[1]
        self.assertEqual(rows, 4)
        self.assertEqual(replicated["copy_count"], 3)
        np.testing.assert_array_equal(replicated["worlds"], [0, 1, 2])
        np.testing.assert_array_equal(replicated["entity_starts"]["body"], [2, 3, 4])
        np.testing.assert_array_equal(replicated["custom_frequency_starts"]["test:link"], [1, 2, 3])
        self.assertEqual(len(replicated["moved_copies"]), 0)

        _, added, _ = calls[2]
        np.testing.assert_array_equal(added["worlds"], [3])
        np.testing.assert_array_equal(added["custom_frequency_starts"]["test:link"], [4])
        np.testing.assert_allclose(added["moved_xforms"], [[0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 1.0]])

    def test_custom_attribute_merge_handler_self_merge(self):
        """Give a self-merge's handler the source rows, so it places only the copies."""

        def place_points(destination, context):
            # A world-point placement handler, as documented for merge handlers.
            points = destination.custom_attributes["test:link_point"].values
            count = context["custom_frequency_counts"]["test:link"]
            starts = context["custom_frequency_starts"]["test:link"][context["moved_copies"]]
            for start, xform in zip(starts.tolist(), context["moved_xforms"], strict=True):
                for row in range(start, start + count):
                    points[row] = wp.transform_point(wp.transform(*xform), points[row])

        builder = ModelBuilder()
        self._add_link_frequency(builder, merge_handler=place_points)
        builder.add_shape_sphere(-1, radius=0.1)
        builder.add_custom_values(**{"test:link_point": wp.vec3(0.0, 0.0, 0.5)})

        builder.add_builder(builder, xform=wp.transform((1.0, 0.0, 0.0), wp.quat_identity()))

        points = builder.custom_attributes["test:link_point"].values
        np.testing.assert_allclose([points[0], points[1]], [[0.0, 0.0, 0.5], [1.0, 0.0, 0.5]])

    def test_custom_attribute_collapse_fixed_joints_handler(self):
        """Pass original indices and merge transforms to the collapse handler before references are rewritten."""
        seen = []

        def collapse(builder, context):
            bodies = builder.custom_attributes["test:link_body"].values
            joints = builder.custom_attributes["test:link_joint"].values
            seen.append((list(bodies), list(joints), dict(context)))
            points = builder.custom_attributes["test:link_point"].values
            for row, body in enumerate(bodies):
                if body in context["body_merged_parent"]:
                    points[row] = wp.transform_point(context["body_merged_transform"][body], points[row])

        builder = ModelBuilder()
        self._add_link_frequency(builder, collapse_fixed_joints_handler=collapse)
        root = builder.add_link(xform=wp.transform((0.0, 0.0, 1.0), wp.quat_identity()), mass=1.0)
        child = builder.add_link(xform=wp.transform((1.0, 0.0, 1.0), wp.quat_identity()), mass=1.0)
        hinge = builder.add_joint_revolute(parent=-1, child=root, axis=wp.vec3(0.0, 0.0, 1.0))
        weld = builder.add_joint_fixed(
            parent=root, child=child, parent_xform=wp.transform((1.0, 0.0, 0.0), wp.quat_identity())
        )
        builder.add_articulation([hinge, weld])
        builder.add_custom_values(
            **{"test:link_body": child, "test:link_joint": weld, "test:link_point": wp.vec3(0.0, 0.0, 0.5)}
        )

        builder.collapse_fixed_joints(verbose=False)

        self.assertEqual(len(seen), 1)
        bodies, joints, context = seen[0]
        self.assertEqual((bodies, joints), ([child], [weld]))
        self.assertEqual(context["body_merged_parent"], {child: root})
        self.assertEqual(context["body_remap"], {-1: -1, root: 0})
        self.assertEqual(context["joint_remap"], {hinge: 0})
        self.assertFalse(context["verbose"])
        self.assertIn("articulation_remap", context)
        np.testing.assert_allclose(
            wp.transform_get_translation(context["body_merged_transform"][child]), [1.0, 0.0, 0.0]
        )

        self.assertEqual(builder.custom_attributes["test:link_body"].values, [0])
        self.assertEqual(builder.custom_attributes["test:link_joint"].values, [-1])
        np.testing.assert_allclose(builder.custom_attributes["test:link_point"].values[0], [1.0, 0.0, 0.5])

    def test_collapse_fixed_joints_preserves_referenced_bodies(self):
        """Keep bodies referenced by attributes with preserve_referenced_bodies out of the world."""
        builder = ModelBuilder()
        for name, frequency, preserve in (
            ("kept_body", AttributeFrequency.SHAPE, True),
            ("plain_body", AttributeFrequency.SHAPE, False),
            # Only the global row ``-1`` of this WORLD attribute references a body.
            ("global_body", AttributeFrequency.WORLD, True),
        ):
            builder.add_custom_attribute(
                ModelBuilder.CustomAttribute(
                    name=name,
                    frequency=frequency,
                    dtype=wp.int32,
                    default=-1,
                    namespace="test",
                    references="body",
                    preserve_referenced_bodies=preserve,
                )
            )
        bodies = []
        for label in ("unreferenced", "kept", "plain", "global"):
            body = builder.add_link(mass=1.0, label=label)
            builder.add_articulation([builder.add_joint_fixed(parent=-1, child=body)])
            bodies.append(body)
        builder.add_shape_sphere(
            bodies[0], radius=0.1, custom_attributes={"test:kept_body": bodies[1], "test:plain_body": bodies[2]}
        )
        builder.custom_attributes["test:global_body"].values = {-1: bodies[3]}

        builder.collapse_fixed_joints()

        self.assertEqual(builder.body_label, ["kept", "global"])
        self.assertEqual(builder.custom_attributes["test:kept_body"].values, {0: 0})
        self.assertEqual(builder.custom_attributes["test:plain_body"].values, {0: -1})
        self.assertEqual(builder.custom_attributes["test:global_body"].values, {-1: 1})

    def test_collapse_fixed_joints_remaps_vector_and_default_references(self):
        """Remap vector body/joint references per component and rows that use a body default."""
        builder = ModelBuilder()
        removed = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
        builder.add_articulation([builder.add_joint_fixed(parent=-1, child=removed)])
        body_a = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
        body_b = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
        joint_a = builder.add_joint_revolute(parent=-1, child=body_a, axis=(0.0, 0.0, 1.0))
        joint_b = builder.add_joint_revolute(parent=body_a, child=body_b, axis=(0.0, 0.0, 1.0))
        builder.add_articulation([joint_a, joint_b])
        for name, dtype, references, default in (
            ("body_pair", wp.vec2i, "body", wp.vec2i(-1, -1)),
            ("joint_pair", wp.vec2i, "joint", wp.vec2i(-1, -1)),
            # Rows without a stored value use this default, which points at a body that moves.
            ("default_body", wp.int32, "body", body_a),
        ):
            builder.add_custom_attribute(
                ModelBuilder.CustomAttribute(
                    name=name,
                    frequency=AttributeFrequency.SHAPE,
                    dtype=dtype,
                    default=default,
                    namespace="test",
                    references=references,
                )
            )
        builder.add_shape_sphere(
            body_a,
            radius=0.1,
            custom_attributes={
                "test:body_pair": wp.vec2i(body_a, body_b),
                "test:joint_pair": wp.vec2i(joint_b, -2),
            },
        )

        builder.collapse_fixed_joints()

        self.assertEqual(builder.body_count, 2)
        self.assertEqual(tuple(builder.custom_attributes["test:body_pair"].values[0]), (0, 1))
        self.assertEqual(tuple(builder.custom_attributes["test:joint_pair"].values[0]), (1, -2))
        self.assertEqual(builder.custom_attributes["test:default_body"].values, {0: 0})
        self.assertEqual(builder.custom_attributes["test:default_body"].default, body_a)

    def test_collapse_declared_world_loop_to_articulation_root(self):
        """Remap a declared world loop through the fixed mount that places its child."""
        builder = ModelBuilder()
        self._add_link_frequency(builder, loop_joint_resolver=lambda b: b.custom_attributes["test:link_joint"].values)
        # Visit the support before the base if the loop is mistaken for a tree joint.
        support = builder.add_link(label="support", mass=1.0)
        base = builder.add_link(label="base", mass=1.0)
        link = builder.add_link(label="link", mass=1.0)
        builder.add_articulation([builder.add_joint_free(base), builder.add_joint_revolute(support, link)])
        offset = wp.transform((0.0, 0.0, 0.2), wp.quat_identity())
        builder.add_joint_fixed(base, support, parent_xform=offset)
        grip = builder.add_joint_ball(-1, support, label="grip")
        builder.add_custom_values(**{"test:link_joint": grip})

        builder.collapse_fixed_joints()

        self.assertEqual(builder.body_label, ["base", "link"])
        grip = builder.custom_attributes["test:link_joint"].values[0]
        self.assertEqual(builder.joint_label[grip], "grip")
        self.assertEqual(builder.joint_child[grip], 0)
        np.testing.assert_allclose(builder.joint_X_c[grip], offset, atol=1e-6)

    def test_custom_attribute_loop_joint_resolver(self):
        """Declared loop joints are not reported as loops that collapsing opens."""

        def build(resolver=None):
            builder = ModelBuilder()
            self._add_link_frequency(builder, loop_joint_resolver=resolver)
            base = builder.add_link(mass=1.0)
            tip = builder.add_link(mass=1.0)
            root = builder.add_joint_revolute(parent=-1, child=base, axis=(0.0, 0.0, 1.0))
            hinge = builder.add_joint_revolute(parent=base, child=tip, axis=(0.0, 0.0, 1.0))
            builder.add_articulation([root, hinge])
            # A weld outside the articulation that closes a loop onto the tip.
            weld = builder.add_joint_fixed(parent=-1, child=tip)
            builder.add_custom_values(**{"test:link_joint": weld})
            return builder, weld

        builder, _ = build()
        with self.assertWarnsRegex(newton.NewtonWarning, "loop-closing joints"):
            builder.collapse_fixed_joints()

        builder, _ = build(lambda b: b.custom_attributes["test:link_joint"].values)
        with warnings.catch_warnings():
            warnings.simplefilter("error", newton.NewtonWarning)
            builder.collapse_fixed_joints()

        builder, _ = build(lambda b: [b.joint_count])
        with self.assertRaisesRegex(ValueError, "loop_joint_resolver returned joint indices outside"):
            builder.collapse_fixed_joints()

    def test_custom_attribute_defaults_match_warp_scalar_and_ndarray(self):
        """Comparing Warp scalar defaults against 1-element ndarrays avoids DeprecationWarning."""
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            self.assertTrue(
                ModelBuilder._custom_attribute_defaults_match(wp.float32(0.0), np.zeros(1, dtype=np.float32))
            )
            self.assertFalse(
                ModelBuilder._custom_attribute_defaults_match(wp.float32(0.0), np.ones(1, dtype=np.float32))
            )
            self.assertTrue(ModelBuilder._custom_attribute_defaults_match(wp.int32(5), np.array([5], dtype=np.int32)))
            self.assertFalse(ModelBuilder._custom_attribute_defaults_match(wp.int32(5), np.array([6], dtype=np.int32)))
            self.assertTrue(
                ModelBuilder._custom_attribute_defaults_match(
                    wp.mat22(1.0, 2.0, 3.0, 4.0), np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
                )
            )
            self.assertFalse(
                ModelBuilder._custom_attribute_defaults_match(
                    wp.mat22(1.0, 2.0, 3.0, 4.0), np.array([[1.0, 2.0], [3.0, 5.0]], dtype=np.float32)
                )
            )

            target = ModelBuilder()
            source = ModelBuilder()
            target.add_custom_attribute(
                ModelBuilder.CustomAttribute(
                    name="scalar_default",
                    frequency=AttributeFrequency.BODY,
                    dtype=wp.float32,
                    default=wp.float32(0.0),
                    namespace="test",
                )
            )
            source.add_custom_attribute(
                ModelBuilder.CustomAttribute(
                    name="scalar_default",
                    frequency=AttributeFrequency.BODY,
                    dtype=wp.float32,
                    default=np.zeros(1, dtype=np.float32),
                    namespace="test",
                )
            )
            target.add_builder(source)


if __name__ == "__main__":
    unittest.main(verbosity=2)
