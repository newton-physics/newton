# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import contextlib
import os
import unittest

import numpy as np
import warp as wp

import newton
from newton._src.solvers.mujoco.equality import (
    MJC_OBJ_BODY,
    MJC_OBJ_JOINT,
    MjcEqualityTargetKind,
    _add_equality_constraint,
)
from newton.tests.unittest_utils import MUJOCO_MODULES, requires


def _eq_value(builder, name, idx):
    """Read the equality-constraint value at ``idx`` (default-filled) from the custom-attr table."""
    attr = builder.custom_attributes[f"mujoco:{name}"]
    if not attr.values or idx >= len(attr.values):
        return attr.default
    value = attr.values[idx]
    return attr.default if value is None else value


class TestEqualityConstraints(unittest.TestCase):
    def test_raw_equality_rows_infer_world_ownership(self):
        """Infer omitted equality world owners from the active world."""
        builder = newton.ModelBuilder()
        # Raw rows need the MuJoCo attributes; the typed helpers and importers register them.
        newton.solvers.SolverMuJoCo.register_custom_attributes(builder)

        for expected_world in range(2):
            builder.begin_world()
            indices = builder.add_custom_values(
                **{
                    "mujoco:equality_constraint_type": int(newton.solvers.SolverMuJoCo.EqType.CONNECT),
                }
            )
            self.assertEqual(indices["mujoco:equality_constraint_world"], expected_world)
            builder.end_world()

        model = builder.finalize()
        np.testing.assert_array_equal(model.mujoco.equality_constraint_world.numpy(), [0, 1])

    @requires(*MUJOCO_MODULES)
    def test_negative_body_sentinels_attach_to_world(self):
        """Treat every negative equality body index as the world, like the pose kernels do."""
        builder = newton.ModelBuilder()
        bodies = [builder.add_body(label=label, mass=1.0, inertia=wp.mat33(np.eye(3))) for label in ("a", "b", "c")]
        for body1 in (-1, -2):
            _add_equality_constraint(
                builder,
                constraint_type=newton.solvers.SolverMuJoCo.EqType.CONNECT,
                body1=bodies[0],
                body2=bodies[1],
            )
            builder.custom_attributes["mujoco:equality_constraint_body1"].values[-1] = body1
        model = builder.finalize()
        solver = newton.solvers.SolverMuJoCo(model)
        # MuJoCo's world body has id 0; ``-2`` must not wrap to body "b" through negative indexing.
        np.testing.assert_array_equal(solver.mj_model.eq_obj1id[:2], [0, 0])

    def test_equality_constraint_references_use_namespaced_frequency(self):
        def make_builder(references):
            builder = newton.ModelBuilder()
            builder.add_custom_frequency(newton.ModelBuilder.CustomFrequency(name="ref", namespace="test"))
            builder.add_custom_attribute(
                newton.ModelBuilder.CustomAttribute(
                    name="equality_index",
                    dtype=wp.int32,
                    frequency="test:ref",
                    namespace="test",
                    references=references,
                )
            )
            body1 = builder.add_body()
            body2 = builder.add_body()
            _add_equality_constraint(
                builder,
                constraint_type=newton.solvers.SolverMuJoCo.EqType.CONNECT,
                body1=body1,
                body2=body2,
            )
            builder.add_custom_values(**{"test:equality_index": 0})
            return builder

        with self.assertRaisesRegex(ValueError, "Unknown references value 'equality_constraint'"):
            newton.ModelBuilder().add_world(make_builder("equality_constraint"))

        main_builder = newton.ModelBuilder()
        namespaced_builder = make_builder("mujoco:equality_constraint")
        main_builder.add_world(namespaced_builder)
        main_builder.add_world(namespaced_builder)
        np.testing.assert_array_equal(main_builder.finalize().test.equality_index.numpy(), [0, 1])

    @requires(*MUJOCO_MODULES)
    def test_multiple_constraints(self):
        self.sim_time = 0.0
        self.frame_dt = 1 / 60
        self.sim_dt = self.frame_dt / 10

        builder = newton.ModelBuilder()

        asset_path = os.path.join(os.path.dirname(__file__), "assets", "constraints.xml")
        builder.add_mjcf(
            asset_path,
            ignore_names=["floor", "ground"],
            up_axis="Z",
            skip_equality_constraints=False,
            convert_mjc_equality_constraints=False,
        )

        self.model = builder.finalize()

        eq_keys = self.model.mujoco.equality_constraint_label
        eq_body1 = self.model.mujoco.equality_constraint_body1.numpy()
        eq_body2 = self.model.mujoco.equality_constraint_body2.numpy()
        eq_anchors = self.model.mujoco.equality_constraint_anchor.numpy()
        eq_torquescale = self.model.mujoco.equality_constraint_torquescale.numpy()

        c_site_idx = eq_keys.index("c_site")
        self.assertEqual(eq_body1[c_site_idx], -1)
        self.assertEqual(eq_body2[c_site_idx], 0)
        np.testing.assert_allclose(eq_anchors[c_site_idx], [0.0, 0.0, 1.0], rtol=1e-5)

        w_site_idx = eq_keys.index("w_site")
        self.assertEqual(eq_body1[w_site_idx], -1)
        self.assertEqual(eq_body2[w_site_idx], 1)
        np.testing.assert_allclose(eq_anchors[w_site_idx], [0.0, 0.0, 0.0], rtol=1e-5)
        self.assertAlmostEqual(eq_torquescale[w_site_idx], 0.1, places=5)

        self.solver = newton.solvers.SolverMuJoCo(
            self.model,
            use_mujoco_cpu=True,
            solver="newton",
            integrator="euler",
            iterations=100,
            ls_iterations=50,
            njmax=100,
            nconmax=50,
            kinematic_switchable_roots=False,
        )

        self.control = self.model.control()
        self.state_0, self.state_1 = self.model.state(), self.model.state()
        newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, self.state_0)

        for _ in range(200):
            for _ in range(10):
                self.state_0.clear_forces()
                self.solver.step(self.state_0, self.state_1, self.control, None, self.sim_dt)
                self.state_0, self.state_1 = self.state_1, self.state_0

            self.sim_time += self.frame_dt

        self.assertEqual(self.solver.mj_model.eq_type.shape[0], 5)

        # Compare against native MuJoCo on the same MJCF. The asset is intentionally soft
        # (joint5 uses solreflimit="-100 -1" and the weld a small torquescale), so large
        # violations and forces are expected; they must match MuJoCo's.
        mujoco, _ = newton.solvers.SolverMuJoCo.import_mujoco()
        native_model = mujoco.MjModel.from_xml_path(asset_path)
        native_model.opt.timestep = self.sim_dt
        native_model.opt.integrator = mujoco.mjtIntegrator.mjINT_EULER
        native_model.opt.iterations = 100
        native_model.opt.ls_iterations = 50
        native_data = mujoco.MjData(native_model)
        mujoco.mj_step(native_model, native_data, nstep=200 * 10)

        nefc = self.solver.mj_data.nefc  # number of active constraints
        self.assertGreater(nefc, 0)
        self.assertEqual(nefc, native_data.nefc)
        for field in ("efc_pos", "efc_force"):
            values = np.abs(getattr(self.solver.mj_data, field)[:nefc])
            native_values = np.abs(getattr(native_data, field)[:nefc])
            np.testing.assert_allclose(values.max(), native_values.max(), rtol=1e-3, err_msg=field)

    def test_target_and_objtype_defaults(self):
        # Pure equality rows default to MjcEqualityTargetKind.NONE / target -1 and carry the
        # objtype implied by their EqType (BODY for connect/weld, JOINT for joint).
        builder = newton.ModelBuilder()
        b0 = builder.add_link()
        j0 = builder.add_joint_free(b0)
        b1 = builder.add_link()
        j1 = builder.add_joint_free(b1)
        builder.add_articulation([j0])
        builder.add_articulation([j1])

        _add_equality_constraint(
            builder, constraint_type=newton.solvers.SolverMuJoCo.EqType.CONNECT, body1=b0, body2=b1
        )
        _add_equality_constraint(builder, constraint_type=newton.solvers.SolverMuJoCo.EqType.WELD, body1=b0, body2=b1)
        _add_equality_constraint(
            builder,
            constraint_type=newton.solvers.SolverMuJoCo.EqType.JOINT,
            joint1=j0,
            joint2=j1,
            polycoef=[0.0, 1.0, 0.0, 0.0, 0.0],
        )

        model = builder.finalize()

        np.testing.assert_array_equal(
            model.mujoco.equality_constraint_objtype.numpy(),
            [MJC_OBJ_BODY, MJC_OBJ_BODY, MJC_OBJ_JOINT],
        )
        np.testing.assert_array_equal(
            model.mujoco.equality_constraint_target_kind.numpy(),
            [int(MjcEqualityTargetKind.NONE)] * 3,
        )
        np.testing.assert_array_equal(model.mujoco.equality_constraint_target.numpy(), [-1, -1, -1])

    @requires(*MUJOCO_MODULES)
    def test_equality_constraints_not_duplicated_per_world(self):
        """Test that equality constraints are not duplicated for each world."""
        # Create a simple robot builder with equality constraints
        robot = newton.ModelBuilder()

        # Add bodies with shapes
        base = robot.add_link(xform=wp.transform((0, 0, 0)), mass=1.0, label="base")
        robot.add_shape_box(base, hx=0.5, hy=0.5, hz=0.5)

        link1 = robot.add_link(xform=wp.transform((1, 0, 0)), mass=1.0, label="link1")
        robot.add_shape_box(link1, hx=0.5, hy=0.5, hz=0.5)

        link2 = robot.add_link(xform=wp.transform((2, 0, 0)), mass=1.0, label="link2")
        robot.add_shape_box(link2, hx=0.5, hy=0.5, hz=0.5)

        # Add joints - connect base to world (-1) first
        joint1 = robot.add_joint_fixed(
            parent=-1,  # world
            child=base,
            parent_xform=wp.transform((0, 0, 0)),
            child_xform=wp.transform((0, 0, 0)),
            label="joint_fixed",
        )
        joint2 = robot.add_joint_revolute(
            parent=base,
            child=link1,
            parent_xform=wp.transform((0.5, 0, 0)),
            child_xform=wp.transform((-0.5, 0, 0)),
            axis=(0, 0, 1),
            label="joint1",
        )
        joint3 = robot.add_joint_revolute(
            parent=link1,
            child=link2,
            parent_xform=wp.transform((0.5, 0, 0)),
            child_xform=wp.transform((-0.5, 0, 0)),
            axis=(0, 0, 1),
            label="joint2",
        )

        # Add articulation
        robot.add_articulation([joint1, joint2, joint3], label="articulation")

        # Add 2 equality constraints
        _add_equality_constraint(
            robot,
            constraint_type=newton.solvers.SolverMuJoCo.EqType.CONNECT,
            body1=base,
            body2=link2,
            anchor=wp.vec3(0.5, 0, 0),
            label="connect_constraint",
        )
        _add_equality_constraint(
            robot,
            constraint_type=newton.solvers.SolverMuJoCo.EqType.JOINT,
            joint1=1,  # joint1 (base to link1)
            joint2=2,  # joint2 (link1 to link2)
            polycoef=[1.0, -1.0, 0, 0, 0],
            label="joint_constraint",
        )

        # Build main model with multiple worlds
        main_builder = newton.ModelBuilder()

        # Add ground plane (global, world -1)
        main_builder.add_ground_plane()

        # Add multiple robot instances
        world_count = 3
        for i in range(world_count):
            main_builder.add_world(robot, xform=wp.transform((i * 5, 0, 0)))

        # Finalize the model
        model = main_builder.finalize()

        # Check that equality constraints count is correct in the Newton model
        # Should be 2 constraints per world * 3 worlds = 6 total
        self.assertEqual(model.mujoco.equality_constraint_count, 2 * world_count)

        solver = newton.solvers.SolverMuJoCo(
            model,
            njmax=100,  # Should be enough for 2 constraints, not 6
            nconmax=50,
        )

        # Check that the MuJoCo model has the correct number of equality constraints
        # The template model should only have constraints from one world (2)
        self.assertEqual(
            solver.mj_model.neq, 2, f"Expected 2 equality constraints in MuJoCo model, got {solver.mj_model.neq}"
        )

        # Verify that indices are correctly remapped for each world
        # Each world adds 3 bodies, so body indices should be offset by 3 * world_index
        # The first world's base body should be at index 0, second at 3, third at 6
        eq_body1 = model.mujoco.equality_constraint_body1.numpy()
        eq_body2 = model.mujoco.equality_constraint_body2.numpy()
        eq_joint1 = model.mujoco.equality_constraint_joint1.numpy()
        eq_joint2 = model.mujoco.equality_constraint_joint2.numpy()

        for world_idx in range(world_count):
            # Each world has 2 constraints
            constraint_idx = world_idx * 2

            # For connect constraint: body1 should be base (offset by 3 * world_idx)
            # body2 should be link2 (offset by 3 * world_idx + 2)
            expected_body1 = world_idx * 3 + 0  # base body
            expected_body2 = world_idx * 3 + 2  # link2 body
            self.assertEqual(
                eq_body1[constraint_idx], expected_body1, f"World {world_idx} connect constraint body1 index incorrect"
            )
            self.assertEqual(
                eq_body2[constraint_idx], expected_body2, f"World {world_idx} connect constraint body2 index incorrect"
            )

            # For joint constraint: joint1 and joint2 should be offset by 3 * world_idx
            # (each robot has 3 joints: fixed, revolute1, revolute2)
            expected_joint1 = world_idx * 3 + 1  # joint1 (base to link1)
            expected_joint2 = world_idx * 3 + 2  # joint2 (link1 to link2)
            self.assertEqual(
                eq_joint1[constraint_idx + 1],
                expected_joint1,
                f"World {world_idx} joint constraint joint1 index incorrect",
            )
            self.assertEqual(
                eq_joint2[constraint_idx + 1],
                expected_joint2,
                f"World {world_idx} joint constraint joint2 index incorrect",
            )

    def test_add_builder_preserves_sparse_attribute_alignment(self):
        """Sparse equality attributes keep row alignment when merging builders.

        A builder that leaves an optional attribute (e.g. ``mujoco:eq_solref``) at its default
        stores no explicit value, yet still contributes a row to the equality-constraint count.
        ``add_builder`` must pad the merged value list to that row count before appending a later
        builder's explicit value, otherwise the later value collapses onto an earlier row.
        """

        def make_builder(solref):
            b = newton.ModelBuilder()
            body1 = b.add_body()
            body2 = b.add_body()
            custom = {"mujoco:eq_solref": wp.vec2(*solref)} if solref is not None else None
            _add_equality_constraint(
                b,
                constraint_type=newton.solvers.SolverMuJoCo.EqType.WELD,
                body1=body1,
                body2=body2,
                custom_attributes=custom,
            )
            return b

        default_solref = [0.02, 1.0]

        # Builder A leaves solref at its default (sparse), builder B sets a custom value.
        main = newton.ModelBuilder()
        main.add_builder(make_builder(None))
        main.add_builder(make_builder((9.0, 9.0)))
        solref = main.finalize().mujoco.eq_solref.numpy()
        np.testing.assert_allclose(solref[0], default_solref)
        np.testing.assert_allclose(solref[1], [9.0, 9.0])

        # Two sparse rows followed by a custom one must shift the custom value to row 2.
        main = newton.ModelBuilder()
        main.add_builder(make_builder(None))
        main.add_builder(make_builder(None))
        main.add_builder(make_builder((7.0, 7.0)))
        solref = main.finalize().mujoco.eq_solref.numpy()
        np.testing.assert_allclose(solref[0], default_solref)
        np.testing.assert_allclose(solref[1], default_solref)
        np.testing.assert_allclose(solref[2], [7.0, 7.0])

    def test_zero_constraint_model_exposes_shape_stable_equality_arrays(self):
        """A constraint-free finalized model still exposes the equality namespace arrays.

        The canonical ``model.mujoco.equality_constraint_*`` fields stay shape-stable (empty
        arrays) even when no constraints are present, and the count and world starts are
        published from the frequency's world attribute.
        """
        # A plain builder registers no MuJoCo attributes, so its model has no ``mujoco`` namespace.
        self.assertFalse(hasattr(newton.ModelBuilder().finalize(), "mujoco"))

        builder = newton.ModelBuilder()
        newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
        builder.begin_world()
        builder.add_body()
        builder.end_world()
        model = builder.finalize()

        self.assertEqual(model.mujoco.equality_constraint_count, 0)
        np.testing.assert_array_equal(model.mujoco.equality_constraint_world_start.numpy(), [0, 0, 0])

        # Each per-row field must be present and read back as an empty (zero-row) array rather
        # than being absent. Vector-typed fields additionally keep their per-row width.
        fields = [
            ("equality_constraint_type", ()),
            ("equality_constraint_body1", ()),
            ("equality_constraint_anchor", (3,)),
            ("equality_constraint_polycoef", ()),
            ("equality_constraint_enabled", ()),
            ("equality_constraint_world", ()),
            ("eq_solref", (2,)),
            ("eq_solimp", (5,)),
        ]
        for name, row_shape in fields:
            self.assertTrue(hasattr(model.mujoco, name), f"model.mujoco.{name} should exist at zero rows")
            arr = getattr(model.mujoco, name).numpy()
            self.assertEqual(arr.shape[0], 0, f"model.mujoco.{name} should be empty at zero rows")
            self.assertEqual(arr.shape[1:], row_shape, f"model.mujoco.{name} per-row shape should be stable")

    def test_label_prefix_applies_once_to_equality_labels(self):
        """Prefix merged equality labels exactly once and keep unlabeled rows empty."""
        robot = newton.ModelBuilder()
        body = robot.add_body()
        _add_equality_constraint(
            robot, constraint_type=newton.solvers.SolverMuJoCo.EqType.WELD, body1=body, label="weld"
        )
        _add_equality_constraint(robot, constraint_type=newton.solvers.SolverMuJoCo.EqType.CONNECT, body1=body)

        main = newton.ModelBuilder()
        main.add_builder(robot, label_prefix="left")
        main.add_builder(robot, label_prefix="right")

        labels = [_eq_value(main, "equality_constraint_label", i) for i in range(4)]
        self.assertEqual(labels, ["left/weld", "", "right/weld", ""])

    def test_default_equality_constraint_torquescale_is_numeric(self):
        builder = newton.ModelBuilder()

        base = builder.add_link()
        link1 = builder.add_link()
        link2 = builder.add_link()

        joint0 = builder.add_joint_free(parent=-1, child=base)
        joint1 = builder.add_joint_revolute(parent=base, child=link1, axis=(0, 0, 1))
        joint2 = builder.add_joint_revolute(parent=link1, child=link2, axis=(0, 0, 1))
        builder.add_articulation([joint0, joint1, joint2])

        _add_equality_constraint(
            builder,
            constraint_type=newton.solvers.SolverMuJoCo.EqType.CONNECT,
            body1=base,
            body2=link1,
            anchor=wp.vec3(0.0, 0.0, 0.0),
        )
        _add_equality_constraint(
            builder, constraint_type=newton.solvers.SolverMuJoCo.EqType.JOINT, joint1=joint1, joint2=joint2
        )
        _add_equality_constraint(
            builder, constraint_type=newton.solvers.SolverMuJoCo.EqType.WELD, body1=link1, body2=link2
        )

        model = builder.finalize()
        np.testing.assert_allclose(
            model.mujoco.equality_constraint_torquescale.numpy(),
            np.array([0.0, 0.0, 1.0], dtype=np.float32),
            rtol=1e-6,
        )

    def test_collapse_fixed_joints_with_equality_constraints(self):
        """Test that equality constraints are properly remapped after collapse_fixed_joints,
        including correct transformation of anchor points and relpose."""
        builder = newton.ModelBuilder()

        # Create chain: world -> base (fixed) -> link1 (revolute) -> link2 (fixed) -> link3
        base = builder.add_link(xform=wp.transform((0, 0, 0)), mass=1.0, label="base")
        builder.add_shape_box(base, hx=0.5, hy=0.5, hz=0.5)

        link1 = builder.add_link(xform=wp.transform((1, 0, 0)), mass=1.0, label="link1")
        builder.add_shape_box(link1, hx=0.3, hy=0.3, hz=0.3)

        link2 = builder.add_link(xform=wp.transform((2, 0, 0)), mass=1.0, label="link2")
        builder.add_shape_box(link2, hx=0.3, hy=0.3, hz=0.3)

        link3 = builder.add_link(xform=wp.transform((3, 0, 0)), mass=1.0, label="link3")
        builder.add_shape_box(link3, hx=0.3, hy=0.3, hz=0.3)

        # Fixed joint between link1 and link2 - defines the merge transform
        fixed_parent_xform = wp.transform((0.5, 0.1, 0.0), wp.quat_from_axis_angle(wp.vec3(0, 0, 1), 0.4))
        fixed_child_xform = wp.transform((-0.3, 0.0, 0.0), wp.quat_identity())

        joint_fixed_base = builder.add_joint_fixed(
            parent=-1,
            child=base,
            parent_xform=wp.transform_identity(),
            child_xform=wp.transform_identity(),
            label="j_base",
        )
        joint1 = builder.add_joint_revolute(
            parent=base,
            child=link1,
            parent_xform=wp.transform((0.5, 0, 0)),
            child_xform=wp.transform((-0.5, 0, 0)),
            axis=(0, 0, 1),
            label="j1",
        )
        joint_fixed_link2 = builder.add_joint_fixed(
            parent=link1,
            child=link2,
            parent_xform=fixed_parent_xform,
            child_xform=fixed_child_xform,
            label="j2_fixed",
        )
        joint3 = builder.add_joint_revolute(
            parent=link2,
            child=link3,
            parent_xform=wp.transform((0.5, 0, 0)),
            child_xform=wp.transform((-0.5, 0, 0)),
            axis=(0, 0, 1),
            label="j3",
        )

        builder.add_articulation([joint_fixed_base, joint1, joint_fixed_link2, joint3], label="articulation")

        original_anchor = wp.vec3(0.1, 0.2, 0.3)
        original_relpose = wp.transform((0.5, 0.1, -0.2), wp.quat_from_axis_angle(wp.vec3(0, 0, 1), 0.3))

        eq_connect = _add_equality_constraint(
            builder,
            constraint_type=newton.solvers.SolverMuJoCo.EqType.CONNECT,
            body1=base,
            body2=link3,
            anchor=wp.vec3(0.5, 0, 0),
            label="connect_base_link3",
        )
        eq_joint = _add_equality_constraint(
            builder,
            constraint_type=newton.solvers.SolverMuJoCo.EqType.JOINT,
            joint1=joint1,
            joint2=joint3,
            polycoef=[1.0, -1.0, 0, 0, 0],
            label="couple_j1_j3",
        )
        eq_weld = _add_equality_constraint(
            builder,
            constraint_type=newton.solvers.SolverMuJoCo.EqType.WELD,
            body1=link2,
            body2=link3,
            anchor=original_anchor,
            relpose=original_relpose,
            label="weld_link2_link3",
        )
        eq_connect_merged = _add_equality_constraint(
            builder,
            constraint_type=newton.solvers.SolverMuJoCo.EqType.CONNECT,
            body1=link2,
            body2=link3,
            anchor=original_anchor,
            label="connect_link2_link3",
        )
        eq_weld_merged_body2 = _add_equality_constraint(
            builder,
            constraint_type=newton.solvers.SolverMuJoCo.EqType.WELD,
            body1=link3,
            body2=link2,
            anchor=original_anchor,
            relpose=original_relpose,
            label="weld_link3_link2",
        )

        # Compute expected merge transform: parent_xform * inverse(child_xform)
        merge_xform = fixed_parent_xform * wp.transform_inverse(fixed_child_xform)
        expected_anchor = original_anchor
        expected_relpose = merge_xform * original_relpose

        # Verify initial state
        self.assertEqual(builder.body_count, 4)
        self.assertEqual(builder.joint_count, 4)
        self.assertEqual(builder._custom_frequency_counts["mujoco:equality_constraint"], 5)

        # Collapse fixed joints
        result = builder.collapse_fixed_joints(verbose=False)
        body_remap = result["body_remap"]
        joint_remap = result["joint_remap"]

        self.assertEqual(builder.body_count, 3)
        self.assertEqual(builder.joint_count, 3)

        # Verify link2 was merged into link1
        self.assertIn(link2, result["body_merged_parent"])
        self.assertEqual(result["body_merged_parent"][link2], link1)

        # Check index remapping
        new_base = body_remap.get(base, base)
        new_link1 = body_remap.get(link1, link1)
        new_link3 = body_remap.get(link3, link3)
        new_joint1 = joint_remap.get(joint1, -1)
        new_joint3 = joint_remap.get(joint3, -1)

        self.assertNotEqual(new_joint1, -1)
        self.assertNotEqual(new_joint3, -1)
        self.assertEqual(_eq_value(builder, "equality_constraint_joint1", eq_joint), new_joint1)
        self.assertEqual(_eq_value(builder, "equality_constraint_joint2", eq_joint), new_joint3)
        self.assertEqual(_eq_value(builder, "equality_constraint_body1", eq_connect), new_base)
        self.assertEqual(_eq_value(builder, "equality_constraint_body2", eq_connect), new_link3)
        self.assertEqual(_eq_value(builder, "equality_constraint_body1", eq_weld), new_link1)
        self.assertEqual(_eq_value(builder, "equality_constraint_body2", eq_weld), new_link3)
        self.assertEqual(_eq_value(builder, "equality_constraint_body1", eq_connect_merged), new_link1)
        self.assertEqual(_eq_value(builder, "equality_constraint_body2", eq_connect_merged), new_link3)
        self.assertEqual(_eq_value(builder, "equality_constraint_body1", eq_weld_merged_body2), new_link3)
        self.assertEqual(_eq_value(builder, "equality_constraint_body2", eq_weld_merged_body2), new_link1)

        # CONNECT anchors use body1's frame; WELD anchors use body2's frame.
        expected_merged_anchor = wp.transform_point(merge_xform, original_anchor)
        for eq_idx in (eq_connect_merged, eq_weld_merged_body2):
            np.testing.assert_allclose(
                _eq_value(builder, "equality_constraint_anchor", eq_idx),
                expected_merged_anchor,
                rtol=1e-5,
            )
        # relpose.p is held in body1's frame, so merging body2 only changes relpose's rotation.
        np.testing.assert_allclose(
            _eq_value(builder, "equality_constraint_relpose", eq_weld_merged_body2),
            wp.transform(
                wp.transform_get_translation(original_relpose),
                wp.transform_get_rotation(original_relpose) * wp.quat_inverse(wp.transform_get_rotation(merge_xform)),
            ),
            rtol=1e-5,
            atol=1e-7,
        )

        # Verify anchor was transformed correctly
        actual_anchor = _eq_value(builder, "equality_constraint_anchor", eq_weld)
        np.testing.assert_allclose(
            [actual_anchor[0], actual_anchor[1], actual_anchor[2]],
            [expected_anchor[0], expected_anchor[1], expected_anchor[2]],
            rtol=1e-5,
            err_msg="Anchor not correctly transformed after body merge",
        )

        # Verify relpose was transformed correctly
        actual_relpose = _eq_value(builder, "equality_constraint_relpose", eq_weld)
        expected_p = wp.transform_get_translation(expected_relpose)
        expected_q = wp.transform_get_rotation(expected_relpose)
        actual_p = wp.transform_get_translation(actual_relpose)
        actual_q = wp.transform_get_rotation(actual_relpose)

        np.testing.assert_allclose(
            [actual_p[0], actual_p[1], actual_p[2]],
            [expected_p[0], expected_p[1], expected_p[2]],
            rtol=1e-5,
            err_msg="Relpose translation not correctly transformed after body merge",
        )
        np.testing.assert_allclose(
            [actual_q[0], actual_q[1], actual_q[2], actual_q[3]],
            [expected_q[0], expected_q[1], expected_q[2], expected_q[3]],
            rtol=1e-5,
            err_msg="Relpose rotation not correctly transformed after body merge",
        )

        # Finalize and verify
        model = builder.finalize()
        self.assertEqual(model.body_count, 3)
        self.assertEqual(model.joint_count, 3)
        self.assertEqual(model.mujoco.equality_constraint_count, 5)

    @requires(*MUJOCO_MODULES)
    def test_collapse_fixed_joints_keeps_a_satisfied_weld_satisfied(self):
        """Verify a satisfied weld stays satisfied when collapse_fixed_joints merges either of its bodies."""

        def weld_error(body1_pose, body2_pose, anchor, relpose):
            # MuJoCo's weld: body1 * relpose.p == body2 * anchor and body1.q * relpose.q == body2.q
            held = wp.transform_point(body1_pose, wp.transform_get_translation(relpose))
            gap = float(wp.length(held - wp.transform_point(body2_pose, anchor)))
            rel = wp.quat_inverse(wp.transform_get_rotation(body1_pose) * wp.transform_get_rotation(relpose))
            rel = rel * wp.transform_get_rotation(body2_pose)
            return gap, 2.0 * float(np.arcsin(min(1.0, float(wp.length(wp.vec3(rel[0], rel[1], rel[2]))))))

        for merged in ("body1", "body2"):
            with self.subTest(merged=merged):
                builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
                newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
                # parent (free) -fixed-> child, and a separate free body; the weld joins the child and the free body.
                parent_pose = wp.transform(
                    (0.2, -0.1, 1.0), wp.quat_from_axis_angle(wp.normalize(wp.vec3(1.0, 1.0, 0.0)), 0.6)
                )
                fixed_parent_xform = wp.transform(
                    (0.4, 0.1, -0.2), wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 0.8)
                )
                fixed_child_xform = wp.transform(
                    (-0.1, 0.2, 0.05), wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), -0.5)
                )
                child_pose = parent_pose * fixed_parent_xform * wp.transform_inverse(fixed_child_xform)
                free_pose = wp.transform(
                    (1.5, 0.8, 1.2), wp.quat_from_axis_angle(wp.normalize(wp.vec3(0.0, 1.0, 2.0)), 1.1)
                )

                parent = builder.add_link(xform=parent_pose, mass=1.0, label="parent")
                builder.add_shape_box(parent, hx=0.1, hy=0.1, hz=0.1)
                child = builder.add_link(xform=child_pose, mass=1.0, label="child")
                builder.add_shape_box(child, hx=0.1, hy=0.1, hz=0.1)
                free = builder.add_link(xform=free_pose, mass=1.0, label="free")
                builder.add_shape_box(free, hx=0.1, hy=0.1, hz=0.1)
                j_parent = builder.add_joint_free(child=parent, parent_xform=parent_pose)
                j_fixed = builder.add_joint_fixed(
                    parent=parent, child=child, parent_xform=fixed_parent_xform, child_xform=fixed_child_xform
                )
                builder.add_articulation([j_parent, j_fixed])
                builder.add_articulation([builder.add_joint_free(child=free, parent_xform=free_pose)])

                body1, body2 = (child, free) if merged == "body1" else (free, child)
                anchor = wp.vec3(0.1, -0.2, 0.15)
                body1_pose, body2_pose = builder.body_q[body1], builder.body_q[body2]
                relpose = wp.transform(
                    wp.transform_point(wp.transform_inverse(body1_pose), wp.transform_point(body2_pose, anchor)),
                    wp.quat_inverse(wp.transform_get_rotation(body1_pose)) * wp.transform_get_rotation(body2_pose),
                )
                eq = _add_equality_constraint(
                    builder,
                    constraint_type=newton.solvers.SolverMuJoCo.EqType.WELD,
                    body1=body1,
                    body2=body2,
                    anchor=anchor,
                    relpose=relpose,
                    label="weld",
                )
                self.assertLess(weld_error(body1_pose, body2_pose, anchor, relpose)[0], 1.0e-6)

                result = builder.collapse_fixed_joints(verbose=False)
                self.assertEqual(result["body_merged_parent"][child], parent)
                new_body1 = int(_eq_value(builder, "equality_constraint_body1", eq))
                new_body2 = int(_eq_value(builder, "equality_constraint_body2", eq))
                gap, angle = weld_error(
                    builder.body_q[new_body1],
                    builder.body_q[new_body2],
                    wp.vec3(*_eq_value(builder, "equality_constraint_anchor", eq)),
                    _eq_value(builder, "equality_constraint_relpose", eq),
                )
                # The bodies have not moved, so the remapped weld must still be satisfied.
                self.assertLess(gap, 1.0e-5)
                self.assertLess(angle, 1.0e-5)

                model = builder.finalize()
                solver = newton.solvers.SolverMuJoCo(model)
                state_0, state_1, control = model.state(), model.state(), model.control()
                start = state_0.body_q.numpy().copy()
                for _ in range(50):
                    solver.step(state_0, state_1, control, None, 1.0e-3)
                    state_0, state_1 = state_1, state_0
                np.testing.assert_allclose(state_0.body_q.numpy()[:, :3], start[:, :3], atol=1.0e-5)

    def test_collapse_fixed_joints_sparse_optional_fields(self):
        """collapse_fixed_joints must not crash when anchor/relpose are omitted (issue #3054)."""
        builder = newton.ModelBuilder()
        newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
        shape_cfg = newton.ModelBuilder.ShapeConfig(density=1.0)

        root = builder.add_link()
        builder.add_shape_box(body=root, hx=0.5, hy=0.5, hz=0.5, cfg=shape_cfg)
        root_joint = builder.add_joint_revolute(parent=-1, child=root, axis=wp.vec3(0.0, 1.0, 0.0))

        merged = builder.add_link()
        builder.add_shape_box(body=merged, hx=0.2, hy=0.2, hz=0.2, cfg=shape_cfg)
        fixed_joint = builder.add_joint_fixed(parent=root, child=merged)

        target = builder.add_link()
        builder.add_shape_box(body=target, hx=0.5, hy=0.5, hz=0.5, cfg=shape_cfg)
        target_joint = builder.add_joint_revolute(parent=root, child=target, axis=wp.vec3(0.0, 0.0, 1.0))

        builder.add_articulation([root_joint, fixed_joint, target_joint])

        builder.add_custom_values(
            **{
                "mujoco:equality_constraint_type": int(newton.solvers.SolverMuJoCo.EqType.WELD),
                "mujoco:equality_constraint_body1": merged,
                "mujoco:equality_constraint_body2": target,
                "mujoco:equality_constraint_enabled": True,
                "mujoco:equality_constraint_world": 0,
                # anchor and relpose intentionally omitted -- they have defaults
            }
        )

        # Must not raise IndexError
        builder.collapse_fixed_joints(verbose=False)

        # After collapse the constraint should still be present and finalizable
        model = builder.finalize()
        self.assertEqual(model.mujoco.equality_constraint_count, 1)

    @requires(*MUJOCO_MODULES)
    def test_mjcf_world_equality_respects_import_xform_and_up_axis(self):
        """World-anchored MJCF weld and connect equalities must map world-side frames through xform and up_axis."""
        cases = (
            (
                "weld_body2_world",
                """<mujoco><option timestep="0.01"/>
                    <worldbody>
                        <body name="b1" pos="0.2 0.1 1.0"><freejoint/><geom type="box" size="0.1 0.1 0.1" mass="1"/></body>
                    </worldbody>
                    <equality><weld body1="b1" anchor="0.2 0.1 0.9" relpose="0 0 0 0.9659 0 0.2588 0"/></equality>
                </mujoco>""",
            ),
            (
                "weld_body1_world",
                """<mujoco><option timestep="0.01"/>
                    <worldbody>
                        <body name="b1" pos="0.2 0.1 1.0"><freejoint/><geom type="box" size="0.1 0.1 0.1" mass="1"/></body>
                    </worldbody>
                    <equality><weld body1="world" body2="b1" anchor="0.05 0 0" relpose="0.25 0.1 0.9 0.9659 0 0.2588 0"/></equality>
                </mujoco>""",
            ),
            (
                "weld_body2_world_inferred_relpose",
                """<mujoco><option timestep="0.01"/>
                    <worldbody>
                        <body name="b1" pos="0.2 0.1 1.0"><freejoint/><geom type="box" size="0.1 0.1 0.1" mass="1"/></body>
                    </worldbody>
                    <equality><weld body1="b1" anchor="0.2 0.1 1.0"/></equality>
                </mujoco>""",
            ),
            (
                "weld_world_site2_with_relpose",
                """<mujoco><option timestep="0.01"/>
                    <worldbody>
                        <site name="ws" pos="0.2 0.1 0.9"/>
                        <body name="b1" pos="0.2 0.1 1.0">
                            <freejoint/><geom type="box" size="0.1 0.1 0.1" mass="1"/><site name="bs" pos="0 0 0"/>
                        </body>
                    </worldbody>
                    <equality><weld site1="bs" site2="ws" relpose="0 0 0 0.9659 0 0.2588 0"/></equality>
                </mujoco>""",
            ),
            (
                "connect_body1_world",
                """<mujoco><option timestep="0.01"/>
                    <worldbody>
                        <body name="b1" pos="0.2 0.1 1.0"><freejoint/><geom type="sphere" size="0.1" mass="1"/></body>
                    </worldbody>
                    <equality><connect body1="world" body2="b1" anchor="0.3 0.1 1.0"/></equality>
                </mujoco>""",
            ),
        )

        xform_rot = wp.transform(
            wp.vec3(1.0, 2.0, 0.5),
            wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 0.5 * np.pi),
        )
        y_up_rot = wp.transform(
            wp.vec3(0.0, 0.0, 0.0),
            wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), -0.5 * np.pi),
        )

        def simulate(mjcf: str, *, up_axis: str, xform: wp.transform | None, convert: bool, use_cpu: bool):
            builder = newton.ModelBuilder(up_axis=up_axis)
            # The converted loop joint runs parallel to the body's free joint.
            with (
                self.assertWarnsRegex(newton.NewtonWarning, "another joint already connects")
                if convert
                else contextlib.nullcontext()
            ):
                builder.add_mjcf(mjcf, xform=xform, convert_mjc_equality_constraints=convert)
            model = builder.finalize(device="cpu")
            state_0, state_1, control = model.state(), model.state(), model.control()
            newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
            solver = newton.solvers.SolverMuJoCo(model, use_mujoco_cpu=use_cpu)
            for _ in range(10):
                solver.step(state_0, state_1, control, None, 0.01)
                state_0, state_1 = state_1, state_0
            return model, state_0.body_q.numpy()

        for name, mjcf in cases:
            _, ref_q = simulate(mjcf, up_axis="Z", xform=None, convert=True, use_cpu=True)
            for variant, up_axis, xform, expected_tf in (
                ("xform", "Z", xform_rot, xform_rot),
                ("up_axis_Y", "Y", None, y_up_rot),
            ):
                for convert in (True, False):
                    use_cpu_modes = (
                        (True, False) if (name == "weld_body2_world" and variant == "xform" and convert) else (True,)
                    )
                    for use_cpu in use_cpu_modes:
                        with self.subTest(case=name, variant=variant, convert=convert, use_cpu=use_cpu):
                            model, actual_q = simulate(
                                mjcf, up_axis=up_axis, xform=xform, convert=convert, use_cpu=use_cpu
                            )
                            expected_pos = np.array(
                                [wp.transform_point(expected_tf, wp.vec3(*p)) for p in ref_q[:, :3]]
                            )
                            expected_quat = np.array([list(expected_tf.q * wp.quat(*q)) for q in ref_q[:, 3:7]])
                            np.testing.assert_allclose(actual_q[:, :3], expected_pos, atol=1.0e-4)
                            qdot = np.abs(np.sum(actual_q[:, 3:7] * expected_quat, axis=1))
                            np.testing.assert_allclose(qdot, np.ones_like(qdot), atol=1.0e-4)
                            if name == "connect_body1_world" and convert:
                                # Converted BALL loop joint must also carry the transformed world anchor.
                                ball_idx = list(model.joint_type.numpy()).index(int(newton.JointType.BALL))
                                expected_anchor = wp.transform_point(expected_tf, wp.vec3(0.3, 0.1, 1.0))
                                np.testing.assert_allclose(
                                    model.joint_X_p.numpy()[ball_idx, :3],
                                    np.array(expected_anchor, dtype=np.float32),
                                    atol=1.0e-5,
                                )

    @requires("pxr.Usd", *MUJOCO_MODULES)
    def test_usd_world_equality_respects_import_xform(self):
        """World-anchored USD MjcEqualityWeldAPI and MjcEqualityConnectAPI must map world-side frames through xform."""
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

        def make_stage(kind: str):
            stage = Usd.Stage.CreateInMemory()
            UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
            UsdGeom.SetStageMetersPerUnit(stage, 1.0)
            world = UsdGeom.Xform.Define(stage, "/World")
            stage.SetDefaultPrim(world.GetPrim())

            body = UsdGeom.Cube.Define(stage, "/World/Body")
            body.CreateSizeAttr(0.2)
            body.AddTranslateOp().Set(Gf.Vec3f(0.2, 0.1, 1.0))
            UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
            UsdPhysics.CollisionAPI.Apply(body.GetPrim())

            if kind == "weld_body2_world":
                joint = UsdPhysics.FixedJoint.Define(stage, "/World/Eq")
                joint.CreateBody0Rel().SetTargets([body.GetPath()])
                joint.CreateBody1Rel().SetTargets([world.GetPath()])
                joint.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
                joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0.2, 0.1, 0.9))
                joint.CreateLocalRot0Attr().Set(Gf.Quatf(0.9659258, 0.0, 0.25881904, 0.0))
                joint.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
                joint.CreateExcludeFromArticulationAttr().Set(True)
                joint.GetPrim().SetMetadata("apiSchemas", Sdf.TokenListOp.Create(prependedItems=["MjcEqualityWeldAPI"]))
            else:
                joint = UsdPhysics.SphericalJoint.Define(stage, "/World/Eq")
                joint.CreateBody0Rel().SetTargets([world.GetPath()])
                joint.CreateBody1Rel().SetTargets([body.GetPath()])
                joint.CreateLocalPos0Attr().Set(Gf.Vec3f(0.3, 0.1, 1.0))
                joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0.1, 0.0, 0.0))
                joint.CreateExcludeFromArticulationAttr().Set(True)
                joint.GetPrim().SetMetadata(
                    "apiSchemas", Sdf.TokenListOp.Create(prependedItems=["MjcEqualityConnectAPI"])
                )
            return stage

        xform_rot = wp.transform(
            wp.vec3(1.0, 2.0, 0.5),
            wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 0.5 * np.pi),
        )

        def simulate(kind: str, xform: wp.transform | None, convert: bool):
            builder = newton.ModelBuilder()
            newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
            with (
                self.assertWarnsRegex(newton.NewtonWarning, "another joint already connects")
                if convert
                else contextlib.nullcontext()
            ):
                builder.add_usd(
                    make_stage(kind),
                    xform=xform,
                    schema_resolvers=[newton.usd.SchemaResolverMjc()],
                    convert_mjc_equality_constraints=convert,
                )
            model = builder.finalize(device="cpu")
            state_0, state_1, control = model.state(), model.state(), model.control()
            newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
            solver = newton.solvers.SolverMuJoCo(model, use_mujoco_cpu=True)
            for _ in range(10):
                solver.step(state_0, state_1, control, None, 0.01)
                state_0, state_1 = state_1, state_0
            return state_0.body_q.numpy()

        for kind in ("weld_body2_world", "connect_body1_world"):
            ref_q = simulate(kind, None, True)
            expected_pos = np.array([wp.transform_point(xform_rot, wp.vec3(*p)) for p in ref_q[:, :3]])
            expected_quat = np.array([list(xform_rot.q * wp.quat(*q)) for q in ref_q[:, 3:7]])
            for convert in (True, False):
                with self.subTest(kind=kind, convert=convert):
                    actual_q = simulate(kind, xform_rot, convert)
                    np.testing.assert_allclose(actual_q[:, :3], expected_pos, atol=1.0e-4)
                    qdot = np.abs(np.sum(actual_q[:, 3:7] * expected_quat, axis=1))
                    np.testing.assert_allclose(qdot, np.ones_like(qdot), atol=1.0e-4)

    def test_collapse_fixed_joints_keeps_negative_joint_sentinels_active(self):
        """Keep joint equalities active when an endpoint is any negative "no joint" sentinel."""
        builder = newton.ModelBuilder()
        newton.solvers.SolverMuJoCo.register_custom_attributes(builder)

        root = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
        root_joint = builder.add_joint_revolute(parent=-1, child=root, axis=wp.vec3(0.0, 1.0, 0.0))
        merged = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
        fixed_joint = builder.add_joint_fixed(parent=root, child=merged)
        target = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
        target_joint = builder.add_joint_revolute(parent=root, child=target, axis=wp.vec3(0.0, 0.0, 1.0))
        builder.add_articulation([root_joint, fixed_joint, target_joint])

        for joint2 in (-1, -2):
            builder.add_custom_values(
                **{
                    "mujoco:equality_constraint_type": int(newton.solvers.SolverMuJoCo.EqType.JOINT),
                    "mujoco:equality_constraint_joint1": target_joint,
                    "mujoco:equality_constraint_joint2": joint2,
                    "mujoco:equality_constraint_enabled": True,
                    "mujoco:equality_constraint_world": 0,
                }
            )

        builder.collapse_fixed_joints(verbose=False)

        self.assertEqual([_eq_value(builder, "equality_constraint_enabled", row) for row in range(2)], [True, True])


if __name__ == "__main__":
    unittest.main(verbosity=2)
