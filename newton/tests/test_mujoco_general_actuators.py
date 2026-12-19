# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Tests for MuJoCo actuator parsing and propagation."""

import os
import tempfile
import unittest

import numpy as np
import warp as wp

from newton import JointTargetMode, ModelBuilder, ModelFlags, NewtonWarning
from newton.selection import ArticulationView
from newton.solvers import SolverMuJoCo
from newton.solvers import mujoco as mujoco_helpers
from newton.tests import get_asset
from newton.tests.unittest_utils import MUJOCO_MODULES, patch_sys_module, requires

MJCF_ACTUATORS = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="test_actuators">
    <option gravity="0 0 0"/>
    <worldbody>
        <body name="floating" pos="0 0 1">
            <freejoint name="free"/>
            <geom type="box" size="0.1 0.1 0.1" mass="1"/>
            <body name="link_motor" pos="0.2 0 0">
                <joint name="joint_motor" axis="0 0 1" type="hinge"/>
                <geom type="box" size="0.1 0.1 0.1" mass="1"/>
                <body name="link_pos_vel" pos="0.2 0 0">
                    <joint name="joint_pos_vel" axis="0 0 1" type="hinge"/>
                    <geom type="box" size="0.1 0.1 0.1" mass="1"/>
                    <body name="link_position" pos="0.2 0 0">
                        <joint name="joint_position" axis="0 0 1" type="hinge"/>
                        <geom type="box" size="0.1 0.1 0.1" mass="1"/>
                        <body name="link_velocity" pos="0.2 0 0">
                            <joint name="joint_velocity" axis="0 0 1" type="hinge"/>
                            <geom type="box" size="0.1 0.1 0.1" mass="1"/>
                            <body name="link_general" pos="0.2 0 0">
                                <joint name="joint_general" axis="0 0 1" type="hinge"/>
                                <geom type="box" size="0.1 0.1 0.1" mass="1"/>
                            </body>
                        </body>
                    </body>
                </body>
            </body>
        </body>
    </worldbody>
    <tendon>
        <fixed name="tendon1">
            <joint joint="joint_motor" coef="1.0"/>
            <joint joint="joint_general" coef="-0.5"/>
        </fixed>
    </tendon>
    <actuator>
        <motor name="motor1" joint="joint_motor"/>
        <position name="pos1" joint="joint_pos_vel" kp="100"/>
        <velocity name="vel1" joint="joint_pos_vel" kv="10"/>
        <position name="pos2" joint="joint_position" kp="200"/>
        <velocity name="vel2" joint="joint_velocity" kv="20"/>
        <general name="gen1" joint="joint_general" gainprm="50 0 0" biasprm="0 -50 -5" ctrlrange="-1 1" ctrllimited="true"/>
        <general name="body1" body="floating" gainprm="30 0 0" biasprm="0 0 0"/>
        <motor name="tendon_motor1" tendon="tendon1" gear="2.0"/>
    </actuator>
</mujoco>
"""

MJCF_DCMOTOR_ACTUATOR = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="test_dcmotor_actuator">
    <option gravity="0 0 0"/>
    <worldbody>
        <body name="link">
            <joint name="hinge" axis="0 0 1" type="hinge"/>
            <geom type="box" size="0.1 0.1 0.1" mass="1"/>
        </body>
    </worldbody>
    <actuator>
        <dcmotor name="dc" joint="hinge" gear="3"
                 resistance="2" motorconst="0.05 0.06" nominal="24 0.2 100"
                 inductance="0.01 20" thermal="0.004 10 30 0.001 0.4 90"
                 saturation="2 4 7" cogging="0.1 6 0.2"
                 lugre="0.3 0.4 0.5 12 0.02" input="pos"
                 controller="5 1 0.2 10 2 3"/>
    </actuator>
</mujoco>
"""

MJCF_DCMOTOR_SIMPLE = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="test_simple_dcmotor_actuator">
    <worldbody>
        <body name="link">
            <joint name="hinge"/>
            <geom type="sphere" size="0.1" mass="1"/>
        </body>
    </worldbody>
    <actuator>
        <dcmotor name="dc" joint="hinge" motorconst="0.05" resistance="2"/>
    </actuator>
</mujoco>
"""

USD_MJC_ACTUATOR_TEMPLATE = """#usda 1.0
(
    defaultPrim = "Root"
    kilogramsPerUnit = 1
    metersPerUnit = 1
    upAxis = "Z"
)

def Xform "Root" (
    apiSchemas = ["PhysicsArticulationRootAPI"]
)
{
    def Cube "Base" (
        apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
    )
    {
        float physics:mass = 1
        double size = 0.2
    }

    def Cube "Link" (
        apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
    )
    {
        float physics:mass = 1
        double size = 0.2
        double3 xformOp:translate = (0.5, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }

    def PhysicsRevoluteJoint "Hinge" (
        apiSchemas = ["MjcJointAPI"]
    )
    {
        uniform token physics:axis = "Z"
        rel physics:body0 = </Root/Base>
        rel physics:body1 = </Root/Link>
        point3f physics:localPos0 = (0, 0, 0)
        point3f physics:localPos1 = (0, 0, 0)
        quatf physics:localRot0 = (1, 0, 0, 0)
        quatf physics:localRot1 = (1, 0, 0, 0)
    }

    def Scope "Physics"
    {
__ACTUATORS__
    }
}
"""

USD_MJC_POSITION_ACTUATOR = """        def MjcActuator "HingePosition"
        {
            uniform token mjc:biasType = "affine"
            uniform double[] mjc:gainPrm = [12, 0, 0, 0, 0, 0, 0, 0, 0, 0]
            uniform double[] mjc:biasPrm = [0, -12, 0, 0, 0, 0, 0, 0, 0, 0]
            uniform double mjc:forceRange:min = -5
            uniform double mjc:forceRange:max = 5
            rel mjc:target = </Root/Hinge>
        }
"""

USD_MJC_DAMPED_POSITION_ACTUATOR = """        def MjcActuator "HingePosition"
        {
            uniform token mjc:biasType = "affine"
            uniform double[] mjc:gainPrm = [12, 0, 0, 0, 0, 0, 0, 0, 0, 0]
            uniform double[] mjc:biasPrm = [0, -12, -3, 0, 0, 0, 0, 0, 0, 0]
            uniform double mjc:forceRange:min = -5
            uniform double mjc:forceRange:max = 5
            rel mjc:target = </Root/Hinge>
        }
"""

USD_MJC_VELOCITY_ACTUATOR = """        def MjcActuator "HingeVelocity"
        {
            uniform token mjc:biasType = "affine"
            uniform double[] mjc:gainPrm = [4, 0, 0, 0, 0, 0, 0, 0, 0, 0]
            uniform double[] mjc:biasPrm = [0, 0, -4, 0, 0, 0, 0, 0, 0, 0]
            rel mjc:target = </Root/Hinge>
        }
"""

USD_MJC_DIRECT_ACTUATOR = """        def MjcActuator "HingeMotor"
        {
            uniform double[] mjc:gainPrm = [7, 0, 0, 0, 0, 0, 0, 0, 0, 0]
            uniform double[] mjc:biasPrm = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
            rel mjc:target = </Root/Hinge>
        }
"""

USD_MJC_DCMOTOR_ACTUATOR = """        def MjcActuator "HingeDCMotor"
        {
            uniform token mjc:dynType = "dcmotor"
            uniform token mjc:gainType = "dcmotor"
            uniform token mjc:biasType = "dcmotor"
            uniform int mjc:actDim = 5
            uniform int mjc:ctrlSpec = 1
            uniform bool mjc:actEarly = true
            uniform double[] mjc:dynPrm = [0.005, 7, 0.004, 10, 90, 0.3, 0.4, 10, 2, 0]
            uniform double[] mjc:gainPrm = [2, 0.0547722558, 0.001, 0.4, 5, 1, 0.2, 3, 0, 0]
            uniform double[] mjc:biasPrm = [0.1, 6, 0.2, 0.5, 12, 0.02, 0, 0, 0, 0]
            uniform double[] mjc:gear = [3, 0, 0, 0, 0, 0]
            uniform double mjc:forceRange:min = -2
            uniform double mjc:forceRange:max = 2
            uniform token mjc:forceLimited = "true"
            uniform double mjc:damping = 0.7
            uniform double2 mjc:dampingPoly = (0.2, 0.1)
            uniform double mjc:armature = 0.02
            rel mjc:target = </Root/Hinge>
        }
"""


USD_IMPORT_LOGGER = "newton._src.utils.import_usd"


def make_usd_mjc_actuator_stage(*actuator_defs: str, hinge_drive: tuple[float, float, float] | None = None) -> str:
    stage = USD_MJC_ACTUATOR_TEMPLATE.replace("__ACTUATORS__", "\n\n".join(actuator_defs))
    if hinge_drive is not None:
        # UsdPhysics angular drive on the hinge: (stiffness, damping) per degree, and maxForce.
        stiffness, damping, max_force = hinge_drive
        stage = stage.replace(
            'apiSchemas = ["MjcJointAPI"]\n    )\n    {\n',
            'apiSchemas = ["MjcJointAPI", "PhysicsDriveAPI:angular"]\n    )\n    {\n'
            f"        float drive:angular:physics:stiffness = {stiffness}\n"
            f"        float drive:angular:physics:damping = {damping}\n"
            f"        float drive:angular:physics:maxForce = {max_force}\n"
            '        uniform token drive:angular:physics:type = "force"\n',
        )
    return stage


def load_usd_mjc_actuator_builder(
    *actuator_defs: str, hinge_drive: tuple[float, float, float] | None = None
) -> ModelBuilder:
    with tempfile.NamedTemporaryFile("w", suffix=".usda", delete=False) as f:
        f.write(make_usd_mjc_actuator_stage(*actuator_defs, hinge_drive=hinge_drive))
        usd_path = f.name

    try:
        builder = ModelBuilder()
        SolverMuJoCo.register_custom_attributes(builder)
        builder.add_usd(usd_path)
    finally:
        os.unlink(usd_path)

    return builder


def assert_solver_actuator_mapping(test, model, expected_indices):
    solver = SolverMuJoCo(model, iterations=1, disable_contacts=True)
    test.assertEqual(solver.mj_model.nu, len(expected_indices))
    np.testing.assert_array_equal(
        solver.mjc_actuator_ctrl_source.numpy(),
        [SolverMuJoCo.CtrlSource.JOINT_TARGET] * len(expected_indices),
    )
    np.testing.assert_array_equal(solver.mjc_actuator_to_newton_idx.numpy(), expected_indices)
    return solver


def find_joint_by_name(builder, joint_name):
    """Find a joint index by matching the last segment of hierarchical labels."""
    for i, lbl in enumerate(builder.joint_label):
        if lbl.endswith(f"/{joint_name}") or lbl == joint_name:
            return i
    raise ValueError(f"'{joint_name}' is not in joint labels")


def get_qd_start(builder, joint_name):
    joint_idx = find_joint_by_name(builder, joint_name)
    return sum(builder.joint_dof_dim[i][0] + builder.joint_dof_dim[i][1] for i in range(joint_idx))


class TestMuJoCoActuators(unittest.TestCase):
    """Test MuJoCo actuator parsing through builder, Newton model, and MuJoCo model."""

    @requires("pxr.Usd", *MUJOCO_MODULES)
    def test_usd_mjc_position_actuator_sets_position_target(self):
        """USD MjcActuator position shortcuts drive Newton position targets."""
        builder = load_usd_mjc_actuator_builder(USD_MJC_POSITION_ACTUATOR)

        dof = get_qd_start(builder, "Hinge")
        self.assertEqual(builder.joint_target_mode[dof], int(JointTargetMode.POSITION))
        self.assertEqual(builder.joint_target_ke[dof], 12.0)
        self.assertEqual(builder.joint_target_kd[dof], 0.0)
        self.assertEqual(builder.joint_effort_limit[dof], builder.default_joint_cfg.effort_limit)

        model = builder.finalize()
        self.assertEqual(model.custom_frequency_counts.get("mujoco:actuator", 0), 1)
        np.testing.assert_array_equal(model.custom_frequency_articulation["mujoco:actuator"].numpy(), [0])
        self.assertEqual(model.joint_target_mode.numpy()[dof], int(JointTargetMode.POSITION))
        np.testing.assert_array_equal(model.mujoco.ctrl_source.numpy(), [SolverMuJoCo.CtrlSource.JOINT_TARGET])
        np.testing.assert_array_equal(model.mujoco.actuator_trnid.numpy(), [[dof, 0]])

        solver = assert_solver_actuator_mapping(self, model, [dof])
        np.testing.assert_allclose(solver.mj_model.actuator_forcerange[0], [-5.0, 5.0], atol=1e-5)

    @requires("pxr.Usd", *MUJOCO_MODULES)
    def test_usd_mjc_velocity_actuator_sets_velocity_target(self):
        """USD MjcActuator velocity shortcuts drive Newton velocity targets."""
        builder = load_usd_mjc_actuator_builder(USD_MJC_VELOCITY_ACTUATOR)

        dof = get_qd_start(builder, "Hinge")
        self.assertEqual(builder.joint_target_mode[dof], int(JointTargetMode.VELOCITY))
        self.assertEqual(builder.joint_target_ke[dof], 0.0)
        self.assertEqual(builder.joint_target_kd[dof], 4.0)

        model = builder.finalize()
        self.assertEqual(model.custom_frequency_counts.get("mujoco:actuator", 0), 1)
        self.assertEqual(model.joint_target_mode.numpy()[dof], int(JointTargetMode.VELOCITY))
        np.testing.assert_array_equal(model.mujoco.ctrl_source.numpy(), [SolverMuJoCo.CtrlSource.JOINT_TARGET])
        np.testing.assert_array_equal(model.mujoco.actuator_trnid.numpy(), [[dof, 0]])

        assert_solver_actuator_mapping(self, model, [-(dof + 2)])

    @requires("pxr.Usd", *MUJOCO_MODULES)
    def test_usd_mjc_position_velocity_actuators_set_joint_targets(self):
        """USD MjcActuator position and velocity shortcuts share a target DOF."""
        builder = load_usd_mjc_actuator_builder(USD_MJC_DAMPED_POSITION_ACTUATOR, USD_MJC_VELOCITY_ACTUATOR)

        dof = get_qd_start(builder, "Hinge")
        self.assertEqual(builder.joint_target_mode[dof], int(JointTargetMode.POSITION_VELOCITY))
        self.assertEqual(builder.joint_target_ke[dof], 12.0)
        self.assertEqual(builder.joint_target_kd[dof], 4.0)
        # Only the position actuator authored a forceRange; it maps to that sub-actuator's
        # forcerange (below), not the joint effort limit (matches MJCF).
        self.assertEqual(builder.joint_effort_limit[dof], builder.default_joint_cfg.effort_limit)

        model = builder.finalize()
        self.assertEqual(model.custom_frequency_counts.get("mujoco:actuator", 0), 2)
        self.assertEqual(model.joint_target_mode.numpy()[dof], int(JointTargetMode.POSITION_VELOCITY))
        np.testing.assert_array_equal(
            model.mujoco.ctrl_source.numpy(),
            [SolverMuJoCo.CtrlSource.JOINT_TARGET, SolverMuJoCo.CtrlSource.JOINT_TARGET],
        )
        np.testing.assert_array_equal(model.mujoco.actuator_trnid.numpy(), [[dof, 0], [dof, 0]])

        solver = assert_solver_actuator_mapping(self, model, [dof, -(dof + 2)])
        mjc_to_newton = solver.mjc_actuator_to_newton_idx.numpy()
        for mj_idx in range(solver.mj_model.nu):
            if mjc_to_newton[mj_idx] >= 0:  # position sub-actuator carries the authored forceRange
                np.testing.assert_allclose(solver.mj_model.actuator_forcerange[mj_idx], [-5.0, 5.0], atol=1e-5)

        expected_ranges = solver.mjw_model.actuator_forcerange.numpy().copy()
        expected_ranges[0, mjc_to_newton >= 0] = [-2.0, 3.0]
        model.mujoco.actuator_forcerange.assign([[-2.0, 3.0], [-9.0, 9.0]])
        solver.notify_model_changed(ModelFlags.ACTUATOR_PROPERTIES)
        np.testing.assert_allclose(solver.mjw_model.actuator_forcerange.numpy(), expected_ranges)

    @requires("pxr.Usd", *MUJOCO_MODULES)
    def test_usd_mjc_actuator_with_zero_gain_drive_is_kept(self):
        """A zero-gain UsdPhysics drive on the same joint does not drop the MjcActuator.

        The drive's gains are replaced, but its maxForce still sets the joint effort limit.
        """
        with self.assertLogs(USD_IMPORT_LOGGER, level="WARNING") as logs:
            builder = load_usd_mjc_actuator_builder(USD_MJC_DAMPED_POSITION_ACTUATOR, hinge_drive=(0.0, 0.0, 2.0))
        self.assertEqual(len(logs.records), 1)
        self.assertIn("zero stiffness and damping", logs.output[0])
        self.assertIn("maxForce still apply", logs.output[0])

        dof = get_qd_start(builder, "Hinge")
        self.assertEqual(builder.joint_target_mode[dof], int(JointTargetMode.POSITION))
        self.assertEqual(builder.joint_target_ke[dof], 12.0)
        self.assertEqual(builder.joint_target_kd[dof], 3.0)
        self.assertEqual(builder.joint_effort_limit[dof], 2.0)

        model = builder.finalize()
        np.testing.assert_array_equal(model.mujoco.ctrl_source.numpy(), [SolverMuJoCo.CtrlSource.JOINT_TARGET])
        solver = assert_solver_actuator_mapping(self, model, [dof])
        np.testing.assert_allclose(solver.mj_model.actuator_gainprm[0, 0], 12.0)
        np.testing.assert_allclose(solver.mj_model.actuator_biasprm[0, :3], [0.0, -12.0, -3.0])
        # The actuator keeps its own forceRange; the drive's maxForce limits the joint.
        np.testing.assert_allclose(solver.mj_model.actuator_forcerange[0], [-5.0, 5.0], atol=1e-5)
        mjc_dof = list(solver.mjc_dof_to_newton_dof.numpy()[0]).index(dof)
        hinge_jnt = solver.mj_model.dof_jntid[mjc_dof]
        np.testing.assert_allclose(solver.mj_model.jnt_actfrcrange[hinge_jnt], [-2.0, 2.0], atol=1e-5)

    @requires("pxr.Usd", *MUJOCO_MODULES)
    def test_usd_mjc_actuator_merged_with_drive_logs_final_gains(self):
        """Merging MjcActuators into a non-zero UsdPhysics drive logs the final mode and gains once."""
        with self.assertLogs(USD_IMPORT_LOGGER, level="WARNING") as logs:
            builder = load_usd_mjc_actuator_builder(
                USD_MJC_DAMPED_POSITION_ACTUATOR, USD_MJC_VELOCITY_ACTUATOR, hinge_drive=(1.0, 0.1, 5.0)
            )
        self.assertEqual(len(logs.records), 1)
        self.assertIn("both a UsdPhysics drive and an MjcActuator", logs.output[0])

        dof = get_qd_start(builder, "Hinge")
        self.assertEqual(builder.joint_target_mode[dof], int(JointTargetMode.POSITION_VELOCITY))
        self.assertEqual(builder.joint_target_ke[dof], 12.0)
        self.assertEqual(builder.joint_target_kd[dof], 4.0)
        # The message reports the configuration after both rows were merged.
        self.assertIn("using mode POSITION_VELOCITY, ke=12, kd=4", logs.output[0])

    @requires("pxr.Usd", *MUJOCO_MODULES)
    def test_usd_mjc_actuator_without_drive_does_not_log(self):
        """MjcActuators on a joint without a UsdPhysics drive import silently, including a position + velocity pair."""
        with self.assertNoLogs(USD_IMPORT_LOGGER, level="WARNING"):
            builder = load_usd_mjc_actuator_builder(USD_MJC_DAMPED_POSITION_ACTUATOR)
            pair_builder = load_usd_mjc_actuator_builder(USD_MJC_DAMPED_POSITION_ACTUATOR, USD_MJC_VELOCITY_ACTUATOR)
        dof = get_qd_start(builder, "Hinge")
        self.assertEqual(builder.joint_target_mode[dof], int(JointTargetMode.POSITION))
        self.assertEqual(pair_builder.joint_target_mode[dof], int(JointTargetMode.POSITION_VELOCITY))

    @requires("pxr.Usd", *MUJOCO_MODULES)
    def test_usd_mjc_direct_actuator_stays_ctrl_direct(self):
        """USD MjcActuator rows that are not position/velocity shortcuts stay direct."""
        builder = load_usd_mjc_actuator_builder(USD_MJC_DIRECT_ACTUATOR)

        dof = get_qd_start(builder, "Hinge")
        self.assertEqual(builder.joint_target_mode[dof], int(JointTargetMode.NONE))

        model = builder.finalize()
        self.assertEqual(model.custom_frequency_counts.get("mujoco:actuator", 0), 1)
        self.assertEqual(model.joint_target_mode.numpy()[dof], int(JointTargetMode.NONE))
        np.testing.assert_array_equal(model.mujoco.ctrl_source.numpy(), [SolverMuJoCo.CtrlSource.CTRL_DIRECT])

        solver = SolverMuJoCo(model, iterations=1, disable_contacts=True)
        self.assertEqual(solver.mj_model.nu, 1)
        np.testing.assert_array_equal(solver.mjc_actuator_ctrl_source.numpy(), [SolverMuJoCo.CtrlSource.CTRL_DIRECT])
        np.testing.assert_array_equal(solver.mjc_actuator_to_newton_idx.numpy(), [0])

    @requires("pxr.Usd", *MUJOCO_MODULES)
    def test_usd_mjc_dcmotor_actuator_preserves_compiled_parameters(self):
        """Preserve compiled USD DC-motor parameters and reject multi-input signatures."""
        mujoco = SolverMuJoCo.import_mujoco()[0]
        builder = load_usd_mjc_actuator_builder(USD_MJC_DCMOTOR_ACTUATOR)
        model = builder.finalize(device="cpu")

        np.testing.assert_array_equal(model.mujoco.ctrl_source.numpy(), [SolverMuJoCo.CtrlSource.CTRL_DIRECT])

        solver = SolverMuJoCo(model, use_mujoco_cpu=True, disable_contacts=True)
        mj_model = solver.mj_model
        self.assertEqual(mj_model.nu, 1)
        self.assertEqual(mj_model.na, 5)
        self.assertEqual(mj_model.actuator_dyntype[0], mujoco.mjtDyn.mjDYN_DCMOTOR)
        self.assertEqual(mj_model.actuator_gaintype[0], mujoco.mjtGain.mjGAIN_DCMOTOR)
        self.assertEqual(mj_model.actuator_biastype[0], mujoco.mjtBias.mjBIAS_DCMOTOR)
        self.assertEqual(mj_model.actuator_ctrlspec[0], 1)
        np.testing.assert_allclose(mj_model.actuator_dynprm[0], [0.005, 7, 0.004, 10, 90, 0.3, 0.4, 10, 2, 0])
        np.testing.assert_allclose(
            mj_model.actuator_gainprm[0],
            [2, 0.0547722558, 0.001, 0.4, 5, 1, 0.2, 3, 0, 0],
        )
        np.testing.assert_allclose(mj_model.actuator_biasprm[0], [0.1, 6, 0.2, 0.5, 12, 0.02, 0, 0, 0, 0])
        np.testing.assert_allclose(mj_model.actuator_forcerange[0], [-2, 2])
        np.testing.assert_allclose(mj_model.actuator_gear[0], [3, 0, 0, 0, 0, 0])
        np.testing.assert_allclose(mj_model.actuator_damping[0], 0.7)
        np.testing.assert_allclose(mj_model.actuator_dampingpoly[0], [0.2, 0.1])
        np.testing.assert_allclose(mj_model.actuator_armature[0], 0.02)

        model.mujoco.actuator_ctrlspec.assign([3])
        with self.assertRaisesRegex(NotImplementedError, "one DC-motor control input"):
            SolverMuJoCo(model, use_mujoco_cpu=True, disable_contacts=True)

    @requires(*MUJOCO_MODULES)
    def test_mjcf_dcmotor_defaults_match_native_mujoco(self):
        """Preserve native defaults, including partial overrides of inherited vectors."""
        mujoco = SolverMuJoCo.import_mujoco()[0]
        inherited_mjcf = (
            MJCF_DCMOTOR_SIMPLE.replace(' motorconst="0.05" resistance="2"', "")
            .replace(
                "<worldbody>",
                '<default><dcmotor motorconst="0.05" resistance="2" input="pos" '
                'controller="5 1 0.2 10 2 3" cogging="0.1 6 0.2" lugre="0.3 0.4 0.5 12 0.02" '
                'nominal="24 0.2 100" saturation="2 4 7" inductance="0.01 20" thermal="0.004 10 30 0.001 0.4 90" '
                'damping="0.7 0.2 0.1" armature="0.02"/>'
                '<default class="drive"><dcmotor controller="6" cogging="0.2" lugre="0.6" '
                'nominal="12" saturation="3" thermal="0.005" resistance="3" '
                'damping="0.8"/></default></default><worldbody>',
            )
            .replace(
                'name="dc"',
                'name="dc" class="drive" controller="7 0.5" cogging="0.3 8" lugre="0.7 0.8" damping="0.9 0.3"',
            )
        )
        for mjcf in (MJCF_DCMOTOR_SIMPLE, inherited_mjcf):
            with self.subTest(inherited=mjcf == inherited_mjcf):
                native_model = mujoco.MjModel.from_xml_string(mjcf)
                builder = ModelBuilder()
                builder.add_mjcf(mjcf)
                model = builder.finalize(device="cpu")
                solver = SolverMuJoCo(model, use_mujoco_cpu=True, disable_contacts=True)

                self.assertEqual(solver.mj_model.na, native_model.na)
                for attribute in (
                    "actuator_ctrlspec",
                    "actuator_dynprm",
                    "actuator_gainprm",
                    "actuator_biasprm",
                    "actuator_damping",
                    "actuator_dampingpoly",
                    "actuator_armature",
                    "actuator_forcerange",
                ):
                    np.testing.assert_allclose(getattr(solver.mj_model, attribute), getattr(native_model, attribute))

    @requires(*MUJOCO_MODULES)
    def test_mjcf_dcmotor_optional_dependency(self):
        """Require native MuJoCo only for high-level DC-motor import, not ordinary MJCF."""
        with patch_sys_module("mujoco", None), patch_sys_module("mujoco_warp", None):
            ModelBuilder().add_mjcf(MJCF_ACTUATORS)
            ModelBuilder().add_mjcf(
                MJCF_DCMOTOR_SIMPLE.replace('dcmotor name="dc"', 'general gaintype="dcmotor" name="dc"')
            )
            with self.assertRaisesRegex(ImportError, r"<dcmotor>.*newton\[sim\]"):
                ModelBuilder().add_mjcf(MJCF_DCMOTOR_SIMPLE)
            with self.assertRaisesRegex(ImportError, r"<dcmotor>.*newton\[sim\]"):
                mujoco_helpers.add_actuator_dcmotor(
                    ModelBuilder(), mujoco_helpers.ActuatorTarget.joint(0), motorconst=(0.05,), resistance=2.0
                )
        with patch_sys_module("mujoco_warp", None):
            ModelBuilder().add_mjcf(
                MJCF_DCMOTOR_SIMPLE.replace(
                    "<worldbody>",
                    '<default><default class="unused"><geom mesh="unavailable"/></default></default><worldbody>',
                )
            )

    @requires(*MUJOCO_MODULES)
    def test_mjcf_dcmotor_roundtrip(self):
        """Retain control signatures when saved DC motors become general actuators."""
        actuators = "".join(
            f'<dcmotor name="{signature}" joint="hinge" motorconst="0.05" resistance="2" '
            f'input="{signature}" controller="{controller}"/>'
            for signature, controller in (("pos", "5 1 0.2 10 2 3"), ("vel", "0 0 0.2 10 0 3"), ("voltage", "0"))
        )
        mjcf = MJCF_DCMOTOR_SIMPLE.replace(
            '<dcmotor name="dc" joint="hinge" motorconst="0.05" resistance="2"/>', actuators
        )
        with tempfile.TemporaryDirectory() as directory:
            builder = ModelBuilder()
            builder.add_mjcf(mjcf)
            path = os.path.join(directory, "dcmotor.xml")
            original = SolverMuJoCo(builder.finalize(device="cpu"), use_mujoco_cpu=True, save_to_mjcf=path)
            reimported = ModelBuilder()
            reimported.add_mjcf(path)
            restored = SolverMuJoCo(reimported.finalize(device="cpu"), use_mujoco_cpu=True)
            self.assertEqual(restored.mj_model.na, original.mj_model.na)
            for attribute in ("actuator_ctrlspec", "actuator_dynprm", "actuator_gainprm", "actuator_biasprm"):
                np.testing.assert_allclose(getattr(restored.mj_model, attribute), getattr(original.mj_model, attribute))

    @requires(*MUJOCO_MODULES)
    def test_mjcf_actuator_damping_coefficients(self):
        """Preserve inherited actuator damping and armature dynamics on both backends."""
        mujoco = SolverMuJoCo.import_mujoco()[0]
        for actuator, damping, override in (
            ('motor gear="3"', "0.7", ""),
            ('motor gear="3"', "0.7 0.2", ""),
            ('velocity kv="10"', "0.7 0.2 0.1", ""),
            ('motor gear="3"', "0.7 0.2 0.1", 'damping="0.8"'),
            ('position kp="10"', "0.7 0.2 0.1", 'damping="0.8 0.3"'),
            ('muscle lengthrange="0.5 1.5" force="5"', "0.7 0.2 0.1", 'damping="0.8"'),
        ):
            kind = actuator.split()[0]
            mjcf = MJCF_DCMOTOR_SIMPLE.replace(
                '<dcmotor name="dc" joint="hinge" motorconst="0.05" resistance="2"/>',
                f'<{actuator} name="drive" joint="hinge" {override}/>',
            ).replace(
                "<worldbody>",
                f'<default><{kind} damping="{damping}" armature="0.02"/></default><worldbody>',
            )
            for use_mujoco_cpu in (True, False):
                with self.subTest(actuator=actuator, damping=damping, override=override, use_mujoco_cpu=use_mujoco_cpu):
                    native_model = mujoco.MjModel.from_xml_string(mjcf)
                    builder = ModelBuilder()
                    builder.add_mjcf(mjcf)
                    model = builder.finalize(device="cpu")
                    solver = SolverMuJoCo(
                        model, use_mujoco_cpu=use_mujoco_cpu, integrator="euler", disable_contacts=True
                    )

                    for attribute in ("actuator_damping", "actuator_dampingpoly", "actuator_armature"):
                        np.testing.assert_allclose(
                            getattr(solver.mj_model, attribute), getattr(native_model, attribute)
                        )
                        np.testing.assert_allclose(
                            getattr(model.mujoco, attribute).numpy(), getattr(native_model, attribute)
                        )

                    state_0, state_1 = model.state(), model.state()
                    state_0.joint_qd.assign([0.5])
                    control = model.control()
                    control.mujoco.ctrl.assign([0.1])
                    control.joint_target_q.assign([0.1])
                    control.joint_target_qd.assign([0.1])
                    reference_data = mujoco.MjData(native_model)
                    reference_data.qvel[0] = 0.5
                    reference_data.ctrl[0] = 0.1
                    native_model.opt.timestep = 0.001
                    native_model.opt.integrator = solver.mj_model.opt.integrator
                    for _ in range(5):
                        solver.step(state_0, state_1, control, None, dt=0.001)
                        state_0, state_1 = state_1, state_0
                        mujoco.mj_step(native_model, reference_data)
                        np.testing.assert_allclose(
                            state_0.joint_qd.numpy(), reference_data.qvel, rtol=1.0e-5, atol=1.0e-7
                        )

    @requires(*MUJOCO_MODULES)
    def test_actuator_damping_survives_property_updates(self):
        """Keep actuator damping out of joint/tendon damping and its gear editable per world."""
        mujoco = SolverMuJoCo.import_mujoco()[0]
        mjcf = (
            MJCF_DCMOTOR_SIMPLE.replace('<joint name="hinge"/>', '<joint name="hinge" springdamper="0.2 1.5"/>')
            .replace(
                "<actuator>", '<tendon><fixed name="drive"><joint joint="hinge" coef="1"/></fixed></tendon><actuator>'
            )
            .replace('resistance="2"', 'resistance="2" damping="0.7 0.2 0.1" gear="3"')
            .replace("</actuator>", '<motor tendon="drive" damping="0.5 0.1 0.2" gear="2"/></actuator>')
        )
        for use_mujoco_cpu in (False, True):
            with self.subTest(use_mujoco_cpu=use_mujoco_cpu):
                builder = ModelBuilder()
                builder.add_mjcf(mjcf)
                worlds = 1 if use_mujoco_cpu else 2
                if not use_mujoco_cpu:
                    replicated = ModelBuilder()
                    for _ in range(worlds):
                        replicated.add_world(builder)
                    builder = replicated
                model = builder.finalize(device="cpu")
                # Scale the last world's joint and tendon actuator gears before and after construction.
                gears = model.mujoco.actuator_gear.numpy().copy()
                gears[-2:, 0] *= 2.0
                model.mujoco.actuator_gear.assign(gears)
                solver = SolverMuJoCo(model, use_mujoco_cpu=use_mujoco_cpu, integrator="euler", disable_contacts=True)
                np.testing.assert_allclose(
                    solver.mj_model.dof_damping, model.joint_damping.numpy()[: solver.mj_model.nv]
                )
                model.joint_damping.fill_(0.4)
                model.mujoco.tendon_damping.fill_(0.3)
                gears[-2:, 0] *= 1.5
                model.mujoco.actuator_gear.assign(gears)
                actual = solver.mj_model if use_mujoco_cpu else solver.mjw_model
                for _ in range(2):
                    solver.notify_model_changed(
                        ModelFlags.JOINT_DOF_PROPERTIES | ModelFlags.TENDON_PROPERTIES | ModelFlags.ACTUATOR_PROPERTIES
                    )
                    for name, expected in (("dof_damping", 0.4), ("tendon_damping", 0.3)):
                        values = getattr(actual, name)
                        np.testing.assert_allclose(values if use_mujoco_cpu else values.numpy(), expected)
                    actual_gears = actual.actuator_gear if use_mujoco_cpu else actual.actuator_gear.numpy()
                    np.testing.assert_allclose(np.reshape(actual_gears, (-1, 6)), gears)

                # Actuator damping scales with each world's current gear squared.
                state_0, state_1 = model.state(), model.state()
                state_0.joint_qd.fill_(0.5)
                solver.step(state_0, state_1, model.control(), None, dt=0.001)
                qd = state_1.joint_qd.numpy()
                for world in range(worlds):
                    native_model = mujoco.MjModel.from_xml_string(mjcf)
                    native_model.opt.timestep = 0.001
                    native_model.opt.integrator = solver.mj_model.opt.integrator
                    native_model.dof_damping[:] = 0.4
                    native_model.tendon_damping[:] = 0.3
                    native_model.actuator_gear[:] = gears[2 * world : 2 * world + 2]
                    reference_data = mujoco.MjData(native_model)
                    reference_data.qvel[0] = 0.5
                    mujoco.mj_step(native_model, reference_data)
                    np.testing.assert_allclose(qd[world], reference_data.qvel[0], rtol=1.0e-5, atol=1.0e-7)
                if not use_mujoco_cpu:
                    self.assertNotAlmostEqual(float(qd[0]), float(qd[1]), places=5)

    @requires(*MUJOCO_MODULES)
    def test_mjcf_dcmotor_rejects_unsupported_control_signatures(self):
        """Reject DC-motor signatures that do not map one control to one actuator row."""
        for control_signature in ("ff", "none", "pos vel"):
            with self.subTest(control_signature=control_signature):
                mjcf = MJCF_DCMOTOR_ACTUATOR.replace('input="pos"', f'input="{control_signature}"')
                with self.assertRaisesRegex(NotImplementedError, "one DC-motor control input"):
                    ModelBuilder().add_mjcf(mjcf)

        for control_signature in ("position", "velocity"):
            with self.subTest(control_signature=control_signature):
                mjcf = MJCF_DCMOTOR_ACTUATOR.replace('input="pos"', f'input="{control_signature}"')
                with self.assertRaisesRegex(ValueError, "invalid keyword"):
                    ModelBuilder().add_mjcf(mjcf)

    @requires(*MUJOCO_MODULES)
    def test_mjcf_dcmotor_dynamics_match_native_mujoco(self):
        """Match stateful and stateless DC-motor dynamics on both solver backends."""
        mujoco = SolverMuJoCo.import_mujoco()[0]
        mjcf = MJCF_DCMOTOR_ACTUATOR.replace(
            "</actuator>", '<dcmotor name="voltage" joint="hinge" resistance="2" motorconst="0.05"/></actuator>'
        ).replace('gear="3"', 'gear="3" damping="0.007 0.002 0.001"')
        native_model = mujoco.MjModel.from_xml_string(mjcf)

        for use_mujoco_cpu in (False, True):
            with self.subTest(use_mujoco_cpu=use_mujoco_cpu):
                builder = ModelBuilder()
                builder.add_mjcf(mjcf)
                model = builder.finalize()
                solver = SolverMuJoCo(
                    model,
                    iterations=1,
                    disable_contacts=True,
                    use_mujoco_cpu=use_mujoco_cpu,
                    # Isolate import parity from MuJoCo-Warp's approximate implicit DC-motor derivatives.
                    integrator="euler",
                )
                self.assertEqual(model.custom_frequency_counts.get("mujoco:actuator", 0), 2)
                np.testing.assert_array_equal(model.mujoco.ctrl_source.numpy(), SolverMuJoCo.CtrlSource.CTRL_DIRECT)
                np.testing.assert_array_equal(solver.mj_model.actuator_actnum > 0, [True, False])
                self.assertEqual(solver.mj_model.nu, native_model.nu)
                self.assertEqual(solver.mj_model.na, native_model.na)
                for attribute in (
                    "actuator_dyntype",
                    "actuator_gaintype",
                    "actuator_biastype",
                    "actuator_actearly",
                    "actuator_actnum",
                    "actuator_ctrlspec",
                    "actuator_dynprm",
                    "actuator_gainprm",
                    "actuator_biasprm",
                    "actuator_forcerange",
                    "actuator_gear",
                ):
                    np.testing.assert_allclose(getattr(solver.mj_model, attribute), getattr(native_model, attribute))
                observables = solver.observables({solver.ObservableKind.QFRC_ACTUATOR})
                state_0 = model.state()
                state_1 = model.state()
                state_0.joint_q.assign([0.2])
                state_0.joint_qd.assign([0.5])
                control = model.control()
                control.mujoco.ctrl.assign([0.25, 1.0])
                native_model.opt.timestep = 0.001
                native_model.opt.integrator = solver.mj_model.opt.integrator
                reference_data = mujoco.MjData(native_model)
                reference_data.ctrl[:] = [0.25, 1.0]
                reference_data.qpos[0] = 0.2
                reference_data.qvel[0] = 0.5

                for _ in range(10):
                    solver.step(state_0, state_1, control, None, dt=0.001, observables=observables)
                    state_0, state_1 = state_1, state_0
                    mujoco.mj_step(native_model, reference_data)

                    for name in ("act", "actuator_force", "qfrc_actuator"):
                        actual = (
                            getattr(solver.mj_data, name)
                            if use_mujoco_cpu
                            else getattr(solver.mjw_data, name).numpy()[0]
                        )
                        # Native MuJoCo-Warp has sub-micro-unit LuGre state differences
                        # near zero speed; force and velocity retain tighter checks.
                        atol = 1.0e-6 if name == "act" else 1.0e-7
                        np.testing.assert_allclose(actual, getattr(reference_data, name), rtol=1.0e-4, atol=atol)
                    np.testing.assert_allclose(state_0.joint_qd.numpy(), reference_data.qvel, rtol=1.0e-4, atol=1.0e-7)
                    np.testing.assert_allclose(
                        observables.qfrc_actuator.numpy(), reference_data.qfrc_actuator, rtol=1.0e-4, atol=1.0e-7
                    )

                solver.reset(state_0)
                reset_act = solver.mj_data.act if use_mujoco_cpu else solver.mjw_data.act.numpy()[0]
                np.testing.assert_array_equal(reset_act, np.zeros(solver.mj_model.na))

    @requires(*MUJOCO_MODULES)
    def test_mjcf_dcmotor_multiworld_control_and_reset(self):
        """Keep direct-control ordering and activation resets independent across worlds."""
        robot_builder = ModelBuilder()
        robot_builder.add_mjcf(MJCF_DCMOTOR_ACTUATOR)
        builder = ModelBuilder()
        builder.add_world(robot_builder)
        builder.add_world(robot_builder)
        model = builder.finalize()

        np.testing.assert_array_equal(model.mujoco.actuator_world.numpy(), [0, 1])
        np.testing.assert_array_equal(
            model.mujoco.ctrl_source.numpy(),
            [SolverMuJoCo.CtrlSource.CTRL_DIRECT, SolverMuJoCo.CtrlSource.CTRL_DIRECT],
        )

        solver = SolverMuJoCo(model, iterations=1, disable_contacts=True)
        state_0 = model.state()
        state_1 = model.state()
        control = model.control()
        control.mujoco.ctrl.assign([0.25, -0.15])
        solver.step(state_0, state_1, control, None, dt=0.001)

        np.testing.assert_allclose(solver.mjw_data.ctrl.numpy(), [[0.25], [-0.15]])
        activation_before_reset = solver.mjw_data.act.numpy().copy()
        self.assertGreater(float(np.max(np.abs(activation_before_reset))), 0.0)
        self.assertFalse(np.allclose(activation_before_reset[0], activation_before_reset[1]))

        world_mask = wp.array([True, False, False], dtype=wp.bool, device=model.device)
        solver.reset(state_1, world_mask=world_mask)
        activation_after_reset = solver.mjw_data.act.numpy()
        np.testing.assert_array_equal(activation_after_reset[0], np.zeros(solver.mj_model.na))
        np.testing.assert_array_equal(activation_after_reset[1], activation_before_reset[1])

    @requires(*MUJOCO_MODULES)
    def test_mjcf_dcmotor_multiworld_rejects_mismatch(self):
        """Reject high-level parameters and layouts that differ across replicated worlds."""
        first_world = ModelBuilder()
        first_world.add_mjcf(MJCF_DCMOTOR_ACTUATOR)
        second_world = ModelBuilder()
        second_world.add_mjcf(MJCF_DCMOTOR_ACTUATOR.replace('resistance="2"', 'resistance="3"'))
        builder = ModelBuilder()
        builder.add_world(first_world)
        builder.add_world(second_world)
        model = builder.finalize()

        with self.assertRaisesRegex(ValueError, "identical high-level DC-motor parameters"):
            SolverMuJoCo(model, iterations=1, disable_contacts=True)

        dc_type = SolverMuJoCo.CtrlType.DCMOTOR
        for worlds, types in (
            ([0, 0], [dc_type, dc_type]),
            ([0, 1], [dc_type, SolverMuJoCo.CtrlType.GENERAL]),
        ):
            with self.subTest(worlds=worlds, types=types):
                model.mujoco.actuator_world.assign(worlds)
                model.mujoco.ctrl_type.assign(types)
                with self.assertRaisesRegex(ValueError, "matching .*actuator layouts"):
                    SolverMuJoCo(model, iterations=1, disable_contacts=True)

        # Template-only fields must match even on compiled GENERAL rows.
        model.mujoco.actuator_world.assign([0, 1])
        model.mujoco.ctrl_type.fill_(SolverMuJoCo.CtrlType.GENERAL)
        for name in ("actuator_damping", "actuator_dampingpoly", "actuator_armature", "actuator_ctrlspec"):
            attribute = getattr(model.mujoco, name)
            original = attribute.numpy().copy()
            changed = original.copy()
            changed[1] += 1
            attribute.assign(changed)
            with self.subTest(attribute=name), self.assertRaisesRegex(ValueError, f"identical.*mujoco:{name}"):
                SolverMuJoCo(model, iterations=1, disable_contacts=True)
            attribute.assign(original)

    @requires(*MUJOCO_MODULES)
    def test_mjcf_dcmotor_runtime_updates_noncompiled_properties(self):
        """Update independent DC-motor properties without replacing compiled parameters."""
        for use_mujoco_cpu in (False, True):
            with self.subTest(use_mujoco_cpu=use_mujoco_cpu):
                builder = ModelBuilder()
                builder.add_mjcf(MJCF_DCMOTOR_ACTUATOR)
                model = builder.finalize()
                solver = SolverMuJoCo(
                    model,
                    iterations=1,
                    disable_contacts=True,
                    use_mujoco_cpu=use_mujoco_cpu,
                )

                if use_mujoco_cpu:
                    compiled = {
                        name: getattr(solver.mj_model, name).copy()
                        for name in ("actuator_gainprm", "actuator_biasprm", "actuator_dynprm", "actuator_forcerange")
                    }
                else:
                    compiled = {
                        name: getattr(solver.mjw_model, name).numpy().copy()
                        for name in ("actuator_gainprm", "actuator_biasprm", "actuator_dynprm", "actuator_forcerange")
                    }
                model.mujoco.actuator_ctrlrange.assign([[-0.5, 0.5]])
                model.mujoco.actuator_actrange.assign([[-0.25, 0.25]])
                model.mujoco.actuator_gear.assign([[4.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
                model.mujoco.actuator_cranklength.assign([0.3])

                solver.notify_model_changed(ModelFlags.ACTUATOR_PROPERTIES)
                # Joint-target updates must not overwrite a direct DC motor's compiled gains.
                model.joint_target_ke.fill_(17.0)
                model.joint_target_kd.fill_(5.0)
                solver.notify_model_changed(ModelFlags.JOINT_DOF_FORCE_PROPERTIES)

                attribute_names = (
                    "actuator_ctrlrange",
                    "actuator_actrange",
                    "actuator_gear",
                    "actuator_cranklength",
                    *compiled,
                )
                if use_mujoco_cpu:
                    actual_values = {name: getattr(solver.mj_model, name) for name in attribute_names}
                else:
                    actual_values = {name: getattr(solver.mjw_model, name).numpy()[0] for name in attribute_names}
                np.testing.assert_allclose(actual_values["actuator_ctrlrange"][0], [-0.5, 0.5])
                np.testing.assert_allclose(actual_values["actuator_actrange"][0], [-0.25, 0.25])
                np.testing.assert_allclose(
                    actual_values["actuator_gear"][0],
                    [4.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                )
                np.testing.assert_allclose(actual_values["actuator_cranklength"][0], 0.3)
                for name, expected in compiled.items():
                    np.testing.assert_allclose(
                        actual_values[name],
                        expected[0] if not use_mujoco_cpu else expected,
                    )

    @requires(*MUJOCO_MODULES)
    def test_parsing_ctrl_direct_false(self):
        """Test parsing with ctrl_direct=False."""
        builder = ModelBuilder()
        builder.add_mjcf(MJCF_ACTUATORS, ctrl_direct=False)

        self.assertEqual(len(builder.joint_target_mode), 11)
        for i in range(6):
            self.assertEqual(builder.joint_target_mode[i], int(JointTargetMode.NONE))
        self.assertEqual(builder.joint_target_mode[get_qd_start(builder, "joint_motor")], int(JointTargetMode.NONE))
        self.assertEqual(
            builder.joint_target_mode[get_qd_start(builder, "joint_pos_vel")], int(JointTargetMode.POSITION_VELOCITY)
        )
        self.assertEqual(
            builder.joint_target_mode[get_qd_start(builder, "joint_position")], int(JointTargetMode.POSITION)
        )
        self.assertEqual(
            builder.joint_target_mode[get_qd_start(builder, "joint_velocity")], int(JointTargetMode.VELOCITY)
        )
        self.assertEqual(builder.joint_target_mode[get_qd_start(builder, "joint_general")], int(JointTargetMode.NONE))

        self.assertEqual(builder.joint_target_ke[get_qd_start(builder, "joint_pos_vel")], 100.0)
        self.assertEqual(builder.joint_target_kd[get_qd_start(builder, "joint_pos_vel")], 10.0)
        self.assertEqual(builder.joint_target_ke[get_qd_start(builder, "joint_position")], 200.0)
        self.assertEqual(builder.joint_target_kd[get_qd_start(builder, "joint_velocity")], 20.0)

        model = builder.finalize()

        self.assertEqual(model.custom_frequency_counts.get("mujoco:actuator", 0), 8)

        joint_target_mode = model.joint_target_mode.numpy()
        joint_target_ke = model.joint_target_ke.numpy()
        joint_target_kd = model.joint_target_kd.numpy()

        for i in range(6):
            self.assertEqual(joint_target_mode[i], int(JointTargetMode.NONE))
        self.assertEqual(joint_target_mode[get_qd_start(builder, "joint_motor")], int(JointTargetMode.NONE))
        self.assertEqual(
            joint_target_mode[get_qd_start(builder, "joint_pos_vel")], int(JointTargetMode.POSITION_VELOCITY)
        )
        self.assertEqual(joint_target_mode[get_qd_start(builder, "joint_position")], int(JointTargetMode.POSITION))
        self.assertEqual(joint_target_mode[get_qd_start(builder, "joint_velocity")], int(JointTargetMode.VELOCITY))
        self.assertEqual(joint_target_mode[get_qd_start(builder, "joint_general")], int(JointTargetMode.NONE))

        self.assertEqual(joint_target_ke[get_qd_start(builder, "joint_pos_vel")], 100.0)
        self.assertEqual(joint_target_kd[get_qd_start(builder, "joint_pos_vel")], 10.0)
        self.assertEqual(joint_target_ke[get_qd_start(builder, "joint_position")], 200.0)
        self.assertEqual(joint_target_kd[get_qd_start(builder, "joint_velocity")], 20.0)

        ctrl_source = model.mujoco.ctrl_source.numpy()
        self.assertEqual(ctrl_source[0], SolverMuJoCo.CtrlSource.CTRL_DIRECT)
        for i in range(1, 5):
            self.assertEqual(ctrl_source[i], SolverMuJoCo.CtrlSource.JOINT_TARGET)
        self.assertEqual(ctrl_source[5], SolverMuJoCo.CtrlSource.CTRL_DIRECT)
        self.assertEqual(ctrl_source[6], SolverMuJoCo.CtrlSource.CTRL_DIRECT)
        self.assertEqual(ctrl_source[7], SolverMuJoCo.CtrlSource.CTRL_DIRECT)  # tendon actuator

        newton_gainprm = model.mujoco.actuator_gainprm.numpy()
        newton_biasprm = model.mujoco.actuator_biasprm.numpy()
        newton_ctrllimited = model.mujoco.actuator_ctrllimited.numpy()
        newton_ctrlrange = model.mujoco.actuator_ctrlrange.numpy()
        newton_trntype = model.mujoco.actuator_trntype.numpy()
        newton_gear = model.mujoco.actuator_gear.numpy()

        self.assertEqual(joint_target_ke[get_qd_start(builder, "joint_pos_vel")], 100.0)
        self.assertEqual(joint_target_kd[get_qd_start(builder, "joint_pos_vel")], 10.0)
        self.assertEqual(joint_target_ke[get_qd_start(builder, "joint_position")], 200.0)
        self.assertEqual(joint_target_kd[get_qd_start(builder, "joint_velocity")], 20.0)

        np.testing.assert_allclose(newton_gainprm[5, :3], [50.0, 0.0, 0.0], atol=1e-5)
        np.testing.assert_allclose(newton_biasprm[5, :3], [0.0, -50.0, -5.0], atol=1e-5)
        self.assertEqual(newton_ctrllimited[5], True)
        np.testing.assert_allclose(newton_ctrlrange[5], [-1.0, 1.0], atol=1e-5)
        self.assertEqual(newton_trntype[5], 0)
        np.testing.assert_allclose(newton_gainprm[6, :3], [30.0, 0.0, 0.0], atol=1e-5)
        self.assertEqual(newton_trntype[6], 4)  # body
        # Tendon actuator
        np.testing.assert_allclose(newton_gainprm[7, :3], [1.0, 0.0, 0.0], atol=1e-5)  # motor default
        self.assertEqual(newton_trntype[7], 2)  # tendon
        np.testing.assert_allclose(newton_gear[7], [2.0, 0.0, 0.0, 0.0, 0.0, 0.0], atol=1e-5)

        solver = SolverMuJoCo(model, iterations=1, disable_contacts=True)
        mj_model = solver.mj_model

        self.assertEqual(mj_model.nu, 8)
        self.assertEqual(mj_model.nq, 12)
        self.assertEqual(mj_model.nv, 11)

        mjc_ctrl_source = solver.mjc_actuator_ctrl_source.numpy()
        mjc_to_newton = solver.mjc_actuator_to_newton_idx.numpy()

        for mj_idx in range(mj_model.nu):
            if mjc_ctrl_source[mj_idx] == SolverMuJoCo.CtrlSource.CTRL_DIRECT:
                newton_idx = mjc_to_newton[mj_idx]
                np.testing.assert_allclose(
                    mj_model.actuator_gainprm[mj_idx, :3],
                    newton_gainprm[newton_idx, :3],
                    atol=1e-5,
                )
                np.testing.assert_allclose(
                    mj_model.actuator_biasprm[mj_idx, :3],
                    newton_biasprm[newton_idx, :3],
                    atol=1e-5,
                )
                np.testing.assert_allclose(
                    mj_model.actuator_gear[mj_idx],
                    newton_gear[newton_idx],
                    atol=1e-5,
                )
            else:
                idx = mjc_to_newton[mj_idx]
                if idx >= 0:
                    kp = joint_target_ke[idx]
                    kd = joint_target_kd[idx]
                    mode = joint_target_mode[idx]
                    if mode == int(JointTargetMode.POSITION):
                        np.testing.assert_allclose(mj_model.actuator_gainprm[mj_idx, 0], kp, atol=1e-5)
                        np.testing.assert_allclose(mj_model.actuator_biasprm[mj_idx, 1], -kp, atol=1e-5)
                        np.testing.assert_allclose(mj_model.actuator_biasprm[mj_idx, 2], -kd, atol=1e-5)
                    elif mode == int(JointTargetMode.POSITION_VELOCITY):
                        np.testing.assert_allclose(mj_model.actuator_gainprm[mj_idx, 0], kp, atol=1e-5)
                        np.testing.assert_allclose(mj_model.actuator_biasprm[mj_idx, 1], -kp, atol=1e-5)
                else:
                    dof_idx = -(idx + 2)
                    kd = joint_target_kd[dof_idx]
                    np.testing.assert_allclose(mj_model.actuator_gainprm[mj_idx, 0], kd, atol=1e-5)
                    np.testing.assert_allclose(mj_model.actuator_biasprm[mj_idx, 2], -kd, atol=1e-5)

    @requires(*MUJOCO_MODULES)
    def test_joint_target_distinct_position_velocity_ranges(self):
        """Position + velocity actuators on one joint keep separate ctrl/force ranges.

        The two are merged into a single POSITION_VELOCITY joint target, then rebuilt
        as two mj_model actuators; each must carry its own authored range.
        """
        mjcf = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="dual_actuator">
    <option gravity="0 0 0"/>
    <worldbody>
        <body name="link" pos="0 0 0">
            <joint name="j" axis="0 0 1" type="hinge"/>
            <geom type="box" size="0.1 0.1 0.1" mass="1"/>
        </body>
    </worldbody>
    <actuator>
        <position name="p" joint="j" kp="100" forcerange="-7 7" forcelimited="true" ctrlrange="-2 2" ctrllimited="true"/>
        <velocity name="v" joint="j" kv="10" forcerange="-3 3" forcelimited="true" ctrlrange="-5 5" ctrllimited="true"/>
    </actuator>
</mujoco>
"""
        builder = ModelBuilder()
        builder.add_mjcf(mjcf, ctrl_direct=False)
        model = builder.finalize()

        self.assertEqual(
            model.joint_target_mode.numpy()[get_qd_start(builder, "j")],
            int(JointTargetMode.POSITION_VELOCITY),
        )

        solver = SolverMuJoCo(model, iterations=1, disable_contacts=True)
        mj_model = solver.mj_model
        self.assertEqual(mj_model.nu, 2)

        mjc_ctrl_source = solver.mjc_actuator_ctrl_source.numpy()
        mjc_to_newton = solver.mjc_actuator_to_newton_idx.numpy()

        seen_position = False
        seen_velocity = False
        for mj_idx in range(mj_model.nu):
            self.assertEqual(mjc_ctrl_source[mj_idx], SolverMuJoCo.CtrlSource.JOINT_TARGET)
            # JOINT_TARGET: idx >= 0 is a position sub-actuator, idx <= -2 is velocity.
            if mjc_to_newton[mj_idx] >= 0:
                seen_position = True
                np.testing.assert_allclose(mj_model.actuator_forcerange[mj_idx], [-7.0, 7.0], atol=1e-5)
                np.testing.assert_allclose(mj_model.actuator_ctrlrange[mj_idx], [-2.0, 2.0], atol=1e-5)
            else:
                seen_velocity = True
                np.testing.assert_allclose(mj_model.actuator_forcerange[mj_idx], [-3.0, 3.0], atol=1e-5)
                np.testing.assert_allclose(mj_model.actuator_ctrlrange[mj_idx], [-5.0, 5.0], atol=1e-5)
            self.assertTrue(bool(mj_model.actuator_forcelimited[mj_idx]))
            self.assertTrue(bool(mj_model.actuator_ctrllimited[mj_idx]))

        self.assertTrue(seen_position, "no position sub-actuator found")
        self.assertTrue(seen_velocity, "no velocity sub-actuator found")

    @requires(*MUJOCO_MODULES)
    def test_ball_joint_target_ranges_applied_to_all_axes(self):
        """Ball-joint axes share the actuator-range row stored at the joint's base DOF."""
        mjcf = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="ball">
    <option gravity="0 0 0"/>
    <worldbody>
        <body name="link" pos="0 0 0">
            <joint name="bj" type="ball"/>
            <geom type="box" size="0.1 0.1 0.1" mass="1"/>
        </body>
    </worldbody>
    <actuator>
        <position name="p" joint="bj" kp="100" forcerange="-7 7" forcelimited="true" ctrlrange="-2 2" ctrllimited="true"/>
        <velocity name="v" joint="bj" kv="10" forcerange="-3 3" forcelimited="true" ctrlrange="-5 5" ctrllimited="true"/>
    </actuator>
</mujoco>
"""
        for use_mujoco_cpu in (False, True):
            with self.subTest(use_mujoco_cpu=use_mujoco_cpu):
                builder = ModelBuilder()
                builder.add_mjcf(mjcf, ctrl_direct=False)
                model = builder.finalize()

                solver = SolverMuJoCo(model, iterations=1, disable_contacts=True, use_mujoco_cpu=use_mujoco_cpu)
                mj_model = solver.mj_model
                self.assertEqual(mj_model.nu, 6)
                mjc_to_newton = solver.mjc_actuator_to_newton_idx.numpy()
                for mj_idx in range(mj_model.nu):
                    if mjc_to_newton[mj_idx] >= 0:
                        np.testing.assert_allclose(mj_model.actuator_forcerange[mj_idx], [-7.0, 7.0], atol=1e-5)
                        np.testing.assert_allclose(mj_model.actuator_ctrlrange[mj_idx], [-2.0, 2.0], atol=1e-5)
                    else:
                        np.testing.assert_allclose(mj_model.actuator_forcerange[mj_idx], [-3.0, 3.0], atol=1e-5)
                        np.testing.assert_allclose(mj_model.actuator_ctrlrange[mj_idx], [-5.0, 5.0], atol=1e-5)
                    self.assertTrue(bool(mj_model.actuator_forcelimited[mj_idx]))
                    self.assertTrue(bool(mj_model.actuator_ctrllimited[mj_idx]))

                model.mujoco.actuator_ctrlrange.assign([[-4.0, 4.0], [-6.0, 6.0]])
                model.mujoco.actuator_forcerange.assign([[-1.0, 2.0], [-3.0, 4.0]])
                solver.notify_model_changed(ModelFlags.ACTUATOR_PROPERTIES)
                for mj_idx in range(mj_model.nu):
                    expected = [-4.0, 4.0] if mjc_to_newton[mj_idx] >= 0 else [-6.0, 6.0]
                    np.testing.assert_allclose(solver.mjw_model.actuator_ctrlrange.numpy()[0, mj_idx], expected)
                    expected_force = [-1.0, 2.0] if mjc_to_newton[mj_idx] >= 0 else [-3.0, 4.0]
                    np.testing.assert_allclose(solver.mjw_model.actuator_forcerange.numpy()[0, mj_idx], expected_force)
                    if use_mujoco_cpu:
                        np.testing.assert_allclose(mj_model.actuator_forcerange[mj_idx], expected_force)

    @requires(*MUJOCO_MODULES)
    def test_parsing_ctrl_direct_true(self):
        """Test parsing with ctrl_direct=True."""
        builder = ModelBuilder()
        builder.add_mjcf(MJCF_ACTUATORS, ctrl_direct=True)

        self.assertEqual(builder.joint_target_mode[get_qd_start(builder, "joint_motor")], int(JointTargetMode.NONE))
        self.assertEqual(builder.joint_target_mode[get_qd_start(builder, "joint_pos_vel")], int(JointTargetMode.NONE))
        self.assertEqual(builder.joint_target_mode[get_qd_start(builder, "joint_position")], int(JointTargetMode.NONE))
        self.assertEqual(builder.joint_target_mode[get_qd_start(builder, "joint_velocity")], int(JointTargetMode.NONE))
        self.assertEqual(builder.joint_target_mode[get_qd_start(builder, "joint_general")], int(JointTargetMode.NONE))

        model = builder.finalize()

        self.assertEqual(model.custom_frequency_counts.get("mujoco:actuator", 0), 8)

        joint_target_mode = model.joint_target_mode.numpy()
        self.assertEqual(joint_target_mode[get_qd_start(builder, "joint_motor")], int(JointTargetMode.NONE))
        self.assertEqual(joint_target_mode[get_qd_start(builder, "joint_pos_vel")], int(JointTargetMode.NONE))
        self.assertEqual(joint_target_mode[get_qd_start(builder, "joint_position")], int(JointTargetMode.NONE))
        self.assertEqual(joint_target_mode[get_qd_start(builder, "joint_velocity")], int(JointTargetMode.NONE))
        self.assertEqual(joint_target_mode[get_qd_start(builder, "joint_general")], int(JointTargetMode.NONE))

        ctrl_source = model.mujoco.ctrl_source.numpy()
        for i in range(8):
            self.assertEqual(ctrl_source[i], SolverMuJoCo.CtrlSource.CTRL_DIRECT)

        newton_gainprm = model.mujoco.actuator_gainprm.numpy()
        newton_biasprm = model.mujoco.actuator_biasprm.numpy()

        # Verify tendon actuator trntype
        newton_trntype = model.mujoco.actuator_trntype.numpy()
        self.assertEqual(newton_trntype[7], 2)  # tendon

        solver = SolverMuJoCo(model, iterations=1, disable_contacts=True)
        mj_model = solver.mj_model

        self.assertEqual(mj_model.nu, 8)
        self.assertEqual(mj_model.nq, 12)
        self.assertEqual(mj_model.nv, 11)

        mjc_to_newton = solver.mjc_actuator_to_newton_idx.numpy()

        for mj_idx in range(mj_model.nu):
            newton_idx = mjc_to_newton[mj_idx]
            np.testing.assert_allclose(
                mj_model.actuator_gainprm[mj_idx, :3],
                newton_gainprm[newton_idx, :3],
                atol=1e-5,
            )
            np.testing.assert_allclose(
                mj_model.actuator_biasprm[mj_idx, :3],
                newton_biasprm[newton_idx, :3],
                atol=1e-5,
            )

    @requires(*MUJOCO_MODULES)
    def test_multiworld_ctrl_direct_false(self):
        """Test multiworld with ctrl_direct=False."""
        robot_builder = ModelBuilder()
        robot_builder.add_mjcf(MJCF_ACTUATORS, ctrl_direct=False)

        main_builder = ModelBuilder()
        main_builder.add_world(robot_builder)
        main_builder.add_world(robot_builder)
        model = main_builder.finalize()

        self.assertEqual(model.custom_frequency_counts.get("mujoco:actuator", 0), 16)

        actuator_world = model.mujoco.actuator_world.numpy()
        self.assertEqual(len(actuator_world), 16)
        for i in range(8):
            self.assertEqual(actuator_world[i], 0)
        for i in range(8, 16):
            self.assertEqual(actuator_world[i], 1)

        ctrl_source = model.mujoco.ctrl_source.numpy()
        for w in range(2):
            offset = w * 8
            self.assertEqual(ctrl_source[offset + 0], SolverMuJoCo.CtrlSource.CTRL_DIRECT)
            for i in range(1, 5):
                self.assertEqual(ctrl_source[offset + i], SolverMuJoCo.CtrlSource.JOINT_TARGET)
            self.assertEqual(ctrl_source[offset + 5], SolverMuJoCo.CtrlSource.CTRL_DIRECT)
            self.assertEqual(ctrl_source[offset + 6], SolverMuJoCo.CtrlSource.CTRL_DIRECT)
            self.assertEqual(ctrl_source[offset + 7], SolverMuJoCo.CtrlSource.CTRL_DIRECT)  # tendon

        solver = SolverMuJoCo(model, iterations=1, disable_contacts=True)
        mj_model = solver.mj_model

        self.assertEqual(mj_model.nu, 8)
        self.assertEqual(mj_model.nq, 12)
        self.assertEqual(mj_model.nv, 11)

        mjw_gainprm = solver.mjw_model.actuator_gainprm.numpy()
        mjw_biasprm = solver.mjw_model.actuator_biasprm.numpy()

        for world in range(2):
            np.testing.assert_allclose(mjw_gainprm[world, 0, 0], 100.0, atol=1e-5)
            np.testing.assert_allclose(mjw_biasprm[world, 0, 1], -100.0, atol=1e-5)
            np.testing.assert_allclose(mjw_gainprm[world, 1, 0], 10.0, atol=1e-5)
            np.testing.assert_allclose(mjw_biasprm[world, 1, 2], -10.0, atol=1e-5)
            np.testing.assert_allclose(mjw_gainprm[world, 2, 0], 200.0, atol=1e-5)
            np.testing.assert_allclose(mjw_biasprm[world, 2, 1], -200.0, atol=1e-5)
            np.testing.assert_allclose(mjw_gainprm[world, 3, 0], 20.0, atol=1e-5)
            np.testing.assert_allclose(mjw_biasprm[world, 3, 2], -20.0, atol=1e-5)
            np.testing.assert_allclose(mjw_gainprm[world, 4, 0], 1.0, atol=1e-5)
            np.testing.assert_allclose(mjw_gainprm[world, 5, 0], 50.0, atol=1e-5)
            np.testing.assert_allclose(mjw_biasprm[world, 5, 1], -50.0, atol=1e-5)
            np.testing.assert_allclose(mjw_gainprm[world, 6, 0], 30.0, atol=1e-5)

    @requires(*MUJOCO_MODULES)
    def test_multiworld_ctrl_direct_true(self):
        """Test multiworld with ctrl_direct=True."""
        robot_builder = ModelBuilder()
        robot_builder.add_mjcf(MJCF_ACTUATORS, ctrl_direct=True)

        main_builder = ModelBuilder()
        main_builder.add_world(robot_builder)
        main_builder.add_world(robot_builder)
        model = main_builder.finalize()

        self.assertEqual(model.custom_frequency_counts.get("mujoco:actuator", 0), 16)

        ctrl_source = model.mujoco.ctrl_source.numpy()
        for i in range(16):
            self.assertEqual(ctrl_source[i], SolverMuJoCo.CtrlSource.CTRL_DIRECT)

        newton_gainprm = model.mujoco.actuator_gainprm.numpy()
        newton_biasprm = model.mujoco.actuator_biasprm.numpy()

        solver = SolverMuJoCo(model, iterations=1, disable_contacts=True)
        mj_model = solver.mj_model

        self.assertEqual(mj_model.nu, 8)
        self.assertEqual(mj_model.nq, 12)
        self.assertEqual(mj_model.nv, 11)

        mjc_to_newton = solver.mjc_actuator_to_newton_idx.numpy()
        np.testing.assert_array_equal(
            solver.mjc_actuator_to_newton_actuator.numpy(), [mjc_to_newton, mjc_to_newton + 8]
        )

        for mj_idx in range(mj_model.nu):
            newton_idx = mjc_to_newton[mj_idx]
            np.testing.assert_allclose(
                mj_model.actuator_gainprm[mj_idx, :3],
                newton_gainprm[newton_idx, :3],
                atol=1e-5,
            )
            np.testing.assert_allclose(
                mj_model.actuator_biasprm[mj_idx, :3],
                newton_biasprm[newton_idx, :3],
                atol=1e-5,
            )

        mjw_gainprm = solver.mjw_model.actuator_gainprm.numpy()
        mjw_biasprm = solver.mjw_model.actuator_biasprm.numpy()

        for world in range(2):
            for mj_idx in range(mj_model.nu):
                newton_idx = mjc_to_newton[mj_idx]
                world_newton_idx = world * 8 + newton_idx
                np.testing.assert_allclose(
                    mjw_gainprm[world, mj_idx, :3],
                    newton_gainprm[world_newton_idx, :3],
                    atol=1e-5,
                )
                np.testing.assert_allclose(
                    mjw_biasprm[world, mj_idx, :3],
                    newton_biasprm[world_newton_idx, :3],
                    atol=1e-5,
                )

    @requires(*MUJOCO_MODULES)
    def test_ordering_matches_native_mujoco(self):
        """Test actuator ordering matches native MuJoCo loading."""
        native_model = SolverMuJoCo.import_mujoco()[0].MjModel.from_xml_string(MJCF_ACTUATORS)

        builder = ModelBuilder()
        builder.add_mjcf(MJCF_ACTUATORS, ctrl_direct=True)
        model = builder.finalize()

        solver = SolverMuJoCo(model, iterations=1, disable_contacts=True)
        newton_mj = solver.mj_model

        self.assertEqual(native_model.nu, newton_mj.nu)

        for i in range(native_model.nu):
            np.testing.assert_allclose(
                native_model.actuator_gainprm[i, :3],
                newton_mj.actuator_gainprm[i, :3],
                atol=1e-5,
            )
            np.testing.assert_allclose(
                native_model.actuator_biasprm[i, :3],
                newton_mj.actuator_biasprm[i, :3],
                atol=1e-5,
            )
            self.assertEqual(
                native_model.actuator_trnid[i, 0],
                newton_mj.actuator_trnid[i, 0],
            )

    @requires(*MUJOCO_MODULES)
    def test_multiworld_joint_target_gains_update(self):
        """Test that JOINT_TARGET gains update correctly in multiworld setup."""
        robot_builder = ModelBuilder()
        robot_builder.add_mjcf(MJCF_ACTUATORS, ctrl_direct=False)

        main_builder = ModelBuilder()
        main_builder.add_world(robot_builder)
        main_builder.add_world(robot_builder)
        model = main_builder.finalize()

        solver = SolverMuJoCo(model, iterations=1, disable_contacts=True)

        initial_gainprm = solver.mjw_model.actuator_gainprm.numpy().copy()

        for world in range(2):
            np.testing.assert_allclose(initial_gainprm[world, 0, 0], 100.0, atol=1e-5)
            np.testing.assert_allclose(initial_gainprm[world, 2, 0], 200.0, atol=1e-5)

        new_ke = model.joint_target_ke.numpy()
        new_kd = model.joint_target_kd.numpy()

        dofs_per_world = robot_builder.joint_dof_count
        for world in range(2):
            offset = world * dofs_per_world
            pos_vel_dof = offset + get_qd_start(robot_builder, "joint_pos_vel")
            position_dof = offset + get_qd_start(robot_builder, "joint_position")
            velocity_dof = offset + get_qd_start(robot_builder, "joint_velocity")
            new_ke[pos_vel_dof] = 500.0 + world * 100
            new_kd[pos_vel_dof] = 50.0 + world * 10
            new_ke[position_dof] = 800.0 + world * 100
            new_kd[velocity_dof] = 80.0 + world * 10

        model.joint_target_ke.assign(new_ke)
        model.joint_target_kd.assign(new_kd)

        solver.notify_model_changed(ModelFlags.JOINT_DOF_PROPERTIES)

        updated_gainprm = solver.mjw_model.actuator_gainprm.numpy()
        updated_biasprm = solver.mjw_model.actuator_biasprm.numpy()

        np.testing.assert_allclose(updated_gainprm[0, 0, 0], 500.0, atol=1e-5)
        np.testing.assert_allclose(updated_biasprm[0, 0, 1], -500.0, atol=1e-5)
        np.testing.assert_allclose(updated_gainprm[0, 1, 0], 50.0, atol=1e-5)
        np.testing.assert_allclose(updated_biasprm[0, 1, 2], -50.0, atol=1e-5)
        np.testing.assert_allclose(updated_gainprm[0, 2, 0], 800.0, atol=1e-5)
        np.testing.assert_allclose(updated_biasprm[0, 2, 1], -800.0, atol=1e-5)
        np.testing.assert_allclose(updated_gainprm[0, 3, 0], 80.0, atol=1e-5)
        np.testing.assert_allclose(updated_biasprm[0, 3, 2], -80.0, atol=1e-5)

        np.testing.assert_allclose(updated_gainprm[1, 0, 0], 600.0, atol=1e-5)
        np.testing.assert_allclose(updated_biasprm[1, 0, 1], -600.0, atol=1e-5)
        np.testing.assert_allclose(updated_gainprm[1, 1, 0], 60.0, atol=1e-5)
        np.testing.assert_allclose(updated_biasprm[1, 1, 2], -60.0, atol=1e-5)
        np.testing.assert_allclose(updated_gainprm[1, 2, 0], 900.0, atol=1e-5)
        np.testing.assert_allclose(updated_biasprm[1, 2, 1], -900.0, atol=1e-5)
        np.testing.assert_allclose(updated_gainprm[1, 3, 0], 90.0, atol=1e-5)
        np.testing.assert_allclose(updated_biasprm[1, 3, 2], -90.0, atol=1e-5)

        for world in range(2):
            np.testing.assert_allclose(updated_gainprm[world, 4, 0], initial_gainprm[world, 4, 0], atol=1e-5)
            np.testing.assert_allclose(updated_gainprm[world, 5, 0], initial_gainprm[world, 5, 0], atol=1e-5)

    @requires(*MUJOCO_MODULES)
    def test_multiworld_ctrl_direct_gains_update(self):
        """Test that CTRL_DIRECT actuator gains update correctly in multiworld setup."""
        robot_builder = ModelBuilder()
        robot_builder.add_mjcf(MJCF_ACTUATORS, ctrl_direct=False)

        main_builder = ModelBuilder()
        main_builder.add_world(robot_builder)
        main_builder.add_world(robot_builder)
        model = main_builder.finalize()

        solver = SolverMuJoCo(model, iterations=1, disable_contacts=True)

        initial_gainprm = solver.mjw_model.actuator_gainprm.numpy().copy()
        initial_biasprm = solver.mjw_model.actuator_biasprm.numpy().copy()

        for world in range(2):
            np.testing.assert_allclose(initial_gainprm[world, 4, 0], 1.0, atol=1e-5)
            np.testing.assert_allclose(initial_gainprm[world, 5, 0], 50.0, atol=1e-5)
            np.testing.assert_allclose(initial_biasprm[world, 5, 1], -50.0, atol=1e-5)
            np.testing.assert_allclose(initial_gainprm[world, 6, 0], 30.0, atol=1e-5)

        new_gainprm = model.mujoco.actuator_gainprm.numpy()
        new_biasprm = model.mujoco.actuator_biasprm.numpy()

        actuators_per_world = 8
        for world in range(2):
            offset = world * actuators_per_world
            new_gainprm[offset + 5, 0] = 150.0 + world * 50
            new_biasprm[offset + 5, 1] = -150.0 - world * 50
            new_biasprm[offset + 5, 2] = -15.0 - world * 5
            new_gainprm[offset + 6, 0] = 90.0 + world * 30

        model.mujoco.actuator_gainprm.assign(new_gainprm)
        model.mujoco.actuator_biasprm.assign(new_biasprm)

        solver.notify_model_changed(ModelFlags.ACTUATOR_PROPERTIES)

        updated_gainprm = solver.mjw_model.actuator_gainprm.numpy()
        updated_biasprm = solver.mjw_model.actuator_biasprm.numpy()

        np.testing.assert_allclose(updated_gainprm[0, 5, 0], 150.0, atol=1e-5)
        np.testing.assert_allclose(updated_biasprm[0, 5, 1], -150.0, atol=1e-5)
        np.testing.assert_allclose(updated_biasprm[0, 5, 2], -15.0, atol=1e-5)
        np.testing.assert_allclose(updated_gainprm[0, 6, 0], 90.0, atol=1e-5)

        np.testing.assert_allclose(updated_gainprm[1, 5, 0], 200.0, atol=1e-5)
        np.testing.assert_allclose(updated_biasprm[1, 5, 1], -200.0, atol=1e-5)
        # biasprm[2] is set per-world from user custom attributes.
        np.testing.assert_allclose(updated_biasprm[1, 5, 2], -20.0, atol=1e-5)
        np.testing.assert_allclose(updated_gainprm[1, 6, 0], 120.0, atol=1e-5)

        for world in range(2):
            np.testing.assert_allclose(updated_gainprm[world, 0, 0], initial_gainprm[world, 0, 0], atol=1e-5)
            np.testing.assert_allclose(updated_gainprm[world, 1, 0], initial_gainprm[world, 1, 0], atol=1e-5)
            np.testing.assert_allclose(updated_gainprm[world, 2, 0], initial_gainprm[world, 2, 0], atol=1e-5)
            np.testing.assert_allclose(updated_gainprm[world, 3, 0], initial_gainprm[world, 3, 0], atol=1e-5)

    def test_combined_joint_per_dof_actuators(self):
        """Test that actuators targeting individual MJCF joints apply gains only to specific DOFs.

        When a body has multiple MJCF joints, Newton combines them into one joint.
        This test verifies that actuators targeting individual MJCF joint names
        correctly apply gains to only the corresponding DOF, not all DOFs.
        """
        # MJCF with multiple joints in one body - will be combined into a single Newton joint
        mjcf_combined_joints = """<?xml version="1.0" encoding="utf-8"?>
        <mujoco model="test_combined_joints">
            <option gravity="0 0 0"/>
            <worldbody>
                <body name="base" pos="0 0 1">
                    <freejoint name="root"/>
                    <geom type="sphere" size="0.1" mass="1"/>
                    <body name="arm" pos="0.2 0 0">
                        <!-- Three joints in one body - combined into one Newton D6 joint -->
                        <joint name="shoulder_x" type="hinge" axis="1 0 0"/>
                        <joint name="shoulder_y" type="hinge" axis="0 1 0"/>
                        <joint name="shoulder_z" type="hinge" axis="0 0 1"/>
                        <geom type="box" size="0.1 0.1 0.1" mass="1"/>
                    </body>
                </body>
            </worldbody>
            <actuator>
                <!-- Target individual MJCF joints with different gains -->
                <position name="pos_x" joint="shoulder_x" kp="100"/>
                <position name="pos_y" joint="shoulder_y" kp="200"/>
                <velocity name="vel_z" joint="shoulder_z" kv="30"/>
            </actuator>
        </mujoco>
        """

        builder = ModelBuilder()
        builder.add_mjcf(mjcf_combined_joints, ctrl_direct=False)

        # Verify the combined joint was created
        combined_name = "test_combined_joints/worldbody/base/arm/shoulder_x_shoulder_y_shoulder_z"
        self.assertIn(combined_name, builder.joint_label)

        # Get the qd_start for the combined joint
        combined_joint_idx = builder.joint_label.index(combined_name)
        qd_start = builder.joint_qd_start[combined_joint_idx]

        # The free joint has 6 DOFs (0-5), so the combined joint DOFs start at 6
        # shoulder_x -> DOF 6, shoulder_y -> DOF 7, shoulder_z -> DOF 8
        self.assertEqual(qd_start, 6)

        # Verify gains are applied to specific DOFs, not all DOFs
        # DOF 6 (shoulder_x): kp=100, kv=0 -> POSITION mode
        self.assertEqual(builder.joint_target_ke[6], 100.0)
        self.assertEqual(builder.joint_target_kd[6], 0.0)
        self.assertEqual(builder.joint_target_mode[6], int(JointTargetMode.POSITION))

        # DOF 7 (shoulder_y): kp=200, kv=0 -> POSITION mode
        self.assertEqual(builder.joint_target_ke[7], 200.0)
        self.assertEqual(builder.joint_target_kd[7], 0.0)
        self.assertEqual(builder.joint_target_mode[7], int(JointTargetMode.POSITION))

        # DOF 8 (shoulder_z): kp=0, kv=30 -> VELOCITY mode
        self.assertEqual(builder.joint_target_ke[8], 0.0)
        self.assertEqual(builder.joint_target_kd[8], 30.0)
        self.assertEqual(builder.joint_target_mode[8], int(JointTargetMode.VELOCITY))

        # Verify freejoint DOFs (0-5) are not affected
        for i in range(6):
            self.assertEqual(builder.joint_target_mode[i], int(JointTargetMode.NONE))

    @requires("pxr.Usd", *MUJOCO_MODULES)
    def test_usd_actuator_cartpole(self):
        """Test basic actuator parsing from the MjcActuator schema"""
        builder = ModelBuilder()
        SolverMuJoCo.register_custom_attributes(builder)

        builder.add_usd(get_asset("cartpole_mjc.usda"))

        model = builder.finalize()
        solver = SolverMuJoCo(model)
        self.assertTrue(hasattr(model, "mujoco"))
        self.assertTrue(hasattr(model.mujoco, "actuator_gear"))
        np.testing.assert_array_equal(model.mujoco.actuator_ctrllimited.numpy(), [True])
        np.testing.assert_allclose(model.mujoco.actuator_ctrlrange.numpy(), [[-3.0, 3.0]])
        np.testing.assert_allclose(model.mujoco.actuator_gear.numpy(), [[50.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
        np.testing.assert_array_equal(solver.mjw_model.actuator_ctrllimited.numpy(), [True])
        np.testing.assert_allclose(solver.mjw_model.actuator_ctrlrange.numpy(), [[[-3.0, 3.0]]])
        np.testing.assert_allclose(solver.mjw_model.actuator_gear.numpy(), [[[50.0, 0.0, 0.0, 0.0, 0.0, 0.0]]])
        np.testing.assert_array_equal(solver.mjw_model.actuator_trnid.numpy(), [[0, -1]])
        np.testing.assert_array_equal(solver.mjw_model.actuator_trntype.numpy(), [0])


MJCF_SITE_ACTUATOR = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="test_site_actuator">
    <option gravity="0 0 -9.81"/>
    <worldbody>
        <body name="base" pos="0 0 1">
            <freejoint name="root"/>
            <geom type="box" size="0.1 0.1 0.1" mass="1"/>
            <site name="sensor_site" pos="0.1 0 0"/>
            <body name="arm" pos="0.2 0 0">
                <joint name="elbow" axis="0 1 0" type="hinge"/>
                <geom type="box" size="0.05 0.05 0.2" mass="0.5"/>
                <site name="ee_site" pos="0 0 0.2"/>
            </body>
        </body>
    </worldbody>
    <actuator>
        <general name="site_motor" site="ee_site" gainprm="25 0 0" biasprm="0 -25 -2"/>
        <motor name="elbow_motor" joint="elbow"/>
    </actuator>
</mujoco>
"""

MJCF_DAMPER_ACTUATOR = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="test_damper_actuator">
    <option gravity="0 0 0"/>
    <default>
        <damper ctrlrange="0 2"/>
    </default>
    <worldbody>
        <body name="body">
            <joint name="hinge"/>
            <geom type="sphere" size="0.1" mass="1"/>
        </body>
    </worldbody>
    <actuator>
        <damper name="drive" joint="hinge" kv="4"/>
    </actuator>
</mujoco>
"""


MJCF_MUSCLE_ACTUATOR = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="test_muscle_actuator">
    <option gravity="0 0 0" timestep="0.01"/>
    <default>
        <muscle timeconst="0.02 0.05" range="0.8 1.2"
                force="5" scale="250" lmin="0.6" lmax="1.7"
                vmax="1.8" fpmax="1.4" fvmax="1.5"/>
    </default>
    <worldbody>
        <body name="body">
            <joint name="slide" type="slide" axis="1 0 0"/>
            <geom type="sphere" size="0.1" mass="1"/>
        </body>
    </worldbody>
    <actuator>
        <muscle name="drive" joint="slide" lengthrange="0.5 1.5"/>
    </actuator>
</mujoco>
"""

MJCF_JOINT_IN_PARENT_ACTUATOR = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="test_joint_in_parent_actuator">
    <option gravity="0 0 0"/>
    <worldbody>
        <body name="body">
            <joint name="ball" type="ball"/>
            <geom type="sphere" size="0.1" mass="1"/>
        </body>
    </worldbody>
    <actuator>
        <general name="parent_motor" jointinparent="ball" gear="1 2 3 0 0 0"/>
    </actuator>
</mujoco>
"""

MJCF_SLIDERCRANK_ACTUATOR = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="test_slidercrank_actuator">
    <option gravity="0 0 0"/>
    <worldbody>
        <site name="slider" pos="0 -0.1 0" zaxis="1 0.5 0"/>
        <body name="body">
            <joint name="hinge" damping="0.1"/>
            <geom type="capsule" size="0.01" fromto="0 0 0 0.2 0 0" mass="1"/>
            <site name="crank" pos="0.1 0 0"/>
        </body>
    </worldbody>
    <actuator>
        <position name="drive" cranksite="crank" slidersite="slider" cranklength="0.08" kp="30"/>
    </actuator>
</mujoco>
"""

MJCF_SITE_ACTUATOR_WITH_REFSITE = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="test_site_actuator_refsite">
    <worldbody>
        <body name="base">
            <freejoint/>
            <geom type="sphere" size="0.05" mass="1"/>
            <site name="target_site" pos="0.1 0 0"/>
            <site name="reference_site" pos="0 0.1 0"/>
        </body>
    </worldbody>
    <actuator>
        <general name="relative_site_motor" site="target_site" refsite="reference_site"
                 gear="1 0 0 0 0 0"/>
    </actuator>
</mujoco>
"""

USD_SITE_ACTUATOR_WITH_REFSITE = """#usda 1.0
def Xform "World"
{
    def Xform "base" (
        apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsArticulationRootAPI"]
    )
    {
        def Sphere "geom" (
            apiSchemas = ["PhysicsCollisionAPI"]
        )
        {
            double radius = 0.05
        }
        def Sphere "target_site" (
            apiSchemas = ["MjcSiteAPI"]
        )
        {
            double radius = 0.005
            double3 xformOp:translate = (0.1, 0, 0)
            uniform token[] xformOpOrder = ["xformOp:translate"]
        }
        def Sphere "reference_site" (
            apiSchemas = ["MjcSiteAPI"]
        )
        {
            double radius = 0.005
            double3 xformOp:translate = (0, 0.1, 0)
            uniform token[] xformOpOrder = ["xformOp:translate"]
        }
    }
    def MjcActuator "relative_site_motor"
    {
        uniform double[] mjc:gear = [1, 0, 0, 0, 0, 0]
        rel mjc:target = </World/base/target_site>
        rel mjc:refSite = </World/base/reference_site>
    }
}
"""


class TestMuJoCoDamperActuators(unittest.TestCase):
    """Tests for controllable damper actuator shortcuts."""

    def test_damper_actuator_parsed_from_mjcf(self):
        """Expand inherited damper parameters into actuator metadata."""
        builder = ModelBuilder()
        builder.add_mjcf(MJCF_DAMPER_ACTUATOR, ctrl_direct=True)
        model = builder.finalize()

        self.assertEqual(model.custom_frequency_counts.get("mujoco:actuator", 0), 1)
        np.testing.assert_array_equal(model.mujoco.ctrl_source.numpy(), [SolverMuJoCo.CtrlSource.CTRL_DIRECT])
        np.testing.assert_array_equal(model.mujoco.actuator_gaintype.numpy(), [1])
        np.testing.assert_array_equal(model.mujoco.actuator_biastype.numpy(), [0])
        np.testing.assert_allclose(model.mujoco.actuator_gainprm.numpy()[0, :3], [0.0, 0.0, -4.0])
        np.testing.assert_allclose(model.mujoco.actuator_ctrlrange.numpy(), [[0.0, 2.0]])

    @requires(*MUJOCO_MODULES)
    def test_damper_actuator_matches_native_mujoco(self):
        """Match native MuJoCo damping force at nonzero velocity."""
        mujoco, _ = SolverMuJoCo.import_mujoco()
        native_model = mujoco.MjModel.from_xml_string(MJCF_DAMPER_ACTUATOR)
        native_data = mujoco.MjData(native_model)

        builder = ModelBuilder()
        builder.add_mjcf(MJCF_DAMPER_ACTUATOR, ctrl_direct=True)
        solver = SolverMuJoCo(builder.finalize(), iterations=1, disable_contacts=True)

        self.assertEqual(solver.mj_model.nu, 1)
        np.testing.assert_allclose(solver.mj_model.actuator_gainprm, native_model.actuator_gainprm)
        np.testing.assert_allclose(solver.mj_model.actuator_ctrlrange, native_model.actuator_ctrlrange)

        native_data.qvel[:] = 3.0
        solver.mj_data.qvel[:] = 3.0
        native_data.ctrl[:] = 0.5
        solver.mj_data.ctrl[:] = 0.5
        mujoco.mj_forward(native_model, native_data)
        mujoco.mj_forward(solver.mj_model, solver.mj_data)
        np.testing.assert_allclose(solver.mj_data.qfrc_actuator, native_data.qfrc_actuator, atol=1.0e-7)
        np.testing.assert_allclose(native_data.qfrc_actuator, [-6.0], atol=1.0e-7)


MJCF_ADHESION_ACTUATOR = """<?xml version="1.0" encoding="utf-8"?>
<mujoco>
    <worldbody>
        <body name="ceiling" pos="0 0 0.5">
            <geom type="box" size="0.2 0.2 0.01"/>
        </body>
        <body name="box" pos="0 0 0.47">
            <joint name="hinge" type="hinge"/>
            <geom type="box" size="0.02 0.02 0.02" mass="0.1"/>
        </body>
    </worldbody>
    <actuator>
        <adhesion name="stick" {target} ctrlrange="{ctrlrange}" gain="{gain}"/>
    </actuator>
</mujoco>
"""


@requires(*MUJOCO_MODULES)
class TestMuJoCoAdhesionActuators(unittest.TestCase):
    """Tests for adhesion actuator shortcuts."""

    def test_adhesion_actuator_matches_native_mujoco(self):
        """Match native MuJoCo transmission, gain, bias and control limits."""
        mujoco, _ = SolverMuJoCo.import_mujoco()
        mjcf = MJCF_ADHESION_ACTUATOR.format(target='body="ceiling"', ctrlrange="0 1", gain="5")
        native_model = mujoco.MjModel.from_xml_string(mjcf)

        builder = ModelBuilder()
        SolverMuJoCo.register_custom_attributes(builder)
        builder.add_mjcf(mjcf)
        mj_model = SolverMuJoCo(builder.finalize()).mj_model

        self.assertEqual(native_model.nu, 1)
        self.assertEqual(mj_model.nu, native_model.nu)
        np.testing.assert_array_equal(mj_model.actuator_trntype, native_model.actuator_trntype)
        np.testing.assert_array_equal(mj_model.actuator_trnid[:, 0], native_model.actuator_trnid[:, 0])
        np.testing.assert_allclose(mj_model.actuator_gainprm, native_model.actuator_gainprm)
        np.testing.assert_allclose(mj_model.actuator_biasprm, native_model.actuator_biasprm)
        np.testing.assert_array_equal(mj_model.actuator_ctrllimited, native_model.actuator_ctrllimited)
        np.testing.assert_allclose(mj_model.actuator_ctrlrange, native_model.actuator_ctrlrange)

    def test_adhesion_actuator_rejects_what_mujoco_rejects(self):
        """Reject a joint target, a negative gain and a negative control range, as MuJoCo does."""
        mujoco, _ = SolverMuJoCo.import_mujoco()
        for target, ctrlrange, gain in (
            ('joint="hinge"', "0 1", "5"),
            ('body="ceiling"', "0 1", "-5"),
            ('body="ceiling"', "-1 1", "5"),
        ):
            with self.subTest(target=target, ctrlrange=ctrlrange, gain=gain):
                mjcf = MJCF_ADHESION_ACTUATOR.format(target=target, ctrlrange=ctrlrange, gain=gain)
                with self.assertRaises(ValueError):
                    mujoco.MjModel.from_xml_string(mjcf)
                builder = ModelBuilder()
                SolverMuJoCo.register_custom_attributes(builder)
                with self.assertRaises(ValueError):
                    builder.add_mjcf(mjcf)


@requires(*MUJOCO_MODULES)
class TestMuJoCoMuscleActuators(unittest.TestCase):
    """Tests for muscle actuator shortcuts."""

    def test_muscle_actuator_matches_native_mujoco(self):
        """Match native muscle activation, force and motion through SolverMuJoCo.step."""
        self._assert_muscle_matches_native_mujoco(MJCF_MUSCLE_ACTUATOR)

    def test_general_muscle_preserves_distinct_bias_parameters(self):
        """Keep distinct general muscle gain and bias parameters through reconstruction and stepping."""
        mjcf = MJCF_MUSCLE_ACTUATOR.replace(
            '<muscle name="drive" joint="slide" lengthrange="0.5 1.5"/>',
            '<general name="drive" joint="slide" lengthrange="0.5 1.5" '
            'dyntype="muscle" gaintype="muscle" biastype="muscle" '
            'dynprm="0.02 0.05 0" '
            'gainprm="0.8 1.2 5 250 0.6 1.7 1.8 1.4 1.5" '
            'biasprm="0.8 1.2 5 250 0.6 1.7 1.8 2.5 1.5"/>',
        )
        native_model = SolverMuJoCo.import_mujoco()[0].MjModel.from_xml_string(mjcf)
        self.assertFalse(np.array_equal(native_model.actuator_gainprm, native_model.actuator_biasprm))
        self._assert_muscle_matches_native_mujoco(mjcf)

        # Equal defined muscle slots must not erase separately authored trailing slots.
        trailing_mjcf = (
            mjcf.replace('dynprm="0.02 0.05 0"', 'dynprm="0.02 0.05 0 7"')
            .replace(
                'gainprm="0.8 1.2 5 250 0.6 1.7 1.8 1.4 1.5"',
                'gainprm="0.8 1.2 5 250 0.6 1.7 1.8 1.4 1.5 8"',
            )
            .replace(
                'biasprm="0.8 1.2 5 250 0.6 1.7 1.8 2.5 1.5"',
                'biasprm="0.8 1.2 5 250 0.6 1.7 1.8 1.4 1.5 9"',
            )
        )
        self._assert_muscle_matches_native_mujoco(trailing_mjcf)

    def _assert_muscle_matches_native_mujoco(self, mjcf):
        """Match native muscle activation, force and motion through SolverMuJoCo.step."""
        mujoco, _ = SolverMuJoCo.import_mujoco()
        configurations = [("cpu", True), ("cpu", False)]
        if wp.is_cuda_available():
            configurations.append(("cuda:0", False))
        for device, use_mujoco_cpu in configurations:
            with self.subTest(device=device, use_mujoco_cpu=use_mujoco_cpu):
                native_model = mujoco.MjModel.from_xml_string(mjcf)
                native_data = mujoco.MjData(native_model)
                native_data.qpos[:] = 1.0
                builder = ModelBuilder()
                builder.add_mjcf(mjcf)
                model = builder.finalize(device=device)
                np.testing.assert_array_equal(model.mujoco.ctrl_source.numpy(), [SolverMuJoCo.CtrlSource.CTRL_DIRECT])
                model.joint_q.assign([1.0])
                solver = SolverMuJoCo(
                    model,
                    use_mujoco_cpu=use_mujoco_cpu,
                    integrator=int(native_model.opt.integrator),
                    disable_contacts=True,
                )

                self.assertEqual(solver.mj_model.nu, 1)
                self.assertEqual(solver.mj_model.na, 1)
                np.testing.assert_allclose(solver.mj_model.actuator_dynprm, native_model.actuator_dynprm)
                np.testing.assert_allclose(solver.mj_model.actuator_gainprm, native_model.actuator_gainprm)
                np.testing.assert_allclose(solver.mj_model.actuator_biasprm, native_model.actuator_biasprm)
                np.testing.assert_allclose(solver.mj_model.actuator_lengthrange, native_model.actuator_lengthrange)
                state_0, state_1 = model.state(), model.state()
                control = model.control()
                max_force = 0.0
                for step in range(40):
                    activation = 0.5 if step < 20 else 0.0
                    native_data.ctrl[:] = activation
                    control.mujoco.ctrl.fill_(activation)
                    mujoco.mj_step(native_model, native_data)
                    solver.step(state_0, state_1, control, None, native_model.opt.timestep)
                    state_0, state_1 = state_1, state_0
                    if use_mujoco_cpu:
                        actual_act = solver.mj_data.act
                        actual_force = solver.mj_data.actuator_force
                    else:
                        actual_act = solver.mjw_data.act.numpy()[0]
                        actual_force = solver.mjw_data.actuator_force.numpy()[0]
                    np.testing.assert_allclose(actual_act, native_data.act, rtol=1e-5, atol=1e-7)
                    np.testing.assert_allclose(actual_force, native_data.actuator_force, rtol=1e-5, atol=1e-6)
                    np.testing.assert_allclose(state_0.joint_q.numpy(), native_data.qpos, rtol=1e-5, atol=1e-6)
                    max_force = max(max_force, float(np.max(np.abs(native_data.actuator_force))))
                    if step == 19:
                        peak_activation = float(native_data.act[0])
                self.assertGreater(max_force, 0.1)
                self.assertLess(native_data.act[0], peak_activation)

    def test_muscle_actuator_preserves_native_defaults(self):
        """Match native MuJoCo default muscle parameters."""
        mjcf = """
<mujoco>
    <worldbody>
        <body>
            <joint name="slide" type="slide"/>
            <geom type="sphere" size="0.1" mass="1"/>
        </body>
    </worldbody>
    <actuator>
        <muscle joint="slide" lengthrange="0.5 1.5"/>
    </actuator>
</mujoco>
"""
        self._assert_muscle_matches_native_mujoco(mjcf)


class TestMuJoCoJointInParentActuators(unittest.TestCase):
    """Tests for parent-frame joint actuator transmissions."""

    def test_jointinparent_actuator_parsed_from_mjcf(self):
        """Preserve the jointinparent transmission during MJCF import."""
        builder = ModelBuilder()
        builder.add_mjcf(MJCF_JOINT_IN_PARENT_ACTUATOR, ctrl_direct=True)
        model = builder.finalize()

        self.assertEqual(model.custom_frequency_counts.get("mujoco:actuator", 0), 1)
        np.testing.assert_array_equal(
            model.mujoco.actuator_trntype.numpy(),
            [int(SolverMuJoCo.TrnType.JOINT_IN_PARENT)],
        )
        np.testing.assert_array_equal(model.mujoco.ctrl_source.numpy(), [SolverMuJoCo.CtrlSource.CTRL_DIRECT])

    @requires(*MUJOCO_MODULES)
    def test_jointinparent_actuator_matches_native_mujoco(self):
        """Match native MuJoCo parent-frame actuator moments."""
        mujoco, _ = SolverMuJoCo.import_mujoco()
        native_model = mujoco.MjModel.from_xml_string(MJCF_JOINT_IN_PARENT_ACTUATOR)
        native_data = mujoco.MjData(native_model)

        builder = ModelBuilder()
        builder.add_mjcf(MJCF_JOINT_IN_PARENT_ACTUATOR, ctrl_direct=True)
        solver = SolverMuJoCo(builder.finalize(), iterations=1, disable_contacts=True)

        self.assertEqual(solver.mj_model.nu, 1)
        self.assertEqual(solver.mj_model.actuator_trntype[0], mujoco.mjtTrn.mjTRN_JOINTINPARENT)

        rotated_q = [np.cos(np.pi / 8.0), 0.0, np.sin(np.pi / 8.0), 0.0]
        native_data.qpos[:] = rotated_q
        solver.mj_data.qpos[:] = rotated_q
        mujoco.mj_forward(native_model, native_data)
        mujoco.mj_forward(solver.mj_model, solver.mj_data)
        np.testing.assert_allclose(solver.mj_data.actuator_moment, native_data.actuator_moment, atol=1.0e-7)

    def test_jointinparent_actuator_does_not_apply_inheritrange(self):
        """Do not inherit a control range for a joint-in-parent transmission."""
        self.assertIn('<joint name="ball" type="ball"/>', MJCF_JOINT_IN_PARENT_ACTUATOR)
        self.assertIn('<general name="parent_motor"', MJCF_JOINT_IN_PARENT_ACTUATOR)
        mjcf = MJCF_JOINT_IN_PARENT_ACTUATOR.replace(
            '<joint name="ball" type="ball"/>',
            '<joint name="ball" type="ball" limited="true" range="0 90"/>',
        ).replace(
            '<general name="parent_motor"',
            '<position name="parent_motor" inheritrange="1"',
        )
        self.assertIn('limited="true" range="0 90"', mjcf)
        self.assertIn('inheritrange="1"', mjcf)
        self.assertIn('jointinparent="ball"', mjcf)
        builder = ModelBuilder()
        builder.add_mjcf(mjcf, ctrl_direct=True)
        model = builder.finalize()

        np.testing.assert_array_equal(model.mujoco.actuator_ctrllimited.numpy(), [2])
        np.testing.assert_allclose(model.mujoco.actuator_ctrlrange.numpy(), [[0.0, 0.0]])


class TestMuJoCoSliderCrankActuators(unittest.TestCase):
    """Tests for slider-crank actuator transmissions."""

    def test_slidercrank_actuator_parsed_from_mjcf(self):
        """Preserve both slider-crank sites and crank length."""
        builder = ModelBuilder()
        builder.add_mjcf(MJCF_SLIDERCRANK_ACTUATOR, ctrl_direct=True)
        model = builder.finalize()

        self.assertEqual(model.custom_frequency_counts.get("mujoco:actuator", 0), 1)
        np.testing.assert_array_equal(
            model.mujoco.actuator_trntype.numpy(),
            [int(SolverMuJoCo.TrnType.SLIDERCRANK)],
        )
        trnid = model.mujoco.actuator_trnid.numpy()[0]
        self.assertNotEqual(int(trnid[0]), int(trnid[1]))
        self.assertGreaterEqual(int(trnid[0]), 0)
        self.assertGreaterEqual(int(trnid[1]), 0)
        np.testing.assert_allclose(model.mujoco.actuator_cranklength.numpy(), [0.08])

    def test_slidercrank_actuator_scales_crank_length(self):
        """Scale crank length consistently with the referenced sites."""
        builder = ModelBuilder()
        builder.add_mjcf(MJCF_SLIDERCRANK_ACTUATOR, ctrl_direct=True, scale=2.0)
        model = builder.finalize()

        np.testing.assert_allclose(model.mujoco.actuator_cranklength.numpy(), [0.16])

    @requires(*MUJOCO_MODULES)
    def test_slidercrank_actuator_matches_native_mujoco(self):
        """Match native MuJoCo slider-crank kinematics."""
        mujoco, _ = SolverMuJoCo.import_mujoco()
        native_model = mujoco.MjModel.from_xml_string(MJCF_SLIDERCRANK_ACTUATOR)
        native_data = mujoco.MjData(native_model)

        builder = ModelBuilder()
        builder.add_mjcf(MJCF_SLIDERCRANK_ACTUATOR, ctrl_direct=True)
        solver = SolverMuJoCo(builder.finalize(), iterations=1, disable_contacts=True)

        self.assertEqual(solver.mj_model.nu, 1)
        self.assertEqual(solver.mj_model.actuator_trntype[0], mujoco.mjtTrn.mjTRN_SLIDERCRANK)
        np.testing.assert_allclose(solver.mj_model.actuator_cranklength, native_model.actuator_cranklength)

        native_data.qpos[:] = 0.2
        solver.mj_data.qpos[:] = 0.2
        mujoco.mj_forward(native_model, native_data)
        mujoco.mj_forward(solver.mj_model, solver.mj_data)
        np.testing.assert_allclose(solver.mj_data.actuator_length, native_data.actuator_length, atol=1.0e-7)
        np.testing.assert_allclose(solver.mj_data.actuator_moment, native_data.actuator_moment, atol=1.0e-7)

    def test_slidercrank_actuator_resolves_sanitized_site_names(self):
        """Resolve slider-crank sites whose MJCF names require sanitizing."""
        mjcf = MJCF_SLIDERCRANK_ACTUATOR.replace('name="crank"', 'name="crank-site"')
        mjcf = mjcf.replace('name="slider"', 'name="slider-site"')
        mjcf = mjcf.replace('cranksite="crank"', 'cranksite="crank-site"')
        mjcf = mjcf.replace('slidersite="slider"', 'slidersite="slider-site"')

        builder = ModelBuilder()
        builder.add_mjcf(mjcf, ctrl_direct=True)
        model = builder.finalize()

        trnid = model.mujoco.actuator_trnid.numpy()[0]
        self.assertNotEqual(int(trnid[0]), int(trnid[1]))
        self.assertGreaterEqual(int(trnid[0]), 0)
        self.assertGreaterEqual(int(trnid[1]), 0)

    def test_slidercrank_actuator_skips_invalid_sites(self):
        """Warn and skip slider-crank actuators with invalid sites."""
        invalid_sites = (
            ('slidersite="slider"', 'slidersite="missing"', "unknown slidersite 'missing'"),
            ('cranksite="crank"', 'cranksite="missing"', "unknown cranksite 'missing'"),
            ('cranksite="crank"', "", "requires both cranksite and slidersite"),
            ('slidersite="slider"', "", "requires both cranksite and slidersite"),
        )
        for old, new, warning in invalid_sites:
            with self.subTest(warning=warning):
                builder = ModelBuilder()
                with self.assertLogs("newton", level="WARNING") as logs:
                    builder.add_mjcf(MJCF_SLIDERCRANK_ACTUATOR.replace(old, new), ctrl_direct=True, verbose=True)

                self.assertIn(warning, "\n".join(logs.output))
                model = builder.finalize()
                self.assertEqual(model.custom_frequency_counts.get("mujoco:actuator", 0), 0)

    def test_slidercrank_actuator_warns_without_target(self):
        """Mention slider-crank transmissions when no actuator target is provided."""
        mjcf = MJCF_SLIDERCRANK_ACTUATOR.replace('cranksite="crank"', "")
        mjcf = mjcf.replace('slidersite="slider"', "")
        with self.assertLogs("newton", level="WARNING") as logs:
            ModelBuilder().add_mjcf(mjcf, ctrl_direct=True, verbose=True)

        self.assertIn("or slider-crank target, skipping", "\n".join(logs.output))

    def test_slidercrank_actuator_rejects_invalid_crank_length(self):
        """Reject nonpositive or nonfinite slider-crank lengths."""

        zero_length_mjcf = MJCF_SLIDERCRANK_ACTUATOR.replace('cranklength="0.08"', 'cranklength="0"')
        with self.assertRaisesRegex(ValueError, "cranklength must be positive"):
            ModelBuilder().add_mjcf(zero_length_mjcf, ctrl_direct=True)

        nan_length_mjcf = MJCF_SLIDERCRANK_ACTUATOR.replace('cranklength="0.08"', 'cranklength="nan"')
        with self.assertRaisesRegex(ValueError, "cranklength must be positive"):
            ModelBuilder().add_mjcf(nan_length_mjcf, ctrl_direct=True)

    @requires(*MUJOCO_MODULES)
    def test_slidercrank_actuator_with_include_sites_false(self):
        """Preserve both slider-crank sites when ordinary sites are excluded."""
        builder = ModelBuilder()
        builder.add_mjcf(MJCF_SLIDERCRANK_ACTUATOR, ctrl_direct=True)
        model = builder.finalize()
        source_trnid = model.mujoco.actuator_trnid.numpy()[0]
        solver = SolverMuJoCo(model, iterations=1, disable_contacts=True, include_sites=False)

        mujoco, _ = SolverMuJoCo.import_mujoco()
        slidercrank_actuators = [
            index
            for index in range(solver.mj_model.nu)
            if solver.mj_model.actuator_trntype[index] == mujoco.mjtTrn.mjTRN_SLIDERCRANK
        ]
        self.assertEqual(len(slidercrank_actuators), 1)
        trnid = solver.mj_model.actuator_trnid[slidercrank_actuators[0]]
        expected_site_ids = [
            mujoco.mj_name2id(
                solver.mj_model,
                mujoco.mjtObj.mjOBJ_SITE,
                f"{model.shape_label[int(shape_id)]}_{int(shape_id)}",
            )
            for shape_id in source_trnid
        ]
        np.testing.assert_array_equal(trnid, expected_site_ids)


class TestMuJoCoSiteActuators(unittest.TestCase):
    """Tests for site-targeted actuator support in SolverMuJoCo."""

    def test_site_actuator_parsed_from_mjcf(self):
        """Site actuator is correctly parsed with trntype=SITE from MJCF."""
        builder = ModelBuilder()
        builder.add_mjcf(MJCF_SITE_ACTUATOR, ctrl_direct=True)
        model = builder.finalize()

        trntype = model.mujoco.actuator_trntype.numpy()

        # Find the site actuator among all parsed actuators
        site_trntype = int(SolverMuJoCo.TrnType.SITE)
        site_indices = [i for i in range(len(trntype)) if trntype[i] == site_trntype]
        self.assertEqual(len(site_indices), 1, "Expected exactly one SITE actuator")

        gainprm = model.mujoco.actuator_gainprm.numpy()
        np.testing.assert_allclose(gainprm[site_indices[0], :3], [25.0, 0.0, 0.0], atol=1e-5)

    @requires(*MUJOCO_MODULES)
    def test_site_actuator_exported_to_mujoco(self):
        """Site actuator is exported to MuJoCo model with correct trntype and target."""
        builder = ModelBuilder()
        builder.add_mjcf(MJCF_SITE_ACTUATOR, ctrl_direct=True)
        model = builder.finalize()

        solver = SolverMuJoCo(model, iterations=1, disable_contacts=True)
        mj_model = solver.mj_model

        # At least 2 actuators: site_motor and elbow_motor
        self.assertGreaterEqual(mj_model.nu, 2)

        # Find the actuator with site transmission type (mjTRN_SITE = 4 in native MuJoCo)
        import mujoco

        mj_site_trntype = mujoco.mjtTrn.mjTRN_SITE
        site_acts = [i for i in range(mj_model.nu) if mj_model.actuator_trntype[i] == mj_site_trntype]
        self.assertEqual(len(site_acts), 1, "Expected exactly one site actuator in MuJoCo model")

        mj_idx = site_acts[0]
        np.testing.assert_allclose(mj_model.actuator_gainprm[mj_idx, :3], [25.0, 0.0, 0.0], atol=1e-5)
        np.testing.assert_allclose(mj_model.actuator_biasprm[mj_idx, :3], [0.0, -25.0, -2.0], atol=1e-5)

        # The trnid should point to a valid site index
        site_id = mj_model.actuator_trnid[mj_idx, 0]
        self.assertGreaterEqual(site_id, 0)
        self.assertLess(site_id, mj_model.nsite)

    @requires(*MUJOCO_MODULES)
    def test_site_actuator_matches_native_mujoco(self):
        """Site actuator properties match native MuJoCo loading."""
        native_model = SolverMuJoCo.import_mujoco()[0].MjModel.from_xml_string(MJCF_SITE_ACTUATOR)

        builder = ModelBuilder()
        builder.add_mjcf(MJCF_SITE_ACTUATOR, ctrl_direct=True)
        model = builder.finalize()

        solver = SolverMuJoCo(model, iterations=1, disable_contacts=True)
        newton_mj = solver.mj_model

        self.assertEqual(native_model.nu, newton_mj.nu)

        for i in range(native_model.nu):
            self.assertEqual(
                native_model.actuator_trntype[i],
                newton_mj.actuator_trntype[i],
                f"Actuator {i} trntype mismatch",
            )
            np.testing.assert_array_equal(
                native_model.actuator_trnid[i],
                newton_mj.actuator_trnid[i],
                err_msg=f"Actuator {i} trnid mismatch",
            )
            np.testing.assert_allclose(
                native_model.actuator_gainprm[i, :3],
                newton_mj.actuator_gainprm[i, :3],
                atol=1e-5,
            )
            np.testing.assert_allclose(
                native_model.actuator_biasprm[i, :3],
                newton_mj.actuator_biasprm[i, :3],
                atol=1e-5,
            )

    @requires(*MUJOCO_MODULES)
    def test_site_actuator_refsite_matches_native_mujoco(self):
        """Preserve the reference site of a site actuator."""
        native_model = SolverMuJoCo.import_mujoco()[0].MjModel.from_xml_string(MJCF_SITE_ACTUATOR_WITH_REFSITE)

        builder = ModelBuilder()
        builder.add_mjcf(MJCF_SITE_ACTUATOR_WITH_REFSITE, ctrl_direct=True)
        model = builder.finalize()
        imported_trnid = model.mujoco.actuator_trnid.numpy()[0]

        target_shape = model.shape_label.index("test_site_actuator_refsite/worldbody/base/target_site")
        reference_shape = model.shape_label.index("test_site_actuator_refsite/worldbody/base/reference_site")
        np.testing.assert_array_equal(imported_trnid, [target_shape, reference_shape])

        solver = SolverMuJoCo(model, iterations=1, disable_contacts=True, include_sites=False)
        np.testing.assert_array_equal(solver.mj_model.actuator_trnid[0], native_model.actuator_trnid[0])

    @requires("pxr.Usd", "newton_usd_schemas", *MUJOCO_MODULES)
    def test_site_actuator_refsite_from_usd_matches_mjcf(self):
        """USD and MJCF site transmissions compile with the same reference site."""
        from pxr import Usd

        stage = Usd.Stage.CreateInMemory()
        stage.GetRootLayer().ImportFromString(USD_SITE_ACTUATOR_WITH_REFSITE)
        builder = ModelBuilder()
        SolverMuJoCo.register_custom_attributes(builder)
        builder.add_usd(stage)
        model = builder.finalize()
        reference_shape = model.shape_label.index("/World/base/reference_site")
        self.assertEqual(model.mujoco.actuator_trnid.numpy()[0, 1], reference_shape)

        mjcf_builder = ModelBuilder()
        mjcf_builder.add_mjcf(MJCF_SITE_ACTUATOR_WITH_REFSITE, ctrl_direct=True)
        mjcf_model = mjcf_builder.finalize()
        native_model = SolverMuJoCo.import_mujoco()[0].MjModel.from_xml_string(MJCF_SITE_ACTUATOR_WITH_REFSITE)
        for include_sites in (True, False):
            with self.subTest(include_sites=include_sites):
                usd_solver = SolverMuJoCo(model, disable_contacts=True, include_sites=include_sites)
                mjcf_solver = SolverMuJoCo(mjcf_model, disable_contacts=True, include_sites=include_sites)
                self.assertEqual(usd_solver.mj_model.nu, 1)
                np.testing.assert_array_equal(usd_solver.mj_model.actuator_trntype, native_model.actuator_trntype)
                np.testing.assert_array_equal(usd_solver.mj_model.actuator_trnid, native_model.actuator_trnid)
                np.testing.assert_array_equal(usd_solver.mj_model.actuator_trnid, mjcf_solver.mj_model.actuator_trnid)

    @requires("pxr.Usd", "newton_usd_schemas", *MUJOCO_MODULES)
    def test_site_actuator_refsite_from_usd_import_context(self):
        """Resolve USD reference sites in the importing builder and tolerate imports without sites."""
        from pxr import Gf, Sdf, Usd

        stage = Usd.Stage.CreateInMemory()
        stage.GetRootLayer().ImportFromString(USD_SITE_ACTUATOR_WITH_REFSITE)
        mujoco = SolverMuJoCo.import_mujoco()[0]
        native_model = mujoco.MjModel.from_xml_string(MJCF_SITE_ACTUATOR_WITH_REFSITE)

        def site_id(solver, model, shape):
            name = f"{model.shape_label[shape]}_{shape}"
            result = mujoco.mj_name2id(solver.mj_model, mujoco.mjtObj.mjOBJ_SITE, name)
            self.assertGreaterEqual(result, 0, name)
            return result

        def assert_exports_reference_site(model):
            for include_sites in (True, False):
                with self.subTest(include_sites=include_sites):
                    solver = SolverMuJoCo(model, disable_contacts=True, include_sites=include_sites)
                    np.testing.assert_array_equal(solver.mj_model.actuator_trntype, native_model.actuator_trntype)
                    np.testing.assert_array_equal(solver.mj_model.actuator_trnid, native_model.actuator_trnid)

        # Attributes registered on another builder reach the scene through add_builder().
        robot = ModelBuilder()
        SolverMuJoCo.register_custom_attributes(robot)
        robot.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)), label="robot_body")
        scene = ModelBuilder()
        scene.add_builder(robot)
        result = scene.add_usd(stage)
        model = scene.finalize()
        reference_shape = result["path_shape_map"]["/World/base/reference_site"]
        self.assertEqual(model.mujoco.actuator_trntype.numpy()[0], int(SolverMuJoCo.TrnType.SITE))
        self.assertEqual(model.mujoco.actuator_trnid.numpy()[0, 1], reference_shape)
        assert_exports_reference_site(model)

        # Reimporting the same prim paths must reference the second import's sites.
        builder = ModelBuilder()
        SolverMuJoCo.register_custom_attributes(builder)
        first = builder.add_usd(stage)
        second = builder.add_usd(stage)
        model = builder.finalize()
        first_reference = first["path_shape_map"]["/World/base/reference_site"]
        second_reference = second["path_shape_map"]["/World/base/reference_site"]
        self.assertNotEqual(first_reference, second_reference)
        np.testing.assert_array_equal(model.mujoco.actuator_trnid.numpy()[:, 1], [first_reference, second_reference])
        first_target = first["path_shape_map"]["/World/base/target_site"]
        second_target = second["path_shape_map"]["/World/base/target_site"]
        np.testing.assert_array_equal(model.mujoco.actuator_trnid.numpy()[:, 0], [first_target, second_target])
        for include_sites in (True, False):
            with self.subTest(repeated_import=True, include_sites=include_sites):
                solver = SolverMuJoCo(model, disable_contacts=True, include_sites=include_sites)
                ids = solver.mj_model.actuator_trnid
                expected = [
                    [site_id(solver, model, shape) for shape in (first_target, first_reference)],
                    [site_id(solver, model, shape) for shape in (second_target, second_reference)],
                ]
                np.testing.assert_array_equal(ids, expected)

        # Sites intentionally skipped by the import leave the reference unset instead of failing.
        builder = ModelBuilder()
        SolverMuJoCo.register_custom_attributes(builder)
        with self.assertLogs("newton._src.solvers.mujoco.solver_mujoco", level="WARNING") as logs:
            builder.add_usd(stage, load_sites=False)
        self.assertIn("ignoring mjc:refSite", "\n".join(logs.output))
        self.assertEqual(builder.finalize().mujoco.actuator_trnid.numpy()[0, 1], -1)

        # mjc:refSite takes precedence over a namespaced reference site authored alongside it.
        actuator = stage.GetPrimAtPath("/World/relative_site_motor")
        trnid_attr = actuator.CreateAttribute("newton:mujoco:actuator_trnid", Sdf.ValueTypeNames.Int2)
        builder = ModelBuilder()
        SolverMuJoCo.register_custom_attributes(builder)
        result = builder.add_usd(stage)
        reference_shape = result["path_shape_map"]["/World/base/reference_site"]
        target_shape = result["path_shape_map"]["/World/base/target_site"]
        trnid_attr.Set(Gf.Vec2i(-1, target_shape))
        builder = ModelBuilder()
        SolverMuJoCo.register_custom_attributes(builder)
        builder.add_usd(stage)
        self.assertEqual(builder.finalize().mujoco.actuator_trnid.numpy()[0, 1], reference_shape)

        # A namespaced transmission ID authored without mjc:refSite is still imported.
        actuator.GetRelationship("mjc:refSite").ClearTargets(True)
        trnid_attr.Set(Gf.Vec2i(-1, reference_shape))
        builder = ModelBuilder()
        SolverMuJoCo.register_custom_attributes(builder)
        builder.add_usd(stage)
        model = builder.finalize()
        self.assertEqual(model.mujoco.actuator_trnid.numpy()[0, 1], reference_shape)
        assert_exports_reference_site(model)

        # An authored target ID beats mjc:target, while an imported mjc:refSite
        # beats the authored reference ID. If the refsite is skipped, keep the
        # authored reference instead.
        actuator.CreateRelationship("mjc:refSite").SetTargets([Sdf.Path("/World/base/reference_site")])
        for skip_reference in (False, True):
            with self.subTest(skip_reference=skip_reference):
                builder = ModelBuilder()
                SolverMuJoCo.register_custom_attributes(builder)
                body = builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)), label="authored_body")
                authored_target = builder.add_site(body, label="authored_target")
                authored_reference = builder.add_site(-1, label="authored_reference")
                self.assertEqual(authored_target, 0)
                trnid_attr.Set(Gf.Vec2i(authored_target, authored_reference))
                if skip_reference:
                    with self.assertLogs("newton._src.solvers.mujoco.solver_mujoco", level="WARNING") as logs:
                        result = builder.add_usd(stage, ignore_paths=["/World/base/reference_site"])
                    self.assertIn("ignoring mjc:refSite", "\n".join(logs.output))
                    expected_reference = authored_reference
                else:
                    result = builder.add_usd(stage)
                    expected_reference = result["path_shape_map"]["/World/base/reference_site"]
                self.assertNotEqual(authored_target, result["path_shape_map"]["/World/base/target_site"])
                model = builder.finalize(device="cpu")
                np.testing.assert_array_equal(
                    model.mujoco.actuator_trnid.numpy()[0], [authored_target, expected_reference]
                )
                for include_sites in (False,) if skip_reference else (True, False):
                    with self.subTest(include_sites=include_sites):
                        solver = SolverMuJoCo(model, disable_contacts=True, include_sites=include_sites)
                        np.testing.assert_array_equal(
                            solver.mj_model.actuator_trnid[0],
                            [site_id(solver, model, authored_target), site_id(solver, model, expected_reference)],
                        )

    @requires("pxr.Usd", "newton_usd_schemas", *MUJOCO_MODULES)
    def test_site_actuator_from_usd_deferred_target(self):
        """Resolve a site label without mistaking the shape-zero sentinel for its target."""
        from pxr import Usd

        mujoco = SolverMuJoCo.import_mujoco()[0]
        stage = Usd.Stage.CreateInMemory()
        stage.GetRootLayer().ImportFromString(USD_SITE_ACTUATOR_WITH_REFSITE)
        deferred_stage = Usd.Stage.CreateInMemory()
        deferred_stage.GetRootLayer().ImportFromString(
            USD_SITE_ACTUATOR_WITH_REFSITE.replace('"relative_site_motor"', '"deferred_site_motor"')
        )
        for separate_subtree in (True, False):
            with self.subTest(separate_subtree=separate_subtree):
                builder = ModelBuilder()
                SolverMuJoCo.register_custom_attributes(builder)
                body = builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)), label="unrelated_body")
                self.assertEqual(builder.add_site(body, label="unrelated_site"), 0)
                if separate_subtree:
                    first = builder.add_usd(stage, root_path="/World/base")
                else:
                    first = builder.add_usd(stage)
                target_shape = first["path_shape_map"]["/World/base/target_site"]
                reference_shape = first["path_shape_map"]["/World/base/reference_site"]
                self.assertNotEqual(target_shape, 0)

                with self.assertLogs("newton._src.solvers.mujoco.solver_mujoco", level="WARNING") as logs:
                    if separate_subtree:
                        builder.add_usd(deferred_stage, root_path="/World/deferred_site_motor")
                    else:
                        builder.add_usd(deferred_stage, load_sites=False)
                self.assertIn("ignoring mjc:refSite", "\n".join(logs.output))
                model = builder.finalize(device="cpu")
                deferred_label = "/World/deferred_site_motor"
                self.assertEqual(model.mujoco.actuator_label.count(deferred_label), 1)
                deferred_source = model.mujoco.actuator_label.index(deferred_label)
                np.testing.assert_array_equal(model.mujoco.actuator_trnid.numpy()[deferred_source], [-1, -1])

                for include_sites in (True, False):
                    with self.subTest(include_sites=include_sites):
                        solver = SolverMuJoCo(model, disable_contacts=True, include_sites=include_sites)
                        mj_model = solver.mj_model
                        self.assertEqual(mj_model.nu, 1 if separate_subtree else 2)
                        source_indices = solver.mjc_actuator_to_newton_actuator_idx.numpy()
                        deferred_matches = np.flatnonzero(source_indices == deferred_source)
                        self.assertEqual(len(deferred_matches), 1)
                        deferred_idx = int(deferred_matches[0])
                        target_name = f"{model.shape_label[target_shape]}_{target_shape}"
                        target_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SITE, target_name)
                        self.assertGreaterEqual(target_id, 0)
                        self.assertEqual(mj_model.actuator_trntype[deferred_idx], int(mujoco.mjtTrn.mjTRN_SITE))
                        np.testing.assert_array_equal(mj_model.actuator_trnid[deferred_idx], [target_id, -1])
                        if not separate_subtree:
                            reference_name = f"{model.shape_label[reference_shape]}_{reference_shape}"
                            reference_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SITE, reference_name)
                            self.assertGreaterEqual(reference_id, 0)
                            first_label = "/World/relative_site_motor"
                            self.assertEqual(model.mujoco.actuator_label.count(first_label), 1)
                            first_source = model.mujoco.actuator_label.index(first_label)
                            first_matches = np.flatnonzero(source_indices == first_source)
                            self.assertEqual(len(first_matches), 1)
                            first_idx = int(first_matches[0])
                            self.assertEqual(mj_model.actuator_trntype[first_idx], int(mujoco.mjtTrn.mjTRN_SITE))
                            np.testing.assert_array_equal(mj_model.actuator_trnid[first_idx], [target_id, reference_id])

    @requires("pxr.Usd", "newton_usd_schemas", *MUJOCO_MODULES)
    def test_site_actuator_reference_before_target(self):
        """Retain both sites and the target owner across deferred imports and composition."""
        from pxr import Gf, Sdf, Usd

        mujoco = SolverMuJoCo.import_mujoco()[0]
        for reference_source in ("relationship", "authored", "external_target", "authored_external_target"):
            for order in (
                "direct",
                "copy_before_target",
                "copy_after_target",
                "copy_then_duplicate_targets",
                "prefixed_copy_after_target",
                "duplicate_targets",
                "interleaved_targets",
            ):
                with self.subTest(reference_source=reference_source, order=order):
                    stage = Usd.Stage.CreateInMemory()
                    stage.GetRootLayer().ImportFromString(USD_SITE_ACTUATOR_WITH_REFSITE)
                    actuator = stage.GetPrimAtPath("/World/relative_site_motor")
                    if reference_source in ("authored", "authored_external_target"):
                        actuator.GetRelationship("mjc:refSite").ClearTargets(True)
                        actuator.CreateAttribute("newton:mujoco:actuator_trnid", Sdf.ValueTypeNames.Int2).Set(
                            Gf.Vec2i(-1, 0)
                        )
                    source_stage = stage
                    if reference_source in ("external_target", "authored_external_target"):
                        source_stage = Usd.Stage.CreateInMemory()
                        source_stage.GetRootLayer().ImportFromString(stage.GetRootLayer().ExportToString())
                        source_stage.RemovePrim("/World/base/target_site")

                    builder = ModelBuilder()
                    SolverMuJoCo.register_custom_attributes(builder)
                    first = builder.add_usd(source_stage, ignore_paths=["/World/base/target_site"])
                    reference_shape = first["path_shape_map"]["/World/base/reference_site"]
                    self.assertEqual(reference_shape, 0)

                    def copy_with_decoy(source, order=order):
                        destination = ModelBuilder()
                        destination.add_site(-1, label="decoy")
                        prefix = "copy" if order == "prefixed_copy_after_target" else None
                        destination.add_builder(source, label_prefix=prefix)
                        return destination

                    if order == "copy_before_target":
                        builder = copy_with_decoy(builder)
                        reference_shape += 1
                    if order == "interleaved_targets":
                        bodies = []
                        for name in ("first", "second"):
                            body = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)), label=name)
                            joint = builder.add_joint_free(child=body)
                            builder.add_articulation([joint], label=name)
                            bodies.append(body)
                        builder.add_site(bodies[1], label="/World/base/target_site")
                        target_shape = builder.add_site(bodies[0], label="/World/base/target_site")
                        target_owner = len(builder.articulation_label) - 2
                    else:
                        last = builder.add_usd(
                            stage, root_path="/World/base", ignore_paths=["/World/base/reference_site"]
                        )
                        if order == "duplicate_targets":
                            last = builder.add_usd(
                                stage, root_path="/World/base", ignore_paths=["/World/base/reference_site"]
                            )
                        target_shape = last["path_shape_map"]["/World/base/target_site"]
                        target_owner = len(builder.articulation_label) - 1
                    if order in ("copy_after_target", "copy_then_duplicate_targets", "prefixed_copy_after_target"):
                        builder = copy_with_decoy(builder)
                        reference_shape += 1
                        target_shape += 1
                    if order == "copy_then_duplicate_targets":
                        builder.add_usd(stage, root_path="/World/base", ignore_paths=["/World/base/reference_site"])

                    model = builder.finalize(device="cpu")
                    self.assertEqual(model.mujoco.actuator_trntype.numpy()[0], int(SolverMuJoCo.TrnType.SITE))
                    stored_target = (
                        target_shape
                        if order in ("copy_after_target", "copy_then_duplicate_targets", "prefixed_copy_after_target")
                        else -1
                    )
                    np.testing.assert_array_equal(
                        model.mujoco.actuator_trnid.numpy()[0], [stored_target, reference_shape]
                    )
                    np.testing.assert_array_equal(model.mujoco.actuator_articulation.numpy(), [target_owner])
                    view = ArticulationView(model, [target_owner])
                    self.assertEqual(view.custom_frequency_counts["mujoco:actuator"], 1)
                    control = model.control()
                    view.set_attribute("mujoco.ctrl", control, np.array([[[0.7]]], dtype=np.float32))
                    np.testing.assert_allclose(control.mujoco.ctrl.numpy(), [0.7])

                    for include_sites in (True, False):
                        with self.subTest(include_sites=include_sites):
                            solver = SolverMuJoCo(model, disable_contacts=True, include_sites=include_sites)
                            mj_model = solver.mj_model
                            self.assertEqual(mj_model.nu, 1)
                            self.assertEqual(mj_model.actuator_trntype[0], mujoco.mjtTrn.mjTRN_SITE)
                            expected = [
                                mujoco.mj_name2id(
                                    mj_model,
                                    mujoco.mjtObj.mjOBJ_SITE,
                                    f"{model.shape_label[shape]}_{shape}",
                                )
                                for shape in (target_shape, reference_shape)
                            ]
                            self.assertTrue(all(site >= 0 for site in expected))
                            np.testing.assert_array_equal(mj_model.actuator_trnid[0], expected)

    @requires("pxr.Usd", "newton_usd_schemas", *MUJOCO_MODULES)
    def test_site_actuator_authored_target_owns_control(self):
        """Use the authored site for native transmission and articulation control."""
        from pxr import Gf, Sdf, Usd

        mujoco = SolverMuJoCo.import_mujoco()[0]
        for add_decoy in (False, True):
            with self.subTest(add_decoy=add_decoy):
                stage = Usd.Stage.CreateInMemory()
                stage.GetRootLayer().ImportFromString(USD_SITE_ACTUATOR_WITH_REFSITE)
                builder = ModelBuilder()
                SolverMuJoCo.register_custom_attributes(builder)
                if add_decoy:
                    builder.add_site(-1, label="decoy")
                body = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)), label="indexed_body")
                joint = builder.add_joint_free(child=body)
                builder.add_articulation([joint], label="indexed")
                target_shape = builder.add_site(body, label="indexed_site")
                stage.GetPrimAtPath("/World/relative_site_motor").CreateAttribute(
                    "newton:mujoco:actuator_trnid", Sdf.ValueTypeNames.Int2
                ).Set(Gf.Vec2i(target_shape, -1))
                result = builder.add_usd(stage)
                reference_shape = result["path_shape_map"]["/World/base/reference_site"]
                self.assertNotEqual(target_shape, result["path_shape_map"]["/World/base/target_site"])
                mujoco_helpers.add_actuator_general(
                    builder,
                    mujoco_helpers.ActuatorTarget.site(target_shape, refsite=reference_shape),
                    custom_attributes={
                        "mujoco:actuator_label": "/builder_actuator",
                        "mujoco:actuator_lengthrange": wp.vec2(0.0, 0.0),
                    },
                )
                model = builder.finalize(device="cpu")
                np.testing.assert_array_equal(
                    model.mujoco.actuator_trnid.numpy(), [[target_shape, reference_shape]] * 2
                )
                np.testing.assert_array_equal(model.mujoco.actuator_articulation.numpy(), [0, 0])

                target_view = ArticulationView(model, [0])
                label_view = ArticulationView(model, [1])
                self.assertEqual(target_view.custom_frequency_counts["mujoco:actuator"], 2)
                self.assertEqual(label_view.custom_frequency_counts["mujoco:actuator"], 0)
                control = model.control()
                target_view.set_attribute("mujoco.ctrl", control, np.array([[[0.7, 0.9]]], dtype=np.float32))
                np.testing.assert_allclose(control.mujoco.ctrl.numpy(), [0.7, 0.9])

                for include_sites in (True, False):
                    with self.subTest(include_sites=include_sites):
                        solver = SolverMuJoCo(model, disable_contacts=True, include_sites=include_sites)
                        mj_model = solver.mj_model
                        self.assertEqual(mj_model.nu, 2)
                        expected = [
                            mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SITE, f"{model.shape_label[shape]}_{shape}")
                            for shape in (target_shape, reference_shape)
                        ]
                        self.assertTrue(all(site >= 0 for site in expected))
                        np.testing.assert_array_equal(mj_model.actuator_trnid, [expected, expected])

    @requires("pxr.Usd", "newton_usd_schemas", *MUJOCO_MODULES)
    def test_site_actuator_deferred_without_reference_survives_copy(self):
        """Preserve a deferred target without a reference site when copying the builder."""
        from pxr import Usd

        mujoco = SolverMuJoCo.import_mujoco()[0]
        for target_in_stage in (True, False):
            with self.subTest(target_in_stage=target_in_stage):
                stage = Usd.Stage.CreateInMemory()
                stage.GetRootLayer().ImportFromString(USD_SITE_ACTUATOR_WITH_REFSITE)
                stage.GetPrimAtPath("/World/relative_site_motor").GetRelationship("mjc:refSite").ClearTargets(True)
                source_stage = stage
                if not target_in_stage:
                    source_stage = Usd.Stage.CreateInMemory()
                    source_stage.GetRootLayer().ImportFromString(stage.GetRootLayer().ExportToString())
                    source_stage.RemovePrim("/World/base/target_site")

                source = ModelBuilder()
                SolverMuJoCo.register_custom_attributes(source)
                source.add_usd(source_stage, ignore_paths=["/World/base/target_site"])
                result = source.add_usd(stage, root_path="/World/base", ignore_paths=["/World/base/reference_site"])
                target = result["path_shape_map"]["/World/base/target_site"]
                owner = len(source.articulation_label) - 1
                scene = ModelBuilder()
                scene.add_site(-1, label="decoy")
                scene.add_builder(source, label_prefix="copy")
                target += 1
                scene.add_usd(stage, root_path="/World/base", ignore_paths=["/World/base/reference_site"])
                model = scene.finalize(device="cpu")
                np.testing.assert_array_equal(model.mujoco.actuator_articulation.numpy(), [owner])
                self.assertEqual(ArticulationView(model, [owner]).custom_frequency_counts["mujoco:actuator"], 1)
                for include_sites in (True, False):
                    with self.subTest(include_sites=include_sites):
                        solver = SolverMuJoCo(model, disable_contacts=True, include_sites=include_sites)
                        mj_model = solver.mj_model
                        self.assertEqual(mj_model.nu, 1)
                        target_id = mujoco.mj_name2id(
                            mj_model, mujoco.mjtObj.mjOBJ_SITE, f"{model.shape_label[target]}_{target}"
                        )
                        self.assertGreaterEqual(target_id, 0)
                        np.testing.assert_array_equal(mj_model.actuator_trnid[0], [target_id, -1])

    @requires(*MUJOCO_MODULES)
    def test_deferred_custom_site_with_default_type_survives_composition(self):
        """Keep a default-typed deferred site and an indexed joint distinct when copying."""
        mujoco = SolverMuJoCo.import_mujoco()[0]
        for joint_control in ("absent", "default", "explicit"):
            for omit_site_trnid in (False, True):
                with self.subTest(joint_control=joint_control, omit_site_trnid=omit_site_trnid):
                    source = ModelBuilder()
                    SolverMuJoCo.register_custom_attributes(source)
                    joint_body = source.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)), label="joint_body")
                    joint = source.add_joint_revolute(parent=-1, child=joint_body, label="joint")
                    source.add_articulation([joint], label="joint_owner")
                    site_body = source.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)), label="site_body")
                    site_joint = source.add_joint_revolute(parent=-1, child=site_body, label="site_joint")
                    source.add_articulation([site_joint], label="site_owner")
                    decoy_body = source.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)), label="decoy_body")
                    decoy_joint = source.add_joint_revolute(parent=-1, child=decoy_body, label="decoy_joint")
                    source.add_articulation([decoy_joint], label="decoy_owner")
                    source.add_site(-1, label="unrelated_site")
                    target = source.add_site(site_body, label="target_site")

                    if joint_control != "absent":
                        joint_row = {
                            "mujoco:actuator_trnid": wp.vec2i(0, -1),
                            # An indexed joint must win over this site label.
                            "mujoco:actuator_target_label": "target_site",
                        }
                        if joint_control == "explicit":
                            joint_row["mujoco:actuator_trntype"] = int(SolverMuJoCo.TrnType.JOINT)
                        source.add_custom_values(**joint_row)
                    site_row = {"mujoco:actuator_target_label": "target_site"}
                    if not omit_site_trnid:
                        site_row["mujoco:actuator_trnid"] = wp.vec2i(-1, -1)
                    source.add_custom_values(**site_row)

                    scene = ModelBuilder()
                    scene.add_site(-1, label="outer_decoy")
                    scene.add_builder(source, label_prefix="copy")
                    replicated = ModelBuilder()
                    replicated.add_site(-1, label="outer_decoy")
                    replicated.replicate(source, 2, label_prefixes=["first", "second"])

                    single_owners = [1] if joint_control == "absent" else [0, 1]
                    replicated_owners = [1, 4] if joint_control == "absent" else [0, 1, 3, 4]
                    for kind, builder, target_shape, owners in (
                        ("source", source, target, single_owners),
                        ("copy", scene, target + 1, single_owners),
                        ("replicate", replicated, target + 1, replicated_owners),
                    ):
                        if (
                            builder is source
                            and joint_control != "absent"
                            and (joint_control == "explicit" or omit_site_trnid)
                        ):
                            with self.assertWarnsRegex(NewtonWarning, "Missing values will be filled with defaults"):
                                model = builder.finalize(device="cpu")
                        else:
                            model = builder.finalize(device="cpu")
                        if kind == "replicate":
                            rows_per_world = 1 + int(joint_control != "absent")
                            site_rows = [rows_per_world - 1, 2 * rows_per_world - 1]
                            np.testing.assert_array_equal(
                                model.mujoco.actuator_trntype.numpy()[site_rows],
                                [int(SolverMuJoCo.TrnType.SITE)] * 2,
                            )
                            np.testing.assert_array_equal(
                                model.mujoco.actuator_trnid.numpy()[site_rows],
                                [[target_shape, -1], [target_shape + source.shape_count, -1]],
                            )
                        np.testing.assert_array_equal(model.mujoco.actuator_articulation.numpy(), owners)
                        solver = SolverMuJoCo(
                            model, disable_contacts=True, include_sites=False, use_mujoco_cpu=kind != "replicate"
                        )
                        mj_model = solver.mj_model
                        source_indices = solver.mjc_actuator_to_newton_actuator_idx.numpy()
                        has_joint_control = joint_control != "absent"
                        self.assertEqual(
                            mj_model.nu, 1 + int(has_joint_control), f"{kind}: source rows {source_indices}"
                        )
                        site_act = int(np.flatnonzero(source_indices == int(has_joint_control))[0])
                        if has_joint_control:
                            joint_act = int(np.flatnonzero(source_indices == 0)[0])
                            self.assertEqual(mj_model.actuator_trntype[joint_act], mujoco.mjtTrn.mjTRN_JOINT)
                            joint_id = mujoco.mj_name2id(
                                mj_model, mujoco.mjtObj.mjOBJ_JOINT, model.joint_label[0].replace("/", "_")
                            )
                            self.assertGreaterEqual(joint_id, 0)
                            self.assertEqual(mj_model.actuator_trnid[joint_act, 0], joint_id)
                        self.assertEqual(mj_model.actuator_trntype[site_act], mujoco.mjtTrn.mjTRN_SITE)
                        site_id = mujoco.mj_name2id(
                            mj_model,
                            mujoco.mjtObj.mjOBJ_SITE,
                            f"{model.shape_label[target_shape]}_{target_shape}",
                        )
                        self.assertGreaterEqual(site_id, 0)
                        np.testing.assert_array_equal(mj_model.actuator_trnid[site_act], [site_id, -1])

    @requires(*MUJOCO_MODULES)
    def test_deferred_default_type_reference_before_target(self):
        """Retain a default-typed reference when its target is added after copying."""
        mujoco = SolverMuJoCo.import_mujoco()[0]
        for order in ("direct", "copy_before_target", "copy_after_target"):
            with self.subTest(order=order):
                builder = ModelBuilder()
                SolverMuJoCo.register_custom_attributes(builder)
                body = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)), label="reference_body")
                joint = builder.add_joint_free(child=body)
                builder.add_articulation([joint], label="reference")
                reference = builder.add_site(body, label="reference_site")
                builder.add_custom_values(
                    **{
                        "mujoco:actuator_target_label": "late_target",
                        "mujoco:actuator_trnid": wp.vec2i(-1, reference),
                    }
                )

                def copy_with_decoy(source):
                    destination = ModelBuilder()
                    destination.add_site(-1, label="decoy")
                    destination.add_builder(source)
                    return destination

                if order == "copy_before_target":
                    builder = copy_with_decoy(builder)
                    reference += 1
                body = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)), label="target_body")
                joint = builder.add_joint_free(child=body)
                builder.add_articulation([joint], label="target")
                target = builder.add_site(body, label="late_target")
                if order == "copy_after_target":
                    builder = copy_with_decoy(builder)
                    target += 1
                    reference += 1

                model = builder.finalize(device="cpu")
                np.testing.assert_array_equal(model.mujoco.actuator_articulation.numpy(), [1])
                self.assertEqual(ArticulationView(model, [0]).custom_frequency_counts["mujoco:actuator"], 0)
                target_view = ArticulationView(model, [1])
                self.assertEqual(target_view.custom_frequency_counts["mujoco:actuator"], 1)
                control = model.control()
                target_view.set_attribute("mujoco.ctrl", control, np.array([[[0.7]]], dtype=np.float32))
                np.testing.assert_allclose(control.mujoco.ctrl.numpy(), [0.7])

                for include_sites in (True, False):
                    with self.subTest(include_sites=include_sites):
                        solver = SolverMuJoCo(model, disable_contacts=True, include_sites=include_sites)
                        mj_model = solver.mj_model
                        self.assertEqual(mj_model.nu, 1)
                        self.assertEqual(mj_model.actuator_trntype[0], mujoco.mjtTrn.mjTRN_SITE)
                        expected = [
                            mujoco.mj_name2id(
                                mj_model,
                                mujoco.mjtObj.mjOBJ_SITE,
                                f"{model.shape_label[shape]}_{shape}",
                            )
                            for shape in (target, reference)
                        ]
                        self.assertTrue(all(site >= 0 for site in expected))
                        np.testing.assert_array_equal(mj_model.actuator_trnid[0], expected)

    @requires("pxr.Usd", "newton_usd_schemas", *MUJOCO_MODULES)
    def test_site_actuator_deferred_target_replicated_worlds(self):
        """Preserve deferred target and reference identities through world replication."""
        from pxr import Usd

        stage = Usd.Stage.CreateInMemory()
        stage.GetRootLayer().ImportFromString(USD_SITE_ACTUATOR_WITH_REFSITE)
        source = ModelBuilder()
        SolverMuJoCo.register_custom_attributes(source)
        first = source.add_usd(stage, ignore_paths=["/World/base/target_site"])
        reference_shape = first["path_shape_map"]["/World/base/reference_site"]
        body = source.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)), label="late_body")
        joint = source.add_joint_free(child=body)
        source.add_articulation([joint], label="late")
        target_shape = source.add_site(body, label="/World/base/target_site")
        source_shape_count = source.shape_count
        source_articulation_count = source.articulation_count

        scene = ModelBuilder()
        scene.add_site(-1, label="decoy")
        scene.replicate(source, copy_count=2)
        model = scene.finalize(device="cpu")
        first_target = target_shape + 1
        first_reference = reference_shape + 1
        np.testing.assert_array_equal(
            model.mujoco.actuator_trnid.numpy(),
            [
                [first_target, first_reference],
                [first_target + source_shape_count, first_reference + source_shape_count],
            ],
        )
        np.testing.assert_array_equal(model.mujoco.actuator_articulation.numpy(), [1, 1 + source_articulation_count])
        view = ArticulationView(model, "late")
        self.assertEqual(view.custom_frequency_counts["mujoco:actuator"], 1)
        control = model.control()
        view.set_attribute("mujoco.ctrl", control, np.array([[[0.3]], [[0.8]]], dtype=np.float32))
        np.testing.assert_allclose(control.mujoco.ctrl.numpy(), [0.3, 0.8])

        mujoco = SolverMuJoCo.import_mujoco()[0]
        for include_sites in (True, False):
            with self.subTest(include_sites=include_sites):
                solver = SolverMuJoCo(model, disable_contacts=True, include_sites=include_sites)
                mj_model = solver.mj_model
                self.assertEqual(mj_model.nu, 1)
                expected = [
                    mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SITE, f"{model.shape_label[shape]}_{shape}")
                    for shape in (first_target, first_reference)
                ]
                self.assertTrue(all(site >= 0 for site in expected))
                np.testing.assert_array_equal(mj_model.actuator_trnid[0], expected)

    @requires("pxr.Usd", "newton_usd_schemas", *MUJOCO_MODULES)
    def test_site_actuator_target_added_after_copy_in_each_world(self):
        """Resolve late targets in their own worlds after copying unresolved actuators."""
        from pxr import Usd

        stage = Usd.Stage.CreateInMemory()
        stage.GetRootLayer().ImportFromString(USD_SITE_ACTUATOR_WITH_REFSITE)
        source = ModelBuilder()
        SolverMuJoCo.register_custom_attributes(source)
        result = source.add_usd(stage, ignore_paths=["/World/base/target_site"])
        reference = result["path_shape_map"]["/World/base/reference_site"]

        target_builder = ModelBuilder()
        body = target_builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)), label="late_body")
        joint = target_builder.add_joint_free(child=body)
        target_builder.add_articulation([joint], label="late")
        target = target_builder.add_site(body, label="/World/base/target_site")

        scene = ModelBuilder()
        scene.add_site(-1, label="decoy")
        for _ in range(2):
            scene.begin_world()
            scene.add_builder(source)
            scene.add_builder(target_builder)
            scene.end_world()
        model = scene.finalize(device="cpu")
        first_reference = reference + 1
        first_target = target + source.shape_count + 1
        shapes_per_world = source.shape_count + target_builder.shape_count
        np.testing.assert_array_equal(
            model.mujoco.actuator_trnid.numpy(),
            [[-1, first_reference], [-1, first_reference + shapes_per_world]],
        )
        np.testing.assert_array_equal(model.mujoco.actuator_articulation.numpy(), [1, 3])
        view = ArticulationView(model, "late")
        self.assertEqual(view.custom_frequency_counts["mujoco:actuator"], 1)
        control = model.control()
        view.set_attribute("mujoco.ctrl", control, np.array([[[0.3]], [[0.8]]], dtype=np.float32))
        np.testing.assert_allclose(control.mujoco.ctrl.numpy(), [0.3, 0.8])

        mujoco = SolverMuJoCo.import_mujoco()[0]
        for include_sites in (True, False):
            with self.subTest(include_sites=include_sites):
                solver = SolverMuJoCo(model, disable_contacts=True, include_sites=include_sites)
                mj_model = solver.mj_model
                self.assertEqual(mj_model.nu, 1)
                expected = [
                    mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SITE, f"{model.shape_label[shape]}_{shape}")
                    for shape in (first_target, first_reference)
                ]
                self.assertTrue(all(site >= 0 for site in expected))
                np.testing.assert_array_equal(mj_model.actuator_trnid[0], expected)

    @requires("pxr.Usd", "newton_usd_schemas", *MUJOCO_MODULES)
    def test_site_actuator_authored_global_target_is_unowned(self):
        """Do not assign a global authored target to the label's articulation."""
        from pxr import Gf, Sdf, Usd

        stage = Usd.Stage.CreateInMemory()
        stage.GetRootLayer().ImportFromString(USD_SITE_ACTUATOR_WITH_REFSITE)
        builder = ModelBuilder()
        SolverMuJoCo.register_custom_attributes(builder)
        target = builder.add_site(-1, label="global_target")
        stage.GetPrimAtPath("/World/relative_site_motor").CreateAttribute(
            "newton:mujoco:actuator_trnid", Sdf.ValueTypeNames.Int2
        ).Set(Gf.Vec2i(target, -1))
        builder.add_usd(stage)
        model = builder.finalize(device="cpu")
        np.testing.assert_array_equal(model.mujoco.actuator_articulation.numpy(), [-1])
        self.assertEqual(ArticulationView(model, [0]).custom_frequency_counts["mujoco:actuator"], 0)

        solver = SolverMuJoCo(model, disable_contacts=True, include_sites=False)
        mujoco = SolverMuJoCo.import_mujoco()[0]
        target_id = mujoco.mj_name2id(
            solver.mj_model, mujoco.mjtObj.mjOBJ_SITE, f"{model.shape_label[target]}_{target}"
        )
        self.assertGreaterEqual(target_id, 0)
        self.assertEqual(solver.mj_model.actuator_trnid[0, 0], target_id)

    @requires(*MUJOCO_MODULES)
    def test_site_actuator_with_include_sites_false(self):
        """Site actuator is resolved even when include_sites=False."""
        builder = ModelBuilder()
        builder.add_mjcf(MJCF_SITE_ACTUATOR, ctrl_direct=True)
        model = builder.finalize()

        solver = SolverMuJoCo(model, iterations=1, disable_contacts=True, include_sites=False)
        mj_model = solver.mj_model

        import mujoco

        mj_site_trntype = mujoco.mjtTrn.mjTRN_SITE
        site_acts = [i for i in range(mj_model.nu) if mj_model.actuator_trntype[i] == mj_site_trntype]
        self.assertEqual(len(site_acts), 1, "Site actuator should be exported even with include_sites=False")

        mj_idx = site_acts[0]
        np.testing.assert_allclose(mj_model.actuator_gainprm[mj_idx, :3], [25.0, 0.0, 0.0], atol=1e-5)

        site_id = mj_model.actuator_trnid[mj_idx, 0]
        self.assertGreaterEqual(site_id, 0)
        self.assertLess(site_id, mj_model.nsite)

    @requires("pxr.Usd", *MUJOCO_MODULES)
    def test_site_actuator_from_usd(self):
        """Site actuator is parsed from a USD MjcActuator prim targeting a MjcSiteAPI prim."""
        builder = ModelBuilder()
        SolverMuJoCo.register_custom_attributes(builder)
        builder.add_usd(get_asset("site_actuator_mjc.usda"))
        model = builder.finalize()

        # USD parse should yield exactly one actuator with trntype=SITE
        site_trntype = int(SolverMuJoCo.TrnType.SITE)
        trntype = model.mujoco.actuator_trntype.numpy()
        site_indices = [i for i in range(len(trntype)) if trntype[i] == site_trntype]
        self.assertEqual(len(site_indices), 1, "Expected exactly one SITE actuator parsed from USD")

        solver = SolverMuJoCo(model)
        mj_model = solver.mj_model

        import mujoco

        mj_site_trntype = mujoco.mjtTrn.mjTRN_SITE
        site_acts = [i for i in range(mj_model.nu) if mj_model.actuator_trntype[i] == mj_site_trntype]
        self.assertEqual(len(site_acts), 1, "Expected exactly one site actuator in MuJoCo model")

        mj_idx = site_acts[0]
        site_id = mj_model.actuator_trnid[mj_idx, 0]
        self.assertGreaterEqual(site_id, 0)
        self.assertLess(site_id, mj_model.nsite)

        # 6-DoF gear round-trips from USD `uniform double[] mjc:gear = [0, 0, 10, 0, 0, 2]`
        np.testing.assert_allclose(mj_model.actuator_gear[mj_idx, :6], [0.0, 0.0, 10.0, 0.0, 0.0, 2.0], atol=1e-5)

    @requires(*MUJOCO_MODULES)
    def test_site_actuator_applies_force_at_site(self):
        """Stepping with a site actuator produces qfrc_actuator matching native MuJoCo."""
        builder = ModelBuilder()
        builder.add_mjcf(MJCF_SITE_ACTUATOR, ctrl_direct=True)
        model = builder.finalize()

        solver = SolverMuJoCo(model, iterations=1, disable_contacts=True)

        import mujoco

        state_0 = model.state()
        state_1 = model.state()
        observables = solver.observables(kinds={solver.ObservableKind.QFRC_ACTUATOR})
        control = model.control()

        # Identify the Newton-side actuator ordering so we can set matching ctrl
        # values on Newton and native MuJoCo.
        newton_trntype = model.mujoco.actuator_trntype.numpy()
        site_trntype = int(SolverMuJoCo.TrnType.SITE)
        newton_site_idx = int(np.where(newton_trntype == site_trntype)[0][0])
        newton_joint_idx = int(np.where(newton_trntype != site_trntype)[0][0])

        ctrl = np.zeros(model.mujoco.actuator_trntype.shape[0], dtype=np.float32)
        ctrl[newton_site_idx] = 0.5  # site-actuator input
        ctrl[newton_joint_idx] = 0.7  # joint-motor input
        control.mujoco.ctrl = wp.array(ctrl, dtype=wp.float32, device=model.device)

        solver.step(state_0, state_1, control, None, dt=0.001, observables=observables)
        qfrc_newton = observables.qfrc_actuator.numpy()

        # Native MuJoCo reference: mj_forward with the same ctrl mapped through
        # the MuJoCo-side actuator ordering (which may permute Newton's).
        native_model = SolverMuJoCo.import_mujoco()[0].MjModel.from_xml_string(MJCF_SITE_ACTUATOR)
        data = mujoco.MjData(native_model)
        mjc_to_newton = solver.mjc_actuator_to_newton_idx.numpy()
        for mj_idx in range(native_model.nu):
            data.ctrl[mj_idx] = ctrl[mjc_to_newton[mj_idx]]
        mujoco.mj_forward(native_model, data)
        qfrc_native = np.array(data.qfrc_actuator)

        self.assertGreater(
            float(np.max(np.abs(qfrc_native))),
            0.0,
            "Test fixture must produce a nonzero reference qfrc for the assertion to be meaningful",
        )
        np.testing.assert_allclose(qfrc_newton, qfrc_native, atol=1e-4)

    @requires(*MUJOCO_MODULES)
    def test_site_actuator_multiworld_separate(self):
        """Partition site actuators by world and export one to the MuJoCo template."""
        robot_builder = ModelBuilder()
        robot_builder.add_mjcf(MJCF_SITE_ACTUATOR, ctrl_direct=True)

        main_builder = ModelBuilder()
        main_builder.add_world(robot_builder)
        main_builder.add_world(robot_builder)
        model = main_builder.finalize()

        # actuator_world should partition actuators between the two worlds.
        actuator_world = model.mujoco.actuator_world.numpy()
        per_world = len(actuator_world) // 2
        self.assertGreater(per_world, 0)
        for i in range(per_world):
            self.assertEqual(actuator_world[i], 0, f"Actuator {i} should belong to world 0")
        for i in range(per_world, 2 * per_world):
            self.assertEqual(actuator_world[i], 1, f"Actuator {i} should belong to world 1")

        # Construction must not raise -- exercises the per-world shape filter
        # for SITE trntype in _init_mjc_model_for_world.
        solver = SolverMuJoCo(model, iterations=1, disable_contacts=True)

        import mujoco

        mj_site_trntype = mujoco.mjtTrn.mjTRN_SITE
        site_acts_per_world = [
            i for i in range(solver.mj_model.nu) if solver.mj_model.actuator_trntype[i] == mj_site_trntype
        ]
        self.assertEqual(
            len(site_acts_per_world),
            1,
            "The template MuJoCo model should export exactly one site actuator",
        )

    @requires(*MUJOCO_MODULES)
    def test_site_actuator_required_shape_preserved_with_include_sites_false(self):
        """With include_sites=False, the site shape referenced by an actuator is still exported."""
        builder = ModelBuilder()
        builder.add_mjcf(MJCF_SITE_ACTUATOR, ctrl_direct=True)
        model = builder.finalize()

        solver = SolverMuJoCo(model, iterations=1, disable_contacts=True, include_sites=False)
        mj_model = solver.mj_model

        # The referenced site must have survived the `include_sites=False` filter
        # because the actuator declared it as required.
        self.assertGreaterEqual(mj_model.nsite, 1, "Actuator-referenced site must be preserved")

        import mujoco

        mj_site_trntype = mujoco.mjtTrn.mjTRN_SITE
        site_acts = [i for i in range(mj_model.nu) if mj_model.actuator_trntype[i] == mj_site_trntype]
        self.assertEqual(len(site_acts), 1)
        mj_idx = site_acts[0]

        # The actuator's trnid must point at a site that actually exists in the
        # exported MuJoCo model (verifies the shape was not silently dropped).
        site_id = int(mj_model.actuator_trnid[mj_idx, 0])
        self.assertGreaterEqual(site_id, 0)
        self.assertLess(site_id, mj_model.nsite)
        self.assertGreaterEqual(int(mj_model.site_bodyid[site_id]), 0)

    @requires(*MUJOCO_MODULES)
    def test_site_actuator_6dof_gear_mjcf(self):
        """Non-trivial 6-DoF gear on a site actuator round-trips through MJCF."""
        mjcf_6dof_gear = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="test_site_gear">
    <option gravity="0 0 -9.81"/>
    <worldbody>
        <body name="base" pos="0 0 1">
            <freejoint name="root"/>
            <geom type="box" size="0.1 0.1 0.1" mass="1"/>
            <site name="wrench_site" pos="0 0 0.1"/>
        </body>
    </worldbody>
    <actuator>
        <general name="wrench" site="wrench_site" gear="1 2 3 4 5 6"/>
    </actuator>
</mujoco>
"""

        builder = ModelBuilder()
        builder.add_mjcf(mjcf_6dof_gear, ctrl_direct=True)
        model = builder.finalize()

        solver = SolverMuJoCo(model, iterations=1, disable_contacts=True)
        newton_mj = solver.mj_model

        import mujoco

        mj_site_trntype = mujoco.mjtTrn.mjTRN_SITE
        site_acts = [i for i in range(newton_mj.nu) if newton_mj.actuator_trntype[i] == mj_site_trntype]
        self.assertEqual(len(site_acts), 1)
        mj_idx = site_acts[0]
        np.testing.assert_allclose(newton_mj.actuator_gear[mj_idx, :6], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], atol=1e-5)

        # Parity check: native MuJoCo sees the same gear vector on its site actuator.
        native_model = SolverMuJoCo.import_mujoco()[0].MjModel.from_xml_string(mjcf_6dof_gear)
        native_site_acts = [i for i in range(native_model.nu) if native_model.actuator_trntype[i] == mj_site_trntype]
        self.assertEqual(len(native_site_acts), 1)
        np.testing.assert_allclose(
            newton_mj.actuator_gear[mj_idx, :6],
            native_model.actuator_gear[native_site_acts[0], :6],
            atol=1e-5,
        )

    @requires(*MUJOCO_MODULES)
    def test_mjc_actuator_to_newton_actuator_global_actuator(self):
        """Route direct controls and gear updates for a global actuator shared across worlds."""
        builder = ModelBuilder(gravity=(0.0, 0.0, 0.0))
        SolverMuJoCo.register_custom_attributes(builder)
        for _ in range(2):
            builder.begin_world()
            link = builder.add_link(mass=1.0)
            builder.add_shape_sphere(link, radius=0.1)
            joint = builder.add_joint_revolute(parent=-1, child=link, axis=wp.vec3(0.0, 1.0, 0.0))
            builder.add_articulation([joint])
            mujoco_helpers.add_actuator_motor(builder, mujoco_helpers.ActuatorTarget.joint(joint), gear=(1.0,))
            builder.end_world()
        site = builder.add_site(-1)
        mujoco_helpers.add_actuator_motor(
            builder, mujoco_helpers.ActuatorTarget.site(site), gear=(1.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        )

        model = builder.finalize()
        solver = SolverMuJoCo(model, disable_contacts=True)
        np.testing.assert_array_equal(solver.mjc_actuator_to_newton_actuator.numpy(), [[0, 2], [1, 2]])

        state_in = model.state()
        state_out = model.state()
        ctrl = model.control()
        ctrl.mujoco.ctrl.assign([0.2, -0.4, 0.7])
        solver.step(state_in, state_out, ctrl, None, dt=0.002)
        np.testing.assert_allclose(solver.mjw_data.ctrl.numpy(), [[0.2, 0.7], [-0.4, 0.7]], atol=1e-6)

        gear_np = model.mujoco.actuator_gear.numpy().copy()
        gear_np[0, 0] = 2.0
        gear_np[1, 0] = 3.0
        gear_np[2, 0] = 4.0
        model.mujoco.actuator_gear.assign(gear_np)
        solver.notify_model_changed(ModelFlags.ACTUATOR_PROPERTIES)
        np.testing.assert_allclose(solver.mjw_model.actuator_gear.numpy()[:, :, 0], [[2.0, 4.0], [3.0, 4.0]])


if __name__ == "__main__":
    unittest.main()
