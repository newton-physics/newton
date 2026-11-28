# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Tests for programmatic MuJoCo-specific model authoring helpers."""

import array
import unittest
import warnings

import numpy as np
import warp as wp

import newton
from newton.solvers import mujoco
from newton.tests.unittest_utils import MUJOCO_MODULES, requires


def _add_revolute(builder: newton.ModelBuilder, label: str) -> tuple[int, int]:
    """Add a single-body revolute articulation and return its body and joint."""
    body = builder.add_link(
        mass=1.0,
        inertia=wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
        label=f"{label}_body",
    )
    joint = builder.add_joint_revolute(parent=-1, child=body, axis=wp.vec3(0.0, 0.0, 1.0), label=label)
    builder.add_articulation([joint], label=f"{label}_articulation")
    return body, joint


class TestMuJoCoActuatorAuthoring(unittest.TestCase):
    """Tests for public MuJoCo actuator authoring helpers."""

    @requires(*MUJOCO_MODULES)
    def test_add_actuator_dcmotor(self):
        """Match native shortcut resolution without duplicating dynamics tests."""
        native = newton.solvers.SolverMuJoCo.import_mujoco()[0]
        builder = newton.ModelBuilder()
        _, joint = _add_revolute(builder, "hinge")
        target = mujoco.ActuatorTarget.joint(joint)
        reference = native.MjSpec()
        for signature, controller in (
            ("voltage", (0.0,) * 6),
            ("pos", (5.0, 1.0, 0.2, 10.0, 2.0, 3.0)),
            ("vel", (0.0, 0.0, 0.2, 10.0, 0.0, 3.0)),
        ):
            index = mujoco.add_actuator_dcmotor(
                builder,
                target,
                motorconst=(0.05, 0.06),
                resistance=2.0,
                input=signature,
                controller=controller,
                inductance=(0.01, 20.0),
                thermal=(0.004, 10.0, 30.0, 0.001, 0.4, 90.0),
                nominal=(24.0, 0.2, 100.0),
                saturation=(2.0, 4.0, 7.0),
                cogging=(0.1, 6.0, 0.2),
                lugre=(0.3, 0.4, 0.5, 12.0, 0.02),
                damping=(0.7, 0.2, 0.1),
                armature=0.02,
                gear=(3.0,),
                ctrlrange=(-2.0, 2.0),
                ctrl=0.25,
            )
            motor = reference.add_actuator()
            motor.set_to_dcmotor(
                motorconst=[0.05, 0.06],
                resistance=2.0,
                ctrlspec={"pos": 1, "vel": 2, "voltage": 8}[signature],
                controller=controller,
                inductance=[0.01, 20.0],
                thermal=[0.004, 10.0, 30.0, 0.001, 0.4, 90.0],
                nominal=[24.0, 0.2, 100.0],
                saturation=[2.0, 4.0, 7.0],
                cogging=[0.1, 6.0, 0.2],
                lugre=[0.3, 0.4, 0.5, 12.0, 0.02],
            )
            for name in ("dynprm", "gainprm", "biasprm", "ctrlspec", "dyntype", "gaintype", "biastype", "forcerange"):
                expected = getattr(motor, name)
                if name.endswith("type"):
                    expected = int(expected)
                np.testing.assert_allclose(builder.custom_attributes[f"mujoco:actuator_{name}"].values[index], expected)
        model = builder.finalize(device="cpu")
        np.testing.assert_array_equal(model.mujoco.ctrl_type.numpy(), newton.solvers.SolverMuJoCo.CtrlType.DCMOTOR)
        np.testing.assert_allclose(model.mujoco.ctrl.numpy(), 0.25)
        np.testing.assert_allclose(model.mujoco.actuator_damping.numpy(), 0.7)
        np.testing.assert_allclose(model.mujoco.actuator_dampingpoly.numpy(), [[0.2, 0.1]] * 3)
        self.assertEqual(model.custom_frequency_counts["mujoco:actuator"], 3)

        for kwargs, error in (
            ({"input": "pos vel"}, NotImplementedError),
            ({"input": True}, NotImplementedError),
            ({"input": "position"}, NotImplementedError),
            ({"input": "velocity"}, NotImplementedError),
            ({"input": "anything.pos"}, NotImplementedError),
            ({"input": "anything_vel"}, NotImplementedError),
            ({"motorconst": (1.0, 2.0, 3.0)}, ValueError),
            ({"custom_attributes": {"mujoco:actuator_ctrlspec": 8}}, ValueError),
        ):
            kwargs.setdefault("motorconst", (0.05,))
            with self.subTest(kwargs=kwargs), self.assertRaises(error):
                mujoco.add_actuator_dcmotor(builder, target, resistance=2.0, **kwargs)
        self.assertEqual(builder._custom_frequency_counts["mujoco:actuator"], 3)

        # Low-level authoring shares the same supported enum names as MJCF/USD.
        mujoco.add_actuator_general(
            builder,
            target,
            dyntype="dcmotor",
            gaintype="dcmotor",
            biastype="dcmotor",
            dynprm=motor.dynprm,
            gainprm=motor.gainprm,
            biasprm=motor.biasprm,
            actearly=motor.actearly,
            actdim=motor.actdim,
            custom_attributes={"mujoco:actuator_ctrlspec": 2},
        )
        solver = newton.solvers.SolverMuJoCo(builder.finalize(device="cpu"), use_mujoco_cpu=True, disable_contacts=True)
        np.testing.assert_array_equal(solver.mj_model.actuator_gaintype, int(native.mjtGain.mjGAIN_DCMOTOR))
        self.assertEqual(solver.mj_model.nu, 4)

    @requires(*MUJOCO_MODULES)
    def test_add_actuator_dcmotor_nominal_inference_uses_damping(self):
        """Include actuator damping when inferring electrical parameters."""
        native = newton.solvers.SolverMuJoCo.import_mujoco()[0]
        reference = native.MjSpec.from_string(
            '<mujoco><actuator><dcmotor nominal="24 1.2 100" damping="0.001"/></actuator></mujoco>'
        ).actuators[0]
        builder = newton.ModelBuilder()
        _, joint = _add_revolute(builder, "hinge")
        index = mujoco.add_actuator_dcmotor(
            builder,
            mujoco.ActuatorTarget.joint(joint),
            nominal=(24.0, 1.2, 100.0),
            damping=(0.001,),
        )

        gainprm = builder.custom_attributes["mujoco:actuator_gainprm"].values[index]
        biasprm = builder.custom_attributes["mujoco:actuator_biasprm"].values[index]
        np.testing.assert_allclose(gainprm, reference.gainprm, rtol=1e-7, atol=1e-8)
        np.testing.assert_allclose(biasprm, reference.biasprm, rtol=1e-7, atol=1e-8)
        np.testing.assert_allclose(gainprm[:2], [4.4, 0.22], rtol=1e-7, atol=1e-8)

    def test_add_actuator_shortcuts_and_ranges(self):
        """Normalize shortcut parameters and authored range metadata."""
        builder = newton.ModelBuilder()
        _, joint = _add_revolute(builder, "hinge")
        target = mujoco.ActuatorTarget.joint(joint)

        mujoco.add_actuator_motor(builder, target=target, ctrlrange=(-2.0, 2.0), ctrllimited=True)
        mujoco.add_actuator_position(builder, target=target, kp=10.0, kv=2.0)
        mujoco.add_actuator_velocity(builder, target=target, kv=3.0)
        mujoco.add_actuator_general(
            builder,
            target=target,
            dyntype="filterexact",
            dynprm=(0.05,),
            gainprm=(4.0,),
            biasprm=(0.0, -4.0, -0.5),
        )
        model = builder.finalize()

        self.assertEqual(model.custom_frequency_counts["mujoco:actuator"], 4)
        np.testing.assert_array_equal(model.mujoco.actuator_has_ctrlrange.numpy(), [1, 0, 0, 0])
        np.testing.assert_array_equal(model.mujoco.actuator_ctrllimited.numpy(), [1, 2, 2, 2])
        np.testing.assert_allclose(model.mujoco.actuator_gainprm.numpy()[:, 0], [1.0, 10.0, 3.0, 4.0])
        np.testing.assert_allclose(model.mujoco.actuator_biasprm.numpy()[1, :3], [0.0, -10.0, -2.0])
        np.testing.assert_allclose(model.mujoco.actuator_biasprm.numpy()[2, :3], [0.0, 0.0, -3.0])

    def test_reject_multidof_joint_without_dof(self):
        """Require an explicit local DOF for multi-DOF joint targets."""
        builder = newton.ModelBuilder()
        body = builder.add_link(mass=1.0)
        joint = builder.add_joint_d6(
            parent=-1,
            child=body,
            angular_axes=[newton.ModelBuilder.JointDofConfig(axis=axis) for axis in (newton.Axis.X, newton.Axis.Y)],
        )
        builder.add_articulation([joint])

        with self.assertRaisesRegex(ValueError, "dof"):
            mujoco.add_actuator_motor(builder, target=mujoco.ActuatorTarget.joint(joint))

    @requires(*MUJOCO_MODULES)
    def test_d6_actuator_drives_selected_axis(self):
        """Drive each D6 axis through both local and absolute DOF targets."""
        native = newton.solvers.SolverMuJoCo.import_mujoco()[0]
        for absolute in (False, True):
            with self.subTest(absolute=absolute):
                builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
                _add_revolute(builder, "prefix")
                body = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
                joint = builder.add_joint_d6(
                    parent=-1,
                    child=body,
                    angular_axes=[
                        newton.ModelBuilder.JointDofConfig(axis=axis) for axis in (newton.Axis.X, newton.Axis.Y)
                    ],
                )
                builder.add_articulation([joint])
                for dof in range(2):
                    target = (
                        mujoco.ActuatorTarget.joint_dof(builder.joint_qd_start[joint] + dof)
                        if absolute
                        else mujoco.ActuatorTarget.joint(joint, dof=dof)
                    )
                    mujoco.add_actuator_motor(builder, target, gear=(2.0,))
                solver = newton.solvers.SolverMuJoCo(builder.finalize(), use_mujoco_cpu=True, disable_contacts=True)
                data = native.MjData(solver.mj_model)
                for dof in range(2):
                    data.ctrl[:] = 0.0
                    data.ctrl[dof] = 1.0
                    native.mj_forward(solver.mj_model, data)
                    expected = np.zeros(3)
                    expected[1 + dof] = 2.0
                    np.testing.assert_allclose(data.qfrc_actuator, expected, atol=1e-7)

    @requires(*MUJOCO_MODULES)
    def test_ball_free_targets_require_native_gear(self):
        """Reject ambiguous Newton DOF selection on native ball/free transmissions."""
        rotation = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), np.pi / 2)
        for joint_type, gear in (
            ("ball", (1.0, 0.0, 0.0)),
            ("free", (0.0, 0.0, 0.0, 1.0, 0.0, 0.0)),
            ("free", (1.0, 0.0, 0.0, 0.0, 0.0, 0.0)),
        ):
            with self.subTest(joint_type=joint_type, gear=gear):
                builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
                body = builder.add_link(
                    mass=1.0,
                    inertia=wp.mat33(np.eye(3)),
                    com=wp.vec3(0.1, 0.2, 0.0) if joint_type == "free" else wp.vec3(),
                )
                joint = getattr(builder, f"add_joint_{joint_type}")(parent=-1, child=body)
                builder.add_articulation([joint])
                q_start = builder.joint_q_start[joint] + (3 if joint_type == "free" else 0)
                builder.joint_q[q_start : q_start + 4] = list(rotation)
                for target in (mujoco.ActuatorTarget.joint(joint, dof=0), mujoco.ActuatorTarget.joint_dof(0)):
                    with self.subTest(target=target), self.assertRaisesRegex(ValueError, "native.*gear"):
                        mujoco.add_actuator_motor(builder, target, gear=gear)
                with self.assertRaisesRegex(ValueError, "gear"):
                    mujoco.add_actuator_motor(builder, mujoco.ActuatorTarget.joint(joint))
                self.assertEqual(builder._custom_frequency_counts.get("mujoco:actuator", 0), 0)

                mujoco.add_actuator_motor(builder, mujoco.ActuatorTarget.joint(joint), gear=gear, ctrl=1.0)
                model = builder.finalize()
                velocities = []
                for use_mujoco_cpu in (True, False):
                    solver = newton.solvers.SolverMuJoCo(model, use_mujoco_cpu=use_mujoco_cpu, disable_contacts=True)
                    np.testing.assert_allclose(solver.mj_model.actuator_gear[0], list(gear) + [0.0] * (6 - len(gear)))
                    state0, state1 = model.state(), model.state()
                    newton.eval_fk(model, model.joint_q, model.joint_qd, state0)
                    solver.step(state0, state1, model.control(), None, 0.001)
                    velocities.append(state1.joint_qd.numpy())
                np.testing.assert_allclose(velocities[0], velocities[1], atol=1e-6)
                if joint_type == "free" and gear[0] != 0.0:
                    # World-frame X force at the body origin also produces COM torque.
                    self.assertGreater(velocities[0][0], 0.0)
                    self.assertGreater(velocities[0][5], 0.0)
                else:
                    # Native child-frame X torque acts about parent-frame Y after rotation.
                    angular_start = 3 if joint_type == "free" else 0
                    self.assertGreater(velocities[0][angular_start + 1], 0.0)
                    self.assertAlmostEqual(velocities[0][angular_start], 0.0, places=6)

    @requires(*MUJOCO_MODULES)
    def test_zero_feedback_gains(self):
        """Allow a damping-only position actuator and a disabled velocity actuator."""
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        _, joint = _add_revolute(builder, "hinge")
        target = mujoco.ActuatorTarget.joint(joint)
        mujoco.add_actuator_position(builder, target, kp=0.0, kv=2.0)
        mujoco.add_actuator_velocity(builder, target, kv=0.0)
        mujoco.add_actuator_position(builder, target, kp=0.0, dampratio=1.0)
        solver = newton.solvers.SolverMuJoCo(builder.finalize(), use_mujoco_cpu=True, disable_contacts=True)
        native = newton.solvers.SolverMuJoCo.import_mujoco()[0]
        data = native.MjData(solver.mj_model)
        data.qvel[:] = 0.5
        data.ctrl[:] = 1.0
        native.mj_forward(solver.mj_model, data)
        np.testing.assert_allclose(data.actuator_force, [-1.0, 0.0, 0.0])
        for gains in ({"kp": -1.0}, {"kv": -1.0}, {"dampratio": -1.0}):
            with self.subTest(gains=gains), self.assertRaisesRegex(ValueError, "nonnegative"):
                mujoco.add_actuator_position(builder, target, **gains)

    @requires(*MUJOCO_MODULES)
    def test_import_actuator_damping_and_armature(self):
        """Preserve scalar and vector passive properties on native MuJoCo."""
        for damping in ("3", "1 0 0"):
            with self.subTest(damping=damping):
                builder = newton.ModelBuilder()
                builder.add_mjcf(
                    f"""<mujoco><worldbody><body><joint name="hinge"/>
                  <geom type="sphere" size="0.1"/></body></worldbody>
                  <actuator><motor joint="hinge" damping="{damping}" armature="0.5"/></actuator></mujoco>""",
                    ctrl_direct=True,
                )
                solver = newton.solvers.SolverMuJoCo(builder.finalize(), use_mujoco_cpu=True, disable_contacts=True)
                np.testing.assert_array_equal(solver.mj_model.actuator_damping, float(damping.split()[0]))
                np.testing.assert_array_equal(solver.mj_model.actuator_armature, 0.5)

    def test_reject_actuator_targets_across_worlds(self):
        """Reject primary and secondary transmission targets from another world."""
        builder = newton.ModelBuilder()
        global_site = builder.add_site(-1)
        builder.begin_world()
        body0, joint0 = _add_revolute(builder, "world0")
        site0 = builder.add_site(body0)
        tendon0 = mujoco.add_tendon_fixed(builder, [(joint0, 1.0)])
        builder.end_world()
        builder.begin_world()
        body1, joint1 = _add_revolute(builder, "world1")
        site1 = builder.add_site(body1)
        targets = (
            mujoco.ActuatorTarget.joint(joint0),
            mujoco.ActuatorTarget.joint_dof(builder.joint_qd_start[joint0]),
            mujoco.ActuatorTarget.body(body0),
            mujoco.ActuatorTarget.tendon(tendon0),
            mujoco.ActuatorTarget.site(site0),
            mujoco.ActuatorTarget.site(site1, refsite=site0),
            mujoco.ActuatorTarget.slider_crank(site0, site1),
            mujoco.ActuatorTarget.slider_crank(site1, site0),
        )
        for target in targets:
            with self.subTest(target=target), self.assertRaisesRegex(ValueError, "belongs to world 0"):
                mujoco.add_actuator_motor(builder, target, cranklength=0.1)
        self.assertEqual(builder._custom_frequency_counts.get("mujoco:actuator", 0), 0)
        mujoco.add_actuator_motor(builder, mujoco.ActuatorTarget.joint(joint1))
        mujoco.add_actuator_motor(builder, mujoco.ActuatorTarget.site(site1, refsite=global_site))
        builder.end_world()

    def test_actuator_target_kinds(self):
        """Tag each actuator target factory with its enum kind."""
        kind = mujoco.ActuatorTarget.Kind
        self.assertEqual(mujoco.ActuatorTarget.joint(2, dof=1), mujoco.ActuatorTarget(kind.JOINT, 2, dof=1))
        self.assertEqual(mujoco.ActuatorTarget.joint_dof(3).kind, kind.JOINT_DOF)
        self.assertEqual(mujoco.ActuatorTarget.tendon(0).kind, kind.TENDON)
        self.assertEqual(mujoco.ActuatorTarget.site(4, refsite=5), mujoco.ActuatorTarget(kind.SITE, 4, 5))
        self.assertEqual(mujoco.ActuatorTarget.body(1).kind, kind.BODY)
        self.assertEqual(mujoco.ActuatorTarget.slider_crank(4, 5), mujoco.ActuatorTarget(kind.SLIDER_CRANK, 4, 5))

    def test_reject_malformed_actuator_ranges(self):
        """Require two-value ranges instead of silently padding them."""
        builder = newton.ModelBuilder()
        _, joint = _add_revolute(builder, "hinge")

        with self.assertRaisesRegex(ValueError, "ctrlrange requires exactly 2 values"):
            mujoco.add_actuator_motor(builder, target=mujoco.ActuatorTarget.joint(joint), ctrlrange=(1.0,))

    def test_remap_actuator_target_when_merging_builders(self):
        """Offset heterogeneous actuator targets during builder composition."""
        blueprint = newton.ModelBuilder()
        blueprint_body, blueprint_joint = _add_revolute(blueprint, "blueprint_hinge")
        blueprint_site0 = blueprint.add_site(blueprint_body, label="blueprint_site0")
        blueprint_site1 = blueprint.add_site(blueprint_body, label="blueprint_site1")
        blueprint_tendon = mujoco.add_tendon_fixed(blueprint, joints=[(blueprint_joint, 1.0)])
        mujoco.add_actuator_motor(blueprint, target=mujoco.ActuatorTarget.joint(blueprint_joint))
        mujoco.add_actuator_motor(blueprint, target=mujoco.ActuatorTarget.tendon(blueprint_tendon))
        mujoco.add_actuator_motor(
            blueprint, target=mujoco.ActuatorTarget.site(blueprint_site0, refsite=blueprint_site1)
        )
        mujoco.add_actuator_motor(blueprint, target=mujoco.ActuatorTarget.body(blueprint_body))
        mujoco.add_actuator_motor(
            blueprint,
            target=mujoco.ActuatorTarget.slider_crank(blueprint_site0, blueprint_site1),
            cranklength=0.1,
        )

        scene = newton.ModelBuilder()
        scene_body, scene_joint = _add_revolute(scene, "scene_hinge")
        scene.add_site(scene_body, label="scene_site")
        mujoco.add_tendon_fixed(scene, joints=[(scene_joint, 1.0)])
        scene.add_builder(blueprint)
        model = scene.finalize()

        np.testing.assert_array_equal(
            model.mujoco.actuator_trnid.numpy(),
            [[1, -1], [1, -1], [1, 2], [1, -1], [1, 2]],
        )

    @requires(*MUJOCO_MODULES)
    def test_remap_mjcf_actuator_targets_when_merging_builders(self):
        """Offset imported ctrl-direct actuator targets for each merged builder copy."""
        for actuator in (
            '<motor joint="hinge"/>',
            '<muscle joint="hinge" force="1" lengthrange="0.5 1.5"/>',
        ):
            with self.subTest(actuator=actuator):
                mjcf = f"""
                <mujoco>
                  <worldbody>
                    <body name="link">
                      <joint name="hinge" type="hinge" axis="0 0 1"/>
                      <geom type="sphere" size="0.1"/>
                    </body>
                  </worldbody>
                  <actuator>
                    {actuator}
                  </actuator>
                </mujoco>
                """
                robot = newton.ModelBuilder()
                robot.add_mjcf(mjcf, ctrl_direct=True)

                scene = newton.ModelBuilder()
                newton.solvers.SolverMuJoCo.register_custom_attributes(scene)
                scene.add_builder(robot)
                scene.add_builder(robot)
                model = scene.finalize()

                np.testing.assert_array_equal(model.mujoco.actuator_trnid.numpy()[:, 0], [0, 1])
                solver = newton.solvers.SolverMuJoCo(model, use_mujoco_cpu=True, disable_contacts=True)
                np.testing.assert_array_equal(solver.mj_model.actuator_trnid[:, 0], [0, 1])


class TestMuJoCoEntityAuthoring(unittest.TestCase):
    """Tests for non-actuator MuJoCo authoring helpers."""

    def test_add_contact_pair(self):
        """Create an explicit MuJoCo contact-pair row."""
        builder = newton.ModelBuilder()
        shape0 = builder.add_shape_box(body=-1, hx=0.1, hy=0.1, hz=0.1)
        shape1 = builder.add_shape_sphere(body=-1, radius=0.1)

        pair = mujoco.add_contact_pair(
            builder,
            geom1=shape0,
            geom2=shape1,
            condim=4,
            friction=(0.8, 0.7, 0.01, 0.02, 0.03),
            margin=0.01,
        )
        model = builder.finalize()

        self.assertEqual(pair, 0)
        np.testing.assert_array_equal(model.mujoco.pair_geom1.numpy(), [shape0])
        np.testing.assert_array_equal(model.mujoco.pair_geom2.numpy(), [shape1])
        np.testing.assert_array_equal(model.mujoco.pair_condim.numpy(), [4])
        np.testing.assert_allclose(model.mujoco.pair_friction.numpy(), [[0.8, 0.7, 0.01, 0.02, 0.03]])

    @requires(*MUJOCO_MODULES)
    def test_contact_pair_defaults_match_mujoco(self):
        """Keep both copies of the pair defaults equal to MuJoCo's."""
        reference = newton.solvers.SolverMuJoCo.import_mujoco()[0].MjSpec().add_pair()
        builder = newton.ModelBuilder()
        newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
        shape0 = builder.add_shape_box(body=-1, hx=0.1, hy=0.1, hz=0.1)
        shape1 = builder.add_shape_sphere(body=-1, radius=0.1)
        mujoco.add_contact_pair(builder, shape0, shape1)
        model = builder.finalize()

        for field in ("condim", "solref", "solreffriction", "solimp", "margin", "gap", "friction"):
            expected = getattr(reference, field)
            with self.subTest(field=field):
                registered = builder.custom_attributes[f"mujoco:pair_{field}"].default
                np.testing.assert_allclose(registered, expected, rtol=1e-6)
                np.testing.assert_allclose(getattr(model.mujoco, f"pair_{field}").numpy()[0], expected, rtol=1e-6)

    def test_reject_contact_pair_across_worlds(self):
        """Reject contact pairs whose shapes belong to another world."""
        builder = newton.ModelBuilder()
        builder.begin_world()
        shape0 = builder.add_shape_sphere(body=-1, radius=0.1)
        builder.end_world()
        builder.begin_world()
        shape1 = builder.add_shape_sphere(body=-1, radius=0.1)

        with self.assertRaisesRegex(ValueError, "belongs to world 0"):
            mujoco.add_contact_pair(builder, shape0, shape1)
        builder.end_world()

    def test_add_fixed_tendon_and_tendon_actuator(self):
        """Create a fixed tendon and target it with an actuator."""
        builder = newton.ModelBuilder()
        _, joint0 = _add_revolute(builder, "hinge0")
        _, joint1 = _add_revolute(builder, "hinge1")

        tendon = mujoco.add_tendon_fixed(
            builder,
            joints=[(joint0, 1.0), (joint1, -0.5)],
            label="coupling",
            stiffness=20.0,
        )
        mujoco.add_actuator_motor(builder, target=mujoco.ActuatorTarget.tendon(tendon), gear=(2.0,))
        model = builder.finalize()

        self.assertEqual(tendon, 0)
        np.testing.assert_array_equal(model.mujoco.tendon_joint_adr.numpy(), [0])
        np.testing.assert_array_equal(model.mujoco.tendon_joint_num.numpy(), [2])
        np.testing.assert_array_equal(model.mujoco.tendon_joint.numpy(), [joint0, joint1])
        np.testing.assert_allclose(model.mujoco.tendon_coef.numpy(), [1.0, -0.5])
        np.testing.assert_array_equal(
            model.mujoco.actuator_trntype.numpy(),
            [int(newton.solvers.SolverMuJoCo.TrnType.TENDON)],
        )
        np.testing.assert_array_equal(model.mujoco.actuator_trnid.numpy(), [[tendon, -1]])

    @requires(*MUJOCO_MODULES)
    def test_add_spatial_tendon(self):
        """Compile complete spatial tendon branches with a wrapping geom and pulley."""
        builder = newton.ModelBuilder()
        body, _ = _add_revolute(builder, "hinge")
        site0 = builder.add_site(body, xform=wp.transform(wp.vec3(-0.2, 0.0, 0.0), wp.quat_identity()))
        site1 = builder.add_site(body, xform=wp.transform(wp.vec3(0.2, 0.0, 0.0), wp.quat_identity()))
        sidesite = builder.add_site(body, xform=wp.transform(wp.vec3(0.0, 0.2, 0.0), wp.quat_identity()))
        geom = builder.add_shape_sphere(body, radius=0.1, label="wrap_geom")
        tendon = mujoco.add_tendon_spatial(
            builder,
            path=[
                mujoco.TendonWrapSite(site0),
                mujoco.TendonWrapGeom(geom, sidesite=sidesite),
                mujoco.TendonWrapSite(site1),
                mujoco.TendonWrapPulley(2.0),
                mujoco.TendonWrapSite(site0),
                mujoco.TendonWrapSite(site1),
            ],
            label="spatial",
        )
        model = builder.finalize()
        self.assertEqual(tendon, 0)
        np.testing.assert_array_equal(model.mujoco.tendon_wrap_shape.numpy(), [site0, geom, site1, -1, site0, site1])
        native = newton.solvers.SolverMuJoCo.import_mujoco()[0]
        for use_mujoco_cpu in (True, False):
            with self.subTest(use_mujoco_cpu=use_mujoco_cpu):
                solver = newton.solvers.SolverMuJoCo(model, use_mujoco_cpu=use_mujoco_cpu, disable_contacts=True)
                self.assertEqual(solver.mj_model.ntendon, 1)
                np.testing.assert_array_equal(solver.mj_model.tendon_num, [6])
                np.testing.assert_array_equal(
                    solver.mj_model.wrap_type,
                    [
                        native.mjtWrap.mjWRAP_SITE,
                        native.mjtWrap.mjWRAP_SPHERE,
                        native.mjtWrap.mjWRAP_SITE,
                        native.mjtWrap.mjWRAP_PULLEY,
                        native.mjtWrap.mjWRAP_SITE,
                        native.mjtWrap.mjWRAP_SITE,
                    ],
                )
                self.assertAlmostEqual(solver.mj_model.wrap_prm[3], 2.0)
                self.assertGreater(solver.mj_data.ten_length[0], 0.0)

    def test_reject_fixed_tendon_across_worlds(self):
        """Reject foreign joints before appending any tendon or child rows."""
        builder = newton.ModelBuilder()
        _, global_joint = _add_revolute(builder, "global")
        builder.begin_world()
        _, joint0 = _add_revolute(builder, "world0")
        builder.end_world()
        builder.begin_world()
        _, joint1 = _add_revolute(builder, "world1")

        with self.assertRaisesRegex(ValueError, "belongs to world 0"):
            mujoco.add_tendon_fixed(builder, [(joint1, 1.0), (joint0, -1.0)])
        self.assertEqual(builder._custom_frequency_counts.get("mujoco:tendon", 0), 0)
        self.assertEqual(builder._custom_frequency_counts.get("mujoco:tendon_joint", 0), 0)

        tendon = mujoco.add_tendon_fixed(builder, [(joint1, 1.0), (global_joint, -1.0)])
        self.assertEqual(tendon, 0)
        self.assertEqual(builder.custom_attributes["mujoco:tendon_joint"].values, [joint1, global_joint])
        builder.end_world()
        with self.assertRaisesRegex(ValueError, "belongs to world 1"):
            mujoco.add_tendon_fixed(builder, [(joint1, 1.0)])

    def test_reject_spatial_tendon_across_worlds(self):
        """Check every site, geom, and sidesite while allowing global shapes."""
        builder = newton.ModelBuilder()
        global_site = builder.add_site(-1)
        global_geom = builder.add_shape_sphere(-1, radius=0.1)
        builder.begin_world()
        site0 = builder.add_site(-1)
        geom0 = builder.add_shape_sphere(-1, radius=0.1)
        builder.end_world()
        builder.begin_world()
        site1 = builder.add_site(-1)
        geom1 = builder.add_shape_sphere(-1, radius=0.1)

        entries = (
            mujoco.TendonWrapSite(site0),
            mujoco.TendonWrapGeom(geom0),
            mujoco.TendonWrapGeom(geom1, sidesite=site0),
        )
        for entry in entries:
            with self.subTest(entry=entry), self.assertRaisesRegex(ValueError, "belongs to world 0"):
                mujoco.add_tendon_spatial(builder, [mujoco.TendonWrapSite(site1), entry])
        self.assertEqual(builder._custom_frequency_counts.get("mujoco:tendon", 0), 0)
        self.assertEqual(builder._custom_frequency_counts.get("mujoco:tendon_wrap", 0), 0)

        tendon = mujoco.add_tendon_spatial(
            builder,
            [
                mujoco.TendonWrapSite(site1),
                mujoco.TendonWrapGeom(geom1, sidesite=global_site),
                mujoco.TendonWrapSite(global_site),
                mujoco.TendonWrapGeom(global_geom, sidesite=site1),
                mujoco.TendonWrapSite(site1),
            ],
        )
        self.assertEqual(tendon, 0)
        self.assertEqual(builder._custom_frequency_counts["mujoco:tendon_wrap"], 5)
        builder.end_world()
        with self.assertRaisesRegex(ValueError, "belongs to world 1"):
            mujoco.add_tendon_spatial(builder, [mujoco.TendonWrapSite(site1)])

    def test_reject_unsupported_fixed_tendon_joints(self):
        """Require a scalar joint with a single MuJoCo joint mapping."""
        for joint_type in ("d6", "fixed", "ball", "free"):
            with self.subTest(joint_type=joint_type):
                builder = newton.ModelBuilder()
                body = builder.add_link(mass=1.0)
                kwargs = (
                    {"linear_axes": [newton.ModelBuilder.JointDofConfig(axis=wp.vec3(1.0, 0.0, 0.0))]}
                    if joint_type == "d6"
                    else {}
                )
                joint = getattr(builder, f"add_joint_{joint_type}")(parent=-1, child=body, **kwargs)
                builder.add_articulation([joint])
                with self.assertRaisesRegex(ValueError, "fixed tendon"):
                    mujoco.add_tendon_fixed(builder, [(joint, 1.0)])
                self.assertEqual(builder._custom_frequency_counts.get("mujoco:tendon", 0), 0)
                self.assertEqual(builder._custom_frequency_counts.get("mujoco:tendon_joint", 0), 0)

    @requires(*MUJOCO_MODULES)
    def test_weld_default_preserves_initial_relative_pose(self):
        """An omitted weld pose preserves the offset; explicit identity removes it."""
        for use_mujoco_cpu in (True, False):
            for relpose, expected_offset in ((None, 0.5), (wp.transform_identity(), 0.0)):
                with self.subTest(use_mujoco_cpu=use_mujoco_cpu, relpose=relpose):
                    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
                    bodies = [
                        builder.add_body(
                            xform=wp.transform(wp.vec3(x, 0.0, 0.0), wp.quat_identity()),
                            mass=1.0,
                            inertia=wp.mat33(np.eye(3)),
                        )
                        for x in (0.0, 0.5)
                    ]
                    mujoco.add_equality_weld(builder, *bodies, relpose=relpose)
                    model = builder.finalize()
                    solver = newton.solvers.SolverMuJoCo(model, use_mujoco_cpu=use_mujoco_cpu, disable_contacts=True)
                    solver.notify_model_changed(newton.ModelFlags.CONSTRAINT_PROPERTIES)
                    state0, state1 = model.state(), model.state()
                    control = model.control()
                    for _ in range(200):
                        solver.step(state0, state1, control, None, 0.002)
                        state0, state1 = state1, state0
                    positions = state0.body_q.numpy()[:, :3]
                    np.testing.assert_allclose(positions[1] - positions[0], [expected_offset, 0.0, 0.0], atol=1e-5)

    @requires(*MUJOCO_MODULES)
    def test_weld_runtime_relpose_overrides_inferred_pose(self):
        """An explicit relpose set at runtime survives MuJoCo's constant refresh."""
        for use_mujoco_cpu in (True, False):
            with self.subTest(use_mujoco_cpu=use_mujoco_cpu):
                builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
                bodies = [
                    builder.add_body(
                        xform=wp.transform(wp.vec3(x, 0.0, 0.0), wp.quat_identity()),
                        mass=1.0,
                        inertia=wp.mat33(np.eye(3)),
                    )
                    for x in (0.0, 0.5)
                ]
                weld = mujoco.add_equality_weld(builder, *bodies)
                model = builder.finalize()
                solver = newton.solvers.SolverMuJoCo(model, use_mujoco_cpu=use_mujoco_cpu, disable_contacts=True)

                relpose = model.mujoco.equality_constraint_relpose.numpy()
                relpose[weld] = wp.transform_identity()
                model.mujoco.equality_constraint_relpose.assign(relpose)
                solver.notify_model_changed(
                    newton.ModelFlags.CONSTRAINT_PROPERTIES | newton.ModelFlags.BODY_INERTIAL_PROPERTIES
                )
                solver.notify_model_changed(newton.ModelFlags.BODY_INERTIAL_PROPERTIES)

                state0, state1 = model.state(), model.state()
                control = model.control()
                for _ in range(200):
                    solver.step(state0, state1, control, None, 0.002)
                    state0, state1 = state1, state0
                positions = state0.body_q.numpy()[:, :3]
                np.testing.assert_allclose(positions[1] - positions[0], [0.0, 0.0, 0.0], atol=1e-5)

    @requires(*MUJOCO_MODULES)
    def test_weld_relpose_inference_per_world(self):
        """Each world infers or keeps its weld pose according to its own authored relpose."""
        blueprint = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        bodies = [
            blueprint.add_body(
                xform=wp.transform(wp.vec3(x, 0.0, 0.0), wp.quat_identity()),
                mass=1.0,
                inertia=wp.mat33(np.eye(3)),
            )
            for x in (0.0, 0.5)
        ]
        mujoco.add_equality_weld(blueprint, *bodies)
        for explicit_world in (0, 1):
            with self.subTest(explicit_world=explicit_world):
                builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
                builder.replicate(blueprint, 2)
                model = builder.finalize()
                relpose = model.mujoco.equality_constraint_relpose.numpy()
                relpose[explicit_world] = wp.transform_identity()
                model.mujoco.equality_constraint_relpose.assign(relpose)
                solver = newton.solvers.SolverMuJoCo(
                    model, use_mujoco_cpu=False, disable_contacts=True, kinematic_switchable_roots=False
                )

                eq_data = solver.mjw_model.eq_data.numpy()[:, 0]
                offsets = np.linalg.norm(eq_data[:, 3:6], axis=1)
                expected = [0.0, 0.5] if explicit_world == 0 else [0.5, 0.0]
                np.testing.assert_allclose(offsets, expected, atol=1e-6)
                np.testing.assert_array_equal(eq_data[:, 11], 0.0)

    def test_add_equality_helpers(self):
        """Create typed MuJoCo equality-constraint rows."""
        builder = newton.ModelBuilder()
        body0, joint0 = _add_revolute(builder, "hinge0")
        body1, joint1 = _add_revolute(builder, "hinge1")

        connect = mujoco.add_equality_connect(builder, body0, body1, anchor=(0.1, 0.2, 0.3))
        weld = mujoco.add_equality_weld(builder, body0, body1, torquescale=2.0)
        joint = mujoco.add_equality_joint(builder, joint0, joint1, polycoef=(1.0, 2.0))
        model = builder.finalize()

        self.assertEqual((connect, weld, joint), (0, 1, 2))
        np.testing.assert_array_equal(
            model.mujoco.equality_constraint_type.numpy(),
            [
                int(newton.solvers.SolverMuJoCo.EqType.CONNECT),
                int(newton.solvers.SolverMuJoCo.EqType.WELD),
                int(newton.solvers.SolverMuJoCo.EqType.JOINT),
            ],
        )
        np.testing.assert_allclose(model.mujoco.equality_constraint_anchor.numpy()[0], [0.1, 0.2, 0.3])
        np.testing.assert_allclose(model.mujoco.equality_constraint_polycoef.numpy()[2], [1.0, 2.0, 0.0, 0.0, 0.0])

    @requires(*MUJOCO_MODULES)
    def test_add_equality_tendon(self):
        """Remap tendon equalities per world and propagate runtime polycoef updates."""
        blueprint = newton.ModelBuilder()
        tendons = [
            mujoco.add_tendon_fixed(blueprint, [(_add_revolute(blueprint, f"hinge{i}")[1], 1.0)]) for i in range(2)
        ]
        mujoco.add_equality_tendon(blueprint, *tendons, polycoef=(0.0, 0.5))
        builder = newton.ModelBuilder()
        builder.replicate(blueprint, 2)
        model = builder.finalize()
        np.testing.assert_array_equal(model.mujoco.equality_constraint_tendon1.numpy(), [0, 2])
        np.testing.assert_array_equal(model.mujoco.equality_constraint_tendon2.numpy(), [1, 3])

        solver = newton.solvers.SolverMuJoCo(
            model, use_mujoco_cpu=False, disable_contacts=True, kinematic_switchable_roots=False
        )
        native = newton.solvers.SolverMuJoCo.import_mujoco()[0]
        np.testing.assert_array_equal(solver.mj_model.eq_type, [native.mjtEq.mjEQ_TENDON])
        np.testing.assert_array_equal(solver.mj_model.eq_obj1id, [0])
        np.testing.assert_array_equal(solver.mj_model.eq_obj2id, [1])

        polycoef = np.array([[0.1, 2.0, 0.0, 0.0, 0.0], [0.2, 3.0, 0.0, 0.0, 0.0]], dtype=np.float32)
        model.mujoco.equality_constraint_polycoef.assign(polycoef)
        solver.notify_model_changed(newton.ModelFlags.CONSTRAINT_PROPERTIES)
        np.testing.assert_allclose(solver.mjw_model.eq_data.numpy()[:, 0, :5], polycoef)

    @requires(*MUJOCO_MODULES)
    def test_reject_heterogeneous_tendon_equality_targets(self):
        """Reject separate worlds whose tendon equalities target different world-relative tendons."""
        for swap_world1, error in ((False, None), (True, "tendon1 mismatch at position 0")):
            builder = newton.ModelBuilder()
            for world in range(2):
                builder.begin_world()
                tendons = [
                    mujoco.add_tendon_fixed(builder, [(_add_revolute(builder, f"w{world}_hinge{i}")[1], 1.0)])
                    for i in range(2)
                ]
                mujoco.add_equality_tendon(builder, *(tendons[::-1] if swap_world1 and world == 1 else tendons))
                builder.end_world()
            model = builder.finalize()
            with self.subTest(swap_world1=swap_world1):
                if error is None:
                    newton.solvers.SolverMuJoCo(model, disable_contacts=True)
                else:
                    with self.assertRaisesRegex(ValueError, error):
                        newton.solvers.SolverMuJoCo(model, disable_contacts=True)

    def test_reject_invalid_tendon_equalities(self):
        """Validate tendon operands before appending rows, preserving global references."""
        builder = newton.ModelBuilder()
        _, global_joint = _add_revolute(builder, "global")
        global_tendon = mujoco.add_tendon_fixed(builder, [(global_joint, 1.0)])
        builder.begin_world()
        _, joint0 = _add_revolute(builder, "world0")
        tendon0 = mujoco.add_tendon_fixed(builder, [(joint0, 1.0)])
        builder.end_world()
        builder.begin_world()
        _, joint1 = _add_revolute(builder, "world1")
        tendon1 = mujoco.add_tendon_fixed(builder, [(joint1, 1.0)])

        for operands, error in (
            ((tendon1, tendon0), "belongs to world 0"),
            ((tendon0,), "belongs to world 0"),
            ((tendon1, 5), "outside"),
            ((-1,), "outside"),
            ((tendon1, tendon1), "two distinct tendons"),
        ):
            with self.subTest(operands=operands), self.assertRaisesRegex((ValueError, IndexError), error):
                mujoco.add_equality_tendon(builder, *operands)
        self.assertEqual(builder._custom_frequency_counts.get("mujoco:equality_constraint", 0), 0)

        self.assertEqual(mujoco.add_equality_tendon(builder, tendon1, global_tendon), 0)
        self.assertEqual(mujoco.add_equality_tendon(builder, tendon1), 1)
        builder.end_world()

    def test_reject_equalities_across_worlds(self):
        """Validate both equality operands before appending rows, preserving global references."""
        builder = newton.ModelBuilder()
        global_body, global_joint = _add_revolute(builder, "global")
        builder.begin_world()
        body0, joint0 = _add_revolute(builder, "world0")
        builder.end_world()
        builder.begin_world()
        body1, joint1 = _add_revolute(builder, "world1")
        for helper, foreign, local, global_index in (
            (mujoco.add_equality_connect, body0, body1, global_body),
            (mujoco.add_equality_weld, body0, body1, global_body),
            (mujoco.add_equality_joint, joint0, joint1, global_joint),
        ):
            before = builder._custom_frequency_counts.get("mujoco:equality_constraint", 0)
            for operands in ((foreign, local), (local, foreign)):
                with self.subTest(helper=helper.__name__, operands=operands):
                    with self.assertRaisesRegex(ValueError, "belongs to world 0"):
                        helper(builder, *operands)
                    self.assertEqual(builder._custom_frequency_counts.get("mujoco:equality_constraint", 0), before)
            helper(builder, local, global_index)
        mujoco.add_equality_connect(builder, body1)
        mujoco.add_equality_weld(builder, body1)
        builder.end_world()

    def test_reject_invalid_equality_custom_attributes(self):
        """Reject managed overrides and invalid extras without leaving partial rows."""
        for helper in (mujoco.add_equality_connect, mujoco.add_equality_weld, mujoco.add_equality_joint):
            builder = newton.ModelBuilder()
            body0, joint0 = _add_revolute(builder, "first")
            body1, joint1 = _add_revolute(builder, "second")
            builder.add_custom_attribute(
                newton.ModelBuilder.CustomAttribute(
                    name="body_value",
                    namespace="test",
                    frequency=newton.Model.AttributeFrequency.BODY,
                    dtype=float,
                )
            )
            operands = (joint0, joint1) if helper is mujoco.add_equality_joint else (body0, body1)
            for extras, error in (
                ({"mujoco:equality_constraint_world": 1}, ValueError),
                ({"test:missing": 1}, AttributeError),
                ({"test:body_value": 1}, ValueError),
            ):
                with self.subTest(helper=helper.__name__, extras=extras):
                    with self.assertRaises(error):
                        helper(builder, *operands, custom_attributes=extras)
                    self.assertEqual(builder._custom_frequency_counts.get("mujoco:equality_constraint", 0), 0)

    @requires(*MUJOCO_MODULES)
    def test_copy_world_equality_frames(self):
        """Place world-side equality frames through ordinary and bulk builder copies."""
        blueprint = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        pose = wp.transform((1.0, 0.0, 0.0), wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), 0.3))
        body = blueprint.add_body(xform=pose, mass=1.0, inertia=wp.mat33(np.eye(3)))
        anchor = wp.vec3(0.2, -0.1, 0.4)
        mujoco.add_equality_connect(blueprint, -1, body, anchor=anchor)
        mujoco.add_equality_connect(blueprint, body, anchor=anchor)
        mujoco.add_equality_weld(blueprint, body, relpose=wp.transform_inverse(pose))
        mujoco.add_equality_weld(blueprint, -1, body, relpose=pose)
        mujoco.add_equality_weld(blueprint, body)
        mujoco.add_equality_weld(blueprint, -1, body)
        placement = wp.transform((2.0, 3.0, 4.0), wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 0.5))
        placements = (placement, wp.transform_identity(), wp.transform_inverse(placement))
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        builder.add_world(blueprint, xform=placements[0])
        builder.replicate(blueprint, 2, xforms=placements[1:])
        model = builder.finalize()
        anchors = model.mujoco.equality_constraint_anchor.numpy().reshape(3, 6, 3)
        relposes = model.mujoco.equality_constraint_relpose.numpy().reshape(3, 6, 7)
        for world, xform in enumerate(placements):
            with self.subTest(world=world):
                np.testing.assert_allclose(anchors[world, 0], wp.transform_point(xform, anchor), atol=1e-6)
                np.testing.assert_allclose(anchors[world, 1], anchor, atol=1e-6)
                np.testing.assert_allclose(anchors[world, [2, 4]], np.tile(xform.p, (2, 1)), atol=1e-6)
                held_pose = xform * pose * wp.transform(*relposes[world, 2])
                np.testing.assert_allclose(held_pose, wp.transform(anchors[world, 2], wp.quat_identity()), atol=1e-6)
                np.testing.assert_allclose(relposes[world, 3], xform * pose, atol=1e-6)
                np.testing.assert_array_equal(relposes[world, 4:, 3:], np.zeros((2, 4)))
        solver = newton.solvers.SolverMuJoCo(model, disable_contacts=True, kinematic_switchable_roots=False)
        state, output = model.state(), model.state()
        solver.step(state, output, model.control(), None, 0.01)
        np.testing.assert_allclose(output.body_q.numpy(), model.body_q.numpy(), atol=1e-6)

    def test_copy_world_equality_defaults(self):
        """Place sparse equality rows with omitted or partially authored frames."""
        placement = wp.transform((2.0, 3.0, 4.0), wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 0.5))
        for explicit_anchor in (False, True):
            with self.subTest(explicit_anchor=explicit_anchor):
                blueprint = newton.ModelBuilder()
                body = blueprint.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)))
                row = {"mujoco:equality_constraint_body2": body}
                anchor = wp.vec3()
                if explicit_anchor:
                    # Any value finalize() accepts as a vector, not only Warp ones.
                    row["mujoco:equality_constraint_anchor"] = array.array("f", (0.2, -0.1, 0.4))
                    anchor = wp.vec3(*row["mujoco:equality_constraint_anchor"])
                blueprint.add_custom_values(**row)
                blueprint.add_custom_values(
                    **{
                        "mujoco:equality_constraint_type": newton.solvers.SolverMuJoCo.EqType.WELD,
                        "mujoco:equality_constraint_body1": body,
                        "mujoco:equality_constraint_body2": None,
                    }
                )
                builder = newton.ModelBuilder()
                builder.add_world(blueprint)
                builder.replicate(blueprint, 3, xforms=[placement, placement, wp.transform_identity()])
                anchors = builder.custom_attributes["mujoco:equality_constraint_anchor"].values
                placed = np.tile((wp.transform_point(placement, anchor), placement.p), (2, 1))
                np.testing.assert_allclose(anchors[2:6], placed, atol=1e-6)
                relposes = builder.custom_attributes["mujoco:equality_constraint_relpose"].values
                np.testing.assert_allclose(
                    [pose.q for pose in relposes[3:6:2]], np.tile(wp.quat_inverse(placement.q), (2, 1)), atol=1e-6
                )
                # Later rows may leave frames the placed copies filled to their defaults, also in a copy of the builder.
                builder.add_world(blueprint)
                builder.add_custom_values(**row)
                outer = newton.ModelBuilder()
                outer.add_builder(builder)
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    outer.finalize(device="cpu")
                warned = " ".join(str(warning.message) for warning in caught)
                self.assertNotIn("equality_constraint_relpose", warned)
                if not explicit_anchor:
                    self.assertNotIn("equality_constraint_anchor", warned)

    @requires(*MUJOCO_MODULES)
    def test_weld_preserves_each_world_initial_pose(self):
        """Infer weld-to-world poses per copy and preserve them across notifications."""
        blueprint = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        body = blueprint.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)))
        mujoco.add_equality_weld(blueprint, body)
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        builder.add_world(blueprint)
        builder.add_world(blueprint, xform=wp.transform(wp.vec3(2.0, 0.0, 1.0), wp.quat_identity()))
        model = builder.finalize()
        solver = newton.solvers.SolverMuJoCo(model, use_mujoco_cpu=False, disable_contacts=True)
        initial = solver.mjw_model.eq_data.numpy().copy()
        solver.notify_model_changed(newton.ModelFlags.CONSTRAINT_PROPERTIES)
        solver.notify_model_changed(newton.ModelFlags.ACTUATOR_PROPERTIES)
        np.testing.assert_allclose(solver.mjw_model.eq_data.numpy(), initial)
        state0, state1 = model.state(), model.state()
        for _ in range(100):
            solver.step(state0, state1, model.control(), None, 0.005)
            state0, state1 = state1, state0
        np.testing.assert_allclose(state0.body_q.numpy(), model.body_q.numpy(), atol=1e-5)

    def test_reject_contact_pair_sites(self):
        """Reject sites instead of silently dropping the pair during solver construction."""
        builder = newton.ModelBuilder()
        site = builder.add_site(-1)
        shape = builder.add_shape_sphere(-1, radius=0.1)
        for shapes in ((site, shape), (shape, site)):
            with self.subTest(shapes=shapes), self.assertRaisesRegex(ValueError, "site"):
                mujoco.add_contact_pair(builder, *shapes)
        self.assertEqual(builder._custom_frequency_counts.get("mujoco:pair", 0), 0)

    def test_reject_self_referencing_equalities(self):
        """Reject equality constraints whose two operands are identical."""
        builder = newton.ModelBuilder()
        body, joint = _add_revolute(builder, "hinge")

        with self.assertRaisesRegex(ValueError, "two distinct bodies"):
            mujoco.add_equality_connect(builder, body, body)
        with self.assertRaisesRegex(ValueError, "two distinct bodies"):
            mujoco.add_equality_weld(builder, body, body)
        with self.assertRaisesRegex(ValueError, "two distinct joints"):
            mujoco.add_equality_joint(builder, joint, joint)

    @requires(*MUJOCO_MODULES)
    def test_exported_actuator_equality_names_and_site_mapping(self):
        """Export actuator/equality labels as MuJoCo names and expose mjc_site_to_newton_shape."""
        blueprint = newton.ModelBuilder()
        body0, joint0 = _add_revolute(blueprint, "hinge0")
        body1, joint1 = _add_revolute(blueprint, "hinge1")
        site0 = blueprint.add_site(body0, label="tip-0")
        site1 = blueprint.add_site(body1, label="tip-1")
        tendon = mujoco.add_tendon_spatial(
            blueprint,
            [mujoco.TendonWrapSite(site0), mujoco.TendonWrapSite(site1)],
            label="spatial-tendon",
        )
        muscle_prm = (0.75, 1.05, -1.0, 200.0, 0.5, 1.6, 1.5, 1.3, 1.2, 0.0)
        mujoco.add_actuator_general(
            blueprint,
            mujoco.ActuatorTarget.tendon(tendon),
            dyntype="muscle",
            gaintype="muscle",
            biastype="muscle",
            dynprm=(0.01, 0.04),
            gainprm=muscle_prm,
            biasprm=muscle_prm,
            custom_attributes={"mujoco:actuator_lengthrange": wp.vec2(0.05, 0.25)},
            label="flexor-muscle",
        )
        mujoco.add_actuator_motor(blueprint, mujoco.ActuatorTarget.joint(joint0), gear=(2.0,), label="flexor-muscle")
        mujoco.add_actuator_motor(blueprint, mujoco.ActuatorTarget.joint(joint1), gear=(1.0,))
        mujoco.add_equality_joint(blueprint, joint0, joint1, polycoef=(0.0, 1.0), label="couple-hinges")
        mujoco.add_equality_connect(blueprint, body0, body1, anchor=(0.0, 0.0, 0.0), label="couple-hinges")

        builder = newton.ModelBuilder()
        builder.replicate(blueprint, 2)
        model = builder.finalize(device="cpu")

        solver = newton.solvers.SolverMuJoCo(
            model,
            use_mujoco_cpu=False,
            separate_worlds=True,
            disable_contacts=True,
            kinematic_switchable_roots=False,
        )
        mj_model = solver.mj_model

        actuator_names = [mj_model.actuator(i).name for i in range(mj_model.nu)]
        self.assertEqual(actuator_names, ["flexor-muscle", "flexor-muscle_1", ""])

        equality_names = [mj_model.equality(i).name for i in range(mj_model.neq)]
        self.assertEqual(equality_names, ["couple-hinges", "couple-hinges_1"])

        self.assertIsNotNone(solver.mjc_site_to_newton_shape)
        self.assertEqual(solver.mjc_site_to_newton_shape.shape, (2, 2))
        shapes_per_world = model.shape_count // 2
        np.testing.assert_array_equal(
            solver.mjc_site_to_newton_shape.numpy(),
            [[site0, site1], [site0 + shapes_per_world, site1 + shapes_per_world]],
        )
        self.assertIsNotNone(solver.mjc_tendon_to_newton_tendon)
        np.testing.assert_array_equal(solver.mjc_tendon_to_newton_tendon.numpy(), [[0], [1]])

        # MJCF <position>/<velocity> rows routed through JOINT_TARGET (including 3-axis ball joints)
        # also export their authored labels with unique names.
        jt_mjcf = """<mujoco model="jt_names">
            <worldbody>
                <body name="link">
                    <joint name="hinge" type="hinge" axis="0 1 0"/>
                    <geom type="sphere" size="0.1"/>
                    <body name="tip" pos="0 0 0.2">
                        <joint name="ball" type="ball"/>
                        <geom type="sphere" size="0.05"/>
                    </body>
                </body>
            </worldbody>
            <actuator>
                <position name="hinge-pos" joint="hinge" kp="50"/>
                <velocity name="hinge-vel" joint="hinge" kv="5"/>
                <position name="ball-pos" joint="ball" kp="20"/>
                <motor name="hinge-pos" joint="hinge" gear="1"/>
            </actuator>
        </mujoco>"""
        jt_builder = newton.ModelBuilder()
        jt_builder.add_mjcf(jt_mjcf)
        jt_solver = newton.solvers.SolverMuJoCo(
            jt_builder.finalize(device="cpu"),
            use_mujoco_cpu=True,
            disable_contacts=True,
            kinematic_switchable_roots=False,
        )
        jt_mj = jt_solver.mj_model
        self.assertEqual(
            [jt_mj.actuator(i).name for i in range(jt_mj.nu)],
            ["hinge-pos", "hinge-vel", "ball-pos", "ball-pos_1", "ball-pos_2", "hinge-pos_1"],
        )


if __name__ == "__main__":
    unittest.main()
