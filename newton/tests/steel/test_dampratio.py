# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""SolverSteel resolves imported MJCF ``dampratio`` drives like MuJoCo's compiler."""

import os
import tempfile
import unittest

import numpy as np

import newton
from newton.solvers import SolverSteel
from newton.tests.unittest_utils import MUJOCO_MODULES, add_function_test, get_test_devices, requires

_FLOATING = """<mujoco><worldbody><body name="base" pos="0 0 1"><freejoint/>
<geom type="box" size="0.1 0.1 0.1" mass="1"/>
<body name="child" pos="0 0 0.5"><joint name="j1" type="hinge" axis="0 1 0" armature="0.01"/>
<geom type="box" size="0.05 0.3 0.05" pos="0.2 0 0" mass="0.5"/></body></body></worldbody>
<actuator><position joint="j1" kp="100" dampratio="0.7"/></actuator></mujoco>"""

_CHAIN = """<mujoco><worldbody><body name="a" pos="0 0 1">
<joint name="j1" type="hinge" axis="0 1 0" armature="0.02"/>
<geom type="capsule" fromto="0 0 0 0.4 0 0" size="0.03" mass="1"/>
<body name="b" pos="0.4 0 0"><joint name="j2" type="hinge" axis="0 1 0" ref="0.3"/>
<geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.03" mass="0.6"/></body></body></worldbody>
<actuator><position joint="j1" kp="80" dampratio="1"/><position joint="j2" kp="30" dampratio="0.5" gear="2"/>
</actuator></mujoco>"""


_COMBINED = """<mujoco><worldbody><body name="a" pos="0 0 1">
<joint name="jx" type="hinge" axis="1 0 0"/><joint name="jy" type="hinge" axis="0 1 0" armature="0.05"/>
<geom type="box" size="0.3 0.1 0.05" pos="0.1 0 0" mass="1"/></body></worldbody>
<actuator><position joint="jx" kp="40" dampratio="1"/><position joint="jy" kp="20" dampratio="0.3"/>
</actuator></mujoco>"""


def _native_kv(xml: str) -> np.ndarray:
    import mujoco

    return -mujoco.MjModel.from_xml_string(xml).actuator_biasprm[:, 2]


def _model(xml: str, device, worlds: int = 1) -> newton.Model:
    robot = newton.ModelBuilder()
    robot.add_mjcf(xml)
    builder = newton.ModelBuilder()
    builder.replicate(robot, worlds)
    return builder.finalize(device=device)


def test_floating_base_matches_native_compile(test, device):
    """Resolve a floating base drive to the gain MuJoCo's compiler gives, and consume its placeholder."""
    model = _model(_FLOATING, device)
    SolverSteel(model)
    kd = model.joint_target_kd.numpy()
    np.testing.assert_allclose(kd[-1], _native_kv(_FLOATING)[0], rtol=1e-5)
    np.testing.assert_allclose(kd[:6], 0.0)
    # The placeholder is consumed, so a later solver keeps the gain.
    np.testing.assert_allclose(model.mujoco.actuator_biasprm.numpy()[0, 2], -kd[-1], rtol=1e-6)


def test_coupled_chain_with_gear_matches_native_compile_in_every_world(test, device):
    """Resolve a geared coupled chain to MuJoCo's gains in every world."""
    model = _model(_CHAIN, device, worlds=2)
    SolverSteel(model)
    # Gear 2 folds into the joint drive as gear**2 times the actuator's gains.
    expected = _native_kv(_CHAIN) * np.array([1.0, 4.0])
    np.testing.assert_allclose(model.joint_target_kd.numpy().reshape(2, 2), [expected, expected], rtol=1e-5)


def test_actuator_armature_in_coupled_chain(test, device):
    """Include armature from geared joint transmissions before inverting the coupled mass matrix."""
    for actuator in (
        '<position joint="j2" kp="30" kv="5" gear="2" armature="1"/>',
        '<motor joint="j2" gear="-2" armature="1"/>',
    ):
        with test.subTest(actuator=actuator):
            xml = _CHAIN.replace('<position joint="j2" kp="30" dampratio="0.5" gear="2"/>', actuator)
            model = _model(xml, device, worlds=2)
            SolverSteel(model)
            np.testing.assert_allclose(model.joint_target_kd.numpy()[::2], _native_kv(xml)[0], rtol=1e-5)


def test_actuator_armature_in_motion(test, device):
    """Use the same reflected inertia in the drive gain and the implicit velocity solve."""
    for drive in (
        '<position joint="j" kp="100" dampratio="1" armature="3"/>',
        '<position joint="j" kp="25" kv="10" gear="-2" armature="0.75"/>',
        '<position joint="j" kp="100" kv="40"/><motor joint="j" gear="-2" armature="0.75"/>',
    ):
        with test.subTest(drive=drive):
            xml = f"""<mujoco><worldbody><body name="slider"><joint name="j" type="slide" axis="1 0 0"/>
            <geom type="sphere" size="0.1" mass="1"/></body></worldbody><actuator>{drive}</actuator></mujoco>"""
            model = _model(xml, device, worlds=2)
            solver = SolverSteel(model, update_mass_matrix_interval=10)
            np.testing.assert_array_equal(model.joint_armature.numpy(), 0.0)
            np.testing.assert_allclose(model.joint_target_kd.numpy(), 40.0, rtol=1e-6)
            state, out = model.state(), model.state()
            state.joint_q.fill_(0.1)
            control = model.control()
            dt = 0.01
            for extra in (0.0, 1.0):
                if extra:
                    model.joint_armature.fill_(extra)
                    solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_INERTIAL_PROPERTIES)
                solver.step(state, out, control, None, dt)
                # 1 kg slider, 3 kg reflected armature, k = 100 N/m, d = 40 N s/m.
                expected = -dt * 10.0 / (1.0 + 3.0 + extra + dt * 40.0 + dt * dt * 100.0)
                np.testing.assert_allclose(out.joint_qd.numpy(), expected, rtol=1e-5)


def _rates_from_rest(model: newton.Model, force) -> np.ndarray:
    solver = SolverSteel(model)
    control, out = model.control(), model.state()
    control.joint_f.assign(np.asarray(force, dtype=np.float32))
    solver.step(model.state(), out, control, None, 0.01)
    return out.joint_qd.numpy()


def test_step_applies_actuator_armature_where_solver_mujoco_does(test, device):
    """Step with ball joint actuator armature, and without armature of a joint target the DOF's mode leaves out."""
    ball = """<mujoco><worldbody><body name="b" pos="0 0 1"><joint name="r" type="ball"/>
    <geom type="box" size="0.1 0.15 0.2" pos="0.05 0 0" mass="1"/></body></worldbody>
    <actuator><motor joint="r" gear="2 0 1" armature="0.5"/></actuator></mujoco>"""
    slider = """<mujoco><worldbody><body name="slider"><joint name="j" type="slide" axis="1 0 0"/>
    <geom type="sphere" size="0.1" mass="1"/></body></worldbody>
    <actuator><position joint="j" kp="100" kv="40" armature="3"/></actuator></mujoco>"""
    with test.subTest("ball"):
        reference = _model(ball.replace(' armature="0.5"', ""), device)
        # MuJoCo adds armature * gear[0]**2 to all three DOFs of the ball.
        reference.joint_armature.fill_(2.0)
        expected = _rates_from_rest(reference, [1.0, 2.0, 3.0])
        np.testing.assert_allclose(_rates_from_rest(_model(ball, device), [1.0, 2.0, 3.0]), expected, rtol=1e-5)
    with test.subTest("inactive joint target"):
        model = _model(slider, device)
        model.joint_target_mode.fill_(int(newton.JointTargetMode.NONE))
        model.joint_target_ke.zero_()
        model.joint_target_kd.zero_()
        np.testing.assert_allclose(_rates_from_rest(model, [1.0]), 0.01, rtol=1e-5)
    with test.subTest("negative armature"):
        motor = slider.replace('kp="100" kv="40" armature="3"', 'kp="100" kv="40"/><motor joint="j" armature="-1"')
        with test.assertRaisesRegex(ValueError, "invalid armature"):
            SolverSteel(_model(motor, device))


@requires("pxr.Usd")
def test_usd_direct_actuator_armature(test, device):
    """Resolve a USD direct actuator's target label in each world, as SolverMuJoCo does."""
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics, Vt

    from newton.solvers import SolverMuJoCo  # noqa: PLC0415

    def model(armature):
        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdPhysics.Scene.Define(stage, "/physicsScene")
        slider = UsdGeom.Sphere.Define(stage, "/World/slider").GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(slider)
        UsdPhysics.MassAPI.Apply(slider).CreateMassAttr().Set(1.0)
        UsdPhysics.ArticulationRootAPI.Apply(slider)
        joint = UsdPhysics.PrismaticJoint.Define(stage, "/World/joint")
        joint.CreateAxisAttr().Set("X")
        joint.CreateBody1Rel().SetTargets([Sdf.Path("/World/slider")])
        actuator = stage.DefinePrim("/World/actuator", "MjcActuator")
        actuator.CreateRelationship("mjc:target", True).SetTargets([Sdf.Path("/World/joint")])
        actuator.CreateAttribute("mjc:gear", Sdf.ValueTypeNames.DoubleArray, True).Set(
            Vt.DoubleArray([-2.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        )
        actuator.CreateAttribute("mjc:armature", Sdf.ValueTypeNames.Double, True).Set(armature)
        robot = newton.ModelBuilder()
        SolverMuJoCo.register_custom_attributes(robot)
        robot.add_usd(stage)
        builder = newton.ModelBuilder()
        builder.replicate(robot, 2)
        return builder.finalize(device=device)

    actuated = model(0.75)
    np.testing.assert_array_equal(actuated.mujoco.actuator_trnid.numpy()[:, 0], -1)
    reference = model(0.0)
    reference.joint_armature.fill_(3.0)
    expected = _rates_from_rest(reference, [1.0, 2.0])
    np.testing.assert_allclose(expected, [0.01 / 4.0, 0.02 / 4.0], rtol=1e-5)
    np.testing.assert_allclose(_rates_from_rest(actuated, [1.0, 2.0]), expected, rtol=1e-5)


def test_reflected_armature_with_joint_equalities(test, device):
    """Keep the solve and its mimic plan equivalent for joint and geared motor armature."""
    children = "".join(
        f'<body><joint name="f{i}" type="slide" axis="1 0 0"/><geom type="sphere" size=".01" mass="1"/></body>'
        for i in range(3)
    )
    equalities = "".join(f'<joint joint1="f{i}" joint2="leader"/>' for i in range(3))

    def rates(joint_armature, motor_armature):
        xml = f"""<mujoco><worldbody><body>
        <joint name="leader" type="slide" axis="1 0 0" armature="{joint_armature}"/>
        <geom type="sphere" size=".01" mass=".002"/>{children}</body></worldbody>
        <equality>{equalities}</equality>
        <actuator><motor joint="leader" gear="2" armature="{motor_armature}"/></actuator></mujoco>"""
        model = _model(xml, device)
        solver = SolverSteel(model)
        control, out = model.control(), model.state()
        control.joint_f.assign(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
        solver.step(model.state(), out, control, None, 0.01)
        return out.joint_qd.numpy()

    expected = rates(50.0, 0.0)
    test.assertGreater(float(expected[0]), 0.0)
    np.testing.assert_allclose(rates(0.0, 12.5), expected, rtol=1.0e-5, atol=1.0e-8)


def test_shared_target_damping_is_independent_of_solver_order(test, device):
    """Resolve actuator armature and duplicate position drives identically in either construction order."""
    from newton.solvers import SolverMuJoCo  # noqa: PLC0415

    fixed = _FLOATING.replace("<freejoint/>", "")
    for xml, gear in (
        (fixed.replace('dampratio="0.7"', 'dampratio="0.7" armature="1"'), 1.0),
        (fixed.replace('dampratio="0.7"', 'dampratio="0.7" armature="1" gear="2"'), 2.0),
        (fixed.replace("</actuator>", '<position name="second" joint="j1" kp="100" dampratio="0.2"/></actuator>'), 1.0),
    ):
        expected = _native_kv(xml)[-1] * gear**2
        for order in ((SolverSteel, SolverMuJoCo), (SolverMuJoCo, SolverSteel)):
            with test.subTest(xml=xml, first=order[0].__name__):
                model = _model(xml, device)
                for solver in order:
                    solver(model)
                    np.testing.assert_allclose(model.joint_target_kd.numpy(), expected, rtol=1e-5)
                    np.testing.assert_allclose(model.mujoco.actuator_biasprm.numpy()[-1, 2], -expected, rtol=1e-5)


def test_hinges_combined_into_one_joint_keep_their_own_ratio(test, device):
    """Resolve a combined hinge pair at its reference pose, also when it starts away from it."""
    for start in ((0.0, 0.0), (0.9, -0.6)):
        with test.subTest(start=start):
            robot = newton.ModelBuilder()
            robot.add_mjcf(_COMBINED)
            robot.joint_q[:] = start
            model = robot.finalize(device=device)
            test.assertEqual(model.joint_count, 1)
            SolverSteel(model)
            np.testing.assert_allclose(model.joint_target_kd.numpy(), _native_kv(_COMBINED), rtol=1e-5)


def test_ball_actuator_armature_matches_native_compile(test, device):
    """Reflect ball joint actuator armature onto all three DOFs through gear[0], as MuJoCo does."""
    hinge = """<body name="arm" pos="0.2 0 0"><joint name="j" type="hinge" axis="0 1 0"/>
    <geom type="box" size="0.2 0.05 0.03" pos="0.2 0 0" mass="0.7"/></body>"""
    for joint, gear in (
        ('<joint name="r" type="ball"/>', "1 0 0"),
        ('<joint name="r" type="ball"/>', "0 1 0"),
        ('<joint name="r" type="ball"/>', "2 0 1"),
        ('<freejoint name="r"/>', "0 0 0 1 0 0"),
    ):
        with test.subTest(joint=joint, gear=gear):
            xml = f"""<mujoco><worldbody><body name="root" pos="0 0 1">{joint}
            <geom type="box" size="0.1 0.15 0.2" pos="0.05 0 0" mass="1"/>{hinge}</body></worldbody>
            <actuator><position joint="j" kp="60" dampratio="0.8"/><motor joint="r" gear="{gear}" armature="2"/>
            </actuator></mujoco>"""
            model = _model(xml, device)
            SolverSteel(model)
            np.testing.assert_allclose(model.joint_target_kd.numpy()[-1], _native_kv(xml)[0], rtol=1e-5)
    # MuJoCo applies free joint armature in its own free joint coordinates.
    model = _model(xml.replace('gear="0 0 0 1 0 0"', 'gear="1 0 0 0 0 0"'), device)
    with test.assertRaisesRegex(ValueError, "FREE joint"):
        SolverSteel(model)
    np.testing.assert_array_equal(model.joint_target_kd.numpy(), 0.0)


def test_ball_drive_with_its_first_axis_off_consumes_the_ratio(test, device):
    """Consume a ball drive's ratio when only later axes resolve it, as SolverMuJoCo does, so a kd edit survives."""
    from newton.solvers import SolverMuJoCo  # noqa: PLC0415

    xml = """<mujoco><worldbody><body name="root" pos="0 0 1"><joint name="r" type="ball"/>
    <geom type="box" size="0.1 0.15 0.2" pos="0.05 0 0" mass="1"/></body></worldbody>
    <actuator><position joint="r" kp="60" dampratio="0.8"/></actuator></mujoco>"""
    resolved = []
    for first in (SolverMuJoCo, SolverSteel):
        with test.subTest(first=first.__name__):
            model = _model(xml, device)
            mode = model.joint_target_mode.numpy()
            mode[0] = int(newton.JointTargetMode.NONE)
            model.joint_target_mode.assign(mode)
            first(model)
            kd = model.joint_target_kd.numpy().copy()
            test.assertEqual(float(kd[0]), 0.0)
            test.assertTrue(np.all(kd[1:] > 0.0))
            np.testing.assert_allclose(model.mujoco.actuator_biasprm.numpy()[0, 2], -kd[2], rtol=1e-6)
            resolved.append(kd.copy())
            kd[1] = 0.0
            model.joint_target_kd.assign(kd)
            SolverSteel(model)
            np.testing.assert_array_equal(model.joint_target_kd.numpy(), kd)
    np.testing.assert_allclose(resolved[1], resolved[0], rtol=1e-5)


def test_negative_damping_keeps_the_ratio_consumed(test, device):
    """Keep the consumed placeholder nonpositive when the axis it copies has negative damping."""
    from newton.solvers import SolverMuJoCo  # noqa: PLC0415

    xml = """<mujoco><worldbody><body name="root" pos="0 0 1"><joint name="r" type="ball"/>
    <geom type="box" size="0.1 0.15 0.2" pos="0.05 0 0" mass="1"/></body></worldbody>
    <actuator><position joint="r" kp="60" dampratio="0.8"/></actuator></mujoco>"""
    for authored in ((0.0, 0.0, -1.0), (1.0, 0.0, -2.0)):
        for first in (SolverMuJoCo, SolverSteel):
            with test.subTest(kd=authored, first=first.__name__):
                model = _model(xml, device)
                model.joint_target_kd.assign(np.array(authored, dtype=np.float32))
                first(model)
                kd = model.joint_target_kd.numpy().copy()
                test.assertGreater(float(kd[1]), 0.0)
                test.assertEqual(float(kd[2]), authored[2])
                np.testing.assert_allclose(model.mujoco.actuator_biasprm.numpy()[0, 2], -abs(authored[2]))
                kd[1] = 0.0
                model.joint_target_kd.assign(kd)
                SolverSteel(model)
                np.testing.assert_array_equal(model.joint_target_kd.numpy(), kd)


def test_negative_damping_is_not_saved(test, device):
    """Reject saving a position drive with negative kd, which MJCF cannot represent, with or without a placeholder."""
    from newton.solvers import SolverMuJoCo  # noqa: PLC0415

    plain = _FLOATING.replace('dampratio="0.7"', 'kv="2"')
    for xml in (_FLOATING, plain):
        model = _model(xml, device)
        kd = model.joint_target_kd.numpy()
        kd[-1] = -1.0
        model.joint_target_kd.assign(kd)
        biasprm = model.mujoco.actuator_biasprm.numpy()
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "model.xml")
            with test.assertRaisesRegex(ValueError, r"j1' axis 0 has negative joint_target_kd.*save_to_mjcf"):
                SolverMuJoCo(model, disable_contacts=True, save_to_mjcf=path)
            test.assertFalse(os.path.exists(path))
        np.testing.assert_array_equal(model.joint_target_kd.numpy(), kd)
        np.testing.assert_array_equal(model.mujoco.actuator_biasprm.numpy(), biasprm)


def test_tendon_armature_is_rejected(test, device):
    """Reject a drive beside tendon armature, which MuJoCo resolves against and SolverSteel does not apply."""
    chain = _CHAIN.replace('<position joint="j2" kp="30" dampratio="0.5" gear="2"/>', "")
    fixed = chain.replace(
        "<actuator>",
        '<tendon><fixed name="t" armature="0.5"><joint joint="j1" coef="0.7"/><joint joint="j2" coef="-2"/></fixed>'
        "</tendon><actuator>",
    )
    spatial = chain.replace(
        '<geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.03" mass="0.6"/>',
        '<geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.03" mass="0.6"/><site name="s2" pos="0.2 0 0"/>',
    ).replace(
        "<actuator>", '<tendon><spatial armature="0.5"><site site="s1"/><site site="s2"/></spatial></tendon><actuator>'
    )
    spatial = spatial.replace('<body name="b"', '<site name="s1" pos="0.1 0 0.05"/><body name="b"')
    split = fixed.replace('<body name="b" pos="0.4 0 0">', '</body><body name="b" pos="1 0 1">').replace(
        "</body></body></worldbody>", "</body></worldbody>"
    )
    for name, case, kinematic in (
        ("fixed", fixed, False),
        ("spatial", spatial, False),
        ("across articulations", split, False),
        ("fixed, kinematic driven DOF", fixed, True),
    ):
        with test.subTest(tendon=name):
            model = _model(case, device)
            if kinematic:
                flags = model.body_flags.numpy()
                flags[0] |= int(newton.BodyFlags.KINEMATIC)
                model.body_flags.assign(flags)
            with test.assertRaisesRegex(ValueError, "tendon 0's armature"):
                SolverSteel(model)
            np.testing.assert_array_equal(model.joint_target_kd.numpy(), 0.0)
    # Authored damping leaves no ratio to resolve.
    model = _model(fixed.replace('kp="80" dampratio="1"', 'kp="80" kv="3"'), device)
    SolverSteel(model)
    np.testing.assert_allclose(model.joint_target_kd.numpy()[0], 3.0)
    # So do a supplied gain and a mode that does not drive position; only the gain consumes the ratio.
    for name, edit, marker in (("supplied kd", "kd", -3.0), ("mode NONE", "mode", 1.0)):
        with test.subTest(case=name):
            model = _model(fixed, device)
            if edit == "kd":
                model.joint_target_kd.assign(np.array([3.0, 0.0], dtype=np.float32))
            else:
                mode = model.joint_target_mode.numpy()
                mode[0] = int(newton.JointTargetMode.NONE)
                model.joint_target_mode.assign(mode)
            SolverSteel(model)
            np.testing.assert_array_equal(model.joint_target_kd.numpy(), [3.0 if edit == "kd" else 0.0, 0.0])
            test.assertEqual(float(model.mujoco.actuator_biasprm.numpy()[0, 2]), marker)


def test_inactive_joint_target_armature_is_ignored(test, device):
    """Leave out armature of a joint-target row whose DOF's mode does not drive it, as SolverMuJoCo does."""
    from newton.solvers import SolverMuJoCo  # noqa: PLC0415

    xml = _CHAIN.replace('kp="30" dampratio="0.5" gear="2"', 'kp="30" kv="4" armature="5"')
    models = []
    for _ in range(2):
        model = _model(xml, device)
        mode = model.joint_target_mode.numpy()
        mode[1] = int(newton.JointTargetMode.NONE)
        model.joint_target_mode.assign(mode)
        models.append(model)
    SolverSteel(models[0])
    SolverMuJoCo(models[1], disable_contacts=True)
    no_armature = _native_kv(xml.replace('armature="5"', ""))[0]
    np.testing.assert_allclose(models[0].joint_target_kd.numpy()[0], no_armature, rtol=1e-5)
    np.testing.assert_allclose(models[0].joint_target_kd.numpy()[0], models[1].joint_target_kd.numpy()[0], rtol=1e-5)


def test_kinematic_dof_resolves_at_construction(test, device):
    """Resolve a drive on a kinematic DOF at construction like SolverMuJoCo, and keep it once the DOF is dynamic."""
    from newton.solvers import SolverMuJoCo  # noqa: PLC0415

    expected = _native_kv(_CHAIN) * np.array([1.0, 4.0])
    for order in ((SolverSteel, SolverMuJoCo), (SolverMuJoCo, SolverSteel)):
        with test.subTest(first=order[0].__name__):
            model = _model(_CHAIN, device)
            flags = model.body_flags.numpy()
            flags[0] |= int(newton.BodyFlags.KINEMATIC)
            model.body_flags.assign(flags)
            for solver_type in order:
                solver = solver_type(model, **({"disable_contacts": True} if solver_type is SolverMuJoCo else {}))
                np.testing.assert_allclose(model.joint_target_kd.numpy(), expected, rtol=1e-5)
            if isinstance(solver, SolverSteel):
                flags[0] &= ~int(newton.BodyFlags.KINEMATIC)
                model.body_flags.assign(flags)
                solver.notify_model_changed(newton.ModelFlags.BODY_PROPERTIES)
                np.testing.assert_allclose(model.joint_target_kd.numpy(), expected, rtol=1e-5)


def test_free_joint_target_stays_out_of_the_resolution(test, device):
    """Leave a FREE joint target and its armature out, as SolverMuJoCo builds no actuator on a FREE joint."""
    from newton.solvers import SolverMuJoCo  # noqa: PLC0415

    xml = _FLOATING.replace("<freejoint/>", '<freejoint name="root"/>').replace(
        "<actuator>", '<actuator><position joint="root" kp="0" dampratio="1" armature="0.2"/>'
    )
    models = [_model(xml, device) for _ in range(2)]
    solver = SolverSteel(models[0])
    test.assertIsNone(solver._actuator_armature)
    with test.assertWarnsRegex(newton.NewtonWarning, "cannot create actuators on free joints"):
        SolverMuJoCo(models[1], disable_contacts=True)
    kd = models[0].joint_target_kd.numpy()
    np.testing.assert_array_equal(kd[:6], 0.0)
    np.testing.assert_allclose(kd[-1], models[1].joint_target_kd.numpy()[-1], rtol=1e-5)
    test.assertEqual(float(models[0].mujoco.actuator_biasprm.numpy()[0, 2]), 1.0)


def test_resolves_at_the_reference_pose_like_solver_mujoco(test, device):
    """Resolve at qpos0 from a start pose away from it, matching SolverMuJoCo's gains on a twin model."""
    from newton.solvers import SolverMuJoCo  # noqa: PLC0415

    models = []
    for _ in range(2):
        robot = newton.ModelBuilder()
        robot.add_mjcf(_CHAIN)
        robot.joint_q[:] = [0.4, 1.2]
        models.append(robot.finalize(device=device))
    SolverSteel(models[0])
    SolverMuJoCo(models[1], disable_contacts=True)
    expected = _native_kv(_CHAIN) * np.array([1.0, 4.0])
    np.testing.assert_allclose(models[0].joint_target_kd.numpy(), expected, rtol=1e-5)
    np.testing.assert_allclose(models[0].joint_target_kd.numpy(), models[1].joint_target_kd.numpy(), rtol=1e-5)


def test_resolved_drive_steps_like_explicit_damping(test, device):
    """Step a resolved drive like the same drive with explicit kv, so nothing reads the gains before they resolve."""
    resolved = _model(_FLOATING, device)
    explicit = _model(_FLOATING.replace('dampratio="0.7"', f'kv="{_native_kv(_FLOATING)[0]:.9g}"'), device)
    results = []
    for model in (resolved, explicit):
        solver = SolverSteel(model)
        control = model.control()
        target = control.joint_target_q.numpy()
        target[-1] = 0.5
        control.joint_target_q.assign(target)
        state_0, state_1 = model.state(), model.state()
        for _ in range(20):
            solver.step(state_0, state_1, control, None, 0.002)
            state_0, state_1 = state_1, state_0
        results.append(state_0.joint_q.numpy())
    np.testing.assert_allclose(results[0], results[1], atol=1e-6)


def test_kinematic_root_keeps_its_inertia_like_solver_mujoco(test, device):
    """Resolve against a kinematic root's own inertia, and hold a massless one fixed, in either construction order."""
    from newton.solvers import SolverMuJoCo  # noqa: PLC0415

    free = _native_kv(_FLOATING)[0]
    fixed = _native_kv(_FLOATING.replace("<freejoint/>", ""))[0]
    # A massless root with a massive body fixed to it keeps its inertia, as in SolverMuJoCo.
    pad = _FLOATING.replace(
        '<body name="child"',
        '<body name="pad" pos="0 0 -0.2"><geom type="box" size="0.05 0.05 0.05" mass="2"/></body><body name="child"',
    )
    for name, xml, massless, expected in (
        ("massive", _FLOATING, False, free),
        ("massless", _FLOATING, True, fixed),
        ("massless with a fixed body", pad, True, None),
    ):
        gains = []
        for order in ((SolverSteel, SolverMuJoCo), (SolverMuJoCo, SolverSteel)):
            with test.subTest(root=name, first=order[0].__name__):
                model = _model(xml, device)
                flags = model.body_flags.numpy()
                flags[0] |= int(newton.BodyFlags.KINEMATIC)
                model.body_flags.assign(flags)
                if massless:
                    mass, inertia = model.body_mass.numpy(), model.body_inertia.numpy()
                    mass[0], inertia[0] = 0.0, 0.0
                    model.body_mass.assign(mass)
                    model.body_inertia.assign(inertia)
                for solver_type in order:
                    solver_type(model, **({"disable_contacts": True} if solver_type is SolverMuJoCo else {}))
                    gains.append(float(model.joint_target_kd.numpy()[-1]))
        np.testing.assert_allclose(gains, gains[0], rtol=1e-5)
        if expected is not None:
            np.testing.assert_allclose(gains[0], expected, rtol=1e-5)
        else:
            test.assertLess(gains[0], fixed * (1.0 - 1e-3))
    # The root is kinematic in one world only; both worlds get the same gain.
    model = _model(_FLOATING, device, worlds=2)
    flags = model.body_flags.numpy()
    flags[0] |= int(newton.BodyFlags.KINEMATIC)
    model.body_flags.assign(flags)
    SolverSteel(model)
    np.testing.assert_allclose(model.joint_target_kd.numpy().reshape(2, -1)[:, -1], free, rtol=1e-5)


def test_authored_damping_wins(test, device):
    """Keep an authored kv or a supplied joint_target_kd instead of resolving the ratio."""
    xml = _FLOATING.replace('dampratio="0.7"', 'kv="3" dampratio="0.7"')
    model = _model(xml, device)
    SolverSteel(model)
    test.assertAlmostEqual(float(model.joint_target_kd.numpy()[-1]), 3.0, places=6)

    model = _model(_FLOATING, device)
    kd = model.joint_target_kd.numpy()
    kd[-1] = 5.0
    model.joint_target_kd.assign(kd)
    SolverSteel(model)
    test.assertAlmostEqual(float(model.joint_target_kd.numpy()[-1]), 5.0, places=6)


def test_massless_joint_is_rejected(test, device):
    """Reject a singular second world without consuming the first world's damping ratio."""
    xml = """<mujoco><worldbody><body name="a"><joint name="j1" type="hinge" axis="0 1 0"/>
    <geom type="sphere" size="0.05" mass="1"/></body></worldbody>
    <actuator><position joint="j1" kp="10" dampratio="1"/></actuator></mujoco>"""
    model = _model(xml, device, worlds=2)
    # A point mass on its own hinge axis moves no inertia about that axis.
    inertia = model.body_inertia.numpy().copy()
    inertia[1] = 0.0
    model.body_inertia.assign(inertia)
    original_bias = model.mujoco.actuator_biasprm.numpy().copy()
    with test.assertRaisesRegex(ValueError, "dampratio on .*j1"):
        SolverSteel(model)
    np.testing.assert_array_equal(model.joint_target_kd.numpy(), 0.0)
    np.testing.assert_array_equal(model.mujoco.actuator_biasprm.numpy(), original_bias)

    # Retry with a different inertia in both worlds. Neither may keep a stale gain.
    inertia[:] = np.eye(3)
    model.body_inertia.assign(inertia)
    SolverSteel(model)
    np.testing.assert_allclose(model.joint_target_kd.numpy(), 2.0 * np.sqrt(10.0), rtol=1e-6)


def test_failed_construction_leaves_the_model_unchanged(test, device):
    """Reject out-of-range gains, and publish resolved gains only when construction succeeds."""
    original_bias = _model(_FLOATING, device).mujoco.actuator_biasprm.numpy()
    for message, edit, options in (
        ("quiet time", None, {"enable_sleeping": True, "sleep_quiet_time": 0.0}),
        ("joint_target_ke >= 0", "ke", {}),
        ("outside float32", "ratio", {}),
    ):
        with test.subTest(message=message):
            model = _model(_FLOATING, device)
            if edit == "ke":
                ke = model.joint_target_ke.numpy()
                ke[-1] = -100.0
                model.joint_target_ke.assign(ke)
            bias = original_bias.copy()
            if edit == "ratio":
                bias[0, 2] = 3.0e38
                model.mujoco.actuator_biasprm.assign(bias)
            with test.assertRaisesRegex(ValueError, message):
                SolverSteel(model, **options)
            np.testing.assert_array_equal(model.joint_target_kd.numpy(), 0.0)
            np.testing.assert_array_equal(model.mujoco.actuator_biasprm.numpy(), bias)


@requires(*MUJOCO_MODULES)
class TestSteelDampratio(unittest.TestCase):
    pass


for _name, _func in (
    ("test_floating_base_matches_native_compile", test_floating_base_matches_native_compile),
    (
        "test_coupled_chain_with_gear_matches_native_compile_in_every_world",
        test_coupled_chain_with_gear_matches_native_compile_in_every_world,
    ),
    (
        "test_hinges_combined_into_one_joint_keep_their_own_ratio",
        test_hinges_combined_into_one_joint_keep_their_own_ratio,
    ),
    (
        "test_resolves_at_the_reference_pose_like_solver_mujoco",
        test_resolves_at_the_reference_pose_like_solver_mujoco,
    ),
    ("test_resolved_drive_steps_like_explicit_damping", test_resolved_drive_steps_like_explicit_damping),
    (
        "test_kinematic_root_keeps_its_inertia_like_solver_mujoco",
        test_kinematic_root_keeps_its_inertia_like_solver_mujoco,
    ),
    ("test_reflected_armature_with_joint_equalities", test_reflected_armature_with_joint_equalities),
    ("test_actuator_armature_in_motion", test_actuator_armature_in_motion),
    ("test_actuator_armature_in_coupled_chain", test_actuator_armature_in_coupled_chain),
    (
        "test_step_applies_actuator_armature_where_solver_mujoco_does",
        test_step_applies_actuator_armature_where_solver_mujoco_does,
    ),
    ("test_usd_direct_actuator_armature", test_usd_direct_actuator_armature),
    (
        "test_shared_target_damping_is_independent_of_solver_order",
        test_shared_target_damping_is_independent_of_solver_order,
    ),
    ("test_authored_damping_wins", test_authored_damping_wins),
    (
        "test_ball_actuator_armature_matches_native_compile",
        test_ball_actuator_armature_matches_native_compile,
    ),
    (
        "test_ball_drive_with_its_first_axis_off_consumes_the_ratio",
        test_ball_drive_with_its_first_axis_off_consumes_the_ratio,
    ),
    ("test_negative_damping_keeps_the_ratio_consumed", test_negative_damping_keeps_the_ratio_consumed),
    ("test_tendon_armature_is_rejected", test_tendon_armature_is_rejected),
    ("test_negative_damping_is_not_saved", test_negative_damping_is_not_saved),
    ("test_inactive_joint_target_armature_is_ignored", test_inactive_joint_target_armature_is_ignored),
    ("test_kinematic_dof_resolves_at_construction", test_kinematic_dof_resolves_at_construction),
    ("test_free_joint_target_stays_out_of_the_resolution", test_free_joint_target_stays_out_of_the_resolution),
    ("test_failed_construction_leaves_the_model_unchanged", test_failed_construction_leaves_the_model_unchanged),
    ("test_massless_joint_is_rejected", test_massless_joint_is_rejected),
):
    add_function_test(TestSteelDampratio, _name, _func, devices=get_test_devices())


if __name__ == "__main__":
    unittest.main()
