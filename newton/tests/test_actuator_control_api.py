# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Tests for the actuator control API migration."""

import types
import typing
import unittest
import warnings
from unittest.mock import patch

import numpy as np
import warp as wp

import newton
import newton.actuators as actuators
from newton import NewtonDeprecationWarning
from newton._src.actuators.usd_parser import _SCHEMA_REGISTRY
from newton.tests.unittest_utils import requires


class TestActuatorControlAPI(unittest.TestCase):
    """Verify the canonical actuator control API."""

    def test_schema_discovery_tracks_component_registration(self):
        """Report registered component schemas by kind as sorted tuple snapshots."""
        kinds = actuators.ComponentKind
        base_schemas = {"NewtonActuatorControlBaseAPI", "NewtonActuatorClampingBaseAPI"}
        with patch.dict(_SCHEMA_REGISTRY):
            before = actuators.get_actuator_schemas()
            actuators.register_actuator_component("TestDiscoveryControlAPI", actuators.ActuatorControlPD, kinds.CONTROL)
            after = actuators.get_actuator_schemas()
            controls = actuators.get_actuator_schemas(kind=kinds.CONTROL)
            for schemas in (before, after, controls):
                self.assertIsInstance(schemas, tuple)
                self.assertEqual(list(schemas), sorted(schemas))
            self.assertNotIn("TestDiscoveryControlAPI", before)
            self.assertIn("TestDiscoveryControlAPI", after)
            self.assertIn("TestDiscoveryControlAPI", controls)
            self.assertNotIn("TestDiscoveryControlAPI", actuators.get_actuator_schemas(kind=kinds.CLAMPING))
            # Base API schemas are not components: only the unfiltered query reports them.
            self.assertLessEqual(base_schemas, set(after))
            for kind in kinds:
                self.assertFalse(base_schemas & set(actuators.get_actuator_schemas(kind=kind)))
            with self.assertRaises(TypeError):
                actuators.get_actuator_schemas(kind="control")
        self.assertNotIn("TestDiscoveryControlAPI", actuators.get_actuator_schemas())

    @requires("pxr.Usd")
    def test_discovered_schema_is_parsed_from_usd(self):
        """Parse a prim authored with a schema that discovery reports."""
        from pxr import Sdf, Usd

        with patch.dict(_SCHEMA_REGISTRY):
            actuators.register_actuator_component(
                "TestDiscoveryControlAPI", actuators.ActuatorControlPD, actuators.ComponentKind.CONTROL
            )
            self.assertIn("TestDiscoveryControlAPI", actuators.get_actuator_schemas())
            stage = Usd.Stage.CreateInMemory()
            stage.DefinePrim("/Joint", "PhysicsRevoluteJoint")
            prim = stage.DefinePrim("/Actuator", "NewtonActuator")
            prim.AddAppliedSchema("TestDiscoveryControlAPI")
            prim.CreateRelationship("newton:targets").SetTargets(["/Joint"])
            prim.CreateAttribute("newton:kp", Sdf.ValueTypeNames.Float).Set(2.0)
            parsed = actuators.parse_actuator_prim(prim)
            self.assertIs(parsed.control_class, actuators.ActuatorControlPD)
            self.assertEqual(parsed.control_kwargs["kp"], 2.0)

    def test_joint_space_response_public_method_type_hints(self):
        """Keep JointSpaceResponse's public methods fully annotated."""
        self.assertEqual(
            typing.get_type_hints(actuators.JointSpaceResponse.__init__),
            {"model": newton.Model, "return": type(None)},
        )
        self.assertEqual(
            typing.get_type_hints(actuators.JointSpaceResponse.refresh),
            {"state": newton.State, "return": type(None)},
        )

    def test_actuator_passes_declared_inputs_without_validation(self):
        """Let drives validate or provide fallbacks for declared inputs."""

        class _RecordingDrive(actuators.ActuatorControlPD):
            custom_inputs = ("custom_control_input", "missing_control_input")

            def compute(self, *args, custom_inputs=None, **kwargs):
                self.seen_custom_inputs = custom_inputs
                return super().compute(*args, custom_inputs=custom_inputs, **kwargs)

        indices = wp.array([0], dtype=wp.uint32)
        drive = _RecordingDrive(
            kp=wp.array([0.0], dtype=wp.float32),
            kd=wp.array([0.0], dtype=wp.float32),
        )
        actuator = actuators.Actuator(indices=indices, control=drive)

        state = types.SimpleNamespace(
            joint_q=wp.zeros(1, dtype=wp.float32),
            joint_qd=wp.zeros(1, dtype=wp.float32),
            missing_control_input=object(),
        )
        control_input = object()
        control = types.SimpleNamespace(
            joint_target_q=wp.zeros(1, dtype=wp.float32),
            joint_target_qd=wp.zeros(1, dtype=wp.float32),
            joint_act=wp.zeros(1, dtype=wp.float32),
            joint_f=wp.zeros(1, dtype=wp.float32),
            custom_control_input=control_input,
        )

        actuator.step(state, control, dt=0.01)

        self.assertIs(drive.seen_custom_inputs["custom_control_input"], control_input)
        self.assertIsNone(drive.seen_custom_inputs["missing_control_input"])

    def test_explicit_drive_without_custom_inputs_keyword_remains_compatible(self):
        """Keep drives using the previous compute signature working."""

        class _LegacyDrive(actuators.ActuatorControlPD):
            def compute(self, *args, device=None):
                return super().compute(*args, device=device)

        actuator = actuators.Actuator(
            indices=wp.array([0], dtype=wp.uint32),
            control=_LegacyDrive(
                kp=wp.array([1.0], dtype=wp.float32),
                kd=wp.array([0.0], dtype=wp.float32),
            ),
        )
        state = types.SimpleNamespace(
            joint_q=wp.zeros(1, dtype=wp.float32),
            joint_qd=wp.zeros(1, dtype=wp.float32),
        )
        control = types.SimpleNamespace(
            joint_target_q=wp.ones(1, dtype=wp.float32),
            joint_target_qd=wp.zeros(1, dtype=wp.float32),
            joint_act=None,
            joint_f=wp.zeros(1, dtype=wp.float32),
        )

        actuator.step(state, control, dt=0.01)

        self.assertAlmostEqual(float(control.joint_f.numpy()[0]), 1.0)

    def test_compute_deprecated_forces_argument(self):
        """Keep the former name of the compute output argument working, as a call and as an override."""
        indices = wp.array([0], dtype=wp.uint32)
        kp = wp.array([2.0], dtype=wp.float32)
        kd = wp.array([0.0], dtype=wp.float32)
        q, target = wp.zeros(1, dtype=wp.float32), wp.ones(1, dtype=wp.float32)
        args = (q, q, target, q, None, indices, indices, indices, indices)

        with self.assertWarnsRegex(NewtonDeprecationWarning, r"rename it to 'output'"):

            class _LegacyDrive(actuators.ActuatorControlPD):
                def compute(
                    self,
                    positions,
                    velocities,
                    target_pos,
                    target_vel,
                    feedforward,
                    pos_indices,
                    vel_indices,
                    target_pos_indices,
                    target_vel_indices,
                    forces,
                    state,
                    dt,
                    device=None,
                    **kwargs,
                ):
                    return super().compute(
                        positions,
                        velocities,
                        target_pos,
                        target_vel,
                        feedforward,
                        pos_indices,
                        vel_indices,
                        target_pos_indices,
                        target_vel_indices,
                        forces,
                        state,
                        dt,
                        device,
                        **kwargs,
                    )

        with self.assertWarnsRegex(NewtonDeprecationWarning, r"rename it to 'control_state'"):

            class _LegacyImplicitDrive(actuators.ActuatorControlPD):
                def prepare_implicit(self, *args, drive_state, dt, **kwargs):
                    self.prepared = drive_state
                    return super().prepare_implicit(*args, drive_state=drive_state, dt=dt, **kwargs)

        implicit_args = args[:4] + args[5:]
        for drive_class, legacy in ((actuators.ActuatorControlPD, False), (_LegacyImplicitDrive, True)):
            drive = drive_class(kp=kp, kd=kd)
            for name in ("control_state", "drive_state"):
                with self.subTest(prepare_implicit=drive_class.__name__, name=name):
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always")
                        drive.prepare_implicit(*implicit_args, **{name: "state"}, dt=0.01)
                    messages = [str(w.message) for w in caught if issubclass(w.category, NewtonDeprecationWarning)]
                    self.assertEqual(len(messages), int(legacy) + int(name == "drive_state"))
                    self.assertTrue(all("drive_state argument" in m and "use control_state" in m for m in messages))
                    self.assertEqual(getattr(drive, "prepared", "state"), "state")
            with self.assertRaisesRegex(TypeError, "both 'control_state' and its deprecated name 'drive_state'"):
                drive.prepare_implicit(*implicit_args, control_state=None, drive_state=None, dt=0.01)
        actuators.ActuatorControlPD(kp=kp, kd=kd).prepare_implicit(*implicit_args, None, 0.01)

        for drive_class in (actuators.ActuatorControlPD, _LegacyDrive):
            with self.subTest(control=drive_class.__name__):
                drive = drive_class(kp=kp, kd=kd)
                output = wp.zeros(1, dtype=wp.float32)
                drive.compute(*args, output, None, 0.01)
                self.assertAlmostEqual(float(output.numpy()[0]), 2.0)

                output.zero_()
                drive.compute(*args, output=output, state=None, dt=0.01)
                self.assertAlmostEqual(float(output.numpy()[0]), 2.0)

                forces = wp.zeros(1, dtype=wp.float32)
                with self.assertWarnsRegex(NewtonDeprecationWarning, r"forces argument.*use output"):
                    drive.compute(*args, forces=forces, state=None, dt=0.01)
                self.assertAlmostEqual(float(forces.numpy()[0]), 2.0)

                with self.assertRaisesRegex(TypeError, "both 'output' and its deprecated name 'forces'"):
                    drive.compute(*args, output=output, forces=forces, state=None, dt=0.01)

    def test_actuator_registers_drive_inputs_only(self):
        """Ignore undeclared input conventions on delay and clamping components."""
        drive = actuators.ActuatorControlPD(
            kp=wp.array([0.0], dtype=wp.float32),
            kd=wp.array([0.0], dtype=wp.float32),
        )
        drive.custom_inputs = ("drive_input",)
        delay = actuators.CommandInterfaceDelay(delay_steps=wp.array([0], dtype=wp.int32), max_delay=1)
        delay.custom_inputs = ("delay_input",)
        clamping = actuators.ClampingMaxEffort(max_effort=wp.array([1.0], dtype=wp.float32))
        clamping.custom_inputs = ("clamping_input",)
        actuator = actuators.Actuator(
            indices=wp.array([0], dtype=wp.uint32),
            control=drive,
            command_interface=delay,
            clamping=[clamping],
        )
        builder = newton.ModelBuilder()

        actuator.register_custom_attributes(builder)
        actuator.register_custom_attributes(builder)

        self.assertIn("drive_input", builder.custom_attributes)
        self.assertNotIn("delay_input", builder.custom_attributes)
        self.assertNotIn("clamping_input", builder.custom_attributes)
        sim_control = actuator.sim_control()
        self.assertTrue(hasattr(sim_control, "drive_input"))
        self.assertFalse(hasattr(sim_control, "delay_input"))
        self.assertFalse(hasattr(sim_control, "clamping_input"))
        declaration = builder.custom_attributes["drive_input"]
        self.assertEqual(declaration.dtype, wp.float32)
        self.assertEqual(declaration.frequency, newton.Model.AttributeFrequency.JOINT_DOF)
        self.assertEqual(declaration.assignment, newton.Model.AttributeAssignment.CONTROL)

    def test_builder_registers_declared_inputs_on_control(self):
        """Register actuator inputs on Control during model finalization."""

        class _CustomDrive(actuators.ActuatorControlPD):
            custom_inputs = ("estimated_load",)

        builder = newton.ModelBuilder()
        link = builder.add_link()
        joint = builder.add_joint_revolute(parent=-1, child=link, axis=newton.Axis.Z)
        builder.add_articulation([joint])
        builder.add_actuator(
            control_class=_CustomDrive,
            index=builder.joint_qd_start[joint],
            kp=1.0,
        )

        model = builder.finalize()

        self.assertTrue(hasattr(model.control(), "estimated_load"))
        self.assertFalse(hasattr(model.state(), "estimated_load"))

    def test_deprecated_delay_arguments_match_interface(self):
        """Deprecated delay arguments warn and delay targets exactly like the delay command interface."""

        def build(**actuator_kwargs) -> newton.Model:
            builder = newton.ModelBuilder()
            link = builder.add_link()
            joint = builder.add_joint_revolute(parent=-1, child=link, axis=newton.Axis.Z)
            builder.add_articulation([joint])
            builder.add_actuator(actuators.ActuatorControlPD, index=0, kp=10.0, **actuator_kwargs)
            return builder.finalize()

        def run(actuator: actuators.Actuator, model: newton.Model) -> list[float]:
            state, control = model.state(), model.control()
            sa, sb = actuator.state(), actuator.state()
            efforts = []
            for target in (1.0, 2.0, 3.0, 4.0):
                control.joint_target_q.fill_(target)
                control.joint_f.zero_()
                actuator.step(state, control, sa, sb, dt=0.01)
                sa, sb = sb, sa
                efforts.append(float(control.joint_f.numpy()[0]))
            return efforts

        model = build(command_interface=(actuators.CommandInterfaceDelay, {"delay_steps": 2}))
        expected = run(model.actuators[0], model)
        np.testing.assert_allclose(expected, [10.0, 10.0, 10.0, 20.0])

        with self.assertWarnsRegex(NewtonDeprecationWarning, "1.9"):
            legacy_model = build(delay_steps=2)
        np.testing.assert_allclose(run(legacy_model.actuators[0], legacy_model), expected)

        with self.assertWarnsRegex(NewtonDeprecationWarning, "1.9"):
            self.assertIs(newton.actuators.Delay, actuators.CommandInterfaceDelay)

        legacy_drive = actuators.ActuatorControlPD(
            kp=wp.array([10.0], dtype=wp.float32), kd=wp.array([0.0], dtype=wp.float32)
        )
        legacy_delay = actuators.CommandInterfaceDelay(delay_steps=wp.array([2], dtype=wp.int32))
        with self.assertWarnsRegex(NewtonDeprecationWarning, "1.9"):
            legacy_actuator = actuators.Actuator(
                indices=wp.array([0], dtype=wp.uint32), control=legacy_drive, delay=legacy_delay
            )
        np.testing.assert_allclose(run(legacy_actuator, model), expected)

    def test_deprecated_delay_aliases_warn_and_forward(self):
        """Every deprecated delay alias warns with the 1.9 deprecation and reaches the command interface."""
        from newton.actuators import ComponentKind  # noqa: PLC0415

        drive = actuators.ActuatorControlPD(kp=wp.array([10.0], dtype=wp.float32), kd=wp.array([0.0], dtype=wp.float32))
        delay = actuators.CommandInterfaceDelay(delay_steps=wp.array([2], dtype=wp.int32))
        actuator = actuators.Actuator(indices=wp.array([0], dtype=wp.uint32), control=drive, command_interface=delay)
        deprecated = self.assertWarnsRegex(NewtonDeprecationWarning, "1.9")

        with deprecated:
            self.assertIs(actuator.delay, delay)
        replacement = actuators.CommandInterfaceDelay(delay_steps=wp.array([1], dtype=wp.int32))
        with deprecated:
            actuator.delay = replacement
        self.assertIs(actuator.command_interface, replacement)

        state = actuator.state()
        with deprecated:
            self.assertIs(state.delay_state, state.command_interface_state)
        with deprecated:
            legacy_state = actuators.Actuator.State(delay_state=state.command_interface_state)
        self.assertIs(legacy_state.command_interface_state, state.command_interface_state)

        with deprecated:
            entry = newton.ModelBuilder.ActuatorEntry(
                actuators.ActuatorControlPD, (), (), {}, [0], [0], [{"kp": 1.0, "kd": 0.0}], [{"delay_steps": 2}], [[]]
            )
        self.assertIs(entry.command_interface_class, actuators.CommandInterfaceDelay)
        with deprecated:
            self.assertEqual(entry.delay_args, [{"delay_steps": 2}])
        with deprecated:
            entry.delay_args = [{"delay_steps": 3}]
        self.assertEqual(entry.command_interface_args, [{"delay_steps": 3}])

        for legacy in (lambda: ComponentKind.DELAY, lambda: ComponentKind["DELAY"], lambda: ComponentKind("delay")):
            with deprecated:
                self.assertIs(legacy(), ComponentKind.COMMAND_INTERFACE)

    def test_deprecated_drive_aliases_warn_and_forward(self):
        """Every deprecated drive alias warns with the 1.9 deprecation and reaches the actuator control."""
        from newton.actuators import ComponentKind  # noqa: PLC0415

        deprecated = self.assertWarnsRegex(NewtonDeprecationWarning, "1.9")
        for old, new in (
            ("DriveBase", actuators.ActuatorControlBase),
            ("DrivePD", actuators.ActuatorControlPD),
            ("DrivePID", actuators.ActuatorControlPID),
            ("DriveNeuralMLP", actuators.ActuatorControlNeuralMLP),
            ("DriveNeuralLSTM", actuators.ActuatorControlNeuralLSTM),
            ("DriveNeuralGRU", actuators.ActuatorControlNeuralGRU),
        ):
            with deprecated:
                self.assertIs(getattr(newton.actuators, old), new)

        gains = {name: wp.array([1.0], dtype=wp.float32) for name in ("kp", "ki", "kd", "integral_max")}
        pid = actuators.ActuatorControlPID(**gains)
        with deprecated:
            actuator = actuators.Actuator(indices=wp.array([0], dtype=wp.uint32), drive=pid)
        self.assertIs(actuator.control, pid)
        with self.assertRaises(TypeError):
            actuators.Actuator(indices=wp.array([0], dtype=wp.uint32), control=pid, drive=pid)
        with deprecated:
            self.assertIs(actuator.drive, pid)

        state = actuator.state()
        with deprecated:
            self.assertIs(state.drive_state, state.control_state)
        with deprecated:
            legacy_state = actuators.Actuator.State(drive_state=state.control_state)
        self.assertIs(legacy_state.control_state, state.control_state)

        builder = newton.ModelBuilder()
        link = builder.add_link()
        joint = builder.add_joint_revolute(parent=-1, child=link, axis=newton.Axis.Z)
        builder.add_articulation([joint])
        with deprecated:
            builder.add_actuator(drive_class=actuators.ActuatorControlPD, index=0, kp=1.0)
        with self.assertRaises(TypeError):
            builder.add_actuator(actuators.ActuatorControlPD, drive_class=actuators.ActuatorControlPD, index=0)
        self.assertIsInstance(builder.finalize().actuators[0].control, actuators.ActuatorControlPD)

        with deprecated:
            parsed = actuators.ActuatorParsed(drive_class=actuators.ActuatorControlPD, drive_kwargs={"kp": 1.0})
        self.assertIs(parsed.control_class, actuators.ActuatorControlPD)
        with deprecated:
            self.assertEqual(parsed.drive_kwargs, {"kp": 1.0})

        for legacy in (lambda: ComponentKind.DRIVE, lambda: ComponentKind["DRIVE"], lambda: ComponentKind("drive")):
            with deprecated as caught:
                self.assertIs(legacy(), ComponentKind.CONTROL)
            self.assertEqual(caught.filename, __file__)

    def test_deprecated_const_effort_and_clamping_names_warn_and_forward(self):
        """The deprecated const_effort argument and attribute and ClampingDCMotor forward to bias and ClampingEffortSpeed."""
        deprecated = self.assertWarnsRegex(NewtonDeprecationWarning, "1.9")
        with deprecated:
            self.assertIs(newton.actuators.ClampingDCMotor, actuators.ClampingEffortSpeed)

        def array(value: float) -> wp.array:
            return wp.array([value], dtype=wp.float32)

        for control_class, gains in (
            (actuators.ActuatorControlPD, {"kp": 1.0, "kd": 0.0}),
            (actuators.ActuatorControlPID, {"kp": 1.0, "ki": 0.0, "kd": 0.0, "integral_max": 1.0}),
        ):
            with self.subTest(control=control_class.__name__):
                arrays = {name: array(value) for name, value in gains.items()}
                with deprecated:
                    control = control_class(**arrays, const_effort=array(2.0))
                self.assertEqual(control.bias.numpy()[0], 2.0)
                with self.assertRaises(TypeError):
                    control_class(**arrays, bias=array(1.0), const_effort=array(2.0))
                with deprecated:
                    self.assertIs(control.const_effort, control.bias)
                with deprecated:
                    resolved = control_class.resolve_arguments({**gains, "const_effort": 3.0})
                self.assertEqual(resolved["bias"], 3.0)
                self.assertNotIn("const_effort", resolved)

        builder = newton.ModelBuilder()
        link = builder.add_link()
        joint = builder.add_joint_revolute(parent=-1, child=link, axis=newton.Axis.Z)
        builder.add_articulation([joint])
        with deprecated:
            builder.add_actuator(actuators.ActuatorControlPD, index=0, kp=1.0, const_effort=4.0)
        np.testing.assert_allclose(builder.finalize().actuators[0].control.bias.numpy(), [4.0])


if __name__ == "__main__":
    unittest.main()
