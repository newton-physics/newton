# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import functools
import inspect
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, fields, make_dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import warp as wp

from ..exceptions import NewtonDeprecationWarning, NewtonWarning
from ..utils import is_graph_capture_allocation_enabled
from .clamping.base import ClampingBase
from .clamping.clamping_current_duty import ClampingCurrentDuty
from .command_interfaces.base import CommandInterfaceBase
from .command_interfaces.command_interface_delay import CommandInterfaceDelay
from .controls.base import ActuatorControlBase
from .effort_mode_explicit import _EffortModeExplicit
from .effort_mode_implicit import ImplicitOptions, JointSpaceResponse, _EffortModeImplicit
from .motor_dc import MotorDC
from .sensors.base import ActuatorSensorBase
from .space import FeedbackSpace, _validate_spaces
from .transmissions.base import TransmissionBase, _row0
from .transmissions.transmission_direct import TransmissionDirect

if TYPE_CHECKING:
    from ..sim.builder import ModelBuilder
    from ..sim.model import Model

_DELAY_KEYWORD_DEPRECATION_MSG = (
    "Actuator(delay=...) is deprecated in Newton 1.9; use Actuator(command_interface=delay) instead."
)
_DELAY_ATTRIBUTE_DEPRECATION_MSG = "Actuator.delay is deprecated in Newton 1.9; use Actuator.command_interface instead."
_DELAY_STATE_DEPRECATION_MSG = (
    "Actuator.State.delay_state is deprecated in Newton 1.9; use command_interface_state instead."
)
_DRIVE_KEYWORD_DEPRECATION_MSG = "Actuator(drive=...) is deprecated in Newton 1.9; use Actuator(control=...) instead."
_DRIVE_ATTRIBUTE_DEPRECATION_MSG = "Actuator.drive is deprecated in Newton 1.9; use Actuator.control instead."
_DRIVE_STATE_DEPRECATION_MSG = "Actuator.State.drive_state is deprecated in Newton 1.9; use control_state instead."


_ACTUATOR_CONTROL_ATTRS = {
    "joint_q": "actuator_pos",
    "joint_qd": "actuator_vel",
    "joint_target_q": "actuator_target_pos",
    "joint_target_qd": "actuator_target_vel",
    "joint_act": "actuator_feedforward",
}


def _as_view(rows: Any) -> Any:
    """Return ``(joints, N)`` index rows as the public shape: ``(N,)`` for a single joint."""
    return _row0(rows) if rows.shape[0] == 1 else rows


def _check_reassigned_shape(name: str, rows: Any, previous: Any) -> None:
    """Reject reassigning an index array with a different number of joints or actuators."""
    if previous is not None and rows.shape != previous.shape:
        raise ValueError(
            f"Cannot assign {name} of shape {rows.shape} (as rows) to an actuator with shape {previous.shape}"
        )


def _as_rows(indices: Any, name: str) -> Any:
    """Return an index array as ``(joints, N)``; a 1-D array is the single-joint case."""
    if indices.ndim == 1:
        if not indices.is_contiguous:
            indices = wp.clone(indices)
        return indices.reshape((1, indices.shape[0]))
    if indices.ndim != 2:
        raise ValueError(f"{name} must be 1-D or 2-D, got {indices.ndim} dimensions")
    return indices


def _assign_state_value(dst: Any, src: Any, name: str) -> None:
    """Copy a supported state value without replacing its storage."""
    if dst is None and src is None:
        return
    if dst is None or src is None:
        raise ValueError(f"Cannot assign '{name}': present in one state and missing in the other.")

    dst_is_warp = isinstance(dst, wp.array)
    src_is_warp = isinstance(src, wp.array)
    if dst_is_warp or src_is_warp:
        if not (dst_is_warp and src_is_warp):
            raise ValueError(f"Cannot assign '{name}': a Warp array in one state and not in the other.")
        dst.assign(src)
        return

    dst_is_torch = type(dst).__module__.startswith("torch")
    src_is_torch = type(src).__module__.startswith("torch")
    if dst_is_torch or src_is_torch:
        if not (dst_is_torch and src_is_torch):
            raise ValueError(f"Cannot assign '{name}': a Torch tensor in one state and not in the other.")
        if dst.shape != src.shape:
            raise ValueError(f"Cannot assign '{name}': tensor shapes differ ({dst.shape} and {src.shape}).")
        import torch

        with torch.inference_mode():
            dst.copy_(src)
        return

    raise ValueError(f"Cannot assign '{name}': expected Warp arrays or Torch tensors.")


def _assign_component_state(dst: Any, src: Any, name: str) -> None:
    """Copy one actuator component state from *src* into *dst*.

    Args:
        dst: Component state to copy into.
        src: Component state to copy from.
        name: Component name, used in error messages.

    Raises:
        ValueError: The two actuator states have incompatible components or
            fields.
        NotImplementedError: A custom state is not a dataclass and does not
            implement ``assign()``.
    """
    if dst is None and src is None:
        return
    if dst is None or src is None:
        raise ValueError(f"Cannot assign '{name}': one state has it allocated and the other does not.")
    if type(dst) is not type(src):
        raise ValueError(f"Cannot assign '{name}': state types differ ({type(dst).__name__} and {type(src).__name__}).")

    custom_assign = getattr(dst, "assign", None)
    if custom_assign is not None:
        custom_assign(src)
        return

    if "__dataclass_fields__" not in type(dst).__dict__:
        raise NotImplementedError(f"{type(dst).__qualname__} must be decorated with @dataclass or implement assign")

    state_fields = fields(dst)
    field_names = {field.name for field in state_fields}
    attributes = set(getattr(dst, "__dict__", ())) | set(getattr(src, "__dict__", ()))
    undeclared = attributes - field_names
    if undeclared:
        names = ", ".join(sorted(undeclared))
        raise ValueError(f"Cannot assign '{name}': undeclared state attributes: {names}.")

    for field in state_fields:
        _assign_state_value(getattr(dst, field.name), getattr(src, field.name), f"{name}.{field.name}")


_MISSING = object()


def _get_attribute(source: Any, name: str, default: Any = _MISSING) -> Any:
    """Read *name* from an object or a mapping, like :func:`getattr`.

    Raises:
        AttributeError: *name* is absent and no *default* was given.
    """
    value = source.get(name, default) if isinstance(source, Mapping) else getattr(source, name, default)
    if value is _MISSING:
        raise AttributeError(f"{type(source).__name__} object has no attribute '{name}'")
    return value


def _require_array(source: Any, name: str) -> Any:
    """Read *name* from *source* and require an array.

    Raises:
        AttributeError: *name* is absent.
        ValueError: *name* is present but unset.
    """
    value = _get_attribute(source, name)
    if value is None:
        raise ValueError(f"'{name}' is None; assign it before stepping the actuator.")
    return value


def _collect_custom_inputs(
    source: Any,
    declared: tuple[str, ...],
) -> dict[str, Any]:
    """Read declared values from *source* without validating them, keyed by attribute."""
    return {attribute: _get_attribute(source, attribute, None) for attribute in declared}


@functools.cache
def _input_container_class(name: str, frequencies: tuple[tuple[str, Model.AttributeFrequency | str], ...]) -> type:
    """Build a slotted dataclass exposing one field per name in *frequencies*, each defaulting to ``None``."""
    frequency_of = dict(frequencies)

    def get_attribute_frequency(self, attribute: str) -> Model.AttributeFrequency | str:
        """Get the frequency of an attribute.

        Args:
            attribute: Name of the attribute.

        Returns:
            The frequency of the attribute.

        Raises:
            KeyError: If the container has no attribute with this name.
        """
        if attribute not in frequency_of:
            raise KeyError(f"Attribute frequency of '{attribute}' is not known")
        return frequency_of[attribute]

    cls = make_dataclass(
        name,
        [(field, Any, None) for field in frequency_of],
        slots=True,
        namespace={"get_attribute_frequency": get_attribute_frequency},
    )
    cls.__doc__ = f"Arrays an actuator reads from ``{name}``: {', '.join(frequency_of)}."
    return cls


class Actuator:
    """Composed actuator: sensor → transmission → command interface → control → clamping → motor → transmission.

    An actuator reads from simulation state/control arrays, optionally
    measures its joint positions and velocities through a sensor (e.g.
    behind a backlash joint), maps its joints onto one actuator coordinate through a
    transmission (the joint itself by default), transforms the commands with
    a command interface (e.g. a command delay),
    computes effort via a control, applies clamping (effort limits, saturation,
    etc.), optionally turns it into the effort of a motor, and
    **accumulates** the result into the output array through the
    transmission.  The caller must zero the output array before stepping
    actuators.

    Usage::

        actuator = Actuator(
            indices=indices,
            control=ActuatorControlPD(kp=kp, kd=kd),
            command_interface=CommandInterfaceDelay(delay_steps=wp.array([5, 5], dtype=wp.int32), max_delay=5),
            clamping=[ClampingMaxEffort(max_effort=max_effort)],
        )

        # Simulation loop
        actuator.step(sim_state, sim_control, state_a, state_b, dt=0.01)

    Effort is computed explicitly by default (control law evaluated at the
    current state, zero-order hold over the step).
    """

    @dataclass
    class State:
        """Composed state for an :class:`Actuator`.

        Holds the command interface state and the control state.
        Clamping objects are stateless.
        """

        command_interface_state: CommandInterfaceBase.State | None = None
        """Command interface state, or ``None`` if there is no command interface or it is stateless."""
        control_state: ActuatorControlBase.State | None = None
        """Control-specific state, or ``None`` if stateless."""

        def __init__(
            self,
            delay_state: CommandInterfaceDelay.State | None = None,
            drive_state: ActuatorControlBase.State | None = None,
            *,
            command_interface_state: CommandInterfaceBase.State | None = None,
            control_state: ActuatorControlBase.State | None = None,
        ) -> None:
            """Initialize composed actuator state.

            Args:
                delay_state: Deprecated in Newton 1.9; use ``command_interface_state``.
                drive_state: Deprecated in Newton 1.9; use ``control_state``.
                command_interface_state: Command interface state, or ``None``.
                control_state: Control-specific state, or ``None`` if stateless.
            """
            if delay_state is not None:
                if command_interface_state is not None:
                    raise TypeError("Specify only one of 'command_interface_state' and deprecated 'delay_state'.")
                warnings.warn(_DELAY_STATE_DEPRECATION_MSG, NewtonDeprecationWarning, stacklevel=2)
                command_interface_state = delay_state
            if drive_state is not None:
                if control_state is not None:
                    raise TypeError("Specify only one of 'control_state' and deprecated 'drive_state'.")
                warnings.warn(_DRIVE_STATE_DEPRECATION_MSG, NewtonDeprecationWarning, stacklevel=2)
                control_state = drive_state

            self.command_interface_state = command_interface_state
            self.control_state = control_state

        @property
        def delay_state(self) -> CommandInterfaceDelay.State | None:
            """Deprecated alias for :attr:`command_interface_state` when it is an :class:`CommandInterfaceDelay` state.

            .. deprecated:: 1.9
                Use :attr:`command_interface_state` instead.
            """
            warnings.warn(_DELAY_STATE_DEPRECATION_MSG, NewtonDeprecationWarning, stacklevel=2)
            return (
                self.command_interface_state
                if isinstance(self.command_interface_state, CommandInterfaceDelay.State)
                else None
            )

        @delay_state.setter
        def delay_state(self, value: CommandInterfaceDelay.State | None) -> None:
            warnings.warn(_DELAY_STATE_DEPRECATION_MSG, NewtonDeprecationWarning, stacklevel=2)
            if self.command_interface_state is not None and not isinstance(
                self.command_interface_state, CommandInterfaceDelay.State
            ):
                if value is None:
                    return
                raise ValueError(
                    f"delay_state cannot replace the {type(self.command_interface_state).__qualname__} of this state"
                )
            self.command_interface_state = value

        @property
        def drive_state(self) -> ActuatorControlBase.State | None:
            """Deprecated alias for :attr:`control_state`.

            .. deprecated:: 1.9
                Use :attr:`control_state` instead.
            """
            warnings.warn(_DRIVE_STATE_DEPRECATION_MSG, NewtonDeprecationWarning, stacklevel=2)
            return self.control_state

        @drive_state.setter
        def drive_state(self, value: ActuatorControlBase.State | None) -> None:
            warnings.warn(_DRIVE_STATE_DEPRECATION_MSG, NewtonDeprecationWarning, stacklevel=2)
            self.control_state = value

        def reset(self, mask: wp.array[wp.bool] | None = None) -> None:
            """Reset composed state.

            Args:
                mask: Boolean mask of length N. ``True`` entries are reset.
                    ``None`` resets all.
            """
            if self.command_interface_state is not None:
                self.command_interface_state.reset(mask)
            if self.control_state is not None:
                self.control_state.reset(mask)

        def assign(self, other: Actuator.State) -> None:
            """Copy the state held by *other* into this one.

            A CUDA graph records buffer addresses rather than the caller's
            Python names. Assigning at the boundary of an odd-length captured
            region, in place of its final state swap, preserves the advanced
            state for the next replay::

                for i in range(steps):
                    control.joint_f.zero_()
                    actuator.step(state, control, state_0, state_1, dt=0.01)
                    if steps % 2 == 1 and i == steps - 1:
                        state_0.assign(state_1)
                    else:
                        state_0, state_1 = state_1, state_0

            Args:
                other: State to copy from.

            Raises:
                ValueError: The two states do not hold the same components.
                NotImplementedError: A custom state does not implement
                    assignment.
            """
            _assign_component_state(
                self.command_interface_state, other.command_interface_state, "command_interface_state"
            )
            _assign_component_state(self.control_state, other.control_state, "control_state")

    def __init__(
        self,
        indices: wp.array[wp.uint32] | wp.array2d[wp.uint32],
        control: ActuatorControlBase | None = None,
        delay: CommandInterfaceDelay | None = None,
        clamping: list[ClampingBase] | None = None,
        pos_indices: wp.array[wp.uint32] | wp.array2d[wp.uint32] | None = None,
        target_pos_indices: wp.array[wp.uint32] | None = None,
        effort_indices: wp.array[wp.uint32] | wp.array2d[wp.uint32] | None = None,
        state_pos_attr: str | None = "joint_q",
        state_vel_attr: str | None = "joint_qd",
        control_target_pos_attr: str | None = "joint_target_q",
        control_target_vel_attr: str | None = "joint_target_qd",
        control_feedforward_attr: str | None = "joint_act",
        control_output_attr: str = "joint_f",
        control_computed_output_attr: str | None = None,
        requires_grad: bool = False,
        *,
        command_interface: CommandInterfaceBase | None = None,
        drive: ActuatorControlBase | None = None,
        motor: MotorDC | None = None,
        sensor: ActuatorSensorBase | None = None,
        transmission: TransmissionBase | None = None,
        actuator_indices: wp.array[wp.uint32] | None = None,
        control_supply_voltage_attr: str = "actuator_supply_voltage",
        control_supply_current_attr: str = "actuator_supply_current",
        control_supply_conductance_attr: str = "actuator_supply_conductance",
        feedback_space: FeedbackSpace | str = FeedbackSpace.TRANSMISSION,
    ):
        """Initialize actuator.

        Args:
            indices: DOF indices of the joints each actuator drives into
                velocity-shaped arrays, or body indices for a body
                transmission such as :class:`~newton.actuators.TransmissionSite`,
                shape ``(N,)`` with one joint per
                actuator, or ``(joints, N)``: entry ``[j, i]`` is the DOF of
                the ``j``-th joint of actuator ``i``. The *transmission* reads
                the velocities through them. With more than one joint,
                a *transmission* other than
                :class:`~newton.actuators.TransmissionDirect` must map them
                onto one actuator coordinate.
            control: Control that computes effort without a motor, or duty with a motor.
            delay: Deprecated in Newton 1.9; pass the delay as
                ``command_interface`` instead.
            clamping: Clamps applied in list order. Their input_space must match
                the control output: EFFORT without a motor, DUTY with one.
            pos_indices: Indices of the same joints into coordinate-shaped
                arrays (positions = ``state.joint_q``), same shape as *indices*.
                Defaults to *indices*. Differs from *indices* when position
                and velocity arrays have different layouts (e.g.
                floating-base or ball-joint articulations). A 1-D array is
                the single-joint case.
            target_pos_indices: Indices into ``control.joint_target_q``, shape
                ``(N,)``. Defaults to row 0 of *pos_indices*, or to
                *actuator_indices* with per-actuator targets. Override for
                custom target buffers with a different index mapping.
            effort_indices: DOF or body indices into effort output arrays, same shape
                as *indices*; the *transmission* writes the effort through
                them. A 1-D array is the single-joint case. Defaults to
                *indices*.
            state_pos_attr: Attribute on sim_state for the positions of the
                joints or bodies the *transmission* maps, read through
                *pos_indices*. ``None`` reads none, and zero actuator
                positions, e.g. for feedforward alone. With
                :attr:`FeedbackSpace.ACTUATOR`, see *feedback_space*.
            state_vel_attr: Attribute on sim_state for the velocities of the
                joints or bodies the *transmission* maps, read through
                *indices*. ``None`` reads none, and zero actuator velocities.
                With :attr:`FeedbackSpace.ACTUATOR`, see *feedback_space*.
            control_target_pos_attr: Attribute on sim_control for target positions.
                ``None`` selects the default ``"joint_target_q"``.
            control_target_vel_attr: Attribute on sim_control for target velocities.
                ``None`` selects the default ``"joint_target_qd"``.
            control_feedforward_attr: Attribute on sim_control for feedforward effort. None to skip.

                With a *transmission* other than
                :class:`~newton.actuators.TransmissionDirect` or with
                :attr:`FeedbackSpace.ACTUATOR`, the targets and
                feedforward are per actuator, in actuator units, and read
                through *actuator_indices*: ``"joint_target_q"``,
                ``"joint_target_qd"`` and ``"joint_act"``, whether default or
                given, are replaced by ``"actuator_target_pos"``,
                ``"actuator_target_vel"`` and ``"actuator_feedforward"``.
            control_output_attr: Attribute on sim_control for clamped output effort.
            control_computed_output_attr: Attribute on sim_control for raw (pre-clamp)
                effort. With a motor, this is achieved motor effort after duty
                limiting and voltage conversion. None to skip writing it.
            requires_grad: Allocate intermediate arrays with gradient support
                for differentiable simulation.
            command_interface: Optional command interface that transforms the commands
                (targets and feedforward) before the control (e.g.
                :class:`CommandInterfaceDelay`).
            drive: Deprecated in Newton 1.9; pass the control as
                ``control`` instead.
            motor: Optional motor, applied after the clamping (e.g.
                :class:`~newton.actuators.MotorDC`). With a motor, the control
                computes signed duty. The actuator converts duty to motor
                voltage using the actual supply voltage.
            sensor: Optional sensor that measures the joint positions and
                velocities the *transmission* maps for the control, e.g. behind
                a backlash joint (:class:`~newton.actuators.ActuatorSensorEncoder`).
                ``None`` reads the joint positions and velocities directly.
                With :attr:`FeedbackSpace.ACTUATOR`, it measures the
                per-actuator positions and velocities, if its
                :attr:`~newton.actuators.ActuatorSensorBase.FEEDBACK_SPACES`
                include it.
            transmission: Optional transmission that maps the joints in
                *indices* onto one actuator position and velocity, which the
                control, clamps and motor read, and maps the
                actuator effort onto the DOFs in *effort_indices* (e.g.
                :class:`~newton.actuators.TransmissionFixed`). ``None`` uses
                :class:`~newton.actuators.TransmissionDirect`, which reads a
                single joint and applies the effort to it without scaling.
            actuator_indices: Index of each actuator into per-actuator arrays,
                i.e. arrays with one entry per actuator of the model rather
                than per DOF. Required when the motor draws from a power supply or
                for per-actuator targets, i.e. with a *transmission* other than
                :class:`~newton.actuators.TransmissionDirect` or with
                :attr:`FeedbackSpace.ACTUATOR`.
            control_supply_voltage_attr: Attribute on sim_control for the
                per-actuator supply voltage the motor reads from its power supply.
            control_supply_current_attr: Attribute on sim_control for the
                per-actuator current the motor draws from its power supply.
            control_supply_conductance_attr: Attribute on sim_control for the
                per-actuator slope of that current over the supply voltage.
            feedback_space: Space of the position and velocity the control,
                clamps and motor read. :attr:`FeedbackSpace.TRANSMISSION`
                (default) reads the joint or body state named by
                *state_pos_attr* and *state_vel_attr*, which the
                *transmission* maps onto the actuator coordinate.
                :attr:`FeedbackSpace.ACTUATOR` reads one position and velocity
                per actuator from sim_control through *actuator_indices*, e.g.
                a measured rotor speed; the *transmission* then only maps the
                effort. Like the targets, *state_pos_attr* and
                *state_vel_attr* then name sim_control attributes, and
                ``"joint_q"`` and ``"joint_qd"``, whether default or given,
                are replaced by ``"actuator_pos"`` and ``"actuator_vel"``.
        """
        if drive is not None:
            if control is not None:
                raise TypeError("Specify only one of 'control' and deprecated 'drive'.")
            warnings.warn(_DRIVE_KEYWORD_DEPRECATION_MSG, NewtonDeprecationWarning, stacklevel=2)
            control = drive
        if control is None:
            raise TypeError("Actuator() missing required argument: 'control'")
        if delay is not None:
            if command_interface is not None:
                raise TypeError("Specify only one of 'command_interface' and deprecated 'delay'.")
            warnings.warn(_DELAY_KEYWORD_DEPRECATION_MSG, NewtonDeprecationWarning, stacklevel=2)
            command_interface = delay

        self.indices = indices
        num_actuators = self._indices.shape[1]
        self.pos_indices = pos_indices if pos_indices is not None else self._indices
        self.sensor = sensor
        """Sensor measuring the joint positions and velocities before the transmission, or ``None``."""
        self.transmission = transmission if transmission is not None else TransmissionDirect()
        """Transmission mapping the joints in :attr:`indices` onto the actuator coordinate."""
        # With a transmission other than TransmissionDirect, the control compares
        # an actuator coordinate (e.g. the mean finger position 0.5 qL + 0.5 qR
        # of a gripper, or a motor angle behind a gear), so its target and
        # feedforward are per actuator too, read through actuator_indices.
        self.feedback_space = FeedbackSpace(feedback_space)
        """Space of the position and velocity the control, clamps and motor read."""
        self._actuator_space_targets = (
            not isinstance(self.transmission, TransmissionDirect) or self.feedback_space is FeedbackSpace.ACTUATOR
        )
        if self._actuator_space_targets and actuator_indices is None:
            reason = (
                "FeedbackSpace.ACTUATOR"
                if self.feedback_space is FeedbackSpace.ACTUATOR
                else type(self.transmission).__name__
            )
            raise ValueError(f"{reason} reads per-actuator targets, which requires actuator_indices")
        if target_pos_indices is None:
            target_pos_indices = actuator_indices if self._actuator_space_targets else _row0(self._pos_indices)
        self.target_pos_indices = target_pos_indices
        """Indices into the target position array, shape ``(N,)``."""
        self._target_vel_indices = actuator_indices if self._actuator_space_targets else _row0(self._indices)
        self.effort_indices = effort_indices if effort_indices is not None else self._indices
        self.actuator_indices = actuator_indices
        """Index of each actuator into per-actuator arrays, or ``None``."""
        if actuator_indices is not None and actuator_indices.shape != (num_actuators,):
            raise ValueError(f"actuator_indices shape {actuator_indices.shape} must be ({num_actuators},)")
        if self._pos_indices.shape != self._indices.shape:
            raise ValueError(
                f"pos_indices shape {self.pos_indices.shape} must match indices shape {self.indices.shape}"
            )
        if self.target_pos_indices.shape != (num_actuators,):
            raise ValueError(f"target_pos_indices shape {self.target_pos_indices.shape} must be ({num_actuators},)")
        if self._effort_indices.shape != self._indices.shape:
            raise ValueError(
                f"effort_indices shape {self.effort_indices.shape} must match indices shape {self.indices.shape}"
            )
        if self._indices.shape[0] > 1 and not self._actuator_space_targets:
            raise ValueError(
                f"indices has {self._indices.shape[0]} joints per actuator; add a transmission that maps them "
                "onto one actuator coordinate, e.g. TransmissionFixed"
            )
        if self._actuator_space_targets and control.custom_inputs:
            raise NotImplementedError(
                f"{type(control).__name__} declares custom inputs, which are indexed by DOF; "
                "the targets are per actuator, so they cannot be combined"
            )
        if sensor is not None and control.custom_inputs:
            raise NotImplementedError(
                f"{type(control).__name__} declares custom inputs, which are indexed by DOF; "
                f"{type(sensor).__name__} gives the control a measured buffer, so they cannot be combined"
            )
        if sensor is not None and self.feedback_space not in sensor.FEEDBACK_SPACES:
            raise NotImplementedError(f"{type(sensor).__name__} does not support {self.feedback_space!r}")
        if sensor is not None and (state_pos_attr is None or state_vel_attr is None):
            raise ValueError(
                f"{type(sensor).__name__} measures the state, which needs state_pos_attr and state_vel_attr"
            )
        self.control = control
        """Control computing the actuator output from the commands and the measured state."""
        self.command_interface = command_interface
        """Command interface transforming the commands before the control, or ``None``."""
        self.clamping = clamping or []
        _validate_spaces(control.output_space, (c.input_space for c in self.clamping), motor is not None)
        self.num_actuators = num_actuators

        self.state_pos_attr = state_pos_attr
        self.state_vel_attr = state_vel_attr
        if self.feedback_space is FeedbackSpace.ACTUATOR:
            self.state_pos_attr = _ACTUATOR_CONTROL_ATTRS.get(state_pos_attr, state_pos_attr)
            self.state_vel_attr = _ACTUATOR_CONTROL_ATTRS.get(state_vel_attr, state_vel_attr)
        # These used to default to None and resolve against the target layout.
        # Normalize so callers still passing None explicitly keep working
        # instead of tripping getattr() with a non-string name in step().
        self.control_target_pos_attr = "joint_target_q" if control_target_pos_attr is None else control_target_pos_attr
        self.control_target_vel_attr = "joint_target_qd" if control_target_vel_attr is None else control_target_vel_attr
        self.control_feedforward_attr = control_feedforward_attr
        if self._actuator_space_targets:
            self.control_target_pos_attr = _ACTUATOR_CONTROL_ATTRS.get(
                self.control_target_pos_attr, self.control_target_pos_attr
            )
            self.control_target_vel_attr = _ACTUATOR_CONTROL_ATTRS.get(
                self.control_target_vel_attr, self.control_target_vel_attr
            )
            if control_feedforward_attr is not None:
                self.control_feedforward_attr = _ACTUATOR_CONTROL_ATTRS.get(
                    control_feedforward_attr, control_feedforward_attr
                )
        self.control_output_attr = control_output_attr
        self.control_computed_output_attr = control_computed_output_attr
        self.motor = motor
        """Motor applied after the clamping, or ``None``."""
        for clamp in self.clamping:
            if isinstance(clamp, ClampingCurrentDuty):
                clamp._use_motor_parameters(motor)
        self.control_supply_voltage_attr = control_supply_voltage_attr
        self.control_supply_current_attr = control_supply_current_attr
        self.control_supply_conductance_attr = control_supply_conductance_attr
        self._uses_power_supply = motor is not None and motor.uses_power_supply
        if self._uses_power_supply and actuator_indices is None:
            raise ValueError(f"{type(motor).__name__} draws from a power supply, which requires actuator_indices")

        self.device = self._indices.device
        self.requires_grad = requires_grad
        self._computed_forces = wp.zeros(
            self.num_actuators, dtype=wp.float32, device=self.device, requires_grad=requires_grad
        )
        self._applied_forces = wp.zeros(
            self.num_actuators, dtype=wp.float32, device=self.device, requires_grad=requires_grad
        )
        self._control_output = self._supply_voltage = self._motor_voltage = None
        if motor is not None:
            self._control_output = wp.zeros(
                self.num_actuators, dtype=wp.float32, device=self.device, requires_grad=requires_grad
            )
            self._supply_voltage = wp.zeros(
                self.num_actuators, dtype=wp.float32, device=self.device, requires_grad=requires_grad
            )
            self._motor_voltage = wp.zeros(
                self.num_actuators, dtype=wp.float32, device=self.device, requires_grad=requires_grad
            )

        finalize_params = inspect.signature(control.finalize).parameters.values()
        if any(p.name == "requires_grad" or p.kind is inspect.Parameter.VAR_KEYWORD for p in finalize_params):
            control.finalize(self.device, self.num_actuators, requires_grad=requires_grad)
        else:
            control.finalize(self.device, self.num_actuators)
        self._sequential_indices = wp.array(np.arange(self.num_actuators, dtype=np.uint32), device=self.device)
        if self.feedback_space is FeedbackSpace.ACTUATOR and sensor is not None:
            self._actuator_rows = _as_rows(actuator_indices, "actuator_indices")
        self._zero_state = None
        if state_pos_attr is None or state_vel_attr is None:
            self._zero_state = wp.zeros(self.num_actuators, dtype=wp.float32, device=self.device)
        if command_interface is not None:
            command_interface.finalize(self.device, self.num_actuators, requires_grad=requires_grad)
        for clamp in self.clamping:
            clamp.finalize(self.device, self.num_actuators)
        if motor is not None:
            motor.finalize(self.device, self.num_actuators, requires_grad=requires_grad)
        if sensor is not None:
            sensor_joints = 1 if self.feedback_space is FeedbackSpace.ACTUATOR else self._pos_indices.shape[0]
            sensor.finalize(self.device, self.num_actuators, sensor_joints, requires_grad=requires_grad)
        self.transmission.finalize(
            self.device, self.num_actuators, self._effort_indices.shape[0], requires_grad=requires_grad
        )

        self.set_effort_mode_explicit()

    @property
    def indices(self) -> wp.array[wp.uint32] | wp.array2d[wp.uint32]:
        """DOF indices of the driven joints into velocity-shaped arrays.

        Shape ``(N,)`` when each actuator drives one joint, otherwise
        ``(joints, N)``. A reassigned array must have the same shape.
        """
        return self._indices_view

    @indices.setter
    def indices(self, value: wp.array[wp.uint32] | wp.array2d[wp.uint32]) -> None:
        rows = _as_rows(value, "indices")
        previous = getattr(self, "_indices", None)
        _check_reassigned_shape("indices", rows, previous)
        self._indices = rows
        self._indices_view = _as_view(rows)
        if previous is not None and not self._actuator_space_targets:
            self._target_vel_indices = _row0(rows)

    @property
    def pos_indices(self) -> wp.array[wp.uint32] | wp.array2d[wp.uint32]:
        """Indices of the driven joints into coordinate-shaped arrays, shaped like :attr:`indices`."""
        return self._pos_indices_view

    @pos_indices.setter
    def pos_indices(self, value: wp.array[wp.uint32] | wp.array2d[wp.uint32]) -> None:
        rows = _as_rows(value, "pos_indices")
        _check_reassigned_shape("pos_indices", rows, getattr(self, "_pos_indices", None))
        self._pos_indices = rows
        self._pos_indices_view = _as_view(self._pos_indices)

    @property
    def effort_indices(self) -> wp.array[wp.uint32] | wp.array2d[wp.uint32]:
        """DOF indices of the driven joints into effort output arrays, shaped like :attr:`indices`."""
        return self._effort_indices_view

    @effort_indices.setter
    def effort_indices(self, value: wp.array[wp.uint32] | wp.array2d[wp.uint32]) -> None:
        rows = _as_rows(value, "effort_indices")
        _check_reassigned_shape("effort_indices", rows, getattr(self, "_effort_indices", None))
        self._effort_indices = rows
        self._effort_indices_view = _as_view(self._effort_indices)

    def sim_state(self) -> Any:
        """Return an empty container with the fields this actuator reads from ``sim_state``.

        Every field is ``None`` until assigned; the caller owns the arrays.
        Fields hold references, so re-point them whenever the simulation swaps
        states. Re-pointing has no effect on an already-captured CUDA graph,
        which holds the pointers bound at capture time.

        Assigned arrays must be long enough for :attr:`pos_indices`,
        :attr:`indices` and the joints the :attr:`sensor` reads; their
        lengths are not checked.

        Returns:
            Container whose slots are the required ``sim_state`` attributes,
            with a ``get_attribute_frequency(name)`` method like
            :meth:`Model.get_attribute_frequency() <newton.Model.get_attribute_frequency>`.
        """
        frequencies = self._required_attributes.get("sim_state", {})
        return _input_container_class("sim_state", tuple(frequencies.items()))()

    def sim_control(self) -> Any:
        """Return an empty container with the fields this actuator reads from ``sim_control``.

        Target arrays must be long enough for :attr:`target_pos_indices` and
        row 0 of :attr:`indices` (or :attr:`actuator_indices` with a
        transmission other than :class:`TransmissionDirect` or with
        :attr:`FeedbackSpace.ACTUATOR`), and output
        arrays for :attr:`effort_indices`; their lengths are not checked.

        Returns:
            Container whose slots are the required ``sim_control`` attributes,
            with a ``get_attribute_frequency(name)`` method like
            :meth:`Control.get_attribute_frequency() <newton.Control.get_attribute_frequency>`.

        Note:
            Leaving the feedforward field unassigned means no feedforward term.
        """
        frequencies = self._required_attributes.get("sim_control", {})
        return _input_container_class("sim_control", tuple(frequencies.items()))()

    def register_custom_attributes(self, builder: ModelBuilder) -> None:
        """Register control inputs, per-actuator targets and power supply arrays as custom Newton Control attributes.

        :class:`~newton.ModelBuilder` calls this method automatically while
        finalizing its actuators. Every input declared by the control is
        registered as a ``wp.float32`` joint-DOF array on
        :class:`~newton.Control`. With a transmission other than
        :class:`TransmissionDirect` or with :attr:`FeedbackSpace.ACTUATOR`,
        the target and feedforward attributes are registered as per-actuator
        arrays, and with :attr:`FeedbackSpace.ACTUATOR` also
        :attr:`state_pos_attr` and :attr:`state_vel_attr`. When the motor draws from a power supply,
        :attr:`control_supply_voltage_attr`,
        :attr:`control_supply_current_attr` and
        :attr:`control_supply_conductance_attr` are registered as per-actuator
        arrays (:attr:`~newton.Model.AttributeFrequency.ACTUATOR` frequency).
        Registration allocates the arrays but does not populate or clear them;
        the caller must update the declared inputs before each actuator
        evaluation.

        This method is a Newton convenience. Other simulation engines should
        provide arrays with the same names through their ``sim_control``
        adapter instead.

        Args:
            builder: Newton model builder on which to register the attributes.
        """
        from ..sim.model import Model  # noqa: PLC0415

        frequencies = dict.fromkeys(self.control.custom_inputs, Model.AttributeFrequency.JOINT_DOF)
        if self._actuator_space_targets:
            for name in (self.control_target_pos_attr, self.control_target_vel_attr, self.control_feedforward_attr):
                if name is not None:
                    frequencies[name] = Model.AttributeFrequency.ACTUATOR
        if self.feedback_space is FeedbackSpace.ACTUATOR:
            for name in (self.state_pos_attr, self.state_vel_attr):
                if name is not None:
                    frequencies[name] = Model.AttributeFrequency.ACTUATOR
        if self._uses_power_supply:
            frequencies[self.control_supply_voltage_attr] = Model.AttributeFrequency.ACTUATOR
            frequencies[self.control_supply_current_attr] = Model.AttributeFrequency.ACTUATOR
            frequencies[self.control_supply_conductance_attr] = Model.AttributeFrequency.ACTUATOR
        for name, frequency in frequencies.items():
            builder.add_custom_attribute(
                builder.CustomAttribute(
                    name=name,
                    dtype=wp.float32,
                    frequency=frequency,
                    assignment=Model.AttributeAssignment.CONTROL,
                    default=0.0,
                )
            )

    @property
    def delay(self) -> CommandInterfaceDelay | None:
        """Deprecated alias for :attr:`interface` when it is an :class:`CommandInterfaceDelay`.

        .. deprecated:: 1.9
            Use :attr:`command_interface` instead.
        """
        warnings.warn(_DELAY_ATTRIBUTE_DEPRECATION_MSG, NewtonDeprecationWarning, stacklevel=2)
        return self.command_interface if isinstance(self.command_interface, CommandInterfaceDelay) else None

    @delay.setter
    def delay(self, value: CommandInterfaceDelay | None) -> None:
        warnings.warn(_DELAY_ATTRIBUTE_DEPRECATION_MSG, NewtonDeprecationWarning, stacklevel=2)
        if self.command_interface is not None and not isinstance(self.command_interface, CommandInterfaceDelay):
            if value is None:
                return
            raise ValueError(
                f"delay cannot replace the command interface {type(self.command_interface).__name__} of this actuator"
            )
        if value is not None:
            value.finalize(self.device, self.num_actuators, requires_grad=self.requires_grad)
        self.command_interface = value

    @property
    def drive(self) -> ActuatorControlBase:
        """Deprecated alias for :attr:`control`.

        .. deprecated:: 1.9
            Use :attr:`control` instead.
        """
        warnings.warn(_DRIVE_ATTRIBUTE_DEPRECATION_MSG, NewtonDeprecationWarning, stacklevel=2)
        return self.control

    # To achieve public API Actuator.ImplicitOptions.
    # Defining ImplicitOptions inside Actuator would create a circular import issue.
    ImplicitOptions = ImplicitOptions

    def set_effort_mode_implicit(
        self,
        response: JointSpaceResponse,
        options: Actuator.ImplicitOptions | None = None,
    ) -> None:
        """Switch effort computation to implicit mode.

        The control law is solved against the predicted end-of-step state
        before the solver runs. See :ref:`effort-modes` for details on the
        computation of effort in the implicit mode, its caveats, and its expected use.

        Args:
            response: :class:`~newton.actuators.JointSpaceResponse` supplying the
                coupled effective inverse mass [1/kg or 1/(kg·m²)]. Refresh it
                once per step before :meth:`step`.
            options: Solver options; defaults to :class:`Actuator.ImplicitOptions`.

        Raises:
            NotImplementedError: The actuator was built with ``requires_grad=True``,
                as the implicit solve is not differentiable, or has a motor or
                a transmission other than
                :class:`~newton.actuators.TransmissionDirect`, which the
                implicit solve does not model, :attr:`effort_indices`
                that differ from :attr:`indices`,
                :attr:`FeedbackSpace.ACTUATOR`, or a state attribute of ``None``.

        Warns:
            NewtonWarning: The actuator has a :attr:`sensor`. The control
                reads the measured state, while the solve uses the response
                of the actuated joint only, so the result is approximate.
                Unlike in explicit mode, the clamps read the measured
                velocity. With :class:`~newton.actuators.ActuatorSensorEncoder`, it is
                inaccurate while the output joint is not at its limit.
        """
        if self.feedback_space is FeedbackSpace.ACTUATOR or self.state_pos_attr is None or self.state_vel_attr is None:
            raise NotImplementedError(
                "Implicit actuation needs the joint state: it does not support FeedbackSpace.ACTUATOR "
                "or a state attribute of None, since the solve predicts joint velocities."
            )
        if self.requires_grad:
            raise NotImplementedError(
                "Implicit actuation is not differentiable: the Newton solve has no adjoint, "
                "and the neural controls open their own wp.Tape, which cannot nest inside "
                "an outer tape. Build the Actuator with requires_grad=False."
            )
        if self.motor is not None:
            raise NotImplementedError(f"Implicit actuation does not support the motor {type(self.motor).__name__}.")
        if not isinstance(self.transmission, TransmissionDirect):
            raise NotImplementedError(
                f"Implicit actuation does not support the transmission {type(self.transmission).__name__}."
            )
        if not np.array_equal(self._effort_indices.numpy(), self._indices.numpy()):
            raise NotImplementedError(
                "Implicit actuation requires effort_indices equal to indices: the solve predicts the "
                "velocity of the DOF the effort acts on."
            )
        if self.control.custom_inputs and type(self.control).prepare_implicit is ActuatorControlBase.prepare_implicit:
            raise NotImplementedError(
                f"{type(self.control).__name__} declares custom inputs but does not override prepare_implicit, "
                "so the implicit solve would ignore them."
            )
        if self.sensor is not None:
            warnings.warn(
                f"Implicit actuation with {type(self.sensor).__name__} predicts the measured state from the "
                "response of the actuated joint only, and its clamps read the measured velocity, so the result "
                "is approximate.",
                NewtonWarning,
                stacklevel=2,
            )
        self._effort_mode = _EffortModeImplicit(
            self.control,
            self.clamping,
            response,
            options,
            self.num_actuators,
            self.device,
            _row0(self._indices),
        )

    def set_effort_mode_explicit(self) -> None:
        """Switch effort computation back to the default explicit mode."""
        self._effort_mode = _EffortModeExplicit(
            self.control,
            self.motor,
            self.clamping,
            self.device,
            self._control_output,
            self._motor_voltage,
            self.requires_grad,
        )

    def is_stateful(self) -> bool:
        """Return True if the command interface or the control maintains internal state."""
        return (
            self.command_interface is not None and self.command_interface.is_stateful()
        ) or self.control.is_stateful()

    def is_graphable(self) -> bool:
        """Return True if all components can be captured in a CUDA graph.

        With ``requires_grad``, each step allocates fresh buffers, so capture
        also needs allocation during capture (Warp's CUDA memory pool).
        """
        if self.requires_grad and not is_graph_capture_allocation_enabled(self.device):
            return False
        return (
            (self.sensor is None or self.sensor.is_graphable())
            and (self.command_interface is None or self.command_interface.is_graphable())
            and self._effort_mode.is_graphable()
        )

    def state(self) -> Actuator.State | None:
        """Return a new composed state, or None if fully stateless."""
        if not self.is_stateful():
            return None
        return Actuator.State(
            command_interface_state=(
                self.command_interface.state(self.num_actuators, self.device)
                if self.command_interface is not None and self.command_interface.is_stateful()
                else None
            ),
            control_state=(self.control.state(self.num_actuators, self.device) if self.control.is_stateful() else None),
        )

    @property
    def _required_attributes(self) -> dict[str, dict[str, Model.AttributeFrequency | str]]:
        """Attributes this actuator reads with their frequencies, keyed by ``sim_state`` or ``sim_control``.

        Covers the standard arrays, the control's custom inputs and the power supply arrays of the motor.
        """
        from ..sim.model import Model  # noqa: PLC0415

        frequency = Model.AttributeFrequency
        power_supply_attrs = (
            [
                (self.control_supply_voltage_attr, frequency.ACTUATOR),
                (self.control_supply_current_attr, frequency.ACTUATOR),
                (self.control_supply_conductance_attr, frequency.ACTUATOR),
            ]
            if self._uses_power_supply
            else []
        )
        frequencies = TransmissionBase.Frequencies(*self.transmission.attribute_frequencies())
        pos_frequency, vel_frequency, output_frequency = (
            frequencies.positions,
            frequencies.velocities,
            frequencies.output,
        )
        state_attrs = [(name, pos_frequency) for name in self.transmission.custom_state_inputs]
        feedback_attrs = []
        if self.feedback_space is FeedbackSpace.ACTUATOR:
            feedback_attrs = [(self.state_pos_attr, frequency.ACTUATOR), (self.state_vel_attr, frequency.ACTUATOR)]
        else:
            state_attrs = [(self.state_pos_attr, pos_frequency), (self.state_vel_attr, vel_frequency), *state_attrs]
        target_frequencies = (
            (frequency.ACTUATOR,) * 3
            if self._actuator_space_targets
            else (frequency.JOINT_COORD, frequency.JOINT_DOF, frequency.JOINT_DOF)
        )
        control_attrs = [
            (self.control_target_pos_attr, target_frequencies[0]),
            (self.control_target_vel_attr, target_frequencies[1]),
            (self.control_feedforward_attr, target_frequencies[2]),
            (self.control_output_attr, output_frequency),
            (self.control_computed_output_attr, output_frequency),
            *((name, frequency.JOINT_DOF) for name in self.control.custom_inputs),
            *power_supply_attrs,
            *feedback_attrs,
        ]
        state_attrs = [(a, f) for a, f in state_attrs if a is not None]
        required = {"sim_state": state_attrs, "sim_control": [(a, f) for a, f in control_attrs if a is not None]}
        return {source: dict(attrs) for source, attrs in required.items() if attrs}

    def step(
        self,
        sim_state: Any,
        sim_control: Any,
        current_act_state: Actuator.State | None = None,
        next_act_state: Actuator.State | None = None,
        dt: float | None = None,
        *,
        bias_force: wp.array[float] | None = None,
    ) -> None:
        """Execute one control step.

        0. **Sensor and transmission state** — the optional sensor
           measures the joint positions and velocities, and the
           transmission maps them onto the actuator position and velocity,
           which the control reads. In explicit mode, the clamps and motor
           read the actuator velocity of the simulated joints. With
           :attr:`FeedbackSpace.ACTUATOR`, the actuator reads one position
           and velocity per actuator from ``sim_control`` instead, and the
           transmission does not map the state.
        1. **Command interface** — transforms the targets and feedforward, e.g.
           reads delayed targets from ``current_state``.
        2. **Supply voltage** — the motor selects fixed or power-supply voltage
           for duty clamping and conversion to motor voltage.
        3. **Control** — raw effort into ``_computed_forces`` (explicit control
           law, or the implicit end-of-step solve). With a motor, the control
           writes signed duty into ``_control_output``.
        4. **Clamping** — bounded effort into ``_applied_forces``. Explicit
           clamps after the control law; implicit enforces them inside the
           solve.
        5. **Motor** — convert duty to motor voltage, then compute effort. A motor that
           draws from a power supply writes the current it draws.
        6. **Transmission** — map the applied (and optionally computed)
           actuator effort onto the DOFs in :attr:`effort_indices` and
           *accumulate* it into the output arrays.  The caller must zero the output
           (e.g. ``control.joint_f.zero_()``) before looping over actuators.
        7. **State updates** — write the control's ``next_state``, then the
           command interface's (e.g. push the current targets into the delay
           buffer).

        Args:
            sim_state: Object or mapping carrying the arrays named by
                :attr:`state_pos_attr` and :attr:`state_vel_attr`, plus the
                transmission's custom state inputs. Build one
                with :meth:`sim_state`.
            sim_control: Object or mapping carrying the target and output
                arrays, plus the control's custom inputs, the power supply arrays
                of the motor and, with :attr:`FeedbackSpace.ACTUATOR`,
                :attr:`state_pos_attr` and :attr:`state_vel_attr`. Build one
                with :meth:`sim_control`.
            current_act_state: Current composed state (None if stateless).
            next_act_state: Next composed state (None if stateless).
            dt: Timestep [s].
            bias_force: Optional per-DOF bias force ``C qd + g`` of the
                manipulator equation ``tau = M qdd + bias_force``, indexed like
                ``joint_qd`` [N or N·m, depending on joint type]: the force the
                joints need to hold still against Coriolis and gravity. The
                step itself applies ``-bias_force``. For example
                ``gravity_force + coriolis_force`` from
                :func:`~newton.eval_inverse_dynamics_passive`. Used only in
                implicit mode, where the predicted end-of-step velocity becomes
                ``qd + A (p - dt bias_force)``. Explicit mode ignores it.
                ``None`` (default) leaves the prediction ``qd + A p``.
                For free and distance joints the entries are a wrench at the
                child CoM in the world frame, like ``joint_f``. The step
                rotates it into the joint's parent frame, the frame of ``A``,
                using ``sim_state.body_q``.
        """
        if self.is_stateful() and (current_act_state is None or next_act_state is None):
            raise ValueError(
                "Stateful actuator requires both current_act_state and next_act_state; create them via actuator.state()"
            )

        positions = velocities = None
        if self.feedback_space is FeedbackSpace.TRANSMISSION:
            if self.state_pos_attr is not None:
                positions = _require_array(sim_state, self.state_pos_attr)
            if self.state_vel_attr is not None:
                velocities = _require_array(sim_state, self.state_vel_attr)

        target_pos = _require_array(sim_control, self.control_target_pos_attr)
        target_vel = _require_array(sim_control, self.control_target_vel_attr)
        feedforward = None
        if self.control_feedforward_attr is not None:
            feedforward = _get_attribute(sim_control, self.control_feedforward_attr, None)

        computed_forces, applied_forces, supply_voltage = (
            self._computed_forces,
            self._applied_forces,
            self._supply_voltage,
        )
        if self.requires_grad:
            computed_forces, applied_forces = wp.empty_like(computed_forces), wp.empty_like(applied_forces)
            if supply_voltage is not None:
                supply_voltage = wp.empty_like(supply_voltage)

        # --- 0. Sensor and transmission state: actuator position and velocity ---
        # Two velocities exist. The control models the firmware, so it reads the
        # measured velocity: the sensor's, mapped by the transmission. The
        # clamps and the motor model physics (e.g. back-EMF), so they read the
        # velocity of the simulated joints, mapped by the transmission. Without
        # a sensor both are the same; with one, the transmission maps the
        # measured state for the control and the simulated state for the motor.
        if self.feedback_space is FeedbackSpace.ACTUATOR:
            actuator_positions = actuator_velocities = self._zero_state
            actuator_pos_indices = actuator_vel_indices = self._sequential_indices
            if self.state_pos_attr is not None:
                actuator_positions = _require_array(sim_control, self.state_pos_attr)
                actuator_pos_indices = self.actuator_indices
            if self.state_vel_attr is not None:
                actuator_velocities = _require_array(sim_control, self.state_vel_attr)
                actuator_vel_indices = self.actuator_indices
            motor_velocities, motor_vel_indices = actuator_velocities, actuator_vel_indices
            if self.sensor is not None:
                actuator_positions, actuator_pos_indices, actuator_velocities, actuator_vel_indices = (
                    self.sensor.compute(
                        actuator_positions,
                        actuator_velocities,
                        self._actuator_rows,
                        self._actuator_rows,
                        device=self.device,
                    )
                )
                actuator_pos_indices, actuator_vel_indices = _row0(actuator_pos_indices), _row0(actuator_vel_indices)
        elif self.sensor is None:
            actuator_positions = actuator_velocities = self._zero_state
            actuator_pos_indices = actuator_vel_indices = self._sequential_indices
            if positions is not None or velocities is not None:
                mapped_positions, mapped_pos_indices, mapped_velocities, mapped_vel_indices = (
                    self.transmission.compute_state(
                        positions, velocities, self._pos_indices, self._indices, device=self.device
                    )
                )
                if positions is not None:
                    actuator_positions, actuator_pos_indices = mapped_positions, mapped_pos_indices
                if velocities is not None:
                    actuator_velocities, actuator_vel_indices = mapped_velocities, mapped_vel_indices
            motor_velocities, motor_vel_indices = actuator_velocities, actuator_vel_indices
        else:
            measured_positions, measured_pos_indices, measured_velocities, measured_vel_indices = self.sensor.compute(
                positions, velocities, self._pos_indices, self._indices, device=self.device
            )
            actuator_positions, actuator_pos_indices, actuator_velocities, actuator_vel_indices = (
                self.transmission.compute_state(
                    measured_positions,
                    measured_velocities,
                    measured_pos_indices,
                    measured_vel_indices,
                    device=self.device,
                )
            )
            motor_velocities, motor_vel_indices = self.transmission.compute_velocity(
                positions, velocities, self._pos_indices, self._indices, device=self.device
            )

        # --- 1. Command interface (read from current_state) ---
        orig_target_pos, orig_target_vel, orig_feedforward = target_pos, target_vel, feedforward
        target_pos_indices, target_vel_indices = self.target_pos_indices, self._target_vel_indices
        if self.command_interface is not None:
            target_pos, target_vel, feedforward = self.command_interface.compute(
                orig_target_pos,
                orig_target_vel,
                orig_feedforward,
                self.target_pos_indices,
                self._target_vel_indices,
                current_act_state.command_interface_state if current_act_state else None,
                dt,
            )
            target_pos_indices = target_vel_indices = self._sequential_indices

        # --- 2. Supply voltage from the motor ---
        power_supply_voltage = supply_current = supply_conductance = None
        if self._uses_power_supply:
            power_supply_voltage = _require_array(sim_control, self.control_supply_voltage_attr)
            supply_current = _require_array(sim_control, self.control_supply_current_attr)
            supply_conductance = _require_array(sim_control, self.control_supply_conductance_attr)
        if self.motor is not None:
            self.motor.compute_supply_voltage(
                power_supply_voltage, self.actuator_indices, supply_voltage, device=self.device
            )

        # --- 3-5. Effort mode: control, clamps, optional motor ---
        control_state = current_act_state.control_state if current_act_state else None
        custom_inputs = _collect_custom_inputs(sim_control, self.control.custom_inputs)
        output_forces = self._effort_mode.compute_force(
            sim_state,
            actuator_positions,
            actuator_velocities,
            target_pos,
            target_vel,
            feedforward,
            actuator_pos_indices,
            actuator_vel_indices,
            target_pos_indices,
            target_vel_indices,
            computed_forces,
            applied_forces,
            control_state,
            dt,
            custom_inputs,
            bias_force,
            supply_voltage,
            supply_current,
            self.actuator_indices,
            motor_velocities,
            motor_vel_indices,
            supply_conductance=supply_conductance,
        )

        # --- 6. Transmission: map effort onto the output DOFs ---
        applied_output = _require_array(sim_control, self.control_output_attr)
        computed_output = None
        if (
            self.control_computed_output_attr is not None
            and self.control_computed_output_attr != self.control_output_attr
        ):
            computed_output = _require_array(sim_control, self.control_computed_output_attr)
        transmission_kwargs = {}
        if self.transmission.custom_state_inputs:
            transmission_kwargs["custom_state_inputs"] = _collect_custom_inputs(
                sim_state, self.transmission.custom_state_inputs
            )
        self.transmission.compute(
            positions,
            velocities,
            self._pos_indices,
            self._indices,
            output_forces,
            computed_forces,
            self._effort_indices,
            applied_output,
            computed_output,
            device=self.device,
            **transmission_kwargs,
        )

        # --- 7. State updates (write to next_state) ---
        if self.control.is_stateful():
            self.control.update_state(
                current_act_state.control_state,
                next_act_state.control_state,
            )
        if self.command_interface is not None:
            self.command_interface.update_state(
                orig_target_pos,
                orig_target_vel,
                orig_feedforward,
                self.target_pos_indices,
                self._target_vel_indices,
                current_act_state.command_interface_state if current_act_state else None,
                next_act_state.command_interface_state if next_act_state else None,
            )
