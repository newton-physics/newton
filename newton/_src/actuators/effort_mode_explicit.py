# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Explicit effort mode: control law at the current state, then clamps and the optional motor."""

from __future__ import annotations

from typing import Any

import warp as wp

from .clamping.base import ClampingBase
from .controls.base import ActuatorControlBase
from .motor_dc import MotorDC


@wp.kernel
def _duty_to_voltage_kernel(duty: wp.array[float], supply_voltage: wp.array[float], voltage: wp.array[float]):
    i = wp.tid()
    voltage[i] = wp.clamp(duty[i], -1.0, 1.0) * wp.max(supply_voltage[i], 0.0)


class _EffortModeExplicit:
    """Explicit effort mode: control law at the current state, then clamps and the optional motor."""

    def __init__(
        self,
        control: ActuatorControlBase,
        motor: MotorDC | None,
        clamping: list[ClampingBase],
        device: wp.Device,
        control_output: wp.array[float] | None = None,
        motor_voltage: wp.array[float] | None = None,
        requires_grad: bool = False,
    ):
        self._control = control
        self._motor = motor
        self._clamping = clamping
        self._device = device
        self._control_output = control_output
        self._motor_voltage = motor_voltage
        self._requires_grad = requires_grad
        self._trial = None

    def is_graphable(self) -> bool:
        return self._control.is_graphable() and (self._motor is None or self._motor.is_graphable())

    def compute_force(
        self,
        sim_state: Any,
        positions: wp.array[float],
        velocities: wp.array[float],
        target_pos: wp.array[float],
        target_vel: wp.array[float],
        feedforward: wp.array[float] | None,
        pos_indices: wp.array[wp.uint32],
        vel_indices: wp.array[wp.uint32],
        target_pos_indices: wp.array[wp.uint32],
        target_vel_indices: wp.array[wp.uint32],
        computed_forces: wp.array[float],
        applied_forces: wp.array[float] | None,
        control_state: ActuatorControlBase.State | None,
        dt: float | None,
        custom_inputs: dict[str, Any] | None = None,
        bias_force: wp.array[float] | None = None,
        motor_velocities: wp.array[float] | None = None,
        motor_vel_indices: wp.array[wp.uint32] | None = None,
    ) -> wp.array[float]:
        """Return raw duty for a motor, or clamped effort for an effort control."""
        if motor_velocities is None:
            motor_velocities, motor_vel_indices = velocities, vel_indices
        control_output = self._control_output
        if self._requires_grad and self._motor is not None:
            control_output = wp.empty_like(control_output)
        compute_kwargs: dict[str, Any] = {"device": self._device}
        if self._control.custom_inputs:
            compute_kwargs["custom_inputs"] = custom_inputs
        self._control.compute(
            positions,
            velocities,
            target_pos,
            target_vel,
            feedforward,
            pos_indices,
            vel_indices,
            target_pos_indices,
            target_vel_indices,
            computed_forces if self._motor is None else control_output,
            control_state,
            dt,
            **compute_kwargs,
        )
        if self._motor is not None:
            return control_output
        return self._clamp(computed_forces, applied_forces, positions, motor_velocities, pos_indices, motor_vel_indices)

    def _clamp(self, forces, applied, positions, velocities, pos_indices, vel_indices, supply_voltage=None):
        for clamp in self._clamping:
            kwargs = {"supply_voltage": supply_voltage} if self._motor is not None else {}
            clamp.modify_forces(
                forces, applied, positions, velocities, pos_indices, vel_indices, self._device, **kwargs
            )
            forces = applied
        return forces

    def apply_duty(self, step, supply_voltage, actuator_indices, supply_current, supply_conductance, scale):
        """Apply the firmware clamps and the motor at the same bus voltage."""
        duty = self._clamp(
            step.output,
            step.applied,
            step.positions,
            step.motor_velocities,
            step.pos_indices,
            step.motor_vel_indices,
            supply_voltage,
        )
        motor_voltage = wp.empty_like(self._motor_voltage) if self._requires_grad else self._motor_voltage
        wp.launch(
            _duty_to_voltage_kernel,
            dim=len(duty),
            inputs=[duty, supply_voltage],
            outputs=[motor_voltage],
            device=self._device,
        )
        kwargs = {"supply_current_scale": scale} if scale is not None else {}
        self._motor.compute(
            motor_voltage,
            step.computed,
            step.motor_velocities,
            step.motor_vel_indices,
            supply_voltage,
            actuator_indices,
            supply_current,
            device=self._device,
            supply_conductance=supply_conductance,
            **kwargs,
        )
        return step.computed

    def supply_load(self, step, supply_voltage, actuator_indices, supply_current, supply_conductance):
        """Report the supply current and its slope over the supply voltage at a trial voltage, without applying it."""
        n = len(step.output)
        if self._requires_grad:
            duties = [wp.empty(n, dtype=float, device=self._device, requires_grad=True) for _ in self._clamping]
            slopes = [wp.empty(n, dtype=float, device=self._device, requires_grad=True) for _ in self._clamping]
            zero = wp.zeros(n, dtype=float, device=self._device)
            motor_voltage = wp.empty(n, dtype=float, device=self._device, requires_grad=True)
            forces = wp.empty(n, dtype=float, device=self._device, requires_grad=True)
        else:
            if self._trial is None:
                pair = [wp.empty(n, dtype=float, device=self._device) for _ in range(4)]
                self._trial = (pair[:2], pair[2:], wp.zeros(n, dtype=float, device=self._device))
            duties, slopes, zero = self._trial
            duties = [duties[k % 2] for k in range(len(self._clamping))]
            slopes = [slopes[k % 2] for k in range(len(self._clamping))]
            motor_voltage, forces = self._motor_voltage, step.computed
        duty, slope = step.output, zero
        for clamp, clamped, clamped_slope in zip(self._clamping, duties, slopes, strict=True):
            clamp.modify_forces(
                duty,
                clamped,
                step.positions,
                step.motor_velocities,
                step.pos_indices,
                step.motor_vel_indices,
                self._device,
                supply_voltage=supply_voltage,
            )
            clamp.modify_duty_slope(
                duty,
                clamped,
                slope,
                clamped_slope,
                supply_voltage,
                step.motor_velocities,
                step.motor_vel_indices,
                self._device,
            )
            duty, slope = clamped, clamped_slope
        wp.launch(
            _duty_to_voltage_kernel,
            dim=n,
            inputs=[duty, supply_voltage],
            outputs=[motor_voltage],
            device=self._device,
        )
        self._motor.compute(
            motor_voltage,
            forces,
            step.motor_velocities,
            step.motor_vel_indices,
            supply_voltage,
            actuator_indices,
            supply_current,
            device=self._device,
            supply_conductance=supply_conductance,
            duty_slope=slope,
        )
