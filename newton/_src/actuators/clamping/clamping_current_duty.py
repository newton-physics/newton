# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from enum import StrEnum
from typing import Any, ClassVar

import warp as wp

from ..space import OutputSpace
from .base import ClampingBase


@wp.func
def _winding_voltage_window(
    speed: float, max_current: float, kt: float, resistance: float, motor_kt: float, motor_resistance: float
) -> wp.vec2:
    """Voltage bounds shared by the electrical solve and the final duty clamp."""
    if kt == 0.0:
        kt = motor_kt
    if resistance == 0.0:
        resistance = motor_resistance
    back_emf = kt * speed
    span = resistance * max_current
    return wp.vec2(back_emf - span, back_emf + span)


@wp.kernel
def _current_duty_clamp_kernel(
    velocities: wp.array[float],
    vel_indices: wp.array[wp.uint32],
    voltage_estimate: wp.array[float],
    max_current: wp.array[float],
    max_duty: wp.array[float],
    min_voltage_estimate: wp.array[float],
    kt_estimate: wp.array[float],
    resistance_estimate: wp.array[float],
    motor_kt: wp.array[float],
    motor_resistance: wp.array[float],
    src: wp.array[float],
    dst: wp.array[float],
):
    i = wp.tid()
    duty = src[i]
    voltage = voltage_estimate[i]
    if max_current[i] > 0.0 and voltage > min_voltage_estimate[i]:
        window = _winding_voltage_window(
            velocities[vel_indices[i]],
            max_current[i],
            kt_estimate[i],
            resistance_estimate[i],
            motor_kt[i],
            motor_resistance[i],
        )
        duty = wp.clamp(duty, window[0] / voltage, window[1] / voltage)
    dst[i] = wp.clamp(duty, -max_duty[i], max_duty[i])


@wp.kernel
def _current_duty_slope_kernel(
    supply_voltage: wp.array[float],
    max_duty: wp.array[float],
    follows_supply: int,
    src_duty: wp.array[float],
    dst_duty: wp.array[float],
    src_slope: wp.array[float],
    dst_slope: wp.array[float],
):
    i = wp.tid()
    duty = dst_duty[i]
    slope = float(0.0)
    if duty == src_duty[i]:
        slope = src_slope[i]
    elif follows_supply != 0 and wp.abs(duty) < max_duty[i]:
        # The window holds the winding voltage duty * V fixed.
        slope = -duty / supply_voltage[i]
    dst_slope[i] = slope


class ClampingCurrentDuty(ClampingBase):
    r"""Limit signed duty using a DC-motor current estimate, then ``max_duty``.

    Input and output are dimensionless duty commands. For a voltage
    estimate ``V > min_voltage_estimate``, the current-derived duty window is::

        lower = (kt_estimate * velocity - resistance_estimate * max_current) / V
        upper = (kt_estimate * velocity + resistance_estimate * max_current) / V
        duty = clamp(requested_duty, lower, upper)
        duty = clamp(duty, -max_duty, max_duty)

    ``voltage_source`` explicitly selects the estimate: ``INPUT`` reads the
    supplied voltage; ``NOMINAL`` uses ``voltage_estimate``. The actuator
    separately uses actual supply voltage to convert the resulting duty into
    motor voltage. This clamp never performs that conversion.

    ``kt_estimate`` and ``resistance_estimate`` are the firmware's estimates of
    the motor parameters. By default they are the motor's own ``kt`` and
    ``resistance`` arrays; set them to model firmware estimates that differ
    from the physical motor. A zero entry uses the motor's value for that slot.

    A zero ``max_current`` disables the current window. An estimated voltage at or below
    ``min_voltage_estimate`` also skips it, avoiding division by a near-zero voltage. This
    threshold does not change the actual voltage delivered to the motor.
    The duty bound ``[-max_duty, max_duty]`` always applies and takes precedence
    over the current window. Overspeed or an inaccurate voltage estimate can therefore
    cause motor current to exceed the limit.
    This is a quasi-static current estimate, not an inductive current controller.
    """

    class VoltageSource(StrEnum):
        """Voltage used by the firmware's current estimate."""

        INPUT = "input"
        """Read the supplied voltage array."""
        NOMINAL = "nominal"
        """Use the configured ``voltage_estimate``, independently of the live supply."""

    input_space = OutputSpace.DUTY

    SHARED_PARAMS: ClassVar[set[str]] = {"voltage_source"}

    @classmethod
    def resolve_arguments(cls, args: dict[str, Any]) -> dict[str, Any]:
        source = cls.VoltageSource(args.get("voltage_source", cls.VoltageSource.INPUT))
        resolved = {
            "max_current": args.get("max_current", 0.0),
            "max_duty": args.get("max_duty", 1.0),
            "min_voltage_estimate": args.get("min_voltage_estimate", 1.0e-6),
            "voltage_source": source,
        }
        if source is cls.VoltageSource.NOMINAL:
            nominal = args.get("voltage_estimate")
            if nominal is None or not 0.0 < nominal < float("inf"):
                raise ValueError("NOMINAL voltage_source requires a finite, positive voltage_estimate")
            resolved["voltage_estimate"] = nominal
        elif "voltage_estimate" in args:
            raise ValueError("voltage_estimate requires voltage_source=NOMINAL; INPUT uses the supplied voltage")
        if resolved["max_current"] < 0.0:
            raise ValueError(f"max_current must be non-negative, got {resolved['max_current']}")
        if not 0.0 <= resolved["max_duty"] <= 1.0:
            raise ValueError(f"max_duty must be in [0, 1], got {resolved['max_duty']}")
        if not 0.0 < resolved["min_voltage_estimate"] < float("inf"):
            raise ValueError("min_voltage_estimate must be finite and positive")
        for name in ("kt_estimate", "resistance_estimate"):
            value = args.get(name)
            if value is None:
                continue
            if not 0.0 < value < float("inf"):
                raise ValueError(f"{name} must be finite and positive")
            resolved[name] = value
        return resolved

    def __init__(
        self,
        max_current: wp.array[float],
        *,
        kt_estimate: wp.array[float] | None = None,
        resistance_estimate: wp.array[float] | None = None,
        max_duty: wp.array[float] | None = None,
        voltage_source: VoltageSource = VoltageSource.INPUT,
        voltage_estimate: wp.array[float] | None = None,
        min_voltage_estimate: wp.array[float] | None = None,
    ):
        """Initialize current estimation and duty limits.

        Args:
            max_current: Current limit [A], shape (N,). Zero disables it.
            kt_estimate: Firmware estimate of the motor torque constant [N/A or N·m/A], shape (N,).
                ``None`` uses the motor's ``kt``.
            resistance_estimate: Firmware estimate of the motor winding resistance [Ω], shape (N,).
                ``None`` uses the motor's ``resistance``.
            max_duty: Largest duty magnitude in [0, 1], shape (N,). Defaults to 1 per slot.
            voltage_source: Select supplied or nominal voltage for the current
                estimate. Shared by all slots in this component.
            voltage_estimate: Positive firmware voltage estimate [V], shape (N,).
                Required in NOMINAL mode and rejected in INPUT mode. As with
                other batched parameters, scalar values are validated by
                resolve_arguments before construction; this constructor checks shapes.
            min_voltage_estimate: Positive voltage threshold [V], shape (N,). Defaults to
                1e-6 V per slot. Skip the current window when the selected
                voltage estimate is at or below this threshold; still bound duty.

        Raises:
            ValueError: Invalid source, missing or unused voltage estimate,
                or inconsistent array shapes.
        """
        self.voltage_source = self.VoltageSource(voltage_source)
        """Source of the firmware's voltage estimate."""
        if self.voltage_source is self.VoltageSource.NOMINAL and voltage_estimate is None:
            raise ValueError("NOMINAL voltage_source requires voltage_estimate")
        if self.voltage_source is self.VoltageSource.INPUT and voltage_estimate is not None:
            raise ValueError("voltage_estimate requires voltage_source=NOMINAL")
        self.voltage_estimate = voltage_estimate
        """Firmware voltage estimate [V], shape (N,), or None in INPUT mode."""
        self.max_current = max_current
        """Current limit [A], shape (N,); zero disables current limiting."""
        self.max_duty = (
            wp.full(max_current.shape, 1.0, dtype=float, device=max_current.device) if max_duty is None else max_duty
        )
        """Largest duty magnitude, shape (N,)."""
        self.min_voltage_estimate = (
            wp.full(max_current.shape, 1.0e-6, dtype=float, device=max_current.device)
            if min_voltage_estimate is None
            else min_voltage_estimate
        )
        """Minimum voltage estimate for applying the current window [V], shape (N,)."""
        self.kt_estimate = kt_estimate
        """Firmware estimate of the motor torque constant [N/A or N·m/A], shape (N,); the motor's ``kt`` by default."""
        self.resistance_estimate = resistance_estimate
        """Firmware estimate of the motor winding resistance [Ω], shape (N,); the motor's ``resistance`` by default."""
        self._motor = None
        for name in ("kt_estimate", "resistance_estimate", "max_duty", "voltage_estimate", "min_voltage_estimate"):
            value = getattr(self, name)
            if value is not None and value.shape != max_current.shape:
                raise ValueError(f"{name} shape {value.shape} must match max_current shape {max_current.shape}")

    @staticmethod
    def _complete_estimates(args: list[dict[str, Any]], motor_args: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Fill estimates some actuators of a group left unset with their motor's values.

        A group where no actuator sets an estimate keeps it unset, so it shares the motor's array.
        """
        for name in ("kt_estimate", "resistance_estimate"):
            if any(name in a for a in args) and not all(name in a for a in args):
                args = [a if name in a else {**a, name: 0.0} for a in args]
        return args

    def _use_motor_parameters(self, motor) -> None:
        """Share the motor's ``kt`` and ``resistance`` arrays for estimates left unset."""
        self._motor = motor
        if self.kt_estimate is None:
            self.kt_estimate = motor.kt
        if self.resistance_estimate is None:
            self.resistance_estimate = motor.resistance

    def modify_forces(
        self,
        src_forces: wp.array[float],
        dst_forces: wp.array[float],
        positions: wp.array[float],
        velocities: wp.array[float],
        pos_indices: wp.array[wp.uint32],
        vel_indices: wp.array[wp.uint32],
        device: wp.Device | None = None,
        *,
        supply_voltage: wp.array[float] | None = None,
    ) -> None:
        """Read signed duty from src_forces and write limited duty to dst_forces.

        Both buffers have shape (N,) and are dimensionless. INPUT mode reads
        the supplied supply_voltage array.
        NOMINAL mode needs no runtime voltage input. See the base method for
        the remaining arguments.

        Raises:
            ValueError: INPUT mode has no voltage array, or its shape does not
                match the actuator slots. There is no fallback to voltage_estimate.
                Also raised when an estimate is unset outside an actuator with a motor.
        """
        if self.voltage_source is self.VoltageSource.NOMINAL:
            estimate = self.voltage_estimate
        else:
            estimate = supply_voltage
            if estimate is None:
                raise ValueError("INPUT voltage_source requires a supplied voltage array")
        if estimate.shape != self.max_current.shape:
            raise ValueError(f"Voltage shape {estimate.shape} must match max_current shape {self.max_current.shape}")
        if self.kt_estimate is None or self.resistance_estimate is None:
            raise ValueError(
                "kt_estimate and resistance_estimate are required unless the clamp belongs to an Actuator with a motor"
            )
        motor = self._motor
        wp.launch(
            kernel=_current_duty_clamp_kernel,
            dim=len(src_forces),
            inputs=[
                velocities,
                vel_indices,
                estimate,
                self.max_current,
                self.max_duty,
                self.min_voltage_estimate,
                self.kt_estimate,
                self.resistance_estimate,
                motor.kt if motor else self.kt_estimate,
                motor.resistance if motor else self.resistance_estimate,
                src_forces,
            ],
            outputs=[dst_forces],
            device=device,
        )

    def modify_duty_slope(
        self,
        src_duty: wp.array[float],
        dst_duty: wp.array[float],
        src_slope: wp.array[float],
        dst_slope: wp.array[float],
        supply_voltage: wp.array[float],
        velocities: wp.array[float],
        vel_indices: wp.array[wp.uint32],
        device: wp.Device | None = None,
    ) -> None:
        """In INPUT mode, an active current window holds the winding voltage, so duty falls as ``-duty / V``.

        See :meth:`ClampingBase.modify_duty_slope <newton.actuators.ClampingBase.modify_duty_slope>`.
        """
        wp.launch(
            _current_duty_slope_kernel,
            dim=len(src_duty),
            inputs=[
                supply_voltage,
                self.max_duty,
                int(self.voltage_source is self.VoltageSource.INPUT),
                src_duty,
                dst_duty,
                src_slope,
            ],
            outputs=[dst_slope],
            device=device,
        )
