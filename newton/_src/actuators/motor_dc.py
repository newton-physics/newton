# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Any, ClassVar

import warp as wp


@wp.kernel
def _motor_dc_supply_voltage_kernel(
    supply_voltage: wp.array[float],
    use_power_supply: wp.array[float],
    power_supply_voltage: wp.array[float],
    actuator_indices: wp.array[wp.uint32],
    out: wp.array[float],
):
    i = wp.tid()
    voltage = supply_voltage[i]
    if use_power_supply[i] != 0.0 and power_supply_voltage:
        voltage = power_supply_voltage[actuator_indices[i]]
    out[i] = voltage


@wp.kernel
def _motor_dc_kernel(
    velocities: wp.array[float],
    vel_indices: wp.array[wp.uint32],
    supply_voltage: wp.array[float],
    actuator_indices: wp.array[wp.uint32],
    kt: wp.array[float],
    resistance: wp.array[float],
    voltage_command: wp.array[float],
    supply_current_scale: wp.array[float],
    duty_slope: wp.array[float],
    forces: wp.array[float],
    supply_current: wp.array[float],
    supply_conductance: wp.array[float],
):
    i = wp.tid()
    limit = wp.max(supply_voltage[i], 0.0)
    voltage = wp.clamp(voltage_command[i], -limit, limit)
    back_emf = kt[i] * velocities[vel_indices[i]]
    current = (voltage - back_emf) / resistance[i]
    duty = float(0.0)
    if supply_voltage[i] > 0.0:
        duty = voltage / supply_voltage[i]
    if supply_current_scale and supply_voltage[i] > 0.0:
        scale = supply_current_scale[actuator_indices[i]]
        requested = duty * current
        if scale < 1.0 and requested > 0.0:
            # Duty of the same sign that draws scale * requested from the supply:
            # duty * (duty * V - back_emf) / R = scale * requested.
            target = wp.max(scale, 0.0) * requested
            root = wp.sqrt(back_emf * back_emf + 4.0 * supply_voltage[i] * resistance[i] * target)
            # Use the conjugate when duty opposes motion to avoid cancellation.
            if back_emf * duty < 0.0:
                duty = 2.0 * resistance[i] * target / (wp.sign(duty) * root - back_emf)
            else:
                duty = (back_emf + wp.sign(duty) * root) / (2.0 * supply_voltage[i])
            voltage = duty * supply_voltage[i]
            current = (voltage - back_emf) / resistance[i]
    forces[i] = kt[i] * current
    if supply_current:
        supply_current[actuator_indices[i]] = duty * current
    if supply_conductance:
        # The supply current duty * (duty * V - kt * qd) / R has the slope duty^2 / R at a fixed duty,
        # plus the term of a duty that changes with V.
        slope = duty * duty
        if duty_slope and wp.abs(duty) < 1.0:
            slope += duty_slope[i] * (2.0 * duty * supply_voltage[i] - back_emf)
        supply_conductance[actuator_indices[i]] = slope / resistance[i]


class MotorDC:
    """DC motor driven by an average terminal voltage, as in BAM (Better Actuator Models).

    Computes the effort from the commanded voltage :math:`u`, bounded by the
    supply voltage :math:`V`, since the motor cannot receive more:

    .. math::

        u &\\leftarrow \\operatorname{clamp}(u,\\; -V,\\; V) \\\\
        I &= \\frac{u - k_t\\, \\dot q}{R} \\\\
        \\tau &= k_t\\, I

    where :math:`I` is the motor current [A], :math:`\\tau` the effort
    [N or N·m], :math:`k_t` is ``kt`` and :math:`R` is ``resistance``.

    Standalone calls accept average terminal voltage. In an actuator, the
    actuator bounds signed duty to [-1, 1] and multiplies it by the actual
    fixed or power-supply voltage. The motor reports source current d * I,
    where d = u / V for positive V, and zero at zero supply voltage, and the
    slope d^2 / R of that current over V at a fixed duty, with which the
    power supply solves for its voltage. When the power supply limits its
    current (a supply current scale below 1), the motor lowers
    its duty until it draws that fraction of the current it would draw.
    Effort clamps cannot be combined with this motor.

    .. note::

        This motor models the back-EMF itself, so it cannot be combined with
        a :class:`~newton.actuators.ClampingEffortSpeed`, which would apply the
        effort-speed limit a second time.
    """

    SHARED_PARAMS: ClassVar[set[str]] = set()

    @classmethod
    def resolve_arguments(cls, args: dict[str, Any]) -> dict[str, Any]:
        """Resolve user-provided arguments with defaults.

        Args:
            args: User-provided arguments.

        Returns:
            Complete arguments with defaults filled in.

        Raises:
            ValueError: ``kt`` or ``resistance`` is missing or not positive,
                or ``supply_voltage`` is missing or not positive without
                ``use_power_supply``.
        """
        use_power_supply = bool(args.get("use_power_supply", False))
        required = {"kt", "resistance"} if use_power_supply else {"kt", "resistance", "supply_voltage"}
        missing = required - set(args)
        if missing:
            raise ValueError(f"MotorDC is missing parameter(s): {', '.join(sorted(missing))}")
        resolved = {
            "kt": args["kt"],
            "resistance": args["resistance"],
            "supply_voltage": args.get("supply_voltage", 0.0),
            "use_power_supply": float(use_power_supply),
        }
        for name in required:
            if resolved[name] <= 0.0:
                raise ValueError(f"{name} must be positive, got {resolved[name]}")
        return resolved

    def __init__(
        self,
        kt: wp.array[float],
        resistance: wp.array[float],
        supply_voltage: wp.array[float],
        *,
        use_power_supply: wp.array[float] | None = None,
    ):
        """Initialize the DC motor.

        Args:
            kt: Torque constant [N/A or N·m/A]. Shape ``(N,)``.
            resistance: Motor resistance [Ω]. Shape ``(N,)``.
            supply_voltage: Supply voltage [V] without a power supply; unused with
                ``use_power_supply``. Shape ``(N,)``.
            use_power_supply: Per actuator, nonzero to read the supply
                voltage from the power supply instead of *supply_voltage*. Shape
                ``(N,)``. ``None`` uses *supply_voltage* everywhere.

        Raises:
            ValueError: An array shape does not match *kt*.
        """
        n = kt.shape
        self.kt = kt
        """Torque constant [N·m/A or N/A], shape (N,)."""
        self.resistance = resistance
        """Motor resistance [Ω], shape (N,)."""
        self.supply_voltage = supply_voltage
        """Fixed supply voltage [V] of the slots without a power supply, shape (N,).

        Slots with :attr:`use_power_supply` set ignore it and read the
        power supply voltage instead.
        """
        self.use_power_supply = (
            use_power_supply if use_power_supply is not None else wp.zeros(n, dtype=float, device=kt.device)
        )
        """Per actuator, nonzero when the supply voltage is read from the power supply, shape (N,)."""
        for name in ("resistance", "supply_voltage", "use_power_supply"):
            shape = getattr(self, name).shape
            if shape != n:
                raise ValueError(f"{name} shape {shape} must match kt shape {n}")
        self.uses_power_supply = bool(self.use_power_supply.numpy().any())
        """Whether an actuator slot draws from a power supply."""

    def finalize(self, device: wp.Device, num_actuators: int, requires_grad: bool = False) -> None:
        """Called by :class:`~newton.actuators.Actuator` after construction to set up device-specific resources.

        Args:
            device: Warp device to use.
            num_actuators: Number of actuators this motor manages.
            requires_grad: Whether to allocate internal buffers with gradient support.
        """

    def is_graphable(self) -> bool:
        """Return True if :meth:`compute` can be captured in a CUDA graph."""
        return True

    def compute_supply_voltage(
        self,
        power_supply_voltage: wp.array[float] | None,
        actuator_indices: wp.array[wp.uint32] | None,
        out: wp.array[float],
        device: wp.Device | None = None,
    ) -> None:
        """Write :attr:`supply_voltage`, or the power supply voltage with ``use_power_supply``, to *out*.

        Args:
            power_supply_voltage: Supply voltage of each actuator [V], one entry
                per actuator of the model (``actuator_supply_voltage``),
                written by :meth:`PowerSupplyBase.step <newton.actuators.PowerSupplyBase.step>`,
                or ``None`` without a power supply.
            actuator_indices: Index of each slot into *power_supply_voltage*, or
                ``None`` without a power supply.
            out: Supply voltage of each slot [V]. Shape ``(N,)``.
            device: Warp device for kernel launches.

        Raises:
            ValueError: An actuator has :attr:`use_power_supply` set and
                *actuator_indices* or *power_supply_voltage* is ``None``.
        """
        if self.uses_power_supply and (actuator_indices is None or power_supply_voltage is None):
            raise ValueError("MotorDC with use_power_supply requires actuator_indices and the power supply voltage.")
        wp.launch(
            kernel=_motor_dc_supply_voltage_kernel,
            dim=len(out),
            inputs=[self.supply_voltage, self.use_power_supply, power_supply_voltage, actuator_indices],
            outputs=[out],
            device=device,
        )

    def compute(
        self,
        voltage_command: wp.array[float],
        forces: wp.array[float],
        velocities: wp.array[float],
        vel_indices: wp.array[wp.uint32],
        supply_voltage: wp.array[float],
        actuator_indices: wp.array[wp.uint32] | None,
        supply_current: wp.array[float] | None,
        device: wp.Device | None = None,
        *,
        supply_conductance: wp.array[float] | None = None,
        supply_current_scale: wp.array[float] | None = None,
        duty_slope: wp.array[float] | None = None,
    ) -> None:
        """Read the voltage command from *voltage_command*, write the motor effort to *forces*.

        Args:
            voltage_command: Voltage command [V]. Shape ``(N,)``.
            forces: Motor effort [N or N·m]. Shape ``(N,)``.
            velocities: Actuator velocities [m/s or rad/s] of the simulated
                joints, see
                :meth:`TransmissionBase.compute_velocity <newton.actuators.TransmissionBase.compute_velocity>`.
            vel_indices: Indices into *velocities* for each slot.
            supply_voltage: Actual supply voltage of each slot [V], written
                by :meth:`compute_supply_voltage`. Shape ``(N,)``.
            actuator_indices: Index of each slot into *supply_current*, or
                ``None`` without a power supply.
            supply_current: Current each actuator draws from its power supply [A],
                one entry per actuator of the model (``actuator_supply_current``),
                written here and read by
                :meth:`PowerSupplyBase.step <newton.actuators.PowerSupplyBase.step>`,
                or ``None`` to skip.
            device: Warp device for kernel launches.
            supply_conductance: Slope of *supply_current* over the supply
                voltage at a fixed duty [S], indexed like *supply_current*
                (``actuator_supply_conductance``), or ``None`` to skip.
            supply_current_scale: Fraction of its requested supply current
                each actuator may draw, indexed by *actuator_indices*,
                or ``None`` for no limit. Below 1, a motor drawing current
                from its supply lowers its duty until it draws that fraction.
            duty_slope: Derivative of each slot's duty over its supply voltage
                [1/V], shape ``(N,)``, from duty clamps that depend on the supply
                voltage, see
                :meth:`ClampingBase.modify_duty_slope <newton.actuators.ClampingBase.modify_duty_slope>`.
                ``None`` reports *supply_conductance* at a fixed duty.
        """
        if supply_current_scale is not None and actuator_indices is None:
            raise ValueError("supply_current_scale requires actuator_indices")
        wp.launch(
            kernel=_motor_dc_kernel,
            dim=len(voltage_command),
            inputs=[
                velocities,
                vel_indices,
                supply_voltage,
                actuator_indices,
                self.kt,
                self.resistance,
                voltage_command,
                supply_current_scale,
                duty_slope,
            ],
            outputs=[forces, supply_current, supply_conductance],
            device=device,
        )
