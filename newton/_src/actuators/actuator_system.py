# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import warp as wp

from ..core.reset import normalize_reset_world_mask
from . import electrical
from .clamping import ClampingCurrentDuty
from .motor_dc import MotorDC
from .power_supplies import PowerSupplyBattery, PowerSupplyDCSource

if TYPE_CHECKING:
    from ..sim.control import Control
    from ..sim.model import Model
    from ..sim.state import State as SimState


@wp.kernel
def _reset_mask(dofs: wp.array[wp.uint32], starts: wp.array[int], world_mask: wp.array[bool], mask: wp.array[bool]):
    i = wp.tid()
    dof = int(dofs[i])
    count = world_mask.shape[0] - 1
    world = wp.lower_bound(starts, dof + 1) - 1
    mask[i] = world_mask[world if world >= 0 else count]


class ActuatorSystem:
    """Step all external actuators and their power supplies at a common electrical operating point.

    Construct once after finalizing the model. This replaces both the actuator and supply
    loops. The mechanical velocity is held fixed during the electrical solve.
    Supplied motors must be :class:`MotorDC` with at most one :class:`ClampingCurrentDuty`.
    The supported supplies are :class:`PowerSupplyBattery` and :class:`PowerSupplyDCSource`.
    """

    class State:
        """Actuator and supply states in model order, with ``None`` for stateless entries."""

        def __init__(self, model: Model):
            self._model = model
            self.actuators = [a.state() for a in model.actuators]
            """Per-batch :class:`Actuator.State` objects."""
            self.power_supplies = [s.state() for s in model.power_supplies]
            """Per-batch :class:`PowerSupplyBase.State` objects."""

    def __init__(self, model: Model):
        """Prepare the electrical workspace for a finalized model.

        Args:
            model: Model containing the external actuators and supply connections.
        """
        self._model = model
        for a in model.actuators:
            if a._uses_power_supply and (
                type(a.motor) is not MotorDC
                or len(a.clamping) > 1
                or any(type(c) is not ClampingCurrentDuty for c in a.clamping)
            ):
                raise ValueError("Coupled motors require MotorDC and at most one ClampingCurrentDuty")
        for supply in model.power_supplies:
            if type(supply) not in (PowerSupplyBattery, PowerSupplyDCSource):
                raise ValueError(f"Unsupported coupled power supply {type(supply).__name__}")
        self._masks = [
            wp.empty(a.num_actuators, dtype=bool, device=model.device) if a.is_stateful() else None
            for a in model.actuators
        ]
        if model.power_supplies:
            self._motors = wp.empty(model.actuator_count, dtype=wp.vec4, device=model.device)
            self._windows = wp.empty(model.actuator_count, dtype=wp.vec3, device=model.device)
            self._fractions = wp.ones(model.actuator_count, dtype=float, device=model.device)
            self._scales = [wp.empty_like(s.resistance) for s in model.power_supplies]
            self._trips = [wp.empty(s.num_power_supplies, dtype=int, device=model.device) for s in model.power_supplies]

    def state(self) -> ActuatorSystem.State:
        """Create an independent set of actuator and power supply states."""
        return self.State(self._model)

    def reset(
        self, control: Control, state: ActuatorSystem.State, *, world_mask: wp.array[wp.bool] | None = None
    ) -> None:
        """Restore initial actuator and supply states and publish open-circuit voltages.

        Args:
            control: Control for the next step.
            state: Current actuator system state.
            world_mask: Selected worlds, shape (world_count + 1,), with global entries last.
                Omit to reset every world.
        """
        model = self._model
        if state._model is not model:
            raise ValueError("Actuator system state belongs to another model")
        normalize_reset_world_mask(world_mask, world_count=model.world_count, device=model.device)
        for a, current, mask in zip(model.actuators, state.actuators, self._masks, strict=True):
            if current is not None:
                if world_mask is not None:
                    wp.launch(
                        _reset_mask,
                        dim=a.num_actuators,
                        inputs=[a._indices[0], model.joint_dof_world_start, world_mask],
                        outputs=[mask],
                        device=model.device,
                    )
                current.reset(mask if world_mask is not None else None)
        for supply, current in zip(model.power_supplies, state.power_supplies, strict=True):
            supply.reset(control, current, world_mask=world_mask)

    def step(
        self,
        state: SimState,
        control: Control,
        current: ActuatorSystem.State,
        next_state: ActuatorSystem.State,
        dt: float,
        *,
        bias_force: wp.array[float] | None = None,
    ) -> None:
        """Solve each bus, accumulate joint effort and advance all component states once.

        Args:
            state: Mechanical state at the start of the step.
            control: Targets and outputs. Clear joint forces before stepping.
            current: Current actuator system state.
            next_state: Distinct output state. Swap with *current* after stepping.
            dt: Positive timestep [s].
            bias_force: Optional per-DOF bias force [N or N·m] for implicit effort controls.
        """
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError("dt must be finite and positive")
        if current is next_state:
            raise ValueError("ActuatorSystem.step() requires two distinct states")
        model = self._model
        if current._model is not model or next_state._model is not model:
            raise ValueError("Actuator system state belongs to another model")
        if model.power_supplies:
            grad = model.requires_grad
            trips = [wp.empty_like(t) for t in self._trips] if grad else self._trips
            motors = wp.empty_like(self._motors, requires_grad=True) if grad else self._motors
            windows = wp.empty_like(self._windows, requires_grad=True) if grad else self._windows
            fractions = wp.ones_like(self._fractions, requires_grad=True) if grad else self._fractions
        pending = []
        for a, src, dst in zip(model.actuators, current.actuators, next_state.actuators, strict=True):
            if not a._uses_power_supply or not model.power_supplies:
                a.step(state, control, src, dst, dt, bias_force=bias_force)
                continue
            demand = a._prepare_step(state, control, src, dst, dt, bias_force)
            pending.append((a, src, dst, demand))
            clamp = a.clamping[0] if a.clamping else None
            wp.launch(
                electrical._pack_demand,
                dim=a.num_actuators,
                inputs=[
                    a.actuator_indices,
                    demand.output,
                    demand.motor_velocities,
                    demand.motor_vel_indices,
                    a.motor.kt,
                    a.motor.resistance,
                    clamp.max_current if clamp else None,
                    clamp.max_duty if clamp else None,
                    clamp.kt_estimate if clamp else None,
                    clamp.resistance_estimate if clamp else None,
                    clamp.voltage_estimate if clamp else None,
                    clamp.min_voltage_estimate if clamp else None,
                ],
                outputs=[motors, windows],
                device=model.device,
            )
        for i, supply in enumerate(model.power_supplies):
            src = current.power_supplies[i]
            dst = next_state.power_supplies[i]
            self._solve_supply(supply, src, dst, motors, windows, dt, self._scales[i], trips[i], control, fractions)
        for a, src, dst, demand in pending:
            a._apply_step(state, control, src, dst, demand, fractions)
        for i, supply in enumerate(model.power_supplies):
            dst = next_state.power_supplies[i]
            if dst is None:
                continue
            wp.launch(
                electrical._sum_current,
                dim=supply.num_power_supplies,
                inputs=[supply.load_start, supply.loads, control.actuator_supply_current],
                outputs=[dst.current],
                device=model.device,
            )
            if isinstance(supply, PowerSupplyBattery):
                supply._integrate(dst.current, None, None, current.power_supplies[i], dst, trips[i], None, dt)

    def _solve_supply(self, supply, src, dst, motors, windows, dt, scale, trip, control, fractions):
        battery = supply if isinstance(supply, PowerSupplyBattery) else None
        dc = supply if isinstance(supply, PowerSupplyDCSource) else None
        params = [
            supply.load_start,
            supply.loads,
            motors,
            windows,
            supply.resistance,
            dc.nominal_voltage if dc else None,
            dc.bus_time_constant if dc else None,
            src.voltage if dc and src else None,
            battery.capacity if battery else None,
            battery.coulombic_efficiency if battery else None,
            battery.max_discharge_current if battery else None,
            battery.max_charge_current if battery else None,
            battery.min_voltage if battery else None,
            battery.max_voltage if battery else None,
            battery.ocv_state_of_charge if battery else None,
            battery.ocv_voltage if battery else None,
            battery.polarization_resistance if battery else None,
            battery.polarization_time_constant if battery else None,
            src.polarization_voltage if battery else None,
            src.state_of_charge if battery else None,
            src.cutoff if battery else None,
            dt,
        ]
        voltage = dst.voltage if dst else supply._terminal_voltage
        dim = supply.num_power_supplies
        guess = None
        if self._model.requires_grad:
            guess = wp.empty_like(voltage, requires_grad=False)
            wp.launch(
                electrical._solve,
                dim=dim,
                inputs=[*params, None],
                outputs=[guess, None, None],
                device=supply.device,
                record_tape=False,
            )
            if dst is None:
                voltage = wp.empty_like(voltage, requires_grad=True)
            scale = wp.empty_like(scale, requires_grad=True)
        wp.launch(
            electrical._solve, dim=dim, inputs=[*params, guess], outputs=[voltage, scale, trip], device=supply.device
        )
        wp.launch(
            electrical._publish,
            dim=dim,
            inputs=[supply.load_start, supply.loads, voltage, scale],
            outputs=[control.actuator_supply_voltage, fractions],
            device=supply.device,
        )
