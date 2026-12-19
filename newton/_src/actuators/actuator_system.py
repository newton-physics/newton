# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import warp as wp

from ..core.reset import normalize_reset_world_mask
from . import electrical
from .power_supplies import PowerSupplyBattery, PowerSupplyDCSource
from .power_supplies.base import _reset_rows_1d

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
    Each step takes a fixed number of Newton steps per supply on the bus current and
    its slope over the bus voltage that the motors report at a trial voltage, see
    :meth:`MotorDC.compute <newton.actuators.MotorDC.compute>`, so different motors
    can share a supply. The supported supplies are :class:`PowerSupplyBattery`
    and :class:`PowerSupplyDCSource`.
    """

    class State:
        """Actuator and supply states in model order, with ``None`` for stateless entries."""

        def __init__(self, model: Model):
            self._model = model
            self.actuators = [a.state() for a in model.actuators]
            """Per-batch :class:`Actuator.State` objects."""
            self.power_supplies = [s.state() for s in model.power_supplies]
            """Per-batch :class:`PowerSupplyBase.State` objects."""

    def __init__(self, model: Model, *, iterations: int = 4):
        """Prepare the electrical workspace for a finalized model.

        Args:
            model: Model containing the external actuators and supply connections.
            iterations: Evaluations of the motors per step, at least 2. Each
                evaluation but the last is followed by one Newton step on each
                supply voltage, starting from the voltage of the previous step.
                The step uses the evaluated voltage with the smallest residual.
        """
        if iterations < 2:
            raise ValueError(f"iterations must be at least 2, got {iterations}")
        self._model = model
        self.iterations = iterations
        """Evaluations of the motors per step."""
        for supply in model.power_supplies:
            if type(supply) not in (PowerSupplyBattery, PowerSupplyDCSource):
                raise ValueError(f"Unsupported coupled power supply {type(supply).__name__}")
        self._masks = [
            wp.empty(a.num_actuators, dtype=bool, device=model.device) if a.is_stateful() else None
            for a in model.actuators
        ]
        if model.power_supplies:
            count = model.actuator_count
            self._bus = wp.zeros(count, dtype=float, device=model.device)
            self._current = wp.zeros(count, dtype=float, device=model.device)
            self._conductance = wp.zeros(count, dtype=float, device=model.device)
            self._fractions = wp.ones(count, dtype=float, device=model.device)
            self._voltages = [wp.empty_like(s.resistance) for s in model.power_supplies]
            self._lower = [wp.empty_like(s.resistance) for s in model.power_supplies]
            self._upper = [wp.empty_like(s.resistance) for s in model.power_supplies]
            self._best = [
                wp.empty(s.num_power_supplies, dtype=wp.vec4, device=model.device) for s in model.power_supplies
            ]
            self._errors = [wp.empty_like(s.resistance) for s in model.power_supplies]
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
        world_mask = normalize_reset_world_mask(world_mask, world_count=model.world_count, device=model.device)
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
            if current is None:
                wp.launch(
                    _reset_rows_1d,
                    dim=supply.num_power_supplies,
                    inputs=[supply.world, supply.world_count, world_mask, wp.zeros_like(supply._terminal_voltage)],
                    outputs=[supply._terminal_voltage],
                    device=model.device,
                )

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
        pending = []
        for a, src, dst in zip(model.actuators, current.actuators, next_state.actuators, strict=True):
            if not a._uses_power_supply or not model.power_supplies:
                a.step(state, control, src, dst, dt, bias_force=bias_force)
                continue
            pending.append((a, src, dst, a._prepare_step(state, control, src, dst, dt, bias_force)))
        if not model.power_supplies:
            return

        grad = model.requires_grad
        count = model.actuator_count

        def per_load():
            return wp.zeros(count, dtype=float, device=model.device, requires_grad=True)

        supplies = list(enumerate(model.power_supplies))
        params = [self._params(supply, current.power_supplies[i], dt) for i, supply in supplies]
        bus = per_load() if grad else self._bus
        voltages = [wp.empty_like(v, requires_grad=True) if grad else v for v in self._voltages]
        lower = [wp.empty_like(v) if grad else v for v in self._lower]
        upper = [wp.empty_like(v) if grad else v for v in self._upper]
        best = [wp.empty_like(v, requires_grad=True) if grad else v for v in self._best]
        errors = [wp.empty_like(v) if grad else v for v in self._errors]
        for i, supply in supplies:
            src = current.power_supplies[i]
            wp.launch(
                electrical._start,
                dim=supply.num_power_supplies,
                inputs=[*params[i], src.voltage if src else supply._terminal_voltage],
                outputs=[voltages[i], lower[i], upper[i], best[i], errors[i], bus],
                device=model.device,
            )
        for k in range(self.iterations):
            load_current = per_load() if grad else self._current
            conductance = per_load() if grad else self._conductance
            for a, *_, demand in pending:
                a._supply_load(demand, bus, load_current, conductance)
            if k == self.iterations - 1:
                break
            next_bus = per_load() if grad else bus
            for i, supply in supplies:
                if grad:
                    out = (
                        wp.empty_like(voltages[i], requires_grad=True),
                        wp.empty_like(lower[i]),
                        wp.empty_like(upper[i]),
                        wp.empty_like(best[i], requires_grad=True),
                        wp.empty_like(errors[i]),
                    )
                else:
                    out = (voltages[i], lower[i], upper[i], best[i], errors[i])
                wp.launch(
                    electrical._newton,
                    dim=supply.num_power_supplies,
                    inputs=[*params[i], load_current, conductance, voltages[i], lower[i], upper[i], best[i], errors[i]],
                    outputs=[*out, next_bus],
                    device=model.device,
                )
                voltages[i], lower[i], upper[i], best[i], errors[i] = out
            bus = next_bus

        trips = [wp.empty_like(t) for t in self._trips] if grad else self._trips
        fractions = wp.ones_like(self._fractions, requires_grad=True) if grad else self._fractions
        for i, supply in supplies:
            dst = next_state.power_supplies[i]
            voltage = dst.voltage if dst else supply._terminal_voltage
            if grad and dst is None:
                voltage = wp.empty_like(voltage, requires_grad=True)
            wp.launch(
                electrical._finish,
                dim=supply.num_power_supplies,
                inputs=[*params[i], load_current, conductance, voltages[i], lower[i], upper[i], best[i], errors[i]],
                outputs=[voltage, trips[i], control.actuator_supply_voltage, fractions],
                device=model.device,
            )
            if grad and dst is None:
                wp.copy(supply._terminal_voltage, voltage)
        for a, src, dst, demand in pending:
            a._apply_step(state, control, src, dst, demand, fractions)
        for i, supply in supplies:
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

    @staticmethod
    def _params(supply, src, dt):
        battery = supply if isinstance(supply, PowerSupplyBattery) else None
        dc = supply if isinstance(supply, PowerSupplyDCSource) else None
        return [
            supply.load_start,
            supply.loads,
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
