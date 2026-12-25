# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from enum import IntEnum
from itertools import pairwise
from typing import Any

import numpy as np
import warp as wp

from ...core.types import Devicelike
from .base import PowerSupplyBase

_TABLE_KEYS = ("ocv_state_of_charge", "ocv_voltage")
_PAIR_KEYS = ("polarization_resistance", "polarization_time_constant")


@wp.func
def _ocv_segment(ocv_state_of_charge: wp.array2d[float], b: int, s: float) -> int:
    # Padding repeats the last point, at a state of charge of 1, so it is never selected.
    segment = int(0)
    for j in range(1, ocv_state_of_charge.shape[1] - 1):
        if s > ocv_state_of_charge[b, j]:
            segment = j
    return segment


@wp.func
def _open_circuit_voltage(
    ocv_state_of_charge: wp.array2d[float], ocv_voltage: wp.array2d[float], b: int, state_of_charge: float
) -> float:
    s = wp.clamp(state_of_charge, 0.0, 1.0)
    # The search is a function of its own: Warp differentiates neither a return from inside
    # a loop of runtime length nor an index assigned in one.
    j = _ocv_segment(ocv_state_of_charge, b, s)
    lower = ocv_state_of_charge[b, j]
    return ocv_voltage[b, j] + (ocv_voltage[b, j + 1] - ocv_voltage[b, j]) * (s - lower) / (
        ocv_state_of_charge[b, j + 1] - lower
    )


@wp.kernel
def _battery_initial(
    initial_state_of_charge: wp.array[float],
    ocv_state_of_charge: wp.array2d[float],
    ocv_voltage: wp.array2d[float],
    state_of_charge: wp.array[wp.float64],
    polarization_voltage: wp.array2d[float],
    voltage: wp.array[float],
):
    b = wp.tid()
    s = initial_state_of_charge[b]
    state_of_charge[b] = wp.float64(s)
    for k in range(polarization_voltage.shape[1]):
        polarization_voltage[b, k] = 0.0
    voltage[b] = _open_circuit_voltage(ocv_state_of_charge, ocv_voltage, b, s)


@wp.func
def _pair_decay(tau: float, dt: float) -> float:
    if tau > 0.0:
        return wp.exp(-dt / tau)
    return 0.0


@wp.func
def _advance_pairs(
    b: int,
    dt: float,
    cell_current: float,
    polarization_resistance: wp.array2d[float],
    polarization_time_constant: wp.array2d[float],
    polarization_voltage_in: wp.array2d[float],
    polarization_voltage_out: wp.array2d[float],
) -> wp.vec2:
    drop = float(0.0)
    step_resistance = float(0.0)
    for k in range(polarization_voltage_out.shape[1]):
        pair_resistance = polarization_resistance[b, k]
        v = float(0.0)
        if pair_resistance > 0.0:
            decay = _pair_decay(polarization_time_constant[b, k], dt)
            v = decay * polarization_voltage_in[b, k] + pair_resistance * cell_current * (1.0 - decay)
            step_resistance += pair_resistance * (1.0 - decay)
        polarization_voltage_out[b, k] = v
        drop += v
    return wp.vec2(drop, step_resistance)


@wp.kernel
def _battery_advance(
    capacity: wp.array[float],
    resistance: wp.array[float],
    coulombic_efficiency: wp.array[float],
    min_voltage: wp.array[float],
    max_voltage: wp.array[float],
    max_charge_current: wp.array[float],
    ocv_state_of_charge: wp.array2d[float],
    ocv_voltage: wp.array2d[float],
    polarization_resistance: wp.array2d[float],
    polarization_time_constant: wp.array2d[float],
    dt: float,
    total_current: wp.array[float],
    total_conductance: wp.array[float],
    load_voltage: wp.array[float],
    state_of_charge_in: wp.array[wp.float64],
    polarization_voltage_in: wp.array2d[float],
    cutoff_in: wp.array[wp.int32],
    state_of_charge_out: wp.array[wp.float64],
    polarization_voltage_out: wp.array2d[float],
    cutoff_out: wp.array[wp.int32],
    terminal_voltage: wp.array[float],
):
    b = wp.tid()
    connected = cutoff_in[b] == 0
    s = state_of_charge_in[b]

    # No current while disconnected; while charging, bounded and none once full.
    # The rest of a regenerative current is assumed dissipated outside the pack.
    cell_current = float(0.0)
    if connected:
        cell_current = total_current[b]
        if cell_current < 0.0:
            cell_current = wp.max(cell_current, -max_charge_current[b])
            if s >= wp.float64(1.0):
                cell_current = 0.0

    # Exact update of each polarization pair; a pair of zero resistance is absent.
    # Over the step, the pack's voltage falls by step_resistance per ampere.
    pairs = _advance_pairs(
        b,
        dt,
        cell_current,
        polarization_resistance,
        polarization_time_constant,
        polarization_voltage_in,
        polarization_voltage_out,
    )
    drop = pairs[0]
    step_resistance = resistance[b] + pairs[1]

    efficiency = float(1.0)
    if cell_current < 0.0:
        efficiency = coulombic_efficiency[b]
    # In double precision: float32 rounds the charge of a short step away near a full pack.
    used = wp.float64(efficiency * cell_current * dt / capacity[b])
    s_new = wp.clamp(s - used, wp.float64(0.0), wp.float64(1.0))
    state_of_charge_out[b] = s_new

    if not terminal_voltage:
        # The coupled solve already published the voltage and checked protection.
        cutoff_out[b] = cutoff_in[b]
        return

    open_circuit = _open_circuit_voltage(ocv_state_of_charge, ocv_voltage, b, wp.float32(s_new))
    settled = open_circuit - resistance[b] * cell_current - drop
    # Solve with the linearized loads while the pack carries their full current.
    # The charge and the pairs keep the current the loads drew.
    if connected and cell_current == total_current[b]:
        rg = step_resistance * total_conductance[b]
        settled = (settled + rg * load_voltage[b]) / (1.0 + rg)

    # A cutoff latches until reset, and the pack supplies 0 V from the step that trips it.
    cutoff = cutoff_in[b]
    if connected:
        if settled < min_voltage[b]:
            cutoff = PowerSupplyBattery.Cutoff.UNDERVOLTAGE
        elif settled > max_voltage[b]:
            cutoff = PowerSupplyBattery.Cutoff.OVERVOLTAGE
        elif s_new <= wp.float64(0.0) and cell_current > 0.0:
            cutoff = PowerSupplyBattery.Cutoff.EMPTY
    cutoff_out[b] = cutoff
    if cutoff != 0:
        settled = 0.0
    terminal_voltage[b] = settled


class PowerSupplyBattery(PowerSupplyBase):
    """Equivalent-circuit battery pack with polarization pairs, regeneration and cutoffs.

    Over the cell current :math:`i`, the settled voltage, the state of charge
    :math:`s` and the voltage :math:`v_k` of each polarization pair follow

    .. math::

        V = U_{\\text{oc}}(s) - R\\, i - \\sum_k v_k, \\qquad
        \\frac{ds}{dt} = -\\frac{\\eta\\, i}{Q}, \\qquad
        \\tau_k \\frac{dv_k}{dt} = R_k\\, i - v_k

    with the capacity :math:`Q`, :math:`\\eta = 1` while discharging and the
    Coulombic efficiency while charging. Zero pairs is the internal-resistance
    model, one the Thevenin model, two the dual-polarization model.
    :math:`U_{\\text{oc}}` interpolates a per-pack table over the state of
    charge. :meth:`step` updates the pairs
    and the charge exactly for a current held over the step. While the pack
    carries the full current of its loads, its settled voltage is solved
    with them as described in :class:`PowerSupplyBase`.

    The cell current is the total current of the loads, except that the pack
    accepts at most ``max_charge_current`` while charging, nothing once full,
    and nothing while disconnected. With :class:`ActuatorSystem`,
    ``max_discharge_current`` models active power management. Motors reduce duty in the same step to
    cap net discharge, with regenerative loads contributing to the budget.
    A finite limit requires the coupled step. The pack disconnects when its voltage falls
    below ``min_voltage`` (``Cutoff.UNDERVOLTAGE``), rises above ``max_voltage``
    (``Cutoff.OVERVOLTAGE``) or runs empty while discharging (``Cutoff.EMPTY``,
    see :class:`~newton.actuators.PowerSupplyBattery.Cutoff`), and supplies 0 V
    until :meth:`reset`. A cutoff trips on the first step whose settled
    voltage crosses a limit: there is no trip delay.
    """

    class Cutoff(IntEnum):
        """Why a pack disconnected, as stored in :attr:`PowerSupplyBattery.State.cutoff`."""

        NONE = 0
        """Connected."""
        UNDERVOLTAGE = 1
        """The voltage fell below the supply's minimum."""
        OVERVOLTAGE = 2
        """The voltage rose above the supply's maximum."""
        EMPTY = 3
        """The supply ran empty."""

    class State(PowerSupplyBase.State):
        """State of the battery packs of one :class:`PowerSupplyBattery`."""

        def __init__(
            self, num_power_supplies: int, device: Devicelike, *, requires_grad: bool = False, pair_count: int = 1
        ):
            super().__init__(num_power_supplies, device, requires_grad=requires_grad)
            self.state_of_charge = wp.zeros(
                num_power_supplies, dtype=wp.float64, device=device, requires_grad=requires_grad
            )
            """State of charge, from 0 (empty) to 1 (full), shape (B,), in double precision."""
            self.polarization_voltage = wp.zeros(
                (num_power_supplies, pair_count), dtype=float, device=device, requires_grad=requires_grad
            )
            """Voltage of each polarization pair [V], shape (B, N)."""
            self.cutoff = wp.zeros(num_power_supplies, dtype=wp.int32, device=device)
            """Why each pack disconnected, a :class:`~newton.actuators.PowerSupplyBattery.Cutoff` value, shape (B,)."""

    @classmethod
    def resolve_arguments(cls, args: dict[str, Any]) -> dict[str, Any]:
        """Validate the arguments of one pack and fill in defaults.

        Args:
            args: User-provided arguments:

                * ``capacity`` [A·s] or ``capacity_ah`` [A·h], required;
                * ``ocv_voltage`` [V], required, at least two values that do
                  not decrease, at the breakpoints ``ocv_state_of_charge``,
                  which ascend strictly from 0 to 1 and are evenly spaced by default;
                * ``resistance`` [Ω], default 0;
                * ``polarization_resistance`` [Ω] and
                  ``polarization_time_constant`` [s], one value per pair,
                  default none; ``polarization_capacitance`` [F] gives
                  ``polarization_time_constant = polarization_resistance * polarization_capacitance``;
                * ``coulombic_efficiency``, in (0, 1], default 1;
                * ``min_voltage`` [V], default 0, and ``max_voltage`` [V],
                  default infinity;
                * ``max_charge_current`` [A], default infinity;
                * ``max_discharge_current`` [A], positive, default infinity;
                * ``initial_state_of_charge``, in [0, 1], default 1;
                * ``series_cells``, default 1: the voltages, resistances and
                  ``polarization_capacitance`` above are those of one cell;
                  voltages and resistances are multiplied by ``series_cells``.
                  Time constants are not scaled.
        """
        name = cls.__name__
        cls._validate_names(
            args,
            known=(
                "capacity",
                "capacity_ah",
                "ocv_state_of_charge",
                "ocv_voltage",
                "resistance",
                "polarization_resistance",
                "polarization_time_constant",
                "polarization_capacitance",
                "coulombic_efficiency",
                "min_voltage",
                "max_voltage",
                "max_charge_current",
                "max_discharge_current",
                "initial_state_of_charge",
                "series_cells",
            ),
            required=("ocv_voltage",),
        )
        for first, second in (("capacity", "capacity_ah"), ("polarization_time_constant", "polarization_capacitance")):
            if first in args and second in args:
                raise ValueError(f"{name} takes {first} or {second}, not both")
        if "capacity" not in args and "capacity_ah" not in args:
            raise ValueError(f"{name} requires 'capacity' argument")
        capacity = float(args["capacity"]) if "capacity" in args else 3600.0 * float(args["capacity_ah"])
        if not (capacity > 0.0 and math.isfinite(capacity)):
            raise ValueError(f"capacity must be positive, got {capacity!r}")
        series = float(args.get("series_cells", 1))
        if not (series >= 1.0 and series.is_integer()):
            raise ValueError(f"series_cells must be a whole number of at least 1, got {series!r}")

        values = tuple(float(v) for v in args["ocv_voltage"])
        count = len(values)
        if count < 2:
            raise ValueError(f"ocv_voltage must have at least two values, got {count}")
        default_breakpoints = tuple(i / (count - 1) for i in range(count))
        breakpoints = tuple(float(v) for v in args.get("ocv_state_of_charge", default_breakpoints))
        if len(breakpoints) != count:
            raise ValueError(f"ocv_state_of_charge has {len(breakpoints)} breakpoints for {count} values")
        if not (breakpoints[0] == 0.0 and breakpoints[-1] == 1.0 and all(a < b for a, b in pairwise(breakpoints))):
            raise ValueError(f"ocv_state_of_charge must ascend strictly from 0 to 1, got {breakpoints}")
        if not (values[0] >= 0.0 and math.isfinite(values[-1]) and all(a <= b for a, b in pairwise(values))):
            raise ValueError(f"ocv_voltage must be finite, non-negative and not decrease, got {values}")

        pair_resistance = tuple(cls._non_negative("polarization_resistance", r) for r in args.get(_PAIR_KEYS[0], ()))
        key = "polarization_capacitance" if "polarization_capacitance" in args else "polarization_time_constant"
        pair_time_constant = tuple(cls._non_negative(key, v) for v in args.get(key, ()))
        if len(pair_time_constant) != len(pair_resistance):
            raise ValueError(f"polarization_resistance and {key} must have the same length")
        if key == "polarization_capacitance":
            pair_time_constant = tuple(r * c for r, c in zip(pair_resistance, pair_time_constant, strict=True))

        resistance = cls._non_negative("resistance", args.get("resistance", 0.0))
        efficiency = float(args.get("coulombic_efficiency", 1.0))
        if not 0.0 < efficiency <= 1.0:
            raise ValueError(f"coulombic_efficiency must be in (0, 1], got {efficiency!r}")
        initial = float(args.get("initial_state_of_charge", 1.0))
        if not 0.0 <= initial <= 1.0:
            raise ValueError(f"initial_state_of_charge must be in [0, 1], got {initial!r}")
        return {
            "capacity": capacity,
            "resistance": resistance * series,
            "coulombic_efficiency": efficiency,
            "min_voltage": cls._non_negative("min_voltage", args.get("min_voltage", 0.0)) * series,
            "max_voltage": cls._non_negative("max_voltage", args.get("max_voltage", math.inf), allow_inf=True) * series,
            "max_charge_current": cls._non_negative(
                "max_charge_current", args.get("max_charge_current", math.inf), allow_inf=True
            ),
            "max_discharge_current": cls._positive_current(args.get("max_discharge_current", math.inf)),
            "initial_state_of_charge": initial,
            "ocv_state_of_charge": breakpoints,
            "ocv_voltage": tuple(v * series for v in values),
            "polarization_resistance": tuple(r * series for r in pair_resistance),
            "polarization_time_constant": pair_time_constant,
        }

    @classmethod
    def stack(
        cls, resolved: Sequence[Mapping[str, Any]], *, device: Devicelike = None, requires_grad: bool = False
    ) -> dict[str, wp.array]:
        """Stack the resolved arguments of several packs into the arrays of ``__init__``.

        A shorter table repeats its last point up to the longest table, and a
        pack with fewer pairs is padded with pairs of zero resistance.
        """
        table_width = max(len(r["ocv_voltage"]) for r in resolved)
        pair_count = max(1, *(len(r["polarization_resistance"]) for r in resolved))
        arrays = {}
        for key in resolved[0]:
            if key in _TABLE_KEYS:
                rows = [[*r[key]] + [r[key][-1]] * (table_width - len(r[key])) for r in resolved]
            elif key in _PAIR_KEYS:
                rows = [[*r[key]] + [0.0] * (pair_count - len(r[key])) for r in resolved]
            else:
                rows = [r[key] for r in resolved]
            arrays[key] = wp.array(rows, dtype=float, device=device, requires_grad=requires_grad)
        return arrays

    @staticmethod
    def _positive_current(value: Any) -> float:
        number = float(value)
        if not number > 0.0:
            raise ValueError(f"max_discharge_current must be positive, got {value!r}")
        return number

    def __init__(
        self,
        capacity: wp.array[float],
        resistance: wp.array[float],
        coulombic_efficiency: wp.array[float],
        min_voltage: wp.array[float],
        max_voltage: wp.array[float],
        max_charge_current: wp.array[float],
        initial_state_of_charge: wp.array[float],
        ocv_state_of_charge: wp.array2d[float],
        ocv_voltage: wp.array2d[float],
        polarization_resistance: wp.array2d[float],
        polarization_time_constant: wp.array2d[float],
        load_start: wp.array[wp.int32],
        loads: wp.array[wp.int32],
        *,
        world: wp.array[wp.int32] | None = None,
        world_count: int = 0,
        max_discharge_current: wp.array[float] | None = None,
    ):
        """Initialize the battery packs; the other arguments are those of :class:`PowerSupplyBase`.

        Args:
            capacity: Capacity :math:`Q` [A·s]. Shape ``(B,)``.
            resistance: Series resistance :math:`R` [Ω]. Shape ``(B,)``.
            coulombic_efficiency: Charging efficiency :math:`\\eta`, in (0, 1]. Shape ``(B,)``.
            min_voltage: Voltage below which the pack disconnects [V]. Shape ``(B,)``.
            max_voltage: Voltage above which the pack disconnects [V]. Shape ``(B,)``.
            max_charge_current: Largest current the pack accepts while charging [A]. Shape ``(B,)``.
            initial_state_of_charge: State of charge after :meth:`reset`, from 0 to 1. Shape ``(B,)``.
            ocv_state_of_charge: Breakpoints of the open-circuit voltage table. Shape ``(B, M)``.
            ocv_voltage: Open-circuit voltage at each breakpoint [V]. Shape ``(B, M)``.
            polarization_resistance: Resistance :math:`R_k` of each pair [Ω],
                0 for no pair. Shape ``(B, N)``.
            polarization_time_constant: Time constant :math:`\\tau_k` of each pair [s]. Shape ``(B, N)``.
            max_discharge_current: Largest total current the pack delivers
                to its motors [A], positive. Shape ``(B,)``. ``None`` sets no limit.
        """
        super().__init__(load_start, loads, world=world, world_count=world_count)
        self.capacity = capacity
        """Capacity [A·s], shape (B,)."""
        self.resistance = resistance
        """Series resistance [Ω], shape (B,)."""
        self.coulombic_efficiency = coulombic_efficiency
        """Charging efficiency, shape (B,)."""
        self.min_voltage = min_voltage
        """Undervoltage cutoff [V], shape (B,)."""
        self.max_voltage = max_voltage
        """Overvoltage cutoff [V], shape (B,)."""
        self.max_charge_current = max_charge_current
        """Largest current the pack accepts while charging [A], shape (B,)."""
        self.initial_state_of_charge = initial_state_of_charge
        """State of charge after :meth:`reset`, shape (B,)."""
        self.ocv_state_of_charge = ocv_state_of_charge
        """Breakpoints of the open-circuit voltage table, shape (B, M)."""
        self.ocv_voltage = ocv_voltage
        """Open-circuit voltage at each breakpoint [V], shape (B, M)."""
        self.polarization_resistance = polarization_resistance
        """Resistance of each polarization pair [Ω], shape (B, N)."""
        self.polarization_time_constant = polarization_time_constant
        """Time constant of each polarization pair [s], shape (B, N)."""
        self.max_discharge_current = (
            max_discharge_current
            if max_discharge_current is not None
            else wp.full_like(capacity, math.inf, requires_grad=False)
        )
        """Active net discharge limit [A], shape (B,). Infinity disables limiting."""
        # Only the legacy step needs this guard. ActuatorSystem reads the live array every step.
        self._requires_coupling = max_discharge_current is not None and bool(
            np.isfinite(max_discharge_current.numpy()).any()
        )
        scalars = (
            "capacity",
            "resistance",
            "coulombic_efficiency",
            "min_voltage",
            "max_voltage",
            "max_charge_current",
            "max_discharge_current",
            "initial_state_of_charge",
        )
        self._check_shapes(*scalars)
        self._check_shapes(*_TABLE_KEYS, width=ocv_state_of_charge.shape[-1])
        self._check_shapes(*_PAIR_KEYS, width=polarization_resistance.shape[-1])
        self.requires_grad = any(getattr(self, name).requires_grad for name in (*scalars, *_TABLE_KEYS, *_PAIR_KEYS))

    def new_state(self, requires_grad: bool) -> PowerSupplyBattery.State:
        return PowerSupplyBattery.State(
            self.num_power_supplies,
            self.device,
            requires_grad=requires_grad,
            pair_count=self.polarization_resistance.shape[1],
        )

    def initial_state(self, state: PowerSupplyBattery.State) -> None:
        state.cutoff.zero_()
        wp.launch(
            _battery_initial,
            dim=self.num_power_supplies,
            inputs=[self.initial_state_of_charge, self.ocv_state_of_charge, self.ocv_voltage],
            outputs=[state.state_of_charge, state.polarization_voltage, state.voltage],
            device=self.device,
        )

    def advance(
        self,
        total_current: wp.array[float],
        total_conductance: wp.array[float],
        load_voltage: wp.array[float],
        current_state: PowerSupplyBattery.State,
        next_state: PowerSupplyBattery.State,
        terminal_voltage: wp.array[float],
        dt: float,
    ) -> None:
        if self._requires_coupling:
            raise ValueError("A finite max_discharge_current requires ActuatorSystem.step()")
        self._integrate(
            total_current,
            total_conductance,
            load_voltage,
            current_state,
            next_state,
            current_state.cutoff,
            terminal_voltage,
            dt,
        )

    def _integrate(
        self, total_current, total_conductance, load_voltage, current_state, next_state, cutoff, terminal_voltage, dt
    ):
        wp.launch(
            _battery_advance,
            dim=self.num_power_supplies,
            inputs=[
                self.capacity,
                self.resistance,
                self.coulombic_efficiency,
                self.min_voltage,
                self.max_voltage,
                self.max_charge_current,
                self.ocv_state_of_charge,
                self.ocv_voltage,
                self.polarization_resistance,
                self.polarization_time_constant,
                dt,
                total_current,
                total_conductance,
                load_voltage,
                current_state.state_of_charge,
                current_state.polarization_voltage,
                cutoff,
            ],
            outputs=[
                next_state.state_of_charge,
                next_state.polarization_voltage,
                next_state.cutoff,
                terminal_voltage,
            ],
            device=self.device,
        )
