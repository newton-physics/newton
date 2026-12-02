# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from enum import IntEnum
from typing import Any

import warp as wp

from ...core.reset import normalize_reset_world_mask
from ...core.types import Devicelike
from ..actuator import _get_attribute, _require_array


@wp.func
def _selected(b: int, world: wp.array[wp.int32], world_count: int, world_mask: wp.array[wp.bool]) -> bool:
    if not world_mask:
        return True
    w = world[b]
    if w < 0:
        w = world_count
    return world_mask[w]


@wp.kernel
def _gather_loads(
    load_start: wp.array[wp.int32],
    loads: wp.array[wp.int32],
    load_current: wp.array[float],
    load_conductance: wp.array[float],
    supply_voltage: wp.array[float],
    cutoff_in: wp.array[wp.int32],
    total_current: wp.array[float],
    total_conductance: wp.array[float],
    load_voltage: wp.array[float],
    cutoff_out: wp.array[wp.int32],
):
    b = wp.tid()
    start = load_start[b]
    end = load_start[b + 1]
    current = float(0.0)
    conductance = float(0.0)
    for k in range(start, end):
        current += load_current[loads[k]]
        if load_conductance:
            conductance += load_conductance[loads[k]]
    voltage = float(0.0)
    if load_conductance and end > start:
        voltage = supply_voltage[loads[start]]
    total_current[b] = current
    total_conductance[b] = conductance
    load_voltage[b] = voltage
    cutoff_out[b] = cutoff_in[b]


@wp.kernel
def _publish_bus_voltage(
    load_start: wp.array[wp.int32],
    loads: wp.array[wp.int32],
    bus_time_constant: wp.array[float],
    cutoff: wp.array[wp.int32],
    terminal_voltage: wp.array[float],
    voltage_in: wp.array[float],
    dt: float,
    voltage_out: wp.array[float],
    load_voltage: wp.array[float],
):
    b = wp.tid()
    settled = terminal_voltage[b]
    tau = bus_time_constant[b]
    voltage = settled
    if cutoff[b] != 0:
        voltage = 0.0
    elif tau > 0.0:
        voltage = settled + (voltage_in[b] - settled) * wp.exp(-dt / tau)
    # The lag runs toward the settled voltage, even a negative one; the bus itself stops at 0 V.
    voltage = wp.max(voltage, 0.0)
    voltage_out[b] = voltage
    for k in range(load_start[b], load_start[b + 1]):
        load_voltage[loads[k]] = voltage


@wp.kernel
def _reset_rows_1d(
    world: wp.array[wp.int32],
    world_count: int,
    world_mask: wp.array[wp.bool],
    source: wp.array[Any],
    target: wp.array[Any],
):
    b = wp.tid()
    if _selected(b, world, world_count, world_mask):
        target[b] = source[b]


@wp.kernel
def _reset_rows_2d(
    world: wp.array[wp.int32],
    world_count: int,
    world_mask: wp.array[wp.bool],
    source: wp.array2d[Any],
    target: wp.array2d[Any],
):
    b, j = wp.tid()
    if _selected(b, world, world_count, world_mask):
        target[b, j] = source[b, j]


# Built with the module rather than at a first launch, which may fall inside a captured graph.
for _dtype in (wp.float32, wp.float64, wp.int32):
    wp.overload(_reset_rows_1d, {"source": wp.array[_dtype], "target": wp.array[_dtype]})
    wp.overload(_reset_rows_2d, {"source": wp.array2d[_dtype], "target": wp.array2d[_dtype]})
del _dtype


@wp.kernel
def _reset_load_voltage(
    world: wp.array[wp.int32],
    world_count: int,
    world_mask: wp.array[wp.bool],
    load_start: wp.array[wp.int32],
    loads: wp.array[wp.int32],
    voltage: wp.array[float],
    load_voltage: wp.array[float],
):
    b = wp.tid()
    if _selected(b, world, world_count, world_mask):
        for k in range(load_start[b], load_start[b + 1]):
            load_voltage[loads[k]] = voltage[b]


class PowerSupplyBase:
    """Base class for the power supplies of actuators.

    One object holds ``B`` supplies of the same type. Each supply sums the
    current of its loads, the motors of actuators (see
    :class:`~newton.actuators.MotorDC`), and publishes one bus voltage to all
    of them: 0 V once it has cut off, and otherwise its settled voltage behind
    a first-order lag of time constant :attr:`bus_time_constant`. A load reads
    the voltage of the previous step, but it also reports how its current
    varies with the voltage, so the supply settles, to first order, at the
    voltage where its circuit and its loads agree. The loop is then stable
    whatever the resistance of the supply, and only approximate while a
    current limit acts on the duty of a motor.

    As for an :class:`~newton.actuators.Actuator`, a supply that keeps no
    state between steps (see :meth:`is_stateful`) needs no :class:`State`.

    Subclasses implement :meth:`resolve_arguments`, :meth:`initial_state` and
    :meth:`advance`, :meth:`new_state` when their :class:`State` holds more
    arrays, and :meth:`stack` when an argument is not a scalar.
    """

    class Cutoff(IntEnum):
        """Why a supply disconnected, as stored in :attr:`PowerSupplyBase.State.cutoff`."""

        NONE = 0
        """Connected."""
        UNDERVOLTAGE = 1
        """The voltage fell below the supply's minimum."""
        OVERVOLTAGE = 2
        """The voltage rose above the supply's maximum."""
        EMPTY = 3
        """The supply ran empty."""

    class State:
        """State of the supplies of one object, double-buffered like the state of an :class:`~newton.actuators.Actuator`."""

        def __init__(self, num_power_supplies: int, device: Devicelike, *, requires_grad: bool = False):
            self.voltage = wp.zeros(num_power_supplies, dtype=float, device=device, requires_grad=requires_grad)
            """Bus voltage [V], shape (B,)."""
            self.current = wp.zeros(num_power_supplies, dtype=float, device=device, requires_grad=requires_grad)
            """Total current of the step that produced this state [A], shape (B,)."""
            self.cutoff = wp.zeros(num_power_supplies, dtype=wp.int32, device=device)
            """Why each supply disconnected, a :class:`~newton.actuators.PowerSupplyBase.Cutoff` value, shape (B,)."""

        def assign(self, other: PowerSupplyBase.State) -> None:
            """Copy *other*, a state of the same type, into this one.

            See :meth:`Actuator.State.assign <newton.actuators.Actuator.State.assign>`.
            """
            if type(other) is not type(self):
                raise TypeError(f"Cannot assign {type(other).__name__} to {type(self).__name__}")
            for name, value in vars(self).items():
                if isinstance(value, wp.array):
                    wp.copy(value, getattr(other, name))

    @classmethod
    def resolve_arguments(cls, args: dict[str, Any]) -> dict[str, Any]:
        """Validate the arguments of one supply and fill in defaults.

        Args:
            args: User-provided arguments.

        Returns:
            One value per parameter array of ``__init__``.

        Raises:
            ValueError: An argument is unknown, missing or out of range.
        """
        raise NotImplementedError(f"{cls.__name__} must implement resolve_arguments")

    @classmethod
    def stack(
        cls, resolved: Sequence[Mapping[str, Any]], *, device: Devicelike = None, requires_grad: bool = False
    ) -> dict[str, wp.array]:
        """Stack the resolved arguments of several supplies into the arrays of ``__init__``.

        Args:
            resolved: Arguments of each supply, as returned by :meth:`resolve_arguments`.
            device: Device of the arrays.
            requires_grad: Whether the arrays require gradients.

        Returns:
            One array of shape ``(B,)`` per argument.
        """
        return {
            key: wp.array([r[key] for r in resolved], dtype=float, device=device, requires_grad=requires_grad)
            for key in resolved[0]
        }

    @classmethod
    def _validate_names(cls, args: dict[str, Any], known: Sequence[str], required: Sequence[str] = ()) -> None:
        if unknown := set(args) - set(known):
            raise ValueError(f"{cls.__name__} got unknown argument(s) {sorted(unknown)}; expected {sorted(known)}")
        for name in required:
            if name not in args:
                raise ValueError(f"{cls.__name__} requires '{name}' argument")

    @staticmethod
    def _non_negative(name: str, value: Any, *, allow_inf: bool = False) -> float:
        number = float(value)
        if not (number >= 0.0 and (allow_inf or math.isfinite(number))):
            raise ValueError(f"{name} must be non-negative, got {value!r}")
        return number

    def __init__(
        self,
        load_start: wp.array[wp.int32],
        loads: wp.array[wp.int32],
        *,
        bus_time_constant: wp.array[float] | None = None,
        world: wp.array[wp.int32] | None = None,
        world_count: int = 0,
    ):
        """Initialize the power supplies.

        Args:
            load_start: Start of each supply's loads in *loads*. Shape ``(B + 1,)``.
            loads: Loads of all supplies, sorted by supply, so that supply ``b``
                powers ``loads[load_start[b]:load_start[b + 1]]``.
            bus_time_constant: Time constant of the bus lag [s], 0 for none.
                Shape ``(B,)``. ``None`` is 0 for every supply.
            world: World of each supply, ``-1`` for none. Shape ``(B,)``.
                ``None`` places every supply outside any world.
            world_count: Number of worlds.
        """
        self.num_power_supplies = load_start.shape[0] - 1
        """Number of power supplies B."""
        self.device = load_start.device
        self.load_start = load_start
        """Start of each supply's loads in :attr:`loads`, shape (B + 1,)."""
        self.loads = loads
        """Loads of all supplies, sorted by supply."""
        count = self.num_power_supplies
        self.bus_time_constant = (
            bus_time_constant if bus_time_constant is not None else wp.zeros(count, dtype=float, device=self.device)
        )
        """Time constant of the bus lag [s], shape (B,)."""
        self.world = world if world is not None else wp.full(count, -1, dtype=wp.int32, device=self.device)
        """World of each supply, ``-1`` for none, shape (B,)."""
        self.world_count = world_count
        """Number of worlds."""
        self._check_shapes("bus_time_constant", "world")
        self.requires_grad = self.bus_time_constant.requires_grad
        """Whether a parameter array requires gradients, so that :meth:`state` allocates gradients."""
        self._terminal_voltage = wp.zeros(count, dtype=float, device=self.device)
        self._total_conductance = wp.zeros(count, dtype=float, device=self.device)
        self._load_voltage = wp.zeros(count, dtype=float, device=self.device)
        self._reference: PowerSupplyBase.State | None = None
        self._stateless_states: tuple[PowerSupplyBase.State, PowerSupplyBase.State] | None = None

    def _check_shapes(self, *names: str, width: int | None = None) -> None:
        """Raise ``ValueError`` unless each named array has shape ``(B,)``, or ``(B, width)``."""
        expected = (self.num_power_supplies,) if width is None else (self.num_power_supplies, width)
        for name in names:
            shape = getattr(self, name).shape
            if shape != expected:
                raise ValueError(f"{name} shape {shape} must be {expected}")

    def is_stateful(self) -> bool:
        """Return True if the supplies keep a state between steps.

        A stateless supply needs no :class:`State`: :meth:`state` returns
        ``None``, and :meth:`step` and :meth:`reset` take none.
        """
        return True

    def state(self, requires_grad: bool | None = None) -> PowerSupplyBase.State | None:
        """Return a new state at the initial condition of every supply, or None if stateless.

        Args:
            requires_grad: Whether the state arrays require gradients. ``None``
                uses :attr:`requires_grad`. Pass ``True`` to differentiate
                through the load currents or the state when no parameter
                requires gradients.
        """
        if not self.is_stateful():
            return None
        state = self.new_state(self.requires_grad if requires_grad is None else requires_grad)
        self._fill_initial_state(state)
        if self._reference is None:
            self._reference = self.new_state(self.requires_grad)
        return state

    def step(
        self,
        sim_control: Any,
        current_state: PowerSupplyBase.State | None = None,
        next_state: PowerSupplyBase.State | None = None,
        dt: float | None = None,
        *,
        next_control: Any | None = None,
    ) -> None:
        """Advance the supplies by *dt* and publish their new voltage to their loads.

        Reads ``actuator_supply_current``, and ``actuator_supply_conductance``
        with ``actuator_supply_voltage`` if present, from *sim_control*, and
        writes ``actuator_supply_voltage`` to *next_control*. Call once per
        step, after the actuators have stepped.

        Args:
            sim_control: Object carrying ``actuator_supply_current``, e.g.
                :class:`~newton.Control`. Without ``actuator_supply_conductance``,
                the loads count as constant currents.
            current_state: State at the start of the step. ``None`` for a
                stateless supply.
            next_state: State to write; must not be *current_state*. ``None``
                for a stateless supply.
            dt: Timestep [s]. Required unless the supply is stateless.
            next_control: Object carrying ``actuator_supply_voltage`` for the
                next step. ``None`` writes it to *sim_control*.
        """
        name = type(self).__name__
        load_current = _require_array(sim_control, "actuator_supply_current")
        load_conductance = _get_attribute(sim_control, "actuator_supply_conductance", None)
        supply_voltage = None if load_conductance is None else _require_array(sim_control, "actuator_supply_voltage")
        next_voltage = _require_array(sim_control if next_control is None else next_control, "actuator_supply_voltage")
        if current_state is None and next_state is None and not self.is_stateful():
            current_state, next_state = self._states_of_stateless_step(self.requires_grad or load_current.requires_grad)
            dt = 0.0 if dt is None else dt
        if dt is None:
            raise ValueError(f"{name}.step() requires dt")
        if current_state is None or next_state is None:
            raise ValueError(f"{name}.step() requires current_state and next_state; create them with state()")
        if next_state is current_state:
            raise ValueError(f"{name}.step() requires two distinct states")
        if load_current.requires_grad and not (
            current_state.current.requires_grad and next_state.current.requires_grad
        ):
            raise ValueError(
                f"{name}.step() got a differentiable actuator_supply_current and states without gradients; "
                "create them with state(requires_grad=True)"
            )
        terminal_voltage, total_conductance, load_voltage = (
            self._terminal_voltage,
            self._total_conductance,
            self._load_voltage,
        )
        if self.requires_grad or load_current.requires_grad or current_state.voltage.requires_grad:
            # Fresh arrays per step keep the values recorded on a tape.
            terminal_voltage, total_conductance, load_voltage = (
                wp.zeros_like(a, requires_grad=True) for a in (terminal_voltage, total_conductance, load_voltage)
            )
        wp.launch(
            _gather_loads,
            dim=self.num_power_supplies,
            inputs=[self.load_start, self.loads, load_current, load_conductance, supply_voltage, current_state.cutoff],
            outputs=[next_state.current, total_conductance, load_voltage, next_state.cutoff],
            device=self.device,
        )
        self.advance(
            next_state.current, total_conductance, load_voltage, current_state, next_state, terminal_voltage, float(dt)
        )
        wp.launch(
            _publish_bus_voltage,
            dim=self.num_power_supplies,
            inputs=[
                self.load_start,
                self.loads,
                self.bus_time_constant,
                next_state.cutoff,
                terminal_voltage,
                current_state.voltage,
                float(dt),
            ],
            outputs=[next_state.voltage, next_voltage],
            device=self.device,
        )

    def reset(
        self,
        sim_control: Any,
        state: PowerSupplyBase.State | None = None,
        *,
        world_mask: wp.array[wp.bool] | None = None,
    ) -> None:
        """Restore the initial condition of the selected supplies and publish their voltage.

        Args:
            sim_control: Object carrying ``actuator_supply_voltage``, written
                for the loads of the selected supplies, e.g. :class:`~newton.Control`.
            state: State to reset, i.e. the *current_state* of the next
                :meth:`step`. ``None`` for a stateless supply.
            world_mask: Optional boolean mask of shape ``(world_count + 1,)``
                specifying which worlds to reset. Entries before the last select
                local worlds by index, and the final entry selects supplies
                whose world is ``-1``. If ``None``, all supplies are reset.
        """
        if state is None and self.is_stateful():
            raise ValueError(f"{type(self).__name__}.reset() requires state")
        world_mask = normalize_reset_world_mask(world_mask, world_count=self.world_count, device=self.device)
        if self._reference is None:
            self._reference = self.new_state(self.requires_grad)
        self._fill_initial_state(self._reference)
        selection = [self.world, self.world_count, world_mask]
        for name, target in vars(state).items() if state is not None else ():
            if isinstance(target, wp.array):
                wp.launch(
                    _reset_rows_1d if target.ndim == 1 else _reset_rows_2d,
                    dim=target.shape,
                    inputs=[*selection, getattr(self._reference, name)],
                    outputs=[target],
                    device=self.device,
                )
        wp.launch(
            _reset_load_voltage,
            dim=self.num_power_supplies,
            inputs=[*selection, self.load_start, self.loads, self._reference.voltage],
            outputs=[_require_array(sim_control, "actuator_supply_voltage")],
            device=self.device,
        )

    def _states_of_stateless_step(self, requires_grad: bool) -> tuple[PowerSupplyBase.State, PowerSupplyBase.State]:
        """Return the buffers a stateless supply steps with: an unused current state and a next state."""
        if self._stateless_states is None:
            self._stateless_states = (self.new_state(False), self.new_state(False))
        if requires_grad:
            # Fresh arrays per step keep the values recorded on a tape.
            return self.new_state(True), self.new_state(True)
        return self._stateless_states

    def _fill_initial_state(self, state: PowerSupplyBase.State) -> None:
        state.current.zero_()
        state.cutoff.zero_()
        self.initial_state(state)

    def new_state(self, requires_grad: bool) -> PowerSupplyBase.State:
        """Allocate a state without filling it.

        :meth:`state` and :meth:`reset` call it. Override it when the
        :class:`State` of the subclass takes further arguments.

        Args:
            requires_grad: Whether the state arrays require gradients.
        """
        return type(self).State(self.num_power_supplies, self.device, requires_grad=requires_grad)

    def initial_state(self, state: PowerSupplyBase.State) -> None:
        """Write the initial condition of every supply to *state*.

        Subclasses write their own state arrays and ``state.voltage``, the
        open-circuit voltage [V]. :meth:`state` and :meth:`reset` call it
        after clearing ``state.current`` and ``state.cutoff``.

        Args:
            state: State to fill.
        """
        raise NotImplementedError(f"{type(self).__name__} must implement initial_state")

    def advance(
        self,
        total_current: wp.array[float],
        total_conductance: wp.array[float],
        load_voltage: wp.array[float],
        current_state: PowerSupplyBase.State,
        next_state: PowerSupplyBase.State,
        terminal_voltage: wp.array[float],
        dt: float,
    ) -> None:
        """Advance the circuit of every supply by one step.

        Subclasses write their own arrays of *next_state*, the settled voltage
        to *terminal_voltage*, and a :class:`Cutoff` value to
        ``next_state.cutoff`` where a supply disconnects. :meth:`step` calls
        it after summing the load currents and before publishing the voltage.

        Near the voltage :math:`V_0` they read (*load_voltage*), the loads
        draw :math:`I + G (V - V_0)` at a voltage :math:`V`, with :math:`I`
        the *total_current* and :math:`G` the *total_conductance*. A circuit
        that settles at :math:`V_s - R I` writes the voltage where both agree,
        :math:`(V_s - R I + R G V_0) / (1 + R G)`, which keeps the loop stable.

        Args:
            total_current: Total load current of each supply [A], shape (B,).
            total_conductance: Sum of the slopes ``dI/dV`` of the load
                currents of each supply [S], shape (B,).
            load_voltage: Voltage the loads of each supply read this step
                [V], shape (B,).
            current_state: State at the start of the step.
            next_state: State at the end of the step. Its ``current`` and
                ``cutoff`` already hold the total current and the cutoff
                carried over from *current_state*.
            terminal_voltage: Settled voltage of each supply, before the bus
                lag [V], shape (B,). Written by this method.
            dt: Timestep [s].
        """
        raise NotImplementedError(f"{type(self).__name__} must implement advance")
