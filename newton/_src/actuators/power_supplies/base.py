# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import warp as wp

from ...core.reset import normalize_reset_world_mask
from ...core.types import Devicelike


@wp.func
def _selected(b: int, world: wp.array[wp.int32], world_count: int, world_mask: wp.array[wp.bool]) -> bool:
    if not world_mask:
        return True
    w = world[b]
    if w < 0:
        w = world_count
    return world_mask[w]


@wp.kernel
def _gather_load_current(
    load_start: wp.array[wp.int32],
    loads: wp.array[wp.int32],
    load_current: wp.array[float],
    cutoff_in: wp.array[wp.int32],
    total_current: wp.array[float],
    cutoff_out: wp.array[wp.int32],
):
    b = wp.tid()
    total = float(0.0)
    for k in range(load_start[b], load_start[b + 1]):
        total += load_current[loads[k]]
    total_current[b] = total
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
    target = wp.max(terminal_voltage[b], 0.0)
    tau = bus_time_constant[b]
    voltage = target
    if cutoff[b] != 0:
        voltage = 0.0
    elif tau > 0.0:
        voltage = target + (voltage_in[b] - target) * wp.exp(-dt / tau)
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
for _dtype in (wp.float32, wp.int32):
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

    One object holds ``B`` supplies of the same type. Each supply powers a set
    of loads, the motors of actuators (see :class:`~newton.actuators.MotorDC`),
    sums the current they draw and publishes one bus voltage to all of them.
    A supply never limits a load; it only sets the voltage, which is 0 V once
    the supply has cut off. The loads index per-actuator arrays such as
    ``control.actuator_supply_current`` and ``control.actuator_supply_voltage``.

    The loads and the supplies form an explicit loop: a load computes its
    current from the voltage of the previous step, and :meth:`step` turns these
    currents into the voltage of the next step. The settled voltage of a supply
    reaches its loads through a first-order lag of time constant
    :attr:`bus_time_constant`, integrated exactly over the step.

    Subclasses implement :meth:`resolve_arguments`, :meth:`_initial_state` and
    :meth:`_advance`, :meth:`_new_state` when their :class:`State` holds more
    arrays, and :meth:`stack` when an argument is not a scalar. The base class sums the currents, applies the bus lag and the
    cutoff, publishes the voltage, and implements :meth:`state` and :meth:`reset`.

    **Validation contract:** :meth:`resolve_arguments` validates the values of
    one supply before they are batched into Warp arrays. ``__init__`` receives
    the arrays and validates shapes only.
    """

    CUTOFF_NONE = 0
    """Connected."""
    CUTOFF_UNDERVOLTAGE = 1
    """Disconnected because the voltage fell below the supply's minimum."""
    CUTOFF_OVERVOLTAGE = 2
    """Disconnected because the voltage rose above the supply's maximum."""
    CUTOFF_EMPTY = 3
    """Disconnected because the supply ran empty."""

    class State:
        """State of the supplies of one object, double-buffered like the state of an :class:`~newton.actuators.Actuator`."""

        def __init__(self, num_power_supplies: int, device: Devicelike, requires_grad: bool = False):
            self.voltage = wp.zeros(num_power_supplies, dtype=float, device=device, requires_grad=requires_grad)
            """Bus voltage [V], shape (B,)."""
            self.current = wp.zeros(num_power_supplies, dtype=float, device=device, requires_grad=requires_grad)
            """Total current of the step that produced this state [A], shape (B,)."""
            self.cutoff = wp.zeros(num_power_supplies, dtype=wp.int32, device=device)
            """``CUTOFF_NONE``, or the reason the supply disconnected, shape (B,)."""

        def assign(self, other: PowerSupplyBase.State) -> None:
            """Copy the state held by *other* into this one.

            Use it in place of the final swap of an odd-length CUDA graph
            region, as with :meth:`Actuator.State.assign <newton.actuators.Actuator.State.assign>`.

            Args:
                other: State of the same type to copy from.

            Raises:
                TypeError: *other* is not of the same type.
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
            One value per parameter array of ``__init__``, a ``float`` or a
            tuple of ``float``.

        Raises:
            ValueError: An argument is unknown, missing or out of range.
        """
        raise NotImplementedError(f"{cls.__name__} must implement resolve_arguments")

    @classmethod
    def stack(
        cls, resolved: Sequence[Mapping[str, Any]], device: Devicelike = None, requires_grad: bool = False
    ) -> dict[str, wp.array]:
        """Stack the resolved arguments of several supplies into the arrays of ``__init__``.

        Each argument gives one array of shape ``(B,)``. Override it for
        arguments that are not scalars.

        Args:
            resolved: Arguments of each supply, as returned by :meth:`resolve_arguments`.
            device: Device of the arrays.
            requires_grad: Whether the arrays require gradients.

        Returns:
            One array per argument.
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

    @classmethod
    def _resolve_bus_time_constant(cls, args: dict[str, Any], resistance: float) -> float:
        """Return ``bus_time_constant`` [s], or ``resistance * capacitance`` when ``capacitance`` [F] is given."""
        if "bus_time_constant" in args and "capacitance" in args:
            raise ValueError(f"{cls.__name__} takes bus_time_constant or capacitance, not both")
        if "capacitance" in args:
            return resistance * cls._non_negative("capacitance", args["capacitance"])
        return cls._non_negative("bus_time_constant", args.get("bus_time_constant", 0.0))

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
            world_count: Number of worlds, which sets the shape of the mask in
                :meth:`reset`.

        Raises:
            ValueError: *bus_time_constant* or *world* does not have one entry per supply.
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
        self._reference: PowerSupplyBase.State | None = None

    def _check_shapes(self, *names: str, width: int | None = None) -> None:
        """Raise ``ValueError`` unless each named array has shape ``(B,)``, or ``(B, width)``."""
        expected = (self.num_power_supplies,) if width is None else (self.num_power_supplies, width)
        for name in names:
            shape = getattr(self, name).shape
            if shape != expected:
                raise ValueError(f"{name} shape {shape} must be {expected}")

    def state(self) -> PowerSupplyBase.State:
        """Create a state at the initial condition of every supply.

        Call it before capturing a graph that calls :meth:`reset`.

        Returns:
            A new state.
        """
        state = self._new_state()
        self._fill_initial_state(state)
        if self._reference is None:
            self._reference = self._new_state()
        return state

    def step(
        self,
        load_current: wp.array[float],
        load_voltage: wp.array[float],
        current_state: PowerSupplyBase.State,
        next_state: PowerSupplyBase.State,
        dt: float,
    ) -> None:
        """Advance the supplies by *dt* and publish their new voltage to their loads.

        Call once per step, after the actuators have stepped.

        Args:
            load_current: Current each load draws [A], e.g.
                ``control.actuator_supply_current``; negative while a motor
                regenerates.
            load_voltage: Supply voltage of each load [V], written for the
                loads of every supply, e.g. ``actuator_supply_voltage`` of the
                ``Control`` the next actuator step reads.
            current_state: State at the start of the step.
            next_state: State to write; must not be *current_state*.
            dt: Timestep [s].

        Raises:
            ValueError: *dt* or a state is ``None``, or both states are the same object.
        """
        name = type(self).__name__
        if dt is None:
            raise ValueError(f"{name}.step() requires dt")
        if current_state is None or next_state is None:
            raise ValueError(f"{name}.step() requires current_state and next_state; create them with state()")
        if next_state is current_state:
            raise ValueError(f"{name}.step() requires two distinct states")
        terminal_voltage = self._terminal_voltage
        if self.requires_grad or load_current.requires_grad:
            # A fresh array per step keeps the values recorded on a tape.
            terminal_voltage = wp.zeros_like(terminal_voltage, requires_grad=True)
        wp.launch(
            _gather_load_current,
            dim=self.num_power_supplies,
            inputs=[self.load_start, self.loads, load_current, current_state.cutoff],
            outputs=[next_state.current, next_state.cutoff],
            device=self.device,
        )
        self._advance(next_state.current, current_state, next_state, terminal_voltage, float(dt))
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
            outputs=[next_state.voltage, load_voltage],
            device=self.device,
        )

    def reset(
        self,
        load_voltage: wp.array[float],
        state: PowerSupplyBase.State,
        *,
        world_mask: wp.array[wp.bool] | None = None,
    ) -> None:
        """Restore the initial condition of the selected supplies and publish their voltage.

        The initial condition is computed from the current parameter values.
        Call after resetting worlds.

        Args:
            load_voltage: Supply voltage of each load [V], written for the
                loads of the selected supplies.
            state: State to reset, i.e. the *current_state* of the next :meth:`step`.
            world_mask: Optional boolean mask of shape ``(world_count + 1,)``
                specifying which worlds to reset. Entries before the last select
                local worlds by index, and the final entry selects supplies
                whose world is ``-1``. If ``None``, all supplies are reset.
        """
        world_mask = normalize_reset_world_mask(world_mask, world_count=self.world_count, device=self.device)
        if self._reference is None:
            self._reference = self._new_state()
        self._fill_initial_state(self._reference)
        selection = [self.world, self.world_count, world_mask]
        for name, target in vars(state).items():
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
            inputs=[*selection, self.load_start, self.loads, state.voltage],
            outputs=[load_voltage],
            device=self.device,
        )

    def _fill_initial_state(self, state: PowerSupplyBase.State) -> None:
        state.current.zero_()
        state.cutoff.zero_()
        self._initial_state(state)

    def _new_state(self) -> PowerSupplyBase.State:
        """Allocate a state; override when :class:`State` takes further arguments."""
        return type(self).State(self.num_power_supplies, self.device, self.requires_grad)

    def _initial_state(self, state: PowerSupplyBase.State) -> None:
        """Write the initial condition of every supply into *state*.

        Writes the subclass's arrays and ``state.voltage``, the open-circuit
        voltage at that condition. ``current`` and ``cutoff`` are already zero.
        """
        raise NotImplementedError(f"{type(self).__name__} must implement _initial_state")

    def _advance(
        self,
        total_current: wp.array[float],
        current_state: PowerSupplyBase.State,
        next_state: PowerSupplyBase.State,
        terminal_voltage: wp.array[float],
        dt: float,
    ) -> None:
        """Advance the supplies by *dt* under *total_current* and write their settled voltage.

        Args:
            total_current: Total current of each supply [A], shape ``(B,)``.
            current_state: State at the start of the step.
            next_state: State to write: the subclass's arrays, and ``cutoff``
                when a supply disconnects; a cutoff is never cleared.
            terminal_voltage: Settled voltage of each supply [V], shape ``(B,)``, written.
            dt: Timestep [s].
        """
        raise NotImplementedError(f"{type(self).__name__} must implement _advance")
