# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Any

import warp as wp

from .base import PowerSupplyBase


@wp.kernel
def _dc_source_advance(
    nominal_voltage: wp.array[float],
    resistance: wp.array[float],
    total_current: wp.array[float],
    terminal_voltage: wp.array[float],
):
    b = wp.tid()
    terminal_voltage[b] = nominal_voltage[b] - resistance[b] * total_current[b]


class PowerSupplyDCSource(PowerSupplyBase):
    """Linear DC source: an ideal voltage source behind a series resistance.

    The source of nominal voltage :math:`E` settles at :math:`E - R I` under
    the signed sum :math:`I` of the currents of its loads, as in
    `BAM <https://github.com/Rhoban/bam>`_. A net regenerative current raises
    the voltage above :math:`E`, and the source never disconnects. A capacitor
    :math:`C` across the output is the bus lag of :class:`PowerSupplyBase`
    with time constant :math:`R C`. Without a lag the source keeps no state,
    and :meth:`step` takes only the control.

    With :class:`~newton.actuators.MotorDC` loads of conductance
    :math:`G = \\sum d_{\\max}^2 / R_{\\text{motor}}` and no active current
    limit, the loop settles while :math:`R G < 1` without the capacitor.
    """

    @classmethod
    def resolve_arguments(cls, args: dict[str, Any]) -> dict[str, Any]:
        """Validate the arguments of one source and fill in defaults.

        Args:
            args: ``nominal_voltage`` [V], required; ``resistance`` [Ω],
                default 0; and ``bus_time_constant`` [s], default 0, or
                ``capacitance`` [F] for ``resistance * capacitance``.
        """
        cls._validate_names(
            args,
            known=("nominal_voltage", "resistance", "bus_time_constant", "capacitance"),
            required=("nominal_voltage",),
        )
        if "bus_time_constant" in args and "capacitance" in args:
            raise ValueError(f"{cls.__name__} takes bus_time_constant or capacitance, not both")
        resistance = cls._non_negative("resistance", args.get("resistance", 0.0))
        if "capacitance" in args:
            bus_time_constant = resistance * cls._non_negative("capacitance", args["capacitance"])
        else:
            bus_time_constant = cls._non_negative("bus_time_constant", args.get("bus_time_constant", 0.0))
        return {
            "nominal_voltage": cls._non_negative("nominal_voltage", args["nominal_voltage"]),
            "resistance": resistance,
            "bus_time_constant": bus_time_constant,
        }

    def __init__(
        self,
        nominal_voltage: wp.array[float],
        resistance: wp.array[float],
        load_start: wp.array[wp.int32],
        loads: wp.array[wp.int32],
        *,
        bus_time_constant: wp.array[float] | None = None,
        world: wp.array[wp.int32] | None = None,
        world_count: int = 0,
    ):
        """Initialize the DC sources; the other arguments are those of :class:`PowerSupplyBase`.

        Args:
            nominal_voltage: Open-circuit voltage :math:`E` [V]. Shape ``(B,)``.
            resistance: Series resistance :math:`R` [Ω]. Shape ``(B,)``.
        """
        super().__init__(load_start, loads, bus_time_constant=bus_time_constant, world=world, world_count=world_count)
        self.nominal_voltage = nominal_voltage
        """Open-circuit voltage [V], shape (B,)."""
        self.resistance = resistance
        """Series resistance [Ω], shape (B,)."""
        self._check_shapes("nominal_voltage", "resistance")
        self.requires_grad = self.requires_grad or nominal_voltage.requires_grad or resistance.requires_grad
        self._stateful = bool(self.bus_time_constant.numpy().any())

    def is_stateful(self) -> bool:
        """Return True if a source had a bus lag at construction; without one, a source keeps no state."""
        return self._stateful

    def initial_state(self, state: PowerSupplyBase.State) -> None:
        wp.copy(state.voltage, self.nominal_voltage)

    def advance(
        self,
        total_current: wp.array[float],
        current_state: PowerSupplyBase.State,
        next_state: PowerSupplyBase.State,
        terminal_voltage: wp.array[float],
        dt: float,
    ) -> None:
        wp.launch(
            _dc_source_advance,
            dim=self.num_power_supplies,
            inputs=[self.nominal_voltage, self.resistance, total_current],
            outputs=[terminal_voltage],
            device=self.device,
        )
