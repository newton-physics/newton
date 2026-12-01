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
    the signed sum :math:`I` of the currents of its loads, e.g. a bench supply
    or a tether; :math:`R = 0` is an ideal source, and the constant-resistance
    supply of `BAM <https://github.com/Rhoban/bam>`_. A net regenerative current
    raises the voltage above :math:`E`, as the source absorbs it. The source
    never disconnects.

    A capacitor :math:`C` across the output, e.g. the bus capacitance of the
    motor drivers, is the bus lag of :class:`PowerSupplyBase` with time
    constant :math:`R C`. With :math:`\\alpha = e^{-\\Delta t / (R C)}` and
    the conductance :math:`G = \\sum d_{\\max}^2 / R_{\\text{motor}}` of
    :class:`~newton.actuators.MotorDC` loads behind a DUTY-configured
    :class:`~newton.actuators.DrivePD` without an active current limit, the
    loop settles while :math:`(1 - \\alpha)(1 + R G) < 2`, and without the
    capacitor while :math:`R G < 1`.
    """

    @classmethod
    def resolve_arguments(cls, args: dict[str, Any]) -> dict[str, Any]:
        """Validate the arguments of one source and fill in defaults.

        Args:
            args: User-provided arguments. ``nominal_voltage`` [V] is required;
                ``resistance`` [Ω] defaults to 0, and ``bus_time_constant`` [s]
                to 0. ``capacitance`` [F] gives ``bus_time_constant =
                resistance * capacitance`` instead.

        Returns:
            ``nominal_voltage``, ``resistance`` and ``bus_time_constant``.

        Raises:
            ValueError: An argument is unknown, ``nominal_voltage`` is missing,
                a value is negative, or both ``bus_time_constant`` and
                ``capacitance`` are given.
        """
        cls._validate_names(
            args,
            known=("nominal_voltage", "resistance", "bus_time_constant", "capacitance"),
            required=("nominal_voltage",),
        )
        resistance = cls._non_negative("resistance", args.get("resistance", 0.0))
        return {
            "nominal_voltage": cls._non_negative("nominal_voltage", args["nominal_voltage"]),
            "resistance": resistance,
            "bus_time_constant": cls._resolve_bus_time_constant(args, resistance),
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
        """Initialize the DC sources.

        Args:
            nominal_voltage: Open-circuit voltage :math:`E` [V]. Shape ``(B,)``.
            resistance: Series resistance :math:`R` [Ω]. Shape ``(B,)``.
            load_start: See :meth:`PowerSupplyBase.__init__`.
            loads: See :meth:`PowerSupplyBase.__init__`.
            bus_time_constant: See :meth:`PowerSupplyBase.__init__`.
            world: See :meth:`PowerSupplyBase.__init__`.
            world_count: See :meth:`PowerSupplyBase.__init__`.

        Raises:
            ValueError: An array does not have one entry per supply.
        """
        super().__init__(load_start, loads, bus_time_constant=bus_time_constant, world=world, world_count=world_count)
        self.nominal_voltage = nominal_voltage
        """Open-circuit voltage [V], shape (B,)."""
        self.resistance = resistance
        """Series resistance [Ω], shape (B,)."""
        self._check_shapes("nominal_voltage", "resistance")
        self.requires_grad = self.requires_grad or nominal_voltage.requires_grad or resistance.requires_grad

    def _initial_state(self, state: PowerSupplyBase.State) -> None:
        wp.copy(state.voltage, self.nominal_voltage)

    def _advance(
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
