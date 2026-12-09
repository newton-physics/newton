# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""GPU-accelerated actuator models for physics simulations.

This module provides a modular library of actuator components — controls,
clamping, motors, command interfaces such as delay, sensors and transmissions — that compute joint effort from
simulation state and control targets. Components are composed into an :class:`Actuator` instance,
either registered with :meth:`~newton.ModelBuilder.add_actuator` during model
construction or constructed directly.

.. experimental::

    The actuator API may change without prior notice. Feedback is welcome —
    please file issues or discussion threads.
"""

import warnings
from typing import TYPE_CHECKING

from ._src.actuators import (
    Actuator,
    ActuatorControlBase,
    ActuatorControlNeuralGRU,
    ActuatorControlNeuralLSTM,
    ActuatorControlNeuralMLP,
    ActuatorControlPD,
    ActuatorControlPID,
    ActuatorParsed,
    ActuatorSensorBase,
    ActuatorSensorEncoder,
    ClampingBase,
    ClampingCurrentDuty,
    ClampingEffortSpeed,
    ClampingMaxEffort,
    ClampingPositionBased,
    CommandInterfaceBase,
    CommandInterfaceDelay,
    ComponentKind,
    JointSpaceResponse,
    MotorDC,
    OutputSpace,
    PowerSupplyBase,
    PowerSupplyBattery,
    PowerSupplyDCSource,
    SchemaNames,
    StateSpace,
    TransmissionBase,
    TransmissionDirect,
    TransmissionFixed,
    TransmissionSite,
    get_actuator_schemas,
    parse_actuator_prim,
    register_actuator_component,
)
from ._src.exceptions import NewtonDeprecationWarning

__all__ = [
    "Actuator",
    "ActuatorControlBase",
    "ActuatorControlNeuralGRU",
    "ActuatorControlNeuralLSTM",
    "ActuatorControlNeuralMLP",
    "ActuatorControlPD",
    "ActuatorControlPID",
    "ActuatorParsed",
    "ActuatorSensorBase",
    "ActuatorSensorEncoder",
    "ClampingBase",
    "ClampingCurrentDuty",
    "ClampingEffortSpeed",
    "ClampingMaxEffort",
    "ClampingPositionBased",
    "CommandInterfaceBase",
    "CommandInterfaceDelay",
    "ComponentKind",
    "JointSpaceResponse",
    "MotorDC",
    "OutputSpace",
    "PowerSupplyBase",
    "PowerSupplyBattery",
    "PowerSupplyDCSource",
    "SchemaNames",
    "StateSpace",
    "TransmissionBase",
    "TransmissionDirect",
    "TransmissionFixed",
    "TransmissionSite",
    "get_actuator_schemas",
    "parse_actuator_prim",
    "register_actuator_component",
]

if TYPE_CHECKING:
    ClampingDCMotor = ClampingEffortSpeed
    Delay = CommandInterfaceDelay
    DriveBase = ActuatorControlBase
    DriveNeuralGRU = ActuatorControlNeuralGRU
    DriveNeuralLSTM = ActuatorControlNeuralLSTM
    DriveNeuralMLP = ActuatorControlNeuralMLP
    DrivePD = ActuatorControlPD
    DrivePID = ActuatorControlPID

_DEPRECATED_SYMBOLS = {
    "ClampingDCMotor": ClampingEffortSpeed,
    "Delay": CommandInterfaceDelay,
    "DriveBase": ActuatorControlBase,
    "DriveNeuralGRU": ActuatorControlNeuralGRU,
    "DriveNeuralLSTM": ActuatorControlNeuralLSTM,
    "DriveNeuralMLP": ActuatorControlNeuralMLP,
    "DrivePD": ActuatorControlPD,
    "DrivePID": ActuatorControlPID,
}

__deprecated_symbols__ = {
    name: f"Deprecated in 1.9; use {value.__name__} instead." for name, value in _DEPRECATED_SYMBOLS.items()
}


def __getattr__(name: str):
    try:
        value = _DEPRECATED_SYMBOLS[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None

    replacement = value.__name__
    version = __deprecated_symbols__[name].split()[2].rstrip(";")
    warnings.warn(
        f"newton.actuators.{name} is deprecated in Newton {version}; use newton.actuators.{replacement} instead.",
        NewtonDeprecationWarning,
        stacklevel=2,
    )
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_DEPRECATED_SYMBOLS))
