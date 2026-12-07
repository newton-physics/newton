.. SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
.. SPDX-License-Identifier: CC-BY-4.0

newton.actuators
================

GPU-accelerated actuator models for physics simulations.

This module provides a modular library of actuator components — drives,
clamping, motors, command interfaces such as delay, sensors and transmissions — that compute joint effort from
simulation state and control targets. Components are composed into an :class:`Actuator` instance
and registered with :meth:`~newton.ModelBuilder.add_actuator` during model
construction.

.. experimental::

    The actuator API may change without prior notice. Feedback is welcome —
    please file issues or discussion threads.

.. py:module:: newton.actuators
.. currentmodule:: newton.actuators

.. rubric:: Classes

.. autosummary::
   :toctree: _generated
   :nosignatures:

   Actuator
   ActuatorParsed
   ActuatorSensorBase
   ActuatorSensorEncoder
   ClampingBase
   ClampingCurrentDuty
   ClampingDCMotor
   ClampingMaxEffort
   ClampingPositionBased
   CommandInterfaceBase
   CommandInterfaceDelay
   ComponentKind
   DriveBase
   DriveNeuralGRU
   DriveNeuralLSTM
   DriveNeuralMLP
   DriveOutputSpace
   DrivePD
   DrivePID
   JointSpaceResponse
   MotorDC
   PowerSupplyBase
   PowerSupplyBattery
   PowerSupplyDCSource
   SchemaNames
   TransmissionBase
   TransmissionDirect
   TransmissionFixed

.. rubric:: Functions

.. autosummary::
   :toctree: _generated
   :signatures: long

   get_actuator_schemas
   parse_actuator_prim
   register_actuator_component

.. rubric:: Deprecated

.. list-table::
   :header-rows: 1

   * - Name
     - Guidance
   * - ``Delay``
     - Deprecated in 1.9; use CommandInterfaceDelay instead.
