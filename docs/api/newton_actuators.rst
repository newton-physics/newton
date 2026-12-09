.. SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
.. SPDX-License-Identifier: CC-BY-4.0

newton.actuators
================

GPU-accelerated actuator models for physics simulations.

This module provides a modular library of actuator components — controls,
clamping, motors, command interfaces such as delay, sensors and transmissions — that compute joint effort from
simulation state and control targets. Components are composed into an :class:`Actuator` instance,
either registered with :meth:`~newton.ModelBuilder.add_actuator` during model
construction or constructed directly.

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
   ActuatorControlBase
   ActuatorControlNeuralGRU
   ActuatorControlNeuralLSTM
   ActuatorControlNeuralMLP
   ActuatorControlPD
   ActuatorControlPID
   ActuatorParsed
   ActuatorSensorBase
   ActuatorSensorEncoder
   ClampingBase
   ClampingCurrentDuty
   ClampingEffortSpeed
   ClampingMaxEffort
   ClampingPositionBased
   CommandInterfaceBase
   CommandInterfaceDelay
   ComponentKind
   JointSpaceResponse
   MotorDC
   OutputSpace
   PowerSupplyBase
   PowerSupplyBattery
   PowerSupplyDCSource
   SchemaNames
   StateSpace
   TransmissionBase
   TransmissionDirect
   TransmissionFixed
   TransmissionSite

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
   * - ``ClampingDCMotor``
     - Deprecated in 1.9; use ClampingEffortSpeed instead.
   * - ``Delay``
     - Deprecated in 1.9; use CommandInterfaceDelay instead.
   * - ``DriveBase``
     - Deprecated in 1.9; use ActuatorControlBase instead.
   * - ``DriveNeuralGRU``
     - Deprecated in 1.9; use ActuatorControlNeuralGRU instead.
   * - ``DriveNeuralLSTM``
     - Deprecated in 1.9; use ActuatorControlNeuralLSTM instead.
   * - ``DriveNeuralMLP``
     - Deprecated in 1.9; use ActuatorControlNeuralMLP instead.
   * - ``DrivePD``
     - Deprecated in 1.9; use ActuatorControlPD instead.
   * - ``DrivePID``
     - Deprecated in 1.9; use ActuatorControlPID instead.
