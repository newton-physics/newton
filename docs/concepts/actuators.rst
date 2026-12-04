.. SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
.. SPDX-License-Identifier: CC-BY-4.0

.. currentmodule:: newton.actuators

Actuators
=========

.. experimental::

   The actuator API may change without prior notice. Feedback is welcome —
   please file issues or discussion threads.

Actuators provide composable implementations that read physics simulation
state, compute effort, and **accumulate** (scatter-add) the effort into
control arrays for application to the simulation.  The caller must zero the
output array before stepping actuators each frame.  The simulator does not
need to be part of Newton: actuators can be used in any simulator that
provides the state arrays and applies the computed effort.

.. _actuator-stepping:

Newton supports two actuation paths:

* **Internal joint drives** use the model's ``joint_target_ke`` and
  ``joint_target_kd`` drive gains and the control's position and velocity
  targets. The physics solver evaluates
  them during ``solver.step()``; there is no separate actuator step. This also
  applies to standard USD joint drives imported with
  :meth:`~newton.ModelBuilder.add_usd`, subject to the solver's
  :ref:`Joint feature support`.
* **External actuators** are :class:`Actuator` objects, including those created
  with :meth:`~newton.ModelBuilder.add_actuator` or imported from USD
  ``NewtonActuator`` prims. The caller must call ``actuator.step()`` before
  ``solver.step()``. Finalization creates ``model.actuators`` but the solver
  does not step them automatically. Power supplies in ``model.power_supplies``
  also require an explicit :meth:`PowerSupplyBase.step` after the actuators.

The rest of this page describes external Newton actuators.

Each :class:`Actuator` instance is **vectorized**: a single actuator object
operates on a batch of DOF indices in global state and control arrays, allowing
efficient integration into RL workflows with many parallel environments.

The goal is to provide canonical actuator models with support for
**differentiability** and **graphable execution**.  Actuators are designed to be easy to
customize and extend for specific actuator models.

Architecture
------------

An actuator is composed of six building blocks, applied in this order:

.. code-block:: text

   Actuator
   ├── Sensor        (optional: measures the joint positions and velocities, e.g. behind a backlash joint)
   │   └── ActuatorSensorEncoder           (encoder behind a passive output joint)
   ├── Transmission  (maps the joints onto one actuator coordinate, and the effort back)
   │   ├── TransmissionDirect      (default: one joint, effort applied without scaling)
   │   └── TransmissionFixed       (constant gear ratio and efficiency per joint)
   ├── CommandInterface  (optional: transforms the targets and feedforward)
   │   └── CommandInterfaceDelay   (delays the commands by N actuator timesteps)
   ├── Drive      (control law that computes raw effort, or the motor command)
   ├── Clamping[]  (optional: bounds the drive output in its declared space)
   │   ├── ClampingMaxEffort       (±max_effort symmetric clamp; EFFORT only)
   │   ├── ClampingCurrentDuty     (current estimate and duty limits; DUTY only)
   │   ├── ClampingDCMotor         (velocity-dependent saturation; EFFORT only)
   │   └── ClampingPositionBased   (position-dependent lookup table; EFFORT only)
   ├── Motor       (optional: converts motor voltage into actuator effort)
   │   └── MotorDC                 (DC motor, optionally on a power supply)
   └── Transmission  (maps the actuator effort back onto the joints; the same object as above)

**Sensor**
   Measures the joint positions and velocities before the transmission maps
   them, e.g. an encoder behind a passive backlash joint.  It works in joint
   space, so the transmission turns the measurement into actuator units.  The
   drive reads the measurement; the clamps and the motor read the actuator
   velocity of the simulated joints.  At most one sensor per actuator.

**Transmission**
   Maps the state at the start of each step, after the sensor, and the
   effort at its end.  It maps the joints of the actuator
   (:attr:`Actuator.indices`) onto one **actuator coordinate**, e.g. the motor
   angle behind a gearbox or the mean finger position of a gripper, and maps
   the actuator effort onto the joints in :attr:`Actuator.effort_indices`, by
   default the same DOFs, with the same ratios, so that power is conserved
   unless the transmission models losses.
   The default, :class:`TransmissionDirect`, reads the position and velocity
   from a single joint and applies the actuator's effort directly to that
   joint, without scaling.

**Command interface**
   Models how the commands reach the actuator: it transforms the control
   targets (positions, velocities, feedforward effort) before the drive,
   e.g. a command delay.  It does not see the actuator position and
   velocity; those come from the sensor and the transmission.  At most one
   command interface per actuator.

**Drive**
   Computes raw actuator effort [N or N·m] or dimensionless duty from the
   simulation state and control targets.  This is the actuator's control law.  Examples include PD,
   PID and neural-network-based control.  See the individual drive class
   documentation for the control-law equations.

   Drives select ``output_space=DriveOutputSpace.EFFORT`` (the default) or
   ``DUTY``. A motor (e.g. :class:`MotorDC`) requires DUTY; EFFORT drives require
   no motor. Gains, bias and feedforward must use the selected units; the flag
   does not convert them.

**Clamping**
   Clamps the drive output. The actuator applies its clamps in list order, but
   a USD import does not preserve their order, so a model should not depend on
   it. Each clamp's ``input_space`` must match the drive's ``output_space``.
   Effort clamps cannot be combined with a motor. There are no post-motor
   effort clamps. Current limiting uses firmware estimates of the motor
   parameters, by default the motor's own.

**Motor**
   Provides the supply voltage, and turns the motor voltage into the effort a
   motor produces at the actuator velocity (e.g. the motor speed behind a
   gear), e.g. with back-EMF.  A motor may draw
   from a power supply (see :ref:`actuator-power-supply`).  At most one motor per
   actuator.

   Before the motor runs, the actuator bounds duty to ``[-1, 1]`` even without
   a clamp, then multiplies it by the actual fixed or power-supply voltage.

An actuator drives one or more joints (:attr:`Actuator.indices`, shape
``(N,)`` with one joint per actuator, ``(joints, N)`` otherwise) and works
with one **actuator coordinate** ``s`` per actuator.  With :class:`TransmissionFixed`, ``s = Σ gear·q`` and joint ``j``
receives ``efficiency_j · gear_j · τ``, with ``efficiency`` 1 by default; the
efficiency scales only the effort.  The drive, its targets and gains, the clamps and the
motor all work in actuator units, as in MuJoCo.  For example, with
``gear=3``, a joint at 0.1 rad is an actuator at 0.3; a PD drive with
``kp=10`` and target 0.6 computes ``10 · (0.6 - 0.3) = 3`` at rest and the joint
receives 9 N·m; a ``ClampingMaxEffort`` limit of 2 N·m allows 6 N·m at the
joint.  With the default :class:`TransmissionDirect`, actuator units are joint
units.

The drive reads the actuator position and velocity, measured by the sensor if
the actuator has one.  The clamps read the same position, and the clamps and
the motor read the actuator velocity of the simulated joints, unchanged by
the sensor, e.g. the motor velocity for back-EMF.  With a transmission
other than :class:`TransmissionDirect`, the targets and feedforward are per
actuator: :class:`~newton.ModelBuilder` registers
``control.actuator_target_pos``, ``actuator_target_vel`` and
``actuator_feedforward``, one entry per actuator of the model.  Entry ``i``
belongs to the actuator with index ``i``, the value
:meth:`~newton.ModelBuilder.add_actuator` returned, so actuators are numbered
in the order they are added.  :meth:`~newton.ModelBuilder.replicate` adds the
copies world by world: with ``K`` actuators per copy, actuator ``k`` of world
``w`` has index ``w · K + k``, and
``control.actuator_target_pos.reshape((world_count, K))`` holds one row per
world.  With the
default :class:`TransmissionDirect`, the actuator reads ``joint_target_q``,
``joint_target_qd`` and ``joint_act`` at the joint it drives.  Drives with custom inputs
require :class:`TransmissionDirect` and no sensor.

Typical transmissions:

* Gearbox or belt: one joint with a gear ratio; the drive works with the
  motor angle.
* Gripper: ``gear=[0.5, 0.5]`` over both fingers; the drive works with the
  mean finger position ``0.5 qL + 0.5 qR``, half the opening, e.g. a target
  of 0.02, and each finger receives half the effort.
* Differential (e.g. a differential wrist, where two motors drive pitch and
  roll): two actuators share the two joints, e.g. with ``gear=[1, 1]`` and
  ``gear=[1, -1]``, and their efforts add up at the joints.

Backlash is not a transmission: the actuator drives the actuated joint, and
a :class:`ActuatorSensorEncoder` adds the passive backlash joint to the
measured position and velocity, ``q_actuated + q_backlash`` and
``q̇_actuated + q̇_backlash``.  The sensor runs before the transmission, so
with a gear the drive reads ``gear · (q_actuated + q_backlash)``, in actuator
units.  The motor still reads ``gear · q̇_actuated``.

The per-step pipeline is:

.. code-block:: text

   Sensor (optional) → Transmission state → Command interface (optional) → Supply voltage → Drive → Clamping (optional) → Motor (optional) → Transmission effort → State updates

Drives, clamping objects, command interfaces, sensors and transmissions are
pluggable: implement the :class:`DriveBase`, :class:`ClampingBase`,
:class:`CommandInterfaceBase`, :class:`ActuatorSensorBase` or
:class:`TransmissionBase` class to add new models.

.. deprecated:: 1.9

   ``Delay`` is renamed :class:`CommandInterfaceDelay`.  The ``delay``
   argument of :class:`Actuator`, the ``delay_steps`` argument of
   :meth:`~newton.ModelBuilder.add_actuator`, :attr:`Actuator.delay`,
   :attr:`Actuator.State.delay_state`, ``ModelBuilder.ActuatorEntry.delay_args``
   and ``ComponentKind.DELAY`` are deprecated.  Pass the delay as
   ``command_interface`` and read its state from
   :attr:`Actuator.State.command_interface_state`.

.. note::

   **Current limitations:** transmissions are constant gear ratios only (no
   pose-dependent linkages), and the
   actuators do not model
   actuator dynamics (inertia, friction, thermal effects).

Usage
-----

Actuators are registered during model construction with
:meth:`~newton.ModelBuilder.add_actuator` and are instantiated automatically
when the model is finalized:

.. testsetup:: actuator-usage

   import warp as wp
   import newton
   from newton.actuators import (
       Actuator, ClampingMaxEffort, DrivePD, CommandInterfaceDelay,
   )

   builder = newton.ModelBuilder()
   link = builder.add_link(mass=1.0, inertia=wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))
   joint = builder.add_joint_revolute(parent=-1, child=link, axis=newton.Axis.Z)
   builder.add_articulation([joint])
   dof_index = builder.joint_qd_start[joint]

.. testcode:: actuator-usage

   builder.add_actuator(
       DrivePD,
       index=dof_index,
       kp=100.0,
       kd=10.0,
       command_interface=(CommandInterfaceDelay, {"delay_steps": 5}),
       clamping=[(ClampingMaxEffort, {"max_effort": 50.0})],
   )

   model = builder.finalize()

Step the external actuators separately from the physics solver, once per
simulation substep. Actuators accumulate effort, so clear ``control.joint_f``
before the actuator loop (and add any other applied joint effort afterwards).
This loop also applies when :meth:`~newton.ModelBuilder.add_usd` populated
``model.actuators`` and ``model.power_supplies``:

.. testcode:: actuator-usage

   solver = newton.solvers.SolverFeatherstone(model)
   state_0, state_1 = model.state(), model.state()
   control = model.control()
   act_states = [actuator.state() for actuator in model.actuators]
   next_act_states = [actuator.state() for actuator in model.actuators]
   supply_states = [supply.state() for supply in model.power_supplies]
   next_supply_states = [supply.state() for supply in model.power_supplies]
   control.joint_target_q.fill_(0.5)
   dt = 0.001

   for _ in range(10):
       state_0.clear_forces()
       control.joint_f.zero_()
       for actuator, act_state, next_act_state in zip(model.actuators, act_states, next_act_states):
           actuator.step(state_0, control, act_state, next_act_state, dt=dt)
       act_states, next_act_states = next_act_states, act_states
       for supply, supply_state, next_supply_state in zip(model.power_supplies, supply_states, next_supply_states):
           supply.step(control, supply_state, next_supply_state, dt)
       supply_states, next_supply_states = next_supply_states, supply_states
       # Apply the computed effort and advance physics.
       solver.step(state_0, state_1, control, None, dt)
       state_0, state_1 = state_1, state_0

This model has no collision shapes, so the solver receives ``None`` for
contacts. For models with collision shapes, including USD imports, generate
contacts each substep with :meth:`newton.CollisionPipeline.collide` and pass
the contacts buffer to ``solver.step()`` instead of ``None``.

.. testcode:: actuator-usage
   :hide:

   import numpy as np

   assert np.isfinite(state_0.joint_q.numpy()).all()
   assert np.isfinite(state_0.joint_qd.numpy()).all()
   assert state_0.joint_q.numpy()[0] > 0.0  # moved from zero toward the 0.5 target

For manual construction (outside of :class:`~newton.ModelBuilder`), compose the
components directly:

.. testcode:: actuator-usage

   indices = wp.array([0], dtype=wp.uint32)
   kp = wp.array([100.0], dtype=wp.float32)
   kd = wp.array([10.0], dtype=wp.float32)
   max_e = wp.array([50.0], dtype=wp.float32)

   actuator = Actuator(
       indices,
       drive=DrivePD(kp=kp, kd=kd),
       clamping=[ClampingMaxEffort(max_effort=max_e)],
       control_target_pos_attr="joint_target_q",
       control_target_vel_attr="joint_target_qd",
   )

Step a manually constructed actuator directly with ``actuator.step()`` before
the physics solver, following the same ordering as the loop above.

The simulation state and control objects do not need to be a full
:class:`newton.State` / :class:`newton.Control`: any objects exposing joint
positions, velocities, control targets and an output effort array can be
used.  The attribute names are set in the :class:`Actuator` constructor with
``state_pos_attr``, ``state_vel_attr``, ``control_target_pos_attr``,
``control_target_vel_attr``, ``control_feedforward_attr`` and
``control_output_attr``.  This makes actuators reusable from a custom
simulator or test harness:

.. testcode:: actuator-usage

   import types

   actuator = Actuator(
       indices,
       drive=DrivePD(kp=kp, kd=kd),
       clamping=[ClampingMaxEffort(max_effort=max_e)],
       state_pos_attr="q",
       state_vel_attr="qd",
       control_target_pos_attr="q_target",
       control_target_vel_attr="qd_target",
       control_feedforward_attr=None,
       control_output_attr="effort",
   )

   sim_state = types.SimpleNamespace(
       q=wp.array([0.0], dtype=wp.float32),
       qd=wp.array([0.0], dtype=wp.float32),
   )
   sim_control = types.SimpleNamespace(
       q_target=wp.array([1.0], dtype=wp.float32),
       qd_target=wp.array([0.0], dtype=wp.float32),
       effort=wp.zeros(1, dtype=wp.float32),
   )

   sim_control.effort.zero_()
   actuator.step(sim_state, sim_control, dt=0.01)


.. _actuator-runtime-binding:

Runtime resource binding
------------------------

Newton constructs actuator components while finalizing a model, before the
caller constructs a solver. A custom component may need the finalized joint
layout or solver resources to prepare its runtime buffers. :meth:`Actuator.bind`
provides a setup point after both objects exist and before actuator states are
allocated. Stock components do not require this setup.

For example, a custom drive may share resources across an articulation instead
of allocating them independently for each actuated joint. A drive using
:class:`JointSpaceResponse` needs the finalized model to prepare its response
buffers; using :meth:`JointSpaceResponse.refresh_from_solve` also requires access
to the selected solver's inertia operation. A device and actuator count alone
cannot supply the model layout, solver handle, or owning actuator's index mappings.

The setup portion of such a drive can override the component ``bind`` method:

.. code-block:: python

   import weakref

   from newton.actuators import DrivePD, JointSpaceResponse

   class ModelAwareDrive(DrivePD):
       # Weak references to one response per model; the bound drives own it.
       _responses = weakref.WeakKeyDictionary()

       def bind(self, *, model, solver, actuator):
           ref = self._responses.get(model)
           response = ref() if ref is not None else None
           if response is None:
               response = JointSpaceResponse(model)
               self._responses[model] = weakref.ref(response)
           self.response = response
           self.solver = solver
           self.dof_indices = actuator.indices

``bind`` runs once per :class:`Actuator`, and a builder may spread the joints of
one articulation over several actuators. A resource meant to be shared across
them therefore needs a lookup outside the component instance, such as the
per-model cache above; allocating it in each hook would duplicate it per actuator.
The cache holds the response weakly because the response references its model:
a strong entry would keep the model and its buffers alive for the whole process.

The drive's force computation remains in ``compute``. Refreshing solver-dependent
response data belongs in the simulation step when the solver's inertia is ready;
``bind`` prepares and retains resources once during setup. Components that use a
solver-specific operation must validate that the selected solver supports it.

When a builder or USD import constructs this drive, the host can bind it without
knowing its concrete class. After finalizing the model and constructing its solver,
call :meth:`Actuator.bind` on each actuator, then allocate the state buffers:

.. code-block:: python

   model = builder.finalize()
   solver = newton.solvers.SolverMuJoCo(model)
   for actuator in model.actuators:
       actuator.bind(model, solver)
   actuator_states = [actuator.state() for actuator in model.actuators]
   next_actuator_states = [actuator.state() for actuator in model.actuators]
   # Capture or step the simulation after setup is complete.

``Actuator.bind`` forwards the model, solver, and owning actuator to the
``bind(*, model, solver, actuator)`` method of the sensor, command interface,
transmission, drive and clamps, in that order. The component base classes
declare it as a no-op, so stock components are unchanged. The motor is not a
custom component and is not bound. ``Actuator.bind`` does not allocate actuator
state itself, and hook exceptions propagate to the caller. Keeping this dispatch in Newton lets hosts integrate
external components without their own component-type checks or hook registries.

The lifecycle methods have separate responsibilities:

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Method
     - Responsibility
   * - Component ``finalize``
     - Allocate component resources from the device and batch dimensions during
       actuator construction. During builder finalization, the model has not yet
       been returned and the host has not constructed its solver.
   * - Component ``bind``
     - Prepare resources that need the finalized model, solver, or actuator mappings
       after solver construction and before state allocation and graph capture.
   * - Component ``state``
     - Create one independent state buffer, potentially called multiple times for
       double buffering or a differentiable rollout.
   * - State ``reset``
     - Reset simulation history for all or selected actuator slots during execution.

Extending ``finalize`` would not make the solver available at its current call
site. Performing binding inside ``state`` would repeat setup for each state
buffer and mix shared resource ownership with rollout history. The optional hook
preserves existing component signatures and keeps these responsibilities separate.

The caller owns binding order and rebinding. Hooks must not change model topology
or properties already compiled by the solver. When replacing the solver, bind
again and recreate actuator states and captured graphs; hooks that support
rebinding must release or replace their previous resources. Actuators that only
need their input arrays can continue to run without a Newton model or this hook.

A hook that changes a parameter array such as ``kp`` must write it in place, e.g.
with ``fill_`` or ``assign``, instead of replacing the attribute.
:meth:`~newton.actuators.Actuator.set_effort_mode_implicit` re-points those
attributes at views of a packed array that the implicit solve reads (see
:ref:`effort-modes`), so a replaced attribute would no longer reach the solve.
With in-place writes, binding may run before or after the implicit mode is set.


.. _stateful-actuators:

Stateful Actuators
------------------

An actuator whose drive or command interface keeps internal state requires
explicit double-buffered state management.  Stateful drives are, e.g.,
:class:`DrivePID` with an integral accumulator, :class:`DriveNeuralGRU` with
hidden state, and :class:`DriveNeuralLSTM` with hidden/cell state; a stateful
command interface is, e.g., :class:`CommandInterfaceDelay`.  Create two state
objects with :meth:`Actuator.state` and swap them after each step:

.. testcode:: actuator-usage

   state_0 = model.actuators[0].state()
   state_1 = model.actuators[0].state()
   state = model.state()
   control = model.control()

   for step in range(3):
       control.joint_f.zero_()  # zero output before stepping actuators
       model.actuators[0].step(state, control, state_0, state_1, dt=0.01)
       state_0, state_1 = state_1, state_0

For gradients over several steps, use one state per step instead; see
:ref:`Differentiability and Graph Capture <actuator-taped-rollouts>`.

The swap rebinds Python names, while a CUDA graph records fixed buffer
addresses. A captured region with an odd number of actuator steps therefore
cannot carry its final state into the next replay through the ordinary swap. A
single-step region updates its destination buffer, but does not advance state
across replays. Even-length regions end with the original buffer orientation
and need no special handling.

For an odd-length region, choose between assigning the state at the region
boundary or alternating graphs for the two buffer orientations.

Boundary assignment
^^^^^^^^^^^^^^^^^^^

Call :meth:`Actuator.State.assign` in place of the final swap. This uses one
graph and copies the actuator state once at the boundary of each replay.

.. code-block:: python

   with wp.ScopedCapture() as capture:
       for i in range(steps):
           control.joint_f.zero_()
           model.actuators[0].step(state, control, state_0, state_1, dt=0.01)
           if steps % 2 == 1 and i == steps - 1:
               state_0.assign(state_1)
           else:
               state_0, state_1 = state_1, state_0

Alternating graphs
^^^^^^^^^^^^^^^^^^

Key captured graphs by the current state buffer and alternate between them.
This avoids the boundary copy and keeps at most two graphs.

.. code-block:: python

   graphs = {}
   for _ in range(replays):
       key = id(state_0)  # one entry per buffer orientation
       if key not in graphs:
           with wp.ScopedCapture() as capture:
               after = run_region(state_0, state_1)  # ordinary swapping inside
           graphs[key] = (capture.graph, after)
       graph, (state_0, state_1) = graphs[key]
       wp.capture_launch(graph)

Stateless actuators (e.g. a plain PD drive without delay) do not require
state objects — simply omit them:

.. testcode:: actuator-usage

   # Build a stateless actuator (no delay, stateless drive)
   b2 = newton.ModelBuilder()
   lk = b2.add_link()
   jt = b2.add_joint_revolute(parent=-1, child=lk, axis=newton.Axis.Z)
   b2.add_articulation([jt])
   b2.add_actuator(DrivePD, index=b2.joint_qd_start[jt], kp=50.0)
   m2 = b2.finalize()

   m2.actuators[0].step(m2.state(), m2.control())

.. _custom-drive-inputs:

Custom Drive Inputs
-------------------

A drive can read extra arrays from ``sim_control`` beyond the positions,
velocities and targets the actuator already reads, e.g. an estimated load.  It lists
the array names in :attr:`DriveBase.custom_inputs`; each array has one entry
per DOF.

For actuators created by :class:`~newton.ModelBuilder`, the declared arrays are
registered on :class:`~newton.Control` automatically.  The caller writes them
before each :meth:`Actuator.step`; registration does not fill or clear them.

Users of another simulation engine pass their own arrays instead: any object
or mapping that provides the same-named arrays works as ``sim_state`` and
``sim_control`` in :meth:`Actuator.step`.  To see which names an actuator
needs, use :meth:`Actuator.sim_state` and :meth:`Actuator.sim_control`: they
return empty containers with exactly the fields the actuator reads, including
all declared custom inputs, ready to be filled with the engine's arrays.

.. warning::

   ``sim_state`` holds references. The simulation loop swaps ``state_0`` and
   ``state_1`` each step, so a ``sim_state`` built once from ``state_0`` still
   points at that buffer after the swap and the actuator reads stale positions
   and velocities. Re-point its fields every step.

See :ref:`custom_attributes` for custom attributes in general.

In the loop below the drive declares one array named ``extra_input``:

.. code-block:: python

   sim_state = actuator.sim_state()
   sim_control = actuator.sim_control()
   sim_control.joint_target_q = target_positions
   sim_control.joint_target_qd = target_velocities
   sim_control.joint_f = control.joint_f

   for _ in range(num_steps):
       sim_state.joint_q = state_0.joint_q
       sim_state.joint_qd = state_0.joint_qd
       sim_control.extra_input = compute_extra_input(model, state_0)

       control.joint_f.zero_()
       actuator.step(sim_state, sim_control, dt=dt)

       solver.step(state_0, state_1, control, contacts, dt)
       state_0, state_1 = state_1, state_0

.. _neural-network-checkpoints:

Neural-Network Checkpoints
--------------------------

Neural-network drives load `ONNX <https://onnx.ai/>`__ (``.onnx``)
checkpoints, which Warp-NN runs with its own Warp kernels.
:class:`DriveNeuralMLP` and :class:`DriveNeuralLSTM` also load Torch
checkpoints, which are deprecated (see :ref:`torch-checkpoints`).
:class:`DriveNeuralGRU` loads ONNX only.

ONNX checkpoints
^^^^^^^^^^^^^^^^

An ONNX checkpoint stores the Newton metadata as one JSON string in the
``metadata`` property of the ONNX model. Set ``model_type`` to ``"mlp"``,
``"lstm"``, or ``"gru"`` so that USD import can choose the drive. The drives
read these keys:

* :class:`DriveNeuralMLP`: optional ``input_order``, ``input_idx``,
  ``pos_scale``, ``vel_scale``, and ``effort_scale``. Missing keys fall back to
  their defaults without an error.
* :class:`DriveNeuralLSTM`: ``num_layers``, ``hidden_size``, and the graph
  input and output names ``input_name``, ``hidden_in_name``, ``cell_in_name``,
  ``output_name``, ``hidden_out_name``, and ``cell_out_name``.
* :class:`DriveNeuralGRU`: ``input_columns``, ``normalization``, and
  ``sample_dt_s``, plus an optional ``custom_inputs`` that marks one column of
  ``input_columns`` as an array the application supplies each step.

Export the network with dynamic batch axes: axis 0 of the MLP input, and
axis 1 of the LSTM input, hidden state, and cell state. Existing fixed-batch
exports still load, because Newton adapts these input declarations. It does
not rewrite batch sizes embedded in graph operations such as ``Reshape``;
re-export those models with dynamic batch axes to run a different number of
actuators.

With an ONNX checkpoint, the LSTM ``State.hidden`` and ``State.cell`` are Warp
arrays instead of Torch tensors. In USD, point ``newton:modelPath`` at the
``.onnx`` file.

Migrating Torch checkpoints to ONNX
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Export the network with ``torch.onnx.export``, which needs the ``onnxscript``
package in recent PyTorch versions, and copy every metadata key from the Torch
checkpoint into the ONNX metadata. For an MLP:

.. code-block:: python

   import json

   import onnx
   import torch

   torch.onnx.export(
       net,
       example_inputs,
       "policy.onnx",
       input_names=["input"],
       output_names=["effort"],
       dynamic_axes={"input": {0: "batch"}, "effort": {0: "batch"}},
   )
   model = onnx.load("policy.onnx")
   metadata = {"model_type": "mlp", "effort_scale": 2.0}
   onnx.helper.set_model_props(model, {"metadata": json.dumps(metadata)})
   onnx.save(model, "policy.onnx")

An LSTM takes the input, hidden state, and cell state as three graph inputs
and returns the effort, hidden state, and cell state as three graph outputs.
The input has shape ``(1, batch, features)`` and the effort has shape
``(batch, 1)``. Warp-NN runs only the ``LSTM``, ``Squeeze``, and ``Gemm``
operators of such a network, so wrap the network as below and export with
``dynamo=False``. For a Torch network with a one-layer ``batch_first`` LSTM
``net.lstm`` and a linear head ``net.dec``:

.. code-block:: python

   class OnnxLSTM(torch.nn.Module):
       def __init__(self, net):
           super().__init__()
           self.lstm = torch.nn.LSTM(net.lstm.input_size, net.lstm.hidden_size)
           self.lstm.load_state_dict(net.lstm.state_dict())
           self.dec = net.dec

       def forward(self, x, h, c):
           y, (h, c) = self.lstm(x, (h, c))
           return self.dec(y.squeeze(0)), h, c


   hidden_size = net.lstm.hidden_size
   example_inputs = (torch.zeros(1, 2, 2), torch.zeros(1, 2, hidden_size), torch.zeros(1, 2, hidden_size))
   torch.onnx.export(
       OnnxLSTM(net).eval(),
       example_inputs,
       "policy.onnx",
       dynamo=False,
       input_names=["input", "h_in", "c_in"],
       output_names=["effort", "h_out", "c_out"],
       dynamic_axes={
           "input": {1: "batch"},
           "h_in": {1: "batch"},
           "c_in": {1: "batch"},
           "effort": {0: "batch"},
           "h_out": {1: "batch"},
           "c_out": {1: "batch"},
       },
   )
   model = onnx.load("policy.onnx")
   metadata = {
       "model_type": "lstm",
       "effort_scale": 2.0,
       "num_layers": 1,
       "hidden_size": hidden_size,
       "input_name": "input",
       "hidden_in_name": "h_in",
       "cell_in_name": "c_in",
       "output_name": "effort",
       "hidden_out_name": "h_out",
       "cell_out_name": "c_out",
   }
   onnx.helper.set_model_props(model, {"metadata": json.dumps(metadata)})
   onnx.save(model, "policy.onnx")

Multi-layer LSTMs cannot be migrated yet: their export splits and joins the
stacked hidden and cell state with ``Slice`` and ``Concat``, which Warp-NN
does not support.

.. _torch-checkpoints:

Torch checkpoints
^^^^^^^^^^^^^^^^^

.. deprecated:: 1.8
   Torch checkpoints and ``allow_unsafe_torch_checkpoints`` are deprecated and
   will be removed in a future release. Export the network to ONNX instead.

Torch checkpoints must be pt2 archives saved with ``torch.export.save``. Use
the ``.pt2`` extension; ``.pt`` and ``.pth`` are also accepted for these
archives. The metadata is stored as a JSON extra file, with the same keys as
for ONNX:

.. code-block:: python

   import json

   import torch

   exported = torch.export.export(net, example_inputs)
   metadata = {"model_type": "lstm", "effort_scale": 2.0, "num_layers": 2, "hidden_size": 8}
   torch.export.save(exported, "policy.pt2", extra_files={"metadata.json": json.dumps(metadata)})

A USD neural actuator may reference a checkpoint through
``newton:modelPath``. USD import rejects Torch checkpoints (``.pt2``, ``.pt``,
or ``.pth``) by default, because :meth:`~newton.ModelBuilder.finalize` would
load them with ``torch.export.load``, which can execute code from an untrusted
checkpoint. For a trusted USD asset and checkpoint, pass
``allow_unsafe_torch_checkpoints=True`` to :meth:`newton.ModelBuilder.add_usd`.
Constructing a neural drive from a checkpoint path in code is the caller's
own trust decision.

.. _effort-modes:

Effort Modes
------------

By default an actuator computes effort **explicitly**: the control law is
evaluated at the current state and held constant over the step (zero-order
hold). At stiff gains and large timesteps this can overshoot or go unstable.

The **implicit** effort mode instead solves the control law against the
predicted end-of-step state (a Stable-PD style solve). A key advantage of this
formulation over the explicit effort mode is that it stays stable at higher
gains.

That stability comes at a cost: the solve reaches it by applying less effort
than the control law nominally asks for. The trade-off is between stability at
large timesteps with the implicit mode, and fidelity to the requested gains at
small timesteps with the explicit mode.

The implicit effort mode necessarily requires the joint-space inverse mass
matrix. This is supplied by a :class:`~newton.actuators.JointSpaceResponse`, which
is refreshed once per step at the current pose:

.. code-block:: python

   from newton.actuators import JointSpaceResponse

   response = JointSpaceResponse(model)
   actuator.set_effort_mode_implicit(response=response)

   # Simulation loop
   response.refresh(sim_state)
   sim_control.joint_f.zero_()
   actuator.step(sim_state, sim_control, state_a, state_b, dt=0.01)
   solver.step(sim_state, next_sim_state, sim_control, contacts, dt=0.01)

By default the predicted state accounts only for the actuator's own impulse.
Gravity, Coriolis forces and every other force the step applies are absent
from it. The drive still pushes back once those forces have moved the joint,
but it cannot anticipate them. For a single joint under a constant load ``g``
with ``kd = kp dt``, this leaves a steady error of ``g / kp + 2 dt^2 A g``: the
first part shrinks as the gain grows, the second part does not. Pass the forces
as a *bias force* to include them in the prediction. The bias force uses the
sign convention of the manipulator equation ``tau = M qdd + C qd + g``: it is
``C qd + g``, indexed like ``joint_qd``, and the step itself applies its
negative. The predicted end-of-step velocity
then becomes ``qd + A (p - dt bias_force)`` instead of ``qd + A p``, where
``A`` is the inverse mass matrix (see below) and ``p`` the actuator's impulse.

:func:`~newton.eval_inverse_dynamics_passive` returns the two parts,
``gravity_force`` ``g(q)`` and ``coriolis_force`` ``C(q, qd) qd``, so the bias
force is their sum. The function reads ``body_q``, which must match
``joint_q``; call :func:`~newton.eval_fk` first if it may not.

.. code-block:: python

   @wp.kernel
   def bias_force_kernel(
       gravity_force: wp.array[float],
       coriolis_force: wp.array[float],
       bias_force: wp.array[float],
   ):
       i = wp.tid()
       bias_force[i] = gravity_force[i] + coriolis_force[i]


   dt = 0.01
   n = model.joint_dof_count
   gravity_force = wp.zeros(n, dtype=float, device=model.device)
   coriolis_force = wp.zeros(n, dtype=float, device=model.device)
   bias_force = wp.zeros(n, dtype=float, device=model.device)

   # Simulation loop
   response.refresh(sim_state)
   newton.eval_inverse_dynamics_passive(
       model, sim_state, gravity_force=gravity_force, coriolis_force=coriolis_force
   )
   wp.launch(
       bias_force_kernel,
       dim=n,
       inputs=[gravity_force, coriolis_force],
       outputs=[bias_force],
       device=model.device,
   )
   sim_control.joint_f.zero_()
   actuator.step(sim_state, sim_control, state_a, state_b, dt=dt, bias_force=bias_force)
   solver.step(sim_state, next_sim_state, sim_control, contacts, dt=dt)

These are the forces at the start of the step. A solver that holds them
constant over the step, such as :class:`~newton.solvers.SolverMuJoCo` with its
default ``implicitfast`` integrator, applies the same values, so the
prediction matches its step up to the approximations of the response described
below. This bias force does not include contacts, joint limits, joint damping,
other actuators, or joint force applied without the actuator, such as other
writes to ``joint_f``. Contact and limit forces depend on the actuator's own
effort and cannot be computed before it.
:func:`~newton.eval_inverse_dynamics_passive` allocates scratch memory on every
call, so capturing it in a CUDA graph needs the device's memory pool. The
explicit effort mode ignores the bias force.

In this mode :meth:`Actuator.step <newton.actuators.Actuator.step>` evaluates
the joint force for each actuated DOF. A force on one DOF changes the velocity
of every DOF in its articulation, so an articulation's actuated DOFs are solved
together as one coupled system.

The inverse mass matrix, called *the response* below, is computed for a whole
articulation. The actuator then reads only the entries for the DOFs it drives.
:class:`~newton.actuators.JointSpaceResponse` is responsible for providing that
matrix, and there are two ways to obtain it: compute it from scratch
(:meth:`JointSpaceResponse.refresh <newton.actuators.JointSpaceResponse.refresh>`), or
reuse what the solver already has (:meth:`JointSpaceResponse.refresh_from_solve
<newton.actuators.JointSpaceResponse.refresh_from_solve>`).

:meth:`~newton.actuators.JointSpaceResponse.refresh` builds the mass matrix itself,
from :func:`~newton.eval_mass_matrix` and joint armature. This comes with
approximations. First, joint damping, joint limits, friction, contacts and
constraint regularization are absent. All of those resist motion, so the
response comes out larger than anticipated. A larger response further divides
the control law and so yields a smaller effort than would have been evaluated
without the simplifications listed above. Second, kinematic loop closures are
also ignored.

The approximations inherent in :meth:`JointSpaceResponse.refresh
<newton.actuators.JointSpaceResponse.refresh>` may be avoided when working with a
solver that is able to evaluate the inverse mass matrix more directly, with the
exception of loop closure effects. To this end,
:meth:`JointSpaceResponse.refresh_from_solve
<newton.actuators.JointSpaceResponse.refresh_from_solve>` takes a callable that
computes ``x = M^-1 y``. The response recovers the matrix one column at a time,
by passing unit vectors through that callable. MuJoCo is currently the only
Newton solver that provides one. MuJoCo's free and ball joints use different
coordinates from Newton's, so pass the state as well; the response then
converts them at that pose. The solver's step does not factorize its inertia by
default, so factorize it before refreshing the response.

.. code-block:: python

   def solve_inverse(x, y):
       # x = M^-1 y, using the factorization of the solver's inertia
       mujoco_warp.solve_m(solver.mjw_model, solver.mjw_data, x, y)

   # Simulation loop, in place of response.refresh(sim_state)
   mujoco_warp.factor_m(solver.mjw_model, solver.mjw_data)
   response.refresh_from_solve(solve_inverse, dof_map=solver.mjc_dof_to_newton_dof, state=sim_state)

Both refresh paths launch only kernels, so the actuator, the solver step and the
response update can be captured in one CUDA graph.

:meth:`~newton.actuators.Actuator.set_effort_mode_explicit` switches back to
explicit mode. :class:`~newton.actuators.Actuator.ImplicitOptions` sets the
solve's iteration count, line-search length and convergence tolerances.

The following built-in drives support the implicit mode:
:class:`~newton.actuators.DrivePD`,
:class:`~newton.actuators.DrivePID`,
:class:`~newton.actuators.DriveNeuralMLP`,
:class:`~newton.actuators.DriveNeuralLSTM` and
:class:`~newton.actuators.DriveNeuralGRU`.

The neural drives enter the solve as a per-step linearization of the
network, whose slopes come from a Warp autodiff pass over the loaded network.

Limitations of the implicit mode.  In the cases marked *error*,
:meth:`~newton.actuators.Actuator.set_effort_mode_implicit` raises
``NotImplementedError`` instead of falling back silently:

* **Other drives** (error):
  they define no :attr:`~newton.actuators.DriveBase.evaluate_force` law for
  the solve.
* **Motors** (error): the solve does not model the motor stage, e.g.
  :class:`~newton.actuators.MotorDC`.
* **Torch neural checkpoints** (error): the linearization needs Warp autodiff
  over the network, which only the ONNX backend provides (see
  :ref:`neural-network-checkpoints`).
  :class:`~newton.actuators.DriveNeuralMLP` also needs a single-step input
  history (``input_idx == [0]``).
* **Differentiable actuators** (error): an actuator built with
  ``requires_grad=True`` cannot be solved implicitly, because the solve has no
  adjoint.
* **Transmissions** (error): any transmission other than
  :class:`~newton.actuators.TransmissionDirect`, e.g.
  :class:`~newton.actuators.TransmissionFixed`; the solve works per DOF and
  does not model the gear.
* **Effort on other DOFs** (error): ``effort_indices`` that differ from
  ``indices``; the solve predicts the velocity of the DOF the effort acts on.
* **Custom inputs without** :meth:`~newton.actuators.DriveBase.prepare_implicit`
  (error): a drive that declares
  :attr:`~newton.actuators.DriveBase.custom_inputs` must pass them to the
  solve, or the solve would ignore them.
* **Sensors** (warning): an actuator with a sensor is accepted with a
  :class:`~newton.NewtonWarning`, because the result is only approximate: the
  drive reads the measured position and velocity, while the solve predicts
  the end-of-step state from the response of the actuated joint alone.
  Unlike in explicit mode, the clamps also read the measured velocity.  With
  :class:`~newton.actuators.ActuatorSensorEncoder`, the drive reads the encoder
  behind the output joint.  While the output joint is not at its limit, the
  motor's effort does not reach the link, yet the solve assumes it does, so it
  applies less effort than needed to bring the output joint to its limit.

Differentiability and Graph Capture
-----------------------------------

Whether an actuator supports differentiability and CUDA graph capture depends on
its components.  All built-in sensors, command interfaces, clamps, motors,
transmissions and drives are graphable, except neural-network drives with a Torch checkpoint, due to
framework interop overhead; with an ONNX checkpoint they are graphable.
Implicit mode is not differentiable.  :meth:`Actuator.is_graphable` returns
``True`` when all components can be captured in a CUDA graph.

.. _actuator-taped-rollouts:

To differentiate several steps on one :class:`warp.Tape`, finalize the model
with ``requires_grad=True`` and, as the differentiable-simulation examples do
for ``State``, give each step its own ``Control`` and actuator state instead of
swapping two.  Actuators write ``joint_f`` into ``Control`` on every step, so
reusing one would overwrite values that earlier steps need in the backward
pass.  Neural-network drives support one step per tape.

.. code-block:: python

   states = [model.state() for _ in range(num_steps + 1)]
   controls = [model.control() for _ in range(num_steps + 1)]
   act_states = [[actuator.state() for actuator in model.actuators] for _ in range(num_steps + 1)]
   supply_states = [[supply.state() for supply in model.power_supplies] for _ in range(num_steps + 1)]
   with wp.Tape() as tape:
       for k in range(num_steps):
           for i, actuator in enumerate(model.actuators):
               actuator.step(states[k], controls[k], act_states[k][i], act_states[k + 1][i], dt=dt)
           for i, supply in enumerate(model.power_supplies):
               supply.step(controls[k], supply_states[k][i], supply_states[k + 1][i], dt, next_control=controls[k + 1])
           solver.step(states[k], states[k + 1], controls[k], None, dt)

Each step then allocates fresh intermediate buffers, so capturing such steps in
a CUDA graph needs Warp's memory pool; :meth:`Actuator.is_graphable` returns
``False`` otherwise.

:meth:`Actuator.is_graphable` describes the components, not the captured region.
A stateful actuator also needs the region's state exchange to be graph-safe.  See
:ref:`stateful-actuators` for the two patterns that keep an odd-length region
correct. Torch-backed neural drives are not graphable and cannot be used in a
captured region.

Available Components
--------------------

Sensors
^^^^^^^

* :class:`ActuatorSensorEncoder` — encoder behind a passive output joint of the
  first joint of the actuator, e.g. a backlash joint; measures position and
  velocity (stateless).

Command interfaces
^^^^^^^^^^^^^^^^^^

* :class:`CommandInterfaceDelay` — circular-buffer delay for control targets (stateful).

Drives
^^^^^^

* :class:`DrivePD` — proportional-derivative control law (stateless).
* :class:`DrivePID` — proportional-integral-derivative control law
  (stateful: integral accumulator with anti-windup clamp).
* :class:`DriveNeuralGRU` — GRU neural-network drive
  (stateful: hidden state; explicit Warp-NN inference).
* :class:`DriveNeuralMLP` — MLP neural-network drive
  (stateful: position/velocity history buffers).
* :class:`DriveNeuralLSTM` — LSTM neural-network drive
  (stateful: hidden/cell state).

See the API documentation for each drive's control-law equations.

Clamping
^^^^^^^^

* :class:`ClampingMaxEffort` — symmetric clamp to ±max_effort per actuator.
* :class:`ClampingDCMotor` — velocity-dependent effort saturation using the DC
  motor effort-speed characteristic.
* :class:`ClampingPositionBased` — position-dependent effort limits via
  interpolated lookup table (e.g. for linkage-driven joints).
* :class:`ClampingCurrentDuty` — attempts current limiting, then bounds duty
  to ``[-max_duty, max_duty]``. The duty bound takes precedence, so current is
  not guaranteed to remain within the limit.

Multiple clamping objects can be stacked on a single actuator; each must match
its drive's output space.

``ClampingCurrentDuty.voltage_source`` selects ``VoltageSource.INPUT`` (the
supplied voltage, by default) or ``NOMINAL`` (requiring ``nominal_voltage``).
The nominal estimate is independent of actual motor voltage, including when
using a power supply. See :class:`ClampingCurrentDuty` for the limiting equations
and voltage threshold.

Transmissions
^^^^^^^^^^^^^

* :class:`TransmissionDirect` — default: reads the position and velocity
  from a single joint and applies the actuator's effort directly to that
  joint, without scaling.
* :class:`TransmissionFixed` — constant gear ratio and efficiency per joint,
  e.g.
  ``add_actuator(DrivePD, index=[left, right], transmission=(TransmissionFixed, {"gear": [0.5, 0.5]}))``
  for a gripper, or ``{"gear": 3.0, "efficiency": 0.8}`` for a gearbox that
  loses 20 % of the power.  The efficiency is constant and does not depend
  on the direction of the power flow: when the joint back-drives the
  actuator, the transmission creates energy instead of losing it.  Not supported in implicit mode.

Motors
^^^^^^

* :class:`MotorDC` — DC motor driven by the average terminal voltage
  ``duty * V``, as in `BAM (Better Actuator Models)
  <https://github.com/Rhoban/bam>`__: models the back-EMF, optionally on a
  power supply.  It models the back-EMF itself, so it cannot be combined with
  :class:`ClampingDCMotor`.

A voltage-controlled servo identified with BAM maps onto these components:

* :class:`DrivePD` with ``output_space=DriveOutputSpace.DUTY``, ``kp`` set to
  the firmware gain times the error gain of the servo, and ``kd = 0``;
* :class:`ClampingCurrentDuty` with the firmware ``max_current`` and
  ``max_duty`` of the servo;
* :class:`MotorDC` with the fit's ``kt`` and ``R`` as ``kt`` and
  ``resistance``, and the supply voltage of the servo as ``supply_voltage``;
* the fit's armature as :attr:`~newton.Model.joint_armature`, and its command
  delay as :class:`CommandInterfaceDelay`.

BAM also identifies friction models of a servo, which the actuator does not
model.  Model Coulomb friction with the joint's
:attr:`~newton.Model.joint_friction`, viscous friction with
:attr:`~newton.Model.joint_damping`, and the rotor inertia with
:attr:`~newton.Model.joint_armature`.  Stribeck, load-dependent, directional
and quadratic friction are not supported yet (see
`newton#5220 <https://github.com/newton-physics/newton/issues/5220>`__).

.. _actuator-power-supply:

Power Supplies
--------------

A power supply powers the motors of one or more actuators: it sums the
current they draw and publishes one supply voltage to all of them.  It never
limits a motor; a motor derates from the voltage it reads.  Power supply
models subclass :class:`PowerSupplyBase`:

* :class:`PowerSupplyDCSource` — a linear DC source: an ideal voltage source
  behind a series resistance, e.g. a bench supply or a tether, optionally with
  a capacitor across its output.  Without capacitance it is the
  constant-resistance supply of BAM.
* :class:`PowerSupplyBattery` — an equivalent-circuit battery pack: an
  open-circuit voltage table over the state of charge, a series resistance
  and any number of polarization pairs.  It tracks its
  state of charge and is recharged by regenerating motors up to a
  charge-current limit.

See the class documentation for the model equations.

A power supply reads arrays of ``Control`` and writes one, each with
one entry per actuator of the model
(:attr:`Model.AttributeFrequency.ACTUATOR <newton.Model.AttributeFrequency.ACTUATOR>`):

* input ``control.actuator_supply_current``: the current each motor draws
  from its supply, written by the motor in :meth:`Actuator.step`.  It is
  negative while the motor regenerates;
* input ``control.actuator_supply_conductance``: how fast that current
  grows with the supply voltage [S], also written by the motor;
* output ``control.actuator_supply_voltage``: the supply voltage of each
  motor, read by the motor in the next :meth:`Actuator.step`.  With one
  ``Control`` per step, pass the next step's as ``next_control``.

A motor computes its current from the voltage of the previous step, and
:meth:`PowerSupplyBase.step` turns the currents of this step into the voltage
of the next.  Since the motors also report how their current varies with the
voltage, the supply solves, to first order, for the voltage at which its
circuit and its loads agree, so the loop settles whatever the resistance of
the supply, as long as that voltage is positive.  The solve is approximate
while a current limit acts on the duty.
A supply settles at a voltage that depends on its current, e.g. ``E - R I``
for a DC source.  A DC source with a capacitor across its output reaches it
through a first-order lag.  :attr:`PowerSupplyDCSource.bus_time_constant` is
its time constant without load, ``R C`` and 0 by default; loads of
conductance ``G`` in parallel shorten it to ``R C / (1 + R G)``.

A battery disconnects when it trips a cutoff, which sets
:attr:`PowerSupplyBattery.State.cutoff` to its reason, a
:class:`PowerSupplyBattery.Cutoff`: ``UNDERVOLTAGE``, ``OVERVOLTAGE`` or
``EMPTY``.  It then supplies 0 V until
:meth:`PowerSupplyBase.reset`, and a motor at 0 V draws no current from the
supply, though its windings still brake a moving joint.  A cutoff
trips on the first step that crosses its limit, without delay, so a transient
of one step is enough.  A battery has by default no upper voltage limit and a
lower limit of 0 V.  A DC source never disconnects.

To set up and run power supplies:

* :meth:`~newton.ModelBuilder.add_actuator` returns the index of the actuator
  in per-actuator arrays.  :meth:`~newton.ModelBuilder.add_power_supply` takes a
  power supply class, these indices and the supply parameters, and adds a
  supply for those actuators in the current world.
  :meth:`~newton.ModelBuilder.replicate` copies the supplies into every
  world.  :meth:`~newton.ModelBuilder.finalize` creates one object per supply
  class in ``model.power_supplies``, holding all supplies of that class.  Its
  parameter arrays have one row per supply, and :attr:`PowerSupplyBase.world`
  maps each supply to its world, e.g. to randomize the parameters per world.
  :attr:`PowerSupplyBase.loads` and :attr:`PowerSupplyBase.load_start` give
  the actuators of each supply.
* A supply with state, e.g. the charge of a battery or the bus voltage of a
  source with a lag, keeps it in two :class:`PowerSupplyBase.State` objects
  from :meth:`PowerSupplyBase.state`, swapped after each step like the state
  of a :ref:`stateful actuator <stateful-actuators>`.  A supply without, e.g.
  a DC source without lag, returns ``None`` from
  :meth:`PowerSupplyBase.state` (see :meth:`PowerSupplyBase.is_stateful`), and
  its :meth:`~PowerSupplyBase.step` and :meth:`~PowerSupplyBase.reset` need
  neither states nor ``dt``.  Whether a source has a lag is fixed when it is
  built: a ``bus_time_constant`` set later on a source built without one has
  no effect.
* :meth:`PowerSupplyBase.step` advances the supplies by ``dt`` and writes the
  new supply voltage.  Call it once per step after the actuators.  A change
  of a supply parameter, e.g. a randomized ``nominal_voltage`` after
  :meth:`PowerSupplyBase.reset`, reaches the motors after the next
  :meth:`PowerSupplyBase.step`.
* :meth:`PowerSupplyBase.reset` restores the initial condition of all supplies
  or of the supplies in the worlds of a mask, in the state passed to it, and
  writes their open-circuit voltage to their motors, e.g. recharging and
  reconnecting a battery.  Call it after resetting worlds.  As in
  :meth:`SolverBase.reset() <newton.solvers.SolverBase.reset>`, the mask has
  ``world_count + 1`` entries, and the last one selects supplies outside any
  world.

A new supply model subclasses :class:`PowerSupplyBase` and implements
:meth:`~PowerSupplyBase.resolve_arguments`,
:meth:`~PowerSupplyBase.initial_state`, which writes its initial condition and
open-circuit voltage, and :meth:`~PowerSupplyBase.advance`, which advances its
state and writes its voltage, solved with the current and the conductance of
its loads.  A subclass whose :class:`~PowerSupplyBase.State` holds more arrays
also overrides :meth:`~PowerSupplyBase.new_state`, and one with an argument
that is not a scalar overrides :meth:`~PowerSupplyBase.stack`.  The base class
sums the currents and the conductances, publishes the voltage, never below
0 V, and resets the state arrays, which must be one- or two-dimensional
``float32``, ``float64`` or ``int32`` arrays with one row per supply.

Below, the hip and knee share a six-cell battery and the ankle draws from a
DC source:

.. testcode:: actuator-power-supply

   import newton
   from newton.actuators import (
       ClampingCurrentDuty,
       DriveOutputSpace,
       DrivePD,
       MotorDC,
       PowerSupplyBattery,
       PowerSupplyDCSource,
   )

   builder = newton.ModelBuilder()
   actuators = []
   for name in ("hip", "knee", "ankle"):
       link = builder.add_link()
       builder.add_shape_box(link, hx=0.1, hy=0.02, hz=0.02)
       joint = builder.add_joint_revolute(parent=-1, child=link, axis=newton.Axis.Z, label=name)
       builder.add_articulation([joint])
       actuator = builder.add_actuator(
           DrivePD,
           output_space=DriveOutputSpace.DUTY,
           index=builder.joint_qd_start[joint],
           kp=0.5,
           clamping=[(ClampingCurrentDuty, {"max_current": 2.0})],
           motor=(MotorDC, {"kt": 0.5, "resistance": 2.0, "use_power_supply": True}),
       )
       actuators.append(actuator)
   builder.add_power_supply(
       PowerSupplyBattery,
       actuators[:2],
       ocv_voltage=(3.0, 3.6, 3.75, 3.93, 4.2),  # of one cell, from empty to full
       series_cells=6,
       capacity_ah=5.0,
       resistance=0.008,
       polarization_resistance=(0.005,),
       polarization_time_constant=(30.0,),
       min_voltage=3.0,
       max_charge_current=10.0,
   )
   builder.add_power_supply(PowerSupplyDCSource, actuators[2:], nominal_voltage=24.0, resistance=0.2, capacitance=1e-3)
   model = builder.finalize()

   solver = newton.solvers.SolverFeatherstone(model)
   state_0, state_1 = model.state(), model.state()
   control = model.control()
   control.joint_target_q.fill_(1.0)
   supply_states = [supply.state() for supply in model.power_supplies]
   next_supply_states = [supply.state() for supply in model.power_supplies]
   dt = 0.01

   for _ in range(10):
       control.joint_f.zero_()
       for actuator in model.actuators:
           actuator.step(state_0, control, dt=dt)
       for supply, supply_state, next_supply_state in zip(model.power_supplies, supply_states, next_supply_states):
           supply.step(control, supply_state, next_supply_state, dt)
       supply_states, next_supply_states = next_supply_states, supply_states
       solver.step(state_0, state_1, control, None, dt)
       state_0, state_1 = state_1, state_0

   battery = next(s for s in model.power_supplies if isinstance(s, PowerSupplyBattery))
   battery_state = supply_states[model.power_supplies.index(battery)]
   print(f"state of charge below full: {battery_state.state_of_charge.numpy()[0] < 1.0}")

.. testoutput:: actuator-power-supply

   state of charge below full: True


USD
---

:meth:`~newton.ModelBuilder.add_usd` imports ``NewtonActuator`` prims from
the `newton-usd-schemas <https://github.com/newton-physics/newton-usd-schemas>`__
package. These become external actuators in ``model.actuators`` after
finalization and require explicit stepping before the physics solver, as
shown in `Usage`_. Standard USD joint drives instead run inside ``solver.step()``;
see :ref:`the stepping guidance above <actuator-stepping>`.

Each applied API schema becomes one component:

.. list-table::
   :header-rows: 1

   * - USD
     - Newton
   * - ``NewtonPDControlAPI``, ``NewtonPIDControlAPI``, ``NewtonNeuralControlAPI``
     - :class:`DrivePD`, :class:`DrivePID`, a neural drive
   * - ``NewtonMaxEffortClampingAPI``, ``NewtonDCMotorClampingAPI``,
       ``NewtonPositionBasedClampingAPI``
     - :class:`ClampingMaxEffort`, :class:`ClampingDCMotor`,
       :class:`ClampingPositionBased`
   * - ``NewtonActuatorDelayAPI``
     - :class:`CommandInterfaceDelay`

Motors, power supplies, duty drives and clamps, and encoders have no USD schema
yet; add them with :meth:`~newton.ModelBuilder.add_actuator` and
:meth:`~newton.ModelBuilder.add_power_supply`.

:func:`parse_actuator_prim` returns the parsed classes and arguments without
building a model.  Register further schemas
with :func:`register_actuator_component`.

Consumers that validate or author actuator USD can query :func:`get_actuator_schemas`
instead of maintaining a separate schema list. The result includes external registrations;
filter by :class:`ComponentKind` to distinguish drive schemas from other components:

.. code-block:: python

   from newton.actuators import ComponentKind, get_actuator_schemas

   known_schemas = get_actuator_schemas()
   drive_schemas = get_actuator_schemas(kind=ComponentKind.DRIVE)

Each call returns a sorted tuple snapshot. Unfiltered results also include the base API
schemas recognized by the parser; filtered results contain registered components only.

Customization
-------------

Any actuator can be assembled from the existing building blocks — mix and
match drives, clamping stages, command interfaces, motors, sensors and
transmissions to fit a specific use case.  When the built-in components are
not sufficient, implement new ones by subclassing :class:`DriveBase`,
:class:`ClampingBase`, :class:`CommandInterfaceBase`, :class:`ActuatorSensorBase` or
:class:`TransmissionBase`.

For example, a custom drive needs to implement
:meth:`~DriveBase.compute`, :meth:`~DriveBase.resolve_arguments`,
:meth:`~DriveBase.is_stateful`, and :meth:`~DriveBase.is_graphable`:

.. code-block:: python
   :caption: Skeleton — the ``compute`` body is omitted; see existing
             drives for complete examples.

   import warp as wp
   from newton.actuators import DriveBase

   class MyDrive(DriveBase):
       @classmethod
       def resolve_arguments(cls, args):
           return {"gain": args.get("gain", 1.0)}

       def __init__(self, gain: wp.array):
           self.gain = gain

       def is_stateful(self):
           return False

       def is_graphable(self):
           return True

       def compute(self, positions, velocities, target_pos, target_vel,
                   feedforward, pos_indices, vel_indices,
                   target_pos_indices, target_vel_indices,
                   output, state, dt, device=None, *, custom_inputs=None):
           # Launch a Warp kernel that writes effort into `output`
           ...

``resolve_arguments`` maps user-provided keyword arguments (from
:meth:`~newton.ModelBuilder.add_actuator` or USD schemas) to constructor
parameters, filling in defaults where needed.

A stateful custom drive also defines a dataclass subclass of
:class:`DriveBase.State` and implements :meth:`~DriveBase.State.reset`. The
default :meth:`Actuator.State.assign` behavior copies direct Warp array and
Torch tensor fields without replacing their storage. States with other field
types or nested storage implement ``assign()`` to define that copy.

A drive that needs additional per-step arrays declares them through
:attr:`DriveBase.custom_inputs`. They arrive in the ``custom_inputs`` argument
to :meth:`~DriveBase.compute` after being read from ``sim_control``; see
:ref:`custom-drive-inputs`.

A custom drive works in the explicit mode with the methods above. To also
support the implicit mode it provides three more things, because the solve
evaluates the control law inside its own kernel rather than calling
:meth:`~DriveBase.compute`:

* :attr:`~DriveBase.evaluate_force` — a ``@wp.func`` holding the control law.
  The solve calls it at the predicted state, so it must read every parameter it
  needs from one packed row rather than from the drive's own arrays.
* :meth:`~DriveBase.bind_params` — packs those parameters into an
  ``(num_actuators, P)`` array and re-points the drive's public arrays at
  its columns, so later writes stay visible to the solve.
* :meth:`~DriveBase.prepare_implicit` — optional, called once per step before
  the solve. Use it for parameters that depend on the current state, such as a
  PID integral term or a network linearization. Drives with fixed
  parameters do not override it.

.. code-block:: python
   :caption: Adding implicit support to ``MyDrive``.

   @wp.func
   def _my_force(q: wp.float64, qd: wp.float64, target_q: wp.float64,
                 target_qd: wp.float64, feedforward: wp.float64,
                 params: wp.array2d[float], i: wp.int32) -> wp.float64:
       return wp.float64(params[i, 0]) * (target_q - q)

   class MyDrive(DriveBase):
       evaluate_force = _my_force

       def bind_params(self):
           pack = wp.zeros((len(self.gain), 1), dtype=float, device=self.gain.device)
           pack[:, 0].assign(self.gain)
           self.gain = pack[:, 0]   # writes to self.gain now reach the solve
           return pack

Returning ``None`` from :meth:`~DriveBase.bind_params` declares that this
configuration cannot be solved implicitly.
:meth:`~newton.actuators.Actuator.set_effort_mode_implicit` then raises
``NotImplementedError`` rather than falling back silently, as it does for a
Torch-backed neural checkpoint. Leaving
:attr:`~DriveBase.evaluate_force` as ``None`` raises the same error.

Similarly, a custom clamping stage subclasses :class:`ClampingBase` and
implements :meth:`~ClampingBase.modify_forces` (which reads effort from a source
buffer and writes bounded effort to a destination buffer). A duty clamp uses
the same base and declares ``input_space = DriveOutputSpace.DUTY``; its
:meth:`~ClampingBase.modify_forces` also receives the supply voltage.

See Also
--------

* :mod:`newton.actuators` — full API reference
* :meth:`newton.ModelBuilder.add_actuator` — registering actuators during
  model construction
