.. SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
.. SPDX-License-Identifier: CC-BY-4.0

.. currentmodule:: newton

.. _performance-guide:

Performance
===========

This guide is for anyone who needs more simulation throughput or lower
latency from Newton, whether for reinforcement learning across thousands of
worlds, large batched scenes, or real-time control loops. It explains where a
Newton step spends its time, how to measure it, and which changes help. It
assumes Warp runs on a CUDA GPU and does not cover Warp's CPU backend.

Where the time goes
-------------------

Newton runs each simulation step as a sequence of Warp kernels on the GPU.
The CPU only queues these kernels, so a step is fast when the GPU stays busy
doing useful work. Time is usually lost in one of three ways:

- **The GPU does more work than the task needs.** Collision detection, solver
  iterations, and substeps dominate the cost of most scenes. See
  :ref:`performance-buffer-capacity` and :ref:`performance-tradeoffs`.
- **The GPU waits for the CPU.** Launching many small kernels from Python, or
  reading results back to the host during a step, leaves the GPU idle. See
  :ref:`performance-graph-capture` and :ref:`performance-host-sync`.
- **The batch is too small to fill the GPU.** A single small world rarely
  uses the whole device. See :ref:`performance-multiple-worlds`.

How to use this guide
^^^^^^^^^^^^^^^^^^^^^

On a first read, go through the sections in order: measure a baseline, find
the bottleneck, then fix it. Later, jump in from the table in
:ref:`performance-profiling`, which maps what you see in a profiler to the
section that addresses it. This guide covers Newton-level settings. For
writing fast custom kernels, see Warp's `performance guide
<https://nvidia.github.io/warp/stable/user_guide/execution_and_performance.html>`__.

Quick wins
^^^^^^^^^^

These changes help most scenes and do not affect the physics:

- Run without rendering when measuring stepping, for example with
  ``--viewer null``.
- Disable Warp debug mode and CUDA error verification. See
  :ref:`performance-debug-settings`.
- Capture the whole frame in a CUDA graph. See :ref:`performance-graph-capture`.
- Keep per-step data on the device. Anything that copies data to the host
  inside the simulation loop, such as ``array.numpy()``, ``tensor.item()``, or contact
  visualization, stalls the GPU. See :ref:`performance-host-sync`.
- If the workload benefits from many independent copies of a scene, such as
  reinforcement learning environments or parameter sweeps, simulate them as
  worlds in one model with :meth:`ModelBuilder.replicate`. See
  :ref:`performance-multiple-worlds`.

.. _performance-benchmarking:

Benchmark the workload
----------------------

Start by measuring a baseline. Every later change is judged against it, for
both speed and accuracy.

Speed and accuracy are linked. Fewer substeps, less frequent collision
detection, and simpler geometry all make a step cheaper, and all can change
the simulated result. A speedup only counts if the simulation still does what
the task requires. Before you optimize, choose an accuracy metric, such as
tracking error, penetration depth, or force balance, and a tolerance for it.
For solver tuning, increase substeps or iterations until the metric
converges and use that run as the reference. :ref:`Simulation Tuning`
explains how to choose one.

The command below runs an example headless and reports frames per second after
warm-up. It stops after 10 measured seconds or 1000 total frames, including
warm-up, whichever comes first.

.. code-block:: console

    uv run -m newton.examples basic_shapes --benchmark 10 --num-frames 1000

The example synchronizes after each measured frame. That adds a host wait and
prevents the host from submitting the next frame while the GPU finishes the
current one, so timing a batch of frames can give a different throughput,
especially for small workloads. Use the same synchronization policy for every
run you compare.

To time your own loop:

1. Warm up the simulation, and replay any captured graph once. The first steps
   compile kernels and allocate memory, which you do not want in a
   steady-state measurement.
2. Synchronize the device, start the timer, run a batch of frames, and
   synchronize again before stopping the timer. Kernel launches return before
   the GPU finishes, so without the final synchronization the timer only
   measures how long it took to queue the work.
3. Report startup and steady-state timing separately.
4. Repeat the measurement and report how much it varies.
5. Change one setting at a time.

Compare runs over the same simulated duration, and check for non-finite state
and buffer overflow before accepting a speedup. Record the hardware and
software versions, world count, timestep, substeps, collision refresh
frequency, solver settings, and whether the run includes rendering, sensors,
controls, or resets. Report the accuracy metric with the timings.

To track regressions in Newton itself, use the ASV suite described in the
:doc:`development guide </guide/development>`.

.. _performance-debug-settings:

Disable debug and gradient overhead
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Warp's debug-mode compilation and CUDA error verification add checks to every
launch. Turn them off before timing. See Warp's `debugging guide
<https://nvidia.github.io/warp/stable/user_guide/debugging.html>`__.

Gradient support also costs memory and time, so enable it only when you
need it. Use ``ModelBuilder.finalize(requires_grad=True)`` when
differentiating through the simulation. By default, :class:`CollisionPipeline`
inherits this setting for its soft contacts. For rigid-contact gradients, call
:func:`eval_rigid_contact_kinematics` explicitly and include that work in the
benchmark. See :ref:`Differentiable Contacts`.

For custom kernels that never need gradients, set ``enable_backward=False``
per kernel or module. Leave the global ``warp.config.enable_backward`` enabled,
because some Newton features use gradients during forward simulation. See
Warp's `module settings
<https://nvidia.github.io/warp/stable/user_guide/configuration.html#module-settings>`__.

.. _performance-profiling:

Find the bottleneck
-------------------

A timeline profiler shows whether the GPU is busy, idle, or waiting on the CPU,
which tells you which of the three causes in `Where the time goes`_ applies.
Use Nsight Systems, and pass ``--viewer null`` to measure stepping without
rendering:

.. code-block:: console

    nsys profile -o h1 --trace=cuda,nvtx,osrt \
        uv run -m newton.examples robot_h1 --viewer null --num-frames 300

Inspect the gaps in the steady-state GPU timeline and the corresponding CUDA
API calls. To record only the steps after warm-up, limit the profiler capture
range as described in Warp's `profiling guide
<https://nvidia.github.io/warp/stable/user_guide/execution_and_performance/profiling.html#limiting-the-profiler-capture-range>`__.

.. list-table::
   :header-rows: 1
   :widths: 38 62

   * - What you see
     - What to check first
   * - GPU idle between many short kernels
     - Check for CPU launch overhead and :ref:`capture the frame <performance-graph-capture>`.
   * - CPU waits or device-to-host copies inside the step
     - Trace the calls to :ref:`host reads <performance-host-sync>`,
       such as contact-count reads and viewer logging.
   * - Collision or solver work dominates
     - :ref:`Check buffer capacity <performance-buffer-capacity>`, then
       :ref:`reduce collision or solver work <performance-tradeoffs>`.
   * - Throughput levels off as you add worlds
     - Compare :ref:`throughput, latency, and memory <performance-multiple-worlds>`
       across world counts.

To label regions of your own code on the timeline, use
:class:`warp.ScopedTimer` with ``use_nvtx=True``.

Graph-level tracing gives whole-frame timing. To rank individual kernels inside
a captured frame, collect a separate trace with ``--cuda-graph-trace=node``.
Keep the two traces apart, because tracing each node adds overhead.

Once the timeline points to an expensive kernel, use Nsight Compute to profile
a matching CUDA graph node. Replace ``KERNEL_NAME`` with the name from the
Nsight Systems trace and adjust ``--launch-skip`` to sample a steady-state
launch.

.. code-block:: console

    ncu --target-processes all --graph-profiling node -k 'regex:KERNEL_NAME' \
        --launch-skip 10 --launch-count 1 -o h1-kernel \
        uv run -m newton.examples robot_h1 --viewer null --num-frames 300

Open ``h1-kernel.ncu-rep`` and compare compute and memory throughput in the
GPU Speed of Light Throughput section. The resource closer to saturation is
the one limiting the kernel.

.. _performance-graph-capture:

Capture a simulation frame
--------------------------

Each kernel launch from Python costs a few microseconds of CPU time. A frame
with several substeps can launch hundreds of kernels, and for small or
medium scenes the GPU finishes each one faster than Python can launch the
next. A CUDA graph records the frame's launches once and replays them with a
single host call, which removes that overhead.

Capture the full frame with :class:`warp.ScopedCapture`, including collision
detection, control updates, and device-side metrics, and replay it with
:func:`warp.capture_launch`. Before capturing, allocate buffers and run one
eager warm-up frame, so that first-step allocation and initialization happen
outside the graph. Keep the captured arrays, contacts, and solver alive for as
long as you replay the graph.

Simulation loop
^^^^^^^^^^^^^^^

The loop below takes a finalized :class:`Model`. It uses
:class:`~solvers.SolverSemiImplicit`, captures a full frame on CUDA, and steps
eagerly on CPU.

.. testsetup:: performance-loop

    import numpy as np
    import warp as wp
    import newton

    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    body = builder.add_body(xform=wp.transform((0.0, 0.0, 0.8), wp.quat_identity()))
    builder.add_shape_sphere(body, radius=0.5)
    model = builder.finalize()

.. testcode:: performance-loop

    class Simulation:
        def __init__(self, model, sim_substeps, use_graph=True):
            self.sim_substeps = sim_substeps
            self.sim_dt = 1.0 / 60.0 / sim_substeps

            self.state_0 = model.state()
            self.state_1 = model.state()
            newton.eval_fk(model, model.joint_q, model.joint_qd, self.state_0)
            self.control = model.control()
            self.pipeline = newton.CollisionPipeline(model)
            self.contacts = self.pipeline.contacts()
            self.solver = newton.solvers.SolverSemiImplicit(model)

            self.graph = None
            if use_graph and model.device.is_cuda:
                self.simulate()  # warm-up
                with wp.ScopedCapture(device=model.device) as capture:
                    self.simulate()
                self.graph = capture.graph

        def simulate(self):
            for i in range(self.sim_substeps):
                self.state_0.clear_forces()
                self.pipeline.collide(self.state_0, self.contacts)
                self.solver.step(self.state_0, self.state_1, self.control, self.contacts, self.sim_dt)
                if self.sim_substeps % 2 == 1 and i == self.sim_substeps - 1:
                    self.state_0.assign(self.state_1)
                else:
                    self.state_0, self.state_1 = self.state_1, self.state_0

        def step(self):
            if self.graph is not None:
                wp.capture_launch(self.graph)
            else:
                self.simulate()

The warm-up frame advances the simulation. Account for it when comparing
runs, or restore the initial state, including solver history, if the run must
start from the original conditions.

.. _performance-odd-substeps:

Odd substep counts
^^^^^^^^^^^^^^^^^^

The loop above alternates between two state buffers, A and B. Each substep
reads one and writes the other, then swaps the Python references. During
capture, the graph records which buffer each kernel reads and writes. With
three substeps:

.. code-block:: text

    substep 1: A -> B
    substep 2: B -> A
    substep 3: A -> B    final state is in B

Every replay starts by reading A again, but the newest state is in B, so the
next frame would restart from stale data. That is why the loop copies the
final state back to A with :meth:`State.assign` when the substep count is odd.
With an even count, the final state already lands in A. The same applies to
other double-buffered data, such as actuator state.
:ref:`stateful-actuators` shows how to alternate between two graphs instead of
copying.

What replay keeps fixed
^^^^^^^^^^^^^^^^^^^^^^^

A graph replays exactly what happened during capture: the same buffer
addresses, scalar arguments, launch dimensions, and Python decisions. Anything
that changes between frames must therefore live in device memory, and
anything recorded as a constant requires a new capture when it changes.

- Update controls in place, for example with
  ``control.joint_target_q.assign(targets)``, rather than replacing the array.
- Put counters that advance each replay in device arrays and update them
  with a kernel. For a schedule driven by a Python counter, capture a full
  repeating cycle of updates.
- Recapture after changing a recorded value such as ``dt``, a launch dimension,
  a buffer address, or a Python-side collision schedule.
- For in-place model edits, use :meth:`Model.get_attribute_update_flags` to
  find the flags for :meth:`~solvers.SolverBase.notify_model_changed`. The
  experimental :meth:`~solvers.SolverBase.is_notify_model_changed_graphable`
  query checks whether the notification can run inside capture. If you update
  the model separately from stepping, recapture the stepping graph
  unless the solver documents that reuse is safe. See :ref:`Runtime model updates`.

For example, :class:`~solvers.SolverFeatherstone` can capture a step that skips
the mass matrix update when ``update_mass_matrix_interval`` is greater than 1.
Replay repeats that choice even after notification marks the matrix dirty.
For forward simulations with kinematic joints, an armature edit and notification
can also replace a captured buffer, so recapture even with an interval of 1.

Some components have their own capture requirements. See
:ref:`solver_observables`, :ref:`actuators <stateful-actuators>`,
:ref:`deformable-selection`, and :doc:`/solvers/mujoco`.

For custom kernels launched repeatedly outside a graph, Warp's `launch objects
<https://nvidia.github.io/warp/stable/user_guide/runtime.html#launch-objects>`__
reduce Python launch overhead.

Validate the captured loop
^^^^^^^^^^^^^^^^^^^^^^^^^^

A mistake in capture usually produces a simulation that runs and looks
plausible but is wrong, so check it explicitly. Run eager stepping and graph
replay over the same simulated duration, change controls between replays, and
compare positions, velocities, and any relevant solver history. See
:ref:`Deterministic Contacts` for repeatable contact ordering.

.. dropdown:: Example: compare eager and captured stepping

   The eager warm-up frame counts toward the captured run's 20 frames. The
   check confirms that the sphere reaches the ground before comparing the
   final states, and covers both an even and an odd substep count.

   .. testcode:: performance-loop

       num_frames = 20

       for substeps in (4, 5):
           eager = Simulation(model, sim_substeps=substeps, use_graph=False)
           for _ in range(num_frames):
               eager.step()
           assert eager.contacts.rigid_contact_count.numpy()[0] > 0

           captured = Simulation(model, sim_substeps=substeps)
           replay_frames = num_frames - 1 if captured.graph is not None else num_frames
           for _ in range(replay_frames):
               captured.step()

           np.testing.assert_allclose(
               eager.state_0.body_q.numpy(), captured.state_0.body_q.numpy(), atol=1e-5
           )
           np.testing.assert_allclose(
               eager.state_0.body_qd.numpy(), captured.state_0.body_qd.numpy(), atol=1e-5
           )

.. testcode:: performance-loop
   :hide:

   # Check that the loop starts from the pose defined by a joint frame.
   builder = newton.ModelBuilder()
   link = builder.add_link()
   builder.add_shape_box(link, hx=0.1, hy=0.1, hz=0.1)
   joint = builder.add_joint_revolute(
       parent=-1,
       child=link,
       parent_xform=wp.transform((0.0, 0.0, 1.0), wp.quat_identity()),
   )
   builder.add_articulation([joint])
   articulated = Simulation(builder.finalize(), sim_substeps=4, use_graph=False)
   np.testing.assert_allclose(articulated.state_0.body_q.numpy()[link, :3], [0.0, 0.0, 1.0])

.. _performance-host-sync:

Keep per-step data on the device
--------------------------------

Reading data back to the host, for example with ``array.numpy()``, PyTorch
``tensor.item()``, or ``tensor.cpu()``, makes the CPU wait until the GPU has
finished all queued work. The GPU then sits idle while the CPU catches up and
launches the next step. Host reads also cannot run inside a CUDA graph.

- If a kernel processes only active contacts, launch it over the buffer
  capacity and check the contact count on the device instead of reading the
  count on the host.
- Accumulate metrics and peak counts on the device, and read them
  periodically or at the end of the run.
- Use host-side setters such as :meth:`Model.set_gravity` only for setup or
  occasional edits.

Rendering can also read from the device. Render once per frame, not once per
substep. Drawing contacts with :meth:`~viewer.ViewerBase.log_contacts` reads
the contact count on the host. For many worlds, display a subset with
:meth:`~viewer.ViewerBase.set_visible_worlds`. See :ref:`choosing-a-viewer`.

.. _performance-buffer-capacity:

Size contact and constraint buffers
-----------------------------------

Newton preallocates contact and constraint buffers, so their size is fixed for
the run. Buffers that are too small overflow and drop contacts, which silently
changes the physics. Buffers that are too large waste memory and can also
cost time, because some kernels, such as deterministic contact sorting, work
over the full capacity rather than only the active entries.

Measure peak buffer use at the intended world count in a scene that exercises
the expected load. Start with enough capacity to avoid overflow, then size each
buffer for the measured peak plus a margin. Repeat the check when the scene,
world count, or contact settings change.

Keep ``verify_buffers=True`` while testing :class:`CollisionPipeline`
capacities. It checks rigid narrow-phase overflow, including intermediate
buffers. Check ``soft_contact_count`` against ``soft_contact_max`` separately,
because ordinary particle soft contacts can overflow without a warning. Use the
solver's diagnostics to check constraint capacity.

:class:`CollisionPipeline` contact capacities are totals across worlds.
With :class:`~solvers.SolverMuJoCo` on the MuJoCo Warp backend, ``njmax``
limits constraints per world and ``naconmax`` is the shared runtime contact
capacity. Size shared buffers for the combined peak across worlds and per-world
limits for the busiest world. See :ref:`mujoco_overflow_observable`.

.. _performance-tradeoffs:

Reduce collision and solver work
--------------------------------

Some savings are free. Filter pairs that should never interact, choose a broad
phase suited to the scene, and request only the contact data the application
uses. Shared shapes (world ``-1``) can collide with every world, so keep them
to what the scene needs. See the
:ref:`collision performance notes <Performance>` for pipeline
options.

Other savings trade accuracy for speed. Evaluate each one against the baseline
accuracy metric. :ref:`Adaptive collision detection
<tuning-adaptive-collision-detection>` skips collision checks when motion
allows while keeping the solver timestep fixed. When tuning iterations or
tolerances, the :ref:`per-world solver residual <solver_residual_observable>`
available in Kamino and VBD checks convergence on the device, including during
graph replay.

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Change
     - What to recheck
   * - Detect collisions less often
     - Check for missed contacts, tunneling, and penetration, especially for
       fast bodies and thin geometry. See
       :ref:`collision-frequency-in-the-simulation-loop`.
   * - Simplify geometry or contact models
     - Check contact location and force distribution. Use
       :meth:`ModelBuilder.approximate_meshes` or adjust SDF resolution where
       the task tolerates changes to the collision surface. See
       :ref:`Collision Pipeline Details` and :ref:`Hydroelastic Contacts`.
   * - Reduce solver effort
     - Check convergence and task error after changing iterations or
       tolerances. If you reduce substeps, check stability and contacts at
       the larger timestep. See :ref:`Tuning Solver Reference`.
   * - Enable sleeping
     - Measure the speedup in a representative scene and check that bodies
       wake when needed. See :ref:`MuJoCo sleeping <mujoco-sleeping>`.

A stable simulation is not necessarily a realistic one. Set task-specific
physical limits, such as actuator loads or impact forces the real robot can
withstand. End an episode when it exceeds those limits and record it as a
failure. A smaller timestep can improve numerical stability without bringing
the trajectory within the robot's operating limits.

For the order in which to change these settings, see :ref:`Simulation Tuning`.

.. _performance-multiple-worlds:

Scale to multiple worlds
------------------------

Running many copies of a scene in one model is usually the cheapest way to
use a large GPU: one set of kernel launches advances every world. Build one
world and copy it with :meth:`ModelBuilder.replicate`. Approximate meshes and
build any needed SDFs before replication so the copies share the results.
Batch per-world updates in device kernels and use :ref:`Per-world reset masks`
to reset selected worlds.

Adding worlds raises throughput until the GPU is saturated. Past that point,
each frame simply takes longer. At several world counts, measure throughput
in world-steps per second, latency in milliseconds per frame, and peak memory.
A world-step is one physics substep in one world. For a fixed substep count
and world count, throughput is
``frames × substeps per frame × worlds / elapsed seconds``. Choose the world
count that meets the application's throughput, latency, and memory needs.

A model and solver run on a single device. For multiple GPUs, run one
simulation per device.

Further reading
---------------

Warp's documentation covers the underlying runtime in more depth:

- `Cold-start benchmarking
  <https://nvidia.github.io/warp/stable/user_guide/execution_and_performance/profiling.html#cold-start-benchmarking-approaches>`__
  and `reducing compilation and startup time
  <https://nvidia.github.io/warp/stable/user_guide/execution_and_performance/reducing_compilation_and_startup_time.html>`__
- `ScopedTimer
  <https://nvidia.github.io/warp/stable/user_guide/execution_and_performance/profiling.html#scopedtimer>`__,
  `timing within CUDA graphs
  <https://nvidia.github.io/warp/stable/user_guide/execution_and_performance/profiling.html#timing-in-cuda-graphs>`__,
  and `Nsight Compute profiling
  <https://nvidia.github.io/warp/stable/user_guide/execution_and_performance/profiling.html#nsight-compute-profiling>`__
- `CUDA graphs <https://nvidia.github.io/warp/stable/user_guide/runtime.html#graphs>`__
  and `graph allocations
  <https://nvidia.github.io/warp/stable/user_guide/execution_and_performance/memory_management.html#graph-allocations>`__
- `Concurrency
  <https://nvidia.github.io/warp/stable/user_guide/execution_and_performance/concurrency.html>`__
  and `synchronization guidance
  <https://nvidia.github.io/warp/stable/user_guide/execution_and_performance/concurrency.html#synchronization-guidance>`__
- `Measuring memory usage
  <https://nvidia.github.io/warp/stable/user_guide/execution_and_performance/memory_management.html#querying-memory-usage>`__
