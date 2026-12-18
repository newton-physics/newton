.. SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
.. SPDX-License-Identifier: CC-BY-4.0

.. currentmodule:: newton

.. _performance-guide:

Performance
===========

This guide covers how to profile a Newton simulation step, find its
bottlenecks, and make changes that raise throughput or lower latency, whether
for reinforcement learning across thousands of worlds, large batched scenes, or
real-time control loops. The advice targets Newton-level settings on the Warp
CUDA backend, though much of it also applies to Warp's CPU backend. For
writing fast custom kernels, see Warp's `performance guide
<https://nvidia.github.io/warp/stable/user_guide/execution_and_performance.html>`__.

Where the time goes
-------------------

Newton runs each simulation step as a sequence of Warp kernels on the GPU.
The CPU mostly queues these kernels, so a step is fast when the GPU stays busy
doing useful work. In this guide, a *frame* is one iteration of the
application's step loop, which can run several solver substeps. Step time is
usually lost in one of three ways:

- **The GPU does more work than the task needs.** Collision detection, solver
  iterations, and substeps dominate the cost of most scenes. See
  :ref:`performance-buffer-capacity` and :ref:`performance-tradeoffs`.
- **The GPU waits for the CPU.** Launching many small kernels from Python, or
  reading results back to the host during a step, leaves the GPU idle. See
  :ref:`performance-graph-capture` and :ref:`performance-host-sync`.
- **The batch is too small to fill the GPU.** A single small world rarely
  uses the whole device. See :ref:`performance-multiple-worlds`.

Before the first step, kernel compilation and model building add a one-time
startup cost, which matters most for short runs. See
:ref:`performance-startup`.

These causes can look alike from the outside, so it pays to measure before
changing anything. :ref:`performance-benchmarking` shows how to time a
baseline and tell which cause applies.

.. _performance-benchmarking:

Measure and profile
-------------------

It is recommended to measure from the top down: start with the whole step loop,
then narrow in with more detailed tools only as far as you need to.

.. list-table::
   :header-rows: 1
   :widths: 10 40 25 25

   * - Stage
     - Question
     - Tool
     - Section
   * - 1
     - How fast is the simulation? This is the baseline.
     - Wall-clock timing of the step loop
     - `Time the workload`_
   * - 2
     - Where does a frame spend its time?
     - Nsight Systems timeline
     - `Profile the timeline`_
   * - 3
     - Why is a specific kernel slow?
     - Nsight Compute
     - `Profile a kernel`_

You can usually stop as soon as you know what to fix. Problems caused by
Newton-level settings tend to show up in the timeline, so Nsight Compute is
mainly useful when a single kernel dominates the frame.

To check whether upgrading Newton slowed a workload down, use Newton's ASV
benchmark suite instead, as described in `Compare Newton versions`_.

Choose an accuracy metric
^^^^^^^^^^^^^^^^^^^^^^^^^

Optimizations fall into two groups:

- **Result-preserving:** Graph capture, removing host synchronizations,
  and disabling debug checks reduce the cost of the whole frame (solver,
  collision detection, and any other stage) without changing the
  simulated result.
- **Result-changing:** fewer substeps or solver iterations, less frequent
  collision detection, and simpler geometry reduce the work done by individual
  stages, but can change the result.

A result-changing speedup is only suitable if the simulation still does what the
task requires. Before optimizing, it is recommended to:

1. **Choose a metric.** Pick an accuracy metric, such as tracking error,
   penetration depth, or force balance, and a tolerance for it.
   :ref:`Simulation Tuning` explains how to choose one.
2. **Build a reference.** For solver tuning, increase substeps or iterations
   until the metric converges, and use that run as the reference.
3. **Check physical limits.** Matching the reference is not enough on its
   own. Also check that quantities such as actuator loads or impact forces
   stay within what the real system can withstand.

Time the workload
^^^^^^^^^^^^^^^^^

Before timing or profiling, check that Warp's debug-mode compilation and CUDA
error verification are off. Both add checks to every launch. See Warp's
`debugging guide
<https://nvidia.github.io/warp/stable/user_guide/debugging.html>`__.

To time your step loop:

1. Warm up the simulation, and replay any captured graph once. The first steps
   compile kernels and allocate memory, which you do not want in a
   steady-state measurement.
2. Synchronize the device, start the timer, run a batch of frames, and
   synchronize again before stopping the timer. Kernel launches return before
   the GPU finishes, so without the final synchronization the timer only
   measures how long it took to queue the work. Avoid timing sections
   inside the batch with host timers. Each inner timer would need its own
   synchronization, which stalls the host and changes the timing of the
   batch around it. To see where time goes within a frame, a profiler is
   the better tool, as described in `Profile the timeline`_.

To keep results comparable, report startup and steady-state timing
separately, repeat each measurement to see how much it varies, and change
one setting at a time.

It is recommended to report latency in milliseconds per frame and throughput
in world-frames per second, ``frames × worlds / elapsed seconds``. Throughput
rises when you reduce substeps or iterations, but it only compares runs that
use the same frame duration. To compare per-substep cost, use world-steps per
second. To compare runs with different frame durations, use the real-time
factor. Both are defined in :ref:`simulation-benchmark-metrics`.

A run that blows up or drops contacts can look faster because it is doing
less work. Before you trust a performance improvement, check that:

- The final state contains no non-finite values (NaN or infinity).
- No contact or constraint buffer overflowed. See
  :ref:`performance-buffer-capacity`.
- The accuracy metric stays within tolerance of the baseline. See
  `Choose an accuracy metric`_.

For a quick check of an installation or a known workload, the built-in
examples report headless frames per second after warm-up:

.. code-block:: console

    uv run -m newton.examples basic_shapes --benchmark 10 --num-frames 1000

The examples synchronize after every frame, so their numbers are not directly
comparable with a loop timed as above.

.. _performance-profiling:

Profile the timeline
^^^^^^^^^^^^^^^^^^^^

A timeline profiler shows whether the GPU is busy, idle, or waiting on the CPU,
so you can tell which of the three causes in `Where the time goes`_ applies.
Nsight Systems is recommended. Optionally, pass ``--viewer null`` to keep
rendering out of the timeline and profile simulation stepping alone:

.. code-block:: console

    nsys profile -o h1 --trace=cuda,nvtx,osrt \
        uv run -m newton.examples robot_h1 --viewer null --num-frames 300

A good place to start is the gaps in the steady-state GPU timeline and the
corresponding CUDA API calls. To record only the steps after warm-up, limit
the profiler capture range as described in Warp's `profiling guide
<https://nvidia.github.io/warp/stable/user_guide/execution_and_performance/profiling.html#limiting-the-profiler-capture-range>`__.
For a general introduction to the tool, see the `Nsight Systems User Guide
<https://docs.nvidia.com/nsight-systems/UserGuide/index.html>`__.

.. list-table::
   :header-rows: 1
   :widths: 38 62

   * - What you see
     - What to check first
   * - GPU idle between many short kernels
     - Check for CPU launch overhead and
       :ref:`capture the frame <performance-graph-capture>`.
   * - CPU waits or device-to-host copies inside the step
     - Trace the calls to :ref:`host reads <performance-host-sync>`,
       such as contact-count reads and viewer logging.
   * - Collision or solver work dominates
     - :ref:`Check buffer capacity <performance-buffer-capacity>`, then
       :ref:`reduce collision or solver work <performance-tradeoffs>`.

To label regions of your own code on the timeline, use
:class:`warp.ScopedTimer` with ``use_nvtx=True``, as shown in Warp's
`ScopedTimer documentation
<https://nvidia.github.io/warp/stable/user_guide/execution_and_performance/profiling.html#scopedtimer>`__.

Graph-level tracing gives whole-frame timing. To rank individual kernels inside
a captured frame, collect a separate trace with ``--cuda-graph-trace=node``.
It is best to keep the two traces apart, because tracing each node adds
overhead.

Profile a kernel
^^^^^^^^^^^^^^^^

Once the timeline points to an expensive kernel, use Nsight Compute to profile
a matching CUDA graph node. Replace ``KERNEL_NAME`` with the name from the
Nsight Systems trace and adjust ``--launch-skip`` to sample a steady-state
launch.

.. code-block:: console

    ncu --target-processes all --graph-profiling node -k 'regex:KERNEL_NAME' \
        --launch-skip 10 --launch-count 1 -o h1-kernel \
        uv run -m newton.examples robot_h1 --viewer null --num-frames 300

Open ``h1-kernel.ncu-rep`` in the Nsight Compute UI and start with these
sections:

- **GPU Speed Of Light Throughput** compares the kernel's compute and memory
  throughput with the hardware peak. If one of them is close to the peak, the
  kernel is compute-bound or memory-bound, and reducing that kind of work helps
  most. If both are low, the kernel is limited by latency or does not have
  enough parallel work.
- **Launch Statistics** reports the grid size and *Waves Per SM*. Fewer than
  one wave means the launch leaves part of the GPU idle. Kernels that launch
  one thread per world, body, or contact can then often handle more worlds
  with little increase in kernel time.
- **Occupancy** shows how many warps each SM keeps in flight, and whether
  registers or shared memory limit that number. Low occupancy limits how well
  the kernel hides memory latency.

These metrics describe one kernel. To find out how far the whole step scales,
measure it at several world counts as described in
:ref:`performance-multiple-worlds`.

To map metrics back to lines of kernel source, compile with
``wp.config.lineinfo = True``. Warp's `Nsight Compute profiling guide
<https://nvidia.github.io/warp/stable/user_guide/execution_and_performance/profiling.html#nsight-compute-profiling>`__
covers this and walks through a complete example.

Compare Newton versions
^^^^^^^^^^^^^^^^^^^^^^^

If a workload runs slower after upgrading Newton, check whether the
regression shows up in Newton's airspeed velocity (ASV) benchmark suite,
described in the :doc:`development guide </guide/development>`. To compare
two releases, run the suite against both from the repository root:

.. code-block:: console

    uvx --with virtualenv asv continuous --launch-method spawn v1.7.0 v1.8.0

If the suite does not show the regression, consider opening a `GitHub issue
<https://github.com/newton-physics/newton/issues>`__. Include a minimal
script that reproduces it, timings from both versions measured as described
in `Time the workload`_, and your hardware, driver, and Warp versions.

.. _performance-graph-capture:

Reduce Python launch overhead
-----------------------------

Each kernel launch from Python costs a few microseconds of CPU time. A frame
with several substeps can launch hundreds of kernels, and for small or
medium scenes the device finishes each one faster than Python can launch the
next. A graph records the frame's launches once and replays them with a
single host call on CPU or CUDA, which removes that overhead.

Capture a simulation frame
^^^^^^^^^^^^^^^^^^^^^^^^^^

It is recommended to capture the full frame with :class:`warp.ScopedCapture`,
including collision detection, control updates, and device-side metrics, and
to replay it with :func:`warp.capture_launch`. Before capturing, allocate
buffers and run one eager warm-up frame, so that first-step allocation and
initialization happen outside the graph. Keep the captured arrays, contacts,
and solver alive for as long as you replay the graph.

The loop below takes a finalized :class:`Model`. It uses
:class:`~solvers.SolverSemiImplicit` and captures a full frame on CPU or CUDA.
CPU graphs use Warp's experimental API Capture backend.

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
            if use_graph:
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

.. warning::

   With double-buffered state and an odd substep count, a captured graph
   silently replays every frame from stale state unless the final state is
   copied back to the input buffer. The simulation runs without errors but
   does not advance correctly.

The loop above alternates between two state buffers, A and B. Each substep
reads one and writes the other, then swaps the Python references. During
capture, the graph records which buffer each kernel reads and writes. With
three substeps:

.. parsed-literal::

    substep 1: **A** -> B    every replay reads from A
    substep 2: B -> A
    substep 3: A -> **B**    but the final state is in B

Every replay starts by reading A again, but the newest state is in B, so the
next frame would restart from stale data. That is why the loop copies the
final state back to A with :meth:`State.assign` when the substep count is odd.
With an even count, the final state already lands in A. The same applies to
other double-buffered data, such as actuator state.
:ref:`stateful-actuators` shows how to alternate between two graphs instead of
copying. :class:`CollisionSubstepScheduler` avoids the problem by requiring an
even substep count.

Graph capture limitations
^^^^^^^^^^^^^^^^^^^^^^^^^

A graph replays exactly what happened during capture: the same buffer
addresses, scalar arguments, launch dimensions, and Python-side decisions.
Only the contents of those buffers can change between replays, so anything
that changes between frames must live in device memory. Changing a recorded
value requires a new capture.

- Update controls in place, for example with
  ``control.joint_target_q.assign(targets)``, rather than replacing the array.
- Put counters that advance each replay in device arrays and update them
  with a kernel. For a schedule driven by a Python counter, capture a full
  repeating cycle of updates.
- Recapture after changing a recorded value such as ``dt``, a launch dimension,
  a buffer address, or a Python-side collision schedule.
- For in-place model edits, use :meth:`Model.get_attribute_notify_flags` to
  find the flags for :meth:`~solvers.SolverBase.notify_model_changed`. The
  experimental :meth:`~solvers.SolverBase.is_notify_model_changed_graphable`
  query checks whether the notification can run inside capture. If you update
  the model separately from stepping, recapture the stepping graph unless the
  solver documents that reuse is safe. See :ref:`Runtime model updates`.

Solvers can also make Python-side decisions inside ``step()``, such as
skipping an expensive update on some steps. Replay repeats the decision made
at capture time, so check the solver's parameters before capturing, for
example ``update_mass_matrix_interval`` on
:class:`~solvers.SolverFeatherstone`.

To branch or loop on simulation results, use :func:`warp.capture_if` or
:func:`warp.capture_while`. These read their condition from a device array on
each replay. The branch bodies are still recorded once. The experimental
:class:`CollisionSubstepScheduler` uses this to decide when to run collision
detection. These conditionals work in CPU graphs; on CUDA they require CUDA
12.4 or newer. Outside capture, these functions evaluate the condition on the
host, synchronizing CUDA execution when necessary.

Some components have their own capture requirements. See
:ref:`solver_observables`, :ref:`actuators <stateful-actuators>`,
:ref:`deformable-selection`, and :doc:`/solvers/mujoco`.

.. note::

   Warp API Capture records resource IDs passed as plain integers as
   numeric data. Replay of a saved ``.wrp`` graph that depends on those IDs
   is unsupported, even in the process that captured it.

   Warp currently serializes only Mesh resources. ``wp.capture_save()``
   rejects nonzero HashGrid, Volume, and BVH IDs passed as ``wp.handle``
   scalars or fields of a struct passed by value. A save can succeed with
   these IDs in handle arrays, and Warp leaves those IDs unremapped.
   See the `Warp API Capture limitations
   <https://nvidia.github.io/warp/stable/user_guide/runtime.html#apic-save-load>`__.

   With Warp 1.20.0 and earlier, a CPU graph that launches several overloads
   of one generic kernel replays the overload captured last for all of these
   launches, which writes wrong values and can write past the end of arrays
   (`warp#2140 <https://github.com/NVIDIA/warp/issues/2140>`__). This includes
   Newton's generic kernels: :meth:`Model.select_body_variants` and masked
   resets of ``SolverCoupled`` launch one kernel for several data types, and so
   do selection-view setters and getters used for several data types in one
   graph. Capture such graphs on CUDA.

   With Warp 1.20.0 and earlier, a CPU graph cannot record a copy between
   non-contiguous arrays, such as strided or indexed views: the capture
   raises ``NotImplementedError``. Captured Newton calls copy some caller
   arrays, such as state arrays, so pass contiguous arrays to code that you
   capture on CPU.

   Warp 1.19's CPU graphs run mesh refits and volume rebuilds only while
   recording, and their replays reuse the recorded result without an error.
   On CPU, capture :meth:`SensorCamera.update() <sensors.SensorCamera.update>`
   with deformable triangle meshes and :meth:`ParticleSurface.extract()
   <geometry.ParticleSurface.extract>` only with Warp 1.20 or newer.

.. warning::

   Capture mistakes rarely raise errors. A graph that reads a stale buffer, as
   in the :ref:`odd substep case <performance-odd-substeps>`, or replays a
   value frozen at capture time may still run and look plausible, but the
   results are likely wrong. A test can catch these cases if it runs eager
   stepping and graph replay over the same simulated duration, changes
   controls between frames, and compares positions, velocities, and relevant
   solver history.
   See :ref:`Deterministic Contacts` for repeatable contact ordering.

.. testcode:: performance-loop
   :hide:

   # Compare eager stepping and graph replay for even and odd substep counts.
   # The captured run's eager warm-up frame counts toward its frames.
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

For custom kernels launched repeatedly outside a graph, Warp's `launch objects
<https://nvidia.github.io/warp/stable/user_guide/runtime.html#launch-objects>`__
reduce Python launch overhead.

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
launches the next step. Host reads also cannot run inside a graph.

Where possible, process per-step data where it lives. Custom per-step logic,
such as filtering contacts, computing rewards, or applying controls, runs best
as Warp kernels, or as PyTorch or JAX operations on zero-copy views from
:func:`warp.to_torch` or :func:`warp.to_jax`, rather than as Python code on
host copies of the arrays. Reading results on the host only when the
application needs them keeps the GPU busy. For example:

- Accumulate metrics and peak counts on the device, and read them
  periodically or at the end of the run.
- Use host-side setters such as :meth:`Model.set_gravity` only for setup or
  occasional edits.
- Drawing contacts with :meth:`~viewer.ViewerBase.log_contacts` reads the
  contact count on the host, so enable it only when you need to inspect
  contacts.

.. _performance-buffer-capacity:

Size contact and constraint buffers
-----------------------------------

Newton preallocates contact and constraint buffers, so their size is fixed for
the run. Buffers that are too small overflow and drop contacts, which silently
changes the physics. Buffers that are too large waste memory and can also
cost time, because some kernels, such as deterministic contact sorting, work
over the full capacity rather than only the active entries.

It is recommended to measure peak buffer use at the intended world count in a
scene that exercises the expected load. Start with enough capacity to avoid
overflow, then size each buffer for the measured peak plus a margin. Track
``rigid_contact_count`` and ``soft_contact_count`` on :class:`Contacts` as a
running maximum on the device (see :ref:`performance-host-sync`). Some capacities, including those of
:class:`CollisionPipeline`, are totals shared by all worlds; size them for the
combined peak. Others are per-world limits; size those for the busiest world.
Repeat the check when the scene, world count, or contact settings change.

Set the total capacities with the ``rigid_contact_max`` and
``soft_contact_max`` arguments of :class:`CollisionPipeline`.
:ref:`Convex Primitive Contacts` explains how the defaults are estimated. Keep
``verify_buffers=True`` while testing capacities. It warns when the rigid
narrow phase overflows, including its intermediate buffers. Ordinary particle
soft contacts can overflow without a warning, so compare the peak
``soft_contact_count`` with ``soft_contact_max`` yourself.

Some features and solvers have their own buffers and diagnostics:

- Mesh soft contacts: :ref:`full-surface-mesh-contact-costs`.
- Hydroelastic contacts: ``buffer_fraction`` in :ref:`Hydroelastic Contacts`.
- :class:`~solvers.SolverMuJoCo`: ``nconmax`` and ``njmax`` in
  :ref:`Tuning MuJoCo`, and the device-side overflow flags in
  :ref:`mujoco_overflow_observable`.
- :class:`~solvers.SolverVBD`: per-body contact buffers in
  :ref:`vbd-contact-buffers`.

.. _performance-tradeoffs:

Reduce collision and solver work
--------------------------------

Some savings are free: filtering pairs that should never interact, choosing a
broad phase suited to the scene, and requesting only the contact data the
application uses. Shared shapes (world ``-1``) can collide with every world,
so it helps to keep them to what the scene needs. See the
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

For the order in which to change these settings, see :ref:`Simulation Tuning`.

.. _performance-multiple-worlds:

Scale to multiple worlds
------------------------

Running many copies of a scene in one model is usually the cheapest way to
use a large GPU: one set of kernel launches advances every world. It is
recommended to build one world and copy it with
:meth:`ModelBuilder.replicate`, approximating meshes and building any needed
SDFs before replication so the copies share the results. Per-world updates
are cheapest when batched in device kernels, and :ref:`Per-world reset masks`
reset selected worlds.

A single small world rarely keeps a GPU fully utilized. Until the GPU is
saturated, extra worlds add little to the latency, so throughput rises almost
in step with the world count. Once it is saturated, latency grows with every
added world and throughput plateaus.

At several world counts, measure throughput and latency as described in
`Time the workload`_, along with peak device memory. When Warp allocates from
the CUDA memory pool, which it does by default on supported devices,
:func:`warp.get_mempool_used_mem_high` reports the peak. This peak is
process-global and cannot be reset between runs, so measure each world count
in its own process. It also does not count allocations made outside the pool.
See Warp's guide to `measuring memory usage
<https://nvidia.github.io/warp/stable/user_guide/execution_and_performance/memory_management.html#querying-memory-usage>`__.
Choose the world count that meets the application's throughput, latency, and
memory needs.

Newton does not split a simulation across GPUs: each model and its solver
live on one device. To use several GPUs, build a separate model and solver on
each device and divide the worlds among them.

.. tip::

   Rendering cost also grows with the world count, because the viewer copies
   and draws every visible world each frame. When you need to watch a large
   batch, render a subset with :meth:`~viewer.ViewerBase.set_visible_worlds`.
   See :ref:`choosing-a-viewer`.

.. _performance-startup:

Reduce startup time
-------------------

Before the first step, Warp compiles the kernels each module uses, and Newton
builds the model, including mesh approximations and SDFs. In long training
runs this cost is small, but in short runs, tests, and interactive work it
can exceed the time spent stepping. Measure it separately from the steady
state, as described in `Time the workload`_.

- Warp caches compiled kernels on disk and reuses them in later runs while the
  kernel code is unchanged. In containers and cluster jobs, consider pointing
  the cache at persistent storage, using the ``WARP_CACHE_PATH`` environment
  variable or :data:`warp.config.kernel_cache_dir`, so that each job does not
  start with an empty cache.
- Warp compiles a backward version of every kernel by default. For your own
  kernels that never need gradients, you can set ``enable_backward=False``
  per kernel or module. This shortens compilation but does not change step
  time, because backward kernels only run when you compute gradients. Leave
  the global ``warp.config.enable_backward`` enabled, because some Newton features still
  require gradients during forward simulation. See Warp's `module settings
  <https://nvidia.github.io/warp/stable/user_guide/configuration.html#module-settings>`__.
  Gradient support in the model is different: it adds memory and time to
  every step. Models are built without it by default, so keep
  ``requires_grad=False`` in :meth:`ModelBuilder.finalize` unless the task
  differentiates through the simulation. In that case, see
  :ref:`Differentiability` and benchmark with gradients enabled. With a
  :class:`~newton.CollisionPipeline`, soft contacts inherit ``requires_grad`` from
  the model, while rigid-contact gradients need an explicit
  :func:`newton.eval_rigid_contact_kinematics` call that belongs in the
  benchmark. See :ref:`Differentiable Contacts`.
- Building one world and copying it with :meth:`ModelBuilder.replicate`, with
  meshes approximated and SDFs built before replication, means this work runs
  once rather than once per world. See :ref:`performance-multiple-worlds`.

Warp's guide to `reducing compilation and startup time
<https://nvidia.github.io/warp/stable/user_guide/execution_and_performance/reducing_compilation_and_startup_time.html>`__
covers further options.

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
