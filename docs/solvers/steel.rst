.. SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
.. SPDX-License-Identifier: CC-BY-4.0

.. currentmodule:: newton

Steel
=====

Steel is Skild AI's rigid-body solver for articulated robots and rigid bodies.
It is integrated into Newton as :class:`~newton.solvers.SolverSteel`. The
solver works in generalized coordinates, uses semi-implicit integration with
implicit joint drives, and solves contacts, joint limits and the other
constraint rows with a matrix-free projected Gauss-Seidel sweep that runs on
CPU and CUDA.

.. experimental::

   :class:`~newton.solvers.SolverSteel`'s public API and behavior may change
   without prior notice. Its matrix-free solve runs on CPU and CUDA; contact
   torsion, contact compliance, joint friction, the non-default
   ``friction_mode`` values and sleeping with ``solve_mode="colored"`` require
   CUDA, and ``solve_mode="colored"`` runs the serial propagation sweep on CPU.

Within the Newton documentation, the :class:`~newton.solvers.SolverSteel` API
reference describes construction, supported features and the constructor
options, the Steel rows of the :ref:`Tuning Solver Reference` cover its tuning
knobs, and :doc:`/concepts/determinism` covers its run-to-run determinism.

Large single worlds
-------------------

For a CUDA scene with many free objects and some robots, start with
``solve_mode="colored"`` and ``articulated_contact_response="propagation"``.
Budget contacts separately from joint rows. Call
:meth:`~newton.solvers.SolverSteel.check_constraint_capacity` after a trial
run. A full contact buffer can also indicate truncation in collision detection.

Enable ``enable_joint_limits=True`` for mechanical stops. A finite
``joint_limit_activation_gap`` avoids reserving rows for distant stops.
Choose a gap that covers the fastest joint travel in one step, in radians
or metres as appropriate. Joint velocity limits are a separate option
(``enable_joint_velocity_limits``).

For a large single world with objects travelling across the scene, try
``CollisionPipeline(model, broad_phase="tree")``. It rebuilds the spatial
hierarchy on each collision pass. For objects that stay near their initial
positions, ``broad_phase="bvh"`` can cost less because it refits the existing
hierarchy. Measure collision and solver time together at representative
loads. Both modes respect collision group changes when reusing body slots.

A world with at least 64 free bodies can keep their velocities outside the
dense response. The propagation solver projects rigid-body speed limits
per body in world axes, including for rotated free roots. These limits
use no slots in ``free_body_constraint_max`` on this path. Wide colors
use multiple CUDA blocks in large worlds. By default a single block
processes the remaining colors in sequence.
For very large single worlds, deterministic parallel matching distributes
coloring across the GPU. In dense scenes with fixed-normal friction and
no torsion, a thread can solve all contacts of an ordered body pair in
contact index order. The scheduler prioritizes longer groups. All rows
are retained. Changing the order of updates can change the trajectory.
When grouped pairs use friction anchors and standalone joints, the first
two colors run across the grid. The remaining pairs form independent
contact islands. Each island visits its colors in order within one block.
The islands apply only during a contact sweep. Tree propagation and joint
updates can couple them again before the next sweep.

For dense stacks, try the experimental ``propagation_color_order="compact"``
to move independent pairs into earlier colors. On a single CUDA world
with grouped free-body contacts, ``propagation_color_order="split"``
processes nine compact colors in sequence and the remaining pairs in
parallel. Matching stops after 48 rounds. Pairs still waiting at that
point join the parallel solve, even if a later round could have placed
them in an earlier color. Each body divides its mass among the parallel
pairs touching it. Atomic velocity updates can change results between
runs. Check stack drift and settling at your target iteration count.
Deterministic solves, articulated response, standalone joints, island
scheduling, compliance and temporal iterations retain compact ordering.
Both options use the ordinary contact order outside grouped CUDA scheduling.

For large free-body worlds using ``split`` ordering without sleeping and
with ``update_mass_matrix_interval=1``, Steel can use each body's inverse
inertia for both unconstrained acceleration and contact response. It
retains the angular Schur complement for the gyroscopic correction.
This avoids a separate Cholesky factorization and can change roundoff.

With ``split`` ordering, multiple substeps, ``contact_hertz``, friction
anchors and warm starts, a conditional CUDA graph can reuse the first
substep's contact Jacobians and mass response. Each substep measures
the gap at the current contact points. If any contacting body rotates
by more than about 0.01 radians, follows prescribed motion or has a
contact with positive restitution, Steel rebuilds the response for the
rest of the step. Sleeping, shared normal anchors and surface velocity
buffers disable reuse. Eager execution always rebuilds the response,
so results can differ slightly from graph replay.

For a large stack of compound bodies, try the experimental
``parallel_contact_rows=True`` with ``solve_mode="colored"``,
``articulated_contact_response="propagation"`` and ``contact_hertz``.
Keep patch friction enabled in every sweep and disable contact torsion.
This selects the island schedule for grouped pairs even without standalone
joints. Contacts between two responsive bodies share one group even if
the collision pipeline reports the bodies in both orders. The original
contact normal and tangent directions still define the reported impulses.

In the first two colors, eight CUDA lanes share a body pair if it has at
least 64 constraint rows. In later colors they share pairs in islands
with at least 16 remaining pairs. Islands with 8 to 15 pairs also use
parallel rows when the first pair has at least 16 rows. For example, when 18 objects
rest on the same dynamic support with no other contacts, the first two
colors each handle one pair. The remaining 16 pairs still run in order
because they all update the support. Parallelism comes from sharing the
rows of each pair. Below the cutoff, each pair uses sequential updates.

The eight lanes compute updates from a common velocity and combine them
before the next batch.
The number of active normals sets the normal update weight. Each tangent
pair uses the updated normal load of its patch.

This changes convergence at a fixed iteration count. Check object drift
under load and sliding speeds on moving surfaces before enabling it in
production. Smaller scenes and schedules without grouped pairs retain
their ordinary sweep.

For compound bodies with many coplanar contacts, the experimental
``reduce_contact_patches=True`` option reduces the number of normal rows
in the propagation solve. It requires patch friction without contact
torsion. The collision pipeline keeps all contact points, so sticky
matching remains available. Omitted rows contribute no impulse.

For a patch with two anchors and at least 16 contacts, Steel keeps the
anchors, the deepest eligible contact and the extreme eligible contacts
along six directions in the tangent plane. To support distributed loads,
it also keeps every third patch member in contact order, starting with
the first. Changing contact order can therefore change which rows survive.
Contacts outside the friction footprint retain their rows. Smaller patches
retain all rows. The reduced footprint can miss a supporting corner and
change compliance, drift and tilt. Check these quantities under
representative loads before enabling reduction. The default keeps all
normal rows.

The schedule can be reused when the same contact IDs, endpoints and uniform
row widths recur. Contact geometry and response are rebuilt every step.

Internal substeps
~~~~~~~~~~~~~~~~~

With ``substeps=4``, one call to ``step(..., dt)`` advances four times by
``dt / 4``. Each substep runs the requested number of iterations. Use
distinct input and output states. External forces and controls remain
constant. Reported forces are those of the final substep. The default is
one substep.

With an external collision pipeline, call ``collide(..., dt=dt)`` once
before each step. When resetting a scene, call
:meth:`CollisionPipeline.reset_contact_matching` with the same world mask
as :meth:`~newton.solvers.SolverSteel.reset`.

To let Steel manage collision detection, construct it with
``collision_pipeline=pipeline`` and pass ``contacts=None`` to ``step``.
By default, Steel detects contacts once before the first substep and
resets matching when you reset the solver. Read the resulting contacts
from ``solver.contacts``. Setting the rigid collision frequency to ``NONE``
leaves that buffer under your control. Fill or clear it before stepping.

When all contacts use propagation, Steel can keep the row slots, graph
colors, body maps and joint sharing counts for the duration of the
step. It updates geometry, articulation responses, drives and limits at
each substep. When substeps share rows, friction anchors track motion
over the whole collision interval. Each substep starts with the preceding
substep's solved impulses when warm starting is enabled.
For articulated self-contact use ``propagation_same_articulation_rows=True``.
Mixed dense contacts, compliance, torsion, cached tree responses, double
buffering and mesh recovery use the regular preparation on every substep.
An active ``contact_gap_gate`` or finite ``contact_friction_gap_max`` also
requires rebuilding the rows because a contact can cross the gate between substeps.

The mass update interval counts integration substeps. For example,
``substeps=4, update_mass_matrix_interval=4`` factors the mass matrix
once per call. In a single world with a shared contact schedule, Steel skips
launching the intervening mass assembly and factorization kernels.
The tree response and joint limits still update every substep. Compare
against the default interval of one for rapidly changing poses.

The contact set and friction anchors are fixed between collision calls.
New pairs cannot enter during the step. Shorten the collision interval for
rapidly rotating mechanisms and high-speed impacts.

Contact frequency
~~~~~~~~~~~~~~~~~

``contact_hertz`` sets the target frequency for closed contact normals.
The default ``contact_damping_ratio=1.0`` gives critical damping. Lower
values allow oscillation. Higher values slow the return to equilibrium.
Use the default fixed-normal friction and leave explicit regularization and
compliance off. The solver limits the requested frequency for the timestep
and sweep count. Internal substeps share one contact sample, so the
frequency is also limited to twice the outer step rate. This additional
limit can only matter above four substeps. For a single supported body
well below the frequency cap,
the expected compression under gravity is approximately
:math:`g / (2 \pi f)^2`. Smaller timesteps can improve convergence while
keeping the requested frequency fixed. The default ``None`` preserves Steel's
existing contact law.

Temporal contact iterations
~~~~~~~~~~~~~~~~~~~~~~~~~~~

For a tall stack, try ``temporal_iterations=True`` with ``contact_hertz``
and ``articulated_contact_response="propagation"``. With four iterations
each biased sweep advances contact separation by a quarter of the
substep. Steel divides the free-body load across the sweeps, including
for a free root whose descendants all have fixed joints. It applies
the preceding contact impulses as a warm start, and integrates the mean
velocity. The final velocity includes any velocity-only relaxation.
Contact forces account for all sweeps of the last substep.

With multiple temporal sweeps, links sharing a joint split its contact
response in proportion to their constraint row counts. This lets a
heavily loaded base respond more quickly when a lightly loaded attachment
also touches another body. The physical joint response stays unchanged.

With sleeping enabled, set ``temporal_iterations=True`` and use at least
two biased iterations to enable a velocity-only pass. For example,
``iterations=3`` and ``velocity_iterations=1`` advance contact gaps three
times and then refine velocity without the penetration bias.

The sweeps share collision geometry, joint factorization and Jacobians.
Loads on trees with moving links and joint targets keep their substep timing. Keep enough
substeps for moving mechanisms and check joint errors before reducing
the count. Use ``contact_matching="sticky"`` on the collision pipeline
and ``contact_warmstart=True`` on the solver to carry contact history
across collision samples. Neither setting is required within a substep.

This experimental mode requires propagation for all contacts, interleaved
rows, friction in every sweep and no contact torsion. Set
``propagation_same_articulation_rows=True`` for multi-link trees.
One iteration keeps the ordinary solve. The default is off.

Moving surfaces
~~~~~~~~~~~~~~~

By default, mesh surface velocities drive friction only. On a conveyor, a
contact at a triangle edge can have a tilted normal even when the belt is
flat. Set ``contact_surface_normal_velocity=True`` to measure approach and
rebound relative to the moving surface along that normal too. This changes
the velocity targets without moving the collision geometry.

Speculative contacts
~~~~~~~~~~~~~~~~~~~~

To detect approaching bodies earlier, set ``speculative_contact_gap_max`` on
the :ref:`collision pipeline <speculative-contacts>` and pass the time until
the next collision update as ``dt`` to ``collide()``. The cap applies only to
the velocity-derived gap. Larger authored gaps still apply. Steel then
filters the reported contacts with ``contact_gap_gate``. A small fixed gate
can discard contacts needed to stop fast bodies before impact.

To keep normal response while reducing friction work on separated pairs,
set ``contact_friction_gap_max``. For example, with point friction and a limit
of ``0.002`` m, contacts more than 2 mm apart get only a normal row. When
Steel reuses rows across substeps, a gap that closes during the step can
delay friction until Steel rebuilds the rows. Check sliding and settling
at the intended step size. The default ``None`` applies no distance limit
to friction.

For large piles of free bodies with point friction (``friction_anchor_beta=0.0``),
``contact_gap_gate="adaptive"`` can reduce work when collision detection reports
many separated pairs. Each step Steel estimates surface travel from current
and force-predicted linear and angular velocities. It doubles the sum of both
shapes' travel and an allowance of twice the fastest translation in their
world. Smaller positive speculative scales increase this distance. Contacts
outside it reserve no solver rows. Sensors still see every reported contact.

This estimate can miss secondary impacts, particularly with large mass ratios.
Filtering can also change row ordering. Leave the default ``None`` to retain
all contacts. The adaptive mode retains all contacts for mixed articulations,
standalone joints, prescribed motion, surface velocities, warm starts, friction
patches, compliance, mesh recovery or a zero speculative scale.

Standalone and temporary joints
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Author a D6 joint after the owning trees. Leave it out of
``add_articulation`` and pass ``local_d6=True`` with propagation enabled.
Empty axis lists lock both frames. Add an angular axis for a hinge
or a linear axis for a slider. Set the joint's entry in ``model.joint_enabled``
on the device before stepping to attach or release it during graph replay.
Use ``collision_filter_parent=False`` if the bodies must collide after release.
The enabled flag does not edit builder collision exclusions.

This option also routes unowned revolute joints through the local solve.
Local constraints use the tree response at each endpoint and a factorization
of at most six rows per joint. Tree joints keep their generalized coordinates.
Use the same world for both links. World anchors use parent index -1.
For an enabled joint with one angular axis, initialize its coordinate in
``state.joint_q`` to select the turn count. Keep motion below half a turn per
step. Multi-axis rotations follow the principal inverse-kinematics branch.

For many attachments to articulated mechanisms, try ``local_d6="islands"``.
Steel keeps the first color of attachments parallel. In later colors it
groups joints that share links and propagates their combined impulses
through each tree once per batch. A joint sees changes on its own link
immediately. Changes on other links of the same tree arrive at the end
of the batch. Check convergence on tightly coupled mechanisms and use
``local_d6=True`` for propagation after each ordinary color.
Pure free-body groups retain their existing schedule.

For loaded chains, try ``local_d6_warmstart_decay=0.5`` with
``contact_warmstart=True``. This reuses half the previous reaction on
locked axes, scaled for the timestep. The solver applies the impulse
through the current joint frames and the existing contact warm start
propagation pass. Free-axis stops, drives and closures within one tree
start cold. Rebinding or disabling a joint clears its reaction. Call
:meth:`~newton.solvers.SolverSteel.reset` after teleporting a payload.
The default is zero. Larger values can cause oscillations in long chains.
This option uses atomic accumulation and requires unordered rows.

For a flexible chain, give each segment its own free root with
:meth:`~newton.ModelBuilder.add_body`. Connect adjacent segments **after**
building the bodies. This keeps the chain out of the tree factorization
without changing the coordinates of a robot holding one end. For example,
these segments have three driven angular axes and coincident end frames
at rest.

.. code-block:: python

    builder = newton.ModelBuilder()
    segments = []
    for i in range(12):
        pose = wp.transform(wp.vec3(0.2 * i, 0.0, 1.0), wp.quat_identity())
        body = builder.add_body(xform=pose)
        builder.add_shape_box(body, hx=0.1, hy=0.02, hz=0.02)
        segments.append(body)

    axes = [
        builder.JointDofConfig(axis=axis, target_ke=2.0, target_kd=0.1)
        for axis in (newton.Axis.X, newton.Axis.Y, newton.Axis.Z)
    ]
    for parent, child in zip(segments[:-1], segments[1:], strict=True):
        builder.add_joint_d6(
            parent,
            child,
            angular_axes=axes,
            parent_xform=wp.transform(wp.vec3(0.1, 0.0, 0.0), wp.quat_identity()),
            child_xform=wp.transform(wp.vec3(-0.1, 0.0, 0.0), wp.quat_identity()),
        )
    solver = newton.solvers.SolverSteel(
        builder.finalize(), articulated_contact_response="propagation", local_d6=True
    )

The iterative solve can leave a gap between the two anchors under load.
Measure that gap at the intended time step and loading. Keep joints in
the tree when exact kinematic closure along the chain is essential.

When requesting ``BODY_PARENT_F``, the reported wrench belongs to the body's
inbound tree joint. A standalone joint contributes an external load to each
tree. For example, if a gripper holds a free payload, the arm carries its
weight while the payload's free root reports zero force at equilibrium.

To reuse a gripper with a different product, call
:meth:`~newton.solvers.SolverSteel.set_local_joint_endpoints` after membership
edits and before collision. Supply a device array of parent and child pairs
(``wp.vec2i``) indexed by model joint. The returned mask identifies accepted
standalone joints. A free endpoint can switch to another active free body
in its world. A tree endpoint can move within that tree. World anchors stay
fixed. A rejected assignment disables that joint. Enable it again only
after checking the returned mask.

If a gripper picks up articulated products, reserve their articulation
indices at construction. For example, a grasp authored against the first
carton can also pick up a carton with hinged flaps in articulation 7
by passing ``local_d6_child_trees={grasp_joint: [7]}``. At runtime supply
the desired child **body** index in the endpoint pair. The original child
tree stays available. All choices must be in the same world and distinct
from the parent tree. Use this option only for articulated children.
The solver includes all reserved trees in coloring and propagation, so
list only products the gripper can reach.

Endpoint edits modify the model. Use a dedicated model, author these joints
with ``collision_filter_parent=False``, and initialize the endpoint schedule
before capturing the solve or include the edits in the graph. The scheduler
groups newly dependent joints within each existing color. Independent groups
run in parallel. A long chain created within one color runs sequentially,
so author permanent chains with their intended connections.

Template activation
~~~~~~~~~~~~~~~~~~~

Build all shapes and trees before creating the collision pipeline.
If a controller already knows which articulation to insert, it can set
that entry in a model-wide boolean mask directly. For example, a carton
dispenser can start with only the cartons on the line active. When it
dispenses a carton, initialize the root and flap joint coordinates,
velocities and controls, mark the tree active, then call
``solver.set_articulation_activity(state, active)`` before collision.
Keep stock active if it needs to support loads or respond to impacts.

Bind standalone joints after activating both endpoints. Steel rejects
an inactive body even when its joint is disabled. When checking a batch
of requests, save the requested enable flags before calling
``set_local_joint_endpoints``. The call disables rejected joints.

For interchangeable instances, use a pool to allocate a free row.
Each pool manages a contiguous range of identical articulations and
updates only that range of the activity mask. The following example
reserves the last eight instances. They begin inactive.

.. code-block:: python

   from newton.solvers.experimental import slots

   pool = slots.TemplatePool(model.articulation_count - 8, 8, model.device)
   active = wp.ones(model.articulation_count, dtype=wp.bool, device=model.device)
   pool.commit(active)
   solver.set_articulation_activity(state, active)

Pass ``pool.data`` as the ``pool`` argument of a Warp kernel. Use
``handle = slots.acquire(pool)`` to allocate an instance. A negative
``handle.row`` means the pool is full. For a group of instances of the same
template, ``slots.acquire_many(pool, count, handles, offset)`` writes all
the handles starting at the given offset or returns false without reserving
any rows. Allocate ``handles`` with ``dtype=slots.SlotHandle``.

Initialize the selected joint coordinates, velocities and controls. Keep
the handle with its original pool. Check ``slots.is_live(pool, handle)``
before using a retained row index. In a separate launch, remove an instance
with ``slots.release(pool, handle)``. Duplicate and stale releases return
false. Commit the pool and apply the activity mask before the next
collision pass. Explicit pairs also respect the activity mask. Released rows
are reusable after that boundary. Enable new attachments explicitly.

Use a dedicated model because activation edits collision groups. Apply the
first mask before capturing a solver step or include the edit in the graph.
On removal Steel saves each shape's collision group and discards the body's
contact warm starts and friction anchors. Reinsertion restores the group and
publishes the new pose. The reinserted tree starts a fresh mass update
interval, just as it would on its first step. Other articulations retain
their history and refresh schedule, even in the same world. Inactive slots
retain their allocated storage. Connect and mimic constraints are excluded.

With ``enable_sleeping=True``, Steel normally checks linear and angular
speeds to decide whether a body is quiet. A positive ``sleep_motion_threshold``
instead limits the root-mean-square displacement of each dynamic body's
material from its pose at the start of the quiet interval, in metres.
This can help stacks settle despite small velocity oscillations.

With experimental sleeping enabled, attaching a local joint wakes both
endpoint islands before the dynamics solve. Enabled local joints keep
their endpoints awake. Detached objects may sleep after the usual quiet
interval. Removing a sleeping object disables its local joints. Inserting
a slot wakes its articulation even when its initial pose is unchanged.
Sleeping requires distinct input and output states. With
``contact_warmstart=True``, awake contacts retain their usual matching
history. When sleeping skips a contact's rows, its next solve starts
without a carried impulse. This does not clear the stored friction anchors.

External resources
------------------

Skild maintains additional Steel documentation on its own site.

- `Steel documentation <https://steel.skild.ai/>`_: the documentation site,
  with concepts, guides, reference pages and examples.
- `Quick start <https://steel.skild.ai/start/quick-start/>`_: a first Steel
  simulation, then many worlds under a CUDA graph.
- `Tuning <https://steel.skild.ai/guides/tuning/>`_: how to get a scene right
  and check a setting, when to add substeps or iterations, and recipes for
  common scenes.
- `Porting from PhysX <https://steel.skild.ai/guides/porting-from-physx/>`_:
  the guide for moving a PhysX or Isaac Lab scene to Steel. It covers
  attribute mapping, solver option equivalents, what differs, and a migration
  procedure.
- `The step pipeline <https://steel.skild.ai/concepts/step-pipeline/>`_: the
  two halves of a Steel step, the per-articulation dynamics and the per-world
  constraint solve.
- `Constructor options <https://steel.skild.ai/reference/options/>`_: every
  keyword of the :class:`~newton.solvers.SolverSteel` constructor, generated
  from the solver's source, with guidance on when to change it.
- `Examples <https://steel.skild.ai/examples/>`_: the example scenes, grouped
  by topic, each with the command that runs it.
- `skild-ai/steel on GitHub <https://github.com/skild-ai/steel>`_: the
  repository behind the documentation site, with runnable example scenes
  and step-by-step agent workflows for tuning, debugging, validating, and
  porting from PhysX.
- `Launch write-up <https://www.skild.ai/blogs/steel>`_: Skild's announcement
  of Steel.
