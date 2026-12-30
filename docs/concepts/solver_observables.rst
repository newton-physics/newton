.. SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
.. SPDX-License-Identifier: CC-BY-4.0

.. currentmodule:: newton

.. _solver_observables:

Solver Observables
==================

.. experimental::

   The solver observable API may change while additional solvers and observable
   categories are migrated to it.

Quantities produced by a solver but not required to advance simulation belong
in :class:`newton.solvers.SolverBase.Observables`, separately from
:class:`~newton.State` and :class:`~newton.Contacts`. Request only the arrays
an application needs by composing entries from ``solver.ObservableKind`` in a set:

.. code-block:: python

   from newton.solvers import SolverMuJoCo

   solver = SolverMuJoCo(model)
   observables = solver.observables(
       {
           solver.ObservableKind.BODY_QDD,
           solver.ObservableKind.BODY_PARENT_F,
       }
   )

   solver.step(state_in, state_out, control, contacts, dt, observables=observables)
   acceleration = observables.body_qdd
   parent_wrench = observables.body_parent_f

The required ``kinds`` argument accepts a collection, passed positionally or by
keyword. Use ``solver.observables(set())`` to allocate an empty container, or
``solver.observables(solver.supported_observables)`` to explicitly request every
observable supported by the configured solver. ``contacts`` and ``requires_grad``
are keyword-only. Prefer selecting only the outputs you need:
the supported set varies by backend and can grow as solvers gain capabilities.
Supply ``contacts=contacts`` whenever the requested set includes contact-indexed fields.

Allocate an observable container once and reuse it across steps. The container is
owned by the solver instance that allocated it. Contact-indexed observables are
sized from the rigid and soft capacities of the :class:`~newton.Contacts` passed to
the factory, typically created by a :class:`~newton.CollisionPipeline`:

.. code-block:: python

   pipeline = newton.CollisionPipeline(model)
   solver = newton.solvers.SolverXPBD(model)
   contacts = pipeline.contacts()
   observables = solver.observables(kinds={solver.ObservableKind.CONTACT_F}, contacts=contacts)

   pipeline.collide(state_in, contacts)
   solver.step(state_in, state_out, control, contacts, dt, observables=observables)
   contact_force = observables.contact_f

All requested arrays are allocated when ``observables()`` returns. An unrequested
field is ``None``; a requested field with zero capacity is an empty array.
Contact-indexed requests require contacts even when their capacity is zero.
Body- and joint-only observables need neither a pipeline nor contacts; if contacts
are supplied for such requests or an empty request, they are ignored and
``observables.contacts`` is ``None``.

A solver advertises available entries through
:attr:`~newton.solvers.SolverBase.supported_observables` and rejects an
unsupported request during allocation. Passing an observable container to a
different solver, or contacts that exceed its contact arrays, is also rejected.

Standard observables
--------------------

.. list-table::
   :header-rows: 1
   :widths: 29 40 31

   * - Kind and field
     - Description
     - Solvers
   * - ``BODY_QDD`` / ``observables.body_qdd``
     - Rigid-body center-of-mass spatial accelerations in the world frame
     - :class:`~newton.solvers.SolverMuJoCo` and
       :class:`~newton.solvers.SolverKamino`
   * - ``BODY_PARENT_F`` / ``observables.body_parent_f``
     - Incoming parent-joint wrenches on rigid bodies
     - :class:`~newton.solvers.SolverMuJoCo`,
       :class:`~newton.solvers.SolverFeatherstone`,
       :class:`~newton.solvers.SolverSteel`,
       :class:`~newton.solvers.SolverKamino` (PADMM and SCC), and
       :class:`~newton.solvers.SolverXPBD`
   * - ``CONTACT_F`` / ``observables.contact_f``
     - Contact spatial forces in the row layout of the step's contacts
     - :class:`~newton.solvers.SolverMuJoCo`,
       :class:`~newton.solvers.SolverXPBD`, :class:`~newton.solvers.SolverVBD`,
       :class:`~newton.solvers.SolverKamino`, :class:`~newton.solvers.SolverSteel`,
       and :class:`~newton.solvers.SolverStyle3D`
   * - ``SOLVER_RESIDUAL`` / ``observables.solver_residual``
     - Per-world convergence residual of the step; see :ref:`solver_residual_observable`
     - :class:`~newton.solvers.SolverKamino`, :class:`~newton.solvers.SolverVBD`, and
       :class:`~newton.solvers.SolverMuJoCo`
   * - ``SOLVER_ITERATIONS`` / ``observables.solver_iterations``
     - Per-world iteration count of the step; see :ref:`solver_iterations_observable`
     - :class:`~newton.solvers.SolverMuJoCo`
   * - ``TENDON_SEGMENT_TENSION``, ``TENDON_SEGMENT_LENGTH``,
       ``TENDON_SEGMENT_ELONGATION``, ``TENDON_SEGMENT_ACTIVE``
     - Axial tension [N], straight length [m], signed elongation [m], or activity,
       indexed by authored tendon segment. The fields use the lowercase kind names.
     - :class:`~newton.solvers.SolverXPBD` and :class:`~newton.solvers.SolverVBD`
       (with at least one VBD iteration and native rigid-body integration)

:class:`~newton.solvers.SolverKamino` computes acceleration as the discrete
step-average ``(body_qd_out - body_qd_in) / dt``. Across an impact, this includes
the velocity impulse divided by ``dt``. MuJoCo computes ``BODY_QDD`` and
``BODY_PARENT_F`` even with ``disable_sensors=True`` by enabling the
post-constraint RNE stage independently of sensors.
With ``use_mujoco_cpu=True``, body and contact observables are exported
from the step's input dynamics, including with RK4; use the input state for
contact positions. Body observables require Euler, RK4, implicit, or implicitfast
integration. ``CONTACT_F``, like the ``SolverMuJoCo.ObservableKind.QFRC_*`` kinds,
supports any integrator; overflow observable requests are rejected.

:class:`~newton.solvers.SolverSteel` accounts ``BODY_PARENT_F`` from the step's solved
motion, including its contact, friction, spin and loop-closure impulses, so loads carried by a
subtree reach the joints that support it; see the solver's documentation for the cases it leaves
out. Like :class:`~newton.solvers.SolverMuJoCo`, it reconstructs the wrench from the bodies' rigid
inertia, without joint armature, so a dynamic joint's projected wrench is its generalized load
(``joint_f``, explicit passive spring and damping forces, and joint-space rows) less
``armature * qdd``. :class:`~newton.solvers.SolverFeatherstone` reports the start-of-step inverse
dynamics at zero joint acceleration instead.

:class:`~newton.solvers.SolverKamino` with PADMM or SCC reports the sum of all incoming joints'
actuation, constraint, friction, and limit wrenches on each body in ``BODY_PARENT_F``. This
includes all joints that have the body as a child/follower.

The wrench is expressed in world coordinates about the body's center of mass
at the dynamics evaluation (the input pose for Euler integration, and the midpoint
for Moreau--Jean integration).

For articulations that have a tree structure (no loops), ``BODY_PARENT_F`` is well-defined.
In closed-loop systems, however, it does not necessarily have an easy interpretation for bodies
participating in a loop:

- Some bodies have more than one incoming joint; those report the sum of the incoming wrenches
  across all incoming joints.
- In a loop, the forces between the bodies that lead to given dynamics are typically not unique,
  therefore the joint wrenches are not well-defined. The solver may not recover a minimum-norm
  solution.
- As a result, the reported wrenches will depend on both the solver and the exact joint topology
  that was authored, as well as the degree of solver convergence.

LOX does not support this observable yet.

:class:`~newton.solvers.experimental.coupled.SolverCoupled` exposes a body
observable when every entry that owns bodies supports that kind. It allocates an
entry-local container for each sub-solver and gathers owned rows into parent
model order. Contact observables are not exposed by the coupled wrapper because
filtered entry contacts require an explicit contact-index remapping contract.

.. _solver_residual_observable:

Solver residuals
^^^^^^^^^^^^^^^^

``SOLVER_RESIDUAL`` exposes one ``float32`` value per world through
``observables.solver_residual``, shape ``(model.world_count + 1,)``. As in
:ref:`per-world reset masks <Per-world reset masks>`, entries
``[0, world_count)`` are local worlds and the final entry is global world
``-1``. It is a nonnegative measure of how far the most recent step's solve is from
convergence; smaller is better. Iterative solvers measure convergence
differently, so each solver defines the value below. Compare values within one
solver configuration, for example to monitor convergence across steps, flag
worlds for reset, or tune iteration budgets, but not across solvers.

.. code-block:: python

   solver = newton.solvers.SolverKamino(model)
   observables = solver.observables({solver.ObservableKind.SOLVER_RESIDUAL})
   solver.step(state_in, state_out, control, contacts, dt, observables=observables)
   unconverged = observables.solver_residual.numpy() > 1.0
   worst = observables.solver_residual.numpy().max()

The maximum over all entries is the residual of the whole model. Entries for
worlds a solver does not simulate stay zero.

A step that receives the container overwrites the array on the device without
host synchronization, including during graph replay. Other steps and
:meth:`~newton.solvers.SolverBase.reset` leave it unchanged.

:class:`~newton.solvers.SolverKamino` reports the largest terminal residual of
each world relative to its stopping tolerance, so the value is dimensionless
and at most one when the world satisfies every tolerance:

- PADMM: ``max(r_p / primal_tolerance, r_d / dual_tolerance)``.
  PADMM additionally requires more than one iteration before it reports
  ``converged``.
- SCC: ``max(r_p, r_d, r_c) / tolerance``, where ``r_d`` includes the bilateral
  residual ``r_b``. A failed APGD line search reports infinity.
- LOX: the largest tolerance-scaled residual of its last convergence check,
  including terms not reported in :attr:`~newton.solvers.SolverKamino.status`.
  Failed worlds report infinity. With ``fixed_iterations=True`` LOX skips the
  convergence check and does not support this observable.

With a zero PADMM or SCC tolerance, a zero residual reports zero and any other
residual infinity. Non-finite residuals in
:attr:`~newton.solvers.SolverKamino.status` report infinity. Kamino does not simulate global
dynamic entities, so the global entry stays zero.

The residual components (``r_p`` and ``r_d``, and ``r_c`` for SCC and LOX) and
the iteration counts remain available through :attr:`~newton.solvers.SolverKamino.status`.

For :class:`~newton.solvers.SolverMuJoCo`, the value of each world is

.. math::

   \frac{\lVert M\,a - f_{\mathrm{smooth}} - f_{\mathrm{constraint}} \rVert}{\operatorname{tr} M},

where :math:`a` is the acceleration returned by the constraint solve, :math:`f_{\mathrm{smooth}}` the
unconstrained generalized force, :math:`f_{\mathrm{constraint}}` the constraint force in generalized
coordinates and :math:`M` the joint-space mass matrix. This is the gradient of MuJoCo's constraint-solver
cost at :math:`a`, divided by the current trace of :math:`M` as MuJoCo Warp's termination test scales it. The value is a
mass-scaled gradient norm, not a dimensionless ratio: its units follow the model's coordinates, such as
m/s² for a purely translational DOF (where it reduces to :math:`\lvert m a - f \rvert / m`) and rad/s² for a
rotational one, and a model with both mixes them. It is absolute and is not divided by the solver tolerance. A
world without constraints reports zero up to floating-point rounding, which was about ``1e-7`` on MuJoCo Warp
for an articulated model and about ``1e-15`` on the C backend in the models tested, so test for values above a
small threshold rather than for exact zero.

It measures how well MuJoCo solved its own constraint optimization. It does not measure
interpenetration or physical plausibility. MuJoCo Warp computes in ``float32`` and raises the solver tolerance
to at least ``1e-6``. In the models tested, a converged solve there reported values between about ``1e-7`` and
``1e-3``, against about ``1e-12`` on the C backend (``use_mujoco_cpu=True``). These ranges depend on the model
and are observations, not convergence guarantees. Compare values with those a larger iteration budget or the C
backend reports for the same model, not with the requested tolerance, and calibrate any threshold on your own
model. A value far above those ranges, or a solve that uses its whole iteration limit, suggests an unconverged
solve. The value is evaluated from ``qfrc_smooth``, because MuJoCo Warp does not compute ``qacc_smooth`` when it
solves with a warm start. Implicitfast does not change the value; it is evaluated on the acceleration the
constraint solve returned, before integration.

Entries follow the Newton world each MuJoCo world simulates, as for the overflow observable. Worlds built with
:meth:`~newton.ModelBuilder.add_world`, :meth:`~newton.ModelBuilder.replicate`, or
:meth:`~newton.ModelBuilder.begin_world` report in their own entries. A single MuJoCo world whose bodies are all
global, such as a model built directly on a builder without any of those, reports in the final (global) entry and
leaves entry ``0`` zero, so read the maximum over all entries instead of indexing ``0``. The
observable requires the Euler or implicitfast integrator
and no ``enable_sleeping``: the step in which a tree falls asleep zeroes its acceleration after the solve, so the
value would be wrong for that step. It also requires ``noslip_iterations=0``: noslip rebuilds the acceleration from
the updated constraint forces, so the expression then measures force balance and not convergence of the solve. It is
unsupported in those configurations. Changing those options after allocating the observables makes the next step that requests the residual raise
:class:`ValueError` before it advances the simulation. The C
backend simulates a single world and evaluates the value on the host after each step.

For :class:`~newton.solvers.SolverVBD`, each particle or rigid body is one block
of the implicit Euler equations. A block's residual is

.. math::

   r(x) = \frac{M}{\Delta t^2}\,(x - x_{\mathrm{pred}}) - f(x),

where :math:`x_{\mathrm{pred}}` is the inertial prediction and :math:`f`
contains the remaining elastic, contact, joint, and attachment forces. For a
rigid body, :math:`r` stacks the force and torque residuals and :math:`M` is
its mass and rotational inertia. VBD reports, for each world, the largest
stationarity residual

.. math::

   r_i^{\mathsf{T}} H_{ii}^{-1} r_i

over its blocks :math:`i`, where :math:`H_{ii}` is the block's Hessian
(3x3 for particles, 6x6 for bodies). Inertia is included in both :math:`r_i` and
:math:`H_{ii}`. The value is the squared :math:`H^{-1}`-norm of the residual: zero
exactly when the block is stationary, and in energy units [J], which puts
translational and rotational residuals on one scale. It is twice the energy decrease
that a full local Newton step would predict. VBD has no convergence tolerance, so
the value is absolute.

Each block is sampled in the final sweep, just before its own update. It therefore
sees the current sweep's positions for blocks of earlier colors and the previous
sweep's positions for blocks of later colors, so the value trails the final iterate
by part of a sweep.

Constraints that use augmented-Lagrangian (AVBD) handling, such as hard joints,
contacts, and particle-body attachments, contribute both their penalty term
:math:`k\,C` and their multiplier term :math:`\lambda` to :math:`f`. The value
therefore measures stationarity of the current AVBD subproblem, whose multipliers
and penalties VBD updates during the step. A small value alone does not establish
that the constraints are satisfied; measure the constraint violation separately when
that matters.

Particles whose Hessian is nearly singular skip their update and do not
contribute; rigid bodies regularize their angular Hessian and always contribute.
Non-finite residuals or particle Hessians report infinity. Global particles and
bodies, including every entity of a model built without
:meth:`~newton.ModelBuilder.begin_world`, report in the final entry. With
``iterations=0`` the array is zero, and with
``integrate_with_external_rigid_solver=True`` only particles contribute. VBD also
records this value for every iteration; see :ref:`vbd_residual_history`.

.. _solver_iterations_observable:

Solver iterations
^^^^^^^^^^^^^^^^^

``SOLVER_ITERATIONS`` exposes one ``int32`` per world through
``observables.solver_iterations``, with the same shape, world mapping, and update
rules as :ref:`solver residuals <solver_residual_observable>`. It counts the
iterations of the solver's main loop in the most recent step. Each solver defines
an iteration, so compare counts only within one solver configuration.

:class:`~newton.solvers.SolverMuJoCo` reports MuJoCo's ``solver_niter``. A model
simulated as a single MuJoCo world reports in entry 0 when world 0 owns entities,
and in the final entry otherwise. The C backend writes the array from the host, so
graph replay does not update it, and it reports the largest per-island count
MuJoCo exposes.

.. _contact_force_observables:

Contact forces
--------------

``CONTACT_F`` exports one world-frame wrench per contact row through
``observables.contact_f``: the force on the body of the contact's first shape
exerted by the second, with its torque about that body's center of mass. Request
it with ``contacts=`` so the array is sized for that buffer, as in the example
above. If the solver owns a collision pipeline, ``contacts`` defaults to
``solver.contacts``, and ``step()`` takes ``contacts=None``.

A step may use any buffer accepted by
:meth:`~newton.solvers.SolverBase.validate_observables`, so allocate from the
largest buffer the container will be used with. Rows follow the step's buffer:
its contact counts give the valid rows, and the soft segment begins at its
``rigid_contact_max``. ``observables.contacts_for_kind(kind)`` reports the buffer
each contact-indexed array was last produced with (``observables.contacts`` for
``contact_f``).
:class:`~newton.sensors.SensorContact` and the viewer require that buffer, and
custom consumers should check it together with ``observables.model is model``.
Newly allocated forces are zero and can be read by a sensor or viewer before the
first step. Allocate observables and contacts before graph capture; neither
ordinary nor conditional graph execution needs deferred observable allocation.
Other solver scratch buffers may still need their usual warmup. Graph replays do
not update the buffer record; call ``validate_observables()`` with a replayed
graph's buffer before consuming its outputs.

.. _contact_row_layout:

Row layout
^^^^^^^^^^

Contact-indexed observables have one row per contact slot of the
:class:`~newton.Contacts` buffer, not per active contact. Three experimental row domains
describe the contact storage layouts:

* ``CONTACT_RIGID``: ``rigid_contact_max`` rigid-rigid slots.
* ``CONTACT_SOFT``: ``soft_contact_max`` soft-rigid slots. This does not include
  the separate soft self-contact storage.
* ``CONTACT``: the packed sum of both capacities, used by ``contact_f``. The soft
  segment begins at ``rigid_contact_max``, not at the live rigid contact count.

Capacity determines allocation, and live counts determine which slots can be read.
Only :ref:`SolverVBD <vbd_contact_forces>` and :ref:`SolverStyle3D <style3d-contact-forces>`
can report forces in the soft segment of ``contact_f``.
:class:`~newton.sensors.SensorContact` consumes only rigid-rigid forces, using
``rigid_contact_count`` and rigid shape endpoints.

These row domains are reserved for solver observables:
:meth:`ModelBuilder.add_custom_attribute <newton.ModelBuilder.add_custom_attribute>`
rejects them because builder finalization does not allocate contact rows.

Native contact detection
^^^^^^^^^^^^^^^^^^^^^^^^

With MuJoCo's internal collision detection, construct the solver first and size
the pipeline for the backend's export capacity:

.. code-block:: python

   solver = newton.solvers.SolverMuJoCo(model)
   pipeline = newton.CollisionPipeline(
       model, rigid_contact_max=solver.get_max_contact_count(), soft_contact_max=0
   )
   contacts = pipeline.contacts()
   observables = solver.observables(kinds={solver.ObservableKind.CONTACT_F}, contacts=contacts)
   solver.step(state_in, state_out, control, contacts, dt, observables=observables)

There is no ``pipeline.collide()`` call in this mode: the solver fills contact
geometry and forces. Both MuJoCo backends reject observable storage smaller
than their configured export capacity.
With ``use_mujoco_cpu=True``, ``nconmax`` bounds contact export, not simulation;
excess contacts are omitted with a warning.

Solver notes
^^^^^^^^^^^^

:class:`~newton.solvers.SolverSteel` reports only the linear part of each rigid
contact force; the torque part is zero. Contacts whose rows were dropped for capacity
report zero. Contacts of sleeping islands whose rows are skipped report the force from the
previous solver step on the same contacts buffer, when every step requests ``CONTACT_F``
and each collision pass matches to the preceding step's recorded contact set; otherwise they
report zero until their island wakes. See :ref:`steel_sleep_observable`.

Kamino exports contact points in the step's input body frames and world-frame
wrenches about the input centers of mass.
Use the input state when consuming those contacts, including ``solver.contacts``
of an owned collision pipeline. In-place callers must preserve the input poses separately if a
consumer needs to transform the contact points back to world coordinates.

.. _vbd_contact_forces:

VBD contact forces
^^^^^^^^^^^^^^^^^^

Like :ref:`SolverStyle3D <style3d-contact-forces>`, :class:`~newton.solvers.SolverVBD`
reports particle-shape contacts in the soft segment of ``contact_f``. VBD also
reports contacts between rigid shapes and soft edges or faces in this segment.
For each body-body or rigid-soft contact record it solves, VBD writes one wrench
to :attr:`~newton.solvers.SolverBase.Observables.contact_f`.

1. Create the :class:`~newton.CollisionPipeline` and its contacts, then request
   ``SolverBase.ObservableKind.CONTACT_F`` with ``solver.observables(contacts=contacts, kinds=...)``. This allocates the entire
   force array before stepping or graph capture; no contact attributes need to be requested.
2. Each frame, run collision detection and pass the container to ``solver.step(...,
   observables=observables)``. The step evaluates the wrenches directly into the array only
   when ``CONTACT_F`` is selected, without changing the simulation result. Omit ``observables``
   or pass a selection without ``CONTACT_F`` to skip reporting on earlier substeps.
3. Rows ``[0, rigid_contact_max)`` hold the body-body contacts (``i < rigid_contact_count``) when
   VBD integrates the rigid bodies: the force on body 0 by body 1 with its torque about body 0's
   center of mass, the convention shared by every solver writing ``contact_f``. The torque
   includes any torsional and rolling friction couple. With
   ``integrate_with_external_rigid_solver=True``, VBD's rigid rows are zero: request and consume
   the external solver's forces through its own observable container. Rows
   ``rigid_contact_max + i`` for ``i < soft_contact_count`` hold the rigid-soft records. Rows
   past either active count are zero.

Each soft row is expressed in world frame. Its first three entries are the force [N] exerted on
the contacted shape's body (``model.shape_body[contacts.soft_contact_shape[i]]``, ``-1`` for a
static shape) by the soft feature; its last three entries are the torque [N·m] of that force about
the body's center of mass, or about the world origin for a static shape. The force acts at the
shape-side contact point (``soft_contact_body_pos`` mapped to world space) when soft contact matching
is disabled. In that mode, negate the force to get the force on the soft contact point,
and distribute it to the record's particles with
``soft_contact_barycentric``. All values are the solver's own contact law evaluated once at the
final configuration of the step -- the forces the last iteration balanced -- not time-step
averages; records without penetration are zero.

For soft contacts this is the penalty law at the contact's mixed material stiffness, damping
on the normal gap rate while the contact point approaches the surface, and regularized Coulomb
friction on the step's slip, bounded by the elastic normal load. Body-body contacts use the
compliant ALM contact law with its multipliers. Both evaluations retain the step-start pose history used
by the iterations.

With ``CollisionPipeline(soft_contact_matching=True)``, VBD evaluates the soft rows at its
private :ref:`contact anchors <soft-contact-anchors>`, using their drift for friction. The reported
force and torque still give the wrench on the rigid body (or static shape), with the same world-frame
and center-of-mass convention. Use that torque directly: the fresh ``soft_contact_body_pos`` does not
describe its application point, and the fresh ``soft_contact_barycentric`` weights do not describe how
VBD distributed the reaction to particles. **Per-particle force reconstruction from these rows is
unsupported with soft contact matching enabled.** There is currently no public snapshot of the
evaluated anchor geometry; the solver may also relax the anchors after exporting the wrench. Keep soft
contact matching disabled when reconstructing particle forces or application points from
``Contacts``, as in the example below.

Soft self-contact forces are not exported. :class:`~newton.sensors.SensorContact` reads the
rigid-contact rows, so it reports VBD's body-body contacts, but it does not read the soft rows.
Pass the container as ``sensor.update(state_out, contacts, observables=observables)``.

.. testcode::

   import numpy as np
   import warp as wp
   import newton
   from newton.solvers import SolverBase

   builder = newton.ModelBuilder()
   builder.add_ground_plane()
   builder.add_particle(pos=wp.vec3(0.0, 0.0, 0.045), vel=wp.vec3(0.0), mass=1.0, radius=0.05)
   ball = builder.add_body(xform=wp.transform(wp.vec3(1.0, 0.0, 0.099), wp.quat_identity()))
   ball_shape = builder.add_shape_sphere(ball, radius=0.1)
   builder.color()
   model = builder.finalize()

   pipeline = newton.CollisionPipeline(model)
   contacts = pipeline.contacts()
   solver = newton.solvers.SolverVBD(model)
   observables = solver.observables(kinds={solver.ObservableKind.CONTACT_F}, contacts=contacts)
   state_in, state_out = model.state(), model.state()

   pipeline.collide(state_in, contacts)
   solver.step(state_in, state_out, None, contacts, dt=1.0 / 60.0, observables=observables)

   # Body-body rows: force on body 0 by body 1; flip the sign of rows where the ball is shape 1.
   n_rigid = int(contacts.rigid_contact_count.numpy()[0])
   rigid = observables.contact_f.numpy()[:n_rigid]
   shape0 = contacts.rigid_contact_shape0.numpy()[:n_rigid]
   sign = np.where(shape0 == ball_shape, 1.0, -1.0)
   force_on_ball = (sign[:, None] * rigid[:, :3]).sum(axis=0)  # [N], world frame

   # Soft rows follow the rigid rows.
   n_soft = int(contacts.soft_contact_count.numpy()[0])
   start = contacts.rigid_contact_max
   wrenches = observables.contact_f.numpy()[start : start + n_soft]
   force_on_shape = wrenches[:, :3]  # [N], on the ground (static shape), world frame
   torque = wrenches[:, 3:]  # [N·m], about the world origin for the static ground

   # Reaction on the soft side: negate and distribute by barycentric weights.
   corners = contacts.soft_contact_indices.numpy()[:n_soft]
   weights = contacts.soft_contact_barycentric.numpy()[:n_soft]
   particle_force = np.zeros((model.particle_count, 3))
   for row in range(n_soft):
       for corner, weight in zip(corners[row], weights[row]):
           if corner >= 0:
               particle_force[corner] -= weight * force_on_shape[row]

   print(n_rigid > 0, force_on_ball[2] > 0.0, n_soft, force_on_shape[0, 2] < 0.0, particle_force[0, 2] > 0.0)

.. testoutput::

   True True 1 True True

Solver-specific observables
---------------------------

A solver may expose additional kinds through ``solver.ObservableKind``. For
example, MuJoCo adds ``QFRC_ACTUATOR`` and returns a
``SolverMuJoCo.Observables`` container with a ``qfrc_actuator`` array:

.. code-block:: python

   solver = newton.solvers.SolverMuJoCo(model)
   observables = solver.observables(
       kinds={
           solver.ObservableKind.BODY_QDD,
           solver.ObservableKind.QFRC_ACTUATOR,
       }
   )

MuJoCo also exports ``QFRC_BIAS``, ``QFRC_CONSTRAINT``, and
``QFRC_FRICTIONLOSS`` on both backends. ``qfrc_frictionloss`` is the part of
``qfrc_constraint`` that comes from each DOF's own friction loss, so
``qfrc_constraint - qfrc_frictionloss`` is the constraint load on a DOF without
it. All three come from MuJoCo's last force evaluation of the step: the start of
the step, or the last stage with RK4. The solver writes observables only during :meth:`~newton.solvers.SolverBase.step`
and :meth:`~newton.solvers.SolverMuJoCo.reset` leaves them unchanged, so zero
them for reset worlds if a consumer reads them before the next step.

MuJoCo Warp also exports ``QACC_SMOOTH``, MuJoCo's pre-constraint joint
acceleration ``qacc_smooth`` [m/s² or rad/s²]: the acceleration from all
forces except constraints such as contacts, joint limits, and equalities. It is
expressed as the time derivative of :attr:`~newton.State.joint_qd` and
evaluated at the input state of the step. For hinge and slide DOFs this is
MuJoCo's value in Newton DOF order. DOFs of loop joints, which have no MuJoCo
DOF, and of kinematic bodies, whose motion the user prescribes, report zero.
Free and ball joints follow Newton's velocity convention rather than MuJoCo's:
the linear acceleration is that of the child's center of mass, and angular
accelerations are expressed in the joint's parent frame.

``QACC_SMOOTH`` is supported only when the solver is constructed with
``run_qacc_smooth=True``, because MuJoCo Warp otherwise skips computing
``qacc_smooth``. RK4 evaluates it at an intermediate stage, and sleeping
zeroes it for sleeping trees, so it is not supported with RK4 or
``enable_sleeping=True`` either. Stepping without the joint state in
``state_in_flags`` raises :class:`ValueError` when it is requested.

The constants are strings, so literal names work too:

.. code-block:: python

   observables = solver.observables(kinds={"body_qdd", "qfrc_actuator"})

Pass a collection even for one kind, such as ``{"body_qdd"}``. Bare strings and
unknown names are rejected. ``ObservableKind`` is not iterable; query
``solver.supported_observables`` for the names accepted by the configured backend.
An inherited name does not imply support for that observable.

.. _vbd_residual_history:

VBD residual history
^^^^^^^^^^^^^^^^^^^^

:class:`~newton.solvers.SolverVBD` exposes
:attr:`~newton.solvers.SolverVBD.ObservableKind.SOLVER_RESIDUAL_HISTORY` through
``observables.solver_residual_history``, a ``float32`` array with shape
``(solver.iterations, model.world_count + 1)``. Row ``k`` holds the
:ref:`stationarity residual <solver_residual_observable>` of each world sampled
during iteration ``k``, so ``history[:, w]`` is world ``w``'s convergence curve and
the last row equals ``SOLVER_RESIDUAL``:

.. code-block:: python

   solver = newton.solvers.SolverVBD(model, iterations=10)
   observables = solver.observables({solver.ObservableKind.SOLVER_RESIDUAL_HISTORY})
   solver.step(state_in, state_out, control, contacts, dt, observables=observables)
   history = observables.solver_residual_history.numpy()  # (10, world_count + 1)

Each row measures the subproblem of its own iteration. VBD updates AVBD
multipliers and penalties during the step and may rerun collision detection
between iterations, so the curve need not decrease monotonically.

A step that receives the container overwrites every row, including during graph
replay. Allocate the container after setting ``solver.iterations``; a step raises
``ValueError`` if the row count no longer matches. Recording every iteration adds
one atomic maximum per particle and body per iteration.

.. _steel_sleep_observable:

Steel sleep flags
^^^^^^^^^^^^^^^^^

With ``enable_sleeping=True``, :class:`~newton.solvers.SolverSteel` exposes
:attr:`~newton.solvers.SolverSteel.ObservableKind.BODY_AWAKE` through
``observables.body_awake``, a ``bool`` array with shape ``(model.body_count,)``.
A step that receives the container overwrites it with ``True`` for awake bodies and
``False`` for sleeping ones as of the end of that step, also during graph replay;
other steps leave it unchanged. A new container holds the solver's current flags.
:meth:`~newton.solvers.SolverSteel.reset` and
:meth:`~newton.solvers.SolverSteel.notify_model_changed` wake islands according to
the sleeping rules but do not write existing containers; the next step that
receives one reports the result. Bodies of articulations with no responding
degrees of freedom, such as a body welded to the world, always read ``True``.
Without sleeping the kind is unsupported and requesting it raises.

With ``sleep_skip_constraints=True`` (the default), a sleeping island gets no contact
rows. In :attr:`~newton.solvers.SolverBase.Observables.contact_f`, each of its contacts
reports the force it reported on the previous solver step, so a resting body keeps its
last solved support force while it sleeps. The force carries from one solver step to the
next when all of these hold:

- both steps request ``CONTACT_F`` and receive the same :class:`~newton.Contacts` buffer;
- the contact set is the one the previous step recorded, or comes from a single collision
  pass whose :attr:`~newton.Contacts.rigid_contact_match_index` refers to that set
  (:attr:`~newton.Contacts.rigid_contact_match_generation` equals the recorded generation),
  which needs a :class:`~newton.CollisionPipeline` created with
  ``contact_matching="latest"`` (or ``"sticky"``).

Each step records the forces it reports, carried ones included, so a sleeping contact
keeps its force across any number of consecutive steps.

A step that does not request ``CONTACT_F``, a second collision pass between two solver
steps, a collision pass without matching, or a different contacts buffer breaks the
chain, even when match indices are valid: these contacts then report zero until their
island wakes, and a later sleep carries the newly solved force. With
``sleep_skip_constraints=False`` the rows of sleeping islands are solved and their forces
are reported directly, with or without matching.

.. _mujoco_overflow_observable:

MuJoCo overflow diagnostics
^^^^^^^^^^^^^^^^^^^^^^^^^^^

:class:`~newton.solvers.SolverMuJoCo` exposes
:attr:`~newton.solvers.SolverMuJoCo.ObservableKind.OVERFLOW` through
``observables.overflow``, an ``int32`` array with shape ``(model.world_count + 1,)``.
Entries follow the Newton world whose options each MuJoCo world uses. A single
MuJoCo world reports in entry ``0`` when world ``0`` owns bodies or flex particles,
also if it simulates global entities too, and otherwise in the final entry for global world
``-1``, as in models built without :meth:`~newton.ModelBuilder.begin_world`.
Separate MuJoCo worlds leave the final entry zero.
It reports capacity overflow after a step without synchronizing the device in
the solver. Requesting it requires ``use_mujoco_cpu=False``.

Use :class:`~newton.solvers.SolverMuJoCo.OverflowBits` to interpret Newton's
flags, and ``mujoco_warp.OverflowType`` for MuJoCo Warp's flags. For example,
this scene deliberately allocates fewer solver contacts than Newton generates:

.. code-block:: python

   import mujoco_warp
   import newton
   import warp as wp
   from newton.solvers import SolverMuJoCo

   builder = newton.ModelBuilder()
   builder.add_ground_plane()
   for i in range(4):
       body = builder.add_body(xform=wp.transform((i * 0.2, 0.0, 0.04), wp.quat_identity()))
       builder.add_shape_sphere(body, radius=0.05)
   model = builder.finalize()

   solver = SolverMuJoCo(model, use_mujoco_contacts=False, nconmax=1)
   pipeline = newton.CollisionPipeline(model)
   contacts = pipeline.contacts()
   state_in, state_out = model.state(), model.state()
   newton.eval_fk(model, model.joint_q, model.joint_qd, state_in)
   observables = solver.observables(kinds={solver.ObservableKind.OVERFLOW})

   pipeline.collide(state_in, contacts)
   solver.step(state_in, state_out, model.control(), contacts, 1.0 / 60.0, observables=observables)
   overflow = observables.overflow.numpy()

   if (overflow & SolverMuJoCo.OverflowBits.CONTACT_PIPELINE).any():
       print("Newton contact pipeline capacity exceeded")
   if (overflow & SolverMuJoCo.OverflowBits.SOLVER_NCONMAX).any():
       print("MuJoCo Warp solver contact capacity exceeded")
   if (overflow & mujoco_warp.OverflowType.NEFC).any():
       print("MuJoCo Warp constraint capacity exceeded")

The bit layout is:

.. list-table::
   :header-rows: 1
   :widths: 12 38 50

   * - Bits
     - Public flags
     - Meaning
   * - 0-15
     - ``mujoco_warp.OverflowType``
     - MuJoCo Warp diagnostics, including ``NEFC``, ``NJMAX_NNZ``, collision
       overflow, and solver iteration limits.
   * - 16
     - :attr:`~newton.solvers.SolverMuJoCo.OverflowBits.CONTACT_PIPELINE`
     - Newton generated more rigid contacts than ``contacts.rigid_contact_max``.
   * - 17
     - :attr:`~newton.solvers.SolverMuJoCo.OverflowBits.SOLVER_NCONMAX`
     - Newton contacts exceeded the solver's shared ``naconmax`` capacity.
       When the solver packs eligible rows, expired thin-wall recovery
       contacts do not count toward this limit.

The Newton flags describe shared contact buffers and are repeated in every
world's mask when the global count exceeds capacity. They do not identify which
world lost contacts. MuJoCo Warp's flags retain their backend-provided world
assignment. When MuJoCo Warp performs its own collision detection
(``use_mujoco_contacts=True``), the Newton flags are suppressed and ``contacts``
may be ``None``.

Allocate the container before CUDA graph capture and pass it to each step that
should update the diagnostic. The mask reflects that step only, including after
graph replay; omitted or unselected observables remain unchanged. Reading
``.numpy()`` synchronizes with the device, so inspect the result outside capture.

Newton checks every declared ``mujoco_warp.OverflowType`` member when importing
the backend and raises ``RuntimeError`` if any flag uses bits above 15. This
prevents future upstream flags from silently colliding with Newton's flags,
even if the upstream ``ALL`` mask omits a member.

The observable reports runtime diagnostics; ``strict_capacity=True`` instead
compares the two buffer capacities before conversion. A capacity mismatch can occur
without actual overflow, and no Python warning or exception is automatically
raised for a nonzero runtime mask.

Sensors
-------

Solver-dependent sensors expose a composable ``solver_observable_kinds`` set. A
caller can union the requirements of multiple consumers, allocate one
container, and pass it through the step:

.. code-block:: python

   imu = newton.sensors.SensorIMU(model, sites="imu_*")
   contact_sensor = newton.sensors.SensorContact(model, sensing_shapes="foot_*")

   kinds = imu.solver_observable_kinds | contact_sensor.solver_observable_kinds
   # Use contacts from a pipeline configured with a compatible capacity.
   observables = solver.observables(kinds=kinds, contacts=contacts)

   solver.step(state_in, state_out, control, contacts, dt, observables=observables)
   imu.update(state_out, observables=observables)
   contact_sensor.update(state_in, contacts, observables=observables)

The viewer follows the same pattern—pass ``observables`` to
:meth:`~newton.viewer.ViewerBase.log_contacts` for contact rendering and
inspection, or to :meth:`~newton.viewer.ViewerBase.log_observables` to expose
requested observables in the inspection workspace without logging contacts:

.. code-block:: python

   viewer.log_contacts(contacts, state_in, observables=observables)
   # Or, when not logging contacts:
   viewer.log_observables(observables)

Selection
---------

:class:`~newton.selection.ArticulationView` reads frequencies from a
``SolverBase.Observables`` source rather than requiring field registration on the
model. Standard and custom fields using supported static layouts, such as
``BODY`` and ``JOINT_DOF``, can therefore be selected directly:

.. code-block:: python

   view = newton.selection.ArticulationView(model, "robot_*")
   accelerations = view.get_attribute("body_qdd", observables)

The container must belong to the same model and the field must be allocated.
Custom string frequencies still need the model's articulation-ownership
metadata. Raw contact rows do not have stable, unique articulation ownership:
their order changes during collision detection and their endpoints can belong
to different articulations. The view rejects contact frequencies. Filter using
contact endpoints or reduce forces to a ``BODY``-frequency field before using
an articulation view; automatic contact filtering and reduction are not provided.

Substep scheduling
------------------

Allocate the union of needed observables once, then use
:meth:`~newton.solvers.SolverBase.Observables.select` to create reusable subsets.
Each subset has the same concrete container type and shares the selected array
objects, including gradients, with the original container. Omitted fields are
``None`` in the subset, while the original container and its arrays are unchanged.
The subset's read-only ``kinds`` and ``is_requested(kind)`` describe only its
selected fields. No observable arrays are allocated or copied by ``select()``.

For example, an IMU may need acceleration every substep, while a contact sensor
only needs the final substep's forces. After configuring the solver, collision
pipeline, and sensors as above:

.. code-block:: python

   kinds = imu.solver_observable_kinds | contact_sensor.solver_observable_kinds
   observables = solver.observables(kinds=kinds, contacts=contacts)
   every_substep = observables.select(imu.solver_observable_kinds)
   substep_dt = frame_dt / num_substeps

   for substep in range(num_substeps):
       is_last = substep == num_substeps - 1
       requested = observables if is_last else every_substep
       # Run the usual collision update here if using external collision detection.
       solver.step(state_in, state_out, control, contacts, substep_dt, observables=requested)
       state_in, state_out = state_out, state_in
       imu.update(state_in, observables=every_substep)

   contact_sensor.update(state_in, contacts, observables=observables)

If all fields are needed only at the end, pass ``observables=None`` on earlier
substeps. ``observables.select(set())`` also requests no diagnostics.
Selecting a field absent from the source raises :class:`ValueError`; selecting
an existing subset can only narrow it. Select from the original container to
create a different combination. Do not temporarily replace fields with ``None``.

Contact-indexed subsets share their contact-buffer record with their source
and siblings. A body-only or empty subset has ``contacts=None`` even when the
original container includes contact fields.

Create selections before graph capture and reuse them. A fixed Python substep
schedule is captured with the graph; changing a Python selection afterward does
not change an existing graph. Device-driven choices require graph control flow
with the desired selections captured in its branches.

Skipped arrays retain their previous values. ``is_requested()`` does not mean
those values were updated, and mixed-rate containers do not represent a single
time snapshot. Consume sensors only after their required fields have been
produced, before reusing the corresponding state or contact geometry. Last-substep
forces are not frame-averaged forces; averaging or integration requires sampling
the relevant substeps. Contact rows may change between collision updates.

Selection controls observable writes and optional diagnostic work, not calculations
needed by the dynamics or other requested fields.

Adding solver observables
-------------------------

Solver developers extend :class:`~newton.solvers.SolverBase.ObservableKind` with
string constants and :class:`~newton.solvers.SolverBase.Observables` with array
fields. Declare the kinds the solver computes in ``SUPPORTED_OBSERVABLES``;
``solver.supported_observables`` reports the effective instance capabilities.

.. code-block:: python

   from dataclasses import dataclass

   import warp as wp

   class CustomSolver(newton.solvers.SolverBase):
       class ObservableKind(newton.solvers.SolverBase.ObservableKind):
           CONTACT_PRESSURE = "contact_pressure"

       @dataclass(eq=False)
       class Observables(newton.solvers.SolverBase.Observables):
           contact_pressure: "wp.array[float] | None" = newton.solvers.SolverBase.Observables.field(
               dtype=float,
               frequency=newton.Model.AttributeFrequency.CONTACT_RIGID,
           )
           """Rigid contact pressure [Pa], shape (rigid_contact_max,)."""

       SUPPORTED_OBSERVABLES = frozenset({ObservableKind.CONTACT_PRESSURE})

The field name supplies its kind, so the string is declared only once. Pass
``kind="another_name"`` to
:meth:`SolverBase.Observables.field() <newton.solvers.SolverBase.Observables.field>`
when the public kind differs from the field name, for example a qualified name
such as ``"thermal:temperature"``. Each field also declares its Warp dtype and
row frequency: the indexing domain, not how often it is updated. Contact-indexed
fields use one of the :ref:`contact row domains <contact_row_layout>`.

``ObservableKind`` subclasses inherit standard and custom constants without
modifying their parents. Class definition rejects empty or non-string public
attributes, changes to inherited values, and duplicate strings under different
names, including conflicts across multiple parents. Redeclaring the same name
and value is allowed; private attributes starting with ``_`` are ignored.

The factory instantiates ``self.Observables()``. Solvers inherit the base
container unless they extend it; a solver adding fields must derive its nested
class from its parent's ``Observables`` and use ``@dataclass(eq=False)``.
The dataclass defaults declared arrays to ``None`` and excludes them from
constructor arguments. ``eq=False`` preserves identity and hashing for
articulation-view caches.

``solver.observables(kinds=...)`` allocates requested arrays in declaration order on the
model's device, using the requested gradient setting. Derived containers inherit
fields and may redeclare a field's dtype or frequency without changing their
parents or siblings. Missing declarations, duplicate kinds, and missing
dataclass decorators are rejected before allocation.

Contact dependencies follow the field's frequency. Any requested contact frequency,
including custom fields requested without ``CONTACT_F``, is sized from
``contacts=`` or the solver-owned pipeline. Body- and joint-indexed fields do not
require a collision pipeline or contact storage.

In ``step()``, call :meth:`~newton.solvers.SolverBase.validate_observables` before
launching work or modifying outputs. It checks the container and the step's
contacts and records those contacts for the requested fields. Compute diagnostics
only when requested:

.. code-block:: python

   self.validate_observables(observables, contacts)
   # Advance the simulation, then compute the requested diagnostic.
   if observables is not None and observables.is_requested(self.ObservableKind.CONTACT_PRESSURE):
       wp.launch(
           compute_contact_pressure,
           dim=contacts.rigid_contact_max,
           inputs=[contacts.rigid_contact_count],
           outputs=[observables.contact_pressure],
           device=self.model.device,
       )

Here ``compute_contact_pressure`` is a solver-specific kernel.
:meth:`~newton.solvers.SolverBase.Observables.is_requested` tests the request,
including for zero-length arrays; it does not indicate freshness.

Customizing the factory and selection
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Most custom fields need only their declarations. For additional initialization,
override ``observables(kinds, *, contacts=None, requires_grad=None)`` and delegate
to ``super().observables(kinds, contacts=contacts, requires_grad=requires_grad)``.
Preserve this signature. Perform backend preflight checks before delegating and finish auxiliary
allocation before returning the container. All factory allocations must finish
before graph capture; neither ``step()`` nor ``select()`` calls the factory.

Simple derived containers inherit ``select()`` unchanged. Containers with nested
observable containers must override it, call ``super()``, and select their
children in the returned object. See
:class:`~newton.solvers.experimental.coupled.SolverCoupled` for an example.
Other custom metadata is shallow-copied.

Field declarations describe runtime diagnostics and do not introduce
USD-authorable model attributes.
