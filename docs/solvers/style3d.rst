.. SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
.. SPDX-License-Identifier: CC-BY-4.0

Style3D
========

:class:`~newton.solvers.SolverStyle3D` solves cloth with projective dynamics
and rigid bodies with affine body dynamics. Cloth and rigid bodies can
share one implicit solve, including two-way particle-shape contact response.
The solver runs on CPU and CUDA and supports articulated rigid bodies.
Edge or triangle soft contacts are not supported.

Selecting dynamics
------------------

Choose which parts of the model to advance when constructing the solver:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - ``SolverStyle3D.Dynamics``
     - Behavior
   * - ``DEFORMABLE`` (default)
     - Advance deformable particles, including cloth. Rigid bodies are
       prescribed colliders and receive no contact response from this solve.
   * - ``AFFINE_BODY``
     - Advance rigid bodies, including joints and rigid-rigid contacts.
   * - ``ALL``
     - Advance particles and affine bodies together, including two-way
       particle-rigid contact response.
   * - ``NONE``
     - Advance neither particles nor bodies.

The solver allocates buffers for the selected dynamics at construction.
To change the read-only ``solver.dynamics`` selection, construct a new solver.
All modes reject models with active :attr:`~newton.ParticleFlags.KINEMATIC`
particles, including ``AFFINE_BODY``.

For cloth, call :meth:`~newton.solvers.SolverStyle3D.register_custom_attributes`
before adding cloth to the builder with
:func:`~newton.solvers.style3d.add_cloth_grid` or
:func:`~newton.solvers.style3d.add_cloth_mesh`. Rigid-only models do not require
Style3D custom attributes.

For example, create a falling rigid sphere and advance one substep:

.. code-block:: python

   import newton
   import warp as wp
   from newton.solvers import SolverStyle3D

   builder = newton.ModelBuilder()
   body = builder.add_body(xform=wp.transform((0.0, 0.0, 1.0), wp.quat_identity()))
   builder.add_shape_sphere(body, radius=0.1)
   builder.add_ground_plane()
   model = builder.finalize()

   solver = SolverStyle3D(
       model,
       config=SolverStyle3D.Config(iterations=10, linear_iterations=10),
       dynamics=SolverStyle3D.Dynamics.AFFINE_BODY,
   )
   state_in, state_out = model.state(), model.state()
   control = model.control()
   collision = newton.CollisionPipeline(model)
   contacts = collision.contacts()

   state_in.clear_forces()
   collision.collide(state_in, contacts)
   solver.step(state_in, state_out, control, contacts, 1.0 / 120.0)

For a model containing both Style3D cloth and rigid bodies, select
``dynamics=SolverStyle3D.Dynamics.ALL``. Generate contacts before each substep
and swap the input and output states after stepping.

For ``Dynamics.ALL``, increase ``Config.linear_iterations`` as needed for
coupled particle-rigid contacts. The default 10 PCG iterations may be
insufficient during impacts and can cause artificial momentum gain. Check
convergence for the scene by increasing this count until the contact response
stabilizes.

Bodies with positive mass and :attr:`~newton.BodyFlags.DYNAMIC` are advanced.
With ``Dynamics.AFFINE_BODY`` or ``Dynamics.ALL``, kinematic body poses and
velocities are copied unchanged from ``state_in`` to ``state_out``, including
zero-mass kinematic bodies. Other zero-mass body outputs remain caller-owned.
``Dynamics.DEFORMABLE`` and ``Dynamics.NONE`` leave all body outputs untouched.
Changes to model particle and body flags are read at the start of each step.

.. _style3d-joints:

Joint constraints
-----------------

Use ``Dynamics.AFFINE_BODY`` for articulated rigid bodies or ``Dynamics.ALL``
to couple them to cloth. Initialize body poses and velocities with
:func:`~newton.eval_fk` when the initial state is specified in joint
coordinates. The solver advances ``body_q`` and ``body_qd``. Call
:func:`~newton.eval_ik` before reading generalized coordinates for a
controller or diagnostic.

- FIXED joints and D6 joints with no free axes weld two bodies together.
  Enabled welds to the world fix dynamic descendants along the weld chain.
  A kinematic body stops this propagation. Its prescribed motion drives
  downstream welds, so their children can move relative to the world.
- BALL joints keep their anchors coincident. REVOLUTE joints additionally
  align their axes while allowing rotation about the hinge.
- PRISMATIC joints allow translation along their axis. D6 joints support up
  to three linear and three angular axes and constrain locked directions
  independently.
- DISTANCE joints bound the separation of two anchors. A negative minimum
  or maximum disables that end of the interval.
- FREE joints add no constraints. The affine solver rejects models with
  ROD joints at construction.

The structural constraints and limits use ``Config.joint_stiffness_ratio``
and the augmented Lagrangian settings below. Per-axis ``joint_limit_ke``
and ``joint_limit_kd`` do not set the penalty. Each step reads the current
joint frames, axes, travel limits, and enabled flags. In-place changes to
these arrays also take effect when replaying a captured CUDA graph.

Joint drives
------------

With affine body dynamics enabled, PRISMATIC, REVOLUTE, and D6 joints support
all :class:`~newton.JointTargetMode` values, independently for each DOF:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Mode
     - Target feedback effort
   * - ``NONE``
     - Zero; structural constraints and limits remain active.
   * - ``POSITION``
     - :math:`k_p(q_t-q)-k_d\dot q`.
   * - ``VELOCITY``
     - :math:`k_d(\dot q_t-\dot q)`.
   * - ``POSITION_VELOCITY``
     - :math:`k_p(q_t-q)+k_d(\dot q_t-\dot q)`.
   * - ``EFFORT``
     - Zero feedback; supply generalized effort through ``control.joint_f``.

``model.joint_target_ke`` sets the proportional gain :math:`k_p`, measured
in N/m for linear axes and N·m/rad for angular axes.
``model.joint_target_kd`` sets the derivative gain :math:`k_d`, measured
in N·s/m for linear axes and N·m·s/rad for angular axes.
Both gains are independent of ``Config.joint_stiffness_ratio``, which scales
structural and limit penalties.

Position targets are clamped to the DOF's limits. ``model.joint_effort_limit``
clips the total target feedback effort symmetrically. ``control.joint_f`` is
added independently in every mode, including ``NONE`` and ``EFFORT``; this
externally supplied effort is not clipped again. Separate actuator models
must write their output to ``joint_f``; the solver does not consume ``joint_act``.

Pass targets through ``control.joint_target_q`` and ``control.joint_target_qd``.
When no control is supplied, or an individual control array is ``None``, the
corresponding model array supplies the default. Modes, gains, effort limits,
and control array contents are read each step, including CUDA graph replay.

``model.joint_armature`` adds generalized inertia to PRISMATIC, REVOLUTE, and
D6 coordinates. Its implicit predictor projects the input body velocities
onto the joint coordinates using the input poses. You can advance successive
steps without calling ``newton.eval_ik()`` for armature. Call it when a
controller or other consumer needs updated joint positions and velocities.
Armature is independent of motor effort limits and ``Config.joint_stiffness_ratio``.

Drives are evaluated in each nonlinear iteration. Velocity is the change in
joint coordinate from the input pose divided by ``dt``. Its implicit tangent
includes :math:`k_d/dt`. Saturated feedback uses the touching quadratic upper
bound of its Huber potential: the solve curvature is
:math:`(k_p+k_d/dt)\min(1, f_{max}/|f_{raw}|)`, while the force remains clipped.
This avoids full Newton steps alternating between opposite saturation branches
on low-inertia bodies. It is a majorizer, not the zero second derivative of the
saturated branch. Each driven axis shares one rank-one tangent with its active
limit. The tangent constrains only that coordinate, preserving the other free
directions.

Angular position coordinates use the same principal-angle convention as
joint limits; cumulative multi-turn position targets are not supported.
Angular velocity increments are wrapped across the :math:`\pm\pi` branch.
As with angular limits, the tangent freezes the current geometric Jacobian
during PCG. BALL and FREE joint drives are not implemented.

.. _style3d-externally-driven-bodies:

Externally driven bodies
------------------------

With ``Dynamics.AFFINE_BODY`` or ``Dynamics.ALL``, a
:attr:`~newton.BodyFlags.KINEMATIC` body participates in contact prediction
regardless of mass. Its input pose and velocity pass through unchanged to
``state_out``; the solver does not advance its output pose from its velocity.
The external driver supplies the prescribed pose and velocity in ``state_in``
before each step, after any state-buffer swap.

For consistent contact prediction, the supplied velocity must make the predictor
reproduce the body's externally prescribed end-of-substep pose, within
numerical precision. This requirement applies to both translation and
rotation, using the same ``dt`` as :meth:`~newton.solvers.SolverStyle3D.step`.

The kinematic predictor uses only ``state_in.body_q`` and ``state_in.body_qd``.
It ignores gravity, applied forces and torques, and gyroscopic acceleration.
For input COM linear velocity :math:`v`, its predicted center of mass is

.. math::

   \hat c = c + v\,dt.

Rotation uses the input world-space angular velocity :math:`\omega` in a
normalized Euler quaternion update, without angular damping:

.. math::

   \hat q = \mathrm{normalize}\left(q + \frac{dt}{2}\,(\omega, 0)\,q\right).

The input velocities must match these integration rules when representing a
prescribed trajectory; they must not compensate for gravity or applied forces.
Dynamic bodies retain semi-implicit rigid-body prediction with gravity, forces,
torques, and the gyroscopic term.

Contacts use this predicted pose to compute separation, damping, and friction
against the externally driven body. This prediction is internal to the contact
solve; it does not replace the prescribed input pose copied to ``state_out``.
A mismatch between the prediction and the externally driven trajectory makes
the contact response inconsistent with the body's actual motion. Zero-mass bodies
without :attr:`~newton.BodyFlags.KINEMATIC` use their input pose as a fixed
contact boundary for the substep.

Affine rigidity
---------------

Each body uses its world-space center of mass and three affine basis vectors
as internal coordinates. The affine mass matrix uses the body mass and the
COM mass second moment :math:`S`, related to the COM inertia tensor :math:`I`
by

.. math::

   S = \tfrac{1}{2}\mathrm{tr}(I) I_3 - I,
   \qquad \mathrm{tr}(I) = 2\,\mathrm{tr}(S),

where :math:`I_3` is the identity matrix. Rigid poses and velocities are
reconstructed after the solve.

For each dynamic body, Style3D keeps the solved affine coordinates when
the input pose and velocity exactly match its last output. Editing either
value rebuilds that body's coordinates from the input pose. Forces and
torques still affect the prediction on every step. When restoring a state,
call :meth:`~newton.solvers.SolverStyle3D.reset` to discard affine history
for the selected worlds, even if the restored values match the last output.

The affine matrix :math:`A` is kept close to a proper rotation by the penalty

.. math::

   E(A) = \frac{k}{2}\min_{R\in SO(3)}\lVert A-R\rVert_F^2,
   \qquad
   k = r\frac{\mathrm{tr}(S)}{3\,dt^2}
     = r\frac{\mathrm{tr}(I)}{6\,dt^2}.

Here :math:`r` is ``Config.affine_rigidity_ratio``, a dimensionless ratio
relative to the mean directional inertia. Its default is ``100``; zero
disables the user penalty (the AL term remains active when enabled). :math:`dt`
is the solver substep duration in seconds,
the tensors have units of :math:`\mathrm{kg}\,\mathrm{m}^2`, and :math:`k`
has units of joules.
Increasing the ratio resists affine deformation more strongly, but does not
increase contact stiffness. Finite nonlinear iterations still leave a residual.
The solve uses a positive-semidefinite normal-space tangent that is exact at
a rotation and approximate away from SO(3).

Augmented Lagrangian
--------------------

Affine SO(3) rigidity and hard joint rows use augmented-Lagrangian (AL)
updates by default. Set ``Config.augmented_lagrangian_rho_scale`` to zero to
disable AL and use the penalty-only path.
``Config.affine_rigidity_ratio`` and ``Config.joint_stiffness_ratio`` remain the
only user-facing penalty controls. The solver derives each row's AL metric
``rho`` from its effective mass or inertia and timestep, then scales it by
``Config.augmented_lagrangian_rho_scale``. The scale defaults to ``10`` and must
be finite and nonnegative. A zero scale disables both augmented curvature and
multiplier updates. A positive scale adds augmented curvature even when the
corresponding stiffness ratio is zero. Between nonlinear iterations, structural
rows use the update ``lambda <- lambda + rho * C``.

Each lower and upper coordinate limit uses a signed gap that is positive
outside the allowed interval. Its reaction is ``max(0, lambda + rho * gap)``.
The solver uses this projection to update the multiplier and adds AL
curvature only while the reaction is positive. A newly crossed bound first
participates in the next solve. Its multiplier then uses the gap after
that solve. The base penalty depends on the gap alone. Motor drives and
armature remain independent.

For thin bodies with a singular COM second moment, the joint penalty and
AL terms use the mean second moment :math:`\mathrm{tr}(I)/6` along null
directions. This keeps off-plane markers active without changing the body's
inertia.

For a REVOLUTE joint, the anchor constraint uses the effective point mass.
A separate direction constraint aligns the hinge axes while leaving twist
free. For each dynamic body, the solver uses the mean COM inertia about
the two directions perpendicular to the body-local unit hinge axis :math:`a`,

.. math::

   I_\perp = \tfrac{1}{2}(\mathrm{tr}(I) - a^\mathsf{T} I a),
   \qquad I_\mathrm{eff} = \left(\sum_i 1/I_{\perp,i}\right)^{-1}.

Fixed and kinematic bodies contribute zero inverse inertia. Both the
penalty and the AL term for axis alignment use :math:`I_\mathrm{eff}/dt^2`
as their stiffness scale, independent of the anchor offsets.

The solver clears multipliers at the start of each timestep. The first
nonlinear iteration therefore uses the penalty term with zero multipliers;
each later iteration uses the multiplier updated after the preceding solve.
There is no separate AL iteration count: ``Config.iterations`` is the total
number of nonlinear iterations and ``Config.linear_iterations`` controls the
iterations in each PCG solve.
Edit ``solver.config`` between steps to change these settings.
Captured CUDA graphs must be recaptured after configuration changes.

Contact parameters
------------------

With affine body dynamics enabled, contacts use a normal penalty,
closing-only damping, and Coulomb-limited viscous friction:

- Rigid-rigid contacts use the shapes' ``ke``, ``kd``, and ``kf`` values,
  combined by arithmetic mean, and ``mu`` combined by geometric mean.
  Positive per-contact stiffness and damping overrides take precedence;
  a positive per-contact friction value scales the combined coefficient.
- Particle-rigid contacts use :attr:`~newton.Model.soft_contact_ke`,
  :attr:`~newton.Model.soft_contact_kd`, and
  :attr:`~newton.Model.soft_contact_kf`. The Coulomb coefficient is the
  geometric mean of :attr:`~newton.Model.soft_contact_mu` and the shape's
  ``mu``.

The contact candidates and normals supplied through :class:`~newton.Contacts`
remain fixed within each solver step. The solver reevaluates contact forces
every nonlinear iteration and holds the contact tangent fixed during PCG.
For rigid contacts at the Coulomb limit, a second PCG solve corrects the
linear residual for the dependence of friction on normal load. The solver
accepts the correction when it reduces the preconditioned residual norm.
Finite contact stiffness permits penetration. Tune the contact material
separately from ``affine_rigidity_ratio``.

.. _style3d-contact-forces:

Contact force observables
-------------------------

Request ``CONTACT_F`` to export contact wrenches into the standard
:doc:`solver observables </concepts/solver_observables>` container:

.. code-block:: python

   observables = solver.observables({solver.ObservableKind.CONTACT_F}, contacts=contacts)
   collision.collide(state_in, contacts)
   solver.step(state_in, state_out, control, contacts, 1.0 / 120.0, observables=observables)
   contact_f = observables.contact_f

Each row contains world-frame force [N] followed by torque [N·m]. Rigid rows
``[0, contacts.rigid_contact_max)`` report the force on body 0 by body 1 and
its torque about body 0's center of mass. Soft rows start at
``contacts.rigid_contact_max`` and report the force on the contacted shape's
body by the particle, with torque about that body's center of mass. For a
world-attached shape the torque reference is the world origin.

``Dynamics.AFFINE_BODY`` exports rigid rows, ``Dynamics.DEFORMABLE`` exports
soft rows, and ``Dynamics.ALL`` exports both. In deformable-only mode the
reported reaction is not applied to the prescribed body. ``Dynamics.NONE``,
empty solves, unsolved segments, and inactive contact slots report zero.
Only particle-shape soft contacts are supported; cloth self-contact forces
are not exported. :class:`~newton.sensors.SensorContact` consumes only rigid
rows, so read the soft segment directly for cloth contact loads.

Forces are evaluated once at the final internal configuration, using the
same force law, material mixing, prescribed motion, and step-start history
as the solve. They are not time-step averages or sums over nonlinear
iterations. With affine bodies enabled, this configuration precedes the
projection to rigid poses.

For rigid-rigid contacts, Style3D computes torque using the skeleton point
for the normal force and the offset surface point for friction. For
particle-shape contacts, both forces act at the same shape-side contact point.

Dynamic-body torques refer to the final COM. Prescribed-body torques refer
to the input COM, even when their contact positions use predicted motion.
In deformable-only mode the reference follows the prescribed body pose used
by the contact solve.
Thus positions reconstructed by a sensor or viewer from rigid poses may differ
from the internal affine or predicted contact positions.

Export does not change the simulation or its contact caches. Omit the
observable, or exclude it with ``select()``, to skip export and preserve its
previous values. Allocate observables before CUDA graph capture; the solver's
usual contact-buffer warmup still applies. These are runtime diagnostics and
require no additional USD-authored attributes.

Examples
--------

Run an articulated mechanism, a robot, or the coupled G1 trampoline:

.. code-block:: console

   uv run -m newton.examples basic_joints --solver style3d
   uv run -m newton.examples robot_cartpole --solver style3d
   uv run -m newton.examples robot_g1 --solver style3d
   uv run -m newton.examples robot_panda_hydro --solver style3d
   uv run -m newton.examples g1_trampoline

The Panda example uses Newton's hydroelastic contacts to pick up a pen
or a cube (``--scene cube``). The trampoline uses ``Dynamics.ALL`` so the
robot's feet deform the cloth and the mat pushes back on the robot.

The ``basic_shapes``, ``basic_dzhanibekov``, ``balance_bird``,
``domino_spiral``, and ``pyramid`` examples accept ``--solver style3d``:

.. code-block:: console

   uv run -m newton.examples basic_shapes --solver style3d
   uv run -m newton.examples basic_dzhanibekov --solver style3d
   uv run -m newton.examples balance_bird --solver style3d
   uv run -m newton.examples domino_spiral --solver style3d
   uv run -m newton.examples pyramid --solver style3d

The coupled ``balls_dropped_into_bag`` example drops five rigid balls
into an open cloth bag suspended by two fixed handles at 60 FPS with two
substeps per frame:

.. code-block:: console

   uv run -m newton.examples balls_dropped_into_bag

Tetrahedral elasticity
----------------------

Style3D supports co-rotational tetrahedral elasticity with a
volume-preserving projection. Build tetrahedra with
:meth:`~newton.ModelBuilder.add_tetrahedron`, :meth:`~newton.ModelBuilder.add_soft_grid`, or
:meth:`~newton.ModelBuilder.add_soft_mesh`. The solver consumes the standard
``tet_indices``, ``tet_poses``, and ``tet_materials`` model arrays. Include surface
triangles and edges for collision handling and call
:meth:`~newton.solvers.SolverStyle3D.register_custom_attributes` before building
the model. Models without surface topology are unsupported.

Keep the defaults ``tri_ke=0.0`` and ``tri_ka=0.0`` on soft grids and meshes.
Style3D raises ``ValueError`` at construction for nonzero stretch or area
stiffness on their generated surfaces. This restriction does not affect
Style3D cloth in the same model, which uses ``style3d.tri_aniso_ke`` for
directional stretch and shear.

Keep the default ``edge_ke=0.0`` on soft grids and meshes. These builders
generate surface edges without the rest areas and cotangents required by
Style3D bending. The solver raises ``ValueError`` at construction if an
interior edge has nonzero bending stiffness and lacks valid
``style3d.edge_rest_area`` or ``style3d.edge_bending_cot`` data.

The elastic energy per element is
``V * mu * ||F - R||^2 + 1.5 * V * lambda * ||F - Q||^2``, where ``R`` is
a proper rotation and ``Q`` has determinant one. The volume projection uses
an approximate local minimizer. Under compression it depends only on the
current deformation. During expansion the solver also considers the previous
target's stretches, aligned with the current deformation and rescaled to unit
volume, and selects the candidate with the smallest residual.

The volume projection retains history in the solver, outside
:class:`~newton.State`. After restoring particle positions and velocities,
call :meth:`solver.reset(state) <newton.solvers.SolverStyle3D.reset>` to clear
this history before stepping again. This restarts projection from identity,
matching a newly constructed solver at the restored state. It does not restore
the projection history of an arbitrary saved frame or guarantee exact
continuation of that frame's trajectory. Optional ``world_mask`` and ``flags``
arguments select which worlds and particle state changes reset the history.
For tetrahedra spanning worlds, selecting any vertex's world resets the element's history.
The example browser's Reset button recreates the example and its solver.

The volume term uses the tetrahedron's material Lamé parameter ``lambda``
directly. Rest tetrahedra must
have positive orientation, and material coefficients must be finite and
nonnegative. Consequently, a USD material with a negative Poisson ratio is
valid input to the shared deformable-volume importer but is rejected by
Style3D because its converted ``lambda`` is negative. The tetrahedral damping
coefficient is currently unused.

USD-authored volumes use the existing deformable-volume importer and its
standard tetrahedral model arrays; no additional material schema is introduced.

Supply surface triangles and edges for self-contact. Interior tetrahedral
vertices do not participate in vertex-face queries. Within each connected
tetrahedral solid, the solver limits vertex-face and edge-edge contact
thickness to the gap between the features in :attr:`~newton.Model.particle_q`.
Disconnected solids retain the configured contact thickness even when
imported from one mesh.
