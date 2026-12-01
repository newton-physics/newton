.. SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
.. SPDX-License-Identifier: CC-BY-4.0

Solvers
========

Solvers are used to integrate the dynamics of a Newton model.
The typical workflow is to construct a :class:`~newton.Model` and a :class:`~newton.State` object, then use a solver to advance the state forward in time
via the :meth:`~newton.solvers.SolverBase.step` method:

.. mermaid::
  :config: {"theme": "forest", "themeVariables": {"lineColor": "#76b900"}}

  flowchart LR
      subgraph Input["Input Data"]
          M[newton.Model]
          S[newton.State]
          C[newton.Control]
          K[newton.Contacts]
          DT[Time step dt]
      end

      STEP["solver.step()"]

      subgraph Output["Output Data"]
          SO["newton.State (updated)"]
      end

      %% Connections
      M --> STEP
      S --> STEP
      C --> STEP
      K --> STEP
      DT --> STEP
      STEP --> SO

See the :doc:`solver API reference </api/newton_solvers>` for constructor and
method details. For symptom-driven diagnosis and parameter tuning, start with
:ref:`Simulation Tuning`.

Choosing a Solver
-----------------

MuJoCo, Kamino, VBD, and Steel currently have dedicated backend guides:

- :doc:`MuJoCo <mujoco>` — generalized-coordinate rigid-body simulation and
  MuJoCo or MJCF workflows.
- :doc:`Kamino <kamino>` — constrained rigid mechanisms with kinematic loops
  and hard frictional contacts; experimental.
- :doc:`VBD <vbd>` — unified simulation of cloth, soft bodies, and rigid
  bodies in a single VBD-based solver; experimental.
- :doc:`Steel <steel>`: Skild AI's generalized-coordinate rigid-body solver,
  with links to Skild's guides, including porting from PhysX; experimental.

The other solver backends are documented through their linked API references
and the comparison tables below.

For a rigid articulated robot, first decide which coordinate representation
fits the application. :class:`~newton.solvers.SolverMuJoCo`,
:class:`~newton.solvers.SolverFeatherstone`, and
:class:`~newton.solvers.SolverSteel` use generalized coordinates, while
:class:`~newton.solvers.SolverXPBD`,
:class:`~newton.solvers.SolverSemiImplicit`, and
:class:`~newton.solvers.SolverKamino` use maximal coordinates. For deformable
bodies, particles, or differentiable simulation, use the feature matrix below
to narrow the choice, then follow the linked API documentation.

.. _Supported Features:

Supported Features
------------------

.. list-table::
   :header-rows: 1
   :widths: auto
   :stub-columns: 0

   * - Solver
     - :abbr:`Integration (Available methods for integrating the dynamics)`
     - Rigid bodies
     - :ref:`Articulations <Articulations>`
     - Particles
     - Cloth
     - Soft bodies
     - Differentiable
     - Deterministic :sup:`3`
   * - :class:`~newton.solvers.SolverFeatherstone`
     - Semi-implicit
     - ✅
     - ✅ generalized coordinates
     - ✅
     - 🟨 no self-collision
     - ✅
     - 🟨 basic :sup:`2`
     - ✅
   * - :class:`~newton.solvers.SolverImplicitMPM`
     - Implicit
     - ❌
     - ❌
     - ✅
     - ❌
     - ❌
     - ❌
     - ❌
   * - :class:`~newton.solvers.SolverKamino`
     - Semi-implicit: Euler, Moreau-Jean
     - ✅ maximal coordinates
     - ✅ maximal coordinates
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
   * - :class:`~newton.solvers.SolverMuJoCo`
     - Explicit, Semi-implicit, Implicit-in-velocity
     - ✅ :sup:`1`
     - ✅ generalized coordinates
     - 🟨 element vertices only :sup:`4`
     - ✅ :sup:`4`
     - ✅ :sup:`4`
     - ❌
     - 🟨 CPU only
   * - :class:`~newton.solvers.SolverSemiImplicit`
     - Semi-implicit
     - ✅
     - ✅ maximal coordinates
     - ✅
     - 🟨 no self-collision
     - ✅
     - 🟨 basic :sup:`2`
     - ✅
   * - :class:`~newton.solvers.SolverSteel`
     - Semi-implicit, implicit drives
     - ✅
     - ✅ generalized coordinates
     - ❌
     - ❌
     - ❌
     - ❌
     - ✅
   * - :class:`~newton.solvers.SolverStyle3D`
     - Implicit
     - ❌
     - ❌
     - ✅
     - ✅
     - ❌
     - ❌
     - ❌
   * - :class:`~newton.solvers.SolverVBD`
     - Implicit
     - ✅
     - 🟨 :ref:`limited joint support <Joint feature support>`
     - ✅
     - ✅
     - ✅
     - ❌
     - ✅
   * - :class:`~newton.solvers.SolverXPBD`
     - Implicit
     - ✅
     - ✅ maximal coordinates
     - ✅
     - 🟨 no self-collision
     - 🟨 experimental
     - ❌
     - ✅

| :sup:`1` Uses MuJoCo's built-in collision pipeline by default.
  Set ``use_mujoco_contacts=False`` to use Newton's collision pipeline.
| :sup:`2` ``basic`` means Newton includes several examples that use these solvers in diffsim workflows,
  see :ref:`Differentiability` for further details.
| :sup:`3` Run-to-run determinism with ``deterministic=wp.DeterministicMode.RUN_TO_RUN``
  (MuJoCo's CPU backend is deterministic regardless of that argument);
  see :doc:`/concepts/determinism` for limitations and performance trade-offs.
| :sup:`4` Simulated as MuJoCo flexes; particles that belong to no spring,
  triangle, or tetrahedron are not simulated. See :ref:`mujoco-flexes`.

.. experimental::
    :class:`~newton.solvers.SolverSteel`'s public API and behavior may change without prior notice.
    Its matrix-free solve runs on CPU and CUDA; contact torsion, contact compliance, joint friction, the non-default ``friction_mode`` values and sleeping with ``solve_mode="colored"`` require CUDA, and ``solve_mode="colored"`` runs the serial propagation sweep on CPU.

.. experimental::
    :class:`~newton.solvers.SolverKamino`'s public API and behavior may change without prior notice.

.. experimental::
    :class:`~newton.solvers.SolverVBD`'s public API and behavior may change without prior notice.

.. _Contact material support:

Contact Material Support
------------------------

:class:`~newton.ModelBuilder.ShapeConfig` and the matching :class:`~newton.Model`
shape material arrays store solver-neutral contact data. This section documents
which fields are currently used by Newton's built-in solvers. External solvers
may use different subsets or interpret these fields according to their own
formulation.

- ``mu``: :class:`~newton.solvers.SolverSteel` (arithmetic mean of the two
  shapes, scaled by ``contact_friction_scale``), :class:`~newton.solvers.SolverFeatherstone`,
  :class:`~newton.solvers.SolverSemiImplicit`,
  :class:`~newton.solvers.SolverXPBD`, :class:`~newton.solvers.SolverMuJoCo`,
  :class:`~newton.solvers.SolverVBD`, :class:`~newton.solvers.SolverKamino`,
  :class:`~newton.solvers.SolverStyle3D`, and
  :class:`~newton.solvers.SolverImplicitMPM`.
- ``ke`` / ``kd``: :class:`~newton.solvers.SolverFeatherstone`,
  :class:`~newton.solvers.SolverSemiImplicit`,
  :class:`~newton.solvers.SolverMuJoCo`, and
  :class:`~newton.solvers.SolverVBD`. :class:`~newton.solvers.SolverSteel`
  and :class:`~newton.solvers.SolverKamino` also use ``kd / ke`` when
  :ref:`hydroelastic damping <hydroelastic-contact-damping>` is enabled with
  ``HydroelasticSDF.Config(generate_damping=True)``; ``kh``
  still sets hydroelastic stiffness. Enable ``contact_compliance=True``
  for Steel, ``config.constraints.contact_compliance=True`` for Kamino
  PADMM/SCC, or ``config.lox.contact_compliance=True`` for Kamino LOX.
  These options default to ``False``.
- ``kf`` / ``ka``: :class:`~newton.solvers.SolverFeatherstone` and
  :class:`~newton.solvers.SolverSemiImplicit`; ``kf`` is also used by
  :class:`~newton.solvers.SolverMuJoCo`
  (see :ref:`mujoco-contact-friction-solreffriction`).
- ``restitution``: :class:`~newton.solvers.SolverSteel` (arithmetic mean of
  the two shapes, for contacts closing faster than ``restitution_velocity_threshold``
  at the start of the step, unless ``enable_restitution=False``),
  :class:`~newton.solvers.SolverXPBD` when ``enable_restitution=True``, and
  :class:`~newton.solvers.SolverKamino`.
- ``friction_mode``: every built-in solver makes a contact frictionless when
  both of its shapes are ``NONE``, and a particle contact when its shape is
  (except :class:`~newton.solvers.SolverMuJoCo` flexes, see
  :ref:`mujoco-flexes`). The modes with torsional or rolling friction are
  supported by
  :class:`~newton.solvers.SolverXPBD`, :class:`~newton.solvers.SolverMuJoCo`,
  :class:`~newton.solvers.SolverVBD`, and :class:`~newton.solvers.SolverKamino`
  with the LOX backend (torsional and rolling friction share its elliptic
  friction budget). Other solvers apply sliding friction only, and warn if they
  solve rigid contacts. :class:`~newton.solvers.SolverSteel` provides
  experimental torsion on shapes whose mode enables torsional friction and that also set
  ``steel:min_torsional_patch_radius``, and experimental torsional and rolling
  friction on the contacts of free bodies.
- ``mu_torsional`` / ``mu_rolling``: :class:`~newton.solvers.SolverXPBD`,
  :class:`~newton.solvers.SolverMuJoCo`, :class:`~newton.solvers.SolverVBD`,
  the LOX backend of :class:`~newton.solvers.SolverKamino`, and the free-body
  contacts of :class:`~newton.solvers.SolverSteel` (larger of the two shapes),
  on contacts whose ``friction_mode`` enables them.
- ``mu_static``: stored as :attr:`~newton.Model.shape_material_mu_static` and
  carried into :class:`~newton.solvers.SolverKamino`'s material tables, but no
  built-in solver distinguishes static from dynamic friction in its contact
  model yet; all of them use ``mu``.
- ``kh``: consumed by hydroelastic contact generation for Newton-generated
  contacts used by :class:`~newton.solvers.SolverFeatherstone`,
  :class:`~newton.solvers.SolverSemiImplicit`, and
  :class:`~newton.solvers.SolverMuJoCo` when ``use_mujoco_contacts=False``. See
  :ref:`Hydroelastic Contacts`.

.. _Joint feature support:

Joint Feature Support
---------------------

Not every solver supports every joint type or joint property.
The tables below document which joint features each solver handles.

:class:`~newton.solvers.SolverFeatherstone`, :class:`~newton.solvers.SolverSteel`, and
:class:`~newton.solvers.SolverMuJoCo` operate on :ref:`articulations <Articulations>` (generalized/reduced coordinates).
The maximal-coordinate solvers (:class:`~newton.solvers.SolverSemiImplicit`,
:class:`~newton.solvers.SolverXPBD`, and :class:`~newton.solvers.SolverKamino`)
enforce joints as pairwise body constraints but do not use the articulation kinematic-tree structure.
:class:`~newton.solvers.SolverVBD` supports a subset of joint types through maximal-coordinate
constraints, using a compliant augmented-Lagrangian (ALM) formulation.
:class:`~newton.solvers.SolverStyle3D` and :class:`~newton.solvers.SolverImplicitMPM` do not support joints.

**Joint types**

.. list-table::
   :header-rows: 1
   :widths: auto
   :stub-columns: 1

   * - Joint type
     - :class:`~newton.solvers.SolverFeatherstone`
     - :class:`~newton.solvers.SolverSteel`
     - :class:`~newton.solvers.SolverSemiImplicit`
     - :class:`~newton.solvers.SolverXPBD`
     - :class:`~newton.solvers.SolverMuJoCo`
     - :class:`~newton.solvers.SolverVBD`
     - :class:`~newton.solvers.SolverKamino`
   * - PRISMATIC
     - |yes|
     - |yes|
     - |yes|
     - |yes|
     - |yes|
     - |yes|
     - |yes|
   * - REVOLUTE
     - |yes|
     - |yes|
     - |yes|
     - |yes|
     - |yes|
     - |yes|
     - |yes|
   * - BALL
     - |yes|
     - |yes|
     - |yes|
     - |yes|
     - |yes|
     - |yes|
     - |yes|
   * - FIXED
     - |yes|
     - |yes|
     - |yes|
     - |yes|
     - |yes|
     - |yes|
     - |yes|
   * - FREE
     - |yes|
     - |yes|
     - |yes|
     - |yes|
     - |yes|
     - |yes|
     - |yes|
   * - DISTANCE
     - 🟨 :sup:`1`
     - 🟨 :sup:`2`
     - 🟨 :sup:`1`
     - |yes|
     - |no|
     - |no|
     - |no|
   * - D6
     - |yes|
     - |yes|
     - |yes|
     - |yes|
     - |yes|
     - |yes|
     - |yes| :sup:`3`
   * - ROD
     - |no|
     - |no|
     - |no|
     - |no|
     - |no|
     - |yes|
     - |yes| :sup:`4`

| :sup:`1` DISTANCE joints are treated as FREE (no distance constraint enforcement).
| :sup:`2` With ``enable_joint_limits=True``, distance limits are enforced on a DISTANCE joint that roots its
  articulation, except while its child body is kinematic, and a DISTANCE joint below another body raises
  ``NotImplementedError``. Otherwise DISTANCE joints in an articulation tree are treated as FREE. A loop-closing
  DISTANCE joint raises ``NotImplementedError`` either way.
| :sup:`3` See :ref:`kamino-d6-joints` for the supported D6 axis and forward-kinematics configurations.
| :sup:`4` See :ref:`kamino-rod-joints` for the supported rod joint properties.

**Joint properties**

.. list-table::
   :header-rows: 1
   :widths: auto
   :stub-columns: 1

   * - Property
     - :class:`~newton.solvers.SolverFeatherstone`
     - :class:`~newton.solvers.SolverSteel`
     - :class:`~newton.solvers.SolverSemiImplicit`
     - :class:`~newton.solvers.SolverXPBD`
     - :class:`~newton.solvers.SolverMuJoCo`
     - :class:`~newton.solvers.SolverVBD`
     - :class:`~newton.solvers.SolverKamino`
   * - :attr:`~newton.Model.joint_enabled`
     - |no|
     - |no| :sup:`8`
     - |yes|
     - |yes|
     - |no|
     - |yes|
     - |no|
   * - :attr:`~newton.Model.joint_armature`
     - |yes|
     - |yes|
     - |no|
     - |no|
     - |yes|
     - |no|
     - |yes|
   * - :attr:`~newton.Model.joint_stiffness` / :attr:`~newton.Model.joint_rest_q`
     - REVOLUTE, PRISMATIC, D6
     - REVOLUTE, PRISMATIC, D6
     - REVOLUTE, PRISMATIC, D6
     - |no|
     - Scalar joints and isotropic BALL springs
     - ROD ``joint_rest_q`` only
     - |no|
   * - :attr:`~newton.Model.joint_friction`
     - |no|
     - |yes| :sup:`9`
     - |no|
     - |no|
     - |yes|
     - |no|
     - |yes|
   * - :attr:`~newton.Model.joint_limit_lower` / :attr:`~newton.Model.joint_limit_upper`
     - |yes|
     - |yes| :sup:`10`
     - |yes| :sup:`2`
     - |yes|
     - |yes|
     - |yes|
     - |yes|
   * - :attr:`~newton.Model.joint_limit_ke` / :attr:`~newton.Model.joint_limit_kd`
     - |yes|
     - |no|
     - |yes| :sup:`2`
     - |no|
     - |yes|
     - |yes| :sup:`7`
     - |no|
   * - :attr:`~newton.Model.joint_effort_limit`
     - |no|
     - |yes| :sup:`11`
     - |no|
     - |no|
     - |yes|
     - |no|
     - |yes|
   * - :attr:`~newton.Model.joint_velocity_limit`
     - |no|
     - |yes| :sup:`12`
     - |no|
     - |no|
     - |no|
     - |no|
     - |no|

| :sup:`2` Not enforced for BALL joints in SemiImplicit.

SemiImplicit angular springs use principal coordinates in [-pi, pi). Crossing
that boundary produces a force jump of ``2*pi*stiffness`` and can destabilize
motion near it. Use Featherstone or MuJoCo for boundary-crossing or multi-turn
motion; see :ref:`passive-joint-springs` for details.

**Actuation and control**

.. list-table::
   :header-rows: 1
   :widths: auto
   :stub-columns: 1

   * - Feature
     - :class:`~newton.solvers.SolverFeatherstone`
     - :class:`~newton.solvers.SolverSteel`
     - :class:`~newton.solvers.SolverSemiImplicit`
     - :class:`~newton.solvers.SolverXPBD`
     - :class:`~newton.solvers.SolverMuJoCo`
     - :class:`~newton.solvers.SolverVBD`
     - :class:`~newton.solvers.SolverKamino`
   * - :attr:`~newton.Model.joint_target_ke` / :attr:`~newton.Model.joint_target_kd`
     - |yes|
     - |yes|
     - |yes| :sup:`2`
     - |yes|
     - |yes|
     - |yes| :sup:`7`
     - |yes|
   * - :attr:`~newton.Model.joint_target_mode`
     - |no|
     - |no|
     - |no|
     - |no|
     - |yes|
     - |no|
     - |yes|
   * - :attr:`~newton.Control.joint_f` (feedforward forces)
     - |yes|
     - |yes|
     - |yes|
     - |yes|
     - |yes|
     - |yes|
     - |yes|

**Constraints**

.. list-table::
   :header-rows: 1
   :widths: auto
   :stub-columns: 1

   * - Feature
     - :class:`~newton.solvers.SolverFeatherstone`
     - :class:`~newton.solvers.SolverSteel`
     - :class:`~newton.solvers.SolverSemiImplicit`
     - :class:`~newton.solvers.SolverXPBD`
     - :class:`~newton.solvers.SolverMuJoCo`
     - :class:`~newton.solvers.SolverVBD`
     - :class:`~newton.solvers.SolverKamino`
   * - Equality constraints (CONNECT, WELD, JOINT)
     - |no|
     - |yes| :sup:`15`
     - |no|
     - |no|
     - |yes|
     - |no|
     - |no|
   * - Mimic joints
     - |yes| :sup:`3`
     - |yes| :sup:`13`
     - |yes| :sup:`4`
     - |yes| :sup:`5`
     - |yes| :sup:`6`
     - |yes| :sup:`5`
     - |no|
   * - Particle-body attachments
     - |no|
     - |no|
     - |no|
     - |no|
     - |no|
     - |yes| :sup:`14`
     - |no|

| :sup:`3` Featherstone eliminates follower degrees of freedom from its reduced dynamics and transfers follower forces and inertia to the reference joint.
| :sup:`4` SemiImplicit enforces joint-owned mimic relationships with penalty springs configured by ``joint_mimic_ke`` and ``joint_mimic_kd``.
| :sup:`5` XPBD enforces joint-owned mimic relationships through coupled maximal-coordinate corrections, one per solver iteration. VBD solves them as implicit finite-stiffness rows in its rigid-body solve, using ``rigid_joint_linear_ke`` and ``rigid_joint_angular_ke``.
| :sup:`6` MuJoCo lowers each joint-owned relationship to joint equality constraints. Multi-axis D6 relationships produce one equality constraint per axis.
| :sup:`7` VBD interprets ``joint_target_kd`` and ``joint_limit_kd`` as absolute damping coefficients in physical units.
| :sup:`8` Steel rejects models with disabled articulation joints instead of ignoring them; a disabled loop-closing joint starts as a released closure.
| :sup:`9` Steel enforces dry joint friction of PRISMATIC, REVOLUTE, BALL, and D6 DOFs as one bounded constraint row per DOF when constructed with ``enable_joint_friction=True`` on CUDA (off by default, experimental); ``steel:joint_friction_load_coefficient`` adds the load-proportional joint friction of PhysX articulations before PhysX 5.6.
| :sup:`10` Steel enforces joint limits as hard unilateral constraint rows when constructed with ``enable_joint_limits=True`` (off by default).
| :sup:`11` Steel clamps the explicit joint drive force to the effort limit. With the default ``drive_mode="augmented"`` the implicit stiffness and damping response is unbounded, so under a large external load the drive reaction can exceed the limit; the PGS drive rows of ``drive_mode="rows"`` bound the complete reaction.
| :sup:`12` Steel enforces velocity limits of PRISMATIC, REVOLUTE, and D6 DOFs when constructed with ``enable_joint_velocity_limits=True``. With ``drive_mode="rows"``, driven DOFs are clamped at the end of every solver iteration instead of using velocity-limit rows (``fuse_joint_velocity_limits``).
| :sup:`13` Steel enforces each mimic relationship within one articulation as one bilateral constraint row per follower coordinate; mimics of BALL, FREE, and DISTANCE joints and mimics across articulations are rejected. MuJoCo joint equalities (``model.mujoco.equality_constraint_*`` rows of type ``JOINT``) between two REVOLUTE or PRISMATIC joints of one articulation are enforced the same way, using their constant and linear ``polycoef`` terms. It also enforces loop-closing BALL joints as point constraints, loop-closing REVOLUTE joints as point constraints plus two hinge-axis constraints, and loop-closing FIXED joints as point constraints plus three rotation constraints. The propagation contact response (``articulated_contact_response="propagation"``) rejects loop-closing joints and solves mimic rows iteratively.
| :sup:`14` See :ref:`Particle-body attachments` for authoring and semantics. Attachments spanning two
  solvers are coupled by :class:`~newton.solvers.experimental.coupled.SolverCoupledADMM` instead.
| :sup:`15` Steel enforces JOINT equalities between two REVOLUTE or PRISMATIC joints of one articulation, using their constant and linear ``polycoef`` terms, and CONNECT and WELD equalities through the loop joints the MJCF and USD importers convert them to. It rejects any other enabled equality row.

.. _Particle-body attachments:

Particle-Body Attachments
-------------------------

A particle-body attachment ties one cloth or solid particle to a point in a
rigid body's local frame. Author attachments with
:meth:`newton.ModelBuilder.add_attachment_particle_body`. They are stored on the
:class:`~newton.Model` and do not require a coupled solver.

:class:`~newton.solvers.SolverVBD` applies an attachment whenever it integrates
both endpoints. It solves every attachment as a compliant augmented-Lagrangian
(ALM) row, with the same formulation as the VBD joint rows: a reaction
multiplier carries the attachment force, and a numerical penalty chosen from the
endpoint masses and the particle's surrounding material helps the iterations
converge. The penalty is chosen like the joint limit rows, so a finite
attachment reaches its spring over several iterations. The penalty affects convergence only, not physical compliance.
A finite ``stiffness`` [N/m] converges to a spring with ``damping`` [N·s/m], so a
loaded attachment keeps a physical offset. Set ``stiffness=math.inf`` to request
a hard point constraint; damping is ignored for hard attachments. Multipliers are
retained across steps, scaled by 0.999 per step by default. A finite iteration budget
can leave constraint error, especially for heavy free bodies at large time steps;
more iterations or smaller steps reduce it. Incompatible hard attachments cannot
all be satisfied. Separated initial anchors can cause large correction impulses.
The constraint is translational, similar to the positional part of a ball joint;
a single particle has no orientation, so there is no angular counterpart. Forces
are equal and opposite, including the torque about the body's center of mass, and
the path is independent of contact, so it stays active without penetration.

Both endpoints must be integrated by the same solver, so
:class:`~newton.solvers.SolverVBD` rejects attachments when it is constructed
with ``integrate_with_external_rigid_solver=True``.

When the endpoints of a finite-stiffness attachment belong to two different solvers in a coupled simulation,
:class:`~newton.solvers.experimental.coupled.SolverCoupledADMM` turns the same
model rows into cross-solver interface constraints; see :ref:`ADMM coupling`.
The two cases are mutually exclusive, so no attachment is applied twice, and a
row whose body or particle is owned by no solver applies no force at all. The
coupler also warns when both endpoints belong to one entry whose solver does not
support attachments. Hard attachments require both endpoints in one VBD entry;
the coupler raises an error for other ownership arrangements.

.. _VBD cable relaxation:

VBD Cable Relaxation
--------------------

.. experimental::

   The ``visco_*`` custom attributes and their behavior may change without prior notice.

:class:`~newton.solvers.SolverVBD` can add up to four Maxwell branches (a Prony series) to the
bend, twist, and axial stretch rows of rod joints, so a held cable relaxes its force and a loaded
cable creeps beyond its instantaneous response. For a row of authored stiffness :math:`k`, branch
:math:`b` has stiffness :math:`k_b` and relaxation time :math:`\tau_b`, and the response to a
held strain decays as

.. math::

   k(t) = k + \sum_b k_b\, e^{-t/\tau_b},

so the authored stiffness :math:`k` is the equilibrium (long-time) stiffness and
:math:`k + \sum_b k_b` is the instantaneous stiffness. With :math:`k > 0` and one branch of ratio
:math:`r = k_1 / k`, this is a standard linear solid (SLS): :math:`\tau` is the relaxation time
under held deformation, and under a held force a pure SLS material (no other damping) creeps with
time constant :math:`(1 + r)\tau`. Calibration must state which stiffness a measurement
represents.

Each attribute is a ``wp.vec4`` per joint whose component :math:`b` belongs to branch :math:`b`:
``visco_tau`` [s] is the branch's relaxation time, shared by its rows, and each row's branch
stiffness :math:`k_b` is specified either by a dimensionless ratio or directly in stiffness units
(mutually exclusive on the same rod joint, row, and branch):

- ``visco_bend_ratio``, ``visco_twist_ratio``, and ``visco_stretch_ratio`` set :math:`k_b = r_b k`
  and follow :math:`k` automatically when segment lengths vary or change: for a rigidity fitted as
  the Prony series :math:`C(t) = C_\infty + \sum_b C_b\, e^{-t/\tau_b}`, author :math:`k` from
  :math:`C_\infty` and the ratios :math:`r_b = C_b / C_\infty`. A spectrum shared by bending and
  twisting has equal bend and twist ratios.
- ``visco_bend_ke`` and ``visco_twist_ke`` [N·m/rad] and ``visco_stretch_ke`` [N/m] set
  :math:`k_b` directly, supporting pure Maxwell rows whose authored stiffness :math:`k` is zero as
  well as direct joint-stiffness fits; unlike ratios, they must be recomputed if segment lengths
  change.

Choose one coefficient form per row and branch; leave the other zero. Both positive is an error,
including during an edit.

A branch drives a row where its time and its stiffness on that row are positive. Register the VBD
custom attributes before building, then author at least one active branch before constructing the
solver. For one material across all rods, fill the Model arrays:

.. code-block:: python

   import newton
   import warp as wp

   builder = newton.ModelBuilder()
   newton.solvers.SolverVBD.register_custom_attributes(builder)
   rod = newton.Rod.create_straight(
       start=wp.vec3(0.0, 0.0, 1.0), direction=wp.vec3(1.0, 0.0, 0.0),
       length=0.4, segment_count=20, radius=0.0032,
   )
   builder.add_rod(rod=rod, stretch_stiffness=1.0e5, bend_stiffness=0.6, twist_stiffness=0.4)
   builder.color()
   model = builder.finalize()
   # A fast and a slow branch on bending and twisting; the fast one also relaxes axial stretch.
   model.vbd.visco_tau.fill_(wp.vec4(0.12, 5.6, 0.0, 0.0))
   model.vbd.visco_bend_ratio.fill_(wp.vec4(2.3, 0.7, 0.0, 0.0))
   model.vbd.visco_twist_ratio.fill_(wp.vec4(2.3, 0.7, 0.0, 0.0))
   model.vbd.visco_stretch_ratio.fill_(wp.vec4(1.0, 0.0, 0.0, 0.0))
   solver = newton.solvers.SolverVBD(model)
   state_in, state_out = model.state(), model.state()
   solver.step(state_in, state_out, None, None, 1.0 / 240.0)

A new :class:`~newton.State` starts relaxed in the rest shape. If the cable starts in a deformed
pose that it has held for a long time, call ``solver.relax_rod_history(state_in)`` before the
first step (see *Initial history and restarts* below).

For different materials on different cables, author the joint indices returned by
:meth:`~newton.ModelBuilder.add_rod` before finalizing the builder instead. Update the
existing override map so assigning a second cable preserves the first cable's values:

.. code-block:: python

   bodies, joints = builder.add_rod(rod=rod, stretch_stiffness=1.0e5, bend_stiffness=0.6)
   material = {"visco_tau": wp.vec4(0.5, 0.0, 0.0, 0.0), "visco_bend_ratio": wp.vec4(3.0, 0.0, 0.0, 0.0)}
   for name, value in material.items():
       builder.custom_attributes[f"vbd:{name}"].values.update(dict.fromkeys(joints, value))

Repeat this block for each cable, then call ``builder.color()``, ``builder.finalize()``,
and construct the solver. Unspecified joints retain their zero defaults. Model-wide
``fill_()`` is appropriate only when every rod should use that value. For manually built
rod joints, :meth:`~newton.ModelBuilder.add_joint_rod` also accepts the same values through its
``custom_attributes`` argument, for example ``{"vbd:visco_tau": wp.vec4(0.5, 0.0, 0.0, 0.0)}``.

In USD, author ``newton:vbd:visco_tau`` and the other material attributes as ``float4`` values on the cable
curve; they apply to every rod joint generated from it, and the importer's SI-stage requirement
applies. After construction, edited values take
effect through ``solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES)``.

**Damping and parameter limits**

With no relaxation branch, an elastic row with ordinary viscous damping has a Kelvin--Voigt
response. A pure SLS instead has an equilibrium spring in parallel with a spring--dashpot series
branch: set the existing damping of the relaxed row (``bend_damping``, ``twist_damping``, or
``stretch_damping``) to zero to obtain this response. Retaining that damping adds a separate
parallel dashpot; it is not a branch's internal viscosity, which is
:math:`\eta_b = k_b \tau_b` in the row's deformation coordinates (:math:`r_b k \tau_b` when
authored by ratio).

All parameters must be finite and non-negative. Each resolved branch stiffness, even with zero
relaxation time, and the instantaneous sum of equilibrium and active branch stiffnesses must fit
in float32. Enabling relaxation on a solver constructed without any active branch requires a new
solver and recapturing any CUDA graphs that use it; edits to an already-enabled solver preserve
buffer addresses for CUDA graph replay. Relaxation requires VBD to integrate the rod bodies;
``integrate_with_external_rigid_solver=True`` is not supported while a branch is active.

**Coupled solves**

As an entry of ``SolverCoupled``, the VBD solver keeps the history itself, because the coupler
refills its entry states every interval, and a restarted interval replays the history its first
attempt started from. State copies do not carry the history there; to start relaxed in an initial
pose, call ``coupled.sync_entry_states(state)`` and then
``coupled.solver(name).relax_rod_history(coupled.entry_state(name, "input"))``, and use
``coupled.reset(state)`` to restore the model default.
Proxy schedules that advance the same entry more than once per interval without an explicit
restart, such as bidirectional proxy groups, are not supported for rod relaxation: they advance
the material history repeatedly. A single proxy group and explicitly restarted iterations
do not have this limitation.

**Time stepping and history**

Each step uses backward Euler: with the current row deformation :math:`u` and branch
:math:`b`'s relaxation history :math:`u_b` from the input state, the branch adds
:math:`g_b (u - u_b)` with :math:`g_b = k_b \tau_b / (\tau_b + \Delta t)` to the row as a frozen
stiffness and offset, outside the compliant-ALM multiplier, and the output state receives
:math:`u_b \leftarrow u_b + \tfrac{\Delta t}{\tau_b + \Delta t}(u - u_b)` once per step.
Where a branch does not drive a row, or its rod joint is disabled, its history tracks the current
strain, so enabling it later starts that branch relaxed, independently of other rows and
branches. This differs from a newly created state's virgin-at-rest history. Editing positive
parameters preserves existing history and can change stored energy; such an edit is not passive
material evolution.

The history ``state.vbd.visco_history`` is a ``wp.mat44`` per joint whose row :math:`b` holds
branch :math:`b`'s (bend x, bend y, twist, axial extension). It lives on the
:class:`~newton.State`; zero means relaxed in the rest configuration, and
:meth:`~newton.solvers.SolverVBD.reset` restores it for the selected worlds.

**Twist across half a turn**

``state.vbd.visco_twist_reference`` [rad] records the previous principal twist angle so all
branches can change angle coordinates together when crossing :math:`\pm\pi`. This is history,
not another material parameter. It preserves the transient branches' accumulated elastic twist;
wrapping each branch's strain separately would incorrectly erase that stress. Input pose edits
and trial/accepted motion within a step must change twist by less than :math:`\pi`, since whole
turns cannot be inferred from two poses. The existing equilibrium twist law still uses its
principal angle and is limited to half a turn per joint; this feature does not change that law
into an unwrapped torsional spring. A pure Maxwell twist row, with zero equilibrium twist
stiffness, can retain transient twist across these crossings.

**Initial history and restarts**

An initially deformed state with zero history is a newly strained material, not a cable
already relaxed in that deformed pose. For a cable that has been held in its initial pose,
for example a measured shape before release, call
:meth:`~newton.solvers.SolverVBD.relax_rod_history` after authoring that pose and before the
first step. To restart a trajectory, copy its full State,
including the material history, instead of only body poses and velocities. When the same solver
continues it, :meth:`~newton.solvers.SolverVBD.reset` also restores both history arrays, so restore
both saved arrays (or assign the saved full State) after that call. A new solver can continue
a saved State directly. For a known loading prehistory, assign its viscous deformation to
``state.vbd.visco_history`` and its last principal twist angle to
``state.vbd.visco_twist_reference``; the twist column is stored relative to that angle, as the
principal angle minus the branch's elastic twist. Calling ``relax_rod_history`` on a scratch
State with the desired body poses gives those poses' rod deformation coordinates without
advancing the simulation; use a solver that is not a ``SolverCoupled`` entry for this, because
an entry also relaxes the history it keeps itself.

**Coordinates and scope**

The bending history uses dimensionless geometric bend coordinates in the parent material frame,
twist history uses the common material-angle coordinates described above [rad], and axial
history is an anchor extension [m], not engineering strain. Ratios are dimensionless and
relaxation times are in seconds. Dahl hysteresis remains a separate, additive mechanism; its
``dahl_tau`` is a deformation-memory scale, not a time. History is measured from the rest
configuration and keeps its values when the rest shape is edited; such an edit is not a
stress-preserving remapping.

The branches are linear viscoelasticity in these rod coordinates, combined with the existing
nonlinear rod geometry. They do not relax shear and add no plastic flow or nonlinear
stiffness law.

**Cost and convergence**

Models without an active branch retain their existing material response. With active branches,
one kernel sums them per joint before the iterations and another commits the history after them.
With no active branch at construction, the solve excludes relaxation array reads and both
kernels are omitted. Registering the attributes still allocates their standard Model/State
storage, even when their values are zero. A solver initially
constructed with active branches retains its buffers and history update when all are later
disabled, so subsequent re-enabling has well-defined history.

The transient branches increase stiffness and can require more iterations or smaller timesteps.
Contact conditioning uses inertial support and a structural summary of
the authored equilibrium stretch/shear stiffness; the transient branch stiffness is not included.
A stiff contact loaded along a rod with stretch relaxation can therefore require more iterations.
Bend and twist relaxation do not directly change this structural summary.
Check iteration convergence at a fixed timestep separately from timestep convergence; discrete
convergence alone does not establish time accuracy. For pure SLS at a constant timestep small
relative to the material time constants, backward Euler makes held-deformation relaxation and
quasistatic creep time constants approximately :math:`\Delta t / 2` longer than :math:`\tau`
and :math:`(1 + r)\tau`, respectively.

The ``cable_viscoelastic_release`` example holds a cable tip, then releases it with a fast and a
slow branch on bending and twisting:

.. code-block:: console

   python -m newton.examples cable_viscoelastic_release

.. _Runtime model updates:

Runtime Model Updates
---------------------

Solvers cache data derived from the :class:`~newton.Model`, such as per-world copies of shape
materials or factored mass matrices. After editing model attributes in place, for example for
domain randomization, call :meth:`~newton.solvers.SolverBase.notify_model_changed` with the
:class:`~newton.ModelFlags` that cover them.
:meth:`Model.get_attribute_notify_flags() <newton.Model.get_attribute_notify_flags>` returns these
flags for built-in model attributes and for custom model attributes such as ``"mujoco:solref"``.
``NONE`` means that solvers read the attribute at every step, and ``None`` means that no flag
covers the attribute, so solvers that cache it must be recreated. Some model attributes, such as
:attr:`~newton.Model.joint_target_q`, only provide initial values for new :class:`~newton.State` or
:class:`~newton.Control` objects, which copy them by default. Editing such a model attribute does not
change existing objects; edit their copy directly, or create new ones.
Coupled solvers hold copies of the model arrays in their entry views, so after editing an
attribute whose flags are ``NONE``, notify them with the flags of the attribute's entity, such as
:attr:`~newton.ModelFlags.BODY_PROPERTIES` for a per-body attribute.

Whether a notification can be captured in a CUDA graph depends on the solver, its configuration,
and the model. The experimental
:meth:`~newton.solvers.SolverBase.is_notify_model_changed_graphable` answers it conservatively for
given flags:

.. code-block:: python

    flags = model.get_attribute_notify_flags("shape_material_mu")
    if solver.is_notify_model_changed_graphable(flags):
        with wp.ScopedCapture() as capture:
            randomize_friction(model)  # writes model.shape_material_mu in place
            solver.notify_model_changed(flags)
        randomize_graph = capture.graph
    else:
        randomize_friction(model)
        solver.notify_model_changed(flags)

For example, :class:`~newton.solvers.SolverMuJoCo` can capture every notification with the MuJoCo
Warp backend and none with the MuJoCo CPU backend (``use_mujoco_cpu=True``), while host-side
validation or rebuilding makes some notifications of
:class:`~newton.solvers.SolverFeatherstone`, :class:`~newton.solvers.SolverKamino`,
:class:`~newton.solvers.SolverSteel`, :class:`~newton.solvers.SolverVBD`, and the coupled solvers
not capturable.

.. _External forces:

External Forces
---------------

:attr:`State.body_f <newton.State.body_f>` and
:attr:`State.particle_f <newton.State.particle_f>` hold external forces that the
caller applies. Every solver reads them from ``state_in`` and never writes them
in ``state_in`` or ``state_out``; contact, joint, and elastic forces are
accumulated in solver-owned buffers. Forces therefore persist until the caller
clears them, so a force written once can act on every substep of a frame, and
double-buffered states may share their force arrays:

.. code-block:: python

    state_1.body_f = state_0.body_f
    state_1.particle_f = state_0.particle_f

    state_0.clear_forces()
    apply_external_forces(state_0)  # written once per frame
    for _ in range(sim_substeps):
        solver.step(state_0, state_1, control, contacts, sim_dt)
        state_0, state_1 = state_1, state_0

Forces that are recomputed every substep, such as viewer picking forces, still
call :meth:`State.clear_forces() <newton.State.clear_forces>` before they are
reapplied on each substep.

.. _Differentiability:

Differentiability
-----------------

Differentiable simulation in Newton typically runs a forward rollout inside
``wp.Tape()``, computes a scalar loss from the simulated state, and then calls
``tape.backward(loss)`` to populate gradients on differentiable state,
control, or model arrays. In practice, this starts by calling
:meth:`~newton.ModelBuilder.finalize` with ``requires_grad=True``.

.. testcode::

    import warp as wp
    import newton

    @wp.kernel
    def loss_kernel(particle_q: wp.array[wp.vec3], target: wp.vec3, loss: wp.array[float]):
        delta = particle_q[0] - target
        loss[0] = wp.dot(delta, delta)

    builder = newton.ModelBuilder()
    builder.add_particle(pos=wp.vec3(0.0, 0.0, 0.0), vel=wp.vec3(1.0, 0.0, 0.0), mass=1.0)

    model = builder.finalize(requires_grad=True)
    solver = newton.solvers.SolverSemiImplicit(model)

    state_in = model.state(requires_grad=True)
    state_out = model.state(requires_grad=True)
    control = model.control()
    loss = wp.zeros(1, dtype=float, requires_grad=True)
    target = wp.vec3(0.25, 0.0, 0.0)

    tape = wp.Tape()
    with tape:
        state_in.clear_forces()
        solver.step(state_in, state_out, control, None, 1.0 / 60.0)
        wp.launch(
            loss_kernel,
            dim=1,
            inputs=[state_out.particle_q, target],
            outputs=[loss],
        )

    tape.backward(loss)
    initial_velocity_grad = state_in.particle_qd.grad.numpy()
    assert float(initial_velocity_grad[0, 0]) < 0.0

See the `DiffSim examples on GitHub`_ for the current reference workflows.

.. _DiffSim examples on GitHub: https://github.com/newton-physics/newton/tree/main/newton/examples/diffsim

.. |yes| unicode:: U+2705
.. |no| unicode:: U+274C
