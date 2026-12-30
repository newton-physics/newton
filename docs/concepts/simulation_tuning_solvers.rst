.. SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
.. SPDX-License-Identifier: CC-BY-4.0

.. currentmodule:: newton

.. _Tuning Solver Reference:

Solver Tuning Reference
=======================

This page is the solver reference for :ref:`Simulation Tuning`: shared tuning
concepts followed by the supported knobs per Newton solver, and
order-of-magnitude sanity checks. Start from the :ref:`Simulation Tuning`
landing page for the diagnostic workflow.

.. important::

   The knob tables below are last-known, not a contract. Each solver's own
   constructor or ``Config`` is the source of truth for which options exist;
   confirm an option against it before using it. See :ref:`Simulation Tuning` for
   the full "verify specifics against code" guidance.

Shared Concepts, Not Shared Options
-----------------------------------

Newton solvers do not expose one shared set of tuning parameters. Treat these
as shared concepts, then map them to the solver-specific API below. Before
using a tuning option, confirm that the active solver supports it through its
constructor, configuration object, or documented model attributes. If an option
comes from another Newton solver or an external simulator and is not exposed by
the active Newton solver, do not use it.

The examples in this repository most often tune these shared scene surfaces
before reaching for solver-specific keyword arguments:

- Time stepping: ``frame_dt``, ``sim_substeps``, and the derived ``sim_dt``.
- Contact materials and collision setup: ``default_shape_cfg.ke``,
  ``default_shape_cfg.kd``, ``default_shape_cfg.kf``,
  ``default_shape_cfg.mu``, ``ShapeConfig`` material arguments,
  ``soft_contact_ke``, ``soft_contact_kd``, ``soft_contact_mu``, contact
  ``margin`` and ``gap``, and collision pipeline options such as
  ``broad_phase``, ``soft_contact_gap``, ``reduce_contacts``, and
  ``contact_matching``.
- Drives and articulated models: ``joint_target_ke``, ``joint_target_kd``,
  ``joint_armature``, and ``joint_effort_limit`` where the active solver
  supports them.

Treat those as knobs to inspect first, not as settings that every solver
consumes in the same way.

``dt`` and substeps
   Every call to :meth:`newton.solvers.SolverBase.step` receives a timestep
   ``dt``. Examples commonly use ``frame_dt / substeps`` and call ``step`` in a
   substep loop. Smaller ``dt`` improves stability for stiff contacts, stiff
   drives, high velocities, and low mass or inertia. The cost is roughly
   proportional to the number of substeps.

Model scale, mass, and inertia
   Use meter-kilogram-second units. Large mass and inertia ratios make
   constraints harder to solve. Very small inertias combined with large drive
   stiffness can create large accelerations and unstable velocities.

Contact geometry
   Contact tuning cannot compensate for the wrong collision shape. Primitive
   contact is fastest. SDF and hydroelastic contacts are more expensive but can
   produce better force distribution for manipulation and non-convex geometry.
   See :ref:`Collisions`.

Contact reduction
   ``CollisionPipeline(reduce_contacts=...)`` controls the mesh/heightfield
   reduction every solver consumes. The opt-in
   ``CollisionPipeline(body_pair_reduction=...)`` reduction changes which contacts
   the solver sees and applies to built-in solvers consuming Newton contacts,
   like mesh/SDF reduction. Keep it off unless it lowers the
   measured step time, and check tipping and yaw behavior when it is on.

Contact material
   Shape material arrays such as :attr:`~Model.shape_material_mu`,
   :attr:`~Model.shape_material_mu_torsional`,
   :attr:`~Model.shape_material_mu_rolling`,
   :attr:`~Model.shape_material_ke`, and :attr:`~Model.shape_material_kd`
   affect different solvers differently. Author defaults through
   :attr:`~ModelBuilder.default_shape_cfg` before adding shapes, or edit the
   model arrays after finalization.

Drive and limit gains
   Joint drives use :attr:`~Model.joint_target_ke` and
   :attr:`~Model.joint_target_kd`. Joint limits use
   :attr:`~Model.joint_limit_ke` and :attr:`~Model.joint_limit_kd` where
   supported. Check :ref:`Joint feature support` (the table in
   ``docs/solvers/index.rst``) before assuming a solver uses a joint feature.

Effort limits, target rates, armature, and friction
   Target rate limits are usually implemented in control code.
   Check :ref:`Joint feature support` for effort limits, velocity limits,
   armature, and friction rather than inferring support from the model arrays.
   Armature adds joint-space inertia and can lower the effective natural
   frequency of a drive, but it changes the physical model and should be
   justified by actuator or gearbox data when possible. Solvers that evaluate
   Coriolis and centrifugal forces explicitly, such as
   :class:`~newton.solvers.SolverFeatherstone`,
   :class:`~newton.solvers.SolverSteel` and the ``"euler"`` and
   ``"implicitfast"`` integrators of :class:`~newton.solvers.SolverMuJoCo`,
   can gain energy numerically when joint speeds are high relative to ``dt``,
   such as a freely swinging chain whose tip whips around. Scaling every link's
   mass by one factor leaves this error unchanged only when joint armature,
   damping and drive gains scale with it; fixed values change relative to the
   link inertia and so change the response. A smaller ``dt`` reduces the error.
   Armature can improve stability when it is large relative to the link
   inertia, with the caveat above; validate it over the intended trajectory and
   duration. More solver iterations do not address this unconstrained
   integration error.

Collision frequency
   When the solver consumes contacts from :class:`~newton.CollisionPipeline`,
   call ``pipeline.collide`` every substep while debugging contact chatter,
   excess penetration, or a weak grasp. This removes stale pipeline contacts as
   a variable. Solver-internal collision detection, including MuJoCo contacts
   and VBD particle self-contact, uses separate knobs.

   Once the behavior is acceptable, try colliding every N substeps to reduce
   collision cost. Use the largest interval that preserves the required
   behavior. Fast motion and changing contact configurations usually need more
   frequent updates. See :ref:`collision-frequency-in-the-simulation-loop` for
   loop patterns.

   For rigid contacts with fast motion, consider the experimental
   :class:`CollisionSubstepScheduler` instead of a fixed collision interval.
   It preserves velocity-guided speculative contacts and refreshes them based on
   observed shape velocity changes, travel, and the maximum refresh interval.
   Rotating shapes and observed velocity changes require one-substep prediction
   horizons; gravity and impacts may require checks every substep. It preserves
   every solver substep.
   See :ref:`tuning-adaptive-collision-detection` for
   configuration, solver requirements, overflow diagnostics, and the limits of
   this alternative to full continuous collision detection.

Solver-Specific Knobs
---------------------

Only tune parameters that exist on the solver you are using. Do not copy option
names from another solver or an external simulator. The notes about example
usage are based on tracked files under ``newton/examples``; they show where the
repository examples spend tuning effort, not a shared solver API.

.. list-table::
   :header-rows: 1
   :widths: 22 44 34

   * - Solver
     - Primary Newton knobs
     - Notes
   * - :class:`~newton.solvers.SolverMuJoCo`
     - ``iterations``, ``ls_iterations``, ``solver``, ``integrator``, ``cone``,
       ``jacobian``, ``impratio``, ``tolerance``, ``ls_tolerance``,
       ``ccd_iterations``, ``ccd_tolerance``, ``sdf_iterations``,
       ``noslip_iterations``, ``noslip_tolerance``,
       ``nconmax``, ``njmax``, ``use_mujoco_contacts``,
       ``enable_multiccd``, ``disable_contacts``, ``use_mujoco_cpu``.
     - Uses MuJoCo or MuJoCo Warp semantics. Newton's constructor supports the
       listed options, not every option from external MuJoCo documentation.
       Examples most often tune ``iterations``, ``ls_iterations``, ``solver``,
       ``integrator``, ``cone``, ``impratio``, ``nconmax``, ``njmax``, and
       ``use_mujoco_contacts``.
   * - :class:`~newton.solvers.SolverXPBD`
     - ``iterations``, ``soft_body_relaxation``, ``soft_contact_relaxation``,
       ``joint_linear_relaxation``, ``joint_angular_relaxation``,
       ``joint_linear_compliance``, ``joint_angular_compliance``,
       ``rigid_contact_relaxation``, ``rigid_contact_con_weighting``,
       ``angular_damping``, ``enable_restitution``.
     - More iterations reduce residual positional constraint error. Relaxation
       and compliance change convergence and apparent stiffness. XPBD does not
       use armature, joint friction, effort limits, or velocity limits.
       Examples mostly tune ``iterations`` and ``rigid_contact_relaxation``.
   * - :class:`~newton.solvers.SolverVBD`
     - ``iterations``, ``friction_epsilon``,
       ``dat_conservative_bound_relaxation``, ``rigid_contact_history``,
       ``rigid_body_contact_buffer_size``,
       ``rigid_body_particle_contact_buffer_size``,
       ``rigid_joint_linear_ke``, ``rigid_joint_angular_ke``,
       ``rigid_joint_linear_kd``, ``rigid_joint_angular_kd``,
       ``integrate_with_external_rigid_solver``,
       ``particle_contact_initialization``,
       ``particle_enable_self_contact``, ``particle_self_contact_margin``,
       ``particle_self_contact_gap``,
       ``particle_vertex_contact_buffer_size``,
       ``particle_edge_contact_buffer_size``,
       ``collision_frequency``, ``collision_frequency_type``,
       ``rigid_soft_enable_dat``,
       ``rigid_soft_dat_use_interval_arithmetic``,
       ``rigid_soft_contact_use_log_barrier``,
       ``particle_edge_parallel_epsilon``, ``particle_enable_tile_solve``,
       ``particle_topological_contact_filter_threshold``,
       ``particle_rest_shape_contact_exclusion_radius``.
     - Rigid contacts, structural joints, drives, and limits use the unified
       finite-material compliant ALM formulation. Authored stiffness determines
       physical compliance; :class:`~newton.solvers.SolverVBD` selects the
       numerical ALM conditioning parameters internally.

       Optional numeric contact warm-starting with
       ``rigid_contact_history=True`` requires
       ``CollisionPipeline(contact_matching="latest")`` or ``"sticky"``.
       SolverVBD uses match indices only for numeric warm-starting; contact
       geometry remains owned by the collision pipeline. Contact history is
       cross-replay-persistent state, so it must always be pre-allocated
       before graph capture on any device; otherwise SolverVBD raises a
       ``RuntimeError``. Construct :class:`~newton.CollisionPipeline` before
       :class:`~newton.solvers.SolverVBD` so contact history is pre-allocated,
       or run one uncaptured solver step before capture. Ordinary contact
       buffers can still grow on demand during graph capture on CPU and on
       CUDA with the memory pool enabled; only CUDA capture without a memory
       pool requires that they also be pre-allocated. Buffer sizes that are
       too small can drop contacts; sizes that are too large cost memory and
       performance. Examples commonly tune
       ``iterations``, particle self-contact margin and gap, particle
       contact buffers and filters, ``collision_frequency`` / ``collision_frequency_type``,
       ``particle_enable_tile_solve``, ``rigid_body_contact_buffer_size``,
       ``rigid_body_particle_contact_buffer_size``, and
       ``rigid_contact_history``.

       ``rigid_soft_enable_dat=True`` requires a solver-owned
       :class:`~newton.CollisionPipeline` with a positive minimum rigid-soft
       query radius and is not supported with
       ``integrate_with_external_rigid_solver=True``; the ``RIGID`` collision
       slot may not be ``NONE``. ``dat_conservative_bound_relaxation`` (shared with
       soft self-contact) must lie in ``(0, 1)`` and scales the per-detection
       motion budget.
       ``rigid_soft_dat_use_interval_arithmetic`` (Stage-2 prefix certification)
       is experimental; the default path already relies on the module's interval
       derivative bound. See
       :ref:`Tuning VBD` for the VBD-specific tuning page.
   * - :class:`~newton.solvers.SolverFeatherstone`
     - ``update_mass_matrix_interval``, ``use_tile_gemm``, ``fuse_cholesky``.
     - This semi-implicit articulated solver is tuned mainly through ``dt``,
       contact materials, drive gains, joint limits, and armature. Large stiffness
       generally requires smaller ``dt``. Examples use
       ``update_mass_matrix_interval`` when articulation dynamics are coupled
       with cloth or soft-body work.
   * - :class:`~newton.solvers.SolverSteel`
     - ``solve_mode``, ``iterations``, ``baumgarte``, ``cfm``, ``relaxation``,
       ``update_mass_matrix_interval``, ``enable_joint_limits``,
       ``joint_limit_activation_gap``, ``enable_joint_friction``,
       ``enable_joint_velocity_limits``, ``velocity_limit_activation_fraction``,
       ``articulation_constraint_max``, ``free_body_constraint_max``,
       ``propagation_constraint_max``, ``warn_constraint_overflow``,
       ``drive_mode``, ``drive_stiffness_theta``,
       ``fuse_joint_velocity_limits``, ``enable_bilateral_preelimination``,
       ``bilateral_preelimination_include_mimics``, ``friction_anchor_beta``,
       ``reuse_kinematics``,
       ``contact_regularization``, ``velocity_iterations``,
       ``contact_warmstart``, ``restitution_velocity_threshold``,
       ``contact_friction_scale``, ``contact_friction_position_iterations``,
       ``enable_restitution``,
       ``contact_speculative_scale``, ``contact_gap_gate``,
       ``contact_torsion_device``,
       ``contact_compliance``, ``parallel_tree``, ``enable_sleeping``,
       ``sleep_linear_threshold``, ``sleep_angular_threshold``,
       ``sleep_motion_threshold``, ``sleep_quiet_time``, ``sleep_skip_constraints``,
       ``articulated_contact_response``, ``propagation_same_articulation_rows``,
       ``propagation_cached_response``, ``propagation_cached_response_body_max``,
       ``propagation_color_order``,
       ``contact_shared_anchor``, ``contact_friction_shared_anchor``,
       ``row_watermark``, ``row_schedule``, ``use_parallel_streams``,
       ``double_buffer``, ``friction_mode``, ``nesterov_momentum``.
     - Experimental. The solve is matrix-free; ``solve_mode`` selects its
       Gauss-Seidel sweep order: ``"serial"`` (the default) sweeps each world's rows
       in order, ``"colored"`` solves the propagation contact rows in parallel
       batches (see below). On CPU both modes run world-serial portable kernels;
       contact torsion, contact compliance, joint friction, the non-default
       ``friction_mode`` values, ``nesterov_momentum`` and sleeping with
       ``solve_mode="colored"`` require CUDA.
       Joint limits are enforced only with ``enable_joint_limits=True`` (off by
       default; the default warns at construction when a simulated DOF has a
       finite limit, and ``enable_joint_limits=False`` silences it). Joint friction (:attr:`~newton.Model.joint_friction`, for
       example from MJCF ``frictionloss``) is enforced only with
       ``enable_joint_friction=True`` (off by default). A positive per-DOF
       ``steel:joint_friction_load_coefficient`` adds the joint friction law of
       PhysX articulations before PhysX 5.6, a bound that grows with the force
       and torque the joint transmits.
       The solver sets up this load term only if some coefficient is positive
       at construction; to randomize coefficients after construction, make at
       least one positive before creating the solver.
       Contacts and joint limits are hard
       constraints solved by projected Gauss-Seidel, so contact ``ke`` / ``kd``
       are not used; more ``iterations`` reduce residual penetration and
       slip, and ``baumgarte`` sets how much position error is corrected per
       step. A per-body ``steel:rigid_body_max_depenetration_velocity`` [m/s]
       bounds that correction velocity only for penetrating non-compliant
       contacts on free bodies and articulation links; joint limits and
       compliant contacts remain unbounded. A contact takes the smaller
       positive value of its two bodies; zero sets no bound, so a contact is
       unbounded when neither body has a positive value. Friction acts through persistent patches by
       default (``friction_anchor_beta``), which hold static loads without creep;
       ``friction_anchor_beta=0`` selects point friction. A small
       ``contact_regularization`` (for example ``0.02``) makes the
       normal-force split of redundant contacts unique and helps stacks hold at
       low iteration counts, at the cost of a small resting sag; it requires
       the default ``friction_mode``.
       ``velocity_iterations`` remove the velocity that position correction
       adds, and ``contact_warmstart`` (with contact matching in the
       :class:`~newton.CollisionPipeline`) reuses the previous step's
       impulses. ``contact_gap_gate`` and ``contact_speculative_scale`` bound
       the work and the closing allowance of speculative contacts.
       The opt-in ``nesterov_momentum`` accelerates the serial sweep with
       Nesterov momentum and restart, which can reduce the ``iterations``
       needed on stacks, large mass ratios and long chains. Velocity-limit rows
       are not extrapolated, so measure convergence on the scene before
       lowering ``iterations``. It requires
       ``articulated_contact_response="immediate"`` and
       ``row_schedule="interleaved"``, and every world then runs the general
       sweep with dense factors; the specialized sparse-factor, diagonal,
       articulation-local and paired-factor solves are skipped.
       Experimental contact torsion adds spin friction to the contacts of
       articulated bodies whose shapes carry a positive
       ``steel:min_torsional_patch_radius`` (imported from
       ``physxCollision:minTorsionalPatchRadius``) and a
       :attr:`~newton.ModelBuilder.ShapeConfig.friction_mode` with torsional
       friction, bounded by the shared
       Coulomb budget; the radius is an effective footprint (``2 R / 3`` for
       a uniformly loaded disk of radius ``R``). ``contact_torsion_device``
       prepares these rows on the device, which CUDA graph capture requires.
       Contacts with a mesh that has ``enable_surface_velocity`` drive the
       tangential surface velocity through the friction rows; contacts carry
       only a linear surface velocity per point, so the torsion rows treat a
       spinning surface as still and resist bodies co-rotating with it.
       Free-body contacts get experimental spin and rolling friction rows
       when either shape's ``ShapeFrictionMode`` enables torsional friction
       (spin, bounded by ``mu_torsional`` times the normal load) or rolling
       friction (bounded by ``mu_rolling`` times the normal load).
       The experimental ``contact_compliance`` option solves hydroelastic
       contacts with positive stiffness as implicit spring-dampers instead; it
       uses point friction and prepares its rows on the device, so a compliant
       step can be captured, and ``check_constraint_capacity()`` reports input
       a captured step rejected.
       Joint drives are integrated implicitly by default, which keeps large
       drive gains stable at ordinary ``dt`` but removes a share of the
       energy a drive stores every step, so a mechanism that flexes on impact
       and springs back rebounds low at large ``dt``.
       ``drive_stiffness_theta=0`` integrates the drive stiffness
       symplectically instead (damping stays implicit), as MuJoCo integrates
       position actuators, which removes that numerical damping of the
       stiffness and can improve rebound. For an undamped, unsaturated drive
       mode of constant ``w = sqrt(ke / m_eff)`` at fixed ``dt``, ``0``
       conserves a modified energy and needs ``w * dt < 2``. Intermediate
       values are stable for any ``dt`` at ``0.5`` or more and need
       ``w * dt < 2 / sqrt(1 - 2 * theta)`` below ``0.5``; while
       ``w * dt < 2 / (1 - theta)`` they decay the mode's oscillation envelope
       by ``1 / sqrt(1 + theta * (w * dt)^2)`` per step; above that bound two
       real eigenvalues set the response, which decays more slowly inside
       the stability bound and grows outside it. Damping, contacts and effort limits still change the
       energy, and these bounds do not cover a whole constrained mechanism.
       ``drive_mode="rows"`` solves
       them as PGS rows together with contacts and limits instead, and each
       driven DOF then uses one row of ``articulation_constraint_max``. By default
       ``articulation_constraint_max`` is sized from the model: the joint rows of the
       busiest world plus three rows (four with contact torsion) per contact of the
       collision pipeline's per-world estimate for the contacts that stay dense
       (each contact counts toward the world that solves it: its articulation's world,
       world 0 for a global articulation, whatever the worlds of its shapes),
       between 32 and 256 rows unless the joint rows alone need more. With the
       ``"immediate"`` response these are the contacts of articulated bodies. With
       ``"propagation"`` only contacts between two links of the same articulation stay
       dense, and contacts between different articulations use propagation rows; the
       estimate counts every contact between two articulated bodies, an upper bound
       when a world holds several articulations, and none when
       ``propagation_same_articulation_rows`` is set. Rows beyond
       ``articulation_constraint_max`` (articulated bodies),
       ``free_body_constraint_max`` (free bodies) or
       ``propagation_constraint_max`` (propagation rows, see below) per world
       are dropped and flagged in ``constraint_overflow`` (one entry per world
       and a final entry for global articulations); call
       ``check_constraint_capacity()`` at an observation boundary, and raise the
       capacity and reset the world when it reports a world; the error names
       the capacity to raise. To check a step
       without waiting for the steps queued after it, call
       ``snapshot_constraint_status()`` after that step and
       ``check_constraint_capacity(snapshot=True)`` later; check the last
       snapshot when you stop stepping. A reset retakes a checked snapshot and
       keeps an unchecked one, so its check still reports the steps before the
       reset. The same check
       reports a tree joint disabled through ``Model.joint_enabled`` after
       construction, which no capacity fixes: discard those steps' output,
       re-enable the joint and reset the world. Contacts of a
       dynamic global body, or a kinematic global articulation with joints,
       with another world's bodies cannot be solved and are flagged the same
       way; the constructor warns when a model allows them. Per-body angular
       damping and free-body velocity bounds are model attributes registered by
       ``register_custom_attributes()``. Passive joint springs
       (:ref:`passive-joint-springs`) act explicitly on REVOLUTE, PRISMATIC and
       D6 DOFs, so a stiff spring needs roughly
       ``dt * sqrt(stiffness / m_eff) < 2``, unlike the implicit drives.
       Mimic joints and loop-closing BALL, REVOLUTE, and FIXED
       joints are bilateral rows that converge with ``iterations`` like the
       other rows; ``enable_bilateral_preelimination`` eliminates them before
       the sweep with a regularized Schur complement, which keeps closed chains
       nearly closed at low iteration counts. The regularization leaves a small
       residual (it is not exact elimination), and an unsupported articulation
       disables elimination for the whole solver with a warning. On CUDA,
       branched articulations of one shared
       topology select sparse mass factors automatically from the model's
       structure when contacts use hard point friction or persistent friction
       patches and the configuration meets the conditions in the
       :class:`~newton.solvers.SolverSteel` docstring, not from a performance
       estimate (depending on the topology and the world count they can be
       faster or markedly slower); warm-started contacts
       (``contact_warmstart=True``), a finite ``contact_friction_gap_max``,
       ``nesterov_momentum``, shapes with a positive restitution coefficient
       and a world count whose sparse rows would pass 2**31 - 1 elements
       keep the dense factors;
       ``parallel_tree`` traverses independent tree branches in parallel and is
       worth measuring on broad trees such as hands and on articulations with
       many loop closures, whose spanning tree it traverses. The opt-in
       ``reuse_kinematics`` (off by default) carries the kinematics a step
       publishes into the next step on CUDA when none of the restrictions in
       the option's docstring apply (gradients, joint velocity limits, sleeping,
       the parallel tree, a joint whose parent body belongs to another
       articulation, a joint listed before its parent body's joint;
       world-parented joints still carry); the attribute reports whether it
       runs, and a
       caller that writes joint or body state in place between steps then calls
       ``notify_state_changed`` or ``reset`` with a world mask. The
       experimental ``enable_sleeping`` freezes settled, supported islands of
       articulations and skips their rows and dynamics until a force, state
       change, contact with a moving body or a tangentially moving mesh
       surface, reset or model notification wakes them; it saves work on
       scenes where many objects rest, and costs a few extra launches per
       step when nothing sleeps. By default an island sleeps once its bodies' speeds, checked
       at the end of each step, stay within both thresholds for
       ``sleep_quiet_time``. Articulations with nonzero drive gains or passive
       springs (nonzero ``joint_stiffness`` on a PRISMATIC, REVOLUTE or D6 tree
       joint) stay awake at any speed, even when the spring is unloaded. With
       the default contact order the residual motion of a resting stack can
       keep it awake; a deterministic contact order
       (``CollisionPipeline(deterministic=wp.DeterministicMode.RUN_TO_RUN)``) may reduce that motion, and
       when angular motion is the limiting condition a larger
       ``sleep_angular_threshold``, such as 0.3 rad/s, lets islands sleep with
       more residual motion. It also puts to sleep bodies that genuinely turn
       slower than the threshold, such as a slowly spinning ball or a box
       turning on a slippery floor, so raise it only where such motion does not
       matter.

       For vibrating stacks, try ``enable_sleeping=True``, ``sleep_motion_threshold=0.0002`` and
       ``sleep_quiet_time=0.2``. For bodies with positive inverse mass this
       replaces the speed test with a displacement test. At each step the
       solver measures how far the material of each body has moved from its
       pose at the start of the quiet interval. Translation and rotation
       contribute to a single mass-weighted root-mean-square distance.
       A displacement of at least 0.2 mm at a step end restarts the island's timer.
       Smaller oscillations can settle while a slow, steady drift that covers
       0.2 mm at a sampled step end keeps the island awake.

       ``articulated_contact_response``
       selects how contacts of articulated bodies are solved: ``"immediate"`` rows of
       the generalized coordinates, or the ``"propagation"`` response,
       which solves them as body-space rows and propagates their impulses through each
       articulation tree. With ``"propagation"`` contact
       rows, free bodies included, share one family of ``free_body_constraint_max +
       articulation_constraint_max`` rows per world, or of ``propagation_constraint_max`` rows
       when that is set. Contacts between two links of one articulation stay dense rows of
       ``articulation_constraint_max`` unless ``propagation_same_articulation_rows`` is set.
       Setting ``propagation_constraint_max`` lets ``free_body_constraint_max`` shrink to the
       free-body velocity-limit rows, the only free-body rows this response keeps.
       ``solve_mode="colored"`` sweeps the propagation rows in parallel batches of contacts
       that share no responding body, which pays off on scenes with many contacts per world;
       it requires ``articulated_contact_response="propagation"``.
       ``propagation_cached_response`` replaces the per-iteration tree walk with cached
       per-body responses (on by default); which is faster depends on the model.
       ``propagation_color_order="longest_first"`` colors contacts with more rows first, which
       shortens the colored sweep when one body carries contacts with
       different row counts. The saving shrinks as the world count grows, and the changed
       order can converge more slowly on stacks at a fixed iteration count, so measure the
       full step at the target world count before switching.
       In large single CUDA worlds that group body pairs with
       ``propagation_grouped_pairs=True``, experimental
       ``propagation_color_order="compact"`` fills earlier colors with independent
       pairs to shorten the sweep. Check stack drift at the intended iteration
       count because this can reorder dependent contacts. Other schedules
       use the default contact order for this setting.
       For dense free-body stacks, experimental ``propagation_color_order="split"``
       processes nine compact colors in sequence, then solves all remaining pairs
       concurrently. Each body divides its mass among those pairs. Check drift and
       settling at the target iteration count, especially on high stacks. The
       parallel tail uses atomic velocity updates. With grouped CUDA scheduling,
       deterministic solves, articulated response, standalone joints, island
       scheduling, compliance and temporal iterations fall back to compact ordering.
       Without grouped CUDA scheduling, both orders use contact order.
       Both solve modes of
       ``"propagation"`` solve contact torsion with ``contact_torsion_device=True`` and
       ``velocity_iterations=0``. ``solve_mode="serial"`` rejects contact compliance with
       ``"propagation"``, and ``solve_mode="colored"`` accepts it without contact torsion, which
       rejects the hydroelastic contacts that compliance needs. The propagation response rejects
       loop-closing joints, and falls back from bilateral pre-elimination to iterative mimic rows
       with a warning.
       ``solve_mode="colored"`` supports sleeping, with or without contact compliance, leaving
       sleeping articulations out of its trees, and the ``friction_mode`` values other than
       ``"fixed_normal"``, which it applies to the articulated contacts on its propagation rows as
       well. ``"propagation"`` with ``solve_mode="serial"`` rejects sleeping and requires
       ``"fixed_normal"``.
       ``use_parallel_streams`` overlaps the work of articulation-size groups and
       ``double_buffer`` clears a step's buffers on a side stream, without changing
       results; measure the full step before relying on them.
       If you are porting a PhysX or Isaac Lab scene, start from Skild's
       `porting-from-PhysX guide <https://steel.skild.ai/guides/porting-from-physx/>`_,
       which covers attribute mapping, solver option equivalents, what
       differs and a migration procedure (see :doc:`/solvers/steel` for
       the other Skild resources).
   * - :class:`~newton.solvers.SolverSemiImplicit`
     - ``angular_damping``, ``joint_attach_ke``,
       ``joint_attach_kd``, ``enable_tri_contact``.
     - There is no iteration parameter. For instability, reduce ``dt``, reduce
       stiffness, add damping, or use a solver with an implicit or iterative
       constraint formulation. Examples mostly use constructor defaults; one
       tracked example disables triangle contact with ``enable_tri_contact``.
   * - :class:`~newton.solvers.SolverStyle3D`
     - :class:`~newton.solvers.SolverStyle3D.Config`, including ``iterations``,
       ``linear_iterations``, ``affine_rigidity_ratio``, ``joint_stiffness_ratio``,
       ``augmented_lagrangian_rho_scale``, ``drag_spring_stiff``,
       and ``enable_mouse_dragging``.
       The public ``solver.config`` object can be edited between steps, and the
       updated values take effect on the next step. Recapture CUDA graphs after
       changing the configuration.
     - Cloth material stiffness is usually authored when calling
       :mod:`newton.solvers.style3d` helper functions. Examples tune
       ``Config.iterations`` and keep interaction-specific drag knobs
       separate from material stiffness. For affine bodies,
       ``affine_rigidity_ratio`` controls the SO(3) penalty relative to mean
       directional inertia. ``joint_stiffness_ratio`` scales structural joint
       and limit penalties. ``augmented_lagrangian_rho_scale`` controls the
       augmented terms for both rigidity and joints. Set it to zero for
       penalty-only constraints. Rigid contacts use shape material coefficients.
       Particle-rigid contacts use ``Model.soft_contact_ke``, ``soft_contact_kd``,
       and ``soft_contact_mu``. In ``Dynamics.ALL``, they also use
       ``soft_contact_kf``. See :doc:`/solvers/style3d` for formulas and mixing
       rules.
       The original constructor keyword options and solver attribute aliases
       are deprecated as of Newton 1.8. Use ``Config`` and ``solver.config`` instead.
       Deprecated constructor options cannot be combined with an explicit ``config``.
   * - :class:`~newton.solvers.SolverKamino`
     - :class:`~newton.solvers.SolverKamino.Config`, including
       ``dynamics_solver`` (``"padmm"``, ``"scc"``, or ``"lox"``),
       ``sparse_jacobian``, ``sparse_dynamics``, ``use_fk_solver``,
       ``constraints``, ``dynamics``, ``padmm``, ``scc``, ``lox``, ``fk``,
       ``rotation_correction``, and ``integrator``.
     - Experimental. See :doc:`/solvers/kamino` for choosing a dynamics solver,
       constraint recovery and contact or limit compliance, and backend
       settings. Select ``dynamics_solver`` when constructing the ``Config`` so
       dependent defaults initialize consistently. Examples construct and pass
       a ``Config`` object, often with ``Config.from_model``.

Drive Gain Sanity Checks
------------------------

Very stiff drives can destabilize a simulation even when the solver is correct.
Use hardware specifications when available. If not, start with conservative
gains and increase gradually.

For a rough drive check, define these variables before choosing gains:

.. list-table::
   :header-rows: 1
   :widths: 18 50 32

   * - Symbol
     - Meaning
     - Typical units
   * - :math:`k`
     - Drive stiffness.
     - :math:`N/m` for prismatic drives;
       :math:`N\cdot m/rad` for revolute drives.
   * - :math:`d`
     - Drive damping.
     - :math:`N\cdot s/m` for prismatic drives;
       :math:`N\cdot m\cdot s/rad` for revolute drives.
   * - :math:`m_{\mathrm{eff}}`
     - Effective mass moved by a prismatic drive.
     - :math:`kg`
   * - :math:`I_{\mathrm{eff}}`
     - Relevant effective inertia about the revolute joint axis.
     - :math:`kg\cdot m^2`
   * - :math:`\omega_n`
     - Approximate natural angular frequency.
     - :math:`rad/s`
   * - :math:`\zeta`
     - Approximate damping ratio.
     - dimensionless

For a prismatic drive, estimate:

.. math::

   \omega_n \approx \sqrt{k / m_{\mathrm{eff}}}

For a revolute drive, estimate:

.. math::

   \omega_n \approx \sqrt{k / I_{\mathrm{eff}}}

The damping ratio can be estimated as:

.. math::

   \zeta \approx d / (2 \sqrt{k m_{\mathrm{eff}}})

for a prismatic drive, or:

.. math::

   \zeta \approx d / (2 \sqrt{k I_{\mathrm{eff}}})

for a revolute drive. Treat these as order-of-magnitude checks, not exact
system identification. There is no universal safe threshold for the
dimensionless product :math:`\omega_n \Delta t`; rather than tune to a fixed
number, run a bounded ``dt`` (or stiffness) sweep and watch for instability. If
:math:`\omega_n \Delta t` grows, reduce ``dt``, reduce stiffness, add physically
justified armature, or switch to a solver/formulation that better matches the
problem.

For grippers and manipulation, set actuator limits before increasing gains:

- Use the real actuator's maximum force or torque when known.
- Clamp target velocity or rate-limit target changes when targets jump far
  from the current joint state.
- Test several object sizes and contact configurations in an isolated grasp
  scene before tuning the full task.
- Prefer better contact geometry over extreme stiffness when the object twists,
  rocks, or slips due to sparse contacts.

.. _contact-stiffness-sanity-checks:

Contact Stiffness Sanity Checks
-------------------------------

A similar force-space spring-damper check is useful for contact stiffness when
the active solver interprets :attr:`~Model.shape_material_ke` and
:attr:`~Model.shape_material_kd` as contact stiffness and damping. This check is
most direct for penalty-style contacts. Solver-specific mappings, such as
MuJoCo contact parameters, can change the interpretation of stiffness and
damping. In VBD, finite ALM iterations and contact-history warm-starting
affect the observed response. Define:

.. list-table::
   :header-rows: 1
   :widths: 18 50 32

   * - Symbol
     - Meaning
     - Newton source
   * - :math:`k_{\mathrm{n}}`
     - Normal contact stiffness :math:`N/m`.
     - Commonly :attr:`~Model.shape_material_ke` or
       :attr:`~ModelBuilder.ShapeConfig.ke`.
   * - :math:`d_{\mathrm{n}}`
     - Normal contact damping :math:`N\cdot s/m`.
     - Commonly :attr:`~Model.shape_material_kd` or
       :attr:`~ModelBuilder.ShapeConfig.kd`.
   * - :math:`m_{\mathrm{eff}}`
     - Effective scalar mass seen along the contact normal :math:`kg`. Prefer a
       solver- or Jacobian-derived value. For two free bodies with purely
       translational normal motion, use their reduced mass.
     - Derived from the contact Jacobian and inverse mass matrix, or approximated
       from the two free-body masses.
   * - :math:`\omega_n`
     - Approximate normal contact natural angular frequency :math:`rad/s`.
     - Derived from :math:`k_{\mathrm{n}}` and :math:`m_{\mathrm{eff}}`.
   * - :math:`\zeta_{\mathrm{n}}`
     - Approximate normal contact damping ratio.
     - Derived from :math:`k_{\mathrm{n}}`, :math:`d_{\mathrm{n}}`, and
       :math:`m_{\mathrm{eff}}`.

Then estimate:

.. math::

   m_{\mathrm{eff}} = \left(\frac{1}{m_1} + \frac{1}{m_2}\right)^{-1}

for the two-free-body translational case. The lighter body mass is an upper
bound only for this approximation: it overestimates :math:`m_{\mathrm{eff}}`
and underestimates :math:`\omega_n`, which can make a timestep/stiffness
combination appear safer than it is.

For a scalar contact row with Jacobian :math:`J` and generalized mass matrix
:math:`M`, the principled quantity is conceptually
:math:`m_{\mathrm{eff}} = (J M^{-1} J^T)^{-1}` when that inverse exists.
Rotational inertia, contact-point offset, articulation, and other active
constraints change this value; the lighter body or subtree mass is not a general
bound for those systems. If a Jacobian-derived value is unavailable, label the
estimate as coarse and verify it with a bounded timestep/stiffness sweep and an
explicit safety margin rather than a universal numeric factor.

.. math::

   \omega_n \approx \sqrt{k_{\mathrm{n}} / m_{\mathrm{eff}}}

.. math::

   \zeta_{\mathrm{n}} \approx d_{\mathrm{n}} / (2 \sqrt{k_{\mathrm{n}} m_{\mathrm{eff}}})

Use this to catch obviously over-stiff contact settings before running large
scenes. There is no universal safe threshold for :math:`\omega_n \Delta t`; use
a bounded sweep rather than a fixed cutoff. If it grows large enough to threaten
stability, lower :math:`k_{\mathrm{n}}`, increase damping within reason, reduce
``dt``, or choose a solver and contact representation that can handle the desired
stiffness. For
torsional or rolling contact effects, the same idea applies with effective
inertia instead of effective mass, but the exact parameter mapping is
solver-dependent.

Contact Tuning
--------------

Use this sequence for contact-heavy scenes:

1. Verify geometry and contact normals with visualization.
2. Check that contact margins and gaps are appropriate for the scene scale.
3. Choose the simplest contact representation that reproduces the needed
   behavior. Prefer primitives first, then a convex hull or convex decomposition.
   When task-relevant non-convex geometry remains, attach a precomputed SDF to
   the triangle mesh and choose a resolution that preserves the necessary
   features. Treat live BVH triangle-mesh collision without an SDF as a fallback,
   not the default production path: its cost scales with mesh complexity,
   triangle winding matters, and it does not support hydroelastic contact.
   Benchmark task behavior and cost, and remove collision geometry from parts
   that never make relevant contact. See :ref:`Mesh Collisions`.
4. Set friction coefficients to realistic values before raising stiffness.
5. Increase contact stiffness only while ``dt`` and solver convergence can
   support it.
6. Add damping to reduce bounce or oscillation.
7. Increase solver-specific convergence work if available.
8. For contacts generated by :class:`~newton.CollisionPipeline`, refresh them
   every substep as a sanity check. If that helps, use the every-N pattern in
   :ref:`collision-frequency-in-the-simulation-loop` to find an acceptable
   performance and behavior tradeoff.

Common mistakes:

- Raising ``shape_material_ke`` while keeping a large ``dt``.
- Using a detailed visual mesh as a collision mesh when a primitive, convex
  decomposition, SDF, or hydroelastic representation would be more stable.
- Tuning friction before confirming contacts are generated at the expected
  locations.
- Ignoring contact buffer overflow warnings or symptoms.
- Disabling self-collision globally instead of identifying the specific
  unintended colliding pair.

Performance Tradeoffs
---------------------

.. list-table::
   :header-rows: 1
   :widths: 28 36 36

   * - Change
     - Usually improves
     - Usually costs
   * - Reduce ``dt`` or increase substeps
     - Stability, contact accuracy, drive stability
     - Runtime
   * - Increase solver iterations
     - Constraint convergence where supported
     - Runtime
   * - Tighten solver tolerance
     - Accuracy where supported
     - Runtime, sometimes little benefit after convergence plateaus
   * - Increase contact stiffness
     - Penetration resistance
     - Stability margin, may require smaller ``dt``
   * - Increase contact damping
     - Bounce and oscillation control
     - Responsiveness, possible overdamping
   * - Use SDF or hydroelastic contacts
     - Complex contact geometry and manipulation fidelity
     - Collision cost and setup cost
   * - Refresh contacts less often
     - Collision performance
     - Contact accuracy for fast or changing contact configurations
   * - Add armature
     - Drive stability and lower effective natural frequency
     - Physical model fidelity if not actuator-justified
   * - Clamp or rate-limit commands
     - Stability and physical realism
     - Tracking performance if clamps or rates are too restrictive
