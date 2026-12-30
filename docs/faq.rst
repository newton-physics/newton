.. SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
.. SPDX-License-Identifier: CC-BY-4.0

Frequently Asked Questions (FAQ)
================================

This FAQ answers general questions about Newton and common questions about
choosing a solver, building models, and avoiding pitfalls in simulations.
The answers are brief and link to the detailed guides; for step-by-step
diagnosis, start with :ref:`Simulation Tuning`. For other technical questions,
see `GitHub Discussions <https://github.com/newton-physics/newton/discussions>`_.

.. contents:: Sections
   :local:
   :depth: 1

About Newton
------------

What is Newton?
~~~~~~~~~~~~~~~

Newton is an open-source, GPU-accelerated physics simulation engine for robotics and simulation research, built on `NVIDIA Warp <https://github.com/NVIDIA/warp>`_.

Newton is an umbrella project that brings many physics solvers together, including `MuJoCo Warp <https://github.com/google-deepmind/mujoco_warp>`_, Kamino, Steel, VBD, implicit MPM, Style3D, Featherstone, and XPBD. Around the solvers, it provides a modular, extensible toolbox for building simulators: shared model and state abstractions, OpenUSD, MJCF, and URDF import, collision detection, sensors, and viewers. Solvers that support a scene can be swapped, or coupled in one simulation. See the :doc:`solvers guide <solvers/index>`.

Newton is a `Linux Foundation <https://www.linuxfoundation.org/>`_ project initiated by `Disney Research <https://www.disneyresearch.com/>`_, `Google DeepMind <https://deepmind.google/>`_, and `NVIDIA <https://www.nvidia.com/>`_. The project is community-built and maintained under the permissive `Apache-2.0 license <https://github.com/newton-physics/newton/blob/main/LICENSE.md>`_.

What is the difference between Warp and Newton?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

`Warp <https://github.com/NVIDIA/warp>`_ is a Python framework for writing high-performance, differentiable GPU kernels for physics simulation and spatial computing. Newton is a full physics engine built on Warp that adds high-level simulation APIs, interchangeable solvers, and asset I/O for robotics.

Does Newton support coupling of solvers for multiphysics or co-simulation?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Yes. Newton provides an experimental coupled-solver framework for partitioning a
shared :class:`Model` across multiple solvers. It supports two-way proxy
coupling through virtual bodies or particles, and symmetric ADMM coupling for
joints, particle-body attachments, and frictional contacts. See
:doc:`Coupled Solvers <concepts/coupling>` for the architecture, examples,
solver-specific behavior, and current limitations.

Does Newton support MuJoCo simulation?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Newton leverages `MuJoCo Warp <https://github.com/google-deepmind/mujoco_warp>`_ as a key solver, which is a reimplementation of MuJoCo in Warp for GPU acceleration, developed and maintained by Google DeepMind and NVIDIA.

Newton can import assets in MJCF, URDF, and OpenUSD formats, making it compatible with MuJoCo at both asset and solver levels.

Is Newton exposed and accessible in Isaac Lab and Isaac Sim?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Yes, an experimental Newton integration is available in Isaac Lab and under active development. Initial training environments include quadruped and biped locomotion, and basic manipulation. Read more on `the integration <https://isaac-sim.github.io/IsaacLab/main/source/experimental-features/newton-physics-integration/index.html>`_.

Newton integration with Isaac Sim as a physics backend is under development.

Is Newton a standalone framework?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Yes, Newton and its modern Python API can be used as a standalone simulation framework. See the :doc:`api/newton` or the `Quickstart Guide <https://github.com/newton-physics/newton?tab=readme-ov-file#quickstart>`_ for more information.

How can I visualize and debug Newton simulations?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Newton's viewers support live inspection, explicit contact and diagnostic
overlays, timeline inspection, and persistent state-snapshot recording with
visual playback. See :doc:`Viewers and Debugging <guide/visualization>` for
available workflows and their current capture limitations.

For rich real-time graphics, users commonly pair Newton with Isaac Lab, which provides advanced rendering. Users can also export simulation outputs to a time-sampled USD that can be visualized, for example, in `NVIDIA Omniverse <https://www.nvidia.com/en-us/omniverse/>`_ or `Isaac Sim <https://developer.nvidia.com/isaac/sim>`_.

How can I control Newton's console output?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Newton logs diagnostics through the standard :mod:`logging` module under the
``newton`` logger and emits warnings with the categories
:class:`~newton.NewtonWarning` and :class:`~newton.NewtonDeprecationWarning`. Without logging configuration, Newton prints
``INFO`` records to stdout and warnings and errors to stderr. To hide, route,
or filter this output, see :doc:`Logging and Warnings <guide/diagnostics>`.

How can I contribute to Newton?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Newton welcomes community contributions. Please see the `Contribution Guide <https://github.com/newton-physics/newton/blob/main/CONTRIBUTING.md>`_ and :doc:`guide/development` Guide for more information.

Can I use Newton to develop my own custom solver?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Yes, Newton is designed to be highly extensible, supporting custom solvers, integrators, and numerical methods within its modular architecture.

What is PhysX?
~~~~~~~~~~~~~~

`PhysX <https://github.com/NVIDIAGameWorks/PhysX>`_ is an open-source, multi-physics SDK that provides scalable simulation across CPUs and GPUs, widely used for industrial digital-twin simulation in Omniverse, and robotics simulation in Isaac Sim and Isaac Lab.

It features a unified simulation framework for reduced-coordinate articulations and rigid bodies, deformable bodies and cloth (FEM), fluids/particles (PBD), vehicle dynamics, and character controllers.

Will Newton replace PhysX?
~~~~~~~~~~~~~~~~~~~~~~~~~~

No, the two engines serve different primary goals: Newton targets robot learning and extensible multiphysics with differentiability, while PhysX focuses on industrial digital-twin simulation as a mature, multi-platform real-time physics SDK that is actively maintained and updated.

Isaac Lab's experimental Newton integration does not support PhysX, but Isaac Lab plans to continue supporting PhysX as a simulation backend.

Can PhysX work in Newton?
~~~~~~~~~~~~~~~~~~~~~~~~~

No. However, different approaches for supporting PhysX as a Newton solver option are under consideration.

I used ``warp.sim``. How do I move to Newton?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``warp.sim`` was a simulation module in Warp that predates Newton. It was removed in Warp 1.10. The :doc:`migration` maps its classes and functions to their Newton equivalents.

Choosing a Solver
-----------------

.. _faq-choose-solver:

Which solver should I use?
~~~~~~~~~~~~~~~~~~~~~~~~~~

Start from what you simulate: :ref:`choosing-a-solver` maps common tasks, such
as robot learning, cloth, sand, closed kinematic loops, and large single
worlds, to solvers. Then confirm the choice against the feature tables on the
same page, including experimental status and determinism. For scenes that need more than
one solver, see :ref:`faq-couple-solvers`.

.. _faq-couple-solvers:

How do I combine solvers, for example a robot with cloth or sand?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Do not let two solvers advance the same bodies or particles: each solver
advances every body or particle it simulates and generates its own contact
response, so shared entities are advanced twice. Use the experimental
:ref:`Coupled Solvers`, where each entry owns a disjoint set of bodies and
particles. For two-way coupling between
:class:`~newton.solvers.SolverImplicitMPM` and a rigid-body solver, see
:meth:`~newton.solvers.SolverImplicitMPM.collect_collider_impulses` and the
``mpm_twoway_coupling`` example.

.. _faq-switch-solver:

I switched solvers and the same model behaves very differently. Why?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Solvers read different subsets of the model and interpret some fields
differently. For example:

- :class:`~newton.solvers.SolverXPBD` enforces joint limits as hard constraints
  and ignores ``joint_limit_ke`` and ``joint_limit_kd``.
- :class:`~newton.solvers.SolverXPBD` and :class:`~newton.solvers.SolverVBD`
  ignore passive :attr:`~newton.Model.joint_damping`, which the URDF importer
  fills from ``<dynamics damping>`` by default.
- Joint armature, joint friction, effort limits, and ``restitution`` are read
  by some solvers only.
- Solvers combine the friction of two contacting shapes differently (see
  :ref:`faq-contact-params`).

Treat a solver change as porting the model: check :ref:`Joint feature support`
and :ref:`Contact material support`, then follow :ref:`solver-backend-changes`.

Why are ``joint_q`` and ``joint_qd`` not updated after stepping?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Maximal-coordinate solvers such as :class:`~newton.solvers.SolverXPBD` and
:class:`~newton.solvers.SolverVBD` integrate body poses and velocities. Call
:func:`newton.eval_ik` to recover joint coordinates from ``body_q`` and
``body_qd``. :class:`~newton.solvers.SolverSemiImplicit` updates only the
entries of revolute joints and the angular entry of D6 joints with exactly one
angular DOF, and keeps their winding across steps; writing
:func:`newton.eval_ik` output into them replaces the winding with wrapped
angles. Conversely, call :func:`newton.eval_fk` after writing joint
coordinates, before collision detection or stepping uses ``body_q``. See
:ref:`Articulation parameterization` and :ref:`FK-IK`.

What is ``use_mujoco_cpu=True`` for?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

It runs MuJoCo's C implementation instead of MuJoCo Warp. It simulates a single
world, always uses MuJoCo's collision detection, and its model notifications
cannot be captured in CUDA graphs. It is useful for checking whether a behavior
is specific to the GPU backend and for CPU-only determinism. Use the default
MuJoCo Warp backend for batched GPU simulation.

Building Models
---------------

Why is a body's mass not what I set?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Shapes contribute mass and inertia from their density, which defaults to
1000 kg/m³, on top of the mass passed to
:meth:`~newton.ModelBuilder.add_body`. Set the shape density to zero, or pass
``lock_inertia=True`` to keep the body's mass properties fixed. For URDF
imports, links with an ``<inertial>`` element use it, while links without one
get their mass from their collision shapes. Check
:attr:`~newton.Model.body_mass` and :attr:`~newton.Model.body_inertia` after
:meth:`~newton.ModelBuilder.finalize`. See :ref:`Specifying mass and inertia`.

Why does my ground or fixture fall?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:meth:`~newton.ModelBuilder.add_body` always creates a free-floating body, even
with ``mass=0``; its shapes then give it mass and it falls. For static geometry,
pass ``body=-1`` to the ``add_shape_*`` methods or use
:meth:`~newton.ModelBuilder.add_ground_plane`. To fix a body to the world,
create it with :meth:`~newton.ModelBuilder.add_link` and attach it with
:meth:`~newton.ModelBuilder.add_joint_fixed` and ``parent=-1``, then add the
joint to an articulation with :meth:`~newton.ModelBuilder.add_articulation`;
or make a root body kinematic (see :ref:`Kinematic links`).

Why are the indices or labels I stored wrong after ``add_builder`` or ``replicate``?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Indices returned by a sub-builder are local to that builder; after it is added
to a scene, offset them by the scene's counts at the time of the call. Copies
made by :meth:`~newton.ModelBuilder.replicate` keep the same labels unless you
pass ``label_prefixes``, so a first-match lookup such as
``model.body_label.index(label)`` finds only the first copy, while selection
views match all copies. See :ref:`World starts` and :doc:`concepts/selection`.

My URDF robot is frozen in a maximal-coordinate solver. Why?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

URDF files often contain massless links, such as a dummy root or sensor frames,
attached by fixed joints. In maximal-coordinate solvers such as
:class:`~newton.solvers.SolverXPBD`, every body is simulated separately, and a
body with zero mass is immovable, so it pins the bodies attached to it.
Generalized-coordinate solvers are less affected because fixed joints add no
degrees of freedom. Import with ``collapse_fixed_joints=True`` (or
``collapse_massless_fixed_root=True`` for a massless free root and the
massless fixed-joint chain attached to it) in
:meth:`~newton.ModelBuilder.add_urdf`, or give every dynamic body positive mass.
See :doc:`concepts/mass_inertia`.

My imported asset behaves differently than in MuJoCo or another simulator. Where do I start?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Compare the finalized :class:`~newton.Model` arrays (masses, inertias, joint
limits, gains, damping, contact materials) with the source asset before tuning:
importers may not support every feature, and units, defaults, and the up axis
may differ. With :class:`~newton.solvers.SolverMuJoCo`, pass ``save_to_mjcf`` to
inspect the converted model, or open it in the :ref:`mujoco-viewer`. See
:ref:`mujoco-unsupported-features` and the :ref:`mujoco-caveats` of the MuJoCo
solver, :doc:`concepts/usd_parsing`, and the "New Asset Import" template in
:ref:`Tuning MuJoCo`.

Changing Parameters at Runtime
------------------------------

.. _faq-runtime-edits:

I changed a parameter after ``finalize()`` and nothing happened. Why?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Builder edits after :meth:`~newton.ModelBuilder.finalize` do not reach the
:class:`~newton.Model`, and solvers cache data derived from the model. Edit the
``model`` arrays in place instead of assigning new arrays, then call
:meth:`~newton.solvers.SolverBase.notify_model_changed` with the matching
:class:`~newton.ModelFlags`; :meth:`~newton.Model.get_attribute_notify_flags`
returns them. If no flag covers an attribute, recreate the solver. Some model
arrays, such as :attr:`~newton.Model.joint_target_q`, only initialize new
:class:`~newton.State` or :class:`~newton.Control` objects; edit the copy in your
existing objects instead. See :ref:`Runtime model updates`.

To make sure an edit takes effect, set it to an extreme value once and check
that the behavior changes grossly. A flat parameter sweep usually means that the
edit never reached the solver.

Can I edit ``solver.mjw_model`` or ``solver.mj_model`` directly?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Avoid it. :class:`~newton.solvers.SolverMuJoCo` overwrites fields of
``mjw_model`` from the :class:`~newton.Model` whenever a notification covers
them, so direct writes can be lost silently. On the MuJoCo Warp backend,
``mj_model`` is only a host-side template that stepping does not read. Edit the
:class:`~newton.Model` instead (see :ref:`faq-runtime-edits`).

My per-world parameter edits only affect the first world. Why?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Model arrays hold the entities of all worlds, so a first-match lookup that
ignores the world, such as ``model.body_label.index(label)``, finds the first
world's entry. Index per world using the world
start arrays, or use the :doc:`concepts/selection`. Check edits by printing the
array per world, and compare one world alone with the same world in the batch.
See :ref:`World starts`.

Contacts and Friction
---------------------

Objects pass through each other or contacts are missing. What should I check?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Check, in this order:

1. Contacts are generated and reach the solver. Unless the solver owns its
   collision pipeline, call ``collide()`` on a state with current ``body_q`` and
   pass the resulting contacts to ``step()``; see :doc:`concepts/collisions`.
2. The shapes are allowed to collide: see :ref:`Collision Groups` and
   :ref:`Collision Filtering`.
3. The contact buffers are large enough. ``nconmax`` and ``njmax`` of
   :class:`~newton.solvers.SolverMuJoCo` are per world; size them for the busiest
   world and watch for overflow warnings. See
   :ref:`mujoco-solver-options-capacity`.
4. The collision geometry is what you expect. With MuJoCo's collision detection,
   non-convex meshes are convex-hulled (see :ref:`mujoco-caveats`); use Newton
   contacts with ``use_mujoco_contacts=False`` to keep the mesh shape.
5. Fast or thin objects need smaller time steps, a detection gap, or speculative
   contacts. See :ref:`tuning-adaptive-collision-detection` and
   :ref:`speculative-contacts`.

Why do I get so many contacts, or run out of contact memory?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Shapes without an explicit ``gap`` use the builder's ``rigid_gap``, which
defaults to 0.1 m, and a pair detects contacts within the sum of both gaps.
Whether these early contacts exert force before the surfaces touch depends on
the solver and its options, but they always fill buffers and cost solver work.
Lower ``gap`` per shape, or ``rigid_gap`` before adding shapes. See
:ref:`margin and gap semantics <margin-gap-semantics>`.

.. _faq-contact-params:

I changed friction or stiffness on an object and nothing happened. Why?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A contact combines the parameters of both shapes, and the rule depends on the
solver:

- :class:`~newton.solvers.SolverMuJoCo`: with ``use_mujoco_contacts=True``,
  an explicit contact pair, such as an MJCF ``<pair>``, overrides both shapes
  (see :ref:`mujoco-contact-pairs`).
  Otherwise, if one shape has a higher ``mujoco:geom_priority``, its friction,
  ``condim``, ``solref``, and ``solimp`` define the contact alone. At equal priority, friction and ``condim`` take the
  larger value of the two shapes. ``solref`` and ``solimp`` are averaged when
  both shapes use the standard (time constant, damping ratio) ``solref``
  format; if either uses the direct (negative) format, ``solref`` takes the
  component-wise minimum. Hydroelastic pressure contacts in force-space mode take their stiffness
  from the pressure law instead (see :ref:`Hydroelastic Contacts`).
  Lowering the smaller friction or stiffening the shape that loses the priority
  comparison has no effect.
- :class:`~newton.solvers.SolverVBD` uses the geometric mean of the two friction
  coefficients for rigid contacts, so zero friction on one shape removes
  friction for the pair.
- Most other solvers average the values of the two shapes.

Not every solver reads contact ``ke`` and ``kd``:
:class:`~newton.solvers.SolverXPBD` ignores them, and
:class:`~newton.solvers.SolverSteel` and :class:`~newton.solvers.SolverKamino`
use them only with contact compliance enabled (see
:ref:`Contact material support`). Edit the shape that decides the contact, and
check that the edit reached the solver (see :ref:`faq-runtime-edits`).

What do ``ke`` and ``kd`` mean for contacts, and why does stiffening stop helping?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The meaning depends on the solver; see :ref:`Contact material support`.
:class:`~newton.solvers.SolverMuJoCo` converts ``ke``/``kd`` to MuJoCo's
``solref`` time constant and damping ratio; the mapping depends on the shape's
solref mode and the contact path (see
:ref:`shape-material-contact-stiffness-and-damping` and
:ref:`mujoco-contact-solref-conversion`). In the legacy mapping, the time
constant is ``2 / kd``, so raising ``ke`` alone lowers the damping ratio and
makes contacts bouncier. With MuJoCo's default ``refsafe`` option and a
non-discrete integrator, time constants shorter than two time steps are
clamped, so stiffening at a fixed
damping ratio eventually has no effect; reduce the time step instead. See
:ref:`Tuning MuJoCo` and :ref:`contact-stiffness-sanity-checks`.

Objects bounce although restitution is zero. Why?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Only some solvers read ``restitution`` (see :ref:`Contact material support`);
:class:`~newton.solvers.SolverXPBD` applies it only with
``enable_restitution=True``. Elsewhere, a bounce comes from the contact's
stiffness and damping:

- :class:`~newton.solvers.SolverMuJoCo`: raise the contact damping toward
  critical damping; see :ref:`mujoco-make-harder-vs-stable`.
- :class:`~newton.solvers.SolverSemiImplicit` and
  :class:`~newton.solvers.SolverFeatherstone`: contact damping acts only while
  the contact closes, so normal damping acts only during compression; increase
  ``kd``.
- :class:`~newton.solvers.SolverVBD`: contact damping also acts only while the
  contact closes; see :ref:`vbd-energy-terms` and :ref:`Tuning VBD`.

A held or resting object slowly creeps or slides. Why?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Most solvers use regularized friction, which allows a small slip velocity under
load. With :class:`~newton.solvers.SolverMuJoCo`, use the elliptic friction
cone with a higher ``impratio`` (see :ref:`friction-cone-choice`), or enable the
noslip solver with ``noslip_iterations``. With
:class:`~newton.solvers.SolverVBD`, ``friction_epsilon`` regularizes particle
and rigid-soft friction, but not rigid-rigid contacts; see
:ref:`vbd-solver-parameters`.

My gripper cannot lift or hold an object. What should I check?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Check the squeeze before friction: a position-controlled finger only pushes as
hard as its gain times the remaining position error, so the closing target must
lie inside the object, and the effort limit must allow the force the grasp
needs. Then check the contact parameters of the finger pads, including how the
two shapes' parameters combine (see :ref:`faq-contact-params`). For
:class:`~newton.solvers.SolverMuJoCo`, see :ref:`mujoco-grasping-holding`.

Torsional or rolling friction has no effect. Why?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Shapes default to sliding friction only. Torsional and rolling friction act only
when the :class:`~newton.ShapeFrictionMode` of either shape enables them and
the solver supports them (see :ref:`Contact material support`). Some solvers,
such as :class:`~newton.solvers.SolverMuJoCo`, fix the friction mode when they
are created, and no notification flag covers it; create a new solver after
changing it.
``mu_torsional`` and ``mu_rolling`` are lengths in meters, and these terms
resist spinning and rolling, not sliding. With
:class:`~newton.solvers.SolverMuJoCo` and MuJoCo's collision detection, a
``SLIDING_ROLLING`` shape can still get torsional friction from the shape it
touches; see :ref:`mujoco-friction-modes`.

How do I read contact forces?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use :class:`~newton.sensors.SensorContact`. It needs the
``CONTACT_F`` solver observable, which you request from the solver and which not
every solver provides; see :ref:`solver_observables` and
:doc:`concepts/sensors`. Raw solver contact arrays also contain inactive and
unrelated contacts. As a sanity check, the total vertical contact force on a
resting body should be close to its weight.

Joints, Drives, and Control
---------------------------

My drive gains have no effect. Why?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Check that:

- The solver supports the drive (see :ref:`Joint feature support`). With
  :class:`~newton.solvers.SolverMuJoCo` and
  :class:`~newton.solvers.SolverKamino`, the DOF also needs a
  :attr:`~newton.Model.joint_target_mode` other than ``NONE`` or ``EFFORT``.
- Gain edits were followed by
  :meth:`~newton.solvers.SolverBase.notify_model_changed` with
  :attr:`~newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES` (see
  :ref:`faq-runtime-edits`).
- With :class:`~newton.solvers.SolverMuJoCo`, joint-target drives read
  :attr:`~newton.Model.joint_target_ke` and :attr:`~newton.Model.joint_target_kd`;
  MuJoCo actuator parameters in the ``mujoco`` namespace apply only to actuators
  authored there. See :ref:`mujoco-actuators`.

With :class:`~newton.solvers.SolverMuJoCo`, ``POSITION`` mode damps toward zero
velocity and ignores :attr:`~newton.Control.joint_target_qd`; use
``POSITION_VELOCITY`` to track a moving reference.

Can I drive a free joint, such as a floating base?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Not with joint targets in :class:`~newton.solvers.SolverMuJoCo`, which creates
no actuators for free joints. Apply forces through
:attr:`~newton.Control.joint_f` or :attr:`~newton.State.body_f`, or make the root
body kinematic to prescribe its motion (see :ref:`Kinematic links`).

How do I apply an external force to a body?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Write a world-frame wrench about the body's center of mass to
:attr:`State.body_f <newton.State.body_f>`. Solvers do not clear it, so a force
persists until you call :meth:`~newton.State.clear_forces`. With two state
buffers that are swapped every substep, share the force arrays between them, or
the force acts only on every other substep. See :ref:`External forces` and
:doc:`concepts/conventions`.

My light robot goes unstable at joint limits or under large actions. What should I try?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Light links combined with stiff, lightly damped limits or drives are a common
cause. Use realistic masses, bound the effort limits, and reduce the time step.
Where the solver supports them (see :ref:`Joint feature support`), add a small
joint armature and increase limit damping or reduce limit stiffness. See
:ref:`Tuning Solver Reference` and, for :class:`~newton.solvers.SolverMuJoCo`,
:ref:`joint-limit-stiffness-and-damping`.

My robot behaves correctly in Newton, but my MuJoCo-based controller or estimator does not. Why?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Newton and MuJoCo use different conventions for free-joint quaternions and
velocities. Convert states explicitly; see
:ref:`MuJoCo conversion <MuJoCo conversion>` and :doc:`concepts/conventions`.

Multiple Worlds and Performance
-------------------------------

How should I simulate many environments?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Build one environment and replicate it with
:meth:`~newton.ModelBuilder.replicate` or :meth:`~newton.ModelBuilder.add_world`,
so that each environment is its own world. Worlds do not interact, so keep the
default zero ``spacing`` and separate them only in the viewer with
``set_world_offsets()``: positions far from the origin lose floating-point
precision. Particles are the exception: particle-particle contacts in
:class:`~newton.solvers.SolverXPBD` and
:class:`~newton.solvers.SolverSemiImplicit` are not filtered by world, and
:class:`~newton.solvers.SolverImplicitMPM` shares one grid across worlds unless
:attr:`~newton.solvers.SolverImplicitMPM.Config.separate_worlds` is set (see
:ref:`implicit-mpm-worlds`). See :doc:`concepts/worlds` and :ref:`performance-multiple-worlds`.

My simulation is slow. Where do I start?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The first run compiles and caches kernels, so measure later runs. Then follow
the :ref:`performance-guide`: profile first, capture the simulation step in a
CUDA graph, batch environments as worlds of one model, and keep substeps,
iterations, and contact counts modest. See also the collision
:ref:`Performance` section.

Deformables and Particles
-------------------------

My cloth or soft body explodes or behaves poorly with VBD. Where do I start?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Follow :ref:`vbd-explosion-checklist` and :ref:`Tuning VBD`. To move cloth or
soft bodies, use attachments or kinematic particles (see
:ref:`deformable-objects-kinematic-particles`). VBD damping coefficients are
absolute, so damping values tuned for older releases, where damping scaled with
stiffness, need to be converted: multiply the old value by the paired stiffness or
penalty coefficient.

Rigid objects pass through my cloth with VBD. What should I check?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

By default, rigid shapes collide only with the cloth's vertices, so an edge,
corner, or thin rigid feature can pass between the vertices of a cloth
triangle. Create the :class:`~newton.CollisionPipeline` with
``enable_rigid_soft_full_surface_contact=True`` to add contacts against cloth
edges and faces; the option belongs to the collision pipeline, not to
:class:`~newton.solvers.SolverVBD`, and only VBD consumes these contacts. If
objects still cross the cloth between collision detections, pass the pipeline
to :class:`~newton.solvers.SolverVBD` as ``collision_pipeline``, set
``rigid_soft_enable_dat=True``, and pass ``contacts=None`` to ``step()``. See
:ref:`vbd-fail-rigid-through-soft`.
