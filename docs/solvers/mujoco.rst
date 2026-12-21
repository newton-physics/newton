.. SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
.. SPDX-License-Identifier: CC-BY-4.0

.. currentmodule:: newton

MuJoCo Solver
=============

:class:`~newton.solvers.SolverMuJoCo` wraps `mujoco_warp
<https://github.com/google-deepmind/mujoco_warp>`_ behind Newton's standard
solver interface. Newton uses compatible-release pins (``~=``) on both ``mujoco-core``
and ``mujoco-warp`` to keep the two version-aligned; see
:github:`pyproject.toml` for the current pins.

Because MuJoCo has its own modeling conventions, many Newton properties
are mapped differently or not at all. The sections below describe which
Newton concepts the solver supports, how each is mapped to MuJoCo, how
state is exchanged at every step, and where each piece of the conversion
lives in the source. MuJoCo-specific behavior that has no Newton-core
equivalent is exposed through the :ref:`custom-attribute namespace
<mujoco-custom-attributes>`. A :ref:`code pointers <mujoco-code-pointers>`
section at the bottom collects the most useful anchor points.

.. note::

   References to ``mjModel`` / ``mjData`` fields below (e.g.
   ``mjData.contact``, ``mjData.mocap_pos``) use the canonical names
   from MuJoCo's `mjModel
   <https://mujoco.readthedocs.io/en/stable/APIreference/APItypes.html#mjmodel>`_
   and `mjData
   <https://mujoco.readthedocs.io/en/stable/APIreference/APItypes.html#mjdata>`_
   reference. ``mujoco_warp`` exposes the same fields on its
   GPU-resident analogues.


.. _native-mjcf-import:

Native MJCF import
------------------

.. experimental::

   ``ModelBuilder.add_mjcf(..., importer="native")`` selects an independent,
   opt-in importer. Its coverage and mapping to Newton may change.

Choose the importer explicitly:

.. code-block:: python

   builder.add_mjcf("robot.xml")                     # Existing Python importer
   builder.add_mjcf("robot.xml", importer="native")  # Native MuJoCo parser and compiler

The native importer requires MuJoCo (``uv sync --extra sim``) and accepts the
same keyword arguments. The default importer has no new dependency.
MuJoCo resolves defaults, includes, frames, replication, meshes, and inertia;
the importer copies the result into Newton and retains no ``MjSpec`` or
``MjModel``. Each source must compile independently before attachment.

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Area
     - Supported features
   * - Bodies and geometry
     - Mass and inertia, mocap, gravity compensation, primitives, meshes,
       heightfields, materials, textures, sites, perspective cameras, fluid coefficients,
       surface velocity, and adhesion.
   * - Joints
     - Free, ball, scalar, and compound joints; references, limits,
       asymmetric effort bounds, friction, armature, polynomial passive
       forces, and ``springdamper``.
   * - Tendons and equalities
     - Fixed and spatial tendons, wrapping, pulleys, polynomial passive
       forces, body/site connect and weld constraints, and joint/tendon
       polynomial equalities, including compound-joint axis references.
   * - Actuators
     - Scalar-control transmissions, general and shortcut parameters,
       activation dynamics, ranges, gear, muscle placeholders, DC motors,
       groups, and delay/history.
   * - Contacts and options
     - Pairs, exclusions, masks, raw constraint parameters, registered
       solver options, native flags, and actuator-length compiler settings,
       subject to the selected backend's support.

Unsupported features raise errors: ball joints combined with other joints on
one body, flexes, plugins, SDF geoms, actuator callbacks, PID dynamics,
multi-input actuators, and joint/tendon spring plasticity (positive
``springyield``). Sensors, lights, keyframes, skins, custom elements,
and MuJoCo user data are omitted with a warning.

Cameras use fixed mounts, with target-tracking cameras aimed at their initial target;
orthographic cameras are skipped. Source joint names are retained in
``model.mujoco.joint_dof_label`` in Newton DOF order, with axis suffixes for ball
and free joints. Synthetic base joints have no source labels.

Defaults and composition
~~~~~~~~~~~~~~~~~~~~~~~~

For joint damping and armature and geom gap and friction, precedence is:
explicit MJCF values, inherited MJCF defaults, then builder defaults.
Explicit zeros take precedence. Authored gravity replaces the current world or builder
gravity after up-axis conversion; ``xform`` does not rotate it. Omitted gravity
preserves the existing value.
Disabling ``parse_mujoco_options`` preserves it as well. Authored sliding friction sets both Newton
friction coefficients; omitted friction keeps the builder's static/dynamic
pair. Authored ``condim`` sets the shape's friction mode; otherwise the builder's
``friction_mode`` applies. The fallback gap is ``default_shape_cfg.gap`` when set, otherwise
``rigid_gap``. Builder gaps are in meters and do not scale with the import;
file-authored gaps do. ``armature_scale`` applies to both sources.
The ``<freejoint>`` shortcut ignores joint defaults. Other mapped physical
fields use MuJoCo's built-in defaults; Newton-only settings keep builder defaults.

Passive stiffness and rest positions populate ``joint_stiffness`` and
``joint_rest_q``; authored values override builder defaults, including zeros.
Scalar rest positions use ``springref - ref`` when either
is authored, otherwise ``default_joint_cfg.rest_q`` in Newton units.
Authored or inherited ``solreflimit`` overrides builder limit gains;
when omitted, customized ``limit_ke`` / ``limit_kd`` use the assembled model's
effective inertia, otherwise MuJoCo's default applies. Raw contact ``solref``
is retained for ``SolverMuJoCo``; Newton contact gains keep the builder defaults.

Attachment, copying, fixed-joint collapsing, and replication use Newton's
builder. Automatic parameters resolve against the assembled model:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Resolution stage
     - Parameters
   * - Builder finalization
     - Inherited control/activation ranges, fixed-tendon spring lengths,
       automatic weld poses, and supported joint-target ``dampratio`` gains.
   * - ``SolverMuJoCo`` construction
     - Muscle placeholders, automatic actuator length ranges, spatial-tendon
       spring lengths, joint ``springdamper`` gains, and gains requiring
       MuJoCo-specific inertia resolution.

Fixed-tendon lengths use assembled ``joint_rest_q`` plus ``dof_ref``; weld poses
use the reference configuration, including anchors and converted loop-joint
frames. Initial joint state does not determine these values. Finalization
publishes concrete model values and leaves the builder's automatic declarations
available for further composition. Explicit edits to the resolved ranges,
lengths, and poses survive solver rebuilding.
Fixed-tendon lengths, including signed lengths equal to ``-1``, stay fixed during
constant refreshes; rebuild after editing them. See :ref:`gain resolution <mujoco-imported-gains>`
for gain overrides, deferred cases, and behavior after inertia changes.
Joint ``springdamper`` pairs are stored in ``mujoco:dof_springdamper`` and
resolve as for legacy imports (see :ref:`mujoco-joint-spring-migration`).

MuJoCo-only parameters live in typed ``mujoco`` custom attributes whose references
survive composition. Explicit zero remains distinct from automatic values, and
limit flags retain ``auto`` / ``true`` / ``false``. Finite Newton joint bounds
supersede inactive source bounds during ``inheritrange`` resolution. Inactive
scalar ranges are not preserved in solver models or MJCF export; ball limits
remain solver-specific. Other solvers consume the Newton core fields.

Model-wide options are shared; per-world options belong to the current builder
world. Use ``parse_mujoco_options=False`` when attaching an asset that should not
replace the assembled model's settings. Gravity and timestep remain controlled
by Newton and the solver. After model edits, notify ``ACTUATOR_PROPERTIES`` for
actuator ranges or ``JOINT_DOF_FORCE_PROPERTIES`` for joint gains.

Actuator controls
~~~~~~~~~~~~~~~~~

With ``ctrl_direct=False``, representable position/velocity servos use Newton
joint targets. Other actuators use ``control.mujoco.ctrl``. Set
``ctrl_direct=True`` to preserve native scalar actuator controls throughout.

* **Scalar servos:** a nonzero scalar gear ``g`` on a hinge or slide is folded
  into gains, explicit damping, and armature by ``g**2``. Force ranges multiply
  by ``g`` and control ranges divide by ``g``, sorting endpoints for negative
  gears. Commands use ``target = ctrl / g``; position targets also subtract
  the joint reference. Zero or vector gears retain direct control.
* **Ball servos:** without activation dynamics, position and velocity servos
  map to three angular target axes, replacing the authored gear. Position
  targets are quaternions; velocity targets are three-component angular
  velocities. Gains, history, groups, and control/force bounds apply to each
  axis. A compatible position/velocity pair produces six MuJoCo actuators,
  matching legacy import. With ``ctrl_direct=True``, each authored actuator
  keeps its original gear and one scalar control slot.
* **Paired scalar servos:** one position and one velocity servo without
  activation dynamics share ``POSITION_VELOCITY`` targets only when the
  position servo has no damping of its own. With position ``kv`` or
  ``dampratio``, the first servo uses joint targets and the second reads its
  MJCF-order slot in ``control.mujoco.ctrl``. Newton's two target gains cannot
  represent independent position damping and velocity gain; legacy import
  instead shares their damping.
* **Groups and history:** ``group``, ``inheritrange``, ``delay``, ``nsample``,
  and ``interp`` preserve joint-target control. Control limits apply to either
  source. MuJoCo-Warp warns instead of honoring ``actuatorgroupdisable``;
  use ``use_mujoco_cpu=True`` for group disabling. Imported timestep initializes
  history timestamps; ``step(..., dt=...)`` sets the simulation timestep.
* **DC motors:** single-input ``voltage``, ``pos``, and ``vel`` motors use
  direct controls and the solver's existing construction and replication
  restrictions. Linear position/velocity control ranges scale with import;
  voltage ranges do not. Actuator damping and armature remain separate from
  joint/tendon passive parameters on both backends.

Other Newton solvers do not evaluate ``control.mujoco.ctrl``. For unit-gear
hinge/slide servos with independent controls, import with ``ctrl_direct=True``
and evaluate each servo separately with :class:`~newton.actuators.Actuator`
and :class:`~newton.actuators.ActuatorControlPD`. Apply control limits before evaluation,
keep each servo's effort limits, and accumulate into ``control.joint_f``, clearing
it before every evaluation pass. The position servo's velocity target is zero;
the velocity servo uses the commanded velocity. This requires caller changes
and does not cover ball, tendon, or other coupled transmissions.

Compilation and asset paths
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Native compilation validates the complete source before filtering. Excluded
assets must still compile, retained bodies keep their compiled inertia, and
compiler optimizations such as ``fusestatic`` and ``alignfree`` take effect.
References use authored MJCF names, not generated Newton hierarchical labels.
Use ``childclass`` for descendant defaults and author body properties, pair
endpoints, and mesh reference poses on concrete elements. Unknown XML attributes
are errors; XML-string custom callbacks require legacy import.

A moving body with zero mass can compile when a fixed descendant supplies
positive mass and inertia in the same source. A descendant behind another joint,
or a payload attached by a later import, cannot satisfy that compiler check.
Assemble the subtree in MJCF or use the legacy importer for an incomplete model.
For a free root, omitting its authored joint and passing ``floating=True`` lets
Newton add the joint after compilation, allowing later payload attachment.
This does not resolve massless joints inside the subtree. Zero-mass geoms and
fixed bodies remain supported.

Native imports use MuJoCo's asset-path rules. Legacy import instead resolves
``assetdir`` and ``meshdir`` per included file. To migrate, replace per-file
``assetdir``, ``meshdir``, and ``texturedir`` overrides with paths relative to
the XML file declaring each asset:
for example, replace ``assetdir="assets"`` plus ``file="cube.stl"`` with
``file="assets/cube.stl"``. Keep files in place and retain other compiler
attributes. MuJoCo checks the main model directory first, so avoid using one
relative path for different assets in the main file and its includes.

A custom ``path_resolver`` uses Newton's existing include and asset loader
before native parsing. This preserves per-file directory scoping and supports
repeated includes that MuJoCo rejects, while still rejecting include cycles:

.. code-block:: python

   from pathlib import Path

   def resolve(base_dir, filename):
       return str((Path(base_dir or ".") / filename).resolve())

   builder.add_mjcf("robot.xml", path_resolver=resolve, importer="native")

Expanded objects must still have unique MJCF names. Both importers raise
``FileNotFoundError`` for missing source files. A missing include raises
``ValueError`` with MuJoCo's diagnostic on the native path, or
``FileNotFoundError`` through the legacy loader. Custom resolver errors propagate.

Joints and geometry
~~~~~~~~~~~~~~~~~~~

Compound joints follow Newton's convention: slides precede hinges, preserving
order within each group. As in legacy import, hinges share a point on their
axis lines when possible; otherwise they use the first hinge's position and
log a warning. Slides after nonparallel hinges emit a deprecation warning
because reordering changes their motion. See :ref:`merged MJCF joints <mjcf-merged-joints>`.
Properties and actuator targets follow the corresponding DOFs.
Joint equalities remain MuJoCo rows, retaining their full polynomial for
``SolverMuJoCo``. Equality conversion applies only to CONNECT and WELD constraints.
Scaling adjusts slide/linear-tendon polynomial coefficients,
translational length ranges, and servo controls; force controls and angular
ranges do not scale.

Compiled meshes preserve world-space triangle surfaces and concavities.
Their local frames and vertex indexing can differ from USD or legacy MJCF,
which can change contact reduction, SDF samples, and trajectories.
Both importers require an explicit ``mesh.build_sdf()`` before ``finalize()``
to create a Newton SDF; builder resolution defaults do not generate one.
A geom referencing a mesh still defaults to ``type="sphere"`` in both importers:
the mesh fits the sphere unless ``type="mesh"`` is authored or inherited.

Native compilation requires at least four mesh vertices and rejects planar
collision hulls, even with explicit body inertia. Planar visual meshes can
compile with ``inertia="shell"``, disabled contact masks, and no explicit pairs.
Legacy import supports planar colliders with
``SolverMuJoCo(use_mujoco_contacts=False)`` using the original Newton mesh.
For solid primitives with explicit mass, native import applies MuJoCo's
``1e-14`` m³ volume cutoff; legacy uses ``1e-12`` for spheres, cylinders,
capsules, and ellipsoids and no cutoff for boxes. Newton inertia validation
still applies. Volumes at or below the cutoff contribute no mass or inertia.

Built-in textures use a tinted mean-color approximation; mesh texture images
are retained, preferring RGB over RGBA layers. Non-negative roughness and
metallic values are retained; negative sentinels leave them unspecified.
Opacity follows Newton's clamping convention. Non-finite mesh reference poses
are rejected before modifying the builder.

Batched worlds
~~~~~~~~~~~~~~

In multi-world models, joint/tendon polynomials, geom surface velocity
and adhesion, and actuator delay/interpolation retain per-world values at
solver construction. Fluid coefficients, actuator groups, and history sample
counts must match across corresponding entities. Joint, tendon, and actuator
limit flags must match, though enabled bounds may differ. Actuator targets,
dynamics, activation layouts, and gain/bias types must match in the same order.
Explicit spatial-tendon spring lengths must also match. Mismatches raise ``ValueError``.
Rebuild the solver after editing these native attributes.

Joint ``springdamper`` and fixed-tendon spring lengths resolve independently
per world. Automatic spatial-tendon spring lengths and muscle length ranges
depend on the compiled template, so worlds must agree on their determining inputs.

Comparing importers
~~~~~~~~~~~~~~~~~~~

Run the same MJCF, site, and actuator tests against both importers:

.. code-block:: bash

   uv run --extra dev --extra sim -m newton.tests.compare_mjcf_importers --output /tmp/mjcf-comparison.json

Use ``--importer native`` or ``--importer legacy`` to select one importer and
``-k`` to filter test names. The JSON report includes failures, tracebacks,
blocked tests, and import call counts; either importer's failure makes the
command fail. Differences can reflect unsupported conversion, stricter native
validation, or Newton conventions. The pass rate does not measure arbitrary
MJCF equivalence.

.. _mujoco-determinism:

Determinism
-----------

Select determinism at construction, before derived model constants are computed::

    import warp as wp
    from newton.solvers import SolverMuJoCo

    solver = SolverMuJoCo(
        model,
        use_mujoco_contacts=True,
        deterministic=wp.DeterministicMode.RUN_TO_RUN,
    )

``RUN_TO_RUN`` sets MuJoCo Warp's determinism option
(``solver.mjw_model.opt.deterministic``) to ``DeterminismType.ALL``, and
``NOT_GUARANTEED`` sets it to ``NONE``. ``None`` uses the Warp global mode
(``wp.config.deterministic``) at construction. Stronger modes such as
``GPU_TO_GPU`` are rejected. The option applies to MuJoCo Warp, not to the
``use_mujoco_cpu=True`` backend.

``ALL`` turns on three MuJoCo Warp features:

* ``ATOMICS``: kernels that add up values from many GPU threads, such as mass
  matrix and force accumulation, use reductions whose result does not depend
  on thread order. MuJoCo Warp enables this kernel by kernel, so not every
  operation is covered.
* ``CONTACTS``: contacts from MuJoCo Warp's collision detection are sorted
  into a fixed order by world, geometry, and contact data, instead of the
  order in which GPU threads happened to write them.
* ``CONSTRAINT``: constraint rows are sorted the same way. This also orders
  contacts that Newton passes in with ``use_mujoco_contacts=False``.

MuJoCo Warp decides which of its kernels use these deterministic code paths.
Newton does not apply the Warp global deterministic mode to MuJoCo Warp's
kernels, because some of them fail to compile with it. Newton's own
contact-conversion kernels use the requested mode.

.. important::

   This requests the backend's available determinism features; it is **not a
   certification of bitwise-identical trajectories** for every model: MuJoCo
   Warp does not promise complete stepping determinism, and ``ATOMICS``
   coverage is per kernel. Reading back ``ALL`` only confirms configuration.
   See the `MuJoCo Warp sorting change
   <https://github.com/google-deepmind/mujoco_warp/pull/1422>`_ and `issue
   #1925 <https://github.com/google-deepmind/mujoco_warp/issues/1925>`_.

.. warning::

   Deterministic mode is expensive in MuJoCo Warp 4.1. Its deterministic
   reductions (``ATOMICS``), not the sorting, dominate the cost, and under CUDA
   graph replay they process worst-case record buffers sized by ``njmax`` and
   ``nconmax``. Expect steps several times to over a hundred times slower. For
   larger models with many worlds, the record buffers can exceed device memory
   or Warp's 32-bit array size limit. Use the mode for debugging and
   reproducibility checks, not for training throughput.

Downstream callers must account for the following boundaries:

* With ``use_mujoco_contacts=False``, also construct
  ``newton.CollisionPipeline(model, deterministic=wp.DeterministicMode.RUN_TO_RUN)`` and pass its contacts
  to the solver. The solver flag does not configure collision generation.
* Keep the device, backend/Warp versions, world count/order, solver settings,
  initial state, and control sequence fixed when testing repeatability.
  Cross-device, cross-version, cross-batch-size, and arbitrary-model equality
  are not promised. Contact/constraint overflow invalidates such a check.
* Passing a small repeated-rollout test only establishes that tested workload.
  Check finite state and zero overflow as well as equality; equal NaNs are
  not successful deterministic simulation. Eager and CUDA Graph paths need
  their own validation on the deployed GPU stack.
* Set the mode on construction. Mutating ``mjw_model.opt.deterministic`` later
  does not rebuild earlier constants or captured graphs. The solver option
  does not seed downstream policy RNGs or make external controllers deterministic.
* Warp global/module compilation options are shared process state. Scoped
  restoration supports sequential calls, not concurrent threads changing
  determinism options or compiling conflicting solver configurations.


Joint types
-----------

.. list-table::
   :header-rows: 1
   :widths: 25 35 40

   * - Newton type
     - MuJoCo equivalent
     - Notes
   * - :attr:`~newton.JointType.FREE`
     - ``mjJNT_FREE``
     - Initial pose taken from ``body_q``.
   * - :attr:`~newton.JointType.BALL`
     - ``mjJNT_BALL``
     - Per-axis actuators mapped via ``gear``.
   * - :attr:`~newton.JointType.REVOLUTE`
     - ``mjJNT_HINGE``
     -
   * - :attr:`~newton.JointType.PRISMATIC`
     - ``mjJNT_SLIDE``
     -
   * - :attr:`~newton.JointType.D6`
     - Up to 3 × ``mjJNT_SLIDE`` + 3 × ``mjJNT_HINGE``
     - Each active linear/angular DOF becomes a separate MuJoCo joint with
       a ``_lin`` or ``_ang`` suffix; a numeric index is appended when more
       than one axis is active in the same group (e.g. ``_lin0``,
       ``_lin1``).
   * - :attr:`~newton.JointType.FIXED`
     - *(no joint)*
     - The child body is nested directly under its parent. A fixed joint
       connecting to the world produces a **mocap** body, driven via
       ``mjData.mocap_pos`` / ``mjData.mocap_quat``.
   * - :attr:`~newton.JointType.DISTANCE`
     - *(no joint)*
     - The distance constraint is dropped, but the body bookkeeping is
       handled like a free body (counted in MuJoCo's free-body slots).
   * - :attr:`~newton.JointType.ROD`
     - *unsupported*
     - Not forwarded to MuJoCo.

.. _mjcf-merged-joints:

MJCF import combines a body's hinge and slide joints into a single Newton
joint, which applies the slides in the parent frame and then the hinges about
a single anchor. The anchor is the point where the hinge axes meet. If they do
not meet, or are all nearly parallel without lying on one line, the anchor is
the first hinge's position, which changes the body's motion and logs a
warning. A slide listed after hinges keeps its motion
only if it is parallel to every hinge listed before it. Otherwise it is still
applied before the hinges, which changes the body's motion and emits
:class:`~newton.NewtonDeprecationWarning`; a future release will raise an
error.

Hinge axes meet if the point with the smallest summed squared distance to them
lies within 1e-4 MJCF length units of every axis. Two axes are
parallel if the angle between them is below 0.06 degrees. A body without
hinges is anchored at its first slide's position. None of this applies to a
root body whose joints are replaced through ``floating``, ``base_joint`` or
``parent_body``.

Joint reference values (``ref``)
--------------------------------

Legacy MJCF import treats disabled hinge and slide ranges like omitted ranges,
using the builder's default joint limits. It retains inactive ranges locally
only to resolve actuator ``inheritrange`` during import. Native import uses
unlimited scalar bounds and resolves ``inheritrange`` at builder finalization.
Neither importer preserves inactive scalar ranges in ``jnt_range`` or
``save_to_mjcf`` output; their values do not affect joint-limit forces.

MuJoCo scalar joints (hinge and slide) may carry a reference value
(MJCF ``ref``, exposed as the ``mujoco.dof_ref`` custom attribute): the
authored body poses correspond to ``qpos = ref``, and MuJoCo interprets
limits, position-actuator controls, and keyframes as absolute ``qpos``
values. Newton has no reference concept — its scalar joint coordinates
are relative to the authored pose — so the two conventions are reconciled
at the solver boundary:

* In Newton, ``joint_q``, joint limits
  (``joint_limit_lower`` / ``joint_limit_upper``), and position targets
  (``Control.joint_target_q``) are relative to the authored pose. The MJCF
  importer and MuJoCo-converter USD importer shift authored joint ranges by
  ``-ref`` accordingly. ``joint_qd`` is unaffected because ``ref`` changes
  position coordinates only.
* MuJoCo-side quantities keep MuJoCo's absolute convention: the solver
  adds ``ref`` back when it writes ``qpos``, ``jnt_range``, and
  position-actuator ``ctrl`` (the position target inside a single
  position-velocity actuator's force), so the compiled MuJoCo model and its
  runtime observables (``qpos``, sensors) match the authored MJCF and
  native MuJoCo exactly.
* Attributes in the ``mujoco.*`` custom-attribute namespace (for example
  authored ``actuator_ctrlrange``) are native MuJoCo data and remain in
  MuJoCo's absolute units.

Changing ``mujoco.dof_ref`` at runtime (via
:attr:`~newton.ModelFlags.JOINT_REFERENCE_POSE_PROPERTIES` or the broad
:attr:`~newton.ModelFlags.JOINT_DOF_PROPERTIES`) shifts exported
``qpos0``, ``jnt_range``, and position controls with the new reference.
Native MuJoCo attributes remain absolute and are not shifted. Core
:attr:`~newton.Model.joint_rest_q` values are relative to the authored pose;
the solver exports them as ``qpos_spring = joint_rest_q + ref`` for scalar
joints.

.. _mujoco-joint-spring-migration:

Passive spring migration
~~~~~~~~~~~~~~~~~~~~~~~~

MuJoCo's ``ref`` is the coordinate assigned to the authored pose;
``springref`` is the spring equilibrium in that coordinate system.
Newton stores the relative coordinate ``rest_q = springref - ref``,
after conversion to meters or radians. If ``springref`` is omitted,
MuJoCo defaults it to zero, giving ``rest_q = -ref``.
A FREE joint's spring rests at the body's initial pose. As in MuJoCo, an MJCF
``<joint type="free">`` takes joint attributes and default classes, while the
``<freejoint/>`` shortcut ignores them.

For hinge, slide, BALL, and FREE joints with MuJoCo DOFs, constructing
:class:`~newton.solvers.SolverMuJoCo` resolves positive MJCF ``springdamper``
or USD ``mjc:springdamper`` pairs once into core ``joint_stiffness`` and
``joint_damping``.
The attribute ``model.mujoco.dof_springdamper`` is a construction-time input:
consumed positive pairs are reset to zero. ``notify_model_changed`` does not
read it. Change the core gains for runtime edits; assign new pairs before
constructing another solver to resolve them again.
Positive pairs must be identical across a BALL or FREE joint's DOFs. Inconsistent
per-DOF values or positive pairs on joints without MuJoCo DOFs, such as loop
joints mapped to CONNECT constraints, raise ``ValueError``.
Resolution uses each world's initial physical inertia and authored armature,
excluding kinematic-lock regularization, and leaves ``joint_rest_q`` unchanged.
Both backends initialize these passive gains in every model world.
Positive pairs override explicit gains; nonpositive pairs retain them. After resolution,
core edits remain authoritative through inertia updates and solver reconstruction;
gains are not automatically retuned. Other solvers can use the resolved core
values, but do not resolve MJCF ``springdamper`` themselves.

To change a spring at runtime, edit :attr:`~newton.Model.joint_stiffness`
or :attr:`~newton.Model.joint_rest_q` and notify the solver with
:attr:`~newton.ModelFlags.JOINT_DOF_PROPERTIES`. Subsequent ``dof_ref``
changes leave the Newton rest coordinate fixed and export
``qpos_spring = joint_rest_q + ref``, however the spring was authored.

BALL rest quaternions are transformed from the child joint frame to MuJoCo's
body frame. A :attr:`~newton.ModelFlags.JOINT_PROPERTIES` notification refreshes
this conversion after child-frame edits, using the last published rest pose.
Use :attr:`~newton.ModelFlags.JOINT_REFERENCE_POSE_PROPERTIES` to publish rest
edits separately, or :attr:`~newton.ModelFlags.JOINT_DOF_PROPERTIES` for a full
joint DOF update.


Geometry types
--------------

.. list-table::
   :header-rows: 1
   :widths: 25 25 50

   * - Newton type
     - MuJoCo equivalent
     - Notes
   * - :attr:`~newton.GeoType.SPHERE`
     - ``mjGEOM_SPHERE``
     -
   * - :attr:`~newton.GeoType.CAPSULE`
     - ``mjGEOM_CAPSULE``
     -
   * - :attr:`~newton.GeoType.CYLINDER`
     - ``mjGEOM_CYLINDER``
     -
   * - :attr:`~newton.GeoType.BOX`
     - ``mjGEOM_BOX``
     -
   * - :attr:`~newton.GeoType.ELLIPSOID`
     - ``mjGEOM_ELLIPSOID``
     -
   * - :attr:`~newton.GeoType.PLANE`
     - ``mjGEOM_PLANE``
     - Must be attached to a static body (``body=-1``); attaching to a
       non-static body raises ``ValueError`` at conversion time. Planes
       are infinite for collision in MuJoCo regardless of size; the
       configured :attr:`~newton.Model.shape_scale` only affects rendering, defaulting to
       ``5 × 5 × 5`` when unset.
   * - :attr:`~newton.GeoType.HFIELD`
     - ``mjGEOM_HFIELD``
     - Heightfield data is stored normalized to ``[0, 1]`` on the Newton
       :class:`~newton.Heightfield` source and forwarded as-is. The geom
       origin is shifted by ``min_z`` so the lowest point is at the
       correct world height. MJCF's base depth is preserved in the per-shape
       ``mujoco:hfield_base`` custom attribute [m], after import scaling, and
       multiplied by the shape's Z scale on conversion. This depth extends
       below the lowest elevation; it does not change the height samples.
       MJCF import requires exactly four positive ``size`` values, matching
       MuJoCo; missing, zero, or negative sizes are rejected.
       For native Newton fields, an absent or negative value (the default) retains the legacy
       ``1e-4`` m MuJoCo base. This attribute affects only the MuJoCo solver;
       recreate the solver after changing it.
   * - :attr:`~newton.GeoType.MESH` / :attr:`~newton.GeoType.CONVEX_MESH`
     - ``mjGEOM_MESH``
     - MuJoCo only supports **convex** collision meshes. Non-convex
       meshes are convex-hulled by MuJoCo's compiler (not by Newton),
       which changes the collision boundary. The mesh source's
       ``maxhullvert`` is forwarded.
   * - :attr:`~newton.GeoType.CONE`
     - ``mjGEOM_MESH``
     - MuJoCo has no cone primitive, so Newton tessellates the cone into a
       32-segment mesh at conversion time. Collision uses that convex
       polyhedral approximation. Changing :attr:`~newton.Model.shape_scale`
       after construction is unsupported; recreate the solver to resize the
       cone. Eager shape-property notifications validate cone scales and raise
       ``ValueError`` on changes. This host-side check is skipped during CUDA
       graph capture and replay: keep cone scales fixed, and call
       :meth:`~newton.solvers.SolverMuJoCo.notify_model_changed` with
       :attr:`~newton.ModelFlags.SHAPE_PROPERTIES` outside capture to validate
       any preceding edits.
   * - :attr:`~newton.GeoType.GAUSSIAN`
     - *unsupported*
     - Not present in the MuJoCo geom-type map.

**Sites** (shapes with the ``SITE`` flag) are converted to MuJoCo sites —
non-colliding reference frames used for sensor attachment and spatial
tendon wrap anchors. Only ``SPHERE``, ``CAPSULE``, ``CYLINDER``, and
``BOX`` are MuJoCo-native site geom types; other types silently fall
back to ``SPHERE``. MuJoCo ignores the third size component of a cylinder
site, so the MJCF importer sets ``scale[2]`` (Newton's barrel radius) of
cylinder sites to ``0.0``.

Several Newton collision features — for example non-convex trimesh,
SDF-based contacts, and hydroelastic contacts — are not part of the
MuJoCo geometry model. They are only available through Newton's
collision pipeline (see `Collision pipeline`_ below).


.. _joint-limit-stiffness-and-damping:

Joint-limit stiffness and damping
---------------------------------

Revolute, prismatic, and D6 axes use MuJoCo's soft joint-limit constraints.
Equal finite lower and upper limits constrain the coordinate to the specified
value with the stiffness and damping described below. Newton temporarily
widens the range for compilation and restores the exact authored limits for
simulation. At construction, reversed limits in any world raise a
``ValueError`` identifying the Newton joint, axis, and limit values. Loop
joints are excluded because MuJoCo does not use their limits.

:attr:`~newton.Model.joint_limit_ke` and
:attr:`~newton.Model.joint_limit_kd` are force-space gains (for example,
``N·m/rad`` and ``N·m·s/rad`` for revolute joints). MuJoCo converts
``solreflimit`` to an effective limit response using the owning DOF's
``dof_invweight0`` and the limit impedance parameter
``dmax = solimplimit[1]``:

.. math::

   k_\mathrm{eff} = k_\mathrm{stored} /
   (\mathrm{dof\_invweight0} \cdot (1 - dmax))

To keep Newton's force-space meaning,
:class:`~newton.solvers.SolverMuJoCo` first scales the direct
stiffness/damping pair by ``factor = dof_invweight0 * (1 - dmax)`` and then
converts that pair to MuJoCo's positive ``(timeconst, dampratio)`` convention:

.. math::

   \begin{aligned}
   k_\mathrm{stored} &= ke \cdot factor \\
   b_\mathrm{stored} &= kd \cdot factor \\
   \mathrm{timeconst} &= 2 / b_\mathrm{stored} \\
   \mathrm{dampratio} &= b_\mathrm{stored} /
      (2 \sqrt{k_\mathrm{stored}})
   \end{aligned}

The positive convention preserves the same unclamped force-space response as
the equivalent direct stiffness/damping pair while allowing MuJoCo's
``refsafe`` timestep clamp to soften limits that are too stiff for the step
size. This update runs after MuJoCo has compiled or refreshed
``dof_invweight0``. If ``joint_limit_ke <= 0`` or ``joint_limit_kd <= 0``, the
solver restores MuJoCo's default ``solreflimit`` value ``(0.02, 1.0)``.

MJCF- or USD-authored ``solreflimit`` values are already native MuJoCo
parameters, so they are preserved verbatim through the
``model.mujoco.solreflimit`` custom attribute and are not rescaled. Neither
MJCF import nor USD import through the MuJoCo schema derives generic
``joint_limit_ke`` or ``joint_limit_kd`` values from ``solreflimit``; those
gains retain Newton builder defaults or values supplied by a generic schema.
An authored native value wins in :class:`~newton.solvers.SolverMuJoCo`, while
the generic gains remain available to other solvers. Imported joints that did
not author ``solreflimit`` keep MuJoCo's implicit default ``(0.02, 1.0)`` until
either generic gain is configured or edited, including edits made before
constructing the solver, at which point the Newton force-space scaling above is
used. ``model.mujoco.solreflimit_gain_baseline`` records the generic gains seen
at import time so that edits made before construction can be detected.

``model.mujoco.solreflimit_mode`` records how ``solreflimit`` should be
interpreted: Newton force-space gains, a raw authored MuJoCo value, or an
implicit MJCF default. This extra flag is needed because the two-component
``solreflimit`` value alone cannot distinguish an unauthored value from an
authored native value such as ``solreflimit="0 0"`` or USD
``mjc:solreflimit = [0, 0]``.

Authored raw ``solreflimit`` values are validated during solver construction
and eager :attr:`~newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES` or
:attr:`~newton.ModelFlags.JOINT_DOF_PROPERTIES` notifications on both backends. CUDA graph capture skips this host validation and leaves it
pending until the next eager solref update. Graph replay does not validate
values; call :meth:`~newton.solvers.SolverMuJoCo.notify_model_changed` with
either force-update flag outside capture after reassigning raw values to
check them. Joint-transform notifications do not validate joint-limit
parameters or consume pending validation.

On the MuJoCo Warp backend, runtime joint- and tendon-limit updates are
stored in ``solver.mjw_model.jnt_solref``, ``tendon_solref_lim``, and
``tendon_range`` per world. The corresponding arrays in the host template
``solver.mj_model`` are not updated; inspect the Warp arrays for current
values. The MuJoCo CPU backend keeps the host arrays synchronized.

.. note::

   ``SolverMuJoCo(..., save_to_mjcf=path)`` warns and retains a narrow range for
   equal joint limits. For ``SOLREF_MODE_FORCE_SPACE`` joints, it is not a
   fully semantic round-trip: MJCF only stores ``solreflimit``; it has no
   field for "use Newton force-space scaling with these gains". The exporter
   therefore only writes ``solreflimit`` for ``SOLREF_MODE_RAW`` joints
   (where the authored value carries the full intent). ``joint_limit_ke`` /
   ``joint_limit_kd`` from the original ``SOLREF_MODE_FORCE_SPACE`` /
   ``SOLREF_MODE_MJCF_DEFAULT`` joints will not be preserved; reapply
   them on the rebuilt model if you need those force-space gains.


.. _shape-material-contact-stiffness-and-damping:

Shape-material contact stiffness and damping
--------------------------------------------

:attr:`~newton.Model.shape_material_ke` and
:attr:`~newton.Model.shape_material_kd` are force-space stiffness and
damping (``N/m`` and ``N·s/m``), but their realized response depends on the
active mapping. On the force-space Newton-contacts path,
:class:`~newton.solvers.SolverMuJoCo` mixes the two shapes' gains and scales the
stiffness by ``1 - dmax`` and the sum of the bodies' translational
``body_invweight0[..., 0]`` values before writing per-contact ``solref``. Here
``dmax = solimp[1]``. This inverse-weight scaling is Newton's implemented
force-space contract. For pyramidal contacts with ``condim > 1``, the factor
also includes ``mu**2 * (1 + mu**2) / (impratio * (condim - 1))`` to account
for the summed pyramid-edge normal response. Here ``mu`` is the final sliding
friction after contact overrides. Elliptic and frictionless contacts retain
the inverse-weight factor alone. Because the pyramid factor scales the normal
gain by ``mu**2``, pyramidal contacts with small nonzero ``mu`` settle much more
slowly than ``ke`` suggests. Use ``cone="elliptic"`` when low friction and an
accurate normal response are both needed.

MuJoCo's impedance makes a contact respond as if the body were
``1 / (1 - d_eff)`` times heavier, where ``1 - d_eff = g / (dmax + g)``
and ``g`` is the factor above divided by the inverse weight. Shape-material
damping is scaled by ``1 / sqrt(1 - d_eff)`` more than stiffness. This matches
a single contact's damping ratio ``kd / (2 * sqrt(ke * m))``, but its natural
frequency remains ``sqrt(1 - d_eff)`` times lower. Each contact is tuned as if
it carried the whole body. At high effective impedance, ``N`` similar contacts
resisting the same motion give about ``1 / sqrt(N)`` of the damping ratio of
``N`` parallel spring-dampers.

Explicit per-contact stiffness and damping retain their existing conversion.
Outside the :ref:`mujoco-hydroelastic-patch-response`, both gains receive the
same scaling, preserving ``damping / stiffness`` before timestep limiting;
zero damping retains the critical-damping fallback. The hydroelastic patch
response uses its separate mapping below.

This resting-contact approximation is not the full scalar contact effective mass
:math:`(J M^{-1} J^T)^{-1}` for arbitrary articulated or off-center contacts.

``model.mujoco.solref_mode`` (per shape) records how
``shape_material_ke`` / ``shape_material_kd`` and ``mujoco.solref``
combine, with the same three states as joint limits. The names below are
internal constants; use the documented integer mode to select the
:ref:`hydroelastic patch response <mujoco-hydroelastic-patch-response>`:

* ``SOLREF_MODE_FORCE_SPACE`` (``0``) — Newton force-space gains; the per-contact
  factor above applies, with the hydroelastic exception below.
* ``SOLREF_MODE_RAW`` (``1``) — forward the authored ``mujoco.solref`` (e.g.
  from an MJCF/USD import) unchanged.
* ``SOLREF_MODE_MJCF_DEFAULT`` (``2``) — registered default; preserves MuJoCo's
  compile-time contact dynamics and the legacy unit-mass numerical
  ``convert_solref(ke, kd, 1, 1)`` round-trip in ``geom_solref``.

For USD input, call ``SolverMuJoCo.register_custom_attributes(builder)`` before
``builder.add_usd()``. A collider can select any of these three modes with the
custom integer attribute ``newton:mujoco:solref_mode``. An explicit selector
takes precedence over mode inference from ``mjc:solref``. The
:ref:`schema_resolvers` still determine the stiffness and damping imported for
the shape. Selecting raw mode (``1``) requires a per-collider ``mjc:solref``
value. With the selector omitted, an authored ``mjc:solref`` selects raw mode
and other colliders use mode ``2``.

MJCF and USD import do not derive ``shape_material_ke`` /
``shape_material_kd`` from the ``solref`` of a ``SOLREF_MODE_RAW`` shape.
``solref`` gives per-unit-mass gains with no single force-space equivalent, so
these shapes keep the material or builder values. Author force-space gains
explicitly (for example ``newton:contactStiffness`` and
``newton:contactDamping`` on the bound material) for solvers that read them,
such as :class:`~newton.solvers.SolverVBD`. A USD collider that is not in raw
mode (``mujoco.solref_mode`` is not registered, or the collider selects another
mode explicitly) still gets ke/kd from an authored ``mjc:solref`` through the
legacy conversion, because :class:`~newton.solvers.SolverMuJoCo` then reads
them.

.. _mujoco-hydroelastic-patch-response:

Hydroelastic patch response
~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. experimental::

   The hydroelastic patch response may change without prior notice.

For two hydroelastic shapes in force-space mode (``mujoco:solref_mode=0``),
the settings below enable a per-contact spring-damper response. Stiffness comes
from the pressure law and contact geometry. Damping comes from
:attr:`Contacts.rigid_contact_damping`. Enable
``HydroelasticSDF.Config(generate_damping=True)`` to populate it from the shapes'
``kd / ke`` ratios. Otherwise these pressure contacts have zero material damping
unless the buffer is set explicitly. The solver maps these gains through native
MuJoCo contact parameters. Contact frames stay orthonormal, so native sensors
and contact visualization need no rescaling.

Set the mode when adding each hydroelastic shape, before constructing the solver::

    newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
    cfg = newton.ModelBuilder.ShapeConfig(is_hydroelastic=True, sdf_max_resolution=64, kh=1.0e11)
    builder.add_shape_box(
        body, hx=0.002, hy=0.002, hz=0.002, cfg=cfg,
        custom_attributes={"mujoco:solref_mode": 0},
    )

The equivalent USD property belongs on each hydroelastic collider.

.. code-block:: usda

    custom int newton:mujoco:solref_mode = 0

Use MuJoCo-Warp with Newton contacts (``use_mujoco_contacts=False``),
``cone="elliptic"``, and Euler, implicit, implicitfast, or discrete integration::

    model = builder.finalize()
    solver = newton.solvers.SolverMuJoCo(model, use_mujoco_contacts=False, cone="elliptic")
    pipeline = newton.CollisionPipeline(
        model,
        sdf_hydroelastic_config=newton.geometry.HydroelasticSDF.Config(
            reduce_contacts=False, generate_damping=True
        ),
    )

Recreate the solver and CUDA graphs after changing which shapes select this
mode, the cone, or the integrator. Default, raw, and mixed pairs keep the existing
solver mapping. If at least two collision-enabled hydroelastic shapes select
force-space mode, an unsupported cone or integrator emits a :class:`NewtonWarning`
and keeps the existing mapping. Existing force-space hydroelastic scenes may need retuning.

Speculative rows keep their activation mapping until collision detection replaces them.
Classification is retained for the currently bound contact buffer and generation.
Refresh collision detection when switching back to an older buffer after body
motion or after buffers grow. Run an eager solver step before recapturing CUDA graphs.

Tune ``kh`` for stiffness with the default pressure law. Per-contact damping
overrides are honored, including zero; see
:ref:`hydroelastic damping <hydroelastic-contact-damping>` for generation and tuning.

For Euler, implicit, and implicitfast, this mapping gives the implicit normal
spring-damper law while the requested impedance lies within MuJoCo's limits.
At the upper impedance bound, the adapter caps the reference gains to avoid
excessive correction. This softens unresolved contacts and can increase their
equilibrium penetration; discrete integration already limits its constraint
regularization.

The lower bound adds artificial inertia at small contact stiffnesses or timesteps.
For a flat patch with identical contact Jacobians, the limiting added inertia is
about ``0.0001 * N`` times the body mass for ``N`` contacts. An undamped patch with
8,192 contacts at this bound can produce only about 55% of the expected initial
force, even though it balances a static load correctly. Smaller timesteps do not
remove this error. Discrete integration retains it; articulated systems with
joint damping also depend on MuJoCo's effective-mass scaling. Exact continuum
convergence is not guaranteed.

Friction targets removal of tangential velocity within one timestep for any
positive ``kf``; ``kf=0`` disables friction. For Euler, implicit, and implicitfast,
its correction rate follows the normal damping rate when impedance is clamped.
This avoids excessive tangential correction at the lower impedance bound.
Raise ``impratio`` to reduce creep below the friction limit. Friction remains
approximate and can still creep.

Use ``HydroelasticSDF.Config(reduce_contacts=False)``. Reduced contacts and
center-of-pressure matching remain follow-up work. The solver does not check
this setting. Rounding near a patch edge can also misclassify contacts and cause
small velocity kicks.


.. _mujoco-contact-solref-conversion:

Contact ``solref`` conversion
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For positive numeric ``ke`` and ``kd``, the legacy
``convert_solref(ke, kd, 1, 1)`` mapping writes:

.. math::

   \mathrm{timeconst} = 2 / kd, \qquad
   \mathrm{dampratio} = kd / (2 \sqrt{ke})

Under this unit-mass numerical mapping, ``sqrt(ke)`` behaves like a frequency
and holding the numerical damping ratio fixed requires ``kd`` to scale with
``sqrt(ke)``. This is not a dimensionally physical critical-damping rule for an
arbitrary contact mass. The force-space paths apply the stiffness and damping
scalings described above before this conversion; the formula then
describes the scaled numerical ``solref``, not an exact Jacobian-derived contact
response. See the implementation in
:github:`newton/_src/solvers/mujoco/kernels.py` and its force-space contact tests
in :github:`newton/tests/test_mujoco_solver.py`.

With MuJoCo's default ``refsafe`` guard enabled and Euler, RK4, implicit, or
implicitfast integration, MuJoCo-Warp evaluates positive ``solref`` using
``max(timeconst, 2 * dt)`` for the active constraint without
rewriting the stored value. Direct-format negative ``solref`` bypasses this
clamp. Once a requested positive ``timeconst`` falls below that floor, raising
the gains at a fixed damping ratio no longer hardens the effective response;
reduce the step passed to :meth:`~newton.solvers.SolverMuJoCo.step` instead. See
MuJoCo's `refsafe option
<https://mujoco.readthedocs.io/en/stable/XMLreference.html#option-flag-refsafe>`__.

For overdamped shape-material force-space gains and explicit per-contact gains,
except the :ref:`mujoco-hydroelastic-patch-response`, the adapter caps damping
when the requested time constant falls below this floor.
It adjusts the damping ratio to preserve stiffness. The damping cap applies
only to overdamped contacts. If the critical-damping time constant is below the
floor, MuJoCo can still soften the contact. Use a smaller timestep to retain
the requested gains.
With ``refsafe`` disabled or ``discrete`` integration, the adapter keeps the
supplied positive damping.
If you change the timestep, call :meth:`~newton.CollisionPipeline.collide` again
to refresh the contact parameters.

These ``SOLREF_MODE_*`` names describe internal mode values; they are not
public Newton symbols. By default, MJCF and USD import infer the mode from the
asset. Do not import the constants from ``newton._src`` to change
the mode from user code. For the hydroelastic opt-in, follow
:ref:`mujoco-hydroelastic-patch-response`.

.. note::

   ``use_mujoco_contacts=True`` does not apply the per-contact two-body
   factor — MuJoCo's internal ``contact_params`` averages per-geom
   ``solref``, which cannot reproduce the inverse-mass sum.
   ``SOLREF_MODE_FORCE_SPACE`` shapes fall back to the legacy
   ``convert_solref(ke, kd, 1, 1)`` approximation on that path.

For parameter interpretation, stability tradeoffs, and task-oriented guidance,
see :ref:`Tuning MuJoCo`.

.. _mujoco-contact-friction-solreffriction:

Contact friction ``solreffriction`` mapping
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For :class:`~newton.solvers.SolverMuJoCo`, ``kf`` maps to MuJoCo's per-contact
``solreffriction`` with elliptic friction cones (``cone="elliptic"``) and Newton
contacts (``use_mujoco_contacts=False``). It targets the force-space friction slope
``f = -kf * v`` below the Coulomb limit. The mapping is exact when the sum of
MuJoCo's translational ``body_invweight0`` values matches the contact's inverse
effective mass (the relevant diagonal of :math:`J M^{-1} J^T`) and the contact
operates at its maximum impedance ``dmax``. Very large ``kf`` saturates at
MuJoCo's refsafe stability bound, where the reference time constant is clamped
to twice the timestep.

The two shapes' ``kf`` values combine with the usual priority weighting:
the higher-priority shape wins, and equal priorities average. A resolved ``kf = 0`` makes the contact frictionless
(``condim = 1``), removing its sliding, torsional, and rolling friction rows.
Contacts of an explicit :ref:`contact pair <mujoco-contact-pairs>` ignore ``kf``.
If a positive ``kf`` cannot produce a positive, finite inverse-weight
denominator, ``solreffriction`` remains unset and MuJoCo inherits the normal
``solref``. The mapping is independent of the shape's ``solref_mode`` above,
which only governs the normal-direction ``solref``, except for the
:ref:`hydroelastic patch response <mujoco-hydroelastic-patch-response>`. Its
pressure contacts use a direct-format friction reference tied to the normal
response as described there; the ``refsafe`` bound above does not apply.

The slope is calibrated for the sliding friction rows. With ``condim > 3``, the
torsional and rolling rows share the same per-contact ``solreffriction`` and
MuJoCo scales their regularization by the corresponding friction-coefficient
ratios, so their effective damping deviates from ``kf`` accordingly.

Actuators
---------

Newton's per-DOF :attr:`~newton.Model.joint_target_mode` creates MuJoCo general actuators:

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Mode
     - MuJoCo actuator(s)
   * - :attr:`~newton.JointTargetMode.POSITION`
     - One actuator: ``gainprm = [kp]``, ``biasprm = [0, -kp, -kd]``.
   * - :attr:`~newton.JointTargetMode.VELOCITY`
     - One actuator: ``gainprm = [kd]``, ``biasprm = [0, 0, -kd]``.
   * - :attr:`~newton.JointTargetMode.POSITION_VELOCITY`
     - One actuator: ``gainprm = [1]``, ``biasprm = [0, -kp, -kd]``, whose
       ``ctrl`` is the force ``kp * (target_q + ref) + kd * target_qd``.
       Ball joints, axes that ``mujoco:actuator`` rows with
       ``ctrl_source=JOINT_TARGET`` target, and native MuJoCo
       (``use_mujoco_cpu=True``) get two actuators instead — a
       position actuator (``gainprm = [kp]``, ``biasprm = [0, -kp, 0]``) and
       a velocity actuator (``gainprm = [kd]``, ``biasprm = [0, 0, -kd]``).
   * - :attr:`~newton.JointTargetMode.NONE`,
       :attr:`~newton.JointTargetMode.EFFORT`
     - No MuJoCo actuator created.

:attr:`~newton.Model.joint_effort_limit` clamps the total actuator force via
``actfrcrange`` on prismatic, revolute, and D6 joints. A zero limit suppresses
actuator force; at construction, negative limits on non-loop joints in any
world raise a ``ValueError`` naming the joint and value. Actuators are retained
so that changing the effort limit and calling
:meth:`~newton.solvers.SolverMuJoCo.notify_model_changed`
with :attr:`~newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES` can enable them again.
MJCF cannot represent a zero joint actuator-force range, so ``save_to_mjcf``
raises an actionable error when such a joint has an actuator; omit that option
to simulate it. Joints without actuators can be exported with the unused clamp
disabled. :attr:`~newton.Control.joint_f` bypasses the actuator force clamp.

For ball joints, effort limits are forwarded as ``forcerange`` on each actuator.

Native MJCF scalar joints retain their imported asymmetric or disabled force
limits while ``joint_effort_limit`` equals its imported value. A different value
selects a symmetric limit, including a zero-force clamp for zero. This applies
to builder edits, solver construction, and ``JOINT_DOF_FORCE_PROPERTIES``
notifications. Restoring the imported value restores the source limit. Each
replicated world retains its own choice; untouched unlimited worlds stay
unlimited when another world enables a limit.

The single :attr:`~newton.JointTargetMode.POSITION_VELOCITY` actuator behaves
like the actuator pair: the solver keeps each target while its
:class:`~newton.Control` array is ``None`` and recomputes ``ctrl`` every step
from the kept targets and the notified gains. Code that reads MuJoCo's
actuator arrays (``nu``, ``ctrl``, ``actuator_force``) sees one row per such
axis, and a model written with ``save_to_mjcf`` takes that force as ``ctrl``.
MuJoCo Warp's ``ctrl`` is float32, so the velocity force is rounded together
with ``kp * (target_q + ref)`` and is lost when it is smaller than about
``6e-8 * kp * |target_q + ref|``, which the actuator pair kept.

.. _mujoco-imported-gains:

For native MJCF scalar position-only drives with ``dampratio`` and nonzero scalar gear,
:meth:`~newton.ModelBuilder.finalize` resolves :attr:`~newton.Model.joint_target_kd`
from the composed articulation's reference-pose inertia, joint armature, and
position gain. Ball drives resolve each Newton angular target axis separately.
Other Newton solvers can use the resulting damping without constructing
``SolverMuJoCo``. Import stores provisional damping derived from the source model;
changing it before finalization, including to zero, overrides automatic resolution.
Assigning the same value leaves it automatic. Ball targets track overrides per
axis. Finalization leaves the builder unchanged, so it can be copied, composed,
and finalized again.

Resolution runs after the initial body variant has been selected and uses one
batched mass-matrix calculation.
Actuator or tendon armature excludes only its owning articulation; unassigned
ownership conservatively excludes the whole model. Free-joint armature also
defers its owning articulation because MuJoCo applies it at the body origin. Those cases, unsupported
topology, and singular or numerically ill-conditioned inertia retain deferred
resolution through ``SolverMuJoCo``. Resolved articulations do not have their core
coefficients rewritten by solver construction. Legacy MJCF joint targets resolve
at solver construction, initializing zero damping entries and preserving nonzero
overrides. Native imports track explicit overrides, including zeros, across both
resolution paths.

Once resolved, target gains are concrete coefficients: later inertia
edits, including body-variant changes, do not recompute them. Set the core gains
explicitly, or edit and finalize the builder again. With ``SolverMuJoCo``, notify
:attr:`~newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES` after model gain edits.
Direct MuJoCo actuators retain their existing runtime ``dampratio`` resolution.

The full MuJoCo general-actuator model (arbitrary gain/bias/dynamics types
and parameters, explicit transmission targets, ctrl/force/act ranges) is
only reachable through the ``mujoco`` :ref:`custom-attribute namespace <mujoco-custom-attributes>`.
The :doc:`newton.solvers.mujoco </api/newton_solvers_mujoco>` helpers
``add_actuator_dcmotor``, ``add_actuator_general``, ``add_actuator_motor``, ``add_actuator_position``,
and ``add_actuator_velocity`` author complete
actuator rows from a typed ``ActuatorTarget``. Scalar and D6 joints support
local or absolute DOF selection. Ball/free joints instead require an explicit
native MuJoCo gear vector: ball-joint torque is in the child body frame;
free-joint force is in the world frame at the body origin, and its torque is
in the child body frame. These are different from Newton's parent-frame,
COM-based DOF convention. Use :attr:`~newton.Control.joint_f` for forces in
Newton's DOF convention.
Additional actuators declared this way are appended after the joint-target
actuators — see ``SolverMuJoCo._init_actuators``.

MJCF ``<dcmotor>`` actuators follow this MuJoCo-specific path. The importer uses
MuJoCo's native parser to resolve electrical, controller, thermal, cogging, and
LuGre parameters, including inherited defaults, into the existing actuator
parameter arrays for both the CPU and MuJoCo-Warp backends. Importing these
shortcuts requires the optional ``mujoco-core`` package and raises ``ImportError``
with installation guidance when it is unavailable. Install ``newton[sim]`` to
include MuJoCo. Ordinary MJCF and compiled ``<general>`` actuator import do not
require MuJoCo; parsing DC-motor shortcuts does not require MuJoCo-Warp.
Commands use the MJCF actuator order in ``control.mujoco.ctrl``. The supported
``input`` signatures each consume one control value: ``voltage``, ``pos``, or
``vel``, using native MuJoCo keywords only.
MuJoCo's ``ff``, ``none``, and combined multi-input signatures are not yet
supported by Newton's one-control-per-actuator mapping. Compiled MJCF
``<general>`` and USD ``MjcActuator`` rows preserve the low-level parameter
arrays and a supported ``input`` or ``mjc:ctrlSpec`` value, respectively.

The MJCF importer and :func:`~newton.solvers.mujoco.add_actuator_dcmotor`
set :attr:`~newton.solvers.SolverMuJoCo.CtrlType.DCMOTOR`
to mark resolved DC-motor parameters as construction-time
properties; use the helper or importer to populate the associated parameters.
Runtime edits to ``actuator_gainprm``,
``actuator_biasprm``, ``actuator_dynprm``, and ``actuator_forcerange`` are ignored
for these rows to preserve the native compiler's output. Compiled MJCF and USD
DC motors instead use ``CtrlType.GENERAL`` with ``actuator_gaintype`` set to DC motor:
their low-level arrays remain runtime-editable, including after saving and
reimporting compiled MJCF. Compilation preserves the dynamics, not the shortcut's
authoring-time parameter ownership.

Actuator damping and armature are preserved on both backends, for all actuator
types. MJCF ``damping`` accepts one, two, or three coefficients:
the first is stored in ``mujoco:actuator_damping`` and the remaining two in
``mujoco:actuator_dampingpoly``. Partial overrides retain inherited trailing
coefficients; otherwise omitted coefficients default to zero. Compiled USD rows can author
the corresponding ``mjc:damping`` scalar and ``mjc:dampingPoly`` pair. These
passive properties are set at solver construction, must be uniform across
replicated worlds, and are not refreshed by ``notify_model_changed(ACTUATOR_PROPERTIES)``.
The solver rejects mismatched passive properties or control signatures across worlds,
including on compiled ``GENERAL`` rows. Worlds must also have matching actuator row counts.
Both scale with the square of the transmission gear, so ``actuator_gear`` stays
per-world and runtime-editable for damped actuators too.
DC-motor trajectory parity with native MuJoCo is tested with ``integrator="euler"``;
MuJoCo-Warp's approximate implicit DC-motor derivatives can produce different
trajectories with ``implicitfast``.

In multi-world models, corresponding high-level ``<dcmotor>``
actuators (including those created by the helper) must have identical parameters because MuJoCo-Warp replicates one
compiled template model across worlds.

This native, stateful MuJoCo actuator is distinct from
:class:`~newton.actuators.ClampingEffortSpeed`, which is a stateless Newton
clamping stage and does not model winding current, thermal effects, cogging, or
LuGre friction.

For programmatic authoring, use the same typed targets as the other MuJoCo helpers::

    from newton.solvers import mujoco

    actuator = mujoco.add_actuator_dcmotor(
        builder,
        target=mujoco.ActuatorTarget.joint(joint),
        motorconst=(0.05,),
        resistance=2.0,
        input="voltage",
        ctrlrange=(-12.0, 12.0),
    )

The helper registers MuJoCo custom attributes automatically and returns the
actuator row index for ``control.mujoco.ctrl``. It requires native MuJoCo to
resolve shortcut parameters, but does not compile a model or import MuJoCo-Warp.


.. _mujoco-equality-constraints:

Equality constraints
--------------------

Use :class:`~newton.solvers.SolverMuJoCo.EqType` for MuJoCo equality
constraint types.

Each row's ``data[...]`` reference below points into MuJoCo's
`equality.data <https://mujoco.readthedocs.io/en/stable/XMLreference.html#equality>`_
array; slot layout depends on the constraint type.

.. list-table::
   :header-rows: 1
   :widths: 20 25 55

   * - Newton type
     - MuJoCo equivalent
     - Notes
   * - :attr:`~newton.solvers.SolverMuJoCo.EqType.CONNECT`
     - ``mjEQ_CONNECT``
     - Anchor forwarded in ``data[0:3]``.
   * - :attr:`~newton.solvers.SolverMuJoCo.EqType.WELD`
     - ``mjEQ_WELD``
     - Anchor forwarded in ``data[0:3]``, relative pose in ``data[3:10]``,
       torque scale in ``data[10]``.
   * - :attr:`~newton.solvers.SolverMuJoCo.EqType.JOINT`
     - ``mjEQ_JOINT``
     - Polynomial coefficients forwarded in ``data[0:5]``.
   * - :attr:`~newton.solvers.SolverMuJoCo.EqType.TENDON`
     - ``mjEQ_TENDON``
     - Couples two ``mujoco:tendon`` lengths (``equality_constraint_tendon1``
       and ``equality_constraint_tendon2``). Polynomial coefficients forwarded
       in ``data[0:5]``. MJCF and programmatic authoring only; USD import is not
       supported yet.
   * - Mimic
     - ``mjEQ_JOINT``
     - Added via :meth:`~newton.ModelBuilder.set_joint_mimic`. Maps the
       offset / multiplier in :attr:`~newton.Model.joint_mimic_coeffs` to
       polynomial coefficients. Revolute, prismatic, and D6 joints are
       supported. Multi-axis D6 relationships produce one equality per
       matching pair of scalar axes.

Newton's core API does not expose equality constraints as a dedicated
builder call. Construct them with the
:doc:`newton.solvers.mujoco </api/newton_solvers_mujoco>` helpers
``add_equality_connect``, ``add_equality_weld``, ``add_equality_joint``, and
``add_equality_tendon``,
then read or update finalized fields via
``model.mujoco.equality_constraint_*``:

.. code-block:: python

   from newton.solvers import mujoco

   mujoco.add_equality_connect(builder, body1, body2, anchor=(0.0, 0.0, 0.0))

The helpers write rows in the MuJoCo
:ref:`custom-attribute namespace <mujoco-custom-attributes>`. The equivalent
lower-level form uses :meth:`~newton.ModelBuilder.add_custom_values` with the
``mujoco:equality_constraint_*`` keys; fields that do not apply to connect
constraints retain their registered defaults.

.. code-block:: python

   import newton
   import warp as wp

   builder.add_custom_values(
       **{
           "mujoco:equality_constraint_type": int(
               newton.solvers.SolverMuJoCo.EqType.CONNECT
           ),
           "mujoco:equality_constraint_body1": body1,
           "mujoco:equality_constraint_body2": body2,
           "mujoco:equality_constraint_anchor": wp.vec3(0.0, 0.0, 0.0),
           "mujoco:equality_constraint_enabled": True,
       }
   )

``mujoco:equality_constraint_world`` has ``references="world"``, so omitting
it assigns the row to ``builder.current_world``. Pass an explicit world index,
including ``-1`` for the global world, when that is the intended owner instead.

.. _mujoco-loop-closures:

Loop closures
-------------

Loop-closing joints (see :ref:`Loop closure` for the general authoring
pattern) are not emitted as MuJoCo joints; instead the solver constrains
the relative motion of the two bodies according to the joint type:

- :attr:`~newton.JointType.FIXED` — all 6 relative DOFs constrained
  (relative position and orientation locked).
- :attr:`~newton.JointType.REVOLUTE` — 5 DOFs constrained; one rotational
  DOF about the hinge axis remains free.
- :attr:`~newton.JointType.BALL` — the 3 translational DOFs constrained;
  all 3 rotational DOFs remain free.

Other joint types used as loop closures
(:attr:`~newton.JointType.PRISMATIC`, :attr:`~newton.JointType.FREE`,
:attr:`~newton.JointType.DISTANCE`, :attr:`~newton.JointType.ROD`) emit a
warning and are silently skipped — the loop is *not* closed. A
:attr:`~newton.JointType.D6` is dispatched by its degrees of freedom: one
angular axis behaves as a revolute closure and three as a ball closure;
any other configuration is skipped.

Only the kinematic coupling implied by the joint type is enforced. Any
drive (``joint_target_q`` / ``joint_target_qd``, PD gains,
``control.joint_f``), joint limits, armature, friction, and
effort/velocity limits authored on the loop-closing joint are **ignored**
by :class:`~newton.solvers.SolverMuJoCo`. Loop-joint DOFs and coordinates
are excluded from MuJoCo's ``nq`` / ``nv``.


Tendons
-------

MuJoCo's fixed and spatial tendons use the
:ref:`custom-attribute namespace <mujoco-custom-attributes>`: populated
on import from MJCF/USD and parsed into MuJoCo's tendon structures by
``SolverMuJoCo._init_tendons``. To author tendons programmatically, use
``add_tendon_fixed`` and ``add_tendon_spatial`` from
:doc:`newton.solvers.mujoco </api/newton_solvers_mujoco>`. Spatial tendons support ``site``,
``geom``, and ``pulley`` wrap elements; any other wrap type and any
degenerate tendon definition produces a warning and is skipped rather
than raising.

These provider tendons are separate from Newton's experimental
:doc:`massless routed tendons </tendons>` used by XPBD and VBD. There is no
automatic conversion between native ``Model.tendon_*`` routes and
``model.mujoco.tendon_*`` data. USD ``MjcTendon`` import and tendon-actuator
target resolution use the provider path; see
:doc:`/concepts/usd_parsing` for supported path attributes.

Fixed-tendon joint entries store their Newton joint index in
``model.mujoco.tendon_joint`` and an optional absolute model DOF index in
``model.mujoco.tendon_joint_dof`` (default ``-1``). When MJCF import merges
multiple scalar ``hinge``/``slide`` joints on one body into a single
:attr:`~newton.JointType.D6` joint, ``tendon_joint_dof`` selects the specific
scalar DOF within ``tendon_joint``; ``-1`` uses scalar ``tendon_joint`` lookup,
as emitted by USD ``MjcTendon`` import and ``add_tendon_fixed`` (which still
requires scalar revolute or prismatic joints).

For force-based limit gains, set ``model.mujoco.tendon_limit_ke`` (stiffness
[N/m]) and ``tendon_limit_kd`` (damping [N s/m]), select force-space authoring
with ``tendon_solref_limit_mode = 0``, then notify
:attr:`~newton.ModelFlags.TENDON_PROPERTIES`. For angular tendon coordinates,
the corresponding units are [N m/rad] and [N m s/rad]. The solver converts
these gains to ``solreflimit`` using tendon inverse inertia and impedance,
and refreshes the conversion after inertia changes, as it does for joint limits.
MuJoCo impedance and timestep clamping still affect transient response.

``tendon_solref_limit_mode`` follows the joint-limit authoring convention:
0 selects Newton force gains, 1 preserves authored MuJoCo parameters, and 2
uses MuJoCo's implicit default. Tendons default to mode 1 and report their
equivalent force gains after solver initialization. In force-space mode,
zero stiffness disables the limit without changing the authored ``tendon_range``.
Limit damping is independent of passive ``tendon_damping``. Tendon limits must
already be enabled in the imported model.

.. code-block:: python

    model.mujoco.tendon_limit_ke.fill_(100.0)
    model.mujoco.tendon_limit_kd.fill_(20.0)
    model.mujoco.tendon_solref_limit_mode.zero_()  # Newton force-space mode
    solver.notify_model_changed(newton.ModelFlags.TENDON_PROPERTIES)


.. _mujoco-flexes:

Particles and flexes
--------------------

:class:`~newton.solvers.SolverMuJoCo` simulates the springs, triangles, and
tetrahedra of its model as MuJoCo
`flexes <https://mujoco.readthedocs.io/en/stable/XMLreference.html#deformable-flex>`__.
Like rigid bodies, deformables are simulated whenever they are in the model the
solver receives; to split them between solvers, use
:class:`~newton.solvers.experimental.coupled.SolverCoupled`, whose entries see
only the particles they own. Elements whose particles all lack
:attr:`~newton.ParticleFlags.ACTIVE` belong to another solver and are skipped.
Particles that belong to no element, such as MPM grains, have no MuJoCo
representation and are left untouched.

Each particle of a converted element becomes a MuJoCo body with three slide
joints placed at its initial position, and ``State.particle_q`` /
``particle_qd`` are synchronized with those joints every step. Particles with
zero mass or without :attr:`~newton.ParticleFlags.ACTIVE` get no joints. They
are pinned at their ``particle_q`` in each world and follow it when it changes.
:meth:`~newton.solvers.SolverMuJoCo.reset` restores flex particles with
:attr:`~newton.StateFlags.PARTICLE_Q` and :attr:`~newton.StateFlags.PARTICLE_QD`.
``State.particle_f`` is applied to the joints of simulated particles.

Elements that no authored flex covers are grouped into one flex per
dimension:

.. list-table::
   :header-rows: 1
   :widths: 25 20 55

   * - Newton elements
     - Flex
     - Parameters
   * - Tetrahedra
     - 3D
     - ``young`` and ``poisson`` from the Lamé parameters in ``tet_materials``.
   * - Triangles
     - 2D
     - ``young`` and ``poisson`` from the Lamé parameters in ``tri_materials``,
       with unit ``thickness`` and membrane (stretch) elasticity only.
   * - Springs
     - 1D
     - With the ``"discrete"`` integrator, a constraint on the edge lengths of
       springs with ``spring_stiffness``. With the other integrators,
       ``edgestiffness`` and ``edgedamping`` from ``spring_stiffness`` and
       ``spring_damping``. Stretch only: 1D flexes resist bending only when
       ``young`` is set through ``add_flex``.

MuJoCo's ``"discrete"`` integrator, the default for models with flexes, does
not support 1D edge stiffness and damping, and MuJoCo recommends edge
constraints in their place. Springs with a positive stiffness therefore keep
their rest lengths there, as with ``edgeequality=True`` in ``add_flex``, and
their stiffness and damping values are not used. The constraint covers every
edge of a flex, so springs without stiffness that share a flex with stiff ones
are constrained too, with a warning. To simulate the springs
themselves, pass ``integrator="euler"`` or ``"rk4"``, or ``"implicitfast"``
for models without elastic flexes. MuJoCo then applies edge stiffness and
damping as explicit passive forces, so a spring chain with stiffness ``k`` and
particle mass ``m`` is stable only for time steps below about
``sqrt(m / k)``. Positive ``edgestiffness`` and ``edgedamping`` values passed
to ``add_flex`` always reach MuJoCo, which rejects them with the ``"discrete"``
integrator.

A triangle whose particles all belong to a tetrahedral flex is skipped, so the
surface triangles of a tetrahedral mesh do not form a second flex. Springs are
always converted, as in Newton's other solvers. Springs whose particles all
belong to a 2D or 3D flex, such as cloth springs, form a separate flex that
does not collide, so it does not push the cloth apart.
MuJoCo stores one material per flex, so non-uniform values are averaged with a
warning. Flex rest shapes come from ``Model.particle_q``, and flex radius and
friction come from ``particle_radius`` and ``particle_mu``. Flexes collide with
each other and with shapes that have :attr:`~newton.ShapeFlags.COLLIDE_PARTICLES`,
including shapes that do not collide with other shapes. A flex collides with
itself only when ``selfcollide`` is set through ``add_flex``. Flexes have
sliding friction (MuJoCo ``condim`` 3) and priority 0. A flex contact uses the
``condim`` of the side with the higher priority and, at equal priority, the
higher ``condim`` of its flex and shape, so a
:attr:`~newton.ShapeFrictionMode.NONE` shape makes flex contacts frictionless
only if it has a positive ``mujoco:geom_priority``. Flex
contacts require ``use_mujoco_contacts=True``; the solver rejects models with
flexes otherwise. In exported contacts, the flex side has shape
``-1``; :class:`~newton.sensors.SensorContact` and the viewer skip these
contacts. With separate worlds, every world must have the same elements,
element materials, particle masses, radii, and active flags, and authored
flexes, because MuJoCo builds the flexes from the first world.

To control a flex directly, use ``add_flex`` from
:doc:`newton.solvers.mujoco </api/newton_solvers_mujoco>` on existing Newton
tetrahedra, triangles, or springs. Each call creates a separate flex, so
elements with different materials need not be averaged. It also
exposes MuJoCo-only settings such as 2D bending (``elastic2d``),
self-collision, edge equality constraints (``edgeequality``), and per-flex
contact parameters. Settings left as ``None`` are
derived as in the table above.

Set up an authored flex in this order:

1. Create the Newton elements on the builder.
2. Call ``add_flex`` with their indices. It registers the MuJoCo custom
   attributes on the builder automatically, so
   :meth:`~newton.solvers.SolverMuJoCo.register_custom_attributes` does not
   need to be called first.
3. Finalize the model.
4. Construct :class:`~newton.solvers.SolverMuJoCo`.

.. code-block:: python

   import newton
   from newton.solvers import SolverMuJoCo, mujoco

   builder = newton.ModelBuilder()

   start = builder.tri_count
   builder.add_cloth_grid(...)

   mujoco.add_flex(
       builder,
       triangles=range(start, builder.tri_count),
       elastic2d="both",
       thickness=1.0e-3,
       selfcollide="auto",
   )

   model = builder.finalize()
   solver = SolverMuJoCo(model)

When flexes are created, an ``"implicit"`` or ``"implicitfast"``
integrator taken from the model's custom attributes or Newton's default is
replaced by ``"discrete"``, because MuJoCo rejects flex elasticity with those
integrators. Newton's
triangle damping, drag, and lift, tetrahedron damping, and dihedral bending
edges are not converted.

Each flex particle adds three DOFs, and MuJoCo's default ``"newton"`` solver
factorizes a dense matrix over all DOFs of a world, so its cost grows quickly
with the particle count. Pass ``solver="cg"`` for flexes with more than a few
dozen particles, as in the ``mujoco_flex`` example
(``python -m newton.examples mujoco_flex``).

.. note::

   Flex support awaits a MuJoCo Warp release with
   `google-deepmind/mujoco_warp@3cbc2f3 <https://github.com/google-deepmind/mujoco_warp/commit/3cbc2f3599a4f9143f36e6bfea2aa44639e3ac22>`__,
   which brings flex performance improvements and fixes flexes resting about
   ``gap`` below planes. Until then, set the ``gap`` of planes that support
   flexes to zero.


.. _mujoco-collision-pipeline:

Collision pipeline
------------------

:class:`~newton.solvers.SolverMuJoCo` uses MuJoCo's built-in collision
detection by default. Construct it with ``use_mujoco_contacts=False``
to feed contacts computed by Newton's own collision pipeline into
:meth:`~newton.solvers.SolverMuJoCo.step` instead.
Newton's pipeline supports non-convex meshes, SDF-based contacts, and
hydroelastic contacts, which are not available through MuJoCo's collision
detection.

With :class:`~newton.solvers.SolverMuJoCo` using MuJoCo Warp,
``integrator="rk4"`` and ``use_mujoco_contacts=False`` reuse contact positions,
distances, and normals at RK4's intermediate stages. This can reduce contact
accuracy as bodies move, and the solver warns at construction. Use
``integrator="implicitfast"`` or ``use_mujoco_contacts=True`` to avoid this
limitation.

Newton contacts also carry the surface velocity of meshes created with
``enable_surface_velocity=True`` (see :class:`~newton.Mesh`), which the solver
forwards to MuJoCo's per-contact ``surfacevel`` to drive the friction rows.
They carry a linear velocity only, so torsional friction (``condim`` 4 and 6)
treats a spinning mesh as still. MuJoCo's collision detection has no per-vertex
surface velocity, so these meshes act as still surfaces with
``use_mujoco_contacts=True``.

Collision filtering
~~~~~~~~~~~~~~~~~~~

MuJoCo gives every geom two 32-bit masks, ``contype`` and ``conaffinity``.
Together, these masks decide whether two geoms are allowed to collide. For a
candidate pair ``a, b``, the mask test passes when
``(contype_a & conaffinity_b) != 0`` or
``(contype_b & conaffinity_a) != 0``. MuJoCo then applies other selection
rules, including same-body suppression and body-wide ``<exclude>`` elements;
explicit ``<pair>`` elements bypass the automatic mask test. See MuJoCo's
`collision selection documentation
<https://mujoco.readthedocs.io/en/stable/computation/index.html#selection>`__
and the `geom mask attributes
<https://mujoco.readthedocs.io/en/stable/XMLreference.html#body-geom>`__.

**Importing MJCF masks.**

:meth:`~newton.ModelBuilder.add_mjcf` resolves inherited ``contype`` and
``conaffinity`` values and determines which shape pairs may collide. It stores
the same result in Newton collision groups and explicit excluded pairs. The
original 32-bit values are also retained as
``model.mujoco.contype`` and ``model.mujoco.conaffinity`` custom attributes
for a lossless round trip back to MuJoCo.

A *mask domain* is the set of shapes whose mask bits were authored together.
Each :meth:`~newton.ModelBuilder.add_mjcf` call creates a new domain and records it
in the internal ``model.mujoco.collision_mask_domain`` attribute. The domain
is only a source label. It is not another collision mask and does not enable
or disable contacts. When :meth:`~newton.ModelBuilder.add_builder` combines
separately built models, it gives the copied domains new IDs so they remain
distinct from domains already in the destination builder.

**Choosing masks for a MuJoCo solver.**

With ``use_mujoco_contacts=True``, preserved source masks are forwarded
verbatim only when every selected collision shape has masks from the same
domain and those masks already enforce all active Newton pair filters.
Same-body filtering and imported body-wide ``<exclude>`` elements also count
as enforced. This path preserves the source MJCF exactly. For a single import,
the original masks therefore remain the source of truth even if its Newton
collision groups are later edited.

A native shape, shapes from more than one domain, or a new Newton pair filter
can make the original masks unsafe to reuse. The solver then lists the shape
pairs that Newton allows and creates new MuJoCo masks that reproduce that
list.

**Example: combining two MJCF files.**

Suppose file A and file B both use bit 0. In file A, bit 0 may control contacts
between its floor and spheres. File B may reuse bit 0 for its own shapes. The
files were authored independently, so that shared number says nothing about
how a shape from A should interact with a shape from B.

After both files are added to one builder, Newton's collision groups and
excluded pairs define those new cross-file interactions. Copying the original
masks would make MuJoCo treat bit 0 as one global rule and could allow or block
the wrong cross-file pairs. Because the shapes have different domains, the
solver instead creates new masks from Newton's final list of allowed pairs.

**Compiling Newton filtering to MuJoCo masks.**

MuJoCo provides only 32 mask bits. One bit can encode all collisions between
one set of shapes and another set. In graph terminology, that rule is a
complete bipartite graph, or biclique. The solver tries to reproduce Newton's
full list of allowed pairs using at most 32 such rules. It is guaranteed to
find an exact result for up to 33 selected shapes and often handles much larger
models whose collision groups have a regular structure.

Finding that result requires checking every shape pair, so models above 256
selected shapes or 1,024 explicit excluded pairs skip this search. When the
search is skipped or its rules do not fit in 32 bits, the solver encodes the
collision groups alone and relies on body-wide excludes for the excluded pairs.
The groups take one bit per positive group with more than one shape, or
``ceil(log2(n))`` bits for ``n`` negative groups if that is more, because the
negative groups reuse the bits of the positive groups. One more bit is shared
by all single-shape positive groups if there is a negative group. If they need
more than 32 bits, leave no bit for flexes, or an excluded pair between two
bodies is not covered by an exclude, the solver uses the established legacy
graph-color approximation, which may allow extra contacts.

.. _mujoco-margin-gap-mapping:

Margin and gap mapping
~~~~~~~~~~~~~~~~~~~~~~

:attr:`~newton.Model.shape_margin` maps to MuJoCo
``geom_margin`` and :attr:`~newton.Model.shape_gap` maps to ``geom_gap``;
authored contact-pair values similarly map to ``pair_margin`` and ``pair_gap``.
The solver forwards margin and gap values at construction on both the CPU and
MuJoCo Warp backends; runtime property updates apply only to the MuJoCo Warp
backend. MuJoCo reports surface
distances in ``(margin, margin + gap]`` as inactive contacts without contact
force. See :ref:`margin and gap semantics
<margin-gap-semantics>` for Newton's contact geometry and MuJoCo's `margin and
gap model
<https://mujoco.readthedocs.io/en/stable/computation/index.html#margin-and-gap>`__
for the three contact regimes.

MJCF and USD margin/gap values use direct MuJoCo 3.9+ semantics. The
deprecated ``legacy_margin_gap=True`` option of
:meth:`~newton.ModelBuilder.add_mjcf` and :meth:`~newton.ModelBuilder.add_usd`
restores Newton's pre-3.9 import translation of geom margins. For files
authored against MuJoCo 3.8 or earlier, subtract the gap from each margin the
option adjusts instead: MJCF geom margins set directly or through a default
class, and USD ``mjc:margin`` values that set the shape margin (subtract
``mjc:gap``). Change a default-class margin in the class only if every geom
that inherits it has the same gap; otherwise set the margin on each geom.
Geoms without a margin, ``newton:contactMargin`` values, and contact pair
margins are unaffected.

**Multi-contact CCD.** Constructing
:class:`~newton.solvers.SolverMuJoCo` with ``enable_multiccd=True``
allows up to four contact points per geom pair instead of one. MuJoCo Warp
currently remains single-contact for cylinder--box;
see :ref:`Geometry Pair Contact Behavior`.


.. _mujoco-contact-pairs:

Contact pairs
-------------

Newton's core API does not expose explicit MuJoCo-style ``<pair>``
contact overrides. They are implemented through the MuJoCo
:ref:`custom-attribute namespace <mujoco-custom-attributes>` and
parsed into MuJoCo's geom-pair contact structures by
``SolverMuJoCo._init_pairs``. To author a pair programmatically, use
``add_contact_pair`` from :doc:`newton.solvers.mujoco </api/newton_solvers_mujoco>`.

With ``use_mujoco_contacts=False``, an explicit pair sets the ``condim``,
friction, ``solref``, ``solreffriction``, ``solimp``, and margin of the
contacts that Newton's collision pipeline emits for its two geoms, in place of
the geom and shape-material values. Newton's per-contact stiffness, damping,
and friction scale still apply. The pair does not create contacts: Newton's
collision settings decide which contacts exist.


Multi-world support
-------------------

For a model with multiple worlds, :class:`~newton.solvers.SolverMuJoCo`
builds a shared MuJoCo topology across worlds via ``mujoco_warp``. The native
MuJoCo CPU backend (``use_mujoco_cpu=True``) supports single-world models only.
Bodies, joints, equality constraints, mimic relationships, primitive geoms,
and sites must have matching layouts. With ``use_mujoco_cpu=False``, mesh,
heightfield, and cone assets, scales, and convex-hull counts may differ across worlds. Collision
flags may also differ when Newton supplies contacts. Native MuJoCo contacts
require matching collision flags, groups, and exclusions for corresponding geom
slots. With native contacts,
per-world mesh scales are compiled into the MuJoCo assets, so changing their
:attr:`~newton.Model.shape_scale` after construction raises ``ValueError``;
recreate the solver to resize them. The solver validates
compatibility at construction and raises ``ValueError`` on a mismatch.

In a multi-world model, bodies, joints, equality constraints, and mimic
relationships cannot have a negative world index — assigning any of them to
the global world raises ``ValueError``. Only shapes may live in the global
world (-1); they are shared across all worlds without replication.
Single-world models have no such restriction.


Runtime state synchronization
-----------------------------

Each call to :meth:`~newton.solvers.SolverMuJoCo.step` goes through the
same three-phase cycle:

1. **Push Newton → MuJoCo.** ``SolverMuJoCo._apply_mjc_control`` and
   ``SolverMuJoCo._update_mjc_data`` transfer the Newton ``State``
   and ``Control`` inputs to MuJoCo's working data. On MuJoCo Warp,
   ``SolverMuJoCo._push_inputs_to_mjwarp`` does both in one launch. When
   ``use_mujoco_contacts=False``, Newton-side contacts are also
   converted before the integrator runs.
2. **Integrate.** ``mujoco_warp`` steps the MuJoCo model forward by ``dt``.
3. **Pull MuJoCo → Newton.** ``SolverMuJoCo._update_newton_state``
   populates the output ``State`` from the integrated MuJoCo data.
   Kinematic roots pass through unchanged from ``state_in`` (see
   `Kinematic links and fixed roots`_).

Substeps that only feed the next substep can skip parts of this cycle with
``step(..., state_in_flags=..., state_out_flags=...)``: the joint and force
push, the joint pull, and the forward kinematics. MuJoCo then continues from its
own state, and the caller keeps the Newton state consistent. See
:meth:`~newton.solvers.SolverMuJoCo.step` for what each flag skips and what the
caller must provide. With MuJoCo contacts, a typical substep loop reads everything
on its first substep and writes everything on its last:

.. code-block:: python

   for substep in range(substeps):
       first, last = substep == 0, substep == substeps - 1
       solver.step(
           state_0,
           state_1,
           control,
           contacts,
           dt,
           state_in_flags=newton.StateFlags.ALL if first else newton.StateFlags.NONE,
           state_out_flags=newton.StateFlags.ALL if last else newton.StateFlags.NONE,
       )
       state_0, state_1 = state_1, state_0

Request ``CONTACT_F`` with ``solver.observables(..., contacts=contacts)`` and pass
the container to ``solver.step(..., observables=observables)``. Forces are written
to ``observables.contact_f``; with ``use_mujoco_contacts=True``, the step also
fills the supplied ``contacts`` with contact geometry. See :ref:`solver_observables`.

For Newton contacts with thin-wall recovery, adhesion, or body-transmission
actuators, construct the collision pipeline before the solver if using a custom contact capacity.
When switching to a larger buffer, step once with it before capturing a CUDA
graph so the solver can grow its contact mapping.

Separated speculative contacts
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

With ``use_mujoco_contacts=False``, Newton's collision pipeline can generate
separated candidates using velocity expansion. By default, MuJoCo activates
constraints only inside the authored collision margin. Generating a candidate
alone therefore does not prevent an object from crossing a thin collider in
one dynamics step.

Set ``use_speculative_contacts=True`` to add frictionless normal constraints
for separated candidates. Their target bounds closing velocity by the current
clearance divided by the physics timestep. Collision margins and the material
response of penetrating contacts retain their authored values. Friction begins
when the surfaces enter the authored margin.

.. experimental::

   The ``SolverMuJoCo(use_speculative_contacts=True)`` mode may change without
   prior notice. It requires Newton contacts on the MuJoCo Warp backend and
   Euler or implicitfast integration. It does not provide continuous collision
   detection or guarantee zero penetration: candidate coverage, rotation,
   contact compliance, forces, and timestep still matter.

This is a runtime solver option, like the choice of contact backend. It does
not add an asset-authoring attribute or change the USD collision schema.

Pass a velocity-expansion horizon to the collision pipeline before each step::

    pipeline = newton.CollisionPipeline(model, speculative_contact_gap_max=0.05)
    contacts = pipeline.contacts()
    solver = newton.solvers.SolverMuJoCo(
        model, use_mujoco_contacts=False, use_speculative_contacts=True
    )
    pipeline.collide(state_in, contacts, dt=dt)
    solver.step(state_in, state_out, control, contacts, dt)

For scheduled collision refreshes, the expansion horizon must cover the
interval until the next refresh. The solver's velocity bound uses each
individual dynamics timestep. Speculative constraints can consume additional
constraint rows, so check contact and constraint capacities for the scene.

Push, pull, and contact export are implemented by
``SolverMuJoCo._push_inputs_to_mjwarp``, ``SolverMuJoCo._apply_mjc_control``, ``SolverMuJoCo._update_newton_state``,
and ``SolverMuJoCo._populate_contact_observables``. The MuJoCo Warp path uses kernels
from :github:`newton/_src/solvers/mujoco/kernels.py` — see
`Code pointers`_ for the full anchor list.


Solver options
--------------

MuJoCo solver parameters follow a three-level resolution priority:

1. **Constructor argument** passed to :class:`~newton.solvers.SolverMuJoCo`
   — one value, applied to all worlds. The full list of kwargs, their
   types, and their defaults is documented on the class itself.
2. **Custom attribute** (``model.mujoco.<option>``) — supports per-world
   values. Typically populated automatically by USD or MJCF import.
3. **Default** — if neither of the above is set, the MuJoCo default is
   used, with one Newton-opinionated exception: ``integrator`` defaults
   to ``implicitfast`` (MuJoCo's default is ``euler``) for better
   stability on stiff systems.

Per-world options use the ``WORLD`` layout, shape ``(world_count + 1,)``,
whose final entry belongs to global world ``-1`` (see :ref:`Per-world attributes`).
Separate MuJoCo worlds read the entry of their Newton world. A single MuJoCo world
reads world ``0`` when that world owns bodies or flex particles and the global entry
otherwise, as in models built without :meth:`~newton.ModelBuilder.begin_world`, where
importers store options in the global entry. :attr:`~newton.Model.gravity` follows the same rule;
a MuJoCo world has one gravity, so dynamic global bodies and flex particles that share it
with world ``0`` bodies or flex particles must have the same gravity, or construction raises
:class:`ValueError`.
Later changes to either gravity entry or to a body's kinematic flag are not checked;
such a MuJoCo world follows world ``0``.

These values are read once during :class:`~newton.solvers.SolverMuJoCo`
construction. Editing ``model.mujoco.<option>`` afterwards has no
effect — the resolved value is already baked into the underlying
MuJoCo model.

See MuJoCo's `solver documentation
<https://mujoco.readthedocs.io/en/stable/computation/index.html>`_ and
`\<option\> XML reference
<https://mujoco.readthedocs.io/en/stable/XMLreference.html#option>`_ for
what each parameter does and when to tune it.


Imported option flags
---------------------

MJCF ``<option><flag>`` settings are stored as boolean ``ONCE`` custom
attributes, ``model.mujoco.flag_<name>``, with ``True`` meaning enabled.
The same attributes can be authored on a USD PhysicsScene through
``MjcSceneAPI`` names ``mjc:flag:<name>``. Supported names are
``constraint``, ``equality``, ``frictionloss``, ``limit``, ``contact``,
``spring``, ``damper``, ``clampctrl``, ``warmstart``,
``actuation``, ``refsafe``, ``sensor``, ``eulerdamp``, ``nativeccd``,
``island``, ``multiccd``, ``energy``, and ``invdiscrete``.

``enable_multiccd``, ``disable_contacts``, and ``disable_sensors`` default
to ``None``: explicit constructor arguments take precedence over model
custom attributes, then Newton defaults. By default, ``multiccd``,
``energy``, and ``invdiscrete`` are disabled; the other listed features
are enabled. ``sleep`` uses the existing ``model.mujoco.enable_sleeping``
attribute described below and requires ``island`` to remain enabled.
Unknown flags and the Warp-unsupported
``override``, ``fwdinv``, ``diagexact``, ``midphase``, and ``autoreset``
flags are warned about and ignored during MJCF import. ``filterparent``
is not stored as a flag attribute: like ``gravity`` it changes the Newton
model. The MJCF importer honors ``filterparent="disable"`` by creating the
imported non-fixed joints with ``collision_filter_parent=False``, and the USD
importer does the same for a PhysicsScene with ``mjc:flag:filterparent =
false``, except for joints that author ``physics:collisionEnabled`` (that
explicit value wins). Both follow the ``parse_mujoco_options`` gate.

Newton's collision filter pairs decide which bodies may touch.
:class:`~newton.solvers.SolverMuJoCo` always disables MuJoCo's own
parent-child rule (``filterparent``) and exports the body pairs that Newton
filters as contact excludes, or as per-slot collision masks for per-world mesh
layouts. Since :class:`~newton.ModelBuilder` filters a joint's child weld group
against its parent's weld group (see :doc:`/concepts/collisions`), a default
model collides the same way in both pipelines, and a moving joint with
``collision_filter_parent=False``, whether authored in the builder, imported
from MJCF or USD, or coming from a USD joint with
``physics:collisionEnabled=true``, lets its parent and child collide in MuJoCo
as well. This does not extend to welds: MuJoCo merges the bodies of a fixed or
zero-DOF tree joint into one weld body whose geoms never collide with each
other, whatever the joint's flag, so such a pair touches only in Newton's own
collision pipeline, where a weld with ``collision_filter_parent=False`` also
keeps its two bodies in separate weld groups.

``gravity="disable"`` sets Newton's builder gravity to zero, affecting
all solvers and content already added to the shared builder. Inside
``begin_world()`` / ``end_world()``, only that world's gravity is changed;
outside a world, the global/default gravity is changed. A later import
with ``gravity="enable"`` does not restore the previous gravity vector.

An authored ``<option gravity="x y z"/>`` takes precedence the same way: it
replaces the gravity of the builder (or of the current world inside
``begin_world()`` / ``end_world()``) rather than being added to it. The vector
is rotated from the MJCF up axis into the builder's up axis and then by the
``xform`` passed to ``add_mjcf()``; with ``override_root_xform=True`` only the
up-axis rotation applies. Pass ``parse_mujoco_options=False`` to ignore the
``<option>`` gravity, or set ``ModelBuilder.gravity`` after the import, to keep
a different value.

.. _mujoco-sleeping:

Sleeping
--------

MuJoCo Warp can exclude stationary constraint islands from collision
detection and the compact Newton solver. Newton keeps this optimization
disabled by default. Enable it when simulating many passive objects that
spend substantial time at rest. Sleeping adds island bookkeeping and uses the
compact-solver path even while everything remains awake, so scenes in which
most degrees of freedom remain awake can be slower than with sleeping disabled.
Benchmark representative workloads before enabling it::

    solver = SolverMuJoCo(
        model,
        enable_sleeping=True,
        sleep_tolerance=0.01,
    )

Sleeping is only supported by Newton's MuJoCo Warp GPU path. It requires
``solver="newton"`` and ``use_mujoco_contacts=True`` so MuJoCo Warp's
collision pipeline can wake sleeping bodies, and it does not support the RK4
integrator. Unsupported combinations raise ``ValueError`` during solver
construction. When an imported MJCF contains
``<option><flag sleep="enable"/></option>``, leaving ``enable_sleeping`` as
``None`` honors that setting. An explicit constructor value takes precedence.

``sleep_tolerance`` is the scaled generalized-velocity threshold [m/s] below
which an island becomes eligible to sleep. It follows the normal
`Solver options`_ resolution order, including per-world
``model.mujoco.sleep_tolerance`` values. The default is ``0.001``.

MuJoCo's per-tree ``body/sleep`` policy is available as the body-frequency
``model.mujoco.sleep_policy`` custom attribute and is imported from MJCF.
The supported values are :attr:`~newton.solvers.SolverMuJoCo.SleepPolicy.AUTO`,
:attr:`~newton.solvers.SolverMuJoCo.SleepPolicy.NEVER`,
:attr:`~newton.solvers.SolverMuJoCo.SleepPolicy.ALLOWED`, and
:attr:`~newton.solvers.SolverMuJoCo.SleepPolicy.INIT`. The policy must be
assigned to the moving root body of a MuJoCo kinematic tree. For a
programmatically built model, register the MuJoCo custom attributes before
adding the body::

    builder = newton.ModelBuilder()
    SolverMuJoCo.register_custom_attributes(builder)
    root = builder.add_link(
        custom_attributes={
            "mujoco:sleep_policy": SolverMuJoCo.SleepPolicy.INIT,
        },
    )

``INIT`` makes the tree start asleep and is the intended way to construct a
solver with compact ``nvmax`` storage. The setting applies to the shared model,
so replicated worlds receive the same initial tree policies. Their default
joint velocities must also match because MuJoCo Warp uses one shared initial
sleep state; solver construction rejects differing per-world defaults.

``nvmax`` sizes the compact solver's active-DOF workspace per world. If it is
``None``, MuJoCo Warp uses the model's full ``nv``. This is the safe starting
point but does not reduce compact-workspace memory. Tune a smaller value to
the maximum number of DOFs expected to be awake simultaneously. The capacity
must include every DOF that is awake in the initial MuJoCo state; Newton rejects
smaller values before allocating solver data. ``nvmax`` is rejected when
sleeping is disabled because MuJoCo Warp would otherwise allocate unused
compact-solver workspace. If more than ``nvmax`` DOFs become active later,
MuJoCo Warp sets the ``NVMAX`` bit in
``solver.mjw_data.overflow``; increase ``nvmax`` and recreate the solver.

MuJoCo Warp automatically wakes islands for applied forces and contacts.
Actuated trees are not allowed to sleep by default. If their sleep policy is
explicitly changed to allow sleeping, changing actuator controls alone does not
wake them; apply a force or set a nonzero velocity first. Newton-side
joint-position edits wake only the affected sleeping trees.
:meth:`~newton.solvers.SolverMuJoCo.reset` restores the initial sleep state in
selected worlds, while
:meth:`~newton.solvers.SolverMuJoCo.notify_model_changed` wakes all worlds
after model-property updates. The sleeping path supports whole-step CUDA graph
capture.

See MuJoCo's `sleeping-islands documentation
<https://mujoco.readthedocs.io/en/stable/programming/simulation.html#sleeping-islands>`_
and `MuJoCo Warp compact-solver guide
<https://mujoco.readthedocs.io/en/latest/mjwarp/#compact-solver>`_ for the
underlying sleep policy, wake triggers, and ``nvmax`` tuning guidance.


.. _mujoco-custom-attributes:

MuJoCo-specific parameters in USD and MJCF
------------------------------------------

MuJoCo has parameters with no counterpart in Newton's core API.
:class:`~newton.ModelBuilder` handles them during MJCF / USD import
via two mechanisms.

**Custom-attribute namespace.** A dedicated ``mujoco`` custom-attribute
namespace (``model.mujoco.<name>``) is populated from MJCF elements
and from attributes in the OpenUSD MuJoCo schema (``mjc:*``). To
enable the namespace, call
:meth:`~newton.solvers.SolverMuJoCo.register_custom_attributes` on the
:class:`~newton.ModelBuilder` **before** adding anything to it::

    import newton
    from newton.solvers import SolverMuJoCo

    builder = newton.ModelBuilder()
    SolverMuJoCo.register_custom_attributes(builder)
    # ...then add anything (e.g. import MJCF / USD, add joints, ...)
    model = builder.finalize()

The authoritative list of registered attributes — names, defaults,
dtypes, MJCF / USD source names, and the category each belongs to —
is the body of
:meth:`~newton.solvers.SolverMuJoCo.register_custom_attributes`
itself.
See :doc:`/concepts/custom_attributes` for how Newton's
custom-attribute system works in general.

**Direct mapping to Newton built-ins.** Some MuJoCo-specific
attributes are mapped onto Newton's built-in properties during import
(rather than the ``mujoco`` namespace). The MJCF parser handles these
inline (:github:`newton/_src/utils/import_mjcf.py`); USD goes through
:class:`~newton.usd.SchemaResolverMjc`
(:github:`newton/_src/usd/schemas.py`). Native MuJoCo solver parameters
such as MJCF ``solreflimit`` or USD ``mjc:solreflimit`` remain in the
``mujoco`` namespace and do not overwrite Newton's generic force-space
joint-limit gains.

MuJoCo joint ``damping`` maps to :attr:`~newton.Model.joint_damping`;
``stiffness`` maps to :attr:`~newton.Model.joint_stiffness`, scalar
``springref - ref`` maps to :attr:`~newton.Model.joint_rest_q`, and mesh
``mjc:inertia`` on meshes with ``MjcMeshCollisionAPI`` maps to MuJoCo's mesh
inertia modes. When it is unauthored on a mesh with ``MjcMeshCollisionAPI``,
``NewtonMeshCollisionAPI`` or ``NewtonMassAPI``, the mode is ``"convex"`` for
``physics:approximation = "convexHull"`` and ``"exact"`` otherwise, while a
shell mass model from ``newton:massModel`` or ``mjc:shellinertia`` keeps
Newton's thickness-based shell inertia.
When importing MuJoCo-authored USD, opt into that mapping explicitly::

    from newton.usd import SchemaResolverMjc, SchemaResolverNewton

    builder.add_usd(
        stage,
        schema_resolvers=[SchemaResolverMjc(), SchemaResolverNewton()],
    )

Registering MuJoCo custom attributes alone enables the ``model.mujoco``
namespace but does not map ``mjc:damping`` to the built-in property.

.. _mujoco-friction-modes:

Friction modes and ``condim``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Geom ``condim`` maps to :attr:`~newton.ModelBuilder.ShapeConfig.friction_mode`:
``condim`` 1, 3, 4, and 6 import as :class:`~newton.ShapeFrictionMode`
``NONE``, ``SLIDING``, ``SLIDING_TORSIONAL``, and ``SLIDING_TORSIONAL_ROLLING``,
and the solver converts the modes back. USD ``mjc:condim`` maps through
:class:`~newton.usd.SchemaResolverMjc`, or through the registered MuJoCo
custom attributes.

``SLIDING_ROLLING`` has no ``condim``. Its geom gets ``condim`` 6 and MuJoCo's
minimum torsional coefficient of 1e-5 in place of ``mu_torsional``.
MuJoCo resolves a contact between geoms of equal priority from the higher
``condim`` and the larger coefficient of each friction component. With
``use_mujoco_contacts=True``, a ``SLIDING_ROLLING`` shape therefore still gets
torsional friction from the ``mu_torsional`` of the shape it touches, also when
that shape's mode does not enable torsional friction. To avoid this, set
``mu_torsional`` of the other shapes to zero, give the shape a higher
``mujoco:geom_priority`` so that its own parameters apply, or use
``use_mujoco_contacts=False``, where a contact has torsional friction only if
one of its shapes enables it.

With ``use_mujoco_contacts=False``, the solver drops trailing friction rows
for either cone and every ``solref_mode``. Zero rolling friction reduces
``condim`` from 6 to 4, zero torsional friction reduces 4 to 3, and zero
sliding friction reduces 3 to 1. These reductions apply in order, so positive
rolling friction still requires ``condim`` 6 even without torsion. The solver
checks the resolved coefficients before applying MuJoCo's minimum of 1e-5.
Any positive per-contact friction scale leaves zero sliding friction at zero.
The pyramidal force-space normal gain uses the reduced ``condim``, which can
change the normal response. Contacts of an explicit
:ref:`contact pair <mujoco-contact-pairs>` keep the pair's ``condim`` and friction.


Unsupported MuJoCo features
---------------------------

The sections above describe what Newton forwards *into* MuJoCo. In the
other direction, MuJoCo has several modeling concepts that are not
imported when loading an MJCF or USD asset into Newton, and that
:class:`~newton.solvers.SolverMuJoCo` does not reconstruct during conversion:

- **Sensors** (``<sensor>`` — force/torque, IMU, gyro, accelerometer,
  rangefinder, touch, camera-based, …). Newton has its own sensor
  pipeline (:doc:`/concepts/sensors`) that is independent of the MuJoCo
  solver.
- **Cameras and lights** declared in MJCF/USD. Newton uses its own viewer
  and lighting pipeline; camera/light primitives in the source asset are
  ignored.
- **Keyframes** (``<keyframe>``) — MuJoCo's saved-state / reset mechanism
  is not imported.
- **Composite and flex** (``<composite>``, ``<flex>``) — MuJoCo's built-in
  deformables are not imported. Newton particles, springs, triangles, and
  tetrahedra can be converted to flexes instead (see `Particles and flexes`_).
- **Skinned meshes** (``<skin>``) — visualization-only, not imported.
- **User plugins** (``<plugin>``) — MuJoCo's plugin mechanism for custom
  passive forces or dynamics is not supported.
- **User data and arbitrary custom elements** (``<custom>``, ``<numeric>``,
  ``<text>``) — not imported. Newton-specific user data should use the
  Newton custom-attribute system instead.
- **Actuator transmissions** — ``joint``, ``jointinparent``, ``tendon``,
  ``site``, ``body``, and ``slidercrank`` transmissions are supported (see
  :class:`~newton.solvers.SolverMuJoCo.TrnType` for the enum).

Smaller limitations are documented inline where they are most relevant —
see `Caveats`_ below for collision-radius, convex-hull fallback, and
velocity limits; and the unsupported rows in `Joint types`_ and
`Geometry types`_.


Caveats
-------

**shape_collision_radius is ignored.**
  MuJoCo computes bounding-sphere radii (``geom_rbound``) internally from
  the geometry definition. Newton's :attr:`~newton.Model.shape_collision_radius` is not
  forwarded.

**Non-convex meshes are convex-hulled.**
  MuJoCo only supports convex collision geometry. Non-convex ``MESH``
  shapes are automatically convex-hulled at conversion time, changing the
  effective collision boundary.

**Velocity limits are not forwarded.**
  Newton's :attr:`~newton.Model.joint_velocity_limit` has no MuJoCo equivalent and is
  ignored.

**Collision filtering has a 32-bit capacity.**
  The solver creates MuJoCo masks that reproduce Newton's allowed collision
  pairs when they fit in 32 bits. See `Collision filtering`_ for the behavior
  of imported masks and the warned fallback used when the rules do not fit.


.. _mujoco-viewer:

MuJoCo viewer
-------------

MuJoCo's own viewer shows the model as ``SolverMuJoCo`` converted it, which helps
when debugging the conversion. It needs ``pip install "mujoco-core[rendering]"``,
and on macOS the script must be run with ``mjpython`` instead of ``python``.
Stepping on the Warp backend only updates ``solver.mjw_data``, so copy one world
into ``solver.mj_data`` before each ``viewer.sync()``:

.. code-block:: python

    import mujoco.viewer
    import mujoco_warp

    solver = newton.solvers.SolverMuJoCo(model)

    with mujoco.viewer.launch_passive(solver.mj_model, solver.mj_data) as viewer:
        while viewer.is_running():
            solver.step(state_0, state_1, control, contacts, dt)
            state_0, state_1 = state_1, state_0
            if not solver.use_mujoco_cpu:
                mujoco_warp.get_data_into(solver.mj_data, solver.mj_model, solver.mjw_data, world_id=0)
            viewer.sync()

The viewer shows the geoms compiled at construction, so it does not follow body
variant selections.


.. _mujoco-kinematic-links-and-fixed-roots:

Kinematic links and fixed roots
-------------------------------

Newton only allows ``is_kinematic=True`` on articulation roots, so a
"kinematic link" in this section always means a kinematic root body.
Any descendants of that root can still be dynamic and are converted
normally.

At runtime, :class:`~newton.solvers.SolverMuJoCo` keeps kinematic roots
user-prescribed rather than dynamically integrated:

- When converting MuJoCo state back to Newton, the previous Newton
  :attr:`~newton.State.joint_q` and :attr:`~newton.State.joint_qd` values
  are passed through for kinematic roots instead of being overwritten
  from MuJoCo's integrated ``qpos`` and ``qvel``.
- Applied body wrenches and joint forces targeting kinematic bodies
  are ignored on the MuJoCo side.
- Kinematic bodies still participate in contacts, so they can act as
  moving or fixed obstacles for dynamic bodies.

During Newton-to-MuJoCo conversion (at
:class:`~newton.solvers.SolverMuJoCo` construction), roots are mapped
by joint type:

- **Kinematic roots with non-fixed joints** become ordinary MuJoCo
  joints with the same Newton joint type and DOFs, held by a weld
  constraint; see `Kinematic welds`_. With ``kinematic_root_mode="mocap"``,
  those that only contacts couple to dynamic bodies become mocap bodies
  instead; see `Kinematic root mode`_.
- **Roots attached to world with a fixed joint** become MuJoCo mocap
  bodies (whether kinematic or not). MuJoCo has no joint coordinates
  for a fixed root, so Newton drives the pose through
  ``mjData.mocap_pos`` and ``mjData.mocap_quat`` instead. A D6 root
  with all axes locked (e.g. imported from a generic USD
  ``PhysicsJoint``) is treated the same way.
- **Massless kinematic roots** also become mocap bodies and cannot be
  switched to dynamic. This applies when the root and the bodies attached
  to it by fixed joints together lack mass or inertia. Newton poses the
  mocap body from :attr:`~newton.State.joint_q`, but MuJoCo treats its
  velocity as zero, so contacts and dynamic descendants respond to its pose
  but not to its prescribed velocity. When that coupling matters, for
  example for a conveyor that carries objects through friction, give the
  root mass and inertia, or use ``kinematic_root_mode="mocap"``; see
  `Kinematic root mode`_.
- **World-attached shapes that are not part of an articulation**
  remain ordinary static MuJoCo geometry rather than mocap bodies.

If you edit :attr:`~newton.Model.joint_X_p` or :attr:`~newton.Model.joint_X_c`
for a fixed-root articulation after constructing the solver, call
:meth:`~newton.solvers.SolverBase.notify_model_changed` with the
:attr:`~newton.ModelFlags.JOINT_PROPERTIES` flag to
synchronize the updated fixed-root poses into MuJoCo.

.. _mujoco-kinematic-root-mode:

Kinematic root mode
~~~~~~~~~~~~~~~~~~~

The ``kinematic_root_mode`` argument of :class:`~newton.solvers.SolverMuJoCo`
selects how kinematic roots with non-fixed joints are exported:

- ``"weld"`` (default) keeps the root's joint and holds it with a weld; see
  `Kinematic welds`_. Each such root adds its degrees of freedom and the six
  constraint rows of its weld to MuJoCo. It can become dynamic at runtime, and
  contacts, jointed dynamic descendants, and constraints all see its velocity.
- ``"mocap"`` exports the root as a mocap body that Newton poses from
  :attr:`~newton.State.joint_q` every step, like a fixed root. It adds no
  degrees of freedom or constraint rows and cannot become dynamic at runtime.
  This suits bodies that are re-posed and otherwise rest, such as fixtures
  placed anew at each reset, and surfaces that move along themselves, such as
  conveyors and turntables.

MuJoCo holds no velocity for a mocap body. In ``"mocap"`` mode the solver
passes the velocity in :attr:`~newton.State.joint_qd` of every kinematic mocap
root, including roots without mass, to contacts as MuJoCo's surface velocity:
on each Newton contact, or, when MuJoCo computes the contacts
(``use_mujoco_contacts=True``), on the geoms of the root and of bodies fixed
to it. Friction therefore carries objects on a moving root, and torsional
friction turns them with it. The surface velocity has no component along the
contact normal: a root that moves into a body pushes it only by penetrating
it, and a body resting on a root that rises or falls lags behind it or loses
contact. Rolling friction does not see the root's rotation either. Use
``"weld"`` for roots that push or lift, such as moving platforms.

``"mocap"`` applies to a root that is kinematic in every world when the
solver is created and that only contacts couple to dynamic bodies. A root
with mass keeps the weld if it has movable joints below it, if a loop joint,
an equality constraint, a mimic relationship, a tendon or a site actuator with
a reference site involves it or a body fixed to it, if its joint has an
imported ``springdamper``, or if it is dynamic in some world: joints,
constraints, tendons and transmissions need the root's joint or its velocity
inside MuJoCo, and all worlds share one MuJoCo model structure. A root without
mass cannot be welded and is a mocap body in either mode; in ``"weld"`` mode
contacts see its pose only.

A root exported as a mocap body has no MuJoCo joint, so a joint target or a
joint actuator on it is not created. Actuators on its body or its sites remain.

Kinematic welds
~~~~~~~~~~~~~~~

MuJoCo has no prescribed degrees of freedom. Its documented way to drive a
body that interacts physically is to weld it to a moving target (see
`MoCap bodies <https://mujoco.readthedocs.io/en/stable/modeling.html#mocap-bodies>`__).
:class:`~newton.solvers.SolverMuJoCo` uses a variant of this: each kinematic
root keeps its joint and is held by a weld constraint to the world without
stiffness or damping. Before every step the weld is re-centered on the root's
current pose, because MuJoCo's weld adds acceleration away from its reference
that grows with the root's velocity. The weld locks the root's acceleration,
so through each step the root keeps the pose and velocity pushed from
:attr:`~newton.State.joint_q` and :attr:`~newton.State.joint_qd`. Constraints
and contacts treat the root as immovable, while the mass matrix stays physical
and the root keeps its authored :attr:`~newton.Model.joint_armature`.

A weld keeps the root's angular velocity, and the velocity of its joint origin,
constant through each step. For revolute, prismatic, ball, and free roots, and
for D6 roots with at most one angular axis, this is the same as keeping the
pushed joint velocities. A D6 root with two or three angular axes instead keeps
its body angular velocity, so its joint velocities drift within a step, by
about ω²·Δt for angular speed ω. Newton still returns the prescribed state,
and each push resets the drift, but contacts and dynamic descendants see the
motion MuJoCo integrates.

The weld is resolved by MuJoCo's constraint solver, so dynamic bodies attached
to a kinematic root by joints follow fixed-base dynamics only as closely as
the solver converges. The default Newton solver reproduces them closely. The
CG solver can stop before it resolves the weld, so dynamic descendants of a
kinematic root can drift noticeably from fixed-base motion; use
``solver="newton"`` for kinematic roots that carry articulated dynamic bodies.

MuJoCo's ``equality`` and ``constraint`` disable flags, set through MJCF
``<flag equality="disable"/>`` or ``model.mujoco.flag_equality`` and
``model.mujoco.flag_constraint``, also turn these welds off. The solver
therefore raises ``ValueError`` for a kinematic root held by a weld while
either flag is disabled.

.. _mujoco-kinematic-switching:

Switching kinematic roots at runtime
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

MuJoCo cannot add constraints to a compiled model, so by default the solver
gives every movable root an inactive weld, and :attr:`~newton.Model.body_flags` can switch
roots between kinematic and dynamic per world, followed by
``notify_model_changed(ModelFlags.BODY_PROPERTIES)``. Inactive welds add no
constraint rows; roots made kinematic later share ``njmax`` with contacts.
Body-flag checks run on the host and are skipped for notifications replayed
from a CUDA graph. Roots exported as mocap bodies (massless kinematic roots,
and kinematic roots under ``kinematic_root_mode="mocap"``) have no weld and
stay kinematic.

With ``kinematic_switchable_roots=False``, only roots that are kinematic in
some world at solver creation get a weld, so the compiled MuJoCo model has no
unused welds. To start such a root dynamic, mark it kinematic before creating
the solver and switch it right after:

.. testcode:: mujoco-kinematic-switching

   from newton.solvers import SolverMuJoCo

   builder = newton.ModelBuilder()
   crate = builder.add_body(is_kinematic=True)
   builder.add_shape_box(crate, hx=0.1, hy=0.1, hz=0.1)
   model = builder.finalize()
   solver = SolverMuJoCo(model, kinematic_switchable_roots=False)

   model.body_flags.fill_(int(newton.BodyFlags.DYNAMIC))
   solver.notify_model_changed(newton.ModelFlags.BODY_PROPERTIES)
   # The crate can now be switched back to kinematic at any time.


Updating joint force properties
-------------------------------

Use :attr:`~newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES` with
:meth:`~newton.solvers.SolverMuJoCo.notify_model_changed` to publish joint
friction, damping, target gains/modes, effort limits, :attr:`~newton.Model.joint_stiffness`, and
limit coefficients/bounds. This includes the MuJoCo ``solreffriction``,
``solimpfriction``, ``limit_margin``, ``solimplimit``,
and ``solreflimit`` custom attributes. Optional attributes that are absent
retain their solver values. General MuJoCo actuator properties still use
:attr:`~newton.ModelFlags.ACTUATOR_PROPERTIES`.

The force flag skips mass-constant recomputation, reference-pose updates,
tendon-limit refreshes, and contact-cache invalidation. Joint-limit coefficients
use the cached inverse weights. Compiled actuator length ranges are preserved,
and pending tendon-limit edits are left unpublished.
When sleeping is enabled, updated parameters wake all worlds. The MuJoCo Warp
path supports CUDA graph capture; the MuJoCo CPU backend copies values to its
host model and cannot be captured.

Use :attr:`~newton.ModelFlags.JOINT_DOF_INERTIAL_PROPERTIES` for
:attr:`~newton.Model.joint_armature` changes. Reference-pose changes, including
MuJoCo ``dof_ref`` and :attr:`~newton.Model.joint_rest_q`, use
:attr:`~newton.ModelFlags.JOINT_REFERENCE_POSE_PROPERTIES`. These paths recompute constants;
reference updates also shift limit ranges to the new reference. Both flags
are intended for reset-time or domain-randomization changes. Constant
recomputation is substantially more expensive than force updates, so avoid
using either flag every simulation step.
:attr:`~newton.ModelFlags.JOINT_PROPERTIES` only publishes joint transforms and
axes, without recomputing constants or applying pending reference edits. Combine
flags with ``|`` when several categories change. The existing
:attr:`~newton.ModelFlags.JOINT_DOF_PROPERTIES` flag retains its integer value
and full-update behavior, including force, armature, and reference properties.

**Tendon-limit dependency:** Notifications that recompute constants also refresh
tendon limits using the current ``model.mujoco`` limit modes, gains, raw
``solref`` values, and ranges. Those pending edits are therefore published even
without :attr:`~newton.ModelFlags.TENDON_PROPERTIES`. This includes joint
inertial/reference updates and the broad joint-DOF, body, body-inertial, and
actuator notifications. :attr:`~newton.ModelFlags.SHAPE_PROPERTIES` recomputes
constants, at the same cost, only for models with a spatial tendon or a
site-based actuator transmission, whose reference constants depend on site and
wrapping-geometry poses. Publish tendon edits explicitly with
:attr:`~newton.ModelFlags.TENDON_PROPERTIES` before these updates rather than
relying on them to preserve pending tendon-limit changes. Force-only joint
notifications do not recompute constants and leave tendon limits unchanged.

For example, actuator models with load-dependent friction can compute effective
budgets and publish them in the same graph as the simulation step. Given device
arrays ``friction_budget`` and ``damping_budget`` with one entry per Newton DOF:

.. code-block:: python

    with wp.ScopedCapture(device=model.device) as capture:
        wp.copy(model.joint_friction, friction_budget)
        wp.copy(model.joint_damping, damping_budget)
        solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES)
        solver.step(state_in, state_out, control, contacts, dt)

The budget computation can precede these copies in the same graph. For an
actuator controlling only some DOFs, scatter into those Newton model entries
before notifying the solver; other entries retain their authored values. No
MuJoCo DOF mapping or backend array access is needed.

The model arrays hold the **effective total** friction and damping. Publication
replaces solver values rather than adding an actuator contribution to authored
passive damping. Retain any authored baseline separately when combining
contributions. Apply reset-time inertia and configuration changes first, then
compute and publish the next step's budgets. Full notifications also copy the
current budgets. This API synchronizes existing runtime model arrays; it does
not add actuator external-load feedback or authored USD properties.


.. _mujoco-code-pointers:

Code pointers
-------------

For readers navigating the source, the following symbols are the most
useful entry points. Symbols with a leading underscore are **internal
entry points** — stable enough to navigate to, but not part of the public
API and subject to change.

- :meth:`~newton.solvers.SolverMuJoCo.register_custom_attributes` —
  authoritative registry of every MuJoCo-specific custom attribute and
  frequency.
- :meth:`~newton.solvers.SolverMuJoCo.step` — per-step integration entry
  point.
- ``SolverMuJoCo._convert_to_mjc`` — Newton ``Model`` (and optional
  ``State``) → MuJoCo ``mjModel`` / ``mjData`` (orchestrator).
- ``SolverMuJoCo._init_pairs`` / ``_init_actuators`` / ``_init_tendons`` —
  category-specific parsers that consume the MuJoCo custom attributes.
- ``SolverMuJoCo._push_inputs_to_mjwarp``, ``SolverMuJoCo._apply_mjc_control``,
  ``SolverMuJoCo._update_mjc_data``, and
  ``SolverMuJoCo._update_newton_state`` — per-step control, data, and
  state sync between Newton and MuJoCo.
- ``SolverMuJoCo._populate_contact_observables`` — requested contact
  geometry and force export during ``step()``.
- :meth:`~newton.solvers.SolverMuJoCo.update_contacts` — explicit
  geometry-only contact export.
- :meth:`~newton.solvers.SolverBase.notify_model_changed` —
  re-synchronize MuJoCo state after editing the Newton ``Model`` (e.g.
  fixed-root pose changes via :attr:`~newton.Model.joint_X_p` / :attr:`~newton.Model.joint_X_c`).
- :github:`newton/_src/solvers/mujoco/kernels.py` — Warp kernels for
  coordinate, contact, and state conversion (``quat_wxyz_to_xyzw``,
  ``convert_mj_coords_to_warp_kernel``,
  ``convert_newton_contacts_to_mjwarp_kernel``, ``convert_solref``, …).
- :class:`~newton.usd.SchemaResolverMjc`
  (:github:`newton/_src/usd/schemas.py`) — USD ``mjc:*`` attribute →
  Newton built-in property mapping.
