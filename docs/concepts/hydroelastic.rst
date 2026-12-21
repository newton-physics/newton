.. SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
.. SPDX-License-Identifier: CC-BY-4.0

.. currentmodule:: newton

.. _Hydroelastic Contacts:

Hydroelastic Contacts
=====================

Most collision detection reduces the overlap of two shapes to a few contact
points, each with a single force. Hydroelastic contact instead models the
contact as a surface: every shape carries a pressure field that grows with
depth below its surface, and where two shapes overlap, the contact force is
the pressure integrated over the surface on which both pressures are equal.
The model follows the pressure-field contact model of Elandt et al. (2019);
Newton's GPU implementation based on signed distance fields is described in
Röstel et al. (2026).

.. figure:: ../images/hydroelastic_contact.svg
   :alt: Point contact compared with a hydroelastic contact surface
   :width: 100%
   :align: center

   A point contact (left) transmits one force at one point. A hydroelastic
   contact (right) distributes the force over the contact surface where the
   pressures of both shapes balance, so larger and deeper overlaps carry more
   force.

Distributing the force this way gives contact forces and moments that change
smoothly as shapes move, even for flat-on-flat and non-convex contacts where a
few points would flicker between configurations. This makes hydroelastic
contacts useful for:

- robotic grasping and manipulation, where grip stability depends on the
  pressure distribution across a finger pad;
- flat or conforming surfaces, such as a box resting on a table or a peg in a
  hole;
- intricate non-convex geometry, such as a nut threading onto a bolt;
- tactile sensing: :class:`~newton.sensors.SensorTactile` reads skin
  deformation from the same pressure law (see :doc:`sensors`).

Hydroelastic contacts are opt-in. They need a signed distance field (SDF) for
each participating shape and cost more memory and time than point contacts, so
enable them on the shapes where contact quality matters and keep ordinary
contacts elsewhere.

.. _hydroelastic-how-it-works:

How It Works
------------

**Pressure fields.** Each hydroelastic shape defines a pressure inside its
surface. With the default linear law, the pressure is the shape's
hydroelastic stiffness ``kh`` times the compression depth :math:`\delta`
below its margin-adjusted surface, read from the shape's SDF:

.. math::

   p = k_h \, \delta.

Pressure is in N/m\ :sup:`2`, so ``kh`` is in N/m\ :sup:`3`.

**Contact surface.** Where two shapes overlap, the contact surface is the set of
points at which both pressures are equal, ``p_a == p_b``. With equal stiffness
it lies halfway through the overlap. Otherwise it lies closer to the stiffer
shape's surface, so the softer shape takes up more of the overlap. Along the surface normal, the two material slopes
combine in series:

.. math::

   k_{\mathrm{pair}} = \frac{k_a k_b}{k_a + k_b}.

**From surface to contacts.** The collision pipeline extracts the contact
surface and turns it into ordinary rigid contacts:

.. mermaid::
   :config: {"theme": "forest", "themeVariables": {"lineColor": "#76b900"}}

   flowchart LR
       A["Find overlapping<br/>SDF pairs"] --> B["Locate voxels on<br/>the contact surface"]
       B --> C["Extract surface<br/>triangles"]
       C --> D["Contact per triangle:<br/>pressure × area"]
       D --> E["Reduce contacts<br/>(optional)"]

Each surface triangle becomes a contact at its centroid whose force is the
local pressure times the triangle's area. Contact reduction then selects a
smaller representative set per shape pair and adjusts the per-contact
stiffness so the reduced contacts reproduce the total force; options on
:class:`~geometry.HydroelasticSDF.Config` can also preserve moments (see
:ref:`Contact Reduction`). Solvers receive these as rigid contacts with a
per-contact stiffness and need no hydroelastic-specific code.

**Margin and gap.** Hydroelastic contacts use the same three margin-and-gap bands described in
:ref:`margin-and-gap semantics <margin-gap-semantics>`. They are defined by the
signed pair separation ``d = (sdf_a - margin_a) + (sdf_b - margin_b)``, which is
negative where the margin-adjusted surfaces overlap:

.. list-table::
   :header-rows: 1

   * - Pair separation
     - Result
   * - ``d < 0``
     - Active hydroelastic contact with pressure force.
   * - ``0 <= d <= gap_a + gap_b``
     - Speculative contact with no current pressure force.
   * - ``d > gap_a + gap_b``
     - No contact.

Contacts in the gap region are speculative. Their separation is nonnegative,
so they do not produce force in the current state. Newton multiplies the two
materials' series-combined hydroelastic stiffness by an activation area.
Unreduced contacts use the area and separation of each triangle. Reduction
assigns up to 96 speculative contacts per shape pair. It groups triangles by
their signed dominant normal axis and separation,
then subdivides each group's footprint more finely near its edges. This keeps
opposing walls separate and lets an edge engage before the center during rotation.
Each occupied region exports its total triangle area, area-weighted centroid and
mean separation, and the normal of its closest triangle. A row approximates the
force while only part of its region is in contact. Pre-pruning keeps all
speculative triangles until this grouping step. Scenes with many separated
faces may therefore need a larger face buffer (see :ref:`hydroelastic-memory`).

Enabling Hydroelastic Contacts
------------------------------

Both shapes in a pair must have ``is_hydroelastic=True`` and SDF data:

- For primitive shapes, set ``sdf_max_resolution`` or ``sdf_target_voxel_size``
  on :class:`~ModelBuilder.ShapeConfig`.
- For mesh shapes, use closed, volumetric meshes and call
  :meth:`Mesh.build_sdf` on CUDA before finalizing the model.
- For non-unit shape scale, the attached SDF must be scale-baked.
- Planes, heightfields, and non-watertight meshes are not supported.

A pair in which only one shape is hydroelastic uses Newton's ordinary point
contacts.

.. testcode:: hydroelastic

    builder = newton.ModelBuilder()
    body = builder.add_body()
    cfg = builder.ShapeConfig(
        is_hydroelastic=True,   # opt in to hydroelastic contacts
        sdf_max_resolution=64,  # SDF for the primitive shape
        kh=1.0e11,              # hydroelastic stiffness [N/m^3]
        gap=0.0,
    )
    builder.add_shape_box(body, hx=0.5, hy=0.5, hz=0.5, cfg=cfg)

For meshes, build the SDF before adding the shape. This example uses two
overlapping copies of the same mesh, so they share one SDF:

.. code-block:: python

    import newton
    import warp as wp

    with wp.ScopedDevice("cuda:0"):
        mesh = newton.Mesh.create_box(0.02, duplicate_vertices=False)
        mesh.build_sdf(max_resolution=64, margin=0.005)
        builder = newton.ModelBuilder()
        cfg = newton.ModelBuilder.ShapeConfig(is_hydroelastic=True, kh=2.0e9, gap=0.0)
        builder.add_shape_mesh(-1, mesh=mesh, cfg=cfg)
        body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.039), wp.quat_identity()))
        builder.add_shape_mesh(body, mesh=mesh, cfg=cfg)
        model = builder.finalize()

Set ``gap`` explicitly: an omitted value inherits ``builder.rigid_gap``
(0.1 m by default), which makes Newton generate force-free speculative contacts
that still cost contact-buffer memory and collision time. If you use a wider gap
or a positive shape margin, make sure the SDF construction padding (``margin`` in
:meth:`~Mesh.build_sdf`) covers their sum.

Pipeline-wide options, such as contact reduction, damping, custom pressure laws,
and buffer sizes, are set with :class:`~geometry.HydroelasticSDF.Config`:

.. code-block:: python

    from newton.geometry import HydroelasticSDF

    pipeline = newton.CollisionPipeline(
        model,
        sdf_hydroelastic_config=HydroelasticSDF.Config(reduce_contacts=True),
    )

In USD, enable hydroelastic contacts with ``newton:hydroelasticEnabled`` and
``newton:hydroelasticStiffness`` on ``NewtonSDFCollisionAPI``; see
:ref:`sdf_hydroelastic_usd`.

Solver support
^^^^^^^^^^^^^^

Hydroelastic contacts are generated by Newton's collision pipeline and consumed
as per-contact stiffness by :class:`~solvers.SolverFeatherstone`,
:class:`~solvers.SolverSemiImplicit`, :class:`~solvers.SolverStyle3D` (rigid-rigid
contacts), :class:`~solvers.SolverMuJoCo` with ``use_mujoco_contacts=False``,
and :class:`~solvers.SolverSteel` and :class:`~solvers.SolverKamino` with their
contact compliance options enabled. See :ref:`Contact material support` for the
options, and :ref:`mujoco-hydroelastic-patch-response` for MuJoCo's patch-level
response.

Examples
^^^^^^^^

- ``python -m newton.examples nut_bolt_hydro``: a nut threading onto a bolt.
- ``python -m newton.examples robot_panda_hydro``: a Franka arm grasping
  objects, with the contact surface displayed.
- ``python -m newton.examples sensor_tactile``: tactile fingertip sensing on
  hydroelastic pads.

.. _Tuning Hydroelastic Contacts:

Tuning
------

Stiffness
^^^^^^^^^

The pair stiffness :math:`k_{\mathrm{pair}}` from :ref:`hydroelastic-how-it-works`
sets how far the shapes overlap under load. With equal per-shape values, it is
half of each shape's ``kh``. When one surface is
much stiffer than the other, the pair slope is close to the softer surface's
``kh``.

For a roughly flat pad or surface layer, estimate each shape's ``kh`` from the
change in normal pressure divided by the corresponding change in compression
depth. For example, if a backed gripper pad compresses by 0.5 mm under 0.1 MPa
of pressure with a similar contact footprint, start with ``kh = 2e8`` N/m\ :sup:`3`
for the pad. Repeat for the object surface if it has appreciable compliance.
For a uniform layer of thickness ``t`` under small, approximately uniaxial
compression, ``E / t`` is a starting estimate, where ``E`` is the Young's
modulus in Pa. Layer geometry and backing affect compression, so prefer
measurements under a representative load when available.

You can also start from a desired normal force per contact patch. Estimate
its loaded area ``A`` and the total overlap depth ``d`` acceptable at that
force. For a roughly flat patch with nearly uniform pressure:

.. math::

   F \approx k_{\mathrm{pair}} A d.

For example, 50 N over 1 cm\ :sup:`2` at 0.5 mm overlap gives
``k_pair = 1e9`` N/m\ :sup:`3`. If the two surfaces have similar compliance,
start with ``kh = 2e9`` N/m\ :sup:`3` on each. Check the actual force and
overlap with your solver, timestep, and contact geometry. The estimate
describes the collision pressure law. The solver determines how the
generated contact stiffness contributes to the simulated response.
For example, use ``use_mujoco_contacts=False`` with :class:`~solvers.SolverMuJoCo`
to use Newton's contacts.

If the contact compresses too much under load, raise ``kh`` on the more
compliant side first. If it oscillates, compare a lower stiffness or smaller
timestep under the same load. To move the active contact surface itself, use
:attr:`~ModelBuilder.ShapeConfig.margin`. Positive values expand it and
negative values move it inward.

Friction
^^^^^^^^

Start with a friction coefficient ``mu`` for each participating shape based
on the surface pair. Test for slip under the normal load and tangential
motion expected in the task. If the contact reaches its friction limit too
early, check the normal load and adjust ``mu`` within a plausible range.
Increasing ``mu`` raises the available tangential force. The tangential
response below that limit depends on the solver and its friction settings.
See :doc:`Solver Tuning <simulation_tuning_solvers>`.

.. _hydroelastic-contact-damping:

Damping
^^^^^^^

Hydroelastic contacts generate zero damping by default. MuJoCo normally
selects damping automatically; its opted-in :ref:`mujoco-hydroelastic-patch-response`
preserves zero damping. SemiImplicit, Featherstone, and Style3D use the shape
damping. Steel and Kamino keep hydroelastic contacts hard unless their contact
compliance option is enabled; compliant contacts then use the per-contact
damping, so zero damping stays zero.
Opt in when constructing the pipeline:

.. code-block:: python

    from newton.geometry import HydroelasticSDF

    pipeline = newton.CollisionPipeline(
        model,
        sdf_hydroelastic_config=HydroelasticSDF.Config(generate_damping=True),
    )

This experimental option applies to all hydroelastic pairs in the pipeline.
It is a runtime pipeline setting; shape gains can still be authored in USD.
Rebuild the pipeline to change the option.

When enabled, the pipeline writes damping to :attr:`Contacts.rigid_contact_damping`
for penetrating hydroelastic contacts. Each shape contributes
``tau = max(kd, 0) / ke`` when ``ke > 0``, or zero otherwise. The two times add,
and each contact receives its stiffness times that sum. Separated speculative
contacts receive zero damping. Ordinary contacts are unaffected.

The default ``ke=2500`` and ``kd=100`` give a pair time of 0.08 s. Tune ``kh``
for stiffness and ``kd / ke`` for damping. Custom pressure laws and reduced
contacts use their exported stiffness; this does not establish their solver
convergence or preserve all damping moments after reduction.

Outside the :ref:`mujoco-hydroelastic-patch-response`, MuJoCo's Euler, RK4,
implicit, and implicitfast paths cap excessive damping when ``refsafe`` is
enabled, preserving stiffness when the timestep can resolve it. Contacts that
are too stiff for the timestep can still soften. See
:ref:`mujoco-contact-solref-conversion` for details.

SemiImplicit and Featherstone apply the generated damping explicitly. Large
coefficients can cause excessive rebound unless the timestep is reduced.
With ``generate_damping=False`` they fall back to the shape damping ``kd``.
Solver-specific overrides still apply.

Inspecting the contact surface
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Enable contact-surface output when constructing the collision pipeline.
After collision detection, retrieve the generated surface to inspect patch
location and coverage.

.. code-block:: python

    from newton.geometry import HydroelasticSDF

    pipeline = newton.CollisionPipeline(
        model, sdf_hydroelastic_config=HydroelasticSDF.Config(output_contact_surface=True)
    )
    contacts = pipeline.contacts()
    pipeline.collide(model.state(), contacts)
    surface = pipeline.hydroelastic_sdf.get_contact_surface()

If the patch flickers or looks coarse, inspect the mesh and compare a finer
SDF grid using ``target_voxel_size`` or ``max_resolution``. Check that
``narrow_band_range`` covers the distances of interest. If Newton reports
hydroelastic buffer overflows, increase ``HydroelasticSDF.Config.buffer_fraction``
to give contact generation more capacity. See :ref:`hydroelastic-memory` for buffer
limits and :github:`newton/examples/robot/example_robot_panda_hydro.py`
for an example that displays the contact surface.

Advanced Configuration
----------------------

Custom pressure laws
^^^^^^^^^^^^^^^^^^^^

The contact patch is the iso-pressure surface ``p_a == p_b``. ``signed_depth``
is the shape-margin-adjusted SDF value and follows the SDF sign convention:
negative inside the inflated surface, positive outside.
The default linear law ``p = -kh * signed_depth`` is positive when penetrating
and continues with negative pressure values just outside the surface. Supply
``pressure_func`` and ``pressure_data`` on :class:`~geometry.HydroelasticSDF.Config`
to use a different law, for example a stiffer-with-depth response.

The callback is evaluated on both sides of the contact boundary during
iso-voxel pruning and marching-cubes interpolation, so it must be finite and
monotone non-increasing for every ``signed_depth`` value that can be sampled.
Do not clip the non-contact side to zero with ``wp.max(-signed_depth, 0.0)``.
When two shapes have different stiffnesses, the pressure-balance surface can
pass through a thin outside region; a flat zero-pressure segment can move or
remove that crossing. Extend the law into the non-contact side instead:

.. code-block:: python

    @wp.struct
    class PowerPressureData:
        shape_kh: wp.array[wp.float32]
        depth_ref_m: wp.float32
        exponent: wp.float32

    @wp.func
    def power_pressure(signed_depth: wp.float32, shape_idx: wp.int32, data: PowerPressureData) -> wp.float32:
        kh = data.shape_kh[shape_idx]
        if signed_depth >= 0.0:
            return -kh * signed_depth
        depth = -signed_depth
        return kh * data.depth_ref_m * wp.pow(depth / data.depth_ref_m, data.exponent)

    model = builder.finalize()
    data = PowerPressureData()
    data.shape_kh = model.shape_material_kh
    data.depth_ref_m = 0.001
    data.exponent = 2.0
    config = HydroelasticSDF.Config(pressure_func=power_pressure, pressure_data=data)

If ``pressure_data`` stores finalized model arrays such as
``model.shape_material_kh``, build the config after ``builder.finalize()``.
The ``shape_idx`` argument passed to the callback indexes those finalized model
shape arrays directly. For simple power laws, avoid fitting both ``kh`` and an
additional gain unless you intentionally want a redundant parameterization: only
their product affects the resulting pressure.
When contact reduction is enabled, Newton reduces contacts after evaluating the
same pressure law on the hydroelastic faces; no separate linear stiffness law is
applied to reduced penetrating contacts. The evaluated pressure is stored once
per buffered face because the pair separation does not contain either shape's
individual SDF depth. Speculative contacts do not use this stored pressure;
their activation stiffness uses the declared ``kh`` values and the
:ref:`activation area described above <hydroelastic-how-it-works>`.

.. _hydroelastic-memory:

Memory and buffers
^^^^^^^^^^^^^^^^^^

Hydroelastic memory can be tuned with ``buffer_fraction`` on
:class:`~geometry.HydroelasticSDF.Config`. This scales broadphase, iso-refinement,
and hydroelastic face-contact buffer allocations from their default estimated
capacities. Lower values reduce memory usage but also reduce overflow headroom.

.. testcode:: hydro-buffer

    from newton.geometry import HydroelasticSDF

    config = HydroelasticSDF.Config(
        reduce_contacts=True,
        buffer_fraction=0.2,  # 20% of default estimates (default: 1.0)
    )

The default ``buffer_fraction`` is ``1.0``, which uses the default capacity
estimates. Lowering it reduces GPU memory usage but may cause overflow in dense contact scenes.
If runtime overflow warnings appear, increase ``buffer_fraction`` (or stage-specific
``buffer_mult_*`` values) until warnings disappear in your target scenes.
In deterministic mode these settings size the iso-voxel buffer as well, but two
limits stay fixed: one shape pair can hold at most 419,430 iso voxels, and the
face-contact buffer at most 1,048,575 contacts. If either overflows, the warning
names it; reduce the SDF resolution or the number of worlds, or disable
deterministic mode.
The host checks the overflow counters every 120 eager ``collide()`` calls.
Overflows in captured CUDA graph replays are reported at the next eager check;
a run that only replays a graph is never checked on the host.

Contact reduction for hydroelastic contacts is configured on the same
:class:`~geometry.HydroelasticSDF.Config`; see :ref:`Contact Reduction`.

References
----------

- R. Elandt, E. Drumwright, M. Sherman, and A. Ruina, "A pressure field model
  for fast, robust approximation of net contact force and moment between
  nominally rigid objects," *IEEE/RSJ International Conference on Intelligent
  Robots and Systems (IROS)*, 2019.
- L. Röstel, Y. Liu, J. Yin, M. A. Zamora Mora, M. Macklin, P. Reist, and
  T. Widmer, "GPU-accelerated hydroelastic contact via signed distance fields,"
  *Workshop on the Path Towards Generalizable Contact-Rich Robotics: Control and
  Representation (CR2) at the IEEE International Conference on Robotics and
  Automation (ICRA)*, Vienna, Austria, 2026.
  `OpenReview <https://openreview.net/forum?id=ogndqznZyY>`__.
