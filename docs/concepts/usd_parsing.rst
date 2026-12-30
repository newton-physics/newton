.. SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
.. SPDX-License-Identifier: CC-BY-4.0

.. _usd_parsing:

USD Parsing and Schema Resolver System
========================================

Newton provides USD (Universal Scene Description) ingestion and schema resolver pipelines that enable integration of physics assets authored for different simulation solvers.

Understanding USD and UsdPhysics
--------------------------------

USD (Universal Scene Description) is Pixar's open-source framework for interchange of 3D computer graphics data. It provides an ecosystem for describing 3D scenes with hierarchical composition, animation, and metadata.
UsdPhysics is the standard USD schema for physics simulation, defining for instance:

* Rigid bodies (``UsdPhysics.RigidBodyAPI``)
* Collision shapes (``UsdPhysics.CollisionAPI``)
* Joints and constraints (``UsdPhysics.Joint``)
* Materials and contact properties (``UsdPhysics.MaterialAPI``)
* Scene-level physics settings (``UsdPhysics.Scene``)

However, UsdPhysics provides only a basic foundation. Different physics solvers like PhysX and MuJoCo often require additional attributes not covered by these standard schemas.
PhysX and MuJoCo have their own schemas for describing physics assets. While some of these attributes are *conceptually* common between many solvers, many are solver-specific.
Even among the common attributes, the names and semantics may differ and they are only conceptually similar. Therefore, some transformation is needed to make these attributes usable by Newton.
Newton's schema resolver system automatically handles these differences, allowing assets authored for any solver to work with Newton's simulation. See :ref:`schema_resolvers` for more details.


Newton's USD Import System
--------------------------

Newton's :meth:`newton.ModelBuilder.add_usd` method provides a USD import pipeline that:

* Parses standard UsdPhysics schema for basic rigid body simulation setup
* Resolves common solver attributes that are conceptually similar between different solvers through configurable schema resolvers
* Handles priority-based attribute resolution when multiple solvers define conflicting values for conceptually similar properties
* Collects solver-specific attributes preserving solver-native attributes for potential use in the solver
* Supports parsing of custom Newton model/state/control attributes for specialized simulation requirements

**USD angular units:** Newton uses radians internally. UsdPhysics joint angles
and resolved joint-state angular velocities use degrees and degrees/s, respectively.
Revolute ``mjc:ref`` and ``mjc:springref`` instead follow the PhysicsScene's
``mjc:compiler:angle`` setting (degrees by default). The importer converts these
values to radians or radians/s.

**USD visual materials:** Newton imports material appearance from
`USD Preview Surface <https://openusd.org/release/spec_usdpreviewsurface.html>`__
shaders and from ``primvars:displayColor`` / ``primvars:displayOpacity``.
Proprietary shading systems such as MDL and OmniPBR are not supported, so their
properties may not survive import. A visible shape with no supported material
or display color is shown in mid-grey, the USD Preview Surface default
``diffuseColor``. Author materials with USD Preview Surface to import them
reliably.

**USD joint direction:** Newton imports ``physics:body0`` as the parent body and
``physics:body1`` as the child body. UsdPhysics measures the joint position from
the ``physics:body0`` joint frame to the ``physics:body1`` joint frame. If
``physics:body1`` is not an imported rigid body, for example because it is empty
(the world) or a static prim, the importer swaps the two ends: the world becomes
the parent and ``physics:body0`` becomes the child. The swap reverses the
direction in which the joint position is measured, so the importer negates the
axis of a swapped revolute or prismatic joint. Limits, drive targets, initial
joint state, and other per-joint values keep their authored signs, and
``joint_q`` equals the authored joint position. For these joints,
:attr:`newton.Model.joint_axis` holds the negated authored axis.

The importer reverses a swapped D6 joint, or single-axis joints merged into one
D6 joint, the same way when the joint has no rotational axis, or one rotational
axis with every translational axis parallel to it. Negating three translational
axes flips their handedness, so a swapped D6 joint with X, Y, and Z translational
axes gets a left-handed axis set.
Newton cannot reverse any other swapped D6 or merged joint. It keeps
the authored axes and emits a :class:`~newton.NewtonWarning`, because
any limits, drives, or initial state may act in the mirrored direction. Author
the joint with the rigid body as ``physics:body1`` to avoid this. A swapped spherical joint keeps its axes, so its ``joint_q`` holds the
inverse of the authored joint rotation. This does not change its motion, because
Newton imports no limits or drives for spherical joints.

Particle Simulation Geometry
----------------------------

.. experimental::

   Particle import requires ``newton-usd-schemas`` 0.5.0 or newer, which registers
   ``NewtonPointsDeformableSimAPI``, ``NewtonMPMSceneAPI``, and
   ``NewtonMPMMaterialAPI``. These schemas may evolve while the AOUSD
   deformable-material proposal is being standardized.

:meth:`newton.ModelBuilder.add_usd` imports a ``UsdGeom.Points`` prim as
particles when it applies ``NewtonPointsDeformableSimAPI`` and is governed by
``PhysicsDeformableBodyAPI`` on the Points prim or its direct parent. The body's
``physics:simulationOwner`` must select a ``PhysicsScene`` carrying
``NewtonMPMSceneAPI``. Without an authored owner, the first ``PhysicsScene`` in
stage traversal order is used.

The importer uses standard point and material representations:

* ``points`` and ``velocities`` come from ``UsdGeom.Points``. The optional
  ``ids`` attribute remains authored USD data; Newton does not currently copy it
  into its particle model.
* ``widths`` are particle diameters. An authored ``primvars:widths`` takes
  precedence and follows normal indexed, inherited, and interpolation rules.
  Widths become radii using ``width / 2`` after stage units and the prim's
  uniform world scale are applied. Non-uniform scale and shear are rejected.
* ``newton:masses`` supplies per-point masses and takes precedence over
  ``PhysicsDeformableBodyAPI`` mass or density and material density. Its length
  must match ``points``. A body-total ``physics:mass`` is otherwise distributed
  using the density-derived particle weights.
* A physics-purpose material binding supplies ``physics:density`` and
  ``NewtonMPMMaterialAPI`` properties, including
  ``newton:mpm:youngsModulus`` and ``newton:mpm:poissonsRatio``. Point-element
  ``GeomSubset`` bindings provide discrete materials within one Points prim.
* ``newton:mpm:elasticDamping`` is authored as an absolute coefficient in Pa·s.
  Until the solver stores absolute damping directly, the importer divides it by
  the resolved Young's modulus. ``newton:mpm:initialPlasticVolumeStrain`` seeds
  the per-particle ``mpm:particle_Jp`` state and is preserved by solver resets.
* When ``newton:masses`` is unauthored, mass uses a cubical MPM support volume:
  ``mass = density * transformed_width**3``. If widths are absent, Newton uses
  :attr:`newton.ModelBuilder.default_particle_radius` and a support width of
  twice that radius.

One import call currently accepts one MPM owner scene. The result's
``path_particle_map`` maps every imported Points path to its half-open
particle range in the importing builder, and ``particle_scene_path`` contains
the governing ``UsdPhysics.Scene`` prim path. Solver configuration remains an
explicit solver-specific step.

Each imported Points prim is also recorded as a
:ref:`point set <deformable-objects>` labeled with its prim path. Unlike
``path_particle_map``, point sets follow
:meth:`~newton.ModelBuilder.add_builder` and
:meth:`~newton.ModelBuilder.replicate`, so use
:attr:`~newton.Model.point_set_label` or
:class:`~newton.selection.DeformablePointSetView` to find a Points prim's
particles in a composed model.

.. code-block:: python

    import newton
    from newton.solvers import SolverImplicitMPM
    from pxr import Usd

    stage = Usd.Stage.Open("sand.usda")
    builder = newton.ModelBuilder()
    SolverImplicitMPM.register_custom_attributes(builder)
    result = builder.add_usd(stage, load_visual_shapes=False)
    particle_scene_path = result["particle_scene_path"]
    mpm_config = SolverImplicitMPM.Config.create_from_usd(stage.GetPrimAtPath(particle_scene_path))
    particle_range = result["path_particle_map"]["/World/Sand"]

The authored workflow is demonstrated by
``python -m newton.examples mpm_granular --from-usd`` and
``newton/examples/assets/mpm_sand.usda``.

.. _mpm-collider-materials:

MPM collider materials
----------------------

Per-shape MPM contact properties use Newton's existing :ref:`custom_attributes`
USD framework. Call :meth:`newton.solvers.SolverImplicitMPM.register_custom_attributes`
before :meth:`newton.ModelBuilder.add_usd`, then author these float properties
directly on a collider prim carrying ``PhysicsCollisionAPI``:

* ``newton:mpm:collider_margin``: surface offset [m]; negative values (default
  ``-1``) inherit the rigid shape margin.
* ``newton:mpm:collider_friction``: Coulomb coefficient; negative values (default
  ``-1``) inherit rigid friction, including its friction mode. An explicit
  nonnegative value overrides even a frictionless rigid shape.
* ``newton:mpm:collider_adhesion``: adhesion [Pa], default ``0``.
* ``newton:mpm:collider_projection_threshold``: allowed penetration before
  projection [m]; negative values (default ``-1``) use the solver's voxel-scaled
  default.

For example, this collider retains its rigid contact settings while giving MPM
a 3 cm margin and a friction coefficient of 0.4:

.. code-block:: usda

    def Cube "Collider" (
        prepend apiSchemas = ["PhysicsCollisionAPI"]
    ) {
        custom float newton:mpm:collider_margin = 0.03
        custom float newton:mpm:collider_friction = 0.4
    }

These solver-specific properties need no additional schema package. They are
scalar shape overrides, not bound-material or face-subset properties. Values
use SI units, independently of prim scale; the rigid collider importer supports
meter/kilogram stages. Zero is an explicit value, not a request for the default.
Builder composition and replication preserve the attributes. Explicit
:meth:`~newton.solvers.SolverImplicitMPM.setup_collider` arguments take precedence;
call that method again to apply later changes to model attributes.

Mapping loaded vertices to authored points
------------------------------------------

.. experimental::
   The ``return_source_point_indices`` option of :func:`newton.usd.get_mesh`
   may change without a formal deprecation cycle.

:func:`newton.usd.get_mesh` can return the source point index for each loaded
vertex. UV seams and normals can split one authored point into several render
vertices; the indices preserve that relationship.

.. code-block:: python

   mesh, _, point_indices = newton.usd.get_mesh(
       visual_prim, load_uvs=True, return_source_point_indices=True
   )
   vertex_data = authored_point_data[point_indices]

With this option, :func:`newton.usd.get_mesh` always returns
``(mesh, uv_indices, source_point_indices)``, where ``uv_indices`` is ``None``
unless UV indices were requested and are available. The option requires a
single mesh prim and is not available when merging a stage or file; see the
function's return table for all combinations.

Deformable Bodies
-----------------

.. experimental::

   Deformable-body import targets commit ``63c74d79`` of the **proposed** AOUSD
   UsdPhysics Deformables schema, which is not yet registered in any USD distribution.
   This is pre-release coverage: the schema may continue to evolve. Newton retains
   compatibility fallbacks for proposal names Newton has already released; using one emits
   a ``DeprecationWarning`` that names its replacement.

   The packaged ``newton-usd-schemas`` 0.9.x dependency registers Newton's extension schemas,
   but not these proposed core deformable APIs. Until AOUSD publishes them, the importer
   discovers their applied-schema tokens and attributes directly; no package upgrade is needed
   for this proposal revision.

   It is an initial implementation of a **subset** of the proposal -- see the supported
   subset and limitations below -- and is not fully proposal-compliant. It also does not
   import native OmniPhysics/PhysX deformable assets (see the vendor-namespace note below).

:meth:`newton.ModelBuilder.add_usd` imports deformable bodies authored with the `AOUSD UsdPhysics
Deformables proposal
<https://github.com/PixarAnimationStudios/OpenUSD-proposals/blob/63c74d79aa67dc98d8707af8ad68f2e1a10622b5/proposals/physics_deformables/wp_deformable_physics.md>`_,
across three families:

* **Curve / cable** -- a linear ``UsdGeom.BasisCurves`` with ``PhysicsCurvesDeformableSimAPI``
  becomes a rod: a chain of capsule bodies joined by :attr:`~newton.JointType.ROD` joints,
  usable by any solver that supports rod joints. A ``wrap=periodic`` curve also gets a body
  for the closing segment.
* **Surface / cloth** -- a ``UsdGeom.Mesh`` with ``PhysicsSurfaceDeformableSimAPI`` becomes
  cloth: particles with triangle elements and bending edges. Polygonal faces (such as quads) are
  fan-triangulated on import as a Newton extension to the proposal's triangle-only input.
  Display color and opacity come from the bound material, and ``displayColor``/``displayOpacity``
  fill what it leaves unset. A ``uniform`` primvar with one value per face applies to that face's
  triangles; other interpolations use the first value for the whole cloth.
* **Volume** -- a ``UsdGeom.TetMesh`` with ``PhysicsVolumeDeformableSimAPI`` becomes a soft
  body. Under a ``PhysicsDeformableBodyAPI`` ancestor exactly one simulation TetMesh is
  selected; other TetMeshes in that hierarchy are graphics/collision geometry and are not
  simulated. A bare ``UsdGeom.TetMesh`` without these APIs keeps the older material-density
  import.

Material attributes are read from the standard ``physics:`` namespace, as the proposal defines.
Vendor namespaces (``omniphysics:``, ``physxDeformableBody:``) are an opt-in fallback for the
same proposal-shaped attributes on bound materials: a schema resolver (e.g.
``SchemaResolverPhysx``) declares them, and they are consulted only for deformable attributes.
That is the full extent of the vendor support -- the resolver does not translate
OmniPhysics/PhysX applied schemas (such as ``PhysxDeformableSurfaceAPI``), renamed attributes,
concrete attachment prims, pose purposes, or hierarchy conventions. A native Omni/PhysX
deformable asset that does not apply the AOUSD simulation APIs is not recognized as a
deformable and imports as ordinary (static) geometry. A TetMesh material that authors its
values only under the vendor namespaces is not read without a resolver; ``add_usd()`` warns
about it when the material does not apply ``PhysicsVolumeDeformableMaterialAPI``.

Supported subset
~~~~~~~~~~~~~~~~

The first release deliberately supports a narrow, predictable set of inputs:

* Valid, enabled, **dynamic** cable, cloth, and volume simulation prims that use the AOUSD
  deformable APIs. A bound family material supplies stiffness and density. The shared
  ``physics:youngsModulus`` and ``physics:poissonsRatio`` use the proposal's 1 MPa and 0.3
  fallbacks when unauthored.

  Surface and curve physical size comes from simulation-geometry ``physics:thicknesses`` and
  ``physics:thicknesses:elementType``. Surfaces accept ``constant``, ``face``, and ``point``;
  curves accept ``constant``, ``curve``, ``segment``, and ``point``. Newton averages adjacent
  samples when it needs thickness at another element type. When no valid thickness source is
  available, it uses the proposal's 1 mm physical default (``0.001 / metersPerUnit`` in stage
  units), and completely bare cloth receives the matching 0.5 mm radius. Thickness controls
  density volume, collision radius, and any stiffness derived from the isotropic material.

  Volumes author no contact radius, so simulation TetMeshes use a
  Newton-specific 0.5 mm radius fallback (``0.0005 / metersPerUnit`` in stage units) when
  ``ModelBuilder.default_particle_radius`` has its stock value. This is Newton's fallback,
  not a volume-radius default from the proposal. To use a different radius, set
  :attr:`newton.ModelBuilder.default_particle_radius` to a non-stock value before ``add_usd()``
  (the stock 0.1 always selects the fallback) or overwrite
  :attr:`newton.ModelBuilder.particle_radius` over the soft body's particle range afterward.
  Bare TetMeshes without the simulation API continue to use the builder default directly.

  Poisson's ratios in ``(-1, 0.5)`` retain their authored value. Newton approximates ``0.5`` and
  legacy values in ``(0.5, 1)`` as ``0.499`` with a warning; values in the latter interval are a
  compatibility extension outside the proposal range. Values at or outside ``[-1, 1]`` and
  non-finite values warn and use the proposal's ``0.3`` fallback.

  * For cables, each authored ``physics:curves*Stiffness`` is a structural stiffness. A material
    may additionally apply ``NewtonCurvesDeformableMaterialAPI`` to author independently optional
    structural damping through ``newton:curves*Damping``. An unauthored stiffness mode is derived
    from the shared isotropic properties and geometry thickness; an unauthored or ``-inf`` damping
    mode leaves the rod-joint default unchanged. Newton discretizes both kinds of structural gain
    using that joint's own dual rest length ``0.5 * (L_parent + L_child)``, so unevenly sampled
    curves keep per-joint accuracy. Stretch and shear stiffness and damping have units of force and
    force times time; bend and twist use force times distance squared and force times distance
    squared times time. Newton damping requires the base
    ``PhysicsCurvesDeformableMaterialAPI``; without it, the damping is ignored.
    For experimental :ref:`rod relaxation <vbd-cable-relaxation>`, apply
    ``NewtonVbdCurvesMaterialAPI`` alongside ``PhysicsCurvesDeformableMaterialAPI``
    and call :meth:`~newton.solvers.SolverVBD.register_custom_attributes` before
    importing. VBD reads the four ``float4`` properties at USD default time.
    It warns and skips an invalid property or a missing base API.
  * For surfaces, ``physics:surfaceStretchStiffness`` and
    ``physics:surfaceBendStiffness`` map directly to Newton's isotropic membrane and bending
    modes. An unauthored structural mode is derived independently from the shared isotropic
    properties and geometry thickness. Newton cannot represent
    ``physics:surfaceShearStiffness`` independently; it warns and preserves the value in the
    import results.
  * For volumes, the shared isotropic properties become Lamé parameters. A bound material that
    applies ``PhysicsVolumeDeformableMaterialAPI`` receives the proposal's elasticity fallbacks
    even when it authors no values. A TetMesh with no applicable deformable material retains the
    builder's elasticity defaults instead.
* Typed simulation-geometry ``physics:masses`` arrays. Every non-empty array must author
  ``physics:masses:elementType``: volume supports ``constant``, ``tetrahedron``, and ``point``;
  surface supports ``constant``, ``face``, and ``point``; curves support ``constant``, ``curve``,
  ``segment``, and ``point``. Every value must be finite and strictly positive; one invalid value
  rejects the entire typed array and continues with the next source in the mass-precedence order.
  Constant and curve totals are distributed by element volume, point values are converted through
  the proposal's volume-weighted relation, and simplex element masses are lumped equally to Newton
  particles. Point conversion preserves the mass authored on points referenced by simulation
  elements but ignores, with a warning, values on orphan points.
* Simulation points, topology, normals, and rest arrays are read at the USD default time.
* Cloth and volume ``restShapePoints`` define element rest poses and mass distribution.
  Simulation ``points`` remain the initial pose. Optional ``restTriVertexIndices`` /
  ``restTetVertexIndices`` allow disjoint rest topology. For fan-triangulated polygons,
  provide one rest triangle per fan triangle, in face order.
* Cloth supports ``restAdjTriPairs`` / ``restBendAngles`` overrides. Angles are authored in
  degrees and converted to radians. Pairs refer to authored faces, including on
  fan-triangulated meshes.

  ``physics:restBendAnglesDefault`` controls edges without overrides. The default,
  ``"flat"``, sets zero rest angles. ``"restShape"`` uses rest-geometry dihedrals with the
  same vertex roles and sign as :meth:`~newton.ModelBuilder.add_cloth_mesh`.
  For disjoint topology, the dihedral uses both copies of the shared edge as placed in
  ``restShapePoints``. Coplanar, consistently oriented rest panels therefore remain flat.

  Authored overrides use this same signed dihedral convention after mesh handedness and
  reflection corrections. Import preserves the authored angle's sign. The linked proposal
  specifies degrees but does not define a sign convention.

  For non-planar cloth, Newton warns when the unauthored flat default applies without a
  valid rest shape or bend override. Set ``"restShape"`` to preserve the imported dihedrals.
  Rejected rest data does not suppress this warning; a valid zero-angle override does.
  Explicit ``"flat"`` authoring and planar cloth do not emit this migration warning.
* Cable ``physics:restShapePoints`` and ``physics:restNormals`` set a rest shape separate from
  the initial pose. This works for individual curves, periodic curves, cables rooted in an
  articulation, and welded cable graphs. Rest lengths set capsule sizes, mass volume weights,
  and the lengths used to convert material stiffness and damping to joint gains.
  Initial points set segment centers, and initial normals set segment orientations.

  When a segment is longer in the initial pose than in the rest shape, its capsule still
  uses the rest length. This can leave gaps between capsules and affect contact, as with
  native :ref:`rod joints <Rod joints>`.

  Missing rest points use the initial points. Missing rest normals use the initial normal
  values, interpreted against the rest tangents. Normals are read from ``primvars:normals``
  first, including indexed values, then from ``normals``. Both initial and rest normals use
  the prim's linear transform as material directions.

  With both rest fields absent, the cable uses its initial geometry as its rest shape,
  without a rest-shape warning. Welded cables honor authored initial normals even
  without rest fields.

  Invalid rest arrays warn and use these fallbacks. A wrong array size or shape rejects that
  field for the whole prim. Non-finite points or zero-length rest segments reject only that
  curve's rest points. Invalid rest normals fall back independently, so valid rest lengths
  still apply. If any segment's normal cannot define a rest frame, Newton rejects that
  normal source for the curve's rest frames, including when initial normals are the fallback.
  If neither source works, Newton transports the initial frames to the rest tangents.
  For the initial pose, invalid normals get a generated frame per segment;
  valid initial normals on other segments still apply.
* Hard cable-to-xform point attachments, and hard cable-to-cable junctions whose initial
  points coincide. See cable attachment positions below for cases where initial and rest
  segment lengths differ.
* Cloth/volume ``point`` to rigid-body ``xform`` attachments, including hard constraints in VBD.
* ``PhysicsElementCollisionFilter`` prims filter collisions between the paired element groups
  of their two sources (imported cables, rigid bodies, or collider prims; a count of ``0`` or
  an empty counts array selects all elements). Cloth and volume element sources warn and are
  skipped, as are filters targeting a dedicated deformable collider (that collider is not
  represented in the model).
* Standard ``physics:filteredPairs`` relationships are honored for shape-backed participants:
  an articulation (every colliding shape of its links), a rigid collider or body, a cable
  (every segment shape), or a deformable body prim owning a cable. The relationship can be
  authored on either endpoint. An articulation endpoint is the prim carrying
  ``PhysicsArticulationRootAPI``, whether that is the root joint, an ancestor or the root body;
  when that prim is also a collider or body, the whole articulation is filtered. To filter only
  the root link, author the relationship on a root-link collider that does not carry
  ``PhysicsArticulationRootAPI``. When the root link's collider is the articulation root prim
  itself, first move ``PhysicsArticulationRootAPI`` to an ancestor or move the collision geometry
  to a child prim. Plain ``Xform`` containers are not expanded; use a ``UsdPhysicsCollisionGroup``
  to filter a subtree. Pairs naming a cloth or volume deformable warn and are not lowered (they
  are particles, not shapes), as do pairs whose endpoint is missing, outside the imported
  ``root_path``, or produced no collision participant; one warning per source prim names its
  skipped targets.
* ``UsdPhysicsCollisionGroup`` membership is **not** applied to deformables; deformable
  collision filtering is per-pair only (the standard ``physics:filteredPairs`` and
  ``PhysicsElementCollisionFilter`` support above).
* Every imported deformable can be found by prim path in the import results (see below).
  After ``finalize()``, selection views use the recorded deformable object labels.
  A welded graph is selected by its graph label, not by each source curve's prim path;
  see :ref:`deformable-objects-welded-usd-graphs`.

Anything outside this set warns and is skipped, or is recorded as unsupported in the returned
attributes. It never silently becomes a different physical model. In particular: disabled
(``physics:bodyEnabled = false``) and kinematic (``physics:kinematicEnabled = true``)
deformables are skipped, malformed topology or curves are skipped, and compliant
(finite-stiffness) cable attachments and non-coincident cable junctions are kept as data but not
imported. Dynamic and static friction belong to collision geometry and are not mapped onto
the deformable collision approximation yet.

Limitations
~~~~~~~~~~~

Known gaps of the experimental importer, tracked as follow-ups:

* **Rest geometry** -- rest shapes are fixed at import time and do not update during
  simulation. Invalid cloth or volume rest geometry falls back to the simulation shape
  for the whole prim.
* **Self-contact filtering** -- :class:`~newton.solvers.SolverVBD`'s
  ``particle_rest_shape_contact_exclusion_radius`` uses initial positions in
  :attr:`~newton.Model.particle_q`; imported rest geometry does not change this reference.
  A nonzero radius can exclude contacts between initially folded or compressed regions,
  even if they are far apart at rest. The default, ``0``, disables this distance filter.
  This also applies to ``rest_shape_exclusion_radius`` in
  :meth:`~newton.CollisionPipeline.init_soft_self_contact`.
* **Disjoint cloth edges** -- adjacent rest triangles may give their shared edge different
  lengths. Newton logs a warning and uses the last adjacent triangle's rest length for
  bending. Both triangles retain their own rest bases and masses.
* **Invalid simulation geometry** -- cloth with degenerate live triangles is skipped as a
  whole. Inverted or degenerate live tetrahedra are dropped individually. With valid rest
  geometry, surviving tetrahedra keep their matching rest poses, volumes, and element masses.

  A volume with valid rest geometry is skipped before builder mutation if its live points
  or tetrahedron volumes are non-finite, or no tetrahedra survive. Without valid rest
  geometry, the existing live-shape fallback applies.
* **Dropped tetrahedra** -- partial volume import keeps the existing particle storage and
  collision surface generation. Surfaces associated with dropped tetrahedra are not removed.
* **Precision** -- rest geometry is transformed in float64 without world translation;
  simulation points are stored in float32. At very large world offsets, rounding of the
  live points can introduce slight initial strain even when an asset is authored at rest.
* **Cable attachment positions** -- attachments use native rod material endpoints and
  rest-length segment coordinates. When initial and rest segment lengths differ, these
  positions can differ from the proposal's positions on the initial curve. Import preserves
  the initial poses in ``Model.body_q`` and a newly created state. An attachment can start
  with separated anchors that the solver must bring together.
  Import does not call :func:`~newton.eval_fk`. If the application calls it, FK enforces
  the articulation's root attachment and can translate a cable rooted at an endpoint.
  Attachments outside articulations remain for the solver to enforce.
* **Springy cable attachments** -- cable attachments with a finite stiffness are not simulated.
  They are preserved in ``path_attachment_attrs`` with their authored stiffness and damping
  (silently hardening them would change the authored physics); only hard cable attachments
  (unauthored or infinite stiffness; damping does not affect hardness) become joints.
* **Cloth/volume attachment targets** -- only ``point`` sites attached to an ``xform`` under an
  imported rigid body are imported. Other site types and targets with no rigid body (static
  xforms, the world) warn and are preserved in ``path_attachment_attrs`` with an
  ``unsupported_reason``. Hard attachments require both endpoints in :class:`~newton.solvers.SolverVBD`.
* **Body state** -- ``startsAsleep`` and ``simulationOwner`` are not read. Kinematic
  deformables are skipped rather than simulated.
* **Per-element materials** -- ``GeomSubset`` physics material bindings warn and are
  ignored; one material applies to the whole simulation prim.
* **Collision participation** -- follows the rigid semantics: a deformable collides when
  its simulation geometry (or, approximated with a warning, another prim in its deformable
  body hierarchy) carries an enabled ``PhysicsCollisionAPI``; ``physics:collisionEnabled``
  falls back to true. Cables without an enabled collider import as non-colliding rods
  (dynamics only, per the proposal). Cloth and volume deformables cannot disable particle
  collision in Newton yet: they warn and import colliding. A welded cable graph shares one
  shape configuration, so any collision-enabled member curve makes the whole graph collide
  (mixed authoring warns).
* **Collision and graphics geometry** -- graphics Mesh prims can import as visual meshes; see
  :ref:`usd-deformable-visual-import` for what is imported and skipped. A dedicated
  point-based collider (every one warns) only toggles the simulation geometry's collision
  as described above and never becomes a separate rigid shape. Deformable-owned geometry
  is owned exclusively by the deformable importer: when a
  deformable is skipped as kinematic or malformed it imports as nothing, with a warning,
  rather than falling back to a rigid representation. A disabled
  (``physics:bodyEnabled = false``) deformable follows the rigid-body precedent instead:
  it is not simulated, but its collision geometry persists as static colliders (TetMesh
  and BasisCurves simulation geometry has no static representation and stays out).
* **Cable frames** -- if per-point normals are missing, segment orientation is synthesized.
  Newton projects normals perpendicular to each segment and aligns the frame with its
  tangent. It imports rest bend and twist but cannot preserve an independently tilted
  material frame for shear. Multi-turn twist is not represented.
* **Thin cable inertia** -- at the default 1 mm cable diameter, the smallest principal moment
  of short segments at typical densities may fall below
  :class:`~newton.ModelBuilder`'s inertia-validation floor, causing their inertia to be corrected
  during finalization. Explicitly authored comparably thin cables can do the same. Set
  :attr:`~newton.ModelBuilder.validate_inertia_detailed` before finalization to identify corrected
  bodies.
* **Single-segment curves** -- an open two-point curve (one segment) is warned and skipped;
  the rod representation needs at least two segments. A periodic two-point curve closes into
  two segments and imports.

**Mass distribution** follows the proposal's precedence order. Typed ``physics:masses`` on the
simulation geometry win. Next comes the ``PhysicsDeformableBodyAPI`` ``mass`` total, then body
density, family-material density, and base ``UsdPhysicsMaterialAPI`` density. If none is authored,
proposal-marked deformables use the final 1000 kg/m³ fallback rather than
``ModelBuilder.default_shape_cfg.density`` or ``ModelBuilder.default_tet_density``; only a bare
TetMesh keeps ``ModelBuilder.default_tet_density`` for compatibility. Cable element volumes use
resolved rest lengths and physical thickness: ``V = L_rest * pi * diameter**2 / 4``.
Density-derived masses and total-mass weights use these rest volumes, as the proposal requires.
Explicit segment masses still apply directly. Newton computes solid-cylinder inertia from
each resolved segment mass, radius and rest length, using the same assignment as native
:meth:`~newton.ModelBuilder.add_rod`. Collision shapes remain capsules;
``ModelBuilder.default_shape_cfg.is_solid`` does not apply to cables.

Cloth element volumes use rest triangle areas and geometry thickness. Volume deformables use
rest tetrahedron volumes. Typed mass conversion and total-mass distribution use these same volumes.

**Rest-data validation** requires integer topology and bend-pair arrays. Non-integer values are
rejected, not truncated to indices. Invalid cloth or volume rest geometry falls back to the
simulation shape before builder mutation.

Mismatched bend-array lengths fall back to ``restBendAnglesDefault``. Invalid individual entries
are skipped. For duplicate pairs, the last valid angle wins. Each of these cases is logged.

**Diagnostics** for malformed rest data use the ``newton`` logger at ``WARNING`` level. This also
applies to malformed cloth or TetMesh topology, non-finite or degenerate cloth simulation geometry,
and invalid ``restBendAnglesDefault`` tokens. Capture these with logging handlers.

Compatibility and deprecation notices are Python warnings instead.

Every imported deformable can be looked up by its prim path in the mapping
:meth:`~newton.ModelBuilder.add_usd` returns when called with ``return_deformable_results=True``:
``path_cable_map`` holds each cable's body and rod-joint indices. Generated root joints
are excluded. Welded curves return empty joint lists; see :ref:`deformable-objects-welded-usd-graphs`.
``path_cloth_map`` / ``path_soft_map`` hold each cloth's and soft body's ``[start, end)`` particle and topology
ranges. Without the flag the return shape carries no deformable entries.
The corresponding ``path_*_attrs`` entry preserves valid authored ``masses`` and ``thicknesses``
values with their resolved element type under ``simulation``.

After finalization, use the recorded labels to select deformable objects with
:class:`~newton.selection.DeformableCurveView`,
:class:`~newton.selection.DeformableSurfaceView`, or
:class:`~newton.selection.DeformableVolumeView`. Each view selects only its family
and provides state access and simulation-element ranges. Native and USD-created
deformable objects use the same view API. See :ref:`deformable-selection` for
world layout, masked resets, and getter buffers. See :ref:`deformable-objects`
for how replication and fixed-joint collapse affect the recorded ranges.

Imported deformables also populate the experimental builder identity lists
described in :ref:`deformable-objects`. These lists are separate from the
import result mappings above.

A ``PhysicsAttachment`` prim ties two sites together. Each side has a target relationship
(``src0``, ``src1``) pointing at the prim it attaches to, a site ``type`` (``type0``, ``type1``)
naming what on that prim is attached -- ``point``, ``segment``, ``face``, ``tetrahedron``, or
``xform`` -- and ``indices``/``coords`` locating the site on the target (for example, which cable
segment and the ``(u, s, t)`` position along it).

The importer supports attachments on cables. When ``src0`` is an imported cable, ``type0`` is
``point`` or ``segment``, and ``type1`` is ``xform``, each attachment site becomes a ball joint.
The joint connects the cable segment body (for an interior cable point, one flanking segment
body -- each site is a single point-point constraint) to the target: an xform, a rigid body
(kinematic bodies included), or the world frame. The created joints are returned in
``path_attachment_map``. Every parsed attachment, including unsupported ones, is described in
``path_attachment_attrs``. A finite cable attachment stiffness cannot be represented yet, so
compliant cable attachments warn and are preserved as metadata instead of becoming joints.

When ``src0`` is an imported cloth or volume deformable, ``type0`` is ``point``, ``type1`` is
``xform`` under an imported rigid body, each ``indices0`` simulation
point becomes one particle-body attachment (see
:meth:`~newton.ModelBuilder.add_attachment_particle_body`) to the ``coords1`` anchor in the
``src1`` xform frame. The authored stiffness, damping, and ``attachmentEnabled`` state are kept,
including disabled attachments and zero stiffness. The created attachment indices are listed
under ``attachment_particle_body_indices`` in that prim's ``path_attachment_attrs`` entry.
Unauthored or infinite stiffness creates a hard point constraint in
:class:`~newton.solvers.SolverVBD`, with damping ignored. Finite stiffness creates a compliant
attachment. See :ref:`Particle-body attachments` for solver support and convergence limits.

With ``override_root_xform=True``, only the articulation is moved to the import ``xform``.
Cloth and volume deformables keep their composed USD pose. The attachment anchor is
still correct in the body frame, but the deformable and the anchor start apart, so the
attachment pulls them together on the first step.

For these experimental cloth/volume attachments, Newton interprets finite
``physics:stiffness`` as a point-spring stiffness [N/m] and ``physics:damping`` as an absolute
damping coefficient [N·s/m], matching the builder API. The pinned proposal describes attachment
stiffness in force/area units; that dimensional discrepancy remains unresolved. The importer
preserves the authored numeric values and does not derive an area-dependent conversion.

A ``point``->``point`` attachment between two imported cables can be a weld. Welding happens
only when the attachment is **hard** (no authored stiffness, or infinite; authored damping
does not affect hardness) **and** the two attached points sit at the same position. Such a junction is shared structure,
not a runtime constraint: the two points become one node, and every curve connected through such
junctions is built as one :class:`~newton.Rod` with explicit edges and assembled
through :meth:`~newton.ModelBuilder.add_rod` using ``rod=`` (one capsule body per
segment, junction nodes shared). Welded junction attachments are
absorbed into the graph, so they appear in neither ``path_attachment_map`` nor
``path_attachment_attrs``. A springy or non-coincident cable-to-cable attachment is **not**
welded. It warns and is kept as unsupported in ``path_attachment_attrs``, so the authored
geometry and the constraint intent are never silently rewritten. Cable-to-xform attachments on
the same curves still import as described above.

An imported cable incorporated into an existing rigid-body articulation keeps that articulation's
existing label. Only cable-owned articulations use the cable-derived label ``"<path>_articulation"``
(a multi-curve prim labels per curve: ``"<path>_curveN_articulation"``). A free cable gets a free
root joint to the world. When an open cable has exactly one supported hard attachment at an
endpoint, that ball joint becomes the cable's root instead. An attachment to a rigid body joins
the cable to that body's articulation, whether the articulation has a fixed or floating base.
Attachments at interior points and additional attachments remain separate constraints outside
the articulation. A welded rod graph gets one free-rooted articulation per connected component;
each of its curves keeps its own body range but shares that articulation. The imported model is
ready for :meth:`~newton.ModelBuilder.finalize` with no extra steps.

A cable-owned articulation resolves self-collision from the curve prim (see the articulation
remapping below), falling back to the ``enable_self_collisions`` argument. The attribute is read
directly from the curve; no articulation API schema needs to be applied to it. In a welded graph,
any member curve authoring self-collision off disables it for the whole graph. A cable joined to
a rigid body's articulation follows that articulation's setting.

.. code-block:: python

    from newton.selection import DeformableCurveView

    result = builder.add_usd("cables.usda", return_deformable_results=True)
    # Find a cable's segments while building the scene.
    cable_bodies, cable_joints = result["path_cable_map"]["/World/Cable"]
    model = builder.finalize()  # cables are already wrapped and finalize-ready
    # Inspect the finalized body range by label.
    cable = DeformableCurveView(model, "/World/Cable")
    ((body_start, body_end),) = cable.ranges("body")

The :meth:`~newton.ModelBuilder.add_usd` return dict carries ``path_cable_attrs``,
``path_cloth_attrs`` and ``path_soft_attrs``, mapping each prim path to validated import metadata,
independent of any solver. Cable and cloth entries expose validated authored ``material`` values
and ``resolved_density``; valid geometry ``masses`` / ``thicknesses`` arrays are preserved under
``simulation`` with their element type. The volume entry exposes ``resolved_density`` and typed
masses (a volume material's ``youngsModulus`` / ``poissonsRatio`` are applied to the built soft
body and not repeated there). Each cable's ``material`` includes its authored stiffness, damping
and registered rod material properties, even when another curve represents its welded graph.
For named rod material properties, only authored default-time values reach the
converter. Wildcard converters receive ``None`` and the material prim in context.
Keys omit the ``newton:`` prefix unless the shorter name is already in use.
Structural properties take precedence over custom properties with identical keys.
For example, ``vbd:rod:relaxationTime`` holds a four-float tuple. The importer skips
a shared row if all authored values and their registered defaults are zero.
A cloth entry also keeps moduli its isotropic membrane cannot express. This lets another solver
rebuild the supported state without re-parsing the stage.
A cable entry carries a ``graph_component`` identifier only when the curve was welded into a rod
graph; curves of one graph share it, and independent or fallback cables have no such key.
It is also the label of the complete graph in ``ModelBuilder.curve_label``;
see :ref:`deformable-objects-welded-usd-graphs` for per-curve lookup.

.. note::

   Solver tuning that is not part of the supported AOUSD schemas or a documented Newton schema
   extension is not imported; supply it on the builder or model after import.

Reading a deformable bind pose
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. experimental::
   :func:`newton.usd.get_deformable_bind_pose` follows the AOUSD proposal.

Read the reference points used to bind visual geometry:

.. code-block:: python

   import newton.usd

   visual = stage.GetPrimAtPath("/World/SoftBody/Visual")
   points = newton.usd.get_deformable_bind_pose(visual)

The reader uses a ``PhysicsDeformablePoseAPI`` instance with purpose
``bindPose``, or the geometry's default-time points when none is authored.
It does not substitute rest-shape points or an animated sample. Multiple
bind poses and malformed data raise an error.

The returned array owns its storage. Points remain in authored order, local
coordinates, and stage length units. Apply transforms and unit conversion
separately. These are not render vertices split at UV or normal seams.

Finding deformable visual geometry
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. experimental::
   :func:`newton.usd.find_deformable_visual_prims` follows the AOUSD proposal.

Use this reader to inspect visual geometry without creating a simulation:

.. code-block:: python

   import newton.usd

   body = stage.GetPrimAtPath("/World/SoftBody")
   visuals = newton.usd.find_deformable_visual_prims(body)

The reader returns PointBased prims in traversal order, including instance
proxies. It excludes simulation geometry and colliders, even disabled ones.
It stops at nested deformable bodies, rigid bodies, and articulation roots.
Visibility is not a filter. The reader does not edit the stage or compute
embeddings; it only reports which prims the body owns.

.. _usd-deformable-visual-import:

Importing deformable visual meshes
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. experimental::
   Deformable visual mesh import follows the AOUSD proposal and may change.

:meth:`ModelBuilder.add_usd` uses these readers to bind graphics Mesh prims to
their owning simulation geometry. Volume meshes use tetrahedra, cloth meshes
use triangles, and cable meshes follow imported rigid segments. Graphics add
no mass or collision geometry. Set ``load_visual_shapes=False`` to omit them.

.. code-block:: python

   import newton
   import newton.geometry

   builder = newton.ModelBuilder()
   builder.add_usd("deformable.usda")
   model = builder.finalize()
   state = model.state()
   visuals = newton.geometry.DeformableVisuals(model)
   visuals.update(state)

Binding pairs the graphics and simulation bind poses in the same world frame.
Without an authored bind pose, each prim's default-time points provide it.
UV corner expansion keeps the source-point mapping, so texture seams do not
change which bind points move the visual mesh. Material textures require UVs.
Authored ``UsdTransform2d`` texture scale, rotation, and translation are preserved.
One mesh-level material applies to the whole graphics mesh. Face-level material
bindings on ``GeomSubset`` prims are not imported; a diagnostic reports that they
were ignored. Split graphics into separate Mesh prims to use different textures.
Only meshes a viewport would draw are imported, by the rule that decides
whether a rigid shape is visible: the prim is visible and its purpose is
``default`` or ``proxy``. ``ignore_paths`` applies too. A malformed visual is
logged and skipped without removing valid physics or sibling meshes.

Use the optional import result to look up a visual mesh by its USD path:

.. code-block:: python

   builder = newton.ModelBuilder()
   result = builder.add_usd("deformable.usda", return_deformable_results=True)
   mesh_index = result["path_deformable_visual_map"]["/World/SoftToy/Skin"]
   model = builder.finalize()
   skin = model.deformable_visual_meshes[mesh_index]

The map contains only successfully imported visual meshes. Its indices describe
this builder after import; it does not track copies made by later composition or
replication. Imported meshes use their graphics prim path as their initial label;
``world`` identifies each copy. USD namespaces are not rebased automatically.

Embeddings are computed at import time; authored per-vertex embedding weights
are not imported. PointBased graphics other than meshes are skipped with a
diagnostic and never become rigid shapes, and Gaussian graphics are not
imported by this path.
Triangle bindings discard normal offsets; vertices outside a volume are
clamped as described in the :ref:`visualization guide <deformable-visual-meshes>`.

Material Color Spaces
---------------------

Newton stores imported mesh colors and base-color textures in display/sRGB
space, matching the rest of the public model API. During USD import, scalar
``UsdPreviewSurface`` ``diffuseColor`` and ``baseColor`` values are resolved
from the authored input and normalized to that Newton convention.

If a scalar color has no USD color-space metadata, Newton follows the USD
Preview Surface convention and treats it as linear Rec.709 before converting it
to display/sRGB. If the attribute has authored ``colorSpace`` metadata or
inherits a color space through ``UsdColorSpaceAPI``, Newton uses
``Usd.ColorSpaceAPI.ComputeColorSpaceName`` to determine the effective color
space. Linear/raw color spaces are converted to display/sRGB; display/sRGB
colors such as ``srgb_rec709_scene`` are kept as authored. Authored color
components outside [0, 1] are clamped and non-finite colors are ignored; Newton
logs each case at ``WARNING`` on the ``newton`` logger with the path of the
attribute the value came from (see :ref:`diagnostics`). Imported opacity is
handled the same way.

Texture inputs are handled similarly at the color-texture boundary. Newton reads
``UsdUVTexture.sourceColorSpace`` first, falls back to color-space metadata on
the file attribute, and converts linear/raw color textures to display/sRGB when
they are loaded. Display/sRGB textures stay display-encoded, as do untagged
textures, whose ``sourceColorSpace`` is ``auto`` or unset and whose file
attribute has no color-space metadata or ``auto``.

For a mesh whose transformed UVs use a contiguous span of UDIM tiles in the
first row (1001 through 1010), Newton packs that span into one horizontal
base-color texture, shared by meshes using the same UDIM texture and color
space in a USD import. It composes the atlas mapping with the authored
``UsdTransform2d`` and preserves the mesh UVs. Each atlas side is limited to
4096 pixels, and tiles that differ in size from the first loaded tile are
resampled to its size with a warning. Texture filtering can blend adjacent
tiles at their edges.
A mesh that requires another row or a missing tile imports without the texture
and keeps its material color, or the mid-grey default if it has none.

Gaussian splat spherical-harmonics radiance uses the color space of its
coefficient attribute only (``radiance:sphericalHarmonicsCoefficients``, or its
half-precision ``h`` variant), without ``UsdColorSpaceAPI`` inheritance.
Untagged radiance is treated as display/sRGB.

Scalar colors, textures and Gaussian radiance classify color-space names the
same way. The supported names are:

* ``srgb``, ``srgb_texture``, ``srgb_rec709_scene``, ``srgb_rec709_display``:
  display/sRGB (:attr:`~newton.utils.ColorSpace.SRGB`).
  ``srgb_rec709_display`` is a display-referred marker that renderers without
  special handling treat like ``srgb_rec709_scene``.
* ``lin_rec709_scene``, ``lin_rec709``, ``lin_srgb``, ``raw``, ``data``,
  ``identity`` and ``linear``: linear (:attr:`~newton.utils.ColorSpace.LINEAR`).

Newton does not convert color primaries or transfer functions. Any other name,
such as ``lin_ap1_scene``, ``acescg``, ``srgb_ap1_scene`` or
``g22_rec709_scene``, is imported as linear if it looks linear (``lin_*`` or
``acescg``) and as sRGB otherwise, and a warning naming the prim or attribute
is logged. The import itself does not fail.

.. _usd_mass_inertia_precedence:

Mass and Inertia Precedence
---------------------------

.. seealso::

   :ref:`Mass and Inertia` for general concepts: the programmatic API,
   density-based inference, and finalize-time validation.

Newton resolves the mass, center of mass, and inertia of every imported rigid body in one
pass after all colliders are added, with :func:`newton.usd.resolve_mass_properties`.  The
function takes plain values, so other importers can apply the same rules; see
:ref:`usd-mass-api` below.

Per the schema's value semantics, an attribute is effective only when its value is usable:
mass and density must be positive and finite, ``diagonalInertia`` nonzero with finite,
nonnegative components, ``principalAxes`` nonzero, and ``centerOfMass`` finite.  Explicitly
authoring a schema fallback value is equivalent to leaving the attribute unauthored.

Each enabled collider contributes mass to its body:

1. Its mass comes from its effective ``physics:mass``, else its effective ``physics:density``,
   else its body's density, else the density of its bound ``UsdPhysics.MaterialAPI``,
   else the builder's default shape density.  An authored body mass fixes the total.
   The body density still affects how that mass is distributed among colliders.
2. Its inertia is its effective ``newton:inertia``, else its effective
   ``physics:diagonalInertia`` rotated by ``physics:principalAxes``, in the collider prim's
   frame, independently of where its mass comes from.
3. Otherwise its inertia is derived from its geometry and scaled to its mass.
   Effective ``physics:principalAxes`` rotate this geometric tensor in the prim frame
   before the center of mass is shifted.  When
   ``NewtonMassAPI`` is applied to the collider, ``newton:massModel`` controls whether
   inertia is derived from the full volume (``"solid"``, default) or a thin shell at the
   surface (``"shell"``).  For ``newton:massModel = "shell"`` (or ``mjc:shellinertia = true``
   without ``mjc:inertia``), ``newton:shellThickness`` sets the wall thickness [m] measured
   inward from the outer surface; the sentinel ``-inf`` (default) falls back to
   ``newton:contactMargin`` and density remains volumetric [kg/m³].  By contrast, MuJoCo's
   ``mjc:inertia = "shell"`` on ``MjcMeshCollisionAPI`` meshes follows MuJoCo's zero-thickness
   surface-area formula: unit-density mass equals surface area [m²], so collider/material
   density acts as area density [kg/m²] and shell thickness / contact margin are not used.
   An effective collider ``physics:centerOfMass``
   (in the collider prim's frame, including its scale) moves this mass, and its inertia is
   expressed about that point.  Without it, the geometric center of mass is used.

Mesh colliders contribute the mass of the authored mesh, not of its collision approximation.
A body that authors effective mass, inertia, and center of mass does not use its colliders.
For other bodies, a collider that cannot contribute mass, such as one with zero volume, is
skipped, with a warning when the body or the collider applies ``UsdPhysics.MassAPI``.

The body's own ``UsdPhysics.MassAPI`` then takes precedence over the collider aggregate:

1. ``newton:inertia`` (from ``NewtonMassAPI``) is a compact 6-element symmetric tensor
   ``[Ixx, Iyy, Izz, Ixy, Ixz, Iyz]`` already in the body frame.  When authored, it
   overrides ``physics:diagonalInertia`` and ``physics:principalAxes``.
2. The aggregate inertia is scaled by ``authored_mass / collider_mass`` if mass is
   authored, then shifted to the authored center of mass if present.  With authored mass
   but no contributing colliders or authored inertia, Newton uses a solid sphere of
   radius ``0.1 / metersPerUnit`` in stage lengths.
3. ``physics:diagonalInertia`` replaces the aggregate principal moments and
   ``physics:principalAxes`` replaces the aggregate axes independently.  If only one is
   specified, the other comes from the aggregate in OpenUSD's unsorted axis order.

Authored quantities stay in stage units.  The importer converts the builder's default
density from SI to stage units by multiplying by ``metersPerUnit**3 / kilogramsPerUnit``.
For example, on a centimeter/kilogram stage, a cube of side 10 at the default density
of 1000 kg/m³ weighs 1 kg.  Rigid-body import still expects meter/kilogram stages for
simulation and warns on non-unit metadata.

.. tip::

   For the most predictable results, fully author ``physics:mass``, ``physics:diagonalInertia``,
   ``physics:principalAxes``, and ``physics:centerOfMass`` on each rigid body.  The colliders
   then do not contribute to the body's mass properties.

.. _usd-mass-differences:

Differences from OpenUSD
~~~~~~~~~~~~~~~~~~~~~~~~

Newton resolves the imported records directly instead of calling
``UsdPhysics.RigidBodyAPI.ComputeMassProperties`` for every body.

- **Small and invalid values.**  The `OpenUSD mass parser
  <https://github.com/PixarAnimationStudios/OpenUSD/blob/v26.11/pxr/usd/usdPhysics/rigidBodyAPI.cpp#L253-L302>`_
  uses an absolute threshold of ``1e-5`` that can discard small inertias
  (`OpenUSD #4410 <https://github.com/PixarAnimationStudios/OpenUSD/issues/4410>`_).
  Newton uses the schema's exact zero sentinel so small links retain their inertia.
  It normalizes finite nonzero principal axes
  and treats non-finite values and negative moments as unspecified to keep invalid
  data out of the aggregate.  Negative diagonal components within ``1e-9`` of the
  largest absolute component are clamped to zero to preserve rank-deficient tensors.
- **Missing values.**  When mass, diagonal inertia and center of mass are complete,
  or no collider contributes, missing axes default to identity.  OpenUSD can return
  uninitialized axes in this case
  (`OpenUSD #4411 <https://github.com/PixarAnimationStudios/OpenUSD/issues/4411>`_).
  Newton treats blocked attributes as unspecified
  to avoid uninitialized reads
  (`OpenUSD #4155 <https://github.com/PixarAnimationStudios/OpenUSD/issues/4155>`_).
- **Collider selection.**  Newton uses the parser's enabled colliders so a rejected
  collider cannot add mass (`OpenUSD #4246 <https://github.com/PixarAnimationStudios/OpenUSD/issues/4246>`_)
  and instance children contribute even on older releases
  (`OpenUSD #3845 <https://github.com/PixarAnimationStudios/OpenUSD/issues/3845>`_).
- **Inherited materials.**  The physics parser can omit materials bound on an ancestor
  (`OpenUSD #4309 <https://github.com/PixarAnimationStudios/OpenUSD/issues/4309>`_).
  For colliders with no reported material, Newton resolves the physics binding through
  UsdShade to obtain the same density as ``ComputeMassProperties``.  Friction and
  restitution still use the parser's material information.
- **Defaults and extensions.**  Newton uses the builder's configurable density
  and assumes meters and kilograms for omitted unit metadata, consistent with
  rigid-body import.  OpenUSD defaults to centimeters when length metadata is absent.
  Newton also supports full tensors and shells.  A shell with authored mass but zero
  volume uses its solid geometry for missing properties.  If a body using mass schemas
  still has positive mass and zero inertia, a sphere at the default density gives it
  usable inertia.  Non-positive mass gives zero inverse mass.

.. _usd-mass-api:

Resolving Mass Properties in Other Importers
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. experimental::

An importer that reads USD data without :mod:`pxr` can apply the same rules.  It adds the
colliders with zero density, records each prim's mass schema values in a
:class:`newton.usd.MassAPIValues`, and calls :func:`newton.usd.resolve_mass_properties`
once:

.. code-block:: python

    import newton
    import newton.usd

    builder = newton.ModelBuilder()
    body = builder.add_body()
    shape = builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1, cfg=newton.ModelBuilder.ShapeConfig(density=0.0))
    collider = newton.usd.MassInputCollider.from_shape(
        builder, shape, label="/Body/Box", density=1000.0, mass_api=newton.usd.MassAPIValues(mass=2.0)
    )
    newton.usd.resolve_mass_properties(
        builder,
        [newton.usd.MassInputBody(body=body, label="/Body")],
        [collider],
        default_density=builder.default_shape_cfg.density,
    )

.. _schema_resolvers:

Schema Resolvers
----------------

Schema resolvers bridge the gap between solver-specific USD schemas and Newton's internal representation. They remap attributes authored for PhysX, MuJoCo, or other solvers to the equivalent Newton properties, handle priority-based resolution when multiple solvers define the same attribute, and collect solver-native attributes for inspection or custom pipelines.

.. experimental::

   The ``schema_resolvers`` argument in :meth:`newton.ModelBuilder.add_usd` may change without prior notice.

Solver Attribute Remapping
~~~~~~~~~~~~~~~~~~~~~~~~~~

When working with USD assets authored for other physics solvers like PhysX or MuJoCo, Newton's schema resolver system can automatically remap various solver attributes to Newton's internal representation. This enables Newton to use physics properties from assets originally designed for other simulators without manual conversion.

The following tables show examples of how solver-specific attributes are mapped to Newton's internal representation. Some attributes map directly while others require mathematical transformations.

**PhysX Attribute Remapping Examples:**

The table below shows PhysX attribute remapping examples:

.. list-table:: PhysX Attribute Remapping
   :header-rows: 1
   :widths: 30 30 40

   * - **PhysX Attribute**
     - **Newton Equivalent**
     - **Transformation**
   * - ``physxJoint:armature``
     - ``armature``
     - Direct mapping
   * - ``physxArticulation:enabledSelfCollisions``
     - ``self_collision_enabled`` (per articulation)
     - Direct mapping
   * - ``physxRigidBody:disableGravity``
     - ``body_gravity_scale`` (per body)
     - Negated; ``true`` imports as ``0.0``, otherwise ``1.0``

For mesh colliders with ``physics:approximation = "convexDecomposition"`` and
``PhysxConvexDecompositionCollisionAPI`` applied, enabling
:class:`newton.usd.SchemaResolverPhysx` imports
``physxConvexDecompositionCollision:maxConvexHulls`` (default 32) as CoACD's
hull-count limit with merging enabled, independently for each connected component.
``physxConvexDecompositionCollision:hullVertexLimit`` (default 64) sets the mesh's
hull vertex limit, taking precedence over ``physxConvexHullCollision:hullVertexLimit``
for these prims. Newton's existing hull reduction applies that vertex limit to each
output hull. Disconnected components remain separate; the result need not match
PhysX cooking.

**Newton articulation remapping:**

On articulation root prims (with ``PhysicsArticulationRootAPI`` or ``NewtonArticulationRootAPI``) and cable ``BasisCurves`` prims, the following is resolved:

.. list-table:: Newton Articulation Remapping
   :header-rows: 1
   :widths: 30 30 40

   * - **Newton Attribute**
     - **Resolved key**
     - **Transformation**
   * - ``newton:selfCollisionEnabled``
     - ``self_collision_enabled``
     - Direct mapping

The parser resolves ``self_collision_enabled`` from either ``newton:selfCollisionEnabled`` or ``physxArticulation:enabledSelfCollisions`` (in resolver priority order). The ``enable_self_collisions`` argument to :meth:`newton.ModelBuilder.add_usd` is used as the default when neither attribute is authored.

**Body gravity:**

With :class:`newton.usd.SchemaResolverPhysx` enabled, a rigid body prim with
``physxRigidBody:disableGravity = true`` imports with :attr:`newton.Model.body_gravity_scale`
``0.0``; every other body imports with ``1.0``. The Newton schema has no per-body gravity
attribute yet, so fractional scales are set with the builder or on the model. Authored
``mjc:gravcomp`` stays MuJoCo's gravity compensation in ``model.mujoco.gravcomp`` and is not
converted to a gravity scale.

**Newton Joint Attribute Remapping:**

On joint prims (``RevoluteJoint``, ``PrismaticJoint``, ``D6Joint``), the following ``NewtonJointAPI`` attributes are resolved uniformly across all DOFs of the joint:

.. list-table:: Newton Joint Attribute Remapping
   :header-rows: 1
   :widths: 30 30 40

   * - **Newton Attribute**
     - **Resolved key**
     - **Notes**
   * - ``newton:armature``
     - ``armature``
     - Direct mapping
   * - ``newton:damping``
     - ``damping``
     - Passive velocity damping
   * - ``newton:friction``
     - ``friction``
     - Direct mapping
   * - ``newton:velocityLimit``
     - ``velocity_limit``
     - ``+inf`` = unlimited (builder default)
   * - ``newton:limitStiffness``
     - ``limit_ke``
     - ``-inf`` = engine default; ``+inf`` = hard limit
   * - ``newton:limitDamping``
     - ``limit_kd``
     - ``-inf`` = engine default; ignored when ``limitStiffness`` is ``+inf``

On ``SphericalJoint`` prims, only ``newton:armature``, ``newton:damping``, and ``newton:friction`` are resolved; each applies to all three rotational DOFs.

Angular joints store gains per-degree in USD and the importer converts to per-radian internally.

**MuJoCo Attribute Remapping Examples:**

The table below shows MuJoCo attribute remapping examples, including both direct mappings and transformations:

.. list-table:: MuJoCo Attribute Remapping
   :header-rows: 1
   :widths: 30 30 40

   * - **MuJoCo Attribute**
     - **Newton Equivalent**
     - **Transformation**
   * - ``mjc:armature``
     - ``armature``
     - Direct mapping
   * - ``mjc:actuatorfrcrange:min``, ``mjc:actuatorfrcrange:max``
     - ``effort_limit``
     - Revolute and prismatic joints: larger magnitude of the range. Ignored when ``mjc:actuatorfrclimited`` is ``"false"``, or ``"auto"`` with an empty range. A smaller drive ``maxForce`` takes precedence.
   * - ``mjc:margin``
     - ``margin``
     - Direct mapping (identity under MuJoCo 3.9+). The deprecated ``legacy_margin_gap=True`` of :meth:`~newton.ModelBuilder.add_usd` restores the pre-3.9 ``margin = mjc:margin - mjc:gap`` translation. Instead, subtract ``mjc:gap`` from each ``mjc:margin`` that sets the shape margin; ``newton:contactMargin`` and unauthored margins are unaffected.
   * - ``mjc:gap``
     - ``gap``
     - Direct mapping
   * - ``mjc:inertia``
     - ``mesh_inertia``
     - Mesh collider inertia mode (``"legacy"``, ``"exact"``, ``"convex"``, or ``"shell"``). When ``mjc:inertia`` is unauthored on a mesh with ``MjcMeshCollisionAPI``, ``NewtonMeshCollisionAPI`` or ``NewtonMassAPI``, Newton follows MuJoCo's USD decoder: ``"convex"`` when ``physics:approximation = "convexHull"`` and ``"exact"`` otherwise. A shell ``mass_model`` (``newton:massModel`` / ``mjc:shellinertia``) keeps Newton's thickness-based shell inertia instead of the zero-thickness ``"shell"`` mode. Other USD meshes keep Newton's exact signed-volume inertia. Computed after shape scale (picking limited convex hulls before scale via ``mjc:maxhullvert`` or ``newton:maxHullVertices``). ``"shell"`` uses MuJoCo's zero-thickness surface-area inertia (density in kg/m²); see :ref:`usd_mass_inertia_precedence`.

**Example USD with remapped attributes:**

The following USD example demonstrates how PhysX attributes are authored in a USD file. The schema resolver automatically applies the transformations shown in the table above during import:

.. code-block:: usda

   #usda 1.0

   def PhysicsScene "Scene" (
       prepend apiSchemas = ["PhysxSceneAPI"]
   ) {
       # PhysX scene settings that Newton can understand
       uint physxScene:maxVelocityIterationCount = 16  # → max_solver_iterations = 16
   }

   def RevoluteJoint "elbow_joint" (
       prepend apiSchemas = ["PhysxJointAPI", "PhysxLimitAPI:angular"]
   ) {
       # PhysX joint attributes remapped to Newton
       float physxJoint:armature = 0.1  # → armature = 0.1
       # PhysX limit attributes (applied via PhysxLimitAPI:angular)
       float physxLimit:angular:stiffness = 1000.0  # → limit_angular_ke = 1000.0
       float physxLimit:angular:damping = 10.0  # → limit_angular_kd = 10.0

       # Initial joint state
       float state:angular:physics:position = 90  # degrees → joint_q ≈ 1.57 rad
   }

   def Mesh "collision_shape" (
       prepend apiSchemas = ["PhysicsCollisionAPI", "PhysxCollisionAPI"]
   ) {
       # PhysX collision settings (gap = contactOffset - restOffset)
       float physxCollision:contactOffset = 0.05
       float physxCollision:restOffset = 0.01   # → gap = 0.04
   }

Priority-Based Resolution
~~~~~~~~~~~~~~~~~~~~~~~~~

When multiple physics solvers define conflicting attributes for the same property, the user can define which solver attributes should be preferred by configuring the resolver order.

**Resolution Hierarchy:**

The attribute resolution process follows a three-layer fallback hierarchy to determine which value to use:

1. **Authored Values**: Resolvers are queried in priority order; the first resolver that finds an authored value on the prim returns it and remaining resolvers are not consulted.
2. **Importer Defaults**: If no authored value is found, Newton's importer uses a property-specific fallback (e.g. ``builder.default_joint_cfg.armature`` for joint armature). This takes precedence over schema-level defaults.
3. **Approximated Schema Defaults**: If neither an authored value nor an importer default is available, Newton falls back to a hardcoded approximation of each solver's schema default, defined in Newton's resolver mapping. These approximations will be replaced by actual USD schema defaults in a future release.

**Configuring Resolver Priority:**

The order of resolvers in the ``schema_resolvers`` list determines priority, with earlier entries taking precedence. To demonstrate this, consider a USD asset where the same joint has conflicting armature values authored for different solvers:

.. code-block:: usda

   def RevoluteJoint "shoulder_joint" {
       float newton:armature = 0.01
       float physxJoint:armature = 0.02
       float mjc:armature = 0.03
   }

By changing the order of resolvers in the ``schema_resolvers`` list, different attribute values will be selected from the same USD file. The following examples show how the same asset produces different results based on resolver priority:

.. testcode::
   :skipif: True

   from newton import ModelBuilder
   from newton.usd import SchemaResolverMjc, SchemaResolverNewton, SchemaResolverPhysx

   builder = ModelBuilder()

   # Configuration 1: Newton priority
   result_newton = builder.add_usd(
       source="conflicting_asset.usda",
       schema_resolvers=[SchemaResolverNewton(), SchemaResolverPhysx(), SchemaResolverMjc()]
   )
   # Result: Uses newton:armature = 0.01

   # Configuration 2: PhysX priority
   builder2 = ModelBuilder()
   result_physx = builder2.add_usd(
       source="conflicting_asset.usda",
       schema_resolvers=[SchemaResolverPhysx(), SchemaResolverNewton(), SchemaResolverMjc()]
   )
   # Result: Uses physxJoint:armature = 0.02

   # Configuration 3: MuJoCo priority
   builder3 = ModelBuilder()
   result_mjc = builder3.add_usd(
       source="conflicting_asset.usda",
       schema_resolvers=[SchemaResolverMjc(), SchemaResolverNewton(), SchemaResolverPhysx()]
   )
   # Result: Uses mjc:armature = 0.03


Solver-Specific Attribute Collection
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Some attributes are solver-specific and cannot be directly used by Newton's simulation. The schema resolver system preserves these solver-specific attributes during import, making them accessible as part of the parsing results. This is useful for:

* Debugging and inspection of solver-specific properties
* Future compatibility when Newton adds support for additional attributes
* Custom pipelines that need to access solver-native properties
* Sim-to-sim transfer where you might need to rebuild assets for other solvers

**Solver-Specific Attribute Namespaces:**

Each solver has its own namespace prefixes for solver-specific attributes. The table below shows the namespace conventions and provides examples of attributes that would be collected from each solver:

.. list-table:: Solver-Specific Namespaces
   :header-rows: 1
   :widths: 20 40 40

   * - **Engine**
     - **Namespace Prefixes**
     - **Example Attributes**
   * - **PhysX**
     - ``physx``, ``physxScene``, ``physxRigidBody``, ``physxCollision``, ``physxArticulation``
     - ``physxArticulation:enabledSelfCollisions``, ``physxSDFMeshCollision:meshScale``
   * - **MuJoCo**
     - ``mjc``
     - ``mjc:model:joint:testMjcJointScalar``, ``mjc:state:joint:testMjcJointVec3``
   * - **Newton**
     - ``newton``
     - ``newton:maxHullVertices``, ``newton:contactGap``

**Accessing Collected Solver-Specific Attributes:**

The collected attributes are returned in the result dictionary and can be accessed by solver namespace:

.. testcode::
   :skipif: True

   from newton import ModelBuilder
   from newton.usd import SchemaResolverNewton, SchemaResolverPhysx

   builder = ModelBuilder()
   result = builder.add_usd(
       source="physx_humanoid.usda",
       schema_resolvers=[SchemaResolverPhysx(), SchemaResolverNewton()],
   )

   # Access collected solver-specific attributes
   solver_attrs = result.get("schema_attrs", {})

   if "physx" in solver_attrs:
       physx_attrs = solver_attrs["physx"]
       for prim_path, attrs in physx_attrs.items():
           if "physxJoint:armature" in attrs:
               armature_value = attrs["physxJoint:armature"]
               print(f"PhysX joint {prim_path} has armature: {armature_value}")

.. _usd-mujoco-tendons:

MuJoCo Tendons
--------------

Register :class:`~newton.solvers.SolverMuJoCo` custom attributes before importing
USD assets containing ``MjcTendon`` prims:

.. code-block:: python

   import newton
   from newton.solvers import SolverMuJoCo

   builder = newton.ModelBuilder()
   SolverMuJoCo.register_custom_attributes(builder)
   builder.add_usd("robot.usda")

Both fixed and spatial tendons are supported. An unauthored ``mjc:type`` defaults
to ``"spatial"``. Spatial paths use ``mjc:path`` and optional ``mjc:path:indices``
to reference sites and wrapping spheres or cylinders, including repeated targets.
``mjc:path:segments`` and ``mjc:path:divisors`` define pulley branches;
``mjc:sideSites`` and ``mjc:sideSites:indices`` select side sites for wrapping
geometry. Segment and side-site arrays follow the indexed path order.

Referenced shapes must be included by the import options. Paths with invalid
indices or unresolved targets emit a warning and contribute no wrap entries.
MuJoCo export also warns when it skips a tendon with no usable path.

Custom Attributes from USD
--------------------------

USD assets can define custom attributes that become part of the model/state/control attributes, see :ref:`custom_attributes` for more information.
Besides the programmatic way of defining custom attributes through the :meth:`newton.ModelBuilder.add_custom_attribute` method, Newton's USD importer also supports declaring custom attributes from within a USD stage.

Custom values at ``CURVE``, ``SURFACE``, ``VOLUME``, or ``POINT_SET`` frequency are not imported
automatically yet. See :ref:`usd_deformable_custom_values` for a builder
assignment example after import.

**Overview:**

Custom attributes enable users to:

* Extend Newton's data model with application-specific properties
* Store per-body/joint/dof/shape data directly in USD assets
* Implement custom simulation behaviors driven by USD-authored data
* Organize related attributes using namespaces

**Declaration-First Pattern:**

Custom attributes must be declared on the ``PhysicsScene`` prim with metadata before being used on individual prims:

1. **Declare on PhysicsScene**: Define attributes with ``customData`` metadata specifying assignment and frequency
2. **Assign on individual prims**: Override default values using shortened attribute names

**Declaration Format:**

.. code-block:: usda

   custom <type> newton:namespace:attr_name = default_value (
       customData = {
           string assignment = "model|state|control|contact"
           string frequency = "body|shape|joint|joint_dof|joint_coord|articulation"
       }
   )

Where:

* **namespace** (optional): Custom namespace for organizing related attributes (omit for default namespace)
* **attr_name**: User-defined attribute name
* **assignment**: Storage location (``model``, ``state``, ``control``, ``contact``)
* **frequency**: Per-entity granularity (``body``, ``shape``, ``joint``, ``joint_dof``, ``joint_coord``, ``articulation``)

**Supported Data Types:**

The system automatically infers data types from authored USD values. The following table shows the mapping between USD types and Warp types used internally by Newton:

.. list-table:: Custom Attribute Data Types
   :header-rows: 1
   :widths: 25 25 50

   * - **USD Type**
     - **Warp Type**
     - **Example**
   * - ``float``
     - ``wp.float32``
     - Scalar values
   * - ``bool``
     - ``wp.bool``
     - Boolean flags
   * - ``int``
     - ``wp.int32``
     - Integer values
   * - ``float2``
     - ``wp.vec2``
     - 2D vectors
   * - ``float3``
     - ``wp.vec3``
     - 3D vectors, positions
   * - ``float4``
     - ``wp.vec4``
     - 4D vectors
   * - ``quatf``/``quatd``
     - ``wp.quat``
     - Quaternions (with automatic reordering)

**Assignment Types:**

The ``assignment`` field in the declaration determines where the custom attribute data will be stored. The following table describes each assignment type and its typical use cases:

.. list-table:: Custom Attribute Assignments
   :header-rows: 1
   :widths: 15 25 60

   * - **Assignment**
     - **Storage Location**
     - **Use Cases**
   * - ``model``
     - ``Model`` object
     - Static configuration, physical properties, metadata
   * - ``state``
     - ``State`` object
     - Dynamic quantities, targets, sensor readings
   * - ``control``
     - ``Control`` object
     - Control parameters, actuator settings, gains
   * - ``contact``
     - Contact container
     - Contact-specific properties (future use)

**USD Authoring with Custom Attributes:**

The following USD example demonstrates the complete workflow for authoring custom attributes. Note how attributes are first declared on the ``PhysicsScene`` with their metadata, then assigned with specific values on individual prims:

.. code-block:: usda

   # robot_with_custom_attrs.usda
   #usda 1.0

   def PhysicsScene "physicsScene" {
       # Declare custom attributes with metadata (default namespace)
       custom float newton:mass_scale = 1.0 (
           customData = {
               string assignment = "model"
               string frequency = "body"
           }
       )
       custom float3 newton:local_marker = (0.0, 0.0, 0.0) (
           customData = {
               string assignment = "model"
               string frequency = "body"
           }
       )
       custom bool newton:is_sensor = false (
           customData = {
               string assignment = "model"
               string frequency = "body"
           }
       )
       custom float3 newton:target_position = (0.0, 0.0, 0.0) (
           customData = {
               string assignment = "state"
               string frequency = "body"
           }
       )

       # Declare namespaced custom attributes (namespace_a)
       custom float newton:namespace_a:mass_scale = 1.0 (
           customData = {
               string assignment = "state"
               string frequency = "body"
           }
       )
       custom float newton:namespace_a:gear_ratio = 1.0 (
           customData = {
               string assignment = "model"
               string frequency = "joint"
           }
       )
       custom float2 newton:namespace_a:pid_gains = (0.0, 0.0) (
           customData = {
               string assignment = "control"
               string frequency = "joint"
           }
       )

       # Articulation frequency attribute
       custom float newton:articulation_stiffness = 100.0 (
           customData = {
               string assignment = "model"
               string frequency = "articulation"
           }
       )
   }

   def Xform "robot_body" (
       prepend apiSchemas = ["PhysicsRigidBodyAPI"]
   ) {
       # Assign values to declared attributes (default namespace)
       custom float newton:mass_scale = 1.5
       custom float3 newton:local_marker = (0.1, 0.2, 0.3)
       custom bool newton:is_sensor = true
       custom float3 newton:target_position = (1.0, 2.0, 3.0)

       # Assign values to namespaced attributes (namespace_a)
       custom float newton:namespace_a:mass_scale = 2.5
   }

   def RevoluteJoint "joint1" {
       # Assign joint attributes (namespace_a)
       custom float newton:namespace_a:gear_ratio = 2.25
       custom float2 newton:namespace_a:pid_gains = (100.0, 10.0)
   }

   # Articulation frequency attributes must be defined on the prim with PhysicsArticulationRootAPI
   def Xform "robot_articulation" (
       prepend apiSchemas = ["PhysicsArticulationRootAPI"]
   ) {
       # Assign articulation-level attributes
       custom float newton:articulation_stiffness = 150.0
   }

.. note::
   Attributes with ``frequency = "articulation"`` store per-articulation values and must be
   authored on USD prims that have the ``PhysicsArticulationRootAPI`` schema applied.

**Accessing Custom Attributes in Python:**

After importing the USD file with the custom attributes shown above, they become accessible as properties on the appropriate objects (``Model``, ``State``, or ``Control``) based on their assignment. The following example shows how to import and access these attributes:

.. code-block:: python

   from newton import ModelBuilder

   builder = ModelBuilder()

   # Import the USD file with custom attributes (from example above)
   result = builder.add_usd(
       source="robot_with_custom_attrs.usda",
   )

   model = builder.finalize()
   state = model.state()
   control = model.control()

   # Access default namespace model-assigned attributes
   body_mass_scale = model.mass_scale.numpy()        # Per-body scalar
   local_markers = model.local_marker.numpy()        # Per-body vec3
   sensor_flags = model.is_sensor.numpy()            # Per-body bool

   # Access default namespace state-assigned attributes
   target_positions = state.target_position.numpy()  # Per-body vec3

   # Access namespaced attributes (namespace_a)
   # Note: Same attribute name can exist in different namespaces with different assignments
   namespaced_mass = state.namespace_a.mass_scale.numpy()  # Per-body scalar (state assignment)
   gear_ratios = model.namespace_a.gear_ratio.numpy()       # Per-joint scalar
   pid_gains = control.namespace_a.pid_gains.numpy()        # Per-joint vec2

   arctic_stiff = model.articulation_stiffness.numpy()      # Per-articulation scalar

**Namespace Isolation:**

Attributes with the same name in different namespaces are completely independent and stored separately. This allows the same attribute name to be used for different purposes across namespaces. In the example above, ``mass_scale`` appears in both the default namespace (as a model attribute) and in ``namespace_a`` (as a state attribute). These are treated as completely separate attributes with independent values, assignments, and storage locations.

.. _sdf_hydroelastic_usd:

SDF Collision and Hydroelastic Contact
--------------------------------------

Newton configures SDF-based mesh collision and hydroelastic contact through the
``NewtonSDFCollisionAPI`` codeless schema (applied to ``Gprim`` shapes). The
schema covers two related but distinct concerns:

* **SDF collision** — resolution, narrow band, AABB padding, texture format.
  These attributes have a one-to-one mapping with PhysX's
  ``PhysxSDFMeshCollisionAPI``, so assets authored for PhysX can be ported.
* **Hydroelastic contact** — opt-in via ``newton:hydroelasticEnabled``,
  parameterized by ``newton:hydroelasticStiffness``. **Newton-only**: PhysX
  has no equivalent schema, so hydroelastic configuration must be authored
  fresh on a Newton-ready asset; there is nothing to port.

Collision margin and gap are inherited from ``NewtonCollisionAPI`` and
covered alongside the SDF mapping below.

.. note::

   ``NewtonSDFCollisionAPI`` and ``NewtonMeshCollisionAPI`` are **independent
   collision representations** and should not be applied to the same prim. If
   both are present, the importer emits a warning and uses the SDF
   configuration. Because ``physics:approximation`` is inherited from
   ``PhysicsMeshCollisionAPI``, it is a mesh-collider concept and is ignored
   (with a warning) on prims that apply ``NewtonSDFCollisionAPI``.

Newton's USD importer reads only the ``newton:*`` attributes. ``physx*:*``
attributes are collected by the schema resolver (see :ref:`schema_resolvers`)
but not applied. To make a PhysX-authored asset work in Newton, author the
Newton schemas alongside (or in place of) the PhysX ones — manually or with
the :ref:`programmatic helper <porting_physx_sdf_assets>` below.

SDF Attribute Mapping (PhysX ↔ Newton)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The following tables show the one-to-one mapping between PhysX and Newton schema
attributes, along with any unit or semantic differences.

**Collision margin (applies to any collider):**

.. list-table::
   :header-rows: 1
   :widths: 30 30 40

   * - **PhysX**
     - **Newton**
     - **Notes**
   * - ``physxCollision:restOffset``
     - ``newton:contactMargin``
     - Direct mapping [m].
   * - ``physxCollision:contactOffset``
     - ``newton:contactGap``
     - Semantic shift — see note below.

.. note::

   Newton's ``contactGap`` is additive on top of ``contactMargin``; PhysX's
   ``contactOffset`` is measured from the original shape surface. Convert as
   ``newton:contactGap = physxCollision:contactOffset - physxCollision:restOffset``.

**SDF collision configuration (per mesh shape):**

.. list-table::
   :header-rows: 1
   :widths: 30 30 40

   * - **PhysX**
     - **Newton**
     - **Notes**
   * - ``physxSDFMeshCollision:sdfResolution``
     - ``newton:sdfMaxResolution``
     - Direct mapping; must be divisible by 8.
   * - ``physxSDFMeshCollision:sdfNarrowBandThickness``
     - ``newton:sdfNarrowBandInner``,
       ``newton:sdfNarrowBandOuter``
     - Absolute distances [m]. Split into inner / outer halves — see
       *Narrow band split* below.
   * - ``physxSDFMeshCollision:sdfMargin``
     - ``newton:sdfPadding``
     - Absolute distance [m]. PhysX authors a fraction of the mesh AABB
       diagonal; multiply by the diagonal before authoring on Newton.
   * - ``physxSDFMeshCollision:sdfBitsPerSubgridPixel``
     - ``newton:sdfTextureFormat``
     - ``BitsPerPixel8/16/32`` → ``uint8`` / ``uint16`` / ``float32``.
   * - *(no equivalent)*
     - ``newton:sdfTargetVoxelSize``
     - Absolute voxel size [m]; when ``> 0``, overrides ``sdfMaxResolution``.

.. note::

   **Narrow band split.** PhysX authors a single thickness around the
   surface. Newton splits it into inner / outer halves: set
   ``newton:sdfNarrowBandInner`` to the negated value and
   ``newton:sdfNarrowBandOuter`` to the positive value in meters
   (e.g. ``-0.02`` and ``0.02``).

Hydroelastic Attributes (Newton-only)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

PhysX does not expose a hydroelastic configuration schema for rigid-body
contacts, so there is no PhysX attribute to map from. Hydroelastic contacts
are authored fresh on ``NewtonSDFCollisionAPI``:

.. list-table::
   :header-rows: 1
   :widths: 30 20 50

   * - **Attribute**
     - **Default**
     - **Notes**
   * - ``newton:hydroelasticEnabled``
     - ``false``
     - Opt-in. Both shapes in a contact pair must set ``true`` for
       hydroelastic contacts to be generated.
   * - ``newton:hydroelasticStiffness``
     - ``1e10`` [N/m³]
     - Contact stiffness coefficient. Authored alone (without
       ``hydroelasticEnabled=true``) it is a material parameter and does
       **not** turn hydroelastic on.

Hydroelastic contact uses the same SDF representation as SDF collision, so
its configuration lives on the same applied API. A mesh that opts into
hydroelastic must also have an SDF source (an ``sdfMaxResolution`` or
``sdfTargetVoxelSize`` authored, or an attached ``mesh.sdf``); the importer
validates this at parse time.

Authoring Examples
~~~~~~~~~~~~~~~~~~

A typical PhysX-authored SDF mesh collider looks like this:

.. code-block:: usda

   #usda 1.0

   def Xform "Body"
   (
       prepend apiSchemas = ["PhysicsRigidBodyAPI"]
   )
   {
       def Mesh "CollisionMesh"
       (
           prepend apiSchemas = [
               "PhysicsCollisionAPI",
               "PhysxCollisionAPI",
               "PhysxSDFMeshCollisionAPI",
           ]
       )
       {
           float physxCollision:restOffset = 0.002
           float physxCollision:contactOffset = 0.005
           uint physxSDFMeshCollision:sdfResolution = 256
           float physxSDFMeshCollision:sdfNarrowBandThickness = 0.01
           float physxSDFMeshCollision:sdfMargin = 0.01
           token physxSDFMeshCollision:sdfBitsPerSubgridPixel = "BitsPerPixel16"
       }
   }

The same asset using Newton schemas:

.. code-block:: usda

   #usda 1.0

   def Xform "Body"
   (
       prepend apiSchemas = ["PhysicsRigidBodyAPI"]
   )
   {
       def Mesh "CollisionMesh"
       (
           prepend apiSchemas = ["NewtonSDFCollisionAPI"]
       )
       {
           float newton:contactMargin = 0.002
           float newton:contactGap = 0.003
           uniform int newton:sdfMaxResolution = 256
           uniform float newton:sdfNarrowBandInner = -0.02
           uniform float newton:sdfNarrowBandOuter = 0.02
           uniform float newton:sdfPadding = 0.02
           uniform token newton:sdfTextureFormat = "uint16"
       }
   }

Two details are worth highlighting:

* ``newton:contactGap = 0.003`` (PhysX ``contactOffset=0.005`` minus
  ``restOffset=0.002``), because Newton's gap is additive on top of the margin.
* PhysX authors the narrow-band thickness as a fraction of the mesh AABB
  diagonal; Newton authors absolute distances [m] split into inner/outer
  halves. For a unit-cube-ish mesh, a PhysX fraction of ``0.01`` corresponds
  to roughly ``±0.02`` m (``0.01 * sqrt(3)``).

To also opt into hydroelastic contacts, set ``newton:hydroelasticEnabled=true``
on the same ``NewtonSDFCollisionAPI`` and author ``newton:hydroelasticStiffness``:

.. code-block:: usda

   def Mesh "CollisionMesh"
   (
       prepend apiSchemas = ["NewtonSDFCollisionAPI"]
   )
   {
       uniform int newton:sdfMaxResolution = 256
       bool newton:hydroelasticEnabled = true
       float newton:hydroelasticStiffness = 1e7
   }

.. _porting_physx_sdf_assets:

Programmatic Porting from PhysX
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The following helper rewrites PhysX SDF attributes to their Newton equivalents
on every prim that has ``PhysxSDFMeshCollisionAPI`` applied. It is a starting
point — edit the token map if your assets use different bit-depth or texture
conventions. A ``defaults`` argument controls how unauthored PhysX attributes
are handled: ``PortDefaults.NEWTON`` (default) leaves the corresponding
Newton attributes unauthored so the Newton importer applies its own schema
defaults, while ``PortDefaults.PHYSX`` backfills from the PhysX schema
defaults so the ported authoring preserves PhysX-fidelity behavior. The
snippet below is executed as part of the documentation test suite, so it
doubles as an end-to-end regression against Newton's importer.

.. testcode::

   import enum
   import math

   from pxr import Sdf, Usd, UsdGeom, UsdPhysics

   _BITS_TO_FORMAT = {
       "BitsPerPixel8": "uint8",
       "BitsPerPixel16": "uint16",
       "BitsPerPixel32": "float32",
   }

   # PhysX per-shape schema defaults for SDF attributes. restOffset / contactOffset
   # default to -inf in PhysX (defer to scene-level defaults) and therefore have no
   # per-shape value to backfill — they are intentionally omitted here.
   _PHYSX_DEFAULTS = {
       "physxSDFMeshCollision:sdfResolution": 256,
       "physxSDFMeshCollision:sdfNarrowBandThickness": 0.01,
       "physxSDFMeshCollision:sdfMargin": 0.01,
       "physxSDFMeshCollision:sdfBitsPerSubgridPixel": "BitsPerPixel16",
   }


   class PortDefaults(enum.Enum):
       """Source for unauthored attributes during porting: ``NEWTON`` leaves
       the Newton attribute unauthored (importer applies its own schema
       defaults); ``PHYSX`` backfills from PhysX schema defaults."""

       NEWTON = "newton"
       PHYSX = "physx"

   def _get(prim, name):
       attr = prim.GetAttribute(name)
       if not attr or not attr.HasAuthoredValue():
           return None
       return attr.Get()

   def _physx_attr(prim, name, defaults):
       """Read a PhysX attribute, falling back to its schema default in PHYSX mode."""
       v = _get(prim, name)
       if v is None and defaults is PortDefaults.PHYSX:
           return _PHYSX_DEFAULTS.get(name)
       return v

   def _set(prim, name, type_name, value):
       prim.CreateAttribute(name, type_name, custom=False).Set(value)

   def _has_applied_schema(prim, name):
       # Read apiSchemas metadata directly so detection works even when the
       # schema type is not registered with the USD runtime.
       op = prim.GetMetadata("apiSchemas")
       if op is None:
           return False
       return any(name in items for items in (op.explicitItems, op.prependedItems,
                                              op.appendedItems, op.addedItems,
                                              op.orderedItems) if items)

   def _bbox_diag(prim) -> float | None:
       """World-space AABB diagonal [m] of ``prim``, or ``None`` if empty."""
       cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(),
                                 includedPurposes=[UsdGeom.Tokens.default_])
       rng = cache.ComputeWorldBound(prim).ComputeAlignedRange()
       if rng.IsEmpty():
           return None
       size = rng.GetSize()
       diag = size.GetLength()
       return float(diag) if diag > 0 else None

   def port_physx_sdf_to_newton(
       stage: Usd.Stage, defaults: PortDefaults = PortDefaults.NEWTON,
   ) -> int:
       """Rewrite PhysxSDFMeshCollisionAPI / PhysxCollisionAPI attrs on each
       prim as NewtonSDFCollisionAPI / NewtonCollisionAPI attrs. Returns the
       number of prims modified. See :class:`PortDefaults` for the meaning of
       ``defaults``."""
       modified = 0
       for prim in stage.Traverse():
           if not _has_applied_schema(prim, "PhysxSDFMeshCollisionAPI"):
               continue

           # Margins: newton:contactMargin == restOffset;
           # newton:contactGap == contactOffset - restOffset. PhysX uses -inf
           # as a "defer to scene default" sentinel on both fields; skip the
           # mapping in that case so we don't write -inf into newton:contactMargin
           # (which has no sentinel).
           rest = _get(prim, "physxCollision:restOffset")
           contact = _get(prim, "physxCollision:contactOffset")
           if rest is not None and rest != float("-inf"):
               _set(prim, "newton:contactMargin", Sdf.ValueTypeNames.Float, float(rest))
           if (
               rest is not None and contact is not None
               and rest != float("-inf") and contact != float("-inf")
           ):
               _set(prim, "newton:contactGap", Sdf.ValueTypeNames.Float,
                    float(contact) - float(rest))

           # SDF resolution (direct).
           res = _physx_attr(prim, "physxSDFMeshCollision:sdfResolution", defaults)
           if res is not None:
               _set(prim, "newton:sdfMaxResolution", Sdf.ValueTypeNames.Int, int(res))

           # PhysX authors narrow band / margin as a fraction of the mesh
           # AABB diagonal. Newton authors absolute distances [m], so
           # multiply by the bbox diagonal at port time.
           diag = _bbox_diag(prim)

           # Narrow band: single fraction -> (inner=-t*diag, outer=+t*diag).
           t = _physx_attr(prim, "physxSDFMeshCollision:sdfNarrowBandThickness", defaults)
           if t is not None and diag is not None:
               abs_t = float(t) * diag
               _set(prim, "newton:sdfNarrowBandInner", Sdf.ValueTypeNames.Float, -abs_t)
               _set(prim, "newton:sdfNarrowBandOuter", Sdf.ValueTypeNames.Float, abs_t)

           # Margin: fraction -> absolute [m] via diag.
           m = _physx_attr(prim, "physxSDFMeshCollision:sdfMargin", defaults)
           if m is not None and diag is not None:
               _set(prim, "newton:sdfPadding", Sdf.ValueTypeNames.Float,
                    float(m) * diag)

           # Texture format token translation.
           bits = _physx_attr(prim, "physxSDFMeshCollision:sdfBitsPerSubgridPixel", defaults)
           if bits is not None:
               fmt = _BITS_TO_FORMAT.get(str(bits))
               if fmt is not None:
                   _set(prim, "newton:sdfTextureFormat", Sdf.ValueTypeNames.Token, fmt)

           # Apply the Newton SDF API so the importer honors schema defaults
           # for any attributes left unauthored. NewtonSDFCollisionAPI inherits
           # NewtonCollisionAPI and PhysicsCollisionAPI; listing them explicitly
           # would be redundant.
           prim.AddAppliedSchema("NewtonSDFCollisionAPI")
           modified += 1
       return modified

   # Round-trip demo: PhysX-authored stage -> port -> verify.
   stage = Usd.Stage.CreateInMemory()
   UsdPhysics.Scene.Define(stage, "/World")
   body = stage.DefinePrim("/World/Body", "Xform")
   UsdPhysics.RigidBodyAPI.Apply(body)
   mesh = UsdGeom.Mesh.Define(stage, "/World/Body/CollisionMesh")
   mesh.CreatePointsAttr([(-0.5, -0.5, -0.5), (0.5, -0.5, -0.5), (0.5, 0.5, -0.5),
                          (-0.5, 0.5, -0.5), (-0.5, -0.5, 0.5), (0.5, -0.5, 0.5),
                          (0.5, 0.5, 0.5), (-0.5, 0.5, 0.5)])
   mesh.CreateFaceVertexCountsAttr([4, 4, 4, 4, 4, 4])
   mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 5, 4,
                                     2, 3, 7, 6, 0, 3, 7, 4, 1, 2, 6, 5])
   p = mesh.GetPrim()
   UsdPhysics.CollisionAPI.Apply(p)
   p.AddAppliedSchema("PhysxCollisionAPI")
   p.AddAppliedSchema("PhysxSDFMeshCollisionAPI")
   p.CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(0.002)
   p.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(0.005)
   p.CreateAttribute("physxSDFMeshCollision:sdfResolution", Sdf.ValueTypeNames.UInt).Set(256)
   p.CreateAttribute("physxSDFMeshCollision:sdfNarrowBandThickness",
                     Sdf.ValueTypeNames.Float).Set(0.01)
   p.CreateAttribute("physxSDFMeshCollision:sdfMargin", Sdf.ValueTypeNames.Float).Set(0.02)
   p.CreateAttribute("physxSDFMeshCollision:sdfBitsPerSubgridPixel",
                     Sdf.ValueTypeNames.Token).Set("BitsPerPixel16")

   assert port_physx_sdf_to_newton(stage) == 1

   # After porting, each mapped Newton attribute is authored with the
   # expected value and the Newton API schemas are applied. Float comparisons
   # are approximate because USD stores floats as float32.
   def _close(a, b, tol=1e-6):
       return abs(a - b) <= tol

   assert _close(_get(p, "newton:contactMargin"), 0.002)
   assert _close(_get(p, "newton:contactGap"), 0.003)
   assert _get(p, "newton:sdfMaxResolution") == 256
   _diag = math.sqrt(3)  # unit cube [-0.5, 0.5]^3
   assert _close(_get(p, "newton:sdfNarrowBandInner"), -0.01 * _diag, tol=1e-5)
   assert _close(_get(p, "newton:sdfNarrowBandOuter"), 0.01 * _diag, tol=1e-5)
   assert _close(_get(p, "newton:sdfPadding"), 0.02 * _diag, tol=1e-5)
   assert _get(p, "newton:sdfTextureFormat") == "uint16"
   assert _has_applied_schema(p, "NewtonSDFCollisionAPI")

   # PHYSX-mode demo: applied API with no authored attrs -> backfill from PhysX defaults.
   stage2 = Usd.Stage.CreateInMemory()
   mesh2 = UsdGeom.Mesh.Define(stage2, "/Body/CollisionMesh")
   mesh2.CreatePointsAttr([(-0.5, -0.5, -0.5), (0.5, -0.5, -0.5), (0.5, 0.5, -0.5),
                           (-0.5, 0.5, -0.5), (-0.5, -0.5, 0.5), (0.5, -0.5, 0.5),
                           (0.5, 0.5, 0.5), (-0.5, 0.5, 0.5)])
   mesh2.CreateFaceVertexCountsAttr([4, 4, 4, 4, 4, 4])
   mesh2.CreateFaceVertexIndicesAttr([0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 5, 4,
                                      2, 3, 7, 6, 0, 3, 7, 4, 1, 2, 6, 5])
   p2 = mesh2.GetPrim()
   p2.AddAppliedSchema("PhysxSDFMeshCollisionAPI")
   assert port_physx_sdf_to_newton(stage2, defaults=PortDefaults.PHYSX) == 1
   assert _get(p2, "newton:sdfMaxResolution") == 256
   assert _close(_get(p2, "newton:sdfNarrowBandOuter"), 0.01 * _diag, tol=1e-5)
   assert _close(_get(p2, "newton:sdfPadding"), 0.01 * _diag, tol=1e-5)
   assert _get(p2, "newton:sdfTextureFormat") == "uint16"

   # NEWTON mode (default): leave Newton attrs unauthored; importer applies its own schema defaults.
   stage3 = Usd.Stage.CreateInMemory()
   mesh3 = UsdGeom.Mesh.Define(stage3, "/Body/CollisionMesh")
   mesh3.CreatePointsAttr([(-0.5, -0.5, -0.5), (0.5, -0.5, -0.5), (0.5, 0.5, -0.5),
                           (-0.5, 0.5, -0.5), (-0.5, -0.5, 0.5), (0.5, -0.5, 0.5),
                           (0.5, 0.5, 0.5), (-0.5, 0.5, 0.5)])
   mesh3.CreateFaceVertexCountsAttr([4, 4, 4, 4, 4, 4])
   mesh3.CreateFaceVertexIndicesAttr([0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 5, 4,
                                      2, 3, 7, 6, 0, 3, 7, 4, 1, 2, 6, 5])
   p3 = mesh3.GetPrim()
   p3.AddAppliedSchema("PhysxSDFMeshCollisionAPI")
   assert port_physx_sdf_to_newton(stage3) == 1  # default is PortDefaults.NEWTON
   assert _get(p3, "newton:sdfMaxResolution") is None
   assert _get(p3, "newton:sdfNarrowBandOuter") is None
   assert _get(p3, "newton:sdfPadding") is None
   assert _has_applied_schema(p3, "NewtonSDFCollisionAPI")

   # Xform-scale demo: PhysX fractional SDF distances are fractions of the
   # SCALED collision shape's AABB, so we use ComputeWorldBound (which
   # captures ancestor xformOps) rather than ComputeLocalBound.
   import pxr.Gf as _Gf  # noqa: PLC0415
   stage4 = Usd.Stage.CreateInMemory()
   parent = UsdGeom.Xform.Define(stage4, "/Body")
   parent.AddScaleOp().Set(_Gf.Vec3f(2.0, 3.0, 1.0))
   mesh4 = UsdGeom.Mesh.Define(stage4, "/Body/CollisionMesh")
   mesh4.CreatePointsAttr([(-0.5, -0.5, -0.5), (0.5, -0.5, -0.5), (0.5, 0.5, -0.5),
                           (-0.5, 0.5, -0.5), (-0.5, -0.5, 0.5), (0.5, -0.5, 0.5),
                           (0.5, 0.5, 0.5), (-0.5, 0.5, 0.5)])
   mesh4.CreateFaceVertexCountsAttr([4, 4, 4, 4, 4, 4])
   mesh4.CreateFaceVertexIndicesAttr([0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 5, 4,
                                      2, 3, 7, 6, 0, 3, 7, 4, 1, 2, 6, 5])
   p4 = mesh4.GetPrim()
   p4.AddAppliedSchema("PhysxSDFMeshCollisionAPI")
   p4.CreateAttribute("physxSDFMeshCollision:sdfMargin", Sdf.ValueTypeNames.Float).Set(0.01)
   assert port_physx_sdf_to_newton(stage4) == 1
   # Scaled world-space diagonal: sqrt((1*2)^2 + (1*3)^2 + (1*1)^2) = sqrt(14)
   _scaled_diag = math.sqrt(14.0)
   assert _close(_get(p4, "newton:sdfPadding"), 0.01 * _scaled_diag, tol=1e-5)

The helper leaves the original ``PhysxSDFMeshCollisionAPI`` attributes in place
so the asset continues to work with PhysX; you can optionally remove them after
verifying the Newton import.

.. tip::

   Applying ``NewtonSDFCollisionAPI`` declares the prim's SDF configuration.
   The importer fills in schema defaults for any attributes that are not
   authored (e.g. ``sdfMaxResolution=64``; ``sdfPadding`` defaults to the
   value of ``newton:contactGap``).

   For **mesh** shapes, applying the API causes ``ModelBuilder.finalize()``
   to build a deferred SDF on the underlying ``Mesh``. For **primitive**
   shapes (sphere, box, capsule, cylinder, cone, ellipsoid), the SDF
   parameters are recorded but no texture SDF is generated unless
   ``newton:hydroelasticEnabled = true`` is also set — primitive texture
   SDFs are produced today only along the hydroelastic contact path.

   Hydroelastic contacts are folded into the same API and are **opt-in**:
   ``newton:hydroelasticEnabled`` defaults to ``false``. Set it to
   ``true`` to enable hydroelastic contacts on a shape
   (``hydroelasticStiffness`` defaults to ``1e10``).
   ``newton:hydroelasticStiffness`` authored on its own is a material
   parameter and does **not** flip hydroelastic contacts on. To remove
   the configuration entirely, remove ``NewtonSDFCollisionAPI`` from the
   prim (e.g. via USD variant sets) — there is no separate toggle
   attribute.


Limitations
-----------

Importing USD files where many (> 30) mesh colliders are under the same rigid body
can result in a crash in OpenUSD's native physics parser.  This is a known
thread-safety issue in OpenUSD, **fixed in OpenUSD 26.08**: no workaround is needed
when the USD runtime is 26.08 or newer, whether it comes from ``usd-core`` or from
the OpenUSD build bundled in ``usd-exchange``.

Newton still supports older ``usd-core`` releases, so the workaround below remains
relevant when running against a USD runtime older than 26.08.  It can be applied by
setting the work concurrency limit to 1 before ``pxr`` initializes its thread pool.

.. note::

   Setting the concurrency limit to 1 disables multi-threaded USD processing
   globally and may degrade performance of other OpenUSD workloads in the same
   process.  Prefer upgrading to OpenUSD 26.08 or newer instead.

Choose **one** of the two approaches below — do not combine them.
``PXR_WORK_THREAD_LIMIT`` is evaluated once when ``pxr`` is first imported and
cached for the lifetime of the process; after that point,
``Work.SetConcurrencyLimit()`` cannot override it.  Conversely, if the env var
*is* set, calling ``Work.SetConcurrencyLimit()`` has no effect.

**Option A — environment variable (before any USD import):**

.. code-block:: python

   import os
   os.environ["PXR_WORK_THREAD_LIMIT"] = "1"  # must precede any pxr import

   from newton import ModelBuilder

   builder = ModelBuilder()
   result = builder.add_usd(
       source="rigid_body_with_many_mesh_colliders.usda",
   )

**Option B —** ``Work.SetConcurrencyLimit`` **(only when the env var is not set):**

.. code-block:: python

   from pxr import Work
   import os

   if "PXR_WORK_THREAD_LIMIT" not in os.environ:
       Work.SetConcurrencyLimit(1)

   from newton import ModelBuilder

   builder = ModelBuilder()
   result = builder.add_usd(
       source="rigid_body_with_many_mesh_colliders.usda",
   )

.. seealso::

   `threadLimits.h`_ (API reference) and `threadLimits.cpp`_ (implementation)
   document the precedence rules between the environment variable and the API.

   .. _threadLimits.h: https://openusd.org/dev/api/thread_limits_8h.html
   .. _threadLimits.cpp: https://github.com/PixarAnimationStudios/OpenUSD/blob/release/pxr/base/work/threadLimits.cpp
