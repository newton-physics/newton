.. SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
.. SPDX-License-Identifier: CC-BY-4.0

.. _Worlds:

Worlds
======

Newton enables multiple independent simulations, referred to as *worlds*, within a single :class:`~newton.Model` object.
Each *world* provides an index-based grouping of all primary simulation entities such as particles, bodies, shapes, joints, articulations and equality constraints.


Overview
--------

GPU-accelerated operations in Newton often involve parallelizing over an entire set of model entities, e.g. bodies, shapes or joints, without needing to consider which specific world they belong to.
However, some operations, such as those part of Collision Detection (CD), can exploit world-based grouping to effectively filter out potential collisions between shapes that belong to different worlds.
Moreover, world-based grouping can also facilitate partitioning of thread grids according to both world indices and the number of entities per world.
Such operations facilitate support for simulating multiple, and potentially heterogeneous, worlds defined within a :class:`~newton.Model` instance.
Lastly, world-based grouping also enables selectively operating on only the entities that belong to a specific world, i.e. masking, as well as partitioning of the :class:`~newton.Model` and :class:`~newton.State` data.

.. experimental::

   Support for fully heterogeneous simulations is still under active development
   and may change without prior notice.
   At present time, although the :class:`~newton.ModelBuilder` and :class:`~newton.Model` objects support instantiating worlds with different disparate entities, not all solvers are able to simulate them.
   Moreover, the selection API still operates under the assumption of model homogeneity, but this is expected to also support heterogeneous simulations in the near future.

.. _World assignment:

World Assignment
----------------

World assignment is managed by :class:`~newton.ModelBuilder` when entities are added through methods such as :meth:`~newton.ModelBuilder.add_body`,
:meth:`~newton.ModelBuilder.add_joint`, and :meth:`~newton.ModelBuilder.add_shape`. Assignment can either be global (world index ``-1``) or specific to a particular world (indices ``0, 1, 2, ...``).
The supported workflows are:

* Add entities before the first call to :meth:`~newton.ModelBuilder.begin_world` or after the last call to :meth:`~newton.ModelBuilder.end_world` to place them in the global world (index ``-1``), or between those calls to place them in a specific world.
* Create worlds from a sub-builder with :meth:`~newton.ModelBuilder.add_world` or :meth:`~newton.ModelBuilder.replicate`.

Within a world scope, each entity is assigned the current world index. The :attr:`~newton.ModelBuilder.current_world` attribute is a read-only property that reflects the active builder context and should not be set directly.

The following example creates two different worlds within a single model:

.. testcode::

   import warp as wp
   import newton

   builder = newton.ModelBuilder()

   # Global entity at front (world -1)
   builder.add_ground_plane()

   # World 0: two free-floating spheres
   builder.begin_world()
   b0 = builder.add_body(mass=1.0)
   b1 = builder.add_body(mass=1.0)
   builder.add_shape_sphere(body=b0, radius=0.1)
   builder.add_shape_sphere(body=b1, radius=0.1)
   builder.end_world()

   # World 1: fixed-base revolute articulation with boxes
   builder.begin_world()
   link0 = builder.add_link(mass=1.0)
   j0 = builder.add_joint_fixed(parent=-1, child=link0)
   link1 = builder.add_link(mass=2.0)
   j1 = builder.add_joint_revolute(parent=link0, child=link1)
   builder.add_articulation(joints=[j0, j1])
   builder.add_shape_box(body=link0, hx=0.1, hy=0.1, hz=0.1)
   builder.add_shape_box(body=link1, hx=0.1, hy=0.1, hz=0.1)
   builder.end_world()

   # Global entity at back (world -1)
   builder.add_shape_box(body=-1, hx=0.5, hy=0.5, hz=0.05)

   model = builder.finalize()

In this example, we create a model with two worlds (world ``0`` and world ``1``) containing different bodies, shapes and joints, as well as two global entities (the ground plane at the front and a static box at the back, both with world index ``-1``).

For homogeneous multi-world scenes, prefer :meth:`~newton.ModelBuilder.add_world` or :meth:`~newton.ModelBuilder.replicate` instead of manually repeating world scopes for each copy.


.. _World grouping:

World Grouping
--------------

The :class:`~newton.ModelBuilder` maintains internal lists that track the world assignment of each entity added to it.
When :meth:`~newton.ModelBuilder.finalize` is called, the :class:`~newton.Model` object generated will contain arrays that store the world indices for each entity type.

Specifically, the entity types that currently support world grouping include:

- Particles: :attr:`~newton.Model.particle_world`
- Bodies: :attr:`~newton.Model.body_world`
- Shapes: :attr:`~newton.Model.shape_world`
- Joints: :attr:`~newton.Model.joint_world`
- Articulations: :attr:`~newton.Model.articulation_world`

The corresponding world grouping arrays for the example above are:

.. testcode::

   print("Body worlds:", model.body_world.numpy().tolist())
   print("Shape worlds:", model.shape_world.numpy().tolist())
   print("Joint worlds:", model.joint_world.numpy().tolist())

.. testoutput::

   Body worlds: [0, 0, 1, 1]
   Shape worlds: [-1, 0, 0, 1, 1, -1]
   Joint worlds: [0, 0, 1, 1]


.. _World starts:

World Start Indices & Dimensions
--------------------------------

In addition to the world grouping arrays, the :class:`~newton.Model` object will also contain Warp arrays that store the per-world starting indices for each entity type.

These arrays include:

- Particles: :attr:`~newton.Model.particle_world_start`
- Bodies: :attr:`~newton.Model.body_world_start`
- Shapes: :attr:`~newton.Model.shape_world_start`
- Joints: :attr:`~newton.Model.joint_world_start`
- Articulations: :attr:`~newton.Model.articulation_world_start`

To handle the special case of joint entities, that vary in the number of DOFs, coordinates and constraints, the model also provides arrays that store the per-world starting indices in these specific dimensions:

- Joint DOFs: :attr:`~newton.Model.joint_dof_world_start`
- Joint Coordinates: :attr:`~newton.Model.joint_coord_world_start`
- Joint Constraints: :attr:`~newton.Model.joint_constraint_world_start`

All ``*_world_start`` arrays adopt a special format that facilitates accounting of the total number of entities in each world as well as the global world (index ``-1``) at the front and back of each per-entity array such as :attr:`~newton.Model.body_world`.
Specifically, each ``*_world_start`` array contains ``world_count + 2`` entries, with the first ``world_count`` entries corresponding to starting indices of each ``world >= 0`` world,
the second-to-last entry corresponding to the starting index of the global entities at the back (world index ``-1``), and the last entry corresponding to total number of entities or dimensions in the model.

With this format, we can easily compute the number of entities per world by computing the difference between consecutive entries in these arrays (since they are essentially cumulative sums),
as well as the total number of global entities by summing the first entry with the difference of the last two.

Unlike per-world value and selection arrays, a ``*_world_start`` array does
not provide one contiguous slot for global world ``-1``. Global entities can
occur in two ranges because they may be added both before the first local
world and after the last local world:

* ``[0, world_start[0])`` contains global entities added at the front.
* ``[world_start[-2], world_start[-1])`` contains global entities added at the
  back.

For example, the shape arrays in the scene above have this layout:

.. code-block:: text

   shape index:        0   1   2   3   4   5
   shape_world:       -1   0   0   1   1  -1
   shape_world_start: [1, 3, 5, 6]

World ``0`` occupies shape indices ``[1, 3)`` and world ``1`` occupies
``[3, 5)``. The two global shapes are split between index ``0`` at the front
and index ``5`` at the back, so no single slice from ``shape_world_start``
selects both. To select every global shape, test the per-shape world indices:

.. code-block:: python

   global_shape_mask = model.shape_world.numpy() == -1
   # [True, False, False, False, False, True]

Continuing the same example, we can compute the per-world shape counts as follows:

.. testcode::

   print("world_count:", model.world_count)

   # Shape start indices per world
   # Entries: [start_world_0, start_world_1, start_global_back, total_shapes]
   shape_start = model.shape_world_start.numpy()
   print("Shape starts:", shape_start.tolist())

   # Compute per-world shape counts
   world_shape_counts = [
       int(shape_start[i + 1] - shape_start[i])
       for i in range(model.world_count)
   ]
   # Global shapes: those at the front (before start_world_0) plus at the back
   global_shape_count = int(shape_start[0]) + int(shape_start[-1] - shape_start[-2])

   print("Shape counts per world:", world_shape_counts)
   print("Global shape count:", global_shape_count)

.. testoutput::

   world_count: 2
   Shape starts: [1, 3, 5, 6]
   Shape counts per world: [2, 2]
   Global shape count: 2


.. _Convenience methods:

Convenience Methods: ``add_world`` and ``replicate``
----------------------------------------------------

While :meth:`~newton.ModelBuilder.begin_world` and :meth:`~newton.ModelBuilder.end_world` give full control, Newton provides two convenience methods for the most common multi-world patterns:

**add_world**: adds a pre-built :class:`~newton.ModelBuilder` as a new world in a single call (combines ``begin_world`` / :meth:`~newton.ModelBuilder.add_builder` / ``end_world``):

.. testcode::

   import newton

   # Build a simple two-link arm
   arm = newton.ModelBuilder()
   link0 = arm.add_link(mass=1.0)
   j0 = arm.add_joint_fixed(parent=-1, child=link0)
   link1 = arm.add_link(mass=1.0)
   j1 = arm.add_joint_revolute(parent=link0, child=link1)
   arm.add_articulation(joints=[j0, j1])
   arm.add_shape_box(body=link0, hx=0.1, hy=0.1, hz=0.1)
   arm.add_shape_box(body=link1, hx=0.1, hy=0.1, hz=0.1)

   # Create a scene with two instances of the same arm
   scene = newton.ModelBuilder()
   scene.add_ground_plane()
   scene.add_world(arm)
   scene.add_world(arm)

   multi_arm_model = scene.finalize()
   print("world_count:", multi_arm_model.world_count)

.. testoutput::

   world_count: 2

**replicate**: creates ``N`` copies of a builder, each as its own world by default, with optional spatial offsets.

.. tip::
   Using physical ``spacing`` to separate replicated worlds moves bodies away from the origin,
   which can reduce numerical stability. For visual separation, prefer using viewer-level world
   offsets (e.g. ``viewer.set_world_offsets()``) while keeping ``spacing=(0, 0, 0)`` so that all
   worlds remain at the origin in the physics simulation.

Add global entities, such as the ground plane below, before calling :meth:`~newton.ModelBuilder.replicate`, and set
attribute values shared by all copies on the source builder (``arm``). Adding entities or accessing per-entity
attributes afterward converts each attribute it touches to a Python list, which slows down model building. Values that
differ between copies must still be set on ``scene`` after replication.

.. testcode::

   import newton

   arm = newton.ModelBuilder()
   link0 = arm.add_link(mass=1.0)
   j0 = arm.add_joint_fixed(parent=-1, child=link0)
   link1 = arm.add_link(mass=1.0)
   j1 = arm.add_joint_revolute(parent=link0, child=link1)
   arm.add_articulation(joints=[j0, j1])

   scene = newton.ModelBuilder()
   scene.add_ground_plane()
   scene.replicate(arm, copy_count=4, spacing=(2.0, 0.0, 0.0))

   replicated_model = scene.finalize()
   print("world_count:", replicated_model.world_count)
   print("body_count:", replicated_model.body_count)

.. testoutput::

   world_count: 4
   body_count: 8

.. important::
   Call :meth:`~newton.ModelBuilder.approximate_meshes` on the sub-builder
   **before** passing it to :meth:`~newton.ModelBuilder.replicate`.
   Replication copies mesh references across worlds, so approximating first
   simplifies each mesh once and shares the result across all worlds;
   approximating afterwards produces the same shared result but processes
   every replicated shape.

.. testcode::

   import newton

   arm = newton.ModelBuilder()
   link = arm.add_link(mass=1.0)
   mesh = newton.Mesh.create_box(0.5, 0.5, 0.5, compute_inertia=False)
   arm.add_shape_mesh(body=link, mesh=mesh)
   arm.approximate_meshes(method="convex_hull")

   scene = newton.ModelBuilder()
   scene.replicate(arm, copy_count=4)

   replicated_model = scene.finalize()
   print("world_count:", replicated_model.world_count)

.. testoutput::

   world_count: 4

To place many copies of a builder in one shared world, for example to build a pile of bodies
that collide with each other, pass ``separate_worlds=False``. The copies are added to the
current world context in a single batched pass, which is much faster than calling
:meth:`~newton.ModelBuilder.add_builder` once per copy. Open a world first, as below: outside a world
context the copies join the global world ``-1``, and not every solver supports dynamic bodies there.

.. testcode::

   import newton
   import warp as wp

   box = newton.ModelBuilder()
   body = box.add_body()
   box.add_shape_box(body, hx=0.5, hy=0.5, hz=0.5)

   scene = newton.ModelBuilder()
   scene.add_ground_plane()
   scene.begin_world()
   scene.replicate(
       box,
       copy_count=3,
       separate_worlds=False,
       xforms=[wp.transform((0.0, 0.0, 0.5 + 1.1 * i), wp.quat_identity()) for i in range(3)],
   )
   scene.end_world()

   pile_model = scene.finalize()
   print("world_count:", pile_model.world_count)
   print("body_world:", pile_model.body_world.numpy().tolist())

.. testoutput::

   world_count: 1
   body_world: [0, 0, 0]


.. _implicit-mpm-worlds:

Implicit MPM world isolation
----------------------------

.. experimental::

    Independent per-world Implicit MPM simulation and collider filtering may
    change without prior notice.

A multi-world :class:`~newton.solvers.SolverImplicitMPM` uses one shared FEM
topology by default, so world assignment alone does not isolate overlapping MPM
particles. Set :attr:`~newton.solvers.SolverImplicitMPM.Config.separate_worlds`
to create one FEM environment per world and isolate grid mass, momentum,
stress, and collider response.

Isolated MPM requires every particle to belong to a local world. World-local
colliders affect only that world, while global static colliders and global
colliders backed by kinematic bodies affect every world. In isolated mode,
global colliders backed by dynamic bodies are rejected.

See :class:`~newton.solvers.SolverImplicitMPM` for sparse-grid capacity and
CUDA graph-capture requirements. See
:meth:`~newton.solvers.SolverImplicitMPM.setup_collider` and
:meth:`~newton.solvers.SolverImplicitMPM.reset` for collider configuration and
selective reset behavior.

.. _Per-world reset masks:

Per-World Reset Masks
---------------------

The optional ``world_mask`` passed to :meth:`~newton.solvers.SolverBase.reset`
is a one-dimensional Warp boolean array on the solver device with shape
``(world_count + 1,)``. Entries ``[0, world_count)`` select local worlds, and
the final entry selects global entities whose world index is ``-1``. An
all-true mask therefore selects the same entities as ``None``. ``None`` remains
the full-reset form, however, so a solver may also clear bookkeeping or caches
that have no per-world ownership. Solvers that do not support global dynamic
objects accept the final entry as a no-op.

.. deprecated:: 1.5
   The legacy shape ``(world_count,)`` remains available during its
   deprecation period. It selects local worlds only and leaves global entities
   unselected.

.. _Per-world attributes:

Per-World Attributes
--------------------

Arrays with :attr:`Model.AttributeFrequency.WORLD <newton.Model.AttributeFrequency.WORLD>`
frequency, such as per-world custom attributes and solver observables, use the
same layout as reset masks: shape ``(world_count + 1,)``, with entries
``[0, world_count)`` for local worlds and the final entry for global world
``-1``. Global world ``-1`` is never an alias of world ``0``, so kernels can
index these arrays directly with an entity's world index: Warp wraps ``-1`` to
the final entry. Builder values use the same keys: values authored or imported
outside a world context belong to key ``-1``. Like the builder's gravity, the
global value is also the default of local worlds without their own value, unless
the attribute stores references; other unset entries hold the attribute default.
Merging a builder with :meth:`~newton.ModelBuilder.add_builder`,
:meth:`~newton.ModelBuilder.add_world`, or :meth:`~newton.ModelBuilder.replicate`
places all its entities in one world, so the source's explicit values must agree;
different values raise :class:`ValueError`. The destination entry takes the agreed
value, or else the attribute default. Consumers without global entities may ignore the final
entry; a single :class:`~newton.solvers.SolverMuJoCo` world reads world ``0``
options when that world owns bodies or flex particles and global options otherwise.

.. _Per-world gravity:

Per-World Gravity
-----------------

Each world can have its own gravity vector, which is useful for simulating different environments
(e.g., Earth gravity in one world, lunar gravity in another).
Per-world gravity can be configured at build time via the ``gravity`` argument of :meth:`~newton.ModelBuilder.begin_world`,
or modified at runtime via :meth:`~newton.Model.set_gravity`:

The builder's :attr:`~newton.ModelBuilder.gravity` is the default for new local worlds and the
dedicated gravity for global entities (world index ``-1``). The final element of
:attr:`~newton.Model.gravity` stores this global gravity, so the array has shape
``(world_count + 1,)`` and ``vec3`` elements. Global world ``-1`` is distinct from world
``0``, also in models built without :meth:`~newton.ModelBuilder.begin_world`, whose
entities all belong to the global world: change their gravity with ``world=-1`` or by
passing a single vector for every world.

.. testcode::

   import warp as wp
   import newton

   robot_builder = newton.ModelBuilder()
   robot_builder.add_body(mass=1.0)

   scene = newton.ModelBuilder()
   scene.add_world(robot_builder)
   scene.add_world(robot_builder)
   model = scene.finalize()

   # Set different gravity for each world
   model.set_gravity((0.0, 0.0, -9.81), world=0)  # Earth
   model.set_gravity((0.0, 0.0, -1.62), world=1)  # Moon
   model.set_gravity((0.0, 0.0, -3.71), world=-1)  # Global entities

   print("Gravity shape:", model.gravity.shape)

.. testoutput::

   Gravity shape: (3,)

A body's gravity can also be scaled on its own with :attr:`~newton.Model.body_gravity_scale`
(``gravity_scale`` in :meth:`~newton.ModelBuilder.add_body` and :meth:`~newton.ModelBuilder.add_link`).
The gravity force on body ``b`` is ``body_gravity_scale[b] * body_mass[b] * gravity[body_world[b]]``,
so a scale of ``0`` removes gravity from the body, for example from a robot arm whose drives should
not carry its weight. After changing scales in place, call
``solver.notify_model_changed(ModelFlags.MODEL_PROPERTIES)``, as after a gravity change.


.. _Body shape variants:

Per-World Body Shape Variants
-----------------------------

.. experimental::

   Body variants may change without a deprecation period.

A body can carry several alternative shape sets, such as the objects of an asset catalog, and
each world can select a different one at reset. Declare the variants with
:meth:`~newton.ModelBuilder.add_body_variants`, passing one single-body builder per variant, such
as an asset loaded with :meth:`~newton.ModelBuilder.add_usd`. The body gets one block of shape rows
per role: colliders, then other shapes such as visuals, then sites. Each block has as many rows as
the variant with the most shapes of that role, so a row is a collider, a visual, or a site for
every variant. At runtime, :meth:`~newton.Model.select_body_variants` copies each of the selected
variant's shapes into the next row of its role, in the variant's order, on the device and without
host synchronization. It empties the rows the variant does not use and sets the body's mass
properties to those of the body as built plus the variant. It returns the :class:`~newton.ModelFlags` to pass to solvers and viewers:

.. testcode::

   import warp as wp
   import newton

   cube = newton.ModelBuilder()
   cube.add_shape_box(cube.add_body(label="cube"), hx=0.1, hy=0.1, hz=0.1)
   ball = newton.ModelBuilder()
   ball.add_shape_sphere(ball.add_body(label="ball"), radius=0.1)

   env = newton.ModelBuilder()
   body = env.add_body(label="object")
   env.add_body_variants(body, [cube, ball])

   scene = newton.ModelBuilder()
   scene.replicate(env, copy_count=2)
   model = scene.finalize()

   # World 1 switches to the ball; world 0 keeps the cube.
   flags = model.select_body_variants(wp.array([0, 1], dtype=wp.int32, device=model.device))
   # solver.notify_model_changed(flags)
   # viewer.notify_model_changed(flags)
   print(model.body_variant_labels(0), model.body_variant.numpy())

.. testoutput::

   ['cube', 'ball'] [0 1]

Variant ids are positions in the list passed to :meth:`~newton.ModelBuilder.add_body_variants`;
they are the same in every world. Bodies copied with :meth:`~newton.ModelBuilder.add_builder` or
:meth:`~newton.ModelBuilder.replicate` share their variants, which :meth:`~newton.ModelBuilder.finalize`
stores once: each variant shape is stored a single time, and each world only adds its rows, so
model memory grows with the catalog size plus the rows of all worlds, not with their product.

A row takes everything authored on the variant shape it holds: geometry, the collision data derived
from it, flags, color, opacity, materials, and model-assigned shape custom attributes. Apply domain
randomization after selecting. A row keeps its label, world, collision group, friction mode, and
filter pairs, so the i-th colliders of all variants must share a collision group and a
:attr:`~newton.ModelBuilder.ShapeConfig.friction_mode`. Empty rows have
their collision and visibility flags cleared. Shapes added to the body directly stay in place for
every variant.

Collision detection, sensors, and viewers are sized at construction for every variant a body can
select. Current limitations:

- Contacts must come from :class:`~newton.CollisionPipeline` for models with variants:
  ``SolverMuJoCo`` requires ``use_mujoco_contacts=False``, ``SolverKamino`` requires
  ``use_collision_detector=False``, and ``SolverImplicitMPM`` is unsupported. ``SolverMuJoCo``
  compiles one geom layout for all worlds, so construct it before selecting different variants per
  world. It follows per-world ``solref``, ``solimp``, and friction after a selection, but
  ``condim`` and ``priority`` stay as compiled, all worlds use world 0's site sizes, spatial tendons
  cannot wrap around variant shapes, and MuJoCo's viewer does not follow selections.
- Variant shapes cannot be planes, heightfields, Gaussians, or hydroelastic shapes.
- :class:`~newton.sensors.SensorCamera` and :func:`~newton.intersect_ray` follow selections after
  the next :meth:`~newton.Model.bvh_refit_shapes`.
- ``ViewerGL``, ``ViewerViser``, and ``ViewerNull`` follow selections through
  :meth:`~newton.viewer.ViewerBase.notify_model_changed`; ``ViewerUSD``, ``ViewerRerun``,
  ``ViewerFile``, and ``ViewerRTX`` raise :class:`NotImplementedError` when notified of one.


.. _World-entity partitioning:

World-Entity GPU Thread Partitioning
------------------------------------

Another important use of world grouping is to facilitate partitioning of GPU thread grids according to both world indices and the number of entities per world, i.e. into 2D world-entity grids.

For example:

.. code-block:: python

   import warp as wp
   import newton

   @wp.kernel
   def world_body_2d_kernel(
       body_world_start: wp.array[wp.int32],
       body_qd: wp.array[wp.spatial_vectorf],
   ):
       world_id, body_world_id = wp.tid()
       world_start = body_world_start[world_id]
       num_bodies_in_world = body_world_start[world_id + 1] - world_start
       if body_world_id < num_bodies_in_world:
           global_body_id = world_start + body_world_id
           twist = body_qd[global_body_id]
           # ... perform computations on twist ...

   # Create model with multiple worlds
   builder = newton.ModelBuilder()
   # ... add entities to multiple worlds ...
   model = builder.finalize()

   # Define number of entities per world (e.g., bodies)
   body_world_start = model.body_world_start.numpy()
   num_bodies_per_world = [
       body_world_start[i + 1] - body_world_start[i]
       for i in range(model.world_count)
   ]

   # Launch kernel with 2D grid: (world_count, max_entities_per_world)
   state = model.state()
   wp.launch(
       world_body_2d_kernel,
       dim=(model.world_count, max(num_bodies_per_world)),
       inputs=[model.body_world_start, state.body_qd],
   )

This kernel thread partitioning allows each thread to uniquely identify both the world it is operating on (via ``world_id``) and the relative entity index w.r.t that world (via ``body_world_id``).
The world-relative index is useful in certain operations such as accessing the body-specific column of constraint Jacobian matrices in maximal-coordinate formulations, which are stored in contiguous blocks per world.
This relative index can then be mapped to the global entity index within the model by adding the corresponding starting index from the ``*_world_start`` arrays.

Note that in the simpler case of a homogeneous model consisting of identical worlds, the ``max(num_bodies_per_world)`` reduces to a constant value, and this effectively becomes a *batched* operation.
For the more general heterogeneous case, the kernel needs to account for the varying number of entities per world, and an important pattern arises w.r.t 2D thread indexing and memory allocations that applies to all per-entity and per-world arrays.

Essentially, ``sum(num_bodies_per_world)`` equals the total number of *world-local* bodies (i.e. ``body_world_start[-2] - body_world_start[0]``), which excludes any global entities (world index ``-1``).
Note that ``model.body_count`` may be larger than this sum when global bodies are present, since it includes both world-local and global entities (see :attr:`~newton.Model.body_world_start` for the explicit distinction).
The maximum ``max(num_bodies_per_world)`` determines the second dimension of the 2D thread grid used to launch the kernel.
However, since different worlds may have different numbers of bodies, some threads in the 2D grid will be inactive for worlds with fewer bodies than the maximum.
Therefore, kernels need to check whether the relative entity index is within bounds for the current world before performing any operations, as shown in the example above.

This pattern of computing ``sum`` and ``max`` of per-world entity counts provides a consistent way to handle memory allocations and thread grid dimensions for heterogeneous multi-world simulations in Newton.


See Also
--------

* :class:`~newton.ModelBuilder`
* :class:`~newton.Model`
* :meth:`~newton.ModelBuilder.begin_world`
* :meth:`~newton.ModelBuilder.end_world`
* :meth:`~newton.ModelBuilder.add_world`
* :meth:`~newton.ModelBuilder.replicate`
* :meth:`~newton.Model.set_gravity`
