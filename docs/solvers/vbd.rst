.. SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
.. SPDX-License-Identifier: CC-BY-4.0

.. currentmodule:: newton

VBD
===

:class:`~newton.solvers.SolverVBD` is a unified implicit solver based on
Vertex Block Descent (VBD): cloth, soft bodies, rigid bodies (joints,
contacts, rods), and their interactions are all solved in one VBD loop.
Rigid joints and body-body contacts use a compliant augmented-Lagrangian
(ALM) formulation.

.. experimental::

   :class:`~newton.solvers.SolverVBD` is experimental. Its public API,
   behavior, feature support, performance, and implementation may change
   without prior notice.

This page is the VBD backend guide: when to choose the solver, how to set it
up correctly, and where to find runnable examples. For symptom-driven
diagnosis and parameter tuning, see :ref:`Tuning VBD` and the
:ref:`Simulation Tuning` landing page.

When to Choose VBD
------------------

Start from the :ref:`Supported Features` matrix and the
:ref:`Joint feature support` tables in the :doc:`solver overview
</solvers/index>`. The underlying methods are described in the references
cited by :class:`~newton.solvers.SolverVBD`:

- Anka He Chen, Ziheng Liu, Yin Yang, and Cem Yuksel. 2024. Vertex Block
  Descent. *ACM Trans. Graph.* 43, 4. https://doi.org/10.1145/3658179
- Anka H. Chen, Jerry Hsu, Youssef Ayman, and Miles Macklin. 2026. Divide
  and Truncate: A Penetration and Inversion Free Framework for Coupled
  Multi-physics System. In *ACM SIGGRAPH 2026 Conference Papers*.
  https://doi.org/10.1145/3799902.3811143 (penetration-free truncation, DAT)
- Anka He Chen, Jerry Hsu, Ziheng Liu, Miles Macklin, Yin Yang, and Cem
  Yuksel. 2025. Offset Geometric Contact. *ACM Trans. Graph.* 44, 4.
  https://doi.org/10.1145/3731205 (feature regions of full-surface mesh
  contact, OGC)

API Explanations
----------------

Construction and Stepping
~~~~~~~~~~~~~~~~~~~~~~~~~

Colour the model before you finalize it. :meth:`~newton.ModelBuilder.color`
fills :attr:`~newton.Model.particle_color_groups` and
:attr:`~newton.Model.body_color_groups`; the solver raises at construction when
particles are present without particle colours, or when rigid bodies are
integrated by VBD without body colours. Pass ``include_bending=True`` when the
model has bending edges. Then build the collision pipeline, its contacts buffer
and the solver, in that order:

.. code-block:: python

   builder.color(include_bending=True)  # the model has bending edges
   model = builder.finalize()

   collision_pipeline = newton.CollisionPipeline(model)
   contacts = collision_pipeline.contacts()
   solver = newton.solvers.SolverVBD(model, iterations=10)

   state_in, state_out = model.state(), model.state()
   control = model.control()
   for _ in range(num_steps):
       collision_pipeline.collide(state_in, contacts)
       solver.step(state_in, state_out, control, contacts, dt)
       state_in, state_out = state_out, state_in

For rigid joints the solver captures the structural rest pose from
:attr:`~newton.Model.body_q` at construction, so the body transforms must match the joint
angles when the solver is built; ROD rest bend and twist come from
:attr:`~newton.Model.joint_rest_q`.

With a solver-owned pipeline, ``SolverVBD(model, collision_pipeline=...)``, the
solver allocates its own contacts buffer, seeds the pipeline's self-contact
configuration from the ``particle_self_contact_*`` arguments, runs rigid
detection itself on the schedule of ``collision_frequency_type``, and ``step``
takes ``contacts=None``. Rigid-soft DAT requires this form, and so does a
``RIGID`` slot on ``ITERATIONS``, which also needs contact matching in the
pipeline (:ref:`below <vbd-contact-matching>`). The self-contact slot works in both
forms; :ref:`vbd-jitter-pipeline` shows the arguments that put it on the
``ITERATIONS`` schedule.

.. _vbd-contact-matching:

**Contact matching between steps and between iterations.** Each detection
pass of the pipeline can label every body-body contact with the index of the
same contact in the previous pass. ``contact_matching="latest"`` writes the
labels and keeps the fresh geometry; ``"sticky"`` also replays the saved
contact points and normal (experimental); the default ``"disabled"`` writes no
labels (:ref:`Contact Matching`). The solver uses the labels in two places.
Between steps, ``rigid_contact_history=True`` snapshots the solved state of
every contact at the end of the step (multiplier and normal)
and restores it onto the matched contacts at the next step's contact refresh:
the normal multiplier along the new normal and, with ``"latest"`` matching,
the tangential multiplier projected onto the friction disk. Both matching modes
restore torsional and rolling multipliers, projected to the current contact
frame and torque limits. Unmatched contacts
start cold, and so does every contact when two detection passes run between
two steps. Between iterations, a ``RIGID`` slot on the ``ITERATIONS`` schedule
re-detects inside the iteration loop and replaces the contact set in the
middle of the solve; the solver snapshots the in-flight state before each pass
and restores it onto the new set in the same way, so the multipliers built up
in the earlier iterations survive the refresh. The first use is opt-in; the
second is not. The constructor therefore raises ``ValueError`` when the
``RIGID`` slot is on ``ITERATIONS`` and the pipeline has ``"disabled"``
matching, and also when ``rigid_contact_history=True`` meets an owned pipeline
without matching.

For CUDA graph capture keep the same order, pipeline, contacts, solver, all
before capture. Body-body contact state is pre-sized from the pipeline's
published rigid contact maximum and body-particle contact state from the
particle-shape pair count; both grow from :class:`~newton.Contacts` on the first step.
During capture that growth needs Warp's stream-ordered memory pool, otherwise
the solver raises and asks you to pre-size. ``rigid_contact_history=True``
needs its warm-start buffers allocated before capture, on every device:
construct the :class:`~newton.CollisionPipeline` before the solver, which
publishes :attr:`~newton.CollisionPipeline.rigid_contact_max`, or run one uncaptured step first.

Start at ``dt`` = 1/600 s with 10 iterations and adjust following
:ref:`vbd-rules-of-thumb`. The :ref:`Tuning VBD` parameter table lists the
constructor arguments that matter most for tuning, with their
effect and cost; the signature of :class:`~newton.solvers.SolverVBD` is the
complete list.

Model Inputs
~~~~~~~~~~~~

The solver reads three systems from the :class:`~newton.Model`:

- **Cloth**: particles with triangles and bending edges, from
  :meth:`~newton.ModelBuilder.add_cloth_mesh`,
  :meth:`~newton.ModelBuilder.add_cloth_grid`, or
  :meth:`~newton.ModelBuilder.add_triangle` and
  :meth:`~newton.ModelBuilder.add_edge`. Material: :attr:`tri_ke <newton.Model.tri_materials>`, :attr:`tri_ka <newton.Model.tri_materials>` and
  :attr:`tri_kd <newton.Model.tri_materials>` per triangle, :attr:`edge_ke <newton.Model.edge_bending_properties>` and :attr:`edge_kd <newton.Model.edge_bending_properties>` per edge, and
  :attr:`~newton.Model.particle_radius` per particle. ``validate_mesh=True`` runs the
  element-quality checker.
- **Soft bodies**: particles with tetrahedra, from
  :meth:`~newton.ModelBuilder.add_soft_mesh`,
  :meth:`~newton.ModelBuilder.add_soft_grid` or
  :meth:`~newton.ModelBuilder.add_tetrahedron`. Material: :attr:`k_mu <newton.Model.tet_materials>`,
  :attr:`k_lambda <newton.Model.tet_materials>` and :attr:`k_damp <newton.Model.tet_materials>` per tetrahedron. The surface triangles take part
  in self-contact and rigid-soft contact.
- **Rigid bodies**: :meth:`~newton.ModelBuilder.add_body` with shapes, and
  joints of type BALL, FIXED, FREE, REVOLUTE, PRISMATIC, D6 and ROD
  (:meth:`~newton.ModelBuilder.add_joint_rod` for cables). DISTANCE joints are
  not supported. Shape materials :attr:`~newton.ModelBuilder.ShapeConfig.ke`, :attr:`~newton.ModelBuilder.ShapeConfig.kd`, :attr:`~newton.ModelBuilder.ShapeConfig.mu` and :attr:`~newton.ModelBuilder.ShapeConfig.margin` come
  from :class:`~newton.ModelBuilder.ShapeConfig`. Drives and limits read
  :attr:`~newton.Model.joint_target_ke`, :attr:`~newton.Model.joint_target_kd`, :attr:`~newton.Model.joint_limit_lower`,
  :attr:`~newton.Model.joint_limit_upper`, :attr:`~newton.Model.joint_limit_ke` and :attr:`~newton.Model.joint_limit_kd`.

Springs (:meth:`~newton.ModelBuilder.add_spring`) and particle-body
attachments (:meth:`~newton.ModelBuilder.add_attachment_particle_body`) connect
the systems. The contact material between particles and shapes mixes
:attr:`~newton.Model.soft_contact_ke`, :attr:`~newton.Model.soft_contact_kd` and :attr:`~newton.Model.soft_contact_mu` on the Model
with the shape values (:ref:`vbd-energy-terms`). The Model Parameters table of
:ref:`Tuning VBD` gives the effect and typical values of each of these.

Rigid constraint rows use the compliant ALM formulation: the authored
stiffness is the physical stiffness of the row and the solver picks the
metric :math:`\rho` itself (:ref:`vbd-rigid-joints`).

.. _vbd-cable-relaxation:

Cable relaxation
^^^^^^^^^^^^^^^^

VBD rod joints support experimental relaxation in bending, twist and axial
stretch; shear retains its elastic response. At a fixed deformation the
resisting force or moment decays, and under a sustained load the cable creeps.
The authored row stiffness :math:`k` is the long-time stiffness. Each Maxwell
branch adds a transient stiffness :math:`k_b`, giving an instantaneous
stiffness of :math:`k + \sum_b k_b`. One branch with positive :math:`k`,
zero row damping and no Dahl hysteresis in that mode gives a standard linear
solid (SLS). At fixed deformation,
backward Euler multiplies each branch's stress by
:math:`\tau/(\tau + \Delta t)` per substep, so use a substep short compared
with the shortest relaxation time you want to resolve. Ordinary row damping
and Dahl hysteresis act independently.

Call :meth:`~newton.solvers.SolverVBD.register_custom_attributes` before
adding materials or importing USD. The experimental
:meth:`~newton.ModelBuilder.add_rod_material` method takes four VBD custom
attributes. Matching slots in ``vbd:rod_material_relaxation_time`` (seconds)
and ``vbd:rod_material_{bend,twist,stretch}_relaxation_ratio`` define up to
four branches. For each mode with positive equilibrium stiffness :math:`k`,
set the ratio to :math:`k_b / k`. Ratios can exceed one.
Changing :math:`k` scales the branch stiffness with it. For Prony coefficients
:math:`g_i` given as fractions of the instantaneous stiffness with
:math:`\sum_j g_j < 1`, use
:math:`g_i / (1 - \sum_j g_j)`.

A mode with zero equilibrium stiffness has no relaxation. A weak equilibrium
spring with a large ratio can approximate full relaxation over a short test,
but the spring still resists deformation after a long hold.

VBD requires equal X and Y bending stiffness and damping, including after edits to
``model.joint_target_ke`` and ``model.joint_target_kd``. The bending ratio scales
both transverse directions equally.

This material adds a bending branch with twice the equilibrium stiffness and
a relaxation time of 0.5 s:

.. code-block:: python

   import warp as wp

   import newton

   builder = newton.ModelBuilder()
   newton.solvers.SolverVBD.register_custom_attributes(builder)
   material = builder.add_rod_material(
       label="cable",
       custom_attributes={
           "vbd:rod_material_relaxation_time": (0.5, 0.0, 0.0, 0.0),
           "vbd:rod_material_bend_relaxation_ratio": (2.0, 0.0, 0.0, 0.0),
       },
   )
   rod = newton.Rod.create_straight(
       start=wp.vec3(0.0, 0.0, 1.0),
       direction=wp.vec3(1.0, 0.0, 0.0),
       length=0.4,
       segment_count=20,
       radius=0.0032,
   )
   builder.add_rod(rod=rod, rod_material_id=material, stretch_stiffness=1.0e5, bend_stiffness=0.6)
   builder.color()
   model = builder.finalize()
   solver = newton.solvers.SolverVBD(model)
   state_in, state_out = model.state(), model.state()
   solver.step(state_in, state_out, None, None, 1.0 / 240.0)

The VBD arrays store one row per material. For example,
``model.vbd.rod_material_relaxation_time[material]`` holds its four time scales.
``model.joint_rod_material`` selects a material for each joint (-1 for none).
Joints that share a material keep independent histories.
:meth:`~newton.ModelBuilder.add_joint_rod` also accepts ``rod_material_id``.

:meth:`~newton.ModelBuilder.add_usd` reads the same settings from the material
bound with ``rel material:binding:physics = </CableMaterial>``, at USD default
time:

.. code-block:: usda

   def Material "CableMaterial" (
       prepend apiSchemas = ["PhysicsCurvesDeformableMaterialAPI", "NewtonVbdCurvesMaterialAPI"]
   )
   {
       uniform float4 newton:vbd:rod:relaxationTime = (0.5, 0, 0, 0)
       uniform float4 newton:vbd:rod:bendRelaxationRatio = (2, 0, 0, 0)
   }

Apply both material APIs. Use ``newton:vbd:rod:twistRelaxationRatio`` or
``newton:vbd:rod:stretchRelaxationRatio`` for twist or axial stretch.
With a ``newton-usd-schemas`` release that does not define these properties,
declare the relaxation properties as ``custom float4``. Author at least one
valid property to use registered defaults for omitted fields. With zero
defaults, all-zero coefficients stay in the cable metadata without creating a
material row. A welded cable uses the first curve's material in
sorted prim-path order. The importer warns if registered material attributes
differ across welded curves.

**Live edits and CUDA graphs.** After editing an enabled model, call
``solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES)``
outside CUDA graph capture. The flag covers shared relaxation coefficients
and joint bindings. Existing graphs replay with the updated coefficients.
Rebinding a joint preserves the history in the input State.
To enable relaxation that was inactive at solver construction,
create a new :class:`~newton.solvers.SolverVBD` and recapture graphs. If no joint
had an active relaxation branch at model finalization, also rebuild the model to
allocate State history. When relaxation is inactive at construction, VBD
carries any reserved history forward unchanged. To clear transient stress
after rebinding or rebuilding, call ``solver.reset_relaxation_history(state)``
before stepping. The equilibrium spring and rest shape are unchanged.
When replaying a standalone CUDA graph with an odd number
of substeps, use ``state_0.assign(state_1)`` instead of swapping the States after
the final substep so the next replay reads the current history.

**State history and restarts.**
A bound branch reserves the two experimental State attributes when it has a
positive relaxation time and a positive ratio on a mode with positive equilibrium stiffness.
``state.vbd.relaxation_history[joint][branch, component]`` (``wp.mat44d``) stores
the viscous deformation of each branch: components 0 to 3 hold bend x and y
[dimensionless], twist [rad] and axial extension [m].
``state.vbd.relaxation_twist_reference`` stores the previous principal twist angle
[rad] of each joint. Both fields default to zero. Register VBD on the builder
that imports the file to ignore file-authored history. For active relaxation,
seed individual joints on the corresponding ``model.vbd`` arrays after
finalization and before creating States. Finalization
rejects per-joint builder values, including rows from merged builders.
With the default history and bending relaxation,
a curved rod built with ``rest_straight=True`` starts with loaded
transient bend springs. For a cable already relaxed in a deformed pose, set
the pose and call ``solver.reset_relaxation_history(state, world_mask=mask)`` before
stepping. In standalone VBD, restore history with ``state.assign(source)`` only
when both States have the same array layout. Restore after any
:meth:`~newton.solvers.SolverVBD.reset` and before the first step of a rebuilt solver.
A new solver starts with fresh constraint multipliers and Dahl history, which can
change the subsequent trajectory. To track twist across :math:`\pm\pi`, keep
each joint's twist change safely below half a turn between sampled poses and
within each step. Near half a turn, float32 rounding can reverse the inferred
direction. The equilibrium twist spring uses the principal angle.

**Precision.** History uses float64 to retain small changes under preload.
The body solve uses float32. VBD rejects a relaxing mode if the reciprocal
of its instantaneous stiffness would be subnormal in float32, because CUDA
fast math can round it to zero. This check applies per joint. Several stiff
joints on one body or large rotations can still cause overflow. On CUDA,
high combined stiffness can suppress a correction even when the pose stays
finite.

Elastic and relaxing rods can lose precision at different stiffnesses. A
stiff bend on a light body with free twist can produce non-finite poses.
If shear stiffness greatly exceeds stretch stiffness, a rotated rod can
lose axial accuracy or diverge. A smaller timestep can help in these two
cases.

**Solver support.** Use :class:`~newton.solvers.SolverVBD` with the complete model
for shared rod materials. Partial views and views that disable bound joints are
unsupported. :class:`~newton.solvers.experimental.coupled.SolverCoupled`,
:class:`~newton.solvers.experimental.coupled.SolverCoupledProxy` and
:class:`~newton.solvers.experimental.coupled.SolverCoupledADMM` reject models
that define a shared rod material, even if no joint uses it.

See the :ref:`cable examples <vbd-cable-examples>` for runnable examples.

Scene-authored settings
^^^^^^^^^^^^^^^^^^^^^^^

Call :meth:`~newton.solvers.SolverVBD.register_custom_attributes` on the
:class:`~newton.ModelBuilder` before :meth:`~newton.ModelBuilder.add_usd` to read
the ``NewtonVbdSceneAPI`` settings and ``NewtonSceneAPI.newton:maxSolverIterations``
from a USD ``PhysicsScene``. They are stored in
``model.vbd`` and used as :class:`~newton.solvers.SolverVBD` defaults:

.. list-table::
   :header-rows: 1

   * - USD attribute
     - ``model.vbd`` attribute
     - Constructor argument
     - Default
   * - ``newton:maxSolverIterations``
     - ``max_solver_iterations``
     - ``iterations``
     - ``10`` (schema fallback ``-1``)
   * - ``newton:vbd:rigid:contactHistory``
     - ``rigid_contact_history``
     - ``rigid_contact_history``
     - ``False``
   * - ``newton:vbd:rigid:jointLinearStiffness``
     - ``rigid_joint_linear_ke``
     - ``rigid_joint_linear_ke``
     - ``1.0e5`` N/m
   * - ``newton:vbd:rigid:jointAngularStiffness``
     - ``rigid_joint_angular_ke``
     - ``rigid_joint_angular_ke``
     - ``1.0e5`` N·m/rad
   * - ``newton:vbd:rigid:jointLinearDamping``
     - ``rigid_joint_linear_kd``
     - ``rigid_joint_linear_kd``
     - ``0.0`` N·s/m
   * - ``newton:vbd:rigid:jointAngularDamping``
     - ``rigid_joint_angular_kd``
     - ``rigid_joint_angular_kd``
     - ``0.0`` N·m·s/rad

Precedence is explicit constructor argument, then ``model.vbd.*``, then the
built-in default. A scene ``newton:maxSolverIterations`` of ``-1`` uses the
default; ``0`` and values below ``-1`` raise ``ValueError``. Scene-authored
stiffness and damping must be finite and non-negative, otherwise the constructor
raises ``ValueError``. A scene-authored ``contactHistory`` is ignored when VBD
does not integrate rigid bodies (no bodies, or
``integrate_with_external_rigid_solver=True``). When VBD integrates bodies and
is given a collision pipeline, the pipeline needs ``contact_matching`` other
than ``"disabled"``; pass ``rigid_contact_history=False`` to override the scene
value.

VBD runs exactly this many iterations per step, so assets authored for
convergence-checked solvers (for example ``newton:maxSolverIterations = 100``)
cost proportionally more. Pass ``iterations=`` to override.

Coupling Modes
~~~~~~~~~~~~~~

Inside one solver no coupling setup is needed. Rigid blocks and particle
blocks are solved in the same iteration loop, rigid blocks first, and
rigid-soft contacts and springs connect them as ordinary energy terms, and
particle-body attachments as compliant augmented-Lagrangian rows
(:ref:`vbd-how-solved`). Cloth between the fingers of a VBD-integrated
gripper is the plain case.

With ``integrate_with_external_rigid_solver=True`` the rigid bodies belong to
another solver. SolverVBD then skips the rigid solve, reads the body poses the
external solver wrote into the output state, and applies rigid-soft contact to
the particles only (one-way coupling). Attachments are not supported in this
mode. For two-way coupling through proxies, including contact forces reported
back to the source body, see :doc:`Coupled Solvers </concepts/coupling>`.

Contact Handling
~~~~~~~~~~~~~~~~

The contact stack has three layers.

**Detection.** Self-contact pairs come from the triangle-mesh self-contact
detector: vertex-triangle and edge-edge candidates within
``particle_self_contact_margin + particle_self_contact_gap``, stored in fixed
buffers of ``particle_vertex_contact_buffer_size`` and
``particle_edge_contact_buffer_size`` entries, and filtered by topological
distance (``particle_topological_contact_filter_threshold``) and rest-shape
distance (``particle_rest_shape_contact_exclusion_radius``). It runs on the
schedule of the ``SOFT_SELF_CONTACT`` collision slot, by default before and
after the inertial step of every substep. Rigid-soft records (particles, and
with ``enable_rigid_soft_full_surface_contact`` also soft edges and faces) and
body-body records come from the :class:`~newton.CollisionPipeline`, which
detects out to its ``soft_contact_gap`` beyond :attr:`~newton.Model.particle_radius` plus the
shape :attr:`~newton.ModelBuilder.ShapeConfig.margin` and carries the shape thicknesses of body-body pairs. With a
solver-owned pipeline the rigid slot follows ``collision_frequency_type`` as
well.

**Forces.** Each contact kind has its own law with friction and damping;
self-contact, rigid-soft contact and body-body contact are given in
:ref:`vbd-energy-terms`. Full-surface mesh records normally produce force only
when they pass the feature-region test of Offset Geometric Contact
(``mesh_contact_valid``); recovery records and rows stored after an overflow
bypass the test, and every stored record is kept for truncation.

**Truncation.** Divide and Truncate keeps self-contact, and with
``rigid_soft_enable_dat`` also rigid-soft contact, free of new penetrations
between detections, through the planar and the radius truncation of
:ref:`vbd-dat`. The guarantee holds for pairs that were separated at
detection and found within the query radius; the rigid trajectory check is
sampled unless ``rigid_soft_dat_use_interval_arithmetic`` is on.

How to set the distances, and what they cost, is on the tuning page:
:ref:`vbd-contact-handling` and :ref:`vbd-margin-gap-guide`. The contact
methods are described in:

- Anka H. Chen, Jerry Hsu, Youssef Ayman, and Miles Macklin. 2026. Divide
  and Truncate: A Penetration and Inversion Free Framework for Coupled
  Multi-physics System. In *ACM SIGGRAPH 2026 Conference Papers*.
  https://doi.org/10.1145/3799902.3811143
- Anka He Chen, Jerry Hsu, Ziheng Liu, Miles Macklin, Yin Yang, and Cem
  Yuksel. 2025. Offset Geometric Contact. *ACM Trans. Graph.* 44, 4.
  https://doi.org/10.1145/3731205

Key Constructor Parameters
~~~~~~~~~~~~~~~~~~~~~~~~~~

The constructor has three groups. Common: ``iterations``, ``friction_epsilon``,
``dat_conservative_bound_relaxation``,
``integrate_with_external_rigid_solver``, and ``collision_pipeline`` with
``collision_frequency_type`` and ``collision_frequency``. ``particle_*``:
self-contact on or off, margin and gap, the candidate buffer sizes, the
topological and rest-shape filters, and the tile solve. ``rigid_*``: body-body
contact history,
the per-body contact list capacities, the rigid-soft barrier law and DAT, and
the structural joint stiffness and damping. Defaults and exact
semantics are in :class:`~newton.solvers.SolverVBD`; recommended values for
particle systems, and effects and symptoms for rigid bodies and cables, are
in the :ref:`Tuning VBD` parameter table.

.. _vbd-how-it-works:

How VBD Works
-------------

VBD (Vertex Block Descent) treats every time step as one minimization and
solves it one small block at a time. Two kinds of blocks exist. A **particle**
:math:`i` has 3 degrees of freedom, its position :math:`\mathbf{x}_i`, and a
mass :math:`m_i`. A **rigid body** :math:`b` has 6 degrees of freedom, its pose
made of a centre of mass :math:`\mathbf{c}_b` and a rotation
:math:`\mathbf{R}_b`, with a mass :math:`m_b` and an inertia tensor
:math:`\mathbf{I}_b`. The notation follows the VBD paper cited above:
:math:`h` is the time step and :math:`\mathbf{y}` the inertial prediction.
The kernels named on this page live in ``newton/_src/solvers/vbd/``
(``solver_vbd.py``, ``particle_vbd_kernels.py``, ``rigid_vbd_kernels.py``);
they are internal and can change without notice.

.. _vbd-step-objective:

Step objective
~~~~~~~~~~~~~~

Every time step is one minimization, solved one block at a time. With the
blocks and notation above, the step finds the positions and poses that
minimize

.. math::

   G = \sum_i \frac{m_i}{2h^2}\,\lVert \mathbf{x}_i - \mathbf{y}_i \rVert^2
     + \sum_b \left[ \frac{m_b}{2h^2}\,\lVert \mathbf{c}_b - \mathbf{c}_b^* \rVert^2
     + \frac{1}{2h^2}\,\boldsymbol{\theta}_b^{\mathsf T} \mathbf{I}_b\, \boldsymbol{\theta}_b \right]
     + \sum_e E_e .

The first sum is the particle inertia. Its target is the inertial prediction

.. math::

   \mathbf{y}_i = \mathbf{x}_i + h\left(\mathbf{v}_i + h\left(\mathbf{g} + \mathbf{f}^{\text{ext}}_i / m_i\right)\right),

computed by the ``forward_step`` kernel from the current velocity, gravity and
external forces. The second sum is the rigid inertia. Its target pose
:math:`(\mathbf{c}_b^*, \mathbf{R}_b^*)` comes from forward integration
(``forward_step_rigid_bodies``), and :math:`\boldsymbol{\theta}_b` is the
rotation vector from the current rotation to the target rotation
(``solve_rigid_body``). The last sum is every energy term in the scene:
membrane, bending and volumetric elasticity, self-contact and rigid-soft
contact with friction and damping, springs, and the compliant
augmented-Lagrangian rows of joints, body-body contacts and particle-body
attachments.

.. _vbd-how-solved:

How it is solved
~~~~~~~~~~~~~~~~

The solver never forms the full system. In each iteration it visits every block
once, with the neighbours frozen at their current values. For a block it
assembles the gradient :math:`\mathbf{g}_i` and the Hessian :math:`\mathbf{H}_i`
of the terms that touch the block, and moves the block by one Newton step:

.. math::

   \Delta \mathbf{x}_i = -\mathbf{H}_i^{-1}\,\mathbf{g}_i, \qquad
   \mathbf{H}_i = \frac{m_i}{h^2}\,\mathbf{1} + \sum_{e \ni i} \frac{\partial^2 E_e}{\partial \mathbf{x}_i^2}.

For a particle this is a 3x3 solve (``solve_elasticity``). For a body it is a
6x6 solve with the block Hessian
:math:`\operatorname{diag}(m_b/h^2\,\mathbf{1}_3,\ \mathbf{I}_b/h^2)` plus the
energy terms, factored once per visit (``solve_rigid_body``, ``ldlt6_solve``).
The energy blocks of :math:`\mathbf{H}_i` are the usual stabilised second
derivatives, not always the exact ones: the membrane block is projected to be
positive semi-definite, the bending block keeps only the Gauss-Newton term
:math:`k\,\nabla\theta\,\nabla\theta^{\mathsf T}`, and the friction block
holds the contact normal fixed.
Blocks are grouped into colours so that no two blocks of one colour share a
mesh element: a triangle, a tetrahedron, a bending edge when
:meth:`~newton.ModelBuilder.color` is called with ``include_bending=True``, or
a joint for bodies. Contact pairs are not part of the colouring, so two blocks
of one colour can be in contact; they then update in Jacobi fashion. The
update is Gauss-Seidel across colours and Jacobi inside a colour. Rigid blocks
are solved before particle blocks in every iteration.

The particle iteration normally starts at the inertial target
:math:`\mathbf{y} = \mathbf{x} + h\,\mathbf{v} + h^2\,\mathbf{a}`, where
:math:`\mathbf{a}` is gravity plus the external force divided by the mass.
For a particle resting on an incline this guess penetrates the surface.
At low iteration counts, correcting the penetration against friction can
distort the steady sliding speed.

With ``particle_contact_initialization=True``, the solver predicts an
initial displacement from current self-contact pairs and contacts with
static and kinematic shapes. With ``integrate_with_external_rigid_solver=True``,
the predictor also uses the motion of dynamic bodies prescribed by the
input and output poses. Each row uses its signed gap, contact normal,
inverse masses, local stiffness and the regularized Coulomb friction law.
For kinematic particles, the gap already accounts for the target positions.
The predictor uses their tangential travel during the step to compute slip
and keeps their inverse masses at zero.
For example, a single particle of mass :math:`m` with predicted normal
displacement :math:`u` toward a stationary plane (negative for approach)
and signed gap :math:`g` has an implicit normal correction of
:math:`\max(0, -(g+u)/(1 + m/(k h^2)))` for quadratic stiffness :math:`k`,
capped at :math:`\max(0, -u)` as described below.
For a barrier, the predictor uses the local gradient and curvature.
Self-contact rows distribute opposite impulses to the two features.

At a rigid support, tension in a draped sheet can balance an existing
compression. The predictor cannot see that tension. To avoid unloading
the contact prematurely, it limits the normal correction to
:math:`\max(0, -u)` in the surface frame. This can stop approach while
preserving separating motion. The friction limit uses the normal load
at the resulting gap. The full VBD solve determines how much compression
is released. With few iterations, load transmitted through the cloth can
still cause excess slip, especially at an edge. Cloth can also stay on
an opening gripper for longer than in a converged solve. In the Franka
cloth example with five iterations, one release took about 3 s instead of
about 0.6 s. Compare the slip and the release with a higher iteration count
when tuning a drape or grasp.

The predictor performs four relaxed Jacobi sweeps, or 32 with self-contact
to propagate support between layers. It stores 80 bytes for each
self-contact candidate slot and each soft-contact slot. With self-contact
this is about ten times the detector's candidate storage, for example
about 75 MB for a 65×65 grid with the default buffer sizes. The full VBD iterations handle elasticity,
springs, attachments, damping and two-way rigid dynamics. The inertial
target and objective are unchanged. No support estimate carries over
between steps. Without a contact or with zero iterations, particles start
at the inertial target. The usual DAT limits still apply.

For CUDA graphs, enable the option in the constructor or run an uncaptured
step after enabling it. If the contact buffers grow, run an uncaptured step
with the new capacity before capture. The solver raises ``RuntimeError`` if
it would need to allocate predictor storage during capture.

The extra sweeps can be costly for small scenes. In five-iteration cloth
benchmarks on an NVIDIA L40 with CUDA graphs, enabling the predictor
added about 12–15% to the step time of a sheet on the ground and about
22–29% with self-contact. Without graph capture, a 32×32 grid with
self-contact took about 29% longer. Measure with your own contact
workload before enabling the option.

The real call tree, with the control flow written out:

.. code-block:: text

   SolverVBD.step(state_in, state_out, control, contacts, dt)
     _initialize_rigid_bodies   -> forward_step_rigid_bodies   (predicted poses)
     _initialize_particles      -> forward_step                (inertial target y)
                                -> optional contact prediction, then DAT
     _initialize_particle_body_attachments -> step_particle_body_attachment_lambda_rho
                                (attachment rho from the endpoints' support; retained
                                 multipliers scaled by 0.999 by default)
     collision detection (default: self-contact before and after this initialization;
                          rigid contacts before it only, or before and after it with rigid-soft DAT)
     for iteration in range(iterations):
         if detection is due in this iteration (ITERATIONS schedule only):
             detect again, refresh the DAT reference
         _solve_rigid_body_iteration
             for colour in body colours:
                 accumulate attachments, body-particle contacts, body-body contacts
                 solve_rigid_body            (6x6 LDL^T per body)
             update dual variables of the joint and contact rows
         _solve_particle_iteration
             for colour in particle colours:
                 accumulate attachment, body-particle contact, spring and self-contact terms
                 solve_elasticity            (3x3 per particle: inertia + membrane + bending + volumetric)
                 DAT: planar truncation per pair, then the radius cap
         update_duals_particle_body_attachments   (dual step of the attachment rows,
                                                   after both primal blocks)
     _finalize_rigid_bodies     -> update_body_velocity
     _finalize_particles        -> update_velocity             v = (x_new - x_old) / dt

Two facts follow directly. Information moves about one ring of neighbours per
iteration: a block sees only the current values of its neighbours, so a change
reaches a neighbour in the same iteration when that neighbour's colour comes
later in the sweep, and in the next iteration otherwise. And an
unfinished solve is not discarded: whatever position the last iteration leaves
becomes the new velocity through :math:`\mathbf{v} = (\mathbf{x}_{\text{new}} -
\mathbf{x}_{\text{old}})/h`.

.. _vbd-rigid-joints:

Rigid bodies and joints
~~~~~~~~~~~~~~~~~~~~~~~

A rigid body :math:`b` is one block with 6 degrees of freedom: the position
:math:`\mathbf{c}_b` of its centre of mass and a rotation vector about it. With
the target pose :math:`(\mathbf{c}_b^*, \mathbf{R}_b^*)` from forward
integration and :math:`\boldsymbol{\theta}_b` the body-frame rotation vector
from the current rotation :math:`\mathbf{R}_b` to :math:`\mathbf{R}_b^*`, the
inertia term of the step objective contributes

.. math::

   \mathbf{f}^{\text{in}}_b = \frac{m_b}{h^2}\,(\mathbf{c}_b^* - \mathbf{c}_b),
   \qquad
   \boldsymbol{\tau}^{\text{in}}_b = \frac{1}{h^2}\,\mathbf{R}_b\,\mathbf{I}_b\,\boldsymbol{\theta}_b,
   \qquad
   \mathbf{H}^{\text{in}}_{ll} = \frac{m_b}{h^2}\,\mathbf{1},
   \qquad
   \mathbf{H}^{\text{in}}_{aa} = \frac{1}{h^2}\,\mathbf{R}_b\,\mathbf{I}_b\,\mathbf{R}_b^{\mathsf T}.

Every term that touches the body (joints, body-body contacts, rigid-soft
contacts, attachments, tendons) adds its force, its torque and the three
:math:`3 \times 3` blocks of the Hessian. The block then solves one
:math:`6 \times 6` system by :math:`LDL^{\mathsf T}` (``ldlt6_solve``) and
applies the increments (``solve_rigid_body``; the rotation increment acts in
world space and is applied as a normalised small-angle quaternion, which
approximates the exponential map):

.. math::

   \begin{bmatrix} \mathbf{H}_{ll} & \mathbf{H}_{al}^{\mathsf T} \\ \mathbf{H}_{al} & \mathbf{H}_{aa} \end{bmatrix}
   \begin{bmatrix} \Delta\mathbf{c} \\ \Delta\boldsymbol{\theta} \end{bmatrix}
   =
   \begin{bmatrix} \mathbf{f} \\ \boldsymbol{\tau} \end{bmatrix},
   \qquad
   \mathbf{c}_b \leftarrow \mathbf{c}_b + \Delta\mathbf{c},
   \qquad
   \mathbf{R}_b \leftarrow \Delta\mathbf{R}\,\mathbf{R}_b,
   \qquad
   \Delta\mathbf{R} = \operatorname{normalize}\big(\tfrac{1}{2}\Delta\boldsymbol{\theta},\ 1\big)
   \approx \exp(\Delta\boldsymbol{\theta}) .

Joints and body-body contacts are constraint rows between two bodies, handled
as compliant augmented-Lagrangian (ALM) rows. A row has a residual :math:`C`,
a material stiffness :math:`k`, an internal metric :math:`\rho` that the solver
sets when it initialises the row (once per step for joints, at every rigid
contact detection for body-body contacts), and a multiplier :math:`\lambda`.
With the deprecated ``rigid_avbd_alpha`` above zero the residual is stabilised
to :math:`C - \alpha C_0`. For contact normals, :math:`C_0` is the initial
compression, zero across a gap. The formulas below use the default of zero
stabilization. The force along the row and the dual update
after every iteration are

.. math::

   f = k_{\text{eff}}\,C + s\,\lambda,
   \qquad
   k_{\text{eff}} = \frac{k\,\rho}{k + \rho},
   \qquad
   s = \frac{k}{k + \rho},
   \qquad
   \lambda \leftarrow s\,(\lambda + \rho\,C),

and :math:`k_{\text{eff}}` enters the Hessian blocks through the row's
Jacobian. A bilateral row keeps the full force. A unilateral row keeps only
the admissible sign: for contact :math:`f_n = \max(f, 0)` and
:math:`\lambda_n \leftarrow \max(\,\cdot\,, 0)`. Joint multipliers persist
across steps, scaled by 0.999 per step by default.

*Joints* (``evaluate_joint_force_hessian``). The structural rows of a joint
between parent :math:`p` and child :math:`c` are the offset of the two joint
anchors and the rotation away from the rest relative orientation, each
projected onto the locked axes of the joint type
(``compute_kappa_and_jacobian``, ``build_joint_projectors``). D6 joints with
two or three angular axes are the exception: their angular rows use the
absolute joint coordinates of ``eval_fk`` in the joint-axis basis
(``compute_joint_kappa_and_jacobian``):

.. math::

   \mathbf{C}_{\text{lin}} = \mathbf{P}_{\text{lin}}\,(\mathbf{x}_c - \mathbf{x}_p),
   \qquad
   \mathbf{C}_{\text{ang}} = \mathbf{P}_{\text{ang}}\,\boldsymbol{\kappa}(\mathbf{R}_p, \mathbf{R}_c),
   \qquad
   \mathbf{P} = \mathbf{1} - \sum_{\text{free axes}} \mathbf{a}\,\mathbf{a}^{\mathsf T},

so BALL keeps the three linear rows; REVOLUTE the three linear rows and two
angular rows; PRISMATIC two linear rows and the three angular rows; FIXED all
six; D6 whatever its free axes leave; FREE adds no row. The material stiffness
is ``rigid_joint_linear_ke`` or ``rigid_joint_angular_ke``, and the metric is
:math:`\rho = \max(\text{support}, 9k)`, chosen so that :math:`k_{\text{eff}}
\ge 0.9\,k` in every local solve;
``rigid_joint_linear_kd`` and ``rigid_joint_angular_kd`` add absolute damping.
Drives are bilateral rows on the free axes of REVOLUTE, PRISMATIC and D6
joints, with the spring and the damper folded into one row:

.. math::

   K = k_t + \frac{d_t}{h},
   \qquad
   e = \frac{k_t\,(q - q^*) + d_t\,(\dot q - \dot q^*)}{K},
   \qquad
   f_d = K_{\text{eff}}\,e + s\,\lambda_d,

with :math:`k_t = \mathtt{joint\_target\_ke}`, :math:`d_t =
\mathtt{joint\_target\_kd}`, and :math:`K_{\text{eff}}, s` formed from
:math:`K` and the axis metric as above. Limits are unilateral rows at the
nearer bound with :attr:`~newton.Model.joint_limit_ke` and :attr:`~newton.Model.joint_limit_kd`; only forces into
the bound are kept, and the multiplier is projected onto its half-line. ROD joints use four rows,
stretch, shear, bend and twist, with :attr:`~newton.Model.joint_target_ke` and
:attr:`~newton.Model.joint_target_kd` as their stiffness and damping. DISTANCE joints are not
supported.

*Body-body contact* is the unilateral row of the same family: :math:`C` is the
penetration of the two effective surfaces, :math:`k` the pair average of the
shape stiffness, :math:`\rho_n` the pair's inverse Delassus support over
:math:`h^2`, :math:`f_n = \max(k_{\text{eff}}\,C + s\,\lambda_n,\ 0)`, and
friction is a Coulomb projection carrying :math:`\boldsymbol{\lambda}_t`. The
complete law, with the material mixing and the damping, is in
:ref:`vbd-energy-terms`.

.. _vbd-energy-terms:

The energy terms
~~~~~~~~~~~~~~~~

Each energy term depends on a few blocks and on model parameters:

.. list-table::
   :class: wrap-literals
   :header-rows: 1
   :widths: 22 22 28 28

   * - Energy term
     - Acts on
     - Model parameters
     - Kernel
   * - Membrane
     - the 3 particles of a triangle
     - :attr:`tri_ke <newton.Model.tri_materials>` (:math:`\mu`), :attr:`tri_ka <newton.Model.tri_materials>` (:math:`\lambda`), :attr:`tri_kd <newton.Model.tri_materials>`
     - ``evaluate_neo_hookean_membrane_force_hessian``
   * - Bending
     - the 4 particles of an interior edge
     - :attr:`edge_ke <newton.Model.edge_bending_properties>`, :attr:`edge_kd <newton.Model.edge_bending_properties>`
     - ``evaluate_dihedral_angle_based_bending_force_hessian``
   * - Volumetric
     - the 4 particles of a tetrahedron
     - :attr:`k_mu <newton.Model.tet_materials>`, :attr:`k_lambda <newton.Model.tet_materials>`, :attr:`k_damp <newton.Model.tet_materials>`
     - ``evaluate_volumetric_neo_hookean_force_and_hessian``
   * - Self-contact, with friction and damping
     - a vertex and a triangle, or two edges, of one particle system
     - :attr:`~newton.Model.soft_contact_ke`, :attr:`~newton.Model.soft_contact_kd`, :attr:`~newton.Model.soft_contact_mu`,
       ``particle_self_contact_margin``
     - ``evaluate_self_contact_force_norm``, ``compute_friction``, ``damp_collision``
   * - Rigid-soft contact, with friction and damping
     - a particle, or a point on a soft edge or face, and one shape
     - :attr:`~newton.Model.soft_contact_ke`, :attr:`~newton.Model.soft_contact_kd`, :attr:`~newton.Model.soft_contact_mu` averaged
       with the shape :attr:`~newton.ModelBuilder.ShapeConfig.ke`, :attr:`~newton.ModelBuilder.ShapeConfig.kd`, :attr:`~newton.ModelBuilder.ShapeConfig.mu`; :attr:`~newton.Model.particle_radius` and the shape
       :attr:`~newton.ModelBuilder.ShapeConfig.margin`
     - ``compute_projected_isotropic_friction``
   * - Body-body contact, with friction and damping
     - two shapes, on two rigid bodies or on a rigid body and a static shape
     - shape :attr:`~newton.ModelBuilder.ShapeConfig.ke`, :attr:`~newton.ModelBuilder.ShapeConfig.kd`, :attr:`~newton.ModelBuilder.ShapeConfig.mu`,
       :attr:`~newton.ModelBuilder.ShapeConfig.mu_torsional` and :attr:`~newton.ModelBuilder.ShapeConfig.mu_rolling`, combined over the pair; shape radius and
       :attr:`~newton.ModelBuilder.ShapeConfig.margin`
     - ``accumulate_body_body_contacts_per_body``, ``update_duals_body_body_contacts``
   * - Particle-body attachments
     - a particle and a point fixed on a body
     - attachment stiffness (finite: compliant; infinite: hard limit, damping
       ignored) and damping
     - compliant augmented-Lagrangian row:
       ``accumulate_body_particle_attachment_force_and_hessian`` (particle block),
       ``accumulate_body_particle_attachments_per_body`` (body block),
       ``update_duals_particle_body_attachments`` (dual step)
   * - Springs
     - two particles
     - spring stiffness and damping
     - ``accumulate_spring_force_and_hessian``
   * - Joints, drives and limits
     - one or two bodies
     - joint stiffness and damping
     - compliant augmented-Lagrangian rows, ``update_duals_joint``

**Elasticity** is three terms. The membrane term resists stretch and shear of a
triangle. With :math:`\mathbf{F}` the in-plane deformation gradient,
:math:`I_C = \lVert \mathbf{F} \rVert^2` and :math:`J_s` the area ratio, the
energy per unit rest area is the stable Neo-Hookean membrane energy

.. math::

   \psi_{\text{m}} = \frac{\mu}{2}\,(I_C - 2) + \frac{\lambda_{\text{NH}}}{2}\,(J_s - \alpha)^2,
   \qquad \alpha = 1 + \frac{\mu}{\lambda_{\text{NH}}},

with :math:`\mu = \mathtt{tri\_ke}` and :math:`\lambda_{\text{NH}} =
\mathtt{tri\_ka} + \mathtt{tri\_ke}`; the triangle energy is :math:`A_0\,\psi_{\text{m}}`.
:attr:`tri_kd <newton.Model.tri_materials>` damps the rate of the metric :math:`\mathbf{F}^{\mathsf T}\mathbf{F}`,
so rigid rotations are not damped. The bending term resists a change of the
dihedral angle :math:`\theta` across an interior edge of rest length
:math:`L_0`:

.. math::

   E_{\text{b}} = \tfrac{1}{2}\,\mathtt{edge\_ke}\;L_0\,(\theta - \theta_0)^2,

and :attr:`edge_kd <newton.Model.edge_bending_properties>` damps the angle rate with the force
:math:`\mathbf{f}_d = -\mathtt{edge\_kd}\,L_0\,\dot\theta\,\partial\theta/\partial\mathbf{x}`,
where :math:`\dot\theta` is the change of :math:`\theta` over the step divided
by :math:`h`. The volumetric term is the stable
Neo-Hookean energy of a tetrahedron of rest volume :math:`V_0`,

.. math::

   \psi_{\text{v}} = \frac{\mu}{2}\,(I_C - 3) + \frac{\lambda_{\text{NH}}}{2}\,(J - \alpha)^2,
   \qquad J = \det \mathbf{F},

with :math:`\mu = \mathtt{k\_mu}`, :math:`\lambda_{\text{NH}} = \mathtt{k\_lambda} +
\mathtt{k\_mu}`, the same :math:`\alpha`, energy :math:`V_0\,\psi_{\text{v}}`,
and :attr:`k_damp <newton.Model.tet_materials>` damping the rate of the metric :math:`\mathbf{F}^{\mathsf T}\mathbf{F}`
like :attr:`tri_kd <newton.Model.tri_materials>`. In both Neo-Hookean terms the user values are
Lamé parameters; the kernels convert them to the Neo-Hookean parameters, which
is why :math:`\lambda_{\text{NH}}` carries the extra :math:`\mu`.

**Contact** is three different terms, one per contact kind: each kind has its
own distance, its own stiffness and its own law. For self-contact and
rigid-soft contact, the friction smoothing length is
:math:`\epsilon_u = \mathtt{friction\_epsilon}\, h`; compliant-ALM body-body
friction is a Coulomb projection and does not use it.

*Self-contact* acts between a vertex and a triangle, or between two edges, of
one particle system (``accumulate_self_contact_force_and_hessian``). The
distance :math:`d` is the closest-point distance of the pair, the interaction
distance is :math:`r = \mathtt{particle\_self\_contact\_margin}` and the
stiffness is :math:`k = \mathtt{soft\_contact\_ke}`. The energy
(``evaluate_self_contact_force_norm``) is a quadratic penalty that turns into
a logarithmic barrier at half the interaction distance:

.. math::

   E_{\text{sc}}(d) =
   \begin{cases}
   \tfrac{k}{2}\,(r - d)^2 & \tfrac{r}{2} \le d < r,\\[3pt]
   -k\,(\tfrac{r}{2})^2 \ln d + \text{const} & d_{\min} < d < \tfrac{r}{2},\\[3pt]
   \text{second-order expansion of the barrier at } d_{\min} & d \le d_{\min},
   \end{cases}
   \qquad d_{\min} = \min(10\,\mu\text{m},\ \tfrac{r}{4}).

The gradient in the barrier region is :math:`-k\,(r/2)^2/d`, so the force
grows like :math:`1/d` as the gap closes; below :math:`d_{\min}` it continues
linearly, so the force stays finite. A pair whose closest points coincide
(:math:`d = 0`) is skipped. The pair force is distributed to the
four vertices by the barycentric weights of the two closest points. Friction
follows the IPC form (``compute_friction``). With :math:`f_n = -\partial
E_{\text{sc}}/\partial d` the normal force, :math:`\mathbf{u}` the tangential
relative displacement of the two closest points over the step and
:math:`\mathbf{T}` the tangent basis,

.. math::

   \mathbf{f}_{\text{fr}} = -\mu\, f_n\, \mathbf{T}\,
   \frac{f_1(\lVert\mathbf{u}\rVert)}{\lVert\mathbf{u}\rVert}\,\mathbf{u},
   \qquad
   f_1(x) = \begin{cases} 2x/\epsilon_u - x^2/\epsilon_u^2 & x < \epsilon_u,\\
   1 & x \ge \epsilon_u, \end{cases}

with :math:`\mu = \mathtt{soft\_contact\_mu}`. Unlike IPC, the contact normal
is held constant inside the block solve; the kernel notes that this improves
stability. Damping (``damp_collision``) acts on the gap rate :math:`\dot d =
(d - d_{\text{prev}})/h`, the change of the contact distance over the substep;
:math:`d_{\text{prev}}` is the distance at the substep-start positions from its own
closest point, so a rigid motion of the pair gives :math:`\dot d = 0`. The force is
:math:`\mathbf{f}_d = -\mathtt{soft\_contact\_kd}\;\dot d\,\mathbf{n}` with the
Hessian :math:`(\mathtt{soft\_contact\_kd}/h)\,\mathbf{n}\mathbf{n}^T`. Damping
acts only while the gap closes (:math:`\dot d < -10^{-6}` m/s).

*Rigid-soft contact* acts between a soft contact point and one shape of a
rigid or static body. The point is a particle, or, with full-surface mesh
contact (``enable_rigid_soft_full_surface_contact``), a barycentric point on a
soft edge or face; the records come from the collision pipeline. The
distance is :math:`d = \mathbf{n}\cdot(\mathbf{x} - \mathbf{b})`, with
:math:`\mathbf{b}` the shape's contact point carried along with its body and
:math:`\mathbf{n}` the stored contact normal. The interaction distance is
:math:`r = \mathtt{particle\_radius}` plus the shape :attr:`~newton.ModelBuilder.ShapeConfig.margin`; an edge or
face point uses the largest radius among its corners. The material is mixed
per contact from the two sides (``init_body_particle_contacts``):
:math:`k = \tfrac{1}{2}(\mathtt{soft\_contact\_ke} + \mathtt{ke}_{\text{shape}})`,
:math:`k_d = \tfrac{1}{2}(\mathtt{soft\_contact\_kd} + \mathtt{kd}_{\text{shape}})`
and :math:`\mu = \sqrt{\mathtt{soft\_contact\_mu}\;\mathtt{mu}_{\text{shape}}}`.
The normal law is the plain
quadratic penalty :math:`E = \tfrac{k}{2}(r - d)^2` for :math:`d < r`;
``rigid_soft_contact_use_log_barrier=True`` switches it to the self-contact
barrier law. The normal damper acts on the compression gained after touch.
With current penetration :math:`C = r - d` and signed substep-start
penetration :math:`C_{\text{start}} = C + \mathbf{n}\cdot\Delta\mathbf{x}_{\text{rel}}`,
where :math:`\Delta\mathbf{x}_{\text{rel}}` is the point's displacement relative
to the shape over the substep, the damping stroke is

.. math::

   \Delta C_d = \max\!\big(C - \max(C_{\text{start}}, 0),\, 0\big).

The damping force is :math:`k_d\,(\Delta C_d/h)\,\mathbf{n}`. If the contact
starts separated, the stroke excludes the motion that closes the initial gap.
If the contact is already touching, the damper still uses the full closing
displacement. Self-contact damping continues to use the gap rate described above.

The friction force (``compute_projected_isotropic_friction``) is :math:`-\mu\, f_n\,
f_1(\lVert\mathbf{u}_t\rVert)\,\hat{\mathbf{u}}_t`, with :math:`\mathbf{u}_t`
the tangential slip of the point relative to the shape surface over the step.
The force is distributed to the particles by their barycentric weights, and
the equal and opposite force with its torque acts on the body
(``accumulate_body_particle_contacts_per_body``). With full-surface mesh
contact, every stored edge and face record is kept for DAT, but normally only
the records that pass the feature-region test of Offset Geometric Contact
produce force (``mesh_contact_valid``); penetration-recovery records and rows
stored after a buffer overflow bypass the test.

*Body-body contact* acts between two shapes, on two rigid bodies or on a
rigid body and a static shape. It is a constraint row of the rigid solve, not
a penalty energy. The gap is measured between the two effective surfaces:
with :math:`\mathbf{p}_0, \mathbf{p}_1` the support points carried along with
their bodies and :math:`t_0, t_1` the effective thicknesses (shape radius plus
:attr:`~newton.ModelBuilder.ShapeConfig.margin`, stored by the collision pipeline as ``rigid_contact_margin0`` and
``rigid_contact_margin1``), the penetration is

.. math::

   C = -\big(\mathbf{n}\cdot(\mathbf{p}_1 - \mathbf{p}_0) - t_0 - t_1\big).

The material is the pair average of the shape values:
:math:`k = \tfrac{1}{2}(\mathtt{ke}_0 + \mathtt{ke}_1)`,
:math:`k_d = \tfrac{1}{2}(\mathtt{kd}_0 + \mathtt{kd}_1)` and
:math:`\mu = \sqrt{\mathtt{mu}_0\,\mathtt{mu}_1}`. Without coupled damping,
the elastic normal force is

.. math::

   f_n = \max\!\big(k_{\text{eff}}\,C + s\,\lambda_n,\ 0\big),
   \qquad k_{\text{eff}} = \frac{k\,\rho_n}{k + \rho_n},
   \qquad s = \frac{k}{k + \rho_n},

where :math:`\lambda_n` is the multiplier of the row and :math:`\rho_n` is an
internal metric that the solver sets every step from the pair's inverse
Delassus support over :math:`h^2`: the two bodies in series, where each body's
approximate response includes the stiffness of its joints with the neighboring bodies held. A
joint's rows, drives and mimic couplings stiffen the contact only along the directions
and rotations they hold. A joint limit adds elastic stiffness along its coordinate when
the available limit multiplier is nonzero; this is a lagged estimate of support.
Structural joint damping is not counted.

A touching contact can also support a body against a load in the opposite
direction. Its stiffness acts in series with the response of the body behind it.
The estimate follows at most one further contact beyond that body. It excludes
contacts that push in the same direction and support due solely to leverage.

For a free body, this estimate requires a joint or a prescribed support in
the load path. For example, the floor can help a light sphere support a heavier
sphere above it. A retained load can extend the estimate by one contact, with
less weight when the indirect support is soft. A floating row of free bodies
keeps its inertial weights.

When a free body contacts a jointed body, its initial weight remains inertial.
For a retained load, cap the free body's weight at the geometric mean of
its inertial contact stiffness and its translational stiffness :math:`m/h^2`.
This limits the estimated support when a grasped body can rotate away from a
contact. These weights affect convergence at finite iteration counts. The
spring and closing damper still use the authored stiffness and damping.

At impact, an unjointed body can receive a higher normal weight when it
lands on several static or kinematic contacts with nearly parallel normals.
For contacts that approach together, closing travel must exceed the
initial gap or penetration. Active mesh-recovery rows are excluded.
The weight increases smoothly between one and two effective contacts.
The solver limits the rotational response of the combined load using
the spread of the contact points and the fraction of closing travel
after touch.
The floor is capped by the smaller of the spring and damping slopes.
For tilted impacts or moving supports, compare more solver iterations with smaller timesteps
that rebuild contacts at each substep. A small final iteration residual can
coexist with a missed impact. Check penetration and rebound as well as the
residual, especially when a thin body rotates appreciably during a step.

Without contact history, support can increase after any of the first three sweeps
if another sweep follows. The solver revisits a contact when a new load affects a
jointed endpoint or one of its supporting bodies. Earlier support is retained.
With contact history a retained multiplier acts through
the setup metric, so that estimate stands. For a row that retains a multiplier the
setup also counts an opposing contact that closes when the body travels
:math:`\lambda_n h^2 w` along the row's push, the distance that force would carry the
body alone in one step (:math:`w` is the body's inverse effective mass along the normal
at the contact). For a free body pushing against a jointed neighbor, the
neighbor's own stop must already be touching to count as support.
In-step collision refreshes reevaluate it using the state then available. Check convergence
at the intended iteration budget when a light supported body is driven into a heavier
load or loses support.
The user does not set :math:`\rho_n`. The force acts along :math:`\mathbf{n}`
at the support points with the matching
torques, and the row adds :math:`k_{\text{eff}}\,\mathbf{n}\mathbf{n}^{\mathsf T}`
to the body Hessians (``accumulate_body_body_contacts_per_body``). For a
contact between two dynamic bodies of the same color, the body solve doubles
every Hessian block of the contact (normal, damping and friction) and leaves
its forces unchanged, which bounds the two simultaneous corrections. For the uncoupled
row, each iteration advances the multiplier by the relaxed ascent
:math:`\lambda_n \leftarrow \max\big(s\,(\lambda_n + \rho_n C),\ 0\big)`
(``update_duals_body_body_contacts``). At
the fixed point :math:`\lambda_n = k\,C` and :math:`f_n = k\,C`: a converged
resting contact carries its load like a penalty of the material stiffness
:math:`k`, with the penetration :math:`f_n/k`, while each single iteration
uses the smaller :math:`k_{\text{eff}}`, which keeps the 6x6 systems well
conditioned.

For a verified thin-wall mesh recovery contact, VBD temporarily treats positive
normal stiffness as infinite. The hard constraint carries the load while
limiting outward correction per step. Its normal force comes from the hard
constraint solve, so the finite-stiffness relation :math:`f_n = k\,C` does
not apply during recovery. Hard recovery rows omit damping. The pair-averaged material stiffness applies again
when collision detection returns the ordinary SDF manifold.

Friction is a Coulomb bound, not a smooth law: the tangential
force :math:`\rho_t\,\mathbf{u}_t + \boldsymbol{\lambda}_t`, with
:math:`\mathbf{u}_t` the tangential offset between the two anchored surface
points and :math:`\rho_t` the tangent metric, a 2D response matrix in the
contact plane, is projected onto the disk
:math:`\lVert\mathbf{f}_t\rVert \le \mu f_n` in the inverse response metric,
and :math:`\boldsymbol{\lambda}_t` is advanced and projected onto the disk of
radius :math:`\mu f_n^+`, using the updated normal reaction in the same dual
step. Torsional and rolling friction are two further Coulomb bounds on the relative rotation of the two
bodies: the torque about the normal is clamped to
:math:`\mu_{\text{tor}} f_n` and the torque in the contact plane is projected
onto the disk of radius :math:`\mu_{\text{roll}} f_n`, with the pair's
:attr:`~newton.ModelBuilder.ShapeConfig.mu_torsional` and
:attr:`~newton.ModelBuilder.ShapeConfig.mu_rolling` [m], each the geometric
mean of the two shapes' values, so a zero on either shape removes that
resistance for the pair. Each bound only acts on contacts whose
:class:`~newton.ShapeFrictionMode` enables it.

When a jointed body grips a free body, the free body contributes no
structural stiffness to the pair's friction metric. For a fresh solve
with multiplier retention disabled, VBD instead combines the jointed
body's directional response at the anchor with the free body's response.
For example, a finger on a slider can resist slip across the slider
while moving freely along it. Solves that retain multipliers keep the
inertial tangent metric for this pair, as do contacts with coupling
proxies. The Coulomb limit is the same in both cases.

Normal damping resists only compression gained after contact:
with :math:`\Delta C` the step's increase of penetration along :math:`\mathbf{n}`,
the closing increment is :math:`\Delta C_+ = \max\!\big(\min(\Delta C,\, C),\ 0\big)`
where :math:`C` is the current geometric penetration. The damping reaction at the fixed point is :math:`f_d = (k_d / h)\,\Delta C_+`,
excluding travel across an initial gap. For finite normal stiffness, the
unilateral spring and closing damper are solved together in the normal ALM row
on the loading branch, with :math:`k + k_d / h` inside the ALM elimination.
If a collision refresh with positive stabilization delays the spring beyond
the start of damping, the solver evaluates the damper directly from the
geometric compression gained. The normal multiplier stores the elastic reaction,
while sliding, torsional and rolling friction are bounded by the total
compressive reaction, including the closing damper. At finite iterations, the
loading branch is selected by the eliminated auxiliary deformation, which need
not yet match the geometric penetration; the closing-only material law holds
at convergence.

For example, consider a fresh contact that starts across a gap with zero
normal bias and zero multiplier. For a trial penetration :math:`C > 0`, the
first trial normal update gives

.. math::

   f_n = \frac{\rho_n C}{1 + \rho_n/(k + k_d/h)}, \qquad
   \lambda_n^+ = \frac{k}{k + k_d/h}\,f_n.

Thus the stored elastic force can be smaller than the force available to
friction even on the first iteration. With positive stabilization, the
body solve, multiplier update and force readback use the same spring
offset as the contact opens. The offset is stored separately from the
tangential anchor so that roundoff in the anchor cannot switch the damping
branch.

If no body solve applied a normal contact row during an iteration, the solver
can defer an increase in its stored normal multiplier. Without contact history,
this check runs for the first three iterations. With history, it runs in every
iteration. The trial normal load bounds friction immediately, and the stored
multiplier can decrease in any iteration.

At low iteration counts, impacts between free bodies with contact history
can gain energy. Fast rotation can also carry a corner of a thin body
through a surface before collision detection updates the contact points.
Check landing and rebound at the intended timestep and iteration count.
If the contact points change rapidly, compare against shorter substeps
with fresh collision detection.

Fresh contacts start with zero multipliers. With ``rigid_contact_history=True``,
matched contacts can retain the previous step's multipliers. Reusing the same
contact records with ``set_rigid_history_update(False)`` retains multipliers even
when history is off.

For a coupled spring–damper row, the solver divides any retained normal
multiplier in excess of the spring force at the stabilized step-start
compression by :math:`1 + k_d/(h\,k)` before the solve.
At step start, contact setup bounds retained friction by the retained normal multiplier
before rescaling the damped seed. During an in-step refresh of a finite closing-damped row,
it uses the current total normal reaction.

**Particle-body attachments** are compliant augmented-Lagrangian rows of the
same form as the joint rows (:ref:`vbd-rigid-joints`). With :math:`C =
\mathbf{x} - \mathbf{a}` the offset of the particle from its anchor point fixed
on the body, the row applies :math:`k_{\text{eff}}\,C + s\,\lambda` to the
particle and the opposite force, with its torque, to the body;
:math:`k_{\text{eff}}` and :math:`s` follow from the authored stiffness
:math:`k` and the metric :math:`\rho` as above. The solver sets :math:`\rho`
once per step to the row's support, the endpoints' reduced inverse mass over
:math:`h^2` plus the particle's incident material Hessian, and at the same time
scales the retained multiplier by 0.999 by default
(``step_particle_body_attachment_lambda_rho``). The multiplier advances once
per iteration after both primal blocks, :math:`\lambda \leftarrow s\,(\lambda +
\rho\,C)` (``update_duals_particle_body_attachments``). Infinite stiffness is
the hard limit of the same row, :math:`k_{\text{eff}} = \rho` and :math:`s =
1`, and ignores the attachment damping; a finite stiffness keeps its spring
offset under load and adds the damping force :math:`k_d\,\dot C`. Springs
between two particles stay plain penalty energies
(``accumulate_spring_force_and_hessian``).

.. _vbd-dat:

Penetration-free truncation (DAT)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Self-contact and rigid-soft contact are penalty energies, so a large step
could jump through a surface between two detections. The Divide and Truncate
scheme (DAT) prevents that for every pair that detection found separated and
within the query radius. It works on the displacement each vertex has
accumulated since the last detection and has two distinct parts.

**Planar truncation** acts per detected vertex-triangle or edge-edge pair
(``apply_planar_truncation_parallel_by_collision``). At the detection-time
positions a certified separating plane is found and placed between the two
primitives; it splits the gap in proportion to how far each side wants to move
toward the other, and each side keeps at least 5 percent of the gap
(``place_dat_division_plane``). Each vertex of the pair receives a factor
:math:`t \le 1` so that its straight trajectory stays on its own side of the
plane, scaled by ``dat_conservative_bound_relaxation``; motion away from the
plane or along it passes untouched (``planar_truncation_t``). A vertex in
several pairs keeps the smallest factor. A pair whose primitives already
intersect at detection time has no strict separator and is left unconstrained
in that pass.

**Radius truncation** acts on every particle (``apply_truncation_ts``). After
the planar factor is applied, the length of the accumulated displacement is
capped at one half of ``dat_conservative_bound_relaxation`` times the query
radius, isotropically. Two primitives farther apart than the query radius at
detection therefore cannot meet before the next detection.

**Rigid-soft DAT** (``rigid_soft_enable_dat``, off by default) applies the
same two parts to contacts between soft geometry and shapes. One thread per
contact record builds the division plane from the detection-time
configuration and truncates both sides against it
(``apply_rigid_soft_truncation``). The soft vertices of the
record move on straight rays, as in self-contact. The vertices of the rigid
primitive move on curved trajectories because the body rotates, so their
crossing times are found by sampling and bisection, with an interval bound on
the signed-distance derivative for rows that start inside the plane's band;
``rigid_soft_dat_use_interval_arithmetic`` additionally certifies the sampled
prefix with interval arithmetic (experimental). Without it, a crossing that
happens and reverses between two sample points can be missed. Full-surface
mesh contacts from the default ``"bvh"`` mesh back-end name the exact rigid
triangle, edge or vertex through
:attr:`~newton.Contacts.soft_contact_rigid_indices`; analytic SDF contacts,
mesh contacts from the ``"sdf"`` mesh back-end
(``CollisionPipeline(rigid_soft_full_surface_mesh_backend="sdf")``), and
penetration-recovery contacts truncate only their stored rigid surface point.
The penetration-free guarantee of rigid-soft DAT therefore holds only for mesh
contacts from the ``"bvh"`` back-end. For analytic shapes and the ``"sdf"``
mesh back-end the truncation keeps the soft feature apart from that one point
and does not check the rest of the rigid surface, so new penetrations are not
ruled out.
Each body then scales its whole pose update, translation and rotation about
the centre of mass, by the smallest factor of its contacts
(``apply_body_truncation_ts``). The radius truncation caps the motion of every
point of the body, bounded by the translation plus the rotation angle times
the body's bounding radius, at one half of the relaxation factor times the
smallest rigid-soft query radius (pipeline gap plus soft feature radius plus
shape margin); that budget is fixed at construction. The pass runs after the
forward step and after every body colour of every iteration, and the particle
pass re-enforces the same planes after the particles move. Kinematic bodies
move outside the solver and are not truncated. A pair for which no separating
plane can be certified freezes. :ref:`vbd-contact-handling` describes the
parts for tuning and illustrates the planes.

The guarantee has a price: a vertex cannot move faster than about one motion
budget per detection cycle. The motion that the truncation removes is called
**DAT damping** here and in :ref:`Tuning VBD`. It is not related to any ``kd``
damping coefficient.

Examples
--------

:ref:`Empirical parameter combinations <vbd-empirical-table>` on the tuning
page lists one shipped example per scenario, from cloth drape to a gripper on
a soft pad, and says what each one demonstrates; copy the values from the
example file. For cables and rigid contacts, see the
:ref:`cable example table <vbd-cable-examples>` and the
:ref:`rigid-contact example table <vbd-rigid-contact-examples>`.

Runnable examples using :class:`~newton.solvers.SolverVBD` on GitHub:

- `Cloth examples <https://github.com/newton-physics/newton/tree/main/newton/examples/cloth>`_
- `Soft-body examples <https://github.com/newton-physics/newton/tree/main/newton/examples/softbody>`_
- `Cable examples <https://github.com/newton-physics/newton/tree/main/newton/examples/cable>`_
- `VBD-specific examples <https://github.com/newton-physics/newton/tree/main/newton/examples/vbd>`_
  (rigid and soft contacts, grippers, stiff materials)
- `Multiphysics examples <https://github.com/newton-physics/newton/tree/main/newton/examples/multiphysics>`_
  (coupling with MuJoCo, Kamino, XPBD, and MPM)
