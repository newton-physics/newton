.. SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
.. SPDX-License-Identifier: CC-BY-4.0

.. currentmodule:: newton

.. _Coupled Solvers:

Coupled Solvers
===============

.. experimental::

Newton's coupled-solver framework lets one simulation step be split across
multiple solver backends while those backends still exchange forces, poses, and
constraint information through a shared :class:`Model`. This is useful when a
scene combines material models or algorithms that are best handled by different
solvers: for example a MuJoCo, Kamino, or Steel rigid mechanism coupled to VBD
cloth, XPBD particles coupled to MPM material, or rigid bodies connected to
particles through an ADMM constraint.

The framework is exposed as an experimental namespace rather than as flat
symbols on :mod:`newton.solvers`. Import the coupled solver types directly from
that namespace:

.. code-block:: python

   from newton.solvers import SolverMuJoCo, SolverVBD
   from newton.solvers.experimental.coupled import (
       SolverCoupledADMM,
       SolverCoupled,
       SolverCoupledProxy,
   )

The main public types are:

- :class:`newton.solvers.experimental.coupled.ModelView`: a view-local overlay
  on a shared :class:`Model`.
- :class:`newton.solvers.experimental.coupled.CouplingInterface`: the hook
  protocol implemented by solvers that need custom coupled behavior.
- :class:`newton.solvers.experimental.coupled.SolverCoupled`: the shared base
  for partitioning models, distributing state, stepping entries, and
  reconciling results.
- :class:`newton.solvers.experimental.coupled.SolverCoupledProxy`: a lagged or
  staggered proxy coupling wrapper.
- :class:`newton.solvers.experimental.coupled.SolverCoupledADMM`: a fixed
  iteration ADMM coupling wrapper for model-derived joints, attachments, and
  contacts.

Shared Model, Entry Views, and Ownership
----------------------------------------

Coupled simulations start from a single :class:`Model`. Each sub-solver receives
a :class:`~newton.solvers.experimental.coupled.ModelView` rather than the raw
model. A view delegates reads to the parent model until the coupler or user
applies a view-local override. The important idea is that sub-solvers can see
the same model topology while owning only the bodies, particles, joints, or
shapes assigned to their entry.

A :class:`~newton.solvers.experimental.coupled.SolverCoupled.Entry` describes
one sub-solver:

.. code-block:: python

   entry = SolverCoupled.Entry(
       name="soft",
       solver=lambda view: SolverVBD(model=view, iterations=20),
       bodies=soft_body_ids,
       particles=cloth_particle_ids,
       shapes=cloth_shape_ids,
       substeps=2,
   )

The entry lists the objects the sub-solver owns. During construction,
``SolverCoupled`` creates a model view for every entry, deactivates non-owned
dynamic endpoints where appropriate, constructs the sub-solver by calling the
entry's ``solver(view)`` factory, and keeps per-entry input and output states.
Bind any extra solver constructor arguments in the factory itself. After a
top-level step, only owned outputs are reconciled back into the caller's shared
``state_out``. This prevents two sub-solvers from overwriting the same body or
particle unless an explicit coupling algorithm is responsible for arbitration.

The shared base also manages:

- per-entry substeps, so one solver can take smaller time intervals than
  another;
- copying public force input from ``State`` and ``Control`` into entry-local
  state;
- entry-local collision visibility and shape ownership;
- input-state notifications for solvers with private history buffers;
- fallback effective-mass estimates from public model mass and inertia arrays.

``ModelView`` applies view-local changes with copy-on-write semantics so the
coupler can hide, immobilize, or rescale endpoints without changing the parent
model. Parent-derived view masks are refreshed when relevant model-change
notifications arrive. Direct writes through returned Warp arrays are not
intercepted, so view-local edits should go through the coupled-solver API that
owns the view.

When an entry's selection forms closed topology, its view is compact: it holds
only the entry's rows, grouped by world, with local indices. Each world keeps
the rows the entry selects in that world, so worlds of one view may differ in
size. Solvers that require identical worlds, such as
:class:`~newton.solvers.SolverMuJoCo`, therefore need the same selection in
every world. When an entry owns a body but not the body's incoming
articulation joint from its parent body, the compact view gives the body a
FREE joint to the world, like :meth:`~newton.ModelBuilder.add_joint_free`, so
reduced-coordinate solvers move it as the root of its own articulation. A
hidden FREE joint to the world likewise becomes an identical synthesized FREE
joint. A hidden joint of any other type to the world, such as the fixed mount
of an arm, stays out of the view: the body keeps no incoming joint, and
``SolverCoupled`` logs a warning because no entry simulates that joint. Give
such a joint to the entry that owns its child body to keep the attachment.

Coupling Hooks
--------------

Some solvers keep important state outside the public :class:`State` arrays or
can report interface forces more accurately than a generic momentum fallback.
Those solvers implement
:class:`newton.solvers.experimental.coupled.CouplingInterface` hooks. The
hooks are ordinary methods with default mixin implementations. Solvers override
only the methods that need solver-specific behavior. A solver that cannot
support a hook raises :class:`NotImplementedError` from that hook instead of
silently using an invalid path.

The protocol currently covers these concepts:

- ``coupling_notify_input_state_update()`` tells a solver that public state
  arrays or force-input buffers were changed by the coupler. Its ``flags``
  argument uses :class:`newton.StateFlags`. VBD uses this to realign private
  previous-pose state after proxy synchronization or ADMM iteration restarts.
  MPM uses it to keep collider caches consistent.
- ``coupling_notify_iteration_restarts()`` tells a solver once after
  construction whether the coupler may restart a step's solve, so a solver that
  saves state for a restart can skip the save when none can follow.
- ``coupling_eval_gravity_acceleration()`` lets a solver report the body and
  particle acceleration that it applies internally for gravity-like forces.
  Proxy and ADMM couplers pass these acceleration arrays explicitly to rewind
  and harvest hooks so solvers that scale or compensate gravity can avoid
  double-applying it.
- ``coupling_rewind_proxy_body()`` and
  ``coupling_rewind_proxy_particle()`` let a
  destination solver prepare proxy velocities before a lagged proxy pass.
- ``coupling_harvest_proxy_wrenches()`` and
  ``coupling_harvest_proxy_particle_forces()`` let a destination solver
  report feedback forces from solver-native contact or transfer data.
- ``coupling_prepare_proxy_contacts()`` lets a destination solver filter or prepare
  proxy-local contacts before its step.
- ``coupling_eval_effective_mass()`` and
  ``coupling_eval_effective_mass_block()`` let a solver provide endpoint
  effective mass instead of using raw model mass and inertia.
- ``coupling_effective_mass_refresh_flags()`` names the
  :class:`~newton.ModelFlags` after which a solver's effective masses need
  refreshing. The default covers body, body inertial, joint DOF, armature and
  reference-pose updates, and a solver can return a narrower set. Proxy and
  ADMM couplers evaluate effective masses again after a notification that any
  entry names. The evaluation runs on the host, so issue those notifications
  outside graph capture.

Force injection itself is not a hook. Couplers write into public
``state.body_f``, ``state.particle_f``, and ``control.joint_f`` buffers, then
call the normal solver step. Likewise, virtual and proximal mass changes are
applied to a ``ModelView`` and refreshed through the usual
``notify_model_changed()`` path when a solver must rebuild private caches.

Proxy Coupling
--------------

Proxy coupling represents an endpoint owned by one solver as a proxy endpoint in
another solver. The source solver owns the real object. The destination solver
receives a proxy body or proxy particle with scaled virtual inertia, solves its
own local problem against that proxy, then returns feedback to the source on a
later pass or iteration.

This is a good match for coupling algorithms that are naturally one-way within a
substep but can converge through repeated lagged iterations. Examples include a
rigid body acting as a proxy collider inside a soft-body solve, XPBD particles
driving MPM transfer particles, or VBD reporting contact forces back to a rigid
source body.

A proxy pair is declared with
:class:`newton.solvers.experimental.coupled.SolverCoupledProxy.Proxy`:

.. code-block:: python

   solver = SolverCoupledProxy(
       model,
       entries=[rigid_entry, soft_entry],
       coupling=SolverCoupledProxy.Config(
           proxies=[
               SolverCoupledProxy.Proxy(
                   source="rigid",
                   destination="soft",
                   bodies=robot_body_ids,
                   proxy_bodies=robot_proxy_body_ids,
                   particles=(),
                   proxy_particles=(),
                   mass_scale=0.25,
                   mode="lagged",
                   proxy_relaxation=0.5,
               )
           ],
           iterations=4,
       ),
   )

``source`` and ``destination`` name entries. ``bodies`` and ``particles`` are
source endpoints. ``proxy_bodies`` and ``proxy_particles`` name the
corresponding destination endpoints. If a proxy list is ``None``, the source
indices are reused in the destination view. ``mass_scale`` scales proxy body
mass/inertia and proxy particle mass in that destination view. Proxy bodies
have a :attr:`~newton.Model.body_gravity_scale` of ``1`` in that view, since
the coupler removes the gravity the destination reports for them.
``proxy_relaxation`` blends harvested feedback with the previously lagged
feedback buffer after each destination solve. Values below ``1`` underrelax the
update, ``1`` keeps the harvested feedback unchanged, and values above ``1``
overrelax it.

Two proxy modes are available through the ``mode`` string:

- ``LAGGED`` synchronizes the source begin pose and end velocity into the
  destination proxy, rewinds destination proxy velocity by previously applied
  feedback, public force input, and gravity, then steps the destination. This is
  the most common mode for relaxed fixed-point coupling.
- ``STAGGERED`` synchronizes the source end pose and velocity into the
  destination and skips the generic lagged rewind. This is useful when the
  scheduling already gives the destination a current source state.

After the destination step, the coupler harvests feedback. If the destination
solver implements a body or particle harvest hook, that hook can report
contact-native forces or transfer impulses. Otherwise the shared fallback
estimates feedback from proxy momentum change. The fallback is convenient for
simple particle proxy cases, but contact-rich or solver-private interactions are
usually better served by a custom harvest hook.

For an impact, a single lagged pass can move the destination while the source
continues into contact. The larger overlap on the next step can cause a second
impulse and increase kinetic energy. To apply the latest feedback to the
source within the same step, enable source correction:

.. code-block:: python

   coupling = SolverCoupledProxy.Config(
       proxies=[SolverCoupledProxy.Proxy(source="particles", destination="box", particles=[0])],
       iterations=1,
       correct_source=True,
   )

With ``correct_source=True``, the coupler restores the source's step input
after the final pass and solves it again with the latest relaxed feedback.
The corrected state replaces the predictor. With ``iterations=N``, the source
runs N + 1 times and the destination runs N times over the same interval.
All mappings must use lagged particle proxies in the same direction. Body
and joint proxies do not support this option. The source
must support iteration restarts, including any solver-private history.
The destination keeps its last prediction, so this option does not guarantee
convergence or energy conservation for general interactions. The default
is ``False``, which leaves the final feedback for the next step.

If source correction raises, the coupler restores the incoming particle
feedback and keeps the proxy collision cadence at the failed step. Retrying
with identical inputs reuses that step's local detection if it completed,
so contact matching advances only once. Use a full reset before retrying with
changed inputs after a failure. A masked reset retains any completed detection
and invalidates matching history for the selected worlds on the next refresh.
Solvers with private history must support retries themselves. The coupler
cannot roll back arbitrary solver internals.

Proxy-local collision detection is optional. A proxy can provide a
``collision_pipeline`` factory that receives the destination ``ModelView``. If
the factory returns a pipeline, the coupler owns a persistent contact buffer and
refreshes it at ``collide_interval``; inner proxy iterations reuse that result.
Masked resets preserve both this cadence and cached contacts, and mark matching
history for entities selected by the mask, including global entities when the
final mask entry is set, for invalidation on the next refresh. If the factory
returns ``None`` or no factory is supplied, the destination solve uses contacts
passed to the outer ``step()`` call.

The generic proxy loop currently supports at most two solver entries. Within
that limit, body and particle mappings are grouped by ``(source,
destination)``. One source step and one destination step are performed for each
solver pair and proxy iteration, so a single proxy declaration can carry both
body and particle mappings around the same destination solve.

.. _ADMM coupling:

ADMM Coupling
-------------

ADMM coupling is the symmetric coupling path. Instead of placing a virtual proxy
inside another solver, it constructs interface rows between endpoints owned by
different entries. Each iteration restores entry states, applies a proximal
velocity target when configured, lets sub-solvers advance, solves local
interface rows, updates dual variables, and splats equal and opposite coupling
forces back to endpoint force buffers.

Compared with proxy coupling, ADMM is less invasive for sub-solvers: entries do
not need to represent proxy bodies or particles, filter proxy contacts, or
harvest proxy-native feedback. The tradeoff is that the coupler must implement
each supported interface row explicitly, so every cross-solver joint, attachment,
and contact type needs ADMM row support. Transient contacts and stiff
attachments also generally need several coupling iterations per step, while the
proxy path is often useful with a single lagged or staggered pass.

The implemented ADMM wrapper discovers constraint rows from the shared model and
enables contact rows through explicit
:class:`newton.solvers.experimental.coupled.SolverCoupledADMM.ContactPair`
objects. It does not currently accept arbitrary user-authored endpoint records
as public API. Supported row sources are:

- cross-solver model joints;
- model particle-body attachments;
- internally detected rigid-rigid, rigid-particle, and particle-particle
  contacts.

Cross-solver model joints are owned by the coupler only when the two connected
bodies belong to different entries and the joint itself is not owned by either
sub-solver. This avoids solving the same constraint twice. The current generic
ADMM path supports ``BALL``, ``FIXED``, and ``REVOLUTE`` joints. Ball joints
create translational anchor-coincidence rows. Fixed joints add angular rows.
Revolute joints preserve the hinge axis and can add a dry-friction row from
model joint friction. Prismatic, distance, and D6 joint rows are not yet part of
the experimental API.

Particle-body attachments cover interfaces that cannot be represented by a
model joint because one endpoint is a particle. The coupler reads the model
attachment rows described under :ref:`Particle-body attachments` and owns those
with finite stiffness whose body and particle endpoints belong to different entries; rows owned
entirely by one entry are left to that entry's solver. The coupler logs a warning
for finite attachments if that solver does not support attachments or if an endpoint is owned by no
entry. Hard attachments require model-owned rows with both endpoints in one VBD entry;
other arrangements raise an error. Rows authored under the legacy ``coupling:body_particle_attachment``
custom frequency are also consumed by ADMM, so importers that write those
attributes keep working; these legacy rows remain invisible to
:class:`~newton.solvers.SolverVBD`.

Contact coupling is enabled by adding one or more ``ContactPair`` values to
``SolverCoupledADMM.Config.contact_pairs``. A contact pair names two entries.
``SolverCoupledADMM.auto_detect_contact_pairs(entries)`` can build the complete
pair list for every distinct entry combination.

For enabled contact pairs, the coupler owns private detection data and builds
rows from solver ownership: particle-shape rows between particle entries and
shapes on bodies owned by other entries, rigid-rigid rows from cross-entry shape
pairs, and particle-particle rows from cross-entry particle sets through a
private hash-grid stream. Friction is read from model material properties such
as ``shape_material_mu`` and ``Model.particle_mu`` at row-fill time; it is not a
``ContactPair`` field. Contact rows use an isotropic Coulomb
maximum-dissipation projection. They do not solve cone complementarity directly.

ADMM contact buffers are fixed-capacity device arrays. Persistent contacts
warm-start local variables and dual variables by stable contact keys across
steps. The particle-particle stream is contacts-like and hash-grid based, but it
is internal to the ADMM coupler and should not be treated as a public contact
stream.

The main ADMM parameters are:

- ``iterations``: fixed iteration count, chosen to be graph-capture friendly;
- ``rho``: penalty weight for interface rows;
- ``gamma``: proximal inertia and velocity weight;
- ``baumgarte``: positional error stabilization for attachment/contact rows;
- stiffness and damping values for model-joint and particle-body attachment
  rows;
- rigid contact matching mode, thresholds, and warm-start force scale.

ADMM detects cross-entry contacts with its own collision pipeline. Set
``Config.contact_max_triangle_pairs`` to size its triangle-pair storage and
``Config.contact_reduction_hashtable_size_factor`` to scale its contact-reduction
hash table independently. Both default to ``None``, preserving the collision
pipeline defaults. When rigid contact matching is ``"latest"`` or ``"sticky"``,
an explicit ``Config.contact_max_triangle_pairs`` must be less than ``2**20``.
Leave it at ``None`` to use the collision pipeline's automatic capacity
estimate, which can exceed that value. Larger explicit capacities are allowed
with matching disabled. Increase the hash table size factor when contact
reduction needs more storage while retaining contact matching.

When ``gamma`` is positive, the coupler scales owned body and particle masses in
each entry ``ModelView``, asks sub-solvers to refresh model-derived caches, and
shifts entry input velocities toward the previous ADMM iterate. Endpoint
effective mass uses solver hooks when available and model fallbacks otherwise.
This keeps the implementation compatible with solvers that can provide an
articulated mass estimate, such as MuJoCo Warp and Steel, while still allowing
simpler solvers to participate.

Choosing Proxy or ADMM Coupling
-------------------------------

Use proxy coupling when one solver can reasonably treat the other solver's
endpoint as an obstacle, transfer participant, or virtual body over a substep.
Proxy coupling is often easier to tune for collider-style interactions and can
reuse destination solver contact machinery. It is also the path that currently
supports MPM transfer-active proxy particles and deformable collider particles.

Use ADMM coupling when the interface should be represented as a symmetric
constraint or frictional contact between entries. ADMM is better suited for
cross-solver joints, particle-body attachments, and contact rows that need equal
and opposite forces. It is more structured, but it also has more tuning
parameters and a narrower set of supported row types.

The two approaches share the same base concepts: model views, ownership,
entry-local state, force-buffer injection, input-state notifications, and
effective-mass hooks. A scene can often be formulated either way, but the
numerical behavior will differ. Proxy coupling behaves like a relaxed
fixed-point iteration over solver-specific dynamics. ADMM behaves like a fixed
iteration constrained optimization split over the entry solvers and interface
rows.

Solver-Specific Behavior
------------------------

Coupled solvers rely on solver-specific hooks only where generic public
model/state behavior is insufficient.

VBD uses proxy contact preparation, body-proxy harvesting, and input-state
notifications. The notification hook keeps private previous-body state aligned
when proxy poses are synchronized or ADMM iterations restart. The harvest path
reduces final rigid-rigid and body-particle contact forces onto proxy bodies
instead of relying on aggregate momentum differences. VBD also supports proxy
joints: :class:`~newton.solvers.experimental.coupled.SolverCoupledProxy` keeps
configured fixed, prismatic, or revolute joints (or their ``proxy_joints``
aliases) enabled in the destination view so their constraints continue to act
between proxy bodies. For one-DoF drives, the coupler remaps source targets to
destination-local indices and copies ``joint_target_q`` and ``joint_target_qd``
before each destination solve.

Implicit MPM supports proxy body and proxy particle rewind/harvest hooks.
Transfer-active proxy particles can participate in P2G/G2P momentum transfer
while being excluded from material volume, stress, strain, and constitutive
updates. Deformable collider particles registered through collider-particle ids
use collider impulse collection rather than material transfer. MPM integrates the
velocity of proxy bodies with a finite collider mass across its substeps, applying
gravity and the response to its own contact impulses, and the harvested wrench sums
the impulses of every substep. Deformable collider particles still report only the
impulses of the last substep.

XPBD understands proxy particles and proxy bodies in particle contact kernels.
Owned particles may collide with destination proxy particles, but proxy-proxy,
proxy-static, and proxy-particle versus proxy-body contacts are filtered so the
destination solve does not create feedback between two proxy endpoints or
against immovable particles.

MuJoCo provides GPU effective-mass hooks from MuJoCo Warp data so proxy virtual
inertia and ADMM endpoint weights can use articulated mass estimates rather than
raw body mass.

:class:`~newton.solvers.SolverSteel` can own rigid bodies and articulations as a
proxy source or an ADMM entry. It consumes coupling forces through
``state.body_f`` and reports articulated effective mass as the inverse of the
axis mean of the endpoint mobility ``J H^-1 J^T``, where ``H`` is the tree-only
joint-space mass matrix with armature at ``model.joint_q``; kinematic DOFs take
the large armature that Steel's solve gives them. The endpoint is a body-frame
offset from the body COM. The effective mass is evaluated on the host, so query
it outside graph capture. Steel names body, body inertial, joint and joint DOF
notifications in ``coupling_effective_mass_refresh_flags()``, so in a proxy or
ADMM coupler with a Steel entry issue those outside graph capture too. When the
coupler runs more than one iteration, Steel's next step after a coupler state
write saves the friction-patch history; after an iteration restart, it restores
the saved copy instead, so repeated solves of one step start from the same
history. Both run inside the step, so a graph captured from the coupled step
records them; a reset cancels both. Owning particles raises
:class:`NotImplementedError` when the coupled solver is constructed. Sleeping,
contact warm starting, contact compliance, contact torsion and
``deterministic=wp.DeterministicMode.RUN_TO_RUN`` raise it there too, and so
does ``update_mass_matrix_interval`` above 1 when the coupler runs more than
one iteration; a standalone Steel on a ``ModelView`` keeps these options. The
coupler routes contacts and sums coupling forces with atomics, so the contact
order that run-to-run mode relies on is not fixed inside it. Acting as a proxy
destination raises :class:`NotImplementedError` on the first coupled step.
Coupled use is validated with ``solve_mode="serial"`` and the
``"immediate"`` articulated contact response. Set ``model.rigid_contact_max`` to the capacity of
the coupled contact buffer before constructing the coupled solver, because Steel
sizes its contact scratch from the model.

Current Limitations
-------------------

The coupled-solver framework is useful today, but it is still experimental:

- Proxy stability is tuning-sensitive. Virtual inertia scale, contact
  stiffness, solver iterations, and lagged versus staggered scheduling strongly
  affect damping and convergence. A sub-stepped MPM destination with dynamic proxy
  bodies resolves contact within the step and needs ``iterations=2`` or more to
  avoid lagged oscillation; staggered proxies also need under-relaxed feedback,
  such as ``proxy_relaxation_mode="aitken"``, for their iterations to converge.
- Generic momentum harvesting is only a fallback. Solver-private contact modes
  should expose custom harvest hooks where possible.
- ADMM contact detection is internal and does not consume arbitrary caller
  :class:`Contacts` rows as a public interface stream.
- ADMM joint support is limited to ball, fixed, and revolute rows.
- Particle-particle ADMM contacts use a private stream, not a public contact API.
- Effective-mass weighting falls back to simple model mass/inertia where no
  custom hook is available.
- USD ownership, automatic coupled-solver construction, and high-level tuning
  guidance are not part of the experimental public API yet.
- Full-surface (edge/face) rigid-soft contacts are consumed by
  :class:`~newton.solvers.SolverVBD` only. The per-entry contact filter drops
  them for other sub-solvers while preserving particle contacts, and keeps them
  for VBD only when the entry owns every referenced corner. A record spanning
  two entries is dropped by both. Proxy particles do not support them at all.

Treat coupled solvers as an advanced feature for controlled experiments and
solver integration work. Prefer focused regression tests and explicit scene
tuning when using them in new examples.
