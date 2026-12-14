.. SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
.. SPDX-License-Identifier: CC-BY-4.0

Implicit MPM sleeping
=====================

.. experimental::

    Particle sleeping, bounded working sets, and topology caching are
    opt-in runtime execution controls and may change without prior notice.

:class:`~newton.solvers.SolverImplicitMPM` can omit quiet material from the
grid while retaining full particle state on the GPU. Configure sleeping before
capture. The guarded runtime requires CUDA with Warp conditional-body
allocation support, standard PIC, a bounded rebuildable sparse grid, and
disabled gradients.

.. code-block:: python

    config = SolverImplicitMPM.Config(
        grid_type="sparse", max_active_cell_count=16384,
        reuse_grid_topology=True,
    )
    solver = SolverImplicitMPM(model, config)
    solver.set_particle_sleeping(
        velocity_threshold=0.01, sleep_time=0.5,
        collider_lookahead=0.1, stress_filter_time=0.1,
    )

Motion, applied forces, and swept collider bounds wake nearby patches.
Changing stress retains activity locally. A stationary support halo covers the
velocity basis's shared grid nodes. The device array
:attr:`~newton.solvers.SolverImplicitMPM.particle_activity` reports sleeping,
support, and awake particles.

Sleeping can suppress creep or alter contact forces. Compare against a fully
active reference with the same material, geometry, resolution, and timestep.

Bounded working sets and graph replay
-------------------------------------

After settling and classifying activity, call
:meth:`~newton.solvers.SolverImplicitMPM.set_particle_working_set` outside
capture to reserve a fixed-capacity PIC evaluation pool. It compacts awake
and support particles by original ID. A positive ``page_size`` groups
consecutive IDs so the page list can stay cached while individual lane
activity changes. Capacity must include padded lanes and be divisible by
the page size. Padded pages can cost more to evaluate than dense compaction.

Membership updates and grid topology checks run on the GPU during replay.
Capacity changes require releasing existing graphs, warming up the new layout,
and capturing again. The solver preserves particle state on overflow and
records a sticky fault in :attr:`~newton.solvers.SolverImplicitMPM.step_status`.
Call :meth:`~newton.solvers.SolverImplicitMPM.check_sparse_grid_rebuild_status`
before consuming a rollout or clearing its status with an explicit reset.
The check synchronizes. Increase insufficient capacities before resuming.

These controls are opt-in runtime settings without a USD representation.

Streaming a fixed particle pool
-------------------------------

For a standalone MPM scene that traverses a large terrain, author only the
particles in a moving window and its stationary ring.
:meth:`~newton.solvers.SolverImplicitMPM.set_particle_streaming` configures a
pool around one anchor body per world. The moving window retains overlapping
particle state. Slots in the leaving strip are reused on the entering edge
with fresh material state, so traveling back does not restore old tracks.

Configure streaming outside capture with a non-fixed grid, authored particles,
and a static surface mesh in world coordinates. Record the
:class:`~newton.solvers.ParticleStreaming` update and post-step operations
around the solver step. Check pool status before using the results. Pick the
ring width and grid capacities for the expected motion and interaction
distance, then compare forces against a full bed of the same resolution.

Keeping the sand a pool leaves
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Passing ``particle_cache`` to
:meth:`~newton.solvers.SolverImplicitMPM.set_particle_streaming` returns a
:class:`~newton.solvers.CachedParticleStreaming` pool. The ground is divided
into tiles of ``tile_size``. Tiles that leave the pool are saved to a
per-world store on the device, and are restored when a pool returns, so
tracks persist. Tiles that were never visited are generated from one tile
template that is settled once at configuration. The model must hold spare
particle slots beyond one pool, since saved and restored tiles differ in
their particle counts. Several anchors per world share the slots and the
store. Capacity overruns are reported by the pool's ``check_status()``.

The ``cache_property`` entry of ``particle_cache`` names the particle properties a saved tile
keeps besides the positions, for example ``["particle_qd", "particle_stress"]``.
A property that is left out takes no memory in the store, and returning sand
gets its default material state for that property. By default all are kept.

To draw or inspect the sand that a cached pool keeps but does not simulate,
read ``resting_particles(world)`` from the pool: the saved tiles and the
kinematic ring. It only changes when ``resting_revision`` advances.

The surface on which a pool places new sand is either ``surface_mesh``, one
mesh or one per world, or ``surface_shapes``, the collision shapes that form
it. Shapes that belong to worlds give each world its own surface, such as a
test bed per robot. A tile template with positive heights rests on the
surface; one with negative heights fills the layer below it.

In a coupled solver, pass the parent model as ``model`` and the MPM entry's
state as ``state``, and call the pool's ``update`` with the parent state that
holds the anchor poses.
