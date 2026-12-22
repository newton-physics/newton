Add experimental large-world support to `SolverSteel`:

  - Add owned collision detection, internal substeps, frequency and damping controls, island sleeping, standalone D6 joints and runtime activation. Demonstrate `newton.solvers.experimental.slots` in `steel_cube_pile`.
  - Add experimental `propagation_grouped_pairs` to solve all contacts of a body pair as one work item in large single CUDA worlds. It is off by default; `"compact"` and `"split"` ordering and `parallel_contact_rows` require it.
  - With `articulated_contact_response="propagation"`, solve worlds with at least 64 free bodies on a compact free-body path that applies per-body velocity limits to the propagated twists. Results in such worlds can differ slightly from earlier versions.
  - Ignore nonpositive drive stiffness in Steel's sparse mass factorization. Set a positive stiffness on drives that should contribute to the factorization.
  - Fix `SolverSteel` with `use_parallel_streams=True` failing CUDA graph capture when some articulation-size groups factor their mass matrices in the tile instead of on their own stream.
  - Fix Steel friction patches giving a slipped end's spring and warm start to the other anchor when only one spring survives a rebuild. Results with persistent friction patches, which are on by default, can differ slightly from earlier versions.
