Add experimental large-world support to `SolverSteel`:

  - Add owned collision detection, internal substeps, frequency and damping controls, island sleeping, standalone D6 joints and runtime activation. Demonstrate `newton.solvers.experimental.slots` in `steel_cube_pile`.
  - Ignore nonpositive drive stiffness in Steel's sparse mass factorization. Set a positive stiffness on drives that should contribute to the factorization.
  - Fix `SolverSteel` with `use_parallel_streams=True` failing CUDA graph capture when some articulation-size groups factor their mass matrices in the tile instead of on their own stream.
