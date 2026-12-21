Add two experimental Gauss-Seidel methods for implicit MPM. Set
`SolverImplicitMPM.Config.solver="tgs"` to advance strain and momentum
incrementally on a fixed grid. Use `"igs"` (inertia-scaled Gauss-Seidel)
to solve one backward Euler step with a scaled momentum correction.
Both methods run exactly `max_iterations` sweeps after any optional linear
and Jacobi warm starts. They support P0, P1d and particle-based
strain, plus subgrid contacts with optional two-way rigid coupling. For
CUDA graph capture with particle strain, specify a per-cell limit such
as `strain_basis="pic8"`.
