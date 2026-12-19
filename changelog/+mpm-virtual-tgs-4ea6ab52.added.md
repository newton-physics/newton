Add two experimental Gauss-Seidel methods for implicit MPM. Set
`SolverImplicitMPM.Config.solver="tgs"` to advance strain and momentum
incrementally on a fixed grid. Use `"igs"` (inertia-scaled Gauss-Seidel)
to solve one backward Euler step with a scaled momentum correction.
Both methods run exactly `max_iterations` sweeps after any optional linear
and Jacobi warm starts. They support P0 and P1d strain and subgrid contacts
with optional two-way rigid coupling.
