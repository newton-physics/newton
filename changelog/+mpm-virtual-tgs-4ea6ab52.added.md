Add experimental virtual Gauss-Seidel sweeps for implicit MPM with P0 or
P1d strain and subgrid contacts, including two-way rigid coupling. Select
`SolverImplicitMPM.Config.solver="tgs"` or run
`python -m newton.examples mpm_twoway_coupling --solver tgs`.
Each backward Euler step runs exactly `max_iterations` virtual sweeps
after any optional linear and Jacobi warm starts.
