Add experimental `integration_scheme="cell"` to `SolverImplicitMPM.Config`
for Q1 velocity and P0 strain. Particle history, mass, momentum, and
contact velocities pass through the cell centers with trilinear weights.
Colored Gauss-Seidel updates particle contacts in parallel within each
of the eight strain colors, with mass split by interpolation weight.
Select it with `--integration-scheme cell` in any implicit MPM example.
The `mpm_pinch_carry` example uses cell integration by default.
