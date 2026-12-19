Cap grid-contact warm starts in `SolverImplicitMPM` for both ordinary
Gauss-Seidel and parallel contact solves. When the grid's inverse-mass
response increases, scale down the cached impulse used as the initial
guess so it produces at most the previous velocity change. Never amplify
the cached impulse. Particle-based contacts are unchanged. Recheck
contact forces and motion at your current `max_iterations` because a
different initial guess can change results at a finite iteration budget.
