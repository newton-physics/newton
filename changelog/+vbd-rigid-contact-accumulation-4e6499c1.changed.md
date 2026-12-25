Speed up per-body rigid contact accumulation in `SolverVBD` by prefetching contact data and skipping atomic updates for lanes that contribute no force, torque, or Hessian.
