Run no rheology iterations in `SolverImplicitMPM` graph solves when
`Config.max_iterations` is 0, as eager solves do. The graph loop ran one
batch of iterations before checking its budget.
