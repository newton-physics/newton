Fix `SolverVBD` rod Dahl friction advancing its history on every restarted iteration of a coupled interval, which made the motion depend on the iteration count of `SolverCoupledProxy`.
