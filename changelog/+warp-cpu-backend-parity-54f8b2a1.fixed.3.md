Fix CPU graph captures of `SolverKamino` steps for models with joints, which
could skip the reverse Cuthill-McKee reordering and replay wrong results or
NaN: the solver read the reordering flags on the host before the captured
kernels had computed them.
