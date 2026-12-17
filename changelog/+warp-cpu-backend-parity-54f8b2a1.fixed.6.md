Fix `SolverKamino` graph captures that follow a capture that was never
launched, on CPU and in CUDA captures that Warp did not begin. They skipped
the reverse Cuthill-McKee reordering, so replays factorized with a
permutation that was never computed.
