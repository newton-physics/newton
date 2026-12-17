Speed up `SolverMuJoCo` construction for replicated worlds: the check that each body has a usable inertia decomposes every distinct inertia once and skips massless bodies. No migration is required.
