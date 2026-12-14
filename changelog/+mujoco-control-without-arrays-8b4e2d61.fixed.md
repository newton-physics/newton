Fix `SolverMuJoCo` raising an illegal memory access when a step gets a `Control` whose `joint_f` is `None`. Missing joint forces now count as zero.
