Add `Control.body_f` for external rigid-body wrenches [N, N·m] in world frame about the center of mass. `Model.control()` allocates it, `Control.clear()` zeroes it, and all solvers apply it.
