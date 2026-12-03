Add PADMM options to `SolverKamino` for redundant constraints, such as those of closed kinematic loops:

  - `dual_residual_mode="delassus"` measures the dual residual as the change of constraint-space velocity, which ignores impulse drift along the Delassus null space. It excludes the joint constraints dropped by `detect_redundant_kinematics`.
  - `detect_redundant_kinematics` drops numerically redundant kinematic joint constraints from the Delassus matrix using a diagonal shift before each solve, with every direct linear solver, below the relative pivot `redundant_kinematics_pivot_threshold`.
  - `redundant_kinematics_update` selects when the dropped joint constraints are detected: by default `"checked"` keeps them across steps and detects them again only in the worlds where they fail a check, `"once"` detects them at the default state of the model when creating the solver, and `"always"` at every step.
  - `unpenalized_bilateral_rows` removes the ALM penalty from the bilateral joint constraints, so that they are solved exactly at each iteration while the penalty applies to the other constraints.
