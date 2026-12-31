Import higher-order MJCF joint and tendon `damping` and `stiffness` coefficients into `SolverMuJoCo` instead of failing to parse them.
USD files can author the higher-order terms as `newton:mujoco:dof_dampingpoly`, `newton:mujoco:dof_stiffnesspoly`, `newton:mujoco:tendon_dampingpoly` and `newton:mujoco:tendon_stiffnesspoly`.
