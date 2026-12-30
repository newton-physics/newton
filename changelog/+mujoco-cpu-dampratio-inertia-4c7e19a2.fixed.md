Fix the damping of MuJoCo actuators with `dampratio` under `SolverMuJoCo(use_mujoco_cpu=True)` for bodies whose inertial frame changes when Newton publishes their inertia.
