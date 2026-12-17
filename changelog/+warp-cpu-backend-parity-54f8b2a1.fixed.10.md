Step the `mpm_twoway_coupling` and `mujoco_mpm_coupled_solver` examples without
graph capture on CPU: `SolverImplicitMPM` supports whole-step capture only on
CUDA, and their CPU graph replays wrote past the end of particle arrays.
