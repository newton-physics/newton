Raise `RuntimeError` when graph capture records `SolverMuJoCo.step()`,
`reset()`, `update_contacts()` or `notify_model_changed()` of a solver with
`use_mujoco_cpu=True`. Native MuJoCo runs on the host, so replays of such
graphs silently skipped it. Call these methods outside graph capture, or use
MuJoCo Warp.
