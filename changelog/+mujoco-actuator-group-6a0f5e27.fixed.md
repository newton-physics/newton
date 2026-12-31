Keep the MJCF actuator `group` and `<option actuatorgroupdisable>` in `SolverMuJoCo` so actuators in disabled groups apply no force. `Model.mujoco.actuatorgroupdisable` is a bit mask with bit `n` set for disabled group `n`.
The same settings also import from USD through `mjc:group` and `mjc:option:actuatorgroupdisable`.
