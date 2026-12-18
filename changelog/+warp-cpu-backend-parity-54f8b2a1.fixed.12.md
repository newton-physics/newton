Skip `SolverSteel` warnings about ignored joint stiffness and loop-joint
inputs when a CPU graph capture records `notify_model_changed()`, as CUDA
captures already did. The checks read joint arrays on the host while
recording, so they could warn about values that replays do not use.
