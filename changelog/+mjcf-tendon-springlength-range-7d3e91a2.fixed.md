Fix MJCF tendon `springlength` ranges whose lower bound is `-1`, which `SolverMuJoCo` replaced with the automatically computed rest length instead of keeping the authored range.
