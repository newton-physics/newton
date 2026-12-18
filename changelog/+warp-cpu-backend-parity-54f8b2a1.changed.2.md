Enable CPU graph replay in most examples that captured graphs only on CUDA,
including `basic_dzhanibekov`, the ANYmal backflip optimization, and the cable,
cloth, contact, controller, coupled, Kamino, robot, sensor, surface-gripper,
tendon, and VBD examples, and allow the MuJoCo and Steel sleeping examples and
MPM ANYmal to run on CPU. Run `basic_mimic_joint` with MuJoCo Warp on the CPU
device when selecting `--solver mujoco --device cpu`; construct `SolverMuJoCo`
with `use_mujoco_cpu=True` to select native MuJoCo.
