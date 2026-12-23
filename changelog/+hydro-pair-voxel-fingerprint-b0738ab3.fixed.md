Fix deterministic hydroelastic contacts dropping parts of the contact surfaces
when all shape pairs together had more than 419,430 iso voxels, for example 16
worlds of the `robot_panda_hydro` example. Face fingerprints now count voxels
from the first voxel of their shape pair, so the limit applies to one shape
pair, and the iso-voxel buffer uses the same estimate as the default mode,
which takes more memory.
