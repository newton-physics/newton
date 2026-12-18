Fix `SolverSteel` with `use_parallel_streams=True` failing CUDA graph capture when some articulation-size groups factor their mass matrices in the tile instead of on their own stream.
