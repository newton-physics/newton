Use conditional rheology graphs for CPU MPM solves with Warp 1.20 and newer,
matching CUDA's batched convergence checks. Use numerical tolerances when
comparing trajectories across Warp versions because the iteration schedule
can introduce small differences. Warp 1.19 retains eager CPU iteration.
