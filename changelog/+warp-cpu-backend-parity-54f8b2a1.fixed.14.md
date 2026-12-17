Raise `RuntimeError` when graph capture on CPU records
`SolverImplicitMPM.step()`, which supports whole-step capture only on CUDA.
Such CPU captures failed with unrelated errors while recording, or their
replays wrote past the end of particle arrays.
