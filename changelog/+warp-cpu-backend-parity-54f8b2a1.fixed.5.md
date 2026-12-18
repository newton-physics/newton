Fix a NumPy `DeprecationWarning` about interpreting `np.bool` scalars as
indices when `SolverMuJoCo` converts models with free root bodies, seen with
NumPy 2.2 and MuJoCo 4.1.
