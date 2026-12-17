Register `SolverKamino`'s state attributes in the `balance_bird`,
`domino_spiral`, and `newton_cradle` examples when they run Kamino. They were
allocated while the first step was captured, so every graph replay
reinitialized them, clearing the warm start of `newton_cradle`'s joints.
