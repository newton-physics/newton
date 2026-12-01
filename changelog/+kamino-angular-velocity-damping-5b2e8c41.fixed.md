Fix `SolverKamino.Config.angular_velocity_damping` having no effect; Kamino's Euler and Moreau-Jean integrators now scale body angular velocity by `1 - angular_velocity_damping * dt` each step.
