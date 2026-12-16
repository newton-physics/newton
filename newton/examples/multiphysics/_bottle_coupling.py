# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Couple the bottle's separate water state through native shell proxies."""

from __future__ import annotations

import warp as wp
from newton.solvers.experimental.coupled import CouplingInterface, SolverCoupledProxy

import newton
from newton.solvers import SolverBase, SolverVBD


@wp.kernel
def _harvest_impulses(
    local_to_global: wp.array[int],
    impulses: wp.array[wp.vec3],
    inverse_dt: float,
    forces: wp.array[wp.vec3],
):
    local = wp.tid()
    global_id = local_to_global[local]
    if global_id >= 0:
        # These are complete wall reactions, including pinned support loads.
        # Replace the previous guess; native proxy relaxation blends it next.
        forces[global_id] = inverse_dt * impulses[local]


@wp.kernel
def _rewind_feedback(
    local_to_global: wp.array[int],
    forces: wp.array[wp.vec3],
    inverse_mass: wp.array[float],
    dt: float,
    velocities: wp.array[wp.vec3],
):
    local = wp.tid()
    global_id = local_to_global[local]
    if global_id >= 0:
        velocities[local] -= dt * inverse_mass[local] * forces[global_id]


class _PrescribedVBD(SolverVBD):
    def __init__(self, model, joint_q, joint_qd, **kwargs):
        super().__init__(model, **kwargs)
        self.joint_q = joint_q
        self.joint_qd = joint_qd
        self._input_positions = wp.empty_like(model.particle_q)

    def step(self, state_in, state_out, control, contacts, dt):
        if self.joint_q is not None:
            wp.copy(state_out.joint_q, self.joint_q)
            wp.copy(state_out.joint_qd, self.joint_qd)
            newton.eval_fk(self.model, self.joint_q, self.joint_qd, state_out)
        # VBD uses input positions as scratch. Lagged proxies need the true
        # beginning pose after this solve, and retries need the same interval.
        wp.copy(self._input_positions, state_in.particle_q)
        super().step(state_in, state_out, control, contacts, dt)
        wp.copy(state_in.particle_q, self._input_positions)


class _FluidProxy(SolverBase, CouplingInterface):
    def __init__(self, model, water):
        super().__init__(model)
        self.water = water
        self._inside = wp.empty_like(water.inside_bottle)

    def begin_step(self):
        wp.copy(self._inside, self.water.inside_bottle)

    def step(self, state_in, state_out, control, contacts, dt):
        del control, contacts
        # Every coupling pass retries this physical interval, rather than
        # advancing the fluid or its mouth classification multiple times.
        wp.copy(self.water.inside_bottle, self._inside)
        self.water._solve_two_way(state_in.particle_q, state_in.particle_qd, self.model.particle_inv_mass, dt)
        wp.copy(state_out.particle_q, self.water.shell_points)
        wp.copy(state_out.particle_qd, self.water.shell_velocities)

    def coupling_rewind_proxy_particle(
        self, particle_local_to_proxy_global, state, coupling_forces, particle_gravity_acceleration, dt
    ):
        del particle_gravity_acceleration
        # VBD already integrated external PET forces and gravity. This
        # destination repeats only the fluid reaction through its constraints.
        wp.launch(
            _rewind_feedback,
            len(particle_local_to_proxy_global),
            inputs=[
                particle_local_to_proxy_global,
                coupling_forces,
                self.model.particle_inv_mass,
                dt,
                state.particle_qd,
            ],
            device=self.model.device,
        )

    def coupling_harvest_proxy_particle_forces(
        self,
        particle_local_to_proxy_global,
        out_particle_f,
        *,
        particle_qd_before,
        state,
        state_out,
        contacts,
        dt,
    ):
        del particle_qd_before, state, state_out, contacts
        wp.launch(
            _harvest_impulses,
            len(particle_local_to_proxy_global),
            inputs=[particle_local_to_proxy_global, self.water.shell_impulses, 1.0 / dt, out_particle_f],
            device=self.model.device,
        )


class BottleCoupling(SolverCoupledProxy):
    """Retry VBD and original XPBD water over the same physical substep.

    The parent model contains only PET and the robot. The fluid keeps its own
    arrays, so VBD self-contact never sees water as unowned shell vertices.
    Native particle proxies exchange relaxed wall forces, including reactions
    at the fixed bottom. Their virtual inertia preconditions the iteration;
    VBD retains the physical PET masses. All buffers survive CUDA graph replay.
    Native ``reset`` follows VBD's State flags: the default restores PET positions
    and clears plastic offsets; ``flags=0`` preserves those fields. Water state
    remains caller-owned and must be restored separately for a scene reset.
    """

    def __init__(
        self,
        model,
        water,
        *,
        vbd_options,
        joint_q=None,
        joint_qd=None,
        iterations=12,
        relaxation=1.0,
    ):
        if (joint_q is None) != (joint_qd is None):
            raise ValueError("joint_q and joint_qd must be provided together")
        self.water = water

        def make_vbd(view):
            self.vbd_solver = _PrescribedVBD(view, joint_q, joint_qd, **vbd_options)
            return self.vbd_solver

        def make_fluid(view):
            self.fluid_solver = _FluidProxy(view, water)
            return self.fluid_solver

        shell_ids = list(range(model.particle_count))
        super().__init__(
            model,
            entries=[
                self.Entry(
                    name="shell",
                    solver=make_vbd,
                    particles=shell_ids,
                    bodies=list(range(model.body_count)),
                    joints=list(range(model.joint_count)),
                    shapes=list(range(model.shape_count)),
                ),
                # The water is separate from the Newton model. This entry
                # receives existing shell rows as proxies and owns no rows.
                self.Entry(name="water", solver=make_fluid),
            ],
            coupling=self.Config(
                proxies=[
                    self.Proxy(
                        source="shell",
                        destination="water",
                        particles=shell_ids,
                        # Virtual endpoint inertia is a solver preconditioner,
                        # not additional physical PET mass. At force closure,
                        # the source and proxy endpoints agree independently
                        # of this scale.
                        mass_scale=10.0,
                        proxy_relaxation=relaxation,
                        proxy_relaxation_mode="aitken",
                        proxy_relaxation_min=0.1,
                        proxy_relaxation_max=1.0,
                    )
                ],
                iterations=iterations,
            ),
        )

    def step(self, state_in, state_out, control, contacts, dt):
        self.fluid_solver.begin_step()
        super().step(state_in, state_out, control, contacts, dt)
        self.water._finish_two_way(dt)
