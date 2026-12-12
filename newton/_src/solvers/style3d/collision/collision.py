# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import warp as wp

from newton import Contacts, Model
from newton._src.solvers.style3d.collision.bvh import BvhEdge, BvhTri
from newton._src.solvers.style3d.collision.kernels import (
    eval_body_contact_kernel,
    handle_edge_edge_contacts_kernel,
    handle_vertex_triangle_contacts_kernel,
    hessian_contact_off_diagonal_multiply_kernel,
    hessian_multiply_kernel,
    solve_untangling_kernel,
)

########################################################################################################################
###################################################    Collision    ####################################################
########################################################################################################################


class Collision:
    """
    Collision handler for cloth simulation.
    """

    def __init__(self, model: Model):
        """
        Initialize the collision handler, including BVHs and buffers.

        Args:
            model: The simulation model containing particle and geometry data.
        """
        self.model = model
        self.radius = 3e-3  # Contact radius
        self.stiff_vf = 0.5  # Stiffness coefficient for vertex-face (VF) collision constraints
        self.stiff_ee = 0.1  # Stiffness coefficient for edge-edge (EE) collision constraints
        self.stiff_ef = 1.0  # Stiffness coefficient for edge-face (EF) collision constraints
        self.friction_epsilon = 1e-2
        self.integrate_with_external_rigid_solver = True
        self.tri_bvh = BvhTri(model.tri_count, self.model.device)
        self.edge_bvh = BvhEdge(model.edge_count, self.model.device)
        self.body_contact_max = model.shape_count * model.particle_count
        self.broad_phase_ee = wp.array(shape=(32, model.edge_count), dtype=int, device=self.model.device)
        self.broad_phase_ef = wp.array(shape=(32, model.edge_count), dtype=int, device=self.model.device)
        self.broad_phase_vf = wp.array(shape=(32, model.particle_count), dtype=int, device=self.model.device)

        self.contact_hessian_diags = wp.zeros(model.particle_count, dtype=wp.mat33, device=self.model.device)
        self._mesh_contact_hessian_stencils = ()
        self.edge_bvh.build(model.particle_q, self.model.edge_indices, self.radius)
        self.tri_bvh.build(model.particle_q, self.model.tri_indices, self.radius)

    @property
    def enable_contact_off_diagonal(self) -> bool:
        """Include cross-vertex mesh-contact blocks in PCG (default False).

        If a CUDA graph captures the solver step, recapture it after enabling
        or disabling this option. Capture fixes which contact kernels run.
        """
        return bool(self._mesh_contact_hessian_stencils)

    @enable_contact_off_diagonal.setter
    def enable_contact_off_diagonal(self, enabled: bool):
        if not enabled:
            self._mesh_contact_hessian_stencils = ()
        elif not self._mesh_contact_hessian_stencils:
            stencils = []
            for candidates, width in ((self.broad_phase_vf, 4), (self.broad_phase_ee, 4), (self.broad_phase_ef, 5)):
                shape = (candidates.shape[0] - 1, candidates.shape[1])  # slot[0]:counts
                stencils.append(
                    (
                        wp.zeros(shape, dtype=int, device=self.model.device),  # active:[slot,owner]
                        wp.empty((*shape, width), dtype=int, device=self.model.device),  # indices:[slot,owner,:]
                        wp.empty((*shape, width), dtype=float, device=self.model.device),  # weights:[slot,owner,:]
                        wp.empty(shape, dtype=wp.mat33, device=self.model.device),  # distances:[slot,owner,:]
                    )
                )
            self._mesh_contact_hessian_stencils = tuple(stencils)

    def rebuild_bvh(self, pos: wp.array[wp.vec3]):
        """
        Rebuild triangle and edge BVHs.

        Args:
            pos: Array of vertex positions.
        """
        self.tri_bvh.rebuild(pos, self.model.tri_indices, self.radius)
        self.edge_bvh.rebuild(pos, self.model.edge_indices, self.radius)

    def refit_bvh(self, pos: wp.array[wp.vec3]):
        """
        Refit (update) triangle and edge BVHs based on new positions without changing topology.

        Args:
            pos: Array of vertex positions.
        """
        self.tri_bvh.refit(pos, self.model.tri_indices, self.radius)
        self.edge_bvh.refit(pos, self.model.edge_indices, self.radius)

    def frame_begin(self, particle_q: wp.array[wp.vec3], particle_qd: wp.array[wp.vec3], dt: float):
        """
        Perform broad-phase collision detection using BVHs.

        Args:
            particle_q: Array of vertex positions.
            particle_qd: Array of vertex velocities.
            dt: simulation time step.
        """
        max_dist = self.radius * 3.0
        query_radius = self.radius

        self.refit_bvh(particle_q)

        # Vertex-face collision candidates
        if self.stiff_vf > 0.0:
            self.tri_bvh.triangle_vs_point(
                particle_q,
                particle_q,
                self.model.tri_indices,
                self.broad_phase_vf,
                True,
                max_dist,
                query_radius,
            )

        # Edge-edge collision candidates
        if self.stiff_ee > 0.0:
            self.edge_bvh.edge_vs_edge(
                particle_q,
                self.model.edge_indices,
                particle_q,
                self.model.edge_indices,
                self.broad_phase_ee,
                True,
                max_dist,
                query_radius,
            )

        # Face-edge collision candidates
        if self.stiff_ef > 0.0:
            self.tri_bvh.aabb_vs_aabb(
                self.edge_bvh.lower_bounds,
                self.edge_bvh.upper_bounds,
                self.broad_phase_ef,
                query_radius,
                False,
            )

    def accumulate_contact_force(
        self,
        dt: float,
        _iter: int,
        contacts: Contacts,
        body_q_0: wp.array[wp.transform],
        body_q_1: wp.array[wp.transform],
        particle_q: wp.array[wp.vec3],
        particle_forces: wp.array[wp.vec3],
        particle_q_prev: wp.array[wp.vec3],
        particle_stiff: wp.array[wp.vec3] = None,
        *,
        include_body_contacts: bool = True,
    ):
        """
        Evaluates contact forces and the diagonal of the Hessian for implicit time integration.

        This method launches kernels to compute contact forces and Hessian contributions
        based on broad-phase collision candidates computed in frame_begin().

        Args:
            dt: Time step.
            contacts: Contact data structure containing contact information.
            body_q_0: Current body transform
            body_q_1: Next body transform
            particle_q: Current position
            particle_forces: Output array for computed contact forces.
            particle_q_prev: Previous positions for velocity-based damping.
            particle_stiff: Optional stiffness array for particles.
            include_body_contacts: Include the legacy particle-only response when
                rigid contacts are not assembled by the shared solver.
        """
        if contacts is not None:
            contacts._assert_particle_only_soft_contacts("SolverStyle3D")
        thickness = 2.0 * self.radius
        self.contact_hessian_diags.zero_()

        ### Ordered as VF, EE, EF; each stencil is (active, indices, weights, hessians).
        ## vf = (vf_active, vf_indices, vf_weights, vf_hessians)
        ## ee = (ee_active, ee_indices, ee_weights, ee_hessians)
        ## ef = (ef_active, ef_indices, ef_weights, ef_hessians)
        ## Use None placeholders when off-diagonal contacts are disabled.
        vf, ee, ef = self._mesh_contact_hessian_stencils or ((None,) * 4,) * 3
        for active, _, _, _ in self._mesh_contact_hessian_stencils:
            active.zero_()

        if self.stiff_vf > 0:
            wp.launch(
                handle_vertex_triangle_contacts_kernel,
                dim=len(particle_q),
                inputs=[
                    thickness,
                    self.stiff_vf,
                    particle_q,
                    self.model.tri_indices,
                    self.broad_phase_vf,
                    particle_stiff,
                ],
                outputs=[particle_forces, self.contact_hessian_diags, *vf],
                device=self.model.device,
            )

        if self.stiff_ee > 0:
            wp.launch(
                handle_edge_edge_contacts_kernel,
                dim=self.model.edge_indices.shape[0],
                inputs=[
                    thickness,
                    self.stiff_ee,
                    particle_q,
                    self.model.edge_indices,
                    self.broad_phase_ee,
                    particle_stiff,
                ],
                outputs=[particle_forces, self.contact_hessian_diags, *ee],
                device=self.model.device,
            )

        if self.stiff_ef > 0:
            wp.launch(
                solve_untangling_kernel,
                dim=self.model.edge_indices.shape[0],
                inputs=[
                    thickness,
                    self.stiff_ef,
                    particle_q,
                    self.model.tri_indices,
                    self.model.edge_indices,
                    self.broad_phase_ef,
                    particle_stiff,
                ],
                outputs=[particle_forces, self.contact_hessian_diags, *ef],
                device=self.model.device,
            )

        if not include_body_contacts or contacts is None:
            return

        wp.launch(
            kernel=eval_body_contact_kernel,
            dim=self.body_contact_max,
            inputs=[
                dt,
                particle_q_prev,
                particle_q,
                # body-particle contact
                self.model.soft_contact_ke,
                self.model.soft_contact_kd,
                self.model.soft_contact_mu,
                self.friction_epsilon,
                self.model.particle_radius,
                contacts.soft_contact_particle,
                contacts.soft_contact_count,
                contacts.soft_contact_max,
                self.model.shape_material_mu,
                self.model.shape_material_friction_mode,
                self.model.shape_body,
                body_q_1 if self.integrate_with_external_rigid_solver else body_q_0,
                body_q_0 if self.integrate_with_external_rigid_solver else None,
                self.model.body_qd,
                self.model.body_com,
                contacts.soft_contact_shape,
                contacts.soft_contact_body_pos,
                contacts.soft_contact_body_vel,
                contacts.soft_contact_normal,
                self.model.shape_margin,
            ],
            outputs=[particle_forces, self.contact_hessian_diags],
            device=self.model.device,
        )

    def contact_hessian_diagonal(self):
        """Return diagonal of contact Hessian for preconditioning.
        Note:
            Should be called after `accumulate_contact_force()`.
        """
        return self.contact_hessian_diags

    def hessian_multiply(self, x: wp.array[wp.vec3], Hx: wp.array[wp.vec3]) -> None:
        """Write the particle contact Hessian-vector product into caller-owned storage."""
        wp.launch(
            hessian_multiply_kernel,
            dim=self.model.particle_count,
            inputs=[self.contact_hessian_diags, x],
            outputs=[Hx],
            device=self.model.device,
        )
        if not self.enable_contact_off_diagonal:
            return
        for stiffness, (active, indices, weights, hessians) in zip(
            (self.stiff_vf, self.stiff_ee, self.stiff_ef), self._mesh_contact_hessian_stencils, strict=True
        ):
            if stiffness <= 0.0:
                continue
            wp.launch(
                hessian_contact_off_diagonal_multiply_kernel,
                dim=active.shape,
                inputs=[indices.shape[2], active, indices, weights, hessians, x],
                outputs=[Hx],
                device=self.model.device,
            )

    def linear_iteration_end(self, dx: wp.array[wp.vec3]):
        """Displacement constraints"""
        pass

    def frame_end(self, pos: wp.array[wp.vec3], vel: wp.array[wp.vec3], dt: float):
        """Apply post-processing"""
        pass
