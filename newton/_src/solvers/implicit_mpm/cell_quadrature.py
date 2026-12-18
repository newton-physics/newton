# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Cell-center quadrature and transfers for the implicit MPM solver.

Strain-space integrals (strain operator, compliance, elastic right-hand side,
strain node volumes and yield parameters) are evaluated at the center of each
grid cell, where velocity shape-function gradients are smooth, as in MPM Lite
(https://arxiv.org/abs/2602.07853). The centers and their weights form a
:class:`warp.fem.ExplicitQuadrature`.

Particles carry history only. Every particle quantity reaches the cell centers
with each particle's trilinear weights on the lattice of centers, the dual
grid, renormalized over the existing cells. Each center's quadrature weight is
the particle volume it receives, and its history is the volume-weighted
average of the particles it receives volume from, as in MPM Lite.

Mass, momentum, particle advection, contact rows and solver results go through
the cell centers with these same weights ("two-hop" transfers), so that
velocity modes invisible at the centers stay invisible to particles.
"""

from dataclasses import dataclass
from typing import Any

import warp as wp
import warp.fem as fem
import warp.sparse as wps

import newton

from .implicit_mpm_model import MaterialParameters
from .implicit_mpm_solver_kernels import (
    INFINITY,
    extract_elastic_parameters,
    get_elastic_parameters,
    get_yield_parameters,
    limit_particle_velocity,
    particle_receives_grid_update,
    stress_strain_relationship,
    transformed_yield_weights,
    update_particle_history,
    yield_moment,
)
from .rheology_solver_kernels import YieldParamVec

wp.set_module_options({"enable_backward": False})


@dataclass
class ElasticityInputs:
    """Integrands, quadrature, and bound values that assemble the elastic system at the fixed points."""

    quadrature: fem.Quadrature
    strain_rhs: fem.Integrand
    compliance: fem.Integrand
    values: dict[str, Any]
    compliance_values: dict[str, Any]


@wp.func
def hencky_strain(F: wp.mat33):
    """Spatial logarithmic strain of a deformation gradient."""
    U, xi, _V = wp.svd3(F)
    return U @ wp.diag(wp.vec3(wp.log(xi[0]), wp.log(xi[1]), wp.log(xi[2]))) @ wp.transpose(U)


POINT_STENCIL_SIZE = wp.constant(8)
"""Number of lattice points supporting each particle's trilinear weights."""

_POINT_COORDS_TOLERANCE = wp.constant(1.0e-3)
"""Tolerance on recovered cell coordinates when validating a lattice point lookup."""


@fem.integrand
def cell_strain_rhs(
    s: fem.Sample,
    tau: fem.Field,
    point_elastic_strain: wp.array[wp.mat33],
    point_elastic_parameters: wp.array[wp.vec3],
    point_flags: wp.array[wp.int32],
    inv_cell_volume: float,
    dt: float,
):
    """Elastic right-hand side from the transferred Hencky strain at fixed points."""
    q = s.qp_index
    if ~point_flags[q] & newton.ParticleFlags.ACTIVE:
        return 0.0

    _compliance, _poisson, damping = extract_elastic_parameters(point_elastic_parameters[q])
    alpha = 1.0 / (1.0 + damping / dt)
    return alpha * wp.ddot(tau(s), point_elastic_strain[q]) * inv_cell_volume


@fem.integrand
def cell_compliance_form(
    s: fem.Sample,
    tau: fem.Field,
    sig: fem.Field,
    point_elastic_parameters: wp.array[wp.vec3],
    point_flags: wp.array[wp.int32],
    inv_cell_volume: float,
    dt: float,
):
    """Isotropic Hencky compliance at fixed points.

    The elastic rotation cancels out of the isotropic Hencky compliance, so the
    transferred strain magnitude is the only history this form depends on.
    """
    q = s.qp_index
    if ~point_flags[q] & newton.ParticleFlags.ACTIVE:
        return 0.0

    compliance, poisson, damping = extract_elastic_parameters(point_elastic_parameters[q])
    gamma = compliance / (1.0 + damping / dt)
    return wp.ddot(tau(s), stress_strain_relationship(sig(s), gamma, poisson)) * inv_cell_volume


@fem.integrand
def integrate_point_yield_parameters(
    s: fem.Sample,
    u: fem.Field,
    point_yield_parameters: wp.array[YieldParamVec],
    point_flags: wp.array[wp.int32],
    inv_cell_volume: float,
):
    q = s.qp_index
    if ~point_flags[q] & newton.ParticleFlags.ACTIVE:
        return 0.0
    return yield_moment(u(s), point_yield_parameters[q]) * inv_cell_volume


@fem.integrand
def integrate_transformed_point_yield_parameters(
    s: fem.Sample,
    u: fem.Field,
    modes: fem.Field,
    point_yield_parameters: wp.array[YieldParamVec],
    point_flags: wp.array[wp.int32],
    inv_cell_volume: float,
):
    """Weigh point yield parameters by the transformed strain mode of the current test node."""
    q = s.qp_index
    if ~point_flags[q] & newton.ParticleFlags.ACTIVE:
        return 0.0
    # Discontinuous nodes are numbered by cell, so the local index selects the test node's mode.
    mode = fem.node_index(u, s) % fem.node_count(u, s)
    weights = transformed_yield_weights(u(fem.at_node(u, s)) * modes(s)[mode])
    return yield_moment(weights, point_yield_parameters[q]) * inv_cell_volume


@fem.integrand
def sample_point_strain_fields(
    s: fem.Sample,
    grid_vel: fem.Field,
    elastic_strain_delta: fem.Field,
    plastic_strain_delta: fem.Field,
    stress: fem.Field,
    point_elastic_strain_delta: wp.array[wp.mat33],
    point_plastic_strain_delta: wp.array[wp.mat33],
    point_stress: wp.array[wp.mat33],
    point_velocity_gradient: wp.array[wp.mat33],
):
    """Store strain-space solver results and the velocity gradient at each fixed point."""
    q = s.qp_index
    point_elastic_strain_delta[q] = elastic_strain_delta(s)
    point_plastic_strain_delta[q] = plastic_strain_delta(s)
    point_stress[q] = stress(s)
    point_velocity_gradient[q] = fem.grad(grid_vel, s)


@wp.kernel
def update_particle_strains_from_points(
    dt: float,
    kinematic_update: bool,
    enable_compliance: bool,
    point_index: wp.array2d[int],
    point_weight: wp.array2d[float],
    particle_flags: wp.array[wp.int32],
    particle_density: wp.array[float],
    material_parameters: MaterialParameters,
    point_elastic_strain_delta: wp.array[wp.mat33],
    point_plastic_strain_delta: wp.array[wp.mat33],
    point_stress: wp.array[wp.mat33],
    point_velocity_gradient: wp.array[wp.mat33],
    elastic_strain_prev: wp.array[wp.mat33],
    particle_Jp_prev: wp.array[float],
    particle_stress_prev: wp.array[wp.mat33],
    elastic_strain: wp.array[wp.mat33],
    particle_Jp: wp.array[float],
    particle_stress: wp.array[wp.mat33],
):
    """Update particle history from point results interpolated with the transfer weights.

    Without ``kinematic_update``, the elastic strain follows the solver's
    stress-consistent elastic strain increment plus the interpolated spin.
    Otherwise it follows ``F <- (I + dt G - D_p) F`` with the velocity gradient
    ``G`` and plastic strain increment ``D_p``, which is the MPM Lite update for
    elastic materials. ``G`` interpolates the Q1 gradients at cell centers.
    """
    p = wp.tid()
    F_prev = elastic_strain_prev[p]
    Jp_prev = particle_Jp_prev[p]

    if not particle_receives_grid_update(p, particle_flags, particle_density):
        elastic_strain[p] = F_prev
        particle_Jp[p] = Jp_prev
        particle_stress[p] = particle_stress_prev[p]
        return

    elastic_delta = wp.mat33(0.0)
    plastic_delta = wp.mat33(0.0)
    stress = wp.mat33(0.0)
    vel_grad = wp.mat33(0.0)
    binned = False
    for k in range(POINT_STENCIL_SIZE):
        q = point_index[p, k]
        if q < 0:
            continue
        binned = True
        w = point_weight[p, k]
        elastic_delta += w * point_elastic_strain_delta[q]
        plastic_delta += w * point_plastic_strain_delta[q]
        stress += w * point_stress[q]
        vel_grad += w * point_velocity_gradient[q]

    # Particles outside the active cells keep their history
    if not binned:
        elastic_strain[p] = F_prev
        particle_Jp[p] = Jp_prev
        particle_stress[p] = particle_stress_prev[p]
        return

    F_new, Jp_new, stress_new = update_particle_history(
        p,
        dt,
        kinematic_update,
        enable_compliance,
        material_parameters,
        F_prev,
        Jp_prev,
        elastic_delta,
        plastic_delta,
        stress,
        vel_grad,
    )
    elastic_strain[p] = F_new
    particle_Jp[p] = Jp_new
    particle_stress[p] = stress_new


@wp.kernel
def transfer_particle_history_to_points(
    transfer_elastic_history: bool,
    dt: float,
    point_index: wp.array2d[int],
    point_weight: wp.array2d[float],
    particle_flags: wp.array[wp.int32],
    particle_volume: wp.array[float],
    elastic_strain: wp.array[wp.mat33],
    particle_stress: wp.array[wp.mat33],
    particle_Jp: wp.array[float],
    material_parameters: MaterialParameters,
    point_volume: wp.array[float],
    point_stiffness: wp.array[float],
    point_elastic_strain: wp.array[wp.mat33],
    point_elastic_parameters: wp.array[wp.vec3],
    point_yield_parameters: wp.array[YieldParamVec],
    point_stress: wp.array[wp.mat33],
):
    """Accumulate volume-weighted particle history at the lattice points.

    The Hencky strain accumulates weighted by volume and Young's modulus, so
    that its average is the average stress for a uniform Poisson ratio.
    """
    p = wp.tid()
    volume = particle_volume[p]
    if (~particle_flags[p] & newton.ParticleFlags.ACTIVE) or volume <= 0.0:
        return

    yield_parameters = get_yield_parameters(p, material_parameters, particle_Jp[p], dt)
    stress = wp.mat33(0.0)
    if point_stress:
        stress = particle_stress[p]
    elastic_parameters = wp.vec3(0.0)
    hencky = wp.mat33(0.0)
    if transfer_elastic_history:
        elastic_parameters = get_elastic_parameters(p, material_parameters)
        hencky = hencky_strain(elastic_strain[p])

    for k in range(POINT_STENCIL_SIZE):
        q = point_index[p, k]
        if q < 0:
            continue
        w = point_weight[p, k] * volume
        wp.atomic_add(point_volume, q, w)
        wp.atomic_add(point_yield_parameters, q, w * yield_parameters)
        if point_stress:
            wp.atomic_add(point_stress, q, w * stress)
        if transfer_elastic_history:
            stiffness = w * elastic_parameters[0]
            wp.atomic_add(point_stiffness, q, stiffness)
            wp.atomic_add(point_elastic_strain, q, stiffness * hencky)
            wp.atomic_add(point_elastic_parameters, q, w * elastic_parameters)


@wp.kernel
def normalize_point_history(
    transfer_elastic_history: bool,
    inv_cell_volume: float,
    point_volume: wp.array[float],
    point_stiffness: wp.array[float],
    point_fraction: wp.array[float],
    point_flags: wp.array[wp.int32],
    point_elastic_strain: wp.array[wp.mat33],
    point_elastic_parameters: wp.array[wp.vec3],
    point_yield_parameters: wp.array[YieldParamVec],
    point_stress: wp.array[wp.mat33],
):
    """Convert accumulated point history to averages, and point volumes to quadrature weights."""
    q = wp.tid()
    volume = point_volume[q]
    point_fraction[q] = volume * inv_cell_volume
    if volume <= 0.0:
        point_flags[q] = 0
        return

    inv_volume = 1.0 / volume
    point_flags[q] = newton.ParticleFlags.ACTIVE
    point_yield_parameters[q] = wp.max(YieldParamVec(0.0), point_yield_parameters[q] * inv_volume)
    if point_stress:
        point_stress[q] = point_stress[q] * inv_volume
    if transfer_elastic_history:
        point_elastic_parameters[q] = point_elastic_parameters[q] * inv_volume
        point_elastic_strain[q] = point_elastic_strain[q] / wp.max(point_stiffness[q], 1.0e-30)


@wp.kernel
def transfer_particle_values_to_points(
    point_index: wp.array2d[int],
    point_weight: wp.array2d[float],
    particle_flags: wp.array[wp.int32],
    particle_volume: wp.array[float],
    particle_values: wp.array[float],
    point_values: wp.array[float],
):
    """Accumulate volume-weighted particle values at the lattice points."""
    p = wp.tid()
    volume = particle_volume[p]
    if (~particle_flags[p] & newton.ParticleFlags.ACTIVE) or volume <= 0.0:
        return
    value = volume * particle_values[p]
    for k in range(POINT_STENCIL_SIZE):
        q = point_index[p, k]
        if q >= 0:
            wp.atomic_add(point_values, q, point_weight[p, k] * value)


@wp.kernel
def normalize_point_values(point_volume: wp.array[float], point_values: wp.array[float]):
    """Divide accumulated point values by the point volumes."""
    q = wp.tid()
    volume = point_volume[q]
    if volume > 0.0:
        point_values[q] = point_values[q] / volume
    else:
        point_values[q] = 0.0


@wp.kernel
def transfer_particle_momentum_to_points(
    apic: int,
    dt: float,
    point_index: wp.array2d[int],
    point_weight: wp.array2d[float],
    point_offset: wp.array2d[wp.vec3],
    particle_flags: wp.array[wp.int32],
    particle_volume: wp.array[float],
    particle_density: wp.array[float],
    velocities: wp.array[wp.vec3],
    velocity_gradients: wp.array[wp.mat33],
    particle_world: wp.array[wp.int32],
    gravity: wp.array[wp.vec3],
    particle_f: wp.array[wp.vec3],
    particle_inv_mass: wp.array[float],
    point_mass: wp.array[float],
    point_transfer_volume: wp.array[float],
    point_velocity: wp.array[wp.vec3],
    point_velocity_gradient: wp.array[wp.mat33],
):
    """Accumulate particle mass and affine momentum at the lattice points.

    Particles with zero density are kinematic and contribute a quasi-infinite
    mass, so that points and then grid nodes near them follow their velocity.
    """
    p = wp.tid()
    if ~particle_flags[p] & newton.ParticleFlags.ACTIVE:
        return

    volume = particle_volume[p]
    density = particle_density[p]
    mass = INFINITY * volume
    velocity = velocities[p]
    if density > 0.0:
        mass = density * volume
        # Average each particle's world gravity and applied force together with its momentum.
        accel = gravity[particle_world[p]]
        if particle_f:
            accel += particle_f[p] * particle_inv_mass[p]
        velocity += dt * accel
    velocity_gradient = wp.mat33(0.0)
    if apic != 0:
        velocity_gradient = velocity_gradients[p]

    for k in range(POINT_STENCIL_SIZE):
        q = point_index[p, k]
        if q < 0:
            continue
        w = point_weight[p, k]
        wm = w * mass
        wp.atomic_add(point_mass, q, wm)
        wp.atomic_add(point_transfer_volume, q, w * volume)
        wp.atomic_add(point_velocity, q, wm * (velocity + velocity_gradient @ point_offset[p, k]))
        wp.atomic_add(point_velocity_gradient, q, wm * velocity_gradient)


@wp.kernel
def normalize_point_momentum(
    inv_cell_volume: float,
    point_mass: wp.array[float],
    point_transfer_volume: wp.array[float],
    point_transfer_flags: wp.array[wp.int32],
    point_transfer_fraction: wp.array[float],
    point_density: wp.array[float],
    point_velocity: wp.array[wp.vec3],
    point_velocity_gradient: wp.array[wp.mat33],
):
    """Convert accumulated point momentum to mass-averaged velocities and densities."""
    q = wp.tid()
    mass = point_mass[q]
    volume = point_transfer_volume[q]
    point_transfer_fraction[q] = volume * inv_cell_volume
    if mass <= 0.0 or volume <= 0.0:
        point_transfer_flags[q] = 0
        point_density[q] = 0.0
        return

    point_transfer_flags[q] = newton.ParticleFlags.ACTIVE
    point_density[q] = mass / volume
    point_velocity[q] = point_velocity[q] / mass
    point_velocity_gradient[q] = point_velocity_gradient[q] / mass


@fem.integrand
def sample_point_velocity(
    s: fem.Sample,
    grid_vel: fem.Field,
    point_velocity: wp.array[wp.vec3],
    point_velocity_gradient: wp.array[wp.mat33],
):
    q = s.qp_index
    point_velocity[q] = grid_vel(s)
    point_velocity_gradient[q] = fem.grad(grid_vel, s)


@wp.kernel
def advect_particles_from_points(
    dt: float,
    max_vel: float,
    point_index: wp.array2d[int],
    point_weight: wp.array2d[float],
    particle_flags: wp.array[wp.int32],
    particle_density: wp.array[float],
    point_velocity: wp.array[wp.vec3],
    point_velocity_gradient: wp.array[wp.mat33],
    pos: wp.array[wp.vec3],
    vel: wp.array[wp.vec3],
    vel_grad: wp.array[wp.mat33],
):
    """Advect particles with velocities and gradients interpolated from the lattice points.

    Particles outside the active cells keep their position and the velocities already stored.
    """
    p = wp.tid()
    if not particle_receives_grid_update(p, particle_flags, particle_density):
        return

    velocity = wp.vec3(0.0)
    velocity_gradient = wp.mat33(0.0)
    binned = False
    for k in range(POINT_STENCIL_SIZE):
        q = point_index[p, k]
        if q < 0:
            continue
        binned = True
        w = point_weight[p, k]
        velocity += w * point_velocity[q]
        velocity_gradient += w * point_velocity_gradient[q]
    if not binned:
        return

    velocity = limit_particle_velocity(velocity, max_vel)
    pos[p] = pos[p] + dt * velocity
    vel[p] = velocity
    vel_grad[p] = velocity_gradient


@wp.kernel
def cell_stencil_points(
    positions: wp.array[wp.vec3],
    particle_flags: wp.array[wp.int32],
    particle_environment: wp.array[int],
    offset: float,
    points: wp.array[wp.vec3],
    point_flags: wp.array[wp.int32],
    point_environment: wp.array[int],
):
    """Emit points whose cells cover every cell of each particle's lattice stencil.

    With a non-empty ``particle_environment``, each point inherits its particle's environment.
    """
    p, corner = wp.tid()
    sign = wp.vec3(
        wp.where((corner & 4) != 0, 1.0, -1.0),
        wp.where((corner & 2) != 0, 1.0, -1.0),
        wp.where((corner & 1) != 0, 1.0, -1.0),
    )
    index = p * POINT_STENCIL_SIZE + corner
    points[index] = positions[p] + offset * sign
    point_flags[index] = particle_flags[p]
    if particle_environment:
        point_environment[index] = particle_environment[p]


@fem.integrand
def node_cell_location(
    s: fem.Sample,
    nodal: fem.Field,
    node_cell: wp.array[int],
    node_coords: wp.array[fem.Coords],
):
    """Store the geometry cell and cell coordinates of each partition node of ``nodal``'s space."""
    n = fem.node_partition_index(nodal, s.qp_index)
    if n != fem.NULL_NODE_INDEX:
        node_cell[n] = s.element_index
        node_coords[n] = s.element_coords
    return 0.0


_CONTACT_NODES = wp.constant(27)
"""The eight adjacent Q1 cells share a 3 x 3 x 3 block of grid nodes."""


@wp.kernel
def count_contact_entries(
    collider_space_node: wp.array[int],
    collider_normals: wp.array[wp.vec3],
    offsets: wp.array[int],
):
    n = wp.tid()
    if collider_space_node[n] >= 0 and wp.length_sq(collider_normals[n]) > 0.0:
        offsets[n + 1] = _CONTACT_NODES


class CellQuadrature:
    """Cell-center quadrature points and the particle transfer weights onto them.

    The centers and their transferred-volume weights define a
    :class:`warp.fem.ExplicitQuadrature` with one point per cell; this class
    owns the particle-to-center transfer weights and the per-center history
    arrays indexed like that quadrature's ``s.qp_index``.
    """

    def __init__(self):
        self._temporaries = []

        self.quadrature: fem.ExplicitQuadrature | None = None
        self.transfer_quadrature: fem.ExplicitQuadrature | None = None
        self.pic: fem.PicQuadrature | None = None
        self.point_index = None
        self.point_weight = None
        self.point_offset = None
        self.point_coords = None
        self.point_flags = None
        self.point_volume = None
        self.point_elastic_strain = None
        self.point_elastic_parameters = None
        self.point_yield_parameters = None
        self.point_stress = None
        self.voxel_size = None
        self._particle_flags = None
        self._particle_volume = None

    def _borrow(self, temporary_store: fem.TemporaryStore | None, shape, dtype, device):
        temporary = fem.borrow_temporary(temporary_store, shape=shape, dtype=dtype, device=device)
        self._temporaries.append(temporary)
        return temporary

    def release(self):
        """Release the per-step temporaries."""
        for temporary in self._temporaries:
            temporary.release()
        self._temporaries = []
        self.quadrature = None
        self.transfer_quadrature = None
        self.pic = None

    @property
    def point_count(self) -> int:
        return self.point_coords.size

    def compute_weights(
        self,
        pic: fem.PicQuadrature,
        positions: wp.array[wp.vec3],
        voxel_size: float,
        temporary_store: fem.TemporaryStore | None,
    ):
        """Compute each particle's trilinear weights onto the lattice of cell centers.

        Each particle's own cell and cell coordinates come from the particle
        quadrature ``pic``, which must use domain element indices. Centers of
        cells outside the domain partition are skipped and the remaining
        weights are renormalized.
        """
        domain = pic.domain
        device = positions.device
        self.pic = pic
        self.voxel_size = voxel_size

        # Match the cell indexing that ExplicitQuadrature selects for its point indices
        cell_count = domain.element_count()
        use_geometry_index = cell_count == domain.geometry_element_count()
        self._use_geometry_index = use_geometry_index

        particle_count = positions.shape[0]
        self.point_index = self._borrow(temporary_store, (particle_count, POINT_STENCIL_SIZE), int, device)
        self.point_weight = self._borrow(temporary_store, (particle_count, POINT_STENCIL_SIZE), float, device)
        self.point_offset = self._borrow(temporary_store, (particle_count, POINT_STENCIL_SIZE), wp.vec3, device)
        self.point_coords = self._borrow(temporary_store, (cell_count, 1), fem.Coords, device)
        self.point_coords.fill_(fem.Coords(0.5, 0.5, 0.5))

        wp.launch(
            _make_point_weight_kernel(domain),
            dim=particle_count,
            inputs=[
                domain.element_arg_value(device=device),
                domain.element_index_arg_value(device=device),
                positions,
                pic.cell_indices,
                pic.particle_coords,
                voxel_size,
                use_geometry_index,
                self.point_index,
                self.point_weight,
                self.point_offset,
            ],
            device=device,
        )

    def transfer_particles(
        self,
        domain: fem.GeometryDomain,
        particle_flags: wp.array[wp.int32],
        particle_volume: wp.array[float],
        elastic_strain: wp.array[wp.mat33],
        particle_stress: wp.array[wp.mat33] | None,
        particle_Jp: wp.array[float],
        material_parameters: MaterialParameters,
        dt: float,
        inv_cell_volume: float,
        temporary_store: fem.TemporaryStore | None,
        *,
        transfer_elastic_history: bool = True,
    ):
        """Average particle history at the cell centers with the trilinear weights and build the center quadrature.

        Each center's quadrature weight is the particle volume it receives, so
        the transfer conserves particle volume. Pass particle stress only for particle warm starts.
        """
        device = particle_volume.device
        point_count = self.point_count
        self._particle_flags = particle_flags
        self._particle_volume = particle_volume

        self.point_flags = self._borrow(temporary_store, point_count, wp.int32, device)
        self.point_volume = self._borrow(temporary_store, point_count, float, device)
        self.point_yield_parameters = self._borrow(temporary_store, point_count, YieldParamVec, device)
        self.point_stress = None
        point_fraction = self._borrow(temporary_store, self.point_coords.shape, float, device)
        accumulators = [self.point_volume, self.point_yield_parameters]
        if particle_stress is not None:
            self.point_stress = self._borrow(temporary_store, point_count, wp.mat33, device)
            accumulators.append(self.point_stress)
        point_stiffness = None
        self.point_elastic_strain = None
        self.point_elastic_parameters = None
        if transfer_elastic_history:
            point_stiffness = self._borrow(temporary_store, point_count, float, device)
            self.point_elastic_strain = self._borrow(temporary_store, point_count, wp.mat33, device)
            self.point_elastic_parameters = self._borrow(temporary_store, point_count, wp.vec3, device)
            accumulators += [point_stiffness, self.point_elastic_strain, self.point_elastic_parameters]
        for array in accumulators:
            array.zero_()

        wp.launch(
            transfer_particle_history_to_points,
            dim=particle_volume.shape[0],
            inputs=[
                transfer_elastic_history,
                dt,
                self.point_index,
                self.point_weight,
                particle_flags,
                particle_volume,
                elastic_strain,
                particle_stress,
                particle_Jp,
                material_parameters,
                self.point_volume,
                point_stiffness,
                self.point_elastic_strain,
                self.point_elastic_parameters,
                self.point_yield_parameters,
                self.point_stress,
            ],
            device=device,
        )
        wp.launch(
            normalize_point_history,
            dim=point_count,
            inputs=[
                transfer_elastic_history,
                inv_cell_volume,
                self.point_volume,
                point_stiffness,
                point_fraction.flatten(),
                self.point_flags,
                self.point_elastic_strain,
                self.point_elastic_parameters,
                self.point_yield_parameters,
                self.point_stress,
            ],
            device=device,
        )

        self.quadrature = fem.ExplicitQuadrature(domain, points=self.point_coords, weights=point_fraction)

    def point_values(
        self,
        particle_values: wp.array[float],
        temporary_store: fem.TemporaryStore | None,
    ) -> wp.array[float]:
        """Return the volume-weighted average of per-particle values at the cell centers, indexed like the quadrature.

        Uses the particles and weights of :meth:`transfer_particles`, so that
        the values integrate with the point volumes.
        """
        device = particle_values.device
        values = self._borrow(temporary_store, self.point_count, float, device)
        values.zero_()
        wp.launch(
            transfer_particle_values_to_points,
            dim=particle_values.shape[0],
            inputs=[
                self.point_index,
                self.point_weight,
                self._particle_flags,
                self._particle_volume,
                particle_values,
                values,
            ],
            device=device,
        )
        wp.launch(normalize_point_values, dim=self.point_count, inputs=[self.point_volume, values], device=device)
        return values

    def transfer_momentum(
        self,
        domain: fem.GeometryDomain,
        apic: bool,
        dt: float,
        particle_flags: wp.array[wp.int32],
        particle_volume: wp.array[float],
        particle_density: wp.array[float],
        velocities: wp.array[wp.vec3],
        velocity_gradients: wp.array[wp.mat33],
        particle_world: wp.array[wp.int32],
        gravity: wp.array[wp.vec3],
        particle_f: wp.array[wp.vec3] | None,
        particle_inv_mass: wp.array[float],
        inv_cell_volume: float,
        temporary_store: fem.TemporaryStore | None,
    ):
        """Transfer particle mass and affine momentum to the points and build their quadrature.

        Grid nodes then receive mass and momentum from the points, as in the
        two-hop transfers of MPM Lite.
        """
        device = particle_volume.device
        point_count = self.point_count

        point_mass = self._borrow(temporary_store, point_count, float, device)
        point_transfer_volume = self._borrow(temporary_store, point_count, float, device)
        point_transfer_fraction = self._borrow(temporary_store, self.point_coords.shape, float, device)
        self.point_transfer_flags = self._borrow(temporary_store, point_count, wp.int32, device)
        self.point_density = self._borrow(temporary_store, point_count, float, device)
        self.point_velocity = self._borrow(temporary_store, point_count, wp.vec3, device)
        self.point_velocity_gradient = self._borrow(temporary_store, point_count, wp.mat33, device)
        self.point_world = self._borrow(temporary_store, point_count, wp.int32, device)

        for array in (point_mass, point_transfer_volume, self.point_velocity, self.point_velocity_gradient):
            array.zero_()
        self.point_world.zero_()

        wp.launch(
            transfer_particle_momentum_to_points,
            dim=particle_volume.shape[0],
            inputs=[
                int(apic),
                dt,
                self.point_index,
                self.point_weight,
                self.point_offset,
                particle_flags,
                particle_volume,
                particle_density,
                velocities,
                velocity_gradients,
                particle_world,
                gravity,
                particle_f,
                particle_inv_mass,
                point_mass,
                point_transfer_volume,
                self.point_velocity,
                self.point_velocity_gradient,
            ],
            device=device,
        )
        wp.launch(
            normalize_point_momentum,
            dim=point_count,
            inputs=[
                inv_cell_volume,
                point_mass,
                point_transfer_volume,
                self.point_transfer_flags,
                point_transfer_fraction.flatten(),
                self.point_density,
                self.point_velocity,
                self.point_velocity_gradient,
            ],
            device=device,
        )

        self.transfer_quadrature = fem.ExplicitQuadrature(
            domain, points=self.point_coords, weights=point_transfer_fraction
        )

    def build_collider_matrix(
        self,
        collider_matrix: wps.BsrMatrix,
        collider_test: fem.field.TestField,
        collider_normal_field: fem.DiscreteField,
        collider_positions: wp.array[wp.vec3],
        velocity_trial: fem.field.TrialField,
        velocity_node_count: int,
        temporary_store: fem.TemporaryStore | None,
    ):
        """Map node velocities to collider nodes through the lattice points.

        Collider rows then constrain the same two-hop velocity that advects the
        particles. Particle-based collider nodes, built on the evaluation points
        of the particle quadrature passed to :meth:`compute_weights`, use their
        particle's lattice weights; grid collider nodes use the lattice weights
        at their positions ``collider_positions``. ``collider_test`` is a scalar
        test field on the collider nodes.
        """
        device = collider_positions.device
        collider_partition = collider_test.space_restriction.space_partition
        collider_node_count = collider_partition.node_count()
        collider_normals = collider_normal_field.dof_values

        domain = self.pic.domain
        if isinstance(collider_test.space.basis, fem.PointBasisSpace):
            evaluation_particle = self.pic.cell_particle_indices
            point_index = self.point_index
            point_weight = self.point_weight
        else:
            evaluation_particle = None
            node_cell = self._borrow(temporary_store, collider_node_count, int, device)
            node_coords = self._borrow(temporary_store, collider_node_count, fem.Coords, device)
            node_cell.fill_(fem.NULL_ELEMENT_INDEX)
            # The kernel stores the locations itself; the destination only satisfies interpolation at nodes
            unused = self._borrow(temporary_store, collider_node_count, float, device)
            fem.interpolate(
                node_cell_location,
                dest=unused,
                at=collider_test.space_restriction,
                dest_space=collider_test.space,
                reduction="first",
                fields={"nodal": collider_normal_field},
                values={"node_cell": node_cell, "node_coords": node_coords},
                temporary_store=temporary_store,
            )
            point_index = self._borrow(temporary_store, (collider_node_count, POINT_STENCIL_SIZE), int, device)
            point_weight = self._borrow(temporary_store, (collider_node_count, POINT_STENCIL_SIZE), float, device)
            wp.launch(
                _make_node_weight_kernel(domain),
                dim=collider_node_count,
                inputs=[
                    domain.element_arg_value(device=device),
                    domain.element_index_arg_value(device=device),
                    collider_positions,
                    node_cell,
                    node_coords,
                    self.voxel_size,
                    self._use_geometry_index,
                    point_index,
                    point_weight,
                    None,  # Only particle APIC transfers need offsets.
                    collider_normals,
                ],
                device=device,
            )

        # A Q1 node receives one eighth of each incident center's weight. Sum
        # those contributions first, then use any incident cell for the grid index.
        trial = velocity_trial
        partition = trial.space_partition

        @fem.cache.dynamic_kernel(suffix=(trial.name, domain.name))
        def fill_contact_rows(
            geo: domain.ElementArg,
            domain_index: domain.ElementIndexArg,
            field: trial.EvalArg,
            partition_arg: partition.PartitionArg,
            use_geometry_index: bool,
            space_nodes: wp.array[int],
            particles: wp.array[int],
            centers: wp.array2d[int],
            weights: wp.array2d[float],
            offsets: wp.array[int],
            columns: wp.array[int],
            values: wp.array[float],
        ):
            n, node = wp.tid()
            if offsets[n] == offsets[n + 1]:
                return
            p = n
            if particles:
                p = particles[space_nodes[n]]
            # The center corners and the local Q1 vertices both use z-fastest order.
            x = node // 9
            y = (node // 3) % 3
            z = node % 3
            q = int(-1)
            local = int(0)
            weight = float(0.0)
            for k in range(POINT_STENCIL_SIZE):
                dx = x - (k >> 2)
                dy = y - ((k >> 1) & 1)
                dz = z - (k & 1)
                if dx < 0 or dx > 1 or dy < 0 or dy > 1 or dz < 0 or dz > 1 or centers[p, k] < 0:
                    continue
                weight += weights[p, k]
                q = centers[p, k]
                local = 4 * dx + 2 * dy + dz
            col = int(-1)
            if q >= 0:
                element = q
                if not use_geometry_index:
                    element = domain.element_index(domain_index, q)
                grid_node = trial.space.topology.element_node_index(geo, field.topo_arg, element, local)
                col = partition.partition_node_index(partition_arg, grid_node)
            columns[offsets[n] + node] = col
            values[offsets[n] + node] = 0.125 * weight

        wps.bsr_set_zero(collider_matrix, rows_of_blocks=collider_node_count, cols_of_blocks=velocity_node_count)
        offsets = collider_matrix.offsets[: collider_node_count + 1]
        space_nodes = collider_partition.space_node_indices()
        wp.launch(
            count_contact_entries,
            dim=collider_node_count,
            inputs=[space_nodes, collider_normals],
            outputs=[offsets],
            device=device,
        )
        wp.utils.array_scan(offsets, offsets, inclusive=True)
        # Each particle can own at most one row. Use this bound for graph
        # replay and avoid a host readback of the active count in eager mode.
        row_bound = min(collider_node_count, point_index.shape[0])
        collider_matrix.notify_nnz_changed(nnz=row_bound * _CONTACT_NODES)
        wp.launch(
            fill_contact_rows,
            dim=(collider_node_count, _CONTACT_NODES),
            inputs=[
                domain.element_arg_value(device),
                domain.element_index_arg_value(device),
                trial.eval_arg_value(device),
                partition.partition_arg_value(device),
                self._use_geometry_index,
                space_nodes,
                evaluation_particle,
                point_index,
                point_weight,
                offsets,
            ],
            outputs=[collider_matrix.columns, collider_matrix.values],
            device=device,
        )
        wps.bsr_compress(collider_matrix, inplace=True)

    def advect_particles(
        self,
        dt: float,
        max_vel: float,
        grid_vel: fem.DiscreteField,
        particle_flags: wp.array[wp.int32],
        particle_density: wp.array[float],
        pos: wp.array[wp.vec3],
        vel: wp.array[wp.vec3],
        vel_grad: wp.array[wp.mat33],
        temporary_store: fem.TemporaryStore | None,
    ):
        """Advect particles with the grid velocity sampled at the points (two-hop G2P)."""
        device = pos.device
        point_count = self.point_count
        point_velocity = self._borrow(temporary_store, point_count, wp.vec3, device)
        point_velocity_gradient = self._borrow(temporary_store, point_count, wp.mat33, device)

        fem.interpolate(
            sample_point_velocity,
            at=self.transfer_quadrature,
            fields={"grid_vel": grid_vel},
            values={"point_velocity": point_velocity, "point_velocity_gradient": point_velocity_gradient},
            temporary_store=temporary_store,
        )
        wp.launch(
            advect_particles_from_points,
            dim=pos.shape[0],
            inputs=[
                dt,
                max_vel,
                self.point_index,
                self.point_weight,
                particle_flags,
                particle_density,
                point_velocity,
                point_velocity_gradient,
                pos,
                vel,
                vel_grad,
            ],
            device=device,
        )

    def elasticity_inputs(self, dt: float, inv_cell_volume: float) -> ElasticityInputs:
        """Bind transferred cell-point material data to the shared elastic assembly."""
        values = {
            "point_elastic_parameters": self.point_elastic_parameters,
            "point_flags": self.point_flags,
            "inv_cell_volume": inv_cell_volume,
            "dt": dt,
        }
        return ElasticityInputs(
            quadrature=self.quadrature,
            strain_rhs=cell_strain_rhs,
            compliance=cell_compliance_form,
            values={**values, "point_elastic_strain": self.point_elastic_strain},
            compliance_values=values,
        )

    def yield_parameters_inputs(self, inv_cell_volume: float, transformed: bool) -> tuple[fem.Integrand, dict]:
        """Bind cell-point material parameters to the shared yield-parameter moment assembly."""
        integrand = integrate_transformed_point_yield_parameters if transformed else integrate_point_yield_parameters
        return integrand, {
            "point_yield_parameters": self.point_yield_parameters,
            "point_flags": self.point_flags,
            "inv_cell_volume": inv_cell_volume,
        }

    def update_particles(
        self,
        dt: float,
        kinematic_update: bool,
        enable_compliance: bool,
        grid_vel: fem.DiscreteField,
        elastic_strain_delta: fem.DiscreteField,
        plastic_strain_delta: fem.DiscreteField,
        stress: fem.DiscreteField,
        particle_flags: wp.array[wp.int32],
        particle_density: wp.array[float],
        material_parameters: MaterialParameters,
        elastic_strain_prev: wp.array[wp.mat33],
        particle_Jp_prev: wp.array[float],
        particle_stress_prev: wp.array[wp.mat33],
        elastic_strain: wp.array[wp.mat33],
        particle_Jp: wp.array[float],
        particle_stress: wp.array[wp.mat33],
        temporary_store: fem.TemporaryStore | None,
    ):
        """Sample solver results at the cell centers and interpolate them back to particles.

        Velocity and gradient samples use the same interpolation weights.
        """
        device = particle_density.device
        point_count = self.point_count

        point_elastic_strain_delta = self._borrow(temporary_store, point_count, wp.mat33, device)
        point_plastic_strain_delta = self._borrow(temporary_store, point_count, wp.mat33, device)
        point_stress = self._borrow(temporary_store, point_count, wp.mat33, device)
        point_velocity_gradient = self._borrow(temporary_store, point_count, wp.mat33, device)

        fem.interpolate(
            sample_point_strain_fields,
            at=self.quadrature,
            fields={
                "grid_vel": grid_vel,
                "elastic_strain_delta": elastic_strain_delta,
                "plastic_strain_delta": plastic_strain_delta,
                "stress": stress,
            },
            values={
                "point_elastic_strain_delta": point_elastic_strain_delta,
                "point_plastic_strain_delta": point_plastic_strain_delta,
                "point_stress": point_stress,
                "point_velocity_gradient": point_velocity_gradient,
            },
            temporary_store=temporary_store,
        )

        wp.launch(
            update_particle_strains_from_points,
            dim=particle_density.shape[0],
            inputs=[
                dt,
                kinematic_update,
                enable_compliance,
                self.point_index,
                self.point_weight,
                particle_flags,
                particle_density,
                material_parameters,
                point_elastic_strain_delta,
                point_plastic_strain_delta,
                point_stress,
                point_velocity_gradient,
                elastic_strain_prev,
                particle_Jp_prev,
                particle_stress_prev,
                elastic_strain,
                particle_Jp,
                particle_stress,
            ],
            device=device,
        )


def _make_environment_cell_lookup(domain: fem.GeometryDomain):
    """Partition cell lookup within the environment (world) of a reference geometry cell."""
    cell_lookup = domain.element_partition_lookup
    environment_index = domain.element_environment_index
    multiple_environments = domain.geometry.environment_count() > 1

    @fem.cache.dynamic_func(suffix=domain.name)
    def environment_cell_lookup(domain_arg: domain.DomainArg, geometry_cell: int, pos: wp.vec3):
        if wp.static(multiple_environments):
            return cell_lookup(domain_arg, pos, environment_index(domain_arg.geo, geometry_cell))
        else:
            return cell_lookup(domain_arg, pos)

    return environment_cell_lookup


def _make_center_weight_func(domain: fem.GeometryDomain):
    """Trilinear weights onto the lattice of existing cell centers around a position in a known cell."""
    cell_lookup = _make_environment_cell_lookup(domain)
    partition_index = domain.element_partition_index

    @fem.cache.dynamic_func(suffix=domain.name)
    def center_weights(
        domain_arg: domain.DomainArg,
        own_cell: int,
        geometry_cell: int,
        x: wp.vec3,
        u: fem.Coords,
        voxel_size: float,
        use_geometry_index: bool,
        p: int,
        point_index: wp.array2d[int],
        point_weight: wp.array2d[float],
        point_offset: wp.array2d[wp.vec3],
    ):
        """Write the weights of position ``x``, at coordinates ``u`` of ``own_cell``, into row ``p``."""
        for k in range(POINT_STENCIL_SIZE):
            point_index[p, k] = -1
            point_weight[p, k] = 0.0
            if point_offset:
                point_offset[p, k] = wp.vec3(0.0)

        if own_cell == fem.NULL_ELEMENT_INDEX:
            return

        center = wp.vec3(0.5)

        # Bracket each coordinate between the center of the position's cell and
        # the center of its neighbor on the position's side.
        lo_offset = wp.vec3i(0)
        t = wp.vec3(0.0)
        for a in range(3):
            if u[a] < 0.5:
                lo_offset[a] = -1
                t[a] = u[a] + 0.5
            else:
                t[a] = u[a] - 0.5

        weight_sum = float(0.0)
        for corner in range(POINT_STENCIL_SIZE):
            w = float(1.0)
            offset = wp.vec3i(0)
            for a in range(3):
                if ((corner >> (2 - a)) & 1) == 0:
                    w *= 1.0 - t[a]
                    offset[a] = lo_offset[a]
                else:
                    w *= t[a]
                    offset[a] = lo_offset[a] + 1

            if w <= 0.0:
                continue

            cell = own_cell
            point_delta = voxel_size * (wp.vec3(float(offset[0]), float(offset[1]), float(offset[2])) + center - u)
            if offset[0] != 0 or offset[1] != 0 or offset[2] != 0:
                point_pos = x + point_delta
                point_sample = cell_lookup(domain_arg, geometry_cell, point_pos)
                if point_sample.element_index == fem.NULL_ELEMENT_INDEX:
                    continue
                # Lookups of positions in missing cells may return a neighbor's closest point
                coords_error = point_sample.element_coords - center
                if wp.max(wp.abs(coords_error)) > _POINT_COORDS_TOLERANCE:
                    continue

                cell = partition_index(domain_arg.index, point_sample.element_index)
                if cell == fem.NULL_ELEMENT_INDEX:
                    continue
                if use_geometry_index:
                    cell = point_sample.element_index

            point_index[p, corner] = cell
            point_weight[p, corner] = w
            if point_offset:
                point_offset[p, corner] = point_delta
            weight_sum += w

        if weight_sum > 0.0:
            for k in range(POINT_STENCIL_SIZE):
                point_weight[p, k] = point_weight[p, k] / weight_sum

    return center_weights


def _make_point_weight_kernel(domain: fem.GeometryDomain):
    center_weights = _make_center_weight_func(domain)
    element_index = domain.element_index

    @fem.cache.dynamic_kernel(suffix=domain.name)
    def compute_point_weights(
        cell_arg_value: domain.ElementArg,
        domain_index_arg_value: domain.ElementIndexArg,
        positions: wp.array[wp.vec3],
        particle_cell_index: wp.array[fem.ElementIndex],
        particle_coords: wp.array[fem.Coords],
        voxel_size: float,
        use_geometry_index: bool,
        point_index: wp.array2d[int],
        point_weight: wp.array2d[float],
        point_offset: wp.array2d[wp.vec3],
    ):
        p = wp.tid()
        own_cell = particle_cell_index[p]
        geometry_cell = fem.NULL_ELEMENT_INDEX
        if own_cell != fem.NULL_ELEMENT_INDEX:
            geometry_cell = element_index(domain_index_arg_value, own_cell)
            if use_geometry_index:
                own_cell = geometry_cell
        center_weights(
            domain.DomainArg(cell_arg_value, domain_index_arg_value),
            own_cell,
            geometry_cell,
            positions[p],
            particle_coords[p],
            voxel_size,
            use_geometry_index,
            p,
            point_index,
            point_weight,
            point_offset,
        )

    return compute_point_weights


def _make_node_weight_kernel(domain: fem.GeometryDomain):
    center_weights = _make_center_weight_func(domain)
    partition_index = domain.element_partition_index

    @fem.cache.dynamic_kernel(suffix=domain.name)
    def compute_node_weights(
        cell_arg_value: domain.ElementArg,
        domain_index_arg_value: domain.ElementIndexArg,
        positions: wp.array[wp.vec3],
        node_cell: wp.array[int],
        node_coords: wp.array[fem.Coords],
        voxel_size: float,
        use_geometry_index: bool,
        point_index: wp.array2d[int],
        point_weight: wp.array2d[float],
        point_offset: wp.array2d[wp.vec3],
        normals: wp.array[wp.vec3],
    ):
        """Weights of grid nodes located by :func:`node_cell_location`, which stores geometry cell indices."""
        n = wp.tid()
        if wp.length_sq(normals[n]) == 0.0:
            return
        geometry_cell = node_cell[n]
        own_cell = geometry_cell
        if geometry_cell != fem.NULL_ELEMENT_INDEX and not use_geometry_index:
            own_cell = partition_index(domain_index_arg_value, geometry_cell)
        center_weights(
            domain.DomainArg(cell_arg_value, domain_index_arg_value),
            own_cell,
            geometry_cell,
            positions[n],
            node_coords[n],
            voxel_size,
            use_geometry_index,
            n,
            point_index,
            point_weight,
            point_offset,
        )

    return compute_node_weights
