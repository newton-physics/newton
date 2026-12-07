# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import math
from typing import Any

import numpy as np
import warp as wp
import warp.fem as fem
import warp.sparse as wps
from warp.types import type_size

import newton

from ...core.reset import reset_world_selected
from .implicit_mpm_model import MaterialParameters
from .rheology_solver_kernels import YieldParamVec, project_stress

wp.set_module_options({"enable_backward": False})

USE_HENCKY_STRAIN_MEASURE = wp.constant(True)
"""Use Hencky instead of co-rotated elastic model (replaces (S - I) with log S in Hooke's law)"""

MIN_PRINCIPAL_STRAIN = wp.constant(1.0e-6 if USE_HENCKY_STRAIN_MEASURE else 1.0e-2)
"""Minimum elastic strain for the elastic model (singular value of the elastic deformation gradient)"""

MAX_PRINCIPAL_STRAIN = wp.constant(1.0e6 if USE_HENCKY_STRAIN_MEASURE else 1.0e2)
"""Maximum elastic strain for the elastic model (singular value of the elastic deformation gradient)"""

MIN_HARDENING_JP = wp.constant(0.1)
"""Minimum plastic compression ratio for the hardening law (determinant of the plastic deformation gradient)"""

MIN_JP_DELTA = wp.constant(0.01)
"""Minimum delta for the plastic deformation gradient"""

MAX_JP_DELTA = wp.constant(10.0)
"""Maximum delta for the plastic deformation gradient"""

INFINITY = wp.constant(1.0e12)
"""Value above which quantities are considered infinite"""

EPSILON = wp.constant(1.0 / INFINITY)
"""Value below which quantities are considered zero"""

_QR_TOLERANCE = wp.constant(1.0e-12)
"""Convergence tolerance for the QR eigenvalue decomposition"""

_NAN_THRESHOLD = wp.constant(1.0e16)
"""Threshold above which eigenvalue results are considered NaN/divergent"""

_EIGENVALUE_FLOOR = wp.constant(1.0e-6)
"""Eigenvalues at or below this value are treated as zero (mode is dropped)"""

GIMP_MIN_OVERLAP_FRACTION = wp.constant(1.0e-6)
"""Particle-domain overlaps with a smaller volume fraction are left out"""

vec6 = wp.types.vector(length=6, dtype=wp.float32)
mat66 = wp.types.matrix(shape=(6, 6), dtype=wp.float32)
mat63 = wp.types.matrix(shape=(6, 3), dtype=wp.float32)
mat36 = wp.types.matrix(shape=(3, 6), dtype=wp.float32)
mat13 = wp.types.matrix(shape=(1, 3), dtype=wp.float32)
mat31 = wp.types.matrix(shape=(3, 1), dtype=wp.float32)

YIELD_PARAM_LENGTH = type_size(YieldParamVec)
YieldMomentVec = wp.types.vector(length=2 * YIELD_PARAM_LENGTH, dtype=wp.float32)


@fem.integrand
def integrate_fraction(s: fem.Sample, phi: fem.Field, domain: fem.Domain, inv_cell_volume: float):
    return phi(s) * inv_cell_volume


@fem.integrand
def integrate_active_fraction(
    s: fem.Sample,
    phi: fem.Field,
    domain: fem.Domain,
    inv_cell_volume: float,
    particle_flags: wp.array[wp.int32],
):
    if ~particle_flags[s.qp_index] & newton.ParticleFlags.ACTIVE:
        return 0.0

    return phi(s) * inv_cell_volume


@fem.integrand
def integrate_particle_scalar(
    s: fem.Sample,
    phi: fem.Field,
    domain: fem.Domain,
    inv_cell_volume: float,
    particle_flags: wp.array[wp.int32],
    values: wp.array[float],
):
    """Active-particle volume integral of a per-particle scalar (one where ``values`` is null) against the
    nonnegative part of ``phi``, in cell volumes; needs generic assembly to clamp each node's shape function."""
    if ~particle_flags[s.qp_index] & newton.ParticleFlags.ACTIVE:
        return 0.0

    value = float(1.0)
    if values:
        value = values[s.qp_index]
    return wp.max(phi(s), 0.0) * value * inv_cell_volume


@fem.integrand
def integrate_mass(
    s: fem.Sample,
    phi: fem.Field,
    domain: fem.Domain,
    inv_cell_volume: float,
    particle_density: wp.array[float],
    particle_flags: wp.array[wp.int32],
):
    if ~particle_flags[s.qp_index] & newton.ParticleFlags.ACTIVE:
        return 0.0

    # Particles with density == 0 are kinematic boundary conditions: they contribute
    # infinite mass so the grid velocity at their location is prescribed.
    # This is distinct from ~ACTIVE particles (checked in advect/strain updates),
    # which are completely ignored during transfers.
    density = wp.where(particle_density[s.qp_index] > 0.0, particle_density[s.qp_index], INFINITY)
    return phi(s) * density * inv_cell_volume


@wp.kernel
def inertial_delassus_scale(
    densities: wp.array[float],
    dt_sq_over_dx_sq: float,
    scale: wp.array[float],
):
    """Inertial Delassus scale dt^2 / (rho dx^2) of a full cell [1/Pa] for each density; a unit density keeps it
    positive without positive-density material."""
    i = wp.tid()
    density = densities[i]
    if density <= 0.0:
        density = 1.0
    scale[i] = dt_sq_over_dx_sq / density


@fem.integrand
def integrate_velocity(
    s: fem.Sample,
    domain: fem.Domain,
    u: fem.Field,
    velocities: wp.array[wp.vec3],
    dt: float,
    gravity: wp.array[wp.vec3],
    particle_world: wp.array[wp.int32],
    particle_f: wp.array[wp.vec3],
    particle_inv_mass: wp.array[float],
    inv_cell_volume: float,
    particle_density: wp.array[float],
    particle_flags: wp.array[wp.int32],
):
    if ~particle_flags[s.qp_index] & newton.ParticleFlags.ACTIVE:
        return 0.0

    vel_adv = velocities[s.qp_index]
    world_idx = particle_world[s.qp_index]
    accel = gravity[world_idx]
    if particle_f:
        accel += particle_f[s.qp_index] * particle_inv_mass[s.qp_index]

    rho = particle_density[s.qp_index]
    vel_adv = wp.where(
        rho > 0.0,
        rho * (vel_adv + dt * accel),
        INFINITY * vel_adv,
    )
    return wp.dot(u(s), vel_adv) * inv_cell_volume


@fem.integrand
def integrate_velocity_apic(
    s: fem.Sample,
    domain: fem.Domain,
    u: fem.Field,
    velocity_gradients: wp.array[wp.mat33],
    inv_cell_volume: float,
    particle_density: wp.array[float],
    particle_flags: wp.array[wp.int32],
):
    if ~particle_flags[s.qp_index] & newton.ParticleFlags.ACTIVE:
        return 0.0

    # APIC velocity prediction
    node_offset = domain(fem.at_node(u, s)) - domain(s)
    vel_apic = velocity_gradients[s.qp_index] * node_offset

    rho = particle_density[s.qp_index]
    vel_adv = wp.where(rho > 0.0, rho, INFINITY) * vel_apic
    return wp.dot(u(s), vel_adv) * inv_cell_volume


@wp.kernel
def free_velocity(
    velocity_int: wp.array[wp.vec3],
    node_particle_mass: wp.array[float],
    drag: float,
    inv_mass_matrix: wp.array[float],
    velocity_avg: wp.array[wp.vec3],
):
    i = wp.tid()

    pmass = node_particle_mass[i]
    inv_particle_mass = 1.0 / (pmass + drag)

    vel = velocity_int[i] * inv_particle_mass
    inv_mass_matrix[i] = inv_particle_mass

    velocity_avg[i] = vel


@wp.func
def hardening_law(Jp: float, hardening: float):
    if hardening == 0.0:
        return 1.0

    eps = wp.log(wp.clamp(Jp, MIN_HARDENING_JP, 1.0))
    h = wp.sinh(-hardening * eps)

    return h


@wp.func
def get_elastic_parameters(
    i: int,
    material_parameters: MaterialParameters,
):
    # Hardening only affects yield parameters, not elastic stiffness.
    # This separates the elastic response from the plastic history.
    E = material_parameters.young_modulus[i]
    nu = material_parameters.poisson_ratio[i]
    d = material_parameters.damping[i]

    return wp.vec3(E, nu, d)


@wp.func
def extract_elastic_parameters(
    params_vec: wp.vec3,
):
    compliance = 1.0 / params_vec[0]
    poisson = params_vec[1]
    damping = params_vec[2]
    return compliance, poisson, damping


@wp.func
def get_yield_parameters(i: int, material_parameters: MaterialParameters, particle_Jp: float, dt: float):
    h = hardening_law(particle_Jp, material_parameters.hardening[i])

    mu = material_parameters.friction[i]

    return YieldParamVec.from_values(
        mu,
        material_parameters.yield_pressure[i] * h,
        material_parameters.tensile_yield_ratio[i],
        material_parameters.yield_stress[i] * h,
        material_parameters.dilatancy[i],
        material_parameters.viscosity[i] / dt,
    )


@fem.integrand
def integrate_elastic_parameters(
    s: fem.Sample,
    u: fem.Field,
    inv_cell_volume: float,
    material_parameters: MaterialParameters,
    particle_flags: wp.array[wp.int32],
):
    if ~particle_flags[s.qp_index] & newton.ParticleFlags.ACTIVE:
        return 0.0

    i = s.qp_index
    params_vec = get_elastic_parameters(i, material_parameters)
    return wp.dot(u(s), params_vec) * inv_cell_volume


@wp.func
def _yield_moment(
    weights: YieldMomentVec,
    i: int,
    material_parameters: MaterialParameters,
    particle_Jp: wp.array[float],
    dt: float,
):
    parameters = YieldMomentVec(1.0)
    parameters[:YIELD_PARAM_LENGTH] = get_yield_parameters(i, material_parameters, particle_Jp[i], dt)
    return wp.dot(weights, parameters)


@fem.integrand
def integrate_yield_parameters(
    s: fem.Sample,
    u: fem.Field,
    inv_cell_volume: float,
    material_parameters: MaterialParameters,
    particle_Jp: wp.array[float],
    dt: float,
    particle_flags: wp.array[wp.int32],
):
    if ~particle_flags[s.qp_index] & newton.ParticleFlags.ACTIVE:
        return 0.0
    return _yield_moment(u(s), s.qp_index, material_parameters, particle_Jp, dt) * inv_cell_volume


@fem.integrand
def integrate_transformed_yield_parameters(
    s: fem.Sample,
    u: fem.Field,
    modes: fem.Field,
    inv_cell_volume: float,
    material_parameters: MaterialParameters,
    particle_Jp: wp.array[float],
    dt: float,
    particle_flags: wp.array[wp.int32],
):
    """Weigh yield parameters by the transformed strain mode of the current test node."""
    if ~particle_flags[s.qp_index] & newton.ParticleFlags.ACTIVE:
        return 0.0

    # Discontinuous nodes are numbered by cell, so the local index selects the test node's mode.
    mode = fem.node_index(u, s) % fem.node_count(u, s)
    # Nodal test functions are one at their own node, giving the test component's direction.
    value = u(fem.at_node(u, s)) * modes(s)[mode]
    weights = wp.max(value, YieldMomentVec(0.0))
    # Apply the same shear/viscosity weights to numerators and weight sums.
    weights[2::YIELD_PARAM_LENGTH] = wp.abs(value[2::YIELD_PARAM_LENGTH])
    viscosity_weights = value[5::YIELD_PARAM_LENGTH]
    weights[5::YIELD_PARAM_LENGTH] = wp.cw_mul(viscosity_weights, viscosity_weights)
    return _yield_moment(weights, s.qp_index, material_parameters, particle_Jp, dt) * inv_cell_volume


@fem.integrand
def integrate_particle_stress(
    s: fem.Sample,
    tau: fem.Field,
    inv_cell_volume: float,
    particle_stress: wp.array[wp.mat33],
    particle_flags: wp.array[wp.int32],
):
    if ~particle_flags[s.qp_index] & newton.ParticleFlags.ACTIVE:
        return 0.0

    i = s.qp_index

    return wp.ddot(tau(s), particle_stress[i]) * inv_cell_volume


@wp.kernel
def average_elastic_parameters(
    elastic_parameters_int: wp.array[wp.vec3],
    particle_volume: wp.array[float],
    elastic_parameters_avg: wp.array[wp.vec3],
):
    i = wp.tid()
    pvol = particle_volume[i]
    elastic_parameters_avg[i] = elastic_parameters_int[i] / wp.max(pvol, EPSILON)


@fem.integrand
def advect_particles(
    s: fem.Sample,
    domain: fem.Domain,
    grid_vel: fem.Field,
    dt: float,
    max_vel: float,
    particle_flags: wp.array[wp.int32],
    particle_volume: wp.array[float],
    pos: wp.array[wp.vec3],
    vel: wp.array[wp.vec3],
    vel_grad: wp.array[wp.mat33],
):
    if ~particle_flags[s.qp_index] & newton.ParticleFlags.ACTIVE:
        return

    p_vel = grid_vel(s)
    vel_n_sq = wp.length_sq(p_vel)

    p_vel_cfl = wp.where(vel_n_sq > max_vel * max_vel, p_vel * max_vel / wp.sqrt(vel_n_sq), p_vel)

    p_vel_grad = fem.grad(grid_vel, s)

    delta_pos = dt * p_vel_cfl

    gimp_weight = s.qp_weight * fem.measure(domain, s) / particle_volume[s.qp_index]
    wp.atomic_add(pos, s.qp_index, gimp_weight * delta_pos)
    wp.atomic_add(vel, s.qp_index, gimp_weight * p_vel_cfl)
    wp.atomic_add(vel_grad, s.qp_index, gimp_weight * p_vel_grad)


@wp.func
def particle_receives_strain_update(
    i: int,
    particle_flags: wp.array[wp.int32],
    particle_density: wp.array[float],
):
    return (particle_flags[i] & newton.ParticleFlags.ACTIVE) != 0 and particle_density[i] != 0.0


@wp.func
def particle_is_binned(i: int, particle_cells: wp.array2d[int]):
    """Whether particle ``i`` lies in at least one cell."""
    for k in range(particle_cells.shape[1]):
        if particle_cells[i, k] != fem.NULL_ELEMENT_INDEX:
            return True
    return False


@fem.integrand
def update_particle_strains(
    s: fem.Sample,
    domain: fem.Domain,
    grid_vel: fem.Field,
    plastic_strain_delta: fem.Field,
    elastic_strain_delta: fem.Field,
    stress: fem.Field,
    dt: float,
    kinematic_elastic_strain: bool,
    enable_compliance: bool,
    particle_flags: wp.array[wp.int32],
    particle_density: wp.array[float],
    particle_volume: wp.array[float],
    material_parameters: MaterialParameters,
    elastic_strain_prev: wp.array[wp.mat33],
    particle_Jp_prev: wp.array[float],
    elastic_strain: wp.array[wp.mat33],
    particle_Jp: wp.array[float],
    particle_stress: wp.array[wp.mat33],
):
    # Skipped particles keep the values copied by `reset_particle_values`
    if not particle_receives_strain_update(s.qp_index, particle_flags, particle_density):
        return

    # plastic strain
    p_strain_delta = plastic_strain_delta(s)
    p_rate = wp.trace(p_strain_delta)

    delta_Jp = wp.exp(
        p_rate
        * wp.where(
            p_rate < 0.0, material_parameters.hardening_rate[s.qp_index], material_parameters.softening_rate[s.qp_index]
        )
    )
    particle_Jp_new = particle_Jp_prev[s.qp_index] * wp.clamp(delta_Jp, MIN_JP_DELTA, MAX_JP_DELTA)

    elastic_parameters_vec = get_elastic_parameters(s.qp_index, material_parameters)
    compliance, _poisson, _damping = extract_elastic_parameters(elastic_parameters_vec)
    # Without compliance, every particle keeps the rigid elastic strain
    compliance = wp.where(enable_compliance, compliance, 0.0)

    yield_parameters_vec = get_yield_parameters(s.qp_index, material_parameters, particle_Jp_new, dt)
    stress_0 = fem.SymmetricTensorMapper.value_to_dof_3d(stress(s))
    particle_stress_new = fem.SymmetricTensorMapper.dof_to_value_3d(project_stress(stress_0, yield_parameters_vec))

    # elastic strain
    prev_strain = elastic_strain_prev[s.qp_index]
    vel_grad = fem.grad(grid_vel, s)
    if kinematic_elastic_strain:
        # The particle's own strain increment, minus the plastic part, including strain the basis cannot represent
        strain_delta = dt * vel_grad - p_strain_delta
    else:
        skew = 0.5 * dt * (vel_grad - wp.transpose(vel_grad))
        strain_delta = elastic_strain_delta(s) + skew

    # The skew-symmetric part of the velocity gradient is used as a linearized
    # approximation of the finite rotation increment (matches standard deformation gradient update).
    elastic_strain_new = prev_strain + strain_delta @ prev_strain
    elastic_strain_new = project_particle_strain(elastic_strain_new, prev_strain, compliance)

    gimp_weight = s.qp_weight * fem.measure(domain, s) / particle_volume[s.qp_index]
    wp.atomic_add(particle_Jp, s.qp_index, gimp_weight * particle_Jp_new)
    wp.atomic_add(particle_stress, s.qp_index, gimp_weight * particle_stress_new)
    wp.atomic_add(elastic_strain, s.qp_index, gimp_weight * elastic_strain_new)


@wp.func
def project_particle_strain(
    F: wp.mat33,
    F_prev: wp.mat33,
    compliance: float,
):
    if compliance <= EPSILON:
        return wp.identity(n=3, dtype=float)

    _U, xi, _V = wp.svd3(F)

    if wp.min(xi) < MIN_PRINCIPAL_STRAIN or wp.max(xi) > MAX_PRINCIPAL_STRAIN:
        return F_prev  # non-recoverable, discard update

    return F


@wp.kernel
def update_particle_frames(
    dt: float,
    min_stretch: float,
    max_stretch: float,
    particle_flags: wp.array[wp.int32],
    vel_grad: wp.array[wp.mat33],
    transform_prev: wp.array[wp.mat33],
    transform: wp.array[wp.mat33],
    step_valid: wp.array[int],
):
    i = wp.tid()

    # transform, for grain-level rendering
    F_prev = transform_prev[i]

    # Inactive particles keep their frame while frozen
    if (step_valid and step_valid[0] == 0) or ~particle_flags[i] & newton.ParticleFlags.ACTIVE:
        transform[i] = F_prev
        return

    p_vel_grad = vel_grad[i]
    # dX1/dx = dX1/dX0 dX0/dx
    F = F_prev + dt * p_vel_grad @ F_prev

    # clamp eigenvalues of F
    if min_stretch >= 0.0 and max_stretch >= 0.0:
        U = wp.mat33()
        S = wp.vec3()
        V = wp.mat33()
        wp.svd3(F, U, S, V)
        S = wp.max(wp.min(S, wp.vec3(max_stretch)), wp.vec3(min_stretch))
        F = U @ wp.diag(S) @ wp.transpose(V)

    transform[i] = F


@fem.integrand
def strain_delta_form(
    s: fem.Sample,
    u: fem.Field,
    tau: fem.Field,
    dt: float,
    domain: fem.Domain,
    inv_cell_volume: float,
    particle_flags: wp.array[wp.int32],
):
    if ~particle_flags[s.qp_index] & newton.ParticleFlags.ACTIVE:
        return 0.0

    # The full strain matrix can be recovered from this divergence
    # see _symmetric_part_op in rheology_solver_kernels.py
    return fem.div(u, s) * tau(s) * (dt * inv_cell_volume)


@wp.kernel
def add_critical_strain_offset(
    eigenvectors: wp.array3d[float],
    critical_strain_offset: wp.array[float],
    unilateral_strain_offset: wp.array[float],
):
    """Add the critical packing bound of each strain mode, which only ever relaxes compression.

    The bound rotates with the strain basis like other dual vectors, then clamps to
    nonnegative values per mode. ``eigenvectors`` may be empty for an untransformed basis.
    """
    i = wp.tid()
    offset = critical_strain_offset[i]
    if eigenvectors.shape[0] > 0:
        nodes_per_element = eigenvectors.shape[1]
        element = i // nodes_per_element
        local_node = i - element * nodes_per_element
        offset = float(0.0)
        for k in range(nodes_per_element):
            offset += eigenvectors[element, local_node, k] * critical_strain_offset[element * nodes_per_element + k]
    unilateral_strain_offset[i] += wp.max(offset, 0.0)


@wp.func
def stress_strain_relationship(sig: wp.mat33, compliance: float, poisson: float):
    return (sig * (1.0 + poisson) - poisson * (wp.trace(sig) * wp.identity(n=3, dtype=float))) * compliance


@fem.integrand
def strain_rhs(
    s: fem.Sample,
    tau: fem.Field,
    elastic_parameters: fem.Field,
    elastic_strains: wp.array[wp.mat33],
    inv_cell_volume: float,
    dt: float,
    particle_flags: wp.array[wp.int32],
):
    if ~particle_flags[s.qp_index] & newton.ParticleFlags.ACTIVE:
        return 0.0

    _compliance, _poisson, damping = extract_elastic_parameters(elastic_parameters(s))
    alpha = 1.0 / (1.0 + damping / dt)

    F_prev = elastic_strains[s.qp_index]
    U_prev, xi_prev, _V_prev = wp.svd3(F_prev)

    if wp.static(USE_HENCKY_STRAIN_MEASURE):
        RlogSRt_prev = (
            U_prev @ wp.diag(wp.vec3(wp.log(xi_prev[0]), wp.log(xi_prev[1]), wp.log(xi_prev[2]))) @ wp.transpose(U_prev)
        )
        strain = alpha * wp.ddot(tau(s), RlogSRt_prev)
    else:
        RSinvRt_prev = U_prev @ wp.diag(1.0 / xi_prev) @ wp.transpose(U_prev)
        Id = wp.identity(n=3, dtype=float)
        strain = -alpha * wp.ddot(tau(s), RSinvRt_prev - Id)

    return strain * inv_cell_volume


@fem.integrand
def compliance_form(
    s: fem.Sample,
    domain: fem.Domain,
    tau: fem.Field,
    sig: fem.Field,
    elastic_parameters: fem.Field,
    elastic_strains: wp.array[wp.mat33],
    inv_cell_volume: float,
    dt: float,
    particle_flags: wp.array[wp.int32],
):
    if ~particle_flags[s.qp_index] & newton.ParticleFlags.ACTIVE:
        return 0.0

    F = elastic_strains[s.qp_index]

    compliance, poisson, damping = extract_elastic_parameters(elastic_parameters(s))
    gamma = compliance / (1.0 + damping / dt)

    U, xi, V = wp.svd3(F)
    Rt = V @ wp.transpose(U)

    if wp.static(USE_HENCKY_STRAIN_MEASURE):
        R = wp.transpose(Rt)
        return wp.ddot(Rt @ tau(s) @ R, stress_strain_relationship(Rt @ sig(s) @ R, gamma, poisson)) * inv_cell_volume
    else:
        FinvT = U @ wp.diag(1.0 / xi) @ wp.transpose(V)
        return (
            wp.ddot(Rt @ tau(s) @ FinvT, stress_strain_relationship(Rt @ sig(s) @ FinvT, gamma, poisson))
            * inv_cell_volume
        )


@fem.integrand
def collision_weight_field(
    s: fem.Sample,
    normal: fem.Field,
    trial: fem.Field,
):
    n = normal(s)
    if wp.length_sq(n) == 0.0:
        # invalid normal, contact is disabled
        return 0.0

    return trial(s)


@fem.integrand
def mass_form(
    s: fem.Sample,
    p: fem.Field,
    q: fem.Field,
    inv_cell_volume: float,
    particle_flags: wp.array[wp.int32],
):
    if ~particle_flags[s.qp_index] & newton.ParticleFlags.ACTIVE:
        return 0.0

    return p(s) * q(s) * inv_cell_volume


@wp.kernel(module="unique", module_options={"max_unroll": 4, "enable_backward": False})
def compute_nodal_diagonalization(
    offsets: wp.array[int],
    columns: wp.array[int],
    values: wp.array[Any],
    ones: wp.array2d[float],
    diagonal_mass: wp.array2d[float],
    basis_transform: wp.array3d[float],
    stress_transform: wp.array3d[float],
):
    """Orthogonalize supported nodal mass blocks without changing reference P1d/Q1d cells.

    Outputs the test transform R, its dual coefficient transform on the
    supported subspace, and diagonal mass. Supported modes stay closest to the
    nodal axes; singular blocks orthogonalize projected nodal axes. Each mode is
    scaled so the unit field has unit coefficients, keeping yield bounds in
    physical units in partially filled cells.
    """
    row = wp.tid()
    diag_index = wps.bsr_block_index(row, row, offsets, columns)
    transform = values.dtype(0.0)
    coefficient_transform = values.dtype(0.0)
    scales = type(transform[0])(1.0)

    if diag_index != -1:
        mass = values[diag_index]
        # A uniform spectral shift avoids singular QR pivots without changing
        # eigenvectors or regularizing the mass used by the solve.
        shift = _EIGENVALUE_FLOOR
        shifted_mass = mass + wp.identity(n=scales.length, dtype=float) * shift
        scales, modes = fem.linalg.symmetric_eigenvalues_qr(shifted_mass, _QR_TOLERANCE)
        scales -= type(scales)(shift)
        if not (wp.ddot(modes, modes) < _NAN_THRESHOLD and wp.length_sq(scales) < _NAN_THRESHOLD):
            scales = wp.get_diag(mass)
            modes = wp.identity(n=scales.length, dtype=float)

        full_rank = wp.min(scales) > _EIGENVALUE_FLOOR

        reference_mass = 1.0 / float(scales.length)
        active_count = int(scales.length)
        test_scales = type(scales)(0.0)
        coefficient_scales = type(scales)(0.0)
        for k in range(scales.length):
            if scales[k] > _EIGENVALUE_FLOOR:
                test_scales[k] = wp.sqrt(reference_mass / scales[k])
                coefficient_scales[k] = 1.0 / test_scales[k]
            else:
                active_count -= 1
        completion = values.dtype(0.0)
        if not full_rank and active_count > 0:
            # The projector is independent of arbitrary rotations of null eigenvectors.
            projector = values.dtype(0.0)
            for k in range(scales.length):
                if scales[k] > _EIGENVALUE_FLOOR:
                    projector += wp.outer(modes[k], modes[k])
            for i in range(active_count):
                diagonal = wp.get_diag(projector)
                pivot = int(wp.argmax(diagonal))
                # Resolve roundoff-level pivot ties in nodal order.
                pivot_tolerance = wp.static(32.0 * float(np.finfo(np.float32).eps)) * float(scales.length)
                for j in range(pivot):
                    if diagonal[j] >= diagonal[pivot] - pivot_tolerance:
                        pivot = j
                        break
                direction = wp.normalize(projector[:, pivot])
                completion[:, i] = direction
                projector -= wp.outer(direction, direction)
        for i in range(active_count):
            coordinates = modes[:, i]
            if not full_rank:
                coordinates = modes * completion[:, i]
            transform[i] = wp.cw_mul(coordinates, test_scales) * modes
            coefficient_transform[i] = wp.cw_mul(coordinates, coefficient_scales) * modes

        for k in range(scales.length):
            if k >= active_count:
                scales[k] = 1.0
            else:
                mean = float(0.0)
                norm_sq = float(0.0)
                for j in range(scales.length):
                    mean += transform[k, j] * ones[row, j]
                    norm_sq += transform[k, j] * transform[k, j]
                # Rescaling keeps modes orthogonal. Give the unit field unit coefficients, and
                # zero-mean modes unit nodal norm, so yield bounds stay in physical units.
                row_scale = wp.max(wp.abs(mean) / reference_mass, 1.0 / wp.sqrt(norm_sq))
                scales[k] = reference_mass * row_scale * row_scale
                orientation = wp.where(mean < 0.0, -1.0, 1.0)
                for j in range(scales.length):
                    transform[k, j] *= orientation * row_scale
                    coefficient_transform[k, j] *= orientation / row_scale

    for k in range(scales.length):
        diagonal_mass[row, k] = scales[k]
        for j in range(scales.length):
            basis_transform[row, k, j] = transform[k, j]
            stress_transform[row, k, j] = coefficient_transform[k, j]


@wp.kernel(module="unique")
def rotate_matrix_rows(
    eigenvectors: wp.array3d[float],
    mat_offsets: wp.array[int],
    mat_columns: wp.array[int],
    mat_row_counts: wp.array[int],
    mat_values: wp.array[Any],
    mat_values_out: wp.array[Any],
):
    block = wp.tid()

    nodes_per_elt = eigenvectors.shape[1]
    node_count = eigenvectors.shape[0] * nodes_per_elt

    row = wps.bsr_row_index(mat_offsets, node_count, block, mat_row_counts)
    if row == -1:
        return

    col = mat_columns[block]

    element = row // nodes_per_elt
    elt_node = row - element * nodes_per_elt

    ev = eigenvectors[element]
    val = mat_values.dtype(0.0)
    for k in range(nodes_per_elt):
        row_k = element * nodes_per_elt + k
        block_k = wps.bsr_block_index(row_k, col, mat_offsets, mat_columns, mat_row_counts)
        if block_k != -1:
            val += ev[elt_node, k] * mat_values[block_k]

    mat_values_out[block] = val


def make_rotate_vectors(nodes_per_element: int):
    @fem.cache.dynamic_kernel(suffix=nodes_per_element, kernel_options={"enable_mathdx_gemm": False})
    def rotate_vectors(
        eigenvectors: wp.array3d[float],
        stress_transform: wp.array3d[float],
        strain_rhs: wp.array2d[float],
        stress: wp.array2d[float],
        unilateral_strain_offset: wp.array2d[float],
    ):
        elem = wp.tid()
        ev = wp.tile_load(eigenvectors[elem], shape=(nodes_per_element, nodes_per_element))

        strain_rhs_tile = wp.tile_load(strain_rhs, shape=(nodes_per_element, 6), offset=(elem * nodes_per_element, 0))
        rotated_strain_rhs = wp.tile_matmul(ev, strain_rhs_tile)
        wp.tile_store(strain_rhs, rotated_strain_rhs, offset=(elem * nodes_per_element, 0))

        stress_tile = wp.tile_load(stress, shape=(nodes_per_element, 6), offset=(elem * nodes_per_element, 0))
        stress_basis = wp.tile_load(stress_transform[elem], shape=(nodes_per_element, nodes_per_element))
        rotated_stress = wp.tile_matmul(stress_basis, stress_tile)
        wp.tile_store(stress, rotated_stress, offset=(elem * nodes_per_element, 0))

        unilateral_strain_offset_tile = wp.tile_load(
            unilateral_strain_offset, shape=(nodes_per_element, 1), offset=(elem * nodes_per_element, 0)
        )
        rotated_unilateral_strain_offset = wp.tile_matmul(ev, unilateral_strain_offset_tile)
        wp.tile_store(unilateral_strain_offset, rotated_unilateral_strain_offset, offset=(elem * nodes_per_element, 0))

    return rotate_vectors


def make_inverse_rotate_vectors(nodes_per_element: int):
    @fem.cache.dynamic_kernel(suffix=nodes_per_element)
    def inverse_rotate_vectors(
        eigenvectors: wp.array3d[float],
        plastic_strain: wp.array2d[float],
        elastic_strain: wp.array2d[float],
        stress: wp.array2d[float],
    ):
        elem = wp.tid()

        ev_t = wp.tile_transpose(wp.tile_load(eigenvectors[elem], shape=(nodes_per_element, nodes_per_element)))

        stress_tile = wp.tile_load(stress, shape=(nodes_per_element, 6), offset=(elem * nodes_per_element, 0))
        rotated_stress = wp.tile_matmul(ev_t, stress_tile)
        wp.tile_store(stress, rotated_stress, offset=(elem * nodes_per_element, 0))

        plastic_strain_tile = wp.tile_load(
            plastic_strain, shape=(nodes_per_element, 6), offset=(elem * nodes_per_element, 0)
        )
        rotated_plastic_strain = wp.tile_matmul(ev_t, plastic_strain_tile)
        wp.tile_store(plastic_strain, rotated_plastic_strain, offset=(elem * nodes_per_element, 0))

        elastic_strain_tile = wp.tile_load(
            elastic_strain, shape=(nodes_per_element, 6), offset=(elem * nodes_per_element, 0)
        )
        rotated_elastic_strain = wp.tile_matmul(ev_t, elastic_strain_tile)
        wp.tile_store(elastic_strain, rotated_elastic_strain, offset=(elem * nodes_per_element, 0))

    return inverse_rotate_vectors


@wp.kernel(module="unique")
def inverse_scale_vector(weights: wp.array2d[float], vector: wp.array2d[float]):
    node, component = wp.tid()
    scale = weights[node, component]
    vector[node, component] = wp.where(scale == 0.0, 0.0, vector[node, component] / scale)


@wp.kernel
def inverse_scale_sym_tensor(
    eigenvalues: wp.array[float],
    vector: wp.array[vec6],
):
    node = wp.tid()

    # Symmetric tensor norm is orthonormal to sig:tau/2
    scale = eigenvalues[node] * 2.0

    vector[node] = wp.where(scale == 0.0, vec6(0.0), vector[node] / scale)


@wp.kernel(module="unique")
def rotate_matrix_columns(
    eigenvectors: wp.array3d[float],
    mat_offsets: wp.array[int],
    mat_columns: wp.array[int],
    mat_row_counts: wp.array[int],
    mat_values: wp.array[Any],
    mat_values_out: wp.array[Any],
):
    block = wp.tid()

    nodes_per_elt = eigenvectors.shape[1]
    node_count = eigenvectors.shape[0] * nodes_per_elt

    row = wps.bsr_row_index(mat_offsets, node_count, block, mat_row_counts)
    if row == -1:
        return

    col = mat_columns[block]

    nodes_per_elt = eigenvectors.shape[1]
    element = col // nodes_per_elt
    elt_node = col - element * nodes_per_elt

    ev = eigenvectors[element]
    val = mat_values.dtype(0.0)
    for k in range(nodes_per_elt):
        col_k = element * nodes_per_elt + k
        block_k = wps.bsr_block_index(row, col_k, mat_offsets, mat_columns, mat_row_counts)
        if block_k != -1:
            val += ev[elt_node, k] * mat_values[block_k]

    mat_values_out[block] = val


@wp.kernel
def compute_bounds(
    pos: wp.array[wp.vec3],
    particle_flags: wp.array[wp.int32],
    lower_bounds: wp.array[wp.vec3],
    upper_bounds: wp.array[wp.vec3],
):
    block_id, lane = wp.tid()
    i = block_id * wp.block_dim() + lane

    # pad with +- inf for min/max
    # tile_min scalar only, so separate components
    # no tile_atomic_min yet, extract first and use lane 0

    if i >= pos.shape[0]:
        valid = False
    elif ~particle_flags[i] & newton.ParticleFlags.ACTIVE:
        valid = False
    else:
        valid = True

    if valid:
        p = pos[i]
        min_x = p[0]
        min_y = p[1]
        min_z = p[2]
        max_x = p[0]
        max_y = p[1]
        max_z = p[2]
    else:
        min_x = INFINITY
        min_y = INFINITY
        min_z = INFINITY
        max_x = -INFINITY
        max_y = -INFINITY
        max_z = -INFINITY

    tile_min_x = wp.tile_min(wp.tile(min_x))[0]
    tile_max_x = wp.tile_max(wp.tile(max_x))[0]
    tile_min_y = wp.tile_min(wp.tile(min_y))[0]
    tile_max_y = wp.tile_max(wp.tile(max_y))[0]
    tile_min_z = wp.tile_min(wp.tile(min_z))[0]
    tile_max_z = wp.tile_max(wp.tile(max_z))[0]
    tile_min = wp.vec3(tile_min_x, tile_min_y, tile_min_z)
    tile_max = wp.vec3(tile_max_x, tile_max_y, tile_max_z)
    if lane == 0:
        wp.atomic_min(lower_bounds, 0, tile_min)
        wp.atomic_max(upper_bounds, 0, tile_max)


@wp.kernel
def build_active_particle_mask(
    particle_q: wp.array[wp.vec3],
    particle_flags: wp.array[wp.int32],
    point_mask: wp.array[wp.int32],
):
    particle_index = wp.tid()
    position = particle_q[particle_index]
    position_is_finite = wp.isfinite(position[0]) and wp.isfinite(position[1]) and wp.isfinite(position[2])
    point_mask[particle_index] = wp.where(
        (particle_flags[particle_index] & newton.ParticleFlags.ACTIVE) != 0 and position_is_finite,
        wp.int32(1),
        wp.int32(0),
    )


@wp.kernel
def count_particle_working_set(
    mask: wp.array[int],
    offsets: wp.array[int],
    capacity: int,
    stride: int,
    count: wp.array[int],
    overflow: wp.array[int],
):
    """Retain the required pool size and reject every point on overflow."""
    last = mask.shape[0] - 1
    size = (offsets[last] + mask[last]) * stride
    count[0] = size
    if size > capacity:
        overflow[0] = wp.max(overflow[0], size)


@wp.kernel
def compact_particle_indices(
    mask: wp.array[int],
    offsets: wp.array[int],
    count: wp.array[int],
    indices: wp.array[int],
    stride: int,
):
    particle = wp.tid()
    if count[0] <= indices.shape[0] * stride and mask[particle] != 0:
        indices[offsets[particle]] = particle


@wp.kernel
def update_particle_page_mask(
    positions: wp.array[wp.vec3],
    flags: wp.array[int],
    page_size: int,
    mask: wp.array[int],
    page_mask: wp.array[int],
    changed: wp.array[int],
):
    """Request an original-ID page whenever any eligible lane is active."""
    page = wp.tid()
    requested = int(0)
    for lane in range(page_size):
        particle = page * page_size + lane
        if particle < positions.shape[0]:
            x = positions[particle]
            active = int(
                (flags[particle] & newton.ParticleFlags.ACTIVE) != 0
                and wp.isfinite(x[0])
                and wp.isfinite(x[1])
                and wp.isfinite(x[2])
            )
            mask[particle] = active
            requested |= active
    if page_mask[page] != requested:
        wp.atomic_max(changed, 0, 1)
    page_mask[page] = requested


@wp.kernel
def expand_particle_pages(
    pages: wp.array[int],
    count: wp.array[int],
    page_size: int,
    particle_count: int,
    indices: wp.array[int],
):
    """Expand resident pages without assigning padded or absent lanes a particle ID."""
    slot = wp.tid()
    particle = int(-1)
    if count[0] <= indices.shape[0] and slot < count[0]:
        candidate = pages[slot // page_size] * page_size + slot % page_size
        if candidate >= 0 and candidate < particle_count:
            particle = candidate
    indices[slot] = particle


@wp.kernel
def gather_particle_working_set(
    particle_q: wp.array[wp.vec3],
    particle_flags: wp.array[int],
    particle_volume: wp.array[float],
    particle_environment: wp.array[int],
    indices: wp.array[int],
    mask: wp.array[int],
    count: wp.array[int],
    overflow: wp.array[int],
    positions: wp.array[wp.vec3],
    flags: wp.array[int],
    volumes: wp.array[float],
    environments: wp.array[int],
):
    slot = wp.tid()
    particle = int(-1)
    if overflow[0] == 0 and slot < count[0] and count[0] <= indices.shape[0]:
        particle = indices[slot]
    if particle >= 0 and particle < particle_q.shape[0] and mask[particle] != 0:
        positions[slot] = particle_q[particle]
        flags[slot] = particle_flags[particle]
        volumes[slot] = particle_volume[particle]
        if particle_environment:
            environments[slot] = particle_environment[particle]
    else:
        positions[slot] = wp.vec3(0.0)
        flags[slot] = 0
        volumes[slot] = 0.0
        if environments:
            environments[slot] = 0


@wp.kernel
def restore_particle_quadrature_indices(
    indices: wp.array[int],
    sorted_indices: wp.array[int],
    particle_count: int,
):
    """Map compact evaluation slots back to persistent global particle IDs."""
    slot = wp.tid()
    compact_index = sorted_indices[slot]
    if compact_index != fem.NULL_QP_INDEX:
        particle = int(-1)
        if compact_index >= 0 and compact_index < indices.shape[0]:
            particle = indices[compact_index]
        sorted_indices[slot] = wp.where(particle >= 0 and particle < particle_count, particle, fem.NULL_QP_INDEX)


@wp.kernel
def scatter_particle_cell_indices(
    indices: wp.array[int],
    flags: wp.array[int],
    compact_cells: wp.array[int],
    particle_cells: wp.array[int],
):
    slot = wp.tid()
    particle = indices[slot]
    if flags[slot] & newton.ParticleFlags.ACTIVE and particle >= 0 and particle < particle_cells.shape[0]:
        particle_cells[particle] = compact_cells[slot]


@wp.kernel
def record_volume_rebuild_status(status: wp.array[wp.uint32], accumulated_status: wp.array[wp.uint32]):
    """Retain and report rebuild failures without a host synchronization."""
    rebuild_status = status[0]
    new_status = rebuild_status & ~accumulated_status[0]
    if new_status != wp.uint32(0):
        accumulated_status[0] = accumulated_status[0] | rebuild_status
        wp.printf("Warning: Implicit MPM sparse grid rebuild failed with status %u.\n", rebuild_status)


@wp.kernel
def reset_mpm_particle_history(
    particle_world: wp.array[wp.int32],
    world_mask: wp.array[wp.bool],
    world_count: int,
    initial_particle_Jp: wp.array[float],
    particle_elastic_strain: wp.array[wp.mat33],
    particle_transform: wp.array[wp.mat33],
    particle_qd_grad: wp.array[wp.mat33],
    particle_stress: wp.array[wp.mat33],
    particle_Jp: wp.array[float],
):
    """Reset implicit MPM history for selected local or shared particles."""
    particle_index = wp.tid()
    world = particle_world[particle_index]
    if reset_world_selected(world, world_mask, world_count):
        identity = wp.identity(n=3, dtype=float)
        particle_elastic_strain[particle_index] = identity
        particle_transform[particle_index] = identity
        particle_qd_grad[particle_index] = wp.mat33(0.0)
        particle_stress[particle_index] = wp.mat33(0.0)
        particle_Jp[particle_index] = initial_particle_Jp[particle_index]


@wp.kernel
def reset_mpm_collider_history(
    body_world: wp.array[wp.int32],
    world_mask: wp.array[wp.bool],
    world_count: int,
    body_q: wp.array[wp.transform],
    body_q_prev: wp.array[wp.transform],
):
    """Refresh previous collider poses for selected local or shared bodies."""
    body_index = wp.tid()
    world = body_world[body_index]
    if reset_world_selected(world, world_mask, world_count):
        body_q_prev[body_index] = body_q[body_index]


@wp.kernel(module="unique")
def reset_mpm_point_warmstart(
    particle_world: wp.array[wp.int32],
    world_mask: wp.array[wp.bool],
    world_count: int,
    values: wp.array[Any],
):
    """Clear particle-backed warm starts for selected local or shared particles."""
    particle_index = wp.tid()
    world = particle_world[particle_index]
    if reset_world_selected(world, world_mask, world_count):
        values[particle_index] = values.dtype(0.0)


wp.overload(reset_mpm_point_warmstart, {"values": wp.array[wp.vec3]})
wp.overload(reset_mpm_point_warmstart, {"values": wp.array[vec6]})


@wp.kernel(module="unique")
def reset_mpm_grid_warmstart(
    world_mask: wp.array[wp.bool],
    world_count: int,
    environment_offsets: wp.array[int],
    environment_node_indices: wp.array[int],
    values: wp.array[Any],
):
    """Clear whole-space warm-start values for selected environments."""
    partition_index = wp.tid()
    if partition_index >= environment_offsets[world_count]:
        return

    environment = wp.lower_bound(environment_offsets, partition_index + 1) - 1
    if environment >= 0 and environment < world_count and world_mask[environment]:
        space_node_index = environment_node_indices[partition_index]
        if space_node_index >= 0 and space_node_index < values.shape[0]:
            values[space_node_index] = values.dtype(0.0)


wp.overload(reset_mpm_grid_warmstart, {"values": wp.array[wp.vec3]})
wp.overload(reset_mpm_grid_warmstart, {"values": wp.array[vec6]})


NODE_KEY_SENTINEL = wp.constant(wp.int64(0x7FFFFFFFFFFFFFFF))
"""Key of nodes that have no lattice key; it sorts last and matches no saved node."""


@wp.func
def lattice_node_key(position: wp.vec3, inv_half_voxel: float, environment: int):
    """Key a grid node by its environment and its coordinates on the half-voxel lattice."""
    if position[0] == fem.OUTSIDE or environment < 0 or environment >= 32768:
        return NODE_KEY_SENTINEL
    key = wp.int64(environment)
    for axis in range(3):
        scaled = position[axis] * inv_half_voxel
        coord = int(wp.round(scaled))
        # Nodes off the lattice, or beyond 16-bit coordinates, keep a cold start.
        if wp.abs(scaled - float(coord)) > 0.25 or coord < -32768 or coord > 32767:
            return NODE_KEY_SENTINEL
        key = key * wp.int64(65536) + wp.int64(coord + 32768)
    return key


@wp.kernel
def compute_lattice_node_keys(
    positions: wp.array[wp.vec3],
    environment_offsets: wp.array[int],
    inv_half_voxel: float,
    keys: wp.array[wp.int64],
    nodes: wp.array[int],
):
    i = wp.tid()
    environment = int(0)
    if environment_offsets:
        environment = wp.lower_bound(environment_offsets, i + 1) - 1
    keys[i] = lattice_node_key(positions[i], inv_half_voxel, environment)
    nodes[i] = i


@wp.kernel
def gather_sorted_node_values(sorted_nodes: wp.array[int], values: wp.array[wp.vec3], sorted_values: wp.array[wp.vec3]):
    j = wp.tid()
    sorted_values[j] = values[sorted_nodes[j]]


@wp.kernel
def load_values_by_lattice_key(
    positions: wp.array[wp.vec3],
    environment_offsets: wp.array[int],
    inv_half_voxel: float,
    saved_keys: wp.array[wp.int64],
    saved_values: wp.array[wp.vec3],
    saved_count: int,
    values: wp.array[wp.vec3],
):
    """Warm-start nodes from the saved node with the same lattice key, or zero."""
    i = wp.tid()
    environment = int(0)
    if environment_offsets:
        environment = wp.lower_bound(environment_offsets, i + 1) - 1
    key = lattice_node_key(positions[i], inv_half_voxel, environment)
    value = wp.vec3(0.0)
    if key != NODE_KEY_SENTINEL:
        j = wp.lower_bound(saved_keys, 0, saved_count, key)
        if j < saved_count and saved_keys[j] == key:
            value = saved_values[j]
    values[i] = value


@wp.kernel
def reset_values_by_lattice_key(
    world_mask: wp.array[wp.bool],
    world_count: int,
    saved_keys: wp.array[wp.int64],
    saved_values: wp.array[wp.vec3],
):
    """Clear saved values of selected environments, keeping keys sorted."""
    j = wp.tid()
    key = saved_keys[j]
    if key != NODE_KEY_SENTINEL:
        environment = int(key // wp.int64(281474976710656))
        if environment < world_count and world_mask[environment]:
            saved_values[j] = wp.vec3(0.0)


@wp.kernel
def pad_voxels(particle_q: wp.array[wp.vec3i], padded_q: wp.array4d[wp.vec3i]):
    pid = wp.tid()

    for i in range(3):
        for j in range(3):
            for k in range(3):
                padded_q[pid, i, j, k] = particle_q[pid] + wp.vec3i(i - 1, j - 1, k - 1)


@wp.func
def positive_modn(x: int, n: int):
    return (x % n + n) % n


def _rebuild_capacity(
    particle_q,
    voxel_size,
    ratio: float,
    max_active_voxels: int,
    point_mask=None,
    *,
    point_environment=None,
    environment_count: int | None = None,
    guard_cells: int = 3,
    temporary_store=None,
    max_leaf_node_count: int = -1,
    max_lower_node_count: int = -1,
    max_upper_node_count: int = -1,
) -> dict[str, int]:
    """Estimate rebuildable-volume capacities (active voxels + NanoVDB node counts).

    Automatic leaf-node storage reserves ``max_active_voxels`` entries. The
    lower/upper internal nodes each span 16x and 32x more cells, so their counts
    are typically small; automatic capacities are estimated from one throwaway
    build of the current particles scaled by ``ratio`` for spreading headroom.
    Explicit node capacities allow applications with known spatial bounds to
    budget each NanoVDB hierarchy level independently. Rebuild status reports
    when any reserved capacity is exceeded.
    """
    if point_environment is None:
        initial = wp.Volume.allocate_by_voxels(
            voxel_points=particle_q,
            voxel_size=voxel_size,
            point_mask=point_mask,
        )
        ijk = initial.get_voxels().numpy()
    else:
        if environment_count is None:
            raise ValueError("environment_count is required with point_environment")
        # This setup-only estimate already downloads the resulting voxel list.
        # A non-rebuildable Nanogrid cannot represent an entirely sleeping bed.
        if particle_q.shape[0] == 0 or (point_mask is not None and not np.any(point_mask.numpy())):
            ijk = np.empty((0, 3), dtype=np.int32)
        else:
            initial = fem.Nanogrid.from_environment_voxels(
                particle_q,
                point_environment,
                environment_count,
                point_mask=point_mask,
                guard_cells=guard_cells,
                voxel_size=voxel_size,
                temporary_store=temporary_store,
                device=particle_q.device,
            )
            ijk = initial.cell_grid.get_voxels().numpy()

    if ijk.shape[0] == 0:
        automatic_lower = min(max_active_voxels, 8)
        automatic_upper = min(max_active_voxels, 4)
    else:
        lower = np.unique(np.floor_divide(ijk, 8 * 16), axis=0).shape[0]
        upper = np.unique(np.floor_divide(ijk, 8 * 16 * 32), axis=0).shape[0]
        automatic_lower = min(max_active_voxels, max(8, math.ceil(lower * ratio)))
        automatic_upper = min(max_active_voxels, max(4, math.ceil(upper * ratio)))

    leaf_capacity = max_active_voxels if max_leaf_node_count == -1 else max_leaf_node_count
    lower_capacity = min(automatic_lower, leaf_capacity) if max_lower_node_count == -1 else max_lower_node_count
    upper_capacity = min(automatic_upper, lower_capacity) if max_upper_node_count == -1 else max_upper_node_count

    if not upper_capacity <= lower_capacity <= leaf_capacity <= max_active_voxels:
        raise ValueError(
            "Implicit MPM sparse-grid capacity hierarchy must satisfy "
            "max_upper_node_count <= max_lower_node_count <= max_leaf_node_count "
            "<= max_active_cell_count after resolving automatic values; got "
            f"{upper_capacity} <= {lower_capacity} <= {leaf_capacity} <= {max_active_voxels}."
        )

    return {
        "max_active_voxels": max_active_voxels,
        "max_leaf_nodes": leaf_capacity,
        "max_lower_nodes": lower_capacity,
        "max_upper_nodes": upper_capacity,
    }


def allocate_by_voxels(
    particle_q,
    voxel_size,
    padding_voxels: int = 0,
    rebuildable: bool = False,
    max_active_voxels: int | None = None,
    capacity_ratio: float = 16.0,
    status=None,
    point_mask=None,
    max_leaf_node_count: int = -1,
    max_lower_node_count: int = -1,
    max_upper_node_count: int = -1,
):
    if rebuildable:
        # Persistent capacity-sized volume refreshed in place each step so the sparse
        # grid build is CUDA-graph-capturable. Padding is unsupported here.
        capacity = max_active_voxels if max_active_voxels and max_active_voxels > 0 else particle_q.shape[0]
        kwargs = _rebuild_capacity(
            particle_q,
            voxel_size,
            capacity_ratio,
            capacity,
            point_mask=point_mask,
            max_leaf_node_count=max_leaf_node_count,
            max_lower_node_count=max_lower_node_count,
            max_upper_node_count=max_upper_node_count,
        )
        if status is not None:
            kwargs["status"] = status
        if point_mask is not None:
            kwargs["point_mask"] = point_mask
        return wp.Volume.allocate_by_voxels(
            voxel_points=particle_q,
            voxel_size=voxel_size,
            rebuildable=True,
            **kwargs,
        )

    volume = wp.Volume.allocate_by_voxels(
        voxel_points=particle_q.flatten(),
        voxel_size=voxel_size,
        point_mask=point_mask,
    )

    for _pad_i in range(padding_voxels):
        voxel_count = volume.get_voxel_count()
        if voxel_count == 0:
            break
        voxels = wp.empty((voxel_count,), dtype=wp.vec3i)
        volume.get_voxels(voxels)

        padded_voxels = wp.zeros((voxels.shape[0], 3, 3, 3), dtype=wp.vec3i)
        wp.launch(pad_voxels, voxels.shape[0], (voxels, padded_voxels))

        volume = wp.Volume.allocate_by_voxels(
            voxel_points=padded_voxels.flatten(),
            voxel_size=voxel_size,
        )

    return volume


def voxel_coordinates(
    particle_q: wp.array[wp.vec3],
    voxel_size: float,
    padding_voxels: int = 0,
    *,
    point_mask: "wp.array[wp.int32] | None" = None,
) -> wp.array[wp.vec3i]:
    if particle_q.shape[0] == 0:
        return wp.empty(0, dtype=wp.vec3i, device=particle_q.device)

    volume = allocate_by_voxels(particle_q, voxel_size, padding_voxels=padding_voxels, point_mask=point_mask)
    voxels = wp.empty(volume.get_voxel_count(), dtype=wp.vec3i, device=particle_q.device)
    volume.get_voxels(voxels)
    return voxels


@wp.kernel
def node_color(
    space_node_indices: wp.array[int],
    stencil_size: int,
    voxels: wp.array[wp.vec3i],
    node_env_offsets: wp.array[int],
    env_offsets: wp.array[wp.vec3i],
    res: wp.vec3i,
    colors: wp.array[int],
    color_indices: wp.array[int],
):
    nid = wp.tid()
    vid = space_node_indices[nid]

    if vid == fem.NULL_NODE_INDEX:
        colors[nid] = _NULL_COLOR
        color_indices[nid] = nid
        return

    if voxels:
        c = voxels[vid]
        if node_env_offsets:
            # Color environment-local coordinates so every environment sweeps its nodes in the same order.
            c -= env_offsets[wp.lower_bound(node_env_offsets, nid + 1) - 1]
    else:
        c = fem.Grid3D.get_cell(res, vid)

    colors[nid] = (
        positive_modn(c[0], stencil_size) * stencil_size * stencil_size
        + positive_modn(c[1], stencil_size) * stencil_size
        + positive_modn(c[2], stencil_size)
    )
    color_indices[nid] = nid


def make_cell_color_kernel(geo_partition: fem.GeometryPartition):
    @fem.cache.dynamic_kernel(geo_partition.name)
    def cell_color(
        partition_arg: geo_partition.CellArg,
        stencil_size: int,
        voxels: wp.array[wp.vec3i],
        voxel_envs: wp.array[int],
        env_offsets: wp.array[wp.vec3i],
        res: wp.vec3i,
        colors: wp.array[int],
        color_indices: wp.array[int],
    ):
        pid = wp.tid()

        cell = geo_partition.cell_index(partition_arg, pid)
        if cell == -1:
            colors[pid] = _NULL_COLOR
            color_indices[pid] = pid
            return

        if voxels:
            # Color environment-local coordinates so every environment sweeps its cells in the same order.
            c = voxels[cell] - env_offsets[voxel_envs[cell]]
        else:
            c = fem.Grid3D.get_cell(res, cell)

        colors[pid] = (
            positive_modn(c[0], stencil_size) * stencil_size * stencil_size
            + positive_modn(c[1], stencil_size) * stencil_size
            + positive_modn(c[2], stencil_size)
        )
        color_indices[pid] = pid

    return cell_color


@wp.kernel
def fill_uniform_color_block_indices(
    nodes_per_element: int,
    color_indices: wp.array2d[int],
):
    i = wp.tid()
    elem_idx = color_indices[0, i]
    color_indices[0, i] = elem_idx * nodes_per_element
    color_indices[1, i] = (elem_idx + 1) * nodes_per_element


def make_discontinuous_color_block_indices_kernel(
    geo_partition: fem.GeometryPartition, space_partition: fem.SpacePartition
):
    @fem.cache.dynamic_kernel((geo_partition.name, space_partition.name))
    def fill_discontinuous_color_block_indices(
        cell_arg: geo_partition.CellArg,
        partition_arg: space_partition.PartitionArg,
        nodes_per_element: int,
        color_indices: wp.array2d[int],
    ):
        # A discontinuous cell's nodes stay contiguous in the partition, which
        # may order them by environment.
        i = wp.tid()
        elem_idx = color_indices[0, i]
        cell = geo_partition.cell_index(cell_arg, elem_idx)
        first = fem.NULL_NODE_INDEX
        if cell != -1:
            first = space_partition.partition_node_index(partition_arg, cell * nodes_per_element)
        if first == fem.NULL_NODE_INDEX:
            color_indices[0, i] = 0
            color_indices[1, i] = 0
            return
        color_indices[0, i] = first
        color_indices[1, i] = first + nodes_per_element

    return fill_discontinuous_color_block_indices


def make_dynamic_color_block_indices_kernel(
    geo_partition: fem.GeometryPartition, space_partition: fem.SpacePartition, domain_indices: bool
):
    @fem.cache.dynamic_kernel((geo_partition.name, space_partition.name, domain_indices))
    def fill_dynamic_color_block_indices(
        cell_arg: geo_partition.CellArg,
        partition_arg: space_partition.PartitionArg,
        cell_node_offsets: wp.array[int],
        max_nodes_per_cell: int,
        color_indices: wp.array2d[int],
    ):
        # Point nodes are numbered by the quadrature's cell offsets, in domain or geometry
        # cell order; a cell's nodes stay contiguous in the partition, which may order them
        # by environment.
        i = wp.tid()
        elem_idx = color_indices[0, i]
        cell = geo_partition.cell_index(cell_arg, elem_idx)
        first = fem.NULL_NODE_INDEX
        count = int(0)
        if cell != -1:
            offset_cell = wp.where(domain_indices, elem_idx, cell)
            begin = cell_node_offsets[offset_cell]
            count = wp.min(cell_node_offsets[offset_cell + 1] - begin, max_nodes_per_cell)
            if count > 0:
                first = space_partition.partition_node_index(partition_arg, begin)
        if first == fem.NULL_NODE_INDEX:
            color_indices[0, i] = 0
            color_indices[1, i] = 0
            return
        color_indices[0, i] = first
        color_indices[1, i] = first + count

    return fill_dynamic_color_block_indices


_NULL_COLOR = (1 << 31) - 1  # color for null nodes. make sure it is sorted last


@wp.kernel
def compute_color_offsets(
    max_color_count: int,
    unique_count: wp.array[int],
    unique_colors: wp.array[int],
    color_counts: wp.array[int],
    color_offsets: wp.array[int],
):
    current_sum = int(0)
    count = unique_count[0]

    for k in range(count):
        color_offsets[k] = current_sum
        color = unique_colors[k]
        local_count = wp.where(color == _NULL_COLOR, 0, color_counts[k])
        current_sum += local_count

    for k in range(count, max_color_count + 1):
        color_offsets[k] = current_sum


@fem.integrand
def mark_active_cells(
    s: fem.Sample,
    domain: fem.Domain,
    positions: wp.array[wp.vec3],
    particle_flags: wp.array[int],
    active_cells: wp.array[int],
):
    if ~particle_flags[s.qp_index] & newton.ParticleFlags.ACTIVE:
        return

    x = positions[s.qp_index]
    s_grid = fem.lookup(domain, x)

    if s_grid.element_index != fem.NULL_ELEMENT_INDEX:
        active_cells[s_grid.element_index] = 1


@fem.integrand
def mark_active_cells_by_environment(
    s: fem.Sample,
    domain: fem.Domain,
    positions: wp.array[wp.vec3],
    particle_flags: wp.array[int],
    particle_environment: wp.array[int],
    active_cells: wp.array[int],
):
    if ~particle_flags[s.qp_index] & newton.ParticleFlags.ACTIVE:
        return

    x = positions[s.qp_index]
    s_grid = fem.lookup(domain, x, int(particle_environment[s.qp_index]))

    if s_grid.element_index != fem.NULL_ELEMENT_INDEX:
        active_cells[s_grid.element_index] = 1


@wp.kernel(module="unique")
def scatter_field_dof_values(
    space_node_indices: wp.array[int],
    src: wp.array[Any],
    dest: wp.array[Any],
):
    nid = wp.tid()

    sid = space_node_indices[nid]
    if sid != fem.NULL_NODE_INDEX:
        dest[sid] = src[nid]


wp.overload(scatter_field_dof_values, {"src": wp.array[wp.vec3], "dest": wp.array[wp.vec3]})
wp.overload(scatter_field_dof_values, {"src": wp.array[vec6], "dest": wp.array[vec6]})


@wp.kernel
def scatter_point_dof_values(
    space_node_indices: wp.array[int],
    cell_particle_indices: wp.array[int],
    dof_values: wp.array[Any],
    particle_values: wp.array[Any],
):
    """Store point-basis values on their particles; point nodes are cell-sorted particle positions."""
    nid = wp.tid()
    sid = space_node_indices[nid]
    if sid != fem.NULL_NODE_INDEX:
        particle = cell_particle_indices[sid]
        if particle >= 0:
            particle_values[particle] = dof_values[nid]


@wp.kernel
def gather_point_dof_values(
    space_node_indices: wp.array[int],
    cell_particle_indices: wp.array[int],
    particle_values: wp.array[Any],
    dof_values: wp.array[Any],
):
    """Load point-basis values from their particles; point nodes are cell-sorted particle positions."""
    nid = wp.tid()
    sid = space_node_indices[nid]
    particle = -1
    if sid != fem.NULL_NODE_INDEX:
        particle = cell_particle_indices[sid]
    if particle >= 0:
        dof_values[nid] = particle_values[particle]
    else:
        dof_values[nid] = dof_values.dtype(0.0)


@wp.kernel
def reset_particle_values(
    particle_cells: wp.array2d[int],
    particle_flags: wp.array[wp.int32],
    particle_density: wp.array[float],
    keep_massless: bool,
    previous_values: wp.array[Any],
    values: wp.array[Any],
):
    """Zero the particle values that quadrature points accumulate into, and carry over the others.

    Particles without a cell (e.g. outside the active cells of a rebuildable sparse grid
    or outside a fixed grid) and inactive particles have no quadrature point accumulating
    into them, so they keep their previous values. With ``keep_massless``, so do the massless
    particles that ``update_particle_strains`` skips.
    """
    p = wp.tid()
    reset = particle_is_binned(p, particle_cells) and (particle_flags[p] & newton.ParticleFlags.ACTIVE) != 0
    if keep_massless:
        reset = reset and particle_receives_strain_update(p, particle_flags, particle_density)
    if reset:
        values[p] = values.dtype(0.0)
    else:
        values[p] = previous_values[p]


wp.overload(reset_particle_values, {"previous_values": wp.array[float], "values": wp.array[float]})
wp.overload(reset_particle_values, {"previous_values": wp.array[wp.vec3], "values": wp.array[wp.vec3]})
wp.overload(reset_particle_values, {"previous_values": wp.array[wp.mat33], "values": wp.array[wp.mat33]})


wp.overload(scatter_point_dof_values, {"dof_values": wp.array[wp.vec3], "particle_values": wp.array[wp.vec3]})
wp.overload(scatter_point_dof_values, {"dof_values": wp.array[vec6], "particle_values": wp.array[vec6]})
wp.overload(gather_point_dof_values, {"dof_values": wp.array[wp.vec3], "particle_values": wp.array[wp.vec3]})
wp.overload(gather_point_dof_values, {"dof_values": wp.array[vec6], "particle_values": wp.array[vec6]})


@wp.func
def gimp_half_size(particle_radius: float, voxel_size: float):
    """Half edge of the cubic GIMP particle domain, capped at half a voxel (two cells per axis at most)."""
    return wp.min(particle_radius, 0.5 * voxel_size)


@wp.kernel
def gimp_domain_corners(
    positions: wp.array[wp.vec3],
    particle_radius: wp.array[float],
    particle_flags: wp.array[wp.int32],
    particle_environment: wp.array[int],
    voxel_size: float,
    corners: wp.array[wp.vec3],
    corner_flags: wp.array[wp.int32],
    corner_environment: wp.array[int],
):
    """Corners of each GIMP particle domain; the cells containing them are the cells the domain overlaps."""
    p, v = wp.tid()
    half = gimp_half_size(particle_radius[p], voxel_size)
    signs = wp.vec3(float(2 * ((v >> 2) & 1) - 1), float(2 * ((v >> 1) & 1) - 1), float(2 * (v & 1) - 1))
    corners[8 * p + v] = positions[p] + half * signs
    corner_flags[8 * p + v] = particle_flags[p]
    if particle_environment:
        corner_environment[8 * p + v] = particle_environment[p]


@wp.kernel
def invert_point_particle_indices(
    point_particle: wp.array[int],
    node_indices: wp.array[int],
    contact_normal: wp.array[wp.vec3],
    particle_point: wp.array[int],
):
    """particle_point[p] = index of the quadrature point of particle p (one point per particle)."""
    node = wp.tid()
    point = node_indices[node]
    if point != fem.NULL_NODE_INDEX and wp.length_sq(contact_normal[node]) > 0.0:
        p = point_particle[point]
        if p >= 0:
            particle_point[p] = node


@wp.kernel
def transfer_gimp_impulses(
    particle_point: wp.array[int],
    particle_impulse: wp.array[wp.vec3],
    node_impulse: wp.array[wp.vec3],
    save: bool,
):
    """Transfer contact history through the particle-to-partition-node map."""
    p = wp.tid()
    node = particle_point[p]
    if save:
        value = wp.vec3(0.0)
        if node >= 0:
            value = node_impulse[node]
        particle_impulse[p] = value
    elif node >= 0:
        node_impulse[node] = particle_impulse[p]


@fem.integrand
def gimp_store_point_stress(
    s: fem.Sample,
    domain: fem.Domain,
    stress: fem.Field,
    gimp_cells: wp.array2d[int],
    point_stress: wp.array2d[wp.mat33],
    point_valid: wp.array2d[float],
    point_centers: wp.array2d[wp.vec3],
    particle_flags: wp.array[int],
):
    """Store the solver stress at each GIMP sub-point on its particle, by slot."""
    p = s.qp_index
    if ~particle_flags[p] & newton.ParticleFlags.ACTIVE:
        return
    cell = fem.element_partition_index(domain, s.element_index)
    for k in range(8):
        if gimp_cells[p, k] == cell:
            point_stress[p, k] = stress(s)
            point_valid[p, k] = 1.0
            point_centers[p, k] = domain(fem.make_free_sample(s.element_index, fem.Coords(0.5)))


@fem.integrand
def integrate_gimp_point_stress(
    s: fem.Sample,
    domain: fem.Domain,
    tau: fem.Field,
    inv_cell_volume: float,
    gimp_cells: wp.array2d[int],
    point_stress: wp.array2d[wp.mat33],
    point_valid: wp.array2d[float],
    point_centers: wp.array2d[wp.vec3],
    voxel_size: float,
    particle_stress: wp.array[wp.mat33],
    particle_flags: wp.array[wp.int32],
):
    """Warm-start stress integral using the stress stored at this sub-point's slot."""
    if ~particle_flags[s.qp_index] & newton.ParticleFlags.ACTIVE:
        return 0.0

    p = s.qp_index
    cell = fem.element_partition_index(domain, s.element_index)
    value = particle_stress[p]
    center = domain(fem.make_free_sample(s.element_index, fem.Coords(0.5)))
    # Partition indices change when the grid is rebuilt; cell centers lie on the voxel
    # lattice, so the stored center either matches up to roundoff or is a voxel away.
    match_distance_sq = 0.01 * voxel_size * voxel_size
    for k in range(8):
        if (
            gimp_cells[p, k] == cell
            and point_valid[p, k] > 0.0
            and wp.length_sq(point_centers[p, k] - center) < match_distance_sq
        ):
            value = point_stress[p, k]
    return wp.ddot(tau(s), value) * inv_cell_volume


def make_contact_cell_keys_kernel(
    domain: fem.GeometryDomain, partition: fem.SpacePartition, nodes_per_cell: int, domain_indices: bool
):
    @fem.cache.dynamic_kernel(suffix=(domain.name, partition.name, nodes_per_cell, domain_indices))
    def contact_cell_keys(
        domain_arg: domain.ElementIndexArg,
        partition_arg: partition.PartitionArg,
        space_node_indices: wp.array[int],
        evaluation_particles: wp.array[int],
        particle_cells: wp.array[int],
        contact_offsets: wp.array[int],
        keys: wp.array[int],
        rows: wp.array[int],
        cell_offsets: wp.array[int],
    ):
        i = wp.tid()
        cell_count = cell_offsets.shape[0] - 1
        cell = cell_count
        node = space_node_indices[i]
        if node >= 0 and contact_offsets[i] != contact_offsets[i + 1]:
            particle = evaluation_particles[node]
            domain_cell = particle_cells[particle]
            if domain_cell >= 0:
                geometry_cell = domain_cell
                if wp.static(domain_indices):
                    geometry_cell = domain.element_index(domain_arg, domain_cell)
                node_index = partition.partition_node_index(partition_arg, geometry_cell * nodes_per_cell)
                candidate = wp.where(node_index >= 0, node_index // nodes_per_cell, -1)
                if candidate >= 0 and candidate < cell_count:
                    cell = candidate
                    wp.atomic_add(cell_offsets, cell + 1, 1)
        keys[i] = cell
        rows[i] = i

    return contact_cell_keys
