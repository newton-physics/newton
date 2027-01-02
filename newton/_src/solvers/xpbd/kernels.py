# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import warp as wp

from ...core.reset import reset_world_selected
from ...geometry import ParticleFlags
from ...geometry.heightfield_recovery import HEIGHTFIELD_RECOVERY_SPEED
from ...geometry.materials import MaterialPairProperties, material_pair_value
from ...geometry.sdf_planar_recovery import MeshRecoveryData, active_recovery_contact, recovery_step_depth
from ...geometry.types import GeoType
from ...math import (
    vec_abs,
    vec_max,
    vec_min,
    velocity_at_point,
)
from ...sim import BodyFlags, JointType, ShapeFrictionMode
from ...sim.articulation import eval_angular_coordinates
from ...sim.contacts import contact_surface_point, contact_surface_separation
from ...sim.enums import FRICTION_ROLLING_BIT, FRICTION_SLIDING_BIT, FRICTION_TORSIONAL_BIT
from ...sim.joint_mimic import eval_joint_mimic_coordinate
from ..contact_gather import contact_side_body
from ..solver import contact_friction_mode, particle_is_kinematic


@wp.kernel
def copy_kinematic_body_state_kernel(
    body_flags: wp.array[wp.int32],
    body_q_in: wp.array[wp.transform],
    body_qd_in: wp.array[wp.spatial_vector],
    body_q_out: wp.array[wp.transform],
    body_qd_out: wp.array[wp.spatial_vector],
):
    """Copy prescribed maximal state through the solve for kinematic bodies."""
    tid = wp.tid()
    if (body_flags[tid] & int(BodyFlags.KINEMATIC)) == 0:
        return
    body_q_out[tid] = body_q_in[tid]
    body_qd_out[tid] = body_qd_in[tid]


@wp.kernel
def apply_particle_shape_restitution(
    particle_v_new: wp.array[wp.vec3],
    particle_x_old: wp.array[wp.vec3],
    particle_v_old: wp.array[wp.vec3],
    particle_radius: wp.array[float],
    particle_flags: wp.array[wp.int32],
    particle_world: wp.array[wp.int32],
    body_q: wp.array[wp.transform],
    body_q_pre_solve: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_qd_pre_solve: wp.array[wp.spatial_vector],
    body_com: wp.array[wp.vec3],
    shape_body: wp.array[int],
    particle_ka: float,
    restitution: float,
    gravity: wp.array[wp.vec3],
    dt: float,
    contact_count: wp.array[int],
    contact_particle: wp.array[int],
    contact_shape: wp.array[int],
    contact_body_pos: wp.array[wp.vec3],
    contact_body_vel: wp.array[wp.vec3],
    contact_normal: wp.array[wp.vec3],
    contact_max: int,
    particle_v_out: wp.array[wp.vec3],
):
    tid = wp.tid()

    count = min(contact_max, contact_count[0])
    if tid >= count:
        return

    shape_index = contact_shape[tid]
    body_index = shape_body[shape_index]
    particle_index = contact_particle[tid]

    if (particle_flags[particle_index] & (ParticleFlags.ACTIVE | ParticleFlags.KINEMATIC)) != ParticleFlags.ACTIVE:
        return

    v_new = particle_v_new[particle_index]
    px = particle_x_old[particle_index]
    v_old = particle_v_old[particle_index]

    X_wb = wp.transform_identity()
    X_wb_pre_solve = wp.transform_identity()
    X_com = wp.vec3()

    if body_index >= 0:
        X_wb = body_q[body_index]
        X_wb_pre_solve = body_q_pre_solve[body_index]
        X_com = body_com[body_index]

    # body position in world space
    bx = wp.transform_point(X_wb, contact_body_pos[tid])

    n = contact_normal[tid]
    c = wp.dot(n, px - bx) - particle_radius[particle_index]

    if c > particle_ka:
        return

    # Use the same pre-solve pose and velocity snapshot as rigid restitution.
    bx_pre_solve = wp.transform_point(X_wb_pre_solve, contact_body_pos[tid])
    r = bx_pre_solve - wp.transform_point(X_wb_pre_solve, X_com)

    # compute body velocity at the contact point
    bv_contact = wp.transform_vector(X_wb_pre_solve, contact_body_vel[tid])
    bv_old = bv_contact
    bv_new = bv_contact
    if body_index >= 0:
        bv_old = velocity_at_point(body_qd_pre_solve[body_index], r) + bv_contact
        bv_new = velocity_at_point(body_qd[body_index], r) + bv_contact

    rel_vel_old = wp.dot(n, v_old - bv_old)
    rel_vel_new = wp.dot(n, v_new - bv_new)

    impact_threshold = 2.0 * wp.length(gravity[particle_world[particle_index]]) * dt
    if rel_vel_old < -impact_threshold:
        dv = n * (-rel_vel_new + wp.max(-restitution * rel_vel_old, 0.0))

        wp.atomic_add(particle_v_out, particle_index, dv)


@wp.kernel
def solve_particle_shape_contacts(
    particle_x: wp.array[wp.vec3],
    particle_v: wp.array[wp.vec3],
    particle_invmass: wp.array[float],
    particle_radius: wp.array[float],
    particle_flags: wp.array[wp.int32],
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_com: wp.array[wp.vec3],
    body_m_inv: wp.array[float],
    body_I_inv: wp.array[wp.mat33],
    body_flags: wp.array[wp.int32],
    shape_body: wp.array[int],
    shape_material_mu: wp.array[float],
    shape_material_friction_mode: wp.array[wp.int32],
    particle_mu: float,
    particle_ka: float,
    contact_count: wp.array[int],
    contact_particle: wp.array[int],
    contact_shape: wp.array[int],
    contact_body_pos: wp.array[wp.vec3],
    contact_body_vel: wp.array[wp.vec3],
    contact_normal: wp.array[wp.vec3],
    contact_max: int,
    dt: float,
    relaxation: float,
    # outputs
    delta: wp.array[wp.vec3],
    body_delta: wp.array[wp.spatial_vector],
):
    tid = wp.tid()

    count = min(contact_max, contact_count[0])
    if tid >= count:
        return

    shape_index = contact_shape[tid]
    body_index = shape_body[shape_index]
    particle_index = contact_particle[tid]

    particle_flag = particle_flags[particle_index]
    if (particle_flag & ParticleFlags.ACTIVE) == 0:
        return
    if (particle_flag & ParticleFlags.PROXY) != 0:
        if body_index < 0:
            return
        if (body_flags[body_index] & int(BodyFlags.PROXY)) != 0:
            return
        if body_m_inv[body_index] == 0.0:
            return

    px = particle_x[particle_index]
    pv = particle_v[particle_index]

    X_wb = wp.transform_identity()
    X_com = wp.vec3()

    if body_index >= 0:
        X_wb = body_q[body_index]
        X_com = body_com[body_index]

    # body position in world space
    bx = wp.transform_point(X_wb, contact_body_pos[tid])
    r = bx - wp.transform_point(X_wb, X_com)

    n = contact_normal[tid]
    c = wp.dot(n, px - bx) - particle_radius[particle_index]

    if c > particle_ka:
        return

    # take average material properties of shape and particle parameters
    mu = 0.5 * (particle_mu + shape_material_mu[shape_index])
    if contact_friction_mode(shape_material_friction_mode, shape_index, -1) == int(ShapeFrictionMode.NONE):
        mu = 0.0

    # body velocity
    body_v_s = wp.spatial_vector()
    if body_index >= 0:
        body_v_s = body_qd[body_index]

    body_w = wp.spatial_bottom(body_v_s)
    body_v = wp.spatial_top(body_v_s)

    # compute the body velocity at the particle position
    bv = body_v + wp.cross(body_w, r) + wp.transform_vector(X_wb, contact_body_vel[tid])

    # relative velocity
    v = pv - bv

    # normal
    lambda_n = c
    delta_n = n * lambda_n

    # friction
    vn = wp.dot(n, v)
    vt = v - n * vn

    # compute inverse masses
    w1 = particle_invmass[particle_index]
    w2 = 0.0
    if body_index >= 0:
        angular = wp.cross(r, n)
        q = wp.transform_get_rotation(X_wb)
        rot_angular = wp.quat_rotate_inv(q, angular)
        I_inv = body_I_inv[body_index]
        w2 = body_m_inv[body_index] + wp.dot(rot_angular, I_inv * rot_angular)
    denom = w1 + w2
    if denom == 0.0:
        return

    lambda_f = wp.max(mu * lambda_n, -wp.length(vt) * dt)
    delta_f = wp.normalize(vt) * lambda_f
    delta_total = (delta_f - delta_n) / denom * relaxation

    wp.atomic_add(delta, particle_index, w1 * delta_total)

    if body_index >= 0:
        # apply_body_deltas() treats body_delta as a velocity-like correction:
        # it multiplies by inverse mass/inertia and dt to update the body pose.
        # delta_total is a positional contact correction, matching the particle
        # path above, so convert it to the body-delta convention here.
        delta_v = delta_total / dt
        delta_w = wp.cross(r, delta_v)
        wp.atomic_sub(body_delta, body_index, wp.spatial_vector(delta_v, delta_w))


@wp.kernel
def solve_particle_particle_contacts(
    grid: wp.handle,
    particle_x: wp.array[wp.vec3],
    particle_v: wp.array[wp.vec3],
    particle_invmass: wp.array[float],
    particle_radius: wp.array[float],
    particle_flags: wp.array[wp.int32],
    k_mu: float,
    k_cohesion: float,
    max_radius: float,
    dt: float,
    relaxation: float,
    # outputs
    deltas: wp.array[wp.vec3],
):
    tid = wp.tid()

    # order threads by cell
    i = wp.hash_grid_point_id(grid, tid)
    if i == -1:
        # hash grid has not been built yet
        return
    particle_flag = particle_flags[i]
    if (particle_flag & ParticleFlags.ACTIVE) == 0:
        return
    is_proxy = particle_flag & ParticleFlags.PROXY

    x = particle_x[i]
    v = particle_v[i]
    radius = particle_radius[i]
    w1 = particle_invmass[i]

    # particle contact
    query = wp.hash_grid_query(grid, x, radius + max_radius + k_cohesion)
    index = int(0)

    delta = wp.vec3(0.0)

    while wp.hash_grid_query_next(query, index):
        neighbor_flag = particle_flags[index]
        if (
            (neighbor_flag & ParticleFlags.ACTIVE) != 0
            and (is_proxy == 0 or ((neighbor_flag & ParticleFlags.PROXY) == 0 and particle_invmass[index] > 0.0))
            and index != i
        ):
            # compute distance to point
            n = x - particle_x[index]
            d = wp.length(n)
            err = d - radius - particle_radius[index]

            # compute inverse masses
            w2 = particle_invmass[index]
            denom = w1 + w2

            if err <= k_cohesion and denom > 0.0 and d > 0.0:
                n = n / d
                vrel = v - particle_v[index]

                # normal
                lambda_n = err
                delta_n = n * lambda_n

                # friction
                vn = wp.dot(n, vrel)
                vt = vrel - n * vn

                lambda_f = wp.max(k_mu * lambda_n, -wp.length(vt) * dt)
                delta_f = wp.normalize(vt) * lambda_f
                delta += (delta_f - delta_n) / denom

    wp.atomic_add(deltas, i, delta * w1 * relaxation)


@wp.kernel
def solve_springs(
    x: wp.array[wp.vec3],
    v: wp.array[wp.vec3],
    invmass: wp.array[float],
    spring_indices: wp.array[int],
    spring_rest_lengths: wp.array[float],
    spring_stiffness: wp.array[float],
    spring_damping: wp.array[float],
    dt: float,
    lambda_in: wp.array[float],
    lambda_out: wp.array[float],
    delta: wp.array[wp.vec3],
):
    tid = wp.tid()
    lambda_out[tid] = lambda_in[tid]

    i = spring_indices[tid * 2 + 0]
    j = spring_indices[tid * 2 + 1]

    ke = spring_stiffness[tid]
    kd = spring_damping[tid]
    rest = spring_rest_lengths[tid]

    xi = x[i]
    xj = x[j]

    vi = v[i]
    vj = v[j]

    xij = xi - xj
    vij = vi - vj

    l = wp.length(xij)

    if l == 0.0:
        return

    n = xij / l

    c = l - rest
    grad_c_xi = n
    grad_c_xj = -1.0 * n

    wi = invmass[i]
    wj = invmass[j]

    denom = wi + wj

    # Note strict inequality for damping -- 0 damping is ok
    if denom <= 0.0 or ke <= 0.0 or kd < 0.0:
        return

    alpha = 1.0 / (ke * dt * dt)
    gamma = kd / (ke * dt)

    grad_c_dot_v = dt * wp.dot(grad_c_xi, vij)  # Note: dt because from the paper we want x_i - x^n, not v...
    lambda_prev = lambda_in[tid]
    dlambda = -1.0 * (c + alpha * lambda_prev + gamma * grad_c_dot_v) / ((1.0 + gamma) * denom + alpha)

    dxi = wi * dlambda * grad_c_xi
    dxj = wj * dlambda * grad_c_xj

    lambda_out[tid] = lambda_prev + dlambda

    wp.atomic_add(delta, i, dxi)
    wp.atomic_add(delta, j, dxj)


@wp.kernel
def bending_constraint(
    x: wp.array[wp.vec3],
    v: wp.array[wp.vec3],
    invmass: wp.array[float],
    indices: wp.array2d[int],
    rest: wp.array[float],
    bending_properties: wp.array2d[float],
    dt: float,
    lambda_in: wp.array[float],
    lambda_out: wp.array[float],
    delta: wp.array[wp.vec3],
):
    tid = wp.tid()
    lambda_out[tid] = lambda_in[tid]
    eps = 1.0e-6

    ke = bending_properties[tid, 0]
    kd = bending_properties[tid, 1]

    i = indices[tid, 0]
    j = indices[tid, 1]
    k = indices[tid, 2]
    l = indices[tid, 3]

    if i == -1 or j == -1 or k == -1 or l == -1:
        return

    rest_angle = rest[tid]

    x1 = x[i]
    x2 = x[j]
    x3 = x[k]
    x4 = x[l]

    v1 = v[i]
    v2 = v[j]
    v3 = v[k]
    v4 = v[l]

    w1 = invmass[i]
    w2 = invmass[j]
    w3 = invmass[k]
    w4 = invmass[l]

    n1 = wp.cross(x3 - x1, x4 - x1)  # normal to face 1
    n2 = wp.cross(x4 - x2, x3 - x2)  # normal to face 2
    e = x4 - x3

    n1_length = wp.length(n1)
    n2_length = wp.length(n2)
    e_length = wp.length(e)

    # Compare triangle heights to the shared edge, independently of mesh scale.
    area_eps = eps * e_length * e_length
    if n1_length < area_eps or n2_length < area_eps or e_length < eps:
        return

    n1_hat = n1 / n1_length
    n2_hat = n2 / n2_length
    e_hat = e / e_length

    cos_theta = wp.dot(n1_hat, n2_hat)
    sin_theta = wp.dot(wp.cross(n1_hat, n2_hat), e_hat)
    theta = wp.atan2(sin_theta, cos_theta)

    c = theta - rest_angle

    # Angle derivatives use inverse-area normals.
    n1_grad = n1_hat / n1_length
    n2_grad = n2_hat / n2_length
    grad_x1 = -n1_grad * e_length
    grad_x2 = -n2_grad * e_length
    grad_x3 = -n1_grad * wp.dot(x1 - x4, e_hat) - n2_grad * wp.dot(x2 - x4, e_hat)
    grad_x4 = -n1_grad * wp.dot(x3 - x1, e_hat) - n2_grad * wp.dot(x3 - x2, e_hat)

    denominator = (
        w1 * wp.length_sq(grad_x1)
        + w2 * wp.length_sq(grad_x2)
        + w3 * wp.length_sq(grad_x3)
        + w4 * wp.length_sq(grad_x4)
    )

    # Note strict inequality for damping -- 0 damping is ok
    if denominator <= 0.0 or ke <= 0.0 or kd < 0.0:
        return

    alpha = 1.0 / (ke * dt * dt)
    gamma = kd / (ke * dt)

    grad_dot_v = dt * (wp.dot(grad_x1, v1) + wp.dot(grad_x2, v2) + wp.dot(grad_x3, v3) + wp.dot(grad_x4, v4))

    lambda_prev = lambda_in[tid]
    dlambda = -1.0 * (c + alpha * lambda_prev + gamma * grad_dot_v) / ((1.0 + gamma) * denominator + alpha)

    delta0 = w1 * dlambda * grad_x1
    delta1 = w2 * dlambda * grad_x2
    delta2 = w3 * dlambda * grad_x3
    delta3 = w4 * dlambda * grad_x4

    lambda_out[tid] = lambda_prev + dlambda

    wp.atomic_add(delta, i, delta0)
    wp.atomic_add(delta, j, delta1)
    wp.atomic_add(delta, k, delta2)
    wp.atomic_add(delta, l, delta3)


@wp.kernel
def solve_tetrahedra(
    x: wp.array[wp.vec3],
    v: wp.array[wp.vec3],
    inv_mass: wp.array[float],
    indices: wp.array2d[int],
    rest_matrix: wp.array[wp.mat33],
    activation: wp.array[float],
    materials: wp.array2d[float],
    dt: float,
    relaxation: float,
    lambda_in: wp.array[float],
    lambda_out: wp.array[float],
    delta: wp.array[wp.vec3],
):
    # Tetrahedral XPBD constraint solve.
    #
    # ModelBuilder stores rest_matrix as inv(Dm), where
    # Dm = [x1_0 - x0_0, x2_0 - x0_0, x3_0 - x0_0] in the rest pose.  Each
    # iteration rebuilds Ds from the current particle positions and computes the
    # deformation gradient
    #
    #     F = Ds * inv(Dm).
    #
    # The material is the same compressible Neo-Hookean-style split used by the
    # FEM path: a distortional term controlled by the first Lame parameter
    # k_mu, and a volume term controlled by the second Lame parameter k_lambda.
    # In XPBD form these are solved as two scalar constraints:
    #
    #     C_dev = trace(F^T F) - 3
    #     C_vol = det(F) - 1 + activation
    #
    # Their gradients are dC/dF = 2F for C_dev and cof(F) for C_vol.  The chain
    # rule dF/dx contributes inv(Dm)^T, giving the per-particle gradients below.
    #
    # A tetrahedron's energy scales with rest volume V0, so the XPBD compliance
    # for a material stiffness k is 1 / (V0 * k).  Since rest_matrix is inv(Dm),
    # det(rest_matrix) * 6 = 1 / V0.
    #
    # Damping uses XPBD's compliant Rayleigh term:
    #
    #     gamma = k_damp / (k * dt)
    #     dlambda = -(C + alpha * lambda + gamma * dt * grad(C).dot(v))
    #               / ((1 + gamma) * sum_i(w_i |grad_i C|^2) + alpha)
    #
    # Each tetrahedron stores one accumulated multiplier per scalar constraint.
    # They persist across nonlinear iterations within the time step so finite
    # compliance does not harden as the iteration count increases.
    tid = wp.tid()
    lambda_out[tid * 2] = lambda_in[tid * 2]
    lambda_out[tid * 2 + 1] = lambda_in[tid * 2 + 1]

    i = indices[tid, 0]
    j = indices[tid, 1]
    k = indices[tid, 2]
    l = indices[tid, 3]

    act = activation[tid]

    k_mu = materials[tid, 0]
    k_lambda = materials[tid, 1]
    k_damp = materials[tid, 2]

    x0 = x[i]
    x1 = x[j]
    x2 = x[k]
    x3 = x[l]

    v0 = v[i]
    v1 = v[j]
    v2 = v[k]
    v3 = v[l]

    w0 = inv_mass[i]
    w1 = inv_mass[j]
    w2 = inv_mass[k]
    w3 = inv_mass[l]

    x10 = x1 - x0
    x20 = x2 - x0
    x30 = x3 - x0

    Ds = wp.matrix_from_cols(x10, x20, x30)
    Dm = rest_matrix[tid]
    inv_QT = wp.transpose(Dm)

    inv_rest_volume = wp.determinant(Dm) * 6.0
    if inv_rest_volume <= 0.0 or k_mu <= 0.0 or k_lambda <= 0.0:
        return

    # F = Xs*Xm^-1
    F = Ds * Dm

    f1 = wp.vec3(F[0, 0], F[1, 0], F[2, 0])
    f2 = wp.vec3(F[0, 1], F[1, 1], F[2, 1])
    f3 = wp.vec3(F[0, 2], F[1, 2], F[2, 2])

    tr = wp.dot(f1, f1) + wp.dot(f2, f2) + wp.dot(f3, f3)

    C = float(0.0)
    dC = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    compliance = float(0.0)
    stiffness = float(0.0)

    num_terms = 2
    for term in range(0, num_terms):
        if term == 0:
            # deviatoric, stable
            C = tr - 3.0
            dC = F * 2.0
            compliance = inv_rest_volume / k_mu
            stiffness = k_mu
        elif term == 1:
            # volume conservation
            C = wp.determinant(F) - 1.0 + act
            dC = wp.matrix_from_cols(wp.cross(f2, f3), wp.cross(f3, f1), wp.cross(f1, f2))
            compliance = inv_rest_volume / k_lambda
            stiffness = k_lambda

        dP = dC * inv_QT
        grad1 = wp.vec3(dP[0][0], dP[1][0], dP[2][0])
        grad2 = wp.vec3(dP[0][1], dP[1][1], dP[2][1])
        grad3 = wp.vec3(dP[0][2], dP[1][2], dP[2][2])
        grad0 = -grad1 - grad2 - grad3

        w = (
            wp.dot(grad0, grad0) * w0
            + wp.dot(grad1, grad1) * w1
            + wp.dot(grad2, grad2) * w2
            + wp.dot(grad3, grad3) * w3
        )

        if w > 0.0:
            alpha = compliance / dt / dt
            gamma = float(0.0)
            grad_dot_v = float(0.0)
            if k_damp > 0.0 and stiffness > 0.0:
                gamma = k_damp / (stiffness * dt)
                grad_dot_v = dt * (wp.dot(grad0, v0) + wp.dot(grad1, v1) + wp.dot(grad2, v2) + wp.dot(grad3, v3))
            lambda_index = tid * num_terms + term
            lambda_prev = lambda_in[lambda_index]
            dlambda = -1.0 * (C + alpha * lambda_prev + gamma * grad_dot_v) / ((1.0 + gamma) * w + alpha)
            dlambda *= relaxation
            lambda_out[lambda_index] = lambda_prev + dlambda

            wp.atomic_add(delta, i, w0 * dlambda * grad0)
            wp.atomic_add(delta, j, w1 * dlambda * grad1)
            wp.atomic_add(delta, k, w2 * dlambda * grad2)
            wp.atomic_add(delta, l, w3 * dlambda * grad3)


@wp.kernel
def update_particle_inv_mass_effective(
    particle_flags: wp.array[wp.int32],
    particle_inv_mass: wp.array[float],
    particle_inv_mass_effective: wp.array[float],
):
    tid = wp.tid()
    if particle_is_kinematic(particle_flags[tid]):
        particle_inv_mass_effective[tid] = 0.0
    else:
        particle_inv_mass_effective[tid] = particle_inv_mass[tid]


@wp.kernel
def apply_particle_deltas(
    x_orig: wp.array[wp.vec3],
    x_pred: wp.array[wp.vec3],
    particle_flags: wp.array[wp.int32],
    delta: wp.array[wp.vec3],
    dt: float,
    v_max: float,
    x_out: wp.array[wp.vec3],
    v_out: wp.array[wp.vec3],
):
    tid = wp.tid()
    flags = particle_flags[tid]
    if (flags & ParticleFlags.ACTIVE) == 0:
        return

    x0 = x_orig[tid]
    xp = x_pred[tid]

    if flags & ParticleFlags.KINEMATIC:
        x_out[tid] = xp
        v_out[tid] = (xp - x0) / dt
        return

    # constraint deltas
    d = delta[tid]

    x_new = xp + d
    v_new = (x_new - x0) / dt

    # enforce velocity limit to prevent instability
    v_new_mag = wp.length(v_new)
    if v_new_mag > v_max:
        v_new *= v_max / v_new_mag
        x_new = x0 + v_new * dt

    x_out[tid] = x_new
    v_out[tid] = v_new


@wp.kernel
def apply_body_deltas(
    q_in: wp.array[wp.transform],
    qd_in: wp.array[wp.spatial_vector],
    body_com: wp.array[wp.vec3],
    body_I: wp.array[wp.mat33],
    body_inv_m: wp.array[float],
    body_inv_I: wp.array[wp.mat33],
    deltas: wp.array[wp.spatial_vector],
    constraint_inv_weights: wp.array[float],
    dt: float,
    # outputs
    q_out: wp.array[wp.transform],
    qd_out: wp.array[wp.spatial_vector],
):
    tid = wp.tid()
    inv_m = body_inv_m[tid]
    if inv_m == 0.0:
        q_out[tid] = q_in[tid]
        qd_out[tid] = qd_in[tid]
        return
    inv_I = body_inv_I[tid]

    tf = q_in[tid]
    delta = deltas[tid]

    v0 = wp.spatial_top(qd_in[tid])
    w0 = wp.spatial_bottom(qd_in[tid])

    p0 = wp.transform_get_translation(tf)
    q0 = wp.transform_get_rotation(tf)

    weight = 1.0
    if constraint_inv_weights:
        inv_weight = constraint_inv_weights[tid]
        if inv_weight > 0.0:
            weight = 1.0 / inv_weight

    dp = wp.spatial_top(delta) * (inv_m * weight)
    dq = wp.spatial_bottom(delta) * weight

    wb = wp.quat_rotate_inv(q0, w0)
    dwb = inv_I * wp.quat_rotate_inv(q0, dq)
    # coriolis forces delta from dwb = (wb + dwb) I (wb + dwb) - wb I wb
    tb = wp.cross(dwb, body_I[tid] * (wb + dwb)) + wp.cross(wb, body_I[tid] * dwb)
    dw1 = wp.quat_rotate(q0, dwb - dt * inv_I * tb)

    # update orientation
    q1 = q0 + 0.5 * wp.quat(dw1 * dt, 0.0) * q0
    q1 = wp.normalize(q1)

    # update position
    com = body_com[tid]
    x_com = p0 + wp.quat_rotate(q0, com)
    p1 = x_com + dp * dt
    p1 -= wp.quat_rotate(q1, com)

    q_out[tid] = wp.transform(p1, q1)

    # update linear and angular velocity
    v1 = v0 + dp
    w1 = w0 + dw1

    qd_out[tid] = wp.spatial_vector(v1, w1)


@wp.kernel
def apply_body_delta_velocities(
    deltas: wp.array[wp.spatial_vector],
    constraint_inv_weights: wp.array[float],
    qd_out: wp.array[wp.spatial_vector],
):
    tid = wp.tid()
    weight = 1.0
    if constraint_inv_weights:
        inv_weight = constraint_inv_weights[tid]
        if inv_weight > 0.0:
            weight = 1.0 / inv_weight
    wp.atomic_add(qd_out, tid, deltas[tid] * weight)


@wp.kernel
def apply_joint_forces(
    body_q: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    joint_type: wp.array[int],
    joint_enabled: wp.array[bool],
    joint_parent: wp.array[int],
    joint_child: wp.array[int],
    joint_X_p: wp.array[wp.transform],
    joint_X_c: wp.array[wp.transform],
    joint_qd_start: wp.array[int],
    joint_dof_dim: wp.array2d[int],
    joint_axis: wp.array[wp.vec3],
    joint_f: wp.array[float],
    dt: float,
    body_f: wp.array[wp.spatial_vector],
    joint_impulse: wp.array[wp.spatial_vector],
):
    tid = wp.tid()
    type = joint_type[tid]
    if not joint_enabled[tid]:
        return
    if type == JointType.FIXED:
        return

    # rigid body indices of the child and parent
    id_c = joint_child[tid]
    id_p = joint_parent[tid]

    X_pj = joint_X_p[tid]
    X_cj = joint_X_c[tid]

    X_wp = X_pj
    pose_p = X_pj
    com_p = wp.vec3(0.0)
    # parent transform
    if id_p >= 0:
        pose_p = body_q[id_p]
        X_wp = pose_p * X_wp
        com_p = body_com[id_p]

    # child transform and moment arm
    pose_c = body_q[id_c]
    X_wc = pose_c * X_cj
    com_c = body_com[id_c]
    r_c = wp.transform_get_translation(X_wc) - wp.transform_point(pose_c, com_c)

    # A linear DOF's force acts on the child at its anchor and on the parent at the same place, so the pair has no
    # net torque, as for a generalized force in Featherstone, also when the anchors have separated along a free axis.
    r_p = wp.transform_get_translation(X_wc) - wp.transform_point(pose_p, com_p)

    # # local joint rotations
    # q_p = wp.transform_get_rotation(X_wp)
    # q_c = wp.transform_get_rotation(X_wc)

    # joint properties (for 1D joints)
    qd_start = joint_qd_start[tid]
    lin_axis_count = joint_dof_dim[tid, 0]
    ang_axis_count = joint_dof_dim[tid, 1]

    # total force/torque on the parent
    t_total = wp.vec3()
    f_total = wp.vec3()

    if type == JointType.FREE or type == JointType.DISTANCE or type == JointType.ROD:
        f_total = wp.vec3(joint_f[qd_start + 0], joint_f[qd_start + 1], joint_f[qd_start + 2])
        t_total = wp.vec3(joint_f[qd_start + 3], joint_f[qd_start + 4], joint_f[qd_start + 5])
        # The input wrench is world-frame and referenced at the child's COM.
        wp.atomic_add(body_f, id_c, wp.spatial_vector(f_total, t_total))
        if id_p >= 0:
            # Shift the reaction wrench to the parent's COM.
            r_pc = wp.transform_point(pose_c, com_c) - wp.transform_point(pose_p, com_p)
            t_parent = t_total + wp.cross(r_pc, f_total)
            wp.atomic_sub(body_f, id_p, wp.spatial_vector(f_total, t_parent))
        # Record the contribution to the inbound joint wrench (used to populate
        # ``SolverBase.Observables.body_parent_f``). For FREE and ROD joints this is
        # diagnostic only; for DISTANCE joints the solver adds its contribution.
        # Convention: positive = wrench transmitted parent->child at child COM.
        if joint_impulse:
            wp.atomic_add(joint_impulse, tid, wp.spatial_vector(f_total, t_total) * dt)
        return
    elif type == JointType.BALL:
        t_total = wp.vec3(joint_f[qd_start + 0], joint_f[qd_start + 1], joint_f[qd_start + 2])

    elif type == JointType.REVOLUTE or type == JointType.PRISMATIC or type == JointType.D6:
        # unroll for loop to ensure joint actions remain differentiable
        # (since differentiating through a dynamic for loop that updates a local variable is not supported)

        if lin_axis_count > 0:
            axis = joint_axis[qd_start + 0]
            f = joint_f[qd_start + 0]
            a_p = wp.transform_vector(X_wp, axis)
            f_total += f * a_p
        if lin_axis_count > 1:
            axis = joint_axis[qd_start + 1]
            f = joint_f[qd_start + 1]
            a_p = wp.transform_vector(X_wp, axis)
            f_total += f * a_p
        if lin_axis_count > 2:
            axis = joint_axis[qd_start + 2]
            f = joint_f[qd_start + 2]
            a_p = wp.transform_vector(X_wp, axis)
            f_total += f * a_p

        ang_start = qd_start + lin_axis_count
        if ang_axis_count == 1:
            axis = joint_axis[ang_start]
            t_total += joint_f[ang_start] * wp.transform_vector(X_wp, axis)
        elif ang_axis_count > 1:
            _angles, covectors = eval_angular_coordinates(
                joint_axis, ang_start, ang_axis_count, wp.transform_get_rotation(X_wp), wp.transform_get_rotation(X_wc)
            )
            tau = wp.vec3(joint_f[ang_start], joint_f[ang_start + 1], 0.0)
            if ang_axis_count == 3:
                tau[2] = joint_f[ang_start + 2]
            t_total += wp.transpose(covectors) * tau

    else:
        print("joint type not handled in apply_joint_forces")  # noqa: T201

    # write forces
    child_wrench_at_com = wp.spatial_vector(f_total, t_total + wp.cross(r_c, f_total))
    if id_p >= 0:
        wp.atomic_sub(body_f, id_p, wp.spatial_vector(f_total, t_total + wp.cross(r_p, f_total)))
    wp.atomic_add(body_f, id_c, child_wrench_at_com)

    # Record the joint-f contribution to the inbound joint wrench (used to
    # populate ``SolverBase.Observables.body_parent_f``).  We accumulate the child-side spatial
    # wrench (linear ``[N]``, torque ``[N·m]`` at the child COM, world frame)
    # multiplied by ``dt`` so that the same `impulse / dt` conversion applied
    # in :func:`convert_joint_impulse_to_parent_f` recovers the wrench.
    if joint_impulse:
        wp.atomic_add(joint_impulse, tid, child_wrench_at_com * dt)


@wp.func
def _joint_inverse_mass(
    L: wp.mat33,
    G: wp.mat33,
    inv_mass: float,
    inv_inertia_c: wp.mat33,
    r_c: wp.vec3,
    inv_inertia_p: wp.mat33,
    r_p: wp.vec3,
):
    """Generalized inverse mass of a joint's six directions, as its linear, linear-angular and angular blocks.

    The rows of ``L`` are the world-frame directions of the linear coordinates and the rows of ``G`` the torque
    directions of the angular ones. Linear forces act at the child anchor, at offset ``r_c`` from the child's COM and
    ``r_p`` from the parent's. Computed in float64: with an anchor far from the COM relative to the radius of
    gyration, solving with the blocks cancels most of their digits.
    """
    Ld = wp.mat33d(L)
    Gd = wp.mat33d(G)
    I_c = wp.mat33d(inv_inertia_c)
    I_p = wp.mat33d(inv_inertia_p)
    rd_c = wp.vec3d(r_c)
    rd_p = wp.vec3d(r_p)
    # torques of the unit linear forces about each COM, and the angular accelerations they cause
    t_c0 = wp.cross(rd_c, Ld[0])
    t_c1 = wp.cross(rd_c, Ld[1])
    t_c2 = wp.cross(rd_c, Ld[2])
    t_p0 = wp.cross(rd_p, Ld[0])
    t_p1 = wp.cross(rd_p, Ld[1])
    t_p2 = wp.cross(rd_p, Ld[2])
    a_c0 = I_c * t_c0
    a_c1 = I_c * t_c1
    a_c2 = I_c * t_c2
    a_p0 = I_p * t_p0
    a_p1 = I_p * t_p1
    a_p2 = I_p * t_p2
    m = wp.float64(inv_mass)
    ll_01 = m * wp.dot(Ld[0], Ld[1]) + wp.dot(a_c0, t_c1) + wp.dot(a_p0, t_p1)
    ll_02 = m * wp.dot(Ld[0], Ld[2]) + wp.dot(a_c0, t_c2) + wp.dot(a_p0, t_p2)
    ll_12 = m * wp.dot(Ld[1], Ld[2]) + wp.dot(a_c1, t_c2) + wp.dot(a_p1, t_p2)
    A_ll = wp.mat33d(
        m * wp.dot(Ld[0], Ld[0]) + wp.dot(a_c0, t_c0) + wp.dot(a_p0, t_p0),
        ll_01,
        ll_02,
        ll_01,
        m * wp.dot(Ld[1], Ld[1]) + wp.dot(a_c1, t_c1) + wp.dot(a_p1, t_p1),
        ll_12,
        ll_02,
        ll_12,
        m * wp.dot(Ld[2], Ld[2]) + wp.dot(a_c2, t_c2) + wp.dot(a_p2, t_p2),
    )
    A_la = wp.matrix_from_rows(Gd * (a_c0 + a_p0), Gd * (a_c1 + a_p1), Gd * (a_c2 + a_p2))
    inv_inertia = I_c + I_p
    A_aa = wp.matrix_from_rows(Gd * (inv_inertia * Gd[0]), Gd * (inv_inertia * Gd[1]), Gd * (inv_inertia * Gd[2]))
    return A_ll, A_la, A_aa


@wp.func
def _scale_rows(k: wp.vec3d, m: wp.mat33d):
    return wp.matrix_from_rows(k[0] * m[0], k[1] * m[1], k[2] * m[2])


@wp.func
def _solve_joint_forces(
    A_ll: wp.mat33d,
    A_la: wp.mat33d,
    A_aa: wp.mat33d,
    locked_lin: wp.vec3d,
    locked_ang: wp.vec3d,
    alpha_lin: wp.float64,
    alpha_ang: wp.float64,
    d_lin: wp.vec3d,
    d_ang: wp.vec3d,
    b_lin: wp.vec3d,
    b_ang: wp.vec3d,
    dt: wp.float64,
):
    """Forces ``x`` with ``x + dt * d * (A * x) = b`` along free directions and ``alpha * x + A * x = b`` along locked ones.

    ``locked_lin``/``locked_ang`` are 1 for the directions the joint locks and 0 for its DOFs. The forces along the
    locked directions are the joint's reaction, with ``alpha`` the joint's compliance over ``dt**2``.
    """
    one = wp.vec3d(wp.float64(1.0), wp.float64(1.0), wp.float64(1.0))
    tiny = wp.float64(1.0e-30) * one
    # rows e * x + c * (A * x) = b, scaled to a unit diagonal so that the determinants stay in range
    f_l = one - locked_lin
    f_a = one - locked_ang
    e_l = f_l + alpha_lin * locked_lin
    e_a = f_a + alpha_ang * locked_ang
    c_l = locked_lin + dt * wp.cw_mul(f_l, d_lin)
    c_a = locked_ang + dt * wp.cw_mul(f_a, d_ang)
    s_l = wp.cw_div(one, wp.max(e_l + wp.cw_mul(c_l, wp.get_diag(A_ll)), tiny))
    s_a = wp.cw_div(one, wp.max(e_a + wp.cw_mul(c_a, wp.get_diag(A_aa)), tiny))
    # keeps the rows of locked directions that no force can move, as on a kinematic body, solvable
    eps = wp.float64(1.0e-10)
    k_l = wp.cw_mul(s_l, c_l)
    k_a = wp.cw_mul(s_a, c_a)
    A_al = wp.transpose(A_la)
    M_ll = wp.diag(wp.cw_mul(s_l, e_l) + eps * locked_lin) + _scale_rows(k_l, A_ll)
    M_la = _scale_rows(k_l, A_la)
    M_al = _scale_rows(k_a, A_al)
    M_aa_inv = wp.inverse(wp.diag(wp.cw_mul(s_a, e_a) + eps * locked_ang) + _scale_rows(k_a, A_aa))
    b_l = wp.cw_mul(s_l, b_lin)
    b_a = wp.cw_mul(s_a, b_ang)
    # Schur complement of the angular block
    W = M_la * M_aa_inv
    x_lin = wp.inverse(M_ll - W * M_al) * (b_l - W * b_a)
    x_ang = M_aa_inv * (b_a - M_al * x_lin)
    return x_lin, x_ang


@wp.func
def _complete_basis(axis: wp.vec3):
    """Two unit vectors perpendicular to ``axis`` and to each other."""
    seed = wp.vec3(1.0, 0.0, 0.0)
    if wp.abs(axis[0]) > 0.7 * wp.length(axis):
        seed = wp.vec3(0.0, 1.0, 0.0)
    u = wp.normalize(wp.cross(axis, seed))
    return u, wp.normalize(wp.cross(axis, u))


# Value of ``dt * damping * inverse mass`` at which a joint claims half of the full share of a body's mass. Weakly
# damped joints lose up to this fraction of their damping per strongly damped neighbor.
_DAMPING_WEIGHT_SCALE = 0.01
# Bounds the inverse-mass scale of nearly undamped joints.
_DAMPING_WEIGHT_MIN = 1.0e-6
# Cap on damping coefficients, far above where the damped rates saturate, so that products with the inverse inertia of
# a tiny body cannot overflow float32.
_DAMPING_MAX = 1.0e20


@wp.func
def _damping_weight(d_lin: float, d_ang: float, inv_mass: float, inv_inertia: wp.mat33, r: wp.vec3, dt: float) -> float:
    """Weight in [0, 1) of a joint's damping on one body, going smoothly to zero with the damping."""
    inv_i = wp.trace(inv_inertia)
    d_l = wp.min(d_lin, _DAMPING_MAX)
    d_a = wp.min(d_ang, _DAMPING_MAX)
    x = dt * (d_l * (inv_mass + wp.length_sq(r) * inv_i) + d_a * inv_i)
    return x / (x + _DAMPING_WEIGHT_SCALE)


@wp.func
def _damping_mass_scale(body_weight: float, joint_weight: float) -> float:
    """Inverse of the share of a body's mass that a joint's damping is solved with."""
    return wp.max(body_weight / wp.max(joint_weight, _DAMPING_WEIGHT_MIN), 1.0)


@wp.kernel
def compute_joint_damping_weights(
    body_q: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    body_inv_mass: wp.array[float],
    body_inv_inertia: wp.array[wp.mat33],
    joint_type: wp.array[int],
    joint_enabled: wp.array[bool],
    joint_parent: wp.array[int],
    joint_child: wp.array[int],
    joint_X_c: wp.array[wp.transform],
    joint_qd_start: wp.array[int],
    joint_dof_dim: wp.array2d[int],
    joint_damping: wp.array[float],
    differentiate_damping: bool,
    dt: float,
    joint_damping_weight: wp.array[wp.vec2],
    body_damping_weight: wp.array[float],
):
    """Weigh each joint's passive damping on its child and parent, and sum the weights per body.

    :func:`apply_joint_damping` damps all joints at once, each with its share of the bodies' mass (its weight over
    the body's sum), which keeps the sum of the joints' damping dissipative. ``body_damping_weight`` must be zero on
    entry.
    """
    tid = wp.tid()
    joint_damping_weight[tid] = wp.vec2(0.0)
    if not joint_enabled[tid]:
        return
    type = joint_type[tid]
    if type != JointType.REVOLUTE and type != JointType.PRISMATIC and type != JointType.BALL and type != JointType.D6:
        return

    # unrolled to stay differentiable; these joints have at most 3 linear and 3 angular DOFs
    start = joint_qd_start[tid]
    lin_count = joint_dof_dim[tid, 0]
    ang_start = start + lin_count
    ang_count = joint_dof_dim[tid, 1]
    d_lin = float(0.0)
    d_ang = float(0.0)
    if lin_count > 0:
        d_lin += wp.abs(joint_damping[start + 0])
    if lin_count > 1:
        d_lin += wp.abs(joint_damping[start + 1])
    if lin_count > 2:
        d_lin += wp.abs(joint_damping[start + 2])
    if ang_count > 0:
        d_ang += wp.abs(joint_damping[ang_start + 0])
    if ang_count > 1:
        d_ang += wp.abs(joint_damping[ang_start + 1])
    if ang_count > 2:
        d_ang += wp.abs(joint_damping[ang_start + 2])
    if d_lin + d_ang == 0.0 and not differentiate_damping:
        return

    id_c = joint_child[tid]
    id_p = joint_parent[tid]
    anchor_c = wp.transform_get_translation(joint_X_c[tid])
    w_c = _damping_weight(d_lin, d_ang, body_inv_mass[id_c], body_inv_inertia[id_c], anchor_c - body_com[id_c], dt)
    w_p = float(0.0)
    wp.atomic_add(body_damping_weight, id_c, w_c)
    if id_p >= 0:
        # linear damping acts on the parent at the child anchor
        r_p = wp.transform_point(body_q[id_c], anchor_c) - wp.transform_point(body_q[id_p], body_com[id_p])
        w_p = _damping_weight(d_lin, d_ang, body_inv_mass[id_p], body_inv_inertia[id_p], r_p, dt)
        wp.atomic_add(body_damping_weight, id_p, w_p)
    joint_damping_weight[tid] = wp.vec2(w_c, w_p)


@wp.kernel
def apply_joint_damping(
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_com: wp.array[wp.vec3],
    body_inv_mass: wp.array[float],
    body_inv_inertia: wp.array[wp.mat33],
    joint_damping_weight: wp.array[wp.vec2],
    body_damping_weight: wp.array[float],
    differentiate_damping: bool,
    joint_type: wp.array[int],
    joint_enabled: wp.array[bool],
    joint_parent: wp.array[int],
    joint_child: wp.array[int],
    joint_X_p: wp.array[wp.transform],
    joint_X_c: wp.array[wp.transform],
    joint_qd_start: wp.array[int],
    joint_dof_dim: wp.array2d[int],
    joint_axis: wp.array[wp.vec3],
    joint_damping: wp.array[float],
    joint_target_ke: wp.array[float],
    joint_target_kd: wp.array[float],
    joint_f: wp.array[float],
    joint_linear_compliance: float,
    joint_angular_compliance: float,
    dt: float,
    predict: bool,
    joint_damping_f_in: wp.array[wp.spatial_vector],
    joint_damping_f_out: wp.array[wp.spatial_vector],
    body_wrench: wp.array[wp.spatial_vector],
    joint_impulse: wp.array[wp.spatial_vector],
):
    """Apply passive ``Model.joint_damping`` to the bodies, before and after the solver's iterations.

    Passive damping adds ``-joint_damping * qd`` to each DOF's generalized force, taken implicitly over all of the
    joint's DOFs together: the damped rates ``y`` solve ``y = q + dt * A * (f - f_in)`` with ``f = -D * y``, ``q`` the
    rates in ``body_qd``, which already contain the damping forces ``f_in``, and ``A`` the DOFs' generalized inverse
    mass. What holds a joint (drives, contacts, limits, its neighbors) is only known once the iterations have run, so
    the kernel runs twice:

    - with ``predict``, before the iterations, on the rates at the start of the step, as forces to integrate. Most of
      the damping is applied here, where the iterations can still respond to it. Loads are left out, so a joint at
      rest gets no damping.
    - without, after the iterations, on their result, as impulses. This corrects the damping for the loads, so that it
      vanishes on a joint that something holds, and balances the loads at ``load / joint_damping`` on a joint that
      moves.

    The bodies cannot move in the directions the joint locks, so ``q`` and ``A`` account for the joint's reaction
    there, which is applied with the damping. A change of the rates also changes the force of an implicit drive, which
    ``A`` accounts for as well.

    All joints are damped at once, so each joint is solved with its share of the bodies' mass (see
    :func:`compute_joint_damping_weights`); otherwise stiff damping on a chain, where every link sits between two
    joints, overshoots. With shares, one step cannot balance ``joint_f`` on a chain, so ``predict`` starts from the
    damping of the last step, limited to what cancels ``joint_f``. At a steady speed the two then cancel before the
    iterations, whose relaxation would disturb the balance, and a chain settles at ``joint_f / joint_damping`` over
    several steps. Without ``joint_f`` nothing carries over that could add energy.

    Solving all DOFs together keeps the damping dissipative for any ``D`` and any inertia: damping each DOF on its own
    can overshoot when the DOFs are coupled, such as a BALL joint on an anisotropic body. Linear DOF rates are
    measured in the rotating parent frame, as in :func:`~newton.eval_ik`. BALL joints are damped about their three
    axes in the parent joint frame, as in :class:`~newton.solvers.SolverSemiImplicit`. Joints without damping are
    skipped unless ``differentiate_damping`` is set, which keeps the gradient with respect to a zero coefficient.
    """
    tid = wp.tid()
    # a State that was not created by Model.state() has no array for the damping carried over between steps
    if joint_damping_f_out:
        joint_damping_f_out[tid] = wp.spatial_vector()
    type = joint_type[tid]
    if not joint_enabled[tid]:
        return
    if type != JointType.REVOLUTE and type != JointType.PRISMATIC and type != JointType.BALL and type != JointType.D6:
        return

    # rigid body indices of the child and parent
    id_c = joint_child[tid]
    id_p = joint_parent[tid]

    X_pj = joint_X_p[tid]
    X_cj = joint_X_c[tid]

    X_wp = X_pj
    pose_p = X_pj
    com_p = wp.vec3(0.0)
    # parent transform and moment arm
    if id_p >= 0:
        pose_p = body_q[id_p]
        X_wp = pose_p * X_wp
        com_p = body_com[id_p]

    # child transform and moment arms of both bodies at the child anchor, where linear DOF forces act
    pose_c = body_q[id_c]
    X_wc = pose_c * X_cj
    com_c = body_com[id_c]
    r_c = wp.transform_get_translation(X_wc) - wp.transform_point(pose_c, com_c)
    r_p = wp.transform_get_translation(X_wc) - wp.transform_point(pose_p, com_p)

    qd_start = joint_qd_start[tid]
    lin_axis_count = joint_dof_dim[tid, 0]
    ang_axis_count = joint_dof_dim[tid, 1]

    # World-frame directions: linear axes (rows of L) and angular torque directions (rows of G), with each DOF's
    # joint_f, damping and drive force per change of rate. The rows after a joint's DOFs are the directions it locks.
    lin_0 = wp.vec3(1.0, 0.0, 0.0)
    lin_1 = wp.vec3(0.0, 1.0, 0.0)
    lin_2 = wp.vec3(0.0, 0.0, 1.0)
    ang_0 = wp.vec3(1.0, 0.0, 0.0)
    ang_1 = wp.vec3(0.0, 1.0, 0.0)
    ang_2 = wp.vec3(0.0, 0.0, 1.0)
    f_lin = wp.vec3(0.0)
    f_ang = wp.vec3(0.0)
    d_lin = wp.vec3(0.0)
    d_ang = wp.vec3(0.0)
    k_lin = wp.vec3(0.0)
    k_ang = wp.vec3(0.0)

    if type == JointType.BALL:
        ang_0 = wp.transform_vector(X_wp, joint_axis[qd_start + 0])
        ang_1 = wp.transform_vector(X_wp, joint_axis[qd_start + 1])
        ang_2 = wp.transform_vector(X_wp, joint_axis[qd_start + 2])
        # BALL joint_f is a world-frame torque
        t_joint_f = wp.vec3(joint_f[qd_start + 0], joint_f[qd_start + 1], joint_f[qd_start + 2])
        f_ang = wp.vec3(wp.dot(ang_0, t_joint_f), wp.dot(ang_1, t_joint_f), wp.dot(ang_2, t_joint_f))
        d_ang = wp.vec3(joint_damping[qd_start + 0], joint_damping[qd_start + 1], joint_damping[qd_start + 2])

    else:
        # unroll for loop to ensure joint actions remain differentiable
        # (since differentiating through a dynamic for loop that updates a local variable is not supported)
        f_l0 = float(0.0)
        f_l1 = float(0.0)
        f_l2 = float(0.0)
        d_l0 = float(0.0)
        d_l1 = float(0.0)
        d_l2 = float(0.0)
        k_l0 = float(0.0)
        k_l1 = float(0.0)
        k_l2 = float(0.0)
        if lin_axis_count > 0:
            lin_0 = wp.transform_vector(X_wp, joint_axis[qd_start + 0])
            f_l0 = joint_f[qd_start + 0]
            d_l0 = joint_damping[qd_start + 0]
            k_l0 = dt * joint_target_ke[qd_start + 0] + joint_target_kd[qd_start + 0]
        if lin_axis_count > 1:
            lin_1 = wp.transform_vector(X_wp, joint_axis[qd_start + 1])
            f_l1 = joint_f[qd_start + 1]
            d_l1 = joint_damping[qd_start + 1]
            k_l1 = dt * joint_target_ke[qd_start + 1] + joint_target_kd[qd_start + 1]
        if lin_axis_count > 2:
            lin_2 = wp.transform_vector(X_wp, joint_axis[qd_start + 2])
            f_l2 = joint_f[qd_start + 2]
            d_l2 = joint_damping[qd_start + 2]
            k_l2 = dt * joint_target_ke[qd_start + 2] + joint_target_kd[qd_start + 2]
        if lin_axis_count == 1:
            lin_1, lin_2 = _complete_basis(lin_0)
        elif lin_axis_count == 2:
            lin_2 = wp.normalize(wp.cross(lin_0, lin_1))
        f_lin = wp.vec3(f_l0, f_l1, f_l2)
        d_lin = wp.vec3(d_l0, d_l1, d_l2)
        k_lin = wp.vec3(k_l0, k_l1, k_l2)

        ang_start = qd_start + lin_axis_count
        if ang_axis_count == 1:
            ang_0 = wp.transform_vector(X_wp, joint_axis[ang_start])
            ang_1, ang_2 = _complete_basis(ang_0)
            f_ang = wp.vec3(joint_f[ang_start], 0.0, 0.0)
            d_ang = wp.vec3(joint_damping[ang_start], 0.0, 0.0)
            k_ang = wp.vec3(dt * joint_target_ke[ang_start] + joint_target_kd[ang_start], 0.0, 0.0)
        elif ang_axis_count > 1:
            # covectors map the relative angular velocity to coordinate rates, and their transpose maps
            # generalized forces back to a torque; for two axes, covector 2 is the locked rotation
            _angles, covectors = eval_angular_coordinates(
                joint_axis, ang_start, ang_axis_count, wp.transform_get_rotation(X_wp), wp.transform_get_rotation(X_wc)
            )
            ang_0 = covectors[0]
            ang_1 = covectors[1]
            ang_2 = covectors[2]
            f_a2 = float(0.0)
            d_a2 = float(0.0)
            k_a2 = float(0.0)
            if ang_axis_count == 3:
                f_a2 = joint_f[ang_start + 2]
                d_a2 = joint_damping[ang_start + 2]
                k_a2 = dt * joint_target_ke[ang_start + 2] + joint_target_kd[ang_start + 2]
            f_ang = wp.vec3(joint_f[ang_start], joint_f[ang_start + 1], f_a2)
            d_ang = wp.vec3(joint_damping[ang_start], joint_damping[ang_start + 1], d_a2)
            k_a0 = dt * joint_target_ke[ang_start] + joint_target_kd[ang_start]
            k_a1 = dt * joint_target_ke[ang_start + 1] + joint_target_kd[ang_start + 1]
            k_ang = wp.vec3(k_a0, k_a1, k_a2)

    if d_lin == wp.vec3(0.0) and d_ang == wp.vec3(0.0) and not differentiate_damping:
        return

    L = wp.matrix_from_rows(lin_0, lin_1, lin_2)
    G = wp.matrix_from_rows(ang_0, ang_1, ang_2)
    lin_dofs = lin_axis_count
    ang_dofs = ang_axis_count
    if type == JointType.BALL:
        lin_dofs = 0
        ang_dofs = 3
    locked_lin = wp.vec3d(
        wp.float64(wp.where(lin_dofs > 0, 0.0, 1.0)),
        wp.float64(wp.where(lin_dofs > 1, 0.0, 1.0)),
        wp.float64(wp.where(lin_dofs > 2, 0.0, 1.0)),
    )
    locked_ang = wp.vec3d(
        wp.float64(wp.where(ang_dofs > 0, 0.0, 1.0)),
        wp.float64(wp.where(ang_dofs > 1, 0.0, 1.0)),
        wp.float64(wp.where(ang_dofs > 2, 0.0, 1.0)),
    )

    # Linear DOF rates are the child anchor's velocity relative to the parent's material point at the same place, so
    # a common rotation of both bodies is not damped.
    weights = joint_damping_weight[tid]
    inv_m_p = float(0.0)
    inv_inertia_p = wp.mat33(0.0)
    n_p = float(1.0)
    w_p = wp.vec3(0.0)
    v_p = wp.vec3(0.0)
    if id_p >= 0:
        twist_p = body_qd[id_p]
        w_p = wp.spatial_bottom(twist_p)
        v_p = wp.spatial_top(twist_p) + wp.cross(w_p, r_p)
        R_p = wp.quat_to_matrix(wp.transform_get_rotation(pose_p))
        inv_inertia_p = R_p * body_inv_inertia[id_p] * wp.transpose(R_p)
        inv_m_p = body_inv_mass[id_p]
        n_p = _damping_mass_scale(body_damping_weight[id_p], weights[1])
    twist_c = body_qd[id_c]
    w_c = wp.spatial_bottom(twist_c)
    v_c = wp.spatial_top(twist_c) + wp.cross(w_c, r_c)
    R_c = wp.quat_to_matrix(wp.transform_get_rotation(pose_c))
    inv_inertia_c = R_c * body_inv_inertia[id_c] * wp.transpose(R_c)
    inv_m_c = body_inv_mass[id_c]
    n_c = _damping_mass_scale(body_damping_weight[id_c], weights[0])

    q_lin = wp.vec3d(L * (v_c - v_p))
    q_ang = wp.vec3d(G * (w_c - w_p))
    dt_d = wp.float64(dt)
    zero = wp.vec3d()
    alpha_lin = wp.float64(joint_linear_compliance) / (dt_d * dt_d)
    alpha_ang = wp.float64(joint_angular_compliance) / (dt_d * dt_d)
    # Generalized inverse mass on the joint's share of the bodies' mass
    A_ll, A_la, A_aa = _joint_inverse_mass(
        L, G, n_c * inv_m_c + n_p * inv_m_p, n_c * inv_inertia_c, r_c, n_p * inv_inertia_p, r_p
    )
    # Rates after the joint's reaction to motion along the locked directions, which must not be damped as DOF motion.
    x_lin, x_ang = _solve_joint_forces(
        A_ll,
        A_la,
        A_aa,
        locked_lin,
        locked_ang,
        alpha_lin,
        alpha_ang,
        zero,
        zero,
        -wp.cw_mul(locked_lin, q_lin) / dt_d,
        -wp.cw_mul(locked_ang, q_ang) / dt_d,
        dt_d,
    )
    q_lin += dt_d * (A_ll * x_lin + A_la * x_ang)
    q_ang += dt_d * (wp.transpose(A_la) * x_lin + A_aa * x_ang)

    # damping forces already in the rates
    f_in = wp.spatial_vector()
    if joint_damping_f_in:
        f_in = joint_damping_f_in[tid]
    f_in_lin = wp.spatial_top(f_in)
    f_in_ang = wp.spatial_bottom(f_in)
    if predict:
        f_in_lin = wp.max(wp.min(f_in_lin, wp.max(-f_lin, wp.vec3(0.0))), wp.min(-f_lin, wp.vec3(0.0)))
        f_in_ang = wp.max(wp.min(f_in_ang, wp.max(-f_ang, wp.vec3(0.0))), wp.min(-f_ang, wp.vec3(0.0)))
    fd_lin = wp.vec3d(f_in_lin)
    fd_ang = wp.vec3d(f_in_ang)

    # change of the DOFs' forces (damping and drive), and the joint's reaction to it
    d_lin_d = wp.vec3d(wp.min(d_lin, wp.vec3(_DAMPING_MAX)))
    d_ang_d = wp.vec3d(wp.min(d_ang, wp.vec3(_DAMPING_MAX)))
    k_lin_d = wp.vec3d(wp.min(k_lin, wp.vec3(_DAMPING_MAX)))
    k_ang_d = wp.vec3d(wp.min(k_ang, wp.vec3(_DAMPING_MAX)))
    y_lin, y_ang = _solve_joint_forces(
        A_ll,
        A_la,
        A_aa,
        locked_lin,
        locked_ang,
        alpha_lin,
        alpha_ang,
        d_lin_d + k_lin_d,
        d_ang_d + k_ang_d,
        -wp.cw_mul(d_lin_d, q_lin) - fd_lin,
        -wp.cw_mul(d_ang_d, q_ang) - fd_ang,
        dt_d,
    )
    one = wp.vec3d(wp.float64(1.0), wp.float64(1.0), wp.float64(1.0))
    dq_lin = dt_d * (A_ll * y_lin + A_la * y_ang)
    dq_ang = dt_d * (wp.transpose(A_la) * y_lin + A_aa * y_ang)
    f_out_lin = wp.cw_mul(one - locked_lin, fd_lin + y_lin + wp.cw_mul(k_lin_d, dq_lin))
    f_out_ang = wp.cw_mul(one - locked_ang, fd_ang + y_ang + wp.cw_mul(k_ang_d, dq_ang))
    if joint_damping_f_out:
        joint_damping_f_out[tid] = wp.spatial_vector(wp.vec3(f_out_lin), wp.vec3(f_out_ang))

    if predict:
        y_lin += fd_lin
        y_ang += fd_ang

    # The torque about a COM is summed in float64: far from the COM, the joint torque nearly cancels r x f.
    f_total = wp.transpose(wp.mat33d(L)) * y_lin
    t_total = wp.transpose(wp.mat33d(G)) * y_ang
    force = wp.vec3(f_total)
    child_wrench_at_com = wp.spatial_vector(force, wp.vec3(t_total + wp.cross(wp.vec3d(r_c), f_total)))
    scale = wp.where(predict, 1.0, dt)
    if id_p >= 0:
        parent_torque = wp.vec3(t_total + wp.cross(wp.vec3d(r_p), f_total))
        wp.atomic_sub(body_wrench, id_p, wp.spatial_vector(force, parent_torque) * scale)
    wp.atomic_add(body_wrench, id_c, child_wrench_at_com * scale)

    # record the damping's part of the inbound joint wrench, as in apply_joint_forces
    if joint_impulse:
        wp.atomic_add(joint_impulse, tid, child_wrench_at_com * dt)


@wp.kernel(enable_backward=False)
def reset_joint_damping_forces(
    joint_world: wp.array[wp.int32],
    world_mask: wp.array[wp.bool],
    world_count: int,
    joint_damping_f: wp.array[wp.spatial_vector],
):
    tid = wp.tid()
    if reset_world_selected(joint_world[tid], world_mask, world_count):
        joint_damping_f[tid] = wp.spatial_vector()


@wp.func
def update_joint_axis_limits(axis: wp.vec3, limit_lower: float, limit_upper: float, input_limits: wp.spatial_vector):
    # update the 3D linear/angular limits (spatial_vector [lower, upper]) given the axis vector and limits
    lo_temp = axis * limit_lower
    up_temp = axis * limit_upper
    lo = vec_min(lo_temp, up_temp)
    up = vec_max(lo_temp, up_temp)
    input_lower = wp.spatial_top(input_limits)
    input_upper = wp.spatial_bottom(input_limits)
    lower = vec_min(input_lower, lo)
    upper = vec_max(input_upper, up)
    return wp.spatial_vector(lower, upper)


@wp.func
def update_joint_axis_weighted_target(
    axis: wp.vec3, target: float, weight: float, input_target_weight: wp.spatial_vector
):
    axis_targets = wp.spatial_top(input_target_weight)
    axis_weights = wp.spatial_bottom(input_target_weight)

    weighted_axis = axis * weight
    axis_targets += weighted_axis * target  # weighted target (to be normalized later by sum of weights)
    axis_weights += vec_abs(weighted_axis)

    return wp.spatial_vector(axis_targets, axis_weights)


@wp.kernel
def solve_body_joints(
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_com: wp.array[wp.vec3],
    body_inv_m: wp.array[float],
    body_inv_I: wp.array[wp.mat33],
    joint_type: wp.array[int],
    joint_enabled: wp.array[bool],
    joint_parent: wp.array[int],
    joint_child: wp.array[int],
    joint_X_p: wp.array[wp.transform],
    joint_X_c: wp.array[wp.transform],
    joint_limit_lower: wp.array[float],
    joint_limit_upper: wp.array[float],
    joint_qd_start: wp.array[int],
    joint_target_q_start: wp.array[int],
    joint_dof_dim: wp.array2d[int],
    joint_axis: wp.array[wp.vec3],
    joint_target_q: wp.array[float],
    joint_target_qd: wp.array[float],
    joint_target_ke: wp.array[float],
    joint_target_kd: wp.array[float],
    joint_linear_compliance: float,
    joint_angular_compliance: float,
    angular_relaxation: float,
    linear_relaxation: float,
    dt: float,
    deltas: wp.array[wp.spatial_vector],
    joint_impulse: wp.array[wp.spatial_vector],
):
    tid = wp.tid()
    type = joint_type[tid]

    if not joint_enabled[tid]:
        return
    if type == JointType.FREE or type == JointType.ROD:
        return

    # rigid body indices of the child and parent
    id_c = joint_child[tid]
    id_p = joint_parent[tid]

    X_pj = joint_X_p[tid]
    X_cj = joint_X_c[tid]

    X_wp = X_pj
    m_inv_p = 0.0
    I_inv_p = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    pose_p = X_pj
    com_p = wp.vec3(0.0)
    vel_p = wp.vec3(0.0)
    omega_p = wp.vec3(0.0)
    # parent transform and moment arm
    if id_p >= 0:
        pose_p = body_q[id_p]
        X_wp = pose_p * X_wp
        com_p = body_com[id_p]
        m_inv_p = body_inv_m[id_p]
        I_inv_p = body_inv_I[id_p]
        vel_p = wp.spatial_top(body_qd[id_p])
        omega_p = wp.spatial_bottom(body_qd[id_p])

    # child transform and moment arm
    pose_c = body_q[id_c]
    X_wc = pose_c * X_cj
    com_c = body_com[id_c]
    m_inv_c = body_inv_m[id_c]
    I_inv_c = body_inv_I[id_c]
    vel_c = wp.spatial_top(body_qd[id_c])
    omega_c = wp.spatial_bottom(body_qd[id_c])

    if m_inv_p == 0.0 and m_inv_c == 0.0:
        # connection between two immovable bodies
        return

    # accumulate constraint deltas
    lin_delta_p = wp.vec3(0.0)
    ang_delta_p = wp.vec3(0.0)
    lin_delta_c = wp.vec3(0.0)
    ang_delta_c = wp.vec3(0.0)

    # joint connection points
    x_p = wp.transform_get_translation(X_wp)
    x_c = wp.transform_get_translation(X_wc)

    linear_compliance = joint_linear_compliance
    angular_compliance = joint_angular_compliance

    axis_start = joint_qd_start[tid]
    target_axis_start = joint_target_q_start[tid]
    lin_axis_count = joint_dof_dim[tid, 0]
    ang_axis_count = joint_dof_dim[tid, 1]

    # turn the frames so a single angular axis is their +X or -X axis: rows along or about other axes couple
    q_p = wp.transform_get_rotation(X_wp)
    q_c = wp.transform_get_rotation(X_wc)
    twist_axis = wp.vec3(1.0, 0.0, 0.0)
    if ang_axis_count == 1:
        ang_axis = joint_axis[axis_start + lin_axis_count]
        twist_axis = wp.vec3(wp.sign(ang_axis[0]), 0.0, 0.0)
        if ang_axis[1] != 0.0 or ang_axis[2] != 0.0:
            q_align = wp.quat_between_vectors(twist_axis, ang_axis)
            q_p = q_p * q_align
            q_c = q_c * q_align
            # linear axes are given in the joint frame, and a hinge along a frame axis already has its own linear row
            if lin_axis_count == 0 and (ang_axis[0] != 0.0 or ang_axis[1] * ang_axis[2] != 0.0):
                X_wp = wp.transform(x_p, q_p)
                X_wc = wp.transform(x_c, q_c)

    rel_pose = wp.transform_inverse(X_wp) * X_wc
    rel_p = wp.transform_get_translation(rel_pose)

    world_com_p = wp.transform_point(pose_p, com_p)
    world_com_c = wp.transform_point(pose_c, com_c)

    # handle positional constraints
    if type == JointType.DISTANCE:
        r_p = x_p - world_com_p
        r_c = x_c - world_com_c
        lower = joint_limit_lower[axis_start]
        upper = joint_limit_upper[axis_start]
        if lower < 0.0 and upper < 0.0:
            # no limits
            return
        anchor_delta = x_c - x_p
        d = wp.length(anchor_delta)
        err = 0.0
        if lower >= 0.0 and d < lower:
            err = d - lower
        elif upper >= 0.0 and d > upper:
            err = d - upper

        if wp.abs(err) > 1e-9:
            # compute gradients
            if d > 1e-9:
                linear_c = anchor_delta / d
            else:
                com_delta = world_com_c - world_com_p
                if wp.length_sq(com_delta) > 1e-18:
                    linear_c = wp.normalize(com_delta)
                else:
                    # The parent joint frame supplies a stable direction when the geometry cannot.
                    linear_c = wp.transform_vector(X_wp, wp.vec3(1.0, 0.0, 0.0))
            linear_p = -linear_c
            angular_p = -wp.cross(r_p, linear_c)
            angular_c = wp.cross(r_c, linear_c)
            # constraint time derivative
            derr = (
                wp.dot(linear_p, vel_p)
                + wp.dot(linear_c, vel_c)
                + wp.dot(angular_p, omega_p)
                + wp.dot(angular_c, omega_c)
            )
            lambda_in = 0.0
            compliance = linear_compliance
            ke = joint_target_ke[axis_start]
            if ke > 0.0:
                compliance = 1.0 / ke
            damping = joint_target_kd[axis_start]
            d_lambda = compute_positional_correction(
                err,
                derr,
                pose_p,
                pose_c,
                m_inv_p,
                m_inv_c,
                I_inv_p,
                I_inv_c,
                linear_p,
                linear_c,
                angular_p,
                angular_c,
                lambda_in,
                compliance,
                damping,
                dt,
            )

            lin_delta_p += linear_p * (d_lambda * linear_relaxation)
            ang_delta_p += angular_p * (d_lambda * angular_relaxation)
            lin_delta_c += linear_c * (d_lambda * linear_relaxation)
            ang_delta_c += angular_c * (d_lambda * angular_relaxation)

    else:
        # compute joint target, stiffness, damping
        axis_limits = wp.spatial_vector(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

        axis_target_pos_ke = wp.spatial_vector()
        axis_target_vel_kd = wp.spatial_vector()
        # avoid a for loop here since local variables would need to be modified which is not yet differentiable
        if lin_axis_count > 0:
            axis = joint_axis[axis_start]
            lo_temp = axis * joint_limit_lower[axis_start]
            up_temp = axis * joint_limit_upper[axis_start]
            axis_limits = wp.spatial_vector(vec_min(lo_temp, up_temp), vec_max(lo_temp, up_temp))
            ke = joint_target_ke[axis_start]
            kd = joint_target_kd[axis_start]
            target_pos = joint_target_q[target_axis_start]
            target_vel = joint_target_qd[axis_start]
            if ke > 0.0:  # has position control
                axis_target_pos_ke = update_joint_axis_weighted_target(axis, target_pos, ke, axis_target_pos_ke)
            if kd > 0.0:  # has velocity control
                axis_target_vel_kd = update_joint_axis_weighted_target(axis, target_vel, kd, axis_target_vel_kd)
        if lin_axis_count > 1:
            axis_idx = axis_start + 1
            target_axis_idx = target_axis_start + 1
            axis = joint_axis[axis_idx]
            lower = joint_limit_lower[axis_idx]
            upper = joint_limit_upper[axis_idx]
            axis_limits = update_joint_axis_limits(axis, lower, upper, axis_limits)
            ke = joint_target_ke[axis_idx]
            kd = joint_target_kd[axis_idx]
            target_pos = joint_target_q[target_axis_idx]
            target_vel = joint_target_qd[axis_idx]
            if ke > 0.0:  # has position control
                axis_target_pos_ke = update_joint_axis_weighted_target(axis, target_pos, ke, axis_target_pos_ke)
            if kd > 0.0:  # has velocity control
                axis_target_vel_kd = update_joint_axis_weighted_target(axis, target_vel, kd, axis_target_vel_kd)
        if lin_axis_count > 2:
            axis_idx = axis_start + 2
            target_axis_idx = target_axis_start + 2
            axis = joint_axis[axis_idx]
            lower = joint_limit_lower[axis_idx]
            upper = joint_limit_upper[axis_idx]
            axis_limits = update_joint_axis_limits(axis, lower, upper, axis_limits)
            ke = joint_target_ke[axis_idx]
            kd = joint_target_kd[axis_idx]
            target_pos = joint_target_q[target_axis_idx]
            target_vel = joint_target_qd[axis_idx]
            if ke > 0.0:  # has position control
                axis_target_pos_ke = update_joint_axis_weighted_target(axis, target_pos, ke, axis_target_pos_ke)
            if kd > 0.0:  # has velocity control
                axis_target_vel_kd = update_joint_axis_weighted_target(axis, target_vel, kd, axis_target_vel_kd)

        axis_target_pos = wp.spatial_top(axis_target_pos_ke)
        axis_stiffness = wp.spatial_bottom(axis_target_pos_ke)
        axis_target_vel = wp.spatial_top(axis_target_vel_kd)
        axis_damping = wp.spatial_bottom(axis_target_vel_kd)
        for i in range(3):
            if axis_stiffness[i] > 0.0:
                axis_target_pos[i] /= axis_stiffness[i]
        for i in range(3):
            if axis_damping[i] > 0.0:
                axis_target_vel[i] /= axis_damping[i]
        axis_limits_lower = wp.spatial_top(axis_limits)
        axis_limits_upper = wp.spatial_bottom(axis_limits)

        # A relative offset can contain both valid joint motion and error. For example,
        # a prismatic joint may be 0.5 m along its free axis and 1 m off it.
        # Start from the current offset so unconstrained coordinates keep their extension.
        projected_rel_p = rel_p
        for dim in range(3):
            lower = axis_limits_lower[dim]
            upper = axis_limits_upper[dim]
            # Limit violations project to the nearest admissible boundary.
            if rel_p[dim] < lower:
                projected_rel_p[dim] = lower
            elif rel_p[dim] > upper:
                projected_rel_p[dim] = upper
            # A position-driven coordinate projects to its target. Locked coordinates
            # have zero-width limits above and therefore already project to zero.
            elif axis_stiffness[dim] > 0.0:
                projected_rel_p[dim] = wp.clamp(axis_target_pos[dim], lower, upper)

        frame_p = wp.quat_to_matrix(wp.transform_get_rotation(X_wp))
        # Use the admissible point for the parent lever arm: the parent anchor would
        # discard valid extension, while the child anchor would include separation error.
        r_p = wp.transform_point(X_wp, projected_rel_p) - world_com_p
        r_c = x_c - world_com_c

        # for loop will be unrolled, so we can modify local variables
        for dim in range(3):
            e = rel_p[dim]

            # compute gradients
            linear_c = wp.vec3(frame_p[0, dim], frame_p[1, dim], frame_p[2, dim])
            linear_p = -linear_c
            angular_p = -wp.cross(r_p, linear_c)
            angular_c = wp.cross(r_c, linear_c)
            # constraint time derivative
            derr = (
                wp.dot(linear_p, vel_p)
                + wp.dot(linear_c, vel_c)
                + wp.dot(angular_p, omega_p)
                + wp.dot(angular_c, omega_c)
            )

            err = 0.0
            compliance = linear_compliance
            damping = 0.0

            target_vel = axis_target_vel[dim]
            derr_rel = derr - target_vel

            # consider joint limits irrespective of axis mode
            lower = axis_limits_lower[dim]
            upper = axis_limits_upper[dim]
            if e < lower:
                err = e - lower
            elif e > upper:
                err = e - upper
            else:
                target_pos = axis_target_pos[dim]
                target_pos = wp.clamp(target_pos, lower, upper)

                if axis_stiffness[dim] > 0.0:
                    err = e - target_pos
                    compliance = 1.0 / axis_stiffness[dim]
                    damping = axis_damping[dim]
                elif axis_damping[dim] > 0.0:
                    compliance = 1.0 / axis_damping[dim]
                    damping = axis_damping[dim]

            if wp.abs(err) > 1e-9 or wp.abs(derr_rel) > 1e-9:
                lambda_in = 0.0
                d_lambda = compute_positional_correction(
                    err,
                    derr_rel,
                    pose_p,
                    pose_c,
                    m_inv_p,
                    m_inv_c,
                    I_inv_p,
                    I_inv_c,
                    linear_p,
                    linear_c,
                    angular_p,
                    angular_c,
                    lambda_in,
                    compliance,
                    damping,
                    dt,
                )

                lin_delta_p += linear_p * (d_lambda * linear_relaxation)
                ang_delta_p += angular_p * (d_lambda * angular_relaxation)
                lin_delta_c += linear_c * (d_lambda * linear_relaxation)
                ang_delta_c += angular_c * (d_lambda * angular_relaxation)

    # the joint's angular rows, collected below and solved together; a row left at zero takes no correction
    ang_rows = wp.mat33(0.0)
    ang_rhs = wp.vec3(0.0)
    ang_diag = wp.vec3(0.0)
    ang_limit = wp.vec3(0.0)
    ang_coupled = True

    if type == JointType.D6 and ang_axis_count >= 2:
        # constrain the intrinsic-Euler coordinates used by eval_fk, one per angular DOF
        ang_start = axis_start + lin_axis_count
        ang_target_start = target_axis_start + lin_axis_count
        angles, covectors = eval_angular_coordinates(
            joint_axis, ang_start, ang_axis_count, wp.transform_get_rotation(X_wp), wp.transform_get_rotation(X_wc)
        )
        omega_rel = omega_c - omega_p

        for dim in range(3):
            e = angles[dim]
            angular_c = covectors[dim]
            derr = wp.dot(angular_c, omega_rel)

            # the third coordinate of a 2-axis joint is locked
            lower = 0.0
            upper = 0.0
            ke = 0.0
            kd = 0.0
            target_pos = 0.0
            target_vel = 0.0
            if dim < ang_axis_count:
                lower = joint_limit_lower[ang_start + dim]
                upper = joint_limit_upper[ang_start + dim]
                ke = joint_target_ke[ang_start + dim]
                kd = joint_target_kd[ang_start + dim]
                target_pos = joint_target_q[ang_target_start + dim]
                target_vel = joint_target_qd[ang_start + dim]

            err = 0.0
            compliance = angular_compliance
            damping = 0.0
            if e < lower:
                err = e - lower
            elif e > upper:
                err = e - upper
            elif ke > 0.0:
                err = e - wp.clamp(target_pos, lower, upper)
                compliance = 1.0 / ke
                damping = kd
            elif kd > 0.0:
                compliance = 1.0 / kd
                damping = kd

            # a free coordinate takes no correction
            if e < lower or e > upper or lower == upper or ke > 0.0 or kd > 0.0:
                gamma = compliance * damping
                ang_rows[dim] = angular_c
                # (err + gamma * derr) * dt / (dt + gamma), with both fractions at most 1 to stay in float32 range
                ang_rhs[dim] = -(err * (dt / (dt + gamma)) + (derr - target_vel) * (dt * (gamma / (dt + gamma))))
                ang_diag[dim] = compliance / (dt + gamma)
                if lower < upper and (e < lower or e > upper):
                    ang_limit[dim] = -wp.sign(err)

        # near gimbal lock the coordinate rows turn parallel, where solving them together would turn the joint far
        # about the axis they share: there they keep the per-row solve
        inv_length = wp.vec3(0.0)
        for i in range(3):
            if wp.length_sq(ang_rows[i]) > 0.0:
                inv_length[i] = 1.0 / wp.length(ang_rows[i])
        g01 = wp.dot(ang_rows[0], ang_rows[1]) * inv_length[0] * inv_length[1]
        g02 = wp.dot(ang_rows[0], ang_rows[2]) * inv_length[0] * inv_length[2]
        g12 = wp.dot(ang_rows[1], ang_rows[2]) * inv_length[1] * inv_length[2]
        ang_coupled = 1.0 + 2.0 * g01 * g02 * g12 - g01 * g01 - g02 * g02 - g12 * g12 > 1.0e-4

    elif type == JointType.FIXED or type == JointType.PRISMATIC or type == JointType.REVOLUTE or type == JointType.D6:
        # handle angular constraints

        # The relative rotation fixes a hinge angle only modulo 2 pi, so measure it within pi of a reference instead
        # of within pi of zero; turning the child frame about the twist axis shifts only the twist error.
        angle_ref = 0.0
        if ang_axis_count == 1:
            ref_idx = axis_start + lin_axis_count
            lower = joint_limit_lower[ref_idx]
            upper = joint_limit_upper[ref_idx]
            if upper - lower < 2.0 * wp.pi:
                # every angle in the range reads correctly
                angle_ref = 0.5 * (lower + upper)
            elif lower <= -wp.pi and upper >= wp.pi:
                # follow the drive target, keeping the limits out of reach as they are from zero
                if joint_target_ke[ref_idx] > 0.0:
                    angle_ref = joint_target_q[target_axis_start + lin_axis_count]
                angle_ref = wp.clamp(angle_ref, lower + wp.pi, upper - wp.pi)
            # otherwise a limit within pi of zero stays enforceable near zero
            q_c = q_c * wp.quat_from_axis_angle(twist_axis, -angle_ref)

        # make quats lie in same hemisphere
        if wp.dot(q_p, q_c) < 0.0:
            q_c *= -1.0

        rel_q = wp.quat_inverse(q_p) * q_c

        qtwist = wp.normalize(wp.quat(rel_q[0], 0.0, 0.0, rel_q[3]))
        qswing = rel_q * wp.quat_inverse(qtwist)

        # decompose to a compound rotation each axis
        s = wp.sqrt(rel_q[0] * rel_q[0] + rel_q[3] * rel_q[3])
        invs = 1.0 / s
        invscube = invs * invs * invs

        # handle axis-angle joints

        # rescale twist from quaternion space to angular
        err_0 = 2.0 * wp.asin(wp.clamp(qtwist[0], -1.0, 1.0))
        err_1 = qswing[1]
        err_2 = qswing[2]
        # analytic gradients of swing-twist decomposition
        grad_0 = wp.quat(invs - rel_q[0] * rel_q[0] * invscube, 0.0, 0.0, -(rel_q[3] * rel_q[0]) * invscube)
        grad_1 = wp.quat(
            -rel_q[3] * (rel_q[3] * rel_q[2] + rel_q[0] * rel_q[1]) * invscube,
            rel_q[3] * invs,
            -rel_q[0] * invs,
            rel_q[0] * (rel_q[3] * rel_q[2] + rel_q[0] * rel_q[1]) * invscube,
        )
        grad_2 = wp.quat(
            rel_q[3] * (rel_q[3] * rel_q[1] - rel_q[0] * rel_q[2]) * invscube,
            rel_q[0] * invs,
            rel_q[3] * invs,
            rel_q[0] * (rel_q[2] * rel_q[0] - rel_q[3] * rel_q[1]) * invscube,
        )
        grad_0 *= 2.0 / wp.abs(qtwist[3])
        # grad_0 *= 2.0 / wp.sqrt(1.0-qtwist[0]*qtwist[0])	# derivative of asin(x) = 1/sqrt(1-x^2)

        # rescale swing
        swing_sq = qswing[3] * qswing[3]
        # if swing axis magnitude close to zero vector, just treat in quaternion space
        angularEps = 1.0e-4
        if swing_sq + angularEps < 1.0:
            d = wp.sqrt(1.0 - qswing[3] * qswing[3])
            theta = 2.0 * wp.acos(wp.clamp(qswing[3], -1.0, 1.0))
            scale = theta / d

            err_1 *= scale
            err_2 *= scale

            grad_1 *= scale
            grad_2 *= scale

        errs = wp.vec3(err_0 + twist_axis[0] * angle_ref, err_1, err_2)
        grad_x = wp.vec3(grad_0[0], grad_1[0], grad_2[0])
        grad_y = wp.vec3(grad_0[1], grad_1[1], grad_2[1])
        grad_z = wp.vec3(grad_0[2], grad_1[2], grad_2[2])
        grad_w = wp.vec3(grad_0[3], grad_1[3], grad_2[3])

        # compute joint target, stiffness, damping
        axis_limits = wp.spatial_vector(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

        axis_target_pos_ke = wp.spatial_vector()  # [weighted_target_pos, ke_weights]
        axis_target_vel_kd = wp.spatial_vector()  # [weighted_target_vel, kd_weights]
        # avoid a for loop here since local variables would need to be modified which is not yet differentiable
        if ang_axis_count > 0:
            axis_idx = axis_start + lin_axis_count
            target_axis_idx = target_axis_start + lin_axis_count
            axis = joint_axis[axis_idx]
            if ang_axis_count == 1:
                axis = twist_axis
            lo_temp = axis * joint_limit_lower[axis_idx]
            up_temp = axis * joint_limit_upper[axis_idx]
            axis_limits = wp.spatial_vector(vec_min(lo_temp, up_temp), vec_max(lo_temp, up_temp))
            ke = joint_target_ke[axis_idx]
            kd = joint_target_kd[axis_idx]
            target_pos = joint_target_q[target_axis_idx]
            target_vel = joint_target_qd[axis_idx]
            if ke > 0.0:  # has position control
                axis_target_pos_ke = update_joint_axis_weighted_target(axis, target_pos, ke, axis_target_pos_ke)
            if kd > 0.0:  # has velocity control
                axis_target_vel_kd = update_joint_axis_weighted_target(axis, target_vel, kd, axis_target_vel_kd)
        if ang_axis_count > 1:
            axis_idx = axis_start + lin_axis_count + 1
            target_axis_idx = target_axis_start + lin_axis_count + 1
            axis = joint_axis[axis_idx]
            lower = joint_limit_lower[axis_idx]
            upper = joint_limit_upper[axis_idx]
            axis_limits = update_joint_axis_limits(axis, lower, upper, axis_limits)
            ke = joint_target_ke[axis_idx]
            kd = joint_target_kd[axis_idx]
            target_pos = joint_target_q[target_axis_idx]
            target_vel = joint_target_qd[axis_idx]
            if ke > 0.0:  # has position control
                axis_target_pos_ke = update_joint_axis_weighted_target(axis, target_pos, ke, axis_target_pos_ke)
            if kd > 0.0:  # has velocity control
                axis_target_vel_kd = update_joint_axis_weighted_target(axis, target_vel, kd, axis_target_vel_kd)
        if ang_axis_count > 2:
            axis_idx = axis_start + lin_axis_count + 2
            target_axis_idx = target_axis_start + lin_axis_count + 2
            axis = joint_axis[axis_idx]
            lower = joint_limit_lower[axis_idx]
            upper = joint_limit_upper[axis_idx]
            axis_limits = update_joint_axis_limits(axis, lower, upper, axis_limits)
            ke = joint_target_ke[axis_idx]
            kd = joint_target_kd[axis_idx]
            target_pos = joint_target_q[target_axis_idx]
            target_vel = joint_target_qd[axis_idx]
            if ke > 0.0:  # has position control
                axis_target_pos_ke = update_joint_axis_weighted_target(axis, target_pos, ke, axis_target_pos_ke)
            if kd > 0.0:  # has velocity control
                axis_target_vel_kd = update_joint_axis_weighted_target(axis, target_vel, kd, axis_target_vel_kd)

        axis_target_pos = wp.spatial_top(axis_target_pos_ke)
        axis_stiffness = wp.spatial_bottom(axis_target_pos_ke)
        axis_target_vel = wp.spatial_top(axis_target_vel_kd)
        axis_damping = wp.spatial_bottom(axis_target_vel_kd)
        for i in range(3):
            if axis_stiffness[i] > 0.0:
                axis_target_pos[i] /= axis_stiffness[i]
        for i in range(3):
            if axis_damping[i] > 0.0:
                axis_target_vel[i] /= axis_damping[i]
        axis_limits_lower = wp.spatial_top(axis_limits)
        axis_limits_upper = wp.spatial_bottom(axis_limits)

        for dim in range(3):
            e = errs[dim]

            # analytic gradients of swing-twist decomposition
            grad = wp.quat(grad_x[dim], grad_y[dim], grad_z[dim], grad_w[dim])

            quat_c = 0.5 * q_p * grad * wp.quat_inverse(q_c)
            angular_c = wp.vec3(quat_c[0], quat_c[1], quat_c[2])
            angular_p = -angular_c
            # time derivative of the constraint
            derr = wp.dot(angular_p, omega_p) + wp.dot(angular_c, omega_c)

            err = 0.0
            compliance = angular_compliance
            damping = 0.0

            target_vel = axis_target_vel[dim]
            angular_c_len = wp.length(angular_c)
            derr_rel = derr - target_vel * angular_c_len

            # consider joint limits irrespective of mode
            lower = axis_limits_lower[dim]
            upper = axis_limits_upper[dim]
            if e < lower:
                err = e - lower
            elif e > upper:
                err = e - upper
            else:
                target_pos = axis_target_pos[dim]
                target_pos = wp.clamp(target_pos, lower, upper)

                if axis_stiffness[dim] > 0.0:
                    err = e - target_pos
                    compliance = 1.0 / axis_stiffness[dim]
                    damping = axis_damping[dim]
                elif axis_damping[dim] > 0.0:
                    damping = axis_damping[dim]
                    compliance = 1.0 / axis_damping[dim]

            # a free row takes no correction
            if e < lower or e > upper or lower == upper or axis_stiffness[dim] > 0.0 or axis_damping[dim] > 0.0:
                gamma = compliance * damping
                ang_rows[dim] = angular_c
                # (err + gamma * derr) * dt / (dt + gamma), with both fractions at most 1 to stay in float32 range
                ang_rhs[dim] = -(err * (dt / (dt + gamma)) + derr_rel * (dt * (gamma / (dt + gamma))))
                ang_diag[dim] = compliance / (dt + gamma)
                if lower < upper and (e < lower or e > upper):
                    ang_limit[dim] = -wp.sign(err)

    # the angular rows move the same two bodies and couple through their inertia: solved one at a time, their
    # corrections mostly turn a slender link about its long axis, and the joint sags or drifts under load
    if wp.ddot(ang_rows, ang_rows) > 0.0:
        q_body_p = wp.transform_get_rotation(pose_p)
        q_body_c = wp.transform_get_rotation(pose_c)
        torque = solve_angular_rows(
            ang_rows, ang_rhs, ang_diag, ang_limit, ang_coupled, q_body_p, q_body_c, I_inv_p * dt, I_inv_c * dt
        )
        ang_delta_p -= torque * angular_relaxation
        ang_delta_c += torque * angular_relaxation

    if id_p >= 0:
        wp.atomic_add(deltas, id_p, wp.spatial_vector(lin_delta_p, ang_delta_p))
    if id_c >= 0:
        wp.atomic_add(deltas, id_c, wp.spatial_vector(lin_delta_c, ang_delta_c))

    # Optionally accumulate the child-side spatial impulse for this joint.
    # The convention matches `body_parent_f`: incoming joint wrench in world
    # frame, referenced to the child body's COM (see `r_c` above which is
    # measured from the child COM).
    if joint_impulse:
        wp.atomic_add(joint_impulse, tid, wp.spatial_vector(lin_delta_c, ang_delta_c))


@wp.func
def _joint_mimic_effective_mass(
    body: int,
    gradient: wp.spatial_vector,
    body_q: wp.array[wp.transform],
    body_inv_m: wp.array[float],
    body_inv_I: wp.array[wp.mat33],
):
    """Return the inverse effective mass for one maximal-coordinate gradient."""
    if body < 0:
        return float(0.0)
    linear = wp.spatial_top(gradient)
    angular = wp.spatial_bottom(gradient)
    body_rotation = wp.transform_get_rotation(body_q[body])
    angular_body = wp.quat_rotate_inv(body_rotation, angular)
    return body_inv_m[body] * wp.length_sq(linear) + wp.dot(angular_body, body_inv_I[body] * angular_body)


@wp.kernel(module="unique")
def solve_joint_mimics(
    body_q: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    body_inv_m: wp.array[float],
    body_inv_I: wp.array[wp.mat33],
    joint_type: wp.array[int],
    joint_enabled: wp.array[bool],
    joint_parent: wp.array[int],
    joint_child: wp.array[int],
    joint_X_p: wp.array[wp.transform],
    joint_X_c: wp.array[wp.transform],
    joint_qd_start: wp.array[int],
    joint_dof_dim: wp.array2d[int],
    joint_axis: wp.array[wp.vec3],
    joint_mimic_joint: wp.array[int],
    joint_mimic_coeffs: wp.array[wp.vec2],
    angular_relaxation: float,
    linear_relaxation: float,
    dt: float,
    deltas: wp.array[wp.spatial_vector],
    joint_impulse: wp.array[wp.spatial_vector],
):
    """Solve joint-owned mimic relationships as coupled maximal-coordinate constraints."""
    follower = wp.tid()
    reference = joint_mimic_joint[follower]
    if reference < 0 or not joint_enabled[follower] or not joint_enabled[reference]:
        return

    follower_type = joint_type[follower]
    reference_type = joint_type[reference]
    follower_supported = (
        follower_type == JointType.PRISMATIC or follower_type == JointType.REVOLUTE or follower_type == JointType.D6
    )
    reference_supported = (
        reference_type == JointType.PRISMATIC or reference_type == JointType.REVOLUTE or reference_type == JointType.D6
    )
    if not follower_supported or not reference_supported:
        return

    follower_parent = joint_parent[follower]
    follower_child = joint_child[follower]
    reference_parent = joint_parent[reference]
    reference_child = joint_child[reference]
    coordinate_count = joint_dof_dim[follower, 0] + joint_dof_dim[follower, 1]
    follower_linear_count = joint_dof_dim[follower, 0]
    coeffs = joint_mimic_coeffs[follower]
    offset = coeffs[0]
    multiplier = coeffs[1]

    # A dynamic bound keeps Warp from unrolling this large body and its adjoint.
    for component in range(coordinate_count):
        follower_q, follower_parent_gradient, follower_child_gradient = eval_joint_mimic_coordinate(
            follower,
            component,
            body_q,
            body_com,
            joint_type,
            joint_parent,
            joint_child,
            joint_X_p,
            joint_X_c,
            joint_qd_start,
            joint_dof_dim,
            joint_axis,
        )
        reference_q, reference_parent_gradient, reference_child_gradient = eval_joint_mimic_coordinate(
            reference,
            component,
            body_q,
            body_com,
            joint_type,
            joint_parent,
            joint_child,
            joint_X_p,
            joint_X_c,
            joint_qd_start,
            joint_dof_dim,
            joint_axis,
        )

        error = follower_q - offset - multiplier * reference_q
        if component >= follower_linear_count:
            error = wp.atan2(wp.sin(error), wp.cos(error))

        gradient_0 = follower_parent_gradient
        gradient_1 = follower_child_gradient
        gradient_2 = reference_parent_gradient * -multiplier
        gradient_3 = reference_child_gradient * -multiplier
        impulse_reference_child = gradient_3

        body_0 = follower_parent
        body_1 = follower_child
        body_2 = reference_parent
        body_3 = reference_child

        # A serial pair shares the reference child with the follower parent.
        # Merge equal body indices before computing effective mass so the cross
        # terms of the combined maximal-coordinate gradient are retained.
        if body_1 >= 0 and body_1 == body_0:
            gradient_0 += gradient_1
            body_1 = -1
        if body_2 >= 0:
            if body_2 == body_0:
                gradient_0 += gradient_2
                body_2 = -1
            elif body_2 == body_1:
                gradient_1 += gradient_2
                body_2 = -1
        if body_3 >= 0:
            if body_3 == body_0:
                gradient_0 += gradient_3
                body_3 = -1
            elif body_3 == body_1:
                gradient_1 += gradient_3
                body_3 = -1
            elif body_3 == body_2:
                gradient_2 += gradient_3
                body_3 = -1

        effective_mass = _joint_mimic_effective_mass(body_0, gradient_0, body_q, body_inv_m, body_inv_I)
        effective_mass += _joint_mimic_effective_mass(body_1, gradient_1, body_q, body_inv_m, body_inv_I)
        effective_mass += _joint_mimic_effective_mass(body_2, gradient_2, body_q, body_inv_m, body_inv_I)
        effective_mass += _joint_mimic_effective_mass(body_3, gradient_3, body_q, body_inv_m, body_inv_I)
        if effective_mass == 0.0:
            continue

        relaxation = linear_relaxation
        if component >= follower_linear_count:
            relaxation = angular_relaxation
        delta_lambda = -error / (dt * effective_mass) * relaxation

        if body_0 >= 0:
            wp.atomic_add(deltas, body_0, gradient_0 * delta_lambda)
        if body_1 >= 0:
            wp.atomic_add(deltas, body_1, gradient_1 * delta_lambda)
        if body_2 >= 0:
            wp.atomic_add(deltas, body_2, gradient_2 * delta_lambda)
        if body_3 >= 0:
            wp.atomic_add(deltas, body_3, gradient_3 * delta_lambda)

        if joint_impulse:
            wp.atomic_add(joint_impulse, follower, follower_child_gradient * delta_lambda)
            wp.atomic_add(joint_impulse, reference, impulse_reference_child * delta_lambda)


@wp.func
def compute_contact_constraint_delta(
    err: float,
    tf_a: wp.transform,
    tf_b: wp.transform,
    m_inv_a: float,
    m_inv_b: float,
    I_inv_a: wp.mat33,
    I_inv_b: wp.mat33,
    linear_a: wp.vec3,
    linear_b: wp.vec3,
    angular_a: wp.vec3,
    angular_b: wp.vec3,
    relaxation: float,
    dt: float,
) -> float:
    denom = 0.0
    denom += wp.length_sq(linear_a) * m_inv_a
    denom += wp.length_sq(linear_b) * m_inv_b

    q1 = wp.transform_get_rotation(tf_a)
    q2 = wp.transform_get_rotation(tf_b)

    # Eq. 2-3 (make sure to project into the frame of the body)
    rot_angular_a = wp.quat_rotate_inv(q1, angular_a)
    rot_angular_b = wp.quat_rotate_inv(q2, angular_b)

    denom += wp.dot(rot_angular_a, I_inv_a * rot_angular_a)
    denom += wp.dot(rot_angular_b, I_inv_b * rot_angular_b)

    delta_lambda = -err
    if denom > 0.0:
        delta_lambda /= dt * denom

    return delta_lambda * relaxation


@wp.func
def compute_positional_correction(
    err: float,
    derr: float,
    tf_a: wp.transform,
    tf_b: wp.transform,
    m_inv_a: float,
    m_inv_b: float,
    I_inv_a: wp.mat33,
    I_inv_b: wp.mat33,
    linear_a: wp.vec3,
    linear_b: wp.vec3,
    angular_a: wp.vec3,
    angular_b: wp.vec3,
    lambda_in: float,
    compliance: float,
    damping: float,
    dt: float,
) -> float:
    denom = 0.0
    denom += wp.length_sq(linear_a) * m_inv_a
    denom += wp.length_sq(linear_b) * m_inv_b

    q1 = wp.transform_get_rotation(tf_a)
    q2 = wp.transform_get_rotation(tf_b)

    # Eq. 2-3 (make sure to project into the frame of the body)
    rot_angular_a = wp.quat_rotate_inv(q1, angular_a)
    rot_angular_b = wp.quat_rotate_inv(q2, angular_b)

    denom += wp.dot(rot_angular_a, I_inv_a * rot_angular_a)
    denom += wp.dot(rot_angular_b, I_inv_b * rot_angular_b)

    alpha = compliance
    gamma = compliance * damping

    delta_lambda = -(err + alpha * lambda_in + gamma * derr)
    if denom + alpha > 0.0:
        delta_lambda /= (dt + gamma) * denom + alpha / dt

    return delta_lambda


@wp.func
def rows_inverse_inertia(rows: wp.mat33, q: wp.quat, I_inv: wp.mat33):
    """Return ``rows * W * rows^T`` for a body of orientation ``q`` whose world inverse inertia is ``W``."""
    # in the body's frame, where its inverse inertia is I_inv
    v0 = wp.quat_rotate_inv(q, rows[0])
    v1 = wp.quat_rotate_inv(q, rows[1])
    v2 = wp.quat_rotate_inv(q, rows[2])
    w0 = I_inv * v0
    w1 = I_inv * v1
    w2 = I_inv * v2
    k01 = wp.dot(v0, w1)
    k02 = wp.dot(v0, w2)
    k12 = wp.dot(v1, w2)
    return wp.mat33(wp.dot(v0, w0), k01, k02, k01, wp.dot(v1, w1), k12, k02, k12, wp.dot(v2, w2))


@wp.func
def solve_unit_diagonal(k: wp.mat33, s: wp.vec3, rhs: wp.vec3, coupled: bool):
    """Solve ``k * x = rhs`` on the rows whose scale ``s`` is nonzero, where ``s`` gives ``k`` a unit diagonal.

    Rows with a zero scale get zero. An uncoupled system keeps the per-row solution ``s * s * rhs``, and a nearly
    singular one moves to it.
    """
    a = k[0, 1] * s[0] * s[1]
    b = k[0, 2] * s[0] * s[2]
    c = k[1, 2] * s[1] * s[2]
    x = wp.cw_mul(s, rhs)
    # LDL^T of the scaled system [[1, a, b], [a, 1, c], [b, c, 1]], whose first pivot is 1; its smallest eigenvalue is
    # at most pivot_2
    pivot_2 = 1.0 - a * a
    if coupled and pivot_2 > 4.0e-5:
        l = (c - a * b) / pivot_2
        pivot_3 = 1.0 - b * b - l * (c - a * b)
        # float32 cannot solve a nearly singular system, so as its smallest eigenvalue falls from 1.5e-4 to 4e-5 the
        # solve blends into the per-row one, without the jump of a cutoff; the determinant over the sum of the 2x2
        # principal minors bounds that eigenvalue from below within a factor of 3
        eig_min = pivot_2 * pivot_3 / (3.0 - a * a - b * b - c * c)
        blend = wp.clamp((eig_min - 4.0e-5) / (1.5e-4 - 4.0e-5), 0.0, 1.0)
        if blend > 0.0:
            y_2 = x[1] - a * x[0]
            x_3 = (x[2] - b * x[0] - l * y_2) / pivot_3
            x_2 = y_2 / pivot_2 - l * x_3
            x += blend * (wp.vec3(x[0] - a * x_2 - b * x_3, x_2, x_3) - x)
    return wp.cw_mul(s, x)


@wp.func
def limit_rows_held(k: wp.mat33, s: wp.vec3, rhs: wp.vec3, limit: wp.vec3, coupled: bool):
    """Pick the limit rows to let go when one would pull: return 0 for each of them and 1 for every other row.

    Of the sets of limit rows let go whose solution pulls on no limit row, it takes the one whose solution has the
    lowest energy ``0.5 * x.k.x - rhs.x``: where the solve is exact, the minimum of the rows' quadratic program under
    the limits.
    """
    # a row that drops out takes no correction, and its diagonal can be infinite
    for i in range(3):
        if s[i] == 0.0:
            k[i, i] = 0.0
            rhs[i] = 0.0
    # the pick is the same for any positive multiple of rhs: scale it so the energies stay in float32 range
    rhs = rhs / wp.max(wp.abs(wp.cw_mul(s, rhs)))
    # letting go of every limit row pulls on none
    best = wp.vec3(1.0) - wp.abs(limit)
    lowest = float(wp.inf)
    drop = int(1)
    while drop < 8:
        held = wp.vec3(1.0)
        for i in range(3):
            if limit[i] != 0.0 and (drop >> i) & 1 == 1:
                held[i] = 0.0
        x = solve_unit_diagonal(k, wp.cw_mul(s, held), rhs, coupled)
        energy = 0.5 * wp.dot(x, k * x) - wp.dot(rhs, x)
        if wp.min(wp.cw_mul(limit, x)) >= 0.0 and energy < lowest:
            lowest = energy
            best = held
        drop += 1
    return best


@wp.func_grad(limit_rows_held)
def adj_limit_rows_held(k: wp.mat33, s: wp.vec3, rhs: wp.vec3, limit: wp.vec3, coupled: bool, adj_held: wp.vec3):
    # the rows held change only where the solution jumps, so they have no gradient
    pass


@wp.func
def solve_angular_rows(
    rows: wp.mat33,
    rhs: wp.vec3,
    diag: wp.vec3,
    limit: wp.vec3,
    coupled: bool,
    q_p: wp.quat,
    q_c: wp.quat,
    I_inv_p: wp.mat33,
    I_inv_c: wp.mat33,
):
    """Solve a joint's angular rows as one system and return the angular correction they apply to the child body.

    Each row of ``rows`` is a row's angular gradient for the child body (the parent's is its negative); a zero row
    takes no correction. ``rhs`` and ``diag`` hold each row's right-hand side and compliance term times
    ``dt / (dt + compliance * damping)``, and ``I_inv_p`` and ``I_inv_c`` are the bodies' inverse inertia times ``dt``,
    which keeps a compliance term in float32 range wherever ``compliance / dt`` is. ``limit`` is 1 for a row past its
    lower limit and -1 past its upper limit. Rows that are not ``coupled`` keep the per-row solve.
    """
    k = rows_inverse_inertia(rows, q_c, I_inv_c) + wp.diag(diag)
    # the world and static or kinematic parents do not turn
    if wp.trace(I_inv_p) > 0.0:
        k += rows_inverse_inertia(rows, q_p, I_inv_p)
    # scale each row by its diagonal, so the system has a unit diagonal whatever the inertia and compliance;
    # a row that neither body can turn about drops out
    s = wp.vec3(0.0)
    for i in range(3):
        if k[i, i] > 0.0 and not wp.isinf(k[i, i]):
            s[i] = 1.0 / wp.sqrt(k[i, i])
    d_lambda = solve_unit_diagonal(k, s, rhs, coupled)
    # a limit only pushes the joint back into its range: when a limit row would pull, the rows are solved again with
    # the limit rows let go that limit_rows_held picks, so gradients flow through this one solve
    if wp.min(wp.cw_mul(limit, d_lambda)) < 0.0:
        d_lambda = solve_unit_diagonal(k, wp.cw_mul(s, limit_rows_held(k, s, rhs, limit, coupled)), rhs, coupled)
    return wp.transpose(rows) * d_lambda


@wp.func
def _contact_friction(
    contact_pairs: wp.array[MaterialPairProperties], tid: int, mu: float, torsional: float, rolling: float
):
    static = -1.0
    if contact_pairs:
        pair = contact_pairs[tid]
        mu = material_pair_value(pair.mu, mu)
        if pair.mu_static >= 0.0:
            static = wp.max(pair.mu_static, mu)
        torsional = material_pair_value(pair.mu_torsional, torsional)
        rolling = material_pair_value(pair.mu_rolling, rolling)
    return mu, static, torsional, rolling


@wp.func
def _solve_body_contact_positions(
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_flags: wp.array[wp.int32],
    body_com: wp.array[wp.vec3],
    body_m_inv: wp.array[float],
    body_I_inv: wp.array[wp.mat33],
    shape_body: wp.array[int],
    shape_type: wp.array[int],
    contact_count: wp.array[int],
    contact_point0: wp.array[wp.vec3],
    contact_point1: wp.array[wp.vec3],
    contact_surface_velocity: wp.vec3,
    contact_offset0: wp.array[wp.vec3],
    contact_offset1: wp.array[wp.vec3],
    contact_normal: wp.array[wp.vec3],
    contact_thickness0: wp.array[float],
    contact_thickness1: wp.array[float],
    contact_shape0: wp.array[int],
    contact_shape1: wp.array[int],
    shape_material_mu: wp.array[float],
    shape_material_mu_torsional: wp.array[float],
    shape_material_mu_rolling: wp.array[float],
    shape_material_friction_mode: wp.array[wp.int32],
    contact_pairs: wp.array[MaterialPairProperties],
    relaxation: float,
    dt: float,
    recovery: MeshRecoveryData,
    contact_generation: wp.array[int],
    tid: int,
):
    """Solve one rigid contact and return its body corrections.

    Returns:
        The spatial position corrections for body A and body B, and 1 when the
        contact is active (it counts toward the per-body contact weighting),
        otherwise 0 with zero corrections.
    """

    count = contact_count[0]
    if tid >= count:
        return wp.spatial_vector(), wp.spatial_vector(), 0

    shape_a = contact_shape0[tid]
    shape_b = contact_shape1[tid]
    if shape_a == shape_b:
        return wp.spatial_vector(), wp.spatial_vector(), 0
    body_a = -1
    if shape_a >= 0:
        body_a = shape_body[shape_a]
    body_b = -1
    if shape_b >= 0:
        body_b = shape_body[shape_b]
    if body_a == body_b:
        return wp.spatial_vector(), wp.spatial_vector(), 0

    # find body to world transform
    X_wb_a = wp.transform_identity()
    X_wb_b = wp.transform_identity()
    if body_a >= 0:
        X_wb_a = body_q[body_a]
    if body_b >= 0:
        X_wb_b = body_q[body_b]

    recovery_slot = active_recovery_contact(
        recovery,
        contact_generation[0],
        shape_a,
        shape_b,
        X_wb_a,
        X_wb_b,
        contact_normal[tid],
    )
    if recovery_slot < -1:
        return wp.spatial_vector(), wp.spatial_vector(), 0

    # compute body position in world space
    n = contact_normal[tid]
    bx_a = wp.transform_point(X_wb_a, contact_point0[tid])
    bx_b = wp.transform_point(X_wb_b, contact_point1[tid])
    d = contact_surface_separation(bx_a, bx_b, n, contact_thickness0[tid], contact_thickness1[tid])

    if d >= 0.0:
        return wp.spatial_vector(), wp.spatial_vector(), 0

    m_inv_a = 0.0
    m_inv_b = 0.0
    I_inv_a = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    I_inv_b = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    # center of mass in body frame
    com_a = wp.vec3(0.0)
    com_b = wp.vec3(0.0)
    # body to world transform
    X_wb_a = wp.transform_identity()
    X_wb_b = wp.transform_identity()
    # angular velocities
    omega_a = wp.vec3(0.0)
    omega_b = wp.vec3(0.0)
    # contact offset in body frame
    offset_a = contact_offset0[tid]
    offset_b = contact_offset1[tid]

    if body_a >= 0:
        X_wb_a = body_q[body_a]
        com_a = body_com[body_a]
        m_inv_a = body_m_inv[body_a]
        I_inv_a = body_I_inv[body_a]
        omega_a = wp.spatial_bottom(body_qd[body_a])

    if body_b >= 0:
        X_wb_b = body_q[body_b]
        com_b = body_com[body_b]
        m_inv_b = body_m_inv[body_b]
        I_inv_b = body_I_inv[body_b]
        omega_b = wp.spatial_bottom(body_qd[body_b])

    # use average contact material properties
    mat_nonzero = 0
    mu = 0.0
    mu_torsional = 0.0
    mu_rolling = 0.0
    if shape_a >= 0:
        mat_nonzero += 1
        mu += shape_material_mu[shape_a]
        mu_torsional += shape_material_mu_torsional[shape_a]
        mu_rolling += shape_material_mu_rolling[shape_a]
    if shape_b >= 0:
        mat_nonzero += 1
        mu += shape_material_mu[shape_b]
        mu_torsional += shape_material_mu_torsional[shape_b]
        mu_rolling += shape_material_mu_rolling[shape_b]
    if mat_nonzero > 0:
        mu /= float(mat_nonzero)
        mu_torsional /= float(mat_nonzero)
        mu_rolling /= float(mat_nonzero)
    mu, mu_static, mu_torsional, mu_rolling = _contact_friction(contact_pairs, tid, mu, mu_torsional, mu_rolling)
    friction_mode = contact_friction_mode(shape_material_friction_mode, shape_a, shape_b)
    if (friction_mode & FRICTION_SLIDING_BIT) == 0:
        mu = 0.0
        mu_static = 0.0
    if (friction_mode & FRICTION_TORSIONAL_BIT) == 0:
        mu_torsional = 0.0
    if (friction_mode & FRICTION_ROLLING_BIT) == 0:
        mu_rolling = 0.0

    r_a = bx_a - wp.transform_point(X_wb_a, com_a)
    r_b = bx_b - wp.transform_point(X_wb_b, com_b)

    angular_a = -wp.cross(r_a, n)
    angular_b = wp.cross(r_b, n)

    correction = d
    heightfield = (shape_a >= 0 and shape_type[shape_a] == GeoType.HFIELD) or (
        shape_b >= 0 and shape_type[shape_b] == GeoType.HFIELD
    )
    if recovery_slot >= 0 or heightfield:
        va = wp.vec3(0.0)
        vb = wp.vec3(0.0)
        if body_a >= 0:
            va = velocity_at_point(body_qd[body_a], r_a)
        if body_b >= 0:
            vb = velocity_at_point(body_qd[body_b], r_b)
        target = wp.min(-d, HEIGHTFIELD_RECOVERY_SPEED * dt)
        if recovery_slot >= 0:
            target = recovery_step_depth(recovery.contacts[recovery_slot].thickness, -d)
        correction = wp.max(d, wp.min(0.0, wp.dot(n, vb - va) * dt - target))
        if correction == 0.0:
            return wp.spatial_vector(), wp.spatial_vector(), 0

    lambda_n = compute_contact_constraint_delta(
        correction, X_wb_a, X_wb_b, m_inv_a, m_inv_b, I_inv_a, I_inv_b, -n, n, angular_a, angular_b, relaxation, dt
    )

    lin_delta_a = -n * lambda_n
    lin_delta_b = n * lambda_n
    ang_delta_a = angular_a * lambda_n
    ang_delta_b = angular_b * lambda_n

    # linear friction
    if mu > 0.0 or mu_static > 0.0:
        # add on displacement from surface offsets, this ensures we include any rotational effects due to thickness from feature
        # need to use the current rotation to account for friction due to angular effects (e.g.: slipping contact)
        bx_a = contact_surface_point(X_wb_a, contact_point0[tid], offset_a)
        bx_b = contact_surface_point(X_wb_b, contact_point1[tid], offset_b)

        # update delta
        delta = bx_b - bx_a
        friction_delta = delta - wp.dot(n, delta) * n

        r_a = bx_a - wp.transform_point(X_wb_a, com_a)
        r_b = bx_b - wp.transform_point(X_wb_b, com_b)

        # Add only prescribed kinematic surface motion here.
        # Dynamic-body tangential motion is already reflected in the
        # positional slip `delta`; adding full relative velocity would
        # double-count ordinary ground friction and destabilize contacts.
        rel_v_kin_t = wp.vec3(0.0)
        if body_a >= 0 and (body_flags[body_a] & int(BodyFlags.KINEMATIC)) != 0:
            v_a = velocity_at_point(body_qd[body_a], r_a)
            rel_v_kin_t = rel_v_kin_t - (v_a - wp.dot(n, v_a) * n)
        if body_b >= 0 and (body_flags[body_b] & int(BodyFlags.KINEMATIC)) != 0:
            v_b = velocity_at_point(body_qd[body_b], r_b)
            rel_v_kin_t = rel_v_kin_t + (v_b - wp.dot(n, v_b) * n)
        rel_v_kin_t += contact_surface_velocity - wp.dot(n, contact_surface_velocity) * n
        friction_delta += rel_v_kin_t * dt

        perp = wp.normalize(friction_delta)

        angular_a = -wp.cross(r_a, perp)
        angular_b = wp.cross(r_b, perp)

        err = wp.length(friction_delta)

        if err > 0.0:
            lambda_fr = compute_contact_constraint_delta(
                err,
                X_wb_a,
                X_wb_b,
                m_inv_a,
                m_inv_b,
                I_inv_a,
                I_inv_b,
                -perp,
                perp,
                angular_a,
                angular_b,
                relaxation,
                dt,
            )

            # limit friction based on incremental normal force, good approximation to limiting on total force
            if mu_static < 0.0 or lambda_fr < -lambda_n * mu_static:
                lambda_fr = wp.max(lambda_fr, -lambda_n * mu)

            lin_delta_a -= perp * lambda_fr
            lin_delta_b += perp * lambda_fr

            ang_delta_a += angular_a * lambda_fr
            ang_delta_b += angular_b * lambda_fr

    delta_omega = omega_b - omega_a

    if mu_torsional > 0.0:
        err = wp.dot(delta_omega, n) * dt

        if wp.abs(err) > 0.0:
            lin = wp.vec3(0.0)
            lambda_torsion = compute_contact_constraint_delta(
                err, X_wb_a, X_wb_b, m_inv_a, m_inv_b, I_inv_a, I_inv_b, lin, lin, -n, n, relaxation, dt
            )

            lambda_torsion = wp.clamp(lambda_torsion, -lambda_n * mu_torsional, lambda_n * mu_torsional)

            ang_delta_a -= n * lambda_torsion
            ang_delta_b += n * lambda_torsion

    if mu_rolling > 0.0:
        delta_omega -= wp.dot(n, delta_omega) * n
        err = wp.length(delta_omega) * dt
        if err > 0.0:
            lin = wp.vec3(0.0)
            roll_n = wp.normalize(delta_omega)
            lambda_roll = compute_contact_constraint_delta(
                err, X_wb_a, X_wb_b, m_inv_a, m_inv_b, I_inv_a, I_inv_b, lin, lin, -roll_n, roll_n, relaxation, dt
            )

            lambda_roll = wp.max(lambda_roll, -lambda_n * mu_rolling)

            ang_delta_a -= roll_n * lambda_roll
            ang_delta_b += roll_n * lambda_roll

    return wp.spatial_vector(lin_delta_a, ang_delta_a), wp.spatial_vector(lin_delta_b, ang_delta_b), 1


@wp.kernel
def solve_body_contact_positions(
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_flags: wp.array[wp.int32],
    body_com: wp.array[wp.vec3],
    body_m_inv: wp.array[float],
    body_I_inv: wp.array[wp.mat33],
    shape_body: wp.array[int],
    shape_type: wp.array[int],
    contact_count: wp.array[int],
    contact_point0: wp.array[wp.vec3],
    contact_point1: wp.array[wp.vec3],
    contact_surface_velocity: wp.array[wp.vec3],
    contact_offset0: wp.array[wp.vec3],
    contact_offset1: wp.array[wp.vec3],
    contact_normal: wp.array[wp.vec3],
    contact_thickness0: wp.array[float],
    contact_thickness1: wp.array[float],
    contact_shape0: wp.array[int],
    contact_shape1: wp.array[int],
    shape_material_mu: wp.array[float],
    shape_material_mu_torsional: wp.array[float],
    shape_material_mu_rolling: wp.array[float],
    shape_material_friction_mode: wp.array[wp.int32],
    contact_pairs: wp.array[MaterialPairProperties],
    relaxation: float,
    dt: float,
    recovery: MeshRecoveryData,
    contact_generation: wp.array[int],
    deltas: wp.array[wp.spatial_vector],
    contact_inv_weight: wp.array[float],
    contact_impulse: wp.array[wp.spatial_vector],
):
    """Solve rigid contacts and scatter their corrections into per-body deltas with atomics."""
    tid = wp.tid()
    surface_velocity = wp.vec3(0.0)
    if contact_surface_velocity:
        surface_velocity = contact_surface_velocity[tid]
    delta_a, delta_b, active = _solve_body_contact_positions(
        body_q,
        body_qd,
        body_flags,
        body_com,
        body_m_inv,
        body_I_inv,
        shape_body,
        shape_type,
        contact_count,
        contact_point0,
        contact_point1,
        surface_velocity,
        contact_offset0,
        contact_offset1,
        contact_normal,
        contact_thickness0,
        contact_thickness1,
        contact_shape0,
        contact_shape1,
        shape_material_mu,
        shape_material_mu_torsional,
        shape_material_mu_rolling,
        shape_material_friction_mode,
        contact_pairs,
        relaxation,
        dt,
        recovery,
        contact_generation,
        tid,
    )
    if contact_impulse:
        # Each thread owns its contact slot, so a plain store suffices.
        contact_impulse[tid] = delta_a
    if active == 0:
        return

    body_a = contact_side_body(contact_shape0[tid], shape_body)
    body_b = contact_side_body(contact_shape1[tid], shape_body)
    if body_a >= 0:
        wp.atomic_add(deltas, body_a, delta_a)
    if body_b >= 0:
        wp.atomic_add(deltas, body_b, delta_b)
    if contact_inv_weight:
        if body_a >= 0:
            wp.atomic_add(contact_inv_weight, body_a, 1.0)
        if body_b >= 0:
            wp.atomic_add(contact_inv_weight, body_b, 1.0)


@wp.kernel
def solve_body_contact_positions_per_contact(
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_flags: wp.array[wp.int32],
    body_com: wp.array[wp.vec3],
    body_m_inv: wp.array[float],
    body_I_inv: wp.array[wp.mat33],
    shape_body: wp.array[int],
    shape_type: wp.array[int],
    contact_count: wp.array[int],
    contact_point0: wp.array[wp.vec3],
    contact_point1: wp.array[wp.vec3],
    contact_surface_velocity: wp.array[wp.vec3],
    contact_offset0: wp.array[wp.vec3],
    contact_offset1: wp.array[wp.vec3],
    contact_normal: wp.array[wp.vec3],
    contact_thickness0: wp.array[float],
    contact_thickness1: wp.array[float],
    contact_shape0: wp.array[int],
    contact_shape1: wp.array[int],
    shape_material_mu: wp.array[float],
    shape_material_mu_torsional: wp.array[float],
    shape_material_mu_rolling: wp.array[float],
    shape_material_friction_mode: wp.array[wp.int32],
    contact_pairs: wp.array[MaterialPairProperties],
    relaxation: float,
    dt: float,
    recovery: MeshRecoveryData,
    contact_generation: wp.array[int],
    contact_delta: wp.array[wp.spatial_vector],
    contact_active: wp.array[wp.int32],
    contact_impulse: wp.array[wp.spatial_vector],
):
    """Solve rigid contacts and store each contact's corrections in its own slots.

    Body A's correction goes to ``contact_delta[2 * tid]`` and body B's to
    ``contact_delta[2 * tid + 1]``. :func:`gather_body_contact_deltas` sums them
    per body in a fixed order, so this path needs no atomics.
    """
    tid = wp.tid()
    surface_velocity = wp.vec3(0.0)
    if contact_surface_velocity:
        surface_velocity = contact_surface_velocity[tid]
    delta_a, delta_b, active = _solve_body_contact_positions(
        body_q,
        body_qd,
        body_flags,
        body_com,
        body_m_inv,
        body_I_inv,
        shape_body,
        shape_type,
        contact_count,
        contact_point0,
        contact_point1,
        surface_velocity,
        contact_offset0,
        contact_offset1,
        contact_normal,
        contact_thickness0,
        contact_thickness1,
        contact_shape0,
        contact_shape1,
        shape_material_mu,
        shape_material_mu_torsional,
        shape_material_mu_rolling,
        shape_material_friction_mode,
        contact_pairs,
        relaxation,
        dt,
        recovery,
        contact_generation,
        tid,
    )
    contact_delta[2 * tid] = delta_a
    contact_delta[2 * tid + 1] = delta_b
    contact_active[tid] = active
    if contact_impulse:
        contact_impulse[tid] = delta_a


# Its own module, outside Warp's deterministic lowering: the forward pass has no atomics, and in the
# backward pass every gradient element has a single writer (each contact side belongs to one body),
# while recorded lowering cannot differentiate the read-modify-write of the body output.
@wp.kernel(module="unique", module_options={"deterministic": wp.DeterministicMode.NOT_GUARANTEED})
def gather_body_contact_deltas(
    body_start: wp.array[wp.int32],
    body_end: wp.array[wp.int32],
    sides: wp.array[wp.int32],
    contact_delta: wp.array[wp.spatial_vector],
    contact_active: wp.array[wp.int32],
    # outputs
    deltas: wp.array[wp.spatial_vector],
    contact_inv_weight: wp.array[float],
):
    """Sum each body's contact corrections and active contacts in ascending contact order.

    The contact sides come from :func:`~newton._src.solvers.contact_gather.sort_contact_sides_by_body`.
    """
    body = wp.tid()
    start = body_start[body]
    end = body_end[body]
    if start == end:
        return
    delta = wp.spatial_vector()
    active_count = int(0)
    for i in range(start, end):
        side = sides[i]
        delta += contact_delta[side]
        active_count += contact_active[side // 2]
    # Each thread owns its body. Keep particle-contact deltas added earlier in the iteration.
    deltas[body] = deltas[body] + delta
    if contact_inv_weight:
        contact_inv_weight[body] = float(active_count)


@wp.kernel
def accumulate_weighted_contact_impulse(
    contact_count: wp.array[int],
    contact_impulse_iter: wp.array[wp.spatial_vector],
    contact_shape0: wp.array[int],
    contact_shape1: wp.array[int],
    shape_body: wp.array[int],
    constraint_inv_weight: wp.array[float],
    # output (accumulated across iterations)
    contact_impulse: wp.array[wp.spatial_vector],
):
    """Scale per-contact impulse from one iteration by 1/N and accumulate.

    ``constraint_inv_weight[body]`` holds the number of active contacts on
    each body for the current iteration.  ``apply_body_deltas`` divides the
    positional correction by that count, so the raw impulse stored per contact
    is N times too large relative to what was actually applied.

    When only one body is dynamic (the other is kinematic / ground), the
    weight is simply ``1/N_dynamic``.  When both bodies are dynamic the
    solver applies ``1/N_a`` to body A and ``1/N_b`` to body B, so there is
    no single exact scalar.  We use the harmonic mean ``2/(N_a + N_b)`` which
    is symmetric with respect to body ordering and reduces to ``1/N`` when
    both counts are equal.
    """
    tid = wp.tid()
    count = contact_count[0]
    if tid >= count:
        return

    impulse = contact_impulse_iter[tid]

    weight = 1.0
    if constraint_inv_weight:
        n_a = 0.0
        n_b = 0.0
        shape_a = contact_shape0[tid]
        if shape_a >= 0:
            body_a = shape_body[shape_a]
            if body_a >= 0:
                n_a = constraint_inv_weight[body_a]
        shape_b = contact_shape1[tid]
        if shape_b >= 0:
            body_b = shape_body[shape_b]
            if body_b >= 0:
                n_b = constraint_inv_weight[body_b]
        n_sum = n_a + n_b
        if n_sum > 0.0:
            if n_a == 0.0:
                weight = 1.0 / n_b
            elif n_b == 0.0:
                weight = 1.0 / n_a
            else:
                weight = 2.0 / n_sum

    scaled = wp.spatial_vector(
        wp.spatial_top(impulse) * weight,
        wp.spatial_bottom(impulse) * weight,
    )
    # Each thread owns its contact slot, so a plain read-modify-write suffices.
    contact_impulse[tid] = contact_impulse[tid] + scaled


@wp.kernel
def convert_contact_impulse_to_force(
    contact_count: wp.array[int],
    contact_impulse: wp.array[wp.spatial_vector],
    dt: float,
    # output
    contact_force: wp.array[wp.spatial_vector],
):
    """Convert accumulated per-contact spatial impulse to contact-force output vectors.

    The XPBD lambda convention used in this solver already absorbs one power
    of ``dt`` (see ``compute_contact_constraint_delta``), so dividing the
    accumulated impulse by the substep ``dt`` yields force [N] and torque [N·m].
    The linear component includes normal and friction forces; the angular
    component includes torsional and rolling friction torques.

    The impulse is expected to already include the 1/N contact-weighting
    correction (applied by ``accumulate_weighted_contact_impulse`` each
    iteration).
    """
    tid = wp.tid()
    count = contact_count[0]
    if tid >= count:
        contact_force[tid] = wp.spatial_vector()
        return

    inv_dt = 1.0 / dt
    impulse = contact_impulse[tid]
    f = wp.spatial_top(impulse) * inv_dt
    tau = wp.spatial_bottom(impulse) * inv_dt
    contact_force[tid] = wp.spatial_vector(f, tau)


@wp.kernel
def convert_joint_impulse_to_parent_f(
    joint_impulse: wp.array[wp.spatial_vector],
    joint_enabled: wp.array[bool],
    joint_type: wp.array[int],
    joint_child: wp.array[int],
    dt: float,
    # output
    body_parent_f: wp.array[wp.spatial_vector],
):
    """Convert accumulated child-side joint impulse to a body-parent-wrench output.

    The accumulated ``joint_impulse[joint_id]`` contains two contributions:

    * The XPBD constraint correction accumulated by ``solve_body_joints`` over
      every iteration.  The lambda convention used there already absorbs one
      power of ``dt`` (see ``compute_positional_correction`` /
      ``solve_angular_rows``), so dividing by the substep ``dt``
      yields the constraint reaction wrench.
    * The body-frame contribution from ``Control.joint_f`` recorded by
      ``apply_joint_forces``, pre-multiplied by ``dt`` for the same
      conversion to compose correctly.

    The result is the **total** wrench transmitted from the parent through the
    inbound joint to the child, expressed in world frame at the child body's
    COM (linear ``[N]``, torque ``[N·m]``).  This matches the convention used
    by :class:`SolverFeatherstone` and :class:`SolverMuJoCo`.

    Free joints and disabled joints contribute zero (their bodies inherit the
    zero-init from the caller).  Multiple joints sharing the same child body
    accumulate atomically, so loop-closure topologies remain race-free.
    """
    tid = wp.tid()

    if not joint_enabled[tid]:
        return
    if joint_type[tid] == JointType.FREE:
        return

    id_c = joint_child[tid]
    if id_c < 0:
        return

    inv_dt = 1.0 / dt
    impulse = joint_impulse[tid]
    f = wp.spatial_top(impulse) * inv_dt
    tau = wp.spatial_bottom(impulse) * inv_dt
    wp.atomic_add(body_parent_f, id_c, wp.spatial_vector(f, tau))
