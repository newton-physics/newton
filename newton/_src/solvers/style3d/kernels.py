# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import warp as wp

from ...core.reset import reset_world_selected
from ...geometry import ParticleFlags
from ...sim import BodyFlags
from .affine_body import affine_mass_multiply, inertia_to_second_moment


@wp.kernel
def reset_tet_volume_targets_kernel(
    tet_indices: wp.array2d[wp.int32],
    particle_world: wp.array[wp.int32],
    world_mask: wp.array[wp.bool],
    reset_all: bool,
    world_count: int,
    volume_targets: wp.array[wp.vec3],
):
    """Reset projection history for tetrahedra in selected worlds."""
    tid = wp.tid()
    selected = reset_all
    if not reset_all:
        for vertex in range(4):
            world = particle_world[tet_indices[tid, vertex]]
            if reset_world_selected(world, world_mask, world_count):
                selected = True
    if selected:
        volume_targets[tid] = wp.vec3(1.0)


@wp.kernel
def compute_solver_flags_kernel(
    particle_count: int,
    particle_masses: wp.array[float],
    particle_flags: wp.array[wp.int32],
    body_masses: wp.array[float],
    body_flags: wp.array[wp.int32],
    body_fixed: wp.array[bool],
    # outputs
    solver_flags: wp.array[wp.int32],
):
    """Build ParticleFlags for each particle and all four affine blocks per body."""
    tid = wp.tid()
    if tid < particle_count:
        flags = particle_flags[tid]
        if particle_masses[tid] <= 0.0:
            flags = flags & ~ParticleFlags.ACTIVE
        solver_flags[tid] = flags
    else:
        flags = wp.int32(0)
        body = tid - particle_count
        source_flags = body_flags[body]
        if (
            body_masses[body] > 0.0
            and (source_flags & BodyFlags.DYNAMIC) != 0
            and (source_flags & BodyFlags.KINEMATIC) == 0
        ):
            flags = ParticleFlags.ACTIVE
        # Translate explicitly because the body and particle enums use different bit positions.
        if (source_flags & BodyFlags.PROXY) != 0:
            flags = flags | ParticleFlags.PROXY
        if body_fixed[body]:
            flags = flags & ~ParticleFlags.ACTIVE

        start = particle_count + 4 * body
        solver_flags[start + 0] = flags
        solver_flags[start + 1] = flags
        solver_flags[start + 2] = flags
        solver_flags[start + 3] = flags


@wp.func
def triangle_deformation_gradient(x0: wp.vec3, x1: wp.vec3, x2: wp.vec3, inv_dm: wp.mat22):
    x01, x02 = x1 - x0, x2 - x0
    Fu = x01 * inv_dm[0, 0] + x02 * inv_dm[1, 0]
    Fv = x01 * inv_dm[0, 1] + x02 * inv_dm[1, 1]
    return Fu, Fv


@wp.func
def volume_roots(s: wp.vec3, multiplier: float, small_root: bool):
    result = wp.vec3(0.0)
    for i in range(3):
        root = wp.sqrt(wp.max(0.0, s[i] * s[i] + 4.0 * multiplier))
        if s[i] < 0.0:
            result[i] = 2.0 * multiplier / (root - s[i])
        else:
            result[i] = 0.5 * (s[i] + root)
    if small_root:
        result[2] = -2.0 * multiplier / (s[2] + wp.sqrt(wp.max(0.0, s[2] * s[2] + 4.0 * multiplier)))
    return result


@wp.func
def _volume_multiplier_bracket(s: wp.vec3, product: float, small: bool):
    """Bound the multiplier for the selected root of the smallest stretch."""
    lower = float(0.0)
    upper = float(0.0)
    active = bool(False)
    if product <= 1.0 and not small:
        # At this upper bound every positive root is at least one.
        upper = wp.max(1.0, 1.0 - s[2])
        if s[1] > 0.0:
            # r * (r - s[2]) is the multiplier for the smallest stretch r.
            # Holding the two larger stretches fixed gives an upper bound on r.
            target_min = 1.0 / (s[0] * s[1])
            upper = wp.min(upper, target_min * wp.max(0.0, target_min - s[2]))
        active = True
    elif product > 1.0:
        lower = -0.25 * s[2] * s[2]
        end = volume_roots(s, lower, False)
        end_product = end[0] * end[1] * end[2]
        active = (not small and end_product <= 1.0) or (small and end_product >= 1.0)
    return lower, upper, active


@wp.func
def _solve_volume_stretches(s: wp.vec3, lower: float, upper: float, small: bool):
    """Solve the unit-product constraint with bracketed Newton iterations."""
    roots = wp.vec3(0.0)
    multiplier = 0.5 * (lower + upper)
    for _iteration in range(12):
        roots = volume_roots(s, multiplier, small)
        volume_ratio = roots[0] * roots[1] * roots[2]
        if wp.abs(volume_ratio - 1.0) <= 1.0e-7:
            break
        below = volume_ratio < 1.0
        if below != small:
            lower = multiplier
        else:
            upper = multiplier

        # Solve log(det(diag(roots))) = 0 with a bracketed Newton step.
        derivative = float(0.0)
        for i in range(3):
            derivative += 1.0 / (roots[i] * (2.0 * roots[i] - s[i]))
        candidate_multiplier = multiplier - wp.log(volume_ratio) / derivative
        if not wp.isfinite(candidate_multiplier) or candidate_multiplier <= lower or candidate_multiplier >= upper:
            candidate_multiplier = 0.5 * (lower + upper)
        if candidate_multiplier == multiplier:
            break
        multiplier = candidate_multiplier
    roots[2] = 1.0 / (roots[0] * roots[1])
    return roots


@wp.func
def project_tet_volume(F: wp.mat33, previous: wp.vec3):
    """Return the proper rotation, volume residual and projected principal stretches.

    Scalar KKT roots give the compression projection. For expansion, test
    both bracketed branches plus a normalized feasible seed. This is an
    approximate local minimizer, not an exact global closest-point oracle.
    """
    U, s, V = wp.svd3(F)
    # Incomplete Jacobi convergence makes Q F^T asymmetric and creates torque.
    # Refine in the nearly diagonal basis above 1e-6 relative reconstruction error.
    error = F - U * wp.diag(s) * wp.transpose(V)
    if wp.ddot(error, error) > 1.0e-12 * wp.ddot(F, F):
        du, ds, dv = wp.svd3(wp.transpose(U) * F * V)
        # The second SVD also compounds roundoff in the lengths of the
        # singular vectors. Remove it before evaluating the stretches.
        ut = wp.transpose(U * du)
        vt = wp.transpose(V * dv)
        for axis in range(3):
            ut[axis] = wp.normalize(ut[axis])
            vt[axis] = wp.normalize(vt[axis])
        U = wp.transpose(ut)
        V = wp.transpose(vt)
        s = wp.vec3(wp.length(F * vt[0]), wp.length(F * vt[1]), ds[2])
    # Warp's signed SVD places orientation in the smallest singular value.
    correction = wp.identity(3, dtype=float)
    if wp.determinant(U * wp.transpose(V)) < 0.0:
        correction[2, 2] = -1.0
    rotation = U * correction * wp.transpose(V)
    # A small singular value can lose most of its relative precision under rotation.
    # Recover it from the signed determinant to preserve the input volume.
    if s[0] * s[1] > 0.0:
        s[2] = wp.float32(wp.determinant(wp.mat33d(F)) / wp.float64(s[0] * s[1]))
    target = wp.vec3(1.0)
    best = wp.length_sq(s - target)
    product = s[0] * s[1] * s[2]
    if product > 1.0:
        # All candidates share the current singular vectors. The Frobenius
        # distances are therefore just distances between principal stretches.
        distance = wp.length_sq(s - previous)
        if distance < best:
            target = previous
            best = distance
    if product > 0.0:
        candidate = s / wp.pow(product, 1.0 / 3.0)
        candidate[2] = 1.0 / (candidate[0] * candidate[1])
        distance = wp.length_sq(s - candidate)
        if distance < best:
            target = candidate
            best = distance
    for branch in range(2):
        small = branch == 1
        lower, upper, active = _volume_multiplier_bracket(s, product, small)
        if active:
            roots = _solve_volume_stretches(s, lower, upper, small)
            distance = wp.length_sq(s - roots)
            if distance < best:
                target = roots
                best = distance
    # Form F - Q directly. Adding a tiny correction to F and subtracting
    # the rounded matrix again loses the restoring force along a short axis.
    residual = U * wp.diag(s - target) * wp.transpose(V)
    return rotation, residual, target


@wp.func
def tet_deformation_gradient(
    pos: wp.array[wp.vec3], tet_indices: wp.array2d[wp.int32], tet_poses: wp.array[wp.mat33], tet_id: int
):
    """Return ``Ds * inverse(Dm)`` for one tetrahedron."""
    i0 = tet_indices[tet_id, 0]
    ds = wp.matrix_from_cols(
        pos[tet_indices[tet_id, 1]] - pos[i0],
        pos[tet_indices[tet_id, 2]] - pos[i0],
        pos[tet_indices[tet_id, 3]] - pos[i0],
    )
    return ds * tet_poses[tet_id]


@wp.kernel
def eval_tet_constraint_kernel(
    pos: wp.array[wp.vec3],
    tet_indices: wp.array2d[wp.int32],
    tet_poses: wp.array[wp.mat33],
    tet_materials: wp.array2d[float],
    volume_targets: wp.array[wp.vec3],
    # outputs
    forces: wp.array[wp.vec3],
):
    """Evaluate co-rotational tet elasticity with a volumetric penalty."""
    tid = wp.tid()
    inv_dm = tet_poses[tid]
    F = tet_deformation_gradient(pos, tet_indices, tet_poses, tid)
    rotation, volume_residual, target = project_tet_volume(F, volume_targets[tid])

    volume = 1.0 / (6.0 * wp.determinant(inv_dm))
    mu = tet_materials[tid, 0]
    lam = tet_materials[tid, 1]
    stress = (2.0 * mu * volume) * (F - rotation)
    volume_targets[tid] = target
    stress += (3.0 * lam * volume) * volume_residual

    for i in range(4):
        gradient = -(inv_dm[0] + inv_dm[1] + inv_dm[2]) if i == 0 else inv_dm[i - 1]
        wp.atomic_add(forces, tet_indices[tid, i], -(stress * gradient))


@wp.kernel
def eval_stretch_kernel(
    pos: wp.array[wp.vec3],
    face_areas: wp.array[float],
    inv_dms: wp.array[wp.mat22],
    faces: wp.array2d[wp.int32],
    aniso_ke: wp.array[wp.vec3],
    # outputs
    forces: wp.array[wp.vec3],
):
    """
    Ref. Large Steps in Cloth Simulation, Baraff & Witkin in 1998.
    """
    fid = wp.tid()

    if aniso_ke[fid][0] == 0.0 and aniso_ke[fid][1] == 0.0 and aniso_ke[fid][2] == 0.0:
        return

    inv_dm = inv_dms[fid]
    face_area = face_areas[fid]
    face = wp.vec3i(faces[fid, 0], faces[fid, 1], faces[fid, 2])

    Fu, Fv = triangle_deformation_gradient(pos[face[0]], pos[face[1]], pos[face[2]], inv_dm)

    len_Fu = wp.length(Fu)
    len_Fv = wp.length(Fv)

    Fu = wp.normalize(Fu) if (len_Fu > 1e-6) else wp.vec3(0.0)
    Fv = wp.normalize(Fv) if (len_Fv > 1e-6) else wp.vec3(0.0)

    dFu_dx = wp.vec3(-inv_dm[0, 0] - inv_dm[1, 0], inv_dm[0, 0], inv_dm[1, 0])
    dFv_dx = wp.vec3(-inv_dm[0, 1] - inv_dm[1, 1], inv_dm[0, 1], inv_dm[1, 1])

    ku = aniso_ke[fid][0]
    kv = aniso_ke[fid][1]
    ks = aniso_ke[fid][2]

    for i in range(3):
        force = -face_area * (
            ku * (len_Fu - 1.0) * dFu_dx[i] * Fu
            + kv * (len_Fv - 1.0) * dFv_dx[i] * Fv
            + ks * wp.dot(Fu, Fv) * (Fu * dFv_dx[i] + Fv * dFu_dx[i])
        )
        wp.atomic_add(forces, face[i], force)


@wp.kernel
def eval_bend_kernel(
    pos: wp.array[wp.vec3],
    edge_rest_area: wp.array[float],
    edge_bending_cot: wp.array[wp.vec4],
    edges: wp.array2d[wp.int32],
    edge_bending_properties: wp.array2d[float],
    # outputs
    forces: wp.array[wp.vec3],
):
    """
    Crouzeix-Raviart isometric bending model from

    "A Quadratic Bending Model for Inextensible Surfaces" (Bergou et al. 2006).

    For one interior edge with local stencil x = (x0, x1, x2, x3)^T,
    the paper defines

        E_b = 1/2 * k * x^T Q x,
        Q = 3 / (A0 + A1) * w^T w,

    where A0 and A1 are the incident triangle rest areas and w is built
    from rest-pose cotangents. The conservative force is

        F_i = -dE_b/dx_i = -k * sum_j Q_ij x_j.
    """
    eid = wp.tid()
    if edges[eid][0] < 0 or edges[eid][1] < 0:
        return
    edge = edges[eid]
    if edge_bending_properties[eid][0] == 0.0:
        return
    edge_stiff = edge_bending_properties[eid][0] * (3.0 / edge_rest_area[eid])
    bend_weight = wp.vec4(0.0)
    bend_weight[2] = edge_bending_cot[eid][2] + edge_bending_cot[eid][3]
    bend_weight[3] = edge_bending_cot[eid][0] + edge_bending_cot[eid][1]
    bend_weight[0] = -edge_bending_cot[eid][0] - edge_bending_cot[eid][2]
    bend_weight[1] = -edge_bending_cot[eid][1] - edge_bending_cot[eid][3]
    # The weights sum to zero, so Q x only depends on positions relative to one
    # stencil vertex. Taking them relative to x0 keeps float32 from cancelling
    # products the size of |x|, which broke translation invariance far from
    # the origin.
    x0 = pos[edge[0]]
    curvature = (
        bend_weight[1] * (pos[edge[1]] - x0)
        + bend_weight[2] * (pos[edge[2]] - x0)
        + bend_weight[3] * (pos[edge[3]] - x0)
    )
    for i in range(4):
        wp.atomic_add(forces, edge[i], -edge_stiff * bend_weight[i] * curvature)


@wp.kernel
def eval_drag_force_kernel(
    spring_stiff: float,
    face_index: wp.array[int],
    drag_pos: wp.array[wp.vec3],
    drag_bary_coord: wp.array[wp.vec3],
    faces: wp.array2d[wp.int32],
    vert_pos: wp.array[wp.vec3],
    # outputs
    forces: wp.array[wp.vec3],
):
    fid = face_index[0]
    if fid != -1:
        coord = drag_bary_coord[0]
        face = wp.vec3i(faces[fid, 0], faces[fid, 1], faces[fid, 2])
        x0 = vert_pos[face[0]]
        x1 = vert_pos[face[1]]
        x2 = vert_pos[face[2]]
        p = x0 * coord[0] + x1 * coord[1] + x2 * coord[2]
        dir = drag_pos[0] - p

        # add force
        force = spring_stiff * dir
        wp.atomic_add(forces, face[0], force * coord[0])
        wp.atomic_add(forces, face[1], force * coord[1])
        wp.atomic_add(forces, face[2], force * coord[2])


@wp.kernel
def accumulate_dragging_pd_diag_kernel(
    spring_stiff: float,
    face_index: wp.array[int],
    drag_bary_coord: wp.array[wp.vec3],
    faces: wp.array2d[wp.int32],
    particle_flags: wp.array[wp.int32],
    # outputs
    pd_diag: wp.array[float],
):
    fid = face_index[0]
    if fid != -1:
        coord = drag_bary_coord[0]
        face = wp.vec3i(faces[fid, 0], faces[fid, 1], faces[fid, 2])

        if particle_flags[face[0]] & ParticleFlags.ACTIVE:
            pd_diag[face[0]] += spring_stiff * coord[0]

        if particle_flags[face[1]] & ParticleFlags.ACTIVE:
            pd_diag[face[1]] += spring_stiff * coord[1]

        if particle_flags[face[2]] & ParticleFlags.ACTIVE:
            pd_diag[face[2]] += spring_stiff * coord[2]


@wp.kernel
def init_step_kernel(
    particle_count: int,
    dt: float,
    gravity: wp.array[wp.vec3],
    particle_world: wp.array[wp.int32],
    f_ext: wp.array[wp.vec3],
    v_curr: wp.array[wp.vec3],
    x_curr: wp.array[wp.vec3],
    x_prev: wp.array[wp.vec3],
    pd_diag: wp.array[float],
    particle_masses: wp.array[float],
    particle_flags: wp.array[wp.int32],
    body_mass: wp.array[float],
    body_inertia: wp.array[wp.mat33],
    body_flags: wp.array[wp.int32],
    # outputs
    x_inertia: wp.array[wp.vec3],
    A_diag_base: wp.array[float],
    dx: wp.array[wp.vec3],
    affine_mass_off_diag: wp.array[wp.vec3],
):
    """Initialize particle and affine-body inertia data for one time step."""
    tid = wp.tid()
    if tid < particle_count:
        x_last = x_curr[tid]
        x_prev[tid] = x_last

        if not particle_flags[tid] & ParticleFlags.ACTIVE:
            x_inertia[tid] = x_prev[tid]
            A_diag_base[tid] = 0.0
            dx[tid] = wp.vec3(0.0)
        else:
            v_prev = v_curr[tid]
            mass = particle_masses[tid]
            A_diag_base[tid] = pd_diag[tid] + mass / (dt * dt)
            world_idx = particle_world[tid]
            world_g = gravity[world_idx]
            x_inertia[tid] = x_last + v_prev * dt + (world_g + f_ext[tid] / mass) * (dt * dt)
            dx[tid] = v_prev * dt
    else:
        body = tid - particle_count
        start = particle_count + 4 * body
        is_kinematic = (body_flags[body] & BodyFlags.KINEMATIC) != 0
        active = body_mass[body] > 0.0 and (is_kinematic or (body_flags[body] & BodyFlags.DYNAMIC) != 0)
        mass = float(0.0)
        moment = wp.mat33(0.0)
        if active:
            mass = body_mass[body] / (dt * dt)
            moment = inertia_to_second_moment(body_inertia[body]) / (dt * dt)

        # Cache the symmetric mass coupling once per step for all PCG products.
        affine_mass_off_diag[body] = wp.vec3(moment[0, 1], moment[0, 2], moment[1, 2])

        for i in range(4):
            row = start + i
            x_prev[row] = x_curr[row]
            dx[row] = wp.vec3(0.0)
            if (particle_flags[start] & ParticleFlags.ACTIVE) == 0 and not is_kinematic:
                x_inertia[row] = x_curr[row]
            diagonal = mass
            if i > 0:
                diagonal = moment[i - 1, i - 1]
            A_diag_base[row] = diagonal


@wp.kernel
def init_rhs_kernel(
    dt: float,
    x_curr: wp.array[wp.vec3],
    x_inertia: wp.array[wp.vec3],
    particle_count: int,
    particle_masses: wp.array[float],
    body_mass: wp.array[float],
    body_inertia: wp.array[wp.mat33],
    body_flags: wp.array[int],
    # outputs
    rhs: wp.array[wp.vec3],
):
    """Initialize M (x_inertia - x_curr) / dt^2 with one thread per particle or body."""
    tid = wp.tid()

    if tid < particle_count:
        rhs[tid] = (x_inertia[tid] - x_curr[tid]) * particle_masses[tid] / (dt * dt)
        return

    body = tid - particle_count
    start = particle_count + 4 * body
    if body_mass[body] <= 0.0 or (
        (body_flags[body] & BodyFlags.DYNAMIC) == 0 and (body_flags[body] & BodyFlags.KINEMATIC) == 0
    ):
        rhs[start + 0] = wp.vec3(0.0)
        rhs[start + 1] = wp.vec3(0.0)
        rhs[start + 2] = wp.vec3(0.0)
        rhs[start + 3] = wp.vec3(0.0)
    else:
        inv_dt2 = 1.0 / (dt * dt)
        rhs_com, rhs_a0, rhs_a1, rhs_a2 = affine_mass_multiply(
            body_mass[body],
            body_inertia[body],
            x_inertia[start] - x_curr[start],
            x_inertia[start + 1] - x_curr[start + 1],
            x_inertia[start + 2] - x_curr[start + 2],
            x_inertia[start + 3] - x_curr[start + 3],
        )
        rhs[start + 0] = rhs_com * inv_dt2
        rhs[start + 1] = rhs_a0 * inv_dt2
        rhs[start + 2] = rhs_a1 * inv_dt2
        rhs[start + 3] = rhs_a2 * inv_dt2


@wp.kernel
def prepare_jacobi_preconditioner_kernel(
    particle_count: int,
    A_diag_base: wp.array[float],
    contact_hessian_diags: wp.array[wp.mat33],
    particle_flags: wp.array[wp.int32],
    # outputs
    A_diag: wp.array[wp.mat33],
    inv_A_diag: wp.array[wp.mat33],
):
    """Add the base diagonal and invert the full diagonal for active DOFs.

    A_diag must contain freshly evaluated constraint diagonals for all DOFs.
    Cloth self-contact diagonals remain in the matrix-free product.
    """
    tid = wp.tid()
    diag = wp.identity(3, float) * A_diag_base[tid] + A_diag[tid]
    A_diag[tid] = diag

    if (particle_flags[tid] & ParticleFlags.ACTIVE) == 0:
        inv_A_diag[tid] = wp.mat33(0.0)
        return
    # Cloth contacts stay in the matrix-free product, but also enter preconditioning.
    if tid < contact_hessian_diags.shape[0]:
        diag += contact_hessian_diags[tid]
    # Constraints can make an affine block invertible even when its mass diagonal is zero.
    # Scale the full block to avoid overflow in the float32 inverse.
    scale = wp.max(wp.max(wp.abs(diag[0, 0]), wp.abs(diag[1, 1])), wp.abs(diag[2, 2]))
    if scale > 0.0:
        inv_scale = 1.0 / scale
        inv_A_diag[tid] = wp.inverse(diag * inv_scale) * inv_scale
    else:
        inv_A_diag[tid] = wp.mat33(0.0)


@wp.kernel
def form_friction_correction_candidate(
    dx: wp.array[wp.vec3],
    candidate: wp.array[wp.vec3],
):
    row = wp.tid()
    candidate[row] += dx[row]


@wp.kernel
def accept_friction_correction(
    has_friction_coupling: wp.array[int],
    residual_norms_sq: wp.array[float],
    candidate: wp.array[wp.vec3],
    # outputs
    dx: wp.array[wp.vec3],
):
    row = wp.tid()
    corrected_norm_sq = residual_norms_sq[1]
    if has_friction_coupling[0] != 0 and corrected_norm_sq >= 0.0 and corrected_norm_sq < residual_norms_sq[0]:
        dx[row] = candidate[row]


@wp.kernel
def nonlinear_step_kernel(
    x_in: wp.array[wp.vec3],
    # outputs
    x_out: wp.array[wp.vec3],
    dx: wp.array[wp.vec3],
):
    tid = wp.tid()
    x_out[tid] = x_in[tid] + dx[tid]
    dx[tid] = wp.vec3(0.0)


@wp.kernel
def update_velocity_kernel(
    dt: float,
    particle_count: int,
    prev_pos: wp.array[wp.vec3],
    pos: wp.array[wp.vec3],
    vel: wp.array[wp.vec3],
):
    tid = wp.tid()
    if tid < particle_count:
        vel[tid] = 0.998 * (pos[tid] - prev_pos[tid]) / dt
    else:
        vel[tid] = (pos[tid] - prev_pos[tid]) / dt
