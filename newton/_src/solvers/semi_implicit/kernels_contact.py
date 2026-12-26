# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import warp as wp

from ...geometry import ParticleFlags
from ...geometry.kernels import triangle_closest_point_barycentric
from ...geometry.sdf_planar_recovery import (
    MeshRecoveryData,
    active_recovery_contact,
    empty_mesh_recovery,
    recovery_step_depth,
)
from ...sim import Contacts, Model, ShapeFrictionMode, State
from ..contact_gather import contact_side_body, gather_contact_side_wrenches, sort_contact_sides_by_body
from ..solver import contact_friction_mode


@wp.func
def damped_velocity(vn: float, gap: float, dt: float) -> float:
    """Return the closing velocity that a contact damper acts on, zero while ``gap`` is positive.

    In the first step of a contact, only the motion after touchdown counts, so the damping force
    grows from zero. A damper that starts with its full force makes the step jump at touchdown.
    A tape does not see that the time of this jump depends on the state, and its gradient then
    stays wrong at any ``dt``. With ``dt = 0``, the damper always acts on the full velocity.
    """
    if gap >= 0.0 or vn >= 0.0:
        return 0.0
    if vn * dt < gap:
        return gap / dt
    return vn


@wp.func
def particle_force(
    n: wp.vec3, v: wp.vec3, c: float, k_n: float, k_d: float, k_f: float, k_mu: float, k_cohesion: float, dt: float
):
    # compute normal and tangential friction force for a single contact
    vn = wp.dot(n, v)
    jn = c * k_n
    jd = damped_velocity(vn, c - k_cohesion, dt) * k_d

    # contact force
    fn = jn + jd

    # friction force
    vt = v - n * vn
    vs = wp.length(vt)

    if vs > 0.0:
        vt = vt / vs

    # Coulomb condition
    ft = wp.min(vs * k_f, k_mu * wp.abs(fn))

    # total force
    return -n * fn - vt * ft


@wp.kernel
def eval_particle_contact(
    grid: wp.handle,
    particle_x: wp.array[wp.vec3],
    particle_v: wp.array[wp.vec3],
    particle_radius: wp.array[float],
    particle_flags: wp.array[wp.int32],
    k_contact: float,
    k_damp: float,
    k_friction: float,
    k_mu: float,
    k_cohesion: float,
    max_radius: float,
    dt: float,
    # outputs
    particle_f: wp.array[wp.vec3],
):
    tid = wp.tid()

    # order threads by cell
    i = wp.hash_grid_point_id(grid, tid)
    if i == -1:
        # hash grid has not been built yet
        return
    if (particle_flags[i] & ParticleFlags.ACTIVE) == 0:
        return

    x = particle_x[i]
    v = particle_v[i]
    radius = particle_radius[i]

    f = wp.vec3(0.0)

    # particle contact
    query = wp.hash_grid_query(grid, x, radius + max_radius + k_cohesion)
    index = int(0)

    while wp.hash_grid_query_next(query, index):
        if (particle_flags[index] & ParticleFlags.ACTIVE) != 0 and index != i:
            # compute distance to point
            n = x - particle_x[index]
            d = wp.length(n)
            err = d - radius - particle_radius[index]

            if err <= k_cohesion:
                n = n / d
                vrel = v - particle_v[index]

                f += particle_force(n, vrel, err, k_contact, k_damp, k_friction, k_mu, k_cohesion, dt)

    particle_f[i] += f


@wp.kernel
def eval_triangle_contact(
    # idx : wp.array[int], # list of indices for colliding particles
    num_particles: int,  # size of particles
    x: wp.array[wp.vec3],
    v: wp.array[wp.vec3],
    indices: wp.array2d[int],
    materials: wp.array2d[float],
    particle_radius: wp.array[float],
    contact_stiffness: float,
    f: wp.array[wp.vec3],
):
    tid = wp.tid()
    face_no = tid // num_particles  # which face
    particle_no = tid % num_particles  # which particle

    # at the moment, just one particle
    pos = x[particle_no]

    i = indices[face_no, 0]
    j = indices[face_no, 1]
    k = indices[face_no, 2]

    if i == particle_no or j == particle_no or k == particle_no:
        return

    p = x[i]  # point zero
    q = x[j]  # point one
    r = x[k]  # point two

    bary = triangle_closest_point_barycentric(p, q, r, pos)
    closest = p * bary[0] + q * bary[1] + r * bary[2]

    diff = pos - closest
    dist = wp.length(diff)

    # early exit if no contact or degenerate case
    collision_radius = particle_radius[particle_no]
    if dist >= collision_radius or dist < 1e-6:
        return

    # contact normal (points from triangle to particle)
    n = diff / dist

    # penetration depth
    penetration_depth = collision_radius - dist

    # contact force
    fn = contact_stiffness * penetration_depth * n

    wp.atomic_add(f, particle_no, fn)
    wp.atomic_add(f, i, -fn * bary[0])
    wp.atomic_add(f, j, -fn * bary[1])
    wp.atomic_add(f, k, -fn * bary[2])


@wp.kernel
def eval_particle_body_contact(
    particle_x: wp.array[wp.vec3],
    particle_v: wp.array[wp.vec3],
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    particle_radius: wp.array[float],
    particle_flags: wp.array[wp.int32],
    body_com: wp.array[wp.vec3],
    shape_body: wp.array[int],
    shape_material_ke: wp.array[float],
    shape_material_kd: wp.array[float],
    shape_material_kf: wp.array[float],
    shape_material_mu: wp.array[float],
    shape_material_friction_mode: wp.array[wp.int32],
    shape_material_ka: wp.array[float],
    particle_ke: float,
    particle_kd: float,
    particle_kf: float,
    particle_mu: float,
    particle_ka: float,
    contact_count: wp.array[int],
    contact_particle: wp.array[int],
    contact_shape: wp.array[int],
    contact_body_pos: wp.array[wp.vec3],
    contact_body_vel: wp.array[wp.vec3],
    contact_normal: wp.array[wp.vec3],
    contact_max: int,
    body_f_in_world_frame: bool,
    dt: float,
    # outputs
    particle_f: wp.array[wp.vec3],
    body_f: wp.array[wp.spatial_vector],
):
    tid = wp.tid()

    count = min(contact_max, contact_count[0])
    if tid >= count:
        return

    shape_index = contact_shape[tid]
    body_index = shape_body[shape_index]
    particle_index = contact_particle[tid]
    if (particle_flags[particle_index] & ParticleFlags.ACTIVE) == 0:
        return

    px = particle_x[particle_index]
    pv = particle_v[particle_index]

    X_wb = wp.transform_identity()
    X_com = wp.vec3()
    body_v_s = wp.spatial_vector()

    if body_index >= 0:
        X_wb = body_q[body_index]
        X_com = body_com[body_index]
        body_v_s = body_qd[body_index]

    # body position in world space
    bx = wp.transform_point(X_wb, contact_body_pos[tid])
    r = bx - wp.transform_point(X_wb, X_com)

    n = contact_normal[tid]
    c = wp.dot(n, px - bx) - particle_radius[particle_index]

    if c > particle_ka:
        return

    # take average material properties of shape and particle parameters
    ke = 0.5 * (particle_ke + shape_material_ke[shape_index])
    kd = 0.5 * (particle_kd + shape_material_kd[shape_index])
    kf = 0.5 * (particle_kf + shape_material_kf[shape_index])
    mu = 0.5 * (particle_mu + shape_material_mu[shape_index])
    if contact_friction_mode(shape_material_friction_mode, shape_index, -1) == int(ShapeFrictionMode.NONE):
        mu = 0.0

    body_w = wp.spatial_bottom(body_v_s)
    body_v = wp.spatial_top(body_v_s)

    # body velocity at the particle position
    bv = body_v + wp.transform_vector(X_wb, contact_body_vel[tid])
    if body_f_in_world_frame:
        bv += wp.cross(body_w, bx)
    else:
        bv += wp.cross(body_w, r)

    # relative velocity
    v = pv - bv

    # decompose relative velocity
    vn = wp.dot(n, v)
    vt = v - n * vn

    # contact elastic
    fn = n * c * ke

    # contact damping
    fd = n * damped_velocity(vn, c - particle_ka, dt) * kd

    # Coulomb friction (smooth, but gradients are numerically unstable around |vt| = 0)
    ft = wp.normalize(vt) * wp.min(kf * wp.length(vt), abs(mu * c * ke))

    f_total = fn + (fd + ft)

    wp.atomic_sub(particle_f, particle_index, f_total)

    if body_index >= 0:
        # Select the wrench first so the update is a single atomic call site, which
        # halves the records that Warp's deterministic mode reserves per thread.
        wrench = wp.spatial_vector(f_total, wp.cross(r, f_total))
        if body_f_in_world_frame:
            wrench = -wp.spatial_vector(f_total, wp.cross(bx, f_total))
        wp.atomic_add(body_f, body_index, wrench)


@wp.func
def _eval_body_contact(
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_com: wp.array[wp.vec3],
    shape_material_ke: wp.array[float],
    shape_material_kd: wp.array[float],
    shape_material_kf: wp.array[float],
    shape_material_ka: wp.array[float],
    shape_material_mu: wp.array[float],
    shape_material_friction_mode: wp.array[wp.int32],
    shape_body: wp.array[int],
    contact_count: wp.array[int],
    contact_point0: wp.array[wp.vec3],
    contact_point1: wp.array[wp.vec3],
    contact_surface_velocity: wp.vec3,
    contact_normal: wp.array[wp.vec3],
    contact_shape0: wp.array[int],
    contact_shape1: wp.array[int],
    contact_margin0: wp.array[float],
    contact_margin1: wp.array[float],
    rigid_contact_stiffness: wp.array[float],
    rigid_contact_damping: wp.array[float],
    rigid_contact_friction_scale: wp.array[float],
    recovery: MeshRecoveryData,
    contact_generation: wp.array[int],
    force_in_world_frame: bool,
    dt: float,
    tid: int,
):
    """Evaluate one rigid contact's penalty force.

    Returns:
        The wrenches on body A and body B, and 1 when the contact exerts a force,
        otherwise 0 with zero wrenches.
    """

    count = contact_count[0]
    if tid >= count:
        return wp.spatial_vector(), wp.spatial_vector(), 0

    # retrieve contact margins, compute average contact material properties
    ke = 0.0  # contact normal force stiffness
    kd = 0.0  # damping coefficient
    kf = 0.0  # contact friction gain
    ka = 0.0  # adhesion distance
    mu = 0.0  # friction coefficient
    mat_nonzero = 0
    margin_a = contact_margin0[tid]
    margin_b = contact_margin1[tid]
    shape_a = contact_shape0[tid]
    shape_b = contact_shape1[tid]
    if shape_a == shape_b:
        return wp.spatial_vector(), wp.spatial_vector(), 0
    body_a = -1
    body_b = -1
    if shape_a >= 0:
        mat_nonzero += 1
        ke += shape_material_ke[shape_a]
        kd += shape_material_kd[shape_a]
        kf += shape_material_kf[shape_a]
        ka += shape_material_ka[shape_a]
        mu += shape_material_mu[shape_a]
        body_a = shape_body[shape_a]
    if shape_b >= 0:
        mat_nonzero += 1
        ke += shape_material_ke[shape_b]
        kd += shape_material_kd[shape_b]
        kf += shape_material_kf[shape_b]
        ka += shape_material_ka[shape_b]
        mu += shape_material_mu[shape_b]
        body_b = shape_body[shape_b]
    if mat_nonzero > 0:
        ke /= float(mat_nonzero)
        kd /= float(mat_nonzero)
        kf /= float(mat_nonzero)
        ka /= float(mat_nonzero)
        mu /= float(mat_nonzero)
    if contact_friction_mode(shape_material_friction_mode, shape_a, shape_b) == int(ShapeFrictionMode.NONE):
        mu = 0.0

    # per-contact stiffness/damping/friction
    if rigid_contact_stiffness:
        contact_ke = rigid_contact_stiffness[tid]
        ke = contact_ke if contact_ke > 0.0 else ke
        contact_kd = rigid_contact_damping[tid]
        kd = contact_kd if contact_kd > 0.0 else kd
        contact_mu = rigid_contact_friction_scale[tid]
        mu = mu * contact_mu if contact_mu > 0.0 else mu

    # contact normal stored as A-to-B; this spring-damper kernel uses B-to-A
    # internally so that the existing force-application signs are preserved.
    n = -contact_normal[tid]
    bx_a = contact_point0[tid]
    bx_b = contact_point1[tid]
    r_a = wp.vec3(0.0)
    r_b = wp.vec3(0.0)
    X_wb_a = wp.transform_identity()
    X_wb_b = wp.transform_identity()
    if body_a >= 0:
        X_wb_a = body_q[body_a]
        X_com_a = body_com[body_a]
        bx_a = wp.transform_point(X_wb_a, bx_a) - margin_a * n
        r_a = bx_a - wp.transform_point(X_wb_a, X_com_a)

    if body_b >= 0:
        X_wb_b = body_q[body_b]
        X_com_b = body_com[body_b]
        bx_b = wp.transform_point(X_wb_b, bx_b) + margin_b * n
        r_b = bx_b - wp.transform_point(X_wb_b, X_com_b)

    d = wp.dot(n, bx_a - bx_b)

    if d >= ka:
        return wp.spatial_vector(), wp.spatial_vector(), 0

    damper_dt = dt
    if recovery.keys.shape[0] > 0:
        slot = active_recovery_contact(recovery, contact_generation[0], shape_a, shape_b, X_wb_a, X_wb_b, -n)
        if slot < -1:
            return wp.spatial_vector(), wp.spatial_vector(), 0
        if slot >= 0:
            d = -recovery_step_depth(recovery.contacts[slot].thickness, -d)
            # The spring is weak here, so a limited damper would let more fast bodies pass the wall
            damper_dt = 0.0

    # compute contact point velocity
    bv_a = wp.vec3(0.0)
    bv_b = wp.vec3(0.0)
    if body_a >= 0:
        body_v_s_a = body_qd[body_a]
        body_w_a = wp.spatial_bottom(body_v_s_a)
        body_v_a = wp.spatial_top(body_v_s_a)
        if force_in_world_frame:
            bv_a = body_v_a + wp.cross(body_w_a, bx_a)
        else:
            bv_a = body_v_a + wp.cross(body_w_a, r_a)

    if body_b >= 0:
        body_v_s_b = body_qd[body_b]
        body_w_b = wp.spatial_bottom(body_v_s_b)
        body_v_b = wp.spatial_top(body_v_s_b)
        if force_in_world_frame:
            bv_b = body_v_b + wp.cross(body_w_b, bx_b)
        else:
            bv_b = body_v_b + wp.cross(body_w_b, r_b)

    # relative velocity
    v = bv_a - bv_b
    surface_velocity_t = contact_surface_velocity - n * wp.dot(n, contact_surface_velocity)
    v -= surface_velocity_t

    # print(v)

    # decompose relative velocity
    vn = wp.dot(n, v)
    vt = v - n * vn

    # contact elastic
    fn = d * ke

    # contact damping
    fd = damped_velocity(vn, d, damper_dt) * kd

    ft = wp.vec3(0.0)
    if d < 0.0:
        friction_limit = -mu * (fn + fd)
        if friction_limit > 0.0 and kf > 0.0:
            # Avoid normalizing in the viscous branch, including at rest, so its
            # velocity derivative is kf without a singular intermediate value.
            ft = kf * vt
            speed_sq = wp.dot(vt, vt)
            slip_limit = friction_limit / kf
            if speed_sq > slip_limit * slip_limit:
                ft = vt * (friction_limit / wp.sqrt(speed_sq))

    f_total = n * (fn + fd) + ft
    # f_total = n * (fn + fd)
    # f_total = n * fn

    wrench_a = -wp.spatial_vector(f_total, wp.cross(r_a, f_total))
    wrench_b = wp.spatial_vector(f_total, wp.cross(r_b, f_total))
    if force_in_world_frame:
        wrench_a = wp.spatial_vector(f_total, wp.cross(bx_a, f_total))
        wrench_b = -wp.spatial_vector(f_total, wp.cross(bx_b, f_total))
    return wrench_a, wrench_b, 1


@wp.kernel
def eval_body_contact(
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_com: wp.array[wp.vec3],
    shape_material_ke: wp.array[float],
    shape_material_kd: wp.array[float],
    shape_material_kf: wp.array[float],
    shape_material_ka: wp.array[float],
    shape_material_mu: wp.array[float],
    shape_material_friction_mode: wp.array[wp.int32],
    shape_body: wp.array[int],
    contact_count: wp.array[int],
    contact_point0: wp.array[wp.vec3],
    contact_point1: wp.array[wp.vec3],
    contact_surface_velocity: wp.array[wp.vec3],
    contact_normal: wp.array[wp.vec3],
    contact_shape0: wp.array[int],
    contact_shape1: wp.array[int],
    contact_margin0: wp.array[float],
    contact_margin1: wp.array[float],
    rigid_contact_stiffness: wp.array[float],
    rigid_contact_damping: wp.array[float],
    rigid_contact_friction_scale: wp.array[float],
    recovery: MeshRecoveryData,
    contact_generation: wp.array[int],
    force_in_world_frame: bool,
    dt: float,
    body_f: wp.array[wp.spatial_vector],
):
    """Add each contact's wrenches to ``body_f`` with atomics."""
    tid = wp.tid()
    surface_velocity = wp.vec3(0.0)
    if contact_surface_velocity:
        surface_velocity = contact_surface_velocity[tid]
    wrench_a, wrench_b, active = _eval_body_contact(
        body_q,
        body_qd,
        body_com,
        shape_material_ke,
        shape_material_kd,
        shape_material_kf,
        shape_material_ka,
        shape_material_mu,
        shape_material_friction_mode,
        shape_body,
        contact_count,
        contact_point0,
        contact_point1,
        surface_velocity,
        contact_normal,
        contact_shape0,
        contact_shape1,
        contact_margin0,
        contact_margin1,
        rigid_contact_stiffness,
        rigid_contact_damping,
        rigid_contact_friction_scale,
        recovery,
        contact_generation,
        force_in_world_frame,
        dt,
        tid,
    )
    if active == 0:
        return
    body_a = contact_side_body(contact_shape0[tid], shape_body)
    body_b = contact_side_body(contact_shape1[tid], shape_body)
    # One atomic call site per body keeps Warp's deterministic record buffers small.
    if body_a >= 0:
        wp.atomic_add(body_f, body_a, wrench_a)
    if body_b >= 0:
        wp.atomic_add(body_f, body_b, wrench_b)


@wp.kernel
def eval_body_contact_per_contact(
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_com: wp.array[wp.vec3],
    shape_material_ke: wp.array[float],
    shape_material_kd: wp.array[float],
    shape_material_kf: wp.array[float],
    shape_material_ka: wp.array[float],
    shape_material_mu: wp.array[float],
    shape_material_friction_mode: wp.array[wp.int32],
    shape_body: wp.array[int],
    contact_count: wp.array[int],
    contact_point0: wp.array[wp.vec3],
    contact_point1: wp.array[wp.vec3],
    contact_surface_velocity: wp.array[wp.vec3],
    contact_normal: wp.array[wp.vec3],
    contact_shape0: wp.array[int],
    contact_shape1: wp.array[int],
    contact_margin0: wp.array[float],
    contact_margin1: wp.array[float],
    rigid_contact_stiffness: wp.array[float],
    rigid_contact_damping: wp.array[float],
    rigid_contact_friction_scale: wp.array[float],
    recovery: MeshRecoveryData,
    contact_generation: wp.array[int],
    force_in_world_frame: bool,
    dt: float,
    contact_wrench: wp.array[wp.spatial_vector],
):
    """Store each contact's wrenches in its own slots ``2 * tid`` (body A) and ``2 * tid + 1`` (body B).

    :func:`~newton._src.solvers.contact_gather.gather_contact_side_wrenches` sums them per body
    in a fixed order, so this path needs no atomics.
    """
    tid = wp.tid()
    surface_velocity = wp.vec3(0.0)
    if contact_surface_velocity:
        surface_velocity = contact_surface_velocity[tid]
    wrench_a, wrench_b, _active = _eval_body_contact(
        body_q,
        body_qd,
        body_com,
        shape_material_ke,
        shape_material_kd,
        shape_material_kf,
        shape_material_ka,
        shape_material_mu,
        shape_material_friction_mode,
        shape_body,
        contact_count,
        contact_point0,
        contact_point1,
        surface_velocity,
        contact_normal,
        contact_shape0,
        contact_shape1,
        contact_margin0,
        contact_margin1,
        rigid_contact_stiffness,
        rigid_contact_damping,
        rigid_contact_friction_scale,
        recovery,
        contact_generation,
        force_in_world_frame,
        dt,
        tid,
    )
    contact_wrench[2 * tid] = wrench_a
    contact_wrench[2 * tid + 1] = wrench_b


def eval_particle_contact_forces(model: Model, state: State, particle_f: wp.array, dt: float):
    if model.particle_count > 1 and model.particle_grid is not None:
        wp.launch(
            kernel=eval_particle_contact,
            dim=model.particle_count,
            inputs=[
                model.particle_grid.id,
                state.particle_q,
                state.particle_qd,
                model.particle_radius,
                model.particle_flags,
                model.particle_ke,
                model.particle_kd,
                model.particle_kf,
                model.particle_mu,
                model.particle_cohesion,
                model.particle_max_radius,
                dt,
            ],
            outputs=[particle_f],
            device=model.device,
        )


def eval_triangle_contact_forces(model: Model, state: State, particle_f: wp.array):
    if model.tri_count and model.particle_count:
        wp.launch(
            kernel=eval_triangle_contact,
            dim=model.tri_count * model.particle_count,
            inputs=[
                model.particle_count,
                state.particle_q,
                state.particle_qd,
                model.tri_indices,
                model.tri_materials,
                model.particle_radius,
                model.soft_contact_ke,
            ],
            outputs=[particle_f],
            device=model.device,
        )


def eval_body_contact_forces(
    model: Model,
    state: State,
    contacts: Contacts | None,
    dt: float,
    force_in_world_frame: bool = False,
    body_f_out: wp.array | None = None,
    body_q: wp.array | None = None,
    body_qd: wp.array | None = None,
    deterministic: bool = False,
):
    """Add rigid-contact penalty wrenches to ``body_f_out``.

    With ``deterministic``, each contact stores its wrenches in its own slots and a
    gather sums them per body in contact order, so the result does not depend on
    thread scheduling and no atomics are recorded by Warp's deterministic mode.
    """
    if contacts is None or not contacts.rigid_contact_max:
        return
    if body_f_out is None:
        body_f_out = state.body_f
    if body_q is None:
        body_q = state.body_q
    if body_qd is None:
        body_qd = state.body_qd
    inputs = [
        body_q,
        body_qd,
        model.body_com,
        model.shape_material_ke,
        model.shape_material_kd,
        model.shape_material_kf,
        model.shape_material_ka,
        model.shape_material_mu,
        model.shape_material_friction_mode,
        model.shape_body,
        contacts.rigid_contact_count,
        contacts.rigid_contact_point0,
        contacts.rigid_contact_point1,
        contacts.rigid_contact_surface_velocity,
        contacts.rigid_contact_normal,
        contacts.rigid_contact_shape0,
        contacts.rigid_contact_shape1,
        contacts.rigid_contact_margin0,
        contacts.rigid_contact_margin1,
        contacts.rigid_contact_stiffness,
        contacts.rigid_contact_damping,
        contacts.rigid_contact_friction,
        contacts._mesh_recovery_contacts or empty_mesh_recovery(model.device.alias),
        contacts.contact_generation,
        force_in_world_frame,
        dt,
    ]
    if not deterministic or model.body_count == 0:
        wp.launch(
            kernel=eval_body_contact,
            dim=contacts.rigid_contact_max,
            inputs=inputs,
            outputs=[body_f_out],
            device=model.device,
        )
        return

    # Keep gradient storage so the gather propagates body_f adjoints back to each contact.
    contact_wrench = wp.empty(
        2 * contacts.rigid_contact_max,
        dtype=wp.spatial_vector,
        device=model.device,
        requires_grad=body_f_out.requires_grad,
    )
    wp.launch(
        kernel=eval_body_contact_per_contact,
        dim=contacts.rigid_contact_max,
        inputs=inputs,
        outputs=[contact_wrench],
        device=model.device,
    )
    contact_sides = sort_contact_sides_by_body(model, contacts)
    wp.launch(
        kernel=gather_contact_side_wrenches,
        dim=model.body_count,
        inputs=[contact_sides.body_start, contact_sides.body_end, contact_sides.sides, contact_wrench],
        outputs=[body_f_out],
        device=model.device,
    )


def eval_particle_body_contact_forces(
    model: Model,
    state: State,
    contacts: Contacts | None,
    particle_f: wp.array,
    body_f: wp.array,
    dt: float,
    body_f_in_world_frame: bool = False,
    body_q: wp.array | None = None,
    body_qd: wp.array | None = None,
):
    if contacts is not None and contacts.soft_contact_max:
        contacts._assert_particle_only_soft_contacts("SolverSemiImplicit")
        if body_q is None:
            body_q = state.body_q
        if body_qd is None:
            body_qd = state.body_qd
        wp.launch(
            kernel=eval_particle_body_contact,
            dim=contacts.soft_contact_max,
            inputs=[
                state.particle_q,
                state.particle_qd,
                body_q,
                body_qd,
                model.particle_radius,
                model.particle_flags,
                model.body_com,
                model.shape_body,
                model.shape_material_ke,
                model.shape_material_kd,
                model.shape_material_kf,
                model.shape_material_mu,
                model.shape_material_friction_mode,
                model.shape_material_ka,
                model.soft_contact_ke,
                model.soft_contact_kd,
                model.soft_contact_kf,
                model.soft_contact_mu,
                model.particle_adhesion,
                contacts.soft_contact_count,
                contacts.soft_contact_particle,
                contacts.soft_contact_shape,
                contacts.soft_contact_body_pos,
                contacts.soft_contact_body_vel,
                contacts.soft_contact_normal,
                contacts.soft_contact_max,
                body_f_in_world_frame,
                dt,
            ],
            # outputs
            outputs=[particle_f, body_f],
            device=model.device,
        )
