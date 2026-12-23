# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Contact-only implicit initial displacement for the VBD particle solve."""

import warp as wp

from ...geometry.kernels import triangle_closest_point_barycentric
from ...geometry.soft_contacts_mesh import (
    _make_soft_contact_filter_data,
    _soft_contact_force_enabled,
    _SoftContactFilterData,
)
from ...geometry.tri_mesh_collision import (
    TriMeshCollisionInfo,
    get_edge_colliding_edges_count,
    get_vertex_colliding_triangles_count,
)
from ...sim import BodyFlags
from .particle_vbd_kernels import evaluate_self_contact_force_norm, vbd_particle_is_fixed
from .rigid_vbd_kernels import _evaluate_rigid_soft_contact_force_norm


@wp.struct
class _Contact:
    particles: wp.vec4i
    weights: wp.vec4
    normal: wp.vec3
    gap: float
    stiffness: float
    friction: float
    surface_displacement: wp.vec3


@wp.struct
class _ContactBuffer:
    rows: wp.array[_Contact]
    count: wp.array[int]
    degree: wp.array[int]
    impulses: wp.array[wp.vec3]


@wp.func
def _append_contact(
    particles: wp.vec4i,
    weights: wp.vec4,
    normal: wp.vec3,
    gap: float,
    stiffness: float,
    friction: float,
    surface_displacement: wp.vec3,
    x: wp.array[wp.vec3],
    x_prev: wp.array[wp.vec3],
    inverse_mass: wp.array[float],
    buffer: _ContactBuffer,
):
    index = wp.atomic_add(buffer.count, 0, 1)
    row = _Contact()
    row.particles = particles
    row.weights = weights
    row.normal = normal
    row.gap = gap
    row.stiffness = stiffness
    row.friction = friction
    prescribed = wp.vec3()
    for j in range(4):
        particle = particles[j]
        if particle >= 0 and weights[j] != 0.0:
            wp.atomic_add(buffer.degree, particle, 1)
            if inverse_mass[particle] == 0.0:
                prescribed += weights[j] * (x[particle] - x_prev[particle])
    # The gap already uses the kinematic targets. Include only their tangential
    # travel in slip. Projection subtracts the surface motion from the free step.
    tangent = prescribed - normal * wp.dot(normal, prescribed)
    row.surface_displacement = surface_displacement - tangent
    buffer.rows[index] = row
    buffer.impulses[index] = wp.vec3()


@wp.func
def _append_self_contact(
    particles: wp.vec4i,
    weights: wp.vec4,
    separation: wp.vec3,
    x: wp.array[wp.vec3],
    x_prev: wp.array[wp.vec3],
    inverse_mass: wp.array[float],
    displacement: wp.array[wp.vec3],
    margin: float,
    stiffness: float,
    friction: float,
    buffer: _ContactBuffer,
):
    distance = wp.length(separation)
    if distance > 0.0 and stiffness > 0.0:
        n = separation / distance
        relative_displacement = wp.vec3()
        for j in range(4):
            relative_displacement += weights[j] * displacement[particles[j]]
        if distance <= margin or distance + wp.dot(n, relative_displacement) < margin:
            gradient, hessian = evaluate_self_contact_force_norm(distance, margin, stiffness)
            _append_contact(
                particles, weights, n, gradient / hessian, hessian, friction, wp.vec3(), x, x_prev, inverse_mass, buffer
            )


@wp.func
def _edge_list_contains(info: TriMeshCollisionInfo, edge: int, other: int) -> bool:
    offset = info.edge_colliding_edges_offsets[edge]
    for j in range(get_edge_colliding_edges_count(info, edge)):
        if info.edge_colliding_edges[2 * (offset + j) + 1] == other:
            return True
    return False


@wp.kernel
def _collect_self_contacts(
    info: TriMeshCollisionInfo,
    triangles: wp.array2d[int],
    edges: wp.array2d[int],
    x: wp.array[wp.vec3],
    x_prev: wp.array[wp.vec3],
    inverse_mass: wp.array[float],
    displacement: wp.array[wp.vec3],
    margin: float,
    stiffness: float,
    friction: float,
    parallel_epsilon: float,
    buffer: _ContactBuffer,
):
    i = wp.tid()
    if i < x.shape[0]:
        offset = info.vertex_colliding_triangles_offsets[i]
        for j in range(get_vertex_colliding_triangles_count(info, i)):
            face = info.vertex_colliding_triangles[2 * (offset + j) + 1]
            a = triangles[face, 0]
            b = triangles[face, 1]
            c = triangles[face, 2]
            bary = triangle_closest_point_barycentric(x[a], x[b], x[c], x[i])
            separation = (x[i] - x[a]) - bary[1] * (x[b] - x[a]) - bary[2] * (x[c] - x[a])
            _append_self_contact(
                wp.vec4i(i, a, b, c),
                wp.vec4(1.0, -bary[0], -bary[1], -bary[2]),
                separation,
                x,
                x_prev,
                inverse_mass,
                displacement,
                margin,
                stiffness,
                friction,
                buffer,
            )
    else:
        first = i - x.shape[0]
        offset = info.edge_colliding_edges_offsets[first]
        for j in range(get_edge_colliding_edges_count(info, first)):
            second = info.edge_colliding_edges[2 * (offset + j) + 1]
            # Keep each pair once, on the lower edge index. A full candidate
            # list can drop a pair that only the partner edge still stores.
            if first == second or (first > second and _edge_list_contains(info, second, first)):
                continue
            a = edges[first, 2]
            b = edges[first, 3]
            c = edges[second, 2]
            d = edges[second, 3]
            st = wp.closest_point_edge_edge(x[a], x[b], x[c], x[d], parallel_epsilon)
            separation = (x[a] - x[c]) + st[0] * (x[b] - x[a]) - st[1] * (x[d] - x[c])
            _append_self_contact(
                wp.vec4i(a, b, c, d),
                wp.vec4(1.0 - st[0], st[0], st[1] - 1.0, -st[1]),
                separation,
                x,
                x_prev,
                inverse_mass,
                displacement,
                margin,
                stiffness,
                friction,
                buffer,
            )


@wp.kernel
def _collect_rigid_contacts(
    count: wp.array[int],
    corners: wp.array[wp.vec3i],
    barycentric: wp.array[wp.vec3],
    shapes: wp.array[int],
    contact_point: wp.array[wp.vec3],
    contact_normal: wp.array[wp.vec3],
    surface_velocity: wp.array[wp.vec3],
    x: wp.array[wp.vec3],
    x_prev: wp.array[wp.vec3],
    inverse_mass: wp.array[float],
    displacement: wp.array[wp.vec3],
    radius: wp.array[float],
    margin: wp.array[float],
    shape_body: wp.array[int],
    body_flags: wp.array[int],
    external_rigid_motion: bool,
    prev_pose: wp.array[wp.transform],
    next_pose: wp.array[wp.transform],
    stiffness: wp.array[float],
    friction: wp.array[float],
    dt: float,
    use_barrier: bool,
    contact_filter: _SoftContactFilterData,
    buffer: _ContactBuffer,
):
    k = wp.tid()
    if k >= count[0] or not _soft_contact_force_enabled(k, contact_filter):
        return
    particles = corners[k]
    if particles[0] < 0:
        return
    shape = shapes[k]
    body = shape_body[shape]
    # An external solver prescribes the body's trajectory, even for a
    # dynamic body. Leave two-way rigid contacts to the coupled solve.
    last = wp.transform_identity()
    current = wp.transform_identity()
    if body >= 0:
        if not external_rigid_motion and (body_flags[body] & int(BodyFlags.KINEMATIC)) == 0:
            return
        if not prev_pose or not next_pose:
            return
        last = prev_pose[body]
        current = next_pose[body]
    # Match the barycentric position and maximum radius used by the VBD force.
    bary = wp.vec3(1.0, 0.0, 0.0)
    if particles[1] >= 0:
        bary = barycentric[k]
    point = wp.vec3()
    step = wp.vec3()
    contact_radius = float(0.0)
    for j in range(3):
        particle = particles[j]
        if particle >= 0:
            point += bary[j] * x[particle]
            step += bary[j] * displacement[particle]
            contact_radius = wp.max(contact_radius, radius[particle])
    n = contact_normal[k]
    radius_sum = contact_radius + margin[shape]
    start = wp.transform_point(last, contact_point[k])
    end = wp.transform_point(current, contact_point[k])
    travel = end - start
    # Conveyor surface motion is tangential material travel. Collider translation
    # changes both the signed gap and the slip velocity.
    conveyor = wp.transform_vector(current, surface_velocity[k]) * dt
    travel += conveyor - n * wp.dot(n, conveyor)
    distance = wp.dot(n, point - start)
    if stiffness[k] > 0.0 and (distance <= radius_sum or distance + wp.dot(n, step - travel) < radius_sum):
        gradient, hessian = _evaluate_rigid_soft_contact_force_norm(distance, radius_sum, stiffness[k], use_barrier)
        _append_contact(
            wp.vec4i(particles[0], particles[1], particles[2], -1),
            wp.vec4(bary[0], bary[1], bary[2], 0.0),
            n,
            gradient / hessian,
            hessian,
            friction[k],
            travel,
            x,
            x_prev,
            inverse_mass,
            buffer,
        )


@wp.kernel
def _initialize_inverse_mass(flags: wp.array[int], mass_inverse: wp.array[float], effective_inverse: wp.array[float]):
    i = wp.tid()
    effective_inverse[i] = 0.0 if vbd_particle_is_fixed(flags[i], mass_inverse[i]) else mass_inverse[i]


@wp.func
def _solve_tangential_impulse(slip: wp.vec3, weight: float, friction_limit: float, epsilon: float) -> wp.vec3:
    speed = wp.length(slip)
    if speed > 0.0 and friction_limit > 0.0:
        limit = weight * friction_limit
        end = wp.max(0.0, speed - limit)
        if epsilon > 0.0 and speed < limit + epsilon:
            # Newton regularizes Coulomb friction by 2s-s² for 0 <= s <= 1.
            # Rationalize the smaller root, which remains accurate in the stick limit.
            b = 1.0 + 2.0 * limit / epsilon
            end = 2.0 * speed / (b + wp.sqrt(wp.max(0.0, b * b - 4.0 * limit * speed / (epsilon * epsilon))))
        return slip * ((end - speed) / (weight * speed))
    return wp.vec3()


@wp.kernel
def _project_contacts(
    buffer: _ContactBuffer,
    displacement: wp.array[wp.vec3],
    inverse_mass: wp.array[float],
    dt: float,
    epsilon: float,
    delta: wp.array[wp.vec3],
    worker_count: int,
):
    index = wp.tid()
    while index < buffer.count[0]:
        row = buffer.rows[index]
        relative = -row.surface_displacement
        weight = float(0.0)
        degree = int(1)
        for j in range(4):
            p = row.particles[j]
            alpha = row.weights[j]
            if p >= 0 and alpha != 0.0:
                relative += alpha * displacement[p]
                weight += alpha * alpha * inverse_mass[p]
                if inverse_mass[p] > 0.0:
                    degree = wp.max(degree, buffer.degree[p])
        if weight > 0.0:
            # Remove this row's contribution to solve against the other
            # rows. Units are impulse times dt, so the compliance is 1/(k dt²).
            old = buffer.impulses[index]
            free = relative - weight * old
            normal_step = wp.dot(row.normal, free)
            normal_impulse = wp.max(0.0, -(row.gap + normal_step) / (weight + 1.0 / (row.stiffness * dt * dt)))
            normal_load = normal_impulse
            if row.particles[3] < 0:
                # Rigid contacts use at most three corners. Cloth tension can
                # balance an existing compression that this local solve would
                # release. Cancel approach at most and let VBD resolve rebound.
                stopping_impulse = wp.max(0.0, -normal_step / weight)
                if normal_impulse > stopping_impulse:
                    normal_impulse = stopping_impulse
                    # Friction uses the full penalty load at the predicted gap
                    # (force times dt²), including the balanced part.
                    gap = row.gap + wp.max(0.0, normal_step)
                    normal_load = wp.max(0.0, -gap * row.stiffness * dt * dt)
            tangent = _solve_tangential_impulse(
                free - normal_step * row.normal, weight, row.friction * normal_load, epsilon
            )
            # Relax by the maximum number of contacting constraints at any
            # moving corner to bound the simultaneous Jacobi update.
            change = (normal_impulse * row.normal + tangent - old) / float(degree)
            buffer.impulses[index] = old + change
            for j in range(4):
                p = row.particles[j]
                if p >= 0:
                    wp.atomic_add(delta, p, inverse_mass[p] * row.weights[j] * change)
        index += worker_count


@wp.kernel
def _apply_displacement(displacement: wp.array[wp.vec3], delta: wp.array[wp.vec3]):
    i = wp.tid()
    displacement[i] = displacement[i] + delta[i]
    delta[i] = wp.vec3()


class ContactPredictor:
    """Solve a contact-only approximation of the implicit step to initialize VBD.

    Uses current contact geometry, inverse masses and the authored regularized
    Coulomb law. Contact impulses are rebuilt at each step. Elastic forces,
    damping, and two-way rigid dynamics are evaluated by the full VBD sweeps.
    """

    def __init__(self, solver):
        model = solver.model
        self.buffer = _ContactBuffer()
        self.buffer.count = wp.zeros(1, dtype=int, device=model.device)
        self.buffer.degree = wp.empty(model.particle_count, dtype=int, device=model.device)
        self.delta = wp.empty_like(model.particle_q)
        self.inverse_mass = wp.empty_like(model.particle_inv_mass)
        self.self_capacity = 0
        if solver.particle_enable_self_contact:
            info = solver.trimesh_collision_info
            # Each candidate consists of two integer indices. Edge pairs are
            # normally reciprocal, but the detector buffers can be asymmetric.
            self.self_capacity = (info.vertex_colliding_triangles.size + info.edge_colliding_edges.size) // 2
        self.capacity = 0
        self.ensure_capacity(solver, solver.body_particle_contact_material_ke.size)

    def ensure_capacity(self, solver, rigid_capacity):
        required = self.self_capacity + rigid_capacity
        if required > self.capacity:
            if solver.device.is_capturing:
                raise RuntimeError(
                    "Run one uncaptured step with the larger contact buffer before graph capture "
                    "to allocate particle contact prediction storage."
                )
            self.buffer.rows = wp.empty(required, dtype=_Contact, device=solver.device)
            self.buffer.impulses = wp.empty(required, dtype=wp.vec3, device=solver.device)
            self.capacity = required

    def collect_self_contacts(self, solver, x):
        model = solver.model
        wp.launch(
            _collect_self_contacts,
            model.particle_count + model.edge_count,
            inputs=[
                solver.trimesh_collision_info,
                model.tri_indices,
                model.edge_indices,
                x,
                solver.particle_q_prev,
                self.inverse_mass,
                solver.particle_displacements,
                solver.particle_self_contact_margin,
                model.soft_contact_ke,
                model.soft_contact_mu,
                solver._self_contact_edge_edge_parallel_epsilon,
                self.buffer,
            ],
            device=model.device,
        )

    def predict(self, solver, state_in, state_out, contacts, dt):
        model = solver.model
        device = model.device
        if not self.capacity:
            return
        displacement = solver.particle_displacements
        buffer = self.buffer
        buffer.count.zero_()
        buffer.degree.zero_()
        wp.launch(
            _initialize_inverse_mass,
            model.particle_count,
            inputs=[model.particle_flags, model.particle_inv_mass, self.inverse_mass],
            device=device,
        )
        if solver.particle_enable_self_contact:
            self.collect_self_contacts(solver, state_in.particle_q)
        if contacts is not None and contacts.soft_contact_max:
            pose = state_out.body_q if solver.integrate_with_external_rigid_solver else state_in.body_q
            previous = (
                state_in.body_q
                if solver.integrate_with_external_rigid_solver
                else (solver.body_q_prev if model.body_count else None)
            )
            contact_filter = _make_soft_contact_filter_data(model, contacts, state_in.particle_q, pose)
            wp.launch(
                _collect_rigid_contacts,
                contacts.soft_contact_max,
                inputs=[
                    contacts.soft_contact_count,
                    contacts.soft_contact_indices,
                    contacts.soft_contact_barycentric,
                    contacts.soft_contact_shape,
                    contacts.soft_contact_body_pos,
                    contacts.soft_contact_normal,
                    contacts.soft_contact_body_vel,
                    state_in.particle_q,
                    solver.particle_q_prev,
                    self.inverse_mass,
                    displacement,
                    model.particle_radius,
                    model.shape_margin,
                    model.shape_body,
                    model.body_flags,
                    solver.integrate_with_external_rigid_solver,
                    previous,
                    pose,
                    solver.body_particle_contact_material_ke,
                    solver.body_particle_contact_material_mu,
                    dt,
                    solver.rigid_soft_contact_use_log_barrier,
                    contact_filter,
                    buffer,
                ],
                device=device,
            )
        workers = min(model.particle_count * 4, self.capacity)
        if solver._predictor_max_records:
            # Bound the per-thread scatter even when rigid contacts grow
            # beyond the original allocation. Each row has four corners.
            rows_per_worker = solver._predictor_max_records // 4
            workers = (self.capacity + rows_per_worker - 1) // rows_per_worker
        self.delta.zero_()
        # A single row converges in one sweep. Self-contact rows share many
        # more corners, so degree relaxation needs more sweeps for a stack.
        sweeps = 32 if solver.particle_enable_self_contact else 4
        for _ in range(sweeps):
            wp.launch(
                _project_contacts,
                workers,
                inputs=[buffer, displacement, self.inverse_mass, dt, solver.friction_epsilon * dt, self.delta, workers],
                device=device,
            )
            wp.launch(_apply_displacement, model.particle_count, inputs=[displacement, self.delta], device=device)
