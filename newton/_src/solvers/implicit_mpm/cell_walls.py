# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Experimental pressure-weighted wall contacts for P0-cell integration.

A constant cell pressure loads Q1 vertices through the transpose of the
volume-weighted divergence. Contributions of adjacent cells cancel except
for their volume difference. Near a wall we give the contact reaction
the same distribution by averaging face velocities with those differences.
Particle contacts remain active to enforce individual gap constraints.
"""

from copy import copy
from types import SimpleNamespace

import warp as wp
import warp.sparse as sp

from .rasterized_collisions import Collider
from .solver_implicit_mpm import SolverImplicitMPM

wp.set_module_options({"enable_backward": False, "max_unroll": 1})


@wp.struct
class Rows:
    # Atomic cursor shared by wall and particle contacts.
    count: wp.array[int]
    overflow: wp.array[int]
    mesh: wp.array[int]
    # Nonnegative values index native rows. Wall rows encode -(6 * owner + side) - 2.
    source: wp.array[int]
    x: wp.array[wp.vec3]
    normal: wp.array[wp.vec3]
    velocity: wp.array[wp.vec3]
    mu: wp.array[float]
    adhesion: wp.array[float]
    impulse: wp.array[wp.vec3]


def allocate(capacity, overflow):
    r = Rows()
    r.overflow = overflow
    r.count = wp.zeros(1, dtype=int)
    r.mesh = wp.full(capacity, -1, dtype=int)
    r.source = wp.full(capacity, -1, dtype=int)
    r.x = wp.zeros(capacity, dtype=wp.vec3)
    r.normal = wp.zeros_like(r.x)
    r.velocity = wp.zeros_like(r.x)
    r.impulse = wp.zeros_like(r.x)
    r.mu = wp.full(capacity, -1.0, dtype=float)
    r.adhesion = wp.zeros_like(r.mu)
    return r


@wp.func
def reserve_row(rows: Rows):
    r = wp.atomic_add(rows.count, 0, 1)
    if r >= rows.mesh.shape[0]:
        wp.atomic_max(rows.overflow, 0, r + 1)
        return -1
    return r


@wp.func
def pose_of(c: Collider, poses: wp.array[wp.transform], k: int):
    body = c.collider_body_index[k]
    if body >= 0:
        return poses[body]
    return wp.transform_identity()


@wp.kernel
def clear_history(history: wp.array[wp.vec4], overflow: wp.array[int], mask: wp.array[wp.bool]):
    if not mask or mask[0]:
        if history:
            history[wp.tid()] = wp.vec4(0.0)
        if wp.tid() == 0:
            overflow[0] = 0


@wp.kernel
def sample_walls(
    offsets: wp.array[int],
    particles: wp.array[int],
    coords: wp.array[wp.vec3],
    pos: wp.array[wp.vec3],
    radius: wp.array[float],
    h: float,
    dt: float,
    c: Collider,
    poses: wp.array[wp.transform],
    twists: wp.array[wp.spatial_vector],
    rows: Rows,
    history: wp.array[wp.vec4],
):
    cell, side = wp.tid()
    begin = offsets[cell]
    end = offsets[cell + 1]
    if begin == end:
        return
    axis = side // 2
    u = (axis + 1) % 3
    v = (axis + 2) % 3
    # Each occupied quadrant contributes once, irrespective of particle density.
    occupied = int(0)
    reach = float(0.0)
    local = wp.vec3(0.0)
    count = float(0.0)
    for j in range(begin, end):
        p = particles[j]
        reach = wp.max(reach, radius[p])
        a = int(coords[p][u] >= 0.5)
        b = int(coords[p][v] >= 0.5)
        bit = 1 << (2 * a + b)
        if (occupied & bit) == 0:
            occupied = occupied | bit
            local[u] += 0.25 + 0.5 * float(a)
            local[v] += 0.25 + 0.5 * float(b)
            count += 1.0
    if reach == 0.0:
        return
    local /= count
    local[axis] = float(side % 2)
    first = particles[begin]
    low = pos[first] - h * coords[first]
    direction = wp.vec3(0.0)
    direction[axis] = 1.0 - 2.0 * float(side % 2)
    start = low + h * local
    dist = h + reach + 1.0e-4 * h
    normal = wp.vec3(0.0)
    mesh_id = int(-1)
    face = int(-1)
    for k in range(c.collider_mesh.shape[0]):
        pose = pose_of(c, poses, k)
        inv = wp.transform_inverse(pose)
        ray = wp.mesh_query_ray(
            c.collider_mesh[k], wp.transform_point(inv, start), wp.transform_vector(inv, direction), dist
        )
        if ray.result:
            n = wp.transform_vector(pose, ray.normal)
            if wp.argmax(wp.abs(n)) == axis and wp.dot(direction, n) < 0.0:
                dist = ray.t
                normal = n
                mesh_id = k
                face = ray.face
    if mesh_id < 0:
        return
    local += dist / h * direction
    x = low + h * local
    owner = int(-1)
    gap = float(h)
    for j in range(begin, end):
        p = particles[j]
        d = wp.dot(pos[p] - x, normal)
        g = d - radius[p]
        if d >= 0.0 and (g < gap or (g == gap and p < owner)):
            owner = p
            gap = g
    if owner < 0 or (dist > h + 1.0e-4 * h and gap > 0.1 * h):
        return
    r = reserve_row(rows)
    if r < 0:
        return
    rows.x[r] = x
    rows.normal[r] = normal
    rows.mesh[r] = mesh_id
    key = 6 * owner + side
    rows.source[r] = -key - 2
    if history:
        old = history[key]
        if int(old[3]) == mesh_id + 1:
            rows.impulse[r] = wp.vec3(old[0], old[1], old[2])
    label = c.face_material_index[c.collider_face_offset[mesh_id] + face]
    material = c.collider_material_offset[mesh_id] + wp.clamp(label, 0, c.collider_material_count[mesh_id] - 1)
    rows.mu[r] = c.material_friction[material]
    body = c.collider_body_index[mesh_id]
    if body >= 0:
        arm = x - wp.transform_point(poses[body], c.body_com[body])
        omega = wp.spatial_bottom(twists[body])
        velocity = wp.spatial_top(twists[body])
        angle = wp.length(omega) * dt
        if angle > 1.0e-5:
            rot = wp.quat_from_axis_angle(wp.normalize(omega), angle)
            velocity += (wp.quat_rotate(rot, arm) - arm) / dt
        else:
            velocity += wp.cross(omega, arm)
        rows.velocity[r] = velocity


@wp.kernel
def pack_guards(
    rows: Rows,
    ids: wp.array[int],
    normal: wp.array[wp.vec3],
    velocity: wp.array[wp.vec3],
    mu: wp.array[float],
    adhesion: wp.array[float],
    impulse: wp.array[wp.vec3],
    pos: wp.array[wp.vec3],
    offsets: wp.array[int],
    columns: wp.array[int],
    values: wp.array[float],
    rr: wp.array[int],
    cc: wp.array[int],
    vv: wp.array[float],
):
    n = wp.tid()
    if ids[n] < 0 or offsets[n] == offsets[n + 1]:
        return
    r = reserve_row(rows)
    if r < 0:
        return
    rows.mesh[r] = ids[n]
    rows.source[r] = n
    # Keep the two-hop Q1 row assembled by CellQuadrature (at most 27 entries).
    for k in range(offsets[n], offsets[n + 1]):
        slot = r * 64 + k - offsets[n]
        rr[slot] = r
        cc[slot] = columns[k]
        vv[slot] = values[k]
    rows.x[r] = pos[n]
    rows.normal[r] = normal[n]
    rows.velocity[r] = velocity[n]
    rows.mu[r] = mu[n]
    rows.adhesion[r] = adhesion[n]
    rows.impulse[r] = impulse[n]


@wp.kernel
def save_impulses(rows: Rows, native: wp.array[wp.vec3], history: wp.array[wp.vec4]):
    r = wp.tid()
    if rows.mesh[r] < 0:
        return
    src = rows.source[r]
    if src >= 0:
        native[src] = rows.impulse[r]
    elif history:
        key = -src - 2
        imp = rows.impulse[r]
        history[key] = wp.vec4(imp[0], imp[1], imp[2], float(rows.mesh[r] + 1))


@wp.func
def volume_at(cell_grid: wp.uint64, part: wp.array[int], vol: wp.array[float], cell: wp.vec3i):
    gi = wp.volume_lookup_index(cell_grid, cell[0], cell[1], cell[2])
    if gi < 0:
        return 0.0
    q = gi
    if part:
        q = part[gi]
    if q < 0 or q >= vol.shape[0]:
        return 0.0
    return vol[q]


@wp.kernel
def flux_rows(
    rows: Rows,
    h: float,
    cell_grid: wp.uint64,
    vert_grid: wp.uint64,
    part: wp.array[int],
    nodes: wp.array[int],
    vol: wp.array[float],
    inv: wp.array[float],
    rr: wp.array[int],
    cc: wp.array[int],
    vv: wp.array[float],
):
    r = wp.tid()
    if rows.mesh[r] < 0 or rows.source[r] >= -1:
        return
    base = 64 * r
    side = (-rows.source[r] - 2) % 6
    a = side // 2
    b = (a + 1) % 3
    c = (a + 2) % 3
    sign = 1.0 - 2.0 * float(side % 2)
    x = rows.x[r] / h
    total = float(0.0)
    count = int(0)
    # A Q1 vertex with index i is at (i-1/2)h.
    for j in range(4):
        cell = wp.vec3i(0)
        t = float(1.0)
        for k in range(2):
            axis = (a + 1 + k) % 3
            cell[axis] = int(wp.floor(x[axis])) + ((j >> k) & 1)
            t *= wp.max(0.0, 1.0 - wp.abs(x[axis] - float(cell[axis])))
        # Roundoff at a column center must not widen the contact stencil.
        if t <= 1.0e-6:
            continue
        startcol = count
        totalcol = float(0.0)
        start = int(wp.floor(x[a])) - 1
        cell[a] = start - 1
        prev = volume_at(cell_grid, part, vol, cell)
        for k in range(4):
            cell[a] = start + k
            cur = volume_at(cell_grid, part, vol, cell)
            jump = (prev - cur) * sign
            prev = cur
            dist = wp.abs(float(cell[a]) - 0.5 - x[a])
            if dist > 1.2501 or jump <= 0.000001 * h * h * h:
                continue
            # Normalize each column before bilinear blending in the wall plane.
            weight = t * jump
            first = count
            for m in range(4):
                ijk = cell
                ijk[b] = cell[b] + (m % 2)
                ijk[c] = cell[c] + (m // 2)
                gi = wp.volume_lookup_index(vert_grid, ijk[0], ijk[1], ijk[2])
                if gi < 0:
                    continue
                node = gi
                if nodes:
                    node = nodes[gi]
                if node < 0 or node >= inv.shape[0] or inv[node] <= 0.0:
                    continue
                cc[base + count] = node
                vv[base + count] = weight
                count += 1
            if count != first + 4:
                count = first
            else:
                totalcol += weight
        if totalcol > 0.0:
            for n in range(startcol, count):
                vv[base + n] *= t / totalcol
            total += t
    if total <= 0.0:
        rows.mesh[r] = -1
        rows.mu[r] = -1.0
        rows.normal[r] = wp.vec3(0.0)
        rows.impulse[r] = wp.vec3(0.0)
        return
    for j in range(count):
        rr[base + j] = r
        vv[base + j] *= 0.25 / total


class CellWallSolver(SolverImplicitMPM):
    """Private experiment for axis-aligned, nonadhesive tank walls.

    Use a single CUDA world, sparse P0-cell integration, uncolored pic8
    contacts and static or prescribed mesh colliders. Each occupied cell
    casts one ray per oriented face through its occupied quadrant centroid.
    Captured steps reserve two contacts per particle in aggregate. Call
    :meth:`check_sparse_grid_rebuild_status` after replay to detect overflow.
    """

    def __init__(self, model, config):
        self._overflow = wp.zeros(1, dtype=int, device=model.device)
        super().__init__(model, config)
        if (
            not model.device.is_cuda
            or config.integration_scheme != "cell"
            or config.grid_type != "sparse"
            or self.collider_basis != "pic8"
        ):
            raise ValueError("Wall sampling requires sparse P0-cell integration and pic8 particle contacts")
        if self._initial_world_count > 1 or self.gs_colored_contacts or self.collider_velocity_mode != "forward":
            raise ValueError("Use a single world, uncolored contacts and prescribed forward velocities")
        # A particle can own only one wall sample per direction. The fourth
        # component stores mesh index + 1, so a cleared entry has no match.
        self.history = (
            wp.zeros(6 * model.particle_count, dtype=wp.vec4, device=model.device)
            if config.warmstart_mode != "none"
            else None
        )

    def _clear_reset_warmstarts(self, world_mask, reset_partitions):
        super()._clear_reset_warmstarts(world_mask, reset_partitions)
        wp.launch(
            clear_history,
            dim=self.history.size if self.history is not None else 1,
            inputs=[self.history, self._overflow, world_mask],
            device=self.model.device,
        )

    def check_sparse_grid_rebuild_status(self):
        """Check grid and contact capacity after graph replay. Reset after a failure."""
        super().check_sparse_grid_rebuild_status()
        required = int(self._overflow.numpy()[0])
        if required:
            raise RuntimeError(
                f"Captured wall solve needed {required} contact rows, reserved {2 * self.model.particle_count}"
            )

    def _rasterize_colliders(self, state_in, dt, last_step_data, scratch, pic, inv_cell_volume, collider_body_qd):
        self.positions = state_in.particle_q
        self.poses = state_in.body_q
        self.twists = collider_body_qd if collider_body_qd is not None else state_in.body_qd
        self.wall_dt = dt
        super()._rasterize_colliders(state_in, dt, last_step_data, scratch, pic, inv_cell_volume, collider_body_qd)

    def _solve_rheology(self, scratch, rigidity_operator):
        if rigidity_operator is not None:
            raise ValueError("Only kinematic particle contacts are supported")
        quad = self._cell_quadrature
        pic = quad.pic
        c = self._mpm_model.collider
        particles = pic.cell_particle_indices
        coords = pic.particle_coords.flatten()
        offsets = pic.cell_particle_offsets
        ncells = offsets.size - 1
        native = scratch.impulse_field.dof_values
        # Each nonempty cell owns at least one particle and has six directed
        # faces. A fixed upper bound also covers changing occupancy on replay.
        capacity = native.size + 6 * min(ncells, self.model.particle_count)
        # On replay, bound the solve cost in sparse tanks. As for grid
        # capacity, an overflow invalidates the run until the next reset.
        if self.model.device.is_capturing:
            capacity = min(capacity, 2 * self.model.particle_count)
        rows = allocate(capacity, self._overflow)
        self.rows = rows
        wp.launch(
            sample_walls,
            dim=(ncells, 6),
            inputs=[
                offsets,
                particles,
                coords,
                self.positions,
                self._mpm_model.particle_radius,
                self.voxel_size,
                self.wall_dt,
                c,
                self.poses,
                self.twists,
                rows,
                self.history,
            ],
        )
        # Four tangential columns, four candidate jumps and four Q1 vertices.
        rr = wp.full(capacity * 64, -1, dtype=int)
        cc = wp.full_like(rr, -1)
        vv = wp.zeros(capacity * 64, dtype=float)
        mat = scratch.collider_matrix
        wp.launch(
            pack_guards,
            dim=native.size,
            inputs=[
                rows,
                scratch.collider_ids,
                scratch.collider_normal_field.dof_values,
                scratch.collider_velocity,
                scratch.collider_friction,
                scratch.collider_adhesion,
                native,
                scratch.collider_position_field.dof_values,
                mat.offsets,
                mat.columns,
                mat.values,
                rr,
                cc,
                vv,
            ],
        )
        grid = scratch.grid
        cells = None if quad._use_geometry_index else pic.domain.geometry_partition._partition_cells
        nodes = getattr(scratch.velocity_field.space_partition, "_space_to_partition", None)
        wp.launch(
            flux_rows,
            dim=capacity,
            inputs=[
                rows,
                self.voxel_size,
                grid.cell_grid.id,
                grid.vertex_grid.id,
                cells,
                nodes,
                quad.point_volume,
                scratch.inv_mass_matrix,
                rr,
                cc,
                vv,
            ],
        )
        packed = copy(scratch)
        packed.collider_matrix = sp.bsr_zeros(capacity, mat.ncol, float)
        sp.bsr_set_from_triplets(packed.collider_matrix, rr, cc, vv, prune_numerical_zeros=True)
        packed.transposed_collider_matrix = sp.bsr_zeros(packed.collider_matrix.ncol, capacity, float)
        packed.collider_friction = rows.mu
        packed.collider_adhesion = rows.adhesion
        packed.collider_velocity = rows.velocity
        packed.collider_normal_field = SimpleNamespace(dof_values=rows.normal)
        packed.impulse_field = SimpleNamespace(dof_values=rows.impulse)
        graph = super()._solve_rheology(packed, None)
        if self.history is not None:
            self.history.zero_()
        native.zero_()
        wp.launch(save_impulses, dim=capacity, inputs=[rows, native, self.history])
        return graph

    def _save_data(self, state_in, scratch, last_step_data, state_out):
        super()._save_data(state_in, scratch, last_step_data, state_out)
        state_out._cell_wall_contacts = self.rows

    def collect_collider_impulses(self, state):
        """Include reactions at wall hits alongside particle contact impulses."""
        rows = getattr(state, "_cell_wall_contacts", None)
        if rows is None:
            return super().collect_collider_impulses(state)
        return -(self.voxel_size**3) * rows.impulse, rows.x, rows.mesh
