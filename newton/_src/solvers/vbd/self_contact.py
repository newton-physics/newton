# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Fixed-order self-contact assembly for VBD."""

from __future__ import annotations

from typing import Any

import warp as wp

from ...geometry.tri_mesh_collision import (
    TriMeshCollisionInfo,
    get_edge_colliding_edges_count,
    get_vertex_colliding_triangles_count,
)
from ...utils.mesh import (
    MeshAdjacencyData,
    get_vertex_adjacent_edge_id_order,
    get_vertex_adjacent_face_id_order,
    get_vertex_num_adjacent_edges,
    get_vertex_num_adjacent_faces,
)
from .particle_vbd_kernels import (
    evaluate_edge_edge_contact_2_vertices,
    evaluate_vertex_triangle_collision_force_hessian_4_vertices,
)

wp.set_module_options({"enable_backward": False})

_LANES = 8


@wp.struct
class _ContactIndex:
    edge_targets: wp.array[int]
    triangle_targets: wp.array[int]
    sources: wp.array[int]
    first: wp.array[int]
    end: wp.array[int]


@wp.func
def _sort_row(pairs: wp.array[int], targets: wp.array[int], start: int, count: int):
    # One writer per short row. Keep the detector's storage in its original
    # order so other consumers can reuse it.
    for j in range(count):
        target = pairs[2 * (start + j) + 1]
        slot = start + j
        while slot > start and targets[slot - 1] > target:
            targets[slot] = targets[slot - 1]
            slot -= 1
        targets[slot] = target


@wp.kernel
def _index_candidates(info: TriMeshCollisionInfo, index: _ContactIndex, keys: wp.array[wp.int64]):
    i = wp.tid()
    if i < info.edge_colliding_edges_buffer_sizes.shape[0]:
        _sort_row(
            info.edge_colliding_edges,
            index.edge_targets,
            info.edge_colliding_edges_offsets[i],
            get_edge_colliding_edges_count(info, i),
        )
    if i < info.vertex_colliding_triangles_buffer_sizes.shape[0]:
        start = info.vertex_colliding_triangles_offsets[i]
        count = get_vertex_colliding_triangles_count(info, i)
        _sort_row(info.vertex_colliding_triangles, index.triangle_targets, start, count)
        # Transpose exactly the stored forward rows. A separately bounded
        # triangle list can drop different pairs when either buffer fills.
        for j in range(count):
            slot = start + j
            face = index.triangle_targets[slot]
            if face >= 0:
                keys[slot] = (wp.int64(face) << wp.int64(32)) | wp.int64(i)
                index.sources[slot] = i


@wp.kernel
def _triangle_ranges(keys: wp.array[wp.int64], count: int, index: _ContactIndex):
    i = wp.tid()
    face = wp.int32(keys[i] >> wp.int64(32))
    if face < 0:
        return
    if i == 0 or (keys[i - 1] >> wp.int64(32)) != wp.int64(face):
        index.first[face] = i
    if i + 1 == count or (keys[i + 1] >> wp.int64(32)) != wp.int64(face):
        index.end[face] = i + 1


@wp.func
def _compensated_add(total: Any, term: Any, error: Any):
    """Retain the TwoSum residual for one local force or Hessian sum."""
    updated = total + term
    recovered = updated - total
    return updated, error + ((total - (updated - recovered)) + (term - recovered))


@wp.kernel
def _gather_self_contacts(
    dt: float,
    particles: wp.array[int],
    pos_prev: wp.array[wp.vec3],
    pos: wp.array[wp.vec3],
    adjacency: MeshAdjacencyData,
    tri_indices: wp.array2d[int],
    edge_indices: wp.array2d[int],
    collision_info: TriMeshCollisionInfo,
    collision_radius: float,
    soft_contact_ke: float,
    soft_contact_kd: float,
    friction_mu: float,
    friction_epsilon: float,
    edge_edge_parallel_epsilon: float,
    index: _ContactIndex,
    forces: wp.array[wp.vec3],
    hessians: wp.array[wp.mat33],
):
    i = wp.tid()
    particle = particles[i // _LANES]
    lane = i % _LANES
    force = wp.vec3()
    hessian = wp.mat33()
    force_error = wp.vec3()
    hessian_error = wp.mat33()
    # Each directed edge pair contributes only to the two endpoints of
    # its source edge. Bending stencils also list opposite vertices.
    if edge_indices.shape[0] > 0:
        for e in range(get_vertex_num_adjacent_edges(adjacency, particle)):
            edge_id, endpoint = get_vertex_adjacent_edge_id_order(adjacency, particle, e)
            if endpoint == 2 or endpoint == 3:
                for j in range(lane, get_edge_colliding_edges_count(collision_info, edge_id), _LANES):
                    target = index.edge_targets[collision_info.edge_colliding_edges_offsets[edge_id] + j]
                    if target >= 0:
                        ok, f0, f1, h0, h1 = evaluate_edge_edge_contact_2_vertices(
                            edge_id,
                            target,
                            pos,
                            pos_prev,
                            edge_indices,
                            collision_radius,
                            soft_contact_ke,
                            soft_contact_kd,
                            friction_mu,
                            friction_epsilon,
                            dt,
                            edge_edge_parallel_epsilon,
                        )
                        if ok:
                            if endpoint == 2:
                                force, force_error = _compensated_add(force, f0, force_error)
                                hessian, hessian_error = _compensated_add(hessian, h0, hessian_error)
                            else:
                                force, force_error = _compensated_add(force, f1, force_error)
                                hessian, hessian_error = _compensated_add(hessian, h1, hessian_error)
    if tri_indices.shape[0] > 0:
        for j in range(lane, get_vertex_colliding_triangles_count(collision_info, particle), _LANES):
            triangle = index.triangle_targets[collision_info.vertex_colliding_triangles_offsets[particle] + j]
            if triangle >= 0:
                valid, _fa, _fb, _fc, fv, _ha, _hb, _hc, hv = (
                    evaluate_vertex_triangle_collision_force_hessian_4_vertices(
                        particle,
                        triangle,
                        pos,
                        pos_prev,
                        tri_indices,
                        collision_radius,
                        soft_contact_ke,
                        soft_contact_kd,
                        friction_mu,
                        friction_epsilon,
                        dt,
                    )
                )
                if valid:
                    force, force_error = _compensated_add(force, fv, force_error)
                    hessian, hessian_error = _compensated_add(hessian, hv, hessian_error)
        # Gather the other three contributions of each vertex-face pair.
        for r in range(get_vertex_num_adjacent_faces(adjacency, particle)):
            face, corner = get_vertex_adjacent_face_id_order(adjacency, particle, r)
            for slot in range(index.first[face] + lane, index.end[face], _LANES):
                vertex = index.sources[slot]
                valid2, f_a, f_b, f_c, _f_v, h_a, h_b, h_c, _h_v = (
                    evaluate_vertex_triangle_collision_force_hessian_4_vertices(
                        vertex,
                        face,
                        pos,
                        pos_prev,
                        tri_indices,
                        collision_radius,
                        soft_contact_ke,
                        soft_contact_kd,
                        friction_mu,
                        friction_epsilon,
                        dt,
                    )
                )
                if valid2:
                    if corner == 0:
                        force, force_error = _compensated_add(force, f_a, force_error)
                        hessian, hessian_error = _compensated_add(hessian, h_a, hessian_error)
                    elif corner == 1:
                        force, force_error = _compensated_add(force, f_b, force_error)
                        hessian, hessian_error = _compensated_add(hessian, h_b, hessian_error)
                    else:
                        force, force_error = _compensated_add(force, f_c, force_error)
                        hessian, hessian_error = _compensated_add(hessian, h_c, hessian_error)
    forces[i] = force + force_error
    hessians[i] = hessian + hessian_error


@wp.kernel
def _combine_self_contacts(
    particles: wp.array[int],
    partial_forces: wp.array[wp.vec3],
    partial_hessians: wp.array[wp.mat33],
    forces: wp.array[wp.vec3],
    hessians: wp.array[wp.mat33],
):
    i = wp.tid()
    particle = particles[i]
    force = wp.vec3()
    hessian = wp.mat33()
    force_error = wp.vec3()
    hessian_error = wp.mat33()
    for lane in range(_LANES):
        j = i * _LANES + lane
        force, force_error = _compensated_add(force, partial_forces[j], force_error)
        hessian, hessian_error = _compensated_add(hessian, partial_hessians[j], hessian_error)
    forces[particle] = forces[particle] + (force + force_error)
    hessians[particle] = hessians[particle] + (hessian + hessian_error)


class SelfContactGather:
    """Reuse a reverse index over solver iterations and scratch across colors."""

    def __init__(self, model, info: TriMeshCollisionInfo):
        self.device = model.device
        self.info = info
        self.primitive_count = max(model.particle_count, model.edge_count)
        self.capacity = info.vertex_colliding_triangles.size // 2
        self.keys = wp.empty(2 * self.capacity, dtype=wp.int64, device=self.device)
        self.index = _ContactIndex()
        self.index.triangle_targets = wp.empty(self.capacity, dtype=int, device=self.device)
        self.index.edge_targets = wp.empty(info.edge_colliding_edges.size // 2, dtype=int, device=self.device)
        self.index.sources = wp.zeros(2 * self.capacity, dtype=int, device=self.device)
        self.index.first = wp.zeros(model.tri_count, dtype=int, device=self.device)
        self.index.end = wp.zeros(model.tri_count, dtype=int, device=self.device)
        size = max((group.size for group in model.particle_color_groups), default=0) * _LANES
        self.forces = wp.empty(size, dtype=wp.vec3, device=self.device)
        self.hessians = wp.empty(size, dtype=wp.mat33, device=self.device)

    def refresh(self):
        """Rebuild once per collision update, including intra-step detection."""
        self.keys.fill_(-1)
        self.index.first.zero_()
        self.index.end.zero_()
        wp.launch(
            _index_candidates, dim=self.primitive_count, inputs=[self.info, self.index, self.keys], device=self.device
        )
        wp.utils.radix_sort_pairs(self.keys, self.index.sources, self.capacity)
        wp.launch(
            _triangle_ranges, dim=self.capacity, inputs=[self.keys, self.capacity, self.index], device=self.device
        )

    def accumulate(
        self,
        particles: wp.array[int],
        dt: float,
        pos_prev: wp.array[wp.vec3],
        pos: wp.array[wp.vec3],
        adjacency: MeshAdjacencyData,
        contact_inputs: list,
        outputs: list,
    ):
        """Assign each particle a fixed set of lanes and a single final writer."""
        wp.launch(
            _gather_self_contacts,
            dim=particles.size * _LANES,
            inputs=[dt, particles, pos_prev, pos, adjacency, *contact_inputs, self.index],
            outputs=[self.forces, self.hessians],
            device=self.device,
        )
        wp.launch(
            _combine_self_contacts,
            dim=particles.size,
            inputs=[particles, self.forces, self.hessians],
            outputs=outputs,
            device=self.device,
        )
