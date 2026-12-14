# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Bound relative motion between VBD self-contact detections."""

import numpy as np
import warp as wp

from ...geometry.bvh import compute_bvh_group_roots
from .particle_vbd_kernels import vbd_particle_is_fixed


@wp.func
def _join(roots: wp.array[int], a: int, b: int):
    # Links only descend. Concurrent unions cannot introduce cycles.
    while a != b:
        hi, lo = wp.max(a, b), wp.min(a, b)
        previous = wp.atomic_min(roots, hi, lo)
        if previous == hi:
            break
        a, b = previous, lo


@wp.func
def _root(roots: wp.array[int], i: int) -> int:
    while i != roots[i]:
        i = roots[i]
    return i


@wp.kernel
def _sweeps(
    labels: wp.array[int],
    x: wp.array[wp.vec3],
    d: wp.array[wp.vec3],
    lower: wp.array[wp.vec3],
    upper: wp.array[wp.vec3],
):
    i = wp.tid()
    # Each coordinate of a truncated step lies between zero and its proposed
    # value. Bound all such endpoints, including the untruncated step.
    end = x[i]
    if d:
        end = end + d[i]
    wp.atomic_min(lower, labels[i], wp.min(x[i], end))
    wp.atomic_max(upper, labels[i], wp.max(x[i], end))


# The union needs the old value of atomic_min, which deterministic lowering
# cannot provide. Each component still ends up at its smallest index.
@wp.kernel(module="unique", module_options={"deterministic": wp.DeterministicMode.NOT_GUARANTEED})
def _join_neighbors(
    bvh: wp.uint64,
    lower: wp.array[wp.vec3],
    upper: wp.array[wp.vec3],
    groups: wp.array[int],
    group_roots: wp.array[int],
    margin: float,
    roots: wp.array[int],
    no_rotation: wp.array[int],
):
    a = wp.tid()
    # A local component visits only its own world. Global components
    # handle every cross-group pair, regardless of component order.
    group = groups[a]
    global_group = group_roots.shape[0] - 1
    root = int(-1)
    if group != global_group:
        root = group_roots[group]
    query = wp.bvh_query_aabb(bvh, lower[a] - wp.vec3(margin), upper[a] + wp.vec3(margin), root)
    b = int(0)
    while wp.bvh_query_next(query, b):
        if (b > a and group == groups[b]) or (group == global_group and groups[b] != global_group):
            _join(roots, a, b)
            wp.atomic_max(no_rotation, a, 1)
            wp.atomic_max(no_rotation, b, 1)


@wp.func
def _basis(u: wp.vec3, v: wp.vec3):
    a = wp.normalize(u)
    n = wp.normalize(wp.cross(a, v))
    return wp.matrix_from_cols(a, wp.cross(n, a), n)


@wp.kernel
def _estimate_rotation(
    anchors: wp.array[wp.vec3i],
    x: wp.array[wp.vec3],
    d: wp.array[wp.vec3],
    rotations: wp.array[wp.mat33],
    no_rotation: wp.array[int],
):
    c = wp.tid()
    a, b, e = anchors[c][0], anchors[c][1], anchors[c][2]
    if a < 0 or no_rotation[c]:
        no_rotation[c] = 1
        return
    u, v = x[b] - x[a], x[e] - x[a]
    before = _basis(u, v)
    after = _basis(u + (d[b] - d[a]), v + (d[e] - d[a]))
    rotation = after * wp.transpose(before)
    # Reject degenerate frames and turns over 90 degrees.
    if wp.determinant(rotation) < 0.9999 or wp.trace(rotation) < 1.0:
        no_rotation[c] = 1
    rotations[c] = rotation


@wp.kernel
def _bound_motion(
    labels: wp.array[int],
    roots: wp.array[int],
    x: wp.array[wp.vec3],
    d: wp.array[wp.vec3],
    flags: wp.array[int],
    mass: wp.array[float],
    anchors: wp.array[wp.vec3i],
    rotations: wp.array[wp.mat33],
    vertex_counts: wp.array[int],
    max_step: float,
    lo: wp.array[wp.vec3],
    hi: wp.array[wp.vec3],
    no_rotation: wp.array[int],
):
    i = wp.tid()
    c = labels[i]
    r = _root(roots, c)
    wp.atomic_min(lo, r, d[i])
    wp.atomic_max(hi, r, d[i])
    a = anchors[c][0]
    if a < 0 or vertex_counts[i] > 0 or vbd_particle_is_fixed(flags[i], mass[i]):
        wp.atomic_max(no_rotation, c, 1)
        return

    # A triangle only proposes a rotation. Every vertex must certify it.
    # For a turn <= 90 degrees the minimum stretch of (1-t)I + tR is at
    # least t. Two features outside the query radius therefore stay apart
    # if the residuals move them by less than t * radius / 2 each.
    offset = x[i] - x[a]
    error = (d[i] - d[a]) - (rotations[c] * offset - offset)
    if wp.length(error) > max_step:
        wp.atomic_max(no_rotation, c, 1)


@wp.kernel
def _check_edges(
    labels: wp.array[int],
    edges: wp.array2d[int],
    counts: wp.array[int],
    no_rotation: wp.array[int],
):
    i = wp.tid()
    if counts[i] > 0:
        wp.atomic_max(no_rotation, labels[edges[i, 2]], 1)


@wp.kernel
def _check_rigid_contacts(
    count: wp.array[int],
    corners: wp.array[wp.vec3i],
    normals: wp.array[wp.vec3],
    labels: wp.array[int],
    roots: wp.array[int],
    lo: wp.array[wp.vec3],
    hi: wp.array[wp.vec3],
    no_rotation: wp.array[int],
):
    i = wp.tid()
    if i >= count[0]:
        return
    # Keep the shared shift within the per-axis sweeps and tangent to every
    # rigid contact. Even a small nonzero normal component rules out that
    # axis, so an oblique normal can leave no shared translation.
    for j in range(3):
        p = corners[i][j]
        if p >= 0:
            c = labels[p]
            r = _root(roots, c)
            wp.atomic_max(no_rotation, c, 1)
            n = normals[i]
            limit = wp.vec3()
            for axis in range(3):
                if n[axis] == 0.0:
                    limit[axis] = wp.inf
            wp.atomic_min(lo, r, limit)
            wp.atomic_max(hi, r, -limit)


@wp.kernel
def _subtract(
    labels: wp.array[int],
    roots: wp.array[int],
    lo: wp.array[wp.vec3],
    hi: wp.array[wp.vec3],
    no_rotation: wp.array[int],
    count: wp.array[int],
    capacity: int,
    removed: wp.array[wp.vec3],
    d: wp.array[wp.vec3],
):
    i = wp.tid()
    c = labels[i]
    r = _root(roots, c)
    # Remove only the translation shared by every vertex on each axis.
    # The same shift cancels from every relative separation test. If an
    # isolated turn passed all checks, the entire proposed step is safe.
    common = wp.max(wp.vec3(), lo[r]) + wp.min(wp.vec3(), hi[r])
    if not no_rotation[c]:
        common = d[i]
    if count and count[0] > capacity:
        common = wp.vec3()
    removed[i] = common
    d[i] = d[i] - common


@wp.kernel
def _restore(removed: wp.array[wp.vec3], ref: wp.array[wp.vec3], d: wp.array[wp.vec3], x: wp.array[wp.vec3]):
    i = wp.tid()
    d[i] = d[i] + removed[i]
    x[i] = ref[i] + d[i]


class RelativeTruncation:
    """Use one translation per group of potentially interacting components."""

    def __init__(self, model):
        adjacency = model.soft_mesh_adjacency
        parent = list(range(model.particle_count))

        def root(i):
            while i != parent[i]:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for indices, arity in (
            (adjacency.indices, 3),
            (adjacency.edge_indices, 4),
            (adjacency.tet_indices, 4),
            (adjacency.spring_indices, 2),
        ):
            if indices is not None:
                for element in indices.reshape(-1, arity):
                    members = [int(p) for p in element if p >= 0]
                    if members:
                        first = root(members[0])
                        for p in members[1:]:
                            parent[root(p)] = first
        roots, labels = np.unique([root(i) for i in range(len(parent))], return_inverse=True)

        count = len(roots)
        anchors = np.full((count, 3), -1, dtype=np.int32)
        if adjacency.indices is not None:
            triangles = adjacency.indices.reshape(-1, 3)
            components, first = np.unique(labels[triangles[:, 0]], return_index=True)
            anchors[components] = triangles[first]
        self.model = model
        device = model.device
        self.labels = wp.array(labels, dtype=int, device=device)
        self.anchors = wp.array(anchors, dtype=wp.vec3i, device=device)
        self.rotations = wp.zeros(count, dtype=wp.mat33, device=device)
        self.no_rotation = wp.empty(count, dtype=int, device=device)
        self.lo = wp.empty(count, dtype=wp.vec3, device=device)
        self.hi = wp.empty_like(self.lo)
        self.removed = wp.empty_like(model.particle_q)
        self.identity = wp.array(np.arange(count, dtype=np.int32), device=device)
        self.roots = wp.clone(self.identity)
        if count > 1:
            # A spring can connect different worlds. Treat the whole
            # component as global if any member differs from its root.
            worlds = model.particle_world.numpy()
            groups = worlds[roots]
            groups[labels[worlds != groups[labels]]] = model.world_count
            groups[groups < 0] = model.world_count
            self.groups = wp.array(groups, dtype=int, device=device)
            self.lower = wp.empty_like(self.lo)
            self.upper = wp.empty_like(self.hi)
            self._update_bounds(model.particle_q)
            self.bvh = wp.Bvh(self.lower, self.upper, groups=self.groups)
            self.group_roots = wp.empty(model.world_count + 1, dtype=int, device=device)
            self._update_group_roots()

    def _update_bounds(self, x, d=None):
        self.lower.fill_(wp.vec3(wp.inf))
        self.upper.fill_(wp.vec3(-wp.inf))
        wp.launch(_sweeps, x.size, inputs=[self.labels, x, d, self.lower, self.upper], device=self.model.device)

    def _update_group_roots(self):
        wp.launch(
            compute_bvh_group_roots,
            self.group_roots.size,
            inputs=[self.bvh.id, self.group_roots],
            device=self.model.device,
        )

    def rebuild(self, x):
        """Restore the component hierarchy after large changes in position."""
        if self.roots.size > 1:
            self._update_bounds(x)
            self.bvh.rebuild()
            self._update_group_roots()

    def subtract(self, x, d, contacts, info, radius, max_step):
        m = self.model
        n = self.roots.size
        self.no_rotation.zero_()
        if n > 1:
            self.roots.assign(self.identity)
            self._update_bounds(x, d)
            self.bvh.refit()
            wp.launch(
                _join_neighbors,
                n,
                inputs=[
                    self.bvh.id,
                    self.lower,
                    self.upper,
                    self.groups,
                    self.group_roots,
                    radius,
                    self.roots,
                    self.no_rotation,
                ],
                device=m.device,
            )

        self.lo.fill_(wp.vec3(wp.inf))
        self.hi.fill_(wp.vec3(-wp.inf))
        wp.launch(_estimate_rotation, n, inputs=[self.anchors, x, d, self.rotations, self.no_rotation], device=m.device)
        wp.launch(
            _bound_motion,
            d.size,
            inputs=[
                self.labels,
                self.roots,
                x,
                d,
                m.particle_flags,
                m.particle_mass,
                self.anchors,
                self.rotations,
                info.vertex_colliding_triangles_count,
                max_step,
                self.lo,
                self.hi,
                self.no_rotation,
            ],
            device=m.device,
        )
        if m.edge_count:
            wp.launch(
                _check_edges,
                m.edge_count,
                inputs=[self.labels, m.edge_indices, info.edge_colliding_edges_count, self.no_rotation],
                device=m.device,
            )
        count = contacts.soft_contact_count if contacts is not None else None
        capacity = contacts.soft_contact_max if contacts is not None else 0
        if capacity:
            wp.launch(
                _check_rigid_contacts,
                capacity,
                inputs=[
                    count,
                    contacts.soft_contact_indices,
                    contacts.soft_contact_normal,
                    self.labels,
                    self.roots,
                    self.lo,
                    self.hi,
                    self.no_rotation,
                ],
                device=m.device,
            )
        wp.launch(
            _subtract,
            d.size,
            inputs=[self.labels, self.roots, self.lo, self.hi, self.no_rotation, count, capacity, self.removed, d],
            device=m.device,
        )

    def restore(self, ref, d, x):
        wp.launch(_restore, d.size, inputs=[self.removed, ref, d, x], device=self.model.device)
