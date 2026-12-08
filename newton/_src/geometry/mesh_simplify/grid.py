# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Hashed uniform grid over the triangles of a changing mesh, for single-threaded Warp kernels.

Each triangle is registered in the cells its plane passes through within its bounding box: columns
along the two in-plane axes of its dominant normal axis, a few cells deep each. The total number of
registrations therefore scales with surface area rather than bounding-box volume.
"""

import numpy as np
import warp as wp

from .predicates import dist_sq_point_tri, tris_intersect

_HASH_MUL = wp.constant(wp.uint64(0x9E3779B97F4A7C15))
_CELL_OFFSET = wp.constant(1 << 20)
_TINY = wp.constant(wp.float64(1.0e-300))

GRID_INSERT = wp.constant(1)
GRID_REMOVE = wp.constant(2)
GRID_QUERY = wp.constant(0)


@wp.struct
class TriangleGrid:
    keys: wp.array[wp.uint64]
    head: wp.array[wp.int32]
    entry_tri: wp.array[wp.int32]
    entry_next: wp.array[wp.int32]
    origin: wp.vec3d
    h: wp.float64
    bits: wp.int32
    # used[0]: pool entries ever used, used[1]: cells used, used[2]: head of the free-entry list,
    # used[3]: live registrations
    used: wp.array[wp.int32]


@wp.func
def _cell_key(ci: int, cj: int, ck: int):
    # offset coordinates are >= 1, so 0 marks an empty slot
    return (
        (wp.uint64(ci + _CELL_OFFSET) << wp.uint64(42))
        | (wp.uint64(cj + _CELL_OFFSET) << wp.uint64(21))
        | wp.uint64(ck + _CELL_OFFSET)
    )


@wp.func
def _cell_coord(g: TriangleGrid, x: wp.float64, axis: int):
    c = wp.int32(wp.floor((x - g.origin[axis]) / g.h))
    return wp.clamp(c, -_CELL_OFFSET + 1, _CELL_OFFSET - 1)


@wp.func
def _cell_slot(g: TriangleGrid, key: wp.uint64, insert: bool):
    mask = (wp.uint64(1) << wp.uint64(g.bits)) - wp.uint64(1)
    slot = wp.int32(((key * _HASH_MUL) >> wp.uint64(64 - g.bits)) & mask)
    while True:
        k = g.keys[slot]
        if k == key:
            return slot
        if k == wp.uint64(0):
            if insert:
                g.keys[slot] = key
                g.head[slot] = -1
                g.used[1] = g.used[1] + 1
                return slot
            return -1
        slot = wp.int32((wp.uint64(slot) + wp.uint64(1)) & mask)
    return -1


@wp.func
def grid_visit(
    g: TriangleGrid,
    mode: int,
    t_self: int,
    idx: wp.vec3i,
    p0: wp.vec3d,
    p1: wp.vec3d,
    p2: wp.vec3d,
    pos: wp.array[wp.vec3d],
    tri: wp.array[wp.vec3i],
    tri_alive: wp.array[wp.int32],
    skip: wp.array[wp.int32],
    skip_stamp: int,
    tested: wp.array[wp.int32],
    test_stamp: int,
):
    """Visit the cells of triangle t_self with vertex indices idx and positions p0..p2.

    GRID_INSERT registers it, GRID_REMOVE unregisters it (pass the geometry it was inserted with),
    GRID_QUERY tests it against the registered triangles (current geometry from pos and tri),
    skipping dead ones, those with skip[t] == skip_stamp, and those already tested[t] == test_stamp.
    Returns (intersection found, cells visited).
    """
    nrm = wp.cross(p1 - p0, p2 - p0)
    ax = int(0)
    if wp.abs(nrm[1]) > wp.abs(nrm[ax]):
        ax = 1
    if wp.abs(nrm[2]) > wp.abs(nrm[ax]):
        ax = 2
    ai = (ax + 1) % 3
    aj = (ax + 2) % 3
    lo = wp.min(wp.min(p0, p1), p2)
    hi = wp.max(wp.max(p0, p1), p2)
    pd = wp.dot(nrm, p0)
    visited = int(0)
    for ci in range(_cell_coord(g, lo[ai], ai), _cell_coord(g, hi[ai], ai) + 1):
        x0 = wp.max(g.origin[ai] + wp.float64(ci) * g.h, lo[ai])
        x1 = wp.min(g.origin[ai] + wp.float64(ci + 1) * g.h, hi[ai])
        for cj in range(_cell_coord(g, lo[aj], aj), _cell_coord(g, hi[aj], aj) + 1):
            y0 = wp.max(g.origin[aj] + wp.float64(cj) * g.h, lo[aj])
            y1 = wp.min(g.origin[aj] + wp.float64(cj + 1) * g.h, hi[aj])
            z0 = lo[ax]
            z1 = hi[ax]
            if wp.abs(nrm[ax]) > _TINY:
                inv = wp.float64(1.0) / nrm[ax]
                za = (pd - nrm[ai] * x0 - nrm[aj] * y0) * inv
                zb = (pd - nrm[ai] * x1 - nrm[aj] * y0) * inv
                zc = (pd - nrm[ai] * x0 - nrm[aj] * y1) * inv
                zd = (pd - nrm[ai] * x1 - nrm[aj] * y1) * inv
                z0 = wp.max(wp.min(wp.min(za, zb), wp.min(zc, zd)), lo[ax])
                z1 = wp.min(wp.max(wp.max(za, zb), wp.max(zc, zd)), hi[ax])
            for ck in range(_cell_coord(g, z0, ax), _cell_coord(g, z1, ax) + 1):
                visited += 1
                c3 = wp.vec3i()
                c3[ai] = ci
                c3[aj] = cj
                c3[ax] = ck
                key = _cell_key(c3[0], c3[1], c3[2])
                if mode == GRID_INSERT:
                    slot = _cell_slot(g, key, True)
                    e = g.used[2]
                    if e >= 0:
                        g.used[2] = g.entry_next[e]
                    else:
                        e = g.used[0]
                        g.used[0] = e + 1
                    g.used[3] = g.used[3] + 1
                    g.entry_tri[e] = t_self
                    g.entry_next[e] = g.head[slot]
                    g.head[slot] = e
                elif mode == GRID_REMOVE:
                    slot = _cell_slot(g, key, False)
                    if slot >= 0:
                        prev = int(-1)
                        e = g.head[slot]
                        while e >= 0:
                            nxt = g.entry_next[e]
                            if g.entry_tri[e] == t_self:
                                if prev < 0:
                                    g.head[slot] = nxt
                                else:
                                    g.entry_next[prev] = nxt
                                g.entry_next[e] = g.used[2]
                                g.used[2] = e
                                g.used[3] = g.used[3] - 1
                            else:
                                prev = e
                            e = nxt
                else:
                    slot = _cell_slot(g, key, False)
                    if slot >= 0:
                        e = g.head[slot]
                        while e >= 0:
                            t = g.entry_tri[e]
                            e = g.entry_next[e]
                            if tri_alive[t] == 0 or skip[t] == skip_stamp or tested[t] == test_stamp:
                                continue
                            tested[t] = test_stamp
                            o = tri[t]
                            q0 = pos[o[0]]
                            q1 = pos[o[1]]
                            q2 = pos[o[2]]
                            qlo = wp.min(wp.min(q0, q1), q2)
                            qhi = wp.max(wp.max(q0, q1), q2)
                            if (
                                qlo[0] > hi[0]
                                or qlo[1] > hi[1]
                                or qlo[2] > hi[2]
                                or qhi[0] < lo[0]
                                or qhi[1] < lo[1]
                                or qhi[2] < lo[2]
                            ):
                                continue
                            if tris_intersect(idx, p0, p1, p2, o, q0, q1, q2):
                                return True, visited
    return False, visited


@wp.func
def grid_any_closer(
    g: TriangleGrid,
    p: wp.vec3d,
    r_sq: wp.float64,
    pos: wp.array[wp.vec3d],
    tri: wp.array[wp.vec3i],
    tri_alive: wp.array[wp.int32],
    skip: wp.array[wp.int32],
    skip_stamp: int,
    tested: wp.array[wp.int32],
    test_stamp: int,
):
    """Some registered alive triangle, other than those with skip[t] == skip_stamp, is closer than
    sqrt(r_sq) to p (current geometry from pos and tri)."""
    r = wp.sqrt(r_sq)
    for ci in range(_cell_coord(g, p[0] - r, 0), _cell_coord(g, p[0] + r, 0) + 1):
        for cj in range(_cell_coord(g, p[1] - r, 1), _cell_coord(g, p[1] + r, 1) + 1):
            for ck in range(_cell_coord(g, p[2] - r, 2), _cell_coord(g, p[2] + r, 2) + 1):
                slot = _cell_slot(g, _cell_key(ci, cj, ck), False)
                if slot < 0:
                    continue
                e = g.head[slot]
                while e >= 0:
                    t = g.entry_tri[e]
                    e = g.entry_next[e]
                    if tri_alive[t] == 0 or skip[t] == skip_stamp or tested[t] == test_stamp:
                        continue
                    tested[t] = test_stamp
                    o = tri[t]
                    if dist_sq_point_tri(p, pos[o[0]], pos[o[1]], pos[o[2]]) < r_sq:
                        return True
    return False


@wp.func
def grid_cover(
    g: TriangleGrid,
    a: wp.vec3d,
    b: wp.vec3d,
    c: wp.vec3d,
    r_sq: wp.float64,
    pos: wp.array[wp.vec3d],
    tri: wp.array[wp.vec3i],
    tri_alive: wp.array[wp.int32],
    tested: wp.array[wp.int32],
    test_stamp: int,
):
    """Some registered alive triangle with a, b, and c all within sqrt(r_sq) of it, or -1."""
    r = wp.sqrt(r_sq)
    lo = wp.min(wp.min(a, b), c)
    hi = wp.max(wp.max(a, b), c)
    for ci in range(_cell_coord(g, lo[0] - r, 0), _cell_coord(g, hi[0] + r, 0) + 1):
        for cj in range(_cell_coord(g, lo[1] - r, 1), _cell_coord(g, hi[1] + r, 1) + 1):
            for ck in range(_cell_coord(g, lo[2] - r, 2), _cell_coord(g, hi[2] + r, 2) + 1):
                slot = _cell_slot(g, _cell_key(ci, cj, ck), False)
                if slot < 0:
                    continue
                e = g.head[slot]
                while e >= 0:
                    t = g.entry_tri[e]
                    e = g.entry_next[e]
                    if tri_alive[t] == 0 or tested[t] == test_stamp:
                        continue
                    tested[t] = test_stamp
                    o = tri[t]
                    q0 = pos[o[0]]
                    q1 = pos[o[1]]
                    q2 = pos[o[2]]
                    if (
                        dist_sq_point_tri(a, q0, q1, q2) <= r_sq
                        and dist_sq_point_tri(b, q0, q1, q2) <= r_sq
                        and dist_sq_point_tri(c, q0, q1, q2) <= r_sq
                    ):
                        return t
    return -1


@wp.func
def grid_closest(
    g: TriangleGrid,
    p: wp.vec3d,
    r_sq: wp.float64,
    pos: wp.array[wp.vec3d],
    tri: wp.array[wp.vec3i],
    tri_alive: wp.array[wp.int32],
    tested: wp.array[wp.int32],
    test_stamp: int,
):
    """The registered alive triangle closest to p within sqrt(r_sq): (triangle or -1, squared distance)."""
    r = wp.sqrt(r_sq)
    best = r_sq
    best_t = int(-1)
    for ci in range(_cell_coord(g, p[0] - r, 0), _cell_coord(g, p[0] + r, 0) + 1):
        for cj in range(_cell_coord(g, p[1] - r, 1), _cell_coord(g, p[1] + r, 1) + 1):
            for ck in range(_cell_coord(g, p[2] - r, 2), _cell_coord(g, p[2] + r, 2) + 1):
                slot = _cell_slot(g, _cell_key(ci, cj, ck), False)
                if slot < 0:
                    continue
                e = g.head[slot]
                while e >= 0:
                    t = g.entry_tri[e]
                    e = g.entry_next[e]
                    if tri_alive[t] == 0 or tested[t] == test_stamp:
                        continue
                    tested[t] = test_stamp
                    o = tri[t]
                    dist = dist_sq_point_tri(p, pos[o[0]], pos[o[1]], pos[o[2]])
                    if dist <= best:
                        best = dist
                        best_t = t
    return best_t, best


@wp.func
def grid_has_room(g: TriangleGrid, registrations: int):
    """The pool and the hash table can take another ``registrations`` cell entries."""
    return g.used[3] + registrations <= g.entry_tri.shape[0] and 2 * (g.used[1] + registrations) <= g.keys.shape[0]


@wp.kernel(enable_backward=False)
def _grid_fill_kernel(g: TriangleGrid, pos: wp.array[wp.vec3d], tri: wp.array[wp.vec3i], tri_alive: wp.array[wp.int32]):
    for t in range(tri.shape[0]):
        if tri_alive[t] != 0:
            idx = tri[t]
            grid_visit(
                g,
                GRID_INSERT,
                t,
                idx,
                pos[idx[0]],
                pos[idx[1]],
                pos[idx[2]],
                pos,
                tri,
                tri_alive,
                tri_alive,
                -1,
                tri_alive,
                -1,
            )


def grid_create(
    pos: wp.array,
    tri: wp.array,
    tri_alive: wp.array,
    origin: np.ndarray,
    cell_size: float,
    slack: int = 4,
    extent: float = 0.0,
) -> TriangleGrid:
    """Build a grid of all alive triangles, with room for ``slack`` times as many registrations.

    The cell size is enlarged where needed so that the alive triangles and points up to ``extent``
    beyond ``origin`` keep their cell indices within the key range, which _cell_coord clamps to.
    """
    p = pos.numpy()
    t = tri.numpy()[tri_alive.numpy() != 0]
    corners = p[t]
    o = np.asarray(origin, dtype=np.float64)
    reach = max(float(extent), float(np.abs(corners - o).max()) if len(t) else 0.0)
    cell_size = max(float(cell_size), reach / (1 << 19))
    nrm = np.abs(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]))
    # cells per axis of each bounding box, computed as in _cell_coord
    span = np.floor((corners.max(axis=1) - o) / cell_size) - np.floor((corners.min(axis=1) - o) / cell_size) + 1.0
    ax = np.argmax(nrm, axis=1)
    rows = np.arange(len(t))
    # grid_visit registers columns over the two in-plane axes. Across one column the plane rises by
    # at most two cells (ax is the dominant normal axis), so at most four cells deep; faces with a
    # zero normal (collinear corners) fill their whole box.
    depth = np.where(nrm[rows, ax] > 1.0e-300, np.minimum(span[rows, ax], 4.0), span[rows, ax])
    need = int(np.sum(span[rows, (ax + 1) % 3] * span[rows, (ax + 2) % 3] * depth)) + 1024
    bits = max(12, int(np.ceil(np.log2(slack * need))))
    g = TriangleGrid()
    g.keys = wp.zeros(1 << bits, dtype=wp.uint64, device=pos.device)
    g.head = wp.full(1 << bits, -1, dtype=wp.int32, device=pos.device)
    g.entry_tri = wp.zeros(slack * need, dtype=wp.int32, device=pos.device)
    g.entry_next = wp.zeros(slack * need, dtype=wp.int32, device=pos.device)
    g.origin = wp.vec3d(*origin)
    g.h = float(cell_size)
    g.bits = bits
    g.used = wp.array([0, 0, -1, 0], dtype=wp.int32, device=pos.device)
    wp.launch(_grid_fill_kernel, dim=1, inputs=[g, pos, tri, tri_alive], device=pos.device)
    return g
