# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Greedy edge-collapse loop and host driver for distance-bounded simplification.

Every candidate collapse is validated before it is executed:

* topology: the link condition and a minimum valence keep manifold surfaces manifold, closed ones
  closed, and the genus unchanged; boundary and non-manifold vertices never move;
* geometry: no surviving face flips or degenerates;
* distance, simplified to original: every new face is bisected until the distance to the original
  surface (BVH query) is proved to stay within ``max_distance`` on each piece, by a Lipschitz
  bound, by convexity against one original face, or against two adjacent faces on either side of
  their crease; for bounding meshes the queried points must lie on the correct side as well;
* distance, original to simplified: the original triangles, split into leaves where needed, are
  attached to current faces; every leaf is covered by one new face, which by convexity bounds the
  distance on all of it, and for bounding meshes lies behind (outer) or in front of (inner) it; a
  leaf that straddles a crease of the new fan is split there into two leaves;
* self-intersection: new faces may not intersect other faces (hashed grid of the current faces);
* bounding meshes: the new vertex lies in front of (outer) or behind (inner) the planes of all faces
  around the collapsed edge (Gaschler et al., Eq. 1). The removed and the added faces then bound a
  union of tetrahedra on that side of the old surface, so the winding number of every point can
  only grow (outer) or shrink (inner): the enclosed volume contains (is contained in) the input's.
  Zero-thickness parts of the input, such as fins, enclose no volume and are kept within
  ``max_distance`` only. The side checks of the distance proofs above add a local safety margin.

Below pieces of max_distance / 8 the distance must hold by the Lipschitz bound alone, or the
collapse is rejected; the side of bounding meshes is then checked at corners, and the leaf is
attached to every face nearest to one of its corners. When the leaf pool reaches its cap, the leaves
are rebuilt from the original triangles against the current mesh. New vertices are
rounded to the float32 output before they are checked, and unmoved vertices are returned bit-exact.

The loop runs in single-threaded Warp CPU kernels; the host only rebuilds the grid and reseeds the
heap between passes.
"""

import logging
import time
from typing import Literal

import numpy as np
import warp as wp

from . import preprocess
from .grid import (
    GRID_INSERT,
    GRID_QUERY,
    GRID_REMOVE,
    TriangleGrid,
    grid_any_closer,
    grid_closest,
    grid_cover,
    grid_create,
    grid_has_room,
    grid_visit,
)
from .heap import EdgeHeap, heap_create, heap_pop, heap_push
from .placement import feasible, place, quadric_eval
from .predicates import dist_sq_point_tri, tris_intersect

logger = logging.getLogger(__name__)

BoundMode = Literal["none", "outer", "inner"]
_BOUND_SIGN = {"none": 0, "outer": 1, "inner": -1}

_TINY = wp.constant(wp.float64(1.0e-300))
_MAX_RING = wp.constant(256)
_MAX_PLANES = wp.constant(64)
_MAX_STACK = wp.constant(128)
# proofs stop at this fraction of max_dist (squared); smaller pieces need the Lipschitz bound
_FLOOR_SQ = wp.constant(wp.float64(0.125 * 0.125))

# slots of _Data.state
_ST_STAMP = wp.constant(0)
_ST_COLLAPSES = wp.constant(1)
_ST_STATUS = wp.constant(2)
_ST_REBUILD_AT = wp.constant(3)
_ST_NEEDED = wp.constant(4)
_ST_LEAVES = wp.constant(5)
_ST_FACE_X = wp.constant(6)
_ST_LEAVES_FULL = wp.constant(7)
_STATE_SIZE = 8

_STATUS_DONE = wp.constant(0)
_STATUS_REBUILD_GRID = wp.constant(1)
_STATUS_GROW_LEAVES = wp.constant(2)


@wp.struct
class _Data:
    # current mesh
    pos: wp.array[wp.vec3d]
    tri: wp.array[wp.vec3i]
    tri_alive: wp.array[wp.int32]
    vert_alive: wp.array[wp.int32]
    locked: wp.array[wp.int32]
    # signed distance of each vertex to the original surface (see _signed_dist)
    vert_dist: wp.array[wp.float64]
    # an original face within vert_dist of each vertex
    vert_face: wp.array[wp.int32]
    version: wp.array[wp.int32]
    dirty: wp.array[wp.int32]
    quad_a: wp.array[wp.mat33d]
    quad_b: wp.array[wp.vec3d]
    quad_c: wp.array[wp.float64]
    # vertex -> corner linked lists (corner c belongs to triangle c // 3)
    vert_head: wp.array[wp.int32]
    corner_next: wp.array[wp.int32]
    # original surface: BVH, and leaves (pieces of the original triangles) attached to the current
    # triangle that covers them; pool slots below state[_ST_LEAVES] are used, dead ones have face -1
    orig_mesh: wp.uint64
    orig_pos: wp.array[wp.vec3d]
    orig_tri: wp.array[wp.vec3i]
    leaf_a: wp.array[wp.vec3d]
    leaf_b: wp.array[wp.vec3d]
    leaf_c: wp.array[wp.vec3d]
    leaf_face: wp.array[wp.int32]
    leaf_next: wp.array[wp.int32]
    attach_head: wp.array[wp.int32]
    grid: TriangleGrid
    heap: EdgeHeap
    # scratch
    tri_mark: wp.array[wp.int32]
    tri_tested: wp.array[wp.int32]
    vert_mark: wp.array[wp.int32]
    ring: wp.array[wp.int32]
    plane_n: wp.array[wp.vec3d]
    plane_d: wp.array[wp.float64]
    pts: wp.array[wp.int32]
    stack: wp.array[wp.vec3d]
    stack_face: wp.array[wp.vec3i]
    leaf_stack: wp.array[wp.vec3d]
    fan: wp.array[wp.vec3d]
    state: wp.array[wp.int32]
    # float32 output position of each vertex; out[nv] holds that of the last evaluated collapse
    out: wp.array[wp.vec3]
    # parameters; positions are relative to center
    center: wp.vec3d
    max_dist: wp.float64
    tol: wp.float64
    tol_surface: wp.float64
    bound: wp.int32


# ---------------------------------------------------------------------------
# connectivity


@wp.func
def _next_stamp(d: _Data):
    s = d.state[_ST_STAMP] + 1
    d.state[_ST_STAMP] = s
    return s


@wp.func
def _contains(idx: wp.vec3i, v: int):
    return idx[0] == v or idx[1] == v or idx[2] == v


@wp.func
def _degenerate(idx: wp.vec3i):
    return idx[0] == idx[1] or idx[1] == idx[2] or idx[2] == idx[0]


@wp.func
def _valence(d: _Data, v: int):
    count = int(0)
    c = d.vert_head[v]
    while c >= 0:
        if d.tri_alive[c // 3] != 0:
            count += 1
        c = d.corner_next[c]
    return count


@wp.func
def _subst(d: _Data, t: int, a: int, b: int, keep: int, x: wp.vec3d):
    """Indices and positions of triangle t after collapsing (a, b) into keep at x."""
    idx = d.tri[t]
    p0 = d.pos[idx[0]]
    p1 = d.pos[idx[1]]
    p2 = d.pos[idx[2]]
    if idx[0] == a or idx[0] == b:
        idx[0] = keep
        p0 = x
    if idx[1] == a or idx[1] == b:
        idx[1] = keep
        p1 = x
    if idx[2] == a or idx[2] == b:
        idx[2] = keep
        p2 = x
    return idx, p0, p1, p2


@wp.func
def _gather_ring(d: _Data, a: int, b: int, stamp: int):
    """Alive triangles around a and b into d.ring, marked with stamp. Returns (count, shared count)."""
    count = int(0)
    shared = int(0)
    for side in range(2):
        v = a
        if side == 1:
            v = b
        c = d.vert_head[v]
        while c >= 0:
            t = c // 3
            if d.tri_alive[t] != 0 and d.tri_mark[t] != stamp:
                if count >= _MAX_RING:
                    return -1, 0
                d.tri_mark[t] = stamp
                d.ring[count] = t
                count += 1
                idx = d.tri[t]
                if _contains(idx, a) and _contains(idx, b):
                    shared += 1
            c = d.corner_next[c]
    return count, shared


@wp.func
def _link_condition(d: _Data, a: int, b: int, count: int, stamp: int):
    """a and b have exactly two common neighbours, the opposite vertices of their two faces."""
    for r in range(count):
        idx = d.tri[d.ring[r]]
        if _contains(idx, a):
            for k in range(3):
                d.vert_mark[idx[k]] = stamp
    common = int(0)
    for r in range(count):
        idx = d.tri[d.ring[r]]
        if _contains(idx, b):
            for k in range(3):
                u = idx[k]
                if u != a and u != b and d.vert_mark[u] == stamp:
                    common += 1
                    d.vert_mark[u] = -stamp  # count once
    return common == 2


# ---------------------------------------------------------------------------
# distance checks


@wp.func
def _signed_dist(d: _Data, p: wp.vec3d):
    """Distance from p to the original surface, negative on the wrong side of a bounding mesh.

    Returns (ok, distance, closest original face); ok means within max_dist and, for bounding
    meshes, on the correct side up to the precision of the float32 BVH.
    """
    s = wp.float64(1.0)
    face = int(-1)
    if d.bound == 0:
        q = wp.mesh_query_point_no_sign(d.orig_mesh, wp.vec3(p), wp.float32(d.max_dist))
        if not q.result:
            return False, d.max_dist, -1
        face = q.face
    else:
        q = wp.mesh_query_point_sign_normal(d.orig_mesh, wp.vec3(p), wp.float32(d.max_dist))
        if not q.result:
            return False, d.max_dist, -1
        face = q.face
        if wp.float64(q.sign) * wp.float64(d.bound) < wp.float64(0.0):
            s = wp.float64(-1.0)
    # exact distance to the face found: an upper bound even where the float32 query is inaccurate,
    # as on long slivers
    o = d.orig_tri[face]
    dist = wp.sqrt(dist_sq_point_tri(p, d.orig_pos[o[0]], d.orig_pos[o[1]], d.orig_pos[o[2]]))
    if dist > d.max_dist or (s < wp.float64(0.0) and dist > d.tol_surface):
        return False, d.max_dist, -1
    return True, s * dist, face


@wp.func
def _covers(d: _Data, face: int, a: wp.vec3d, b: wp.vec3d, c: wp.vec3d):
    """a, b, and c are within max_dist of original face ``face``, hence so is their triangle."""
    if face < 0:
        return False
    o = d.orig_tri[face]
    q0 = d.orig_pos[o[0]]
    q1 = d.orig_pos[o[1]]
    q2 = d.orig_pos[o[2]]
    eps_sq = d.max_dist * d.max_dist
    return (
        dist_sq_point_tri(a, q0, q1, q2) <= eps_sq
        and dist_sq_point_tri(b, q0, q1, q2) <= eps_sq
        and dist_sq_point_tri(c, q0, q1, q2) <= eps_sq
    )


@wp.func
def _split_within(
    a: wp.vec3d,
    b: wp.vec3d,
    c: wp.vec3d,
    p: wp.vec3d,
    m: wp.vec3d,
    f0: wp.vec3d,
    f1: wp.vec3d,
    f2: wp.vec3d,
    g0: wp.vec3d,
    g1: wp.vec3d,
    g2: wp.vec3d,
    r_sq: wp.float64,
):
    """The plane through p with normal m cuts triangle a b c into two convex polygons: the one with
    dot(m, x - p) >= 0 lies within sqrt(r_sq) of triangle f, the other within sqrt(r_sq) of triangle
    g. By convexity of the distance to one triangle it suffices to check the polygon vertices."""
    s = wp.vec3d(wp.dot(m, a - p), wp.dot(m, b - p), wp.dot(m, c - p))
    for i in range(3):
        u = a
        v = b
        if i == 1:
            u = b
            v = c
        elif i == 2:
            u = c
            v = a
        su = s[i]
        sv = s[(i + 1) % 3]
        if su >= wp.float64(0.0) and dist_sq_point_tri(u, f0, f1, f2) > r_sq:
            return False
        if su <= wp.float64(0.0) and dist_sq_point_tri(u, g0, g1, g2) > r_sq:
            return False
        if (su > wp.float64(0.0) and sv < wp.float64(0.0)) or (su < wp.float64(0.0) and sv > wp.float64(0.0)):
            x = u + (v - u) * (su / (su - sv))
            if dist_sq_point_tri(x, f0, f1, f2) > r_sq or dist_sq_point_tri(x, g0, g1, g2) > r_sq:
                return False
    return True


@wp.func
def _covers_crease(d: _Data, f: int, g: int, a: wp.vec3d, b: wp.vec3d, c: wp.vec3d):
    """Triangle a b c lies within max_dist of the union of original faces f and g, which share an
    edge: split at the plane through that edge and their mean normal, each part near one face."""
    if f < 0 or g < 0 or f == g:
        return False
    of = d.orig_tri[f]
    og = d.orig_tri[g]
    # the shared edge (e0, e1) and the vertex of f off it
    e0 = int(-1)
    e1 = int(-1)
    off = int(-1)
    for i in range(3):
        if _contains(og, of[i]):
            if e0 < 0:
                e0 = of[i]
            else:
                e1 = of[i]
        else:
            off = of[i]
    if e1 < 0 or off < 0:
        return False
    f0 = d.orig_pos[of[0]]
    f1 = d.orig_pos[of[1]]
    f2 = d.orig_pos[of[2]]
    g0 = d.orig_pos[og[0]]
    g1 = d.orig_pos[og[1]]
    g2 = d.orig_pos[og[2]]
    nf = wp.cross(f1 - f0, f2 - f0)
    ng = wp.cross(g1 - g0, g2 - g0)
    lf = wp.length(nf)
    lg = wp.length(ng)
    if lf == wp.float64(0.0) or lg == wp.float64(0.0):
        return False
    p = d.orig_pos[e0]
    m = wp.cross(nf / lf + ng / lg, d.orig_pos[e1] - p)
    if wp.dot(m, d.orig_pos[off] - p) < wp.float64(0.0):
        m = -m
    # tol below max_dist absorbs the rounding of the cut points
    r = d.max_dist - d.tol
    if r <= wp.float64(0.0):
        return False
    return _split_within(a, b, c, p, m, f0, f1, f2, g0, g1, g2, r * r)


@wp.func
def _face_near_original(d: _Data, p0: wp.vec3d, p1: wp.vec3d, p2: wp.vec3d, s: wp.vec3d, fc: wp.vec3i):
    """A face with corner distances s and nearby original faces fc lies near the original surface.

    The face is bisected at its longest edge down to edge length max_dist and every midpoint is
    checked: within max_dist and, for bounding meshes, on the correct side. Refinement stops early
    where the distance provably stays within max_dist: by the Lipschitz bound (every point is
    within lmax / sqrt(3) of a corner; for bounding meshes the side is then certified too), or by
    convexity (the distance to one original face is convex, so a sub-triangle whose corners are
    within max_dist of it is within max_dist everywhere).
    """
    eps = d.max_dist
    inv_sqrt3 = wp.float64(1.0) / wp.sqrt(wp.float64(3.0))
    d.stack[0] = p0
    d.stack[1] = p1
    d.stack[2] = p2
    d.stack[3] = s
    d.stack_face[0] = fc
    n = int(1)
    while n > 0:
        n -= 1
        a = d.stack[4 * n]
        b = d.stack[4 * n + 1]
        c = d.stack[4 * n + 2]
        sd = d.stack[4 * n + 3]
        fd = d.stack_face[n]
        lab = wp.length_sq(b - a)
        lbc = wp.length_sq(c - b)
        lca = wp.length_sq(a - c)
        # rotate so the longest edge runs from a to b
        if lbc > lab and lbc >= lca:
            t = a
            a = b
            b = c
            c = t
            sd = wp.vec3d(sd[1], sd[2], sd[0])
            fd = wp.vec3i(fd[1], fd[2], fd[0])
            lab = lbc
        elif lca > lab:
            t = c
            c = b
            b = a
            a = t
            sd = wp.vec3d(sd[2], sd[0], sd[1])
            fd = wp.vec3i(fd[2], fd[0], fd[1])
            lab = lca
        r = wp.sqrt(lab) * inv_sqrt3
        smax = wp.max(wp.max(wp.abs(sd[0]), wp.abs(sd[1])), wp.abs(sd[2]))
        smin = wp.min(wp.min(sd[0], sd[1]), sd[2])
        near = smax + r <= eps
        if near and (d.bound == 0 or smin >= r):
            continue
        # convexity with the original faces nearest to the corners, before any query
        if _covers(d, fd[0], a, b, c):
            continue
        if fd[1] != fd[0] and _covers(d, fd[1], a, b, c):
            continue
        if fd[2] != fd[0] and fd[2] != fd[1] and _covers(d, fd[2], a, b, c):
            continue
        # two adjacent original faces, split at their shared edge
        if _covers_crease(d, fd[0], fd[1], a, b, c) or _covers_crease(d, fd[1], fd[2], a, b, c):
            continue
        if _covers_crease(d, fd[2], fd[0], a, b, c):
            continue
        if lab <= _FLOOR_SQ * eps * eps:
            # floor: the distance must be proved by the Lipschitz bound, the side is left to corners
            if near:
                continue
            return False
        m = wp.float64(0.5) * (a + b)
        ok, sm, face = _signed_dist(d, m)
        if not ok or n + 2 > _MAX_STACK:
            return False
        # the distance to the single original face closest to m is convex: a child whose corners
        # are all within max_dist of that face is within max_dist everywhere. Bounding meshes still
        # check the side at every point visited here and at the tracked points (_behind_fan).
        o = d.orig_tri[face]
        q0 = d.orig_pos[o[0]]
        q1 = d.orig_pos[o[1]]
        q2 = d.orig_pos[o[2]]
        eps_sq = eps * eps
        in_a = dist_sq_point_tri(a, q0, q1, q2) <= eps_sq
        in_b = dist_sq_point_tri(b, q0, q1, q2) <= eps_sq
        in_c = dist_sq_point_tri(c, q0, q1, q2) <= eps_sq
        if not (in_a and in_c):
            d.stack[4 * n] = a
            d.stack[4 * n + 1] = m
            d.stack[4 * n + 2] = c
            d.stack[4 * n + 3] = wp.vec3d(sd[0], sm, sd[2])
            d.stack_face[n] = wp.vec3i(fd[0], face, fd[2])
            n += 1
        if not (in_b and in_c):
            d.stack[4 * n] = m
            d.stack[4 * n + 1] = b
            d.stack[4 * n + 2] = c
            d.stack[4 * n + 3] = wp.vec3d(sm, sd[1], sd[2])
            d.stack_face[n] = wp.vec3i(face, fd[1], fd[2])
            n += 1
    return True


@wp.func
def _fan_closest(d: _Data, p: wp.vec3d, count: int):
    """Closest non-degenerate fan face to p: (ring index, squared distance)."""
    best = wp.float64(1.0e300)
    best_s = int(-1)
    for s in range(count):
        if d.fan[5 * s + 3][0] > d.fan[5 * s + 4][0]:
            continue  # degenerate: empty box
        dist = dist_sq_point_tri(p, d.fan[5 * s], d.fan[5 * s + 1], d.fan[5 * s + 2])
        if dist < best:
            best = dist
            best_s = s
    return best_s, best


@wp.func
def _cover(d: _Data, p0: wp.vec3d, p1: wp.vec3d, p2: wp.vec3d, count: int, start: int):
    """Fan face (ring index) that covers triangle p0 p1 p2: its corners, and by convexity of the
    distance to one face the whole triangle, are within max_dist of it and, for bounding meshes,
    behind its plane. Tries the faces from ``start`` on. Returns (result, face): result is the
    covering face, -1 if no face covers it, -2 if a corner is farther than max_dist from every fan
    face, or -3 if ``face`` covers the distance but the triangle is not behind its plane.
    """
    eps_sq = d.max_dist * d.max_dist
    lo = wp.min(wp.min(p0, p1), p2)
    hi = wp.max(wp.max(p0, p1), p2)
    zero = wp.vec3d()
    m0 = wp.float64(1.0e300)
    m1 = wp.float64(1.0e300)
    m2 = wp.float64(1.0e300)
    result = int(-1)
    dist_face = int(-1)
    for k in range(count):
        s = (start + k) % count
        gap = wp.max(wp.max(d.fan[5 * s + 3] - hi, lo - d.fan[5 * s + 4]), zero)
        if wp.length_sq(gap) > eps_sq:
            continue
        f0 = d.fan[5 * s]
        f1 = d.fan[5 * s + 1]
        f2 = d.fan[5 * s + 2]
        d0 = dist_sq_point_tri(p0, f0, f1, f2)
        d1 = dist_sq_point_tri(p1, f0, f1, f2)
        d2 = dist_sq_point_tri(p2, f0, f1, f2)
        m0 = wp.min(m0, d0)
        m1 = wp.min(m1, d1)
        m2 = wp.min(m2, d2)
        if d0 <= eps_sq and d1 <= eps_sq and d2 <= eps_sq:
            if d.bound == 0:
                return s, s
            nrm = wp.normalize(wp.cross(f1 - f0, f2 - f0)) * wp.float64(d.bound)
            if (
                wp.dot(nrm, p0 - f0) <= d.tol_surface
                and wp.dot(nrm, p1 - f0) <= d.tol_surface
                and wp.dot(nrm, p2 - f0) <= d.tol_surface
            ):
                return s, s
            result = -3
            dist_face = s
    if m0 > eps_sq or m1 > eps_sq or m2 > eps_sq:
        return -2, -1
    return result, dist_face


@wp.func
def _fan_crease(
    d: _Data, s: int, u: int, q0: wp.vec3d, q1: wp.vec3d, q2: wp.vec3d, a: int, b: int, keep: int, x: wp.vec3d
):
    """Original piece q0 q1 q2 lies within max_dist of the union of fan faces s and u (ring
    indices), which share an edge: split at the plane through that edge and their mean normal, the
    part on the side of s near s, the other near u. Returns (ok, point on the plane, normal)."""
    zero = wp.vec3d()
    if s < 0 or u < 0 or s == u:
        return False, zero, zero
    i_s, f0, f1, f2 = _subst(d, d.ring[s], a, b, keep, x)
    i_u, g0, g1, g2 = _subst(d, d.ring[u], a, b, keep, x)
    if _degenerate(i_s) or _degenerate(i_u):
        return False, zero, zero
    # the shared edge (e0, e1) and the vertex of s off it
    e0 = wp.vec3d()
    e1 = wp.vec3d()
    off = wp.vec3d()
    shared = int(0)
    for k in range(3):
        pk = f0
        if k == 1:
            pk = f1
        elif k == 2:
            pk = f2
        if _contains(i_u, i_s[k]):
            if shared == 0:
                e0 = pk
            else:
                e1 = pk
            shared += 1
        else:
            off = pk
    if shared != 2:
        return False, zero, zero
    nf = wp.cross(f1 - f0, f2 - f0)
    ng = wp.cross(g1 - g0, g2 - g0)
    lf = wp.length(nf)
    lg = wp.length(ng)
    if lf == wp.float64(0.0) or lg == wp.float64(0.0):
        return False, zero, zero
    m = wp.cross(nf / lf + ng / lg, e1 - e0)
    if wp.dot(m, off - e0) < wp.float64(0.0):
        m = -m
    r = d.max_dist - d.tol
    if r <= wp.float64(0.0):
        return False, zero, zero
    return _split_within(q0, q1, q2, e0, m, f0, f1, f2, g0, g1, g2, r * r), e0, m


@wp.func
def _store_split(
    d: _Data, k: int, q0: wp.vec3d, q1: wp.vec3d, q2: wp.vec3d, p: wp.vec3d, m: wp.vec3d, face_pos: int, face_neg: int
):
    """Store the two convex parts into which the plane (p, m) cuts triangle q0 q1 q2 as leaves of
    face_pos (dot(m, x - p) >= 0) and face_neg, as fans of triangles. Returns the new pool end."""
    sv = wp.vec3d(wp.dot(m, q0 - p), wp.dot(m, q1 - p), wp.dot(m, q2 - p))
    for side in range(2):
        sign = wp.float64(1.0)
        face = face_pos
        if side == 1:
            sign = wp.float64(-1.0)
            face = face_neg
        # polygon vertices (at most 4) into the scratch stack
        nv = int(0)
        for i in range(3):
            u = q0
            v = q1
            if i == 1:
                u = q1
                v = q2
            elif i == 2:
                u = q2
                v = q0
            su = sv[i] * sign
            sw = sv[(i + 1) % 3] * sign
            if su >= wp.float64(0.0):
                d.stack[nv] = u
                nv += 1
            if (su > wp.float64(0.0) and sw < wp.float64(0.0)) or (su < wp.float64(0.0) and sw > wp.float64(0.0)):
                # the same cut point on both sides: computed from the unsigned values
                d.stack[nv] = u + (v - u) * (sv[i] / (sv[i] - sv[(i + 1) % 3]))
                nv += 1
        for t in range(1, nv - 1):
            k = _store_leaf(d, k, d.stack[0], d.stack[t], d.stack[t + 1], face)
    return k


@wp.func
def _behind_fan(d: _Data, p: wp.vec3d, a: int, b: int, keep: int, x: wp.vec3d, count: int, best_sq: wp.float64):
    """For bounding meshes: original point p lies behind (outer) or in front of (inner) the new fan.

    best_sq is the squared distance from p to the fan. When the closest point is on an edge or a
    vertex several faces tie; the most favourable plane side among them decides.
    """
    if best_sq <= d.tol * d.tol:
        return True
    side = wp.float64(1.0e300)
    for s in range(count):
        nidx, p0, p1, p2 = _subst(d, d.ring[s], a, b, keep, x)
        if _degenerate(nidx):
            continue
        if dist_sq_point_tri(p, p0, p1, p2) <= best_sq * (wp.float64(1.0) + wp.float64(1.0e-6)) + d.tol * d.tol:
            nrm = wp.normalize(wp.cross(p1 - p0, p2 - p0))
            side = wp.min(side, wp.float64(d.bound) * wp.dot(nrm, p - p0))
    return side <= d.tol_surface


@wp.func
def _corners_behind(
    d: _Data, q0: wp.vec3d, q1: wp.vec3d, q2: wp.vec3d, a: int, b: int, keep: int, x: wp.vec3d, count: int, stamp: int
):
    """For bounding meshes: the corners of an original piece lie on the correct side of the fan,
    except corners closer to a face outside the ring, which keep their side there."""
    for c in range(3):
        qc = q0
        if c == 1:
            qc = q1
        elif c == 2:
            qc = q2
        _sc, dc = _fan_closest(d, qc, count)
        if _behind_fan(d, qc, a, b, keep, x, count, dc):
            continue
        if not grid_any_closer(
            d.grid,
            qc,
            dc * (wp.float64(1.0) - wp.float64(1.0e-9)),
            d.pos,
            d.tri,
            d.tri_alive,
            d.tri_mark,
            stamp,
            d.tri_tested,
            _next_stamp(d),
        ):
            return False
    return True


@wp.func
def _side_ok(
    d: _Data, p0: wp.vec3d, p1: wp.vec3d, p2: wp.vec3d, a: int, b: int, keep: int, x: wp.vec3d, count: int, stamp: int
):
    """For bounding meshes: an original piece whose distance one fan face covers lies on the
    correct side of the fan. Pieces behind a single covering face pass; the others are bisected
    (on the scratch stack, nothing is stored) down to max_dist, where their corners are checked.
    """
    eps_sq = d.max_dist * d.max_dist
    d.stack[0] = p0
    d.stack[1] = p1
    d.stack[2] = p2
    n = int(1)
    while n > 0:
        n -= 1
        q0 = d.stack[3 * n]
        q1 = d.stack[3 * n + 1]
        q2 = d.stack[3 * n + 2]
        sf, _fd = _cover(d, q0, q1, q2, count, 0)
        if sf >= 0:
            continue
        l01 = wp.length_sq(q1 - q0)
        l12 = wp.length_sq(q2 - q1)
        l20 = wp.length_sq(q0 - q2)
        lmax = wp.max(wp.max(l01, l12), l20)
        if lmax <= eps_sq:
            if not _corners_behind(d, q0, q1, q2, a, b, keep, x, count, stamp):
                return False
            continue
        # Lipschitz: corners behind the fan and farther from it than lmax / sqrt(3) leave no room
        # for the fan to pass between them, so the whole piece is behind it
        r_sq = lmax / wp.float64(3.0)
        clear = bool(True)
        for c in range(3):
            qc = q0
            if c == 1:
                qc = q1
            elif c == 2:
                qc = q2
            _sc, dc = _fan_closest(d, qc, count)
            if dc < r_sq or not _behind_fan(d, qc, a, b, keep, x, count, dc):
                clear = False
                break
        if clear:
            continue
        if 3 * (n + 2) > d.stack.shape[0]:
            return False
        if l12 > l01 and l12 >= l20:
            tq = q0
            q0 = q1
            q1 = q2
            q2 = tq
        elif l20 > l01:
            tq = q2
            q2 = q1
            q1 = q0
            q0 = tq
        m = wp.float64(0.5) * (q0 + q1)
        d.stack[3 * n] = q0
        d.stack[3 * n + 1] = m
        d.stack[3 * n + 2] = q2
        d.stack[3 * n + 3] = m
        d.stack[3 * n + 4] = q1
        d.stack[3 * n + 5] = q2
        n += 2
    return True


# ---------------------------------------------------------------------------
# evaluate, validate, commit


@wp.func
def _evaluate(d: _Data, a: int, b: int):
    """Topology checks and optimal placement for edge (a, b); leaves the ring in d.ring.

    Returns (ok, keep, x, cost, ring count, stamp).
    """
    zero = wp.vec3d()
    keep = a
    if d.locked[b] != 0:
        keep = b
    if d.locked[a] != 0 and d.locked[b] != 0:
        return False, keep, zero, wp.float64(0.0), 0, 0
    stamp = _next_stamp(d)
    count, shared = _gather_ring(d, a, b, stamp)
    if count < 0 or shared != 2 or count - 2 < 3:
        return False, keep, zero, wp.float64(0.0), 0, stamp
    if not _link_condition(d, a, b, count, _next_stamp(d)):
        return False, keep, zero, wp.float64(0.0), 0, stamp
    # the two opposite vertices lose a face and must keep at least three
    for r in range(count):
        idx = d.tri[d.ring[r]]
        if _contains(idx, a) and _contains(idx, b):
            for k in range(3):
                u = idx[k]
                if u != a and u != b and _valence(d, u) <= 3:
                    return False, keep, zero, wp.float64(0.0), 0, stamp

    qa = d.quad_a[a] + d.quad_a[b]
    qb = d.quad_b[a] + d.quad_b[b]
    qc = d.quad_c[a] + d.quad_c[b]

    # half-spaces of all adjacent faces (Gaschler et al., Eq. 1), deduplicated
    k = int(0)
    if d.bound != 0:
        sgn = wp.float64(d.bound)
        for r in range(count):
            idx = d.tri[d.ring[r]]
            p0 = d.pos[idx[0]]
            nrm = wp.cross(d.pos[idx[1]] - p0, d.pos[idx[2]] - p0)
            ln = wp.length(nrm)
            if ln <= _TINY:
                continue
            nrm = nrm * (sgn / ln)
            off = -wp.dot(nrm, p0)
            j = int(0)
            while j < k:
                if (
                    wp.dot(nrm, d.plane_n[j]) > (wp.float64(1.0) - wp.float64(1.0e-12))
                    and wp.abs(off - d.plane_d[j]) <= d.tol
                ):
                    break
                j += 1
            if j == k:
                if k >= _MAX_PLANES:
                    return False, keep, zero, wp.float64(0.0), 0, stamp
                d.plane_n[k] = nrm
                d.plane_d[k] = off
                k += 1

    x = d.pos[keep]
    x32 = d.out[keep]
    if d.locked[keep] != 0:
        if not feasible(d.plane_n, d.plane_d, k, d.tol, x):
            return False, keep, zero, wp.float64(0.0), 0, stamp
    else:
        ok, xo = place(qa, qb, wp.float64(0.5) * (d.pos[a] + d.pos[b]), d.plane_n, d.plane_d, k, d.tol)
        if not ok:
            return False, keep, zero, wp.float64(0.0), 0, stamp
        # validate the float32 position that will be returned; rounding can cross a plane, so push
        # the point inward along violated planes and round again
        x32 = wp.vec3(xo + d.center)
        x = wp.vec3d(x32) - d.center
        tries = int(0)
        while not feasible(d.plane_n, d.plane_d, k, d.tol, x):
            if tries == 4:
                return False, keep, zero, wp.float64(0.0), 0, stamp
            tries += 1
            for i in range(k):
                gap = wp.dot(d.plane_n[i], x) + d.plane_d[i]
                if gap < wp.float64(0.0):
                    xo = xo - d.plane_n[i] * (wp.float64(1 << tries) * gap)
            x32 = wp.vec3(xo + d.center)
            x = wp.vec3d(x32) - d.center
    d.out[d.out.shape[0] - 1] = x32
    cost = wp.max(quadric_eval(qa, qb, qc, x), wp.float64(0.0))
    return True, keep, x, cost, count, stamp


@wp.func
def _store_leaf(d: _Data, k: int, q0: wp.vec3d, q1: wp.vec3d, q2: wp.vec3d, face: int):
    d.leaf_a[k] = q0
    d.leaf_b[k] = q1
    d.leaf_c[k] = q2
    d.leaf_face[k] = face
    return k + 1


@wp.func
def _validate(d: _Data, a: int, b: int, keep: int, x: wp.vec3d, count: int, stamp: int):
    """Geometric checks of a collapse, cheapest first.

    Writes the leaves to re-attach to the free pool slots and stores the grid registrations the
    commit needs in state[_ST_NEEDED]. Returns (ok, number of new leaves, signed distance of x).
    """
    eps = d.max_dist
    # no flipped or degenerate surviving faces
    for r in range(count):
        t = d.ring[r]
        idx = d.tri[t]
        if _contains(idx, a) and _contains(idx, b):
            continue
        n_old = wp.cross(d.pos[idx[1]] - d.pos[idx[0]], d.pos[idx[2]] - d.pos[idx[0]])
        nidx, p0, p1, p2 = _subst(d, t, a, b, keep, x)
        n_new = wp.cross(p1 - p0, p2 - p0)
        if wp.dot(n_new, n_old) <= wp.float64(0.0):
            return False, 0, wp.float64(0.0)
        lmax = wp.max(wp.max(wp.length_sq(p1 - p0), wp.length_sq(p2 - p1)), wp.length_sq(p0 - p2))
        if wp.length_sq(n_new) <= wp.float64(1.0e-24) * lmax * lmax:
            return False, 0, wp.float64(0.0)

    # the new vertex must be near the original surface: one BVH query, before the grid scans whose
    # cost grows with the size of the new faces
    ok_x, s_x, face_x = _signed_dist(d, x)
    if not ok_x:
        return False, 0, wp.float64(0.0)

    # the new faces may not intersect each other
    for r in range(count):
        nidx, p0, p1, p2 = _subst(d, d.ring[r], a, b, keep, x)
        if _degenerate(nidx):
            continue
        for s in range(r + 1, count):
            nidx2, q0, q1, q2 = _subst(d, d.ring[s], a, b, keep, x)
            if not _degenerate(nidx2) and tris_intersect(nidx, p0, p1, p2, nidx2, q0, q1, q2):
                return False, 0, wp.float64(0.0)

    # no intersections with the rest of the mesh; counts the grid registrations the commit needs
    needed = int(0)
    for r in range(count):
        t = d.ring[r]
        nidx, p0, p1, p2 = _subst(d, t, a, b, keep, x)
        if _degenerate(nidx):
            continue
        test_stamp = _next_stamp(d)
        hit, visited = grid_visit(
            d.grid,
            GRID_QUERY,
            t,
            nidx,
            p0,
            p1,
            p2,
            d.pos,
            d.tri,
            d.tri_alive,
            d.tri_mark,
            stamp,
            d.tri_tested,
            test_stamp,
        )
        if hit:
            return False, 0, wp.float64(0.0)
        needed += visited

    # simplified -> original: the new vertex was checked above, now the new faces. Faces far larger
    # than max_dist, whose proofs go deep, are first sampled to reject them early.
    big_sq = wp.float64(256.0) * eps * eps
    third = wp.float64(1.0) / wp.float64(3.0)
    for r in range(count):
        nidx, p0, p1, p2 = _subst(d, d.ring[r], a, b, keep, x)
        if _degenerate(nidx):
            continue
        if wp.max(wp.max(wp.length_sq(p1 - p0), wp.length_sq(p2 - p1)), wp.length_sq(p0 - p2)) <= big_sq:
            continue
        for k in range(4):
            q = (p0 + p1 + p2) * third
            if k == 1:
                q = wp.float64(0.5) * (p0 + p1)
            elif k == 2:
                q = wp.float64(0.5) * (p1 + p2)
            elif k == 3:
                q = wp.float64(0.5) * (p2 + p0)
            ok_q, _sq, _fq = _signed_dist(d, q)
            if not ok_q:
                return False, 0, wp.float64(0.0)
    for r in range(count):
        nidx, p0, p1, p2 = _subst(d, d.ring[r], a, b, keep, x)
        if _degenerate(nidx):
            continue
        sd = wp.vec3d()
        fc = wp.vec3i()
        for k in range(3):
            if nidx[k] == keep:
                sd[k] = s_x
                fc[k] = face_x
            else:
                sd[k] = d.vert_dist[nidx[k]]
                fc[k] = d.vert_face[nidx[k]]
        if not _face_near_original(d, p0, p1, p2, sd, fc):
            return False, 0, wp.float64(0.0)

    # original -> simplified. The new faces and their boxes are cached; degenerate ones get an
    # empty box.
    big = wp.float64(1.0e300)
    for r in range(count):
        nidx, p0, p1, p2 = _subst(d, d.ring[r], a, b, keep, x)
        d.fan[5 * r] = p0
        d.fan[5 * r + 1] = p1
        d.fan[5 * r + 2] = p2
        if _degenerate(nidx):
            d.fan[5 * r + 3] = wp.vec3d(big, big, big)
            d.fan[5 * r + 4] = wp.vec3d(-big, -big, -big)
        else:
            d.fan[5 * r + 3] = wp.min(wp.min(p0, p1), p2)
            d.fan[5 * r + 4] = wp.max(wp.max(p0, p1), p2)
    # Every leaf attached to the ring must be covered by one new face; leaves that straddle several
    # faces are bisected down to the floor. The new leaves go to the free pool slots from
    # state[_ST_LEAVES] on.
    floor_sq = _FLOOR_SQ * eps * eps
    used = d.state[_ST_LEAVES]
    k = used
    for r in range(count):
        i = d.attach_head[d.ring[r]]
        while i >= 0:
            d.leaf_stack[0] = d.leaf_a[i]
            d.leaf_stack[1] = d.leaf_b[i]
            d.leaf_stack[2] = d.leaf_c[i]
            n = int(1)
            while n > 0:
                n -= 1
                q0 = d.leaf_stack[3 * n]
                q1 = d.leaf_stack[3 * n + 1]
                q2 = d.leaf_stack[3 * n + 2]
                sf, fd = _cover(d, q0, q1, q2, count, r)
                if sf == -2:
                    return False, 0, wp.float64(0.0)
                if sf == -3:
                    # one face covers the distance: only the side is left to check, without
                    # storing the pieces that check visits
                    if not _side_ok(d, q0, q1, q2, a, b, keep, x, count, stamp):
                        return False, 0, wp.float64(0.0)
                    sf = fd
                if sf == -1:
                    # two adjacent new faces near the corners, split at their shared edge; the
                    # piece relies on both and is attached to both
                    s0, _d0 = _fan_closest(d, q0, count)
                    s1, _d1 = _fan_closest(d, q1, count)
                    s2, _d2 = _fan_closest(d, q2, count)
                    cs = s0
                    cu = s1
                    ok_c, cp, cm = _fan_crease(d, s0, s1, q0, q1, q2, a, b, keep, x)
                    if not ok_c:
                        cs = s1
                        cu = s2
                        ok_c, cp, cm = _fan_crease(d, s1, s2, q0, q1, q2, a, b, keep, x)
                    if not ok_c:
                        cs = s2
                        cu = s0
                        ok_c, cp, cm = _fan_crease(d, s2, s0, q0, q1, q2, a, b, keep, x)
                    if ok_c:
                        if d.bound != 0 and not _side_ok(d, q0, q1, q2, a, b, keep, x, count, stamp):
                            return False, 0, wp.float64(0.0)
                        if k + 4 > d.leaf_face.shape[0]:
                            if d.state[_ST_LEAVES_FULL] == 0:
                                d.state[_ST_STATUS] = _STATUS_GROW_LEAVES
                            return False, 0, wp.float64(0.0)
                        # each part is within max_dist of its face by convexity: store them apart
                        k = _store_split(d, k, q0, q1, q2, cp, cm, d.ring[cs], d.ring[cu])
                        continue
                if sf < 0:
                    l01 = wp.length_sq(q1 - q0)
                    l12 = wp.length_sq(q2 - q1)
                    l20 = wp.length_sq(q0 - q2)
                    lmax = wp.max(wp.max(l01, l12), l20)
                    if lmax > floor_sq:
                        if n + 2 > _MAX_STACK:
                            return False, 0, wp.float64(0.0)
                        # bisect the longest edge
                        if l12 > l01 and l12 >= l20:
                            tq = q0
                            q0 = q1
                            q1 = q2
                            q2 = tq
                        elif l20 > l01:
                            tq = q2
                            q2 = q1
                            q1 = q0
                            q0 = tq
                        m = wp.float64(0.5) * (q0 + q1)
                        d.leaf_stack[3 * n] = q0
                        d.leaf_stack[3 * n + 1] = m
                        d.leaf_stack[3 * n + 2] = q2
                        d.leaf_stack[3 * n + 3] = m
                        d.leaf_stack[3 * n + 4] = q1
                        d.leaf_stack[3 * n + 5] = q2
                        n += 2
                        continue
                    # floor: the distance must hold by the Lipschitz bound (every point is within
                    # lmax / sqrt(3) of a corner), the side of bounding meshes is checked at the
                    # corners. The bound relies on the faces nearest to the corners: the piece is
                    # attached to each of them, so that it is checked again when any one changes.
                    s0, d0 = _fan_closest(d, q0, count)
                    s1, d1 = _fan_closest(d, q1, count)
                    s2, d2 = _fan_closest(d, q2, count)
                    dmax = wp.max(wp.max(d0, d1), d2)
                    if wp.sqrt(dmax) + wp.sqrt(lmax / wp.float64(3.0)) > eps:
                        return False, 0, wp.float64(0.0)
                    if d.bound != 0 and not _corners_behind(d, q0, q1, q2, a, b, keep, x, count, stamp):
                        return False, 0, wp.float64(0.0)
                    if k + 3 > d.leaf_face.shape[0]:
                        if d.state[_ST_LEAVES_FULL] == 0:
                            d.state[_ST_STATUS] = _STATUS_GROW_LEAVES
                        return False, 0, wp.float64(0.0)
                    k = _store_leaf(d, k, q0, q1, q2, d.ring[s0])
                    if s1 != s0:
                        k = _store_leaf(d, k, q0, q1, q2, d.ring[s1])
                    if s2 != s0 and s2 != s1:
                        k = _store_leaf(d, k, q0, q1, q2, d.ring[s2])
                    continue
                if k >= d.leaf_face.shape[0]:
                    # ask the host for a larger pool, unless it is at its cap: then reject
                    if d.state[_ST_LEAVES_FULL] == 0:
                        d.state[_ST_STATUS] = _STATUS_GROW_LEAVES
                    return False, 0, wp.float64(0.0)
                k = _store_leaf(d, k, q0, q1, q2, d.ring[sf])
            i = d.leaf_next[i]
    n_pts = k - used

    d.state[_ST_NEEDED] = needed
    d.state[_ST_FACE_X] = face_x
    return True, n_pts, s_x


@wp.func
def _unlink_dead(d: _Data, v: int):
    prev = int(-1)
    c = d.vert_head[v]
    while c >= 0:
        nxt = d.corner_next[c]
        if d.tri_alive[c // 3] == 0:
            if prev < 0:
                d.vert_head[v] = nxt
            else:
                d.corner_next[prev] = nxt
        else:
            prev = c
        c = nxt


@wp.func
def _grid_update(d: _Data, mode: int, t: int):
    idx = d.tri[t]
    grid_visit(
        d.grid,
        mode,
        t,
        idx,
        d.pos[idx[0]],
        d.pos[idx[1]],
        d.pos[idx[2]],
        d.pos,
        d.tri,
        d.tri_alive,
        d.tri_mark,
        -1,
        d.tri_tested,
        -1,
    )


@wp.func
def _commit(d: _Data, a: int, b: int, keep: int, x: wp.vec3d, s_x: wp.float64, count: int, n_pts: int):
    other = a
    if keep == a:
        other = b
    for r in range(count):
        _grid_update(d, GRID_REMOVE, d.ring[r])
    # retire the two shared triangles, remember their opposite vertices
    w0 = int(-1)
    w1 = int(-1)
    for r in range(count):
        t = d.ring[r]
        idx = d.tri[t]
        if _contains(idx, a) and _contains(idx, b):
            d.tri_alive[t] = 0
            for k in range(3):
                if idx[k] != a and idx[k] != b:
                    if w0 < 0:
                        w0 = idx[k]
                    else:
                        w1 = idx[k]
        else:
            for k in range(3):
                if idx[k] == other:
                    idx[k] = keep
            d.tri[t] = idx
        i = d.attach_head[t]
        while i >= 0:
            d.leaf_face[i] = -1
            i = d.leaf_next[i]
        d.attach_head[t] = -1
    _unlink_dead(d, w0)
    _unlink_dead(d, w1)
    # splice the corners of `other` into `keep`, dropping dead ones
    c = d.vert_head[other]
    while c >= 0:
        nxt = d.corner_next[c]
        d.corner_next[c] = d.vert_head[keep]
        d.vert_head[keep] = c
        c = nxt
    d.vert_head[other] = -1
    _unlink_dead(d, keep)

    d.pos[keep] = x
    d.out[keep] = d.out[d.out.shape[0] - 1]
    d.vert_dist[keep] = s_x
    d.vert_face[keep] = d.state[_ST_FACE_X]
    d.quad_a[keep] = d.quad_a[a] + d.quad_a[b]
    d.quad_b[keep] = d.quad_b[a] + d.quad_b[b]
    d.quad_c[keep] = d.quad_c[a] + d.quad_c[b]
    d.vert_alive[other] = 0
    d.version[keep] = d.version[keep] + 1

    used = d.state[_ST_LEAVES]
    for i in range(used, used + n_pts):
        t = d.leaf_face[i]
        d.leaf_next[i] = d.attach_head[t]
        d.attach_head[t] = i
    d.state[_ST_LEAVES] = used + n_pts

    for r in range(count):
        t = d.ring[r]
        if d.tri_alive[t] != 0:
            _grid_update(d, GRID_INSERT, t)
            idx = d.tri[t]
            for k in range(3):
                d.dirty[idx[k]] = 1
    d.state[_ST_COLLAPSES] = d.state[_ST_COLLAPSES] + 1


@wp.func
def _push(d: _Data, cost: wp.float64, a: int, b: int):
    if not heap_push(d.heap, cost, a, b, d.version[a], d.version[b]):
        # out of room: retry in the next pass
        d.dirty[a] = 1
        d.dirty[b] = 1


@wp.func
def _push_vertex_edges(d: _Data, v: int):
    # evaluating overwrites d.ring, so collect the neighbours in d.pts first
    stamp = _next_stamp(d)
    n = int(0)
    c = d.vert_head[v]
    while c >= 0:
        idx = d.tri[c // 3]
        for k in range(3):
            u = idx[k]
            if u != v and d.vert_mark[u] != stamp:
                d.vert_mark[u] = stamp
                d.pts[n] = u
                n += 1
        c = d.corner_next[c]
    for i in range(n):
        u = d.pts[i]
        ok, _keep, _x, cost, _count, _s = _evaluate(d, v, u)
        if ok:
            _push(d, cost, v, u)


@wp.kernel(enable_backward=False)
def _seed_kernel(d: _Data, only_dirty: int):
    """Push every edge (or every edge with a dirty vertex) onto the empty heap."""
    d.heap.size[0] = 0
    for t in range(d.tri.shape[0]):
        if d.tri_alive[t] == 0:
            continue
        idx = d.tri[t]
        for k in range(3):
            u = idx[k]
            w = idx[(k + 1) % 3]
            if u > w:
                continue  # each manifold edge appears once with u < w
            if only_dirty != 0 and d.dirty[u] == 0 and d.dirty[w] == 0:
                continue
            ok, _keep, _x, cost, _count, _s = _evaluate(d, u, w)
            if ok:
                _push(d, cost, u, w)
    for v in range(d.dirty.shape[0]):
        d.dirty[v] = 0


@wp.kernel(enable_backward=False)
def _collapse_kernel(d: _Data):
    d.state[_ST_STATUS] = _STATUS_DONE
    while d.heap.size[0] > 0:
        if d.state[_ST_COLLAPSES] >= d.state[_ST_REBUILD_AT]:
            d.state[_ST_STATUS] = _STATUS_REBUILD_GRID  # faces have grown: coarser grid
            return
        cost0, a, b, va, vb = heap_pop(d.heap)
        if d.vert_alive[a] == 0 or d.vert_alive[b] == 0 or d.version[a] != va or d.version[b] != vb:
            continue
        ok, keep, x, cost, count, stamp = _evaluate(d, a, b)
        if not ok:
            continue
        # the neighbourhood changed since the push: re-queue if it is no longer the cheapest
        if d.heap.size[0] > 0 and cost > d.heap.cost[0] and cost > cost0:
            _push(d, cost, a, b)
            continue
        valid, n_pts, s_x = _validate(d, a, b, keep, x, count, stamp)
        if d.state[_ST_STATUS] == _STATUS_GROW_LEAVES:
            _push(d, cost, a, b)
            return
        if not valid:
            continue
        if not grid_has_room(d.grid, d.state[_ST_NEEDED]):
            _push(d, cost, a, b)
            d.state[_ST_STATUS] = _STATUS_REBUILD_GRID
            return
        _commit(d, a, b, keep, x, s_x, count, n_pts)
        _push_vertex_edges(d, keep)
    d.state[_ST_STATUS] = _STATUS_DONE


@wp.kernel(enable_backward=False)
def _lock_fans_kernel(d: _Data):
    """Lock vertices whose triangles do not form a single fan (non-manifold vertices)."""
    v = wp.tid()
    if d.locked[v] != 0 or d.vert_head[v] < 0:
        return
    deg = _valence(d, v)
    start = d.vert_head[v] // 3
    cur = start
    steps = int(0)
    while True:
        idx = d.tri[cur]
        u = idx[0]
        if idx[0] == v:
            u = idx[1]
        elif idx[1] == v:
            u = idx[2]
        nxt = int(-1)
        c = d.vert_head[v]
        while c >= 0:
            t2 = c // 3
            if t2 != cur and _contains(d.tri[t2], u):
                nxt = t2
            c = d.corner_next[c]
        steps += 1
        if nxt < 0 or nxt == start or steps > deg:
            break
        cur = nxt
    if steps != deg:
        d.locked[v] = 1


@wp.kernel(enable_backward=False)
def _rebuild_leaves_kernel(
    d: _Data,
    leaf_a: wp.array[wp.vec3d],
    leaf_b: wp.array[wp.vec3d],
    leaf_c: wp.array[wp.vec3d],
    leaf_face: wp.array[wp.int32],
    result: wp.array[wp.int32],
):
    """Cover the original triangles anew with leaves of the current faces (found in the grid), so
    that the leaves follow the current mesh instead of all faces it had on the way.

    The same rules as in _validate: a leaf is within max_dist of its face by convexity, or at the
    floor by the Lipschitz bound, attached to the faces nearest to its corners. result[0] is the
    number of leaves; result[1] is 1 if the arrays are too small and 2 if a piece cannot be proved
    (the old leaves stay valid then).
    """
    eps = d.max_dist
    eps_sq = eps * eps
    floor_sq = _FLOOR_SQ * eps_sq
    k = int(0)
    result[1] = 0
    for t in range(d.orig_tri.shape[0]):
        o = d.orig_tri[t]
        d.leaf_stack[0] = d.orig_pos[o[0]]
        d.leaf_stack[1] = d.orig_pos[o[1]]
        d.leaf_stack[2] = d.orig_pos[o[2]]
        n = int(1)
        while n > 0:
            n -= 1
            q0 = d.leaf_stack[3 * n]
            q1 = d.leaf_stack[3 * n + 1]
            q2 = d.leaf_stack[3 * n + 2]
            if k + 3 > leaf_face.shape[0]:
                result[1] = 1
                return
            f = grid_cover(d.grid, q0, q1, q2, eps_sq, d.pos, d.tri, d.tri_alive, d.tri_tested, _next_stamp(d))
            if f >= 0:
                leaf_a[k] = q0
                leaf_b[k] = q1
                leaf_c[k] = q2
                leaf_face[k] = f
                k += 1
                continue
            l01 = wp.length_sq(q1 - q0)
            l12 = wp.length_sq(q2 - q1)
            l20 = wp.length_sq(q0 - q2)
            lmax = wp.max(wp.max(l01, l12), l20)
            if lmax > floor_sq:
                if n + 2 > _MAX_STACK:
                    result[1] = 2
                    return
                if l12 > l01 and l12 >= l20:
                    tq = q0
                    q0 = q1
                    q1 = q2
                    q2 = tq
                elif l20 > l01:
                    tq = q2
                    q2 = q1
                    q1 = q0
                    q0 = tq
                m = wp.float64(0.5) * (q0 + q1)
                d.leaf_stack[3 * n] = q0
                d.leaf_stack[3 * n + 1] = m
                d.leaf_stack[3 * n + 2] = q2
                d.leaf_stack[3 * n + 3] = m
                d.leaf_stack[3 * n + 4] = q1
                d.leaf_stack[3 * n + 5] = q2
                n += 2
                continue
            f0, d0 = grid_closest(d.grid, q0, eps_sq, d.pos, d.tri, d.tri_alive, d.tri_tested, _next_stamp(d))
            f1, d1 = grid_closest(d.grid, q1, eps_sq, d.pos, d.tri, d.tri_alive, d.tri_tested, _next_stamp(d))
            f2, d2 = grid_closest(d.grid, q2, eps_sq, d.pos, d.tri, d.tri_alive, d.tri_tested, _next_stamp(d))
            if f0 < 0 or f1 < 0 or f2 < 0:
                result[1] = 2
                return
            if wp.sqrt(wp.max(wp.max(d0, d1), d2)) + wp.sqrt(lmax / wp.float64(3.0)) > eps:
                result[1] = 2
                return
            for c in range(3):
                f = f0
                if c == 1:
                    if f1 == f0:
                        continue
                    f = f1
                elif c == 2:
                    if f2 == f0 or f2 == f1:
                        continue
                    f = f2
                leaf_a[k] = q0
                leaf_b[k] = q1
                leaf_c[k] = q2
                leaf_face[k] = f
                k += 1
    result[0] = k


# ---------------------------------------------------------------------------
# host driver


def remesh_simplify(
    vertices: np.ndarray,
    faces: np.ndarray,
    max_distance: float,
    *,
    bound: BoundMode = "none",
) -> tuple[np.ndarray, np.ndarray]:
    """Simplify a triangle mesh while keeping it within ``max_distance`` of the original.

    See :func:`newton.utils.remesh_mesh` (method ``"simplify"``) for the user-facing description.

    Args:
        vertices: Vertex positions, shape (N, 3).
        faces: Triangle vertex indices, shape (M, 3) or (3*M,).
        max_distance: Maximum distance between the simplified and the original surface. Rounding
            float64 input to float32 counts against it.
        bound: ``"none"``, ``"outer"`` (the volume enclosed by the result contains the input's), or
            ``"inner"`` (it is contained in the input's).

    Returns:
        (vertices, faces) as float32 (N', 3) and int32 (M', 3) arrays.

    Raises:
        ValueError: For invalid arguments, and for vertices that are not exact in float32 when
            their rounding alone exceeds ``max_distance``, merges corners of a face, or is combined
            with ``bound="outer"`` or ``"inner"``.
    """
    if bound not in _BOUND_SIGN:
        raise ValueError(f"bound must be one of {tuple(_BOUND_SIGN)}, got {bound!r}")
    if not 0.0 < max_distance < np.inf:
        raise ValueError(f"max_distance must be positive and finite, got {max_distance}")
    vertices = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    faces = np.asarray(faces).reshape(-1, 3)
    if len(faces) == 0:
        return vertices.astype(np.float32), faces.astype(np.int32)
    if not np.issubdtype(faces.dtype, np.integer):
        raise ValueError(f"faces must hold integer indices, got {faces.dtype}")
    faces = faces.astype(np.int64)
    if faces.min() < 0 or faces.max() >= len(vertices):
        raise ValueError(f"face indices must lie in [0, {len(vertices)}), got [{faces.min()}, {faces.max()}]")
    if not np.isfinite(vertices[faces]).all():
        raise ValueError("vertices referenced by faces must be finite")

    # work on the float32 positions that will be returned, so that no check is undone by rounding.
    # Rounding moves every surface point by at most the largest vertex shift, which is counted
    # against the budget so that the distance bound holds for the input as given. Containment and
    # faces that rounding makes degenerate cannot be accounted for this way, so those are refused.
    rounded = vertices.astype(np.float32).astype(np.float64)
    used = np.unique(faces)
    shift = float(np.linalg.norm(rounded[used] - vertices[used], axis=1).max())
    if shift > 0.0:
        hint = "; round the vertices to float32 first to simplify the rounded mesh instead"
        if shift >= max_distance:
            raise ValueError(
                f"max_distance {max_distance} does not exceed the float32 rounding of the input ({shift:.3g})" + hint
            )
        if bound != "none":
            raise ValueError(f"bound={bound!r} needs float32 vertices, since rounding can break containment" + hint)
        exact = np.unique(vertices[used], axis=0, return_inverse=True)[1].reshape(-1)
        near = np.unique(rounded[used], axis=0, return_inverse=True)[1].reshape(-1)
        ids = np.searchsorted(used, faces)
        if np.count_nonzero(exact[ids] != exact[ids[:, [1, 2, 0]]]) != np.count_nonzero(
            near[ids] != near[ids[:, [1, 2, 0]]]
        ):
            raise ValueError("rounding the vertices to float32 merges corners of a face" + hint)
    budget = float(max_distance) - shift
    pos, faces = preprocess.weld(rounded, faces)
    pos32 = pos.astype(np.float32)
    if len(faces) == 0:
        return pos32, faces.astype(np.int32)
    center = 0.5 * (pos.min(axis=0) + pos.max(axis=0))
    pos = pos - center  # better float32 precision in the BVH
    nv, m = len(pos), len(faces)
    scale = float(np.abs(pos).max()) or 1.0
    quad_a, quad_b, quad_c = preprocess.vertex_quadrics(pos, faces)
    vert_head, corner_next = preprocess.corner_lists(faces, nv)

    with wp.ScopedDevice("cpu"):
        orig_mesh = wp.Mesh(
            points=wp.array(pos.astype(np.float32), dtype=wp.vec3),
            indices=wp.array(faces.astype(np.int32).reshape(-1), dtype=wp.int32),
        )
        d = _Data()
        d.pos = wp.array(pos, dtype=wp.vec3d)
        d.out = wp.array(np.vstack([pos32, np.zeros((1, 3), np.float32)]), dtype=wp.vec3)
        d.tri = wp.array(faces.astype(np.int32), dtype=wp.vec3i)
        d.tri_alive = wp.ones(m, dtype=wp.int32)
        d.vert_alive = wp.ones(nv, dtype=wp.int32)
        d.locked = wp.array(preprocess.locked_vertices(faces, nv), dtype=wp.int32)
        d.vert_dist = wp.zeros(nv, dtype=wp.float64)
        d.vert_face = wp.array(vert_head // 3, dtype=wp.int32)
        d.version = wp.zeros(nv, dtype=wp.int32)
        d.dirty = wp.zeros(nv, dtype=wp.int32)
        d.quad_a = wp.array(quad_a, dtype=wp.mat33d)
        d.quad_b = wp.array(quad_b, dtype=wp.vec3d)
        d.quad_c = wp.array(quad_c, dtype=wp.float64)
        d.vert_head = wp.array(vert_head, dtype=wp.int32)
        d.corner_next = wp.array(corner_next, dtype=wp.int32)
        d.orig_mesh = orig_mesh.id
        d.orig_pos = wp.array(pos, dtype=wp.vec3d)
        d.orig_tri = wp.array(faces.astype(np.int32), dtype=wp.vec3i)
        # a full heap defers candidates to the next pass
        d.heap = heap_create(4 * m + 1024)
        d.tri_mark = wp.zeros(m, dtype=wp.int32)
        d.tri_tested = wp.zeros(m, dtype=wp.int32)
        d.vert_mark = wp.zeros(nv, dtype=wp.int32)
        d.ring = wp.zeros(_MAX_RING, dtype=wp.int32)
        d.plane_n = wp.zeros(_MAX_PLANES, dtype=wp.vec3d)
        d.plane_d = wp.zeros(_MAX_PLANES, dtype=wp.float64)
        d.pts = wp.zeros(nv, dtype=wp.int32)
        d.leaf_stack = wp.zeros(3 * _MAX_STACK, dtype=wp.vec3d)
        d.fan = wp.zeros(5 * _MAX_RING, dtype=wp.vec3d)
        d.stack = wp.zeros(4 * _MAX_STACK, dtype=wp.vec3d)
        d.stack_face = wp.zeros(_MAX_STACK, dtype=wp.vec3i)
        d.state = wp.zeros(_STATE_SIZE, dtype=wp.int32)
        d.center = wp.vec3d(*center)
        d.max_dist = budget
        d.tol = 1.0e-9 * scale
        d.tol_surface = 1.0e-6 * scale
        d.bound = _BOUND_SIGN[bound]

        wp.launch(_lock_fans_kernel, dim=nv, inputs=[d])

        # CPU arrays share memory with these NumPy views
        state = d.state.numpy()
        tri_alive = d.tri_alive.numpy()
        tri_np = d.tri.numpy()
        pos_np = d.pos.numpy()
        grid_origin = pos.min(axis=0) - budget
        grid_extent = float((pos.max(axis=0) - pos.min(axis=0)).max()) + 2.0 * budget

        def set_leaves(a, b, c, face, capacity):
            # each original triangle starts as one leaf, attached to itself
            d.leaf_a = wp.zeros(capacity, dtype=wp.vec3d)
            d.leaf_b = wp.zeros(capacity, dtype=wp.vec3d)
            d.leaf_c = wp.zeros(capacity, dtype=wp.vec3d)
            d.leaf_face = wp.full(capacity, -1, dtype=wp.int32)
            n = len(face)
            d.leaf_a.numpy()[:n] = a
            d.leaf_b.numpy()[:n] = b
            d.leaf_c.numpy()[:n] = c
            d.leaf_face.numpy()[:n] = face
            head, nxt = preprocess.attachments(face, m)
            d.attach_head = wp.array(head, dtype=wp.int32)
            d.leaf_next = wp.zeros(capacity, dtype=wp.int32)
            d.leaf_next.numpy()[:n] = nxt
            state[_ST_LEAVES] = n

        last_grow = [-1]
        result = wp.zeros(2, dtype=wp.int32)

        def rebuild_leaves():
            # cover the original anew with leaves of the current faces; on failure keep the old ones
            size = min(max(2 * int(state[_ST_LEAVES]), m + 1024), max_leaves)
            while True:
                a = wp.empty(size, dtype=wp.vec3d)
                b = wp.empty(size, dtype=wp.vec3d)
                c = wp.empty(size, dtype=wp.vec3d)
                face = wp.empty(size, dtype=wp.int32)
                wp.launch(_rebuild_leaves_kernel, dim=1, inputs=[d, a, b, c, face, result])
                status = int(result.numpy()[1])
                if status == 0:
                    k = int(result.numpy()[0])
                    return a.numpy()[:k], b.numpy()[:k], c.numpy()[:k], face.numpy()[:k]
                if status == 2 or size >= max_leaves:
                    return None
                size = min(2 * size, max_leaves)

        def grow_leaves():
            # Drop the dead leaves; double the pool (up to the cap) if it is still more than half full, or
            # if the last growth made no room for a single collapse. At the cap, rebuild the leaves from the
            # current mesh instead, which also drops the splits left by faces it no longer has.
            n = int(state[_ST_LEAVES])
            live = np.flatnonzero(d.leaf_face.numpy()[:n] >= 0)
            leaves = tuple(x.numpy()[live] for x in (d.leaf_a, d.leaf_b, d.leaf_c, d.leaf_face))
            capacity = len(d.leaf_face)
            stalled = last_grow[0] == int(state[_ST_COLLAPSES])
            last_grow[0] = int(state[_ST_COLLAPSES])
            if 2 * len(live) > capacity or stalled:
                if capacity < max_leaves:
                    capacity = min(2 * capacity, max_leaves)
                else:
                    t_rebuild = time.perf_counter()
                    rebuilt = rebuild_leaves()
                    logger.debug(
                        "leaves: %d live, rebuilt to %s in %.3f s",
                        len(live),
                        "-" if rebuilt is None else len(rebuilt[3]),
                        time.perf_counter() - t_rebuild,
                    )
                    if rebuilt is not None:
                        leaves = rebuilt
                    if stalled or 8 * len(leaves[3]) > 7 * capacity:
                        # still nearly full: reject collapses that need leaves until the next pass
                        state[_ST_LEAVES_FULL] = 1
            set_leaves(*leaves, max(capacity, len(leaves[3]) + 1024))

        # about 80 bytes per leaf
        max_leaves = 32 * m + (1 << 20)
        set_leaves(pos[faces[:, 0]], pos[faces[:, 1]], pos[faces[:, 2]], np.arange(m), 4 * m + 1024)

        def build_grid(slack=4):
            alive = tri_np[tri_alive != 0]
            edges = np.linalg.norm(pos_np[alive] - pos_np[alive[:, [1, 2, 0]]], axis=2)
            cell = max(float(edges.mean()), float(edges.max()) / 64.0, 1.0e-12 * scale)
            d.grid = grid_create(d.pos, d.tri, d.tri_alive, grid_origin, cell, slack, grid_extent)
            # rebuild with a coarser cell once an eighth of the triangles are gone
            state[_ST_REBUILD_AT] = int(state[_ST_COLLAPSES]) + max(len(alive) // 8, 64)

        only_dirty = 0
        while True:
            t_pass = time.perf_counter()
            before = int(state[_ST_COLLAPSES])
            build_grid()
            if state[_ST_LEAVES_FULL]:
                state[_ST_LEAVES_FULL] = 0
                grow_leaves()
            wp.launch(_seed_kernel, dim=1, inputs=[d, only_dirty])
            only_dirty = 1
            rebuilds = 0
            slack = 4
            rebuilt_at = -1
            while True:
                wp.launch(_collapse_kernel, dim=1, inputs=[d])
                if state[_ST_STATUS] == _STATUS_REBUILD_GRID:
                    rebuilds += 1
                    # a fresh grid without room for the next candidate: grow it until it fits
                    stuck = rebuilt_at == int(state[_ST_COLLAPSES])
                    slack = 2 * slack if stuck else 4
                    if slack > 1 << 12:
                        raise RuntimeError("remesh_simplify: a collapse needs more grid cells than can be allocated")
                    rebuilt_at = int(state[_ST_COLLAPSES])
                    build_grid(slack)
                elif state[_ST_STATUS] == _STATUS_GROW_LEAVES:
                    grow_leaves()
                else:
                    break
            logger.debug(
                "simplify pass: %d collapses, %d grid rebuilds, %.3f s",
                int(state[_ST_COLLAPSES]) - before,
                rebuilds,
                time.perf_counter() - t_pass,
            )
            if int(state[_ST_COLLAPSES]) == before:
                break

        out_faces = tri_np[tri_alive != 0].astype(np.int64)
    used = np.unique(out_faces)
    remap = np.full(nv, -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    # bit-exact: unmoved vertices keep their input values, moved ones the validated float32 values
    out_pos = d.out.numpy()[used]
    return out_pos, remap[out_faces].astype(np.int32)
