# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Double-precision geometric predicates for mesh simplification."""

import warp as wp


@wp.func
def dist_sq_point_tri(p: wp.vec3d, a: wp.vec3d, b: wp.vec3d, c: wp.vec3d):
    """Squared distance from point p to triangle (a, b, c).

    Ericson, Real-Time Collision Detection, Sec. 5.1.5.
    """
    ab = b - a
    ac = c - a
    ap = p - a
    d1 = wp.dot(ab, ap)
    d2 = wp.dot(ac, ap)
    if d1 <= wp.float64(0.0) and d2 <= wp.float64(0.0):
        return wp.length_sq(ap)
    bp = p - b
    d3 = wp.dot(ab, bp)
    d4 = wp.dot(ac, bp)
    if d3 >= wp.float64(0.0) and d4 <= d3:
        return wp.length_sq(bp)
    vc = d1 * d4 - d3 * d2
    if vc <= wp.float64(0.0) and d1 >= wp.float64(0.0) and d3 <= wp.float64(0.0):
        v = d1 / (d1 - d3)
        return wp.length_sq(ap - v * ab)
    cp = p - c
    d5 = wp.dot(ab, cp)
    d6 = wp.dot(ac, cp)
    if d6 >= wp.float64(0.0) and d5 <= d6:
        return wp.length_sq(cp)
    vb = d5 * d2 - d1 * d6
    if vb <= wp.float64(0.0) and d2 >= wp.float64(0.0) and d6 <= wp.float64(0.0):
        w = d2 / (d2 - d6)
        return wp.length_sq(ap - w * ac)
    va = d3 * d6 - d5 * d4
    if va <= wp.float64(0.0) and (d4 - d3) >= wp.float64(0.0) and (d5 - d6) >= wp.float64(0.0):
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        return wp.length_sq(bp - w * (c - b))
    denom = wp.float64(1.0) / (va + vb + vc)
    v = vb * denom
    w = vc * denom
    return wp.length_sq(ap - ab * v - ac * w)


@wp.func
def seg_hits_tri(p: wp.vec3d, q: wp.vec3d, a: wp.vec3d, b: wp.vec3d, c: wp.vec3d):
    """Segment (p, q) touches triangle (a, b, c); coplanar configurations count as no hit.

    Moeller-Trumbore with a slightly inflated triangle, so touching counts as a hit.
    """
    e1 = b - a
    e2 = c - a
    dvec = q - p
    pv = wp.cross(dvec, e2)
    det = wp.dot(e1, pv)
    scale = wp.length(e1) * wp.length(e2) * wp.length(dvec)
    if wp.abs(det) <= wp.float64(1.0e-12) * scale:
        return False
    inv = wp.float64(1.0) / det
    tv = p - a
    u = wp.dot(tv, pv) * inv
    eps = wp.float64(1.0e-9)
    if u < -eps or u > wp.float64(1.0) + eps:
        return False
    qv = wp.cross(tv, e1)
    v = wp.dot(dvec, qv) * inv
    if v < -eps or u + v > wp.float64(1.0) + eps:
        return False
    t = wp.dot(e2, qv) * inv
    return t >= -eps and t <= wp.float64(1.0) + eps


@wp.func
def _opposite_edge(i: int, p0: wp.vec3d, p1: wp.vec3d, p2: wp.vec3d):
    if i == 0:
        return p1, p2
    if i == 1:
        return p2, p0
    return p0, p1


@wp.func
def tris_intersect(
    ia: wp.vec3i, a0: wp.vec3d, a1: wp.vec3d, a2: wp.vec3d, ib: wp.vec3i, b0: wp.vec3d, b1: wp.vec3d, b2: wp.vec3d
):
    """Triangles with vertex indices ia and ib intersect, ignoring contact through shared vertices.

    Triangles sharing an edge are never reported; with one shared vertex only the edges opposite it
    are tested.
    """
    shared = int(0)
    sa = int(-1)
    sb = int(-1)
    for i in range(3):
        for j in range(3):
            if ia[i] == ib[j]:
                shared += 1
                sa = i
                sb = j
    if shared >= 2:
        return False
    if shared == 1:
        pa, pb = _opposite_edge(sa, a0, a1, a2)
        if seg_hits_tri(pa, pb, b0, b1, b2):
            return True
        qa, qb = _opposite_edge(sb, b0, b1, b2)
        return seg_hits_tri(qa, qb, a0, a1, a2)
    if seg_hits_tri(a0, a1, b0, b1, b2) or seg_hits_tri(a1, a2, b0, b1, b2) or seg_hits_tri(a2, a0, b0, b1, b2):
        return True
    return seg_hits_tri(b0, b1, a0, a1, a2) or seg_hits_tri(b1, b2, a0, a1, a2) or seg_hits_tri(b2, b0, a0, a1, a2)
