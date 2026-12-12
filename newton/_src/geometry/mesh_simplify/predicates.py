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
def _drop(p: wp.vec3d, ax: int):
    """Project p onto the coordinate plane orthogonal to axis ax."""
    if ax == 0:
        return wp.vec2d(p[1], p[2])
    if ax == 1:
        return wp.vec2d(p[2], p[0])
    return wp.vec2d(p[0], p[1])


@wp.func
def _cross2(a: wp.vec2d, b: wp.vec2d):
    return a[0] * b[1] - a[1] * b[0]


@wp.func
def _separates(p0: wp.vec2d, p1: wp.vec2d, p2: wp.vec2d, q0: wp.vec2d, q1: wp.vec2d, q2: wp.vec2d):
    """An edge line of (p0, p1, p2) strictly separates it from (q0, q1, q2)."""
    for i in range(3):
        a = p0
        b = p1
        c = p2
        if i == 1:
            a = p1
            b = p2
            c = p0
        elif i == 2:
            a = p2
            b = p0
            c = p1
        e = b - a
        sc = _cross2(e, c - a)
        s0 = _cross2(e, q0 - a) * sc
        s1 = _cross2(e, q1 - a) * sc
        s2 = _cross2(e, q2 - a) * sc
        if s0 < wp.float64(0.0) and s1 < wp.float64(0.0) and s2 < wp.float64(0.0):
            return True
    return False


@wp.func
def _ray_in_wedge(u0: wp.vec2d, u1: wp.vec2d, v: wp.vec2d):
    """Unit direction v lies in the closed wedge spanned by unit directions u0, u1 (angle < pi)."""
    sg = wp.sign(_cross2(u0, u1))
    tol = wp.float64(-1.0e-12)
    return _cross2(u0, v) * sg >= tol and _cross2(v, u1) * sg >= tol and wp.dot(v, u0 + u1) > wp.float64(0.0)


@wp.func
def _coplanar_overlap(
    shared: int,
    sa: int,
    sb: int,
    a0: wp.vec3d,
    a1: wp.vec3d,
    a2: wp.vec3d,
    b0: wp.vec3d,
    b1: wp.vec3d,
    b2: wp.vec3d,
):
    """Coplanar triangles overlap in more than their shared vertices.

    Tested in 2D: by separating axes without shared vertices, by the corner wedges at one shared
    vertex, and by the sides of the opposite vertices across a shared edge.
    """
    n = wp.cross(a1 - a0, a2 - a0)
    ax = 0
    if wp.abs(n[1]) > wp.abs(n[ax]):
        ax = 1
    if wp.abs(n[2]) > wp.abs(n[ax]):
        ax = 2
    p0 = _drop(a0, ax)
    p1 = _drop(a1, ax)
    p2 = _drop(a2, ax)
    q0 = _drop(b0, ax)
    q1 = _drop(b1, ax)
    q2 = _drop(b2, ax)
    if shared == 0:
        return not (_separates(p0, p1, p2, q0, q1, q2) or _separates(q0, q1, q2, p0, p1, p2))
    if shared == 1:
        # each triangle lies in the wedge of its corner at the shared vertex
        pa = p0
        u0 = p1
        u1 = p2
        if sa == 1:
            pa = p1
            u0 = p2
            u1 = p0
        elif sa == 2:
            pa = p2
            u0 = p0
            u1 = p1
        v0 = q1
        v1 = q2
        if sb == 1:
            v0 = q2
            v1 = q0
        elif sb == 2:
            v0 = q0
            v1 = q1
        u0 = wp.normalize(u0 - pa)
        u1 = wp.normalize(u1 - pa)
        v0 = wp.normalize(v0 - pa)
        v1 = wp.normalize(v1 - pa)
        return (
            _ray_in_wedge(u0, u1, v0)
            or _ray_in_wedge(u0, u1, v1)
            or _ray_in_wedge(v0, v1, u0)
            or _ray_in_wedge(v0, v1, u1)
        )
    # shared edge: overlap iff the opposite vertices lie strictly on the same side
    ca = p0
    ea = p1
    eb = p2
    if sa == 1:
        ca = p1
        ea = p2
        eb = p0
    elif sa == 2:
        ca = p2
        ea = p0
        eb = p1
    cb = q0
    for j in range(3):
        if j == 1:
            cb = q1
        elif j == 2:
            cb = q2
        if wp.length_sq(cb - ea) > wp.float64(0.0) and wp.length_sq(cb - eb) > wp.float64(0.0):
            break
    e = eb - ea
    return _cross2(e, ca - ea) * _cross2(e, cb - ea) > wp.float64(0.0)


@wp.func
def _coplanar(a0: wp.vec3d, a1: wp.vec3d, a2: wp.vec3d, b0: wp.vec3d, b1: wp.vec3d, b2: wp.vec3d):
    """All corners lie in one plane up to a relative tolerance."""
    n = wp.cross(a1 - a0, a2 - a0)
    ln = wp.length(n)
    size = wp.max(wp.max(wp.length(a1 - a0), wp.length(a2 - a0)), wp.max(wp.length(b1 - b0), wp.length(b2 - b0)))
    if ln <= wp.float64(0.0) or size <= wp.float64(0.0):
        return False
    tol = wp.float64(1.0e-9) * size * ln
    return wp.abs(wp.dot(n, b0 - a0)) <= tol and wp.abs(wp.dot(n, b1 - a0)) <= tol and wp.abs(wp.dot(n, b2 - a0)) <= tol


@wp.func
def tris_intersect(
    ia: wp.vec3i, a0: wp.vec3d, a1: wp.vec3d, a2: wp.vec3d, ib: wp.vec3i, b0: wp.vec3d, b1: wp.vec3d, b2: wp.vec3d
):
    """Triangles with vertex indices ia and ib intersect, ignoring contact through shared vertices.

    Triangles sharing an edge intersect only if they are coplanar and fold onto each other; with
    one shared vertex only the edges opposite it are tested, plus the corner wedges if coplanar.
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
    if shared >= 3:
        return False
    if shared == 2:
        # sa marks a shared corner of a; use the corner of a that is not shared
        for i in range(3):
            if ia[i] != ib[0] and ia[i] != ib[1] and ia[i] != ib[2]:
                sa = i
    if _coplanar(a0, a1, a2, b0, b1, b2) and _coplanar_overlap(shared, sa, sb, a0, a1, a2, b0, b1, b2):
        return True
    if shared == 2:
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
