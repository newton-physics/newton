# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Vertex placement for an edge collapse: a quadric minimized subject to half-space constraints.

Gaschler et al., "The Bounding Mesh Algorithm", Sec. 3.4: active sets of up to three planes are
enumerated. The objective is the quadric plus a small pull towards the edge midpoint, and the
search returns the first candidate that satisfies all planes within a tolerance. That point is
feasible, which is all the guarantees need, but not necessarily the constrained minimum.
"""

import warp as wp


@wp.func
def quadric_eval(a: wp.mat33d, b: wp.vec3d, c: wp.float64, x: wp.vec3d):
    """Quadric error x^T A x + 2 b^T x + c."""
    return wp.dot(x, a * x) + wp.float64(2.0) * wp.dot(b, x) + c


@wp.func
def feasible(plane_n: wp.array[wp.vec3d], plane_d: wp.array[wp.float64], k: int, tol: wp.float64, x: wp.vec3d):
    """x lies on the positive side n.x + d >= -tol of the first k planes."""
    for i in range(k):
        if wp.dot(plane_n[i], x) + plane_d[i] < -tol:
            return False
    return True


@wp.func
def _active_set_point(
    plane_n: wp.array[wp.vec3d],
    plane_d: wp.array[wp.float64],
    ainv: wp.mat33d,
    x0: wp.vec3d,
    m: int,
    i0: int,
    i1: int,
    i2: int,
):
    """Minimizer with planes i0..i(m-1) active. Returns (ok, x); ok also requires multipliers >= 0."""
    n = wp.mat33d()
    r = wp.vec3d()
    for c in range(3):
        idx = i0
        if c == 1:
            idx = i1
        elif c == 2:
            idx = i2
        if c < m:
            pn = plane_n[idx]
            n[0, c] = pn[0]
            n[1, c] = pn[1]
            n[2, c] = pn[2]
            r[c] = -(plane_d[idx] + wp.dot(pn, x0))
    s = wp.transpose(n) * ainv * n
    for c in range(3):
        if c >= m:
            s[c, c] = wp.float64(1.0)
    det = wp.determinant(s)
    if wp.abs(det) <= wp.float64(1.0e-10) * s[0, 0] * s[1, 1] * s[2, 2]:
        return False, x0
    mu = wp.inverse(s) * r
    for c in range(3):
        if c < m and mu[c] < wp.float64(0.0):
            return False, x0
    return True, x0 + ainv * (n * mu)


@wp.func
def place(
    a: wp.mat33d,
    b: wp.vec3d,
    mid: wp.vec3d,
    plane_n: wp.array[wp.vec3d],
    plane_d: wp.array[wp.float64],
    k: int,
    tol: wp.float64,
):
    """Place a vertex by the quadric (a, b) subject to the first k planes. Returns (ok, x).

    The objective adds a small pull ``w |x - mid|^2`` towards ``mid``, which regularizes flat and
    ridge configurations where the quadric alone has no unique minimizer. Candidates are tried in
    order: the unconstrained minimizer, then with one, two, and three planes active; the first that
    satisfies all k planes within ``tol`` is returned. It is feasible but not necessarily the
    constrained optimum, which only affects collapse order, not the guarantees.
    """
    w = wp.float64(1.0e-6) * (a[0, 0] + a[1, 1] + a[2, 2]) + wp.float64(1.0e-12)
    ainv = wp.inverse(a + wp.identity(3, dtype=wp.float64) * w)
    x0 = -(ainv * (b - mid * w))
    if feasible(plane_n, plane_d, k, tol, x0):
        return True, x0
    for i in range(k):
        ok, x = _active_set_point(plane_n, plane_d, ainv, x0, 1, i, 0, 0)
        if ok and feasible(plane_n, plane_d, k, tol, x):
            return True, x
    for i in range(k):
        for j in range(i + 1, k):
            ok, x = _active_set_point(plane_n, plane_d, ainv, x0, 2, i, j, 0)
            if ok and feasible(plane_n, plane_d, k, tol, x):
                return True, x
    for i in range(k):
        for j in range(i + 1, k):
            for l in range(j + 1, k):
                ok, x = _active_set_point(plane_n, plane_d, ainv, x0, 3, i, j, l)
                if ok and feasible(plane_n, plane_d, k, tol, x):
                    return True, x
    return False, x0
