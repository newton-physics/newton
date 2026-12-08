# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Tests for distance-bounded mesh simplification (``remesh(..., method="simplify")``)."""

import unittest

import numpy as np
import warp as wp

import newton
from newton._src.geometry.mesh_simplify import preprocess
from newton._src.geometry.mesh_simplify.collapse import _split_within
from newton._src.geometry.mesh_simplify.grid import (
    GRID_INSERT,
    GRID_QUERY,
    GRID_REMOVE,
    TriangleGrid,
    grid_any_closer,
    grid_create,
    grid_visit,
)
from newton._src.geometry.mesh_simplify.heap import EdgeHeap, heap_create, heap_pop, heap_push
from newton._src.geometry.mesh_simplify.placement import place
from newton._src.geometry.mesh_simplify.predicates import dist_sq_point_tri, tris_intersect
from newton._src.geometry.utils import remesh


def _f32(pos):
    """Positions rounded to float32, so that the input is exact for the float32 simplifier."""
    return np.asarray(pos, dtype=np.float32).astype(np.float64)


def _torus(major=1.0, minor=0.3, nu=96, nv=32):
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, nu, endpoint=False), np.linspace(0, 2 * np.pi, nv, endpoint=False))
    pos = np.stack(
        [(major + minor * np.cos(v)) * np.cos(u), (major + minor * np.cos(v)) * np.sin(u), minor * np.sin(v)], -1
    ).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(nu), np.arange(nv))
    a = j * nu + i
    b = j * nu + (i + 1) % nu
    c = ((j + 1) % nv) * nu + (i + 1) % nu
    d = ((j + 1) % nv) * nu + i
    faces = np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)])
    return _f32(pos), faces


def _cube(n=12):
    """Closed unit cube with n x n quads per side and outward winding."""
    t = np.linspace(-0.5, 0.5, n + 1)
    pos, faces = [], []
    for axis in range(3):
        for sign in (-1.0, 1.0):
            uu, vv = np.meshgrid(t, t, indexing="ij")
            p = np.zeros((n + 1, n + 1, 3))
            p[..., axis] = 0.5 * sign
            p[..., (axis + 1) % 3] = uu
            p[..., (axis + 2) % 3] = vv
            base = sum(len(q) for q in pos)
            idx = base + np.arange((n + 1) ** 2).reshape(n + 1, n + 1)
            a, b, c, d = idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]
            quads = np.stack([a, b, c, d], -1).reshape(-1, 4)
            if sign < 0:
                quads = quads[:, ::-1]
            faces.append(np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]]))
            pos.append(p.reshape(-1, 3))
    pos, inverse = np.unique(np.concatenate(pos), axis=0, return_inverse=True)
    return _f32(pos), inverse.reshape(-1)[np.concatenate(faces)]


def _cylinder(n=64, height=1.0, radius=0.1):
    """Closed cylinder whose sides are long thin triangles, with fans for the caps."""
    a = 2.0 * np.pi * np.arange(n) / n
    ring = radius * np.stack([np.cos(a), np.sin(a)], 1)
    pos = np.vstack([np.c_[ring, np.zeros(n)], np.c_[ring, np.full(n, height)], [[0, 0, 0], [0, 0, height]]])
    i = np.arange(n)
    j = (i + 1) % n
    faces = np.vstack(
        [
            np.c_[i, j, n + j],
            np.c_[i, n + j, n + i],
            np.c_[np.full(n, 2 * n), j, i],
            np.c_[np.full(n, 2 * n + 1), n + i, n + j],
        ]
    )
    return _f32(pos), faces


def _sphere(radius=1.0, offset=(0.0, 0.0, 0.0), n=16):
    """Closed sphere: a subdivided cube projected onto the sphere."""
    v, f = _cube(n)
    return _f32(radius * v / np.linalg.norm(v, axis=1, keepdims=True) + offset), f


def _is_closed_manifold(faces):
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    directed = {tuple(x) for x in e.tolist()}
    return len(directed) == len(e) and all((b, a) in directed for a, b in directed)


def _winding(pts, vertices, faces):
    """Generalized winding numbers of pts with respect to a triangle mesh (van Oosterom-Strackee)."""
    tri = np.asarray(vertices, dtype=np.float64)[faces]
    out = np.empty(len(pts))
    for i, p in enumerate(pts):
        a, b, c = (tri[:, k] - p for k in range(3))
        la, lb, lc = (np.linalg.norm(x, axis=1) for x in (a, b, c))
        num = np.einsum("ij,ij->i", a, np.cross(b, c))
        den = la * lb * lc + np.einsum("ij,ij->i", a, b) * lc + np.einsum("ij,ij->i", b, c) * la
        den += np.einsum("ij,ij->i", c, a) * lb
        out[i] = np.arctan2(num, den).sum() / (2.0 * np.pi)
    return out


def _euler(vertices, faces):
    e = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    return len(np.unique(faces)) - len(np.unique(e, axis=0)) + len(faces)


@wp.kernel
def _closest_kernel(
    mesh: wp.uint64,
    v: wp.array[wp.vec3d],
    f: wp.array[wp.vec3i],
    pts: wp.array[wp.vec3d],
    dist: wp.array[wp.float64],
    sign: wp.array[float],
):
    i = wp.tid()
    q = wp.mesh_query_point_sign_normal(mesh, wp.vec3(pts[i]), 1.0e6)
    sign[i] = q.sign
    # the float32 query can pick a wrong face on long slivers: its exact distance bounds the search
    # radius, and the minimum over all faces within it is exact
    p = pts[i]
    o = f[wp.mesh_query_point_no_sign(mesh, wp.vec3(p), 1.0e6).face]
    best = dist_sq_point_tri(p, v[o[0]], v[o[1]], v[o[2]])
    r = wp.vec3d(1.0, 1.0, 1.0) * (wp.sqrt(best) * wp.float64(1.001) + wp.float64(1.0e-9))
    box = wp.mesh_query_aabb(mesh, wp.vec3(p - r), wp.vec3(p + r))
    t = int(0)
    while wp.mesh_query_aabb_next(box, t):
        o = f[t]
        best = wp.min(best, dist_sq_point_tri(p, v[o[0]], v[o[1]], v[o[2]]))
    dist[i] = wp.sqrt(best)


def _closest(pts, vertices, faces):
    """Distance and side (+1 outside, -1 inside) of pts with respect to a mesh."""
    with wp.ScopedDevice("cpu"):
        vertices = np.asarray(vertices, dtype=np.float64)
        faces = np.asarray(faces, dtype=np.int32).reshape(-1, 3)
        mesh = wp.Mesh(wp.array(vertices.astype(np.float32), dtype=wp.vec3), wp.array(faces.ravel(), dtype=wp.int32))
        dist = wp.zeros(len(pts), dtype=wp.float64)
        sign = wp.zeros(len(pts), dtype=float)
        wp.launch(
            _closest_kernel,
            dim=len(pts),
            inputs=[
                mesh.id,
                wp.array(vertices, dtype=wp.vec3d),
                wp.array(faces, dtype=wp.vec3i),
                wp.array(np.asarray(pts, dtype=np.float64), dtype=wp.vec3d),
                dist,
                sign,
            ],
        )
        return dist.numpy(), sign.numpy()


def _surface_samples(vertices, faces, n=20000, seed=0):
    rng = np.random.default_rng(seed)
    t = rng.integers(0, len(faces), n)
    r = rng.random((n, 2))
    flip = r.sum(1) > 1.0
    r[flip] = 1.0 - r[flip]
    p = vertices[faces[t]]
    return np.vstack([p[:, 0] + r[:, :1] * (p[:, 1] - p[:, 0]) + r[:, 1:] * (p[:, 2] - p[:, 0]), vertices])


@wp.kernel
def _pair_kernel(v: wp.array[wp.vec3d], f: wp.array[wp.vec3i], hits: wp.array[int]):
    i, j = wp.tid()
    if j <= i:
        return
    a = f[i]
    b = f[j]
    if tris_intersect(a, v[a[0]], v[a[1]], v[a[2]], b, v[b[0]], v[b[1]], v[b[2]]):
        wp.atomic_add(hits, 0, 1)


def _self_intersections(vertices, faces):
    with wp.ScopedDevice("cpu"):
        hits = wp.zeros(1, dtype=int)
        wp.launch(
            _pair_kernel,
            dim=(len(faces), len(faces)),
            inputs=[wp.array(vertices, dtype=wp.vec3d), wp.array(faces.astype(np.int32), dtype=wp.vec3i), hits],
        )
        return int(hits.numpy()[0])


# kernels exercising the building blocks


@wp.kernel
def _dist_kernel(p: wp.array[wp.vec3d], t: wp.array[wp.vec3d], out: wp.array[wp.float64]):
    i = wp.tid()
    out[i] = dist_sq_point_tri(p[i], t[3 * i], t[3 * i + 1], t[3 * i + 2])


@wp.kernel
def _intersect_kernel(idx: wp.array[wp.vec3i], p: wp.array[wp.vec3d], out: wp.array[wp.int32]):
    i = wp.tid()
    a = idx[2 * i]
    b = idx[2 * i + 1]
    out[i] = wp.where(
        tris_intersect(a, p[6 * i], p[6 * i + 1], p[6 * i + 2], b, p[6 * i + 3], p[6 * i + 4], p[6 * i + 5]), 1, 0
    )


@wp.kernel
def _split_kernel(v: wp.array[wp.vec3d], r_sq: wp.array[wp.float64], out: wp.array[wp.int32]):
    # per case: triangle, plane point and normal, triangles f and g
    i = wp.tid()
    o = 11 * (i // r_sq.shape[0])
    ok = _split_within(
        v[o],
        v[o + 1],
        v[o + 2],
        v[o + 3],
        v[o + 4],
        v[o + 5],
        v[o + 6],
        v[o + 7],
        v[o + 8],
        v[o + 9],
        v[o + 10],
        r_sq[i % r_sq.shape[0]],
    )
    out[i] = wp.where(ok, 1, 0)


@wp.kernel
def _place_kernel(
    a: wp.array[wp.mat33d],
    b: wp.array[wp.vec3d],
    plane_n: wp.array[wp.vec3d],
    plane_d: wp.array[wp.float64],
    k: int,
    ok: wp.array[wp.int32],
    x: wp.array[wp.vec3d],
):
    res, xo = place(a[0], b[0], wp.vec3d(), plane_n, plane_d, k, wp.float64(1.0e-9))
    ok[0] = wp.where(res, 1, 0)
    x[0] = xo


@wp.kernel
def _heap_kernel(h: EdgeHeap, cost: wp.array[wp.float64], out: wp.array[wp.float64], ids: wp.array[wp.int32]):
    for i in range(cost.shape[0]):
        heap_push(h, cost[i], i, 0, 0, 0)
    for i in range(cost.shape[0]):
        c, a, _b, _va, _vb = heap_pop(h)
        out[i] = c
        ids[i] = a


@wp.kernel
def _grid_kernel(
    g: TriangleGrid,
    pos: wp.array[wp.vec3d],
    tri: wp.array[wp.vec3i],
    alive: wp.array[wp.int32],
    query: wp.array[wp.vec3d],
    mark: wp.array[wp.int32],
    out: wp.array[wp.int32],
):
    # query triangle (index -1, vertices -1..-3) against the grid, then remove triangle 0 and query again
    qi = wp.vec3i(-1, -2, -3)
    hit, _visited = grid_visit(g, GRID_QUERY, -1, qi, query[0], query[1], query[2], pos, tri, alive, mark, -1, mark, 1)
    out[0] = wp.where(hit, 1, 0)
    t = tri[0]
    grid_visit(g, GRID_REMOVE, 0, t, pos[t[0]], pos[t[1]], pos[t[2]], pos, tri, alive, mark, -1, mark, -1)
    hit, _visited = grid_visit(g, GRID_QUERY, -1, qi, query[0], query[1], query[2], pos, tri, alive, mark, -1, mark, 2)
    out[1] = wp.where(hit, 1, 0)
    grid_visit(g, GRID_INSERT, 0, t, pos[t[0]], pos[t[1]], pos[t[2]], pos, tri, alive, mark, -1, mark, -1)
    hit, _visited = grid_visit(g, GRID_QUERY, -1, qi, query[0], query[1], query[2], pos, tri, alive, mark, -1, mark, 3)
    out[2] = wp.where(hit, 1, 0)
    # proximity: a point 0.1 above triangle 0
    c = (pos[t[0]] + pos[t[1]] + pos[t[2]]) / wp.float64(3.0) + wp.vec3d(0.0, 0.0, 0.1)
    out[3] = wp.where(grid_any_closer(g, c, wp.float64(0.011), pos, tri, alive, mark, -1, mark, 4), 1, 0)
    out[4] = wp.where(grid_any_closer(g, c, wp.float64(0.009), pos, tri, alive, mark, -1, mark, 5), 1, 0)


class TestMeshSimplifyParts(unittest.TestCase):
    """The building blocks of the simplifier, each against an independent reference."""

    def test_point_triangle_distance(self):
        # compared with dense sampling, on regular and on sliver triangles
        rng = np.random.default_rng(0)
        tri = rng.normal(size=(64, 3, 3))
        tri[32:, 2] = 0.5 * (tri[32:, 0] + tri[32:, 1]) + 1.0e-3 * rng.normal(size=(32, 3))
        p = 2.0 * rng.normal(size=(64, 3))
        out = wp.zeros(64, dtype=wp.float64, device="cpu")
        wp.launch(
            _dist_kernel,
            64,
            inputs=[
                wp.array(p, dtype=wp.vec3d, device="cpu"),
                wp.array(tri.reshape(-1, 3), dtype=wp.vec3d, device="cpu"),
                out,
            ],
            device="cpu",
        )
        n = 400
        i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1))
        sel = i + j <= n
        w = np.stack([i[sel], j[sel], n - i[sel] - j[sel]], 1) / n
        dense = np.einsum("kc,tcd->tkd", w, tri)
        ref = np.linalg.norm(dense - p[:, None], axis=2).min(axis=1)
        got = np.sqrt(out.numpy())
        self.assertTrue(np.all(got <= ref + 1.0e-12))
        self.assertTrue(np.all(got >= ref - 0.02))  # dense sampling resolution

    def test_split_cover(self):
        # whenever the split certificate holds, every point of the triangle is within the radius of
        # the face on its side of the plane (dense sampling)
        rng = np.random.default_rng(1)
        cases = rng.normal(size=(200, 11, 3))
        radii = np.array([0.5, 1.0, 1.5, 2.0, 3.0])
        out = wp.zeros(len(cases) * len(radii), dtype=wp.int32, device="cpu")
        wp.launch(
            _split_kernel,
            len(out),
            inputs=[
                wp.array(cases.reshape(-1, 3), dtype=wp.vec3d, device="cpu"),
                wp.array(radii**2, dtype=wp.float64, device="cpu"),
                out,
            ],
            device="cpu",
        )
        ok = out.numpy().reshape(len(cases), len(radii))
        self.assertGreater(ok.sum(), 50)
        n = 60
        i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1))
        sel = i + j <= n
        w = np.stack([i[sel], j[sel], n - i[sel] - j[sel]], 1) / n
        for c, r in zip(*np.nonzero(ok), strict=True):
            t, p, m, f, g = cases[c, :3], cases[c, 3], cases[c, 4], cases[c, 5:8], cases[c, 8:]
            pts = w @ t
            pos_side = (pts - p) @ m >= 0.0
            q = np.vstack([pts[pos_side], pts[~pos_side]])
            tri = np.vstack([np.repeat(f[None], pos_side.sum(), 0), np.repeat(g[None], (~pos_side).sum(), 0)])
            d = wp.zeros(len(q), dtype=wp.float64, device="cpu")
            wp.launch(
                _dist_kernel,
                len(q),
                inputs=[
                    wp.array(q, dtype=wp.vec3d, device="cpu"),
                    wp.array(tri.reshape(-1, 3), dtype=wp.vec3d, device="cpu"),
                    d,
                ],
                device="cpu",
            )
            self.assertLessEqual(np.sqrt(d.numpy().max()), radii[r] + 1.0e-9)

    def test_triangle_intersection(self):
        z = np.zeros(3)
        cases = [
            # (indices a, indices b, vertices a, vertices b, expected)
            ((0, 1, 2), (3, 4, 5), [(0, 0, 0), (1, 0, 0), (0, 1, 0)], [(0.2, 0.2, -1), (0.2, 0.2, 1), (2, 2, 0.5)], 1),
            ((0, 1, 2), (3, 4, 5), [(0, 0, 0), (1, 0, 0), (0, 1, 0)], [(0, 0, 1), (1, 0, 1), (0, 1, 1)], 0),
            # neighbours sharing an edge
            ((0, 1, 2), (1, 0, 3), [(0, 0, 0), (1, 0, 0), (0, 1, 0)], [(1, 0, 0), (0, 0, 0), (0, -1, 0.3)], 0),
            # sharing a vertex, the other triangle folds through
            ((0, 1, 2), (0, 3, 4), [(0, 0, 0), (1, 0, 0), (0, 1, 0)], [(0, 0, 0), (0.5, 0.2, -1), (0.2, 0.5, 1)], 1),
            # sharing a vertex, apart otherwise
            ((0, 1, 2), (0, 3, 4), [(0, 0, 0), (1, 0, 0), (0, 1, 0)], [(0, 0, 0), (-1, 0, 0.5), (0, -1, 0.5)], 0),
            # coplanar: one inside the other, crossing, and apart
            ((0, 1, 2), (3, 4, 5), [(0, 0, 0), (4, 0, 0), (0, 4, 0)], [(1, 1, 0), (2, 1, 0), (1, 2, 0)], 1),
            ((0, 1, 2), (3, 4, 5), [(0, 0, 0), (2, 0, 0), (0, 2, 0)], [(1, -1, 0), (1, 3, 0), (-1, 1, 0)], 1),
            ((0, 1, 2), (3, 4, 5), [(0, 0, 0), (1, 0, 0), (0, 1, 0)], [(1, 1, 0), (2, 1, 0), (1, 2, 0)], 0),
            # coplanar sharing a vertex: overlapping and side by side
            ((0, 1, 2), (0, 3, 4), [(0, 0, 0), (1, 0, 0), (0, 1, 0)], [(0, 0, 0), (1, 1, 0), (1, 2, 0)], 1),
            ((0, 1, 2), (0, 3, 4), [(0, 0, 0), (1, 0, 0), (0, 1, 0)], [(0, 0, 0), (-1, 0, 0), (0, -1, 0)], 0),
            # coplanar sharing an edge: folded onto each other and unfolded
            ((0, 1, 2), (1, 0, 3), [(0, 0, 0), (1, 0, 0), (0, 1, 0)], [(1, 0, 0), (0, 0, 0), (0.5, 0.5, 0)], 1),
            ((0, 1, 2), (1, 0, 3), [(0, 0, 0), (1, 0, 0), (0, 1, 0)], [(1, 0, 0), (0, 0, 0), (0.5, -0.5, 0)], 0),
        ]
        idx = np.array([c[k] for c in cases for k in (0, 1)], dtype=np.int32)
        pts = np.array([np.asarray(c[k], float) + z for c in cases for k in (2, 3)]).reshape(-1, 3)
        out = wp.zeros(len(cases), dtype=wp.int32, device="cpu")
        wp.launch(
            _intersect_kernel,
            len(cases),
            inputs=[wp.array(idx, dtype=wp.vec3i, device="cpu"), wp.array(pts, dtype=wp.vec3d, device="cpu"), out],
            device="cpu",
        )
        np.testing.assert_array_equal(out.numpy(), [c[4] for c in cases])

    def test_constrained_placement(self):
        # the result is feasible and no feasible point near it is better
        rng = np.random.default_rng(1)
        for trial in range(20):
            m = rng.normal(size=(3, 3))
            a = m @ m.T + 0.1 * np.eye(3)
            b = rng.normal(size=3)
            k = int(rng.integers(0, 5))
            n = rng.normal(size=(k, 3))
            n /= np.linalg.norm(n, axis=1, keepdims=True)
            off = rng.uniform(0.1, 1.0, k)  # the origin is strictly feasible
            ok = wp.zeros(1, dtype=wp.int32, device="cpu")
            x = wp.zeros(1, dtype=wp.vec3d, device="cpu")
            wp.launch(
                _place_kernel,
                1,
                inputs=[
                    wp.array(a[None], dtype=wp.mat33d, device="cpu"),
                    wp.array(b[None], dtype=wp.vec3d, device="cpu"),
                    wp.array(n.reshape(-1, 3), dtype=wp.vec3d, device="cpu"),
                    wp.array(off, dtype=wp.float64, device="cpu"),
                    k,
                    ok,
                    x,
                ],
                device="cpu",
            )
            with self.subTest(trial=trial):
                self.assertEqual(ok.numpy()[0], 1)
                xs = x.numpy()[0]
                self.assertTrue(np.all(n @ xs + off >= -1.0e-8))
                cand = xs + 0.05 * rng.normal(size=(2000, 3))
                cand = cand[np.all(cand @ n.T + off >= 0.0, axis=1)]
                f = np.einsum("ki,ij,kj->k", cand, a, cand) + 2.0 * cand @ b
                self.assertLessEqual(xs @ a @ xs + 2.0 * b @ xs, f.min() + 1.0e-6)

    def test_heap_order(self):
        cost = np.random.default_rng(2).random(500)
        h = heap_create(500, device="cpu")
        out = wp.zeros(500, dtype=wp.float64, device="cpu")
        ids = wp.zeros(500, dtype=wp.int32, device="cpu")
        wp.launch(_heap_kernel, 1, inputs=[h, wp.array(cost, dtype=wp.float64, device="cpu"), out, ids], device="cpu")
        np.testing.assert_array_equal(out.numpy(), np.sort(cost))
        np.testing.assert_array_equal(cost[ids.numpy()], out.numpy())

    def test_grid_insert_remove_query(self):
        # a flat grid of triangles; the query triangle pierces triangle 0 only
        v, f = _cube(4)
        sel = np.flatnonzero(v[f].mean(axis=1)[:, 2] < -0.49)
        f = f[sel]
        with wp.ScopedDevice("cpu"):
            pos = wp.array(v, dtype=wp.vec3d, device="cpu")
            tri = wp.array(f.astype(np.int32), dtype=wp.vec3i, device="cpu")
            alive = wp.ones(len(f), dtype=wp.int32)
            g = grid_create(pos, tri, alive, v.min(axis=0) - 0.1, 0.1)
            c = v[f[0]].mean(axis=0)
            query = wp.array(c + np.array([[0, 0, -0.2], [0, 0, 0.2], [0.01, 0.01, 0.2]]), dtype=wp.vec3d)
            mark = wp.zeros(len(f), dtype=wp.int32)
            out = wp.zeros(5, dtype=wp.int32)
            wp.launch(_grid_kernel, 1, inputs=[g, pos, tri, alive, query, mark, out])
            np.testing.assert_array_equal(out.numpy(), [1, 0, 1, 1, 0])

    def test_grid_far_from_origin(self):
        # with cells of 1e-4 a tilted triangle crosses the 2^20 cells that the keys can index; a
        # triangle piercing it beyond that point must still be found, so the grid must coarsen its
        # cells instead of clamping cell indices
        v = np.array([[104.8, 0.0, 0.0], [105.0, 0.0, 0.1], [105.0, 0.02, 0.1]])
        query = np.array([[104.95, 0.002, 0.05], [104.95, 0.002, 0.1], [104.951, 0.003, 0.1]])
        with wp.ScopedDevice("cpu"):
            pos = wp.array(v, dtype=wp.vec3d)
            tri = wp.array([[0, 1, 2]], dtype=wp.vec3i)
            alive = wp.ones(1, dtype=wp.int32)
            g = grid_create(pos, tri, alive, np.zeros(3), 1.0e-4)
            mark = wp.zeros(1, dtype=wp.int32)
            out = wp.zeros(5, dtype=wp.int32)
            wp.launch(_grid_kernel, 1, inputs=[g, pos, tri, alive, wp.array(query, dtype=wp.vec3d), mark, out])
            self.assertEqual(out.numpy()[0], 1)

    def test_preprocess(self):
        # welding merges bit-identical vertices and drops faces that collapse
        v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 0, 0], [0, 0, 1]], float)
        f = np.array([[0, 1, 2], [0, 3, 4], [1, 3, 2]])
        vw, fw = preprocess.weld(v, f)
        self.assertEqual(len(vw), 4)
        self.assertEqual(len(fw), 2)
        # boundary vertices of an open box are locked, the others are not
        vc, fc = _cube(4)
        open_faces = fc[vc[fc].mean(axis=1)[:, 2] < 0.49]
        locked = preprocess.locked_vertices(open_faces, len(vc))
        top_rim = np.isclose(vc[:, 2], 0.5) & (np.abs(vc[:, :2]).max(axis=1) > 0.49)
        np.testing.assert_array_equal(locked[top_rim], 1)
        self.assertEqual(locked[np.abs(vc[:, 2]) < 0.4].sum(), 0)
        # quadrics vanish at the vertices and grow away from a corner
        qa, qb, qc = preprocess.vertex_quadrics(vc, fc)
        at_vertex = np.einsum("ni,nij,nj->n", vc, qa, vc) + 2.0 * np.einsum("ni,ni->n", qb, vc) + qc
        self.assertLess(np.abs(at_vertex).max(), 1.0e-12)
        corner = int(np.argmin(np.linalg.norm(vc - 0.5, axis=1)))
        x = vc[corner] + 0.01 * np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0)
        q = x @ qa[corner] @ x + 2.0 * qb[corner] @ x + qc[corner]
        self.assertGreater(q, 1.0e-4)


class TestMeshSimplify(unittest.TestCase):
    def check_distance(self, v0, f0, v1, f1, eps):
        # two-sided Hausdorff distance at samples of both surfaces
        d01, _ = _closest(_surface_samples(v0, f0), v1, f1)
        d10, _ = _closest(_surface_samples(v1, f1), v0, f0)
        self.assertLessEqual(d01.max(), 1.0001 * eps)
        self.assertLessEqual(d10.max(), 1.0001 * eps)

    def test_closed_meshes_stay_valid(self):
        eps = 0.01
        for name, (v, f) in {"torus": _torus(), "sphere": _sphere()}.items():
            for bound in ("none", "outer", "inner"):
                with self.subTest(mesh=name, bound=bound):
                    v1, f1 = remesh(v, f, method="simplify", max_distance=eps, bound=bound)
                    self.assertEqual(v1.dtype, np.float32)
                    self.assertEqual(f1.dtype, np.int32)
                    self.assertLess(len(f1), len(f) // 2)
                    self.assertTrue(_is_closed_manifold(f1))
                    self.assertEqual(_euler(v1, f1), 0 if name == "torus" else 2)
                    self.assertEqual(_self_intersections(v1.astype(np.float64), f1), 0)
                    self.check_distance(v, f, v1, f1, eps)

    def test_bounding_volume(self):
        # a bumpy torus with valleys deeper than max_distance: the outer mesh must bridge them and the
        # inner mesh cut the ridges. Exact winding numbers just inside (outside) the input surface
        # must stay inside (outside) the result.
        v, f = _torus(nu=96, nv=32)
        u = np.arctan2(v[:, 1], v[:, 0])
        ring = np.c_[np.cos(u), np.sin(u), np.zeros(len(v))]
        tube = v - ring
        bump = 0.04 * np.cos(8 * u) * np.cos(5 * np.arctan2(v[:, 2], np.einsum("ij,ij->i", tube, ring)))
        v = _f32(v + bump[:, None] * tube / np.linalg.norm(tube, axis=1, keepdims=True))
        rng = np.random.default_rng(3)
        t = rng.integers(0, len(f), 1500)
        w = rng.dirichlet(np.ones(3), 1500)
        tri = v[f[t]]
        pts = np.einsum("kc,kcd->kd", w, tri)
        nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
        inside, outside = pts - 1.0e-4 * nrm, pts + 1.0e-4 * nrm
        self.assertTrue(np.all(_winding(inside, v, f) > 0.5) and np.all(_winding(outside, v, f) < 0.5))
        eps = 0.02
        v1, f1 = remesh(v, f, method="simplify", max_distance=eps, bound="outer")
        self.assertLess(len(f1), len(f) // 4)
        self.assertTrue(np.all(_winding(inside, v1, f1) > 0.5), "outer mesh must enclose the input volume")
        self.check_distance(v, f, v1, f1, eps)
        v1, f1 = remesh(v, f, method="simplify", max_distance=eps, bound="inner")
        self.assertLess(len(f1), len(f) // 4)
        self.assertTrue(np.all(_winding(outside, v1, f1) < 0.5), "inner mesh must lie inside the input volume")
        self.check_distance(v, f, v1, f1, eps)

    def test_builder_approximate_meshes(self):
        # max_distance is in world units: a shape scaled 10x is simplified 10x more finely in mesh
        # units, while two shapes with the same scale share one result
        v, f = _sphere(radius=0.1, n=24)
        mesh = newton.Mesh(v.astype(np.float32), f.ravel(), normals=v.astype(np.float32))
        builder = newton.ModelBuilder()
        shapes = [builder.add_shape_mesh(body=-1, mesh=mesh, scale=(s, s, s)) for s in (1.0, 10.0, 10.0)]
        eps = 0.004
        builder.approximate_meshes(method="simplify", shape_indices=shapes, max_distance=eps, bound="outer")
        coarse, fine, fine2 = (builder.shape_source[s] for s in shapes)
        self.assertIs(fine, fine2)
        self.assertIsNone(fine.normals, "input normals do not match the new vertices")
        self.assertLess(len(coarse.indices), len(fine.indices))
        for s, m in ((1.0, coarse), (10.0, fine)):
            self.check_distance(s * v, f, s * m.vertices.astype(np.float64), m.indices.reshape(-1, 3), eps)

    def test_flat_cube_collapses_to_corners(self):
        v, f = _cube()
        v1, f1 = remesh(v, f, method="simplify", max_distance=1.0e-3)
        self.assertEqual(len(f1), 12)
        self.assertTrue(np.allclose(np.sort(np.abs(v1).ravel()), 0.5, atol=1.0e-4))

    def test_sliver_triangles(self):
        # a torus tessellated into long thin triangles, hundreds of times longer than max_distance
        v, f = _torus(nu=6, nv=400)
        eps = 1.0e-3
        v1, f1 = remesh(v, f, method="simplify", max_distance=eps)
        self.assertLess(len(f1), len(f))
        self.assertTrue(_is_closed_manifold(f1))
        self.check_distance(v, f, v1, f1, eps)

    def test_long_thin_creases(self):
        # cylinder sides of triangles 30 times longer than wide, meeting at shallow creases
        v, f = _cylinder(n=64, height=1.0, radius=0.1)
        eps = 3.0e-4
        for bound in ("none", "outer", "inner"):
            with self.subTest(bound=bound):
                v1, f1 = remesh(v, f, method="simplify", max_distance=eps, bound=bound)
                self.assertTrue(_is_closed_manifold(f1))
                self.assertEqual(_euler(v1, f1), 2)
                self.assertEqual(_self_intersections(v1.astype(np.float64), f1), 0)
                self.check_distance(v, f, v1, f1, eps)
                if bound == "none":
                    self.assertLess(len(f1), 0.6 * len(f))  # 32 sections would exceed eps

    def test_close_surfaces_do_not_intersect(self):
        # two spheres 0.002 apart, simplified with a much larger tolerance
        va, fa = _sphere()
        vb, fb = _sphere(offset=(2.002, 0.0, 0.0))
        v = np.vstack([va, vb])
        f = np.vstack([fa, fb + len(va)])
        for bound in ("outer", "none"):
            with self.subTest(bound=bound):
                v1, f1 = remesh(v, f, method="simplify", max_distance=0.05, bound=bound)
                self.assertLess(len(f1), len(f) // 3)
                self.assertTrue(_is_closed_manifold(f1))
                self.assertEqual(_self_intersections(v1.astype(np.float64), f1), 0)

    def test_open_mesh_keeps_boundary(self):
        v, f = _cube(8)
        f = f[v[f].mean(axis=1)[:, 2] < 0.49]  # remove the top side
        # boundary just above z = 0, far from the bounding-box center: rounding through a centered
        # frame would perturb it
        v = v + np.array([0.3, 0.0, -0.5])
        v[v[:, 2] == 0.0, 2] = 1.0e-12
        v1, f1 = remesh(v, f, method="simplify", max_distance=0.01)
        self.assertLess(len(f1), len(f))
        e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
        uniq, counts = np.unique(e, axis=0, return_counts=True)
        out = {tuple(p) for p in v1.astype(np.float32)}
        for p in v[np.unique(uniq[counts == 1])].astype(np.float32):
            self.assertIn(tuple(p), out, "boundary vertices must be returned bit-exact")

    def test_unwelded_input(self):
        v, f = _torus(nu=48, nv=16)
        soup = v[f].reshape(-1, 3)
        _v1, f1 = remesh(soup, np.arange(len(soup)).reshape(-1, 3), method="simplify", max_distance=0.01)
        self.assertLess(len(f1), len(f) // 2)
        self.assertTrue(_is_closed_manifold(f1))

    def test_tiny_tolerance_keeps_mesh(self):
        v, f = _torus(nu=24, nv=8)
        v = v.astype(np.float32)
        v1, f1 = remesh(v, f, method="simplify", max_distance=1.0e-9)
        self.assertEqual(len(f1), len(f))
        self.assertEqual({tuple(p) for p in v1}, {tuple(p) for p in v})

    def test_float64_rounding_refused(self):
        # cases where rounding float64 input to float32 cannot keep the guarantees
        tri = np.array([[0, 1, 2]])
        off = 1.0 + 2.0**-25  # rounds to 1
        plane = np.array([[off, 0.0, 0.0], [off, 1.0, 0.0], [off, 0.0, 1.0]])
        with self.assertRaisesRegex(ValueError, "does not exceed"):
            remesh(plane, tri, method="simplify", max_distance=1.0e-9)
        tet = np.array([[0.0, 0.0, 0.0], [off, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        tet_faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
        for bound in ("outer", "inner"):
            with self.assertRaisesRegex(ValueError, "containment"):
                remesh(tet, tet_faces, method="simplify", max_distance=1.0e-3, bound=bound)
        remesh(tet.astype(np.float32), tet_faces, method="simplify", max_distance=1.0e-3, bound="outer")
        tiny = np.array([[10.0, 0.0, 0.0], [10.0 + 2.0**-23, 0.0, 0.0], [10.0, 2.0**-23, 0.0]])
        with self.assertRaisesRegex(ValueError, "merges distinct"):
            remesh(tiny, tri, method="simplify", max_distance=1.0e-6)
        # a bipyramid whose poles share no face but round to the same point
        e = 1.0 + 2.0**-26
        bipyramid = np.array(
            [[1.0, 0.0, 0.0], [1.0 + 2.0**-25, 0.0, 0.0], [e, 1.0, 0.0], [e, -0.5, 0.75], [e, -0.5, -0.75]]
        )
        ring = np.array([[2, 3], [3, 4], [4, 2]])
        poles = np.r_[np.c_[np.zeros(3, int), ring], np.c_[np.ones(3, int), ring[:, ::-1]]]
        with self.assertRaisesRegex(ValueError, "merges distinct"):
            remesh(bipyramid, poles, method="simplify", max_distance=1.0e-6)
        # vertices that are already identical in the input still weld
        x = 1.0 + 2.0**-30
        dup = np.array([[x, 0.0, 0.0], [x, 1.0, 0.0], [x, 0.0, 1.0], [x, 0.0, 0.0], [x, 1.0, 1.0]])
        v1, _ = remesh(dup, np.array([[0, 1, 2], [3, 2, 1], [1, 4, 2]]), method="simplify", max_distance=1.0e-6)
        self.assertEqual(len(v1), 4)

    def test_collinear_face_fills_grid(self):
        # a long face with collinear corners spans a whole box of grid cells; the grid must be
        # sized for it instead of overflowing
        v = [[0.0, 0.0, 0.0], [32.0, 32.0, 32.0], [64.0, 64.0, 64.0]]
        f = [[0, 1, 2]]
        for k in range(80):
            x = 100.0 + 2.0 * k
            f.append([len(v), len(v) + 1, len(v) + 2])
            v += [[x, 0.0, 0.0], [x + 1.0 / 128.0, 0.0, 0.0], [x, 1.0 / 128.0, 0.0]]
        v1, f1 = remesh(np.array(v), np.array(f), method="simplify", max_distance=0.1)
        self.assertEqual(len(f1), len(f))
        self.assertEqual(len(v1), len(v))

    def test_float64_input_rounding(self):
        # a plane at x = 1000 with sparse bumps of one float32 ulp, offset in float64 by 0.4 ulp
        # away from the rounded values: the bound must hold for the input as given, not only for
        # its float32 rounding
        n = 12
        ulp = float(np.spacing(np.float32(1000.0)))
        y, z = np.meshgrid(np.linspace(0.0, 1.0, n), np.linspace(0.0, 1.0, n))
        bump = (np.random.default_rng(0).random(n * n) < 0.15).astype(float)
        v = np.c_[1000.0 + ulp * (1.4 * bump - 0.4 * (1.0 - bump)), y.ravel(), z.ravel()]
        a = (np.arange(n - 1)[:, None] * n + np.arange(n - 1)).ravel()
        f = np.r_[np.c_[a, a + 1, a + n + 1], np.c_[a, a + n + 1, a + n]]
        eps = 1.2 * ulp
        v1, f1 = remesh(v, f, method="simplify", max_distance=eps)
        self.assertLess(len(f1), len(f))
        self.check_distance(v, f, v1.astype(np.float64), f1, eps)

    def test_invalid_arguments(self):
        v, f = _torus(nu=24, nv=8)
        with self.assertRaises(ValueError):
            remesh(v, f, method="simplify", max_distance=0.0)
        with self.assertRaises(ValueError):
            remesh(v, f, method="simplify", max_distance=0.1, bound="outside")

    def test_remesh_mesh(self):
        v, f = _sphere()
        mesh = newton.Mesh(
            v.astype(np.float32),
            f.reshape(-1).astype(np.int32),
            normals=v.astype(np.float32),
            uvs=np.zeros((len(v), 2), np.float32),
            compute_inertia=False,
        )
        out = newton.utils.remesh_mesh(mesh, method="simplify", max_distance=0.01)
        self.assertLess(len(out.indices), len(mesh.indices) // 3)
        # normals and uvs of the input do not match the new vertices
        self.assertIsNone(out.normals)
        self.assertIsNone(out.uvs)
        newton.utils.remesh_mesh(mesh, method="simplify", max_distance=0.01, inplace=True)
        self.assertEqual(len(mesh.vertices), len(out.vertices))
        self.assertIsNone(mesh.normals)
        self.assertIsNone(mesh.uvs)


if __name__ == "__main__":
    unittest.main(verbosity=2)
