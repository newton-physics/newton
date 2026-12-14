# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""NumPy preprocessing for mesh simplification: welding, topology, and quadrics."""

import numpy as np


def weld(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Merge bit-identical vertices, drop faces that become degenerate and unreferenced vertices."""
    uniq, inverse = np.unique(vertices, axis=0, return_inverse=True)
    faces = inverse.reshape(-1)[faces]
    keep = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 2] != faces[:, 0])
    faces = faces[keep]
    used = np.unique(faces)
    remap = np.full(len(uniq), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    return uniq[used], remap[faces]


def edge_pairs(faces: np.ndarray, vertex_count: int):
    """Group the directed half-edges of ``faces`` by undirected edge.

    Returns (u, w, order, starts, counts): half-edge h goes from u[h] to w[h] in face h // 3, and
    ``order[starts[i] : starts[i] + counts[i]]`` are the half-edges of undirected edge i.
    """
    u = faces.reshape(-1)
    w = faces[:, [1, 2, 0]].reshape(-1)
    key = np.minimum(u, w) * vertex_count + np.maximum(u, w)
    order = np.argsort(key, kind="stable")
    key_s = key[order]
    starts = np.flatnonzero(np.r_[True, key_s[1:] != key_s[:-1]])
    counts = np.diff(np.r_[starts, len(key_s)])
    return u, w, order, starts, counts


def locked_vertices(faces: np.ndarray, vertex_count: int) -> np.ndarray:
    """Vertices on boundary, non-manifold, or inconsistently oriented edges (1 = locked)."""
    u, w, order, starts, counts = edge_pairs(faces, vertex_count)
    sign = np.where(u < w, 1, -1)[order]
    orient = np.add.reduceat(sign, starts)
    bad = np.repeat((counts != 2) | (orient != 0), counts)
    locked = np.zeros(vertex_count, dtype=np.int32)
    locked[u[order][bad]] = 1
    locked[w[order][bad]] = 1
    return locked


def face_planes(pos: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unit normals and offsets (n.x + d = 0) of the faces; degenerate faces get a zero plane."""
    p0 = pos[faces[:, 0]]
    nrm = np.cross(pos[faces[:, 1]] - p0, pos[faces[:, 2]] - p0)
    ln = np.linalg.norm(nrm, axis=1)
    valid = ln > 0.0
    nrm[valid] /= ln[valid, None]
    nrm[~valid] = 0.0
    return nrm, -np.einsum("ij,ij->i", nrm, p0)


def vertex_quadrics(pos: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-vertex quadrics (A, b, c) with error x^T A x + 2 b^T x + c.

    Sums the planes of the incident faces and, on sharp edges (dihedral angle below 90 degrees),
    the bevel plane of Gaschler et al., Eq. 4: the bisector plane through the edge weighted by
    -n1.n2, so that the quadric does not underestimate the distance to acute features.
    """
    nv = len(pos)
    nrm, off = face_planes(pos, faces)
    quad_a = np.zeros((nv, 3, 3))
    quad_b = np.zeros((nv, 3))
    quad_c = np.zeros(nv)

    def add(verts, n, d, weight):
        aa = weight[:, None, None] * n[:, :, None] * n[:, None, :]
        bb = (weight * d)[:, None] * n
        cc = weight * d * d
        for v in verts:
            np.add.at(quad_a, v, aa)
            np.add.at(quad_b, v, bb)
            np.add.at(quad_c, v, cc)

    add(faces.T, nrm, off, np.ones(len(faces)))

    u, w, order, starts, counts = edge_pairs(faces, nv)
    pair = starts[counts == 2]
    h1, h2 = order[pair], order[pair + 1]
    n1, n2 = nrm[h1 // 3], nrm[h2 // 3]
    cos = np.einsum("ij,ij->i", n1, n2)
    sharp = cos < 0.0
    if np.any(sharp):
        eu, ew = u[h1][sharp], w[h1][sharp]
        bev = n1[sharp] + n2[sharp]
        flat = np.linalg.norm(bev, axis=1) < 1.0e-9
        # a zero-thickness fold: the bevel is perpendicular to the edge and to the faces
        bev[flat] = np.cross(pos[ew] - pos[eu], n1[sharp])[flat]
        lb = np.linalg.norm(bev, axis=1)
        ok = lb > 0.0
        bev = bev[ok] / lb[ok, None]
        eu, ew = eu[ok], ew[ok]
        add((eu, ew), bev, -np.einsum("ij,ij->i", bev, pos[eu]), -cos[sharp][ok])
    return quad_a, quad_b, quad_c


def corner_lists(faces: np.ndarray, vertex_count: int) -> tuple[np.ndarray, np.ndarray]:
    """Linked lists of the corners (3 * face + k) around each vertex: (head per vertex, next per corner)."""
    corners = faces.reshape(-1)
    return _linked_lists(corners, np.arange(len(corners)), vertex_count)


def _linked_lists(owner: np.ndarray, items: np.ndarray, owner_count: int) -> tuple[np.ndarray, np.ndarray]:
    """Singly linked lists of ``items`` grouped by ``owner``: (head per owner, next per item)."""
    head = np.full(owner_count, -1, dtype=np.int32)
    nxt = np.full(len(items), -1, dtype=np.int32)
    if len(items) == 0:
        return head, nxt
    order = np.argsort(owner, kind="stable")
    own_s, item_s = owner[order], items[order]
    same = own_s[:-1] == own_s[1:]
    nxt[item_s[:-1][same]] = item_s[1:][same]
    first = np.r_[True, ~same]
    head[own_s[first]] = item_s[first]
    return head, nxt


def attachments(owner: np.ndarray, face_count: int) -> tuple[np.ndarray, np.ndarray]:
    """Linked lists of items per owning face: (head per face, next per item)."""
    return _linked_lists(owner, np.arange(len(owner)), face_count)
