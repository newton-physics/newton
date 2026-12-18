# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Fit oriented bounding boxes to mesh vertices during model construction."""

from __future__ import annotations

import warnings

import numpy as np
import warp as wp

from ..exceptions import NewtonWarning
from ..utils.deprecation import external_stacklevel
from .inertia import compute_inertia_mesh
from .utils import remesh_convex_hull


@wp.kernel(enable_backward=False)
def _project_outlines(
    vertices: wp.array[wp.vec3d],
    triangles: wp.array[wp.vec3i],
    normals: wp.array[wp.vec3d],
    frames: wp.array[wp.mat33d],
    sides: wp.array2d[wp.uint8],
    points: wp.array2d[wp.vec2d],
    counts: wp.array[int],
    thickness: wp.array[wp.float64],
):
    axis = wp.tid()
    frame = frames[axis]
    direction = frame[2]
    # On a convex hull, an outline vertex is incident to both front- and back-facing faces.
    # Tiny hulls are cheaper to sort in full than to traverse face by face.
    filter_outline = vertices.shape[0] > 64
    if filter_outline:
        for i in range(triangles.shape[0]):
            cosine = wp.dot(normals[i], direction)
            # A tangent or zero-area face belongs to both sides.
            mask = wp.uint8(0)
            if cosine >= wp.float64(-1e-9):
                mask = mask | wp.uint8(1)
            if cosine <= wp.float64(1e-9):
                mask = mask | wp.uint8(2)
            face = triangles[i]
            for j in range(3):
                sides[axis, face[j]] = sides[axis, face[j]] | mask

    low = wp.float64(wp.inf)
    high = wp.float64(-wp.inf)
    count = int(0)
    for i in range(vertices.shape[0]):
        vertex = vertices[i]
        # Depth extrema can project strictly inside the outline.
        z = wp.dot(vertex, direction)
        low = wp.min(low, z)
        high = wp.max(high, z)
        if not filter_outline or sides[axis, i] == wp.uint8(3):
            points[axis, count] = wp.vec2d(wp.dot(vertex, frame[0]), wp.dot(vertex, frame[1]))
            count += 1

    if count < 3:
        # Recover the full projection if rounding collapses the hull's silhouette.
        for i in range(vertices.shape[0]):
            points[axis, i] = wp.vec2d(wp.dot(vertices[i], frame[0]), wp.dot(vertices[i], frame[1]))
        count = vertices.shape[0]
    counts[axis] = count
    thickness[axis] = high - low


@wp.func
def _turn(a: wp.vec2d, b: wp.vec2d, c: wp.vec2d):
    """Use consecutive edges to retain a short BC when B and C nearly coincide in projection."""
    return (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])


@wp.func
def _advance_support(
    points: wp.array2d[wp.vec2d],
    hull: wp.array2d[int],
    axis: int,
    size: int,
    start: int,
    dx: wp.float64,
    dy: wp.float64,
):
    current = start
    for _ in range(size - 1):
        following = (current + 1) % size
        step = points[axis, hull[axis, following]] - points[axis, hull[axis, current]]
        if step[0] * dx + step[1] * dy < wp.float64(0.0):
            break
        current = following
    return current


@wp.kernel(enable_backward=False)
def _fit_projected_boxes(
    points: wp.array2d[wp.vec2d],
    order: wp.array2d[int],
    counts: wp.array[int],
    thickness: wp.array[wp.float64],
    hull: wp.array2d[int],
    candidates: wp.array[wp.vec3d],
):
    # Each row contains one projected outline, sorted indirectly by (x, y).
    axis = wp.tid()
    count = counts[axis]
    size = int(0)

    # Build the two monotone chains from the vertices sorted by (x, y).
    for i in range(count):
        idx = order[axis, i]
        p = points[axis, idx]
        while size >= 2:
            if _turn(points[axis, hull[axis, size - 2]], points[axis, hull[axis, size - 1]], p) > wp.float64(0.0):
                break
            size -= 1
        hull[axis, size] = idx
        size += 1
    lower_size = size
    for i in range(count - 1):
        idx = order[axis, count - 2 - i]
        p = points[axis, idx]
        while size > lower_size:
            if _turn(points[axis, hull[axis, size - 2]], points[axis, hull[axis, size - 1]], p) > wp.float64(0.0):
                break
            size -= 1
        hull[axis, size] = idx
        size += 1
    size -= 1  # The upper chain ends at the start of the lower chain.

    if size < 3:
        edge = points[axis, hull[axis, size - 1]] - points[axis, hull[axis, 0]]
        direction = wp.vec2d(edge[0], edge[1])
        if wp.length_sq(direction) == wp.float64(0.0):
            direction = wp.vec2d(1.0, 0.0)
        direction = wp.normalize(direction)
        candidates[axis] = wp.vec3d(0.0, direction[0], direction[1])
        return

    # A minimum-area rectangle has a side along a polygon edge. Initialize its
    # other three supports for the first edge. As the edge turns counterclockwise,
    # each support only advances, making one pass around the polygon.
    first = points[axis, hull[axis, 1]] - points[axis, hull[axis, 0]]
    right = int(0)
    left = int(0)
    top = int(0)
    for i in range(1, size):
        p = points[axis, hull[axis, i]]
        dr = p - points[axis, hull[axis, right]]
        dl = p - points[axis, hull[axis, left]]
        dt = p - points[axis, hull[axis, top]]
        if dr[0] * first[0] + dr[1] * first[1] > wp.float64(0.0):
            right = i
        if dl[0] * first[0] + dl[1] * first[1] < wp.float64(0.0):
            left = i
        if dt[1] * first[0] - dt[0] * first[1] > wp.float64(0.0):
            top = i

    best_area = wp.float64(wp.inf)
    best_edge = wp.vec2d(1.0, 0.0)
    for i in range(size):
        p = points[axis, hull[axis, i]]
        edge = points[axis, hull[axis, (i + 1) % size]] - p
        dx = edge[0]
        dy = edge[1]
        length_sq = dx * dx + dy * dy
        if length_sq > wp.float64(0.0):
            right = _advance_support(points, hull, axis, size, right, dx, dy)
            left = _advance_support(points, hull, axis, size, left, -dx, -dy)
            top = _advance_support(points, hull, axis, size, top, -dy, dx)
            across = points[axis, hull[axis, right]] - points[axis, hull[axis, left]]
            above = points[axis, hull[axis, top]] - p
            area = (across[0] * dx + across[1] * dy) * (above[1] * dx - above[0] * dy) / length_sq
            if area < best_area:
                best_area = area
                best_edge = wp.normalize(wp.vec2d(dx, dy))
    candidates[axis] = wp.vec3d(best_area * thickness[axis], best_edge[0], best_edge[1])


def _hull_normals(points: np.ndarray, triangles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return unit face normals and up to eight distinct directions, largest triangle first."""
    a, b, c = points[triangles.T]
    normals = np.cross(b - a, c - a)
    areas = np.linalg.norm(normals, axis=1)
    np.divide(normals, areas[:, None], out=normals, where=areas[:, None] > 0.0)

    selected = []
    cos_threshold = np.cos(np.deg2rad(5.0))
    for _ in range(min(8, len(areas))):
        i = np.argmax(areas)
        if areas[i] == 0.0:
            break
        normal = normals[i]
        selected.append(normal)
        areas[np.abs(normals @ normal) >= cos_threshold] = 0.0
    return normals, np.asarray(selected)


def _fit_hull_frame(
    centered: np.ndarray, triangles: np.ndarray, normals: np.ndarray, directions: np.ndarray
) -> np.ndarray:
    """Find the smallest box among the minimum-area rectangles perpendicular to the candidate axes."""
    u = np.cross(np.eye(3)[np.argmin(np.abs(directions), axis=1)], directions)
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    v = np.cross(directions, u)
    count = len(directions)
    with wp.ScopedDevice("cpu"):
        frames = wp.array(np.stack((u, v, directions), axis=1), dtype=wp.mat33d, copy=False)
        vertices = wp.array(centered, dtype=wp.vec3d, copy=False)
        faces = wp.array(triangles, dtype=wp.vec3i, copy=False)
        face_normals = wp.array(normals, dtype=wp.vec3d, copy=False)
        sides = wp.zeros((count, len(centered)), dtype=wp.uint8)
        points = wp.empty((count, len(centered)), dtype=wp.vec2d)
        counts = wp.empty(count, dtype=int)
        thickness = wp.empty(count, dtype=wp.float64)
        wp.launch(
            _project_outlines,
            dim=count,
            inputs=[vertices, faces, face_normals, frames, sides, points, counts, thickness],
        )

        sizes = counts.numpy()
        width = int(sizes.max())
        projected = points.numpy()
        order = np.empty((count, width), dtype=np.int32)
        for axis, size in enumerate(sizes):
            row = projected[axis, :size]
            order[axis, :size] = np.lexsort((row[:, 1], row[:, 0]))
        indices = wp.array(order, dtype=int, copy=False)
        boundary = wp.empty((count, 2 * width), dtype=int)
        candidates = wp.empty(count, dtype=wp.vec3d)
        wp.launch(_fit_projected_boxes, dim=count, inputs=[points, indices, counts, thickness, boundary, candidates])
        boxes = candidates.numpy()

    winner = np.argmin(boxes[:, 0])
    _, dx, dy = boxes[winner]
    x = dx * u[winner] + dy * v[winner]
    y = dx * v[winner] - dy * u[winner]
    return np.column_stack((x, y, directions[winner]))


def _box_in_frame(vertices: np.ndarray, origin: np.ndarray, frame: np.ndarray) -> tuple[wp.transform, wp.vec3]:
    # Refit all input vertices, including any omitted by the hull's degeneracy tolerance.
    rotation = wp.normalize(wp.quat_from_matrix(wp.mat33(frame.flatten())))
    frame = np.asarray(wp.quat_to_matrix(rotation), dtype=np.float64).reshape(3, 3)
    # Store each coordinate contiguously for the full-vertex reductions.
    local = frame.T @ (vertices - origin).T
    lower, upper = local.min(axis=1), local.max(axis=1)
    center = wp.vec3(origin + frame @ ((lower + upper) * 0.5))
    # Use the returned float32 center and round the half-extents outwards.
    center_local = (np.asarray(center, dtype=np.float64) - origin) @ frame
    extents = np.maximum(upper - center_local, center_local - lower)
    rounded = extents.astype(np.float32)
    np.nextafter(rounded, np.float32(np.inf), out=rounded, where=rounded < extents)
    return wp.transform(center, rotation), wp.vec3(rounded)


def compute_mesh_obb(
    vertices: np.ndarray, *, allow_axis_aligned_fallback: bool = False
) -> tuple[wp.transform, wp.vec3]:
    """Fit an oriented box enclosing the mesh vertices.

    Fit the minimum-area enclosing rectangle perpendicular to each of the hull's
    principal inertia axes and up to eight face normals. Choose the box with the
    smallest volume among these directions. The CPU search sorts only the
    projected outline candidates for large hulls and refits all input vertices.
    The first fit with an empty Warp kernel cache also compiles the CPU kernels.

    Args:
        vertices: Vertex positions [m] in mesh coordinates, shape (N, 3).
        allow_axis_aligned_fallback: If True and hull construction fails, warn and
            bound the vertices along the mesh coordinate axes. If any vertex is
            non-finite, propagate the hull error.

    Returns:
        The box-to-mesh transform and box half-extents [m].
    """
    vertices = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    if len(vertices) < 2:
        center = wp.vec3(vertices[0]) if len(vertices) else wp.vec3()
        return wp.transform(center, wp.quat_identity()), wp.vec3()

    try:
        hull, triangles = remesh_convex_hull(vertices)
    except (ImportError, RuntimeError, ValueError) as e:
        if not allow_axis_aligned_fallback or not np.isfinite(vertices).all():
            raise
        warnings.warn(
            f"Could not construct a convex hull for the oriented box ({e}). "
            "Using an axis-aligned box in mesh coordinates.",
            NewtonWarning,
            stacklevel=external_stacklevel(),
        )
        return _box_in_frame(vertices, vertices[0], np.eye(3))

    hull = hull.astype(np.float64)
    origin = hull.mean(axis=0)
    centered = hull - origin
    normals, directions = _hull_normals(centered, triangles)
    if len(directions) == 0:
        # A point or line has no face normal. Align one edge with its longest direction.
        x = centered[np.argmax(np.einsum("ij,ij->i", centered, centered))]
        if not np.any(x):
            return _box_in_frame(vertices, origin, np.eye(3))
        x = x / np.linalg.norm(x)
        z = np.cross(x, np.eye(3)[np.argmin(np.abs(x))])
        z /= np.linalg.norm(z)
        return _box_in_frame(vertices, origin, np.column_stack((x, np.cross(z, x), z)))

    # Uniform scaling preserves the principal axes. A power of two keeps the float32
    # mass moments in range without rounding the hull coordinates.
    _, exponent = np.frexp(np.ptp(hull, axis=0).max())
    with wp.ScopedDevice("cpu"):
        _, _, inertia, volume = compute_inertia_mesh(1.0, np.ldexp(hull, -exponent), triangles)
    if volume > 0.0:
        _, principal_axes = np.linalg.eigh(np.asarray(inertia, dtype=np.float64).reshape(3, 3))
        directions = np.vstack((directions, principal_axes.T))

    frame = _fit_hull_frame(centered, triangles, normals, directions)
    return _box_in_frame(vertices, origin, frame)
