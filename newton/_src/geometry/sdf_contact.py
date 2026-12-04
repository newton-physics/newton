# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

from functools import lru_cache
from typing import Any

import numpy as np
import warp as wp

from ..geometry.contact_data import SHAPE_PAIR_HFIELD_BIT, SHAPE_PAIR_INDEX_MASK, ContactData, mesh_search_envelope
from ..geometry.sdf_texture import (
    TextureSDFData,
    _texture_sample_sdf_hw_clamped,
    _texture_sample_sdf_hw_pair,
    _texture_sdf_cell_radius,
    texture_sample_sdf_grad_only_hw,
    texture_sample_sdf_hw,
)
from ..geometry.types import GeoType
from ..utils.heightfield import HeightfieldData, sample_sdf_grad_heightfield, sample_sdf_heightfield
from .contact_reduction_global import (
    GlobalContactReducerData,
    _export_and_reduce_contact_centered_two_spatial_depths,
    export_and_reduce_predictive_contact,
)
from .flags import MeshSignMethod
from .implicit_bvh import (
    ImplicitBvh,
    ImplicitBvhAabbQuery,
    ImplicitBvhData,
    implicit_bvh_node_overlaps,
    implicit_bvh_query_aabb_next_in_subtree,
)
from .kernels import mesh_query_point_sign, resolve_mesh_sign_method, triangle_closest_point
from .sdf_planar_recovery import MeshRecoveryData, pair_was_recovered
from .utils import WARP_DETERMINISM_OFF

# Collision kernels follow the ``deterministic`` argument of the collision pipeline, not Warp's deterministic
# option, which rejects some of them.
wp.set_module_options(WARP_DETERMINISM_OFF)

# Upper bound (mesh-local units) on the closest-point search for the mesh sign
# queries below. It is not a physical contact range: culling uses the tight
# ``_SDF_QUERY_RADIUS_SLACK * threshold`` bounds, with a full-query retry for
# bounded misses inside the mesh bounds. The queries operate in mesh-local
# coordinates (per-shape scale is divided out), so there is no global unit to
# tie it to; 1e11 is effectively
# unbounded for any asset under any unit convention (~8x Earth's diameter in
# millimeters). Going much larger is unsafe: Warp's mesh queries square
# ``max_dist`` internally, and the no-hit branches return it as a sentinel that
# contact math multiplies by per-shape scale (budgeted up to 1e6 for extreme
# unit conversions): (1e11 * 1e6)^2 = 1e34 clears float32 max (~3.4e38) by
# four orders of magnitude, where values near sqrt(FLT_MAX) ~ 1.8e19 would
# overflow. Kept finite (rather than ``wp.inf``) for the same reason.
_MESH_QUERY_MAX_DIST = 1.0e11

# Search-radius slack over the narrow-band culling threshold for midpoint SDF
# queries. Slightly exceeding the threshold guarantees points right at the
# threshold are classified by a real closest-point query instead of falling
# into the no-hit sentinel branch.
_SDF_QUERY_RADIUS_SLACK = 1.01

# Launch-side block size for the mesh-SDF narrow-phase kernels. Must match
# the ``block_dim`` used in ``wp.launch_tiled`` for
# ``mesh_sdf_collision_kernel`` and ``mesh_sdf_collision_global_reduce_kernel``.
# Both kernels assume ``wp.block_dim() == MESH_SDF_BLOCK_DIM`` so that the
# tile-stack capacity below correctly sizes the cooperative push overflow
# margin. 128 threads (four resident blocks per SM at the 128-register cap)
# measured about 8% faster than 256 threads with two blocks: the culling loop
# barriers wait on four warps instead of eight at the same occupancy.
MESH_SDF_BLOCK_DIM = 128

# Capacity of the cooperative edge-selection tile stack. Sized to
# ``2 * MESH_SDF_BLOCK_DIM`` so that the inner push loop can never
# overflow: the loop gate ``count < MESH_SDF_BLOCK_DIM`` caps pre-push
# ``count`` at ``MESH_SDF_BLOCK_DIM - 1``, and a single cooperative push
# from ``MESH_SDF_BLOCK_DIM`` threads adds at most ``MESH_SDF_BLOCK_DIM``
# more — fits within ``2 * MESH_SDF_BLOCK_DIM`` regardless of how many
# edges pass the culling test. The consumer-side invariant — "every
# pushed edge is eventually processed" — is maintained by draining the
# stack completely (inner ``while count > 0`` pop loop) before the next
# outer iteration runs.
STACK_CAPACITY = 2 * MESH_SDF_BLOCK_DIM


@wp.func_native("""
#if defined(__CUDA_ARCH__)
return __frsqrt_rn(value);
#else
return 1.0f / sqrtf(value);
#endif
""")
def _sdf_rsqrt_rn(value: float) -> float:
    """Return a round-to-nearest reciprocal square root."""
    ...


@wp.func
def mesh_sdf_contact_search_precision(
    inner_contact_threshold: float,
    min_sdf_scale: float,
    voxel_radius: float,
    use_texture_sdf: bool,
) -> float:
    """Return SDF edge-search precision without letting contact gap loosen it."""
    search_precision = inner_contact_threshold / min_sdf_scale
    if use_texture_sdf:
        search_precision = wp.min(search_precision, voxel_radius)
    return search_precision


@wp.func
def mesh_sdf_contact_passes_inner_cull_consistency(
    distance_world: float,
    inner_contact_threshold: float,
    midpoint_sdf: float,
    bsphere_center: wp.vec3,
    bsphere_radius: float,
    sdf_aabb_lower: wp.vec3,
    sdf_aabb_upper: wp.vec3,
    min_sdf_scale: float,
    use_texture_bounds: bool,
) -> bool:
    """Reject gap-found penetrations that fail the inner edge cull."""
    if distance_world >= inner_contact_threshold:
        return True

    inner_threshold_unscaled = inner_contact_threshold / min_sdf_scale
    culling_radius = bsphere_radius + inner_threshold_unscaled
    if use_texture_bounds:
        clamped = wp.min(wp.max(bsphere_center, sdf_aabb_lower), sdf_aabb_upper)
        if wp.length_sq(bsphere_center - clamped) > culling_radius * culling_radius:
            return False

    return midpoint_sdf <= culling_radius


@wp.func
def safe_sdf_scale_inverse(sdf_scale: wp.vec3) -> tuple[wp.vec3, float]:
    """Sign-preserving safe inverse of an SDF shape's per-axis scale.

    Returns ``(inv_sdf_scale, min_abs_sdf_scale)``. Negative components are
    preserved (mirroring an SDF reflects its gradient field), but components
    near zero are guarded with a small epsilon to avoid divide-by-zero. The
    minimum is taken on magnitudes because it is used as a conservative
    distance scaling factor and must always be positive.
    """
    eps = float(1.0e-10)
    sx = wp.where(wp.abs(sdf_scale[0]) > eps, sdf_scale[0], wp.where(sdf_scale[0] >= 0.0, eps, -eps))
    sy = wp.where(wp.abs(sdf_scale[1]) > eps, sdf_scale[1], wp.where(sdf_scale[1] >= 0.0, eps, -eps))
    sz = wp.where(wp.abs(sdf_scale[2]) > eps, sdf_scale[2], wp.where(sdf_scale[2] >= 0.0, eps, -eps))
    inv = wp.vec3(1.0 / sx, 1.0 / sy, 1.0 / sz)
    min_abs = wp.min(wp.min(wp.abs(sx), wp.abs(sy)), wp.abs(sz))
    return inv, min_abs


@wp.struct
class EdgeCullResult:
    """Packed result from the mesh-SDF midphase edge-culling pass.

    Stores the edge index together with the midpoint SDF value computed
    during culling, so a single cooperative stack can carry both values
    atomically. Splitting them across two separate stacks would break
    the pairing because ``wp.tile_stack_pop`` races for slots
    independently on each stack.
    """

    edge_idx: int
    midpoint_sdf: float


MESH_EDGE_TREE_MIN_EDGES = 8192
"""Edge sets with at least this many edges get a BVH in their :class:`MeshEdgeTree`.

A pair against a texture SDF then visits only the edges near the SDF box instead
of walking every edge of the set. Smaller sets walk their edge clusters, which
cull ``MESH_SDF_BLOCK_DIM`` clusters per pass and beat the serial tree traversal
until a set needs many passes."""

MESH_FLAT_EDGE_CAPACITY = 256
"""Flat samples listed per mesh-mesh block for the flat pass; a block with more replays all its edges.

The kernels derive the capacity from the length of the list array."""

MESH_EDGE_CLUSTER_SIZE = 32
"""Edges per cluster of an edge set (a power of two, see :class:`MeshEdgeTree`)."""

MESH_EDGE_CLUSTER_SHIFT = wp.constant(5)
assert 1 << MESH_EDGE_CLUSTER_SHIFT == MESH_EDGE_CLUSTER_SIZE


@wp.struct
class MeshEdgeTree:
    """Acceleration data of one packed mesh edge set: spatial edge clusters and, for large sets, a BVH.

    Leaf ``i`` of the BVH bounds edge ``edge_start + i`` by its unscaled center plus or minus
    its half-length, both read from the packed edge centers. Sets below
    :data:`MESH_EDGE_TREE_MIN_EDGES` edges carry an empty tree (``tree.item_count == 0``).

    Every set is also split into clusters of :data:`MESH_EDGE_CLUSTER_SIZE` edges that are
    close in space. ``cluster_items[edge_start + p]`` is the set-relative index of the edge at
    position ``p`` of the clustered order, and cluster ``k`` holds positions
    ``[k * MESH_EDGE_CLUSTER_SIZE, (k + 1) * MESH_EDGE_CLUSTER_SIZE)``. Its unscaled bounding
    sphere, which contains every bounding sphere of its edges, is
    ``cluster_bounds[edge_start + k * MESH_EDGE_CLUSTER_SIZE]`` (center xyz, radius w). Both
    arrays are shared by all sets and run parallel to the packed edge arrays.
    """

    tree: ImplicitBvhData
    edge_start: wp.int32
    """Start of the edge set in the packed edge arrays; ``-1`` marks the empty sentinel."""
    max_radius: wp.float32
    """Largest unscaled edge half-length of the set [m]."""
    cluster_items: wp.array[wp.int32]
    cluster_bounds: wp.array[wp.vec4]


def empty_mesh_edge_trees(device: wp.DeviceLike = None) -> wp.array[MeshEdgeTree]:
    """Return a table holding only the sentinel, for scenes without edge acceleration data."""
    sentinel = MeshEdgeTree()
    sentinel.edge_start = -1
    return wp.array([sentinel], dtype=MeshEdgeTree, device=device)


def _morton_code(points: np.ndarray) -> np.ndarray:
    """30-bit Morton codes of ``points`` quantized over their bounding box."""
    lower = points.min(axis=0)
    extent = np.maximum(points.max(axis=0) - lower, 1.0e-30)
    q = np.clip(((points - lower) / extent * 1023.0).astype(np.int64), 0, 1023)

    def spread(x: np.ndarray) -> np.ndarray:
        x = (x | (x << 16)) & 0x030000FF
        x = (x | (x << 8)) & 0x0300F00F
        x = (x | (x << 4)) & 0x030C30C3
        return (x | (x << 2)) & 0x09249249

    return spread(q[:, 0]) | (spread(q[:, 1]) << 1) | (spread(q[:, 2]) << 2)


def mesh_edge_clusters(centers: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Group the edges of one set into clusters of :data:`MESH_EDGE_CLUSTER_SIZE` edges along a Morton curve.

    Args:
        centers: Unscaled edge centers (xyz) and half-lengths (w) [m], shape ``[count, 4]``.

    Returns:
        The set-relative edge order, shape ``[count]``, and the cluster bounds at the positions
        of the first edge of each cluster, shape ``[count, 4]`` (other rows are zero): the
        bounding-box center of the cluster's edge centers and the largest distance from it
        to a point of an edge's bounding sphere.
    """
    count = len(centers)
    order = np.lexsort((np.arange(count), _morton_code(centers[:, :3].astype(np.float64))))
    bounds = np.zeros((count, 4), dtype=np.float32)
    for first in range(0, count, MESH_EDGE_CLUSTER_SIZE):
        members = centers[order[first : first + MESH_EDGE_CLUSTER_SIZE]].astype(np.float64)
        center = 0.5 * (members[:, :3].min(axis=0) + members[:, :3].max(axis=0))
        radius = (np.linalg.norm(members[:, :3] - center, axis=1) + members[:, 3]).max()
        # Round outward so the float32 sphere still contains every edge sphere.
        bounds[first, :3] = center
        bounds[first, 3] = np.nextafter(np.float32(radius * (1.0 + 1.0e-6)), np.float32(np.inf))
    return order.astype(np.int32), bounds


def build_mesh_edge_trees(
    edge_sets: list[tuple[int, np.ndarray]], edge_count: int, device: wp.DeviceLike = None
) -> tuple[wp.array[MeshEdgeTree], list]:
    """Build a :class:`MeshEdgeTree` for every packed edge set.

    Sets with at least :data:`MESH_EDGE_TREE_MIN_EDGES` edges also get a BVH.

    Args:
        edge_sets: ``(start, centers)`` of each packed edge set, where ``centers`` holds the
            unscaled edge centers (xyz) and half-lengths (w) [m], shape ``[count, 4]``.
        edge_count: Length of the packed edge arrays.
        device: Device to build on.

    Returns:
        The table sorted by edge-set start (the sentinel alone when there is no set) and
        the objects it references, which the caller keeps alive while the table is in use.
    """
    edge_sets = [(start, centers) for start, centers in sorted(edge_sets, key=lambda item: item[0]) if len(centers)]
    if not edge_sets:
        return empty_mesh_edge_trees(device), []
    items = np.zeros(max(edge_count, 1), dtype=np.int32)
    cluster_bounds = np.zeros((max(edge_count, 1), 4), dtype=np.float32)
    for start, centers in edge_sets:
        order, bounds = mesh_edge_clusters(centers)
        items[start : start + len(centers)] = order
        cluster_bounds[start : start + len(centers)] = bounds
    items_wp = wp.array(items, dtype=wp.int32, device=device)
    bounds_wp = wp.array(cluster_bounds, dtype=wp.vec4, device=device)
    entries = []
    keep_alive: list = [items_wp, bounds_wp]
    for start, centers in edge_sets:
        entry = MeshEdgeTree()
        entry.edge_start = int(start)
        entry.max_radius = float(centers[:, 3].max())
        entry.cluster_items = items_wp
        entry.cluster_bounds = bounds_wp
        if len(centers) >= MESH_EDGE_TREE_MIN_EDGES:
            radius = centers[:, 3:4]
            lowers = wp.array(centers[:, :3] - radius, dtype=wp.vec3, device=device)
            uppers = wp.array(centers[:, :3] + radius, dtype=wp.vec3, device=device)
            tree = ImplicitBvh.from_boxes(lowers, uppers, device=device)
            entry.tree = tree.data
            keep_alive.append(tree)
        entries.append(entry)
    return wp.array(entries, dtype=MeshEdgeTree, device=device), keep_alive


@wp.func
def find_mesh_edge_tree(mesh_edge_trees: wp.array[MeshEdgeTree], edge_start: int) -> int:
    """Return the index of the tree over the edge set starting at ``edge_start``, or ``-1``."""
    lo = int(0)
    hi = mesh_edge_trees.shape[0]
    while lo < hi:
        mid = (lo + hi) // 2
        if mesh_edge_trees[mid].edge_start < edge_start:
            lo = mid + 1
        else:
            hi = mid
    if edge_start >= 0 and lo < mesh_edge_trees.shape[0]:
        if mesh_edge_trees[lo].edge_start == edge_start:
            return lo
    return -1


@wp.func
def mesh_edge_tree_query_bounds(
    sdf_lower: wp.vec3,
    sdf_upper: wp.vec3,
    threshold: float,
    inv_sdf_scale: wp.vec3,
    X_mesh_to_sdf: wp.transform,
    mesh_scale: wp.vec3,
    edge_radius_scale: float,
    max_radius: float,
) -> tuple[wp.vec3, wp.vec3]:
    """Bound, in unscaled mesh coordinates, every edge that can pass the texture-SDF cull.

    The cull accepts an edge only when its sphere, with center ``c`` and radius at most
    ``edge_radius_scale * r`` in unscaled SDF coordinates, comes within ``threshold`` of
    the SDF box. The map from unscaled mesh to unscaled SDF coordinates is
    ``edge_radius_scale``-Lipschitz and its inverse ``k``-Lipschitz, so the unscaled
    center lies within ``k * edge_radius_scale * r`` of the mapped back box grown by
    ``threshold``. Its leaf box ``c +- r`` therefore overlaps the returned box, which
    grows that box by ``(k * edge_radius_scale - 1) * max_radius`` (zero for uniform
    scales) and by a rounding margin.
    """
    center = 0.5 * (sdf_lower + sdf_upper)
    half = 0.5 * (sdf_upper - sdf_lower) + wp.vec3(threshold)
    # Unscaled to scaled SDF coordinates.
    center = wp.cw_div(center, inv_sdf_scale)
    half = wp.cw_div(half, wp.vec3(wp.abs(inv_sdf_scale[0]), wp.abs(inv_sdf_scale[1]), wp.abs(inv_sdf_scale[2])))
    # SDF frame to scaled mesh frame.
    X_sdf_to_mesh = wp.transform_inverse(X_mesh_to_sdf)
    center = wp.transform_point(X_sdf_to_mesh, center)
    rot = wp.quat_to_matrix(wp.transform_get_rotation(X_sdf_to_mesh))
    half = wp.vec3(
        wp.abs(rot[0, 0]) * half[0] + wp.abs(rot[0, 1]) * half[1] + wp.abs(rot[0, 2]) * half[2],
        wp.abs(rot[1, 0]) * half[0] + wp.abs(rot[1, 1]) * half[1] + wp.abs(rot[1, 2]) * half[2],
        wp.abs(rot[2, 0]) * half[0] + wp.abs(rot[2, 1]) * half[1] + wp.abs(rot[2, 2]) * half[2],
    )
    # Scaled to unscaled mesh coordinates.
    inv_mesh_scale, _min_mesh_scale = safe_sdf_scale_inverse(mesh_scale)
    abs_inv_mesh_scale = wp.vec3(wp.abs(inv_mesh_scale[0]), wp.abs(inv_mesh_scale[1]), wp.abs(inv_mesh_scale[2]))
    center = wp.cw_mul(center, inv_mesh_scale)
    half = wp.cw_mul(half, abs_inv_mesh_scale)
    inverse_lipschitz = wp.max(
        wp.max(1.0 / wp.abs(inv_sdf_scale[0]), 1.0 / wp.abs(inv_sdf_scale[1])), 1.0 / wp.abs(inv_sdf_scale[2])
    ) * wp.max(wp.max(abs_inv_mesh_scale[0], abs_inv_mesh_scale[1]), abs_inv_mesh_scale[2])
    grow = wp.max(inverse_lipschitz * edge_radius_scale - 1.0, 0.0) * max_radius
    # The cull and this bound round differently; a relative margin keeps the bound conservative.
    grow += 1.0e-4 * (wp.max(wp.max(wp.abs(center[0]), wp.abs(center[1])), wp.abs(center[2])) + wp.max(half))
    half = half + wp.vec3(grow)
    return center - half, center + half


@wp.func
def start_mesh_edge_tree_query(
    mesh_edge_trees: wp.array[MeshEdgeTree],
    edge_start: int,
    sdf_lower: wp.vec3,
    sdf_upper: wp.vec3,
    threshold: float,
    inv_sdf_scale: wp.vec3,
    X_mesh_to_sdf: wp.transform,
    mesh_scale: wp.vec3,
    edge_radius_scale: float,
) -> tuple[int, ImplicitBvhAabbQuery]:
    """Start the edge query of a texture-SDF pair; the tree index is ``-1`` when the edge set has no tree."""
    query = ImplicitBvhAabbQuery()
    query.node = 0
    query.item = -1
    tree_idx = find_mesh_edge_tree(mesh_edge_trees, edge_start)
    if tree_idx >= 0:
        if mesh_edge_trees[tree_idx].tree.item_count == 0:
            tree_idx = -1
    if tree_idx >= 0:
        entry = mesh_edge_trees[tree_idx]
        lower, upper = mesh_edge_tree_query_bounds(
            sdf_lower,
            sdf_upper,
            threshold,
            inv_sdf_scale,
            X_mesh_to_sdf,
            mesh_scale,
            edge_radius_scale,
            entry.max_radius,
        )
        query.lower = lower
        query.upper = upper
        query.node = wp.where(entry.tree.item_count > 0, 1, 0)
    return tree_idx, query


@wp.func
def mesh_edge_cluster_near_sdf_box(
    bounds: wp.vec4,
    mesh_scale: wp.vec3,
    X_mesh_to_sdf: wp.transform,
    inv_sdf_scale: wp.vec3,
    edge_radius_scale: float,
    sdf_lower: wp.vec3,
    sdf_upper: wp.vec3,
    threshold: float,
) -> bool:
    """Return whether any edge of a cluster can pass the texture-SDF box gate of the edge cull.

    The gate rejects an edge whose sphere, mapped to unscaled SDF coordinates, stays farther
    than ``threshold`` from the SDF box. The map is ``edge_radius_scale``-Lipschitz, so the
    mapped cluster sphere (center mapped, radius scaled) contains every mapped edge sphere,
    and the distance to the box is 1-Lipschitz: when the cluster sphere stays farther than
    ``threshold`` from the box, so does every edge sphere. A relative margin covers the
    different rounding of the two computations.
    """
    center_local = wp.cw_mul(wp.vec3(bounds[0], bounds[1], bounds[2]), mesh_scale)
    center = wp.cw_mul(wp.transform_point(X_mesh_to_sdf, center_local), inv_sdf_scale)
    radius = bounds[3] * edge_radius_scale
    clamped = wp.min(wp.max(center, sdf_lower), sdf_upper)
    magnitude = wp.max(wp.max(wp.abs(center[0]), wp.abs(center[1])), wp.abs(center[2])) + radius
    reach = radius + threshold + 1.0e-4 * magnitude
    return wp.length_sq(center - clamped) <= reach * reach


@wp.func
def clustered_mesh_edge(
    cluster_items: wp.array[wp.int32],
    edge_start: int,
    num_edges: int,
    scratch: wp.array[wp.int32],
    scratch_row: int,
    virtual_edge: int,
    valid: bool,
) -> tuple[int, bool]:
    """Map virtual edge ``i`` of the compacted clusters to its set-relative edge index."""
    edge_idx = virtual_edge
    if valid:
        cluster = scratch[scratch_row + (virtual_edge >> MESH_EDGE_CLUSTER_SHIFT)]
        position = (cluster << MESH_EDGE_CLUSTER_SHIFT) + (virtual_edge & wp.static(MESH_EDGE_CLUSTER_SIZE - 1))
        valid = position < num_edges
        if valid:
            edge_idx = cluster_items[edge_start + position]
    return edge_idx, valid


@wp.func
def scale_sdf_result_to_world(
    distance: float,
    gradient: wp.vec3,
    sdf_scale: wp.vec3,
    inv_sdf_scale: wp.vec3,
    min_sdf_scale: float,
) -> tuple[float, wp.vec3]:
    """
    Convert SDF distance and gradient from unscaled space to scaled space.

    Args:
        distance: Signed distance in unscaled SDF local space
        gradient: Gradient direction in unscaled SDF local space
        sdf_scale: The SDF shape's scale vector
        inv_sdf_scale: Precomputed 1.0 / sdf_scale
        min_sdf_scale: Precomputed min(sdf_scale) for distance scaling

    Returns:
        Tuple of (scaled_distance, scaled_gradient)
    """
    # Use min scale for conservative distance (won't miss contacts)
    scaled_distance = distance * min_sdf_scale

    # Apply inverse scale here; callers normalize after rotating the gradient
    # into world space, so normalizing before the rigid rotation is redundant.
    scaled_grad = wp.cw_mul(gradient, inv_sdf_scale)

    return scaled_distance, scaled_grad


@wp.func
def _mesh_edge_is_boundary(mesh_id: wp.uint64, a: wp.vec3, b: wp.vec3) -> bool:
    """Identify uncovered edge intervals, including split seams and duplicate indices."""
    padding = 1.0e-6 * wp.max(wp.max(wp.length(a), wp.length(b)), wp.length(b - a))
    mesh = wp.mesh_get(mesh_id)
    # Keep ordinary shared edges and isolated boundaries on the local-query
    # path. A fully covered split seam must also have neighbors at its midpoint.
    midpoint = 0.5 * (a + b)
    query = wp.mesh_query_aabb(mesh_id, midpoint - wp.vec3(padding), midpoint + wp.vec3(padding))
    candidates = int(0)
    matching = int(0)
    face = int(0)
    while wp.mesh_query_aabb_next(query, face):
        candidates += 1
        has_a = False
        has_b = False
        for corner in range(3):
            vertex = mesh.points[mesh.indices[3 * face + corner]]
            has_a = has_a or wp.length_sq(vertex - a) == 0.0
            has_b = has_b or wp.length_sq(vertex - b) == 0.0
        if has_a and has_b:
            matching += 1
            if matching > 1:
                return False
    if candidates <= 1:
        return True

    lower = wp.min(a, b) - wp.vec3(padding)
    upper = wp.max(a, b) + wp.vec3(padding)
    origin = wp.vec3d(a)
    direction = wp.vec3d(b) - origin
    length_sq = wp.length_sq(direction)
    if length_sq == wp.float64(0.0):
        return True

    # Sweep interval endpoints without allocating a variable-sized edge list.
    # Require two incident faces everywhere, so overlapping partial edges
    # cannot conceal an uncovered gap. Padding only broadens the BVH query.
    position = wp.float64(0.0)
    while position < wp.float64(1.0):
        next_position = wp.float64(1.0)
        count = int(0)
        query = wp.mesh_query_aabb(mesh_id, lower, upper)
        face = int(0)
        while wp.mesh_query_aabb_next(query, face):
            covers_position = False
            for corner in range(3):
                p = wp.vec3d(mesh.points[mesh.indices[3 * face + corner]]) - origin
                q = wp.vec3d(mesh.points[mesh.indices[3 * face + (corner + 1) % 3]]) - origin
                # Exact collinearity in double precision avoids float32 cross
                # product roundoff without welding distinct nearby vertices.
                if wp.length_sq(wp.cross(p, direction)) == wp.float64(0.0) and wp.length_sq(
                    wp.cross(q, direction)
                ) == wp.float64(0.0):
                    t_p = wp.dot(p, direction) / length_sq
                    t_q = wp.dot(q, direction) / length_sq
                    start = wp.max(wp.float64(0.0), wp.min(t_p, t_q))
                    end = wp.min(wp.float64(1.0), wp.max(t_p, t_q))
                    if end > start:
                        covers_position = covers_position or (start <= position and end > position)
                        if start > position:
                            next_position = wp.min(next_position, start)
                        if end > position:
                            next_position = wp.min(next_position, end)
            if covers_position:
                count += 1
        if count < 2:
            return True
        position = next_position
    return False


@wp.kernel(enable_backward=False)
def _mesh_edge_boundary_kernel(mesh_id: wp.uint64, edges: wp.array[wp.vec2i], boundary: wp.array[wp.int32]):
    i = wp.tid()
    mesh = wp.mesh_get(mesh_id)
    edge = edges[i]
    boundary[i] = wp.where(_mesh_edge_is_boundary(mesh_id, mesh.points[edge[0]], mesh.points[edge[1]]), 1, 0)


def compute_mesh_boundary_flags(mesh: wp.Mesh) -> np.ndarray:
    """Mark the open-boundary edges and vertices of each mesh face.

    Bit ``i`` marks the edge opposite face vertex ``i``, and bit ``3 + i``
    marks vertex ``i``. An edge is open unless two faces cover it everywhere,
    including seams split at T-junctions. A vertex is open when it touches an
    open edge. Vertices match by exact position, so seams with duplicated
    vertex indices stay shared without welding nearby geometry.

    Args:
        mesh: Finalized Warp mesh whose BVH resolves split seams.

    Returns:
        Per-face boundary bits, shape [face_count], uint8.
    """
    faces = mesh.indices.numpy().reshape(-1, 3)
    if len(faces) == 0:
        return np.zeros(0, dtype=np.uint8)
    # Adding zero folds -0 into +0, matching the kernels' exact position test.
    points = np.ascontiguousarray(mesh.points.numpy() + np.float32(0.0))
    _, position_id = np.unique(points.view(np.dtype((np.void, points.strides[0]))).ravel(), return_inverse=True)
    position_count = int(position_id.max()) + 1
    corners = position_id.reshape(-1)[faces].astype(np.int64)
    opposite = np.array([[1, 2], [0, 2], [0, 1]])
    slot_edges = np.sort(corners[:, opposite], axis=2).reshape(-1, 2)
    _, first_slot, slot_edge = np.unique(
        slot_edges[:, 0] * position_count + slot_edges[:, 1], return_index=True, return_inverse=True
    )
    edges = slot_edges[first_slot]
    # Edges shared by two faces are closed. The rest, including degenerate
    # edges, take the coverage sweep that also resolves split seams.
    slot_face = np.repeat(np.arange(len(faces), dtype=np.int64), 3)
    edge_faces = np.unique(slot_edge * len(faces) + slot_face) // len(faces)
    face_count = np.bincount(edge_faces, minlength=len(edges))
    candidates = np.flatnonzero((face_count < 2) | (edges[:, 0] == edges[:, 1]))
    open_edge = np.zeros(len(edges), dtype=bool)
    if len(candidates) > 0:
        slot = first_slot[candidates]
        candidate_edges = faces[(slot // 3)[:, None], opposite[slot % 3]]
        boundary = wp.zeros(len(candidates), dtype=wp.int32, device=mesh.device)
        wp.launch(
            _mesh_edge_boundary_kernel,
            dim=len(candidates),
            inputs=[mesh.id, wp.array(candidate_edges, dtype=wp.vec2i, device=mesh.device)],
            outputs=[boundary],
            device=mesh.device,
        )
        open_edge[candidates] = boundary.numpy() != 0
    open_vertex = np.zeros(position_count, dtype=bool)
    open_vertex[edges[open_edge].reshape(-1)] = True
    flags = open_edge[slot_edge].reshape(-1, 3) @ np.array([1, 2, 4]) + open_vertex[corners] @ np.array([8, 16, 32])
    return flags.astype(np.uint8)


@wp.func
def _boundary_feature_bit(u: float, v: float, w: float) -> int:
    """Return the open-boundary mask bit for the barycentric feature."""
    if u <= 1.0e-6 and v <= 1.0e-6:
        return 32
    if u <= 1.0e-6 and w <= 1.0e-6:
        return 16
    if v <= 1.0e-6 and w <= 1.0e-6:
        return 8
    if u <= 1.0e-6:
        return 1
    if v <= 1.0e-6:
        return 2
    if w <= 1.0e-6:
        return 4
    return 0


@wp.func
def _query_mesh_sdf(
    mesh_id: wp.uint64,
    point: wp.vec3,
    max_dist: float,
    sign_method: int,
    boundary_flags: wp.array[wp.uint8],
    boundary_start: int,
):
    """Keep pseudo-normal signs at shared features without extending open boundaries."""
    query = mesh_query_point_sign(mesh_id, point, max_dist, sign_method)
    if query.result and sign_method == MeshSignMethod.NORMAL and query.sign < 0.0 and boundary_start >= 0:
        u = query.u
        v = query.v
        feature = _boundary_feature_bit(u, v, 1.0 - u - v)
        if (int(boundary_flags[boundary_start + query.face]) & feature) != 0:
            mesh = wp.mesh_get(mesh_id)
            a = mesh.points[mesh.indices[query.face * 3]]
            b = mesh.points[mesh.indices[query.face * 3 + 1]]
            c = mesh.points[mesh.indices[query.face * 3 + 2]]
            normal = wp.normalize(wp.cross(b - a, c - a))
            delta = point - wp.mesh_eval_position(mesh_id, query.face, u, v)
            # Beyond an open boundary, the query lies outside the face prism.
            tangent = delta - wp.dot(delta, normal) * normal
            if wp.length_sq(tangent) > 1.0e-12 * wp.length_sq(delta):
                query.sign = 1.0
    return query


@wp.func
def sample_sdf_using_mesh(
    mesh_id: wp.uint64,
    world_pos: wp.vec3,
    max_dist: float,
    sign_method: int,
    boundary_flags: wp.array[wp.uint8],
    boundary_start: int,
) -> float:
    """
    Sample signed distance to mesh surface using mesh query.

    Uses a mesh sign query to find the closest point on the mesh and compute
    the signed distance. This is compatible with the return type of
    sample_sdf_extrapolated.

    Args:
        mesh_id: The mesh ID (from wp.Mesh.id)
        world_pos: Query position in mesh local coordinates
        max_dist: Maximum distance to search for closest point
        sign_method: Method used to determine the mesh query sign.
        boundary_flags: Packed per-face open-boundary bits from
            :func:`compute_mesh_boundary_flags`.
        boundary_start: Offset of this mesh's faces in ``boundary_flags``,
            or -1 to keep pseudo-normal signs at open boundaries.

    Returns:
        The signed distance value (negative inside, positive outside)
    """
    res = _query_mesh_sdf(mesh_id, world_pos, max_dist, sign_method, boundary_flags, boundary_start)

    if res.result:
        closest = wp.mesh_eval_position(mesh_id, res.face, res.u, res.v)
        return wp.length(world_pos - closest) * res.sign

    return max_dist


@wp.func
def sample_mesh_sdf_for_culling(
    mesh_id: wp.uint64,
    point: wp.vec3,
    max_dist: float,
    sign_method: int,
    boundary_flags: wp.array[wp.uint8],
    boundary_start: int,
    shape_scale: wp.vec3,
    aabb_lower: wp.vec3,
    aabb_upper: wp.vec3,
) -> float:
    """Keep a bounded closest-point miss from hiding deep interior edges.

    A failed bounded query establishes unsigned distance only. Inside the
    shape-local bounds, retry before interpreting that miss as exterior.
    Outside those bounds the usual bounded cull remains unchanged.
    """
    distance = sample_sdf_using_mesh(mesh_id, point, max_dist, sign_method, boundary_flags, boundary_start)
    local_point = wp.cw_mul(point, shape_scale)
    if distance == max_dist and wp.min(local_point - aabb_lower) >= 0.0 and wp.min(aabb_upper - local_point) >= 0.0:
        distance = sample_sdf_using_mesh(
            mesh_id, point, _MESH_QUERY_MAX_DIST, sign_method, boundary_flags, boundary_start
        )
    return distance


@wp.func
def sample_sdf_grad_using_mesh(
    mesh_id: wp.uint64,
    world_pos: wp.vec3,
    max_dist: float,
    sign_method: int,
    boundary_flags: wp.array[wp.uint8],
    boundary_start: int,
) -> tuple[float, wp.vec3]:
    """
    Sample signed distance and gradient to mesh surface using mesh query.

    Uses a mesh sign query to find the closest point on the mesh and compute
    both the signed distance and the gradient direction. This is compatible
    with the return type of sample_sdf_grad_extrapolated.

    The gradient points in the direction of increasing distance (away from the surface
    when outside, toward the surface when inside).

    Args:
        mesh_id: The mesh ID (from wp.Mesh.id)
        world_pos: Query position in mesh local coordinates
        max_dist: Maximum distance to search for closest point
        sign_method: Method used to determine the mesh query sign.
        boundary_flags: Packed per-face open-boundary bits from
            :func:`compute_mesh_boundary_flags`.
        boundary_start: Offset of this mesh's faces in ``boundary_flags``,
            or -1 to keep pseudo-normal signs at open boundaries.

    Returns:
        Tuple of (distance, gradient) where:
        - distance: Signed distance value (negative inside, positive outside)
        - gradient: Normalized direction of increasing distance
    """
    gradient = wp.vec3(0.0, 0.0, 0.0)

    res = _query_mesh_sdf(mesh_id, world_pos, max_dist, sign_method, boundary_flags, boundary_start)

    if res.result:
        closest = wp.mesh_eval_position(mesh_id, res.face, res.u, res.v)
        diff = world_pos - closest
        dist = wp.length(diff)

        if dist > 0.0:
            # Gradient points from surface toward query point, scaled by sign
            # When outside (sign > 0): gradient points away from surface (correct for SDF)
            # When inside (sign < 0): gradient points toward surface (correct for SDF)
            gradient = (diff / dist) * res.sign
        else:
            # Point is exactly on surface - use face normal
            mesh = wp.mesh_get(mesh_id)
            i0 = mesh.indices[res.face * 3 + 0]
            i1 = mesh.indices[res.face * 3 + 1]
            i2 = mesh.indices[res.face * 3 + 2]
            v0 = mesh.points[i0]
            v1 = mesh.points[i1]
            v2 = mesh.points[i2]
            face_normal = wp.normalize(wp.cross(v1 - v0, v2 - v0))
            gradient = face_normal * res.sign

        return dist * res.sign, gradient

    # No hit found - return max distance with arbitrary gradient
    return max_dist, wp.vec3(0.0, 0.0, 1.0)


@wp.func
def _scaled_feature_normal(
    mesh_id: wp.uint64, witness: wp.vec3, scale: wp.vec3, extent: wp.vec3, tolerance: float
) -> wp.vec3:
    """Sum angle-weighted incident normals at an edge or vertex in the baked metric."""
    mesh = wp.mesh_get(mesh_id)
    query = wp.mesh_query_aabb(mesh_id, witness - extent, witness + extent)
    total = wp.vec3()
    face = int(0)
    while wp.mesh_query_aabb_next(query, face):
        a = wp.cw_mul(mesh.points[mesh.indices[3 * face]] - witness, scale)
        b = wp.cw_mul(mesh.points[mesh.indices[3 * face + 1]] - witness, scale)
        c = wp.cw_mul(mesh.points[mesh.indices[3 * face + 2]] - witness, scale)
        normal = wp.cross(b - a, c - a)
        area = wp.length(normal)
        if area == 0.0:
            continue
        closest, bary, _ = triangle_closest_point(a, b, c, wp.vec3())
        if wp.length_sq(closest) > tolerance * tolerance:
            continue
        feature = _boundary_feature_bit(bary[0], bary[1], bary[2])
        angle = float(wp.pi)
        if feature == 8:
            angle = wp.atan2(area, wp.dot(b - a, c - a))
        elif feature == 16:
            angle = wp.atan2(area, wp.dot(c - b, a - b))
        elif feature == 32:
            angle = wp.atan2(area, wp.dot(a - c, b - c))
        elif feature == 0:
            angle = 2.0 * wp.pi
        total += angle * (normal / area)
    return total


@wp.func
def _scaled_texture_witness(
    mesh_id: wp.uint64,
    point_local: wp.vec3,
    scale: wp.vec3,
    inv_scale: wp.vec3,
    radius: float,
    sign_method: int,
    boundary_flags: wp.array[wp.uint8],
    boundary_start: int,
) -> wp.vec3:
    """Find the nearest triangle in the metric of a nonuniformly scaled baked texture."""
    extent = radius * wp.abs(inv_scale)
    query = wp.mesh_query_aabb(mesh_id, point_local - extent, point_local + extent)
    mesh = wp.mesh_get(mesh_id)
    best_sq = radius * radius
    best_face = int(-1)
    best_feature = int(0)
    best_normal = wp.vec3()
    offset = wp.vec3()
    face = int(0)
    while wp.mesh_query_aabb_next(query, face):
        a = wp.cw_mul(mesh.points[mesh.indices[3 * face]] - point_local, scale)
        b = wp.cw_mul(mesh.points[mesh.indices[3 * face + 1]] - point_local, scale)
        c = wp.cw_mul(mesh.points[mesh.indices[3 * face + 2]] - point_local, scale)
        normal = wp.cross(b - a, c - a)
        if wp.length_sq(normal) == 0.0:
            continue
        candidate, bary, _ = triangle_closest_point(a, b, c, wp.vec3())
        candidate_sq = wp.length_sq(candidate)
        if candidate_sq < best_sq or (candidate_sq == best_sq and (best_face < 0 or face < best_face)):
            best_sq = candidate_sq
            best_face = face
            offset = candidate
            best_normal = normal
            best_feature = _boundary_feature_bit(bary[0], bary[1], bary[2])
    if best_face >= 0 and sign_method == MeshSignMethod.NORMAL:
        if best_feature != 0:
            if boundary_start >= 0 and (int(boundary_flags[boundary_start + best_face]) & best_feature) != 0:
                unit_normal = wp.normalize(best_normal)
                tangent = offset - wp.dot(offset, unit_normal) * unit_normal
                if wp.length_sq(tangent) > 1.0e-12 * best_sq:
                    return wp.vec3()
            tolerance = 1.0e-6 * wp.sqrt(best_sq)
            witness = point_local + wp.cw_mul(offset, inv_scale)
            best_normal = _scaled_feature_normal(mesh_id, witness, scale, tolerance * wp.abs(inv_scale), tolerance)
        orientation = wp.sign(scale[0]) * wp.sign(scale[1]) * wp.sign(scale[2])
        if wp.dot(offset, best_normal) * orientation <= 0.0:
            return wp.vec3()
    return offset


@wp.func
def _recover_flat_texture_contact(
    mesh_id: wp.uint64,
    texture: TextureSDFData,
    point_unscaled: wp.vec3,
    mesh_scale: wp.vec3,
    texture_distance: float,
    sign_method: int,
    boundary_flags: wp.array[wp.uint8],
    boundary_start: int,
) -> wp.vec3:
    """Find a surface witness when an interior texture sample has no usable normal."""
    if mesh_id == wp.uint64(0):
        return wp.vec3()

    # A coarse interior cell can underestimate depth by much more than a
    # fine voxel. Bound the witness by the grid actually used at the sample.
    tolerance = _texture_sdf_cell_radius(texture, point_unscaled)
    inv_scale, _ = safe_sdf_scale_inverse(mesh_scale)
    point_local = point_unscaled
    inv_sdf_scale = inv_scale
    max_scale = float(1.0)
    if texture.scale_baked:
        point_local = wp.cw_mul(point_unscaled, inv_scale)
        inv_sdf_scale = wp.vec3(1.0)
        max_scale = wp.max(wp.abs(inv_scale))
    # Warp excludes witnesses exactly at max_dist. Widen only the search,
    # keeping the texture agreement test below inclusive at its original bound.
    search_radius = (tolerance - texture_distance) * _SDF_QUERY_RADIUS_SLACK
    query_radius = search_radius * max_scale
    hit = _query_mesh_sdf(mesh_id, point_local, query_radius, sign_method, boundary_flags, boundary_start)
    scale_abs = wp.abs(mesh_scale)
    scaled_metric = texture.scale_baked and wp.min(scale_abs) != wp.max(scale_abs)
    if hit.result and (hit.sign < 0.0 or (scaled_metric and sign_method == MeshSignMethod.NORMAL)):
        surface = wp.mesh_eval_position(mesh_id, hit.face, hit.u, hit.v)
        offset = wp.cw_mul(surface - point_local, mesh_scale)
        if scaled_metric:
            offset = _scaled_texture_witness(
                mesh_id, point_local, mesh_scale, inv_scale, search_radius, sign_method, boundary_flags, boundary_start
            )
        texture_length = wp.length(wp.cw_mul(offset, inv_sdf_scale))
        # A texture can approximate the mesh, so keep its result when the
        # exact witness disagrees with its distance in the texture's metric.
        if texture_length > 0.0 and wp.abs(texture_length + texture_distance) <= tolerance:
            return offset

    return wp.vec3()


@wp.func
def get_edge_from_mesh(
    mesh_id: wp.uint64,
    mesh_edge_indices: wp.array[wp.vec2i],
    edge_range: wp.vec2i,
    mesh_scale: wp.vec3,
    X_mesh_ws: wp.transform,
    edge_idx: int,
) -> tuple[wp.vec3, wp.vec3]:
    """Extract an edge from a mesh and transform it to world space.

    Reads the edge vertex pair from the packed ``mesh_edge_indices`` array
    using the per-shape ``edge_range`` offset, and returns both endpoints
    in world space after applying scale and transform.

    Args:
        mesh_id: The mesh ID (use wp.mesh_get to retrieve the mesh object)
        mesh_edge_indices: Packed array of all mesh edge vertex pairs.
        edge_range: ``(start, count)`` slice for this shape into ``mesh_edge_indices``.
        mesh_scale: Scale to apply to mesh vertices (component-wise)
        X_mesh_ws: Mesh world-space transform (position and rotation)
        edge_idx: Edge index within this shape (0-based)

    Returns:
        Tuple of (v0_world, v1_world) - the two edge endpoints in world space.
    """
    mesh = wp.mesh_get(mesh_id)
    edge = mesh_edge_indices[edge_range[0] + edge_idx]

    idx0 = edge[0]
    idx1 = edge[1]

    v0_local = wp.cw_mul(mesh.points[idx0], mesh_scale)
    v1_local = wp.cw_mul(mesh.points[idx1], mesh_scale)

    v0_world = wp.transform_point(X_mesh_ws, v0_local)
    v1_world = wp.transform_point(X_mesh_ws, v1_local)

    return v0_world, v1_world


@wp.func
def get_mesh_edge_precomputed(
    mesh_edge_centers: wp.array[wp.vec4],
    mesh_edge_halves: wp.array[wp.vec4],
    edge_range: wp.vec2i,
    mesh_scale: wp.vec3,
    X_mesh_ws: wp.transform,
    edge_idx: int,
) -> tuple[wp.vec3, wp.vec3, int]:
    """Extract an edge and endpoint ownership from precomputed unscaled data.

    A zero ownership code preserves legacy packed arrays by allowing both
    endpoints. Builder-generated codes use bits zero and one for the first and
    second endpoint, respectively, plus bit two to mark the encoding explicit.
    """
    packed_center = mesh_edge_centers[edge_range[0] + edge_idx]
    center_local = wp.cw_mul(wp.vec3(packed_center[0], packed_center[1], packed_center[2]), mesh_scale)
    center = wp.transform_point(X_mesh_ws, center_local)
    packed_half = mesh_edge_halves[edge_range[0] + edge_idx]
    half_local = wp.cw_mul(wp.vec3(packed_half[0], packed_half[1], packed_half[2]), mesh_scale)
    half = wp.transform_vector(X_mesh_ws, half_local)
    return center - half, center + half, int(packed_half[3])


def _create_mesh_edge_accessor_func(use_precomputed_edge_data: bool):
    """Create a mesh-edge accessor with its storage path compiled in."""

    @wp.func
    def get_edge_from_mesh_func(
        mesh_id: wp.uint64,
        mesh_edge_indices: wp.array[wp.vec2i],
        mesh_edge_centers: wp.array[wp.vec4],
        mesh_edge_halves: wp.array[wp.vec4],
        edge_range: wp.vec2i,
        mesh_scale: wp.vec3,
        X_mesh_ws: wp.transform,
        edge_idx: int,
    ) -> tuple[wp.vec3, wp.vec3, int]:
        if wp.static(use_precomputed_edge_data):
            return get_mesh_edge_precomputed(
                mesh_edge_centers, mesh_edge_halves, edge_range, mesh_scale, X_mesh_ws, edge_idx
            )
        v0, v1 = get_edge_from_mesh(mesh_id, mesh_edge_indices, edge_range, mesh_scale, X_mesh_ws, edge_idx)
        return v0, v1, 0

    return get_edge_from_mesh_func


@wp.func
def get_edge_from_heightfield(
    hfd: HeightfieldData,
    elevation_data: wp.array[wp.float32],
    X_ws: wp.transform,
    edge_idx: int,
) -> tuple[wp.vec3, wp.vec3]:
    """Extract an edge from a heightfield by linear edge index.

    Heightfield edges are enumerated in three groups:

    - Horizontal edges: ``nrow * (ncol - 1)`` edges along rows.
    - Vertical edges: ``(nrow - 1) * ncol`` edges along columns.
    - Diagonal edges: ``(nrow - 1) * (ncol - 1)`` edges across cells.

    ``hfd`` already carries the per-instance scale baked into ``hx``, ``hy``,
    ``min_z``, and ``max_z`` by the builder, so the returned vertices do not
    need a further scale multiplication.

    Args:
        hfd: Heightfield descriptor (extents are scale-baked).
        elevation_data: Flat elevation array.
        X_ws: World-space transform.
        edge_idx: Linear edge index (0-based).

    Returns:
        Tuple of (v0_world, v1_world) - the two edge endpoints in world space.
    """
    nrow = hfd.nrow
    ncol = hfd.ncol

    dx = 2.0 * hfd.hx / wp.float32(ncol - 1)
    dy = 2.0 * hfd.hy / wp.float32(nrow - 1)
    z_range = hfd.max_z - hfd.min_z
    base = hfd.data_offset

    num_h = nrow * (ncol - 1)
    num_v = (nrow - 1) * ncol

    r0 = int(0)
    c0 = int(0)
    r1 = int(0)
    c1 = int(0)

    if edge_idx < num_h:
        # Horizontal edge
        r0 = edge_idx // (ncol - 1)
        c0 = edge_idx - r0 * (ncol - 1)
        r1 = r0
        c1 = c0 + 1
    elif edge_idx < num_h + num_v:
        # Vertical edge
        local = edge_idx - num_h
        r0 = local // ncol
        c0 = local - r0 * ncol
        r1 = r0 + 1
        c1 = c0
    else:
        # Diagonal edge
        local = edge_idx - num_h - num_v
        r0 = local // (ncol - 1)
        c0 = local - r0 * (ncol - 1)
        r1 = r0 + 1
        c1 = c0 + 1

    x0 = -hfd.hx + wp.float32(c0) * dx
    y0 = -hfd.hy + wp.float32(r0) * dy
    h0 = elevation_data[base + r0 * ncol + c0]
    p0 = wp.vec3(x0, y0, hfd.min_z + h0 * z_range)

    x1 = -hfd.hx + wp.float32(c1) * dx
    y1 = -hfd.hy + wp.float32(r1) * dy
    h1 = elevation_data[base + r1 * ncol + c1]
    p1 = wp.vec3(x1, y1, hfd.min_z + h1 * z_range)

    v0_world = wp.transform_point(X_ws, p0)
    v1_world = wp.transform_point(X_ws, p1)

    return v0_world, v1_world


@wp.func
def get_edge_bounding_sphere(v0: wp.vec3, v1: wp.vec3) -> tuple[wp.vec3, float]:
    """Compute the bounding sphere for an edge (midpoint and half-length).

    Args:
        v0: First edge endpoint.
        v1: Second edge endpoint.

    Returns:
        Tuple of (midpoint, half_length).
    """
    midpoint = (v0 + v1) * 0.5
    half_length = wp.length(v1 - v0) * 0.5
    return midpoint, half_length


def _create_get_mesh_edge_bounding_sphere_func(use_precomputed_edge_data: bool):
    """Create a mesh-edge bounding-sphere accessor with its storage path compiled in."""

    @wp.func
    def get_mesh_edge_bounding_sphere_func(
        mesh_id: wp.uint64,
        mesh_edge_indices: wp.array[wp.vec2i],
        mesh_edge_centers: wp.array[wp.vec4],
        edge_range: wp.vec2i,
        mesh_scale: wp.vec3,
        X_mesh_ws: wp.transform,
        inv_sdf_scale: wp.vec3,
        radius_scale: float,
        edge_idx: int,
    ) -> tuple[wp.vec3, float]:
        if wp.static(use_precomputed_edge_data):
            center_radius = mesh_edge_centers[edge_range[0] + edge_idx]
            center_local = wp.cw_mul(wp.vec3(center_radius[0], center_radius[1], center_radius[2]), mesh_scale)
            center_scaled = wp.transform_point(X_mesh_ws, center_local)
            center = wp.cw_mul(center_scaled, inv_sdf_scale)
            return center, center_radius[3] * radius_scale

        v0, v1 = get_edge_from_mesh(mesh_id, mesh_edge_indices, edge_range, mesh_scale, X_mesh_ws, edge_idx)
        center, radius = get_edge_bounding_sphere(wp.cw_mul(v0, inv_sdf_scale), wp.cw_mul(v1, inv_sdf_scale))
        return center, radius

    return get_mesh_edge_bounding_sphere_func


@wp.func
def get_edge_count(shape_type: int, edge_range: wp.vec2i, hfd: HeightfieldData) -> int:
    """Return the number of edges for a mesh or heightfield shape."""
    if shape_type == GeoType.HFIELD:
        if hfd.nrow <= 1 or hfd.ncol <= 1:
            return 0
        return hfd.nrow * (hfd.ncol - 1) + (hfd.nrow - 1) * hfd.ncol + (hfd.nrow - 1) * (hfd.ncol - 1)
    return edge_range[1]


def _create_sdf_contact_funcs(
    enable_heightfields: bool,
    use_texture_sdf_only: bool,
    sample_sdf: Any,
    sample_pair: Any,
):
    """Generate SDF contact functions with heightfield branches eliminated at compile time.

    When ``enable_heightfields`` is False, ``wp.static`` strips all heightfield code
    paths from the generated functions, reducing register pressure and instruction
    cache footprint — especially in the bounded edge-minimization loop of
    ``do_edge_sdf_collision``.

    Args:
        enable_heightfields: When False, all heightfield code paths are compiled out.

    Returns:
        The ``do_edge_sdf_collision`` function.
    """

    @wp.func
    def _sample_sdf_at_t(
        texture_sdf: TextureSDFData,
        sdf_mesh_id: wp.uint64,
        v0: wp.vec3,
        edge_dir: wp.vec3,
        tt: float,
        use_bvh_for_sdf: bool,
        sdf_mesh_query_type: int,
        mesh_boundary_flags: wp.array[wp.uint8],
        sdf_boundary_start: int,
        sdf_is_heightfield: bool,
        hfd_sdf: HeightfieldData,
        elevation_data: wp.array[wp.float32],
    ) -> float:
        """Sample SDF at the point ``v0 + tt * edge_dir``."""
        pp = v0 + edge_dir * tt
        if wp.static(enable_heightfields):
            if sdf_is_heightfield:
                return sample_sdf_heightfield(hfd_sdf, elevation_data, pp)
            elif wp.static(use_texture_sdf_only):
                return wp.static(sample_sdf)(texture_sdf, pp)
            elif use_bvh_for_sdf:
                return sample_sdf_using_mesh(
                    sdf_mesh_id, pp, _MESH_QUERY_MAX_DIST, sdf_mesh_query_type, mesh_boundary_flags, sdf_boundary_start
                )
            else:
                return wp.static(sample_sdf)(texture_sdf, pp)
        else:
            if wp.static(use_texture_sdf_only):
                return wp.static(sample_sdf)(texture_sdf, pp)
            elif use_bvh_for_sdf:
                return sample_sdf_using_mesh(
                    sdf_mesh_id, pp, _MESH_QUERY_MAX_DIST, sdf_mesh_query_type, mesh_boundary_flags, sdf_boundary_start
                )
            else:
                return wp.static(sample_sdf)(texture_sdf, pp)

    @wp.func
    def do_edge_sdf_collision_func(
        texture_sdf: TextureSDFData,
        sdf_mesh_id: wp.uint64,
        v0: wp.vec3,
        v1: wp.vec3,
        midpoint_sdf: float,
        use_bvh_for_sdf: bool,
        sdf_mesh_query_type: int,
        mesh_boundary_flags: wp.array[wp.uint8],
        sdf_boundary_start: int,
        sdf_is_heightfield: bool,
        hfd_sdf: HeightfieldData,
        elevation_data: wp.array[wp.float32],
        precision_target: float,
    ) -> tuple[float, wp.vec3, int]:
        """Find the deepest point on an edge relative to an SDF volume.

        Minimizes the SDF value along the edge parameterized as
        ``p(t) = v0 + t * edge_dir`` for t in [0, 1]. The initial midpoint
        SDF value is provided by the caller (cached from culling). Heightfield-free
        texture searches issue the first symmetric pair together, use the three values
        to tighten the bracket, and spend the remaining three-query budget with
        Brent's method. Other SDF backends use five adaptive Brent queries.
        Both paths therefore use at most five interior queries beyond the
        cached midpoint.

        ``precision_target`` is the unscaled SDF space precision the caller
        cares about. Brent's tolerance floor is set
        to ``precision_target / edge_length / 2`` in parametric space so
        edges much shorter than the target precision exit Brent in 0
        queries (the midpoint is already accurate enough).

        After the interior search, evaluates both endpoints. Nonconvex SDFs
        can have multiple wells along an edge, so a local Brent bracket
        cannot exclude either endpoint from containing a deeper minimum.

        The endpoint result is zero for an interior winner, one for ``v0``,
        and two for ``v1`` so duplicate corner contacts can honor edge ownership.

        Returns:
            Tuple of (distance, contact_point, endpoint).
        """
        golden = 0.3819660112501051  # (3 - sqrt(5)) / 2
        edge_dir = v1 - v0
        edge_length_sq = wp.length_sq(edge_dir)
        inv_edge_length = float(1.0e12)
        if edge_length_sq > 0.0:
            inv_edge_length = _sdf_rsqrt_rn(edge_length_sq)

        # Parametric tolerance floor: skip Brent for edges where the
        # midpoint already meets ``precision_target``. Zero-length edges
        # trivially meet any positive precision.
        tol_floor = 0.5 * precision_target * inv_edge_length

        # Initialize Brent's method at the midpoint (SDF value from culling)
        a = float(0.0)
        b = float(1.0)
        x = float(0.5)
        w = float(0.5)
        v_brent = float(0.5)
        fx = midpoint_sdf
        fw = fx
        fv = fx
        d_step = float(0.0)
        e_step = float(0.0)

        if wp.static(use_texture_sdf_only and not enable_heightfields) and tol_floor < 0.25:
            offset = 0.5 * golden
            left = 0.5 - offset
            right = 0.5 + offset
            pair_values = wp.static(sample_pair)(
                texture_sdf,
                v0 + edge_dir * left,
                v0 + edge_dir * right,
            )
            f_left = pair_values[0]
            f_right = pair_values[1]

            if f_left < fx and f_left <= f_right:
                b = 0.5
                x = left
                fx = f_left
                w = 0.5
                fw = midpoint_sdf
                v_brent = right
                fv = f_right
            elif f_right < fx:
                a = 0.5
                x = right
                fx = f_right
                w = 0.5
                fw = midpoint_sdf
                v_brent = left
                fv = f_left
            else:
                a = left
                b = right
                w = left
                fw = f_left
                v_brent = right
                fv = f_right
        for _iter in range(wp.static(3 if use_texture_sdf_only and not enable_heightfields else 5)):
            m = 0.5 * (a + b)
            tol = wp.max(1.0e-2 * wp.abs(x) + 1.0e-8, tol_floor)
            tol2 = 2.0 * tol

            if wp.abs(x - m) <= tol2 - 0.5 * (b - a):
                break

            # Try inverse parabolic interpolation
            use_parabolic = False
            p_num = float(0.0)
            q_denom = float(0.0)
            trial = float(0.0)

            if wp.abs(e_step) > tol:
                r = (x - w) * (fx - fv)
                q_denom = (x - v_brent) * (fx - fw)
                p_num = (x - v_brent) * q_denom - (x - w) * r
                q_denom = 2.0 * (q_denom - r)
                if q_denom > 0.0:
                    p_num = -p_num
                else:
                    q_denom = -q_denom

                # Check if parabolic step is acceptable
                if wp.abs(p_num) < 0.5 * wp.abs(q_denom * e_step):
                    trial = p_num / q_denom
                    u_trial = x + trial
                    if u_trial - a >= tol2 and b - u_trial >= tol2:
                        use_parabolic = True

            if use_parabolic:
                e_step = d_step
                d_step = trial
            else:
                # Golden section step
                if x >= m:
                    e_step = a - x
                else:
                    e_step = b - x
                d_step = golden * e_step

            # Evaluate new point
            if wp.abs(d_step) >= tol:
                u = x + d_step
            else:
                if d_step > 0.0:
                    u = x + tol
                else:
                    u = x - tol

            fu = _sample_sdf_at_t(
                texture_sdf,
                sdf_mesh_id,
                v0,
                edge_dir,
                u,
                use_bvh_for_sdf,
                sdf_mesh_query_type,
                mesh_boundary_flags,
                sdf_boundary_start,
                sdf_is_heightfield,
                hfd_sdf,
                elevation_data,
            )

            # Update bracket
            if fu <= fx:
                if u < x:
                    b = x
                else:
                    a = x
                v_brent = w
                fv = fw
                w = x
                fw = fx
                x = u
                fx = fu
            else:
                if u < x:
                    a = u
                else:
                    b = u
                if fu <= fw or w == x:
                    v_brent = w
                    fv = fw
                    w = u
                    fw = fu
                elif fu <= fv or v_brent == x or v_brent == w:
                    v_brent = u
                    fv = fu

        # Brent's bracket only describes the local interior search. Always
        # retain endpoint coverage, including for nonconvex distance fields.
        best_endpoint = int(0)
        best_t = x
        best_f = fx
        endpoint_values = wp.vec2(0.0)
        if wp.static(use_texture_sdf_only and not enable_heightfields):
            endpoint_values = wp.static(sample_pair)(texture_sdf, v0, v1)
        else:
            endpoint_values[0] = _sample_sdf_at_t(
                texture_sdf,
                sdf_mesh_id,
                v0,
                edge_dir,
                0.0,
                use_bvh_for_sdf,
                sdf_mesh_query_type,
                mesh_boundary_flags,
                sdf_boundary_start,
                sdf_is_heightfield,
                hfd_sdf,
                elevation_data,
            )
            endpoint_values[1] = _sample_sdf_at_t(
                texture_sdf,
                sdf_mesh_id,
                v0,
                edge_dir,
                1.0,
                use_bvh_for_sdf,
                sdf_mesh_query_type,
                mesh_boundary_flags,
                sdf_boundary_start,
                sdf_is_heightfield,
                hfd_sdf,
                elevation_data,
            )
        if endpoint_values[0] < best_f:
            best_t = 0.0
            best_f = endpoint_values[0]
            best_endpoint = 1
        if endpoint_values[1] < best_f:
            best_t = 1.0
            best_f = endpoint_values[1]
            best_endpoint = 2

        p = v0 + edge_dir * best_t

        return best_f, p, best_endpoint

    return do_edge_sdf_collision_func


@wp.kernel(enable_backward=False)
def compute_mesh_mesh_edge_counts(
    shape_pairs_mesh_mesh: wp.array[wp.vec2i],
    shape_pairs_mesh_mesh_count: wp.array[int],
    shape_edge_range: wp.array[wp.vec2i],
    shape_heightfield_index: wp.array[wp.int32],
    heightfield_data: wp.array[HeightfieldData],
    shape_sdf_index: wp.array[wp.int32],
    texture_sdf_table: wp.array[TextureSDFData],
    mesh_edge_trees: wp.array[MeshEdgeTree],
    edge_counts: wp.array[wp.int32],
    total_edge_count: wp.array[wp.int32],
    total_num_threads: int,
):
    """Compute per-pair edge counts for mesh-mesh (or heightfield-mesh) pairs.

    Sums the edge counts of both shapes in each pair — each shape may be
    a triangle mesh or a heightfield. Threads stride over the active pair
    prefix and accumulate its total edge count. An edge set with a
    :class:`MeshEdgeTree` facing a texture SDF only visits the edges near that
    SDF, so it counts as one block's worth of edges at most.
    """
    pair_count = wp.min(shape_pairs_mesh_mesh_count[0], shape_pairs_mesh_mesh.shape[0])
    for i in range(wp.tid(), pair_count, total_num_threads):
        pair_encoded = shape_pairs_mesh_mesh[i]
        has_hfield = (pair_encoded[0] & SHAPE_PAIR_HFIELD_BIT) != 0
        pair = wp.vec2i(pair_encoded[0] & SHAPE_PAIR_INDEX_MASK, pair_encoded[1])
        pair_edges = int(0)
        for mode in range(2):
            is_hfield = has_hfield and mode == 0
            shape_idx = pair[mode]
            if is_hfield:
                hfd = heightfield_data[shape_heightfield_index[shape_idx]]
                pair_edges += get_edge_count(GeoType.HFIELD, wp.vec2i(-1, 0), hfd)
            else:
                edge_range = shape_edge_range[shape_idx]
                edge_count = edge_range[1]
                other_sdf = shape_sdf_index[pair[1 - mode]]
                if not has_hfield and other_sdf >= 0 and other_sdf < texture_sdf_table.shape[0]:
                    if texture_sdf_table[other_sdf].coarse_texture.width > 0:
                        edge_set = find_mesh_edge_tree(mesh_edge_trees, edge_range[0])
                        if edge_set >= 0:
                            if mesh_edge_trees[edge_set].tree.item_count > 0:
                                edge_count = wp.min(edge_count, MESH_SDF_BLOCK_DIM)
                pair_edges += edge_count
        edge_counts[i] = wp.int32(pair_edges)
        wp.atomic_add(total_edge_count, 0, pair_edges)


@wp.kernel(enable_backward=False)
def compute_block_counts_from_weights(
    total_weight_arr: wp.array[wp.int32],
    weights: wp.array[wp.int32],
    pair_count_arr: wp.array[int],
    max_pairs: int,
    target_blocks: int,
    block_counts: wp.array[wp.int32],
    total_num_threads: int,
):
    """Convert per-pair weights to block counts using adaptive load balancing.

    Reads the scalar total weight to compute the adaptive
    ``weight_per_block`` threshold, then assigns each active pair a block
    count proportional to its weight.
    """
    pair_count = wp.min(pair_count_arr[0], max_pairs)
    for i in range(wp.tid(), pair_count, total_num_threads):
        total_weight = total_weight_arr[0]
        weight_per_block = int(total_weight)
        if target_blocks > 0 and total_weight > 0:
            weight_per_block = wp.max(256, total_weight // target_blocks)

        w = int(weights[i])
        if weight_per_block > 0:
            blocks = wp.max(1, (w + weight_per_block - 1) // weight_per_block)
        else:
            blocks = 1
        block_counts[i] = wp.int32(blocks)


def compute_mesh_mesh_block_offsets_scan(
    shape_pairs_mesh_mesh: wp.array[wp.vec2i],
    shape_pairs_mesh_mesh_count: wp.array[int],
    shape_edge_range: wp.array[wp.vec2i],
    shape_heightfield_index: wp.array[wp.int32],
    heightfield_data: wp.array[HeightfieldData],
    shape_sdf_index: wp.array[wp.int32],
    texture_sdf_table: wp.array[TextureSDFData],
    mesh_edge_trees: wp.array[MeshEdgeTree],
    target_blocks: int,
    block_offsets: wp.array[wp.int32],
    block_counts: wp.array[wp.int32],
    total_edge_count: wp.array[wp.int32],
    total_num_threads: int,
    device: str | None = None,
    record_tape: bool = True,
) -> None:
    """Compute mesh-mesh block offsets using parallel kernels and array_scan.

    Runs a three-stage parallel pipeline: per-pair edge counts and scalar
    accumulation, adaptive block counts, then an exclusive scan into
    ``block_offsets``.
    """
    n = block_counts.shape[0]
    launch_threads = min(n, total_num_threads)
    # Step 1: compute per-pair edge counts in parallel
    wp.launch(
        kernel=compute_mesh_mesh_edge_counts,
        dim=launch_threads,
        inputs=[
            shape_pairs_mesh_mesh,
            shape_pairs_mesh_mesh_count,
            shape_edge_range,
            shape_heightfield_index,
            heightfield_data,
            shape_sdf_index,
            texture_sdf_table,
            mesh_edge_trees,
            block_counts,  # reuse as temp storage for edge counts
            total_edge_count,
            launch_threads,
        ],
        device=device,
        record_tape=record_tape,
    )
    # Step 2: compute per-pair block counts using the scalar total.
    wp.launch(
        kernel=compute_block_counts_from_weights,
        dim=launch_threads,
        inputs=[
            total_edge_count,
            block_counts,  # still holds per-pair edge counts, including heightfield edges
            shape_pairs_mesh_mesh_count,
            shape_pairs_mesh_mesh.shape[0],
            target_blocks,
            block_offsets,  # reuse as temp for block counts
            launch_threads,
        ],
        device=device,
        record_tape=record_tape,
    )
    # Step 3: exclusive scan of block counts → block_offsets
    wp.utils.array_scan(block_offsets, block_offsets, inclusive=False)


@lru_cache
def create_narrow_phase_process_mesh_mesh_contacts_kernel(
    writer_func: Any,
    enable_heightfields: bool = True,
    reduce_contacts: bool = False,
    speculative: bool = False,
    use_precomputed_edge_data: bool = False,
    use_texture_sdf_only: bool = False,
    use_identity_sdf_scale: bool = False,
    deterministic_reduction: bool = False,
    flat_pass: bool | None = None,
):
    """Create a mesh-mesh (or heightfield-mesh) SDF contact kernel.

    The edges of each shape in a pair are tested against the other shape's
    SDF, in two passes with the roles swapped.

    Args:
        writer_func: Contact writer function called for each generated contact.
        enable_heightfields: When False, heightfield code paths are compiled out.
        reduce_contacts: If True, return the variant that feeds the global
            contact reducer.
        speculative: Enable speculative contact admission.
        use_precomputed_edge_data: Read mesh edges from precomputed unscaled
            edge data instead of the mesh vertex and index buffers.
        use_texture_sdf_only: Use textures for the edge search when every mesh
            SDF has a texture representation. Flat interior samples can still
            use the mesh to recover their contact normal.
        use_identity_sdf_scale: Compile out SDF scale conversions; requires
            ``use_texture_sdf_only``.
        flat_pass: With split GPU reduction, process ordinary samples (False) or
            revisit blocks containing flat samples (True). None processes both together.
        deterministic_reduction: Use deterministic contact reduction. Only
            applies when ``reduce_contacts`` is True.

    Returns:
        The mesh-SDF contact kernel, or its global-reduction variant when
        ``reduce_contacts`` is True.

    Raises:
        ValueError: If ``use_identity_sdf_scale`` is set without
            ``use_texture_sdf_only``.
    """
    if use_identity_sdf_scale and not use_texture_sdf_only:
        raise ValueError("identity SDF scale specialization requires texture-only SDFs")
    # The reducer mode is tested inside fully unrolled directional loops. Keep
    # one bounded specialization for reduced mesh-SDF kernels so those checks
    # and their inactive packing path fold away; non-reduced kernels share the
    # default variant because they never call the reducer.
    deterministic_reduction = bool(reduce_contacts and deterministic_reduction)
    reducer_deterministic = 1 if deterministic_reduction else 0
    do_edge_sdf_collision = _create_sdf_contact_funcs(
        enable_heightfields, use_texture_sdf_only, texture_sample_sdf_hw, _texture_sample_sdf_hw_pair
    )
    sample_clamped = _texture_sample_sdf_hw_clamped
    sample_grad = texture_sample_sdf_grad_only_hw
    get_mesh_edge_specialized = _create_mesh_edge_accessor_func(use_precomputed_edge_data)
    get_mesh_edge_bounding_sphere_specialized = _create_get_mesh_edge_bounding_sphere_func(use_precomputed_edge_data)

    @wp.func
    def contact_geometry(
        dist_unscaled: float,
        point_unscaled: wp.vec3,
        texture_sdf: TextureSDFData,
        use_bvh_for_sdf: bool,
        sdf_is_hfield: bool,
        hfd_sdf: HeightfieldData,
        heightfield_elevations: wp.array[float],
        mesh_id_sdf: wp.uint64,
        mesh_scale_sdf: wp.vec3,
        sdf_mesh_query_type: int,
        mesh_boundary_flags: wp.array[wp.uint8],
        sdf_boundary_start: int,
        sdf_scale: wp.vec3,
        inv_sdf_scale: wp.vec3,
        min_sdf_scale: float,
        X_sdf_ws: wp.transform,
    ) -> tuple[float, wp.vec3, wp.vec3, bool]:
        """Resolve the surface witnesses once the edge search accepts a candidate."""
        if wp.static(enable_heightfields) and sdf_is_hfield:
            dist_unscaled, direction_unscaled = sample_sdf_grad_heightfield(
                hfd_sdf, heightfield_elevations, point_unscaled
            )
        elif wp.static(not use_texture_sdf_only) and use_bvh_for_sdf:
            dist_unscaled, direction_unscaled = sample_sdf_grad_using_mesh(
                mesh_id_sdf,
                point_unscaled,
                _MESH_QUERY_MAX_DIST,
                sdf_mesh_query_type,
                mesh_boundary_flags,
                sdf_boundary_start,
            )
        else:
            direction_unscaled = wp.static(sample_grad)(texture_sdf, point_unscaled)
        if wp.static(use_identity_sdf_scale):
            dist = dist_unscaled
            direction = direction_unscaled
            point = point_unscaled
        else:
            dist, direction = scale_sdf_result_to_world(
                dist_unscaled, direction_unscaled, sdf_scale, inv_sdf_scale, min_sdf_scale
            )
            point = wp.cw_mul(point_unscaled, sdf_scale)
        flat = not sdf_is_hfield and not use_bvh_for_sdf and dist < 0.0 and wp.length_sq(direction_unscaled) < 1.0e-6
        if wp.static(flat_pass is not False) and flat:
            witness = _recover_flat_texture_contact(
                mesh_id_sdf,
                texture_sdf,
                point_unscaled,
                mesh_scale_sdf,
                dist_unscaled,
                sdf_mesh_query_type,
                mesh_boundary_flags,
                sdf_boundary_start,
            )
            if wp.length_sq(witness) > 0.0:
                direction = witness
                dist = -wp.length(witness)
        point_world = wp.transform_point(X_sdf_ws, point)

        direction_world = wp.transform_vector(X_sdf_ws, direction)
        direction_len_sq = wp.length_sq(direction_world)
        if direction_len_sq > 0.0:
            direction_world = direction_world * _sdf_rsqrt_rn(direction_len_sq)
        else:
            fallback_dir = point_world - wp.transform_get_translation(X_sdf_ws)
            fallback_len_sq = wp.length_sq(fallback_dir)
            if fallback_len_sq > 0.0:
                direction_world = fallback_dir * _sdf_rsqrt_rn(fallback_len_sq)
            else:
                direction_world = wp.vec3(0.0, 1.0, 0.0)

        return dist, point_world, direction_world, flat

    # Derive a stable module name from the factory arguments so that
    # identical configurations share the compiled CUDA kernel.  This is
    # critical for deterministic contact generation: two CollisionPipeline
    # instances with the same writer_func must execute the exact same
    # compiled code, otherwise FMA-fusion or register-allocation
    # differences between independent JIT compilations can produce subtly
    # different floating-point results, breaking bit-exact reproducibility.
    _module = (
        f"sdf_contact_{writer_func.__name__}_{enable_heightfields}_{reduce_contacts}_"
        f"{speculative}_{use_precomputed_edge_data}_{use_texture_sdf_only}_{use_identity_sdf_scale}_"
        f"{deterministic_reduction}_{flat_pass}"
    )

    wp.set_module_options(WARP_DETERMINISM_OFF, module=_module)

    @wp.kernel(enable_backward=False, module=_module)
    def mesh_sdf_collision_kernel(
        shape_data: wp.array[wp.vec4],
        shape_transform: wp.array[wp.transform],
        shape_source: wp.array[wp.uint64],
        texture_sdf_table: wp.array[TextureSDFData],
        shape_sdf_index: wp.array[wp.int32],
        shape_mesh_properties: wp.array[wp.int32],
        mesh_boundary_flags: wp.array[wp.uint8],
        shape_mesh_boundary_start: wp.array[wp.int32],
        shape_gap: wp.array[float],
        shape_base_gap: wp.array[float],
        shape_linear_velocity: wp.array[wp.vec3],
        shape_angular_velocity: wp.array[wp.vec3],
        collision_update_dt: float,
        max_speculative_extension: float,
        _shape_collision_aabb_lower: wp.array[wp.vec3],
        _shape_collision_aabb_upper: wp.array[wp.vec3],
        _shape_voxel_resolution: wp.array[wp.vec3i],
        shape_pairs_mesh_mesh: wp.array[wp.vec2i],
        shape_pairs_mesh_mesh_count: wp.array[int],
        recovery: MeshRecoveryData,
        shape_heightfield_index: wp.array[wp.int32],
        heightfield_data: wp.array[HeightfieldData],
        heightfield_elevations: wp.array[wp.float32],
        mesh_edge_indices: wp.array[wp.vec2i],
        mesh_edge_centers: wp.array[wp.vec4],
        mesh_edge_halves: wp.array[wp.vec4],
        shape_edge_range: wp.array[wp.vec2i],
        mesh_edge_trees: wp.array[MeshEdgeTree],
        edge_cluster_scratch: wp.array[wp.int32],
        writer_data: Any,
        total_num_blocks: int,
    ):
        """Process mesh-mesh and mesh-heightfield collisions using SDF-based detection."""
        block_id, t = wp.tid()

        pair_count = wp.min(shape_pairs_mesh_mesh_count[0], shape_pairs_mesh_mesh.shape[0])

        edge_stack = wp.tile_stack(capacity=STACK_CAPACITY, dtype=EdgeCullResult)
        # ``progress[0]`` is the next edge index the upcoming cooperative
        # culling pass should start from (a high-water mark, not a count):
        # each thread ``t`` evaluates ``progress[0] + t`` and the counter
        # advances by ``wp.block_dim()`` per pass.
        progress = wp.tile_zeros(shape=1, dtype=int, storage="shared")

        # Strided loop over pairs
        for pair_idx in range(block_id, pair_count, total_num_blocks):
            pair_encoded = shape_pairs_mesh_mesh[pair_idx]
            if pair_was_recovered(recovery, pair_encoded):
                continue
            shape_a = pair_encoded[0]
            shape_b = pair_encoded[1]
            if wp.static(enable_heightfields):
                has_hfield = (shape_a & SHAPE_PAIR_HFIELD_BIT) != 0
                shape_a = shape_a & SHAPE_PAIR_INDEX_MASK
            else:
                has_hfield = False

            gap_sum = shape_gap[shape_a] + shape_gap[shape_b]
            base_gap_sum = shape_base_gap[shape_a] + shape_base_gap[shape_b]

            for mode in range(2):
                tri_shape = shape_a if mode == 0 else shape_b
                sdf_shape = shape_b if mode == 0 else shape_a

                if wp.static(enable_heightfields):
                    tri_is_hfield = has_hfield and mode == 0
                    sdf_is_hfield = has_hfield and mode == 1
                else:
                    tri_is_hfield = False
                    sdf_is_hfield = False
                tri_type = GeoType.HFIELD if tri_is_hfield else GeoType.MESH

                mesh_id_tri = shape_source[tri_shape]
                mesh_id_sdf = shape_source[sdf_shape]

                # Edge carriers need a mesh source unless they are heightfields.
                if not tri_is_hfield and mesh_id_tri == wp.uint64(0):
                    continue

                hfd_tri = HeightfieldData()
                hfd_sdf = HeightfieldData()
                if wp.static(enable_heightfields):
                    if tri_is_hfield:
                        hfd_tri = heightfield_data[shape_heightfield_index[tri_shape]]
                    if sdf_is_hfield:
                        hfd_sdf = heightfield_data[shape_heightfield_index[sdf_shape]]
                sdf_mesh_query_type = resolve_mesh_sign_method(shape_mesh_properties[sdf_shape])
                sdf_boundary_start = shape_mesh_boundary_start[sdf_shape]

                # SDF availability: heightfields always use on-the-fly evaluation
                use_bvh_for_sdf = False
                if not sdf_is_hfield:
                    sdf_idx = shape_sdf_index[sdf_shape]
                    if wp.static(not use_texture_sdf_only):
                        use_bvh_for_sdf = sdf_idx < 0 or sdf_idx >= texture_sdf_table.shape[0]
                        if not use_bvh_for_sdf:
                            use_bvh_for_sdf = texture_sdf_table[sdf_idx].coarse_texture.width == 0
                        if use_bvh_for_sdf and mesh_id_sdf == wp.uint64(0):
                            continue

                scale_data_tri = shape_data[tri_shape]
                scale_data_sdf = shape_data[sdf_shape]
                mesh_scale_tri = wp.vec3(scale_data_tri[0], scale_data_tri[1], scale_data_tri[2])
                mesh_scale_sdf = wp.vec3(scale_data_sdf[0], scale_data_sdf[1], scale_data_sdf[2])

                X_tri_ws = shape_transform[tri_shape]
                X_sdf_ws = shape_transform[sdf_shape]

                # Determine sdf_scale for the SDF query.
                # Heightfields always use scale=identity, since SDF is directly sampled
                # from elevation grid. For texture SDF, override to identity when scale
                # is already baked. For BVH fallback, use the shape scale.
                texture_sdf = TextureSDFData()
                if sdf_is_hfield:
                    sdf_scale = wp.vec3(1.0, 1.0, 1.0)
                else:
                    if not use_bvh_for_sdf:
                        texture_sdf = texture_sdf_table[sdf_idx]
                    if wp.static(use_identity_sdf_scale):
                        sdf_scale = wp.vec3(1.0, 1.0, 1.0)
                    else:
                        sdf_scale = mesh_scale_sdf
                        if not use_bvh_for_sdf and texture_sdf.scale_baked:
                            sdf_scale = wp.vec3(1.0, 1.0, 1.0)

                X_mesh_to_sdf = wp.transform_multiply(wp.transform_inverse(X_sdf_ws), X_tri_ws)

                triangle_mesh_margin = scale_data_tri[3]
                sdf_mesh_margin = scale_data_sdf[3]

                if wp.static(use_identity_sdf_scale):
                    inv_sdf_scale = wp.vec3(1.0, 1.0, 1.0)
                    min_sdf_scale = float(1.0)
                    edge_radius_scale = float(1.0)
                else:
                    inv_sdf_scale, min_sdf_scale = safe_sdf_scale_inverse(sdf_scale)
                    edge_radius_scale = wp.max(
                        wp.max(wp.abs(inv_sdf_scale[0]), wp.abs(inv_sdf_scale[1])), wp.abs(inv_sdf_scale[2])
                    )

                # Precomputed edge radii are unscaled; max|scale| keeps their bounding spheres conservative.
                edge_radius_scale *= wp.max(
                    wp.max(wp.abs(mesh_scale_tri[0]), wp.abs(mesh_scale_tri[1])), wp.abs(mesh_scale_tri[2])
                )
                margin_sum = triangle_mesh_margin + sdf_mesh_margin
                contact_threshold = mesh_search_envelope(gap_sum, margin_sum)
                contact_threshold_unscaled = contact_threshold / min_sdf_scale
                use_texture_sdf_for_search = False
                texture_voxel_radius = float(0.0)
                if wp.static(enable_heightfields):
                    if not sdf_is_hfield and not use_bvh_for_sdf:
                        use_texture_sdf_for_search = True
                        texture_voxel_radius = texture_sdf.voxel_radius
                elif not use_bvh_for_sdf:
                    use_texture_sdf_for_search = True
                    texture_voxel_radius = texture_sdf.voxel_radius
                search_precision_unscaled = mesh_sdf_contact_search_precision(
                    margin_sum,
                    min_sdf_scale,
                    texture_voxel_radius,
                    use_texture_sdf_for_search,
                )

                edge_range_tri = shape_edge_range[tri_shape]
                num_edges = get_edge_count(tri_type, edge_range_tri, hfd_tri)

                # Required barrier before the reset: a warp still evaluating the
                # previous pass's exit test would otherwise read the new value,
                # re-enter that loop, and spin, because only thread 0 advances
                # ``progress``.
                wp.tile_stack_clear(edge_stack)
                wp.tile_scatter_masked(progress, 0, 0, t == 0)

                sdf_is_heightfield = sdf_is_hfield
                sdf_aabb_lower = texture_sdf.sdf_box_lower
                sdf_aabb_upper = texture_sdf.sdf_box_upper

                # Against a texture SDF, a large edge set visits only the edges
                # its tree reports near the SDF box (a superset of the edges the
                # cull below accepts) instead of walking all of them.
                edge_tree_idx = int(-1)
                edge_query = ImplicitBvhAabbQuery()
                if not tri_is_hfield and not sdf_is_hfield and not use_bvh_for_sdf:
                    edge_tree_idx, edge_query = start_mesh_edge_tree_query(
                        mesh_edge_trees,
                        edge_range_tri[0],
                        sdf_aabb_lower,
                        sdf_aabb_upper,
                        contact_threshold_unscaled,
                        inv_sdf_scale,
                        X_mesh_to_sdf,
                        mesh_scale_tri,
                        edge_radius_scale,
                    )

                # Smaller edge sets against a texture SDF walk only the edges of
                # their clusters whose bounding spheres pass the SDF box gate of
                # the cull below (a superset of the edges it accepts).
                cluster_set = int(-1)
                if edge_tree_idx < 0 and not tri_is_hfield and not sdf_is_hfield and not use_bvh_for_sdf:
                    cluster_set = find_mesh_edge_tree(mesh_edge_trees, edge_range_tri[0])
                cluster_items = mesh_edge_trees[wp.max(cluster_set, 0)].cluster_items
                cluster_bounds = mesh_edge_trees[wp.max(cluster_set, 0)].cluster_bounds
                cluster_window = int(0)
                cluster_stop = int(0)
                edge_end = num_edges
                if cluster_set >= 0:
                    cluster_stop = (num_edges + wp.static(MESH_EDGE_CLUSTER_SIZE - 1)) >> MESH_EDGE_CLUSTER_SHIFT
                    edge_end = int(0)

                # Tree-backed edge sets: expand the query's overlapping nodes breadth-first
                # until the frontier would outgrow the block, then lane ``l`` walks frontier
                # subtree ``l`` alone. The walks visit every hit of the query once and
                # run side by side, instead of every lane stepping through all hits in turn.
                walk_root = int(0)
                if edge_tree_idx >= 0:
                    edge_tree = mesh_edge_trees[edge_tree_idx].tree
                    frontier_row = block_id * wp.block_dim()
                    if t == 0:
                        edge_cluster_scratch[frontier_row] = 1
                    frontier_count = wp.where(edge_query.node > 0, 1, 0)
                    # Barrier: the root entry is visible.
                    wp.tile_stack_clear(edge_stack)
                    expanding = bool(True)
                    while expanding and frontier_count > 0 and 2 * frontier_count <= wp.block_dim():
                        node = int(0)
                        if t < frontier_count:
                            node = edge_cluster_scratch[frontier_row + t]
                        internal = node > 0 and node < edge_tree.leaf_base
                        # Leaves stay; internal nodes give way to their overlapping children.
                        first = node
                        keep_first = node > 0 and not internal
                        keep_second = bool(False)
                        if internal:
                            first = 2 * node
                            keep_first = implicit_bvh_node_overlaps(
                                edge_tree, first, edge_query.lower, edge_query.upper
                            )
                            keep_second = implicit_bvh_node_overlaps(
                                edge_tree, first + 1, edge_query.lower, edge_query.upper
                            )
                        expanding = wp.tile_extract(wp.tile_max(wp.tile(wp.where(internal, 1, 0))), 0) > 0
                        # Entries keep lane order, so every block of the pair builds the same
                        # frontier and the blocks split it exactly.
                        kept = wp.tile(wp.where(keep_first, 1, 0) + wp.where(keep_second, 1, 0))
                        offsets = wp.tile_scan_exclusive(kept)
                        offset = wp.tile_extract(offsets, t)
                        frontier_count = wp.tile_extract(wp.tile_sum(kept), 0)
                        # Barrier: every lane has read its node before the row is rewritten.
                        wp.tile_stack_clear(edge_stack)
                        if keep_first:
                            edge_cluster_scratch[frontier_row + offset] = first
                            offset += 1
                        if keep_second:
                            edge_cluster_scratch[frontier_row + offset] = first + 1
                        # Barrier: the new row is visible before the next round reads it.
                        wp.tile_stack_clear(edge_stack)
                    walk_entry = t
                    if walk_entry < frontier_count:
                        walk_root = edge_cluster_scratch[frontier_row + walk_entry]
                    edge_query.node = walk_root
                    # Barrier: the scratch row is read before any later reuse.
                    wp.tile_stack_clear(edge_stack)

                # Cooperative edge-culling + processing. Each outer
                # iteration (a) fills the tile stack with up to
                # ``block_dim`` accepted edges via cooperative pushes,
                # (b) fully drains the stack, processing every accepted
                # edge through ``do_edge_sdf_collision``, and
                # (c) clears the stack (already empty), a uniformly-called
                # block barrier before the exit test. Thread 0 alone
                # writes ``progress`` and every warp reads it, so each
                # write must follow a barrier after the last reads: the
                # push before each advance, and the clear before the reset
                # at the start of each pass. Draining is essential: a single
                # ``tile_stack_pop`` only removes ``block_dim`` items, so
                # if the inner push loop overshot (the push gate caps
                # pre-push count at ``block_dim - 1`` but the cooperative
                # push itself adds up to ``block_dim`` more) the
                # remainder must be popped before we advance the progress
                # counter — otherwise those edges would be silently
                # dropped by the trailing ``tile_stack_clear``.
                # This block is duplicated in
                # ``mesh_sdf_collision_global_reduce_kernel`` (different
                # edge range and contact writer) — keep the two in sync.
                while wp.tile_extract(progress, 0) < edge_end or cluster_window < cluster_stop:
                    capacity = wp.block_dim()
                    if wp.tile_extract(progress, 0) >= edge_end:
                        # The stack is empty here. Gather the next window's clusters
                        # that pass the SDF box gate into this block's scratch row;
                        # survivor ``i // MESH_EDGE_CLUSTER_SIZE`` then backs virtual
                        # edge ``i``. Keep in sync with the global-reduce twin.
                        cluster = cluster_window + t
                        survives = False
                        if cluster < cluster_stop:
                            survives = mesh_edge_cluster_near_sdf_box(
                                cluster_bounds[edge_range_tri[0] + (cluster << MESH_EDGE_CLUSTER_SHIFT)],
                                mesh_scale_tri,
                                X_mesh_to_sdf,
                                inv_sdf_scale,
                                edge_radius_scale,
                                sdf_aabb_lower,
                                sdf_aabb_upper,
                                contact_threshold_unscaled,
                            )
                        cluster_entry = EdgeCullResult()
                        cluster_entry.edge_idx = cluster
                        slot = wp.tile_stack_push(edge_stack, cluster_entry, survives)
                        if slot >= 0:
                            edge_cluster_scratch[block_id * capacity + slot] = cluster
                        edge_end = wp.tile_stack_count(edge_stack) << MESH_EDGE_CLUSTER_SHIFT
                        cluster_window += capacity
                        # Barrier: the scratch row is visible and every lane has read
                        # the old progress before it is reset.
                        wp.tile_stack_clear(edge_stack)
                        wp.tile_scatter_masked(progress, 0, 0, t == 0)
                    while wp.tile_extract(progress, 0) < edge_end and wp.tile_stack_count(edge_stack) < capacity:
                        base_edge_idx = wp.tile_extract(progress, 0)
                        edge_idx = base_edge_idx + t
                        next_progress = base_edge_idx + capacity
                        if edge_tree_idx >= 0:
                            edge_idx = num_edges
                            if edge_query.node != 0:
                                edge_query = implicit_bvh_query_aabb_next_in_subtree(
                                    mesh_edge_trees[edge_tree_idx].tree, edge_query, walk_root
                                )
                                if edge_query.item >= 0:
                                    edge_idx = edge_query.item
                            walking = wp.tile_max(wp.tile(wp.where(edge_query.node != 0, 1, 0)))
                            next_progress = wp.where(wp.tile_extract(walking, 0) > 0, base_edge_idx, num_edges)
                        edge_valid = edge_idx < edge_end
                        if cluster_set >= 0:
                            edge_idx, edge_valid = clustered_mesh_edge(
                                cluster_items,
                                edge_range_tri[0],
                                num_edges,
                                edge_cluster_scratch,
                                block_id * capacity,
                                edge_idx,
                                edge_valid,
                            )
                        add_edge = False
                        midpoint_sdf = float(0.0)

                        if edge_valid:
                            if wp.static(enable_heightfields):
                                if tri_type == GeoType.HFIELD:
                                    v0_scaled, v1_scaled = get_edge_from_heightfield(
                                        hfd_tri, heightfield_elevations, X_mesh_to_sdf, edge_idx
                                    )
                                    v0_cull = wp.cw_mul(v0_scaled, inv_sdf_scale)
                                    v1_cull = wp.cw_mul(v1_scaled, inv_sdf_scale)
                                    bsphere_center, bsphere_radius = get_edge_bounding_sphere(v0_cull, v1_cull)
                                else:
                                    bsphere_center, bsphere_radius = get_mesh_edge_bounding_sphere_specialized(
                                        mesh_id_tri,
                                        mesh_edge_indices,
                                        mesh_edge_centers,
                                        edge_range_tri,
                                        mesh_scale_tri,
                                        X_mesh_to_sdf,
                                        inv_sdf_scale,
                                        edge_radius_scale,
                                        edge_idx,
                                    )
                            else:
                                bsphere_center, bsphere_radius = get_mesh_edge_bounding_sphere_specialized(
                                    mesh_id_tri,
                                    mesh_edge_indices,
                                    mesh_edge_centers,
                                    edge_range_tri,
                                    mesh_scale_tri,
                                    X_mesh_to_sdf,
                                    inv_sdf_scale,
                                    edge_radius_scale,
                                    edge_idx,
                                )

                            threshold = bsphere_radius + contact_threshold_unscaled

                            if wp.static(enable_heightfields) and sdf_is_heightfield:
                                midpoint_sdf = sample_sdf_heightfield(hfd_sdf, heightfield_elevations, bsphere_center)
                                add_edge = midpoint_sdf <= threshold
                            elif wp.static(not use_texture_sdf_only) and use_bvh_for_sdf:
                                midpoint_sdf = sample_mesh_sdf_for_culling(
                                    mesh_id_sdf,
                                    bsphere_center,
                                    _SDF_QUERY_RADIUS_SLACK * threshold,
                                    sdf_mesh_query_type,
                                    mesh_boundary_flags,
                                    sdf_boundary_start,
                                    mesh_scale_sdf,
                                    _shape_collision_aabb_lower[sdf_shape],
                                    _shape_collision_aabb_upper[sdf_shape],
                                )
                                add_edge = midpoint_sdf <= threshold
                            else:
                                culling_radius = threshold
                                clamped = wp.min(wp.max(bsphere_center, sdf_aabb_lower), sdf_aabb_upper)
                                aabb_dist_sq = wp.length_sq(bsphere_center - clamped)
                                if aabb_dist_sq > culling_radius * culling_radius:
                                    add_edge = False
                                else:
                                    diff_mag = float(0.0)
                                    if aabb_dist_sq > 0.0:
                                        diff_mag = wp.sqrt(aabb_dist_sq)
                                    midpoint_sdf = wp.static(sample_clamped)(texture_sdf, clamped, diff_mag)
                                    add_edge = midpoint_sdf <= culling_radius

                        cull_result = EdgeCullResult()
                        cull_result.edge_idx = edge_idx
                        cull_result.midpoint_sdf = midpoint_sdf
                        wp.tile_stack_push(edge_stack, cull_result, add_edge)
                        wp.tile_scatter_masked(progress, 0, next_progress, t == 0)

                    # Drain the stack completely. ``tile_stack_pop`` only
                    # removes up to ``block_dim`` items per call, so we
                    # loop until empty — a single pop followed by
                    # ``tile_stack_clear`` would silently discard any
                    # accepted edges that overflowed the prior push. The
                    # trailing ``tile_stack_clear`` (after this drain) then
                    # acts only as a barrier; see the comment block above
                    # the outer ``while``.
                    while wp.tile_stack_count(edge_stack) > 0:
                        popped, edge_slot = wp.tile_stack_pop(edge_stack)
                        my_edge_idx = popped.edge_idx
                        cached_sdf_val = popped.midpoint_sdf
                        has_edge = edge_slot >= 0

                        if has_edge:
                            corner_ownership = int(0)
                            if wp.static(enable_heightfields):
                                if tri_type == GeoType.HFIELD:
                                    v0s, v1s = get_edge_from_heightfield(
                                        hfd_tri,
                                        heightfield_elevations,
                                        X_mesh_to_sdf,
                                        my_edge_idx,
                                    )
                                else:
                                    v0s, v1s, corner_ownership = get_mesh_edge_specialized(
                                        mesh_id_tri,
                                        mesh_edge_indices,
                                        mesh_edge_centers,
                                        mesh_edge_halves,
                                        edge_range_tri,
                                        mesh_scale_tri,
                                        X_mesh_to_sdf,
                                        my_edge_idx,
                                    )
                            else:
                                v0s, v1s, corner_ownership = get_mesh_edge_specialized(
                                    mesh_id_tri,
                                    mesh_edge_indices,
                                    mesh_edge_centers,
                                    mesh_edge_halves,
                                    edge_range_tri,
                                    mesh_scale_tri,
                                    X_mesh_to_sdf,
                                    my_edge_idx,
                                )
                            v0 = wp.cw_mul(v0s, inv_sdf_scale)
                            v1 = wp.cw_mul(v1s, inv_sdf_scale)

                            dist_unscaled, point_unscaled, best_endpoint = do_edge_sdf_collision(
                                texture_sdf,
                                mesh_id_sdf,
                                v0,
                                v1,
                                cached_sdf_val,
                                use_bvh_for_sdf,
                                sdf_mesh_query_type,
                                mesh_boundary_flags,
                                sdf_boundary_start,
                                sdf_is_hfield,
                                hfd_sdf,
                                heightfield_elevations,
                                search_precision_unscaled,
                            )

                            # Gap may widen the edge cull enough to find
                            # SDF minima that the inner contact shell would
                            # not have considered. Those rows are useful as
                            # separated detections, but an alleged inner
                            # contact must still pass the inner cull implied
                            # by a 1-Lipschitz signed distance field.
                            dist_approx = dist_unscaled * min_sdf_scale
                            bsphere_center_inner, bsphere_radius_inner = get_edge_bounding_sphere(v0, v1)
                            inner_cull_consistent = mesh_sdf_contact_passes_inner_cull_consistency(
                                dist_approx,
                                margin_sum,
                                cached_sdf_val,
                                bsphere_center_inner,
                                bsphere_radius_inner,
                                sdf_aabb_lower,
                                sdf_aabb_upper,
                                min_sdf_scale,
                                use_texture_sdf_for_search,
                            )
                            owns_endpoint = (
                                best_endpoint == 0 or corner_ownership == 0 or (corner_ownership & best_endpoint) != 0
                            )
                            if dist_approx <= contact_threshold and inner_cull_consistent and owns_endpoint:
                                dist, point_world, direction_world, _flat = contact_geometry(
                                    dist_unscaled,
                                    point_unscaled,
                                    texture_sdf,
                                    use_bvh_for_sdf,
                                    sdf_is_hfield,
                                    hfd_sdf,
                                    heightfield_elevations,
                                    mesh_id_sdf,
                                    mesh_scale_sdf,
                                    sdf_mesh_query_type,
                                    mesh_boundary_flags,
                                    sdf_boundary_start,
                                    sdf_scale,
                                    inv_sdf_scale,
                                    min_sdf_scale,
                                    X_sdf_ws,
                                )
                                contact_normal = -direction_world if mode == 0 else direction_world
                                triangle_mesh_margin = shape_data[shape_a][3]
                                sdf_mesh_margin = shape_data[shape_b][3]

                                contact_data = ContactData()
                                contact_data.contact_point_center = point_world - 0.5 * dist * direction_world
                                contact_data.contact_normal_a_to_b = contact_normal
                                contact_data.contact_distance = dist
                                contact_data.radius_eff_a = 0.0
                                contact_data.radius_eff_b = 0.0
                                contact_data.margin_a = triangle_mesh_margin
                                contact_data.margin_b = sdf_mesh_margin
                                contact_data.shape_a = shape_a
                                contact_data.shape_b = shape_b
                                if wp.static(speculative):
                                    contact_data.gap_sum = base_gap_sum
                                else:
                                    contact_data.gap_sum = gap_sum
                                contact_data.sort_sub_key = (my_edge_idx << 2) | (mode << 1)

                                writer_func(contact_data, writer_data, -1)

                    # Cooperative reset before the next outer iteration.
                    # The drain loop above already left the stack empty,
                    # so this serves as a uniformly-called barrier that
                    # pairs with the inner push loop and matches the
                    # original ``push -> pop -> clear`` pattern that
                    # empirically avoided a deadlock in deterministic
                    # mesh-mesh scenes (see
                    # ``example_basic_shapes6_determinism``). The reset of
                    # ``progress`` relies on the barrier before it.
                    wp.tile_stack_clear(edge_stack)

    # Return early if contact reduction is disabled
    if not reduce_contacts:
        return mesh_sdf_collision_kernel

    # =========================================================================
    # Global reduction variant: uses hashtable instead of shared-memory reduction.
    # Same block_offsets load balancing and shared-memory triangle selection,
    # but contacts are written directly to global buffer + hashtable.
    # =========================================================================

    # The tiled launch provides exactly ``total_num_blocks`` blocks and the
    # kernel strides those blocks over all active combinations itself.
    wp.set_module_options(WARP_DETERMINISM_OFF, module=_module)

    @wp.kernel(enable_backward=False, launch_bounds=(MESH_SDF_BLOCK_DIM, 4), grid_stride=False, module=_module)
    def mesh_sdf_collision_global_reduce_kernel(
        shape_data: wp.array[wp.vec4],
        shape_transform: wp.array[wp.transform],
        shape_source: wp.array[wp.uint64],
        texture_sdf_table: wp.array[TextureSDFData],
        shape_sdf_index: wp.array[wp.int32],
        shape_mesh_properties: wp.array[wp.int32],
        mesh_boundary_flags: wp.array[wp.uint8],
        shape_mesh_boundary_start: wp.array[wp.int32],
        shape_gap: wp.array[float],
        shape_base_gap: wp.array[float],
        shape_linear_velocity: wp.array[wp.vec3],
        shape_angular_velocity: wp.array[wp.vec3],
        collision_update_dt: float,
        max_speculative_extension: float,
        shape_collision_aabb_lower: wp.array[wp.vec3],
        shape_collision_aabb_upper: wp.array[wp.vec3],
        shape_voxel_resolution: wp.array[wp.vec3i],
        shape_pairs_mesh_mesh: wp.array[wp.vec2i],
        shape_pairs_mesh_mesh_count: wp.array[int],
        recovery: MeshRecoveryData,
        shape_heightfield_index: wp.array[wp.int32],
        heightfield_data: wp.array[HeightfieldData],
        heightfield_elevations: wp.array[wp.float32],
        mesh_edge_indices: wp.array[wp.vec2i],
        mesh_edge_centers: wp.array[wp.vec4],
        mesh_edge_halves: wp.array[wp.vec4],
        shape_edge_range: wp.array[wp.vec2i],
        mesh_edge_trees: wp.array[MeshEdgeTree],
        edge_cluster_scratch: wp.array[wp.int32],
        block_offsets: wp.array[wp.int32],
        flat_blocks: wp.array[int],
        flat_edges: wp.array[wp.vec3i],
        reducer_data: GlobalContactReducerData,
        total_num_blocks: int,
    ):
        """Process mesh-mesh collisions with global hashtable contact reduction.

        Same load balancing and triangle selection as the thread-block reduce kernel,
        but contacts are written directly to the global buffer and registered in the
        hashtable inline, matching thread-block reduction contact quality:

        - Midpoint-centered position for spatial extreme projection
        - Fixed beta threshold (0.0001 m)
        - Tri-shape AABB for voxel computation (alternates per mode)
        """
        block_id, t = wp.tid()
        # Flat samples: the ordinary pass lists them per block as (combo, mode, edge), and
        # the flat pass revisits only the listed edges; a block whose list overflows
        # replays all of its edges.
        flat_count = int(0)
        if wp.static(flat_pass is True):
            flat_count = flat_blocks[block_id]
            if flat_count == 0:
                return
        elif wp.static(flat_pass is False):
            # The first cooperative edge-stack clear synchronizes the block
            # before any lane can mark it for replay.
            if t == 0:
                flat_blocks[block_id] = 0
        flat_capacity = flat_edges.shape[0] // total_num_blocks
        flat_list_mode = flat_count > 0 and flat_count <= flat_capacity
        pair_count = wp.min(shape_pairs_mesh_mesh_count[0], shape_pairs_mesh_mesh.shape[0])
        total_combos = block_offsets[pair_count]

        edge_stack = wp.tile_stack(capacity=STACK_CAPACITY, dtype=EdgeCullResult)
        # ``progress[0]`` is the next edge index the upcoming cooperative
        # culling pass should start from (a high-water mark, not a count):
        # each thread ``t`` evaluates ``progress[0] + t`` and the counter
        # advances by ``wp.block_dim()`` per pass.
        progress = wp.tile_zeros(shape=1, dtype=int, storage="shared")

        for combo_idx in range(block_id, total_combos, total_num_blocks):
            lo = int(0)
            hi = int(pair_count)
            while lo < hi:
                mid = (lo + hi) // 2
                if block_offsets[mid + 1] <= combo_idx:
                    lo = mid + 1
                else:
                    hi = mid
            pair_idx = int(lo)
            pair_encoded = shape_pairs_mesh_mesh[pair_idx]
            if pair_was_recovered(recovery, pair_encoded):
                continue
            pair_block_start = block_offsets[pair_idx]
            block_in_pair = combo_idx - pair_block_start
            blocks_for_pair = block_offsets[pair_idx + 1] - pair_block_start
            shape_a = pair_encoded[0]
            shape_b = pair_encoded[1]
            if wp.static(enable_heightfields):
                has_hfield = (shape_a & SHAPE_PAIR_HFIELD_BIT) != 0
                shape_a = shape_a & SHAPE_PAIR_INDEX_MASK
            else:
                has_hfield = False

            gap_sum = shape_gap[shape_a] + shape_gap[shape_b]
            base_gap_sum = shape_base_gap[shape_a] + shape_base_gap[shape_b]

            for mode in range(2):
                tri_shape = shape_a if mode == 0 else shape_b
                sdf_shape = shape_b if mode == 0 else shape_a

                if wp.static(enable_heightfields):
                    tri_is_hfield = has_hfield and mode == 0
                    sdf_is_hfield = has_hfield and mode == 1
                else:
                    tri_is_hfield = False
                    sdf_is_hfield = False
                tri_type = GeoType.HFIELD if tri_is_hfield else GeoType.MESH

                mesh_id_tri = shape_source[tri_shape]
                mesh_id_sdf = shape_source[sdf_shape]

                if not tri_is_hfield and mesh_id_tri == wp.uint64(0):
                    continue

                hfd_tri = HeightfieldData()
                hfd_sdf = HeightfieldData()
                if wp.static(enable_heightfields):
                    if tri_is_hfield:
                        hfd_tri = heightfield_data[shape_heightfield_index[tri_shape]]
                    if sdf_is_hfield:
                        hfd_sdf = heightfield_data[shape_heightfield_index[sdf_shape]]
                sdf_mesh_query_type = resolve_mesh_sign_method(shape_mesh_properties[sdf_shape])
                sdf_boundary_start = shape_mesh_boundary_start[sdf_shape]

                use_bvh_for_sdf = False
                if not sdf_is_hfield:
                    sdf_idx = shape_sdf_index[sdf_shape]
                    if wp.static(not use_texture_sdf_only):
                        use_bvh_for_sdf = sdf_idx < 0 or sdf_idx >= texture_sdf_table.shape[0]
                        if not use_bvh_for_sdf:
                            use_bvh_for_sdf = texture_sdf_table[sdf_idx].coarse_texture.width == 0
                        if use_bvh_for_sdf and mesh_id_sdf == wp.uint64(0):
                            continue

                scale_data_tri = shape_data[tri_shape]
                scale_data_sdf = shape_data[sdf_shape]
                mesh_scale_tri = wp.vec3(scale_data_tri[0], scale_data_tri[1], scale_data_tri[2])
                mesh_scale_sdf = wp.vec3(scale_data_sdf[0], scale_data_sdf[1], scale_data_sdf[2])

                # Keep the search transforms distinct from the accepted-contact
                # export transforms below so they do not stay live across the
                # edge search and increase register spills.
                X_tri_ws_search = shape_transform[tri_shape]
                X_sdf_ws_search = shape_transform[sdf_shape]

                texture_sdf = TextureSDFData()
                if sdf_is_hfield:
                    sdf_scale = wp.vec3(1.0, 1.0, 1.0)
                else:
                    if not use_bvh_for_sdf:
                        texture_sdf = texture_sdf_table[sdf_idx]
                    if wp.static(use_identity_sdf_scale):
                        sdf_scale = wp.vec3(1.0, 1.0, 1.0)
                    else:
                        sdf_scale = mesh_scale_sdf
                        if not use_bvh_for_sdf and texture_sdf.scale_baked:
                            sdf_scale = wp.vec3(1.0, 1.0, 1.0)

                X_mesh_to_sdf = wp.transform_multiply(wp.transform_inverse(X_sdf_ws_search), X_tri_ws_search)

                triangle_mesh_margin = scale_data_tri[3]
                sdf_mesh_margin = scale_data_sdf[3]

                if wp.static(use_identity_sdf_scale):
                    inv_sdf_scale = wp.vec3(1.0, 1.0, 1.0)
                    min_sdf_scale = float(1.0)
                    edge_radius_scale = float(1.0)
                else:
                    inv_sdf_scale, min_sdf_scale = safe_sdf_scale_inverse(sdf_scale)
                    edge_radius_scale = wp.max(
                        wp.max(wp.abs(inv_sdf_scale[0]), wp.abs(inv_sdf_scale[1])), wp.abs(inv_sdf_scale[2])
                    )

                # Precomputed edge radii are unscaled; max|scale| keeps their bounding spheres conservative.
                edge_radius_scale *= wp.max(
                    wp.max(wp.abs(mesh_scale_tri[0]), wp.abs(mesh_scale_tri[1])), wp.abs(mesh_scale_tri[2])
                )
                margin_sum = triangle_mesh_margin + sdf_mesh_margin
                contact_threshold = mesh_search_envelope(gap_sum, margin_sum)
                contact_threshold_unscaled = contact_threshold / min_sdf_scale
                use_texture_sdf_for_search = False
                texture_voxel_radius = float(0.0)
                if wp.static(enable_heightfields):
                    if not sdf_is_hfield and not use_bvh_for_sdf:
                        use_texture_sdf_for_search = True
                        texture_voxel_radius = texture_sdf.voxel_radius
                elif not use_bvh_for_sdf:
                    use_texture_sdf_for_search = True
                    texture_voxel_radius = texture_sdf.voxel_radius
                search_precision_unscaled = mesh_sdf_contact_search_precision(
                    margin_sum,
                    min_sdf_scale,
                    texture_voxel_radius,
                    use_texture_sdf_for_search,
                )

                edge_range_tri = shape_edge_range[tri_shape]
                num_edges = get_edge_count(tri_type, edge_range_tri, hfd_tri)
                sdf_aabb_lower = texture_sdf.sdf_box_lower
                sdf_aabb_upper = texture_sdf.sdf_box_upper

                # Tree-backed edge sets: see ``mesh_sdf_collision_kernel``. The pair's
                # blocks split the subtrees of the query frontier (below).
                edge_tree_idx = int(-1)
                edge_query = ImplicitBvhAabbQuery()
                if not tri_is_hfield and not sdf_is_hfield and not use_bvh_for_sdf:
                    edge_tree_idx, edge_query = start_mesh_edge_tree_query(
                        mesh_edge_trees,
                        edge_range_tri[0],
                        sdf_aabb_lower,
                        sdf_aabb_upper,
                        contact_threshold_unscaled,
                        inv_sdf_scale,
                        X_mesh_to_sdf,
                        mesh_scale_tri,
                        edge_radius_scale,
                    )
                # Other texture-SDF edge sets walk their edge clusters near the SDF box;
                # see ``mesh_sdf_collision_kernel``. The pair's blocks split the clusters.
                cluster_set = int(-1)
                if edge_tree_idx < 0 and not tri_is_hfield and not sdf_is_hfield and not use_bvh_for_sdf:
                    cluster_set = find_mesh_edge_tree(mesh_edge_trees, edge_range_tri[0])
                cluster_items = mesh_edge_trees[wp.max(cluster_set, 0)].cluster_items
                cluster_bounds = mesh_edge_trees[wp.max(cluster_set, 0)].cluster_bounds
                cluster_window = int(0)
                cluster_stop = int(0)
                if edge_tree_idx >= 0:
                    edge_start = int(0)
                    edge_end = num_edges
                elif cluster_set >= 0:
                    num_clusters = (num_edges + wp.static(MESH_EDGE_CLUSTER_SIZE - 1)) >> MESH_EDGE_CLUSTER_SHIFT
                    cluster_chunk = (num_clusters + blocks_for_pair - 1) // blocks_for_pair
                    cluster_window = block_in_pair * cluster_chunk
                    cluster_stop = wp.min(cluster_window + cluster_chunk, num_clusters)
                    edge_start = int(0)
                    edge_end = int(0)
                else:
                    chunk_size = (num_edges + blocks_for_pair - 1) // blocks_for_pair
                    edge_start = block_in_pair * chunk_size
                    edge_end = wp.min(edge_start + chunk_size, num_edges)
                if flat_list_mode:
                    # Walk this block's flat list; entries of other combos and modes are skipped.
                    edge_tree_idx = -1
                    cluster_set = -1
                    cluster_stop = 0
                    edge_start = 0
                    edge_end = flat_count

                # Barrier before the reset; see ``mesh_sdf_collision_kernel``.
                wp.tile_stack_clear(edge_stack)
                wp.tile_scatter_masked(progress, 0, edge_start, t == 0)

                # Tree-backed edge sets: expand the query's overlapping nodes breadth-first
                # until the frontier would outgrow the block; the pair's blocks take turns
                # over its entries, and each lane walks the subtree of one entry alone. The
                # walks visit every hit of the query once and run side by side, instead of
                # every lane stepping through all hits in turn.
                walk_root = int(0)
                if edge_tree_idx >= 0:
                    edge_tree = mesh_edge_trees[edge_tree_idx].tree
                    frontier_row = block_id * wp.block_dim()
                    if t == 0:
                        edge_cluster_scratch[frontier_row] = 1
                    frontier_count = wp.where(edge_query.node > 0, 1, 0)
                    # Barrier: the root entry is visible.
                    wp.tile_stack_clear(edge_stack)
                    expanding = bool(True)
                    while expanding and frontier_count > 0 and 2 * frontier_count <= wp.block_dim():
                        node = int(0)
                        if t < frontier_count:
                            node = edge_cluster_scratch[frontier_row + t]
                        internal = node > 0 and node < edge_tree.leaf_base
                        # Leaves stay; internal nodes give way to their overlapping children.
                        first = node
                        keep_first = node > 0 and not internal
                        keep_second = bool(False)
                        if internal:
                            first = 2 * node
                            keep_first = implicit_bvh_node_overlaps(
                                edge_tree, first, edge_query.lower, edge_query.upper
                            )
                            keep_second = implicit_bvh_node_overlaps(
                                edge_tree, first + 1, edge_query.lower, edge_query.upper
                            )
                        expanding = wp.tile_extract(wp.tile_max(wp.tile(wp.where(internal, 1, 0))), 0) > 0
                        # Entries keep lane order, so every block of the pair builds the same
                        # frontier and the blocks split it exactly.
                        kept = wp.tile(wp.where(keep_first, 1, 0) + wp.where(keep_second, 1, 0))
                        offsets = wp.tile_scan_exclusive(kept)
                        offset = wp.tile_extract(offsets, t)
                        frontier_count = wp.tile_extract(wp.tile_sum(kept), 0)
                        # Barrier: every lane has read its node before the row is rewritten.
                        wp.tile_stack_clear(edge_stack)
                        if keep_first:
                            edge_cluster_scratch[frontier_row + offset] = first
                            offset += 1
                        if keep_second:
                            edge_cluster_scratch[frontier_row + offset] = first + 1
                        # Barrier: the new row is visible before the next round reads it.
                        wp.tile_stack_clear(edge_stack)
                    walk_entry = t * blocks_for_pair + block_in_pair
                    if walk_entry < frontier_count:
                        walk_root = edge_cluster_scratch[frontier_row + walk_entry]
                    edge_query.node = walk_root
                    # Barrier: the scratch row is read before any later reuse.
                    wp.tile_stack_clear(edge_stack)

                sdf_is_heightfield = sdf_is_hfield

                # Cooperative edge-culling + processing. See the matching
                # loop in ``mesh_sdf_collision_kernel`` for the invariant
                # discussion; the drain-until-empty pop is essential so
                # that edges overflowing the prior push are not silently
                # dropped. Keep this block in sync with its twin.
                while wp.tile_extract(progress, 0) < edge_end or cluster_window < cluster_stop:
                    capacity = wp.block_dim()
                    if wp.tile_extract(progress, 0) >= edge_end:
                        # The stack is empty here. Gather the next window's clusters
                        # that pass the SDF box gate into this block's scratch row;
                        # survivor ``i // MESH_EDGE_CLUSTER_SIZE`` then backs virtual
                        # edge ``i``.
                        cluster = cluster_window + t
                        survives = False
                        if cluster < cluster_stop:
                            survives = mesh_edge_cluster_near_sdf_box(
                                cluster_bounds[edge_range_tri[0] + (cluster << MESH_EDGE_CLUSTER_SHIFT)],
                                mesh_scale_tri,
                                X_mesh_to_sdf,
                                inv_sdf_scale,
                                edge_radius_scale,
                                sdf_aabb_lower,
                                sdf_aabb_upper,
                                contact_threshold_unscaled,
                            )
                        cluster_entry = EdgeCullResult()
                        cluster_entry.edge_idx = cluster
                        slot = wp.tile_stack_push(edge_stack, cluster_entry, survives)
                        if slot >= 0:
                            edge_cluster_scratch[block_id * capacity + slot] = cluster
                        edge_end = wp.tile_stack_count(edge_stack) << MESH_EDGE_CLUSTER_SHIFT
                        cluster_window += capacity
                        # Barrier: the scratch row is visible and every lane has read
                        # the old progress before it is reset.
                        wp.tile_stack_clear(edge_stack)
                        wp.tile_scatter_masked(progress, 0, 0, t == 0)
                    while wp.tile_extract(progress, 0) < edge_end and wp.tile_stack_count(edge_stack) < capacity:
                        base_edge_idx = wp.tile_extract(progress, 0)
                        edge_idx = base_edge_idx + t
                        next_progress = base_edge_idx + capacity
                        if edge_tree_idx >= 0:
                            edge_idx = edge_end
                            if edge_query.node != 0:
                                edge_query = implicit_bvh_query_aabb_next_in_subtree(
                                    mesh_edge_trees[edge_tree_idx].tree, edge_query, walk_root
                                )
                                if edge_query.item >= 0:
                                    edge_idx = edge_query.item
                            walking = wp.tile_max(wp.tile(wp.where(edge_query.node != 0, 1, 0)))
                            next_progress = wp.where(wp.tile_extract(walking, 0) > 0, base_edge_idx, edge_end)
                        edge_valid = edge_idx < edge_end
                        if cluster_set >= 0:
                            edge_idx, edge_valid = clustered_mesh_edge(
                                cluster_items,
                                edge_range_tri[0],
                                num_edges,
                                edge_cluster_scratch,
                                block_id * capacity,
                                edge_idx,
                                edge_valid,
                            )
                        if flat_list_mode and edge_valid:
                            entry = flat_edges[block_id * flat_capacity + edge_idx]
                            edge_valid = entry[0] == combo_idx and entry[1] == mode
                            edge_idx = entry[2]
                        add_edge = False
                        midpoint_sdf = float(0.0)

                        if edge_valid:
                            if wp.static(enable_heightfields):
                                if tri_type == GeoType.HFIELD:
                                    v0_scaled, v1_scaled = get_edge_from_heightfield(
                                        hfd_tri, heightfield_elevations, X_mesh_to_sdf, edge_idx
                                    )
                                    v0_cull = wp.cw_mul(v0_scaled, inv_sdf_scale)
                                    v1_cull = wp.cw_mul(v1_scaled, inv_sdf_scale)
                                    bsphere_center, bsphere_radius = get_edge_bounding_sphere(v0_cull, v1_cull)
                                else:
                                    bsphere_center, bsphere_radius = get_mesh_edge_bounding_sphere_specialized(
                                        mesh_id_tri,
                                        mesh_edge_indices,
                                        mesh_edge_centers,
                                        edge_range_tri,
                                        mesh_scale_tri,
                                        X_mesh_to_sdf,
                                        inv_sdf_scale,
                                        edge_radius_scale,
                                        edge_idx,
                                    )
                            else:
                                bsphere_center, bsphere_radius = get_mesh_edge_bounding_sphere_specialized(
                                    mesh_id_tri,
                                    mesh_edge_indices,
                                    mesh_edge_centers,
                                    edge_range_tri,
                                    mesh_scale_tri,
                                    X_mesh_to_sdf,
                                    inv_sdf_scale,
                                    edge_radius_scale,
                                    edge_idx,
                                )

                            threshold = bsphere_radius + contact_threshold_unscaled

                            if wp.static(enable_heightfields) and sdf_is_heightfield:
                                midpoint_sdf = sample_sdf_heightfield(hfd_sdf, heightfield_elevations, bsphere_center)
                                add_edge = midpoint_sdf <= threshold
                            elif wp.static(not use_texture_sdf_only) and use_bvh_for_sdf:
                                midpoint_sdf = sample_mesh_sdf_for_culling(
                                    mesh_id_sdf,
                                    bsphere_center,
                                    _SDF_QUERY_RADIUS_SLACK * threshold,
                                    sdf_mesh_query_type,
                                    mesh_boundary_flags,
                                    sdf_boundary_start,
                                    mesh_scale_sdf,
                                    shape_collision_aabb_lower[sdf_shape],
                                    shape_collision_aabb_upper[sdf_shape],
                                )
                                add_edge = midpoint_sdf <= threshold
                            else:
                                culling_radius = threshold
                                clamped = wp.min(wp.max(bsphere_center, sdf_aabb_lower), sdf_aabb_upper)
                                aabb_dist_sq = wp.length_sq(bsphere_center - clamped)
                                if aabb_dist_sq > culling_radius * culling_radius:
                                    add_edge = False
                                else:
                                    diff_mag = float(0.0)
                                    if aabb_dist_sq > 0.0:
                                        diff_mag = wp.sqrt(aabb_dist_sq)
                                    midpoint_sdf = wp.static(sample_clamped)(texture_sdf, clamped, diff_mag)
                                    add_edge = midpoint_sdf <= culling_radius

                        cull_result = EdgeCullResult()
                        cull_result.edge_idx = edge_idx
                        cull_result.midpoint_sdf = midpoint_sdf
                        wp.tile_stack_push(edge_stack, cull_result, add_edge)
                        wp.tile_scatter_masked(progress, 0, next_progress, t == 0)

                    # Drain the stack completely — see the matching loop
                    # in ``mesh_sdf_collision_kernel`` for why a single
                    # pop would silently drop overflowed accepted edges.
                    # The trailing ``tile_stack_clear`` then acts only as
                    # a barrier (see that same comment block).
                    while wp.tile_stack_count(edge_stack) > 0:
                        popped, edge_slot = wp.tile_stack_pop(edge_stack)
                        my_edge_idx = popped.edge_idx
                        cached_sdf_val = popped.midpoint_sdf
                        has_edge = edge_slot >= 0

                        if has_edge:
                            corner_ownership = int(0)
                            if wp.static(enable_heightfields):
                                if tri_type == GeoType.HFIELD:
                                    v0s, v1s = get_edge_from_heightfield(
                                        hfd_tri,
                                        heightfield_elevations,
                                        X_mesh_to_sdf,
                                        my_edge_idx,
                                    )
                                else:
                                    v0s, v1s, corner_ownership = get_mesh_edge_specialized(
                                        mesh_id_tri,
                                        mesh_edge_indices,
                                        mesh_edge_centers,
                                        mesh_edge_halves,
                                        edge_range_tri,
                                        mesh_scale_tri,
                                        X_mesh_to_sdf,
                                        my_edge_idx,
                                    )
                            else:
                                v0s, v1s, corner_ownership = get_mesh_edge_specialized(
                                    mesh_id_tri,
                                    mesh_edge_indices,
                                    mesh_edge_centers,
                                    mesh_edge_halves,
                                    edge_range_tri,
                                    mesh_scale_tri,
                                    X_mesh_to_sdf,
                                    my_edge_idx,
                                )
                            v0 = wp.cw_mul(v0s, inv_sdf_scale)
                            v1 = wp.cw_mul(v1s, inv_sdf_scale)

                            dist_unscaled, point_unscaled, best_endpoint = do_edge_sdf_collision(
                                texture_sdf,
                                mesh_id_sdf,
                                v0,
                                v1,
                                cached_sdf_val,
                                use_bvh_for_sdf,
                                sdf_mesh_query_type,
                                mesh_boundary_flags,
                                sdf_boundary_start,
                                sdf_is_hfield,
                                hfd_sdf,
                                heightfield_elevations,
                                search_precision_unscaled,
                            )

                            # Gap may widen the edge cull enough to find
                            # SDF minima that the inner contact shell would
                            # not have considered. Those rows are useful as
                            # separated detections, but an alleged inner
                            # contact must still pass the inner cull implied
                            # by a 1-Lipschitz signed distance field.
                            dist_approx = dist_unscaled * min_sdf_scale
                            bsphere_center_inner, bsphere_radius_inner = get_edge_bounding_sphere(v0, v1)
                            inner_cull_consistent = mesh_sdf_contact_passes_inner_cull_consistency(
                                dist_approx,
                                margin_sum,
                                cached_sdf_val,
                                bsphere_center_inner,
                                bsphere_radius_inner,
                                sdf_aabb_lower,
                                sdf_aabb_upper,
                                min_sdf_scale,
                                use_texture_sdf_for_search,
                            )
                            owns_endpoint = (
                                best_endpoint == 0 or corner_ownership == 0 or (corner_ownership & best_endpoint) != 0
                            )
                            if dist_approx <= contact_threshold and inner_cull_consistent and owns_endpoint:
                                X_tri_ws = shape_transform[tri_shape]
                                X_sdf_ws = shape_transform[sdf_shape]
                                dist, point_world, direction_world, flat = contact_geometry(
                                    dist_unscaled,
                                    point_unscaled,
                                    texture_sdf,
                                    use_bvh_for_sdf,
                                    sdf_is_hfield,
                                    hfd_sdf,
                                    heightfield_elevations,
                                    mesh_id_sdf,
                                    mesh_scale_sdf,
                                    sdf_mesh_query_type,
                                    mesh_boundary_flags,
                                    sdf_boundary_start,
                                    sdf_scale,
                                    inv_sdf_scale,
                                    min_sdf_scale,
                                    X_sdf_ws,
                                )
                                if wp.static(flat_pass is False) and flat:
                                    flat_slot = wp.atomic_add(flat_blocks, block_id, 1)
                                    if flat_slot < flat_capacity:
                                        flat_edges[block_id * flat_capacity + flat_slot] = wp.vec3i(
                                            combo_idx, mode, my_edge_idx
                                        )
                                if wp.static(flat_pass is None) or flat == wp.static(flat_pass is True):
                                    contact_normal = -direction_world if mode == 0 else direction_world
                                    contact_center = point_world - 0.5 * dist * direction_world
                                    position_local_tri = wp.quat_rotate_inv(
                                        wp.transform_get_rotation(X_tri_ws),
                                        point_world - wp.transform_get_translation(X_tri_ws),
                                    )
                                    aabb_lower_tri = shape_collision_aabb_lower[tri_shape]
                                    aabb_upper_tri = shape_collision_aabb_upper[tri_shape]
                                    voxel_res_tri = shape_voxel_resolution[tri_shape]
                                    midpoint = (
                                        wp.transform_get_translation(X_tri_ws) + wp.transform_get_translation(X_sdf_ws)
                                    ) * 0.5
                                    inner_spatial_depth = margin_sum
                                    if use_texture_sdf_for_search:
                                        inner_spatial_depth += wp.min(
                                            texture_voxel_radius * min_sdf_scale, base_gap_sum
                                        )
                                    regular_gap = gap_sum
                                    if wp.static(speculative):
                                        # Keep velocity-expanded search candidates out of the regular
                                        # normal bins so the predictive pair manifold remains bounded.
                                        regular_gap = base_gap_sum
                                    contact_id = _export_and_reduce_contact_centered_two_spatial_depths(
                                        shape_a,
                                        shape_b,
                                        contact_center,
                                        contact_normal,
                                        dist,
                                        (my_edge_idx << 2) | (mode << 1),
                                        contact_center - midpoint,
                                        inner_spatial_depth,
                                        dist - margin_sum <= regular_gap,
                                        position_local_tri,
                                        aabb_lower_tri,
                                        aabb_upper_tri,
                                        voxel_res_tri,
                                        reducer_data,
                                        wp.static(reducer_deterministic),
                                    )
                                    if wp.static(speculative):
                                        if dist >= inner_spatial_depth:
                                            export_and_reduce_predictive_contact(
                                                shape_a,
                                                shape_b,
                                                contact_center,
                                                contact_normal,
                                                dist,
                                                margin_sum,
                                                0.0,
                                                0.0,
                                                (my_edge_idx << 2) | (mode << 1),
                                                shape_transform,
                                                shape_linear_velocity,
                                                shape_angular_velocity,
                                                collision_update_dt,
                                                max_speculative_extension,
                                                contact_id,
                                                reducer_data,
                                            )

                    # Cooperative reset before the next outer iteration —
                    # see the matching ``tile_stack_clear`` call in
                    # ``mesh_sdf_collision_kernel``.
                    wp.tile_stack_clear(edge_stack)

    return mesh_sdf_collision_global_reduce_kernel
