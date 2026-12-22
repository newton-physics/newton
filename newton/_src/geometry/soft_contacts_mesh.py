# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0


"""Full-surface mesh contacts with final-slot emission and a separate feature filter.

Vertex-face, face-vertex, and edge-edge pairs describe the same surface-distance
problem at every deformable resolution. Detection reports every feature pair
within the contact band, so solvers keep the pairs they need for penetration
prevention. Detection records immutable feature IDs; a separate differentiable
pass evaluates the final contacts. Only deterministic ordering needs intermediate feature storage.

Incident-feature cones identify redundant representations of one surface patch.
:func:`mesh_contact_valid` exposes the per-record test to solver kernels.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import warp as wp

from ..utils.mesh import MeshAdjacencyData, get_vertex_adjacent_face_id_order, get_vertex_num_adjacent_faces
from .collision_core import transform_normal_with_scale
from .flags import MeshSignMethod, ParticleFlags, ShapeFlags
from .kernels import (
    SoftContactOverflow,
    mesh_query_point_sign,
    record_soft_contact_overflow,
    resolve_mesh_sign_method,
    triangle_closest_point,
)
from .soft_contacts_sdf import _shape_frames
from .tri_mesh_collision import TriMeshCollisionDetector
from .types import GeoType
from .utils import WARP_DETERMINISM_OFF

# Collision kernels follow the ``deterministic`` argument of the collision pipeline, not Warp's deterministic
# option, which rejects some of them.
wp.set_module_options(WARP_DETERMINISM_OFF)

if TYPE_CHECKING:
    from ..sim.contacts import Contacts
    from ..sim.model import Model
    from ..sim.state import State
    from .types import Mesh


# One CUDA warp cooperates on each particle query. CPU uses depth zero.
_MESH_QUERY_PARTITION_DEPTH = wp.constant(5)
_MESH_QUERY_PARTITIONS = wp.constant(1 << _MESH_QUERY_PARTITION_DEPTH)


@wp.func_native("""
const wp::Mesh mesh = wp::mesh_get(mesh_id);
int root = *mesh.bvh.root;
if (root < 0) return -2;
for (int level = 0; level < depth; ++level) {
    const auto lower = wp::bvh_load_node(mesh.bvh.node_lowers, root);
    if (lower.b) return (lane & ((1 << (depth - level)) - 1)) == 0 ? root : -2;
    const auto upper = wp::bvh_load_node(mesh.bvh.node_uppers, root);
    root = ((lane >> (depth - 1 - level)) & 1) ? upper.i : lower.i;
}
return root;
""")
def _mesh_query_partition(mesh_id: wp.handle, lane: int, depth: int) -> int:
    """Partition the existing mesh BVH; -2 marks an unused shallow-tree lane."""
    ...


@wp.func_native("""
int sign = 0;
int recovery_face = -1;
#if defined(__CUDA_ARCH__)
const unsigned mask = __activemask();
const int leader = (threadIdx.x & 31) & ~(lanes - 1);
if ((threadIdx.x & (lanes - 1)) == 0) {
#endif
    auto query = parity ? wp::mesh_query_point_sign_parity(mesh_id, point, radius)
                        : wp::mesh_query_point_sign_normal(mesh_id, point, radius);
    if (!query.result) {
        query = parity ? wp::mesh_query_point_sign_parity(mesh_id, point, recovery_radius)
                       : wp::mesh_query_point_sign_normal(mesh_id, point, recovery_radius);
        if (query.result && query.sign < 0.0f)
            recovery_face = query.face;
    }
    sign = query.result ? (query.sign < 0.0f ? -1 : 1) : 0;
#if defined(__CUDA_ARCH__)
}
return wp::vec2i(__shfl_sync(mask, sign, leader), __shfl_sync(mask, recovery_face, leader));
#else
return wp::vec2i(sign, recovery_face);
#endif
""")
def _mesh_partition_sign(
    mesh_id: wp.handle, point: wp.vec3, radius: float, recovery_radius: float, lanes: int, parity: bool
) -> wp.vec2i:
    """Share the resolved sign and optional recovery face within a CUDA query group.

    ``parity`` selects ray-crossing parity (watertight meshes) instead of the pseudo-normal sign.
    Retry a failed narrow query with ``recovery_radius``. A successful fallback signs every
    retained VT row; an interior fallback also supplies a recovery face. Both failures leave
    sign zero. A negative face ID means no recovery row is needed.

    All lanes in each group must participate with identical query arguments.
    Group size must divide the CUDA warp size and the launch block dimension.
    """
    ...


@wp.func_native("""
const wp::vec3 direction = q - p;
float t, u, v, sign;
if (wp::dot(direction, direction) == 0.0f ||
    !wp::intersect_ray_tri_woop(p, direction, a, b, c, t, u, v, sign, nullptr) || t > 1.0f)
    return wp::vec4(-1.0f, 0.0f, 0.0f, 0.0f);
// Obtain the third weight directly, not as 1-u-v: subtraction can obscure an
// exact edge hit. Both calls use Warp's watertight ray/triangle predicate.
float cyclic_t, cyclic_u, w, cyclic_sign;
if (!wp::intersect_ray_tri_woop(p, direction, b, c, a, cyclic_t, cyclic_u, w, cyclic_sign, nullptr))
    return wp::vec4(-1.0f, 0.0f, 0.0f, 0.0f);
return wp::vec4(t, u, v, w);
""")
def _segment_triangle_hit(p: wp.vec3, q: wp.vec3, a: wp.vec3, b: wp.vec3, c: wp.vec3) -> wp.vec4:
    """Segment parameter and triangle weights; a negative parameter means no hit."""
    ...


@wp.func
def _is_inside(mesh: wp.handle, X_sw: wp.transform, scale: wp.vec3, point: wp.vec3, sign_method: int) -> bool:
    """Whether a world point lies inside the mesh, excluding an exact surface hit."""
    local = wp.cw_div(wp.transform_point(X_sw, point), scale)
    query = mesh_query_point_sign(mesh, local, 1.0e6, sign_method)
    if not query.result or query.sign >= 0.0:
        return False
    # A sign query may label an exact boundary point as inside. A soft edge
    # along the surface is not an interior chord needing penetration recovery.
    surface = wp.mesh_eval_position(mesh, query.face, query.u, query.v)
    return wp.length_sq(local - surface) > 0.0


@wp.func
def _crossing_owner(
    face: int, hit: wp.vec4, offset: int, vertex_spans: wp.array[wp.vec3i], edge_spans: wp.array[wp.vec3i]
) -> int:
    """Give a shared vertex/edge crossing the same owner regardless of the hit triangle."""
    for k in range(3):
        if hit[1 + (k + 1) % 3] == 0.0 and hit[1 + (k + 2) % 3] == 0.0:
            return vertex_spans[offset + 3 * face + k][2]
    for k in range(3):
        if hit[1 + k] == 0.0:
            return edge_spans[offset + 3 * face + k][2]
    return face


@wp.func
def _cone_valid(
    mesh: wp.handle, scale: wp.vec3, point: wp.vec3, diff: wp.vec3, span: wp.vec3i, neighbors: wp.array[int]
):
    # Outward separation must not point into any incident feature. The allowance
    # bounds position-subtraction roundoff, rather than imposing a world-unit gap.
    valid = bool(True)
    for k in range(span[0], span[1]):
        neighbor = wp.cw_mul(wp.mesh_get_point(mesh, neighbors[k]), scale)
        direction = neighbor - point
        tolerance = (
            2.0e-6
            * (wp.length(point) + wp.length(neighbor) + wp.length(diff))
            * (wp.length(direction) + wp.length(diff))
        )
        if wp.dot(diff, direction) > tolerance:
            valid = False
    return valid


@wp.func
def _face_valid(
    mesh: wp.handle,
    scale: wp.vec3,
    point: wp.vec3,
    diff: wp.vec3,
    bary: wp.vec3,
    face: int,
    offset: int,
    vertex_spans: wp.array[wp.vec3i],
    edge_spans: wp.array[wp.vec3i],
    neighbors: wp.array[int],
):
    count = int(0)
    positive = int(0)
    zero = int(0)
    for k in range(3):
        if bary[k] > 0.0:
            count += 1
            positive = k
        else:
            zero = k
    if count == 1:
        span = vertex_spans[offset + 3 * face + positive]
        return span[2] == face and _cone_valid(mesh, scale, point, diff, span, neighbors)
    if count == 2:
        span = edge_spans[offset + 3 * face + zero]
        return span[2] == face and _cone_valid(mesh, scale, point, diff, span, neighbors)
    return True


@wp.func
def _soft_face_valid(
    particle_q: wp.array[wp.vec3],
    particle_flags: wp.array[wp.int32],
    tri_indices: wp.array2d[int],
    adjacency: MeshAdjacencyData,
    point: wp.vec3,
    diff: wp.vec3,
    bary: wp.vec3,
    face: int,
) -> bool:
    """Test the soft target's normal cone and choose its first active incident face."""
    # TV is a rigid-vertex query against the SOFT target surface. As in VT,
    # a target face interior needs no cone test; a target edge/vertex must pass
    # all its incident-neighbor tests and have just one representing triangle.
    count = int(0)
    positive = int(0)
    zero = int(0)
    for k in range(3):
        if bary[k] > 0.0:
            count += 1
            positive = k
        else:
            zero = k
    if count == 3:
        return True

    vertex = tri_indices[face, positive]
    other = int(-1)
    if count == 2:
        vertex = tri_indices[face, (zero + 1) % 3]
        other = tri_indices[face, (zero + 2) % 3]
    for i in range(get_vertex_num_adjacent_faces(adjacency, vertex)):
        adjacent_face, _slot = get_vertex_adjacent_face_id_order(adjacency, vertex, i)
        # For an edge target, only triangles containing BOTH endpoints belong
        # to its adjacency. This also works when bending edges are not present.
        if other >= 0:
            contains_other = bool(False)
            for k in range(3):
                if tri_indices[adjacent_face, k] == other:
                    contains_other = True
            if not contains_other:
                continue
        if adjacent_face < face:
            # Inactive triangles remain in detection for DAT and constrain the
            # cone, but cannot own a force that suppresses an active neighbor.
            active = int(0)
            for k in range(3):
                active |= particle_flags[tri_indices[adjacent_face, k]] & ParticleFlags.ACTIVE
            if active != 0:
                return False
        for k in range(3):
            neighbor_index = tri_indices[adjacent_face, k]
            if neighbor_index != vertex and neighbor_index != other:
                neighbor = particle_q[neighbor_index]
                direction = neighbor - point
                tolerance = (
                    2.0e-6
                    * (wp.length(point) + wp.length(neighbor) + wp.length(diff))
                    * (wp.length(direction) + wp.length(diff))
                )
                if wp.dot(diff, direction) > tolerance:
                    return False
    return True


def _collision_meshes(model: Model, shape_mask: np.ndarray) -> dict[int, Mesh]:
    """Return the mesh backing each masked shape's ``shape_source_ptr`` and edge table.

    Convex hulls collide against a vertex-deduplicated copy of their source, so its packed
    collision edges use that copy's vertex numbering, not ``model.shape_source``'s.
    """
    from ..sim.builder import _deduplicate_convex_collision_mesh  # noqa: PLC0415

    shape_types = model.shape_type.numpy()
    convex_copies: dict[int, Mesh] = {}
    meshes = {}
    for shape in np.flatnonzero(shape_mask):
        mesh = model.shape_source[shape]
        if mesh is None or not hasattr(mesh, "indices"):
            raise ValueError(f"mesh/convex shape {int(shape)} has no shape_source Mesh")
        if shape_types[shape] == int(GeoType.CONVEX_MESH):
            if id(mesh) not in convex_copies:
                convex_copies[id(mesh)] = _deduplicate_convex_collision_mesh(mesh)
            mesh = convex_copies[id(mesh)]
        meshes[int(shape)] = mesh
    return meshes


def _geometry_key(mesh: Mesh) -> tuple[int, int, int]:
    """Share per-mesh precomputation across distinct but identical Mesh objects."""
    return (len(mesh.vertices), len(mesh.indices), hash(mesh))


def _edge_rows(keys: np.ndarray, query: np.ndarray, what: str) -> np.ndarray:
    """Locate sorted edge keys, rejecting edges that are not part of the triangle topology."""
    rows = np.searchsorted(keys, query)
    if np.any(rows >= len(keys)) or np.any(keys[np.minimum(rows, len(keys) - 1)] != query):
        raise ValueError(f"{what} contains an edge that is not an edge of the mesh triangles.")
    return rows


def _build_feature_adjacency(model: Model, meshes: dict[int, Mesh], edge_table: wp.array):
    """Build fixed incident-feature spans and ownership."""
    et = edge_table.numpy()
    offsets = np.zeros(model.shape_count, dtype=np.int32)
    vertex_spans, edge_spans, neighbors = [], [], []
    ee = np.zeros(len(et), dtype=np.int32)
    cache = {}

    def build(mesh):
        idx = np.asarray(mesh.indices).reshape(-1)
        canon = mesh._canonical_vertex_ids()[idx]
        triangles = np.asarray(mesh.vertices, dtype=np.float64)[idx].reshape(-1, 3, 3)
        areas = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1)
        representative = {}
        vertex_owner = {}
        incident = {}
        opposite = {}
        edge_owner = {}
        for slot, vertex in enumerate(canon):
            representative.setdefault(int(vertex), slot)
            incident.setdefault(int(vertex), set())
        for face, tri in enumerate(canon.reshape(-1, 3)):
            for k in range(3):
                v = int(tri[k])
                a, b = int(tri[(k + 1) % 3]), int(tri[(k + 2) % 3])
                key = tuple(sorted((a, b)))
                opposite.setdefault(key, set())
                # Zero-area faces remain detection candidates, but must neither own a shared feature
                # nor constrain its validity cone, or they can suppress a valid neighbor.
                if areas[face] > 0.0:
                    incident[v].update((a, b))
                    opposite[key].add(v)
                    vertex_owner.setdefault(v, face)
                    edge_owner.setdefault(key, face)

        def span(vertices, owner, representatives=representative):
            start = len(neighbors)
            neighbors.extend(representatives[v] for v in sorted(vertices))
            return (start, len(neighbors), owner)

        vs = {v: span(n, vertex_owner.get(v, -1)) for v, n in incident.items()}
        es = {key: span(n, edge_owner.get(key, -1)) for key, n in opposite.items()}
        edge_slots = {}
        offset = len(vertex_spans)
        for slot, v in enumerate(canon):
            vertex_spans.append(vs[int(v)])
            base, k = (slot // 3) * 3, slot % 3
            key = tuple(sorted((int(canon[base + (k + 1) % 3]), int(canon[base + (k + 2) % 3]))))
            edge_spans.append(es[key])
            edge_slots.setdefault(key, offset + slot)
        keys = sorted(es)
        edge_keys = np.asarray([(a << 32) | b for a, b in keys], dtype=np.int64)
        edge_data = np.asarray([edge_slots[key] for key in keys], dtype=np.int32)
        return offset, canon, edge_keys, edge_data

    # Shape instances share immutable local topology. Only the feature rows
    # carry a shape id; constructing full adjacency per world is unnecessary.
    # One contiguous int64 copy: searchsorted otherwise copies and promotes the column on every call.
    edge_shapes = et[:, 0].astype(np.int64)
    for shape, mesh in meshes.items():
        key = _geometry_key(mesh)
        if key not in cache:
            cache[key] = build(mesh)
        offset, canon, edge_keys, edge_data = cache[key]
        offsets[shape] = offset
        start, end = np.searchsorted(edge_shapes, (shape, shape + 1))
        edge_canon = np.sort(canon[et[start:end, 1:]].astype(np.int64), axis=1)
        keys = (edge_canon[:, 0] << 32) | edge_canon[:, 1]
        ee[start:end] = edge_data[_edge_rows(edge_keys, keys, "Rigid edge table")]
    if max(len(vertex_spans), len(edge_spans), len(neighbors)) > np.iinfo(np.int32).max:
        raise ValueError("Mesh contact topology exceeds 32-bit indexing capacity.")
    arrays = [wp.array(offsets, dtype=int, device=model.device)]
    arrays.extend(
        wp.array(np.asarray(x, dtype=np.int32).reshape(-1, 3), dtype=wp.vec3i, device=model.device)
        for x in (vertex_spans, edge_spans)
    )
    arrays.append(wp.array(ee, dtype=int, device=model.device))
    arrays.append(wp.array(neighbors, dtype=int, device=model.device))
    return arrays


CONTACT_NORMAL_DEGENERATE_EPS = wp.constant(1.0e-6)


def _mesh_feature_data(mesh: Mesh) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return unique face-vertex slots, edges, and outward reference normals."""
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    idx = np.asarray(mesh.indices, dtype=np.int32).reshape(-1)
    if idx.size == 0 or verts.size == 0:
        empty_i = np.empty(0, dtype=np.int32)
        return empty_i, np.empty((0, 3), np.float32), np.empty((0, 2), np.int32), np.empty((0, 3), np.float32)
    tris = idx.reshape(-1, 3)
    canonical = mesh._canonical_vertex_ids()
    n_canon = int(canonical.max()) + 1

    orig_edges, slot_keys, _sort_order, _keys_sorted, face_normals, face_norms = mesh._build_edge_slot_topology(
        canonical
    )
    valid_faces = face_norms > 0.0
    fn_unit = np.zeros_like(face_normals)
    fn_unit[valid_faces] = face_normals[valid_faces] / face_norms[valid_faces, None]

    def _unit(rows: np.ndarray) -> np.ndarray:
        lengths = np.linalg.norm(rows, axis=1)
        out = np.zeros_like(rows)
        nz = lengths > 0.0
        out[nz] = rows[nz] / lengths[nz, None]
        out[~nz] = (0.0, 0.0, 1.0)  # fully degenerate feature: any fixed unit direction
        return out

    vertex_normal_accumulation = np.zeros((n_canon, 3), dtype=np.float64)
    corner_edges = ((1, 2), (2, 0), (0, 1))  # corner k spans the edges to the other two corners
    for k, (a, b) in enumerate(corner_edges):
        da = verts[tris[:, a]] - verts[tris[:, k]]
        db = verts[tris[:, b]] - verts[tris[:, k]]
        la = np.linalg.norm(da, axis=1)
        lb = np.linalg.norm(db, axis=1)
        valid_corners = valid_faces & (la > 0.0) & (lb > 0.0)
        cos_angle = np.zeros(len(tris))
        cos_angle[valid_corners] = np.clip(
            np.einsum("ij,ij->i", da[valid_corners], db[valid_corners]) / (la[valid_corners] * lb[valid_corners]),
            -1.0,
            1.0,
        )
        angle = np.where(valid_corners, np.arccos(cos_angle), 0.0)
        np.add.at(vertex_normal_accumulation, canonical[tris[:, k]], fn_unit * angle[:, None])

    canon_per_face_vertex = canonical[idx]
    used_canon, first_index = np.unique(canon_per_face_vertex, return_index=True)
    vertex_table = first_index.astype(np.int32)
    vertex_normals = _unit(vertex_normal_accumulation[used_canon]).astype(np.float32)

    index_of_canon = np.full(n_canon, -1, dtype=np.int32)
    index_of_canon[used_canon] = vertex_table
    _edge_keys, first_idx, inverse = np.unique(slot_keys, return_index=True, return_inverse=True)
    edge_normal_accumulation = np.zeros((len(first_idx), 3), dtype=np.float64)
    np.add.at(edge_normal_accumulation, inverse, np.repeat(fn_unit, 3, axis=0))
    edge_outward = _unit(edge_normal_accumulation).astype(np.float32)
    edge_canon = canonical[orig_edges[first_idx]]
    edge_table = np.column_stack((index_of_canon[edge_canon[:, 0]], index_of_canon[edge_canon[:, 1]])).astype(np.int32)

    return vertex_table, vertex_normals, edge_table, edge_outward


def _build_rigid_features(
    model: Model, meshes: dict[int, Mesh]
) -> tuple[wp.array[wp.vec2i], wp.array[wp.vec3], wp.array[wp.vec3i], wp.array[wp.vec3]]:

    device = model.device
    vertex_rows: list[np.ndarray] = []
    vertex_normals: list[np.ndarray] = []
    edge_rows: list[np.ndarray] = []
    edge_outwards: list[np.ndarray] = []
    cache: dict[tuple, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for shape, mesh in meshes.items():
        key = _geometry_key(mesh)
        data = cache.get(key)
        if data is None:
            data = _mesh_feature_data(mesh)
            cache[key] = data
        v_table, v_normals, e_table, e_outward = data
        if len(v_table):
            vertex_rows.append(np.column_stack((np.full(len(v_table), shape, np.int32), v_table)))
            vertex_normals.append(v_normals)
        if len(e_table):
            edge_rows.append(np.column_stack((np.full(len(e_table), shape, np.int32), e_table)))
            edge_outwards.append(e_outward)

    def _stack(rows: list[np.ndarray], width: int) -> np.ndarray:
        return np.concatenate(rows) if rows else np.empty((0, width), np.int32)

    def _stackf(rows: list[np.ndarray]) -> np.ndarray:
        return np.concatenate(rows) if rows else np.empty((0, 3), np.float32)

    return (
        wp.array(_stack(vertex_rows, 2), dtype=wp.vec2i, device=device),
        wp.array(_stackf(vertex_normals), dtype=wp.vec3, device=device),
        wp.array(_stack(edge_rows, 3), dtype=wp.vec3i, device=device),
        wp.array(_stackf(edge_outwards), dtype=wp.vec3, device=device),
    )


_MESH_FEATURE_VT = wp.constant(0)
_MESH_FEATURE_TV = wp.constant(1)
_MESH_FEATURE_EE = wp.constant(2)
# Edge penetration recovery: the middle of a soft-edge chord inside the solid, whose soft-edge
# parameter is stored with the record, pairs with its nearest surface point. Bit 3 marks penetration.
_MESH_FEATURE_EE_DEPTH = wp.constant(3)
_MESH_FEATURE_FAMILY_MASK = wp.constant(7)
_MESH_FEATURE_INSIDE = wp.constant(8)
# Penetration recovery records have no incident-feature representation, so the filter keeps them.
_MESH_FEATURE_RECOVERY = wp.constant(16)
# Keep unresolved primitives for DAT without inventing an inside/outside force orientation.
_MESH_FEATURE_SIGN_UNKNOWN = wp.constant(32)


@wp.func
def _mesh_feature_flags(family: int, sign: int) -> int:
    if sign == 0:
        return family | _MESH_FEATURE_SIGN_UNKNOWN
    return family | wp.where(sign < 0, _MESH_FEATURE_INSIDE, 0)


@wp.func
def _append_mesh_contact(
    family: wp.int32,
    soft_feature: wp.int32,
    rigid_shape: wp.int32,
    rigid_feature: wp.int32,
    soft_particle: wp.int32,
    contact_max: wp.int32,
    soft_contact_overflow: SoftContactOverflow,
    contact_count: wp.array[wp.int64],
    features: wp.array[wp.vec3i],
    contact_shapes: wp.array[int],
) -> int:
    """Append a feature record, returning its final slot or -1 when capacity is exhausted."""
    index = wp.atomic_add(contact_count, 0, wp.int64(1))
    if index < wp.int64(contact_max):
        features[index] = wp.vec3i(family, soft_feature, rigid_feature)
        contact_shapes[index] = rigid_shape
        return wp.int32(index)
    record_soft_contact_overflow(soft_particle, rigid_shape, soft_contact_overflow)
    return -1


@wp.kernel(enable_backward=False)
def _begin_mesh_contacts(source: wp.array[int], destination: wp.array[wp.int64], mesh_state: wp.array[wp.int32]):
    destination[0] = wp.int64(source[0])
    # Geometry evaluation only visits the appended mesh records.
    mesh_state[0] = source[0]


@wp.kernel(enable_backward=False)
def _end_mesh_contacts(source: wp.array[wp.int64], destination: wp.array[int], capacity: int):
    destination[0] = wp.int32(wp.min(source[0], wp.int64(capacity) + wp.int64(1)))
    if source[0] > wp.int64(capacity):
        wp.printf(
            "Mesh soft-contact capacity exceeded: soft_contact_max=%d, required=%lld. "
            "Increase soft_contact_max to at least %lld for this collision pass; "
            "this collision result is incomplete.\n",
            capacity,
            source[0],
            source[0],
        )


@wp.func
def _oriented_contact_normal(diff: wp.vec3, d: float, reference: wp.vec3):

    if d > CONTACT_NORMAL_DEGENERATE_EPS and wp.dot(diff, reference) >= 0.0:
        return diff / d
    return reference


@wp.func
def _face_vertex_velocity(mesh: wp.handle, index: wp.int32):

    face = index / 3
    corner = index - face * 3
    u = wp.where(corner == 0, 1.0, 0.0)
    v = wp.where(corner == 1, 1.0, 0.0)
    return wp.mesh_eval_velocity(mesh, face, u, v)


@wp.func
def _feature_mesh_sign(
    mesh: wp.handle, X_sw: wp.transform, scale: wp.vec3, soft: wp.vec3, sign_method: int, feature_distance: float
):
    """Sign a soft feature point: -1 inside, 1 outside, 2 on the surface, 0 without a surface.

    A soft edge crossing a rigid face has its closest point to that face's boundary edges exactly
    on the face, where a global inside/outside query only reports roundoff; the caller then
    resolves the side from local feature geometry. The on-surface tolerance, in world units,
    covers rounding of the world-to-mesh transform and separations negligible against the pair's
    feature distance.
    """
    query_point = wp.cw_div(wp.transform_point(X_sw, soft), scale)
    query = mesh_query_point_sign(mesh, query_point, 1.0e6, sign_method)
    if not query.result:
        return int(0)
    surface = wp.mesh_eval_position(mesh, query.face, query.u, query.v)
    separation = wp.length(wp.cw_mul(query_point - surface, scale))
    if separation <= 2.0e-6 * (wp.length(soft) + wp.length(X_sw.p)) + 1.0e-4 * feature_distance:
        return int(2)
    return wp.where(query.sign < 0.0, -1, 1)


@wp.func
def _local_side(outward: bool, inward: bool, separation: wp.vec3, reference: wp.vec3) -> int:
    """Side of an on-surface soft point: an exclusive validity cone decides, else ``reference``."""
    if outward != inward:
        return wp.where(inward, -1, 1)
    return wp.where(wp.dot(separation, reference) < 0.0, -1, 1)


@wp.kernel(enable_backward=False)
def _detect_mesh_vertex_contacts(
    vt_pairs: wp.array[wp.vec2i],
    partition_depth: int,
    particle_q: wp.array[wp.vec3],
    particle_radius: wp.array[float],
    body_q: wp.array[wp.transform],
    shape_transform: wp.array[wp.transform],
    shape_body: wp.array[wp.int32],
    shape_flags: wp.array[wp.int32],
    shape_scale: wp.array[wp.vec3],
    shape_source_ptr: wp.array[wp.handle],
    shape_mesh_properties: wp.array[wp.int32],
    shape_lower: wp.array[wp.vec3],
    shape_upper: wp.array[wp.vec3],
    shape_margin: wp.array[float],
    gap: float,
    contact_max: wp.int32,
    soft_contact_overflow: SoftContactOverflow,
    contact_count: wp.array[wp.int64],
    features: wp.array[wp.vec3i],
    contact_shapes: wp.array[int],
):
    """Report every rigid face within the contact band of a soft vertex."""

    partitions = 1 << partition_depth
    tid = wp.tid() >> partition_depth
    lane = wp.tid() & (partitions - 1)
    pair = vt_pairs[tid]
    particle_index = pair[0]
    shape_index = pair[1]
    if (shape_flags[shape_index] & ShapeFlags.COLLIDE_PARTICLES) == 0:
        return

    px = particle_q[particle_index]
    radius = particle_radius[particle_index]
    _X_bs, _X_ws, X_sw = _shape_frames(shape_body, body_q, shape_transform, shape_index)
    x_local = wp.transform_point(X_sw, px)
    scale = shape_scale[shape_index]
    s_margin = shape_margin[shape_index] if shape_margin.shape[0] > 0 else 0.0
    threshold = gap + s_margin + radius
    lower_bound = shape_lower[shape_index] - wp.vec3(threshold)
    upper_bound = shape_upper[shape_index] + wp.vec3(threshold)
    if (
        x_local[0] < lower_bound[0]
        or x_local[1] < lower_bound[1]
        or x_local[2] < lower_bound[2]
        or x_local[0] > upper_bound[0]
        or x_local[1] > upper_bound[1]
        or x_local[2] > upper_bound[2]
    ):
        return

    mesh = shape_source_ptr[shape_index]
    min_scale = wp.min(wp.min(wp.abs(scale[0]), wp.abs(scale[1])), wp.abs(scale[2]))
    x_mesh = wp.cw_div(x_local, scale)
    r_mesh = threshold / min_scale
    sign_method = resolve_mesh_sign_method(shape_mesh_properties[shape_index])
    # Share the fallback answer before the lanes traverse different BVH partitions.
    # Expanded shape bounds above have already rejected distant particles.
    recovery_radius = wp.length(upper_bound - lower_bound) / min_scale
    sign_and_face = _mesh_partition_sign(
        mesh, x_mesh, r_mesh, recovery_radius, partitions, sign_method == MeshSignMethod.PARITY
    )
    vertex_sign = sign_and_face[0]
    recovery_face = sign_and_face[1]
    if lane == 0 and recovery_face >= 0:
        _append_mesh_contact(
            _MESH_FEATURE_VT + _MESH_FEATURE_INSIDE + _MESH_FEATURE_RECOVERY,
            particle_index,
            shape_index,
            recovery_face,
            particle_index,
            contact_max,
            soft_contact_overflow,
            contact_count,
            features,
            contact_shapes,
        )
    # Sign queries can skip slivers that DAT still needs. Traverse even if unresolved.
    root = _mesh_query_partition(mesh, lane, partition_depth)
    if root == -2:
        return
    query = wp.bvh_query_sphere(wp.mesh_get_bvh(mesh), x_mesh, r_mesh, root)
    face = wp.int32(0)
    while wp.bvh_query_next(query, face):
        a = wp.cw_mul(wp.mesh_get_point(mesh, face * 3 + 0), scale)
        b = wp.cw_mul(wp.mesh_get_point(mesh, face * 3 + 1), scale)
        c = wp.cw_mul(wp.mesh_get_point(mesh, face * 3 + 2), scale)
        cp, _rigid_bary, _feature = triangle_closest_point(a, b, c, x_local)
        if wp.length(x_local - cp) < threshold:
            _append_mesh_contact(
                _mesh_feature_flags(_MESH_FEATURE_VT, vertex_sign),
                particle_index,
                shape_index,
                face,
                particle_index,
                contact_max,
                soft_contact_overflow,
                contact_count,
                features,
                contact_shapes,
            )


@wp.kernel(enable_backward=False)
def _detect_mesh_face_contacts(
    rigid_vertex_table: wp.array[wp.vec2i],
    particle_q: wp.array[wp.vec3],
    particle_radius: wp.array[float],
    tri_indices: wp.array2d[wp.int32],
    body_q: wp.array[wp.transform],
    shape_transform: wp.array[wp.transform],
    shape_body: wp.array[wp.int32],
    shape_flags: wp.array[wp.int32],
    shape_scale: wp.array[wp.vec3],
    shape_source_ptr: wp.array[wp.handle],
    shape_mesh_properties: wp.array[wp.int32],
    shape_world: wp.array[wp.int32],
    shape_margin: wp.array[float],
    bvh_tris_id: wp.handle,
    bvh_tris_group_roots: wp.array[wp.int32],
    world_count: wp.int32,
    gap: float,
    max_particle_radius: float,
    contact_max: wp.int32,
    soft_contact_overflow: SoftContactOverflow,
    face_offsets: wp.array[int],
    vertex_spans: wp.array[wp.vec3i],
    edge_spans: wp.array[wp.vec3i],
    rigid_edge_slots: wp.array[int],
    neighbors: wp.array[int],
    vertex_outward: wp.array[wp.vec3],
    edge_outward: wp.array[wp.vec3],
    contact_count: wp.array[wp.int64],
    features: wp.array[wp.vec3i],
    contact_shapes: wp.array[int],
):

    tid = wp.tid()
    entry = rigid_vertex_table[tid]
    shape_index = entry[0]
    index = entry[1]
    if (shape_flags[shape_index] & ShapeFlags.COLLIDE_PARTICLES) == 0:
        return

    scale = shape_scale[shape_index]
    _X_bs, X_ws, _X_sw = _shape_frames(shape_body, body_q, shape_transform, shape_index)
    mesh = shape_source_ptr[shape_index]
    x_local = wp.cw_mul(wp.mesh_get_point(mesh, index), scale)
    x_w = wp.transform_point(X_ws, x_local)
    s_margin = shape_margin[shape_index] if shape_margin.shape[0] > 0 else 0.0
    bound = gap + s_margin + max_particle_radius
    slot = face_offsets[shape_index] + index
    lower = x_w - wp.vec3(bound)
    upper = x_w + wp.vec3(bound)

    rigid_world = shape_world[shape_index]

    for query_pass in range(2):
        run_query = bool(False)
        query_all = bool(False)
        group_root = wp.int32(-1)

        if rigid_world < 0:
            if query_pass == 0:
                run_query = True
                query_all = True
        else:
            if query_pass == 0:
                group_root = bvh_tris_group_roots[rigid_world]
            else:
                group_root = bvh_tris_group_roots[world_count]
            run_query = group_root >= 0

        if run_query:
            if query_all:
                group_root = -1
            query = wp.bvh_query_aabb(bvh_tris_id, lower, upper, group_root)

            tri_index = wp.int32(0)
            while wp.bvh_query_next(query, tri_index):
                t0 = tri_indices[tri_index, 0]
                t1 = tri_indices[tri_index, 1]
                t2 = tri_indices[tri_index, 2]
                cp, _bary, _feature = triangle_closest_point(particle_q[t0], particle_q[t1], particle_q[t2], x_w)
                r_soft = wp.max(particle_radius[t0], wp.max(particle_radius[t1], particle_radius[t2]))
                if wp.length(cp - x_w) < gap + s_margin + r_soft:
                    cp_local = wp.transform_point(_X_sw, cp)
                    diff = cp_local - x_local
                    # The cones only resolve which side an on-surface point lies on; they do not
                    # reject the pair (see mesh_contact_valid).
                    outward = _cone_valid(mesh, scale, x_local, diff, vertex_spans[slot], neighbors)
                    inward = _cone_valid(mesh, scale, x_local, -diff, vertex_spans[slot], neighbors)
                    sign = _feature_mesh_sign(
                        mesh,
                        _X_sw,
                        scale,
                        cp,
                        resolve_mesh_sign_method(shape_mesh_properties[shape_index]),
                        wp.length(cp - x_w),
                    )
                    if sign == 2:
                        reference = transform_normal_with_scale(X_ws, scale, vertex_outward[tid])
                        sign = _local_side(outward, inward, cp - x_w, reference)
                    _append_mesh_contact(
                        _mesh_feature_flags(_MESH_FEATURE_TV, sign),
                        tri_index,
                        shape_index,
                        tid,
                        t0,
                        contact_max,
                        soft_contact_overflow,
                        contact_count,
                        features,
                        contact_shapes,
                    )


@wp.kernel(enable_backward=False)
def _detect_mesh_edge_contacts(
    rigid_edge_table: wp.array[wp.vec3i],
    particle_q: wp.array[wp.vec3],
    particle_radius: wp.array[float],
    edge_indices: wp.array2d[wp.int32],
    body_q: wp.array[wp.transform],
    shape_transform: wp.array[wp.transform],
    shape_body: wp.array[wp.int32],
    shape_flags: wp.array[wp.int32],
    shape_scale: wp.array[wp.vec3],
    shape_source_ptr: wp.array[wp.handle],
    shape_mesh_properties: wp.array[wp.int32],
    shape_world: wp.array[wp.int32],
    shape_margin: wp.array[float],
    bvh_edges_id: wp.handle,
    bvh_edges_group_roots: wp.array[wp.int32],
    world_count: wp.int32,
    gap: float,
    max_particle_radius: float,
    contact_max: wp.int32,
    soft_contact_overflow: SoftContactOverflow,
    face_offsets: wp.array[int],
    vertex_spans: wp.array[wp.vec3i],
    edge_spans: wp.array[wp.vec3i],
    rigid_edge_slots: wp.array[int],
    neighbors: wp.array[int],
    vertex_outward: wp.array[wp.vec3],
    edge_outward: wp.array[wp.vec3],
    contact_count: wp.array[wp.int64],
    features: wp.array[wp.vec3i],
    contact_shapes: wp.array[int],
):

    tid = wp.tid()
    entry = rigid_edge_table[tid]
    shape_index = entry[0]
    index0 = entry[1]
    index1 = entry[2]
    if (shape_flags[shape_index] & ShapeFlags.COLLIDE_PARTICLES) == 0:
        return

    scale = shape_scale[shape_index]
    _X_bs, X_ws, _X_sw = _shape_frames(shape_body, body_q, shape_transform, shape_index)
    mesh = shape_source_ptr[shape_index]
    r0_w = wp.transform_point(X_ws, wp.cw_mul(wp.mesh_get_point(mesh, index0), scale))
    r1_w = wp.transform_point(X_ws, wp.cw_mul(wp.mesh_get_point(mesh, index1), scale))
    s_margin = shape_margin[shape_index] if shape_margin.shape[0] > 0 else 0.0
    bound = gap + s_margin + max_particle_radius
    slot = rigid_edge_slots[tid]
    edge_length = wp.length(r1_w - r0_w)
    axis = wp.vec3(0.0, 0.0, 1.0)
    if edge_length > 0.0:
        axis = (r1_w - r0_w) / edge_length

    rigid_world = shape_world[shape_index]

    for query_pass in range(2):
        run_query = bool(False)
        query_all = bool(False)
        group_root = wp.int32(-1)

        if rigid_world < 0:
            if query_pass == 0:
                run_query = True
                query_all = True
        else:
            if query_pass == 0:
                group_root = bvh_edges_group_roots[rigid_world]
            else:
                group_root = bvh_edges_group_roots[world_count]
            run_query = group_root >= 0

        if run_query:
            if query_all:
                group_root = -1
            query = wp.bvh_query_capsule(bvh_edges_id, r0_w, axis, bound, group_root)

            edge_index = wp.int32(0)
            while wp.bvh_query_next(query, edge_index, edge_length):
                sv0 = edge_indices[edge_index, 2]
                sv1 = edge_indices[edge_index, 3]
                # Preserve short nonzero edges: Warp compares epsilon with squared lengths.
                std = wp.closest_point_edge_edge(r0_w, r1_w, particle_q[sv0], particle_q[sv1], 0.0)
                r_soft = wp.max(particle_radius[sv0], particle_radius[sv1])
                if std[2] < gap + s_margin + r_soft:
                    soft_point = particle_q[sv0] + std[1] * (particle_q[sv1] - particle_q[sv0])
                    rigid_point = r0_w + std[0] * (r1_w - r0_w)
                    rigid_local = wp.transform_point(_X_sw, rigid_point)
                    diff_local = wp.transform_vector(_X_sw, soft_point - rigid_point)
                    # As for face contacts, the cones only resolve on-surface sides.
                    outward = _cone_valid(mesh, scale, rigid_local, diff_local, edge_spans[slot], neighbors)
                    inward = _cone_valid(mesh, scale, rigid_local, -diff_local, edge_spans[slot], neighbors)
                    sign = _feature_mesh_sign(
                        mesh,
                        _X_sw,
                        scale,
                        soft_point,
                        resolve_mesh_sign_method(shape_mesh_properties[shape_index]),
                        std[2],
                    )
                    if sign == 2:
                        reference = transform_normal_with_scale(X_ws, scale, edge_outward[tid])
                        sign = _local_side(outward, inward, soft_point - rigid_point, reference)
                    _append_mesh_contact(
                        _mesh_feature_flags(_MESH_FEATURE_EE, sign),
                        edge_index,
                        shape_index,
                        tid,
                        sv0,
                        contact_max,
                        soft_contact_overflow,
                        contact_count,
                        features,
                        contact_shapes,
                    )


@wp.kernel(enable_backward=False)
def _detect_mesh_edge_penetrations(
    rigid_face_table: wp.array[wp.vec2i],
    particle_q: wp.array[wp.vec3],
    particle_flags: wp.array[wp.int32],
    edge_indices: wp.array2d[wp.int32],
    body_q: wp.array[wp.transform],
    shape_transform: wp.array[wp.transform],
    shape_body: wp.array[wp.int32],
    shape_flags: wp.array[wp.int32],
    shape_scale: wp.array[wp.vec3],
    shape_source_ptr: wp.array[wp.handle],
    shape_mesh_properties: wp.array[wp.int32],
    shape_world: wp.array[wp.int32],
    bvh_edges_id: wp.handle,
    bvh_edges_group_roots: wp.array[wp.int32],
    world_count: wp.int32,
    contact_max: wp.int32,
    soft_contact_overflow: SoftContactOverflow,
    face_offsets: wp.array[int],
    vertex_spans: wp.array[wp.vec3i],
    edge_spans: wp.array[wp.vec3i],
    contact_count: wp.array[wp.int64],
    features: wp.array[wp.vec3i],
    params: wp.array[float],
    contact_shapes: wp.array[int],
):
    """Recover soft edges that pass through a mesh, including deeper than feature pairs track.

    A gripper can pinch a soft edge, whose vertices stay outside, deeper into a pad than the band
    that feature pairs search. Such an edge enters and leaves the solid through rigid triangles;
    the contact pairs the middle of that chord with its nearest surface point (see evaluation).
    Each triangle searches only its own bounds, so scenes without crossings stay cheap.
    This retains the last-crossing recovery strategy: it does not enumerate every
    interior interval when an edge passes through a nonconvex or disconnected solid.
    """
    tid = wp.tid()
    entry = rigid_face_table[tid]
    shape_index = entry[0]
    face = entry[1]
    if (shape_flags[shape_index] & ShapeFlags.COLLIDE_PARTICLES) == 0:
        return
    scale = shape_scale[shape_index]
    _X_bs, X_ws, X_sw = _shape_frames(shape_body, body_q, shape_transform, shape_index)
    mesh = shape_source_ptr[shape_index]
    a = wp.transform_point(X_ws, wp.cw_mul(wp.mesh_get_point(mesh, face * 3 + 0), scale))
    b = wp.transform_point(X_ws, wp.cw_mul(wp.mesh_get_point(mesh, face * 3 + 1), scale))
    c = wp.transform_point(X_ws, wp.cw_mul(wp.mesh_get_point(mesh, face * 3 + 2), scale))
    method = resolve_mesh_sign_method(shape_mesh_properties[shape_index])
    lower = wp.min(a, wp.min(b, c))
    upper = wp.max(a, wp.max(b, c))

    rigid_world = shape_world[shape_index]
    for query_pass in range(2):
        group_root = wp.int32(-1)
        run_query = rigid_world < 0 and query_pass == 0
        if rigid_world >= 0:
            group_root = bvh_edges_group_roots[wp.where(query_pass == 0, rigid_world, world_count)]
            run_query = group_root >= 0
        if run_query:
            query = wp.bvh_query_aabb(bvh_edges_id, lower, upper, group_root)
            edge_index = wp.int32(0)
            while wp.bvh_query_next(query, edge_index):
                sv0 = edge_indices[edge_index, 2]
                sv1 = edge_indices[edge_index, 3]
                active = (particle_flags[sv0] & ParticleFlags.ACTIVE) | (particle_flags[sv1] & ParticleFlags.ACTIVE)
                if active == 0:
                    continue
                soft0 = particle_q[sv0]
                soft1 = particle_q[sv1]
                p = wp.cw_div(wp.transform_point(X_sw, soft0), scale)
                q = wp.cw_div(wp.transform_point(X_sw, soft1), scale)
                hit = _segment_triangle_hit(
                    p,
                    q,
                    wp.mesh_get_point(mesh, face * 3),
                    wp.mesh_get_point(mesh, face * 3 + 1),
                    wp.mesh_get_point(mesh, face * 3 + 2),
                )
                crossing = hit[0]
                offset = face_offsets[shape_index]
                if crossing < 0.0 or _crossing_owner(face, hit, offset, vertex_spans, edge_spans) != face:
                    continue
                # For a single interior interval, the first and last crossings bound
                # one chord. Its midpoint is the deepest point of a slab such as a pad.
                # If the chord reaches a soft endpoint, the vertex pass handles it.
                length = wp.length(p - q)
                last_hit = wp.mesh_query_ray(mesh, q, (p - q) / length, length)
                if not last_hit.result:
                    continue
                last_face = last_hit.face
                last = _segment_triangle_hit(
                    p,
                    q,
                    wp.mesh_get_point(mesh, last_face * 3),
                    wp.mesh_get_point(mesh, last_face * 3 + 1),
                    wp.mesh_get_point(mesh, last_face * 3 + 2),
                )
                # A reverse ray can choose the other triangle at this same crossing.
                # Compare feature owners, not triangle IDs or rounded ray parameters.
                if last[0] <= crossing or _crossing_owner(last_face, last, offset, vertex_spans, edge_spans) == face:
                    continue
                t = 0.5 * (crossing + last[0])
                if t > crossing and _is_inside(mesh, X_sw, scale, soft0 + t * (soft1 - soft0), method):
                    slot = _append_mesh_contact(
                        _MESH_FEATURE_EE_DEPTH + _MESH_FEATURE_INSIDE + _MESH_FEATURE_RECOVERY,
                        edge_index,
                        shape_index,
                        tid,
                        sv0,
                        contact_max,
                        soft_contact_overflow,
                        contact_count,
                        features,
                        contact_shapes,
                    )
                    if slot >= 0:
                        params[slot] = t


@wp.func
def _nearest_surface_contact(
    mesh: wp.handle, X_bs: wp.transform, X_sw: wp.transform, scale: wp.vec3, point: wp.vec3, sign_method: int
):
    """Body-frame position and velocity of the mesh surface point nearest to a world point.

    Also returns that face's shape-frame normal, the fallback for a degenerate separation.
    """
    query = mesh_query_point_sign(mesh, wp.cw_div(wp.transform_point(X_sw, point), scale), 1.0e6, sign_method)
    surface = wp.cw_mul(wp.mesh_eval_position(mesh, query.face, query.u, query.v), scale)
    velocity = wp.cw_mul(wp.mesh_eval_velocity(mesh, query.face, query.u, query.v), scale)
    face_normal = wp.mesh_eval_face_normal(mesh, query.face)
    return wp.transform_point(X_bs, surface), wp.transform_vector(X_bs, velocity), face_normal


@wp.kernel
def _evaluate_mesh_contacts(
    mesh_state: wp.array[wp.int32],
    contact_count: wp.array[wp.int32],
    features: wp.array[wp.vec3i],
    contact_shapes: wp.array[int],
    contact_max: wp.int32,
    shape_type: wp.array[int],
    particle_q: wp.array[wp.vec3],
    tri_indices: wp.array2d[wp.int32],
    edge_indices: wp.array2d[wp.int32],
    body_q: wp.array[wp.transform],
    shape_transform: wp.array[wp.transform],
    shape_body: wp.array[wp.int32],
    shape_scale: wp.array[wp.vec3],
    shape_source_ptr: wp.array[wp.handle],
    shape_mesh_properties: wp.array[wp.int32],
    params: wp.array[float],
    rigid_vertex_table: wp.array[wp.vec2i],
    rigid_vertex_normals: wp.array[wp.vec3],
    rigid_edge_table: wp.array[wp.vec3i],
    rigid_edge_outward_dirs: wp.array[wp.vec3],
    edge_edge_parallel_epsilon: float,
    soft_contact_particle: wp.array[wp.int32],
    soft_contact_indices: wp.array[wp.vec3i],
    soft_contact_rigid_indices: wp.array[wp.vec3i],
    soft_contact_barycentric: wp.array[wp.vec3],
    soft_contact_body_pos: wp.array[wp.vec3],
    soft_contact_body_vel: wp.array[wp.vec3],
    soft_contact_normal: wp.array[wp.vec3],
):

    tid = wp.tid()
    # Records below the mesh block belong to other passes, including per-particle contacts
    # against meshes excluded from the full-surface pass.
    # Force selection must not disable this evaluation's backward replay.
    if tid < mesh_state[0] or tid >= wp.min(contact_count[0], contact_max):
        return
    shape = contact_shapes[tid]
    if shape_type[shape] != GeoType.MESH and shape_type[shape] != GeoType.CONVEX_MESH:
        return
    feature = features[tid]
    family = feature[0] & _MESH_FEATURE_FAMILY_MASK
    soft_feature = feature[1]
    if feature[0] < 0:
        return
    shape_index = contact_shapes[tid]
    rigid_feature = feature[2]

    X_bs, X_ws, X_sw = _shape_frames(shape_body, body_q, shape_transform, shape_index)
    mesh = shape_source_ptr[shape_index]
    scale = shape_scale[shape_index]

    particle = wp.int32(-1)
    corners = wp.vec3i(-1, -1, -1)
    rigid_corners = wp.vec3i(-1, -1, -1)
    bary = wp.vec3(0.0)
    body_pos = wp.vec3(0.0)
    body_vel = wp.vec3(0.0)
    normal = wp.vec3(0.0)

    if family == _MESH_FEATURE_VT:
        particle = soft_feature
        corners = wp.vec3i(particle, -1, -1)
        bary = wp.vec3(1.0, 0.0, 0.0)
        face = rigid_feature
        if (feature[0] & _MESH_FEATURE_RECOVERY) == 0:
            rigid_corners = wp.vec3i(3 * face, 3 * face + 1, 3 * face + 2)
        x_local = wp.transform_point(X_sw, particle_q[particle])
        a = wp.cw_mul(wp.mesh_get_point(mesh, face * 3 + 0), scale)
        b = wp.cw_mul(wp.mesh_get_point(mesh, face * 3 + 1), scale)
        c = wp.cw_mul(wp.mesh_get_point(mesh, face * 3 + 2), scale)
        cp, rigid_bary, _feature = triangle_closest_point(a, b, c, x_local)
        diff = x_local - cp
        det_sign = wp.sign(scale[0] * scale[1] * scale[2])
        tri_n = wp.normalize(wp.cross(b - a, c - a)) * det_sign
        normal = wp.transform_vector(X_ws, _oriented_contact_normal(diff, wp.length(diff), tri_n))
        v_local = wp.cw_mul(wp.mesh_eval_velocity(mesh, face, rigid_bary[0], rigid_bary[1]), scale)
        body_pos = wp.transform_point(X_bs, cp)
        body_vel = wp.transform_vector(X_bs, v_local)
    elif family == _MESH_FEATURE_EE_DEPTH:
        sv0 = edge_indices[soft_feature, 2]
        sv1 = edge_indices[soft_feature, 3]
        corners = wp.vec3i(sv0, sv1, -1)
        t = params[tid]
        bary = wp.vec3(1.0 - t, t, 0.0)
        probe = particle_q[sv0] + t * (particle_q[sv1] - particle_q[sv0])
        body_pos, body_vel, face_normal = _nearest_surface_contact(
            mesh, X_bs, X_sw, scale, probe, resolve_mesh_sign_method(shape_mesh_properties[shape_index])
        )
        normal = transform_normal_with_scale(X_ws, scale, face_normal)
    elif family == _MESH_FEATURE_TV:
        vertex_entry = rigid_vertex_table[rigid_feature]
        index = vertex_entry[1]
        rigid_corners = wp.vec3i(index, -1, -1)
        t0 = tri_indices[soft_feature, 0]
        t1 = tri_indices[soft_feature, 1]
        t2 = tri_indices[soft_feature, 2]
        corners = wp.vec3i(t0, t1, t2)
        x_local = wp.cw_mul(wp.mesh_get_point(mesh, index), scale)
        x_w = wp.transform_point(X_ws, x_local)
        cp, bary, _feature = triangle_closest_point(particle_q[t0], particle_q[t1], particle_q[t2], x_w)
        diff = cp - x_w
        n_ref = transform_normal_with_scale(X_ws, scale, rigid_vertex_normals[rigid_feature])
        normal = _oriented_contact_normal(diff, wp.length(diff), n_ref)
        v_local = wp.cw_mul(_face_vertex_velocity(mesh, index), scale)
        body_pos = wp.transform_point(X_bs, x_local)
        body_vel = wp.transform_vector(X_bs, v_local)
    else:
        edge_entry = rigid_edge_table[rigid_feature]
        index0 = edge_entry[1]
        index1 = edge_entry[2]
        rigid_corners = wp.vec3i(index0, index1, -1)
        sv0 = edge_indices[soft_feature, 2]
        sv1 = edge_indices[soft_feature, 3]
        corners = wp.vec3i(sv0, sv1, -1)
        r0_local = wp.cw_mul(wp.mesh_get_point(mesh, index0), scale)
        r1_local = wp.cw_mul(wp.mesh_get_point(mesh, index1), scale)
        r0_w = wp.transform_point(X_ws, r0_local)
        r1_w = wp.transform_point(X_ws, r1_local)
        s0 = particle_q[sv0]
        s1 = particle_q[sv1]
        std = wp.closest_point_edge_edge(r0_w, r1_w, s0, s1, 0.0)
        s = std[0]
        t = std[1]
        bary = wp.vec3(1.0 - t, t, 0.0)
        x_rigid = r0_w + s * (r1_w - r0_w)
        x_soft = s0 + t * (s1 - s0)
        e_rigid = r1_w - r0_w
        e_soft = s1 - s0
        cr = wp.cross(e_rigid, e_soft)
        cr_len = wp.length(cr)
        outward_w = transform_normal_with_scale(X_ws, scale, rigid_edge_outward_dirs[rigid_feature])
        if cr_len > edge_edge_parallel_epsilon * wp.length(e_rigid) * wp.length(e_soft):
            n_ref = cr / cr_len
            if wp.dot(n_ref, outward_w) < 0.0:
                n_ref = -n_ref
        else:
            n_ref = outward_w
        diff = x_soft - x_rigid
        normal = _oriented_contact_normal(diff, wp.length(diff), n_ref)
        v0 = _face_vertex_velocity(mesh, index0)
        v1 = _face_vertex_velocity(mesh, index1)
        body_pos = wp.transform_point(X_bs, r0_local + s * (r1_local - r0_local))
        body_vel = wp.transform_vector(X_bs, wp.cw_mul((1.0 - s) * v0 + s * v1, scale))

    soft_point = bary[0] * particle_q[corners[0]]
    if corners[1] >= 0:
        soft_point += bary[1] * particle_q[corners[1]]
    if corners[2] >= 0:
        soft_point += bary[2] * particle_q[corners[2]]
    rigid_point = wp.transform_point(X_ws, wp.transform_point(wp.transform_inverse(X_bs), body_pos))
    diff_world = soft_point - rigid_point
    distance_world = wp.length(diff_world)
    if distance_world > CONTACT_NORMAL_DEGENERATE_EPS:
        sign = wp.where((feature[0] & _MESH_FEATURE_INSIDE) != 0, -1.0, 1.0)
        normal = sign * diff_world / distance_world

    soft_contact_particle[tid] = particle
    soft_contact_indices[tid] = corners
    soft_contact_rigid_indices[tid] = rigid_corners
    soft_contact_barycentric[tid] = bary
    soft_contact_body_pos[tid] = body_pos
    soft_contact_body_vel[tid] = body_vel
    soft_contact_normal[tid] = normal


@wp.kernel(enable_backward=False)
def _mesh_sort_keys(
    begin: wp.array[int],
    count: wp.array[int],
    features: wp.array[wp.vec3i],
    shapes: wp.array[int],
    major: bool,
    keys: wp.array[wp.int64],
    order: wp.array[int],
):
    i = wp.tid()
    if not major:
        order[i] = i
    row = order[i]
    # Sort inactive entries to the end. The mesh block can start anywhere
    # in the contact buffer and its extent is known only on the device.
    key = wp.int64(0x7FFFFFFFFFFFFFFF)
    if row >= begin[0] and row < count[0]:
        feature = features[row]
        if major:
            key = (wp.int64(feature[0]) << wp.int64(32)) | wp.int64(shapes[row])
        else:
            key = (wp.int64(feature[1]) << wp.int64(32)) | wp.int64(feature[2])
    keys[i] = key


@wp.kernel(enable_backward=False)
def _gather_mesh_features(
    begin: wp.array[int],
    count: wp.array[int],
    order: wp.array[int],
    features: wp.array[wp.vec3i],
    shapes: wp.array[int],
    params: wp.array[float],
    sorted_features: wp.array[wp.vec3i],
    sorted_shapes: wp.array[int],
    sorted_params: wp.array[float],
):
    i = wp.tid()
    if i < begin[0] or i >= count[0]:
        return
    src = order[i - begin[0]]
    sorted_features[i] = features[src]
    sorted_shapes[i] = shapes[src]
    # Only depth probes write a parameter. Other slots can contain an old probe.
    depth = (features[src][0] & _MESH_FEATURE_FAMILY_MASK) == _MESH_FEATURE_EE_DEPTH
    sorted_params[i] = params[src] if depth else 0.0


class MeshContactSorter:
    """Order mesh features before differentiable geometry evaluation."""

    def __init__(self, capacity: int, device: wp.Device):
        self.keys = wp.empty(2 * capacity, dtype=wp.int64, device=device)
        self.order = wp.empty(2 * capacity, dtype=int, device=device)
        self.features = wp.empty(capacity, dtype=wp.vec3i, device=device)
        self.shapes = wp.empty(capacity, dtype=int, device=device)
        self.params = wp.zeros(capacity, dtype=float, device=device)

    def sort(self, contacts: Contacts):
        # Each feature pair emits at most one row per family and shape.
        # Two stable passes keep full-width IDs and avoid a host count read.
        capacity = contacts.soft_contact_max
        bounds = [contacts._soft_contact_mesh_state, contacts.soft_contact_count]
        for major in (False, True):
            wp.launch(
                _mesh_sort_keys,
                dim=capacity,
                inputs=[*bounds, self.features, self.shapes, major, self.keys, self.order],
                device=contacts.device,
                record_tape=False,
            )
            wp.utils.radix_sort_pairs(self.keys, self.order, capacity)
        wp.launch(
            _gather_mesh_features,
            dim=capacity,
            inputs=[*bounds, self.order, self.features, self.shapes, self.params],
            outputs=[
                contacts._soft_contact_mesh_features,
                contacts.soft_contact_shape,
                contacts._soft_contact_mesh_params,
            ],
            device=contacts.device,
            record_tape=False,
        )


def launch_soft_mesh_contacts(
    *,
    model: Model,
    state: State,
    contacts: Contacts,
    gap: float,
    data,
    soft_contact_overflow: SoftContactOverflow,
    sorter: MeshContactSorter | None = None,
):
    """Append mesh contacts and evaluate geometry in final slot order."""
    device = model.device
    vt_pairs = data.vertex_pairs
    rigid_vertex_table, _vertex_normals, rigid_edge_table, _edge_normals = data.rigid_features
    detector = data.detector
    max_particle_radius = model.particle_max_radius
    if detector is not None:
        detector.vertex_positions = state.particle_q
        detector.refit_triangles()
        if model.edge_count:
            detector.refit_edges()
    contact_count = data.contact_count
    if contacts._soft_contact_mesh_features is None:
        allocate_soft_mesh_contact_buffers(contacts)
    contacts._soft_contact_mesh_data = data
    # A previous mesh row may now contain an analytic contact. Explicit tags also
    # survive the row reordering performed by coupled contact buffers.
    contacts._soft_contact_mesh_features.view(wp.int32).fill_(-1)
    wp.launch(
        _begin_mesh_contacts,
        dim=1,
        inputs=[contacts.soft_contact_count, contact_count],
        outputs=[contacts._soft_contact_mesh_state],
        device=device,
        record_tape=False,
    )
    features = contacts._soft_contact_mesh_features
    params = contacts._soft_contact_mesh_params
    contact_shapes = contacts.soft_contact_shape
    if sorter is not None:
        if contacts.soft_contact_max != sorter.features.size:
            raise ValueError("Deterministic mesh contacts require the pipeline's soft_contact_max.")
        features, contact_shapes, params = sorter.features, sorter.shapes, sorter.params
    n_vt = int(vt_pairs.shape[0])
    n_tv = int(rigid_vertex_table.shape[0])
    n_ee = int(rigid_edge_table.shape[0])
    contact_max = int(features.shape[0])
    if n_vt == 0 and n_tv == 0 and n_ee == 0:
        return

    cone_args = data.adjacency

    shape_args = [
        state.body_q,
        model.shape_transform,
        model.shape_body,
        model.shape_flags,
        model.shape_scale,
        model.shape_source_ptr,
        model._shape_mesh_properties,
    ]

    if n_vt > 0:
        # CUDA shares the nearest query within a warp. CPU queries keep one
        # worker and the same exact traversal, without redundant sign queries.
        partition_depth = _MESH_QUERY_PARTITION_DEPTH if device.is_cuda else 0
        wp.launch(
            _detect_mesh_vertex_contacts,
            dim=n_vt << partition_depth,
            inputs=[
                vt_pairs,
                partition_depth,
                state.particle_q,
                model.particle_radius,
                state.body_q,
                model.shape_transform,
                model.shape_body,
                model.shape_flags,
                model.shape_scale,
                model.shape_source_ptr,
                model._shape_mesh_properties,
                model.shape_collision_aabb_lower,
                model.shape_collision_aabb_upper,
                model.shape_margin,
                gap,
                contact_max,
                soft_contact_overflow,
            ],
            outputs=[contact_count, features, contact_shapes],
            device=device,
            record_tape=False,
            block_dim=64,
        )

    if detector is not None and n_tv > 0:
        wp.launch(
            _detect_mesh_face_contacts,
            dim=n_tv,
            inputs=[
                rigid_vertex_table,
                state.particle_q,
                model.particle_radius,
                model.tri_indices,
                *shape_args,
                model.shape_world,
                model.shape_margin,
                detector.bvh_tris.id,
                detector.bvh_tris_group_roots,
                model.world_count,
                gap,
                max_particle_radius,
                contact_max,
                soft_contact_overflow,
                *cone_args,
            ],
            outputs=[contact_count, features, contact_shapes],
            device=device,
            record_tape=False,
            block_dim=64,
        )

    if detector is not None and n_ee > 0:
        wp.launch(
            _detect_mesh_edge_contacts,
            dim=n_ee,
            inputs=[
                rigid_edge_table,
                state.particle_q,
                model.particle_radius,
                model.edge_indices,
                *shape_args,
                model.shape_world,
                model.shape_margin,
                detector.bvh_edges.id,
                detector.bvh_edges_group_roots,
                model.world_count,
                gap,
                max_particle_radius,
                contact_max,
                soft_contact_overflow,
                *cone_args,
            ],
            outputs=[contact_count, features, contact_shapes],
            device=device,
            record_tape=False,
            block_dim=64,
        )

    if detector is not None and model.edge_count and len(data.rigid_faces):
        wp.launch(
            _detect_mesh_edge_penetrations,
            dim=len(data.rigid_faces),
            inputs=[
                data.rigid_faces,
                state.particle_q,
                model.particle_flags,
                model.edge_indices,
                *shape_args,
                model.shape_world,
                detector.bvh_edges.id,
                detector.bvh_edges_group_roots,
                model.world_count,
                contact_max,
                soft_contact_overflow,
                *data.adjacency[:3],
            ],
            outputs=[contact_count, features, params, contact_shapes],
            device=device,
            record_tape=False,
            block_dim=64,
        )

    wp.launch(
        _end_mesh_contacts,
        dim=1,
        inputs=[contact_count, contacts.soft_contact_count, contact_max],
        device=device,
        record_tape=False,
    )
    if contact_max == 0:
        return
    if sorter is not None:
        sorter.sort(contacts)
    _launch_evaluate_mesh_contacts(model, state, contacts, data)


def _launch_evaluate_mesh_contacts(model: Model, state: State, contacts: Contacts, data, *, record_tape: bool = True):
    """Evaluate contact geometry for the mesh block's feature records."""
    features = contacts._soft_contact_mesh_features
    rigid_vertex_table, rigid_vertex_normals, rigid_edge_table, rigid_edge_outward_dirs = data.rigid_features
    wp.launch(
        _evaluate_mesh_contacts,
        dim=features.shape[0],
        inputs=[
            contacts._soft_contact_mesh_state,
            contacts.soft_contact_count,
            features,
            contacts.soft_contact_shape,
            features.shape[0],
            model.shape_type,
            state.particle_q,
            model.tri_indices,
            model.edge_indices,
            state.body_q,
            model.shape_transform,
            model.shape_body,
            model.shape_scale,
            model.shape_source_ptr,
            model._shape_mesh_properties,
            contacts._soft_contact_mesh_params,
            rigid_vertex_table,
            rigid_vertex_normals,
            rigid_edge_table,
            rigid_edge_outward_dirs,
            data.edge_edge_parallel_epsilon,
        ],
        outputs=[
            contacts.soft_contact_particle,
            contacts.soft_contact_indices,
            contacts.soft_contact_rigid_indices,
            contacts.soft_contact_barycentric,
            contacts.soft_contact_body_pos,
            contacts.soft_contact_body_vel,
            contacts.soft_contact_normal,
        ],
        device=model.device,
        record_tape=record_tape,
    )


def allocate_soft_mesh_contact_buffers(contacts: Contacts) -> None:
    """Allocate mesh feature records and detection-time geometry workspace."""
    capacity = contacts.soft_contact_max
    device = contacts.device
    contacts._soft_contact_mesh_features = wp.full(capacity, wp.vec3i(-1, -1, -1), dtype=wp.vec3i, device=device)
    contacts._soft_contact_mesh_params = wp.zeros(capacity, dtype=float, device=device)
    # First mesh record, used only by detection-time geometry evaluation.
    contacts._soft_contact_mesh_state = wp.zeros(1, dtype=wp.int32, device=device)


@wp.func
def mesh_contact_valid(
    feature: wp.vec3i,
    shape_index: int,
    particle_q: wp.array[wp.vec3],
    particle_flags: wp.array[wp.int32],
    tri_indices: wp.array2d[wp.int32],
    edge_indices: wp.array2d[wp.int32],
    body_q: wp.array[wp.transform],
    shape_transform: wp.array[wp.transform],
    shape_body: wp.array[wp.int32],
    shape_scale: wp.array[wp.vec3],
    shape_source_ptr: wp.array[wp.handle],
    rigid_vertex_table: wp.array[wp.vec2i],
    rigid_edge_table: wp.array[wp.vec3i],
    face_offsets: wp.array[int],
    vertex_spans: wp.array[wp.vec3i],
    edge_spans: wp.array[wp.vec3i],
    neighbors: wp.array[int],
    soft_adjacency: MeshAdjacencyData,
) -> bool:
    """Test current geometry and canonical ownership of an activity-eligible mesh record.

    VT/TV test the closest TARGET feature's incident neighbors and keep one owner face for a
    shared target vertex/edge. TV ownership ignores wholly inactive triangles, which still
    constrain the target cone. Reverse VT and TV queries are separate energy contributions,
    even at vertex endpoints. EE tests both sides and defers endpoint solutions to VT/TV. This
    test is discrete: a small motion can flip it, so solvers should apply it to force evaluation
    only and keep every record for penetration prevention. The caller checks particle activity
    and rejects unresolved signs. Recovery records need no further geometric selection here.
    """
    if (feature[0] & _MESH_FEATURE_RECOVERY) != 0:
        return True
    family = feature[0] & _MESH_FEATURE_FAMILY_MASK
    if family == _MESH_FEATURE_EE_DEPTH:
        return True
    sign = wp.where((feature[0] & _MESH_FEATURE_INSIDE) != 0, -1.0, 1.0)
    _X_bs, X_ws, X_sw = _shape_frames(shape_body, body_q, shape_transform, shape_index)
    mesh = shape_source_ptr[shape_index]
    scale = shape_scale[shape_index]

    if family == _MESH_FEATURE_VT:
        face = feature[2]
        x_local = wp.transform_point(X_sw, particle_q[feature[1]])
        a = wp.cw_mul(wp.mesh_get_point(mesh, face * 3 + 0), scale)
        b = wp.cw_mul(wp.mesh_get_point(mesh, face * 3 + 1), scale)
        c = wp.cw_mul(wp.mesh_get_point(mesh, face * 3 + 2), scale)
        cp, rigid_bary, _feature = triangle_closest_point(a, b, c, x_local)
        return _face_valid(
            mesh,
            scale,
            cp,
            sign * (x_local - cp),
            rigid_bary,
            face,
            face_offsets[shape_index],
            vertex_spans,
            edge_spans,
            neighbors,
        )

    if family == _MESH_FEATURE_TV:
        index = rigid_vertex_table[feature[2]][1]
        x_local = wp.cw_mul(wp.mesh_get_point(mesh, index), scale)
        x_w = wp.transform_point(X_ws, x_local)
        t0 = tri_indices[feature[1], 0]
        t1 = tri_indices[feature[1], 1]
        t2 = tri_indices[feature[1], 2]
        cp, bary, _feature = triangle_closest_point(particle_q[t0], particle_q[t1], particle_q[t2], x_w)
        return _soft_face_valid(
            particle_q, particle_flags, tri_indices, soft_adjacency, cp, sign * (x_w - cp), bary, feature[1]
        )

    entry = rigid_edge_table[feature[2]]
    r0_w = wp.transform_point(X_ws, wp.cw_mul(wp.mesh_get_point(mesh, entry[1]), scale))
    r1_w = wp.transform_point(X_ws, wp.cw_mul(wp.mesh_get_point(mesh, entry[2]), scale))
    sv0 = edge_indices[feature[1], 2]
    sv1 = edge_indices[feature[1], 3]
    std = wp.closest_point_edge_edge(r0_w, r1_w, particle_q[sv0], particle_q[sv1], 0.0)
    # OGC Eq. (14) uses the wireframe edge region, not Eq. (9)'s face-clipped
    # region. Closest points must be strictly inside both edges; adjacent faces
    # do not restrict EE force eligibility. Endpoints are handled by VT/TV.
    return 0.0 < std[0] and std[0] < 1.0 and 0.0 < std[1] and std[1] < 1.0


@wp.struct
class _SoftContactFilterData:
    """References used to select forces at the consumer's current configuration."""

    features: wp.array[wp.vec3i]
    contact_count: wp.array[wp.int32]
    contact_max: int
    contact_shapes: wp.array[wp.int32]
    source_overflow: wp.array[wp.int32]
    soft_contact_indices: wp.array[wp.vec3i]
    particle_q: wp.array[wp.vec3]
    particle_flags: wp.array[wp.int32]
    tri_indices: wp.array2d[wp.int32]
    edge_indices: wp.array2d[wp.int32]
    body_q: wp.array[wp.transform]
    shape_transform: wp.array[wp.transform]
    shape_body: wp.array[wp.int32]
    shape_scale: wp.array[wp.vec3]
    shape_source_ptr: wp.array[wp.handle]
    rigid_vertex_table: wp.array[wp.vec2i]
    rigid_edge_table: wp.array[wp.vec3i]
    face_offsets: wp.array[int]
    vertex_spans: wp.array[wp.vec3i]
    edge_spans: wp.array[wp.vec3i]
    neighbors: wp.array[int]
    soft_adjacency: MeshAdjacencyData


def _make_soft_contact_filter_data(
    model: Model,
    contacts: Contacts,
    particle_q: wp.array[wp.vec3],
    body_q: wp.array[wp.transform] | None,
) -> _SoftContactFilterData:
    """Bind existing arrays to an evaluation; allocate no device storage or position snapshots."""
    result = _SoftContactFilterData()
    data = contacts._soft_contact_mesh_data
    if data is None:
        if contacts._soft_contact_mesh_features is not None:
            raise ValueError("Mesh contact features require their topology data for force evaluation")
        return result
    if contacts._soft_contact_mesh_features is None:
        raise ValueError("Mesh contact topology requires per-contact feature records")
    result.features = contacts._soft_contact_mesh_features
    result.contact_count = contacts.soft_contact_count
    result.contact_max = contacts.soft_contact_max
    result.source_overflow = contacts._soft_contact_source_overflow
    result.contact_shapes = contacts.soft_contact_shape
    result.soft_contact_indices = contacts.soft_contact_indices
    result.particle_q = particle_q
    result.particle_flags = model.particle_flags
    result.tri_indices = model.tri_indices
    result.edge_indices = model.edge_indices
    result.body_q = body_q
    result.shape_transform = model.shape_transform
    # Coupled views retain shape IDs but may compact body IDs.
    result.shape_body = model.shape_body
    result.shape_scale = model.shape_scale
    result.shape_source_ptr = model.shape_source_ptr
    result.rigid_vertex_table, _vertex_normals, result.rigid_edge_table, _edge_normals = data.rigid_features
    (
        result.face_offsets,
        result.vertex_spans,
        result.edge_spans,
        _rigid_edge_slots,
        result.neighbors,
    ) = data.adjacency[:5]
    result.soft_adjacency = model.soft_mesh_adjacency_device
    return result


@wp.func
def _soft_contact_force_enabled(contact_index: int, data: _SoftContactFilterData) -> bool:
    """Select mesh forces from live particle activity, geometry, and feature ownership.

    Preserve all raw records for DAT. Recovery and overflow can bypass geometric
    selection, but a mesh row still needs a resolved sign and at least one ACTIVE particle. Zero
    inverse mass does not make an ACTIVE particle ineligible for contact forces.
    """
    if not data.features:
        return True
    count = wp.min(data.contact_count[0], data.contact_max)
    if contact_index >= count:
        return False
    feature = data.features[contact_index]
    # Analytic rows retain their existing force behavior.
    if feature[0] < 0:
        return True
    if (feature[0] & _MESH_FEATURE_SIGN_UNKNOWN) != 0:
        return False
    active = int(0)
    corners = data.soft_contact_indices[contact_index]
    for k in range(3):
        if corners[k] >= 0:
            active |= data.particle_flags[corners[k]] & ParticleFlags.ACTIVE
    if active == 0:
        return False
    # Preserve the geometric fallback for stored, active rows after overflow.
    if data.contact_count[0] > data.contact_max or data.source_overflow[0] != 0:
        return True
    return mesh_contact_valid(
        feature,
        data.contact_shapes[contact_index],
        data.particle_q,
        data.particle_flags,
        data.tri_indices,
        data.edge_indices,
        data.body_q,
        data.shape_transform,
        data.shape_body,
        data.shape_scale,
        data.shape_source_ptr,
        data.rigid_vertex_table,
        data.rigid_edge_table,
        data.face_offsets,
        data.vertex_spans,
        data.edge_spans,
        data.neighbors,
        data.soft_adjacency,
    )


class MeshContactData:
    """Fixed mesh topology and acceleration structures; no candidate-contact buffer."""

    @property
    def edge_edge_parallel_epsilon(self) -> float:
        """Keep the legacy sine threshold for a shared detector with an explicit positive cutoff."""
        if self.detector is not None and self.detector.edge_edge_parallel_epsilon > 0.0:
            return self.detector.edge_edge_parallel_epsilon
        # A zero squared-length cutoff must not disable the angular guard.
        return 1.0e-5

    def __init__(
        self,
        model: Model,
        shape_mask: np.ndarray,
        vertex_pairs: wp.array[wp.vec2i],
        contact_headroom: int = 8,
    ):
        self.vertex_pairs = vertex_pairs
        meshes = _collision_meshes(model, shape_mask)
        if model.tri_count:
            self.rigid_features = _build_rigid_features(model, meshes)
            if model.edge_count == 0:
                self.rigid_features = (
                    *self.rigid_features[:2],
                    wp.empty(0, dtype=wp.vec3i, device=model.device),
                    wp.empty(0, dtype=wp.vec3, device=model.device),
                )
            self.detector = TriMeshCollisionDetector(model)
        else:
            self.rigid_features = (
                wp.empty(0, dtype=wp.vec2i, device=model.device),
                wp.empty(0, dtype=wp.vec3, device=model.device),
                wp.empty(0, dtype=wp.vec3i, device=model.device),
                wp.empty(0, dtype=wp.vec3, device=model.device),
            )
            self.detector = None
        face_rows = [
            np.column_stack((np.full(len(mesh.indices) // 3, shape), np.arange(len(mesh.indices) // 3)))
            for shape, mesh in meshes.items()
        ]
        self.rigid_faces = wp.array(
            np.concatenate(face_rows).astype(np.int32) if face_rows else np.empty((0, 2), np.int32),
            dtype=wp.vec2i,
            device=model.device,
        )
        vertices, vertex_normals, edges, edge_normals = self.rigid_features
        if (
            max(_MESH_QUERY_PARTITIONS * len(vertex_pairs), len(vertices), len(edges), len(self.rigid_faces))
            > np.iinfo(np.int32).max
        ):
            raise ValueError("Mesh contact queries exceed 32-bit indexing capacity.")
        adjacency = _build_feature_adjacency(model, meshes, edges)
        self.adjacency = [*adjacency, vertex_normals, edge_normals]
        # A query emits at most one contact per feature pair, or two depth probes per
        # face crossing. Bound the wide append counter before allocating; final writes
        # remain capacity checked.
        max_faces = max(len(mesh.indices) // 3 for mesh in meshes.values())
        bound = (
            len(vertex_pairs) * (max_faces + 1)
            + len(vertices) * model.tri_count
            + len(edges) * model.edge_count
            + 2 * len(self.rigid_faces) * model.edge_count
        )
        if bound > np.iinfo(np.int64).max - np.iinfo(np.int32).max:
            raise ValueError("Mesh contact pairs exceed 64-bit counting capacity.")
        self.contact_count = wp.empty(1, dtype=wp.int64, device=model.device)
        # Budget records per query source, as in the dense BVH backend. This is
        # a tunable estimate, not a bound; every write remains capacity checked.
        particle_world = model.particle_world.numpy()
        shape_world = model.shape_world.numpy()[shape_mask]
        shape_counts = np.bincount(shape_world + 1, minlength=model.world_count + 1)

        def count_pairs(indices, column):
            if indices is None:
                return 0
            indices = indices.numpy()
            worlds = particle_world[indices[:, column]]
            counts = np.bincount(worlds + 1, minlength=model.world_count + 1)
            return int(
                counts[0] * len(shape_world)
                + (len(worlds) - counts[0]) * shape_counts[0]
                + counts[1:] @ shape_counts[1:]
            )

        face_pairs = count_pairs(model.tri_indices, 0)
        edge_pairs = count_pairs(model.edge_indices, 2)
        query_count = len(vertex_pairs) + len(vertices) + len(edges)
        # Endpoint records coexist with VT until the solver filters them. Estimate
        # one TV row per soft triangle corner and one EE row per soft edge endpoint,
        # plus one nearest-surface recovery row per particle query. Like the previous
        # per-feature estimate, this is not a bound on dense overlapping surfaces.
        endpoint_hint = 3 * face_pairs + 2 * edge_pairs + len(vertex_pairs)
        self.contact_capacity_hint = contact_headroom * query_count + endpoint_hint
