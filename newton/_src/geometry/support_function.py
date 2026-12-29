# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""
Support mapping functions for collision detection primitives.

This module implements support mapping (also called support functions) for various
geometric primitives. A support mapping finds the furthest point of a shape in a
given direction, which is a fundamental operation for collision detection algorithms
like GJK, MPR, and EPA.

The support mapping operates in the shape's local coordinate frame and returns the
support point (furthest point in the given direction).

Supported primitives:
- Box (axis-aligned rectangular prism)
- Sphere
- Capsule (cylinder with hemispherical caps)
- Ellipsoid
- Cylinder
- Cone
- Plane (finite rectangular plane)
- Convex hull (arbitrary convex mesh)
- Triangle

The module also provides utilities for packing mesh IDs into vectors and
defining generic shape data structures that work across all primitive types.
"""

import enum
from typing import Any

import warp as wp

from .types import GeoType

# Relative deadband factor for box support-map sign decisions.
# Near-zero direction components (e.g. from quaternion rotation noise ~1e-14)
# are treated as non-negative, biasing toward the +1 vertex.
BOX_SUPPORT_DEADBAND = 1.0e-10
_CENTERED_BOX_SUPPORT_TIE_EPSILON = 1.0e-6
# Hull certification is independent of the support-walk lookup-table resolution.
_CONVEX_HULL_VALID = wp.constant(1 << 16)
_MESH_COPLANAR_EDGES = wp.constant(1 << 17)
_CONVEX_SUPPORT_RESOLUTION_MASK = wp.constant((1 << 16) - 1)
_TRIANGLE_FLAT_INTERIOR = wp.constant(1 << 6)
_TRIANGLE_BOUNDARY_VERTEX_ONLY = wp.constant(1 << 7)

TRIANGLE_PRISM_EXTRUSION = 1.0
"""Depth [m] a triangle is extruded along -Z to give a heightfield cell volume."""


@wp.func_native("""
#if defined(__CUDA_ARCH__)
return __frsqrt_rn(value);
#else
return 1.0f / sqrtf(value);
#endif
""")
def _support_rsqrt_rn(value: float) -> float:
    """Return a round-to-nearest reciprocal square root of a positive value."""
    ...


@wp.func_native("""
#if defined(__CUDA_ARCH__)
const unsigned int lane = threadIdx.x & 31u;
return lane;
#else
return 0;
#endif
""")
def _warp_lane() -> int:
    """Return this thread's lane in its warp, or zero on the CPU."""
    ...


@wp.func_native("""
#if defined(__CUDA_ARCH__)
return 32;
#else
return 1;
#endif
""")
def _warp_lane_count() -> int:
    """Return the number of lanes that cooperate on one warp-wide query."""
    ...


@wp.func_native("""
#if defined(__CUDA_ARCH__)
float best_value = value;
int best_index = index;
for (int offset = 16; offset > 0; offset >>= 1) {
    const float other_value = __shfl_xor_sync(0xffffffffu, best_value, offset);
    const int other_index = __shfl_xor_sync(0xffffffffu, best_index, offset);
    if (other_value > best_value
        || (other_value == best_value && (unsigned int)other_index < (unsigned int)best_index)) {
        best_value = other_value;
        best_index = other_index;
    }
}
return best_index;
#else
return index;
#endif
""")
def _warp_first_argmax(value: float, index: int) -> int:
    """Return the lowest index holding the warp-wide maximum value.

    All 32 lanes must call this together. Lanes without a candidate pass
    index -1, which loses every tie.
    """
    ...


@wp.func_native("""
#if defined(__CUDA_ARCH__)
return (int)__ballot_sync(0xffffffffu, predicate != 0);
#else
return predicate != 0 ? 1 : 0;
#endif
""")
def _warp_ballot(predicate: int) -> int:
    """Return a bit mask of the warp's lanes whose predicate is nonzero.

    All 32 lanes must call this together.
    """
    ...


@wp.func_native("""
#if defined(__CUDA_ARCH__)
return __shfl_sync(0xffffffffu, value, source_lane);
#else
return value;
#endif
""")
def _warp_shuffle(value: int, source_lane: int) -> int:
    """Return ``value`` from lane ``source_lane`` of the warp.

    All 32 lanes must call this together.
    """
    ...


# Is not allowed to share values with GeoType
class GeoTypeEx(enum.IntEnum):
    TRIANGLE = 1000
    TRIANGLE_PRISM = 1001


@wp.struct
class SupportMapDataProvider:
    """Optional model-owned hull validation and topology data for support mapping."""

    shape_support_data: wp.array[wp.vec4i]
    support_neighbors: wp.array[int]


@wp.struct
class AcceleratedSupportMapDataProvider:
    """Model-owned directional support-map acceleration data."""

    shape_support_data: wp.array[wp.vec4i]
    support_lut: wp.array[int]
    support_vertex_offsets: wp.array[int]
    support_neighbors: wp.array[int]


# Separate types keep ``scan_lanes`` out of the other kernels: the extra field made their driver JIT 2.5x slower.
@wp.struct
class CooperativeSupportMapDataProvider:
    """:class:`SupportMapDataProvider` for :func:`create_warp_cooperative_support`."""

    shape_support_data: wp.array[wp.vec4i]
    support_neighbors: wp.array[int]
    # Lanes of the warp that share each hull scan. Zero or one scans serially.
    scan_lanes: int


@wp.struct
class CooperativeAcceleratedSupportMapDataProvider:
    """:class:`AcceleratedSupportMapDataProvider` for :func:`create_warp_cooperative_support`."""

    shape_support_data: wp.array[wp.vec4i]
    support_lut: wp.array[int]
    support_vertex_offsets: wp.array[int]
    support_neighbors: wp.array[int]
    scan_lanes: int


@wp.func
def pack_mesh_ptr(ptr: wp.handle) -> wp.vec3:
    """Pack a mesh ID into three floats using up to 22 bits per component."""
    bits = wp.uint64(ptr)
    chunk1 = float(bits & wp.uint64(0x3FFFFF))  # bits 0-21
    chunk2 = float((bits >> wp.uint64(22)) & wp.uint64(0x3FFFFF))  # bits 22-43
    chunk3 = float((bits >> wp.uint64(44)) & wp.uint64(0xFFFFF))  # bits 44-63 (20 bits)

    return wp.vec3(chunk1, chunk2, chunk3)


@wp.func
def unpack_mesh_ptr(arr: wp.vec3) -> wp.handle:
    """Unpack a mesh ID from three floats."""
    # Convert floats back to integers and combine
    chunk1 = wp.uint64(arr[0]) & wp.uint64(0x3FFFFF)
    chunk2 = (wp.uint64(arr[1]) & wp.uint64(0x3FFFFF)) << wp.uint64(22)
    chunk3 = (wp.uint64(arr[2]) & wp.uint64(0xFFFFF)) << wp.uint64(44)

    return chunk1 | chunk2 | chunk3


@wp.struct
class GenericShapeData:
    """
    Minimal shape descriptor for support mapping.

    Fields:
    - shape_type: matches values from GeoType
    - scale: parameter encoding per primitive
      - BOX: half-extents (x, y, z)
      - SPHERE: radius in x
      - CAPSULE: radius in x, half-height in y (axis +Z)
      - ELLIPSOID: semi-axes (x, y, z)
      - CYLINDER: end radius in x, half-height in y, barrel radius in z (axis +Z)
      - CONE: radius in x, half-height in y (axis +Z, apex at +Z)
      - PLANE: half-width in x, half-length in y (lies in XY plane at z=0, normal along +Z)
      - TRIANGLE: vertex B-A stored in scale, vertex C-A stored in auxiliary
      - TRIANGLE_PRISM: same as TRIANGLE; support function extrudes 1 m along -Z
    """

    shape_type: int
    scale: wp.vec3
    auxiliary: wp.vec3
    center: wp.vec3  # Precomputed local AABB center for convex seed initialization.
    bounds_half: wp.vec3  # Optional enclosing local AABB half-extents for penetration bounds.
    shape_index: int  # Index for optional model-owned support-map acceleration data.
    smooth_edges: int  # Coplanar AB/BC/CA in bits 0-2, concave in bits 3-5, triangle flags above.


@wp.func
def triangle_smooth_edges(
    shape_metadata: wp.array[wp.vec4i], topology: wp.array[int], shape: int, triangle: int, scale: wp.vec3
) -> int:
    """Read the triangle's edge masks and boundary flags from support metadata."""
    if shape >= shape_metadata.shape[0]:
        return 0
    metadata = shape_metadata[shape]
    if (metadata[3] & _MESH_COPLANAR_EDGES) == 0:
        return 0
    index = metadata[2] + triangle
    if index < 0 or index >= topology.shape[0]:
        return 0
    mask = topology[index]
    if scale[0] * scale[1] * scale[2] < 0.0:
        # Swap AB and CA in both masks, preserving the triangle-wide flags.
        mask = ((mask & 0b001001) << 2) | (mask & ~0b101101) | ((mask & 0b100100) >> 2)
    return mask


@wp.func
def triangle_barycentric(ab: wp.vec3, ac: wp.vec3, point: wp.vec3) -> tuple[float, float, wp.vec3, float]:
    """Return the barycentric coordinates of ``point`` along ``ab`` and ``ac``, the unit normal, and twice the area.

    Cross products avoid the cancellation of the Gram determinant, which
    float32 rounds to zero for slivers that still have a well-defined plane.
    A collapsed triangle returns zero area.

    Args:
        ab: Edge from vertex A to B [m].
        ac: Edge from vertex A to C [m].
        point: Point relative to vertex A [m], projected along the normal.
    """
    normal = wp.cross(ab, ac)
    area_sq = wp.dot(normal, normal)
    if area_sq <= 0.0:
        return 0.0, 0.0, wp.vec3(0.0), 0.0
    u = wp.dot(wp.cross(point, ac), normal) / area_sq
    v = wp.dot(wp.cross(ab, point), normal) / area_sq
    area = wp.sqrt(area_sq)
    return u, v, normal / area, area


@wp.func
def triangle_witness_tolerance(point: wp.vec3) -> float:
    """Return the world-distance accuracy [m] of a convex-query witness at ``point``."""
    return 1.0e-5 * wp.max(1.0, wp.length(point))


@wp.func
def triangle_seam_normal(
    geom: GenericShapeData, point: wp.vec3, normal: wp.vec3, interior: wp.vec3
) -> tuple[bool, wp.vec3]:
    """Return the face normal for a contact at a coplanar seam of mesh triangle ``geom``.

    An internal edge between coplanar triangles is not a surface feature, but a
    query against one triangle can lean its normal across that edge. Callers
    replace such a normal with the face normal, oriented toward the other
    shape's ``interior``, when the face supports the other shape there, and
    reject the contact otherwise. Real boundaries, creases, and vertices keep
    ``normal``.

    Args:
        geom: Triangle shape data in its local frame, with ``smooth_edges`` set.
        point: Contact witness on the triangle [m], in the triangle frame.
        normal: Unit contact normal, in the triangle frame.
        interior: A point inside the other shape [m], in the triangle frame.

    Returns:
        Whether the witness lies on a coplanar seam, and the face normal if so.
    """
    mask = geom.smooth_edges & 7
    if mask == 0:
        return False, normal
    ab, ac = geom.scale, geom.auxiliary
    u, v, face, area = triangle_barycentric(ab, ac, point)
    if area <= 0.0:
        return False, normal
    if wp.dot(face, interior) < 0.0:
        face = -face
    # Match MPR's world-distance witness accuracy, rather than using a
    # dimensionless barycentric tolerance that varies with triangle size.
    tolerance = triangle_witness_tolerance(point)
    edge_ab = wp.abs(v) * area <= tolerance * wp.length(ab)
    edge_bc = wp.abs(1.0 - u - v) * area <= tolerance * wp.length(ac - ab)
    edge_ca = wp.abs(u) * area <= tolerance * wp.length(ac)
    smooth = False
    if edge_ab and edge_ca:
        smooth = (mask & 5) == 5
    elif edge_ab and edge_bc:
        smooth = (mask & 3) == 3
    elif edge_bc and edge_ca:
        smooth = (mask & 6) == 6
    else:
        smooth = (edge_ab and (mask & 1) != 0) or (edge_bc and (mask & 2) != 0) or (edge_ca and (mask & 4) != 0)
    if not smooth:
        # A shape overlapping the triangle by a sliver along a seam leaves the
        # penetration witness anywhere inside that sliver, beyond the tolerance.
        # The feature the normal leans out of is exact: the triangle's support
        # along it. A lean out of a seam, or out of a vertex between seams, is
        # still on the continued face.
        top = wp.max(0.0, wp.max(wp.dot(ab, normal), wp.dot(ac, normal)))
        on_a = top <= tolerance
        on_b = top - wp.dot(ab, normal) <= tolerance
        on_c = top - wp.dot(ac, normal) <= tolerance
        if on_a and on_b and on_c:
            smooth = False
        elif on_a and on_b:
            smooth = (mask & 1) != 0
        elif on_b and on_c:
            smooth = (mask & 2) != 0
        elif on_c and on_a:
            smooth = (mask & 4) != 0
        elif on_a:
            smooth = (mask & 5) == 5
        elif on_b:
            smooth = (mask & 3) == 3
        else:
            smooth = (mask & 6) == 6
    if smooth:
        return True, face
    return False, normal


@wp.func
def triangle_contains_projection(geom: GenericShapeData, point: wp.vec3, tolerance: float) -> bool:
    """Return whether ``point`` projects onto mesh triangle ``geom`` along its face normal.

    Args:
        geom: Triangle shape data in its local frame, with vertex A at the origin.
        point: Point [m] in the triangle frame.
        tolerance: Distance [m] by which the projection may lie outside the triangle.
    """
    ab, ac = geom.scale, geom.auxiliary
    u, v, _face, area = triangle_barycentric(ab, ac, point)
    if area <= 0.0:
        return False
    # Compare each barycentric coordinate with the distance to its opposite edge.
    return (
        v * area >= -tolerance * wp.length(ab)
        and (1.0 - u - v) * area >= -tolerance * wp.length(ac - ab)
        and u * area >= -tolerance * wp.length(ac)
    )


@wp.func
def triangle_edge_outward(start: wp.vec3, end: wp.vec3, opposite: wp.vec3) -> wp.vec3:
    """Return the unit normal of edge ``start``-``end`` in the triangle's plane, pointing away from ``opposite``."""
    edge = end - start
    inward = opposite - start
    inward = inward - edge * (wp.dot(inward, edge) / wp.max(wp.dot(edge, edge), 1.0e-30))
    return -wp.normalize(inward)


@wp.func
def _has_verified_hull(geom: Any, provider: Any) -> bool:
    """Check topology independently of whether a mesh has support acceleration."""
    if geom.shape_type != int(GeoType.CONVEX_MESH):
        return True
    if geom.shape_index < 0 or geom.shape_index >= provider.shape_support_data.shape[0]:
        return False
    packed = provider.shape_support_data[geom.shape_index][3]
    return packed > 0 and (packed & _CONVEX_HULL_VALID) != 0


@wp.func
def _hull_edge_block(geom: Any, provider: Any) -> int:
    """Return the start of a verified hull's edge block in ``support_neighbors``, or -1.

    The block holds the edge count followed by one ``(a, b, c1, c2)`` record per
    edge, where ``cross(b - a, c1 - a)`` and ``cross(c2 - a, b - a)`` are the
    outward normals of the edge's two faces in the unscaled mesh frame.
    """
    if not _has_verified_hull(geom, provider) or geom.shape_type != int(GeoType.CONVEX_MESH):
        return -1
    start = provider.shape_support_data[geom.shape_index][2]
    if start < 0 or start >= provider.support_neighbors.shape[0]:
        return -1
    if start + 1 + 4 * provider.support_neighbors[start] > provider.support_neighbors.shape[0]:
        return -1
    return start


@wp.func
def _octahedral_support_seed(direction: wp.vec3, resolution: int, lut_start: int, lut: wp.array[int]) -> int:
    """Return a directional seed vertex from an octahedral lookup table."""
    length = wp.abs(direction[0]) + wp.abs(direction[1]) + wp.abs(direction[2])
    if length <= 1.0e-20:
        return lut[lut_start]
    p = wp.vec2(direction[0] / length, direction[1] / length)
    if direction[2] < 0.0:
        old = p
        sx = 1.0 if old[0] >= 0.0 else -1.0
        sy = 1.0 if old[1] >= 0.0 else -1.0
        p = wp.vec2((1.0 - wp.abs(old[1])) * sx, (1.0 - wp.abs(old[0])) * sy)
    x = int(wp.round(wp.clamp(0.5 * p[0] + 0.5, 0.0, 1.0) * float(resolution - 1)))
    y = int(wp.round(wp.clamp(0.5 * p[1] + 0.5, 0.0, 1.0) * float(resolution - 1)))
    return lut[lut_start + y * resolution + x]


@wp.func
def _support_map_convex_mesh(geom: GenericShapeData, direction: wp.vec3, data_provider: Any) -> wp.vec3:
    """Return convex-mesh support, using an edge walk when acceleration data is available."""
    mesh = wp.mesh_get(unpack_mesh_ptr(geom.auxiliary))
    scaled_dir = wp.cw_mul(direction, geom.scale)
    best_idx = int(0)

    accelerated = geom.shape_index >= 0 and data_provider.shape_support_data.shape[0] > geom.shape_index
    if accelerated:
        support_data = data_provider.shape_support_data[geom.shape_index]
        packed = support_data[3]
        resolution = packed & _CONVEX_SUPPORT_RESOLUTION_MASK
        accelerated = packed > 0 and resolution > 0
        if accelerated:
            best_idx = _octahedral_support_seed(scaled_dir, resolution, support_data[0], data_provider.support_lut)
            best_dot = wp.dot(mesh.points[best_idx], scaled_dir)
            improved = int(1)
            iteration = int(0)
            while improved != 0 and iteration < mesh.points.shape[0]:
                improved = 0
                candidate_idx = best_idx
                candidate_dot = best_dot
                begin = data_provider.support_vertex_offsets[support_data[1] + best_idx]
                end = data_provider.support_vertex_offsets[support_data[1] + best_idx + 1]
                for slot in range(begin, end):
                    vertex = data_provider.support_neighbors[support_data[2] + slot]
                    value = wp.dot(mesh.points[vertex], scaled_dir)
                    if value > candidate_dot or (value == candidate_dot and vertex < candidate_idx):
                        candidate_dot = value
                        candidate_idx = vertex
                if candidate_idx != best_idx:
                    best_idx = candidate_idx
                    best_dot = candidate_dot
                    improved = 1
                iteration += 1

    if not accelerated:
        max_dot = float(-1.0e10)
        for i in range(mesh.points.shape[0]):
            dot_val = wp.dot(mesh.points[i], scaled_dir)
            if dot_val > max_dot:
                max_dot = dot_val
                best_idx = i

    return wp.cw_mul(mesh.points[best_idx], geom.scale)


@wp.func
def _support_map_convex_mesh_exhaustive(geom: GenericShapeData, direction: wp.vec3) -> wp.vec3:
    """Return convex-mesh support by scanning all vertices."""
    mesh = wp.mesh_get(unpack_mesh_ptr(geom.auxiliary))
    scaled_dir = wp.cw_mul(direction, geom.scale)
    best_idx = int(0)
    max_dot = float(-1.0e10)
    for i in range(mesh.points.shape[0]):
        dot_val = wp.dot(mesh.points[i], scaled_dir)
        if dot_val > max_dot:
            max_dot = dot_val
            best_idx = i
    return wp.cw_mul(mesh.points[best_idx], geom.scale)


# Out of line: a full hull scan outweighs the call, and warp kernels query support at many sites.
@wp.func(inline=False)
def _support_map_convex_mesh_exhaustive_warp(geom: GenericShapeData, direction: wp.vec3) -> wp.vec3:
    """Return :func:`_support_map_convex_mesh_exhaustive`'s vertex, scanned by a whole warp.

    Every lane of the warp must call this with the same arguments. Each lane
    scans every 32nd vertex and the warp keeps the first maximum, so the
    result is the serial scan's.
    """
    mesh = wp.mesh_get(unpack_mesh_ptr(geom.auxiliary))
    scaled_dir = wp.cw_mul(direction, geom.scale)
    best_idx = int(-1)
    max_dot = float(-1.0e10)
    for i in range(_warp_lane(), mesh.points.shape[0], _warp_lane_count()):
        dot_val = wp.dot(mesh.points[i], scaled_dir)
        if dot_val > max_dot:
            max_dot = dot_val
            best_idx = i
    best_idx = _warp_first_argmax(max_dot, best_idx)
    if best_idx < 0:
        best_idx = 0
    return wp.cw_mul(mesh.points[best_idx], geom.scale)


@wp.func
def _support_map_convex_mesh_warp(geom: GenericShapeData, direction: wp.vec3, data_provider: Any) -> wp.vec3:
    """Return :func:`_support_map_convex_mesh`'s vertex, computed by a whole warp.

    Every lane of the warp must call this with the same arguments. With
    acceleration data, the warp walks the hull as one lane would, but each
    lane checks every 32nd neighbor of the current vertex, and the warp
    keeps the first maximum. Otherwise it is
    :func:`_support_map_convex_mesh_exhaustive_warp`. Either way the result
    is the serial query's.
    """
    mesh = wp.mesh_get(unpack_mesh_ptr(geom.auxiliary))
    scaled_dir = wp.cw_mul(direction, geom.scale)
    accelerated = geom.shape_index >= 0 and data_provider.shape_support_data.shape[0] > geom.shape_index
    if accelerated:
        support_data = data_provider.shape_support_data[geom.shape_index]
        packed = support_data[3]
        resolution = packed & _CONVEX_SUPPORT_RESOLUTION_MASK
        accelerated = packed > 0 and resolution > 0
        if accelerated:
            best_idx = _octahedral_support_seed(scaled_dir, resolution, support_data[0], data_provider.support_lut)
            improved = int(1)
            iteration = int(0)
            while improved != 0 and iteration < mesh.points.shape[0]:
                candidate_idx = best_idx
                candidate_dot = wp.dot(mesh.points[best_idx], scaled_dir)
                begin = data_provider.support_vertex_offsets[support_data[1] + best_idx]
                end = data_provider.support_vertex_offsets[support_data[1] + best_idx + 1]
                for slot in range(begin + _warp_lane(), end, _warp_lane_count()):
                    vertex = data_provider.support_neighbors[support_data[2] + slot]
                    value = wp.dot(mesh.points[vertex], scaled_dir)
                    if value > candidate_dot or (value == candidate_dot and vertex < candidate_idx):
                        candidate_dot = value
                        candidate_idx = vertex
                candidate_idx = _warp_first_argmax(candidate_dot, candidate_idx)
                improved = int(candidate_idx != best_idx)
                best_idx = candidate_idx
                iteration += 1
            return wp.cw_mul(mesh.points[best_idx], geom.scale)
    return _support_map_convex_mesh_exhaustive_warp(geom, direction)


@wp.func
def _support_map_box(geom: GenericShapeData, direction: wp.vec3) -> wp.vec3:
    """Return the support point of a box in its local frame."""
    direction_scale = wp.max(wp.abs(direction[0]), wp.max(wp.abs(direction[1]), wp.abs(direction[2])))
    threshold = BOX_SUPPORT_DEADBAND * direction_scale
    sx = 1.0 if direction[0] >= -threshold else -1.0
    sy = 1.0 if direction[1] >= -threshold else -1.0
    sz = 1.0 if direction[2] >= -threshold else -1.0
    return wp.vec3(sx * geom.scale[0], sy * geom.scale[1], sz * geom.scale[2])


# Out of line: GJK/MPR call it at ~150 sites, and inlining each copy dominated compile time.
@wp.func(inline=False)
def support_map(geom: GenericShapeData, direction: wp.vec3, data_provider: Any) -> wp.vec3:
    """
    Return the support point of a primitive in its local frame.

    Conventions for `geom.scale` and `geom.auxiliary`:
    - BOX: half-extents in x/y/z
    - SPHERE: radius in x component
    - CAPSULE: radius in x, half-height in y (axis along +Z)
    - ELLIPSOID: semi-axes in x/y/z
    - CYLINDER: end radius in x, half-height in y, barrel radius in z (axis along +Z)
    - CONE: radius in x, half-height in y (axis along +Z, apex at +Z)
    - PLANE: half-width in x, half-length in y (lies in XY plane at z=0, normal along +Z)
    - CONVEX_MESH: scale contains mesh scale, auxiliary contains packed mesh ID
    - TRIANGLE: scale contains vector B-A, auxiliary contains vector C-A (relative to vertex A at origin)
    """

    eps = 1.0e-12

    result = wp.vec3(0.0, 0.0, 0.0)

    if geom.shape_type == GeoType.CONVEX_MESH:
        result = _support_map_convex_mesh_exhaustive(geom, direction)

    elif geom.shape_type == GeoTypeEx.TRIANGLE or geom.shape_type == GeoTypeEx.TRIANGLE_PRISM:
        # Triangle vertices: a at origin, b at scale, c at auxiliary
        tri_a = wp.vec3(0.0, 0.0, 0.0)
        tri_b = geom.scale
        tri_c = geom.auxiliary

        # Compute dot products with direction for each vertex
        dot_a = wp.dot(tri_a, direction)
        dot_b = wp.dot(tri_b, direction)
        dot_c = wp.dot(tri_c, direction)

        # Find the vertex with maximum dot product (furthest in the direction)
        if dot_a >= dot_b and dot_a >= dot_c:
            result = tri_a
        elif dot_b >= dot_c:
            result = tri_b
        else:
            result = tri_c

        # TRIANGLE_PRISM: extrude 1 m along -Z to form a solid prism so
        # that GJK/MPR naturally resolves shapes on the back side.
        # The support function is queried in the heightfield's local
        # frame (orientation_a = heightfield rotation), where -Z is
        # always the heightfield's down direction.
        if geom.shape_type == GeoTypeEx.TRIANGLE_PRISM:
            if direction[2] < 0.0:
                result = result + wp.vec3(0.0, 0.0, -TRIANGLE_PRISM_EXTRUSION)
    elif geom.shape_type == GeoType.BOX:
        # Use a relative deadband so near-zero direction components
        # (from solver rotation drift ~1e-7) cannot flip the sign
        # and select a different box vertex.  For face-aligned queries
        # the non-primary components are zero; any vertex on that face
        # is an equally valid support point, so biasing toward +1 is
        # correct and keeps MPR's initial portal construction stable.
        result = _support_map_box(geom, direction)

    elif geom.shape_type == GeoType.SPHERE:
        radius = geom.scale[0]
        dir_len_sq = wp.length_sq(direction)
        if dir_len_sq > eps:
            n = direction * _support_rsqrt_rn(dir_len_sq)
        else:
            n = wp.vec3(1.0, 0.0, 0.0)
        result = n * radius

    elif geom.shape_type == GeoType.CAPSULE:
        radius = geom.scale[0]
        half_height = geom.scale[1]

        # Capsule = segment + sphere (adapted from C# code to Z-axis convention)
        # Sphere part: support in normalized direction
        dir_len_sq = wp.length_sq(direction)
        if dir_len_sq > eps:
            n = direction * _support_rsqrt_rn(dir_len_sq)
        else:
            n = wp.vec3(1.0, 0.0, 0.0)
        result = n * radius

        # Segment endpoints are at (0, 0, +half_height) and (0, 0, -half_height)
        # Use sign of Z-component to pick the correct endpoint
        if direction[2] >= 0.0:
            result = result + wp.vec3(0.0, 0.0, half_height)
        else:
            result = result + wp.vec3(0.0, 0.0, -half_height)

    elif geom.shape_type == GeoType.ELLIPSOID:
        # Ellipsoid support for semi-axes a, b, c in direction d:
        # p* = (a^2 dx, b^2 dy, c^2 dz) / sqrt((a dx)^2 + (b dy)^2 + (c dz)^2)
        a = geom.scale[0]
        b = geom.scale[1]
        c = geom.scale[2]
        dir_len_sq = wp.length_sq(direction)
        if dir_len_sq > eps:
            adx = a * direction[0]
            bdy = b * direction[1]
            cdz = c * direction[2]
            denom_sq = adx * adx + bdy * bdy + cdz * cdz
            if denom_sq > eps:
                inv_denom = _support_rsqrt_rn(denom_sq)
                result = wp.vec3(
                    (a * a) * direction[0] * inv_denom,
                    (b * b) * direction[1] * inv_denom,
                    (c * c) * direction[2] * inv_denom,
                )
            else:
                result = wp.vec3(a, 0.0, 0.0)
        else:
            result = wp.vec3(a, 0.0, 0.0)

    elif geom.shape_type == GeoType.CYLINDER:
        radius = geom.scale[0]
        half_height = geom.scale[1]
        barrel_radius = geom.scale[2]

        dir_xy = wp.vec3(direction[0], direction[1], 0.0)
        dir_xy_len_sq = wp.length_sq(dir_xy)

        if barrel_radius == 0.0:
            # Resolve lateral directions independently of the query magnitude.
            if dir_xy_len_sq > eps * wp.length_sq(direction):
                n_xy = dir_xy * _support_rsqrt_rn(dir_xy_len_sq)
                lateral_point = wp.vec3(n_xy[0] * radius, n_xy[1] * radius, 0.0)
            else:
                lateral_point = wp.vec3(radius, 0.0, 0.0)

            if direction[2] > 0.0:
                result = wp.vec3(lateral_point[0], lateral_point[1], half_height)
            elif direction[2] < 0.0:
                result = wp.vec3(lateral_point[0], lateral_point[1], -half_height)
            else:
                result = lateral_point
        else:
            if dir_xy_len_sq > eps:
                dir_xy_len = wp.sqrt(dir_xy_len_sq)
                n_xy = dir_xy / dir_xy_len
            else:
                dir_xy_len = 0.0
                n_xy = wp.vec3(1.0, 0.0, 0.0)

            direction_len = wp.sqrt(dir_xy_len_sq + direction[2] * direction[2])
            support_z = 0.0
            if direction_len > eps:
                support_z = wp.clamp(barrel_radius * direction[2] / direction_len, -half_height, half_height)

            barrel_radius_sq = barrel_radius * barrel_radius
            half_height_sq = half_height * half_height
            support_z_sq = support_z * support_z
            end_offset = wp.sqrt(barrel_radius_sq - half_height_sq)
            support_offset = wp.sqrt(wp.max(barrel_radius_sq - support_z_sq, 0.0))
            offset_sum = support_offset + end_offset
            support_radius = radius
            if offset_sum > eps:
                support_radius += (half_height_sq - support_z_sq) / offset_sum
            result = wp.vec3(n_xy[0] * support_radius, n_xy[1] * support_radius, support_z)

    elif geom.shape_type == GeoType.CONE:
        radius = geom.scale[0]
        half_height = geom.scale[1]

        # Cone support: apex at +Z, base disk at z=-half_height.
        # Using slope k = radius / (2*half_height), the optimal support is:
        #   apex if dz >= k * ||d_xy||, otherwise base rim in d_xy direction.
        apex = wp.vec3(0.0, 0.0, half_height)
        dir_xy = wp.vec3(direction[0], direction[1], 0.0)
        dir_xy_len = wp.length(dir_xy)
        k = radius / (2.0 * half_height) if half_height > eps else 0.0

        if dir_xy_len <= eps:
            # Purely vertical direction
            if direction[2] >= 0.0:
                result = apex
            else:
                result = wp.vec3(radius, 0.0, -half_height)
        else:
            if direction[2] >= k * dir_xy_len:
                result = apex
            else:
                n_xy = dir_xy / dir_xy_len
                result = wp.vec3(n_xy[0] * radius, n_xy[1] * radius, -half_height)

    elif geom.shape_type == GeoType.PLANE:
        # Finite plane support: rectangular plane in XY, extents in scale[0] (half-width X) and scale[1] (half-length Y)
        # The plane lies at z=0 with normal along +Z
        half_width = geom.scale[0]
        half_length = geom.scale[1]

        # Clamp the direction to the plane boundaries
        sx = 1.0 if direction[0] >= 0.0 else -1.0
        sy = 1.0 if direction[1] >= 0.0 else -1.0

        # The support point is at the corner in the XY plane (z=0)
        result = wp.vec3(sx * half_width, sy * half_length, 0.0)

    else:
        # Unhandled type: return origin
        result = wp.vec3(0.0, 0.0, 0.0)

    return result


@wp.func
def support_map_lean(geom: GenericShapeData, direction: wp.vec3, data_provider: Any) -> wp.vec3:
    """
    Lean support function for common shape types only: CONVEX_MESH, BOX, SPHERE.

    This is a specialized version of support_map with reduced code size to improve
    GPU instruction cache utilization. It omits support for CAPSULE, ELLIPSOID,
    CYLINDER, CONE, PLANE, and TRIANGLE shapes.
    """
    result = wp.vec3(0.0, 0.0, 0.0)

    if geom.shape_type == GeoType.CONVEX_MESH:
        result = _support_map_convex_mesh_exhaustive(geom, direction)

    elif geom.shape_type == GeoType.BOX:
        result = _support_map_box(geom, direction)

    elif geom.shape_type == GeoType.SPHERE:
        radius = geom.scale[0]
        dir_len_sq = wp.length_sq(direction)
        if dir_len_sq > 1.0e-12:
            n = direction * _support_rsqrt_rn(dir_len_sq)
        else:
            n = wp.vec3(1.0, 0.0, 0.0)
        result = n * radius

    return result


@wp.func
def support_map_accelerated(geom: GenericShapeData, direction: wp.vec3, data_provider: Any) -> wp.vec3:
    """Support mapping with directional acceleration for eligible convex meshes."""
    if geom.shape_type == GeoType.CONVEX_MESH:
        return _support_map_convex_mesh(geom, direction, data_provider)
    return support_map(geom, direction, data_provider)


@wp.func
def support_map_lean_accelerated(geom: GenericShapeData, direction: wp.vec3, data_provider: Any) -> wp.vec3:
    """Lean support mapping with directional acceleration for eligible convex meshes."""
    if geom.shape_type == GeoType.CONVEX_MESH:
        return _support_map_convex_mesh(geom, direction, data_provider)
    return support_map_lean(geom, direction, data_provider)


_BUILTIN_SUPPORT_FUNCTIONS = (support_map, support_map_accelerated, support_map_lean, support_map_lean_accelerated)


def create_warp_cooperative_support(support_func: Any):
    """Create a variant of a support function whose hull scans can be shared by a whole warp.

    With ``data_provider.scan_lanes`` of 32, convex meshes are queried by all
    lanes of the warp together (see :func:`_support_map_convex_mesh_warp`), so
    every lane must call it with the same arguments, as a kernel that solves
    one query per warp does. It returns the serial query's vertex. Otherwise,
    and for other shapes, it is ``support_func``.
    """

    # Long hull scans run out of line, so each of the many inlined call sites stays small.
    # Accelerated walks are short, and a call would cost more than the walk.
    @wp.func(inline=False)
    def serial_convex_mesh_support(geom: GenericShapeData, direction: wp.vec3, data_provider: Any) -> wp.vec3:
        return support_func(geom, direction, data_provider)

    if support_func in (support_map_accelerated, support_map_lean_accelerated):
        # The same support for other shapes, without inlining the hull walk they never take.
        other_support = support_map_lean if support_func is support_map_lean_accelerated else support_map

        @wp.func
        def warp_cooperative_support(geom: GenericShapeData, direction: wp.vec3, data_provider: Any) -> wp.vec3:
            if geom.shape_type == GeoType.CONVEX_MESH:
                if data_provider.scan_lanes > 1:
                    return _support_map_convex_mesh_warp(geom, direction, data_provider)
                return serial_convex_mesh_support(geom, direction, data_provider)
            return other_support(geom, direction, data_provider)

    else:

        @wp.func
        def warp_cooperative_support(geom: GenericShapeData, direction: wp.vec3, data_provider: Any) -> wp.vec3:
            if geom.shape_type == GeoType.CONVEX_MESH:
                if data_provider.scan_lanes > 1:
                    return _support_map_convex_mesh_exhaustive_warp(geom, direction)
                return serial_convex_mesh_support(geom, direction, data_provider)
            return support_func(geom, direction, data_provider)

    warp_cooperative_support.fuses_builtin_box_support = support_func in _BUILTIN_SUPPORT_FUNCTIONS
    return warp_cooperative_support


def create_shape_support_function(support_func: Any, center_ties: bool = False):
    """Create a support function with built-in shape policies."""
    fuse_builtin_box_support = support_func in _BUILTIN_SUPPORT_FUNCTIONS or getattr(
        support_func, "fuses_builtin_box_support", False
    )

    if center_ties:

        @wp.func
        def shape_support(geom: Any, direction: wp.vec3, data_provider: Any) -> wp.vec3:
            result = wp.vec3(0.0, 0.0, 0.0)
            if wp.static(fuse_builtin_box_support):
                if geom.shape_type == GeoType.BOX:
                    abs_direction = wp.vec3(wp.abs(direction[0]), wp.abs(direction[1]), wp.abs(direction[2]))
                    result = _support_map_box(geom, direction)
                    contribution = wp.cw_mul(abs_direction, geom.scale)
                    threshold = _CENTERED_BOX_SUPPORT_TIE_EPSILON * (
                        contribution[0] + contribution[1] + contribution[2]
                    )
                    if contribution[0] <= threshold:
                        result[0] = 0.0
                    if contribution[1] <= threshold:
                        result[1] = 0.0
                    if contribution[2] <= threshold:
                        result[2] = 0.0
                else:
                    result = support_func(geom, direction, data_provider)
            else:
                result = support_func(geom, direction, data_provider)
                if geom.shape_type == GeoType.BOX:
                    contribution = wp.cw_mul(wp.abs(direction), geom.scale)
                    threshold = _CENTERED_BOX_SUPPORT_TIE_EPSILON * (
                        contribution[0] + contribution[1] + contribution[2]
                    )
                    if contribution[0] <= threshold:
                        result[0] = 0.0
                    if contribution[1] <= threshold:
                        result[1] = 0.0
                    if contribution[2] <= threshold:
                        result[2] = 0.0
            return result

    else:

        @wp.func
        def shape_support(geom: Any, direction: wp.vec3, data_provider: Any) -> wp.vec3:
            result = wp.vec3(0.0, 0.0, 0.0)
            if wp.static(fuse_builtin_box_support):
                if geom.shape_type == GeoType.BOX:
                    result = _support_map_box(geom, direction)
                else:
                    result = support_func(geom, direction, data_provider)
            else:
                result = support_func(geom, direction, data_provider)
            return result

    return shape_support


def create_triangle_prism_penetration_refiner(support_func: Any):
    """Create physical-surface refinement for triangle-prism collision proxies.

    MPR operates on closed convex proxies, but a proxy may contain artificial
    faces that are needed only to give it volume. The returned function maps a
    triangle-prism result back to its physical face.

    Args:
        support_func: Support function for individual shapes.

    Returns:
        A function that refines MPR witness points, normal, and penetration.
    """

    shape_support = create_shape_support_function(support_func, center_ties=True)

    @wp.func
    def refine_penetration(
        geom_a: Any,
        geom_b: Any,
        orientation_b: wp.quat,
        position_b: wp.vec3,
        extend: float,
        data_provider: Any,
        point_a: wp.vec3,
        point_b: wp.vec3,
        normal: wp.vec3,
        penetration: float,
    ) -> tuple[wp.vec3, wp.vec3, wp.vec3, float]:
        if geom_a.shape_type == int(GeoTypeEx.TRIANGLE_PRISM):
            surface_normal = wp.cross(geom_a.scale, geom_a.auxiliary)
            normal_length_sq = wp.length_sq(surface_normal)
            if normal_length_sq >= 1.0e-24:
                surface_normal /= wp.sqrt(normal_length_sq)
                if surface_normal[2] < 0.0:
                    surface_normal = -surface_normal

                surface_point_a = shape_support(geom_a, surface_normal, data_provider)
                direction_b = wp.quat_rotate_inv(orientation_b, -surface_normal)
                surface_point_b = shape_support(geom_b, direction_b, data_provider)
                surface_point_b = wp.quat_rotate(orientation_b, surface_point_b) + position_b
                if extend != 0.0:
                    offset = surface_normal * extend * 0.5
                    surface_point_a += offset
                    surface_point_b -= offset
                surface_penetration = wp.dot(surface_point_a - surface_point_b, surface_normal)

                # A finite triangle must not use a support point beyond its
                # footprint. A neighboring heightfield triangle may own that
                # point, while at the outer boundary there may be no surface.
                projected_b = surface_point_b - wp.dot(surface_point_b, surface_normal) * surface_normal
                closest_b = closest_point_on_triangle(
                    projected_b,
                    wp.vec3(0.0),
                    geom_a.scale,
                    geom_a.auxiliary,
                )
                support_on_face = wp.length_sq(projected_b - closest_b) < 1.0e-10

                if not support_on_face:
                    # A neighboring cell owns the deepest point, so measure this cell's overlap
                    # at MPR's own witness instead.  The face normal still applies -- the
                    # surface is what shape B is resting on -- but the depth is only what this
                    # triangle actually carries.
                    surface_point_b = point_b
                    surface_penetration = wp.dot(surface_point_a - point_b, surface_normal)
                normal = surface_normal
                penetration = surface_penetration
                point_b = surface_point_b
                point_a = point_b + penetration * normal

        return point_a, point_b, normal, penetration

    return refine_penetration


TRIANGLE_PRISM_PROXY_FACE_TOLERANCE = wp.constant(1.0e-5)
"""Distance [m] below a prism's triangle plane from which a witness point counts as on an extruded face."""


@wp.func
def triangle_prism_witness_on_proxy_face(geom_a: Any, point_a: wp.vec3) -> bool:
    """Whether a separated-pair witness on shape A lies on a triangle prism's extruded side or bottom face.

    Those faces only give a heightfield cell volume. Inside the terrain they are shared with the
    neighboring cells, so a shape whose closest point to this prism lies on one is inside a neighboring
    prism, which reports the contact against its physical face. Left in, the extruded wall pushes the
    shape sideways once it sinks below the surface.

    Args:
        geom_a: Shape A data; anything but a triangle prism returns False.
        point_a: GJK witness point on shape A, in shape A's frame.
    """
    if geom_a.shape_type != int(GeoTypeEx.TRIANGLE_PRISM):
        return False
    surface_normal = wp.cross(geom_a.scale, geom_a.auxiliary)
    normal_length_sq = wp.length_sq(surface_normal)
    if normal_length_sq < 1.0e-24:
        return False
    surface_normal /= wp.sqrt(normal_length_sq)
    if surface_normal[2] < 0.0:
        surface_normal = -surface_normal
    return wp.dot(point_a, surface_normal) < -TRIANGLE_PRISM_PROXY_FACE_TOLERANCE


@wp.func
def _shape_center(geom: Any) -> wp.vec3:
    """Return a local interior-point approximation for a supported shape."""
    if geom.shape_type == int(GeoType.CONVEX_MESH):
        mesh = wp.mesh_get(unpack_mesh_ptr(geom.auxiliary))
        scale = geom.scale
        first = wp.cw_mul(mesh.points[0], scale)
        lower = first
        upper = first
        for i in range(1, mesh.points.shape[0]):
            point = wp.cw_mul(mesh.points[i], scale)
            lower = wp.min(lower, point)
            upper = wp.max(upper, point)
        return 0.5 * (lower + upper)
    return wp.vec3(0.0)


@wp.func
def _adjust_minkowski_center(geom_a: Any, center_b_world: wp.vec3, center_b_to_a: wp.vec3) -> wp.vec3:
    """Adjust the Minkowski center for shapes that need a local contact seed."""
    if geom_a.shape_type != int(GeoTypeEx.TRIANGLE) and geom_a.shape_type != int(GeoTypeEx.TRIANGLE_PRISM):
        return center_b_to_a

    tri_a = wp.vec3(0.0)
    tri_b = geom_a.scale
    tri_c = geom_a.auxiliary
    face_normal = wp.cross(tri_b - tri_a, tri_c - tri_a)
    face_normal_length_sq = wp.length_sq(face_normal)
    projection = closest_point_on_triangle(center_b_world, tri_a, tri_b, tri_c)
    if face_normal_length_sq < 1.0e-20:
        return projection - center_b_world

    face_normal_unit = face_normal / wp.sqrt(face_normal_length_sq)
    signed_plane_distance = wp.dot(center_b_world - tri_a, face_normal_unit)
    plane_projection = center_b_world - signed_plane_distance * face_normal_unit
    inside_face = (
        wp.dot(wp.cross(tri_b - tri_a, plane_projection - tri_a), face_normal) >= 0.0
        and wp.dot(wp.cross(tri_c - tri_b, plane_projection - tri_b), face_normal) >= 0.0
        and wp.dot(wp.cross(tri_a - tri_c, plane_projection - tri_c), face_normal) >= 0.0
    )
    if inside_face:
        projection = plane_projection
        center_b_to_a = -signed_plane_distance * face_normal_unit
    else:
        center_b_to_a = projection - center_b_world

    to_centroid = (tri_a + tri_b + tri_c) / 3.0 - projection
    to_centroid -= wp.dot(to_centroid, face_normal_unit) * face_normal_unit
    distance_to_centroid = wp.length(to_centroid)
    if distance_to_centroid > 1.0e-12:
        nudge_distance = 0.01 * wp.min(distance_to_centroid, wp.abs(signed_plane_distance))
        center_b_to_a += to_centroid * (nudge_distance / distance_to_centroid)

    if geom_a.shape_type == int(GeoTypeEx.TRIANGLE_PRISM):
        # MPR reports the face its ray from this seed to the origin exits through, so a seed on
        # the boundary of shape A decides nothing.  A triangle has no interior and has to be
        # seeded on its face, but a prism does, and seeding a prism on its top face makes that
        # ray reverse the moment shape B's center crosses the face: from then on the portal
        # settles on the extruded bottom and reports a metre of penetration pointing into the
        # terrain.  Sink the seed to mid-extrusion instead.  The offset is along the extrusion
        # axis and shorter than the extrusion, so the seed stays inside the prism for any
        # triangle, however steep.
        center_b_to_a -= wp.vec3(0.0, 0.0, 0.5 * TRIANGLE_PRISM_EXTRUSION)
    return center_b_to_a


@wp.func
def _minkowski_center_fallback(geom_a: Any, center_b_world: wp.vec3) -> wp.vec3:
    """Return a nonzero triangle seed when the Minkowski centers coincide."""
    if geom_a.shape_type != int(GeoTypeEx.TRIANGLE) and geom_a.shape_type != int(GeoTypeEx.TRIANGLE_PRISM):
        return wp.vec3(0.0)

    tri_a = wp.vec3(0.0)
    tri_b = geom_a.scale
    tri_c = geom_a.auxiliary
    face_normal = wp.cross(tri_b - tri_a, tri_c - tri_a)
    face_normal_length_sq = wp.length_sq(face_normal)
    if face_normal_length_sq < 1.0e-20:
        return wp.vec3(0.0)

    face_normal /= wp.sqrt(face_normal_length_sq)
    projection = closest_point_on_triangle(center_b_world, tri_a, tri_b, tri_c)
    to_centroid = (tri_a + tri_b + tri_c) / 3.0 - projection
    to_centroid -= wp.dot(to_centroid, face_normal) * face_normal
    to_centroid_length_sq = wp.length_sq(to_centroid)

    fallback_direction = -face_normal
    if wp.dot(center_b_world - projection, face_normal) < 0.0:
        fallback_direction = face_normal
    if to_centroid_length_sq > 1.0e-20:
        fallback_direction += 0.01 * to_centroid / wp.sqrt(to_centroid_length_sq)
    return wp.normalize(fallback_direction) * 1.0e-5


@wp.struct
class MinkowskiCenter:
    """Store a Minkowski interior point and optional coincident-center fallback."""

    B: wp.vec3
    BtoA: wp.vec3


def create_shape_center_function(use_precomputed_center: bool = False):
    """Create the common Minkowski-center function used by MPR and GJK.

    The returned function supplies the initial interior point of the
    Minkowski difference. Most primitives use their local origin. Uncached
    convex meshes use the center of their scaled AABB, while cached callers
    use ``geom.center`` and must provide a valid interior-point approximation.

    Triangle-like shape A needs a partner-relative seed. Its center is moved
    to the point on the physical triangle nearest shape B's center and nudged
    toward the triangle centroid. This avoids portals collapsing onto one
    vertex when a large, thin triangle is paired with a much smaller shape.

    Args:
        use_precomputed_center: Use the center stored in each geometry instead
            of computing convex-mesh AABB centers.

    Returns:
        A shape-center function with a ``fallback`` attribute for the
        coincident-center case.
    """

    @wp.func
    def shape_center(
        geom_a: Any,
        geom_b: Any,
        orientation_b: wp.quat,
        position_b: wp.vec3,
        data_provider: Any,
    ) -> MinkowskiCenter:
        """Compute an interior point of the Minkowski difference.

        Args:
            geom_a: Shape A geometry data.
            geom_b: Shape B geometry data.
            orientation_b: Shape B orientation relative to shape A.
            position_b: Shape B position relative to shape A.
            data_provider: Support-map data provider.

        Returns:
            Centers in the relative frame. ``B`` is shape B's center and
            ``BtoA`` points from it to the selected center on shape A.
        """
        center = MinkowskiCenter()
        if wp.static(use_precomputed_center):
            center_a = geom_a.center
            center_b_local = geom_b.center
        else:
            center_a = _shape_center(geom_a)
            center_b_local = _shape_center(geom_b)

        center.B = position_b + wp.quat_rotate(orientation_b, center_b_local)
        center.BtoA = _adjust_minkowski_center(geom_a, center.B, center_a - center.B)
        return center

    shape_center.fallback = _minkowski_center_fallback
    return shape_center


@wp.func
def extract_shape_data(
    shape_idx: int,
    shape_transform: wp.array[wp.transform],
    shape_types: wp.array[int],
    shape_data: wp.array[wp.vec4],  # scale (xyz), margin_offset (w) or other data
    shape_source: wp.array[wp.handle],
):
    """
    Extract shape data from the narrow phase API arrays.

    Args:
        shape_idx: Index of the shape
        shape_transform: World space transforms (already computed)
        shape_types: Shape types
        shape_data: Shape data (vec4 - scale xyz, margin_offset w)
        shape_source: Per-shape geometry source IDs from ``Model.shape_source_ptr``

    Returns:
        tuple: (position, orientation, shape_data, scale, margin_offset)
    """
    # Get shape's world transform (already in world space)
    X_ws = shape_transform[shape_idx]

    position = wp.transform_get_translation(X_ws)
    orientation = wp.transform_get_rotation(X_ws)

    # Extract scale and margin offset from shape_data.
    # shape_data stores scale in xyz and margin offset in w.
    data = shape_data[shape_idx]
    scale = wp.vec3(data[0], data[1], data[2])
    margin_offset = data[3]

    # Create generic shape data
    result = GenericShapeData()
    result.shape_type = shape_types[shape_idx]
    result.scale = scale
    result.auxiliary = wp.vec3(0.0, 0.0, 0.0)
    result.center = wp.vec3(0.0, 0.0, 0.0)
    result.shape_index = shape_idx

    # For CONVEX_MESH, pack the mesh ID into auxiliary
    if shape_types[shape_idx] == GeoType.CONVEX_MESH:
        result.auxiliary = pack_mesh_ptr(shape_source[shape_idx])

    return position, orientation, result, scale, margin_offset


@wp.func
def closest_point_on_triangle(
    p: wp.vec3,
    tri_a: wp.vec3,
    tri_b: wp.vec3,
    tri_c: wp.vec3,
) -> wp.vec3:
    """
    Closest point on a triangle to a query point.

    Uses Voronoi-region tests with barycentric coordinates to handle
    vertex, edge, and face regions without branching on degenerate normals.

    Args:
        p: Query point
        tri_a: Triangle vertex A
        tri_b: Triangle vertex B
        tri_c: Triangle vertex C

    Returns:
        The closest point on the triangle to *p*.
    """
    ab = tri_b - tri_a
    ac = tri_c - tri_a

    # Guard degenerate triangles: if the triangle has near-zero area, fall
    # back to the closest point on the longest non-degenerate edge (or the
    # nearest vertex when fully collapsed).
    ab_sq = wp.dot(ab, ab)
    ac_sq = wp.dot(ac, ac)
    EPS2 = 1.0e-20
    triangle_normal = wp.cross(ab, ac)
    if wp.dot(triangle_normal, triangle_normal) < EPS2:
        bc = tri_c - tri_b
        bc_sq = wp.dot(bc, bc)
        if ab_sq >= ac_sq and ab_sq >= bc_sq:
            if ab_sq < EPS2:
                return tri_a
            t = wp.clamp(wp.dot(p - tri_a, ab) / ab_sq, 0.0, 1.0)
            return tri_a + t * ab
        elif ac_sq >= bc_sq:
            t = wp.clamp(wp.dot(p - tri_a, ac) / ac_sq, 0.0, 1.0)
            return tri_a + t * ac
        else:
            t = wp.clamp(wp.dot(p - tri_b, bc) / bc_sq, 0.0, 1.0)
            return tri_b + t * bc

    ap = p - tri_a

    d1 = wp.dot(ab, ap)
    d2 = wp.dot(ac, ap)
    if d1 <= 0.0 and d2 <= 0.0:
        return tri_a

    bp = p - tri_b
    d3 = wp.dot(ab, bp)
    d4 = wp.dot(ac, bp)
    if d3 >= 0.0 and d4 <= d3:
        return tri_b

    cp = p - tri_c
    d5 = wp.dot(ab, cp)
    d6 = wp.dot(ac, cp)
    if d6 >= 0.0 and d5 <= d6:
        return tri_c

    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        v = d1 / (d1 - d3)
        return tri_a + v * ab

    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        w = d2 / (d2 - d6)
        return tri_a + w * ac

    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        return tri_b + w * (tri_c - tri_b)

    denom = 1.0 / (va + vb + vc)
    v = vb * denom
    w = vc * denom
    return tri_a + v * ab + w * ac
