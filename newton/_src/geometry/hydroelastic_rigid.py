# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Rigid-surface support for hydroelastic contact against compliant shapes."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import warp as wp

from .contact_reduction import get_slot
from .contact_reduction_global import GlobalContactReducerData, make_contact_key
from .contact_reduction_hydroelastic import export_hydroelastic_contact_to_buffer
from .flags import ShapeFlags
from .hashtable import hashtable_find_or_insert
from .sdf_texture import TextureSDFData, texture_sample_sdf_grad
from .types import GeoType

if TYPE_CHECKING:
    from ..sim.model import Model

RIGID_FACE_COS_MIN = math.cos(5.0 * math.pi / 8.0)
"""Cosine at or below which a rigid face does not press on a compliant shape.

A rigid face with outward normal ``n`` meets the compliant field's inward
direction ``g`` at ``c = n . g``; faces with ``c <= RIGID_FACE_COS_MIN`` (the
5*pi/8 cut-off of Drake's rigid-versus-compliant hydroelastic contact) get zero
weight and all others full weight, see :func:`face_weight`, which the force
stage and the tactile readout both call.
"""

_RIGID_FACE_AREA_FACTOR = 4.0
"""Face reserve of a rigid-compliant pair, in multiples of the compliant shape's largest face.

At ``rigid_buffer_fraction = 1`` a pair reserves room for this many times the
largest face area of the compliant shape's scaled local bounding box, divided by
the sample spacing squared (and at most the rigid mesh's sample count). A flat
press uses at most about one such area; the factor leaves room for contact on
several sides of the compliant shape and for oversampled sliver triangles.
"""

_MAX_SAMPLE_LAUNCH_BLOCKS = 4096
"""Upper bound on resident work blocks per sample launch; larger buffers are grid-strided."""


def _max_rigid_samples() -> int:
    """Most surface samples, padding included, over all sampled rigid meshes of a model.

    Sample indices are face fingerprints, which deterministic contact reduction
    keeps below ``_MAX_FACE_FINGERPRINT`` (``2**21``); the same limit applies in
    every mode, which also bounds construction memory.
    """
    # Imported here: sdf_hydroelastic imports this module.
    from .sdf_hydroelastic import _MAX_FACE_FINGERPRINT  # noqa: PLC0415

    return int(_MAX_FACE_FINGERPRINT)


def _triangle_components(tris: np.ndarray) -> np.ndarray:
    """Label the edge-connected components of a closed triangle mesh.

    Args:
        tris: Welded triangle vertex indices, shape ``(M, 3)``, every undirected
            edge used by exactly two triangles.

    Returns:
        Component label per triangle, shape ``(M,)``, consecutive from 0.
    """
    count = len(tris)
    edges = np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1)
    owner = np.tile(np.arange(count, dtype=np.int64), 3)
    order = np.lexsort((edges[:, 1], edges[:, 0]))
    # Closed: sorted edges come in equal pairs, one per adjacent triangle pair.
    a, b = owner[order[0::2]], owner[order[1::2]]
    parent = np.arange(count, dtype=np.int64)
    while True:
        root_a, root_b = parent[a], parent[b]
        if np.array_equal(root_a, root_b):
            break
        low = np.minimum(root_a, root_b)
        np.minimum.at(parent, root_a, low)
        np.minimum.at(parent, root_b, low)
        while True:
            compressed = parent[parent]
            if np.array_equal(compressed, parent):
                break
            parent = compressed
    return np.unique(parent, return_inverse=True)[1].reshape(-1)


def validate_rigid_mesh(vertices: np.ndarray, indices: np.ndarray, label: str) -> None:
    """Check that a mesh is a closed surface whose every component is wound outward.

    Vertices at the same position (for example duplicated per face) are welded
    before edges are compared, on a grid of ``1e-6`` of the mesh's largest
    extent; a component about that small can be merged with its neighbour and
    then misclassified. Each edge-connected component must enclose a
    positive signed volume, so an inward-wound component is rejected even next
    to a larger outward one; a hollow solid, whose inner shell is wound inward
    around a cavity, is therefore rejected too. Components that intersect or
    lie inside one another are not detected.

    Args:
        vertices: Vertex positions, shape ``(N, 3)``.
        indices: Triangle vertex indices, flat or shape ``(M, 3)``.
        label: Shape label used in error messages.

    Raises:
        ValueError: If any edge is not shared by exactly two triangles, or a
            component's signed volume is not positive (open mesh, inward-wound
            component, or hollow solid).
    """
    verts = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    tris = np.asarray(indices, dtype=np.int64).reshape(-1, 3)
    if len(tris) == 0:
        raise ValueError(f"Rigid hydroelastic mesh '{label}' has no triangles.")

    extent = float(np.max(np.ptp(verts, axis=0))) if len(verts) else 0.0
    step = max(extent, 1.0e-30) * 1.0e-6
    _, weld = np.unique(np.round(verts / step).astype(np.int64), axis=0, return_inverse=True)
    welded = np.asarray(weld).reshape(-1)[tris]

    edges = np.concatenate([welded[:, [0, 1]], welded[:, [1, 2]], welded[:, [2, 0]]])
    # A closed, consistently wound surface uses each directed edge once and its reverse once.
    _, counts = np.unique(edges, axis=0, return_counts=True)
    undirected = np.sort(edges, axis=1)
    _, ucounts = np.unique(undirected, axis=0, return_counts=True)
    if np.any(ucounts != 2) or np.any(counts != 1):
        raise ValueError(
            f"Rigid hydroelastic mesh '{label}' must be closed: every edge must be shared by exactly two triangles."
        )

    p0, p1, p2 = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    # Volumes are taken about the mesh centre to limit cancellation far from the origin.
    centre = 0.5 * (verts.min(axis=0) + verts.max(axis=0))
    p0, p1, p2 = p0 - centre, p1 - centre, p2 - centre
    tri_volume = np.einsum("ij,ij->i", p0, np.cross(p1, p2)) / 6.0
    component = _triangle_components(welded)
    volumes = np.bincount(component, weights=tri_volume)
    bad = np.flatnonzero(~(volumes > 0.0))
    if len(bad):
        worst = int(bad[np.argmin(volumes[bad])])
        raise ValueError(
            f"Rigid hydroelastic mesh '{label}' must be wound outward: {len(bad)} of its {len(volumes)} connected "
            f"components have a signed volume that is not positive (component {worst}, "
            f"{int(np.count_nonzero(component == worst))} triangles, volume {volumes[worst]:.6g}). "
            "Hollow solids, with an inner shell wound inward around a cavity, are not supported."
        )


def check_rigid_scale(scale: Sequence[float], label: str) -> None:
    """Check that a rigid hydroelastic shape's scale is usable.

    Negative components are allowed: when their product is negative the scale
    mirrors the mesh, and outward normals stay outward (see
    :func:`build_rigid_surface_samples`).

    Args:
        scale: Per-axis shape scale.
        label: Shape label used in error messages.

    Raises:
        ValueError: If a component is zero or not finite, which would collapse
            the closed surface.
    """
    # Checked in float32, the precision the scale is stored in.
    with np.errstate(over="ignore", under="ignore"):
        values = np.asarray(scale, dtype=np.float64).reshape(-1).astype(np.float32)
    if values.shape != (3,) or not np.all(np.isfinite(values)) or np.any(values == 0.0):
        raise ValueError(
            f"Rigid hydroelastic shape '{label}' needs three finite, non-zero scale components, "
            f"got {tuple(float(v) for v in values)}."
        )


@dataclass
class RigidSurfaceSamples:
    """Area-weighted surface samples of a rigid mesh, grouped into blocks.

    Attributes:
        points: Sample positions in shape-local space with scale applied, shape ``(N, 3)``.
        normals: Unit outward normals, shape ``(N, 3)``.
        areas: Sample areas, shape ``(N,)``; zero for padding samples.
        block_lower: Lower corner of each block's bounds over its non-padding samples, shape ``(B, 3)``.
        block_upper: Upper corner, shape ``(B, 3)``.
    """

    points: np.ndarray
    normals: np.ndarray
    areas: np.ndarray
    block_lower: np.ndarray
    block_upper: np.ndarray

    BLOCK: ClassVar[int] = 128
    """Samples per block; ``N == B * BLOCK``."""


def _morton_codes(points: np.ndarray, bits: int = 10) -> np.ndarray:
    """Return 3D Morton codes of ``points`` on a ``2**bits`` grid over their bounding box."""
    lo = points.min(axis=0)
    extent = max(float(np.max(points.max(axis=0) - lo)), 1.0e-30)
    cells = np.minimum(((points - lo) / extent * (1 << bits)).astype(np.int64), (1 << bits) - 1)
    code = np.zeros(len(points), dtype=np.int64)
    for bit in range(bits):
        for axis in range(3):
            code |= ((cells[:, axis] >> bit) & 1) << (3 * bit + axis)
    return code


def _subdivided_triangles(
    vertices: np.ndarray, indices: np.ndarray, scale: np.ndarray, spacing: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Scaled non-degenerate triangles and their subdivision counts, see :func:`build_rigid_surface_samples`.

    Returns:
        ``(p0, edge_a, edge_b, cross, cross_norm, k)`` per kept triangle.
    """
    if not spacing > 0.0:
        raise ValueError("spacing must be positive.")
    check_rigid_scale(scale, "mesh")
    verts = np.asarray(vertices, dtype=np.float64).reshape(-1, 3) * scale
    tris = np.asarray(indices, dtype=np.int64).reshape(-1, 3)
    p0, p1, p2 = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    edge_a, edge_b = p1 - p0, p2 - p0
    cross = np.cross(edge_a, edge_b)
    cross_norm = np.linalg.norm(cross, axis=1)
    keep = cross_norm > 0.0
    if not np.any(keep):
        raise ValueError("Mesh has no triangles with non-zero area.")
    p0, edge_a, edge_b = p0[keep], edge_a[keep], edge_b[keep]
    cross, cross_norm = cross[keep], cross_norm[keep]
    longest = np.maximum(
        np.maximum(np.linalg.norm(edge_a, axis=1), np.linalg.norm(edge_b, axis=1)),
        np.linalg.norm(edge_a - edge_b, axis=1),
    )
    k = np.maximum(1.0, np.maximum(np.ceil(np.sqrt(0.5 * cross_norm) / spacing), np.ceil(longest / (2.0 * spacing))))
    return p0, edge_a, edge_b, cross, cross_norm, k


def rigid_sample_count(vertices: np.ndarray, indices: np.ndarray, scale: Sequence[float], spacing: float) -> int:
    """Number of samples, padding included, :func:`build_rigid_surface_samples` would produce.

    Computed from the triangles alone, without sampling. It is at least the
    surface area divided by ``spacing**2``.
    """
    *_, k = _subdivided_triangles(vertices, indices, np.asarray(scale, dtype=np.float64).reshape(3), spacing)
    with np.errstate(over="ignore"):
        # Far above any sample limit; keeps the count an integer for tiny spacings.
        count = min(float(np.sum(k * k)), 1.0e18)
    block = RigidSurfaceSamples.BLOCK
    return int(math.ceil(count / block)) * block


def build_rigid_surface_samples(
    vertices: np.ndarray, indices: np.ndarray, scale: Sequence[float], spacing: float
) -> RigidSurfaceSamples:
    """Sample a triangle mesh surface with the centroid rule on a uniform subdivision.

    Each triangle is split into ``k * k`` equal sub-triangles with
    ``k = max(1, ceil(sqrt(area) / spacing), ceil(longest_edge / (2 * spacing)))``,
    about one sample per ``spacing**2`` of surface while keeping sliver triangles
    sampled along their length; every sub-triangle contributes its centroid and
    its area. Zero-area triangles are skipped. Samples are
    ordered along a Morton curve and padded with zero-area samples to a
    multiple of :attr:`RigidSurfaceSamples.BLOCK`.

    Normals are those of the scaled surface (the inverse transpose of the
    scale applied to the unscaled normals), outward for an outward-wound mesh
    also when the scale mirrors it.

    Args:
        vertices: Vertex positions, shape ``(V, 3)``.
        indices: Triangle vertex indices, flat or shape ``(M, 3)``.
        scale: Per-axis shape scale applied to the vertices; components must
            be finite and non-zero.
        spacing: Target sample spacing in scaled units.

    Returns:
        The samples and per-block bounds.
    """
    scale = np.asarray(scale, dtype=np.float64).reshape(3)
    p0, edge_a, edge_b, cross, cross_norm, k_per_tri = _subdivided_triangles(vertices, indices, scale, spacing)
    # The cross product of the scaled edges is the inverse-transpose-transformed normal up to a
    # positive factor and the sign of det(scale): a mirroring scale reverses the winding, so the
    # sign is flipped back to keep normals outward. Areas and sample positions do not depend on it.
    mirror = -1.0 if float(np.prod(scale)) < 0.0 else 1.0
    tri_normals = cross * (mirror / cross_norm)[:, None]
    tri_areas = 0.5 * cross_norm

    point_chunks = []
    normal_chunks = []
    area_chunks = []
    k_per_tri = k_per_tri.astype(np.int64)
    for k_value in np.unique(k_per_tri):
        sel = np.nonzero(k_per_tri == k_value)[0]
        k = int(k_value)
        # Barycentric offsets (in units of 1/k) of the "up" and "down" sub-triangle centroids.
        ii, jj = np.meshgrid(np.arange(k), np.arange(k), indexing="ij")
        up = ii + jj <= k - 1
        down = ii + jj < k - 1
        offsets = np.concatenate(
            [
                np.stack([ii[up] + 1.0 / 3.0, jj[up] + 1.0 / 3.0], axis=1),
                np.stack([ii[down] + 2.0 / 3.0, jj[down] + 2.0 / 3.0], axis=1),
            ]
        )
        pts = (
            p0[sel][:, None, :]
            + edge_a[sel][:, None, :] * (offsets[None, :, 0:1] / k)
            + edge_b[sel][:, None, :] * (offsets[None, :, 1:2] / k)
        )
        point_chunks.append(pts.reshape(-1, 3))
        normal_chunks.append(np.repeat(tri_normals[sel], len(offsets), axis=0))
        area_chunks.append(np.repeat(tri_areas[sel] / (k * k), len(offsets)))

    points = np.concatenate(point_chunks)
    normals = np.concatenate(normal_chunks)
    areas = np.concatenate(area_chunks)

    order = np.argsort(_morton_codes(points), kind="stable")
    points, normals, areas = points[order], normals[order], areas[order]

    count = len(points)
    block = RigidSurfaceSamples.BLOCK
    padded = -(-count // block) * block
    pad = padded - count
    if pad:
        # Padding repeats the last sample's position and normal (finite, inside its block) with zero area.
        points = np.concatenate([points, np.repeat(points[-1:], pad, axis=0)])
        normals = np.concatenate([normals, np.repeat(normals[-1:], pad, axis=0)])
        areas = np.concatenate([areas, np.zeros(pad)])

    num_blocks = padded // block
    blocked = points.reshape(num_blocks, block, 3)
    # Padding duplicates a real sample of the final block, so unmasked bounds are still tight.
    return RigidSurfaceSamples(
        points=points.astype(np.float32),
        normals=normals.astype(np.float32),
        areas=areas.astype(np.float32),
        block_lower=blocked.min(axis=1).astype(np.float32),
        block_upper=blocked.max(axis=1).astype(np.float32),
    )


# =============================================================================
# Rigid force stage
# =============================================================================


@wp.func
def face_weight(normal: wp.vec3, grad: wp.vec3) -> float:
    """Weight of a rigid face pressing on a compliant shape: the face rule.

    ``normal`` is the rigid face's unit outward normal and ``grad`` the gradient
    of the compliant shape's distance field, both in the same frame. With the
    face cosine ``c = dot(normal, -grad / |grad|)``, the weight is 1 when
    ``c > RIGID_FACE_COS_MIN`` and 0 otherwise, so faces pointing away from the
    compliant shape do not push it. A gradient shorter than ``1e-6`` gives 0.
    The force stage and :class:`~newton.sensors.SensorTactile` both call this
    function, so they accept the same faces.
    """
    grad_len = wp.length(grad)
    if grad_len <= 1.0e-6:
        return 0.0
    if -wp.dot(normal, grad) / grad_len > wp.static(RIGID_FACE_COS_MIN):
        return 1.0
    return 0.0


@wp.kernel(enable_backward=False)
def _rigid_collect_blocks_kernel(
    rigid_pairs: wp.array[wp.vec2i],
    rigid_pair_count: wp.array[wp.int32],
    shape_sdf_data: wp.array[TextureSDFData],
    shape_transform: wp.array[wp.transform],
    shape_transform_inverse: wp.array[wp.transform],
    shape_margin: wp.array[wp.float32],
    shape_bvh: wp.array[wp.uint64],
    shape_block_offset: wp.array[wp.int32],
    # outputs
    block_items: wp.array[wp.vec2i],
    block_item_count: wp.array[wp.int32],
):
    """Append ``(pair, block)`` work items for rigid sample blocks inside the compliant SDF box."""
    tid = wp.tid()
    if tid >= wp.min(rigid_pair_count[0], rigid_pairs.shape[0]):
        return
    pair = rigid_pairs[tid]
    rigid = pair[0]
    compliant = pair[1]
    bvh = shape_bvh[rigid]
    if bvh == wp.uint64(0):
        return
    sdf = shape_sdf_data[compliant]
    # Margins inflate both surfaces, so samples up to their sum outside the box can still touch.
    pad = wp.max(shape_margin[compliant] + shape_margin[rigid], 0.0)
    half = 0.5 * (sdf.sdf_box_upper - sdf.sdf_box_lower) + wp.vec3(pad)
    X_c_to_r = wp.transform_multiply(shape_transform_inverse[rigid], shape_transform[compliant])
    center = wp.transform_point(X_c_to_r, 0.5 * (sdf.sdf_box_lower + sdf.sdf_box_upper))
    rot = wp.quat_to_matrix(wp.transform_get_rotation(X_c_to_r))
    extent = wp.vec3(
        wp.abs(rot[0, 0]) * half[0] + wp.abs(rot[0, 1]) * half[1] + wp.abs(rot[0, 2]) * half[2],
        wp.abs(rot[1, 0]) * half[0] + wp.abs(rot[1, 1]) * half[1] + wp.abs(rot[1, 2]) * half[2],
        wp.abs(rot[2, 0]) * half[0] + wp.abs(rot[2, 1]) * half[1] + wp.abs(rot[2, 2]) * half[2],
    )
    offset = shape_block_offset[rigid]
    query = wp.bvh_query_aabb(bvh, center - extent, center + extent)
    block = int(0)
    while wp.bvh_query_next(query, block):
        idx = wp.atomic_add(block_item_count, 0, 1)
        # A wrapped counter is negative.
        if idx >= 0 and idx < block_items.shape[0]:
            block_items[idx] = wp.vec2i(tid, offset + block)


def _create_rigid_sample_kernel(pressure_func: Any, accumulate_aggregates: bool, sample_wrench: bool):
    """Create the kernel that turns penetrating rigid samples into hydroelastic faces.

    Args:
        pressure_func: Pressure law of the compliant shape, as in
            :attr:`~newton.geometry.HydroelasticSDF.Config.pressure_func`.
        accumulate_aggregates: Whether to accumulate the per-normal-bin
            aggregates here, as the marching-cubes kernel does when reduction is
            not deterministic.
        sample_wrench: Whether to sum each pair's quadrature wrench into a
            diagnostic array.
    """
    block = RigidSurfaceSamples.BLOCK

    @wp.kernel(enable_backward=False, module="unique")
    def rigid_sample_kernel(
        num_launch_blocks: int,
        block_items: wp.array[wp.vec2i],
        block_item_count: wp.array[wp.int32],
        rigid_pairs: wp.array[wp.vec2i],
        sample_points: wp.array[wp.vec3],
        sample_normals: wp.array[wp.vec3],
        sample_areas: wp.array[wp.float32],
        shape_sdf_data: wp.array[TextureSDFData],
        shape_transform: wp.array[wp.transform],
        shape_transform_inverse: wp.array[wp.transform],
        shape_margin: wp.array[wp.float32],
        pressure_data: Any,
        shape_face_quota: wp.array[wp.int32],
        pair_face_count: wp.array[wp.int32],
        face_overflow: wp.array[wp.int32],
        reducer_data: GlobalContactReducerData,
        out_sample_wrench: wp.array2d[wp.float32],
    ):
        tid = wp.tid()
        lane = tid % wp.static(block)
        num_items = wp.min(block_item_count[0], block_items.shape[0])
        for item_idx in range(tid // wp.static(block), num_items, num_launch_blocks):
            item = block_items[item_idx]
            sample = item[1] * wp.static(block) + lane
            area = sample_areas[sample]
            if area <= 0.0:
                continue
            pair_idx = item[0]
            pair = rigid_pairs[pair_idx]
            rigid = pair[0]
            compliant = pair[1]

            # Work in the compliant shape's frame, where the reducer stores faces.
            X_r_to_c = wp.transform_multiply(shape_transform_inverse[compliant], shape_transform[rigid])
            position = wp.transform_point(X_r_to_c, sample_points[sample])
            normal = wp.transform_vector(X_r_to_c, sample_normals[sample])
            phi, grad = texture_sample_sdf_grad(shape_sdf_data[compliant], position)
            separation = phi - shape_margin[compliant] - shape_margin[rigid]
            if not (separation < 0.0):
                continue
            weight = face_weight(normal, grad)
            if weight <= 0.0:
                continue
            force_area = weight * area
            pressure = wp.max(wp.static(pressure_func)(separation, compliant, pressure_data), 0.0)

            # The rigid outward normal points from shape_a (rigid) into shape_b (compliant),
            # so the exported contact pushes the compliant shape out of the rigid one.
            if wp.static(accumulate_aggregates):
                key = make_contact_key(rigid, compliant, get_slot(normal))
                entry_idx = hashtable_find_or_insert(key, reducer_data.ht_keys, reducer_data.ht_active_slots)
                if entry_idx >= 0:
                    force_weight = force_area * pressure
                    wp.atomic_add(reducer_data.agg_force, entry_idx, force_weight * normal)
                    wp.atomic_add(reducer_data.weighted_pos_sum, entry_idx, force_weight * position)
                    wp.atomic_add(reducer_data.weight_sum, entry_idx, force_weight)
                    wp.atomic_add(reducer_data.agg_depth_volume, entry_idx, (force_area * (-separation)) * normal)
                else:
                    wp.atomic_add(reducer_data.ht_insert_failures, 0, 1)

            # Each pair slot writes at most its own reserve, so one pair cannot use up another's.
            slot = wp.atomic_add(pair_face_count, pair_idx, 1)
            if slot < wp.min(shape_face_quota[rigid], shape_face_quota[compliant]):
                export_hydroelastic_contact_to_buffer(
                    rigid, compliant, position, normal, separation, force_area, pressure, sample, reducer_data
                )
            else:
                wp.atomic_add(face_overflow, 0, 1)

            if wp.static(sample_wrench):
                X_c = shape_transform[compliant]
                force = wp.transform_vector(X_c, normal) * (force_area * pressure)
                torque = wp.cross(wp.transform_point(X_c, position), force)
                for k in range(3):
                    wp.atomic_add(out_sample_wrench, pair_idx, k, force[k])
                    wp.atomic_add(out_sample_wrench, pair_idx, k + 3, torque[k])

    return rigid_sample_kernel


@wp.kernel(enable_backward=False)
def _verify_rigid_stage_kernel(
    rigid_pair_count: wp.array[wp.int32],
    rigid_pair_capacity: int,
    block_item_count: wp.array[wp.int32],
    block_capacity: int,
    face_overflow: wp.array[wp.int32],
    deterministic: int,
):
    """Report rigid-stage buffer overflows, in the style of ``verify_collision_step``."""
    has_overflow = False
    if rigid_pair_count[0] > rigid_pair_capacity:
        wp.printf(
            "  [hydroelastic] rigid pair buffer overflow: %d > %d.\n",
            rigid_pair_count[0],
            rigid_pair_capacity,
        )
        has_overflow = True
    if block_item_count[0] > block_capacity or block_item_count[0] < 0:
        wp.printf(
            "  [hydroelastic] rigid block work buffer overflow: %d > %d. Increase rigid_buffer_fraction.\n",
            block_item_count[0],
            block_capacity,
        )
        has_overflow = True
    if face_overflow[0] > 0:
        if deterministic != 0:
            wp.printf(
                "  [hydroelastic] rigid face reserve overflow: %d faces dropped, their force is lost. "
                "Increase rigid_buffer_fraction.\n",
                face_overflow[0],
            )
        else:
            wp.printf(
                "  [hydroelastic] rigid face reserve overflow: %d faces dropped. Increase rigid_buffer_fraction.\n",
                face_overflow[0],
            )
        has_overflow = True
    if has_overflow:
        wp.printf("Warning: Hydroelastic rigid-compliant buffers overflowed; some contacts may be dropped.\n")


def rigid_block_capacity(max_block_items: int, rigid_buffer_fraction: float) -> int:
    """Number of ``(pair, block)`` work items budgeted for at most ``max_block_items`` requested ones.

    Fractions above 1 add nothing: ``max_block_items`` is already a bound.
    """
    return max(1, math.ceil(min(float(rigid_buffer_fraction), 1.0) * max_block_items))


@dataclass
class RigidShapeSampling:
    """Surface samples of the sampled :attr:`~newton.ShapeFlags.HYDROELASTIC_RIGID` shapes of a model.

    Attributes:
        spacing: Sample spacing [m] used for every rigid mesh.
        meshes: Samples of each unique ``(mesh, scale)``.
        shape_mesh: Index into :attr:`meshes` per shape, ``-1`` for shapes that were not sampled.
        shape_face_area: Largest face area [m²] of each shape's scaled local bounding box,
            which sizes the face reserve of its pairs when it is the compliant shape.
    """

    spacing: float
    meshes: list[RigidSurfaceSamples]
    shape_mesh: np.ndarray
    shape_face_area: np.ndarray

    def shape_counts(self) -> tuple[np.ndarray, np.ndarray]:
        """Blocks and non-padding samples per shape, zero for shapes that are not rigid."""
        blocks = np.array([len(m.block_lower) for m in self.meshes] + [0], dtype=np.int64)
        samples = np.array([int(np.count_nonzero(m.areas > 0.0)) for m in self.meshes] + [0], dtype=np.int64)
        # Index -1 (not rigid) picks the trailing zero.
        return blocks[self.shape_mesh], samples[self.shape_mesh]

    def face_quotas(self, rigid_buffer_fraction: float, scale: float = 1.0) -> np.ndarray:
        """Per-shape face quota; a pair ``(rigid, compliant)`` may buffer the smaller of its two shapes' quotas.

        A sampled rigid shape's quota is its mesh's sample count. Any other
        shape's quota is ``ceil(4 * rigid_buffer_fraction * A / spacing**2)``
        with ``A`` its :attr:`shape_face_area`, capped at the sample limit and
        at least 1. Both are multiplied by ``scale`` and rounded down; a
        ``scale`` below 1 shrinks the reserves to fit a clamped face buffer.
        """
        limit = float(_max_rigid_samples())
        _, samples = self.shape_counts()
        fraction = min(float(rigid_buffer_fraction), limit)
        estimate = _RIGID_FACE_AREA_FACTOR * fraction * self.shape_face_area / (self.spacing * self.spacing)
        compliant = np.maximum(np.minimum(np.ceil(estimate), limit), 1.0)
        quota = np.where(self.shape_mesh >= 0, samples.astype(np.float64), compliant)
        if scale < 1.0:
            quota = np.floor(quota * float(scale))
        return quota.astype(np.int64)

    def pair_face_reserves(self, rigid_pairs: np.ndarray, rigid_buffer_fraction: float, scale: float = 1.0):
        """Face reserve of each candidate pair, the smaller of its shapes' :meth:`face_quotas`."""
        pairs = np.asarray(rigid_pairs, dtype=np.int64).reshape(-1, 2)
        quota = self.face_quotas(rigid_buffer_fraction, scale)
        return np.minimum(quota[pairs[:, 0]], quota[pairs[:, 1]])

    def buffer_sizes(self, rigid_pairs: np.ndarray, rigid_buffer_fraction: float) -> tuple[int, int, int]:
        """Work-item bound, work-item capacity and face capacity for the candidate ``rigid_pairs``.

        The culling pass emits at most one item per block of a routed pair's rigid
        mesh, so summing over the candidate pairs bounds the work items, as long
        as the narrow phase routes only those pairs, each at most once per step.
        The face capacity is the sum of the pairs' :meth:`pair_face_reserves`.
        """
        pairs = np.asarray(rigid_pairs, dtype=np.int64).reshape(-1, 2)
        blocks, _ = self.shape_counts()
        # A pair's compliant shape contributes zero, whatever the order of the pair.
        max_block_items = int(blocks[pairs].sum())
        face_capacity = int(self.pair_face_reserves(pairs, rigid_buffer_fraction).sum())
        return max_block_items, rigid_block_capacity(max_block_items, rigid_buffer_fraction), face_capacity


def sample_rigid_shapes(model: Model, spacing: float | None, shapes: np.ndarray | None = None) -> RigidShapeSampling:
    """Sample :attr:`~newton.ShapeFlags.HYDROELASTIC_RIGID` meshes of ``model`` once per unique mesh and scale.

    Every sampled mesh is validated again with :func:`validate_rigid_mesh`,
    since the flag may have been set on the model's or builder's shape flags
    after :meth:`~newton.ModelBuilder.add_shape`. The sample count of every
    unique mesh is computed from its triangles first; nothing is sampled if the
    total exceeds the face fingerprint limit, ``2**21``.

    Args:
        model: Finalized model.
        spacing: Sample spacing [m]; ``None`` uses the smallest SDF voxel size
            among compliant hydroelastic shapes.
        shapes: Shapes to sample, typically those of candidate rigid-compliant
            pairs; shapes that are not rigid are ignored. ``None`` samples every
            rigid shape.

    Raises:
        ValueError: If a sampled shape is no longer a mesh, its mesh is not
            closed and outward-wound, its scale has a zero or non-finite
            component, or the samples would exceed ``2**21``.
    """
    flags = model.shape_flags.numpy()
    is_hydro = (flags & int(ShapeFlags.HYDROELASTIC)) != 0
    is_rigid = is_hydro & ((flags & int(ShapeFlags.HYDROELASTIC_RIGID)) != 0)
    selected = is_rigid.copy()
    if shapes is not None:
        selected[:] = False
        selected[np.asarray(shapes, dtype=np.int64).reshape(-1)] = True
        selected &= is_rigid
    if spacing is None:
        sdf_index = model._shape_sdf_index.numpy()
        sdf_table = model._texture_sdf_data.numpy()
        compliant = np.nonzero(is_hydro & ~is_rigid & (sdf_index >= 0))[0]
        sizes = [float(np.min(sdf_table[int(sdf_index[i])]["voxel_size"])) for i in compliant]
        sizes = [v for v in sizes if v > 0.0]
        if not sizes:
            raise ValueError("rigid_sample_spacing is None but no compliant hydroelastic shape has an SDF")
        spacing = min(sizes)
    spacing = float(spacing)

    shape_scale = model.shape_scale.numpy()
    shape_type = model.shape_type.numpy()
    labels = getattr(model, "shape_label", None)
    unique: dict[tuple[int, tuple[float, float, float]], int] = {}
    validated: set[int] = set()
    sources = []
    shape_mesh = np.full(model.shape_count, -1, dtype=np.int64)
    for shape in np.nonzero(selected)[0]:
        # Checks repeated from add_shape(), since flags, type and scale can be edited afterwards.
        label = labels[shape] if labels is not None and shape < len(labels) and labels[shape] else f"shape_{shape}"
        if int(shape_type[shape]) != int(GeoType.MESH):
            # For example, approximate_meshes() replaced the mesh while the flag stayed set.
            raise ValueError(
                f"Shape '{label}' has HYDROELASTIC_RIGID but its type is {GeoType(int(shape_type[shape])).name}; "
                "rigid hydroelastic shapes must stay triangle meshes."
            )
        mesh = model.shape_source[shape]
        if mesh is None:
            raise ValueError(f"Shape '{label}' has HYDROELASTIC_RIGID but no mesh source.")
        if id(mesh) not in validated:
            validate_rigid_mesh(mesh.vertices, mesh.indices, label)
            validated.add(id(mesh))
        scale = tuple(float(v) for v in shape_scale[shape])
        check_rigid_scale(scale, label)
        key = (id(mesh), scale)
        if key not in unique:
            unique[key] = len(sources)
            sources.append((mesh, scale))
        shape_mesh[shape] = unique[key]

    limit = _max_rigid_samples()
    counts = [rigid_sample_count(mesh.vertices, mesh.indices, scale, spacing) for mesh, scale in sources]
    total = sum(counts)
    if total > limit:
        largest = int(np.argmax(counts))
        advice = "Increase HydroelasticSDF.Config.rigid_sample_spacing"
        if total < 1.0e17:  # the count saturates above this, so no spacing can be derived from it
            advice = f"Set HydroelasticSDF.Config.rigid_sample_spacing to about {spacing * math.sqrt(total / limit):.3g} m or more"
        raise ValueError(
            f"Rigid hydroelastic meshes in contact with compliant shapes would need {total} surface samples at "
            f"rigid_sample_spacing={spacing:.6g} m (the largest unique mesh {counts[largest]}), more than the "
            f"limit of {limit}. {advice}; by default it is the smallest compliant SDF voxel size."
        )
    meshes = [build_rigid_surface_samples(mesh.vertices, mesh.indices, scale, spacing) for mesh, scale in sources]

    # Largest face of each shape's scaled local bounds, which sizes the face reserve.
    aabb_lower = getattr(model, "shape_collision_aabb_lower", None)
    aabb_upper = getattr(model, "shape_collision_aabb_upper", None)
    if aabb_lower is not None and aabb_upper is not None:
        size = np.sort(np.abs(aabb_upper.numpy() - aabb_lower.numpy()).astype(np.float64), axis=1)
        face_area = size[:, 1] * size[:, 2]
    else:
        face_area = np.zeros(model.shape_count)
    face_area = np.where(np.isfinite(face_area), face_area, 0.0)
    return RigidShapeSampling(spacing=spacing, meshes=meshes, shape_mesh=shape_mesh, shape_face_area=face_area)


class RigidHydroelasticStage:
    """Contact stage for pairs of one rigid mesh and one compliant hydroelastic shape.

    .. experimental::

        Rigid-versus-compliant hydroelastic contact may change without a
        formal deprecation cycle.

    The rigid mesh has no pressure field. Its surface is sampled once (per unique
    mesh and scale); each step, samples that lie inside the compliant shape's
    SDF become hydroelastic faces with the compliant shape's pressure, the rigid
    face normal, and its area if :func:`face_weight` accepts the face. Faces are written
    to the same hydroelastic contact-reduction buffer as marching-cubes faces,
    as pair ``(rigid, compliant)`` in the compliant shape's frame, so the
    existing reduction and export turn them into ordinary contacts.

    The work buffer of ``(pair, block)`` items holds, for
    ``rigid_buffer_fraction >= 1``, every sample block of every candidate pair's
    rigid mesh, the most the culling pass can request, so it cannot overflow
    while the pipeline's candidate pair list and shape flags are unchanged
    after construction. Below 1 it is shared by all pairs.

    Faces are written before marching cubes, into the cleared reducer buffer,
    and each routed pair slot writes at most its own face reserve
    (:meth:`RigidShapeSampling.pair_face_reserves`, counted per slot). The
    reserves of the candidate pairs sum to :attr:`face_capacity`, which the
    reducer buffer includes, so a pair that exceeds its reserve drops only its
    own faces and leaves the other pairs and the marching-cubes budget intact.

    Args:
        model: Finalized model with at least one
            :attr:`~newton.ShapeFlags.HYDROELASTIC_RIGID` mesh.
        rigid_pairs: Candidate rigid-compliant shape pairs the narrow phase can
            route, shape ``(P, 2)``, in either order; each is routed at most once
            per step. ``P`` is the capacity of the rigid pair buffer.
        config: Hydroelastic configuration; reads ``rigid_sample_spacing`` and
            ``rigid_buffer_fraction``.
        pressure_func: Pressure law of compliant shapes.
        device: Warp device.
        deterministic: Whether reduction accumulates aggregates in deterministic
            mode, in which case this stage only writes faces.
        sampling: Samples of the rigid meshes of ``rigid_pairs``, when already
            built with ``config.rigid_sample_spacing``; built here when ``None``.
        face_scale: Factor in ``(0, 1]`` on every pair's face reserve, below 1
            when the reducer buffer was clamped to the deterministic contact-id
            range.
    """

    def __init__(
        self,
        model: Model,
        rigid_pairs: np.ndarray,
        config: Any,
        pressure_func: Any,
        device: Any,
        *,
        deterministic: bool = False,
        sampling: RigidShapeSampling | None = None,
        face_scale: float = 1.0,
    ) -> None:
        self.device = device
        rigid_pairs = np.asarray(rigid_pairs, dtype=np.int64).reshape(-1, 2)
        self.rigid_pair_capacity = len(rigid_pairs)
        """Capacity of the rigid pair buffer this stage reads."""

        if sampling is None:
            sampling = sample_rigid_shapes(model, config.rigid_sample_spacing, np.unique(rigid_pairs))
        self.sample_spacing = sampling.spacing
        """Surface sample spacing [m] used for every rigid mesh."""

        mesh_block_offset = np.cumsum([0] + [len(m.block_lower) for m in sampling.meshes])
        shape_mesh = sampling.shape_mesh
        self.num_samples = int(mesh_block_offset[-1]) * RigidSurfaceSamples.BLOCK
        """Total number of samples, padding included, over all sampled unique rigid meshes."""
        max_block_items, block_capacity, _ = sampling.buffer_sizes(rigid_pairs, config.rigid_buffer_fraction)
        self.max_block_items = max_block_items
        """Most work items one launch can request: the blocks of each candidate pair's rigid mesh, summed.

        Assumes the narrow phase routes only the candidate pairs, each at most
        once per step, which holds while the pipeline's candidate pair list and
        shape flags are unchanged after construction.
        """
        self.block_capacity = block_capacity
        """Capacity of :attr:`block_items`: :attr:`max_block_items` scaled by ``rigid_buffer_fraction`` up to 1."""
        quota = sampling.face_quotas(config.rigid_buffer_fraction, face_scale)
        self.face_capacity = int(np.minimum(quota[rigid_pairs[:, 0]], quota[rigid_pairs[:, 1]]).sum())
        """Face contacts this stage can write per launch: the face reserves of the candidate pairs, summed.

        A pair's reserve is the smaller of its rigid mesh's sample count and
        ``ceil(4 * rigid_buffer_fraction * A / spacing**2)``, with ``A`` the
        largest face of the compliant shape's scaled local bounding box, both
        times ``face_scale``.
        """
        self._deterministic = bool(deterministic)
        self._pressure_func = pressure_func
        # Private test diagnostic: when assigned an array of shape (rigid_pair_capacity, 6), each
        # launch zeros it and sums, per rigid pair slot, the quadrature force on the compliant shape
        # and its torque about the world origin (fx, fy, fz, tx, ty, tz) [N, N*m] in world frame,
        # before reduction. Left None, no wrench is computed and its kernel is never built.
        self._sample_wrench: wp.array2d[wp.float32] | None = None
        self._sample_wrench_kernel = None

        with wp.ScopedDevice(device):
            self.sample_points = wp.array(np.concatenate([m.points for m in sampling.meshes]), dtype=wp.vec3)
            self.sample_normals = wp.array(np.concatenate([m.normals for m in sampling.meshes]), dtype=wp.vec3)
            self.sample_areas = wp.array(np.concatenate([m.areas for m in sampling.meshes]), dtype=wp.float32)
            self._bvh_bounds = []
            self._bvhs = []
            for m in sampling.meshes:
                lower_wp = wp.array(m.block_lower, dtype=wp.vec3)
                upper_wp = wp.array(m.block_upper, dtype=wp.vec3)
                self._bvh_bounds.append((lower_wp, upper_wp))
                self._bvhs.append(wp.Bvh(lower_wp, upper_wp))
            bvh_ids = np.zeros(model.shape_count, dtype=np.uint64)
            block_offsets = np.zeros(model.shape_count, dtype=np.int32)
            for shape in np.nonzero(shape_mesh >= 0)[0]:
                bvh_ids[shape] = self._bvhs[shape_mesh[shape]].id
                block_offsets[shape] = int(mesh_block_offset[shape_mesh[shape]])
            self.shape_bvh = wp.array(bvh_ids, dtype=wp.uint64)
            self.shape_block_offset = wp.array(block_offsets, dtype=wp.int32)
            self.shape_face_quota = wp.array(quota.astype(np.int32), dtype=wp.int32)
            """Per-shape face quota; a routed pair writes at most the smaller of its two shapes' quotas."""

            self.block_items = wp.zeros(self.block_capacity, dtype=wp.vec2i)
            """Work items ``(rigid pair slot, global block index)``."""
            self.block_item_count = wp.zeros(1, dtype=wp.int32)
            """Work items requested in the last launch; may exceed :attr:`block_capacity`."""
            self.pair_face_count = wp.zeros(max(self.rigid_pair_capacity, 1), dtype=wp.int32)
            """Accepted faces per routed pair slot in the last launch, dropped ones included."""
            self.face_overflow = wp.zeros(1, dtype=wp.int32)
            """Faces dropped in the last launch because their pair's reserve was full."""
            self._empty_wrench = wp.zeros((0, 6), dtype=wp.float32)

        self._shape_margin = model.shape_margin
        self._num_launch_blocks = min(self.block_capacity, _MAX_SAMPLE_LAUNCH_BLOCKS)
        self._sample_kernel = _create_rigid_sample_kernel(pressure_func, not deterministic, False)

    def launch(
        self,
        rigid_pairs: wp.array[wp.vec2i],
        rigid_pair_count: wp.array[wp.int32],
        shape_sdf_data: wp.array[TextureSDFData],
        shape_transform: wp.array[wp.transform],
        shape_transform_inverse: wp.array[wp.transform],
        reducer_data: GlobalContactReducerData,
        pressure_data: Any,
    ) -> None:
        """Write rigid-compliant faces into the reducer buffer.

        Runs after the reducer is cleared and before marching cubes writes its
        faces. All launches have fixed sizes and nothing is read back, so this
        is graph capturable.

        Args:
            rigid_pairs: Routed pairs ``(rigid, compliant)``.
            rigid_pair_count: Number of routed pairs; may exceed the buffer capacity.
            shape_sdf_data: Per-shape texture SDF descriptors.
            shape_transform: Per-shape world transforms.
            shape_transform_inverse: Inverses of ``shape_transform``.
            reducer_data: Reducer buffer to write faces into.
            pressure_data: State for the pressure law.
        """
        self.block_item_count.zero_()
        self.pair_face_count.zero_()
        self.face_overflow.zero_()
        wp.launch(
            _rigid_collect_blocks_kernel,
            dim=self.rigid_pair_capacity,
            inputs=[
                rigid_pairs,
                rigid_pair_count,
                shape_sdf_data,
                shape_transform,
                shape_transform_inverse,
                self._shape_margin,
                self.shape_bvh,
                self.shape_block_offset,
            ],
            outputs=[self.block_items, self.block_item_count],
            device=self.device,
            record_tape=False,
        )
        sample_wrench = self._sample_wrench
        if sample_wrench is not None:
            if (
                sample_wrench.ndim != 2
                or sample_wrench.shape[0] < self.rigid_pair_capacity
                or sample_wrench.shape[1] != 6
            ):
                raise ValueError(
                    f"sample_wrench must have shape ({self.rigid_pair_capacity}, 6), got {sample_wrench.shape}"
                )
            sample_wrench.zero_()
            if self._sample_wrench_kernel is None:
                self._sample_wrench_kernel = _create_rigid_sample_kernel(
                    self._pressure_func, not self._deterministic, True
                )
            kernel = self._sample_wrench_kernel
        else:
            sample_wrench = self._empty_wrench
            kernel = self._sample_kernel
        wp.launch(
            kernel,
            dim=self._num_launch_blocks * RigidSurfaceSamples.BLOCK,
            inputs=[
                self._num_launch_blocks,
                self.block_items,
                self.block_item_count,
                rigid_pairs,
                self.sample_points,
                self.sample_normals,
                self.sample_areas,
                shape_sdf_data,
                shape_transform,
                shape_transform_inverse,
                self._shape_margin,
                pressure_data,
                self.shape_face_quota,
                self.pair_face_count,
                self.face_overflow,
                reducer_data,
                sample_wrench,
            ],
            block_dim=RigidSurfaceSamples.BLOCK,
            device=self.device,
            record_tape=False,
        )
        wp.launch(
            _verify_rigid_stage_kernel,
            dim=1,
            inputs=[
                rigid_pair_count,
                self.rigid_pair_capacity,
                self.block_item_count,
                self.block_capacity,
                self.face_overflow,
                int(self._deterministic),
            ],
            device=self.device,
            record_tape=False,
        )
