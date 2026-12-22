# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import contextlib
import math
import warnings
from functools import lru_cache, wraps
from typing import Any

import warp as wp

from ..core.types import MAXVAL, Devicelike
from ..exceptions import NewtonWarning
from ..geometry.collision_convex import (
    ConvexQueryResult,
    create_write_convex_query_result,
    gjk_separation_cutoff,
)
from ..geometry.collision_core import (
    MINKOWSKI_CORE_RADIUS,
    check_infinite_plane_bsphere_overlap,
    compute_bounding_sphere_from_aabb,
    compute_tight_aabb_from_support,
    convert_infinite_plane_to_cube,
    convex_mesh_interior_point,
    create_compute_gjk_mpr_contacts,
    create_find_contacts,
    get_triangle_shape_from_mesh,
    mesh_vs_convex_midphase,
    mesh_vs_convex_midphase_thread,
    post_process_axial_on_discrete_contact,
    post_process_minkowski_only,
)
from ..geometry.collision_primitive import (
    _collide_capsule_cylinder_barrel,
    _collide_plane_capsule_contacts,
    collide_capsule_capsule,
    collide_plane_box,
    collide_plane_cylinder,
    collide_plane_ellipsoid,
    collide_plane_sphere,
    collide_sphere_box,
    collide_sphere_capsule,
    collide_sphere_cylinder,
    collide_sphere_sphere,
)
from ..geometry.contact_data import (
    CONTACT_SORT_CONVEX_SUB_KEY_BITS,
    CONTACT_SORT_DEFAULT_SHAPE_INDEX_BITS,
    CONTACT_SORT_SUB_KEY_BITS,
    SHAPE_PAIR_HFIELD_BIT,
    ContactData,
    contact_passes_gap_check,
    contact_passes_speculative_gap_check,
    contact_separation,
    contact_sort_key_layout,
    make_contact_sort_key_with_bits,
    mesh_search_envelope,
    prepare_speculative_contact,
)
from ..geometry.contact_reduction_global import (
    EXPORT_REDUCED_CONTACTS_THREAD_BUDGET_MULTIPLIER,
    HASHTABLE_WARN_LOAD_PERCENT,
    GlobalContactReducer,
    GlobalContactReducerData,
    GroupReductionConfig,
    create_export_group_contacts_kernel,
    create_export_marked_contacts_kernel,
    create_export_reduced_contacts_kernel,
    create_mesh_triangle_contacts_to_reducer_kernel,
    finish_group_frame_kernel,
    reduce_buffered_contacts_kernel,
    reduce_buffered_contacts_speculative_kernel,
    register_group_contacts_kernel,
    stage_contact_in_reducer,
    write_contact_to_reducer,
)
from ..geometry.contact_sort import ContactSorter
from ..geometry.flags import MeshProperties, ShapeFlags
from ..geometry.heightfield_recovery import (
    HeightfieldRecovery,
    create_heightfield_recovery,
    create_heightfield_recovery_prepare,
)
from ..geometry.mpr import create_solve_mpr, create_support_map_function
from ..geometry.sdf_contact import (
    MESH_SDF_BLOCK_DIM,
    MESH_SDF_CLUSTER_MIN_EDGES,
    MESH_SDF_CUDA_BLOCK_DIM,
    MESH_SDF_CUDA_BLOCK_MAX_EDGES,
    MESH_SDF_WAVE_CHUNK_EDGES,
    MeshSdfWaveData,
    _mesh_bounds_overlap,
    _mesh_sweep_may_contact,
    compute_block_counts_from_weights,
    compute_mesh_mesh_block_offsets_scan,
    create_mesh_sdf_wave_contact_kernel,
    create_mesh_sdf_wave_cull_kernel,
    create_mesh_sdf_wave_search_kernel,
    create_narrow_phase_process_mesh_mesh_contacts_kernel,
    mesh_edge_cluster_bounds,
    mesh_pair_for_block,
    mesh_sdf_wave_advance,
    mesh_sdf_wave_chunk_counts,
    mesh_sdf_wave_start,
    scan_block_counts,
)
from ..geometry.sdf_hydroelastic import HydroelasticSDF
from ..geometry.sdf_planar_recovery import (
    MeshRecoveryData,
    empty_mesh_recovery,
    get_compute_planar_recovery_contacts,
)
from ..geometry.sdf_texture import TextureSDFData
from ..geometry.simplex_solver import GJK_CUTOFF_TOLERANCE, coordinate_scale, create_solve_closest_distance
from ..geometry.support_function import (
    AcceleratedSupportMapDataProvider,
    CooperativeAcceleratedSupportMapDataProvider,
    CooperativeSupportMapDataProvider,
    GenericShapeData,
    SupportMapDataProvider,
    _warp_ballot,
    _warp_lane,
    _warp_shuffle,
    create_triangle_prism_penetration_refiner,
    create_warp_cooperative_support,
    extract_shape_data,
    support_map,
    support_map_accelerated,
    support_map_lean,
    support_map_lean_accelerated,
    triangle_smooth_edges,
)
from ..geometry.types import GeoType
from ..geometry.utils import WARP_DETERMINISM_OFF, _scan_scratch_size, resolve_deterministic_mode
from ..utils.deprecation import external_stacklevel
from ..utils.heightfield import (
    HeightfieldData,
    get_triangle_shape_from_heightfield,
    heightfield_vs_convex_midphase,
)
from .penetration import create_solve_box_penetration

# Collision kernels follow the ``deterministic`` argument of the collision pipeline, not Warp's deterministic
# option, which rejects some of them.
wp.set_module_options(WARP_DETERMINISM_OFF)

_SPARSE_GJK_PAIR_CAPACITY_THRESHOLD = 1_000_000
_DENSE_GJK_PAIR_COUNT_THRESHOLD = 1_024
# The planar-recovery prepass runs at low occupancy (241 registers per thread),
# so it needs many threads per SM to hide its memory latency.
_PLANAR_RECOVERY_THREADS_PER_SM = 256
# Keeps the fixed cost of a mesh-SDF wave (~60 us of tail and launches) near 5%.
_MESH_SDF_WAVE_EDGES_PER_SM = 40960
_MESH_SDF_WAVE_CULL_WARPS_PER_SM = 64
_MESH_SDF_WAVE_SEARCH_THREADS_PER_SM = 2048
_MESH_SDF_WAVE_MAX_CAPACITY = 2**30


@wp.func
def _reserve_compacted_slot(predicate: int, work_count: wp.array[int]) -> int:
    """Reserve one compacted output slot for a selected work item."""
    if predicate == 0:
        return -1
    return wp.atomic_add(work_count, 0, 1)


@wp.func
def _append_work_index_compacted(
    predicate: bool,
    value: int,
    work_items: wp.array[int],
    work_count: wp.array[int],
    reverse: bool = False,
):
    """Append to the front queue, or the back queue using counter one."""
    index = int(-1)
    if predicate:
        index = wp.atomic_add(work_count, int(reverse), 1)
    if index >= 0 and index < work_items.shape[0]:
        if reverse:
            index = work_items.shape[0] - 1 - index
        work_items[index] = value


@wp.func
def _append_pair_compacted(
    predicate: bool,
    value: wp.vec2i,
    work_items: wp.array[wp.vec2i],
    work_count: wp.array[int],
) -> bool:
    """Append one selected pair to a compacted queue; return True on buffer overflow."""
    index = _reserve_compacted_slot(int(predicate), work_count)
    if index >= 0 and index < work_items.shape[0]:
        work_items[index] = value
        return False
    return predicate and index >= work_items.shape[0]


@wp.func
def _record_shape_pair_failure(
    shape_a: int,
    shape_b: int,
    shape_world: wp.array[int],
    world_count: int,
    overflow_flag: wp.uint32,
    failure_flags: wp.array[wp.uint32],
):
    """Latch ``overflow_flag`` into the world slot(s) of a dropped shape pair."""
    if not failure_flags or overflow_flag == wp.uint32(0):
        return
    world_a = shape_world[shape_a]
    world_b = shape_world[shape_b]
    if world_a >= 0 and world_b >= 0:
        wp.atomic_or(failure_flags, world_a, overflow_flag)
        if world_b != world_a:
            wp.atomic_or(failure_flags, world_b, overflow_flag)
    elif world_a >= 0:
        wp.atomic_or(failure_flags, world_a, overflow_flag)
    elif world_b >= 0:
        wp.atomic_or(failure_flags, world_b, overflow_flag)
    else:
        wp.atomic_or(failure_flags, world_count, overflow_flag)


@wp.func
def _mesh_can_use_geometric_culling(
    shape: int, scale: wp.vec3, shape_sdf_index: wp.array[wp.int32], shape_mesh_properties: wp.array[wp.int32]
) -> bool:
    """Check for a closed, unit-scale mesh that uses BVH distances."""
    # The default property buffer can be shorter than the shape table.
    return (
        shape < shape_mesh_properties.shape[0]
        and shape_sdf_index[shape] < 0
        and (shape_mesh_properties[shape] & MeshProperties.WATERTIGHT) != 0
        and wp.min(scale) == 1.0
        and wp.max(scale) == 1.0
    )


@wp.struct
class ContactWriterData:
    contact_max: int
    shape_index_bits: int
    sub_key_bits: int
    contact_count: wp.array[int]
    contact_pair: wp.array[wp.vec2i]
    contact_position: wp.array[wp.vec3]
    contact_normal: wp.array[wp.vec3]
    contact_penetration: wp.array[float]
    contact_tangent: wp.array[wp.vec3]
    contact_sort_key: wp.array[wp.int64]
    shape_gap: wp.array[float]
    shape_transform: wp.array[wp.transform]
    shape_linear_velocity: wp.array[wp.vec3]
    shape_angular_velocity: wp.array[wp.vec3]
    collision_update_dt: float
    max_speculative_extension: float


@wp.struct
class ConvexPairQueryData:
    """Prepared shape-pair data shared by split MPR, GJK, and manifold passes."""

    shape_a: int
    shape_b: int
    type_a: int
    type_b: int
    geom_a: GenericShapeData
    geom_b: GenericShapeData
    position_a: wp.vec3
    position_b: wp.vec3
    orientation_a: wp.quat
    orientation_b: wp.quat
    relative_position_b: wp.vec3
    relative_orientation_b: wp.quat
    radius_eff_a: float
    radius_eff_b: float
    margin_a: float
    margin_b: float
    rigid_gap: float
    contact_threshold: float
    enlarge: float


@wp.func
def _penetration_bounds_half(
    shape: int,
    shape_type: int,
    shape_data: wp.array[wp.vec4],
    lower: wp.array[wp.vec3],
    upper: wp.array[wp.vec3],
    center: wp.vec3,
) -> wp.vec3:
    """Use current primitive dimensions and cached hull bounds for penetration checks."""
    data = shape_data[shape]
    scale = wp.vec3(data[0], data[1], data[2])
    half = wp.vec3(0.0)
    if shape_type == GeoType.BOX or shape_type == GeoType.ELLIPSOID:
        half = scale
    elif shape_type == GeoType.SPHERE:
        half = wp.vec3(scale[0])
    elif shape_type == GeoType.CAPSULE:
        half = wp.vec3(scale[0], scale[0], scale[0] + scale[1])
    elif shape_type == GeoType.CYLINDER or shape_type == GeoType.CONE:
        radius = scale[0]
        if shape_type == GeoType.CYLINDER and scale[2] > 0.0 and scale[2] >= scale[1]:
            radius += scale[1] * scale[1] / (scale[2] + wp.sqrt(scale[2] * scale[2] - scale[1] * scale[1]))
        half = wp.vec3(radius, radius, scale[1])
    elif shape_type == GeoType.CONVEX_MESH and lower.shape[0] > 0:
        # The enclosing box is centred on ``center`` (a hull interior point), which
        # need not be the AABB centre; extend the half-extents so the box still
        # encloses the hull. When ``center`` is the AABB centre this reduces to the
        # AABB half-width.
        half = wp.max(wp.abs(upper[shape] - center), wp.abs(lower[shape] - center))
    return half


# Threads per mesh-convex midphase query when there are many queries.
_MIDPHASE_NARROW_TILE_SIZE = wp.constant(32)

# Threads that share one pair in the warp-cooperative convex kernels.
_WARP_PAIR_BLOCK_DIM = 32


@wp.func
def _warp_sized_hull(shape: int, shape_types: wp.array[int], shape_source: wp.array[wp.handle]) -> bool:
    """Return whether a shape is a convex mesh with at least one vertex per warp lane.

    Only such hulls gain from sharing their support queries across a warp.
    """
    if shape_types[shape] != GeoType.CONVEX_MESH:
        return False
    source = shape_source[shape]
    if not source:
        return False
    return wp.mesh_get(source).points.shape[0] >= wp.static(_WARP_PAIR_BLOCK_DIM)


@wp.func
def _warp_shared_pair(
    shape_a: int, shape_b: int, shape_types: wp.array[int], shape_source: wp.array[wp.handle]
) -> bool:
    """Return whether the warp-per-pair kernel solves a pair, sharing its hull queries.

    A pair with a warp-sized hull (see :func:`_warp_sized_hull`) can take
    hundreds of support queries. A plane pair needs few, so it stays with one
    thread, like a pair without such a hull.
    """
    if shape_types[shape_a] == GeoType.PLANE or shape_types[shape_b] == GeoType.PLANE:
        return False
    return _warp_sized_hull(shape_a, shape_types, shape_source) or _warp_sized_hull(shape_b, shape_types, shape_source)


# Overlap-refinement warps launched per SM: as many as fit at the 255
# registers per thread of the refinement kernel.
_REFINE_WARPS_PER_SM = 8

# Queued refinements per refine warp up to which a whole warp solves each
# hull pair. Measured: 1 loses the gain on robots in many worlds, 8 or more
# slows long queues of mildly penetrating pairs.
_REFINE_SHARED_PAIRS_PER_WARP = 4
# Accelerated hulls scan only a vertex neighborhood. Sharing those shorter
# scans stops paying off sooner than sharing exhaustive vertex scans.
_REFINE_ACCELERATED_PAIRS_PER_WARP = 2


def create_prepare_convex_pair(external_aabb: bool, speculative: bool = False):
    """Create pair preparation shared by the split convex-contact kernels."""

    @wp.func
    def prepare_convex_pair(
        pair: wp.vec2i,
        shape_types: wp.array[int],
        shape_data: wp.array[wp.vec4],
        shape_transform: wp.array[wp.transform],
        shape_source: wp.array[wp.handle],
        shape_gap: wp.array[float],
        shape_collision_radius: wp.array[float],
        shape_aabb_lower: wp.array[wp.vec3],
        shape_aabb_upper: wp.array[wp.vec3],
        shape_collision_aabb_lower: wp.array[wp.vec3],
        shape_collision_aabb_upper: wp.array[wp.vec3],
        shape_interior_point: wp.array[wp.vec3],
    ) -> tuple[bool, ConvexPairQueryData]:
        result = ConvexPairQueryData()
        shape_a = pair[0]
        shape_b = pair[1]
        if shape_a == shape_b or shape_a < 0 or shape_b < 0:
            return False, result

        type_a = shape_types[shape_a]
        type_b = shape_types[shape_b]

        pos_a, quat_a, geom_a, _scale_a, margin_a = extract_shape_data(
            shape_a, shape_transform, shape_types, shape_data, shape_source
        )
        pos_b, quat_b, geom_b, _scale_b, margin_b = extract_shape_data(
            shape_b, shape_transform, shape_types, shape_data, shape_source
        )
        if type_a == GeoType.CONVEX_MESH:
            geom_a.center = shape_interior_point[shape_a]
        if type_b == GeoType.CONVEX_MESH:
            geom_b.center = shape_interior_point[shape_b]

        is_infinite_plane_a = (type_a == GeoType.PLANE) and (geom_a.scale[0] == 0.0 and geom_a.scale[1] == 0.0)
        is_infinite_plane_b = (type_b == GeoType.PLANE) and (geom_b.scale[0] == 0.0 and geom_b.scale[1] == 0.0)
        if is_infinite_plane_a and is_infinite_plane_b:
            return False, result

        rigid_gap = shape_gap[shape_a] + shape_gap[shape_b]
        bsphere_radius_a = float(0.0)
        bsphere_radius_b = float(0.0)
        if is_infinite_plane_a or is_infinite_plane_b:
            if wp.static(external_aabb):
                aabb_a_lower = shape_aabb_lower[shape_a]
                aabb_a_upper = shape_aabb_upper[shape_a]
                aabb_b_lower = shape_aabb_lower[shape_b]
                aabb_b_upper = shape_aabb_upper[shape_b]
            else:
                gap_vec_a = wp.vec3(shape_gap[shape_a])
                gap_vec_b = wp.vec3(shape_gap[shape_b])
                if is_infinite_plane_a:
                    radius_a = shape_collision_radius[shape_a]
                    aabb_a_lower = pos_a - wp.vec3(radius_a) - gap_vec_a
                    aabb_a_upper = pos_a + wp.vec3(radius_a) + gap_vec_a
                else:
                    provider = SupportMapDataProvider()
                    aabb_a_lower, aabb_a_upper = compute_tight_aabb_from_support(geom_a, quat_a, pos_a, provider)
                    aabb_a_lower = aabb_a_lower - gap_vec_a
                    aabb_a_upper = aabb_a_upper + gap_vec_a
                if is_infinite_plane_b:
                    radius_b = shape_collision_radius[shape_b]
                    aabb_b_lower = pos_b - wp.vec3(radius_b) - gap_vec_b
                    aabb_b_upper = pos_b + wp.vec3(radius_b) + gap_vec_b
                else:
                    provider = SupportMapDataProvider()
                    aabb_b_lower, aabb_b_upper = compute_tight_aabb_from_support(geom_b, quat_b, pos_b, provider)
                    aabb_b_lower = aabb_b_lower - gap_vec_b
                    aabb_b_upper = aabb_b_upper + gap_vec_b

            center_a, bsphere_radius_a = compute_bounding_sphere_from_aabb(aabb_a_lower, aabb_a_upper)
            center_b, bsphere_radius_b = compute_bounding_sphere_from_aabb(aabb_b_lower, aabb_b_upper)
            overlap_radius_a = bsphere_radius_a
            overlap_radius_b = bsphere_radius_b
            if wp.static(external_aabb and speculative):
                pair_search_extension = rigid_gap
                if is_infinite_plane_a:
                    overlap_radius_b += pair_search_extension
                else:
                    overlap_radius_a += pair_search_extension
            if not check_infinite_plane_bsphere_overlap(
                geom_a,
                geom_b,
                pos_a,
                pos_b,
                quat_a,
                quat_b,
                center_a,
                center_b,
                overlap_radius_a,
                overlap_radius_b,
            ):
                return False, result

        if is_infinite_plane_a:
            geom_a, pos_a = convert_infinite_plane_to_cube(geom_a, quat_a, pos_a, pos_b, bsphere_radius_b + rigid_gap)
        if is_infinite_plane_b:
            geom_b, pos_b = convert_infinite_plane_to_cube(geom_b, quat_b, pos_b, pos_a, bsphere_radius_a + rigid_gap)

        radius_eff_a = float(0.0)
        radius_eff_b = float(0.0)
        if type_a == GeoType.SPHERE or type_a == GeoType.CAPSULE:
            radius_eff_a = geom_a.scale[0]
            geom_a.scale[0] = MINKOWSKI_CORE_RADIUS
        if type_b == GeoType.SPHERE or type_b == GeoType.CAPSULE:
            radius_eff_b = geom_b.scale[0]
            geom_b.scale[0] = MINKOWSKI_CORE_RADIUS

        margin_sum = margin_a + margin_b
        eps = 1.0e-4
        enlarge = float(0.0)
        if margin_sum <= 0.0:
            enlarge = eps
        elif margin_sum < eps:
            enlarge = 2.0 * eps

        result.shape_a = shape_a
        result.shape_b = shape_b
        result.type_a = type_a
        result.type_b = type_b
        result.geom_a = geom_a
        result.geom_b = geom_b
        result.position_a = pos_a
        result.position_b = pos_b
        result.orientation_a = quat_a
        result.orientation_b = quat_b
        result.relative_orientation_b = wp.quat_inverse(quat_a) * quat_b
        result.relative_position_b = wp.quat_rotate_inv(quat_a, pos_b - pos_a)
        result.radius_eff_a = radius_eff_a
        result.radius_eff_b = radius_eff_b
        result.margin_a = margin_a
        result.margin_b = margin_b
        result.rigid_gap = rigid_gap
        result.contact_threshold = rigid_gap + radius_eff_a + radius_eff_b + margin_sum
        result.enlarge = enlarge
        return True, result

    return prepare_convex_pair


@wp.func
def _write_contact_simple_at_index(
    contact_data: ContactData,
    writer_data: ContactWriterData,
    index: int,
    normal_a_to_b: wp.vec3,
    separation: float,
):
    """Write an accepted contact through the simple narrow-phase API."""
    if index >= writer_data.contact_max:
        return

    writer_data.contact_pair[index] = wp.vec2i(contact_data.shape_a, contact_data.shape_b)
    writer_data.contact_position[index] = contact_data.contact_point_center
    writer_data.contact_normal[index] = normal_a_to_b
    writer_data.contact_penetration[index] = separation

    if writer_data.contact_tangent.shape[0] > 0:
        world_x = wp.vec3(1.0, 0.0, 0.0)
        if wp.abs(wp.dot(normal_a_to_b, world_x)) > 0.99:
            world_x = wp.vec3(0.0, 1.0, 0.0)
        writer_data.contact_tangent[index] = wp.normalize(world_x - wp.dot(world_x, normal_a_to_b) * normal_a_to_b)

    if writer_data.contact_sort_key.shape[0] > 0:
        writer_data.contact_sort_key[index] = make_contact_sort_key_with_bits(
            contact_data.shape_a,
            contact_data.shape_b,
            contact_data.sort_sub_key,
            writer_data.shape_index_bits,
            writer_data.sub_key_bits,
        )


@wp.func
def write_contact_simple(
    contact_data: ContactData,
    writer_data: ContactWriterData,
    output_index: int,
):
    """
    Write a contact to the output arrays using the simplified API format.

    Args:
        contact_data: ContactData struct containing contact information
        writer_data: ContactWriterData struct containing output arrays
        output_index: If -1, allocate the next index for contacts within the inclusive pair gap.
            If >= 0, use this index directly and skip the gap check.
    """
    contact_normal_a_to_b = wp.normalize(contact_data.contact_normal_a_to_b)
    d = contact_separation(contact_data)

    if output_index < 0:
        if not contact_passes_gap_check(contact_data):
            return
        index = wp.atomic_add(writer_data.contact_count, 0, 1)
    else:
        index = output_index
    _write_contact_simple_at_index(contact_data, writer_data, index, contact_normal_a_to_b, d)


@wp.func
def _write_contact_simple_speculative(
    contact_data: ContactData,
    writer_data: ContactWriterData,
    output_index: int,
):
    """Write a present or exactly predicted contact through the simple API."""
    contact_data.gap_sum = writer_data.shape_gap[contact_data.shape_a] + writer_data.shape_gap[contact_data.shape_b]
    normal, _point_a_world, _point_b_world, separation = prepare_speculative_contact(contact_data)

    index = output_index
    if index < 0:
        if not contact_passes_speculative_gap_check(
            contact_data,
            writer_data.shape_transform,
            writer_data.shape_linear_velocity,
            writer_data.shape_angular_velocity,
            writer_data.collision_update_dt,
            writer_data.max_speculative_extension,
        ):
            return
        index = wp.atomic_add(writer_data.contact_count, 0, 1)

    _write_contact_simple_at_index(contact_data, writer_data, index, normal, separation)


@wp.func
def _tetrahedra_separated(
    source_a: wp.handle,
    source_b: wp.handle,
    scale_a: wp.vec3,
    scale_b: wp.vec3,
    pose_a: wp.transform,
    pose_b: wp.transform,
    threshold: float,
) -> bool:
    """Reject four-vertex hulls only when their padded bounds separate in A's frame."""
    if not source_a or not source_b:
        return False
    mesh_a = wp.mesh_get(source_a)
    mesh_b = wp.mesh_get(source_b)
    if mesh_a.points.shape[0] != 4 or mesh_b.points.shape[0] != 4:
        return False
    position_a = wp.transform_get_translation(pose_a)
    position_b = wp.transform_get_translation(pose_b)
    orientation_a = wp.transform_get_rotation(pose_a)
    rotation = wp.quat_inverse(orientation_a) * wp.transform_get_rotation(pose_b)
    position = wp.quat_rotate_inv(orientation_a, position_b - position_a)
    first_a = wp.cw_mul(mesh_a.points[0], scale_a)
    first_b = wp.cw_mul(mesh_b.points[0], scale_b)
    magnitude = wp.max(1.0, coordinate_scale(position) + coordinate_scale(first_a) + coordinate_scale(first_b))
    first_b = wp.quat_rotate(rotation, first_b) + position
    lower_a = first_a
    upper_a = first_a
    lower_b = first_b
    upper_b = first_b
    for index in range(1, 4):
        point_a = wp.cw_mul(mesh_a.points[index], scale_a)
        point_b = wp.cw_mul(mesh_b.points[index], scale_b)
        magnitude = wp.max(
            magnitude, coordinate_scale(position) + coordinate_scale(point_a) + coordinate_scale(point_b)
        )
        point_b = wp.quat_rotate(rotation, point_b) + position
        lower_a = wp.min(lower_a, point_a)
        upper_a = wp.max(upper_a, point_a)
        lower_b = wp.min(lower_b, point_b)
        upper_b = wp.max(upper_b, point_b)
    # Cover world-coordinate rounding even at zero gap, and cancellation
    # while transforming offset source vertices into the relative frame.
    world_scale = coordinate_scale(position_a) + coordinate_scale(position_b)
    cutoff = wp.max(threshold, 0.0) + GJK_CUTOFF_TOLERANCE * world_scale + 1.0e-5 * magnitude
    return wp.max(wp.max(lower_b - upper_a), wp.max(lower_a - upper_b)) > cutoff


# Reuse Warp definitions by specialization so equivalent pipelines do not
# repeat code generation. Launch buffers and counters belong to each pipeline.
@lru_cache
def create_narrow_phase_primitive_kernel(
    writer_func: Any,
    speculative: bool = False,
    sparse_gjk_pairs: bool = False,
    hydroelastic_enabled: bool = False,
    mesh_bounds_culling: bool = False,
    _tetrahedron_separation: bool = False,
):
    """
    Create a kernel for fast analytical collision detection of primitive shapes.

    This kernel handles lightweight primitive pairs (sphere-sphere, sphere-capsule,
    capsule-capsule, plane-sphere, plane-capsule) using direct analytical formulas
    instead of iterative GJK/MPR. Remaining pairs are routed to specialized buffers
    for mesh handling or to the GJK/MPR kernel for complex convex pairs.

    Args:
        writer_func: Contact writer function (e.g., write_contact_simple).
        speculative: Enable predictive contact admission.
        sparse_gjk_pairs: Preserve broad-phase pair indices in the GJK buffer.
        hydroelastic_enabled: Route hydroelastic pairs to the SDF-SDF pipeline.
        mesh_bounds_culling: Cull separated oriented mesh bounds in discrete BVH queries.
        _tetrahedron_separation: Reject distant four-vertex hulls using padded local bounds.

    Returns:
        A warp kernel for primitive collision detection
    """
    _module = f"narrow_phase_primitive_{writer_func.__name__}_{speculative}_{sparse_gjk_pairs}_{hydroelastic_enabled}"
    if mesh_bounds_culling:
        _module += "_mesh_bounds"
    if _tetrahedron_separation:
        _module += "_tetrahedra"

    @wp.func(module=_module)
    def _check_unit_scale_sdf(
        shape_id: int,
        scale: wp.vec3,
        shape_unit_scale_sdf: wp.array[wp.int32],
        unit_scale_sdf_rescaled: wp.array[wp.int32],
    ):
        if shape_unit_scale_sdf.shape[0] > 0:
            if shape_unit_scale_sdf[shape_id] != 0 and (scale[0] != 1.0 or scale[1] != 1.0 or scale[2] != 1.0):
                if wp.atomic_max(unit_scale_sdf_rescaled, 0, 1) == 0:
                    wp.printf(
                        "Warning: shape_scale of shape %d changed, but its texture SDF is queried at unit scale. "
                        "Construct CollisionPipeline with dynamic_shape_scale=True, which is slower.\n",
                        shape_id,
                    )

    @wp.func(module=_module)
    def _admit(
        contact_data: ContactData,
        position: wp.vec3,
        distance: float,
        shape_transform: wp.array[wp.transform],
        shape_linear_velocity: wp.array[wp.vec3],
        shape_angular_velocity: wp.array[wp.vec3],
        collision_update_dt: float,
        max_speculative_extension: float,
    ) -> bool:
        """Check a primitive candidate against the active contact gap policy."""
        contact_data.contact_point_center = position
        contact_data.contact_distance = distance
        if wp.static(speculative):
            return contact_passes_speculative_gap_check(
                contact_data,
                shape_transform,
                shape_linear_velocity,
                shape_angular_velocity,
                collision_update_dt,
                max_speculative_extension,
            )
        return contact_passes_gap_check(contact_data)

    wp.set_module_options(WARP_DETERMINISM_OFF, module=_module)

    @wp.kernel(enable_backward=False, module=_module)
    def narrow_phase_primitive_kernel(
        candidate_pair: wp.array[wp.vec2i],
        candidate_pair_count: wp.array[int],
        shape_types: wp.array[int],
        shape_data: wp.array[wp.vec4],
        shape_transform: wp.array[wp.transform],
        shape_linear_velocity: wp.array[wp.vec3],
        shape_angular_velocity: wp.array[wp.vec3],
        collision_update_dt: float,
        max_speculative_extension: float,
        shape_source: wp.array[wp.handle],
        shape_gap: wp.array[float],
        shape_base_gap: wp.array[float],
        shape_flags: wp.array[wp.int32],
        shape_sdf_index: wp.array[wp.int32],
        shape_edge_range: wp.array[wp.vec2i],
        shape_mesh_properties: wp.array[wp.int32],
        shape_collision_aabb_lower: wp.array[wp.vec3],
        shape_collision_aabb_upper: wp.array[wp.vec3],
        shape_unit_scale_sdf: wp.array[wp.int32],
        shape_world: wp.array[int],
        world_count: int,
        rigid_contact_overflow_flag: wp.uint32,
        narrow_phase_overflow_flag: wp.uint32,
        writer_data: Any,
        total_num_threads: int,
        # Output: pairs that need GJK/MPR processing
        gjk_candidate_pairs: wp.array[wp.vec2i],
        gjk_candidate_pairs_count: wp.array[int],
        # Output: mesh collision pairs (for mesh processing)
        shape_pairs_mesh: wp.array[wp.vec2i],
        shape_pairs_mesh_count: wp.array[int],
        # Output: mesh-plane collision pairs
        shape_pairs_mesh_plane: wp.array[wp.vec2i],
        shape_pairs_mesh_plane_cumsum: wp.array[int],
        shape_pairs_mesh_plane_count: wp.array[int],
        mesh_plane_vertex_total_count: wp.array[int],
        # Output: mesh-mesh collision pairs
        shape_pairs_mesh_mesh: wp.array[wp.vec2i],
        shape_pairs_mesh_mesh_count: wp.array[int],
        # Output: sdf-sdf hydroelastic collision pairs
        shape_pairs_sdf_sdf: wp.array[wp.vec2i],
        shape_pairs_sdf_sdf_count: wp.array[int],
        unit_scale_sdf_rescaled: wp.array[wp.int32],
        failure_flags: wp.array[wp.uint32],
        rigid_contact_failure_flags: wp.array[wp.uint32],
    ):
        """
        Fast narrow phase kernel for primitive shape collisions.

        Handles sphere-sphere, sphere-capsule, capsule-capsule, plane-sphere, and
        plane-capsule collisions analytically. Routes mesh pairs and complex convex
        pairs to specialized processing pipelines.
        """
        tid = wp.tid()

        num_work_items = wp.min(candidate_pair.shape[0], candidate_pair_count[0])

        # Early exit if no work
        if num_work_items == 0:
            return

        for t in range(tid, num_work_items, total_num_threads):
            # Get shape pair
            pair = candidate_pair[t]
            if wp.static(sparse_gjk_pairs) and t < gjk_candidate_pairs.shape[0]:
                gjk_candidate_pairs[t] = wp.vec2i(-1, -1)
            shape_a = pair[0]
            shape_b = pair[1]

            # Safety: ignore self-collision and invalid pairs
            if shape_a == shape_b or shape_a < 0 or shape_b < 0:
                continue

            # Get shape types
            type_a = shape_types[shape_a]
            type_b = shape_types[shape_b]

            # Sort shapes by type to ensure consistent collision handling order
            if type_a > type_b:
                shape_a, shape_b = shape_b, shape_a
                type_a, type_b = type_b, type_a

            # Check if both shapes are hydroelastic - route to SDF-SDF pipeline
            if wp.static(hydroelastic_enabled):
                is_hydro_a = (shape_flags[shape_a] & ShapeFlags.HYDROELASTIC) != 0
                is_hydro_b = (shape_flags[shape_b] & ShapeFlags.HYDROELASTIC) != 0
                if is_hydro_a and is_hydro_b and shape_pairs_sdf_sdf:
                    idx = wp.atomic_add(shape_pairs_sdf_sdf_count, 0, 1)
                    if idx < shape_pairs_sdf_sdf.shape[0]:
                        shape_pairs_sdf_sdf[idx] = wp.vec2i(shape_a, shape_b)
                    else:
                        _record_shape_pair_failure(
                            shape_a, shape_b, shape_world, world_count, narrow_phase_overflow_flag, failure_flags
                        )
                    continue

            # Get shape data
            data_a = shape_data[shape_a]
            data_b = shape_data[shape_b]
            scale_a = wp.vec3(data_a[0], data_a[1], data_a[2])
            scale_b = wp.vec3(data_b[0], data_b[1], data_b[2])

            # =====================================================================
            # Route heightfield pairs.
            # Heightfield-vs-mesh and heightfield-vs-heightfield go through the
            # mesh-mesh SDF kernel (on-the-fly triangle + SDF evaluation).
            # Other heightfield combinations (convex, plane) use the dedicated
            # heightfield midphase with GJK/MPR per cell.
            # =====================================================================
            is_hfield_a = type_a == GeoType.HFIELD
            is_hfield_b = type_b == GeoType.HFIELD

            if is_hfield_a or is_hfield_b:
                is_mesh_like_a = type_a == GeoType.MESH or is_hfield_a
                is_mesh_like_b = type_b == GeoType.MESH or is_hfield_b

                if is_mesh_like_a and is_mesh_like_b:
                    # Heightfield-vs-heightfield is unsupported in this path.
                    if is_hfield_a and is_hfield_b:
                        continue
                    # Normalize order so heightfield (if present) is always pair[0],
                    # and mark pair[0] with a high-bit flag consumed by the SDF kernel.
                    if is_hfield_b:
                        encoded_a = shape_b | SHAPE_PAIR_HFIELD_BIT
                        encoded_b = shape_a
                    elif is_hfield_a:
                        encoded_a = shape_a | SHAPE_PAIR_HFIELD_BIT
                        encoded_b = shape_b
                    else:
                        encoded_a = shape_a
                        encoded_b = shape_b
                    idx = wp.atomic_add(shape_pairs_mesh_mesh_count, 0, 1)
                    if idx < shape_pairs_mesh_mesh.shape[0]:
                        shape_pairs_mesh_mesh[idx] = wp.vec2i(encoded_a, encoded_b)
                        _check_unit_scale_sdf(shape_a, scale_a, shape_unit_scale_sdf, unit_scale_sdf_rescaled)
                        _check_unit_scale_sdf(shape_b, scale_b, shape_unit_scale_sdf, unit_scale_sdf_rescaled)
                    else:
                        _record_shape_pair_failure(
                            shape_a, shape_b, shape_world, world_count, narrow_phase_overflow_flag, failure_flags
                        )
                    continue

                # All other heightfield pairs: route through mesh midphase + GJK/MPR.
                # Normalize so the heightfield is always pair[0].
                if is_hfield_a:
                    hf_pair = wp.vec2i(shape_a, shape_b)
                else:
                    hf_pair = wp.vec2i(shape_b, shape_a)
                idx = wp.atomic_add(shape_pairs_mesh_count, 0, 1)
                if idx < shape_pairs_mesh.shape[0]:
                    shape_pairs_mesh[idx] = hf_pair
                else:
                    _record_shape_pair_failure(
                        shape_a, shape_b, shape_world, world_count, narrow_phase_overflow_flag, failure_flags
                    )
                continue

            # =====================================================================
            # Route mesh pairs to specialized buffers
            # =====================================================================
            is_mesh_a = type_a == GeoType.MESH
            is_mesh_b = type_b == GeoType.MESH
            is_box_a = type_a == GeoType.BOX
            is_box_b = type_b == GeoType.BOX
            is_plane_a = type_a == GeoType.PLANE
            is_infinite_plane_a = is_plane_a and (scale_a[0] == 0.0 and scale_a[1] == 0.0)
            has_sdf_edges_a = shape_sdf_index[shape_a] >= 0 and shape_edge_range[shape_a][1] > 0
            has_sdf_edges_b = shape_sdf_index[shape_b] >= 0 and shape_edge_range[shape_b][1] > 0

            # Existing mesh-mesh pairs keep their legacy SDF/BVH fallback
            # behavior. New planar SDF cases require both shapes to have
            # texture SDF data and edges; otherwise the old routing is cheaper.
            # Keep box-box on its existing GJK/MPR path even when SDFs are
            # present. The output buffer must exist for the SDF edge route.
            if (is_mesh_a and is_mesh_b) or (
                shape_pairs_mesh_mesh.shape[0] > 0
                and has_sdf_edges_a
                and has_sdf_edges_b
                and not (is_box_a and is_box_b)
            ):
                if wp.static(mesh_bounds_culling):
                    # Unit-scale BVH distances measure the same geometry as
                    # the mesh bounds. Texture samples and rescaled distances
                    # can admit contacts across a wider envelope.
                    if (
                        is_mesh_a
                        and is_mesh_b
                        and _mesh_can_use_geometric_culling(shape_a, scale_a, shape_sdf_index, shape_mesh_properties)
                        and _mesh_can_use_geometric_culling(shape_b, scale_b, shape_sdf_index, shape_mesh_properties)
                        and not _mesh_bounds_overlap(
                            shape_transform[shape_a],
                            shape_transform[shape_b],
                            shape_collision_aabb_lower[shape_a],
                            shape_collision_aabb_upper[shape_a],
                            shape_collision_aabb_lower[shape_b],
                            shape_collision_aabb_upper[shape_b],
                            mesh_search_envelope(shape_gap[shape_a] + shape_gap[shape_b], data_a[3] + data_b[3]),
                        )
                    ):
                        continue
                if wp.static(speculative):
                    if (
                        is_mesh_a
                        and is_mesh_b
                        and max_speculative_extension > 0.0
                        and collision_update_dt > 0.0
                        and _mesh_can_use_geometric_culling(shape_a, scale_a, shape_sdf_index, shape_mesh_properties)
                        and _mesh_can_use_geometric_culling(shape_b, scale_b, shape_sdf_index, shape_mesh_properties)
                        and wp.length_sq(shape_angular_velocity[shape_a]) == 0.0
                        and wp.length_sq(shape_angular_velocity[shape_b]) == 0.0
                    ):
                        displacement = (
                            shape_linear_velocity[shape_a] - shape_linear_velocity[shape_b]
                        ) * collision_update_dt
                        clearance = mesh_search_envelope(
                            shape_base_gap[shape_a] + shape_base_gap[shape_b], data_a[3] + data_b[3]
                        )
                        if wp.length_sq(displacement) > 0.0:
                            # Either sweep direction proves separation. Trying both keeps the
                            # result independent of shape order: a bound spanning an opening
                            # in one mesh can still pass through the other mesh's gaps.
                            separated = False
                            if shape_source[shape_b] != wp.uint64(0):
                                separated = not _mesh_sweep_may_contact(
                                    shape_transform[shape_a],
                                    shape_transform[shape_b],
                                    shape_collision_aabb_lower[shape_a],
                                    shape_collision_aabb_upper[shape_a],
                                    shape_collision_aabb_lower[shape_b],
                                    shape_collision_aabb_upper[shape_b],
                                    displacement,
                                    clearance,
                                    shape_source[shape_b],
                                )
                            if not separated and shape_source[shape_a] != wp.uint64(0):
                                separated = not _mesh_sweep_may_contact(
                                    shape_transform[shape_b],
                                    shape_transform[shape_a],
                                    shape_collision_aabb_lower[shape_b],
                                    shape_collision_aabb_upper[shape_b],
                                    shape_collision_aabb_lower[shape_a],
                                    shape_collision_aabb_upper[shape_a],
                                    -displacement,
                                    clearance,
                                    shape_source[shape_a],
                                )
                            if separated:
                                continue
                idx = wp.atomic_add(shape_pairs_mesh_mesh_count, 0, 1)
                if idx < shape_pairs_mesh_mesh.shape[0]:
                    shape_pairs_mesh_mesh[idx] = wp.vec2i(shape_a, shape_b)
                    _check_unit_scale_sdf(shape_a, scale_a, shape_unit_scale_sdf, unit_scale_sdf_rescaled)
                    _check_unit_scale_sdf(shape_b, scale_b, shape_unit_scale_sdf, unit_scale_sdf_rescaled)
                else:
                    _record_shape_pair_failure(
                        shape_a, shape_b, shape_world, world_count, narrow_phase_overflow_flag, failure_flags
                    )
                continue

            # Mesh-plane collision (infinite plane only)
            if is_infinite_plane_a and is_mesh_b:
                mesh_id = shape_source[shape_b]
                if mesh_id:
                    mesh_obj = wp.mesh_get(mesh_id)
                    vertex_count = mesh_obj.points.shape[0]
                    mesh_plane_idx = wp.atomic_add(shape_pairs_mesh_plane_count, 0, 1)
                    if mesh_plane_idx < shape_pairs_mesh_plane.shape[0]:
                        # Store (mesh, plane)
                        shape_pairs_mesh_plane[mesh_plane_idx] = wp.vec2i(shape_b, shape_a)
                        cumulative_count_before = wp.atomic_add(mesh_plane_vertex_total_count, 0, vertex_count)
                        shape_pairs_mesh_plane_cumsum[mesh_plane_idx] = cumulative_count_before + vertex_count
                    else:
                        _record_shape_pair_failure(
                            shape_a, shape_b, shape_world, world_count, narrow_phase_overflow_flag, failure_flags
                        )
                continue

            # Mesh-convex collision
            if is_mesh_a or is_mesh_b:
                idx = wp.atomic_add(shape_pairs_mesh_count, 0, 1)
                if idx < shape_pairs_mesh.shape[0]:
                    shape_pairs_mesh[idx] = wp.vec2i(shape_a, shape_b)
                else:
                    _record_shape_pair_failure(
                        shape_a, shape_b, shape_world, world_count, narrow_phase_overflow_flag, failure_flags
                    )
                continue

            if wp.static(_tetrahedron_separation):
                if type_a == GeoType.CONVEX_MESH and type_b == GeoType.CONVEX_MESH:
                    if _tetrahedra_separated(
                        shape_source[shape_a],
                        shape_source[shape_b],
                        scale_a,
                        scale_b,
                        shape_transform[shape_a],
                        shape_transform[shape_b],
                        shape_gap[shape_a] + shape_gap[shape_b] + data_a[3] + data_b[3],
                    ):
                        continue

            # Route pairs without an analytical path before allocating contact
            # storage and walking the primitive dispatch chain.
            if (
                (type_a >= GeoType.ELLIPSOID and not (type_a == GeoType.CYLINDER and type_b == GeoType.CYLINDER))
                or type_b == GeoType.CONE
                or (type_a == GeoType.CAPSULE and type_b > GeoType.CAPSULE and type_b != GeoType.CYLINDER)
            ):
                if wp.static(sparse_gjk_pairs):
                    wp.atomic_add(gjk_candidate_pairs_count, 0, 1)
                    if t < gjk_candidate_pairs.shape[0]:
                        gjk_candidate_pairs[t] = wp.vec2i(shape_a, shape_b)
                    else:
                        _record_shape_pair_failure(
                            shape_a, shape_b, shape_world, world_count, narrow_phase_overflow_flag, failure_flags
                        )
                else:
                    if _append_pair_compacted(
                        True, wp.vec2i(shape_a, shape_b), gjk_candidate_pairs, gjk_candidate_pairs_count
                    ):
                        _record_shape_pair_failure(
                            shape_a, shape_b, shape_world, world_count, narrow_phase_overflow_flag, failure_flags
                        )
                continue

            margin_offset_a = data_a[3]
            margin_offset_b = data_b[3]

            # Get transforms
            X_a = shape_transform[shape_a]
            X_b = shape_transform[shape_b]
            pos_a = wp.transform_get_translation(X_a)
            pos_b = wp.transform_get_translation(X_b)
            quat_a = wp.transform_get_rotation(X_a)
            quat_b = wp.transform_get_rotation(X_b)
            gap_a = shape_gap[shape_a]
            gap_b = shape_gap[shape_b]
            gap_sum = gap_a + gap_b

            # =====================================================================
            # Handle lightweight primitives analytically
            # =====================================================================
            is_sphere_a = type_a == GeoType.SPHERE
            is_sphere_b = type_b == GeoType.SPHERE
            is_capsule_a = type_a == GeoType.CAPSULE
            is_capsule_b = type_b == GeoType.CAPSULE
            is_ellipsoid_b = type_b == GeoType.ELLIPSOID
            is_cylinder_b = type_b == GeoType.CYLINDER
            is_box_b = type_b == GeoType.BOX

            use_plane_cylinder = is_plane_a and is_cylinder_b
            if use_plane_cylinder and scale_b[2] > 0.0:
                plane_normal = wp.quat_rotate(quat_a, wp.vec3(0.0, 0.0, 1.0))
                cylinder_axis = wp.quat_rotate(quat_b, wp.vec3(0.0, 0.0, 1.0))
                use_plane_cylinder = wp.abs(wp.dot(plane_normal, cylinder_axis)) * scale_b[2] >= scale_b[1]

            # Compute effective radii for spheres and capsules
            # (radius that can be represented as Minkowski sum with a sphere)
            radius_eff_a = float(0.0)
            radius_eff_b = float(0.0)
            if is_sphere_a or is_capsule_a:
                radius_eff_a = scale_a[0]
            if is_sphere_b or is_capsule_b:
                radius_eff_b = scale_b[0]

            # Initialize contact result storage (up to 4 contacts).
            # Distances default to MAXVAL so unused slots are automatically
            # excluded by the unified num_contacts count after the if/elif chain.
            contact_dist_0 = float(MAXVAL)
            contact_dist_1 = float(MAXVAL)
            contact_dist_2 = float(MAXVAL)
            contact_dist_3 = float(MAXVAL)
            contact_pos_0 = wp.vec3()
            contact_pos_1 = wp.vec3()
            contact_pos_2 = wp.vec3()
            contact_pos_3 = wp.vec3()
            contact_normal = wp.vec3()

            # -----------------------------------------------------------------
            # Plane-Sphere collision (type_a=PLANE=0, type_b=SPHERE=2)
            # -----------------------------------------------------------------
            if is_plane_a and is_sphere_b:
                plane_normal = wp.quat_rotate(quat_a, wp.vec3(0.0, 0.0, 1.0))
                sphere_radius = scale_b[0]
                contact_dist_0, contact_pos_0 = collide_plane_sphere(plane_normal, pos_a, pos_b, sphere_radius)
                contact_normal = plane_normal

            # -----------------------------------------------------------------
            # Plane-Ellipsoid collision (type_a=PLANE=0, type_b=ELLIPSOID=4)
            # Produces 1 contact
            # -----------------------------------------------------------------
            elif is_plane_a and is_ellipsoid_b:
                plane_normal = wp.quat_rotate(quat_a, wp.vec3(0.0, 0.0, 1.0))
                ellipsoid_rot = wp.quat_to_matrix(quat_b)
                ellipsoid_size = scale_b
                contact_dist_0, contact_pos_0, contact_normal = collide_plane_ellipsoid(
                    plane_normal, pos_a, pos_b, ellipsoid_rot, ellipsoid_size
                )

            # -----------------------------------------------------------------
            # Plane-Box collision (type_a=PLANE=0, type_b=BOX=6)
            # Produces up to 4 contacts
            # -----------------------------------------------------------------
            elif is_plane_a and is_box_b:
                plane_normal = wp.quat_rotate(quat_a, wp.vec3(0.0, 0.0, 1.0))
                box_rot = wp.quat_to_matrix(quat_b)
                box_size = scale_b

                dists4_box, positions4_box, contact_normal = collide_plane_box(
                    plane_normal,
                    pos_a,
                    pos_b,
                    box_rot,
                    box_size,
                    gap_sum + margin_offset_a + margin_offset_b,
                )

                contact_dist_0 = dists4_box[0]
                contact_dist_1 = dists4_box[1]
                contact_dist_2 = dists4_box[2]
                contact_dist_3 = dists4_box[3]
                contact_pos_0 = wp.vec3(positions4_box[0, 0], positions4_box[0, 1], positions4_box[0, 2])
                contact_pos_1 = wp.vec3(positions4_box[1, 0], positions4_box[1, 1], positions4_box[1, 2])
                contact_pos_2 = wp.vec3(positions4_box[2, 0], positions4_box[2, 1], positions4_box[2, 2])
                contact_pos_3 = wp.vec3(positions4_box[3, 0], positions4_box[3, 1], positions4_box[3, 2])

            # -----------------------------------------------------------------
            # Sphere-Sphere collision (type_a=SPHERE=2, type_b=SPHERE=2)
            # -----------------------------------------------------------------
            elif is_sphere_a and is_sphere_b:
                radius_a = scale_a[0]
                radius_b = scale_b[0]
                contact_dist_0, contact_pos_0, contact_normal = collide_sphere_sphere(pos_a, radius_a, pos_b, radius_b)

            # -----------------------------------------------------------------
            # Plane-Capsule collision (type_a=PLANE=0, type_b=CAPSULE=3)
            # Produces 2 contacts (both share same normal)
            # -----------------------------------------------------------------
            elif is_plane_a and is_capsule_b:
                plane_normal = wp.quat_rotate(quat_a, wp.vec3(0.0, 0.0, 1.0))
                capsule_axis = wp.quat_rotate(quat_b, wp.vec3(0.0, 0.0, 1.0))
                capsule_radius = scale_b[0]
                capsule_half_length = scale_b[1]

                contact_dist_0, contact_pos_0, contact_dist_1, contact_pos_1 = _collide_plane_capsule_contacts(
                    plane_normal,
                    pos_a,
                    pos_b,
                    capsule_axis,
                    capsule_radius,
                    capsule_half_length,
                )

                contact_normal = plane_normal

            # -----------------------------------------------------------------
            # Plane-Cylinder collision (type_a=PLANE=0, type_b=CYLINDER=5)
            # Produces up to 4 contacts
            # -----------------------------------------------------------------
            elif use_plane_cylinder:
                plane_normal = wp.quat_rotate(quat_a, wp.vec3(0.0, 0.0, 1.0))
                cylinder_axis = wp.quat_rotate(quat_b, wp.vec3(0.0, 0.0, 1.0))
                cylinder_radius = scale_b[0]
                cylinder_half_height = scale_b[1]

                dists4, positions4, contact_normal = collide_plane_cylinder(
                    plane_normal, pos_a, pos_b, cylinder_axis, cylinder_radius, cylinder_half_height
                )

                contact_dist_0 = dists4[0]
                contact_dist_1 = dists4[1]
                contact_dist_2 = dists4[2]
                contact_dist_3 = dists4[3]
                contact_pos_0 = wp.vec3(positions4[0, 0], positions4[0, 1], positions4[0, 2])
                contact_pos_1 = wp.vec3(positions4[1, 0], positions4[1, 1], positions4[1, 2])
                contact_pos_2 = wp.vec3(positions4[2, 0], positions4[2, 1], positions4[2, 2])
                contact_pos_3 = wp.vec3(positions4[3, 0], positions4[3, 1], positions4[3, 2])

            # -----------------------------------------------------------------
            # Sphere-Capsule collision (type_a=SPHERE=2, type_b=CAPSULE=3)
            # -----------------------------------------------------------------
            elif is_sphere_a and is_capsule_b:
                sphere_radius = scale_a[0]
                capsule_axis = wp.quat_rotate(quat_b, wp.vec3(0.0, 0.0, 1.0))
                capsule_radius = scale_b[0]
                capsule_half_length = scale_b[1]
                contact_dist_0, contact_pos_0, contact_normal = collide_sphere_capsule(
                    pos_a, sphere_radius, pos_b, capsule_axis, capsule_radius, capsule_half_length
                )

            # -----------------------------------------------------------------
            # Capsule-Capsule collision (type_a=CAPSULE=3, type_b=CAPSULE=3)
            # Produces 1 contact (non-parallel) or 2 contacts (parallel axes)
            # -----------------------------------------------------------------
            elif is_capsule_a and is_capsule_b:
                axis_a = wp.quat_rotate(quat_a, wp.vec3(0.0, 0.0, 1.0))
                axis_b = wp.quat_rotate(quat_b, wp.vec3(0.0, 0.0, 1.0))
                radius_a = scale_a[0]
                half_length_a = scale_a[1]
                radius_b = scale_b[0]
                half_length_b = scale_b[1]

                dists, positions, contact_normal = collide_capsule_capsule(
                    pos_a, axis_a, radius_a, half_length_a, pos_b, axis_b, radius_b, half_length_b
                )

                contact_dist_0 = dists[0]
                contact_pos_0 = wp.vec3(positions[0, 0], positions[0, 1], positions[0, 2])
                contact_dist_1 = dists[1]
                contact_pos_1 = wp.vec3(positions[1, 0], positions[1, 1], positions[1, 2])

            # -----------------------------------------------------------------
            # Sphere-Cylinder collision (type_a=SPHERE=2, type_b=CYLINDER=5)
            # -----------------------------------------------------------------
            elif is_sphere_a and is_cylinder_b and scale_b[2] == 0.0:
                sphere_radius = scale_a[0]
                cylinder_axis = wp.quat_rotate(quat_b, wp.vec3(0.0, 0.0, 1.0))
                cylinder_radius = scale_b[0]
                cylinder_half_height = scale_b[1]
                contact_dist_0, contact_pos_0, contact_normal = collide_sphere_cylinder(
                    pos_a, sphere_radius, pos_b, cylinder_axis, cylinder_radius, cylinder_half_height
                )

            # -----------------------------------------------------------------
            # Capsule-Cylinder collision: only exterior barrel witnesses.
            # Unsupported cases leave contact_dist_0 unset and reach MPR/GJK.
            # -----------------------------------------------------------------
            elif is_capsule_a and is_cylinder_b and scale_b[2] == 0.0:
                barrel_handled, barrel_dist, barrel_pos, barrel_normal = _collide_capsule_cylinder_barrel(
                    pos_a,
                    wp.quat_rotate(quat_a, wp.vec3(0.0, 0.0, 1.0)),
                    scale_a[0],
                    scale_a[1],
                    pos_b,
                    wp.quat_rotate(quat_b, wp.vec3(0.0, 0.0, 1.0)),
                    scale_b[0],
                    scale_b[1],
                )
                if barrel_handled:
                    contact_dist_0 = barrel_dist
                    contact_pos_0 = barrel_pos
                    contact_normal = barrel_normal

            # -----------------------------------------------------------------
            # Parallel straight cylinders have a shared axial interval.
            # Leave cap, rim, tilted and coaxial cases to GJK/MPR.
            # -----------------------------------------------------------------
            elif type_a == GeoType.CYLINDER and is_cylinder_b and scale_a[2] == 0.0 and scale_b[2] == 0.0:
                axis_a = wp.quat_rotate(quat_a, wp.vec3(0.0, 0.0, 1.0))
                axis_b = wp.quat_rotate(quat_b, wp.vec3(0.0, 0.0, 1.0))
                # Axes that share a quaternion can still differ by rounding in a rotated scene.
                parallel = wp.length_sq(wp.cross(axis_a, axis_b))
                if parallel <= 1.0e-12 * wp.length_sq(axis_a) * wp.length_sq(axis_b):
                    axis = wp.normalize(axis_a)
                    delta = pos_b - pos_a
                    height = wp.dot(delta, axis)
                    radial = wp.cross(axis, wp.cross(delta, axis))
                    separation = wp.length(radial)
                    side_gap = separation - (scale_a[0] + scale_b[0])
                    cap_gap = wp.abs(height) - (scale_a[1] + scale_b[1])
                    if separation > 1.0e-6 * wp.abs(height) and cap_gap < wp.min(0.0, side_gap):
                        lo = wp.max(-scale_a[1], height - scale_b[1])
                        hi = wp.min(scale_a[1], height + scale_b[1])
                        contact_normal = radial / separation
                        center = pos_a + (scale_a[0] + 0.5 * side_gap) * contact_normal
                        contact_pos_0 = center + lo * axis
                        contact_pos_1 = center + hi * axis
                        contact_dist_0 = side_gap
                        contact_dist_1 = side_gap

            # -----------------------------------------------------------------
            # Sphere-Box collision (type_a=SPHERE=2, type_b=BOX=6)
            # -----------------------------------------------------------------
            elif is_sphere_a and is_box_b:
                sphere_radius = scale_a[0]
                box_rot = wp.quat_to_matrix(quat_b)
                box_size = scale_b
                contact_dist_0, contact_pos_0, contact_normal = collide_sphere_box(
                    pos_a, sphere_radius, pos_b, box_rot, box_size
                )

            # =====================================================================
            # Write all contacts (single write block for 0 to 4 contacts)
            # =====================================================================
            num_contacts = (
                int(contact_dist_0 < MAXVAL)
                + int(contact_dist_1 < MAXVAL)
                + int(contact_dist_2 < MAXVAL)
                + int(contact_dist_3 < MAXVAL)
            )
            if num_contacts > 0:
                # Prepare contact data (shared fields for both contacts)
                contact_data = ContactData()
                contact_data.contact_normal_a_to_b = contact_normal
                contact_data.radius_eff_a = radius_eff_a
                contact_data.radius_eff_b = radius_eff_b
                contact_data.margin_a = margin_offset_a
                contact_data.margin_b = margin_offset_b
                contact_data.shape_a = shape_a
                contact_data.shape_b = shape_b
                if wp.static(speculative):
                    contact_data.gap_sum = writer_data.shape_gap[shape_a] + writer_data.shape_gap[shape_b]
                else:
                    contact_data.gap_sum = gap_sum

                # Check margin for all possible contacts
                contact_0_valid = False
                if contact_dist_0 < MAXVAL:
                    contact_0_valid = _admit(
                        contact_data,
                        contact_pos_0,
                        contact_dist_0,
                        shape_transform,
                        shape_linear_velocity,
                        shape_angular_velocity,
                        collision_update_dt,
                        max_speculative_extension,
                    )

                contact_1_valid = False
                if contact_dist_1 < MAXVAL:
                    contact_1_valid = _admit(
                        contact_data,
                        contact_pos_1,
                        contact_dist_1,
                        shape_transform,
                        shape_linear_velocity,
                        shape_angular_velocity,
                        collision_update_dt,
                        max_speculative_extension,
                    )

                contact_2_valid = False
                if contact_dist_2 < MAXVAL:
                    contact_2_valid = _admit(
                        contact_data,
                        contact_pos_2,
                        contact_dist_2,
                        shape_transform,
                        shape_linear_velocity,
                        shape_angular_velocity,
                        collision_update_dt,
                        max_speculative_extension,
                    )

                contact_3_valid = False
                if contact_dist_3 < MAXVAL:
                    contact_3_valid = _admit(
                        contact_data,
                        contact_pos_3,
                        contact_dist_3,
                        shape_transform,
                        shape_linear_velocity,
                        shape_angular_velocity,
                        collision_update_dt,
                        max_speculative_extension,
                    )

                # Count valid contacts and allocate consecutive indices
                num_valid = int(contact_0_valid) + int(contact_1_valid) + int(contact_2_valid) + int(contact_3_valid)
                if num_valid > 0:
                    base_index = wp.atomic_add(writer_data.contact_count, 0, num_valid)
                    # Do not invoke the writer callback for overflowing batches.
                    # This keeps user-provided writers safe while still preserving
                    # overflow visibility via contact_count > contact_max.
                    if base_index + num_valid > writer_data.contact_max:
                        _record_shape_pair_failure(
                            contact_data.shape_a,
                            contact_data.shape_b,
                            shape_world,
                            world_count,
                            rigid_contact_overflow_flag,
                            rigid_contact_failure_flags,
                        )
                        continue

                    # Write first contact if valid
                    if contact_0_valid:
                        contact_data.contact_point_center = contact_pos_0
                        contact_data.contact_distance = contact_dist_0
                        contact_data.sort_sub_key = 0
                        writer_func(contact_data, writer_data, base_index)
                        base_index += 1

                    # Write second contact if valid
                    if contact_1_valid:
                        contact_data.contact_point_center = contact_pos_1
                        contact_data.contact_distance = contact_dist_1
                        contact_data.sort_sub_key = 1
                        writer_func(contact_data, writer_data, base_index)
                        base_index += 1

                    # Write third contact if valid
                    if contact_2_valid:
                        contact_data.contact_point_center = contact_pos_2
                        contact_data.contact_distance = contact_dist_2
                        contact_data.sort_sub_key = 2
                        writer_func(contact_data, writer_data, base_index)
                        base_index += 1

                    # Write fourth contact if valid
                    if contact_3_valid:
                        contact_data.contact_point_center = contact_pos_3
                        contact_data.contact_distance = contact_dist_3
                        contact_data.sort_sub_key = 3
                        writer_func(contact_data, writer_data, base_index)

                continue

            if (
                (is_plane_a and (is_sphere_b or is_capsule_b or is_ellipsoid_b or use_plane_cylinder or is_box_b))
                or (is_sphere_a and (is_sphere_b or is_capsule_b or (is_cylinder_b and scale_b[2] == 0.0) or is_box_b))
                or (is_capsule_a and is_capsule_b)
            ):
                continue

            # =====================================================================
            # Route remaining pairs to GJK/MPR kernel
            # =====================================================================
            if wp.static(sparse_gjk_pairs):
                wp.atomic_add(gjk_candidate_pairs_count, 0, 1)
                if t < gjk_candidate_pairs.shape[0]:
                    gjk_candidate_pairs[t] = wp.vec2i(shape_a, shape_b)
                else:
                    _record_shape_pair_failure(
                        shape_a, shape_b, shape_world, world_count, narrow_phase_overflow_flag, failure_flags
                    )
            else:
                if _append_pair_compacted(
                    True, wp.vec2i(shape_a, shape_b), gjk_candidate_pairs, gjk_candidate_pairs_count
                ):
                    _record_shape_pair_failure(
                        shape_a, shape_b, shape_world, world_count, narrow_phase_overflow_flag, failure_flags
                    )

    return narrow_phase_primitive_kernel


@lru_cache
def create_narrow_phase_kernel_gjk_mpr(
    external_aabb: bool,
    writer_func: Any,
    support_func: Any = None,
    post_process_contact: Any = None,
    speculative: bool = False,
    _dense_query_packing: bool = False,
):
    """
    Create a GJK/MPR narrow phase kernel for complex convex shape collisions.

    This kernel is called AFTER the primitive kernel has already:
    - Sorted pairs by type (type_a <= type_b)
    - Routed mesh pairs to specialized buffers
    - Routed hydroelastic pairs to SDF-SDF buffer
    - Handled primitive collisions analytically

    The remaining pairs are complex convex-convex (plane-box, plane-cylinder,
    plane-cone, box-box, cylinder-cylinder, etc.) that need GJK/MPR.
    """
    _sf = support_func.__name__ if support_func is not None else "default"
    _ppc = post_process_contact.__name__ if post_process_contact is not None else "default"
    _module = f"narrow_phase_gjk_mpr_{external_aabb}_{speculative}_{writer_func.__name__}_{_sf}_{_ppc}"
    if _dense_query_packing:
        _module += "_dense"
    accelerated_support = support_func in (support_map_accelerated, support_map_lean_accelerated)
    provider_type = AcceleratedSupportMapDataProvider if accelerated_support else SupportMapDataProvider

    wp.set_module_options(WARP_DETERMINISM_OFF, module=_module)

    @wp.kernel(enable_backward=False, module=_module)
    def narrow_phase_kernel_gjk_mpr(
        candidate_pair: wp.array[wp.vec2i],
        candidate_pair_count: wp.array[int],
        shape_types: wp.array[int],
        shape_data: wp.array[wp.vec4],
        shape_transform: wp.array[wp.transform],
        shape_source: wp.array[wp.handle],
        shape_support_data: wp.array[wp.vec4i],
        support_lut: wp.array[int],
        support_vertex_offsets: wp.array[int],
        support_neighbors: wp.array[int],
        shape_gap: wp.array[float],
        shape_collision_radius: wp.array[float],
        shape_aabb_lower: wp.array[wp.vec3],
        shape_aabb_upper: wp.array[wp.vec3],
        shape_collision_aabb_lower: wp.array[wp.vec3],
        shape_collision_aabb_upper: wp.array[wp.vec3],
        shape_interior_point: wp.array[wp.vec3],
        writer_data: Any,
        total_num_threads: int,
        skip_warp_shared_pairs: bool,
    ):
        """
        GJK/MPR collision detection for complex convex pairs.

        Pairs are pre-filtered (no meshes, no hydroelastic, no simple
        primitives) and pre-sorted by shape type. With
        ``skip_warp_shared_pairs``, the warp-per-pair kernel solves the pairs
        selected by :func:`_warp_shared_pair` instead.
        """
        tid = wp.tid()

        num_work_items = wp.min(candidate_pair.shape[0], candidate_pair_count[0])

        # Early exit if no work (fast path for primitive-only scenes)
        if num_work_items == 0:
            return

        block_dim = wp.block_dim()
        num_blocks = total_num_threads // block_dim
        if wp.static(_dense_query_packing):
            if num_work_items >= _DENSE_GJK_PAIR_COUNT_THRESHOLD:
                # Keep sparse batches distributed across the original blocks.
                # Pack dense batches without reducing their solver work.
                # Retain enough independent blocks to hide query latency.
                items_per_block_target = block_dim // 2
                packed_blocks = wp.max(
                    num_blocks // 4, (num_work_items + items_per_block_target - 1) // items_per_block_target
                )
                num_blocks = wp.min(num_blocks, packed_blocks)
        block_index = tid // block_dim
        lane = tid - block_index * block_dim

        items_per_block = (num_work_items + num_blocks - 1) // num_blocks
        block_start = block_index * items_per_block

        for local_index in range(lane, items_per_block, block_dim):
            t = block_start + local_index
            if t >= num_work_items:
                continue
            # Get a pre-routed pair.
            pair = candidate_pair[t]
            shape_a = pair[0]
            shape_b = pair[1]

            # Safety checks
            if shape_a == shape_b or shape_a < 0 or shape_b < 0:
                continue

            type_a = shape_types[shape_a]
            type_b = shape_types[shape_b]
            if skip_warp_shared_pairs:
                if _warp_shared_pair(shape_a, shape_b, shape_types, shape_source):
                    continue

            # Extract shape data
            pos_a, quat_a, shape_data_a, scale_a, margin_offset_a = extract_shape_data(
                shape_a, shape_transform, shape_types, shape_data, shape_source
            )
            pos_b, quat_b, shape_data_b, scale_b, margin_offset_b = extract_shape_data(
                shape_b, shape_transform, shape_types, shape_data, shape_source
            )
            if type_a == GeoType.CONVEX_MESH:
                shape_data_a.center = shape_interior_point[shape_a]
            if type_b == GeoType.CONVEX_MESH:
                shape_data_b.center = shape_interior_point[shape_b]
            data_provider = provider_type()
            data_provider.shape_support_data = shape_support_data
            data_provider.support_neighbors = support_neighbors
            if type_a != GeoType.PLANE and type_b != GeoType.PLANE:
                shape_data_a.bounds_half = _penetration_bounds_half(
                    shape_a,
                    type_a,
                    shape_data,
                    shape_collision_aabb_lower,
                    shape_collision_aabb_upper,
                    shape_data_a.center,
                )
                shape_data_b.bounds_half = _penetration_bounds_half(
                    shape_b,
                    type_b,
                    shape_data,
                    shape_collision_aabb_lower,
                    shape_collision_aabb_upper,
                    shape_data_b.center,
                )
            if wp.static(accelerated_support):
                data_provider.support_lut = support_lut
                data_provider.support_vertex_offsets = support_vertex_offsets

            # Check for infinite planes
            is_infinite_plane_a = (type_a == GeoType.PLANE) and (scale_a[0] == 0.0 and scale_a[1] == 0.0)
            is_infinite_plane_b = (type_b == GeoType.PLANE) and (scale_b[0] == 0.0 and scale_b[1] == 0.0)

            # Early exit: both infinite planes can't collide
            if is_infinite_plane_a and is_infinite_plane_b:
                continue

            # Bounding sphere check is only needed for infinite plane pairs.
            # For non-plane pairs with external AABBs, SAP already verified AABB overlap.
            bsphere_radius_a = float(0.0)
            bsphere_radius_b = float(0.0)
            has_infinite_plane = is_infinite_plane_a or is_infinite_plane_b

            if has_infinite_plane:
                # Compute or fetch AABBs for bounding sphere overlap check
                if wp.static(external_aabb):
                    aabb_a_lower = shape_aabb_lower[shape_a]
                    aabb_a_upper = shape_aabb_upper[shape_a]
                    aabb_b_lower = shape_aabb_lower[shape_b]
                    aabb_b_upper = shape_aabb_upper[shape_b]
                if wp.static(not external_aabb):
                    gap_a = shape_gap[shape_a]
                    gap_b = shape_gap[shape_b]
                    gap_vec_a = wp.vec3(gap_a, gap_a, gap_a)
                    gap_vec_b = wp.vec3(gap_b, gap_b, gap_b)

                    # Shape A AABB
                    if is_infinite_plane_a:
                        radius_a = shape_collision_radius[shape_a]
                        half_extents_a = wp.vec3(radius_a, radius_a, radius_a)
                        aabb_a_lower = pos_a - half_extents_a - gap_vec_a
                        aabb_a_upper = pos_a + half_extents_a + gap_vec_a
                    else:
                        aabb_a_lower, aabb_a_upper = compute_tight_aabb_from_support(
                            shape_data_a, quat_a, pos_a, data_provider
                        )
                        aabb_a_lower = aabb_a_lower - gap_vec_a
                        aabb_a_upper = aabb_a_upper + gap_vec_a

                    # Shape B AABB
                    if is_infinite_plane_b:
                        radius_b = shape_collision_radius[shape_b]
                        half_extents_b = wp.vec3(radius_b, radius_b, radius_b)
                        aabb_b_lower = pos_b - half_extents_b - gap_vec_b
                        aabb_b_upper = pos_b + half_extents_b + gap_vec_b
                    else:
                        aabb_b_lower, aabb_b_upper = compute_tight_aabb_from_support(
                            shape_data_b, quat_b, pos_b, data_provider
                        )
                        aabb_b_lower = aabb_b_lower - gap_vec_b
                        aabb_b_upper = aabb_b_upper + gap_vec_b

                # Compute bounding spheres and check for overlap (early rejection)
                bsphere_center_a, bsphere_radius_a = compute_bounding_sphere_from_aabb(aabb_a_lower, aabb_a_upper)
                bsphere_center_b, bsphere_radius_b = compute_bounding_sphere_from_aabb(aabb_b_lower, aabb_b_upper)
                overlap_radius_a = bsphere_radius_a
                overlap_radius_b = bsphere_radius_b

                # External AABBs describe the current geometry. Include both shapes' search
                # extensions so relative translational motion cannot be culled before GJK.
                if wp.static(external_aabb and speculative):
                    pair_search_extension = shape_gap[shape_a] + shape_gap[shape_b]
                    if is_infinite_plane_a:
                        overlap_radius_b += pair_search_extension
                    else:
                        overlap_radius_a += pair_search_extension

                if not check_infinite_plane_bsphere_overlap(
                    shape_data_a,
                    shape_data_b,
                    pos_a,
                    pos_b,
                    quat_a,
                    quat_b,
                    bsphere_center_a,
                    bsphere_center_b,
                    overlap_radius_a,
                    overlap_radius_b,
                ):
                    continue

            # Compute pairwise gap sum for contact detection
            gap_a = shape_gap[shape_a]
            gap_b = shape_gap[shape_b]
            gap_sum = gap_a + gap_b

            # Find and write contacts using GJK/MPR
            wp.static(
                create_find_contacts(
                    writer_func,
                    support_func=support_func,
                    post_process_contact=post_process_contact,
                    speculative=speculative,
                )
            )(
                pos_a,
                pos_b,
                quat_a,
                quat_b,
                shape_data_a,
                shape_data_b,
                is_infinite_plane_a,
                is_infinite_plane_b,
                bsphere_radius_a,
                bsphere_radius_b,
                gap_sum,
                shape_a,
                shape_b,
                margin_offset_a,
                margin_offset_b,
                data_provider,
                writer_data,
            )

    return narrow_phase_kernel_gjk_mpr


@lru_cache
def create_narrow_phase_kernels_gjk_mpr_split(
    external_aabb: bool,
    writer_func: Any,
    support_func: Any = None,
    post_process_contact: Any = None,
    speculative: bool = False,
    warp_shared: bool = True,
):
    """Create graph-capturable MPR, GJK/refinement, and manifold work-queue kernels.

    Without ``warp_shared`` no pair is solved by a whole warp, and the
    refine kernel compiles only the per-lane refinement.
    """
    if support_func is None:
        support_func = support_map
    if post_process_contact is None:
        post_process_contact = post_process_axial_on_discrete_contact

    support_funcs = create_support_map_function(support_func, use_precomputed_center=True)
    solve_mpr = create_solve_mpr(
        support_func, _support_funcs=support_funcs, depth_certificate=create_solve_box_penetration
    )
    solve_gjk = create_solve_closest_distance(support_func, _support_funcs=support_funcs)
    # Warp-cooperative solvers handle one pair per warp: the many support
    # queries of a pair scan its hull vertices across all lanes.
    if warp_shared:
        warp_support = create_warp_cooperative_support(support_func)
        warp_support_funcs = create_support_map_function(warp_support, use_precomputed_center=True, roll_sides=True)
        warp_solve_mpr = create_solve_mpr(
            warp_support,
            _support_funcs=warp_support_funcs,
            depth_certificate=create_solve_box_penetration,
            _roll_sides=True,
        )
        warp_solve_gjk = create_solve_closest_distance(warp_support, _support_funcs=warp_support_funcs)
    else:
        warp_support, warp_solve_mpr, warp_solve_gjk = support_func, solve_mpr, solve_gjk
    prepare_pair = create_prepare_convex_pair(external_aabb, speculative)
    write_result = create_write_convex_query_result(
        support_func, writer_func, post_process_contact, use_precomputed_center=True
    )

    @wp.func
    def lane_zero_writer(contact_data: ContactData, writer_data: Any, output_index: int):
        # Every lane of a warp-cooperative pair builds the same contacts.
        if _warp_lane() == 0:
            writer_func(contact_data, writer_data, output_index)

    warp_write_result = create_write_convex_query_result(
        warp_support, lane_zero_writer, post_process_contact, use_precomputed_center=True
    )
    suffix = f"{external_aabb}_{writer_func.__name__}_{support_func.__name__}_{post_process_contact.__name__}_{speculative}_{warp_shared}"
    accelerated_support = support_func in (support_map_accelerated, support_map_lean_accelerated)
    provider_type = AcceleratedSupportMapDataProvider if accelerated_support else SupportMapDataProvider
    cooperative_provider_type = (
        CooperativeAcceleratedSupportMapDataProvider if accelerated_support else CooperativeSupportMapDataProvider
    )

    @wp.func
    def contact_template_for(query: ConvexPairQueryData, writer_data: Any) -> tuple[ContactData, bool]:
        """Return a pair's contact template and whether it keeps a single contact."""
        contact_template = ContactData()
        contact_template.radius_eff_a = query.radius_eff_a
        contact_template.radius_eff_b = query.radius_eff_b
        contact_template.margin_a = query.margin_a
        contact_template.margin_b = query.margin_b
        contact_template.shape_a = query.shape_a
        contact_template.shape_b = query.shape_b
        if wp.static(speculative):
            contact_template.gap_sum = writer_data.shape_gap[query.shape_a] + writer_data.shape_gap[query.shape_b]
        else:
            contact_template.gap_sum = query.rigid_gap
        contact_template.sort_sub_key = 0
        skip_multi_contact = (
            query.type_a == GeoType.SPHERE
            or query.type_b == GeoType.SPHERE
            or query.type_a == GeoType.ELLIPSOID
            or query.type_b == GeoType.ELLIPSOID
        )
        return contact_template, skip_multi_contact

    @wp.func
    def resolve_overlap(
        query: ConvexPairQueryData,
        provider: Any,
        pending: ConvexQueryResult,
        witnesses_valid: bool,
        lane: int,
    ) -> tuple[bool, wp.vec3, wp.vec3, wp.vec3, float]:
        """Refine a queued portal overlap.

        ``pending`` carries the portal result: its witnesses, or the retry
        seed in ``point_a`` when they are invalid, and its inflated depth in
        ``signed_distance``. With ``provider.scan_lanes`` above one, every
        lane of the warp must call this with the same pair.
        """
        resolved = False
        point_a = wp.vec3(0.0)
        point_b = wp.vec3(0.0)
        normal = wp.vec3(0.0)
        signed_distance = float(0.0)
        # Try a distance query for a near-touching invalid portal
        # before the heavier overlap recovery.
        separated_pair = not witnesses_valid and pending.signed_distance <= query.enlarge
        certificate_ready = False
        certificate_normal = wp.vec3(0.0)
        certificate_depth = float(0.0)
        # The box-hull certificate scans hull edges with the whole warp.
        if wp.static(warp_shared) and provider.scan_lanes > 1 and not separated_pair:
            certificate_ready, certificate_normal, certificate_depth = wp.static(
                warp_solve_mpr.cooperative_certificate
            )(
                query.geom_a,
                query.geom_b,
                query.relative_orientation_b,
                query.relative_position_b,
                provider,
                pending.normal,
                lane,
                provider.scan_lanes,
            )
        penetration = float(0.0)
        if separated_pair:
            resolved, point_a, point_b, normal, penetration = wp.static(warp_solve_mpr.separated_core)(
                query.geom_a,
                query.geom_b,
                query.relative_orientation_b,
                query.relative_position_b,
                query.enlarge,
                provider,
            )
        if not resolved:
            seed = pending.point_a
            if witnesses_valid:
                seed = wp.vec3(0.0)
            point_a, point_b, normal, penetration, resolved = wp.static(warp_solve_mpr.refine_core)(
                query.geom_a,
                query.geom_b,
                query.relative_orientation_b,
                query.relative_position_b,
                query.enlarge,
                provider,
                seed,
                pending.point_a,
                pending.point_b,
                pending.normal,
                pending.signed_distance,
                witnesses_valid,
                certificate_ready,
                certificate_normal,
                certificate_depth,
            )
        point_a -= normal * (0.5 * query.enlarge)
        point_b += normal * (0.5 * query.enlarge)
        signed_distance = -penetration + query.enlarge
        # Unresolved refinements follow the ordinary distance query.
        if not resolved:
            resolved = True
            _separated, point_a, point_b, normal, signed_distance = wp.static(warp_solve_gjk.core)(
                query.geom_a,
                query.geom_b,
                query.relative_orientation_b,
                query.relative_position_b,
                0.0,
                provider,
            )
        return resolved, point_a, point_b, normal, signed_distance

    kernel_module = f"narrow_phase_mpr_{suffix}"
    wp.set_module_options(WARP_DETERMINISM_OFF, module=kernel_module)

    @wp.kernel(enable_backward=False, module=kernel_module)
    def narrow_phase_mpr_kernel(
        candidate_pair: wp.array[wp.vec2i],
        candidate_pair_count: wp.array[int],
        shape_types: wp.array[int],
        shape_data: wp.array[wp.vec4],
        shape_transform: wp.array[wp.transform],
        shape_source: wp.array[wp.handle],
        shape_support_data: wp.array[wp.vec4i],
        support_lut: wp.array[int],
        support_vertex_offsets: wp.array[int],
        support_neighbors: wp.array[int],
        shape_gap: wp.array[float],
        shape_collision_radius: wp.array[float],
        shape_aabb_lower: wp.array[wp.vec3],
        shape_aabb_upper: wp.array[wp.vec3],
        shape_collision_aabb_lower: wp.array[wp.vec3],
        shape_collision_aabb_upper: wp.array[wp.vec3],
        shape_interior_point: wp.array[wp.vec3],
        total_num_threads: int,
        query_results: wp.array[ConvexQueryResult],
        gjk_work_items: wp.array[int],
        gjk_work_count: wp.array[int],
        manifold_work_items: wp.array[int],
        manifold_work_count: wp.array[int],
    ):
        tid = wp.tid()
        num_work_items = wp.min(query_results.shape[0], wp.min(candidate_pair.shape[0], candidate_pair_count[0]))
        block_dim = wp.block_dim()
        num_blocks = total_num_threads // block_dim
        if num_work_items >= _DENSE_GJK_PAIR_COUNT_THRESHOLD:
            # Pack queries into full blocks while retaining enough independent
            # blocks to hide latency on smaller queues, including one-warp
            # blocks for accelerated support.
            packed_blocks = wp.max(num_blocks // 4, (num_work_items + block_dim - 1) // block_dim)
            num_blocks = wp.min(num_blocks, packed_blocks)
        block_index = tid // block_dim
        if block_index >= num_blocks:
            return
        lane = tid - block_index * block_dim
        items_per_block = (num_work_items + num_blocks - 1) // num_blocks
        block_start = block_index * items_per_block

        for local_index in range(lane, items_per_block, block_dim):
            pair_index = block_start + local_index
            valid = pair_index < num_work_items
            query = ConvexPairQueryData()
            if valid:
                valid, query = wp.static(prepare_pair)(
                    candidate_pair[pair_index],
                    shape_types,
                    shape_data,
                    shape_transform,
                    shape_source,
                    shape_gap,
                    shape_collision_radius,
                    shape_aabb_lower,
                    shape_aabb_upper,
                    shape_collision_aabb_lower,
                    shape_collision_aabb_upper,
                    shape_interior_point,
                )

            needs_gjk = False
            needs_refine = False
            refine_item = pair_index
            needs_manifold = False
            if valid:
                provider = provider_type()
                provider.shape_support_data = shape_support_data
                provider.support_neighbors = support_neighbors
                if wp.static(accelerated_support):
                    provider.support_lut = support_lut
                    provider.support_vertex_offsets = support_vertex_offsets
                collision, point_a, point_b, normal, penetration, seed, witnesses_valid = wp.static(
                    solve_mpr.portal_core
                )(
                    query.geom_a,
                    query.geom_b,
                    query.relative_orientation_b,
                    query.relative_position_b,
                    query.enlarge,
                    provider,
                    wp.vec3(0.0),
                )
                refine_portal = False
                if collision:
                    if query.type_a != GeoType.PLANE and query.type_b != GeoType.PLANE:
                        query.geom_a.bounds_half = _penetration_bounds_half(
                            query.shape_a,
                            query.type_a,
                            shape_data,
                            shape_collision_aabb_lower,
                            shape_collision_aabb_upper,
                            query.geom_a.center,
                        )
                        query.geom_b.bounds_half = _penetration_bounds_half(
                            query.shape_b,
                            query.type_b,
                            shape_data,
                            shape_collision_aabb_lower,
                            shape_collision_aabb_upper,
                            query.geom_b.center,
                        )
                    refine_portal = wp.static(solve_mpr.needs_refine)(
                        query.geom_a,
                        query.geom_b,
                        query.relative_orientation_b,
                        query.relative_position_b,
                        query.enlarge,
                        penetration,
                        witnesses_valid,
                    )
                if collision and (not witnesses_valid or refine_portal):
                    # Queue confirmed overlaps from the back of the same array,
                    # keeping both passes compact without another work buffer.
                    result = ConvexQueryResult()
                    # Provisional fields carry the portal result, or the retry
                    # seed when its witnesses are invalid; refinement overwrites
                    # them before the manifold pass.
                    result.point_a = point_a
                    result.point_b = point_b
                    if not witnesses_valid:
                        result.point_a = seed
                    result.normal = normal
                    result.signed_distance = penetration
                    query_results[pair_index] = result
                    needs_refine = True
                    # Negative entries mark valid witnesses awaiting certification.
                    if witnesses_valid:
                        refine_item = -1 - pair_index
                elif collision:
                    signed_distance = -penetration + query.enlarge
                    if signed_distance <= query.contact_threshold:
                        half_enlarge = 0.5 * query.enlarge
                        result = ConvexQueryResult()
                        result.point_a = point_a - normal * half_enlarge
                        result.point_b = point_b + normal * half_enlarge
                        result.normal = normal
                        result.signed_distance = signed_distance
                        query_results[pair_index] = result
                        needs_manifold = True
                else:
                    needs_gjk = True

            _append_work_index_compacted(needs_gjk, pair_index, gjk_work_items, gjk_work_count)
            _append_work_index_compacted(needs_refine, refine_item, gjk_work_items, gjk_work_count, True)
            _append_work_index_compacted(needs_manifold, pair_index, manifold_work_items, manifold_work_count)

    warp_kernel_module = f"narrow_phase_warp_{suffix}"
    wp.set_module_options(WARP_DETERMINISM_OFF, module=warp_kernel_module)

    @wp.kernel(enable_backward=False, module=warp_kernel_module)
    def narrow_phase_warp_kernel(
        candidate_pair: wp.array[wp.vec2i],
        candidate_pair_count: wp.array[int],
        shape_types: wp.array[int],
        shape_data: wp.array[wp.vec4],
        shape_transform: wp.array[wp.transform],
        shape_source: wp.array[wp.handle],
        shape_support_data: wp.array[wp.vec4i],
        support_lut: wp.array[int],
        support_vertex_offsets: wp.array[int],
        support_neighbors: wp.array[int],
        shape_gap: wp.array[float],
        shape_collision_radius: wp.array[float],
        shape_aabb_lower: wp.array[wp.vec3],
        shape_aabb_upper: wp.array[wp.vec3],
        shape_collision_aabb_lower: wp.array[wp.vec3],
        shape_collision_aabb_upper: wp.array[wp.vec3],
        shape_interior_point: wp.array[wp.vec3],
        total_num_threads: int,
        writer_data: Any,
    ):
        # One pair per warp: every lane shares the pair's support scans.
        tid = wp.tid()
        lanes = wp.block_dim()
        lane = tid % lanes
        num_work_items = wp.min(candidate_pair.shape[0], candidate_pair_count[0])
        for pair_index in range(tid / lanes, num_work_items, total_num_threads / lanes):
            pair = candidate_pair[pair_index]
            # The fused kernel solves the other pairs, one per thread.
            if pair[0] < 0 or pair[1] < 0 or not _warp_shared_pair(pair[0], pair[1], shape_types, shape_source):
                continue
            valid, query = wp.static(prepare_pair)(
                pair,
                shape_types,
                shape_data,
                shape_transform,
                shape_source,
                shape_gap,
                shape_collision_radius,
                shape_aabb_lower,
                shape_aabb_upper,
                shape_collision_aabb_lower,
                shape_collision_aabb_upper,
                shape_interior_point,
            )
            if valid:
                provider = cooperative_provider_type()
                provider.shape_support_data = shape_support_data
                provider.support_neighbors = support_neighbors
                provider.scan_lanes = lanes
                if wp.static(accelerated_support):
                    provider.support_lut = support_lut
                    provider.support_vertex_offsets = support_vertex_offsets
                point_a = wp.vec3(0.0)
                point_b = wp.vec3(0.0)
                normal = wp.vec3(0.0)
                resolved = False
                signed_distance = float(0.0)
                collision, point_a, point_b, normal, penetration, seed, witnesses_valid = wp.static(
                    warp_solve_mpr.portal_core
                )(
                    query.geom_a,
                    query.geom_b,
                    query.relative_orientation_b,
                    query.relative_position_b,
                    query.enlarge,
                    provider,
                    wp.vec3(0.0),
                )
                if collision:
                    query.geom_a.bounds_half = _penetration_bounds_half(
                        query.shape_a,
                        query.type_a,
                        shape_data,
                        shape_collision_aabb_lower,
                        shape_collision_aabb_upper,
                        query.geom_a.center,
                    )
                    query.geom_b.bounds_half = _penetration_bounds_half(
                        query.shape_b,
                        query.type_b,
                        shape_data,
                        shape_collision_aabb_lower,
                        shape_collision_aabb_upper,
                        query.geom_b.center,
                    )
                    refine_portal = wp.static(warp_solve_mpr.needs_refine)(
                        query.geom_a,
                        query.geom_b,
                        query.relative_orientation_b,
                        query.relative_position_b,
                        query.enlarge,
                        penetration,
                        witnesses_valid,
                    )
                    if not witnesses_valid or refine_portal:
                        pending = ConvexQueryResult()
                        pending.point_a = point_a
                        pending.point_b = point_b
                        if not witnesses_valid:
                            pending.point_a = seed
                        pending.normal = normal
                        pending.signed_distance = penetration
                        resolved, point_a, point_b, normal, signed_distance = resolve_overlap(
                            query, provider, pending, witnesses_valid, lane
                        )
                    else:
                        resolved = True
                        half_enlarge = 0.5 * query.enlarge
                        point_a = point_a - normal * half_enlarge
                        point_b = point_b + normal * half_enlarge
                        signed_distance = -penetration + query.enlarge
                else:
                    # Pairs whose support-plane bound clears the contact
                    # threshold stop early and keep no contact.
                    resolved = True
                    _separated, point_a, point_b, normal, signed_distance = wp.static(warp_solve_gjk.core)(
                        query.geom_a,
                        query.geom_b,
                        query.relative_orientation_b,
                        query.relative_position_b,
                        0.0,
                        provider,
                        max_dist=gjk_separation_cutoff(query.contact_threshold, query.position_a, query.position_b),
                    )
                if resolved:
                    result = ConvexQueryResult()
                    result.point_a = point_a
                    result.point_b = point_b
                    result.normal = normal
                    result.signed_distance = signed_distance
                    contact_template, skip_multi_contact = contact_template_for(query, writer_data)
                    # As in the fused kernel, the writer's gap check decides
                    # whether a single contact beyond the threshold is kept.
                    skip_multi_contact = skip_multi_contact or signed_distance > query.contact_threshold
                    wp.static(warp_write_result)(
                        query.geom_a,
                        query.geom_b,
                        query.orientation_a,
                        query.orientation_b,
                        query.position_a,
                        query.position_b,
                        query.relative_orientation_b,
                        query.relative_position_b,
                        result,
                        provider,
                        skip_multi_contact,
                        writer_data,
                        contact_template,
                    )

    def create_solve_queued_pair(refine_overlap: bool):
        @wp.func
        def solve_queued_pair(
            pair_index: int,
            witnesses_valid: bool,
            lane: int,
            lanes: int,
            candidate_pair: wp.array[wp.vec2i],
            shape_types: wp.array[int],
            shape_data: wp.array[wp.vec4],
            shape_transform: wp.array[wp.transform],
            shape_source: wp.array[wp.handle],
            shape_support_data: wp.array[wp.vec4i],
            support_lut: wp.array[int],
            support_vertex_offsets: wp.array[int],
            support_neighbors: wp.array[int],
            shape_gap: wp.array[float],
            shape_collision_radius: wp.array[float],
            shape_aabb_lower: wp.array[wp.vec3],
            shape_aabb_upper: wp.array[wp.vec3],
            shape_collision_aabb_lower: wp.array[wp.vec3],
            shape_collision_aabb_upper: wp.array[wp.vec3],
            shape_interior_point: wp.array[wp.vec3],
            query_results: wp.array[ConvexQueryResult],
            manifold_work_items: wp.array[int],
            manifold_work_count: wp.array[int],
        ):
            """Solve a queued distance query or overlap refinement and queue its manifold.

            ``lanes`` warp lanes share the refinement's hull scans; each of
            them calls this with the same pair.
            """
            valid, query = wp.static(prepare_pair)(
                candidate_pair[pair_index],
                shape_types,
                shape_data,
                shape_transform,
                shape_source,
                shape_gap,
                shape_collision_radius,
                shape_aabb_lower,
                shape_aabb_upper,
                shape_collision_aabb_lower,
                shape_collision_aabb_upper,
                shape_interior_point,
            )
            needs_manifold = False
            if valid:
                provider = cooperative_provider_type()
                provider.shape_support_data = shape_support_data
                provider.support_neighbors = support_neighbors
                provider.scan_lanes = lanes
                if query.type_a != GeoType.PLANE and query.type_b != GeoType.PLANE:
                    query.geom_a.bounds_half = _penetration_bounds_half(
                        query.shape_a,
                        query.type_a,
                        shape_data,
                        shape_collision_aabb_lower,
                        shape_collision_aabb_upper,
                        query.geom_a.center,
                    )
                    query.geom_b.bounds_half = _penetration_bounds_half(
                        query.shape_b,
                        query.type_b,
                        shape_data,
                        shape_collision_aabb_lower,
                        shape_collision_aabb_upper,
                        query.geom_b.center,
                    )
                if wp.static(accelerated_support):
                    provider.support_lut = support_lut
                    provider.support_vertex_offsets = support_vertex_offsets
                resolved = False
                point_a = wp.vec3(0.0)
                point_b = wp.vec3(0.0)
                normal = wp.vec3(0.0)
                signed_distance = float(0.0)
                if wp.static(refine_overlap):
                    resolved, point_a, point_b, normal, signed_distance = resolve_overlap(
                        query, provider, query_results[pair_index], witnesses_valid, lane
                    )
                else:
                    resolved = True
                    _separated, point_a, point_b, normal, signed_distance = wp.static(solve_gjk.core)(
                        query.geom_a,
                        query.geom_b,
                        query.relative_orientation_b,
                        query.relative_position_b,
                        0.0,
                        provider,
                    )
                if resolved and signed_distance <= query.contact_threshold and lane == 0:
                    result = ConvexQueryResult()
                    result.point_a = point_a
                    result.point_b = point_b
                    result.normal = normal
                    result.signed_distance = signed_distance
                    query_results[pair_index] = result
                    needs_manifold = True
            _append_work_index_compacted(needs_manifold, pair_index, manifold_work_items, manifold_work_count)

        return solve_queued_pair

    solve_queued_distance = create_solve_queued_pair(False)
    refine_queued_pair = create_solve_queued_pair(True)

    def create_distance_kernel(refine_overlap: bool):
        shared_pairs_per_warp = (
            _REFINE_ACCELERATED_PAIRS_PER_WARP if accelerated_support else _REFINE_SHARED_PAIRS_PER_WARP
        )
        # Compile refinement separately: its retries and raycast would raise
        # register pressure for every ordinary separated GJK query.
        kernel_module = f"narrow_phase_gjk_{suffix}_{refine_overlap}"
        wp.set_module_options(WARP_DETERMINISM_OFF, module=kernel_module)

        @wp.kernel(enable_backward=False, module=kernel_module)
        def narrow_phase_gjk_kernel(
            candidate_pair: wp.array[wp.vec2i],
            shape_types: wp.array[int],
            shape_data: wp.array[wp.vec4],
            shape_transform: wp.array[wp.transform],
            shape_source: wp.array[wp.handle],
            shape_support_data: wp.array[wp.vec4i],
            support_lut: wp.array[int],
            support_vertex_offsets: wp.array[int],
            support_neighbors: wp.array[int],
            shape_gap: wp.array[float],
            shape_collision_radius: wp.array[float],
            shape_aabb_lower: wp.array[wp.vec3],
            shape_aabb_upper: wp.array[wp.vec3],
            shape_collision_aabb_lower: wp.array[wp.vec3],
            shape_collision_aabb_upper: wp.array[wp.vec3],
            shape_interior_point: wp.array[wp.vec3],
            total_num_threads: int,
            query_results: wp.array[ConvexQueryResult],
            gjk_work_items: wp.array[int],
            gjk_work_count: wp.array[int],
            manifold_work_items: wp.array[int],
            manifold_work_count: wp.array[int],
        ):
            tid = wp.tid()
            # Separated queries fill the front of the queue and overlap
            # refinements the back.
            num_distance = wp.min(gjk_work_items.shape[0], gjk_work_count[0])
            if wp.static(not refine_overlap):
                for work_index in range(tid, num_distance, total_num_threads):
                    solve_queued_distance(
                        gjk_work_items[work_index],
                        False,
                        0,
                        1,
                        candidate_pair,
                        shape_types,
                        shape_data,
                        shape_transform,
                        shape_source,
                        shape_support_data,
                        support_lut,
                        support_vertex_offsets,
                        support_neighbors,
                        shape_gap,
                        shape_collision_radius,
                        shape_aabb_lower,
                        shape_aabb_upper,
                        shape_collision_aabb_lower,
                        shape_collision_aabb_upper,
                        shape_interior_point,
                        query_results,
                        manifold_work_items,
                        manifold_work_count,
                    )
            else:
                # A refinement is a long serial chain of support queries, and
                # refinements diverge from each other. A short queue leaves
                # most lanes idle, so each warp (a one-warp block) takes a
                # group of queued refinements, sized to spread the queue over
                # all warps with at most one per lane. The whole warp solves
                # the group's pairs with a warp-sized hull (see
                # _warp_sized_hull) one by one, sharing every hull query; then each lane solves its own other pair.
                # Sharing repeats all other work on every lane, so a long
                # queue, more than shared_pairs_per_warp per warp,
                # takes 32 pairs per warp, one per lane. One call serves all
                # cases, so the refinement code is compiled once.
                num_work_items = wp.min(gjk_work_items.shape[0] - num_distance, gjk_work_count[1])
                lane = tid % _WARP_PAIR_BLOCK_DIM
                num_warps = total_num_threads / _WARP_PAIR_BLOCK_DIM
                shared = wp.static(warp_shared) and num_work_items <= wp.static(shared_pairs_per_warp) * num_warps
                group_size = _WARP_PAIR_BLOCK_DIM
                if shared:
                    group_size = wp.clamp((num_work_items + num_warps - 1) / num_warps, 1, _WARP_PAIR_BLOCK_DIM)
                group_start = (tid / _WARP_PAIR_BLOCK_DIM) * group_size
                for group in range(group_start, num_work_items, num_warps * group_size):
                    own_pair = int(-1)
                    own_witnesses = int(0)
                    own_hull = int(0)
                    if lane < group_size and group + lane < num_work_items:
                        own_pair = gjk_work_items[gjk_work_items.shape[0] - 1 - group - lane]
                        # Negative entries mark valid witnesses awaiting certification.
                        if own_pair < 0:
                            own_pair = -1 - own_pair
                            own_witnesses = 1
                        pair = candidate_pair[own_pair]
                        # A queued plane pair needs a full refinement too.
                        hull = _warp_sized_hull(pair[0], shape_types, shape_source) or _warp_sized_hull(
                            pair[1], shape_types, shape_source
                        )
                        if wp.static(warp_shared) and shared and hull:
                            own_hull = 1
                    hull_lanes = _warp_ballot(own_hull)
                    # Steps 0-31 solve the hull pair of that lane with the
                    # whole warp; the last step solves each lane's own pair.
                    # Without warp sharing only the last step remains.
                    for step in range(wp.static(0 if warp_shared else _WARP_PAIR_BLOCK_DIM), _WARP_PAIR_BLOCK_DIM + 1):
                        pair_index = int(-1)
                        witnesses_valid = False
                        scan_lane = int(0)
                        scan_lanes = int(1)
                        if step < _WARP_PAIR_BLOCK_DIM:
                            if ((hull_lanes >> step) & 1) != 0:
                                pair_index = _warp_shuffle(own_pair, step)
                                witnesses_valid = _warp_shuffle(own_witnesses, step) != 0
                                scan_lane = lane
                                scan_lanes = _WARP_PAIR_BLOCK_DIM
                        elif own_hull == 0:
                            pair_index = own_pair
                            witnesses_valid = own_witnesses != 0
                        if pair_index >= 0:
                            refine_queued_pair(
                                pair_index,
                                witnesses_valid,
                                scan_lane,
                                scan_lanes,
                                candidate_pair,
                                shape_types,
                                shape_data,
                                shape_transform,
                                shape_source,
                                shape_support_data,
                                support_lut,
                                support_vertex_offsets,
                                support_neighbors,
                                shape_gap,
                                shape_collision_radius,
                                shape_aabb_lower,
                                shape_aabb_upper,
                                shape_collision_aabb_lower,
                                shape_collision_aabb_upper,
                                shape_interior_point,
                                query_results,
                                manifold_work_items,
                                manifold_work_count,
                            )

        return narrow_phase_gjk_kernel

    narrow_phase_gjk_kernel = create_distance_kernel(False)
    narrow_phase_refine_kernel = create_distance_kernel(True)

    kernel_module = f"narrow_phase_manifold_{suffix}"
    wp.set_module_options(WARP_DETERMINISM_OFF, module=kernel_module)

    @wp.kernel(enable_backward=False, module=kernel_module)
    def narrow_phase_manifold_kernel(
        candidate_pair: wp.array[wp.vec2i],
        shape_types: wp.array[int],
        shape_data: wp.array[wp.vec4],
        shape_transform: wp.array[wp.transform],
        shape_source: wp.array[wp.handle],
        shape_support_data: wp.array[wp.vec4i],
        support_lut: wp.array[int],
        support_vertex_offsets: wp.array[int],
        support_neighbors: wp.array[int],
        shape_gap: wp.array[float],
        shape_collision_radius: wp.array[float],
        shape_aabb_lower: wp.array[wp.vec3],
        shape_aabb_upper: wp.array[wp.vec3],
        shape_collision_aabb_lower: wp.array[wp.vec3],
        shape_collision_aabb_upper: wp.array[wp.vec3],
        shape_interior_point: wp.array[wp.vec3],
        writer_data: Any,
        total_num_threads: int,
        query_results: wp.array[ConvexQueryResult],
        manifold_work_items: wp.array[int],
        manifold_work_count: wp.array[int],
    ):
        tid = wp.tid()
        num_work_items = wp.min(manifold_work_items.shape[0], manifold_work_count[0])
        for work_index in range(tid, num_work_items, total_num_threads):
            pair_index = manifold_work_items[work_index]
            valid, query = wp.static(prepare_pair)(
                candidate_pair[pair_index],
                shape_types,
                shape_data,
                shape_transform,
                shape_source,
                shape_gap,
                shape_collision_radius,
                shape_aabb_lower,
                shape_aabb_upper,
                shape_collision_aabb_lower,
                shape_collision_aabb_upper,
                shape_interior_point,
            )
            if not valid:
                continue

            contact_template, skip_multi_contact = contact_template_for(query, writer_data)
            provider = provider_type()
            provider.shape_support_data = shape_support_data
            provider.support_neighbors = support_neighbors
            if wp.static(accelerated_support):
                provider.support_lut = support_lut
                provider.support_vertex_offsets = support_vertex_offsets
            wp.static(write_result)(
                query.geom_a,
                query.geom_b,
                query.orientation_a,
                query.orientation_b,
                query.position_a,
                query.position_b,
                query.relative_orientation_b,
                query.relative_position_b,
                query_results[pair_index],
                provider,
                skip_multi_contact,
                writer_data,
                contact_template,
            )

    return (
        narrow_phase_mpr_kernel,
        narrow_phase_gjk_kernel,
        narrow_phase_refine_kernel,
        narrow_phase_manifold_kernel,
        narrow_phase_warp_kernel,
    )


@lru_cache
def create_prepare_heightfield_recovery_kernel(accelerated: bool):
    """Create the query that caches one recovery direction per heightfield/convex pair."""
    support = support_map_accelerated if accelerated else support_map
    provider_type = AcceleratedSupportMapDataProvider if accelerated else SupportMapDataProvider
    prepare = create_heightfield_recovery_prepare(support)

    @wp.kernel(enable_backward=False, module="unique")
    def prepare_heightfield_recovery_kernel(
        shape_types: wp.array[int],
        shape_data: wp.array[wp.vec4],
        shape_transform: wp.array[wp.transform],
        shape_source: wp.array[wp.handle],
        shape_support_data: wp.array[wp.vec4i],
        support_lut: wp.array[int],
        support_vertex_offsets: wp.array[int],
        support_neighbors: wp.array[int],
        shape_interior_point: wp.array[wp.vec3],
        shape_heightfield_index: wp.array[int],
        heightfield_data: wp.array[HeightfieldData],
        elevations: wp.array[float],
        pairs: wp.array[wp.vec2i],
        pair_count: wp.array[int],
        recovery: wp.array[HeightfieldRecovery],
        total_threads: int,
    ):
        for i in range(wp.tid(), wp.min(pair_count[0], pairs.shape[0]), total_threads):
            pair = pairs[i]
            if shape_types[pair[0]] != GeoType.HFIELD:
                continue
            position, rotation, shape, _scale, _margin = extract_shape_data(
                pair[1], shape_transform, shape_types, shape_data, shape_source
            )
            if shape.shape_type == GeoType.CONVEX_MESH:
                shape.center = shape_interior_point[pair[1]]
            provider = provider_type()
            provider.shape_support_data = shape_support_data
            provider.support_neighbors = support_neighbors
            if wp.static(accelerated):
                provider.support_lut = support_lut
                provider.support_vertex_offsets = support_vertex_offsets
            recovery[i] = wp.static(prepare)(
                shape,
                heightfield_data[shape_heightfield_index[pair[0]]],
                elevations,
                shape_transform[pair[0]],
                position,
                rotation,
                provider,
            )

    return prepare_heightfield_recovery_kernel


@wp.kernel(enable_backward=False)
def narrow_phase_find_heightfield_triangle_overlaps_kernel(
    shape_types: wp.array[int],
    shape_transform: wp.array[wp.transform],
    shape_gap: wp.array[float],
    shape_data: wp.array[wp.vec4],
    shape_collision_aabb_lower: wp.array[wp.vec3],
    shape_collision_aabb_upper: wp.array[wp.vec3],
    shape_heightfield_index: wp.array[wp.int32],
    heightfield_data: wp.array[HeightfieldData],
    heightfield_elevations: wp.array[wp.float32],
    shape_pairs: wp.array[wp.vec2i],
    shape_pairs_count: wp.array[int],
    shape_world: wp.array[int],
    world_count: int,
    triangle_pair_overflow_flag: wp.uint32,
    total_num_threads: int,
    # outputs
    triangle_pairs: wp.array[wp.vec3i],
    triangle_pairs_count: wp.array[int],
    triangle_pair_indices: wp.array[int],
    failure_flags: wp.array[wp.uint32],
):
    """Find heightfield triangles that overlap with a convex shape, one pair per thread.

    Used when the scene has heightfields but no meshes: every pair in
    ``shape_pairs`` is then a heightfield pair, whose cell enumeration is
    serial, so packing pairs into every lane avoids the idle lanes of the
    tiled mesh BVH launch.
    """
    for i in range(wp.tid(), shape_pairs_count[0], total_num_threads):
        pair = shape_pairs[i]
        hfd = heightfield_data[shape_heightfield_index[pair[0]]]
        if heightfield_vs_convex_midphase(
            pair[0],
            pair[1],
            hfd,
            heightfield_elevations,
            shape_transform,
            shape_collision_aabb_lower,
            shape_collision_aabb_upper,
            shape_data,
            shape_gap,
            triangle_pairs,
            triangle_pairs_count,
            # A plane's cached local AABB does not bound its surface.
            shape_types[pair[1]] != GeoType.PLANE,
            i,
            triangle_pair_indices,
        ):
            _record_shape_pair_failure(
                pair[0], pair[1], shape_world, world_count, triangle_pair_overflow_flag, failure_flags
            )


@wp.kernel(enable_backward=False)
def compute_shape_interior_points_kernel(
    shape_types: wp.array[int],
    shape_data: wp.array[wp.vec4],
    shape_source: wp.array[wp.handle],
    # outputs
    shape_interior_point: wp.array[wp.vec3],
):
    """Store an interior point of each shape in its scaled local frame.

    Primitive origins are interior. A convex hull's origin and AABB center can
    both lie outside it, so hulls use their volume centroid instead.
    """
    shape = wp.tid()
    point = wp.vec3(0.0, 0.0, 0.0)
    if shape_types[shape] == GeoType.CONVEX_MESH:
        data = shape_data[shape]
        point = convex_mesh_interior_point(shape_source[shape], wp.vec3(data[0], data[1], data[2]))
    shape_interior_point[shape] = point


@lru_cache
def _create_find_mesh_triangle_overlaps_kernel(narrow_ratio: int, deferred: bool = False):
    """Create the mesh/heightfield-vs-convex midphase kernel.

    Use a wide block per query for short queues. When the narrow launch
    has a warp for every pair, it processes the full queue directly.
    For longer queues, one thread starts each query and the warp kernel
    processes only the heavy queries deferred by those threads.
    Heightfield-only scenes have no deferred kernel.
    """
    per_thread = narrow_ratio > 0 and not deferred

    kernel_module = f"narrow_phase_mesh_overlaps_{narrow_ratio}_{int(deferred)}"
    wp.set_module_options(WARP_DETERMINISM_OFF, module=kernel_module)

    @wp.kernel(enable_backward=False, module=kernel_module)
    def narrow_phase_find_mesh_triangle_overlaps_kernel(
        shape_types: wp.array[int],
        shape_transform: wp.array[wp.transform],
        shape_source: wp.array[wp.handle],
        shape_gap: wp.array[float],  # Per-shape contact gaps
        shape_data: wp.array[wp.vec4],  # Shape data (scale xyz, margin w)
        shape_collision_radius: wp.array[float],
        shape_collision_aabb_lower: wp.array[wp.vec3],  # Local-space AABB lower bounds
        shape_collision_aabb_upper: wp.array[wp.vec3],  # Local-space AABB upper bounds
        shape_interior_point: wp.array[wp.vec3],  # Local interior points for back-face culling
        shape_heightfield_index: wp.array[wp.int32],
        heightfield_data: wp.array[HeightfieldData],
        heightfield_elevations: wp.array[wp.float32],
        shape_pairs_mesh: wp.array[wp.vec2i],
        shape_pairs_mesh_count: wp.array[int],
        shape_world: wp.array[int],
        world_count: int,
        triangle_pair_overflow_flag: wp.uint32,
        total_num_threads: int,
        # Mesh pair indices the per-thread kernel leaves for the deferred kernel
        deferred_pairs: wp.array[int],
        deferred_pairs_count: wp.array[int],
        # outputs
        triangle_pairs: wp.array[wp.vec3i],  # (shape_a, shape_b, triangle_idx)
        triangle_pairs_count: wp.array[int],
        triangle_pair_indices: wp.array[int],
        failure_flags: wp.array[wp.uint32],
    ):
        """Find triangles that overlap with a convex shape for mesh and heightfield pairs.

        For mesh pairs, uses a tiled BVH query. For heightfield pairs, projects the
        convex shape's bounding sphere onto the heightfield grid and emits triangle
        pairs for each overlapping cell.

        Outputs triples of ``(mesh_or_hfield_shape, other_shape, triangle_idx)``.
        """
        tid, j = wp.tid()
        stride = total_num_threads
        if wp.static(per_thread):
            tid = tid * wp.block_dim() + j
            stride = total_num_threads * wp.block_dim()

        num_mesh_pairs = shape_pairs_mesh_count[0]
        use_deferred_pairs = num_mesh_pairs > total_num_threads
        if wp.static(narrow_ratio == 0):
            if wp.block_dim() > _MIDPHASE_NARROW_TILE_SIZE and num_mesh_pairs > total_num_threads:
                return
        else:
            if num_mesh_pairs <= total_num_threads // narrow_ratio:
                return
            # When each pair has its own warp, skip the preliminary serial walk.
            if wp.static(deferred):
                if use_deferred_pairs:
                    num_mesh_pairs = wp.min(deferred_pairs_count[0], deferred_pairs.shape[0])
            elif deferred_pairs.shape[0] > 0 and not use_deferred_pairs:
                return

        for k in range(tid, num_mesh_pairs, stride):
            i = k
            if wp.static(deferred):
                if use_deferred_pairs:
                    i = deferred_pairs[k]
            pair = shape_pairs_mesh[i]
            shape_a = pair[0]
            shape_b = pair[1]

            type_a = shape_types[shape_a]
            type_b = shape_types[shape_b]

            # -----------------------------------------------------------------
            # Heightfield-vs-convex midphase (grid cell lookup)
            # Pairs are normalized so the heightfield is always shape_a.
            # -----------------------------------------------------------------
            if type_a == GeoType.HFIELD:
                # Only run on j==0; the j dimension is for tiled BVH queries (mesh only).
                if j != 0 and not wp.static(per_thread):
                    continue
                hfd = heightfield_data[shape_heightfield_index[shape_a]]
                if heightfield_vs_convex_midphase(
                    shape_a,
                    shape_b,
                    hfd,
                    heightfield_elevations,
                    shape_transform,
                    shape_collision_aabb_lower,
                    shape_collision_aabb_upper,
                    shape_data,
                    shape_gap,
                    triangle_pairs,
                    triangle_pairs_count,
                    # A plane's cached local AABB does not bound its surface.
                    type_b != GeoType.PLANE,
                    i,
                    triangle_pair_indices,
                ):
                    _record_shape_pair_failure(
                        shape_a, shape_b, shape_world, world_count, triangle_pair_overflow_flag, failure_flags
                    )
                continue

            # -----------------------------------------------------------------
            # Mesh-vs-convex midphase (BVH query)
            # -----------------------------------------------------------------
            mesh_shape = -1
            non_mesh_shape = -1

            if type_a == GeoType.MESH and type_b != GeoType.MESH:
                mesh_shape = shape_a
                non_mesh_shape = shape_b
            elif type_b == GeoType.MESH and type_a != GeoType.MESH:
                mesh_shape = shape_b
                non_mesh_shape = shape_a
            else:
                # Mesh-mesh collision not supported in this path
                continue

            # Skip shapes without a backing mesh.
            mesh_id = shape_source[mesh_shape]
            if not mesh_id:
                continue

            # Get mesh world transform
            X_mesh_ws = shape_transform[mesh_shape]

            # Get non-mesh shape world transform
            X_ws = shape_transform[non_mesh_shape]

            # Use the same margin+gap shell for triangle candidates that the
            # narrow phase uses when accepting contacts.
            gap_non_mesh = shape_gap[non_mesh_shape]
            gap_mesh = shape_gap[mesh_shape]
            gap_sum = gap_non_mesh + gap_mesh
            margin_non_mesh = shape_data[non_mesh_shape][3]
            margin_mesh = shape_data[mesh_shape][3]
            contact_threshold = gap_sum + margin_non_mesh + margin_mesh

            if wp.static(per_thread):
                status = mesh_vs_convex_midphase_thread(
                    mesh_shape,
                    non_mesh_shape,
                    X_mesh_ws,
                    X_ws,
                    mesh_id,
                    shape_types,
                    shape_data,
                    shape_source,
                    contact_threshold,
                    shape_interior_point[non_mesh_shape],
                    triangle_pairs,
                    triangle_pairs_count,
                )
                if status == 1:
                    slot = wp.atomic_add(deferred_pairs_count, 0, 1)
                    if slot < deferred_pairs.shape[0]:
                        deferred_pairs[slot] = i
                elif status == 2:
                    _record_shape_pair_failure(
                        mesh_shape,
                        non_mesh_shape,
                        shape_world,
                        world_count,
                        triangle_pair_overflow_flag,
                        failure_flags,
                    )
            else:
                # Call mesh_vs_convex_midphase with the shape_data and pair contact threshold.
                if mesh_vs_convex_midphase(
                    j,
                    mesh_shape,
                    non_mesh_shape,
                    X_mesh_ws,
                    X_ws,
                    mesh_id,
                    shape_types,
                    shape_data,
                    shape_source,
                    contact_threshold,
                    shape_interior_point[non_mesh_shape],
                    triangle_pairs,
                    triangle_pairs_count,
                ):
                    _record_shape_pair_failure(
                        mesh_shape,
                        non_mesh_shape,
                        shape_world,
                        world_count,
                        triangle_pair_overflow_flag,
                        failure_flags,
                    )

    return narrow_phase_find_mesh_triangle_overlaps_kernel


narrow_phase_find_mesh_triangle_overlaps_kernel = _create_find_mesh_triangle_overlaps_kernel(0)


@lru_cache
def create_narrow_phase_process_mesh_triangle_contacts_kernel(
    writer_func: Any,
    convex_support_acceleration: bool = False,
):
    _module = f"narrow_phase_mesh_tri_{writer_func.__name__}_{convex_support_acceleration}"
    support_func = support_map_accelerated if convex_support_acceleration else support_map
    provider_type = AcceleratedSupportMapDataProvider if convex_support_acceleration else SupportMapDataProvider
    compute_contacts = create_compute_gjk_mpr_contacts(
        writer_func,
        support_func=support_func,
        use_precomputed_center=True,
        penetration_refiner=create_triangle_prism_penetration_refiner(support_func),
        resolve_triangle_seams=True,
    )
    recover_heightfield = create_heightfield_recovery(support_func, writer_func)

    wp.set_module_options(WARP_DETERMINISM_OFF, module=_module)

    @wp.kernel(enable_backward=False, module=_module)
    def narrow_phase_process_mesh_triangle_contacts_kernel(
        shape_types: wp.array[int],
        shape_data: wp.array[wp.vec4],
        shape_transform: wp.array[wp.transform],
        shape_source: wp.array[wp.handle],
        shape_support_data: wp.array[wp.vec4i],
        support_lut: wp.array[int],
        support_vertex_offsets: wp.array[int],
        support_neighbors: wp.array[int],
        shape_interior_point: wp.array[wp.vec3],
        shape_gap: wp.array[float],  # Per-shape contact gaps
        shape_heightfield_index: wp.array[wp.int32],
        heightfield_data: wp.array[HeightfieldData],
        heightfield_elevations: wp.array[wp.float32],
        triangle_pairs: wp.array[wp.vec3i],
        triangle_pairs_count: wp.array[int],
        triangle_pair_indices: wp.array[int],
        heightfield_recovery: wp.array[HeightfieldRecovery],
        writer_data: Any,
        total_num_threads: int,
    ):
        """
        Process triangle pairs to generate contacts using GJK/MPR.
        """
        tid = wp.tid()

        num_triangle_pairs = triangle_pairs_count[0]

        for i in range(tid, num_triangle_pairs, total_num_threads):
            if i >= triangle_pairs.shape[0]:
                break

            triple = triangle_pairs[i]
            shape_a = triple[0]
            shape_b = triple[1]
            tri_idx = triple[2]

            type_a = shape_types[shape_a]

            if type_a == GeoType.HFIELD:
                # Heightfield triangle
                hfd = heightfield_data[shape_heightfield_index[shape_a]]
                X_ws_a = shape_transform[shape_a]
                shape_data_a, v0_world = get_triangle_shape_from_heightfield(
                    hfd, heightfield_elevations, X_ws_a, tri_idx
                )
            else:
                # Mesh triangle
                mesh_id_a = shape_source[shape_a]
                scale_data_a = shape_data[shape_a]
                mesh_scale_a = wp.vec3(scale_data_a[0], scale_data_a[1], scale_data_a[2])
                X_ws_a = shape_transform[shape_a]
                shape_data_a, v0_world = get_triangle_shape_from_mesh(mesh_id_a, mesh_scale_a, X_ws_a, tri_idx)
                shape_data_a.smooth_edges = triangle_smooth_edges(
                    shape_support_data, support_neighbors, shape_a, tri_idx, mesh_scale_a
                )

            # Extract shape B data
            pos_b, quat_b, shape_data_b, _scale_b, margin_offset_b = extract_shape_data(
                shape_b,
                shape_transform,
                shape_types,
                shape_data,
                shape_source,
            )
            if shape_data_b.shape_type == GeoType.CONVEX_MESH:
                # MPR/GJK need an interior seed. A hull's AABB center can lie
                # outside it and flip the contact against thin triangles.
                shape_data_b.center = shape_interior_point[shape_b]

            # Triangle position is vertex A in world space.
            # For heightfield prisms, edges are in heightfield-local space
            # so we pass the heightfield rotation to let MPR/GJK work in
            # that frame (where -Z is always the down axis).
            pos_a = v0_world
            if type_a == GeoType.HFIELD:
                quat_a = wp.transform_get_rotation(X_ws_a)
            else:
                quat_a = wp.quat_identity()

            # Extract margin offset for shape A (signed distance padding)
            margin_offset_a = shape_data[shape_a][3]

            # Sum per-shape contact gaps for consistent pairwise thresholding
            gap_a = shape_gap[shape_a]
            gap_b = shape_gap[shape_b]
            gap_sum = gap_a + gap_b

            data_provider = provider_type()
            data_provider.shape_support_data = shape_support_data
            data_provider.support_neighbors = support_neighbors
            if wp.static(convex_support_acceleration):
                data_provider.support_lut = support_lut
                data_provider.support_vertex_offsets = support_vertex_offsets
            if type_a == GeoType.HFIELD and wp.static(recover_heightfield)(
                shape_data_a,
                shape_data_b,
                hfd,
                heightfield_elevations,
                X_ws_a,
                pos_a,
                pos_b,
                quat_b,
                triple,
                heightfield_recovery[triangle_pair_indices[i]],
                margin_offset_a,
                margin_offset_b,
                gap_sum,
                data_provider,
                writer_data,
            ):
                continue
            wp.static(compute_contacts)(
                shape_data_a,
                shape_data_b,
                quat_a,
                quat_b,
                pos_a,
                pos_b,
                gap_sum,
                shape_a,
                shape_b,
                margin_offset_a,
                margin_offset_b,
                data_provider,
                writer_data,
                (tri_idx << 1) | 1,
            )

    return narrow_phase_process_mesh_triangle_contacts_kernel


@wp.kernel(enable_backward=False)
def compute_mesh_plane_vert_counts(
    shape_pairs_mesh_plane: wp.array[wp.vec2i],
    shape_pairs_mesh_plane_count: wp.array[int],
    shape_source: wp.array[wp.handle],
    minimum_vertices_per_block: wp.array[wp.int32],
    vert_counts: wp.array[wp.int32],
    total_vert_count: wp.array[wp.int64],
    total_num_threads: int,
):
    """Compute per-pair vertex counts in parallel for mesh-plane pairs.

    Threads stride over the active pair prefix. Values beyond ``pair_count``
    cannot affect the consumed prefix of the subsequent exclusive scan.
    """
    pair_count = wp.min(shape_pairs_mesh_plane_count[0], shape_pairs_mesh_plane.shape[0])
    for i in range(wp.tid(), pair_count, total_num_threads):
        pair = shape_pairs_mesh_plane[i]
        mesh_shape = pair[0]
        mesh_id = shape_source[mesh_shape]
        pair_verts = int(0)  # noqa: RUF046, RUF100 - explicit cast required by Warp codegen
        if mesh_id:
            pair_verts = wp.mesh_get(mesh_id).points.shape[0]
        minimum_vertices_per_block[i] = 256
        vert_counts[i] = wp.int32(pair_verts)
        wp.atomic_add(total_vert_count, 0, wp.int64(pair_verts))


def compute_mesh_plane_block_offsets_scan(
    shape_pairs_mesh_plane: wp.array[wp.vec2i],
    shape_pairs_mesh_plane_count: wp.array[int],
    shape_source: wp.array[wp.handle],
    target_blocks: int,
    block_offsets: wp.array[wp.int32],
    block_counts: wp.array[wp.int32],
    total_vert_count: wp.array[wp.int64],
    total_num_threads: int,
    scan_scratch: wp.array[wp.int64],
    scan_total: wp.array[int],
    device: str | None = None,
    record_tape: bool = True,
):
    """Compute mesh-plane block offsets using parallel kernels and an allocation-free scan."""
    n = block_counts.shape[0]
    launch_threads = min(n, total_num_threads)
    # Step 1: compute per-pair vertex counts in parallel
    wp.launch(
        kernel=compute_mesh_plane_vert_counts,
        dim=launch_threads,
        inputs=[
            shape_pairs_mesh_plane,
            shape_pairs_mesh_plane_count,
            shape_source,
            block_offsets,  # temporary per-pair work budgets until the final scan
            block_counts,  # reuse as temp storage for vert counts
            total_vert_count,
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
            total_vert_count,
            block_counts,  # still holds vert counts
            block_offsets,  # unchanged mesh-plane budget of 256 vertices per block
            shape_pairs_mesh_plane_count,
            shape_pairs_mesh_plane.shape[0],
            target_blocks,
            block_counts,  # each pair's block count replaces its vert count
            launch_threads,
        ],
        device=device,
        record_tape=record_tape,
    )
    # Step 3: exclusive scan of block counts → block_offsets
    scan_block_counts(
        shape_pairs_mesh_plane_count, block_counts, block_offsets, scan_scratch, scan_total, device, record_tape
    )


@wp.func
def _plane_in_mesh_space(
    mesh_pose: wp.transform, plane_origin: wp.vec3, plane_normal: wp.vec3, mesh_scale: wp.vec3
) -> tuple[wp.vec3, float]:
    """Express the world-space signed distance in unscaled mesh coordinates."""
    normal = wp.quat_rotate_inv(wp.transform_get_rotation(mesh_pose), plane_normal)
    offset = wp.dot(wp.transform_get_translation(mesh_pose) - plane_origin, plane_normal)
    return wp.cw_mul(normal, mesh_scale), offset


@lru_cache
def create_narrow_phase_process_mesh_plane_contacts_kernel(
    writer_func: Any,
    reduce_contacts: bool = False,
):
    """
    Create a mesh-plane collision kernel.

    Args:
        writer_func: Contact writer function (e.g., write_contact_simple)
        reduce_contacts: If True, return multi-block load-balanced variant for global reduction.

    Returns:
        A warp kernel that processes mesh-plane collisions
    """
    _module = f"narrow_phase_mesh_plane_{writer_func.__name__}_{reduce_contacts}"

    wp.set_module_options(WARP_DETERMINISM_OFF, module=_module)

    @wp.kernel(enable_backward=False, module=_module)
    def narrow_phase_process_mesh_plane_contacts_kernel(
        shape_data: wp.array[wp.vec4],
        shape_transform: wp.array[wp.transform],
        shape_source: wp.array[wp.handle],
        shape_gap: wp.array[float],
        _shape_collision_aabb_lower: wp.array[wp.vec3],  # Unused but kept for API compatibility
        _shape_collision_aabb_upper: wp.array[wp.vec3],  # Unused but kept for API compatibility
        _shape_voxel_resolution: wp.array[wp.vec3i],  # Unused but kept for API compatibility
        shape_pairs_mesh_plane: wp.array[wp.vec2i],
        shape_pairs_mesh_plane_count: wp.array[int],
        writer_data: Any,
        total_num_blocks: int,
    ):
        """
        Process mesh-plane collisions without contact reduction.

        Each thread processes vertices in a strided manner and writes contacts directly.
        """
        tid = wp.tid()

        pair_count = shape_pairs_mesh_plane_count[0]

        # Iterate over all mesh-plane pairs
        for pair_idx in range(pair_count):
            pair = shape_pairs_mesh_plane[pair_idx]
            mesh_shape = pair[0]
            plane_shape = pair[1]

            # Get mesh
            mesh_id = shape_source[mesh_shape]
            if not mesh_id:
                continue

            mesh_obj = wp.mesh_get(mesh_id)
            num_vertices = mesh_obj.points.shape[0]

            # Get mesh world transform
            X_mesh_ws = shape_transform[mesh_shape]

            # Get plane world transform
            X_plane_ws = shape_transform[plane_shape]

            # Get plane normal in world space (plane normal is along local +Z, pointing upward)
            plane_normal = wp.transform_vector(X_plane_ws, wp.vec3(0.0, 0.0, 1.0))

            # Get mesh scale
            scale_data = shape_data[mesh_shape]
            mesh_scale = wp.vec3(scale_data[0], scale_data[1], scale_data[2])
            local_normal, local_offset = _plane_in_mesh_space(
                X_mesh_ws, wp.transform_get_translation(X_plane_ws), plane_normal, mesh_scale
            )

            # Extract per-shape margin offsets (stored in shape_data.w)
            margin_offset_mesh = shape_data[mesh_shape][3]
            margin_offset_plane = shape_data[plane_shape][3]
            total_margin_offset = margin_offset_mesh + margin_offset_plane

            # Use per-shape contact gap for contact detection threshold
            gap_mesh = shape_gap[mesh_shape]
            gap_plane = shape_gap[plane_shape]
            gap_sum = gap_mesh + gap_plane

            # Strided loop over vertices across all threads in the launch
            total_num_threads = total_num_blocks * wp.block_dim()
            for vertex_idx in range(tid, num_vertices, total_num_threads):
                vertex = mesh_obj.points[vertex_idx]
                distance = wp.dot(vertex, local_normal) + local_offset
                if distance < gap_sum + total_margin_offset:
                    vertex_world = wp.transform_point(X_mesh_ws, wp.cw_mul(vertex, mesh_scale))
                    contact_pos = vertex_world - 0.5 * distance * plane_normal

                    # Normal points from mesh to plane (negate plane normal since plane normal points up/away from plane)
                    contact_normal = -plane_normal

                    # Create contact data - contacts are already in world space
                    contact_data = ContactData()
                    contact_data.contact_point_center = contact_pos
                    contact_data.contact_normal_a_to_b = contact_normal
                    contact_data.contact_distance = distance
                    contact_data.radius_eff_a = 0.0
                    contact_data.radius_eff_b = 0.0
                    contact_data.margin_a = margin_offset_mesh
                    contact_data.margin_b = margin_offset_plane
                    contact_data.shape_a = mesh_shape
                    contact_data.shape_b = plane_shape
                    contact_data.gap_sum = gap_sum
                    contact_data.sort_sub_key = vertex_idx

                    writer_func(contact_data, writer_data, -1)

    # Return early if contact reduction is disabled
    if not reduce_contacts:
        return narrow_phase_process_mesh_plane_contacts_kernel

    wp.set_module_options(WARP_DETERMINISM_OFF, module=_module)

    @wp.kernel(enable_backward=False, module=_module)
    def narrow_phase_process_mesh_plane_contacts_reduce_kernel(
        shape_data: wp.array[wp.vec4],
        shape_transform: wp.array[wp.transform],
        shape_source: wp.array[wp.handle],
        shape_gap: wp.array[float],
        _shape_collision_aabb_lower: wp.array[wp.vec3],
        _shape_collision_aabb_upper: wp.array[wp.vec3],
        _shape_voxel_resolution: wp.array[wp.vec3i],
        shape_pairs_mesh_plane: wp.array[wp.vec2i],
        shape_pairs_mesh_plane_count: wp.array[int],
        block_offsets: wp.array[wp.int32],
        writer_data: Any,
        total_num_blocks: int,
    ):
        """Process mesh-plane collisions with dynamic load balancing.

        Multiple GPU blocks can be assigned to the same mesh-plane pair
        based on vertex count.  Contacts are written directly to the
        global contact reducer buffer via ``writer_func``; reduction into
        the hashtable happens in a separate pass.  This avoids per-block
        shared-memory reduction and unifies the contact reduction path
        with the one used for mesh-mesh contacts.
        """
        block_id, t = wp.tid()

        pair_count = wp.min(shape_pairs_mesh_plane_count[0], shape_pairs_mesh_plane.shape[0])
        total_combos = block_offsets[pair_count]

        # Grid stride loop over (pair, sub-block) combos for multi-block load balancing.
        for combo_idx in range(block_id, total_combos, total_num_blocks):
            pair_idx = mesh_pair_for_block(block_offsets, pair_count, total_combos, combo_idx)
            pair_block_start = block_offsets[pair_idx]
            block_in_pair = combo_idx - pair_block_start
            blocks_for_pair = block_offsets[pair_idx + 1] - pair_block_start

            # Get the mesh-plane pair
            pair = shape_pairs_mesh_plane[pair_idx]
            mesh_shape = pair[0]
            plane_shape = pair[1]

            # Get mesh
            mesh_id = shape_source[mesh_shape]
            if not mesh_id:
                continue

            mesh_obj = wp.mesh_get(mesh_id)
            num_vertices = mesh_obj.points.shape[0]

            # Compute vertex range for this sub-block
            chunk_size = (num_vertices + blocks_for_pair - 1) // blocks_for_pair
            vert_start = block_in_pair * chunk_size
            vert_end = wp.min(vert_start + chunk_size, num_vertices)

            # Get mesh world transform
            X_mesh_ws = shape_transform[mesh_shape]

            # Get plane world transform
            X_plane_ws = shape_transform[plane_shape]

            # Get plane normal in world space (plane normal is along local +Z)
            plane_normal = wp.transform_vector(X_plane_ws, wp.vec3(0.0, 0.0, 1.0))

            # Get mesh scale
            scale_data = shape_data[mesh_shape]
            mesh_scale = wp.vec3(scale_data[0], scale_data[1], scale_data[2])
            local_normal, local_offset = _plane_in_mesh_space(
                X_mesh_ws, wp.transform_get_translation(X_plane_ws), plane_normal, mesh_scale
            )

            # Extract per-shape margin offsets (stored in shape_data.w)
            margin_offset_mesh = scale_data[3]
            margin_offset_plane = shape_data[plane_shape][3]
            total_margin_offset = margin_offset_mesh + margin_offset_plane

            # Use per-shape contact gap for contact detection threshold
            gap_mesh = shape_gap[mesh_shape]
            gap_plane = shape_gap[plane_shape]
            gap_sum = gap_mesh + gap_plane

            # Process this block's chunk of vertices — write contacts directly
            # to the global reducer buffer (no per-block shared memory reduction).
            for vertex_idx in range(vert_start + t, vert_end, wp.block_dim()):
                vertex = mesh_obj.points[vertex_idx]
                distance = wp.dot(vertex, local_normal) + local_offset
                if distance < gap_sum + total_margin_offset:
                    vertex_world = wp.transform_point(X_mesh_ws, wp.cw_mul(vertex, mesh_scale))
                    contact_pos = vertex_world - 0.5 * distance * plane_normal

                    # Normal points from mesh to plane
                    contact_normal = -plane_normal

                    contact_data = ContactData()
                    contact_data.contact_point_center = contact_pos
                    contact_data.contact_normal_a_to_b = contact_normal
                    contact_data.contact_distance = distance
                    contact_data.radius_eff_a = 0.0
                    contact_data.radius_eff_b = 0.0
                    contact_data.margin_a = margin_offset_mesh
                    contact_data.margin_b = margin_offset_plane
                    contact_data.shape_a = mesh_shape
                    contact_data.shape_b = plane_shape
                    contact_data.gap_sum = gap_sum
                    contact_data.sort_sub_key = vertex_idx

                    writer_func(contact_data, writer_data, -1)

    return narrow_phase_process_mesh_plane_contacts_reduce_kernel


# =============================================================================
# Verification kernel
# =============================================================================


@wp.kernel(enable_backward=False)
def verify_narrow_phase_buffers(
    broad_phase_count: wp.array[int],
    max_broad_phase: int,
    split_query_count: wp.array[int],
    max_split_query: int,
    gjk_count: wp.array[int],
    max_gjk: int,
    split_gjk_count: wp.array[int],
    max_split_gjk: int,
    split_manifold_count: wp.array[int],
    max_split_manifold: int,
    mesh_count: wp.array[int],
    max_mesh: int,
    triangle_count: wp.array[int],
    max_triangle: int,
    mesh_plane_count: wp.array[int],
    max_mesh_plane: int,
    mesh_mesh_count: wp.array[int],
    max_mesh_mesh: int,
    sdf_sdf_count: wp.array[int],
    max_sdf_sdf: int,
    contact_count: wp.array[int],
    max_contacts: int,
    reduction_ht_active_slots: wp.array[int],
    reduction_ht_capacity: int,
    reduction_ht_insert_failures: wp.array[int],
    reduction_buffer_overflows: wp.array[int],
    reduction_ht_warn_load_percent: int,
):
    """Check for buffer overflows in the collision pipeline."""
    if broad_phase_count[0] > max_broad_phase:
        wp.printf(
            "Warning: Broad phase pair buffer overflowed %d > %d.\n",
            broad_phase_count[0],
            max_broad_phase,
        )
    if max_split_query >= 0 and split_query_count[0] > max_split_query:
        wp.printf(
            "Warning: Split query-result buffer overflowed %d > %d.\n",
            split_query_count[0],
            max_split_query,
        )
    if gjk_count[0] > max_gjk:
        wp.printf(
            "Warning: GJK candidate pair buffer overflowed %d > %d.\n",
            gjk_count[0],
            max_gjk,
        )
    if max_split_gjk >= 0:
        split_count = split_gjk_count[0]
        if split_gjk_count.shape[0] > 1:
            split_count += split_gjk_count[1]
        if split_count > max_split_gjk:
            wp.printf(
                "Warning: Split GJK work-item buffer overflowed %d > %d.\n",
                split_count,
                max_split_gjk,
            )
    if max_split_manifold >= 0 and split_manifold_count[0] > max_split_manifold:
        wp.printf(
            "Warning: Split manifold work-item buffer overflowed %d > %d.\n",
            split_manifold_count[0],
            max_split_manifold,
        )
    if mesh_count:
        if mesh_count[0] > max_mesh:
            wp.printf(
                "Warning: Mesh-convex shape pair buffer overflowed %d > %d.\n",
                mesh_count[0],
                max_mesh,
            )
    if triangle_count:
        if triangle_count[0] > max_triangle:
            wp.printf(
                "Warning: Triangle pair buffer overflowed %d > %d.\n",
                triangle_count[0],
                max_triangle,
            )
    if mesh_plane_count:
        if mesh_plane_count[0] > max_mesh_plane:
            wp.printf(
                "Warning: Mesh-plane shape pair buffer overflowed %d > %d.\n",
                mesh_plane_count[0],
                max_mesh_plane,
            )
    if mesh_mesh_count:
        if mesh_mesh_count[0] > max_mesh_mesh:
            wp.printf(
                "Warning: Mesh-mesh shape pair buffer overflowed %d > %d.\n",
                mesh_mesh_count[0],
                max_mesh_mesh,
            )
    if sdf_sdf_count:
        if sdf_sdf_count[0] > max_sdf_sdf:
            wp.printf(
                "Warning: SDF-SDF shape pair buffer overflowed %d > %d.\n",
                sdf_sdf_count[0],
                max_sdf_sdf,
            )
    if contact_count[0] > max_contacts:
        wp.printf(
            "Warning: Contact buffer overflowed %d > %d.\n",
            contact_count[0],
            max_contacts,
        )
    if reduction_ht_capacity > 0:
        reduction_ht_active_count = reduction_ht_active_slots[reduction_ht_capacity]
        # Promote before multiplying: large tables can overflow either int32 product.
        if wp.int64(reduction_ht_active_count) * wp.int64(100) >= wp.int64(reduction_ht_capacity) * wp.int64(
            reduction_ht_warn_load_percent
        ):
            wp.printf(
                "Warning: Contact reduction hashtable fill ratio exceeded %d%% (%d / %d). "
                "Increase contact_reduction_hashtable_size_factor or max_triangle_pairs.\n",
                reduction_ht_warn_load_percent,
                reduction_ht_active_count,
                reduction_ht_capacity,
            )
        if reduction_ht_insert_failures[0] > 0:
            wp.printf(
                "Warning: Contact reduction hashtable insert failures %d. "
                "Increase contact_reduction_hashtable_size_factor or max_triangle_pairs.\n",
                reduction_ht_insert_failures[0],
            )
        if reduction_buffer_overflows[0] > 0:
            wp.printf(
                "Warning: Contact reduction buffer overflowed; %d contact candidates were dropped. "
                "Increase max_triangle_pairs.\n",
                reduction_buffer_overflows[0],
            )


def _with_counter_reset(launch):
    @wraps(launch)
    def launch_with_reset(self, **kwargs):
        if (
            self.has_generic_convex_pairs
            or self.has_meshes
            or self.has_heightfields
            or self.hydroelastic_sdf is not None
        ):
            self._counter_array.zero_()
        return launch(self, **kwargs)

    return launch_with_reset


class NarrowPhase:
    """Resolve broad-phase shape pairs into simulation contacts.

    This class orchestrates the narrow-phase collision pipeline by launching the
    appropriate Warp kernels for primitive, mesh, heightfield, and SDF shape
    pairs. It owns the intermediate counters and pair buffers used while
    processing candidate pairs, then writes final contacts through a configurable
    contact writer function.
    """

    _tetrahedron_separation = False
    _mesh_only = False
    # Whether a pair for the warp-per-pair kernel can occur (see _warp_shared_pair).
    _warp_shared_pairs = True

    def __init__(
        self,
        *,
        max_candidate_pairs: int,
        max_triangle_pairs: int = 1000000,
        max_mesh_mesh_pairs: int | None = None,
        max_mesh_plane_pairs: int | None = None,
        reduce_contacts: bool = True,
        device: Devicelike | None = None,
        shape_aabb_lower: wp.array[wp.vec3] | None = None,
        shape_aabb_upper: wp.array[wp.vec3] | None = None,
        shape_voxel_resolution: wp.array[wp.vec3i] | None = None,
        contact_writer_warp_func: Any | None = None,
        hydroelastic_sdf: HydroelasticSDF | None = None,
        has_meshes: bool = True,
        has_heightfields: bool = False,
        use_lean_gjk_mpr: bool = False,
        convex_support_acceleration: bool = True,
        has_generic_convex_pairs: bool = True,
        sparse_gjk_pairs: bool | None = None,
        split_gjk_mpr: bool = False,
        candidate_pair_work_estimate: int | None = None,
        mesh_sdf_texture_only: bool = False,
        mesh_sdf_identity_scale_only: bool = False,
        sdf_texture_paired_samples: bool = True,
        deterministic: wp.DeterministicMode | None = None,
        contact_max: int | None = None,
        verify_buffers: bool = True,
        contact_reduction_hashtable_size_factor: float = 0.25,
        speculative: bool = False,
        contact_writer_supports_speculative: bool = False,
        mesh_sdf_waves: bool = False,
        mesh_sdf_wave_capacity: int | None = None,
        _group_reduction: GroupReductionConfig | None = None,
        _mesh_sdf_max_edges: int | None = None,
        _mesh_sdf_mean_edges: float | None = None,
        _mesh_edge_centers: wp.array[wp.vec4] | None = None,
    ) -> None:
        """
        Initialize NarrowPhase with pre-allocated buffers.

        Args:
            max_candidate_pairs: Maximum number of candidate pairs from broad phase
            max_triangle_pairs: Maximum number of triangle pairs for mesh and
                heightfield collisions (conservative estimate).
            max_mesh_mesh_pairs: Maximum number of routed mesh-SDF pairs. Defaults
                to ``max_candidate_pairs``.
            max_mesh_plane_pairs: Maximum number of routed mesh-plane pairs. Defaults
                to ``max_candidate_pairs``.
            reduce_contacts: Whether to reduce contacts for mesh-mesh and mesh-plane collisions.
                When True, uses shared memory contact reduction to select representative contacts.
                This improves performance and stability for meshes with many vertices. Defaults to True.
            device: Device to allocate buffers on
            shape_aabb_lower: Optional external AABB lower bounds array (if provided, AABBs won't be computed internally)
            shape_aabb_upper: Optional external AABB upper bounds array (if provided, AABBs won't be computed internally)
            shape_voxel_resolution: Optional per-shape voxel resolution array used for mesh/SDF and
                hydroelastic contact processing. When omitted, :class:`~newton.CollisionPipeline`
                supplies the model's table. A supplied table must match that model's shape count and device.
            contact_writer_warp_func: Optional custom contact writer function (first arg: ContactData, second arg: custom struct type)
            hydroelastic_sdf: Optional SDF hydroelastic instance. Set is_hydroelastic=True on shapes to enable hydroelastic collisions.
            has_meshes: Whether the scene contains any mesh shapes (GeoType.MESH). When False, mesh-related
                kernel launches are skipped, improving performance for scenes with only primitive shapes.
                Defaults to True for safety. Set to False when constructing from a model with no meshes.
            has_heightfields: Whether the scene contains any heightfield shapes (GeoType.HFIELD). When True,
                heightfield collision buffers and kernels are allocated. Defaults to False.
            convex_support_acceleration: Whether the model contains cooked directional support data for at least
                one convex mesh. When False, retain the original exhaustive support map without acceleration metadata loads. Defaults to True for custom launch compatibility.
            has_generic_convex_pairs: Whether any candidate pair can require
                generic GJK/MPR processing. Set to False only from a complete
                scene-topology proof; this omits the GJK/MPR launch entirely.
            sparse_gjk_pairs: Whether GJK routing preserves broad-phase pair
                indices instead of compacting its work buffer. Defaults to
                automatic enablement for large CUDA candidate buffers.
            split_gjk_mpr: Whether to split generic convex collision into MPR,
                GJK, and manifold kernels. Ignored on CPU and when generic
                convex processing is unnecessary.
            candidate_pair_work_estimate: Static upper bound on pairs that the
                broad phase can emit. Defaults to ``max_candidate_pairs``.
            mesh_sdf_texture_only: Whether every participating mesh SDF has a texture representation,
                allowing BVH branches to be removed from the mesh/SDF edge search.
            mesh_sdf_identity_scale_only: Whether every participating texture SDF is queried with
                identity scale, allowing scale conversion branches to be removed. Shapes whose SDF
                has no baked scale must then keep unit ``shape_scale``.
            sdf_texture_paired_samples: Whether texture SDFs store adjacent x samples together.
                This is model-wide so mesh-SDF kernels require only two bounded static variants.
            deterministic: Run-to-run determinism of contact generation and
                ordering. Pass a :class:`warp.DeterministicMode`, or ``None``
                (default) to inherit ``wp.config.deterministic``. ``RUN_TO_RUN``
                makes contacts independent of GPU thread scheduling: it adds
                deterministic hydroelastic atomics and a radix sort + gather
                pass, and limits the shape count; see
                :ref:`Deterministic Contacts`. ``GPU_TO_GPU`` is not supported:
                passing it raises :class:`ValueError`, and an inherited one
                emits a :class:`~newton.NewtonWarning` and runs ``RUN_TO_RUN``.
                The ``deterministic`` attribute holds the mode that runs.

                .. deprecated:: 1.9
                    Passing a ``bool`` is deprecated; pass
                    ``wp.DeterministicMode.RUN_TO_RUN`` for ``True`` and
                    ``wp.DeterministicMode.NOT_GUARANTEED`` for ``False``.
            contact_max: Maximum number of contacts for the deterministic sort buffer.
                Must match the ``contact_pair`` array size passed to :meth:`launch`.
                Defaults to ``max_candidate_pairs``.  Set this to a larger value when
                a single candidate pair can emit multiple contacts (e.g. up to 4 for
                primitive multi-contact paths).
            verify_buffers: When True (the default), launch a ``dim=[1]``
                diagnostic kernel (:func:`verify_narrow_phase_buffers`) at the
                end of :meth:`launch` that compares each public counter on this
                class (``gjk_candidate_pairs_count``, ``split_gjk_work_count``,
                ``split_manifold_work_count``, ``shape_pairs_mesh_count``,
                ``triangle_pairs_count``, ``shape_pairs_mesh_plane_count``,
                ``shape_pairs_mesh_mesh_count``, ``shape_pairs_sdf_sdf_count``)
                and the output ``contact_count`` against the capacity of its
                backing array, and checks the global contact reducer hashtable
                fill/failure counters when reduction is enabled, printing
                ``wp.printf`` warnings on overflow or critical hashtable load.
                Users who want a programmatic overflow hook can disable this and
                read those counters themselves.  Overhead is one extra kernel
                launch per collision pass (roughly a few µs of launch latency on
                CUDA; the kernel body is a handful of scalar comparisons on one
                thread).  Disable in hot loops or CUDA graph capture once buffer
                sizes are known to be adequate.
            contact_reduction_hashtable_size_factor: Multiplier applied to
                ``max_triangle_pairs`` when allocating the global contact
                reduction hashtable. Increase this if hashtable fill/failure
                warnings appear. Defaults to ``0.25`` for memory compatibility.
            speculative: Whether the caller provides velocity-expanded search
                gaps and exact speculative-contact data. Defaults to False.
            contact_writer_supports_speculative: Whether a custom contact writer performs exact speculative-contact
                admission. Required when ``speculative`` and ``contact_writer_warp_func`` are both provided.
            mesh_sdf_waves: Process mesh-mesh SDF contacts in waves through a fixed-size edge list.
                Applies with contact reduction on CUDA when all mesh SDFs are texture SDFs, there
                are no heightfields, and mesh-mesh pairs are possible. Graph capture needs :func:`warp.is_conditional_graph_supported`;
                outside a graph, each wave synchronizes with the host. Warns with
                :class:`~newton.NewtonWarning` when these conditions are not met.
            mesh_sdf_wave_capacity: Maximum edges per wave, from 256 to 2**30. The edge and
                flat-contact lists together use about 20.25 bytes per edge. ``None`` sizes the
                lists to the device, capped by the mesh pair bound when available.

        .. experimental::

            ``mesh_sdf_waves`` and ``mesh_sdf_wave_capacity`` may change or be removed
            without prior notice.
        """
        self.max_candidate_pairs = max_candidate_pairs
        self.max_triangle_pairs = max_triangle_pairs
        if max_mesh_mesh_pairs is not None and max_mesh_mesh_pairs < 0:
            raise ValueError("max_mesh_mesh_pairs must be non-negative or None")
        if max_mesh_plane_pairs is not None and max_mesh_plane_pairs < 0:
            raise ValueError("max_mesh_plane_pairs must be non-negative or None")
        # A wave that cannot hold one chunk never advances; the int32 list counter must also fit
        # the chunks reserved past the capacity.
        if mesh_sdf_wave_capacity is not None and not (
            MESH_SDF_WAVE_CHUNK_EDGES <= mesh_sdf_wave_capacity <= _MESH_SDF_WAVE_MAX_CAPACITY
        ):
            raise ValueError(
                f"mesh_sdf_wave_capacity must be between {MESH_SDF_WAVE_CHUNK_EDGES} and "
                f"{_MESH_SDF_WAVE_MAX_CAPACITY}, got {mesh_sdf_wave_capacity}"
            )
        self.max_mesh_mesh_pairs = min(
            max_candidate_pairs,
            max_candidate_pairs if max_mesh_mesh_pairs is None else max_mesh_mesh_pairs,
        )
        self.max_mesh_plane_pairs = min(
            max_candidate_pairs,
            max_candidate_pairs if max_mesh_plane_pairs is None else max_mesh_plane_pairs,
        )
        self.device = device
        self.reduce_contacts = reduce_contacts
        self.has_meshes = has_meshes
        self.has_heightfields = has_heightfields
        # Heightfield cell queries are serial per pair; without meshes, pack them
        # into every lane instead of the tiled mesh BVH launch's lane zero.
        self._heightfield_packed_pairs = has_heightfields and not has_meshes
        self.convex_support_acceleration = convex_support_acceleration
        self.mesh_sdf_texture_only = mesh_sdf_texture_only
        self.has_generic_convex_pairs = has_generic_convex_pairs
        self.sdf_texture_paired_samples = sdf_texture_paired_samples
        self.mesh_sdf_identity_scale_only = mesh_sdf_identity_scale_only
        self.deterministic = resolve_deterministic_mode(deterministic, "NarrowPhase")
        deterministic = self.deterministic != wp.DeterministicMode.NOT_GUARANTEED
        self.verify_buffers = verify_buffers
        self.speculative = speculative
        if speculative and contact_writer_warp_func is not None and not contact_writer_supports_speculative:
            raise ValueError(
                "A custom contact writer used with speculative=True must set "
                "contact_writer_supports_speculative=True and perform exact speculative-contact admission"
            )
        if speculative and hydroelastic_sdf is not None:
            raise NotImplementedError("Speculative contact generation does not yet support hydroelastic SDF contacts")
        # Body-pair reduction, set only by CollisionPipeline: primitive and convex contacts are
        # staged in a group-mode reducer of capacity ``contact_max`` and only its winners are written.
        if _group_reduction is not None and hydroelastic_sdf is not None:
            raise ValueError("group reduction does not support hydroelastic contacts")
        self._group_reduction = _group_reduction
        device_obj = wp.get_device(device)
        # Contact reduction requires either meshes or heightfields (the
        # mesh/heightfield-triangle path feeds the global reducer, so
        # heightfield-only scenes still benefit from reduction).
        if reduce_contacts and not (has_meshes or has_heightfields):
            self.reduce_contacts = False

        # Determine if we're using external AABBs
        self.external_aabb = shape_aabb_lower is not None and shape_aabb_upper is not None

        if self.external_aabb:
            # Use provided AABB arrays
            self.shape_aabb_lower = shape_aabb_lower
            self.shape_aabb_upper = shape_aabb_upper
        else:
            # Create empty AABB arrays (won't be used)
            with wp.ScopedDevice(device):
                self.shape_aabb_lower = wp.zeros(0, dtype=wp.vec3, device=device)
                self.shape_aabb_upper = wp.zeros(0, dtype=wp.vec3, device=device)
        self._contact_sort_sub_key_bits = (
            CONTACT_SORT_SUB_KEY_BITS
            if has_meshes or has_heightfields or hydroelastic_sdf is not None
            else CONTACT_SORT_CONVEX_SUB_KEY_BITS
        )
        # Sort keys are written only in deterministic mode; external AABBs give the shape count.
        # Past the packed key's shape limit the keys hold only the sub-key and the
        # sorter adds a stable pass on the shape pair.
        self._contact_sort_split_pair_key = False
        if not deterministic:
            self._contact_sort_shape_index_bits = 0
        elif self.external_aabb:
            self._contact_sort_shape_index_bits, self._contact_sort_split_pair_key = contact_sort_key_layout(
                self.shape_aabb_lower.shape[0], self._contact_sort_sub_key_bits
            )
        else:
            # launch() checks the shape count against this width.
            self._contact_sort_shape_index_bits = CONTACT_SORT_DEFAULT_SHAPE_INDEX_BITS
        self._contact_sort_key_shape_index_bits = (
            0 if self._contact_sort_split_pair_key else self._contact_sort_shape_index_bits
        )
        self.shape_voxel_resolution = shape_voxel_resolution

        # Determine the writer function
        if contact_writer_warp_func is None:
            writer_func = _write_contact_simple_speculative if speculative else write_contact_simple
        else:
            writer_func = contact_writer_warp_func
        # With group reduction, primitive and convex contacts are staged; its export calls the writer.
        contact_func = writer_func if _group_reduction is None else stage_contact_in_reducer
        self._contact_writer = writer_func
        self._empty_mesh_recovery = empty_mesh_recovery(device_obj.alias)

        # CPU kernels currently observe ``wp.block_dim() == 1`` regardless
        # of the plain ``wp.launch(..., block_dim=N)`` parameter (Warp
        # GH-1413). Keep the mesh-convex midphase launch grid, tile shape,
        # and kernel-side ``wp.block_dim()`` in sync on CPU.
        # Dense mesh queries benefit from wider cooperative result batches;
        # heightfields only use lane zero and retain the leaner launch.
        self.tile_size_mesh_convex = 1 if device_obj.is_cpu else (128 if has_heightfields else 256)
        # Keep BVH witness traversal out of the texture kernel. Replay only
        # blocks that encounter a flat interior sample.
        split_flat = self.reduce_contacts and self.mesh_sdf_texture_only and device_obj.is_cuda
        cluster_edges = (
            split_flat and _mesh_edge_centers is not None and (_mesh_sdf_max_edges or 0) >= MESH_SDF_CLUSTER_MIN_EDGES
        )
        # Keep a fixed thread budget. Small meshes benefit from one warp per
        # pair. Use two warps when many small meshes share a large texture
        # environment so a block can cull an entire edge cluster at once.
        self.tile_size_mesh_mesh = MESH_SDF_BLOCK_DIM
        if device_obj.is_cuda and not has_heightfields and _mesh_sdf_max_edges is not None:
            if _mesh_sdf_max_edges <= MESH_SDF_CUDA_BLOCK_MAX_EDGES:
                self.tile_size_mesh_mesh = MESH_SDF_CUDA_BLOCK_DIM
            elif (
                cluster_edges
                and _mesh_sdf_mean_edges is not None
                and _mesh_sdf_mean_edges <= MESH_SDF_CUDA_BLOCK_MAX_EDGES
            ):
                self.tile_size_mesh_mesh = 2 * MESH_SDF_CUDA_BLOCK_DIM
        assert self.tile_size_mesh_mesh <= MESH_SDF_BLOCK_DIM, (
            "mesh-SDF tile launches must use block_dim <= MESH_SDF_BLOCK_DIM"
        )
        mesh_mesh_block_scale = MESH_SDF_BLOCK_DIM // self.tile_size_mesh_mesh
        self.tile_size_mesh_plane = 512
        # Generic block dim for non-tile-stack kernels (primitive /
        # GJK-MPR / export). Not used for the mesh-SDF tile launches,
        # which use ``self.tile_size_mesh_mesh`` above.
        #
        # Plain ``wp.launch`` does not auto-clamp ``block_dim`` on CPU like
        # ``wp.launch_tiled`` does. Match the kernel-observed value so
        # strided-loop and tile-index calculations cannot run past the CPU
        # launch geometry.
        self.block_dim = 1 if device_obj.is_cpu else 128
        if sparse_gjk_pairs is None:
            sparse_gjk_pairs = device_obj.is_cuda and max_candidate_pairs >= _SPARSE_GJK_PAIR_CAPACITY_THRESHOLD
        self.sparse_gjk_pairs = sparse_gjk_pairs
        if candidate_pair_work_estimate is None:
            candidate_pair_work_estimate = max_candidate_pairs
        if candidate_pair_work_estimate < 0:
            raise ValueError("candidate_pair_work_estimate must be non-negative or None")
        self.split_gjk_mpr = device_obj.is_cuda and has_generic_convex_pairs and split_gjk_mpr
        # Unsplit CUDA batches solve each hull pair with a whole warp. Such
        # batches are latency-bound: thread-per-pair lanes wait on their
        # warp's slowest pair, and overlap refinement can take hundreds of
        # serial support queries. A warp shares every hull scan instead. The
        # fused kernel solves the remaining pairs, one per thread.
        self._warp_convex_pairs = (
            device_obj.is_cuda and has_generic_convex_pairs and not split_gjk_mpr and self._warp_shared_pairs
        )
        # Create the appropriate kernel variants
        # Primitive kernel handles lightweight primitives and routes remaining pairs
        self.primitive_kernel = create_narrow_phase_primitive_kernel(
            contact_func,
            speculative=speculative,
            sparse_gjk_pairs=self.sparse_gjk_pairs,
            hydroelastic_enabled=hydroelastic_sdf is not None,
            mesh_bounds_culling=has_meshes and not speculative and not self.mesh_sdf_texture_only,
            _tetrahedron_separation=self._tetrahedron_separation,
        )
        # GJK/MPR kernel handles remaining convex-convex pairs. Only models with cooked
        # support data select the accelerated support function; other models
        # retain the original exhaustive path.
        if use_lean_gjk_mpr:
            # Use lean support function (CONVEX_MESH, BOX, SPHERE only) and lean post-processing
            # (skip axial shape rolling stabilization) to reduce GPU i-cache pressure
            self.narrow_phase_kernel = create_narrow_phase_kernel_gjk_mpr(
                self.external_aabb,
                contact_func,
                support_func=support_map_lean_accelerated if convex_support_acceleration else support_map_lean,
                post_process_contact=post_process_minkowski_only,
                speculative=speculative,
                _dense_query_packing=(
                    device_obj.is_cuda
                    and has_generic_convex_pairs
                    and candidate_pair_work_estimate >= _DENSE_GJK_PAIR_COUNT_THRESHOLD
                    and not self.split_gjk_mpr
                    and not wp.config.llvm_cuda
                    and not (has_meshes or has_heightfields or hydroelastic_sdf is not None)
                    and _group_reduction is None
                ),
            )
        else:
            self.narrow_phase_kernel = create_narrow_phase_kernel_gjk_mpr(
                self.external_aabb,
                contact_func,
                support_func=support_map_accelerated if convex_support_acceleration else support_map,
                speculative=speculative,
            )

        if self.split_gjk_mpr or self._warp_convex_pairs:
            if use_lean_gjk_mpr:
                split_support = support_map_lean_accelerated if convex_support_acceleration else support_map_lean
            else:
                split_support = support_map_accelerated if convex_support_acceleration else support_map
            split_post_process = post_process_minkowski_only if use_lean_gjk_mpr else None
            (
                self.narrow_phase_mpr_kernel,
                self.narrow_phase_gjk_kernel,
                self.narrow_phase_refine_kernel,
                self.narrow_phase_manifold_kernel,
                self._narrow_phase_warp_kernel,
            ) = create_narrow_phase_kernels_gjk_mpr_split(
                self.external_aabb,
                contact_func,
                support_func=split_support,
                post_process_contact=split_post_process,
                speculative=speculative,
                warp_shared=self._warp_shared_pairs,
            )
        else:
            self.narrow_phase_mpr_kernel = None
            self.narrow_phase_gjk_kernel = None
            self.narrow_phase_refine_kernel = None
            self.narrow_phase_manifold_kernel = None
            self._narrow_phase_warp_kernel = None
        # Mesh-mesh pairs go directly to the SDF or BVH kernel. They still
        # need reducer storage, which is sized separately from this queue.
        has_triangle_pairs = (has_meshes or has_heightfields) and not self._mesh_only
        if has_triangle_pairs:
            self.mesh_triangle_contacts_kernel = create_narrow_phase_process_mesh_triangle_contacts_kernel(
                writer_func,
                convex_support_acceleration=convex_support_acceleration,
            )
        else:
            self.mesh_triangle_contacts_kernel = None

        # Create mesh-specific kernels only when has_meshes=True
        if has_meshes:
            # Create mesh-plane kernel.
            # When reducing, use multi-block load balancing and write contacts to the
            # global reducer buffer (same path as mesh-mesh and mesh-triangle).
            if self.reduce_contacts:
                self.mesh_plane_contacts_kernel = create_narrow_phase_process_mesh_plane_contacts_kernel(
                    write_contact_to_reducer,
                    reduce_contacts=True,
                )
            else:
                self.mesh_plane_contacts_kernel = create_narrow_phase_process_mesh_plane_contacts_kernel(
                    writer_func,
                )
            self._cluster_edges = None
            self._edge_cluster_bounds = None
            if cluster_edges:
                self._cluster_edges = _mesh_edge_centers
                self._edge_cluster_bounds = mesh_edge_cluster_bounds(_mesh_edge_centers)

            def mesh_kernel(precomputed, flat_pass):
                return create_narrow_phase_process_mesh_mesh_contacts_kernel(
                    write_contact_to_reducer if self.reduce_contacts else writer_func,
                    enable_heightfields=has_heightfields,
                    reduce_contacts=self.reduce_contacts,
                    use_precomputed_edge_data=precomputed,
                    speculative=speculative,
                    use_texture_sdf_only=self.mesh_sdf_texture_only,
                    use_identity_sdf_scale=self.mesh_sdf_identity_scale_only,
                    deterministic_reduction=deterministic,
                    flat_pass=flat_pass,
                    cluster_edges=precomputed and self._edge_cluster_bounds is not None,
                )

            self.mesh_mesh_contacts_kernel = mesh_kernel(False, False if split_flat else None)
            self.mesh_mesh_contacts_kernel_precomputed = mesh_kernel(True, False if split_flat else None)
            self._flat_mesh_kernels = (mesh_kernel(False, True), mesh_kernel(True, True)) if split_flat else ()
            # The int32 chunk scan must hold every pair's chunks when the edge bound is known.
            chunk_bound = (
                0
                if _mesh_sdf_max_edges is None
                else self.max_mesh_mesh_pairs * 2 * -(-_mesh_sdf_max_edges // MESH_SDF_WAVE_CHUNK_EDGES)
            )
            self._mesh_sdf_waves = (
                mesh_sdf_waves
                and split_flat
                and not has_heightfields
                and self.max_mesh_mesh_pairs > 0
                and chunk_bound <= _MESH_SDF_WAVE_MAX_CAPACITY
            )
            if self._mesh_sdf_waves:
                # One search-and-reduce kernel spills or misses the instruction cache before Blackwell (sm_120).
                split_contacts = device_obj.arch < 120
                self._mesh_sdf_wave_kernels = tuple(
                    (
                        create_mesh_sdf_wave_cull_kernel(precomputed, self.mesh_sdf_identity_scale_only),
                        *(
                            create_mesh_sdf_wave_search_kernel(
                                speculative, precomputed, self.mesh_sdf_identity_scale_only, deterministic, split
                            )
                            for split in (False, True)
                        ),
                        *(
                            create_mesh_sdf_wave_contact_kernel(
                                speculative, precomputed, self.mesh_sdf_identity_scale_only, deterministic, flat_pass
                            )
                            for flat_pass in (False, True)
                        ),
                    )
                    for precomputed in (False, True)
                )
                self._mesh_sdf_wave_split_contacts = split_contacts
        else:
            self._mesh_sdf_waves = False
            self.mesh_plane_contacts_kernel = None
            self.mesh_mesh_contacts_kernel = None
            self.mesh_mesh_contacts_kernel_precomputed = None
            self._flat_mesh_kernels = ()
        if (mesh_sdf_waves or mesh_sdf_wave_capacity is not None) and not self._mesh_sdf_waves:
            warnings.warn(
                "mesh_sdf_waves and mesh_sdf_wave_capacity have no effect here: mesh-SDF waves need "
                "mesh_sdf_waves=True, contact reduction on CUDA, texture SDFs on every mesh, no heightfields, and "
                "at most 2**30 edge chunks across the possible mesh-mesh pairs.",
                NewtonWarning,
                stacklevel=external_stacklevel(),
            )

        # Create global contact reduction kernels for mesh/heightfield-triangle
        # contacts (mirror the predicate used to gate ``self.reduce_contacts``
        # above so heightfield-only scenes also get the reducer allocated).
        self.export_group_contacts_kernel = None
        self.group_contact_reducer = None
        if _group_reduction is not None:
            self.export_group_contacts_kernel = create_export_group_contacts_kernel(writer_func)
            self.group_contact_reducer = GlobalContactReducer(
                _group_reduction.staging_capacity,
                device=device,
                deterministic=deterministic,
                group_reduction=_group_reduction,
            )
        self._mesh_triangle_contacts_to_reducer_kernel = None
        if self.reduce_contacts and (has_meshes or has_heightfields):
            self._mesh_triangle_contacts_to_reducer_kernel = create_mesh_triangle_contacts_to_reducer_kernel(
                enable_heightfields=has_heightfields,
            )
            # Global contact reducer uses hardcoded BETA_THRESHOLD (0.1mm) same as shared-memory reduction
            # Slot layout: NUM_SPATIAL_DIRECTIONS spatial + 1 max-depth = VALUES_PER_KEY slots per key
            self.export_reduced_contacts_kernel = create_export_reduced_contacts_kernel(writer_func)
            self._export_marked_contacts_kernel = (
                create_export_marked_contacts_kernel(writer_func) if deterministic else None
            )
            # Global contact reducer for all mesh contact types
            self.global_contact_reducer = GlobalContactReducer(
                max_triangle_pairs,
                device=device,
                deterministic=deterministic,
                hashtable_size_factor=contact_reduction_hashtable_size_factor,
                enable_contact_reclamation=speculative,
            )
        else:
            self.export_reduced_contacts_kernel = None
            self._export_marked_contacts_kernel = None
            self.global_contact_reducer = None

        self.hydroelastic_sdf = hydroelastic_sdf
        if self.hydroelastic_sdf is not None:
            self.hydroelastic_sdf._validate_deterministic(self.deterministic)

        # Pre-allocate all intermediate buffers.
        # Counters live in one consolidated array for efficient zeroing.
        with wp.ScopedDevice(device):
            has_mesh_like = has_meshes or has_heightfields
            # A mesh contributes once per pair. Keep both 64-bit totals aligned
            # at the start so the fused int32 counter reset also clears them.
            has_weights = has_meshes and self.reduce_contacts
            n = 4 if has_weights else 0
            gjk_idx = n
            n += 1
            split_gjk_idx = n if self.split_gjk_mpr else None
            n += 3 if self.split_gjk_mpr else 0
            sdf_sdf_idx = n
            n += 1
            mesh_like_idx = n if has_mesh_like else None
            n += 3 if has_mesh_like else 0  # mesh_like pairs, triangle pairs, deferred midphase pairs
            mesh_only_idx = n if has_meshes else None
            n += 3 if has_meshes else 0  # mesh_plane, mesh_plane_vtx, mesh_mesh
            c = wp.zeros(n, dtype=wp.int32, device=device)
            self._counter_array = c

            self.gjk_candidate_pairs_count = c[gjk_idx : gjk_idx + 1]
            # Separated queries grow from the front; overlap refinements grow
            # from the back. Each candidate enters at most one of these queues.
            self.split_gjk_work_count = c[split_gjk_idx : split_gjk_idx + 2] if self.split_gjk_mpr else None
            """Distance-query and overlap-refinement counts, shape [2], or None when unsplit.

            Entry 0 counts distance queries; entry 1 counts overlap refinements.
            Their sum is the shared queue occupancy. Both reset on each collision pass.
            """
            self.split_manifold_work_count = c[split_gjk_idx + 2 : split_gjk_idx + 3] if self.split_gjk_mpr else None
            self.shape_pairs_sdf_sdf_count = c[sdf_sdf_idx : sdf_sdf_idx + 1]
            self.shape_pairs_mesh_count = c[mesh_like_idx : mesh_like_idx + 1] if has_mesh_like else None
            self.triangle_pairs_count = c[mesh_like_idx + 1 : mesh_like_idx + 2] if has_mesh_like else None
            self._midphase_deferred_count = c[mesh_like_idx + 2 : mesh_like_idx + 3] if has_mesh_like else None
            self.shape_pairs_mesh_plane_count = c[mesh_only_idx : mesh_only_idx + 1] if has_meshes else None
            self.mesh_plane_vertex_total_count = c[mesh_only_idx + 1 : mesh_only_idx + 2] if has_meshes else None
            weights = c[:4].reshape((2, 2)).view(wp.vec2i).view(wp.int64) if has_weights else None
            self.mesh_plane_total_weight = weights[:1] if has_weights else None
            self.mesh_mesh_total_weight = weights[1:] if has_weights else None
            self.shape_pairs_mesh_mesh_count = c[mesh_only_idx + 2 : mesh_only_idx + 3] if has_meshes else None

            # Pair and work buffers
            self.gjk_candidate_pairs = wp.zeros(max_candidate_pairs, dtype=wp.vec2i, device=device)
            self.split_query_results = (
                wp.zeros(candidate_pair_work_estimate, dtype=ConvexQueryResult, device=device)
                if self.split_gjk_mpr
                else None
            )
            self.split_gjk_work_items = (
                wp.zeros(candidate_pair_work_estimate, dtype=wp.int32, device=device) if self.split_gjk_mpr else None
            )
            self.split_manifold_work_items = (
                wp.zeros(candidate_pair_work_estimate, dtype=wp.int32, device=device) if self.split_gjk_mpr else None
            )
            # Split overlap refinements, or warp-shared hull pairs, run beside
            # the other convex pairs; the events fork them from and join them
            # back to the caller's stream.
            two_streams = self.split_gjk_mpr or self._warp_convex_pairs
            self._split_refine_stream = wp.Stream(device) if two_streams else None
            self._split_refine_events = (wp.Event(device), wp.Event(device)) if two_streams else None
            # Generic convex pairs run beside mesh and SDF stages when the scene has them.
            overlap_convex = (
                wp.get_device(device).is_cuda
                and self.has_generic_convex_pairs
                and (has_meshes or has_heightfields or hydroelastic_sdf is not None)
            )
            self._convex_stream = wp.Stream(device) if overlap_convex else None
            self._convex_events = (wp.Event(device), wp.Event(device)) if overlap_convex else None
            self.shape_pairs_mesh = (
                wp.zeros(max_candidate_pairs, dtype=wp.vec2i, device=device) if has_triangle_pairs else None
            )
            # Mesh pair indices whose midphase query runs on a warp, not a thread.
            self._midphase_deferred_pairs = (
                wp.zeros(max_candidate_pairs if has_meshes else 0, dtype=wp.int32, device=device)
                if has_triangle_pairs
                else None
            )
            self.triangle_pairs = (
                wp.zeros(max_triangle_pairs, dtype=wp.vec3i, device=device) if has_triangle_pairs else None
            )
            self._triangle_pair_indices = wp.empty(
                max_triangle_pairs if has_heightfields else 0, dtype=wp.int32, device=device
            )
            self._heightfield_recovery = (
                wp.empty(max_candidate_pairs, dtype=HeightfieldRecovery, device=device) if has_heightfields else None
            )
            self._prepare_heightfield_recovery_kernel = (
                create_prepare_heightfield_recovery_kernel(convex_support_acceleration or self.reduce_contacts)
                if has_heightfields
                else None
            )
            self.shape_pairs_mesh_plane = (
                wp.zeros(self.max_mesh_plane_pairs, dtype=wp.vec2i, device=device) if has_meshes else None
            )
            self.shape_pairs_mesh_plane_cumsum = (
                wp.zeros(self.max_mesh_plane_pairs, dtype=wp.int32, device=device) if has_meshes else None
            )
            self.shape_pairs_mesh_mesh = (
                wp.zeros(self.max_mesh_mesh_pairs, dtype=wp.vec2i, device=device) if has_meshes else None
            )

            self.empty_tangent = None
            self._empty_sort_key = wp.zeros(0, dtype=wp.int64, device=device)
            self._empty_vec3 = wp.zeros(0, dtype=wp.vec3, device=device)
            # CollisionPipeline enables this diagnostic only for unit-scale SDF queries.
            self._shape_unit_scale_sdf = wp.zeros(0, dtype=wp.int32, device=device)
            self._unit_scale_sdf_rescaled = wp.zeros(0, dtype=wp.int32, device=device)
            det_capacity = contact_max if contact_max is not None else max_candidate_pairs
            if deterministic:
                self._sort_key_array = wp.zeros(det_capacity, dtype=wp.int64, device=device)
                self._contact_sorter = ContactSorter(
                    det_capacity,
                    key_bit_count=self._contact_sort_sub_key_bits + 2 * self._contact_sort_key_shape_index_bits,
                    pair_shape_index_bits=(
                        self._contact_sort_shape_index_bits if self._contact_sort_split_pair_key else 0
                    ),
                    device=device,
                )
            else:
                self._sort_key_array = wp.zeros(0, dtype=wp.int64, device=device)
                self._contact_sorter = None
            # Sentinel edge buffers used when no edge data is provided.
            # _empty_edge_range is indexed by shape id, so it must have one
            # slot per shape (not per candidate pair).
            num_shapes = shape_aabb_lower.shape[0] if shape_aabb_lower is not None else max_candidate_pairs
            self._empty_edge_indices = wp.zeros(1, dtype=wp.vec2i, device=device)
            self._empty_edge_centers = wp.zeros(1, dtype=wp.vec4, device=device)
            self._empty_edge_halves = wp.zeros(1, dtype=wp.vec4, device=device)
            self._empty_edge_range = wp.full(max(num_shapes, 1), (-1, 0), dtype=wp.vec2i, device=device)
            # Indexed by shape id; all-zero means "no watertight bit set" so the
            # sign method falls back to automatic selection (see resolve_mesh_sign_method).
            self._empty_mesh_properties = wp.zeros(max(num_shapes, 1), dtype=wp.int32, device=device)
            # A -1 start keeps pseudo-normal signs when no boundary flags are given.
            self._empty_mesh_boundary_flags = wp.zeros(1, dtype=wp.uint8, device=device)
            self._empty_shape_mesh_boundary_start = wp.full(max(num_shapes, 1), -1, dtype=wp.int32, device=device)

            self._empty_shape_support_data = wp.full(max(num_shapes, 1), (-1, -1, -1, 0), dtype=wp.vec4i, device=device)
            # Per-shape interior points for mesh/heightfield triangle culling and MPR seeds.
            self._shape_interior_point = (
                wp.zeros(max(num_shapes, 1), dtype=wp.vec3, device=device) if has_meshes or has_heightfields else None
            )
            self._empty_support_lut = wp.zeros(1, dtype=wp.int32, device=device)
            self._empty_support_vertex_offsets = wp.zeros(1, dtype=wp.int32, device=device)
            self._empty_support_neighbors = wp.zeros(1, dtype=wp.int32, device=device)

            if hydroelastic_sdf is not None:
                self.shape_pairs_sdf_sdf = wp.zeros(hydroelastic_sdf.max_num_shape_pairs, dtype=wp.vec2i, device=device)
            else:
                # Empty arrays for when hydroelastic is disabled
                self.shape_pairs_sdf_sdf = None

        # Fixed thread count for kernel launches
        # Use a reasonable minimum for GPU occupancy (256 blocks = 32K threads)
        # but scale with expected workload to avoid massive overprovisioning.
        # 256 blocks provides good occupancy on most GPUs (2-4 blocks per SM).

        # Query GPU properties to compute appropriate thread limits
        if device_obj.is_cuda:
            # Use 4 blocks per SM as a reasonable upper bound for occupancy
            # This balances parallelism with resource utilization
            max_blocks_limit = device_obj.sm_count * 4
        else:
            # CPU fallback: use a conservative limit
            max_blocks_limit = 256

        candidate_blocks = (max_candidate_pairs + self.block_dim - 1) // self.block_dim
        min_blocks = 256  # 32K threads minimum for reasonable GPU occupancy on CUDA
        num_blocks = max(min_blocks, min(candidate_blocks, max_blocks_limit))
        self.total_num_threads = self.block_dim * num_blocks
        self.num_tile_blocks = num_blocks
        self._midphase_narrow_ratio = max(self.tile_size_mesh_convex // _MIDPHASE_NARROW_TILE_SIZE, 1)
        self._midphase_narrow_kernel = (
            _create_find_mesh_triangle_overlaps_kernel(self._midphase_narrow_ratio)
            if self.tile_size_mesh_convex > _MIDPHASE_NARROW_TILE_SIZE and has_triangle_pairs
            else None
        )
        self._midphase_deferred_kernel = (
            _create_find_mesh_triangle_overlaps_kernel(self._midphase_narrow_ratio, True)
            if self._midphase_narrow_kernel is not None and has_meshes
            else None
        )
        # Split-convex blocks distribute independent serial pair queries across
        # lanes. One-warp blocks suit the accelerated hill-climb support map,
        # whose per-pair cost is long and uneven; the exhaustive support scan is
        # shorter and far more uniform, and does better with the full block.
        # Either way the launch keeps the narrow phase's thread count: the
        # latency-bound GJK queries need every resident warp (a factory with
        # 215k bottle pairs ran 1.2 ms per pass on a quarter of the threads).
        if device_obj.is_cuda:
            self.split_convex_block_dim = 32 if convex_support_acceleration else self.block_dim
        else:
            self.split_convex_block_dim = self.block_dim
        self.split_convex_total_num_threads = self.total_num_threads
        # Refinement warps solve their queue in groups sized to it, so launch
        # only warps that are resident at once.
        if device_obj.is_cuda:
            self._split_refine_total_num_threads = min(
                self.split_convex_total_num_threads,
                _WARP_PAIR_BLOCK_DIM * _REFINE_WARPS_PER_SM * device_obj.sm_count,
            )
        else:
            self._split_refine_total_num_threads = self.split_convex_total_num_threads
        # One warp per candidate pair, up to 64 warps per SM, the most any
        # architecture keeps resident; the block scheduler then balances the
        # uneven pair costs, and further pairs grid-stride.
        if self._warp_convex_pairs:
            max_resident_warps = device_obj.sm_count * 64
            self._warp_convex_total_num_threads = _WARP_PAIR_BLOCK_DIM * max(
                1, min(candidate_pair_work_estimate, max_resident_warps)
            )
        else:
            self._warp_convex_total_num_threads = 0
        # One-warp blocks spread sparse, serial-per-lane triangle solves across
        # more SMs without reducing the total number of launched threads.
        self.mesh_triangle_block_dim = 32 if device_obj.is_cuda else self.block_dim
        self._mesh_triangle_threads = self.total_num_threads
        if device_obj.is_cuda and has_triangle_pairs and has_meshes:
            # A single mesh pair can produce hundreds of independent triangle
            # queries. Give each candidate up to one warp of lanes, so a long
            # query stalls fewer later solves in its lane's grid-stride loop.
            # Cap empty-launch overhead when the candidate bound is loose.
            self._mesh_triangle_threads = max(
                self.total_num_threads,
                min(
                    max_triangle_pairs,
                    candidate_pair_work_estimate * self.mesh_triangle_block_dim,
                    8 * self.total_num_threads,
                ),
            )

        # Dynamic block allocation for mesh-mesh and mesh-plane contacts.
        # On CUDA we partition toward ~4 blocks per SM. The 128-thread mesh-mesh
        # kernel keeps four blocks resident per SM, and launching four times
        # that many blocks (several waves of small chunks) balances the uneven
        # per-chunk edge work: with only two waves, scenes around 100 pairs
        # measured 25% slower because busy chunks dominated the tail. On CPU
        # there is no SM notion so we pick 64 as a modest parallelism target
        # that splits pair work across OpenMP threads without over-subscribing
        # on small scenes.
        if self.reduce_contacts:
            target_blocks = device_obj.sm_count * 4 if device_obj.is_cuda else 64
            # Mesh-mesh
            self.num_mesh_mesh_blocks = (
                target_blocks * 4 * mesh_mesh_block_scale if device_obj.is_cuda else target_blocks
            )
            self._flat_mesh_blocks = wp.empty(
                self.num_mesh_mesh_blocks if self._flat_mesh_kernels else 0, dtype=int, device=device
            )
            self.mesh_mesh_target_blocks = target_blocks
            mesh_mesh_scan_size = self.max_mesh_mesh_pairs + 1
            self.mesh_mesh_block_offsets = wp.zeros(mesh_mesh_scan_size, dtype=wp.int32, device=device)
            self.mesh_mesh_block_counts = wp.zeros(mesh_mesh_scan_size, dtype=wp.int32, device=device)
            self._mesh_sdf_wave = None
            if self._mesh_sdf_waves:
                self._mesh_sdf_wave = self._allocate_mesh_sdf_wave(
                    device_obj, mesh_sdf_wave_capacity, _mesh_sdf_max_edges
                )
            self._mesh_mesh_scan_scratch = wp.zeros(
                _scan_scratch_size(self.max_mesh_mesh_pairs, device), dtype=wp.int64, device=device
            )
            self._mesh_mesh_scan_total = wp.zeros(1, dtype=int, device=device)
            # Mesh-plane
            self.num_mesh_plane_blocks = target_blocks
            self.mesh_plane_target_blocks = target_blocks
            mesh_plane_scan_size = self.max_mesh_plane_pairs + 1
            self.mesh_plane_block_offsets = wp.zeros(mesh_plane_scan_size, dtype=wp.int32, device=device)
            self.mesh_plane_block_counts = wp.zeros(mesh_plane_scan_size, dtype=wp.int32, device=device)
            self._mesh_plane_scan_scratch = wp.zeros(
                _scan_scratch_size(self.max_mesh_plane_pairs, device), dtype=wp.int64, device=device
            )
            self._mesh_plane_scan_total = wp.zeros(1, dtype=int, device=device)
        else:
            self.num_mesh_mesh_blocks = self.num_tile_blocks * mesh_mesh_block_scale
            self.mesh_mesh_target_blocks = self.num_tile_blocks
            self.mesh_mesh_block_offsets = None
            self.mesh_mesh_block_counts = None
            self.num_mesh_plane_blocks = self.num_tile_blocks
            self.mesh_plane_target_blocks = self.num_tile_blocks
            self.mesh_plane_block_offsets = None
            self.mesh_plane_block_counts = None

    def _allocate_mesh_sdf_wave(self, device, capacity: int | None, max_mesh_edges: int | None) -> MeshSdfWaveData:
        if capacity is None:
            capacity = _MESH_SDF_WAVE_EDGES_PER_SM * device.sm_count
            if max_mesh_edges is not None:
                capacity = min(capacity, self.max_mesh_mesh_pairs * 2 * max_mesh_edges)
            capacity = max(capacity, MESH_SDF_WAVE_CHUNK_EDGES)
        wave = MeshSdfWaveData()
        # Fused and wave launches are mutually exclusive and share the pair scan buffers.
        wave.chunk_offsets = self.mesh_mesh_block_offsets
        wave.resume = wp.zeros(_MESH_SDF_WAVE_CULL_WARPS_PER_SM * device.sm_count, dtype=wp.int32, device=device)
        wave.edge = wp.zeros(capacity, dtype=wp.vec2i, device=device)
        wave.midpoint_sdf = wp.zeros(capacity, dtype=float, device=device)
        wave.capacity = capacity
        wave.count = wp.zeros(1, dtype=wp.int32, device=device)
        wave.fill_limit = wp.zeros(1, dtype=wp.int32, device=device)
        wave.active = wp.zeros(1, dtype=wp.int32, device=device)
        # Flat contacts are rare; overflow is marked in place and found by a scan.
        wave.hits = wp.zeros(capacity, dtype=wp.int32, device=device)
        wave.hit_count = wp.zeros(1, dtype=wp.int32, device=device)
        wave.hit_t = wp.zeros(capacity, dtype=float, device=device)
        wave.flat_capacity = max(1, capacity // 16)
        wave.flat = wp.zeros(wave.flat_capacity, dtype=wp.int32, device=device)
        wave.flat_count = wp.zeros(1, dtype=wp.int32, device=device)
        return wave

    def _launch_mesh_sdf_waves(
        self,
        precomputed: bool,
        search_inputs: list,
        cull_inputs: list,
        shape_edge_range: wp.array,
        reducer_data: GlobalContactReducerData,
        recovery: MeshRecoveryData,
        device,
    ):
        wave = self._mesh_sdf_wave
        cull_k, fused_search_k, split_search_k, contact_k, flat_k = self._mesh_sdf_wave_kernels[int(precomputed)]
        split = self._mesh_sdf_wave_split_contacts
        sm_count = wp.get_device(device).sm_count
        pairs = [self.shape_pairs_mesh_mesh, self.shape_pairs_mesh_mesh_count]
        wp.launch(
            mesh_sdf_wave_chunk_counts,
            dim=self.max_mesh_mesh_pairs + 1,
            inputs=[*pairs, shape_edge_range, recovery, self.mesh_mesh_block_counts],
            device=device,
            record_tape=False,
        )
        scan_block_counts(
            self.shape_pairs_mesh_mesh_count,
            self.mesh_mesh_block_counts,
            wave.chunk_offsets,
            self._mesh_mesh_scan_scratch,
            self._mesh_mesh_scan_total,
            device=device,
            record_tape=False,
        )
        wp.launch(
            mesh_sdf_wave_start, dim=wave.resume.shape[0], inputs=[*pairs, wave], device=device, record_tape=False
        )
        search_threads = _MESH_SDF_WAVE_SEARCH_THREADS_PER_SM * sm_count
        flat_threads = 32 * sm_count

        def run_wave():
            wp.launch_tiled(
                cull_k,
                dim=(wave.resume.shape[0],),
                inputs=[*cull_inputs, wave],
                device=device,
                block_dim=32,
                record_tape=False,
            )
            kernels = (
                [(split_search_k, search_threads), (contact_k, search_threads)]
                if split
                else [(fused_search_k, search_threads)]
            )
            for kernel, threads in [*kernels, (flat_k, flat_threads)]:
                wp.launch(
                    kernel,
                    dim=threads,
                    inputs=[*search_inputs, wave, reducer_data, threads],
                    device=device,
                    block_dim=128,
                    record_tape=False,
                )
            wp.launch(mesh_sdf_wave_advance, dim=1, inputs=[wave], device=device, record_tape=False)

        wp.capture_while(wave.active, run_wave)

    def _launch_generic_convex(
        self,
        device: Devicelike,
        candidate_pair_count: wp.array[int],
        shape_types: wp.array[int],
        shape_data: wp.array[wp.vec4],
        shape_transform: wp.array[wp.transform],
        shape_source: wp.array[wp.handle],
        shape_support_data: wp.array[wp.vec4i],
        support_lut: wp.array[int],
        support_vertex_offsets: wp.array[int],
        support_neighbors: wp.array[int],
        shape_gap: wp.array[float],
        shape_collision_radius: wp.array[float],
        shape_collision_aabb_lower: wp.array[wp.vec3],
        shape_collision_aabb_upper: wp.array[wp.vec3],
        writer_data: Any,
        shape_interior_point: wp.array[wp.vec3],
    ):
        """Launch the GJK/MPR stage for the convex pairs routed by the primitive kernel."""
        if self.has_generic_convex_pairs:
            convex_pairs = self.gjk_candidate_pairs
            convex_pair_count = candidate_pair_count if self.sparse_gjk_pairs else self.gjk_candidate_pairs_count
            if self.split_gjk_mpr:
                common_inputs = [
                    shape_types,
                    shape_data,
                    shape_transform,
                    shape_source,
                    shape_support_data,
                    support_lut,
                    support_vertex_offsets,
                    support_neighbors,
                    shape_gap,
                    shape_collision_radius,
                    self.shape_aabb_lower,
                    self.shape_aabb_upper,
                    shape_collision_aabb_lower,
                    shape_collision_aabb_upper,
                    shape_interior_point,
                ]
                wp.launch(
                    kernel=self.narrow_phase_mpr_kernel,
                    dim=self.split_convex_total_num_threads,
                    inputs=[
                        convex_pairs,
                        convex_pair_count,
                        *common_inputs,
                        self.split_convex_total_num_threads,
                        self.split_query_results,
                        self.split_gjk_work_items,
                        self.split_gjk_work_count,
                        self.split_manifold_work_items,
                        self.split_manifold_work_count,
                    ],
                    device=device,
                    block_dim=self.split_convex_block_dim,
                    record_tape=False,
                )
                queue_inputs = [
                    self.split_query_results,
                    self.split_gjk_work_items,
                    self.split_gjk_work_count,
                    self.split_manifold_work_items,
                    self.split_manifold_work_count,
                ]
                distance_inputs = [convex_pairs, *common_inputs, self.split_convex_total_num_threads, *queue_inputs]
                refine_inputs = [convex_pairs, *common_inputs, self._split_refine_total_num_threads, *queue_inputs]
                # Refinements and separated queries use disjoint queue segments
                # and results, so their latency tails overlap on two streams.
                main_stream = wp.get_stream(device)
                fork_event, join_event = self._split_refine_events
                self._split_refine_stream.wait_event(main_stream.record_event(fork_event))
                wp.launch(
                    kernel=self.narrow_phase_refine_kernel,
                    dim=self._split_refine_total_num_threads,
                    inputs=refine_inputs,
                    device=device,
                    stream=self._split_refine_stream,
                    block_dim=_WARP_PAIR_BLOCK_DIM,
                    record_tape=False,
                )
                try:
                    wp.launch(
                        kernel=self.narrow_phase_gjk_kernel,
                        dim=self.split_convex_total_num_threads,
                        inputs=distance_inputs,
                        device=device,
                        block_dim=self.split_convex_block_dim,
                        record_tape=False,
                    )
                finally:
                    main_stream.wait_event(self._split_refine_stream.record_event(join_event))
                wp.launch(
                    kernel=self.narrow_phase_manifold_kernel,
                    dim=self.split_convex_total_num_threads,
                    inputs=[
                        convex_pairs,
                        *common_inputs,
                        writer_data,
                        self.split_convex_total_num_threads,
                        self.split_query_results,
                        self.split_manifold_work_items,
                        self.split_manifold_work_count,
                    ],
                    device=device,
                    block_dim=self.split_convex_block_dim,
                    record_tape=False,
                )
            else:
                if self._warp_convex_pairs:
                    # Hull pairs and the other pairs touch disjoint pairs and
                    # contact slots, so their latency tails overlap.
                    main_stream = wp.get_stream(device)
                    fork_event, join_event = self._split_refine_events
                    self._split_refine_stream.wait_event(main_stream.record_event(fork_event))
                    wp.launch(
                        kernel=self._narrow_phase_warp_kernel,
                        dim=self._warp_convex_total_num_threads,
                        inputs=[
                            convex_pairs,
                            convex_pair_count,
                            shape_types,
                            shape_data,
                            shape_transform,
                            shape_source,
                            shape_support_data,
                            support_lut,
                            support_vertex_offsets,
                            support_neighbors,
                            shape_gap,
                            shape_collision_radius,
                            self.shape_aabb_lower,
                            self.shape_aabb_upper,
                            shape_collision_aabb_lower,
                            shape_collision_aabb_upper,
                            shape_interior_point,
                            self._warp_convex_total_num_threads,
                            writer_data,
                        ],
                        device=device,
                        stream=self._split_refine_stream,
                        block_dim=_WARP_PAIR_BLOCK_DIM,
                        record_tape=False,
                    )
                try:
                    wp.launch(
                        kernel=self.narrow_phase_kernel,
                        dim=self.total_num_threads,
                        inputs=[
                            convex_pairs,
                            convex_pair_count,
                            shape_types,
                            shape_data,
                            shape_transform,
                            shape_source,
                            shape_support_data,
                            support_lut,
                            support_vertex_offsets,
                            support_neighbors,
                            shape_gap,
                            shape_collision_radius,
                            self.shape_aabb_lower,
                            self.shape_aabb_upper,
                            shape_collision_aabb_lower,
                            shape_collision_aabb_upper,
                            shape_interior_point,
                            writer_data,
                            self.total_num_threads,
                            self._warp_convex_pairs,
                        ],
                        device=device,
                        block_dim=self.block_dim,
                        record_tape=False,
                    )
                finally:
                    if self._warp_convex_pairs:
                        main_stream.wait_event(self._split_refine_stream.record_event(join_event))

    def launch_custom_write(
        self,
        *,
        candidate_pair: wp.array[wp.vec2i],  # Maybe colliding pairs
        candidate_pair_count: wp.array[wp.int32],  # Size one array
        shape_types: wp.array[wp.int32],  # All shape types, pairs index into it
        shape_data: wp.array[wp.vec4],  # Shape data (scale xyz, margin w)
        shape_transform: wp.array[wp.transform],  # In world space
        shape_source: wp.array[wp.handle],  # Geometry source ID for each shape
        shape_support_data: wp.array[wp.vec4i] | None = None,
        support_lut: wp.array[wp.int32] | None = None,
        support_vertex_offsets: wp.array[wp.int32] | None = None,
        support_neighbors: wp.array[wp.int32] | None = None,
        shape_mesh_properties: wp.array[wp.int32] | None = None,  # Per-shape mesh property bitfield
        mesh_boundary_flags: wp.array[wp.uint8] | None = None,  # Packed per-face open-boundary bits
        shape_mesh_boundary_start: wp.array[wp.int32] | None = None,  # Per-shape start into the bits
        shape_sdf_index: wp.array[wp.int32],  # Per-shape index into texture_sdf_data (-1 for none)
        shape_gap: wp.array[wp.float32],  # per-shape contact gap (detection threshold)
        shape_base_gap: wp.array[wp.float32] | None = None,
        shape_collision_radius: wp.array[wp.float32],  # per-shape collision radius for AABB fallback
        shape_flags: wp.array[wp.int32],  # per-shape flags (includes ShapeFlags.HYDROELASTIC)
        shape_collision_aabb_lower: wp.array[wp.vec3],  # Local-space AABB lower bounds
        shape_collision_aabb_upper: wp.array[wp.vec3],  # Local-space AABB upper bounds
        shape_voxel_resolution: wp.array[wp.vec3i],  # Voxel grid resolution per shape
        shape_interior_point: wp.array[wp.vec3] | None = None,  # Local-space interior points
        texture_sdf_data: wp.array[TextureSDFData] | None = None,  # Compact texture SDF data table
        shape_heightfield_index: wp.array[wp.int32] | None = None,
        heightfield_data: wp.array[HeightfieldData] | None = None,
        heightfield_elevations: wp.array[wp.float32] | None = None,
        mesh_edge_indices: wp.array[wp.vec2i] | None = None,
        mesh_edge_centers: wp.array[wp.vec4] | None = None,
        mesh_edge_halves: wp.array[wp.vec4] | None = None,
        shape_edge_range: wp.array[wp.vec2i] | None = None,
        hydroelastic_shape_sdf_data_prepared: bool = False,
        shape_linear_velocity: wp.array[wp.vec3] | None = None,
        shape_angular_velocity: wp.array[wp.vec3] | None = None,
        collision_update_dt: float = 0.0,
        max_speculative_extension: float = 0.0,
        body_q: wp.array[wp.transform] | None = None,
        shape_body: wp.array[wp.int32] | None = None,
        writer_data: Any,
        device: Devicelike | None = None,  # Device to launch on
    ) -> None:
        """
        Launch narrow phase collision detection with a custom contact writer struct.

        All internal kernel launches use ``record_tape=False`` so that calls
        are safe inside a :class:`warp.Tape` context.

        Args:
            candidate_pair: Array of potentially colliding shape pairs from broad phase
            candidate_pair_count: Single-element array containing the number of candidate pairs
            shape_types: Array of geometry types for all shapes
            shape_data: Array of vec4 containing scale (xyz) and margin (w) for each shape
            shape_transform: Array of world-space transforms for each shape
            shape_source: Per-shape geometry source IDs from ``Model.shape_source_ptr``
            shape_support_data: Optional per-shape ``wp.vec4i`` metadata containing
                packed support-LUT, vertex-offset, and ``support_neighbors`` block starts
                plus the LUT resolution. The block start is also set for verified hulls
                without acceleration. The final entry packs resolution in its low 16 bits
                and strict hull validity in bit 16. Zero resolution disables acceleration.
                For triangle meshes, bit 17 marks the presence of coplanar edge masks.
                Without these masks, seam resolution is disabled.
            support_lut: Optional packed octahedral-direction lookup tables whose entries
                select seed vertices for convex support walks.
            support_vertex_offsets: Optional packed CSR offsets delimiting each convex
                vertex's entries in ``support_neighbors``. They index past the hull's
                edge records.
            support_neighbors: Optional packed topology blocks. For triangle meshes with bit 17
                set, the block starts at ``shape_support_data[shape][2]`` and stores one mask
                per triangle in source order. Bits 0, 1, and 2 mark coplanar neighbors
                across edges AB, BC, and CA, respectively. A verified hull's block
                starts with its edge count and one ``(a, b, c1, c2)`` vertex record per
                edge, whose faces ``cross(b - a, c1 - a)`` and ``cross(c2 - a, b - a)``
                point outward; exact box-hull depth certificates read these records.
                CSR vertex-adjacency indices for support walks follow. Without the edge
                records, box-hull depths fall back to uncertified support-plane bounds.
            shape_mesh_properties: Per-shape mesh property bitfield.
            mesh_boundary_flags: Optional packed per-face bits marking open-boundary
                edges and vertices of meshes queried with pseudo-normal signs.
            shape_mesh_boundary_start: Optional per-shape offset into
                ``mesh_boundary_flags``, or -1 for shapes without boundary bits.
                Without both arrays, pseudo-normal signs extend past open boundaries.
            shape_sdf_index: Per-shape SDF table index (-1 for shapes without SDF)
            texture_sdf_data: Compact array of TextureSDFData structs
            shape_gap: Array of per-shape contact gaps (detection threshold) for each shape
            shape_base_gap: Array of authored per-shape contact gaps used for
                exact admission and regular SDF reduction lanes.
            shape_collision_radius: Array of collision radii for each shape (for AABB fallback for planes/meshes)
            shape_flags: Array of shape flags for each shape (includes ShapeFlags.HYDROELASTIC)
            shape_collision_aabb_lower: Local-space AABB lower bounds for each shape (for voxel binning)
            shape_collision_aabb_upper: Local-space AABB upper bounds for each shape (for voxel binning)
            shape_voxel_resolution: Voxel grid resolution for each shape (for voxel binning)
            shape_interior_point: Optional scaled local-space point inside each shape [m],
                used to cull back-facing mesh triangles, seed triangle contacts, and seed
                generic convex-convex GJK/MPR queries. If ``None``, convex-mesh volume
                centroids are computed on each launch.
            mesh_edge_indices: Packed array of mesh edge vertex pairs for all shapes.
                Required with ``shape_edge_range`` for mesh edge contacts; omitting these
                arrays disables mesh edge contacts rather than extracting edges from meshes.
            mesh_edge_centers: Packed precomputed mesh edge centers (xyz) and radii (w) in
                unscaled mesh coordinates [m]; the shape scale in ``shape_data`` is applied when read.
                Each radius is the length of the corresponding unscaled half-vector.
            mesh_edge_halves: Packed precomputed mesh edge half-vectors (xyz) in unscaled mesh
                coordinates [m] and endpoint-ownership codes (w). Set the ownership code to zero
                to allow both endpoints.
            shape_edge_range: Per-shape (start, count) into mesh_edge_indices.
                Required with ``mesh_edge_indices`` for mesh edge contacts.
            hydroelastic_shape_sdf_data_prepared: Whether finalized hydroelastic SDF descriptors were cached upstream.
            shape_linear_velocity: Shape-origin linear velocities [m/s]. Required in speculative mode.
            shape_angular_velocity: Shape angular velocities [rad/s]. Required in speculative mode.
            collision_update_dt: Collision prediction horizon [s].
            max_speculative_extension: Maximum speculative clearance [m].
            body_q: Body poses, required with group reduction (cells are measured from a body).
            shape_body: Per-shape body index, required with group reduction.
            writer_data: Custom struct instance for contact writing (type must match the custom writer function)
            device: Device to launch on
        """

        self._launch_custom_write(
            candidate_pair=candidate_pair,
            candidate_pair_count=candidate_pair_count,
            shape_types=shape_types,
            shape_data=shape_data,
            shape_transform=shape_transform,
            shape_source=shape_source,
            shape_support_data=shape_support_data,
            support_lut=support_lut,
            support_vertex_offsets=support_vertex_offsets,
            support_neighbors=support_neighbors,
            shape_mesh_properties=shape_mesh_properties,
            mesh_boundary_flags=mesh_boundary_flags,
            shape_mesh_boundary_start=shape_mesh_boundary_start,
            shape_sdf_index=shape_sdf_index,
            shape_gap=shape_gap,
            shape_base_gap=shape_base_gap,
            shape_collision_radius=shape_collision_radius,
            shape_flags=shape_flags,
            shape_collision_aabb_lower=shape_collision_aabb_lower,
            shape_collision_aabb_upper=shape_collision_aabb_upper,
            shape_voxel_resolution=shape_voxel_resolution,
            shape_interior_point=shape_interior_point,
            texture_sdf_data=texture_sdf_data,
            shape_heightfield_index=shape_heightfield_index,
            heightfield_data=heightfield_data,
            heightfield_elevations=heightfield_elevations,
            mesh_edge_indices=mesh_edge_indices,
            mesh_edge_centers=mesh_edge_centers,
            mesh_edge_halves=mesh_edge_halves,
            shape_edge_range=shape_edge_range,
            hydroelastic_shape_sdf_data_prepared=hydroelastic_shape_sdf_data_prepared,
            shape_linear_velocity=shape_linear_velocity,
            shape_angular_velocity=shape_angular_velocity,
            collision_update_dt=collision_update_dt,
            max_speculative_extension=max_speculative_extension,
            body_q=body_q,
            shape_body=shape_body,
            writer_data=writer_data,
            device=device,
        )

    def _launch_custom_write(
        self,
        *,
        candidate_pair: wp.array[wp.vec2i],  # Maybe colliding pairs
        candidate_pair_count: wp.array[wp.int32],  # Size one array
        shape_types: wp.array[wp.int32],  # All shape types, pairs index into it
        shape_data: wp.array[wp.vec4],  # Shape data (scale xyz, margin w)
        shape_transform: wp.array[wp.transform],  # In world space
        shape_source: wp.array[wp.handle],  # Geometry source ID for each shape
        shape_support_data: wp.array[wp.vec4i] | None = None,
        support_lut: wp.array[wp.int32] | None = None,
        support_vertex_offsets: wp.array[wp.int32] | None = None,
        support_neighbors: wp.array[wp.int32] | None = None,
        shape_mesh_properties: wp.array[wp.int32] | None = None,  # Per-shape mesh property bitfield
        mesh_boundary_flags: wp.array[wp.uint8] | None = None,  # Packed per-face open-boundary bits
        shape_mesh_boundary_start: wp.array[wp.int32] | None = None,  # Per-shape start into the bits
        shape_sdf_index: wp.array[wp.int32],  # Per-shape index into texture_sdf_data (-1 for none)
        shape_gap: wp.array[wp.float32],  # per-shape contact gap (detection threshold)
        shape_base_gap: wp.array[wp.float32] | None = None,
        shape_collision_radius: wp.array[wp.float32],  # per-shape collision radius for AABB fallback
        shape_flags: wp.array[wp.int32],  # per-shape flags (includes ShapeFlags.HYDROELASTIC)
        shape_collision_aabb_lower: wp.array[wp.vec3],  # Local-space AABB lower bounds
        shape_collision_aabb_upper: wp.array[wp.vec3],  # Local-space AABB upper bounds
        shape_voxel_resolution: wp.array[wp.vec3i],  # Voxel grid resolution per shape
        shape_interior_point: wp.array[wp.vec3] | None = None,  # Local-space interior points
        texture_sdf_data: wp.array[TextureSDFData] | None = None,  # Compact texture SDF data table
        shape_heightfield_index: wp.array[wp.int32] | None = None,
        heightfield_data: wp.array[HeightfieldData] | None = None,
        heightfield_elevations: wp.array[wp.float32] | None = None,
        mesh_edge_indices: wp.array[wp.vec2i] | None = None,
        mesh_edge_centers: wp.array[wp.vec4] | None = None,
        mesh_edge_halves: wp.array[wp.vec4] | None = None,
        shape_edge_range: wp.array[wp.vec2i] | None = None,
        hydroelastic_shape_sdf_data_prepared: bool = False,
        shape_linear_velocity: wp.array[wp.vec3] | None = None,
        shape_angular_velocity: wp.array[wp.vec3] | None = None,
        collision_update_dt: float = 0.0,
        max_speculative_extension: float = 0.0,
        body_q: wp.array[wp.transform] | None = None,
        shape_body: wp.array[wp.int32] | None = None,
        _mesh_recovery: MeshRecoveryData | None = None,
        _failure_flags: wp.array[wp.uint32] | None = None,
        _shape_world: wp.array[wp.int32] | None = None,
        _world_count: int = 0,
        _triangle_pair_overflow_flag: int = 0,
        _narrow_phase_overflow_flag: int = 0,
        _reduction_overflow_flag: int = 0,
        _rigid_contact_overflow_flag: int = 0,
        writer_data: Any,
        device: Devicelike | None = None,  # Device to launch on
    ) -> None:
        if device is None:
            device = self.device if self.device is not None else candidate_pair.device
        mesh_recovery = _mesh_recovery or self._empty_mesh_recovery
        if _mesh_recovery is not None:
            shape_count = shape_types.shape[0]
            if body_q is None or any(
                array is None or array.shape[0] < shape_count
                for array in (
                    shape_body,
                    shape_mesh_properties,
                    shape_mesh_boundary_start,
                    shape_collision_aabb_lower,
                    shape_collision_aabb_upper,
                    self.shape_aabb_lower,
                    self.shape_aabb_upper,
                )
            ):
                raise ValueError(
                    "Mesh recovery requires body poses, shape bodies, mesh properties and per-shape bounds"
                )
            if mesh_boundary_flags is None:
                raise ValueError("Mesh recovery requires mesh boundary flags")
        if shape_mesh_properties is None:
            shape_mesh_properties = self._empty_mesh_properties
        if mesh_boundary_flags is None or shape_mesh_boundary_start is None:
            mesh_boundary_flags = self._empty_mesh_boundary_flags
            shape_mesh_boundary_start = self._empty_shape_mesh_boundary_start
        if shape_support_data is None:
            shape_support_data = self._empty_shape_support_data
        if support_lut is None:
            support_lut = self._empty_support_lut
        if support_vertex_offsets is None:
            support_vertex_offsets = self._empty_support_vertex_offsets
        if support_neighbors is None:
            support_neighbors = self._empty_support_neighbors
        if shape_edge_range is None:
            shape_edge_range = self._empty_edge_range
        if self.speculative and shape_base_gap is None:
            raise ValueError("Speculative NarrowPhase requires the authored shape_base_gap array")
        if shape_base_gap is None:
            shape_base_gap = shape_gap
        if self.speculative and (shape_linear_velocity is None or shape_angular_velocity is None):
            raise ValueError("Speculative NarrowPhase requires per-shape linear/angular velocity arrays")
        if self.speculative:
            for name, value in (
                ("collision_update_dt", collision_update_dt),
                ("max_speculative_extension", max_speculative_extension),
            ):
                if not math.isfinite(value) or value < 0.0:
                    raise ValueError(f"{name} must be a non-negative finite number, got {value!r}")
        shape_linear_velocity = self._empty_vec3 if shape_linear_velocity is None else shape_linear_velocity
        shape_angular_velocity = self._empty_vec3 if shape_angular_velocity is None else shape_angular_velocity

        group_reducer_data = None
        contact_writer_data = writer_data
        pipeline_failure_flags = _failure_flags if _shape_world is not None else None
        if self._group_reduction is not None:
            if body_q is None or shape_body is None:
                raise ValueError("NarrowPhase with group reduction requires body_q and shape_body")
            # Primitive and convex contacts are staged, so clear before the primitive stage writes.
            self.group_contact_reducer.clear_active()
            group_reducer_data = self.group_contact_reducer.get_data_struct()
            group_reducer_data.shape_gap = shape_base_gap
            if pipeline_failure_flags is not None:
                group_reducer_data.shape_world = _shape_world
                group_reducer_data.world_count = _world_count
                group_reducer_data.failure_flags = pipeline_failure_flags
                group_reducer_data.reduction_overflow_flag = wp.uint32(int(_reduction_overflow_flag))
            contact_writer_data = group_reducer_data

        # Stage 1: Launch primitive kernel for fast analytical collisions
        # This handles sphere-sphere, sphere-capsule, capsule-capsule, plane-sphere, plane-capsule
        # and routes remaining pairs to gjk_candidate_pairs and mesh buffers
        wp.launch(
            kernel=self.primitive_kernel,
            dim=self.total_num_threads,
            inputs=[
                candidate_pair,
                candidate_pair_count,
                shape_types,
                shape_data,
                shape_transform,
                shape_linear_velocity,
                shape_angular_velocity,
                collision_update_dt,
                max_speculative_extension,
                shape_source,
                shape_gap,
                shape_base_gap,
                shape_flags,
                shape_sdf_index,
                shape_edge_range,
                shape_mesh_properties,
                shape_collision_aabb_lower,
                shape_collision_aabb_upper,
                self._shape_unit_scale_sdf,
                _shape_world,
                _world_count,
                wp.uint32(int(_rigid_contact_overflow_flag)),
                wp.uint32(int(_narrow_phase_overflow_flag)),
                contact_writer_data,
                self.total_num_threads,
            ],
            outputs=[
                self.gjk_candidate_pairs,
                self.gjk_candidate_pairs_count,
                self.shape_pairs_mesh,
                self.shape_pairs_mesh_count,
                self.shape_pairs_mesh_plane,
                self.shape_pairs_mesh_plane_cumsum,
                self.shape_pairs_mesh_plane_count,
                self.mesh_plane_vertex_total_count,
                self.shape_pairs_mesh_mesh,
                self.shape_pairs_mesh_mesh_count,
                self.shape_pairs_sdf_sdf,
                self.shape_pairs_sdf_sdf_count,
                self._unit_scale_sdf_rescaled,
                pipeline_failure_flags,
                # Only record final-output rigid-contact overflow directly; group-reduction staging
                # writes to GlobalContactReducerData and tracks reducer capacity separately.
                pipeline_failure_flags if self._group_reduction is None else None,
            ],
            device=device,
            block_dim=self.block_dim,
            record_tape=False,
        )

        # Stage 2: Launch GJK/MPR kernel for remaining convex pairs
        # These are pairs that couldn't be handled analytically (box, cylinder, cone, convex hull, etc.)
        # All routing has been done by the primitive kernel, so this kernel just does GJK/MPR.
        # Interior points seed generic convex queries and mesh/heightfield triangle contacts.
        if shape_interior_point is None and (self.has_generic_convex_pairs or self.has_meshes or self.has_heightfields):
            if self._shape_interior_point is None or self._shape_interior_point.shape[0] < shape_types.shape[0]:
                self._shape_interior_point = wp.zeros(shape_types.shape[0], dtype=wp.vec3, device=device)
            wp.launch(
                kernel=compute_shape_interior_points_kernel,
                dim=shape_types.shape[0],
                inputs=[shape_types, shape_data, shape_source],
                outputs=[self._shape_interior_point],
                device=device,
                record_tape=False,
            )
            shape_interior_point = self._shape_interior_point

        # Convex pairs only append contacts, so they overlap the mesh and SDF
        # stages on a second stream; a few slow pairs no longer serialize them.
        main_stream = None
        if self._convex_stream is not None and self.has_generic_convex_pairs:
            main_stream = wp.get_stream(device)
            self._convex_stream.wait_event(main_stream.record_event(self._convex_events[0]))
        # The explicit event already forks the stream, so skip ScopedStream's own sync.
        with (
            wp.ScopedStream(self._convex_stream, sync_enter=False)
            if main_stream is not None
            else contextlib.nullcontext()
        ):
            self._launch_generic_convex(
                device,
                candidate_pair_count,
                shape_types,
                shape_data,
                shape_transform,
                shape_source,
                shape_support_data,
                support_lut,
                support_vertex_offsets,
                support_neighbors,
                shape_gap,
                shape_collision_radius,
                shape_collision_aabb_lower,
                shape_collision_aabb_upper,
                contact_writer_data,
                shape_interior_point,
            )

        # Skip mesh/heightfield kernels when no meshes or heightfields are present
        if self.has_meshes or self.has_heightfields:
            # Launch mesh-plane contact processing kernel (meshes only)
            if self.has_meshes and not self.reduce_contacts and self.max_mesh_plane_pairs > 0:
                wp.launch(
                    kernel=self.mesh_plane_contacts_kernel,
                    dim=self.total_num_threads,
                    inputs=[
                        shape_data,
                        shape_transform,
                        shape_source,
                        shape_gap,
                        shape_collision_aabb_lower,
                        shape_collision_aabb_upper,
                        shape_voxel_resolution,
                        self.shape_pairs_mesh_plane,
                        self.shape_pairs_mesh_plane_count,
                        writer_data,
                        self.num_tile_blocks,
                    ],
                    device=device,
                    block_dim=self.block_dim,
                    record_tape=False,
                )

            # Launch midphase: finds overlapping triangles for both mesh and heightfield pairs.
            # Heightfield-only scenes use scalar cell queries instead of tiled BVH traversal.
            if self._heightfield_packed_pairs:
                midphase_kernel = narrow_phase_find_heightfield_triangle_overlaps_kernel
                midphase_dim = self.total_num_threads
                midphase_inputs = [
                    shape_types,
                    shape_transform,
                    shape_gap,
                    shape_data,
                    shape_collision_aabb_lower,
                    shape_collision_aabb_upper,
                    shape_heightfield_index,
                    heightfield_data,
                    heightfield_elevations,
                    self.shape_pairs_mesh,
                    self.shape_pairs_mesh_count,
                    _shape_world,
                    _world_count,
                    wp.uint32(int(_triangle_pair_overflow_flag)),
                    self.total_num_threads,
                ]
            elif not self._mesh_only:
                midphase_kernel = narrow_phase_find_mesh_triangle_overlaps_kernel
                midphase_dim = [self.num_tile_blocks, self.tile_size_mesh_convex]
                midphase_inputs = [
                    shape_types,
                    shape_transform,
                    shape_source,
                    shape_gap,
                    shape_data,
                    shape_collision_radius,
                    shape_collision_aabb_lower,
                    shape_collision_aabb_upper,
                    shape_interior_point,
                    shape_heightfield_index,
                    heightfield_data,
                    heightfield_elevations,
                    self.shape_pairs_mesh,
                    self.shape_pairs_mesh_count,
                    _shape_world,
                    _world_count,
                    wp.uint32(int(_triangle_pair_overflow_flag)),
                    self.num_tile_blocks,
                    self._midphase_deferred_pairs,
                    self._midphase_deferred_count,
                ]
            if not self._mesh_only:
                wp.launch(
                    kernel=midphase_kernel,
                    dim=midphase_dim,
                    inputs=midphase_inputs,
                    outputs=[
                        self.triangle_pairs,
                        self.triangle_pairs_count,
                        self._triangle_pair_indices,
                        pipeline_failure_flags,
                    ],
                    device=device,
                    block_dim=self.tile_size_mesh_convex,
                    record_tape=False,
                )
            # The wide kernel handles all pairs when even a full queue fits.
            if (
                not self._heightfield_packed_pairs
                and self._midphase_narrow_kernel is not None
                and self.max_candidate_pairs > self.num_tile_blocks
            ):
                # The warp kernel handles the full queue when it fits, otherwise
                # it processes only queries deferred by the per-thread kernel.
                narrow_blocks = self.num_tile_blocks * self._midphase_narrow_ratio
                midphase_inputs[-3] = narrow_blocks
                narrow_kernels = [self._midphase_narrow_kernel]
                if self._midphase_deferred_kernel is not None:
                    narrow_kernels.append(self._midphase_deferred_kernel)
                for narrow_kernel in narrow_kernels:
                    wp.launch(
                        kernel=narrow_kernel,
                        dim=[narrow_blocks, _MIDPHASE_NARROW_TILE_SIZE],
                        inputs=midphase_inputs,
                        outputs=[
                            self.triangle_pairs,
                            self.triangle_pairs_count,
                            self._triangle_pair_indices,
                            pipeline_failure_flags,
                        ],
                        device=device,
                        block_dim=_MIDPHASE_NARROW_TILE_SIZE,
                        record_tape=False,
                    )

            if self.has_heightfields:
                wp.launch(
                    self._prepare_heightfield_recovery_kernel,
                    dim=self.total_num_threads,
                    inputs=[
                        shape_types,
                        shape_data,
                        shape_transform,
                        shape_source,
                        shape_support_data,
                        support_lut,
                        support_vertex_offsets,
                        support_neighbors,
                        shape_interior_point,
                        shape_heightfield_index,
                        heightfield_data,
                        heightfield_elevations,
                        self.shape_pairs_mesh,
                        self.shape_pairs_mesh_count,
                        self._heightfield_recovery,
                        self.total_num_threads,
                    ],
                    device=device,
                    record_tape=False,
                )

            # Launch contact processing for triangle pairs
            if self.reduce_contacts:
                # Unified global reduction for all mesh contact types.
                assert self.global_contact_reducer is not None
                self.global_contact_reducer.clear_active()
                reducer_data = self.global_contact_reducer.get_data_struct()
                if pipeline_failure_flags is not None:
                    reducer_data.shape_world = _shape_world
                    reducer_data.world_count = _world_count
                    reducer_data.failure_flags = pipeline_failure_flags
                    reducer_data.reduction_overflow_flag = wp.uint32(int(_reduction_overflow_flag))

                # Mesh-plane contacts → global reducer (meshes only)
                if self.has_meshes and self.max_mesh_plane_pairs > 0:
                    compute_mesh_plane_block_offsets_scan(
                        shape_pairs_mesh_plane=self.shape_pairs_mesh_plane,
                        shape_pairs_mesh_plane_count=self.shape_pairs_mesh_plane_count,
                        shape_source=shape_source,
                        target_blocks=self.mesh_plane_target_blocks,
                        block_offsets=self.mesh_plane_block_offsets,
                        block_counts=self.mesh_plane_block_counts,
                        total_vert_count=self.mesh_plane_total_weight,
                        total_num_threads=self.total_num_threads,
                        scan_scratch=self._mesh_plane_scan_scratch,
                        scan_total=self._mesh_plane_scan_total,
                        device=device,
                        record_tape=False,
                    )
                    wp.launch_tiled(
                        kernel=self.mesh_plane_contacts_kernel,
                        dim=(self.num_mesh_plane_blocks,),
                        inputs=[
                            shape_data,
                            shape_transform,
                            shape_source,
                            shape_gap,
                            shape_collision_aabb_lower,
                            shape_collision_aabb_upper,
                            shape_voxel_resolution,
                            self.shape_pairs_mesh_plane,
                            self.shape_pairs_mesh_plane_count,
                            self.mesh_plane_block_offsets,
                            reducer_data,
                            self.num_mesh_plane_blocks,
                        ],
                        device=device,
                        block_dim=self.tile_size_mesh_plane,
                        record_tape=False,
                    )

            if not self._mesh_only:
                wp.launch(
                    kernel=self._mesh_triangle_contacts_to_reducer_kernel
                    if self.reduce_contacts
                    else self.mesh_triangle_contacts_kernel,
                    dim=self._mesh_triangle_threads,
                    inputs=[
                        shape_types,
                        shape_data,
                        shape_transform,
                        shape_source,
                        shape_support_data,
                        support_lut,
                        support_vertex_offsets,
                        support_neighbors,
                        shape_interior_point,
                        shape_gap,
                        shape_heightfield_index,
                        heightfield_data,
                        heightfield_elevations,
                        self.triangle_pairs,
                        self.triangle_pairs_count,
                        self._triangle_pair_indices,
                        self._heightfield_recovery,
                        reducer_data if self.reduce_contacts else writer_data,
                        self._mesh_triangle_threads,
                    ],
                    device=device,
                    block_dim=self.mesh_triangle_block_dim,
                    record_tape=False,
                )

            # Register mesh-plane/mesh-triangle contacts in hashtable BEFORE mesh-mesh.
            # Mesh-mesh does inline hashtable registration in its kernel.
            if self.reduce_contacts and not self._mesh_only:
                if self.speculative:
                    wp.launch(
                        kernel=reduce_buffered_contacts_speculative_kernel,
                        dim=self.total_num_threads,
                        inputs=[
                            reducer_data,
                            shape_types,
                            shape_data,
                            shape_base_gap,
                            shape_transform,
                            shape_linear_velocity,
                            shape_angular_velocity,
                            shape_collision_aabb_lower,
                            shape_collision_aabb_upper,
                            shape_voxel_resolution,
                            collision_update_dt,
                            max_speculative_extension,
                            self.total_num_threads,
                        ],
                        device=device,
                        block_dim=self.block_dim,
                        record_tape=False,
                    )
                else:
                    wp.launch(
                        kernel=reduce_buffered_contacts_kernel,
                        dim=self.total_num_threads,
                        inputs=[
                            reducer_data,
                            shape_transform,
                            shape_collision_aabb_lower,
                            shape_collision_aabb_upper,
                            shape_voxel_resolution,
                            self.total_num_threads,
                        ],
                        device=device,
                        block_dim=self.block_dim,
                        record_tape=False,
                    )

            # Launch mesh-mesh contact processing kernel.
            # The kernel uses texture SDF for fast sampling, with BVH fallback via shape_sdf_index,
            # as well as on-the-fly heightfield evaluation via heightfield_data.
            if texture_sdf_data is None:
                texture_sdf_data = wp.zeros(0, dtype=TextureSDFData, device=device)
            if mesh_edge_indices is None:
                mesh_edge_indices = self._empty_edge_indices
            has_precomputed_edge_data = mesh_edge_centers is not None and mesh_edge_halves is not None
            if mesh_edge_centers is None:
                mesh_edge_centers = self._empty_edge_centers
            if mesh_edge_halves is None:
                mesh_edge_halves = self._empty_edge_halves
            if shape_edge_range is None:
                shape_edge_range = self._empty_edge_range

            if self.mesh_mesh_contacts_kernel is not None and self.max_mesh_mesh_pairs > 0:
                if _mesh_recovery is not None:
                    work_device = wp.get_device(device)
                    budget = (
                        _PLANAR_RECOVERY_THREADS_PER_SM * work_device.sm_count
                        if work_device.is_cuda
                        else self.total_num_threads
                    )
                    threads = min(self.max_mesh_mesh_pairs, budget)
                    wp.launch(
                        get_compute_planar_recovery_contacts(self._contact_writer),
                        dim=threads,
                        inputs=[
                            self.shape_pairs_mesh_mesh,
                            self.shape_pairs_mesh_mesh_count,
                            shape_data,
                            shape_transform,
                            shape_source,
                            shape_mesh_properties,
                            mesh_boundary_flags,
                            shape_mesh_boundary_start,
                            shape_sdf_index,
                            texture_sdf_data,
                            shape_collision_aabb_lower,
                            shape_collision_aabb_upper,
                            self.shape_aabb_lower,
                            self.shape_aabb_upper,
                            shape_body,
                            body_q,
                            mesh_recovery,
                            writer_data,
                            threads,
                        ],
                        device=device,
                        record_tape=False,
                        block_dim=8 if work_device.is_cuda else 1,
                    )
                mesh_mesh_contacts_kernel = (
                    self.mesh_mesh_contacts_kernel_precomputed
                    if has_precomputed_edge_data
                    else self.mesh_mesh_contacts_kernel
                )
                if self._mesh_sdf_waves:
                    self._launch_mesh_sdf_waves(
                        has_precomputed_edge_data,
                        search_inputs=[
                            shape_data,
                            shape_transform,
                            shape_source,
                            texture_sdf_data,
                            shape_sdf_index,
                            shape_mesh_properties,
                            mesh_boundary_flags,
                            shape_mesh_boundary_start,
                            shape_gap,
                            shape_base_gap,
                            shape_linear_velocity,
                            shape_angular_velocity,
                            collision_update_dt,
                            max_speculative_extension,
                            shape_collision_aabb_lower,
                            shape_collision_aabb_upper,
                            shape_voxel_resolution,
                            self.shape_pairs_mesh_mesh,
                            heightfield_elevations,
                            mesh_edge_indices,
                            mesh_edge_centers,
                            mesh_edge_halves,
                            shape_edge_range,
                        ],
                        cull_inputs=[
                            shape_data,
                            shape_transform,
                            shape_source,
                            texture_sdf_data,
                            shape_sdf_index,
                            shape_gap,
                            shape_base_gap,
                            self.shape_pairs_mesh_mesh,
                            self.shape_pairs_mesh_mesh_count,
                            mesh_edge_indices,
                            mesh_edge_centers,
                            shape_edge_range,
                        ],
                        shape_edge_range=shape_edge_range,
                        reducer_data=reducer_data,
                        recovery=mesh_recovery,
                        device=device,
                    )
                elif self.reduce_contacts and self.mesh_mesh_block_offsets is not None:
                    # Mesh-mesh contacts → buffer + inline hashtable registration
                    compute_mesh_mesh_block_offsets_scan(
                        shape_pairs_mesh_mesh=self.shape_pairs_mesh_mesh,
                        shape_pairs_mesh_mesh_count=self.shape_pairs_mesh_mesh_count,
                        shape_edge_range=shape_edge_range,
                        shape_heightfield_index=shape_heightfield_index,
                        heightfield_data=heightfield_data,
                        shape_sdf_index=shape_sdf_index,
                        texture_sdf_table=texture_sdf_data,
                        target_blocks=self.num_mesh_mesh_blocks,
                        block_offsets=self.mesh_mesh_block_offsets,
                        block_counts=self.mesh_mesh_block_counts,
                        total_edge_count=self.mesh_mesh_total_weight,
                        total_num_threads=self.total_num_threads,
                        scan_scratch=self._mesh_mesh_scan_scratch,
                        scan_total=self._mesh_mesh_scan_total,
                        device=device,
                        record_tape=False,
                        min_edges_per_block=2 * self.tile_size_mesh_mesh,
                    )

                    inputs = [
                        shape_data,
                        shape_transform,
                        shape_source,
                        texture_sdf_data,
                        shape_sdf_index,
                        shape_mesh_properties,
                        mesh_boundary_flags,
                        shape_mesh_boundary_start,
                        shape_gap,
                        shape_base_gap,
                        shape_linear_velocity,
                        shape_angular_velocity,
                        collision_update_dt,
                        max_speculative_extension,
                        shape_collision_aabb_lower,
                        shape_collision_aabb_upper,
                        shape_voxel_resolution,
                        self.shape_pairs_mesh_mesh,
                        self.shape_pairs_mesh_mesh_count,
                        mesh_recovery,
                        shape_heightfield_index,
                        heightfield_data,
                        heightfield_elevations,
                        mesh_edge_indices,
                        mesh_edge_centers,
                        mesh_edge_halves,
                        shape_edge_range,
                        self.mesh_mesh_block_offsets,
                        self._flat_mesh_blocks,
                        self._edge_cluster_bounds if mesh_edge_centers is self._cluster_edges else None,
                        reducer_data,
                        self.num_mesh_mesh_blocks,
                    ]
                    kernels = (mesh_mesh_contacts_kernel,)
                    if self._flat_mesh_kernels:
                        kernels += (self._flat_mesh_kernels[has_precomputed_edge_data],)
                    for kernel in kernels:
                        wp.launch_tiled(
                            kernel=kernel,
                            dim=(self.num_mesh_mesh_blocks,),
                            inputs=inputs,
                            device=device,
                            block_dim=self.tile_size_mesh_mesh,
                            record_tape=False,
                        )
                else:
                    # Non-reduce fallback: direct contact write, no dynamic allocation
                    wp.launch_tiled(
                        kernel=mesh_mesh_contacts_kernel,
                        dim=(self.num_mesh_mesh_blocks,),
                        inputs=[
                            shape_data,
                            shape_transform,
                            shape_source,
                            texture_sdf_data,
                            shape_sdf_index,
                            shape_mesh_properties,
                            mesh_boundary_flags,
                            shape_mesh_boundary_start,
                            shape_gap,
                            shape_base_gap,
                            shape_linear_velocity,
                            shape_angular_velocity,
                            collision_update_dt,
                            max_speculative_extension,
                            shape_collision_aabb_lower,
                            shape_collision_aabb_upper,
                            shape_voxel_resolution,
                            self.shape_pairs_mesh_mesh,
                            self.shape_pairs_mesh_mesh_count,
                            mesh_recovery,
                            shape_heightfield_index,
                            heightfield_data,
                            heightfield_elevations,
                            mesh_edge_indices,
                            mesh_edge_centers,
                            mesh_edge_halves,
                            shape_edge_range,
                            writer_data,
                            self.num_mesh_mesh_blocks,
                        ],
                        device=device,
                        block_dim=self.tile_size_mesh_mesh,
                        record_tape=False,
                    )

            # Export reduced contacts from hashtable
            if self.reduce_contacts:
                # Export is latency bound, so it runs a wider grid than the contact-generation kernels.
                export_num_threads = EXPORT_REDUCED_CONTACTS_THREAD_BUDGET_MULTIPLIER * self.total_num_threads
                wp.launch(
                    kernel=self.export_reduced_contacts_kernel,
                    dim=export_num_threads,
                    inputs=[
                        self.global_contact_reducer.hashtable.keys,
                        self.global_contact_reducer.ht_values,
                        self.global_contact_reducer.hashtable.active_slots,
                        self.global_contact_reducer.position_depth,
                        self.global_contact_reducer.normal,
                        self.global_contact_reducer.shape_pairs,
                        self.global_contact_reducer.contact_fingerprints,
                        self.global_contact_reducer.exported_flags,
                        shape_types,
                        shape_data,
                        shape_gap,
                        writer_data,
                        export_num_threads,
                        self.global_contact_reducer.deterministic_packing,
                    ],
                    device=device,
                    # Small blocks spread the few entries of small scenes over more SMs.
                    block_dim=64,
                    record_tape=False,
                )
                if self.global_contact_reducer.deterministic:
                    wp.launch(
                        kernel=self._export_marked_contacts_kernel,
                        dim=self.total_num_threads,
                        inputs=[
                            reducer_data,
                            shape_types,
                            shape_data,
                            shape_gap,
                            writer_data,
                            self.total_num_threads,
                        ],
                        device=device,
                        record_tape=False,
                    )
        if self.hydroelastic_sdf is not None:
            self.hydroelastic_sdf.launch(
                texture_sdf_data,
                shape_sdf_index,
                shape_data,
                shape_transform,
                shape_gap,
                shape_collision_aabb_lower,
                shape_collision_aabb_upper,
                shape_voxel_resolution,
                self.shape_pairs_sdf_sdf,
                self.shape_pairs_sdf_sdf_count,
                writer_data,
                hydroelastic_shape_sdf_data_prepared,
                failure_flags=pipeline_failure_flags,
                shape_world=_shape_world,
                world_count=_world_count,
                rigid_contact_overflow_flag=_rigid_contact_overflow_flag,
            )

        if main_stream is not None:
            main_stream.wait_event(self._convex_stream.record_event(self._convex_events[1]))

        if self._group_reduction is not None:
            reducer_data = group_reducer_data
            group_data = self.group_contact_reducer.get_group_data_struct(body_q, shape_body)
            # Both passes grid-stride over the staged contacts, which never exceed the staging capacity.
            group_threads = min(self.total_num_threads, max(self.group_contact_reducer.capacity, 1))
            wp.launch(
                kernel=register_group_contacts_kernel,
                dim=group_threads,
                inputs=[
                    reducer_data,
                    group_data,
                    shape_types,
                    shape_data,
                    shape_base_gap,
                    shape_transform,
                    shape_linear_velocity,
                    shape_angular_velocity,
                    collision_update_dt,
                    max_speculative_extension,
                    int(self.speculative),
                    writer_data.contact_count,
                    group_threads,
                ],
                device=device,
                block_dim=self.block_dim,
                record_tape=False,
            )
            wp.launch(
                kernel=self.export_group_contacts_kernel,
                dim=group_threads,
                inputs=[
                    reducer_data,
                    group_data,
                    shape_types,
                    shape_data,
                    shape_base_gap,
                    writer_data,
                    group_threads,
                ],
                device=device,
                block_dim=self.block_dim,
                record_tape=False,
            )
            wp.launch(
                kernel=finish_group_frame_kernel,
                dim=1,
                inputs=[group_data, reducer_data, writer_data.contact_count],
                device=device,
                record_tape=False,
            )

        # Verify no collision pipeline buffers overflowed
        if self.verify_buffers:
            if self.global_contact_reducer is not None:
                reduction_ht_active_slots = self.global_contact_reducer.hashtable.active_slots
                reduction_ht_capacity = self.global_contact_reducer.hashtable.capacity
                reduction_ht_insert_failures = self.global_contact_reducer.ht_insert_failures
                reduction_buffer_overflows = self.global_contact_reducer.buffer_overflows
            else:
                reduction_ht_active_slots = self.gjk_candidate_pairs_count
                reduction_ht_capacity = 0
                reduction_ht_insert_failures = self.gjk_candidate_pairs_count
                reduction_buffer_overflows = self.gjk_candidate_pairs_count

            if self.split_gjk_mpr:
                split_query_count = candidate_pair_count if self.sparse_gjk_pairs else self.gjk_candidate_pairs_count
                max_split_query = self.split_query_results.shape[0]
            else:
                split_query_count = self.gjk_candidate_pairs_count
                max_split_query = -1

            wp.launch(
                kernel=verify_narrow_phase_buffers,
                dim=[1],
                inputs=[
                    candidate_pair_count,
                    candidate_pair.shape[0],
                    split_query_count,
                    max_split_query,
                    self.gjk_candidate_pairs_count,
                    self.gjk_candidate_pairs.shape[0],
                    self.split_gjk_work_count
                    if self.split_gjk_work_count is not None
                    else self.gjk_candidate_pairs_count,
                    self.split_gjk_work_items.shape[0] if self.split_gjk_work_items is not None else -1,
                    self.split_manifold_work_count
                    if self.split_manifold_work_count is not None
                    else self.gjk_candidate_pairs_count,
                    self.split_manifold_work_items.shape[0] if self.split_manifold_work_items is not None else -1,
                    self.shape_pairs_mesh_count,
                    self.shape_pairs_mesh.shape[0] if self.shape_pairs_mesh is not None else 0,
                    self.triangle_pairs_count,
                    self.triangle_pairs.shape[0] if self.triangle_pairs is not None else 0,
                    self.shape_pairs_mesh_plane_count,
                    self.shape_pairs_mesh_plane.shape[0] if self.shape_pairs_mesh_plane is not None else 0,
                    self.shape_pairs_mesh_mesh_count,
                    self.shape_pairs_mesh_mesh.shape[0] if self.shape_pairs_mesh_mesh is not None else 0,
                    self.shape_pairs_sdf_sdf_count,
                    self.shape_pairs_sdf_sdf.shape[0] if self.shape_pairs_sdf_sdf is not None else 0,
                    writer_data.contact_count,
                    writer_data.contact_max,
                    reduction_ht_active_slots,
                    reduction_ht_capacity,
                    reduction_ht_insert_failures,
                    reduction_buffer_overflows,
                    HASHTABLE_WARN_LOAD_PERCENT,
                ],
                device=device,
                record_tape=False,
            )

    # CollisionPipeline clears the same counters in its shape-bounds kernel.
    _launch_with_prepared_counters = _launch_custom_write
    launch_custom_write = _with_counter_reset(launch_custom_write)

    def launch(
        self,
        *,
        candidate_pair: wp.array[wp.vec2i],  # Maybe colliding pairs
        candidate_pair_count: wp.array[wp.int32],  # Size one array
        shape_types: wp.array[wp.int32],  # All shape types, pairs index into it
        shape_data: wp.array[wp.vec4],  # Shape data (scale xyz, margin w)
        shape_transform: wp.array[wp.transform],  # In world space
        shape_source: wp.array[wp.handle],  # Geometry source ID for each shape
        shape_support_data: wp.array[wp.vec4i] | None = None,
        support_lut: wp.array[wp.int32] | None = None,
        support_vertex_offsets: wp.array[wp.int32] | None = None,
        support_neighbors: wp.array[wp.int32] | None = None,
        shape_mesh_properties: wp.array[wp.int32] | None = None,  # Per-shape mesh property bitfield
        mesh_boundary_flags: wp.array[wp.uint8] | None = None,  # Packed per-face open-boundary bits
        shape_mesh_boundary_start: wp.array[wp.int32] | None = None,  # Per-shape start into the bits
        shape_sdf_index: wp.array[wp.int32] | None = None,  # Per-shape index into texture_sdf_data (-1 for none)
        texture_sdf_data: wp.array[TextureSDFData] | None = None,  # Compact texture SDF data table
        shape_gap: wp.array[wp.float32],  # per-shape contact gap (detection threshold)
        shape_base_gap: wp.array[wp.float32] | None = None,
        shape_collision_radius: wp.array[wp.float32],  # per-shape collision radius for AABB fallback
        shape_flags: wp.array[wp.int32],  # per-shape flags (includes ShapeFlags.HYDROELASTIC)
        shape_collision_aabb_lower: wp.array[wp.vec3] | None = None,  # Local-space AABB lower bounds
        shape_collision_aabb_upper: wp.array[wp.vec3] | None = None,  # Local-space AABB upper bounds
        shape_voxel_resolution: wp.array[wp.vec3i],  # Voxel grid resolution per shape
        shape_interior_point: wp.array[wp.vec3] | None = None,  # Local-space interior points
        # Outputs
        contact_pair: wp.array[wp.vec2i],
        contact_position: wp.array[wp.vec3],
        contact_normal: wp.array[
            wp.vec3
        ],  # Pointing from pairId.x to pairId.y, represents z axis of local contact frame
        contact_penetration: wp.array[float],  # negative if bodies overlap
        contact_count: wp.array[int],  # Number of active contacts after narrow
        contact_tangent: wp.array[wp.vec3] | None = None,  # Represents x axis of local contact frame (None to disable)
        shape_linear_velocity: wp.array[wp.vec3] | None = None,
        shape_angular_velocity: wp.array[wp.vec3] | None = None,
        collision_update_dt: float = 0.0,
        max_speculative_extension: float = 0.0,
        device: Devicelike | None = None,  # Device to launch on
        **kwargs: Any,
    ) -> None:
        """
        Launch narrow phase collision detection on candidate pairs from broad phase.

        Args:
            candidate_pair: Array of potentially colliding shape pairs from broad phase
            candidate_pair_count: Single-element array containing the number of candidate pairs
            shape_types: Array of geometry types for all shapes
            shape_data: Array of vec4 containing scale (xyz) and margin (w) for each shape
            shape_transform: Array of world-space transforms for each shape
            shape_source: Per-shape geometry source IDs from ``Model.shape_source_ptr``
            shape_support_data: Optional per-shape ``wp.vec4i`` metadata containing
                packed support-LUT, vertex-offset, and ``support_neighbors`` block starts
                plus the LUT resolution. The block start is also set for verified hulls
                without acceleration. The final entry packs resolution in its low 16 bits
                and strict hull validity in bit 16. Zero resolution disables acceleration.
                For triangle meshes, bit 17 marks the presence of coplanar edge masks.
                Without these masks, seam resolution is disabled.
            support_lut: Optional packed octahedral-direction lookup tables whose entries
                select seed vertices for convex support walks.
            support_vertex_offsets: Optional packed CSR offsets delimiting each convex
                vertex's entries in ``support_neighbors``. They index past the hull's
                edge records.
            support_neighbors: Optional packed topology blocks. For triangle meshes with bit 17
                set, the block starts at ``shape_support_data[shape][2]`` and stores one mask
                per triangle in source order. Bits 0, 1, and 2 mark coplanar neighbors
                across edges AB, BC, and CA, respectively. A verified hull's block
                starts with its edge count and one ``(a, b, c1, c2)`` vertex record per
                edge, whose faces ``cross(b - a, c1 - a)`` and ``cross(c2 - a, b - a)``
                point outward; exact box-hull depth certificates read these records.
                CSR vertex-adjacency indices for support walks follow. Without the edge
                records, box-hull depths fall back to uncertified support-plane bounds.
            shape_mesh_properties: Per-shape mesh property bitfield.
            mesh_boundary_flags: Optional packed per-face bits marking open-boundary
                edges and vertices of meshes queried with pseudo-normal signs.
            shape_mesh_boundary_start: Optional per-shape offset into
                ``mesh_boundary_flags``, or -1 for shapes without boundary bits.
                Without both arrays, pseudo-normal signs extend past open boundaries.
            shape_sdf_index: Per-shape SDF table index (-1 for shapes without SDF)
            texture_sdf_data: Compact array of TextureSDFData structs
            shape_gap: Array of per-shape contact gaps (detection threshold) for each shape
            shape_base_gap: Authored per-shape contact gaps. Required when
                this narrow phase was constructed with ``speculative=True``.
            shape_collision_radius: Array of collision radii for each shape (for AABB fallback for planes/meshes)
            shape_collision_aabb_lower: Local-space AABB lower bounds for each shape (for voxel binning)
            shape_collision_aabb_upper: Local-space AABB upper bounds for each shape (for voxel binning)
            shape_voxel_resolution: Voxel grid resolution for each shape (for voxel binning)
            shape_interior_point: Optional scaled local-space point inside each shape [m],
                used to cull back-facing mesh triangles, seed triangle contacts, and seed
                generic convex-convex GJK/MPR queries. If ``None``, convex-mesh volume
                centroids are computed on each launch.
            mesh_edge_indices: Packed mesh edge vertex pairs, passed through ``kwargs``.
                Required with ``shape_edge_range`` for mesh edge contacts; omitting either
                disables mesh edge contacts.
            shape_edge_range: Per-shape (start, count) into ``mesh_edge_indices``,
                passed through ``kwargs``.
            mesh_edge_centers: Optional packed unscaled edge centers (xyz) and half-lengths
                (w) [m], passed through ``kwargs``. Omit with ``mesh_edge_halves`` to read
                endpoints from meshes using the supplied indices and ranges.
            mesh_edge_halves: Optional packed unscaled edge half-vectors (xyz) [m] and
                endpoint-ownership codes (w), passed through ``kwargs``. Zero allows both endpoints.
            contact_pair: Output array for contact shape pairs
            contact_position: Output array for contact positions (center point)
            contact_normal: Output array for contact normals
            contact_penetration: Output array for penetration depths
            contact_tangent: Output array for contact tangents, or None to disable tangent computation
            contact_count: Output array (single element) for contact count
            shape_linear_velocity: World-space shape-origin linear velocity [m/s].
            shape_angular_velocity: World-space shape angular velocity [rad/s].
            collision_update_dt: Speculative collision horizon [s].
            max_speculative_extension: Maximum speculative clearance [m].
            device: Device to launch on
        """
        if self._group_reduction is not None:
            raise ValueError("NarrowPhase with group reduction requires launch_custom_write()")
        if device is None:
            device = self.device if self.device is not None else candidate_pair.device

        # Backward compatibility for older call sites/tests that still pass
        # shape_local_aabb_lower/upper.
        shape_local_aabb_lower = kwargs.pop("shape_local_aabb_lower", None)
        shape_local_aabb_upper = kwargs.pop("shape_local_aabb_upper", None)
        mesh_edge_indices = kwargs.pop("mesh_edge_indices", None)
        mesh_edge_centers = kwargs.pop("mesh_edge_centers", None)
        mesh_edge_halves = kwargs.pop("mesh_edge_halves", None)
        shape_edge_range = kwargs.pop("shape_edge_range", None)
        if kwargs:
            unknown_keys = sorted(kwargs.keys())
            if len(unknown_keys) == 1:
                raise TypeError(f"NarrowPhase.launch() got an unexpected keyword argument '{unknown_keys[0]}'")
            unknown = ", ".join(unknown_keys)
            raise TypeError(f"NarrowPhase.launch() got unexpected keyword arguments: {unknown}")

        if shape_collision_aabb_lower is None:
            shape_collision_aabb_lower = shape_local_aabb_lower
        if shape_collision_aabb_upper is None:
            shape_collision_aabb_upper = shape_local_aabb_upper
        if shape_collision_aabb_lower is None or shape_collision_aabb_upper is None:
            raise TypeError(
                "NarrowPhase.launch() missing required AABB bounds: provide either "
                "shape_collision_aabb_lower/shape_collision_aabb_upper or "
                "shape_local_aabb_lower/shape_local_aabb_upper"
            )
        if shape_sdf_index is None:
            shape_sdf_index = wp.full(shape_types.shape[0], -1, dtype=wp.int32, device=device)
        if self.speculative and shape_base_gap is None:
            raise ValueError("Speculative NarrowPhase requires the authored shape_base_gap array")
        if shape_base_gap is None:
            shape_base_gap = shape_gap
        if self.speculative and (shape_linear_velocity is None or shape_angular_velocity is None):
            raise ValueError("Speculative NarrowPhase requires per-shape linear/angular velocity arrays")
        shape_linear_velocity = self._empty_vec3 if shape_linear_velocity is None else shape_linear_velocity
        shape_angular_velocity = self._empty_vec3 if shape_angular_velocity is None else shape_angular_velocity

        contact_max = contact_pair.shape[0]

        # Handle optional tangent array - use empty array if None
        if contact_tangent is None:
            contact_tangent = self.empty_tangent

        # Clear external contact count (internal counters are cleared in launch_custom_write)
        contact_count.zero_()

        # Verify sort-key buffer and sorter match the contact output capacity.
        # Raising instead of silently reallocating keeps this path
        # CUDA-graph-capturable and consistent with CollisionPipeline.collide().
        if self.deterministic and self._sort_key_array.shape[0] != contact_max:
            raise ValueError(
                f"Contact output capacity ({contact_max}) does not match the "
                f"deterministic sort buffer size ({self._sort_key_array.shape[0]}). "
                f"The sorter operates over fixed-capacity buffers for CUDA graph capture "
                f"compatibility, so the sizes must match exactly."
            )
        if self.deterministic and shape_types.shape[0] > 1 << self._contact_sort_shape_index_bits:
            hint = (
                f"the shape AABBs passed at construction cover {self.shape_aabb_lower.shape[0]} shapes"
                if self.external_aabb
                else "pass shape_aabb_lower/upper at construction to size them"
            )
            raise ValueError(
                f"Deterministic sort keys hold {self._contact_sort_shape_index_bits}-bit shape indices, got "
                f"{shape_types.shape[0]} shapes; {hint}."
            )

        # Create ContactWriterData struct
        sort_key_arr = self._sort_key_array if self.deterministic else self._empty_sort_key

        writer_data = ContactWriterData()
        writer_data.contact_max = contact_max
        writer_data.shape_index_bits = self._contact_sort_key_shape_index_bits
        writer_data.sub_key_bits = self._contact_sort_sub_key_bits
        writer_data.contact_count = contact_count
        writer_data.contact_pair = contact_pair
        writer_data.contact_position = contact_position
        writer_data.contact_normal = contact_normal
        writer_data.contact_penetration = contact_penetration
        writer_data.contact_tangent = contact_tangent
        writer_data.contact_sort_key = sort_key_arr
        writer_data.shape_gap = shape_base_gap
        writer_data.shape_transform = shape_transform
        writer_data.shape_linear_velocity = shape_linear_velocity
        writer_data.shape_angular_velocity = shape_angular_velocity
        writer_data.collision_update_dt = collision_update_dt
        writer_data.max_speculative_extension = max_speculative_extension

        # Delegate to launch_custom_write
        self.launch_custom_write(
            candidate_pair=candidate_pair,
            candidate_pair_count=candidate_pair_count,
            shape_types=shape_types,
            shape_data=shape_data,
            shape_transform=shape_transform,
            shape_source=shape_source,
            shape_support_data=shape_support_data,
            support_lut=support_lut,
            support_vertex_offsets=support_vertex_offsets,
            support_neighbors=support_neighbors,
            shape_mesh_properties=shape_mesh_properties,
            mesh_boundary_flags=mesh_boundary_flags,
            shape_mesh_boundary_start=shape_mesh_boundary_start,
            shape_sdf_index=shape_sdf_index,
            texture_sdf_data=texture_sdf_data,
            shape_gap=shape_gap,
            shape_base_gap=shape_base_gap,
            shape_collision_radius=shape_collision_radius,
            shape_flags=shape_flags,
            shape_collision_aabb_lower=shape_collision_aabb_lower,
            shape_collision_aabb_upper=shape_collision_aabb_upper,
            shape_interior_point=shape_interior_point,
            shape_voxel_resolution=shape_voxel_resolution,
            mesh_edge_indices=mesh_edge_indices,
            mesh_edge_centers=mesh_edge_centers,
            mesh_edge_halves=mesh_edge_halves,
            shape_edge_range=shape_edge_range,
            shape_linear_velocity=shape_linear_velocity,
            shape_angular_velocity=shape_angular_velocity,
            collision_update_dt=collision_update_dt,
            max_speculative_extension=max_speculative_extension,
            writer_data=writer_data,
            device=device,
        )

        if self.deterministic:
            self._contact_sorter.sort_simple(
                sort_key_arr,
                contact_count,
                contact_pair=contact_pair,
                contact_position=contact_position,
                contact_normal=contact_normal,
                contact_penetration=contact_penetration,
                contact_tangent=contact_tangent,
                device=device,
            )


class _PipelineNarrowPhase(NarrowPhase):
    """Build kernel variants selected from the pipeline's collision topology."""

    def __init__(
        self,
        *,
        tetrahedron_separation: bool,
        warp_shared_pairs: bool,
        mesh_only: bool,
        exhaustive_hulls_only: bool,
        **kwargs,
    ):
        self._mesh_only = mesh_only
        self._tetrahedron_separation = tetrahedron_separation
        self._warp_shared_pairs = warp_shared_pairs
        super().__init__(**kwargs)
        if exhaustive_hulls_only and self.split_gjk_mpr:
            # More than one wave of warps still pays for long vertex scans.
            # Keep the queue-length fallback to one pair per lane for large batches.
            self._split_refine_total_num_threads *= 4
