# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses
import warnings
from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING, Literal

import numpy as np
import warp as wp

from ..core.reset import normalize_reset_world_mask
from ..exceptions import NewtonWarning
from ..geometry.broad_phase_nxn import BroadPhaseAllPairs, BroadPhaseExplicit
from ..geometry.broad_phase_sap import BroadPhaseSAP
from ..geometry.broad_phase_tree import _BroadPhaseImplicitTree
from ..geometry.collision_core import compute_tight_aabb_from_support
from ..geometry.contact_data import (
    CONTACT_SORT_SUB_KEY_BITS,
    ContactData,
    contact_passes_speculative_gap_check,
    contact_separation,
    contact_sort_key_layout,
    make_contact_sort_key_with_bits,
)
from ..geometry.contact_match import ContactMatcher
from ..geometry.contact_reduction import MAX_CONTACTS_PER_PAIR, NUM_NORMAL_BINS
from ..geometry.contact_reduction_body_pairs import (
    BodyPairReduction,
    build_group_reduction_config,
    build_reduction_groups,
)
from ..geometry.contact_reduction_global import MAX_DETERMINISTIC_CONTACTS, MAX_GROUP_ID
from ..geometry.contact_sort import ContactSorter
from ..geometry.flags import MeshProperties, ShapeFlags
from ..geometry.heightfield_recovery import HEIGHTFIELD_RECOVERY_DEPTH
from ..geometry.kernels import create_soft_contacts
from ..geometry.narrow_phase import _WARP_PAIR_BLOCK_DIM, NarrowPhase, _PipelineNarrowPhase
from ..geometry.sdf_contact import MESH_SDF_CLUSTER_MIN_EDGES, _pack_mesh_seams
from ..geometry.sdf_hydroelastic import HydroelasticSDF
from ..geometry.sdf_planar_recovery import (
    MeshRecoveryData,
    allocate_mesh_recovery,
    empty_mesh_recovery,
    reset_mesh_recovery,
)
from ..geometry.soft_contacts_heightfield import _HEIGHTFIELD_CELLS_PER_TASK, launch_soft_heightfield_contacts
from ..geometry.soft_contacts_mesh import (
    MeshContactData,
    MeshContactSorter,
    allocate_soft_mesh_contact_buffers,
    launch_soft_mesh_contacts,
)
from ..geometry.soft_contacts_sdf import (
    _SDF_COMPACTION_MIN_PAIRS,
    _SDF_SPECIALIZED_GEO_TYPES,
    launch_soft_ef_contacts,
    launch_soft_vertex_sdf_contacts,
)
from ..geometry.support_function import (
    GenericShapeData,
    SupportMapDataProvider,
    pack_mesh_ptr,
)
from ..geometry.tri_mesh_collision import TriMeshCollisionDetector
from ..geometry.types import GeoType
from ..geometry.utils import _INFINITE_PLANE_EXTENT, WARP_DETERMINISM_OFF, resolve_deterministic_mode
from ..sim.contacts import GENERATION_SENTINEL, Contacts
from ..sim.enums import BodyFlags
from ..sim.model import Model
from ..sim.shape_contact_pairs import (
    _shape_contact_pair_broad_phase_topology,
    _shape_contact_pair_count_for_mask,
    _shape_contact_pair_counts,
    _shape_contact_pair_override,
    _shape_contact_pair_sums_per_shape,
    _shape_contact_pair_topology,
)
from ..sim.state import State
from ..utils.deprecation import warn_deprecation

# Collision kernels follow the ``deterministic`` argument of the collision pipeline, not Warp's deterministic
# option, which rejects some of them.
wp.set_module_options(WARP_DETERMINISM_OFF)

if TYPE_CHECKING:
    from ..solvers.coupled.model_view import ModelView


def _explicit_mesh_support(
    model: Model | ModelView, shape_types: np.ndarray, routed: np.ndarray, colliding: np.ndarray
):
    """Extend the pipeline's support tables for meshes normally excluded by their flags."""
    # Variant models pack all mesh rows at finalize so a selection can
    # update the model's live tables without invalidating a pipeline copy.
    if model._has_variant_rows:
        return None
    mesh_indices = np.flatnonzero(routed & ~colliding & (shape_types == GeoType.MESH))
    if not mesh_indices.size:
        return None
    neighbors = model._convex_support_neighbors
    metadata = model._shape_support_data.numpy().copy()
    chunks = []
    _pack_mesh_seams(model.shape_source, mesh_indices.tolist(), metadata, chunks, len(neighbors))
    if not chunks:
        return None
    extra = np.concatenate(chunks)
    topology = wp.empty(len(neighbors) + len(extra), dtype=wp.int32, device=model.device)
    wp.copy(topology, neighbors, count=len(neighbors))
    topology[len(neighbors) :].assign(extra)
    return wp.array(metadata, dtype=wp.vec4i, device=model.device), topology


def _shape_collide_mask(model: Model, shape_count: int | None = None) -> np.ndarray:
    """Return a host mask for shapes participating in shape-shape collision.

    A variant row counts when any variant shape it can hold collides, since a selection can
    change its flags after construction.
    """
    shape_flags = getattr(model, "shape_flags", None)
    if shape_flags is None:
        count = model.shape_count if shape_count is None else shape_count
        return np.ones(count, dtype=bool)

    flags = model._shape_option_flags() if model._has_variant_rows else shape_flags.numpy()
    if shape_count is not None and len(flags) != shape_count:
        raise ValueError("model.shape_flags and model.shape_type must have the same length")
    return (flags & int(ShapeFlags.COLLIDE_SHAPES)) != 0


@dataclasses.dataclass(frozen=True)
class _VariantOptions:
    """The variant shapes that variant rows can hold, so that routing and capacities cover all of them.

    A row of a body can hold the variant shape of its role at its position in any of the body's variants.
    """

    shape_count: int
    set_options: list[tuple[np.ndarray, np.ndarray, np.ndarray]]
    """Per variant set, its bodies' first rows and each option's row offset and variant shape."""
    variant_types: np.ndarray
    """Shape type of each variant shape."""
    variant_collides: np.ndarray
    """Whether each variant shape collides with shapes."""
    row_mask: np.ndarray
    """Whether each shape is a variant row."""

    def any(self, variant_mask: np.ndarray) -> np.ndarray:
        """Per shape, whether it is a variant row that can hold a variant shape in ``variant_mask``."""
        mask = np.zeros(self.shape_count, dtype=bool)
        for row_starts, offsets, options in self.set_options:
            mask[row_starts[:, None] + np.unique(offsets[variant_mask[options]])] = True
        return mask

    def may_be(self, shape_types: np.ndarray, types: tuple[int, ...], colliding_only: bool = True) -> np.ndarray:
        """Per shape, whether it is or can become one of ``types``, counting only colliding variant shapes by default."""
        variant_mask = np.isin(self.variant_types, types)
        if colliding_only:
            variant_mask &= self.variant_collides
        return np.isin(shape_types, types) | self.any(variant_mask)

    def reachable(self, shape_mask: np.ndarray) -> np.ndarray:
        """Per variant shape, whether a variant row in ``shape_mask`` can hold it."""
        mask = np.zeros(len(self.variant_types), dtype=bool)
        for row_starts, offsets, options in self.set_options:
            offset_values, option_offset = np.unique(offsets, return_inverse=True)
            offset_in_mask = shape_mask[row_starts[:, None] + offset_values].any(axis=0)
            mask[options[offset_in_mask[option_offset]]] = True
        return mask

    def type_bits(self) -> tuple[np.ndarray, np.ndarray]:
        """Variant rows and, for each, a bit per type of the colliding variant shapes it can hold."""
        bits = np.zeros(self.shape_count, dtype=np.int64)
        for row_starts, offsets, options in self.set_options:
            option_bits = np.where(
                self.variant_collides[options], np.left_shift(1, self.variant_types[options].astype(np.int64)), 0
            )
            offset_values, option_offset = np.unique(offsets, return_inverse=True)
            offset_bits = np.zeros(len(offset_values), dtype=np.int64)
            np.bitwise_or.at(offset_bits, option_offset, option_bits)
            bits[row_starts[:, None] + offset_values] |= offset_bits
        rows = np.flatnonzero(self.row_mask)
        return rows, bits[rows]


def _variant_options(model: Model) -> _VariantOptions | None:
    """The variant shapes the model's variant rows can hold, or ``None`` without variant rows."""
    if not model._has_variant_rows:
        return None
    set_options = model._variant_set_options()
    row_mask = np.zeros(model.shape_count, dtype=bool)
    for row_starts, offsets, _options in set_options:
        row_mask[row_starts[:, None] + np.unique(offsets)] = True
    geometry = model._variant_shape_geometry
    return _VariantOptions(
        shape_count=model.shape_count,
        set_options=set_options,
        variant_types=geometry["shape_type"].numpy(),
        variant_collides=(geometry["shape_flags"].numpy() & int(ShapeFlags.COLLIDE_SHAPES)) != 0,
        row_mask=row_mask,
    )


def _shape_may_be_mesh(
    model: Model, shape_types: np.ndarray, variant_options: _VariantOptions | None, colliding_only: bool = True
) -> np.ndarray:
    """Shapes that are, or as variant rows can become, meshes or heightfields."""
    mesh_types = (int(GeoType.MESH), int(GeoType.HFIELD))
    if variant_options is None:
        return np.isin(shape_types, mesh_types)
    return variant_options.may_be(shape_types, mesh_types, colliding_only)


def _shape_may_have_sdf_edges(
    model: Model, shape_count: int, variant_options: _VariantOptions | None, colliding_only: bool = True
) -> np.ndarray:
    """Shapes that have, or as variant rows can hold a shape with, texture-SDF edge data."""
    if getattr(model, "_shape_sdf_index", None) is None or getattr(model, "_shape_edge_range", None) is None:
        return np.zeros(shape_count, dtype=bool)
    mask = (model._shape_sdf_index.numpy() >= 0) & (model._shape_edge_range.numpy()[:, 1] > 0)
    if variant_options is not None:
        geometry = model._variant_shape_geometry
        variant_edges = (geometry["_shape_sdf_index"].numpy() >= 0) & (geometry["_shape_edge_range"].numpy()[:, 1] > 0)
        if colliding_only:
            variant_edges &= variant_options.variant_collides
        mask |= variant_options.any(variant_edges)
    return mask


_ANALYTIC_PRIMITIVE_PAIRS = frozenset(
    {
        (int(GeoType.PLANE), int(GeoType.SPHERE)),
        (int(GeoType.PLANE), int(GeoType.CAPSULE)),
        (int(GeoType.PLANE), int(GeoType.ELLIPSOID)),
        (int(GeoType.PLANE), int(GeoType.BOX)),
        (int(GeoType.SPHERE), int(GeoType.SPHERE)),
        (int(GeoType.SPHERE), int(GeoType.CAPSULE)),
        (int(GeoType.SPHERE), int(GeoType.BOX)),
        (int(GeoType.CAPSULE), int(GeoType.CAPSULE)),
    }
)


def _pair_requires_generic_convex_narrow_phase(
    type_a: int,
    type_b: int,
) -> bool:
    """Return whether a sorted shape-type pair can reach GJK/MPR."""
    type_a, type_b = min(type_a, type_b), max(type_a, type_b)
    if type_a in (int(GeoType.HFIELD), int(GeoType.MESH)):
        return False
    if type_b in (int(GeoType.HFIELD), int(GeoType.MESH)):
        return False
    return (type_a, type_b) not in _ANALYTIC_PRIMITIVE_PAIRS


# Indexed by raw shape type, so GeoType values must be their own positions.
_GENERIC_CONVEX_PAIR_LOOKUP = np.array(
    [
        [_pair_requires_generic_convex_narrow_phase(int(type_a), int(type_b)) for type_b in GeoType]
        for type_a in GeoType
    ],
    dtype=bool,
)


@wp.struct
class ContactWriterData:
    """Contact writer data for collide write_contact function."""

    contact_max: int
    shape_index_bits: int
    sub_key_bits: int
    # Body information arrays (for transforming to body-local coordinates)
    body_q: wp.array[wp.transform]
    shape_body: wp.array[int]
    shape_gap: wp.array[float]
    # Output arrays
    contact_count: wp.array[int]
    out_shape0: wp.array[int]
    out_shape1: wp.array[int]
    out_point0: wp.array[wp.vec3]
    out_point1: wp.array[wp.vec3]
    out_offset0: wp.array[wp.vec3]
    out_offset1: wp.array[wp.vec3]
    out_normal: wp.array[wp.vec3]
    out_margin0: wp.array[float]
    out_margin1: wp.array[float]
    out_tids: wp.array[int]
    # Per-contact shape properties, empty arrays if not enabled.
    # Zero-values indicate that no per-contact shape properties are set for this contact
    out_stiffness: wp.array[float]
    out_damping: wp.array[float]
    out_friction: wp.array[float]
    out_sort_key: wp.array[wp.int64]
    # Speculative-contact inputs. Empty arrays and zero scalars when disabled.
    shape_transform: wp.array[wp.transform]
    shape_linear_velocity: wp.array[wp.vec3]
    shape_angular_velocity: wp.array[wp.vec3]
    collision_update_dt: float
    max_speculative_extension: float


@wp.func
def _write_contact_at_index(
    contact_data: ContactData,
    writer_data: ContactWriterData,
    index: int,
    normal_a_to_b: wp.vec3,
):
    """Write a previously accepted contact at a reserved output index."""
    if index >= writer_data.contact_max:
        return

    writer_data.out_shape0[index] = contact_data.shape_a
    writer_data.out_shape1[index] = contact_data.shape_b

    body0 = writer_data.shape_body[contact_data.shape_a]
    body1 = writer_data.shape_body[contact_data.shape_b]
    X_wa = wp.transform_identity() if body0 == -1 else writer_data.body_q[body0]
    X_wb = wp.transform_identity() if body1 == -1 else writer_data.body_q[body1]
    rotation_a = wp.transform_get_rotation(X_wa)
    rotation_b = wp.transform_get_rotation(X_wb)

    # Apply witness offsets after subtracting the body origins to retain their precision.
    relative_a = contact_data.contact_point_center - wp.transform_get_translation(X_wa)
    relative_b = contact_data.contact_point_center - wp.transform_get_translation(X_wb)
    half_distance = 0.5 * contact_data.contact_distance
    point_a = relative_a - normal_a_to_b * (half_distance + contact_data.radius_eff_a)
    point_b = relative_b + normal_a_to_b * (half_distance + contact_data.radius_eff_b)
    writer_data.out_point0[index] = wp.quat_rotate_inv(rotation_a, point_a)
    writer_data.out_point1[index] = wp.quat_rotate_inv(rotation_b, point_b)

    offset_mag_a = contact_data.radius_eff_a + contact_data.margin_a
    offset_mag_b = contact_data.radius_eff_b + contact_data.margin_b
    writer_data.out_offset0[index] = wp.quat_rotate_inv(rotation_a, offset_mag_a * normal_a_to_b)
    writer_data.out_offset1[index] = wp.quat_rotate_inv(rotation_b, -offset_mag_b * normal_a_to_b)
    writer_data.out_normal[index] = normal_a_to_b
    writer_data.out_margin0[index] = offset_mag_a
    writer_data.out_margin1[index] = offset_mag_b
    writer_data.out_tids[index] = 0

    if writer_data.out_stiffness.shape[0] > 0:
        writer_data.out_stiffness[index] = contact_data.contact_stiffness
        writer_data.out_damping[index] = contact_data.contact_damping
        writer_data.out_friction[index] = contact_data.contact_friction_scale

    if writer_data.out_sort_key.shape[0] > 0:
        writer_data.out_sort_key[index] = make_contact_sort_key_with_bits(
            contact_data.shape_a,
            contact_data.shape_b,
            contact_data.sort_sub_key,
            writer_data.shape_index_bits,
            writer_data.sub_key_bits,
        )


@wp.func
def write_contact(
    contact_data: ContactData,
    writer_data: ContactWriterData,
    output_index: int,
) -> bool:
    """
    Write a contact to the output arrays using ContactData and ContactWriterData.

    Args:
        contact_data: ContactData struct containing contact information
        writer_data: ContactWriterData struct containing body info and output arrays
        output_index: If -1, use atomic_add to get the next available index if contact distance is less than margin. If >= 0, use this index directly and skip margin check.
    """
    index = output_index
    if index < 0:
        contact_gap = writer_data.shape_gap[contact_data.shape_a] + writer_data.shape_gap[contact_data.shape_b]
        if contact_separation(contact_data) > contact_gap:
            return False
        index = wp.atomic_add(writer_data.contact_count, 0, 1)
    normal = wp.normalize(contact_data.contact_normal_a_to_b)
    _write_contact_at_index(contact_data, writer_data, index, normal)
    return index < writer_data.contact_max


@wp.func
def write_contact_speculative(
    contact_data: ContactData,
    writer_data: ContactWriterData,
    output_index: int,
) -> bool:
    """Write a present or exactly predicted contact to the output arrays."""
    contact_data.gap_sum = writer_data.shape_gap[contact_data.shape_a] + writer_data.shape_gap[contact_data.shape_b]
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
            return False
        index = wp.atomic_add(writer_data.contact_count, 0, 1)

    normal = wp.normalize(contact_data.contact_normal_a_to_b)
    _write_contact_at_index(contact_data, writer_data, index, normal)
    return index < writer_data.contact_max


@wp.func
def _mesh_surface_velocity(
    shape: int,
    point_world: wp.vec3,
    shape_scale: wp.array[wp.vec3],
    shape_transform: wp.array[wp.transform],
    shape_source_ptr: wp.array[wp.handle],
    shape_mesh_properties: wp.array[int],
) -> wp.vec3:
    """Interpolate a mesh shape's local surface velocity at a world-space point."""
    if not (shape_mesh_properties[shape] & int(MeshProperties.SURFACE_VELOCITY)):
        return wp.vec3(0.0)

    mesh_id = shape_source_ptr[shape]
    if not mesh_id:
        return wp.vec3(0.0)

    scale = shape_scale[shape]
    X_ws = shape_transform[shape]
    point_local = wp.cw_div(wp.transform_point(wp.transform_inverse(X_ws), point_world), scale)
    query = wp.mesh_query_point_no_sign(mesh_id, point_local, 1.0e11)
    if not query.result:
        return wp.vec3(0.0)

    velocity_local = wp.mesh_eval_velocity(mesh_id, query.face, query.u, query.v)
    return wp.transform_vector(X_ws, wp.cw_mul(velocity_local, scale))


@wp.kernel(enable_backward=False)
def eval_rigid_contact_surface_velocities(
    contact_count: wp.array[int],
    contact_shape0: wp.array[int],
    contact_shape1: wp.array[int],
    contact_point0: wp.array[wp.vec3],
    contact_point1: wp.array[wp.vec3],
    body_q: wp.array[wp.transform],
    shape_body: wp.array[int],
    shape_scale: wp.array[wp.vec3],
    shape_transform: wp.array[wp.transform],
    shape_source_ptr: wp.array[wp.handle],
    shape_mesh_properties: wp.array[int],
    contact_surface_velocity: wp.array[wp.vec3],
):
    """Evaluate world-space relative mesh surface velocity for active rigid contacts."""
    tid = wp.tid()
    if tid >= contact_count[0]:
        return

    shape0 = contact_shape0[tid]
    shape1 = contact_shape1[tid]
    body0 = shape_body[shape0]
    body1 = shape_body[shape1]
    X_wb0 = wp.transform_identity() if body0 < 0 else body_q[body0]
    X_wb1 = wp.transform_identity() if body1 < 0 else body_q[body1]
    point0_world = wp.transform_point(X_wb0, contact_point0[tid])
    point1_world = wp.transform_point(X_wb1, contact_point1[tid])
    velocity0_world = _mesh_surface_velocity(
        shape0, point0_world, shape_scale, shape_transform, shape_source_ptr, shape_mesh_properties
    )
    velocity1_world = _mesh_surface_velocity(
        shape1, point1_world, shape_scale, shape_transform, shape_source_ptr, shape_mesh_properties
    )
    contact_surface_velocity[tid] = velocity1_world - velocity0_world


@wp.kernel(enable_backward=False)
def _record_reduction_overflow(
    insert_failures: wp.array[wp.int32],
    buffer_overflows: wp.array[wp.int32],
    overflow: wp.array[wp.int32],
):
    """Raise the contact stream's overflow flag if the reducer lost contacts; the pass start clears it."""
    if insert_failures[0] > 0 or buffer_overflows[0] > 0:
        overflow[0] = 1


@wp.kernel(enable_backward=False)
def _record_body_pair_fallback(group_fallback: wp.array[wp.int32], fallback: wp.array[wp.int32]):
    """Raise the contact stream's fallback flag if body-pair reduction fell back this pass."""
    if group_fallback[0] != 0:
        fallback[0] = 1


# Buffers whose use CollisionPipeline.buffer_usage() reports, in the order of the usage record, with the
# argument that sets each capacity.
_BUFFER_USAGE_OPTIONS = {
    "broad_phase_pairs": "shape_pairs_max",
    "triangle_pairs": "max_triangle_pairs",
    "contact_reduction": "max_triangle_pairs",
    "contact_reduction_hashtable": "contact_reduction_hashtable_size_factor or max_triangle_pairs",
    "rigid_contacts": "rigid_contact_max",
    "hydroelastic_broad_phase_blocks": "HydroelasticSDF.Config.buffer_fraction or buffer_mult_broad",
    "hydroelastic_iso_subblocks_0": "HydroelasticSDF.Config.buffer_fraction or buffer_mult_iso",
    "hydroelastic_iso_subblocks_1": "HydroelasticSDF.Config.buffer_fraction or buffer_mult_iso",
    "hydroelastic_iso_subblocks_2": "HydroelasticSDF.Config.buffer_fraction or buffer_mult_iso",
    "hydroelastic_iso_voxels": "HydroelasticSDF.Config.buffer_fraction or buffer_mult_iso",
    "hydroelastic_face_contacts": "HydroelasticSDF.Config.buffer_fraction or buffer_mult_contact",
    "hydroelastic_contact_reduction_hashtable": "HydroelasticSDF.Config.contact_reduction_hashtable_size_factor",
}
_BUFFER_USAGE_NAMES = tuple(_BUFFER_USAGE_OPTIONS)
# The hydroelastic stage reports its own overflows; the pipeline only records their use.
_BUFFER_USAGE_HYDROELASTIC_SLOT = _BUFFER_USAGE_NAMES.index("hydroelastic_broad_phase_blocks")
# Collision passes between host checks of the usage record for overflows.
_BUFFER_USAGE_POLL_INTERVAL = 120


@wp.func
def _record_usage(usage: wp.array[wp.int32], slot: int, needed: int, dropped: bool):
    """Keep the peak need of one buffer and count the passes in which it dropped data."""
    usage[2 * slot] = wp.max(usage[2 * slot], needed)
    if dropped:
        usage[2 * slot + 1] = usage[2 * slot + 1] + 1


@wp.kernel(enable_backward=False)
def _record_buffer_usage(
    broad_phase_count: wp.array[wp.int32],
    broad_phase_capacity: int,
    triangle_count: wp.array[wp.int32],
    triangle_capacity: int,
    reduction_count: wp.array[wp.int32],
    reduction_overflows: wp.array[wp.int32],
    reduction_capacity: int,
    hashtable_active_slots: wp.array[wp.int32],
    hashtable_capacity: int,
    hashtable_insert_failures: wp.array[wp.int32],
    contact_count: wp.array[wp.int32],
    contact_capacity: int,
    usage: wp.array[wp.int32],
):
    """Update the usage record from this pass's counters; a negative capacity marks an absent buffer."""
    count = broad_phase_count[0]
    _record_usage(usage, 0, count, count > broad_phase_capacity)
    if triangle_capacity >= 0:
        count = triangle_count[0]
        _record_usage(usage, 1, count, count > triangle_capacity)
    if reduction_capacity >= 0:
        # A full reducer rolls its counter back and counts the lost candidates separately.
        _record_usage(usage, 2, reduction_count[0] + reduction_overflows[0], reduction_overflows[0] > 0)
    if hashtable_capacity >= 0:
        _record_usage(usage, 3, hashtable_active_slots[hashtable_capacity], hashtable_insert_failures[0] > 0)
    count = contact_count[0]
    _record_usage(usage, 4, count, count > contact_capacity)
    # The Contacts buffer can change between passes, so keep the capacity this pass checked.
    usage[usage.shape[0] - 1] = contact_capacity


@wp.kernel(enable_backward=False)
def _record_hydroelastic_usage(
    broad_count: wp.array[wp.int32],
    broad_capacity: int,
    subblock_count_0: wp.array[wp.int32],
    subblock_capacity_0: int,
    subblock_count_1: wp.array[wp.int32],
    subblock_capacity_1: int,
    subblock_count_2: wp.array[wp.int32],
    subblock_capacity_2: int,
    voxel_count: wp.array[wp.int32],
    voxel_capacity: int,
    face_count: wp.array[wp.int32],
    face_overflows: wp.array[wp.int32],
    face_capacity: int,
    hashtable_active_slots: wp.array[wp.int32],
    hashtable_capacity: int,
    hashtable_insert_failures: wp.array[wp.int32],
    first_slot: int,
    usage: wp.array[wp.int32],
):
    """Update the usage record from this pass's hydroelastic stage counters."""
    _record_usage(usage, first_slot, broad_count[0], broad_count[0] > broad_capacity)
    _record_usage(usage, first_slot + 1, subblock_count_0[0], subblock_count_0[0] > subblock_capacity_0)
    _record_usage(usage, first_slot + 2, subblock_count_1[0], subblock_count_1[0] > subblock_capacity_1)
    _record_usage(usage, first_slot + 3, subblock_count_2[0], subblock_count_2[0] > subblock_capacity_2)
    _record_usage(usage, first_slot + 4, voxel_count[0], voxel_count[0] > voxel_capacity)
    # Like the mesh reducer, the face buffer rolls its counter back and counts the lost faces separately.
    # With pre-pruning it reserves whole batches instead, so its counter can pass the capacity.
    faces = face_count[0] + face_overflows[0]
    _record_usage(usage, first_slot + 5, faces, face_overflows[0] > 0 or faces > face_capacity)
    if hashtable_capacity >= 0:
        _record_usage(
            usage,
            first_slot + 6,
            hashtable_active_slots[hashtable_capacity],
            hashtable_insert_failures[0] > 0,
        )


_EMPTY_AABB_EXTENT = wp.constant(1.0e30)
_TETRAHEDRON_AABB_MIN_SHAPE_COUNT = 128


@cache
def _create_shape_aabb_kernel(tight_tetrahedra: bool = False) -> wp.Kernel:
    """Specialize tetrahedral bounds without changing other pipelines' kernel body."""

    kernel_module = f"compute_shape_aabbs_{tight_tetrahedra}"
    wp.set_module_options(WARP_DETERMINISM_OFF, module=kernel_module)

    @wp.kernel(enable_backward=False, module=kernel_module)
    def compute_shape_aabbs(
        body_q: wp.array[wp.transform],
        shape_transform: wp.array[wp.transform],
        shape_body: wp.array[int],
        shape_type: wp.array[int],
        shape_scale: wp.array[wp.vec3],
        shape_interior_point: wp.array[wp.vec3],
        shape_collision_radius: wp.array[float],
        shape_source_ptr: wp.array[wp.handle],
        shape_margin: wp.array[float],
        shape_gap: wp.array[float],
        shape_collision_aabb_lower: wp.array[wp.vec3],
        shape_collision_aabb_upper: wp.array[wp.vec3],
        shape_flags: wp.array[wp.int32],
        shape_variant_row: wp.array[wp.bool],
        # Fused counter arrays — zeroed by thread 0 to avoid separate kernel launches.
        contact_counters: wp.array[wp.int32],
        contact_generation: wp.array[wp.int32],
        broad_phase_pair_count: wp.array[wp.int32],
        num_contact_counters: int,
        recovery: MeshRecoveryData,
        # Shapes to update, one per thread; null updates every shape.
        shape_subset: wp.array[wp.int32],
        # outputs
        aabb_lower: wp.array[wp.vec3],
        aabb_upper: wp.array[wp.vec3],
        geom_data: wp.array[wp.vec4],
        geom_xform: wp.array[wp.transform],
        geom_interior_point: wp.array[wp.vec3],
        narrow_phase_counters: wp.array[wp.int32],
    ):
        """Compute AABBs, narrow-phase geometry data, and zero collision counters.

        Fuses AABB computation, narrow-phase data preparation, contact counter
        zeroing, and generation bumping into a single kernel launch.
        """
        tid = wp.tid()
        shape_id = tid
        if shape_subset:
            shape_id = shape_subset[tid]

        # Clear collision counters and bump the contact generation before
        # either broad or narrow phase can consume their work queues.
        if tid == 0:
            for c in range(num_contact_counters):
                contact_counters[c] = 0
            g = contact_generation[0]
            if g == 2147483647:
                g = 0
            else:
                g = g + 1
            contact_generation[0] = g
            broad_phase_pair_count[0] = 0
            if recovery.keys.shape[0] > 0:
                reset_mesh_recovery(recovery)
                recovery.generation[0] = g
            for c in range(narrow_phase_counters.shape[0]):
                narrow_phase_counters[c] = 0

        # Empty variant rows have their collision flags cleared; give them an empty AABB because broad
        # phases include every row that could hold a colliding variant shape.
        if shape_variant_row.shape[0] > 0 and shape_variant_row[shape_id]:
            if (shape_flags[shape_id] & (ShapeFlags.COLLIDE_SHAPES | ShapeFlags.COLLIDE_PARTICLES)) == 0:
                aabb_lower[shape_id] = wp.vec3(_EMPTY_AABB_EXTENT)
                aabb_upper[shape_id] = wp.vec3(-_EMPTY_AABB_EXTENT)
                return

        rigid_id = shape_body[shape_id]
        geo_type = shape_type[shape_id]

        # Compute world transform
        if rigid_id == -1:
            X_ws = shape_transform[shape_id]
        else:
            X_ws = wp.transform_multiply(body_q[rigid_id], shape_transform[shape_id])

        pos = wp.transform_get_translation(X_ws)
        orientation = wp.transform_get_rotation(X_ws)

        margin = shape_margin[shape_id]

        # Enlarge AABB by per-shape effective gap for contact detection
        effective_gap = margin + shape_gap[shape_id]
        margin_vec = wp.vec3(effective_gap, effective_gap, effective_gap)

        # Check if this is an infinite plane or a shape with a pre-computed local AABB
        scale = shape_scale[shape_id]
        is_infinite_plane = (geo_type == GeoType.PLANE) and (scale[0] == 0.0 and scale[1] == 0.0)
        has_local_aabb = geo_type == GeoType.MESH or geo_type == GeoType.HFIELD or geo_type == GeoType.CONVEX_MESH

        tetrahedron = False
        if wp.static(tight_tetrahedra):
            if geo_type == GeoType.CONVEX_MESH:
                tetrahedron = wp.mesh_get(shape_source_ptr[shape_id]).points.shape[0] == 4

        geom_scale = scale

        if is_infinite_plane:
            # Clamp to the half space the plane bounds, replacing a bounding-sphere
            # fallback whose 1e6 m cube made every shape a permanent ground-plane
            # candidate. A nearly-aligned normal's surface rises by
            # (|n_j| + |n_k|) * d / |n_i| at lateral offset d from the anchor, so
            # bounding d by the reach this AABB itself admits keeps the clamp
            # conservative for every shape it does not already prune laterally; a
            # tilted plane's rise exceeds that reach and the bound stays unbounded.
            normal = wp.quat_rotate(orientation, wp.vec3(0.0, 0.0, 1.0))
            half_extents = wp.vec3(_INFINITE_PLANE_EXTENT)
            lo = pos - half_extents - margin_vec
            hi = pos + half_extents + margin_vec
            for i in range(3):
                n_i = normal[i]
                # Below this the rise exceeds the plane extent, and the division stays well conditioned.
                if wp.abs(n_i) > 0.5:
                    lateral = wp.abs(normal[(i + 1) % 3]) + wp.abs(normal[(i + 2) % 3])
                    rise = lateral * _INFINITE_PLANE_EXTENT / wp.abs(n_i)
                    if n_i > 0.0:
                        hi[i] = wp.min(hi[i], pos[i] + rise + effective_gap)
                    else:
                        lo[i] = wp.max(lo[i], pos[i] - rise - effective_gap)
            aabb_lower[shape_id] = lo
            aabb_upper[shape_id] = hi
        elif geo_type == GeoType.SPHERE:
            radius = scale[0]
            half_extents = wp.vec3(radius, radius, radius)
            aabb_lower[shape_id] = pos - half_extents - margin_vec
            aabb_upper[shape_id] = pos + half_extents + margin_vec
        elif geo_type == GeoType.BOX:
            # The absolute rotation maps local half-extents to exact world AABB extents.
            r0 = wp.quat_rotate(orientation, wp.vec3(1.0, 0.0, 0.0))
            r1 = wp.quat_rotate(orientation, wp.vec3(0.0, 1.0, 0.0))
            r2 = wp.quat_rotate(orientation, wp.vec3(0.0, 0.0, 1.0))
            half_extents = wp.vec3(
                wp.abs(r0[0]) * scale[0] + wp.abs(r1[0]) * scale[1] + wp.abs(r2[0]) * scale[2],
                wp.abs(r0[1]) * scale[0] + wp.abs(r1[1]) * scale[1] + wp.abs(r2[1]) * scale[2],
                wp.abs(r0[2]) * scale[0] + wp.abs(r1[2]) * scale[1] + wp.abs(r2[2]) * scale[2],
            )
            aabb_lower[shape_id] = pos - half_extents - margin_vec
            aabb_upper[shape_id] = pos + half_extents + margin_vec
        elif geo_type == GeoType.CAPSULE:
            radius = scale[0]
            half_height = scale[1]
            axis = wp.quat_rotate(orientation, wp.vec3(0.0, 0.0, 1.0))
            half_extents = wp.vec3(radius, radius, radius) + wp.abs(axis) * half_height
            aabb_lower[shape_id] = pos - half_extents - margin_vec
            aabb_upper[shape_id] = pos + half_extents + margin_vec
        elif geo_type == GeoType.CYLINDER:
            radius = scale[0]
            half_height = scale[1]
            barrel_radius = scale[2]
            # Imported MuJoCo site display sizes may use scale[2] without barrel semantics.
            if barrel_radius >= half_height and barrel_radius > 0.0:
                radius += (half_height * half_height) / (
                    barrel_radius + wp.sqrt(barrel_radius * barrel_radius - half_height * half_height)
                )
            r0 = wp.quat_rotate(orientation, wp.vec3(1.0, 0.0, 0.0))
            r1 = wp.quat_rotate(orientation, wp.vec3(0.0, 1.0, 0.0))
            r2 = wp.quat_rotate(orientation, wp.vec3(0.0, 0.0, 1.0))
            half_extents = wp.vec3(
                radius * wp.sqrt(r0[0] * r0[0] + r1[0] * r1[0]) + half_height * wp.abs(r2[0]),
                radius * wp.sqrt(r0[1] * r0[1] + r1[1] * r1[1]) + half_height * wp.abs(r2[1]),
                radius * wp.sqrt(r0[2] * r0[2] + r1[2] * r1[2]) + half_height * wp.abs(r2[2]),
            )
            aabb_lower[shape_id] = pos - half_extents - margin_vec
            aabb_upper[shape_id] = pos + half_extents + margin_vec
        elif wp.static(tight_tetrahedra) and tetrahedron:
            # Four transformed vertices give exact tetrahedral bounds. Keep the
            # scan bounded; larger hulls retain the cached local-box path.
            mesh = wp.mesh_get(shape_source_ptr[shape_id])
            rotation = wp.quat_to_matrix(orientation)
            lo = wp.vec3(1.0e30)
            hi = wp.vec3(-1.0e30)
            vertex_magnitude = float(0.0)
            for i in range(4):
                scaled_point = wp.cw_mul(mesh.points[i], scale)
                vertex_magnitude = wp.max(vertex_magnitude, wp.max(wp.abs(scaled_point)))
                point = rotation * scaled_point + pos
                lo = wp.min(lo, point)
                hi = wp.max(hi, point)
            # Bound transform roundoff before translation can cancel a large
            # authoring offset. Final world coordinates alone understate it.
            magnitude = wp.max(wp.abs(pos)) + vertex_magnitude
            padding = margin_vec + wp.vec3(2.0e-6 * wp.max(1.0, magnitude))
            aabb_lower[shape_id] = lo - padding
            aabb_upper[shape_id] = hi + padding
        elif has_local_aabb:
            # Pre-computed local AABB transformed to world space.
            # Scale is already baked into shape_collision_aabb by the builder,
            # so we only need to handle the rotation here.
            local_lo = shape_collision_aabb_lower[shape_id]
            local_hi = shape_collision_aabb_upper[shape_id]
            if geo_type == GeoType.HFIELD:
                local_lo[2] -= HEIGHTFIELD_RECOVERY_DEPTH
            # Pad rounded gap and margin sums before adding them to the bounds.
            rounding = (wp.abs(shape_gap[shape_id]) + wp.abs(margin)) * (2.0 * 1.1920928955078125e-7)
            margin_vec = wp.vec3(effective_gap + rounding)

            center = (local_lo + local_hi) * 0.5
            half = (local_hi - local_lo) * 0.5

            # Rotate center to world frame
            world_center = wp.quat_rotate(orientation, center) + pos

            # Rotated AABB half-extents via abs of rotation matrix columns
            r0 = wp.quat_rotate(orientation, wp.vec3(1.0, 0.0, 0.0))
            r1 = wp.quat_rotate(orientation, wp.vec3(0.0, 1.0, 0.0))
            r2 = wp.quat_rotate(orientation, wp.vec3(0.0, 0.0, 1.0))

            world_half = wp.vec3(
                wp.abs(r0[0]) * half[0] + wp.abs(r1[0]) * half[1] + wp.abs(r2[0]) * half[2],
                wp.abs(r0[1]) * half[0] + wp.abs(r1[1]) * half[1] + wp.abs(r2[1]) * half[2],
                wp.abs(r0[2]) * half[0] + wp.abs(r1[2]) * half[1] + wp.abs(r2[2]) * half[2],
            )

            aabb_lower[shape_id] = world_center - world_half - margin_vec
            aabb_upper[shape_id] = world_center + world_half + margin_vec
        else:
            # Use support function to compute tight AABB
            # Create generic shape data
            shape_data = GenericShapeData()
            shape_data.shape_type = geo_type
            if geo_type == GeoType.PLANE:
                geom_scale = wp.vec3(scale[0] * 0.5, scale[1] * 0.5, 0.0)
            shape_data.scale = geom_scale
            shape_data.auxiliary = wp.vec3(0.0, 0.0, 0.0)
            shape_data.center = wp.vec3(0.0, 0.0, 0.0)

            # For CONVEX_MESH, pack the mesh ID.
            if geo_type == GeoType.CONVEX_MESH:
                shape_data.auxiliary = pack_mesh_ptr(shape_source_ptr[shape_id])

            data_provider = SupportMapDataProvider()

            # Compute tight AABB using helper function
            aabb_min_world, aabb_max_world = compute_tight_aabb_from_support(
                shape_data, orientation, pos, data_provider
            )

            aabb_lower[shape_id] = aabb_min_world - margin_vec
            aabb_upper[shape_id] = aabb_max_world + margin_vec

        # Narrow-phase geometry data (reuses X_ws and scale already computed above)
        geom_data[shape_id] = wp.vec4(geom_scale[0], geom_scale[1], geom_scale[2], margin)
        geom_xform[shape_id] = X_ws
        # Scale the cached centroid with the same live scale used by the support map.
        if shape_interior_point:
            point = wp.vec3(0.0)
            if geo_type == GeoType.CONVEX_MESH:
                point = wp.cw_mul(shape_interior_point[shape_id], scale)
            geom_interior_point[shape_id] = point

    return compute_shape_aabbs


compute_shape_aabbs = _create_shape_aabb_kernel()


@wp.kernel(enable_backward=False)
def _mask_collision_groups(
    shape_body: wp.array[int],
    groups: wp.array[int],
    body_active: wp.array[int],
    masked_groups: wp.array[int],
):
    i = wp.tid()
    body = shape_body[i]
    masked_groups[i] = 0 if body >= 0 and body_active[body] == 0 else groups[i]


@wp.kernel(enable_backward=False)
def compute_shape_velocities(
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_com: wp.array[wp.vec3],
    shape_body: wp.array[int],
    shape_transform: wp.array[wp.transform],
    shape_collision_aabb_lower: wp.array[wp.vec3],
    shape_collision_aabb_upper: wp.array[wp.vec3],
    shape_collision_radius: wp.array[float],
    shape_gap: wp.array[float],
    collision_update_dt: float,
    max_speculative_extension: float,
    # outputs
    shape_linear_velocity: wp.array[wp.vec3],
    shape_angular_velocity: wp.array[wp.vec3],
    shape_search_gap: wp.array[float],
    shape_displacement: wp.array[wp.vec3],
    shape_aabb_lower: wp.array[wp.vec3],
    shape_aabb_upper: wp.array[wp.vec3],
):
    """Compute shape motion and expand its AABB over the prediction horizon.

    ``shape_displacement`` is the world-space shape-origin velocity, including
    the ``angular_velocity x COM_offset`` contribution, multiplied by
    ``collision_update_dt``. Angular travel expands the AABB separately.
    ``angular_speed_bound`` is the resulting conservative linear speed [m/s]
    at the shape bound, not an angular speed [rad/s].
    """
    shape_id = wp.tid()
    body_id = shape_body[shape_id]
    if body_id == -1:
        shape_linear_velocity[shape_id] = wp.vec3(0.0)
        shape_angular_velocity[shape_id] = wp.vec3(0.0)
        shape_search_gap[shape_id] = shape_gap[shape_id]
        shape_displacement[shape_id] = wp.vec3(0.0)
        return

    X_wb = body_q[body_id]
    X_ws = wp.transform_multiply(X_wb, shape_transform[shape_id])
    shape_origin_world = wp.transform_get_translation(X_ws)
    com_world = wp.transform_point(X_wb, body_com[body_id])
    twist = body_qd[body_id]
    com_velocity = wp.spatial_top(twist)
    angular_velocity = wp.spatial_bottom(twist)
    shape_origin_velocity = com_velocity + wp.cross(angular_velocity, shape_origin_world - com_world)
    shape_linear_velocity[shape_id] = shape_origin_velocity
    shape_angular_velocity[shape_id] = angular_velocity

    local_lower = shape_collision_aabb_lower[shape_id]
    local_upper = shape_collision_aabb_upper[shape_id]
    furthest = wp.max(wp.abs(local_lower), wp.abs(local_upper))
    angular_radius = wp.max(wp.length(furthest), shape_collision_radius[shape_id])
    angular_speed_bound = wp.length(angular_velocity) * angular_radius
    search_extension = wp.min(
        (wp.length(shape_origin_velocity) + angular_speed_bound) * collision_update_dt,
        max_speculative_extension,
    )
    shape_search_gap[shape_id] = shape_gap[shape_id] + search_extension

    displacement = shape_origin_velocity * collision_update_dt
    angular_extension = angular_speed_bound * collision_update_dt
    cap = wp.vec3(max_speculative_extension)
    # Preserve absolute motion so pairwise subtraction retains relative velocity.
    shape_displacement[shape_id] = displacement
    angular_extension_vec = wp.min(wp.vec3(angular_extension), cap)
    shape_aabb_lower[shape_id] = shape_aabb_lower[shape_id] - angular_extension_vec
    shape_aabb_upper[shape_id] = shape_aabb_upper[shape_id] + angular_extension_vec


# Primitive pairs (GJK/MPR) produce up to 5 manifold contacts.
# Mesh-involved pairs (SDF + contact reduction) typically retain about 40.
_RIGID_CONTACTS_PER_PRIMITIVE_PAIR = 5
_RIGID_CONTACTS_PER_MESH_PAIR = 40
_RIGID_CONTACT_MAX_NEIGHBORS_PER_SHAPE = 20
_RIGID_CONTACT_MIN_CAPACITY = 1000
# Base Contacts storage: four int32, six vec3, and two float32 values per slot.
_RIGID_CONTACT_BASE_BYTES_PER_SLOT = 96
_RIGID_CONTACT_LARGE_BUFFER_BYTES = 256 * 1024 * 1024
# Per-pair worst cases of the narrow phase. Convex pairs write at most 4 manifold points plus the deepest
# contact. Mesh, heightfield and SDF pairs keep at most MAX_CONTACTS_PER_PAIR after contact reduction.
# Hydroelastic pairs can add one anchor contact per normal bin to their reduced contacts.
_CONVEX_PAIR_MAX_CONTACTS = 5
_MESH_PAIR_MAX_CONTACTS = MAX_CONTACTS_PER_PAIR
_HYDRO_PAIR_MAX_CONTACTS = MAX_CONTACTS_PER_PAIR + NUM_NORMAL_BINS


@dataclasses.dataclass(frozen=True)
class _RigidContactCountEstimate:
    """Diagnostic details for an automatically selected rigid-contact capacity."""

    capacity: int
    world_count: int
    primitive_count: int
    mesh_count: int
    plane_count: int
    pair_count: int
    pair_estimate_contacts_per_pair: int
    source: Literal["fallback", "minimum", "neighbor heuristic", "pair caps", "pair locality"]


def _estimate_rigid_contact_details(model: Model) -> _RigidContactCountEstimate:
    """Estimate rigid-contact capacity and retain its diagnostic inputs.

    With contact pairs, the estimate sums the narrow phase's per-pair contact cap over the pairs: 5 for
    convex pairs, ``MAX_CONTACTS_PER_PAIR`` for mesh, heightfield and SDF pairs, plus one anchor contact
    per normal bin for hydroelastic pairs. Every broad phase mode only produces pairs from this set, so
    the sum bounds the contact count when contact reduction is enabled. The non-plane pairs are capped
    by a spatial-locality budget of ``_RIGID_CONTACT_MAX_NEIGHBORS_PER_SHAPE`` neighbors per shape at the
    shape's own cap; where that cap binds, the capacity is an estimate rather than a bound.

    Without contact pairs, a linear neighbor-budget estimate assumes each non-plane shape contacts at
    most ``_RIGID_CONTACT_MAX_NEIGHBORS_PER_SHAPE`` others. The plane term (each plane vs all non-planes
    in its world) is evaluated per world when metadata is available.

    Args:
        model: The simulation model.

    Returns:
        The estimated capacity and its diagnostic inputs.
    """
    world_count = int(getattr(model, "world_count", 0) or 0)
    pair_count = int(getattr(model, "shape_contact_pair_count", 0) or 0)
    if not hasattr(model, "shape_type") or model.shape_type is None:
        return _RigidContactCountEstimate(
            capacity=_RIGID_CONTACT_MIN_CAPACITY,
            world_count=world_count,
            primitive_count=0,
            mesh_count=0,
            plane_count=0,
            pair_count=pair_count,
            pair_estimate_contacts_per_pair=0,
            source="fallback",
        )

    shape_types = model.shape_type.numpy()
    # Slot rows count as meshes if they can hold one.
    variant_options = _variant_options(model)
    colliding_mask = _shape_collide_mask(model, len(shape_types))
    if pair_count > 0:
        return _estimate_rigid_contact_from_pair_caps(model, shape_types, variant_options, colliding_mask)

    mesh_mask = colliding_mask & _shape_may_be_mesh(model, shape_types, variant_options)
    plane_mask = colliding_mask & (shape_types == int(GeoType.PLANE))
    non_plane_mask = colliding_mask & ~plane_mask
    num_meshes = int(np.count_nonzero(mesh_mask))
    num_non_planes = int(np.count_nonzero(non_plane_mask))
    num_primitives = num_non_planes - num_meshes
    num_planes = int(np.count_nonzero(plane_mask))

    # Weighted contacts from non-plane shape types.
    # Each shape's neighbor pairs are weighted by its type's contacts-per-pair.
    # Divide by 2 to avoid double-counting pairs.
    non_plane_contacts = (
        num_primitives * _RIGID_CONTACT_MAX_NEIGHBORS_PER_SHAPE * _RIGID_CONTACTS_PER_PRIMITIVE_PAIR
        + num_meshes * _RIGID_CONTACT_MAX_NEIGHBORS_PER_SHAPE * _RIGID_CONTACTS_PER_MESH_PAIR
    ) // 2

    # Weighted average contacts-per-pair based on the scene's shape mix.
    avg_cpp = (
        (num_primitives * _RIGID_CONTACTS_PER_PRIMITIVE_PAIR + num_meshes * _RIGID_CONTACTS_PER_MESH_PAIR)
        // max(num_non_planes, 1)
        if num_non_planes > 0
        else 0
    )

    # Plane contacts: each plane contacts all non-plane shapes *in its world*.
    # The naive global formula (num_planes * num_non_planes) is O(worlds²) when
    # both counts grow with the number of worlds.  Use per-world counts instead.
    plane_contacts = 0
    if num_planes > 0 and num_non_planes > 0:
        has_world_info = (
            hasattr(model, "shape_world")
            and model.shape_world is not None
            and hasattr(model, "world_count")
            and model.world_count > 0
        )
        shape_world = model.shape_world.numpy() if has_world_info else None

        if shape_world is not None and len(shape_world) == len(shape_types):
            global_mask = shape_world == -1
            local_mask = ~global_mask
            n_worlds = world_count

            global_planes = int(np.count_nonzero(global_mask & plane_mask))
            global_non_planes = int(np.count_nonzero(global_mask & non_plane_mask))

            local_plane_counts = np.bincount(shape_world[local_mask & plane_mask], minlength=n_worlds)[:n_worlds]
            local_non_plane_counts = np.bincount(shape_world[local_mask & non_plane_mask], minlength=n_worlds)[
                :n_worlds
            ]

            per_world_planes = local_plane_counts + global_planes
            per_world_non_planes = local_non_plane_counts + global_non_planes

            # Global-global pairs appear in every world slice; keep one copy.
            plane_pair_count = int(np.sum(per_world_planes * per_world_non_planes))
            if n_worlds > 1:
                plane_pair_count -= (n_worlds - 1) * global_planes * global_non_planes
            plane_contacts = plane_pair_count * avg_cpp
        else:
            # Fallback: exact type-weighted sum (correct for single-world models).
            plane_contacts = num_planes * (
                num_primitives * _RIGID_CONTACTS_PER_PRIMITIVE_PAIR + num_meshes * _RIGID_CONTACTS_PER_MESH_PAIR
            )

    total_contacts = non_plane_contacts + plane_contacts
    source = "neighbor heuristic"

    # Ensure minimum allocation
    capacity = max(_RIGID_CONTACT_MIN_CAPACITY, total_contacts)
    if capacity == _RIGID_CONTACT_MIN_CAPACITY and total_contacts < capacity:
        source = "minimum"
    return _RigidContactCountEstimate(
        capacity=capacity,
        world_count=world_count,
        primitive_count=num_primitives,
        mesh_count=num_meshes,
        plane_count=num_planes,
        pair_count=pair_count,
        pair_estimate_contacts_per_pair=max(avg_cpp, _RIGID_CONTACTS_PER_PRIMITIVE_PAIR),
        source=source,
    )


@dataclasses.dataclass(frozen=True)
class _RigidContactPairCaps:
    """Per-pair contact caps and spatial-locality budgets, global pairs (slot zero) first, then each world."""

    pairs: np.ndarray
    """Number of contact pairs per slot."""
    contacts: np.ndarray
    """Sum of the per-pair contact caps per slot."""
    locality: np.ndarray
    """Per-pair caps of the plane pairs plus the neighbor budget of the non-plane shapes, per slot."""
    routed_mask: np.ndarray
    mesh_mask: np.ndarray
    plane_mask: np.ndarray


def _rigid_contact_pair_caps(
    model: Model | ModelView,
    shape_types: np.ndarray,
    variant_options: _VariantOptions | None,
    colliding_mask: np.ndarray,
) -> _RigidContactPairCaps:
    """Sum the per-pair contact caps and the spatial-locality budget of the contact pairs of each slot."""
    shape_count = len(shape_types)
    _, supplied_pairs = _shape_contact_pair_override(model)
    supplied = supplied_pairs is not None
    if supplied:
        # The narrow phase routes every endpoint of a supplied pair array, and every variant shape such a row can
        # hold, also when their collision flags are off.
        routed_mask = np.zeros(shape_count, dtype=bool)
        routed_mask[supplied_pairs.numpy().ravel()] = True
    else:
        routed_mask = colliding_mask
    mesh_mask = routed_mask & _shape_may_be_mesh(model, shape_types, variant_options, colliding_only=not supplied)
    # Pairs of two shapes with SDF edges, except box-box pairs, take the mesh-mesh SDF path.
    sdf_edges = _shape_may_have_sdf_edges(model, shape_count, variant_options, colliding_only=not supplied)
    sdf_edge_mask = routed_mask & ~mesh_mask & sdf_edges
    fixed_box_mask = shape_types == int(GeoType.BOX)
    if variant_options is not None:
        fixed_box_mask &= ~variant_options.row_mask
    shape_flags = getattr(model, "shape_flags", None)
    hydro_mask = (
        (shape_flags.numpy() & int(ShapeFlags.HYDROELASTIC)) != 0
        if shape_flags is not None
        else np.zeros(shape_count, dtype=bool)
    )

    def count(mask):
        return _shape_contact_pair_counts(model, shape_mask=mask).astype(np.int64)

    def pair_caps(within):
        """Count the pairs with both shapes in ``within`` and sum their per-pair caps, per slot."""
        pairs = count(within)
        # Pairs of two hydroelastic shapes take the hydroelastic path; other mesh-involved pairs are reduced.
        hydro = count(within & hydro_mask)
        mesh = pairs - count(within & ~mesh_mask) - (hydro - count(within & hydro_mask & ~mesh_mask))
        sdf_edge = within & sdf_edge_mask
        sdf_edge_box = sdf_edge & fixed_box_mask
        mesh += count(sdf_edge) - count(sdf_edge_box)
        mesh -= count(sdf_edge & hydro_mask) - count(sdf_edge_box & hydro_mask)
        convex = pairs - mesh - hydro
        caps = convex * _CONVEX_PAIR_MAX_CONTACTS + mesh * _MESH_PAIR_MAX_CONTACTS + hydro * _HYDRO_PAIR_MAX_CONTACTS
        return pairs, caps

    pairs, pair_contacts = pair_caps(np.ones(shape_count, dtype=bool))

    # Dense pair graphs grow quadratically while a shape only touches a few neighbors at once. Plane pairs keep
    # their caps, since a ground plane can touch every shape on it; each non-plane shape gets
    # _RIGID_CONTACT_MAX_NEIGHBORS_PER_SHAPE neighbors at its own cap, halved because a pair has two shapes.
    # A global shape's budget counts toward the global slot.
    plane_shape = shape_types == int(GeoType.PLANE)
    _, nonplane_pair_contacts = pair_caps(~plane_shape)
    shape_cap = np.full(shape_count, _CONVEX_PAIR_MAX_CONTACTS, dtype=np.int64)
    shape_cap[mesh_mask | sdf_edge_mask] = _MESH_PAIR_MAX_CONTACTS
    shape_cap[hydro_mask] = _HYDRO_PAIR_MAX_CONTACTS
    active = routed_mask & ~plane_shape
    slot_count = len(pairs)
    # Bin by the worlds the pair counts use.
    shape_world = model.shape_world.numpy() if supplied else _shape_contact_pair_topology(model).shape_world
    shape_slot = np.clip(shape_world[:shape_count].astype(np.int64) + 1, 0, slot_count - 1)
    shape_budget = np.bincount(shape_slot[active], weights=shape_cap[active], minlength=slot_count)[:slot_count]
    nonplane_locality = shape_budget.astype(np.int64) * _RIGID_CONTACT_MAX_NEIGHBORS_PER_SHAPE // 2
    return _RigidContactPairCaps(
        pairs=pairs,
        contacts=pair_contacts,
        locality=pair_contacts - nonplane_pair_contacts + nonplane_locality,
        routed_mask=routed_mask,
        mesh_mask=mesh_mask,
        plane_mask=plane_shape,
    )


def _estimate_rigid_contact_from_pair_caps(
    model: Model,
    shape_types: np.ndarray,
    variant_options: _VariantOptions | None,
    colliding_mask: np.ndarray,
) -> _RigidContactCountEstimate:
    """Sum the per-pair contact caps over the model's contact pairs, capped by a spatial-locality budget."""
    caps = _rigid_contact_pair_caps(model, shape_types, variant_options, colliding_mask)
    total_pairs = int(caps.pairs.sum())
    pair_contacts = int(caps.contacts.sum())
    locality_cap = int(caps.locality.sum())
    total_contacts = min(pair_contacts, locality_cap)
    source = "pair caps" if pair_contacts <= locality_cap else "pair locality"
    if total_contacts < _RIGID_CONTACT_MIN_CAPACITY:
        source = "minimum"
    routed_mask = caps.routed_mask
    plane_count = int(np.count_nonzero(routed_mask & caps.plane_mask))
    mesh_count = int(np.count_nonzero(caps.mesh_mask))
    return _RigidContactCountEstimate(
        capacity=max(_RIGID_CONTACT_MIN_CAPACITY, total_contacts),
        world_count=int(getattr(model, "world_count", 0) or 0),
        primitive_count=int(np.count_nonzero(routed_mask)) - plane_count - mesh_count,
        mesh_count=mesh_count,
        plane_count=plane_count,
        pair_count=int(model.shape_contact_pair_count),
        pair_estimate_contacts_per_pair=pair_contacts // total_pairs,
        source=source,
    )


def _estimate_rigid_contact_max(model: Model) -> int:
    """Estimate the rigid-contact capacity for the collision pipeline."""
    return _estimate_rigid_contact_details(model).capacity


def _warn_large_rigid_contact_estimate(estimate: _RigidContactCountEstimate) -> None:
    """Warn when an automatic estimate implies a large base contact allocation."""
    allocation_bytes = estimate.capacity * _RIGID_CONTACT_BASE_BYTES_PER_SLOT
    if allocation_bytes < _RIGID_CONTACT_LARGE_BUFFER_BYTES:
        return

    allocation_mib = allocation_bytes / (1024 * 1024)
    if estimate.source in ("pair caps", "pair locality"):
        weighting = (
            f"per-pair caps: {_CONVEX_PAIR_MAX_CONTACTS} per convex pair, {_MESH_PAIR_MAX_CONTACTS} per mesh or SDF "
            f"pair and {_HYDRO_PAIR_MAX_CONTACTS} per hydroelastic pair"
        )
    else:
        weighting = (
            f"contact weighting: {_RIGID_CONTACTS_PER_PRIMITIVE_PAIR} per primitive pair and "
            f"{_RIGID_CONTACTS_PER_MESH_PAIR} per mesh-involved pair"
        )
    warnings.warn(
        f"CollisionPipeline automatically selected {estimate.capacity:,} rigid contact slots, "
        f"requiring approximately {allocation_mib:,.1f} MiB for the base rigid-contact buffers "
        f"({_RIGID_CONTACT_BASE_BYTES_PER_SLOT} bytes per slot). Estimate inputs -- "
        f"world count: {estimate.world_count:,}; colliding shapes: "
        f"{estimate.primitive_count:,} primitives, {estimate.mesh_count:,} meshes/heightfields, "
        f"and {estimate.plane_count:,} planes; precomputed contact pairs: {estimate.pair_count:,}; "
        f"{weighting}; pair-estimate average: "
        f"{estimate.pair_estimate_contacts_per_pair}; selected estimate: {estimate.source}. "
        "Optional pipeline and solver features may allocate additional memory. Pass rigid_contact_max "
        "explicitly to CollisionPipeline to choose the capacity and silence this warning; "
        "CollisionPipeline.buffer_usage() reports the peak a run needs.",
        NewtonWarning,
        stacklevel=3,
    )


def _estimate_rigid_contact_max_per_world(model: Model | ModelView, rigid_contact_max: int) -> int:
    """Estimate the busiest world's share of a global rigid-contact capacity.

    The collision pipeline stores contacts in one heterogeneous global buffer,
    while downstream solvers may allocate constraint rows per world. Bound that
    per-world allocation from the model's world-compatible shape pairs instead
    of duplicating the entire global contact capacity into every world.

    Args:
        model: The simulation model.
        rigid_contact_max: Global rigid-contact capacity.

    Returns:
        Maximum estimated contacts that one world can contribute, capped by the
        global rigid-contact capacity.
    """
    if rigid_contact_max <= 0 or model.shape_contact_pair_count == 0:
        return 0
    contacts = _estimate_rigid_contacts_per_pair_world(model)
    return min(rigid_contact_max, int(contacts[0] + np.max(contacts[1:], initial=0)))


def _estimate_rigid_contact_upper_bound_per_world(
    model: Model | ModelView, *, fold_globals: bool = False
) -> np.ndarray:
    """Bound the contacts of the shape pairs of each world, global pairs (slot zero) first.

    Applies the per-pair caps and the spatial-locality budget of the automatic
    :attr:`CollisionPipeline.rigid_contact_max` to each world separately. The
    entries therefore sum to at most that capacity. Where the locality budget
    binds, an entry is an estimate rather than a bound.

    Args:
        model: The simulation model.
        fold_globals: Count the global pairs, and the locality budget of the
            global shapes, toward every world. Each entry then covers the pairs
            between its world and the global shapes, but the entries no longer
            sum to at most the automatic capacity.

    Returns:
        Contacts of the global pairs, then of each world, shape ``(world_count + 1,)``,
        or of each world with ``fold_globals``, shape ``(world_count,)``.
    """
    world_count = int(getattr(model, "world_count", 0) or 0)
    if getattr(model, "shape_type", None) is None or model.shape_contact_pair_count == 0:
        return np.zeros(world_count if fold_globals else world_count + 1, dtype=np.int64)
    shape_types = model.shape_type.numpy()
    colliding_mask = _shape_collide_mask(model, len(shape_types))
    caps = _rigid_contact_pair_caps(model, shape_types, _variant_options(model), colliding_mask)
    if fold_globals:
        return np.minimum(caps.contacts[0] + caps.contacts[1:], caps.locality[0] + caps.locality[1:])
    return np.minimum(caps.contacts, caps.locality)


def _estimate_rigid_contacts_per_pair_world(
    model: Model | ModelView, shape_mask: np.ndarray | None = None
) -> np.ndarray:
    """Estimate the contacts of the shape pairs of each world, global pairs (slot zero) first.

    A pair belongs to the world of its local shape. ``shape_mask`` keeps only the pairs whose two shapes are selected.
    """
    is_mesh = _shape_may_be_mesh(model, model.shape_type.numpy(), _variant_options(model))
    counts = _shape_contact_pair_counts(model, shape_mask=shape_mask)
    primitive = ~is_mesh if shape_mask is None else np.asarray(shape_mask, dtype=bool) & ~is_mesh
    primitive_counts = _shape_contact_pair_counts(model, shape_mask=primitive) if is_mesh.any() else counts
    return (
        primitive_counts * _RIGID_CONTACTS_PER_PRIMITIVE_PAIR
        + (counts - primitive_counts) * _RIGID_CONTACTS_PER_MESH_PAIR
    )


def _estimate_rigid_contacts_per_shape(
    model: Model | ModelView, shapes: np.ndarray, partner_mask: np.ndarray | None = None, *, keys=None
) -> np.ndarray:
    """Estimate the contacts of each listed shape's pairs with the shapes ``partner_mask`` selects, of equal ``keys``."""
    is_mesh = _shape_may_be_mesh(model, model.shape_type.numpy(), _variant_options(model))
    weights = np.array(
        [
            [_RIGID_CONTACTS_PER_PRIMITIVE_PAIR, _RIGID_CONTACTS_PER_MESH_PAIR],
            [_RIGID_CONTACTS_PER_MESH_PAIR, _RIGID_CONTACTS_PER_MESH_PAIR],
        ],
        dtype=np.int64,
    )
    return _shape_contact_pair_sums_per_shape(
        model, shapes, partner_mask, keys=keys, categories=is_mesh.astype(np.int64), weights=weights
    )


# Mesh-like pairs (mesh, heightfield, planar SDF) feed the triangle-pair buffer and the
# global contact reducer. Measured mesh/SDF piles emit about 10-120 reduction candidates
# per touching pair before reduction; convex shapes on dense meshes can emit more.
_TRIANGLE_PAIRS_PER_MESH_PAIR = 128
_TRIANGLE_PAIR_NEIGHBORS_PER_SHAPE = 6
# Legacy fixed default; automatic sizing never allocates less.
_TRIANGLE_PAIRS_MIN_CAPACITY = 1_000_000
_TRIANGLE_PAIRS_LARGE_BUFFER_BYTES = 256 * 1024 * 1024


@dataclasses.dataclass(frozen=True)
class _TrianglePairCountEstimate:
    """Diagnostic details for an automatically selected triangle-pair capacity."""

    capacity: int
    world_count: int
    mesh_pair_count: int
    budgeted_pair_count: int
    busiest_world_pair_count: int
    source: Literal["none", "shape pairs", "shape counts"]


def _estimate_triangle_pair_details(
    model: Model,
    shape_pairs: np.ndarray | None,
    collide_mask: np.ndarray,
    mesh_like_mask: np.ndarray,
    planar_sdf_mask: np.ndarray,
    hydroelastic: bool,
    variant_row_mask: np.ndarray | None = None,
) -> _TrianglePairCountEstimate:
    """Estimate the triangle-pair and global contact-reducer capacity from the model.

    The estimate sums per-world budgets, so a batch in which only some worlds
    contain meshes is sized by those worlds rather than ``world_count`` times the
    busiest one. For each world it counts the shape pairs routed to the mesh path
    (at least one mesh or heightfield, or two planar-SDF shapes), limits that
    count to ``_TRIANGLE_PAIR_NEIGHBORS_PER_SHAPE`` times half the participating
    shapes, and budgets ``_TRIANGLE_PAIRS_PER_MESH_PAIR`` candidates per pair.
    Global shapes count once in every world they can touch, and global-global
    pairs count once.

    With ``shape_pairs`` the routed pairs are counted exactly. Without them
    (NXN/SAP) they are counted per world from
    shape-type counts, skipping static-static pairs; this ignores group,
    filter-pair, kinematic, and hydroelastic culling and so can only overcount.

    This is a heuristic, not a worst-case bound. The neighbor limit is an
    aggregate budget, not a per-shape guarantee, and the per-pair budget assumes
    small contact patches. Dense meshes or heightfields under convex shapes, large
    detection gaps, or worlds where most pairs touch at once can exceed it; the
    overflow warning then names ``max_triangle_pairs``.

    Args:
        model: The simulation model.
        shape_pairs: ``(N, 2)`` candidate shape pairs from the configured explicit
            list, or ``None`` to count from masks.
        collide_mask: Shapes the broad phase pairs; used only without ``shape_pairs``.
        mesh_like_mask: Routed mesh and heightfield shapes.
        planar_sdf_mask: Routed shapes with SDF edge data.
        hydroelastic: Whether hydroelastic-hydroelastic pairs use their own reducer.
        variant_row_mask: Variant rows, whose current type does not limit the pairs they can route.

    Returns:
        The estimated capacity, never below ``_TRIANGLE_PAIRS_MIN_CAPACITY``, and its inputs.
    """
    world_count = int(getattr(model, "world_count", 0) or 0)
    shape_world_array = getattr(model, "shape_world", None)
    if shape_pairs is None and shape_world_array is None:
        return _TrianglePairCountEstimate(_TRIANGLE_PAIRS_MIN_CAPACITY, world_count, 0, 0, 0, "none")
    shape_world = (
        shape_world_array.numpy().astype(np.int64)
        if shape_world_array is not None
        else np.zeros(len(mesh_like_mask), dtype=np.int64)
    )

    if shape_pairs is not None:
        pairs_per_bucket, participants_per_bucket = _count_routed_pairs(
            model, shape_pairs, shape_world, mesh_like_mask, planar_sdf_mask, hydroelastic, variant_row_mask
        )
        source = "shape pairs"
    else:
        pairs_per_bucket, participants_per_bucket = _count_routed_pairs_from_masks(
            shape_world,
            model.shape_body.numpy(),
            collide_mask,
            mesh_like_mask,
            planar_sdf_mask,
            model.shape_type.numpy(),
        )
        source = "shape counts"

    neighbor_budget = (participants_per_bucket * _TRIANGLE_PAIR_NEIGHBORS_PER_SHAPE + 1) // 2
    budgeted_pairs = np.minimum(pairs_per_bucket, neighbor_budget)
    budgeted_pair_count = int(budgeted_pairs.sum())
    return _TrianglePairCountEstimate(
        capacity=max(_TRIANGLE_PAIRS_MIN_CAPACITY, budgeted_pair_count * _TRIANGLE_PAIRS_PER_MESH_PAIR),
        world_count=world_count,
        mesh_pair_count=int(pairs_per_bucket.sum()),
        budgeted_pair_count=budgeted_pair_count,
        busiest_world_pair_count=int(budgeted_pairs[1:].max(initial=0)),
        source=source,
    )


def _count_routed_pairs(
    model: Model,
    shape_pairs: np.ndarray,
    shape_world: np.ndarray,
    mesh_like_mask: np.ndarray,
    planar_sdf_mask: np.ndarray,
    hydroelastic: bool,
    variant_row_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Count routed pairs and their participating shapes per bucket from an explicit pair list.

    Bucket 0 holds global-global pairs and bucket ``w + 1`` holds pairs of world ``w``;
    an explicit cross-world pair is counted once, in the bucket of its larger world.
    """
    shape_types = model.shape_type.numpy()
    shape_a = shape_pairs[:, 0]
    shape_b = shape_pairs[:, 1]
    # Explicit pair lists may carry entries the narrow phase skips.
    valid = (shape_a >= 0) & (shape_b >= 0) & (shape_a < len(shape_types)) & (shape_b < len(shape_types))
    valid &= shape_a != shape_b
    shape_a = shape_a[valid]
    shape_b = shape_b[valid]
    heightfield = shape_types == int(GeoType.HFIELD)
    box = shape_types == int(GeoType.BOX)
    if variant_row_mask is not None:
        box &= ~variant_row_mask
    routed = (mesh_like_mask[shape_a] | mesh_like_mask[shape_b]) & ~(heightfield[shape_a] & heightfield[shape_b])
    routed |= planar_sdf_mask[shape_a] & planar_sdf_mask[shape_b] & ~(box[shape_a] & box[shape_b])
    if hydroelastic:
        hydro = (model.shape_flags.numpy() & int(ShapeFlags.HYDROELASTIC)) != 0
        routed &= ~(hydro[shape_a] & hydro[shape_b])
    shape_a = shape_a[routed].astype(np.int64)
    shape_b = shape_b[routed].astype(np.int64)
    if len(shape_a) == 0:
        return np.zeros(1, dtype=np.int64), np.zeros(1, dtype=np.int64)

    bucket = np.maximum(shape_world[shape_a], shape_world[shape_b]) + 1
    bucket_count = int(bucket.max()) + 1
    pairs_per_bucket = np.bincount(bucket, minlength=bucket_count)
    participant_keys = np.unique(np.concatenate((shape_a, shape_b)) * bucket_count + np.concatenate((bucket, bucket)))
    participants_per_bucket = np.bincount(participant_keys % bucket_count, minlength=bucket_count)
    return pairs_per_bucket, participants_per_bucket


def _count_routed_pairs_from_masks(
    shape_world: np.ndarray,
    shape_body: np.ndarray,
    collide_mask: np.ndarray,
    mesh_like_mask: np.ndarray,
    planar_sdf_mask: np.ndarray,
    shape_types: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Bound routed pairs and their participating shapes per bucket from per-world shape counts.

    Uses the same buckets as :func:`_count_routed_pairs`. Each world's segment holds its own
    shapes plus the global ones; global-global pairs are removed from it and counted once.
    """
    heightfield = mesh_like_mask & (shape_types == int(GeoType.HFIELD))
    planar_only = planar_sdf_mask & ~mesh_like_mask
    bucket_count = int(shape_world.max(initial=-1)) + 2

    def counts(mask: np.ndarray) -> np.ndarray:
        selected = collide_mask & mask
        per_bucket = np.bincount(shape_world[selected] + 1, minlength=bucket_count).astype(np.int64)
        # Every world segment also contains the global shapes.
        per_bucket[1:] += per_bucket[0]
        return per_bucket

    def pairs(n: np.ndarray) -> np.ndarray:
        return n * (n - 1) // 2

    def routed_pairs(mask: np.ndarray) -> np.ndarray:
        # At least one mesh-like shape, minus heightfield-heightfield, plus planar-SDF pairs.
        n = counts(mask)
        return (
            pairs(n)
            - pairs(n - counts(mask & mesh_like_mask))
            - pairs(counts(mask & heightfield))
            + pairs(counts(mask & planar_only))
        )

    shapes = counts(np.ones_like(collide_mask))
    mesh_like = counts(mesh_like_mask)
    planar = counts(planar_only)
    # Pairs between two static shapes never reach the narrow phase.
    routed = routed_pairs(np.ones_like(collide_mask)) - routed_pairs(shape_body < 0)
    participants = np.where(mesh_like > 0, shapes, np.where(planar > 1, planar, 0))
    participants = np.where(routed > 0, participants, 0)
    # Remove the global-global pairs repeated in every world segment.
    routed[1:] -= routed[0]
    participants[1:] = np.where(routed[1:] > 0, participants[1:], 0)
    return routed, participants


def _resolve_auto_triangle_pairs(
    estimate: _TrianglePairCountEstimate,
    *,
    has_reducer: bool,
    deterministic: bool,
    speculative: bool,
    hashtable_size_factor: float,
) -> int:
    """Apply route limits to an automatic estimate and warn about clipping or large allocations."""
    capacity = estimate.capacity
    # Deterministic reduction packs reducer buffer indices into at most MAX_CONTACT_ID_BITS.
    packing_limit = MAX_DETERMINISTIC_CONTACTS
    if has_reducer and deterministic and capacity > packing_limit:
        warnings.warn(
            f"CollisionPipeline estimated max_triangle_pairs={capacity:,} but deterministic contact reduction "
            f"(deterministic=RUN_TO_RUN or contact matching) supports at most {packing_limit:,}, so mesh contacts may "
            "be dropped. Split the worlds across pipelines, or disable determinism and contact matching if "
            "acceptable.",
            NewtonWarning,
            stacklevel=3,
        )
        capacity = packing_limit

    allocation_bytes = _triangle_pair_allocation_bytes(capacity, hashtable_size_factor, has_reducer, speculative)
    if allocation_bytes >= _TRIANGLE_PAIRS_LARGE_BUFFER_BYTES:
        legacy_bytes = _triangle_pair_allocation_bytes(
            _TRIANGLE_PAIRS_MIN_CAPACITY, hashtable_size_factor, has_reducer, speculative
        )
        warnings.warn(
            f"CollisionPipeline automatically selected max_triangle_pairs={capacity:,}, requiring about "
            f"{allocation_bytes / (1024 * 1024):,.1f} MiB for triangle-pair and contact-reduction buffers "
            f"(the minimum of {_TRIANGLE_PAIRS_MIN_CAPACITY:,} needs {legacy_bytes / (1024 * 1024):,.1f} MiB). "
            f"Estimate inputs -- {estimate.budgeted_pair_count:,} budgeted of {estimate.mesh_pair_count:,} "
            f"mesh-routed pairs from {estimate.source}, at most {estimate.busiest_world_pair_count:,} in one of "
            f"{estimate.world_count:,} worlds, {_TRIANGLE_PAIRS_PER_MESH_PAIR} candidates per pair. Pass "
            "max_triangle_pairs explicitly to choose the memory budget and silence this warning; "
            "CollisionPipeline.buffer_usage() reports the peak a run needs.",
            NewtonWarning,
            stacklevel=3,
        )
    return capacity


def _triangle_pair_allocation_bytes(
    capacity: int, hashtable_size_factor: float, has_reducer: bool, speculative: bool
) -> int:
    """Return the bytes the narrow phase allocates for a triangle-pair capacity."""
    # Triangle-pair slot (12 B). With reduction: reducer contact slot (40 B), and per hashtable
    # entry a key, an active-slot index, and one value per reduction slot (68 B).
    if not has_reducer:
        return capacity * 12
    hashtable_entries = 1 << (max(int(capacity * hashtable_size_factor), 1024) - 1).bit_length()
    reclaim_bytes = (capacity // 32 + 1) * 4 if speculative else 0
    return capacity * 52 + hashtable_entries * 68 + reclaim_bytes


def _compute_per_world_shape_pairs_max(model: Model) -> int:
    """Compute the maximum number of candidate shape pairs using per-world counts.

    For multi-world scenes the global formula ``N*(N-1)/2`` is O(W^2 * S^2)
    where W is the number of worlds and S is shapes per world.  The correct
    upper bound is the sum of per-world lower-triangular counts which is
    O(W * S^2).

    The result mirrors the segment layout produced by
    :func:`precompute_world_map`: each regular world's segment contains the
    world's local shapes **plus** all global shapes (world == -1), and a
    dedicated final segment contains only the global shapes.  Each segment
    contributes ``n*(n-1)/2`` candidate pairs independently.
    """
    shape_world = getattr(model, "shape_world", None)
    shape_count = model.shape_count
    if shape_world is None or shape_count <= 1:
        return max(0, (shape_count * (shape_count - 1)) // 2)

    sw = shape_world.numpy()
    colliding = _shape_collide_mask(model, len(sw))

    global_count = int(np.count_nonzero((sw == -1) & colliding))
    _, world_counts = np.unique(sw[(sw >= 0) & colliding], return_counts=True)

    total = 0
    for count in world_counts:
        n = int(count) + global_count
        total += (n * (n - 1)) // 2

    # Dedicated global-vs-global segment (appended by precompute_world_map).
    total += (global_count * (global_count - 1)) // 2

    return max(0, total)


def _compute_per_world_mask_pair_max(
    model: Model,
    first_mask: np.ndarray,
    second_mask: np.ndarray | None = None,
) -> int:
    """Compute a world-compatible pair bound for selected shape sets."""
    if second_mask is None:
        second_mask = first_mask

    shape_world = getattr(model, "shape_world", None)
    if shape_world is None:
        overlap = int(np.count_nonzero(first_mask & second_mask))
        return int(np.count_nonzero(first_mask)) * int(np.count_nonzero(second_mask)) - overlap * (overlap + 1) // 2

    sw = shape_world.numpy()
    colliding = _shape_collide_mask(model, len(sw))
    # Group once instead of scanning all shapes for every world's segment.
    # Compact indices also avoid allocating by the largest (possibly sparse) world ID.
    world_ids, inverse = np.unique(sw, return_inverse=True)
    active = (world_ids >= 0) & (np.bincount(inverse[colliding], minlength=len(world_ids)) > 0)

    def segment_counts(mask: np.ndarray) -> np.ndarray:
        counts = np.bincount(inverse[mask], minlength=len(world_ids)).astype(np.int64, copy=False)
        global_count = counts[world_ids == -1].sum()
        return np.append(counts[active] + global_count, global_count)

    first_counts = segment_counts(first_mask)
    second_counts = segment_counts(second_mask)
    overlaps = segment_counts(first_mask & second_mask)
    pairs = first_counts * second_counts - overlaps * (overlaps + 1) // 2
    return max(0, int(pairs.sum()))


def _resolve_shape_pairs_max(model: Model, override: int | None) -> int:
    """Pick the broad-phase candidate-pair buffer capacity.

    ``override`` lets the caller cap the SAP/NXN pair buffer, which is
    otherwise sized to the worst-case ``N*(N-1)/2`` per-world bound.
    SAP and NXN scenes with thousands of bodies typically emit only a
    tiny fraction of that bound, so the default sizing is grossly
    wasteful (multi-GB on 10k+ shape scenes). ``None`` keeps the legacy
    behaviour; a positive integer overrides it. ``0`` is rejected --
    use ``None`` instead.  Values larger than the natural bound are
    accepted as-is: allocating beyond the bound never produces more
    pairs, but we honour the user's explicit capacity request rather
    than silently shrinking it.
    """
    if override is None:
        return _compute_per_world_shape_pairs_max(model)
    if override <= 0:
        raise ValueError(f"shape_pairs_max must be a positive integer or None, got {override}")
    return int(override)


BROAD_PHASE_MODES = ("nxn", "sap", "tree", "explicit")
# The fused kernel inlines overlap refinement for every pair, while split
# kernels refine on a concurrent stream. Splitting pays off once the extra
# launches amortize: from about 4k lean or 8k full-support pairs.
_SPLIT_GJK_MPR_LEAN_PAIR_COUNT_THRESHOLD = 4_096
_SPLIT_GJK_MPR_FULL_PAIR_COUNT_THRESHOLD = 8_192
# An exhaustive scan this long benefits from sharing the portal and manifold
# scans as well as refinement (see the penetrating_large_hulls benchmarks).
_WARP_EXHAUSTIVE_HULL_MIN_VERTICES = 512


def _compute_generic_convex_pair_stats(
    model: Model,
    *,
    broad_phase_mode: str,
    shape_pairs_filtered: wp.array[wp.vec2i] | np.ndarray | None,
    candidate_pair_work_estimate: int,
    shape_pairs_host: np.ndarray | None = None,
    variant_options: _VariantOptions | None = None,
) -> tuple[bool, int]:
    """Determine whether generic convex pairs exist and estimate their work.

    ``shape_pairs_host`` is an optional ``(N, 2)`` host copy of
    ``shape_pairs_filtered`` that spares another device-to-host read. With
    ``variant_options``, a variant row counts as every colliding variant shape it can hold.
    """
    shape_types_array = getattr(model, "shape_type", None)
    if shape_types_array is None:
        return True, candidate_pair_work_estimate
    shape_types = shape_types_array.numpy()
    # Bit t of a shape's entry is set if the shape is, or as a variant row can become, of type t.
    type_bits = np.left_shift(1, shape_types.astype(np.int64))
    if variant_options is not None:
        row_shapes, row_bits = variant_options.type_bits()
        type_bits[row_shapes] |= row_bits

    if broad_phase_mode == "explicit":
        if shape_pairs_filtered is None:
            return True, candidate_pair_work_estimate
        if shape_pairs_host is not None:
            explicit_pairs = shape_pairs_host
        else:
            explicit_pairs = (
                shape_pairs_filtered.numpy().reshape(-1, 2)
                if isinstance(shape_pairs_filtered, wp.array)
                else shape_pairs_filtered
            )
        if len(explicit_pairs) == 0:
            return False, 0
        if variant_options is None:
            pair_types = shape_types[explicit_pairs]
            generic = _GENERIC_CONVEX_PAIR_LOOKUP[pair_types[:, 0], pair_types[:, 1]]
        else:
            bits_a = type_bits[explicit_pairs[:, 0]]
            bits_b = type_bits[explicit_pairs[:, 1]]
            generic = np.zeros(len(explicit_pairs), dtype=bool)
            for type_a, type_b in zip(*np.nonzero(_GENERIC_CONVEX_PAIR_LOOKUP), strict=True):
                generic |= ((bits_a >> type_a) & 1).astype(bool) & ((bits_b >> type_b) & 1).astype(bool)
        generic_pair_count = int(np.count_nonzero(generic))
        return generic_pair_count > 0, min(candidate_pair_work_estimate, generic_pair_count)

    colliding_mask = _shape_collide_mask(model, len(shape_types))
    generic_pair_bound = 0
    unique_types = [t for t in range(len(GeoType)) if np.any(colliding_mask & ((type_bits >> t) & 1).astype(bool))]
    for index, type_a in enumerate(unique_types):
        first_mask = colliding_mask & ((type_bits >> type_a) & 1).astype(bool)
        for type_b in unique_types[index:]:
            if not _pair_requires_generic_convex_narrow_phase(int(type_a), int(type_b)):
                continue
            second_mask = colliding_mask & ((type_bits >> type_b) & 1).astype(bool)
            generic_pair_bound += _compute_per_world_mask_pair_max(model, first_mask, second_mask)

    return generic_pair_bound > 0, min(candidate_pair_work_estimate, generic_pair_bound)


def _normalize_broad_phase_mode(mode: str) -> str:
    mode_str = str(mode).lower()
    if mode_str not in BROAD_PHASE_MODES:
        raise ValueError(f"Unsupported broad phase mode: {mode!r}")
    return mode_str


def _infer_broad_phase_mode_from_instance(
    broad_phase: BroadPhaseAllPairs | BroadPhaseSAP | BroadPhaseExplicit,
) -> str:
    if isinstance(broad_phase, BroadPhaseAllPairs):
        return "nxn"
    if isinstance(broad_phase, BroadPhaseSAP):
        return "sap"
    if isinstance(broad_phase, BroadPhaseExplicit):
        return "explicit"
    raise TypeError(
        "broad_phase must be a BroadPhaseAllPairs, BroadPhaseSAP, or BroadPhaseExplicit "
        "instance "
        f"(got {type(broad_phase)!r})"
    )


def _world_compatible_pairs(
    feature_world: np.ndarray,
    shape_world: np.ndarray,
    world_count: int,
    device,
    shape_ok: np.ndarray | None = None,
) -> wp.array[wp.vec2i]:
    """Emit ``(feature, shape)`` index pairs whose worlds are compatible: same world, or either is
    global (``-1``). ``feature_world[i]`` / ``shape_world[s]`` give each entity's world (-1 == global).

    Pairs are stably sorted by shape index so consecutive candidates process the same shape: on CUDA
    a warp then reads one shape's transform/scale/SDF data and takes one type-dispatch branch. The
    sort runs on the host at construction; each contact record stores its candidate tid, so
    downstream mapping does not depend on candidate order.

    Worlds are immutable after :meth:`~newton.ModelBuilder.finalize`, so this filtering is safe to
    precompute; mutable per-entity flags (ACTIVE / COLLIDE_PARTICLES) are deliberately left to the
    per-thread kernel. The compatibility predicate splits into three disjoint groups, each a
    vectorized cross product (disjoint => no de-duplication; no Python loop over features or shapes).
    Reads host arrays, so it is not graph-capture-safe; call at pipeline construction.
    """
    n_features = len(feature_world)
    n_shapes = len(shape_world)

    def _pairs(f_idx: np.ndarray, s_idx: np.ndarray) -> wp.array[wp.vec2i]:
        if len(s_idx):
            order = np.argsort(s_idx, kind="stable")
            f_idx, s_idx = f_idx[order], s_idx[order]
        stacked = np.column_stack((f_idx, s_idx)).astype(np.int32) if len(f_idx) else np.empty((0, 2), np.int32)
        return wp.array(stacked, dtype=wp.vec2i, device=device)

    if n_features == 0 or n_shapes == 0:
        return _pairs(np.empty(0), np.empty(0))

    features = np.arange(n_features)
    shapes = np.arange(n_shapes)
    # Filter before the Cartesian products to avoid materializing pairs for other shape passes.
    if shape_ok is not None:
        shapes = shapes[shape_ok]
        shape_world = shape_world[shape_ok]
    f_local = (feature_world >= 0) & (feature_world < world_count)
    s_local = (shape_world >= 0) & (shape_world < world_count)

    f_cols: list[np.ndarray] = []
    s_cols: list[np.ndarray] = []

    # 1. Global features pair with every shape (any world).
    global_features = features[feature_world < 0]
    if len(global_features):
        f_cols.append(np.tile(global_features, len(shapes)))
        s_cols.append(np.repeat(shapes, len(global_features)))

    # 2. Local-world features additionally pair with every global shape.
    local_features = features[f_local]
    global_shapes = shapes[shape_world < 0]
    if len(local_features) and len(global_shapes):
        f_cols.append(np.tile(local_features, len(global_shapes)))
        s_cols.append(np.repeat(global_shapes, len(local_features)))

    # 3. Group local features by world, then slice out each local shape's compatible block.
    local_feature_world = feature_world[f_local]
    local_shapes = shapes[s_local]
    local_shape_world = shape_world[s_local]
    features_per_world = np.bincount(local_feature_world, minlength=world_count)
    reps = features_per_world[local_shape_world] if len(local_shape_world) else np.zeros(0, np.intp)
    if reps.sum():
        features_by_world = local_features[np.argsort(local_feature_world, kind="stable")]
        world_start = np.cumsum(features_per_world) - features_per_world
        within = np.arange(reps.sum()) - np.repeat(np.cumsum(reps) - reps, reps)
        f_cols.append(features_by_world[np.repeat(world_start[local_shape_world], reps) + within])
        s_cols.append(np.repeat(local_shapes, reps))

    if not f_cols:
        return _pairs(np.empty(0), np.empty(0))
    f_idx = np.concatenate(f_cols)
    s_idx = np.concatenate(s_cols)
    return _pairs(f_idx, s_idx)


def _build_soft_particle_rigid_contact_pairs(model: Model, *, shape_ok: np.ndarray | None = None) -> wp.array[wp.vec2i]:
    """Build the soft-rigid (particle-shape) candidate pairs for ``model``.

    Emits every particle-shape pair whose worlds are compatible (see :func:`_world_compatible_pairs`).
    :attr:`~newton.ParticleFlags.ACTIVE` and :attr:`~newton.ShapeFlags.COLLIDE_PARTICLES` are applied
    per-thread in :func:`~newton._src.geometry.kernels.create_soft_contacts`, not here, so the
    candidate set stays valid when those flags change after the pipeline is constructed.
    """
    particle_count = int(getattr(model, "particle_count", 0) or 0)
    shape_count = int(getattr(model, "shape_count", 0) or 0)
    if particle_count == 0 or shape_count == 0:
        return wp.array(np.empty((0, 2), np.int32), dtype=wp.vec2i, device=model.device)
    world_count = int(getattr(model, "world_count", 0) or 0)
    return _world_compatible_pairs(
        model.particle_world.numpy(), model.shape_world.numpy(), world_count, model.device, shape_ok
    )


def _count_soft_particle_rigid_contact_pairs(model: Model) -> int:
    """Count exactly how many pairs :func:`_build_soft_particle_rigid_contact_pairs` emits for ``model``.

    Reads only the per-world start offsets, so solvers can pre-size soft-contact buffers without
    downloading per-entity world ids. This is not :attr:`CollisionPipeline.soft_contact_max`, which
    additionally reserves edge/face headroom when ``enable_rigid_soft_full_surface_contact`` is set.
    Reads host arrays, so it is not graph-capture-safe; call at solver construction.
    """
    particle_start = model.particle_world_start.numpy()
    shape_start = model.shape_world_start.numpy()
    global_particles = int(particle_start[-1] - particle_start[-2] + particle_start[0])
    global_shapes = int(shape_start[-1] - shape_start[-2] + shape_start[0])
    # Global particles pair with every shape; local particles additionally pair with global shapes.
    total = global_particles * model.shape_count
    total += (model.particle_count - global_particles) * global_shapes
    # Local particles pair with the shapes sharing their world.
    per_world = slice(0, model.world_count + 1)
    return total + int(
        np.dot(np.diff(particle_start[per_world]).astype(np.int64), np.diff(shape_start[per_world]).astype(np.int64))
    )


def _build_soft_face_rigid_contact_pairs(
    model: Model, capable_shape_mask: np.ndarray | None = None
) -> wp.array[wp.vec2i]:
    """World-compatible ``(soft triangle, shape)`` candidate pairs for the full-surface FACE pass,
    mirroring :func:`_build_soft_particle_rigid_contact_pairs`. A triangle's world is the world of
    its first vertex (all three share it). Empty when there are no triangles or no shapes.
    """
    device = model.device
    empty = wp.array(np.empty((0, 2), np.int32), dtype=wp.vec2i, device=device)
    shape_count = int(getattr(model, "shape_count", 0) or 0)
    n_tris = int(getattr(model, "tri_count", 0) or 0)
    if shape_count == 0 or n_tris == 0:
        return empty
    world_count = int(getattr(model, "world_count", 0) or 0)
    face_world = model.particle_world.numpy()[model.tri_indices.numpy()[:, 0]]
    return _world_compatible_pairs(
        face_world,
        model.shape_world.numpy(),
        world_count,
        device,
        shape_ok=capable_shape_mask,
    )


def _build_soft_edge_rigid_contact_pairs(
    model: Model, capable_shape_mask: np.ndarray | None = None
) -> wp.array[wp.vec2i]:
    """World-compatible ``(soft edge, shape)`` candidate pairs for the full-surface EDGE pass,
    mirroring :func:`_build_soft_particle_rigid_contact_pairs`. An edge's world is that of one of its
    endpoints. Endpoints come straight from ``model.edge_indices`` (no mesh adjacency needed). Empty
    when there are no edges or no shapes.
    """
    device = model.device
    empty = wp.array(np.empty((0, 2), np.int32), dtype=wp.vec2i, device=device)
    shape_count = int(getattr(model, "shape_count", 0) or 0)
    n_edges = int(getattr(model, "edge_count", 0) or 0)
    if shape_count == 0 or n_edges == 0:
        return empty
    world_count = int(getattr(model, "world_count", 0) or 0)
    # edge_indices rows are [o0, o1, v0, v1]; col 2 (v0) is an endpoint, so its world is the edge's.
    edge_world = model.particle_world.numpy()[model.edge_indices.numpy()[:, 2]]
    return _world_compatible_pairs(
        edge_world,
        model.shape_world.numpy(),
        world_count,
        device,
        shape_ok=capable_shape_mask,
    )


def _full_surface_capable_shape_mask(model: Model) -> np.ndarray:
    """Boolean mask over shapes: ``True`` where the shape can generate full-surface edge/face contacts.

    Analytic primitives and triangle meshes are supported. Heightfields use a
    separate structured-grid pass. Mesh contacts do not require a volume SDF.
    """
    stype = model.shape_type.numpy()
    analytic = np.isin(
        stype,
        (
            int(GeoType.SPHERE),
            int(GeoType.BOX),
            int(GeoType.CAPSULE),
            int(GeoType.CYLINDER),
            int(GeoType.CONE),
            int(GeoType.ELLIPSOID),
            int(GeoType.PLANE),
        ),
    )
    is_mesh = np.isin(stype, (int(GeoType.MESH), int(GeoType.CONVEX_MESH)))
    return analytic | is_mesh


def _warn_full_surface_fallbacks(model: Model, capable: np.ndarray) -> None:
    """Warn about participating shape types that cannot do edge/face contacts and fall back to
    per-particle soft contact. Meshes use exact feature contacts without an SDF."""
    stype = model.shape_type.numpy()
    is_mesh = np.isin(stype, (int(GeoType.MESH), int(GeoType.CONVEX_MESH)))
    collide_particles = (model.shape_flags.numpy() & int(ShapeFlags.COLLIDE_PARTICLES)) != 0
    fallback = np.where(collide_particles & ~capable & ~is_mesh)[0]
    if fallback.size == 0:
        return
    labels = getattr(model, "shape_key", None)

    def _label(i: int) -> str:
        return labels[i] if labels is not None and i < len(labels) else f"shape {int(i)}"

    fallback_labels = [_label(i) for i in fallback]
    warnings.warn(
        "enable_rigid_soft_full_surface_contact=True: these participating shapes cannot generate "
        f"edge/face contacts and fall back to per-particle soft contact only -- {fallback_labels} "
        "(shape types without an analytic signed-distance field)"
        + ". Full-surface contacts still apply to the rest of the scene.",
        NewtonWarning,
        stacklevel=3,
    )


def _volume_sdf_mask(sdf_index: np.ndarray, coarse_textures: list | None) -> np.ndarray:
    """Boolean mask over SDF indices: ``True`` where the index names a sampleable volume SDF.

    A nonnegative index can still point at an empty descriptor whose coarse texture is ``None``,
    so the texture itself is checked.
    """
    sdf_index = np.asarray(sdf_index)
    mask = np.zeros(len(sdf_index), dtype=bool)
    if coarse_textures is None or len(coarse_textures) == 0:
        return mask
    has_texture = np.fromiter((texture is not None for texture in coarse_textures), dtype=bool)
    valid = (sdf_index >= 0) & (sdf_index < len(has_texture))
    mask[valid] = has_texture[sdf_index[valid]]
    return mask


def _shape_volume_sdf_mask(model: Model) -> np.ndarray:
    """Boolean mask over shapes: ``True`` where the shape carries a sampleable volume SDF."""
    sdf_index = getattr(model, "_shape_sdf_index", None)
    if sdf_index is None:
        return np.zeros(model.shape_count, dtype=bool)
    return _volume_sdf_mask(sdf_index.numpy(), getattr(model, "_texture_sdf_coarse_textures", None))


def _warn_mesh_sdf_backend_fallbacks(model: Model, fallback: np.ndarray) -> None:
    """Warn about participating meshes that stay on BVH contacts because they have no volume SDF."""
    shapes = np.flatnonzero(fallback)
    if shapes.size == 0:
        return
    labels = model.shape_label
    names = [labels[i] if i < len(labels) and labels[i] else f"shape {int(i)}" for i in shapes]
    warnings.warn(
        "rigid_soft_full_surface_mesh_backend='sdf': these participating mesh shapes have no volume SDF "
        f"and keep BVH feature contacts -- {names}. Volume SDFs require a CUDA device; provision one "
        "with ShapeConfig.configure_sdf(force_sdf=True) or Mesh.build_sdf() before ModelBuilder.finalize().",
        NewtonWarning,
        stacklevel=3,
    )


def _immovable_shapes(model: Model) -> np.ndarray | None:
    """Return the mask of static and kinematic shapes, or ``None`` when no shape is kinematic."""
    shape_body = model.shape_body.numpy()
    attached = shape_body >= 0
    kinematic = np.zeros(len(shape_body), dtype=bool)
    if model.body_count:
        kinematic[attached] = (model.body_flags.numpy()[shape_body[attached]] & int(BodyFlags.KINEMATIC)) != 0
    return kinematic | ~attached if kinematic.any() else None


def _immovable_shape_pair_count(
    model: Model,
    immovable: np.ndarray,
    shape_pairs: np.ndarray | None,
    broad_phase: BroadPhaseAllPairs | BroadPhaseSAP | _BroadPhaseImplicitTree | None,
) -> int:
    """Count the pairs of two ``immovable`` shapes in the host list ``shape_pairs``, or that NXN and SAP test."""
    if shape_pairs is None:
        # The broad phases read collision groups and flags as they are now, not as finalized.
        shape_flags = model.shape_flags.numpy()
        if broad_phase is not None:
            # A supplied broad phase tests the shapes it was built with, whatever the model's flags are.
            shape_flags = np.zeros_like(shape_flags)
            shape_flags[broad_phase.world_index_map.numpy()] = int(ShapeFlags.COLLIDE_SHAPES)
        topology = _shape_contact_pair_broad_phase_topology(model, shape_flags=shape_flags)
        return int(topology.count_pairs(immovable).sum())
    first, second = shape_pairs.T
    shape_body = model.shape_body.numpy()
    both_immovable = immovable[first] & immovable[second] & (shape_body[first] != shape_body[second])
    return int(np.count_nonzero(both_immovable))


@wp.kernel(enable_backward=False)
def _mark_soft_contacts(tids: wp.array[int], offsets: wp.array[int]):
    i = wp.tid()
    offsets[i] = wp.int32(tids[i] >= 0)


@wp.kernel
def _gather_soft_contacts(
    offsets: wp.array[int],
    source_tids: wp.array[int],
    source_particle: wp.array[int],
    source_indices: wp.array[wp.vec3i],
    source_barycentric: wp.array[wp.vec3],
    source_shape: wp.array[int],
    source_body_pos: wp.array[wp.vec3],
    source_body_vel: wp.array[wp.vec3],
    source_normal: wp.array[wp.vec3],
    tids: wp.array[int],
    particle: wp.array[int],
    indices: wp.array[wp.vec3i],
    barycentric: wp.array[wp.vec3],
    shape: wp.array[int],
    body_pos: wp.array[wp.vec3],
    body_vel: wp.array[wp.vec3],
    normal: wp.array[wp.vec3],
):
    i = wp.tid()
    src = source_tids[i]
    dst = offsets[i]
    if src < 0 or dst >= particle.shape[0]:
        if i < tids.shape[0]:
            tids[i] = -1
        return
    if i < tids.shape[0]:
        tids[i] = dst
    particle[dst] = source_particle[src]
    indices[dst] = source_indices[src]
    barycentric[dst] = source_barycentric[src]
    shape[dst] = source_shape[src]
    body_pos[dst] = source_body_pos[src]
    body_vel[dst] = source_body_vel[src]
    normal[dst] = source_normal[src]


def _soft_contact_fields(contacts: Contacts) -> list:
    return [
        contacts.soft_contact_tids,
        contacts.soft_contact_particle,
        contacts.soft_contact_indices,
        contacts.soft_contact_barycentric,
        contacts.soft_contact_shape,
        contacts.soft_contact_body_pos,
        contacts.soft_contact_body_vel,
        contacts.soft_contact_normal,
    ]


def _order_soft_contacts(source: Contacts, contacts: Contacts):
    # Each non-mesh producer has a unique replay index and emits at most one
    # row. Scanning those indices gives a stable order even for compacted SDF
    # queues. Keep the unsorted slots alive for counter_increment_replay.
    n = source.soft_contact_max
    offsets = contacts._soft_contact_offsets
    wp.launch(
        _mark_soft_contacts,
        dim=n,
        inputs=[source.soft_contact_tids],
        outputs=[offsets],
        device=source.device,
        record_tape=False,
    )
    wp.utils.array_scan(offsets, offsets, inclusive=False, **contacts._soft_contact_scan_kwargs)
    wp.launch(
        _gather_soft_contacts,
        dim=n,
        inputs=[offsets, *_soft_contact_fields(source)],
        outputs=_soft_contact_fields(contacts),
        device=source.device,
    )
    wp.copy(contacts.soft_contact_count, source.soft_contact_count)


class CollisionPipeline:
    """
    Full-featured collision pipeline with GJK/MPR narrow phase and pluggable broad phase.

    Key features:
        - GJK/MPR algorithms for convex-convex collision detection
        - Multiple broad phase options: NXN (all-pairs), SAP (sweep-and-prune), EXPLICIT (precomputed pairs)
        - Mesh-mesh collision via SDF with contact reduction
        - Optional hydroelastic contact model for compliant surfaces

    For most users, construct with ``CollisionPipeline(model, ...)``.

    .. experimental::

        Differentiable rigid-contact kinematics computed by
        :func:`newton.eval_rigid_contact_kinematics` may change
        without prior notice. The narrow phase stays frozen and gradients are
        a tangent approximation; validate accuracy and usefulness on your
        workflow before relying on them in optimization loops.
    """

    @dataclass(frozen=True, kw_only=True)
    class BodyPairReductionConfig:
        """Configure body-pair contact reduction.

        Bodies built from many colliders produce one manifold per shape pair.
        The narrow phase then reduces its primitive and convex contacts per group of
        ``(body or static shape, other body or static shape, normal bin,
        spatial cell)``: each group keeps one depth representative, up to six
        sampled footprint extremes over all its contacts and up to six more over
        its touching contacts (canonical separation ``<= 0``).  Shapes on one
        body share a group only when their ``shape_material_*`` values and
        ``material_attributes`` match exactly.  Selection is memoryless.  Mesh
        and heightfield contacts keep the per-shape-pair reduction that
        ``reduce_contacts`` selects.

        Automatic coverage uses fixed body-local collider-group bounds and
        shares the SDF reducer's normalized voxel grid. Near-contact and speculative
        layers have independent cells. Cells with separation
        variation above ``1e-5`` of the reference group's largest extent keep
        all their contacts. Contacts outside the bounds, or without a finite
        reference group, also pass through. An explicit ``cell_size`` retains
        the legacy projected grid without this depth-variation safeguard.

        It is an approximation with scene-dependent support error and possible
        upward torsional-friction bias; validate tipping- and yaw-sensitive
        tasks. The output uses the ordinary contact-row contract consumed by
        Newton solvers, like mesh/SDF reduction. Sticky contact matching and
        hydroelastic contacts are rejected at construction.

        .. experimental::
        """

        cell_size: float | None = None
        """Use automatic body-local voxel coverage by default, with no length parameter.

        An explicit spatial cell edge [m] selects the legacy projected grid.
        """
        hashtable_size_factor: float = 1.0
        """Multiplier on the group-table capacity, which is derived from the model's contact-pair topology
        rather than from ``max_triangle_pairs``.  If the table is too small, the affected frames write their
        primitive and convex contacts unreduced, so ``rigid_contact_count`` stays near its unreduced value; such a
        frame sets :attr:`newton.Contacts.body_pair_reduction_fallback` and prints a warning once."""
        material_attributes: tuple[str, ...] | None = None
        """Per-shape custom attributes, by full name such as ``"steel:min_torsional_patch_radius"``, that
        must also match for shapes on one body to share a group.  ``None`` uses every per-shape custom
        array attribute the model registers; string attributes, such as shape names, only split
        groups when named here."""

        def __post_init__(self):
            """Validate configuration before any device allocation."""
            try:
                cell_size = None if self.cell_size is None else float(self.cell_size)
                hashtable_size_factor = float(self.hashtable_size_factor)
            except (TypeError, ValueError) as error:
                raise TypeError("BodyPairReductionConfig numeric fields must be real numbers") from error
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                cell_size_f32 = None if cell_size is None else float(np.float32(cell_size))
            if cell_size_f32 is not None and (not np.isfinite(cell_size_f32) or cell_size_f32 <= 0.0):
                raise ValueError("BodyPairReductionConfig.cell_size must be finite and > 0 at float32 precision")
            if not np.isfinite(hashtable_size_factor) or hashtable_size_factor <= 0.0:
                raise ValueError("BodyPairReductionConfig.hashtable_size_factor must be finite and > 0")
            if self.material_attributes is not None:
                if not isinstance(self.material_attributes, (tuple, list)) or not all(
                    isinstance(name, str) for name in self.material_attributes
                ):
                    raise TypeError(
                        "BodyPairReductionConfig.material_attributes must be a tuple or list of str, or None"
                    )
                object.__setattr__(self, "material_attributes", tuple(self.material_attributes))

    def __init__(
        self,
        model: Model,
        *,
        reduce_contacts: bool = True,
        body_pair_reduction: CollisionPipeline.BodyPairReductionConfig | None = None,
        rigid_contact_max: int | None = None,
        max_triangle_pairs: int | None = None,
        shape_pairs_filtered: wp.array[wp.vec2i] | None = None,
        include_static_kinematic_pairs: bool | None = None,
        soft_contact_max: int | None = None,
        soft_contact_gap: float | None = None,
        enable_rigid_soft_full_surface_contact: bool = False,
        rigid_soft_full_surface_mesh_backend: Literal["bvh", "sdf"] = "bvh",
        requires_grad: bool | None = None,
        broad_phase: Literal["nxn", "sap", "tree", "explicit"]
        | BroadPhaseAllPairs
        | BroadPhaseSAP
        | BroadPhaseExplicit
        | None = None,
        narrow_phase: NarrowPhase | None = None,
        sdf_hydroelastic_config: HydroelasticSDF.Config | None = None,
        shape_pairs_max: int | None = None,
        deterministic: wp.DeterministicMode | None = None,
        contact_matching: Literal["disabled", "latest", "sticky"] = "disabled",
        contact_matching_pos_threshold: float = 0.0005,
        contact_matching_normal_dot_threshold: float = 0.995,
        contact_report: bool = False,
        verify_buffers: bool = True,
        contact_reduction_hashtable_size_factor: float = 0.25,
        speculative_contact_gap_max: float | None = None,
        dynamic_shape_scale: bool = False,
        publish_capacity: bool = True,
        mesh_sdf_waves: bool = False,
        mesh_sdf_wave_capacity: int | None = None,
    ):
        """
        Initialize the CollisionPipeline (expert API).

        Args:
            model: The simulation model.
            reduce_contacts: Whether to reduce contacts for mesh-mesh collisions. Defaults to True.
            body_pair_reduction: Reduce contacts per body pair in the narrow
                phase. ``None`` (default) disables it. See
                :class:`CollisionPipeline.BodyPairReductionConfig`.
            rigid_contact_max: Maximum number of rigid contacts to allocate.
                Resolution order:
                - If provided, use this value.
                - Else if ``model.rigid_contact_max is not None``, use the model value (including zero).
                - Else estimate automatically from model shape and pair metadata.
                The automatic estimate is a conservative heuristic that generally
                grows linearly with replicated worlds, but it is not a guaranteed
                worst-case bound. A warning reports automatic estimates whose base
                rigid-contact buffers require at least 256 MiB. Pass an explicit
                value to select the memory budget and silence the warning;
                :meth:`buffer_usage` reports the peak a run needs.
                With ``body_pair_reduction``, this sizes the reduced output. The
                raw primitive and convex contacts are staged in a buffer of the
                automatic estimate or this value, whichever is larger; contacts
                beyond it are dropped for that frame.
            max_triangle_pairs:
                Maximum number of triangle pairs allocated by narrow phase
                for mesh and heightfield collisions; also the capacity of the
                global contact reducer shared by all worlds.  Increase this when
                scenes with large/complex meshes or heightfields report
                triangle-pair or contact-reduction overflow warnings.
                If None (the default), estimate it from the model: each world
                budgets 128 candidates per candidate mesh, heightfield, or
                planar-SDF pair, limited in aggregate to 6 neighbors per
                participating shape, and the per-world budgets are summed.
                Explicit mode uses its configured pair list. NXN and SAP
                count pairs per world from shape masks, which can overcount,
                even when ``model.shape_contact_pairs`` has already been built.
                The estimate never falls below 1,000,000 and warns when its
                buffers require at least 256 MiB. With deterministic contact
                reduction (``deterministic=RUN_TO_RUN`` or contact matching) it is
                limited to ``2**24 - 1`` (16,777,215), the largest buffer that the
                24-bit contact IDs of the deterministic packing can index, and warns
                when that drops part of the estimate. It is a heuristic that assumes
                small contact patches, so dense meshes under convex shapes may still
                need an explicit value; :meth:`buffer_usage` reports the peak a run
                needs. Ignored when ``narrow_phase`` is provided.
            contact_reduction_hashtable_size_factor: Multiplier applied to
                ``max_triangle_pairs`` when allocating the global contact
                reduction hashtable. Increase this if hashtable fill/failure
                warnings appear. Defaults to ``0.25`` for memory compatibility.
            soft_contact_max: Maximum number of soft contacts to allocate.
                If None, defaults to ``soft_contact_pair_count``, the number
                of precomputed soft-rigid (particle-shape) pairs launched for soft
                contact generation, plus the full-surface edge/face headroom when
                ``enable_rigid_soft_full_surface_contact`` is set.
                Full-surface mesh storage is estimated; dense patches may require
                a larger explicit capacity to avoid incomplete contacts on overflow.
            soft_contact_gap: Detection-only distance [m] added to the
                per-particle radius for particle-shape (soft) contact queries.
                Defaults to 0.01.
            enable_rigid_soft_full_surface_contact: Generate soft contacts over the full soft-mesh
                surface -- the edges and triangle interiors -- against rigid surfaces, in addition to
                the per-vertex (particle) contacts. Catches rigid features that pass between soft
                vertices (e.g. a thin box edge or heightfield cell inside a coarse cloth triangle),
                which the per-particle path misses. Meshes use exact feature contacts without
                requiring a volume SDF and report every vertex-face, face-vertex, and edge-edge
                pair within the contact band, including redundant representations of one surface
                patch, inactive soft features, and pairs with unresolved mesh sign. All rigid
                triangle edges participate, including edges omitted from SDF preprocessing.
                The consuming solver selects the pairs it applies forces to. Only meshes
                with :attr:`~newton.ShapeFlags.COLLIDE_PARTICLES` set at construction get them,
                others keep per-particle contact. These full-surface contacts are consumed only by
                :class:`~newton.solvers.SolverVBD`; other solvers raise on such contacts. Records are
                emitted into :attr:`Contacts.soft_contact_indices`. Defaults to False. Fixed at
                construction because it sizes the soft-contact buffer headroom.
                Fine meshes and large contact bands can generate many more records than
                particle-only contacts or SDF minimization, increasing contact storage and
                collision/solver time. Set ``soft_contact_max`` to size storage explicitly;
                this does not reduce the number of feature pairs queried.
                See :ref:`full-surface-mesh-contact-costs`.
            rigid_soft_full_surface_mesh_backend: Contact query used for rigid mesh and convex-mesh
                shapes when ``enable_rigid_soft_full_surface_contact`` is ``True``; ignored otherwise.
                ``"bvh"`` (default) generates the exact feature contacts described above.
                ``"sdf"`` samples the shape's volume SDF at soft vertices and minimizes it over
                soft edges and faces, as analytic shapes do. Depth and direction then come from
                the signed distance field, which stays defined deep inside the shape, so this
                back-end is more robust when the solver does not keep the soft body free of
                penetration. The contact surface is as accurate as the SDF voxel size. On
                nonconvex meshes, the bounded edge and face searches can miss a narrow
                penetration when the distance field has multiple local minima. A mesh
                needs a volume SDF, provisioned with
                :meth:`ModelBuilder.ShapeConfig.configure_sdf` (``force_sdf=True``) or
                :meth:`Mesh.build_sdf`, which requires a CUDA device. Every mesh with a volume
                SDF is selected, and :attr:`~newton.ShapeFlags.COLLIDE_PARTICLES` is honored at
                each collision, so such a mesh adds candidate pairs and default contact capacity
                even while that flag is clear. A mesh without one that collides with particles at
                construction keeps ``"bvh"`` contacts, and a warning lists such meshes. With a
                nonuniform shape scale, bake that same scale into the SDF
                (``Mesh.build_sdf(scale=...)``) for correct depth and direction deep inside the
                mesh; an SDF baked with another scale does not match the shape. The
                complete feature-pair coverage used by rigid-soft Divide-and-Truncate holds only
                for meshes on ``"bvh"`` contacts. ``"sdf"`` contacts ignore per-vertex mesh
                surface velocities (``Mesh.mesh.velocities``), which ``"bvh"`` and per-particle
                mesh contacts apply to friction and normal contact damping; the motion of the
                shape's body is applied by all of them. For a mesh that is not watertight,
                ``"bvh"`` signs distances with pseudo-normals, while an SDF built with
                ``Mesh.build_sdf(sign_method="auto")`` or through ``force_sdf`` uses winding
                numbers, so the two back-ends can classify inside and outside differently near
                an opening. Gradients through ``"sdf"`` mesh contacts are not validated. Fixed
                at construction.
            requires_grad: Whether pipeline-generated soft contacts require gradients.
                If None, uses ``model.requires_grad``. Rigid-contact gradients come from
                :func:`newton.eval_rigid_contact_kinematics` and do not depend on this flag.
            broad_phase:
                Either a broad phase mode string ("explicit", "nxn", "sap", "tree") or
                a prebuilt broad phase instance for expert usage. ``"tree"`` uses
                an implicit bounding volume hierarchy, which can speed up
                broad-phase queries in large worlds with thousands of shapes.

                .. experimental::

                    The ``"tree"`` mode may change without prior notice.
            narrow_phase: Optional prebuilt narrow phase instance. Must be
                provided together with a broad phase instance for expert usage.
                If its voxel-resolution table is omitted, use the model's table.
                A supplied table must match the model's shape count and device.
            shape_pairs_filtered: Precomputed shape pairs for EXPLICIT mode.
                When broad_phase is "explicit", uses model.shape_contact_pairs if not provided. For
                "nxn"/"sap"/"tree" modes, ignored. The pair count and shape-type routing are used to size
                and specialize internal buffers at construction, so do not modify or resize the
                array while the pipeline is in use. Rebuild the pipeline after changing the pairs.
            include_static_kinematic_pairs: Whether to generate contacts for static-kinematic and
                kinematic-kinematic pairs, which contacts cannot move. Set to ``False`` to filter
                those pairs. Static-static pairs are always filtered. ``None`` (default) generates them.

                .. deprecated:: 1.9
                    Omitting the argument is deprecated for a model that has such pairs when the
                    pipeline is constructed: the default will change to ``False``. Pass ``True``
                    to keep their contacts.
            sdf_hydroelastic_config: Configuration for hydroelastic collision
                handling. Defaults to None.
            shape_pairs_max: Override for the broad-phase candidate-pair
                buffer capacity used by the ``"nxn"``, ``"sap"``, and ``"tree"`` modes.
                Defaults to the worst-case ``N*(N-1)/2`` per-world bound,
                which is rarely hit by either ``"nxn"`` or ``"sap"`` in
                practice -- ``"nxn"`` still applies AABB overlap, group,
                and excluded-pair filtering inside ``BroadPhaseAllPairs``
                before writing, and ``"sap"`` is sparse by design -- so
                the default sizing is typically 10-100x larger than what
                gets emitted on real scenes. Set this to a tighter value
                (e.g. the peak from :meth:`buffer_usage` with ~25% headroom) to avoid multi-GB
                allocations on large scenes; a too-small value triggers
                a buffer overflow warning at runtime. Ignored for the
                ``"explicit"`` mode (which uses the filtered pair list
                length directly) and for expert paths that pass a
                pre-built ``narrow_phase``.
            deterministic: Run-to-run determinism of contact generation and
                ordering. Pass a :class:`warp.DeterministicMode`, or ``None``
                (default) to inherit ``wp.config.deterministic``, which defaults
                to ``NOT_GUARANTEED``. With ``RUN_TO_RUN`` the pipeline sorts
                rigid contacts after the narrow phase, orders rigid-soft contacts
                by candidate or mesh feature, and makes hydroelastic accumulation
                deterministic. See :ref:`Deterministic Contacts` for storage,
                capacity and conditional CUDA graph capture requirements.
                ``GPU_TO_GPU`` is not supported: passing it raises
                :class:`ValueError`, and an inherited one emits a
                :class:`~newton.NewtonWarning` and runs ``RUN_TO_RUN``.
                The ``deterministic`` attribute holds the mode that runs.

                .. deprecated:: 1.9
                    Passing a ``bool`` is deprecated; pass
                    ``wp.DeterministicMode.RUN_TO_RUN`` for ``True`` and
                    ``wp.DeterministicMode.NOT_GUARANTEED`` for ``False``.
            contact_matching: Frame-to-frame contact matching mode.  One of
                ``"disabled"``, ``"latest"``, or ``"sticky"``.  Any
                non-disabled mode implies
                ``deterministic=wp.DeterministicMode.RUN_TO_RUN``, including
                its shape-count limit, and populates
                :attr:`Contacts.rigid_contact_match_index`.
                Defaults to ``"disabled"``.

                .. experimental::

                    The ``"sticky"`` mode may change without prior notice.
            contact_matching_pos_threshold: World-space distance threshold [m].
                In latest mode, compare the previous and current contact midpoints
                ``0.5 * (world(point0) + world(point1))``; movement beyond the
                threshold breaks the match. In sticky mode,
                compare both transported body-local witnesses with their fresh
                points, or match a travelling contact when the changes in one
                body's world-oriented witness offset and in the world-space
                witness separation stay within this threshold. A matched contact
                keeps fresh geometry if either transported witness exceeds the
                position threshold or its fresh margin-aware gap opens wider than the
                threshold; its identity is retained.
                Defaults to ``0.0005``.
            contact_matching_normal_dot_threshold: Minimum dot product between
                old and new contact normals for a match.
            contact_report: Allocate ``rigid_contact_new_indices`` /
                ``rigid_contact_new_count`` / ``rigid_contact_broken_indices``
                / ``rigid_contact_broken_count`` on the :class:`Contacts`
                container, populated each frame.  Requires a non-disabled
                ``contact_matching`` mode.
            verify_buffers: Run a ``dim=[1]`` diagnostic kernel at the end of
                the narrow phase that prints warnings on any intermediate
                candidate-pair or final rigid contact buffer overflow; see
                :class:`NarrowPhase` for the full counter list.  Defaults to
                ``True``.  Overhead is one extra kernel launch per collision
                pass; disable in hot loops or CUDA graph capture once buffer
                sizes are known to be adequate.
            speculative_contact_gap_max: Cap on the velocity-derived rigid-contact
                detection gap [m]. The effective gap is the larger of the authored
                gap and the capped velocity-derived gap. Must be a non-negative
                finite number or ``None``. ``None`` disables speculative contacts;
                ``0.0`` enables them without enlarging authored gaps. Defaults to
                ``None``. See
                :ref:`Speculative contacts <speculative-contacts>`.
            dynamic_shape_scale: Query texture SDFs built without a baked scale with the current
                :attr:`Model.shape_scale <newton.Model.shape_scale>` on every call, which is slower.
                Enable this when such a shape's scale changes after construction. When ``False`` and
                every such shape has unit scale at construction, these queries are compiled for unit
                scale; routing a rescaled shape through mesh-SDF collision makes the device print a
                warning once and a later :meth:`collide` call outside graph capture raise
                :class:`RuntimeError`. Mesh-plane and mesh-convex contacts are unaffected.
                This option does not update derived collision bounds. After rescaling meshes,
                convex meshes, or heightfields, also update :attr:`Model.shape_collision_radius`,
                :attr:`Model.shape_collision_aabb_lower`, and :attr:`Model.shape_collision_aabb_upper`
                to match the new scale, or broadphase culling can miss contacts. It does not rebuild
                baked SDFs or heightfield collision data. Recreate affected shapes at the new scale
                on a :class:`ModelBuilder`, then finalize a new model and construct a new collision pipeline.
                For explicitly prebuilt mesh SDFs, first rerun :meth:`Mesh.build_sdf` with the new scale.
                Ignored when ``narrow_phase`` is provided. Defaults to ``False``.
            publish_capacity: Whether to publish the resolved capacities as the model's
                default :attr:`~newton.Model.rigid_contact_max` and
                :attr:`~newton.Model.soft_contact_max`. Pass ``False`` for a private
                pipeline, such as a solver's internal one. Defaults to ``True``.
            mesh_sdf_waves: Process mesh-mesh SDF contacts in waves through a fixed-size edge list
                instead of one fused kernel. This can improve throughput when many mesh edges are
                near other shapes, but the extra launches and memory traffic can slow some workloads.
                Applies with contact reduction on CUDA when all mesh SDFs are texture SDFs and there
                are no heightfields. Ignored, with a warning, when ``narrow_phase`` is provided. Graph capture needs
                :func:`warp.is_conditional_graph_supported`; outside a graph, each wave synchronizes
                with the host. Contacts equal the fused kernel's only with ``deterministic``.
                Warns with :class:`~newton.NewtonWarning` when it has no effect. Defaults to ``False``.
            mesh_sdf_wave_capacity: Maximum edges per wave, from 256 to 2**30. The edge and
                flat-contact lists together use about 20.25 bytes per edge. ``None`` (default)
                sizes the lists to the device and mesh pair capacity. Only active waves allocate these lists.

        .. experimental::

            Rigid-contact autodiff via
            :func:`newton.eval_rigid_contact_kinematics` may change
            without prior notice; see :meth:`collide`. ``mesh_sdf_waves`` and
            ``mesh_sdf_wave_capacity`` may change or be removed without prior notice.
        """
        if rigid_soft_full_surface_mesh_backend not in ("bvh", "sdf"):
            raise ValueError(
                "rigid_soft_full_surface_mesh_backend must be 'bvh' or 'sdf', "
                f"got {rigid_soft_full_surface_mesh_backend!r}"
            )
        self.rigid_soft_full_surface_mesh_backend = rigid_soft_full_surface_mesh_backend
        if contact_matching not in ("disabled", "latest", "sticky"):
            raise ValueError(
                f"contact_matching must be one of 'disabled', 'latest', 'sticky', got {contact_matching!r}"
            )
        if contact_matching_pos_threshold < 0.0:
            raise ValueError(
                f"contact_matching_pos_threshold must be non-negative, got {contact_matching_pos_threshold}"
            )
        if not -1.0 <= contact_matching_normal_dot_threshold <= 1.0:
            raise ValueError(
                f"contact_matching_normal_dot_threshold must be in [-1, 1], got {contact_matching_normal_dot_threshold}"
            )
        matching_enabled = contact_matching != "disabled"
        matching_sticky = contact_matching == "sticky"
        if contact_report and not matching_enabled:
            raise ValueError('contact_report=True requires contact_matching != "disabled"')
        if body_pair_reduction is not None and not isinstance(body_pair_reduction, self.BodyPairReductionConfig):
            raise TypeError(
                "body_pair_reduction must be CollisionPipeline.BodyPairReductionConfig or None, "
                f"got {type(body_pair_reduction).__name__}"
            )
        if body_pair_reduction is not None and matching_sticky:
            raise ValueError('body_pair_reduction requires contact_matching="latest" or "disabled"')
        if speculative_contact_gap_max is not None and (
            not np.isfinite(speculative_contact_gap_max) or speculative_contact_gap_max < 0.0
        ):
            raise ValueError(
                "speculative_contact_gap_max must be a non-negative finite number or None, "
                f"got {speculative_contact_gap_max!r}"
            )

        deterministic_mode = resolve_deterministic_mode(deterministic, "CollisionPipeline")
        # Any non-disabled matching mode implies deterministic sorting.
        if matching_enabled:
            deterministic_mode = wp.DeterministicMode.RUN_TO_RUN
        deterministic = deterministic_mode != wp.DeterministicMode.NOT_GUARANTEED

        mode_from_broad_phase: str | None = None
        broad_phase_instance: BroadPhaseAllPairs | BroadPhaseSAP | BroadPhaseExplicit | None = None
        if broad_phase is not None:
            if isinstance(broad_phase, str):
                mode_from_broad_phase = _normalize_broad_phase_mode(broad_phase)
            else:
                broad_phase_instance = broad_phase

        shape_count = model.shape_count
        device = model.device
        using_expert_components = broad_phase_instance is not None or narrow_phase is not None

        # Resolve rigid contact capacity with explicit > model > estimated precedence.
        if rigid_contact_max is None:
            model_rigid_contact_max = model.rigid_contact_max
            if model_rigid_contact_max is not None:
                rigid_contact_max = model_rigid_contact_max
            else:
                rigid_contact_estimate = _estimate_rigid_contact_details(model)
                rigid_contact_max = rigid_contact_estimate.capacity
                _warn_large_rigid_contact_estimate(rigid_contact_estimate)
        self._rigid_contact_max = rigid_contact_max
        if soft_contact_gap is None:
            soft_contact_gap = 0.01
        if soft_contact_gap < 0.0:
            raise ValueError(f"soft_contact_gap must be >= 0, got {soft_contact_gap}")

        if max_triangle_pairs is not None and max_triangle_pairs <= 0:
            raise ValueError("max_triangle_pairs must be > 0 or None")
        if requires_grad is None:
            requires_grad = model.requires_grad

        shape_world = getattr(model, "shape_world", None)
        shape_flags = getattr(model, "shape_flags", None)
        # Variant rows can hold variant shapes with other types and flags; routing and capacities cover all.
        variant_options = _variant_options(model)
        if variant_options is not None:
            shape_flags = model._shape_option_flags()
        with wp.ScopedDevice(device):
            shape_aabb_lower = wp.zeros(shape_count, dtype=wp.vec3, device=device)
            shape_aabb_upper = wp.zeros(shape_count, dtype=wp.vec3, device=device)

        self.model = model
        self._empty_mesh_recovery = empty_mesh_recovery(model.device.alias)
        self._mesh_recovery_pair_max = None
        self.shape_count = shape_count
        self.device = device
        self._compute_shape_aabbs = compute_shape_aabbs
        # Shapes whose AABB and narrow-phase data collide() updates; None updates every shape.
        self._updated_shapes: wp.array[wp.int32] | None = None
        self._explicit_mesh_support = None
        self.reduce_contacts = reduce_contacts
        self._body_pair_reduction = body_pair_reduction
        self.requires_grad = requires_grad
        self.include_static_kinematic_pairs = include_static_kinematic_pairs is None or include_static_kinematic_pairs
        self.speculative_contact_gap_max = speculative_contact_gap_max
        self._speculative_enabled = speculative_contact_gap_max is not None
        contact_writer = write_contact_speculative if self._speculative_enabled else write_contact

        # Host copy of the explicit pair list, read at most once during setup.
        explicit_pairs_host = None
        # None unless include_static_kinematic_pairs is omitted and a shape is kinematic.
        immovable_shapes = _immovable_shapes(model) if include_static_kinematic_pairs is None else None

        unit_scale_sdf_shapes = None
        if using_expert_components:
            if broad_phase_instance is None or narrow_phase is None:
                raise ValueError("Provide both broad_phase and narrow_phase for expert component construction")
            if body_pair_reduction is not None:
                raise ValueError("body_pair_reduction requires the pipeline to build its own narrow phase")
            if sdf_hydroelastic_config is not None:
                raise ValueError("sdf_hydroelastic_config cannot be used when narrow_phase is provided")
            if contact_reduction_hashtable_size_factor != 0.25:
                raise ValueError(
                    "contact_reduction_hashtable_size_factor cannot be used when narrow_phase is provided; "
                    "construct the NarrowPhase with that value instead"
                )
            self.broad_phase_mode = _infer_broad_phase_mode_from_instance(broad_phase_instance)
            self.broad_phase = broad_phase_instance
        else:
            self.broad_phase_mode = mode_from_broad_phase or "explicit"
            if self.broad_phase_mode == "explicit":
                self.broad_phase = BroadPhaseExplicit()
            elif self.broad_phase_mode in ("nxn", "sap", "tree"):
                if shape_world is None:
                    raise ValueError(f"model.shape_world is required for broad_phase={self.broad_phase_mode!r}")
                if self.broad_phase_mode == "nxn":
                    self.broad_phase = BroadPhaseAllPairs(shape_world, shape_flags=shape_flags, device=device)
                elif self.broad_phase_mode == "sap":
                    self.broad_phase = BroadPhaseSAP(
                        shape_world, shape_flags=shape_flags, sort_type="auto", device=device
                    )
                else:
                    self.broad_phase = _BroadPhaseImplicitTree(
                        shape_world,
                        shape_flags=shape_flags,
                        excluded=model.shape_collision_filter_pairs_array(),
                        device=device,
                    )
            else:
                raise ValueError(f"Unsupported broad phase mode: {self.broad_phase_mode}")

        needs_routing = narrow_phase is None or (self.broad_phase_mode == "explicit" and narrow_phase.has_meshes)
        if self.broad_phase_mode == "explicit":
            if shape_pairs_filtered is None:
                shape_pairs_filtered = getattr(model, "shape_contact_pairs", None)
            if shape_pairs_filtered is None:
                raise ValueError(
                    "shape_pairs_filtered must be provided for explicit broad phase (or set model.shape_contact_pairs)"
                )
            self.shape_pairs_filtered = shape_pairs_filtered
            self.shape_pairs_max = len(shape_pairs_filtered)
            self.shape_pairs_excluded = None
            self.shape_pairs_excluded_count = 0
            if needs_routing or immovable_shapes is not None:
                explicit_pairs_host = shape_pairs_filtered.numpy().reshape(-1, 2)
            self.broad_phase._warn_large_pair_count(
                shape_pairs_filtered if explicit_pairs_host is None else explicit_pairs_host,
                shape_world,
                model.world_count,
            )
        else:
            self.shape_pairs_filtered = None
            self.shape_pairs_max = _resolve_shape_pairs_max(model, None if using_expert_components else shape_pairs_max)
            self.shape_pairs_excluded = self._build_excluded_pairs(model)
            self.shape_pairs_excluded_count = (
                self.shape_pairs_excluded.shape[0] if self.shape_pairs_excluded is not None else 0
            )

        shape_types = None
        route_mask = None
        if needs_routing and getattr(model, "shape_type", None) is not None:
            shape_types = model.shape_type.numpy()
            route_mask = _shape_collide_mask(model, len(shape_types))
            if explicit_pairs_host is not None:
                # Explicit pairs override collision flags, including for disabled meshes.
                shapes = explicit_pairs_host.ravel()
                listed = np.zeros(shape_count, dtype=bool)
                listed[shapes[(shapes >= 0) & (shapes < shape_count)]] = True
                self._explicit_mesh_support = _explicit_mesh_support(model, shape_types, listed, route_mask)
                route_mask = listed
                # Particle contacts read every shape. An empty list still needs a thread to reset counters.
                if narrow_phase is None and model.particle_count == 0 and 0 < np.count_nonzero(listed) < shape_count:
                    self._updated_shapes = wp.array(np.flatnonzero(listed), dtype=wp.int32, device=device)

        # A variant row can take a surface-velocity mesh after construction.
        mesh_properties = (
            getattr(model, "_shape_mesh_properties", None),
            getattr(model, "_variant_shape_geometry", {}).get("_shape_mesh_properties"),
        )
        self._rigid_contact_surface_velocity = any(
            properties is not None
            and np.any(
                properties.numpy() & int(MeshProperties.SURFACE_VELOCITY),
                where=True if route_mask is None or variant_options is not None else route_mask,
            )
            for properties in mesh_properties
        )

        if narrow_phase is not None:
            if deterministic and not narrow_phase.deterministic:
                raise ValueError(
                    "CollisionPipeline(deterministic=RUN_TO_RUN) requires a deterministic "
                    "NarrowPhase. Either omit narrow_phase or construct it with "
                    "deterministic=wp.DeterministicMode.RUN_TO_RUN."
                )
            if bool(getattr(narrow_phase, "speculative", False)) != self._speculative_enabled:
                raise ValueError(
                    "Provided narrow_phase speculative mode must match "
                    "CollisionPipeline(speculative_contact_gap_max=...)."
                )
            if narrow_phase.max_candidate_pairs < self.shape_pairs_max:
                raise ValueError(
                    "Provided narrow_phase.max_candidate_pairs is too small for this model and broad phase mode "
                    f"(required at least {self.shape_pairs_max}, got {narrow_phase.max_candidate_pairs})"
                )
            if mesh_sdf_waves or mesh_sdf_wave_capacity is not None:
                warnings.warn(
                    "mesh_sdf_waves and mesh_sdf_wave_capacity are ignored when narrow_phase is provided; "
                    "pass them to NarrowPhase instead.",
                    NewtonWarning,
                    stacklevel=2,
                )
            self.narrow_phase = narrow_phase
            self.hydroelastic_sdf = self.narrow_phase.hydroelastic_sdf
        else:
            if self._speculative_enabled:
                shape_flags_np = model.shape_flags.numpy()
                is_hydroelastic = (shape_flags_np & int(ShapeFlags.HYDROELASTIC)) != 0
                if self.shape_pairs_filtered is None:
                    # NXN and SAP emit pairs from the model topology, not from model.shape_contact_pairs.
                    topology = _shape_contact_pair_broad_phase_topology(model)
                    hydroelastic_pair_count = int(topology.count_pairs(is_hydroelastic).sum())
                else:
                    hydroelastic_pair_count = _shape_contact_pair_count_for_mask(
                        model, is_hydroelastic, shape_pairs=self.shape_pairs_filtered
                    )
                if np.count_nonzero(is_hydroelastic) > 1 and hydroelastic_pair_count:
                    raise NotImplementedError(
                        "Speculative contact generation does not yet support hydroelastic SDF contacts"
                    )

            # Initialize SDF hydroelastic (returns None if no hydroelastic shape pairs in the model)
            hydroelastic_sdf = HydroelasticSDF._from_model(
                model,
                config=sdf_hydroelastic_config,
                writer_func=contact_writer,
                deterministic=deterministic_mode,
                shape_pairs_filtered=self.shape_pairs_filtered,
            )

            # Detect shape classes to optimize narrow-phase kernel launches.
            # Keep mesh and heightfield flags independent: heightfield-only scenes
            # should not trigger mesh-only kernel setup/launches.
            has_meshes = False
            mesh_only = False
            has_heightfields = model.heightfield_count > 0
            use_lean_gjk_mpr = False
            tetrahedron_separation = False
            warp_shared_pairs = True
            warp_shared_non_plane_pairs = True
            exhaustive_hulls_only = False
            mesh_sdf_texture_only = False
            mesh_sdf_identity_scale_only = False
            mesh_sdf_max_edges = None
            mesh_sdf_mean_edges = None
            cluster_edge_centers = None
            max_mesh_mesh_pairs = self.shape_pairs_max
            max_mesh_plane_pairs = self.shape_pairs_max
            if shape_types is not None:
                shape_count_routed = len(shape_types)
                # Variant rows may change their source geometry at runtime.
                # Keep their existing kernel, as well as CPU and tiny scenes.
                if wp.get_device(device).is_cuda and variant_options is None:
                    convex_mask = route_mask & (shape_types == int(GeoType.CONVEX_MESH))
                    convex_count = np.count_nonzero(convex_mask)
                    if convex_count >= _TETRAHEDRON_AABB_MIN_SHAPE_COUNT:
                        # Rendering sources can retain duplicate face vertices.
                        tetrahedron_sources = [mesh.id for mesh in model._mesh_keep_alive if len(mesh.points) == 4]
                        tetrahedron_count = np.count_nonzero(
                            convex_mask & np.isin(model.shape_source_ptr.numpy(), tetrahedron_sources)
                        )
                        if tetrahedron_count >= _TETRAHEDRON_AABB_MIN_SHAPE_COUNT:
                            self._compute_shape_aabbs = _create_shape_aabb_kernel(tight_tetrahedra=True)
                            tetrahedron_separation = bool(tetrahedron_count == convex_count)
                # A variant row can take the geometry of any variant shape it can hold at runtime, so
                # the stages cover every variant shape a routed row can hold, appended as extra
                # rows, and capacities count each row as any of them.
                routed_variant_shapes = np.zeros(0, dtype=np.int64)
                if variant_options is not None:
                    reachable = variant_options.reachable(route_mask)
                    if self.broad_phase_mode != "explicit" or self.shape_pairs_filtered is None:
                        reachable &= variant_options.variant_collides
                    routed_variant_shapes = np.flatnonzero(reachable)

                def with_variant_shapes(name: str, shape_values: np.ndarray) -> np.ndarray:
                    """Per-shape values followed by those of the reachable variant shapes."""
                    if variant_options is None:
                        return shape_values
                    variant_values = model._variant_shape_geometry[name].numpy()[routed_variant_shapes]
                    return np.concatenate((shape_values[:shape_count_routed], variant_values))

                def capacity(mask: np.ndarray) -> np.ndarray:
                    """Per shape, whether it or a variant shape it can hold as a routed variant row is in ``mask``."""
                    if variant_options is None:
                        return mask
                    variant_mask = np.zeros(len(variant_options.variant_types), dtype=bool)
                    variant_mask[routed_variant_shapes] = mask[shape_count_routed:]
                    return mask[:shape_count_routed] | (route_mask & variant_options.any(variant_mask))

                route_types = with_variant_shapes("shape_type", shape_types)
                route_rows = np.concatenate((route_mask, np.ones(len(routed_variant_shapes), dtype=bool)))
                route_shape_types = route_types[route_rows]
                mesh_mask = route_rows & (route_types == int(GeoType.MESH))
                heightfield_mask = route_rows & (route_types == int(GeoType.HFIELD))
                plane_mask = route_rows & (route_types == int(GeoType.PLANE))
                mesh_sdf_pair_mask = mesh_mask | heightfield_mask
                planar_sdf_mask = np.zeros(len(route_types), dtype=bool)
                recovery_shape_mask = np.zeros(len(route_types), dtype=bool)
                recovery_probe_mask = np.zeros(len(route_types), dtype=bool)
                has_meshes = bool(np.any(mesh_mask))
                has_heightfields = bool(np.any(heightfield_mask))
                if (
                    hasattr(model, "_shape_sdf_index")
                    and model._shape_sdf_index is not None
                    and hasattr(model, "_shape_edge_range")
                    and model._shape_edge_range is not None
                ):
                    shape_sdf_index = with_variant_shapes("_shape_sdf_index", model._shape_sdf_index.numpy())
                    shape_edge_range = with_variant_shapes("_shape_edge_range", model._shape_edge_range.numpy())
                    planar_sdf_mask = route_rows & (shape_sdf_index >= 0) & (shape_edge_range[:, 1] > 0)
                    has_planar_sdf_shapes = bool(np.any(planar_sdf_mask))
                    has_meshes = has_meshes or has_planar_sdf_shapes
                    mesh_sdf_pair_mask |= planar_sdf_mask
                    mesh_sdf_shapes = route_rows & (
                        (route_types != int(GeoType.HFIELD))
                        & ((route_types == int(GeoType.MESH)) | (shape_edge_range[:, 1] > 0))
                    )
                    edge_counts = shape_edge_range[mesh_sdf_shapes, 1]
                    mesh_sdf_max_edges = int(edge_counts.max(initial=0))
                    if edge_counts.size:
                        mesh_sdf_mean_edges = float(edge_counts.mean())
                        # Clusters pay off when a large environment is queried by small meshes.
                        # Uniformly dense pairs rarely reject whole clusters. The extra
                        # cluster logic also slows short chunks that bypass culling.
                        if edge_counts.min() < MESH_SDF_CLUSTER_MIN_EDGES:
                            cluster_edge_centers = model._mesh_edge_centers
                    coarse_textures = getattr(model, "_texture_sdf_coarse_textures", None)
                    if coarse_textures is not None and len(coarse_textures) > 0:
                        has_texture_sdf = _volume_sdf_mask(shape_sdf_index, coarse_textures)
                        mesh_sdf_texture_only = bool(
                            np.any(mesh_sdf_shapes) and np.all(has_texture_sdf[mesh_sdf_shapes])
                        )
                        mesh_properties = with_variant_shapes(
                            "_shape_mesh_properties", model._shape_mesh_properties.numpy()
                        )
                        recovery_shape_mask = mesh_sdf_shapes & has_texture_sdf
                        recovery_probe_mask = recovery_shape_mask & (
                            (mesh_properties & int(MeshProperties.RECOVERY_PROBE)) != 0
                        )
                    if mesh_sdf_texture_only:
                        texture_sdf_data = model._texture_sdf_data.numpy()
                        scale_baked = texture_sdf_data["scale_baked"]
                        mesh_sdf_shape_indices = np.flatnonzero(mesh_sdf_shapes)
                        runtime_scale_sdf_shapes = mesh_sdf_shape_indices[
                            ~scale_baked[shape_sdf_index[mesh_sdf_shape_indices]].astype(bool)
                        ]
                        if dynamic_shape_scale:
                            mesh_sdf_identity_scale_only = runtime_scale_sdf_shapes.size == 0
                        else:
                            shape_scale = with_variant_shapes("shape_scale", model.shape_scale.numpy())
                            mesh_sdf_identity_scale_only = bool(
                                np.all(shape_scale[runtime_scale_sdf_shapes] == np.float32(1.0))
                            )
                            # Variant rows change scale with their variant, which the unit-scale check would
                            # report as a rescale.
                            if variant_options is not None:
                                on_shapes = runtime_scale_sdf_shapes[runtime_scale_sdf_shapes < shape_count_routed]
                                if on_shapes.size < runtime_scale_sdf_shapes.size or np.any(
                                    variant_options.row_mask[on_shapes]
                                ):
                                    mesh_sdf_identity_scale_only = False
                            if mesh_sdf_identity_scale_only and runtime_scale_sdf_shapes.size > 0:
                                unit_scale_sdf_shapes = runtime_scale_sdf_shapes
                # Per-shape capacity masks: a variant row counts as any variant shape it can hold.
                mesh_capacity = capacity(mesh_mask)
                heightfield_capacity = heightfield_mask[:shape_count_routed]
                plane_capacity = plane_mask[:shape_count_routed]
                planar_sdf_capacity = capacity(planar_sdf_mask)
                if model._texture_sdf_data is not None:
                    # Both shapes need textures, and at least one must be an
                    # eligible probe. Dense meshes cannot use recovery storage.
                    textured_mesh = capacity(recovery_shape_mask)
                    recovery_probe = capacity(recovery_probe_mask)
                    if explicit_pairs_host is not None:
                        a, b = explicit_pairs_host.T
                        self._mesh_recovery_pair_max = int(
                            np.count_nonzero(
                                textured_mesh[a] & textured_mesh[b] & (recovery_probe[a] | recovery_probe[b])
                            )
                        )
                    else:
                        self._mesh_recovery_pair_max = _compute_per_world_mask_pair_max(
                            model, recovery_probe, textured_mesh
                        )
                if self.broad_phase_mode == "explicit" and self.shape_pairs_filtered is not None:
                    # Explicit pair types are fixed at pipeline construction, including
                    # intentional cross-world pairs, so size only the stages they can reach.
                    # Both stages require a mesh or planar SDF, even in heightfield scenes.
                    if not has_meshes or self.shape_pairs_max == 0:
                        max_mesh_mesh_pairs = 0
                        max_mesh_plane_pairs = 0
                    else:
                        shape_a = explicit_pairs_host[:, 0]
                        shape_b = explicit_pairs_host[:, 1]
                        box_mask = route_mask & (shape_types == int(GeoType.BOX))
                        if variant_options is not None:
                            box_mask &= ~variant_options.row_mask
                        mesh_mesh_routes = (
                            (mesh_capacity[shape_a] & mesh_capacity[shape_b])
                            | (heightfield_capacity[shape_a] & mesh_capacity[shape_b])
                            | (mesh_capacity[shape_a] & heightfield_capacity[shape_b])
                            | (
                                planar_sdf_capacity[shape_a]
                                & planar_sdf_capacity[shape_b]
                                & ~(box_mask[shape_a] & box_mask[shape_b])
                            )
                        )
                        shape_scale = model.shape_scale.numpy()
                        infinite_plane_mask = plane_capacity & (shape_scale[:, 0] == 0.0) & (shape_scale[:, 1] == 0.0)
                        mesh_plane_routes = (mesh_capacity[shape_a] & infinite_plane_mask[shape_b]) | (
                            infinite_plane_mask[shape_a] & mesh_capacity[shape_b]
                        )
                        max_mesh_mesh_pairs = int(np.count_nonzero(mesh_mesh_routes))
                        max_mesh_plane_pairs = int(np.count_nonzero(mesh_plane_routes))
                else:
                    max_mesh_mesh_pairs = min(
                        self.shape_pairs_max,
                        _compute_per_world_mask_pair_max(model, capacity(mesh_sdf_pair_mask)),
                    )
                    max_mesh_plane_pairs = min(
                        self.shape_pairs_max,
                        _compute_per_world_mask_pair_max(model, mesh_capacity, plane_capacity),
                    )
                # Use lean GJK/MPR kernel when scene has no capsules, ellipsoids,
                # cylinders, or cones (which need full support function and axial
                # rolling post-processing)
                lean_unsupported = {
                    int(GeoType.CAPSULE),
                    int(GeoType.ELLIPSOID),
                    int(GeoType.CYLINDER),
                    int(GeoType.CONE),
                }
                route_type_set = set(route_shape_types.tolist())
                # Include all reachable variants. Mesh-mesh pairs bypass triangle
                # generation and register contacts directly in the reducer.
                mesh_only = route_type_set == {int(GeoType.MESH)}
                use_lean_gjk_mpr = not bool(lean_unsupported & route_type_set)
                warp_shared_pairs = device.is_cuda and int(GeoType.CONVEX_MESH) in route_type_set
                if warp_shared_pairs:
                    # Collision meshes can have fewer points than the rendering sources.
                    # Skip null handles and known small meshes, keeping unknown handles eligible.
                    small_sources = [0]
                    small_sources.extend(
                        mesh.id for mesh in model._mesh_keep_alive if len(mesh.points) < _WARP_PAIR_BLOCK_DIM
                    )
                    sources = with_variant_shapes("shape_source_ptr", model.shape_source_ptr.numpy())
                    large_hulls = (
                        route_rows & (route_types == int(GeoType.CONVEX_MESH)) & ~np.isin(sources, small_sources)
                    )
                    warp_shared_pairs = bool(np.any(large_hulls))
                    if route_type_set == {int(GeoType.CONVEX_MESH)} and model._convex_support_lut.shape[0] == 1:
                        long_scans = [
                            mesh.id
                            for mesh in model._mesh_keep_alive
                            if len(mesh.points) >= _WARP_EXHAUSTIVE_HULL_MIN_VERTICES
                        ]
                        exhaustive_hulls_only = bool(np.all(np.isin(sources[route_rows], long_scans)))
                    if warp_shared_pairs and explicit_pairs_host is not None:
                        # Split refinement can use a box proxy for a plane. The unsplit
                        # warp kernel only accepts non-plane pairs.
                        hull_capacity = capacity(large_hulls)
                        non_plane_capacity = capacity(route_rows & (route_types != int(GeoType.PLANE)))
                        valid_pairs = np.all(
                            (explicit_pairs_host >= 0) & (explicit_pairs_host < shape_count_routed), axis=1
                        )
                        a, b = explicit_pairs_host[valid_pairs].T
                        warp_shared_non_plane_pairs = bool(
                            np.any(
                                (hull_capacity[a] & non_plane_capacity[b]) | (non_plane_capacity[a] & hull_capacity[b])
                            )
                        )
                tetrahedron_separation = tetrahedron_separation and route_type_set <= {
                    int(GeoType.BOX),
                    int(GeoType.PLANE),
                    int(GeoType.CONVEX_MESH),
                }

                if max_triangle_pairs is None:
                    # NXN/SAP count from shape masks without materializing the model's lazy pair array.
                    triangle_pair_estimate = _estimate_triangle_pair_details(
                        model,
                        explicit_pairs_host,
                        route_mask,
                        mesh_capacity | heightfield_capacity,
                        planar_sdf_capacity,
                        hydroelastic=hydroelastic_sdf is not None,
                        variant_row_mask=None if variant_options is None else variant_options.row_mask,
                    )
                    max_triangle_pairs = _resolve_auto_triangle_pairs(
                        triangle_pair_estimate,
                        # Mirrors NarrowPhase: the global reducer exists only for reduced mesh routes.
                        has_reducer=self.reduce_contacts and (has_meshes or has_heightfields),
                        deterministic=deterministic,
                        speculative=self._speculative_enabled,
                        hashtable_size_factor=contact_reduction_hashtable_size_factor,
                    )
            if max_triangle_pairs is None:
                max_triangle_pairs = _TRIANGLE_PAIRS_MIN_CAPACITY

            if self.broad_phase_mode == "explicit":
                candidate_pair_work_estimate = self.shape_pairs_max
            else:
                candidate_pair_work_estimate = min(self.shape_pairs_max, _compute_per_world_shape_pairs_max(model))
            has_generic_convex_pairs, generic_convex_pair_work_estimate = _compute_generic_convex_pair_stats(
                model,
                broad_phase_mode=self.broad_phase_mode,
                shape_pairs_filtered=self.shape_pairs_filtered,
                candidate_pair_work_estimate=candidate_pair_work_estimate,
                shape_pairs_host=explicit_pairs_host,
                variant_options=variant_options,
            )
            split_pair_count_threshold = (
                _SPLIT_GJK_MPR_LEAN_PAIR_COUNT_THRESHOLD
                if use_lean_gjk_mpr
                else _SPLIT_GJK_MPR_FULL_PAIR_COUNT_THRESHOLD
            )
            # The all-pairs bound can overstate the workload in sparse worlds.
            # Fuse moderate batches of long scans, but keep the split path for
            # large populations and for explicit lists with known pair counts.
            if (
                exhaustive_hulls_only
                and self.broad_phase_mode != "explicit"
                and shape_count_routed <= split_pair_count_threshold
            ):
                split_pair_count_threshold *= _WARP_EXHAUSTIVE_HULL_MIN_VERTICES // _WARP_PAIR_BLOCK_DIM
            split_gjk_mpr = (
                device.is_cuda
                and has_generic_convex_pairs
                and generic_convex_pair_work_estimate >= split_pair_count_threshold
            )
            # Initialize narrow phase with pre-allocated buffers
            # max_triangle_pairs is a conservative estimate for mesh collision triangle pairs
            # Pass write_contact as custom writer to write directly to final Contacts format
            #
            # contact_max is passed explicitly so NarrowPhase sizes its internal
            # deterministic sort buffers to rigid_contact_max (the same capacity
            # the Contacts buffer uses) rather than falling back to the default
            # max_candidate_pairs.  On SAP/NXN scenes with thousands of shapes
            # the candidate-pair bound (N*(N-1)/2 per world) is orders of
            # magnitude larger than the neighbor-budget contact estimate and
            # allocating sorter scratch at that size burns multi-GB of VRAM.
            group_reduction = None
            if body_pair_reduction is not None:
                if hydroelastic_sdf is not None:
                    raise ValueError("body_pair_reduction does not support hydroelastic contacts")
                # Raw contacts are staged before reduction, so the stage holds at least what an
                # unreduced pipeline allocates by default; rigid_contact_max sizes only the output.
                group_staging_capacity = max(rigid_contact_max, _estimate_rigid_contact_max(model))
                group_reduction, group_pair_bound, group_capacity_request = build_group_reduction_config(
                    model,
                    body_pair_reduction.cell_size,
                    body_pair_reduction.hashtable_size_factor,
                    body_pair_reduction.material_attributes,
                    self.shape_pairs_filtered,
                    group_staging_capacity,
                )
            self.narrow_phase = _PipelineNarrowPhase(
                max_candidate_pairs=self.shape_pairs_max,
                max_triangle_pairs=max_triangle_pairs,
                max_mesh_mesh_pairs=max_mesh_mesh_pairs,
                max_mesh_plane_pairs=max_mesh_plane_pairs,
                reduce_contacts=self.reduce_contacts,
                device=device,
                shape_aabb_lower=shape_aabb_lower,
                shape_aabb_upper=shape_aabb_upper,
                contact_writer_warp_func=contact_writer,
                shape_voxel_resolution=model._shape_voxel_resolution,
                hydroelastic_sdf=hydroelastic_sdf,
                has_meshes=has_meshes,
                mesh_only=mesh_only,
                has_heightfields=has_heightfields,
                use_lean_gjk_mpr=use_lean_gjk_mpr,
                tetrahedron_separation=tetrahedron_separation,
                warp_shared_pairs=warp_shared_pairs and (split_gjk_mpr or warp_shared_non_plane_pairs),
                exhaustive_hulls_only=exhaustive_hulls_only,
                convex_support_acceleration=model._convex_support_lut.shape[0] > 1,
                has_generic_convex_pairs=has_generic_convex_pairs,
                split_gjk_mpr=split_gjk_mpr,
                candidate_pair_work_estimate=candidate_pair_work_estimate,
                mesh_sdf_identity_scale_only=mesh_sdf_identity_scale_only,
                mesh_sdf_texture_only=mesh_sdf_texture_only,
                _mesh_sdf_max_edges=mesh_sdf_max_edges,
                _mesh_sdf_mean_edges=mesh_sdf_mean_edges,
                _mesh_edge_centers=cluster_edge_centers,
                sdf_texture_paired_samples=model._sdf_texture_paired_samples,
                deterministic=deterministic_mode,
                contact_max=rigid_contact_max,
                verify_buffers=verify_buffers,
                contact_reduction_hashtable_size_factor=contact_reduction_hashtable_size_factor,
                speculative=self._speculative_enabled,
                contact_writer_supports_speculative=self._speculative_enabled,
                _group_reduction=group_reduction,
                mesh_sdf_waves=mesh_sdf_waves,
                mesh_sdf_wave_capacity=mesh_sdf_wave_capacity,
            )
            self.hydroelastic_sdf = self.narrow_phase.hydroelastic_sdf

        if immovable_shapes is not None:
            immovable_pair_count = _immovable_shape_pair_count(
                model, immovable_shapes, explicit_pairs_host, broad_phase_instance
            )
            if immovable_pair_count:
                warn_deprecation(
                    "CollisionPipeline generates contacts for static-kinematic and kinematic-kinematic shape pairs "
                    f"({immovable_pair_count} in this model) because include_static_kinematic_pairs was omitted, "
                    "which is deprecated in Newton 1.9: the default will change to False. Pass "
                    "include_static_kinematic_pairs=True to keep these contacts, or False to filter them."
                )

        # Marks shapes whose texture SDF queries assume the unit scale they had at construction.
        shape_unit_scale_sdf = np.zeros(shape_count if unit_scale_sdf_shapes is not None else 0, dtype=np.int32)
        if unit_scale_sdf_shapes is not None:
            shape_unit_scale_sdf[unit_scale_sdf_shapes] = 1
        self._shape_unit_scale_sdf = wp.array(shape_unit_scale_sdf, dtype=wp.int32, device=device)
        self._unit_scale_sdf_rescaled = wp.zeros(min(len(shape_unit_scale_sdf), 1), dtype=wp.int32, device=device)
        self._unit_scale_sdf_rescaled_host = None
        if unit_scale_sdf_shapes is not None:
            self.narrow_phase._shape_unit_scale_sdf = self._shape_unit_scale_sdf
            self.narrow_phase._unit_scale_sdf_rescaled = self._unit_scale_sdf_rescaled
            self._unit_scale_sdf_rescaled_host = wp.zeros(
                1, dtype=wp.int32, device="cpu", pinned=wp.get_device(device).is_cuda
            )

        # Analytic and convex manifolds use compact unique sub-keys even when
        # matching; complex contact families retain the full fingerprint width.
        self._contact_sort_sub_key_bits = getattr(
            self.narrow_phase, "_contact_sort_sub_key_bits", CONTACT_SORT_SUB_KEY_BITS
        )
        # Sort keys are written only in deterministic mode, which contact matching implies.
        # Past the packed key's shape limit the keys hold only the sub-key and the
        # sorter adds a stable pass on the shape pair.
        self._contact_sort_shape_index_bits, self._contact_sort_split_pair_key = (
            contact_sort_key_layout(shape_count, self._contact_sort_sub_key_bits) if deterministic else (0, False)
        )
        self._contact_sort_key_shape_index_bits = (
            0 if self._contact_sort_split_pair_key else self._contact_sort_shape_index_bits
        )

        self._hydro_shape_sdf_data_prepared = self.hydroelastic_sdf is not None
        if self.hydroelastic_sdf is not None:
            # Model SDF descriptors are finalized here; only shape transforms change per frame.
            self.hydroelastic_sdf._prepare_shape_sdf_data(model._texture_sdf_data, model._shape_sdf_index)

        # Allocate buffers
        with wp.ScopedDevice(device):
            self.broad_phase_pair_count = wp.zeros(1, dtype=wp.int32, device=device)
            self.broad_phase_shape_pairs = wp.zeros(self.shape_pairs_max, dtype=wp.vec2i, device=device)
            # The first masked call can be captured, then an eager call can precede replay.
            self._masked_collision_groups = (
                wp.empty_like(model.shape_collision_group) if self.broad_phase_mode != "explicit" else None
            )
            self.geom_data = wp.zeros(shape_count, dtype=wp.vec4, device=device)
            self.geom_transform = wp.zeros(shape_count, dtype=wp.transform, device=device)
            self._geom_interior_point = wp.zeros(shape_count, dtype=wp.vec3, device=device)
            # Updated in place by Model.select_body_variants(); skipped for models without variants.
            has_variant_rows = model._has_variant_rows
            self._shape_variant_row = (
                model._shape_variant_row if has_variant_rows else wp.empty(0, dtype=wp.bool, device=device)
            )
            if self._speculative_enabled:
                self._shape_linear_velocity = wp.zeros(shape_count, dtype=wp.vec3, device=device)
                self._shape_angular_velocity = wp.zeros(shape_count, dtype=wp.vec3, device=device)
                self._shape_search_gap = wp.zeros(shape_count, dtype=wp.float32, device=device)
                self._shape_displacement = wp.zeros(shape_count, dtype=wp.vec3, device=device)
            else:
                self._shape_linear_velocity = wp.empty(0, dtype=wp.vec3, device=device)
                self._shape_angular_velocity = wp.empty(0, dtype=wp.vec3, device=device)
                self._shape_search_gap = wp.empty(0, dtype=wp.float32, device=device)
                self._shape_displacement = wp.empty(0, dtype=wp.vec3, device=device)

        if (
            getattr(self.narrow_phase, "shape_aabb_lower", None) is None
            or getattr(self.narrow_phase, "shape_aabb_upper", None) is None
        ):
            raise ValueError("narrow_phase must expose shape_aabb_lower and shape_aabb_upper arrays")
        if self.narrow_phase.shape_aabb_lower.shape[0] != shape_count:
            raise ValueError(
                "narrow_phase.shape_aabb_lower must have one entry per model shape "
                f"(expected {shape_count}, got {self.narrow_phase.shape_aabb_lower.shape[0]})"
            )
        if self.narrow_phase.shape_aabb_upper.shape[0] != shape_count:
            raise ValueError(
                "narrow_phase.shape_aabb_upper must have one entry per model shape "
                f"(expected {shape_count}, got {self.narrow_phase.shape_aabb_upper.shape[0]})"
            )

        # Mesh/SDF contact reduction indexes this table even for custom components.
        voxel_resolution = getattr(self.narrow_phase, "shape_voxel_resolution", None)
        if voxel_resolution is None:
            self.narrow_phase.shape_voxel_resolution = model._shape_voxel_resolution
        elif voxel_resolution.shape[0] != shape_count:
            raise ValueError(
                "narrow_phase.shape_voxel_resolution must have one entry per model shape "
                f"(expected {shape_count}, got {voxel_resolution.shape[0]})"
            )
        elif voxel_resolution.device != model.device:
            raise ValueError(
                "narrow_phase.shape_voxel_resolution must be on the model device "
                f"(expected {model.device}, got {voxel_resolution.device})"
            )

        # Built here (not in finalize) so models/tasks that never collide don't pay for it.
        # Host-side, so not graph-capture-safe -- construct the pipeline before any capture.
        is_mesh = np.zeros(model.shape_count, dtype=bool)
        # Meshes whose vertex, edge, and face contacts use the mesh BVH.
        mesh_mask = is_mesh
        # Meshes whose vertex, edge, and face contacts sample their volume SDF.
        sdf_mesh_mask = is_mesh
        if enable_rigid_soft_full_surface_contact and model.shape_count:
            is_mesh = np.isin(model.shape_type.numpy(), (int(GeoType.MESH), int(GeoType.CONVEX_MESH)))
            # Mesh feature precompute is costly, so only meshes that collide with particles at
            # construction use it. The rest keep the per-particle path, which still honors
            # COLLIDE_PARTICLES being enabled later.
            mesh_mask = is_mesh & ((model.shape_flags.numpy() & int(ShapeFlags.COLLIDE_PARTICLES)) != 0)
            if rigid_soft_full_surface_mesh_backend == "sdf":
                # SDF contacts need no BVH topology precompute, so every mesh with a volume SDF
                # uses them and the kernels honor COLLIDE_PARTICLES at each collide, as for
                # analytic shapes. Meshes that never collide with particles still cost candidate
                # pairs, replay slots, and default contact capacity.
                sdf_mesh_mask = is_mesh & _shape_volume_sdf_mask(model)
                mesh_mask = mesh_mask & ~sdf_mesh_mask
                _warn_mesh_sdf_backend_fallbacks(model, mesh_mask)
        self._soft_sdf_mesh_shapes = np.flatnonzero(sdf_mesh_mask)
        self.soft_rigid_contact_pairs = _build_soft_particle_rigid_contact_pairs(
            model, shape_ok=~(mesh_mask | sdf_mesh_mask)
        )
        self._soft_contact_pair_count = len(self.soft_rigid_contact_pairs)
        self.enable_rigid_soft_full_surface_contact = enable_rigid_soft_full_surface_contact
        self._soft_mesh_contact_data = None
        empty_pairs = wp.empty(0, dtype=wp.vec2i, device=model.device)

        if enable_rigid_soft_full_surface_contact and model.shape_count:
            shape_types = model.shape_type.numpy()
            common_capable = (_full_surface_capable_shape_mask(model) & ~is_mesh) | sdf_mesh_mask
            heightfield_capable = shape_types == int(GeoType.HFIELD)
            _warn_full_surface_fallbacks(model, common_capable | mesh_mask | heightfield_capable)
            self._soft_face_sdf_geo_types = tuple(
                int(geo) for geo in _SDF_SPECIALIZED_GEO_TYPES if np.any(common_capable & (shape_types == int(geo)))
            )
            self._soft_edge_sdf_geo_types = self._soft_face_sdf_geo_types
            self.soft_edge_rigid_pairs = _build_soft_edge_rigid_contact_pairs(model, common_capable)
            self.soft_face_rigid_pairs = _build_soft_face_rigid_contact_pairs(model, common_capable)
            self._soft_heightfield_face_pairs = _build_soft_face_rigid_contact_pairs(model, heightfield_capable)
            mesh_vertex_pairs = _build_soft_particle_rigid_contact_pairs(model, shape_ok=mesh_mask)
            if len(mesh_vertex_pairs):
                self._soft_mesh_contact_data = MeshContactData(
                    model,
                    mesh_mask,
                    mesh_vertex_pairs,
                )
            self._soft_sdf_vertex_pairs = (
                _build_soft_particle_rigid_contact_pairs(model, shape_ok=sdf_mesh_mask)
                if len(self._soft_sdf_mesh_shapes)
                else empty_pairs
            )
        else:
            self.soft_edge_rigid_pairs = empty_pairs
            self.soft_face_rigid_pairs = empty_pairs
            self._soft_heightfield_face_pairs = empty_pairs
            self._soft_sdf_vertex_pairs = empty_pairs
            self._soft_face_sdf_geo_types = ()
            self._soft_edge_sdf_geo_types = ()

        self._soft_contact_tids_size = self.soft_contact_pair_count + sum(
            len(pairs)
            for pairs in (
                self.soft_edge_rigid_pairs,
                self.soft_face_rigid_pairs,
                self._soft_heightfield_face_pairs,
                self._soft_sdf_vertex_pairs,
            )
        )
        if self._soft_contact_tids_size > np.iinfo(np.int32).max:
            raise ValueError("Soft contact candidates exceed the 32-bit contact indexing capacity.")
        self._soft_heightfield_large_scan = False
        if len(self._soft_heightfield_face_pairs):
            terrain = model.heightfield_data.numpy()
            self._soft_heightfield_large_scan = bool(
                np.any((terrain["nrow"] - 1) * (terrain["ncol"] - 1) > _HEIGHTFIELD_CELLS_PER_TASK)
            )
        sdf_pairs = max(len(self.soft_edge_rigid_pairs), len(self.soft_face_rigid_pairs))
        if self.requires_grad or not model.device.is_cuda or sdf_pairs < _SDF_COMPACTION_MIN_PAIRS:
            sdf_pairs = 0
        self._soft_sdf_fallback_tids = wp.empty(sdf_pairs, dtype=wp.int32, device=model.device)
        self._soft_sdf_fallback_count = wp.zeros(1, dtype=wp.int32, device=model.device)
        if soft_contact_max is None:
            soft_contact_max = self._soft_contact_tids_size
            if self._soft_mesh_contact_data is not None:
                soft_contact_max += self._soft_mesh_contact_data.contact_capacity_hint
        if soft_contact_max >= np.iinfo(np.int32).max:
            raise ValueError("Soft contact capacity exceeds 32-bit contact indexing.")
        self.soft_contact_gap = soft_contact_gap
        # Soft (cloth) self-contact tuning values, populated by
        # init_soft_self_contact(); consumed at detection time like
        # soft_contact_gap (detection query radius = margin + gap; pairs
        # closer than the exclusion radius in the rest shape are skipped).
        self.soft_self_contact_margin = 0.0
        self.soft_self_contact_gap = 0.0
        self.soft_self_contact_rest_shape_exclusion_radius = 0.0
        self._soft_mesh_sorter = (
            MeshContactSorter(soft_contact_max, self.device)
            if deterministic and self._soft_mesh_contact_data is not None
            else None
        )
        self._soft_contact_max = soft_contact_max
        model._validate_contact_capacity(rigid_contact_max, soft_contact_max)

        self.requires_grad = requires_grad
        if (
            (requires_grad or enable_rigid_soft_full_surface_contact)
            and variant_options is not None
            and model.particle_count > 0
        ):
            # Differentiable and full-surface soft contacts do not cull shapes by their AABBs.
            raise NotImplementedError(
                "Soft contacts with requires_grad=True or enable_rigid_soft_full_surface_contact=True "
                "do not support body variants."
            )
        self.deterministic = deterministic_mode
        per_contact_props = self.narrow_phase.hydroelastic_sdf is not None
        if deterministic:
            with wp.ScopedDevice(device):
                self._sort_key_array = wp.zeros(rigid_contact_max, dtype=wp.int64, device=device)
            self._contact_sorter = ContactSorter(
                rigid_contact_max,
                key_bit_count=self._contact_sort_sub_key_bits + 2 * self._contact_sort_key_shape_index_bits,
                pair_shape_index_bits=self._contact_sort_shape_index_bits if self._contact_sort_split_pair_key else 0,
                per_contact_shape_properties=per_contact_props,
                allocate_simple_scratch=False,
                device=device,
            )
        else:
            self._sort_key_array = wp.zeros(0, dtype=wp.int64, device=device)
            self._contact_sorter = None

        self.contact_matching = contact_matching
        self._matching_enabled = matching_enabled
        self._matching_sticky = matching_sticky
        self.contact_report = contact_report
        if matching_enabled:
            self._contact_matcher = ContactMatcher(
                rigid_contact_max,
                sorter=self._contact_sorter,
                shape_world=model.shape_world,
                world_count=model.world_count,
                shape_index_bits=self._contact_sort_shape_index_bits,
                # A split sort hands the matcher bare pair keys.
                sub_key_bits=0 if self._contact_sort_split_pair_key else self._contact_sort_sub_key_bits,
                pos_threshold=contact_matching_pos_threshold,
                normal_dot_threshold=contact_matching_normal_dot_threshold,
                contact_report=contact_report,
                sticky=matching_sticky,
                device=device,
            )
        else:
            self._contact_matcher = None

        if body_pair_reduction is not None:
            self._body_pair_reducer = BodyPairReduction(
                self.narrow_phase.group_contact_reducer, rigid_contact_max, group_pair_bound, group_capacity_request
            )
        else:
            self._body_pair_reducer = None
        # A scene without primitive or convex pairs reduces nothing by group, so its buffers stay unstamped.
        self._reduces_body_pairs = (
            body_pair_reduction is not None and self.narrow_phase.group_contact_reducer is not None
        )
        pair_capacity = self.narrow_phase.max_mesh_mesh_pairs
        if self._mesh_recovery_pair_max is not None:
            pair_capacity = min(pair_capacity, self._mesh_recovery_pair_max)
        texture_data = model._texture_sdf_data
        self._mesh_recovery_pair_max = 0
        if (
            texture_data is not None
            and texture_data.shape[0] > 0
            and pair_capacity > 0
            and model.body_count > 0
            and self.narrow_phase.shape_pairs_mesh_mesh is not None
            and type(self.narrow_phase).launch_custom_write is NarrowPhase.launch_custom_write
            and self.narrow_phase._contact_writer is contact_writer
            and not self._reduces_body_pairs
            and not self.requires_grad
            and self.rigid_contact_max > 0
        ):
            self._mesh_recovery_pair_max = pair_capacity

        # Soft (cloth) self-contact: disabled until init_soft_self_contact() creates
        # the shared detector (re-pointed per Contacts buffer; see
        # _get_soft_self_contact_detector).
        self._soft_self_contact_detector: TriMeshCollisionDetector | None = None

        # Peak need and overflowing passes of each capacity-limited buffer, then the rigid-contact capacity of
        # the latest pass, kept on the device; see buffer_usage().
        buffer_usage = np.zeros(2 * len(_BUFFER_USAGE_NAMES) + 1, dtype=np.int32)
        buffer_usage[-1] = self.rigid_contact_max
        self._buffer_usage = wp.array(buffer_usage, dtype=wp.int32, device=device)
        self._buffer_usage_capacity = self._buffer_usage_capacities()
        self._buffer_usage_reported: set[str] = set()
        self._buffer_usage_poll_interval = _BUFFER_USAGE_POLL_INTERVAL
        self._buffer_usage_passes = 0
        # Recorded usage launches with the Contacts counter and capacity they read; see _record_buffer_usage().
        self._buffer_usage_commands: tuple[wp.array, int, list[wp.Launch]] | None = None

        # Publish only after all construction succeeds.
        if publish_capacity:
            model.rigid_contact_max = rigid_contact_max
            model.soft_contact_max = soft_contact_max
            model._contact_capacity_initialized = True

    @property
    def body_pair_reduction(self) -> CollisionPipeline.BodyPairReductionConfig | None:
        """Body-pair reduction configuration, fixed at construction, or ``None`` when disabled.

        .. experimental::
        """
        return self._body_pair_reduction

    def body_pair_reduction_stats(self) -> dict | None:
        """Whole-run body-pair reduction telemetry, or ``None`` when body-pair reduction is disabled.

        Forces a device sync; call it outside CUDA graph capture. Counters accumulate over every collision
        pass of this pipeline.

        Returns:
            A dict with the keys below. Every value is an int except ``hashtable_load``, a float.

            - ``total_frames``: collision passes that ran body-pair reduction.
            - ``fallback_frames``: passes that skipped reduction because the group table saturated. Such a
              pass writes its staged contacts unreduced, still bounded by the staging and
              ``rigid_contact_max`` capacities.
            - ``probe_failures``: group-table insertions that ran out of probes; any one makes its pass a
              fallback frame.
            - ``max_hashtable_entries``: peak distinct (group pair, normal bin, cell) entries in one pass.
            - ``hashtable_capacity``: group-table capacity.
            - ``hashtable_load``: ``max_hashtable_entries / hashtable_capacity``, the peak load, not the
              current one.
            - ``max_contacts_in``, ``max_contacts_kept``: peak contacts staged for and kept by one pass.
              ``max_contacts_in`` is bounded by the staging capacity, so after a staging overflow it
              does not measure the capacity the scene needs.
            - ``sum_contacts_in``, ``sum_contacts_kept``: whole-run totals;
              ``sum_contacts_kept / sum_contacts_in`` is the achieved reduction ratio.
            - ``input_overflow_frames``: passes whose contacts overflowed the staging buffer; the excess
              contacts are dropped.
            - ``coverage_fallback_contacts``: automatic-coverage contacts kept because their cell holds
              materially different separations (includes slot winners).
            - ``cell_clamp_events``: contacts whose spatial cell hit the packed +/-31 range.
            - ``invariant_violations``: discarded contacts that out-rank a kept one; counted only in
              verify mode, used by tests.

        .. experimental::
        """
        if self._body_pair_reducer is None:
            return None
        return self._body_pair_reducer.stats()

    def buffer_usage(self) -> dict[str, dict[str, int]]:
        """Report the peak use of the capacity-limited collision buffers over all passes of this pipeline.

        The pipeline records the use of each buffer on the device in every :meth:`collide` call, also
        under CUDA graph replay. To size a large batch of worlds, run a few worlds through the whole
        scenario with automatic capacities. If any ``overflow_passes`` count is nonzero, increase the
        corresponding capacity and repeat with a new pipeline. Dropped candidates can make downstream
        peaks too low. Scale the overflow-free peaks by the world ratio and add a margin.
        Keep the contact-reduction hashtable below half full: fuller tables make mesh contact slow.
        This method forces a device sync; call it outside CUDA graph capture.

        The report does not cover soft contacts or the staging buffer of ``body_pair_reduction``.
        Compare ``Contacts.soft_contact_count`` with ``soft_contact_max``, and check
        ``input_overflow_frames`` of :meth:`body_pair_reduction_stats`.

        For the buffers that are not hydroelastic, this method and :meth:`collide` (every 120 calls
        outside graph capture) warn once per overflowing buffer. Calls under capture and graph replays
        do not advance that count of calls, so call this method to get the warning. For the hydroelastic entries, read
        ``overflow_passes``: the hydroelastic stage reports most of its own overflows, but it can miss an
        overflow of the face-contact buffer.

        Returns:
            A dict that maps each buffer this pipeline allocates to a dict of ints:

            - ``peak``: the most entries one pass needed. Above ``capacity`` when the buffer overflowed.
              For the hashtable, the most entries in use; it can also fail an insert before it is full.
            - ``capacity``: the allocated entries. For ``rigid_contacts``, the capacity of the
              :class:`~newton.Contacts` buffer of the latest pass, also when that pass was a graph replay.
            - ``overflow_passes``: passes that dropped data in this buffer.

            The buffers and the arguments that set their capacities:

            - ``broad_phase_pairs``: candidate shape pairs, ``shape_pairs_max``.
            - ``triangle_pairs``: mesh and heightfield triangle pairs, ``max_triangle_pairs``.
            - ``contact_reduction``: mesh contact candidates before reduction, ``max_triangle_pairs``.
            - ``contact_reduction_hashtable``: reduction hashtable entries,
              ``max_triangle_pairs * contact_reduction_hashtable_size_factor`` rounded up to a power of two.
            - ``rigid_contacts``: rigid contacts, ``rigid_contact_max``.
            - With hydroelastic pairs, ``hydroelastic_broad_phase_blocks``,
              ``hydroelastic_iso_subblocks_0`` to ``_2``, ``hydroelastic_iso_voxels`` and
              ``hydroelastic_face_contacts``: the stages of the hydroelastic contact surface. Their
              capacities scale with :attr:`HydroelasticSDF.Config.buffer_fraction
              <newton.geometry.HydroelasticSDF.Config.buffer_fraction>`, and with ``buffer_mult_broad``,
              ``buffer_mult_iso`` and ``buffer_mult_contact`` per stage.
            - With hydroelastic contact reduction, ``hydroelastic_contact_reduction_hashtable``:
              hashtable entries of the face-contact reduction, the face-contact capacity times
              ``HydroelasticSDF.Config.contact_reduction_hashtable_size_factor``, at least 1024 and rounded up
              to a power of two.

        .. experimental::

            The set of reported buffers and their names follow the pipeline's internal buffers and may
            change without the normal deprecation period.
        """
        report = self._read_buffer_usage()
        self._warn_buffer_overflow(report, stacklevel=3)
        return report

    def _buffer_usage_capacities(self) -> dict[str, int]:
        """Return each reported buffer's capacity, or -1 when this pipeline does not allocate it."""
        narrow_phase = self.narrow_phase
        triangle_pairs = getattr(narrow_phase, "triangle_pairs", None)
        if getattr(narrow_phase, "triangle_pairs_count", None) is None:
            triangle_pairs = None
        reducer = getattr(narrow_phase, "global_contact_reducer", None)
        capacity = {
            "broad_phase_pairs": self.broad_phase_shape_pairs.shape[0],
            "triangle_pairs": -1 if triangle_pairs is None else triangle_pairs.shape[0],
            "contact_reduction": -1 if reducer is None else reducer.capacity,
            "contact_reduction_hashtable": -1 if reducer is None else reducer.hashtable.capacity,
            "rigid_contacts": self.rigid_contact_max,
        }
        hydro = getattr(narrow_phase, "hydroelastic_sdf", None)
        hydro_capacities = (
            (-1,) * 7
            if hydro is None
            else (
                hydro.max_num_blocks_broad,
                *hydro.iso_max_dims[:3],
                hydro.max_num_iso_voxels,
                hydro.max_num_face_contacts,
                # Without reduction the face reducer allocates a placeholder hashtable that it does not use.
                hydro.contact_reduction.reducer.hashtable.capacity if hydro.config.reduce_contacts else -1,
            )
        )
        capacity.update(zip(_BUFFER_USAGE_NAMES[_BUFFER_USAGE_HYDROELASTIC_SLOT:], hydro_capacities, strict=True))
        return capacity

    def _record_buffer_usage(self, contacts: Contacts) -> None:
        """Record this pass's buffer use on the device."""
        # Reuse recorded launches: a full wp.launch() per pass costs more host time than the kernel.
        cached = self._buffer_usage_commands
        if cached is None or cached[0] is not contacts.rigid_contact_count or cached[1] != contacts.rigid_contact_max:
            cached = (contacts.rigid_contact_count, contacts.rigid_contact_max, self._record_usage_commands(contacts))
            self._buffer_usage_commands = cached
        for command in cached[2]:
            command.launch()

    def _poll_buffer_usage(self) -> None:
        """Check the usage record on the host every few passes; call it last in :meth:`collide`.

        A warning that the caller raises as an error then leaves a complete pass. Calls under graph
        capture do not count, so captured calls between eager calls cannot skip the check.
        """
        if self.device.is_cuda and self.device.is_capturing:
            return
        self._buffer_usage_passes += 1
        if self._buffer_usage_passes % self._buffer_usage_poll_interval == 0:
            self._warn_buffer_overflow(self._read_buffer_usage(), stacklevel=4)

    def _record_usage_commands(self, contacts: Contacts) -> list[wp.Launch]:
        """Record the launches that update the usage record from the counters of this pipeline and ``contacts``."""
        capacity = self._buffer_usage_capacity
        narrow_phase = self.narrow_phase
        # Absent buffers get a placeholder counter, which the kernel does not read.
        placeholder = contacts.rigid_contact_count
        triangle_count = narrow_phase.triangle_pairs_count if capacity["triangle_pairs"] >= 0 else placeholder
        reducer = narrow_phase.global_contact_reducer if capacity["contact_reduction"] >= 0 else None
        commands = [
            wp.launch(
                _record_buffer_usage,
                dim=1,
                inputs=[
                    self.broad_phase_pair_count,
                    capacity["broad_phase_pairs"],
                    triangle_count,
                    capacity["triangle_pairs"],
                    placeholder if reducer is None else reducer.contact_count,
                    placeholder if reducer is None else reducer.buffer_overflows,
                    capacity["contact_reduction"],
                    placeholder if reducer is None else reducer.hashtable.active_slots,
                    capacity["contact_reduction_hashtable"],
                    placeholder if reducer is None else reducer.ht_insert_failures,
                    contacts.rigid_contact_count,
                    contacts.rigid_contact_max,
                ],
                outputs=[self._buffer_usage],
                device=self.device,
                record_tape=False,
                record_cmd=True,
            )
        ]
        hydro = narrow_phase.hydroelastic_sdf
        if hydro is not None:
            counts = hydro.iso_buffer_counts
            face_reducer = hydro.contact_reduction.reducer
            commands.append(
                wp.launch(
                    _record_hydroelastic_usage,
                    dim=1,
                    inputs=[
                        counts[0],
                        hydro.max_num_blocks_broad,
                        counts[1],
                        hydro.iso_max_dims[0],
                        counts[2],
                        hydro.iso_max_dims[1],
                        counts[3],
                        hydro.iso_max_dims[2],
                        counts[4],
                        hydro.max_num_iso_voxels,
                        face_reducer.contact_count,
                        face_reducer.buffer_overflows,
                        hydro.max_num_face_contacts,
                        face_reducer.hashtable.active_slots,
                        capacity["hydroelastic_contact_reduction_hashtable"],
                        face_reducer.ht_insert_failures,
                        _BUFFER_USAGE_HYDROELASTIC_SLOT,
                    ],
                    outputs=[self._buffer_usage],
                    device=self.device,
                    record_tape=False,
                    record_cmd=True,
                )
            )
        return commands

    def _read_buffer_usage(self) -> dict[str, dict[str, int]]:
        """Copy the usage record to the host."""
        usage = self._buffer_usage.numpy()
        report = {}
        for slot, name in enumerate(_BUFFER_USAGE_NAMES):
            capacity = self._buffer_usage_capacity[name]
            if name == "rigid_contacts":
                capacity = usage[-1]
            if capacity >= 0:
                report[name] = {
                    "peak": int(usage[2 * slot]),
                    "capacity": int(capacity),
                    "overflow_passes": int(usage[2 * slot + 1]),
                }
        return report

    def _warn_buffer_overflow(self, report: dict[str, dict[str, int]], stacklevel: int) -> None:
        """Warn once per buffer that dropped collision data; ``stacklevel`` points the warning at the caller.

        A buffer counts as reported only when :func:`warnings.warn` returns, so a warning that the caller
        raises as an error comes again from the next check.
        """
        pending = []
        details = []
        for name, usage in report.items():
            if usage["overflow_passes"] == 0 or name in self._buffer_usage_reported or name.startswith("hydroelastic_"):
                continue
            pending.append(name)
            details.append(
                f"{name} in {usage['overflow_passes']:,} passes (peak {usage['peak']:,}, capacity "
                f"{usage['capacity']:,}; increase {_BUFFER_USAGE_OPTIONS[name]})"
            )
        if details:
            warnings.warn(
                "CollisionPipeline buffers overflowed, so contacts are missing: "
                + "; ".join(details)
                + ". CollisionPipeline.buffer_usage() reports the peak use of each buffer.",
                NewtonWarning,
                stacklevel=stacklevel,
            )
            self._buffer_usage_reported.update(pending)

    def refresh_body_pair_reduction_groups(self):
        """Rebuild body-pair material groups and fixed local coverage bounds.

        Groups are built at construction.  Call this outside CUDA graph capture
        after changing ``shape_material_*``, a grouped per-shape attribute, or
        local collider transforms or margins. Automatic coverage bounds refresh in place.
        No-op when body-pair reduction is disabled.

        .. experimental::
        """
        if self._body_pair_reducer is None:
            return
        if self.device.is_cuda and self.device.is_capturing:
            raise RuntimeError("refresh_body_pair_reduction_groups() must be called outside CUDA graph capture")
        shape_group, group_count = build_reduction_groups(self.model, self.body_pair_reduction.material_attributes)
        if group_count > MAX_GROUP_ID + 1:
            raise ValueError(f"body_pair_reduction supports at most {MAX_GROUP_ID + 1} groups, got {group_count}")
        self._body_pair_reducer.refresh_groups(shape_group, self.model)

    @property
    def rigid_contact_max(self) -> int:
        """Maximum rigid contact buffer capacity used by this pipeline."""
        return self._rigid_contact_max

    @property
    def soft_contact_max(self) -> int:
        """Maximum soft contact buffer capacity used by this pipeline."""
        return self._soft_contact_max

    @property
    def soft_contact_pair_count(self) -> int:
        """Number of precomputed (particle, shape) pairs launched for soft contacts.

        This is the base of the default ``soft_contact_max``, which additionally reserves
        edge/face headroom when ``enable_rigid_soft_full_surface_contact`` is set. With that
        flag, mesh and convex-mesh shapes are excluded here: their particle contacts come from
        the full-surface mesh pass, or from the volume-SDF vertex pass for meshes selected by
        ``rigid_soft_full_surface_mesh_backend="sdf"``.
        """
        return self._soft_contact_pair_count

    @property
    def _has_rigid_soft_queries(self) -> bool:
        """Whether any rigid-soft contact pass has candidates, including full-surface passes."""
        return self._soft_contact_tids_size > 0 or self._soft_mesh_contact_data is not None

    def _prepare_soft_contact_ordering(self, contacts: Contacts):
        # Allocate per output buffer so the tape can replay several steps.
        # Stage all possible emissions before applying a smaller user capacity.
        n = self._soft_contact_tids_size
        if not self.deterministic or not n or not self.soft_contact_max:
            return None
        stage = contacts._soft_contact_stage
        if stage is None or stage.soft_contact_max != n:
            stage = Contacts(0, n, requires_grad=contacts.requires_grad, device=contacts.device)
            offsets = wp.empty(n, dtype=int, device=contacts.device)
            # Conditional CUDA graph bodies cannot allocate scan scratch. Warp
            # 1.19 only supports the internally allocated scan.
            scan_kwargs = {}
            if contacts.device.is_cuda and hasattr(wp.utils, "array_scan_temp_storage_size"):
                size = wp.utils.array_scan_temp_storage_size(n, offsets.dtype, contacts.device)
                scan_kwargs["temp_storage"] = wp.empty(size, dtype=wp.uint8, device=contacts.device)
            contacts._soft_contact_stage = stage
            contacts._soft_contact_offsets = offsets
            contacts._soft_contact_scan_kwargs = scan_kwargs
        return stage

    def contacts(self) -> Contacts:
        """
        Allocate and return a new :class:`newton.Contacts` object for this pipeline.

        The returned buffer uses this pipeline's ``requires_grad`` flag (resolved at
        construction from the argument or ``model.requires_grad``).

        For solver-only CUDA graphs, use this method or collide once with a
        directly constructed buffer before capture to bind its recovery storage.
        Recapture the graph if that storage is replaced.

        Returns:
            A newly allocated contacts buffer sized for this pipeline.
        """
        detector = self._soft_self_contact_detector
        soft_self_contact = detector is not None
        contacts = Contacts(
            self.rigid_contact_max,
            self.soft_contact_max,
            # Self-contact buffer sizing mirrors the detector configured by
            # init_soft_self_contact(); Contacts ignores it when the flag is False.
            soft_self_contact=soft_self_contact,
            particle_count=self.model.particle_count,
            tri_count=self.model.tri_count,
            edge_count=self.model.edge_count,
            soft_self_contact_vertex_buffer_pre_alloc=(
                detector.vertex_collision_buffer_pre_alloc if soft_self_contact else 0
            ),
            soft_self_contact_edge_buffer_pre_alloc=(
                detector.edge_collision_buffer_pre_alloc if soft_self_contact else 0
            ),
            soft_self_contact_record_triangle_vertices=(
                detector.record_triangle_contacting_vertices if soft_self_contact else False
            ),
            # The per-thread replay array must span every soft candidate-pair thread (particle + edge +
            # face), independent of soft_contact_max (which the caller may set smaller). See E2 fix.
            soft_contact_tids_size=self._soft_contact_tids_size,
            requires_grad=self.requires_grad,
            device=self.model.device,
            per_contact_shape_properties=self.narrow_phase.hydroelastic_sdf is not None,
            contact_matching=self._matching_enabled,
            contact_report=self.contact_report,
            rigid_contact_surface_velocity=self._rigid_contact_surface_velocity,
        )
        contacts._contact_matching_mode = self.contact_matching
        contacts._rigid_contact_body_pair_reduced = self._reduces_body_pairs
        self._prepare_mesh_recovery(contacts)
        if self._soft_mesh_contact_data is not None:
            allocate_soft_mesh_contact_buffers(contacts)
            contacts._soft_contact_mesh_data = self._soft_mesh_contact_data
        # Keep scan scratch with the output buffers. The extra count is a zero scan sentinel.
        # Differentiable contacts retain the serial feature loop's existing replay behavior.
        contacts._soft_heightfield_work = None
        if self._soft_heightfield_large_scan and not self.requires_grad:
            count = len(self._soft_heightfield_face_pairs)
            contacts._soft_heightfield_work = (
                wp.zeros(count + 1, dtype=wp.int64, device=self.model.device),
                wp.empty(count + 1, dtype=wp.int64, device=self.model.device),
                wp.empty(count, dtype=wp.uint64, device=self.model.device),
            )
        # Flag the buffer so solvers that only consume particle contacts can refuse it (see
        # Contacts._enable_rigid_soft_full_surface_contact); edge/face records appear only when this is set.
        contacts._enable_rigid_soft_full_surface_contact = self.enable_rigid_soft_full_surface_contact

        # attach custom attributes with assignment==CONTACT
        self.model._add_custom_attributes(contacts, Model.AttributeAssignment.CONTACT, requires_grad=self.requires_grad)
        self._prepare_soft_contact_ordering(contacts)
        return contacts

    def init_soft_self_contact(
        self,
        *,
        margin: float = 0.2,
        gap: float = 0.0,
        rest_shape_exclusion_radius: float = 0.0,
        vertex_buffer_pre_alloc: int = 32,
        edge_buffer_pre_alloc: int = 64,
        edge_edge_parallel_epsilon: float = 0.0,
        record_triangle_contacting_vertices: bool = False,
        topological_filter_threshold: int = 2,
        external_vertex_filter_map: dict | None = None,
        external_edge_filter_map: dict | None = None,
    ) -> None:
        """Configure soft (cloth) self-contact detection on this pipeline.

        After configuration, :meth:`contacts` allocates the self-contact result
        buffers (:attr:`Contacts.soft_self_contact_data`) on every returned
        buffer, and :meth:`collide` runs vertex-triangle and edge-edge
        detection into them when called with ``soft_self_contact=True``.

        This is the configuration entry point for standalone pipeline use; a
        solver that owns the pipeline calls this internally, seeded from its
        own self-contact parameters.

        Args:
            margin: Self-contact interaction distance [m] (surface offset at
                which force terms begin to act), consumed by solver force terms.
            gap: Additional detection-only distance [m]; detection queries use
                ``margin + gap``, mirroring the ``ShapeConfig.margin`` /
                ``ShapeConfig.gap`` convention.
            rest_shape_exclusion_radius: Pairs closer than this distance [m]
                in the rest shape (``model.particle_q``) are excluded from
                detection — for meshes whose regions are close by design
                (layered cloth, seams). ``0`` disables the filter.
            vertex_buffer_pre_alloc: Per-vertex collision buffer capacity;
                pairs beyond it are silently dropped during detection.
            edge_buffer_pre_alloc: Per-edge collision buffer capacity;
                pairs beyond it are silently dropped during detection.
            edge_edge_parallel_epsilon: Squared length threshold [m²] for treating an edge as a point.
                The default collapses only zero-length edges. Warp handles parallel edges separately.
                For compatibility, a positive value also sets the sine threshold for choosing
                rigid-soft mesh edge reference normals. A value of zero uses ``1e-5`` for that threshold.
            record_triangle_contacting_vertices: Also record per-triangle
                contacting vertices.
            topological_filter_threshold: Ring distance under which candidate
                pairs are filtered out.
            external_vertex_filter_map: Extra vertex-triangle exclusions.
            external_edge_filter_map: Extra edge-edge exclusions.
        """
        if margin < 0.0:
            raise ValueError(f"soft self-contact margin must be >= 0, got {margin}")
        if gap < 0.0:
            raise ValueError(f"soft self-contact gap must be >= 0, got {gap}")
        if rest_shape_exclusion_radius < 0.0:
            raise ValueError(f"rest_shape_exclusion_radius must be >= 0, got {rest_shape_exclusion_radius}")
        if self.model.tri_count == 0:
            raise ValueError("init_soft_self_contact() requires a model with triangles (cloth/soft mesh).")
        self.soft_self_contact_margin = margin
        self.soft_self_contact_gap = gap
        self.soft_self_contact_rest_shape_exclusion_radius = rest_shape_exclusion_radius
        # The explicit opt-in is what creates the detector (its BVHs are built
        # from model.particle_q); the result struct stays unallocated until the
        # first Contacts buffer is bound. Re-configuring rebuilds the detector.
        self._soft_self_contact_detector = TriMeshCollisionDetector(
            self.model,
            record_triangle_contacting_vertices=record_triangle_contacting_vertices,
            vertex_collision_buffer_pre_alloc=vertex_buffer_pre_alloc,
            edge_collision_buffer_pre_alloc=edge_buffer_pre_alloc,
            edge_edge_parallel_epsilon=edge_edge_parallel_epsilon,
            topological_contact_filter_threshold=topological_filter_threshold,
            external_vertex_triangle_filtering_map=external_vertex_filter_map,
            external_edge_edge_filtering_map=external_edge_filter_map,
        )
        if self._soft_mesh_contact_data is not None:
            self._soft_mesh_contact_data.detector = self._soft_self_contact_detector

    def set_collision_detection_range(
        self,
        *,
        soft_contact_gap: float | None = None,
        soft_self_contact_margin: float | None = None,
        soft_self_contact_gap: float | None = None,
    ) -> None:
        """Update the detection ranges consumed by :meth:`collide`.

        Only the values provided are changed; ``None`` keeps the current
        setting, and changes take effect at the next :meth:`collide` call.
        Rigid (shape-shape) ranges are per-shape model data
        (:attr:`Model.shape_margin`, :attr:`Model.shape_gap`) and are not
        covered here. A solver that owns the pipeline drives self-contact
        detection from its own parameters, so this setter affects standalone
        :meth:`collide` use.

        Args:
            soft_contact_gap: Detection-only distance [m] added to the
                per-particle radius for particle-shape contact queries.
            soft_self_contact_margin: Self-contact interaction distance [m];
                requires :meth:`init_soft_self_contact` to have been called.
            soft_self_contact_gap: Additional detection-only self-contact
                distance [m] (queries use ``margin + gap``); requires
                :meth:`init_soft_self_contact` to have been called.
        """
        for name, value in (
            ("soft_contact_gap", soft_contact_gap),
            ("soft_self_contact_margin", soft_self_contact_margin),
            ("soft_self_contact_gap", soft_self_contact_gap),
        ):
            if value is not None and value < 0.0:
                raise ValueError(f"{name} must be >= 0, got {value}")
        if soft_self_contact_margin is not None or soft_self_contact_gap is not None:
            self._ensure_soft_self_contact_detector()
        if soft_contact_gap is not None:
            self.soft_contact_gap = soft_contact_gap
        if soft_self_contact_margin is not None:
            self.soft_self_contact_margin = soft_self_contact_margin
        if soft_self_contact_gap is not None:
            self.soft_self_contact_gap = soft_self_contact_gap

    def _ensure_soft_self_contact_detector(self) -> TriMeshCollisionDetector:
        """Return the shared detector created by :meth:`init_soft_self_contact`."""
        if self._soft_self_contact_detector is None:
            raise ValueError("configure the pipeline with init_soft_self_contact() first.")
        return self._soft_self_contact_detector

    def _get_soft_self_contact_detector(self, contacts: Contacts) -> TriMeshCollisionDetector:
        """Return the shared detector re-pointed at ``contacts.soft_self_contact_data``."""
        data = contacts.soft_self_contact_data
        if data is None:
            raise ValueError(
                "This Contacts buffer has no soft_self_contact_data; allocate it with "
                "CollisionPipeline.contacts() after init_soft_self_contact()."
            )
        detector = self._ensure_soft_self_contact_detector()
        if detector.collision_info is not data:
            detector._bind_external_buffers(data)
        return detector

    def refit_soft_self_contact_bvh(self, new_pos: wp.array[wp.vec3], *, rebuild: bool = False) -> None:
        """Refit (or fully rebuild) the soft self-contact BVHs to ``new_pos``.

        :meth:`collide` automatically refits before self-contact detection.
        Call this method directly to update the trees without detecting, or
        pass ``rebuild=True`` to rebuild them from scratch when repeated
        refitting has degraded their quality under large deformation.

        Args:
            new_pos: Particle positions [m] to fit the BVHs to, e.g.
                ``state.particle_q``.
            rebuild: Rebuild the trees instead of refitting them.
        """
        detector = self._ensure_soft_self_contact_detector()
        if rebuild:
            detector.rebuild(new_pos)
        else:
            detector.refit(new_pos)

    def _detect_soft_self_contact(self, particle_q: wp.array[wp.vec3], contacts: Contacts) -> None:
        """Detect tri-mesh self-contact into ``contacts`` at ``particle_q``."""
        detector = self._get_soft_self_contact_detector(contacts)
        detector.refit(particle_q)
        query_radius = self.soft_self_contact_margin + self.soft_self_contact_gap
        detector.vertex_triangle_collision_detection(
            query_radius,
            min_query_radius=self.soft_self_contact_rest_shape_exclusion_radius,
            min_distance_filtering_ref_pos=self.model.particle_q,
        )
        detector.edge_edge_collision_detection(
            query_radius,
            min_query_radius=self.soft_self_contact_rest_shape_exclusion_radius,
            min_distance_filtering_ref_pos=self.model.particle_q,
        )

    def reset_contact_matching(self, world_mask: wp.array[wp.bool] | None = None) -> None:
        """Clear all or reset-selected previous-frame contact history.

        Masked selections accumulate until the next :meth:`collide` call
        consumes them.

        .. experimental::

        Args:
            world_mask: Optional one-dimensional Warp boolean mask on the
                model device with shape ``(model.world_count + 1,)``. The final
                entry selects global entities whose world index is ``-1``. If
                ``None``, clear all previous-frame contact history immediately.
        """
        world_mask = normalize_reset_world_mask(
            world_mask,
            world_count=int(self.model.world_count),
            device=self.model.device,
        )
        if self._contact_matcher is not None:
            self._contact_matcher.reset(world_mask)

    @staticmethod
    def _build_excluded_pairs(model: Model) -> wp.array[wp.vec2i] | None:
        sorted_pairs = model.shape_collision_filter_pairs_array()
        if sorted_pairs.shape[0] == 0:
            return None
        return wp.array(
            sorted_pairs,
            dtype=wp.vec2i,
            device=model.device,
        )

    def _prepare_mesh_recovery(self, contacts):
        if self._mesh_recovery_pair_max and contacts.rigid_contact_max > 0:
            # A rejected write can still leave a claim. In deterministic mode
            # size for every eligible pair so hash insertion order cannot drop one.
            pair_max = self._mesh_recovery_pair_max
            if not self.deterministic:
                pair_max = min(pair_max, contacts.rigid_contact_max)
            capacity = 2 * pair_max
            storage = contacts._mesh_recovery_contacts
            if storage is None or storage.keys.shape[0] < capacity or storage.deterministic != bool(self.deterministic):
                contacts._mesh_recovery_contacts = allocate_mesh_recovery(
                    capacity, self.device, deterministic=bool(self.deterministic)
                )
            return contacts._mesh_recovery_contacts
        return None

    def collide(
        self,
        state: State,
        contacts: Contacts,
        *,
        soft_self_contact: bool = False,
        dt: float | None = None,
        body_active: wp.array[int] | None = None,
    ):
        """Run the collision pipeline using NarrowPhase.

        Safe to call inside a :class:`wp.Tape` context. The tape records
        particle-shape contact generation so gradients can flow through
        ``state.body_q`` and ``state.particle_q``.

        With ``enable_rigid_soft_full_surface_contact``, SDF edge and face
        detection and heightfield face detection run off the tape even
        when ``requires_grad=True``. Their contact points, barycentric weights
        and normals are fixed during the backward pass. To differentiate
        the contact gap, evaluate it on the tape using those fixed values
        and the live particle positions. Each vertex then contributes its
        barycentric weight times the contact normal to the gap gradient.

        The rigid broad and narrow phases run off the tape.
        Call :func:`newton.eval_rigid_contact_kinematics` after collision
        detection for differentiable rigid-contact quantities.

        .. experimental::

            This rigid-contact gradient path may change without prior notice.
            Usefulness and numerical behaviour are still being assessed across
            real-world scenarios.

        Args:
            state: The current simulation state.
            contacts: The contacts buffer to populate (will be cleared first).
            soft_self_contact: Also run soft (cloth) self-contact detection
                into ``contacts.soft_self_contact_data``. Requires
                :meth:`init_soft_self_contact` to have been called. The
                self-contact BVHs are refitted to ``state.particle_q`` before
                detection. Use :meth:`refit_soft_self_contact_bvh` directly
                when an explicit full rebuild is needed.
            dt: Collision-update horizon [s]. Required when speculative
                contacts are enabled. ``0.0`` disables velocity adaptation for
                this call. Ignored when speculative contacts are disabled. See
                :ref:`Speculative contacts <speculative-contacts>`.
            body_active: Optional int32 mask on the model device, shape ``[body_count]``.
                Zero excludes the body's shapes from rigid pairs for this call.
                World shapes and soft contacts are unaffected. Update the same
                array in place between CUDA graph replays.

                .. experimental::

                    The ``body_active`` option may change without prior notice.
        """
        if body_active is not None and (
            body_active.dtype != wp.int32
            or body_active.shape != (self.model.body_count,)
            or body_active.device != self.device
        ):
            raise ValueError("body_active must be an int32 array of length body_count on the model device")
        if contacts.rigid_contact_body_pair_reduced != self._reduces_body_pairs:
            raise ValueError(
                "body-pair-reduced Contacts buffers and pipelines with body_pair_reduction must be used together; "
                "allocate the buffer with this pipeline's contacts()"
            )
        if self._reduces_body_pairs and (
            contacts.rigid_contact_max != self._rigid_contact_max or str(contacts.device) != str(self.device)
        ):
            raise ValueError("body_pair_reduction requires a Contacts buffer allocated by this pipeline's contacts()")
        # Keep the buffer's full-surface capability marker in sync with this pipeline on every call.
        # collide() may be handed a Contacts created elsewhere (or by a flag-off pipeline); the edge/
        # face passes below would otherwise populate records while the marker stayed False, so
        # particle-only solvers (XPBD, semi-implicit, Style3D) would not raise and would silently
        # ignore them. Mirrors the assignment in CollisionPipeline.contacts().
        contacts._enable_rigid_soft_full_surface_contact = self.enable_rigid_soft_full_surface_contact

        # A reused buffer can retain mesh tags from a full-surface pipeline. The mesh pass
        # resets them itself; without that pass, replacement particle rows need invalid tags.
        if self._soft_mesh_contact_data is None and contacts._soft_contact_mesh_features is not None:
            contacts._soft_contact_mesh_features.view(wp.int32).fill_(-1)

        # Counter zeroing and generation bump are fused into compute_shape_aabbs.
        # Only call contacts.clear() if clear_buffers mode is enabled (debug path).
        # Skip the generation bump here since compute_shape_aabbs will bump it immediately
        # afterwards -- otherwise the generation would advance by 2 per collide() call.
        if contacts.clear_buffers:
            contacts.clear(bump_generation=False)
        elif self._soft_mesh_contact_data is not None or contacts._soft_contact_mesh_features is not None:
            # Non-mesh emitters must not inherit rigid primitive IDs from mesh rows.
            # Fresh particle-only buffers already contain -1, and clear() resets them.
            # Scalar fills preserve every -1 component and avoid slower vector tiling.
            contacts.soft_contact_rigid_indices.view(wp.int32).fill_(-1)

        model = self.model
        # update any additional parameters
        soft_contact_gap = self.soft_contact_gap
        if self._speculative_enabled:
            if dt is None:
                raise ValueError("dt must be provided when speculative contacts are enabled")
            collision_update_dt = dt
            if not np.isfinite(collision_update_dt) or collision_update_dt < 0.0:
                raise ValueError(f"dt must be a non-negative finite number, got {collision_update_dt!r}")
            max_speculative_extension = float(self.speculative_contact_gap_max)
            speculative_active = collision_update_dt > 0.0 and max_speculative_extension > 0.0
            search_gap = self._shape_search_gap if speculative_active else model.shape_gap
        else:
            collision_update_dt = 0.0
            max_speculative_extension = 0.0
            speculative_active = False
            search_gap = model.shape_gap

        shape_gap = model.shape_gap
        # Rigid contact detection -- broad phase + narrow phase.
        # These kernels hardcode record_tape=False internally so they are
        # never captured on an active wp.Tape.  The differentiable
        # soft-contact kernels that follow are tape-safe and recorded normally.

        # Eager calls copy the sticky rescale flag to the host and raise on a copy from an earlier call; never syncs.
        check_unit_scale_sdf = self._shape_unit_scale_sdf.shape[0] > 0 and not wp.get_device(self.device).is_capturing
        if check_unit_scale_sdf and self._unit_scale_sdf_rescaled_host.numpy()[0]:
            raise RuntimeError("Rescaled a unit-scale texture SDF shape; set dynamic_shape_scale=True (slower).")

        # Compute shape AABBs, zero counters, bump generation.
        # Fuses contacts.clear() + broad_phase_pair_count.zero_() + AABB update.
        recovery_contacts = self._prepare_mesh_recovery(contacts)
        recovery = recovery_contacts or self._empty_mesh_recovery
        wp.launch(
            kernel=self._compute_shape_aabbs,
            dim=model.shape_count if self._updated_shapes is None else self._updated_shapes.shape[0],
            inputs=[
                state.body_q,
                model.shape_transform,
                model.shape_body,
                model.shape_type,
                model.shape_scale,
                model._shape_interior_point,
                model.shape_collision_radius,
                model.shape_source_ptr,
                model.shape_margin,
                shape_gap,
                model.shape_collision_aabb_lower,
                model.shape_collision_aabb_upper,
                model.shape_flags,
                self._shape_variant_row,
                contacts.contact_counters,
                contacts.contact_generation,
                self.broad_phase_pair_count,
                contacts.contact_counters.shape[0],
                recovery,
                self._updated_shapes,
            ],
            outputs=[
                self.narrow_phase.shape_aabb_lower,
                self.narrow_phase.shape_aabb_upper,
                self.geom_data,
                self.geom_transform,
                self._geom_interior_point,
                getattr(self.narrow_phase, "_counter_array", None),
            ],
            device=self.device,
            record_tape=False,
        )

        if speculative_active:
            wp.launch(
                kernel=compute_shape_velocities,
                dim=model.shape_count,
                inputs=[
                    state.body_q,
                    state.body_qd,
                    model.body_com,
                    model.shape_body,
                    model.shape_transform,
                    model.shape_collision_aabb_lower,
                    model.shape_collision_aabb_upper,
                    model.shape_collision_radius,
                    shape_gap,
                    collision_update_dt,
                    max_speculative_extension,
                ],
                outputs=[
                    self._shape_linear_velocity,
                    self._shape_angular_velocity,
                    self._shape_search_gap,
                    self._shape_displacement,
                    self.narrow_phase.shape_aabb_lower,
                    self.narrow_phase.shape_aabb_upper,
                ],
                device=self.device,
                record_tape=False,
            )

        # Run broad phase (AABBs are already expanded by effective gaps, so pass None)
        broad_phase_kwargs = {"shape_displacement": self._shape_displacement} if speculative_active else {}
        if isinstance(self.broad_phase, BroadPhaseAllPairs | BroadPhaseSAP | _BroadPhaseImplicitTree):
            groups = model.shape_collision_group
            if body_active is not None:
                # Generated broad phases already exclude group zero. Preserve the model
                # groups for unmasked calls and pipelines sharing this model.
                wp.launch(
                    _mask_collision_groups,
                    dim=model.shape_count,
                    inputs=[model.shape_body, groups, body_active],
                    outputs=[self._masked_collision_groups],
                    device=self.device,
                    record_tape=False,
                )
                groups = self._masked_collision_groups
            world_args = () if isinstance(self.broad_phase, _BroadPhaseImplicitTree) else (model.shape_world,)
            if speculative_active and isinstance(self.broad_phase, BroadPhaseSAP):
                broad_phase_kwargs["sort_axis_displacement_limit"] = max_speculative_extension
            self.broad_phase.launch(
                self.narrow_phase.shape_aabb_lower,
                self.narrow_phase.shape_aabb_upper,
                None,  # AABBs are pre-expanded, no additional margin needed
                groups,
                *world_args,
                model.shape_count,
                self.broad_phase_shape_pairs,
                self.broad_phase_pair_count,
                shape_body=model.shape_body,
                body_flags=model.body_flags,
                include_static_kinematic_pairs=self.include_static_kinematic_pairs,
                device=self.device,
                filter_pairs=self.shape_pairs_excluded,
                num_filter_pairs=self.shape_pairs_excluded_count,
                skip_count_zero=True,  # Already zeroed by compute_shape_aabbs
                **broad_phase_kwargs,
            )
        else:  # BroadPhaseExplicit
            if body_active is not None:
                broad_phase_kwargs["body_active"] = body_active
            self.broad_phase.launch(
                self.narrow_phase.shape_aabb_lower,
                self.narrow_phase.shape_aabb_upper,
                None,  # AABBs are pre-expanded, no additional margin needed
                self.shape_pairs_filtered,
                len(self.shape_pairs_filtered),
                self.broad_phase_shape_pairs,
                self.broad_phase_pair_count,
                shape_body=model.shape_body,
                body_flags=model.body_flags,
                include_static_kinematic_pairs=self.include_static_kinematic_pairs,
                device=self.device,
                skip_count_zero=True,  # Already zeroed by compute_shape_aabbs
                **broad_phase_kwargs,
            )

        # Create ContactWriterData struct for custom contact writing
        writer_data = ContactWriterData()
        writer_data.contact_max = contacts.rigid_contact_max
        writer_data.shape_index_bits = self._contact_sort_key_shape_index_bits
        writer_data.sub_key_bits = self._contact_sort_sub_key_bits
        writer_data.body_q = state.body_q
        writer_data.shape_body = model.shape_body
        writer_data.shape_gap = shape_gap
        writer_data.contact_count = contacts.rigid_contact_count
        writer_data.out_shape0 = contacts.rigid_contact_shape0
        writer_data.out_shape1 = contacts.rigid_contact_shape1
        writer_data.out_point0 = contacts.rigid_contact_point0
        writer_data.out_point1 = contacts.rigid_contact_point1
        writer_data.out_offset0 = contacts.rigid_contact_offset0
        writer_data.out_offset1 = contacts.rigid_contact_offset1
        writer_data.out_normal = contacts.rigid_contact_normal
        writer_data.out_margin0 = contacts.rigid_contact_margin0
        writer_data.out_margin1 = contacts.rigid_contact_margin1
        writer_data.out_tids = contacts.rigid_contact_tids

        writer_data.out_stiffness = contacts.rigid_contact_stiffness
        writer_data.out_damping = contacts.rigid_contact_damping
        writer_data.out_friction = contacts.rigid_contact_friction
        if self.deterministic and contacts.rigid_contact_max != self._sort_key_array.shape[0]:
            raise ValueError(
                f"Contacts buffer capacity ({contacts.rigid_contact_max}) does not match the "
                f"deterministic sort buffer size ({self._sort_key_array.shape[0]}). "
                f"The sorter operates over fixed-capacity buffers for CUDA graph capture "
                f"compatibility, so the sizes must match exactly. Use CollisionPipeline.contacts() "
                f"or pass matching rigid_contact_max."
            )
        writer_data.out_sort_key = self._sort_key_array
        writer_data.shape_transform = self.geom_transform
        writer_data.shape_linear_velocity = self._shape_linear_velocity
        writer_data.shape_angular_velocity = self._shape_angular_velocity
        writer_data.collision_update_dt = collision_update_dt
        writer_data.max_speculative_extension = max_speculative_extension
        # Run narrow phase with custom contact writer (writes directly to Contacts format)
        launch_narrow_phase = self.narrow_phase.launch_custom_write
        narrow_phase_extension_kwargs = {}
        if type(self.narrow_phase).launch_custom_write is NarrowPhase.launch_custom_write:
            if model.shape_count:
                launch_narrow_phase = self.narrow_phase._launch_with_prepared_counters
            if recovery_contacts is not None:
                launch_narrow_phase = self.narrow_phase._launch_custom_write
                narrow_phase_extension_kwargs.update(
                    _mesh_recovery=recovery_contacts,
                    shape_body=model.shape_body,
                    body_q=state.body_q,
                )
            metadata, neighbors = self._explicit_mesh_support or (
                model._shape_support_data,
                model._convex_support_neighbors,
            )
            narrow_phase_extension_kwargs.update(
                mesh_edge_centers=model._mesh_edge_centers,
                mesh_edge_halves=model._mesh_edge_halves,
                shape_support_data=metadata,
                support_lut=model._convex_support_lut,
                support_vertex_offsets=model._convex_support_vertex_offsets,
                support_neighbors=neighbors,
                hydroelastic_shape_sdf_data_prepared=self._hydro_shape_sdf_data_prepared,
            )
        if self._speculative_enabled:
            narrow_phase_extension_kwargs.update(
                shape_base_gap=shape_gap,
                shape_linear_velocity=self._shape_linear_velocity,
                shape_angular_velocity=self._shape_angular_velocity,
                collision_update_dt=collision_update_dt,
                max_speculative_extension=max_speculative_extension,
            )
        if self._reduces_body_pairs:
            narrow_phase_extension_kwargs.update(body_q=state.body_q, shape_body=model.shape_body)
        launch_narrow_phase(
            candidate_pair=self.broad_phase_shape_pairs,
            candidate_pair_count=self.broad_phase_pair_count,
            shape_types=model.shape_type,
            shape_data=self.geom_data,
            shape_transform=self.geom_transform,
            shape_source=model.shape_source_ptr,
            shape_mesh_properties=model._shape_mesh_properties,
            mesh_boundary_flags=model._mesh_boundary_flags,
            shape_mesh_boundary_start=model._shape_mesh_boundary_start,
            shape_sdf_index=model._shape_sdf_index,
            texture_sdf_data=model._texture_sdf_data,
            shape_gap=search_gap,
            shape_collision_radius=model.shape_collision_radius,
            shape_flags=model.shape_flags,
            shape_collision_aabb_lower=model.shape_collision_aabb_lower,
            shape_collision_aabb_upper=model.shape_collision_aabb_upper,
            shape_voxel_resolution=self.narrow_phase.shape_voxel_resolution,
            shape_interior_point=self._geom_interior_point if model._shape_interior_point is not None else None,
            shape_heightfield_index=model.shape_heightfield_index,
            heightfield_data=model.heightfield_data,
            heightfield_elevations=model.heightfield_elevations,
            mesh_edge_indices=model._mesh_edge_indices,
            shape_edge_range=model._shape_edge_range,
            writer_data=writer_data,
            device=self.device,
            **narrow_phase_extension_kwargs,
        )
        if check_unit_scale_sdf:
            wp.copy(self._unit_scale_sdf_rescaled_host, self._unit_scale_sdf_rescaled)

        # The reducers' counters are reused by the next pass, so latch losses on this contact stream.
        for reducer in (self.narrow_phase.global_contact_reducer, self.narrow_phase.group_contact_reducer):
            if reducer is not None:
                wp.launch(
                    _record_reduction_overflow,
                    dim=1,
                    inputs=[reducer.ht_insert_failures, reducer.buffer_overflows, contacts._reduction_overflow],
                    device=self.device,
                    record_tape=False,
                )
        self._record_buffer_usage(contacts)
        if self.narrow_phase.group_contact_reducer is not None:
            wp.launch(
                _record_body_pair_fallback,
                dim=1,
                inputs=[self.narrow_phase.group_contact_reducer.group_fallback, contacts._body_pair_reduction_fallback],
                device=self.device,
                record_tape=False,
            )

        if self._contact_matcher is not None and contacts.rigid_contact_match_index is None:
            raise ValueError(
                "CollisionPipeline has contact_matching enabled but the "
                "Contacts buffer was created without contact_matching. "
                "Use pipeline.contacts() to create a compatible buffer."
            )

        if self.deterministic and self._contact_sorter is not None:
            self._contact_sorter.sort_full(
                self._sort_key_array,
                contacts.rigid_contact_count,
                shape0=contacts.rigid_contact_shape0,
                shape1=contacts.rigid_contact_shape1,
                point0=contacts.rigid_contact_point0,
                point1=contacts.rigid_contact_point1,
                offset0=contacts.rigid_contact_offset0,
                offset1=contacts.rigid_contact_offset1,
                normal=contacts.rigid_contact_normal,
                margin0=contacts.rigid_contact_margin0,
                margin1=contacts.rigid_contact_margin1,
                tids=contacts.rigid_contact_tids,
                stiffness=contacts.rigid_contact_stiffness,
                damping=contacts.rigid_contact_damping,
                friction=contacts.rigid_contact_friction,
                device=self.device,
            )

        # Match the sorted stream against the previous frame: entry i belongs to
        # final row i, and its value is a row of the previous sorted stream.
        if self._contact_matcher is not None:
            self._contact_matcher.match(
                sort_keys=self._contact_sorter.sorted_keys_view,
                contact_count=contacts.rigid_contact_count,
                point0=contacts.rigid_contact_point0,
                point1=contacts.rigid_contact_point1,
                shape0=contacts.rigid_contact_shape0,
                shape1=contacts.rigid_contact_shape1,
                normal=contacts.rigid_contact_normal,
                body_q=state.body_q,
                shape_body=model.shape_body,
                match_index_out=contacts.rigid_contact_match_index,
                buffer_id=self._contact_matcher.buffer_id(contacts),
                match_generation_out=contacts.rigid_contact_match_generation,
                device=self.device,
            )
        elif contacts.rigid_contact_match_index is not None:
            # A buffer allocated for matching may be reused by a pipeline that
            # does not match; do not leave a previous producer's indices behind.
            contacts.rigid_contact_match_index.fill_(-1)
            contacts.rigid_contact_match_generation.fill_(GENERATION_SENTINEL)

        # Sticky mode: overwrite matched rows with the saved previous-frame
        # contact geometry.  Must run after matching (so match_index points at
        # the sorted prev-frame layout *and* we target the final sorted rows)
        # and before save_sorted_state (we save the record we actually used
        # this frame, carrying the sticky history forward).
        if self._matching_sticky:
            self._contact_matcher.replay_matched(
                contact_count=contacts.rigid_contact_count,
                match_index=contacts.rigid_contact_match_index,
                point0=contacts.rigid_contact_point0,
                point1=contacts.rigid_contact_point1,
                offset0=contacts.rigid_contact_offset0,
                offset1=contacts.rigid_contact_offset1,
                normal=contacts.rigid_contact_normal,
                shape0=contacts.rigid_contact_shape0,
                shape1=contacts.rigid_contact_shape1,
                margin0=contacts.rigid_contact_margin0,
                margin1=contacts.rigid_contact_margin1,
                body_q=state.body_q,
                shape_body=writer_data.shape_body,
                recovery=recovery,
                device=self.device,
            )

        if self._rigid_contact_surface_velocity and contacts.rigid_contact_max > 0:
            if (
                contacts.rigid_contact_surface_velocity is None
                or len(contacts.rigid_contact_surface_velocity) < contacts.rigid_contact_max
            ):
                raise ValueError(
                    "contacts must allocate rigid surface velocities for this model; use CollisionPipeline.contacts()"
                )
            wp.launch(
                kernel=eval_rigid_contact_surface_velocities,
                dim=contacts.rigid_contact_max,
                inputs=[
                    contacts.rigid_contact_count,
                    contacts.rigid_contact_shape0,
                    contacts.rigid_contact_shape1,
                    contacts.rigid_contact_point0,
                    contacts.rigid_contact_point1,
                    state.body_q,
                    model.shape_body,
                    model.shape_scale,
                    self.geom_transform,
                    model.shape_source_ptr,
                    model._shape_mesh_properties,
                ],
                outputs=[contacts.rigid_contact_surface_velocity],
                device=self.device,
                record_tape=False,
            )

        # Build the contact report before saving state, because save
        # overwrites _prev_count and the report needs the old value.
        if self._contact_matcher is not None:
            if self._contact_matcher.has_report:
                if contacts.rigid_contact_new_indices is None:
                    raise ValueError(
                        "CollisionPipeline has contact_report enabled but the Contacts "
                        "buffer was created without contact_report=True. "
                        "Use pipeline.contacts() to create a compatible buffer."
                    )
                self._contact_matcher.build_report(
                    contacts.rigid_contact_match_index,
                    contacts.rigid_contact_count,
                    contacts.rigid_contact_new_indices,
                    contacts.rigid_contact_new_count,
                    contacts.rigid_contact_broken_indices,
                    contacts.rigid_contact_broken_count,
                    device=self.device,
                )
            sticky_offsets: dict[str, wp.array] = (
                {
                    "sorted_offset0": contacts.rigid_contact_offset0,
                    "sorted_offset1": contacts.rigid_contact_offset1,
                }
                if self._matching_sticky
                else {}
            )
            self._contact_matcher.save_sorted_state(
                sorted_keys=self._contact_sorter.sorted_keys_view,
                contact_count=contacts.rigid_contact_count,
                sorted_point0=contacts.rigid_contact_point0,
                sorted_point1=contacts.rigid_contact_point1,
                sorted_shape0=contacts.rigid_contact_shape0,
                sorted_shape1=contacts.rigid_contact_shape1,
                sorted_normal=contacts.rigid_contact_normal,
                body_q=state.body_q,
                shape_body=model.shape_body,
                buffer_id=self._contact_matcher.buffer_id(contacts),
                contact_generation=contacts.contact_generation,
                recovery=recovery,
                device=self.device,
                **sticky_offsets,
            )

        stage = self._prepare_soft_contact_ordering(contacts)
        soft_contacts = contacts
        if stage is not None:
            stage.soft_contact_count.zero_()
            stage.soft_contact_tids.fill_(-1)
            stage._soft_heightfield_work = getattr(contacts, "_soft_heightfield_work", None)
            soft_contacts = stage

        # Generate soft contacts for particles and shapes
        if state.particle_q and self.soft_contact_max > 0 and self.soft_contact_pair_count > 0:
            wp.launch(
                kernel=create_soft_contacts,
                dim=self.soft_contact_pair_count,
                inputs=[
                    self.soft_rigid_contact_pairs,
                    state.particle_q,
                    model.particle_radius,
                    model.particle_flags,
                    model.particle_world,
                    state.body_q,
                    model.shape_transform,
                    model.shape_body,
                    model.shape_type,
                    model.shape_scale,
                    model.shape_source_ptr,
                    model._shape_mesh_properties,
                    model.shape_world,
                    # Persistent bounds may be overwritten before tape backward replays this call.
                    None if self.requires_grad else self.narrow_phase.shape_aabb_lower,
                    None if self.requires_grad else self.narrow_phase.shape_aabb_upper,
                    model.shape_gap,
                    soft_contact_gap,
                    model.shape_margin,
                    soft_contacts.soft_contact_max,
                    model.shape_flags,
                    model.shape_heightfield_index,
                    model.heightfield_data,
                    model.heightfield_elevations,
                    self.enable_rigid_soft_full_surface_contact,
                ],
                outputs=[
                    soft_contacts.soft_contact_count,
                    soft_contacts.soft_contact_particle,
                    soft_contacts.soft_contact_indices,
                    soft_contacts.soft_contact_barycentric,
                    soft_contacts.soft_contact_shape,
                    soft_contacts.soft_contact_body_pos,
                    soft_contacts.soft_contact_body_vel,
                    soft_contacts.soft_contact_normal,
                    soft_contacts.soft_contact_tids,
                ],
                device=self.device,
            )

        # Full-surface EDGE/FACE passes (opt-in, set at construction): add the soft edge/face contacts
        # the per-particle path cannot detect. Run after the particle launch on the same stream, so
        # edge/face records append after the active particle-contact prefix.
        # The flag is fixed at construction because soft_contact_max headroom is sized there.
        if self.enable_rigid_soft_full_surface_contact and state.particle_q:
            # Meshes on the SDF path get their vertex contacts from the same volume SDF as their
            # edge and face contacts. Their replay slots follow every other fixed-size pass.
            launch_soft_vertex_sdf_contacts(
                model=model,
                state=state,
                contacts=soft_contacts,
                margin=soft_contact_gap,
                device=self.device,
                vertex_pairs=self._soft_sdf_vertex_pairs,
                tid_base=self.soft_contact_pair_count
                + len(self.soft_edge_rigid_pairs)
                + len(self.soft_face_rigid_pairs)
                + len(self._soft_heightfield_face_pairs),
                shape_aabb_lower=None if self.requires_grad else self.narrow_phase.shape_aabb_lower,
                shape_aabb_upper=None if self.requires_grad else self.narrow_phase.shape_aabb_upper,
            )
            launch_soft_ef_contacts(
                model=model,
                state=state,
                contacts=soft_contacts,
                margin=soft_contact_gap,
                device=self.device,
                edge_pairs=self.soft_edge_rigid_pairs,
                face_pairs=self.soft_face_rigid_pairs,
                sdf_fallback_tids=self._soft_sdf_fallback_tids,
                sdf_fallback_count=self._soft_sdf_fallback_count,
                n_particle_pairs=self.soft_contact_pair_count,
                edge_sdf_geo_types=self._soft_edge_sdf_geo_types,
                face_sdf_geo_types=self._soft_face_sdf_geo_types,
                # The AABB cull reads a persistent buffer rewritten every collide(); a tape
                # backward replay would see the LAST step's bounds, changing which contact
                # kernels early-return versus the forward pass. The cull is a pure optimization,
                # so differentiable pipelines skip it (empty arrays disable the test in-kernel).
                shape_aabb_lower=None if self.requires_grad else self.narrow_phase.shape_aabb_lower,
                shape_aabb_upper=None if self.requires_grad else self.narrow_phase.shape_aabb_upper,
                has_volume_sdf_shapes=len(self._soft_sdf_mesh_shapes) > 0,
            )
            launch_soft_heightfield_contacts(
                model=model,
                state=state,
                contacts=soft_contacts,
                margin=soft_contact_gap,
                device=self.device,
                face_pairs=self._soft_heightfield_face_pairs,
                tid_base=self.soft_contact_pair_count
                + len(self.soft_edge_rigid_pairs)
                + len(self.soft_face_rigid_pairs),
            )

        if stage is not None:
            _order_soft_contacts(stage, contacts)

        if self._soft_mesh_contact_data is not None and state.particle_q:
            # Run the variable-output mesh pass last so its saturated overflow
            # sentinel cannot be incremented by a subsequent contact producer.
            launch_soft_mesh_contacts(
                model=model,
                state=state,
                contacts=contacts,
                gap=soft_contact_gap,
                data=self._soft_mesh_contact_data,
                sorter=self._soft_mesh_sorter,
            )

        # Preserve the previous provenance if validation or collision setup fails.
        contacts._contact_matching_mode = self.contact_matching

        # Soft (cloth) self-contact detection (opt-in per call; results land in
        # contacts.soft_self_contact_data).
        if soft_self_contact:
            self._detect_soft_self_contact(state.particle_q, contacts)

        self._poll_buffer_usage()
