# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""
Provides a specialization of Newton's unified collision-detection pipeline for Kamino.

This module provides interfaces and data-conversion specializations for Kamino that wraps
the broad-phase and narrow-phase of Newton's CollisionPipelineUnified, writing generated
contacts data directly into Kamino's respective format.
"""

from typing import Literal

import numpy as np
import warp as wp

# Newton imports
from .....geometry.broad_phase_nxn import BroadPhaseAllPairs, BroadPhaseExplicit
from .....geometry.broad_phase_sap import BroadPhaseSAP
from .....geometry.collision_core import compute_tight_aabb_from_support
from .....geometry.contact_data import ContactData
from .....geometry.narrow_phase import NarrowPhase
from .....geometry.sdf_texture import TextureSDFData
from .....geometry.support_function import GenericShapeData, SupportMapDataProvider, pack_mesh_ptr
from .....geometry.types import GeoType

# Kamino imports
from ..core.data import DataKamino
from ..core.materials import (
    DEFAULT_FRICTION,
    DEFAULT_RESTITUTION,
    MaterialMixMode,
    get_material_pair_properties,
)
from ..core.model import ModelKamino
from ..geometry.contacts import (
    DEFAULT_GEOM_PAIR_CONTACT_GAP,
    DEFAULT_GEOM_PAIR_MAX_CONTACTS,
    DEFAULT_TRIANGLE_MAX_PAIRS,
    ContactsKamino,
    make_contact_frame_znorm,
    reserve_contact_capacity,
)
from ..geometry.keying import build_pair_key2

###
# Module configs
###

wp.set_module_options({"enable_backward": False, "default_grid_stride": False})


###
# Types
###


@wp.struct
class ContactWriterDataKamino:
    """Contact writer data for writing contacts directly in Kamino format."""

    # Contact limits
    model_max_contacts: wp.int32
    world_max_contacts: wp.array[wp.int32]

    # Geometry information arrays
    geom_wid: wp.array[wp.int32]  # World ID for each geometry
    geom_bid: wp.array[wp.int32]  # Body ID for each geometry
    geom_mid: wp.array[wp.int32]  # Material ID for each geometry
    geom_gap: wp.array[wp.float32]  # Detection gap for each geometry [m]
    geom_margin: wp.array[wp.float32]  # Shape margin for each geometry [m]
    geom_torsional_friction: wp.array[wp.float32]
    geom_rolling_friction: wp.array[wp.float32]

    # Body immovability flags for two-immovable-endpoint culling
    body_is_immovable: wp.array[wp.int32]

    # Material properties (indexed by material pair)
    material_restitution: wp.array[wp.float32]
    material_static_friction: wp.array[wp.float32]
    material_dynamic_friction: wp.array[wp.float32]
    material_pair_restitution: wp.array[wp.float32]
    material_pair_static_friction: wp.array[wp.float32]
    material_pair_dynamic_friction: wp.array[wp.float32]
    friction_mix_mode: wp.int32  # MaterialMixMode for friction
    restitution_mix_mode: wp.int32  # MaterialMixMode for restitution

    # Contact limit and active count (Newton interface)
    contact_max: wp.int32
    contact_count: wp.array[wp.int32]
    dropped_contact_count: wp.array[wp.int32]
    contact_overflow_warning_emitted: wp.array[wp.int32]

    # Output arrays (Kamino Contacts format)
    contacts_model_num_active: wp.array[wp.int32]
    contacts_world_num_active: wp.array[wp.int32]
    contact_wid: wp.array[wp.int32]
    contact_cid: wp.array[wp.int32]
    contact_gid_AB: wp.array[wp.vec2i]
    contact_bid_AB: wp.array[wp.vec2i]
    contact_position_A: wp.array[wp.vec3f]
    contact_position_B: wp.array[wp.vec3f]
    contact_gapfunc: wp.array[wp.vec4f]
    contact_frame: wp.array[wp.quatf]
    contact_material: wp.array[wp.vec2f]
    contact_angular_friction: wp.array[wp.vec2f]
    contact_margins: wp.array[wp.vec2f]
    contact_key: wp.array[wp.uint64]


###
# Functions
###


@wp.func
def _write_contact_unified_kamino(
    contact_data: ContactData,
    writer_data: ContactWriterDataKamino,
    output_index: int,
):
    """
    Write a contact to Kamino-compatible output arrays.

    This function is used as a custom contact writer for NarrowPhase.launch_custom_write().
    It converts ContactData from the narrow phase directly to Kamino's contact format,
    using the same distance computation as Newton core's ``write_contact``.

    Args:
        contact_data: ContactData struct from narrow phase containing contact information.
        writer_data: ContactWriterDataKamino struct containing output arrays.
        output_index: If < 0, apply gap-based filtering before writing.
            If >= 0, skip filtering (narrowphase already validated the contact).
            In both cases the model-level index is allocated from
            :attr:`ContactWriterDataKamino.contacts_model_num_active`.
    """
    contact_normal_a_to_b = wp.normalize(contact_data.contact_normal_a_to_b)

    # After narrow-phase post-processing (collision_core.py), contact_distance
    # is always the surface-to-surface signed distance regardless of kernel
    # (primitive or GJK), and contact_point_center is the midpoint between
    # the surface contact points on each shape.
    half_d = 0.5 * contact_data.contact_distance
    a_contact_world = contact_data.contact_point_center - contact_normal_a_to_b * half_d
    b_contact_world = contact_data.contact_point_center + contact_normal_a_to_b * half_d

    # Margin-shifted signed distance (negative = penetrating beyond margin)
    distance = contact_data.contact_distance - (contact_data.margin_a + contact_data.margin_b)

    # Ensure unassigned/unchecked contacts are filtered out by the gap check
    if output_index < 0:
        if distance > contact_data.gap_sum:
            return

    # Determine world ID — global shapes (wid=-1) can collide with any world,
    # so fall back to the other shape's world when one is global.
    wid_a = writer_data.geom_wid[contact_data.shape_a]
    wid_b = writer_data.geom_wid[contact_data.shape_b]
    wid = wid_a
    if wid_a < 0:
        wid = wid_b
    world_max_contacts = writer_data.world_max_contacts[wid]

    # Skip contacts between two bodies Kamino treats as immovable: the Delassus
    # row would be structurally singular and never affect motion. The bid < 0
    # (world) case is kept so the other endpoint is exercised against an
    # infinite-mass anchor.
    bid_a_cull = writer_data.geom_bid[contact_data.shape_a]
    bid_b_cull = writer_data.geom_bid[contact_data.shape_b]
    if bid_a_cull >= 0 and bid_b_cull >= 0:
        if writer_data.body_is_immovable[bid_a_cull] != 0 and writer_data.body_is_immovable[bid_b_cull] != 0:
            return

    reservation = reserve_contact_capacity(
        writer_data.model_max_contacts,
        world_max_contacts,
        wid,
        1,
        writer_data.contacts_model_num_active,
        writer_data.contacts_world_num_active,
        writer_data.contact_overflow_warning_emitted,
    )
    if reservation[0] == 0:
        wp.atomic_add(writer_data.dropped_contact_count, 0, 1)
        return
    wcid = reservation[1]
    mcid = reservation[2]

    # Retrieve the geom/body/material indices
    gid_a = contact_data.shape_a
    gid_b = contact_data.shape_b
    margin_a = contact_data.margin_a
    margin_b = contact_data.margin_b
    bid_a = writer_data.geom_bid[contact_data.shape_a]
    bid_b = writer_data.geom_bid[contact_data.shape_b]
    mid_a = writer_data.geom_mid[contact_data.shape_a]
    mid_b = writer_data.geom_mid[contact_data.shape_b]

    # Ensure the static body is always body A so that the normal
    # always points from A to B and bid_B is non-negative
    if bid_b < 0:
        gid_AB = wp.vec2i(gid_b, gid_a)
        bid_AB = wp.vec2i(bid_b, bid_a)
        normal = -contact_normal_a_to_b
        pos_A = b_contact_world
        pos_B = a_contact_world
        margins = wp.vec2f(margin_b, margin_a)
    else:
        gid_AB = wp.vec2i(gid_a, gid_b)
        bid_AB = wp.vec2i(bid_a, bid_b)
        normal = contact_normal_a_to_b
        pos_A = a_contact_world
        pos_B = b_contact_world
        margins = wp.vec2f(margin_a, margin_b)

    # Retrieve the material properties for the geom pair
    restitution_ab, _, mu_ab = get_material_pair_properties(
        mid_a,
        mid_b,
        writer_data.friction_mix_mode,
        writer_data.restitution_mix_mode,
        writer_data.material_restitution,
        writer_data.material_static_friction,
        writer_data.material_dynamic_friction,
        writer_data.material_pair_restitution,
        writer_data.material_pair_static_friction,
        writer_data.material_pair_dynamic_friction,
    )
    material = wp.vec2f(mu_ab, restitution_ab)

    # Generate the gap-function (normal.x, normal.y, normal.z, distance),
    # contact frame (z-norm aligned with contact normal)
    gapfunc = wp.vec4f(normal[0], normal[1], normal[2], distance)
    q_frame = wp.quat_from_matrix(make_contact_frame_znorm(normal))
    key = build_pair_key2(wp.uint32(gid_AB[0]), wp.uint32(gid_AB[1]))

    # Store contact data in Kamino format
    writer_data.contact_wid[mcid] = wid
    writer_data.contact_cid[mcid] = wcid
    writer_data.contact_gid_AB[mcid] = gid_AB
    writer_data.contact_bid_AB[mcid] = bid_AB
    writer_data.contact_position_A[mcid] = pos_A
    writer_data.contact_position_B[mcid] = pos_B
    writer_data.contact_gapfunc[mcid] = gapfunc
    writer_data.contact_frame[mcid] = q_frame
    writer_data.contact_material[mcid] = material
    writer_data.contact_angular_friction[mcid] = wp.vec2f(
        0.5 * (writer_data.geom_torsional_friction[gid_a] + writer_data.geom_torsional_friction[gid_b]),
        0.5 * (writer_data.geom_rolling_friction[gid_a] + writer_data.geom_rolling_friction[gid_b]),
    )
    writer_data.contact_margins[mcid] = margins
    writer_data.contact_key[mcid] = key


###
# Kernels
###


@wp.func
def _compute_collision_radius(geo_type: wp.int32, scale: wp.vec3f) -> wp.float32:
    """Compute the bounding-sphere radius for broadphase AABB fallback.

    Mirrors :func:`newton._src.geometry.utils.compute_shape_radius` for the
    primitive shape types that Kamino currently supports.
    """
    radius = wp.float32(10.0)
    if geo_type == GeoType.SPHERE:
        radius = scale[0]
    elif geo_type == GeoType.BOX:
        radius = wp.length(scale)
    elif geo_type == GeoType.CAPSULE or geo_type == GeoType.CYLINDER or geo_type == GeoType.CONE:
        radius = scale[0] + scale[1]
    elif geo_type == GeoType.ELLIPSOID:
        radius = wp.max(wp.max(scale[0], scale[1]), scale[2])
    elif geo_type == GeoType.PLANE:
        if scale[0] > 0.0 and scale[1] > 0.0:
            radius = wp.length(scale) * 0.5
        else:
            radius = wp.float32(1.0e6)
    elif geo_type == GeoType.MESH or geo_type == GeoType.CONVEX_MESH or geo_type == GeoType.HFIELD:
        # Large bounding sphere; the AABB kernel computes a tighter bound from mesh data
        radius = wp.float32(1.0e6)
    return radius


@wp.kernel
def _convert_geom_data_kamino_to_newton(
    # Inputs:
    default_gap: wp.float32,
    geom_type: wp.array[wp.int32],
    geom_params: wp.array[wp.vec3f],
    geom_margin: wp.array[wp.float32],
    # Outputs:
    geom_gap: wp.array[wp.float32],
    geom_data: wp.array[wp.vec4f],
    shape_collision_radius: wp.array[wp.float32],
):
    """
    Converts Kamino geometry data to Newton-compatible format.

    Converts geometry params to Newton scale, stores the per-geometry surface
    margin offset in ``geom_data.w``, applies a default floor to the
    per-geometry detection gap, and computes the bounding-sphere radius used
    for AABB fallback (planes, meshes, heightfields).
    """
    # Retrieve the geometry index from the thread grid
    gid = wp.tid()

    # Retrieve the geom-specific data
    type = geom_type[gid]
    scale = geom_params[gid]
    margin = geom_margin[gid]
    gap = geom_gap[gid]

    # Store converted geometry data
    # NOTE: the per-geom margin is overridden because
    # the unified pipeline needs it during narrow-phase
    geom_data[gid] = wp.vec4f(scale[0], scale[1], scale[2], margin)
    geom_gap[gid] = wp.max(default_gap, gap)
    shape_collision_radius[gid] = _compute_collision_radius(type, scale)


@wp.kernel
def _update_geom_poses_and_compute_aabbs(
    # Inputs:
    geom_type: wp.array[wp.int32],
    geom_bid: wp.array[wp.int32],
    geom_ptr: wp.array[wp.uint64],
    geom_offset: wp.array[wp.transformf],
    geom_margin: wp.array[wp.float32],
    geom_gap: wp.array[wp.float32],
    geom_data: wp.array[wp.vec4f],
    geom_collision_radius: wp.array[wp.float32],
    body_pose: wp.array[wp.transformf],
    # Outputs:
    geom_pose: wp.array[wp.transformf],
    shape_aabb_lower: wp.array[wp.vec3f],
    shape_aabb_upper: wp.array[wp.vec3f],
):
    """
    Updates the pose of each Kamino geometry in world coordinates and computes its AABB.

    AABBs are enlarged by the per-shape ``margin + gap`` to ensure the broadphase
    catches all contacts within the detection threshold.
    """
    gid = wp.tid()

    geo_type = geom_type[gid]
    geo_data = geom_data[gid]
    bid = geom_bid[gid]
    margin = geom_margin[gid]
    gap = geom_gap[gid]
    X_bg = geom_offset[gid]

    X_b = wp.transform_identity(dtype=wp.float32)
    if bid > -1:
        X_b = body_pose[bid]

    X_g = wp.transform_multiply(X_b, X_bg)

    r_g = wp.transform_get_translation(X_g)
    q_g = wp.transform_get_rotation(X_g)

    # Format is (wp.vec3f scale, wp.float32 margin_offset)
    scale = wp.vec3f(geo_data[0], geo_data[1], geo_data[2])

    # Enlarge AABB by margin + gap per shape (matching Newton core convention)
    expansion = margin + gap
    margin_vec = wp.vec3(expansion, expansion, expansion)

    # Check if this is an infinite plane or mesh - use bounding sphere fallback
    is_infinite_plane = (geo_type == GeoType.PLANE) and (scale[0] == 0.0 and scale[1] == 0.0)
    is_mesh = geo_type == GeoType.MESH
    is_hfield = geo_type == GeoType.HFIELD

    # Compute the geometry AABB in world coordinates
    aabb_lower = wp.vec3(0.0)
    aabb_upper = wp.vec3(0.0)
    if is_infinite_plane or is_mesh or is_hfield:
        # Use conservative bounding sphere approach
        radius = geom_collision_radius[gid]
        half_extents = wp.vec3(radius, radius, radius)
        aabb_lower = r_g - half_extents - margin_vec
        aabb_upper = r_g + half_extents + margin_vec
    else:
        # Use support function to compute tight AABB
        # Create generic shape data
        shape_data = GenericShapeData()
        shape_data.shape_type = geo_type
        shape_data.scale = scale
        shape_data.auxiliary = wp.vec3(0.0, 0.0, 0.0)
        shape_data.center = wp.vec3(0.0, 0.0, 0.0)

        # For CONVEX_MESH, pack the mesh pointer
        if geo_type == GeoType.CONVEX_MESH:
            shape_data.auxiliary = pack_mesh_ptr(geom_ptr[gid])

        # Compute tight AABB using helper function
        data_provider = SupportMapDataProvider()
        aabb_min_world, aabb_max_world = compute_tight_aabb_from_support(shape_data, q_g, r_g, data_provider)
        aabb_lower = aabb_min_world - margin_vec
        aabb_upper = aabb_max_world + margin_vec

    # Store the updated geometry pose in world coordinates and computed AABB
    geom_pose[gid] = X_g
    shape_aabb_lower[gid] = aabb_lower
    shape_aabb_upper[gid] = aabb_upper


###
# Interfaces
###


class CollisionPipelineUnifiedKamino:
    """
    A specialization of the Newton's unified collision detection pipeline for Kamino.

    This pipeline uses the same broad phase algorithms (NXN, SAP, EXPLICIT) and narrow phase
    (NarrowPhase with GJK/MPR) as Newton's CollisionPipelineUnified, but writes contacts
    directly in Kamino's format using a custom contact writer.
    """

    def __init__(
        self,
        model: ModelKamino,
        broadphase: Literal["nxn", "sap", "explicit"] = "explicit",
        max_contacts: int | None = None,
        max_contacts_per_pair: int = DEFAULT_GEOM_PAIR_MAX_CONTACTS,
        max_triangle_pairs: int = DEFAULT_TRIANGLE_MAX_PAIRS,
        default_gap: float = DEFAULT_GEOM_PAIR_CONTACT_GAP,
        default_friction: float = DEFAULT_FRICTION,
        default_restitution: float = DEFAULT_RESTITUTION,
        friction_mix_mode: MaterialMixMode | str = MaterialMixMode.AVERAGE,
        restitution_mix_mode: MaterialMixMode | str = MaterialMixMode.AVERAGE,
    ):
        """
        Initialize an instance of Kamino's wrapper of the unified collision detection pipeline.

        Args:
            model: The Kamino model containing the geometry to perform collision detection on.
            broadphase: Broad-phase back-end to use (NXN, SAP, or EXPLICIT).
            max_contacts: Maximum contacts for the entire model (overrides computed value).
            max_contacts_per_pair: Maximum contacts per colliding geometry pair.
            max_triangle_pairs: Maximum triangle pairs for mesh/mesh and mesh/hfield collisions.
            default_gap: Default detection gap [m] applied as a floor to per-geometry gaps.
            default_friction: Default contact friction coefficient.
            default_restitution: Default impact restitution coefficient.
            friction_mix_mode: How the friction of two materials combines when
                their pair defines no friction of its own.
            restitution_mix_mode: How the restitution of two materials combines when
                their pair defines no restitution of its own.
        """
        # Cache a reference to the Kamino model
        self._model: ModelKamino = model

        # Use the model's device
        self._device: wp.DeviceLike = self._model.device

        # Cache pipeline settings
        self._broadphase: str = broadphase
        self._default_gap: float = default_gap
        self._default_friction: float = default_friction
        self._default_restitution: float = default_restitution
        self._max_contacts_per_pair: int = max_contacts_per_pair
        self._max_triangle_pairs: int = max_triangle_pairs
        self._friction_mix_mode: MaterialMixMode = MaterialMixMode.from_value(friction_mix_mode)
        self._restitution_mix_mode: MaterialMixMode = MaterialMixMode.from_value(restitution_mix_mode)

        # Get geometry count from model
        self._num_geoms: int = self._model.geoms.num_geoms

        # Compute the maximum possible number of geom pairs per world and sum
        # them.  The naive global formula N*(N-1)/2 is O(W^2 * S^2) for W
        # worlds with S shapes each; the per-world sum is O(W * S^2).
        # Global geoms (wid == -1) participate in every regular-world slice.
        # Deviating from `precompute_world_map`, the maximum number of pairs
        # does not consider a dedicated global-only segment for global geoms.
        if self._model.geoms.wid is not None:
            wid_np = self._model.geoms.wid.numpy()
            unique_wids, counts = np.unique(wid_np, return_counts=True)
            global_count = counts[unique_wids == -1][0] if -1 in unique_wids else 0
            per_world_pairs = 0
            for uwid, count in zip(unique_wids, counts, strict=True):
                if uwid >= 0:
                    n = count + global_count
                    per_world_pairs += (n * (n - 1)) // 2
            self._max_shape_pairs: int = int(per_world_pairs)
        else:
            wid_np = None
            self._max_shape_pairs: int = (self._num_geoms * (self._num_geoms - 1)) // 2
        self._max_contacts: int = self._max_shape_pairs * self._max_contacts_per_pair

        # Override max contacts if specified explicitly
        if max_contacts is not None:
            self._max_contacts = max_contacts

        # Build shape pairs for EXPLICIT mode
        self.shape_pairs_filtered: wp.array[wp.vec2i] | None = None
        if broadphase == "explicit":
            self.shape_pairs_filtered = self._model.geoms.collidable_pairs
            self._max_shape_pairs = self._model.geoms.num_collidable_pairs
            if max_contacts is None:
                self._max_contacts = self._model.geoms.model_minimum_contacts

        # Build excluded pairs for NXN/SAP broadphase filtering.
        self._excluded_pairs: wp.array[wp.vec2i] | None = None
        self._num_excluded_pairs: int = 0
        if broadphase in ("nxn", "sap"):
            self._excluded_pairs = self._model.geoms.excluded_pairs
            self._num_excluded_pairs = self._model.geoms.num_excluded_pairs

        # Capture a reference to per-geometry world indices and flags already present in the model
        self.geom_wid: wp.array[wp.int32] = self._model.geoms.wid
        self.shape_flags: wp.array[wp.int32] = self._model.geoms.flags

        # Detect whether the model contains mesh, convex mesh, or heightfield shapes.
        # Keep mesh and heightfield flags separate: heightfield-only scenes should not
        # trigger mesh-only kernel setup (mesh-mesh SDF contacts require CUDA).
        geom_type_np = self._model.geoms.type.numpy()
        _has_meshes = any(int(t) in (GeoType.MESH, GeoType.CONVEX_MESH) for t in geom_type_np)
        _has_heightfields = any(int(t) == GeoType.HFIELD for t in geom_type_np)
        _has_explicit = _has_meshes or _has_heightfields

        # Allocate internal data needed by the pipeline that
        # the Kamino model and data do not yet provide
        with wp.ScopedDevice(self._device):
            if self._model.geoms.torsional_friction is None:
                self._model.geoms.torsional_friction = wp.zeros(self._num_geoms, dtype=wp.float32)
            if self._model.geoms.rolling_friction is None:
                self._model.geoms.rolling_friction = wp.zeros(self._num_geoms, dtype=wp.float32)
            self.geom_data = wp.zeros(self._num_geoms, dtype=wp.vec4f)
            self.geom_collision_group = self._model.geoms.group
            self.collision_radius = wp.zeros(self._num_geoms, dtype=wp.float32)
            self.shape_aabb_lower = wp.zeros(self._num_geoms, dtype=wp.vec3)
            self.shape_aabb_upper = wp.zeros(self._num_geoms, dtype=wp.vec3)
            self.broad_phase_pairs = wp.zeros(self._max_shape_pairs, dtype=wp.vec2i)
            self.broad_phase_pair_count = wp.zeros(1, dtype=wp.int32)
            self.narrow_phase_contact_count = wp.zeros(1, dtype=wp.int32)
            self.dropped_contact_count = wp.zeros(1, dtype=wp.int32)
            self._contact_overflow_warning_emitted = wp.zeros(1, dtype=wp.int32)
            self.shape_sdf_data = wp.empty(shape=(0,), dtype=TextureSDFData)
            self.shape_sdf_index = wp.full_like(self._model.geoms.type, -1)

        # Local bounds also certify penetration depths for primitive pairs.
        self.collision_aabb_lower = self._model.geoms.collision_aabb_lower
        self.collision_aabb_upper = self._model.geoms.collision_aabb_upper

        # Wire mesh / heightfield data from the model when explicit shapes exist;
        # otherwise use empty placeholder arrays that satisfy the narrow-phase interface.
        if _has_explicit:
            self.voxel_resolution = self._model.geoms.voxel_resolution
            self.heightfield_index = self._model.geoms.heightfield_index
            self.heightfield_data = self._model.geoms.heightfield_data
            self.heightfield_elevations = self._model.geoms.heightfield_elevations
        else:
            with wp.ScopedDevice(self._device):
                self.voxel_resolution = wp.empty(shape=(0,), dtype=wp.vec3i)
            self.heightfield_index = None
            self.heightfield_data = None
            self.heightfield_elevations = None

        # Initialize the broad-phase backend depending on the selected mode
        match self._broadphase:
            case "nxn":
                self.nxn_broadphase = BroadPhaseAllPairs(
                    self.geom_wid, shape_flags=self.shape_flags, device=self._device
                )
            case "sap":
                self.sap_broadphase = BroadPhaseSAP(self.geom_wid, shape_flags=self.shape_flags, device=self._device)
            case "explicit":
                self.explicit_broadphase = BroadPhaseExplicit()
                self.explicit_broadphase._warn_large_pair_count(
                    self.shape_pairs_filtered,
                    wid_np,
                    self._model.size.num_worlds,
                )
            case _:
                raise ValueError(f"Unsupported broad phase mode: {self._broadphase}")

        # Initialize narrow-phase backend with the contact writer customized for Kamino
        self.narrow_phase = NarrowPhase(
            max_candidate_pairs=self._max_shape_pairs,
            max_triangle_pairs=self._max_triangle_pairs,
            device=self._device,
            shape_aabb_lower=self.shape_aabb_lower,
            shape_aabb_upper=self.shape_aabb_upper,
            contact_writer_warp_func=_write_contact_unified_kamino,
            has_meshes=_has_meshes,
            has_heightfields=_has_heightfields,
            # Kamino passes no support acceleration data, so skip compiling that path.
            convex_support_acceleration=False,
            # Kamino's contact writer does not emit deterministic sort keys; keep the
            # scheduling-order path regardless of wp.config.deterministic (see #5046).
            deterministic=wp.DeterministicMode.NOT_GUARANTEED,
        )

        # Convert geometry data from Kamino to Newton format
        self._convert_geometry_data()

    ###
    # Properties
    ###

    @property
    def device(self) -> wp.DeviceLike:
        """Returns the Warp device the pipeline operates on."""
        return self._device

    @property
    def model(self) -> ModelKamino:
        """Returns the Kamino model for which the pipeline is configured."""
        return self._model

    ###
    # Operations
    ###

    def collide(self, data: DataKamino, contacts: ContactsKamino):
        """
        Runs the unified collision detection pipeline to generate discrete contacts.

        Args:
            data: The data container holding the time-varying state of the simulation.
            contacts: Output contacts container (will be cleared and populated).
        """
        # Check if contacts is allocated on the same device
        if contacts.device != self._device:
            raise ValueError(
                f"ContactsKamino container device ({contacts.device}) "
                f"does not match the CD pipeline device ({self._device})."
            )

        # Clear contacts
        contacts.clear()

        # Clear internal contact counts
        self.narrow_phase_contact_count.zero_()
        self.dropped_contact_count.zero_()
        self._contact_overflow_warning_emitted.zero_()

        # Update geometry poses from body states and compute respective AABBs
        self._update_geom_data(data)

        # Run broad-phase collision detection to get candidate shape pairs
        self._run_broadphase()

        # Run narrow-phase collision detection to generate contacts
        self._run_narrowphase(data, contacts)

        # The unified pipeline has no per-contact stiffness and damping
        for array in (contacts.stiffness, contacts.damping):
            if array is not None:
                array.zero_()

    ###
    # Internals
    ###

    def _convert_geometry_data(self):
        """
        Converts Kamino geometry data to the Newton format.

        This operation needs to be called only once during initialization.
        """
        wp.launch(
            kernel=_convert_geom_data_kamino_to_newton,
            dim=self._num_geoms,
            inputs=[
                self._default_gap,
                self._model.geoms.type,
                self._model.geoms.params,
                self._model.geoms.margin,
            ],
            outputs=[
                self._model.geoms.gap,
                self.geom_data,
                self.collision_radius,
            ],
            device=self._device,
        )

        # Use Newton's precomputed collision radius when available (gives
        # tighter AABBs for meshes and heightfields than the 1e6 fallback).
        if self._model.geoms.collision_radius is not None:
            self.collision_radius.assign(self._model.geoms.collision_radius)

    def _update_geom_data(self, data: DataKamino):
        """
        Updates geometry poses from corresponding body states and computes respective AABBs.

        Args:
            data: The data container holding the time-varying state of the simulation.
        """
        wp.launch(
            kernel=_update_geom_poses_and_compute_aabbs,
            dim=self._num_geoms,
            inputs=[
                self._model.geoms.type,
                self._model.geoms.bid,
                self._model.geoms.ptr,
                self._model.geoms.offset,
                self._model.geoms.margin,
                self._model.geoms.gap,
                self.geom_data,
                self.collision_radius,
                data.bodies.q_i,
            ],
            outputs=[
                data.geoms.pose,
                self.shape_aabb_lower,
                self.shape_aabb_upper,
            ],
            device=self._device,
        )

    def _run_broadphase(self):
        """
        Runs broad-phase collision detection to generate candidate geom/shape pairs.
        """
        # First clear broad phase counter
        self.broad_phase_pair_count.zero_()

        # Then launch the configured broad-phase collision detection
        match self._broadphase:
            case "nxn":
                self.nxn_broadphase.launch(
                    self.shape_aabb_lower,
                    self.shape_aabb_upper,
                    None,  # AABBs are pre-expanded
                    self.geom_collision_group,
                    self.geom_wid,
                    self._num_geoms,
                    self.broad_phase_pairs,
                    self.broad_phase_pair_count,
                    device=self._device,
                    filter_pairs=self._excluded_pairs,
                    num_filter_pairs=self._num_excluded_pairs,
                    shape_body=self._model.geoms.bid,
                )
            case "sap":
                self.sap_broadphase.launch(
                    self.shape_aabb_lower,
                    self.shape_aabb_upper,
                    None,  # AABBs are pre-expanded
                    self.geom_collision_group,
                    self.geom_wid,
                    self._num_geoms,
                    self.broad_phase_pairs,
                    self.broad_phase_pair_count,
                    device=self._device,
                    filter_pairs=self._excluded_pairs,
                    num_filter_pairs=self._num_excluded_pairs,
                    shape_body=self._model.geoms.bid,
                )
            case "explicit":
                self.explicit_broadphase.launch(
                    self.shape_aabb_lower,
                    self.shape_aabb_upper,
                    None,  # AABBs are pre-expanded
                    self.shape_pairs_filtered,
                    len(self.shape_pairs_filtered),
                    self.broad_phase_pairs,
                    self.broad_phase_pair_count,
                    device=self._device,
                )
            case _:
                raise ValueError(f"Unsupported broad phase mode: {self._broadphase}")

    def _run_narrowphase(self, data: DataKamino, contacts: ContactsKamino):
        """
        Runs narrow-phase collision detection to generate contacts.

        Args:
            data: The data container holding the time-varying state of the simulation.
            contacts: Output contacts container (will be populated by this function).
        """
        # Create a writer data struct to bundle all necessary input/output
        # arrays into a single object for the narrow phase custom writer
        # NOTE: Unfortunately, we need to do this on every call in python,
        # but graph-capture ensures this actually happens only once
        writer_data = ContactWriterDataKamino()
        writer_data.model_max_contacts = wp.int32(contacts.model_max_contacts_host)
        writer_data.world_max_contacts = contacts.world_max_contacts
        writer_data.geom_bid = self._model.geoms.bid
        writer_data.geom_wid = self._model.geoms.wid
        writer_data.geom_mid = self._model.geoms.material
        writer_data.geom_gap = self._model.geoms.gap
        writer_data.geom_margin = self._model.geoms.margin
        writer_data.geom_torsional_friction = self._model.geoms.torsional_friction
        writer_data.geom_rolling_friction = self._model.geoms.rolling_friction
        writer_data.body_is_immovable = self._model.bodies.is_immovable
        writer_data.material_restitution = self._model.materials.restitution
        writer_data.material_static_friction = self._model.materials.static_friction
        writer_data.material_dynamic_friction = self._model.materials.dynamic_friction
        writer_data.material_pair_restitution = self._model.material_pairs.restitution
        writer_data.material_pair_static_friction = self._model.material_pairs.static_friction
        writer_data.material_pair_dynamic_friction = self._model.material_pairs.dynamic_friction
        writer_data.friction_mix_mode = wp.int32(int(self._friction_mix_mode))
        writer_data.restitution_mix_mode = wp.int32(int(self._restitution_mix_mode))
        writer_data.contact_max = wp.int32(contacts.model_max_contacts_host)
        writer_data.contact_count = self.narrow_phase_contact_count
        writer_data.dropped_contact_count = self.dropped_contact_count
        writer_data.contact_overflow_warning_emitted = self._contact_overflow_warning_emitted
        writer_data.contacts_model_num_active = contacts.model_active_contacts
        writer_data.contacts_world_num_active = contacts.world_active_contacts
        writer_data.contact_wid = contacts.wid
        writer_data.contact_cid = contacts.cid
        writer_data.contact_gid_AB = contacts.gid_AB
        writer_data.contact_bid_AB = contacts.bid_AB
        writer_data.contact_position_A = contacts.position_A
        writer_data.contact_position_B = contacts.position_B
        writer_data.contact_gapfunc = contacts.gapfunc
        writer_data.contact_frame = contacts.frame
        writer_data.contact_material = contacts.material
        writer_data.contact_angular_friction = contacts.angular_friction
        writer_data.contact_margins = contacts.margins
        writer_data.contact_key = contacts.key

        # Run narrow phase with the custom Kamino contact writer
        self.narrow_phase.launch_custom_write(
            candidate_pair=self.broad_phase_pairs,
            candidate_pair_count=self.broad_phase_pair_count,
            shape_types=self._model.geoms.type,
            shape_data=self.geom_data,
            shape_transform=data.geoms.pose,
            shape_source=self._model.geoms.ptr,
            texture_sdf_data=self.shape_sdf_data,
            shape_sdf_index=self.shape_sdf_index,
            shape_gap=self._model.geoms.gap,
            shape_collision_radius=self.collision_radius,
            shape_flags=self.shape_flags,
            shape_collision_aabb_lower=self.collision_aabb_lower,
            shape_collision_aabb_upper=self.collision_aabb_upper,
            shape_voxel_resolution=self.voxel_resolution,
            shape_interior_point=self._model.geoms.interior_point,
            mesh_boundary_flags=self._model.geoms.mesh_boundary_flags,
            shape_mesh_boundary_start=self._model.geoms.mesh_boundary_start,
            shape_heightfield_index=self.heightfield_index,
            heightfield_data=self.heightfield_data,
            heightfield_elevations=self.heightfield_elevations,
            writer_data=writer_data,
            device=self._device,
        )
