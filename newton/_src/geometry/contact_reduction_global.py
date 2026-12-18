# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Global GPU contact reduction using hashtable-based tracking.

This module provides a global contact reduction system that uses a hashtable
to track the best contacts across shape pairs, normal bins, and scan directions.
Unlike the shared-memory based approach in ``contact_reduction.py``, this works
across the entire GPU without block-level synchronization constraints.

**When to Use:**

- Used for mesh-mesh (SDF) collisions where contacts span multiple GPU blocks
- The shared-memory approach in ``contact_reduction.py`` is used for mesh-plane
  and mesh-convex where all contacts for a pair fit in one block

**Contact Reduction Strategy:**

The same three-strategy approach as the shared-memory reduction in
``contact_reduction.py``.  Slot counts depend on the configuration in that
module (``NUM_NORMAL_BINS``, ``NUM_SPATIAL_DIRECTIONS``,
``NUM_VOXEL_DEPTH_SLOTS``, ``MAX_CONTACTS_PER_PAIR``).

1. **Spatial Extreme Slots** (``NUM_SPATIAL_DIRECTIONS`` per normal bin)
   - Builds support polygon boundary for stable stacking
   - Only contacts with depth < beta participate

2. **Per-Bin Max-Depth Slots** (1 per normal bin)
   - Tracks deepest contact per normal direction
   - Critical for gear-like contacts with varied normal orientations
   - Participates unconditionally (not gated by beta)

3. **Voxel-Based Depth Slots** (``NUM_VOXEL_DEPTH_SLOTS`` total per pair)
   - Tracks deepest contact per mesh-local voxel region
   - Ensures early detection of contacts at mesh centers
   - Prevents sudden contact jumps between frames

**Implementation Details:**

- Contacts stored in global buffer (struct of arrays: position_depth, normal, shape_pairs)
- Hashtable key: ``(shape_a, shape_b, bin_id)`` where ``bin_id`` is
  ``0..NUM_NORMAL_BINS-1`` for normal bins and higher indices for voxel groups
- Each normal bin entry has ``NUM_SPATIAL_DIRECTIONS + 1`` value slots
- Voxels are grouped by ``NUM_SPATIAL_DIRECTIONS + 1``:
  ``bin_id = NUM_NORMAL_BINS + (voxel_idx // group_size)``
- Atomic max on packed (score, contact_id) selects winners

See Also:
    ``contact_reduction.py`` for shared utility functions, configuration
    constants, and detailed algorithm documentation.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import warp as wp

from newton._src.geometry.hashtable import (
    HASHTABLE_EMPTY_KEY,
    HashTable,
    _hashtable_hash,
    hashtable_find,
    hashtable_find_or_insert,
)

from ..utils.heightfield import HeightfieldData, get_triangle_shape_from_heightfield
from .collision_core import (
    create_compute_gjk_mpr_contacts,
    get_triangle_shape_from_mesh,
)
from .collision_primitive import collide_sphere_sphere
from .contact_data import (
    CONTACT_SORT_SUB_KEY_BITS,
    ContactData,
    compute_contact_approach_speed,
    contact_passes_speculative_gap_check,
)
from .contact_reduction import (
    MAX_CONTACTS_PER_PAIR,
    NUM_NORMAL_BINS,
    NUM_SPATIAL_DIRECTIONS,
    NUM_VOXEL_DEPTH_SLOTS,
    compute_voxel_index,
    float_flip,
    float_unflip,
    get_slot,
    get_spatial_direction_2d,
    project_point_to_plane,
)
from .heightfield_recovery import HeightfieldRecovery, create_heightfield_recovery
from .support_function import (
    AcceleratedSupportMapDataProvider,
    closest_point_on_triangle,
    create_triangle_prism_penetration_refiner,
    extract_shape_data,
    support_map_accelerated,
    triangle_contains_projection,
    triangle_seam_normal,
    triangle_smooth_edges,
    triangle_witness_tolerance,
)
from .types import GeoType
from .utils import WARP_DETERMINISM_OFF

# Collision kernels follow the ``deterministic`` argument of the collision pipeline, not Warp's deterministic
# option, which rejects some of them.
wp.set_module_options(WARP_DETERMINISM_OFF)

# Fixed beta threshold for contact reduction - small positive value to avoid flickering
# from numerical noise while effectively selecting only near-penetrating contacts for
# the support polygon.
BETA_THRESHOLD = 0.0001  # 0.1mm

VALUES_PER_KEY = NUM_SPATIAL_DIRECTIONS + 1
# Place the predictive manifold after the normal bins and voxel groups,
# retaining the regular value layout: fingerprint-sharded clearance contacts
# and one earliest time-of-impact guard.
PREDICTIVE_BIN_ID = NUM_NORMAL_BINS + (NUM_VOXEL_DEPTH_SLOTS + VALUES_PER_KEY - 1) // VALUES_PER_KEY
_GLOBAL_TOTAL_SLOTS = NUM_NORMAL_BINS * VALUES_PER_KEY + NUM_VOXEL_DEPTH_SLOTS + VALUES_PER_KEY
assert _GLOBAL_TOTAL_SLOTS <= MAX_CONTACTS_PER_PAIR
PAIRS_PER_KEY = VALUES_PER_KEY * (VALUES_PER_KEY - 1) // 2
EXPORT_REDUCED_CONTACTS_BLOCK_DIM = 32
EXPORT_REDUCED_CONTACTS_THREAD_BUDGET_MULTIPLIER = 4

# Preserve slot-level parallelism below one full clear launch; larger active
# sets have enough entry-level work to favor coalesced slot-major stores.
CLEAR_ACTIVE_ENTRY_PARALLEL_THRESHOLD = 1024

# Open-addressed linear probing gets expensive at high load and failed inserts
# scan the whole table.
HASHTABLE_WARN_LOAD_PERCENT = 80

replaced_values_vec_type = wp.types.vector(length=VALUES_PER_KEY + 1, dtype=wp.uint64)


@wp.func
def is_contact_already_exported(
    contact_id: int,
    exported_ids: wp.types.vector(length=VALUES_PER_KEY, dtype=wp.int32),
    num_exported: int,
) -> bool:
    """Check if a contact_id is already in the exported list.

    Args:
        contact_id: The contact ID to check
        exported_ids: Vector of already exported contact IDs
        num_exported: Number of valid entries in exported_ids

    Returns:
        True if contact_id is already in the list, False otherwise
    """
    j = int(0)
    while j < num_exported:
        if exported_ids[j] == contact_id:
            return True
        j = j + 1
    return False


@wp.func
def _floats_are_near_ulps(a: float, b: float) -> bool:
    """Return whether two floats are close in ULPs and absolute magnitude."""
    if wp.abs(a - b) > 1.0e-8:
        return False
    a_bits = float_flip(a)
    b_bits = float_flip(b)
    if a_bits > b_bits:
        return a_bits - b_bits <= wp.uint32(16)
    return b_bits - a_bits <= wp.uint32(16)


@wp.func
def _contacts_are_numerically_equivalent(
    contact_a: int,
    contact_b: int,
    position_depth: wp.array[wp.vec4],
    normal: wp.array[wp.vec2],
) -> bool:
    """Return whether two buffered contacts differ only by float rounding."""
    pd_a = position_depth[contact_a]
    pd_b = position_depth[contact_b]
    if not _floats_are_near_ulps(pd_a[0], pd_b[0]):
        return False
    if not _floats_are_near_ulps(pd_a[1], pd_b[1]):
        return False
    if not _floats_are_near_ulps(pd_a[2], pd_b[2]):
        return False
    if not _floats_are_near_ulps(pd_a[3], pd_b[3]):
        return False

    n_a = normal[contact_a]
    n_b = normal[contact_b]
    if not _floats_are_near_ulps(n_a[0], n_b[0]):
        return False
    return _floats_are_near_ulps(n_a[1], n_b[1])


@wp.func
def compute_effective_radius(shape_type: int, shape_scale: wp.vec4) -> float:
    """Compute effective radius for a shape based on its type.

    For shapes that can be represented as Minkowski sums with a sphere (sphere, capsule),
    the effective radius is the sphere radius component. For other shapes, it's 0.

    Args:
        shape_type: The GeoType of the shape
        shape_scale: Shape scale data (vec4, xyz are scale components)

    Returns:
        Effective radius (scale[0] for sphere/capsule, 0 otherwise)
    """
    if shape_type == GeoType.SPHERE or shape_type == GeoType.CAPSULE:
        return shape_scale[0]
    return 0.0


# =============================================================================
# Reduction slot functions (specific to contact reduction)
# =============================================================================
# These functions handle the slot-major value storage used for contact reduction.
# Memory layout is slot-major (SoA) for coalesced GPU access:
# [slot0_entry0, slot0_entry1, ..., slot0_entryN, slot1_entry0, ...]


@wp.func
def reduction_update_slot(
    entry_idx: int,
    slot_id: int,
    value: wp.uint64,
    values: wp.array[wp.uint64],
    capacity: int,
):
    """Update a reduction slot using atomic max.

    Use this after hashtable_find_or_insert() to write multiple values
    to the same entry without repeated hash lookups.

    Args:
        entry_idx: Entry index from hashtable_find_or_insert()
        slot_id: Which value slot to write to (0 to values_per_key-1)
        value: The uint64 value to max with existing value
        values: Values array in slot-major layout
        capacity: Hashtable capacity (number of entries)
    """
    value_idx = slot_id * capacity + entry_idx
    # Check before atomic to reduce contention
    if values[value_idx] < value:
        wp.atomic_max(values, value_idx, value)


@wp.func
def reduction_try_update_slot(
    entry_idx: int,
    slot_id: int,
    value: wp.uint64,
    values: wp.array[wp.uint64],
    capacity: int,
) -> wp.uint64:
    """Atomically update a slot and return the value that occupied it."""
    value_idx = slot_id * capacity + entry_idx
    previous_value = values[value_idx]
    if previous_value >= value:
        return previous_value
    return wp.atomic_max(values, value_idx, value)


@wp.func
def reduction_rollback_slot(
    entry_idx: int,
    slot_id: int,
    provisional_value: wp.uint64,
    previous_value: wp.uint64,
    values: wp.array[wp.uint64],
    capacity: int,
):
    """Restore a displaced value without overwriting a newer winner."""
    value_idx = slot_id * capacity + entry_idx
    wp.atomic_cas(values, value_idx, provisional_value, previous_value)


@wp.func
def reduction_finalize_slot(
    entry_idx: int,
    slot_id: int,
    provisional_value: wp.uint64,
    final_value: wp.uint64,
    values: wp.array[wp.uint64],
    capacity: int,
) -> bool:
    """Atomically transfer a provisional slot claim to its materialized contact."""
    value_idx = slot_id * capacity + entry_idx
    return wp.atomic_cas(values, value_idx, provisional_value, final_value) == provisional_value


@wp.func
def reduction_insert_slot(
    key: wp.uint64,
    slot_id: int,
    value: wp.uint64,
    keys: wp.array[wp.uint64],
    values: wp.array[wp.uint64],
    active_slots: wp.array[wp.int32],
) -> bool:
    """Insert or update a value in a specific reduction slot.

    Convenience function that combines hashtable_find_or_insert()
    and reduction_update_slot(). For inserting multiple values to
    the same key, prefer using those functions separately.

    Args:
        key: The uint64 key to insert
        slot_id: Which value slot to write to (0 to values_per_key-1)
        value: The uint64 value to insert or max with
        keys: The hash table keys array (length must be power of two)
        values: Values array in slot-major layout
        active_slots: Array of size (capacity + 1) tracking active entry indices.

    Returns:
        True if insertion/update succeeded, False if the table is full
    """
    capacity = keys.shape[0]
    entry_idx = hashtable_find_or_insert(key, keys, active_slots)
    if entry_idx < 0:
        return False
    reduction_update_slot(entry_idx, slot_id, value, values, capacity)
    return True


# =============================================================================
# Contact key/value packing
# =============================================================================

# Bit layout for hashtable key (63 bits used, bit 63 kept 0 for signed/unsigned safety):
# Key is (shape_a, shape_b, bin_id) - NO slot_id (slots are handled via values_per_key)
# - Bits 0-26:   shape_a (27 bits, up to ~134M shapes)
# - Bits 27-54:  shape_b (28 bits, up to ~268M shapes)
# - Bits 55-62:  bin_id (8 bits, 0-255, supports normal bins + voxel groups)
# - Bit 63:      unused (kept 0 for signed/unsigned compatibility)
# Total: 63 bits used

SHAPE_A_BITS = wp.constant(wp.uint64(27))
SHAPE_A_MASK = wp.constant(wp.uint64((1 << 27) - 1))
SHAPE_B_BITS = wp.constant(wp.uint64(28))
SHAPE_B_MASK = wp.constant(wp.uint64((1 << 28) - 1))
BIN_BITS = wp.constant(wp.uint64(8))
BIN_MASK = wp.constant(wp.uint64((1 << 8) - 1))


@wp.func
def make_contact_key(shape_a: int, shape_b: int, bin_id: int) -> wp.uint64:
    """Create a hashtable key from shape pair and bin.

    Args:
        shape_a: First shape index
        shape_b: Second shape index
        bin_id: Bin index (``0..NUM_NORMAL_BINS-1`` for normal bins, higher for voxel groups)

    Returns:
        64-bit key for hashtable lookup (only 63 bits used)
    """
    key = wp.uint64(shape_a) & SHAPE_A_MASK
    key = key | ((wp.uint64(shape_b) & SHAPE_B_MASK) << SHAPE_A_BITS)
    # bin_id goes at bits 55-62 (after 27 + 28 = 55 bits for shape IDs)
    key = key | ((wp.uint64(bin_id) & BIN_MASK) << wp.uint64(55))
    return key


# ---------------------------------------------------------------------------
# Contact value packing
# ---------------------------------------------------------------------------
# Two packing modes exist — **fast** (default) and **deterministic**.
# Each variant is a standalone ``@wp.func``.  The dispatching wrappers
# ``make_contact_value`` and ``unpack_contact_id`` select the variant
# at runtime based on a ``deterministic`` flag passed from
# ``GlobalContactReducerData.deterministic``, making the packing mode
# a per-reducer property instead of process-global state.
#
# **Fast** — ``(float_flip(score) << 32) | contact_id``.
#   Full 32-bit score precision, no fingerprint. Contact_id in low 32 bits.
#
# **Deterministic** — ``(float_flip(score)>>10 << 42) | (fp << 20) | (id & 0xFFFFF)``.
#   22-bit score, 22-bit fingerprint tiebreaker, 20-bit contact_id.
#   A reducer whose capacity needs more than 20 contact_id bits keeps a
#   23-bit fingerprint and takes the extra bits from the low end of the
#   score (see ``deterministic_contact_id_bits``).
# ---------------------------------------------------------------------------

# The 22-bit fingerprint keeps the low 22 of the up to 23 fingerprint bits
# that contact paths produce.  The remaining 20 bits for contact_id support
# up to 1,048,575 buffered contacts.  Larger buffers widen contact_id up to
# MAX_CONTACT_ID_BITS and keep all WIDE_FINGERPRINT_BITS fingerprint bits; the
# score gives up one bit for the fingerprint and one per contact_id bit.
FINGERPRINT_BITS = wp.constant(wp.uint64(22))
CONTACT_ID_BITS = wp.constant(wp.uint64(20))
FINGERPRINT_MASK = wp.constant(wp.uint64((1 << 22) - 1))
# Plain Python ints (not wp.constant) because they are used inside wp.static()
# which requires a Python-level value for compile-time evaluation.
SCORE_SHIFT = 10
# Fingerprint width with more than 20 contact_id bits: the full width of the
# contact sort sub-key that contact paths store as the fingerprint.
WIDE_FINGERPRINT_BITS = CONTACT_SORT_SUB_KEY_BITS
# Widest contact_id field: 16,777,215 buffered contacts, leaving a 17-bit
# score (8 mantissa bits, ~4e-3 relative precision).
MAX_CONTACT_ID_BITS = 24
MAX_DETERMINISTIC_CONTACTS = (1 << MAX_CONTACT_ID_BITS) - 1


def deterministic_contact_id_bits(capacity: int) -> int:
    """Return the contact_id width of the deterministic packing for a contact buffer.

    Buffers of up to 1,048,575 contacts keep the 20-bit layout. A larger buffer
    takes one more bit per doubling from the score field, and the score gives
    one more bit to keep a 23-bit fingerprint.

    Args:
        capacity: Contact buffer capacity; contact IDs run from 1 to ``capacity``.

    Returns:
        Width of the contact_id field [bits], also the ``deterministic`` value
        the packing functions take.

    Raises:
        ValueError: If ``capacity`` exceeds :data:`MAX_DETERMINISTIC_CONTACTS`.
    """
    if capacity > MAX_DETERMINISTIC_CONTACTS:
        raise ValueError(
            f"Deterministic contact packing supports at most {MAX_DETERMINISTIC_CONTACTS} "
            f"buffered contacts ({MAX_CONTACT_ID_BITS}-bit contact_id), "
            f"but capacity={capacity}. Reduce max_triangle_pairs or disable "
            f"deterministic mode."
        )
    return max(int(CONTACT_ID_BITS), int(capacity).bit_length())


# -- Fast (non-deterministic) variants -------------------------------------


@wp.func
def _make_contact_value_fast(score: float, fingerprint: int, contact_id: int) -> wp.uint64:
    """Pack score and contact_id into a uint64 for ``atomic_max`` (fast path).

    ::

        63                  32 31                 0
        ┌─────────────────────┬────────────────────┐
        │  float_flip(score)  │    contact_id      │
        │     (32 bits)       │    (32 bits)        │
        └─────────────────────┴────────────────────┘

    Full 32-bit IEEE-754 precision for the score.  The fingerprint argument
    is accepted for signature compatibility but ignored — ties are broken
    by contact_id (non-deterministic, but correct).

    Args:
        score: Spatial projection score or negated depth [m]. Higher is better.
        fingerprint: Ignored in this variant (kept for signature compatibility).
        contact_id: Index into the contact buffer (from ``atomic_add``).
    """
    return (wp.uint64(float_flip(score)) << wp.uint64(32)) | wp.uint64(contact_id)


@wp.func
def _make_spatial_contact_value_fast(score: float, is_inner: bool, fingerprint: int, contact_id: int) -> wp.uint64:
    """Pack inner/outer priority, spatial score, and contact id."""
    priority = wp.uint64(0)
    if is_inner:
        priority = wp.uint64(1)
    score_bits = wp.uint64(float_flip(score) >> wp.uint32(1))
    return (priority << wp.uint64(63)) | (score_bits << wp.uint64(32)) | wp.uint64(contact_id)


@wp.func
def _make_spatial_preprune_probe_fast(score: float, is_inner: bool, fingerprint: int) -> wp.uint64:
    """Pre-prune probe for prioritized spatial contact slots."""
    priority = wp.uint64(0)
    if is_inner:
        priority = wp.uint64(1)
    score_bits = wp.uint64(float_flip(score) >> wp.uint32(1))
    return (priority << wp.uint64(63)) | (score_bits << wp.uint64(32)) | wp.uint64(0xFFFFFFFF)


@wp.func_native("""
return static_cast<int32_t>(packed & 0xFFFFFFFFull);
""")
def _unpack_contact_id_fast(packed: wp.uint64) -> int:
    """Extract contact_id (low 32 bits) — fast variant."""
    ...


# -- Deterministic variants ------------------------------------------------


@wp.func
def _det_contact_id_bits(contact_id_bits: int) -> int:
    """Clamp a ``deterministic`` flag to a contact_id width; a plain ``1`` selects 20 bits."""
    return wp.max(contact_id_bits, wp.static(int(CONTACT_ID_BITS)))


@wp.func
def _det_fingerprint_bits(id_bits: int) -> int:
    """Return the fingerprint width for a contact_id width of at least 20 bits."""
    if id_bits > wp.static(int(CONTACT_ID_BITS)):
        return wp.static(WIDE_FINGERPRINT_BITS)
    return wp.static(int(FINGERPRINT_BITS))


@wp.func
def _det_score_and_fingerprint(score: float, fingerprint: int, id_bits: int, priority_bits: int) -> wp.uint64:
    """Pack the score and fingerprint fields above a contact_id field of ``id_bits`` bits.

    The score takes the bits that ``priority_bits``, the fingerprint and the
    contact_id leave free. Values and pre-prune probes share this function,
    so they always use the same shifts and masks.
    """
    fp_bits = _det_fingerprint_bits(id_bits)
    score_shift = id_bits + fp_bits + priority_bits - 32
    score_bits = wp.uint64(float_flip(score) >> wp.uint32(score_shift))
    fp_mask = (wp.uint64(1) << wp.uint64(fp_bits)) - wp.uint64(1)
    return (score_bits << wp.uint64(fp_bits + id_bits)) | ((wp.uint64(fingerprint) & fp_mask) << wp.uint64(id_bits))


@wp.func
def _make_contact_value_det(score: float, fingerprint: int, contact_id: int, contact_id_bits: int) -> wp.uint64:
    """Pack score, fingerprint, and contact_id into a uint64 for ``atomic_max``.

    This packing enables **deterministic contact reduction**: multiple GPU
    threads propose contacts for the same reduction slot via ``atomic_max``.
    By encoding a deterministic fingerprint (derived from geometry) above
    the non-deterministic contact_id, the ``atomic_max`` winner is always
    the same regardless of thread scheduling.

    ::

        63        42 41        20 19          0
        ┌──────────┬────────────┬──────────────┐
        │  score   │ fingerprint│  contact_id  │
        │ (22 bit) │  (22 bit)  │   (20 bit)   │
        └──────────┴────────────┴──────────────┘

    **Score (bits 63-42, 22 bits)** — ``float_flip(score) >> 10``.
    ``float_flip`` reinterprets the IEEE-754 float as an order-preserving
    uint32 (see http://stereopsis.com/radix.html).  The right-shift by
    ``SCORE_SHIFT`` (10) discards the 10 least-significant bits of the
    mantissa, keeping 1 sign-equivalent + 8 exponent + 13 mantissa = 22
    bits.  This gives ~2^-13 ≈ 1.2e-4 relative precision — sufficient to
    distinguish contacts whose spatial projection scores or negated depths
    differ by more than ~0.1 mm at 1 m scale.

    **Fingerprint (bits 41-20, 22 bits)** — deterministic tiebreaker
    derived from geometry (edge index | mode/source tag bits).  When two
    contacts have the same truncated score, the fingerprint breaks the tie
    so that ``atomic_max`` always picks the same winner regardless of
    thread scheduling.  Only the low 22 bits are kept.  Contact paths
    build fingerprints of up to 23 bits (the contact sort sub-key, see
    :func:`~newton._src.geometry.contact_data.make_contact_sort_key`), so
    two contacts that differ only in bit 22 tie here:

    - Mesh-triangle contacts: ``(tri_idx << 1) | 1``, shifted left by 3
      more bits by the convex contact generators — 19 bits for
      ``tri_idx`` (~524K triangles) in the 23-bit sub-key, 18 bits
      (~262K triangles) in this field.
    - SDF contacts: ``(edge_idx << 2) | (mode << 1)`` — 20 bits for
      ``edge_idx`` (~1M edges) in this field.

    Contacts whose fingerprints are equal in the kept bits tie on the
    fingerprint, and the contact_id then picks the winner.

    **Contact ID (bits 19-0, 20 bits)** — buffer slot assigned by
    ``atomic_add``.  20 bits supports up to 1,048,575 buffered contacts.
    Non-deterministic, but only matters when both score and fingerprint
    are identical, which requires two geometrically identical contacts
    or fingerprints that differ only in dropped bits.

    **Wider contact IDs** — a reducer with more than 1,048,575 buffered
    contacts passes ``contact_id_bits`` > 20 (see
    :func:`deterministic_contact_id_bits`).  The fingerprint then keeps all
    23 bits of the sort sub-key, and the score keeps the remaining
    ``41 - contact_id_bits`` bits: 20 bits at 21-bit IDs down to 17 bits at
    24-bit IDs.  Scores that become equal are still ordered by fingerprint.

    The cascade ``score > fingerprint > contact_id`` means ``atomic_max``
    on this uint64 selects the contact with the best score, breaking ties
    deterministically via fingerprint.

    Args:
        score: Spatial projection score or negated depth [m]. Higher is better.
        fingerprint: Deterministic contact identifier (e.g. ``(edge_idx << 2) | (mode << 1)``).
        contact_id: Index into the contact buffer (from ``atomic_add``).
        contact_id_bits: Width of the contact_id field; values below 20 select 20.
    """
    id_bits = _det_contact_id_bits(contact_id_bits)
    id_mask = (wp.uint64(1) << wp.uint64(id_bits)) - wp.uint64(1)
    return _det_score_and_fingerprint(score, fingerprint, id_bits, 0) | (wp.uint64(contact_id) & id_mask)


@wp.func
def _make_preprune_probe_det(score: float, fingerprint: int, contact_id_bits: int) -> wp.uint64:
    """Deterministic pre-prune probe for ``export_and_reduce_contact_centered``.

    Packs the score and fingerprint with all 1s in the
    contact_id field, creating the *ceiling* value for this (score, fingerprint)
    pair.  The pre-prune comparison ``stored < probe`` is then true whenever
    the stored value can be beaten by a contact with this score and fingerprint,
    regardless of what ``contact_id`` it receives from ``atomic_add``.

    This makes the pre-prune decision depend only on deterministic quantities
    (score and fingerprint), never on the non-deterministic contact_id.
    """
    id_bits = _det_contact_id_bits(contact_id_bits)
    id_mask = (wp.uint64(1) << wp.uint64(id_bits)) - wp.uint64(1)
    return _det_score_and_fingerprint(score, fingerprint, id_bits, 0) | id_mask


@wp.func
def _make_spatial_contact_value_det(
    score: float, is_inner: bool, fingerprint: int, contact_id: int, contact_id_bits: int
) -> wp.uint64:
    """Pack inner/outer priority, spatial score, fingerprint, and contact id.

    Bit 63 holds the priority, so the score has one bit fewer than in
    :func:`_make_contact_value_det`: 21 bits at 20-bit IDs, then
    ``40 - contact_id_bits`` bits with the 23-bit fingerprint of wider IDs.
    """
    priority = wp.uint64(0)
    if is_inner:
        priority = wp.uint64(1)
    id_bits = _det_contact_id_bits(contact_id_bits)
    id_mask = (wp.uint64(1) << wp.uint64(id_bits)) - wp.uint64(1)
    return (
        (priority << wp.uint64(63))
        | _det_score_and_fingerprint(score, fingerprint, id_bits, 1)
        | (wp.uint64(contact_id) & id_mask)
    )


@wp.func
def _make_spatial_preprune_probe_det(score: float, is_inner: bool, fingerprint: int, contact_id_bits: int) -> wp.uint64:
    """Deterministic pre-prune probe for prioritized spatial slots."""
    priority = wp.uint64(0)
    if is_inner:
        priority = wp.uint64(1)
    id_bits = _det_contact_id_bits(contact_id_bits)
    id_mask = (wp.uint64(1) << wp.uint64(id_bits)) - wp.uint64(1)
    return (priority << wp.uint64(63)) | _det_score_and_fingerprint(score, fingerprint, id_bits, 1) | id_mask


@wp.func_native("""
return static_cast<int32_t>(packed & ((1ull << (contact_id_bits > 20 ? contact_id_bits : 20)) - 1ull));
""")
def _unpack_contact_id_det(packed: wp.uint64, contact_id_bits: int) -> int:
    """Extract contact_id (low ``contact_id_bits`` bits, at least 20) — deterministic variant."""
    ...


# -- Per-reducer dispatching functions -------------------------------------
# These functions dispatch between fast and deterministic variants based on
# a ``deterministic`` flag, making the packing mode a per-reducer property
# instead of process-global state.


@wp.func
def make_contact_value(score: float, fingerprint: int, contact_id: int, deterministic: int) -> wp.uint64:
    """Pack score, fingerprint, and contact_id into a uint64 for ``atomic_max``.

    Dispatches between fast and deterministic packing based on the
    ``deterministic`` flag.  See :func:`_make_contact_value_fast` and
    :func:`_make_contact_value_det` for the two packing layouts.

    Args:
        score: Spatial projection score or negated depth [m]. Higher is better.
        fingerprint: Deterministic contact identifier (ignored in fast mode).
        contact_id: Index into the contact buffer (from ``atomic_add``).
        deterministic: Non-zero to use deterministic packing; the value is the
            contact_id width from :func:`deterministic_contact_id_bits`.
    """
    if deterministic != 0:
        return _make_contact_value_det(score, fingerprint, contact_id, deterministic)
    return _make_contact_value_fast(score, fingerprint, contact_id)


@wp.func
def make_spatial_contact_value(
    score: float,
    is_inner: bool,
    fingerprint: int,
    contact_id: int,
    deterministic: int,
) -> wp.uint64:
    """Pack a directional contact value where inner contacts outrank outer contacts."""
    if deterministic != 0:
        return _make_spatial_contact_value_det(score, is_inner, fingerprint, contact_id, deterministic)
    return _make_spatial_contact_value_fast(score, is_inner, fingerprint, contact_id)


@wp.func
def make_spatial_preprune_probe(score: float, is_inner: bool, fingerprint: int, deterministic: int) -> wp.uint64:
    """Build a pre-prune probe for prioritized directional slots."""
    if deterministic != 0:
        return _make_spatial_preprune_probe_det(score, is_inner, fingerprint, deterministic)
    return _make_spatial_preprune_probe_fast(score, is_inner, fingerprint)


@wp.func
def unpack_contact_id(packed: wp.uint64, deterministic: int) -> int:
    """Extract contact_id from a packed value.

    Dispatches between fast (low 32 bits) and deterministic (low
    ``deterministic`` bits, at least 20) unpacking based on the
    ``deterministic`` flag.

    Args:
        packed: Packed uint64 value from ``make_contact_value``.
        deterministic: Non-zero to use deterministic unpacking; the value is the
            contact_id width from :func:`deterministic_contact_id_bits`.
    """
    if deterministic != 0:
        return _unpack_contact_id_det(packed, deterministic)
    return _unpack_contact_id_fast(packed)


@wp.func
def encode_oct(n: wp.vec3) -> wp.vec2:
    """Encode a unit normal into octahedral 2D representation.

    Projects the unit vector onto an octahedron and flattens to 2D.
    Near-uniform precision, stable numerics, no trig needed.
    """
    l1 = wp.abs(n[0]) + wp.abs(n[1]) + wp.abs(n[2])
    if l1 < 1.0e-20:
        return wp.vec2(0.0, 0.0)
    inv_l1 = 1.0 / l1
    ox = n[0] * inv_l1
    oy = n[1] * inv_l1
    oz = n[2] * inv_l1

    if oz < 0.0:
        sign_x = 1.0
        if ox < 0.0:
            sign_x = -1.0
        sign_y = 1.0
        if oy < 0.0:
            sign_y = -1.0
        new_x = (1.0 - wp.abs(oy)) * sign_x
        new_y = (1.0 - wp.abs(ox)) * sign_y
        ox = new_x
        oy = new_y

    return wp.vec2(ox, oy)


@wp.func
def decode_oct(e: wp.vec2) -> wp.vec3:
    """Decode octahedral 2D representation back to a unit normal.

    Inverse of encode_oct.  Lossless within float precision.
    """
    nz = 1.0 - wp.abs(e[0]) - wp.abs(e[1])
    nx = e[0]
    ny = e[1]

    if nz < 0.0:
        sign_x = 1.0
        if nx < 0.0:
            sign_x = -1.0
        sign_y = 1.0
        if ny < 0.0:
            sign_y = -1.0
        new_x = (1.0 - wp.abs(ny)) * sign_x
        new_y = (1.0 - wp.abs(nx)) * sign_y
        nx = new_x
        ny = new_y

    return wp.normalize(wp.vec3(nx, ny, nz))


@wp.struct
class GlobalContactReducerData:
    """Struct for passing GlobalContactReducer arrays to kernels.

    This struct bundles all the arrays needed for global contact reduction
    so they can be passed as a single argument to warp kernels/functions.
    """

    # Contact buffer arrays
    position_depth: wp.array[wp.vec4]
    normal: wp.array[wp.vec2]  # Octahedral-encoded unit normal (see encode_oct/decode_oct)
    shape_pairs: wp.array[wp.vec2i]
    contact_count: wp.array[wp.int32]
    exported_flags: wp.array[wp.int32]
    reclaimed_contact_bits: wp.array[wp.uint32]
    reclaimed_contact_count: wp.array[wp.int32]
    capacity: int
    # Read by the primitive and convex kernels when they stage through
    # :func:`stage_contact_in_reducer`; those reserve indices but never skip a batch.
    contact_max: int
    shape_gap: wp.array[float]

    # Deterministic fingerprint per contact (triangle/edge/vertex index).
    # Used as a deterministic tiebreaker in make_contact_value so that
    # atomic_max picks the same winner regardless of thread scheduling.
    contact_fingerprints: wp.array[wp.int32]

    # Optional hydroelastic data
    # contact_area: force-bearing area when penetrating, full face area when speculative
    contact_area: wp.array[wp.float32]
    # contact_pressure: current pressure evaluated once during contact generation
    contact_pressure: wp.array[wp.float32]

    # Cached normal-bin hashtable entry index per contact
    contact_nbin_entry: wp.array[wp.int32]

    # Aggregate force per hashtable entry (indexed by ht_capacity)
    # Used for hydroelastic stiffness calculation: c_stiffness = |agg_force| / total_depth
    # Accumulates sum(area * pressure * normal) for all penetrating contacts per entry
    agg_force: wp.array[wp.vec3]

    # Aggregate geometric depth-volume per hashtable entry: sum(area * |depth| * normal)
    # for all penetrating contacts. Unlike ``agg_force`` this is independent of the
    # pressure law, so its magnitude is used as the pressure-law-agnostic
    # direction-reliability gate for normal matching / anchor placement.
    agg_depth_volume: wp.array[wp.vec3]

    # Weighted position sum per hashtable entry (for anchor contact computation)
    # Accumulates sum(area * pressure * position) for penetrating contacts
    # Divide by weight_sum to get center of pressure (anchor position)
    weighted_pos_sum: wp.array[wp.vec3]

    # Weight sum per hashtable entry (for anchor contact normalization)
    # Accumulates sum(area * pressure) for penetrating contacts
    weight_sum: wp.array[wp.float32]

    # Total depth of reduced (winning) contacts per normal bin entry.
    total_depth_reduced: wp.array[wp.float32]

    # Total depth-weighted normal of reduced (winning) contacts per normal bin entry.
    total_normal_reduced: wp.array[wp.vec3]

    # Hashtable arrays
    ht_keys: wp.array[wp.uint64]
    ht_values: wp.array[wp.uint64]
    ht_active_slots: wp.array[wp.int32]
    ht_insert_failures: wp.array[wp.int32]
    buffer_overflows: wp.array[wp.int32]
    ht_capacity: int
    ht_values_per_key: int

    # When non-zero, replace the speculative pre-prune probe with a
    # deterministic variant (make_preprune_probe) so that the prune
    # decision depends only on score and fingerprint, never on the
    # non-deterministic contact_id.  The value is the contact_id width of
    # the deterministic packing (see deterministic_contact_id_bits).
    deterministic: int


@wp.kernel(enable_backward=False)
def _clear_active_kernel(
    # Hashtable arrays
    ht_keys: wp.array[wp.uint64],
    ht_values: wp.array[wp.uint64],
    ht_active_slots: wp.array[wp.int32],
    # Hydroelastic per-entry arrays
    agg_force: wp.array[wp.vec3],
    agg_depth_volume: wp.array[wp.vec3],
    weighted_pos_sum: wp.array[wp.vec3],
    weight_sum: wp.array[wp.float32],
    total_depth_reduced: wp.array[wp.float32],
    total_normal_reduced: wp.array[wp.vec3],
    agg_moment_unreduced: wp.array[wp.float32],
    agg_moment_reduced: wp.array[wp.float32],
    agg_moment2_reduced: wp.array[wp.float32],
    # Counter arrays to zero (merged from _zero_count_and_contacts_kernel)
    contact_count: wp.array[wp.int32],
    reclaimed_contact_bits: wp.array[wp.uint32],
    reclaimed_contact_count: wp.array[wp.int32],
    ht_insert_failures: wp.array[wp.int32],
    buffer_overflows: wp.array[wp.int32],
    ht_capacity: int,
    values_per_key: int,
    entry_major: int,
    num_threads: int,
):
    """Clear active hashtable entries, values, hydroelastic aggregates, and counters.

    Small active sets assign one thread per value slot to expose enough work for
    the GPU. Large active sets assign one thread per entry so adjacent threads
    write adjacent elements of each slot-major value array. The active count is
    shared by the launch, so every thread follows the same branch.

    Thread 0 also zeros contact_count, ht_insert_failures and buffer_overflows (no other thread in this
    kernel reads them, so there is no race). The active-slots count stored at
    ``ht_active_slots[ht_capacity]`` must NOT be reset here: every thread reads it
    at the top of the kernel and we have no cross-block barrier, so a follow-up
    kernel launch (``_zero_active_count_kernel``) is used to zero it safely.

    Memory layout for values is slot-major (SoA):
    [slot0_entry0, slot0_entry1, ..., slot0_entryN, slot1_entry0, ...]
    """
    tid = wp.tid()

    if tid == 0:
        contact_count[0] = 0
        if reclaimed_contact_count.shape[0] > 0:
            reclaimed_contact_count[0] = 0
        ht_insert_failures[0] = 0
        buffer_overflows[0] = 0

    # Read count from GPU - stored at active_slots[capacity].
    # All threads read this before it is modified by the follow-up zeroing kernel.
    count = ht_active_slots[ht_capacity]

    if count < wp.static(CLEAR_ACTIVE_ENTRY_PARALLEL_THRESHOLD):
        total_work = count * values_per_key
        i = tid
        while i < total_work:
            active_idx = i / values_per_key
            local_idx = i % values_per_key
            entry_idx = ht_active_slots[active_idx]

            if local_idx == 0:
                ht_keys[entry_idx] = HASHTABLE_EMPTY_KEY
                if agg_force.shape[0] > 0:
                    agg_force[entry_idx] = wp.vec3(0.0, 0.0, 0.0)
                    agg_depth_volume[entry_idx] = wp.vec3(0.0, 0.0, 0.0)
                    weighted_pos_sum[entry_idx] = wp.vec3(0.0, 0.0, 0.0)
                    weight_sum[entry_idx] = 0.0
                    total_depth_reduced[entry_idx] = 0.0
                    total_normal_reduced[entry_idx] = wp.vec3(0.0, 0.0, 0.0)
                    if agg_moment_unreduced.shape[0] > 0:
                        agg_moment_unreduced[entry_idx] = 0.0
                        agg_moment_reduced[entry_idx] = 0.0
                        agg_moment2_reduced[entry_idx] = 0.0

            value_idx = local_idx * ht_capacity + entry_idx
            if entry_major != 0:
                value_idx = entry_idx * values_per_key + local_idx
            ht_values[value_idx] = wp.uint64(0)
            i += num_threads
    else:
        active_idx = tid
        while active_idx < count:
            entry_idx = ht_active_slots[active_idx]

            ht_keys[entry_idx] = HASHTABLE_EMPTY_KEY
            if agg_force.shape[0] > 0:
                agg_force[entry_idx] = wp.vec3(0.0, 0.0, 0.0)
                agg_depth_volume[entry_idx] = wp.vec3(0.0, 0.0, 0.0)
                weighted_pos_sum[entry_idx] = wp.vec3(0.0, 0.0, 0.0)
                weight_sum[entry_idx] = 0.0
                total_depth_reduced[entry_idx] = 0.0
                total_normal_reduced[entry_idx] = wp.vec3(0.0, 0.0, 0.0)
                if agg_moment_unreduced.shape[0] > 0:
                    agg_moment_unreduced[entry_idx] = 0.0
                    agg_moment_reduced[entry_idx] = 0.0
                    agg_moment2_reduced[entry_idx] = 0.0

            for local_idx in range(values_per_key):
                value_idx = local_idx * ht_capacity + entry_idx
                if entry_major != 0:
                    value_idx = entry_idx * values_per_key + local_idx
                ht_values[value_idx] = wp.uint64(0)

            active_idx += num_threads

    # Reclaimed IDs need not correspond to active hashtable entries.
    i = tid
    while i < reclaimed_contact_bits.shape[0]:
        reclaimed_contact_bits[i] = wp.uint32(0)
        i += num_threads


@wp.kernel(enable_backward=False)
def _zero_active_count_kernel(
    ht_active_slots: wp.array[wp.int32],
    ht_capacity: int,
):
    """Zero the active-slots count after ``_clear_active_kernel`` has finished.

    Launched as a separate kernel to obtain a grid-wide ordering guarantee:
    every thread of ``_clear_active_kernel`` has retired before this kernel
    starts, so we cannot race with any in-flight reads of
    ``ht_active_slots[ht_capacity]``.
    """
    ht_active_slots[ht_capacity] = 0


@dataclass(frozen=True)
class GroupReductionConfig:
    """Group-reduction settings for :class:`GlobalContactReducer`.

    Attributes:
        shape_group: Per-shape reduction-group ids, each at most ``MAX_GROUP_ID``.
        cell_size: Legacy spatial cell edge [m], or zero for normalized coverage.
        hashtable_capacity: Requested group-table capacity (rounded up to a power of two).
        staging_capacity: Raw primitive and convex contacts staged per frame before reduction.
        group_lower: Fixed body-local group AABB lower bounds for automatic coverage.
        group_upper: Fixed body-local group AABB upper bounds for automatic coverage.
        group_resolution: Normalized voxel resolutions; zero denotes no finite reference grid.
    """

    shape_group: Any
    cell_size: float
    hashtable_capacity: int
    staging_capacity: int
    group_lower: Any = None
    group_upper: Any = None
    group_resolution: Any = None


class GlobalContactReducer:
    """Global contact reduction using hashtable-based tracking.

    This class manages:

    1. A global contact buffer storing contact data (struct of arrays)
    2. A hashtable tracking the best contact per (shape_pair, bin, slot)

    Slot counts depend on the configuration in ``contact_reduction.py``.

    **Hashtable Structure:**

    - Key: ``(shape_a, shape_b, bin_id)`` packed into 64 bits, or with
      ``group_reduction`` ``(group_a, group_b, bin_id, cell)`` (see :func:`make_group_contact_key`)
    - bin_id ``0..NUM_NORMAL_BINS-1``: Normal bins (polyhedron faces)
    - Higher bin_ids: Voxel groups

    **Slot Layout per Normal Bin Entry** (``NUM_SPATIAL_DIRECTIONS + 1`` slots):

    - Slots ``0..NUM_SPATIAL_DIRECTIONS-1``: Spatial direction extremes (depth < beta)
    - Last slot: Maximum depth contact for the bin (unconditional)

    **Slot Layout per Voxel Group Entry** (``NUM_SPATIAL_DIRECTIONS + 1`` slots):

    - Each slot tracks the deepest contact for one voxel in the group
    - ``bin_id = NUM_NORMAL_BINS + (voxel_idx // group_size)``

    **Contact Data Storage:**

    Packed for efficient memory access:

    - position_depth: vec4(position.x, position.y, position.z, depth)
    - normal: vec2(octahedral-encoded unit normal)
    - shape_pairs: vec2i(shape_a, shape_b)
    - contact_area: force-bearing area when penetrating, full face area when speculative
      (optional, per hydroelastic contact)
    - contact_pressure: current face pressure (optional, per hydroelastic contact)

    Attributes:
        capacity: Maximum number of contacts that can be stored
        values_per_key: Number of value slots per hashtable entry (``NUM_SPATIAL_DIRECTIONS + 1``)
        position_depth: vec4 array storing position.xyz and depth
        normal: vec2 array storing octahedral-encoded contact normal
        shape_pairs: vec2i array storing (shape_a, shape_b) per contact
        contact_area: float array storing force-bearing area for penetrating
            contacts and full face area for speculative contacts (for hydroelastic)
        contact_pressure: float array storing current face pressure per contact (for hydroelastic)
        contact_count: Atomic counter for allocated contacts
        hashtable: HashTable for tracking best contacts (keys only)
        ht_values: Values array for hashtable (managed here, not by HashTable)
    """

    def __init__(
        self,
        capacity: int,
        device: str | None = None,
        store_hydroelastic_data: bool = False,
        store_moment_data: bool = False,
        deterministic: bool = False,
        hashtable_size_factor: float = 0.25,
        enable_contact_reclamation: bool = False,
        enable_reduction: bool = True,
        group_reduction: GroupReductionConfig | None = None,
    ):
        """Initialize the global contact reducer.

        Args:
            capacity: Maximum number of contacts to store
            device: Warp device (e.g., "cuda:0", "cpu")
            store_hydroelastic_data: If True, allocate hydroelastic contact and aggregate arrays.
            store_moment_data: If True, allocate moment accumulator arrays for friction
                moment matching. Only needed when ``moment_matching=True``.
            deterministic: If True, use deterministic fingerprint-based tiebreaking
                in contact reduction and replace the pre-prune probe with a
                deterministic variant.
            hashtable_size_factor: Multiplier applied to ``capacity`` when sizing
                the reduction hashtable. Must be positive.
            enable_contact_reclamation: Allocate the reservation-reuse stack used
                by predictive contact reduction.
            enable_reduction: Allocate hashtable values and aggregate arrays.
                Disable when the contact buffer is decoded without reduction.
            group_reduction: Key entries on per-shape reduction groups instead of
                shapes (see :class:`GroupReductionConfig`). ``capacity`` must then
                hold every narrow-phase contact, which is staged before reduction.
        """
        hashtable_size_factor = float(hashtable_size_factor)
        if not hashtable_size_factor > 0.0:
            raise ValueError(f"hashtable_size_factor must be > 0.0, got {hashtable_size_factor}")

        if group_reduction is not None and (store_hydroelastic_data or enable_contact_reclamation):
            raise ValueError("group reduction supports neither hydroelastic data nor contact reclamation")
        # Value kernels take as ``deterministic``: zero for the fast packing, else the contact_id width.
        # Predictive entries reserve packed ID zero for provisional winners, so IDs run from 1 to capacity.
        self.deterministic_packing = 0
        if deterministic:
            # Group values carry no contact ID, so the ID width does not bound the staging buffer.
            self.deterministic_packing = (
                deterministic_contact_id_bits(capacity) if group_reduction is None else int(CONTACT_ID_BITS)
            )
        self.capacity = capacity
        self.device = device
        self.store_hydroelastic_data = store_hydroelastic_data
        self.deterministic = deterministic
        self.hashtable_size_factor = hashtable_size_factor
        self.enable_contact_reclamation = enable_contact_reclamation
        self.enable_reduction = enable_reduction

        self.group_reduction = group_reduction
        self._empty_shape_gap = wp.zeros(0, dtype=float, device=device)
        self.values_per_key = NUM_SPATIAL_DIRECTIONS + 1 if group_reduction is None else GROUP_VALUES_PER_KEY

        # Contact buffer (struct of arrays)
        # ID zero is reserved for provisional winners; real contacts use the
        # remaining ``capacity`` elements with one-based IDs.
        buffer_size = capacity + 1
        self.position_depth = wp.zeros(buffer_size, dtype=wp.vec4, device=device)
        self.normal = wp.zeros(buffer_size, dtype=wp.vec2, device=device)  # Octahedral-encoded normals
        self.shape_pairs = wp.zeros(buffer_size, dtype=wp.vec2i, device=device)
        self.contact_fingerprints = wp.zeros(buffer_size, dtype=wp.int32, device=device)

        # Optional hydroelastic data arrays
        if store_hydroelastic_data:
            self.contact_area = wp.zeros(buffer_size, dtype=wp.float32, device=device)
            self.contact_pressure = wp.zeros(buffer_size, dtype=wp.float32, device=device)
            self.contact_nbin_entry = wp.zeros(buffer_size if enable_reduction else 0, dtype=wp.int32, device=device)
        else:
            self.contact_area = wp.zeros(0, dtype=wp.float32, device=device)
            self.contact_pressure = wp.zeros(0, dtype=wp.float32, device=device)
            self.contact_nbin_entry = wp.zeros(0, dtype=wp.int32, device=device)

        # Generic reduction deduplicates cross-entry winners during export.
        # Hydroelastic reduction intentionally preserves and source-tags them.
        self.exported_flags = wp.zeros(
            0 if store_hydroelastic_data or group_reduction is not None else buffer_size, dtype=wp.int32, device=device
        )

        # Atomic counter for contact allocation
        self.contact_count = wp.zeros(1, dtype=wp.int32, device=device)
        # Atomic bits avoid publishing a linked-list pointer separately from its head.
        if enable_contact_reclamation:
            self.reclaimed_contact_bits = wp.zeros(capacity // 32 + 1, dtype=wp.uint32, device=device)
            self.reclaimed_contact_count = wp.zeros(1, dtype=wp.int32, device=device)
        else:
            self.reclaimed_contact_bits = wp.zeros(0, dtype=wp.uint32, device=device)
            self.reclaimed_contact_count = wp.zeros(0, dtype=wp.int32, device=device)
        # Count failed hashtable inserts (e.g., table full)
        self.ht_insert_failures = wp.zeros(1, dtype=wp.int32, device=device)
        # Count contacts dropped because the contact buffer was full. The reservation in
        # export_contact_to_buffer is rolled back, so contact_count alone never shows the loss.
        self.buffer_overflows = wp.zeros(1, dtype=wp.int32, device=device)

        # Hashtable sizing: keep the historical default at capacity / 4 for
        # memory compatibility, while exposing a factor for dense batched scenes.
        # A full open-addressed table can turn failed inserts into whole-table probes.
        hashtable_size = max(int(capacity * hashtable_size_factor), 1024) if enable_reduction else 1
        if group_reduction is not None:
            hashtable_size = group_reduction.hashtable_capacity
        self.hashtable = HashTable(hashtable_size, device=device)

        # Values array for hashtable - managed here, not by HashTable
        # This is contact-reduction-specific (slot-major layout with values_per_key slots)
        self.ht_values = wp.zeros(
            self.hashtable.capacity * self.values_per_key if enable_reduction else 0,
            dtype=wp.uint64,
            device=device,
        )

        # Aggregate force per hashtable entry (for hydroelastic stiffness calculation)
        # Accumulates sum(area * pressure * normal) for all penetrating contacts per entry
        if store_hydroelastic_data and enable_reduction:
            self.agg_force = wp.zeros(self.hashtable.capacity, dtype=wp.vec3, device=device)
            self.agg_depth_volume = wp.zeros(self.hashtable.capacity, dtype=wp.vec3, device=device)
            self.weighted_pos_sum = wp.zeros(self.hashtable.capacity, dtype=wp.vec3, device=device)
            self.weight_sum = wp.zeros(self.hashtable.capacity, dtype=wp.float32, device=device)
            # Total depth of reduced contacts per normal bin (accumulated from all winning contacts)
            self.total_depth_reduced = wp.zeros(self.hashtable.capacity, dtype=wp.float32, device=device)
            # Total depth-weighted normal of reduced contacts per normal bin
            self.total_normal_reduced = wp.zeros(self.hashtable.capacity, dtype=wp.vec3, device=device)
            # Moment accumulators for moment matching (friction scale adjustment)
            if store_moment_data:
                self.agg_moment_unreduced = wp.zeros(self.hashtable.capacity, dtype=wp.float32, device=device)
                self.agg_moment_reduced = wp.zeros(self.hashtable.capacity, dtype=wp.float32, device=device)
                self.agg_moment2_reduced = wp.zeros(self.hashtable.capacity, dtype=wp.float32, device=device)
            else:
                self.agg_moment_unreduced = wp.zeros(0, dtype=wp.float32, device=device)
                self.agg_moment_reduced = wp.zeros(0, dtype=wp.float32, device=device)
                self.agg_moment2_reduced = wp.zeros(0, dtype=wp.float32, device=device)
        else:
            self.agg_force = wp.zeros(0, dtype=wp.vec3, device=device)
            self.agg_depth_volume = wp.zeros(0, dtype=wp.vec3, device=device)
            self.weighted_pos_sum = wp.zeros(0, dtype=wp.vec3, device=device)
            self.weight_sum = wp.zeros(0, dtype=wp.float32, device=device)
            self.total_depth_reduced = wp.zeros(0, dtype=wp.float32, device=device)
            self.total_normal_reduced = wp.zeros(0, dtype=wp.vec3, device=device)
            self.agg_moment_unreduced = wp.zeros(0, dtype=wp.float32, device=device)
            self.agg_moment_reduced = wp.zeros(0, dtype=wp.float32, device=device)
            self.agg_moment2_reduced = wp.zeros(0, dtype=wp.float32, device=device)

        if group_reduction is not None:
            self.shape_group = wp.array(group_reduction.shape_group, dtype=wp.int32, device=device)
            self.cell_size = float(group_reduction.cell_size)
            self.group_lower = wp.array(group_reduction.group_lower, dtype=wp.vec3, device=device)
            self.group_upper = wp.array(group_reduction.group_upper, dtype=wp.vec3, device=device)
            self.group_resolution = wp.array(group_reduction.group_resolution, dtype=wp.vec3i, device=device)
            self.group_contact_entry = wp.zeros(buffer_size, dtype=wp.int32, device=device)
            self.group_contact_gap = wp.zeros(buffer_size, dtype=wp.float32, device=device)
            self.group_contact_pos2d = wp.zeros(buffer_size, dtype=wp.vec2, device=device)
            self.group_frame_state = wp.zeros(GROUP_FRAME_STATE_COUNT, dtype=wp.int32, device=device)
            self.group_stats = wp.zeros(GROUP_STAT_COUNT, dtype=wp.int64, device=device)
            self.group_fallback = wp.zeros(2, dtype=wp.int32, device=device)
            # Re-checks every discarded contact against its slots; for tests and debugging.
            self.verify = False

    def clear(self):
        """Clear all contacts and reset the reducer (full clear)."""
        self.contact_count.zero_()
        self.reclaimed_contact_bits.zero_()
        self.reclaimed_contact_count.zero_()
        self.ht_insert_failures.zero_()
        self.buffer_overflows.zero_()
        self.hashtable.clear()
        self.ht_values.zero_()

    def clear_active(self):
        """Clear only the active entries (efficient for sparse usage).

        Uses two kernel launches (mirroring ``HashTable.clear_active``):

        1. ``_clear_active_kernel`` clears hashtable keys, values, hydroelastic
           aggregates, and per-step counters (``contact_count``,
           ``ht_insert_failures``, ``buffer_overflows``).
        2. ``_zero_active_count_kernel`` zeroes ``ht_active_slots[ht_capacity]``.

        The second kernel is needed because every thread of the first kernel
        reads ``ht_active_slots[ht_capacity]`` to size its grid-stride loop,
        and CUDA provides no intra-launch grid-wide barrier. Zeroing that slot
        from inside the first kernel would race with threads in
        later-scheduled blocks (or even later-issued warps/lanes under
        independent thread scheduling), causing some entries to be skipped.
        """
        # The clear is a grid-stride loop over the active entries with several
        # scattered stores each, so it needs many resident warps to hide the
        # store latency; the active count is only known on the device, and
        # surplus threads exit immediately.
        num_threads = min(65536, self.hashtable.capacity)

        wp.launch(
            _clear_active_kernel,
            dim=num_threads,
            inputs=[
                self.hashtable.keys,
                self.ht_values,
                self.hashtable.active_slots,
                self.agg_force,
                self.agg_depth_volume,
                self.weighted_pos_sum,
                self.weight_sum,
                self.total_depth_reduced,
                self.total_normal_reduced,
                self.agg_moment_unreduced,
                self.agg_moment_reduced,
                self.agg_moment2_reduced,
                self.contact_count,
                self.reclaimed_contact_bits,
                self.reclaimed_contact_count,
                self.ht_insert_failures,
                self.buffer_overflows,
                self.hashtable.capacity,
                self.values_per_key,
                int(self.group_reduction is not None),
                num_threads,
            ],
            device=self.device,
            record_tape=False,
        )
        # Zero the active-slots count in a separate kernel so the write is
        # ordered (by the CUDA kernel-launch boundary) after every read in
        # `_clear_active_kernel`.
        wp.launch(
            _zero_active_count_kernel,
            dim=1,
            inputs=[self.hashtable.active_slots, self.hashtable.capacity],
            device=self.device,
            record_tape=False,
        )

    def get_data_struct(self) -> GlobalContactReducerData:
        """Get a GlobalContactReducerData struct for passing to kernels.

        Returns:
            A GlobalContactReducerData struct containing all arrays.
        """
        data = GlobalContactReducerData()
        data.position_depth = self.position_depth
        data.normal = self.normal
        data.shape_pairs = self.shape_pairs
        data.contact_count = self.contact_count
        data.exported_flags = self.exported_flags
        data.reclaimed_contact_bits = self.reclaimed_contact_bits
        data.reclaimed_contact_count = self.reclaimed_contact_count
        data.capacity = self.capacity
        data.contact_max = 2**31 - 1
        data.shape_gap = self._empty_shape_gap
        data.contact_fingerprints = self.contact_fingerprints
        data.contact_area = self.contact_area
        data.contact_pressure = self.contact_pressure
        data.contact_nbin_entry = self.contact_nbin_entry
        data.agg_force = self.agg_force
        data.agg_depth_volume = self.agg_depth_volume
        data.weighted_pos_sum = self.weighted_pos_sum
        data.weight_sum = self.weight_sum
        data.total_depth_reduced = self.total_depth_reduced
        data.total_normal_reduced = self.total_normal_reduced
        data.ht_keys = self.hashtable.keys
        data.ht_values = self.ht_values
        data.ht_active_slots = self.hashtable.active_slots
        data.ht_insert_failures = self.ht_insert_failures
        data.buffer_overflows = self.buffer_overflows
        data.ht_capacity = self.hashtable.capacity
        data.ht_values_per_key = self.values_per_key
        data.deterministic = self.deterministic_packing
        return data

    def get_group_data_struct(self, body_q: wp.array, shape_body: wp.array) -> GroupReductionData:
        """Get the :class:`GroupReductionData` for this frame's body poses."""
        data = GroupReductionData()
        data.shape_group = self.shape_group
        data.shape_body = shape_body
        data.body_q = body_q
        data.cell_size = self.cell_size
        data.group_lower = self.group_lower
        data.group_upper = self.group_upper
        data.group_resolution = self.group_resolution
        data.contact_entry = self.group_contact_entry
        data.contact_gap = self.group_contact_gap
        data.contact_pos2d = self.group_contact_pos2d
        data.frame_state = self.group_frame_state
        data.stats = self.group_stats
        data.fallback = self.group_fallback
        data.verify = 1 if self.verify else 0
        return data


@wp.func
def reclaim_contact_id(contact_id: int, reducer_data: GlobalContactReducerData):
    """Mark an unreferenced materialized contact ID as available for reuse."""
    if reducer_data.reclaimed_contact_bits.shape[0] == 0:
        return
    word = contact_id / 32
    mask = wp.uint32(1) << wp.uint32(contact_id % 32)
    old_bits = wp.atomic_or(reducer_data.reclaimed_contact_bits, word, mask)
    # Count only newly set bits so every reservation is backed by a bit.
    if old_bits & mask == wp.uint32(0):
        wp.atomic_add(reducer_data.reclaimed_contact_count, 0, 1)


@wp.func
def _pop_reclaimed_contact_id(reducer_data: GlobalContactReducerData, ticket: int) -> int:
    """Claim a reclaimed contact ID, returning zero when none is available.

    A single bitmap pass can miss bits published behind it, so reserve against
    the count first; a successful reservation guarantees the scan finds a bit.
    """
    while wp.atomic_add(reducer_data.reclaimed_contact_count, 0, -1) <= 0:
        # Other failed pops' transient debits can hide IDs; whoever undoes
        # last sees the true count, so retry while it is positive.
        if wp.atomic_add(reducer_data.reclaimed_contact_count, 0, 1) < 0:
            return 0

    word_count = reducer_data.reclaimed_contact_bits.shape[0]
    word = ticket % word_count
    while True:
        bits = wp.atomic_or(reducer_data.reclaimed_contact_bits, word, wp.uint32(0))
        bit = int(0)
        while bit < 32:
            mask = wp.uint32(1) << wp.uint32(bit)
            if bits & mask != wp.uint32(0):
                keep_mask = ~mask
                old_bits = wp.atomic_and(reducer_data.reclaimed_contact_bits, word, keep_mask)
                if old_bits & mask != wp.uint32(0):
                    return word * 32 + bit
            bit += 1
        word = (word + 1) % word_count


@wp.func
def export_contact_to_buffer(
    shape_a: int,
    shape_b: int,
    position: wp.vec3,
    normal: wp.vec3,
    depth: float,
    fingerprint: int,
    reducer_data: GlobalContactReducerData,
) -> int:
    """Store a contact in the buffer without reduction.

    Args:
        shape_a: First shape index
        shape_b: Second shape index
        position: Contact position in world space
        normal: Contact normal
        depth: Penetration depth (negative = penetrating)
        fingerprint: Deterministic contact identifier (e.g. triangle/edge/vertex index)
        reducer_data: GlobalContactReducerData with all arrays

    Returns:
        Contact ID if successfully stored, -1 if buffer full
    """
    # Prefer fresh IDs so the default path never probes the optional
    # reclamation stack. Once fresh capacity is exhausted, speculative
    # reducers can reuse reservations that lost every slot claim.
    buffer_idx = wp.atomic_add(reducer_data.contact_count, 0, 1)
    if buffer_idx < reducer_data.capacity:
        contact_id = buffer_idx + 1  # ID zero is reserved for provisional winners.
    else:
        contact_id = int(0)
        if reducer_data.reclaimed_contact_bits.shape[0] > 0:
            contact_id = _pop_reclaimed_contact_id(reducer_data, buffer_idx - reducer_data.capacity)
        if contact_id == 0:
            # Undo the reservation because no buffer slot was available.
            wp.atomic_add(reducer_data.contact_count, 0, -1)
            wp.atomic_add(reducer_data.buffer_overflows, 0, 1)
            return -1
        # A successful reuse is not a dropped contact.
        wp.atomic_add(reducer_data.contact_count, 0, -1)
    if reducer_data.exported_flags.shape[0] > 0:
        reducer_data.exported_flags[contact_id] = 0

    # Store contact data (packed into vec4, normal octahedral-encoded into vec2)
    reducer_data.position_depth[contact_id] = wp.vec4(position[0], position[1], position[2], depth)
    reducer_data.normal[contact_id] = encode_oct(normal)
    reducer_data.shape_pairs[contact_id] = wp.vec2i(shape_a, shape_b)
    reducer_data.contact_fingerprints[contact_id] = fingerprint

    return contact_id


@wp.func
def reduce_contact_in_hashtable(
    contact_id: int,
    reducer_data: GlobalContactReducerData,
    beta: float,
    shape_transform: wp.array[wp.transform],
    shape_collision_aabb_lower: wp.array[wp.vec3],
    shape_collision_aabb_upper: wp.array[wp.vec3],
    shape_voxel_resolution: wp.array[wp.vec3i],
):
    """Register a buffered contact in the reduction hashtable.

    Uses single beta threshold for contact reduction with two strategies:

    1. **Normal-binned slots** (``NUM_NORMAL_BINS`` x ``NUM_SPATIAL_DIRECTIONS + 1``):
       - Spatial direction slots for contacts with depth < beta
       - 1 max-depth slot per normal bin (always participates)

    2. **Voxel-based depth slots** (``NUM_VOXEL_DEPTH_SLOTS`` voxels, grouped):
       - Voxels are grouped by ``NUM_SPATIAL_DIRECTIONS + 1``
       - Each slot tracks the deepest contact in that voxel region
       - Provides spatial coverage independent of contact normal

    Args:
        contact_id: Index of contact in buffer
        reducer_data: Reducer data
        beta: Depth threshold (contacts with depth < beta participate in spatial competition)
        shape_transform: Per-shape world transforms (for transforming position to local space)
        shape_collision_aabb_lower: Per-shape local AABB lower bounds
        shape_collision_aabb_upper: Per-shape local AABB upper bounds
        shape_voxel_resolution: Per-shape voxel grid resolution
    """
    # Read contact data from buffer (normal is octahedral-encoded)
    pd = reducer_data.position_depth[contact_id]
    normal = decode_oct(reducer_data.normal[contact_id])
    pair = reducer_data.shape_pairs[contact_id]
    fingerprint = reducer_data.contact_fingerprints[contact_id]

    position = wp.vec3(pd[0], pd[1], pd[2])
    depth = pd[3]
    shape_a = pair[0]  # Mesh shape
    shape_b = pair[1]  # Convex shape

    aabb_lower = shape_collision_aabb_lower[shape_a]
    aabb_upper = shape_collision_aabb_upper[shape_a]

    ht_capacity = reducer_data.ht_capacity

    # === Part 1: Normal-binned reduction (spatial extremes + max-depth per bin) ===
    # Get normal bin from polyhedron face matching
    bin_id = get_slot(normal)

    # Project position to 2D plane of the polyhedron face
    pos_2d = project_point_to_plane(bin_id, position)

    # Key is (shape_a, shape_b, bin_id)
    key = make_contact_key(shape_a, shape_b, bin_id)

    # Find or create the hashtable entry ONCE, then write directly to slots
    entry_idx = hashtable_find_or_insert(key, reducer_data.ht_keys, reducer_data.ht_active_slots)
    if entry_idx >= 0:
        use_beta = depth < beta * wp.length(aabb_upper - aabb_lower)
        for dir_i in range(wp.static(NUM_SPATIAL_DIRECTIONS)):
            if use_beta:
                dir_2d = get_spatial_direction_2d(dir_i)
                score = wp.dot(pos_2d, dir_2d)
                value = make_contact_value(score, fingerprint, contact_id, reducer_data.deterministic)
                slot_id = dir_i
                reduction_update_slot(entry_idx, slot_id, value, reducer_data.ht_values, ht_capacity)

        max_depth_value = make_contact_value(-depth, fingerprint, contact_id, reducer_data.deterministic)
        reduction_update_slot(
            entry_idx, wp.static(NUM_SPATIAL_DIRECTIONS), max_depth_value, reducer_data.ht_values, ht_capacity
        )
    else:
        wp.atomic_add(reducer_data.ht_insert_failures, 0, 1)

    # === Part 2: Voxel-based reduction (deepest contact per voxel) ===
    # Transform contact position from world space to shape_a's local space
    X_shape_ws = shape_transform[shape_a]
    X_ws_shape = wp.transform_inverse(X_shape_ws)
    position_local = wp.transform_point(X_ws_shape, position)

    # Compute voxel index using shape_a's local AABB
    voxel_res = shape_voxel_resolution[shape_a]
    voxel_idx = compute_voxel_index(position_local, aabb_lower, aabb_upper, voxel_res)

    # Clamp voxel index to valid range
    voxel_idx = wp.clamp(voxel_idx, 0, wp.static(NUM_VOXEL_DEPTH_SLOTS - 1))

    voxels_per_group = wp.static(NUM_SPATIAL_DIRECTIONS + 1)
    voxel_group = voxel_idx // voxels_per_group
    voxel_local_slot = voxel_idx % voxels_per_group

    voxel_bin_id = wp.static(NUM_NORMAL_BINS) + voxel_group
    voxel_key = make_contact_key(shape_a, shape_b, voxel_bin_id)

    voxel_entry_idx = hashtable_find_or_insert(voxel_key, reducer_data.ht_keys, reducer_data.ht_active_slots)
    if voxel_entry_idx >= 0:
        # Use -depth so atomic_max selects most penetrating (most negative depth)
        voxel_value = make_contact_value(-depth, fingerprint, contact_id, reducer_data.deterministic)
        reduction_update_slot(voxel_entry_idx, voxel_local_slot, voxel_value, reducer_data.ht_values, ht_capacity)
    else:
        wp.atomic_add(reducer_data.ht_insert_failures, 0, 1)


@wp.func
def export_and_reduce_contact(
    shape_a: int,
    shape_b: int,
    position: wp.vec3,
    normal: wp.vec3,
    depth: float,
    fingerprint: int,
    reducer_data: GlobalContactReducerData,
    beta: float,
    shape_transform: wp.array[wp.transform],
    shape_collision_aabb_lower: wp.array[wp.vec3],
    shape_collision_aabb_upper: wp.array[wp.vec3],
    shape_voxel_resolution: wp.array[wp.vec3i],
) -> int:
    """Export contact to buffer and register in hashtable for reduction."""
    contact_id = export_contact_to_buffer(shape_a, shape_b, position, normal, depth, fingerprint, reducer_data)

    if contact_id >= 0:
        reduce_contact_in_hashtable(
            contact_id,
            reducer_data,
            beta,
            shape_transform,
            shape_collision_aabb_lower,
            shape_collision_aabb_upper,
            shape_voxel_resolution,
        )

    return contact_id


@wp.func
def export_and_reduce_contact_centered(
    shape_a: int,
    shape_b: int,
    position: wp.vec3,
    normal: wp.vec3,
    depth: float,
    fingerprint: int,
    centered_position: wp.vec3,
    X_ws_voxel_shape: wp.transform,
    aabb_lower_voxel: wp.vec3,
    aabb_upper_voxel: wp.vec3,
    voxel_res: wp.vec3i,
    reducer_data: GlobalContactReducerData,
) -> int:
    """Export contact to buffer and register in hashtable matching thread-block behavior.

    Differs from :func:`export_and_reduce_contact` in three ways that match
    the shared-memory reduction used for mesh-mesh contacts:

    - Spatial projection uses *centered_position* (midpoint-centered)
    - Beta threshold is fixed at 0.0001 m (not scale-relative)
    - Voxel grid uses the caller-specified AABB/transform (tri_shape's)

    Pre-prunes contacts by non-atomically reading current slot values before
    allocating a buffer slot. Contacts that cannot beat any existing winner
    are skipped entirely, reducing buffer pressure.

    Args:
        shape_a: First shape index (for hashtable key)
        shape_b: Second shape index (for hashtable key)
        position: World-space contact position (stored in buffer)
        normal: Contact normal (a-to-b)
        depth: Penetration depth
        fingerprint: Deterministic contact identifier (e.g. edge index)
        centered_position: Midpoint-centered position for spatial projection
        X_ws_voxel_shape: World-to-local transform for voxel computation
        aabb_lower_voxel: Local AABB lower for voxel grid
        aabb_upper_voxel: Local AABB upper for voxel grid
        voxel_res: Voxel grid resolution
        reducer_data: Global reducer data
    """
    ht_capacity = reducer_data.ht_capacity
    use_beta = depth < wp.static(BETA_THRESHOLD)

    # === Normal bin: find/create hashtable entry ===
    bin_id = get_slot(normal)
    pos_2d = project_point_to_plane(bin_id, centered_position)
    key = make_contact_key(shape_a, shape_b, bin_id)

    entry_idx = hashtable_find_or_insert(key, reducer_data.ht_keys, reducer_data.ht_active_slots)

    # === Pre-prune normal bin: non-atomic reads ===
    # In deterministic mode we use _make_preprune_probe_det (score + fingerprint +
    # max contact_id) so the prune decision never depends on the non-deterministic
    # contact_id.  In non-deterministic mode we use the cheaper floor probe.
    might_win = False

    if entry_idx >= 0:
        if reducer_data.deterministic != 0:
            max_depth_probe = _make_preprune_probe_det(-depth, fingerprint, reducer_data.deterministic)
        else:
            max_depth_probe = _make_contact_value_fast(-depth, 0, 0)
        if reducer_data.ht_values[wp.static(NUM_SPATIAL_DIRECTIONS) * ht_capacity + entry_idx] < max_depth_probe:
            might_win = True

        if not might_win and use_beta:
            for dir_i in range(wp.static(NUM_SPATIAL_DIRECTIONS)):
                if not might_win:
                    dir_2d = get_spatial_direction_2d(dir_i)
                    score = wp.dot(pos_2d, dir_2d)
                    if reducer_data.deterministic != 0:
                        probe = _make_preprune_probe_det(score, fingerprint, reducer_data.deterministic)
                    else:
                        probe = _make_contact_value_fast(score, 0, 0)
                    if reducer_data.ht_values[dir_i * ht_capacity + entry_idx] < probe:
                        might_win = True

    # === Voxel bin: only look up if normal bin didn't already show a win ===
    position_local = wp.transform_point(X_ws_voxel_shape, position)
    voxel_idx = compute_voxel_index(position_local, aabb_lower_voxel, aabb_upper_voxel, voxel_res)
    voxel_idx = wp.clamp(voxel_idx, 0, wp.static(NUM_VOXEL_DEPTH_SLOTS - 1))

    voxels_per_group = wp.static(NUM_SPATIAL_DIRECTIONS + 1)
    voxel_group = voxel_idx // voxels_per_group
    voxel_local_slot = voxel_idx % voxels_per_group
    voxel_bin_id = wp.static(NUM_NORMAL_BINS) + voxel_group
    voxel_key = make_contact_key(shape_a, shape_b, voxel_bin_id)

    voxel_entry_idx = -1
    if not might_win:
        voxel_entry_idx = hashtable_find_or_insert(voxel_key, reducer_data.ht_keys, reducer_data.ht_active_slots)
        if voxel_entry_idx >= 0:
            if reducer_data.deterministic != 0:
                voxel_probe = _make_preprune_probe_det(-depth, fingerprint, reducer_data.deterministic)
            else:
                voxel_probe = _make_contact_value_fast(-depth, 0, 0)
            if reducer_data.ht_values[voxel_local_slot * ht_capacity + voxel_entry_idx] < voxel_probe:
                might_win = True

    if not might_win:
        return -1

    # === Allocate buffer slot (only for contacts that might win) ===
    contact_id = export_contact_to_buffer(shape_a, shape_b, position, normal, depth, fingerprint, reducer_data)
    if contact_id < 0:
        return -1

    # === Register in hashtable with fingerprint for deterministic tiebreaking ===
    if entry_idx >= 0:
        for dir_i in range(wp.static(NUM_SPATIAL_DIRECTIONS)):
            if use_beta:
                dir_2d = get_spatial_direction_2d(dir_i)
                score = wp.dot(pos_2d, dir_2d)
                value = make_contact_value(score, fingerprint, contact_id, reducer_data.deterministic)
                reduction_update_slot(entry_idx, dir_i, value, reducer_data.ht_values, ht_capacity)

        max_depth_value = make_contact_value(-depth, fingerprint, contact_id, reducer_data.deterministic)
        reduction_update_slot(
            entry_idx, wp.static(NUM_SPATIAL_DIRECTIONS), max_depth_value, reducer_data.ht_values, ht_capacity
        )
    else:
        wp.atomic_add(reducer_data.ht_insert_failures, 0, 1)

    # Deferred voxel entry lookup for contacts that won via normal bin
    if voxel_entry_idx < 0:
        voxel_entry_idx = hashtable_find_or_insert(voxel_key, reducer_data.ht_keys, reducer_data.ht_active_slots)
    if voxel_entry_idx >= 0:
        voxel_value = make_contact_value(-depth, fingerprint, contact_id, reducer_data.deterministic)
        reduction_update_slot(voxel_entry_idx, voxel_local_slot, voxel_value, reducer_data.ht_values, ht_capacity)
    else:
        wp.atomic_add(reducer_data.ht_insert_failures, 0, 1)

    return contact_id


@wp.func
def _export_and_reduce_contact_centered_two_spatial_depths(
    shape_a: int,
    shape_b: int,
    position: wp.vec3,
    normal: wp.vec3,
    depth: float,
    fingerprint: int,
    centered_position: wp.vec3,
    inner_spatial_depth: float,
    use_outer: bool,
    position_local: wp.vec3,
    aabb_lower_voxel: wp.vec3,
    aabb_upper_voxel: wp.vec3,
    voxel_res: wp.vec3i,
    reducer_data: GlobalContactReducerData,
    deterministic: int,
) -> int:
    """Export contact with inner-preferred spatial winners.

    Directional slots accept contacts within the caller's outer bound, but
    contacts inside ``inner_spatial_depth`` always outrank outer contacts.
    Within the same inner/outer tier, the furthest spatial projection wins.
    """
    ht_capacity = reducer_data.ht_capacity
    use_inner = depth < inner_spatial_depth

    if not use_outer:
        return -1

    # === Normal bin: prioritized spatial slots and inner max-depth slot ===
    bin_id = get_slot(normal)
    pos_2d = project_point_to_plane(bin_id, centered_position)
    key = make_contact_key(shape_a, shape_b, bin_id)

    # === Voxel bin: inner depth coverage ===
    voxel_idx = compute_voxel_index(position_local, aabb_lower_voxel, aabb_upper_voxel, voxel_res)
    voxel_idx = wp.clamp(voxel_idx, 0, wp.static(NUM_VOXEL_DEPTH_SLOTS - 1))

    voxels_per_group = wp.static(NUM_SPATIAL_DIRECTIONS + 1)
    voxel_group = voxel_idx // voxels_per_group
    voxel_local_slot = voxel_idx % voxels_per_group
    voxel_bin_id = wp.static(NUM_NORMAL_BINS) + voxel_group
    voxel_key = make_contact_key(shape_a, shape_b, voxel_bin_id)

    # Resolve both keys up front so their probes and the slot reads below can
    # overlap. Missing voxel keys are published only after a contact ID is
    # available; deleting a speculative key after publication would race with
    # concurrent threads that have already found it.
    entry_idx = hashtable_find_or_insert(key, reducer_data.ht_keys, reducer_data.ht_active_slots)
    voxel_entry_idx = -1
    if use_inner:
        voxel_entry_idx = hashtable_find(voxel_key, reducer_data.ht_keys)

    might_win = False
    if entry_idx >= 0:
        # Read every slot before comparing so the loads issue back to back.
        slot_values = replaced_values_vec_type()
        for dir_i in range(wp.static(NUM_SPATIAL_DIRECTIONS + 1)):
            slot_values[dir_i] = reducer_data.ht_values[dir_i * ht_capacity + entry_idx]
        voxel_slot_value = wp.uint64(0)
        if voxel_entry_idx >= 0:
            voxel_slot_value = reducer_data.ht_values[voxel_local_slot * ht_capacity + voxel_entry_idx]

        if use_inner:
            if deterministic != 0:
                max_depth_probe = _make_preprune_probe_det(-depth, fingerprint, deterministic)
            else:
                max_depth_probe = _make_contact_value_fast(-depth, 0, 0)
            if slot_values[wp.static(NUM_SPATIAL_DIRECTIONS)] < max_depth_probe:
                might_win = True
            if voxel_entry_idx >= 0 and voxel_slot_value < max_depth_probe:
                might_win = True
            if voxel_entry_idx < 0:
                might_win = True

        for dir_i in range(wp.static(NUM_SPATIAL_DIRECTIONS)):
            dir_2d = get_spatial_direction_2d(dir_i)
            score = wp.dot(pos_2d, dir_2d)
            probe = make_spatial_preprune_probe(score, use_inner, fingerprint, deterministic)
            if slot_values[dir_i] < probe:
                might_win = True
    else:
        wp.atomic_add(reducer_data.ht_insert_failures, 0, 1)
        if voxel_entry_idx >= 0:
            if deterministic != 0:
                voxel_probe = _make_preprune_probe_det(-depth, fingerprint, deterministic)
            else:
                voxel_probe = _make_contact_value_fast(-depth, 0, 0)
            if reducer_data.ht_values[voxel_local_slot * ht_capacity + voxel_entry_idx] < voxel_probe:
                might_win = True

    if not might_win:
        return -1

    won_mask = int(0)
    replaced_values = replaced_values_vec_type()
    if use_inner and entry_idx >= 0:
        for dir_i in range(wp.static(NUM_SPATIAL_DIRECTIONS)):
            dir_2d = get_spatial_direction_2d(dir_i)
            score = wp.dot(pos_2d, dir_2d)
            provisional_value = make_spatial_contact_value(score, True, fingerprint, 0, deterministic)
            previous_value = reduction_try_update_slot(
                entry_idx, dir_i, provisional_value, reducer_data.ht_values, ht_capacity
            )
            if previous_value < provisional_value:
                won_mask |= 1 << dir_i
                replaced_values[dir_i] = previous_value

        provisional_value = make_contact_value(-depth, fingerprint, 0, deterministic)
        previous_value = reduction_try_update_slot(
            entry_idx,
            wp.static(NUM_SPATIAL_DIRECTIONS),
            provisional_value,
            reducer_data.ht_values,
            ht_capacity,
        )
        if previous_value < provisional_value:
            won_mask |= 1 << wp.static(NUM_SPATIAL_DIRECTIONS)
            replaced_values[wp.static(NUM_SPATIAL_DIRECTIONS)] = previous_value
    elif entry_idx >= 0:
        for dir_i in range(wp.static(NUM_SPATIAL_DIRECTIONS)):
            dir_2d = get_spatial_direction_2d(dir_i)
            score = wp.dot(pos_2d, dir_2d)
            provisional_value = make_spatial_contact_value(score, False, fingerprint, 0, deterministic)
            previous_value = reduction_try_update_slot(
                entry_idx, dir_i, provisional_value, reducer_data.ht_values, ht_capacity
            )
            if previous_value < provisional_value:
                won_mask |= 1 << dir_i
                replaced_values[dir_i] = previous_value

    if use_inner and voxel_entry_idx >= 0:
        provisional_value = make_contact_value(-depth, fingerprint, 0, deterministic)
        previous_value = reduction_try_update_slot(
            voxel_entry_idx, voxel_local_slot, provisional_value, reducer_data.ht_values, ht_capacity
        )
        if previous_value < provisional_value:
            won_mask |= 1 << wp.static(NUM_SPATIAL_DIRECTIONS + 1)
            replaced_values[wp.static(NUM_SPATIAL_DIRECTIONS + 1)] = previous_value

    voxel_entry_missing = use_inner and voxel_entry_idx < 0
    if won_mask == 0 and not voxel_entry_missing:
        return -1

    # Avoid allocating candidates superseded during their own slot updates.
    still_wins = False
    if entry_idx >= 0:
        for dir_i in range(wp.static(NUM_SPATIAL_DIRECTIONS)):
            if not still_wins and (won_mask & (1 << dir_i)) != 0:
                dir_2d = get_spatial_direction_2d(dir_i)
                score = wp.dot(pos_2d, dir_2d)
                provisional_value = make_spatial_contact_value(score, use_inner, fingerprint, 0, deterministic)
                if reducer_data.ht_values[dir_i * ht_capacity + entry_idx] == provisional_value:
                    still_wins = True

        if not still_wins and use_inner and (won_mask & (1 << wp.static(NUM_SPATIAL_DIRECTIONS))) != 0:
            provisional_value = make_contact_value(-depth, fingerprint, 0, deterministic)
            if reducer_data.ht_values[wp.static(NUM_SPATIAL_DIRECTIONS) * ht_capacity + entry_idx] == provisional_value:
                still_wins = True

    if (
        not still_wins
        and use_inner
        and voxel_entry_idx >= 0
        and (won_mask & (1 << wp.static(NUM_SPATIAL_DIRECTIONS + 1))) != 0
    ):
        provisional_value = make_contact_value(-depth, fingerprint, 0, deterministic)
        if reducer_data.ht_values[voxel_local_slot * ht_capacity + voxel_entry_idx] == provisional_value:
            still_wins = True

    # Without a surviving slot win, a contact may still claim the voxel slot of
    # an entry that is not published yet. That claim happens after the contact
    # ID exists, so a losing claimant returns its ID below.
    voxel_only = voxel_entry_missing and not still_wins
    if not still_wins and not voxel_only:
        return -1
    contact_id = export_contact_to_buffer(shape_a, shape_b, position, normal, depth, fingerprint, reducer_data)
    if contact_id < 0:
        if entry_idx >= 0:
            for dir_i in range(wp.static(NUM_SPATIAL_DIRECTIONS)):
                if (won_mask & (1 << dir_i)) != 0:
                    dir_2d = get_spatial_direction_2d(dir_i)
                    score = wp.dot(pos_2d, dir_2d)
                    provisional_value = make_spatial_contact_value(score, use_inner, fingerprint, 0, deterministic)
                    reduction_rollback_slot(
                        entry_idx,
                        dir_i,
                        provisional_value,
                        replaced_values[dir_i],
                        reducer_data.ht_values,
                        ht_capacity,
                    )
            if use_inner and (won_mask & (1 << wp.static(NUM_SPATIAL_DIRECTIONS))) != 0:
                provisional_value = make_contact_value(-depth, fingerprint, 0, deterministic)
                reduction_rollback_slot(
                    entry_idx,
                    wp.static(NUM_SPATIAL_DIRECTIONS),
                    provisional_value,
                    replaced_values[wp.static(NUM_SPATIAL_DIRECTIONS)],
                    reducer_data.ht_values,
                    ht_capacity,
                )
        if use_inner and voxel_entry_idx >= 0 and (won_mask & (1 << wp.static(NUM_SPATIAL_DIRECTIONS + 1))) != 0:
            provisional_value = make_contact_value(-depth, fingerprint, 0, deterministic)
            reduction_rollback_slot(
                voxel_entry_idx,
                voxel_local_slot,
                provisional_value,
                replaced_values[wp.static(NUM_SPATIAL_DIRECTIONS + 1)],
                reducer_data.ht_values,
                ht_capacity,
            )
        return -1

    if use_inner and entry_idx >= 0:
        for dir_i in range(wp.static(NUM_SPATIAL_DIRECTIONS)):
            dir_2d = get_spatial_direction_2d(dir_i)
            score = wp.dot(pos_2d, dir_2d)
            value = make_spatial_contact_value(score, True, fingerprint, contact_id, deterministic)
            reduction_update_slot(entry_idx, dir_i, value, reducer_data.ht_values, ht_capacity)

        max_depth_value = make_contact_value(-depth, fingerprint, contact_id, deterministic)
        reduction_update_slot(
            entry_idx, wp.static(NUM_SPATIAL_DIRECTIONS), max_depth_value, reducer_data.ht_values, ht_capacity
        )
    elif entry_idx >= 0:
        for dir_i in range(wp.static(NUM_SPATIAL_DIRECTIONS)):
            dir_2d = get_spatial_direction_2d(dir_i)
            score = wp.dot(pos_2d, dir_2d)
            value = make_spatial_contact_value(score, False, fingerprint, contact_id, deterministic)
            reduction_update_slot(entry_idx, dir_i, value, reducer_data.ht_values, ht_capacity)

    if use_inner:
        if voxel_entry_idx < 0:
            voxel_entry_idx = hashtable_find_or_insert(voxel_key, reducer_data.ht_keys, reducer_data.ht_active_slots)
        if voxel_entry_idx >= 0:
            voxel_value = make_contact_value(-depth, fingerprint, contact_id, deterministic)
            if voxel_only:
                previous_value = reduction_try_update_slot(
                    voxel_entry_idx,
                    voxel_local_slot,
                    voxel_value,
                    reducer_data.ht_values,
                    ht_capacity,
                )
                if previous_value >= voxel_value:
                    reclaim_contact_id(contact_id, reducer_data)
                    return -1
            else:
                reduction_update_slot(
                    voxel_entry_idx,
                    voxel_local_slot,
                    voxel_value,
                    reducer_data.ht_values,
                    ht_capacity,
                )
        else:
            wp.atomic_add(reducer_data.ht_insert_failures, 0, 1)
            if voxel_only:
                reclaim_contact_id(contact_id, reducer_data)
                return -1

    return contact_id


@wp.func
def export_and_reduce_contact_centered_two_spatial_depths(
    shape_a: int,
    shape_b: int,
    position: wp.vec3,
    normal: wp.vec3,
    depth: float,
    fingerprint: int,
    centered_position: wp.vec3,
    inner_spatial_depth: float,
    outer_spatial_depth: float,
    position_local: wp.vec3,
    aabb_lower_voxel: wp.vec3,
    aabb_upper_voxel: wp.vec3,
    voxel_res: wp.vec3i,
    reducer_data: GlobalContactReducerData,
) -> int:
    """Export a contact using the reduction mode stored in ``reducer_data``."""
    return _export_and_reduce_contact_centered_two_spatial_depths(
        shape_a,
        shape_b,
        position,
        normal,
        depth,
        fingerprint,
        centered_position,
        inner_spatial_depth,
        depth <= outer_spatial_depth,
        position_local,
        aabb_lower_voxel,
        aabb_upper_voxel,
        voxel_res,
        reducer_data,
        reducer_data.deterministic,
    )


@wp.func
def export_and_reduce_predictive_contact(
    shape_a: int,
    shape_b: int,
    position: wp.vec3,
    normal: wp.vec3,
    depth: float,
    surface_offset_sum: float,
    radius_eff_a: float,
    radius_eff_b: float,
    fingerprint: int,
    shape_transform: wp.array[wp.transform],
    shape_linear_velocity: wp.array[wp.vec3],
    shape_angular_velocity: wp.array[wp.vec3],
    collision_update_dt: float,
    max_speculative_extension: float,
    existing_contact_id: int,
    reducer_data: GlobalContactReducerData,
) -> int:
    """Register an exact predictive candidate in a bounded shape-pair manifold.

    Args:
        shape_a: First shape index.
        shape_b: Second shape index.
        position: Contact midpoint in world space [m].
        normal: Contact normal from the first shape to the second.
        depth: Centerline contact distance [m].
        surface_offset_sum: Combined collision margins [m].
        radius_eff_a: Effective radius of the first shape [m].
        radius_eff_b: Effective radius of the second shape [m].
        fingerprint: Deterministic contact identifier.
        shape_transform: World-space shape transforms.
        shape_linear_velocity: Shape-origin linear velocities [m/s].
        shape_angular_velocity: Shape angular velocities [rad/s].
        collision_update_dt: Collision prediction horizon [s].
        max_speculative_extension: Maximum speculative clearance [m].
        existing_contact_id: ``-1`` requests a provisional claim; a positive one-based ID updates an existing
            buffered contact.
        reducer_data: Global contact-reducer storage.
    """
    clearance = depth - surface_offset_sum
    if clearance <= 0.0 or clearance > max_speculative_extension:
        return -1

    contact_normal = wp.normalize(normal)
    point_a = position - contact_normal * (0.5 * depth + radius_eff_a)
    point_b = position + contact_normal * (0.5 * depth + radius_eff_b)
    closing_speed = compute_contact_approach_speed(
        shape_a,
        shape_b,
        point_a,
        point_b,
        contact_normal,
        shape_transform,
        shape_linear_velocity,
        shape_angular_velocity,
    )
    if closing_speed <= 0.0 or clearance > closing_speed * collision_update_dt:
        return -1

    key = make_contact_key(shape_a, shape_b, wp.static(PREDICTIVE_BIN_ID))
    entry_idx = hashtable_find_or_insert(key, reducer_data.ht_keys, reducer_data.ht_active_slots)
    if entry_idx < 0:
        wp.atomic_add(reducer_data.ht_insert_failures, 0, 1)
        return -1

    clearance_score = -clearance
    impact_time_score = collision_update_dt - clearance / closing_speed
    shard_hash = wp.uint32(fingerprint)
    shard_hash = shard_hash ^ (shard_hash >> wp.uint32(16))
    shard_hash = shard_hash * wp.uint32(0x7FEB352D)
    shard_hash = shard_hash ^ (shard_hash >> wp.uint32(15))
    shard_hash = shard_hash * ((wp.uint32(0x846C) << wp.uint32(16)) | wp.uint32(0xA68B))
    shard_hash = shard_hash ^ (shard_hash >> wp.uint32(16))
    clearance_slot = int(shard_hash % wp.uint32(wp.static(NUM_SPATIAL_DIRECTIONS)))
    ht_capacity = reducer_data.ht_capacity
    clearance_idx = clearance_slot * ht_capacity + entry_idx
    impact_time_idx = wp.static(NUM_SPATIAL_DIRECTIONS) * ht_capacity + entry_idx

    # ID zero is reserved so provisional winners can be claimed atomically
    # before allocating buffer storage.
    contact_id = existing_contact_id
    if contact_id >= 0:
        clearance_value = make_contact_value(clearance_score, fingerprint, contact_id, reducer_data.deterministic)
        impact_time_value = make_contact_value(impact_time_score, fingerprint, contact_id, reducer_data.deterministic)
        reduction_update_slot(entry_idx, clearance_slot, clearance_value, reducer_data.ht_values, ht_capacity)
        reduction_update_slot(
            entry_idx,
            wp.static(NUM_SPATIAL_DIRECTIONS),
            impact_time_value,
            reducer_data.ht_values,
            ht_capacity,
        )
        if (
            reducer_data.ht_values[clearance_idx] == clearance_value
            or reducer_data.ht_values[impact_time_idx] == impact_time_value
        ):
            return contact_id
        return -1

    provisional_clearance_value = make_contact_value(clearance_score, fingerprint, 0, reducer_data.deterministic)
    provisional_impact_time_value = make_contact_value(impact_time_score, fingerprint, 0, reducer_data.deterministic)
    previous_clearance_value = reduction_try_update_slot(
        entry_idx, clearance_slot, provisional_clearance_value, reducer_data.ht_values, ht_capacity
    )
    previous_impact_time_value = reduction_try_update_slot(
        entry_idx,
        wp.static(NUM_SPATIAL_DIRECTIONS),
        provisional_impact_time_value,
        reducer_data.ht_values,
        ht_capacity,
    )
    clearance_won = previous_clearance_value < provisional_clearance_value
    impact_time_won = previous_impact_time_value < provisional_impact_time_value
    if clearance_won:
        clearance_won = reducer_data.ht_values[clearance_idx] == provisional_clearance_value
    if impact_time_won:
        impact_time_won = reducer_data.ht_values[impact_time_idx] == provisional_impact_time_value
    if not clearance_won and not impact_time_won:
        return -1

    contact_id = export_contact_to_buffer(shape_a, shape_b, position, contact_normal, depth, fingerprint, reducer_data)
    if contact_id < 0:
        if clearance_won:
            reduction_rollback_slot(
                entry_idx,
                clearance_slot,
                provisional_clearance_value,
                previous_clearance_value,
                reducer_data.ht_values,
                ht_capacity,
            )
        if impact_time_won:
            reduction_rollback_slot(
                entry_idx,
                wp.static(NUM_SPATIAL_DIRECTIONS),
                provisional_impact_time_value,
                previous_impact_time_value,
                reducer_data.ht_values,
                ht_capacity,
            )
        return -1

    retained = bool(False)
    if clearance_won:
        clearance_value = make_contact_value(clearance_score, fingerprint, contact_id, reducer_data.deterministic)
        if reduction_finalize_slot(
            entry_idx,
            clearance_slot,
            provisional_clearance_value,
            clearance_value,
            reducer_data.ht_values,
            ht_capacity,
        ):
            retained = True
    if impact_time_won:
        impact_time_value = make_contact_value(impact_time_score, fingerprint, contact_id, reducer_data.deterministic)
        if reduction_finalize_slot(
            entry_idx,
            wp.static(NUM_SPATIAL_DIRECTIONS),
            provisional_impact_time_value,
            impact_time_value,
            reducer_data.ht_values,
            ht_capacity,
        ):
            retained = True
    if retained:
        return contact_id
    reclaim_contact_id(contact_id, reducer_data)
    return -1


@wp.kernel(enable_backward=False)
def reduce_buffered_contacts_kernel(
    reducer_data: GlobalContactReducerData,
    shape_transform: wp.array[wp.transform],
    shape_collision_aabb_lower: wp.array[wp.vec3],
    shape_collision_aabb_upper: wp.array[wp.vec3],
    shape_voxel_resolution: wp.array[wp.vec3i],
    total_num_threads: int,
):
    """Register buffered contacts in the hashtable for reduction.

    Uses the fixed BETA_THRESHOLD (0.1mm) for spatial competition.
    Contacts with depth < beta participate in spatial extreme competition.
    """
    tid = wp.tid()

    # Get total number of contacts written
    num_contacts = reducer_data.contact_count[0]

    # Early exit if no contacts (fast path for empty work)
    if num_contacts == 0:
        return

    # Cap at capacity
    num_contacts = wp.min(num_contacts, reducer_data.capacity)

    # Grid stride loop over contacts
    for i in range(tid, num_contacts, total_num_threads):
        reduce_contact_in_hashtable(
            i + 1,
            reducer_data,
            wp.static(BETA_THRESHOLD),
            shape_transform,
            shape_collision_aabb_lower,
            shape_collision_aabb_upper,
            shape_voxel_resolution,
        )


@wp.kernel(enable_backward=False)
def reduce_buffered_contacts_speculative_kernel(
    reducer_data: GlobalContactReducerData,
    shape_types: wp.array[int],
    shape_data: wp.array[wp.vec4],
    shape_gap: wp.array[float],
    shape_transform: wp.array[wp.transform],
    shape_linear_velocity: wp.array[wp.vec3],
    shape_angular_velocity: wp.array[wp.vec3],
    shape_collision_aabb_lower: wp.array[wp.vec3],
    shape_collision_aabb_upper: wp.array[wp.vec3],
    shape_voxel_resolution: wp.array[wp.vec3i],
    collision_update_dt: float,
    max_speculative_extension: float,
    total_num_threads: int,
):
    """Reduce buffered contacts and retain an exact predictive manifold per pair."""
    tid = wp.tid()
    num_contacts = wp.min(reducer_data.contact_count[0], reducer_data.capacity)
    for i in range(tid, num_contacts, total_num_threads):
        contact_id = i + 1
        pair = reducer_data.shape_pairs[contact_id]
        shape_a = pair[0]
        shape_b = pair[1]
        pd = reducer_data.position_depth[contact_id]
        radius_eff_a = compute_effective_radius(shape_types[shape_a], shape_data[shape_a])
        radius_eff_b = compute_effective_radius(shape_types[shape_b], shape_data[shape_b])
        surface_offset_sum = shape_data[shape_a][3] + shape_data[shape_b][3]
        clearance = pd[3] - surface_offset_sum
        base_gap_sum = shape_gap[shape_a] + shape_gap[shape_b]
        if clearance <= base_gap_sum:
            reduce_contact_in_hashtable(
                contact_id,
                reducer_data,
                wp.static(BETA_THRESHOLD),
                shape_transform,
                shape_collision_aabb_lower,
                shape_collision_aabb_upper,
                shape_voxel_resolution,
            )
        else:
            export_and_reduce_predictive_contact(
                shape_a,
                shape_b,
                wp.vec3(pd[0], pd[1], pd[2]),
                decode_oct(reducer_data.normal[contact_id]),
                pd[3],
                surface_offset_sum,
                radius_eff_a,
                radius_eff_b,
                reducer_data.contact_fingerprints[contact_id],
                shape_transform,
                shape_linear_velocity,
                shape_angular_velocity,
                collision_update_dt,
                max_speculative_extension,
                contact_id,
                reducer_data,
            )


# =============================================================================
# Helper functions for contact unpacking and writing
# =============================================================================


@wp.func
def unpack_contact(
    contact_id: int,
    position_depth: wp.array[wp.vec4],
    normal: wp.array[wp.vec2],
):
    """Unpack contact data from the buffer.

    Normal is stored as octahedral-encoded vec2 and decoded back to vec3.

    Args:
        contact_id: Index into the contact buffer
        position_depth: Contact buffer for position.xyz + depth
        normal: Contact buffer for octahedral-encoded normal

    Returns:
        Tuple of (position, normal, depth)
    """
    pd = position_depth[contact_id]
    n = decode_oct(normal[contact_id])

    position = wp.vec3(pd[0], pd[1], pd[2])
    depth = pd[3]

    return position, n, depth


@wp.func
def write_contact_to_reducer(
    contact_data: Any,  # ContactData struct
    reducer_data: GlobalContactReducerData,
    output_index: int,  # Unused, kept for API compatibility with write_contact_simple
):
    """Writer function that stores contacts in GlobalContactReducer for reduction.

    This follows the same signature as write_contact_simple in narrow_phase.py,
    so it can be used with create_compute_gjk_mpr_contacts and other contact
    generation functions.

    Note: Beta threshold is applied later in create_reduce_buffered_contacts_kernel,
    not at write time. This reduces register pressure on contact generation kernels.

    Args:
        contact_data: ContactData struct from contact computation
        reducer_data: GlobalContactReducerData struct with all reducer arrays
        output_index: Unused, kept for API compatibility
    """
    # Extract contact info from ContactData
    position = contact_data.contact_point_center
    normal = contact_data.contact_normal_a_to_b
    depth = contact_data.contact_distance
    shape_a = contact_data.shape_a
    shape_b = contact_data.shape_b

    # Store contact ONLY (registration to hashtable happens in a separate kernel)
    # This reduces register pressure on the contact generation kernel
    export_contact_to_buffer(
        shape_a=shape_a,
        shape_b=shape_b,
        position=position,
        normal=normal,
        depth=depth,
        fingerprint=contact_data.sort_sub_key,
        reducer_data=reducer_data,
    )


# =============================================================================
# Group reduction
# =============================================================================
# With ``group_reduction`` the reducer keys entries on per-shape reduction groups
# instead of shapes: a dynamic shape's group is its body plus an exact material
# signature, a static shape is its own group. The contacts it reduces are all
# staged first, and an entry is ``(group_a, group_b, normal bin, spatial cell)`` with
# one slot per scan direction over all contacts, the deepest contact, and one
# slot per scan direction over touching contacts (separation <= 0). Slot values
# carry no contact ID: each staged contact finds out whether it won by comparing
# its own packed values against the slots, so the kept set is a function of
# contact geometry only and the staging buffer has no ID-width limit.

GROUP_ID_BITS = 23
MAX_GROUP_ID = (1 << GROUP_ID_BITS) - 1
# Cells are two signed 6-bit coordinates measured from the pair's reference
# body: +/-31 cells, beyond which a coordinate clamps to the border cell.
GROUP_CELL_COORD_BITS = 6
GROUP_CELL_COORD_MAX = (1 << (GROUP_CELL_COORD_BITS - 1)) - 1
GROUP_DEEPEST_SLOT = NUM_SPATIAL_DIRECTIONS
GROUP_TOUCHING_SLOT_OFFSET = NUM_SPATIAL_DIRECTIONS + 1
GROUP_SHALLOWEST_SLOT = 2 * NUM_SPATIAL_DIRECTIONS + 1
GROUP_VALUES_PER_KEY = GROUP_SHALLOWEST_SLOT + 1
# Relative to the finite collider group's extent, above float32 reconstruction
# noise in flat-patch probes. Varying-depth cells conservatively keep their rows.
GROUP_DEPTH_TOLERANCE = 1.0e-5
# A probe chain this long means the table is saturated for this frame; the whole
# frame then writes its staged contacts unreduced, so scheduling never picks which groups fit.
GROUP_PROBE_BUDGET = 128

# Staged-contact markers in ``GroupReductionData.contact_entry``.
GROUP_ENTRY_REJECTED = -2  # beyond the contact gap: never written
GROUP_ENTRY_UNREGISTERED = -1  # probe budget exhausted: kept by the frame fallback
GROUP_ENTRY_PASSTHROUGH = -3  # no finite reference grid or outside its fixed bounds

# ``GroupReductionData.frame_state`` fields; ``finish_group_frame_kernel`` zeroes them for the next frame.
GROUP_FRAME_FALLBACK = 0
# Admitted contacts are the staged ones less the rejected; kept ones are what the
# export added to the writer's count. Neither takes a per-contact atomic.
GROUP_FRAME_REJECTED = 1
GROUP_FRAME_OUTPUT_BASE = 2
GROUP_FRAME_PROBE_FAILURES = 3
GROUP_FRAME_CELL_CLAMPS = 4
GROUP_FRAME_OUTRANKED = 5
GROUP_FRAME_COVERAGE_FALLBACK = 6
GROUP_FRAME_STATE_COUNT = 7

# ``GroupReductionData.stats`` (int64, whole-run) fields.
GROUP_STAT_TOTAL_FRAMES = 0
GROUP_STAT_SUM_CONTACTS_IN = 1
GROUP_STAT_SUM_CONTACTS_KEPT = 2
GROUP_STAT_MAX_CONTACTS_IN = 3
GROUP_STAT_MAX_CONTACTS_KEPT = 4
GROUP_STAT_MAX_ENTRIES = 5
GROUP_STAT_PROBE_FAILURES = 6
GROUP_STAT_FALLBACK_FRAMES = 7
GROUP_STAT_CELL_CLAMP_EVENTS = 8
GROUP_STAT_OUTRANKED_DISCARDS = 9
GROUP_STAT_INPUT_OVERFLOW_FRAMES = 10
GROUP_STAT_COVERAGE_FALLBACK_CONTACTS = 11
GROUP_STAT_COUNT = 12


@wp.struct
class GroupReductionData:
    """Per-shape groups, grouping frame and per-contact caches for group reduction."""

    shape_group: wp.array[wp.int32]
    shape_body: wp.array[wp.int32]
    body_q: wp.array[wp.transform]
    cell_size: float
    group_lower: wp.array[wp.vec3]
    group_upper: wp.array[wp.vec3]
    group_resolution: wp.array[wp.vec3i]
    # Indexed by staged contact ID.
    contact_entry: wp.array[wp.int32]
    contact_gap: wp.array[wp.float32]
    contact_pos2d: wp.array[wp.vec2]
    frame_state: wp.array[wp.int32]
    stats: wp.array[wp.int64]
    # [0] this pass skipped reduction; [1] the saturation warning was printed.
    fallback: wp.array[wp.int32]
    verify: int


@wp.func
def make_group_contact_key(group_a: int, group_b: int, bin_id: int, cx: int, cy: int) -> wp.uint64:
    """Pack ``(group_a, group_b, normal bin, cell)`` into 63 bits.

    Layout: ``[62:40] group_a | [39:17] group_b | [16:12] bin | [11:6] cx | [5:0] cy``.
    """
    ux = wp.uint64(wp.clamp(cx, -GROUP_CELL_COORD_MAX, GROUP_CELL_COORD_MAX) + GROUP_CELL_COORD_MAX)
    uy = wp.uint64(wp.clamp(cy, -GROUP_CELL_COORD_MAX, GROUP_CELL_COORD_MAX) + GROUP_CELL_COORD_MAX)
    return (
        (wp.uint64(group_a) << wp.uint64(40))
        | (wp.uint64(group_b) << wp.uint64(17))
        | ((wp.uint64(bin_id) & wp.uint64(0x1F)) << wp.uint64(12))
        | (ux << wp.uint64(6))
        | uy
    )


@wp.func
def _group_pos_key(pos_2d: wp.vec2, cell_size: float) -> wp.uint64:
    """Quantize a face-plane position within its cell to a 31-bit, never-zero tie-break key.

    Each axis uses 15 bits within a cell; positions closer than one quantum share a key, and
    contacts in a clamped border cell (counted by ``cell_clamp_events``) can share one too.
    """
    ux = pos_2d[0] / cell_size
    uy = pos_2d[1] / cell_size
    bound = float(GROUP_CELL_COORD_MAX)
    # Offset from the packed cell's center; clamp in float so the conversion cannot overflow.
    lx = ux - wp.clamp(wp.floor(ux + 0.5), -bound, bound)
    ly = uy - wp.clamp(wp.floor(uy + 0.5), -bound, bound)
    qx = wp.int32(wp.clamp(wp.floor(lx * 32768.0), -16384.0, 16383.0)) + 16384
    qy = wp.int32(wp.clamp(wp.floor(ly * 32768.0), -16384.0, 16383.0)) + 16384
    return (wp.uint64(qx) << wp.uint64(16)) | (wp.uint64(qy) << wp.uint64(1)) | wp.uint64(1)


@wp.func
def _group_value(score: float, pos_key: wp.uint64, normalized: bool = False) -> wp.uint64:
    """Pack ``(score, position key)`` so ``atomic_max`` ranks by score, then position."""
    if normalized:
        score = wp.round(score * 1048576.0) / 1048576.0
    return (wp.uint64(float_flip(score)) << wp.uint64(31)) | pos_key


@wp.func
def _group_slot(entry_idx: int, slot: int) -> int:
    """Entry-major slot address: one entry's 13 slots share cache lines."""
    return entry_idx * wp.static(GROUP_VALUES_PER_KEY) + slot


@wp.func
def _group_update_slot(entry_idx: int, slot: int, value: wp.uint64, values: wp.array[wp.uint64]):
    """``atomic_max`` a group slot, skipping the atomic when the slot already holds a larger value."""
    idx = _group_slot(entry_idx, slot)
    if values[idx] < value:
        wp.atomic_max(values, idx, value)


@wp.func
def _group_find_or_insert(key: wp.uint64, keys: wp.array[wp.uint64], active_slots: wp.array[wp.int32]) -> int:
    """``hashtable_find_or_insert`` limited to ``GROUP_PROBE_BUDGET`` probes."""
    capacity = keys.shape[0]
    capacity_mask = capacity - 1
    idx = _hashtable_hash(key, capacity_mask)
    for _i in range(wp.static(GROUP_PROBE_BUDGET)):
        stored_key = keys[idx]
        if stored_key == key:
            return idx
        if stored_key == HASHTABLE_EMPTY_KEY:
            old_key = wp.atomic_cas(keys, idx, HASHTABLE_EMPTY_KEY, key)
            if old_key == HASHTABLE_EMPTY_KEY:
                active_idx = wp.atomic_add(active_slots, capacity, 1)
                if active_idx < capacity:
                    active_slots[active_idx] = idx
                return idx
            elif old_key == key:
                return idx
        idx = (idx + 1) & capacity_mask
    return -1


@wp.func
def stage_contact_in_reducer(
    contact_data: Any,
    reducer_data: GlobalContactReducerData,
    output_index: int,
):
    """Writer that stages a contact for group reduction, at ``output_index`` when one was reserved.

    Reserved indices come from ``reducer_data.contact_count``, as do the ones
    :func:`export_contact_to_buffer` allocates, so both share one staging range.
    """
    if output_index < 0:
        export_contact_to_buffer(
            shape_a=contact_data.shape_a,
            shape_b=contact_data.shape_b,
            position=contact_data.contact_point_center,
            normal=contact_data.contact_normal_a_to_b,
            depth=contact_data.contact_distance,
            fingerprint=contact_data.sort_sub_key,
            reducer_data=reducer_data,
        )
        return
    if output_index >= reducer_data.capacity:
        wp.atomic_add(reducer_data.buffer_overflows, 0, 1)
        return
    contact_id = output_index + 1  # ID zero is reserved.
    pos = contact_data.contact_point_center
    reducer_data.position_depth[contact_id] = wp.vec4(pos[0], pos[1], pos[2], contact_data.contact_distance)
    reducer_data.normal[contact_id] = encode_oct(contact_data.contact_normal_a_to_b)
    reducer_data.shape_pairs[contact_id] = wp.vec2i(contact_data.shape_a, contact_data.shape_b)
    reducer_data.contact_fingerprints[contact_id] = contact_data.sort_sub_key


@wp.func
def _staged_contact_data(
    contact_id: int,
    reducer_data: GlobalContactReducerData,
    shape_types: wp.array[int],
    shape_data: wp.array[wp.vec4],
    shape_gap: wp.array[float],
) -> ContactData:
    """Rebuild the writer's ``ContactData`` for a staged contact."""
    position, contact_normal, depth = unpack_contact(contact_id, reducer_data.position_depth, reducer_data.normal)
    pair = reducer_data.shape_pairs[contact_id]
    shape_a = pair[0]
    shape_b = pair[1]
    contact_data = ContactData()
    contact_data.contact_point_center = position
    contact_data.contact_normal_a_to_b = contact_normal
    contact_data.contact_distance = depth
    contact_data.radius_eff_a = compute_effective_radius(shape_types[shape_a], shape_data[shape_a])
    contact_data.radius_eff_b = compute_effective_radius(shape_types[shape_b], shape_data[shape_b])
    contact_data.margin_a = shape_data[shape_a][3]
    contact_data.margin_b = shape_data[shape_b][3]
    contact_data.shape_a = shape_a
    contact_data.shape_b = shape_b
    contact_data.gap_sum = shape_gap[shape_a] + shape_gap[shape_b]
    contact_data.sort_sub_key = reducer_data.contact_fingerprints[contact_id]
    return contact_data


@wp.func
def _register_group_contact(
    contact_id: int,
    reducer_data: GlobalContactReducerData,
    group_data: GroupReductionData,
    shape_types: wp.array[int],
    shape_data: wp.array[wp.vec4],
    shape_gap: wp.array[float],
    shape_transform: wp.array[wp.transform],
    shape_linear_velocity: wp.array[wp.vec3],
    shape_angular_velocity: wp.array[wp.vec3],
    collision_update_dt: float,
    max_speculative_extension: float,
    speculative: int,
):
    """Admit a staged contact as the writer would, then enter it into every slot of its group."""
    contact_data = _staged_contact_data(contact_id, reducer_data, shape_types, shape_data, shape_gap)
    n = contact_data.contact_normal_a_to_b
    # The writer's separation: centerline distance less both margins.
    gap = contact_data.contact_distance - contact_data.margin_a - contact_data.margin_b
    admitted = gap <= contact_data.gap_sum
    if speculative != 0:
        admitted = contact_passes_speculative_gap_check(
            contact_data,
            shape_transform,
            shape_linear_velocity,
            shape_angular_velocity,
            collision_update_dt,
            max_speculative_extension,
        )
    if not admitted:
        group_data.contact_entry[contact_id] = wp.static(GROUP_ENTRY_REJECTED)
        wp.atomic_add(group_data.frame_state, wp.static(GROUP_FRAME_REJECTED), 1)
        return

    s0 = contact_data.shape_a
    s1 = contact_data.shape_b
    # Midpoint of the two effective surfaces the solver sees.
    center = contact_data.contact_point_center + n * (0.5 * (contact_data.margin_a - contact_data.margin_b))
    g0 = group_data.shape_group[s0]
    g1 = group_data.shape_group[s1]
    ga = wp.min(g0, g1)
    gb = wp.max(g0, g1)
    # One patch can arrive with both endpoint orders; bin it by a canonical normal.
    n_group = n
    if g1 < g0:
        n_group = -n

    # Cells are measured from the pair's lowest-indexed dynamic body, so the
    # origin is shared by every contact of the pair.
    b0 = group_data.shape_body[s0]
    b1 = group_data.shape_body[s1]
    ref = wp.vec3(0.0, 0.0, 0.0)
    if b0 >= 0 and (b1 < 0 or b0 <= b1):
        ref = wp.transform_get_translation(group_data.body_q[b0])
    elif b1 >= 0:
        ref = wp.transform_get_translation(group_data.body_q[b1])

    bin_id = get_slot(n_group)
    pos_2d = project_point_to_plane(bin_id, center - ref)
    # Explicit cell sizes retain the legacy projected grid. Automatic coverage
    # uses the same fixed-budget body-local voxel mapping as SDF reduction.
    bound = float(GROUP_CELL_COORD_MAX + 1)
    cx = int(0)
    cy = int(0)
    if group_data.cell_size > 0.0:
        cx = wp.int32(wp.clamp(wp.floor(pos_2d[0] / group_data.cell_size + 0.5), -bound, bound))
        cy = wp.int32(wp.clamp(wp.floor(pos_2d[1] / group_data.cell_size + 0.5), -bound, bound))
        if wp.abs(cx) > GROUP_CELL_COORD_MAX or wp.abs(cy) > GROUP_CELL_COORD_MAX:
            wp.atomic_add(group_data.frame_state, wp.static(GROUP_FRAME_CELL_CLAMPS), 1)
    else:
        reference_group = int(-1)
        reference_body = int(-1)
        extent = float(wp.inf)
        # The smaller finite dynamic group supplies the grid, never an infinite
        # ground plane. Group order makes equal-size choices deterministic.
        for endpoint in range(2):
            group = ga
            if endpoint == 1:
                group = gb
            body = b0
            if group != g0:
                body = b1
            if body >= 0 and group_data.group_resolution[group][0] > 0:
                size = group_data.group_upper[group] - group_data.group_lower[group]
                candidate_extent = wp.max(size[0], wp.max(size[1], size[2]))
                if candidate_extent > 0.0 and candidate_extent < extent:
                    reference_group = group
                    reference_body = body
                    extent = candidate_extent
        if reference_group < 0:
            group_data.contact_entry[contact_id] = wp.static(GROUP_ENTRY_PASSTHROUGH)
            return
        pose = group_data.body_q[reference_body]
        # Bin the reference body's surface witness, rather than the midpoint
        # in empty space between speculative contacts. Otherwise a hovering
        # foot falls outside its own bounds and cannot be reduced at all.
        witness = center - n * (0.5 * gap)
        if reference_body == b1:
            witness = center + n * (0.5 * gap)
        local = wp.transform_point(wp.transform_inverse(pose), witness)
        lower = group_data.group_lower[reference_group]
        upper = group_data.group_upper[reference_group]
        relative = (local - 0.5 * (lower + upper)) / extent
        tolerance = wp.static(GROUP_DEPTH_TOLERANCE) * extent
        # Speculative witnesses may lie outside the fixed body bounds. Keeping
        # them is conservative and avoids clamping distinct regions together.
        if (wp.min(local - lower) < -tolerance) or (wp.min(upper - local) < -tolerance):
            group_data.contact_entry[contact_id] = wp.static(GROUP_ENTRY_PASSTHROUGH)
            return
        voxel = compute_voxel_index(local, lower, upper, group_data.group_resolution[reference_group])
        cx = voxel % 32
        cy = voxel / 32
        pos_2d = project_point_to_plane(bin_id, wp.transform_vector(pose, relative))
        # Match the position-key quantum before tie-breaking coincident contacts.
        pos_2d = wp.vec2(wp.round(pos_2d[0] * 16384.0), wp.round(pos_2d[1] * 16384.0)) / 16384.0
        gap = gap / extent
        # Keep near-contact and speculative layers independent, as the SDF
        # reducer does for its support and clearance representatives. Otherwise
        # a remote speculative layer forces a flat touching patch to pass through.
        if gap > wp.static(GROUP_DEPTH_TOLERANCE):
            cy = cy + 4
    key = make_group_contact_key(ga, gb, bin_id, cx, cy)
    entry_idx = _group_find_or_insert(key, reducer_data.ht_keys, reducer_data.ht_active_slots)
    group_data.contact_entry[contact_id] = entry_idx
    if entry_idx < 0:
        group_data.frame_state[wp.static(GROUP_FRAME_FALLBACK)] = 1
        wp.atomic_add(group_data.frame_state, wp.static(GROUP_FRAME_PROBE_FAILURES), 1)
        return
    group_data.contact_gap[contact_id] = gap
    group_data.contact_pos2d[contact_id] = pos_2d

    values = reducer_data.ht_values
    key_scale = group_data.cell_size
    if key_scale == 0.0:
        key_scale = 2.0
    pos_key = _group_pos_key(pos_2d, key_scale)
    normalized = group_data.cell_size == 0.0
    _group_update_slot(entry_idx, wp.static(GROUP_DEEPEST_SLOT), _group_value(-gap, pos_key, normalized), values)
    if group_data.cell_size == 0.0:
        _group_update_slot(entry_idx, wp.static(GROUP_SHALLOWEST_SLOT), _group_value(gap, pos_key, normalized), values)
    for dir_i in range(wp.static(NUM_SPATIAL_DIRECTIONS)):
        value = _group_value(wp.dot(pos_2d, get_spatial_direction_2d(dir_i)), pos_key, normalized)
        _group_update_slot(entry_idx, dir_i, value, values)
        if gap <= 0.0:
            _group_update_slot(entry_idx, wp.static(GROUP_TOUCHING_SLOT_OFFSET) + dir_i, value, values)


@wp.kernel(enable_backward=False)
def register_group_contacts_kernel(
    reducer_data: GlobalContactReducerData,
    group_data: GroupReductionData,
    shape_types: wp.array[int],
    shape_data: wp.array[wp.vec4],
    shape_gap: wp.array[float],
    shape_transform: wp.array[wp.transform],
    shape_linear_velocity: wp.array[wp.vec3],
    shape_angular_velocity: wp.array[wp.vec3],
    collision_update_dt: float,
    max_speculative_extension: float,
    speculative: int,
    output_count: wp.array[int],
    total_num_threads: int,
):
    """Enter every staged contact into the slots of its group.

    Also records the writer's count, which only the group export changes from here on.
    """
    tid = wp.tid()
    if tid == 0:
        group_data.frame_state[wp.static(GROUP_FRAME_OUTPUT_BASE)] = output_count[0]
    num_contacts = wp.min(reducer_data.contact_count[0], reducer_data.capacity)
    for i in range(tid, num_contacts, total_num_threads):
        _register_group_contact(
            i + 1,
            reducer_data,
            group_data,
            shape_types,
            shape_data,
            shape_gap,
            shape_transform,
            shape_linear_velocity,
            shape_angular_velocity,
            collision_update_dt,
            max_speculative_extension,
            speculative,
        )


@wp.func
def _group_contact_won(
    contact_id: int,
    reducer_data: GlobalContactReducerData,
    group_data: GroupReductionData,
) -> bool:
    """Whether one of the values a registered contact submitted won its slot."""
    entry_idx = group_data.contact_entry[contact_id]
    values = reducer_data.ht_values
    gap = group_data.contact_gap[contact_id]
    pos_2d = group_data.contact_pos2d[contact_id]
    key_scale = group_data.cell_size
    if key_scale == 0.0:
        key_scale = 2.0
    pos_key = _group_pos_key(pos_2d, key_scale)
    deepest = values[_group_slot(entry_idx, wp.static(GROUP_DEEPEST_SLOT))]
    if group_data.cell_size == 0.0:
        shallowest = values[_group_slot(entry_idx, wp.static(GROUP_SHALLOWEST_SLOT))]
        if shallowest != wp.uint64(0):
            min_gap = -float_unflip(wp.uint32(deepest >> wp.uint64(31)))
            max_gap = float_unflip(wp.uint32(shallowest >> wp.uint64(31)))
            if max_gap - min_gap > wp.static(GROUP_DEPTH_TOLERANCE):
                wp.atomic_add(group_data.frame_state, wp.static(GROUP_FRAME_COVERAGE_FALLBACK), 1)
                return True
    normalized = group_data.cell_size == 0.0
    my_depth = _group_value(-gap, pos_key, normalized)
    won = deepest == my_depth
    beaten = my_depth > deepest
    for dir_i in range(wp.static(NUM_SPATIAL_DIRECTIONS)):
        value = _group_value(wp.dot(pos_2d, get_spatial_direction_2d(dir_i)), pos_key, normalized)
        slot_value = values[_group_slot(entry_idx, dir_i)]
        if slot_value == value:
            won = True
        elif value > slot_value:
            beaten = True
        if gap <= 0.0:
            touch_value = values[_group_slot(entry_idx, wp.static(GROUP_TOUCHING_SLOT_OFFSET) + dir_i)]
            if touch_value == value:
                won = True
            elif value > touch_value:
                beaten = True
    if group_data.verify != 0 and not won and beaten:
        # A discarded contact out-ranks a recorded winner: an update was lost.
        wp.atomic_add(group_data.frame_state, wp.static(GROUP_FRAME_OUTRANKED), 1)
    return won


@lru_cache
def create_export_group_contacts_kernel(writer_func: Any):
    """Create the kernel that writes every staged contact that won a slot of its group."""

    kernel_module = f"export_group_contacts_{writer_func.__name__}"
    wp.set_module_options(WARP_DETERMINISM_OFF, module=kernel_module)

    @wp.kernel(enable_backward=False, module=kernel_module)
    def export_group_contacts_kernel(
        reducer_data: GlobalContactReducerData,
        group_data: GroupReductionData,
        shape_types: wp.array[int],
        shape_data: wp.array[wp.vec4],
        shape_gap: wp.array[float],
        writer_data: Any,
        total_num_threads: int,
    ):
        tid = wp.tid()
        num_contacts = wp.min(reducer_data.contact_count[0], reducer_data.capacity)
        keep_all = group_data.frame_state[wp.static(GROUP_FRAME_FALLBACK)] != 0
        for i in range(tid, num_contacts, total_num_threads):
            contact_id = i + 1
            entry_idx = group_data.contact_entry[contact_id]
            if entry_idx == wp.static(GROUP_ENTRY_REJECTED):
                continue
            keep = keep_all or entry_idx == wp.static(GROUP_ENTRY_PASSTHROUGH)
            if entry_idx >= 0:
                won = _group_contact_won(contact_id, reducer_data, group_data)
                keep = keep or won
            if keep:
                contact_data = _staged_contact_data(contact_id, reducer_data, shape_types, shape_data, shape_gap)
                writer_func(contact_data, writer_data, -1)

    return export_group_contacts_kernel


@wp.kernel(enable_backward=False)
def finish_group_frame_kernel(
    group_data: GroupReductionData,
    reducer_data: GlobalContactReducerData,
    output_count: wp.array[int],
):
    """Fold this frame's group-reduction counters into the whole-run statistics."""
    frame = group_data.frame_state
    stats = group_data.stats
    staged = wp.min(reducer_data.contact_count[0], reducer_data.capacity)
    contacts_in = wp.int64(staged - frame[wp.static(GROUP_FRAME_REJECTED)])
    contacts_kept = wp.int64(output_count[0] - frame[wp.static(GROUP_FRAME_OUTPUT_BASE)])
    ht_active_slots = reducer_data.ht_active_slots
    ht_capacity = reducer_data.ht_capacity
    buffer_overflows = reducer_data.buffer_overflows
    stats[wp.static(GROUP_STAT_TOTAL_FRAMES)] = stats[wp.static(GROUP_STAT_TOTAL_FRAMES)] + wp.int64(1)
    stats[wp.static(GROUP_STAT_SUM_CONTACTS_IN)] = stats[wp.static(GROUP_STAT_SUM_CONTACTS_IN)] + contacts_in
    stats[wp.static(GROUP_STAT_SUM_CONTACTS_KEPT)] = stats[wp.static(GROUP_STAT_SUM_CONTACTS_KEPT)] + contacts_kept
    stats[wp.static(GROUP_STAT_MAX_CONTACTS_IN)] = wp.max(stats[wp.static(GROUP_STAT_MAX_CONTACTS_IN)], contacts_in)
    stats[wp.static(GROUP_STAT_MAX_CONTACTS_KEPT)] = wp.max(
        stats[wp.static(GROUP_STAT_MAX_CONTACTS_KEPT)], contacts_kept
    )
    stats[wp.static(GROUP_STAT_MAX_ENTRIES)] = wp.max(
        stats[wp.static(GROUP_STAT_MAX_ENTRIES)], wp.int64(ht_active_slots[ht_capacity])
    )
    stats[wp.static(GROUP_STAT_PROBE_FAILURES)] = stats[wp.static(GROUP_STAT_PROBE_FAILURES)] + wp.int64(
        frame[wp.static(GROUP_FRAME_PROBE_FAILURES)]
    )
    stats[wp.static(GROUP_STAT_FALLBACK_FRAMES)] = stats[wp.static(GROUP_STAT_FALLBACK_FRAMES)] + wp.int64(
        frame[wp.static(GROUP_FRAME_FALLBACK)]
    )
    stats[wp.static(GROUP_STAT_CELL_CLAMP_EVENTS)] = stats[wp.static(GROUP_STAT_CELL_CLAMP_EVENTS)] + wp.int64(
        frame[wp.static(GROUP_FRAME_CELL_CLAMPS)]
    )
    stats[wp.static(GROUP_STAT_OUTRANKED_DISCARDS)] = stats[wp.static(GROUP_STAT_OUTRANKED_DISCARDS)] + wp.int64(
        frame[wp.static(GROUP_FRAME_OUTRANKED)]
    )
    stats[wp.static(GROUP_STAT_COVERAGE_FALLBACK_CONTACTS)] += wp.int64(frame[wp.static(GROUP_FRAME_COVERAGE_FALLBACK)])
    if buffer_overflows[0] > 0:
        stats[wp.static(GROUP_STAT_INPUT_OVERFLOW_FRAMES)] = stats[
            wp.static(GROUP_STAT_INPUT_OVERFLOW_FRAMES)
        ] + wp.int64(1)
    fell_back = frame[wp.static(GROUP_FRAME_FALLBACK)]
    group_data.fallback[0] = fell_back
    if fell_back != 0 and group_data.fallback[1] == 0:
        group_data.fallback[1] = 1
        wp.printf(
            "Warning: body-pair contact reduction table saturated (%d of %d entries); the frame writes its "
            "staged contacts unreduced. Increase BodyPairReductionConfig.hashtable_size_factor.\n",
            ht_active_slots[ht_capacity],
            ht_capacity,
        )
    for i in range(wp.static(GROUP_FRAME_STATE_COUNT)):
        frame[i] = 0


@wp.func
def _roundoff_duplicate_bit_for_slot_pair(
    pair_idx: int,
    entry_idx: int,
    ht_capacity: int,
    ht_values: wp.array[wp.uint64],
    position_depth: wp.array[wp.vec4],
    normal: wp.array[wp.vec2],
    contact_fingerprints: wp.array[wp.int32],
    deterministic: int,
) -> int:
    """Return the slot bit to suppress for one pair, or zero."""
    slot_b = int(1)
    while pair_idx >= slot_b:
        pair_idx = pair_idx - slot_b
        slot_b = slot_b + 1
    slot_a = pair_idx

    value_a = ht_values[slot_a * ht_capacity + entry_idx]
    value_b = ht_values[slot_b * ht_capacity + entry_idx]
    if value_a == wp.uint64(0) or value_b == wp.uint64(0):
        return 0

    contact_a = unpack_contact_id(value_a, deterministic)
    contact_b = unpack_contact_id(value_b, deterministic)
    if contact_a == contact_b:
        return 0
    if not _contacts_are_numerically_equivalent(contact_a, contact_b, position_depth, normal):
        return 0

    if contact_fingerprints[contact_b] < contact_fingerprints[contact_a]:
        return 1 << slot_a
    return 1 << slot_b


@lru_cache
def create_export_reduced_contacts_kernel(writer_func: Any):
    """Create a tiled kernel that exports globally reduced contacts.

    One thread block processes each active hashtable entry. Its first 21 lanes
    compare the seven possible winner pairs in parallel, preserving the
    lower-fingerprint representative for roundoff-equivalent geometry. CUDA
    lanes export the seven surviving slots concurrently in fast mode and the
    CPU streams them serially from lane zero. Deterministic mode only marks them
    in ``exported_flags`` for :func:`create_export_marked_contacts_kernel`.
    """
    _module = f"export_reduced_contacts_{writer_func.__name__}"

    @wp.func
    def export_contact_id(
        contact_id: int,
        position_depth: wp.array[wp.vec4],
        normal: wp.array[wp.vec2],
        shape_pairs: wp.array[wp.vec2i],
        contact_fingerprints: wp.array[wp.int32],
        exported_flags: wp.array[wp.int32],
        shape_types: wp.array[int],
        shape_data: wp.array[wp.vec4],
        shape_gap: wp.array[float],
        writer_data: Any,
    ):
        old_flag = wp.atomic_add(exported_flags, contact_id, 1)
        if old_flag > 0:
            return

        position, contact_normal, depth = unpack_contact(contact_id, position_depth, normal)
        pair = shape_pairs[contact_id]
        shape_a = pair[0]
        shape_b = pair[1]
        margin_offset_a = shape_data[shape_a][3]
        margin_offset_b = shape_data[shape_b][3]
        radius_eff_a = compute_effective_radius(shape_types[shape_a], shape_data[shape_a])
        radius_eff_b = compute_effective_radius(shape_types[shape_b], shape_data[shape_b])
        gap_sum = shape_gap[shape_a] + shape_gap[shape_b]

        contact_data = ContactData()
        contact_data.contact_point_center = position
        contact_data.contact_normal_a_to_b = contact_normal
        contact_data.contact_distance = depth
        contact_data.radius_eff_a = radius_eff_a
        contact_data.radius_eff_b = radius_eff_b
        contact_data.margin_a = margin_offset_a
        contact_data.margin_b = margin_offset_b
        contact_data.shape_a = shape_a
        contact_data.shape_b = shape_b
        contact_data.gap_sum = gap_sum
        contact_data.sort_sub_key = contact_fingerprints[contact_id]
        writer_func(contact_data, writer_data, -1)

    wp.set_module_options(WARP_DETERMINISM_OFF, module=_module)

    @wp.kernel(enable_backward=False, module=_module)
    def export_reduced_contacts_kernel(
        ht_keys: wp.array[wp.uint64],
        ht_values: wp.array[wp.uint64],
        ht_active_slots: wp.array[wp.int32],
        position_depth: wp.array[wp.vec4],
        normal: wp.array[wp.vec2],
        shape_pairs: wp.array[wp.vec2i],
        contact_fingerprints: wp.array[wp.int32],
        exported_flags: wp.array[wp.int32],
        shape_types: wp.array[int],
        shape_data: wp.array[wp.vec4],
        shape_gap: wp.array[float],
        writer_data: Any,
        total_num_blocks: int,
        parallel_pairs: int,
        deterministic: int,
    ):
        block_id, lane = wp.tid()
        ht_capacity = ht_keys.shape[0]
        num_active = ht_active_slots[ht_capacity]
        duplicate_bits = wp.tile_zeros(shape=wp.static(EXPORT_REDUCED_CONTACTS_BLOCK_DIM), dtype=int, storage="shared")

        for active_idx in range(block_id, num_active, total_num_blocks):
            entry_idx = ht_active_slots[active_idx]
            duplicate_bit = int(0)

            if parallel_pairs != 0:
                if lane < wp.static(PAIRS_PER_KEY):
                    duplicate_bit = _roundoff_duplicate_bit_for_slot_pair(
                        lane,
                        entry_idx,
                        ht_capacity,
                        ht_values,
                        position_depth,
                        normal,
                        contact_fingerprints,
                        deterministic,
                    )
            elif lane == 0:
                for pair_idx in range(wp.static(PAIRS_PER_KEY)):
                    duplicate_bit = duplicate_bit | _roundoff_duplicate_bit_for_slot_pair(
                        pair_idx,
                        entry_idx,
                        ht_capacity,
                        ht_values,
                        position_depth,
                        normal,
                        contact_fingerprints,
                        deterministic,
                    )

            wp.tile_scatter_masked(duplicate_bits, lane, duplicate_bit, True)
            duplicate_mask = wp.tile_reduce(wp.bit_or, duplicate_bits)[0]

            if parallel_pairs != 0 and deterministic == 0:
                if lane < wp.static(VALUES_PER_KEY) and duplicate_mask & (1 << lane) == 0:
                    value = ht_values[lane * ht_capacity + entry_idx]
                    if value != wp.uint64(0):
                        contact_id = unpack_contact_id(value, deterministic)
                        if contact_id != 0:
                            export_contact_id(
                                contact_id,
                                position_depth,
                                normal,
                                shape_pairs,
                                contact_fingerprints,
                                exported_flags,
                                shape_types,
                                shape_data,
                                shape_gap,
                                writer_data,
                            )
            elif lane == 0:
                for slot in range(wp.static(VALUES_PER_KEY)):
                    if duplicate_mask & (1 << slot) != 0:
                        continue
                    value = ht_values[slot * ht_capacity + entry_idx]
                    if value == wp.uint64(0):
                        continue

                    contact_id = unpack_contact_id(value, deterministic)
                    if contact_id == 0:
                        continue
                    if deterministic != 0:
                        # Slots race for a contact and their inlined writers may round differently.
                        wp.atomic_max(exported_flags, contact_id, 1)
                        continue
                    # The global flag also suppresses repeated winners within
                    # this entry, so no per-entry ID list is needed.
                    export_contact_id(
                        contact_id,
                        position_depth,
                        normal,
                        shape_pairs,
                        contact_fingerprints,
                        exported_flags,
                        shape_types,
                        shape_data,
                        shape_gap,
                        writer_data,
                    )

            # Clear cooperatively so lane 0 finishes exporting before any warp
            # can reuse the shared tile for the next active entry.
            wp.tile_scatter_masked(duplicate_bits, lane, int(0), True)

    return export_reduced_contacts_kernel


def create_export_marked_contacts_kernel(writer_func: Any):
    """Create the kernel that writes every contact the deterministic reduced export marked."""

    kernel_module = f"export_marked_contacts_{writer_func.__name__}"
    wp.set_module_options(WARP_DETERMINISM_OFF, module=kernel_module)

    @wp.kernel(enable_backward=False, module=kernel_module)
    def export_marked_contacts_kernel(
        reducer_data: GlobalContactReducerData,
        shape_types: wp.array[int],
        shape_data: wp.array[wp.vec4],
        shape_gap: wp.array[float],
        writer_data: Any,
        total_num_threads: int,
    ):
        tid = wp.tid()
        num_contacts = wp.min(reducer_data.contact_count[0], reducer_data.capacity)
        for i in range(tid, num_contacts, total_num_threads):
            contact_id = i + 1
            if reducer_data.exported_flags[contact_id] != 0:
                contact_data = _staged_contact_data(contact_id, reducer_data, shape_types, shape_data, shape_gap)
                writer_func(contact_data, writer_data, -1)

    return export_marked_contacts_kernel


@lru_cache
def create_mesh_triangle_contacts_to_reducer_kernel(*, enable_heightfields: bool):
    """Create a triangle contact kernel with heightfield recovery only when needed."""
    penetration_refiner = (
        create_triangle_prism_penetration_refiner(support_map_accelerated) if enable_heightfields else None
    )

    @wp.kernel(enable_backward=False, module="unique", module_options=WARP_DETERMINISM_OFF)
    def mesh_triangle_contacts_to_reducer_kernel(
        shape_types: wp.array[int],
        shape_data: wp.array[wp.vec4],
        shape_transform: wp.array[wp.transform],
        shape_source: wp.array[wp.handle],
        shape_support_data: wp.array[wp.vec4i],
        support_lut: wp.array[int],
        support_vertex_offsets: wp.array[int],
        support_neighbors: wp.array[int],
        shape_interior_point: wp.array[wp.vec3],
        shape_gap: wp.array[float],
        shape_heightfield_index: wp.array[wp.int32],
        heightfield_data: wp.array[HeightfieldData],
        heightfield_elevations: wp.array[wp.float32],
        triangle_pairs: wp.array[wp.vec3i],
        triangle_pairs_count: wp.array[int],
        triangle_pair_indices: wp.array[int],
        heightfield_recovery: wp.array[HeightfieldRecovery],
        reducer_data: GlobalContactReducerData,
        total_num_threads: int,
    ):
        """Process mesh/heightfield-triangle contacts and store them in GlobalContactReducer.

        This kernel processes triangle pairs (mesh-or-hfield shape, convex-shape, triangle_index)
        and computes contacts using exact sphere-triangle geometry or GJK/MPR, storing results
        in the GlobalContactReducer for subsequent reduction and export.

        Uses grid stride loop over triangle pairs.
        """
        tid = wp.tid()

        num_triangle_pairs = triangle_pairs_count[0]

        for i in range(tid, num_triangle_pairs, total_num_threads):
            if i >= triangle_pairs.shape[0]:
                break

            triple = triangle_pairs[i]
            shape_a = triple[0]  # Mesh or heightfield shape
            shape_b = triple[1]  # Convex shape
            tri_idx = triple[2]

            type_a = shape_types[shape_a]

            if wp.static(enable_heightfields):
                if type_a == GeoType.HFIELD:
                    # Heightfield triangle
                    hfd = heightfield_data[shape_heightfield_index[shape_a]]
                    X_ws_a = shape_transform[shape_a]
                    shape_data_a, v0_world = get_triangle_shape_from_heightfield(
                        hfd, heightfield_elevations, X_ws_a, tri_idx
                    )
                else:
                    # Mesh triangle (mesh_id already validated by midphase)
                    mesh_id_a = shape_source[shape_a]
                    scale_data_a = shape_data[shape_a]
                    mesh_scale_a = wp.vec3(scale_data_a[0], scale_data_a[1], scale_data_a[2])
                    X_ws_a = shape_transform[shape_a]
                    shape_data_a, v0_world = get_triangle_shape_from_mesh(mesh_id_a, mesh_scale_a, X_ws_a, tri_idx)
                    shape_data_a.smooth_edges = triangle_smooth_edges(
                        shape_support_data, support_neighbors, shape_a, tri_idx, mesh_scale_a
                    )

            else:
                # Mesh triangle (mesh_id already validated by midphase)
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
            quat_a = wp.quat_identity()
            is_heightfield = False
            if wp.static(enable_heightfields):
                is_heightfield = type_a == GeoType.HFIELD
                if is_heightfield:
                    quat_a = wp.transform_get_rotation(shape_transform[shape_a])

            # Mesh triangles were back-face culled in the midphase against an
            # interior point of the convex shape. TRIANGLE_PRISM (heightfields)
            # stays one-sided through its extruded support function.

            # Extract margin offset for shape A (signed distance padding)
            margin_offset_a = shape_data[shape_a][3]

            # Use additive per-shape contact gap for detection threshold
            gap_a = shape_gap[shape_a]
            gap_b = shape_gap[shape_b]
            gap_sum = gap_a + gap_b

            # Heightfields use extruded triangle prisms to keep contacts one-sided near
            # cell boundaries, so their sphere contacts must retain the generic path.
            if shape_data_b.shape_type == GeoType.SPHERE and not is_heightfield:
                tri_a = pos_a
                tri_b = pos_a + shape_data_a.scale
                tri_c = pos_a + shape_data_a.auxiliary
                surface_normal = wp.cross(tri_b - tri_a, tri_c - tri_a)
                normal_length_sq = wp.length_sq(surface_normal)
                closest = closest_point_on_triangle(pos_b, tri_a, tri_b, tri_c)
                sphere_radius = shape_data_b.scale[0]

                contact_distance, contact_position, contact_normal = collide_sphere_sphere(
                    closest, 0.0, pos_b, sphere_radius
                )
                if wp.length_sq(pos_b - closest) < 1.0e-24 and normal_length_sq > 1.0e-24:
                    contact_normal = surface_normal / wp.sqrt(normal_length_sq)
                    contact_position = pos_b - 0.5 * sphere_radius * contact_normal

                on_seam, face = triangle_seam_normal(shape_data_a, closest - pos_a, contact_normal, pos_b - pos_a)
                if on_seam:
                    # Only the triangle under the center owns a sphere's face
                    # contact. Depth alone cannot detect a small overhang.
                    if not triangle_contains_projection(
                        shape_data_a, pos_b - pos_a, triangle_witness_tolerance(closest - pos_a)
                    ):
                        continue
                    contact_normal = face
                    contact_distance = wp.dot(pos_b - closest, face) - sphere_radius
                    contact_position = pos_b - (sphere_radius + 0.5 * contact_distance) * contact_normal
                if contact_distance < gap_sum + margin_offset_a + margin_offset_b:
                    contact_data = ContactData()
                    contact_data.contact_point_center = contact_position
                    contact_data.contact_normal_a_to_b = contact_normal
                    contact_data.contact_distance = contact_distance
                    contact_data.radius_eff_a = 0.0
                    contact_data.radius_eff_b = sphere_radius
                    contact_data.margin_a = margin_offset_a
                    contact_data.margin_b = margin_offset_b
                    contact_data.shape_a = shape_a
                    contact_data.shape_b = shape_b
                    contact_data.gap_sum = gap_sum
                    contact_data.sort_sub_key = (tri_idx << 1) | 1
                    write_contact_to_reducer(contact_data, reducer_data, -1)
                continue

            data_provider = AcceleratedSupportMapDataProvider()
            data_provider.shape_support_data = shape_support_data
            data_provider.support_neighbors = support_neighbors
            data_provider.support_lut = support_lut
            data_provider.support_vertex_offsets = support_vertex_offsets
            if wp.static(enable_heightfields):
                if type_a == GeoType.HFIELD and wp.static(
                    create_heightfield_recovery(support_map_accelerated, write_contact_to_reducer)
                )(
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
                    reducer_data,
                ):
                    continue
            wp.static(
                create_compute_gjk_mpr_contacts(
                    write_contact_to_reducer,
                    support_func=support_map_accelerated,
                    use_precomputed_center=True,
                    penetration_refiner=penetration_refiner,
                    resolve_triangle_seams=True,
                )
            )(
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
                reducer_data,
                (tri_idx << 1) | 1,
            )

    return mesh_triangle_contacts_to_reducer_kernel
