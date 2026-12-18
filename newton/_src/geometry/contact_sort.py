# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Deterministic contact sorting via radix sort on per-contact keys.

Provides the machinery to reorder contact arrays into a canonical,
deterministic order after the narrow-phase collision pipeline has
written contacts in GPU-scheduling-dependent order.

The sort always operates over the full pre-allocated buffer (for CUDA
graph capture compatibility).  Unused slots beyond ``contact_count``
are filled with ``0x7FFFFFFFFFFFFFFF`` so they sort to the end.
"""

from __future__ import annotations

import numpy as np
import warp as wp

from ..core.types import Devicelike
from .contact_data import make_contact_sort_key_with_bits
from .types import GeoType
from .utils import WARP_DETERMINISM_OFF

# Collision kernels follow the ``deterministic`` argument of the collision pipeline, not Warp's deterministic
# option, which rejects some of them.
wp.set_module_options(WARP_DETERMINISM_OFF)

# Sentinel key for unused contact slots.  ``radix_sort_pairs`` treats
# keys as signed int64, so ``0x7FFF…`` (max positive int64) sorts last.
SORT_KEY_SENTINEL = wp.constant(wp.int64(0x7FFFFFFFFFFFFFFF))

# -----------------------------------------------------------------------
# Structs + fused backup/gather kernels for the two contact layouts.
#
# Each layout has ONE struct holding both the live arrays and their
# scratch-buffer counterparts, plus two kernels:
#   _backup_*  — copies only active contacts into the scratch buffers
#   _gather_*  — permuted write-back from scratch into the live arrays
# This replaces the previous N x wp.copy + N x kernel-launch pattern
# with 2 kernel launches total (backup + gather) regardless of how
# many arrays are being sorted.
# -----------------------------------------------------------------------


@wp.struct
class _SimpleContactArrays:
    """Live + scratch arrays for the simplified narrow-phase contact layout."""

    pair: wp.array[wp.vec2i]
    position: wp.array[wp.vec3]
    normal: wp.array[wp.vec3]
    penetration: wp.array[float]
    tangent: wp.array[wp.vec3]
    match_index: wp.array[wp.int32]
    pair_buf: wp.array[wp.vec2i]
    position_buf: wp.array[wp.vec3]
    normal_buf: wp.array[wp.vec3]
    penetration_buf: wp.array[float]
    tangent_buf: wp.array[wp.vec3]
    match_index_buf: wp.array[wp.int32]
    has_tangent: int
    has_match_index: int


@wp.kernel(enable_backward=False)
def _backup_simple_kernel(
    data: _SimpleContactArrays,
    count: wp.array[int],
    sort_keys_src: wp.array[wp.int64],
    sort_keys_dst: wp.array[wp.int64],
    sort_indices: wp.array[wp.int32],
):
    """Prepare sort keys and copy active contacts into scratch buffers."""
    i = wp.tid()
    sort_indices[i] = wp.int32(i)
    if i >= count[0]:
        sort_keys_dst[i] = SORT_KEY_SENTINEL
        return
    sort_keys_dst[i] = sort_keys_src[i]
    data.pair_buf[i] = data.pair[i]
    data.position_buf[i] = data.position[i]
    data.normal_buf[i] = data.normal[i]
    data.penetration_buf[i] = data.penetration[i]
    if data.has_tangent != 0:
        data.tangent_buf[i] = data.tangent[i]
    if data.has_match_index != 0:
        data.match_index_buf[i] = data.match_index[i]


@wp.kernel(enable_backward=False)
def _gather_simple_kernel(data: _SimpleContactArrays, perm: wp.array[wp.int32], count: wp.array[int]):
    """Permuted write-back from scratch into live arrays."""
    i = wp.tid()
    if i >= count[0]:
        return
    p = perm[i]
    data.pair[i] = data.pair_buf[p]
    data.position[i] = data.position_buf[p]
    data.normal[i] = data.normal_buf[p]
    data.penetration[i] = data.penetration_buf[p]
    if data.has_tangent != 0:
        data.tangent[i] = data.tangent_buf[p]
    if data.has_match_index != 0:
        data.match_index[i] = data.match_index_buf[p]


@wp.struct
class _FullContactArrays:
    """Live + scratch arrays for the full CollisionPipeline contact layout."""

    shape0: wp.array[wp.int32]
    shape1: wp.array[wp.int32]
    point0: wp.array[wp.vec3]
    point1: wp.array[wp.vec3]
    offset0: wp.array[wp.vec3]
    offset1: wp.array[wp.vec3]
    normal: wp.array[wp.vec3]
    margin0: wp.array[float]
    margin1: wp.array[float]
    tids: wp.array[wp.int32]
    stiffness: wp.array[float]
    damping: wp.array[float]
    friction: wp.array[float]
    match_index: wp.array[wp.int32]
    shape0_buf: wp.array[wp.int32]
    shape1_buf: wp.array[wp.int32]
    point0_buf: wp.array[wp.vec3]
    point1_buf: wp.array[wp.vec3]
    offset0_buf: wp.array[wp.vec3]
    offset1_buf: wp.array[wp.vec3]
    normal_buf: wp.array[wp.vec3]
    margin0_buf: wp.array[float]
    margin1_buf: wp.array[float]
    tids_buf: wp.array[wp.int32]
    stiffness_buf: wp.array[float]
    damping_buf: wp.array[float]
    friction_buf: wp.array[float]
    match_index_buf: wp.array[wp.int32]
    has_shape_props: int
    has_match_index: int


@wp.kernel(enable_backward=False)
def _backup_full_kernel(
    data: _FullContactArrays,
    count: wp.array[int],
    sort_keys_src: wp.array[wp.int64],
    sort_keys_dst: wp.array[wp.int64],
    sort_indices: wp.array[wp.int32],
):
    """Prepare sort keys and copy active contacts into scratch buffers."""
    i = wp.tid()
    sort_indices[i] = wp.int32(i)
    if i >= count[0]:
        sort_keys_dst[i] = SORT_KEY_SENTINEL
        return
    sort_keys_dst[i] = sort_keys_src[i]
    data.shape0_buf[i] = data.shape0[i]
    data.shape1_buf[i] = data.shape1[i]
    data.point0_buf[i] = data.point0[i]
    data.point1_buf[i] = data.point1[i]
    data.offset0_buf[i] = data.offset0[i]
    data.offset1_buf[i] = data.offset1[i]
    data.normal_buf[i] = data.normal[i]
    data.margin0_buf[i] = data.margin0[i]
    data.margin1_buf[i] = data.margin1[i]
    data.tids_buf[i] = data.tids[i]
    if data.has_shape_props != 0:
        data.stiffness_buf[i] = data.stiffness[i]
        data.damping_buf[i] = data.damping[i]
        data.friction_buf[i] = data.friction[i]
    if data.has_match_index != 0:
        data.match_index_buf[i] = data.match_index[i]


@wp.func
def _gather_full(data: _FullContactArrays, i: int, p: int):
    data.shape0[i] = data.shape0_buf[p]
    data.shape1[i] = data.shape1_buf[p]
    data.point0[i] = data.point0_buf[p]
    data.point1[i] = data.point1_buf[p]
    data.offset0[i] = data.offset0_buf[p]
    data.offset1[i] = data.offset1_buf[p]
    data.normal[i] = data.normal_buf[p]
    data.margin0[i] = data.margin0_buf[p]
    data.margin1[i] = data.margin1_buf[p]
    data.tids[i] = data.tids_buf[p]
    if data.has_shape_props != 0:
        data.stiffness[i] = data.stiffness_buf[p]
        data.damping[i] = data.damping_buf[p]
        data.friction[i] = data.friction_buf[p]
    if data.has_match_index != 0:
        data.match_index[i] = data.match_index_buf[p]


@wp.kernel(enable_backward=False)
def _gather_full_kernel(data: _FullContactArrays, perm: wp.array[wp.int32], count: wp.array[int]):
    """Permuted write-back from scratch into live arrays."""
    i = wp.tid()
    if i >= count[0]:
        return
    _gather_full(data, i, perm[i])


# -----------------------------------------------------------------------
# Second sort pass for models whose shape indices don't fit in the packed key.
#
# The writers then store only the per-pair sub-key.  The first radix pass
# orders contacts by sub-key; a second stable pass on a ``(shape_a, shape_b)``
# pair key built from the backed-up shape columns gives the same order as one
# sort on the packed ``(shape_a, shape_b, sub_key)`` key would.
# -----------------------------------------------------------------------


@wp.func
def _make_pair_key(shape_a: wp.int32, shape_b: wp.int32, shape_index_bits: int) -> wp.int64:
    return (wp.int64(shape_a) << wp.int64(shape_index_bits)) | wp.int64(shape_b)


@wp.kernel(enable_backward=False)
def _pair_keys_from_pairs_kernel(
    pair_buf: wp.array[wp.vec2i],
    count: wp.array[int],
    first_pass_perm: wp.array[wp.int32],
    shape_index_bits: int,
    pair_keys: wp.array[wp.int64],
):
    """Build pair keys in first-pass order from the simple layout's backed-up pairs."""
    i = wp.tid()
    p = first_pass_perm[i]
    if p >= count[0]:
        pair_keys[i] = SORT_KEY_SENTINEL
        return
    pair = pair_buf[p]
    pair_keys[i] = _make_pair_key(pair[0], pair[1], shape_index_bits)


@wp.kernel(enable_backward=False)
def _pair_keys_from_shapes_kernel(
    shape0_buf: wp.array[wp.int32],
    shape1_buf: wp.array[wp.int32],
    count: wp.array[int],
    first_pass_perm: wp.array[wp.int32],
    shape_index_bits: int,
    pair_keys: wp.array[wp.int64],
):
    """Build pair keys in first-pass order from the full layout's backed-up shapes."""
    i = wp.tid()
    p = first_pass_perm[i]
    if p >= count[0]:
        pair_keys[i] = SORT_KEY_SENTINEL
        return
    pair_keys[i] = _make_pair_key(shape0_buf[p], shape1_buf[p], shape_index_bits)


class ContactSorter:
    """Sort contact arrays into a deterministic canonical order.

    Pre-allocates double-buffer arrays and permutation indices at construction
    time so that the per-frame :meth:`sort_simple` / :meth:`sort_full` calls
    are allocation-free and fully CUDA-graph-capturable (no host synchronization).

    The radix sort always runs over the full *capacity* buffer.  Slots beyond
    the active ``contact_count`` are filled with a sentinel key
    (``0x7FFFFFFFFFFFFFFF``) so they sort to the end and the gather kernels
    skip them via the ``contact_count`` guard.

    ``key_bit_count`` limits sorting to the populated low key bits, reducing
    radix passes without changing the full-capacity graph-capture behavior.

    Set ``pair_shape_index_bits`` when two shape indices and the sub-key don't
    fit in one 63-bit key.  The sort keys then hold only the sub-key, and a
    second stable radix pass orders contacts by a ``(shape_a, shape_b)`` pair
    key with ``pair_shape_index_bits`` per shape, read from the contact shape
    columns.  :attr:`sorted_keys_view` then holds the sorted pair keys.

    Set ``allocate_simple_scratch=False`` for a sorter used only by
    :meth:`sort_full` to avoid allocating the unused simple-layout scratch.
    Scratch allocation is fixed at construction time.
    """

    def __init__(
        self,
        capacity: int,
        *,
        key_bit_count: int = 64,
        pair_shape_index_bits: int = 0,
        per_contact_shape_properties: bool = False,
        allocate_simple_scratch: bool = True,
        device: Devicelike = None,
    ):
        if not 1 <= key_bit_count <= 64:
            raise ValueError(f"key_bit_count must be in [1, 64], got {key_bit_count}")
        if not 0 <= pair_shape_index_bits <= 31:
            raise ValueError(f"pair_shape_index_bits must be in [0, 31], got {pair_shape_index_bits}")
        with wp.ScopedDevice(device):
            self._capacity = capacity
            self._key_bit_count = key_bit_count
            # radix_sort_pairs uses the second half as scratch, so allocate 2x.
            self._sort_indices = wp.zeros(2 * capacity, dtype=wp.int32)
            self._sort_keys_copy = wp.zeros(2 * capacity, dtype=wp.int64)

            # Second pass on the shape pair, only for models past the packed key's shape limit.
            self._pair_shape_index_bits = pair_shape_index_bits
            pair_capacity = capacity if pair_shape_index_bits > 0 else 0
            self._pair_keys = wp.zeros(2 * pair_capacity, dtype=wp.int64)

            self._has_shape_props = per_contact_shape_properties

            # Scratch buffers for the simple gather (NarrowPhase.launch path).
            self._has_simple_scratch = allocate_simple_scratch
            simple_capacity = capacity if allocate_simple_scratch else 0
            self._simple_pair_buf = wp.zeros(simple_capacity, dtype=wp.vec2i)
            self._simple_position_buf = wp.zeros(simple_capacity, dtype=wp.vec3)
            self._simple_normal_buf = wp.zeros(simple_capacity, dtype=wp.vec3)
            self._simple_penetration_buf = wp.zeros(simple_capacity, dtype=float)
            self._simple_tangent_buf = wp.zeros(simple_capacity, dtype=wp.vec3)
            self._simple_match_index_buf = wp.zeros(1, dtype=wp.int32)

            # Scratch buffers for the full gather (CollisionPipeline.collide path).
            self._full_shape0_buf = wp.zeros(capacity, dtype=wp.int32)
            self._full_shape1_buf = wp.zeros(capacity, dtype=wp.int32)
            self._full_point0_buf = wp.zeros(capacity, dtype=wp.vec3)
            self._full_point1_buf = wp.zeros(capacity, dtype=wp.vec3)
            self._full_offset0_buf = wp.zeros(capacity, dtype=wp.vec3)
            self._full_offset1_buf = wp.zeros(capacity, dtype=wp.vec3)
            self._full_normal_buf = wp.zeros(capacity, dtype=wp.vec3)
            self._full_margin0_buf = wp.zeros(capacity, dtype=float)
            self._full_margin1_buf = wp.zeros(capacity, dtype=float)
            self._full_tids_buf = wp.zeros(capacity, dtype=wp.int32)
            if per_contact_shape_properties:
                self._full_stiffness_buf = wp.zeros(capacity, dtype=float)
                self._full_damping_buf = wp.zeros(capacity, dtype=float)
                self._full_friction_buf = wp.zeros(capacity, dtype=float)
            else:
                self._full_stiffness_buf = wp.zeros(0, dtype=float)
                self._full_damping_buf = wp.zeros(0, dtype=float)
                self._full_friction_buf = wp.zeros(0, dtype=float)
            self._full_match_index_buf = wp.zeros(capacity, dtype=wp.int32)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def sort_simple(
        self,
        sort_keys: wp.array,
        contact_count: wp.array,
        *,
        contact_pair: wp.array,
        contact_position: wp.array,
        contact_normal: wp.array,
        contact_penetration: wp.array,
        contact_tangent: wp.array | None = None,
        match_index: wp.array | None = None,
        device: Devicelike = None,
    ) -> None:
        """Sort contacts written through the simplified narrow-phase writer.

        Fully graph-capturable — no host synchronization.

        Args:
            sort_keys: Per-contact int64 sort keys (filled by the writer).
            contact_count: Single-element int array with the active contact count.
            contact_pair: vec2i shape pair array.
            contact_position: vec3 contact positions.
            contact_normal: vec3 contact normals.
            contact_penetration: float penetration depths.
            contact_tangent: Optional vec3 tangent array.
            match_index: Optional int32 array of per-contact match indices
                from :class:`ContactMatcher`.  When provided, the array is
                permuted alongside the other contact fields during sorting.
            device: Device to launch on.
        """
        if not self._has_simple_scratch:
            raise ValueError("sort_simple requires allocate_simple_scratch=True")
        n = self._capacity

        has_tangent = contact_tangent is not None and contact_tangent.shape[0] > 0
        has_match = match_index is not None and match_index.shape[0] > 0

        data = _SimpleContactArrays()
        data.pair = contact_pair
        data.position = contact_position
        data.normal = contact_normal
        data.penetration = contact_penetration
        data.tangent = contact_tangent if has_tangent else self._simple_tangent_buf
        data.match_index = match_index if has_match else self._simple_match_index_buf
        data.pair_buf = self._simple_pair_buf
        data.position_buf = self._simple_position_buf
        data.normal_buf = self._simple_normal_buf
        data.penetration_buf = self._simple_penetration_buf
        data.tangent_buf = self._simple_tangent_buf
        data.match_index_buf = self._simple_match_index_buf
        data.has_tangent = 1 if has_tangent else 0
        data.has_match_index = 1 if has_match else 0

        wp.launch(
            _backup_simple_kernel,
            dim=n,
            inputs=[data, contact_count, sort_keys, self._sort_keys_copy, self._sort_indices],
            device=device,
        )
        perm = self._sort_permutation(_pair_keys_from_pairs_kernel, [data.pair_buf], contact_count, device)
        wp.launch(_gather_simple_kernel, dim=n, inputs=[data, perm, contact_count], device=device)

    def _full_geometry(self, shape0, shape1, point0, point1, offset0, offset1, normal, margin0, margin1, tids):
        """Bind the live geometric columns and the scratch used for both sorting and reuse."""
        data = _FullContactArrays()
        data.shape0 = shape0
        data.shape1 = shape1
        data.point0 = point0
        data.point1 = point1
        data.offset0 = offset0
        data.offset1 = offset1
        data.normal = normal
        data.margin0 = margin0
        data.margin1 = margin1
        data.tids = tids
        data.shape0_buf = self._full_shape0_buf
        data.shape1_buf = self._full_shape1_buf
        data.point0_buf = self._full_point0_buf
        data.point1_buf = self._full_point1_buf
        data.offset0_buf = self._full_offset0_buf
        data.offset1_buf = self._full_offset1_buf
        data.normal_buf = self._full_normal_buf
        data.margin0_buf = self._full_margin0_buf
        data.margin1_buf = self._full_margin1_buf
        data.tids_buf = self._full_tids_buf
        return data

    def sort_full(
        self,
        sort_keys: wp.array,
        contact_count: wp.array,
        *,
        shape0: wp.array,
        shape1: wp.array,
        point0: wp.array,
        point1: wp.array,
        offset0: wp.array,
        offset1: wp.array,
        normal: wp.array,
        margin0: wp.array,
        margin1: wp.array,
        tids: wp.array,
        stiffness: wp.array | None = None,
        damping: wp.array | None = None,
        friction: wp.array | None = None,
        match_index: wp.array | None = None,
        device: Devicelike = None,
    ) -> None:
        """Sort contacts written through the full collide.py writer.

        Fully graph-capturable — no host synchronization.

        Args:
            sort_keys: Per-contact int64 sort keys (filled by the writer).
            contact_count: Single-element int array with the active contact count.
            shape0: int array of first shape indices.
            shape1: int array of second shape indices.
            point0: vec3 body-frame contact points on shape 0.
            point1: vec3 body-frame contact points on shape 1.
            offset0: vec3 body-frame friction anchor offsets for shape 0.
            offset1: vec3 body-frame friction anchor offsets for shape 1.
            normal: vec3 contact normals.
            margin0: float surface thickness for shape 0.
            margin1: float surface thickness for shape 1.
            tids: int tid array.
            stiffness: Optional float per-contact stiffness.
            damping: Optional float per-contact damping.
            friction: Optional float per-contact friction.
            match_index: Optional int32 array of per-contact match indices
                from :class:`ContactMatcher`.  When provided, the array is
                permuted alongside the other contact fields during sorting.
            device: Device to launch on.
        """
        n = self._capacity

        has_props = self._has_shape_props
        has_match = match_index is not None and match_index.shape[0] > 0

        data = self._full_geometry(shape0, shape1, point0, point1, offset0, offset1, normal, margin0, margin1, tids)
        data.stiffness = (
            stiffness if has_props and stiffness is not None and stiffness.shape[0] > 0 else self._full_stiffness_buf
        )
        data.damping = damping if has_props and damping is not None and damping.shape[0] > 0 else self._full_damping_buf
        data.friction = (
            friction if has_props and friction is not None and friction.shape[0] > 0 else self._full_friction_buf
        )
        data.match_index = match_index if has_match else self._full_match_index_buf
        data.stiffness_buf = self._full_stiffness_buf
        data.damping_buf = self._full_damping_buf
        data.friction_buf = self._full_friction_buf
        data.match_index_buf = self._full_match_index_buf
        data.has_shape_props = 1 if has_props else 0
        data.has_match_index = 1 if has_match else 0

        wp.launch(
            _backup_full_kernel,
            dim=n,
            inputs=[data, contact_count, sort_keys, self._sort_keys_copy, self._sort_indices],
            device=device,
            record_tape=False,
        )
        perm = self._sort_permutation(
            _pair_keys_from_shapes_kernel, [data.shape0_buf, data.shape1_buf], contact_count, device
        )
        wp.launch(_gather_full_kernel, dim=n, inputs=[data, perm, contact_count], device=device, record_tape=False)

    def _sort_permutation(
        self, pair_keys_kernel, shape_inputs: list, contact_count: wp.array[wp.int32], device: Devicelike
    ) -> wp.array[wp.int32]:
        """Radix-sort the backed-up keys and return the gather permutation."""
        n = self._capacity
        wp.utils.radix_sort_pairs(self._sort_keys_copy, self._sort_indices, n, end_bit=self._key_bit_count)
        if self._pair_shape_index_bits == 0:
            return self._sort_indices

        # Stable second pass: the pair key is the major key, the first pass's sub-key order breaks ties.
        bits = self._pair_shape_index_bits
        wp.launch(
            pair_keys_kernel,
            dim=n,
            inputs=[*shape_inputs, contact_count, self._sort_indices, bits],
            outputs=[self._pair_keys],
            device=device,
            record_tape=False,
        )
        # One bit above the pair key keeps the sentinel past every real pair.
        wp.utils.radix_sort_pairs(self._pair_keys, self._sort_indices, n, end_bit=2 * bits + 1)
        return self._sort_indices

    @property
    def pair_shape_index_bits(self) -> int:
        """Bits per shape index in the second-pass pair key, or 0 for a single packed-key pass."""
        return self._pair_shape_index_bits

    @property
    def sorted_keys_view(self) -> wp.array[wp.int64]:
        """View of sorted keys (first half of internal buffer).

        Valid only after :meth:`sort_simple` or :meth:`sort_full` returns.
        The array has ``capacity`` elements; active entries are
        ``sorted_keys_view[:contact_count]``.  With a second pair pass these
        are the sorted ``(shape_a, shape_b)`` pair keys.
        """
        if self._pair_shape_index_bits > 0:
            return self._pair_keys[: self._capacity]
        return self._sort_keys_copy[: self._capacity]

    @property
    def scratch_pos_world(self) -> wp.array:
        """Position scratch of length ``capacity`` overwritten by :meth:`sort_full`.

        When stationary reuse is enabled, :class:`StationaryContacts` reads
        the previous sorted geometry before the next sort. Reserve these
        buffers between calls until the pipeline consumes that history.
        """
        return self._full_point0_buf

    @property
    def scratch_normal(self) -> wp.array:
        """Normal scratch overwritten by :meth:`sort_full`.

        Sized ``capacity`` :class:`wp.vec3`.  Companion to
        :attr:`scratch_pos_world`; see that property for usage constraints.
        """
        return self._full_normal_buf


@wp.kernel(enable_backward=False)
def _mark_stationary(
    poses: wp.array[wp.transform],
    velocities: wp.array[wp.spatial_vector],
    last: wp.array[wp.transform],
    stationary: wp.array[int],
):
    i = wp.tid()
    # A moving sample may have generated speculative contacts even if the pose stayed fixed.
    ready = int(stationary[i + 1] >= 0 and last[i] == poses[i])
    stationary[i + 1] = wp.where(velocities[i] == wp.spatial_vector(), ready, -1)
    last[i] = poses[i]


@wp.kernel(enable_backward=False)
def _reuse_stationary(
    pairs: wp.array[wp.vec2i],
    pair_count: wp.array[int],
    bodies: wp.array[int],
    types: wp.array[int],
    replayable: wp.array[wp.int32],
    stationary: wp.array[int],
    previous_count: wp.array[int],
    keys: wp.array[wp.int64],
    perm: wp.array[int],
    data: _FullContactArrays,
    shape_bits: int,
    sub_bits: int,
    total_num_threads: int,
    pending: wp.array[wp.vec2i],
    out_keys: wp.array[wp.int64],
    count: wp.array[int],
):
    # Stride over the live candidates so the launch does not scale with pair capacity.
    n = previous_count[0]
    for i in range(wp.tid(), wp.min(pair_count[0], pairs.shape[0]), total_num_threads):
        pair = pairs[i]
        pending[i] = pair
        # A full buffer could contain a partial manifold. Regenerate the whole stream.
        if n <= 0 or n >= out_keys.shape[0]:
            continue
        a = pair[0]
        b = pair[1]
        if a < 0 or b < 0 or stationary[bodies[a] + 1] != 1 or stationary[bodies[b] + 1] != 1:
            continue
        # Mesh-SDF pairs (meshes, terrain and shapes with SDF edges) go through contact
        # reduction and planar recovery, whose per-pass state a replay would not rebuild.
        if replayable[a] == 0 or replayable[b] == 0:
            continue
        # Match the primitive kernel's orientation.
        ta = types[a]
        tb = types[b]
        if ta > tb:
            a, b = b, a
        prefix = make_contact_sort_key_with_bits(a, b, 0, shape_bits, sub_bits)
        first = wp.lower_bound(keys, 0, n, prefix)
        stop = first
        while stop < n and (keys[stop] >> wp.int64(sub_bits)) == (prefix >> wp.int64(sub_bits)):
            stop += 1
        if stop == first:
            continue

        pending[i] = wp.vec2i(-1, -1)
        dest = wp.atomic_add(count, 0, stop - first)
        for k in range(first, stop):
            j = dest + (k - first)
            if j < out_keys.shape[0]:
                out_keys[j] = keys[k]
                _gather_full(data, j, perm[k])


class StationaryContacts:
    """Reuse the sorter's last raw manifolds before the next sort overwrites them."""

    def __init__(self, model, pairs, mesh_sdf_shapes=None):
        """``mesh_sdf_shapes`` flags the shapes whose pairs take the mesh-SDF path; by default meshes and terrain."""
        self.pairs = wp.empty_like(pairs)
        if mesh_sdf_shapes is None:
            shape_type = model.shape_type.numpy()
            mesh_sdf_shapes = (shape_type == int(GeoType.MESH)) | (shape_type == int(GeoType.HFIELD))
        self.replayable = wp.array(~np.asarray(mesh_sdf_shapes, dtype=bool), dtype=wp.int32, device=model.device)
        self.count = wp.zeros(1, dtype=int, device=model.device)
        self.last = wp.zeros(model.body_count, dtype=wp.transform, device=model.device)
        # Slot zero belongs to static world shapes (body index -1).
        self.stationary = wp.full(model.body_count + 1, 1, dtype=int, device=model.device)
        # One resident wave of threads (64 warps per multiprocessor) strides over the live pairs.
        device = model.device
        self.threads = max(1, min(len(pairs), 32 * 64 * device.sm_count if device.is_cuda else len(pairs)))

    def prepare(self, sorter, state, shape_type, pairs, pair_count, writer):
        device = pairs.device
        wp.launch(
            _mark_stationary,
            dim=len(self.last),
            inputs=[state.body_q, state.body_qd, self.last, self.stationary],
            device=device,
            record_tape=False,
        )
        data = sorter._full_geometry(
            writer.out_shape0,
            writer.out_shape1,
            writer.out_point0,
            writer.out_point1,
            writer.out_offset0,
            writer.out_offset1,
            writer.out_normal,
            writer.out_margin0,
            writer.out_margin1,
            writer.out_tids,
        )
        wp.launch(
            _reuse_stationary,
            dim=self.threads,
            inputs=[
                pairs,
                pair_count,
                writer.shape_body,
                shape_type,
                self.replayable,
                self.stationary,
                self.count,
                sorter.sorted_keys_view,
                sorter._sort_indices,
                data,
                writer.shape_index_bits,
                writer.sub_key_bits,
                self.threads,
            ],
            outputs=[self.pairs, writer.out_sort_key, writer.contact_count],
            device=device,
            record_tape=False,
        )
