# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Frame-to-frame matching of rigid-soft contacts.

A soft contact record is identified by its soft feature (``soft_contact_indices``), its shape, and,
for full-surface mesh records, its mesh feature pair. Unlike rigid contacts, this key is exact, so
no sort or nearest search is needed: each record looks up the previous record with the same key
through a few short lists per first corner. A previous record whose body-frame normal opposes this
one's does not match, so a record that moves to the opposite face of a thin wall starts over.

The result is :attr:`~newton.Contacts.soft_contact_match_index`, with the
:attr:`~newton.Contacts.soft_contact_match_generation` of the contact set it refers to. Consumers that
keep per-record state, such as VBD's friction anchors, carry it across passes through it. Call order
(inside :class:`~newton.CollisionPipeline`)::

    matcher.match(...)  # after all soft records are written
    matcher.save(...)  # then remember them for the next pass
"""

from __future__ import annotations

import weakref
from typing import TYPE_CHECKING

import warp as wp

from ..core.reset import reset_world_selected

if TYPE_CHECKING:
    from ..sim.contacts import Contacts
    from ..sim.model import Model
    from ..sim.state import State

_GENERATION_SENTINEL = wp.constant(wp.int32(-1))
SLOTS_PER_PARTICLE = wp.constant(4)


@wp.func
def _key_slot(corners: wp.vec3i, shape: int, feature: wp.vec3i):
    """List head of a record key: one of a few heads of its first corner, picked by hashing the rest.

    Grouping by the first corner keeps neighboring records' heads close in memory, and spreading over a few
    heads keeps lists short when one particle starts many records (faces and edges against several shapes).
    """
    h = wp.uint32(2166136261)
    h = (h ^ wp.uint32(corners[1])) * wp.uint32(16777619)
    h = (h ^ wp.uint32(corners[2])) * wp.uint32(16777619)
    h = (h ^ wp.uint32(shape)) * wp.uint32(16777619)
    h = (h ^ wp.uint32(feature[0])) * wp.uint32(16777619)
    h = (h ^ wp.uint32(feature[1])) * wp.uint32(16777619)
    h = (h ^ wp.uint32(feature[2])) * wp.uint32(16777619)
    return corners[0] * SLOTS_PER_PARTICLE + int(h % wp.uint32(SLOTS_PER_PARTICLE))


@wp.func
def _record_feature(features: wp.array[wp.vec3i], index: int):
    if features.shape[0] == 0:
        return wp.vec3i(-1, -1, -1)
    return features[index]


@wp.func
def _normal_body(shape: int, n: wp.vec3, body_q: wp.array[wp.transform], shape_body: wp.array[wp.int32]):
    body = shape_body[shape]
    if body < 0:
        return n
    return wp.quat_rotate_inv(wp.transform_get_rotation(body_q[body]), n)


@wp.func
def _record_reset(
    corners: wp.vec3i,
    shape: int,
    particle_world: wp.array[wp.int32],
    shape_world: wp.array[wp.int32],
    reset_world_mask: wp.array[wp.bool],
    world_count: int,
):
    return reset_world_selected(particle_world[corners[0]], reset_world_mask, world_count) or reset_world_selected(
        shape_world[shape], reset_world_mask, world_count
    )


@wp.kernel(enable_backward=False)
def _match_soft_contacts_kernel(
    thread_count: int,
    buffer_id: int,
    world_count: int,
    particle_world: wp.array[wp.int32],
    body_q: wp.array[wp.transform],
    shape_body: wp.array[wp.int32],
    shape_world: wp.array[wp.int32],
    reset_world_mask: wp.array[wp.bool],
    contact_count: wp.array[int],
    contact_max: int,
    contact_indices: wp.array[wp.vec3i],
    contact_shape: wp.array[int],
    contact_features: wp.array[wp.vec3i],
    contact_normal: wp.array[wp.vec3],
    prev_frame: wp.array[wp.int32],
    prev_head: wp.array[wp.int32],
    prev_next: wp.array[wp.int32],
    prev_indices: wp.array[wp.vec3i],
    prev_shape: wp.array[wp.int32],
    prev_features: wp.array[wp.vec3i],
    prev_normal_body: wp.array[wp.vec3],
    # out
    match_index: wp.array[wp.int32],
    match_generation: wp.array[wp.int32],
):
    same_buffer = prev_frame[0] == buffer_id
    if wp.tid() == 0:
        match_generation[0] = wp.where(same_buffer, prev_frame[1], _GENERATION_SENTINEL)
    for i in range(wp.tid(), wp.min(contact_count[0], contact_max), thread_count):
        match_index[i] = -1
        corners = contact_indices[i]
        shape = contact_shape[i]
        if not same_buffer or _record_reset(corners, shape, particle_world, shape_world, reset_world_mask, world_count):
            continue
        feature = _record_feature(contact_features, i)
        normal_body = _normal_body(shape, contact_normal[i], body_q, shape_body)
        best = int(-1)
        node = prev_head[_key_slot(corners, shape, feature)]
        while node >= 0:
            if (
                prev_indices[node] == corners
                and prev_shape[node] == shape
                and _record_feature(prev_features, node) == feature
                and wp.dot(normal_body, prev_normal_body[node]) > 0.0
                and (best < 0 or node < best)
            ):
                best = node
            node = prev_next[node]
        match_index[i] = best


@wp.kernel(enable_backward=False)
def _save_soft_contacts_kernel(
    thread_count: int,
    buffer_id: int,
    body_q: wp.array[wp.transform],
    shape_body: wp.array[wp.int32],
    contact_count: wp.array[int],
    contact_max: int,
    contact_generation: wp.array[wp.int32],
    contact_indices: wp.array[wp.vec3i],
    contact_shape: wp.array[int],
    contact_features: wp.array[wp.vec3i],
    contact_normal: wp.array[wp.vec3],
    # out
    reset_world_mask: wp.array[wp.bool],
    prev_frame: wp.array[wp.int32],
    prev_head: wp.array[wp.int32],
    prev_next: wp.array[wp.int32],
    prev_indices: wp.array[wp.vec3i],
    prev_shape: wp.array[wp.int32],
    prev_features: wp.array[wp.vec3i],
    prev_normal_body: wp.array[wp.vec3],
):
    tid = wp.tid()
    if tid == 0:
        prev_frame[0] = buffer_id
        prev_frame[1] = contact_generation[0]
    for world in range(tid, reset_world_mask.shape[0], thread_count):
        reset_world_mask[world] = False
    for i in range(tid, wp.min(contact_count[0], contact_max), thread_count):
        corners = contact_indices[i]
        shape = contact_shape[i]
        feature = _record_feature(contact_features, i)
        prev_indices[i] = corners
        prev_shape[i] = wp.int32(shape)
        if prev_features.shape[0] > 0:
            prev_features[i] = feature
        prev_normal_body[i] = _normal_body(shape, contact_normal[i], body_q, shape_body)
        prev_next[i] = wp.atomic_exch(prev_head, _key_slot(corners, shape, feature), wp.int32(i))


class SoftContactMatcher:
    """Frame-to-frame matching of rigid-soft contact records.

    Internal helper owned by :class:`~newton.CollisionPipeline` with ``soft_contact_matching=True``.

    Args:
        capacity: Maximum number of soft contacts (``soft_contact_max``).
        particle_count: Number of particles in the model.
        world_count: Number of local worlds in the model.
        mesh_features: Whether records carry full-surface mesh feature ids, which then join the key.
        device: Device to allocate on.
    """

    def __init__(self, capacity: int, particle_count: int, world_count: int, mesh_features: bool, device=None):
        with wp.ScopedDevice(device):
            self._capacity = capacity
            # A fixed grid that strides over the live records, so a pass does not pay for empty capacity.
            cuda = wp.get_device().is_cuda
            self._thread_count = min(capacity, wp.get_device().sm_count * 2048) if cuda else capacity
            self._world_count = int(world_count)
            self._reset_world_mask = wp.zeros(self._world_count + 1, dtype=wp.bool)
            # ``[buffer id, contact generation]`` of the saved records; buffer id 0 is no buffer.
            self._prev_frame = wp.zeros(2, dtype=wp.int32)
            self._buffer_ids: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
            self._last_buffer_id = 0
            self._prev_head = wp.full(particle_count * SLOTS_PER_PARTICLE, -1, dtype=wp.int32)
            self._prev_next = wp.full(capacity, -1, dtype=wp.int32)
            self._prev_indices = wp.full(capacity, wp.vec3i(-1, -1, -1), dtype=wp.vec3i)
            self._prev_shape = wp.full(capacity, -1, dtype=wp.int32)
            self._prev_features = wp.full(capacity if mesh_features else 0, wp.vec3i(-1, -1, -1), dtype=wp.vec3i)
            self._prev_normal_body = wp.zeros(capacity, dtype=wp.vec3)
            self._empty_features = wp.empty(0, dtype=wp.vec3i)
            self._empty_body_q = wp.empty(0, dtype=wp.transform)

    def reset(self, world_mask: wp.array[wp.bool] | None = None) -> None:
        """Forget all saved records, or mark the selected worlds' records unmatched on the next pass."""
        if world_mask is None:
            self._prev_frame.zero_()
            return
        wp.launch(
            _accumulate_reset_world_mask_kernel,
            dim=world_mask.shape[0],
            inputs=[world_mask, self._reset_world_mask],
            device=self._reset_world_mask.device,
        )

    def _buffer_id(self, contacts: Contacts) -> int:
        """Positive id of a contact buffer. Ids are never reused, so a replaced buffer cannot alias the saved set."""
        buffer_id = self._buffer_ids.get(contacts)
        if buffer_id is None:
            self._last_buffer_id += 1
            buffer_id = self._last_buffer_id
            self._buffer_ids[contacts] = buffer_id
        return buffer_id

    def _features(self, contacts: Contacts) -> wp.array[wp.vec3i]:
        features = contacts._soft_contact_mesh_features
        if features is None or self._prev_features.shape[0] == 0:
            return self._empty_features
        return features

    def match(self, model: Model, state: State, contacts: Contacts) -> None:
        """Match this pass's records against the saved ones, then save them for the next pass."""
        buffer_id = self._buffer_id(contacts)
        body_q = state.body_q if state.body_q is not None else self._empty_body_q
        features = self._features(contacts)
        device = contacts.soft_contact_count.device
        wp.launch(
            _match_soft_contacts_kernel,
            dim=self._thread_count,
            inputs=[
                self._thread_count,
                buffer_id,
                self._world_count,
                model.particle_world,
                body_q,
                model.shape_body,
                model.shape_world,
                self._reset_world_mask,
                contacts.soft_contact_count,
                self._capacity,
                contacts.soft_contact_indices,
                contacts.soft_contact_shape,
                features,
                contacts.soft_contact_normal,
                self._prev_frame,
                self._prev_head,
                self._prev_next,
                self._prev_indices,
                self._prev_shape,
                self._prev_features,
                self._prev_normal_body,
            ],
            outputs=[contacts.soft_contact_match_index, contacts.soft_contact_match_generation],
            device=device,
        )
        self._prev_head.fill_(-1)
        wp.launch(
            _save_soft_contacts_kernel,
            dim=self._thread_count,
            inputs=[
                self._thread_count,
                buffer_id,
                body_q,
                model.shape_body,
                contacts.soft_contact_count,
                self._capacity,
                contacts.contact_generation,
                contacts.soft_contact_indices,
                contacts.soft_contact_shape,
                features,
                contacts.soft_contact_normal,
            ],
            outputs=[
                self._reset_world_mask,
                self._prev_frame,
                self._prev_head,
                self._prev_next,
                self._prev_indices,
                self._prev_shape,
                self._prev_features,
                self._prev_normal_body,
            ],
            device=device,
        )


@wp.kernel(enable_backward=False)
def _accumulate_reset_world_mask_kernel(world_mask: wp.array[wp.bool], accumulated_world_mask: wp.array[wp.bool]):
    world = wp.tid()
    if world_mask[world]:
        accumulated_world_mask[world] = True
