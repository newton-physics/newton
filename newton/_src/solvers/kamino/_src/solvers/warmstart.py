# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""
Provides mechanisms to warm-start constraints.

This module provides warm-starting mechanisms for unilateral limit and contact constraints,
in the form of the `WarmstarterLimits` and `WarmstarterContacts` classes, respectively.
These classes utilize cached constraint data from previous simulation steps to initialize
the current step's constraints, improving solver convergence.

The warm-starting process involves matching current constraints to cached ones using unique keys
(e.g., joint-DoF index pairs for limits and geom-pair keys for contacts) and, for contacts,
using the collision pipeline's point matches when available and a position search otherwise.

For contacts, if a direct match based on position is not found, optional fallback mechanisms using
the net force/wrench on the associated body CoMs are employed to estimate the warm-started reaction.

See the :class:`WarmstarterLimits` and :class:`WarmstarterContacts` classes for detailed usage.
"""

from __future__ import annotations

from enum import IntEnum
from weakref import WeakKeyDictionary

import warp as wp

from .....core.types import override
from .....sim.contacts import GENERATION_SENTINEL, Contacts
from ..core.data import DataKamino
from ..core.math import contact_wrench_matrix_from_points
from ..core.model import ModelKamino
from ..geometry.contacts import ContactsKamino, ContactsKaminoData
from ..geometry.keying import KeySorter, binary_search_find_range_start, make_bitmask, uint64_sentinel_value
from ..kinematics.limits import LimitsKamino, LimitsKaminoData
from ..solvers.padmm.math import project_to_coulomb_cone

###
# Module interface
###

__all__ = [
    "ContactMatchMap",
    "WarmstarterContacts",
    "WarmstarterLimits",
    "warmstart_contacts_by_matched_geom_pair_key_and_position",
]


###
# Module configs
###

wp.set_module_options(
    {"deterministic": wp.DeterministicMode.NOT_GUARANTEED, "enable_backward": False, "default_grid_stride": False}
)


###
# Kernels
###


@wp.kernel
def _invalidate_keys_from_select_worlds(
    world_id: wp.array[wp.int32],
    keys: wp.array[wp.uint64],
    world_mask: wp.array[wp.bool],
):
    """Reset contact/limit keys to the sentinel value in select worlds."""
    tid = wp.tid()  # Contact or limit id
    wid = world_id[tid]
    if world_mask[wid]:
        keys[tid] = uint64_sentinel_value()


@wp.kernel
def _warmstart_limits_by_matched_jid_dof_key(
    # Inputs - Previous:
    sorted_limit_keys_old: wp.array[wp.uint64],
    sorted_to_unsorted_map_old: wp.array[wp.int32],
    num_active_limits_old: wp.array[wp.int32],
    limit_velocity_old: wp.array[wp.float32],
    limit_reaction_old: wp.array[wp.float32],
    # Inputs - Next:
    num_active_limits_new: wp.array[wp.int32],
    limit_key_new: wp.array[wp.uint64],
    # Outputs:
    limit_reaction_new: wp.array[wp.float32],
    limit_velocity_new: wp.array[wp.float32],
):
    """
    Match current limits to previous timestep limits using joint-DoF index pair keys.

    For each current limit, finds a matching limit from the
    previous step using a binary-search on sorted keys (O(log n))
    """
    # Retrieve the limit index as the thread index
    lid = wp.tid()

    # Perform early exit if out of active bounds
    if lid >= num_active_limits_new[0]:
        return

    # Retrieve number of active old limits and the target key to search for
    num_active_old = num_active_limits_old[0]
    target_key = limit_key_new[lid]

    # Perform binary search to find the start index of the
    # target key - i.e. assuming a joint-DoF index pair key
    start = binary_search_find_range_start(0, num_active_old, target_key, sorted_limit_keys_old)

    # If key not found, then mark as a new limit and skip further processing
    # NOTE: This means that a new limit has become active
    if start == -1:
        limit_reaction_new[lid] = 0.0
        limit_velocity_new[lid] = 0.0
    else:
        # Retrieve the old limit index from the sorted->unsorted map
        lid_old = sorted_to_unsorted_map_old[start]
        reaction_old = limit_reaction_old[lid_old]
        velocity_old = limit_velocity_old[lid_old]

        # Retrieve the matched limit reaction and velocity from
        # the old limit and store them to the new limit
        limit_reaction_new[lid] = wp.max(reaction_old, 0.0)
        limit_velocity_new[lid] = wp.max(velocity_old, 0.0)


@wp.kernel
def _aggregate_cached_contact_tangents(
    sorted_contact_keys: wp.array[wp.uint64],
    sorted_to_unsorted_map: wp.array[wp.int32],
    num_active_contacts: wp.array[wp.int32],
    contact_frame: wp.array[wp.quatf],
    contact_reaction: wp.array[wp.vec3f],
    tangent_force_sums: wp.array[wp.vec3f],
    contact_counts: wp.array[wp.int32],
):
    """Aggregate each cached geometry pair once at its first sorted slot."""
    sorted_id = wp.tid()
    active_count = num_active_contacts[0]
    if sorted_id >= active_count:
        return

    target_key = sorted_contact_keys[sorted_id]
    if sorted_id > 0 and sorted_contact_keys[sorted_id - 1] == target_key:
        return

    tangent_force = wp.vec3f(0.0)
    contact_count = wp.int32(0)
    cursor = sorted_id
    while cursor < active_count and sorted_contact_keys[cursor] == target_key:
        cid = sorted_to_unsorted_map[cursor]
        reaction = contact_reaction[cid]
        tangent_force += wp.quat_to_matrix(contact_frame[cid]) @ wp.vec3f(reaction.x, reaction.y, 0.0)
        contact_count += 1
        cursor += 1

    tangent_force_sums[sorted_id] = tangent_force
    contact_counts[sorted_id] = contact_count


@wp.kernel
def _count_current_contacts_by_cached_pair(
    sorted_contact_keys_old: wp.array[wp.uint64],
    num_active_contacts_old: wp.array[wp.int32],
    contact_keys_new: wp.array[wp.uint64],
    num_active_contacts_new: wp.array[wp.int32],
    current_pair_contact_counts: wp.array[wp.int32],
):
    """Count current contacts at their cached pair's first sorted slot."""
    cid = wp.tid()
    if cid >= num_active_contacts_new[0]:
        return
    start = binary_search_find_range_start(
        wp.int32(0), num_active_contacts_old[0], contact_keys_new[cid], sorted_contact_keys_old
    )
    if start >= wp.int32(0):
        wp.atomic_add(current_pair_contact_counts, start, wp.int32(1))


@wp.kernel
def _resolve_contact_matches(
    count: wp.array[wp.int32],
    source_index: wp.array[wp.int32],
    match_index: wp.array[wp.int32],
    generation: wp.array[wp.int32],
    match_generation: wp.array[wp.int32],
    stream: int,
    previous_generation: wp.array[wp.int32],
    previous_stream: wp.array[wp.int32],
    previous_slots: wp.array[wp.int32],
    matched_slots: wp.array[wp.int32],
    solved_generation: wp.array[wp.int32],
):
    cid = wp.tid()
    if cid == 0:
        solved_generation[0] = generation[0]
    matched_slots[cid] = -1
    if cid >= count[0] or previous_stream[0] != stream:
        return
    source = source_index[cid]
    previous = int(-1)
    if generation[0] == previous_generation[0]:
        previous = source
    elif match_generation[0] == previous_generation[0]:
        previous = match_index[source]
    if previous >= 0 and previous < previous_slots.shape[0]:
        matched_slots[cid] = previous_slots[previous]


@wp.kernel
def _record_contact_slots(
    count: wp.array[wp.int32],
    source_index: wp.array[wp.int32],
    generation: wp.array[wp.int32],
    stream: int,
    previous_generation: wp.array[wp.int32],
    previous_stream: wp.array[wp.int32],
    previous_slots: wp.array[wp.int32],
):
    cid = wp.tid()
    if cid == 0:
        previous_generation[0] = generation[0]
        previous_stream[0] = stream
    if cid < count[0]:
        previous_slots[source_index[cid]] = cid


class ContactMatchMap:
    """Translate pipeline contact indices into the previous compacted Kamino slots."""

    def __init__(self, device: wp.DeviceLike, max_contacts: int, capacity: int = 0):
        self._device = device
        self._matched_slots = wp.empty(max_contacts, dtype=wp.int32, device=device)
        self._streams: WeakKeyDictionary[Contacts, tuple[int, wp.array]] = WeakKeyDictionary()
        self._next_stream = 1
        self._solved_generation = wp.empty(1, dtype=wp.int32, device=device)
        self._previous_generation = wp.full(1, GENERATION_SENTINEL, dtype=wp.int32, device=device)
        self._previous_stream = wp.zeros(1, dtype=wp.int32, device=device)
        # Sized up front for the model's contact buffers so CUDA graph capture does not allocate.
        self._default_slots = wp.full(capacity, -1, dtype=wp.int32, device=device)
        self._previous_slots = self._default_slots

    def resolve(self, source: Contacts | None, contacts: ContactsKamino) -> int:
        """Resolve pipeline matches into ``contacts.data.matched_slots``.

        Returns:
            The ID of the source buffer, or ``0`` when the source carries no matches.
            In that case Kamino uses its own position search.
        """
        contacts.data.matched_slots = None
        if (
            source is None
            or source.contact_matching_mode == "disabled"
            or source.rigid_contact_match_index is None
            or source.rigid_contact_max == 0
        ):
            return 0
        contacts.data.matched_slots = self._matched_slots
        # Keep the slot array stable for each source, including across CUDA graph replay
        # interleaved with eager solves using a larger contact buffer.
        if source not in self._streams:
            slots = self._default_slots
            if slots.size < source.rigid_contact_max:
                slots = wp.full(source.rigid_contact_max, -1, dtype=wp.int32, device=self._device)
            self._streams[source] = (self._next_stream, slots)
            self._next_stream += 1
        stream, self._previous_slots = self._streams[source]
        wp.launch(
            _resolve_contact_matches,
            dim=contacts.model_max_contacts_host,
            inputs=[
                contacts.model_active_contacts,
                contacts.remap,
                source.rigid_contact_match_index,
                source.contact_generation,
                source.rigid_contact_match_generation,
                stream,
                self._previous_generation,
                self._previous_stream,
                self._previous_slots,
                self._matched_slots,
                self._solved_generation,
            ],
            device=self._device,
        )
        return stream

    def update(self, contacts: ContactsKamino, stream: int) -> None:
        """Record the source slots for the newly solved contact set, or invalidate them with stream zero."""
        if stream == 0:
            # A graph captured before the first matched solve can replay after it.
            if self._next_stream > 1 or self._previous_stream.device.is_capturing:
                self._previous_stream.zero_()
            return
        # Slots omitted by Kamino's conversion must remain unmapped for the next solve.
        self._previous_slots.fill_(-1)
        wp.launch(
            _record_contact_slots,
            dim=contacts.model_max_contacts_host,
            inputs=[
                contacts.model_active_contacts,
                contacts.remap,
                # A post-step callback may already have reused the source buffer.
                self._solved_generation,
                stream,
                self._previous_generation,
                self._previous_stream,
                self._previous_slots,
            ],
            device=self._device,
        )


@wp.func
def _find_contact_slot(
    cid: int,
    matched_slots: wp.array[wp.int32],
    target_key: wp.uint64,
    cached_keys: wp.array[wp.uint64],
    start: int,
    count: int,
    sorted_keys: wp.array[wp.uint64],
    sorted_to_source: wp.array[wp.int32],
    positions: wp.array[wp.vec3f],
    target: wp.vec3f,
    r_B: wp.vec3f,
    u_B: wp.spatial_vectorf,
    dt: float,
    tolerance: float,
):
    if matched_slots:
        # A pipeline miss is authoritative. Only the configured pair fallback may fill it.
        previous = matched_slots[cid]
        if previous >= 0 and previous < count and cached_keys[previous] == target_key:
            return previous
        return -1

    # Without pipeline matches, predict the previous contact position from body B's motion.
    for i in range(start, count):
        if sorted_keys[i] != target_key:
            break
        previous = sorted_to_source[i]
        position = positions[previous]
        jacobian = wp.transpose(contact_wrench_matrix_from_points(position, r_B))
        if wp.length(position + dt * (jacobian @ u_B) - target) < tolerance:
            return previous
    return -1


@wp.kernel
def _warmstart_contacts_by_matched_geom_pair_key_and_position(
    # Inputs - Common:
    matched_slots: wp.array[wp.int32],
    cached_keys: wp.array[wp.uint64],
    tolerance: wp.float32,
    balance_tangential: wp.bool,
    time_dt: wp.array[wp.float32],
    body_q_i: wp.array[wp.transformf],
    body_u_i: wp.array[wp.spatial_vectorf],
    # Inputs - Previous:
    sorted_contact_keys_old: wp.array[wp.uint64],
    sorted_to_unsorted_map_old: wp.array[wp.int32],
    num_active_contacts_old: wp.array[wp.int32],
    contact_position_B_old: wp.array[wp.vec3f],
    contact_frame_old: wp.array[wp.quatf],
    contact_reaction_old: wp.array[wp.vec3f],
    contact_velocity_old: wp.array[wp.vec3f],
    tangent_force_sums_old: wp.array[wp.vec3f],
    pair_contact_counts_old: wp.array[wp.int32],
    # Inputs - Next:
    num_active_contacts_new: wp.array[wp.int32],
    contact_key_new: wp.array[wp.uint64],
    contact_wid_new: wp.array[wp.int32],
    contact_bid_AB_new: wp.array[wp.vec2i],
    contact_position_B_new: wp.array[wp.vec3f],
    contact_frame_new: wp.array[wp.quatf],
    contact_material_new: wp.array[wp.vec2f],
    # Outputs:
    contact_reaction_new: wp.array[wp.vec3f],
    contact_velocity_new: wp.array[wp.vec3f],
):
    """
    Match current contacts to previous timestep contacts using geom-pair keys and relative distance.

    For each current contact, finds matching contact from previous step by:
    1. Binary search on sorted keys (O(log n))
    2. Use the pipeline match when supplied, otherwise search the pair by position.
    """
    # Retrieve the contact index as the thread index
    cid = wp.tid()

    # Perform early exit if out of active bounds
    if cid >= num_active_contacts_new[0]:
        return

    # Retrieve number of active old contacts and the target key to search for
    num_active_old = num_active_contacts_old[0]
    target_key = contact_key_new[cid]

    # Initialize the target reaction and velocity to zero
    # to account for the case where no matching contact is found
    target_reaction = wp.vec3f(0.0)
    target_velocity = wp.vec3f(0.0)

    # Perform binary search to find the start index of the target key - i.e. assuming a geom-pair key
    start = binary_search_find_range_start(0, num_active_old, target_key, sorted_contact_keys_old)

    # If key not found, then mark as a new contact and skip further processing
    # NOTE: This means that a new geom-pair collision has occurred
    if start == -1:
        contact_reaction_new[cid] = target_reaction
        contact_velocity_new[cid] = target_velocity
        return

    # Retrieve the new contact position on the corresponding geom B
    # NOTE: We only need to match based on one contact point position
    # on body/geom B in order to handle the general case of static bodies
    # as geom B is by definition always the non-static body in a contact pair
    r_B_target = contact_position_B_new[cid]
    R_k_target = wp.quat_to_matrix(contact_frame_new[cid])

    # Retrieve the timestep delta time for the contact's associated body
    dt = time_dt[contact_wid_new[cid]]

    # Retrieve the body indices and states for the contact's associated bodies
    bid_AB = contact_bid_AB_new[cid]
    r_B = wp.transform_get_translation(body_q_i[bid_AB[1]])
    u_B = body_u_i[bid_AB[1]]

    cid_old = _find_contact_slot(
        cid,
        matched_slots,
        target_key,
        cached_keys,
        start,
        num_active_old,
        sorted_contact_keys_old,
        sorted_to_unsorted_map_old,
        contact_position_B_old,
        r_B_target,
        r_B,
        u_B,
        dt,
        tolerance,
    )
    found_match = cid_old >= 0
    if found_match:
        R_k_old_to_new = wp.transpose(R_k_target) @ wp.quat_to_matrix(contact_frame_old[cid_old])
        target_reaction = R_k_old_to_new @ contact_reaction_old[cid_old]
        target_velocity = R_k_old_to_new @ contact_velocity_old[cid_old]

    pair_contact_count = pair_contact_counts_old[start]
    if balance_tangential and found_match and pair_contact_count > 0:
        tangent_force_uniform = tangent_force_sums_old[start] / wp.float32(pair_contact_count)
        tangent_local = wp.transpose(R_k_target) @ tangent_force_uniform
        tangent_norm = wp.length(wp.vec2f(tangent_local.x, tangent_local.y))
        tangent_limit = contact_material_new[cid][0] * wp.max(target_reaction.z, 0.0)
        if tangent_norm > tangent_limit and tangent_norm > 0.0:
            tangent_local *= tangent_limit / tangent_norm
        target_reaction = wp.vec3f(tangent_local.x, tangent_local.y, target_reaction.z)

    # Store the new contact reaction and velocity
    # NOTE: These will remain zero if no matching contact is found
    contact_reaction_new[cid] = target_reaction
    contact_velocity_new[cid] = target_velocity


@wp.kernel
def _warmstart_contacts_from_geom_pair_net_force(
    # Inputs - Common:
    body_q_i: wp.array[wp.transformf],
    body_u_i: wp.array[wp.spatial_vectorf],
    # Inputs - Previous:
    sorted_contact_keys_old: wp.array[wp.uint64],
    sorted_to_unsorted_map_old: wp.array[wp.int32],
    num_active_contacts_old: wp.array[wp.int32],
    contact_frame_old: wp.array[wp.quatf],
    contact_reaction_old: wp.array[wp.vec3f],
    # Inputs - Next:
    num_active_contacts_new: wp.array[wp.int32],
    contact_key_new: wp.array[wp.uint64],
    contact_bid_AB_new: wp.array[wp.vec2i],
    contact_position_A_new: wp.array[wp.vec3f],
    contact_position_B_new: wp.array[wp.vec3f],
    contact_frame_new: wp.array[wp.quatf],
    contact_material_new: wp.array[wp.vec2f],
    # Outputs:
    contact_reaction_new: wp.array[wp.vec3f],
    contact_velocity_new: wp.array[wp.vec3f],
):
    """Distribute each geometry pair's cached net force uniformly over its current contacts.

    Project each share into the current contact's friction cone and initialize
    its velocity from the relative body motion. Pairs without cached contacts
    start with zero reaction and velocity.
    """
    # Retrieve the contact index as the thread index
    cid = wp.tid()

    # Perform early exit if out of active bounds
    if cid >= num_active_contacts_new[0]:
        return

    # Retrieve number of active old contacts and the target key to search for
    num_active_old = num_active_contacts_old[0]
    target_key = contact_key_new[cid]

    # Initialize the target reaction and velocity to zero
    # to account for the case where no matching contact is found
    target_reaction = wp.vec3f(0.0)
    target_velocity = wp.vec3f(0.0)

    # Perform binary search to find the start index of the target key - i.e. assuming a geom-pair key
    start = binary_search_find_range_start(0, num_active_old, target_key, sorted_contact_keys_old)

    # If key not found, then mark as a new contact and skip further processing
    # NOTE: This means that a new geom-pair collision has occurred
    if start == -1:
        contact_reaction_new[cid] = target_reaction
        contact_velocity_new[cid] = target_velocity
        return

    # Retrieve the friction coefficient for the contact's associated material
    target_material = contact_material_new[cid]
    target_mu = target_material[0]

    # Retrieve the A/B positions on the corresponding geom-pair contact
    r_A_target = contact_position_A_new[cid]
    r_B_target = contact_position_B_new[cid]
    R_k_target = wp.quat_to_matrix(contact_frame_new[cid])

    # Retrieve the body indices and states for the contact's associated bodies
    # NOTE: If body A is static, then its velocity contribution is zero by definition
    bid_AB = contact_bid_AB_new[cid]
    v_Ak = wp.vec3f(0.0)
    if bid_AB[0] >= 0:
        u_A = body_u_i[bid_AB[0]]
        r_A = wp.transform_get_translation(body_q_i[bid_AB[0]])
        W_Ak_T = wp.transpose(contact_wrench_matrix_from_points(r_A_target, r_A))
        v_Ak = W_Ak_T @ u_A
    u_B = body_u_i[bid_AB[1]]
    r_B = wp.transform_get_translation(body_q_i[bid_AB[1]])
    W_Bk_T = wp.transpose(contact_wrench_matrix_from_points(r_B_target, r_B))
    v_Bk = W_Bk_T @ u_B

    # Compute the new contact velocity based on the measured body motion
    # project to the contact frame and set normal component to zero
    # NOTE: We only need to consider tangential velocity for warm-starting
    # as the normal velocity should always be non-negative in the local
    # contact frame, and positive if the solver computes an opening contact
    # thus, for warm-starting we only need to consider the tangential velocity
    target_velocity = wp.transpose(R_k_target) @ (v_Bk - v_Ak)
    target_velocity.z = wp.max(target_velocity.z, 0.0)

    # Iterate through all old contacts with the same key and accumulate net body-com wrench
    # NOTE: We only need body B since it is the body on which the contact reaction acts positively
    geom_pair_force_body_B = wp.vec3f(0.0)
    k = wp.int32(0)
    old_key = sorted_contact_keys_old[start]
    while target_key == old_key:
        # Retrieve the old contact index from the sorted->unsorted map
        cid_old = sorted_to_unsorted_map_old[start + k]

        # Load old contact data for the old contact
        q_k_old = contact_frame_old[cid_old]
        lambda_k_old = contact_reaction_old[cid_old]

        # Accumulate the old contact's contribution to the geom-pair net force on body B
        geom_pair_force_body_B += wp.quat_to_matrix(q_k_old) @ lambda_k_old

        # Update the current old-key to check in the next iteration
        k += 1
        if start + k >= num_active_old:
            break
        old_key = sorted_contact_keys_old[start + k]

    # TODO: We need to cache this value per geom-pair
    # TODO: Replace this with a new cache instead of recomputing every time --- IGNORE ---
    num_contacts_gid_AB_new = wp.int32(0)
    for i in range(num_active_contacts_new[0]):
        if contact_key_new[i] == target_key:
            num_contacts_gid_AB_new += 1

    # Average the net body-com force over the number of contacts for this geom-pair
    contact_force_uniform_new = (1.0 / wp.float32(num_contacts_gid_AB_new)) * geom_pair_force_body_B

    # Project to the new contact frame and local
    # friction cone to obtain the contact reaction
    target_reaction = wp.transpose(R_k_target) @ contact_force_uniform_new
    target_reaction = project_to_coulomb_cone(target_reaction, target_mu)

    # Store the new contact reaction and velocity
    # NOTE: These will remain zero if no matching contact is found
    contact_reaction_new[cid] = target_reaction
    contact_velocity_new[cid] = target_velocity


@wp.kernel
def _warmstart_contacts_by_matched_geom_pair_key_and_position_with_net_force_backup(
    # Inputs - Common:
    matched_slots: wp.array[wp.int32],
    cached_keys: wp.array[wp.uint64],
    tolerance: wp.float32,
    balance_tangential: wp.bool,
    time_dt: wp.array[wp.float32],
    body_q_i: wp.array[wp.transformf],
    body_u_i: wp.array[wp.spatial_vectorf],
    # Inputs - Previous:
    sorted_contact_keys_old: wp.array[wp.uint64],
    sorted_to_unsorted_map_old: wp.array[wp.int32],
    num_active_contacts_old: wp.array[wp.int32],
    contact_position_B_old: wp.array[wp.vec3f],
    contact_frame_old: wp.array[wp.quatf],
    contact_reaction_old: wp.array[wp.vec3f],
    contact_velocity_old: wp.array[wp.vec3f],
    tangent_force_sums_old: wp.array[wp.vec3f],
    current_pair_contact_counts: wp.array[wp.int32],
    # Inputs - Next:
    num_active_contacts_new: wp.array[wp.int32],
    contact_key_new: wp.array[wp.uint64],
    contact_wid_new: wp.array[wp.int32],
    contact_bid_AB_new: wp.array[wp.vec2i],
    contact_position_A_new: wp.array[wp.vec3f],
    contact_position_B_new: wp.array[wp.vec3f],
    contact_frame_new: wp.array[wp.quatf],
    contact_material_new: wp.array[wp.vec2f],
    # Outputs:
    contact_reaction_new: wp.array[wp.vec3f],
    contact_velocity_new: wp.array[wp.vec3f],
):
    """
    Match current contacts to previous timestep contacts using geom-pair keys and relative distance.

    For each current contact, finds matching contact from previous step by:
    1. Binary search on sorted keys (O(log n))
    2. Use the pipeline match when supplied, otherwise search the pair by position.
    """
    # Retrieve the contact index as the thread index
    cid = wp.tid()

    # Perform early exit if out of active bounds
    if cid >= num_active_contacts_new[0]:
        return

    # Retrieve number of active old contacts and the target key to search for
    num_active_old = num_active_contacts_old[0]
    target_key = contact_key_new[cid]

    # Initialize the target reaction and velocity to zero
    # to account for the case where no matching contact is found
    target_reaction = wp.vec3f(0.0)
    target_velocity = wp.vec3f(0.0)

    # Perform binary search to find the start index of the target key - i.e. assuming a geom-pair key
    start = binary_search_find_range_start(0, num_active_old, target_key, sorted_contact_keys_old)

    # If key not found, then mark as a new contact and skip further processing
    # NOTE: This means that a new geom-pair collision has occurred
    if start == -1:
        contact_reaction_new[cid] = target_reaction
        contact_velocity_new[cid] = target_velocity
        return

    # Retrieve the new contact position on the corresponding geom B
    # NOTE: We only need to match based on one contact point position
    # on body/geom B in order to handle the general case of static bodies
    # as geom B is by definition always the non-static body in a contact pair
    r_Bk_target = contact_position_B_new[cid]
    R_k_target = wp.quat_to_matrix(contact_frame_new[cid])

    # Retrieve the timestep delta time for the contact's associated body
    dt = time_dt[contact_wid_new[cid]]

    # Retrieve the body indices and states for the contact's associated bodies
    bid_AB = contact_bid_AB_new[cid]
    r_B = wp.transform_get_translation(body_q_i[bid_AB[1]])
    u_B = body_u_i[bid_AB[1]]

    cid_old = _find_contact_slot(
        cid,
        matched_slots,
        target_key,
        cached_keys,
        start,
        num_active_old,
        sorted_contact_keys_old,
        sorted_to_unsorted_map_old,
        contact_position_B_old,
        r_Bk_target,
        r_B,
        u_B,
        dt,
        tolerance,
    )
    found_match = cid_old >= 0
    if found_match:
        R_k_old_to_new = wp.transpose(R_k_target) @ wp.quat_to_matrix(contact_frame_old[cid_old])
        target_reaction = R_k_old_to_new @ contact_reaction_old[cid_old]
        target_velocity = R_k_old_to_new @ contact_velocity_old[cid_old]

    # If no matching contact found by position, fallback to net wrench approach
    if not found_match:
        # Retrieve the friction coefficient for the contact's associated material
        target_material = contact_material_new[cid]
        target_mu = target_material[0]

        # Retrieve the body indices and states for the contact's associated bodies
        # NOTE: If body A is static, then its velocity contribution is zero by definition
        v_Ak = wp.vec3f(0.0)
        if bid_AB[0] >= 0:
            u_A = body_u_i[bid_AB[0]]
            r_A = wp.transform_get_translation(body_q_i[bid_AB[0]])
            r_Ak_target = contact_position_A_new[cid]
            W_Ak_T = wp.transpose(contact_wrench_matrix_from_points(r_Ak_target, r_A))
            v_Ak = W_Ak_T @ u_A
        u_B = body_u_i[bid_AB[1]]
        r_B = wp.transform_get_translation(body_q_i[bid_AB[1]])
        W_Bk_T = wp.transpose(contact_wrench_matrix_from_points(r_Bk_target, r_B))
        v_Bk = W_Bk_T @ u_B

        # Compute the new contact velocity based on the measured body motion
        # project to the contact frame and set normal component to zero
        # NOTE: We only need to consider tangential velocity for warm-starting
        # as the normal velocity should always be non-negative in the local
        # contact frame, and positive if the solver computes an opening contact
        # thus, for warm-starting we only need to consider the tangential velocity
        target_velocity = wp.transpose(R_k_target) @ (v_Bk - v_Ak)
        target_velocity.z = wp.max(target_velocity.z, 0.0)

        # Iterate through all old contacts with the same key and accumulate net body-com wrench
        # NOTE: We only need body B since it is the body on which the contact reaction acts positively
        geom_pair_force_body_B = wp.vec3f(0.0)
        k = wp.int32(0)
        old_key = sorted_contact_keys_old[start]
        while target_key == old_key:
            # Retrieve the old contact index from the sorted->unsorted map
            cid_old = sorted_to_unsorted_map_old[start + k]

            # Load old contact data for the old contact
            q_k_old = contact_frame_old[cid_old]
            lambda_k_old = contact_reaction_old[cid_old]

            # Accumulate the old contact's contribution to the geom-pair net force on body B
            geom_pair_force_body_B += wp.quat_to_matrix(q_k_old) @ lambda_k_old

            # Update the current old-key to check in the next iteration
            k += 1
            if start + k >= num_active_old:
                break
            old_key = sorted_contact_keys_old[start + k]

        # Average the net body-com force over the current contacts for this geometry pair.
        contact_force_uniform_new = (1.0 / wp.float32(current_pair_contact_counts[start])) * geom_pair_force_body_B

        # Project to the new contact frame and local
        # friction cone to obtain the contact reaction
        target_reaction = wp.transpose(R_k_target) @ contact_force_uniform_new
        target_reaction = project_to_coulomb_cone(target_reaction, target_mu)

    current_pair_contact_count = current_pair_contact_counts[start]
    if balance_tangential and current_pair_contact_count > 0:
        tangent_force_uniform = tangent_force_sums_old[start] / wp.float32(current_pair_contact_count)
        tangent_local = wp.transpose(R_k_target) @ tangent_force_uniform
        tangent_norm = wp.length(wp.vec2f(tangent_local.x, tangent_local.y))
        tangent_limit = contact_material_new[cid][0] * wp.max(target_reaction.z, 0.0)
        if tangent_norm > tangent_limit and tangent_norm > 0.0:
            tangent_local *= tangent_limit / tangent_norm
        target_reaction = wp.vec3f(tangent_local.x, tangent_local.y, target_reaction.z)

    # Store the new contact reaction and velocity
    # NOTE: These will remain zero if no matching contact is found
    contact_reaction_new[cid] = target_reaction
    contact_velocity_new[cid] = target_velocity


###
# Launchers
###


def warmstart_limits_by_matched_jid_dof_key(
    sorter: KeySorter,
    cache: LimitsKaminoData,
    limits: LimitsKaminoData,
):
    """
    Warm-starts limits by matching joint-DoF index-pair keys.

    Args:
        sorter: The key sorter used to sort cached limit keys.
        cache: The cached limits data from the previous simulation step.
        limits: The current limits data to be warm-started.
    """
    # First sort the keys of cached limits to facilitate binary search
    sorter.sort(num_active_keys=cache.model_active_limits, keys=cache.key)

    # Launch kernel to warmstart limits by matching jid keys
    wp.launch(
        kernel=_warmstart_limits_by_matched_jid_dof_key,
        dim=limits.model_max_limits_host,
        inputs=[
            # Inputs - Previous:
            sorter.sorted_keys,
            sorter.sorted_to_unsorted_map,
            cache.model_active_limits,
            cache.velocity,
            cache.reaction,
            # Inputs - Next:
            limits.model_active_limits,
            limits.key,
            # Outputs:
            limits.reaction,
            limits.velocity,
        ],
        device=sorter.device,
    )


def warmstart_contacts_by_matched_geom_pair_key_and_position(
    model: ModelKamino,
    data: DataKamino,
    sorter: KeySorter,
    cache: ContactsKaminoData,
    contacts: ContactsKaminoData,
    tolerance: wp.float32 | None = None,
    balance_tangential: bool = False,
    tangent_force_sums: wp.array[wp.vec3f] | None = None,
    pair_contact_counts: wp.array[wp.int32] | None = None,
):
    """
    Warm-starts contacts by matching geom-pair keys and contact point positions.

    Args:
        model: The model containing simulation parameters.
        data: The model data containing body states.
        sorter: The key sorter used to sort cached contact keys.
        cache: The cached contacts data from the previous simulation step.
        contacts: The current contacts data to be warm-started.
        balance_tangential: Whether to distribute the cached pair tangent force uniformly.
        tangent_force_sums: Scratch storage for cached geometry-pair tangent forces. Shape
            ``(cache.model_max_contacts_host,)``.
        pair_contact_counts: Scratch storage for cached geometry-pair contact counts. Shape
            ``(cache.model_max_contacts_host,)``.
    """
    # Define tolerance for matching contact points based on distance after accounting for body motion
    if tolerance is None:
        tolerance = wp.float32(1e-5)

    # First sort the keys of cached contacts to facilitate binary search
    sorter.sort(num_active_keys=cache.model_active_contacts, keys=cache.key)

    if tangent_force_sums is None or pair_contact_counts is None:
        raise ValueError("Tangent-force warm-start scratch arrays must be provided.")
    if balance_tangential:
        wp.launch(
            kernel=_aggregate_cached_contact_tangents,
            dim=cache.model_max_contacts_host,
            inputs=[
                sorter.sorted_keys,
                sorter.sorted_to_unsorted_map,
                cache.model_active_contacts,
                cache.frame,
                cache.reaction,
                tangent_force_sums,
                pair_contact_counts,
            ],
            device=model.device,
        )

    # Launch kernel to warmstart contacts by matching geom-pair keys and contact point positions
    wp.launch(
        kernel=_warmstart_contacts_by_matched_geom_pair_key_and_position,
        dim=contacts.model_max_contacts_host,
        inputs=[
            # Inputs - Common:
            contacts.matched_slots,
            cache.key,
            tolerance,
            wp.bool(balance_tangential),
            model.time.dt,
            data.bodies.q_i,
            data.bodies.u_i,
            # Inputs - Previous:
            sorter.sorted_keys,
            sorter.sorted_to_unsorted_map,
            cache.model_active_contacts,
            cache.position_B,
            cache.frame,
            cache.reaction,
            cache.velocity,
            tangent_force_sums,
            pair_contact_counts,
            # Inputs - Next:
            contacts.model_active_contacts,
            contacts.key,
            contacts.wid,
            contacts.bid_AB,
            contacts.position_B,
            contacts.frame,
            contacts.material,
            # Outputs:
            contacts.reaction,
            contacts.velocity,
        ],
        device=model.device,
    )


def warmstart_contacts_from_geom_pair_net_force(
    data: DataKamino,
    sorter: KeySorter,
    cache: ContactsKaminoData,
    contacts: ContactsKaminoData,
):
    """
    Warm-starts contacts by matching geom-pair keys and contact point positions.

    Args:
        model: The model containing simulation parameters.
        data: The model data containing body states.
        sorter: The key sorter used to sort cached contact keys.
        cache: The cached contacts data from the previous simulation step.
        contacts: The current contacts data to be warm-started.
    """
    # First sort the keys of cached contacts to facilitate binary search
    sorter.sort(num_active_keys=cache.model_active_contacts, keys=cache.key)

    # Launch kernel to warmstart contacts by matching geom-pair keys and contact point positions
    wp.launch(
        kernel=_warmstart_contacts_from_geom_pair_net_force,
        dim=contacts.model_max_contacts_host,
        inputs=[
            # Inputs - Common:
            data.bodies.q_i,
            data.bodies.u_i,
            # Inputs - Previous:
            sorter.sorted_keys,
            sorter.sorted_to_unsorted_map,
            cache.model_active_contacts,
            cache.frame,
            cache.reaction,
            # Inputs - Next:
            contacts.model_active_contacts,
            contacts.key,
            contacts.bid_AB,
            contacts.position_A,
            contacts.position_B,
            contacts.frame,
            contacts.material,
            # Outputs:
            contacts.reaction,
            contacts.velocity,
        ],
        device=sorter.device,
    )


def warmstart_contacts_by_matched_geom_pair_key_and_position_with_net_force_backup(
    model: ModelKamino,
    data: DataKamino,
    sorter: KeySorter,
    cache: ContactsKaminoData,
    contacts: ContactsKaminoData,
    tolerance: wp.float32 | None = None,
    balance_tangential: bool = False,
    tangent_force_sums: wp.array[wp.vec3f] | None = None,
    pair_contact_counts: wp.array[wp.int32] | None = None,
    current_pair_contact_counts: wp.array[wp.int32] | None = None,
):
    """
    Warm-starts contacts by matching geom-pair keys and contact point positions.

    Args:
        model: The model containing simulation parameters.
        data: The model data containing body states.
        sorter: The key sorter used to sort cached contact keys.
        cache: The cached contacts data from the previous simulation step.
        contacts: The current contacts data to be warm-started.
        tolerance: Contact-point matching tolerance [m].
        balance_tangential: Whether to distribute cached pair tangent force uniformly.
        tangent_force_sums: Scratch storage for cached geometry-pair tangent forces. Shape
            ``(cache.model_max_contacts_host,)``.
        pair_contact_counts: Scratch storage for cached geometry-pair contact counts. Shape
            ``(cache.model_max_contacts_host,)``.
        current_pair_contact_counts: Scratch storage for current geometry-pair contact counts. Shape
            ``(contacts.model_max_contacts_host,)``.
    """
    # Define tolerance for matching contact points based on distance after accounting for body motion
    if tolerance is None:
        tolerance = wp.float32(1e-5)

    # First sort the keys of cached contacts to facilitate binary search
    sorter.sort(num_active_keys=cache.model_active_contacts, keys=cache.key)

    if balance_tangential and (tangent_force_sums is None or pair_contact_counts is None):
        raise ValueError("Tangent-force warm-start scratch arrays must be provided.")
    if current_pair_contact_counts is None:
        raise ValueError("Current pair-count scratch must be provided.")
    if tangent_force_sums is None:
        tangent_force_sums = cache.reaction
    if pair_contact_counts is None:
        pair_contact_counts = cache.wid
    if balance_tangential:
        wp.launch(
            kernel=_aggregate_cached_contact_tangents,
            dim=cache.model_max_contacts_host,
            inputs=[
                sorter.sorted_keys,
                sorter.sorted_to_unsorted_map,
                cache.model_active_contacts,
                cache.frame,
                cache.reaction,
                tangent_force_sums,
                pair_contact_counts,
            ],
            device=model.device,
        )

    current_pair_contact_counts.zero_()
    wp.launch(
        kernel=_count_current_contacts_by_cached_pair,
        dim=contacts.model_max_contacts_host,
        inputs=[
            sorter.sorted_keys,
            cache.model_active_contacts,
            contacts.key,
            contacts.model_active_contacts,
            current_pair_contact_counts,
        ],
        device=model.device,
    )

    # Launch kernel to warmstart contacts by matching geom-pair keys and contact point positions
    wp.launch(
        kernel=_warmstart_contacts_by_matched_geom_pair_key_and_position_with_net_force_backup,
        dim=contacts.model_max_contacts_host,
        inputs=[
            # Inputs - Common:
            contacts.matched_slots,
            cache.key,
            tolerance,
            wp.bool(balance_tangential),
            model.time.dt,
            data.bodies.q_i,
            data.bodies.u_i,
            # Inputs - Previous:
            sorter.sorted_keys,
            sorter.sorted_to_unsorted_map,
            cache.model_active_contacts,
            cache.position_B,
            cache.frame,
            cache.reaction,
            cache.velocity,
            tangent_force_sums,
            current_pair_contact_counts,
            # Inputs - Next:
            contacts.model_active_contacts,
            contacts.key,
            contacts.wid,
            contacts.bid_AB,
            contacts.position_A,
            contacts.position_B,
            contacts.frame,
            contacts.material,
            # Outputs:
            contacts.reaction,
            contacts.velocity,
        ],
        device=model.device,
    )


###
# Interfaces
###


class WarmstarterLimits:
    """
    Provides a unified mechanism for warm-starting unilateral limit constraints.
    """

    def __init__(self, limits: LimitsKamino | None = None):
        """
        Initializes the limits warmstarter using the allocations of the provided limits container.

        Args:
            limits: The limits container whose allocations are used to initialize the warmstarter.
        """
        # Store the device of the provided contacts container
        self._device: wp.DeviceLike = limits.device if limits is not None else None

        # Declare the internal limits cache
        self._cache: LimitsKaminoData | None = None

        # Check if the limits container has allocations and skip cache allocations if not
        if limits is None or (limits is not None and limits.model_max_limits_host <= 0):
            return

        # Allocate contact data cache based on the those of the provided contacts container
        with wp.ScopedDevice(self._device):
            self._cache = LimitsKaminoData(
                model_max_limits_host=limits.model_max_limits_host,
                world_max_limits_host=limits.world_max_limits_host,
                model_active_limits=wp.zeros_like(limits.model_active_limits),
                key=wp.zeros_like(limits.key),
                velocity=wp.zeros_like(limits.velocity),
                reaction=wp.zeros_like(limits.reaction),
                wid=wp.zeros_like(limits.wid),
            )

        # Create a key sorter that can handle the maximum number of contacts
        self._sorter = KeySorter(max_num_keys=limits.model_max_limits_host, device=self._device)

    @property
    def device(self) -> wp.DeviceLike:
        """
        Returns the device on which the warmstarter operates.
        """
        return self._device

    @property
    def cache(self) -> LimitsKaminoData | None:
        """
        Returns the internal limits cache data.
        """
        return self._cache

    def warmstart(self, limits: LimitsKamino):
        """
        Warm-starts the provided contacts container using the internal cache.

        The current implementation matches contacts based on geom-pair keys and contact point positions.

        Args:
            model: The model containing simulation parameters.
            data: The model data containing body states.
            limits: The limits container to warm-start.
        """
        # Early exit if no cache is allocated
        if self._cache is None:
            return

        # Otherwise, perform warm-starting using matched jid-dof keys
        warmstart_limits_by_matched_jid_dof_key(
            sorter=self._sorter,
            cache=self._cache,
            limits=limits.data,
        )

    def update(self, limits: LimitsKamino | None = None):
        """
        Updates the warmstarter's internal cache with the provided limits data.

        Args:
            limits: The limits container from which to update the cache.
        """
        # Early exit if no cache is allocated or no limits data is provided
        if self._cache is None or limits is None:
            return

        # Otherwise, copy over the limits data to the internal cache
        wp.copy(self._cache.model_active_limits, limits.model_active_limits)
        wp.copy(self._cache.key, limits.key)
        wp.copy(self._cache.velocity, limits.velocity)
        wp.copy(self._cache.reaction, limits.reaction)
        wp.copy(self._cache.wid, limits.wid)

    def reset(self, world_mask: wp.array[wp.bool] | None = None):
        """
        Resets the warmstarter's internal cache, for all or a subset of the worlds.

        Args:
            world_mask: If provided, cached data is invalidated for designated worlds (`True` in the mask),
                so that new active limits in these worlds won't match any cached active limit.
                Otherwise, the entire cache is zeroed out.
        """
        if self._cache is None:
            return
        if world_mask is not None:
            wp.launch(
                _invalidate_keys_from_select_worlds,
                dim=self._cache.model_max_limits_host,
                inputs=[self._cache.wid, self._cache.key, world_mask],
                device=self.device,
            )
        else:
            self._cache.model_active_limits.zero_()
            self._cache.key.fill_(make_bitmask(63))
            self._cache.reaction.zero_()
            self._cache.velocity.zero_()


class WarmstarterContacts:
    """
    Provides a unified mechanism for warm-starting unilateral contact constraints.

    This class supports multiple warm-starting strategies, selectable via the `Method` enum:
    - `KEY_AND_POSITION`:
        Warm-starts contacts by matching geom-pair keys and contact-point positions.
    - `KEY_AND_POSITION_WITH_TANGENTIAL_NET_FORCE`:
        Warm-starts contacts by matching geom-pair keys and contact-point positions,
        while distributing the cached net tangential force uniformly across the geom-pair.
    - `GEOM_PAIR_NET_FORCE`:
        Warm-starts contacts using the net body-CoM contact force per geom-pair.
    - `GEOM_PAIR_NET_WRENCH`:
        Warm-starts contacts using the net body-CoM contact wrench per geom-pair.
    - `KEY_AND_POSITION_WITH_NET_FORCE_BACKUP`:
        Warm-starts contacts by matching geom-pair keys and contact-point positions,
        with a backup strategy using the net body-CoM contact force per geom-pair.
    - `KEY_AND_POSITION_WITH_NET_FORCE_BACKUP_AND_TANGENTIAL_NET_FORCE`:
        Same as `KEY_AND_POSITION_WITH_NET_FORCE_BACKUP`, but adds uniform cached
        tangential-force balancing.
    - `KEY_AND_POSITION_WITH_NET_WRENCH_BACKUP`:
        Warm-starts contacts by matching geom-pair keys and contact-point positions,
        with a backup strategy using the net body-CoM contact wrench per geom-pair.

    Geom-pair keys are unique identifiers for pairs of geometries involved in contacts,
    allowing for efficient matching of contacts across simulation steps. This class leverages
    the :class:`KeySorter` utility to facilitate rapid searching and matching of contacts
    based on these keys using Warp's Radix Sort operations.
    """

    class Method(IntEnum):
        """Defines the different warm-starting modes available for contacts."""

        KEY_AND_POSITION = 0
        """Warm-starts contacts by matching geom-pair keys and contact-point positions."""

        GEOM_PAIR_NET_FORCE = 1
        """Warm-starts contacts using the net body-CoM contact force per geom-pair."""

        GEOM_PAIR_NET_WRENCH = 2
        """Warm-starts contacts using the net body-CoM contact wrench per geom-pair."""

        KEY_AND_POSITION_WITH_NET_FORCE_BACKUP = 3
        """
        Warm-starts contacts by matching geom-pair keys and contact-point positions,
        with a backup strategy using the net body-CoM contact force per geom-pair.
        """

        KEY_AND_POSITION_WITH_NET_WRENCH_BACKUP = 4
        """
        Warm-starts contacts by matching geom-pair keys and contact-point positions,
        with a backup strategy using the net body-CoM contact wrench per geom-pair.
        """

        KEY_AND_POSITION_WITH_TANGENTIAL_NET_FORCE = 5
        """
        Warm-start contacts by matching geom-pair keys and contact-point positions,
        while distributing the cached net tangential force uniformly across the geom-pair.
        """

        KEY_AND_POSITION_WITH_NET_FORCE_BACKUP_AND_TANGENTIAL_NET_FORCE = 6
        """
        Same as `KEY_AND_POSITION_WITH_NET_FORCE_BACKUP`, but adds uniform cached
        tangential-force balancing.
        """

        @classmethod
        def from_string(cls, s: str) -> WarmstarterContacts.Method:
            """Converts a string to a WarmstarterContacts.Method enum value."""
            try:
                return cls[s.upper()]
            except KeyError as e:
                raise ValueError(
                    f"Invalid WarmstarterContacts.Method: {s}. Valid options are: {[e.name for e in cls]}"
                ) from e

        @override
        def __str__(self):
            """Returns a string representation of the WarmstarterContacts.Method."""
            return f"WarmstarterContacts.Method.{self.name} ({self.value})"

        @override
        def __repr__(self):
            """Returns a string representation of the WarmstarterContacts.Method."""
            return self.__str__()

    def __init__(
        self,
        contacts: ContactsKamino | None = None,
        method: Method = Method.KEY_AND_POSITION,
        tolerance: float = 1e-5,
    ):
        """
        Initializes the contacts warmstarter using the allocations of the provided contacts container.

        Args:
            contacts: The contacts container whose allocations are used to initialize the warmstarter.
            method: The warm-starting method to use.
            tolerance: The tolerance used for matching contact point positions.
                Must be a floating-point value specified in meters, and within the range `[0, +inf)`.
                Setting this to `0.0` requires exact position matches, effectively disabling position-based matching.
        """
        # Store the specified warm-starting configurations
        self._method: WarmstarterContacts.Method = method
        self._tolerance: wp.float32 = wp.float32(tolerance)

        # Set the device to use as that of the provided contacts container
        self._device: wp.DeviceLike = contacts.device if contacts is not None else None

        # Declare the internal contacts cache
        self._cache: ContactsKaminoData | None = None
        self._tangent_force_sums: wp.array[wp.vec3f] | None = None
        self._pair_contact_counts: wp.array[wp.int32] | None = None
        self._current_pair_contact_counts: wp.array[wp.int32] | None = None

        # Check if the contacts container has allocations and skip cache allocations if not
        if contacts is None or (contacts is not None and contacts.model_max_contacts_host <= 0):
            return

        # Allocate contact data cache based on the those of the provided contacts container
        with wp.ScopedDevice(self._device):
            self._cache = ContactsKaminoData(
                model_max_contacts_host=contacts.model_max_contacts_host,
                world_max_contacts_host=contacts.world_max_contacts_host,
                model_active_contacts=wp.zeros_like(contacts.model_active_contacts),
                bid_AB=wp.full_like(contacts.bid_AB, value=wp.vec2i(-1, -1)),
                position_A=wp.zeros_like(contacts.position_A),
                position_B=wp.zeros_like(contacts.position_B),
                frame=wp.zeros_like(contacts.frame),
                key=wp.zeros_like(contacts.key),
                velocity=wp.zeros_like(contacts.velocity),
                reaction=wp.zeros_like(contacts.reaction),
                wid=wp.zeros_like(contacts.wid),
            )
            self._tangent_force_sums = wp.zeros_like(contacts.reaction)
            self._pair_contact_counts = wp.zeros(contacts.model_max_contacts_host, dtype=wp.int32, device=self._device)
            self._current_pair_contact_counts = wp.zeros(
                contacts.model_max_contacts_host, dtype=wp.int32, device=self._device
            )

        # Create a key sorter that can handle the maximum number of contacts
        self._sorter = KeySorter(max_num_keys=contacts.model_max_contacts_host, device=self._device)

    @property
    def device(self) -> wp.DeviceLike:
        """
        Returns the device on which the warmstarter operates.
        """
        return self._device

    @property
    def cache(self) -> ContactsKaminoData | None:
        """
        Returns the internal contacts cache data.
        """
        return self._cache

    def warmstart(self, model: ModelKamino, data: DataKamino, contacts: ContactsKamino):
        """
        Warm-starts the provided contacts container using the internal cache.

        The current implementation matches contacts based on geom-pair keys and contact point positions.

        Args:
            model: The model containing simulation parameters.
            data: The model data containing body states.
            contacts: The contacts container to warm-start.
        """
        # Early exit if no cache is allocated
        if self._cache is None:
            return

        # Otherwise, perform warm-starting using the selected method
        match self._method:
            case WarmstarterContacts.Method.KEY_AND_POSITION:
                warmstart_contacts_by_matched_geom_pair_key_and_position(
                    model=model,
                    data=data,
                    sorter=self._sorter,
                    cache=self._cache,
                    contacts=contacts.data,
                    tolerance=self._tolerance,
                    tangent_force_sums=self._tangent_force_sums,
                    pair_contact_counts=self._pair_contact_counts,
                )

            case WarmstarterContacts.Method.KEY_AND_POSITION_WITH_TANGENTIAL_NET_FORCE:
                warmstart_contacts_by_matched_geom_pair_key_and_position(
                    model=model,
                    data=data,
                    sorter=self._sorter,
                    cache=self._cache,
                    contacts=contacts.data,
                    tolerance=self._tolerance,
                    balance_tangential=True,
                    tangent_force_sums=self._tangent_force_sums,
                    pair_contact_counts=self._pair_contact_counts,
                )

            case WarmstarterContacts.Method.GEOM_PAIR_NET_FORCE:
                warmstart_contacts_from_geom_pair_net_force(
                    data=data,
                    sorter=self._sorter,
                    cache=self._cache,
                    contacts=contacts.data,
                )

            case WarmstarterContacts.Method.GEOM_PAIR_NET_WRENCH:
                raise NotImplementedError("WarmstarterContacts.Method.GEOM_PAIR_NET_WRENCH is not yet implemented.")

            case WarmstarterContacts.Method.KEY_AND_POSITION_WITH_NET_FORCE_BACKUP:
                warmstart_contacts_by_matched_geom_pair_key_and_position_with_net_force_backup(
                    model=model,
                    data=data,
                    sorter=self._sorter,
                    cache=self._cache,
                    contacts=contacts.data,
                    tolerance=self._tolerance,
                    current_pair_contact_counts=self._current_pair_contact_counts,
                )

            case WarmstarterContacts.Method.KEY_AND_POSITION_WITH_NET_FORCE_BACKUP_AND_TANGENTIAL_NET_FORCE:
                warmstart_contacts_by_matched_geom_pair_key_and_position_with_net_force_backup(
                    model=model,
                    data=data,
                    sorter=self._sorter,
                    cache=self._cache,
                    contacts=contacts.data,
                    tolerance=self._tolerance,
                    balance_tangential=True,
                    tangent_force_sums=self._tangent_force_sums,
                    pair_contact_counts=self._pair_contact_counts,
                    current_pair_contact_counts=self._current_pair_contact_counts,
                )

            case WarmstarterContacts.Method.KEY_AND_POSITION_WITH_NET_WRENCH_BACKUP:
                raise NotImplementedError(
                    "WarmstarterContacts.Method.KEY_AND_POSITION_WITH_NET_WRENCH_BACKUP is not yet implemented."
                )

            case _:
                raise ValueError(
                    f"Unknown WarmstarterContacts.Method: {int(self._method)}"
                    "Supported methods are:"
                    "  - KEY_AND_POSITION (0),"
                    "  - GEOM_PAIR_NET_FORCE (1),"
                    "  - GEOM_PAIR_NET_WRENCH (2),"
                    "  - KEY_AND_POSITION_WITH_NET_FORCE_BACKUP (3),"
                    "  - KEY_AND_POSITION_WITH_NET_WRENCH_BACKUP (4),"
                    "  - KEY_AND_POSITION_WITH_TANGENTIAL_NET_FORCE (5),"
                    "  - KEY_AND_POSITION_WITH_NET_FORCE_BACKUP_AND_TANGENTIAL_NET_FORCE (6)."
                )

    def update(self, contacts: ContactsKamino | None = None):
        """
        Updates the warmstarter's internal cache with the provided contacts data.

        Args:
            contacts: The contacts container from which to update the cache.
        """
        # Early exit if no cache is allocated or no contacts data is provided
        if self._cache is None or contacts is None:
            return

        # Otherwise, copy over the contacts data to the internal cache
        wp.copy(self._cache.model_active_contacts, contacts.model_active_contacts)
        wp.copy(self._cache.bid_AB, contacts.bid_AB)
        wp.copy(self._cache.position_A, contacts.position_A)
        wp.copy(self._cache.position_B, contacts.position_B)
        wp.copy(self._cache.frame, contacts.frame)
        wp.copy(self._cache.key, contacts.key)
        wp.copy(self._cache.velocity, contacts.velocity)
        wp.copy(self._cache.reaction, contacts.reaction)
        wp.copy(self._cache.wid, contacts.wid)

    def reset(self, world_mask: wp.array[wp.bool] | None = None):
        """
        Resets the warmstarter's internal cache, for all or a subset of the worlds.

        Args:
            world_mask: If provided, cached data is invalidated for designated worlds (`True` in the mask),
                so that new contacts in these worlds won't match any cached contact.
                Otherwise, the entire cache is zeroed out.
        """
        if self._cache is None or self._cache.model_active_contacts is None:
            return
        if world_mask is not None:
            wp.launch(
                _invalidate_keys_from_select_worlds,
                dim=self._cache.model_max_contacts_host,
                inputs=[self._cache.wid, self._cache.key, world_mask],
                device=self.device,
            )
        else:
            self._cache.model_active_contacts.zero_()
            self._cache.bid_AB.fill_(wp.vec2i(-1, -1))
            self._cache.position_A.zero_()
            self._cache.position_B.zero_()
            self._cache.frame.zero_()
            self._cache.key.fill_(make_bitmask(63))
            self._cache.reaction.zero_()
            self._cache.velocity.zero_()
