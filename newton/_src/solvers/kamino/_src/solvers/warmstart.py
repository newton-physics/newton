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
also considering contact point positions to ensure accurate matching.

For contacts, if a direct match based on position is not found, optional fallback mechanisms using
the net force/wrench on the associated body CoMs are employed to estimate the warm-started reaction.

See the :class:`WarmstarterLimits` and :class:`WarmstarterContacts` classes for detailed usage.
"""

from __future__ import annotations

from enum import IntEnum

import warp as wp

from .....core.types import override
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


def _check_cache_capacity(what: str, sources: list[wp.array], destinations: list[wp.array]):
    """Raise if a source array is longer than the cache array it is copied to.

    The copy kernels index every pair with the same range and only guard the read, so a source
    longer than its cache array would write past it. The check reads host-side shapes only.
    """
    for src, dst in zip(sources, destinations, strict=True):
        if src.shape[0] > dst.shape[0]:
            raise ValueError(
                f"The {what} to cache hold arrays of {src.shape[0]} elements, "
                f"more than the {dst.shape[0]} elements of the warmstart cache they are copied to."
            )


@wp.kernel
def _copy_limits_to_cache(
    # Inputs:
    limits_model_active_limits: wp.array[wp.int32],
    limits_key: wp.array[wp.uint64],
    limits_velocity: wp.array[wp.float32],
    limits_reaction: wp.array[wp.float32],
    limits_wid: wp.array[wp.int32],
    # Outputs:
    cache_model_active_limits: wp.array[wp.int32],
    cache_key: wp.array[wp.uint64],
    cache_velocity: wp.array[wp.float32],
    cache_reaction: wp.array[wp.float32],
    cache_wid: wp.array[wp.int32],
):
    """Copies the limits data to the warm-start cache in one launch (one operation instead of one copy per array)."""
    i = wp.tid()
    if i < limits_model_active_limits.shape[0]:
        cache_model_active_limits[i] = limits_model_active_limits[i]
    if i < limits_key.shape[0]:
        cache_key[i] = limits_key[i]
    if i < limits_velocity.shape[0]:
        cache_velocity[i] = limits_velocity[i]
    if i < limits_reaction.shape[0]:
        cache_reaction[i] = limits_reaction[i]
    if i < limits_wid.shape[0]:
        cache_wid[i] = limits_wid[i]


@wp.kernel
def _copy_contacts_to_cache(
    # Inputs:
    contacts_model_active_contacts: wp.array[wp.int32],
    contacts_bid_AB: wp.array[wp.vec2i],
    contacts_position_A: wp.array[wp.vec3f],
    contacts_position_B: wp.array[wp.vec3f],
    contacts_frame: wp.array[wp.quatf],
    contacts_key: wp.array[wp.uint64],
    contacts_velocity: wp.array[wp.vec3f],
    contacts_reaction: wp.array[wp.vec3f],
    contacts_wid: wp.array[wp.int32],
    # Outputs:
    cache_model_active_contacts: wp.array[wp.int32],
    cache_bid_AB: wp.array[wp.vec2i],
    cache_position_A: wp.array[wp.vec3f],
    cache_position_B: wp.array[wp.vec3f],
    cache_frame: wp.array[wp.quatf],
    cache_key: wp.array[wp.uint64],
    cache_velocity: wp.array[wp.vec3f],
    cache_reaction: wp.array[wp.vec3f],
    cache_wid: wp.array[wp.int32],
):
    """Copies the contacts data to the warm-start cache in one launch (one operation instead of one copy per array)."""
    i = wp.tid()
    if i < contacts_model_active_contacts.shape[0]:
        cache_model_active_contacts[i] = contacts_model_active_contacts[i]
    if i < contacts_bid_AB.shape[0]:
        cache_bid_AB[i] = contacts_bid_AB[i]
    if i < contacts_position_A.shape[0]:
        cache_position_A[i] = contacts_position_A[i]
    if i < contacts_position_B.shape[0]:
        cache_position_B[i] = contacts_position_B[i]
    if i < contacts_frame.shape[0]:
        cache_frame[i] = contacts_frame[i]
    if i < contacts_key.shape[0]:
        cache_key[i] = contacts_key[i]
    if i < contacts_velocity.shape[0]:
        cache_velocity[i] = contacts_velocity[i]
    if i < contacts_reaction.shape[0]:
        cache_reaction[i] = contacts_reaction[i]
    if i < contacts_wid.shape[0]:
        cache_wid[i] = contacts_wid[i]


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
def _warmstart_contacts_by_matched_geom_pair_key_and_position(
    # Inputs - Common:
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
    2. Linear scan through matching keys to find matching contact point positions (O(m))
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

    # Iterate through all old contacts with the same key and check if contacts match
    # based on distance of contact points after accounting for associated body motion
    # NOTE: For the comparison, new_idx -> cid, old_idx -> sorted_to_unsorted_map_old[start + k]
    k = wp.int32(0)
    old_key = sorted_contact_keys_old[start]
    found_match = wp.bool(False)
    while target_key == old_key:
        # Retrieve the old contact index from the sorted->unsorted map
        cid_old = sorted_to_unsorted_map_old[start + k]
        r_k_B_old = contact_position_B_old[cid_old]
        W_Bk_T = wp.transpose(contact_wrench_matrix_from_points(r_k_B_old, r_B))
        r_B_candidate = r_k_B_old + dt * (W_Bk_T @ u_B)

        # Compute and check the distance to the target contact positions
        dr_B = wp.length(r_B_candidate - r_B_target)
        if dr_B < tolerance:
            # When a match is found, retrieve the contact reaction and velocity
            # from the old contact and transform them to the new contact frame
            q_k_old = contact_frame_old[cid_old]
            lambda_k_old = contact_reaction_old[cid_old]
            R_k_old = wp.quat_to_matrix(q_k_old)
            v_k_old = contact_velocity_old[cid_old]
            R_k_old_to_new = wp.transpose(R_k_target) @ R_k_old
            target_reaction = R_k_old_to_new @ lambda_k_old
            target_velocity = R_k_old_to_new @ v_k_old
            found_match = wp.bool(True)
            break

        # Update the current old-key to check in the next iteration
        k += 1
        if start + k >= num_active_old:
            break
        old_key = sorted_contact_keys_old[start + k]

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
    """
    Match current contacts to previous timestep contacts using geom-pair keys and relative distance.

    For each current contact, finds matching contact from previous step by:
    1. Binary search on sorted keys (O(log n))
    2. Linear scan through matching keys to find matching contact point positions (O(m))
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
    2. Linear scan through matching keys to find matching contact point positions (O(m))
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

    # Iterate through all old contacts with the same key and check if contacts match
    # based on distance of contact points after accounting for associated body motion
    # NOTE: For the comparison, new_idx -> cid, old_idx -> sorted_to_unsorted_map_old[start + k]
    k = wp.int32(0)
    found_match = wp.int32(0)
    old_key = sorted_contact_keys_old[start]
    while target_key == old_key:
        # Retrieve the old contact index from the sorted->unsorted map
        cid_old = sorted_to_unsorted_map_old[start + k]
        r_k_B_old = contact_position_B_old[cid_old]
        W_Bk_T = wp.transpose(contact_wrench_matrix_from_points(r_k_B_old, r_B))
        r_B_candidate = r_k_B_old + dt * (W_Bk_T @ u_B)

        # Compute and check the distance to the target contact positions
        dr_B = wp.length(r_B_candidate - r_Bk_target)
        if dr_B < tolerance:
            # When a match is found, retrieve the contact reaction and velocity
            # from the old contact and transform them to the new contact frame
            q_k_old = contact_frame_old[cid_old]
            lambda_k_old = contact_reaction_old[cid_old]
            v_k_old = contact_velocity_old[cid_old]
            R_k_old = wp.quat_to_matrix(q_k_old)
            R_k_old_to_new = wp.transpose(R_k_target) @ R_k_old
            target_reaction = R_k_old_to_new @ lambda_k_old
            target_velocity = R_k_old_to_new @ v_k_old
            found_match = wp.int32(1)
            break

        # Update the current old-key to check in the next iteration
        k += 1
        if start + k >= num_active_old:
            break
        old_key = sorted_contact_keys_old[start + k]

    # If no matching contact found by position, fallback to net wrench approach
    if found_match == 0:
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
        sources = [limits.model_active_limits, limits.key, limits.velocity, limits.reaction, limits.wid]
        cache = self._cache
        destinations = [cache.model_active_limits, cache.key, cache.velocity, cache.reaction, cache.wid]
        _check_cache_capacity("limits", sources, destinations)
        wp.launch(
            _copy_limits_to_cache,
            dim=max(a.shape[0] for a in sources),
            inputs=sources,
            outputs=destinations,
            device=cache.key.device,
        )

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
        sources = [
            contacts.model_active_contacts,
            contacts.bid_AB,
            contacts.position_A,
            contacts.position_B,
            contacts.frame,
            contacts.key,
            contacts.velocity,
            contacts.reaction,
            contacts.wid,
        ]
        cache = self._cache
        destinations = [
            cache.model_active_contacts,
            cache.bid_AB,
            cache.position_A,
            cache.position_B,
            cache.frame,
            cache.key,
            cache.velocity,
            cache.reaction,
            cache.wid,
        ]
        _check_cache_capacity("contacts", sources, destinations)
        wp.launch(
            _copy_contacts_to_cache,
            dim=max(a.shape[0] for a in sources),
            inputs=sources,
            outputs=destinations,
            device=cache.key.device,
        )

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
