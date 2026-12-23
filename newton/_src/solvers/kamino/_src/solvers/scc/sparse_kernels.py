# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Sparse Warp kernels for the Kamino SCC solver."""

from functools import cache

import warp as wp

from ...core.math import FLOAT32_EPS
from ...core.types import vec6f
from ...geometry.keying import build_pair_key2, uint64_sentinel_value
from ...linalg.factorize._array_ptr import get_float32_array_offset_ptr
from ...linalg.factorize.llt_blocked import make_llt_blocked_solve_func
from .decoupling import coupled_rows_entry, coupled_rows_product
from .kernels import (
    _FUSED_BILATERAL_BLOCK,
    _FUSED_INEQUALITY_BLOCK,
    _compact_schur_fits,
    _sync_threads,
    bilateral_diagonal_shift,
)
from .projections import (
    contact_friction_normal_load as _contact_friction_normal_load,
)
from .projections import (
    project_box_update as _project_box_update,
)
from .projections import (
    project_contact_normal_update as _project_contact_normal_update,
)
from .projections import (
    project_contact_tangent_update as _project_contact_tangent_update,
)
from .types import SCCConfigStruct, SCCStatus

wp.set_module_options({"deterministic": wp.DeterministicMode.NOT_GUARANTEED, "enable_backward": False})

float32 = wp.float32
int32 = wp.int32
mat33f = wp.mat33f
vec3f = wp.vec3f


@cache
def make_sparse_bilateral_solve_kernel(block_size: int):
    """Prepare, solve and scatter one world's bilateral block in a single CTA."""
    solve = make_llt_blocked_solve_func(block_size)

    @wp.kernel(
        module="unique", module_options={"deterministic": wp.DeterministicMode.NOT_GUARANTEED}, enable_backward=False
    )
    def sparse_bilateral_solve(
        problem_vio: wp.array[int32],
        problem_njc: wp.array[int32],
        problem_v_f: wp.array[float32],
        problem_dim: wp.array[int32],
        response_mio: wp.array[int32],
        response_stride: wp.array[int32],
        coupling: wp.array[float32],
        solution_lambdas: wp.array[float32],
        compact_layout: bool,
        bilateral_dim: wp.array[int32],
        bilateral_vio: wp.array[int32],
        bilateral_P: wp.array[float32],
        L_storage: wp.array2d[float32],
        y: wp.array[float32],
        bilateral_rhs: wp.array[float32],
        bilateral_solution: wp.array[float32],
    ):
        wid, tid = wp.tid()
        L = L_storage[wid]
        njc = problem_njc[wid]
        pvio = problem_vio[wid]
        bvio = bilateral_vio[wid]
        nu = problem_dim[wid] - njc
        stride = response_stride[wid]
        if compact_layout and _compact_schur_fits(njc, nu, stride):
            stride = nu
        workers = 8
        groups = wp.block_dim() // workers
        lane = tid % workers
        for chunk in range((njc + groups - 1) // groups):
            row = chunk * groups + tid // workers
            value = float32(0.0)
            if row < njc:
                for col in range(lane, nu, workers):
                    value += coupling[response_mio[wid] + row * stride + col] * solution_lambdas[pvio + njc + col]
            value = _subgroup_sum(value, workers)
            if row < njc and lane == 0:
                bilateral_rhs[bvio + row] = -bilateral_P[bvio + row] * (value + problem_v_f[pvio + row])
        _sync_threads()
        solve(wid, tid, bilateral_dim, bilateral_vio, L, bilateral_rhs, y, bilateral_solution)
        _sync_threads()
        for row in range(tid, njc, wp.block_dim()):
            solution_lambdas[pvio + row] = bilateral_P[bvio + row] * bilateral_solution[bvio + row]

    return sparse_bilateral_solve


@wp.kernel
def _zero_bilateral_lambdas(
    # Inputs:
    problem_njc: wp.array[int32],
    problem_vio: wp.array[int32],
    # Outputs:
    solution_lambdas: wp.array[float32],
):
    wid, row = wp.tid()

    njc = problem_njc[wid]
    if row >= njc:
        return

    solution_lambdas[problem_vio[wid] + row] = 0.0


@wp.kernel
def _reconstruct_fused_bilateral_solution(
    problem_dim: wp.array[int32],
    problem_njc: wp.array[int32],
    problem_vio: wp.array[int32],
    bilateral_vio: wp.array[int32],
    response_mio: wp.array[int32],
    response_stride: wp.array[int32],
    bilateral_response: wp.array[float32],
    initial_unilateral_lambdas: wp.array[float32],
    bilateral_delta: wp.array[float32],
    enable_compact_schur: wp.bool,
    solution_lambdas: wp.array[float32],
):
    """Recover the exact final bilateral iterate from a fused unilateral solve."""
    wid, row = wp.tid()
    njc = problem_njc[wid]
    if row >= njc:
        return
    vio = problem_vio[wid]
    bvio = bilateral_vio[wid]
    nu = problem_dim[wid] - njc
    value = solution_lambdas[vio + row]
    if enable_compact_schur and nu <= njc:
        offset = response_mio[wid]
        stride = response_stride[wid]
        for unilateral in range(nu):
            delta = solution_lambdas[vio + njc + unilateral] - initial_unilateral_lambdas[vio + njc + unilateral]
            value -= bilateral_response[offset + row * stride + unilateral] * delta
    else:
        value += bilateral_delta[bvio + row]
    solution_lambdas[vio + row] = value


@wp.kernel
def _build_sparse_bilateral_rhs_from_matvec(
    problem_vio: wp.array[int32],
    problem_njc: wp.array[int32],
    problem_v_f: wp.array[float32],
    state_v_aug: wp.array[float32],
    bilateral_vio: wp.array[int32],
    bilateral_P: wp.array[float32],
    bilateral_rhs: wp.array[float32],
):
    """Build the bilateral RHS from matrix-free unilateral row products."""
    wid, row = wp.tid()
    if row < problem_njc[wid]:
        pvio = problem_vio[wid]
        bvio = bilateral_vio[wid]
        bilateral_rhs[bvio + row] = -bilateral_P[bvio + row] * (state_v_aug[pvio + row] + problem_v_f[pvio + row])


@wp.kernel
def _build_sparse_bilateral_rhs(
    # Inputs:
    problem_vio: wp.array[int32],
    problem_njc: wp.array[int32],
    problem_v_f: wp.array[float32],
    problem_dim: wp.array[int32],
    response_mio: wp.array[int32],
    response_stride: wp.array[int32],
    coupling: wp.array[float32],
    solution_lambdas: wp.array[float32],
    compact_layout: bool,
    workers: int32,
    bilateral_vio: wp.array[int32],
    bilateral_P: wp.array[float32],
    # Outputs:
    bilateral_rhs: wp.array[float32],
):
    wid, row, lane = wp.tid()

    njc = problem_njc[wid]
    if row >= njc:
        return

    pvio = problem_vio[wid]
    bvio = bilateral_vio[wid]
    nu = problem_dim[wid] - njc
    stride = response_stride[wid]
    if compact_layout and _compact_schur_fits(njc, nu, stride):
        stride = nu
    value = float32(0.0)
    for col in range(lane, nu, workers):
        value += coupling[response_mio[wid] + row * stride + col] * solution_lambdas[pvio + njc + col]
    value = _subgroup_sum(value, workers)
    if lane == int32(0):
        bilateral_rhs[bvio + row] = -bilateral_P[bvio + row] * (value + problem_v_f[pvio + row])


@wp.kernel
def _gather_sparse_bilateral_gemv(
    world_row_offsets: wp.array[int32],
    row_starts: wp.array[int32],
    row_nzb_indices: wp.array[int32],
    nzb_coords: wp.array2d[int32],
    nzb_values: wp.array[vec6f],
    row_start: wp.array[int32],
    col_start: wp.array[int32],
    problem_njc: wp.array[int32],
    # Regularization:
    eta: wp.array[float32],
    # Vectors:
    body_space: wp.array[float32],
    y: wp.array[float32],
    lambdas: wp.array[float32],
    # Joint-space couplings of decoupled joint rows:
    has_coupled_rows: wp.bool,
    coupled_row: wp.array2d[int32],
    coupled_coef: wp.array2d[float32],
    jacobian_row_scale: wp.array[float32],
):
    wid, row = wp.tid()
    if row >= problem_njc[wid]:
        return

    cached_row = world_row_offsets[wid] + row
    vec_idx = row_start[wid] + row
    value = eta[vec_idx] * lambdas[vec_idx]
    if has_coupled_rows:
        value += coupled_rows_product(vec_idx, row_start[wid], coupled_row, coupled_coef, jacobian_row_scale, lambdas)
    for entry in range(row_starts[cached_row], row_starts[cached_row + 1]):
        index = row_nzb_indices[entry]
        col = col_start[wid] + nzb_coords[index, 1]
        block = nzb_values[index]
        contribution = float32(0.0)
        for j in range(6):
            contribution += block[j] * body_space[col + j]
        value += contribution
    y[vec_idx] = value


@wp.kernel
def _sparse_bilateral_gemv(
    num_nzb: wp.array[int32],
    nzb_start: wp.array[int32],
    nzb_coords: wp.array2d[int32],
    nzb_values: wp.array[vec6f],
    row_start: wp.array[int32],
    col_start: wp.array[int32],
    problem_njc: wp.array[int32],
    eta: wp.array[float32],
    body_space: wp.array[float32],
    y: wp.array[float32],
    lambdas: wp.array[float32],
    has_coupled_rows: wp.bool,
    coupled_row: wp.array2d[int32],
    coupled_coef: wp.array2d[float32],
    jacobian_row_scale: wp.array[float32],
):
    wid, block_idx = wp.tid()
    njc = problem_njc[wid]
    if block_idx < njc:
        vec_idx = row_start[wid] + block_idx
        value = eta[vec_idx] * lambdas[vec_idx]
        if has_coupled_rows:
            value += coupled_rows_product(
                vec_idx, row_start[wid], coupled_row, coupled_coef, jacobian_row_scale, lambdas
            )
        wp.atomic_add(y, vec_idx, value)
    if block_idx < num_nzb[wid]:
        index = nzb_start[wid] + block_idx
        row = nzb_coords[index, 0]
        if row >= 0 and row < njc:
            col = col_start[wid] + nzb_coords[index, 1]
            block = nzb_values[index]
            value = float32(0.0)
            for j in range(6):
                value += block[j] * body_space[col + j]
            wp.atomic_add(y, row_start[wid] + row, value)


@wp.kernel
def _map_bounded_constraints(
    joint_wid: wp.array[int32],
    joint_bid_B: wp.array[int32],
    joint_bid_F: wp.array[int32],
    joint_num_friction_cts: wp.array[int32],
    joint_num_effort_cts: wp.array[int32],
    joint_friction_cts_offset: wp.array[int32],
    joint_effort_cts_offset: wp.array[int32],
    world_cts_offset: wp.array[int32],
    problem_njc: wp.array[int32],
    problem_uio: wp.array[int32],
    # Outputs:
    inequality_bodies: wp.array[wp.vec2i],
):
    """Map every joint's bounded-multiplier rows into the unified inequality topology.

    Friction-row topology is static, but ``inequality_bodies`` is reset every
    step alongside the dynamic limit/contact mappings, so this must be relaunched
    every step too rather than only once at solver finalization.
    """
    jid = wp.tid()
    wid = joint_wid[jid]
    base = problem_uio[wid] - world_cts_offset[wid] - problem_njc[wid]
    pair = wp.vec2i(joint_bid_B[jid], joint_bid_F[jid])
    for row in range(joint_num_friction_cts[jid]):
        inequality_bodies[base + joint_friction_cts_offset[jid] + row] = pair
    for row in range(joint_num_effort_cts[jid]):
        inequality_bodies[base + joint_effort_cts_offset[jid] + row] = pair


@wp.kernel
def _map_active_limits(
    limits_model_active: wp.array[int32],
    limits_wid: wp.array[int32],
    limits_lid: wp.array[int32],
    limits_bids: wp.array[wp.vec2i],
    model_body_inv_mass: wp.array[float32],
    problem_lio: wp.array[int32],
    problem_uio: wp.array[int32],
    problem_nbc: wp.array[int32],
    limit_indices: wp.array[int32],
    inequality_bodies: wp.array[wp.vec2i],
):
    """Map active limits into the unified inequality topology."""
    limit_id = wp.tid()
    if limit_id < limits_model_active[0]:
        wid = limits_wid[limit_id]
        lid = limits_lid[limit_id]
        limit_indices[problem_lio[wid] + lid] = limit_id
        bids = limits_bids[limit_id]
        bid_a = bids[0]
        bid_b = bids[1]
        if bid_a >= int32(0) and model_body_inv_mass[bid_a] <= float32(0.0):
            bid_a = int32(-1)
        if bid_b >= int32(0) and model_body_inv_mass[bid_b] <= float32(0.0):
            bid_b = int32(-1)
        inequality_bodies[problem_uio[wid] + problem_nbc[wid] + lid] = wp.vec2i(bid_a, bid_b)


@wp.kernel
def _map_active_contacts(
    contacts_model_active: wp.array[int32],
    contacts_wid: wp.array[int32],
    contacts_cid: wp.array[int32],
    contacts_bid_AB: wp.array[wp.vec2i],
    model_body_inv_mass: wp.array[float32],
    problem_nbc: wp.array[int32],
    problem_nl: wp.array[int32],
    problem_cio: wp.array[int32],
    problem_uio: wp.array[int32],
    contact_indices: wp.array[int32],
    inequality_bodies: wp.array[wp.vec2i],
):
    """Map active contacts into the unified inequality topology."""
    contact_id = wp.tid()
    if contact_id < contacts_model_active[0]:
        wid = contacts_wid[contact_id]
        cid = contacts_cid[contact_id]
        contact_indices[problem_cio[wid] + cid] = contact_id
        bids = contacts_bid_AB[contact_id]
        bid_a = bids[0]
        bid_b = bids[1]
        if bid_a >= int32(0) and model_body_inv_mass[bid_a] <= float32(0.0):
            bid_a = int32(-1)
        if bid_b >= int32(0) and model_body_inv_mass[bid_b] <= float32(0.0):
            bid_b = int32(-1)
        inequality_bodies[problem_uio[wid] + problem_nbc[wid] + problem_nl[wid] + cid] = wp.vec2i(bid_a, bid_b)


@wp.kernel
def _prepare_contact_pair_sort(
    contacts_model_active: wp.array[int32],
    contacts_gid_AB: wp.array[wp.vec2i],
    sorted_keys: wp.array[wp.uint64],
    sorted_to_unsorted_map: wp.array[int32],
):
    """Prepare explicit geometry-pair keys and source indices for radix sort."""
    contact_id = wp.tid()
    if contact_id < contacts_model_active[0]:
        gids = contacts_gid_AB[contact_id]
        sorted_keys[contact_id] = build_pair_key2(wp.uint32(gids[0]), wp.uint32(gids[1]))
        sorted_to_unsorted_map[contact_id] = contact_id
    else:
        sorted_keys[contact_id] = uint64_sentinel_value()


@wp.kernel
def _prepare_contact_world_sort(
    contacts_model_active: wp.array[int32],
    contacts_wid: wp.array[int32],
    sorted_to_unsorted_map: wp.array[int32],
    sorted_keys: wp.array[wp.uint64],
):
    """Make a second stable contact sort world-major without losing pair order."""
    sorted_id = wp.tid()
    if sorted_id < contacts_model_active[0]:
        contact_id = sorted_to_unsorted_map[sorted_id]
        sorted_keys[sorted_id] = build_pair_key2(wp.uint32(contacts_wid[contact_id]), wp.uint32(sorted_id))
    else:
        sorted_keys[sorted_id] = uint64_sentinel_value()


@wp.kernel
def _prefix_active_contacts_by_world(
    num_worlds: int32,
    problem_nc: wp.array[int32],
    contact_world_starts: wp.array[int32],
):
    """Compute model-active contact offsets after sorting contacts by world."""
    if wp.tid() == 0:
        contact_world_starts[0] = int32(0)
        for wid in range(num_worlds):
            contact_world_starts[wid + int32(1)] = contact_world_starts[wid] + problem_nc[wid]


@wp.kernel
def _map_ordered_active_contacts(
    contacts_model_active: wp.array[int32],
    contacts_wid: wp.array[int32],
    contacts_cid: wp.array[int32],
    contacts_bid_AB: wp.array[wp.vec2i],
    sorted_to_unsorted_map: wp.array[int32],
    contact_world_starts: wp.array[int32],
    model_body_inv_mass: wp.array[float32],
    problem_nbc: wp.array[int32],
    problem_nl: wp.array[int32],
    problem_cio: wp.array[int32],
    problem_uio: wp.array[int32],
    contact_indices: wp.array[int32],
    inequality_bodies: wp.array[wp.vec2i],
    inequality_order: wp.array[int32],
):
    """Map contacts while retaining geometry-pair order in private schedule scratch."""
    sorted_id = wp.tid()
    if sorted_id < contacts_model_active[0]:
        contact_id = sorted_to_unsorted_map[sorted_id]
        wid = contacts_wid[contact_id]
        cid = contacts_cid[contact_id]
        contact_indices[problem_cio[wid] + cid] = contact_id
        bids = contacts_bid_AB[contact_id]
        bid_a = bids[0]
        bid_b = bids[1]
        if bid_a >= int32(0) and model_body_inv_mass[bid_a] <= float32(0.0):
            bid_a = int32(-1)
        if bid_b >= int32(0) and model_body_inv_mass[bid_b] <= float32(0.0):
            bid_b = int32(-1)
        nbc = problem_nbc[wid]
        nl = problem_nl[wid]
        uio = problem_uio[wid]
        uid = nbc + nl + cid
        inequality_bodies[uio + uid] = wp.vec2i(bid_a, bid_b)
        local_sorted_id = sorted_id - contact_world_starts[wid]
        inequality_order[uio + wid + nbc + nl + local_sorted_id] = uid


@wp.kernel
def _mark_contact_group_boundaries(
    contacts_model_active: wp.array[int32],
    sorted_to_unsorted_map: wp.array[int32],
    contacts_cid: wp.array[int32],
    problem_uio: wp.array[int32],
    inequality_bodies: wp.array[wp.vec2i],
    group_flags: wp.array[int32],
):
    sorted_id = wp.tid()
    boundary = int32(0)
    if sorted_id < contacts_model_active[0]:
        boundary = int32(1)
        if sorted_id > int32(0):
            contact_id = sorted_to_unsorted_map[sorted_id]
            previous_id = sorted_to_unsorted_map[sorted_id - int32(1)]
            pair = inequality_bodies[problem_uio[0] + contacts_cid[contact_id]]
            previous_pair = inequality_bodies[problem_uio[0] + contacts_cid[previous_id]]
            boundary = int32(pair[0] != previous_pair[0] or pair[1] != previous_pair[1])
    group_flags[sorted_id] = boundary


@wp.kernel
def _compact_contact_group_starts(
    contacts_model_active: wp.array[int32],
    group_flags: wp.array[int32],
    group_prefix: wp.array[int32],
    compact_group_starts: wp.array[int32],
):
    sorted_id = wp.tid()
    if sorted_id < contacts_model_active[0] and group_flags[sorted_id] != int32(0):
        compact_group_starts[group_prefix[sorted_id] - int32(1)] = sorted_id


@wp.kernel
def _compare_compact_contact_topology(
    contacts_model_active: wp.array[int32],
    group_prefix: wp.array[int32],
    problem_uio: wp.array[int32],
    sorted_to_unsorted_map: wp.array[int32],
    contacts_cid: wp.array[int32],
    inequality_bodies: wp.array[wp.vec2i],
    compact_group_starts: wp.array[int32],
    cached_group_pairs: wp.array[wp.vec2i],
    cached_group_count: wp.array[int32],
    cache_valid: wp.array[int32],
    topology_changed: wp.array[int32],
):
    group = wp.tid()
    nc = contacts_model_active[0]
    num_groups = group_prefix[wp.max(nc - int32(1), int32(0))]
    if nc == int32(0):
        num_groups = int32(0)
    if group == int32(0) and (cache_valid[0] == int32(0) or cached_group_count[0] != num_groups):
        wp.atomic_max(topology_changed, 0, int32(1))
    if cache_valid[0] != int32(0) and cached_group_count[0] == num_groups and group < num_groups:
        contact_id = sorted_to_unsorted_map[compact_group_starts[group]]
        pair = inequality_bodies[problem_uio[0] + contacts_cid[contact_id]]
        cached = cached_group_pairs[group]
        if pair[0] != cached[0] or pair[1] != cached[1]:
            wp.atomic_max(topology_changed, 0, int32(1))


@wp.kernel
def _color_compact_contact_groups(
    contacts_model_active: wp.array[int32],
    group_prefix: wp.array[int32],
    problem_uio: wp.array[int32],
    sorted_to_unsorted_map: wp.array[int32],
    contacts_cid: wp.array[int32],
    inequality_bodies: wp.array[wp.vec2i],
    body_color_nodes: wp.array[int32],
    body_color_masks: wp.array[wp.uint64],
    compact_group_starts: wp.array[int32],
    group_colors: wp.array[int32],
    inequality_num_colors: wp.array[int32],
    contact_group_count: wp.array[int32],
    inequality_color_starts: wp.array[int32],
    groups_by_color: wp.array[int32],
    cached_group_pairs: wp.array[wp.vec2i],
    cached_group_count: wp.array[int32],
    cached_num_colors: wp.array[int32],
    cached_color_starts: wp.array[int32],
    cache_valid: wp.array[int32],
    topology_changed: wp.array[int32],
):
    if wp.tid() != 0:
        return
    num_groups = group_prefix[wp.max(contacts_model_active[0] - int32(1), int32(0))]
    if contacts_model_active[0] == int32(0):
        num_groups = int32(0)
    contact_group_count[0] = num_groups
    uio = problem_uio[0]
    if cache_valid[0] != int32(0) and topology_changed[0] == int32(0):
        num_colors = cached_num_colors[0]
        inequality_num_colors[0] = num_colors
        for color in range(num_colors + int32(1)):
            inequality_color_starts[uio + color] = cached_color_starts[color]
        return
    num_colors = int32(0)
    for group in range(num_groups):
        contact_id = sorted_to_unsorted_map[compact_group_starts[group]]
        pair = inequality_bodies[uio + contacts_cid[contact_id]]
        cached_group_pairs[group] = pair
        color = _greedy_color(pair, body_color_nodes, body_color_masks, num_colors)
        group_colors[group] = color
        num_colors = wp.max(num_colors, color + int32(1))
    inequality_num_colors[0] = num_colors
    for color in range(num_colors + int32(1)):
        inequality_color_starts[uio + color] = int32(0)
    for group in range(num_groups):
        inequality_color_starts[uio + group_colors[group] + int32(1)] += int32(1)
    for color in range(num_colors):
        inequality_color_starts[uio + color + int32(1)] += inequality_color_starts[uio + color]
    for group in range(num_groups):
        color = group_colors[group]
        slot = inequality_color_starts[uio + color]
        groups_by_color[slot] = group
        inequality_color_starts[uio + color] = slot + int32(1)
    previous = int32(0)
    for color in range(num_colors + int32(1)):
        cursor = inequality_color_starts[uio + color]
        inequality_color_starts[uio + color] = previous
        cached_color_starts[color] = previous
        previous = cursor
    cached_group_count[0] = num_groups
    cached_num_colors[0] = num_colors
    cache_valid[0] = int32(1)


@wp.kernel
def _prepare_colored_contact_group_sizes(
    contacts_model_active: wp.array[int32],
    contact_group_count: wp.array[int32],
    compact_group_starts: wp.array[int32],
    groups_by_color: wp.array[int32],
    colored_group_sizes: wp.array[int32],
):
    scheduled_group = wp.tid()
    num_groups = contact_group_count[0]
    nc = contacts_model_active[0]
    if scheduled_group < num_groups:
        group = groups_by_color[scheduled_group]
        start = compact_group_starts[group]
        end = compact_group_starts[group + int32(1)] if group + int32(1) < num_groups else nc
        colored_group_sizes[scheduled_group] = end - start


@wp.kernel
def _expand_colored_contact_groups(
    contacts_model_active: wp.array[int32],
    contact_group_count: wp.array[int32],
    problem_uio: wp.array[int32],
    sorted_to_unsorted_map: wp.array[int32],
    contacts_cid: wp.array[int32],
    compact_group_starts: wp.array[int32],
    groups_by_color: wp.array[int32],
    colored_group_prefix: wp.array[int32],
    inequality_ids_by_color: wp.array[int32],
    inequality_group_starts: wp.array[int32],
):
    scheduled_group = wp.tid()
    nc = contacts_model_active[0]
    num_groups = contact_group_count[0]
    uio = problem_uio[0]
    if scheduled_group < num_groups:
        group = groups_by_color[scheduled_group]
        ordered_start = compact_group_starts[group]
        ordered_end = compact_group_starts[group + int32(1)] if group + int32(1) < num_groups else nc
        slot_end = colored_group_prefix[scheduled_group]
        slot_start = slot_end - (ordered_end - ordered_start)
        inequality_group_starts[uio + scheduled_group] = slot_start
        for ordered_id in range(ordered_start, ordered_end):
            contact_id = sorted_to_unsorted_map[ordered_id]
            inequality_ids_by_color[uio + slot_start + ordered_id - ordered_start] = contacts_cid[contact_id]
    if scheduled_group == num_groups:
        inequality_group_starts[uio + num_groups] = nc


@wp.func_native("""
#if defined(__CUDA_ARCH__)
return ((int)__ffsll((long long)mask)) - 1;
#else
if (mask == 0) return -1;
int position = 0;
while ((mask & 1LL) == 0LL) { mask >>= 1; position++; }
return position;
#endif
""")
def _lowest_set_color(mask: wp.int64) -> wp.int32:
    """Return the lowest set bit, or -1 when no bit is set."""
    ...


@wp.func
def _greedy_color(
    pair: wp.vec2i,
    body_color_nodes: wp.array[int32],
    body_color_masks: wp.array[wp.uint64],
    num_colors: int32,
) -> int32:
    """Return the lowest color free at both nodes of ``pair`` and claim it.

    Negative body ids (the world) impose no constraint. When all 64 mask colors
    are taken, ``num_colors`` is returned: a fresh color is always conflict-free
    and avoids a superlinear search in dense manifolds that share a body.
    """
    node_a = int32(-1)
    node_b = int32(-1)
    forbidden = wp.uint64(0)
    if pair[0] >= int32(0):
        node_a = body_color_nodes[pair[0]]
        forbidden |= body_color_masks[node_a]
    if pair[1] >= int32(0):
        node_b = body_color_nodes[pair[1]]
        forbidden |= body_color_masks[node_b]
    color = _lowest_set_color(wp.int64(forbidden) ^ wp.int64(-1))
    if color < int32(0):
        color = num_colors
    if color < int32(64):
        color_bit = wp.uint64(1) << wp.uint64(color)
        if node_a >= int32(0):
            body_color_masks[node_a] |= color_bit
        if node_b >= int32(0):
            body_color_masks[node_b] |= color_bit
    return color


@wp.kernel
def _color_mapped_scc_inequalities(
    problem_nbc: wp.array[int32],
    problem_nl: wp.array[int32],
    problem_nc: wp.array[int32],
    problem_uio: wp.array[int32],
    inequality_bodies: wp.array[wp.vec2i],
    body_color_nodes: wp.array[int32],
    body_color_masks: wp.array[wp.uint64],
    inequality_colors: wp.array[int32],
    inequality_num_colors: wp.array[int32],
    inequality_ids_by_color: wp.array[int32],
    inequality_color_starts: wp.array[int32],
):
    """Greedily color one world per thread using per-body 64-bit masks.

    This favors the many-small-world workload. Unusually high-degree graphs
    that exhaust 64 colors assign fresh colors without a color cap. The same
    pass emits compact color ranges shared by dense and sparse PGS.

    ``body_color_nodes`` maps each body to the graph node it colors against.
    Distinct nodes per body give body coloring; mapping every body of an
    articulation to one node keeps same-color inequalities decoupled in the
    bilateral Schur complement.
    """
    wid = wp.tid()
    nu = problem_nbc[wid] + problem_nl[wid] + problem_nc[wid]
    uio = problem_uio[wid]
    num_colors = int32(0)
    for uid in range(nu):
        pair = inequality_bodies[uio + uid]
        color = _greedy_color(pair, body_color_nodes, body_color_masks, num_colors)
        inequality_colors[uio + uid] = color
        num_colors = wp.max(num_colors, color + int32(1))

    inequality_num_colors[wid] = num_colors

    schedule_offset = uio + wid
    for color in range(num_colors + int32(1)):
        inequality_color_starts[schedule_offset + color] = int32(0)
    for uid in range(nu):
        color = inequality_colors[uio + uid]
        inequality_color_starts[schedule_offset + color + int32(1)] += int32(1)
    for color in range(num_colors):
        inequality_color_starts[schedule_offset + color + int32(1)] += inequality_color_starts[schedule_offset + color]
    for uid in range(nu):
        color = inequality_colors[uio + uid]
        slot = inequality_color_starts[schedule_offset + color]
        inequality_ids_by_color[uio + slot] = uid
        inequality_color_starts[schedule_offset + color] = slot + int32(1)
    previous = int32(0)
    for color in range(num_colors + int32(1)):
        cursor = inequality_color_starts[schedule_offset + color]
        inequality_color_starts[schedule_offset + color] = previous
        previous = cursor


@wp.kernel
def _group_mapped_scc_inequalities(
    problem_nbc: wp.array[int32],
    problem_nl: wp.array[int32],
    problem_nc: wp.array[int32],
    problem_uio: wp.array[int32],
    inequality_bodies: wp.array[wp.vec2i],
    body_color_nodes: wp.array[int32],
    body_color_masks: wp.array[wp.uint64],
    inequality_colors: wp.array[int32],
    inequality_num_colors: wp.array[int32],
    inequality_ids_by_color: wp.array[int32],
    inequality_color_starts: wp.array[int32],
    inequality_group_starts: wp.array[int32],
    inequality_order: wp.array[int32],
    use_contact_order: wp.bool,
):
    """Color consecutive contact groups and emit group ranges for sparse PGS.

    Groups share a body pair; colors are assigned over ``body_color_nodes``
    as in :func:`_color_mapped_scc_inequalities`, because the general sparse
    PGS kernel updates the groups of one color in parallel.
    """
    wid = wp.tid()
    nbc = problem_nbc[wid]
    nl = problem_nl[wid]
    contact_uid_start = nbc + nl
    nu = contact_uid_start + problem_nc[wid]
    uio = problem_uio[wid]
    num_colors = int32(0)
    previous_color = int32(-1)
    previous_pair = wp.vec2i(-1, -1)
    order_offset = uio + wid
    for ordered_id in range(nu):
        uid = ordered_id
        if use_contact_order and ordered_id >= contact_uid_start:
            uid = inequality_order[order_offset + ordered_id]
        pair = inequality_bodies[uio + uid]
        grouped = ordered_id > contact_uid_start and pair[0] == previous_pair[0] and pair[1] == previous_pair[1]
        color = previous_color
        if not grouped:
            color = _greedy_color(pair, body_color_nodes, body_color_masks, num_colors)
            num_colors = wp.max(num_colors, color + int32(1))
        inequality_colors[uio + uid] = color
        previous_color = color
        previous_pair = pair
    inequality_num_colors[wid] = num_colors
    schedule_offset = uio + wid
    for color in range(num_colors + int32(1)):
        inequality_color_starts[schedule_offset + color] = int32(0)
    for ordered_id in range(nu):
        uid = ordered_id
        if use_contact_order and ordered_id >= contact_uid_start:
            uid = inequality_order[order_offset + ordered_id]
        color = inequality_colors[uio + uid]
        inequality_color_starts[schedule_offset + color + int32(1)] += int32(1)
    for color in range(num_colors):
        inequality_color_starts[schedule_offset + color + int32(1)] += inequality_color_starts[schedule_offset + color]
    for ordered_id in range(nu):
        uid = ordered_id
        if use_contact_order and ordered_id >= contact_uid_start:
            uid = inequality_order[order_offset + ordered_id]
        color = inequality_colors[uio + uid]
        slot = inequality_color_starts[schedule_offset + color]
        inequality_ids_by_color[uio + slot] = uid
        inequality_color_starts[schedule_offset + color] = slot + int32(1)
    previous = int32(0)
    for color in range(num_colors + int32(1)):
        cursor = inequality_color_starts[schedule_offset + color]
        inequality_color_starts[schedule_offset + color] = previous
        previous = cursor
    group_schedule_offset = uio + wid
    group_count = int32(0)
    contact_start = int32(0)
    for color in range(num_colors):
        contact_end = inequality_color_starts[schedule_offset + color + int32(1)]
        inequality_color_starts[schedule_offset + color] = group_count
        previous_uid = int32(-1)
        for slot in range(contact_start, contact_end):
            uid = inequality_ids_by_color[uio + slot]
            pair = inequality_bodies[uio + uid]
            previous_pair = wp.vec2i(-1, -1)
            if previous_uid >= int32(0):
                previous_pair = inequality_bodies[uio + previous_uid]
            new_group = (
                uid < contact_uid_start
                or previous_uid < contact_uid_start
                or pair[0] != previous_pair[0]
                or pair[1] != previous_pair[1]
            )
            if new_group:
                inequality_group_starts[group_schedule_offset + group_count] = slot
                group_count += int32(1)
            previous_uid = uid
        contact_start = contact_end
    inequality_color_starts[schedule_offset + num_colors] = group_count
    inequality_group_starts[group_schedule_offset + group_count] = nu


@wp.kernel
def _assemble_sparse_bilateral_unilateral_coupling(
    bsm_num_nzb: wp.array[int32],
    bsm_nzb_start: wp.array[int32],
    bsm_nzb_coords: wp.array2d[int32],
    mass_weighted_nzb_values: wp.array[vec6f],
    jacobian_nzb_values: wp.array[vec6f],
    problem_dim: wp.array[int32],
    problem_njc: wp.array[int32],
    problem_nbc: wp.array[int32],
    problem_nl: wp.array[int32],
    problem_nc: wp.array[int32],
    problem_lio: wp.array[int32],
    problem_cio: wp.array[int32],
    problem_vio: wp.array[int32],
    problem_P: wp.array[float32],
    limit_indices: wp.array[int32],
    contact_indices: wp.array[int32],
    limit_nzb_offsets: wp.array[int32],
    contact_nzb_offsets: wp.array[int32],
    bilateral_world_row_offsets: wp.array[int32],
    bilateral_row_starts: wp.array[int32],
    bilateral_row_nzb_indices: wp.array[int32],
    response_mio: wp.array[int32],
    response_stride: wp.array[int32],
    coupling: wp.array[float32],
    row_groups: int32,
    compact_layout: wp.bool,
    has_coupled_rows: wp.bool,
    coupled_row: wp.array2d[int32],
    coupled_coef: wp.array2d[float32],
    jacobian_row_scale: wp.array[float32],
):
    """Assemble the bilateral-unilateral coupling with one thread per column and row group.

    A column touches at most two body blocks, so their ids and Jacobians are
    resolved once per thread; the row loop then only compares body ids.
    Worlds solved through the compact Schur path store the block densely with
    row stride ``nu`` instead of the padded response stride, which cuts the
    memory traffic of this kernel and of the response solve by about 4x.
    """
    wid, unilateral, group = wp.tid()
    njc = problem_njc[wid]
    nu = problem_dim[wid] - njc
    if unilateral >= nu:
        return
    col = njc + unilateral

    matrix_end = bsm_nzb_start[wid] + bsm_num_nzb[wid]
    col_block_0 = int32(-1)
    col_block_1 = int32(-1)
    nbc = problem_nbc[wid]
    nl = problem_nl[wid]
    if unilateral < nbc:
        column_row = bilateral_world_row_offsets[wid] + col
        start = bilateral_row_starts[column_row]
        end = bilateral_row_starts[column_row + int32(1)]
        if start < end:
            col_block_0 = bilateral_row_nzb_indices[start]
        if start + int32(1) < end:
            col_block_1 = bilateral_row_nzb_indices[start + int32(1)]
    elif unilateral < nbc + nl:
        mapped_limit = limit_indices[problem_lio[wid] + unilateral - nbc]
        if mapped_limit >= int32(0):
            col_block_0 = limit_nzb_offsets[mapped_limit]
            candidate = col_block_0 + int32(1)
            if candidate < matrix_end and bsm_nzb_coords[candidate, 0] == col:
                col_block_1 = candidate
    else:
        contact_component = unilateral - nbc - nl
        cid = contact_component / int32(3)
        if cid < problem_nc[wid]:
            component = contact_component - int32(3) * cid
            mapped_contact = contact_indices[problem_cio[wid] + cid]
            if mapped_contact >= int32(0):
                col_block_0 = contact_nzb_offsets[mapped_contact] + component
                candidate = col_block_0 + int32(3)
                if candidate < matrix_end and bsm_nzb_coords[candidate, 0] == col:
                    col_block_1 = candidate

    body_0 = int32(-1)
    body_1 = int32(-1)
    jacobian_0 = vec6f()
    jacobian_1 = vec6f()
    if col_block_0 >= int32(0):
        body_0 = bsm_nzb_coords[col_block_0, 1]
        jacobian_0 = jacobian_nzb_values[col_block_0]
    if col_block_1 >= int32(0):
        body_1 = bsm_nzb_coords[col_block_1, 1]
        jacobian_1 = jacobian_nzb_values[col_block_1]
    scale = problem_P[problem_vio[wid] + col]
    offset = response_mio[wid]
    stride = response_stride[wid]
    if compact_layout and _compact_schur_fits(njc, nu, stride):
        stride = nu
    cached_base = bilateral_world_row_offsets[wid]
    rows_per_group = (njc + row_groups - int32(1)) / row_groups
    row_begin = group * rows_per_group
    row_end = wp.min(njc, row_begin + rows_per_group)
    for row in range(row_begin, row_end):
        value = float32(0.0)
        for entry in range(bilateral_row_starts[cached_base + row], bilateral_row_starts[cached_base + row + int32(1)]):
            row_block = bilateral_row_nzb_indices[entry]
            row_body = bsm_nzb_coords[row_block, 1]
            mass_weighted = mass_weighted_nzb_values[row_block]
            if col_block_0 >= int32(0) and body_0 == row_body:
                for component in range(6):
                    value += mass_weighted[component] * jacobian_0[component]
            if col_block_1 >= int32(0) and body_1 == row_body:
                for component in range(6):
                    value += mass_weighted[component] * jacobian_1[component]
        value *= scale
        if has_coupled_rows and unilateral < nbc:
            value += coupled_rows_entry(
                problem_vio[wid] + row, problem_vio[wid], col, coupled_row, coupled_coef, jacobian_row_scale
            )
        coupling[offset + row * stride + unilateral] = value


@wp.kernel
def _cache_sparse_contact_diagonal(
    problem_nc: wp.array[int32],
    problem_ccgo: wp.array[int32],
    problem_vio: wp.array[int32],
    problem_P: wp.array[float32],
    problem_diag: wp.array[float32],
    projected_diag: wp.array[float32],
):
    """Cache the invariant projected diagonal of contact rows."""
    wid, cid = wp.tid()
    if cid >= problem_nc[wid]:
        return
    vec_idx = problem_vio[wid] + problem_ccgo[wid] + int32(3) * cid
    for component in range(3):
        P_i = problem_P[vec_idx + component]
        projected_diag[vec_idx + component] = wp.abs(problem_diag[vec_idx + component]) * P_i * P_i


@wp.kernel
def _cache_sparse_projected_diagonal(
    problem_dim: wp.array[int32],
    problem_njc: wp.array[int32],
    problem_vio: wp.array[int32],
    problem_P: wp.array[float32],
    problem_diag: wp.array[float32],
    response_mio: wp.array[int32],
    response_stride: wp.array[int32],
    bilateral_coupling: wp.array[float32],
    bilateral_response: wp.array[float32],
    enable_bilateral_response: wp.bool,
    solution_lambdas: wp.array[float32],
    initial_unilateral_lambdas: wp.array[float32],
    projected_diag: wp.array[float32],
    compact_schur: wp.array[float32],
    use_forward_schur: bool,
):
    """Cache the Schur diagonal and snapshot the warm-started unilateral iterate."""
    wid, unilateral_row = wp.tid()
    njc = problem_njc[wid]
    row = njc + unilateral_row
    if row >= problem_dim[wid]:
        return
    vio = problem_vio[wid]
    vec_idx = vio + row
    P_i = problem_P[vec_idx]
    value = wp.abs(problem_diag[vec_idx]) * P_i * P_i
    if enable_bilateral_response:
        offset = response_mio[wid]
        stride = response_stride[wid]
        nu = problem_dim[wid] - njc
        if use_forward_schur and _compact_schur_fits(njc, nu, stride):
            value -= compact_schur[offset + unilateral_row * nu + unilateral_row]
        else:
            for bilateral_row in range(njc):
                index = offset + bilateral_row * stride + unilateral_row
                value -= bilateral_coupling[index] * bilateral_response[index]
    projected_diag[vec_idx] = value
    initial_unilateral_lambdas[vec_idx] = solution_lambdas[vec_idx]


@wp.kernel
def _select_parallel_contact_colors(
    problem_nc: wp.array[int32],
    inequality_num_colors: wp.array[int32],
    min_contacts: int32,
    max_colors: int32,
    parallel_contact_colors: wp.array[int32],
):
    """Select the bounded multi-block contact schedule without a host readback."""
    if wp.tid() == 0:
        num_colors = inequality_num_colors[0]
        parallel_contact_colors[0] = int32(
            problem_nc[0] >= min_contacts and num_colors > int32(0) and num_colors <= max_colors
        )


@wp.kernel
def _solve_scc_sparse_contacts_pgs(
    bsm_nzb_values: wp.array[vec6f],
    jacobian_nzb_values: wp.array[vec6f],
    bsm_row_start: wp.array[int32],
    bsm_col_start: wp.array[int32],
    contact_nzb_offsets: wp.array[int32],
    contact_indices: wp.array[int32],
    contact_bid_AB: wp.array[wp.vec2i],
    model_bodies_offset: wp.array[int32],
    problem_nc: wp.array[int32],
    problem_cio: wp.array[int32],
    problem_uio: wp.array[int32],
    problem_ccgo: wp.array[int32],
    problem_vio: wp.array[int32],
    problem_mu: wp.array[float32],
    problem_P: wp.array[float32],
    problem_v_f: wp.array[float32],
    problem_v_b: wp.array[float32],
    projected_diag: wp.array[float32],
    eta: wp.array[float32],
    inequality_num_colors: wp.array[int32],
    inequality_ids_by_color: wp.array[int32],
    inequality_color_starts: wp.array[int32],
    inequality_group_starts: wp.array[int32],
    inequality_tangent_cross: wp.array[float32],
    parallel_contact_colors: wp.array[int32],
    parallel_color_node: bool,
    selected_sweep: int32,
    selected_color_ordinal: int32,
    parallel_group_stride: int32,
    parallel_group_width: int32,
    block_iteration: int32,
    solver_config: wp.array[SCCConfigStruct],
    body_space: wp.array[float32],
    solution_lambdas: wp.array[float32],
):
    """Apply sparse PGS specialized for contact-only body-space systems."""
    tid = wp.tid()
    threads_per_world = int32(wp.block_dim())
    lane = tid % threads_per_world
    wid = tid / threads_per_world
    if parallel_color_node:
        if parallel_contact_colors[0] == int32(0):
            return
        # A color node is one-world only; global thread ids own disjoint groups.
        wid = int32(0)
        # Keep the width-selected useful-warp count, but pack each warp's
        # independent group owners into adjacent lanes so their schedule and
        # contact-row reads can share memory transactions.
        warp_lane = tid % int32(32)
        groups_per_warp = int32(32) / parallel_group_width
        if warp_lane >= groups_per_warp:
            return
        lane = (tid / int32(32)) * groups_per_warp + warp_lane
        threads_per_world = parallel_group_stride
    elif parallel_contact_colors[0] != int32(0):
        return
    cfg = solver_config[wid]
    if block_iteration >= int32(0) and block_iteration >= cfg.max_alternating_iterations:
        return
    nc = problem_nc[wid]
    if nc == 0:
        return
    cio = problem_cio[wid]
    uio = problem_uio[wid]
    schedule_offset = uio + wid
    ccgo = problem_ccgo[wid]
    vio = problem_vio[wid]
    row_start = bsm_row_start[wid]
    col_start = bsm_col_start[wid]
    bodies_offset = model_bodies_offset[wid]
    sweep_count = cfg.inequality_sweeps_per_iteration
    first_tangent_sweep = int32(0)
    if block_iteration == int32(_FUSED_INEQUALITY_BLOCK):
        tangent_sweep_count = sweep_count * cfg.max_alternating_iterations / int32(2)
        sweep_count = (sweep_count + int32(1)) * cfg.max_alternating_iterations
        first_tangent_sweep = sweep_count - tangent_sweep_count
        # Contact-block sweeps are cheaper than separate normal/tangent phases,
        # so spend the saved body reload on a full frictional pass budget. One
        # final polishing sweep preserves the legacy stack convergence budget.
        sweep_count += tangent_sweep_count
        sweep_count += int32(1)
    elif block_iteration == int32(_FUSED_BILATERAL_BLOCK):
        sweep_count *= cfg.max_alternating_iterations
    sweep_begin = int32(0)
    sweep_end = sweep_count
    if parallel_color_node:
        if selected_sweep >= sweep_count:
            return
        sweep_begin = selected_sweep
        sweep_end = selected_sweep + int32(1)
    for sweep in range(sweep_begin, sweep_end):
        tangent_pass = sweep >= first_tangent_sweep and (sweep - first_tangent_sweep) % int32(2) != int32(0)
        solve_normal = not tangent_pass
        tangent_ordinal = int32(0)
        if tangent_pass:
            tangent_ordinal = (sweep - first_tangent_sweep) / int32(2)
        # Only reverse friction passes; normal support loads use a stable order.
        reverse_colors = tangent_pass and tangent_ordinal % int32(2) != int32(0)
        num_colors = inequality_num_colors[wid]
        color_count = num_colors
        if parallel_color_node:
            if selected_color_ordinal >= num_colors:
                return
            color_count = int32(1)
        for local_color_index in range(color_count):
            color = local_color_index
            if parallel_color_node:
                color = selected_color_ordinal
            if reverse_colors:
                color = num_colors - int32(1) - color
            group_start = inequality_color_starts[schedule_offset + color]
            group_end = inequality_color_starts[schedule_offset + color + int32(1)]
            group = group_start + lane
            while group < group_end:
                color_start = inequality_group_starts[schedule_offset + group]
                color_end = inequality_group_starts[schedule_offset + group + int32(1)]
                color_slot = color_start
                color_step = int32(1)
                if reverse_colors:
                    color_slot = color_end - int32(1)
                    color_step = int32(-1)
                local_x_idx_0 = int32(-1)
                local_x_idx_1 = int32(-1)
                local_body_0 = vec6f(0.0)
                local_body_1 = vec6f(0.0)
                first_cid = inequality_ids_by_color[uio + color_slot]
                first_contact_id = contact_indices[cio + first_cid]
                if first_contact_id >= int32(0):
                    # Contact Jacobians store B's three rows first, followed by A's when present.
                    first_bids = contact_bid_AB[first_contact_id]
                    local_x_idx_0 = col_start + int32(6) * (first_bids[1] - bodies_offset)
                    for j in range(6):
                        local_body_0[j] = body_space[local_x_idx_0 + j]
                    if first_bids[0] >= int32(0):
                        local_x_idx_1 = col_start + int32(6) * (first_bids[0] - bodies_offset)
                        for j in range(6):
                            local_body_1[j] = body_space[local_x_idx_1 + j]
                while color_slot >= color_start and color_slot < color_end:
                    cid = inequality_ids_by_color[uio + color_slot]
                    contact_id = contact_indices[cio + cid]
                    if contact_id >= int32(0):
                        row = ccgo + int32(3) * cid
                        vec_idx = vio + row
                        nzb_offset = contact_nzb_offsets[contact_id]
                        # Coloring groups static and kinematic supports together,
                        # but only kinematic supports have an A-side Jacobian block.
                        block_count = int32(6) if contact_bid_AB[contact_id][0] >= int32(0) else int32(3)

                        # Contact rows are B(t0, t1, n), optionally followed by A.
                        # Keep the fixed topology explicit so Jacobian rows load with
                        # their mass-weighted rows and remain live through the update.
                        normal_value = eta[row_start + row + int32(2)] * solution_lambdas[vec_idx + int32(2)]
                        block_n_0 = bsm_nzb_values[nzb_offset + int32(2)]
                        row_n_0 = jacobian_nzb_values[nzb_offset + int32(2)]
                        for j in range(6):
                            normal_value += block_n_0[j] * local_body_0[j]
                        block_n_1 = vec6f(0.0)
                        row_n_1 = vec6f(0.0)
                        if block_count == int32(6):
                            block_n_1 = bsm_nzb_values[nzb_offset + int32(5)]
                            row_n_1 = jacobian_nzb_values[nzb_offset + int32(5)]
                            for j in range(6):
                                normal_value += block_n_1[j] * local_body_1[j]
                        normal_value += problem_v_f[vec_idx + int32(2)]
                        lambda_n_old = solution_lambdas[vec_idx + int32(2)]
                        P_n = problem_P[vec_idx + int32(2)]
                        diagonal_n = projected_diag[vec_idx + int32(2)]
                        lambda_n_new = lambda_n_old
                        if solve_normal:
                            lambda_n_new = _project_contact_normal_update(
                                lambda_n_old, normal_value, diagonal_n, cfg.regularization, cfg.omega
                            )
                        solution_lambdas[vec_idx + int32(2)] = lambda_n_new
                        normal_delta_body = P_n * (lambda_n_new - lambda_n_old)
                        for j in range(6):
                            local_body_0[j] += row_n_0[j] * normal_delta_body
                        if block_count == int32(6):
                            for j in range(6):
                                local_body_1[j] += row_n_1[j] * normal_delta_body

                        if not tangent_pass:
                            color_slot += color_step
                            continue

                        tangent_value = wp.vec2f(
                            eta[row_start + row] * solution_lambdas[vec_idx],
                            eta[row_start + row + int32(1)] * solution_lambdas[vec_idx + int32(1)],
                        )
                        block_t0_0 = bsm_nzb_values[nzb_offset]
                        block_t1_0 = bsm_nzb_values[nzb_offset + int32(1)]
                        row_t0_0 = jacobian_nzb_values[nzb_offset]
                        row_t1_0 = jacobian_nzb_values[nzb_offset + int32(1)]
                        for j in range(6):
                            tangent_value[0] += block_t0_0[j] * local_body_0[j]
                            tangent_value[1] += block_t1_0[j] * local_body_0[j]
                        block_t0_1 = vec6f(0.0)
                        block_t1_1 = vec6f(0.0)
                        row_t0_1 = vec6f(0.0)
                        row_t1_1 = vec6f(0.0)
                        if block_count == int32(6):
                            block_t0_1 = bsm_nzb_values[nzb_offset + int32(3)]
                            block_t1_1 = bsm_nzb_values[nzb_offset + int32(4)]
                            row_t0_1 = jacobian_nzb_values[nzb_offset + int32(3)]
                            row_t1_1 = jacobian_nzb_values[nzb_offset + int32(4)]
                            for j in range(6):
                                tangent_value[0] += block_t0_1[j] * local_body_1[j]
                                tangent_value[1] += block_t1_1[j] * local_body_1[j]
                        tangent_value += wp.vec2f(problem_v_f[vec_idx], problem_v_f[vec_idx + int32(1)])
                        lambda_t_old = wp.vec2f(solution_lambdas[vec_idx], solution_lambdas[vec_idx + int32(1)])
                        P_t0 = problem_P[vec_idx]
                        P_t1 = problem_P[vec_idx + int32(1)]
                        diagonal_t0 = projected_diag[vec_idx]
                        diagonal_t1 = projected_diag[vec_idx + int32(1)]
                        off_diagonal = inequality_tangent_cross[uio + cid]
                        if tangent_ordinal == int32(0):
                            off_diagonal = float32(0.0)
                            for j in range(6):
                                off_diagonal += block_t0_0[j] * row_t1_0[j]
                            if block_count == int32(6):
                                for j in range(6):
                                    off_diagonal += block_t0_1[j] * row_t1_1[j]
                            off_diagonal *= P_t1
                            inequality_tangent_cross[uio + cid] = off_diagonal
                        lambda_t_new = _project_contact_tangent_update(
                            lambda_t_old,
                            tangent_value,
                            wp.vec2f(diagonal_t0, diagonal_t1),
                            off_diagonal,
                            cfg.regularization,
                            cfg.omega,
                            problem_mu[cio + cid]
                            * _contact_friction_normal_load(
                                lambda_n_new,
                                problem_v_b[vec_idx + int32(2)],
                                P_n,
                                diagonal_n,
                                cfg.regularization,
                                cfg.omega,
                            ),
                        )
                        solution_lambdas[vec_idx] = lambda_t_new.x
                        solution_lambdas[vec_idx + int32(1)] = lambda_t_new.y
                        tangent_delta_body = wp.vec2f(
                            P_t0 * (lambda_t_new.x - lambda_t_old.x),
                            P_t1 * (lambda_t_new.y - lambda_t_old.y),
                        )
                        for j in range(6):
                            local_body_0[j] += row_t0_0[j] * tangent_delta_body[0] + row_t1_0[j] * tangent_delta_body[1]
                        if block_count == int32(6):
                            for j in range(6):
                                local_body_1[j] += (
                                    row_t0_1[j] * tangent_delta_body[0] + row_t1_1[j] * tangent_delta_body[1]
                                )
                    color_slot += color_step
                if local_x_idx_0 >= int32(0):
                    for j in range(6):
                        body_space[local_x_idx_0 + j] = local_body_0[j]
                if local_x_idx_1 >= int32(0):
                    for j in range(6):
                        body_space[local_x_idx_1 + j] = local_body_1[j]
                group += threads_per_world
            if not parallel_color_node:
                _sync_threads()


# Limit register pressure so more independent worlds can remain resident.
@wp.kernel(cuda_max_registers=80)
def _solve_scc_sparse_inequalities_pgs(
    bsm_num_nzb: wp.array[int32],
    bsm_nzb_start: wp.array[int32],
    bsm_nzb_coords: wp.array2d[int32],
    bsm_nzb_values: wp.array[vec6f],
    jacobian_nzb_values: wp.array[vec6f],
    bsm_row_start: wp.array[int32],
    bsm_col_start: wp.array[int32],
    bounded_nzb_offsets: wp.array[wp.vec2i],
    limit_nzb_offsets: wp.array[int32],
    contact_nzb_offsets: wp.array[int32],
    limit_indices: wp.array[int32],
    contact_indices: wp.array[int32],
    problem_nbc: wp.array[int32],
    problem_nl: wp.array[int32],
    problem_nc: wp.array[int32],
    problem_bcio: wp.array[int32],
    problem_lio: wp.array[int32],
    problem_cio: wp.array[int32],
    problem_uio: wp.array[int32],
    problem_bcgo: wp.array[int32],
    problem_lcgo: wp.array[int32],
    problem_ccgo: wp.array[int32],
    problem_vio: wp.array[int32],
    problem_mu: wp.array[float32],
    problem_bound_lower: wp.array[float32],
    problem_bound_upper: wp.array[float32],
    problem_P: wp.array[float32],
    problem_v_f: wp.array[float32],
    problem_v_b: wp.array[float32],
    problem_diag: wp.array[float32],
    projected_diag: wp.array[float32],
    eta: wp.array[float32],
    problem_njc: wp.array[int32],
    bilateral_vio: wp.array[int32],
    response_mio: wp.array[int32],
    response_stride: wp.array[int32],
    bilateral_coupling: wp.array[float32],
    bilateral_response: wp.array[float32],
    bilateral_delta: wp.array[float32],
    enable_bilateral_response: wp.bool,
    inequality_num_colors: wp.array[int32],
    inequality_ids_by_color: wp.array[int32],
    inequality_color_starts: wp.array[int32],
    inequality_group_starts: wp.array[int32],
    inequality_tangent_cross: wp.array[float32],
    block_iteration: int32,
    solver_config: wp.array[SCCConfigStruct],
    body_space: wp.array[float32],
    solution_lambdas: wp.array[float32],
    transpose_num_nzb: wp.array[int32],
    transpose_nzb_start: wp.array[int32],
    transpose_nzb_coords: wp.array2d[int32],
    transpose_nzb_values: wp.array[vec6f],
    transpose_row_start: wp.array[int32],
    transpose_col_start: wp.array[int32],
    transpose_max_cols: wp.array[int32],
    transpose_column_major: bool,
    world_start: int32,
    has_coupled_rows: wp.bool,
    coupled_row: wp.array2d[int32],
    coupled_coef: wp.array2d[float32],
    jacobian_row_scale: wp.array[float32],
    deterministic: wp.bool,
):
    """Apply one conflict-free sparse PGS schedule to every inequality.

    A group reads ``bilateral_delta`` on the support of its coupling columns and writes it on the support of its
    response columns. The bilateral solve spreads a column only within its joint-connected component, so component
    coloring gives each touched row to one lane per color. Zero couplings and responses are skipped: even an atomic
    subtraction of zero races with another lane's load. The owning lane updates immediately so later contacts in its
    group see the response.
    """
    tid = wp.tid()
    threads_per_world = int32(wp.block_dim())
    lane = tid % threads_per_world
    wid = tid / threads_per_world + world_start
    cfg = solver_config[wid]
    if block_iteration >= int32(0) and block_iteration >= cfg.max_alternating_iterations:
        return
    nbc = problem_nbc[wid]
    nl = problem_nl[wid]
    nc = problem_nc[wid]
    nu = nbc + nl + nc
    if nu == 0:
        return
    # Reconstruct the current body vector before the sweeps. The same block
    # owns this world's vector throughout, so local barriers replace the
    # separate masked reset and transpose-product launches.
    # In deterministic mode, the caller precomputes body_space.
    if not deterministic:
        body_offset = transpose_col_start[wid]
        for column in range(lane, transpose_max_cols[wid], threads_per_world):
            body_space[body_offset + column] = float32(0.0)
        _sync_threads()
        for block_index in range(lane, transpose_num_nzb[wid], threads_per_world):
            index = transpose_nzb_start[wid] + block_index
            coordinates = transpose_nzb_coords[index]
            block = transpose_nzb_values[index]
            row = transpose_row_start[wid] + coordinates[0]
            column = body_offset + coordinates[1]
            if transpose_column_major:
                value = float32(0.0)
                for component in range(6):
                    value += block[component] * solution_lambdas[row + component]
                wp.atomic_add(body_space, column, value)
            else:
                value = solution_lambdas[row]
                for component in range(6):
                    wp.atomic_add(body_space, column + component, block[component] * value)
        _sync_threads()
    bcio = problem_bcio[wid]
    lio = problem_lio[wid]
    cio = problem_cio[wid]
    uio = problem_uio[wid]
    schedule_offset = uio + wid
    group_schedule_offset = uio + wid
    bcgo = problem_bcgo[wid]
    lcgo = problem_lcgo[wid]
    ccgo = problem_ccgo[wid]
    vio = problem_vio[wid]
    njc = problem_njc[wid]
    response_njc = int32(0)
    if enable_bilateral_response:
        response_njc = njc
    bilateral_offset = response_mio[wid]
    max_unilateral_rows = response_stride[wid]
    bvio = bilateral_vio[wid]
    row_start = bsm_row_start[wid]
    col_start = bsm_col_start[wid]
    matrix_end = bsm_nzb_start[wid] + bsm_num_nzb[wid]
    sweep_count = cfg.inequality_sweeps_per_iteration
    first_tangent_sweep = int32(0)
    if block_iteration == int32(_FUSED_INEQUALITY_BLOCK):
        tangent_sweep_count = sweep_count * cfg.max_alternating_iterations / int32(2)
        sweep_count = (sweep_count + int32(1)) * cfg.max_alternating_iterations
        first_tangent_sweep = sweep_count - tangent_sweep_count
    elif block_iteration == int32(_FUSED_BILATERAL_BLOCK):
        sweep_count *= cfg.max_alternating_iterations
    for _sweep in range(sweep_count):
        phase_count = int32(2)
        if block_iteration == int32(_FUSED_INEQUALITY_BLOCK) and _sweep < first_tangent_sweep:
            # Match the dense path's inequality-only normal-load warmup.
            phase_count = int32(1)
        for phase in range(phase_count):
            # Symmetric tangent ordering reduces load bias in redundant sticking patches.
            schedule_sweep = _sweep
            if block_iteration == int32(_FUSED_BILATERAL_BLOCK):
                schedule_sweep = _sweep % cfg.inequality_sweeps_per_iteration
            reverse_colors = phase == int32(1) and schedule_sweep % int32(2) != int32(0)
            num_colors = inequality_num_colors[wid]
            for color_index in range(num_colors):
                color = color_index
                if reverse_colors:
                    color = num_colors - int32(1) - color_index
                group_start = inequality_color_starts[schedule_offset + color]
                group_end = inequality_color_starts[schedule_offset + color + int32(1)]
                # Each color lists scalar rows before contacts, so a color whose
                # last inequality is no contact has no tangent rows. The whole
                # block skips it and its barrier.
                color_slot_end = inequality_group_starts[group_schedule_offset + group_end]
                if phase == int32(1) and inequality_ids_by_color[uio + color_slot_end - int32(1)] < nbc + nl:
                    continue
                group = group_start + lane
                while group < group_end:
                    color_start = inequality_group_starts[group_schedule_offset + group]
                    color_end = inequality_group_starts[group_schedule_offset + group + int32(1)]
                    color_slot = color_start
                    color_step = int32(1)
                    if reverse_colors:
                        color_slot = color_end - int32(1)
                        color_step = int32(-1)
                    local_x_idx_0 = int32(-1)
                    local_x_idx_1 = int32(-1)
                    local_body_0 = vec6f(0.0)
                    local_body_1 = vec6f(0.0)
                    first_uid = inequality_ids_by_color[uio + color_slot]
                    if first_uid >= nbc + nl:
                        first_contact_id = contact_indices[cio + first_uid - nbc - nl]
                        if first_contact_id >= int32(0):
                            first_row = ccgo + int32(3) * (first_uid - nbc - nl)
                            first_nzb_offset = contact_nzb_offsets[first_contact_id]
                            local_x_idx_0 = col_start + bsm_nzb_coords[first_nzb_offset, 1]
                            for j in range(6):
                                local_body_0[j] = body_space[local_x_idx_0 + j]
                            second_body_offset = first_nzb_offset + int32(3)
                            if second_body_offset < matrix_end and bsm_nzb_coords[second_body_offset, 0] == first_row:
                                local_x_idx_1 = col_start + bsm_nzb_coords[second_body_offset, 1]
                                for j in range(6):
                                    local_body_1[j] = body_space[local_x_idx_1 + j]
                    while color_slot >= color_start and color_slot < color_end:
                        uid = inequality_ids_by_color[uio + color_slot]
                        if uid < nbc:
                            if phase == int32(0):
                                bid = bcio + uid
                                row = bcgo + uid
                                vec_idx = vio + row
                                offsets = bounded_nzb_offsets[bid]
                                bound_value = eta[row_start + row] * solution_lambdas[vec_idx]
                                nzb_idx_f = offsets[0]
                                if (
                                    nzb_idx_f >= int32(0)
                                    and nzb_idx_f < matrix_end
                                    and bsm_nzb_coords[nzb_idx_f, 0] == row
                                ):
                                    block = bsm_nzb_values[nzb_idx_f]
                                    x_idx_base = col_start + bsm_nzb_coords[nzb_idx_f, 1]
                                    for j in range(6):
                                        bound_value += block[j] * body_space[x_idx_base + j]
                                else:
                                    nzb_idx_f = int32(-1)
                                nzb_idx_b = offsets[1]
                                if (
                                    nzb_idx_b >= int32(0)
                                    and nzb_idx_b < matrix_end
                                    and bsm_nzb_coords[nzb_idx_b, 0] == row
                                ):
                                    block = bsm_nzb_values[nzb_idx_b]
                                    x_idx_base = col_start + bsm_nzb_coords[nzb_idx_b, 1]
                                    for j in range(6):
                                        bound_value += block[j] * body_space[x_idx_base + j]
                                else:
                                    nzb_idx_b = int32(-1)
                                unilateral_row = row - njc
                                for bilateral_row in range(response_njc):
                                    coupling_index = (
                                        bilateral_offset + bilateral_row * max_unilateral_rows + unilateral_row
                                    )
                                    coupling = bilateral_coupling[coupling_index]
                                    if coupling != 0.0:
                                        bound_value += coupling * bilateral_delta[bvio + bilateral_row]
                                bound_value += problem_v_f[vec_idx]
                                if has_coupled_rows:
                                    bound_value += coupled_rows_product(
                                        vec_idx, vio, coupled_row, coupled_coef, jacobian_row_scale, solution_lambdas
                                    )
                                # The body impulse of a decoupled joint row includes its body share
                                P_bound = jacobian_row_scale[vec_idx]
                                diagonal_raw = projected_diag[vec_idx]
                                lambda_bound_old = solution_lambdas[vec_idx]
                                lambda_bound_new = _project_box_update(
                                    lambda_bound_old,
                                    bound_value,
                                    diagonal_raw,
                                    cfg.regularization,
                                    cfg.omega,
                                    problem_bound_lower[bid],
                                    problem_bound_upper[bid],
                                )
                                lambda_bound_delta = lambda_bound_new - lambda_bound_old
                                bound_delta_body = P_bound * lambda_bound_delta
                                solution_lambdas[vec_idx] = lambda_bound_new
                                for bilateral_row in range(response_njc):
                                    response_index = (
                                        bilateral_offset + bilateral_row * max_unilateral_rows + unilateral_row
                                    )
                                    response = bilateral_response[response_index]
                                    if response != 0.0:
                                        wp.atomic_sub(
                                            bilateral_delta, bvio + bilateral_row, response * lambda_bound_delta
                                        )
                                if nzb_idx_f >= int32(0):
                                    x_idx_base = col_start + bsm_nzb_coords[nzb_idx_f, 1]
                                    jacobian_row = jacobian_nzb_values[nzb_idx_f]
                                    for j in range(6):
                                        body_space[x_idx_base + j] += jacobian_row[j] * bound_delta_body
                                if nzb_idx_b >= int32(0):
                                    x_idx_base = col_start + bsm_nzb_coords[nzb_idx_b, 1]
                                    jacobian_row = jacobian_nzb_values[nzb_idx_b]
                                    for j in range(6):
                                        body_space[x_idx_base + j] += jacobian_row[j] * bound_delta_body
                            color_slot += color_step
                            continue
                        # An inequality without mapped topology has no Jacobian offsets
                        # to read, so it is skipped rather than dereferenced.
                        mapped_id = int32(-1)
                        if uid < nbc + nl:
                            mapped_id = limit_indices[lio + uid - nbc]
                        else:
                            mapped_id = contact_indices[cio + uid - nbc - nl]
                        if mapped_id >= int32(0):
                            if uid < nbc + nl:
                                if phase == int32(0):
                                    limit_id = mapped_id
                                    row = lcgo + uid - nbc
                                    vec_idx = vio + row
                                    nzb_offset = limit_nzb_offsets[limit_id]
                                    limit_value = eta[row_start + row] * solution_lambdas[vec_idx]
                                    for k in range(2):
                                        nzb_idx = nzb_offset + k
                                        if nzb_idx < matrix_end and bsm_nzb_coords[nzb_idx, 0] == row:
                                            block = bsm_nzb_values[nzb_idx]
                                            x_idx_base = col_start + bsm_nzb_coords[nzb_idx, 1]
                                            for j in range(6):
                                                limit_value += block[j] * body_space[x_idx_base + j]
                                    unilateral_row = row - njc
                                    for bilateral_row in range(response_njc):
                                        coupling_index = (
                                            bilateral_offset + bilateral_row * max_unilateral_rows + unilateral_row
                                        )
                                        coupling = bilateral_coupling[coupling_index]
                                        if coupling != 0.0:
                                            limit_value += coupling * bilateral_delta[bvio + bilateral_row]
                                    limit_value += problem_v_f[vec_idx]
                                    P_i = problem_P[vec_idx]
                                    diagonal_raw = projected_diag[vec_idx]
                                    lambda_limit_old = solution_lambdas[vec_idx]
                                    lambda_limit_new = lambda_limit_old
                                    if diagonal_raw > FLOAT32_EPS:
                                        lambda_limit_new = wp.max(
                                            float32(0.0),
                                            lambda_limit_old
                                            - cfg.omega
                                            * limit_value
                                            / (diagonal_raw + cfg.regularization + FLOAT32_EPS),
                                        )
                                    lambda_limit_delta = lambda_limit_new - lambda_limit_old
                                    limit_delta_body = P_i * lambda_limit_delta
                                    solution_lambdas[vec_idx] = lambda_limit_new
                                    for bilateral_row in range(response_njc):
                                        response_index = (
                                            bilateral_offset + bilateral_row * max_unilateral_rows + unilateral_row
                                        )
                                        response = bilateral_response[response_index]
                                        if response != 0.0:
                                            wp.atomic_sub(
                                                bilateral_delta, bvio + bilateral_row, response * lambda_limit_delta
                                            )
                                    for k in range(2):
                                        nzb_idx = nzb_offset + k
                                        if nzb_idx < matrix_end and bsm_nzb_coords[nzb_idx, 0] == row:
                                            x_idx_base = col_start + bsm_nzb_coords[nzb_idx, 1]
                                            jacobian_row = jacobian_nzb_values[nzb_idx]
                                            for j in range(6):
                                                body_space[x_idx_base + j] += jacobian_row[j] * limit_delta_body
                            else:
                                cid = uid - nbc - nl
                                row = ccgo + int32(3) * cid
                                vec_idx = vio + row
                                contact_id = mapped_id
                                nzb_offset = contact_nzb_offsets[contact_id]
                                block_count = int32(3)
                                second_body_offset = nzb_offset + int32(3)
                                if second_body_offset < matrix_end and bsm_nzb_coords[second_body_offset, 0] == row:
                                    block_count = int32(6)

                                contact_value = vec3f(0.0)
                                if phase == int32(0):
                                    contact_value.z = (
                                        eta[row_start + row + int32(2)] * solution_lambdas[vec_idx + int32(2)]
                                    )
                                    local_block = int32(2)
                                    while local_block < block_count:
                                        nzb_idx = nzb_offset + local_block
                                        block_n = bsm_nzb_values[nzb_idx]
                                        x_idx_base = col_start + bsm_nzb_coords[nzb_idx, 1]
                                        body_values = local_body_0
                                        if x_idx_base == local_x_idx_1:
                                            body_values = local_body_1
                                        for j in range(6):
                                            contact_value.z += block_n[j] * body_values[j]
                                        local_block += int32(3)
                                else:
                                    contact_value.x = eta[row_start + row] * solution_lambdas[vec_idx]
                                    contact_value.y = (
                                        eta[row_start + row + int32(1)] * solution_lambdas[vec_idx + int32(1)]
                                    )
                                    local_block = int32(0)
                                    while local_block < block_count:
                                        nzb_idx = nzb_offset + local_block
                                        block_t0 = bsm_nzb_values[nzb_idx]
                                        block_t1 = bsm_nzb_values[nzb_idx + int32(1)]
                                        x_idx_base = col_start + bsm_nzb_coords[nzb_idx, 1]
                                        body_values = local_body_0
                                        if x_idx_base == local_x_idx_1:
                                            body_values = local_body_1
                                        for j in range(6):
                                            contact_value.x += block_t0[j] * body_values[j]
                                            contact_value.y += block_t1[j] * body_values[j]
                                        local_block += int32(3)

                                contact_delta_body = vec3f(0.0)
                                unilateral_row = row - njc
                                if phase == int32(0):
                                    for bilateral_row in range(response_njc):
                                        coupling_index = (
                                            bilateral_offset
                                            + bilateral_row * max_unilateral_rows
                                            + unilateral_row
                                            + int32(2)
                                        )
                                        coupling = bilateral_coupling[coupling_index]
                                        if coupling != 0.0:
                                            contact_value.z += coupling * bilateral_delta[bvio + bilateral_row]
                                    contact_value.z += problem_v_f[vec_idx + int32(2)]
                                    lambda_n_old = solution_lambdas[vec_idx + int32(2)]
                                    P_n = problem_P[vec_idx + int32(2)]
                                    diagonal_n = projected_diag[vec_idx + int32(2)]
                                    lambda_n_new = _project_contact_normal_update(
                                        lambda_n_old,
                                        contact_value.z,
                                        diagonal_n,
                                        cfg.regularization,
                                        cfg.omega,
                                    )
                                    lambda_n_delta = lambda_n_new - lambda_n_old
                                    solution_lambdas[vec_idx + int32(2)] = lambda_n_new
                                    contact_delta_body.z = P_n * lambda_n_delta
                                    for bilateral_row in range(response_njc):
                                        response_index = (
                                            bilateral_offset
                                            + bilateral_row * max_unilateral_rows
                                            + unilateral_row
                                            + int32(2)
                                        )
                                        response = bilateral_response[response_index]
                                        if response != 0.0:
                                            wp.atomic_sub(
                                                bilateral_delta, bvio + bilateral_row, response * lambda_n_delta
                                            )
                                else:
                                    for bilateral_row in range(response_njc):
                                        coupling_index_t0 = (
                                            bilateral_offset + bilateral_row * max_unilateral_rows + unilateral_row
                                        )
                                        coupling_index_t1 = coupling_index_t0 + int32(1)
                                        coupling_t0 = bilateral_coupling[coupling_index_t0]
                                        coupling_t1 = bilateral_coupling[coupling_index_t1]
                                        if coupling_t0 != 0.0 or coupling_t1 != 0.0:
                                            bilateral_value = bilateral_delta[bvio + bilateral_row]
                                            contact_value.x += coupling_t0 * bilateral_value
                                            contact_value.y += coupling_t1 * bilateral_value
                                    contact_value.x += problem_v_f[vec_idx]
                                    contact_value.y += problem_v_f[vec_idx + int32(1)]
                                    lambda_t0_old = solution_lambdas[vec_idx]
                                    lambda_t1_old = solution_lambdas[vec_idx + int32(1)]
                                    P_t0 = problem_P[vec_idx]
                                    P_t1 = problem_P[vec_idx + int32(1)]
                                    diagonal_t0 = projected_diag[vec_idx]
                                    diagonal_t1 = projected_diag[vec_idx + int32(1)]
                                    lambda_t_old = wp.vec2f(lambda_t0_old, lambda_t1_old)
                                    off_diagonal = inequality_tangent_cross[uio + uid]
                                    if _sweep == first_tangent_sweep:
                                        off_diagonal = float32(0.0)
                                        body_group = int32(0)
                                        while body_group < block_count:
                                            nzb_idx = nzb_offset + body_group
                                            mass_weighted_t0 = bsm_nzb_values[nzb_idx]
                                            jacobian_t1 = jacobian_nzb_values[nzb_idx + int32(1)]
                                            for j in range(6):
                                                off_diagonal += mass_weighted_t0[j] * jacobian_t1[j]
                                            body_group += int32(3)
                                        off_diagonal *= P_t1
                                        inequality_tangent_cross[uio + uid] = off_diagonal
                                    for bilateral_row in range(response_njc):
                                        coupling_index_t0 = (
                                            bilateral_offset + bilateral_row * max_unilateral_rows + unilateral_row
                                        )
                                        coupling_index_t1 = coupling_index_t0 + int32(1)
                                        off_diagonal -= (
                                            bilateral_coupling[coupling_index_t0]
                                            * bilateral_response[coupling_index_t1]
                                        )
                                    lambda_t_new = _project_contact_tangent_update(
                                        lambda_t_old,
                                        wp.vec2f(contact_value.x, contact_value.y),
                                        wp.vec2f(diagonal_t0, diagonal_t1),
                                        off_diagonal,
                                        cfg.regularization,
                                        cfg.omega,
                                        problem_mu[cio + cid]
                                        * _contact_friction_normal_load(
                                            solution_lambdas[vec_idx + int32(2)],
                                            problem_v_b[vec_idx + int32(2)],
                                            problem_P[vec_idx + int32(2)],
                                            wp.abs(problem_diag[vec_idx + int32(2)])
                                            * problem_P[vec_idx + int32(2)]
                                            * problem_P[vec_idx + int32(2)],
                                            cfg.regularization,
                                            cfg.omega,
                                        ),
                                    )
                                    solution_lambdas[vec_idx] = lambda_t_new.x
                                    solution_lambdas[vec_idx + int32(1)] = lambda_t_new.y
                                    lambda_t0_delta = lambda_t_new.x - lambda_t_old.x
                                    lambda_t1_delta = lambda_t_new.y - lambda_t_old.y
                                    contact_delta_body.x = P_t0 * lambda_t0_delta
                                    contact_delta_body.y = P_t1 * lambda_t1_delta
                                    for bilateral_row in range(response_njc):
                                        response_index_t0 = (
                                            bilateral_offset + bilateral_row * max_unilateral_rows + unilateral_row
                                        )
                                        response_index_t1 = response_index_t0 + int32(1)
                                        response_t0 = bilateral_response[response_index_t0]
                                        response_t1 = bilateral_response[response_index_t1]
                                        if response_t0 != 0.0 or response_t1 != 0.0:
                                            wp.atomic_sub(
                                                bilateral_delta,
                                                bvio + bilateral_row,
                                                response_t0 * lambda_t0_delta + response_t1 * lambda_t1_delta,
                                            )

                                body_group = int32(0)
                                while body_group < block_count:
                                    nzb_idx = nzb_offset + body_group
                                    x_idx_base = col_start + bsm_nzb_coords[nzb_idx, 1]
                                    if phase == int32(0):
                                        row_n = jacobian_nzb_values[nzb_idx + int32(2)]
                                        for j in range(6):
                                            body_delta = row_n[j] * contact_delta_body.z
                                            if x_idx_base == local_x_idx_0:
                                                local_body_0[j] += body_delta
                                            else:
                                                local_body_1[j] += body_delta
                                    else:
                                        row_t0 = jacobian_nzb_values[nzb_idx]
                                        row_t1 = jacobian_nzb_values[nzb_idx + int32(1)]
                                        for j in range(6):
                                            body_delta = (
                                                row_t0[j] * contact_delta_body.x + row_t1[j] * contact_delta_body.y
                                            )
                                            if x_idx_base == local_x_idx_0:
                                                local_body_0[j] += body_delta
                                            else:
                                                local_body_1[j] += body_delta
                                    body_group += int32(3)
                        color_slot += color_step
                    if local_x_idx_0 >= int32(0):
                        for j in range(6):
                            body_space[local_x_idx_0 + j] = local_body_0[j]
                    if local_x_idx_1 >= int32(0):
                        for j in range(6):
                            body_space[local_x_idx_1 + j] = local_body_1[j]
                    group += threads_per_world
                _sync_threads()


@wp.func_native(
    """
#if defined(__CUDA_ARCH__)
    float r = value;
    #pragma unroll
    for (int offset = width / 2; offset > 0; offset >>= 1)
        r += __shfl_xor_sync(0xffffffffu, r, offset, width);
    return r;
#else
    return value;
#endif
    """
)
def _subgroup_sum(value: float32, width: int32 = 32) -> float32: ...


@wp.func_native(
    """
#if defined(__CUDA_ARCH__)
    return __shfl_sync(0xffffffffu, value, 0, 32);
#else
    return value;
#endif
    """
)
def _broadcast_lane_0_32(value: float32) -> float32: ...


@wp.func_native("""
#if defined(__CUDA_ARCH__)
    return __shfl_sync(0xffffffffu, value, lane, 32);
#else
    return value;
#endif
""")
def _shuffle_lane_32(value: float32, lane: int32) -> float32: ...


@wp.func_native(
    """
#if defined(__CUDA_ARCH__)
    __syncwarp(0xffffffffu);
#endif
    """
)
def _sync_warp_32(): ...


@wp.func
def _unilateral_nzb_offsets(
    unilateral: int32,
    njc: int32,
    nbc: int32,
    scalar_count: int32,
    bcio: int32,
    lio: int32,
    cio: int32,
    matrix_end: int32,
    bsm_nzb_coords: wp.array2d[int32],
    limit_indices: wp.array[int32],
    contact_indices: wp.array[int32],
    bounded_nzb_offsets: wp.array[wp.vec2i],
    limit_nzb_offsets: wp.array[int32],
    contact_nzb_offsets: wp.array[int32],
) -> wp.vec2i:
    """Find the body blocks belonging to an active unilateral row."""
    row = njc + unilateral
    offsets = wp.vec2i(-1)
    if unilateral < nbc:
        offsets = bounded_nzb_offsets[bcio + unilateral]
    elif unilateral < scalar_count:
        mapped = limit_indices[lio + unilateral - nbc]
        if mapped >= int32(0):
            offsets[0] = limit_nzb_offsets[mapped]
            candidate = offsets[0] + int32(1)
            if candidate < matrix_end and bsm_nzb_coords[candidate, 0] == row:
                offsets[1] = candidate
    else:
        component_row = unilateral - scalar_count
        mapped = contact_indices[cio + component_row / int32(3)]
        if mapped >= int32(0):
            offsets[0] = contact_nzb_offsets[mapped] + component_row % int32(3)
            candidate = offsets[0] + int32(3)
            if candidate < matrix_end and bsm_nzb_coords[candidate, 0] == row:
                offsets[1] = candidate
    return offsets


@wp.func
def _cooperative_unilateral_component(uid: int32, scalar_count: int32, phase: int32) -> int32:
    component = int32(0)
    if uid >= scalar_count and phase == int32(0):
        component = int32(2)
    return component


@wp.func
def _compact_unilateral_correction(
    compact_q: wp.array[float32],
    offset: int32,
    unilateral_row: int32,
    uid: int32,
    scalar_count: int32,
    phase: int32,
) -> wp.vec2f:
    component = _cooperative_unilateral_component(uid, scalar_count, phase)
    correction = wp.vec2f(compact_q[offset + unilateral_row + component], float32(0.0))
    if uid >= scalar_count and phase != int32(0):
        correction.y = compact_q[offset + unilateral_row + int32(1)]
    return correction


@wp.kernel(
    module="unique", module_options={"deterministic": wp.DeterministicMode.NOT_GUARANTEED}, enable_backward=False
)
def _assemble_compact_unilateral_schur_tiled(
    problem_dim: wp.array[int32],
    problem_njc: wp.array[int32],
    problem_vio: wp.array[int32],
    response_mio: wp.array[int32],
    response_stride: wp.array[int32],
    response: wp.array[float32],
    compact_schur: wp.array[float32],
    compact_q: wp.array[float32],
    groups_per_world: int32,
    min_rows: int32,
):
    """Form the whitened response Gram matrix using FP32 tiles.

    Worlds with fewer than ``min_rows`` compact rows are left to
    ``_assemble_compact_unilateral_schur_blocked``.
    """
    wid, group, lane = wp.tid()
    njc = problem_njc[wid]
    nu = problem_dim[wid] - njc
    if nu < min_rows or not _compact_schur_fits(njc, nu, response_stride[wid]):
        return
    if group == 0:
        for row in range(lane, nu, wp.block_dim()):
            compact_q[problem_vio[wid] + njc + row] = 0.0
    offset = response_mio[wid]
    y = wp.array(ptr=get_float32_array_offset_ptr(response, offset), shape=(njc, nu), dtype=float32)
    out = wp.array(
        ptr=get_float32_array_offset_ptr(compact_schur, offset),
        shape=(nu, nu),
        dtype=float32,
    )
    tiles = (nu + 15) // 16
    # Spread each world's tiles over a fixed number of independent blocks.
    for tile in range(group, tiles * tiles, groups_per_world):
        row = (tile // tiles) * 16
        col = (tile % tiles) * 16
        # Off-diagonal Gram blocks share the same dot products.
        if row > col:
            continue
        accum = wp.tile_zeros(shape=(16, 16), dtype=float32, storage="shared")
        for k in range(0, njc, 32):
            a = wp.tile_load(y, shape=(32, 16), offset=(k, row))
            b = wp.tile_load(y, shape=(32, 16), offset=(k, col))
            wp.tile_matmul(wp.tile_transpose(a), b, accum)
        wp.tile_store(out, accum, offset=(row, col))
        if row != col:
            wp.tile_store(out, wp.tile_transpose(accum), offset=(col, row))


@wp.func_native("""
const float4 values = *reinterpret_cast<const float4*>(&rows.data.ptr[row * 128 + column]);
return wp::vec4f(values.x, values.y, values.z, values.w);
""")
def _shared_row_quad(rows: wp.tile[float32, 16, 128], row: int32, column: int32) -> wp.vec4f:
    """Read four consecutive, 16-byte aligned entries of a staged response row."""
    ...


@wp.kernel
def _assemble_compact_unilateral_schur_blocked(
    problem_dim: wp.array[int32],
    problem_njc: wp.array[int32],
    problem_vio: wp.array[int32],
    response_mio: wp.array[int32],
    response_stride: wp.array[int32],
    response: wp.array[float32],
    compact_schur: wp.array[float32],
    compact_q: wp.array[float32],
):
    """Form the whitened response Gram matrix with one block per world.

    Rows of the whitened responses are staged in shared memory with one
    coalesced tile load, and each thread accumulates a 4x4 block of the
    upper triangle in registers, so the responses stream through the SM once
    per world and every shared read feeds four multiply-adds.
    """
    wid, lane = wp.tid()
    njc = problem_njc[wid]
    nu = problem_dim[wid] - njc
    if nu > int32(128) or not _compact_schur_fits(njc, nu, response_stride[wid]):
        # `_assemble_compact_unilateral_schur_tiled` covers wider operators.
        return
    for row in range(lane, nu, wp.block_dim()):
        compact_q[problem_vio[wid] + njc + row] = float32(0.0)
    offset = response_mio[wid]
    y = wp.array(ptr=get_float32_array_offset_ptr(response, offset), shape=(njc, nu), dtype=float32)
    blocks = (nu + int32(3)) / int32(4)
    triangle = blocks * (blocks + int32(1)) / int32(2)
    # Each pass assigns one upper-triangle 4x4 block per thread; larger
    # operators stream the responses again for the remaining blocks.
    for first in range(int32(0), triangle, wp.block_dim()):
        block = first + lane
        active = block < triangle
        # Walk the upper-triangle rows to map the linear index to (row, col).
        block_row = int32(0)
        block_col = block
        while block_row < blocks - int32(1) and block_col >= blocks - block_row:
            block_col -= blocks - block_row
            block_row += int32(1)
        block_col += block_row
        row0 = int32(4) * block_row
        col0 = int32(4) * block_col
        accum = wp.mat44f()
        for k in range(int32(0), njc, int32(16)):
            # Out-of-range rows and columns load as zero.
            rows = wp.tile_load(y, shape=(16, 128), offset=(k, 0), storage="shared")
            if active:
                for kk in range(16):
                    a = _shared_row_quad(rows, kk, row0)
                    b = _shared_row_quad(rows, kk, col0)
                    for i in range(4):
                        for j in range(4):
                            accum[i, j] += a[i] * b[j]
        if active:
            for i in range(4):
                row = row0 + i
                if row < nu:
                    for j in range(4):
                        col = col0 + j
                        if col < nu and col >= row:
                            compact_schur[offset + row * nu + col] = accum[i, j]
                            compact_schur[offset + col * nu + row] = accum[i, j]


@wp.func
def _cooperative_sparse_bounded_update(
    bounded_id: int32,
    row: int32,
    vec_idx: int32,
    row_start: int32,
    col_start: int32,
    matrix_end: int32,
    bilateral_value: float32,
    cfg: SCCConfigStruct,
    bsm_nzb_coords: wp.array2d[int32],
    bsm_nzb_values: wp.array[vec6f],
    jacobian_nzb_values: wp.array[vec6f],
    bounded_nzb_offsets: wp.array[wp.vec2i],
    problem_bound_lower: wp.array[float32],
    problem_bound_upper: wp.array[float32],
    jacobian_row_scale: wp.array[float32],
    problem_v_f: wp.array[float32],
    projected_diag: wp.array[float32],
    eta: wp.array[float32],
    body_space: wp.array[float32],
    solution_lambdas: wp.array[float32],
    has_coupled_rows: wp.bool,
    coupled_row: wp.array2d[int32],
    coupled_coef: wp.array2d[float32],
) -> float32:
    offsets = bounded_nzb_offsets[bounded_id]
    value = eta[row_start + row] * solution_lambdas[vec_idx] + bilateral_value
    if has_coupled_rows:
        value += coupled_rows_product(
            vec_idx, vec_idx - row, coupled_row, coupled_coef, jacobian_row_scale, solution_lambdas
        )
    for k in range(2):
        nzb_idx = offsets[k]
        if nzb_idx >= int32(0) and nzb_idx < matrix_end and bsm_nzb_coords[nzb_idx, 0] == row:
            block = bsm_nzb_values[nzb_idx]
            x_idx = col_start + bsm_nzb_coords[nzb_idx, 1]
            for j in range(6):
                value += block[j] * body_space[x_idx + j]
    value += problem_v_f[vec_idx]
    old_lambda = solution_lambdas[vec_idx]
    new_lambda = _project_box_update(
        old_lambda,
        value,
        projected_diag[vec_idx],
        cfg.regularization,
        cfg.omega,
        problem_bound_lower[bounded_id],
        problem_bound_upper[bounded_id],
    )
    lambda_delta = new_lambda - old_lambda
    solution_lambdas[vec_idx] = new_lambda
    body_delta = jacobian_row_scale[vec_idx] * lambda_delta
    for k in range(2):
        nzb_idx = offsets[k]
        if nzb_idx >= int32(0) and nzb_idx < matrix_end and bsm_nzb_coords[nzb_idx, 0] == row:
            x_idx = col_start + bsm_nzb_coords[nzb_idx, 1]
            jacobian_row = jacobian_nzb_values[nzb_idx]
            for j in range(6):
                body_space[x_idx + j] += jacobian_row[j] * body_delta
    return lambda_delta


@wp.func
def _cooperative_sparse_limit_update(
    mapped_id: int32,
    row: int32,
    vec_idx: int32,
    row_start: int32,
    col_start: int32,
    matrix_end: int32,
    bilateral_value: float32,
    cfg: SCCConfigStruct,
    bsm_nzb_coords: wp.array2d[int32],
    bsm_nzb_values: wp.array[vec6f],
    jacobian_nzb_values: wp.array[vec6f],
    limit_nzb_offsets: wp.array[int32],
    problem_P: wp.array[float32],
    problem_v_f: wp.array[float32],
    projected_diag: wp.array[float32],
    eta: wp.array[float32],
    body_space: wp.array[float32],
    solution_lambdas: wp.array[float32],
) -> float32:
    nzb_offset = limit_nzb_offsets[mapped_id]
    value = eta[row_start + row] * solution_lambdas[vec_idx] + bilateral_value
    for k in range(2):
        nzb_idx = nzb_offset + k
        if nzb_idx < matrix_end and bsm_nzb_coords[nzb_idx, 0] == row:
            block = bsm_nzb_values[nzb_idx]
            x_idx = col_start + bsm_nzb_coords[nzb_idx, 1]
            for j in range(6):
                value += block[j] * body_space[x_idx + j]
    value += problem_v_f[vec_idx]
    old_lambda = solution_lambdas[vec_idx]
    new_lambda = old_lambda
    diagonal = projected_diag[vec_idx]
    if diagonal > FLOAT32_EPS:
        new_lambda = wp.max(
            float32(0.0),
            old_lambda - cfg.omega * value / (diagonal + cfg.regularization + FLOAT32_EPS),
        )
    lambda_delta = new_lambda - old_lambda
    solution_lambdas[vec_idx] = new_lambda
    body_delta = problem_P[vec_idx] * lambda_delta
    for k in range(2):
        nzb_idx = nzb_offset + k
        if nzb_idx < matrix_end and bsm_nzb_coords[nzb_idx, 0] == row:
            x_idx = col_start + bsm_nzb_coords[nzb_idx, 1]
            jacobian_row = jacobian_nzb_values[nzb_idx]
            for j in range(6):
                body_space[x_idx + j] += jacobian_row[j] * body_delta
    return lambda_delta


@wp.func
def _cooperative_sparse_contact_normal_update(
    mapped_id: int32,
    row: int32,
    vec_idx: int32,
    row_start: int32,
    col_start: int32,
    matrix_end: int32,
    bilateral_value: float32,
    cfg: SCCConfigStruct,
    bsm_nzb_coords: wp.array2d[int32],
    bsm_nzb_values: wp.array[vec6f],
    jacobian_nzb_values: wp.array[vec6f],
    contact_nzb_offsets: wp.array[int32],
    problem_P: wp.array[float32],
    problem_v_f: wp.array[float32],
    projected_diag: wp.array[float32],
    eta: wp.array[float32],
    body_space: wp.array[float32],
    solution_lambdas: wp.array[float32],
) -> float32:
    nzb_offset = contact_nzb_offsets[mapped_id]
    block_count = int32(3)
    if nzb_offset + int32(3) < matrix_end and bsm_nzb_coords[nzb_offset + int32(3), 0] == row:
        block_count = int32(6)
    value = eta[row_start + row + int32(2)] * solution_lambdas[vec_idx + int32(2)] + bilateral_value
    block_offset = int32(2)
    while block_offset < block_count:
        nzb_idx = nzb_offset + block_offset
        block = bsm_nzb_values[nzb_idx]
        x_idx = col_start + bsm_nzb_coords[nzb_idx, 1]
        for j in range(6):
            value += block[j] * body_space[x_idx + j]
        block_offset += int32(3)
    value += problem_v_f[vec_idx + int32(2)]
    old_lambda = solution_lambdas[vec_idx + int32(2)]
    new_lambda = _project_contact_normal_update(
        old_lambda, value, projected_diag[vec_idx + int32(2)], cfg.regularization, cfg.omega
    )
    lambda_delta = new_lambda - old_lambda
    solution_lambdas[vec_idx + int32(2)] = new_lambda
    body_delta = problem_P[vec_idx + int32(2)] * lambda_delta
    block_offset = int32(2)
    while block_offset < block_count:
        nzb_idx = nzb_offset + block_offset
        x_idx = col_start + bsm_nzb_coords[nzb_idx, 1]
        jacobian_row = jacobian_nzb_values[nzb_idx]
        for j in range(6):
            body_space[x_idx + j] += jacobian_row[j] * body_delta
        block_offset += int32(3)
    return lambda_delta


@wp.func
def _cooperative_sparse_contact_tangent_update(
    mapped_id: int32,
    cid: int32,
    uid: int32,
    row: int32,
    vec_idx: int32,
    row_start: int32,
    col_start: int32,
    matrix_end: int32,
    value_correction_0: float32,
    value_correction_1: float32,
    projected_cross: float32,
    first_tangent_sweep: bool,
    uio: int32,
    cio: int32,
    cfg: SCCConfigStruct,
    bsm_nzb_coords: wp.array2d[int32],
    bsm_nzb_values: wp.array[vec6f],
    jacobian_nzb_values: wp.array[vec6f],
    contact_nzb_offsets: wp.array[int32],
    problem_mu: wp.array[float32],
    problem_P: wp.array[float32],
    problem_v_f: wp.array[float32],
    problem_v_b: wp.array[float32],
    problem_diag: wp.array[float32],
    projected_diag: wp.array[float32],
    eta: wp.array[float32],
    inequality_tangent_cross: wp.array[float32],
    body_space: wp.array[float32],
    solution_lambdas: wp.array[float32],
) -> vec3f:
    nzb_offset = contact_nzb_offsets[mapped_id]
    block_count = int32(3)
    if nzb_offset + int32(3) < matrix_end and bsm_nzb_coords[nzb_offset + int32(3), 0] == row:
        block_count = int32(6)
    value_0 = eta[row_start + row] * solution_lambdas[vec_idx] + value_correction_0
    value_1 = eta[row_start + row + int32(1)] * solution_lambdas[vec_idx + int32(1)] + value_correction_1
    block_offset = int32(0)
    while block_offset < block_count:
        nzb_idx = nzb_offset + block_offset
        block_0 = bsm_nzb_values[nzb_idx]
        block_1 = bsm_nzb_values[nzb_idx + int32(1)]
        x_idx = col_start + bsm_nzb_coords[nzb_idx, 1]
        for j in range(6):
            body_value = body_space[x_idx + j]
            value_0 += block_0[j] * body_value
            value_1 += block_1[j] * body_value
        block_offset += int32(3)
    value_0 += problem_v_f[vec_idx]
    value_1 += problem_v_f[vec_idx + int32(1)]
    old_lambda = wp.vec2f(solution_lambdas[vec_idx], solution_lambdas[vec_idx + int32(1)])
    off_diagonal = inequality_tangent_cross[uio + uid]
    if first_tangent_sweep:
        off_diagonal = float32(0.0)
        block_offset = int32(0)
        while block_offset < block_count:
            nzb_idx = nzb_offset + block_offset
            mass_weighted_t0 = bsm_nzb_values[nzb_idx]
            jacobian_t1 = jacobian_nzb_values[nzb_idx + int32(1)]
            for j in range(6):
                off_diagonal += mass_weighted_t0[j] * jacobian_t1[j]
            block_offset += int32(3)
        off_diagonal *= problem_P[vec_idx + int32(1)]
        inequality_tangent_cross[uio + uid] = off_diagonal
    off_diagonal -= projected_cross
    new_lambda = _project_contact_tangent_update(
        old_lambda,
        wp.vec2f(value_0, value_1),
        wp.vec2f(projected_diag[vec_idx], projected_diag[vec_idx + int32(1)]),
        off_diagonal,
        cfg.regularization,
        cfg.omega,
        problem_mu[cio + cid]
        * _contact_friction_normal_load(
            solution_lambdas[vec_idx + int32(2)],
            problem_v_b[vec_idx + int32(2)],
            problem_P[vec_idx + int32(2)],
            wp.abs(problem_diag[vec_idx + int32(2)]) * problem_P[vec_idx + int32(2)] * problem_P[vec_idx + int32(2)],
            cfg.regularization,
            cfg.omega,
        ),
    )
    delta_0 = new_lambda.x - old_lambda.x
    delta_1 = new_lambda.y - old_lambda.y
    solution_lambdas[vec_idx] = new_lambda.x
    solution_lambdas[vec_idx + int32(1)] = new_lambda.y
    body_delta_0 = problem_P[vec_idx] * delta_0
    body_delta_1 = problem_P[vec_idx + int32(1)] * delta_1
    block_offset = int32(0)
    while block_offset < block_count:
        nzb_idx = nzb_offset + block_offset
        x_idx = col_start + bsm_nzb_coords[nzb_idx, 1]
        jacobian_0 = jacobian_nzb_values[nzb_idx]
        jacobian_1 = jacobian_nzb_values[nzb_idx + int32(1)]
        for j in range(6):
            body_space[x_idx + j] += jacobian_0[j] * body_delta_0 + jacobian_1[j] * body_delta_1
        block_offset += int32(3)
    return vec3f(delta_0, delta_1, 0.0)


@wp.kernel
def _prepare_full_sparse_unilateral_schur(
    bsm_num_nzb: wp.array[int32],
    bsm_nzb_start: wp.array[int32],
    bsm_nzb_coords: wp.array2d[int32],
    bsm_nzb_values: wp.array[vec6f],
    jacobian_nzb_values: wp.array[vec6f],
    bsm_row_start: wp.array[int32],
    bsm_col_start: wp.array[int32],
    bounded_nzb_offsets: wp.array[wp.vec2i],
    limit_nzb_offsets: wp.array[int32],
    contact_nzb_offsets: wp.array[int32],
    limit_indices: wp.array[int32],
    contact_indices: wp.array[int32],
    problem_nbc: wp.array[int32],
    problem_nl: wp.array[int32],
    problem_nc: wp.array[int32],
    problem_bcio: wp.array[int32],
    problem_lio: wp.array[int32],
    problem_cio: wp.array[int32],
    problem_vio: wp.array[int32],
    problem_P: wp.array[float32],
    problem_v_f: wp.array[float32],
    eta: wp.array[float32],
    problem_njc: wp.array[int32],
    response_mio: wp.array[int32],
    response_stride: wp.array[int32],
    compact_schur: wp.array[float32],
    compact_q: wp.array[float32],
    body_space: wp.array[float32],
    solution_lambdas: wp.array[float32],
    workers_per_world: int32,
    has_coupled_rows: wp.bool,
    coupled_row: wp.array2d[int32],
    coupled_coef: wp.array2d[float32],
    jacobian_row_scale: wp.array[float32],
):
    """Build the full compact operator with parallel rows and matrix entries."""
    tid = wp.tid()
    lane = tid % workers_per_world
    wid = tid / workers_per_world
    nbc = problem_nbc[wid]
    nl = problem_nl[wid]
    nc = problem_nc[wid]
    njc = problem_njc[wid]
    scalar_count = nbc + nl
    num_unilateral_rows = scalar_count + int32(3) * nc
    if num_unilateral_rows == int32(0) or num_unilateral_rows > int32(512):
        return
    if not _compact_schur_fits(njc, num_unilateral_rows, response_stride[wid]):
        return
    bcio = problem_bcio[wid]
    lio = problem_lio[wid]
    cio = problem_cio[wid]
    vio = problem_vio[wid]
    response_offset = response_mio[wid]
    row_start = bsm_row_start[wid]
    col_start = bsm_col_start[wid]
    matrix_end = bsm_nzb_start[wid] + bsm_num_nzb[wid]
    # Form the full constraint-space operator once, avoiding sparse body
    # gathers and updates in every projected sweep. Store its negative to
    # retain the compact correction's subtractive update convention.
    for unilateral in range(lane, num_unilateral_rows, workers_per_world):
        row = njc + unilateral
        offsets = _unilateral_nzb_offsets(
            unilateral,
            njc,
            nbc,
            scalar_count,
            bcio,
            lio,
            cio,
            matrix_end,
            bsm_nzb_coords,
            limit_indices,
            contact_indices,
            bounded_nzb_offsets,
            limit_nzb_offsets,
            contact_nzb_offsets,
        )
        value = eta[row_start + row] * solution_lambdas[vio + row]
        for k in range(2):
            idx = offsets[k]
            if idx >= int32(0):
                block = bsm_nzb_values[idx]
                body = col_start + bsm_nzb_coords[idx, 1]
                for component in range(6):
                    value += block[component] * body_space[body + component]
        if has_coupled_rows and unilateral < nbc:
            value += coupled_rows_product(
                vio + row, vio, coupled_row, coupled_coef, jacobian_row_scale, solution_lambdas
            )
        compact_q[vio + row] = value + problem_v_f[vio + row]
    for entry in range(lane, num_unilateral_rows * num_unilateral_rows, workers_per_world):
        column = entry / num_unilateral_rows
        row = entry % num_unilateral_rows
        row_blocks = _unilateral_nzb_offsets(
            row,
            njc,
            nbc,
            scalar_count,
            bcio,
            lio,
            cio,
            matrix_end,
            bsm_nzb_coords,
            limit_indices,
            contact_indices,
            bounded_nzb_offsets,
            limit_nzb_offsets,
            contact_nzb_offsets,
        )
        column_blocks = _unilateral_nzb_offsets(
            column,
            njc,
            nbc,
            scalar_count,
            bcio,
            lio,
            cio,
            matrix_end,
            bsm_nzb_coords,
            limit_indices,
            contact_indices,
            bounded_nzb_offsets,
            limit_nzb_offsets,
            contact_nzb_offsets,
        )
        value = float32(0.0)
        for i in range(2):
            row_block = row_blocks[i]
            if row_block >= int32(0):
                for j in range(2):
                    column_block = column_blocks[j]
                    if column_block >= int32(0):
                        if bsm_nzb_coords[row_block, 1] == bsm_nzb_coords[column_block, 1]:
                            weighted = bsm_nzb_values[row_block]
                            jacobian = jacobian_nzb_values[column_block]
                            for component in range(6):
                                value += weighted[component] * jacobian[component]
        value *= problem_P[vio + njc + column]
        if row == column:
            value += eta[row_start + njc + row]
        elif has_coupled_rows and row < nbc and column < nbc:
            value += coupled_rows_entry(
                vio + njc + row, vio, njc + column, coupled_row, coupled_coef, jacobian_row_scale
            )
        compact_schur[response_offset + column * num_unilateral_rows + row] -= value


@wp.kernel
def _solve_scc_sparse_inequalities_pgs_cooperative(
    bsm_num_nzb: wp.array[int32],
    bsm_nzb_start: wp.array[int32],
    bsm_nzb_coords: wp.array2d[int32],
    bsm_nzb_values: wp.array[vec6f],
    jacobian_nzb_values: wp.array[vec6f],
    bsm_row_start: wp.array[int32],
    bsm_col_start: wp.array[int32],
    bounded_nzb_offsets: wp.array[wp.vec2i],
    limit_nzb_offsets: wp.array[int32],
    contact_nzb_offsets: wp.array[int32],
    limit_indices: wp.array[int32],
    contact_indices: wp.array[int32],
    problem_nbc: wp.array[int32],
    problem_nl: wp.array[int32],
    problem_nc: wp.array[int32],
    problem_bcio: wp.array[int32],
    problem_lio: wp.array[int32],
    problem_cio: wp.array[int32],
    problem_uio: wp.array[int32],
    problem_bcgo: wp.array[int32],
    problem_lcgo: wp.array[int32],
    problem_ccgo: wp.array[int32],
    problem_vio: wp.array[int32],
    problem_mu: wp.array[float32],
    problem_bound_lower: wp.array[float32],
    problem_bound_upper: wp.array[float32],
    problem_P: wp.array[float32],
    problem_v_f: wp.array[float32],
    problem_v_b: wp.array[float32],
    problem_diag: wp.array[float32],
    projected_diag: wp.array[float32],
    eta: wp.array[float32],
    problem_njc: wp.array[int32],
    bilateral_vio: wp.array[int32],
    response_mio: wp.array[int32],
    response_stride: wp.array[int32],
    bilateral_coupling: wp.array[float32],
    bilateral_response: wp.array[float32],
    bilateral_delta: wp.array[float32],
    compact_schur: wp.array[float32],
    compact_q: wp.array[float32],
    enable_compact_schur: wp.bool,
    inequality_num_colors: wp.array[int32],
    inequality_ids_by_color: wp.array[int32],
    inequality_color_starts: wp.array[int32],
    inequality_group_starts: wp.array[int32],
    inequality_tangent_cross: wp.array[float32],
    block_iteration: int32,
    solver_config: wp.array[SCCConfigStruct],
    solver_status: wp.array[SCCStatus],
    body_space: wp.array[float32],
    solution_lambdas: wp.array[float32],
    has_coupled_rows: wp.bool,
    coupled_row: wp.array2d[int32],
    coupled_coef: wp.array2d[float32],
    jacobian_row_scale: wp.array[float32],
):
    """Apply sparse PGS with one warp cooperating on each articulated world.

    Full compact operators and velocities must be initialized by
    ``_prepare_full_sparse_unilateral_schur`` before this launch.
    Contact-free full operators stop at exact impulse fixed points or
    bounded-row stationarity and report the completed sweep count.
    """
    tid = wp.tid()
    lane = tid % int32(32)
    wid = tid / int32(32)
    cfg = solver_config[wid]
    if block_iteration >= int32(0) and block_iteration >= cfg.max_alternating_iterations:
        return
    nbc = problem_nbc[wid]
    nl = problem_nl[wid]
    nc = problem_nc[wid]
    if nbc + nl + nc == int32(0):
        if lane == int32(0) and block_iteration == int32(_FUSED_BILATERAL_BLOCK):
            status = solver_status[wid]
            status.iterations = int32(1)
            solver_status[wid] = status
        return
    bcio = problem_bcio[wid]
    lio = problem_lio[wid]
    cio = problem_cio[wid]
    uio = problem_uio[wid]
    schedule_offset = uio + wid
    bcgo = problem_bcgo[wid]
    lcgo = problem_lcgo[wid]
    ccgo = problem_ccgo[wid]
    vio = problem_vio[wid]
    njc = problem_njc[wid]
    response_offset = response_mio[wid]
    response_row_stride = response_stride[wid]
    scalar_count = nbc + nl
    num_unilateral_rows = scalar_count + int32(3) * nc
    use_compact_schur = enable_compact_schur and _compact_schur_fits(njc, num_unilateral_rows, response_row_stride)
    bvio = bilateral_vio[wid]
    row_start = bsm_row_start[wid]
    col_start = bsm_col_start[wid]
    matrix_end = bsm_nzb_start[wid] + bsm_num_nzb[wid]
    sweep_count = cfg.inequality_sweeps_per_iteration
    use_full_schur = use_compact_schur and num_unilateral_rows <= int32(512)
    if (
        use_full_schur
        and nc > int32(0)
        and num_unilateral_rows <= int32(128)
        and block_iteration == int32(_FUSED_BILATERAL_BLOCK)
    ):
        # The register-resident compact kernels sweep these worlds.
        return
    first_tangent_sweep = int32(0)
    if block_iteration == int32(_FUSED_INEQUALITY_BLOCK):
        tangent_sweep_count = sweep_count * cfg.max_alternating_iterations / int32(2)
        sweep_count = (sweep_count + int32(1)) * cfg.max_alternating_iterations
        first_tangent_sweep = sweep_count - tangent_sweep_count
    elif block_iteration == int32(_FUSED_BILATERAL_BLOCK):
        sweep_count *= cfg.max_alternating_iterations

    if use_full_schur and nc == int32(0) and block_iteration == int32(_FUSED_BILATERAL_BLOCK):
        # Scalar Schur sweeps are sequential, but their working set fits on
        # chip. Avoid a dependent global-memory round trip for every row.
        # Tile stores synchronize the block; inactive lanes use scratch slots.
        q = wp.tile_zeros(shape=(544,), dtype=float32, storage="shared")
        impulses = wp.tile_zeros(shape=(544,), dtype=float32, storage="shared")
        diagonals = wp.tile_zeros(shape=(544,), dtype=float32, storage="shared")
        lowers = wp.tile_zeros(shape=(544,), dtype=float32, storage="shared")
        uppers = wp.tile_zeros(shape=(544,), dtype=float32, storage="shared")
        scales = wp.tile_zeros(shape=(544,), dtype=float32, storage="shared")
        order = wp.tile_zeros(shape=(544,), dtype=int32, storage="shared")
        chunks = (scalar_count + int32(31)) / int32(32)
        for chunk in range(chunks):
            target = lane + int32(32) * chunk
            safe_target = wp.min(target, scalar_count - int32(1))
            index = vio + njc + safe_target
            shared_index = wp.where(target < scalar_count, target, int32(512) + lane)
            lower = float32(0.0)
            upper = float32(0.0)
            if safe_target < nbc:
                lower = problem_bound_lower[bcio + safe_target]
                upper = problem_bound_upper[bcio + safe_target]
            q[shared_index] = compact_q[index]
            impulses[shared_index] = solution_lambdas[index]
            diagonals[shared_index] = projected_diag[index]
            lowers[shared_index] = lower
            uppers[shared_index] = upper
            scales[shared_index] = problem_P[index]
            order[shared_index] = inequality_ids_by_color[uio + safe_target]

        completed = int32(0)
        for sweep in range(sweep_count):
            changed = wp.bool(False)
            # Forward scalar sweeps visit the color/group storage order.
            for slot in range(scalar_count):
                uid = order[slot]
                row = bcgo + uid - njc
                valid = wp.bool(True)
                if uid >= nbc:
                    row = lcgo + uid - nbc - njc
                    valid = limit_indices[lio + uid - nbc] >= int32(0)
                old_value = impulses[row]
                value = old_value
                if valid:
                    if uid < nbc:
                        value = _project_box_update(
                            old_value, q[row], diagonals[row], cfg.regularization, cfg.omega, lowers[row], uppers[row]
                        )
                    elif diagonals[row] > FLOAT32_EPS:
                        value = wp.max(
                            float32(0.0),
                            old_value - cfg.omega * q[row] / (diagonals[row] + cfg.regularization + FLOAT32_EPS),
                        )
                delta = value - old_value
                changed = changed or delta != float32(0.0)
                write_index = wp.where(lane == int32(0), row, int32(512) + lane)
                impulses[write_index] = value
                if delta != float32(0.0):
                    for chunk in range(chunks):
                        target = lane + int32(32) * chunk
                        shared_index = wp.where(target < scalar_count, target, int32(512) + lane)
                        coefficient = float32(0.0)
                        if target < scalar_count:
                            coefficient = compact_schur[response_offset + row * scalar_count + target]
                        q[shared_index] = q[shared_index] - coefficient * delta
            completed = sweep + int32(1)
            if not changed:
                break
            if nl == int32(0) and cfg.tolerance > float32(0.0):
                violations = float32(0.0)
                for bounded_row in range(lane, nbc, int32(32)):
                    value = impulses[bounded_row]
                    gradient = q[bounded_row]
                    lower = lowers[bounded_row]
                    upper = uppers[bounded_row]
                    valid = wp.isfinite(value) and wp.isfinite(gradient) and value >= lower and value <= upper
                    stationary = lower == upper
                    stationary = stationary or (value == lower and gradient >= float32(0.0))
                    stationary = stationary or (value == upper and gradient <= float32(0.0))
                    stationary = stationary or (
                        value > lower
                        and value < upper
                        and wp.abs(gradient) <= cfg.tolerance * wp.abs(scales[bounded_row])
                    )
                    projected = _project_box_update(
                        value, gradient, diagonals[bounded_row], cfg.regularization, cfg.omega, lower, upper
                    )
                    valid = valid and wp.isfinite(projected) and wp.abs(projected - value) <= cfg.tolerance
                    if not valid or not stationary:
                        violations += float32(1.0)
                if _subgroup_sum(violations) == float32(0.0):
                    break
        for target in range(lane, scalar_count, int32(32)):
            compact_q[vio + njc + target] = q[target]
            solution_lambdas[vio + njc + target] = impulses[target]
        if lane == int32(0):
            status = solver_status[wid]
            status.iterations = completed
            solver_status[wid] = status
        return

    completed_sweeps = int32(0)
    for sweep in range(sweep_count):
        sweep_changed = wp.bool(False)
        # The second phase only updates contact tangents.
        phase_count = wp.where(nc > int32(0), int32(2), int32(1))
        if block_iteration == int32(_FUSED_INEQUALITY_BLOCK) and sweep < first_tangent_sweep:
            phase_count = int32(1)
        for phase in range(phase_count):
            schedule_sweep = sweep
            if block_iteration == int32(_FUSED_BILATERAL_BLOCK):
                schedule_sweep = sweep % cfg.inequality_sweeps_per_iteration
            reverse_colors = phase == int32(1) and schedule_sweep % int32(2) != int32(0)
            num_colors = inequality_num_colors[wid]
            for color_index in range(num_colors):
                color = color_index
                if reverse_colors:
                    color = num_colors - int32(1) - color_index
                group_start = inequality_color_starts[schedule_offset + color]
                group_end = inequality_color_starts[schedule_offset + color + int32(1)]
                for group in range(group_start, group_end):
                    slot_start = inequality_group_starts[schedule_offset + group]
                    slot_end = inequality_group_starts[schedule_offset + group + int32(1)]
                    for slot_iteration in range(slot_end - slot_start):
                        slot = slot_start + slot_iteration
                        if reverse_colors:
                            slot = slot_end - int32(1) - slot_iteration
                        uid = inequality_ids_by_color[uio + slot]
                        mapped_id = int32(-1)
                        if uid < scalar_count and phase != int32(0):
                            continue
                        if uid < nbc:
                            mapped_id = bcio + uid
                        elif uid < scalar_count:
                            mapped_id = limit_indices[lio + uid - nbc]
                        else:
                            mapped_id = contact_indices[cio + uid - scalar_count]

                        row = bcgo + uid
                        if uid >= nbc and uid < scalar_count:
                            row = lcgo + uid - nbc
                        elif uid >= scalar_count:
                            row = ccgo + int32(3) * (uid - scalar_count)
                        vec_idx = vio + row
                        unilateral_row = row - njc
                        correction_0 = float32(0.0)
                        correction_1 = float32(0.0)
                        projected_cross = float32(0.0)
                        if mapped_id >= int32(0):
                            if use_compact_schur:
                                if lane == int32(0):
                                    correction = _compact_unilateral_correction(
                                        compact_q, vio + njc, unilateral_row, uid, scalar_count, phase
                                    )
                                    correction_0 = correction.x
                                    correction_1 = correction.y
                                    if uid >= scalar_count and phase != int32(0):
                                        projected_cross = compact_schur[
                                            response_offset
                                            + (unilateral_row + int32(1)) * num_unilateral_rows
                                            + unilateral_row
                                        ]
                            else:
                                partial_0 = float32(0.0)
                                partial_1 = float32(0.0)
                                partial_cross = float32(0.0)
                                for bilateral_row in range(lane, njc, int32(32)):
                                    index = response_offset + bilateral_row * response_row_stride + unilateral_row
                                    bilateral_value = bilateral_delta[bvio + bilateral_row]
                                    if uid < scalar_count or phase == int32(0):
                                        component = int32(0)
                                        if uid >= scalar_count:
                                            component = int32(2)
                                        partial_0 += bilateral_coupling[index + component] * bilateral_value
                                    else:
                                        partial_0 += bilateral_coupling[index] * bilateral_value
                                        partial_1 += bilateral_coupling[index + int32(1)] * bilateral_value
                                        partial_cross += (
                                            bilateral_coupling[index] * bilateral_response[index + int32(1)]
                                        )
                                correction_0 = _subgroup_sum(partial_0)
                                correction_1 = _subgroup_sum(partial_1)
                                projected_cross = _subgroup_sum(partial_cross)

                        delta_0 = float32(0.0)
                        delta_1 = float32(0.0)
                        if lane == int32(0):
                            if mapped_id >= int32(0) and not use_full_schur:
                                if uid < nbc:
                                    if phase == int32(0):
                                        delta_0 = _cooperative_sparse_bounded_update(
                                            mapped_id,
                                            row,
                                            vec_idx,
                                            row_start,
                                            col_start,
                                            matrix_end,
                                            correction_0,
                                            cfg,
                                            bsm_nzb_coords,
                                            bsm_nzb_values,
                                            jacobian_nzb_values,
                                            bounded_nzb_offsets,
                                            problem_bound_lower,
                                            problem_bound_upper,
                                            # The body impulse of a decoupled joint row includes its body share
                                            jacobian_row_scale,
                                            problem_v_f,
                                            projected_diag,
                                            eta,
                                            body_space,
                                            solution_lambdas,
                                            has_coupled_rows,
                                            coupled_row,
                                            coupled_coef,
                                        )
                                elif uid < scalar_count:
                                    if phase == int32(0):
                                        delta_0 = _cooperative_sparse_limit_update(
                                            mapped_id,
                                            row,
                                            vec_idx,
                                            row_start,
                                            col_start,
                                            matrix_end,
                                            correction_0,
                                            cfg,
                                            bsm_nzb_coords,
                                            bsm_nzb_values,
                                            jacobian_nzb_values,
                                            limit_nzb_offsets,
                                            problem_P,
                                            problem_v_f,
                                            projected_diag,
                                            eta,
                                            body_space,
                                            solution_lambdas,
                                        )
                                elif phase == int32(0):
                                    delta_0 = _cooperative_sparse_contact_normal_update(
                                        mapped_id,
                                        row,
                                        vec_idx,
                                        row_start,
                                        col_start,
                                        matrix_end,
                                        correction_0,
                                        cfg,
                                        bsm_nzb_coords,
                                        bsm_nzb_values,
                                        jacobian_nzb_values,
                                        contact_nzb_offsets,
                                        problem_P,
                                        problem_v_f,
                                        projected_diag,
                                        eta,
                                        body_space,
                                        solution_lambdas,
                                    )
                                else:
                                    tangent_delta = _cooperative_sparse_contact_tangent_update(
                                        mapped_id,
                                        uid - scalar_count,
                                        uid,
                                        row,
                                        vec_idx,
                                        row_start,
                                        col_start,
                                        matrix_end,
                                        correction_0,
                                        correction_1,
                                        projected_cross,
                                        sweep == first_tangent_sweep,
                                        uio,
                                        cio,
                                        cfg,
                                        bsm_nzb_coords,
                                        bsm_nzb_values,
                                        jacobian_nzb_values,
                                        contact_nzb_offsets,
                                        problem_mu,
                                        problem_P,
                                        problem_v_f,
                                        problem_v_b,
                                        problem_diag,
                                        projected_diag,
                                        eta,
                                        inequality_tangent_cross,
                                        body_space,
                                        solution_lambdas,
                                    )
                                    delta_0 = tangent_delta.x
                                    delta_1 = tangent_delta.y
                            if mapped_id >= int32(0) and use_full_schur:
                                component = _cooperative_unilateral_component(uid, scalar_count, phase)
                                index = vec_idx + component
                                old_lambda = solution_lambdas[index]
                                new_lambda = old_lambda
                                if uid < nbc:
                                    new_lambda = _project_box_update(
                                        old_lambda,
                                        correction_0,
                                        projected_diag[index],
                                        cfg.regularization,
                                        cfg.omega,
                                        problem_bound_lower[mapped_id],
                                        problem_bound_upper[mapped_id],
                                    )
                                elif uid < scalar_count:
                                    diagonal = projected_diag[index]
                                    if diagonal > FLOAT32_EPS:
                                        new_lambda = wp.max(
                                            float32(0.0),
                                            old_lambda
                                            - cfg.omega * correction_0 / (diagonal + cfg.regularization + FLOAT32_EPS),
                                        )
                                elif phase == int32(0):
                                    new_lambda = _project_contact_normal_update(
                                        old_lambda, correction_0, projected_diag[index], cfg.regularization, cfg.omega
                                    )
                                else:
                                    old_tangent = wp.vec2f(old_lambda, solution_lambdas[index + int32(1)])
                                    new_tangent = _project_contact_tangent_update(
                                        old_tangent,
                                        wp.vec2f(correction_0, correction_1),
                                        wp.vec2f(projected_diag[index], projected_diag[index + int32(1)]),
                                        -projected_cross,
                                        cfg.regularization,
                                        cfg.omega,
                                        problem_mu[cio + uid - scalar_count]
                                        * _contact_friction_normal_load(
                                            solution_lambdas[index + int32(2)],
                                            problem_v_b[index + int32(2)],
                                            problem_P[index + int32(2)],
                                            wp.abs(problem_diag[index + int32(2)])
                                            * problem_P[index + int32(2)]
                                            * problem_P[index + int32(2)],
                                            cfg.regularization,
                                            cfg.omega,
                                        ),
                                    )
                                    new_lambda = new_tangent.x
                                    delta_1 = new_tangent.y - old_tangent.y
                                    solution_lambdas[index + int32(1)] = new_tangent.y
                                delta_0 = new_lambda - old_lambda
                                solution_lambdas[index] = new_lambda
                        delta_0 = _broadcast_lane_0_32(delta_0)
                        delta_1 = _broadcast_lane_0_32(delta_1)
                        sweep_changed = sweep_changed or delta_0 != float32(0.0) or delta_1 != float32(0.0)
                        if mapped_id >= int32(0) and (delta_0 != float32(0.0) or delta_1 != float32(0.0)):
                            component = _cooperative_unilateral_component(uid, scalar_count, phase)
                            if use_compact_schur:
                                for target in range(lane, num_unilateral_rows, int32(32)):
                                    value = (
                                        compact_schur[
                                            response_offset
                                            + (unilateral_row + component) * num_unilateral_rows
                                            + target
                                        ]
                                        * delta_0
                                    )
                                    if uid >= scalar_count and phase != int32(0):
                                        value += (
                                            compact_schur[
                                                response_offset
                                                + (unilateral_row + int32(1)) * num_unilateral_rows
                                                + target
                                            ]
                                            * delta_1
                                        )
                                    compact_q[vio + njc + target] -= value
                            else:
                                for bilateral_row in range(lane, njc, int32(32)):
                                    index = response_offset + bilateral_row * response_row_stride + unilateral_row
                                    if uid < scalar_count:
                                        if phase == int32(0):
                                            bilateral_delta[bvio + bilateral_row] -= bilateral_response[index] * delta_0
                                    elif phase == int32(0):
                                        bilateral_delta[bvio + bilateral_row] -= (
                                            bilateral_response[index + int32(2)] * delta_0
                                        )
                                    else:
                                        bilateral_delta[bvio + bilateral_row] -= (
                                            bilateral_response[index] * delta_0
                                            + bilateral_response[index + int32(1)] * delta_1
                                        )
                        _sync_warp_32()

        completed_sweeps = sweep + int32(1)
        # An exact fixed point stays unchanged in all remaining scalar sweeps.
        if use_full_schur and nc == int32(0) and not sweep_changed:
            break

        # Tiny impulse updates alone do not certify weak friction. Require
        # correct signs on the box faces and physical velocity tolerance
        # inside the box, as well as the configured projected-update tolerance.
        if use_full_schur and nc == int32(0) and nl == int32(0) and cfg.tolerance > float32(0.0):
            violations = float32(0.0)
            for bounded_row in range(lane, nbc, int32(32)):
                index = vio + njc + bounded_row
                value = solution_lambdas[index]
                gradient = compact_q[index]
                lower = problem_bound_lower[bcio + bounded_row]
                upper = problem_bound_upper[bcio + bounded_row]
                valid = wp.isfinite(value) and wp.isfinite(gradient) and value >= lower and value <= upper
                stationary = lower == upper
                stationary = stationary or (value == lower and gradient >= float32(0.0))
                stationary = stationary or (value == upper and gradient <= float32(0.0))
                stationary = stationary or (
                    value > lower and value < upper and wp.abs(gradient) <= cfg.tolerance * wp.abs(problem_P[index])
                )
                projected = _project_box_update(
                    value, gradient, projected_diag[index], cfg.regularization, cfg.omega, lower, upper
                )
                valid = valid and wp.isfinite(projected) and wp.abs(projected - value) <= cfg.tolerance
                if not valid or not stationary:
                    violations += float32(1.0)
            if _subgroup_sum(violations) == float32(0.0):
                break

    if lane == int32(0) and block_iteration == int32(_FUSED_BILATERAL_BLOCK):
        status = solver_status[wid]
        status.iterations = completed_sweeps
        solver_status[wid] = status


@wp.func
def _compact_unilateral_row(
    uid: int32, nbc: int32, scalar_count: int32, bcgo: int32, lcgo: int32, ccgo: int32, njc: int32
) -> int32:
    """Map a scheduled inequality id to its first compact (unilateral) row."""
    row = bcgo + uid
    if uid >= scalar_count:
        row = ccgo + int32(3) * (uid - scalar_count)
    elif uid >= nbc:
        row = lcgo + uid - nbc
    return row - njc


@wp.func
def _scheduled_compact_id(
    uid: int32,
    nbc: int32,
    scalar_count: int32,
    lio: int32,
    cio: int32,
    limit_indices: wp.array[int32],
    contact_indices: wp.array[int32],
) -> float32:
    """Encode a scheduled inequality id exactly as float, or -1 for unmapped rows."""
    if uid >= nbc and uid < scalar_count:
        if limit_indices[lio + uid - nbc] < int32(0):
            return float32(-1.0)
    elif uid >= scalar_count:
        if contact_indices[cio + uid - scalar_count] < int32(0):
            return float32(-1.0)
    return float32(uid)


COMPACT_SCHUR_PGS_BLOCK_DIM = 128
"""Threads per block for compact Schur sweeps: four one-warp worlds per block."""

COMPACT_SCHUR_PGS_TIERS = (64, 96, 128)
"""Row capacities of the compact sweeps; each world uses the smallest that fits."""


@cache
def make_compact_schur_pgs_kernel(max_rows: int):
    """Build a compact sweep with register storage matched to its row range.

    Each world is swept by one warp; launch with ``dim = num_worlds * 32`` and
    :data:`COMPACT_SCHUR_PGS_BLOCK_DIM` threads per block.
    """
    if max_rows not in (32, *COMPACT_SCHUR_PGS_TIERS):
        raise ValueError(f"Compact Schur kernels support 32 or {COMPACT_SCHUR_PGS_TIERS} rows.")
    chunks = max_rows // 32
    # Each tier sweeps the worlds above the next smaller tier.
    min_rows = max((tier for tier in COMPACT_SCHUR_PGS_TIERS if tier < max_rows), default=0)
    vector = wp.types.vector(length=chunks, dtype=float32)
    index_vector = wp.types.vector(length=chunks, dtype=int32)

    @wp.func
    def get_component(values: vector, index: int32) -> float32:
        value = values[0]
        for i in range(1, wp.static(chunks)):
            value = wp.where(index == int32(i), values[i], value)
        return value

    @wp.func
    def set_component(values: vector, index: int32, value: float32) -> vector:
        result = vector()
        for i in range(wp.static(chunks)):
            result[i] = wp.where(index == int32(i), value, values[i])
        return result

    @wp.func
    def load_schur_row(schur: wp.array[float32], base: int32, lane: int32, nu: int32) -> vector:
        values = vector()
        for i in range(wp.static(chunks)):
            # Inactive components are never gathered or stored.
            target = wp.min(lane + int32(32) * i, nu - int32(1))
            values[i] = schur[base + target]
        return values

    # Capping registers keeps 24 warps resident per SM with 128-thread blocks;
    # the serial sweeps are latency bound, so occupancy outweighs minor spills.
    @wp.kernel(
        module="unique",
        module_options={"deterministic": wp.DeterministicMode.NOT_GUARANTEED},
        enable_backward=False,
        cuda_max_registers=80,
    )
    def solve_compact_schur_pgs(
        limit_indices: wp.array[int32],
        contact_indices: wp.array[int32],
        problem_nbc: wp.array[int32],
        problem_nl: wp.array[int32],
        problem_nc: wp.array[int32],
        problem_bcio: wp.array[int32],
        problem_lio: wp.array[int32],
        problem_cio: wp.array[int32],
        problem_uio: wp.array[int32],
        problem_bcgo: wp.array[int32],
        problem_lcgo: wp.array[int32],
        problem_ccgo: wp.array[int32],
        problem_vio: wp.array[int32],
        problem_mu: wp.array[float32],
        problem_bound_lower: wp.array[float32],
        problem_bound_upper: wp.array[float32],
        problem_P: wp.array[float32],
        problem_v_b: wp.array[float32],
        problem_diag: wp.array[float32],
        projected_diag: wp.array[float32],
        problem_njc: wp.array[int32],
        response_mio: wp.array[int32],
        response_stride: wp.array[int32],
        compact_schur: wp.array[float32],
        compact_q: wp.array[float32],
        inequality_num_colors: wp.array[int32],
        inequality_ids_by_color: wp.array[int32],
        inequality_color_starts: wp.array[int32],
        inequality_group_starts: wp.array[int32],
        solver_config: wp.array[SCCConfigStruct],
        solver_status: wp.array[SCCStatus],
        solution_lambdas: wp.array[float32],
    ):
        """Sweep one world's dense compact Schur system per warp.

        Handles the fused-bilateral schedule for worlds with contacts whose compact
        operator fits in the selected row range; ``_solve_scc_sparse_inequalities_pgs_cooperative``
        covers the remaining worlds. Each lane keeps its velocity rows,
        impulses, and projection inputs in registers. Warp shuffles gather them
        for the ordered projections; only the reversed schedule is shared.
        """
        tid = wp.tid()
        lane = tid % int32(32)
        wid = tid / int32(32)
        cfg = solver_config[wid]
        nbc = problem_nbc[wid]
        nl = problem_nl[wid]
        nc = problem_nc[wid]
        scalar_count = nbc + nl
        slots = scalar_count + nc
        nu = scalar_count + int32(3) * nc
        njc = problem_njc[wid]
        # Contact-free worlds keep the fixed-point early-out of the general kernel.
        if (
            nc == int32(0)
            or nu > int32(max_rows)
            or nu <= int32(min_rows)
            or not _compact_schur_fits(njc, nu, response_stride[wid])
        ):
            return
        uio = problem_uio[wid]
        bcio = problem_bcio[wid]
        lio = problem_lio[wid]
        cio = problem_cio[wid]
        bcgo = problem_bcgo[wid]
        lcgo = problem_lcgo[wid]
        ccgo = problem_ccgo[wid]
        vio = problem_vio[wid]
        q_offset = vio + njc
        s_offset = response_mio[wid]
        schedule_offset = uio + wid

        # Forward sweeps visit slots in storage order; odd tangent sweeps reverse
        # the colors and the slots within each group but keep groups in order.
        # Each lane resolves the reversed slots it owns directly, so the sweep
        # needs no shared memory or block barriers and blocks can hold several worlds.
        reverse = index_vector()
        num_colors = inequality_num_colors[wid]
        position = int32(0)
        for color_index in range(num_colors):
            color = num_colors - int32(1) - color_index
            for group in range(
                inequality_color_starts[schedule_offset + color],
                inequality_color_starts[schedule_offset + color + int32(1)],
            ):
                slot_start = inequality_group_starts[schedule_offset + group]
                slot_end = inequality_group_starts[schedule_offset + group + int32(1)]
                count = slot_end - slot_start
                for chunk in range(wp.static(chunks)):
                    iteration = lane + int32(32) * chunk - position
                    if iteration >= int32(0) and iteration < count:
                        reverse[chunk] = inequality_ids_by_color[uio + slot_end - int32(1) - iteration]
                position += count

        # Keep both schedules in registers, with skipped slots marked as -1, so
        # the serial chain shuffles them instead of issuing dependent loads.
        forward_ids = vector()
        reverse_ids = vector()
        for chunk in range(wp.static(chunks)):
            step = lane + int32(32) * chunk
            if step < slots:
                forward_ids[chunk] = _scheduled_compact_id(
                    inequality_ids_by_color[uio + step], nbc, scalar_count, lio, cio, limit_indices, contact_indices
                )
                reverse_ids[chunk] = _scheduled_compact_id(
                    reverse[chunk], nbc, scalar_count, lio, cio, limit_indices, contact_indices
                )

        # Tangent phases only update contacts, so compact both schedules to their
        # mapped contact slots once instead of skipping scalar slots every sweep.
        tangent_forward_ids = vector()
        tangent_reverse_ids = vector()
        tangent_slots = int32(0)
        for step in range(slots):
            forward_uid = int32(_shuffle_lane_32(get_component(forward_ids, step / int32(32)), step % int32(32)))
            if forward_uid >= scalar_count:
                if lane == tangent_slots % int32(32):
                    tangent_forward_ids = set_component(
                        tangent_forward_ids, tangent_slots / int32(32), float32(forward_uid)
                    )
                tangent_slots += int32(1)
        reverse_slot = int32(0)
        for step in range(slots):
            reverse_uid = int32(_shuffle_lane_32(get_component(reverse_ids, step / int32(32)), step % int32(32)))
            if reverse_uid >= scalar_count:
                if lane == reverse_slot % int32(32):
                    tangent_reverse_ids = set_component(
                        tangent_reverse_ids, reverse_slot / int32(32), float32(reverse_uid)
                    )
                reverse_slot += int32(1)

        # Each lane owns a fixed number of rows throughout the solve. Only Schur rows
        # are streamed during the serial update chain.
        q = vector()
        impulses = vector()
        diagonal = vector()
        lower = vector()
        upper = vector()
        mu = vector()
        velocity_bias = vector()
        scale = vector()
        normal_diagonal = vector()
        for chunk in range(wp.static(chunks)):
            row = lane + int32(32) * chunk
            if row < nu:
                index = q_offset + row
                q[chunk] = compact_q[index]
                impulses[chunk] = solution_lambdas[index]
                diagonal[chunk] = projected_diag[index]
                velocity_bias[chunk] = problem_v_b[index]
                scale[chunk] = problem_P[index]
                normal_diagonal[chunk] = wp.abs(problem_diag[index]) * scale[chunk] * scale[chunk]
                if row >= bcgo - njc and row < bcgo - njc + nbc:
                    bounded = bcio + row - (bcgo - njc)
                    lower[chunk] = problem_bound_lower[bounded]
                    upper[chunk] = problem_bound_upper[bounded]
                if row >= ccgo - njc:
                    mu[chunk] = problem_mu[cio + (row - (ccgo - njc)) / int32(3)]

        sweep_count = cfg.inequality_sweeps_per_iteration * cfg.max_alternating_iterations
        for sweep in range(sweep_count):
            for phase in range(2):
                use_reverse = phase == int32(1) and (sweep % cfg.inequality_sweeps_per_iteration) % int32(2) != int32(0)
                phase_slots = wp.where(phase == int32(0), slots, tangent_slots)
                for step in range(phase_slots):
                    ids = forward_ids
                    if phase != int32(0):
                        ids = wp.where(use_reverse, tangent_reverse_ids, tangent_forward_ids)
                    uid = int32(_shuffle_lane_32(get_component(ids, step / int32(32)), step % int32(32)))
                    if uid < int32(0):
                        continue
                    row = _compact_unilateral_row(uid, nbc, scalar_count, bcgo, lcgo, ccgo, njc)
                    component = _cooperative_unilateral_component(uid, scalar_count, phase)
                    current = row + component
                    chunk = current / int32(32)
                    owner = current % int32(32)
                    correction = _shuffle_lane_32(get_component(q, chunk), owner)
                    old_lambda = _shuffle_lane_32(get_component(impulses, chunk), owner)
                    diag = _shuffle_lane_32(get_component(diagonal, chunk), owner)
                    bound_lower = _shuffle_lane_32(get_component(lower, chunk), owner)
                    bound_upper = _shuffle_lane_32(get_component(upper, chunk), owner)
                    s_row = load_schur_row(compact_schur, s_offset + current * nu, lane, nu)
                    t_row = vector()
                    correction_1 = float32(0.0)
                    old_lambda_1 = float32(0.0)
                    diagonal_1 = float32(0.0)
                    friction_load = float32(0.0)
                    tangent = uid >= scalar_count and phase != int32(0)
                    if tangent:
                        second_chunk = (row + int32(1)) / int32(32)
                        second_owner = (row + int32(1)) % int32(32)
                        correction_1 = _shuffle_lane_32(get_component(q, second_chunk), second_owner)
                        old_lambda_1 = _shuffle_lane_32(get_component(impulses, second_chunk), second_owner)
                        diagonal_1 = _shuffle_lane_32(get_component(diagonal, second_chunk), second_owner)
                        t_row = load_schur_row(compact_schur, s_offset + (row + int32(1)) * nu, lane, nu)
                        normal_chunk = (row + int32(2)) / int32(32)
                        normal_owner = (row + int32(2)) % int32(32)
                        lambda_n = _shuffle_lane_32(get_component(impulses, normal_chunk), normal_owner)
                        bias_n = _shuffle_lane_32(get_component(velocity_bias, normal_chunk), normal_owner)
                        scale_n = _shuffle_lane_32(get_component(scale, normal_chunk), normal_owner)
                        diagonal_n = _shuffle_lane_32(get_component(normal_diagonal, normal_chunk), normal_owner)
                        mu_c = _shuffle_lane_32(get_component(mu, normal_chunk), normal_owner)
                        friction_load = mu_c * _contact_friction_normal_load(
                            lambda_n, bias_n, scale_n, diagonal_n, cfg.regularization, cfg.omega
                        )
                    new_lambda = old_lambda
                    new_lambda_1 = old_lambda_1
                    if uid < nbc:
                        new_lambda = _project_box_update(
                            old_lambda, correction, diag, cfg.regularization, cfg.omega, bound_lower, bound_upper
                        )
                    elif uid < scalar_count:
                        if diag > FLOAT32_EPS:
                            new_lambda = wp.max(
                                float32(0.0),
                                old_lambda - cfg.omega * correction / (diag + cfg.regularization + FLOAT32_EPS),
                            )
                    elif phase == int32(0):
                        new_lambda = _project_contact_normal_update(
                            old_lambda, correction, diag, cfg.regularization, cfg.omega
                        )
                    else:
                        projected = _project_contact_tangent_update(
                            wp.vec2f(old_lambda, old_lambda_1),
                            wp.vec2f(correction, correction_1),
                            wp.vec2f(diag, diagonal_1),
                            -compact_schur[s_offset + (row + int32(1)) * nu + row],
                            cfg.regularization,
                            cfg.omega,
                            friction_load,
                        )
                        new_lambda = projected.x
                        new_lambda_1 = projected.y
                    delta_0 = new_lambda - old_lambda
                    delta_1 = new_lambda_1 - old_lambda_1
                    if lane == owner:
                        impulses = set_component(impulses, chunk, new_lambda)
                    if tangent and lane == (row + int32(1)) % int32(32):
                        impulses = set_component(impulses, (row + int32(1)) / int32(32), new_lambda_1)
                    if delta_0 != float32(0.0) or delta_1 != float32(0.0):
                        for update_chunk in range(wp.static(chunks)):
                            update = s_row[update_chunk] * delta_0
                            update += t_row[update_chunk] * delta_1
                            q[update_chunk] = q[update_chunk] - update

        for row in range(lane, nu, int32(32)):
            compact_q[q_offset + row] = get_component(q, row / int32(32))
            solution_lambdas[q_offset + row] = get_component(impulses, row / int32(32))
        if lane == int32(0):
            status = solver_status[wid]
            status.iterations = sweep_count
            solver_status[wid] = status

    return solve_compact_schur_pgs


SMALL_BILATERAL_INVERSE_SIZE = 128
_INVERSE_TILE = 32


@wp.kernel(
    module="unique", module_options={"deterministic": wp.DeterministicMode.NOT_GUARANTEED}, enable_backward=False
)
def _invert_small_bilateral_block(
    dim: wp.array[int32],
    L_storage: wp.array2d[float32],
    lower_inverse_storage: wp.array2d[float32],
    inverse_storage: wp.array2d[float32],
):
    """Form ``(L L^T)^-1 = X^T X`` with ``X = L^-1`` using 32x32 tiles, one block per world."""
    wid, lane = wp.tid()
    L = L_storage[wid]
    lower_inverse = lower_inverse_storage[wid]
    inverse = inverse_storage[wid]
    threads = wp.block_dim()
    size = wp.static(_INVERSE_TILE)
    n = dim[wid]
    tiles = (n + size - 1) // size
    L_i = wp.array(ptr=get_float32_array_offset_ptr(L, 0), shape=(n, n), dtype=float32)
    X_i = wp.array(ptr=get_float32_array_offset_ptr(lower_inverse, 0), shape=(n, n), dtype=float32)
    D_i = wp.array(ptr=get_float32_array_offset_ptr(inverse, 0), shape=(n, n), dtype=float32)
    for tile_j in range(tiles):
        for tile_i in range(tile_j, tiles):
            i = tile_i * size
            block = wp.tile_zeros(shape=(size, size), dtype=float32, storage="shared")
            diagonal = wp.tile_load(L_i, shape=(size, size), offset=(i, i), storage="shared")
            for q in range((size * size + threads - 1) // threads):
                index = (lane + q * threads) % (size * size)
                row = index // size
                col = index % size
                value = diagonal[row, col]
                if i + row >= n or i + col >= n:
                    value = wp.where(row == col, float32(1.0), float32(0.0))
                diagonal[row, col] = value
                block[row, col] = wp.where(tile_i == tile_j and row == col, float32(1.0), float32(0.0))
            for tile_k in range(tile_j, tile_i):
                left = wp.tile_load(L_i, shape=(size, size), offset=(i, tile_k * size))
                right = wp.tile_load(X_i, shape=(size, size), offset=(tile_k * size, tile_j * size))
                wp.tile_matmul(left, right, block, alpha=-1.0)
            wp.tile_lower_solve_inplace(diagonal, block)
            wp.tile_store(X_i, block, offset=(i, tile_j * size))
    for tile_i in range(tiles):
        for tile_j in range(tiles):
            block = wp.tile_zeros(shape=(size, size), dtype=float32)
            for tile_k in range(wp.max(tile_i, tile_j), tiles):
                left = wp.tile_load(X_i, shape=(size, size), offset=(tile_k * size, tile_i * size))
                right = wp.tile_load(X_i, shape=(size, size), offset=(tile_k * size, tile_j * size))
                wp.tile_matmul(wp.tile_transpose(left), right, block)
            wp.tile_store(D_i, block, offset=(tile_i * size, tile_j * size))


@wp.kernel(
    module="unique", module_options={"deterministic": wp.DeterministicMode.NOT_GUARANTEED}, enable_backward=False
)
def _apply_small_bilateral_inverse(
    dim: wp.array[int32],
    vio: wp.array[int32],
    inverse_storage: wp.array2d[float32],
    bilateral_rhs: wp.array[float32],
    problem_vio: wp.array[int32],
    problem_njc: wp.array[int32],
    bilateral_P: wp.array[float32],
    bilateral_solution: wp.array[float32],
    solution_lambdas: wp.array[float32],
):
    """Apply the cached symmetric inverse and scatter the scaled joint impulses.

    A zero active dimension keeps the previous solution.
    """
    wid, row = wp.tid()
    inverse = inverse_storage[wid]
    n = dim[wid]
    v = vio[wid]
    if row < n:
        value = float32(0.0)
        for col in range(n):
            value += inverse[col * n + row] * bilateral_rhs[v + col]
        bilateral_solution[v + row] = value
    if row < problem_njc[wid]:
        solution_lambdas[problem_vio[wid] + row] = bilateral_P[v + row] * bilateral_solution[v + row]


@cache
def make_sparse_bilateral_inverse_kernel(body_capacity: int):
    """Fuse a matrix-free bilateral RHS with the existing small inverse solve on CUDA."""
    workspace_size = body_capacity + SMALL_BILATERAL_INVERSE_SIZE

    @wp.func_native(f"__shared__ float values[{workspace_size}]; return reinterpret_cast<uint64_t>(values);")
    def workspace_pointer() -> wp.uint64: ...

    @wp.kernel(
        module="unique", module_options={"deterministic": wp.DeterministicMode.NOT_GUARANTEED}, enable_backward=False
    )
    def sparse_bilateral_inverse(
        problem_vio: wp.array[int32],
        problem_njc: wp.array[int32],
        problem_v_f: wp.array[float32],
        active_dim: wp.array[int32],
        bilateral_vio: wp.array[int32],
        bilateral_P: wp.array[float32],
        inverse_storage: wp.array2d[float32],
        bilateral_rhs: wp.array[float32],
        bilateral_solution: wp.array[float32],
        solution_lambdas: wp.array[float32],
        transpose_num_nzb: wp.array[int32],
        transpose_nzb_start: wp.array[int32],
        transpose_nzb_coords: wp.array2d[int32],
        transpose_nzb_values: wp.array[vec6f],
        transpose_row_start: wp.array[int32],
        transpose_max_cols: wp.array[int32],
        transpose_column_major: bool,
        bilateral_world_row_offsets: wp.array[int32],
        bilateral_row_starts: wp.array[int32],
        bilateral_row_nzb_indices: wp.array[int32],
        bsm_nzb_coords: wp.array2d[int32],
        bsm_nzb_values: wp.array[vec6f],
        world_start: int32,
        has_coupled_rows: wp.bool,
        coupled_row: wp.array2d[int32],
        coupled_coef: wp.array2d[float32],
        jacobian_row_scale: wp.array[float32],
    ):
        wid, lane = wp.tid()
        wid += world_start
        inverse = inverse_storage[wid]
        n = active_dim[wid]
        njc = problem_njc[wid]
        pvio = problem_vio[wid]
        bvio = bilateral_vio[wid]
        if n > 0:
            workspace = wp.array(ptr=workspace_pointer(), shape=(workspace_size,), dtype=float32)
            for col in range(lane, transpose_max_cols[wid], wp.block_dim()):
                workspace[col] = float32(0.0)
            _sync_threads()
            # Form J_u^T lambda_u without clearing the bilateral impulses or
            # materializing a global body vector between separate launches.
            for local in range(lane, transpose_num_nzb[wid], wp.block_dim()):
                index = transpose_nzb_start[wid] + local
                row = transpose_nzb_coords[index, 0]
                col = transpose_nzb_coords[index, 1]
                block = transpose_nzb_values[index]
                if transpose_column_major:
                    value = float32(0.0)
                    for component in range(6):
                        if row + component >= njc:
                            value += block[component] * solution_lambdas[transpose_row_start[wid] + row + component]
                    wp.atomic_add(workspace, col, value)
                elif row >= njc:
                    value = solution_lambdas[transpose_row_start[wid] + row]
                    for component in range(6):
                        wp.atomic_add(workspace, col + component, block[component] * value)
            _sync_threads()
            for row in range(lane, njc, wp.block_dim()):
                cached_row = bilateral_world_row_offsets[wid] + row
                value = float32(0.0)
                for entry in range(bilateral_row_starts[cached_row], bilateral_row_starts[cached_row + 1]):
                    index = bilateral_row_nzb_indices[entry]
                    col = bsm_nzb_coords[index, 1]
                    block = bsm_nzb_values[index]
                    contribution = float32(0.0)
                    for component in range(6):
                        contribution += block[component] * workspace[col + component]
                    value += contribution
                if has_coupled_rows:
                    # The couplings of joint rows only reach unilateral rows
                    value += coupled_rows_product(
                        pvio + row, pvio, coupled_row, coupled_coef, jacobian_row_scale, solution_lambdas
                    )
                value = -bilateral_P[bvio + row] * (value + problem_v_f[pvio + row])
                bilateral_rhs[bvio + row] = value
                workspace[body_capacity + row] = value
            _sync_threads()
            for row in range(lane, n, wp.block_dim()):
                value = float32(0.0)
                for col in range(n):
                    value += inverse[col * n + row] * workspace[body_capacity + col]
                bilateral_solution[bvio + row] = value
        for row in range(lane, njc, wp.block_dim()):
            solution_lambdas[pvio + row] = bilateral_P[bvio + row] * bilateral_solution[bvio + row]

    return sparse_bilateral_inverse


@wp.kernel(
    module="unique", module_options={"deterministic": wp.DeterministicMode.NOT_GUARANTEED}, enable_backward=False
)
def _build_sparse_bilateral_block(
    # Inputs:
    model_bodies_inv_m_i: wp.array[float32],
    data_bodies_inv_I_i: wp.array[mat33f],
    entry_starts: wp.array[int32],
    pair_wid: wp.array[int32],
    pair_row: wp.array[int32],
    pair_col: wp.array[int32],
    pair_bid: wp.array[int32],
    pair_i: wp.array[int32],
    pair_j: wp.array[int32],
    jacobian_cts_nzb_values: wp.array[vec6f],
    bilateral_ld: wp.array[int32],
    bilateral_vio: wp.array[int32],
    bilateral_P: wp.array[float32],
    # Output:
    bilateral_D_storage: wp.array2d[float32],
    inverse_permutation: wp.array[int32],
    use_permutation: bool,
):
    """Write one off-diagonal entry pair from its body contributions."""
    entry = wp.tid()
    first = entry_starts[entry]
    D_ij = float32(0.0)
    for pair_id in range(first, entry_starts[entry + 1]):
        block_i = jacobian_cts_nzb_values[pair_i[pair_id]]
        block_j = jacobian_cts_nzb_values[pair_j[pair_id]]
        Jv_i = vec3f(block_i[0], block_i[1], block_i[2])
        Jv_j = vec3f(block_j[0], block_j[1], block_j[2])
        Jw_i = vec3f(block_i[3], block_i[4], block_i[5])
        Jw_j = vec3f(block_j[3], block_j[4], block_j[5])
        bid_k = pair_bid[pair_id]
        D_ij += model_bodies_inv_m_i[bid_k] * wp.dot(Jv_i, Jv_j) + wp.dot(Jw_i, data_bodies_inv_I_i[bid_k] @ Jw_j)

    wid = pair_wid[first]
    bilateral_D = bilateral_D_storage[wid]
    row = pair_row[first]
    col = pair_col[first]
    bvio = bilateral_vio[wid]
    val = bilateral_P[bvio + row] * D_ij * bilateral_P[bvio + col]

    ld = bilateral_ld[wid]
    if use_permutation:
        # The permuted matrix feeds the factorization directly, which reads only its lower triangle.
        permuted_row = inverse_permutation[bvio + row]
        permuted_col = inverse_permutation[bvio + col]
        bilateral_D[ld * wp.max(permuted_row, permuted_col) + wp.min(permuted_row, permuted_col)] = val
    else:
        bilateral_D[ld * row + col] = val
        bilateral_D[ld * col + row] = val


@wp.kernel(
    module="unique", module_options={"deterministic": wp.DeterministicMode.NOT_GUARANTEED}, enable_backward=False
)
def _set_sparse_bilateral_diagonal(
    # Inputs:
    problem_njc: wp.array[int32],
    problem_vio: wp.array[int32],
    bilateral_ld: wp.array[int32],
    bilateral_vio: wp.array[int32],
    problem_diag: wp.array[float32],
    kinematic_cts_offset: wp.array[int32],
    redundant_shifts: wp.array2d[float32],
    # Outputs:
    bilateral_D_storage: wp.array2d[float32],
    bilateral_P: wp.array[float32],
    inverse_permutation: wp.array[int32],
    use_permutation: bool,
):
    wid, row = wp.tid()
    bilateral_D = bilateral_D_storage[wid]

    njc = problem_njc[wid]
    if njc == 0:
        if row == 0:
            bilateral_D[0] = float32(1.0)
            bilateral_P[bilateral_vio[wid]] = float32(1.0)
        return
    if row >= njc:
        return

    pvio = problem_vio[wid]
    bvio = bilateral_vio[wid]
    diag = wp.abs(problem_diag[pvio + row])
    p = wp.sqrt(1.0 / (diag + FLOAT32_EPS))
    bilateral_P[bvio + row] = p
    shift = bilateral_diagonal_shift(wid, row, kinematic_cts_offset, redundant_shifts)
    if use_permutation:
        row = inverse_permutation[bvio + row]
    diagonal_index = bilateral_ld[wid] * row + row
    bilateral_D[diagonal_index] = p * diag * p + shift


@wp.kernel
def _compute_scc_sparse_solution_vectors(
    # Inputs:
    problem_dim: wp.array[int32],
    problem_vio: wp.array[int32],
    problem_v_f: wp.array[float32],
    # Outputs:
    state_s: wp.array[float32],
    state_v_aug: wp.array[float32],
    solution_v_plus: wp.array[float32],
):
    wid, tid = wp.tid()

    ncts = problem_dim[wid]
    if tid >= ncts:
        return

    v_i = problem_vio[wid] + tid
    v_plus = state_v_aug[v_i] + problem_v_f[v_i]
    solution_v_plus[v_i] = v_plus
    state_v_aug[v_i] = v_plus
    state_s[v_i] = 0.0
