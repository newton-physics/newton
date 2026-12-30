# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import warp as wp
import warp.fem as fem
import warp.sparse as sp

# Contact iterations read their own updates, so Warp must not defer the writes.
wp.set_module_options({"enable_backward": False, "deterministic": wp.DeterministicMode.NOT_GUARANTEED})


@wp.struct
class EnvironmentGate:
    """Node ranges of independent environments, and which environments have stopped iterating.

    ``offsets`` delimits each environment's contiguous nodes and is empty for a shared solve.
    ``status`` is nonzero for environments that keep their current iterate, and empty when
    every environment iterates until the loop ends.
    """

    offsets: wp.array[int]
    status: wp.array[int]


@wp.func
def environment_index(gate: EnvironmentGate, node: int):
    """Environment owning ``node``; -1 for nodes past the last environment, in reserved capacity."""
    if gate.offsets.shape[0] == 0:
        return 0
    environment = wp.lower_bound(gate.offsets, node + 1) - 1
    if environment >= gate.offsets.shape[0] - 1:
        return -1
    return environment


@wp.func
def environment_stopped(gate: EnvironmentGate, node: int):
    """Whether the environment owning ``node`` keeps its current iterate."""
    if gate.status.shape[0] == 0 or gate.offsets.shape[0] == 0:
        return False
    environment = environment_index(gate, node)
    return environment >= 0 and gate.status[environment] != 0


@wp.kernel
def compute_collider_inv_mass(
    J_mat_offsets: wp.array[int],
    J_mat_columns: wp.array[int],
    J_mat_values: wp.array[wp.mat33],
    IJtm_mat_offsets: wp.array[int],
    IJtm_mat_columns: wp.array[int],
    IJtm_mat_values: wp.array[wp.mat33],
    collider_inv_mass: wp.array[float],
):
    i = wp.tid()

    block_beg = J_mat_offsets[i]
    block_end = J_mat_offsets[i + 1]

    w_mat = wp.mat33(0.0)

    for b in range(block_beg, block_end):
        col = J_mat_columns[b]
        transposed_block = sp.bsr_block_index(col, i, IJtm_mat_offsets, IJtm_mat_columns)
        if transposed_block == -1:
            continue

        # Mass-splitting: divide by number of nodes overlapping with this body
        multiplicity = float(IJtm_mat_offsets[col + 1] - IJtm_mat_offsets[col])

        w_mat += (J_mat_values[b] @ IJtm_mat_values[transposed_block]) * multiplicity

    _eigvecs, eigvals = wp.eig3(w_mat)
    collider_inv_mass[i] = wp.max(0.0, wp.max(eigvals))


@wp.func
def project_on_friction_cone(
    mu: float,
    nor: wp.vec3,
    r: wp.vec3,
):
    """Projects a stress vector ``r`` onto the Coulomb friction cone (non-orthogonally)."""

    r_n = wp.dot(r, nor)
    r_t = r - r_n * nor

    r_n = wp.max(0.0, r_n)
    mu_rn = mu * r_n

    r_t_n2 = wp.length_sq(r_t)
    if r_t_n2 > mu_rn * mu_rn:
        r_t *= mu_rn / wp.sqrt(r_t_n2)

    return r_n * nor + r_t


@wp.func
def solve_coulomb_isotropic(
    mu: float,
    nor: wp.vec3,
    u: wp.vec3,
):
    """Solves for the relative velocity in the Coulomb friction model,
    assuming an isotropic velocity-impulse relationship, u = r + b
    """

    u_n = wp.dot(u, nor)
    if u_n < 0.0:
        u -= u_n * nor
        tau = wp.length_sq(u)
        alpha = mu * u_n
        if tau <= alpha * alpha:
            u = wp.vec3(0.0)
        else:
            u *= 1.0 + mu * u_n / wp.sqrt(tau)

    return u


@wp.func
def filter_collider_impulse_warmstart(
    friction: float,
    nor: wp.vec3,
    adhesion: float,
    impulse: wp.vec3,
):
    """Filters the collider impulse to be within the friction cone"""

    if friction < 0.0:
        return wp.vec3(0.0)

    return project_on_friction_cone(friction, nor, impulse + adhesion * nor) - adhesion * nor


@wp.kernel
def apply_nodal_impulse_warmstart(
    collider_impulse: wp.array[wp.vec3],
    collider_friction: wp.array[float],
    collider_normals: wp.array[wp.vec3],
    collider_adhesion: wp.array[float],
    inv_mass: wp.array[float],
    velocities: wp.array[wp.vec3],
    delta_impulse: wp.array[wp.vec3],
):
    """
    Applies pre-computed impulses to particles and colliders.
    """
    i = wp.tid()

    # Empty nodes cannot exchange momentum with a collider, even with a cached impulse.
    if inv_mass[i] == 0.0:
        collider_impulse[i] = wp.vec3(0.0)
        delta_impulse[i] = wp.vec3(0.0)
        return

    impulse = filter_collider_impulse_warmstart(
        collider_friction[i], collider_normals[i], collider_adhesion[i], collider_impulse[i]
    )

    collider_impulse[i] = impulse
    delta_impulse[i] = impulse
    velocities[i] += inv_mass[i] * impulse


@wp.kernel
def solve_nodal_friction(
    gate: EnvironmentGate,
    inv_mass: wp.array[float],
    collider_friction: wp.array[float],
    collider_adhesion: wp.array[float],
    collider_normals: wp.array[wp.vec3],
    collider_inv_mass: wp.array[float],
    velocities: wp.array[wp.vec3],
    collider_velocities: wp.array[wp.vec3],
    impulse: wp.array[wp.vec3],
    delta_impulse: wp.array[wp.vec3],
):
    """
    Solves for frictional impulses at nodes interacting with colliders.

    For each node (i) potentially in contact:
    1. Skips if friction coefficient is negative (no friction).
    2. Calculates the relative velocity `u0` between the particle and collider,
       accounting for the existing impulse and adhesion.
    3. Computes the effective inverse mass `w` for the interaction.
    4. Calls `solve_coulomb_isotropic` to determine the change in relative
       velocity `u` due to friction.
    5. Calculates the change in impulse `delta_impulse` required to achieve this
       change in relative velocity.
    6. Updates the total impulse, particle velocity, and collider velocity.
    """
    i = wp.tid()

    if environment_stopped(gate, i) or inv_mass[i] == 0.0:
        delta_impulse[i] = wp.vec3(0.0)
        return

    friction_coeff = collider_friction[i]
    if friction_coeff < 0.0:
        return

    n = collider_normals[i]
    u0 = velocities[i] - collider_velocities[i]

    w = inv_mass[i] + collider_inv_mass[i]

    u = solve_coulomb_isotropic(friction_coeff, n, u0 - (impulse[i] + collider_adhesion[i] * n) * w)

    delta_u = u - u0
    delta_lambda = delta_u / w

    delta_impulse[i] = delta_lambda
    impulse[i] += delta_lambda
    velocities[i] += inv_mass[i] * delta_lambda


@wp.kernel
def apply_subgrid_impulse(
    tr_collider_mat_offsets: wp.array[int],
    tr_collider_mat_columns: wp.array[int],
    tr_collider_mat_values: wp.array[float],
    inv_mass: wp.array[float],
    impulses: wp.array[wp.vec3],
    velocities: wp.array[wp.vec3],
):
    """
    Applies pre-computed impulses to particles and colliders.
    """

    u_i = wp.tid()
    block_beg = tr_collider_mat_offsets[u_i]
    block_end = tr_collider_mat_offsets[u_i + 1]
    if block_beg == block_end:
        return

    delta_f = wp.vec3(0.0)
    for b in range(block_beg, block_end):
        delta_f += tr_collider_mat_values[b] * impulses[tr_collider_mat_columns[b]]

    velocities[u_i] += inv_mass[u_i] * delta_f


@wp.kernel
def apply_subgrid_impulse_warmstart(
    collider_friction: wp.array[float],
    collider_normals: wp.array[wp.vec3],
    collider_adhesion: wp.array[float],
    collider_impulse: wp.array[wp.vec3],
    delta_impulse: wp.array[wp.vec3],
):
    i = wp.tid()

    impulse = filter_collider_impulse_warmstart(
        collider_friction[i], collider_normals[i], collider_adhesion[i], collider_impulse[i]
    )

    collider_impulse[i] = impulse
    delta_impulse[i] = impulse


@wp.kernel
def compute_collider_node_multiplicity(
    offsets: wp.array[int],
    columns: wp.array[int],
    values: wp.array[float],
    row_colors: wp.array[int],
    node_multiplicity: wp.array2d[float],
):
    """Sum absolute contact weights per velocity node, optionally within each strain color."""
    node = wp.tid()
    if not row_colors:
        total = float(0.0)
        for k in range(offsets[node], offsets[node + 1]):
            total += wp.abs(values[k])
        node_multiplicity[0, node] = total
        return

    # Each thread owns a transpose row. Disabled contacts sort after the last color.
    for color in range(node_multiplicity.shape[0]):
        node_multiplicity[color, node] = 0.0
    for k in range(offsets[node], offsets[node + 1]):
        color = row_colors[columns[k]]
        if color < node_multiplicity.shape[0]:
            node_multiplicity[color, node] = node_multiplicity[color, node] + wp.abs(values[k])


@wp.kernel
def compute_collider_delassus_diagonal(
    collider_mat_offsets: wp.array[int],
    collider_mat_columns: wp.array[int],
    collider_mat_values: wp.array[float],
    collider_inv_mass: wp.array[float],
    row_colors: wp.array[int],
    node_multiplicity: wp.array2d[float],
    inv_volume: wp.array[float],
    delassus_diagonal: wp.array[float],
):
    """Mass-split Delassus diagonal of each contact row.

    Each row receives the share ``|w| / s`` of a node's mass, with ``w`` its
    interpolation weight and ``s`` the node multiplicity, the sum of the
    absolute weights of the rows solved in parallel at the node. By the
    Cauchy-Schwarz inequality, the diagonal with entries ``sum |w| s / m``
    majorizes the grid contribution to the Delassus operator. The full
    diagonal also includes the effective inverse mass of the collider.
    """
    i = wp.tid()

    block_beg = collider_mat_offsets[i]
    block_end = collider_mat_offsets[i + 1]

    color = int(0)
    if row_colors:
        color = row_colors[i]
        if color >= node_multiplicity.shape[0]:
            delassus_diagonal[i] = 0.0
            return
    w = collider_inv_mass[i]

    for b in range(block_beg, block_end):
        u_i = collider_mat_columns[b]
        weight = wp.abs(collider_mat_values[b])
        w += weight * inv_volume[u_i] * node_multiplicity[color, u_i]

    delassus_diagonal[i] = w


@wp.kernel
def solve_subgrid_friction(
    gate: EnvironmentGate,
    velocity: wp.array[wp.vec3],
    collider_mat_offsets: wp.array[int],
    collider_mat_columns: wp.array[int],
    collider_mat_values: wp.array[float],
    collider_friction: wp.array[float],
    collider_adhesion: wp.array[float],
    collider_normals: wp.array[wp.vec3],
    collider_delassus_diagonal: wp.array[float],
    collider_velocities: wp.array[wp.vec3],
    impulse: wp.array[wp.vec3],
    delta_impulse: wp.array[wp.vec3],
):
    i = wp.tid()

    if environment_stopped(gate, i):
        delta_impulse[i] = wp.vec3(0.0)
        return

    w = collider_delassus_diagonal[i]
    friction_coeff = collider_friction[i]
    if w <= 0.0 or friction_coeff < 0.0:
        return

    beg = collider_mat_offsets[i]
    end = collider_mat_offsets[i + 1]

    u0 = -collider_velocities[i]
    for b in range(beg, end):
        u_i = collider_mat_columns[b]
        u0 += collider_mat_values[b] * velocity[u_i]

    n = collider_normals[i]

    u = solve_coulomb_isotropic(friction_coeff, n, u0 - (impulse[i] + collider_adhesion[i] * n) * w)

    delta_u = u - u0
    delta_lambda = delta_u / w

    impulse[i] += delta_lambda
    delta_impulse[i] = delta_lambda


@wp.kernel
def compute_collider_unsplit_diagonal(
    offsets: wp.array[int],
    columns: wp.array[int],
    values: wp.array[float],
    inv_volume: wp.array[float],
    collider_inv_mass: wp.array[float],
    diagonal: wp.array[float],
):
    i = wp.tid()
    # Grid nodes use GS; rigid-body feedback remains mass-split between sweeps.
    w = collider_inv_mass[i]
    for b in range(offsets[i], offsets[i + 1]):
        w += values[b] * values[b] * inv_volume[columns[b]]
    diagonal[i] = w


@wp.struct
class ColoredContacts:
    """Particle contact rows grouped by strain cell (PIC) or strain color (wider stencils)."""

    group_offsets: wp.array[int]
    group_rows: wp.array[int]
    offsets: wp.array[int]
    columns: wp.array[int]
    values: wp.array[float]
    friction: wp.array[float]
    adhesion: wp.array[float]
    normal: wp.array[wp.vec3]
    diagonal: wp.array[float]
    boundary_velocity: wp.array[wp.vec3]
    impulse: wp.array[wp.vec3]
    delta_impulse: wp.array[wp.vec3]


@wp.func
def _solve_cell_contacts_gs_generic(
    cell: int,
    contacts: ColoredContacts,
    inv_volume: wp.array[float],
    velocity: wp.array[wp.vec3],
):
    # Same-cell contacts overlap, so update them sequentially with the true diagonal.
    for entry in range(contacts.group_offsets[cell], contacts.group_offsets[cell + 1]):
        i = contacts.group_rows[entry]
        w = contacts.diagonal[i]
        if w > 0.0 and contacts.friction[i] >= 0.0:
            u0 = -contacts.boundary_velocity[i]
            for b in range(contacts.offsets[i], contacts.offsets[i + 1]):
                u0 += contacts.values[b] * velocity[contacts.columns[b]]
            n = contacts.normal[i]
            u = solve_coulomb_isotropic(
                contacts.friction[i], n, u0 - (contacts.impulse[i] + contacts.adhesion[i] * n) * w
            )
            delta = (u - u0) / w
            contacts.impulse[i] += delta
            contacts.delta_impulse[i] = delta
            for b in range(contacts.offsets[i], contacts.offsets[i + 1]):
                node = contacts.columns[b]
                velocity[node] += inv_volume[node] * contacts.values[b] * delta


_ContactScalar8 = wp.types.vector(length=8, dtype=float)
_ContactIndex8 = wp.types.vector(length=8, dtype=int)


@wp.kernel
def cache_contact_row_offsets(
    cell_offsets: wp.array[int],
    cell_rows: wp.array[int],
    offsets: wp.array[int],
):
    """Reuse the second half of the radix-sort buffer to index full Q1 contact rows."""
    cell = wp.tid()
    beg = cell_offsets[cell]
    end = cell_offsets[cell + 1]
    scratch = cell_rows.shape[0] // 2
    for entry in range(beg, end):
        row = cell_rows[entry]
        start = offsets[row]
        if offsets[row + 1] - start != 8:
            # Partial rows require the generic path for the entire cell.
            cell_rows[scratch + beg] = -1
            return
        cell_rows[scratch + entry] = start


@wp.struct
class _PicContactRow:
    index: int
    weights: _ContactScalar8
    diagonal: float
    friction: float
    normal: wp.vec3
    boundary_velocity: wp.vec3
    impulse: wp.vec3
    adhesion: float


@wp.func
def _load_pic_row(contacts: ColoredContacts, entry: int):
    row = _PicContactRow()
    i = contacts.group_rows[entry]
    start = contacts.group_rows[contacts.group_rows.shape[0] // 2 + entry]
    row.index = i
    row.diagonal = contacts.diagonal[i]
    row.friction = contacts.friction[i]
    row.normal = contacts.normal[i]
    row.boundary_velocity = contacts.boundary_velocity[i]
    row.impulse = contacts.impulse[i]
    row.adhesion = contacts.adhesion[i]
    weights = _ContactScalar8()
    for k in range(8):
        weights[k] = contacts.values[start + k]
    row.weights = weights
    return row


@wp.func
def _apply_pic_row(
    contacts: ColoredContacts,
    row: _PicContactRow,
    mass: _ContactScalar8,
    vx: _ContactScalar8,
    vy: _ContactScalar8,
    vz: _ContactScalar8,
):
    w = row.diagonal
    if w > 0.0 and row.friction >= 0.0:
        weights = row.weights
        u0 = wp.vec3(wp.dot(weights, vx), wp.dot(weights, vy), wp.dot(weights, vz)) - row.boundary_velocity
        u = solve_coulomb_isotropic(row.friction, row.normal, u0 - (row.impulse + row.adhesion * row.normal) * w)
        delta = (u - u0) / w
        contacts.impulse[row.index] = row.impulse + delta
        contacts.delta_impulse[row.index] = delta
        mw = wp.cw_mul(mass, weights)
        vx += mw * delta[0]
        vy += mw * delta[1]
        vz += mw * delta[2]
    return vx, vy, vz


@wp.func
def solve_cell_contacts_gs(
    cell: int,
    contacts: ColoredContacts,
    inv_volume: wp.array[float],
    velocity: wp.array[wp.vec3],
):
    beg = contacts.group_offsets[cell]
    end = contacts.group_offsets[cell + 1]
    if beg == end:
        return

    scratch = contacts.group_rows.shape[0] // 2
    first = contacts.group_rows[scratch + beg]
    if first < 0:
        _solve_cell_contacts_gs_generic(cell, contacts, inv_volume, velocity)
        return

    # Full eight-node rows in one cell share its sorted velocity nodes.
    # Cache them across the sequential local contacts, scattering only once.
    nodes = _ContactIndex8()
    mass = _ContactScalar8()
    vx = _ContactScalar8()
    vy = _ContactScalar8()
    vz = _ContactScalar8()
    for k in range(8):
        node = contacts.columns[first + k]
        nodes[k] = node
        mass[k] = inv_volume[node]
        v = velocity[node]
        vx[k] = v[0]
        vy[k] = v[1]
        vz[k] = v[2]

    # Load independent row data together, then propagate each correction to the next row.
    # A short final group repeats the last valid load and skips its extra solves.
    for entry in range(beg, end, 4):
        row0 = _load_pic_row(contacts, entry)
        row1 = _load_pic_row(contacts, wp.min(entry + 1, end - 1))
        row2 = _load_pic_row(contacts, wp.min(entry + 2, end - 1))
        row3 = _load_pic_row(contacts, wp.min(entry + 3, end - 1))
        vx, vy, vz = _apply_pic_row(contacts, row0, mass, vx, vy, vz)
        if entry + 1 < end:
            vx, vy, vz = _apply_pic_row(contacts, row1, mass, vx, vy, vz)
        if entry + 2 < end:
            vx, vy, vz = _apply_pic_row(contacts, row2, mass, vx, vy, vz)
        if entry + 3 < end:
            vx, vy, vz = _apply_pic_row(contacts, row3, mass, vx, vy, vz)

    for k in range(8):
        velocity[nodes[k]] = wp.vec3(vx[k], vy[k], vz[k])


def make_solve_colored_cell_contacts(nodes_per_cell: int):
    """Solve one strain cell's contact rows, caching eight-node cells in registers."""
    solve_cell = solve_cell_contacts_gs if nodes_per_cell == 8 else _solve_cell_contacts_gs_generic

    @fem.cache.dynamic_func(suffix=nodes_per_cell)
    def solve_colored_cell_contacts(
        cell: int,
        contacts: ColoredContacts,
        inv_volume: wp.array[float],
        velocity: wp.array[wp.vec3],
    ):
        wp.static(solve_cell)(cell, contacts, inv_volume, velocity)

    return solve_colored_cell_contacts


@wp.func_native("""
#if defined(__CUDA_ARCH__)
#pragma unroll
for (int offset = 16; offset > 0; offset >>= 1)
    value += __shfl_down_sync(0xffffffffu, value, offset);
#endif
return value;
""")
def _contact_warp_sum(value: float) -> float: ...


@wp.kernel
def gather_colored_contacts(
    color: int,
    stride: int,
    lanes: int,
    gate: EnvironmentGate,
    contacts: ColoredContacts,
    velocity: wp.array[wp.vec3],
):
    """Solve a color against frozen velocities with one CUDA warp or one CPU thread per row."""
    row, lane = wp.tid()
    for entry in range(contacts.group_offsets[color] + row, contacts.group_offsets[color + 1], stride):
        i = contacts.group_rows[entry]
        w = contacts.diagonal[i]
        delta = wp.vec3(0.0)
        if w > 0.0 and not environment_stopped(gate, i):
            v = wp.vec3(0.0)
            for k in range(contacts.offsets[i] + lane, contacts.offsets[i + 1], lanes):
                v += contacts.values[k] * velocity[contacts.columns[k]]
            # Even lanes beyond the end of a short stencil participate in the reduction.
            u0 = wp.vec3(_contact_warp_sum(v[0]), _contact_warp_sum(v[1]), _contact_warp_sum(v[2]))
            if lane == 0:
                u0 -= contacts.boundary_velocity[i]
                n = contacts.normal[i]
                u = solve_coulomb_isotropic(
                    contacts.friction[i], n, u0 - (contacts.impulse[i] + contacts.adhesion[i] * n) * w
                )
                delta = (u - u0) / w
                contacts.impulse[i] += delta
        if lane == 0:
            contacts.delta_impulse[i] = delta


@wp.kernel
def scatter_colored_contacts(
    color: int,
    stride: int,
    lanes: int,
    contacts: ColoredContacts,
    inv_volume: wp.array[float],
    velocity: wp.array[wp.vec3],
):
    """Commit a complete color before the next strain solve reads its shared nodes."""
    row, lane = wp.tid()
    for entry in range(contacts.group_offsets[color] + row, contacts.group_offsets[color + 1], stride):
        i = contacts.group_rows[entry]
        delta = contacts.delta_impulse[i]
        for k in range(contacts.offsets[i] + lane, contacts.offsets[i + 1], lanes):
            node = contacts.columns[k]
            wp.atomic_add(velocity, node, inv_volume[node] * contacts.values[k] * delta)
