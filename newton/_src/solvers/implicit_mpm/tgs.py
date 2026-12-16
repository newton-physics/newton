# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Virtual temporal Gauss-Seidel sweeps within one backward Euler solve.

With k sweeps left, move the current grid velocity a fraction 1/k toward
the ballistic velocity plus the velocity induced by the current reactions.
Use that same fraction of the inverse mass for strain and contact updates.
The last sweep uses the full inverse mass, so the final reactions and
velocity satisfy the physical momentum equation even at a fixed budget.
The grid, contact geometry and material state stay fixed across sweeps.
"""

import warp as wp
import warp.sparse as sp

from .rheology_solver_kernels import _symmetric_part_transposed_op, mat66, vec6

wp.set_module_options({"enable_backward": False})


@wp.kernel
def seed(im: wp.array[float], momentum: wp.array[wp.vec3], v: wp.array[wp.vec3]):
    i = wp.tid()
    if im[i] > 0.0:
        v[i] = im[i] * momentum[i]


@wp.kernel
def predict(
    bt: wp.array[int],
    bc: wp.array[int],
    bv: wp.array[wp.vec3],
    stress: wp.array[vec6],
    gt: wp.array[int],
    gc: wp.array[int],
    gv: wp.array[float],
    q: wp.array[wp.vec3],
    inv: wp.array[float],
    velocity: wp.array[wp.vec3],
):
    i = wp.tid()
    f = wp.vec3(0.0)
    for k in range(bt[i], bt[i + 1]):
        f += _symmetric_part_transposed_op(bv[k], stress[bc[k]])
    for k in range(gt[i], gt[i + 1]):
        f += gv[k] * q[gc[k]]
    velocity[i] = velocity[i] + inv[i] * f


@wp.kernel
def next_stage(remaining: wp.array[int]):
    remaining[0] = remaining[0] - 1


@wp.kernel
def _compliance_diagonal(
    offsets: wp.array[int],
    columns: wp.array[int],
    counts: wp.array[int],
    values: wp.array[mat66],
    diagonal: wp.array[wp.vec2],
):
    # A P1d row can start with a block coupling two different strain nodes.
    i = wp.tid()
    k = sp.bsr_block_index(i, i, offsets, columns, counts)
    c = wp.vec2(0.0)
    if k >= 0:
        c = wp.vec2(values[k][0, 0], values[k][1, 1])
    diagonal[i] = c


@wp.kernel
def prepare_sweep(
    remaining: wp.array[int],
    free: wp.array[wp.vec3],
    v: wp.array[wp.vec3],
    im: wp.array[float],
    virtual_im: wp.array[float],
    full_d: wp.array[vec6],
    d: wp.array[vec6],
    compliance: wp.array[wp.vec2],
    full_contact: wp.array[float],
    contact: wp.array[float],
):
    i = wp.tid()
    # Distribute the outstanding momentum defect over the remaining sweeps.
    # The last sweep uses exactly the full physical momentum equation.
    a = 1.0 / float(remaining[0])
    if i < v.shape[0]:
        virtual_im[i] = a * im[i]
        if remaining[0] == 1:
            v[i] = free[i]
        else:
            v[i] = v[i] + a * (free[i] - v[i])
    if i < contact.shape[0]:
        contact[i] = a * full_contact[i]
    if i < d.shape[0]:
        # Only the inertial term scales with a. Isotropic compliance is
        # scalar on pressure and deviatoric modes in the full GS eigenbasis.
        row = a * full_d[i]
        if compliance:
            c = vec6(compliance[i][1])
            c[0] = compliance[i][0]
            row += (1.0 - a) * c
        d[i] = row


@wp.kernel
def _blend_impulses(
    remaining: wp.array[int],
    previous: wp.array[wp.vec3],
    impulse: wp.array[wp.vec3],
    result: wp.array[wp.vec3],
):
    i = wp.tid()
    if remaining[0] == 1:
        result[i] = impulse[i]
    else:
        result[i] = previous[i] + (impulse[i] - previous[i]) / float(remaining[0])


def prepare_sweeps(op, contact, gs, free, full_im, remaining):
    """Prepare a virtual strain/contact sweep and the final full-step rigid velocity update."""
    m, r, c = op.momentum, op.rheology, contact.collision
    mat = r.compliance_mat
    im, v = m.inv_volume, m.velocity
    d = op.delassus_diagonal
    h = contact.collider_delassus_diagonal
    full_d, full_h = wp.clone(d), wp.clone(h)
    compliance = None
    if mat.values.size:
        compliance = wp.empty(len(d), dtype=wp.vec2, device=d.device)
        wp.launch(
            _compliance_diagonal,
            dim=len(d),
            inputs=[mat.offsets, mat.columns, mat.row_counts, mat.values],
            outputs=[compliance],
        )
    bt, gt = r.transposed_strain_mat, c.transposed_collider_mat
    rows = [
        bt.offsets,
        bt.columns,
        bt.values.view(wp.vec3),
        r.stress,
        gt.offsets,
        gt.columns,
        gt.values,
        c.collider_impulse,
    ]
    rigid = c.rigidity_operator is not None
    if rigid:
        boundary = wp.clone(c.collider_velocities)
        virtual_impulse = wp.zeros_like(c.collider_impulse)

    def set_rigid_velocity(impulse):
        # The free boundary includes prescribed motion and gap allowances.
        wp.copy(c.collider_velocities, boundary)
        contact.apply_rigidity_operator(impulse)

    def sweep():
        wp.launch(
            prepare_sweep,
            max(len(v), len(h), len(d)),
            inputs=[remaining, free, v, full_im, im, full_d, d, compliance, full_h, h],
        )
        wp.launch(predict, len(v), inputs=[*rows, im, v])
        gs.solve()
        if rigid:
            # Linearity lets us blend in impulse space. Before projection the
            # rigid response uses (1-a) s + a r, where s is the last virtual
            # impulse. The material response already uses the same a.
            wp.launch(
                _blend_impulses, len(h), inputs=[remaining, virtual_impulse, c.collider_impulse, contact.delta_impulse]
            )
            set_rigid_velocity(contact.delta_impulse)
        contact.solve_material()
        if rigid:
            # Adding a times the impulse change gives (1-a) s + a r_new.
            # Defer the rigid matvec until the next contact solve. Only the
            # physical r_new is warm-started and exported.
            wp.launch(_blend_impulses, len(h), inputs=[remaining, virtual_impulse, c.collider_impulse, virtual_impulse])

    def finish():
        if rigid:
            set_rigid_velocity(c.collider_impulse)

    return sweep, finish
