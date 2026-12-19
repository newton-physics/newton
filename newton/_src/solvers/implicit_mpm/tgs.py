# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Inertia-scaled Gauss-Seidel sweeps and shared initialization for temporal Gauss-Seidel.

With k sweeps left, move the current grid velocity a fraction 1/k toward
the ballistic velocity plus the velocity induced by the current reactions.
Only the material inverse mass follows the schedule. Rigid contacts use
the backward Euler response to the estimated full-step impulse.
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
    increment: wp.array[wp.vec3],
):
    i = wp.tid()
    f = wp.vec3(0.0)
    for k in range(bt[i], bt[i + 1]):
        f += _symmetric_part_transposed_op(bv[k], stress[bc[k]])
    for k in range(gt[i], gt[i + 1]):
        f += gv[k] * q[gc[k]]
    v = velocity[i]
    if increment:
        v += increment[i]
    velocity[i] = v + inv[i] * f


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
    rigid_inv_mass: wp.array[float],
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
        contact[i] = a * full_contact[i] + (1.0 - a) * rigid_inv_mass[i]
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
def _predict_rigid_impulse(
    remaining: wp.array[int],
    accepted: wp.array[wp.vec3],
    trial: wp.array[wp.vec3],
    full_diagonal: wp.array[float],
    rigid_inv_mass: wp.array[float],
    impulse: wp.array[wp.vec3],
    diagonal: wp.array[float],
):
    i = wp.tid()
    # The trial impulse represents each of the k uncommitted intervals.
    # Its rigid derivative is k times the physical inverse mass.
    k = float(remaining[0])
    impulse[i] = accepted[i] + k * trial[i]
    diagonal[i] = full_diagonal[i] + (k - 1.0) * rigid_inv_mass[i]


def prepare_rigid_response(contact, remaining=None, accepted=None):
    """Evaluate the end-of-step rigid velocity from the free boundary each time."""
    c = contact.collision
    if c.rigidity_operator is None:
        return None
    boundary = wp.clone(c.collider_velocities)
    if accepted is not None:
        diagonal = contact.collider_delassus_diagonal
        full_diagonal = wp.clone(diagonal)
        predicted = wp.empty_like(c.collider_impulse)
        predict_impulse = wp.launch(
            _predict_rigid_impulse,
            len(predicted),
            inputs=[remaining, accepted, c.collider_impulse, full_diagonal, contact.collider_inv_mass],
            outputs=[predicted, diagonal],
            record_cmd=True,
        )

    def update(final=False):
        impulse = c.collider_impulse
        if accepted is not None and not final:
            predict_impulse.launch()
            impulse = predicted
        wp.copy(c.collider_velocities, boundary)
        contact.apply_rigidity_operator(impulse)

    return update


def prepare_predictor(op, contact, increment):
    """Gather the current stress and contact reactions onto the grid."""
    r, c, m = op.rheology, contact.collision, op.momentum
    op.require_strain_mat_transpose()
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
    return wp.launch(predict, len(m.velocity), inputs=[*rows, m.inv_volume, m.velocity, increment], record_cmd=True)


def prepare_sweeps(op, contact, gs, free, full_im, remaining, predictor):
    """Prepare a virtual strain/contact sweep and the final full-step rigid velocity update."""
    m, r = op.momentum, op.rheology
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
    rigid = prepare_rigid_response(contact)

    def sweep():
        wp.launch(
            prepare_sweep,
            max(len(v), len(h), len(d)),
            inputs=[remaining, free, v, full_im, im, full_d, d, compliance, full_h, contact.collider_inv_mass, h],
        )
        predictor.launch()
        gs.solve()
        if rigid:
            rigid()
        contact.solve_material()

    def finish():
        if rigid:
            rigid(final=True)

    return sweep, finish
