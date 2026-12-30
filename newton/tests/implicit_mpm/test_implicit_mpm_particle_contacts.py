# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import unittest

import numpy as np
import warp as wp

from newton._src.solvers.implicit_mpm import contact_solver_kernels as contact
from newton.tests.unittest_utils import add_function_test, get_test_devices


def test_weighted_contact_diagonal(test, device):
    """Check uneven shares, signed weights, an unused node and an empty contact row."""
    weights = np.array([[0.75, 0.25, 0.0], [1.125, -0.125, 0.0], [0.5, 0.5, 0.0], [0.0, 0.0, 0.0]])
    inverse = np.array([2.0, 4.0, 0.0])
    rigid = np.array([0.0, 0.5, 0.0, 0.0])
    with wp.ScopedDevice(device):
        diagonal = wp.empty(len(weights), dtype=float)
        for groups in (None, np.array([2, 2, 6, 8])):
            # The first two rows split both nodes. The third uses those nodes in a different color.
            colors = None if groups is None else wp.array(groups, dtype=int)
            sums = wp.empty((1 if groups is None else 8, len(inverse)), dtype=float)
            wp.launch(
                contact.compute_collider_node_multiplicity,
                dim=len(inverse),
                inputs=[
                    wp.array([0, 3, 6, 6], dtype=int),
                    wp.array([0, 1, 2, 0, 1, 2], dtype=int),
                    wp.array(weights.T[weights.T != 0], dtype=float),
                    colors,
                ],
                outputs=[sums],
            )
            wp.launch(
                contact.compute_collider_delassus_diagonal,
                dim=len(weights),
                inputs=[
                    wp.array([0, 2, 4, 6, 6], dtype=int),
                    wp.array([0, 1, 0, 1, 0, 1], dtype=int),
                    wp.array(weights[weights != 0], dtype=float),
                    wp.array(rigid, dtype=float),
                    colors,
                    sums,
                    wp.array(inverse, dtype=float),
                ],
                outputs=[diagonal],
            )
            ids = np.zeros(len(weights), dtype=int) if groups is None else groups
            expected = rigid.copy()
            for group in np.unique(ids):
                w = weights[ids == group]
                expected[ids == group] += abs(w) @ (inverse * abs(w).sum(axis=0))
                delassus = (w * inverse) @ w.T + np.diag(rigid[ids == group])
                bound = np.diag(expected[ids == group]) - delassus
                test.assertGreaterEqual(np.linalg.eigvalsh(bound).min(), -1.0e-12)
            np.testing.assert_array_equal(diagonal.numpy(), expected)


def test_parallel_contact_colors(test, device):
    """Freeze velocities within a color, advance between colors and skip stopped worlds."""
    with wp.ScopedDevice(device):
        # Rows 0 and 2 share the same two nodes. Their combined update stops both nodes.
        # Row 1 visits the same nodes in a later color and should see zero velocity.
        packed = contact.ColoredContacts()
        packed.group_offsets = wp.array([0, 3, 3, 4], dtype=int)
        packed.group_rows = wp.array([2, 0, 3, 1], dtype=int)
        packed.offsets = wp.array([0, 2, 4, 6, 7], dtype=int)
        packed.columns = wp.array([0, 1, 0, 1, 0, 1, 2], dtype=int)
        packed.values = wp.array([0.75, 0.25, 0.5, 0.5, 0.25, 0.75, 1.0], dtype=float)
        packed.diagonal = wp.array([1.0, 0.5, 1.0, 1.0], dtype=float)
        packed.friction = wp.zeros(4, dtype=float)
        packed.adhesion = wp.zeros(4, dtype=float)
        packed.normal = wp.full(4, wp.vec3(0.0, 0.0, 1.0), dtype=wp.vec3)
        packed.boundary_velocity = wp.zeros(4, dtype=wp.vec3)
        packed.impulse = wp.zeros(4, dtype=wp.vec3)
        packed.delta_impulse = wp.full(4, wp.vec3(1.0), dtype=wp.vec3)
        gate = contact.EnvironmentGate()
        gate.offsets = wp.array([0, 3, 4], dtype=int)
        gate.status = wp.array([0, 1], dtype=int)
        velocity = wp.full(3, wp.vec3(0.0, 0.0, -1.0), dtype=wp.vec3)
        inv_mass = wp.ones(3, dtype=float)
        lanes = 32 if device.is_cuda else 1
        for color in range(3):
            # One warp must loop over multiple rows, including a stopped row with stale feedback.
            wp.launch(contact.gather_colored_contacts, dim=(1, lanes), inputs=[color, 1, lanes, gate, packed, velocity])
            wp.launch(
                contact.scatter_colored_contacts, dim=(1, lanes), inputs=[color, 1, lanes, packed, inv_mass, velocity]
            )
        np.testing.assert_array_equal(packed.impulse.numpy()[:, 2], [1.0, 0.0, 1.0, 0.0])
        np.testing.assert_array_equal(packed.delta_impulse.numpy(), packed.impulse.numpy())
        np.testing.assert_array_equal(velocity.numpy()[:, 2], [0.0, 0.0, -1.0])


_solve_full_cell = contact.make_solve_colored_cell_contacts(8)
_solve_generic_cell = contact.make_solve_colored_cell_contacts(0)


@wp.kernel
def _solve_contact_cells(
    packed: contact.ColoredContacts,
    inv_mass: wp.array[float],
    velocity: wp.array[wp.vec3],
    full: bool,
):
    cell = wp.tid()
    if full:
        _solve_full_cell(cell, packed, inv_mass, velocity)
    else:
        _solve_generic_cell(cell, packed, inv_mass, velocity)


def test_colored_contact_row_groups(test, device):
    """Match immediate GS updates for uneven cells, short final groups and a partial stencil."""
    sizes = [0, 1, 2, 3, 4, 5, 6, 7, 28, 3]
    count = sum(sizes)
    rng = np.random.default_rng(42)
    cells = np.repeat(np.arange(len(sizes)), sizes)
    # Reverse the contact indices so the entry position cannot stand in for the row ID.
    columns = 8 * cells[::-1, None] + np.arange(8)
    weights = rng.uniform(0.1, 1.0, size=(count, 8))
    weights[1, 4:] = 0.0
    weights /= weights.sum(axis=1, keepdims=True)
    mask = weights > 0.0
    with wp.ScopedDevice(device):
        packed = contact.ColoredContacts()
        packed.group_offsets = wp.array(np.cumsum([0, *sizes]), dtype=int)
        packed.group_rows = wp.array(np.concatenate((np.arange(count)[::-1], np.zeros(count, dtype=int))), dtype=int)
        packed.offsets = wp.array(np.cumsum([0, *mask.sum(axis=1)]), dtype=int)
        packed.columns = wp.array(columns[mask], dtype=int)
        packed.values = wp.array(weights[mask], dtype=float)
        packed.friction = wp.full(count, 0.4, dtype=float)
        packed.normal = wp.full(count, wp.vec3(0.0, 0.0, 1.0), dtype=wp.vec3)
        packed.adhesion = wp.zeros(count, dtype=float)
        packed.boundary_velocity = wp.zeros(count, dtype=wp.vec3)
        packed.diagonal = wp.array(np.sum(weights**2, axis=1), dtype=float)
        packed.impulse = wp.zeros(count, dtype=wp.vec3)
        packed.delta_impulse = wp.zeros_like(packed.impulse)
        inv_mass = wp.ones(8 * len(sizes), dtype=float)
        wp.launch(
            contact.cache_contact_row_offsets,
            dim=len(sizes),
            inputs=[packed.group_offsets, packed.group_rows, packed.offsets],
        )
        results = []
        for full in (False, True):
            velocity = wp.full(inv_mass.size, wp.vec3(0.2, 0.1, -1.0), dtype=wp.vec3)
            packed.impulse.zero_()
            packed.delta_impulse.zero_()
            wp.launch(_solve_contact_cells, dim=len(sizes), inputs=[packed, inv_mass, velocity, full])
            results.append([a.numpy().copy() for a in (velocity, packed.impulse, packed.delta_impulse)])
        test.assertGreater(np.linalg.norm(results[0][1]), 0.0)
        for expected, actual in zip(*results, strict=True):
            np.testing.assert_allclose(actual, expected, atol=2.0e-6)


class TestImplicitMPMParticleContacts(unittest.TestCase):
    pass


for func in (
    test_weighted_contact_diagonal,
    test_colored_contact_row_groups,
    test_parallel_contact_colors,
):
    add_function_test(TestImplicitMPMParticleContacts, func.__name__, func, devices=get_test_devices(mode="basic"))


if __name__ == "__main__":
    unittest.main()
