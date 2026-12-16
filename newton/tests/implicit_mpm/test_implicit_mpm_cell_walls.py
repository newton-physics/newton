# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import unittest
from unittest.mock import patch

import numpy as np
import warp as wp

from newton._src.solvers.implicit_mpm.cell_walls import CellWallSolver
from newton.solvers import SolverImplicitMPM
from newton.tests.test_implicit_mpm import _make_mpm_config, _make_mpm_particle_builder
from newton.tests.unittest_utils import add_function_test, get_cuda_test_devices


def _floor_case(device, max_cells=-1, corner=False):
    builder = _make_mpm_particle_builder(dimensions=(1, 1, 1) if corner else (4, 4, 4))
    builder.add_shape_box(
        body=-1, xform=wp.transform(wp.vec3(0.0, -0.0885, 0.0), wp.quat_identity()), hx=1.0, hy=0.1, hz=1.0
    )
    if corner:
        builder.add_shape_box(
            body=-1, xform=wp.transform(wp.vec3(-0.101, 0.0, 0.0), wp.quat_identity()), hx=0.1, hy=1.0, hz=1.0
        )
    model = builder.finalize(device=device)
    config = _make_mpm_config(grid_type="sparse", integration_scheme="cell", solver="gs")
    config.strain_basis = "P0"
    config.collider_basis = "pic8"
    config.gs_colored_contacts = False
    config.max_iterations = 50
    config.warmstart_mode = "auto"
    if max_cells > 0:
        config.max_active_cell_count = max_cells
    state = model.state()
    positions = state.particle_q.numpy()
    positions[:, 1] += 0.0125
    state.particle_q.assign(positions)
    return CellWallSolver(model, config), state, model.state()


def test_wall_reaction(test, device):
    """Check the volume jumps for a block offset by h/8, 1 mm above the floor."""
    solver, state, out = _floor_case(device)
    solve = SolverImplicitMPM._solve_rheology
    with patch.object(SolverImplicitMPM, "_solve_rheology", autospec=True, side_effect=solve) as wrapped:
        solver.step(state, out, None, None, 0.005)
    scratch = wrapped.call_args.args[1]
    impulses, positions, ids = solver.collect_collider_impulses(out)
    active = ids.numpy() >= 0
    wall = active & (np.abs(positions.numpy()[:, 1] - 0.0115) < 1.0e-6)
    test.assertEqual(np.count_nonzero(wall), 9)
    test.assertGreater(np.count_nonzero(active & ~wall), 0)
    test.assertLess(impulses.numpy()[wall, 1].sum(), 0.0)
    test.assertTrue(np.isfinite(out.particle_qd.numpy()).all())

    # The central ray sees the column volumes (0, 3/8, 1) times h^3.
    # Split each jump equally among the four vertices of its face.
    center = np.linalg.norm(positions.numpy() - [0.1, 0.0115, 0.1], axis=1) < 1.0e-6
    (row,) = np.flatnonzero(wall & center)
    matrix = scratch.collider_matrix
    offsets = matrix.offsets.numpy()
    weights = matrix.values.numpy().reshape(-1)
    for i in np.flatnonzero(wall):
        test.assertAlmostEqual(weights[offsets[i] : offsets[i + 1]].sum(), 1.0, places=6)
    span = slice(offsets[row], offsets[row + 1])
    ids = scratch.velocity_field.space_partition.space_node_indices().numpy()
    nodes = scratch.velocity_field.space.basis.node_positions().numpy()[ids[matrix.columns.numpy()[span]]]
    test.assertEqual(len(nodes), 8)
    np.testing.assert_allclose(weights[span], np.where(nodes[:, 1] < 0, 3 / 32, 5 / 32), atol=1e-6)
    test.assertTrue(np.any(solver.history.numpy()))
    solver.reset(out)
    test.assertFalse(np.any(solver.history.numpy()))


def test_wall_replay(test, device):
    """Rebuilding an empty contact set drops all reactions on graph replay."""
    if not device.is_mempool_supported or not wp.is_mempool_enabled(device) or not wp.is_conditional_graph_supported():
        test.skipTest("Implicit MPM CUDA capture requires memory pools and conditional graphs.")

    with wp.ScopedDevice(device):
        solver, state, out = _floor_case(device, max_cells=256)
        with wp.ScopedCapture(device=device, force_module_load=False) as capture:
            solver.step(state, out, None, None, 0.005)
        positions = state.particle_q.numpy()
        for lift in (0.0, 0.5, 0.0):
            state.particle_q.assign(positions + np.array([0, lift, 0], dtype=np.float32))
            wp.capture_launch(capture.graph)
            solver.check_sparse_grid_rebuild_status()
            impulses, _, ids = solver.collect_collider_impulses(out)
            test.assertEqual(np.any(ids.numpy() >= 0), lift == 0.0)
            test.assertEqual(np.any(impulses.numpy()), lift == 0.0)
            test.assertEqual(np.any(solver.history.numpy()), lift == 0.0)

        # One particle in a corner needs one particle row and two wall
        # rows. The graph reserves two, so this step must report overflow.
        solver, state, out = _floor_case(device, max_cells=256, corner=True)
        with wp.ScopedCapture(device=device, force_module_load=False) as capture:
            solver.step(state, out, None, None, 0.005)
        wp.capture_launch(capture.graph)
        with test.assertRaisesRegex(RuntimeError, "needed 3 contact rows"):
            solver.check_sparse_grid_rebuild_status()
        solver.reset(state)
        solver.check_sparse_grid_rebuild_status()


class TestImplicitMPMCellWalls(unittest.TestCase):
    pass


add_function_test(TestImplicitMPMCellWalls, "test_wall_reaction", test_wall_reaction, devices=get_cuda_test_devices())
add_function_test(TestImplicitMPMCellWalls, "test_wall_replay", test_wall_replay, devices=get_cuda_test_devices())

if __name__ == "__main__":
    unittest.main()
