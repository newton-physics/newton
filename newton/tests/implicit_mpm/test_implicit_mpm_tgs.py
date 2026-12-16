# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import unittest
from unittest.mock import patch

import numpy as np
import warp as wp
import warp.sparse as sp

from newton._src.solvers.implicit_mpm.solve_rheology import CollisionData, solve_rheology
from newton.solvers import SolverImplicitMPM
from newton.tests.test_implicit_mpm import (
    _compressive_shear_velocity,
    _coupled_rheology,
    _make_mpm_config,
    _make_mpm_particle_builder,
)
from newton.tests.test_implicit_mpm import (
    test_multiworld_fixed_outer_graph_matches_eager as _check_multiworld_graph,
)
from newton.tests.unittest_utils import add_function_test, get_cuda_test_devices, get_test_devices


def test_tgs_strain_sweep(test, device):
    """One full virtual sweep without contacts matches one ordinary GS sweep."""
    if not wp.is_mempool_enabled(device) or not wp.is_conditional_graph_supported():
        test.skipTest("TGS requires CUDA conditional graphs and memory pools.")
    model = _make_mpm_particle_builder(dimensions=(4, 2, 2)).finalize(device=device)
    state = model.state()
    velocity = _compressive_shear_velocity(state.particle_q.numpy(), 1.0)
    state.particle_qd.assign(velocity)
    outputs = []
    for method in ("gs", "tgs"):
        config = _make_mpm_config(solver=method)
        config.max_iterations = 1
        config.warmstart_mode = "particles"
        solver = SolverImplicitMPM(model, config)
        solver._rheology_acceleration = "none"
        dst = model.state()
        # Graph GS normally rounds the iteration budget up to a batch of five.
        with patch("newton._src.solvers.implicit_mpm.solve_rheology._GRAPH_SOLVE_GRANULARITY", 1):
            solver.step(state, dst, None, None, 0.01)
        outputs.append((dst.particle_qd.numpy(), dst.mpm.particle_stress.numpy()))
    test.assertGreater(np.linalg.norm(outputs[0][1]), 0.0)
    for expected, actual in zip(*outputs, strict=True):
        np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=1e-5)


def test_tgs_rigid_feedback(test, device, capture=False):
    """Compare truncated sweeps with two normal contacts sharing one moving body."""
    if capture and (not wp.is_mempool_enabled(device) or not wp.is_conditional_graph_supported()):
        test.skipTest("Capturing TGS requires CUDA conditional graphs and memory pools.")
    with _coupled_rheology(device) as (op, store):
        # Isolate contact from the flow law. The two grid nodes have different
        # masses and closing speeds, so the shared body couples unequal impulses.
        op.rheology.strain_mat.values.zero_()
        m = op.momentum
        nv = len(m.velocity)
        ids = wp.array([0, 1], dtype=int)
        body_ids = wp.zeros(2, dtype=int)
        eye = np.stack([np.eye(3)] * 2)
        jacobian = sp.bsr_from_triplets(2, 1, ids, body_ids, wp.array(eye, dtype=wp.mat33))
        response = sp.bsr_from_triplets(1, 2, body_ids, ids, wp.array(0.5 * eye, dtype=wp.mat33))
        collision = CollisionData(
            collider_mat=sp.bsr_from_triplets(2, nv, ids, ids, wp.ones(2)),
            transposed_collider_mat=sp.bsr_zeros(nv, 2, block_type=float),
            collider_friction=wp.zeros(2),
            collider_adhesion=wp.zeros(2),
            collider_normals=wp.full(2, wp.vec3(0, 0, 1)),
            collider_velocities=wp.empty(2, dtype=wp.vec3),
            rigidity_operator=(jacobian, response),
            collider_impulse=wp.empty(2, dtype=wp.vec3),
            has_colliders=True,
        )
        inv = np.array([1.0, 2.0])
        masses = np.ones(nv, dtype=np.float32)
        masses[:2] = inv
        m.inv_volume.assign(masses)
        incoming = np.array([-1.0, -0.5])
        free = incoming - 0.1
        data = np.zeros((nv, 3), dtype=np.float32)
        data[:2, 2] = incoming / inv
        m.incoming_momentum = wp.array(data, dtype=wp.vec3)

        # Include a partial graph batch. Rounding up changes the reactions.
        count = 7

        def solve():
            return solve_rheology(
                "tgs",
                count,
                0.0,
                m,
                op.rheology,
                collision,
                op.delassus_scale,
                temporary_store=store,
                use_graph=capture,
            )

        if capture:
            with wp.ScopedCapture(device=device, force_module_load=False) as captured:
                solve()
        for warm in ([0.0, 0.0], [0.2, 0.8]):
            data[:2, 2] = free
            m.velocity.assign(data)
            collision.collider_velocities.fill_(wp.vec3(0, 0, 0.1))
            collision.collider_impulse.assign(np.array([[0, 0, q] for q in warm], dtype=np.float32))
            if capture:
                wp.capture_launch(captured.graph)
            else:
                test.assertIsNone(solve())

            # Advance the rigid velocity directly, independently of the GPU
            # implementation's accumulated virtual impulse.
            u, body, impulse = incoming.copy(), 0.1, np.array(warm)
            for k in range(count, 0, -1):
                u += (free + inv * impulse - u) / k
                body += (0.1 - 0.5 * impulse.sum() - body) / k
                # Both contacts share the rigid mass, so its diagonal is split in two.
                delta = np.maximum(-impulse, k * (body - u) / (inv + 2 * 0.5))
                impulse += delta
                body -= 0.5 * delta.sum() / k
                u += inv * delta / k
            np.testing.assert_allclose(collision.collider_impulse.numpy()[:, 2], impulse, atol=1e-6)
            np.testing.assert_allclose(collision.collider_velocities.numpy()[:, 2], body, atol=1e-6)
            np.testing.assert_allclose(m.velocity.numpy()[:2, 2], u, atol=1e-6)
            np.testing.assert_array_equal(m.inv_volume.numpy(), masses)


class TestImplicitMPMTGS(unittest.TestCase):
    pass


basic_cuda_devices = get_cuda_test_devices(mode="basic")
add_function_test(TestImplicitMPMTGS, "test_tgs_strain_sweep", test_tgs_strain_sweep, devices=basic_cuda_devices)
add_function_test(
    TestImplicitMPMTGS, "test_tgs_rigid_feedback", test_tgs_rigid_feedback, devices=get_test_devices(mode="basic")
)
add_function_test(
    TestImplicitMPMTGS,
    "test_tgs_rigid_feedback_capture",
    test_tgs_rigid_feedback,
    devices=basic_cuda_devices,
    capture=True,
)
add_function_test(
    TestImplicitMPMTGS,
    "test_tgs_warmstart_whole_step_graph_capture",
    _check_multiworld_graph,
    devices=basic_cuda_devices,
    solver_name=("cr", "jacobi", "tgs"),
)


if __name__ == "__main__":
    unittest.main()
