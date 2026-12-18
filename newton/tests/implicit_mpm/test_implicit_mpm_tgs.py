# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import unittest
from unittest.mock import patch

import numpy as np
import warp as wp
import warp.sparse as sp

from newton._src.solvers.implicit_mpm import tgs
from newton._src.solvers.implicit_mpm.implicit_mpm_solver_kernels import mat13, mat31
from newton._src.solvers.implicit_mpm.rheology_solver_kernels import YieldParamVec, mat66, vec6
from newton._src.solvers.implicit_mpm.solve_rheology import CollisionData, MomentumData, RheologyData, solve_rheology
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


def test_tgs_strain_sweep(test, device, strain_basis="P0"):
    """One full virtual sweep without contacts matches one ordinary GS sweep."""
    model = _make_mpm_particle_builder(dimensions=(4, 2, 2)).finalize(device=device)
    state = model.state()
    velocity = _compressive_shear_velocity(state.particle_q.numpy(), 1.0)
    state.particle_qd.assign(velocity)
    outputs = []
    for method in ("gs", "tgs"):
        config = _make_mpm_config(solver=method)
        config.strain_basis = strain_basis
        config.max_iterations = 1
        config.warmstart_mode = "particles"
        solver = SolverImplicitMPM(model, config)
        solver._rheology_acceleration = "none"
        dst = model.state()
        # GS rounds up to batches of five on graphs and 25 in the host loop.
        granularity = "_GRAPH_SOLVE_GRANULARITY" if solver._use_cuda_graph else "_GaussSeidelSolver.solve_granularity"
        with patch(f"newton._src.solvers.implicit_mpm.solve_rheology.{granularity}", 1):
            solver.step(state, dst, None, None, 0.01)
        outputs.append((dst.particle_qd.numpy(), dst.mpm.particle_stress.numpy()))
    test.assertGreater(np.linalg.norm(outputs[0][1]), 0.0)
    for expected, actual in zip(*outputs, strict=True):
        np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=1e-5)


def test_tgs_apic_momentum(test, device):
    """With no forces, the TGS seed must include the same affine momentum as the ballistic target."""

    class CaptureSeed(SolverImplicitMPM):
        def _solve_rheology(self, scratch, rigidity_operator):
            # The last sweep overwrites the seed, so inspect it before the solve.
            self.seed = scratch.incoming_momentum.numpy() * scratch.inv_mass_matrix.numpy()[:, None]
            self.target = scratch.velocity_field.dof_values.numpy().copy()
            return super()._solve_rheology(scratch, rigidity_operator)

    model = _make_mpm_particle_builder(gravity=(0.0, 0.0, 0.0)).finalize(device=device)
    config = _make_mpm_config(solver="tgs")
    config.transfer_scheme = "apic"
    solver = CaptureSeed(model, config)
    state = model.state()
    state.mpm.particle_qd_grad.assign(np.tile(np.eye(3, dtype=np.float32), (model.particle_count, 1, 1)))
    solver.step(state, model.state(), None, None, 0.01)
    test.assertGreater(np.linalg.norm(solver.target), 0.0)
    np.testing.assert_allclose(solver.seed, solver.target, rtol=1e-5, atol=1e-6)


def test_tgs_compliance_diagonal(test, device):
    """Use the self block of each strain node even with P1d coupling and padded rows."""
    with wp.ScopedDevice(device):
        # The second row starts with a coupling block. The third is empty.
        offsets = wp.array([0, 3, 6, 9], dtype=int)
        columns = wp.array([0, 1, -1, 0, 1, -1, -1, -1, -1], dtype=int)
        counts = wp.array([2, 2, 0], dtype=int)
        blocks = np.zeros((9, 6, 6), dtype=np.float32)
        for k, (bulk, shear) in enumerate(((4, 2), (1, 0.5), (0, 0), (1, 0.5), (6, 3))):
            blocks[k] = np.diag([bulk] + [shear] * 5)
        diagonal = wp.empty(3, dtype=wp.vec2)
        wp.launch(
            tgs._compliance_diagonal,
            dim=3,
            inputs=[offsets, columns, counts, wp.array(blocks, dtype=mat66)],
            outputs=[diagonal],
        )
        np.testing.assert_array_equal(diagonal.numpy(), [[4, 2], [6, 3], [0, 0]])


def test_tgs_compliant_sweeps(test, device):
    """Compare coupled elastic shear rows to a scalar virtual-velocity solve."""
    with wp.ScopedDevice(device):
        # Three orthogonal gradients give an isotropic inertial block. Only xy
        # shear is excited, with two stress unknowns sharing one velocity mode.
        b = np.array([1.0, -0.5])
        c = np.array([[0.5, 0.125], [0.125, 0.75]])
        gradients = (b[:, None, None] * np.eye(3)).reshape(6, 1, 3)
        blocks = c.reshape(4, 1, 1) * np.eye(6)
        rheology = RheologyData(
            strain_mat=sp.bsr_from_triplets(
                2,
                3,
                wp.array([0, 0, 0, 1, 1, 1], dtype=int),
                wp.array([0, 1, 2, 0, 1, 2], dtype=int),
                wp.array(gradients, dtype=mat13),
            ),
            transposed_strain_mat=sp.bsr_zeros(3, 2, mat31),
            compliance_mat=sp.bsr_from_triplets(
                2,
                2,
                wp.array([0, 0, 1, 1], dtype=int),
                wp.array([0, 1, 0, 1], dtype=int),
                wp.array(blocks, dtype=mat66),
            ),
            strain_node_volume=wp.ones(2),
            yield_params=wp.full(2, YieldParamVec(10.0, 10.0, 10.0, 0.0, 0.0, 0.0)),
            unilateral_strain_offset=wp.zeros(2),
            color_offsets=wp.array([0, 1], dtype=int),
            color_blocks=wp.array([[0], [2]], dtype=int),
            elastic_strain_delta=wp.zeros(2, dtype=vec6),
            plastic_strain_delta=wp.zeros(2, dtype=vec6),
            stress=wp.zeros(2, dtype=vec6),
        )
        collision = CollisionData(
            collider_mat=sp.bsr_zeros(1, 3, float),
            transposed_collider_mat=sp.bsr_zeros(3, 1, float),
            collider_friction=wp.full(1, -1.0),
            collider_adhesion=wp.zeros(1),
            collider_normals=wp.zeros(1, dtype=wp.vec3),
            collider_velocities=wp.zeros(1, dtype=wp.vec3),
            rigidity_operator=None,
            collider_impulse=wp.zeros(1, dtype=wp.vec3),
        )
        shear = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        u, free = -0.25, 1.0
        momentum = MomentumData(
            inv_volume=wp.ones(3),
            velocity=wp.array(free * shear, dtype=wp.vec3),
            incoming_momentum=wp.array(u * shear, dtype=wp.vec3),
        )
        # Keep proximal regularization below float32 resolution for this system.
        solve_rheology("tgs", 3, 0.0, momentum, rheology, collision, wp.array([1.0e-7], dtype=float), use_graph=False)

        # The two equal velocity entries give twice the shear rate. Each
        # stress increment changes both velocities by the same amount.
        stress = np.zeros(2)
        for k in (3, 2, 1):
            u += (free + b @ stress - u) / k
            for i in range(2):
                residual = 2 * b[i] * u + c[i] @ stress
                delta = -residual / (c[i, i] + 2 * b[i] ** 2 / k)
                stress[i] += delta
                u += b[i] * delta / k
        expected = np.zeros((2, 6))
        expected[:, 5] = stress
        np.testing.assert_allclose(rheology.stress.numpy(), expected, atol=1e-6)
        np.testing.assert_allclose(momentum.velocity.numpy(), u * shear, atol=1e-6)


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
add_function_test(
    TestImplicitMPMTGS, "test_tgs_apic_momentum", test_tgs_apic_momentum, devices=get_test_devices(mode="basic")
)
add_function_test(
    TestImplicitMPMTGS, "test_tgs_compliant_sweeps", test_tgs_compliant_sweeps, devices=get_test_devices(mode="basic")
)
add_function_test(
    TestImplicitMPMTGS,
    "test_tgs_compliance_diagonal",
    test_tgs_compliance_diagonal,
    devices=get_test_devices(mode="basic"),
)
add_function_test(
    TestImplicitMPMTGS,
    "test_tgs_p1d_strain_sweep",
    test_tgs_strain_sweep,
    devices=get_test_devices(mode="basic"),
    strain_basis="P1d",
)
add_function_test(
    TestImplicitMPMTGS, "test_tgs_strain_sweep", test_tgs_strain_sweep, devices=get_test_devices(mode="basic")
)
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
