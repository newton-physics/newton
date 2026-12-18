# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import unittest
from unittest.mock import patch

import numpy as np
import warp as wp
import warp.fem as fem

import newton
from newton._src.solvers.implicit_mpm.cell_quadrature import CellQuadrature
from newton._src.solvers.implicit_mpm.implicit_mpm_model import MaterialParameters
from newton.solvers import SolverImplicitMPM
from newton.tests.test_implicit_mpm import _make_mpm_config, _make_mpm_particle_builder, _step_mpm
from newton.tests.unittest_utils import add_function_test, get_cuda_test_devices, get_test_devices


def test_cell_integration_separate_worlds(test, device):
    """Verify cell integration keeps colocated worlds independent.

    Two worlds share particle positions under opposite gravities. Each world
    matches a single-world run with its own gravity, for every grid type.
    """

    def run(gravities, grid_type):
        local = _make_mpm_particle_builder(gravity=(0.0, 0.0, 0.0), young_modulus=1.0e5, dimensions=(4, 4, 4))
        builder = newton.ModelBuilder(up_axis=newton.Axis.Y, gravity=(0.0, 0.0, 0.0))
        SolverImplicitMPM.register_custom_attributes(builder)
        for _ in gravities:
            builder.add_world(local)
        model = builder.finalize(device=device)
        for world, gravity in enumerate(gravities):
            model.set_gravity(gravity, world=world)

        config = _make_mpm_config(
            grid_type="sparse" if grid_type == "rebuildable" else grid_type, integration_scheme="cell"
        )
        config.strain_basis = "P0"
        config.tolerance = 1.0e-6
        config.max_iterations = 100
        if grid_type == "fixed":
            config.grid_padding = 1
        if grid_type in ("fixed", "rebuildable"):
            config.max_active_cell_count = 256
        if grid_type == "rebuildable":
            config.warmstart_mode = "auto"
        solver, state = _step_mpm(model, config, step_count=3)
        test.assertEqual(solver._separate_worlds, len(gravities) > 1)
        starts = model.particle_world_start.numpy()
        positions = state.particle_q.numpy()
        velocities = state.particle_qd.numpy()
        return [
            (positions[starts[w] : starts[w + 1]], velocities[starts[w] : starts[w + 1]]) for w in range(len(gravities))
        ]

    gravities = ((3.0, 0.0, 0.0), (0.0, 0.0, -3.0))
    for grid_type in ("dense", "fixed", "sparse", "rebuildable"):
        with test.subTest(grid_type=grid_type):
            worlds = run(gravities, grid_type)
            for world, gravity in enumerate(gravities):
                ((position, velocity),) = run((gravity,), grid_type)
                test.assertGreater(float(np.abs(np.mean(velocity, axis=0)).max()), 1.0e-2)
                np.testing.assert_allclose(worlds[world][0], position, rtol=0.0, atol=1.0e-5)
                np.testing.assert_allclose(worlds[world][1], velocity, rtol=0.0, atol=1.0e-3)


def _uniform_material_parameters(count: int, young_modulus: float) -> MaterialParameters:
    parameters = MaterialParameters()
    parameters.young_modulus = wp.full(count, young_modulus, dtype=float)
    parameters.poisson_ratio = wp.full(count, 0.3, dtype=float)
    zeros = wp.zeros(count, dtype=float)
    ones = wp.full(count, 1.0, dtype=float)
    for name in ("damping", "friction", "viscosity", "hardening", "hardening_rate", "softening_rate", "dilatancy"):
        setattr(parameters, name, zeros)
    for name in ("yield_pressure", "tensile_yield_ratio", "yield_stress"):
        setattr(parameters, name, ones)
    return parameters


@fem.integrand
def _sample_position(s: fem.Sample, domain: fem.Domain):
    return domain(s)


def _transfer_to_cell_points(domain, positions_np, hencky_np, volume_np):
    count = positions_np.shape[0]
    positions = wp.array(positions_np, dtype=wp.vec3)
    pic = fem.PicQuadrature(domain, positions, use_domain_element_indices=True)
    cell_quadrature = CellQuadrature()
    cell_quadrature.compute_weights(pic, positions, 1.0, temporary_store=None)
    # Symmetric F = exp(h) has Hencky strain h
    eigenvalues, eigenvectors = np.linalg.eigh(hencky_np)
    F = np.einsum("pij,pj,pkj->pik", eigenvectors, np.exp(eigenvalues), eigenvectors)
    cell_quadrature.transfer_particles(
        domain,
        particle_flags=wp.full(count, int(newton.ParticleFlags.ACTIVE), dtype=wp.int32),
        particle_volume=wp.array(volume_np, dtype=float),
        elastic_strain=wp.array(F, dtype=wp.mat33),
        particle_stress=wp.array(1.0e3 * hencky_np, dtype=wp.mat33),
        particle_Jp=wp.full(count, 1.0, dtype=float),
        material_parameters=_uniform_material_parameters(count, 1.0e5),
        dt=0.01,
        inv_cell_volume=1.0,
        temporary_store=None,
    )
    point_positions = wp.empty(cell_quadrature.point_count, dtype=wp.vec3)
    fem.interpolate(_sample_position, dest=point_positions, at=cell_quadrature.quadrature)
    # Copy before releasing, since CPU arrays share memory with their NumPy views
    result = {
        "position": point_positions.numpy(),
        "volume": cell_quadrature.point_volume.numpy().copy(),
        "strain": cell_quadrature.point_elastic_strain.numpy().copy(),
        "stress": cell_quadrature.point_stress.numpy().copy(),
        "index": cell_quadrature.point_index.numpy().copy(),
        "weight": cell_quadrature.point_weight.numpy().copy(),
    }
    cell_quadrature.release()
    return result


def test_cell_history_transfer(test, device):
    """Check the trilinear particle-to-center history transfer of the cell quadrature.

    On a grid restricted to the cells holding particles, the weights
    renormalized over the existing cells conserve the particle volume, and
    uniform strain and stress are reproduced at every cell center. On a full
    grid, each center's volume and strain gather the particle volumes and
    volume-weighted strains with the particle weights, the transpose of the
    return to particles.
    """
    rng = np.random.default_rng(11)
    with wp.ScopedDevice(device):
        positions = rng.uniform(1.0, 3.0, size=(200, 3))
        uniform = np.diag([0.01, -0.02, 0.005])
        hencky = np.broadcast_to(uniform, (200, 3, 3))
        volume = rng.uniform(0.5, 1.5, size=200) * 1.0e-2
        # Grid restricted to the cells holding particles, so that neighbor cells are missing around them
        grid = fem.Grid3D(bounds_lo=wp.vec3(0.0), bounds_hi=wp.vec3(4.0), res=wp.vec3i(4))
        cell_ijk = np.floor(positions).astype(int)
        cell_mask = np.zeros(4**3, dtype=np.int32)
        cell_mask[(cell_ijk[:, 0] * 4 + cell_ijk[:, 1]) * 4 + cell_ijk[:, 2]] = 1
        sparse = fem.Cells(fem.ExplicitGeometryPartition(grid, wp.array(cell_mask, dtype=int)))
        test.assertLess(sparse.element_count(), sparse.geometry_element_count())
        transfer = _transfer_to_cell_points(sparse, positions, hencky, volume)
        test.assertAlmostEqual(float(transfer["volume"].sum()), float(volume.sum()), delta=1.0e-5 * volume.sum())
        active = transfer["volume"] > 0.0
        np.testing.assert_allclose(
            transfer["strain"][active], np.broadcast_to(uniform, transfer["strain"][active].shape), atol=1.0e-6
        )
        np.testing.assert_allclose(
            transfer["stress"][active], np.broadcast_to(1.0e3 * uniform, transfer["stress"][active].shape), atol=1.0e-3
        )

        res = 6
        positions = rng.uniform(0.0, res, size=(8 * res**3, 3))
        dense = fem.Cells(fem.Grid3D(bounds_lo=wp.vec3(0.0), bounds_hi=wp.vec3(float(res)), res=wp.vec3i(res)))
        gradient = 0.01 * rng.normal(size=(3, 3, 3))
        gradient = gradient + gradient.transpose(1, 0, 2)
        hencky = np.diag([0.01, -0.02, 0.005]) + np.einsum("ijk,pk->pij", gradient, positions)
        volume = rng.uniform(0.5, 1.5, size=positions.shape[0]) / 8.0
        transfer = _transfer_to_cell_points(dense, positions, hencky, volume)

        point_volume = np.zeros(transfer["volume"].shape[0])
        point_strain = np.zeros((point_volume.shape[0], 3, 3))
        for k in range(transfer["index"].shape[1]):
            valid = transfer["index"][:, k] >= 0
            weighted = transfer["weight"][valid, k] * volume[valid]
            np.add.at(point_volume, transfer["index"][valid, k], weighted)
            np.add.at(point_strain, transfer["index"][valid, k], weighted[:, None, None] * hencky[valid])
        active = point_volume > 0.0
        test.assertGreater(int(active.sum()), 0)
        np.testing.assert_allclose(transfer["volume"], point_volume, rtol=1.0e-5, atol=1.0e-7)
        np.testing.assert_allclose(
            transfer["strain"][active], point_strain[active] / point_volume[active, None, None], atol=1.0e-5
        )
        test.assertAlmostEqual(float(transfer["volume"].sum()), float(volume.sum()), delta=1.0e-5 * volume.sum())


def test_cell_quadrature_weights(test, device):
    """Check that cell quadrature transfer weights are continuous partitions of unity.

    Particles on either side of an interior cell face receive the same center
    weights, and particles near the grid boundary renormalize their weights
    over the existing cells.
    """
    voxel_size = 0.25
    res = 4
    grid = fem.Grid3D(bounds_lo=wp.vec3(0.0), bounds_hi=wp.vec3(res * voxel_size), res=wp.vec3i(res))
    domain = fem.Cells(grid)

    rng = np.random.default_rng(42)
    face_count = 16
    face = 2.0 * voxel_size
    offset = 1.0e-5
    base = rng.uniform(0.1, 0.9, size=(face_count, 3))
    below = base.copy()
    below[:, 1] = face - offset
    above = base.copy()
    above[:, 1] = face + offset
    scattered = rng.uniform(0.0, res * voxel_size, size=(64, 3))
    # One quarter of the distance from the first cell center to its +x neighbor.
    probe = voxel_size * np.array([[0.75, 0.5, 0.5]])
    positions = wp.array(np.concatenate([below, above, scattered, probe]), dtype=wp.vec3, device=device)

    with wp.ScopedDevice(device):
        # PicQuadrature launches some of its binning kernels on the current device
        pic = fem.PicQuadrature(domain, positions, use_domain_element_indices=True)
        cell_quadrature = CellQuadrature()
        cell_quadrature.compute_weights(pic, positions, voxel_size, temporary_store=None)
        # Copy before releasing, since CPU arrays share memory with their NumPy views
        index = cell_quadrature.point_index.numpy().copy()
        weight = cell_quadrature.point_weight.numpy().copy()
        point_coords = cell_quadrature.point_coords.numpy().copy()
        cell_quadrature.release()

    probe_weights = {q: w for q, w in zip(index[-1], weight[-1], strict=True) if w > 0.0}
    test.assertEqual(probe_weights, {0: 0.75, res**2: 0.25})
    test.assertTrue(np.all(weight >= 0.0))
    np.testing.assert_allclose(weight.sum(axis=1), 1.0, atol=1.0e-5)
    test.assertTrue(np.all(index[weight > 0.0] >= 0))
    test.assertEqual(point_coords.shape, (res**3, 1, 3))
    np.testing.assert_allclose(point_coords, 0.5, atol=1.0e-6)

    for p in range(face_count):
        weights_below = {q: w for q, w in zip(index[p], weight[p], strict=True) if q >= 0}
        weights_above = {q: w for q, w in zip(index[face_count + p], weight[face_count + p], strict=True) if q >= 0}
        difference = max(
            abs(weights_below.get(q, 0.0) - weights_above.get(q, 0.0)) for q in set(weights_below) | set(weights_above)
        )
        test.assertLess(difference, 1.0e-3)


def _run_elastic_block(device, integration_scheme, strain_basis, step_count=40, collider_basis="S2"):
    builder = newton.ModelBuilder(up_axis=newton.Axis.Y, gravity=(0.0, -9.81, 0.0))
    SolverImplicitMPM.register_custom_attributes(builder)
    builder.add_particle_grid(
        pos=wp.vec3(0.025, 0.025, 0.025),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0),
        dim_x=6,
        dim_y=6,
        dim_z=6,
        cell_x=0.05,
        cell_y=0.05,
        cell_z=0.05,
        mass=0.125,
        jitter=0.0,
        radius_mean=0.025,
        custom_attributes={
            "mpm:young_modulus": 1.0e5,
            "mpm:poisson_ratio": 0.3,
            "mpm:friction": 10.0,
            "mpm:yield_stress": 1.0e7,
            "mpm:yield_pressure": 1.0e8,
            "mpm:tensile_yield_ratio": 1.0,
        },
    )
    builder.add_ground_plane()
    model = builder.finalize(device=device)

    config = SolverImplicitMPM.Config(
        voxel_size=0.1,
        grid_type="dense",
        strain_basis=strain_basis,
        collider_basis=collider_basis,
        integration_scheme=integration_scheme,
        solver="gs",
        max_iterations=200,
        tolerance=1.0e-6,
    )
    return _step_mpm(model, config, step_count=step_count)


def test_cell_transfer_rigid_history(test, device):
    """Preserve volume, viscosity and stress when elastic history is omitted."""
    with wp.ScopedDevice(device):
        builder = _make_mpm_particle_builder(young_modulus=1.0e15)
        model = builder.finalize(device=device)
        model.mpm.viscosity.fill_(0.001)
        solver = SolverImplicitMPM(model, _make_mpm_config(integration_scheme="cell"))
        mpm_model = solver._mpm_model
        state = model.state()
        state.mpm.particle_stress.fill_(wp.mat33(2.0))
        grid = fem.Grid3D(bounds_lo=wp.vec3(-0.1), bounds_hi=wp.vec3(0.2), res=wp.vec3i(3))
        domain = fem.Cells(grid)
        pic = fem.PicQuadrature(domain, state.particle_q, use_domain_element_indices=True)
        cell = CellQuadrature()
        cell.compute_weights(pic, state.particle_q, 0.1, temporary_store=None)
        outputs = []
        for elastic_history in (True, False):
            cell.transfer_particles(
                domain,
                particle_flags=mpm_model.material_particle_flags,
                particle_volume=mpm_model.material_particle_volume,
                elastic_strain=state.mpm.particle_elastic_strain if elastic_history else None,
                particle_stress=state.mpm.particle_stress,
                particle_Jp=state.mpm.particle_Jp,
                material_parameters=mpm_model.material_parameters,
                dt=0.01,
                inv_cell_volume=1000.0,
                temporary_store=None,
                transfer_elastic_history=elastic_history,
            )
            outputs.append(
                [array.numpy().copy() for array in (cell.point_volume, cell.point_yield_parameters, cell.point_stress)]
            )
        for full, rigid in zip(*outputs, strict=True):
            np.testing.assert_allclose(rigid, full, rtol=1.0e-6, atol=1.0e-6)
        test.assertGreater(np.max(outputs[1][1][:, 5]), 0.0)
        test.assertGreater(np.max(outputs[1][2]), 0.0)
        cell.release()


def test_cell_integration_elastic_block(test, device):
    """Step an elastic block resting on the ground with cell-center quadrature.

    The block stays finite, above the ground, and close to its rest shape,
    consistent with particle quadrature.
    """
    _solver, reference = _run_elastic_block(device, "pic", "P0")
    reference_height = np.mean(reference.particle_q.numpy()[:, 1])

    _solver, state = _run_elastic_block(device, "cell", "P0")
    positions = state.particle_q.numpy()
    elastic_strain = state.mpm.particle_elastic_strain.numpy()
    test.assertTrue(np.isfinite(positions).all())
    test.assertTrue(np.isfinite(elastic_strain).all())

    extent = np.max(positions, axis=0) - np.min(positions, axis=0)
    np.testing.assert_allclose(extent, 0.25, atol=0.03)
    test.assertGreater(np.min(positions[:, 1]), -0.02)
    test.assertAlmostEqual(np.mean(positions[:, 1]), reference_height, delta=0.02)

    determinant = np.linalg.det(elastic_strain)
    test.assertGreater(np.min(determinant), 0.9)
    test.assertLess(np.max(determinant), 1.1)


def test_cell_integration_contact_rows(test, device):
    """Check cell-scheme contact rows of particle and grid colliders.

    Rows interpolate through the cell centers, so they reach the nodes beyond
    the collider node's own cell, also for Q1 contacts at the velocity nodes.
    Active row coefficients sum to one, and the block stays above the ground.
    """
    for collider_basis in ("pic8", "S2", "Q1"):
        with test.subTest(collider_basis=collider_basis):
            solver, state = _run_elastic_block(device, "cell", "P0", step_count=10, collider_basis=collider_basis)
            collider_matrix = solver._scratchpad.collider_matrix
            offsets = collider_matrix.offsets.numpy()
            values = collider_matrix.values.numpy().reshape(-1)
            row_sums = np.array([values[offsets[row] : offsets[row + 1]].sum() for row in range(collider_matrix.nrow)])
            active = np.abs(row_sums) > 0.0
            test.assertGreater(np.count_nonzero(active), 0)
            np.testing.assert_allclose(row_sums[active], 1.0, atol=1.0e-4)
            test.assertGreater(np.max(np.diff(offsets)), 8)
            if collider_basis == "pic8":
                # A particle can touch at most 3 x 3 x 3 Q1 nodes. Its row
                # must reproduce the position that was used to build contact.
                scratch = solver._scratchpad
                test.assertLessEqual(collider_matrix.values.size, 27 * state.particle_q.shape[0])
                ids = scratch.velocity_field.space_partition.space_node_indices().numpy()
                nodes = scratch.velocity_field.space.basis.node_positions().numpy()[ids]
                cols = collider_matrix.columns.numpy()
                contact_positions = scratch.collider_position_field.dof_values.numpy()
                for row in np.flatnonzero(active):
                    span = slice(offsets[row], offsets[row + 1])
                    np.testing.assert_allclose(values[span] @ nodes[cols[span]], contact_positions[row], atol=1e-6)

            positions = state.particle_q.numpy()
            test.assertTrue(np.isfinite(positions).all())
            test.assertGreater(np.min(positions[:, 1]), -0.02)


def _make_cell_viscous_block(device, viscosity, solver="gs", max_iterations=5, young_modulus=1.0e15):
    builder = _make_mpm_particle_builder(gravity=(0.0, 0.0, 0.0), young_modulus=young_modulus, dimensions=(6, 6, 6))
    model = builder.finalize(device=device)
    model.mpm.friction.zero_()
    model.mpm.viscosity.fill_(viscosity)
    config = SolverImplicitMPM.Config(
        voxel_size=0.1,
        grid_type="fixed",
        integration_scheme="cell",
        strain_basis="P0",
        solver=solver,
        max_iterations=max_iterations,
        tolerance=0.0,
        air_drag=1.0e-6,
    )
    return model, SolverImplicitMPM(model, config=config)


def test_cell_integration_elasticity_capture(test, device):
    """Reuse a single graph while switching cell materials between elastic and rigid."""
    if not device.is_mempool_supported or not wp.is_mempool_enabled(device) or not wp.is_conditional_graph_supported():
        test.skipTest("Implicit MPM CUDA capture requires memory pools and conditional graphs.")

    with wp.ScopedDevice(device):
        builder = _make_mpm_particle_builder(gravity=(0.0, 0.0, 0.0), young_modulus=1.0e15, dimensions=(4, 4, 4))
        model = builder.finalize(device=device)
        config = SolverImplicitMPM.Config(
            voxel_size=0.1,
            grid_type="sparse",
            max_active_cell_count=256,
            integration_scheme="cell",
            strain_basis="P0",
            max_iterations=1,
        )
        solver = SolverImplicitMPM(model, config)
        state, output = model.state(), model.state()
        state.mpm.particle_elastic_strain.fill_(wp.mat33(1.01, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))
        assemble = solver._build_elasticity_system
        snapshot = {}

        def record_elasticity(state_in, dt, pic, scratch, inv_cell_volume):
            assemble(state_in, dt, pic, scratch, inv_cell_volume)
            # The rheology solve reuses the elastic strain buffer.
            snapshot["counts"] = wp.clone(scratch.compliance_matrix.row_counts)
            snapshot["strain"] = wp.clone(scratch.elastic_strain_delta_field.dof_values)

        with patch.object(solver, "_build_elasticity_system", record_elasticity):
            with wp.ScopedCapture(device=device, force_module_load=False) as capture:
                solver.notify_model_changed(newton.ModelFlags.PARTICLE_PROPERTIES)
                solver.step(state, output, None, None, 0.01)

        for young, compliant in ((1.0e5, True), (1.0e15, False), (1.0e5, True)):
            model.mpm.young_modulus.fill_(young)
            wp.capture_launch(capture.graph)
            test.assertEqual(bool(snapshot["counts"].numpy().any()), compliant)
            test.assertEqual(bool(snapshot["strain"].numpy().any()), compliant)


def test_cell_integration_viscosity_decay(test, device):
    """Dissipate shear with increasing viscosity, including truncated solves."""
    with wp.ScopedDevice(device):
        for solver, max_iterations in (("gs", 5), ("jacobi", 5), ("gs", 100)):
            with test.subTest(solver=solver, max_iterations=max_iterations):
                energies = []
                for viscosity in (0.0, 10.0, 1000.0):
                    model, mpm_solver = _make_cell_viscous_block(device, viscosity, solver, max_iterations)
                    state, output = model.state(), model.state()
                    positions = state.particle_q.numpy()
                    centered = positions - np.mean(positions, axis=0)
                    velocities = np.column_stack((centered[:, 1], centered[:, 0], np.zeros(model.particle_count)))
                    state.particle_qd.assign(wp.array(velocities, dtype=wp.vec3, device=device))
                    initial_energy = np.sum(model.particle_mass.numpy()[:, None] * velocities**2)
                    for _ in range(5):
                        mpm_solver.step(state, output, None, None, 0.01)
                        state, output = output, state
                        velocities = state.particle_qd.numpy()
                        test.assertTrue(np.isfinite(velocities).all())
                        energy = np.sum(model.particle_mass.numpy()[:, None] * velocities**2)
                        test.assertLessEqual(energy, initial_energy * 1.001)
                    energies.append(energy)
                test.assertLess(energies[1], 0.95 * energies[0])
                test.assertLess(energies[2], 0.5 * energies[1])


def test_cell_integration_viscosity_translation(test, device):
    """Preserve uniform translation when viscosity has no strain to dissipate."""
    with wp.ScopedDevice(device):
        model, solver = _make_cell_viscous_block(device, 1000.0)
        state = model.state()
        translation = np.array((0.3, -0.1, 0.2), dtype=np.float32)
        initial_positions = state.particle_q.numpy().copy()
        state.particle_qd.fill_(wp.vec3(translation))
        for _ in range(5):
            solver.step(state, state, None, None, 0.01)
        np.testing.assert_allclose(
            state.particle_qd.numpy(), np.tile(translation, (model.particle_count, 1)), atol=2.0e-5
        )
        np.testing.assert_allclose(state.particle_q.numpy(), initial_positions + 0.05 * translation, atol=2.0e-6)


def test_cell_residual_strain(test, device):
    """Distinguish solved and sampled elastic increments after a truncated solve."""
    model = _make_mpm_particle_builder(gravity=(0.0, 0.0, 0.0), young_modulus=1.0e6, dimensions=(4, 4, 4)).finalize(
        device=device
    )
    model.mpm.yield_pressure.fill_(1.0e8)
    model.mpm.tensile_yield_ratio.fill_(1.0)
    model.mpm.yield_stress.fill_(1.0e7)
    dt = 0.005
    strain = {}
    for mode in ("none", "sampled", "unconverged"):
        config = _make_mpm_config(integration_scheme="cell")
        config.max_iterations = 1
        config.carry_residual_strain = mode
        solver = SolverImplicitMPM(model, config)
        state, output = model.state(), model.state()
        state.particle_qd.assign((0.1 - state.particle_q.numpy()) * 4.0)
        solver.step(state, output, None, None, dt)
        strain[mode] = output.mpm.particle_elastic_strain.numpy().copy()
        if mode == "sampled":
            expected = np.eye(3) + dt * output.mpm.particle_qd_grad.numpy()
            np.testing.assert_allclose(strain[mode], expected, atol=2.0e-6)
    test.assertGreater(np.max(np.abs(strain["none"] - strain["sampled"])), 1.0e-5)
    np.testing.assert_allclose(strain["unconverged"], strain["sampled"], atol=2.0e-6)


def test_cell_integration_rejects_unsupported(test, device):
    """Reject configurations and materials that cell quadrature does not support."""
    model = _make_mpm_particle_builder().finalize(device=device)
    for options, error in (
        ({"strain_basis": "P1d"}, ValueError),
        ({"strain_basis": "Q1d"}, ValueError),
        ({"strain_basis": "Q1"}, ValueError),
        ({"strain_basis": "pic8"}, ValueError),
        ({"velocity_basis": "B2"}, NotImplementedError),
    ):
        with test.subTest(**options):
            config = SolverImplicitMPM.Config(voxel_size=0.1, grid_type="dense", integration_scheme="cell", **options)
            with test.assertRaises(error):
                SolverImplicitMPM(model, config)


def _make_cell_granular_model(device, kinematic_velocity=None, spacing=0.05):
    """Granular block on the ground, or resting on a layer of kinematic particles moving at ``kinematic_velocity``."""
    builder = newton.ModelBuilder(up_axis=newton.Axis.Y, gravity=(0.0, -9.81, 0.0))
    SolverImplicitMPM.register_custom_attributes(builder)
    attributes = {"mpm:young_modulus": 1.0e5, "mpm:poisson_ratio": 0.3, "mpm:friction": 0.6}
    grid = {"rot": wp.quat_identity(), "cell_x": spacing, "cell_y": spacing, "cell_z": spacing, "jitter": 0.0}
    block_base = 0.5 * spacing
    if kinematic_velocity is not None:
        # Zero mass makes these particles kinematic
        builder.add_particle_grid(
            pos=wp.vec3(0.5 * spacing),
            vel=wp.vec3(kinematic_velocity),
            dim_x=6,
            dim_y=2,
            dim_z=6,
            mass=0.0,
            radius_mean=0.5 * spacing,
            custom_attributes=attributes,
            **grid,
        )
        block_base += 2.0 * spacing
    builder.add_particle_grid(
        pos=wp.vec3(0.5 * spacing, block_base, 0.5 * spacing),
        vel=wp.vec3(0.0),
        dim_x=6,
        dim_y=4,
        dim_z=6,
        mass=1000.0 * spacing**3,
        radius_mean=0.5 * spacing,
        custom_attributes=attributes,
        **grid,
    )
    if kinematic_velocity is None:
        builder.add_ground_plane()
    return builder.finalize(device=device)


def test_cell_integration_material_options(test, device):
    """Verify cell integration with hardening, dilatancy, a critical fraction, and kinematic particles.

    A granular block settles on the ground and stays finite with each option;
    hardening and dilatancy change the plastic volume ratio ``Jp``. A block on
    a layer of kinematic (zero-density) particles stays above that layer and
    is dragged along with it, while the layer keeps its prescribed velocity.
    """
    config = SolverImplicitMPM.Config(
        voxel_size=0.1,
        grid_type="dense",
        strain_basis="P0",
        integration_scheme="cell",
        solver="gs",
        max_iterations=50,
        tolerance=1.0e-6,
    )
    for option in ("hardening", "dilatancy", "critical_fraction"):
        with test.subTest(option=option):
            model = _make_cell_granular_model(device)
            if option == "hardening":
                model.mpm.hardening.fill_(5.0)
                model.mpm.yield_pressure.fill_(1.0e4)
            elif option == "dilatancy":
                model.mpm.dilatancy.fill_(0.5)
            config.critical_fraction = 0.6 if option == "critical_fraction" else 0.0
            _, state = _step_mpm(model, config, step_count=10)
            positions = state.particle_q.numpy()
            test.assertTrue(np.all(np.isfinite(positions)))
            test.assertGreater(float(positions[:, 1].min()), -0.05)
            if option in ("hardening", "dilatancy"):
                test.assertGreater(float(np.abs(state.mpm.particle_Jp.numpy() - 1.0).max()), 1.0e-6)

    with test.subTest(option="kinematic"):
        config.critical_fraction = 0.0
        layer_velocity = np.array((0.5, 0.0, 0.0))
        model = _make_cell_granular_model(device, kinematic_velocity=layer_velocity)
        _, state = _step_mpm(model, config, step_count=10)
        kinematic = model.particle_mass.numpy() == 0.0
        positions = state.particle_q.numpy()
        velocities = state.particle_qd.numpy()
        np.testing.assert_allclose(
            velocities[kinematic], np.broadcast_to(layer_velocity, (kinematic.sum(), 3)), atol=0.05
        )
        test.assertGreater(float(positions[~kinematic, 1].min()), float(positions[kinematic, 1].max()))
        test.assertGreater(float(velocities[~kinematic, 0].mean()), 0.1)


class TestImplicitMPMCell(unittest.TestCase):
    pass


for func in (
    test_cell_integration_separate_worlds,
    test_cell_history_transfer,
    test_cell_quadrature_weights,
    test_cell_transfer_rigid_history,
    test_cell_integration_elastic_block,
    test_cell_integration_contact_rows,
    test_cell_integration_viscosity_decay,
    test_cell_integration_viscosity_translation,
    test_cell_residual_strain,
    test_cell_integration_rejects_unsupported,
    test_cell_integration_material_options,
):
    add_function_test(TestImplicitMPMCell, func.__name__, func, devices=get_test_devices(mode="basic"))

add_function_test(
    TestImplicitMPMCell,
    "test_cell_integration_elasticity_capture",
    test_cell_integration_elasticity_capture,
    devices=get_cuda_test_devices(),
)


if __name__ == "__main__":
    unittest.main()
