# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import itertools
import unittest
from contextlib import contextmanager
from itertools import product
from unittest.mock import patch

import numpy as np
import warp as wp
import warp.fem as fem
import warp.sparse as sp

import newton
from newton._src.solvers.implicit_mpm import solve_rheology as solve_module
from newton._src.solvers.implicit_mpm.implicit_mpm_solver_kernels import collision_weight_field
from newton._src.solvers.implicit_mpm.rasterized_collisions import (
    _ALL_COLLIDER_WORLDS,
    Collider,
    _triangle_pseudonormal,
    collision_sdf,
    get_average_face_normal,
    rasterize_collider_kernel,
)
from newton._src.solvers.implicit_mpm.rheology_solver_kernels import (
    _DELASSUS_SCALED_REG,
    YieldParamVec,
    _symmetric_part_op,
    _symmetric_part_transposed_op,
    apply_stress_gs,
    compute_delassus_diagonal,
    make_solve_flow_rule,
    mat55,
    mat66,
    postprocess_stress_and_strain,
    vec6,
)
from newton._src.solvers.implicit_mpm.solve_rheology import (
    _ITERATIVE_LINEAR_SOLVERS,
    _RHEOLOGY_SOLVERS,
    ArraySquaredNorm,
    CollisionData,
    MomentumData,
    RheologyData,
    _compute_environment_l2_tolerance_scales,
    _DelassusOperator,
    _linear_solver_result_norms,
    _nonlinear_solver_result_norms,
    _update_environment_convergence,
    _update_environment_stop_condition,
    solve_rheology,
    update_batched_condition,
)
from newton.examples.mpm.example_mpm_viscous import Example as MPMViscousExample
from newton.solvers import SolverImplicitMPM, SolverSemiImplicit, SolverXPBD
from newton.solvers.experimental.coupled import SolverCoupled, SolverCoupledProxy
from newton.tests.unittest_utils import add_function_test, get_cuda_test_devices, get_test_devices, requires


def test_sparse_contact_preserves_first_interpolation(test, device):
    """Preserve contact weights at nodes shared by an irregular number of cells."""
    with wp.ScopedDevice(device):
        builder = newton.ModelBuilder(up_axis=newton.Axis.Y, gravity=(0.0, 0.0, 0.0))
        SolverImplicitMPM.register_custom_attributes(builder)
        for xyz in list(product((0, 1), repeat=3))[:7]:
            builder.add_particle(tuple(0.025 + 0.1 * x for x in xyz), (0.0, 0.0, 0.0), 0.01, radius=0.01)
        builder.add_ground_plane(height=0.1)
        model = builder.finalize(device=device)
        config = _make_mpm_config(grid_type="sparse")
        config.separate_worlds = False
        # Exercise automatic row construction on a small reserved grid too.
        config.max_active_cell_count = 128
        config.grid_padding = 0
        config.velocity_basis = "Q1"
        config.strain_basis = "P0"
        config.collider_basis = "S3"
        config.warmstart_mode = "particles"
        solver, _ = _step_mpm(model, config, step_count=1)
        scratch = solver._scratchpad
        actual = scratch.collider_matrix
        expected = sp.bsr_zeros(actual.nrow, actual.ncol, block_type=float)
        fem.interpolate(
            collision_weight_field,
            dest=expected,
            dest_space=scratch.collider_fraction_test.space,
            at=scratch.collider_fraction_test.space_restriction,
            reduction="first",
            fields={"trial": scratch.fraction_trial, "normal": scratch.collider_normal_field},
        )
        count = actual.nnz_sync()
        test.assertGreater(count, 0)
        test.assertEqual(count, expected.nnz_sync())
        test.assertEqual(actual.offsets.numpy().tobytes(), expected.offsets.numpy().tobytes())
        test.assertEqual(actual.columns.numpy()[:count].tobytes(), expected.columns.numpy()[:count].tobytes())
        test.assertEqual(actual.values.numpy()[:count].tobytes(), expected.values.numpy()[:count].tobytes())


@wp.kernel
def _stress_virtual_work(
    gradients: wp.array[wp.vec3],
    velocities: wp.array[wp.vec3],
    stresses: wp.array[wp.mat33],
    work: wp.array[wp.vec3],
):
    i = wp.tid()
    b, u, sigma = gradients[i], velocities[i], stresses[i]
    r = fem.SymmetricTensorMapper.value_to_dof_3d(sigma)
    work[i] = wp.vec3(
        wp.dot(_symmetric_part_op(b, u), r),
        wp.dot(u, _symmetric_part_transposed_op(b, r)),
        wp.dot(u, sigma @ b),
    )


def test_stress_virtual_work(test, device):
    """Match forward and transpose work to the direct tensor contraction."""
    tensors = []
    for row, col in itertools.combinations_with_replacement(range(3), 2):
        sigma = np.zeros((3, 3), dtype=np.float32)
        sigma[row, col] = sigma[col, row] = 1.0
        tensors.append(sigma)
    tensors.extend([np.eye(3), [[2, -0.3, 0.7], [-0.3, -1, 0.4], [0.7, 0.4, 3]]])
    axes = np.eye(3).tolist()
    cases = itertools.product([*axes, [0.3, -0.7, 1.1]], [*axes, [-0.6, 0.8, 0.2]], tensors)
    b, u, sigma = (np.asarray(values, dtype=np.float32) for values in zip(*cases, strict=True))
    expected = np.einsum("ni,nij,nj->n", u.astype(float), sigma.astype(float), b.astype(float))
    work = wp.empty(len(expected), dtype=wp.vec3, device=device)
    wp.launch(
        _stress_virtual_work,
        dim=len(expected),
        inputs=[
            wp.array(b, dtype=wp.vec3, device=device),
            wp.array(u, dtype=wp.vec3, device=device),
            wp.array(sigma, dtype=wp.mat33, device=device),
        ],
        outputs=[work],
        device=device,
    )
    test.assertEqual(len(expected), 128)
    np.testing.assert_allclose(work.numpy(), np.repeat(expected[:, None], 3, axis=1), rtol=2e-6, atol=2e-6)


def test_assembled_elastic_stiffness(test, device):
    """Recover axial force and affine stiffness from an assembled elastic cell."""
    with wp.ScopedDevice(device):
        h, dt, rho, young, strain_amplitude = 0.02, 0.001, 1500.0, 100000.0, 0.001
        volume = h**3
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        SolverImplicitMPM.register_custom_attributes(builder)
        builder.add_particle_grid(
            pos=wp.vec3(h / 4),
            rot=wp.quat_identity(),
            vel=wp.vec3(0.0),
            dim_x=2,
            dim_y=2,
            dim_z=2,
            cell_x=h / 2,
            cell_y=h / 2,
            cell_z=h / 2,
            mass=rho * volume / 8,
            radius_mean=h / 4,
            jitter=0.0,
            custom_attributes={
                "mpm:young_modulus": young,
                "mpm:poisson_ratio": 0.0,
                "mpm:yield_pressure": 1e15,
                "mpm:yield_stress": 1e15,
                "mpm:tensile_yield_ratio": 1.0,
                "mpm:friction": 0.0,
                "mpm:dilatancy": 0.0,
                "mpm:hardening": 0.0,
                "mpm:viscosity": 0.0,
                "mpm:damping": 0.0,
            },
        )
        model = builder.finalize(device=device)
        solver = SolverImplicitMPM(
            model,
            SolverImplicitMPM.Config(
                voxel_size=h,
                grid_type="dense",
                grid_padding=0,
                velocity_basis="Q1",
                strain_basis="P0",
                collider_basis="Q1",
                solver="gs",
                warmstart_mode="none",
                air_drag=0.0,
                critical_fraction=0.0,
                transfer_scheme="apic",
                integration_scheme="pic",
            ),
        )
        state = model.state()
        test.assertEqual(model.particle_count, 8)
        test.assertEqual(model.body_count, 0)
        test.assertEqual(model.shape_count, 0)
        positions = state.particle_q.numpy().copy()
        np.testing.assert_array_equal(state.mpm.particle_elastic_strain.numpy(), np.tile(np.eye(3), (8, 1, 1)))
        pic = solver._particles_to_cells(state.particle_q)
        scratch = solver._rebuild_scratchpad(pic)
        operator = None
        try:
            # Assemble the step's linearized operators without solving or advancing state.
            solver._require_velocity_space_fields(scratch, True)
            solver._compute_unconstrained_velocity(state, dt, pic, scratch, 1 / volume)
            solver._require_strain_space_fields(scratch, solver._last_step_data)
            solver._build_elasticity_system(state, dt, pic, scratch, 1 / volume)
            solver._build_plasticity_system(state, dt, pic, scratch, 1 / volume)
            scratch.stress_field.dof_values.zero_()
            solver._apply_strain_basis_transform(
                scratch, scratch.strain_basis_transform, scratch.strain_stress_transform
            )
            test.assertEqual(scratch.domain.element_count(), 1)
            test.assertEqual(scratch.strain_node_count, 1)
            test.assertEqual(scratch.velocity_node_count, 8)
            ids = scratch.velocity_field.space_partition.space_node_indices().numpy()
            nodes = scratch.velocity_field.space.basis.node_positions().numpy()[ids].astype(float)
            mass_bar = 1.0 / scratch.inv_mass_matrix.numpy().astype(float)
            np.testing.assert_allclose(mass_bar, rho / 8, rtol=1e-6)
            test.assertEqual(int(scratch.compliance_matrix.offsets.numpy()[1]), 1)
            compliance = scratch.compliance_matrix.values.numpy()[0].astype(float)
            operator = _DelassusOperator(
                RheologyData(
                    strain_mat=scratch.strain_matrix,
                    transposed_strain_mat=scratch.transposed_strain_matrix,
                    compliance_mat=scratch.compliance_matrix,
                    strain_node_volume=scratch.strain_node_particle_volume,
                    yield_params=scratch.strain_yield_parameters_field.dof_values,
                    unilateral_strain_offset=scratch.unilateral_strain_offset,
                    color_offsets=scratch.color_offsets,
                    color_blocks=scratch.color_indices,
                    elastic_strain_delta=scratch.elastic_strain_delta_field.dof_values,
                    plastic_strain_delta=scratch.plastic_strain_delta_field.dof_values,
                    stress=scratch.stress_field.dof_values,
                ),
                MomentumData(scratch.inv_mass_matrix, scratch.velocity_field.dof_values),
                scratch.delassus_scale,
                temporary_store=solver.temporary_store,
            )
            operator.require_strain_mat_transpose()
            zero = wp.zeros(1, dtype=vec6, device=device)
            strain = wp.empty_like(zero)
            stress = wp.empty_like(zero)
            velocity = wp.zeros(8, dtype=wp.vec3, device=device)
            modes = np.zeros((6, 3, 3))
            for axis in range(3):
                modes[axis, axis, axis] = 1.0
            for index, (row, col) in enumerate(((0, 1), (0, 2), (1, 2)), 3):
                modes[index, row, col] = modes[index, col, row] = 1.0
            displacements = np.stack([(nodes - h / 2) @ mode.T for mode in modes])
            expected_stiffness = young * volume * np.einsum("aij,bij->ab", modes, modes)
            for application in ("jacobi", "gs"):
                with test.subTest(application=application):
                    stiffness = np.empty((6, 6))
                    axial_forces = np.empty(3)
                    for column, displacement in enumerate(displacements):
                        velocity.assign((-strain_amplitude / dt * displacement).astype(np.float32))
                        operator.apply_velocity_delta(velocity, zero, strain, alpha=1.0, beta=0.0)
                        # Incremental elasticity about F=I: C r = -B v.
                        # Exclude the history RHS when measuring tangent stiffness.
                        stress.assign(np.linalg.solve(compliance, -strain.numpy()[0])[None, :].astype(np.float32))
                        velocity.zero_()
                        if application == "jacobi":
                            operator.apply_stress_delta(stress, velocity)
                        else:
                            for color in range(scratch.color_offsets.shape[0] - 1):
                                wp.launch(
                                    apply_stress_gs,
                                    dim=1,
                                    inputs=[
                                        color,
                                        1,
                                        scratch.color_offsets,
                                        scratch.color_indices,
                                        scratch.strain_matrix.offsets,
                                        scratch.strain_matrix.columns,
                                        scratch.strain_matrix.values.view(dtype=wp.vec3),
                                        scratch.inv_mass_matrix,
                                        stress,
                                        velocity,
                                    ],
                                    device=device,
                                )
                        # volume * mass_bar is the physical lumped nodal mass [kg].
                        # Convert the stress-induced velocity increment to force.
                        force = volume / dt * mass_bar[:, None] * velocity.numpy().astype(float)
                        stiffness[:, column] = np.einsum("ani,ni->a", displacements, force) / strain_amplitude
                        if column < 3:
                            top = np.isclose(nodes[:, column], h, rtol=0, atol=h * 1e-6)
                            test.assertEqual(np.count_nonzero(top), 4)
                            axial_forces[column] = np.sum(force[top, column])
                    # For nu=0, each axial compression gives E*strain*area = 0.04 N.
                    np.testing.assert_allclose(axial_forces, young * strain_amplitude * h**2, rtol=3e-5)
                    relative_error = np.linalg.norm(stiffness - expected_stiffness) / np.linalg.norm(expected_stiffness)
                    test.assertLess(
                        relative_error,
                        3e-5,
                        msg=(
                            f"{application}: relative affine-stiffness error={relative_error:.3e}\n"
                            f"actual:\n{stiffness}\nexpected:\n{expected_stiffness}"
                        ),
                    )
            # Mixed soft and rigid particles sharing a cell keep the soft particles'
            # restoring-strain RHS and compliance even when node-averaged E >= INFINITY.
            mixed_strains = np.tile(np.eye(3, dtype=np.float32), (8, 1, 1))
            mixed_strains[:4, 0, 0] = 1.1
            state.mpm.particle_elastic_strain.assign(mixed_strains)
            model.mpm.young_modulus.assign(np.array([1.0e4] * 4 + [1.0e15] * 4, dtype=np.float32))
            flags = model.particle_flags.numpy().copy()
            flags[4:] = 0
            model.particle_flags.assign(flags)
            solver._mpm_model.notify_particle_material_changed()
            solver._build_elasticity_system(state, dt, pic, scratch, 1 / volume)
            soft_only_rhs = scratch.elastic_strain_delta_field.dof_values.numpy()[0].astype(float).copy()
            test.assertGreater(float(np.linalg.norm(soft_only_rhs)), 0.05)

            flags[4:] = int(newton.ParticleFlags.ACTIVE)
            model.particle_flags.assign(flags)
            solver._mpm_model.notify_particle_material_changed()
            solver._build_elasticity_system(state, dt, pic, scratch, 1 / volume)
            rhs = scratch.elastic_strain_delta_field.dof_values.numpy()[0].astype(float)
            np.testing.assert_allclose(rhs, soft_only_rhs, rtol=1e-5, atol=1e-6)
            mixed_compliance = scratch.compliance_matrix.values.numpy()[0].astype(float)
            test.assertGreater(mixed_compliance[0, 0], 0.0)

            # All-rigid assembly must produce exact zero strain RHS and compliance.
            model.mpm.young_modulus.fill_(1.0e15)
            solver._assemble_elasticity_system(state.mpm.particle_elastic_strain, dt, pic, scratch, 1 / volume)
            np.testing.assert_array_equal(scratch.elastic_strain_delta_field.dof_values.numpy(), 0.0)
            np.testing.assert_array_equal(scratch.compliance_matrix.values.numpy(), 0.0)
        finally:
            if operator is not None:
                operator.release()
            scratch.release_temporaries()
        np.testing.assert_array_equal(state.particle_q.numpy(), positions)


@contextmanager
def _coupled_rheology(device, grid_type="dense", max_active_cell_count=-1, strain_basis="P0", flat_particles=False):
    with wp.ScopedDevice(device):
        builder = _make_mpm_particle_builder(gravity=(0, 0, 0), dimensions=(4, 2, 2))
        model = builder.finalize(device=device)
        model.mpm.yield_pressure.fill_(1e6)
        model.mpm.yield_stress.fill_(1e6)
        model.mpm.tensile_yield_ratio.fill_(1.0)
        config = SolverImplicitMPM.Config(
            voxel_size=0.1,
            grid_type=grid_type,
            grid_padding=0,
            max_active_cell_count=max_active_cell_count,
            velocity_basis="Q1",
            strain_basis=strain_basis,
            collider_basis="Q1",
            solver="gs",
            warmstart_mode="none",
            air_drag=0.0,
            critical_fraction=0.0,
        )
        solver = SolverImplicitMPM(model, config)
        state = model.state()
        positions = state.particle_q.numpy()
        positions[:, 2] = 0.02 if flat_particles else np.where(positions[:, 2] < 0.05, 0.02, 0.04)
        state.particle_q.assign(positions)
        pic = solver._particles_to_cells(state.particle_q)
        scratch = solver._rebuild_scratchpad(pic)
        operator = None
        try:
            solver._require_velocity_space_fields(scratch, True)
            solver._compute_unconstrained_velocity(state, 0.01, pic, scratch, 1000.0)
            solver._require_strain_space_fields(scratch, solver._last_step_data)
            solver._build_elasticity_system(state, 0.01, pic, scratch, 1000.0)
            solver._build_plasticity_system(state, 0.01, pic, scratch, 1000.0)
            solver._apply_strain_basis_transform(
                scratch, scratch.strain_basis_transform, scratch.strain_stress_transform
            )
            scratch.stress_field.dof_values.zero_()
            rheology = RheologyData(
                strain_mat=scratch.strain_matrix,
                transposed_strain_mat=scratch.transposed_strain_matrix,
                compliance_mat=scratch.compliance_matrix,
                strain_node_volume=scratch.strain_node_particle_volume,
                yield_params=scratch.strain_yield_parameters_field.dof_values,
                unilateral_strain_offset=scratch.unilateral_strain_offset,
                color_offsets=scratch.color_offsets,
                color_blocks=scratch.color_indices,
                elastic_strain_delta=scratch.elastic_strain_delta_field.dof_values,
                plastic_strain_delta=scratch.plastic_strain_delta_field.dof_values,
                stress=scratch.stress_field.dof_values,
                strain_velocity_node_count=solver._velocity_nodes_per_strain_sample,
                strain_nodes_per_cell=scratch.strain_nodes_per_element,
            )
            operator = _DelassusOperator(
                rheology,
                MomentumData(scratch.inv_mass_matrix, scratch.velocity_field.dof_values),
                scratch.delassus_scale,
                temporary_store=solver.temporary_store,
            )
            yield operator, solver.temporary_store
        finally:
            if operator is not None:
                operator.release()
            scratch.release_temporaries()


def _rheology_matrices(operator):
    n, nv = operator.size, operator.momentum.velocity.shape[0]
    velocity = wp.zeros(nv, dtype=wp.vec3)
    strain = wp.zeros(n, dtype=vec6)
    B = np.empty((6 * n, 3 * nv))
    for k in range(3 * nv):
        velocity.assign(np.eye(3 * nv, dtype=np.float32)[k].reshape(nv, 3))
        operator.apply_velocity_delta(velocity, strain, strain, beta=0.0)
        B[:, k] = strain.numpy().ravel()
    matrix = operator.rheology.compliance_mat
    offsets, columns, values = matrix.offsets.numpy(), matrix.columns.numpy(), matrix.values.numpy()
    C = np.zeros((6 * n, 6 * n))
    for i in range(n):
        for k in range(offsets[i], offsets[i + 1]):
            j = columns[k]
            C[6 * i : 6 * i + 6, 6 * j : 6 * j + 6] = values[k]
    return B, C, np.repeat(operator.momentum.inv_volume.numpy().astype(float), 3)


def test_delassus_majorizer(test, device):
    """Bound coupled local Delassus blocks."""
    rng = np.random.default_rng(4279)
    blocks = [np.eye(6), np.eye(6), np.diag([1, 1e-5, 2, 2, 2, 2])]
    blocks[1][0, 1] = blocks[1][1, 0] = 0.01
    blocks[2][0, 1] = blocks[2][1, 0] = 0.002
    for _ in range(4):
        L = rng.normal(size=(6, 6))
        blocks.append(L @ L.T + np.eye(6))
    count = len(blocks)
    with wp.ScopedDevice(device):
        values = np.asarray(blocks, dtype=np.float32)
        # Unit inertial scale: the blocks are of order one
        reg = float(_DELASSUS_SCALED_REG)
        W = (values + np.float32(reg) * np.eye(6, dtype=np.float32)).astype(float)
        rotation, diagonal = wp.empty(count, dtype=mat55), wp.empty(count, dtype=vec6)
        inputs = [
            wp.zeros(count + 1, dtype=int),
            wp.empty(0, dtype=int),
            wp.empty(0, dtype=wp.vec3),
            wp.empty(0, dtype=float),
            wp.array(np.arange(count + 1), dtype=int),
            wp.array(np.arange(count), dtype=int),
            None,
            wp.array(values, dtype=mat66),
            wp.empty(0, dtype=int),
            wp.empty((0, 0), dtype=float),
        ]
        outputs = [rotation, diagonal]
        wp.launch(
            compute_delassus_diagonal, count, inputs=[*inputs, True, wp.ones(1, dtype=float), None], outputs=outputs
        )
        for i, (d, R) in enumerate(zip(diagonal.numpy(), rotation.numpy(), strict=True)):
            with test.subTest(block=i):
                test.assertTrue(np.isfinite(d).all() and (d > 0).all())
                Q = np.eye(6)
                Q[1:, 1:] = R.T
                np.testing.assert_allclose(Q @ Q.T, np.eye(6), atol=3e-6)
                target = Q @ W[i] @ Q.T
                target /= np.sqrt(np.outer(d.astype(float), d.astype(float)))
                test.assertLessEqual(np.linalg.eigvalsh(target)[-1], 1.0 + 3e-6)
        np.testing.assert_allclose(diagonal.numpy()[0], 1.0 + reg, rtol=1e-5)


def test_coupled_iteration_bound(test, device):
    """Include the dropped coupling in the nonlinear iteration metric."""
    with _coupled_rheology(device) as (operator, store):
        B, C, inverse_mass = _rheology_matrices(operator)
        W = (B * inverse_mass) @ B.T + C
        solver = _RHEOLOGY_SOLVERS["gs"](operator, store)
        try:
            for i, (d, R) in enumerate(
                zip(operator.delassus_diagonal.numpy(), operator.delassus_rotation.numpy(), strict=True)
            ):
                block = W[6 * i : 6 * i + 6, 6 * i : 6 * i + 6]
                test.assertLess(np.linalg.norm(block - block.T) / np.linalg.norm(block), 3e-6)
                block = 0.5 * (block + block.T)
                test.assertGreater(np.linalg.norm(block[0, 1:]), 1e-5 * np.linalg.norm(block))
                Q = np.eye(6)
                Q[1:, 1:] = R.T
                margin = np.linalg.eigvalsh(np.diag(d.astype(float)) - Q @ block @ Q.T)[0]
                test.assertGreaterEqual(margin, -3e-6 * np.linalg.norm(block))
        finally:
            solver.release()


def test_reconstruction_factors(test, device):
    """Reconstruct with the factors used by the latest nonlinear iteration."""
    with _coupled_rheology(device) as (operator, _store):
        rheology = operator.rheology
        n, nv = operator.size, operator.momentum.velocity.shape[0]
        modes = [
            {},
            {"split_mass": True},
            {"strain_batch": wp.zeros(n, dtype=int), "mass_multiplicity": wp.full((1, nv), 2.0)},
        ]
        for mode in modes:
            for offset, dilatancy, viscosity in ((0, 0, 0), (0.1, 0, 0), (0.1, 0.3, 0.1)):
                with test.subTest(mode=tuple(mode), offset=offset, dilatancy=dilatancy):
                    rheology.unilateral_strain_offset.fill_(offset)
                    rheology.yield_params.assign(np.tile([2, 0, 0.2, 0.6, dilatancy, viscosity], (n, 1)))
                    rheology.stress.assign(np.tile([1.99, 0.4, -0.2, 0.1, 0, 0], (n, 1)))
                    rhs = np.tile([-0.02, 0.01, 0, 0, 0, 0], (n, 1)).astype(np.float32)
                    unmajorized = None
                    for majorize in (False, True, False):
                        operator.compute_diagonal_factorization(**mode, majorize=majorize)
                        rheology.elastic_strain_delta.assign(rhs)
                        operator.postprocess_stress_and_strain()
                        result = (
                            rheology.elastic_strain_delta.numpy().copy(),
                            rheology.plastic_strain_delta.numpy().copy(),
                        )
                        for values in result:
                            test.assertTrue(np.isfinite(values).all())
                        if unmajorized is None:
                            unmajorized = result
                        elif majorize:
                            test.assertTrue(
                                any(
                                    np.linalg.norm(actual - reference) > 0.0
                                    for actual, reference in zip(result, unmajorized, strict=True)
                                )
                            )
                        else:
                            for actual, reference in zip(result, unmajorized, strict=True):
                                np.testing.assert_array_equal(actual, reference)


def _postprocessed_plastic_strain(diagonal_scale, device):
    elastic_strain = wp.zeros(1, dtype=vec6, device=device)
    plastic_strain = wp.empty_like(elastic_strain)
    wp.launch(
        postprocess_stress_and_strain,
        1,
        inputs=[
            wp.array([0, 0], dtype=int, device=device),
            wp.empty(0, dtype=int, device=device),
            None,
            wp.empty(0, dtype=mat66, device=device),
            wp.array([0, 1], dtype=int, device=device),
            wp.array([0], dtype=int, device=device),
            wp.zeros(1, dtype=wp.vec3, device=device),
            wp.array([np.full(6, diagonal_scale)], dtype=vec6, device=device),
            wp.array([np.eye(5)], dtype=mat55, device=device),
            wp.array([0.1], dtype=float, device=device),
            wp.array([[0.02, 0.02, 0.0, 0.0, 0.0, 0.0]], dtype=YieldParamVec, device=device),
            wp.ones(1, dtype=float, device=device),
            elastic_strain,
            wp.array([[0.01, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=vec6, device=device),
            wp.zeros(1, dtype=wp.vec3, device=device),
            False,
        ],
        outputs=[elastic_strain, plastic_strain],
        device=device,
    )
    return plastic_strain.numpy()[0]


def test_reconstruction_preserves_unilateral_shift(test, device):
    """Keep a satisfied critical-fraction law invariant to local metric scaling."""
    with wp.ScopedDevice(device):
        baseline = _postprocessed_plastic_strain(1.0, device)
        scaled = _postprocessed_plastic_strain(1.5, device)
    test.assertGreater(np.linalg.norm(baseline), 0.0)
    # Scalings round differently in float32; a dropped offset changes the result by ~5e-3.
    np.testing.assert_allclose(scaled, baseline, rtol=1e-6, atol=1e-6)


def test_majorized_rheology_solve(test, device, capture=False):
    """Match the coupled elastic/contact solve to its dense equations."""
    with _coupled_rheology(device) as (operator, store):
        B, C, inverse_mass = _rheology_matrices(operator)
        n, nv = operator.size, operator.momentum.velocity.shape[0]
        q = np.linspace(-0.003, 0.002, 6 * n).astype(np.float32)
        q_device = wp.array(q.reshape(n, 6), dtype=vec6)
        free_velocity = np.zeros(3 * nv, dtype=np.float32)
        free_velocity[2] = -0.02
        free_device = wp.array(free_velocity.reshape(nv, 3), dtype=wp.vec3)
        empty = sp.bsr_zeros(0, 0, block_type=float)
        collision = CollisionData(
            collider_mat=empty,
            transposed_collider_mat=empty,
            collider_friction=wp.full(nv, -1.0),
            collider_adhesion=wp.zeros(nv),
            collider_normals=wp.zeros(nv, dtype=wp.vec3),
            collider_velocities=wp.zeros(nv, dtype=wp.vec3),
            rigidity_operator=None,
            collider_impulse=wp.zeros(nv, dtype=wp.vec3),
        )
        W = (B * inverse_mass) @ B.T + C
        delassus_scale = wp.array([np.mean(np.diag(W))], dtype=float, device=operator.momentum.velocity.device)
        modes = ("gs", "gs-soa", "gs-batched", "jacobi", ("cg", "gs"), ("cg", "jacobi", "gs-batched"))
        for contact, mode, acceleration in itertools.product((False, True), modes, ("nesterov", "none")):
            with test.subTest(contact=contact, solver=mode, capture=capture, acceleration=acceleration):
                friction = np.full(nv, -1.0, dtype=np.float32)
                normals = np.zeros((nv, 3), dtype=np.float32)
                if contact:
                    friction[0], normals[0, 2] = 0.0, 1.0
                collision.collider_friction.assign(friction)
                collision.collider_normals.assign(normals)
                collision.has_colliders = contact

                def solve(mode=mode, acceleration=acceleration):
                    wp.copy(operator.rheology.elastic_strain_delta, q_device)
                    wp.copy(operator.momentum.velocity, free_device)
                    operator.rheology.stress.zero_()
                    collision.collider_impulse.zero_()
                    solve_rheology(
                        mode,
                        500,
                        1e-8,
                        operator.momentum,
                        operator.rheology,
                        collision,
                        delassus_scale,
                        temporary_store=store,
                        use_graph=capture,
                        verbose=False,
                        acceleration=acceleration,
                    )

                solve()
                if capture:
                    with wp.ScopedCapture(device=device) as captured:
                        solve()
                for scale in (0.5, 2.0):
                    q_device.assign((q * scale).reshape(n, 6))
                    if capture:
                        wp.capture_launch(captured.graph)
                    else:
                        solve()
                    rhs = q * scale + B @ free_velocity
                    expected = np.linalg.solve(W, -rhs)
                    impulse = np.zeros(3 * nv)
                    if contact:
                        test.assertLess(free_velocity[2] + inverse_mass[2] * (B.T @ expected)[2], 0.0)
                        coupling = B[:, 2] * inverse_mass[2]
                        system = np.block([[W, coupling[:, None]], [coupling[None, :], inverse_mass[2:3, None]]])
                        solution = np.linalg.solve(system, -np.append(rhs, free_velocity[2]))
                        expected, impulse[2] = solution[:-1], solution[-1]
                        test.assertGreater(impulse[2], 0.0)
                    r = operator.rheology.stress.numpy().ravel().astype(float)
                    v = operator.momentum.velocity.numpy().ravel().astype(float)
                    measured_impulse = collision.collider_impulse.numpy().ravel().astype(float)
                    np.testing.assert_allclose(r, expected, rtol=3e-4, atol=3e-5)
                    np.testing.assert_allclose(measured_impulse, impulse, rtol=3e-5, atol=1e-7)
                    test.assertLess(np.linalg.norm(q * scale + B @ v + C @ r) / np.linalg.norm(rhs), 3e-5)
                    np.testing.assert_allclose(
                        v, free_velocity + inverse_mass * (B.T @ r + measured_impulse), rtol=3e-5, atol=1e-7
                    )
                    if contact:
                        test.assertLess(abs(v[2]), 1e-7)


def test_majorizer_capture(test, device):
    """Refresh the active factor pair when captured factorization replays."""
    with _coupled_rheology(device) as (operator, _store):
        matrix = operator.rheology.compliance_mat
        original = matrix.values.numpy().copy()

        def factorize():
            operator.compute_diagonal_factorization(majorize=False)
            operator.compute_diagonal_factorization(majorize=True)

        factorize()
        with wp.ScopedCapture(device=device) as capture:
            factorize()
        for scale in (0.5, 2.0):
            matrix.values.assign(original * scale)
            factorize()
            fields = (
                operator.delassus_diagonal,
                operator.delassus_rotation,
            )
            expected = [field.numpy().copy() for field in fields]
            for values in expected:
                test.assertTrue(np.isfinite(values).all())
            for field in fields:
                field.fill_(float("nan"))
            wp.capture_launch(capture.graph)
            for field, reference in zip(fields, expected, strict=True):
                np.testing.assert_allclose(field.numpy(), reference, rtol=3e-6, atol=1e-9, equal_nan=False)


def test_rheology_residual_inactive_strain_nodes(test, device):
    """Converge when strain arrays reserve inactive nodes and borrow stale memory.

    Sparse grids with reserved capacity size the strain arrays beyond the active
    nodes, and colored solvers update only the active ones. The residual reads
    every stress-delta entry, so the borrowed buffer is poisoned with NaN.
    """
    with _coupled_rheology(device, grid_type="sparse", max_active_cell_count=16) as (operator, _store):
        offsets = operator.rheology.strain_mat.offsets.numpy()
        test.assertTrue(np.any(offsets[1:] == offsets[:-1]), msg="expected inactive strain nodes")
        nv = operator.momentum.velocity.shape[0]
        velocity = np.linspace(-0.01, 0.01, 3 * nv, dtype=np.float32).reshape(nv, 3)
        tolerance_scale = np.sqrt(1 + operator.size)
        for mode in ("gs", "gs-soa", "gs-batched", "jacobi"):
            with test.subTest(solver=mode):
                # The fresh store's only stress-sized buffer becomes the solver's stress delta.
                store = fem.TemporaryStore()
                stale = fem.borrow_temporary(store, shape=operator.size, dtype=vec6)
                stale.fill_(vec6(float("nan")))
                stale.release()
                operator.rheology.stress.zero_()
                operator.momentum.velocity.assign(velocity)
                solver = _RHEOLOGY_SOLVERS[mode](operator, store)
                try:
                    solver.apply_initial_guess()
                    for _ in range(solver.solve_granularity):
                        solver.solve()
                    residual = solver.eval_residual().numpy()
                finally:
                    solver.release()
                res_l2, res_linf = _nonlinear_solver_result_norms(residual, tolerance_scale)
                test.assertLess(res_l2, 1e-5)
                test.assertLess(res_linf, 1e-5)


def test_strain_cell_velocity_cache(test, device, capture=False):
    """Preserve cell relaxation for each GS layout when grid velocities stay in registers."""
    original_factory = solve_module.make_gs_solve_kernel
    for basis, flat in product(("P1d", "Q1d"), (False, True)):
        with _coupled_rheology(device, strain_basis=basis, flat_particles=flat) as (operator, store):
            r = operator.rheology
            velocity = np.linspace(-0.01, 0.01, 3 * operator.momentum.velocity.shape[0], dtype=np.float32).reshape(
                -1, 3
            )
            stress = np.linspace(-0.001, 0.001, 6 * operator.size, dtype=np.float32).reshape(-1, 6)
            for mode in ("gs", "gs-soa"):
                results = []
                for cached in (False, True):
                    with test.subTest(basis=basis, flat=flat, solver=mode, cached=cached):
                        operator.momentum.velocity.assign(velocity)
                        r.stress.assign(stress)

                        def factory(*args, use_cache=cached, **kwargs):
                            return original_factory(*args, **kwargs, cache_cell_velocity=use_cache)

                        with patch.object(solve_module, "make_gs_solve_kernel", factory):
                            solver = _RHEOLOGY_SOLVERS[mode](operator, store)
                        try:
                            solver.apply_initial_guess()
                            if capture:
                                with wp.ScopedCapture(device=device) as graph:
                                    for _ in range(5):
                                        solver.solve()
                                wp.capture_launch(graph.graph)
                            else:
                                for _ in range(5):
                                    solver.solve()
                            results.append((operator.momentum.velocity.numpy().copy(), r.stress.numpy().copy()))
                        finally:
                            solver.release()
                for actual, expected in zip(results[1], results[0], strict=True):
                    np.testing.assert_allclose(actual, expected, rtol=5e-5, atol=2e-7, err_msg=f"{basis}/{mode}")
                if mode == "gs":
                    gs_result = results[0]
                elif mode == "gs-soa":
                    for actual, expected in zip(results[0], gs_result, strict=True):
                        np.testing.assert_allclose(actual, expected, rtol=5e-5, atol=2e-7)


def _make_mpm_particle_builder(
    gravity=(0.0, -9.81, 0.0),
    velocity=(0.0, 0.0, 0.0),
    young_modulus=1.0e4,
    initial_plastic_volume_strain=1.0,
    dimensions=(2, 2, 2),
):
    builder = newton.ModelBuilder(up_axis=newton.Axis.Y, gravity=gravity)
    SolverImplicitMPM.register_custom_attributes(builder)
    builder.add_particle_grid(
        pos=wp.vec3(0.025, 0.025, 0.025),
        rot=wp.quat_identity(),
        vel=wp.vec3(velocity),
        dim_x=dimensions[0],
        dim_y=dimensions[1],
        dim_z=dimensions[2],
        cell_x=0.05,
        cell_y=0.05,
        cell_z=0.05,
        mass=0.01,
        jitter=0.0,
        radius_mean=0.025,
        custom_attributes={
            "mpm:young_modulus": young_modulus,
            "mpm:poisson_ratio": 0.2,
            "mpm:particle_Jp": initial_plastic_volume_strain,
        },
    )
    return builder


def _make_mpm_config(grid_type="dense", integration_scheme="pic", solver="jacobi"):
    config = SolverImplicitMPM.Config()
    config.separate_worlds = True
    config.grid_type = grid_type
    config.voxel_size = 0.1
    config.integration_scheme = integration_scheme
    config.solver = solver
    config.max_iterations = 4
    config.tolerance = 0.0
    config.warmstart_mode = "grid"
    return config


def test_expanded_iterative_solver_names(test, device):
    """Verify expanded iterative solver names resolve to the existing implementations."""
    del device
    test.assertIs(_ITERATIVE_LINEAR_SOLVERS["conjugate-gradient"], _ITERATIVE_LINEAR_SOLVERS["cg"])
    test.assertIs(_ITERATIVE_LINEAR_SOLVERS["conjugate-residual"], _ITERATIVE_LINEAR_SOLVERS["cr"])
    test.assertIs(_ITERATIVE_LINEAR_SOLVERS["generalized-minimal-residual"], _ITERATIVE_LINEAR_SOLVERS["gmres"])


def _make_two_world_particle_model(device, builder=None, local_builder=None):
    if builder is None:
        builder = newton.ModelBuilder(up_axis=newton.Axis.Y, gravity=(0.0, 0.0, 0.0))
    SolverImplicitMPM.register_custom_attributes(builder)
    if local_builder is None:
        local_builder = _make_mpm_particle_builder(gravity=(0.0, 0.0, 0.0))
    builder.add_world(local_builder)
    builder.add_world(local_builder)
    return builder.finalize(device=device)


@wp.kernel
def _query_collision_sdf(
    positions: wp.array[wp.vec3],
    environment_indices: wp.array[int],
    collider: Collider,
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_q_prev: wp.array[wp.transform],
    collider_ids: wp.array[int],
    material_ids: wp.array[int],
    friction: wp.array[float],
    adhesion: wp.array[float],
    projection_threshold: wp.array[float],
):
    i = wp.tid()
    _sdf, _normal, _velocity, collider_id, material_id = collision_sdf(
        positions[i], environment_indices[i], collider, body_q, body_qd, body_q_prev, 0.01
    )
    collider_ids[i] = collider_id
    material_ids[i] = material_id
    friction[i] = collider.material_friction[material_id]
    adhesion[i] = collider.material_adhesion[material_id]
    projection_threshold[i] = collider.material_projection_threshold[material_id]


def _make_box_collider_mesh(device, half_extent=0.5, center=(0.0, 0.0, 0.0)):
    box = newton.Mesh.create_box(
        half_extent,
        half_extent,
        half_extent,
        duplicate_vertices=False,
        compute_normals=False,
        compute_uvs=False,
        compute_inertia=False,
    )
    points = wp.array(box.vertices + np.asarray(center), dtype=wp.vec3, device=device)
    indices = wp.array(box.indices, dtype=int, device=device)
    return wp.Mesh(points, indices, wp.zeros_like(points))


def _step_mpm(model, config, step_count=3, dt=0.01):
    solver = SolverImplicitMPM(model, config=config)
    state_0 = model.state()
    state_1 = model.state()
    for _ in range(step_count):
        solver.step(state_0, state_1, control=None, contacts=None, dt=dt)
        state_0, state_1 = state_1, state_0
    return solver, state_0


def _compressive_shear_velocity(positions, amplitude):
    centered = positions - np.mean(positions, axis=0)
    return amplitude * np.column_stack(
        (
            -1.0 * centered[:, 0] + 0.4 * centered[:, 1],
            -0.7 * centered[:, 1] + 0.3 * centered[:, 2],
            -0.5 * centered[:, 2] + 0.6 * centered[:, 0],
        )
    )


def test_array_squared_norm_batches(test, device):
    """Verify array squared norm batches."""
    values = np.arange(1, 524, dtype=np.float32)
    data = wp.array(values, dtype=float, device=device)
    offsets = wp.array((0, 2, 2, 523), dtype=int, device=device)
    norm = ArraySquaredNorm(max_length=523, batch_offsets=offsets, device=device)

    try:
        result = norm.compute_squared_norm(data)
        test.assertEqual(result.shape, (2, 3))
        result_snapshot = result.numpy().copy()
        np.testing.assert_array_equal(result_snapshot[0], np.array((3.0, 0.0, 137023.0)))
        np.testing.assert_array_equal(result_snapshot[1], np.array((2.0, 0.0, 523.0)))

        result_ptr = result.ptr
        sum_values = np.ones(523, dtype=np.float32)
        max_values = np.full(523, 25.0, dtype=np.float32)
        max_values[:2] = (4.0, 7.0)
        two_row_data = wp.array(np.stack((sum_values, max_values)), dtype=float, device=device)
        result = norm.compute_squared_norm(two_row_data)

        test.assertEqual(result.ptr, result_ptr)
        result_snapshot = result.numpy().copy()
        np.testing.assert_array_equal(result_snapshot[0], np.array((2.0, 0.0, 521.0)))
        np.testing.assert_array_equal(result_snapshot[1], np.array((7.0, 0.0, 25.0)))
    finally:
        norm.release()


def test_linear_solver_result_norms(test, device):
    """Verify linear solver result norms."""
    residual, atol = _linear_solver_result_norms(4.0, 2.0, use_graph=False)
    test.assertEqual(residual, 4.0)
    test.assertEqual(atol, 2.0)

    residual_sq = wp.array((9.0, 25.0), dtype=float, device=device)
    atol_sq = wp.array((4.0, 16.0), dtype=float, device=device)
    residual, atol = _linear_solver_result_norms(residual_sq, atol_sq, use_graph=True)
    test.assertEqual(residual, 5.0)
    test.assertEqual(atol, 4.0)


def test_multiworld_residual_tolerance_scales(test, device):
    """Verify multi-world residual tolerance scales."""
    offsets = wp.array((0, 3, 3, 12), dtype=int, device=device)
    scales = wp.empty(3, dtype=float, device=device)
    wp.launch(
        _compute_environment_l2_tolerance_scales,
        dim=3,
        inputs=[offsets],
        outputs=[scales],
        device=device,
    )

    expected_scales = np.sqrt(np.array((4.0, 1.0, 10.0), dtype=np.float32))
    np.testing.assert_allclose(scales.numpy(), expected_scales)

    residual = np.array(((3.6, 0.9, 9.0), (0.25, 0.5, 0.75)), dtype=np.float32)
    l2_norm, linf_norm = _nonlinear_solver_result_norms(residual, expected_scales)
    test.assertAlmostEqual(l2_norm, np.sqrt(0.9), places=6)
    test.assertAlmostEqual(linf_norm, np.sqrt(0.75), places=6)

    residual_device = wp.array(residual, dtype=float, device=device)
    iteration = wp.zeros(1, dtype=int, device=device)
    condition = wp.ones(1, dtype=int, device=device)
    wp.launch(
        update_batched_condition,
        dim=1,
        inputs=[1.0, scales, 5, 100, residual_device, iteration, condition],
        device=device,
    )
    test.assertEqual(condition.numpy()[0], 0)

    residual[0, 1] = 1.1
    residual_device.assign(residual)
    iteration.zero_()
    condition.fill_(1)
    wp.launch(
        update_batched_condition,
        dim=1,
        inputs=[1.0, scales, 5, 100, residual_device, iteration, condition],
        device=device,
    )
    test.assertEqual(condition.numpy()[0], 1)

    # Accept worlds independently, including an empty world, and retain their
    # accepted residuals once they stop iterating.
    residual_device.assign(np.array(((3.6, 0.0, 11.0), (0.25, 0.0, 0.75)), dtype=np.float32))
    status = wp.zeros(3, dtype=int, device=device)
    accepted = wp.empty_like(residual_device)

    def update():
        wp.launch(
            _update_environment_convergence,
            dim=3,
            inputs=[1.0, scales, residual_device, status, accepted],
            device=device,
        )

    update()
    np.testing.assert_array_equal(status.numpy(), (1, 1, 0))

    residual_device.assign(np.array(((100.0, 0.0, 9.0), (100.0, 0.0, 0.75)), dtype=np.float32))
    update()
    np.testing.assert_array_equal(status.numpy(), (2, 2, 1))
    np.testing.assert_allclose(accepted.numpy(), ((3.6, 0.0, 9.0), (0.25, 0.0, 0.75)))
    np.testing.assert_allclose(residual_device.numpy(), ((3.6, 0.0, 9.0), (0.25, 0.0, 0.75)))

    # Stopping reads the retained-environment status instead of repeating the threshold.
    iteration.zero_()
    condition.fill_(1)
    wp.launch(
        _update_environment_stop_condition,
        dim=1,
        inputs=[5, 100, status, iteration, condition],
        device=device,
    )
    test.assertEqual(int(condition.numpy()[0]), 0)
    test.assertEqual(int(iteration.numpy()[0]), 5)

    status.assign(np.array([2, 0, 1], dtype=np.int32))
    iteration.zero_()
    condition.fill_(1)
    wp.launch(
        _update_environment_stop_condition,
        dim=1,
        inputs=[5, 100, status, iteration, condition],
        device=device,
    )
    test.assertEqual(int(condition.numpy()[0]), 1)

    wp.launch(
        _update_environment_stop_condition,
        dim=1,
        inputs=[5, 5, status, iteration, condition],
        device=device,
    )
    test.assertEqual(int(condition.numpy()[0]), 0)
    test.assertEqual(int(iteration.numpy()[0]), 10)


def test_multiworld_cr_matches_independent(test, device):
    """Verify multi-world CR matches independent."""
    young_moduli = (2.5e3, 4.0e4)
    velocity_amplitudes = (3.0, 11.0)
    particle_dimensions = ((2, 2, 2), (3, 2, 2))
    reference_states = []
    reference_initial_q = []
    reference_initial_qd = []

    config = _make_mpm_config(grid_type="dense", integration_scheme="pic", solver="cr")
    config.max_iterations = 20
    config.tolerance = 1.0e-5
    config.warmstart_mode = "none"

    for young_modulus, velocity_amplitude, dimensions in zip(
        young_moduli, velocity_amplitudes, particle_dimensions, strict=True
    ):
        reference_model = _make_mpm_particle_builder(
            gravity=(0.0, 0.0, 0.0),
            young_modulus=young_modulus,
            dimensions=dimensions,
        ).finalize(device=device)
        initial_q = reference_model.particle_q.numpy()
        initial_qd = _compressive_shear_velocity(initial_q, velocity_amplitude)
        reference_model.particle_qd.assign(initial_qd)
        _, reference_state = _step_mpm(reference_model, config, step_count=2)
        reference_states.append((reference_state.particle_q.numpy(), reference_state.particle_qd.numpy()))
        reference_initial_q.append(initial_q)
        reference_initial_qd.append(initial_qd)

    populated_worlds = (0, 2)
    empty_builder = newton.ModelBuilder(up_axis=newton.Axis.Y, gravity=(0.0, 0.0, 0.0))
    empty_builder.add_body(is_kinematic=True, label="empty_world_marker")
    multiworld_builder = newton.ModelBuilder(up_axis=newton.Axis.Y, gravity=(0.0, 0.0, 0.0))
    SolverImplicitMPM.register_custom_attributes(multiworld_builder)
    for world_builder in (
        _make_mpm_particle_builder(
            gravity=(0.0, 0.0, 0.0),
            young_modulus=young_moduli[0],
            dimensions=particle_dimensions[0],
        ),
        empty_builder,
        _make_mpm_particle_builder(
            gravity=(0.0, 0.0, 0.0),
            young_modulus=young_moduli[1],
            dimensions=particle_dimensions[1],
        ),
    ):
        multiworld_builder.add_world(world_builder)
    multiworld_model = multiworld_builder.finalize(device=device)
    starts = multiworld_model.particle_world_start.numpy()
    test.assertEqual(starts[1], starts[2])
    multiworld_initial_q = multiworld_model.particle_q.numpy()
    multiworld_initial_qd = np.empty_like(multiworld_initial_q)
    for world, velocity_amplitude in zip(populated_worlds, velocity_amplitudes, strict=True):
        world_slice = slice(starts[world], starts[world + 1])
        multiworld_initial_qd[world_slice] = _compressive_shear_velocity(
            multiworld_initial_q[world_slice], velocity_amplitude
        )
    multiworld_model.particle_qd.assign(multiworld_initial_qd)

    multiworld_solver, multiworld_state = _step_mpm(multiworld_model, config, step_count=2)
    strain_offsets = multiworld_solver._scratchpad.strain_environment_offsets.numpy()
    test.assertEqual(strain_offsets[1], strain_offsets[2])
    multiworld_q = multiworld_state.particle_q.numpy()
    multiworld_qd = multiworld_state.particle_qd.numpy()

    for world, (reference_q, reference_qd), initial_q, initial_qd in zip(
        populated_worlds,
        reference_states,
        reference_initial_q,
        reference_initial_qd,
        strict=True,
    ):
        world_slice = slice(starts[world], starts[world + 1])
        world_q = multiworld_q[world_slice]
        world_qd = multiworld_qd[world_slice]
        np.testing.assert_allclose(world_q, reference_q, rtol=1.0e-5, atol=1.0e-6, equal_nan=False)
        np.testing.assert_allclose(world_qd, reference_qd, rtol=1.0e-5, atol=1.0e-6, equal_nan=False)
        test.assertTrue(np.isfinite(world_q).all())
        test.assertTrue(np.isfinite(world_qd).all())
        test.assertGreater(np.linalg.norm(reference_q - initial_q), 1.0e-4)
        test.assertGreater(np.linalg.norm(reference_qd - initial_qd), 1.0e-4)


def _run_multiworld_reference_case(device, grid_type="dense", integration_scheme="pic", solver="jacobi"):
    world_gravities = ((3.0, -2.0, 0.0), (-5.0, 1.0, 0.0))
    reference_states = []

    for world_gravity in world_gravities:
        reference_model = _make_mpm_particle_builder().finalize(device=device)
        reference_model.set_gravity(world_gravity)
        _, reference_state = _step_mpm(
            reference_model,
            _make_mpm_config(grid_type=grid_type, integration_scheme=integration_scheme, solver=solver),
        )
        reference_states.append((reference_state.particle_q.numpy(), reference_state.particle_qd.numpy()))

    local_builder = _make_mpm_particle_builder()
    multiworld_builder = newton.ModelBuilder(up_axis=newton.Axis.Y, gravity=(0.0, 0.0, 0.0))
    SolverImplicitMPM.register_custom_attributes(multiworld_builder)
    multiworld_builder.add_world(local_builder)
    multiworld_builder.add_world(local_builder)
    multiworld_model = multiworld_builder.finalize(device=device)
    for world, world_gravity in enumerate(world_gravities):
        multiworld_model.set_gravity(world_gravity, world=world)

    _, multiworld_state = _step_mpm(
        multiworld_model,
        _make_mpm_config(grid_type=grid_type, integration_scheme=integration_scheme, solver=solver),
    )
    starts = multiworld_model.particle_world_start.numpy()
    multiworld_q = multiworld_state.particle_q.numpy()
    multiworld_qd = multiworld_state.particle_qd.numpy()

    mean_velocities = []
    for world, (reference_q, reference_qd) in enumerate(reference_states):
        world_slice = slice(starts[world], starts[world + 1])
        world_q = multiworld_q[world_slice]
        world_qd = multiworld_qd[world_slice]
        np.testing.assert_allclose(world_q, reference_q, rtol=1.0e-5, atol=1.0e-6, equal_nan=False)
        np.testing.assert_allclose(world_qd, reference_qd, rtol=1.0e-5, atol=1.0e-6, equal_nan=False)
        mean_velocities.append(np.mean(world_qd, axis=0))

    mean_velocities = np.asarray(mean_velocities)
    np.testing.assert_array_equal(np.isfinite(mean_velocities), np.ones_like(mean_velocities, dtype=bool))
    np.testing.assert_array_less(np.full(2, 1.0e-3), np.abs(mean_velocities[:, 0]))
    np.testing.assert_array_equal(np.sign(mean_velocities[:, 0]), np.array((1.0, -1.0)))


def test_multiworld_dense_pic_matches_independent(test, device):
    """Verify multi-world dense PIC matches independent."""
    _run_multiworld_reference_case(device, grid_type="dense", integration_scheme="pic")


def test_multiworld_dense_gimp_matches_independent(test, device):
    """Verify multi-world dense GIMP matches independent."""
    _run_multiworld_reference_case(device, grid_type="dense", integration_scheme="gimp")


def test_multiworld_fixed_pic_matches_independent(test, device):
    """Verify multi-world fixed PIC matches independent."""
    _run_multiworld_reference_case(device, grid_type="fixed", integration_scheme="pic")


def test_multiworld_nonlinear_convergence_is_independent(test, device):
    """Preserve a world's converged state when another world needs more iterations or holds denser material."""
    spacing = 1.25e-3
    local_builder = newton.ModelBuilder()
    SolverImplicitMPM.register_custom_attributes(local_builder)
    local_builder.add_particle_grid(
        pos=wp.vec3(-3.5 * spacing, -3.5 * spacing, 0.5 * spacing),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0),
        dim_x=8,
        dim_y=8,
        dim_z=4,
        cell_x=spacing,
        cell_y=spacing,
        cell_z=spacing,
        mass=1000.0 * spacing**3,
        radius_mean=0.5 * spacing,
        jitter=0.0,
        custom_attributes={"mpm:young_modulus": 1.0e4},
    )
    empty_builder = newton.ModelBuilder()
    empty_builder.add_body(is_kinematic=True)
    builder = newton.ModelBuilder()
    SolverImplicitMPM.register_custom_attributes(builder)
    for world in (local_builder, empty_builder, local_builder):
        builder.add_world(world)
    builder.add_ground_plane()

    for mode in ("gs", "jacobi"):
        results = []
        for friction, density_scale in ((0.5, 1.0), (0.0, 8.0)):
            model = builder.finalize(device=device)
            starts = model.particle_world_start.numpy()
            material_friction = model.mpm.friction.numpy()
            material_friction[starts[2] : starts[3]] = friction
            model.mpm.friction.assign(material_friction)
            mass = model.particle_mass.numpy()
            mass[starts[2] : starts[3]] *= density_scale
            model.particle_mass.assign(mass)
            model.particle_inv_mass.assign(1.0 / mass)
            config = SolverImplicitMPM.Config(
                voxel_size=2.5e-3,
                grid_type="fixed",
                grid_padding=2,
                max_active_cell_count=256,
                separate_worlds=True,
                solver=mode,
            )
            solver, state = _step_mpm(model, config, step_count=8, dt=2.5e-3)
            arrays = _mpm_particle_state_arrays(state)
            arrays["particle_Jp"] = state.mpm.particle_Jp
            first_world = {name: array.numpy()[: starts[1]] for name, array in arrays.items()}
            scratch = solver._scratchpad
            for name, values, offsets in (
                ("grid_velocity", scratch.velocity_field.dof_values, scratch.velocity_environment_offsets),
                ("grid_stress", scratch.stress_field.dof_values, scratch.strain_environment_offsets),
                ("collider_impulse", scratch.impulse_field.dof_values, scratch.collider_environment_offsets),
            ):
                environment_offsets = offsets.numpy()
                test.assertEqual(environment_offsets[1], environment_offsets[2])
                test.assertTrue(np.isfinite(values.numpy()).all(), f"Non-finite {name}, including padding")
                first_world[name] = values.numpy()[: environment_offsets[1]]
            results.append((first_world, state.particle_q.numpy()[starts[2] : starts[3]]))

        with test.subTest(solver=mode):
            for name, reference in results[0][0].items():
                np.testing.assert_allclose(
                    results[1][0][name], reference, rtol=1.0e-6, atol=1.0e-8, equal_nan=False, err_msg=name
                )
            test.assertGreater(np.max(np.abs(results[1][1] - results[0][1])), 1.0e-4)
            test.assertGreater(np.linalg.norm(results[0][0]["collider_impulse"]), 1.0e-4)
            test.assertGreater(np.linalg.norm(results[0][0]["particle_stress"]), 1.0e-4)


def test_multiworld_mixed_compliance_is_independent(test, device):
    """Keep rigid world 0 bitwise invariant when world 1 enables elastic compliance."""
    spacing = 1.25e-3
    voxel_size = 2.5e-3
    soft = (("young_modulus", 1.0e4), ("viscosity", 1.5), ("yield_stress", 0.0), ("friction", 0.0))

    local = newton.ModelBuilder()
    SolverImplicitMPM.register_custom_attributes(local)
    local.add_particle_grid(
        pos=wp.vec3(-3.5 * spacing, -3.5 * spacing, 0.5 * spacing),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0),
        dim_x=8,
        dim_y=8,
        dim_z=4,
        cell_x=spacing,
        cell_y=spacing,
        cell_z=spacing,
        mass=1000.0 * spacing**3,
        radius_mean=0.5 * spacing,
        jitter=0.0,
    )
    scene = newton.ModelBuilder()
    SolverImplicitMPM.register_custom_attributes(scene)
    scene.replicate(local, 2)
    scene.add_ground_plane()

    def run(soften: bool, **config_kwargs):
        model = scene.finalize(device=device)
        if soften:
            worlds = model.particle_world.numpy()
            for name, value in soft:
                arr = getattr(model.mpm, name).numpy()
                arr[worlds == 1] = value
                getattr(model.mpm, name).assign(arr)
        config = SolverImplicitMPM.Config(voxel_size=voxel_size, separate_worlds=True, **config_kwargs)
        solver = SolverImplicitMPM(model, config)
        s0, s1 = model.state(), model.state()
        for _ in range(10):
            solver.step(s0, s1, None, None, 2.5e-3)
            s0, s1 = s1, s0
        return s0.particle_q.numpy().reshape(2, -1, 3)

    fixed_iter = {"tolerance": 1.0e-30, "max_iterations": 40}
    cases = [
        ("fixed_mixed_compliance", {"grid_type": "fixed", "grid_padding": 8, **fixed_iter}),
        ("fixed_default_tol", {"grid_type": "fixed", "grid_padding": 8}),
    ]
    if wp.get_device(device).is_cuda:
        cases.append(("sparse_mixed_compliance", {"grid_type": "sparse", **fixed_iter}))
        cases.append(("sparse_default_tol", {"grid_type": "sparse"}))
    for label, cfg in cases:
        with test.subTest(case=label):
            ref = run(False, **cfg)
            mod = run(True, **cfg)
            test.assertGreater(float(np.abs(ref[1] - mod[1]).max()), 1.0e-4)
            np.testing.assert_array_equal(mod[0], ref[0])


def _make_multiworld_fixed_outer_graph_case(device, max_active_cell_count=16):
    local_builder = _make_mpm_particle_builder(gravity=(0.0, 0.0, 0.0))
    builder = newton.ModelBuilder(up_axis=newton.Axis.Y, gravity=(0.0, 0.0, 0.0))
    SolverImplicitMPM.register_custom_attributes(builder)
    builder.add_world(local_builder)
    builder.add_world(local_builder)
    model = builder.finalize(device=device)

    world_starts = model.particle_world_start.numpy()
    initial_q = model.particle_q.numpy()
    initial_qd = np.zeros((model.particle_count, 3), dtype=np.float32)
    for world, translation in enumerate((1.0, -1.0)):
        world_slice = slice(world_starts[world], world_starts[world + 1])
        initial_qd[world_slice] = _compressive_shear_velocity(initial_q[world_slice], amplitude=4.0)
        initial_qd[world_slice, 0] += translation
    model.particle_qd.assign(initial_qd)

    config = _make_mpm_config(grid_type="fixed", integration_scheme="pic", solver="jacobi")
    config.grid_padding = 2
    config.max_active_cell_count = max_active_cell_count
    config.max_iterations = 5
    config.tolerance = 0.0
    config.transfer_scheme = "pic"

    solver = SolverImplicitMPM(model, config=config)
    return model, solver, model.state(), model.state(), world_starts


def _mpm_particle_state_arrays(state):
    return {
        "particle_q": state.particle_q,
        "particle_qd": state.particle_qd,
        "particle_qd_grad": state.mpm.particle_qd_grad,
        "particle_elastic_strain": state.mpm.particle_elastic_strain,
        "particle_stress": state.mpm.particle_stress,
    }


def _mpm_strain_field_arrays(solver):
    scratch = solver._scratchpad
    return {
        "stress": scratch.stress_field.dof_values,
        "elastic_strain_delta": scratch.elastic_strain_delta_field.dof_values,
        "plastic_strain_delta": scratch.plastic_strain_delta_field.dof_values,
    }


def test_multiworld_fixed_capped_jacobi_matches_uncapped(test, device):
    """Verify multi-world fixed capped jacobi matches uncapped."""
    _capped_model, capped_solver, capped_state_0, capped_state_1, _capped_world_starts = (
        _make_multiworld_fixed_outer_graph_case(device, max_active_cell_count=16)
    )
    _uncapped_model, uncapped_solver, uncapped_state_0, uncapped_state_1, _uncapped_world_starts = (
        _make_multiworld_fixed_outer_graph_case(device, max_active_cell_count=-1)
    )

    for solver in (capped_solver, uncapped_solver):
        solver._use_cuda_graph = False
        solver.max_iterations = 50

    dt = 0.02
    capped_solver.step(capped_state_0, capped_state_1, control=None, contacts=None, dt=dt)
    uncapped_solver.step(uncapped_state_0, uncapped_state_1, control=None, contacts=None, dt=dt)

    capped_arrays = _mpm_particle_state_arrays(capped_state_1)
    uncapped_arrays = _mpm_particle_state_arrays(uncapped_state_1)
    for name in capped_arrays:
        capped_values = capped_arrays[name].numpy()
        uncapped_values = uncapped_arrays[name].numpy()
        test.assertTrue(np.isfinite(capped_values).all(), f"{name} is non-finite with capped Jacobi")
        np.testing.assert_allclose(
            capped_values,
            uncapped_values,
            rtol=1.0e-5,
            atol=1.0e-6,
            equal_nan=False,
            err_msg=f"{name} differs between capped and uncapped Jacobi",
        )

    test.assertGreater(np.linalg.norm(capped_arrays["particle_qd_grad"].numpy()), 1.0e-5)
    test.assertGreater(np.linalg.norm(capped_arrays["particle_elastic_strain"].numpy()), 1.0e-5)
    test.assertGreater(np.linalg.norm(capped_arrays["particle_stress"].numpy()), 1.0e-5)

    strain_field_arrays = _mpm_strain_field_arrays(capped_solver)
    test.assertEqual(strain_field_arrays["stress"].shape[0], 16)
    for name, array in strain_field_arrays.items():
        test.assertTrue(np.isfinite(array.numpy()).all(), f"Padded {name} contains non-finite values")


def test_multiworld_fixed_outer_graph_matches_eager(test, device, convergence=False):
    """Verify multi-world fixed outer graph matches eager."""
    if (
        not device.is_cuda
        or not device.is_mempool_supported
        or not wp.is_mempool_enabled(device)
        or not wp.is_conditional_graph_supported()
    ):
        test.skipTest("Implicit MPM CUDA capture requires memory pools and conditional graphs.")

    eager_model, eager_solver, eager_state_0, eager_state_1, world_starts = _make_multiworld_fixed_outer_graph_case(
        device
    )
    captured_model, captured_solver, captured_state_0, captured_state_1, captured_world_starts = (
        _make_multiworld_fixed_outer_graph_case(device)
    )
    if convergence:
        for solver in (eager_solver, captured_solver):
            solver.max_iterations = 100
            solver.tolerance = 1.0e-4
    np.testing.assert_array_equal(captured_world_starts, world_starts)
    initial_q = eager_state_0.particle_q.numpy().copy()
    initial_qd_grad = eager_state_0.mpm.particle_qd_grad.numpy().copy()
    initial_elastic_strain = eager_state_0.mpm.particle_elastic_strain.numpy().copy()
    initial_stress = eager_state_0.mpm.particle_stress.numpy().copy()
    for world in range(eager_model.world_count - 1):
        world_q = initial_q[world_starts[world] : world_starts[world + 1]]
        next_world_q = initial_q[world_starts[world + 1] : world_starts[world + 2]]
        np.testing.assert_array_equal(world_q, next_world_q)

    initial_offsets = captured_solver._scratchpad.strain_environment_offsets.numpy().copy()
    dt = 0.02
    with wp.ScopedCapture(device=device, force_module_load=False) as capture:
        captured_solver.step(captured_state_0, captured_state_1, control=None, contacts=None, dt=dt)
        captured_solver.step(captured_state_1, captured_state_0, control=None, contacts=None, dt=dt)

    captured_offset_history = []
    for cycle in range(4):
        eager_solver.step(eager_state_0, eager_state_1, control=None, contacts=None, dt=dt)
        eager_solver.step(eager_state_1, eager_state_0, control=None, contacts=None, dt=dt)
        wp.capture_launch(capture.graph)

        captured_offset_history.append(captured_solver._scratchpad.strain_environment_offsets.numpy().copy())
        eager_arrays = _mpm_particle_state_arrays(eager_state_0)
        captured_arrays = _mpm_particle_state_arrays(captured_state_0)
        for name in eager_arrays:
            eager_values = eager_arrays[name].numpy()
            captured_values = captured_arrays[name].numpy()
            test.assertTrue(np.isfinite(eager_values).all(), f"{name} is non-finite after eager cycle {cycle}")
            test.assertTrue(np.isfinite(captured_values).all(), f"{name} is non-finite after captured cycle {cycle}")
            np.testing.assert_allclose(
                captured_values,
                eager_values,
                rtol=1.0e-5,
                atol=1.0e-6,
                equal_nan=False,
                err_msg=f"{name} differs after capture replay cycle {cycle}",
            )
        for name, array in _mpm_strain_field_arrays(captured_solver).items():
            test.assertTrue(
                np.isfinite(array.numpy()).all(), f"Padded {name} is non-finite after captured cycle {cycle}"
            )

    final_q = captured_state_0.particle_q.numpy()
    final_qd = captured_state_0.particle_qd.numpy()
    final_qd_grad = captured_state_0.mpm.particle_qd_grad.numpy()
    final_elastic_strain = captured_state_0.mpm.particle_elastic_strain.numpy()
    final_stress = captured_state_0.mpm.particle_stress.numpy()
    initial_voxels = np.floor(initial_q[:, 0] / captured_solver.voxel_size)
    final_voxels = np.floor(final_q[:, 0] / captured_solver.voxel_size)
    test.assertTrue(np.any(initial_voxels != final_voxels), "No particle crossed a voxel boundary")
    test.assertTrue(
        any(not np.array_equal(initial_offsets, offsets) for offsets in captured_offset_history),
        "Environment offsets did not change as particles crossed cells",
    )
    test.assertGreater(np.linalg.norm(final_qd_grad - initial_qd_grad), 1.0e-5)
    test.assertGreater(np.linalg.norm(final_elastic_strain - initial_elastic_strain), 1.0e-5)
    test.assertGreater(np.linalg.norm(final_stress - initial_stress), 1.0e-5)

    mean_displacements = []
    mean_velocities = []
    for world in range(captured_model.world_count):
        world_slice = slice(world_starts[world], world_starts[world + 1])
        mean_displacements.append(np.mean(final_q[world_slice, 0] - initial_q[world_slice, 0]))
        mean_velocities.append(np.mean(final_qd[world_slice, 0]))

    test.assertGreater(mean_displacements[0], 0.0)
    test.assertLess(mean_displacements[1], 0.0)
    test.assertGreater(mean_velocities[0], 0.0)
    test.assertLess(mean_velocities[1], 0.0)


def test_multiworld_sparse_pic_matches_independent(test, device):
    """Verify multi-world sparse PIC matches independent."""
    _run_multiworld_reference_case(device, grid_type="sparse", integration_scheme="pic")


def test_multiworld_sparse_gimp_matches_independent(test, device):
    """Verify multi-world sparse GIMP matches independent."""
    _run_multiworld_reference_case(device, grid_type="sparse", integration_scheme="gimp")


def test_multiworld_sparse_gs_identical_worlds(test, device):
    """Verify colored Gauss-Seidel sweeps identical sparse worlds in the same order."""
    local = newton.ModelBuilder(up_axis=newton.Axis.Z)
    SolverImplicitMPM.register_custom_attributes(local)
    local.add_particle_grid(
        pos=wp.vec3(-0.2, -0.2, 0.06),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.3, 0.1, -1.5),
        dim_x=8,
        dim_y=8,
        dim_z=6,
        cell_x=0.025,
        cell_y=0.025,
        cell_z=0.025,
        mass=0.025**3 * 1500.0,
        jitter=0.0,
        radius_mean=0.0125,
    )
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    SolverImplicitMPM.register_custom_attributes(builder)
    builder.add_world(local)
    builder.add_world(local)
    builder.add_ground_plane()
    model = builder.finalize(device=device)
    starts = model.particle_world_start.numpy()
    # P0 colors cells; continuous Q1 colors nodes of a capacity-sized rebuildable topology;
    # particle strain colors per-cell point blocks indexed in the quadrature's domain order.
    for strain_basis in ("P0", "Q1", "pic8"):
        with test.subTest(strain_basis=strain_basis):
            config = SolverImplicitMPM.Config(
                voxel_size=0.05,
                grid_type="sparse",
                strain_basis=strain_basis,
                solver="gs",
                max_iterations=50,
                tolerance=1.0e-6,
                separate_worlds=True,
                max_active_cell_count=1024,
            )
            _, state = _step_mpm(model, config, step_count=20, dt=1.0 / 240.0)
            q = state.particle_q.numpy()
            np.testing.assert_allclose(q[starts[0] : starts[1]], q[starts[1] : starts[2]], atol=1.0e-6)


def test_small_iteration_budget_holds_ground(test, device):
    """Run every requested iteration, including budgets below one residual-check batch."""
    spacing = 0.025
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    SolverImplicitMPM.register_custom_attributes(builder)
    builder.add_particle_grid(
        pos=wp.vec3(0.0, 0.0, 0.5 * spacing),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0),
        dim_x=4,
        dim_y=4,
        dim_z=6,
        cell_x=spacing,
        cell_y=spacing,
        cell_z=spacing,
        mass=spacing**3 * 1000.0,
        jitter=0.0,
        radius_mean=0.5 * spacing,
        custom_attributes={"mpm:young_modulus": 1.0e5, "mpm:friction": 0.5},
    )
    builder.add_ground_plane()
    model = builder.finalize(device=device)
    config = SolverImplicitMPM.Config(
        grid_type="dense", voxel_size=2.0 * spacing, solver="jacobi", max_iterations=10, tolerance=0.0
    )
    _, state = _step_mpm(model, config, step_count=20, dt=1.0 / 120.0)
    test.assertGreater(state.particle_q.numpy()[:, 2].min(), -0.5 * spacing)


def test_unbinned_particles_keep_state(test, device):
    """Keep the state of particles without a grid cell: frozen on a rebuildable grid, or outside a fixed grid.

    Frozen particles inside grid cells keep their velocity as well.
    """
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    SolverImplicitMPM.register_custom_attributes(builder)
    for x in (-0.3, 0.3):
        builder.add_particle_grid(
            pos=wp.vec3(x, 0.0, 0.06),
            rot=wp.quat_identity(),
            vel=wp.vec3(0.0, 0.0, -1.5),
            dim_x=4,
            dim_y=4,
            dim_z=4,
            cell_x=0.025,
            cell_y=0.025,
            cell_z=0.025,
            mass=0.025**3 * 400.0,
            jitter=0.0,
            radius_mean=0.0125,
            custom_attributes={
                "mpm:young_modulus": 1.0e5,
                "mpm:hardening": 10.0,
                "mpm:friction": 0.3,
                "mpm:yield_pressure": 1.0e4,
                "mpm:yield_stress": 100.0,
            },
        )
    builder.add_ground_plane()
    model = builder.finalize(device=device)
    history = ("particle_Jp", "particle_elastic_strain", "particle_stress")
    active = int(newton.ParticleFlags.ACTIVE)
    initial_flags = model.particle_flags.numpy().copy()
    half = model.particle_count // 2
    for integration_scheme in ("pic", "gimp"):
        with test.subTest(grid_type="sparse", integration_scheme=integration_scheme):
            model.particle_flags.assign(initial_flags)
            config = SolverImplicitMPM.Config(
                voxel_size=0.05,
                grid_type="sparse",
                max_active_cell_count=256,
                integration_scheme=integration_scheme,
                max_iterations=50,
                tolerance=1.0e-6,
            )
            solver, state = _step_mpm(model, config, step_count=20, dt=1.0 / 240.0)
            frozen = initial_flags.copy()
            frozen[half:] &= ~active
            model.particle_flags.assign(frozen)
            solver.notify_model_changed(newton.ModelFlags.PARTICLE_PROPERTIES)
            before = {name: getattr(state.mpm, name).numpy()[half:].copy() for name in history}
            next_state = model.state()
            solver.step(state, next_state, None, None, 1.0 / 240.0)
            for name, values in before.items():
                np.testing.assert_array_equal(getattr(next_state.mpm, name).numpy()[half:], values)
            np.testing.assert_array_equal(next_state.particle_qd.numpy()[half:], state.particle_qd.numpy()[half:])

        with test.subTest(grid_type="dense", integration_scheme=integration_scheme):
            # Frozen particles interleaved with active ones share their cells; advection skips
            # them, so they keep their velocity.
            model.particle_flags.assign(initial_flags)
            config = SolverImplicitMPM.Config(
                voxel_size=0.05,
                grid_type="dense",
                integration_scheme=integration_scheme,
                max_iterations=50,
                tolerance=1.0e-6,
            )
            solver, state = _step_mpm(model, config, step_count=2, dt=1.0 / 240.0)
            frozen = initial_flags.copy()
            frozen[::2] &= ~active
            model.particle_flags.assign(frozen)
            solver.notify_model_changed(newton.ModelFlags.PARTICLE_PROPERTIES)
            velocity = state.particle_qd.numpy()[::2].copy()
            test.assertLess(velocity[:, 2].max(), -0.5)
            next_state = model.state()
            solver.step(state, next_state, None, None, 1.0 / 240.0)
            np.testing.assert_array_equal(next_state.particle_qd.numpy()[::2], velocity)

        with test.subTest(grid_type="fixed", integration_scheme=integration_scheme):
            # The unpadded grid stops above the ground, so falling material leaves it.
            model.particle_flags.assign(initial_flags)
            config = SolverImplicitMPM.Config(
                voxel_size=0.05,
                grid_type="fixed",
                integration_scheme=integration_scheme,
                max_iterations=50,
                tolerance=1.0e-6,
            )
            _, state = _step_mpm(model, config, step_count=30, dt=1.0 / 240.0)
            test.assertTrue(np.isfinite(state.particle_q.numpy()).all())
            test.assertGreater(np.linalg.det(state.mpm.particle_elastic_strain.numpy()).min(), 0.5)


def test_inactive_particles_keep_frames(test, device):
    """Keep the rendering frames of inactive particles, whose saved velocity gradient persists for reactivation."""
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    SolverImplicitMPM.register_custom_attributes(builder)
    builder.add_particle_grid(
        pos=wp.vec3(0.0, 0.0, 0.1),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0),
        dim_x=4,
        dim_y=4,
        dim_z=4,
        cell_x=0.025,
        cell_y=0.025,
        cell_z=0.025,
        mass=0.025**3 * 1000.0,
        jitter=0.0,
        radius_mean=0.0125,
    )
    model = builder.finalize(device=device)
    flags = model.particle_flags.numpy()
    flags[::2] &= ~int(newton.ParticleFlags.ACTIVE)
    model.particle_flags.assign(flags)

    solver = SolverImplicitMPM(model, SolverImplicitMPM.Config(voxel_size=0.05, grid_type="dense"))
    state_0 = model.state()
    state_1 = model.state()
    vel_grad = np.zeros((model.particle_count, 3, 3), dtype=np.float32)
    vel_grad[:, 0, 0] = 1.0
    state_0.mpm.particle_qd_grad.assign(vel_grad)
    solver.step(state_0, state_1, None, None, 0.1)
    solver.update_particle_frames(state_0, state_1, 0.1)

    np.testing.assert_array_equal(state_1.mpm.particle_qd_grad.numpy()[::2], vel_grad[::2])
    np.testing.assert_array_equal(
        state_1.mpm.particle_transform.numpy()[::2], state_0.mpm.particle_transform.numpy()[::2]
    )
    np.testing.assert_array_equal(
        state_1.mpm.particle_transform.numpy()[::2], np.broadcast_to(np.eye(3), (model.particle_count // 2, 3, 3))
    )

    # With no active particles the dense grid still needs valid bounds.
    model.particle_flags.zero_()
    solver.notify_model_changed(newton.ModelFlags.PARTICLE_PROPERTIES)
    solver.step(state_0, state_1, None, None, 0.1)
    test.assertEqual(state_1.velocity_field.space.geometry.cell_count(), 1)
    np.testing.assert_array_equal(state_1.particle_q.numpy(), state_0.particle_q.numpy())
    if wp.get_device(device).is_cuda:
        with test.assertRaisesRegex(ValueError, "initial bounds"):
            SolverImplicitMPM(model, SolverImplicitMPM.Config(grid_type="fixed"))


def test_capped_pic_strain_grid_types(test, device):
    """Run capped particle strain on dense and fixed grids, whose partitions omit capped nodes."""
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    SolverImplicitMPM.register_custom_attributes(builder)
    builder.add_particle_grid(
        pos=wp.vec3(-0.2, -0.2, 0.06),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.3, 0.1, -1.5),
        dim_x=8,
        dim_y=8,
        dim_z=6,
        cell_x=0.025,
        cell_y=0.025,
        cell_z=0.025,
        mass=0.025**3 * 1500.0,
        jitter=0.0,
        radius_mean=0.0125,
    )
    builder.add_ground_plane()
    model = builder.finalize(device=device)
    positions = []
    for grid_type, padding in (("dense", 0), ("fixed", 8)):
        config = SolverImplicitMPM.Config(
            voxel_size=0.05,
            grid_type=grid_type,
            grid_padding=padding,
            strain_basis="pic8",
            solver="jacobi",
            max_iterations=50,
            tolerance=1.0e-6,
        )
        _, state = _step_mpm(model, config, step_count=10, dt=1.0 / 240.0)
        positions.append(state.particle_q.numpy())
    test.assertTrue(np.isfinite(positions[0]).all())
    np.testing.assert_allclose(positions[0], positions[1], atol=1.0e-5)


def test_multiworld_sparse_empty_worlds_padding_matches_independent(test, device):
    """Verify multi-world sparse empty worlds padding matches independent."""
    populated_worlds = (1, 3)
    world_gravities = ((3.0, -2.0, 0.0), (-5.0, 1.0, 0.0))
    reference_states = []

    for world_gravity in world_gravities:
        reference_model = _make_mpm_particle_builder().finalize(device=device)
        reference_model.set_gravity(world_gravity)
        reference_config = _make_mpm_config(grid_type="sparse", integration_scheme="pic")
        reference_config.grid_padding = 1
        _, reference_state = _step_mpm(reference_model, reference_config)
        reference_states.append((reference_state.particle_q.numpy(), reference_state.particle_qd.numpy()))

    local_builder = _make_mpm_particle_builder()
    empty_builder = newton.ModelBuilder(up_axis=newton.Axis.Y, gravity=(0.0, 0.0, 0.0))
    empty_builder.add_body(is_kinematic=True, label="empty_world_marker")
    multiworld_builder = newton.ModelBuilder(up_axis=newton.Axis.Y, gravity=(0.0, 0.0, 0.0))
    SolverImplicitMPM.register_custom_attributes(multiworld_builder)
    for world_builder in (empty_builder, local_builder, empty_builder, local_builder, empty_builder):
        multiworld_builder.add_world(world_builder)

    multiworld_model = multiworld_builder.finalize(device=device)
    for world, world_gravity in zip(populated_worlds, world_gravities, strict=True):
        multiworld_model.set_gravity(world_gravity, world=world)

    starts = multiworld_model.particle_world_start.numpy()
    particles_per_world = reference_states[0][0].shape[0]
    for world in (0, 2, 4):
        test.assertEqual(starts[world], starts[world + 1])
    for world in populated_worlds:
        test.assertEqual(starts[world + 1] - starts[world], particles_per_world)

    multiworld_config = _make_mpm_config(grid_type="sparse", integration_scheme="pic")
    multiworld_config.grid_padding = 1
    _, multiworld_state = _step_mpm(multiworld_model, multiworld_config)
    multiworld_q = multiworld_state.particle_q.numpy()
    multiworld_qd = multiworld_state.particle_qd.numpy()

    mean_velocities = []
    for world, (reference_q, reference_qd) in zip(populated_worlds, reference_states, strict=True):
        world_slice = slice(starts[world], starts[world + 1])
        world_q = multiworld_q[world_slice]
        world_qd = multiworld_qd[world_slice]
        np.testing.assert_array_equal(np.isfinite(world_q), np.ones_like(world_q, dtype=bool))
        np.testing.assert_array_equal(np.isfinite(world_qd), np.ones_like(world_qd, dtype=bool))
        np.testing.assert_allclose(world_q, reference_q, rtol=1.0e-5, atol=1.0e-6, equal_nan=False)
        np.testing.assert_allclose(world_qd, reference_qd, rtol=1.0e-5, atol=1.0e-6, equal_nan=False)
        mean_velocities.append(np.mean(world_qd, axis=0))

    mean_velocities = np.asarray(mean_velocities)
    np.testing.assert_array_less(np.full(2, 1.0e-3), np.abs(mean_velocities[:, 0]))
    np.testing.assert_array_equal(np.sign(mean_velocities[:, 0]), np.array((1.0, -1.0)))


def test_multiworld_isolation_is_opt_in(test, device):
    """Verify multi-world isolation is opt in."""
    config = SolverImplicitMPM.Config()
    test.assertFalse(config.separate_worlds)


def test_empty_particle_model_rejected(test, device):
    """Verify empty particle model rejected."""
    builder = newton.ModelBuilder(up_axis=newton.Axis.Y, gravity=(0.0, -9.81, 0.0))
    SolverImplicitMPM.register_custom_attributes(builder)
    builder.add_world(newton.ModelBuilder(up_axis=newton.Axis.Y, gravity=(0.0, -9.81, 0.0)))
    builder.add_world(newton.ModelBuilder(up_axis=newton.Axis.Y, gravity=(0.0, -9.81, 0.0)))
    model = builder.finalize(device=device)

    with test.assertRaisesRegex(ValueError, "at least one particle"):
        SolverImplicitMPM(model, _make_mpm_config())


def test_multiworld_global_particles_rejected(test, device):
    """Verify multi-world global particles rejected."""
    builder = _make_mpm_particle_builder()
    local = _make_mpm_particle_builder()
    builder.add_world(local)
    builder.add_world(local)
    model = builder.finalize(device=device)

    with test.assertRaisesRegex(ValueError, "global MPM particles"):
        SolverImplicitMPM(model, _make_mpm_config())


def test_particle_force_input(test, device):
    """Verify ``state.particle_f`` accelerates active particles like gravity does."""
    dt = 0.01
    force = 0.5
    model = _make_mpm_particle_builder(gravity=(0.0, 0.0, 0.0)).finalize(device=device)
    config = _make_mpm_config()
    solver = SolverImplicitMPM(model, config=config)

    state_0 = model.state()
    state_1 = model.state()
    solver.step(state_0, state_1, control=None, contacts=None, dt=dt)
    np.testing.assert_allclose(state_1.particle_qd.numpy(), 0.0, atol=1.0e-6)

    state_0.particle_f.fill_(wp.vec3(force, 0.0, 0.0))
    solver.step(state_0, state_1, control=None, contacts=None, dt=dt)
    expected_vx = dt * force / 0.01
    np.testing.assert_allclose(state_1.particle_qd.numpy()[:, 0], expected_vx, rtol=5.0e-3)
    np.testing.assert_allclose(state_1.particle_qd.numpy()[:, 1:], 0.0, atol=1.0e-5)


def test_shape_adhesion_attribute(test, device):
    """Verify per-shape ``mpm:collider_*`` attributes reach the collider material table."""
    builder = _make_mpm_particle_builder()
    shape_attributes = (
        (-1.0, {"mpm:collider_adhesion": 0.0}),
        (1.0, {"mpm:collider_adhesion": 250.0, "mpm:collider_projection_threshold": 0.02, "mpm:collider_margin": 0.03}),
        # Zero is a value, any negative one selects the fallback.
        (3.0, {"mpm:collider_margin": 0.0, "mpm:collider_friction": 0.0, "mpm:collider_projection_threshold": 0.0}),
        (5.0, {"mpm:collider_margin": -2.0, "mpm:collider_friction": -2.0, "mpm:collider_projection_threshold": -2.0}),
    )
    for x, attributes in shape_attributes:
        builder.add_shape_box(
            -1,
            xform=wp.transform(wp.vec3(x, -1.0, 0.0), wp.quat_identity()),
            hx=0.5,
            hy=0.5,
            hz=0.5,
            cfg=newton.ModelBuilder.ShapeConfig(margin=0.011, mu=0.7),
            custom_attributes=attributes,
        )
    model = builder.finalize(device=device)
    solver = SolverImplicitMPM(model, _make_mpm_config())

    np.testing.assert_allclose(solver.collider_materials(0)["margin"].numpy(), [0.011, 0.03, 0.0, 0.011])
    np.testing.assert_allclose(model.shape_margin.numpy(), [0.011] * 4)
    np.testing.assert_allclose(solver.collider_materials(0)["friction"].numpy(), [0.7, 0.7, 0.0, 0.7], rtol=1.0e-6)
    np.testing.assert_allclose(solver.collider_materials(0)["adhesion"].numpy(), [0.0, 250.0, 0.0, 0.0])

    # a negative (default) threshold keeps the solver default, a set one is used as is
    threshold = solver.collider_materials(0)["projection_threshold"].numpy()
    default_threshold = 0.01 * solver.voxel_size
    np.testing.assert_allclose(threshold, [default_threshold, 0.02, 0.0, default_threshold], rtol=1.0e-5)

    # Explicit per-collider values override shape attributes.
    solver.setup_collider(collider_adhesion=[10.0], collider_margins=[0.05], collider_body_ids=[-1])
    np.testing.assert_allclose(solver.collider_materials(0)["adhesion"].numpy(), 10.0)
    np.testing.assert_allclose(solver.collider_materials(0)["margin"].numpy(), 0.05)

    # particles hanging under a collider fall more slowly when it is adhesive;
    # the iteration budget covers a full batch of the non-graph solver loop
    config = _make_mpm_config()
    config.max_iterations = 50
    mean_vy = []
    for adhesion in (0.0, 1.0e3):
        builder = _make_mpm_particle_builder()
        builder.add_shape_box(
            -1,
            xform=wp.transform(wp.vec3(0.05, 0.6, 0.05), wp.quat_identity()),
            hx=0.5,
            hy=0.5,
            hz=0.5,
            custom_attributes={"mpm:collider_adhesion": adhesion},
        )
        model = builder.finalize(device=device)
        solver = SolverImplicitMPM(model, config)
        state_0, state_1 = model.state(), model.state()
        for _ in range(10):
            solver.step(state_0, state_1, control=None, contacts=None, dt=0.01)
            state_0, state_1 = state_1, state_0
        mean_vy.append(state_0.particle_qd.numpy()[:, 1].mean())
    test.assertGreater(mean_vy[1], mean_vy[0] + 0.1)


@requires("scipy")
def test_convex_hull_collider_matches_mesh_collider(test, device):
    """Verify a convex-hull shape collides by the hull of its vertices, like that hull typed as a triangle mesh."""
    box = newton.Mesh.create_box(
        0.5, 0.5, 0.5, duplicate_vertices=False, compute_normals=False, compute_uvs=False, compute_inertia=False
    )
    # same vertices with a single triangle: the hull is still the box
    incomplete = newton.Mesh(box.vertices, box.indices[:3], compute_inertia=False)
    config = _make_mpm_config()
    config.max_iterations = 50

    def run(add_collider, mesh=box):
        # particles resting on the top face of a static box, released under gravity
        builder = _make_mpm_particle_builder()
        if add_collider is not None:
            add_collider(builder, -1, xform=wp.transform(wp.vec3(0.05, -0.5, 0.05), wp.quat_identity()), mesh=mesh)
        model = builder.finalize(device=device)
        solver, state = _step_mpm(model, config, step_count=10)
        meshes = [mesh for mesh in solver._mpm_model._collider_meshes if mesh is not None]
        return meshes, state.particle_q.numpy(), state.particle_qd.numpy()

    mesh_colliders, mesh_q, mesh_qd = run(newton.ModelBuilder.add_shape_mesh)
    hull_colliders, hull_q, hull_qd = run(newton.ModelBuilder.add_shape_convex_hull)
    partial_colliders, partial_q, partial_qd = run(newton.ModelBuilder.add_shape_convex_hull, incomplete)
    _, _, free_qd = run(None)

    test.assertEqual(len(mesh_colliders), 1)
    for colliders, q, qd in ((hull_colliders, hull_q, hull_qd), (partial_colliders, partial_q, partial_qd)):
        test.assertEqual(len(colliders), 1)
        # the hull has the 8 corners and 12 triangles of the box, whatever the source triangles are
        test.assertEqual(colliders[0].points.shape[0], 8)
        test.assertEqual(colliders[0].indices.shape[0], 36)
        np.testing.assert_allclose(q, mesh_q, rtol=0.0, atol=1.0e-5)
        np.testing.assert_allclose(qd, mesh_qd, rtol=0.0, atol=1.0e-5)
    # the collider holds the particles, so the comparison above is not one of two free falls
    test.assertGreater(mesh_qd[:, 1].mean(), free_qd[:, 1].mean() + 0.1)


def test_collider_face_materials(test, device):
    """Verify per-face material views of a mesh collider are writable and queried by the SDF."""
    model = _make_mpm_particle_builder().finalize(device=device)
    solver = SolverImplicitMPM(model, _make_mpm_config())
    mesh = _make_box_collider_mesh(device)
    solver.setup_collider(
        collider_meshes=[mesh],
        collider_friction=[0.3],
        collider_adhesion=[5.0],
        collider_material_counts=[2],
    )

    first = solver._mpm_model.collider_material_ranges[0][0]
    faces = solver.collider_face_materials(0)
    test.assertEqual(faces.shape[0], mesh.indices.shape[0] // 3)
    np.testing.assert_array_equal(faces.numpy(), 0)

    materials = solver.collider_materials(0)
    np.testing.assert_allclose(materials["friction"].numpy(), [0.3, 0.3])
    test.assertEqual(materials["margin"].shape[0], 2)
    materials["adhesion"].assign(np.array([5.0, 90.0], dtype=np.float32))

    solver._mpm_model.collider.query_max_dist = 1.0
    positions = wp.array([wp.vec3(0.0, 0.55, 0.0)], dtype=wp.vec3, device=device)

    def query_material():
        outputs = [wp.zeros(1, dtype=dtype, device=device) for dtype in (int, int, float, float, float)]
        wp.launch(
            _query_collision_sdf,
            dim=1,
            inputs=[
                positions,
                wp.array([_ALL_COLLIDER_WORLDS], dtype=int, device=device),
                solver._mpm_model.collider,
                None,
                None,
                None,
                *outputs,
            ],
            device=device,
        )
        return outputs[1].numpy()[0], outputs[3].numpy()[0]

    # a point above the box sees the material of the face below it
    test.assertEqual(query_material(), (first, 5.0))
    faces.fill_(1)
    material_id, adhesion = query_material()
    test.assertEqual(material_id, first + 1)
    test.assertAlmostEqual(adhesion, 90.0, places=4)

    # out-of-range indices are clamped to the collider's own materials
    faces.fill_(99)
    test.assertEqual(query_material()[0], first + 1)
    faces.fill_(-3)
    test.assertEqual(query_material()[0], first)

    with test.assertRaises(ValueError):
        solver.setup_collider(collider_meshes=[mesh], collider_material_counts=[0])

    # shape-based collider: max(shape count, requested count) materials
    shape_model = _make_mpm_particle_builder()
    for x, friction_mode in (
        (-1.0, newton.ShapeFrictionMode.NONE),
        (1.0, newton.ShapeFrictionMode.SLIDING),
        (3.0, newton.ShapeFrictionMode.NONE),
    ):
        shape_model.add_shape_box(
            -1,
            xform=wp.transform(wp.vec3(x, -1.0, 0.0), wp.quat_identity()),
            hx=0.5,
            hy=0.5,
            hz=0.5,
            cfg=newton.ModelBuilder.ShapeConfig(mu=0.7, friction_mode=friction_mode),
            custom_attributes={"mpm:collider_friction": 0.4} if x < 0.0 else {},
        )
    shape_solver = SolverImplicitMPM(shape_model.finalize(device=device), _make_mpm_config())
    test.assertEqual(shape_solver.collider_materials(0)["adhesion"].shape[0], 3)
    # MPM friction overrides even a frictionless shape; unset values retain rigid friction.
    np.testing.assert_allclose(shape_solver.collider_materials(0)["friction"].numpy(), [0.4, 0.7, 0.0], rtol=1.0e-6)
    shape_solver.setup_collider(collider_body_ids=[-1], collider_adhesion=[7.0], collider_material_counts=[1])
    test.assertEqual(shape_solver.collider_materials(0)["adhesion"].shape[0], 3)
    shape_solver.setup_collider(collider_body_ids=[-1], collider_adhesion=[7.0], collider_material_counts=[4])
    test.assertEqual(shape_solver.collider_materials(0)["adhesion"].shape[0], 4)
    face_ids = np.unique(shape_solver.collider_face_materials(0).numpy())
    np.testing.assert_array_equal(face_ids, [0, 1, 2])
    np.testing.assert_allclose(shape_solver.collider_materials(0)["adhesion"].numpy(), 7.0)
    # An explicit collider friction replaces the shape values, including the frictionless one
    shape_solver.setup_collider(collider_body_ids=[-1], collider_friction=[0.3])
    np.testing.assert_allclose(shape_solver.collider_materials(0)["friction"].numpy(), 0.3, rtol=1.0e-6)


def test_point_warmstart_unbinned_particles(test, device):
    """Preserve particle history and zero unused point nodes during warm starts."""
    with wp.ScopedDevice(device):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        SolverImplicitMPM.register_custom_attributes(builder)
        # Reverse the active particles' cell order and park the last two outside active cells.
        for i, x in enumerate((0.125, 0.025, 0.325, 0.425)):
            builder.add_particle(
                pos=(x, 0.025, 0.025),
                vel=(0.0, 0.0, 0.0),
                mass=0.01,
                radius=0.025,
                flags=newton.ParticleFlags.ACTIVE if i < 2 else 0,
            )
        model = builder.finalize(device=device)
        config = _make_mpm_config(grid_type="fixed")
        config.separate_worlds = False
        config.grid_padding = 1
        config.max_active_cell_count = 2
        config.collider_basis = "pic2"
        config.strain_basis = "pic2"
        config.warmstart_mode = "particles"
        solver, _ = _step_mpm(model, config, step_count=2)
        scratch = solver._scratchpad
        history = solver._last_step_data
        pic = scratch.collision_pic
        fields = (
            ("impulse", scratch.impulse_field, history.ws_impulse_field),
            ("stress", scratch.stress_field, history.ws_stress_field),
        )
        references = []
        for name, field, saved in fields:
            space_nodes = field.space_partition.space_node_indices().numpy()
            particles = pic.cell_particle_indices.numpy()[space_nodes]
            valid = particles >= 0
            test.assertEqual(np.count_nonzero(valid), 2)
            test.assertEqual(np.count_nonzero(~valid), 2)
            np.testing.assert_array_equal(np.sort(particles[valid]), [0, 1])
            values = (
                np.arange(saved.dof_values.numpy().size, dtype=np.float32).reshape(saved.dof_values.numpy().shape) + 1.0
            )
            saved.dof_values.assign(values)
            field.dof_values.fill_(field.dof_values.dtype(-7.0))
            references.append((name, field, saved, particles, valid, values))

        solver._warmstart_fields(history, scratch, pic)
        for name, field, _saved, particles, valid, values in references:
            with test.subTest(field=name, transfer="gather"):
                expected = np.zeros_like(field.dof_values.numpy())
                expected[valid] = values[particles[valid]]
                np.testing.assert_array_equal(field.dof_values.numpy(), expected)
            # Poison unused slots too: scatter must not write them to the last particle.
            field.dof_values.fill_(field.dof_values.dtype(42.0))

        solver._save_for_next_warmstart(scratch, pic, history)
        for name, _field, saved, particles, valid, values in references:
            with test.subTest(field=name, transfer="scatter"):
                expected = values.copy()
                expected[particles[valid]] = 42.0
                np.testing.assert_array_equal(saved.dof_values.numpy(), expected)


def test_single_world_global_particles_supported(test, device):
    """Verify single world global particles supported."""
    initial_plastic_volume_strain = 0.975
    model = _make_mpm_particle_builder(initial_plastic_volume_strain=initial_plastic_volume_strain).finalize(
        device=device
    )
    config = _make_mpm_config()
    config.collider_basis = "pic"
    config.strain_basis = "pic"
    config.warmstart_mode = "particles"
    solver, state = _step_mpm(model, config, step_count=1)
    test.assertTrue(np.isfinite(state.particle_q.numpy()).all())
    np.testing.assert_array_equal(model.particle_world.numpy(), -1)
    test.assertTrue(np.all(state.particle_qd.numpy()[:, 1] < 0.0))

    impulse = solver._last_step_data.ws_impulse_field.dof_values
    stress = solver._last_step_data.ws_stress_field.dof_values
    impulse_values = np.ones((model.particle_count, 3), dtype=np.float32)
    stress_values = np.ones((model.particle_count, 6), dtype=np.float32)
    impulse.assign(impulse_values)
    stress.assign(stress_values)
    state.mpm.particle_Jp.fill_(2.0)
    solver.reset(state, world_mask=wp.array((True, False), dtype=wp.bool, device=device))
    np.testing.assert_array_equal(state.mpm.particle_Jp.numpy(), 2.0)
    np.testing.assert_array_equal(impulse.numpy(), impulse_values)
    np.testing.assert_array_equal(stress.numpy(), stress_values)

    solver.reset(state, world_mask=wp.array((False, True), dtype=wp.bool, device=device))
    np.testing.assert_array_equal(
        state.mpm.particle_Jp.numpy(),
        np.full(model.particle_count, initial_plastic_volume_strain, dtype=np.float32),
    )
    np.testing.assert_array_equal(impulse.numpy(), np.zeros_like(impulse_values))
    np.testing.assert_array_equal(stress.numpy(), np.zeros_like(stress_values))


def test_multiworld_default_shared_grid_accepts_global_particles(test, device):
    """Verify multi-world default shared grid accepts global particles."""
    builder = _make_mpm_particle_builder()
    local = _make_mpm_particle_builder()
    builder.add_world(local)
    builder.add_world(local)
    model = builder.finalize(device=device)
    initial_q = model.particle_q.numpy()
    config = _make_mpm_config()
    config.separate_worlds = SolverImplicitMPM.Config().separate_worlds
    test.assertFalse(config.separate_worlds)
    _solver, state = _step_mpm(model, config, step_count=1)
    particle_q = state.particle_q.numpy()
    particle_qd = state.particle_qd.numpy()
    particle_world = model.particle_world.numpy()
    test.assertTrue(np.isfinite(particle_q).all())
    test.assertFalse(np.array_equal(particle_q, initial_q))
    for world in range(-1, model.world_count):
        world_qd = particle_qd[particle_world == world]
        test.assertGreater(world_qd.shape[0], 0)
        test.assertTrue(np.all(world_qd[:, 1] < 0.0))


def test_multiworld_invalid_particle_world_rejected(test, device):
    """Verify multi-world invalid particle world rejected."""
    builder = newton.ModelBuilder(up_axis=newton.Axis.Y, gravity=(0.0, -9.81, 0.0))
    SolverImplicitMPM.register_custom_attributes(builder)
    local = _make_mpm_particle_builder()
    builder.add_world(local)
    builder.add_world(local)
    model = builder.finalize(device=device)
    particle_world = model.particle_world.numpy()

    for invalid_world in (-2, model.world_count):
        invalid_particle_world = particle_world.copy()
        invalid_particle_world[0] = invalid_world
        model.particle_world.assign(invalid_particle_world)
        with test.subTest(invalid_world=invalid_world):
            with test.assertRaisesRegex(ValueError, "invalid MPM particle world IDs"):
                SolverImplicitMPM(model, _make_mpm_config())


def test_multiworld_shared_grid_couples_worlds(test, device):
    """Verify multi-world shared grid couples worlds."""

    def run(separate_worlds):
        local = _make_mpm_particle_builder(gravity=(0.0, 0.0, 0.0))
        builder = newton.ModelBuilder(up_axis=newton.Axis.Y, gravity=(0.0, 0.0, 0.0))
        SolverImplicitMPM.register_custom_attributes(builder)
        builder.add_world(local)
        builder.add_world(local)
        model = builder.finalize(device=device)
        model.set_gravity((3.0, 0.0, 0.0), world=0)
        model.set_gravity((-3.0, 0.0, 0.0), world=1)

        config = _make_mpm_config()
        config.separate_worlds = separate_worlds
        _, state = _step_mpm(model, config, step_count=1)
        starts = model.particle_world_start.numpy()
        velocities = state.particle_qd.numpy()
        return np.asarray(
            [np.mean(velocities[starts[world] : starts[world + 1]], axis=0) for world in range(model.world_count)]
        )

    isolated_velocity = run(separate_worlds=True)
    shared_velocity = run(separate_worlds=False)

    test.assertGreater(isolated_velocity[0, 0], 1.0e-3)
    test.assertLess(isolated_velocity[1, 0], -1.0e-3)
    np.testing.assert_allclose(shared_velocity, 0.0, rtol=0.0, atol=1.0e-6)


def test_multiworld_collider_world_validation(test, device):
    """Verify multi-world collider world validation."""
    model = _make_two_world_particle_model(device)
    solver = SolverImplicitMPM(model, _make_mpm_config())
    mesh = _make_box_collider_mesh(device)
    collider = solver._mpm_model.collider

    test.assertEqual(collider.collider_world.shape[0], 0)
    test.assertEqual(collider.collider_face_offset.shape[0], 0)
    test.assertEqual(collider.world_collider_ids.shape[0], 0)
    np.testing.assert_array_equal(collider.world_collider_offsets.numpy(), np.zeros(model.world_count + 1))

    solver.setup_collider(collider_meshes=[mesh])
    np.testing.assert_array_equal(collider.collider_world.numpy(), np.array((-1,)))

    with test.assertRaisesRegex(ValueError, "collider world ID"):
        solver.setup_collider(collider_meshes=[mesh], collider_world_ids=[model.world_count])

    with test.assertRaisesRegex(ValueError, "collider_world_ids"):
        solver.setup_collider(collider_meshes=[mesh], collider_world_ids=[])

    meshes = [_make_box_collider_mesh(device, half_extent=scale) for scale in (0.25, 0.5, 0.75)]
    solver.setup_collider(collider_meshes=meshes, collider_world_ids=[1, -1, 0])

    np.testing.assert_array_equal(collider.collider_world.numpy(), np.array((1, -1, 0)))
    np.testing.assert_array_equal(collider.world_collider_ids.numpy(), np.array((1, 2, 1, 0)))
    np.testing.assert_array_equal(collider.world_collider_offsets.numpy(), np.array((0, 2, 4)))
    np.testing.assert_array_equal(collider.collider_body_index.numpy(), np.array((-1, -1, -1)))

    face_counts = [mesh.indices.shape[0] // 3 for mesh in meshes]
    expected_face_offsets = np.cumsum((0, *face_counts[:-1]))
    np.testing.assert_array_equal(collider.collider_face_offset.numpy(), expected_face_offsets)


def test_multiworld_collision_sdf_filters_stable_colliders(test, device):
    """Verify multi-world collision SDF filters stable colliders."""
    model = _make_two_world_particle_model(device)
    solver = SolverImplicitMPM(model, _make_mpm_config())
    meshes = [
        _make_box_collider_mesh(device, half_extent=0.25),
        _make_box_collider_mesh(device, half_extent=0.25, center=(3.0, 0.0, 0.0)),
        _make_box_collider_mesh(device, half_extent=0.25),
    ]
    solver.setup_collider(
        collider_meshes=meshes,
        collider_world_ids=[1, -1, 0],
        collider_friction=[0.1, 0.2, 0.3],
        collider_adhesion=[10.0, 20.0, 30.0],
        collider_projection_threshold=[0.01, 0.02, 0.03],
    )
    collider = solver._mpm_model.collider
    collider.query_max_dist = 1.0

    positions = wp.array(
        ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (3.0, 0.0, 0.0), (3.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        dtype=wp.vec3,
        device=device,
    )
    environment_indices = wp.array((0, 1, 0, 1, _ALL_COLLIDER_WORLDS), dtype=int, device=device)
    collider_ids = wp.empty(5, dtype=int, device=device)
    material_ids = wp.empty(5, dtype=int, device=device)
    friction = wp.empty(5, dtype=float, device=device)
    adhesion = wp.empty(5, dtype=float, device=device)
    projection_threshold = wp.empty(5, dtype=float, device=device)
    state = model.state()

    wp.launch(
        _query_collision_sdf,
        dim=5,
        inputs=[
            positions,
            environment_indices,
            collider,
            state.body_q,
            state.body_qd,
            None,
            collider_ids,
            material_ids,
            friction,
            adhesion,
            projection_threshold,
        ],
        device=device,
    )

    np.testing.assert_array_equal(collider_ids.numpy(), np.array((2, 0, 1, 1, 0)))
    np.testing.assert_array_equal(material_ids.numpy(), np.array((3, 1, 2, 2, 1)))
    np.testing.assert_allclose(friction.numpy(), np.array((0.3, 0.1, 0.2, 0.2, 0.1)))
    np.testing.assert_allclose(adhesion.numpy(), np.array((30.0, 10.0, 20.0, 20.0, 10.0)))
    np.testing.assert_allclose(projection_threshold.numpy(), np.array((0.03, 0.01, 0.02, 0.02, 0.01)))


def test_multiworld_rasterize_collider_node_environments(test, device):
    """Verify multi-world rasterize collider node environments."""
    builder = newton.ModelBuilder(up_axis=newton.Axis.Y, gravity=(0.0, 0.0, 0.0))
    SolverImplicitMPM.register_custom_attributes(builder)
    local_builder = _make_mpm_particle_builder(gravity=(0.0, 0.0, 0.0))
    for _ in range(3):
        builder.add_world(local_builder)
    model = builder.finalize(device=device)
    solver = SolverImplicitMPM(model, _make_mpm_config())
    solver.setup_collider(
        collider_meshes=[
            _make_box_collider_mesh(device, half_extent=0.25),
            _make_box_collider_mesh(device, half_extent=0.25, center=(3.0, 0.0, 0.0)),
        ],
        collider_world_ids=[0, -1],
    )
    collider = solver._mpm_model.collider
    collider.query_max_dist = 1.0

    node_positions = wp.array(
        ((0.0, 0.0, 0.0), (3.0, 0.0, 0.0), (0.0, 0.0, 0.0), (3.0, 0.0, 0.0)),
        dtype=wp.vec3,
        device=device,
    )
    node_environment_offsets = wp.array((0, 2, 2, 4), dtype=int, device=device)
    node_volumes = wp.ones(4, dtype=float, device=device)
    collider_sdf = wp.empty(4, dtype=float, device=device)
    collider_velocity = wp.empty(4, dtype=wp.vec3, device=device)
    collider_normals = wp.empty(4, dtype=wp.vec3, device=device)
    collider_friction = wp.empty(4, dtype=float, device=device)
    collider_adhesion = wp.empty(4, dtype=float, device=device)
    collider_ids = wp.empty(4, dtype=int, device=device)
    state = model.state()

    wp.launch(
        rasterize_collider_kernel,
        dim=4,
        inputs=[
            collider,
            state.body_q,
            state.body_qd,
            None,
            0.1,
            0.0,
            False,
            0.0,
            0.01,
            node_positions,
            node_environment_offsets,
            node_volumes,
            None,
            collider_sdf,
            collider_velocity,
            collider_normals,
            collider_friction,
            collider_adhesion,
            collider_ids,
        ],
        device=device,
    )

    np.testing.assert_array_equal(collider_ids.numpy(), np.array((0, 1, -1, 1)))
    test.assertLess(collider_sdf.numpy()[0], 0.0)
    test.assertLess(collider_sdf.numpy()[1], 0.0)
    test.assertGreater(collider_sdf.numpy()[2], 1.0e6)
    test.assertLess(collider_sdf.numpy()[3], 0.0)


def test_multiworld_project_outside_filters_particle_world(test, device):
    """Verify multi-world project outside filters particle world."""
    model = _make_two_world_particle_model(device)
    solver = SolverImplicitMPM(model, _make_mpm_config())
    collider_mesh = _make_box_collider_mesh(device, half_extent=0.2, center=(0.05, 0.05, 0.05))
    state_in = model.state()
    initial_positions = state_in.particle_q.numpy()
    particle_world = model.particle_world.numpy()

    solver.setup_collider(collider_meshes=[collider_mesh], collider_world_ids=[0])
    local_state_out = model.state()
    solver.project_outside(state_in, local_state_out, dt=0.01, gap=1.0)
    local_positions = local_state_out.particle_q.numpy()

    test.assertFalse(np.array_equal(local_positions[particle_world == 0], initial_positions[particle_world == 0]))
    np.testing.assert_array_equal(local_positions[particle_world == 1], initial_positions[particle_world == 1])

    solver.setup_collider(collider_meshes=[collider_mesh], collider_world_ids=[-1])
    global_state_out = model.state()
    solver.project_outside(state_in, global_state_out, dt=0.01, gap=1.0)
    global_positions = global_state_out.particle_q.numpy()

    test.assertFalse(np.array_equal(global_positions[particle_world == 0], initial_positions[particle_world == 0]))
    test.assertFalse(np.array_equal(global_positions[particle_world == 1], initial_positions[particle_world == 1]))
    np.testing.assert_allclose(
        global_positions[particle_world == 0], global_positions[particle_world == 1], rtol=0.0, atol=1.0e-7
    )


def test_multiworld_render_grains_follow_particle_world(test, device):
    """Verify multi-world render grains follow particle world."""
    empty_world = newton.ModelBuilder(up_axis=newton.Axis.Y, gravity=(0.0, 0.0, 0.0))
    empty_world.add_body(is_kinematic=True, label="empty_world_marker")

    builder = newton.ModelBuilder(up_axis=newton.Axis.Y, gravity=(0.0, 0.0, 0.0))
    SolverImplicitMPM.register_custom_attributes(builder)
    builder.add_world(_make_mpm_particle_builder(gravity=(0.0, 0.0, 0.0), velocity=(0.4, 0.0, 0.0)))
    builder.add_world(empty_world)
    builder.add_world(_make_mpm_particle_builder(gravity=(0.0, 0.0, 0.0), velocity=(-0.4, 0.0, 0.0)))
    model = builder.finalize(device=device)

    temporary_store = fem.TemporaryStore()
    config = _make_mpm_config(grid_type="dense", integration_scheme="pic")
    config.grid_padding = 1
    solver = SolverImplicitMPM(model, config=config, temporary_store=temporary_store)
    state_0 = model.state()
    state_1 = model.state()
    grains = solver.sample_render_grains(state_0, grains_per_particle=2)
    grains_initial = grains.numpy().copy()

    dt = 0.01
    solver.update_render_grains(state_0, state_0, grains, dt=dt)
    np.testing.assert_array_equal(grains.numpy(), grains_initial)

    solver.step(state_0, state_1, control=None, contacts=None, dt=dt)
    # The helper must select the grains' device rather than relying on the
    # caller's current Warp device.
    update_device = "cpu" if device.is_cuda else device
    with wp.ScopedDevice(update_device):
        solver.update_render_grains(state_0, state_1, grains, dt=dt)

    grain_positions = grains.numpy()
    particle_world_start = model.particle_world_start.numpy()
    test.assertEqual(grains.shape, (model.particle_count, 2))
    test.assertTrue(np.isfinite(grain_positions).all())
    test.assertEqual(particle_world_start[1], particle_world_start[2])

    displacement_x = grain_positions[..., 0] - grains_initial[..., 0]
    world_0 = slice(particle_world_start[0], particle_world_start[1])
    world_2 = slice(particle_world_start[2], particle_world_start[3])
    test.assertGreater(np.mean(displacement_x[world_0]), 1.0e-4)
    test.assertLess(np.mean(displacement_x[world_2]), -1.0e-4)

    zero_grains = solver.sample_render_grains(state_1, grains_per_particle=0)
    solver.update_render_grains(state_0, state_1, zero_grains, dt=dt)
    test.assertEqual(zero_grains.shape, (model.particle_count, 0))


def test_multiworld_global_dynamic_collider_rejected(test, device):
    """Verify multi-world global dynamic collider rejected."""
    builder = newton.ModelBuilder(up_axis=newton.Axis.Y, gravity=(0.0, 0.0, 0.0))
    inertia = wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    body = builder.add_body(mass=1.0, inertia=inertia, lock_inertia=True)
    shape_cfg = newton.ModelBuilder.ShapeConfig(density=0.0)
    builder.add_shape_box(body, cfg=shape_cfg)
    model = _make_two_world_particle_model(device, builder=builder)

    with test.assertRaisesRegex(ValueError, "global dynamic collider"):
        SolverImplicitMPM(model, _make_mpm_config())


def test_multiworld_global_kinematic_collider_supported(test, device):
    """Verify multi-world global kinematic collider supported."""
    builder = newton.ModelBuilder(up_axis=newton.Axis.Y, gravity=(0.0, 0.0, 0.0))
    inertia = wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    body = builder.add_body(mass=1.0, inertia=inertia, lock_inertia=True, is_kinematic=True)
    shape_cfg = newton.ModelBuilder.ShapeConfig(density=0.0)
    builder.add_shape_box(body, cfg=shape_cfg)
    model = _make_two_world_particle_model(device, builder=builder)

    solver = SolverImplicitMPM(model, _make_mpm_config())
    collider = solver._mpm_model.collider
    test.assertGreater(model.body_mass.numpy()[body], 0.0)
    np.testing.assert_array_equal(collider.collider_world.numpy(), np.array((-1,)))
    np.testing.assert_array_equal(solver._mpm_model.collider_body_mass.numpy(), np.zeros(model.body_count))
    test.assertFalse(solver._mpm_model.has_compliant_colliders)

    with test.assertRaisesRegex(ValueError, "global dynamic collider"):
        solver.setup_collider(body_mass=model.body_mass)


def test_multiworld_masked_reset_refreshes_global_kinematic_collider_history(test, device):
    """Verify multi-world masked reset refreshes global kinematic collider history."""
    builder = newton.ModelBuilder(up_axis=newton.Axis.Y, gravity=(0.0, 0.0, 0.0))
    inertia = wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    body = builder.add_body(mass=1.0, inertia=inertia, lock_inertia=True, is_kinematic=True)
    builder.add_shape_box(body, cfg=newton.ModelBuilder.ShapeConfig(density=0.0))
    model = _make_two_world_particle_model(device, builder=builder)
    config = _make_mpm_config()
    config.collider_velocity_mode = "backward"
    config.warmstart_mode = "none"
    solver = SolverImplicitMPM(model, config)
    state = model.state()

    test.assertEqual(int(model.body_world.numpy()[body]), -1)

    expected_previous = solver._last_step_data.body_q_prev.numpy()[body].copy()
    body_q = state.body_q.numpy()
    body_q[body, :3] = (1.0, 2.0, 3.0)
    state.body_q.assign(body_q)
    solver.reset(state, world_mask=wp.array((True, True, False), dtype=wp.bool, device=device))
    np.testing.assert_array_equal(solver._last_step_data.body_q_prev.numpy()[body], expected_previous)

    solver.reset(state, world_mask=wp.array((False, False, True), dtype=wp.bool, device=device))
    np.testing.assert_array_equal(solver._last_step_data.body_q_prev.numpy()[body], body_q[body])

    expected_previous = body_q[body].copy()
    body_q[body, :3] = (4.0, 5.0, 6.0)
    state.body_q.assign(body_q)
    solver.reset(state, world_mask=wp.array((False, False, False), dtype=wp.bool, device=device))
    np.testing.assert_array_equal(solver._last_step_data.body_q_prev.numpy()[body], expected_previous)

    solver.reset(state, world_mask=wp.array((True, True, True), dtype=wp.bool, device=device))
    np.testing.assert_array_equal(solver._last_step_data.body_q_prev.numpy()[body], body_q[body])


def test_multiworld_local_dynamic_collider_and_mass_override(test, device):
    """Verify multi-world local dynamic collider and mass override."""
    local_builder = _make_mpm_particle_builder(gravity=(0.0, 0.0, 0.0))
    inertia = wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    body = local_builder.add_body(mass=1.0, inertia=inertia, lock_inertia=True)
    local_builder.add_shape_box(body, cfg=newton.ModelBuilder.ShapeConfig(density=0.0))
    model = _make_two_world_particle_model(device, local_builder=local_builder)
    solver = SolverImplicitMPM(model, _make_mpm_config())

    np.testing.assert_array_equal(solver._mpm_model.collider.collider_world.numpy(), np.array((0, 1)))
    test.assertTrue(np.all(solver._mpm_model.collider_body_mass.numpy() > 0.0))
    test.assertTrue(solver._mpm_model.has_compliant_colliders)

    effective_mass = wp.zeros_like(model.body_mass)
    solver.setup_collider(body_mass=effective_mass)
    test.assertIs(solver._mpm_model.collider_body_mass, effective_mass)
    np.testing.assert_array_equal(solver._mpm_model.collider_body_mass.numpy(), np.zeros(model.body_count))
    test.assertFalse(solver._mpm_model.has_compliant_colliders)


def test_multiworld_default_static_colliders_grouped_by_world(test, device):
    """Verify multi-world default static colliders grouped by world."""
    shape_cfg = newton.ModelBuilder.ShapeConfig(density=0.0)
    builder = newton.ModelBuilder(up_axis=newton.Axis.Y, gravity=(0.0, 0.0, 0.0))
    builder.add_shape_box(-1, cfg=shape_cfg)
    local_builder = _make_mpm_particle_builder(gravity=(0.0, 0.0, 0.0))
    local_builder.add_shape_box(-1, cfg=shape_cfg)
    model = _make_two_world_particle_model(device, builder=builder, local_builder=local_builder)

    collider = SolverImplicitMPM(model, _make_mpm_config())._mpm_model.collider
    np.testing.assert_array_equal(collider.collider_world.numpy(), np.array((-1, 0, 1)))
    np.testing.assert_array_equal(collider.collider_body_index.numpy(), np.array((-1, -1, -1)))
    np.testing.assert_array_equal(collider.world_collider_ids.numpy(), np.array((0, 1, 0, 2)))
    np.testing.assert_array_equal(collider.world_collider_offsets.numpy(), np.array((0, 2, 4)))

    face_offsets = collider.collider_face_offset.numpy()
    face_count = _make_box_collider_mesh(device).indices.shape[0] // 3
    np.testing.assert_array_equal(face_offsets, np.array((0, face_count, 2 * face_count)))
    test.assertEqual(collider.face_material_index.shape[0], 3 * face_count)


def test_multiworld_external_collider_world_count_mismatch(test, device):
    """Verify multi-world external collider world count mismatch."""
    model = _make_two_world_particle_model(device)
    solver = SolverImplicitMPM(model, _make_mpm_config())

    external_builder = newton.ModelBuilder(up_axis=newton.Axis.Y, gravity=(0.0, 0.0, 0.0))
    local_builder = newton.ModelBuilder(up_axis=newton.Axis.Y, gravity=(0.0, 0.0, 0.0))
    local_builder.add_shape_box(-1, cfg=newton.ModelBuilder.ShapeConfig(density=0.0))
    external_builder.add_world(local_builder)
    external_model = external_builder.finalize(device=device)

    with test.assertRaisesRegex(ValueError, "world_count"):
        solver.setup_collider(model=external_model)


def test_shared_solver_globalizes_external_multiworld_colliders(test, device):
    """Verify shared solver globalizes external multi-world colliders."""
    model = _make_mpm_particle_builder(gravity=(0.0, 0.0, 0.0)).finalize(device=device)
    solver = SolverImplicitMPM(model, _make_mpm_config())

    external_builder = newton.ModelBuilder(up_axis=newton.Axis.Y, gravity=(0.0, 0.0, 0.0))
    local_builder = newton.ModelBuilder(up_axis=newton.Axis.Y, gravity=(0.0, 0.0, 0.0))
    local_builder.add_shape_box(-1, cfg=newton.ModelBuilder.ShapeConfig(density=0.0))
    external_builder.add_world(local_builder)
    external_builder.add_world(local_builder)
    external_model = external_builder.finalize(device=device)

    solver.setup_collider(model=external_model)

    collider = solver._mpm_model.collider
    test.assertGreater(collider.collider_world.shape[0], 0)
    np.testing.assert_array_equal(collider.collider_world.numpy(), np.full(collider.collider_world.shape, -1))
    np.testing.assert_array_equal(collider.world_collider_ids.numpy(), np.arange(collider.collider_world.shape[0]))
    test.assertEqual(collider.world_collider_offsets.numpy()[1], collider.collider_world.shape[0])
    face_count = _make_box_collider_mesh(device).indices.shape[0] // 3
    test.assertEqual(collider.face_material_index.shape[0], 2 * face_count)
    test.assertEqual(np.unique(collider.face_material_index.numpy()).shape[0], 2)


def test_multiworld_masked_reset_uses_external_collider_body_world(test, device):
    """Verify masked reset selects external collider bodies by the collider model's worlds."""
    external_builder = newton.ModelBuilder(up_axis=newton.Axis.Y, gravity=(0.0, 0.0, 0.0))
    local_builder = newton.ModelBuilder(up_axis=newton.Axis.Y, gravity=(0.0, 0.0, 0.0))
    body = local_builder.add_body(xform=wp.transform(wp.vec3(0.0, 1.0, 0.0), wp.quat_identity()))
    local_builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
    external_builder.add_world(local_builder)
    external_builder.add_world(local_builder)
    external_model = external_builder.finalize(device=device)
    external_body_world = external_model.body_world.numpy()
    np.testing.assert_array_equal(external_body_world, (0, 1))

    # Particle models whose own body-to-world map differs from the collider model's:
    # global bodies with mismatched/matching counts, then no bodies at all.
    # Reject invalid pose counts before a masked reset can read out of bounds.
    for particle_body_count, separate_worlds in ((3, True), (2, True), (0, True), (2, False)):
        builder = newton.ModelBuilder(up_axis=newton.Axis.Y, gravity=(0.0, 0.0, 0.0))
        for _ in range(particle_body_count):
            builder.add_body()
        if separate_worlds:
            model = _make_two_world_particle_model(device, builder=builder)
        else:
            # External collider worlds do not share the single-world solver namespace.
            SolverImplicitMPM.register_custom_attributes(builder)
            builder.add_world(_make_mpm_particle_builder(gravity=(0.0, 0.0, 0.0)))
            model = builder.finalize(device=device)
        np.testing.assert_array_equal(model.body_world.numpy(), np.full(particle_body_count, -1))

        config = _make_mpm_config()
        config.separate_worlds = separate_worlds
        if not separate_worlds:
            config.collider_basis = "pic"
            config.strain_basis = "pic"
        solver = SolverImplicitMPM(model, config)
        solver.setup_collider(model=external_model)
        state = model.state()
        if particle_body_count == 3:
            previous = solver._last_step_data.body_q_prev.numpy().copy()
            for mask in (None, wp.array((True, True, True), dtype=wp.bool, device=device)):
                with test.assertRaisesRegex(ValueError, r"state.body_q has shape .* expected \(2,\)"):
                    solver.reset(state, world_mask=mask)
                np.testing.assert_array_equal(solver._last_step_data.body_q_prev.numpy(), previous)
        if particle_body_count == 0:
            test.assertIsNone(state.body_q)
            solver.reset(state)
            with test.assertRaisesRegex(ValueError, r"state.body_q must be a Warp array"):
                solver.reset(state, world_mask=wp.array((True, True, True), dtype=wp.bool, device=device))
        state.body_q = wp.clone(external_model.body_q)
        solver.reset(state)

        body_q = state.body_q.numpy()
        body_q[:, 0] += 1.0
        state.body_q.assign(body_q)
        marker = np.zeros_like(body_q)
        body_q_prev = solver._last_step_data.body_q_prev

        masks = (
            (((False, True, False), 1), ((False, False, True), -1))
            if separate_worlds
            else (((True, True), -1), ((True, False), 0), ((False, True), -1))
        )
        reset_worlds = external_body_world if separate_worlds else np.full(external_model.body_count, -1)
        for world_mask, selected_world in masks:
            body_q_prev.assign(marker)
            solver.reset(state, world_mask=wp.array(world_mask, dtype=wp.bool, device=device))
            expected = marker.copy()
            expected[reset_worlds == selected_world] = body_q[reset_worlds == selected_world]
            np.testing.assert_array_equal(
                body_q_prev.numpy(),
                expected,
                err_msg=f"particle_body_count={particle_body_count}, world_mask={world_mask}",
            )


def test_pic_strain_basis_empty_cells(test, device):
    """Construct and step a particle-based strain basis on grids with empty cells.

    Cell-based Gauss-Seidel coloring covers every partition cell, including
    padding cells that hold no particles, so the colored cells outnumber the
    particle-based strain nodes. Both grid types use the same partition type
    as the other particle-based strain basis tests in this process.
    """
    for grid_type in ("dense", "fixed"):
        with test.subTest(grid_type=grid_type):
            model = _make_mpm_particle_builder().finalize(device=device)
            config = SolverImplicitMPM.Config(
                voxel_size=0.1,
                grid_type=grid_type,
                grid_padding=2,
                max_active_cell_count=256,
                strain_basis="pic8",
                solver="gs",
                max_iterations=50,
            )
            solver, state = _step_mpm(model, config, step_count=2)
            scratch = solver._scratchpad
            cell_count = scratch._strain_space_restriction.space_partition.geo_partition.cell_count()
            test.assertGreater(cell_count, scratch.strain_node_count)
            positions = state.particle_q.numpy()
            test.assertTrue(np.isfinite(positions).all())
            test.assertLess(np.max(positions[:, 1]), 0.075)


def test_sand_cube_on_plane(test, device):
    # Emits a cube of particles on the ground

    N = 4
    particles_per_cell = 3
    voxel_size = 0.5
    particle_spacing = voxel_size / particles_per_cell
    friction = 0.6
    dt = 0.04

    builder = newton.ModelBuilder(up_axis=newton.Axis.Y)

    # Register MPM custom attributes before adding particles
    SolverImplicitMPM.register_custom_attributes(builder)

    builder.add_particle_grid(
        pos=wp.vec3(0.5 * particle_spacing),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0),
        dim_x=N * particles_per_cell,
        dim_y=N * particles_per_cell,
        dim_z=N * particles_per_cell,
        cell_x=particle_spacing,
        cell_y=particle_spacing,
        cell_z=particle_spacing,
        mass=1.0,
        jitter=0.0,
        custom_attributes={"mpm:friction": friction},
    )
    builder.add_ground_plane()

    model: newton.Model = builder.finalize(device=device)

    state_0: newton.State = model.state()
    state_1: newton.State = model.state()

    options = SolverImplicitMPM.Config()
    options.grid_type = "dense"  # use dense grid as sparse grid is GPU-only
    options.voxel_size = voxel_size

    solver = SolverImplicitMPM(model, config=options)

    init_pos = state_0.particle_q.numpy()

    # Run a few steps
    for _k in range(25):
        solver.step(state_0, state_1, control=None, contacts=None, dt=dt)
        state_0, state_1 = state_1, state_0

    # Checks the final bounding box corresponds to the expected collapse
    end_pos = state_0.particle_q.numpy()
    bb_min, bb_max = np.min(end_pos, axis=0), np.max(end_pos, axis=0)
    assert bb_min[model.up_axis] > -voxel_size
    assert voxel_size < bb_max[model.up_axis] < N * voxel_size

    assert np.all(bb_min > -N * voxel_size)
    assert np.all(bb_min < np.min(init_pos, axis=0))
    assert np.all(bb_max < 2 * N * voxel_size)

    # Checks that contact impulses are consistent
    impulses, impulse_positions, _collider_ids = solver.collect_collider_impulses(state_0)

    impulses = impulses.numpy()
    impulse_positions = impulse_positions.numpy()

    active_contacts = np.flatnonzero(np.linalg.norm(impulses, axis=1) > 0.01)
    contact_points = impulse_positions[active_contacts]
    contact_impulses = impulses[active_contacts]

    assert np.all(contact_points[:, model.up_axis] == 0.0)
    assert np.all(contact_impulses[:, model.up_axis] < 0.0)


def test_finite_difference_collider_velocity(test, device):
    """Test that finite-difference velocity mode correctly computes collider velocity.

    This test compares the two velocity modes with body_qd=0:
    - instantaneous mode: sees zero velocity (from body_qd), particles don't move with platform
    - finite_difference mode: computes velocity from position change, particles move with platform

    This directly validates that finite-difference mode correctly handles the case where
    body transforms are updated externally but body_qd doesn't reflect the actual motion.
    """
    voxel_size = 0.1
    particles_per_cell = 2
    particle_spacing = voxel_size / particles_per_cell
    dt = 0.02
    n_steps = 15

    # Platform moves in +X direction
    platform_vel_x = 0.5  # m/s

    def run_simulation(velocity_mode):
        """Run simulation with given velocity mode and return particle displacement."""
        builder = newton.ModelBuilder(up_axis=newton.Axis.Y)

        # Register MPM custom attributes before adding particles
        SolverImplicitMPM.register_custom_attributes(builder)

        # Add particles resting on the platform
        builder.add_particle_grid(
            pos=wp.vec3(-0.05, 0.12, -0.05),
            rot=wp.quat_identity(),
            vel=wp.vec3(0.0),
            dim_x=2 * particles_per_cell,
            dim_y=2 * particles_per_cell,
            dim_z=2 * particles_per_cell,
            cell_x=particle_spacing,
            cell_y=particle_spacing,
            cell_z=particle_spacing,
            mass=1.0,
            jitter=0.0,
            custom_attributes={"mpm:friction": 1.0},  # high friction
        )

        # Add a platform that particles rest on
        platform_body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()))
        platform_mesh = newton.Mesh.create_box(
            0.5,
            0.1,
            0.5,
            duplicate_vertices=False,
            compute_normals=False,
            compute_uvs=False,
            compute_inertia=False,
        )
        shape_cfg = newton.ModelBuilder.ShapeConfig(density=0.0)  # kinematic
        shape_cfg.margin = 0.02
        builder.add_shape_mesh(
            body=platform_body,
            mesh=platform_mesh,
            cfg=shape_cfg,
        )

        model = builder.finalize(device=device)

        state_0 = model.state()
        state_1 = model.state()

        options = SolverImplicitMPM.Config()
        options.voxel_size = voxel_size
        options.grid_type = "dense"
        options.collider_velocity_mode = velocity_mode

        solver = SolverImplicitMPM(model, config=options)

        init_mean_x = np.mean(state_0.particle_q.numpy()[:, 0])

        # Move platform with body_qd = 0
        for k in range(n_steps):
            t = (k + 1) * dt
            new_platform_x = platform_vel_x * t

            body_q_np = state_0.body_q.numpy()
            body_q_np[0] = (new_platform_x, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
            state_0.body_q.assign(body_q_np)

            # KEY: body_qd is ZERO - doesn't reflect actual motion
            body_qd_np = state_0.body_qd.numpy()
            body_qd_np[0] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            state_0.body_qd.assign(body_qd_np)

            solver.step(state_0, state_1, control=None, contacts=None, dt=dt)
            state_0, state_1 = state_1, state_0

        end_mean_x = np.mean(state_0.particle_q.numpy()[:, 0])
        return end_mean_x - init_mean_x

    # 'forward' sees the current collider velocity; 'backward' derives it from
    # the previous-step collider position.
    displacement_instantaneous = run_simulation("forward")
    displacement_finite_diff = run_simulation("backward")

    # With instantaneous mode and body_qd=0, particles should barely move
    # (they see zero collider velocity, so no friction drag)
    test.assertLess(
        abs(displacement_instantaneous),
        0.02,
        f"instantaneous mode with body_qd=0 should show minimal particle movement, "
        f"but got {displacement_instantaneous:.3f}",
    )

    # With finite_difference mode, particles should move significantly
    # (velocity computed from position change)
    test.assertGreater(
        displacement_finite_diff,
        0.05,
        f"finite_difference mode should move particles with platform, "
        f"but displacement was only {displacement_finite_diff:.3f}",
    )

    # finite_difference should show significantly more movement than instantaneous
    test.assertGreater(
        displacement_finite_diff,
        displacement_instantaneous + 0.03,
        f"finite_difference ({displacement_finite_diff:.3f}) should show significantly more "
        f"movement than instantaneous ({displacement_instantaneous:.3f})",
    )


def test_cg_rheology_whole_step_graph_capture(test, device):
    """Capture a whole step with an iterative linear rheology solver.

    Regression for newton-physics/newton#3155: the iterative linear solver synced
    its device-side results to the host inside the capture, raising CUDA error 906.
    Both verbose settings are covered, since the verbose report is what reads those
    device-side results back. The scene has no colliders so ``solver="cg"`` is
    admissible.
    """
    if not device.is_cuda:
        test.skipTest("whole-step graph capture requires a CUDA device")
    if not wp.is_conditional_graph_supported():
        test.skipTest("whole-step graph capture requires conditional CUDA graph support")

    voxel_size = 0.1
    emit_lo = np.array([-0.15, -0.15, 0.1])
    emit_hi = np.array([0.15, 0.15, 0.4])
    dt = 1.0 / 120.0

    builder = newton.ModelBuilder()
    SolverImplicitMPM.register_custom_attributes(builder)

    res = np.ceil(3 * (emit_hi - emit_lo) / voxel_size).astype(int)
    cell = (emit_hi - emit_lo) / res
    builder.add_particle_grid(
        pos=wp.vec3(*emit_lo),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0),
        dim_x=int(res[0]) + 1,
        dim_y=int(res[1]) + 1,
        dim_z=int(res[2]) + 1,
        cell_x=float(cell[0]),
        cell_y=float(cell[1]),
        cell_z=float(cell[2]),
        mass=float(np.prod(cell) * 1000.0),
        jitter=0.0,
        radius_mean=float(np.max(cell) * 0.5),
    )

    model = builder.finalize(device=device)

    # verbose=True is the path that reads the solver's device-side results back
    # for its report; both settings must capture without forcing a host sync.
    for verbose in (False, True):
        with test.subTest(verbose=verbose):
            options = SolverImplicitMPM.Config()
            options.solver = "cg"
            options.voxel_size = voxel_size
            options.grid_type = "fixed"  # whole-step capture precondition
            options.grid_padding = 8
            options.max_active_cell_count = 1 << 15
            options.max_iterations = 50
            options.tolerance = 1.0e-4

            solver = SolverImplicitMPM(model, options, verbose=verbose)
            state_0, state_1 = model.state(), model.state()

            with wp.ScopedCapture(device=device) as capture:
                solver.step(state_0, state_1, control=None, contacts=None, dt=dt)

            for _ in range(5):
                wp.capture_launch(capture.graph)

            # .numpy() performs the synchronous device-to-host copy that drains the replays.
            test.assertTrue(np.all(np.isfinite(state_1.particle_q.numpy())))


def test_bspline_velocity_sparse_whole_step_graph_capture(test, device):
    """Capture whole steps with a B-spline velocity basis on a rebuildable sparse grid.

    B-spline velocity bases previously bypassed the rebuildable sparse grid and
    reallocated the grid every step, which fails inside graph capture.
    """
    if not wp.is_mempool_enabled(device):
        test.skipTest("whole-step graph capture requires the Warp memory pool")
    if not wp.is_conditional_graph_supported():
        test.skipTest("whole-step graph capture requires conditional CUDA graph support")

    voxel_size = 0.1
    dt = 0.005
    builder = newton.ModelBuilder(up_axis=newton.Axis.Y)
    SolverImplicitMPM.register_custom_attributes(builder)
    builder.add_particle_grid(
        pos=wp.vec3(0.05, 0.2, 0.05),
        rot=wp.quat_identity(),
        vel=wp.vec3(25.0, 0.0, 0.0),
        dim_x=2,
        dim_y=2,
        dim_z=2,
        cell_x=0.05,
        cell_y=0.05,
        cell_z=0.05,
        mass=1.0,
        jitter=0.0,
    )
    builder.add_ground_plane()
    model = builder.finalize(device=device)

    def make_solver():
        config = SolverImplicitMPM.Config(
            grid_type="sparse",
            voxel_size=voxel_size,
            max_active_cell_count=64,
            velocity_basis="B2",
            strain_basis="P0",
            solver="jacobi",
            max_iterations=10,
        )
        return SolverImplicitMPM(model, config)

    eager_solver = make_solver()
    eager_state_0, eager_state_1 = model.state(), model.state()
    for _ in range(5):
        eager_solver.step(eager_state_0, eager_state_1, control=None, contacts=None, dt=dt)
        eager_state_0, eager_state_1 = eager_state_1, eager_state_0

    solver = make_solver()
    state_0, state_1 = model.state(), model.state()
    solver.step(state_0, state_1, control=None, contacts=None, dt=dt)
    state_0, state_1 = state_1, state_0

    with wp.ScopedCapture(device=device) as capture:
        solver.step(state_0, state_1, control=None, contacts=None, dt=dt)
        solver.step(state_1, state_0, control=None, contacts=None, dt=dt)

    for _ in range(2):
        wp.capture_launch(capture.graph)

    solver.check_sparse_grid_rebuild_status()
    positions = state_0.particle_q.numpy()
    # Particles cross several voxels, so replays rebuild the grid topology.
    initial_positions = model.particle_q.numpy()
    test.assertGreater(np.min(positions[:, 0] - initial_positions[:, 0]), 2.0 * voxel_size)
    np.testing.assert_allclose(positions, eager_state_0.particle_q.numpy(), rtol=1.0e-5, atol=1.0e-6)
    np.testing.assert_allclose(state_0.particle_qd.numpy(), eager_state_0.particle_qd.numpy(), rtol=1.0e-5, atol=1.0e-5)


def test_proxy_particle_gravity_is_not_coupling_feedback(test, device):
    gravity = -9.81
    dt = 1.0 / 60.0

    builder = newton.ModelBuilder(gravity=(0.0, 0.0, gravity))
    SolverImplicitMPM.register_custom_attributes(builder)
    builder.add_particle(pos=(0.0, 0.0, 0.0), vel=(0.0, 0.0, 0.0), mass=1.0, radius=0.03)
    builder.add_particle(pos=(1.0, 0.0, 0.0), vel=(0.0, 0.0, 0.0), mass=1.0, radius=0.03)
    model = builder.finalize(device=device)
    model.mpm.yield_pressure.fill_(1.0e5)

    config = SolverImplicitMPM.Config()
    config.voxel_size = 0.2
    config.grid_type = "fixed"
    config.grid_padding = 2
    config.warmstart_mode = "none"
    config.transfer_scheme = "pic"
    config.max_iterations = 1

    solver = SolverCoupledProxy(
        model=model,
        entries=[
            SolverCoupled.Entry(
                name="xpbd",
                solver=lambda view: SolverXPBD(model=view, iterations=1),
                particles=[0],
            ),
            SolverCoupled.Entry(
                name="mpm",
                solver=lambda view: SolverImplicitMPM(model=view, config=config),
                particles=[1],
                in_place=True,
            ),
        ],
        coupling=SolverCoupledProxy.Config(
            proxies=[SolverCoupledProxy.Proxy(source="xpbd", destination="mpm", particles=[0])]
        ),
    )

    state_0 = model.state()
    state_1 = model.state()
    for step in range(1, 3):
        solver.step(state_0, state_1, control=None, contacts=None, dt=dt)
        expected_velocity = np.array([0.0, 0.0, step * gravity * dt])
        np.testing.assert_allclose(state_1.particle_qd.numpy()[0], expected_velocity, atol=1.0e-4)
        state_0, state_1 = state_1, state_0


def test_proxy_mass_scale_with_kinematic_collider(test, device):
    """A kinematic collider must not freeze the mass of another proxy at its pre-coupling value."""
    builder = _make_mpm_particle_builder(dimensions=(1, 1, 1))
    dynamic = builder.add_body()
    kinematic = builder.add_body(is_kinematic=True)
    bodies = [dynamic, kinematic]
    for body in bodies:
        builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
    model = builder.finalize(device=device)
    coupled = SolverCoupledProxy(
        model=model,
        entries=[
            SolverCoupled.Entry(name="rigid", solver=SolverSemiImplicit, bodies=bodies),
            SolverCoupled.Entry(
                name="mpm",
                solver=lambda view: SolverImplicitMPM(view, _make_mpm_config()),
                particles=range(model.particle_count),
            ),
        ],
        coupling=SolverCoupledProxy.Config(
            proxies=[SolverCoupledProxy.Proxy(source="rigid", destination="mpm", bodies=bodies, mass_scale=10.0)]
        ),
    )
    solver = coupled.solver("mpm")
    expected = 10.0 * model.body_mass.numpy()[dynamic]
    np.testing.assert_allclose(solver._mpm_model.collider_body_mass.numpy(), [expected, 0.0])

    # An explicit override remains authoritative even on a subsequent proxy mass refresh.
    override = wp.full_like(model.body_mass, value=3.0)
    solver.setup_collider(body_mass=override)
    coupled.notify_model_changed(newton.ModelFlags.BODY_INERTIAL_PROPERTIES)
    np.testing.assert_array_equal(solver._mpm_model.collider_body_mass.numpy(), [3.0, 3.0])

    # The parent model is external to the MPM view. Its massless kinematic body needs no masking.
    model.body_mass.assign([1.0, 0.0])
    solver.setup_collider(model=model)
    model.body_mass.assign([2.0, 0.0])
    np.testing.assert_array_equal(solver._mpm_model.collider_body_mass.numpy(), [2.0, 0.0])


def test_proxy_rewind_leaves_rigid_colliders_alone(test, device):
    """Rewind lagged feedback and gravity only from proxy bodies the solve treats as compliant."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -10.0))
    SolverImplicitMPM.register_custom_attributes(builder)
    kinematic = builder.add_body(mass=1.0, is_kinematic=True)
    builder.add_shape_box(kinematic, hx=0.1, hy=0.1, hz=0.1)
    dynamic = builder.add_body(mass=1.0)
    builder.add_shape_box(dynamic, hx=0.1, hy=0.1, hz=0.1)
    builder.add_particle(pos=(0.0, 0.0, 1.0), vel=(0.0, 0.0, 0.0), mass=1.0, radius=0.01)
    model = builder.finalize(device=device)
    model.body_flags.assign(model.body_flags.numpy() | int(newton.BodyFlags.PROXY))

    config = SolverImplicitMPM.Config()
    config.voxel_size = 0.1
    config.grid_type = "fixed"
    config.grid_padding = 2
    solver = SolverImplicitMPM(model, config)

    state = model.state()
    state.body_qd.fill_(wp.spatial_vector(0.0, 0.0, 1.0, 0.0, 0.0, 0.0))
    forces = wp.array([wp.spatial_vector(0.0, 0.0, 5.0, 0.0, 0.0, 0.0)] * 2, dtype=wp.spatial_vector, device=device)
    gravity = wp.array([wp.vec3(0.0, 0.0, -10.0)] * 2, dtype=wp.vec3, device=device)
    solver.coupling_rewind_proxy_body(wp.array([0, 1], dtype=int, device=device), state, forces, gravity, 0.1)

    np.testing.assert_allclose(state.body_qd.numpy()[kinematic][:3], [0.0, 0.0, 1.0], atol=1.0e-6)
    inv_mass = float(model.body_inv_mass.numpy()[dynamic])
    np.testing.assert_allclose(
        state.body_qd.numpy()[dynamic][:3], [0.0, 0.0, 1.0 - 0.1 * (5.0 * inv_mass - 10.0)], atol=1.0e-5
    )


def test_proxy_body_gravity_uses_global_world_entry(test, device):
    """Report the global-world gravity, not world 0's, for a proxy body outside every world."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -10.0))
    SolverImplicitMPM.register_custom_attributes(builder)
    body = builder.add_body(mass=1.0)
    builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
    builder.begin_world()
    builder.add_particle(pos=(0.0, 0.0, 1.0), vel=(0.0, 0.0, 0.0), mass=1.0, radius=0.01)
    builder.end_world()
    model = builder.finalize(device=device)
    model.set_gravity((0.0, 0.0, -3.0), world=0)
    flags = model.body_flags.numpy()
    flags[body] |= int(newton.BodyFlags.PROXY)
    model.body_flags.assign(flags)

    config = SolverImplicitMPM.Config()
    config.voxel_size = 0.1
    config.grid_type = "fixed"
    config.grid_padding = 2
    solver = SolverImplicitMPM(model, config)

    body_gravity = wp.zeros(model.body_count, dtype=wp.vec3, device=device)
    particle_gravity = wp.zeros(model.particle_count, dtype=wp.vec3, device=device)
    solver.coupling_eval_gravity_acceleration(body_gravity, particle_gravity)

    np.testing.assert_allclose(body_gravity.numpy()[body], [0.0, 0.0, -10.0], atol=1.0e-6)


def test_proxy_rewind_gravity_follows_collider_mass_updates(test, device):
    """Rewind the gravity MPM applies to a proxy even if its collider mass changed after gravity was evaluated."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -10.0))
    SolverImplicitMPM.register_custom_attributes(builder)
    body = builder.add_body(mass=1.0)
    builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
    builder.add_particle(pos=(0.0, 0.0, 1.0), vel=(0.0, 0.0, 0.0), mass=1.0, radius=0.01)
    model = builder.finalize(device=device)
    flags = model.body_flags.numpy()
    flags[body] |= int(newton.BodyFlags.PROXY)
    model.body_flags.assign(flags)

    config = SolverImplicitMPM.Config()
    config.voxel_size = 0.1
    config.grid_type = "fixed"
    config.grid_padding = 2
    solver = SolverImplicitMPM(model, config)

    # Gravity is evaluated while the collider is rigid, then the collider becomes compliant.
    solver.setup_collider(body_mass=wp.zeros(model.body_count, dtype=float, device=device))
    body_gravity = wp.zeros(model.body_count, dtype=wp.vec3, device=device)
    solver.coupling_eval_gravity_acceleration(body_gravity, None)
    solver.setup_collider()

    dt = 0.1
    state_0, state_1 = model.state(), model.state()
    forces = wp.zeros(model.body_count, dtype=wp.spatial_vector, device=device)
    solver.coupling_rewind_proxy_body(wp.array([0], dtype=int, device=device), state_0, forces, body_gravity, dt)
    np.testing.assert_allclose(state_0.body_qd.numpy()[body][:3], [0.0, 0.0, 1.0], atol=1.0e-5)
    solver.step(state_0, state_1, control=None, contacts=None, dt=dt)

    np.testing.assert_allclose(state_1.body_qd.numpy()[body][:3], [0.0, 0.0, 0.0], atol=1.0e-5)


def test_backward_collider_motion_after_mode_switch_uses_proxy_velocity(test, device):
    """Use integrated proxy velocities for collider motion after switching to backward mode post-construction."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -10.0))
    SolverImplicitMPM.register_custom_attributes(builder)
    body = builder.add_body(mass=1.0)
    builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
    builder.add_particle(pos=(0.0, 0.0, 1.0), vel=(0.0, 0.0, 0.0), mass=1.0, radius=0.01)
    model = builder.finalize(device=device)
    model.body_flags.assign(model.body_flags.numpy() | int(newton.BodyFlags.PROXY))

    config = SolverImplicitMPM.Config()
    config.voxel_size = 0.1
    config.grid_type = "fixed"
    config.grid_padding = 2
    solver = SolverImplicitMPM(model, config)
    solver.collider_velocity_mode = "backward"

    proxy_qd = wp.array([wp.spatial_vector(0.0, 0.0, -2.0, 0.0, 0.0, 0.0)], dtype=wp.spatial_vector, device=device)
    body_qd, _body_q_prev = solver._collider_body_motion(model.state(), solver._last_step_data, proxy_qd)

    test.assertIsNotNone(body_qd)
    np.testing.assert_allclose(body_qd.numpy()[body][:3], [0.0, 0.0, -2.0], atol=1.0e-6)


def test_backward_collider_motion_keeps_pose_of_bodies_missing_from_external_colliders(test, device):
    """Use the current pose as previous pose for solver bodies an external collider model does not cover."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -10.0))
    SolverImplicitMPM.register_custom_attributes(builder)
    for _ in range(2):
        body = builder.add_body(mass=1.0)
        builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
    builder.add_particle(pos=(0.0, 0.0, 1.0), vel=(0.0, 0.0, 0.0), mass=1.0, radius=0.01)
    model = builder.finalize(device=device)
    model.body_flags.assign(model.body_flags.numpy() | int(newton.BodyFlags.PROXY))

    config = SolverImplicitMPM.Config()
    config.voxel_size = 0.1
    config.grid_type = "fixed"
    config.grid_padding = 2
    config.collider_velocity_mode = "backward"
    solver = SolverImplicitMPM(model, config)

    external_builder = newton.ModelBuilder(gravity=(0.0, 0.0, -10.0))
    external_body = external_builder.add_body(mass=1.0, is_kinematic=True)
    external_builder.add_shape_box(external_body, hx=0.1, hy=0.1, hz=0.1)
    solver.setup_collider(model=external_builder.finalize(device=device))

    state = model.state()
    pose = wp.transform((1.0, 2.0, 3.0), wp.quat_rpy(0.1, 0.2, 0.3))
    state.body_q.assign([wp.transform_identity(), pose])
    _body_qd, body_q_prev = solver._collider_body_motion(state, solver._last_step_data, state.body_qd)

    np.testing.assert_allclose(body_q_prev.numpy()[1], np.array(pose), atol=1.0e-6)


def test_proxy_wrench_torque_is_about_model_com(test, device):
    """Harvest proxy torque about the model center of mass when the collider center of mass is offset."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -10.0))
    SolverImplicitMPM.register_custom_attributes(builder)
    body = builder.add_body(mass=1.0)
    builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
    builder.add_particle(pos=(0.0, 0.0, 1.0), vel=(0.0, 0.0, 0.0), mass=1.0, radius=0.01)
    model = builder.finalize(device=device)
    model.body_flags.assign(model.body_flags.numpy() | int(newton.BodyFlags.PROXY))

    config = SolverImplicitMPM.Config()
    config.voxel_size = 0.1
    config.grid_type = "fixed"
    config.grid_padding = 2
    solver = SolverImplicitMPM(model, config)
    collider_com = model.body_com.numpy()[body] + np.array([0.1, 0.0, 0.0], dtype=np.float32)
    solver.setup_collider(body_com=wp.array([collider_com], dtype=wp.vec3, device=device))

    # A vertical impulse through the collider center of mass, accumulated over the coupled step.
    dt = 0.1
    solver._proxy_body_impulse.assign([wp.spatial_vector(0.0, 0.0, 2.0, 0.0, 0.0, 0.0)])
    wrench = wp.zeros(1, dtype=wp.spatial_vector, device=device)
    state = model.state()
    solver.coupling_harvest_proxy_wrenches(
        wp.array([0], dtype=int, device=device),
        wrench,
        body_qd_before=state.body_qd,
        state=state,
        state_out=state,
        contacts=None,
        dt=dt,
    )

    # Torque about the model COM: (0.1, 0, 0) x (0, 0, 20) = (0, -2, 0).
    np.testing.assert_allclose(wrench.numpy()[0], [0.0, 0.0, 20.0, 0.0, -2.0, 0.0], atol=1.0e-5)


def _settle_proxy_box_on_sand(
    device, mpm_substeps, in_place=True, step_count=60, dt=0.01, collider_velocity_mode="forward"
):
    """Drop a dynamic box on MPM sand through a lagged body proxy and return the box height per step."""
    voxel_size = 0.05
    box_half = 0.075
    bed_half, bed_depth = 0.2, 0.15

    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -10.0))
    SolverImplicitMPM.register_custom_attributes(builder)
    box = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, bed_depth + box_half + 0.01), wp.quat_identity()))
    builder.add_shape_box(
        box, hx=box_half, hy=box_half, hz=box_half, cfg=newton.ModelBuilder.ShapeConfig(density=2000.0)
    )
    builder.add_ground_plane()
    res = int(round(2.0 * bed_half / voxel_size)) * 2
    cell = 2.0 * bed_half / res
    depth_res = int(round(bed_depth / cell))
    builder.add_particle_grid(
        pos=wp.vec3(-bed_half, -bed_half, 0.0),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0),
        dim_x=res + 1,
        dim_y=res + 1,
        dim_z=depth_res + 1,
        cell_x=cell,
        cell_y=cell,
        cell_z=cell,
        mass=cell**3 * 2500.0,
        jitter=0.0,
        radius_mean=0.5 * cell,
        custom_attributes={"mpm:friction": 0.75},
    )
    model = builder.finalize(device=device)

    config = SolverImplicitMPM.Config()
    config.voxel_size = voxel_size
    config.grid_type = "fixed"
    config.grid_padding = 4
    config.max_active_cell_count = 1 << 12
    config.strain_basis = "P0"
    config.max_iterations = 30
    config.critical_fraction = 0.0
    config.collider_velocity_mode = collider_velocity_mode

    solver = SolverCoupledProxy(
        model=model,
        entries=[
            SolverCoupled.Entry(name="rigid", solver=SolverSemiImplicit, bodies=[box]),
            SolverCoupled.Entry(
                name="mpm",
                solver=lambda view: SolverImplicitMPM(model=view, config=config),
                particles=range(model.particle_count),
                substeps=mpm_substeps,
                in_place=in_place,
            ),
        ],
        coupling=SolverCoupledProxy.Config(
            proxies=[
                SolverCoupledProxy.Proxy(
                    source="rigid", destination="mpm", bodies=[box], collision_pipeline=lambda _view: None
                )
            ],
            # One lagged pass chatters with a sub-stepped MPM destination.
            iterations=2,
        ),
    )

    state = model.state()
    heights = []
    for _ in range(step_count):
        state.clear_forces()
        solver.step(state, state, control=None, contacts=None, dt=dt)
        heights.append(float(state.body_q.numpy()[box][2]))
    return np.array(heights)


def test_proxy_box_rests_on_sand_independent_of_mpm_substeps(test, device):
    """Rest a proxy box on MPM sand at the same depth for one or four MPM substeps and either collider velocity mode."""
    rest_heights = {}
    for mode in ("forward", "backward"):
        for substeps in (1, 4):
            heights = _settle_proxy_box_on_sand(device, substeps, collider_velocity_mode=mode)
            tail = heights[-10:]
            test.assertLess(
                tail.max() - tail.min(), 1.0e-3, msg=f"{mode}, substeps={substeps}: box still moving, heights {tail}"
            )
            rest_heights[mode, substeps] = tail.mean()
    for key, height in rest_heights.items():
        test.assertAlmostEqual(
            height,
            rest_heights["forward", 1],
            delta=6.0e-3,
            msg=f"box rests at {height:.4f} m with {key} vs {rest_heights['forward', 1]:.4f} m with forward, 1 substep",
        )


devices = get_test_devices()
basic_devices = get_test_devices(mode="basic")
basic_cuda_devices = get_cuda_test_devices(mode="basic")


@wp.kernel
def _query_triangle_pseudonormal(positions: wp.array[wp.vec3], normals: wp.array[wp.vec3]):
    i = wp.tid()
    normals[i] = _triangle_pseudonormal(positions[i], wp.vec3(1.0, 0.0, 0.0), wp.vec3(0.0, 1.0, 0.0), 1.0e-6)


def test_collision_triangle_pseudonormal(test, device):
    """Check triangle pseudonormal weights for every closest-feature region and beyond the radius."""
    positions = (
        (0.2, 0.2, 0.0005),
        (0.5, -0.0004, 0.0003),
        (-0.0003, -0.0004, 0.0),
        (1.0003, -0.0004, 0.0),
        (-0.0004, 1.0003, 0.0),
        (0.5003, 0.5003, 0.0004),
        (0.0002, 0.0003, 0.0004),
        (0.5, 0.0004, 0.0003),
        (0.2, 0.2, 0.002),
    )
    normals = wp.empty(len(positions), dtype=wp.vec3, device=device)
    wp.launch(
        _query_triangle_pseudonormal,
        dim=len(positions),
        inputs=[wp.array(positions, dtype=wp.vec3, device=device)],
        outputs=[normals],
        device=device,
    )
    expected = np.zeros((len(positions), 3))
    expected[:, 2] = (2.0, 1.0, 0.5, 0.25, 0.25, 1.0, 0.5, 1.0, 0.0)
    np.testing.assert_allclose(normals.numpy(), expected, atol=1.0e-6)


@wp.kernel
def _query_average_face_normal(
    mesh: wp.handle,
    positions: wp.array[wp.vec3],
    normals: wp.array[wp.vec3],
):
    i = wp.tid()
    normals[i] = get_average_face_normal(mesh, positions[i])


def test_collision_normal_corner_angles(test, device):
    """Preserve corner-angle weighting when a coplanar face is subdivided."""
    for corner_angle in (np.pi / 2.0, np.pi / 6.0):
        for subdivisions in (1, 8):
            with test.subTest(corner_angle=corner_angle, subdivisions=subdivisions):
                angles = np.linspace(0.0, np.pi / 2.0, subdivisions + 1)
                vertices = [(0.0, 0.0, 0.0), *[(np.cos(a), np.sin(a), 0.0) for a in angles]]
                indices = [i for j in range(subdivisions) for i in (0, j + 1, j + 2)]
                first = len(vertices)
                vertices.extend(((0.0, 0.0, 1.0), (0.0, np.sin(corner_angle), np.cos(corner_angle))))
                indices.extend((0, first, first + 1))
                points = wp.array(vertices, dtype=wp.vec3, device=device)
                mesh = wp.Mesh(points, wp.array(indices, dtype=int, device=device), wp.zeros_like(points))
                positions = [(0.0, 0.0, 0.0)]
                expected = [(-corner_angle, 0.0, np.pi / 2.0)]
                if corner_angle == np.pi / 2.0:
                    positions.extend(((0.0, 0.5, 0.0), (0.25, 0.25, 0.0)))
                    expected.extend(((-1.0, 0.0, 1.0), (0.0, 0.0, 1.0)))
                normals = wp.empty(len(positions), dtype=wp.vec3, device=device)
                wp.launch(
                    _query_average_face_normal,
                    dim=len(positions),
                    inputs=[mesh.id, wp.array(positions, dtype=wp.vec3, device=device)],
                    outputs=[normals],
                    device=device,
                )
                expected = np.array(expected)
                expected /= np.linalg.norm(expected, axis=1)[:, None]
                np.testing.assert_allclose(normals.numpy(), expected, atol=1.0e-6)


@wp.kernel
def _query_collision_distance(
    positions: wp.array[wp.vec3],
    collider: Collider,
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_q_prev: wp.array[wp.transform],
    distances: wp.array[float],
):
    i = wp.tid()
    sdf, _normal, _velocity, _collider_id, _material_id = collision_sdf(
        positions[i], _ALL_COLLIDER_WORLDS, collider, body_q, body_qd, body_q_prev, 0.01
    )
    distances[i] = sdf


def test_collision_sdf_sign_with_sliver_faces(test, device):
    """Keep the sign of a floor's distance where flipped sliver triangles line one of its edges.

    Bevelled meshes such as the dam-break tank leave near-zero-area triangles
    along the edges of their floor fan. Facing either way, they leave the
    orientation of the floor at those edges unchanged.
    """
    model = _make_mpm_particle_builder(gravity=(0.0, 0.0, 0.0)).finalize(device=device)
    solver = SolverImplicitMPM(model, _make_mpm_config())

    # Floor at y = 0 facing up, from two triangles sharing the diagonal from vertex 0 to vertex 2
    points = [(-1.0, 0.0, -1.0), (1.0, 0.0, -1.0), (1.0, 0.0, 1.0), (-1.0, 0.0, 1.0)]
    indices = [0, 2, 1, 0, 3, 2]
    # Four slivers along that diagonal facing down, outnumbering the two floor faces
    for k in range(4):
        points.append((1.0 + 2.5e-7 * (k + 1), 0.0, 1.0))
        indices.extend((0, len(points) - 1, 2))
    points = wp.array(points, dtype=wp.vec3, device=device)
    mesh = wp.Mesh(points, wp.array(indices, dtype=int, device=device), wp.zeros_like(points))
    solver.setup_collider(collider_meshes=[mesh])
    collider = solver._mpm_model.collider
    collider.query_max_dist = 1.0

    # Points above and below the diagonal, and away from it
    queries = np.array(((0.5, 0.05, 0.5), (-0.3, 0.05, -0.3), (0.5, -0.05, 0.5), (0.5, 0.05, -0.2)), dtype=np.float32)
    distances = wp.empty(len(queries), dtype=float, device=device)
    state = model.state()
    wp.launch(
        _query_collision_distance,
        dim=len(queries),
        inputs=[wp.array(queries, dtype=wp.vec3, device=device), collider, state.body_q, state.body_qd, None],
        outputs=[distances],
        device=device,
    )
    above_diagonal, above_elsewhere, below_diagonal, above_away = distances.numpy()
    test.assertGreater(above_away, 0.04)
    test.assertAlmostEqual(above_diagonal, above_away, delta=1.0e-5)
    test.assertAlmostEqual(above_elsewhere, above_away, delta=1.0e-5)
    test.assertLess(below_diagonal, -0.04)


def test_collision_sdf_small_mesh_reindexing(test, device):
    """Preserve inside and outside signs under cyclic face reindexing at different mesh scales."""
    model = _make_mpm_particle_builder(gravity=(0.0, 0.0, 0.0)).finalize(device=device)
    solver = SolverImplicitMPM(model, _make_mpm_config())
    vertices = np.array(((0, 0, 0), (0.0005, 0, 0), (0, 0.0002, 0), (0, 0, 0.0008)), dtype=np.float32)
    faces = np.array(((0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)), dtype=np.int32)
    positions = np.array(
        ((0.0001, 0.00004, -0.003), (0.0001, -0.003, 0.0001), (-0.003, 0.00004, 0.0001), vertices.mean(axis=0)),
        dtype=np.float32,
    )
    state = model.state()
    distances = wp.empty(len(positions), dtype=float, device=device)
    for scale in (1.0, 100.0):
        points = wp.array(scale * vertices, dtype=wp.vec3, device=device)
        queries = wp.array(scale * positions, dtype=wp.vec3, device=device)
        for rotations in product(range(3), repeat=len(faces)):
            with test.subTest(scale=scale, rotations=rotations):
                indices = np.array([np.roll(face, rotation) for face, rotation in zip(faces, rotations, strict=True)])
                mesh = wp.Mesh(points, wp.array(indices.ravel(), dtype=int, device=device), wp.zeros_like(points))
                solver.setup_collider(collider_meshes=[mesh])
                collider = solver._mpm_model.collider
                collider.query_max_dist = 1.0
                collider.material_thickness.zero_()
                wp.launch(
                    _query_collision_distance,
                    dim=len(positions),
                    inputs=[queries, collider, state.body_q, state.body_qd, None],
                    outputs=[distances],
                    device=device,
                )
                actual = distances.numpy()
                np.testing.assert_allclose(actual[:3], scale * 0.003, rtol=1.0e-5)
                test.assertLess(actual[3], 0.0)


def test_collision_sdf_funnel_outlet(test, device):
    """Keep points below an open funnel outside despite unequal wall and rim areas."""
    model = _make_mpm_particle_builder(gravity=(0.0, 0.0, 0.0)).finalize(device=device)
    solver = SolverImplicitMPM(model, _make_mpm_config())
    vertices, indices = MPMViscousExample.create_funnel_mesh(0.01, 0.05, 0.2, 0.2)
    points = wp.array(vertices, dtype=wp.vec3, device=device)
    mesh = wp.Mesh(points, wp.array(indices, dtype=int, device=device), wp.zeros_like(points))
    solver.setup_collider(collider_meshes=[mesh])
    collider = solver._mpm_model.collider
    collider.query_max_dist = 1.0
    collider.material_thickness.zero_()
    positions = np.array(((0.005, 0.0, 0.15), (0.0075, 0.0, 0.17), (0.01, 0.0, 0.19)), dtype=np.float32)
    distances = wp.empty(len(positions), dtype=float, device=device)
    state = model.state()
    wp.launch(
        _query_collision_distance,
        dim=len(positions),
        inputs=[wp.array(positions, dtype=wp.vec3, device=device), collider, state.body_q, state.body_qd, None],
        outputs=[distances],
        device=device,
    )
    test.assertTrue(np.all(distances.numpy() >= 0.2 - positions[:, 2] - 1.0e-6))


def test_collision_sdf_zero_average_normal(test, device):
    """Use the closest face when opposing nearby surfaces cancel the average normal."""
    model = _make_mpm_particle_builder(gravity=(0.0, 0.0, 0.0)).finalize(device=device)
    solver = SolverImplicitMPM(model, _make_mpm_config())
    # The two sides of a thin slab are inside the normal-query radius.
    # Equal areas and opposite winding cancel their averaged normals.
    points = [(x, y, z) for y in (0.0, -0.0005) for x, z in ((-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0))]
    queries = [(0.2, 0.01, -0.3), (0.2, -0.0105, -0.3), (0.2, -0.0001, -0.3)]
    # Rotation leaves roundoff instead of an exactly zero sum.
    axis = wp.normalize(wp.vec3(1.0, 2.0, 3.0))
    rotation = np.array(wp.quat_to_matrix(wp.quat_from_axis_angle(axis, 0.37))).reshape(3, 3)
    for rotated in (False, True):
        with test.subTest(rotated=rotated):
            frame = rotation if rotated else np.eye(3)
            mesh_points = wp.array(np.array(points) @ frame.T, dtype=wp.vec3, device=device)
            indices = wp.array((0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7), dtype=int, device=device)
            mesh = wp.Mesh(mesh_points, indices, wp.zeros_like(mesh_points))
            solver.setup_collider(collider_meshes=[mesh])
            collider = solver._mpm_model.collider
            collider.query_max_dist = 1.0
            collider.material_thickness.zero_()
            distances = wp.empty(3, dtype=float, device=device)
            state = model.state()
            wp.launch(
                _query_collision_distance,
                dim=3,
                inputs=[
                    wp.array(np.array(queries) @ frame.T, dtype=wp.vec3, device=device),
                    collider,
                    state.body_q,
                    state.body_qd,
                    None,
                ],
                outputs=[distances],
                device=device,
            )
            above, below, inside = distances.numpy()
            test.assertAlmostEqual(float(above), 0.01, delta=1.0e-5)
            test.assertAlmostEqual(float(below), 0.01, delta=1.0e-5)
            test.assertLess(inside, 0.0)


def test_strain_modes_symmetric_cell(test, device):
    """Retain full-rank strain modes and uniform material parameters on a symmetric cell."""

    class ModeSolver(SolverImplicitMPM):
        def _build_strain_basis_transform(self, pic, scratch, inv_cell_volume):
            transform, coefficient_transform = super()._build_strain_basis_transform(pic, scratch, inv_cell_volume)
            self.element = int(pic.cell_indices.numpy().reshape(-1)[0])
            self.mode_count = transform.shape[1]
            self.modes = transform.numpy()[self.element].copy()
            self.mode_mass = (
                scratch.strain_node_particle_volume.numpy().reshape(-1, self.mode_count)[self.element].copy()
            )
            return transform, coefficient_transform

        def _solve_rheology(self, scratch, rigidity_operator):
            result = super()._solve_rheology(scratch, rigidity_operator)
            self.mode_yield_parameters = (
                scratch.strain_yield_parameters_field.dof_values.numpy()
                .reshape(-1, self.mode_count, 6)[self.element]
                .copy()
            )
            return result

    abscissae = (0.5 - 0.5 / np.sqrt(3.0), 0.5 + 0.5 / np.sqrt(3.0))
    positions = np.array(np.meshgrid(abscissae, abscissae, abscissae)).reshape(3, -1).T
    expected_yield = np.array((300.0 * np.sqrt(1.5), 150.0 * np.sqrt(1.5), 20.0, 60.0, 0.0, 1000.0))
    with wp.ScopedDevice(device):
        for integration_scheme in ("pic", "gimp"):
            for strain_basis in ("P1d", "Q1d"):
                with test.subTest(integration_scheme=integration_scheme, strain_basis=strain_basis):
                    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
                    SolverImplicitMPM.register_custom_attributes(builder)
                    for position in positions:
                        builder.add_particle(
                            pos=position,
                            vel=(0.0, 0.0, 0.0),
                            mass=0.125,
                            radius=0.25,
                            custom_attributes={
                                "mpm:young_modulus": 1.0e4,
                                "mpm:friction": 0.2,
                                "mpm:yield_pressure": 300.0,
                                "mpm:tensile_yield_ratio": 0.5,
                                "mpm:yield_stress": 20.0,
                                "mpm:viscosity": 10.0,
                            },
                        )
                    model = builder.finalize(device=device)
                    solver = ModeSolver(
                        model,
                        SolverImplicitMPM.Config(
                            voxel_size=1.0,
                            grid_type="fixed",
                            integration_scheme=integration_scheme,
                            strain_basis=strain_basis,
                            max_iterations=0,
                            warmstart_mode="none",
                        ),
                    )
                    state = model.state()
                    solver.step(state, state, None, None, 0.01)
                    test.assertTrue(np.all(solver.mode_mass > 1.0e-6))
                    test.assertEqual(np.linalg.matrix_rank(solver.modes), solver.mode_count)
                    np.testing.assert_allclose(
                        solver.mode_yield_parameters,
                        np.tile(expected_yield, (solver.mode_count, 1)),
                        rtol=2.0e-4,
                        atol=2.0e-4,
                    )


@wp.kernel
def _flow_rule_viscosity_probe(
    volumes: wp.array[float],
    viscosities: wp.array[float],
    actual: wp.array[YieldParamVec],
    expected: wp.array[YieldParamVec],
):
    i = wp.tid()
    diagonal = YieldParamVec(1.0)
    rhs = YieldParamVec(0.0, 0.3, -0.2, 0.1, 0.0, 0.0)
    parameters = YieldParamVec(100.0, 100.0, 0.0, 0.0, 0.0, viscosities[i])
    actual[i] = wp.static(make_solve_flow_rule(True, False))(diagonal, rhs, YieldParamVec(0.0), parameters, volumes[i])
    expected[i] = wp.static(make_solve_flow_rule(False, False))(
        diagonal, rhs, YieldParamVec(0.0), parameters, volumes[i]
    )


def test_flow_rule_empty_node_viscosity(test, device):
    """Keep empty viscous modes finite without changing positive-volume viscosity."""
    volumes = wp.array((0.0, 0.0, 1.0), dtype=float, device=device)
    viscosities = wp.array((0.0, 10.0, 10.0), dtype=float, device=device)
    actual = wp.empty(3, dtype=YieldParamVec, device=device)
    expected = wp.empty_like(actual)
    wp.launch(
        _flow_rule_viscosity_probe, dim=3, inputs=[volumes, viscosities], outputs=[actual, expected], device=device
    )
    values, reference = actual.numpy(), expected.numpy()
    test.assertTrue(np.isfinite(values).all())
    np.testing.assert_allclose(values[:2], reference[:2], atol=1.0e-6)
    np.testing.assert_allclose(values[2], reference[2] / 11.0, atol=1.0e-6)


def test_inactive_viscous_particles(test, device):
    """Keep dormant viscous particles finite through activation alongside elastic material."""
    builder = newton.ModelBuilder(gravity=(0.0, -9.81, 0.0))
    SolverImplicitMPM.register_custom_attributes(builder)
    for i in range(10):
        syrup = i >= 4
        position = (
            (0.025 + 0.05 * (i % 2), 0.025 + 0.05 * ((i // 2) % 2), 0.025 + 0.05 * (i // 4))
            if i < 8
            else (0.035 + 0.02 * (i - 8), 0.065, 0.065)
        )
        builder.add_particle(
            pos=position,
            vel=(0.1 if syrup and i < 8 else 0.0, 0.0, 0.0),
            mass=0.125,
            radius=0.025,
            flags=newton.ParticleFlags.ACTIVE if i < 8 else 0,
            custom_attributes={
                "mpm:young_modulus": 1.0e4,
                "mpm:friction": 0.0,
                "mpm:viscosity": 1000.0 if syrup else 0.0,
                "mpm:tensile_yield_ratio": 1.0,
                "mpm:yield_stress": 0.0 if syrup else 300.0,
            },
        )
    model = builder.finalize(device=device)
    solver = SolverImplicitMPM(
        model,
        SolverImplicitMPM.Config(
            voxel_size=0.1,
            grid_type="fixed",
            grid_padding=1,
            strain_basis="pic32",
            solver="jacobi",
            max_iterations=50,
            tolerance=0.0,
        ),
    )
    state = model.state()
    initial = state.particle_q.numpy().copy()
    np.testing.assert_array_equal(solver._mpm_model.material_particle_volume.numpy()[-2:], 0.0)

    def assert_finite():
        for array in (
            state.particle_q,
            state.particle_qd,
            state.mpm.particle_stress,
            state.mpm.particle_qd_grad,
            state.mpm.particle_elastic_strain,
            state.mpm.particle_Jp,
        ):
            test.assertTrue(np.isfinite(array.numpy()).all())

    solver.step(state, state, None, None, 1.0 / 240.0)
    assert_finite()
    binned = solver._scratchpad.density_pic.cell_particle_indices.numpy()
    np.testing.assert_array_equal(np.sort(binned[binned >= 0]), np.arange(8))
    np.testing.assert_array_equal(state.particle_q.numpy()[-2:], initial[-2:])
    np.testing.assert_array_equal(state.particle_qd.numpy()[-2:], 0.0)

    flags = model.particle_flags.numpy()
    flags[-2] |= int(newton.ParticleFlags.ACTIVE)
    model.particle_flags.assign(flags)
    solver.notify_model_changed(newton.ModelFlags.PARTICLE_PROPERTIES)
    test.assertGreater(solver._mpm_model.material_particle_volume.numpy()[-2], 0.0)
    solver.step(state, state, None, None, 1.0 / 240.0)
    assert_finite()
    np.testing.assert_array_equal(state.particle_q.numpy()[-1], initial[-1])
    test.assertLess(state.particle_q.numpy()[-2, 1], initial[-2, 1])


def test_sparse_grid_node_planes_align_with_dense(test, device):
    """Align sparse Nanogrid node planes to whole voxels like dense Grid3D."""
    voxel_size = 0.05

    def build_model(*, multiworld: bool = False, active: bool = True):
        if multiworld:
            builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
            SolverImplicitMPM.register_custom_attributes(builder)
            for offset_x in (0.0, 0.25):
                world = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
                SolverImplicitMPM.register_custom_attributes(world)
                world.add_particle(
                    pos=(offset_x + 0.012, 0.013, 0.014),
                    vel=(0.0, 0.0, 0.0),
                    mass=1.0,
                    radius=0.01,
                    flags=int(newton.ParticleFlags.ACTIVE) if active else 0,
                )
                builder.add_world(world)
            return builder.finalize(device=device)
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        SolverImplicitMPM.register_custom_attributes(builder)
        builder.add_particle(
            pos=(0.012, -0.013, 0.014),
            vel=(0.0, 0.0, 0.0),
            mass=1.0,
            radius=0.01,
            flags=int(newton.ParticleFlags.ACTIVE) if active else 0,
        )
        return builder.finalize(device=device)

    with wp.ScopedDevice(device):
        for label, multiworld, active, padding in (
            ("single_pad0", False, True, 0),
            ("single_pad1", False, True, 1),
            ("multiworld_pad1", True, True, 1),
            ("single_empty", False, False, 0),
            ("multiworld_empty", True, False, 0),
        ):
            with test.subTest(case=label):
                model = build_model(multiworld=multiworld, active=active)
                state = model.state()
                sparse_solver = SolverImplicitMPM(
                    model,
                    SolverImplicitMPM.Config(
                        voxel_size=voxel_size,
                        grid_type="sparse",
                        grid_padding=padding,
                        separate_worlds=multiworld,
                    ),
                )
                dense_solver = SolverImplicitMPM(
                    model,
                    SolverImplicitMPM.Config(
                        voxel_size=voxel_size,
                        grid_type="dense",
                        grid_padding=padding,
                        separate_worlds=multiworld,
                    ),
                )
                sparse_grid = sparse_solver._allocate_grid(
                    state.particle_q,
                    model.particle_flags,
                    voxel_size,
                    sparse_solver.temporary_store,
                    padding_voxels=padding,
                )
                dense_grid = dense_solver._allocate_grid(
                    state.particle_q,
                    model.particle_flags,
                    voxel_size,
                    dense_solver.temporary_store,
                    padding_voxels=padding,
                )
                sparse_nodes = fem.make_polynomial_space(sparse_grid, degree=1).node_positions().numpy() / voxel_size
                dense_nodes = fem.make_polynomial_space(dense_grid, degree=1).node_positions().numpy() / voxel_size
                np.testing.assert_allclose(sparse_nodes, np.round(sparse_nodes), atol=1.0e-5)
                np.testing.assert_allclose(dense_nodes, np.round(dense_nodes), atol=1.0e-5)
                sparse_unique = {tuple(np.round(p).astype(int)) for p in sparse_nodes}
                dense_unique = {tuple(np.round(p).astype(int)) for p in dense_nodes}
                test.assertTrue(sparse_unique.issubset(dense_unique))

        corner_offsets = np.array(
            [(dx, dy, dz) for dx in (0.0, 1.0) for dy in (0.0, 1.0) for dz in (0.0, 1.0)],
            dtype=np.float32,
        )
        for label, multiworld in (("single_rebuildable", False), ("multiworld_rebuildable", True)):
            with test.subTest(case=label):
                world_builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
                SolverImplicitMPM.register_custom_attributes(world_builder)
                world_builder.add_particle(pos=(0.025, 0.025, 0.025), vel=(2.0, 0.0, 0.0), mass=1.0, radius=0.01)
                if multiworld:
                    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
                    SolverImplicitMPM.register_custom_attributes(builder)
                    builder.add_world(world_builder)
                    builder.add_world(world_builder)
                else:
                    builder = world_builder
                model = builder.finalize(device=device)
                state = model.state()
                solver = SolverImplicitMPM(
                    model,
                    SolverImplicitMPM.Config(
                        voxel_size=voxel_size,
                        grid_type="sparse",
                        grid_padding=0,
                        separate_worlds=multiworld,
                        max_active_cell_count=64,
                    ),
                )
                for _ in range(3):
                    solver.step(state, state, None, None, 0.05)
                    grid = solver._scratchpad.grid
                    n_cells = grid.cell_grid.get_active_stats().voxel_count
                    test.assertGreater(n_cells, 0)
                    info = grid.cell_grid.get_grid_info()
                    local_ijk = grid._cell_ijk.numpy()[:n_cells].astype(np.float32)
                    if multiworld:
                        env_ids = grid._cell_env.numpy()[:n_cells]
                        local_ijk = local_ijk - grid._env_offsets.numpy()[env_ids].astype(np.float32)
                    transform = np.asarray(info.transform_matrix, dtype=np.float32).reshape(3, 3)
                    translation = np.asarray(info.translation, dtype=np.float32)
                    uvw = local_ijk[:, None, :] + corner_offsets[None, :, :] - 0.5
                    corners = (uvw @ transform.T + translation) / voxel_size
                    np.testing.assert_allclose(corners, np.round(corners), atol=1.0e-5)

        # GIMP overlap across a whole-voxel cell face (x = 1.0) should match dense and sparse.
        with test.subTest(case="gimp_whole_voxel_face"):
            builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
            SolverImplicitMPM.register_custom_attributes(builder)
            builder.add_particle(pos=(0.9, 0.4, 0.4), vel=(0.0, 0.0, 0.0), mass=1.0, radius=0.2)
            model = builder.finalize(device=device)
            state = model.state()
            for grid_type in ("sparse", "dense"):
                solver = SolverImplicitMPM(
                    model,
                    SolverImplicitMPM.Config(
                        voxel_size=1.0,
                        grid_type=grid_type,
                        grid_padding=0,
                        integration_scheme="gimp",
                    ),
                )
                pic = solver._particles_to_cells(state.particle_q)
                test.assertEqual(pic.active_cell_count(), 2)
                nodes = fem.make_polynomial_space(pic.domain.geometry, degree=1).node_positions().numpy()
                np.testing.assert_allclose(nodes, np.round(nodes), atol=1.0e-5)


def test_sparse_and_dense_viscous_film_speed_match(test, device):
    """Match inclined viscous film speed on z=0 between sparse and dense grids."""
    rho, eta, theta_deg = 1100.0, 20.0, 10.0
    h_film, length, width = 0.02, 0.04, 0.01
    voxel_size, dt = 0.005, 5.0e-3
    spacing = 0.5 * voxel_size
    steps = 12

    def run_film(grid_type: str) -> float:
        with wp.ScopedDevice(device):
            builder = newton.ModelBuilder()
            SolverImplicitMPM.register_custom_attributes(builder)
            builder.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=1.0))
            for side in (1.0, -1.0):
                builder.add_shape_box(
                    -1,
                    xform=wp.transform(
                        (0.0, side * (0.5 * width + 0.005 + 0.25 * voxel_size), 1.5 * h_film),
                        wp.quat_identity(),
                    ),
                    hx=0.5 * (length + 0.2),
                    hy=0.005,
                    hz=1.5 * h_film,
                    cfg=newton.ModelBuilder.ShapeConfig(mu=1.0e-3),
                )
            dims = [int(round(length / spacing)), int(round(width / spacing)), int(round(h_film / spacing))]
            builder.add_particle_grid(
                pos=wp.vec3(-0.5 * length + 0.5 * spacing, -0.5 * width + 0.5 * spacing, 0.5 * spacing),
                rot=wp.quat_identity(),
                vel=wp.vec3(0.0),
                dim_x=dims[0],
                dim_y=dims[1],
                dim_z=dims[2],
                cell_x=spacing,
                cell_y=spacing,
                cell_z=spacing,
                mass=rho * spacing**3,
                jitter=0.0,
                radius_mean=0.5 * spacing,
            )
            model = builder.finalize(device=device)
            model.mpm.viscosity.fill_(eta)
            model.mpm.friction.fill_(0.0)
            theta = np.radians(theta_deg)
            gravity = np.array([9.81 * np.sin(theta), 0.0, -9.81 * np.cos(theta)], dtype=np.float32)
            model.gravity.assign(np.tile(gravity, (model.gravity.shape[0], 1)))

            solver = SolverImplicitMPM(
                model,
                SolverImplicitMPM.Config(voxel_size=voxel_size, grid_type=grid_type),
            )
            s0, s1 = model.state(), model.state()
            p0 = s0.particle_q.numpy().copy()
            mid = np.abs(p0[:, 0]) < length / 4.0
            q_mid = None
            for step_idx in range(1, steps + 1):
                solver.step(s0, s1, None, None, dt)
                s0, s1 = s1, s0
                if step_idx == steps // 2:
                    q_mid = s0.particle_q.numpy().copy()
            q_end = s0.particle_q.numpy().copy()
            return float((q_end[mid, 0] - q_mid[mid, 0]).mean() / ((steps - steps // 2) * dt))

    sparse_speed = run_film("sparse")
    dense_speed = run_film("dense")
    test.assertGreater(dense_speed, 0.0)
    test.assertAlmostEqual(sparse_speed / dense_speed, 1.0, delta=0.02)


class TestImplicitMPM(unittest.TestCase):
    pass


add_function_test(TestImplicitMPM, "test_stress_virtual_work", test_stress_virtual_work, devices=devices)
add_function_test(
    TestImplicitMPM, "test_point_warmstart_unbinned_particles", test_point_warmstart_unbinned_particles, devices=devices
)
add_function_test(TestImplicitMPM, "test_delassus_majorizer", test_delassus_majorizer, devices=devices)
add_function_test(TestImplicitMPM, "test_coupled_iteration_bound", test_coupled_iteration_bound, devices=devices)
add_function_test(TestImplicitMPM, "test_reconstruction_factors", test_reconstruction_factors, devices=devices)
add_function_test(
    TestImplicitMPM,
    "test_reconstruction_preserves_unilateral_shift",
    test_reconstruction_preserves_unilateral_shift,
    devices=devices,
)
add_function_test(TestImplicitMPM, "test_majorized_rheology_solve", test_majorized_rheology_solve, devices=devices)
add_function_test(TestImplicitMPM, "test_majorizer_capture", test_majorizer_capture, devices=get_cuda_test_devices())
add_function_test(
    TestImplicitMPM,
    "test_rheology_residual_inactive_strain_nodes",
    test_rheology_residual_inactive_strain_nodes,
    devices=devices,
)
add_function_test(TestImplicitMPM, "test_strain_cell_velocity_cache", test_strain_cell_velocity_cache, devices=devices)
add_function_test(
    TestImplicitMPM,
    "test_strain_cell_velocity_cache_capture",
    test_strain_cell_velocity_cache,
    devices=get_cuda_test_devices(),
    capture=True,
)
add_function_test(
    TestImplicitMPM,
    "test_majorized_rheology_capture",
    test_majorized_rheology_solve,
    devices=get_cuda_test_devices(),
    capture=True,
)
add_function_test(
    TestImplicitMPM,
    "test_assembled_elastic_stiffness",
    test_assembled_elastic_stiffness,
    devices=devices,
)


add_function_test(
    TestImplicitMPM,
    "test_sparse_contact_preserves_first_interpolation",
    test_sparse_contact_preserves_first_interpolation,
    devices=basic_cuda_devices,
)


add_function_test(
    TestImplicitMPM,
    "test_expanded_iterative_solver_names",
    test_expanded_iterative_solver_names,
    devices=basic_devices,
)


add_function_test(
    TestImplicitMPM,
    "test_array_squared_norm_batches",
    test_array_squared_norm_batches,
    devices=basic_devices,
)

add_function_test(
    TestImplicitMPM,
    "test_linear_solver_result_norms",
    test_linear_solver_result_norms,
    devices=basic_devices,
)

add_function_test(
    TestImplicitMPM,
    "test_multiworld_residual_tolerance_scales",
    test_multiworld_residual_tolerance_scales,
    devices=basic_devices,
)

add_function_test(
    TestImplicitMPM,
    "test_multiworld_cr_matches_independent",
    test_multiworld_cr_matches_independent,
    devices=basic_devices,
)

add_function_test(
    TestImplicitMPM,
    "test_multiworld_dense_pic_matches_independent",
    test_multiworld_dense_pic_matches_independent,
    devices=basic_devices,
)

add_function_test(
    TestImplicitMPM,
    "test_multiworld_dense_gimp_matches_independent",
    test_multiworld_dense_gimp_matches_independent,
    devices=basic_devices,
)

add_function_test(
    TestImplicitMPM,
    "test_multiworld_fixed_pic_matches_independent",
    test_multiworld_fixed_pic_matches_independent,
    devices=basic_cuda_devices,
)

add_function_test(
    TestImplicitMPM,
    "test_multiworld_nonlinear_convergence_is_independent",
    test_multiworld_nonlinear_convergence_is_independent,
    devices=basic_devices,
)

add_function_test(
    TestImplicitMPM,
    "test_multiworld_mixed_compliance_is_independent",
    test_multiworld_mixed_compliance_is_independent,
    devices=basic_devices,
)

add_function_test(
    TestImplicitMPM,
    "test_multiworld_fixed_outer_graph_matches_eager",
    test_multiworld_fixed_outer_graph_matches_eager,
    devices=basic_cuda_devices,
)

add_function_test(
    TestImplicitMPM,
    "test_multiworld_fixed_outer_graph_convergence_matches_eager",
    test_multiworld_fixed_outer_graph_matches_eager,
    devices=basic_cuda_devices,
    convergence=True,
)

add_function_test(
    TestImplicitMPM,
    "test_multiworld_fixed_capped_jacobi_matches_uncapped",
    test_multiworld_fixed_capped_jacobi_matches_uncapped,
    devices=basic_cuda_devices,
)

add_function_test(
    TestImplicitMPM,
    "test_multiworld_sparse_pic_matches_independent",
    test_multiworld_sparse_pic_matches_independent,
    devices=basic_cuda_devices,
)

add_function_test(
    TestImplicitMPM,
    "test_multiworld_sparse_gimp_matches_independent",
    test_multiworld_sparse_gimp_matches_independent,
    devices=basic_cuda_devices,
)

add_function_test(
    TestImplicitMPM,
    "test_small_iteration_budget_holds_ground",
    test_small_iteration_budget_holds_ground,
    # CUDA runs this budget through the captured-graph path, which already rounds up.
    devices=["cpu"],
)

add_function_test(
    TestImplicitMPM,
    "test_unbinned_particles_keep_state",
    test_unbinned_particles_keep_state,
    devices=basic_cuda_devices,
)

add_function_test(
    TestImplicitMPM, "test_inactive_particles_keep_frames", test_inactive_particles_keep_frames, devices=devices
)

add_function_test(
    TestImplicitMPM,
    "test_capped_pic_strain_grid_types",
    test_capped_pic_strain_grid_types,
    devices=basic_devices,
)

add_function_test(
    TestImplicitMPM,
    "test_multiworld_sparse_gs_identical_worlds",
    test_multiworld_sparse_gs_identical_worlds,
    devices=basic_cuda_devices,
)

add_function_test(
    TestImplicitMPM,
    "test_multiworld_sparse_empty_worlds_padding_matches_independent",
    test_multiworld_sparse_empty_worlds_padding_matches_independent,
    devices=basic_cuda_devices,
)

add_function_test(
    TestImplicitMPM,
    "test_multiworld_isolation_is_opt_in",
    test_multiworld_isolation_is_opt_in,
    devices=basic_devices,
)

add_function_test(
    TestImplicitMPM,
    "test_empty_particle_model_rejected",
    test_empty_particle_model_rejected,
    devices=basic_devices,
)

add_function_test(
    TestImplicitMPM,
    "test_multiworld_global_particles_rejected",
    test_multiworld_global_particles_rejected,
    devices=basic_devices,
)

add_function_test(
    TestImplicitMPM,
    "test_particle_force_input",
    test_particle_force_input,
    devices=basic_devices,
)

add_function_test(
    TestImplicitMPM,
    "test_shape_adhesion_attribute",
    test_shape_adhesion_attribute,
    devices=basic_devices,
)

add_function_test(
    TestImplicitMPM,
    "test_convex_hull_collider_matches_mesh_collider",
    test_convex_hull_collider_matches_mesh_collider,
    devices=basic_devices,
)

add_function_test(
    TestImplicitMPM,
    "test_collider_face_materials",
    test_collider_face_materials,
    devices=basic_devices,
)

add_function_test(
    TestImplicitMPM,
    "test_single_world_global_particles_supported",
    test_single_world_global_particles_supported,
    devices=basic_devices,
)

add_function_test(
    TestImplicitMPM,
    "test_multiworld_default_shared_grid_accepts_global_particles",
    test_multiworld_default_shared_grid_accepts_global_particles,
    devices=basic_devices,
)

add_function_test(
    TestImplicitMPM,
    "test_multiworld_invalid_particle_world_rejected",
    test_multiworld_invalid_particle_world_rejected,
    devices=basic_devices,
)

add_function_test(
    TestImplicitMPM,
    "test_multiworld_shared_grid_couples_worlds",
    test_multiworld_shared_grid_couples_worlds,
    devices=basic_devices,
)

add_function_test(
    TestImplicitMPM,
    "test_multiworld_collider_world_validation",
    test_multiworld_collider_world_validation,
    devices=basic_devices,
)

add_function_test(
    TestImplicitMPM,
    "test_multiworld_collision_sdf_filters_stable_colliders",
    test_multiworld_collision_sdf_filters_stable_colliders,
    devices=basic_devices,
)

add_function_test(
    TestImplicitMPM,
    "test_multiworld_rasterize_collider_node_environments",
    test_multiworld_rasterize_collider_node_environments,
    devices=basic_devices,
)

add_function_test(
    TestImplicitMPM,
    "test_multiworld_project_outside_filters_particle_world",
    test_multiworld_project_outside_filters_particle_world,
    devices=basic_devices,
)

add_function_test(
    TestImplicitMPM,
    "test_multiworld_render_grains_follow_particle_world",
    test_multiworld_render_grains_follow_particle_world,
    devices=basic_devices,
)

add_function_test(
    TestImplicitMPM,
    "test_multiworld_global_dynamic_collider_rejected",
    test_multiworld_global_dynamic_collider_rejected,
    devices=basic_devices,
)

add_function_test(
    TestImplicitMPM,
    "test_multiworld_global_kinematic_collider_supported",
    test_multiworld_global_kinematic_collider_supported,
    devices=basic_devices,
)

add_function_test(
    TestImplicitMPM,
    "test_multiworld_masked_reset_refreshes_global_kinematic_collider_history",
    test_multiworld_masked_reset_refreshes_global_kinematic_collider_history,
    devices=basic_devices,
)

add_function_test(
    TestImplicitMPM,
    "test_multiworld_local_dynamic_collider_and_mass_override",
    test_multiworld_local_dynamic_collider_and_mass_override,
    devices=basic_devices,
)

add_function_test(
    TestImplicitMPM,
    "test_multiworld_default_static_colliders_grouped_by_world",
    test_multiworld_default_static_colliders_grouped_by_world,
    devices=basic_devices,
)

add_function_test(
    TestImplicitMPM,
    "test_multiworld_external_collider_world_count_mismatch",
    test_multiworld_external_collider_world_count_mismatch,
    devices=basic_devices,
)

add_function_test(
    TestImplicitMPM,
    "test_shared_solver_globalizes_external_multiworld_colliders",
    test_shared_solver_globalizes_external_multiworld_colliders,
    devices=basic_devices,
)

add_function_test(
    TestImplicitMPM,
    "test_multiworld_masked_reset_uses_external_collider_body_world",
    test_multiworld_masked_reset_uses_external_collider_body_world,
    devices=basic_devices,
)

add_function_test(
    TestImplicitMPM,
    "test_pic_strain_basis_empty_cells",
    test_pic_strain_basis_empty_cells,
    devices=devices,
)

add_function_test(
    TestImplicitMPM, "test_sand_cube_on_plane", test_sand_cube_on_plane, devices=devices, check_output=False
)

add_function_test(
    TestImplicitMPM,
    "test_finite_difference_collider_velocity",
    test_finite_difference_collider_velocity,
    devices=devices,
    check_output=False,
)

add_function_test(
    TestImplicitMPM,
    "test_cg_rheology_whole_step_graph_capture",
    test_cg_rheology_whole_step_graph_capture,
    devices=devices,
    check_output=False,
)

add_function_test(
    TestImplicitMPM,
    "test_bspline_velocity_sparse_whole_step_graph_capture",
    test_bspline_velocity_sparse_whole_step_graph_capture,
    devices=basic_cuda_devices,
    check_output=False,
)

add_function_test(
    TestImplicitMPM,
    "test_proxy_particle_gravity_is_not_coupling_feedback",
    test_proxy_particle_gravity_is_not_coupling_feedback,
    devices=devices,
    check_output=False,
)

add_function_test(
    TestImplicitMPM,
    "test_proxy_mass_scale_with_kinematic_collider",
    test_proxy_mass_scale_with_kinematic_collider,
    devices=devices,
    check_output=False,
)

add_function_test(
    TestImplicitMPM,
    "test_proxy_rewind_leaves_rigid_colliders_alone",
    test_proxy_rewind_leaves_rigid_colliders_alone,
    devices=devices,
    check_output=False,
)

add_function_test(
    TestImplicitMPM,
    "test_proxy_body_gravity_uses_global_world_entry",
    test_proxy_body_gravity_uses_global_world_entry,
    devices=devices,
    check_output=False,
)

add_function_test(
    TestImplicitMPM,
    "test_proxy_rewind_gravity_follows_collider_mass_updates",
    test_proxy_rewind_gravity_follows_collider_mass_updates,
    devices=devices,
    check_output=False,
)

add_function_test(
    TestImplicitMPM,
    "test_backward_collider_motion_after_mode_switch_uses_proxy_velocity",
    test_backward_collider_motion_after_mode_switch_uses_proxy_velocity,
    devices=devices,
    check_output=False,
)

add_function_test(
    TestImplicitMPM,
    "test_backward_collider_motion_keeps_pose_of_bodies_missing_from_external_colliders",
    test_backward_collider_motion_keeps_pose_of_bodies_missing_from_external_colliders,
    devices=devices,
    check_output=False,
)
add_function_test(
    TestImplicitMPM,
    "test_proxy_wrench_torque_is_about_model_com",
    test_proxy_wrench_torque_is_about_model_com,
    devices=devices,
    check_output=False,
)

add_function_test(
    TestImplicitMPM,
    "test_proxy_box_rests_on_sand_independent_of_mpm_substeps",
    test_proxy_box_rests_on_sand_independent_of_mpm_substeps,
    devices=basic_cuda_devices,
    check_output=False,
)


add_function_test(
    TestImplicitMPM,
    "test_collision_triangle_pseudonormal",
    test_collision_triangle_pseudonormal,
    devices=devices,
)
add_function_test(
    TestImplicitMPM, "test_collision_normal_corner_angles", test_collision_normal_corner_angles, devices=devices
)
add_function_test(
    TestImplicitMPM,
    "test_collision_sdf_sign_with_sliver_faces",
    test_collision_sdf_sign_with_sliver_faces,
    devices=devices,
)
add_function_test(
    TestImplicitMPM,
    "test_collision_sdf_small_mesh_reindexing",
    test_collision_sdf_small_mesh_reindexing,
    devices=devices,
)
add_function_test(
    TestImplicitMPM, "test_collision_sdf_funnel_outlet", test_collision_sdf_funnel_outlet, devices=devices
)
add_function_test(
    TestImplicitMPM, "test_collision_sdf_zero_average_normal", test_collision_sdf_zero_average_normal, devices=devices
)
add_function_test(
    TestImplicitMPM, "test_strain_modes_symmetric_cell", test_strain_modes_symmetric_cell, devices=devices
)
add_function_test(
    TestImplicitMPM, "test_flow_rule_empty_node_viscosity", test_flow_rule_empty_node_viscosity, devices=devices
)


def test_ellipsoid_collider_impulse(test, device):
    """Support ``GeoType.ELLIPSOID`` colliders and accumulate finite contact impulses."""
    builder = _make_mpm_particle_builder(gravity=(0.0, -9.81, 0.0), velocity=(0.0, -1.0, 0.0))
    body = builder.add_body(xform=wp.transform((0.05, -0.12, 0.05), wp.quat_identity()), mass=1.0)
    builder.add_shape_ellipsoid(body, rx=0.35, ry=0.12, rz=0.25)
    model = builder.finalize(device=device)

    config = _make_mpm_config(grid_type="sparse")
    solver, state = _step_mpm(model, config, step_count=8, dt=0.01)

    end_pos = state.particle_q.numpy()
    test.assertTrue(np.isfinite(end_pos).all())
    test.assertGreater(float(np.min(end_pos[:, 1])), -0.05)

    impulses, _positions, collider_ids = solver.collect_collider_impulses(state)
    impulses_np = impulses.numpy()
    collider_ids_np = collider_ids.numpy()
    active = np.flatnonzero(collider_ids_np == body)
    test.assertGreater(active.size, 0)
    test.assertTrue(np.isfinite(impulses_np[active]).all())
    test.assertLess(float(np.sum(impulses_np[active, 1])), 0.0)


add_function_test(TestImplicitMPM, "test_inactive_viscous_particles", test_inactive_viscous_particles, devices=devices)
add_function_test(
    TestImplicitMPM, "test_ellipsoid_collider_impulse", test_ellipsoid_collider_impulse, devices=basic_devices
)
add_function_test(
    TestImplicitMPM,
    "test_sparse_grid_node_planes_align_with_dense",
    test_sparse_grid_node_planes_align_with_dense,
    devices=devices,
)
add_function_test(
    TestImplicitMPM,
    "test_sparse_and_dense_viscous_film_speed_match",
    test_sparse_and_dense_viscous_film_speed_match,
    devices=basic_devices,
)

if __name__ == "__main__":
    unittest.main(verbosity=2, failfast=True)
