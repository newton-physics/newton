# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check SolverVBD gradients and the boundary of supported recording."""

import unittest
from functools import partial

import numpy as np
import warp as wp
from warp.autograd import gradcheck

import newton
from newton._src.solvers.vbd.particle_vbd_kernels import (
    TILE_SIZE_TRI_MESH_ELASTICITY_SOLVE,
    _particle_correction,
    _reduce_particle_tile,
    _scalar_native_evaluate_tet,
    _scalar_native_stage_points,
    _scalar_native_stage_tet,
)
from newton.tests.unittest_utils import add_function_test, get_cuda_test_devices, get_test_devices


def test_vbd_prediction_gradients(test, device):
    """Propagate independent position and velocity seeds through each particle branch."""
    dt = 0.25
    active = newton.ParticleFlags.ACTIVE
    builder = newton.ModelBuilder(gravity=(0.0, -2.0, -8.0))
    builder.add_particles(
        pos=[(float(i), 0.0, 0.0) for i in range(5)],
        vel=[(1.0, 2.0, -1.0)] * 5,
        mass=[2.0, 0.0, 2.0, 2.0, 4.0],
        flags=[0, active, active | newton.ParticleFlags.KINEMATIC, active, active],
    )
    builder.color()
    model = builder.finalize(device=device, requires_grad=True)
    solver = newton.solvers.SolverVBD(model, iterations=0)
    control = model.control()
    control.particle_target_q.fill_(wp.vec3(2.0, 0.25, 0.0))
    state_in, state_out = model.state(), model.state()
    force = np.arange(15, dtype=np.float32).reshape(5, 3) - 6.0
    state_in.particle_f.assign(force)
    with wp.Tape() as tape:
        solver.step(state_in, state_out, control, None, dt)

    # A later step can release a kinematic particle or replace the applied load.
    model.particle_flags.fill_(int(active))
    state_in.clear_forces()
    q_seed = np.array([[1, 2, -1], [0, 1, 3], [1, -2, 0], [-2, 3, 1], [2, 1, 0]], dtype=np.float32)
    v_seed = np.array([[2, 1, 0], [1, 2, -1], [3, 1, 2], [0, 2, -1], [1, 0, 3]], dtype=np.float32)
    tape.backward(
        grads={
            state_out.particle_q: wp.array(q_seed, dtype=wp.vec3, device=device),
            state_out.particle_qd: wp.array(v_seed, dtype=wp.vec3, device=device),
        }
    )

    # The kinematic particle's velocity is (target - start) / dt. Dynamic particles share gravity.
    start_grad = q_seed.copy()
    start_grad[2] = -v_seed[2] / dt
    target_grad = np.zeros_like(q_seed)
    target_grad[2] = q_seed[2] + v_seed[2] / dt
    velocity_grad = np.zeros_like(q_seed)
    velocity_grad[3:] = dt * q_seed[3:] + v_seed[3:]
    acceleration_grad = dt * velocity_grad
    gravity_grad = np.zeros_like(model.gravity.numpy())
    gravity_grad[model.particle_world.numpy()[3]] = acceleration_grad.sum(axis=0)
    np.testing.assert_array_equal(state_in.particle_q.grad.numpy(), start_grad)
    np.testing.assert_array_equal(control.particle_target_q.grad.numpy(), target_grad)
    np.testing.assert_array_equal(state_in.particle_qd.grad.numpy(), velocity_grad)
    np.testing.assert_array_equal(
        state_in.particle_f.grad.numpy(), acceleration_grad * model.particle_inv_mass.numpy()[:, None]
    )
    np.testing.assert_array_equal(model.particle_inv_mass.grad.numpy(), (acceleration_grad * force).sum(axis=1))
    np.testing.assert_array_equal(model.gravity.grad.numpy(), gravity_grad)


@wp.kernel
def _squared_position(q: wp.array[wp.vec3], loss: wp.array[float]):
    loss[0] = wp.dot(q[0], q[0])


def test_vbd_prediction_rollout(test, device):
    """Preserve an earlier loss's inputs and accumulate force gradients with two solvers on one tape."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    builder.add_particle(pos=(1.0, 0.0, 0.0), vel=(0.0, 0.0, 0.0), mass=2.0)
    builder.color()
    model = builder.finalize(device=device, requires_grad=True)
    first = newton.solvers.SolverVBD(model, iterations=0)
    second = newton.solvers.SolverVBD(model, iterations=0)
    a, b, c = model.state(), model.state(), model.state()
    a.particle_f.fill_(wp.vec3(4.0, 0.0, 0.0))
    b.particle_f = a.particle_f
    loss = wp.zeros(1, dtype=float, device=device, requires_grad=True)
    with wp.Tape() as tape:
        wp.launch(_squared_position, dim=1, inputs=[a.particle_q], outputs=[loss], device=device)
        first.step(a, b, None, None, 0.5)
        # Backward for _squared_position reads a.particle_q again.
        with test.assertRaisesRegex(ValueError, "overlapping"):
            second.step(b, a, None, None, 0.5)
        second.step(b, c, None, None, 0.5)

    # The second position includes three copies of dt**2 * force / mass.
    seed = wp.array([[1.0, 0.0, 0.0]], dtype=wp.vec3, device=device)
    for scale in (1, 2):
        tape.backward(loss, grads={c.particle_q: seed})
        np.testing.assert_array_equal(a.particle_q.grad.numpy()[0], (3.0 * scale, 0.0, 0.0))
        np.testing.assert_array_equal(a.particle_f.grad.numpy()[0], (0.375 * scale, 0.0, 0.0))
        np.testing.assert_array_equal(model.particle_inv_mass.grad.numpy(), [3.0 * scale])
    for state, x in ((a, 1.0), (b, 1.5), (c, 2.5)):
        np.testing.assert_array_equal(state.particle_q.numpy()[0], (x, 0.0, 0.0))
    tape.zero()
    for array in (a.particle_q, a.particle_f, model.particle_inv_mass):
        np.testing.assert_array_equal(array.grad.numpy(), 0.0)


def test_vbd_prediction_buffers(test, device):
    """Reject overlapping destinations before writing and release them on tape reset."""
    builder = newton.ModelBuilder()
    builder.add_particle(pos=(0.0, 0.0, 1.0), vel=wp.vec3(0.0), mass=1.0)
    builder.color()
    model = builder.finalize(device=device, requires_grad=True)
    solver = newton.solvers.SolverVBD(model, iterations=0)
    a, b = model.state(), model.state()
    with wp.Tape() as tape:
        with test.assertRaisesRegex(ValueError, "overlapping"):
            solver.step(a, a, None, None, 0.1)
        with test.assertRaisesRegex(NotImplementedError, "SolverVBD.*gradient"):
            solver.step(a, b, None, newton.Contacts(0, 1, device=device), 0.1)
        solver.step(a, b, None, None, 0.1)
        with test.assertRaisesRegex(ValueError, "overlapping"):
            solver.step(b, a, None, None, 0.1)
    np.testing.assert_array_equal(a.particle_q.numpy(), model.particle_q.numpy())
    tape.reset()
    with tape:
        solver.step(b, a, None, None, 0.1)
    test.assertLess(a.particle_q.numpy()[0, 2], b.particle_q.numpy()[0, 2])


@wp.kernel
def _correct_particles(
    forces: wp.array[wp.vec3],
    hessians: wp.array[wp.mat33],
    displacements: wp.array[wp.vec3],
):
    i = wp.tid()
    dx, solved, _ = _particle_correction(forces[i], hessians[i])
    if solved:
        displacements[i] = displacements[i] + dx


def test_vbd_particle_correction_gradients(test, device):
    """Check the transpose solve and preserve both solved and skipped displacements through backward."""
    # A nonsymmetric block distinguishes H^-T from H^-1. Equality at the cutoff skips the second solve.
    h = np.array([[2.0, -0.5, 0.25], [0.5, 3.0, 1.0], [0.0, -0.75, -2.5]])
    f = np.array([0.5, -1.0, 0.75])
    seed = np.array([[0.25, 0.75, -0.5], [-1.0, 0.5, 0.25]])
    initial = np.array([[0.5, 0.25, -1.0], [0.25, -0.5, 1.0]])
    dx = np.linalg.solve(h, f)
    z = np.linalg.solve(h.T, seed[0])

    with wp.ScopedDevice(device):
        forces = wp.array([f, f], dtype=wp.vec3, requires_grad=True)
        hessians = wp.array([h, np.diag([1.0, 1.0, 1.0e-8])], dtype=wp.mat33, requires_grad=True)
        start = wp.array(initial, dtype=wp.vec3, requires_grad=True)
        with wp.Tape() as tape:
            result = wp.clone(start)
            wp.launch(_correct_particles, dim=2, inputs=[forces, hessians], outputs=[result])
        before = result.numpy().copy()
        tape.backward(grads={result: wp.array(seed, dtype=wp.vec3)})

    np.testing.assert_allclose(before, [initial[0] + dx, initial[1]], rtol=2.0e-6)
    np.testing.assert_array_equal(result.numpy(), before)
    np.testing.assert_array_equal(start.grad.numpy(), seed)
    np.testing.assert_allclose(forces.grad.numpy(), [z, np.zeros(3)], rtol=2.0e-6)
    np.testing.assert_allclose(hessians.grad.numpy(), [-np.outer(z, dx), np.zeros((3, 3))], rtol=2.0e-6)


@wp.kernel(module="unique")
def _tet_force_and_hessian(
    pos: wp.array[wp.vec3],
    pos_prev: wp.array[wp.vec3],
    poses: wp.array[wp.mat33],
    materials: wp.array[wp.vec3],
    forces: wp.array[wp.vec3],
    hessians: wp.array[wp.mat33],
):
    i = wp.tid()
    tet = _scalar_native_stage_tet(wp.vec2i(0, i), materials[0], wp.vec4i(0, 1, 2, 3), poses)
    if tet.active:
        points = _scalar_native_stage_points(tet, pos, pos_prev)
        force, hessian = _scalar_native_evaluate_tet(
            points, i, tet.pose, tet.material[0], tet.material[1], tet.material[2], 0.25
        )
        forces[i] = force
        hessians[i] = hessian


def test_vbd_tet_gradients(test, device):
    """Check force and Hessian derivatives at all four corners of a damped tetrahedron."""
    previous = np.vstack((np.zeros(3), np.eye(3)))
    current = previous + np.random.default_rng(42).uniform(-0.15, 0.15, (4, 3))
    rest_inverse = [[1.0, -0.25, 0.0], [0.0, 1.0, 0.125], [0.0, 0.0, 1.0]]

    with wp.ScopedDevice(device):
        pos = wp.array(current, dtype=wp.vec3, requires_grad=True)
        pos_prev = wp.array(previous, dtype=wp.vec3, requires_grad=True)
        poses = wp.array([rest_inverse], dtype=wp.mat33, requires_grad=True)
        materials = wp.array([[2.0, 3.0, 0.125]], dtype=wp.vec3, requires_grad=True)
        forces = wp.zeros(4, dtype=wp.vec3, requires_grad=True)
        hessians = wp.zeros(4, dtype=wp.mat33, requires_grad=True)

        # A binary step near float32 epsilon ** (1/3) balances cancellation and truncation.
        gradcheck(
            _tet_force_and_hessian,
            dim=4,
            inputs=[pos, pos_prev, poses, materials],
            outputs=[forces, hessians],
            eps=1.0 / 256.0,
            atol=3.0e-4,
            rtol=1.0e-4,
            show_summary=False,
        )


def test_vbd_gradient_guard(test, device):
    """Reject recorded observables before differentiating a loaded tetrahedron."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    for point, mass in zip(np.vstack((np.zeros(3), np.eye(3))), (0.0, 0.0, 0.0, 1.0), strict=True):
        builder.add_particle(pos=tuple(point), vel=wp.vec3(0.0), mass=mass)
    builder.add_tetrahedron(0, 1, 2, 3, k_mu=1200.0, k_lambda=1800.0, k_damp=0.0)
    builder.color()
    model = builder.finalize(device=device, requires_grad=True)
    solver = newton.solvers.SolverVBD(model, iterations=2, particle_enable_tile_solve=False)
    state_in, state_out = model.state(), model.state()
    state_in.particle_f.assign(np.array([[0.0, 0.0, 0.0]] * 3 + [[0.0, 0.0, 120.0]], dtype=np.float32))
    observables = solver.observables({solver.ObservableKind.SOLVER_RESIDUAL})
    solver.set_rigid_history_update(False)
    arrays = (state_in.particle_q, state_out.particle_q, state_out.particle_qd, solver.particle_q_prev, solver.inertia)
    before = [array.numpy().copy() for array in arrays]

    with wp.Tape() as tape, test.assertRaisesRegex(NotImplementedError, "SolverVBD.*gradient"):
        solver.step(state_in, state_out, None, None, 0.05, observables=observables)

    test.assertFalse(tape.launches)
    test.assertFalse(solver._update_rigid_history)
    for array, expected in zip(arrays, before, strict=True):
        np.testing.assert_array_equal(array.numpy(), expected)

    # The axial stiffness is (2 mu + lambda) / 6 and the inertial term is m / dt**2.
    compliance = 1.0 / (700.0 + 400.0)
    solver.step(state_in, state_out, None, None, 0.05)
    test.assertAlmostEqual(state_out.particle_q.numpy()[3, 2], 1.0 + 120.0 * compliance, delta=2.0e-7)
    test.assertTrue(solver._update_rigid_history)

    # The second iteration adds no displacement, but its inertial force still depends on the prediction.
    state_in.particle_q.assign(model.particle_q)
    with wp.Tape() as tape:
        solver.step(state_in, state_out, None, None, 0.05)
    test.assertAlmostEqual(state_out.particle_q.numpy()[3, 2], 1.0 + 120.0 * compliance, delta=2.0e-7)
    before = [array.numpy().copy() for array in arrays]
    seed = wp.array([[0.0] * 3] * 3 + [[0.0, 0.0, 1.0]], dtype=wp.vec3, device=device)
    tape.backward(grads={state_out.particle_q: seed})
    test.assertAlmostEqual(state_in.particle_f.grad.numpy()[3, 2], compliance, delta=2.0e-9)
    test.assertAlmostEqual(state_in.particle_q.grad.numpy()[3, 2], 400.0 * compliance, delta=2.0e-6)
    np.testing.assert_allclose(
        model.tet_materials.grad.numpy()[0], -120.0 * compliance**2 * np.array([2.0, 1.0, 0.0]) / 6.0, rtol=5.0e-6
    )
    for array, expected in zip(arrays, before, strict=True):
        np.testing.assert_array_equal(array.numpy(), expected)


def _rollout_tets(solver, force):
    a, b, c = solver.model.state(), solver.model.state(), solver.model.state()
    a.particle_f.assign(force)
    solver.step(a, b, None, None, 0.05)
    solver.step(b, c, None, None, 0.05)
    return c


def _damped_tet_pair():
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    builder.add_particles(
        pos=np.vstack((np.zeros(3), np.eye(3), [0.0, 0.0, -1.0])),
        vel=[(0.0, 0.0, 0.0)] * 5,
        mass=[0.0, 0.0, 0.8, 1.0, 0.0],
    )
    builder.add_tetrahedron(0, 1, 2, 3, k_mu=1200.0, k_lambda=1800.0, k_damp=7.0)
    builder.add_tetrahedron(0, 2, 1, 4, k_mu=500.0, k_lambda=900.0, k_damp=3.0)
    return builder


def test_vbd_tet_iteration_gradients(test, device):
    """Differentiate two damped steps at the actual iteration count in both color orders."""
    builder = _damped_tet_pair()
    force = np.zeros((5, 3), dtype=np.float32)
    force[2:4] = [[-9.0, 30.0, 15.0], [40.0, -12.0, 63.0]]
    q_seed = np.zeros((5, 3))
    v_seed = np.zeros((5, 3))
    q_seed[2:4] = [[-0.3, 1.0, 0.5], [0.9, -0.8, 0.35]]
    v_seed[2:4] = 0.05 * np.array([[0.8, -0.5, 0.3], [-0.6, 0.15, 1.2]])

    # Vertex 2 accumulates both elements. Its update depends on which neighbor has already moved.
    for first, second in ((2, 3), (3, 2)):
        builder.set_coloring([[0], [1], [4], [first], [second]])
        model = builder.finalize(device=device, requires_grad=True)
        solver = newton.solvers.SolverVBD(model, iterations=1, particle_enable_tile_solve=False)
        material = model.tet_materials.numpy().copy()
        for iterations in (1, 2, 4):
            with test.subTest(first=first, iterations=iterations):
                solver.iterations = iterations
                model.tet_materials.assign(material)
                with wp.Tape() as tape:
                    end = _rollout_tets(solver, force)
                model.tet_materials.zero_()
                tape.backward(
                    grads={
                        end.particle_q: wp.array(q_seed, dtype=wp.vec3, device=device),
                        end.particle_qd: wp.array(v_seed, dtype=wp.vec3, device=device),
                    }
                )
                derivative = np.sum(model.tet_materials.grad.numpy() * material)
                tape.zero()
                test.assertGreater(abs(derivative), 1.0e-3)
                losses = []
                for scale in (1.01, 0.99):
                    model.tet_materials.assign(material * scale)
                    result = _rollout_tets(solver, force)
                    losses.append(np.sum(q_seed * result.particle_q.numpy() + v_seed * result.particle_qd.numpy()))
                test.assertAlmostEqual(derivative, (losses[0] - losses[1]) / 0.02, delta=5.0e-5)


def test_vbd_tet_tile_gradients(test, device):
    """Propagate a tiled solve through all 16 lanes and a second batch on lane zero."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    builder.add_particle(pos=(0.0, 0.0, 0.0), vel=wp.vec3(0.0), mass=1.0)
    for j in range(17):
        first = 1 + 3 * j
        builder.add_particles(pos=(1.0 + 0.01 * j) * np.eye(3), vel=[(0.0, 0.0, 0.0)] * 3, mass=[0.0, 0.0, 0.0])
        builder.add_tetrahedron(0, first, first + 1, first + 2, k_mu=120.0, k_lambda=180.0, k_damp=1.0)
    builder.color()
    model = builder.finalize(device=device, requires_grad=True)
    solver = newton.solvers.SolverVBD(model, iterations=2)
    test.assertTrue(solver.use_particle_tile_solve)
    force = np.zeros((model.particle_count, 3), dtype=np.float32)
    force[0] = [40.0, -16.0, 20.0]

    material = model.tet_materials.numpy().copy()
    with wp.Tape() as tape:
        end = _rollout_tets(solver, force)
    seed = np.zeros_like(force)
    seed[0] = [-0.3, 0.8, 0.5]
    tape.backward(grads={end.particle_qd: wp.array(seed, dtype=wp.vec3, device=device)})
    grad = model.tet_materials.grad.numpy()
    # Check the first and last lanes independently of the extra element on lane zero.
    incident_tets = model.soft_mesh_adjacency.v_adj_tets[::2]
    for j in incident_tets[[0, 15, 16]]:
        derivative = np.dot(grad[j], material[j])
        test.assertGreater(abs(derivative), 1.0e-4)
        losses = []
        for scale in (1.01, 0.99):
            perturbed = material.copy()
            perturbed[j] *= scale
            model.tet_materials.assign(perturbed)
            losses.append(np.dot(seed[0], _rollout_tets(solver, force).particle_qd.numpy()[0]))
        test.assertAlmostEqual(derivative, (losses[0] - losses[1]) / 0.02, delta=5.0e-5)


def test_vbd_tet_rollout(test, device):
    """Check each load and moving support against a three-step axial solution."""
    active = newton.ParticleFlags.ACTIVE
    tet = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    tet.add_particles(
        pos=[(0.0, 0.0, 1.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)],
        vel=[(0.0, 0.0, 0.0)] * 4,
        mass=[1.0] * 4,
        flags=[active] + [active | newton.ParticleFlags.KINEMATIC] * 3,
    )
    tet.add_tetrahedron(1, 2, 3, 0, k_mu=96.0, k_lambda=192.0, k_damp=0.0)
    builder = newton.ModelBuilder()
    builder.replicate(tet, copy_count=2)
    builder.color()
    model = builder.finalize(device=device, requires_grad=True)
    solver = newton.solvers.SolverVBD(model, iterations=2)
    loads = np.array([8.0, -4.0, 12.0])
    supports = np.array([0.03125, -0.125, 0.0625])
    states = [model.state() for _ in range(4)]
    controls = [model.control() for _ in range(3)]
    losses = [wp.zeros(1, device=device, requires_grad=True) for _ in range(3)]
    rest = model.particle_q.numpy()
    for i, control in enumerate(controls):
        states[i].particle_f.fill_(wp.vec3(0.0, 0.0, loads[i]))
        target = rest.copy()
        target[:, 2] += supports[i]
        control.particle_target_q.assign(target)

    with wp.Tape() as tape:
        for i, control in enumerate(controls):
            solver.step(states[i], states[i + 1], control, None, 0.125)
            # Only the first world's free tip contributes to the loss.
            wp.launch(_squared_position, dim=1, inputs=[states[i + 1].particle_q], outputs=[losses[i]], device=device)

    # Overwrite the solver's scratch while the recorded rollout is still live.
    solver.step(model.state(), model.state(), None, None, 0.125)

    # Axial stiffness (2 mu + lambda) / 6 and m / dt**2 both equal 64.
    # Tip displacement follows x[n] = x[n-1] - x[n-2]/2 + (support[n] + load[n]/64)/2.
    response = np.array([[0.5, 0.0, 0.0], [0.5, 0.5, 0.0], [0.25, 0.5, 0.5]])
    heights = 1.0 + response @ (supports + loads / 64.0)
    expected = 2.0 * response.T @ heights
    seeds = dict.fromkeys(losses, wp.ones(1, device=device))
    for scale in (1, 2):
        tape.backward(grads=seeds)
        for i, control in enumerate(controls):
            force_grad = states[i].particle_f.grad.numpy()
            target_grad = control.particle_target_q.grad.numpy()
            test.assertAlmostEqual(force_grad[0, 2], scale * expected[i] / 64.0, delta=1.0e-7)
            test.assertAlmostEqual(target_grad[1:4, 2].sum(), scale * expected[i], delta=5.0e-6)
            np.testing.assert_array_equal(force_grad[4:], 0.0)
            np.testing.assert_array_equal(target_grad[4:], 0.0)
            test.assertAlmostEqual(states[i + 1].particle_q.numpy()[0, 2], heights[i], delta=1.0e-6)
    tape.zero()
    for i, control in enumerate(controls):
        np.testing.assert_array_equal(states[i].particle_f.grad.numpy(), 0.0)
        np.testing.assert_array_equal(control.particle_target_q.grad.numpy(), 0.0)


def test_vbd_tet_rollout_graph(test, device):
    """Replay a captured rollout and its backward pass with different loads."""
    if not wp.is_mempool_enabled(device):
        test.skipTest("CUDA graph capture requires a memory pool")

    builder = _damped_tet_pair()
    builder.color()
    model = builder.finalize(device=device, requires_grad=True)
    solver = newton.solvers.SolverVBD(model, iterations=2)
    start, middle, end = model.state(), model.state(), model.state()
    seed = wp.full(model.particle_count, value=wp.vec3(0.0, 0.0, 1.0), device=device)

    def rollout():
        with wp.Tape() as tape:
            solver.step(start, middle, None, None, 0.05)
            solver.step(middle, end, None, None, 0.05)
        tape.backward(grads={end.particle_qd: seed})
        return tape

    # Both references must survive the graph overwriting the same state and gradient buffers.
    expected = {}
    for load in (60.0, -30.0):
        start.particle_f.fill_(wp.vec3(0.0, 0.0, load))
        tape = rollout()
        force_grad = start.particle_f.grad.numpy()
        material_grad = model.tet_materials.grad.numpy()
        test.assertGreater(np.max(np.abs(material_grad)), 1.0e-5)
        expected[load] = end.particle_q.numpy(), end.particle_qd.numpy(), force_grad, material_grad
        tape.zero()

    with wp.ScopedCapture(device=device) as capture:
        tape = rollout()
    for load, (q, qd, force_grad, material_grad) in expected.items():
        start.particle_f.fill_(wp.vec3(0.0, 0.0, load))
        wp.capture_launch(capture.graph)
        np.testing.assert_array_equal(end.particle_q.numpy(), q)
        np.testing.assert_array_equal(end.particle_qd.numpy(), qd)
        np.testing.assert_allclose(start.particle_f.grad.numpy(), force_grad, rtol=1.0e-5, atol=1.0e-7)
        np.testing.assert_allclose(model.tet_materials.grad.numpy(), material_grad, rtol=1.0e-5, atol=1.0e-7)
        tape.zero()


@wp.kernel
def _set_beam_modulus(log_modulus: wp.array[float], materials: wp.array2d[float]):
    i = wp.tid()
    nu = 0.3
    mu = wp.exp(log_modulus[0]) / (2.0 * (1.0 + nu))
    materials[i, 0] = mu
    materials[i, 1] = 2.0 * nu * mu / (1.0 - 2.0 * nu)


@wp.kernel
def _tip_height_loss(tip: wp.array[wp.vec3], target: wp.array[wp.vec3], loss: wp.array[float]):
    i = wp.tid()
    error_mm = 1000.0 * (tip[i][2] - target[i][2])
    wp.atomic_add(loss, 0, error_mm * error_mm)


def test_vbd_beam_stiffness(test, device):
    """Recover a shared Young's modulus from three tip measurements on a clamped beam."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    # Each pair of adjacent triangular cross sections spans three tetrahedra.
    for i in range(4):
        for y, z in ((0.0, 0.0), (0.05, 0.0), (0.0, 0.05)):
            builder.add_particle(pos=(0.05 * i, y, z), vel=wp.vec3(0.0), mass=0.0 if i == 0 else 0.02)
    for i in range(builder.particle_count - 3):
        builder.add_tetrahedron(i, i + 1, i + 2, i + 3, k_mu=2.0e4, k_lambda=3.0e4, k_damp=1.0)
    builder.color()
    model = builder.finalize(device=device, requires_grad=True)
    solver = newton.solvers.SolverVBD(model, iterations=2)
    states = [model.state() for _ in range(4)]
    for state in states[:-1]:
        state.particle_f[-3:].fill_(wp.vec3(0.0, 0.0, -0.3))

    def tip_trajectory():
        # Without gradient recording, VBD overwrites the input positions.
        states[0].particle_q.assign(model.particle_q)
        for i in range(len(states) - 1):
            solver.step(states[i], states[i + 1], None, None, 1.0 / 120.0)
            yield states[i + 1].particle_q[-3:]

    # The builder's Lamé parameters correspond to E = 52 kPa at a Poisson ratio of 0.3.
    reference_modulus = 52000.0
    # Save each observation before the next step overwrites the positions.
    targets = [wp.clone(tip, requires_grad=False) for tip in tip_trajectory()]
    log_modulus = wp.empty(1, device=device, requires_grad=True)
    loss = wp.zeros(1, device=device, requires_grad=True)

    def loss_at(value):
        log_modulus.fill_(float(value))
        loss.zero_()
        wp.launch(
            _set_beam_modulus, dim=model.tet_count, inputs=[log_modulus], outputs=[model.tet_materials], device=device
        )
        for tip, target in zip(tip_trajectory(), targets, strict=True):
            wp.launch(_tip_height_loss, dim=3, inputs=[tip, target], outputs=[loss], device=device)
        return float(loss.numpy()[0])

    estimate = np.log(0.5 * reference_modulus)
    h = 0.01
    finite_difference = (loss_at(estimate + h) - loss_at(estimate - h)) / (2.0 * h)
    for iteration in range(2):
        with wp.Tape() as tape:
            value = loss_at(estimate)
        tape.backward(loss)
        gradient = float(log_modulus.grad.numpy()[0])
        tape.zero()
        test.assertLess(gradient, 0.0)
        if iteration == 0:
            initial_loss = value
            np.testing.assert_allclose(gradient, finite_difference, rtol=5.0e-3)
        # Newton's step for the norm of the height residuals is -2 * loss / gradient.
        estimate -= 2.0 * value / gradient

    test.assertLess(loss_at(estimate), 1.0e-4 * initial_loss)
    test.assertAlmostEqual(np.exp(estimate) / reference_modulus, 1.0, delta=0.01)


def test_vbd_spring_gradients(test, device):
    """Differentiate two damped springs sharing a moving particle over two steps."""
    active = newton.ParticleFlags.ACTIVE
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    builder.add_particles(
        pos=[(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.6, 0.8, 0.0)],
        vel=[(0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.2, 1.6, -0.2)],
        mass=[1.0, 0.8, 1.0],
        flags=[active | newton.ParticleFlags.KINEMATIC, active, active],
    )
    builder.add_spring(0, 1, ke=80.0, kd=4.0, control=0.0)
    builder.add_spring(1, 2, ke=110.0, kd=2.0, control=0.0)
    builder.set_coloring([[0, 2], [1]])
    model = builder.finalize(device=device, requires_grad=True)
    solver = newton.solvers.SolverVBD(model, iterations=2)
    start, middle, end = model.state(), model.state(), model.state()
    control = model.control()
    # The moving anchor compresses the first spring while the free end stretches the second.
    control.particle_target_q.fill_(wp.vec3(0.16, -0.06, 0.1))

    def rollout():
        solver.step(start, middle, control, None, 0.05)
        solver.step(middle, end, control, None, 0.05)

    anchor_direction = np.array([[0.3, -0.2, 0.1], [0.0] * 3, [0.0] * 3])
    directions = {
        "rest_length": (model.spring_rest_length, np.array([0.2, -0.3])),
        "stiffness": (model.spring_stiffness, np.array([50.0, -70.0])),
        "damping": (model.spring_damping, np.array([-3.0, 5.0])),
        "start": (start.particle_q, anchor_direction),
        "target": (control.particle_target_q, anchor_direction),
    }
    _check_particle_material_gradients(test, start, end, rollout, directions)


def _check_particle_material_gradients(test, start, end, rollout, directions):
    """Seed the last two particles and return the tape so callers can inspect and clear gradients."""
    values = {array: array.numpy().copy() for array, _ in directions.values()}
    with wp.Tape() as tape:
        rollout()
    # Later steps can replace the parameters and positions before backward.
    for array in values:
        array.zero_()
    q_seed = np.zeros((end.particle_q.size, 3))
    v_seed = np.zeros_like(q_seed)
    q_seed[-2:] = [[-0.3, 0.2, 0.5], [0.9, -0.8, 0.35]]
    v_seed[-2:] = 0.05 * np.array([[0.8, -0.5, 0.3], [-0.6, 0.15, 1.2]])
    tape.backward(
        grads={
            end.particle_q: wp.array(q_seed, dtype=wp.vec3, device=end.particle_q.device),
            end.particle_qd: wp.array(v_seed, dtype=wp.vec3, device=end.particle_q.device),
        }
    )
    for array, value in values.items():
        array.assign(value)

    for name, (array, direction) in directions.items():
        with test.subTest(parameter=name):
            derivative = np.sum(array.grad.numpy() * direction)
            test.assertGreater(abs(derivative), 1.0e-4)
            losses = []
            for h in (0.01, -0.01):
                start.particle_q.assign(values[start.particle_q])
                array.assign(values[array] + h * direction)
                rollout()
                losses.append(np.sum(q_seed * end.particle_q.numpy() + v_seed * end.particle_qd.numpy()))
            array.assign(values[array])
            test.assertAlmostEqual(derivative, (losses[0] - losses[1]) / 0.02, delta=5.0e-5)
    return tape


def test_vbd_spring_length_clamp(test, device):
    """Check both endpoints of a same-color spring at the length clamp."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    builder.add_particles(pos=[(0.0, 0.0, 0.0), (5.0e-9, 0.0, 0.0)], vel=[(0.0, 0.0, 0.0)] * 2, mass=[1.0, 1.0])
    builder.add_spring(0, 1, ke=4.0, kd=0.0, control=0.0)
    builder.set_coloring([[0, 1]])
    model = builder.finalize(device=device, requires_grad=True)
    solver = newton.solvers.SolverVBD(model, iterations=1)
    start, end = model.state(), model.state()
    seed = wp.array([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=wp.vec3, device=device)

    # For r <= eps the new separation is r - 4r / (6 + 2(r/eps)^2).
    # Warp's max(length, eps) selects the constant at equality. Above eps
    # the two simultaneous corrections bring the spring to its rest length.
    for length, slope in ((0.0, 1.0 / 3.0), (5.0e-9, 81.0 / 169.0), (1.0e-8, 0.75), (2.0e-8, 0.0)):
        with test.subTest(length=length):
            start.particle_q.assign(np.array([[0.0, 0.0, 0.0], [length, 0.0, 0.0]]))
            with wp.Tape() as tape:
                solver.step(start, end, None, None, 0.5)
            tape.backward(grads={end.particle_q: seed})
            np.testing.assert_allclose(start.particle_q.grad.numpy()[:, 0], [-slope, slope], atol=1.0e-6)
            tape.zero()


def test_vbd_membrane_gradients(test, device):
    """Check a damped, skew triangle with independent rest geometry and material inputs."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    builder.add_particles(
        pos=[(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.3, 0.8, 0.0)],
        vel=[(0.0, 0.0, 0.0), (-0.3, 0.7, 0.2), (1.0, 0.2, -0.6)],
        mass=[0.0, 0.8, 1.1],
    )
    builder.add_triangle(0, 1, 2, tri_ke=90.0, tri_ka=160.0, tri_kd=1.8)
    builder.set_coloring([[0], [1], [2]])
    model = builder.finalize(device=device, requires_grad=True)
    solver = newton.solvers.SolverVBD(model, iterations=2, particle_enable_tile_solve=False)
    start, end = model.state(), model.state()
    start.particle_q.assign(np.array([[0.0, 0.0, 0.0], [1.3, 0.12, 0.15], [0.45, 1.14, 0.2]]))

    def rollout():
        solver.step(start, end, None, None, 0.05)

    directions = {
        "start": (start.particle_q, np.array([[0.2, -0.1, 0.4], [0.1, 0.3, -0.2], [-0.3, 0.1, 0.2]])),
        "rest pose": (model.tri_poses, np.array([[[0.2, -0.3], [0.1, 0.4]]])),
        "area": (model.tri_areas, np.array([0.25])),
        "material": (model.tri_materials, np.array([[70.0, -100.0, 2.0, 0.0, 0.0]])),
    }
    _check_particle_material_gradients(test, start, end, rollout, directions)


def test_vbd_membrane_limits(test, device):
    """Check the area floor and the projection of the normal stiffness."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    builder.add_particles(
        pos=[(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 1.0, 1.0)],
        vel=[(0.0, 0.0, 0.0)] * 4,
        mass=[0.0, 0.0, 1.0, 0.0],
    )
    builder.add_triangle(0, 1, 2, tri_ke=2.0, tri_ka=2.0, tri_kd=0.0)
    builder.add_triangle(0, 2, 3, tri_ke=0.0, tri_ka=0.0, tri_kd=1.0)
    builder.add_spring(2, 3, ke=1.0, kd=0.0, control=0.0)
    builder.set_coloring([[0, 1, 3], [2]])
    model = builder.finalize(device=device, requires_grad=True)
    solver = newton.solvers.SolverVBD(model, iterations=1, particle_enable_tile_solve=False)
    start, end = model.state(), model.state()

    # Move both spring endpoints in y to keep a unit load normal to the triangle.
    # With J = max(y, 1e-10), the y correction is 3(y/J - y) / (2.5 + 2(y/J)^2).
    # The z correction is 1 / (3 + max(0, 2 - 3/J)). At the tie max selects its second argument.
    for y, axis, slope in (
        (5.0e-11, 1, 1.0 + (3.0e10 - 3.0) * 2.0 / 9.0),
        (2.0e-10, 1, 1.0 / 3.0),
        (1.0, 2, 0.0),
        (1.5, 2, -4.0 / 27.0),
        (2.0, 2, -3.0 / 49.0),
    ):
        with test.subTest(height=y):
            start.particle_q.assign(np.array([[0, 0, 0], [1, 0, 0], [0, y, 0], [0, y, 2]]))
            seed = np.zeros((4, 3))
            seed[2, axis] = 1.0
            with wp.Tape() as tape:
                solver.step(start, end, None, None, 1.0)
            tape.backward(grads={end.particle_q: wp.array(seed, dtype=wp.vec3, device=device)})
            np.testing.assert_allclose(start.particle_q.grad.numpy()[2:, 1].sum(), slope, rtol=2.0e-6, atol=1.0e-6)
            # The second triangle has no active stiffness, even though its damping is nonzero.
            np.testing.assert_array_equal(model.tri_materials.grad.numpy()[1], 0.0)
            tape.zero()


def test_vbd_bending_gradients(test, device):
    """Differentiate a bending edge with a nonzero rest angle through two iterations."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    builder.add_particles(
        pos=[(0.0, 0.0, 0.0), (1.2, 0.0, 0.0), (0.25, 0.9, 0.15), (0.6, -0.7, 0.5)],
        vel=[(0.0, 0.0, 0.0), (-0.3, 0.7, 0.2), (0.1, 0.2, -0.6), (0.4, -0.3, 0.9)],
        mass=[0.0, 0.9, 1.1, 1.2],
    )
    builder.add_edge(2, 3, 0, 1, rest=0.2, edge_ke=45.0, edge_kd=2.0)
    builder.set_coloring([[0], [1], [2], [3]])
    model = builder.finalize(device=device, requires_grad=True)
    solver = newton.solvers.SolverVBD(model, iterations=2, particle_enable_tile_solve=False)
    start, end = model.state(), model.state()

    def rollout():
        solver.step(start, end, None, None, 0.05)

    directions = {
        "start": (start.particle_q, np.array([[0.2, -0.1, 0.4], [0.1, 0.3, -0.2], [-0.3, 0.1, 0.2], [0.1, -0.2, 0.3]])),
        "rest angle": (model.edge_rest_angle, np.array([0.4])),
        "rest length": (model.edge_rest_length, np.array([0.6])),
        "stiffness": (model.edge_bending_properties, np.array([[30.0, 0.0]])),
        "damping": (model.edge_bending_properties, np.array([[0.0, 1.5]])),
    }
    _check_particle_material_gradients(test, start, end, rollout, directions)


def test_vbd_bending_limits(test, device):
    """Check angle wrapping, a boundary edge and collapsed triangles on a single free tip."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    builder.add_particles(
        pos=[(0.0, -1.0, -1.0), (0.0, -1.0, 0.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0)],
        vel=[(0.0, 0.0, 0.0)] * 4,
        mass=[1.0, 0.0, 0.0, 0.0],
    )
    builder.add_edge(0, 1, 2, 3, rest=0.0, edge_ke=2.0, edge_kd=2.0)
    builder.add_edge(0, -1, 2, 3, rest=0.0, edge_ke=2.0, edge_kd=2.0)
    builder.set_coloring([[1, 2, 3], [0]])
    model = builder.finalize(device=device, requires_grad=True)
    solver = newton.solvers.SolverVBD(model, iterations=1, particle_enable_tile_solve=False)
    start, end = model.state(), model.state()
    seed = wp.array([[0.0, 0.0, 1.0]] + [[0.0] * 3] * 3, dtype=wp.vec3, device=device)
    positions = model.particle_q.numpy().copy()
    velocity = np.zeros_like(positions)

    # At either fold, the tip's z correction is -(2*(theta-rest) + kd*delta)/(4+kd).
    # Only the angle change delta wraps, from -3π/2 to π/2 or from 3π/2 to -π/2.
    # A degenerate start skips damping. A degenerate prediction skips bending entirely.
    for before, after, rest_grad, damping_grad in (
        ((-1, -1), (-1, 1), 1.0 / 3.0, -7.0 * np.pi / 72.0),
        ((-1, 1), (-1, -1), 1.0 / 3.0, 7.0 * np.pi / 72.0),
        ((0, 0), (-1, 1), 0.5, 0.0),
        ((-1, 1), (0, 0), 0.0, 0.0),
    ):
        with test.subTest(before=before, after=after):
            positions[0, 1:] = before
            velocity[0, 1:] = np.subtract(after, before)
            start.particle_q.assign(positions)
            start.particle_qd.assign(velocity)
            with wp.Tape() as tape:
                solver.step(start, end, None, None, 1.0)
            tape.backward(grads={end.particle_q: seed})
            np.testing.assert_allclose(model.edge_rest_angle.grad.numpy(), [rest_grad, 0.0], atol=1.0e-6)
            np.testing.assert_allclose(
                model.edge_bending_properties.grad.numpy()[:, 1], [damping_grad, 0.0], atol=1.0e-6
            )
            tape.zero()


@wp.kernel(module="unique")
def _particle_tile_sums(
    forces: wp.array[wp.vec3],
    hessians: wp.array[wp.mat33],
    symmetric: bool,
    force_sums: wp.array[wp.vec3],
    hessian_sums: wp.array[wp.mat33],
):
    i = wp.tid()
    f, h = _reduce_particle_tile(forces[i], hessians[i], symmetric)
    if i % TILE_SIZE_TRI_MESH_ELASTICITY_SOLVE == 0:
        particle = i // TILE_SIZE_TRI_MESH_ELASTICITY_SOLVE
        force_sums[particle] = f
        hessian_sums[particle] = h


def test_vbd_particle_tile_reduction(test, device):
    """Broadcast force and matrix seeds to two half-warps and an unpaired final particle."""
    width = TILE_SIZE_TRI_MESH_ELASTICITY_SOLVE
    f_seed = np.arange(9).reshape(3, 3)
    h_seed = np.arange(27).reshape(3, 3, 3)
    with wp.ScopedDevice(device):
        f = wp.zeros(3 * width, dtype=wp.vec3, requires_grad=True)
        h = wp.zeros(3 * width, dtype=wp.mat33, requires_grad=True)
        f_sum = wp.zeros(3, dtype=wp.vec3, requires_grad=True)
        h_sum = wp.zeros(3, dtype=wp.mat33, requires_grad=True)
        # Only the packed cloth solve mirrors the upper triangle.
        upper = np.triu(h_seed) + np.triu(h_seed.transpose(0, 2, 1), 1)
        for symmetric, expected in ((False, h_seed), (True, upper)):
            with test.subTest(symmetric=symmetric):
                with wp.Tape() as tape:
                    wp.launch(
                        _particle_tile_sums,
                        dim=3 * width,
                        block_dim=2 * width,
                        inputs=[f, h, symmetric],
                        outputs=[f_sum, h_sum],
                    )
                tape.backward(grads={f_sum: wp.array(f_seed, dtype=wp.vec3), h_sum: wp.array(h_seed, dtype=wp.mat33)})
                np.testing.assert_array_equal(f.grad.numpy(), np.repeat(f_seed, width, axis=0))
                np.testing.assert_array_equal(h.grad.numpy(), np.repeat(expected, width, axis=0))
                tape.zero()


def test_vbd_cloth_tile_gradients(test, device):
    """Check both halves of a CUDA warp and a central vertex with 17 triangles and 17 bending edges."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    center = 17
    angles = np.arange(center) * (2.0 * np.pi / center)
    positions = np.zeros((center + 1, 3))
    positions[:center, 0] = np.cos(angles)
    positions[:center, 1] = np.sin(angles)
    rng = np.random.default_rng(12)
    builder.add_particles(pos=positions, vel=rng.normal(size=positions.shape), mass=[0.0] + [1.0] * center)
    for i in range(center):
        j = (i + 1) % center
        builder.add_triangle(center, i, j, tri_ke=90.0, tri_ka=160.0, tri_kd=1.8)
        builder.add_edge((i - 1) % center, j, center, i, edge_ke=8.0, edge_kd=0.3)
    # Each odd-sized color ends in a padded half-warp. The first also pairs a pinned and a free vertex.
    builder.set_coloring([list(range(i, 15, 3)) for i in range(3)] + [[15], [16], [center]])
    model = builder.finalize(device=device, requires_grad=True)
    solver = newton.solvers.SolverVBD(model, iterations=2)
    test.assertTrue(solver.use_particle_tile_solve)
    start, end = model.state(), model.state()
    start.particle_q.assign(positions + 0.03 * rng.normal(size=positions.shape))

    def rollout():
        solver.step(start, end, None, None, 0.05)

    directions = {
        "start": (start.particle_q, 0.1 * rng.normal(size=positions.shape)),
        "area": (model.tri_areas, 0.1 * rng.normal(size=center)),
        "rest angle": (model.edge_rest_angle, 0.2 * rng.normal(size=center)),
    }
    _check_particle_material_gradients(test, start, end, rollout, directions)


def test_vbd_mixed_particle_gradients(test, device):
    """Differentiate two soft grids before and after enabling surface elasticity."""
    grid = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    grid.add_soft_grid(
        pos=wp.vec3(0.0),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0),
        dim_x=1,
        dim_y=1,
        dim_z=1,
        cell_x=1.0,
        cell_y=1.0,
        cell_z=1.0,
        density=1.0,
        k_mu=120.0,
        k_lambda=170.0,
        k_damp=0.5,
        fix_left=True,
        tri_kd=0.8,
        edge_kd=0.1,
    )
    grid.add_spring(0, 7, ke=80.0, kd=2.0, control=0.0)
    builder = newton.ModelBuilder()
    builder.replicate(grid, copy_count=2)
    builder.color()
    model = builder.finalize(device=device, requires_grad=True)
    rng = np.random.default_rng(47)
    velocity = rng.normal(size=(model.particle_count, 3))

    # Damping alone leaves the surface inactive. Rebuild the solver when stiffness changes.
    for active in (False, True):
        with test.subTest(active=active):
            if active:
                triangles = model.tri_materials.numpy().copy()
                triangles[:, :2] = [90.0, 160.0]
                model.tri_materials.assign(triangles)
                edges = model.edge_bending_properties.numpy().copy()
                edges[:, 0] = 8.0
                model.edge_bending_properties.assign(edges)
            solver = newton.solvers.SolverVBD(model, iterations=2)
            start, end = model.state(), model.state()
            start.particle_qd.assign(velocity)
            rollout = partial(solver.step, start, end, None, None, 0.05)

            directions = {
                "start": (start.particle_q, 0.1 * velocity),
                "tetrahedra": (model.tet_materials, model.tet_materials.numpy().copy()),
                "springs": (model.spring_rest_length, np.ones(model.spring_count)),
            }
            if active:
                directions["area"] = (model.tri_areas, model.tri_areas.numpy().copy())
                directions["rest angle"] = (model.edge_rest_angle, 0.2 * rng.normal(size=model.edge_count))
            tape = _check_particle_material_gradients(test, start, end, rollout, directions)
            if not active:
                np.testing.assert_array_equal(model.tri_materials.grad.numpy(), 0.0)
                np.testing.assert_array_equal(model.edge_bending_properties.grad.numpy(), 0.0)
            # Only the second world's tip was seeded.
            for array, _ in directions.values():
                np.testing.assert_array_equal(array.grad.numpy()[: array.shape[0] // 2], 0.0)
            tape.zero()


def test_vbd_gradient_guard_fields(test, device):
    """Detect individually enabled gradients in a mixed scene with a gradient-free model."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -10.0))
    builder.add_shape_sphere(builder.add_body(), radius=0.1)
    builder.add_particle(pos=(0.0, 0.0, 1.0), vel=wp.vec3(0.0), mass=1.0)
    builder.color()
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverVBD(model, iterations=1)
    state_in, state_out = model.state(), model.state()
    control = model.control()
    original = newton.Contacts(0, 1, device=device)
    contacts = newton.Contacts(0, 1, device=device)
    observables = solver.observables({solver.ObservableKind.CONTACT_F}, contacts=original)

    for name, array in (
        ("particle force", state_in.particle_f),
        ("body pose", state_in.body_q),
        ("output velocity", state_out.particle_qd),
        ("control", control.joint_f),
        ("default control", model.joint_f),
        ("contact normal", contacts.soft_contact_normal),
        ("observable", observables.contact_f),
    ):
        array.requires_grad = True
        with test.subTest(field=name), wp.Tape(), test.assertRaisesRegex(NotImplementedError, "SolverVBD.*gradient"):
            solver.step(
                state_in,
                state_out,
                None if array is model.joint_f else control,
                contacts,
                0.01,
                observables=observables,
            )
        array.requires_grad = False
    test.assertIs(observables.contacts, original)

    with wp.Tape():
        solver.step(state_in, state_out, control, contacts, 0.01, observables=observables)
    test.assertIs(observables.contacts, contacts)
    test.assertAlmostEqual(state_out.particle_q.numpy()[0, 2], 0.999, delta=2.0e-7)


class TestVBDGradients(unittest.TestCase):
    pass


devices = get_test_devices()
add_function_test(TestVBDGradients, "test_vbd_prediction_gradients", test_vbd_prediction_gradients, devices=devices)
add_function_test(TestVBDGradients, "test_vbd_prediction_rollout", test_vbd_prediction_rollout, devices=devices)
add_function_test(TestVBDGradients, "test_vbd_prediction_buffers", test_vbd_prediction_buffers, devices=devices)
add_function_test(
    TestVBDGradients, "test_vbd_particle_correction_gradients", test_vbd_particle_correction_gradients, devices=devices
)
add_function_test(TestVBDGradients, "test_vbd_tet_gradients", test_vbd_tet_gradients, devices=devices)
add_function_test(
    TestVBDGradients, "test_vbd_tet_iteration_gradients", test_vbd_tet_iteration_gradients, devices=devices
)
add_function_test(
    TestVBDGradients, "test_vbd_tet_tile_gradients", test_vbd_tet_tile_gradients, devices=get_cuda_test_devices()
)
add_function_test(TestVBDGradients, "test_vbd_tet_rollout", test_vbd_tet_rollout, devices=devices)
add_function_test(
    TestVBDGradients, "test_vbd_tet_rollout_graph", test_vbd_tet_rollout_graph, devices=get_cuda_test_devices()
)
add_function_test(TestVBDGradients, "test_vbd_beam_stiffness", test_vbd_beam_stiffness, devices=devices)
add_function_test(TestVBDGradients, "test_vbd_spring_gradients", test_vbd_spring_gradients, devices=devices)
add_function_test(TestVBDGradients, "test_vbd_spring_length_clamp", test_vbd_spring_length_clamp, devices=devices)
add_function_test(TestVBDGradients, "test_vbd_membrane_gradients", test_vbd_membrane_gradients, devices=devices)
add_function_test(TestVBDGradients, "test_vbd_membrane_limits", test_vbd_membrane_limits, devices=devices)
add_function_test(TestVBDGradients, "test_vbd_bending_gradients", test_vbd_bending_gradients, devices=devices)
add_function_test(TestVBDGradients, "test_vbd_bending_limits", test_vbd_bending_limits, devices=devices)
add_function_test(
    TestVBDGradients,
    "test_vbd_particle_tile_reduction",
    test_vbd_particle_tile_reduction,
    devices=get_cuda_test_devices(),
)
add_function_test(
    TestVBDGradients, "test_vbd_cloth_tile_gradients", test_vbd_cloth_tile_gradients, devices=get_cuda_test_devices()
)
add_function_test(
    TestVBDGradients, "test_vbd_mixed_particle_gradients", test_vbd_mixed_particle_gradients, devices=devices
)
add_function_test(TestVBDGradients, "test_vbd_gradient_guard", test_vbd_gradient_guard, devices=devices)
add_function_test(TestVBDGradients, "test_vbd_gradient_guard_fields", test_vbd_gradient_guard_fields, devices=devices)


if __name__ == "__main__":
    unittest.main(verbosity=2)
