# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import builtins
import os
import re
import subprocess
import sys
import unittest
import warnings
from unittest import mock

import numpy as np
import warp as wp

import newton
import newton.tests.unittest_utils
from newton._src.solvers.kamino._src.dynamics import delassus, dual, wrenches
from newton._src.solvers.kamino._src.kinematics import jacobians, limits
from newton._src.solvers.kamino._src.solvers.lox import system_kernels
from newton._src.solvers.kamino.config import ConstrainedDynamicsConfig, LOXSolverConfig, SCCSolverConfig
from newton._src.solvers.semi_implicit import kernels_particle as semi_implicit_particle_kernels
from newton._src.solvers.solver import _set_module_options_if_changed
from newton._src.solvers.style3d import contact as style3d_contact_kernels
from newton._src.solvers.style3d import kernels as style3d_kernels
from newton._src.solvers.style3d.collision import kernels as style3d_collision_kernels
from newton._src.solvers.vbd import contact_predictor, particle_derivatives, particle_vbd_kernels, vbd_coupling_kernels
from newton._src.solvers.xpbd import kernels as xpbd_kernels
from newton._src.solvers.xpbd import tendon_kernels as xpbd_tendon_kernels
from newton.tests.unittest_utils import add_function_test, get_cuda_test_devices, get_test_devices

DETERMINISTIC_MODE = wp.DeterministicMode.RUN_TO_RUN


def _run_isolated(
    test,
    function_name,
    *args,
    module_name="newton.tests.determinism.test_solver_determinism",
    deterministic_mode=None,
):
    # Deterministic kernels and GPU runtime state persist for the life of the process.
    call_args = ", ".join(repr(arg) for arg in args)
    code = f"from {module_name} import {function_name}; {function_name}({call_args})"
    if deterministic_mode is not None:
        # Dependency guards import backends while registering tests.
        # Configure Warp before importing the test module in the fresh child.
        code = (
            "import sys; import warp as wp; assert 'mujoco_warp' not in sys.modules; "
            f"wp.config.deterministic = wp.DeterministicMode.{deterministic_mode.name}; " + code
        )

    env = os.environ.copy()
    env.pop("PYTHONWARNINGS", None)
    warning_args = newton.tests.unittest_utils.get_strict_warning_args()
    if newton.tests.unittest_utils.strict_warnings:
        policy = "import warnings; warnings.filterwarnings('error', module=r'newton(\\.|$)'); "
        for message in newton.tests.unittest_utils.allowed_deprecation_warnings:
            policy += (
                f"warnings.filterwarnings('default', message={re.escape(message)!r}, category=DeprecationWarning); "
            )
        code = policy + code

    result = subprocess.run(
        [sys.executable, *warning_args, "-c", code],
        capture_output=True,
        env=env,
        text=True,
        timeout=600,
        check=False,
    )
    test.assertEqual(
        result.returncode,
        0,
        f"{function_name} subprocess failed\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}",
    )
    sys.stderr.write(result.stderr)


def _snapshot(state, fields):
    return {field: np.array(getattr(state, field).numpy(), copy=True) for field in fields}


def _assert_snapshots_equal(first, second):
    """Compare snapshots bitwise, so signed zeros and NaN payloads must match too."""
    if first.keys() != second.keys():
        raise AssertionError(f"snapshot fields differ: {first.keys()} != {second.keys()}")
    for field in first:
        a, b = first[field], second[field]
        if a.dtype != b.dtype or a.shape != b.shape:
            raise AssertionError(f"{field} layout differs: {a.dtype}{a.shape} != {b.dtype}{b.shape}")
        if a.tobytes() != b.tobytes():
            np.testing.assert_array_equal(a, b, err_msg=f"non-deterministic {field}")
            raise AssertionError(f"non-deterministic {field}: values match but bit patterns differ")


def _soft_body_builder(dim=3):
    builder = newton.ModelBuilder()
    builder.add_soft_grid(
        pos=wp.vec3(-0.2, -0.2, 0.5),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0, 0.0, -0.1),
        dim_x=dim,
        dim_y=dim,
        dim_z=dim,
        cell_x=0.1,
        cell_y=0.1,
        cell_z=0.1,
        density=1.0e3,
        k_mu=5.0e4,
        k_lambda=5.0e4,
        k_damp=1.0e-2,
        fix_left=True,
        particle_radius=0.01,
    )
    return builder


def _build_soft_body(device):
    builder = _soft_body_builder()
    builder.color()
    return builder.finalize(device=device)


def _make_particle_solver(model, solver_name):
    if solver_name == "xpbd":
        return newton.solvers.SolverXPBD(model, iterations=5, deterministic=DETERMINISTIC_MODE)
    if solver_name == "semi_implicit":
        return newton.solvers.SolverSemiImplicit(model, deterministic=DETERMINISTIC_MODE)
    if solver_name == "vbd":
        return newton.solvers.SolverVBD(
            model,
            iterations=5,
            particle_enable_self_contact=True,
            particle_enable_tile_solve=False,
            particle_vertex_contact_buffer_size=64,
            particle_edge_contact_buffer_size=64,
            deterministic=DETERMINISTIC_MODE,
        )
    raise ValueError(f"Unsupported particle solver: {solver_name}")


def _run_particle_rollout(device, solver_name):
    model = _build_soft_body(device)
    solver = _make_particle_solver(model, solver_name)
    state_0, state_1 = model.state(), model.state()
    control = model.control()
    contacts = newton.CollisionPipeline(model).contacts()

    for _ in range(20):
        state_0.clear_forces()
        solver.step(state_0, state_1, control, contacts, 1.0 / 240.0)
        state_0, state_1 = state_1, state_0

    return _snapshot(state_0, ("particle_q", "particle_qd"))


def _check_particle_determinism(device, solver_name):
    with wp.ScopedDevice(device):
        first = _run_particle_rollout(device, solver_name)
        second = _run_particle_rollout(device, solver_name)
    _assert_snapshots_equal(first, second)


def test_particle_determinism(test, device, solver_name):
    _run_isolated(test, "_check_particle_determinism", str(device), solver_name)


def _check_vbd_particle_backward(device):
    """Check shared gradient modules and dynamic scatter capacity during CUDA graph replay."""
    builder = _soft_body_builder(dim=6)
    builder.add_spring(0, builder.particle_count - 1, ke=100.0, kd=2.0, control=0.0)
    builder.color()
    # Separate high-valence vertices so that even a tiled launch needs
    # more than one incident tetrahedron per lane on average.
    degree = np.bincount(np.asarray(builder.tet_indices).ravel())
    groups = []
    for group in builder.particle_color_groups:
        dense = degree[group] > particle_vbd_kernels.TILE_SIZE_TRI_MESH_ELASTICITY_SOLVE
        groups.extend(part for part in (group[dense], group[~dense]) if part.size)
    builder.set_coloring(groups)
    model = builder.finalize(device=device, requires_grad=True)
    start, end = model.state(), model.state()
    rng = np.random.default_rng(42)
    seed = wp.array(rng.normal(size=(model.particle_count, 3)), dtype=wp.vec3, device=device)
    start.particle_qd.assign(rng.normal(size=(model.particle_count, 3)))

    inputs = {
        "positions": start.particle_q,
        "gravity": model.gravity,
        "materials": model.tet_materials,
        "rest_lengths": model.spring_rest_length,
    }

    def gradients(solver, mode):
        adjoint = solver._particle_adjoint
        for module in (particle_derivatives, adjoint.corrections.module, adjoint.springs.module):
            if wp.get_module_options(module)["deterministic"] != mode:
                raise AssertionError(f"VBD backward module {module} did not use {mode}")
        return {name: array.grad.numpy().copy() for name, array in inputs.items()}

    disabled = wp.DeterministicMode.NOT_GUARANTEED
    for tiled in (False, True):
        options = {"iterations": 2, "particle_enable_tile_solve": tiled}
        if tiled:
            with mock.patch.object(wp.config, "deterministic", disabled):
                solver = newton.solvers.SolverVBD(model, deterministic=DETERMINISTIC_MODE, **options)
        else:
            solver = newton.solvers.SolverVBD(model, **options)
        with wp.Tape() as tape:
            solver.step(start, end, None, None, 1.0 / 120.0)
        tape.backward(grads={end.particle_q: seed})
        expected = gradients(solver, DETERMINISTIC_MODE)
        tape.zero()

        # A second solver can change the shared Warp modules between
        # recording and replaying the first solver's tape.
        other = newton.solvers.SolverVBD(model, deterministic=disabled, **options)
        with wp.Tape() as other_tape:
            other.step(start, end, None, None, 1.0 / 120.0)
        other_tape.backward(grads={end.particle_q: seed})
        for name, grad in gradients(other, disabled).items():
            np.testing.assert_allclose(grad, expected[name], rtol=1.0e-5, atol=1.0e-6)
        other_tape.zero()

        with wp.ScopedCapture(device=device) as capture:
            tape.backward(grads={end.particle_q: seed})
        for _ in range(2):
            wp.capture_launch(capture.graph)
            _assert_snapshots_equal(expected, gradients(solver, DETERMINISTIC_MODE))
            tape.zero()


def test_vbd_particle_backward(test, device):
    """Check that CUDA graph replay reproduces the eager VBD particle gradients exactly."""
    if not wp.is_mempool_enabled(device):
        test.skipTest("CUDA graph capture requires a memory pool")
    _run_isolated(test, "_check_vbd_particle_backward", str(device), deterministic_mode=DETERMINISTIC_MODE)


def _build_style3d_contact_scene(device, dynamics):
    """Exercise self-contact and particle-shape contact on separate cloth patches."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    newton.solvers.SolverStyle3D.register_custom_attributes(builder)
    for height in (0.0, 0.004):
        newton.solvers.style3d.add_cloth_grid(
            builder,
            pos=(0.0, 0.0, height),
            rot=wp.quat_identity(),
            vel=(0.0, 0.0, 0.0),
            dim_x=3,
            dim_y=3,
            cell_x=0.1,
            cell_y=0.1,
            mass=0.1,
        )
    # Keep the collider patch away from the layered sheets so their responses
    # independently prove that both contact paths ran.
    body_contact_start = builder.particle_count
    newton.solvers.style3d.add_cloth_grid(
        builder,
        pos=(1.0, 0.0, 0.002),
        rot=wp.quat_identity(),
        vel=(0.0, 0.0, 0.0),
        dim_x=1,
        dim_y=1,
        cell_x=0.1,
        cell_y=0.1,
        mass=0.1,
        particle_radius=0.005,
    )
    # Two overlapping colliders generate competing updates to each particle.
    # In ALL mode they also exchange forces with the cloth and a static support.
    body = -1
    if dynamics == newton.solvers.SolverStyle3D.Dynamics.ALL:
        body = builder.add_body()
        builder.add_shape_box(
            body=-1, xform=wp.transform((1.05, 0.05, -0.151), wp.quat_identity()), hx=0.15, hy=0.15, hz=0.05
        )
    for height in (-0.05, -0.052):
        builder.add_shape_box(
            body=body, xform=wp.transform((1.05, 0.05, height), wp.quat_identity()), hx=0.1, hy=0.1, hz=0.05
        )
    return builder.finalize(device=device), body_contact_start


def _assert_style3d_deterministic_options(solver):
    expected_records = 3 * (solver.collision.broad_phase_ef.shape[0] - 1) + 2
    for module, record_bound in (
        (style3d_kernels, 0),
        (style3d_contact_kernels, 0),
        (style3d_collision_kernels.eval_body_contact_kernel.module, 0),
        (style3d_collision_kernels.handle_vertex_triangle_contacts_kernel.module, expected_records),
        (style3d_collision_kernels.handle_edge_edge_contacts_kernel.module, expected_records),
        (style3d_collision_kernels.solve_untangling_kernel.module, expected_records),
    ):
        options = wp.get_module_options(module=module)
        if options["deterministic"] != DETERMINISTIC_MODE:
            raise AssertionError(f"Style3D module {module} runs with {options['deterministic']!r}")
        if options["deterministic_max_records"] != record_bound:
            raise AssertionError(f"Style3D module {module} has record bound {options['deterministic_max_records']}")


def _run_style3d_contact_rollout(device, use_graph, dynamics):
    model, body_contact_start = _build_style3d_contact_scene(device, dynamics)
    config = newton.solvers.SolverStyle3D.Config(iterations=1, linear_iterations=1)
    solver = newton.solvers.SolverStyle3D(model, config=config, dynamics=dynamics, deterministic=DETERMINISTIC_MODE)
    default_solver = newton.solvers.SolverStyle3D(
        model, config=config, dynamics=dynamics, deterministic=wp.DeterministicMode.NOT_GUARANTEED
    )
    pipeline = newton.CollisionPipeline(model, deterministic=DETERMINISTIC_MODE)
    contacts = pipeline.contacts()
    control = model.control()
    state_in, state_out = model.state(), model.state()
    default_state_in, default_state_out = model.state(), model.state()
    fields = ("particle_q", "particle_qd")
    if model.body_count:
        fields += ("body_q", "body_qd")

    def default_step():
        nonlocal default_state_in, default_state_out
        pipeline.collide(default_state_in, contacts)
        default_solver.step(default_state_in, default_state_out, control, contacts, 1.0 / 60.0)
        default_state_in, default_state_out = default_state_out, default_state_in

    def deterministic_step():
        nonlocal state_in, state_out
        pipeline.collide(state_in, contacts)
        solver.step(state_in, state_out, control, contacts, 1.0 / 60.0)
        state_in, state_out = state_out, state_in
        _assert_style3d_deterministic_options(solver)

    def assert_contact_response():
        hessians = solver.collision.contact_hessian_diags.numpy()
        if not np.any(hessians[:body_contact_start]):
            raise AssertionError("the layered cloth scene produced no self-contact Hessian")
        if solver._contact is not None:
            soft_tangents = solver._contact._soft_tangents.numpy()
            contact_hessians = soft_tangents["hessian"][soft_tangents["active"] != 0]
            if not np.any((soft_tangents["active"] != 0) & (soft_tangents["body"] >= 0)):
                raise AssertionError("the collider patch produced no coupled particle-body contact")
            if not np.any(solver._contact._tangents.numpy()["active"]):
                raise AssertionError("the collider body produced no rigid contact")
            if np.array_equal(state_in.body_q.numpy(), model.body_q.numpy()):
                raise AssertionError("the collider body produced no contact response")
        else:
            contact_hessians = hessians[body_contact_start:]
        if int(contacts.soft_contact_count.numpy()[0]) == 0 or not np.any(contact_hessians):
            raise AssertionError("the collider patch produced no particle-shape contact Hessian")
        positions = state_in.particle_q.numpy()
        initial_positions = model.particle_q.numpy()
        if np.array_equal(positions[:body_contact_start], initial_positions[:body_contact_start]):
            raise AssertionError("the layered cloth scene produced no self-contact response")
        if not np.any(positions[body_contact_start:, 2] > initial_positions[body_contact_start:, 2]):
            raise AssertionError("the collider patch produced no upward contact response")

    if use_graph:
        # Exercise eager overflow checks before capture, with a default-mode step
        # between the two deterministic steps to verify option restoration.
        default_step()
        deterministic_step()
        assert_contact_response()

        default_step()
        with wp.ScopedCapture() as capture:
            # Keep the same input buffer at the start of every graph replay.
            for _ in range(2):
                pipeline.collide(state_in, contacts)
                solver.step(state_in, state_out, control, contacts, 1.0 / 60.0)
                state_in, state_out = state_out, state_in
        _assert_style3d_deterministic_options(solver)
        for _ in range(3):
            wp.capture_launch(capture.graph)
        return _snapshot(state_in, fields)

    for step_index in range(3):
        default_step()
        deterministic_step()
        if step_index == 0:
            assert_contact_response()
    return _snapshot(state_in, fields)


def _check_style3d_contact_determinism(device, use_graph, dynamics_name):
    dynamics = newton.solvers.SolverStyle3D.Dynamics[dynamics_name]
    with wp.ScopedDevice(device):
        first = _run_style3d_contact_rollout(device, use_graph, dynamics)
        second = _run_style3d_contact_rollout(device, use_graph, dynamics)
    _assert_snapshots_equal(first, second)


def test_style3d_contact_determinism(test, device, use_graph, dynamics_name):
    """Repeat cloth and rigid contact bitwise with eager steps and CUDA graph replay."""
    if use_graph and not wp.get_device(device).is_cuda:
        test.skipTest("CUDA graph capture requires a CUDA device")
    _run_isolated(test, "_check_style3d_contact_determinism", str(device), use_graph, dynamics_name)


def _build_branching_articulation(device):
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    newton.solvers.SolverMuJoCo.register_custom_attributes(builder)

    root = builder.add_link()
    builder.add_shape_box(root, hx=0.15, hy=0.1, hz=0.1)
    joints = [builder.add_joint_revolute(parent=-1, child=root, axis=newton.Axis.Z)]

    for y in (-0.45, -0.15, 0.15, 0.45):
        child = builder.add_link()
        builder.add_shape_box(child, hx=0.2, hy=0.05, hz=0.05)
        joints.append(
            builder.add_joint_revolute(
                parent=root,
                child=child,
                axis=newton.Axis.Y,
                parent_xform=wp.transform(wp.vec3(0.0, y, 0.0), wp.quat_identity()),
                child_xform=wp.transform(wp.vec3(-0.2, 0.0, 0.0), wp.quat_identity()),
            )
        )

    builder.add_articulation(joints)
    model = builder.finalize(device=device)
    joint_q = np.linspace(-0.2, 0.2, model.joint_coord_count, dtype=np.float32)
    model.joint_q.assign(joint_q)
    return model


def _check_mujoco_sparse_articulation_construction(device):
    with wp.ScopedDevice(device):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
        joints = []
        parent = -1
        for _ in range(70):
            child = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3, dtype=np.float32)))
            joints.append(builder.add_joint_revolute(parent=parent, child=child, axis=newton.Axis.Z))
            parent = child
        builder.add_articulation(joints)

        model = builder.finalize(device=device)
        state_in, state_out = model.state(), model.state()
        newton.eval_fk(model, state_in.joint_q, state_in.joint_qd, state_in)
        solver = newton.solvers.SolverMuJoCo(
            model,
            use_mujoco_cpu=False,
            disable_contacts=True,
            iterations=1,
            ls_iterations=1,
            deterministic=DETERMINISTIC_MODE,
        )

        solver.step(state_in, state_out, model.control(), None, 1.0 / 240.0)
        if not np.isfinite(state_out.joint_q.numpy()).all():
            raise AssertionError("MuJoCo sparse articulation produced non-finite joint coordinates")


def test_mujoco_sparse_articulation_construction(test, device):
    _run_isolated(test, "_check_mujoco_sparse_articulation_construction", str(device))


def _make_articulation_solver(model, solver_name):
    if solver_name == "featherstone":
        return newton.solvers.SolverFeatherstone(model, deterministic=DETERMINISTIC_MODE)
    if solver_name == "mujoco":
        return newton.solvers.SolverMuJoCo(
            model,
            use_mujoco_cpu=False,
            disable_contacts=True,
            iterations=10,
            ls_iterations=5,
            deterministic=DETERMINISTIC_MODE,
        )
    raise ValueError(f"Unsupported articulation solver: {solver_name}")


def _run_articulation_rollout(device, solver_name):
    model = _build_branching_articulation(device)
    solver = _make_articulation_solver(model, solver_name)
    state_0, state_1 = model.state(), model.state()
    control = model.control()
    control.joint_f.assign(np.linspace(1.0, 5.0, model.joint_dof_count, dtype=np.float32))
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)

    for _ in range(20):
        state_0.clear_forces()
        solver.step(state_0, state_1, control, None, 1.0 / 240.0)
        state_0, state_1 = state_1, state_0

    return _snapshot(state_0, ("body_q", "body_qd", "joint_q", "joint_qd"))


def _check_articulation_determinism(device, solver_name):
    with wp.ScopedDevice(device):
        first = _run_articulation_rollout(device, solver_name)
        second = _run_articulation_rollout(device, solver_name)
    _assert_snapshots_equal(first, second)


def test_articulation_determinism(test, device, solver_name):
    _run_isolated(test, "_check_articulation_determinism", str(device), solver_name)


def _check_featherstone_mimic_determinism(device):
    """Check replicated mimic reductions and graph replay in an isolated process."""
    chain = newton.ModelBuilder()
    parent = -1
    joints = []
    for i in range(12):
        link = chain.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
        joints.append(chain.add_joint_revolute(parent, link, axis=newton.Axis.X if i % 2 else newton.Axis.Y))
        parent = link
    chain.add_articulation(joints)
    chain.set_joint_mimic(joints[-1], joints[-3], coeffs=(0.0, -1.0))
    chain.set_joint_mimic(joints[-2], joints[-3], coeffs=(0.1, 0.5))
    builder = newton.ModelBuilder()
    # 64 worlds expose inertia overflow, but forces still fit the minimum
    # record allocation. 256 worlds expose both reductions independently.
    builder.replicate(chain, 256)
    model = builder.finalize(device=device)
    model.joint_q.assign(np.tile(np.linspace(0.05, 0.2, 12, dtype=np.float32), 256))
    state_in, state_out = model.state(), model.state()
    newton.eval_mimic(model, state_in)
    newton.eval_fk(model, state_in.joint_q, state_in.joint_qd, state_in)
    control = model.control()
    control.joint_f.assign(np.linspace(-1.0, 1.0, model.joint_dof_count, dtype=np.float32))
    fields = ("joint_q", "joint_qd")
    reference = newton.solvers.SolverFeatherstone(model, deterministic=wp.DeterministicMode.NOT_GUARANTEED)
    reference.step(state_in, state_out, control, None, 1.0e-3)
    expected = _snapshot(state_out, fields)

    solver = newton.solvers.SolverFeatherstone(model, deterministic=DETERMINISTIC_MODE)
    solver.step(state_in, state_out, control, None, 1.0e-3)
    first = _snapshot(state_out, fields)
    for field in fields:
        np.testing.assert_allclose(first[field], expected[field], atol=1.0e-6, rtol=1.0e-5)
        if not np.isfinite(first[field]).all():
            raise AssertionError(f"Mimic reduction produced non-finite {field}")
    with wp.ScopedCapture(device=device) as capture:
        solver.step(state_in, state_out, control, None, 1.0e-3)
    for _ in range(2):
        state_out.joint_q.fill_(float("nan"))
        state_out.joint_qd.fill_(float("nan"))
        wp.capture_launch(capture.graph)
        _assert_snapshots_equal(first, _snapshot(state_out, fields))


def test_featherstone_mimic_determinism(test, device):
    """Avoid inertia and force record overflow in replicated mimic articulations."""
    _run_isolated(test, "_check_featherstone_mimic_determinism", str(device))


def _build_rigid_pile(device, requires_grad=False):
    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    rng = np.random.default_rng(42)
    half = 0.1
    for k in range(3):
        for j in range(3):
            for i in range(3):
                body = builder.add_body(
                    xform=wp.transform(
                        wp.vec3(i * 0.19 + 0.02 * k, j * 0.19, half + k * 0.21),
                        wp.quat_rpy(*rng.uniform(-0.3, 0.3, size=3)),
                    )
                )
                if (i + j + k) % 2:
                    builder.add_shape_box(body, hx=half, hy=half, hz=half)
                else:
                    builder.add_shape_sphere(body, radius=half)
    return builder.finalize(device=device, requires_grad=requires_grad)


def _make_rigid_solver(model, solver_name):
    if solver_name == "xpbd":
        return newton.solvers.SolverXPBD(model, iterations=4, deterministic=DETERMINISTIC_MODE)
    if solver_name == "semi_implicit":
        return newton.solvers.SolverSemiImplicit(model, deterministic=DETERMINISTIC_MODE)
    if solver_name == "featherstone":
        return newton.solvers.SolverFeatherstone(model, deterministic=DETERMINISTIC_MODE)
    raise ValueError(f"Unsupported rigid solver: {solver_name}")


def _run_rigid_pile_rollout(device, solver_name, use_graph):
    model = _build_rigid_pile(device)
    solver = _make_rigid_solver(model, solver_name)
    pipeline = newton.CollisionPipeline(model, deterministic=wp.DeterministicMode.RUN_TO_RUN)
    contacts = pipeline.contacts()
    observables = None
    if solver_name == "xpbd":
        # Cover XPBD's per-contact impulse accumulation through its contact-force output.
        observables = solver.observables({newton.solvers.SolverBase.ObservableKind.CONTACT_F}, contacts=contacts)
    state_0, state_1 = model.state(), model.state()
    control = model.control()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
    dt = 1.0 / 600.0

    def step_pair():
        nonlocal state_0, state_1
        for _ in range(2):
            state_0.clear_forces()
            pipeline.collide(state_0, contacts)
            solver.step(state_0, state_1, control, contacts, dt, observables=observables)
            state_0, state_1 = state_1, state_0

    # Step eagerly first so Warp checks its deterministic record buffers for overflow.
    step_pair()
    if use_graph:
        with wp.ScopedCapture() as capture:
            step_pair()
        for _ in range(39):
            wp.capture_launch(capture.graph)
    else:
        for _ in range(40):
            step_pair()

    if contacts.rigid_contact_count.numpy()[0] == 0:
        raise AssertionError("rigid pile produced no contacts")
    snapshot = _snapshot(state_0, ("body_q", "body_qd"))
    if observables is not None:
        contact_f = np.array(observables.contact_f.numpy(), copy=True)
        if not np.any(contact_f):
            raise AssertionError("rigid pile produced no XPBD contact forces")
        snapshot["contact_f"] = contact_f
    return snapshot


def _check_rigid_pile_determinism(device, solver_name, use_graph):
    with wp.ScopedDevice(device):
        first = _run_rigid_pile_rollout(device, solver_name, use_graph)
        second = _run_rigid_pile_rollout(device, solver_name, use_graph)
    _assert_snapshots_equal(first, second)


def _global_mode_collision_scene(device):
    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.09), wp.quat_identity()))
    builder.add_shape_mesh(body, mesh=newton.Mesh.create_box(0.1, 0.1, 0.1))
    for i in range(2):
        body = builder.add_body(xform=wp.transform(wp.vec3(0.3 * (i + 1), 0.0, 0.09), wp.quat_identity()))
        builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
    model = builder.finalize(device=device)
    state = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    return model, state


def _check_collision_inherits_global_mode(device):
    """Collide under a process-wide RUN_TO_RUN with an inherited and an explicit mode."""
    with wp.ScopedDevice(device):
        model, state = _global_mode_collision_scene(device)
        results = []
        for deterministic in (None, wp.DeterministicMode.RUN_TO_RUN):
            pipeline = newton.CollisionPipeline(model, deterministic=deterministic)
            if pipeline.deterministic != wp.DeterministicMode.RUN_TO_RUN:
                raise AssertionError(f"pipeline runs {pipeline.deterministic!r}")
            contacts = pipeline.contacts()
            pipeline.collide(state, contacts)
            count = int(contacts.rigid_contact_count.numpy()[0])
            if count == 0:
                raise AssertionError("scene produced no contacts")
            results.append({"count": np.array(count), **_snapshot(contacts, ("rigid_contact_normal",))})
    _assert_snapshots_equal(*results)
    # Only the collision kernels opt out; other geometry utilities keep Warp's option.
    from newton._src.geometry import bvh, inertia, sdf_utils  # noqa: PLC0415

    for module in (bvh, inertia, sdf_utils):
        mode = wp.get_module_options(module)["deterministic"]
        if mode != wp.DeterministicMode.RUN_TO_RUN:
            raise AssertionError(f"{module.__name__} compiles with {mode!r} after collision")


def test_collision_inherits_global_mode(test, device):
    _run_isolated(
        test, "_check_collision_inherits_global_mode", str(device), deterministic_mode=wp.DeterministicMode.RUN_TO_RUN
    )


def _check_collision_after_global_mode_reset(device):
    """Collide with the default mode after the global RUN_TO_RUN active at import is cleared."""
    wp.config.deterministic = wp.DeterministicMode.NOT_GUARANTEED
    with wp.ScopedDevice(device):
        model, state = _global_mode_collision_scene(device)
        pipeline = newton.CollisionPipeline(model)
        if pipeline.deterministic != wp.DeterministicMode.NOT_GUARANTEED:
            raise AssertionError(f"pipeline runs {pipeline.deterministic!r}")
        contacts = pipeline.contacts()
        pipeline.collide(state, contacts)
        if int(contacts.rigid_contact_count.numpy()[0]) == 0:
            raise AssertionError("scene produced no contacts")


def test_collision_after_global_mode_reset(test, device):
    _run_isolated(
        test,
        "_check_collision_after_global_mode_reset",
        str(device),
        deterministic_mode=wp.DeterministicMode.RUN_TO_RUN,
    )


def test_rigid_pile_determinism(test, device, solver_name, use_graph):
    if use_graph and not wp.get_device(device).is_cuda:
        test.skipTest("CUDA graph capture requires a CUDA device")
    _run_isolated(test, "_check_rigid_pile_determinism", str(device), solver_name, use_graph)


def _build_kamino_scene(device, *, world_count=16, num_links=3, start_at_limit=False):
    """Stack boxes on the ground next to an optional hinged chain."""
    world = newton.ModelBuilder()
    cfg = newton.ModelBuilder.ShapeConfig(gap=0.0)
    if not num_links:  # Spatial friction for the contact-only LOX replay.
        cfg.friction_mode = newton.ShapeFrictionMode.SLIDING_TORSIONAL_ROLLING
        cfg.mu_torsional, cfg.mu_rolling = 0.02, 0.01
    for k in range(2):
        body = world.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 0.25 + 0.5 * k), wp.quat_identity()))
        world.add_shape_box(body, hx=0.25, hy=0.25, hz=0.25, cfg=cfg)
        world.add_articulation([world.add_joint_free(parent=-1, child=body)])
    joints, parent = [], -1
    for k in range(num_links):
        body = world.add_link(xform=wp.transform(wp.vec3(2.25 + 0.5 * k, 0.0, 0.6), wp.quat_identity()))
        world.add_shape_box(body, hx=0.22, hy=0.05, hz=0.05, cfg=cfg)
        anchor = wp.vec3(2.0, 0.0, 0.6) if k == 0 else wp.vec3(0.25, 0.0, 0.0)
        joints.append(
            world.add_joint_revolute(
                parent=parent,
                child=body,
                axis=newton.Axis.Y,
                parent_xform=wp.transform(anchor, wp.quat_identity()),
                child_xform=wp.transform(wp.vec3(-0.25, 0.0, 0.0), wp.quat_identity()),
                limit_lower=-0.4,
                limit_upper=-0.01 if start_at_limit else 0.4,
            )
        )
        parent = body
    if joints:
        world.add_articulation(joints)

    scene = newton.ModelBuilder()
    scene.add_ground_plane(cfg=cfg if not num_links else None)
    for w in range(world_count):
        scene.add_world(world, xform=wp.transform(wp.vec3(6.0 * w, 0.0, 0.0), wp.quat_identity()))
    return scene.finalize(device=device)


def _run_kamino_rollout(device, capture_first_step, *, dynamics_solver="padmm", num_links=3, **options):
    padmm = dynamics_solver == "padmm"
    step_pairs = 75 if padmm else 2
    model = _build_kamino_scene(device, world_count=16 if padmm else 2, num_links=num_links, start_at_limit=not padmm)
    if "scc" in options:
        options["scc"] = SCCSolverConfig(**options["scc"])
    if "lox" in options:
        options["lox"] = LOXSolverConfig(**options["lox"])
    solver_type = newton.solvers.SolverKamino
    config = solver_type.Config.from_model(
        model, dynamics_solver=dynamics_solver, deterministic=DETERMINISTIC_MODE, **options
    )
    solver = solver_type(model, config=config)
    if dynamics_solver == "lox" and num_links:
        # Another solver changes the kernel mode before this one reseeds its joint penalties.
        off = wp.DeterministicMode.NOT_GUARANTEED
        solver_type(model, config=solver_type.Config(dynamics_solver="lox", deterministic=off))
        np.testing.assert_equal(wp.get_module_options(system_kernels)["deterministic"], off)
        solver.notify_model_changed(newton.ModelFlags.BODY_INERTIAL_PROPERTIES)
        np.testing.assert_equal(wp.get_module_options(system_kernels)["deterministic"], DETERMINISTIC_MODE)
    pipeline = newton.CollisionPipeline(
        model, rigid_contact_max=64 * model.world_count, deterministic=wp.DeterministicMode.RUN_TO_RUN
    )
    contacts = pipeline.contacts()
    state_0, state_1 = model.state(), model.state()
    control = model.control()
    if padmm:
        control.joint_f.assign(np.where(np.arange(model.joint_dof_count) % 15 >= 12, 0.5, 0.0).astype(np.float32))
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)

    def step_pair():
        for state_in, state_out in ((state_0, state_1), (state_1, state_0)):
            state_in.clear_forces()
            pipeline.collide(state_in, contacts)
            solver.step(state_in, state_out, control, contacts, 1.0 / 600.0)

    if capture_first_step:
        # The first step runs inside the capture, so solver setup must not read back from the device there.
        with wp.ScopedCapture(device=device) as capture:
            step_pair()
        for _ in range(step_pairs):
            wp.capture_launch(capture.graph)
    else:
        for _ in range(step_pairs):
            step_pair()

    if dynamics_solver == "lox":
        np.testing.assert_array_equal(solver.status.numpy()["failed"], 0)
    snapshot = _snapshot(state_0, ("body_q", "body_qd"))
    for field, values in snapshot.items():
        if not np.isfinite(values).all():
            raise AssertionError(f"Kamino rollout produced non-finite {field}")
    if solver._contacts_kamino.world_active_contacts.numpy().min() < 2:
        raise AssertionError("Expected several contacts per world")
    if num_links and solver._solver_kamino._limits.world_active_limits.numpy().min() < 2:
        raise AssertionError("Expected several joint limits per articulated world")
    return snapshot


def _check_kamino_determinism(device, options, capture_first_step):
    with wp.ScopedDevice(device):
        first = _run_kamino_rollout(device, capture_first_step, **options)
        second = _run_kamino_rollout(device, capture_first_step, **options)
        _assert_snapshots_equal(first, second)
        if capture_first_step and options.get("dynamics_solver") == "lox":
            _assert_snapshots_equal(first, _run_kamino_rollout(device, False, **options))


def test_kamino_determinism(test, device, options, capture_first_step):
    """Check that independent Kamino rollouts match bitwise."""
    _run_isolated(test, "_check_kamino_determinism", str(device), options, capture_first_step)


def _linear_solver(linear_solver_type, **kwargs):
    return ConstrainedDynamicsConfig(linear_solver_type=linear_solver_type, linear_solver_kwargs=kwargs)


class TestSolverDeterminism(unittest.TestCase):
    def test_kamino_rejects_unsupported_deterministic_configs(self):
        """Reject unsupported determinism configurations at construction and after mutation."""
        config_type = newton.solvers.SolverKamino.Config
        for name, options in (
            (
                "SCC capped RCM",
                {"dynamics_solver": "scc", "scc": SCCSolverConfig(bilateral_solver_kwargs={"rcm_max_bfs_iters": 2})},
            ),
            ("padmm with sparse dynamics", {"sparse_jacobian": True, "sparse_dynamics": True}),
            ("CRF linear solver", {"dynamics": _linear_solver("CRF")}),
            ("LLTBRCM with rcm_max_bfs_iters", {"dynamics": _linear_solver("LLTBRCM", rcm_max_bfs_iters=2)}),
        ):
            with self.subTest(name):
                with self.assertRaisesRegex(ValueError, "does not support"):
                    config_type(deterministic=DETERMINISTIC_MODE, **options)
                config = config_type(**options)
                config.deterministic = DETERMINISTIC_MODE
                with self.assertRaisesRegex(ValueError, "does not support"):
                    config.validate()

        # CRF omits the assembled Jacobian products required by SCC, regardless of determinism.
        for mode in (None, wp.DeterministicMode.NOT_GUARANTEED, DETERMINISTIC_MODE):
            with self.subTest(scc_crf=mode), self.assertRaisesRegex(ValueError, "SCC.*CRF"):
                config_type(
                    dynamics_solver="scc",
                    dynamics=ConstrainedDynamicsConfig(preconditioning=False, linear_solver_type="CRF"),
                    deterministic=mode,
                )


def _emit_warning_for_policy_test(category_name, message):
    warnings.warn_explicit(message, getattr(builtins, category_name), __file__, 1, module=__name__)


@wp.kernel
def _copy_spatial_vectors(src: wp.array[wp.spatial_vector], dst: wp.array[wp.spatial_vector]):
    tid = wp.tid()
    dst[tid] = src[tid]


def _check_contact_gather_backward(device, gather_name):
    """Differentiate a per-body contact gather for a body with more sides than Warp's record floor.

    Gradients must reach both the contact-side values and the body values accumulated before the gather.
    ``gather_name`` selects the SemiImplicit/Featherstone wrench gather or the XPBD delta gather.
    """
    from newton._src.solvers.contact_gather import gather_contact_side_wrenches  # noqa: PLC0415

    side_count = 2000
    with wp.ScopedDevice(device):
        # Body 0 owns sides [0, side_count), body 1 owns the last side.
        body_start = wp.array([0, side_count], dtype=wp.int32)
        body_end = wp.array([side_count, side_count + 1], dtype=wp.int32)
        sides = wp.array(np.arange(side_count + 1, dtype=np.int32), dtype=wp.int32)
        side_wrench = wp.ones(side_count + 1, dtype=wp.spatial_vector, requires_grad=True)
        # The gather adds to a body wrench that earlier kernels already wrote.
        prior_wrench = wp.full(2, value=wp.spatial_vector(0.5, 0.5, 0.5, 0.5, 0.5, 0.5), requires_grad=True)
        body_wrench = wp.zeros(2, dtype=wp.spatial_vector, requires_grad=True)
        tape = wp.Tape()
        with tape:
            wp.launch(_copy_spatial_vectors, dim=2, inputs=[prior_wrench], outputs=[body_wrench])
            if gather_name == "wrench":
                wp.launch(
                    gather_contact_side_wrenches,
                    dim=2,
                    inputs=[body_start, body_end, sides, side_wrench],
                    outputs=[body_wrench],
                )
            else:
                contact_active = wp.ones((side_count + 2) // 2, dtype=wp.int32)
                contact_inv_weight = wp.zeros(2, dtype=float)
                wp.launch(
                    xpbd_kernels.gather_body_contact_deltas,
                    dim=2,
                    inputs=[body_start, body_end, sides, side_wrench, contact_active],
                    outputs=[body_wrench, contact_inv_weight],
                )
        np.testing.assert_array_equal(body_wrench.numpy()[:, 0], [side_count + 0.5, 1.5])
        seed_np = np.array([[1.0] * 6, [2.0] * 6], dtype=np.float32)
        seed = wp.array(seed_np, dtype=wp.spatial_vector)
        expected_side = np.ones((side_count + 1, 6), dtype=np.float32)
        expected_side[side_count] = 2.0

        def check_gradients(mode):
            np.testing.assert_array_equal(side_wrench.grad.numpy(), expected_side, err_msg=f"{mode} side gradient")
            np.testing.assert_array_equal(prior_wrench.grad.numpy(), seed_np, err_msg=f"{mode} prior gradient")

        tape.backward(grads={body_wrench: seed})
        check_gradients("eager")

        tape.zero()
        with wp.ScopedCapture() as capture:
            tape.backward(grads={body_wrench: seed})
        tape.zero()
        wp.capture_launch(capture.graph)
        check_gradients("captured")


def test_contact_gather_backward(test, device, gather_name):
    _run_isolated(
        test, "_check_contact_gather_backward", str(device), gather_name, deterministic_mode=DETERMINISTIC_MODE
    )


@wp.kernel
def _body_height_loss(body_q: wp.array[wp.transform], loss: wp.array[float]):
    tid = wp.tid()
    wp.atomic_add(loss, 0, wp.transform_get_translation(body_q[tid])[2])


def _check_rigid_contact_backward(device, solver_name):
    """Differentiate a deterministic step through the rigid-contact gather."""
    with wp.ScopedDevice(device):
        model = _build_rigid_pile(device, requires_grad=True)
        solver = _make_rigid_solver(model, solver_name)
        pipeline = newton.CollisionPipeline(model, deterministic=wp.DeterministicMode.RUN_TO_RUN)
        contacts = pipeline.contacts()
        state_0, state_1 = model.state(), model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
        pipeline.collide(state_0, contacts)
        if contacts.rigid_contact_count.numpy()[0] == 0:
            raise AssertionError("rigid pile produced no contacts")
        loss = wp.zeros(1, dtype=float, requires_grad=True)
        tape = wp.Tape()
        with tape:
            solver.step(state_0, state_1, model.control(), contacts, 1.0 / 600.0)
            wp.launch(_body_height_loss, dim=model.body_count, inputs=[state_1.body_q], outputs=[loss])
        tape.backward(loss)
        grad = state_0.body_qd.grad.numpy()
        if not np.all(np.isfinite(grad)) or not np.any(grad):
            raise AssertionError(f"invalid body velocity gradient: {grad}")


def test_rigid_contact_backward(test, device, solver_name):
    _run_isolated(test, "_check_rigid_contact_backward", str(device), solver_name)


class TestSnapshotComparison(unittest.TestCase):
    def test_snapshots_compare_bitwise(self):
        """Values that compare equal but differ in bits, such as signed zeros, count as divergence."""
        snapshot = {"x": np.array([0.0, 1.0], dtype=np.float32)}
        _assert_snapshots_equal(snapshot, {"x": snapshot["x"].copy()})
        with self.assertRaisesRegex(AssertionError, "bit patterns differ"):
            _assert_snapshots_equal(snapshot, {"x": np.array([-0.0, 1.0], dtype=np.float32)})


class TestSolverDeterminismWarnings(unittest.TestCase):
    def test_allowlisted_deprecations_override_newton_error_filter(self):
        """Allow only acknowledged deprecations ahead of the Newton error filter."""
        allowed_prefix = "dependency.old_api is deprecated"
        with (
            mock.patch.object(newton.tests.unittest_utils, "strict_warnings", True),
            mock.patch.object(newton.tests.unittest_utils, "allowed_deprecation_warnings", (allowed_prefix,)),
        ):
            _run_isolated(self, "_emit_warning_for_policy_test", "DeprecationWarning", f"{allowed_prefix}; use new_api")
            for category, message in (
                ("DeprecationWarning", "unexpected deprecation"),
                ("UserWarning", allowed_prefix),
            ):
                with self.subTest(category=category), self.assertRaisesRegex(AssertionError, category):
                    _run_isolated(self, "_emit_warning_for_policy_test", category, message)


class TestSolverDeterminismOptions(unittest.TestCase):
    def setUp(self):
        self._modules = (
            xpbd_kernels,
            xpbd_tendon_kernels,
            contact_predictor,
            particle_vbd_kernels,
            particle_vbd_kernels.apply_planar_truncation_parallel_by_collision.module,
            semi_implicit_particle_kernels,
            vbd_coupling_kernels,
            jacobians,
            limits,
            wrenches,
            dual,
            delassus,
        )
        self._saved_config = wp.config.deterministic
        self._saved_options = {
            module: {
                "fast_math": wp.get_module_options(module=module)["fast_math"],
                "deterministic": wp.get_module_options(module=module)["deterministic"],
                "deterministic_max_records": wp.get_module_options(module=module)["deterministic_max_records"],
            }
            for module in self._modules
        }

    def tearDown(self):
        wp.config.deterministic = self._saved_config
        for module, options in self._saved_options.items():
            wp.set_module_options(options, module=module)

    def test_xpbd_resets_inherited_module_options(self):
        with wp.ScopedDevice("cpu"):
            model = _build_soft_body("cpu")
            newton.solvers.SolverXPBD(model, deterministic=DETERMINISTIC_MODE)
            options = wp.get_module_options(module=xpbd_kernels)
            self.assertEqual(options["deterministic"], DETERMINISTIC_MODE)
            self.assertEqual(options["deterministic_max_records"], 0)
            tendon_options = wp.get_module_options(module=xpbd_tendon_kernels)
            self.assertEqual(tendon_options["deterministic"], DETERMINISTIC_MODE)
            self.assertEqual(tendon_options["deterministic_max_records"], 0)

            wp.config.deterministic = wp.DeterministicMode.NOT_GUARANTEED
            newton.solvers.SolverXPBD(model)
            options = wp.get_module_options(module=xpbd_kernels)
            self.assertEqual(options["deterministic"], wp.DeterministicMode.NOT_GUARANTEED)
            self.assertEqual(options["deterministic_max_records"], 0)
            tendon_options = wp.get_module_options(module=xpbd_tendon_kernels)
            self.assertEqual(tendon_options["deterministic"], wp.DeterministicMode.NOT_GUARANTEED)
            self.assertEqual(tendon_options["deterministic_max_records"], 0)

    def test_matching_module_options_are_not_reapplied(self):
        options = {
            "deterministic": wp.get_module_options(module=xpbd_kernels)["deterministic"],
            "deterministic_max_records": wp.get_module_options(module=xpbd_kernels)["deterministic_max_records"],
        }
        with mock.patch.object(wp, "set_module_options") as set_module_options:
            _set_module_options_if_changed(options, module=xpbd_kernels)
        set_module_options.assert_not_called()

    def test_current_solver_skips_module_option_checks(self):
        model = newton.ModelBuilder().finalize(device="cpu")
        solver = newton.solvers.SolverXPBD(model)
        with mock.patch.object(wp, "get_module_options") as get_module_options:
            solver._apply_module_options()
        get_module_options.assert_not_called()

    def test_live_solvers_reapply_module_options_before_step(self):
        with wp.ScopedDevice("cpu"):
            model = newton.ModelBuilder().finalize(device="cpu")
            deterministic_solver = newton.solvers.SolverXPBD(model, deterministic=DETERMINISTIC_MODE)
            default_solver = newton.solvers.SolverXPBD(
                model,
                deterministic=wp.DeterministicMode.NOT_GUARANTEED,
            )
            state_0, state_1 = model.state(), model.state()

            deterministic_solver.step(state_0, state_1, None, None, 1.0 / 60.0)
            self.assertEqual(wp.get_module_options(module=xpbd_kernels)["deterministic"], DETERMINISTIC_MODE)
            self.assertEqual(
                wp.get_module_options(module=xpbd_tendon_kernels)["deterministic"],
                DETERMINISTIC_MODE,
            )

            default_solver.step(state_1, state_0, None, None, 1.0 / 60.0)
            self.assertEqual(
                wp.get_module_options(module=xpbd_kernels)["deterministic"],
                wp.DeterministicMode.NOT_GUARANTEED,
            )
            self.assertEqual(
                wp.get_module_options(module=xpbd_tendon_kernels)["deterministic"],
                wp.DeterministicMode.NOT_GUARANTEED,
            )

    def test_shared_semi_implicit_modules_reset_record_budget(self):
        with wp.ScopedDevice("cpu"):
            model = _build_soft_body("cpu")
            for solver_type in (newton.solvers.SolverSemiImplicit, newton.solvers.SolverFeatherstone):
                with self.subTest(solver_type=solver_type.__name__):
                    wp.set_module_options(
                        {"deterministic_max_records": 7},
                        module=semi_implicit_particle_kernels,
                    )
                    solver_type(model, deterministic=DETERMINISTIC_MODE)
                    options = wp.get_module_options(module=semi_implicit_particle_kernels)
                    self.assertEqual(options["deterministic"], DETERMINISTIC_MODE)
                    self.assertEqual(options["deterministic_max_records"], 0)

    def test_kamino_selects_deterministic_mode(self):
        """Resolve config modes and global defaults while preserving sparse Jacobian support."""
        solver_type = newton.solvers.SolverKamino
        model = _build_kamino_scene("cpu")
        config = solver_type.Config.from_model(model, deterministic=DETERMINISTIC_MODE, sparse_jacobian=True)
        solver = solver_type(model, config=config)
        self.assertEqual(solver.deterministic, DETERMINISTIC_MODE)
        wp.config.deterministic = DETERMINISTIC_MODE
        disabled = solver_type(model, config=solver_type.Config(deterministic=wp.DeterministicMode.NOT_GUARANTEED))
        self.assertEqual(disabled.deterministic, wp.DeterministicMode.NOT_GUARANTEED)
        inherited = solver_type.Config()
        self.assertEqual(solver_type(model, config=inherited).deterministic, DETERMINISTIC_MODE)
        self.assertIsNone(inherited.deterministic, "resolving the mode must not modify the caller's config")
        solver._apply_module_options()
        for module in (jacobians, limits, wrenches, dual, delassus):
            self.assertEqual(wp.get_module_options(module=module)["deterministic"], DETERMINISTIC_MODE)
        self.assertEqual(wp.get_module_options(module=limits)["deterministic_max_records"], 6)
        with self.assertRaisesRegex(TypeError, "warp.DeterministicMode"):
            solver_type.Config(deterministic=True)
        with self.assertRaisesRegex(ValueError, "GPU_TO_GPU"):
            solver_type.Config(deterministic=wp.DeterministicMode.GPU_TO_GPU)
        # SCC and LOX do not use the dual problem's traversal cap.
        capped = _linear_solver("LLTBRCM", rcm_max_bfs_iters=2)
        capped.preconditioning = False
        for dynamics_solver in ("scc", "lox"):
            with self.subTest(dynamics_solver=dynamics_solver):
                solver_type.Config(dynamics_solver=dynamics_solver, dynamics=capped, deterministic=DETERMINISTIC_MODE)
        for options in (
            {"dynamics_solver": "scc", "scc": SCCSolverConfig(bilateral_solver_kwargs={"rcm_max_bfs_iters": 2})},
            {"dynamics": _linear_solver("CRF")},
            {"sparse_jacobian": True, "sparse_dynamics": True},
        ):
            with self.subTest(options=options):
                with self.assertRaisesRegex(ValueError, "does not support"):
                    solver_type.Config(deterministic=DETERMINISTIC_MODE, **options)
                unsupported = solver_type.Config(**options)
                wp.config.deterministic = DETERMINISTIC_MODE
                # Checked on the config, without building a solver.
                requested = unsupported._requested_deterministic_mode()
                with self.assertWarnsRegex(newton.NewtonWarning, "runs NOT_GUARANTEED"):
                    mode = solver_type._supported_deterministic_mode(unsupported, requested, True)
                self.assertEqual(mode, wp.DeterministicMode.NOT_GUARANTEED)
        wp.config.deterministic = wp.DeterministicMode.GPU_TO_GPU
        with self.assertWarnsRegex(newton.NewtonWarning, "runs RUN_TO_RUN"):
            self.assertEqual(solver_type.Config()._requested_deterministic_mode(), DETERMINISTIC_MODE)

    def test_vbd_resets_inherited_module_options(self):
        """Keep the bounded minimum independent of the particle sum recording budget."""
        with wp.ScopedDevice("cpu"):
            model = _build_soft_body("cpu")
            newton.solvers.SolverVBD(
                model,
                particle_enable_self_contact=True,
                particle_enable_tile_solve=False,
                particle_contact_initialization=True,
                particle_vertex_contact_buffer_size=64,
                particle_edge_contact_buffer_size=64,
                deterministic=DETERMINISTIC_MODE,
            )
            options = wp.get_module_options(module=particle_vbd_kernels)
            self.assertEqual(options["deterministic"], DETERMINISTIC_MODE)
            records_per_buffer = (64 + particle_vbd_kernels.NUM_THREADS_PER_COLLISION_PRIMITIVE - 1) // (
                particle_vbd_kernels.NUM_THREADS_PER_COLLISION_PRIMITIVE
            )
            self.assertEqual(options["deterministic_max_records"], 6 * records_per_buffer)
            minimum = particle_vbd_kernels.apply_planar_truncation_parallel_by_collision.module
            min_options = wp.get_module_options(module=minimum)
            self.assertEqual(min_options["deterministic"], wp.DeterministicMode.NOT_GUARANTEED)
            self.assertEqual(min_options["fast_math"], options["fast_math"])
            options = wp.get_module_options(module=contact_predictor)
            self.assertEqual(options["deterministic"], DETERMINISTIC_MODE)
            self.assertEqual(options["deterministic_max_records"], 64)

            wp.config.deterministic = wp.DeterministicMode.NOT_GUARANTEED
            newton.solvers.SolverVBD(
                model,
                particle_enable_self_contact=False,
                particle_enable_tile_solve=False,
                particle_contact_initialization=True,
            )
            options = wp.get_module_options(module=particle_vbd_kernels)
            self.assertEqual(options["deterministic"], wp.DeterministicMode.NOT_GUARANTEED)
            self.assertEqual(options["deterministic_max_records"], 0)
            options = wp.get_module_options(module=contact_predictor)
            self.assertEqual(options["deterministic"], wp.DeterministicMode.NOT_GUARANTEED)
            self.assertEqual(options["deterministic_max_records"], 0)

    def test_vbd_coupling_hook_reapplies_deterministic_options(self):
        with wp.ScopedDevice("cpu"):
            model = _build_soft_body("cpu")
            deterministic_solver = newton.solvers.SolverVBD(
                model,
                particle_enable_self_contact=True,
                particle_enable_tile_solve=False,
                particle_vertex_contact_buffer_size=64,
                particle_edge_contact_buffer_size=64,
                deterministic=DETERMINISTIC_MODE,
            )
            newton.solvers.SolverVBD(
                model,
                particle_enable_self_contact=False,
                particle_enable_tile_solve=False,
                deterministic=wp.DeterministicMode.NOT_GUARANTEED,
            )

            deterministic_solver.coupling_notify_input_state_update(
                model.state(),
                newton.StateFlags.BODY_Q,
            )

            options = wp.get_module_options(module=vbd_coupling_kernels)
            records_per_buffer = (64 + particle_vbd_kernels.NUM_THREADS_PER_COLLISION_PRIMITIVE - 1) // (
                particle_vbd_kernels.NUM_THREADS_PER_COLLISION_PRIMITIVE
            )
            self.assertEqual(options["deterministic"], DETERMINISTIC_MODE)
            self.assertEqual(options["deterministic_max_records"], 5 * records_per_buffer)


devices = get_cuda_test_devices(mode="basic")
add_function_test(
    TestSolverDeterminism, "test_vbd_particle_backward", test_vbd_particle_backward, devices=devices, check_output=False
)
add_function_test(
    TestSolverDeterminism,
    "test_featherstone_mimic_determinism",
    test_featherstone_mimic_determinism,
    devices=devices,
    check_output=False,
)
for solver_name in ("xpbd", "semi_implicit", "vbd"):
    add_function_test(
        TestSolverDeterminism,
        f"test_particle_determinism_{solver_name}",
        test_particle_determinism,
        devices=devices,
        solver_name=solver_name,
        check_output=False,
    )

for solver_name in ("xpbd", "semi_implicit", "featherstone"):
    for use_graph in (False, True):
        add_function_test(
            TestSolverDeterminism,
            f"test_rigid_pile_determinism_{solver_name}{'_graph' if use_graph else ''}",
            test_rigid_pile_determinism,
            devices=devices,
            solver_name=solver_name,
            use_graph=use_graph,
            check_output=False,
        )

for dynamics_name in ("DEFORMABLE", "ALL"):
    for use_graph in (False, True):
        add_function_test(
            TestSolverDeterminism,
            f"test_style3d_contact_determinism_{dynamics_name.lower()}{'_graph' if use_graph else ''}",
            test_style3d_contact_determinism,
            devices=devices,
            use_graph=use_graph,
            dynamics_name=dynamics_name,
            check_output=False,
        )

for gather_name in ("wrench", "xpbd_delta"):
    add_function_test(
        TestSolverDeterminism,
        f"test_contact_gather_backward_{gather_name}",
        test_contact_gather_backward,
        devices=devices,
        gather_name=gather_name,
        check_output=False,
    )

for solver_name in ("xpbd", "semi_implicit"):
    add_function_test(
        TestSolverDeterminism,
        f"test_rigid_contact_backward_{solver_name}",
        test_rigid_contact_backward,
        devices=devices,
        solver_name=solver_name,
        check_output=False,
    )

for solver_name in ("featherstone", "mujoco"):
    add_function_test(
        TestSolverDeterminism,
        f"test_articulation_determinism_{solver_name}",
        test_articulation_determinism,
        devices=devices,
        solver_name=solver_name,
        check_output=False,
        requires=("mujoco", "mujoco_warp") if solver_name == "mujoco" else (),
    )

# Seven hinges give both Schur cases more than 32 bilateral rows per world.
sparse_schur = {"dynamics_solver": "scc", "sparse_dynamics": True, "num_links": 7}
for name, options, capture_first_step in (
    ("dense_jacobian", {"sparse_jacobian": False}, False),
    ("sparse_jacobian", {"sparse_jacobian": True}, False),
    ("dense_jacobian_graph", {"sparse_jacobian": False}, True),
    ("scc_dense_pgs", {"dynamics_solver": "scc", "num_links": 7}, False),
    ("scc_sparse_noschur_pgs", {"dynamics_solver": "scc", "sparse_dynamics": True}, False),
    ("scc_sparse_schur_pgs", {**sparse_schur, "scc": {"use_schur_complement": True}}, False),
    ("scc_sparse_apgd", {**sparse_schur, "scc": {"use_schur_complement": True, "unilateral_solver": "apgd"}}, False),
    ("lox_anderson", {"dynamics_solver": "lox", "lox": {"projection_acceleration": "anderson"}}, False),
    ("lox_spatial_nesterov_graph", {"dynamics_solver": "lox", "num_links": 0}, True),
):
    add_function_test(
        TestSolverDeterminism,
        f"test_kamino_determinism_{name}",
        test_kamino_determinism,
        devices=devices,
        options=options,
        capture_first_step=capture_first_step,
        check_output=False,
    )

add_function_test(
    TestSolverDeterminism,
    "test_collision_inherits_global_mode",
    test_collision_inherits_global_mode,
    devices=get_test_devices(mode="basic"),
    check_output=False,
)

add_function_test(
    TestSolverDeterminism,
    "test_collision_after_global_mode_reset",
    test_collision_after_global_mode_reset,
    devices=get_test_devices(mode="basic"),
    check_output=False,
)

add_function_test(
    TestSolverDeterminism,
    "test_mujoco_sparse_articulation_construction",
    test_mujoco_sparse_articulation_construction,
    devices=devices,
    check_output=False,
    requires=("mujoco", "mujoco_warp"),
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
