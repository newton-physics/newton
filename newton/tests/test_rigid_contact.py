# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import itertools
import unittest

import numpy as np
import warp as wp

import newton
from newton._src.core import quat_between_axes
from newton._src.geometry.contact_data import ContactData, contact_passes_gap_check
from newton._src.geometry.sdf_planar_recovery import MeshRecoveryContact, allocate_mesh_recovery
from newton._src.sim.collide import ContactWriterData, write_contact, write_contact_speculative
from newton._src.solvers.semi_implicit.kernels_contact import eval_body_contact_forces
from newton.tests.unittest_utils import (
    MUJOCO_MODULES,
    add_function_test,
    assert_np_equal,
    get_selected_cuda_test_devices,
    get_test_devices,
    requires,
)


def simulate(solver, model, state_0, state_1, control, collision_pipeline, contacts, sim_dt, substeps):
    for _ in range(substeps):
        state_0.clear_forces()
        if contacts is not None:
            collision_pipeline.collide(state_0, contacts)
        solver.step(state_0, state_1, control, contacts, sim_dt / substeps)
        state_0, state_1 = state_1, state_0


def test_shapes_on_plane(test, device, solver_fn):
    builder = newton.ModelBuilder()
    builder.default_shape_cfg.ke = 1e4
    builder.default_shape_cfg.kd = 500.0
    builder.add_ground_plane()
    size = 0.3
    # fmt: off
    vertices = np.array([
        [-size, -size, -size],
        [-size, -size, size],
        [-size, size, size],
        [-size, size, -size],
        [size, -size, -size],
        [size, -size, size],
        [size, size, size],
        [size, size, -size],
        [-size, -size, -size],
        [-size, -size, size],
        [size, -size, size],
        [size, -size, -size],
        [-size, size, -size],
        [-size, size, size],
        [size, size, size],
        [size, size, -size],
        [-size, -size, -size,],
        [-size, size, -size,],
        [size, size, -size,],
        [size, -size, -size,],
        [-size, -size, size],
        [-size, size, size],
        [size, size, size],
        [size, -size, size],
    ], dtype=np.float32)
    # Add some offset to the vertices to test proper handling of non-zero origin
    # e.g. MuJoCo transforms the mesh to the origin
    mesh_offset = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    vertices += mesh_offset
    cube_mesh = newton.Mesh(
        vertices=vertices,
        indices = [
            0, 1, 2,
            0, 2, 3,
            4, 6, 5,
            4, 7, 6,
            8, 10, 9,
            8, 11, 10,
            12, 13, 14,
            12, 14, 15,
            16, 17, 18,
            16, 18, 19,
            20, 22, 21,
            20, 23, 22,
        ],
    )
    # fmt: on

    builder = newton.ModelBuilder()
    # Parameters tuned for stability (reduced oscillations)
    # Lower stiffness and higher damping reduce contact oscillations
    builder.default_shape_cfg.ke = 1e4  # Reduced from 2e4 for less oscillation
    builder.default_shape_cfg.kd = 1000.0  # Increased from 500.0 for more damping
    # !!! disable friction for SemiImplicit integrators
    builder.default_shape_cfg.kf = 0.0
    # Set contact margin via ShapeConfig (preferred method)
    # Must be set BEFORE adding shapes
    # Using 0.1 like the example (which is stable)
    builder.default_shape_cfg.gap = 0.1

    expected_end_positions = []

    # Use same drop height as example (0.5) for consistency
    drop_height = 0.5
    for i, scale in enumerate([0.5, 1.0]):
        y_pos = i * 1.5

        b = builder.add_body(xform=wp.transform(wp.vec3(0.0, y_pos, drop_height), wp.quat_identity()))
        builder.add_shape_sphere(
            body=b,
            radius=0.1 * scale,
        )
        expected_end_positions.append(wp.vec3(0.0, y_pos, 0.1 * scale))

        b = builder.add_body(xform=wp.transform(wp.vec3(2.0, y_pos, drop_height), wp.quat_identity()))
        # Apply Y-axis rotation to capsule
        xform = wp.transform(wp.vec3(), quat_between_axes(newton.Axis.Z, newton.Axis.Y))
        builder.add_shape_capsule(
            body=b,
            xform=xform,
            radius=0.1 * scale,
            half_height=0.3 * scale,
        )
        expected_end_positions.append(wp.vec3(2.0, y_pos, 0.1 * scale))

        b = builder.add_body(xform=wp.transform(wp.vec3(4.0, y_pos, drop_height), wp.quat_identity()))
        builder.add_shape_box(
            body=b,
            hx=0.2 * scale,
            hy=0.25 * scale,
            hz=0.3 * scale,
        )
        expected_end_positions.append(wp.vec3(4.0, y_pos, 0.3 * scale))

        b = builder.add_body(xform=wp.transform(wp.vec3(5.0, y_pos, drop_height), wp.quat_identity()))
        builder.add_shape_cylinder(
            body=b,
            radius=0.1 * scale,
            half_height=0.3 * scale,
        )
        expected_end_positions.append(wp.vec3(5.0, y_pos, 0.3 * scale))

        b = builder.add_body(xform=wp.transform(wp.vec3(7.0, y_pos, drop_height), wp.quat_identity()))
        builder.add_shape_mesh(
            body=b,
            mesh=cube_mesh,
            scale=wp.vec3(scale, scale, scale),
        )
        expected_end_positions.append(wp.vec3(7.0, y_pos, 0.3 * scale))

    builder.add_ground_plane()

    model = builder.finalize(device=device)
    model.rigid_contact_max = 150

    # Create solver with stability parameters for Featherstone and SemiImplicit
    # For other solvers, use the default solver_fn
    temp_solver = solver_fn(model)
    if isinstance(temp_solver, newton.solvers.SolverFeatherstone):
        # Recreate with stability parameters
        solver = newton.solvers.SolverFeatherstone(
            model,
            angular_damping=0.15,  # Increased for more rotational stability
        )
    elif isinstance(temp_solver, newton.solvers.SolverSemiImplicit):
        # Recreate with stability parameters for SemiImplicit
        solver = newton.solvers.SolverSemiImplicit(
            model,
            angular_damping=0.15,  # Increased from default 0.05 for more rotational stability
        )
    else:
        solver = temp_solver
    state_0, state_1 = model.state(), model.state()
    control = model.control()
    if isinstance(solver, newton.solvers.SolverMuJoCo) and solver.use_mujoco_cpu:
        collision_pipeline = None
        contacts = None
    else:
        collision_pipeline = newton.CollisionPipeline(model)
        contacts = collision_pipeline.contacts()

    use_cuda_graph = device.is_cuda and wp.is_mempool_enabled(device)
    # Increased substeps for better stability (more substeps = smaller time steps = more stable)
    # More substeps help reduce contact oscillations
    substeps = 30  # Increased from 10 for better contact stability
    sim_dt = 1.0 / 60.0
    if use_cuda_graph:
        with wp.ScopedCapture(device) as capture:
            simulate(solver, model, state_0, state_1, control, collision_pipeline, contacts, sim_dt, substeps)
        graph = capture.graph

    for _ in range(120):
        if use_cuda_graph:
            wp.capture_launch(graph)
        else:
            simulate(solver, model, state_0, state_1, control, collision_pipeline, contacts, sim_dt, substeps)

    # Check that objects have settled on the ground
    body_q = state_0.body_q.numpy()
    body_qd = state_0.body_qd.numpy()
    expected_end_positions = np.array(expected_end_positions)

    # Check for NaN values in positions and velocities
    if np.any(np.isnan(body_q)) or np.any(np.isnan(body_qd)):
        nan_bodies_q = np.where(np.any(np.isnan(body_q), axis=1))[0]
        nan_bodies_qd = np.where(np.any(np.isnan(body_qd), axis=1))[0]
        all_nan_bodies = np.unique(np.concatenate((nan_bodies_q, nan_bodies_qd)))
        test.fail(
            f"Simulation produced NaN values for bodies: {list(all_nan_bodies)}. "
            "This indicates numerical instability. Check solver parameters and contact settings."
        )

    # Check velocities are near zero (objects at rest)
    max_linear_vel = np.max(np.abs(body_qd[:, :3]))
    max_angular_vel = np.max(np.abs(body_qd[:, 3:]))
    test.assertLess(
        max_linear_vel,
        0.2,
        f"Objects should be at rest, but max linear velocity is {max_linear_vel:.6f}",
    )
    test.assertLess(
        max_angular_vel,
        0.2,
        f"Objects should be at rest, but max angular velocity is {max_angular_vel:.6f}",
    )

    # Check final positions with tolerance for collision pipeline differences
    expected_end_positions = np.array(expected_end_positions)
    # Collision pipeline may produce slightly different final positions due to contact handling differences
    # Allow larger tolerance while still ensuring objects are on the ground
    assert_np_equal(body_q[:, :3], expected_end_positions, tol=0.25)
    expected_quats = np.tile(wp.quat_identity(), (model.body_count, 1))
    assert_np_equal(body_q[:, 3:], expected_quats, tol=1e-1)


def test_shape_collisions_gjk_mpr_multicontact(test, device, verbose=False):
    """Test that objects on a ramp with end wall remain stable (don't move or rotate significantly)"""

    # Scene Configuration (from example_basic_shapes2.py)
    RAMP_LENGTH = 10.0
    RAMP_THICKNESS = 0.5
    RAMP_ANGLE = np.radians(30.0)
    WALL_HEIGHT = 2.0
    CUBE_SIZE = 1.0 * 0.99
    RAMP_WIDTH = CUBE_SIZE * 2.01

    builder = newton.ModelBuilder()
    builder.default_shape_cfg.ke = 2e4
    builder.default_shape_cfg.kd = 500.0
    builder.default_shape_cfg.kf = 0.5  # Add some friction

    # Calculate ramp geometry
    ramp_center_y = RAMP_LENGTH / 2 * np.cos(RAMP_ANGLE)
    ramp_center_z = RAMP_LENGTH / 2 * np.sin(RAMP_ANGLE)
    ramp_center = wp.vec3(0.0, ramp_center_y, ramp_center_z)

    # Create tilted ramp using a plane (static)
    ramp_quat = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), float(RAMP_ANGLE))

    builder.add_shape_plane(
        body=-1,
        xform=wp.transform(p=ramp_center, q=ramp_quat),
        width=0,
        length=0,
    )

    # Compute coordinate system vectors for the tilted ramp
    ramp_forward = wp.quat_rotate(ramp_quat, wp.vec3(0.0, -1.0, 0.0))
    ramp_up = wp.quat_rotate(ramp_quat, wp.vec3(0.0, 0.0, 1.0))
    ramp_right = wp.quat_rotate(ramp_quat, wp.vec3(1.0, 0.0, 0.0))

    ramp_center_surface = ramp_center

    # Add side guide walls along the ramp
    guide_height = 0.3
    guide_thickness = 0.1

    # Left side guide wall
    left_guide_offset = (RAMP_WIDTH / 2 + guide_thickness / 2) * ramp_right
    left_guide_center = ramp_center + left_guide_offset + (guide_height / 2) * ramp_up
    builder.add_shape_box(
        body=-1,
        xform=wp.transform(p=left_guide_center, q=ramp_quat),
        hx=guide_thickness / 2,
        hy=RAMP_LENGTH / 2,
        hz=guide_height / 2,
    )

    # Right side guide wall
    right_guide_offset = -(RAMP_WIDTH / 2 + guide_thickness / 2) * ramp_right
    right_guide_center = ramp_center + right_guide_offset + (guide_height / 2) * ramp_up
    builder.add_shape_box(
        body=-1,
        xform=wp.transform(p=right_guide_center, q=ramp_quat),
        hx=guide_thickness / 2,
        hy=RAMP_LENGTH / 2,
        hz=guide_height / 2,
    )

    start_shift = 0.6 * RAMP_LENGTH

    # Create end wall at the bottom of the ramp
    tmp = ramp_center_surface + 0.5 * CUBE_SIZE * (ramp_up + start_shift * ramp_forward)
    wall_y = tmp.y - CUBE_SIZE / 2 * 1.4 - RAMP_THICKNESS / 2
    wall_z = tmp.z

    builder.add_shape_box(
        body=-1,
        xform=wp.transform(p=wp.vec3(0.0, wall_y, wall_z), q=wp.quat_identity()),
        hx=RAMP_WIDTH / 2,
        hy=RAMP_THICKNESS / 2,
        hz=WALL_HEIGHT / 2,
    )

    # Rotate shapes to match ramp orientation
    cube_quat = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), float(RAMP_ANGLE))

    offset_a = 0.5 * CUBE_SIZE * (ramp_up + ramp_right + start_shift * ramp_forward)
    offset_b = 0.5 * CUBE_SIZE * (ramp_up - ramp_right + start_shift * ramp_forward)

    # Cube 1 (left side)
    body_cube1 = builder.add_body(xform=wp.transform(p=ramp_center_surface + offset_a, q=cube_quat))
    builder.add_shape_box(body=body_cube1, hx=CUBE_SIZE / 2, hy=CUBE_SIZE / 2, hz=CUBE_SIZE / 2)

    # Cube 2 (right side)
    body_cube2 = builder.add_body(xform=wp.transform(p=ramp_center_surface + offset_b, q=cube_quat))
    builder.add_shape_box(body=body_cube2, hx=CUBE_SIZE / 2, hy=CUBE_SIZE / 2, hz=CUBE_SIZE / 2)

    # Spheres
    offset_a = 0.5 * CUBE_SIZE * (ramp_up + ramp_right + (start_shift - 2.01) * ramp_forward)
    offset_b = 0.5 * CUBE_SIZE * (ramp_up - ramp_right + (start_shift - 2.01) * ramp_forward)

    sphere_radius = CUBE_SIZE / 2
    body_sphere1 = builder.add_body(xform=wp.transform(p=ramp_center_surface + offset_a, q=cube_quat))
    builder.add_shape_sphere(body=body_sphere1, radius=sphere_radius)

    body_sphere2 = builder.add_body(xform=wp.transform(p=ramp_center_surface + offset_b, q=cube_quat))
    builder.add_shape_sphere(body=body_sphere2, radius=sphere_radius)

    # Capsule
    capsule_radius = CUBE_SIZE / 2
    capsule_height = 2 * capsule_radius
    offset_capsule = 0.5 * CUBE_SIZE * (ramp_up + (start_shift - 4.02) * ramp_forward)

    capsule_local_quat = quat_between_axes(newton.Axis.Z, newton.Axis.X)
    capsule_quat = cube_quat * capsule_local_quat

    body_capsule = builder.add_body(xform=wp.transform(p=ramp_center_surface + offset_capsule, q=capsule_quat))
    builder.add_shape_capsule(body=body_capsule, radius=capsule_radius, half_height=capsule_height / 2)

    # Cylinder
    cylinder_radius = CUBE_SIZE / 2
    cylinder_height = 4 * cylinder_radius
    offset_cylinder = 0.5 * CUBE_SIZE * (ramp_up + (start_shift - 6.03) * ramp_forward)

    cylinder_local_quat = quat_between_axes(newton.Axis.Z, newton.Axis.X)
    cylinder_quat = cube_quat * cylinder_local_quat

    body_cylinder = builder.add_body(xform=wp.transform(p=ramp_center_surface + offset_cylinder, q=cylinder_quat))
    builder.add_shape_cylinder(body=body_cylinder, radius=cylinder_radius, half_height=cylinder_height / 2)

    # Two more cubes after the cylinder
    offset_a = 0.5 * CUBE_SIZE * (ramp_up + ramp_right + (start_shift - 8.04) * ramp_forward)
    offset_b = 0.5 * CUBE_SIZE * (ramp_up - ramp_right + (start_shift - 8.04) * ramp_forward)

    # Cube 3 (left side)
    body_cube3 = builder.add_body(xform=wp.transform(p=ramp_center_surface + offset_a, q=cube_quat))
    builder.add_shape_box(body=body_cube3, hx=CUBE_SIZE / 2, hy=CUBE_SIZE / 2, hz=CUBE_SIZE / 2)

    # Cube 4 (right side)
    body_cube4 = builder.add_body(xform=wp.transform(p=ramp_center_surface + offset_b, q=cube_quat))
    builder.add_shape_box(body=body_cube4, hx=CUBE_SIZE / 2, hy=CUBE_SIZE / 2, hz=CUBE_SIZE / 2)

    # Two cones after the cubes (z-axis aligned with ramp_up)
    cone_radius = CUBE_SIZE / 2
    cone_height = 2 * cone_radius
    offset_a = 0.5 * CUBE_SIZE * (ramp_up + ramp_right + (start_shift - 10.05) * ramp_forward)
    offset_b = 0.5 * CUBE_SIZE * (ramp_up - ramp_right + (start_shift - 10.05) * ramp_forward)

    cone_quat = cube_quat

    # Cone 1 (left side)
    body_cone1 = builder.add_body(xform=wp.transform(p=ramp_center_surface + offset_a, q=cone_quat))
    builder.add_shape_cone(body=body_cone1, radius=cone_radius, half_height=cone_height / 2)

    # Cone 2 (right side)
    body_cone2 = builder.add_body(xform=wp.transform(p=ramp_center_surface + offset_b, q=cone_quat))
    builder.add_shape_cone(body=body_cone2, radius=cone_radius, half_height=cone_height / 2)

    # Two more cubes after the cones
    offset_a = 0.5 * CUBE_SIZE * (ramp_up + ramp_right + (start_shift - 12.06) * ramp_forward)
    offset_b = 0.5 * CUBE_SIZE * (ramp_up - ramp_right + (start_shift - 12.06) * ramp_forward)

    # Cube 5 (left side)
    body_cube5 = builder.add_body(xform=wp.transform(p=ramp_center_surface + offset_a, q=cube_quat))
    builder.add_shape_box(body=body_cube5, hx=CUBE_SIZE / 2, hy=CUBE_SIZE / 2, hz=CUBE_SIZE / 2)

    # Cube 6 (right side)
    body_cube6 = builder.add_body(xform=wp.transform(p=ramp_center_surface + offset_b, q=cube_quat))
    builder.add_shape_box(body=body_cube6, hx=CUBE_SIZE / 2, hy=CUBE_SIZE / 2, hz=CUBE_SIZE / 2)

    # Two cubes using convex hull representation (8 corner points)
    cube_half = CUBE_SIZE / 2
    cube_mesh = newton.Mesh.create_box(
        cube_half,
        cube_half,
        cube_half,
        duplicate_vertices=False,
        compute_normals=False,
        compute_uvs=False,
        compute_inertia=False,
    )

    offset_a = 0.5 * CUBE_SIZE * (ramp_up + ramp_right + (start_shift - 14.07) * ramp_forward)
    offset_b = 0.5 * CUBE_SIZE * (ramp_up - ramp_right + (start_shift - 14.07) * ramp_forward)

    convex_cube_quat = cube_quat

    # Convex Hull Cube 1 (left side)
    body_convex_cube1 = builder.add_body(xform=wp.transform(p=ramp_center_surface + offset_a, q=convex_cube_quat))
    builder.add_shape_convex_hull(body=body_convex_cube1, mesh=cube_mesh, scale=(1.0, 1.0, 1.0))

    # Convex Hull Cube 2 (right side)
    body_convex_cube2 = builder.add_body(xform=wp.transform(p=ramp_center_surface + offset_b, q=convex_cube_quat))
    builder.add_shape_convex_hull(body=body_convex_cube2, mesh=cube_mesh, scale=(1.0, 1.0, 1.0))

    # Add ground plane
    builder.add_ground_plane()

    # Finalize model (shape pairs are built automatically)
    model = builder.finalize(device=device)

    # Use XPBD solver
    solver = newton.solvers.SolverXPBD(model, iterations=2)
    state_0 = model.state()
    state_1 = model.state()
    control = model.control()

    # Store initial positions and rotations
    initial_body_q = state_0.body_q.numpy().copy()

    # Simulate for 100 frames (same as example_basic_shapes2.py)
    substeps = 10
    sim_dt = 1.0 / 60.0
    max_frames = 100
    collision_pipeline = newton.CollisionPipeline(model)
    contacts = collision_pipeline.contacts()

    for _frame in range(max_frames):
        for _ in range(substeps):
            state_0.clear_forces()
            collision_pipeline.collide(state_0, contacts)
            solver.step(state_0, state_1, control, contacts, sim_dt / substeps)
            state_0, state_1 = state_1, state_0

    # Get final positions and rotations
    final_body_q = state_0.body_q.numpy()

    # Print results for each body (same as example_basic_shapes2.py)
    if verbose:
        print("\n" + "=" * 80)
        print(f"TEST RESULTS AFTER {max_frames} FRAMES ({max_frames * sim_dt:.2f} seconds)")
        print("=" * 80)

        for i in range(model.body_count):
            # Calculate position displacement
            initial_pos = initial_body_q[i, :3]
            final_pos = final_body_q[i, :3]
            displacement = np.linalg.norm(final_pos - initial_pos)

            # Calculate rotation angle using quaternion math
            initial_quat = initial_body_q[i, 3:]
            final_quat = final_body_q[i, 3:]

            dot_product = np.abs(np.dot(initial_quat, final_quat))
            dot_product = np.clip(dot_product, 0.0, 1.0)
            rotation_angle_rad = 2.0 * np.arccos(dot_product)
            rotation_angle_deg = np.degrees(rotation_angle_rad)

            print(f"Body {i}: displacement = {displacement:.6f} units, rotation = {rotation_angle_deg:.2f} degrees")

        print("=" * 80 + "\n")

    # Now check thresholds (more relaxed than before)
    position_threshold = 0.15 * CUBE_SIZE  # Allow up to 0.15 * CUBE_SIZE movement
    max_rotation_deg = 10.0  # Allow up to 10 degrees rotation

    for i in range(model.body_count):
        initial_pos = initial_body_q[i, :3]
        final_pos = final_body_q[i, :3]
        displacement = np.linalg.norm(final_pos - initial_pos)

        test.assertLess(
            displacement,
            position_threshold,
            f"Body {i} moved {displacement:.6f}, exceeding threshold {position_threshold:.6f}",
        )

        initial_quat = initial_body_q[i, 3:]
        final_quat = final_body_q[i, 3:]

        dot_product = np.abs(np.dot(initial_quat, final_quat))
        dot_product = np.clip(dot_product, 0.0, 1.0)
        rotation_angle = 2.0 * np.arccos(dot_product)

        test.assertLess(
            rotation_angle,
            np.radians(max_rotation_deg),
            f"Body {i} rotated {np.degrees(rotation_angle):.2f} degrees, exceeding threshold {max_rotation_deg} degrees",
        )


def test_mesh_box_on_ground(test, device):
    """Test that a mesh box (created with create_box_mesh) rests stably on a ground plane.

    This test verifies that mesh collision works correctly by ensuring a box mesh
    placed on a ground plane remains at rest with zero velocities.
    """
    builder = newton.ModelBuilder()
    builder.default_shape_cfg.ke = 1.0e5
    builder.default_shape_cfg.kd = 1.0e3
    builder.default_shape_cfg.mu = 0.5

    # Add ground plane
    builder.add_ground_plane()

    # Create a box mesh (half extents = 0.5)
    box_half = 0.5
    box_mesh = newton.Mesh.create_box(
        box_half,
        box_half,
        box_half,
        duplicate_vertices=False,
        compute_normals=False,
        compute_uvs=False,
        compute_inertia=False,
    )

    # Add mesh box body, positioned so bottom face is at z=0 (center at z=box_half)
    body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, box_half), wp.quat_identity()))
    builder.add_shape_mesh(body=body, mesh=box_mesh)

    # Finalize model
    model = builder.finalize(device=device)

    # Create solver and states
    solver = newton.solvers.SolverXPBD(model, iterations=2)
    state_0 = model.state()
    state_1 = model.state()
    control = model.control()
    collision_pipeline = newton.CollisionPipeline(model)
    contacts = collision_pipeline.contacts()

    # Initialize kinematics
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)

    # Simulate for 1 second to let it settle
    sim_dt = 1.0 / 60.0
    substeps = 10
    max_frames = 60

    for _ in range(max_frames):
        for _ in range(substeps):
            state_0.clear_forces()
            collision_pipeline.collide(state_0, contacts)
            solver.step(state_0, state_1, control, contacts, sim_dt / substeps)
            state_0, state_1 = state_1, state_0

    # Get final state
    final_body_q = state_0.body_q.numpy()
    final_body_qd = state_0.body_qd.numpy()

    # Check position - should remain at approximately z=box_half
    final_z = final_body_q[body, 2]
    test.assertGreater(
        final_z,
        box_half * 0.9,
        f"Mesh box fell through ground (z={final_z:.6f}, expected ~{box_half:.6f})",
    )
    test.assertLess(
        final_z,
        box_half * 1.1,
        f"Mesh box jumped up unexpectedly (z={final_z:.6f}, expected ~{box_half:.6f})",
    )

    # Check all velocities are near zero (at rest)
    linear_vel = final_body_qd[body, :3]
    angular_vel = final_body_qd[body, 3:]

    for i, vel in enumerate(linear_vel):
        test.assertLess(
            abs(vel),
            0.01,
            f"Mesh box has non-zero linear velocity[{i}] = {vel:.6f}, should be at rest",
        )

    for i, vel in enumerate(angular_vel):
        test.assertLess(
            abs(vel),
            0.01,
            f"Mesh box has non-zero angular velocity[{i}] = {vel:.6f}, should be at rest",
        )


@requires(*MUJOCO_MODULES)
def test_mujoco_warp_newton_contacts(test, device):
    """Test that MuJoCo Warp solver correctly handles contact transfer from Newton's collision pipeline.

    This test creates 4 environments, each with a single cube on the ground, and verifies that the cubes
    remain stable (don't fall through the ground) when using Newton's collision detection with MuJoCo Warp solver.
    """
    # Create a simple cube model
    cube_builder = newton.ModelBuilder()
    cube_builder.default_shape_cfg.ke = 5.0e4
    cube_builder.default_shape_cfg.kd = 5.0e2
    cube_builder.default_shape_cfg.kf = 1.0e3
    cube_builder.default_shape_cfg.mu = 0.75

    # Add a single cube body
    cube_size = 0.5
    body = cube_builder.add_body(xform=wp.transform(wp.vec3(0, 0, cube_size), wp.quat_identity()))
    cube_builder.add_shape_box(body=body, hx=cube_size / 2, hy=cube_size / 2, hz=cube_size / 2)

    # Replicate the cube across 4 environments
    builder = newton.ModelBuilder()
    num_envs = 4
    builder.replicate(cube_builder, num_envs, spacing=(3, 3, 0))

    # Add ground plane
    builder.add_ground_plane()

    # Finalize model (shape pairs are built automatically)
    model = builder.finalize(device=device)

    collision_pipeline = newton.CollisionPipeline(model)
    contacts = collision_pipeline.contacts()
    # Create MuJoCo Warp solver with Newton contacts
    solver = newton.solvers.SolverMuJoCo(
        model,
        use_mujoco_cpu=False,
        use_mujoco_contacts=False,  # Use Newton's collision pipeline instead of MuJoCo's
        solver="newton",
        integrator="euler",
        njmax=100,
        nconmax=50,
        cone="elliptic",
        impratio=100,
        iterations=100,
        ls_iterations=50,
    )

    state_0 = model.state()
    state_1 = model.state()
    control = model.control()

    # Store initial positions (cubes should be at z = cube_size)
    initial_body_q = state_0.body_q.numpy().copy()

    # Simulate for enough frames to ensure cubes settle
    substeps = 6
    sim_dt = 1.0 / 60.0
    max_frames = 100

    for _ in range(max_frames):
        for _ in range(substeps):
            state_0.clear_forces()

            collision_pipeline.collide(state_0, contacts)

            solver.step(state_0, state_1, control, contacts, sim_dt / substeps)
            state_0, state_1 = state_1, state_0

    # Get final positions
    final_body_q = state_0.body_q.numpy()

    # Test that cubes are resting on the ground (not fallen through)
    # Each cube should be at approximately z = cube_size/2 (half the cube size)
    for i in range(num_envs):
        initial_z = initial_body_q[i, 2]
        final_z = final_body_q[i, 2]

        # The cube should have settled down from z=cube_size to approximately z=cube_size/2
        test.assertGreater(
            final_z,
            cube_size * 0.3,  # Should be well above ground (at least 30% of cube size)
            f"Cube {i} fell through the ground (z={final_z:.6f}, expected > {cube_size * 0.3:.6f})",
        )

        test.assertLess(
            final_z,
            initial_z + 0.1,  # Should not have jumped up significantly
            f"Cube {i} jumped up unexpectedly (z={final_z:.6f}, initial={initial_z:.6f})",
        )

        # Check that the cube is approximately at rest (small velocity)
        final_vel_z = state_0.body_qd.numpy()[i, 2]
        test.assertLess(
            abs(final_vel_z),
            0.01,
            f"Cube {i} has too much vertical velocity ({final_vel_z:.6f}), not at rest",
        )


@requires(*MUJOCO_MODULES)
def test_mujoco_convex_on_convex(test, device, use_mujoco_cpu):
    """Drop a convex mesh onto another using MuJoCo's native detector."""
    builder = newton.ModelBuilder()
    builder.default_shape_cfg.ke = 1.0e5
    builder.default_shape_cfg.kd = 1.0e3
    builder.default_shape_cfg.kf = 1.0e3
    builder.default_shape_cfg.mu = 0.5

    # Create a small cube convex mesh (half extents = 0.2)
    cube_half = 0.2
    cube_mesh = newton.Mesh.create_box(
        cube_half,
        cube_half,
        cube_half,
        duplicate_vertices=False,
        compute_normals=False,
        compute_uvs=False,
        compute_inertia=False,
    )

    # Static ground plane
    builder.add_shape_plane(
        body=-1,
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()),
        width=10.0,
        length=10.0,
    )

    # Dynamic convex cube, start slightly above ground
    top_body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.5), wp.quat_identity()))
    builder.add_shape_convex_hull(
        body=top_body,
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()),
        mesh=cube_mesh,
        scale=(1.0, 1.0, 1.0),
    )

    # Finalize and simulate
    model = builder.finalize(device=device)
    state_0 = model.state()
    state_1 = model.state()
    control = model.control()

    # Initialize kinematics
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)

    solver = newton.solvers.SolverMuJoCo(
        model, use_mujoco_cpu=use_mujoco_cpu, use_mujoco_contacts=True, njmax=None if use_mujoco_cpu else 150
    )
    sim_dt = 1.0 / 60.0
    steps = 120  # 2 seconds to settle
    for _ in range(steps):
        state_0.clear_forces()
        solver.step(state_0, state_1, control, None, sim_dt)
        state_0, state_1 = state_1, state_0

    # Fetch final Z position of the dynamic cube's body
    final_pos = state_0.body_q.numpy()[top_body, :3]
    final_z = float(final_pos[2])

    # Expected center height when resting on ground: cube_half (0.2)
    expected_center_z = cube_half

    # Check that cube settled near ground (within reasonable tolerance)
    test.assertGreater(final_z, expected_center_z - 0.05)
    test.assertLess(final_z, expected_center_z + 0.15)

    # Check that cube is not falling through or bouncing wildly
    final_vel_z = float(state_0.body_qd.numpy()[top_body, 2])
    test.assertLess(abs(final_vel_z), 0.5)


def _make_penalty_friction_model(device, *, requires_grad=False):
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    builder.default_shape_cfg.ke = 1.0e5
    builder.default_shape_cfg.kd = 1.0e3
    builder.default_shape_cfg.kf = 1.0e3
    builder.default_shape_cfg.mu = 0.5
    builder.add_ground_plane()
    body = builder.add_body(xform=wp.transform((2.0, 3.0, 0.099), wp.quat_identity()))
    builder.add_shape_sphere(body, radius=0.1)
    return builder.finalize(device=device, requires_grad=requires_grad)


def test_penalty_friction_force_and_gradient(test, device, deterministic):
    """Bound rigid friction by Coulomb and differentiate the viscous response at rest.

    ``deterministic`` selects the per-body contact gather instead of atomics.
    """
    model = _make_penalty_friction_model(device, requires_grad=True)
    state = model.state()
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    pipeline.collide(state, contacts)
    test.assertEqual(int(contacts.rigid_contact_count.numpy()[0]), 1)
    seed = wp.array([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=wp.spatial_vector, device=device)
    direction = np.array([0.6, 0.8])
    dt = 1.0e-3

    # Reuse one contact for both branches, damping, and disabled friction.
    cases = [(speed, 0.5, 1000.0, 0.0) for speed in (0.0, 1.0e-8, 0.01, 0.049, 0.051, 0.5, 5.0)]
    cases += [(0.5, 0.5, 1000.0, -0.1), (0.5, 0.0, 1000.0, 0.0), (0.0, 0.0, 1000.0, 0.0)]
    cases += [(0.5, 0.5, 0.0, 0.0), (0.0, 0.5, 0.0, 0.0)]
    for speed, mu, kf, normal_speed in cases:
        with test.subTest(speed=speed, mu=mu, kf=kf, normal_speed=normal_speed):
            model.shape_material_mu.fill_(mu)
            model.shape_material_kf.fill_(kf)
            velocity = np.zeros((1, 6), dtype=np.float32)
            velocity[0, :2] = speed * direction
            velocity[0, 2] = normal_speed
            state.body_qd.assign(velocity)
            state.clear_forces()
            with wp.Tape() as tape:
                eval_body_contact_forces(model, state, contacts, dt, deterministic=deterministic)
            force = state.body_f.numpy()[0].copy()
            limit = mu * force[2]
            test.assertGreater(force[2], 0.0)
            np.testing.assert_allclose(force[:2], -direction * min(kf * speed, limit), atol=2.0e-5, rtol=2.0e-5)
            test.assertLessEqual(np.linalg.norm(force[:2]), limit + 2.0e-5)

            tape.backward(grads={state.body_f: seed})
            gradient = state.body_qd.grad.numpy()[0, :2].copy()
            if mu == 0.0 or kf == 0.0:
                expected_gradient = np.zeros(2)
            elif kf * speed < limit:
                expected_gradient = np.array([-kf, 0.0])
            else:
                expected_gradient = -limit / speed * (np.array([1.0, 0.0]) - direction[0] * direction)
            np.testing.assert_allclose(gradient, expected_gradient, atol=2.0e-3, rtol=2.0e-5)
            tape.zero()

            # Numerical checks at rest and in each friction regime complement the
            # analytical checks above without repeating them for every edge case.
            if (mu, kf, normal_speed) != (0.5, 1000.0, 0.0) or speed not in (0.0, 0.01, 0.5):
                continue

            # Compare the full contact kernel's derivative to perturbed velocities.
            finite_difference = np.zeros(2)
            epsilon = 1.0e-4
            for axis in range(2):
                forces = []
                for sign in (-1.0, 1.0):
                    perturbed = velocity.copy()
                    perturbed[0, axis] += sign * epsilon
                    state.body_qd.assign(perturbed)
                    state.clear_forces()
                    eval_body_contact_forces(model, state, contacts, dt, deterministic=deterministic)
                    forces.append(float(state.body_f.numpy()[0, 0]))
                finite_difference[axis] = (forces[1] - forces[0]) / (2.0 * epsilon)
            np.testing.assert_allclose(gradient, finite_difference, atol=0.1, rtol=3.0e-3)


def test_penalty_friction_solver_step(test, device):
    """Apply Coulomb-limited friction through both penalty solvers."""
    model = _make_penalty_friction_model(device)
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    state_in, state_out = model.state(), model.state()
    velocity = np.array([0.3, 0.4, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    state_in.joint_qd.assign(velocity)
    newton.eval_fk(model, state_in.joint_q, state_in.joint_qd, state_in)
    pipeline.collide(state_in, contacts)
    test.assertEqual(int(contacts.rigid_contact_count.numpy()[0]), 1)
    dt = 1.0e-4
    for solver_type in (newton.solvers.SolverSemiImplicit, newton.solvers.SolverFeatherstone):
        with test.subTest(solver=solver_type.__name__):
            solver = solver_type(model)
            state_in.clear_forces()
            solver.step(state_in, state_out, None, contacts, dt)
            delta_v = state_out.body_qd.numpy()[0, :3] - velocity[:3]
            test.assertGreater(delta_v[2], 0.0)
            np.testing.assert_allclose(delta_v[:2], -0.5 * delta_v[2] * np.array([0.6, 0.8]), atol=2.0e-6)


def test_penalty_bounce_gradient(test, device):
    """Differentiate one bounce of a body, a particle and a pair of particles, and compare with the closed form.

    The damper of a contact acts from touchdown until the bodies stop approaching. The gradient
    is right only if the step changes continuously with the time of touchdown.
    """
    ke, kd, radius, height, speed, duration, steps = 2.5e3, 100.0, 0.1, 0.05, 1.0, 0.3, 144

    def expected(mass):
        """Return the final distance from the plane and its derivative by the initial normal velocity."""
        decay = 0.5 * kd / mass
        frequency = np.sqrt(ke / mass)
        stop_time = np.arccos(decay / frequency) / np.sqrt(frequency**2 - decay**2)
        contact_time = stop_time + 0.5 * np.pi / frequency
        restitution = np.exp(-decay * stop_time)
        distance = restitution * (speed * (duration - contact_time) - height)
        return distance, -restitution * (duration - contact_time)

    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    cfg = newton.ModelBuilder.ShapeConfig(density=0.0, ke=ke, kd=kd, kf=0.0, mu=0.0)
    builder.add_ground_plane(cfg=cfg)
    mass = 3.0
    ball = builder.add_body(xform=wp.transform((0.0, 0.0, radius + height), wp.quat_identity()), mass=mass)
    builder.add_shape_sphere(ball, radius=radius, cfg=cfg)
    builder.body_inertia[ball] = wp.mat33(np.eye(3))
    builder.joint_qd[2] = -speed
    builder.add_particle((1.0, 0.0, radius + height), (0.0, 0.0, -speed), mass, radius=radius)
    # Two particles that approach each other move like one with their reduced mass
    for side in (-1.0, 1.0):
        x = 2.0 + side * (radius + 0.5 * height)
        builder.add_particle((x, 0.0, 1.0), (-0.5 * side * speed, 0.0, 0.0), 2.0 * mass, radius=radius)
    model = builder.finalize(device=device, requires_grad=True)
    model.soft_contact_ke, model.soft_contact_kd, model.soft_contact_kf, model.soft_contact_mu = ke, kd, 0.0, 0.0
    model.particle_ke, model.particle_kd, model.particle_kf, model.particle_mu = ke, kd, 0.0, 0.0
    distance, gradient = expected(mass)
    joint_q_grad = wp.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=float, device=device)
    body_q_grad = wp.array([[0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]], dtype=wp.transform, device=device)
    particle_q_grad = wp.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=wp.vec3, device=device)

    for solver_type in (newton.solvers.SolverSemiImplicit, newton.solvers.SolverFeatherstone):
        with test.subTest(solver=solver_type.__name__):
            solver = solver_type(model)
            pipeline = newton.CollisionPipeline(model)
            states = [model.state() for _ in range(steps + 1)]
            newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
            with wp.Tape() as tape:
                for state_in, state_out in itertools.pairwise(states):
                    contacts = pipeline.contacts()
                    pipeline.collide(state_in, contacts)
                    solver.step(state_in, state_out, None, contacts, duration / steps)
            particle_q = states[-1].particle_q.numpy()
            distances = [
                states[-1].body_q.numpy()[0, 2],
                particle_q[0, 2],
                particle_q[2, 0] - particle_q[1, 0] - radius,
            ]
            # SolverFeatherstone does not build the grid that finds pairs of particles
            count = 3 if solver_type is newton.solvers.SolverSemiImplicit else 2
            np.testing.assert_allclose(distances[:count], radius + distance, atol=0.03 * distance)

            if solver_type is newton.solvers.SolverFeatherstone:
                seeds = {states[-1].joint_q: joint_q_grad, states[-1].particle_q: particle_q_grad}
            else:
                seeds = {states[-1].body_q: body_q_grad, states[-1].particle_q: particle_q_grad}
            tape.backward(grads=seeds)
            body_grad = states[0].joint_qd.grad.numpy()[2] + states[0].body_qd.grad.numpy()[0, 2]
            particle_grad = states[0].particle_qd.grad.numpy()
            # The relative velocity splits evenly between the two particles
            pair_grad = 0.5 * (particle_grad[2, 0] - particle_grad[1, 0])
            np.testing.assert_allclose([body_grad, particle_grad[0, 2], pair_grad][:count], gradient, rtol=0.1)


def test_penalty_damper_of_recovery_contact(test, device):
    """A recovery contact of a thin mesh bounds the elastic force but keeps the full damper at any speed.

    The damper of an ordinary contact sees at most the speed that covers the 1 mm penetration in one step.
    """
    model = _make_penalty_friction_model(device)
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    state = model.state()
    pipeline.collide(state, contacts)
    row = MeshRecoveryContact()
    row.relative_translation = wp.vec3(*state.body_q.numpy()[0, :3])
    row.thickness, row.initial_depth = 1.0e-3, 1.0e-3
    row.rotation0 = row.rotation1 = wp.quat_identity()
    recovery, other_pair = (allocate_mesh_recovery(1, device) for _ in range(2))
    for data, key in ((recovery, 1), (other_pair, 2)):  # the ground plane is shape 0 and the sphere shape 1
        data.keys.fill_(key)
        data.active_slots.fill_(1)
        data.generation.assign(contacts.contact_generation)
        data.contacts.fill_(row)

    forces = []
    for data, speed in itertools.product((None, other_pair, recovery), (0.0, 0.1, 2.0)):
        contacts._mesh_recovery_contacts = data
        state.body_qd.fill_(wp.spatial_vector(0.0, 0.0, -speed, 0.0, 0.0, 0.0))
        state.clear_forces()
        eval_body_contact_forces(model, state, contacts, 1.0e-3)
        forces.append(state.body_f.numpy()[0, 2])
    ordinary, unrelated, recovered = np.reshape(forces, (3, 3))
    np.testing.assert_array_equal(unrelated, ordinary)
    test.assertLess(recovered[0], 0.5 * ordinary[0])
    np.testing.assert_allclose(ordinary[1:] - ordinary[0], [100.0, 1000.0], rtol=1.0e-3)
    np.testing.assert_allclose(recovered[1:] - recovered[0], [100.0, 2000.0], rtol=1.0e-3)


def test_penalty_damper_of_adhesive_contact(test, device):
    """In the gap that adhesion bridges, particles are damped from the edge of the gap and rigid bodies not at all.

    Well inside the gap, the damper of a particle sees the full velocity. In the first step after the edge, it sees
    only the motion since the particle crossed the edge.
    """
    kd, radius, gap, speed, dt = 100.0, 0.1, 5.0e-3, 1.0, 1.0e-3
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    cfg = newton.ModelBuilder.ShapeConfig(density=0.0, ke=2.5e3, kd=kd, kf=0.0, mu=0.0, ka=2.0 * gap, gap=2.0 * gap)
    builder.add_ground_plane(cfg=cfg)
    ball = builder.add_body(
        xform=wp.transform((0.0, 0.0, radius + gap), wp.quat_identity()), mass=1.0, inertia=wp.mat33(np.eye(3))
    )
    builder.add_shape_sphere(ball, radius=radius, cfg=cfg)
    # One particle above the plane, then one above another particle
    for x, z in ((1.0, radius + gap), (2.0, 1.0), (2.0, 1.0 + 2.0 * radius + gap)):
        builder.add_particle((x, 0.0, z), (0.0, 0.0, 0.0), 1.0, radius=radius)
    model = builder.finalize(device=device)
    model.soft_contact_kd = model.particle_kd = kd
    model.soft_contact_mu = model.particle_mu = 0.0
    model.particle_adhesion = model.particle_cohesion = 2.0 * gap
    solver = newton.solvers.SolverSemiImplicit(model)
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    state_in, state_out = model.state(), model.state()

    for depth, damped_speed in ((gap, speed), (0.5 * speed * dt, 0.5 * speed)):
        height = radius + 2.0 * gap - depth  # the edge of the adhesion gap is at 2 * gap
        state_in.body_q.assign([wp.transform((0.0, 0.0, height), wp.quat_identity())])
        state_in.particle_q.assign([(1.0, 0.0, height), (2.0, 0.0, 1.0), (2.0, 0.0, 1.0 + radius + height)])
        kicks = []
        for initial in (0.0, -speed):
            state_in.body_qd.fill_(wp.spatial_vector(0.0, 0.0, initial, 0.0, 0.0, 0.0))
            state_in.particle_qd.assign([(0.0, 0.0, initial), (0.0, 0.0, 0.0), (0.0, 0.0, initial)])
            pipeline.collide(state_in, contacts)
            solver.step(state_in, state_out, None, contacts, dt)
            final = [state_out.body_qd.numpy()[0, 2], *state_out.particle_qd.numpy()[[0, 2], 2]]
            kicks.append(np.subtract(final, initial))
        test.assertLess(max(kicks[0]), 0.0)  # adhesion pulls all three down
        damped = kd * damped_speed * dt
        np.testing.assert_allclose(kicks[1] - kicks[0], [0.0, damped, damped], atol=2.0e-3 * damped)


def test_box_drop(test, device, solver_fn):
    """Test that dropping boxes are properly constrained by contacts.
    Verifies velocity never exceeds what's possible from the system's potential energy.
    """
    builder = newton.ModelBuilder()
    builder.add_ground_plane()

    box_size = 0.5
    body_1 = builder.add_body(xform=wp.transform(p=wp.vec3(0, 0, box_size * 1.2), q=wp.quat_identity()))
    builder.add_shape_box(body=body_1, hx=box_size, hy=box_size, hz=box_size)

    body_2 = builder.add_body(
        xform=wp.transform(p=wp.vec3(0, 0, box_size * 4.2), q=wp.quat_from_axis_angle(wp.vec3(1, 0, 0), 0.5))
    )
    builder.add_shape_box(body=body_2, hx=box_size, hy=box_size, hz=box_size)

    model = builder.finalize(device=device)
    solver = solver_fn(model)

    state_0 = model.state()
    state_1 = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)

    # Max velocity: box 2 dropping to ground (z=4.2*box_size to z=box_size)
    g = 9.81
    max_drop = box_size * 3.2
    v_max = np.sqrt(2 * g * max_drop)

    substeps = 8
    sim_dt = 1.0 / 60.0
    max_frames = 60
    max_observed_vel = 0.0

    generate_contacts = not (isinstance(solver, newton.solvers.SolverMuJoCo) and solver.use_mujoco_cpu)
    collision_pipeline = newton.CollisionPipeline(model) if generate_contacts else None
    contacts = collision_pipeline.contacts() if collision_pipeline is not None else None

    for _ in range(max_frames):
        for _ in range(substeps):
            state_0.clear_forces()
            if generate_contacts:
                collision_pipeline.collide(state_0, contacts)
            solver.step(state_0, state_1, None, contacts, sim_dt / substeps)
            state_0, state_1 = state_1, state_0

        vel_z = np.abs(state_0.body_qd.numpy()[:, 2])
        max_observed_vel = max(max_observed_vel, vel_z.max())

    test.assertLess(
        max_observed_vel,
        v_max,
        f"Box velocity {max_observed_vel:.3f} exceeded expected max {v_max:.3f} from free fall",
    )

    # Check boxes end up near origin and at rest
    final_q = state_0.body_q.numpy()
    final_qd = state_0.body_qd.numpy()

    for i in range(model.body_count):
        # Position: close to origin in x/y, above ground in z
        test.assertLess(abs(final_q[i, 0]), 1.0, f"Body {i} drifted too far in x")
        test.assertLess(abs(final_q[i, 1]), 1.0, f"Body {i} drifted too far in y")
        test.assertGreater(final_q[i, 2], box_size * 0.5, f"Body {i} fell through ground")

        # Velocity: approximately at rest
        vel_magnitude = np.linalg.norm(final_qd[i, :3])
        test.assertLess(vel_magnitude, 1.0, f"Body {i} not at rest (v={vel_magnitude:.3f})")


def test_shape_friction_modes(test, device, solver_fn, supports_torsion):
    """Apply only the friction components that each contact's friction mode enables.

    Spheres slide and spin on a frictionless ground: the frictionless sphere keeps
    its motion, the sliding sphere starts rolling without losing its spin, and where
    the solver supports the angular modes, only the torsional spheres stop spinning
    and only the rolling spheres stop rolling, whatever coefficients the ground stores.
    A rolling sphere on a torsional box does both.
    """
    builder = newton.ModelBuilder()
    newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
    mode = newton.ShapeFrictionMode
    ground_cfg = newton.ModelBuilder.ShapeConfig(friction_mode=mode.NONE, mu_torsional=0.05, mu_rolling=0.05)
    builder.add_ground_plane(cfg=ground_cfg)
    sphere_modes = (
        mode.NONE,
        mode.SLIDING,
        mode.SLIDING_TORSIONAL,
        mode.SLIDING_ROLLING,
        mode.SLIDING_TORSIONAL_ROLLING,
    )
    for i, sphere_mode in enumerate(sphere_modes):
        body = builder.add_body(xform=wp.transform((0.5 * i, 0.0, 0.0995), wp.quat_identity()))
        cfg = newton.ModelBuilder.ShapeConfig(friction_mode=sphere_mode, mu=0.5, mu_torsional=0.05, mu_rolling=0.05)
        builder.add_shape_sphere(body, radius=0.1, cfg=cfg)
    x = 0.5 * len(sphere_modes)
    cfg.friction_mode = mode.SLIDING_TORSIONAL
    builder.add_shape_box(-1, xform=wp.transform((x, 0.0, 0.05), wp.quat_identity()), hx=0.2, hy=0.2, hz=0.05, cfg=cfg)
    cfg.friction_mode = mode.SLIDING_ROLLING
    body = builder.add_body(xform=wp.transform((x, 0.0, 0.1995), wp.quat_identity()))
    builder.add_shape_sphere(body, radius=0.1, cfg=cfg)
    builder.color()
    model = builder.finalize(device=device)
    if supports_torsion:
        solver = solver_fn(model)
    else:
        with test.assertWarns(newton.NewtonWarning):
            solver = solver_fn(model)

    state_0, state_1 = model.state(), model.state()
    joint_qd = state_0.joint_qd.numpy().reshape(model.body_count, 6)
    joint_qd[:, 0] = 0.5
    joint_qd[:, 5] = 10.0
    state_0.joint_qd.assign(joint_qd.reshape(-1))
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)

    native_contacts = isinstance(solver, newton.solvers.SolverMuJoCo) and (
        solver.use_mujoco_cpu or solver.mjw_model.opt.run_collision_detection
    )
    collision_pipeline = None if native_contacts else newton.CollisionPipeline(model)
    contacts = None if native_contacts else collision_pipeline.contacts()
    simulate(solver, model, state_0, state_1, None, collision_pipeline, contacts, 0.2, 100)

    frictionless, sliding, torsional, rolling, torsional_rolling, union = state_0.body_qd.numpy()
    test.assertAlmostEqual(frictionless[0], 0.5, delta=0.02)
    test.assertAlmostEqual(frictionless[5], 10.0, delta=0.2)
    test.assertLess(sliding[0], 0.45)
    test.assertAlmostEqual(sliding[5], 10.0, delta=0.5)
    if supports_torsion:
        for sphere in (torsional, torsional_rolling, union):
            test.assertLess(abs(sphere[5]), 5.0)
        for sphere in (rolling, torsional_rolling, union):
            test.assertLess(sphere[0], 0.7 * torsional[0])
        if not native_contacts:
            # MuJoCo resolves its own contacts with the ground's torsional coefficient.
            test.assertAlmostEqual(rolling[5], 10.0, delta=0.5)
    else:
        for sphere in (torsional, rolling, torsional_rolling, union):
            test.assertAlmostEqual(sphere[5], 10.0, delta=0.5)
            test.assertAlmostEqual(sphere[0], torsional[0], delta=0.02)


def test_particle_friction_modes(test, device, solver_fn):
    """Keep particles sliding on a frictionless shape and slow them on a frictional one."""
    builder = newton.ModelBuilder()
    mode = newton.ShapeFrictionMode
    for i, ground_mode in enumerate((mode.NONE, mode.SLIDING)):
        cfg = newton.ModelBuilder.ShapeConfig(friction_mode=ground_mode)
        builder.add_shape_box(
            -1, xform=wp.transform((0.0, 2.0 * i, -0.1), wp.quat_identity()), hx=1.0, hy=0.5, hz=0.1, cfg=cfg
        )
        builder.add_particle((0.0, 2.0 * i, 0.0499), (0.5, 0.0, 0.0), mass=0.01, radius=0.05)
    builder.color()
    model = builder.finalize(device=device)
    solver = solver_fn(model)

    state_0, state_1 = model.state(), model.state()
    collision_pipeline = newton.CollisionPipeline(model)
    contacts = collision_pipeline.contacts()
    simulate(solver, model, state_0, state_1, None, collision_pipeline, contacts, 0.2, 100)

    frictionless, sliding = state_0.particle_qd.numpy()
    test.assertAlmostEqual(frictionless[0], 0.5, delta=0.02)
    test.assertLess(sliding[0], 0.4)


devices = get_test_devices()
cuda_devices = get_selected_cuda_test_devices()

solvers = {
    "featherstone": newton.solvers.SolverFeatherstone,
    "mujoco_cpu": requires(*MUJOCO_MODULES)(lambda model: newton.solvers.SolverMuJoCo(model, use_mujoco_cpu=True)),
    "mujoco_warp": requires(*MUJOCO_MODULES)(
        lambda model: newton.solvers.SolverMuJoCo(model, use_mujoco_contacts=False, njmax=150)
    ),
    "xpbd": lambda model: newton.solvers.SolverXPBD(model, iterations=2),
    "semi_implicit": newton.solvers.SolverSemiImplicit,
    "kamino": newton.solvers.SolverKamino,
    "steel": newton.solvers.SolverSteel,
}


@wp.kernel
def _write_translated_contacts(writer: ContactWriterData, admission: wp.array[int], reserve: bool, speculative: bool):
    """Write contacts on either side of the fixed gap at each translation."""
    i = wp.tid()
    contact = ContactData()
    contact.shape_a = 2 * i
    contact.shape_b = 2 * i + 1
    contact.contact_point_center = wp.transform_get_translation(writer.body_q[2 * i]) + wp.vec3(0.03125, 0.015625, 0.0)
    contact.contact_normal_a_to_b = wp.vec3(2.0, 1.0, 2.0) / 3.0
    contact.contact_distance = wp.where(i % 2 == 0, 0.0027499, 0.0027501)
    contact.radius_eff_a = 0.012
    contact.radius_eff_b = 0.017
    contact.margin_a = 0.0005
    contact.margin_b = 0.00025
    contact.gap_sum = 0.002
    admission[i] = int(contact_passes_gap_check(contact))
    index = wp.where(reserve, i, -1)
    if speculative:
        write_contact_speculative(contact, writer, index)
    else:
        write_contact(contact, writer, index)


class TestRigidContact(unittest.TestCase):
    def test_translated_contact_writer(self):
        """Preserve local anchors and gap decisions under a common translation."""
        device = "cpu"
        q = wp.quat_from_axis_angle(wp.normalize(wp.vec3(1.0, 2.0, 3.0)), 0.7)
        poses = [
            wp.transform(wp.vec3(origin + offset, origin, 0.25), q)
            for origin in (0.0, 32.0, 64.0)
            for _ in range(2)
            for offset in (0.0, 0.0625)
        ]
        contacts = newton.Contacts(6, 0, device=device)
        writer = ContactWriterData()
        writer.contact_max = contacts.rigid_contact_max
        writer.body_q = wp.array(poses, dtype=wp.transform, device=device)
        writer.shape_body = wp.array(np.arange(len(poses)), dtype=int, device=device)
        writer.shape_gap = wp.full(len(poses), 0.001, dtype=float, device=device)
        writer.contact_count = contacts.rigid_contact_count
        for field in (
            "shape0",
            "shape1",
            "point0",
            "point1",
            "offset0",
            "offset1",
            "normal",
            "margin0",
            "margin1",
            "tids",
        ):
            setattr(writer, f"out_{field}", getattr(contacts, f"rigid_contact_{field}"))
        writer.shape_transform = writer.body_q
        writer.shape_linear_velocity = wp.zeros(len(poses), dtype=wp.vec3, device=device)
        writer.shape_angular_velocity = writer.shape_linear_velocity
        admission = wp.empty(6, dtype=int, device=device)
        for speculative in (False, True):
            with self.subTest(speculative=speculative, reserve=True):
                wp.launch(_write_translated_contacts, 6, [writer, admission, True, speculative], device=device)
                for points in (contacts.rigid_contact_point0, contacts.rigid_contact_point1):
                    local = points.numpy().reshape(3, 2, 3)
                    np.testing.assert_allclose(local, np.broadcast_to(local[:1], local.shape), rtol=0, atol=1e-7)
            with self.subTest(speculative=speculative, reserve=False):
                writer.contact_count.zero_()
                wp.launch(_write_translated_contacts, 6, [writer, admission, False, speculative], device=device)
                count = int(writer.contact_count.numpy()[0])
                self.assertEqual(sorted(writer.out_shape0.numpy()[:count].tolist()), [0, 4, 8])
                np.testing.assert_array_equal(admission.numpy(), [1, 0, 1, 0, 1, 0])

        with self.subTest(speculative=True, closing_motion=True):
            # Let closing motion reach the candidates just outside the fixed gap.
            writer.shape_linear_velocity = wp.array(
                [wp.vec3(0.4, 0.0, 0.0), wp.vec3(0.0)] * (len(poses) // 2), dtype=wp.vec3, device=device
            )
            writer.collision_update_dt = 0.01
            writer.max_speculative_extension = 0.002001
            writer.contact_count.zero_()
            wp.launch(_write_translated_contacts, 6, [writer, admission, False, True], device=device)
            count = int(writer.contact_count.numpy()[0])
            shape0 = writer.out_shape0.numpy()[:count]
            order = np.argsort(shape0)
            np.testing.assert_array_equal(shape0[order], np.arange(0, len(poses), 2))
            for points in (contacts.rigid_contact_point0, contacts.rigid_contact_point1):
                local = points.numpy()[order].reshape(3, 2, 3)
                np.testing.assert_allclose(local, np.broadcast_to(local[:1], local.shape), rtol=0, atol=1e-7)


for deterministic in (False, True):
    add_function_test(
        TestRigidContact,
        f"test_penalty_friction_force_and_gradient{'_deterministic' if deterministic else ''}",
        test_penalty_friction_force_and_gradient,
        devices=devices,
        deterministic=deterministic,
    )
add_function_test(
    TestRigidContact, "test_penalty_friction_solver_step", test_penalty_friction_solver_step, devices=devices
)
add_function_test(TestRigidContact, "test_penalty_bounce_gradient", test_penalty_bounce_gradient, devices=devices)
add_function_test(
    TestRigidContact,
    "test_penalty_damper_of_recovery_contact",
    test_penalty_damper_of_recovery_contact,
    devices=devices,
)
add_function_test(
    TestRigidContact,
    "test_penalty_damper_of_adhesive_contact",
    test_penalty_damper_of_adhesive_contact,
    devices=devices,
)


for device in devices:
    for solver_name, solver_fn in solvers.items():
        if device.is_cpu and solver_name == "mujoco_warp":
            continue
        if device.is_cuda and solver_name == "mujoco_cpu":
            continue
        add_function_test(
            TestRigidContact,
            f"test_shapes_on_plane_{solver_name}",
            test_shapes_on_plane,
            devices=[device],
            solver_fn=solver_fn,
        )

# Add test for ramp scene stability with XPBD solver
add_function_test(
    TestRigidContact,
    "test_shape_collisions_gjk_mpr_multicontact",
    test_shape_collisions_gjk_mpr_multicontact,
    devices=devices,
)

# Add test for mesh box on ground with collision pipeline
add_function_test(
    TestRigidContact,
    "test_mesh_box_on_ground",
    test_mesh_box_on_ground,
    devices=devices,
)


# Add test for MuJoCo Warp with Newton contacts (only for CUDA devices)
add_function_test(
    TestRigidContact,
    "test_mujoco_warp_newton_contacts",
    test_mujoco_warp_newton_contacts,
    devices=cuda_devices,
)

# Register box drop tests for MuJoCo and XPBD solvers
for device in devices:
    for solver_name, solver_fn in solvers.items():
        if solver_name not in ("mujoco_cpu", "mujoco_warp", "xpbd", "steel"):
            continue
        if device.is_cpu and solver_name == "mujoco_warp":
            continue
        if device.is_cuda and solver_name == "mujoco_cpu":
            continue
        add_function_test(
            TestRigidContact,
            f"test_box_drop_{solver_name}",
            test_box_drop,
            devices=[device],
            solver_fn=solver_fn,
        )


# Register friction mode tests; the listed solvers apply torsional friction.
for device in devices:
    friction_mode_solvers = {
        **solvers,
        "kamino_lox": lambda model: newton.solvers.SolverKamino(
            model, newton.solvers.SolverKamino.Config(dynamics_solver="lox")
        ),
        "vbd": newton.solvers.SolverVBD,
    }
    for solver_name, solver_fn in friction_mode_solvers.items():
        if device.is_cpu and solver_name == "mujoco_warp":
            continue
        if device.is_cuda and solver_name == "mujoco_cpu":
            continue
        add_function_test(
            TestRigidContact,
            f"test_shape_friction_modes_{solver_name}",
            test_shape_friction_modes,
            devices=[device],
            solver_fn=solver_fn,
            # Steel applies them through its free-body rows, which need CUDA.
            supports_torsion=solver_name in ("mujoco_cpu", "mujoco_warp", "xpbd", "kamino_lox", "vbd")
            or (solver_name == "steel" and device.is_cuda),
        )


particle_solvers = {
    "xpbd": newton.solvers.SolverXPBD,
    "semi_implicit": newton.solvers.SolverSemiImplicit,
    "vbd": newton.solvers.SolverVBD,
}
for solver_name, solver_fn in particle_solvers.items():
    add_function_test(
        TestRigidContact,
        f"test_particle_friction_modes_{solver_name}",
        test_particle_friction_modes,
        devices=devices,
        solver_fn=solver_fn,
    )


# Register MuJoCo convex<>convex tests for appropriate backends
for device in devices:
    for solver_name, use_mujoco_cpu in (("mujoco_cpu", True), ("mujoco_warp", False)):
        if device.is_cpu != use_mujoco_cpu:
            continue
        add_function_test(
            TestRigidContact,
            f"test_mujoco_convex_on_convex_{solver_name}",
            test_mujoco_convex_on_convex,
            devices=[device],
            use_mujoco_cpu=use_mujoco_cpu,
        )

if __name__ == "__main__":
    unittest.main(verbosity=2, failfast=True)
