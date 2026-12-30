# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import array
import itertools
import os
import unittest

import numpy as np
import warp as wp
import warp.examples

from newton import ModelBuilder, Rod, solvers
from newton._src.sim.graph_coloring import (
    ColoringAlgorithm,
    color_graph,
    construct_trimesh_graph_edges,
    convert_to_color_groups,
    validate_graph_coloring,
)
from newton.tests.unittest_utils import add_function_test, assert_np_equal, get_test_devices, requires


def create_lattice_grid(N):
    size = 10
    position = (0, 0)

    X = np.linspace(-0.5 * size + position[0], 0.5 * size + position[0], N)
    Y = np.linspace(-0.5 * size + position[1], 0.5 * size + position[1], N)

    X, Y = np.meshgrid(X, Y)

    Z = []
    for _i in range(N):
        Z.append(np.linspace(0, size, N))

    Z = np.array(Z)

    vs = []
    for i, j in itertools.product(range(N), range(N)):
        vs.append(wp.vec3((X[i, j], Y[i, j], Z[i, j])))

    fs = []
    for i, j in itertools.product(range(0, N - 1), range(0, N - 1)):
        vId = j + i * N

        if (j + i) % 2:
            fs.extend(
                [
                    vId,
                    vId + N + 1,
                    vId + 1,
                ]
            )
            fs.extend(
                [
                    vId,
                    vId + N,
                    vId + N + 1,
                ]
            )
        else:
            fs.extend(
                [
                    vId,
                    vId + N,
                    vId + 1,
                ]
            )
            fs.extend(
                [
                    vId + N,
                    vId + N + 1,
                    vId + 1,
                ]
            )

    return vs, fs


def color_lattice_grid(num_x, num_y):
    colors = []
    for _ in range(4):
        colors.append([])

    for xi in range(num_x + 1):
        for yi in range(num_y + 1):
            node_dx = yi * (num_x + 1) + xi

            a = 1 if xi % 2 else 0
            b = 1 if yi % 2 else 0

            c = b * 2 + a

            colors[c].append(node_dx)

    color_groups = [np.array(group) for group in colors]

    return color_groups


def test_color_graph_returns_valid_color_groups(test, device):
    """Newton graph coloring should return valid color groups for a simple graph."""
    with wp.ScopedDevice(device):
        graph_edges = wp.array([[0, 1], [1, 2], [2, 3]], dtype=wp.int32, device="cpu")

        color_groups = color_graph(4, graph_edges, balance_colors=True, algorithm=ColoringAlgorithm.MCS)

        test.assertIsInstance(color_groups, list)
        test.assertGreater(len(color_groups), 0)

        node_colors = np.full(4, -1, dtype=np.int32)
        for color, group in enumerate(color_groups):
            group_np = group.numpy() if isinstance(group, wp.array) else group
            node_colors[group_np] = color

        test.assertTrue(np.all(node_colors >= 0))
        for edge in graph_edges.numpy():
            test.assertNotEqual(node_colors[edge[0]], node_colors[edge[1]])


@requires("pxr.Usd")
def test_coloring_trimesh(test, device):
    from pxr import Usd, UsdGeom

    with wp.ScopedDevice(device):
        usd_stage = Usd.Stage.Open(os.path.join(warp.examples.get_asset_directory(), "bunny.usd"))
        usd_geom = UsdGeom.Mesh(usd_stage.GetPrimAtPath("/root/bunny"))

        vertices = np.array(usd_geom.GetPointsAttr().Get())
        faces = np.array(usd_geom.GetFaceVertexIndicesAttr().Get())

        builder = ModelBuilder()

        builder.add_cloth_mesh(
            pos=wp.vec3(0.0, 0.0, 0.0),
            rot=wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), 0.0),
            scale=1.0,
            vertices=[wp.vec3(p) for p in vertices],
            indices=faces.flatten(),
            vel=wp.vec3(0.0, 0.0, 0.0),
            density=0.02,
        )

        model = builder.finalize()

        particle_colors = wp.empty(shape=(model.particle_count), dtype=wp.int32, device="cpu")

        edge_indices_cpu = wp.array(model.edge_indices.numpy()[:, 2:], dtype=wp.int32, device="cpu")

        # coloring without bending
        num_colors_greedy = wp.utils.graph_coloring_assign(
            edge_indices_cpu,
            particle_colors,
            wp.utils.GraphColoringAlgorithm.GREEDY,
        )
        wp.launch(
            kernel=validate_graph_coloring,
            inputs=[edge_indices_cpu, particle_colors],
            dim=edge_indices_cpu.shape[0],
            device="cpu",
        )

        num_colors_mcs = wp.utils.graph_coloring_assign(
            edge_indices_cpu,
            particle_colors,
            wp.utils.GraphColoringAlgorithm.MCS,
        )
        wp.launch(
            kernel=validate_graph_coloring,
            inputs=[edge_indices_cpu, particle_colors],
            dim=edge_indices_cpu.shape[0],
            device="cpu",
        )

        # coloring with bending
        edge_indices_cpu_with_bending = construct_trimesh_graph_edges(
            model.tri_indices, bending_edge_indices=model.edge_indices.numpy()
        )
        num_colors_greedy = wp.utils.graph_coloring_assign(
            edge_indices_cpu_with_bending,
            particle_colors,
            wp.utils.GraphColoringAlgorithm.GREEDY,
        )
        wp.utils.graph_coloring_balance(
            edge_indices_cpu_with_bending,
            particle_colors,
            num_colors_greedy,
            1.1,
        )
        wp.launch(
            kernel=validate_graph_coloring,
            inputs=[edge_indices_cpu_with_bending, particle_colors],
            dim=edge_indices_cpu_with_bending.shape[0],
            device="cpu",
        )

        num_colors_mcs = wp.utils.graph_coloring_assign(
            edge_indices_cpu_with_bending,
            particle_colors,
            wp.utils.GraphColoringAlgorithm.MCS,
        )
        max_min_ratio = wp.utils.graph_coloring_balance(
            edge_indices_cpu_with_bending,
            particle_colors,
            num_colors_mcs,
            1.1,
        )
        wp.launch(
            kernel=validate_graph_coloring,
            inputs=[edge_indices_cpu_with_bending, particle_colors],
            dim=edge_indices_cpu_with_bending.shape[0],
            device="cpu",
        )

        color_categories_balanced = convert_to_color_groups(num_colors_mcs, particle_colors)

        color_sizes = np.array([c.shape[0] for c in color_categories_balanced], dtype=np.float32)
        test.assertTrue(np.max(color_sizes) / np.min(color_sizes) <= max_min_ratio)

        # test if the color balance can quit from equilibrium
        builder = ModelBuilder()

        vs, fs = create_lattice_grid(100)
        builder.add_cloth_mesh(
            pos=wp.vec3(0.0, 0.0, 0.0),
            rot=wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), 0.0),
            scale=1.0,
            vertices=vs,
            indices=fs,
            vel=wp.vec3(0.0, 0.0, 0.0),
            density=0.02,
        )

        builder.color(include_bending=True)


@requires("pxr.Usd")
def test_combine_coloring(test, device):
    from pxr import Usd, UsdGeom

    with wp.ScopedDevice(device):
        builder1 = ModelBuilder()
        usd_stage = Usd.Stage.Open(os.path.join(wp.examples.get_asset_directory(), "bunny.usd"))
        usd_geom = UsdGeom.Mesh(usd_stage.GetPrimAtPath("/root/bunny"))

        vertices = np.array(usd_geom.GetPointsAttr().Get())
        faces = np.array(usd_geom.GetFaceVertexIndicesAttr().Get())

        builder1.add_cloth_mesh(
            pos=wp.vec3(0.0, 0.0, 0.0),
            rot=wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), 0.0),
            scale=1.0,
            vertices=[wp.vec3(p) for p in vertices],
            indices=faces.flatten(),
            vel=wp.vec3(0.0, 0.0, 0.0),
            density=0.02,
        )

        builder1.add_cloth_grid(
            pos=wp.vec3(0.0, 4.0, 0.0),
            rot=wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), 0.0),
            vel=wp.vec3(0.0, 0.0, 0.0),
            dim_x=50,
            dim_y=100,
            cell_x=0.1,
            cell_y=0.1,
            mass=0.1,
            fix_left=True,
        )
        builder1.color()

        builder2 = ModelBuilder()
        builder2.add_cloth_grid(
            pos=wp.vec3(0.0, 4.0, 0.0),
            rot=wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), 0.0),
            vel=wp.vec3(0.0, 0.0, 0.0),
            dim_x=50,
            dim_y=100,
            cell_x=0.1,
            cell_y=0.1,
            mass=0.1,
            # to include bending in coloring
            edge_ke=100000,
            fix_left=True,
        )
        builder2.color()

        builder3 = ModelBuilder()
        builder3.add_cloth_grid(
            pos=wp.vec3(0.0, 4.0, 0.0),
            rot=wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), 0.0),
            vel=wp.vec3(0.0, 0.0, 0.0),
            dim_x=50,
            dim_y=100,
            cell_x=0.1,
            cell_y=0.1,
            mass=0.1,
            fix_left=True,
        )

        builder3.set_coloring(
            color_lattice_grid(50, 100),
        )

        builder1.add_world(builder2)
        builder1.add_world(builder3)

        model = builder2.finalize()

        particle_number_colored = np.full((model.particle_count), -1, dtype=int)
        particle_colors = np.full((model.particle_count), -1, dtype=int)
        for color, color_group in enumerate(model.particle_color_groups):
            particle_number_colored[color_group.numpy()] += 1
            particle_colors[color_group.numpy()] = color

        # all particles has been colored exactly once
        assert_np_equal(particle_number_colored, 0)

        edge_indices_cpu = wp.array(model.edge_indices.numpy()[:, 2:], dtype=wp.int32, device="cpu")
        wp.launch(
            kernel=validate_graph_coloring,
            inputs=[edge_indices_cpu, wp.array(particle_colors, dtype=int, device="cpu")],
            dim=edge_indices_cpu.shape[0],
            device="cpu",
        )


def test_coloring_rigid_body_cable_chain(test, device):
    """Test rigid body coloring for a cable chain (linear connectivity)."""
    with wp.ScopedDevice(device):
        builder = ModelBuilder()

        # Create a cable chain with 10 elements
        num_elements = 10
        cable_length = 2.0
        segment_length = cable_length / num_elements

        points = []
        for i in range(num_elements + 1):
            x = i * segment_length
            points.append(wp.vec3(x, 0.0, 1.0))

        # Create orientation (align capsule +Z with +X direction)
        rot_z_to_x = wp.quat_between_vectors(wp.vec3(0.0, 0.0, 1.0), wp.vec3(1.0, 0.0, 0.0))
        edge_q = [rot_z_to_x] * num_elements
        rod = Rod(points, quaternions=edge_q, radius=0.05)

        _rod_bodies, _rod_joints = builder.add_rod(
            rod=rod,
            bend_stiffness=1.0e2,
            bend_damping=1.0e-2,
            stretch_stiffness=1.0e6,
            stretch_damping=1.0e-2,
            label="test_cable",
        )

        # Apply coloring
        builder.color()

        # Finalize model
        model = builder.finalize()

        # Verify coloring exists
        test.assertGreater(len(model.body_color_groups), 0, "No body color groups generated")

        # Verify all bodies are colored exactly once
        body_color_count = np.zeros(model.body_count, dtype=int)
        for color_group in model.body_color_groups:
            color_group_np = color_group.numpy()
            test.assertTrue(np.all(color_group_np >= 0), "Invalid body index in color group")
            test.assertTrue(np.all(color_group_np < model.body_count), "Body index out of range")
            body_color_count[color_group_np] += 1

        test.assertTrue(np.all(body_color_count == 1), "Each body must be colored exactly once")

        # Verify adjacent bodies (connected by joints) have different colors
        body_colors = np.full(model.body_count, -1, dtype=int)
        for color_idx, color_group in enumerate(model.body_color_groups):
            body_colors[color_group.numpy()] = color_idx

        joint_parent = model.joint_parent.numpy()
        joint_child = model.joint_child.numpy()

        for i in range(len(joint_parent)):
            parent = joint_parent[i]
            child = joint_child[i]
            if parent >= 0 and child >= 0:  # Exclude world connections (-1)
                test.assertNotEqual(
                    body_colors[parent],
                    body_colors[child],
                    f"Joint {i}: parent body {parent} and child body {child} have same color",
                )

        # For a linear chain, expect 2 colors (alternating pattern)
        # This is optimal for cable chains
        test.assertLessEqual(
            len(model.body_color_groups),
            2,
            f"Cable chain should use at most 2 colors, got {len(model.body_color_groups)}",
        )


def test_coloring_rigid_body_color_algorithms(test, device):
    """Test different coloring algorithms (MCS vs GREEDY) for rigid bodies."""
    with wp.ScopedDevice(device):
        # Create a more complex cable structure for algorithm comparison
        builder_mcs = ModelBuilder()
        builder_greedy = ModelBuilder()

        num_elements = 20
        points = []
        for i in range(num_elements + 1):
            points.append(wp.vec3(float(i) * 0.1, 0.0, 1.0))

        rot_z_to_x = wp.quat_between_vectors(wp.vec3(0.0, 0.0, 1.0), wp.vec3(1.0, 0.0, 0.0))
        edge_q = [rot_z_to_x] * num_elements
        rod = Rod(points, quaternions=edge_q, radius=0.05)

        for b in (builder_mcs, builder_greedy):
            b.add_rod(
                rod=rod,
                bend_stiffness=1.0e2,
                bend_damping=1.0e-2,
                stretch_stiffness=1.0e6,
                stretch_damping=1.0e-2,
                label="test_cable",
            )

        # Test MCS algorithm
        builder_mcs.body_color_groups = []  # Reset
        builder_mcs.color(coloring_algorithm=ColoringAlgorithm.MCS)
        model_mcs = builder_mcs.finalize()

        # Test GREEDY algorithm
        builder_greedy.body_color_groups = []  # Reset
        builder_greedy.color(coloring_algorithm=ColoringAlgorithm.GREEDY)
        model_greedy = builder_greedy.finalize()

        # Both should produce valid colorings
        test.assertGreater(len(model_mcs.body_color_groups), 0, "MCS produced no colors")
        test.assertGreater(len(model_greedy.body_color_groups), 0, "GREEDY produced no colors")

        # Verify both colorings are valid (connected bodies have different colors)
        for model, name in [(model_mcs, "MCS"), (model_greedy, "GREEDY")]:
            body_colors = np.full(model.body_count, -1, dtype=int)
            for color_idx, color_group in enumerate(model.body_color_groups):
                body_colors[color_group.numpy()] = color_idx

            joint_parent = model.joint_parent.numpy()
            joint_child = model.joint_child.numpy()

            for i in range(len(joint_parent)):
                parent = joint_parent[i]
                child = joint_child[i]
                if parent >= 0 and child >= 0:
                    test.assertNotEqual(
                        body_colors[parent], body_colors[child], f"{name}: Joint {i} connects bodies with same color"
                    )


def test_coloring_rigid_body_no_joints(test, device):
    """Test rigid body coloring when there are no joints (all bodies independent)."""
    with wp.ScopedDevice(device):
        builder = ModelBuilder()

        # Add 5 independent bodies (no joints)
        for i in range(5):
            body = builder.add_body(xform=wp.transform(wp.vec3(float(i), 0.0, 1.0), wp.quat_identity()))
            builder.add_shape_capsule(body, radius=0.05, half_height=0.25)

        # Apply coloring
        builder.color()

        # Finalize model
        model = builder.finalize()

        # With no joints, all bodies can have the same color
        test.assertEqual(len(model.body_color_groups), 1, "Expected 1 color group for independent bodies")
        test.assertEqual(model.body_color_groups[0].size, 5, "All 5 bodies should be in same color group")


def count_unseparated_elements(builder, element_indices, vertices_per_element):
    """Count elements with two or more vertices sharing a color group."""
    element_colors = np.full(builder.particle_count, -1, dtype=np.int64)
    for color, group in enumerate(builder.particle_color_groups):
        element_colors[np.asarray(group)] = color

    elements = np.array(element_indices).reshape(-1, vertices_per_element)
    return sum(1 for element in elements if len({element_colors[int(v)] for v in element}) < vertices_per_element)


def test_coloring_membrane_with_one_zero_lame_parameter(test, device):
    """Color every membrane triangle SolverVBD evaluates, including those with one zero Lame parameter."""
    # SolverVBD evaluates a triangle when either Lame parameter is non-zero -- tri_ke and tri_ka
    # here, columns 0 and 1 of Model.tri_materials -- so both of these meshes are simulated. The
    # USD cloth importer always sets tri_ka to 0, so the first case is what every cloth imported
    # from USD gets.
    for tri_ke, tri_ka in ((1.0e3, 0.0), (0.0, 1.0e3)):
        builder = ModelBuilder()
        builder.add_cloth_grid(
            pos=wp.vec3(0.0, 0.0, 0.0),
            rot=wp.quat_identity(),
            vel=wp.vec3(0.0, 0.0, 0.0),
            dim_x=20,
            dim_y=20,
            cell_x=0.05,
            cell_y=0.05,
            mass=0.1,
            tri_ke=tri_ke,
            tri_ka=tri_ka,
            tri_kd=0.0,
            edge_ke=0.0,
            edge_kd=0.0,
        )
        builder.color()

        unseparated = count_unseparated_elements(builder, builder.tri_indices, 3)
        test.assertEqual(
            unseparated,
            0,
            f"tri_ke={tri_ke}, tri_ka={tri_ka}: {unseparated} triangles have two vertices sharing a color group",
        )


def test_coloring_tets_with_one_zero_lame_parameter(test, device):
    """Color every tetrahedron SolverVBD evaluates, including those with one zero Lame parameter."""
    for k_mu, k_lambda in ((1.0e3, 0.0), (0.0, 1.0e3)):
        builder = ModelBuilder()
        builder.add_soft_grid(
            pos=wp.vec3(0.0, 0.0, 0.0),
            rot=wp.quat_identity(),
            vel=wp.vec3(0.0, 0.0, 0.0),
            dim_x=4,
            dim_y=4,
            dim_z=4,
            cell_x=0.1,
            cell_y=0.1,
            cell_z=0.1,
            density=100.0,
            k_mu=k_mu,
            k_lambda=k_lambda,
            k_damp=0.0,
        )
        builder.color()

        unseparated = count_unseparated_elements(builder, builder.tet_indices, 4)
        test.assertEqual(
            unseparated,
            0,
            f"k_mu={k_mu}, k_lambda={k_lambda}: {unseparated} tets have two vertices sharing a color group",
        )


def test_coloring_springs_separates_endpoints(test, device):
    """Color active particle springs so spring-connected endpoints do not share a color group."""
    for ke, kd in ((1.0e3, 0.0), (0.0, 10.0)):
        builder = ModelBuilder()
        ids = [builder.add_particle(pos=(float(i), 0.0, 0.0), vel=(0.0, 0.0, 0.0), mass=0.1) for i in range(6)]
        for i in range(len(ids) - 1):
            builder.add_spring(ids[i], ids[i + 1], ke=ke, kd=kd, control=0.0)
        # Degenerate self-loop spring should be ignored without breaking graph coloring.
        builder.add_spring(ids[0], ids[0], ke=ke, kd=kd, control=0.0)
        builder.color()

        active_pairs = [(ids[i], ids[i + 1]) for i in range(len(ids) - 1)]
        unseparated = count_unseparated_elements(builder, active_pairs, 2)
        test.assertEqual(unseparated, 0, f"ke={ke}, kd={kd}: {unseparated} springs share endpoint color")
        test.assertEqual(len(builder.particle_color_groups), 2)

    # Inactive springs (both ke=0 and kd=0) should not introduce coloring edges.
    inactive_builder = ModelBuilder()
    p0 = inactive_builder.add_particle(pos=(0.0, 0.0, 0.0), vel=(0.0, 0.0, 0.0), mass=0.1)
    p1 = inactive_builder.add_particle(pos=(1.0, 0.0, 0.0), vel=(0.0, 0.0, 0.0), mass=0.1)
    inactive_builder.add_spring(p0, p1, ke=0.0, kd=0.0, control=0.0)
    inactive_builder.color()
    test.assertEqual(len(inactive_builder.particle_color_groups), 1)

    # Springs bridging two separate triangle meshes must separate their endpoints as well as mesh edges.
    hybrid_builder = ModelBuilder()
    for x_offset in (0.0, 2.0):
        hybrid_builder.add_cloth_grid(
            pos=wp.vec3(x_offset, 0.0, 0.0),
            rot=wp.quat_identity(),
            vel=wp.vec3(0.0, 0.0, 0.0),
            dim_x=2,
            dim_y=2,
            cell_x=0.1,
            cell_y=0.1,
            mass=0.1,
            tri_ke=1.0e3,
            tri_ka=1.0e3,
        )
    bridge_pairs = [(0, 9), (4, 13), (8, 17)]
    for i, j in bridge_pairs:
        hybrid_builder.add_spring(i, j, ke=1.0e3, kd=0.0, control=0.0)
    hybrid_builder.color()
    test.assertEqual(count_unseparated_elements(hybrid_builder, hybrid_builder.tri_indices, 3), 0)
    test.assertEqual(count_unseparated_elements(hybrid_builder, bridge_pairs, 2), 0)


def test_coloring_springs_vbd_reduces_length_error(test, device):
    """Verify that spring-aware coloring suppresses the alternating spring-length error observed with same-color endpoint updates."""
    with wp.ScopedDevice(device):
        builder = ModelBuilder(gravity=(0.0, 0.0, 0.0))
        p0 = builder.add_particle(pos=(0.0, 0.0, 0.0), vel=(0.0, 0.0, 0.0), mass=0.01)
        p1 = builder.add_particle(pos=(1.0, 0.0, 0.0), vel=(0.0, 0.0, 0.0), mass=0.01)
        builder.add_spring(p0, p1, ke=1.0e5, kd=0.0, control=0.0)
        builder.color()
        model = builder.finalize(device=device)

        colors = model.particle_colors.numpy()
        test.assertNotEqual(int(colors[0]), int(colors[1]))

        state_0 = model.state()
        state_1 = model.state()
        control = model.control()
        q = state_0.particle_q.numpy().copy()
        q[1, 0] = 1.5
        state_0.particle_q.assign(q)

        solver = solvers.SolverVBD(model, iterations=10, particle_enable_tile_solve=False)
        solver.step(state_0, state_1, control, None, 1.0 / 60.0)

        q_after = state_1.particle_q.numpy().copy()
        dist = float(np.linalg.norm(q_after[1] - q_after[0]))
        test.assertAlmostEqual(dist, 1.0, delta=1.0e-2)


devices = get_test_devices()


class TestColoring(unittest.TestCase):
    def test_set_coloring_copies_non_numpy_groups(self):
        """Keep particle indices independent of later edits to a caller's buffer."""
        builder = ModelBuilder()
        builder.add_particles([(0.0, 0.0, 0.0)] * 2, [(0.0, 0.0, 0.0)] * 2, [1.0] * 2)
        group = array.array("i", [0])
        builder.set_coloring([group])
        group[0] = 1

        model = builder.finalize(device="cpu")
        np.testing.assert_array_equal(model.particle_colors.numpy(), [0, -1])
        np.testing.assert_array_equal(model.particle_color_groups[0].numpy(), [0])

    def test_finalize_partial_particle_colors(self):
        """Mark particles outside all color groups as unassigned."""
        builder = ModelBuilder()
        builder.add_particles([(0.0, 0.0, 0.0)] * 4, [(0.0, 0.0, 0.0)] * 4, [1.0] * 4)
        for groups, expected in (
            ([], [-1, -1, -1, -1]),
            ([[]], [-1, -1, -1, -1]),
            ([[3], [0, 2]], [1, -1, 1, 0]),
            ([[3], [], [0, 2]], [2, -1, 2, 0]),
        ):
            with self.subTest(groups=groups):
                builder.set_coloring(groups)
                model = builder.finalize(device="cpu")
                for actual, original in zip(model.particle_color_groups, groups, strict=True):
                    np.testing.assert_array_equal(actual.numpy(), original)
                np.testing.assert_array_equal(model.particle_colors.numpy(), expected)


add_function_test(TestColoring, "test_coloring_trimesh", test_coloring_trimesh, devices=devices, check_output=False)
add_function_test(TestColoring, "test_combine_coloring", test_combine_coloring, devices=devices)
add_function_test(
    TestColoring,
    "test_color_graph_returns_valid_color_groups",
    test_color_graph_returns_valid_color_groups,
    devices=devices,
)

# Rigid body coloring tests
add_function_test(
    TestColoring, "test_coloring_rigid_body_cable_chain", test_coloring_rigid_body_cable_chain, devices=devices
)
add_function_test(
    TestColoring,
    "test_coloring_rigid_body_color_algorithms",
    test_coloring_rigid_body_color_algorithms,
    devices=devices,
)
add_function_test(
    TestColoring, "test_coloring_rigid_body_no_joints", test_coloring_rigid_body_no_joints, devices=devices
)

# Element activity coloring tests. ModelBuilder.color() runs entirely on the CPU.
add_function_test(
    TestColoring,
    "test_coloring_membrane_with_one_zero_lame_parameter",
    test_coloring_membrane_with_one_zero_lame_parameter,
    devices=["cpu"],
)
add_function_test(
    TestColoring,
    "test_coloring_tets_with_one_zero_lame_parameter",
    test_coloring_tets_with_one_zero_lame_parameter,
    devices=["cpu"],
)
add_function_test(
    TestColoring,
    "test_coloring_springs_separates_endpoints",
    test_coloring_springs_separates_endpoints,
    devices=["cpu"],
)
add_function_test(
    TestColoring,
    "test_coloring_springs_vbd_reduces_length_error",
    test_coloring_springs_vbd_reduces_length_error,
    devices=devices,
)

if __name__ == "__main__":
    unittest.main(verbosity=2, failfast=True)
