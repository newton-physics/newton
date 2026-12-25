# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import contextlib
import itertools
import math
import unittest
import warnings
from collections import Counter
from enum import IntFlag, auto
from functools import partial
from unittest import mock

import numpy as np
import warp as wp
import warp.examples

import newton
from newton import GeoType
from newton._src.geometry import broad_phase_nxn, create_mesh_terrain
from newton._src.geometry.contact_data import ContactData
from newton._src.geometry.flags import MeshProperties, MeshSignMethod, ParticleFlags, ShapeFlags
from newton._src.geometry.kernels import (
    create_soft_contacts,
    mesh_sdf,
    resolve_mesh_sign_method,
)
from newton._src.geometry.narrow_phase import _PipelineNarrowPhase
from newton._src.geometry.sdf_contact import (
    MESH_SDF_CLUSTER_MIN_EDGES,
    compute_mesh_boundary_flags,
    sample_sdf_grad_using_mesh,
    sample_sdf_using_mesh,
)
from newton._src.geometry.sdf_texture import TextureSDFData
from newton._src.geometry.soft_contacts_sdf import (
    SDF_EDGE_ITERS,
    SDF_FACE_ITERS,
    SDF_LS_ITERS,
    _is_analytic,
    _shape_frames,
    _soft_feature_aabb_misses_shape,
    eval_shape_sdf,
    launch_soft_ef_contacts,
    optimize_edge_sdf,
    optimize_face_sdf,
)
from newton._src.sim.collide import (
    _CONVEX_PAIR_MAX_CONTACTS,
    _GENERIC_CONVEX_PAIR_LOOKUP,
    _HYDRO_PAIR_MAX_CONTACTS,
    _MESH_PAIR_MAX_CONTACTS,
    _SPLIT_GJK_MPR_LEAN_PAIR_COUNT_THRESHOLD,
    _TRIANGLE_PAIR_NEIGHBORS_PER_SHAPE,
    _TRIANGLE_PAIRS_MIN_CAPACITY,
    _TRIANGLE_PAIRS_PER_MESH_PAIR,
    CollisionPipeline,
    ContactWriterData,
    _build_soft_edge_rigid_contact_pairs,
    _build_soft_face_rigid_contact_pairs,
    _build_soft_particle_rigid_contact_pairs,
    _compute_generic_convex_pair_stats,
    _compute_per_world_mask_pair_max,
    _compute_per_world_shape_pairs_max,
    _count_soft_particle_rigid_contact_pairs,
    _estimate_rigid_contact_max,
    _estimate_rigid_contact_upper_bound_per_world,
    write_contact,
)
from newton._src.solvers.coupled.model_view import ModelView
from newton._src.utils.heightfield import HeightfieldData
from newton.examples import test_body_state
from newton.geometry import BroadPhaseAllPairs, BroadPhaseExplicit, NarrowPhase
from newton.tests.unittest_utils import (
    add_function_test,
    configure_sdf_for_collision_shapes,
    get_cuda_test_devices,
    get_test_devices,
    requires,
)
from newton.tests.utils.soft_contacts import evaluate_soft_contact_force_mask


class TestLevel(IntFlag):
    VELOCITY_X = auto()
    VELOCITY_YZ = auto()
    VELOCITY_LINEAR = VELOCITY_X | VELOCITY_YZ
    VELOCITY_ANGULAR = auto()
    STRICT = VELOCITY_LINEAR | VELOCITY_ANGULAR


def type_to_str(shape_type: GeoType):
    if shape_type == GeoType.SPHERE:
        return "sphere"
    elif shape_type == GeoType.BOX:
        return "box"
    elif shape_type == GeoType.CAPSULE:
        return "capsule"
    elif shape_type == GeoType.CYLINDER:
        return "cylinder"
    elif shape_type == GeoType.CONE:
        return "cone"
    elif shape_type == GeoType.MESH:
        return "mesh"
    elif shape_type == GeoType.CONVEX_MESH:
        return "convex_hull"
    elif shape_type == GeoType.PLANE:
        return "plane"
    else:
        return "unknown"


class CollisionSetup:
    def __init__(
        self,
        viewer,
        device,
        shape_type_a,
        shape_type_b,
        solver_fn,
        sim_substeps,
        broad_phase="explicit",
        sdf_max_resolution_a=None,
        sdf_max_resolution_b=None,
    ):
        self.sim_substeps = sim_substeps
        self.frame_dt = 1 / 60
        self.sim_dt = self.frame_dt / self.sim_substeps
        self.sim_time = 0.0

        self.shape_type_a = shape_type_a
        self.shape_type_b = shape_type_b
        self.sdf_max_resolution_a = sdf_max_resolution_a
        self.sdf_max_resolution_b = sdf_max_resolution_b
        self._device = device

        self.builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        # Set contact margin to match previous test expectations
        # Note: margins are now summed (margin_a + margin_b), so we use half the previous value
        self.builder.rigid_gap = 0.005

        body_a = self.builder.add_body(xform=wp.transform(wp.vec3(-1.0, 0.0, 0.0)))
        self.add_shape(shape_type_a, body_a, sdf_max_resolution=sdf_max_resolution_a)

        self.init_velocity = 5.0
        self.builder.joint_qd[0] = self.builder.body_qd[-1][0] = self.init_velocity

        body_b = self.builder.add_body(xform=wp.transform(wp.vec3(1.0, 0.0, 0.0)))
        self.add_shape(shape_type_b, body_b, sdf_max_resolution=sdf_max_resolution_b)

        self.model = self.builder.finalize(device=device)
        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()

        self.collision_pipeline = newton.CollisionPipeline(
            self.model,
            broad_phase=broad_phase,
        )
        self.contacts = self.collision_pipeline.contacts()

        self.solver = solver_fn(self.model)

        self.viewer = viewer
        self.viewer.set_model(self.model)

        self.graph = None
        self.capture()

    def add_shape(self, shape_type: GeoType, body: int, sdf_max_resolution: int | None = None):
        if shape_type == GeoType.BOX:
            self.builder.add_shape_box(body, label=type_to_str(shape_type))
        elif shape_type == GeoType.SPHERE:
            self.builder.add_shape_sphere(body, radius=0.5, label=type_to_str(shape_type))
        elif shape_type == GeoType.CAPSULE:
            self.builder.add_shape_capsule(body, radius=0.25, half_height=0.3, label=type_to_str(shape_type))
        elif shape_type == GeoType.CYLINDER:
            self.builder.add_shape_cylinder(body, radius=0.25, half_height=0.4, label=type_to_str(shape_type))
        elif shape_type == GeoType.CONE:
            # Rotate cone so flat base faces -X (toward the incoming object)
            rot = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), -np.pi / 2.0)
            xform = wp.transform(wp.vec3(), rot)
            self.builder.add_shape_cone(body, xform=xform, radius=0.25, half_height=0.4, label=type_to_str(shape_type))
        elif shape_type == GeoType.MESH:
            # Use box mesh (works correctly with collision pipeline)
            mesh = newton.Mesh.create_box(
                0.5,
                0.5,
                0.5,
                duplicate_vertices=False,
                compute_normals=False,
                compute_uvs=False,
                compute_inertia=False,
            )
            if sdf_max_resolution is not None:
                mesh.build_sdf(max_resolution=sdf_max_resolution, device=self._device)
            self.builder.add_shape_mesh(body, mesh=mesh, label=type_to_str(shape_type))
        elif shape_type == GeoType.CONVEX_MESH:
            # Use a sphere mesh as it's already convex
            mesh = newton.Mesh.create_sphere(0.5, compute_normals=False, compute_uvs=False, compute_inertia=False)
            self.builder.add_shape_convex_hull(body, mesh=mesh, label=type_to_str(shape_type))
        else:
            raise NotImplementedError(f"Shape type {shape_type} not implemented")

    def capture(self):
        if wp.get_device(self._device).is_cuda:
            with wp.ScopedCapture(device=self._device) as capture:
                self.simulate()
            self.graph = capture.graph
        else:
            self.graph = None

    def simulate(self):
        self.collision_pipeline.collide(self.state_0, self.contacts)

        for _ in range(self.sim_substeps):
            self.state_0.clear_forces()

            # apply forces to the model
            self.viewer.apply_forces(self.state_0)

            self.solver.step(self.state_0, self.state_1, self.control, self.contacts, self.sim_dt)

            # swap states
            self.state_0, self.state_1 = self.state_1, self.state_0

    def step(self):
        if self.graph:
            wp.capture_launch(self.graph)
        else:
            self.simulate()

        self.sim_time += self.frame_dt

    def render(self):
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state_0)
        self.viewer.log_contacts(self.contacts, self.state_0)
        self.viewer.end_frame()

    def test(self, test_level: TestLevel, body: int, tolerance: float = 3e-3):
        body_name = f"body {body} ({self.model.shape_label[body]})"
        if test_level & TestLevel.VELOCITY_X:
            test_body_state(
                self.model,
                self.state_0,
                f"{body_name} is moving forward",
                lambda _q, qd: qd[0] > 0.03 and qd[0] <= wp.static(self.init_velocity),
                indices=[body],
                show_body_qd=True,
            )
        if test_level & TestLevel.VELOCITY_YZ:
            test_body_state(
                self.model,
                self.state_0,
                f"{body_name} has correct linear velocity",
                lambda _q, qd: abs(qd[1]) < tolerance and abs(qd[2]) < tolerance,
                indices=[body],
                show_body_qd=True,
            )
        if test_level & TestLevel.VELOCITY_ANGULAR:
            test_body_state(
                self.model,
                self.state_0,
                f"{body_name} has correct angular velocity",
                lambda _q, qd: abs(qd[3]) < tolerance and abs(qd[4]) < tolerance and abs(qd[5]) < tolerance,
                indices=[body],
                show_body_qd=True,
            )


# The exhaustive shape/broad-phase matrix is one of the heaviest GPU suites.
# Keep it on one CUDA device; targeted deterministic tests below use all selected CUDA devices.
devices = get_cuda_test_devices(mode="basic")


def _expert_mesh_box_model(device):
    """Build an overlapping static mesh and dynamic box for expert collision tests."""
    builder = newton.ModelBuilder()
    mesh = newton.Mesh.create_box(
        0.25, 0.25, 0.25, duplicate_vertices=False, compute_normals=False, compute_uvs=False, compute_inertia=False
    )
    builder.add_shape_mesh(body=-1, xform=wp.transform(wp.vec3(0.0, 0.0, 0.24), wp.quat_identity()), mesh=mesh)
    body = builder.add_body()
    builder.add_shape_box(body, xform=wp.transform(wp.vec3(0.0, 0.0, -0.25)), hx=2.0, hy=2.0, hz=0.25)
    return builder.finalize(device=device)


def _expert_collision_components(model, **kwargs):
    """Build custom collision components with externally allocated AABB buffers."""
    broad_phase = BroadPhaseAllPairs(model.shape_world, model.shape_flags, device=model.device)
    narrow_phase = NarrowPhase(
        max_candidate_pairs=64,
        max_triangle_pairs=100000,
        device=model.device,
        shape_aabb_lower=wp.zeros(model.shape_count, dtype=wp.vec3, device=model.device),
        shape_aabb_upper=wp.zeros(model.shape_count, dtype=wp.vec3, device=model.device),
        contact_writer_warp_func=write_contact,
        **kwargs,
    )
    return broad_phase, narrow_phase


def test_expert_narrow_phase_default_voxel_resolution(test, device):
    """Bind omitted voxel tables and generate mesh contacts eagerly and under CUDA graph capture."""
    model = _expert_mesh_box_model(device)
    state = model.state()
    broad_phase, narrow_phase = _expert_collision_components(model)
    test.assertIsNone(narrow_phase.shape_voxel_resolution)
    pipeline = newton.CollisionPipeline(
        model, broad_phase=broad_phase, narrow_phase=narrow_phase, rigid_contact_max=1024
    )
    # Fail before launching a kernel that would dereference the missing table.
    test.assertIs(narrow_phase.shape_voxel_resolution, model._shape_voxel_resolution)
    contacts = pipeline.contacts()
    pipeline.collide(state, contacts)
    count = int(contacts.rigid_contact_count.numpy()[0])
    test.assertGreater(count, 0)

    reference = newton.CollisionPipeline(model, broad_phase="nxn", rigid_contact_max=1024)
    reference_contacts = reference.contacts()
    reference.collide(state, reference_contacts)
    test.assertEqual(count, int(reference_contacts.rigid_contact_count.numpy()[0]))

    if device.is_cuda:
        with wp.ScopedCapture(device=device) as capture:
            pipeline.collide(state, contacts)
        wp.capture_launch(capture.graph)
        test.assertEqual(count, int(contacts.rigid_contact_count.numpy()[0]))


def test_expert_narrow_phase_preserves_voxel_resolution(test, device):
    """Preserve a valid caller-supplied voxel table while generating mesh contacts."""
    model = _expert_mesh_box_model(device)
    supplied = wp.clone(model._shape_voxel_resolution)
    broad_phase, narrow_phase = _expert_collision_components(model, shape_voxel_resolution=supplied)
    pipeline = newton.CollisionPipeline(
        model, broad_phase=broad_phase, narrow_phase=narrow_phase, rigid_contact_max=1024
    )
    test.assertIs(narrow_phase.shape_voxel_resolution, supplied)
    contacts = pipeline.contacts()
    pipeline.collide(model.state(), contacts)
    test.assertGreater(int(contacts.rigid_contact_count.numpy()[0]), 0)


def test_expert_narrow_phase_rejects_voxel_resolution_length(test, device):
    """Reject missing or excess entries in a caller-supplied voxel table."""
    model = _expert_mesh_box_model(device)
    for length in (0, model.shape_count - 1, model.shape_count + 1):
        with test.subTest(length=length):
            broad_phase, narrow_phase = _expert_collision_components(
                model, shape_voxel_resolution=wp.zeros(length, dtype=wp.vec3i, device=device)
            )
            with test.assertRaisesRegex(ValueError, "shape_voxel_resolution.*one entry per model shape"):
                newton.CollisionPipeline(
                    model, broad_phase=broad_phase, narrow_phase=narrow_phase, rigid_contact_max=1024
                )


def test_expert_narrow_phase_rejects_voxel_resolution_device(test, device):
    """Reject a voxel table allocated on a different device from the model."""
    if not wp.is_cuda_available():
        test.skipTest("Requires CPU and CUDA devices to test a device mismatch")
    other_device = "cpu" if device.is_cuda else "cuda:0"
    model = _expert_mesh_box_model(device)
    broad_phase, narrow_phase = _expert_collision_components(
        model, shape_voxel_resolution=wp.zeros(model.shape_count, dtype=wp.vec3i, device=other_device)
    )
    with test.assertRaisesRegex(ValueError, "shape_voxel_resolution.*model device"):
        newton.CollisionPipeline(model, broad_phase=broad_phase, narrow_phase=narrow_phase, rigid_contact_max=1024)


def test_expert_narrow_phase_empty_voxel_resolution(test, device):
    """Accept an empty voxel table for an empty model."""
    model = newton.ModelBuilder().finalize(device=device)
    broad_phase, narrow_phase = _expert_collision_components(model)
    pipeline = newton.CollisionPipeline(model, broad_phase=broad_phase, narrow_phase=narrow_phase, rigid_contact_max=1)
    test.assertIs(narrow_phase.shape_voxel_resolution, model._shape_voxel_resolution)
    test.assertEqual(narrow_phase.shape_voxel_resolution.shape[0], 0)
    contacts = pipeline.contacts()
    pipeline.collide(model.state(), contacts)
    test.assertEqual(int(contacts.rigid_contact_count.numpy()[0]), 0)


class TestCollisionPipeline(unittest.TestCase):
    def test_explicit_performance_warning_setup(self):
        """Reuse explicit setup's readback and warn about the configured list."""
        builder = newton.ModelBuilder()
        for _ in range(2):
            builder.begin_world()
            # A kinematic body makes the omitted include_static_kinematic_pairs inspect the pairs.
            for is_kinematic in (True, False):
                builder.add_shape_sphere(builder.add_body(is_kinematic=is_kinematic), radius=0.1)
            builder.end_world()
        for mode in ("explicit", "custom", "expert", "sap", "nxn"):
            with self.subTest(mode=mode):
                model = builder.finalize(device="cpu")
                pairs = wp.array([[0, 1], [1, 0], [0, 1], [2, 3]], dtype=wp.vec2i, device="cpu")
                kwargs = {}
                if mode in ("custom", "expert"):
                    kwargs["shape_pairs_filtered"] = pairs
                if mode == "expert":
                    kwargs["narrow_phase"] = NarrowPhase(
                        max_candidate_pairs=len(pairs),
                        device="cpu",
                        has_meshes=False,
                        shape_aabb_lower=wp.zeros(model.shape_count, dtype=wp.vec3, device="cpu"),
                        shape_aabb_upper=wp.zeros(model.shape_count, dtype=wp.vec3, device="cpu"),
                    )
                    broad_phase = BroadPhaseExplicit()
                else:
                    broad_phase = "explicit" if mode == "custom" else mode
                with (
                    mock.patch.object(broad_phase_nxn, "_EXPLICIT_LARGE_PAIR_COUNT_TOTAL", 3),
                    mock.patch.object(broad_phase_nxn, "_EXPLICIT_LARGE_PAIR_COUNT_PER_WORLD", 3),
                    mock.patch.object(pairs, "numpy", wraps=pairs.numpy) as read_pairs,
                    warnings.catch_warnings(record=True) as caught,
                ):
                    warnings.filterwarnings(
                        "always", message="Explicit broad phase tests", category=newton.NewtonWarning
                    )
                    newton.CollisionPipeline(model, broad_phase=broad_phase, **kwargs)
                self.assertEqual(len(caught), int(mode in ("custom", "expert")))
                self.assertEqual(read_pairs.call_count, int(mode in ("custom", "expert")))
                if mode in ("sap", "nxn"):
                    self.assertIsNone(model._shape_contact_pairs)
                if caught:
                    self.assertIn("4 shape pairs", str(caught[0].message))
                    self.assertIn("3 in the busiest world", str(caught[0].message))

    def test_legacy_expert_components_ignore_unconfigured_extension_inputs(self):
        """Preserve the Newton 1.5 expert-component call contract by default."""

        class LegacyBroadPhase(BroadPhaseAllPairs):
            def __init__(self, wrapped):
                self.__dict__ = wrapped.__dict__

            def launch(self, *args, **kwargs):
                if "shape_displacement" in kwargs:
                    raise TypeError("Newton 1.5 broad phases do not accept shape_displacement")
                return super().launch(*args, **kwargs)

        class LegacyNarrowPhase(NarrowPhase):
            def __init__(self, wrapped):
                self.__dict__ = wrapped.__dict__

            def launch_custom_write(self, **kwargs):
                np.testing.assert_array_equal(self._counter_array.numpy(), 0)
                new_parameters = {
                    "_counters_prepared",
                    "collision_update_dt",
                    "hydroelastic_shape_sdf_data_prepared",
                    "max_speculative_extension",
                    "mesh_edge_centers",
                    "mesh_edge_halves",
                    "shape_angular_velocity",
                    "shape_base_gap",
                    "shape_linear_velocity",
                }
                unexpected = new_parameters.intersection(kwargs)
                if unexpected:
                    raise TypeError(f"Newton 1.5 narrow phases do not accept {sorted(unexpected)}")
                return super().launch_custom_write(**kwargs)

        builder = newton.ModelBuilder()
        builder.add_ground_plane()
        body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.5)))
        builder.add_shape_sphere(body, radius=1.0)
        model = builder.finalize(device="cpu")
        pipeline = newton.CollisionPipeline(model, broad_phase="nxn")
        pipeline.broad_phase = LegacyBroadPhase(pipeline.broad_phase)
        pipeline.narrow_phase = LegacyNarrowPhase(pipeline.narrow_phase)
        contacts = pipeline.contacts()

        # The bounds pass must clear routed work before dispatching an expert
        # narrow phase, including one that retains the legacy call signature.
        pipeline.narrow_phase._counter_array.fill_(37)
        pipeline.collide(model.state(), contacts)

        self.assertGreater(int(contacts.rigid_contact_count.numpy()[0]), 0)

    def test_soft_contact_max_zero_disables_soft_contact_generation(self):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        builder.add_ground_plane()
        builder.add_particle(pos=(0.0, 0.0, 0.025), vel=(0.0, 0.0, 0.0), mass=1.0, radius=0.05)
        model = builder.finalize(device="cpu")
        state = model.state()

        enabled_pipeline = newton.CollisionPipeline(model, broad_phase="nxn", soft_contact_gap=0.1)
        enabled_contacts = enabled_pipeline.contacts()
        enabled_pipeline.collide(state, enabled_contacts)
        self.assertGreater(int(enabled_contacts.soft_contact_count.numpy()[0]), 0)

        disabled_pipeline = newton.CollisionPipeline(
            model,
            broad_phase="nxn",
            soft_contact_max=0,
            soft_contact_gap=0.1,
        )
        disabled_contacts = disabled_pipeline.contacts()
        disabled_pipeline.collide(state, disabled_contacts)

        self.assertEqual(disabled_contacts.soft_contact_max, 0)
        self.assertEqual(int(disabled_contacts.soft_contact_count.numpy()[0]), 0)

    def test_deterministic_option_follows_the_warp_mode(self):
        """Inherit ``wp.config.deterministic``, fall back from inherited GPU_TO_GPU and reject explicit GPU_TO_GPU."""
        mode = wp.DeterministicMode
        builder = newton.ModelBuilder()
        builder.add_ground_plane()
        body = builder.add_body(xform=wp.transform((0.0, 0.0, 0.5), wp.quat_identity()))
        builder.add_shape_sphere(body, radius=0.5)
        model = builder.finalize(device="cpu")

        def pipeline_mode(**kwargs):
            pipeline = newton.CollisionPipeline(model, broad_phase="nxn", **kwargs)
            self.assertEqual(pipeline.narrow_phase.deterministic, pipeline.deterministic)
            self.assertEqual(pipeline._sort_key_array.shape[0] > 0, pipeline.deterministic == mode.RUN_TO_RUN)
            return pipeline.deterministic

        saved = wp.config.deterministic
        try:
            wp.config.deterministic = mode.NOT_GUARANTEED
            self.assertEqual(pipeline_mode(), mode.NOT_GUARANTEED)
            self.assertEqual(pipeline_mode(deterministic=mode.RUN_TO_RUN), mode.RUN_TO_RUN)
            self.assertEqual(pipeline_mode(contact_matching="latest"), mode.RUN_TO_RUN)
            self.assertEqual(
                pipeline_mode(deterministic=mode.NOT_GUARANTEED, contact_matching="latest"), mode.RUN_TO_RUN
            )
            wp.config.deterministic = mode.RUN_TO_RUN
            self.assertEqual(pipeline_mode(), mode.RUN_TO_RUN)
            self.assertEqual(pipeline_mode(deterministic=mode.NOT_GUARANTEED), mode.NOT_GUARANTEED)
            wp.config.deterministic = mode.GPU_TO_GPU
            with self.assertWarnsRegex(
                newton.NewtonWarning, "is GPU_TO_GPU; CollisionPipeline supports at most"
            ) as caught:
                self.assertEqual(pipeline_mode(), mode.RUN_TO_RUN)
            self.assertEqual(caught.filename, __file__)
            with self.assertWarnsRegex(newton.NewtonWarning, "is GPU_TO_GPU; NarrowPhase supports at most"):
                self.assertEqual(
                    NarrowPhase(max_candidate_pairs=1, device="cpu", has_meshes=False).deterministic, mode.RUN_TO_RUN
                )
        finally:
            wp.config.deterministic = saved
        with self.assertRaisesRegex(ValueError, "GPU_TO_GPU"):
            newton.CollisionPipeline(model, deterministic=mode.GPU_TO_GPU)
        with self.assertRaisesRegex(ValueError, "GPU_TO_GPU"):
            NarrowPhase(max_candidate_pairs=1, device="cpu", has_meshes=False, deterministic=mode.GPU_TO_GPU)
        with self.assertRaises(TypeError):
            newton.CollisionPipeline(model, deterministic=1)

    def test_deterministic_bool_is_deprecated(self):
        """Map a ``bool`` ``deterministic`` to the matching mode with a deprecation warning."""
        mode = wp.DeterministicMode
        builder = newton.ModelBuilder()
        builder.add_ground_plane()
        model = builder.finalize(device="cpu")
        for value, expected in ((True, mode.RUN_TO_RUN), (False, mode.NOT_GUARANTEED)):
            with self.subTest(deterministic=value):
                with self.assertWarnsRegex(
                    newton.NewtonDeprecationWarning,
                    rf"CollisionPipeline\(deterministic={value}\) is deprecated.*{expected.name}",
                ) as caught:
                    pipeline = newton.CollisionPipeline(model, broad_phase="nxn", deterministic=value)
                self.assertEqual(caught.filename, __file__)
                self.assertEqual(len(caught.warnings), 1)
                self.assertIs(type(pipeline.deterministic), mode)
                self.assertEqual(pipeline.deterministic, expected)
                self.assertEqual(pipeline.narrow_phase.deterministic, expected)
                with self.assertWarnsRegex(newton.NewtonDeprecationWarning, r"NarrowPhase\(deterministic="):
                    narrow_phase = NarrowPhase(
                        max_candidate_pairs=1, device="cpu", has_meshes=False, deterministic=value
                    )
                self.assertEqual(narrow_phase.deterministic, expected)


def test_collision_pipeline_first_call_capture(test, device):
    """Capture the first collision call with kernels shared by equivalent pipelines."""
    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.5)))
    builder.add_shape_sphere(body, radius=1.0)
    model = builder.finalize(device=device)
    pipeline = newton.CollisionPipeline(model)
    equivalent = newton.CollisionPipeline(model)
    test.assertIs(pipeline.narrow_phase.primitive_kernel, equivalent.narrow_phase.primitive_kernel)
    test.assertNotEqual(pipeline.narrow_phase.gjk_candidate_pairs.ptr, equivalent.narrow_phase.gjk_candidate_pairs.ptr)
    contacts = pipeline.contacts()
    state = model.state()

    with wp.ScopedCapture(device=device) as capture:
        pipeline.collide(state, contacts)

    wp.capture_launch(capture.graph)
    test.assertGreater(contacts.rigid_contact_count.numpy()[0], 0)


add_function_test(
    TestCollisionPipeline,
    "test_collision_pipeline_first_call_capture",
    test_collision_pipeline_first_call_capture,
    devices=get_cuda_test_devices(mode="basic"),
)


# Collision pipeline tests - now supports both MESH and CONVEX_MESH
# Format: (shape_a, shape_b, test_level_a, test_level_b, tolerance)
# tolerance defaults to 3e-3 if not specified
collision_pipeline_contact_tests = [
    (GeoType.SPHERE, GeoType.SPHERE, TestLevel.VELOCITY_YZ, TestLevel.STRICT),
    (GeoType.SPHERE, GeoType.BOX, TestLevel.VELOCITY_YZ, TestLevel.STRICT),
    (GeoType.SPHERE, GeoType.CAPSULE, TestLevel.VELOCITY_YZ, TestLevel.STRICT),
    (GeoType.SPHERE, GeoType.MESH, TestLevel.VELOCITY_YZ, TestLevel.STRICT),
    (GeoType.SPHERE, GeoType.CYLINDER, TestLevel.VELOCITY_YZ, TestLevel.STRICT),
    (GeoType.SPHERE, GeoType.CONE, TestLevel.VELOCITY_YZ, TestLevel.VELOCITY_YZ),
    (GeoType.SPHERE, GeoType.CONVEX_MESH, TestLevel.VELOCITY_YZ, TestLevel.STRICT),
    (GeoType.BOX, GeoType.BOX, TestLevel.VELOCITY_YZ, TestLevel.VELOCITY_LINEAR),
    # Box-vs-triangle-mesh contact can accumulate a small lateral drift on CUDA
    # due to triangulation/discretization details; keep this tolerance slightly looser.
    (GeoType.BOX, GeoType.MESH, TestLevel.VELOCITY_YZ, TestLevel.VELOCITY_LINEAR, 0.03),
    (GeoType.BOX, GeoType.CONVEX_MESH, TestLevel.VELOCITY_YZ, TestLevel.STRICT),
    (GeoType.CAPSULE, GeoType.CAPSULE, TestLevel.VELOCITY_YZ, TestLevel.VELOCITY_LINEAR),
    (GeoType.CAPSULE, GeoType.MESH, TestLevel.VELOCITY_YZ, TestLevel.STRICT),
    (GeoType.CAPSULE, GeoType.CONVEX_MESH, TestLevel.VELOCITY_YZ, TestLevel.STRICT),
    (
        GeoType.MESH,
        GeoType.MESH,
        TestLevel.VELOCITY_YZ,
        TestLevel.VELOCITY_LINEAR,
    ),
    # Mesh-vs-convex-hull likewise accumulates small lateral drift from
    # triangulated mesh faces (same root cause as box-vs-mesh above).
    (GeoType.MESH, GeoType.CONVEX_MESH, TestLevel.VELOCITY_YZ, TestLevel.VELOCITY_LINEAR, 0.02),
    (GeoType.CONVEX_MESH, GeoType.CONVEX_MESH, TestLevel.VELOCITY_YZ, TestLevel.STRICT),
]


def test_collision_pipeline(
    _test,
    device,
    shape_type_a: GeoType,
    shape_type_b: GeoType,
    test_level_a: TestLevel,
    test_level_b: TestLevel,
    broad_phase: str,
    tolerance: float = 3e-3,
):
    viewer = newton.viewer.ViewerNull()
    setup = CollisionSetup(
        viewer=viewer,
        device=device,
        solver_fn=newton.solvers.SolverXPBD,
        sim_substeps=10,
        shape_type_a=shape_type_a,
        shape_type_b=shape_type_b,
        broad_phase=broad_phase,
    )
    for _ in range(100):
        setup.step()
        setup.render()
    setup.test(test_level_a, 0, tolerance=tolerance)
    setup.test(test_level_b, 1, tolerance=tolerance)


# Wrapper functions for each broad phase mode
def test_collision_pipeline_explicit(
    _test,
    device,
    shape_type_a: GeoType,
    shape_type_b: GeoType,
    test_level_a: TestLevel,
    test_level_b: TestLevel,
    tolerance: float = 3e-3,
):
    test_collision_pipeline(
        _test, device, shape_type_a, shape_type_b, test_level_a, test_level_b, "explicit", tolerance
    )


def test_collision_pipeline_nxn(
    _test,
    device,
    shape_type_a: GeoType,
    shape_type_b: GeoType,
    test_level_a: TestLevel,
    test_level_b: TestLevel,
    tolerance: float = 3e-3,
):
    test_collision_pipeline(_test, device, shape_type_a, shape_type_b, test_level_a, test_level_b, "nxn", tolerance)


def test_collision_pipeline_sap(
    _test,
    device,
    shape_type_a: GeoType,
    shape_type_b: GeoType,
    test_level_a: TestLevel,
    test_level_b: TestLevel,
    tolerance: float = 3e-3,
):
    test_collision_pipeline(_test, device, shape_type_a, shape_type_b, test_level_a, test_level_b, "sap", tolerance)


for test_config in collision_pipeline_contact_tests:
    shape_type_a, shape_type_b, test_level_a, test_level_b = test_config[:4]
    tolerance = test_config[4] if len(test_config) > 4 else 3e-3
    # EXPLICIT broad phase tests
    add_function_test(
        TestCollisionPipeline,
        f"test_{type_to_str(shape_type_a)}_{type_to_str(shape_type_b)}_explicit",
        test_collision_pipeline_explicit,
        devices=devices,
        shape_type_a=shape_type_a,
        shape_type_b=shape_type_b,
        test_level_a=test_level_a,
        test_level_b=test_level_b,
        tolerance=tolerance,
    )
    # NXN broad phase tests
    add_function_test(
        TestCollisionPipeline,
        f"test_{type_to_str(shape_type_a)}_{type_to_str(shape_type_b)}_nxn",
        test_collision_pipeline_nxn,
        devices=devices,
        shape_type_a=shape_type_a,
        shape_type_b=shape_type_b,
        test_level_a=test_level_a,
        test_level_b=test_level_b,
        tolerance=tolerance,
    )
    # SAP broad phase tests
    add_function_test(
        TestCollisionPipeline,
        f"test_{type_to_str(shape_type_a)}_{type_to_str(shape_type_b)}_sap",
        test_collision_pipeline_sap,
        devices=devices,
        shape_type_a=shape_type_a,
        shape_type_b=shape_type_b,
        test_level_a=test_level_a,
        test_level_b=test_level_b,
        tolerance=tolerance,
    )


# Mesh-mesh collision with different SDF configurations
# Test all four modes: SDF vs SDF, SDF vs BVH, BVH vs SDF, and BVH vs BVH
def test_mesh_mesh_sdf_modes(
    _test,
    device,
    sdf_max_resolution_a: int | None,
    sdf_max_resolution_b: int | None,
    broad_phase: str,
    tolerance: float = 3e-3,
):
    """Test mesh-mesh collision with specific SDF configurations."""
    viewer = newton.viewer.ViewerNull()
    setup = CollisionSetup(
        viewer=viewer,
        device=device,
        solver_fn=newton.solvers.SolverXPBD,
        sim_substeps=10,
        shape_type_a=GeoType.MESH,
        shape_type_b=GeoType.MESH,
        broad_phase=broad_phase,
        sdf_max_resolution_a=sdf_max_resolution_a,
        sdf_max_resolution_b=sdf_max_resolution_b,
    )
    for _ in range(100):
        setup.step()
        setup.render()
    setup.test(TestLevel.VELOCITY_YZ, 0, tolerance=tolerance)
    setup.test(TestLevel.VELOCITY_LINEAR, 1, tolerance=tolerance)


# Wrapper functions for different SDF modes
def test_mesh_mesh_sdf_vs_sdf(_test, device, broad_phase: str):
    """Test mesh-mesh collision where both meshes have SDFs."""
    # SDF-SDF hydroelastic contacts can have some variability in contact normal direction
    test_mesh_mesh_sdf_modes(
        _test, device, sdf_max_resolution_a=64, sdf_max_resolution_b=64, broad_phase=broad_phase, tolerance=0.1
    )


def test_mesh_mesh_sdf_vs_bvh(_test, device, broad_phase: str):
    """Test mesh-mesh collision where first mesh has SDF, second uses BVH."""
    # Mixed SDF/BVH mode has slightly more asymmetric contact behavior, use higher tolerance
    test_mesh_mesh_sdf_modes(
        _test,
        device,
        sdf_max_resolution_a=64,
        sdf_max_resolution_b=None,
        broad_phase=broad_phase,
        tolerance=0.2,
    )


def test_mesh_mesh_bvh_vs_sdf(_test, device, broad_phase: str):
    """Test mesh-mesh collision where first mesh uses BVH, second has SDF."""
    # Mixed SDF/BVH mode has slightly more asymmetric contact behavior, use higher tolerance
    test_mesh_mesh_sdf_modes(
        _test,
        device,
        sdf_max_resolution_a=None,
        sdf_max_resolution_b=64,
        broad_phase=broad_phase,
        tolerance=0.5,
    )


def test_mesh_mesh_bvh_vs_bvh(_test, device, broad_phase: str):
    """Test mesh-mesh collision where both meshes use BVH (no SDF)."""
    test_mesh_mesh_sdf_modes(
        _test, device, sdf_max_resolution_a=None, sdf_max_resolution_b=None, broad_phase=broad_phase
    )


def test_mesh_mesh_rejects_separated_oriented_bounds(test, device):
    """Skip disjoint BVH meshes whose world boxes overlap, honoring the contact gap."""
    mesh = newton.Mesh.create_box(0.25, 0.015, 0.015, duplicate_vertices=False)
    rotation = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), math.pi / 4.0)
    builder = newton.ModelBuilder()
    cfg = newton.ModelBuilder.ShapeConfig(gap=0.003, margin=0.0)
    body = builder.add_body()
    builder.add_shape_mesh(body, mesh=mesh, cfg=cfg)
    builder.add_shape_mesh(-1, xform=wp.transform(wp.vec3(0.0), rotation), mesh=mesh, cfg=cfg)
    model = builder.finalize(device=device)
    pipeline = newton.CollisionPipeline(model, broad_phase="nxn")
    contacts = pipeline.contacts()
    state = model.state()
    narrow_phase = pipeline.narrow_phase
    # Exercise the real launch with a base gap that differs from the detection gap.
    shape_base_gap = wp.zeros(model.shape_count, dtype=wp.float32, device=device)
    launch = partial(narrow_phase._launch_with_prepared_counters, shape_base_gap=shape_base_gap)
    with mock.patch.object(narrow_phase, "_launch_with_prepared_counters", new=launch):
        for separation, expect_pair in ((0.025, True), (0.034, True), (0.05, False)):
            position = wp.quat_rotate(rotation, wp.vec3(0.0, separation, 0.0))
            state.body_q.fill_(wp.transform(position, rotation))
            pipeline.collide(state, contacts)
            routed = int(narrow_phase.shape_pairs_mesh_mesh_count.numpy()[0])
            contact_count = int(contacts.rigid_contact_count.numpy()[0])
            test.assertEqual(routed, int(expect_pair), f"Center separation {separation} m")
            test.assertEqual(contact_count > 0, expect_pair, f"Center separation {separation} m")


add_function_test(
    TestCollisionPipeline,
    "test_mesh_mesh_rejects_separated_oriented_bounds",
    test_mesh_mesh_rejects_separated_oriented_bounds,
    devices=get_test_devices(),
    check_output=False,
)


# Add mesh-mesh SDF mode tests for all broad phase modes
mesh_mesh_sdf_tests = [
    ("sdf_vs_sdf", test_mesh_mesh_sdf_vs_sdf),
    ("sdf_vs_bvh", test_mesh_mesh_sdf_vs_bvh),
    ("bvh_vs_sdf", test_mesh_mesh_bvh_vs_sdf),
    ("bvh_vs_bvh", test_mesh_mesh_bvh_vs_bvh),
]

for mode_name, test_func in mesh_mesh_sdf_tests:
    for broad_phase_name, broad_phase in [
        ("explicit", "explicit"),
        ("nxn", "nxn"),
        ("sap", "sap"),
    ]:
        add_function_test(
            TestCollisionPipeline,
            f"test_mesh_mesh_{mode_name}_{broad_phase_name}",
            test_func,
            devices=devices,
            broad_phase=broad_phase,
            check_output=False,  # Disable output checking due to Warp module loading messages
        )


def test_mesh_sdf_voxel_tolerance_preserves_inner_contact_coverage(test, device):
    """Texture-SDF uncertainty keeps near-margin contacts in the preferred reduction tier."""
    vertices = np.array(
        [
            [-0.10, -0.10, 0.50005],
            [0.10, -0.10, 0.50005],
            [0.00, 0.10, 0.50005],
            [0.15, -0.10, 0.50500],
            [0.35, -0.10, 0.50500],
            [0.25, 0.10, 0.50500],
        ],
        dtype=np.float32,
    )
    probe_mesh = newton.Mesh(vertices, np.arange(6, dtype=np.int32), compute_inertia=False)
    sdf_mesh = newton.Mesh.create_box(
        0.5,
        0.5,
        0.5,
        duplicate_vertices=False,
        compute_normals=False,
        compute_uvs=False,
        compute_inertia=False,
    )
    sdf_mesh.build_sdf(max_resolution=64, device=device)

    builder = newton.ModelBuilder()
    body = builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)))
    cfg = newton.ModelBuilder.ShapeConfig(density=0.0, gap=0.01, margin=0.0)
    builder.add_shape_mesh(body, mesh=probe_mesh, cfg=cfg)
    builder.add_shape_mesh(-1, mesh=sdf_mesh, cfg=cfg)
    model = builder.finalize(device=device)

    pipeline = newton.CollisionPipeline(
        model,
        broad_phase="nxn",
        deterministic=wp.DeterministicMode.RUN_TO_RUN,
        rigid_contact_max=128,
        max_triangle_pairs=128,
    )
    contacts = pipeline.contacts()
    pipeline.collide(model.state(), contacts)

    count = int(contacts.rigid_contact_count.numpy()[0])
    points = contacts.rigid_contact_point0.numpy()[:count]
    normals = contacts.rigid_contact_normal.numpy()[:count]
    top_face_points = points[normals[:, 2] < -0.99]

    # All three directional representatives from the near-margin triangle must
    # survive. With an exact zero-width inner tier, only two survive and the
    # positive-X representative flickers into the gap-only outer tier.
    near_margin_points = top_face_points[top_face_points[:, 2] < 0.501]
    test.assertEqual(len(near_margin_points), 3)
    test.assertTrue(np.any(near_margin_points[:, 0] > 0.09))


add_function_test(
    TestCollisionPipeline,
    "test_mesh_sdf_voxel_tolerance_preserves_inner_contact_coverage",
    test_mesh_sdf_voxel_tolerance_preserves_inner_contact_coverage,
    devices=devices,
)


# ============================================================================
# Mesh sign query regressions
# ============================================================================


class TestMeshSignQueries(unittest.TestCase):
    pass


def test_open_mesh_boundary_contacts(test, device):
    """Keep contacts near a finite sheet instead of its distant back-side edges."""
    for scale in (wp.vec3(1.0), wp.vec3(-2.0, 1.5, 0.5)):
        builder = newton.ModelBuilder()
        cfg = builder.ShapeConfig(density=0.0, gap=0.01)
        body = builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)), lock_inertia=True)
        # A long edge crosses a small patch, with its lower endpoint well
        # outside the patch. Only the crossing should produce penetration.
        builder.add_shape_mesh(
            body,
            mesh=newton.Mesh(
                [[0.002, 0.002, 0.01], [0.1, 0.1, -0.1], [0.003, 0.002, 0.01]],
                [0, 1, 2],
                compute_inertia=False,
            ),
            scale=scale,
            cfg=cfg,
        )
        builder.add_shape_mesh(
            -1,
            mesh=newton.Mesh([[0.0, 0.0, 0.0], [0.02, 0.0, 0.0], [0.0, 0.02, 0.0]], [0, 1, 2], compute_inertia=False),
            scale=scale,
            cfg=cfg,
        )
        model = builder.finalize(device=device)
        state = model.state()
        for reduction in (False, True):
            with test.subTest(scale=scale, reduce_contacts=reduction):
                pipeline = newton.CollisionPipeline(model, reduce_contacts=reduction)
                contacts = pipeline.contacts()
                pipeline.collide(state, contacts)
                count = int(contacts.rigid_contact_count.numpy()[0])
                test.assertGreater(count, 0)
                distance = wp.empty(contacts.rigid_contact_max, dtype=float, device=device)
                newton.eval_rigid_contact_kinematics(model, state, contacts, out_distance=distance)
                test.assertGreater(float(distance.numpy()[:count].min()), -0.02)


add_function_test(
    TestMeshSignQueries,
    "test_open_mesh_boundary_contacts",
    test_open_mesh_boundary_contacts,
    devices=get_test_devices(),
)


def test_open_mesh_boundary_authoring_rotation(test, device):
    """Keep separated finite meshes contact-free across equivalent authoring frames."""
    for angle in (0.0, 0.6, 1.2):
        rotation = wp.quat_from_axis_angle(wp.normalize(wp.vec3(0.3, 0.4, 0.5)), angle)
        builder = newton.ModelBuilder()
        cfg = builder.ShapeConfig(density=0.0, gap=0.001)
        body = builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)), lock_inertia=True)
        for owner, authored_vertices in (
            (body, [[0.55, 0.55, -0.01], [0.9, 0.2, -0.01], [0.55, 0.55, 0.001]]),
            (-1, [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        ):
            # Rotate the authoring frame and compensate the shape transform,
            # leaving the world geometry and its finite separation unchanged.
            vertices = np.array([wp.quat_rotate(rotation, wp.vec3(v)) for v in authored_vertices], dtype=np.float32)
            builder.add_shape_mesh(
                owner,
                mesh=newton.Mesh(vertices, [0, 1, 2], compute_inertia=False),
                xform=wp.transform(wp.vec3(0.0), wp.quat_inverse(rotation)),
                cfg=cfg,
            )
        model = builder.finalize(device=device)
        for reduction in (False, True):
            with test.subTest(angle=angle, reduce_contacts=reduction):
                pipeline = newton.CollisionPipeline(model, reduce_contacts=reduction)
                contacts = pipeline.contacts()
                pipeline.collide(model.state(), contacts)
                test.assertEqual(int(contacts.rigid_contact_count.numpy()[0]), 0)


add_function_test(
    TestMeshSignQueries,
    "test_open_mesh_boundary_authoring_rotation",
    test_open_mesh_boundary_authoring_rotation,
    devices=get_test_devices(),
)


@wp.kernel
def _query_mesh_signs(
    mesh: wp.handle,
    points: wp.array[wp.vec3],
    max_dist: float,
    parity_sign: wp.array[float],
    normal_sign: wp.array[float],
):
    i = wp.tid()
    p = points[i]

    parity = wp.mesh_query_point_sign_parity(mesh, p, max_dist)
    parity_sign[i] = parity.sign if parity.result else 0.0

    normal = wp.mesh_query_point_sign_normal(mesh, p, max_dist)
    normal_sign[i] = normal.sign if normal.result else 0.0


@wp.kernel(enable_backward=False)
def _sample_bounded_mesh_sdf(
    mesh: wp.handle,
    points: wp.array[wp.vec3],
    sign_method: int,
    boundary_flags: wp.array[wp.uint8],
    values: wp.array2d[float],
    gradients: wp.array[wp.vec3],
):
    """Sample finite-boundary mesh distances and gradients together."""
    i = wp.tid()
    values[i, 0] = sample_sdf_using_mesh(mesh, points[i], 10.0, sign_method, boundary_flags, 0)
    distance, gradient = sample_sdf_grad_using_mesh(mesh, points[i], 10.0, sign_method, boundary_flags, 0)
    values[i, 1] = distance
    gradients[i] = gradient


@wp.kernel
def _query_mesh_sdf(
    mesh: wp.handle,
    points: wp.array[wp.vec3],
    max_dist: float,
    distances: wp.array[float],
):
    i = wp.tid()
    distances[i] = mesh_sdf(mesh, points[i], max_dist)


@wp.kernel
def _resolve_mesh_sign_methods(
    mesh_properties: wp.array[wp.int32],
    methods: wp.array[wp.int32],
):
    i = wp.tid()
    methods[i] = resolve_mesh_sign_method(mesh_properties[i])


@wp.func
def _solid_angle(point: wp.vec3, a: wp.vec3, b: wp.vec3, c: wp.vec3) -> float:
    pa = a - point
    pb = b - point
    pc = c - point
    la = wp.length(pa)
    lb = wp.length(pb)
    lc = wp.length(pc)
    numerator = wp.dot(pa, wp.cross(pb, pc))
    denominator = la * lb * lc + wp.dot(pa, pb) * lc + wp.dot(pb, pc) * la + wp.dot(pc, pa) * lb
    return 2.0 * wp.atan2(numerator, denominator)


@wp.kernel
def _query_brute_force_winding_signs(
    vertices: wp.array[wp.vec3],
    indices: wp.array[int],
    face_count: int,
    points: wp.array[wp.vec3],
    signs: wp.array[float],
):
    i = wp.tid()
    point = points[i]
    angle_sum = float(0.0)

    for face_index in range(face_count):
        offset = face_index * 3
        a = vertices[indices[offset + 0]]
        b = vertices[indices[offset + 1]]
        c = vertices[indices[offset + 2]]
        angle_sum += _solid_angle(point, a, b, c)

    winding_number = angle_sum / 12.566370614359172
    if wp.abs(winding_number) > 0.5:
        signs[i] = -1.0
    else:
        signs[i] = 1.0


def _make_warp_mesh(vertices: np.ndarray, faces: np.ndarray, device) -> wp.Mesh:
    return wp.Mesh(
        points=wp.array(vertices.astype(np.float32), dtype=wp.vec3, device=device),
        indices=wp.array(faces.astype(np.int32).reshape(-1), dtype=wp.int32, device=device),
    )


def _make_mixed_winding_convex_pile_proxy() -> tuple[np.ndarray, np.ndarray]:
    hx, hy, hz = 0.12, 0.07, 0.05
    vertices = np.array(
        [
            [-hx, -hy, -hz],
            [hx, -hy, -hz],
            [hx, hy, -hz],
            [-hx, hy, -hz],
            [-hx, -hy, hz],
            [hx, -hy, hz],
            [hx, hy, hz],
            [-hx, hy, hz],
        ],
        dtype=np.float32,
    )

    faces = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [3, 7, 6],
            [3, 6, 2],
            [0, 4, 7],
            [0, 7, 3],
            # Intentionally mixed winding on the +X face. This reproduces the
            # failure mode from compacted convex hulls whose triangle winding
            # is not consistently outward.
            [1, 6, 2],
            [1, 5, 6],
        ],
        dtype=np.int32,
    )
    return vertices, faces


def _make_watertight_box(
    center: tuple[float, float, float],
    half_extents: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray]:
    cx, cy, cz = center
    hx, hy, hz = half_extents
    vertices = np.array(
        [
            [cx - hx, cy - hy, cz - hz],
            [cx + hx, cy - hy, cz - hz],
            [cx + hx, cy + hy, cz - hz],
            [cx - hx, cy + hy, cz - hz],
            [cx - hx, cy - hy, cz + hz],
            [cx + hx, cy - hy, cz + hz],
            [cx + hx, cy + hy, cz + hz],
            [cx - hx, cy + hy, cz + hz],
        ],
        dtype=np.float32,
    )
    faces = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [3, 7, 6],
            [3, 6, 2],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ],
        dtype=np.int32,
    )
    return vertices, faces


def _make_thin_gap_box_pair() -> tuple[np.ndarray, np.ndarray]:
    gap = 2.0e-4
    hx, hy, hz = 0.75, 0.55, 0.45
    left_vertices, left_faces = _make_watertight_box((-hx - 0.5 * gap, 0.0, 0.0), (hx, hy, hz))
    right_vertices, right_faces = _make_watertight_box((hx + 0.5 * gap, 0.0, 0.0), (hx, hy, hz))
    vertices = np.vstack([left_vertices, right_vertices]).astype(np.float32)
    faces = np.vstack([left_faces, right_faces + left_vertices.shape[0]]).astype(np.int32)
    return vertices, faces


def _sample_thin_gap_points(sample_count: int = 8192) -> np.ndarray:
    rng = np.random.default_rng(23)
    gap = 2.0e-4
    hy, hz = 0.55, 0.45
    points = np.empty((sample_count, 3), dtype=np.float32)
    points[:, 0] = rng.uniform(-0.45 * gap, 0.45 * gap, sample_count)
    points[:, 1] = rng.uniform(-0.8 * hy, 0.8 * hy, sample_count)
    points[:, 2] = rng.uniform(-0.8 * hz, 0.8 * hz, sample_count)
    return points


def _make_open_square() -> tuple[np.ndarray, np.ndarray]:
    vertices = np.array(
        [
            [-1.0, -1.0, 0.0],
            [1.0, -1.0, 0.0],
            [1.0, 1.0, 0.0],
            [-1.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    return vertices, faces


def _make_open_box() -> tuple[np.ndarray, np.ndarray]:
    """Unit box centered at the origin with the +z (top) face removed.

    A non-watertight mesh whose interior is still well defined below the
    opening: parity ray-casts leak out through the missing face and wrongly sign
    points near the opening, whereas the pseudo-normal stays correct.
    """
    vertices = np.array(
        [
            [-0.5, -0.5, -0.5],
            [0.5, -0.5, -0.5],
            [0.5, 0.5, -0.5],
            [-0.5, 0.5, -0.5],
            [-0.5, -0.5, 0.5],
            [0.5, -0.5, 0.5],
            [0.5, 0.5, 0.5],
            [-0.5, 0.5, 0.5],
        ],
        dtype=np.float32,
    )
    # Outward-facing (CCW) triangles for every face except the top (4, 5, 6, 7).
    faces = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],  # -z
            [0, 1, 5],
            [0, 5, 4],  # -y
            [1, 2, 6],
            [1, 6, 5],  # +x
            [2, 3, 7],
            [2, 7, 6],  # +y
            [3, 0, 4],
            [3, 4, 7],  # -x
        ],
        dtype=np.int32,
    )
    return vertices, faces


def test_bounded_mesh_sdf_sign(test, device):
    """Bound open edges while preserving finite faces, container interiors, and parity."""
    sheet = (np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32), np.array([[0, 1, 2]]))
    for geometry, points, expected, expected_gradients, sign_method in (
        (
            sheet,
            [[0.2, 0.2, -0.1], [0.2, 0.2, 0.1], [0.9, 0.9, -0.1], [-0.2, 0.0, -0.1]],
            [-0.1, 0.1, np.sqrt(0.33), np.sqrt(0.05)],
            [
                [0, 0, 1],
                [0, 0, 1],
                np.array([0.4, 0.4, -0.1]) / np.sqrt(0.33),
                np.array([-0.2, 0, -0.1]) / np.sqrt(0.05),
            ],
            MeshSignMethod.NORMAL,
        ),
        (
            _make_open_box(),
            [[0.49, 0.0, 0.49], [0.0, 0.0, -0.4]],
            [-0.01, -0.1],
            [[1, 0, 0], [0, 0, -1]],
            MeshSignMethod.NORMAL,
        ),
        (
            # A shared concave edge has an interior pseudo-normal sign even
            # when the closest point is outside both finite face projections.
            (
                np.array([[0, -1, 0], [0, 1, 0], [1, -1, 0], [1, 1, 0], [0, -1, 1], [0, 1, 1]], dtype=np.float32),
                np.array([[0, 2, 3], [0, 3, 1], [0, 1, 5], [0, 5, 4]]),
            ),
            [[-0.1, 0.0, -0.1]],
            [-np.sqrt(0.02)],
            [[1 / np.sqrt(2), 0, 1 / np.sqrt(2)]],
            MeshSignMethod.NORMAL,
        ),
        (
            # The origin has a closed face fan; the remote outer edges are
            # open. Split vertex indices exercise geometric edge matching.
            (
                np.array(
                    [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0], [0, 0, 1], [1, 0, 0]],
                    dtype=np.float32,
                ),
                np.array([[0, 1, 2], [3, 4, 5], [6, 7, 8]]),
            ),
            [[-0.1, -0.1, -0.1]],
            [-np.sqrt(0.03)],
            [[1 / np.sqrt(3), 1 / np.sqrt(3), 1 / np.sqrt(3)]],
            MeshSignMethod.NORMAL,
        ),
        (
            # One face spans A-B while its neighbors split the seam at M.
            # The seam remains a shared concave feature, including at M.
            (
                np.array([[0, -1, 0], [0, 1, 0], [1, 0, 0], [0, 0, 0], [0, 0, 1]], dtype=np.float32),
                np.array([[0, 2, 1], [0, 3, 4], [3, 1, 4]]),
            ),
            [[-0.1, -0.25, -0.1], [-0.1, 0.25, -0.1], [-0.1, 0.0, -0.1]],
            [-np.sqrt(0.02)] * 3,
            [[1 / np.sqrt(2), 0, 1 / np.sqrt(2)]] * 3,
            MeshSignMethod.NORMAL,
        ),
        (
            # Overlapping partial seams must not hide the uncovered upper
            # interval, even though their total lengths exceed the full edge.
            (
                np.array([[0, -1, 0], [0, 1, 0], [1, 0, 0], [0, 0.2, 0], [0, 0.4, 0], [0, -1, 1]], dtype=np.float32),
                np.array([[0, 2, 1], [0, 3, 5], [0, 4, 5]]),
            ),
            [[-0.1, 0.7, -0.1]],
            [np.sqrt(0.02)],
            [[-1 / np.sqrt(2), 0, -1 / np.sqrt(2)]],
            MeshSignMethod.NORMAL,
        ),
        (
            # These split edges are within BVH padding of A-B, but belong to
            # distinct geometry. Candidate padding must not weld the seam.
            (
                np.array(
                    [[0, -1, 0], [0, 1, 0], [1, 0, 0], [1.0e-7, -1, 0], [1.0e-7, 0, 0], [1.0e-7, 1, 0], [1.0e-7, 0, 1]],
                    dtype=np.float32,
                ),
                np.array([[0, 2, 1], [3, 4, 6], [4, 5, 6]]),
            ),
            [[-0.1, -0.25, -0.1], [-0.1, 0.25, -0.1]],
            [np.sqrt(0.02)] * 2,
            [[-1 / np.sqrt(2), 0, -1 / np.sqrt(2)]] * 2,
            MeshSignMethod.NORMAL,
        ),
        (
            _make_watertight_box((0, 0, 0), (0.5, 0.5, 0.5)),
            [[0.4, 0.0, 0.0], [0.6, 0.0, 0.0]],
            [-0.1, 0.1],
            [[1, 0, 0], [1, 0, 0]],
            MeshSignMethod.PARITY,
        ),
    ):
        for angle in (0.0, 0.6):
            rotation = wp.quat_from_axis_angle(wp.normalize(wp.vec3(0.3, 0.4, 0.5)), angle)
            vertices, faces = geometry
            vertices = np.array([wp.quat_rotate(rotation, wp.vec3(v)) for v in vertices], dtype=np.float32)
            rotated_points = [wp.quat_rotate(rotation, wp.vec3(p)) for p in points]
            rotated_gradients = [wp.quat_rotate(rotation, wp.vec3(g)) for g in expected_gradients]
            mesh = _make_warp_mesh(vertices, faces, device)
            values = wp.empty((len(points), 2), dtype=float, device=device)
            gradients = wp.empty(len(points), dtype=wp.vec3, device=device)
            wp.launch(
                _sample_bounded_mesh_sdf,
                dim=len(points),
                inputs=[
                    mesh.id,
                    wp.array(rotated_points, dtype=wp.vec3, device=device),
                    int(sign_method),
                    wp.array(compute_mesh_boundary_flags(mesh), dtype=wp.uint8, device=device),
                    values,
                    gradients,
                ],
                device=device,
            )
            with test.subTest(sign_method=sign_method, points=points, angle=angle):
                np.testing.assert_allclose(
                    values.numpy(), np.repeat(np.asarray(expected)[:, None], 2, axis=1), atol=1.0e-6
                )
                # Rotating float32 closest points amplifies roundoff when the
                # gradient normalizes a short point-to-surface displacement.
                np.testing.assert_allclose(gradients.numpy(), rotated_gradients, atol=2.0e-5 if angle else 1.0e-6)


add_function_test(
    TestMeshSignQueries, "test_bounded_mesh_sdf_sign", test_bounded_mesh_sdf_sign, devices=get_test_devices()
)


def test_mixed_winding_convex_pile_contact_normal(test, device):
    vertices, faces = _make_mixed_winding_convex_pile_proxy()
    mesh = _make_warp_mesh(vertices, faces, device)

    query_point = np.array([[0.13, 0.018, 0.012]], dtype=np.float32)
    points = wp.array(query_point, dtype=wp.vec3, device=device)
    parity_sign = wp.zeros(1, dtype=wp.float32, device=device)
    normal_sign = wp.zeros(1, dtype=wp.float32, device=device)

    wp.launch(_query_mesh_signs, dim=1, inputs=[mesh.id, points, 0.1, parity_sign, normal_sign], device=device)

    test.assertGreater(float(parity_sign.numpy()[0]), 0.0)
    test.assertLess(float(normal_sign.numpy()[0]), 0.0)

    soft_contact_count = wp.zeros(1, dtype=wp.int32, device=device)
    soft_contact_particle = wp.empty(1, dtype=wp.int32, device=device)
    soft_contact_indices = wp.empty(1, dtype=wp.vec3i, device=device)
    soft_contact_barycentric = wp.empty(1, dtype=wp.vec3, device=device)
    soft_contact_shape = wp.empty(1, dtype=wp.int32, device=device)
    soft_contact_body_pos = wp.empty(1, dtype=wp.vec3, device=device)
    soft_contact_body_vel = wp.empty(1, dtype=wp.vec3, device=device)
    soft_contact_normal = wp.empty(1, dtype=wp.vec3, device=device)
    soft_contact_tids = wp.empty(1, dtype=wp.int32, device=device)
    soft_rigid_contact_pairs = wp.array([wp.vec2i(0, 0)], dtype=wp.vec2i, device=device)

    wp.launch(
        create_soft_contacts,
        dim=1,
        inputs=[
            soft_rigid_contact_pairs,
            points,
            wp.array([0.05], dtype=wp.float32, device=device),
            wp.array([int(ParticleFlags.ACTIVE)], dtype=wp.int32, device=device),
            wp.array([-1], dtype=wp.int32, device=device),
            wp.empty(0, dtype=wp.transform, device=device),
            wp.array([wp.transform()], dtype=wp.transform, device=device),
            wp.array([-1], dtype=wp.int32, device=device),
            wp.array([int(GeoType.CONVEX_MESH)], dtype=wp.int32, device=device),
            wp.array([wp.vec3(1.0, 1.0, 1.0)], dtype=wp.vec3, device=device),
            wp.array([mesh.id], dtype=wp.handle, device=device),
            # Tagged watertight so the sign method resolves to parity.
            wp.array([int(MeshProperties.WATERTIGHT)], dtype=wp.int32, device=device),
            wp.array([-1], dtype=wp.int32, device=device),
            wp.array([wp.vec3(-1.0)], dtype=wp.vec3, device=device),
            wp.array([wp.vec3(1.0)], dtype=wp.vec3, device=device),
            wp.array([0.0], dtype=wp.float32, device=device),
            0.0,
            wp.array([0.0], dtype=wp.float32, device=device),
            1,
            wp.array([int(ShapeFlags.COLLIDE_PARTICLES)], dtype=wp.int32, device=device),
            wp.array([0], dtype=wp.int32, device=device),
            wp.empty(0, dtype=HeightfieldData, device=device),
            wp.empty(0, dtype=wp.float32, device=device),
            False,
        ],
        outputs=[
            soft_contact_count,
            soft_contact_particle,
            soft_contact_indices,
            soft_contact_barycentric,
            soft_contact_shape,
            soft_contact_body_pos,
            soft_contact_body_vel,
            soft_contact_normal,
            soft_contact_tids,
        ],
        device=device,
    )

    test.assertEqual(int(soft_contact_count.numpy()[0]), 1)
    normal = np.asarray(soft_contact_normal.numpy()[0], dtype=np.float32)
    test.assertGreater(float(np.dot(normal, np.array([1.0, 0.0, 0.0], dtype=np.float32))), 0.99)


def test_parity_sign_accuracy_exceeds_normal_query(test, device):
    vertices, faces = _make_thin_gap_box_pair()
    points_np = _sample_thin_gap_points()
    vertices_wp = wp.array(vertices, dtype=wp.vec3, device=device)
    indices_wp = wp.array(faces.reshape(-1), dtype=wp.int32, device=device)
    points_wp = wp.array(points_np, dtype=wp.vec3, device=device)
    mesh = wp.Mesh(points=vertices_wp, indices=indices_wp)

    expected_signs_wp = wp.zeros(points_np.shape[0], dtype=wp.float32, device=device)
    wp.launch(
        _query_brute_force_winding_signs,
        dim=points_np.shape[0],
        inputs=[vertices_wp, indices_wp, faces.shape[0], points_wp, expected_signs_wp],
        device=device,
    )

    parity_signs = wp.zeros(points_np.shape[0], dtype=wp.float32, device=device)
    normal_signs = wp.zeros(points_np.shape[0], dtype=wp.float32, device=device)
    wp.launch(
        _query_mesh_signs,
        dim=points_np.shape[0],
        inputs=[mesh.id, points_wp, 10.0, parity_signs, normal_signs],
        device=device,
    )

    distances = wp.zeros(points_np.shape[0], dtype=wp.float32, device=device)
    wp.launch(
        _query_mesh_sdf,
        dim=points_np.shape[0],
        inputs=[mesh.id, points_wp, 10.0, distances],
        device=device,
    )

    expected_signs = expected_signs_wp.numpy()
    production_signs = np.where(distances.numpy() < 0.0, -1.0, 1.0).astype(np.float32)
    parity_accuracy = float(np.mean(parity_signs.numpy() == expected_signs))
    production_accuracy = float(np.mean(production_signs == expected_signs))
    normal_accuracy = float(np.mean(normal_signs.numpy() == expected_signs))

    test.assertTrue(np.all(expected_signs > 0.0))
    test.assertGreaterEqual(
        parity_accuracy,
        0.99,
        f"Parity query accuracy was {parity_accuracy:.3f} against brute-force winding",
    )
    test.assertGreaterEqual(
        production_accuracy,
        0.99,
        f"mesh_sdf accuracy was {production_accuracy:.3f} against brute-force winding",
    )
    test.assertLessEqual(
        normal_accuracy,
        0.05,
        f"Expected the old normal query to fail in the thin gap, got accuracy {normal_accuracy:.3f}",
    )
    test.assertGreater(
        production_accuracy,
        normal_accuracy + 0.9,
        f"Expected parity-backed mesh_sdf accuracy ({production_accuracy:.3f}) to exceed "
        f"normal-query accuracy ({normal_accuracy:.3f})",
    )


class _CountingMesh(newton.Mesh):
    """Mesh subclass that counts reads of its ``is_watertight`` property."""

    watertight_query_count = 0

    @property
    def is_watertight(self):
        self.watertight_query_count += 1
        return super().is_watertight


def test_model_mesh_properties_track_watertight(test, device):
    open_vertices, open_faces = _make_open_square()
    closed_vertices, closed_faces = _make_watertight_box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))

    open_mesh = newton.Mesh(open_vertices, open_faces, compute_inertia=False)
    closed_mesh = _CountingMesh(closed_vertices, closed_faces, compute_inertia=False)

    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    open_shape = builder.add_shape_mesh(body=-1, mesh=open_mesh)
    closed_shape = builder.add_shape_mesh(body=-1, mesh=closed_mesh)
    model = builder.finalize(device=device)

    mesh_properties = model._shape_mesh_properties.numpy()
    test.assertFalse(int(mesh_properties[open_shape]) & MeshProperties.WATERTIGHT)
    test.assertTrue(int(mesh_properties[closed_shape]) & MeshProperties.WATERTIGHT)
    test.assertEqual(closed_mesh.watertight_query_count, 1)

    CollisionPipeline(model)
    test.assertEqual(closed_mesh.watertight_query_count, 1)


def test_model_mesh_properties_shared_source(test, device):
    """Preserve surface velocity metadata independently of collision flags and watertightness."""
    closed_vertices, closed_faces = _make_watertight_box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    open_vertices, open_faces = _make_open_square()
    # The box has no duplicate vertices, so its convex hulls collide against this same mesh object.
    moving_mesh = newton.Mesh(closed_vertices, closed_faces, compute_inertia=False, enable_surface_velocity=True)
    open_mesh = newton.Mesh(open_vertices, open_faces, compute_inertia=False)
    visual_cfg = newton.ModelBuilder.ShapeConfig(density=0.0, has_shape_collision=False, has_particle_collision=False)

    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    mesh_first = builder.add_shape_mesh(body=-1, mesh=moving_mesh)
    hull_first = builder.add_shape_convex_hull(body=-1, mesh=moving_mesh)
    sphere = builder.add_shape_sphere(body=-1, radius=0.1)
    hull_again = builder.add_shape_convex_hull(body=-1, mesh=moving_mesh)
    visual_shape = builder.add_shape_mesh(body=-1, mesh=moving_mesh, cfg=visual_cfg)
    open_shape = builder.add_shape_mesh(body=-1, mesh=open_mesh)
    mesh_again = builder.add_shape_mesh(body=-1, mesh=moving_mesh)
    model = builder.finalize(device=device)

    mesh_properties = model._shape_mesh_properties.numpy()
    moving_properties = MeshProperties.WATERTIGHT | MeshProperties.SURFACE_VELOCITY
    np.testing.assert_array_equal(mesh_properties[[mesh_first, hull_first, hull_again, mesh_again]], moving_properties)
    test.assertEqual(mesh_properties[visual_shape], MeshProperties.SURFACE_VELOCITY)
    np.testing.assert_array_equal(mesh_properties[[sphere, open_shape]], 0)


def test_visual_only_mesh_properties_skip_watertight_query(test, device):
    vertices, faces = _make_watertight_box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))

    mesh = _CountingMesh(vertices, faces, compute_inertia=False, enable_surface_velocity=True)
    cfg = newton.ModelBuilder.ShapeConfig(
        density=0.0,
        has_shape_collision=False,
        has_particle_collision=False,
        is_visible=True,
    )

    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    shape = builder.add_shape_mesh(body=-1, mesh=mesh, cfg=cfg)
    model = builder.finalize(device=device)

    mesh_properties = model._shape_mesh_properties.numpy()
    test.assertFalse(int(mesh_properties[shape]) & MeshProperties.WATERTIGHT)
    test.assertEqual(mesh.watertight_query_count, 0)
    test.assertIsNone(CollisionPipeline(model).contacts().rigid_contact_surface_velocity)


def test_resolve_mesh_sign_method_from_properties(test, device):
    """The runtime sign method is a pure function of the stored mesh
    properties: parity for watertight meshes, pseudo-normal otherwise."""
    mesh_properties = wp.array([0, int(MeshProperties.WATERTIGHT)], dtype=wp.int32, device=device)
    methods = wp.empty(2, dtype=wp.int32, device=device)

    wp.launch(_resolve_mesh_sign_methods, dim=2, inputs=[mesh_properties, methods], device=device)

    methods_np = methods.numpy()
    test.assertEqual(int(methods_np[0]), MeshSignMethod.NORMAL)
    test.assertEqual(int(methods_np[1]), MeshSignMethod.PARITY)


def test_build_sdf_sign_method_passthrough(test, device):
    """Mesh.build_sdf forwards sign_method to SDF.create_from_mesh."""
    vertices, faces = _make_watertight_box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    mesh = newton.Mesh(vertices, faces, compute_inertia=False)

    with test.assertRaisesRegex(ValueError, "sign_method"):
        mesh.build_sdf(max_resolution=8, sign_method="bogus", device=device)

    mesh.build_sdf(max_resolution=8, sign_method="normal", device=device)
    test.assertIsNotNone(mesh.sdf)


def _launch_open_box_soft_contact(test, device, mesh_id, points, mesh_properties: int) -> np.ndarray:
    """Run ``create_soft_contacts`` for one particle against an open-box mesh and
    return the resulting world-space contact normal (asserting a hit)."""
    count = wp.zeros(1, dtype=wp.int32, device=device)
    contact_particle = wp.empty(1, dtype=wp.int32, device=device)
    contact_indices = wp.empty(1, dtype=wp.vec3i, device=device)
    contact_barycentric = wp.empty(1, dtype=wp.vec3, device=device)
    contact_shape = wp.empty(1, dtype=wp.int32, device=device)
    contact_body_pos = wp.empty(1, dtype=wp.vec3, device=device)
    contact_body_vel = wp.empty(1, dtype=wp.vec3, device=device)
    contact_normal = wp.empty(1, dtype=wp.vec3, device=device)
    contact_tids = wp.empty(1, dtype=wp.int32, device=device)
    wp.launch(
        create_soft_contacts,
        dim=1,
        inputs=[
            wp.array([wp.vec2i(0, 0)], dtype=wp.vec2i, device=device),
            points,
            wp.array([0.4], dtype=wp.float32, device=device),
            wp.array([int(ParticleFlags.ACTIVE)], dtype=wp.int32, device=device),
            wp.array([-1], dtype=wp.int32, device=device),
            wp.empty(0, dtype=wp.transform, device=device),
            wp.array([wp.transform()], dtype=wp.transform, device=device),
            wp.array([-1], dtype=wp.int32, device=device),
            wp.array([int(GeoType.MESH)], dtype=wp.int32, device=device),
            wp.array([wp.vec3(1.0, 1.0, 1.0)], dtype=wp.vec3, device=device),
            wp.array([mesh_id], dtype=wp.handle, device=device),
            wp.array([mesh_properties], dtype=wp.int32, device=device),
            wp.array([-1], dtype=wp.int32, device=device),
            wp.array([wp.vec3(-1.0)], dtype=wp.vec3, device=device),
            wp.array([wp.vec3(1.0)], dtype=wp.vec3, device=device),
            wp.array([0.0], dtype=wp.float32, device=device),
            0.0,
            wp.array([0.0], dtype=wp.float32, device=device),
            1,
            wp.array([int(ShapeFlags.COLLIDE_PARTICLES)], dtype=wp.int32, device=device),
            wp.array([0], dtype=wp.int32, device=device),
            wp.empty(0, dtype=HeightfieldData, device=device),
            wp.empty(0, dtype=wp.float32, device=device),
            False,
        ],
        outputs=[
            count,
            contact_particle,
            contact_indices,
            contact_barycentric,
            contact_shape,
            contact_body_pos,
            contact_body_vel,
            contact_normal,
            contact_tids,
        ],
        device=device,
    )
    test.assertEqual(int(count.numpy()[0]), 1)
    return np.asarray(contact_normal.numpy()[0], dtype=np.float32)


def test_open_mesh_soft_contact_uses_normal_sign(test, device):
    """End-to-end soft contact against an open (non-watertight) mesh.

    Reproduces issue #3242 at the contact level: a particle just below the
    missing top face of an open box is signed incorrectly by parity (its ray
    leaks out through the opening), which inverts the contact response. The
    automatically selected normal method signs it correctly; a mesh wrongly
    tagged watertight resolves to parity and flips the contact normal to the
    opposite direction.
    """
    vertices, faces = _make_open_box()
    mesh = _make_warp_mesh(vertices, faces, device)

    # Interior point near the opening whose unique closest wall is +x at x=0.5.
    points = wp.array(np.array([[0.25, 0.0, 0.3]], dtype=np.float32), dtype=wp.vec3, device=device)

    parity_sign = wp.zeros(1, dtype=wp.float32, device=device)
    normal_sign = wp.zeros(1, dtype=wp.float32, device=device)
    wp.launch(_query_mesh_signs, dim=1, inputs=[mesh.id, points, 10.0, parity_sign, normal_sign], device=device)
    # Parity wrongly signs the interior point as outside; normal correctly reports inside.
    test.assertGreater(float(parity_sign.numpy()[0]), 0.0)
    test.assertLess(float(normal_sign.numpy()[0]), 0.0)

    # Open mesh (mesh_properties = 0) -> normal method: the contact normal
    # points out through the nearest wall (+x), which is correct.
    auto_normal = _launch_open_box_soft_contact(test, device, mesh.id, points, 0)
    test.assertGreater(float(np.dot(auto_normal, np.array([1.0, 0.0, 0.0], dtype=np.float32))), 0.99)

    # A mesh wrongly tagged watertight resolves to parity, which inverts the
    # sign and therefore the contact normal.
    parity_normal = _launch_open_box_soft_contact(test, device, mesh.id, points, int(MeshProperties.WATERTIGHT))
    test.assertLess(float(np.dot(auto_normal, parity_normal)), -0.99)


add_function_test(
    TestMeshSignQueries,
    "test_mixed_winding_convex_pile_contact_normal",
    test_mixed_winding_convex_pile_contact_normal,
    devices=devices,
    check_output=False,
)
add_function_test(
    TestMeshSignQueries,
    "test_open_mesh_soft_contact_uses_normal_sign",
    test_open_mesh_soft_contact_uses_normal_sign,
    devices=devices,
    check_output=False,
)
add_function_test(
    TestMeshSignQueries,
    "test_build_sdf_sign_method_passthrough",
    test_build_sdf_sign_method_passthrough,
    devices=devices,
    check_output=False,
)
add_function_test(
    TestMeshSignQueries,
    "test_parity_sign_accuracy_exceeds_normal_query",
    test_parity_sign_accuracy_exceeds_normal_query,
    devices=devices,
    check_output=False,
)
add_function_test(
    TestMeshSignQueries,
    "test_model_mesh_properties_track_watertight",
    test_model_mesh_properties_track_watertight,
    devices=devices,
    check_output=False,
)
add_function_test(
    TestMeshSignQueries,
    "test_model_mesh_properties_shared_source",
    test_model_mesh_properties_shared_source,
    devices=["cpu"],
    check_output=False,
)
add_function_test(
    TestMeshSignQueries,
    "test_visual_only_mesh_properties_skip_watertight_query",
    test_visual_only_mesh_properties_skip_watertight_query,
    devices=devices,
    check_output=False,
)
add_function_test(
    TestMeshSignQueries,
    "test_resolve_mesh_sign_method_from_properties",
    test_resolve_mesh_sign_method_from_properties,
    devices=devices,
    check_output=False,
)


# ============================================================================
# Shape collision filter pairs (excluded pairs) with NxN/SAP
# ============================================================================


class TestCollisionPipelineFilterPairs(unittest.TestCase):
    pass


def test_shape_collision_filter_pairs(test, device, broad_phase: str):
    """Verify that excluded shape pairs produce no contacts under NxN or SAP broad phase.

    Args:
        test: The test case instance.
        device: Warp device to run on.
        broad_phase: Broad phase algorithm to test (NXN or SAP).
    """
    with wp.ScopedDevice(device):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        builder.rigid_gap = 0.01
        # Two overlapping spheres (same position so they definitely overlap)
        body_a = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.0)))
        shape_a = builder.add_shape_sphere(body=body_a, radius=0.5)
        body_b = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.0)))
        shape_b = builder.add_shape_sphere(body=body_b, radius=0.5)
        # Exclude this pair so they must not generate contacts
        builder.shape_collision_filter_pairs.append((min(shape_a, shape_b), max(shape_a, shape_b)))
        model = builder.finalize(device=device)
        pipeline = newton.CollisionPipeline(model, broad_phase=broad_phase)
        state = model.state()
        contacts = pipeline.contacts()
        pipeline.collide(state, contacts)
        n = contacts.rigid_contact_count.numpy()[0]
        excluded = (min(shape_a, shape_b), max(shape_a, shape_b))
        for i in range(n):
            s0 = int(contacts.rigid_contact_shape0.numpy()[i])
            s1 = int(contacts.rigid_contact_shape1.numpy()[i])
            pair = (min(s0, s1), max(s0, s1))
            test.assertNotEqual(
                pair,
                excluded,
                f"Excluded pair {excluded} must not appear in contacts (broad_phase={broad_phase})",
            )
        # With the only pair excluded, we must have zero rigid contacts
        test.assertEqual(n, 0, f"Expected 0 rigid contacts when only pair is excluded (got {n})")


def test_same_body_filter_is_inherent(test, device):
    """Reject same-body pairs without storing explicit collision filters.

    Args:
        test: The test case instance.
        device: Warp device to run on.
    """
    with wp.ScopedDevice(device):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        builder.rigid_gap = 0.01
        body = builder.add_body()
        shape_a = builder.add_shape_sphere(body=body, radius=0.5)
        shape_b = builder.add_shape_sphere(body=body, radius=0.5)
        other_body = builder.add_body()
        shape_c = builder.add_shape_sphere(body=other_body, radius=0.5)

        model = builder.finalize(device=device)
        test.assertEqual(model.shape_collision_filter_pairs, set())
        expected_pairs = {(shape_a, shape_c), (shape_b, shape_c)}

        for broad_phase in ("explicit", "nxn", "sap", "tree"):
            pipeline = newton.CollisionPipeline(model, broad_phase=broad_phase)
            contacts = pipeline.contacts()
            pipeline.collide(model.state(), contacts)
            count = int(contacts.rigid_contact_count.numpy()[0])
            shape0 = contacts.rigid_contact_shape0.numpy()
            shape1 = contacts.rigid_contact_shape1.numpy()
            pairs = {(min(int(shape0[i]), int(shape1[i])), max(int(shape0[i]), int(shape1[i]))) for i in range(count)}
            test.assertEqual(pairs, expected_pairs, broad_phase)


add_function_test(
    TestCollisionPipelineFilterPairs,
    "test_shape_collision_filter_pairs_nxn",
    test_shape_collision_filter_pairs,
    devices=devices,
    broad_phase="nxn",
)
add_function_test(
    TestCollisionPipelineFilterPairs,
    "test_shape_collision_filter_pairs_sap",
    test_shape_collision_filter_pairs,
    devices=devices,
    broad_phase="sap",
)
add_function_test(
    TestCollisionPipelineFilterPairs,
    "test_shape_collision_filter_pairs_tree",
    test_shape_collision_filter_pairs,
    devices=devices,
    broad_phase="tree",
)
add_function_test(
    TestCollisionPipelineFilterPairs,
    "test_same_body_filter_is_inherent",
    test_same_body_filter_is_inherent,
    devices=devices,
)


def test_explicit_pairs_reach_shapes_without_shape_collision(test, device):
    """Route explicit pairs whose shapes have shape collision disabled like enabled ones.

    The explicit pair list is authoritative, so the narrow phase must build the stage each
    listed pair needs. Flags are compared before ``collide()`` because launching a pair whose
    stage was not built reads absent storage.
    """
    heightfield = newton.Heightfield(
        data=np.zeros((3, 3), dtype=np.float32), nrow=3, ncol=3, hx=1.0, hy=1.0, min_z=0.0, max_z=0.0
    )
    capsule_xform = wp.transform(wp.vec3(0.0, 0.0, -0.1), wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), 0.5 * wp.pi))

    def build(scene, has_shape_collision):
        cfg = newton.ModelBuilder.ShapeConfig(has_shape_collision=has_shape_collision)
        builder = newton.ModelBuilder()
        if scene == "heightfield_box":
            first = builder.add_shape_heightfield(heightfield=heightfield, cfg=cfg)
        elif scene == "mesh_box":
            # A tilted box over the diagonal also exercises coplanar edge metadata.
            vertices = [(-0.2, -0.2, 0), (0.2, -0.2, 0), (0.2, 0.2, 0), (-0.2, 0.2, 0)]
            mesh = newton.Mesh(vertices, [0, 1, 2, 0, 2, 3], compute_inertia=False)
            first = builder.add_shape_mesh(-1, mesh=mesh, cfg=cfg)
        elif scene == "plane_mesh":
            first = builder.add_ground_plane()
        else:
            first = builder.add_shape_capsule(-1, radius=0.1, half_height=0.5, xform=capsule_xform, cfg=cfg)
        pose = wp.transform(wp.vec3(0.0, 0.0, 0.09))
        if scene == "mesh_box":
            pose = wp.transform((0.0, 0.0, 0.002), wp.quat_rpy(0.0, 0.1, 0.0))
        body = builder.add_body(xform=pose)
        if scene == "plane_mesh":
            second = builder.add_shape_mesh(body, mesh=newton.Mesh.create_box(0.1, 0.1, 0.1), cfg=cfg)
        elif scene == "mesh_box":
            second = builder.add_shape_box(body, hx=0.085, hy=0.03, hz=0.005)
        else:
            second = builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
        model = builder.finalize(device=device)
        pairs = wp.array([[first, second]], dtype=wp.vec2i, device=device)
        return model, newton.CollisionPipeline(model, broad_phase="explicit", shape_pairs_filtered=pairs)

    for scene in ("heightfield_box", "mesh_box", "plane_mesh", "capsule_box"):
        with test.subTest(scene=scene):
            control_stages = None
            contact_counts = []
            for has_shape_collision in (True, False):
                model, pipeline = build(scene, has_shape_collision)
                narrow_phase = pipeline.narrow_phase
                stages = (
                    narrow_phase.has_meshes,
                    narrow_phase.has_heightfields,
                    narrow_phase.max_mesh_mesh_pairs,
                    narrow_phase.max_mesh_plane_pairs,
                )
                if control_stages is None:
                    control_stages = stages
                test.assertEqual(stages, control_stages, "stage setup differs from the colliding control")
                contacts = pipeline.contacts()
                pipeline.collide(model.state(), contacts)
                contact_counts.append(int(contacts.rigid_contact_count.numpy()[0]))
                if scene == "mesh_box":
                    normals = contacts.rigid_contact_normal.numpy()[: contact_counts[-1]]
                    np.testing.assert_allclose(normals[:, :2], 0.0, atol=1e-5)
            test.assertGreater(contact_counts[0], 0)
            test.assertEqual(contact_counts[1], contact_counts[0])


add_function_test(
    TestCollisionPipelineFilterPairs,
    "test_explicit_pairs_reach_shapes_without_shape_collision",
    test_explicit_pairs_reach_shapes_without_shape_collision,
    devices=get_test_devices(),
)


def test_explicit_pairs_limit_shape_updates(test, device):
    """Update only explicitly listed shapes unless particles can reach the others."""

    def collide(with_particle):
        builder = newton.ModelBuilder()
        listed = [
            builder.add_shape_sphere(builder.add_body(xform=wp.transform(wp.vec3(x, 0.0, 0.0))), radius=0.5)
            for x in (0.0, 0.9)
        ]
        cfg = builder.ShapeConfig(has_shape_collision=False)
        unlisted = builder.add_shape_box(
            -1, xform=wp.transform(wp.vec3(0.0, 0.0, 5.0)), hx=0.5, hy=0.5, hz=0.5, cfg=cfg
        )
        if with_particle:
            builder.add_particle(pos=(0.0, 0.0, 5.52), vel=(0.0, 0.0, 0.0), mass=1.0, radius=0.05)
        model = builder.finalize(device=device)
        pipeline = newton.CollisionPipeline(model)
        contacts = pipeline.contacts()
        pipeline.collide(model.state(), contacts)
        upper = pipeline.narrow_phase.shape_aabb_upper.numpy()
        test.assertGreater(int(contacts.rigid_contact_count.numpy()[0]), 0)
        test.assertGreater(upper[listed[1]][0], 1.4)
        return contacts, upper[unlisted]

    _, unlisted_upper = collide(with_particle=False)
    np.testing.assert_array_equal(unlisted_upper, 0.0)

    contacts, unlisted_upper = collide(with_particle=True)
    test.assertGreater(unlisted_upper[2], 5.5)
    test.assertEqual(int(contacts.soft_contact_count.numpy()[0]), 1)


add_function_test(
    TestCollisionPipelineFilterPairs,
    "test_explicit_pairs_limit_shape_updates",
    test_explicit_pairs_limit_shape_updates,
    devices=get_test_devices(),
)


def test_body_active(test, device):
    """Exclude inactive bodies for one call without changing the model or replaying stale contacts."""
    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    for x in (0.0, 0.2):
        body = builder.add_body(xform=wp.transform(wp.vec3(x, 0.0, 0.2), wp.quat_identity()))
        builder.add_shape_sphere(body, radius=0.25)
    model = builder.finalize(device=device)
    state = model.state()
    groups = model.shape_collision_group.numpy().copy()
    active = wp.ones(2, dtype=int, device=device)
    for mode in ("explicit", "nxn", "sap", "tree"):
        with test.subTest(mode=mode):
            pipe = newton.CollisionPipeline(model, broad_phase=mode)
            contacts = pipe.contacts()
            pipe.collide(state, contacts)
            if wp.get_device(device).is_cuda:
                with wp.ScopedCapture(device=device) as capture:
                    pipe.collide(state, contacts, body_active=active)
                # Mask scratch must be usable before the graph's first replay.
                active.zero_()
                pipe.collide(state, contacts, body_active=active)
                test.assertEqual(contacts.rigid_contact_count.numpy()[0], 0)
            for mask, count in (((0, 1), 1), ((0, 0), 0), ((1, 1), 3)):
                active.assign(np.array(mask, dtype=np.int32))
                if wp.get_device(device).is_cuda:
                    wp.capture_launch(capture.graph)
                else:
                    pipe.collide(state, contacts, body_active=active)
                test.assertEqual(pipe.broad_phase_pair_count.numpy()[0], count)
                test.assertEqual(contacts.rigid_contact_count.numpy()[0], count)
                np.testing.assert_array_equal(model.shape_collision_group.numpy(), groups)
            active.zero_()
            pipe.collide(state, contacts)
            test.assertEqual(contacts.rigid_contact_count.numpy()[0], 3)
            active.fill_(1)
    with test.assertRaisesRegex(ValueError, "body_active"):
        pipe.collide(state, contacts, body_active=active[:1])


add_function_test(TestCollisionPipelineFilterPairs, "test_body_active", test_body_active, devices=get_test_devices())


def test_tree_exclusion_ranges(test, device):
    """Keep the implicit tree's per-shape exclusion ranges safe when a captured filter list changes."""
    builder = newton.ModelBuilder()
    for _ in range(5):
        builder.add_shape_sphere(builder.add_body(), radius=0.25)
    for a, b in ((0, 1), (2, 3), (2, 4)):
        builder.add_shape_collision_filter_pair(a, b)
    model = builder.finalize(device=device)
    state = model.state()
    pipe = newton.CollisionPipeline(model, broad_phase="tree")
    contacts = pipe.contacts()
    np.testing.assert_array_equal(pipe.broad_phase.exclusion_offsets.numpy(), [0, 1, 1, 3, 3, 3])
    pipe.collide(state, contacts)
    if wp.get_device(device).is_cuda:
        with wp.ScopedCapture(device=device) as capture:
            pipe.collide(state, contacts)
    all_pairs = {(i, j) for i in range(5) for j in range(i + 1, 5)}
    for excluded in (((0, 1), (2, 3), (2, 4)), ((0, 3), (1, 4), (3, 4)), ((1, 2), (1, 3), (1, 4))):
        pipe.shape_pairs_excluded.assign(np.asarray(excluded, dtype=np.int32))
        if wp.get_device(device).is_cuda:
            wp.capture_launch(capture.graph)
        else:
            pipe.collide(state, contacts)
        n = int(pipe.broad_phase_pair_count.numpy()[0])
        pairs = sorted(map(tuple, pipe.broad_phase_shape_pairs.numpy()[:n]))
        test.assertEqual(pairs, sorted(all_pairs.difference(excluded)))

    # A shorter active prefix can end inside a different shape's original range.
    pipe.shape_pairs_excluded_count = 1
    pipe.collide(state, contacts)
    n = int(pipe.broad_phase_pair_count.numpy()[0])
    pairs = sorted(map(tuple, pipe.broad_phase_shape_pairs.numpy()[:n]))
    test.assertEqual(pairs, sorted(all_pairs.difference({(1, 2)})))


def test_tree_replay(test, device):
    """Match exhaustive pairs after moving shapes, disabling groups, and sweeping both endpoints."""
    b = newton.ModelBuilder()
    b.add_ground_plane()
    for world in range(2):
        b.begin_world()
        # Exercise both ID orders for dynamic-kinematic pairs and a static ground.
        for i in range(3):
            x = (0.6 if world == 0 else 0.2) * i
            body = b.add_body(
                xform=wp.transform(wp.vec3(x, 0.0, 0.2), wp.quat_identity()),
                is_kinematic=world == 1 and i != 1,
            )
            b.add_shape_sphere(body, radius=0.25)
        b.end_world()
    b.add_shape_collision_filter_pair(0, 2)
    m = b.finalize(device=device)
    state = m.state()
    pipelines = [
        newton.CollisionPipeline(
            m, broad_phase=mode, speculative_contact_gap_max=0.5, include_static_kinematic_pairs=include
        )
        for include in (False, True)
        for mode in ("nxn", "tree")
    ]
    streams = [pipe.contacts() for pipe in pipelines]

    def collide():
        for pipe, contacts in zip(pipelines, streams, strict=True):
            pipe.collide(state, contacts, dt=0.1)

    def pairs(pipe):
        n = int(pipe.broad_phase_pair_count.numpy()[0])
        return sorted(map(tuple, pipe.broad_phase_shape_pairs.numpy()[:n]))

    collide()
    if wp.get_device(device).is_cuda:
        with wp.ScopedCapture(device=device) as capture:
            collide()
    q = state.body_q.numpy()
    v = state.body_qd.numpy()
    groups = m.shape_collision_group.numpy()
    for x, velocity, group in ((0.0, 0.0, 1), (0.0, 1.0, 1), (0.5, 0.0, 0), (0.5, 0.0, 1), (8.0, 0.0, 1)):
        q[0, 0] = x
        v[0, 0] = velocity
        v[1, 0] = -velocity
        groups[1] = group
        state.body_q.assign(q)
        state.body_qd.assign(v)
        m.shape_collision_group.assign(groups)
        if wp.get_device(device).is_cuda:
            wp.capture_launch(capture.graph)
        else:
            collide()
        for j in (0, 2):
            test.assertEqual(pairs(pipelines[j]), pairs(pipelines[j + 1]))
            test.assertEqual(streams[j].rigid_contact_count.numpy()[0], streams[j + 1].rigid_contact_count.numpy()[0])


add_function_test(
    TestCollisionPipelineFilterPairs,
    "test_tree_exclusion_ranges",
    test_tree_exclusion_ranges,
    devices=get_test_devices(),
)
add_function_test(TestCollisionPipelineFilterPairs, "test_tree_replay", test_tree_replay, devices=get_test_devices())


def test_collision_filter_consistent_across_broadphases(test, device):
    """Verify that all broad phase modes produce the same contact pairs when collision filtering is applied.

    Creates three overlapping spheres and excludes one pair, then checks that
    all broad phases report exactly the same set of contacting shape pairs.
    """
    with wp.ScopedDevice(device):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        builder.rigid_gap = 0.01

        # Three overlapping spheres at the same position
        body_a = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.0)))
        shape_a = builder.add_shape_sphere(body=body_a, radius=0.5)
        body_b = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.0)))
        shape_b = builder.add_shape_sphere(body=body_b, radius=0.5)
        body_c = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.0)))
        builder.add_shape_sphere(body=body_c, radius=0.5)

        # Exclude one pair so only two pairs should generate contacts
        excluded = (min(shape_a, shape_b), max(shape_a, shape_b))
        builder.shape_collision_filter_pairs.append(excluded)

        model = builder.finalize(device=device)

        def _contact_pairs(broad_phase):
            pipeline = newton.CollisionPipeline(model, broad_phase=broad_phase)
            state = model.state()
            contacts = pipeline.contacts()
            pipeline.collide(state, contacts)
            n = contacts.rigid_contact_count.numpy()[0]
            shape0_np = contacts.rigid_contact_shape0.numpy()
            shape1_np = contacts.rigid_contact_shape1.numpy()
            pairs = set()
            for i in range(n):
                s0 = int(shape0_np[i])
                s1 = int(shape1_np[i])
                pairs.add((min(s0, s1), max(s0, s1)))
            return pairs

        pairs_explicit = _contact_pairs("explicit")
        pairs_nxn = _contact_pairs("nxn")
        pairs_sap = _contact_pairs("sap")

        # The excluded pair must not appear in any broad phase result
        for name, pairs in [("EXPLICIT", pairs_explicit), ("NXN", pairs_nxn), ("SAP", pairs_sap)]:
            test.assertNotIn(excluded, pairs, f"Excluded pair {excluded} must not appear in {name} contacts")

        test.assertEqual(pairs_explicit, pairs_nxn, "EXPLICIT and NXN should produce the same contact pairs")
        test.assertEqual(pairs_explicit, pairs_sap, "EXPLICIT and SAP should produce the same contact pairs")

        # With 3 shapes and 1 excluded pair, we expect exactly 2 contacting pairs
        test.assertEqual(
            len(pairs_explicit), 2, f"Expected 2 contact pairs, got {len(pairs_explicit)}: {pairs_explicit}"
        )


add_function_test(
    TestCollisionPipelineFilterPairs,
    "test_collision_filter_consistent_across_broadphases",
    test_collision_filter_consistent_across_broadphases,
    devices=devices,
)


# ============================================================================
# Rigid Contact Normal Direction Tests
# ============================================================================
# These tests verify that Contacts.rigid_contact_normal points from shape 0
# toward shape 1 (A-to-B convention) after running the full collision pipeline.


class TestRigidContactNormal(unittest.TestCase):
    pass


_ROUNDED_PROBE_RADIUS = 0.01


def _rounded_convex_separations(probes, placements, device, rigid_gap, targets):
    """Collide probes at known gaps; return (probe, target, placement, gap, separation, normal_z) per contact and cases.

    The box, convex hull and triangle mesh targets share one box shape. A ``("face", gap)`` placement puts the probe
    ``gap`` from its +y face; an ``("edge", gap)`` placement puts it ``gap`` from its +x/+y edge along the diagonal,
    where the AABBs overlap even beyond the summed contact gap, so the narrow phase decides whether the pair is
    admitted. A ``"heightfield"`` target is a flat heightfield with the probe ``gap`` above it (face placements only),
    the capsule lying flat on it.
    """
    with wp.ScopedDevice(device):
        half = (0.05, 0.01, 0.05)
        hull = newton.Mesh.create_box(*half, duplicate_vertices=False, compute_inertia=False)
        flat = newton.Heightfield(
            data=np.zeros((5, 5), dtype=np.float32), nrow=5, ncol=5, hx=0.1, hy=0.1, min_z=0.0, max_z=0.0
        )
        lying = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), 0.5 * math.pi)  # capsule axis along y
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        builder.rigid_gap = rigid_gap
        cases = []
        for i, (probe, target, (placement, gap)) in enumerate(itertools.product(probes, targets, placements)):
            x = 0.25 * i
            radius = _ROUNDED_PROBE_RADIUS
            on_heightfield = target == "heightfield"
            rotation = lying if on_heightfield else wp.quat_identity()
            body = builder.add_body(xform=wp.transform(wp.vec3(x, 0.0, 0.0), rotation))
            if probe == "sphere":
                builder.add_shape_sphere(body, radius=radius)
            else:
                builder.add_shape_capsule(body, radius=radius, half_height=0.02)
            if on_heightfield:
                # shift the heightfield (0.05 m cells, split along a diagonal) so the sphere's lowest point is at the
                # incenter of a triangle, 14.6 mm from its edges: no neighbouring triangle is within the summed gap
                inset = 0.05 * (1.0 - math.sqrt(0.5))
                offset = wp.vec3(inset, 0.05 - inset, -(radius + gap))
            elif placement == "face":
                offset = wp.vec3(0.0, -(radius + gap + half[1]), 0.0)
            else:
                diagonal = (radius + gap) / math.sqrt(2.0)
                offset = wp.vec3(-(diagonal + half[0]), -(diagonal + half[1]), 0.0)
            xform = wp.transform(wp.vec3(x, 0.0, 0.0) + offset, wp.quat_identity())
            if on_heightfield:
                builder.add_shape_heightfield(xform=xform, heightfield=flat)
            else:
                other = builder.add_body(xform=xform)
                if target == "box":
                    builder.add_shape_box(other, hx=half[0], hy=half[1], hz=half[2])
                elif target == "hull":
                    builder.add_shape_convex_hull(other, mesh=hull)
                else:
                    builder.add_shape_mesh(other, mesh=hull)
            cases.append((probe, target, placement, gap))
        with warnings.catch_warnings():
            # the builder warns for any two heightfields, even static ones that never need to collide
            warnings.filterwarnings(
                "ignore", "Heightfield-vs-heightfield collision is not supported", newton.NewtonWarning
            )
            model = builder.finalize()
        state = model.state()
        pipeline = newton.CollisionPipeline(model)
        contacts = pipeline.contacts()
        pipeline.collide(state, contacts)
        distance = wp.empty(contacts.rigid_contact_max, dtype=float)
        newton.eval_rigid_contact_kinematics(model, state, contacts, out_distance=distance)

        n = int(contacts.rigid_contact_count.numpy()[0])
        shape0 = contacts.rigid_contact_shape0.numpy()[:n]
        shape1 = contacts.rigid_contact_shape1.numpy()[:n]
        normal_z = contacts.rigid_contact_normal.numpy()[:n, 2]
        # each case adds exactly two shapes, the probe then its target, so shape // 2 is the case index
        rows = [
            (*cases[min(shape0[k], shape1[k]) // 2], float(separation), float(normal_z[k]))
            for k, separation in enumerate(distance.numpy()[:n])
        ]
        return rows, cases


def test_rounded_convex_contact_separation(test, device):
    """Report the true surface separation for spheres and capsules against a box, a convex hull and a triangle mesh.

    The GJK/MPR path shrinks a sphere or capsule to its core plus a small inflation radius and restores the rest of
    the radius afterwards, so the written separation must equal the geometric surface gap. Each probe sits at a known
    gap from a box face, and from a convex hull and a triangle mesh of the same box: deep enough that its core
    overlaps the target (MPR), penetrating, touching, and separated within the contact gap. Off a box edge, a probe
    just inside the summed contact gap must be admitted and one just beyond it rejected. The tolerance is far below
    the inflation radius, so restoring the whole radius instead of the remainder fails. A sphere-only model runs the
    lean post-processor (``post_process_minkowski_only``); a capsule selects the full one.
    """
    rigid_gap = 0.002
    summed_gap = 2.0 * rigid_gap
    outside = ("edge", summed_gap + 5.0e-5)
    placements = (
        ("face", -1.05e-2),  # 0.6 mm of core overlap for the 10 mm probe radius
        ("face", -2.0e-4),
        ("face", 0.0),
        ("face", 3.0e-4),
        ("edge", summed_gap - 1.0e-4),
        outside,
    )
    solids = (("box", "hull"), placements)
    surface = (("mesh",), placements[1:])  # a triangle mesh has no interior to hold the deep probe's centre
    for probes, (targets, at) in itertools.product((("sphere",), ("sphere", "capsule")), (solids, surface)):
        with test.subTest(probes=probes, targets=targets):
            rows, cases = _rounded_convex_separations(probes, at, device, rigid_gap, targets)
            for probe, target, placement, gap, separation, _normal_z in rows:
                msg = f"{probe} vs {target} {placement} at gap {gap}"
                test.assertNotEqual((placement, gap), outside, f"{msg}: admitted beyond the summed contact gap")
                # MPR's own error reaches about 2 um (a sphere deep in the hull): a tenth of the inflation radius
                # still separates it from the radius-restore error
                test.assertAlmostEqual(separation, gap, delta=1.0e-5, msg=msg)
            seen = {row[:4] for row in rows}
            test.assertEqual(seen, {case for case in cases if case[2:] != outside}, "every admitted probe must contact")


add_function_test(
    TestCollisionPipeline,
    "test_rounded_convex_contact_separation",
    test_rounded_convex_contact_separation,
    devices=get_test_devices(),
)


def test_rounded_heightfield_contact_separation(test, device):
    """Recover the vertical surface gap from rounded-probe contacts on heightfield triangle faces and edges.

    The same GJK/MPR radius restore as against convex shapes: a sphere and a capsule lying flat sit penetrating,
    touching, and separated within and beyond the summed contact gap above a flat heightfield.
    Project each contact's core distance onto Z to account for inclined triangle-edge normals. The resulting gap
    must match the placement to well below the inflation radius, and the probe beyond the summed gap must be rejected.
    """
    rigid_gap = 0.002
    summed_gap = 2.0 * rigid_gap
    outside = ("face", summed_gap + 5.0e-5)
    placements = (("face", -2.0e-4), ("face", 0.0), ("face", 3.0e-4), ("face", summed_gap - 1.0e-4), outside)
    rows, cases = _rounded_convex_separations(("sphere", "capsule"), placements, device, rigid_gap, ("heightfield",))
    for probe, target, placement, gap, separation, normal_z in rows:
        msg = f"{probe} vs {target} at gap {gap}"
        test.assertNotEqual((placement, gap), outside, f"{msg}: admitted beyond the summed contact gap")
        # Edge contacts need not have vertical normals. The sphere center and flat capsule axis are radius + gap
        # above the terrain, so projecting the core distance (separation + radius) onto Z recovers that height.
        vertical_gap = abs(normal_z) * (separation + _ROUNDED_PROBE_RADIUS) - _ROUNDED_PROBE_RADIUS
        test.assertAlmostEqual(vertical_gap, gap, delta=2.0e-5, msg=msg)
    seen = {row[:4] for row in rows}
    test.assertEqual(seen, {case for case in cases if case[2:] != outside}, "every admitted probe must contact")


add_function_test(
    TestCollisionPipeline,
    "test_rounded_heightfield_contact_separation",
    test_rounded_heightfield_contact_separation,
    devices=get_test_devices(),
)


def test_rigid_contact_normal_sphere_sphere(test, device, broad_phase: str):
    """Verify rigid_contact_normal on four sphere-pair scenarios.

    All spheres have radius 0.5 and a per-shape gap of 0.05 (summed gap = 0.1).
    The four pairs are spaced along the Y axis so they don't interact:

    * Pair 0 - **overlap**: centers 0.6 apart  (penetration = -0.4)
    * Pair 1 - **exact touch**: centers 1.0 apart  (penetration = 0.0)
    * Pair 2 - **within gap**: centers 1.08 apart  (separation 0.08 < summed gap 0.1)
    * Pair 3 - **separated**: centers 1.5 apart  (well outside gap, no contact)

    For every contact produced the test checks:
    1. Normal is unit length.
    2. Normal points from shape 0 toward shape 1 (A-to-B convention).
    3. Contact midpoint lies between the two sphere centers.

    Pair 3 must produce zero contacts.
    """
    with wp.ScopedDevice(device):
        radius = 0.5
        gap = 0.05

        pair_half_dists = [0.3, 0.5, 0.54, 0.75]
        y_offsets = [0.0, 3.0, 6.0, 9.0]
        expect_contact = [True, True, True, False]

        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        builder.rigid_gap = gap

        positions = []
        for half_dist, y in zip(pair_half_dists, y_offsets, strict=True):
            pa = wp.vec3(-half_dist, y, 0.0)
            pb = wp.vec3(half_dist, y, 0.0)
            positions.append(pa)
            positions.append(pb)

            ba = builder.add_body(xform=wp.transform(pa))
            builder.add_shape_sphere(body=ba, radius=radius)
            bb = builder.add_body(xform=wp.transform(pb))
            builder.add_shape_sphere(body=bb, radius=radius)

        model = builder.finalize(device=device)
        state = model.state()

        pipeline = newton.CollisionPipeline(model, broad_phase=broad_phase)
        contacts = pipeline.contacts()
        pipeline.collide(state, contacts)

        count = contacts.rigid_contact_count.numpy()[0]
        normals = contacts.rigid_contact_normal.numpy()[:count]
        shape0s = contacts.rigid_contact_shape0.numpy()[:count]
        shape1s = contacts.rigid_contact_shape1.numpy()[:count]
        point0s = contacts.rigid_contact_point0.numpy()[:count]
        point1s = contacts.rigid_contact_point1.numpy()[:count]

        positions_np = np.array(positions, dtype=np.float32)

        expected_contacting_pairs = sum(expect_contact)
        contacts_per_pair: dict[int, list[int]] = {p: [] for p in range(4)}
        for i in range(count):
            s0 = int(shape0s[i])
            pair_idx = s0 // 2
            contacts_per_pair[pair_idx].append(i)

        pairs_with_contacts = sum(1 for c in contacts_per_pair.values() if c)
        test.assertEqual(
            pairs_with_contacts,
            expected_contacting_pairs,
            f"Expected exactly {expected_contacting_pairs} pairs with contacts, got {pairs_with_contacts}",
        )

        for pair_idx in range(4):
            pair_contacts = contacts_per_pair[pair_idx]
            label = f"pair {pair_idx} (half_dist={pair_half_dists[pair_idx]})"

            if not expect_contact[pair_idx]:
                test.assertEqual(len(pair_contacts), 0, f"{label}: expected no contacts but got {len(pair_contacts)}")
                continue

            test.assertGreater(len(pair_contacts), 0, f"{label}: expected at least one contact")

            for i in pair_contacts:
                normal = normals[i]
                s0 = int(shape0s[i])
                s1 = int(shape1s[i])

                normal_len = np.linalg.norm(normal)
                test.assertAlmostEqual(
                    normal_len,
                    1.0,
                    places=3,
                    msg=f"{label} contact {i}: normal must be unit length (got {normal_len})",
                )

                center_a = positions_np[s0]
                center_b = positions_np[s1]
                expected_dir = center_b - center_a
                expected_dir = expected_dir / np.linalg.norm(expected_dir)

                dot = np.dot(normal, expected_dir)
                test.assertGreater(
                    dot,
                    0.95,
                    f"{label} contact {i}: normal must point from shape {s0} toward shape {s1} "
                    f"(dot={dot:.4f}, normal={normal}, expected_dir={expected_dir})",
                )

                # point0/point1 are in body-local frames; transform to world
                p0_world = point0s[i] + center_a
                p1_world = point1s[i] + center_b
                midpoint = (p0_world + p1_world) / 2.0
                lo = min(center_a[0], center_b[0])
                hi = max(center_a[0], center_b[0])
                test.assertTrue(
                    lo - 1e-3 <= midpoint[0] <= hi + 1e-3,
                    f"{label} contact {i}: midpoint x={midpoint[0]:.4f} should lie between "
                    f"center x=[{lo:.4f}, {hi:.4f}]",
                )


for bp_name in ("explicit", "nxn", "sap", "tree"):
    add_function_test(
        TestRigidContactNormal,
        f"test_rigid_contact_normal_sphere_sphere_{bp_name}",
        test_rigid_contact_normal_sphere_sphere,
        devices=devices,
        broad_phase=bp_name,
    )


def _quat_to_rotation_matrix(quaternion):
    """Convert an xyzw quaternion to a NumPy rotation matrix."""
    quaternion = np.asarray([quaternion[i] for i in range(4)], dtype=np.float64)
    quaternion /= np.linalg.norm(quaternion)
    x, y, z, w = quaternion
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ]
    )


def _assert_box_face_manifold(test, contacts, poses_and_sizes):
    """Validate the complete four-corner contact contract for two stacked boxes."""
    count = int(contacts.rigid_contact_count.numpy()[0])
    test.assertEqual(count, 4, f"Expected 4 face-corner contacts, got {count}")

    shape0 = contacts.rigid_contact_shape0.numpy()[:count]
    shape1 = contacts.rigid_contact_shape1.numpy()[:count]
    points0 = contacts.rigid_contact_point0.numpy()[:count]
    points1 = contacts.rigid_contact_point1.numpy()[:count]
    normals = contacts.rigid_contact_normal.numpy()[:count]

    np.testing.assert_array_equal(shape0, np.zeros(count, dtype=np.int32))
    np.testing.assert_array_equal(shape1, np.ones(count, dtype=np.int32))

    position0, orientation0, half_extents0 = poses_and_sizes[0]
    position1, orientation1, half_extents1 = poses_and_sizes[1]
    position0 = np.asarray([position0[i] for i in range(3)], dtype=np.float64)
    position1 = np.asarray([position1[i] for i in range(3)], dtype=np.float64)
    half_extents0 = np.asarray([half_extents0[i] for i in range(3)], dtype=np.float64)
    half_extents1 = np.asarray([half_extents1[i] for i in range(3)], dtype=np.float64)
    rotation0 = _quat_to_rotation_matrix(orientation0)
    rotation1 = _quat_to_rotation_matrix(orientation1)

    tangent_half_extents = np.minimum(half_extents0, half_extents1)
    expected_point0 = np.array(
        [
            [-tangent_half_extents[0], half_extents0[1], -tangent_half_extents[2]],
            [-tangent_half_extents[0], half_extents0[1], tangent_half_extents[2]],
            [tangent_half_extents[0], half_extents0[1], -tangent_half_extents[2]],
            [tangent_half_extents[0], half_extents0[1], tangent_half_extents[2]],
        ]
    )
    expected_point1 = expected_point0.copy()
    expected_point1[:, 1] = -half_extents1[1]

    tangent_points0 = np.round(points0[:, (0, 2)], decimals=5)
    tangent_points1 = np.round(points1[:, (0, 2)], decimals=5)
    order0 = np.lexsort((tangent_points0[:, 1], tangent_points0[:, 0]))
    order1 = np.lexsort((tangent_points1[:, 1], tangent_points1[:, 0]))
    np.testing.assert_allclose(points0[order0], expected_point0, atol=2.0e-5)
    np.testing.assert_allclose(points1[order1], expected_point1, atol=2.0e-5)
    np.testing.assert_allclose(points0[:, (0, 2)], points1[:, (0, 2)], atol=2.0e-5)

    np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.0, atol=1.0e-6)
    np.testing.assert_allclose(normals, np.tile([0.0, 1.0, 0.0], (count, 1)), atol=1.0e-5)

    points0_world = points0 @ rotation0.T + position0
    points1_world = points1 @ rotation1.T + position1
    actual_separation = np.sum((points1_world - points0_world) * normals, axis=1)
    support0 = np.abs(normals @ rotation0) @ half_extents0
    support1 = np.abs(normals @ rotation1) @ half_extents1
    expected_separation = (normals @ (position1 - position0)) - support0 - support1
    np.testing.assert_allclose(actual_separation, expected_separation, atol=2.0e-5)
    test.assertTrue(np.all(actual_separation <= 0.0), f"Expected overlapping witnesses, got {actual_separation}")


def test_box_box_quaternion_perturbation(test, device, broad_phase: str):
    """Verify box-box contacts are correct under tiny quaternion perturbation.

    Two identical cubes are placed face-to-face with a non-trivial base
    rotation (30 deg around X) and a tiny quaternion perturbation (~1e-14)
    in the second box only. Without the support-map deadband fix this
    produces 1 invalid contact instead of 4 face-corner contacts, with an
    out-of-bounds body-frame point and a wrong world-frame normal.

    Regression test for issue #2024 / #2430.
    """
    with wp.ScopedDevice(device):
        half = 0.495
        q_clean = wp.quat(0.2588233343021173, 0.0, 0.0, 0.9659246769912934)
        q_noisy = wp.quat(0.2588233343021173, -2.27e-14, 9.25e-15, 0.9659246769912934)

        y, z = 6.680443286895752, 4.4285125732421875

        builder = newton.ModelBuilder()
        b0 = builder.add_body(xform=wp.transform(p=wp.vec3(half, y, z), q=q_clean))
        builder.add_shape_box(body=b0, hx=half, hy=half, hz=half)

        b1 = builder.add_body(xform=wp.transform(p=wp.vec3(-half, y, z), q=q_noisy))
        builder.add_shape_box(body=b1, hx=half, hy=half, hz=half)

        model = builder.finalize(device=device)
        state = model.state()

        pipeline = newton.CollisionPipeline(model, broad_phase=broad_phase)
        contacts = pipeline.contacts()
        pipeline.collide(state, contacts)

        cc = int(contacts.rigid_contact_count.numpy()[0])
        points0 = contacts.rigid_contact_point0.numpy()[:cc]
        normals = contacts.rigid_contact_normal.numpy()[:cc]

        test.assertEqual(cc, 4, f"Expected 4 face-corner contacts, got {cc}")

        for i in range(cc):
            pt = points0[i]
            n = normals[i]
            for j in range(3):
                test.assertLessEqual(
                    abs(pt[j]),
                    half * 1.01,
                    f"Contact {i} body-frame point[{j}] = {pt[j]:.4f} outside half-extent {half}",
                )
            test.assertAlmostEqual(
                abs(n[0]),
                1.0,
                places=2,
                msg=f"Contact {i} normal = [{n[0]:.4f}, {n[1]:.4f}, {n[2]:.4f}], expected [+-1, 0, 0]",
            )


for bp_name in ("explicit", "nxn", "sap"):
    add_function_test(
        TestRigidContactNormal,
        f"test_box_box_quaternion_perturbation_{bp_name}",
        test_box_box_quaternion_perturbation,
        devices=devices,
        broad_phase=bp_name,
    )


def test_box_box_solver_drift_manifold(test, device, broad_phase: str):
    """Preserve a face manifold under sub-microradian solver drift.

    The transforms capture two adjacent boxes immediately before an aligned
    XPBD stack lost its four-point manifold and collapsed.
    """
    with wp.ScopedDevice(device):
        poses_and_sizes = (
            (
                wp.vec3(2.22675084e-7, 2.49728513, -9.83917175e-7),
                wp.quat(-8.44083345e-8, -1.98136689e-8, 3.19972909e-10, 1.0),
                wp.vec3(0.5, 0.5, 0.5),
            ),
            (
                wp.vec3(3.51331039e-7, 3.49677420, -1.27835642e-6),
                wp.quat(-8.78333211e-8, -2.35374653e-8, -7.91500110e-9, 1.0),
                wp.vec3(0.5, 0.5, 0.5),
            ),
        )

        builder = newton.ModelBuilder()
        for position, orientation, half_extents in poses_and_sizes:
            body = builder.add_body(xform=wp.transform(position, orientation))
            builder.add_shape_box(body=body, hx=half_extents[0], hy=half_extents[1], hz=half_extents[2])

        model = builder.finalize(device=device)
        pipeline = newton.CollisionPipeline(model, broad_phase=broad_phase)
        contacts = pipeline.contacts()
        pipeline.collide(model.state(), contacts)

        _assert_box_face_manifold(test, contacts, poses_and_sizes)


for bp_name in ("explicit", "nxn", "sap"):
    add_function_test(
        TestRigidContactNormal,
        f"test_box_box_solver_drift_manifold_{bp_name}",
        test_box_box_solver_drift_manifold,
        devices=devices,
        broad_phase=bp_name,
    )


def test_unequal_box_box_solver_drift_manifold(test, device, broad_phase: str):
    """Preserve a face manifold between unequal boxes under solver drift.

    The transforms capture an initially aligned XPBD stack at the substep where
    its four-point manifold collapsed to one tilted contact and catapulted the
    upper box.
    """
    with wp.ScopedDevice(device):
        poses_and_sizes = (
            (
                wp.vec3(3.7335610e-9, 4.9998292e-1, 3.5263259e-8),
                wp.quat(-2.1688921e-8, -5.7160970e-10, -2.0992164e-10, 1.0),
                wp.vec3(1.0, 0.5, 1.0),
            ),
            (
                wp.vec3(6.4867449e-9, 1.4999746, 9.9460351e-8),
                wp.quat(-2.5269783e-8, 6.4437003e-8, 3.1298550e-9, 1.0),
                wp.vec3(0.5, 0.5, 0.5),
            ),
        )

        builder = newton.ModelBuilder()
        for position, orientation, half_extents in poses_and_sizes:
            body = builder.add_body(xform=wp.transform(position, orientation))
            builder.add_shape_box(body=body, hx=half_extents[0], hy=half_extents[1], hz=half_extents[2])

        model = builder.finalize(device=device)
        pipeline = newton.CollisionPipeline(model, broad_phase=broad_phase)
        contacts = pipeline.contacts()
        pipeline.collide(model.state(), contacts)

        _assert_box_face_manifold(test, contacts, poses_and_sizes)


for bp_name in ("explicit", "nxn", "sap"):
    add_function_test(
        TestRigidContactNormal,
        f"test_unequal_box_box_solver_drift_manifold_{bp_name}",
        test_unequal_box_box_solver_drift_manifold,
        devices=devices,
        broad_phase=bp_name,
    )


# ============================================================================
# Particle-Shape (Soft) Contact Tests
# ============================================================================
# These tests verify that particle-shape contacts are correctly generated
# by both collision pipelines.


class TestParticleShapeContacts(unittest.TestCase):
    def _assert_pairs_valid(self, model, pipeline):
        # Pairs are a world-compatible superset over all particles/shapes; ACTIVE / COLLIDE_PARTICLES
        # are filtered dynamically in create_soft_contacts, so only world compatibility is asserted.
        pw = model.particle_world.numpy()
        sw = model.shape_world.numpy()
        for p, s in pipeline.soft_rigid_contact_pairs.numpy():
            self.assertTrue(pw[p] == sw[s] or pw[p] < 0 or sw[s] < 0, f"cross-world pair ({p}, {s})")

    def test_soft_rigid_pairs_multi_world_isolated(self):
        sub = newton.ModelBuilder()
        sub.add_shape_sphere(body=-1, radius=1.0)
        sub.add_particle(pos=wp.vec3(0.0, 0.0, 0.0), vel=wp.vec3(0.0, 0.0, 0.0), mass=1.0)
        builder = newton.ModelBuilder()
        builder.add_world(sub)
        builder.add_world(sub)
        model = builder.finalize(device="cpu")
        pipeline = newton.CollisionPipeline(model, broad_phase="nxn")

        # Two worlds, each one active particle x one particle-colliding shape; no cross-world pairs.
        self.assertEqual(pipeline.soft_contact_pair_count, 2)
        self._assert_pairs_valid(model, pipeline)

    def test_soft_contacts_respect_active_and_collide_flags(self):
        # Pairs are a world-compatible superset (flags are not baked in); create_soft_contacts applies
        # ACTIVE / COLLIDE_PARTICLES dynamically, so only the active particle x the particle-colliding
        # shape actually produces a contact.
        builder = newton.ModelBuilder()
        builder.add_ground_plane()  # collides with particles (default)
        builder.add_shape_sphere(body=-1, radius=1.0, cfg=newton.ModelBuilder.ShapeConfig(has_particle_collision=False))
        builder.add_particle(pos=wp.vec3(0.0, 0.0, 0.05), vel=wp.vec3(0.0, 0.0, 0.0), mass=1.0)  # active
        builder.add_particle(pos=wp.vec3(0.1, 0.0, 0.05), vel=wp.vec3(0.0, 0.0, 0.0), mass=1.0, flags=0)  # inactive
        model = builder.finalize(device="cpu")
        pipeline = newton.CollisionPipeline(model, broad_phase="nxn")
        contacts = pipeline.contacts()

        # 2 particles x 2 shapes, all in the global world -> 4 candidate pairs regardless of flags.
        self.assertEqual(pipeline.soft_contact_pair_count, 4)
        self._assert_pairs_valid(model, pipeline)

        pipeline.collide(model.state(), contacts)
        # Only (active particle, particle-colliding ground) survives the dynamic flag checks.
        self.assertEqual(contacts.soft_contact_count.numpy()[0], 1)

    def test_soft_contacts_track_runtime_flag_changes(self):
        # Regression: pairs are precomputed once, so a particle activated *after* the pipeline is built
        # must still produce a contact (flags are filtered dynamically, not baked into the pair list).
        builder = newton.ModelBuilder()
        builder.add_ground_plane()
        builder.add_particle(pos=wp.vec3(0.0, 0.0, 0.05), vel=wp.vec3(0.0, 0.0, 0.0), mass=1.0, flags=0)  # inactive
        model = builder.finalize(device="cpu")
        pipeline = newton.CollisionPipeline(model, broad_phase="nxn")
        contacts = pipeline.contacts()

        # The candidate pair is cached even though the particle is inactive at construction.
        self.assertEqual(pipeline.soft_contact_pair_count, 1)
        pipeline.collide(model.state(), contacts)
        self.assertEqual(contacts.soft_contact_count.numpy()[0], 0)

        # Activate the particle at runtime -> the contact appears without rebuilding the pipeline.
        flags = model.particle_flags.numpy()
        flags[0] = int(ParticleFlags.ACTIVE)
        model.particle_flags.assign(flags)
        pipeline.collide(model.state(), contacts)
        self.assertEqual(contacts.soft_contact_count.numpy()[0], 1)

    def test_soft_contact_capacity_defaults_to_pair_count(self):
        builder = newton.ModelBuilder()
        builder.add_ground_plane()
        builder.add_cloth_grid(
            pos=wp.vec3(-0.5, -0.5, 0.05),
            rot=wp.quat_identity(),
            vel=wp.vec3(0.0, 0.0, 0.0),
            dim_x=2,
            dim_y=2,
            cell_x=0.2,
            cell_y=0.2,
            mass=0.1,
        )
        model = builder.finalize(device="cpu")

        pipeline = newton.CollisionPipeline(model, broad_phase="nxn")
        contacts = pipeline.contacts()

        self.assertEqual(pipeline.soft_contact_max, pipeline.soft_contact_pair_count)
        self.assertEqual(contacts.soft_contact_max, pipeline.soft_contact_pair_count)

    def test_soft_contact_explicit_capacity_is_respected(self):
        builder = newton.ModelBuilder()
        builder.add_ground_plane()
        builder.add_particle(pos=wp.vec3(0.0, 0.0, 0.05), vel=wp.vec3(0.0, 0.0, 0.0), mass=1.0)
        model = builder.finalize(device="cpu")

        pipeline = newton.CollisionPipeline(model, broad_phase="nxn", soft_contact_max=1)

        self.assertEqual(pipeline.soft_contact_pair_count, 1)
        self.assertEqual(pipeline.soft_contact_max, 1)

    def test_soft_contact_explicit_capacity_overflow_still_counts_candidates(self):
        """Count both candidates when direct emission or ordered gathering fills the buffer."""
        builder = newton.ModelBuilder()
        builder.add_ground_plane()
        builder.add_particle(pos=wp.vec3(0.0, 0.0, 0.05), vel=wp.vec3(0.0, 0.0, 0.0), mass=1.0)
        builder.add_particle(pos=wp.vec3(0.1, 0.0, 0.05), vel=wp.vec3(0.0, 0.0, 0.0), mass=1.0)
        model = builder.finalize(device="cpu")

        state = model.state()
        for mode in (wp.DeterministicMode.NOT_GUARANTEED, wp.DeterministicMode.RUN_TO_RUN):
            with self.subTest(mode=mode):
                pipeline = newton.CollisionPipeline(model, broad_phase="nxn", soft_contact_max=1, deterministic=mode)
                contacts = pipeline.contacts()
                pipeline.collide(state, contacts)

                self.assertEqual(pipeline.soft_contact_pair_count, 2)
                self.assertEqual(contacts.soft_contact_max, 1)
                self.assertEqual(contacts.soft_contact_count.numpy()[0], 2)
                if mode == wp.DeterministicMode.RUN_TO_RUN:
                    np.testing.assert_array_equal(contacts.soft_contact_particle.numpy(), [0])
                    np.testing.assert_array_equal(contacts.soft_contact_tids.numpy(), [0, -1])

    def test_soft_contacts_skip_cross_world_shape_particle_pairs(self):
        particle_builder = newton.ModelBuilder()
        particle_builder.add_particle(pos=wp.vec3(0.0, 0.0, 0.0), vel=wp.vec3(0.0, 0.0, 0.0), mass=1.0)

        shape_builder = newton.ModelBuilder()
        shape_builder.add_shape_sphere(body=-1, radius=1.0)

        builder = newton.ModelBuilder()
        builder.add_world(particle_builder)
        builder.add_world(shape_builder)
        model = builder.finalize(device="cpu")

        pipeline = newton.CollisionPipeline(model)
        contacts = pipeline.contacts()
        pipeline.collide(model.state(), contacts)

        self.assertEqual(pipeline.soft_contact_pair_count, 0)
        self.assertEqual(contacts.soft_contact_count.numpy()[0], 0)

    def test_global_shape_contacts_particles_in_all_worlds(self):
        particle_builder = newton.ModelBuilder()
        particle_builder.add_particle(pos=wp.vec3(0.0, 0.0, 0.05), vel=wp.vec3(0.0, 0.0, 0.0), mass=1.0)

        builder = newton.ModelBuilder()
        builder.add_ground_plane()
        builder.add_world(particle_builder)
        builder.add_world(particle_builder)
        model = builder.finalize(device="cpu")

        pipeline = newton.CollisionPipeline(model)
        contacts = pipeline.contacts()
        pipeline.collide(model.state(), contacts)

        self.assertEqual(pipeline.soft_contact_pair_count, 2)
        self.assertEqual(contacts.soft_contact_count.numpy()[0], 2)

    def test_particle_shape_pair_count_matches_built_pairs(self):
        """Verify the offset-only pair count matches the materialized particle-shape pair list.

        ``_count_soft_particle_rigid_contact_pairs`` derives its result from the CSR world offsets
        alone, so it must agree exactly with what ``_build_soft_particle_rigid_contact_pairs`` emits.
        """

        def add_entities(builder, shapes, particles, z):
            for i in range(shapes):
                builder.add_shape_sphere(
                    body=-1, xform=wp.transform(wp.vec3(float(i), 0.0, z), wp.quat_identity()), radius=0.1
                )
            for i in range(particles):
                builder.add_particle(pos=wp.vec3(0.0, float(i), z), vel=wp.vec3(0.0, 0.0, 0.0), mass=1.0)

        # (label, per-world (shapes, particles), head globals (shapes, particles), tail globals).
        cases = [
            ("single world", [(1, 1)], (0, 0), (0, 0)),
            ("ragged worlds", [(1, 3), (4, 1), (2, 5)], (0, 0), (0, 0)),
            ("zero-particle world", [(2, 0), (1, 3)], (0, 0), (0, 0)),
            ("zero-shape world", [(0, 4), (2, 2)], (0, 0), (0, 0)),
            ("head globals only", [(1, 2), (3, 1)], (2, 3), (0, 0)),
            ("tail globals only", [(1, 2), (3, 1)], (0, 0), (2, 3)),
            ("head and tail globals", [(1, 2), (3, 1)], (2, 3), (1, 2)),
            ("no worlds, all globals collapse into the head", [], (2, 3), (1, 2)),
        ]
        for label, worlds, head, tail in cases:
            builder = newton.ModelBuilder()
            add_entities(builder, *head, 5.0)  # Global head range.
            for shapes, particles in worlds:
                sub = newton.ModelBuilder()
                add_entities(sub, shapes, particles, 0.0)
                builder.add_world(sub)
            add_entities(builder, *tail, 6.0)  # Global tail range.
            model = builder.finalize(device="cpu")

            self.assertEqual(
                _count_soft_particle_rigid_contact_pairs(model),
                len(_build_soft_particle_rigid_contact_pairs(model)),
                label,
            )


class TestContactCountEstimator(unittest.TestCase):
    def test_supplied_pairs_keep_their_locality_budget_without_collision_flags(self):
        """Budget every endpoint of a supplied pair array, also on shapes whose collision flags are off."""
        builder = newton.ModelBuilder()
        no_collision = builder.ShapeConfig(has_shape_collision=False)
        for i in range(60):
            body = builder.add_body(xform=wp.transform(wp.vec3(i * 0.001, 0.0, 0.0), wp.quat_identity()))
            builder.add_shape_sphere(body, radius=0.1, cfg=no_collision)
        model = builder.finalize(device="cpu")
        model.shape_contact_pairs = wp.array(list(itertools.combinations(range(60), 2)), dtype=wp.vec2i, device="cpu")
        pipeline = newton.CollisionPipeline(model, broad_phase="explicit")
        contacts = pipeline.contacts()
        pipeline.collide(model.state(), contacts)
        count = int(contacts.rigid_contact_count.numpy()[0])
        self.assertGreater(count, 1000)
        self.assertGreaterEqual(contacts.rigid_contact_max, count)
        for source in (model, ModelView(model, "explicit")):
            with self.subTest(source=type(source).__name__):
                self.assertGreaterEqual(_estimate_rigid_contact_max(source), count)

    def test_supplied_pairs_budget_noncolliding_mesh_variants(self):
        """Budget a supplied pair at the mesh cap when its row can later hold a non-colliding mesh variant."""
        ground = _flat_mesh(8)
        variants = []
        for use_mesh in (False, True):
            variant = newton.ModelBuilder()
            body = variant.add_body(mass=1.0, inertia=wp.diag(wp.vec3(1.0)))
            cfg = variant.ShapeConfig(has_shape_collision=False, density=0.0)
            if use_mesh:
                variant.add_shape_mesh(body, mesh=ground, cfg=cfg)
            else:
                variant.add_shape_box(body, hx=1.0, hy=1.0, hz=0.001, cfg=cfg)
            variants.append(variant)
        builder = newton.ModelBuilder()
        pairs, ground_bodies = [], []
        for _ in range(32):
            builder.begin_world()
            body = builder.add_body(mass=1.0, inertia=wp.diag(wp.vec3(1.0)))
            builder.add_body_variants(body, variants, initial=0)
            ground_bodies.append(body)
            plate = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.019), wp.quat_identity()))
            pairs.append((builder.body_shapes[body][0], builder.add_shape_box(plate, hx=0.9, hy=0.9, hz=0.02)))
            builder.end_world()
        model = builder.finalize(device="cpu")
        model.shape_contact_pairs = wp.array(pairs, dtype=wp.vec2i, device="cpu")
        pipeline = newton.CollisionPipeline(model, broad_phase="explicit")
        contacts = pipeline.contacts()
        model.select_body_variants(
            wp.array(np.ones(len(ground_bodies)), dtype=wp.int32, device="cpu"),
            bodies=wp.array(ground_bodies, dtype=wp.int32, device="cpu"),
        )
        pipeline.collide(model.state(), contacts)
        count = int(contacts.rigid_contact_count.numpy()[0])
        self.assertGreater(count, 2 * 32 * 40)
        self.assertLessEqual(count, contacts.rigid_contact_max)

    @staticmethod
    def _make_single_box_model():
        """Build a minimal model that exercises automatic contact sizing."""
        builder = newton.ModelBuilder()
        builder.add_shape_box(body=-1)
        return builder.finalize(device="cpu")

    def test_large_automatic_estimate_warns(self):
        """Warn when automatic contact sizing exceeds the memory threshold."""
        model = self._make_single_box_model()

        with mock.patch("newton._src.sim.collide._RIGID_CONTACT_LARGE_BUFFER_BYTES", 1):
            with self.assertWarnsRegex(
                newton.NewtonWarning,
                r"1,000 rigid contact slots.*0\.1 MiB.*world count: 1.*colliding shapes: 1 primitives"
                r".*precomputed contact pairs: 0.*selected estimate: minimum.*rigid_contact_max",
            ):
                CollisionPipeline(model)

    def test_explicit_contact_capacity_does_not_warn(self):
        """Keep explicitly selected contact capacities silent."""
        for source in ("argument", "model"):
            with self.subTest(source=source):
                model = self._make_single_box_model()
                kwargs = {}
                if source == "argument":
                    kwargs["rigid_contact_max"] = 4321
                else:
                    model.rigid_contact_max = 4321

                with mock.patch("newton._src.sim.collide._RIGID_CONTACT_LARGE_BUFFER_BYTES", 1):
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always")
                        pipeline = CollisionPipeline(model, **kwargs)

                large_buffer_warnings = [warning for warning in caught if "rigid contact slots" in str(warning.message)]
                self.assertEqual(large_buffer_warnings, [])
                self.assertEqual(pipeline.rigid_contact_max, 4321)

    def test_visual_only_meshes_do_not_inflate_estimate(self):
        """Visual meshes should not affect rigid contact capacity estimates."""
        model = newton.Model()
        model.world_count = 1

        shape_type = np.array(
            [int(GeoType.BOX)] * 4 + [int(GeoType.MESH)] * 100,
            dtype=np.int32,
        )
        shape_world = np.zeros(len(shape_type), dtype=np.int32)
        shape_flags = np.array(
            [int(ShapeFlags.COLLIDE_SHAPES)] * 4 + [int(ShapeFlags.VISIBLE)] * 100,
            dtype=np.int32,
        )

        model.shape_type = wp.array(shape_type, dtype=wp.int32)
        model.shape_world = wp.array(shape_world, dtype=wp.int32)
        model.shape_flags = wp.array(shape_flags, dtype=wp.int32)

        estimate = _estimate_rigid_contact_max(model)
        self.assertEqual(estimate, 1000)

    def test_neighbor_heuristic_weights_meshes(self):
        """Without contact pairs, the neighbor heuristic weights mesh shapes by their per-pair budget."""
        model = newton.Model()
        model.world_count = 1

        # 4 primitives (CPP=5), 3 meshes (CPP=40), 2 planes, all in world 0.
        # non-plane: (4*20*5 + 3*20*40) // 2 = (400 + 2400) // 2 = 1400
        # weighted_plane_cpp: (4*5 + 3*40) // 7 = 140 // 7 = 20
        # plane (per-world): 2*7 pairs * 20 = 280
        # heuristic = 1680
        shape_type = np.array(
            [int(GeoType.BOX)] * 4 + [int(GeoType.MESH)] * 3 + [int(GeoType.PLANE)] * 2,
            dtype=np.int32,
        )
        shape_world = np.zeros(len(shape_type), dtype=np.int32)

        model.shape_type = wp.array(shape_type, dtype=wp.int32)
        model.shape_world = wp.array(shape_world, dtype=wp.int32)

        self.assertEqual(_estimate_rigid_contact_max(model), 1680)

    def test_world_aware_plane_estimate(self):
        """Per-world plane computation avoids quadratic cross-world overcount."""
        model = newton.Model()
        model.world_count = 4

        # 4 worlds, each with 10 boxes (CPP=5) and 10 planes.
        # non-plane: (40*20*5) // 2 = 2000
        # weighted_plane_cpp: (40*5) // 40 = 5
        # plane (per-world): 4*(10*10) pairs * 5 = 2000
        # total = 4000
        shape_type = np.array(
            ([int(GeoType.BOX)] * 10 + [int(GeoType.PLANE)] * 10) * 4,
            dtype=np.int32,
        )
        shape_world = np.repeat(np.arange(4, dtype=np.int32), 20)

        model.shape_type = wp.array(shape_type, dtype=wp.int32)
        model.shape_world = wp.array(shape_world, dtype=wp.int32)

        estimate = _estimate_rigid_contact_max(model)
        self.assertEqual(estimate, 4000)

    @classmethod
    def _build_multi_world_scene(
        cls, num_worlds: int, boxes_per_world: int, mesh_per_world: bool = False
    ) -> newton.Model:
        """Global ground plane + ``num_worlds`` worlds of free-body boxes (and optionally one colliding mesh)."""
        builder = newton.ModelBuilder()
        builder.add_ground_plane()
        for _ in range(num_worlds):
            builder.begin_world()
            for i in range(boxes_per_world):
                b = builder.add_body(xform=wp.transform(wp.vec3(0.5 * float(i), 0.0, 0.5), wp.quat_identity()))
                builder.add_shape_box(body=b, hx=0.1, hy=0.1, hz=0.1)
            if mesh_per_world:
                b = builder.add_body(xform=wp.transform(wp.vec3(-1.0, 0.0, 0.5), wp.quat_identity()))
                builder.add_shape_mesh(body=b, mesh=newton.Mesh.create_box(0.1, 0.1, 0.1))
            builder.end_world()
        return builder.finalize(device="cpu")

    @classmethod
    def _build_box_scene(cls, num_boxes: int, mesh_mode: str | None = None) -> newton.Model:
        """Ground plane + ``num_boxes`` free-body boxes, optionally plus a mesh shape.

        mesh_mode:
            None         -- no mesh shape
            "colliding"  -- mesh shape that participates in collision
            "visual"     -- mesh shape with has_shape_collision=False (render-only)
        """
        builder = newton.ModelBuilder()
        builder.add_ground_plane()
        for i in range(num_boxes):
            b = builder.add_body(xform=wp.transform(wp.vec3(0.5 * float(i), 0.0, 0.5), wp.quat_identity()))
            builder.add_shape_box(body=b, hx=0.1, hy=0.1, hz=0.1)
        if mesh_mode is not None:
            cfg = None
            if mesh_mode == "visual":
                cfg = newton.ModelBuilder.ShapeConfig(has_shape_collision=False)
            b = builder.add_body(xform=wp.transform(wp.vec3(-1.0, 0.0, 0.5), wp.quat_identity()))
            builder.add_shape_mesh(body=b, mesh=newton.Mesh.create_box(0.1, 0.1, 0.1), cfg=cfg)
        return builder.finalize(device="cpu")

    def test_pair_aware_sum_of_budgets(self):
        """For sparse multi-world scenes the estimate is the exact per-pair budget sum."""
        model = self._build_multi_world_scene(num_worlds=100, boxes_per_world=2)
        # Per world: 1 box-box + 2 plane-box pairs = 3 pairs, all convex.
        self.assertEqual(model.shape_contact_pair_count, 300)
        # Locality cap (plane pairs full + 200 boxes * 20 neighbors * 5 // 2)
        # is far larger, so the provable pair sum binds.
        self.assertEqual(_estimate_rigid_contact_max(model), 300 * _CONVEX_PAIR_MAX_CONTACTS)

    def test_pair_aware_mesh_pair_budget(self):
        """Mesh-involved pairs are budgeted with the contact-reduction per-pair cap."""
        model = self._build_multi_world_scene(num_worlds=50, boxes_per_world=2, mesh_per_world=True)
        # Per world: 1 box-box + 2 plane-box (convex) + 2 mesh-box + 1 plane-mesh (mesh) = 6 pairs.
        self.assertEqual(model.shape_contact_pair_count, 300)
        expected = 50 * (3 * _CONVEX_PAIR_MAX_CONTACTS + 3 * _MESH_PAIR_MAX_CONTACTS)
        self.assertEqual(_estimate_rigid_contact_max(model), expected)

    def test_locality_cap_binds_for_dense_single_world(self):
        """Dense single-world pair graphs are capped by the spatial-locality estimate."""
        model = self._build_box_scene(num_boxes=25)
        # Pair sum: C(25,2)=300 box-box + 25 plane-box = 325 pairs * 5 = 1625.
        self.assertEqual(model.shape_contact_pair_count, 325)
        # Locality cap: plane pairs keep their budget (25 * 5) and the 25 boxes
        # are budgeted for 20 simultaneous neighbors each (halved per pair):
        # 125 + 25 * 5 * 20 // 2 = 1375 < 1625, so the cap binds.
        plane_term = 25 * _CONVEX_PAIR_MAX_CONTACTS
        locality = 25 * _CONVEX_PAIR_MAX_CONTACTS * 20 // 2
        self.assertEqual(_estimate_rigid_contact_max(model), plane_term + locality)

    def test_visual_mesh_does_not_inflate_estimate(self):
        """A non-colliding (visual-only) mesh shape must not change the estimate."""
        model_plain = self._build_box_scene(num_boxes=25)
        model_visual = self._build_box_scene(num_boxes=25, mesh_mode="visual")
        # The visual mesh adds a shape but no contact pairs.
        self.assertEqual(model_visual.shape_count, model_plain.shape_count + 1)
        self.assertEqual(model_visual.shape_contact_pair_count, model_plain.shape_contact_pair_count)
        self.assertEqual(
            _estimate_rigid_contact_max(model_visual),
            _estimate_rigid_contact_max(model_plain),
        )

    def test_hydroelastic_pair_budget(self):
        """Hydro-hydro pairs get the anchor-augmented per-pair budget."""
        model = self._build_multi_world_scene(num_worlds=50, boxes_per_world=2)
        flags = model.shape_flags.numpy()
        flags |= int(ShapeFlags.HYDROELASTIC)
        model.shape_flags = wp.array(flags, dtype=wp.int32, device=model.device)
        # All 150 pairs become hydro-hydro: budgeted at MAX_CONTACTS_PER_PAIR
        # plus one anchor contact per normal bin; the locality cap (which also
        # uses the hydro budget per shape) stays larger, so the sum binds.
        self.assertEqual(_estimate_rigid_contact_max(model), 150 * _HYDRO_PAIR_MAX_CONTACTS)

    def test_minimum_allocation_floor(self):
        """Small pair sums are floored at the 1000-contact minimum allocation."""
        model = self._build_box_scene(num_boxes=2)
        # 2 boxes + plane: 3 pairs * 5 = 15 -> floored to 1000.
        self.assertEqual(_estimate_rigid_contact_max(model), 1000)

    def test_upper_bound_per_world(self):
        """The per-world bound applies the pair caps and the locality cap to each world."""
        builder = newton.ModelBuilder()
        for num_boxes in (25, 2):
            builder.begin_world()
            for i in range(num_boxes):
                b = builder.add_body(xform=wp.transform(wp.vec3(0.5 * float(i), 0.0, 0.5), wp.quat_identity()))
                builder.add_shape_box(body=b, hx=0.1, hy=0.1, hz=0.1)
            builder.end_world()
        builder.add_ground_plane()
        model = builder.finalize(device="cpu")

        # World 0 is capped by locality as in the single-world case; world 1 keeps its 3 pair caps.
        dense = 25 * _CONVEX_PAIR_MAX_CONTACTS + 25 * _CONVEX_PAIR_MAX_CONTACTS * 20 // 2
        sparse = 3 * _CONVEX_PAIR_MAX_CONTACTS
        bound = _estimate_rigid_contact_upper_bound_per_world(model)
        np.testing.assert_array_equal(bound, [0, dense, sparse])

        # The global minimum of the pipeline estimate is at least the sum of the per-world minima.
        self.assertLessEqual(int(bound.sum()), _estimate_rigid_contact_max(model))

    def test_upper_bound_per_world_folds_globals(self):
        """Folding the global shapes into each world keeps their locality budget for the world's pairs."""
        builder = newton.ModelBuilder()
        for i in range(13):
            xform = wp.transform(wp.vec3(0.3 * float(i), 0.0, 0.0), wp.quat_identity())
            builder.add_shape_box(body=-1, xform=xform, hx=0.1, hy=0.1, hz=0.1)
        builder.begin_world()
        b = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.2), wp.quat_identity()))
        builder.add_shape_box(body=b, hx=0.1, hy=0.1, hz=0.1)
        builder.end_world()
        model = builder.finalize(device="cpu")

        # The local box's 13 pairs with the global boxes exceed its own locality budget of 20 // 2 neighbors.
        pair_caps = 13 * _CONVEX_PAIR_MAX_CONTACTS
        local_budget = _CONVEX_PAIR_MAX_CONTACTS * 20 // 2
        np.testing.assert_array_equal(_estimate_rigid_contact_upper_bound_per_world(model), [0, local_budget])
        np.testing.assert_array_equal(
            _estimate_rigid_contact_upper_bound_per_world(model, fold_globals=True), [pair_caps]
        )


def _flat_mesh(cells: int = 2) -> newton.Mesh:
    xs, ys = np.meshgrid(np.linspace(-1.0, 1.0, cells + 1), np.linspace(-1.0, 1.0, cells + 1))
    vertices = np.stack([xs.ravel(), ys.ravel(), np.zeros(xs.size)], axis=1).astype(np.float32)
    indices = []
    for i in range(cells):
        for j in range(cells):
            a = i * (cells + 1) + j
            indices += [a, a + 1, a + cells + 2, a, a + cells + 2, a + cells + 1]
    return newton.Mesh(vertices, np.array(indices, dtype=np.int32), compute_inertia=False)


class TestTrianglePairCapacityEstimator(unittest.TestCase):
    """Size the triangle-pair and contact-reducer capacity from the model's mesh pairs."""

    @staticmethod
    def _capacity(model, **kwargs):
        # Remove the legacy floor so small scenes expose the per-world budget.
        with mock.patch("newton._src.sim.collide._TRIANGLE_PAIRS_MIN_CAPACITY", 1):
            return CollisionPipeline(model, **kwargs).narrow_phase.max_triangle_pairs

    @staticmethod
    def _boxes(builder, count, z=0.1):
        for k in range(count):
            body = builder.add_body(xform=wp.transform(wp.vec3(0.3 * k, 0.0, z), wp.quat_identity()))
            builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)

    def test_heterogeneous_worlds_sum_per_world_pairs(self):
        """Budget only the worlds that contain meshes, not world_count times the busiest world."""
        builder = newton.ModelBuilder()
        for world in range(4):
            sub = newton.ModelBuilder()
            if world == 0:
                sub.add_shape_mesh(-1, mesh=_flat_mesh())
            else:
                sub.add_shape_box(-1, hx=1.0, hy=1.0, hz=0.01)
            self._boxes(sub, 3)
            builder.add_world(sub)
        model = builder.finalize(device="cpu")

        # World 0 has three mesh-box pairs; the box-only worlds add nothing.
        self.assertEqual(self._capacity(model), 3 * _TRIANGLE_PAIRS_PER_MESH_PAIR)

    def test_world_count_scales_capacity(self):
        """Grow the default with the number of worlds that contain mesh pairs."""
        sub = newton.ModelBuilder()
        sub.add_shape_mesh(-1, mesh=_flat_mesh())
        self._boxes(sub, 3)
        for world_count in (1, 8):
            with self.subTest(world_count=world_count):
                builder = newton.ModelBuilder()
                builder.replicate(sub, world_count)
                model = builder.finalize(device="cpu")
                self.assertEqual(self._capacity(model), world_count * 3 * _TRIANGLE_PAIRS_PER_MESH_PAIR)

    def test_global_mesh_counts_once_per_world(self):
        """Count a global mesh's pairs in each world and global-global pairs once."""
        builder = newton.ModelBuilder()
        builder.add_shape_mesh(-1, mesh=_flat_mesh())
        self._boxes(builder, 1)
        for _ in range(3):
            sub = newton.ModelBuilder()
            self._boxes(sub, 2)
            builder.add_world(sub)
        model = builder.finalize(device="cpu")

        # 3 worlds x 2 mesh-box pairs, plus the global mesh-box pair; global box-box pairs are not mesh pairs.
        self.assertEqual(self._capacity(model), 7 * _TRIANGLE_PAIRS_PER_MESH_PAIR)

    def test_filtered_and_non_colliding_shapes_are_excluded(self):
        """Skip filtered pairs and shapes that do not collide with shapes."""
        builder = newton.ModelBuilder()
        mesh = builder.add_shape_mesh(-1, mesh=_flat_mesh())
        visual = newton.ModelBuilder.ShapeConfig(has_shape_collision=False)
        builder.add_shape_mesh(-1, mesh=_flat_mesh(), cfg=visual)
        self._boxes(builder, 3)
        builder.add_shape_collision_filter_pair(mesh, builder.shape_count - 1)
        model = builder.finalize(device="cpu")

        self.assertEqual(self._capacity(model), 2 * _TRIANGLE_PAIRS_PER_MESH_PAIR)

    def test_neighbor_budget_caps_dense_mesh_worlds(self):
        """Cap all-pairs mesh counts at a fixed number of neighbors per participating shape."""
        builder = newton.ModelBuilder()
        for k in range(20):
            body = builder.add_body(xform=wp.transform(wp.vec3(3.0 * k, 0.0, 0.0), wp.quat_identity()))
            builder.add_shape_mesh(body, mesh=_flat_mesh())
        model = builder.finalize(device="cpu")

        # 190 mesh-mesh pairs, budgeted in aggregate as 20 * 6 / 2 = 60 (a heuristic, not a contact bound).
        self.assertEqual(model.shape_contact_pair_count, 190)
        expected_pairs = 20 * _TRIANGLE_PAIR_NEIGHBORS_PER_SHAPE // 2
        self.assertEqual(self._capacity(model), expected_pairs * _TRIANGLE_PAIRS_PER_MESH_PAIR)

    def test_explicit_capacity_and_floor(self):
        """Keep explicit capacities, the legacy floor, and the deterministic packing limit."""
        builder = newton.ModelBuilder()
        builder.add_shape_mesh(-1, mesh=_flat_mesh())
        self._boxes(builder, 3)
        model = builder.finalize(device="cpu")

        self.assertEqual(CollisionPipeline(model, max_triangle_pairs=4096).narrow_phase.max_triangle_pairs, 4096)
        self.assertEqual(CollisionPipeline(model).narrow_phase.max_triangle_pairs, _TRIANGLE_PAIRS_MIN_CAPACITY)
        with mock.patch("newton._src.sim.collide._TRIANGLE_PAIRS_PER_MESH_PAIR", 1 << 20):
            # Lower the packing limit (16,777,215) to keep the allocation small.
            with mock.patch("newton._src.sim.collide.MAX_DETERMINISTIC_CONTACTS", (1 << 20) - 1):
                with self.assertWarnsRegex(newton.NewtonWarning, "deterministic contact reduction"):
                    pipeline = CollisionPipeline(model, deterministic=wp.DeterministicMode.RUN_TO_RUN)
            self.assertEqual(pipeline.narrow_phase.max_triangle_pairs, (1 << 20) - 1)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", newton.NewtonWarning)
                unreduced = CollisionPipeline(
                    model, deterministic=wp.DeterministicMode.RUN_TO_RUN, reduce_contacts=False
                )
            self.assertEqual(unreduced.narrow_phase.max_triangle_pairs, 3 << 20)
        with self.assertRaises(ValueError):
            CollisionPipeline(model, max_triangle_pairs=0)

    def test_counts_without_stored_pairs_match_pair_list(self):
        """Count NXN/SAP mesh pairs from shape types when the model has no stored pair list."""
        builder = newton.ModelBuilder()
        builder.add_shape_mesh(-1, mesh=_flat_mesh())
        self._boxes(builder, 1)
        for world in range(4):
            sub = newton.ModelBuilder()
            if world % 2 == 0:
                sub.add_shape_mesh(-1, mesh=_flat_mesh())
            self._boxes(sub, 2)
            builder.add_world(sub)
        model = builder.finalize(device="cpu")

        expected = self._capacity(model)
        # Per world: 2 or 3 pairs with the global mesh, plus 2 with a local mesh; global mesh-box once.
        self.assertEqual(expected, (2 * 5 + 2 * 2 + 1) * _TRIANGLE_PAIRS_PER_MESH_PAIR)
        for broad_phase in ("nxn", "sap"):
            with self.subTest(broad_phase=broad_phase):
                model = builder.finalize(device="cpu")
                self.assertEqual(self._capacity(model, broad_phase=broad_phase), expected)
                self.assertIsNone(model._shape_contact_pairs)

    def test_counts_without_stored_pairs_ignore_filters(self):
        """Overcount, never undercount, when filtered pairs cannot be seen without a pair list."""
        builder = newton.ModelBuilder()
        mesh = builder.add_shape_mesh(-1, mesh=_flat_mesh())
        self._boxes(builder, 3)
        builder.add_shape_collision_filter_pair(mesh, builder.shape_count - 1)
        model = builder.finalize(device="cpu")

        with_pairs = self._capacity(model)
        self.assertEqual(with_pairs, 2 * _TRIANGLE_PAIRS_PER_MESH_PAIR)
        for broad_phase in ("nxn", "sap"):
            with self.subTest(broad_phase=broad_phase):
                model = builder.finalize(device="cpu")
                self.assertEqual(self._capacity(model, broad_phase=broad_phase), 3 * _TRIANGLE_PAIRS_PER_MESH_PAIR)
                self.assertIsNone(model._shape_contact_pairs)

    def test_large_automatic_estimate_warns(self):
        """Warn when the automatic estimate needs large buffers, and stay silent for explicit values."""
        builder = newton.ModelBuilder()
        builder.add_shape_mesh(-1, mesh=_flat_mesh())
        self._boxes(builder, 3)
        model = builder.finalize(device="cpu")

        with mock.patch("newton._src.sim.collide._TRIANGLE_PAIRS_LARGE_BUFFER_BYTES", 1):
            with self.assertWarnsRegex(
                newton.NewtonWarning,
                r"max_triangle_pairs=1,000,000.*MiB.*3 budgeted of 3 mesh-routed pairs from shape pairs",
            ):
                CollisionPipeline(model)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                CollisionPipeline(model, max_triangle_pairs=4096)
        self.assertEqual([w for w in caught if "max_triangle_pairs" in str(w.message)], [])


class TestShapePairsMaxScaling(unittest.TestCase):
    """Verify that shape_pairs_max scales linearly with world count, not quadratically."""

    @staticmethod
    def _make_model(num_worlds, shapes_per_world, num_global=0, shape_flags_value=None):
        """Build a minimal Model with the given world/shape layout."""
        total = num_worlds * shapes_per_world + num_global
        world_ids = np.repeat(np.arange(num_worlds, dtype=np.int32), shapes_per_world)
        if num_global > 0:
            world_ids = np.concatenate([world_ids, np.full(num_global, -1, dtype=np.int32)])

        model = newton.Model()
        model.shape_count = total
        model.shape_world = wp.array(world_ids, dtype=wp.int32)

        if shape_flags_value is not None:
            flags = np.full(total, shape_flags_value, dtype=np.int32)
        else:
            flags = np.full(total, int(ShapeFlags.COLLIDE_SHAPES), dtype=np.int32)
        model.shape_flags = wp.array(flags, dtype=wp.int32)
        return model

    def test_generic_convex_pair_lookup_matches_geo_type_layout(self):
        """Keep the generic convex pair lookup indexable by raw shape type and order-independent."""
        self.assertEqual([int(shape_type) for shape_type in GeoType], list(range(len(GeoType))))
        # The explicit-pair gather passes unsorted (type_a, type_b) straight to the table.
        np.testing.assert_array_equal(_GENERIC_CONVEX_PAIR_LOOKUP, _GENERIC_CONVEX_PAIR_LOOKUP.T)

    def test_mask_pair_bounds_respect_world_segments(self):
        """Count selected pair categories across local and global world segments."""
        model = self._make_model(num_worlds=2, shapes_per_world=2, num_global=2)
        same_mask = np.array([True, False, True, False, True, True])
        first_mask = np.array([True, False, True, False, True, False])
        second_mask = np.array([False, True, False, True, False, True])

        self.assertEqual(_compute_per_world_mask_pair_max(model, same_mask), 7)
        self.assertEqual(_compute_per_world_mask_pair_max(model, first_mask, second_mask), 9)

    def test_pair_bounds_match_segment_enumeration(self):
        """Preserve sparse worlds, disabled shapes, globals and overlapping masks."""
        worlds = np.array([-1, 7, 0, 7, 1000000, 0, -1, 9], dtype=np.int32)
        colliding = np.array([True, True, True, False, True, False, True, False])
        model = newton.Model()
        model.shape_count = len(worlds)
        model.shape_world = wp.array(worlds, dtype=wp.int32, device="cpu")
        model.shape_flags = wp.array(
            colliding.astype(np.int32) * int(ShapeFlags.COLLIDE_SHAPES), dtype=wp.int32, device="cpu"
        )
        segments = [np.flatnonzero(worlds == -1)]
        for world in sorted(set(worlds[colliding]) - {-1}):
            segments.append(np.flatnonzero((worlds == -1) | (worlds == world)))
        expected = sum(
            sum(colliding[i] and colliding[j] for k, i in enumerate(segment) for j in segment[k + 1 :])
            for segment in segments
        )
        self.assertEqual(_compute_per_world_shape_pairs_max(model), expected)
        masks = (colliding, np.arange(len(worlds)) % 2 == 0, np.ones(len(worlds), dtype=bool))
        for first in masks:
            for second in masks:
                # Count directed category matches, removing self pairs and
                # counting overlapping-category pairs only once.
                pairs = set()
                for segment_id, segment in enumerate(segments):
                    for i in segment:
                        for j in segment:
                            if i != j and first[i] and second[j]:
                                pairs.add((segment_id, min(i, j), max(i, j)))
                self.assertEqual(_compute_per_world_mask_pair_max(model, first, second), len(pairs))

    def test_pair_bounds_empty_global_and_large_segments(self):
        """Handle empty and global-only scenes and counts larger than int32."""
        for worlds in ([], [-1], [-1, -1, -1], [0] * 70000):
            with self.subTest(shape_count=len(worlds)):
                model = newton.Model()
                model.shape_count = len(worlds)
                model.shape_world = wp.array(worlds, dtype=wp.int32, device="cpu")
                mask = np.ones(len(worlds), dtype=bool)
                expected = len(worlds) * (len(worlds) - 1) // 2
                self.assertEqual(_compute_per_world_shape_pairs_max(model), expected)
                self.assertEqual(_compute_per_world_mask_pair_max(model, mask), expected)

    def test_generic_convex_work_estimate_counts_only_routed_pairs(self):
        """Count only world-compatible pairs routed to generic convex collision."""
        model = self._make_model(num_worlds=2, shapes_per_world=4)
        model.shape_type = wp.array(
            [int(GeoType.CONVEX_MESH), int(GeoType.CONVEX_MESH), int(GeoType.SPHERE), int(GeoType.SPHERE)] * 2,
            dtype=wp.int32,
        )

        has_generic_convex_pairs, estimate = _compute_generic_convex_pair_stats(
            model,
            broad_phase_mode="sap",
            shape_pairs_filtered=None,
            candidate_pair_work_estimate=12,
        )

        self.assertTrue(has_generic_convex_pairs)
        # Each world contributes one hull-hull and four hull-sphere pairs;
        # sphere-sphere collision uses the analytic path.
        self.assertEqual(estimate, 10)

    def test_lean_split_threshold_covers_crossover_workload(self):
        """Split the lean convex path at the 56-world benchmark crossover."""
        model = self._make_model(num_worlds=56, shapes_per_world=32)
        model.shape_type = wp.full(model.shape_count, int(GeoType.CONVEX_MESH), dtype=wp.int32)

        has_generic_convex_pairs, estimate = _compute_generic_convex_pair_stats(
            model,
            broad_phase_mode="sap",
            shape_pairs_filtered=None,
            candidate_pair_work_estimate=100_000,
        )

        self.assertTrue(has_generic_convex_pairs)
        self.assertEqual(estimate, 27_776)
        self.assertGreaterEqual(estimate, _SPLIT_GJK_MPR_LEAN_PAIR_COUNT_THRESHOLD)

    def test_explicit_generic_convex_work_estimate_uses_routed_pairs(self):
        """Count exact generic convex routes for explicit broad phase pairs."""
        model = self._make_model(num_worlds=1, shapes_per_world=4)
        model.shape_type = wp.array(
            [int(GeoType.CONVEX_MESH), int(GeoType.BOX), int(GeoType.SPHERE), int(GeoType.SPHERE)],
            dtype=wp.int32,
        )
        cases = (
            ("hull-box route", [[0, 1], [1, 2], [2, 3]], True, 1),
            ("analytic only", [[1, 2], [2, 3]], False, 0),
            ("no pairs", [], False, 0),
        )

        for name, pairs, expected_has_pairs, expected_estimate in cases:
            with self.subTest(name):
                pairs_np = np.array(pairs, dtype=np.int32).reshape(-1, 2)
                has_generic_convex_pairs, estimate = _compute_generic_convex_pair_stats(
                    model,
                    broad_phase_mode="explicit",
                    shape_pairs_filtered=wp.array(pairs_np, dtype=wp.vec2i),
                    candidate_pair_work_estimate=3,
                )

                self.assertEqual(has_generic_convex_pairs, expected_has_pairs)
                self.assertEqual(estimate, expected_estimate)

    def test_explicit_pipeline_skips_per_world_pair_bound(self):
        """Use explicit pair counts without computing an unused per-world bound."""
        world = newton.ModelBuilder()
        for _ in range(2):
            world.add_shape_box(body=world.add_body())
        builder = newton.ModelBuilder()
        builder.add_world(world)
        builder.add_world(world)
        model = builder.finalize(device="cpu")
        cases = (
            ("cross-world pairs", [[0, 2], [0, 3], [1, 2], [1, 3]], 4),
            ("empty pairs", [], 0),
            ("model pairs", None, 2),
        )

        for name, pairs, expected_count in cases:
            with (
                self.subTest(name),
                mock.patch(
                    "newton._src.sim.collide._compute_per_world_shape_pairs_max",
                    side_effect=AssertionError("explicit pairs already provide their own bound"),
                ),
                mock.patch("newton._src.sim.collide._PipelineNarrowPhase", wraps=_PipelineNarrowPhase) as narrow_phase,
            ):
                shape_pairs = (
                    wp.array(np.array(pairs, dtype=np.int32).reshape(-1, 2), dtype=wp.vec2i, device="cpu")
                    if pairs is not None
                    else None
                )
                pipeline = newton.CollisionPipeline(model, broad_phase="explicit", shape_pairs_filtered=shape_pairs)

                self.assertEqual(pipeline.shape_pairs_max, expected_count)
                self.assertEqual(pipeline.narrow_phase.max_candidate_pairs, expected_count)
                self.assertEqual(narrow_phase.call_args.kwargs["candidate_pair_work_estimate"], expected_count)

    def test_explicit_generic_convex_work_estimate_vectorizes_pair_classification(self):
        """Classify explicit generic convex pairs without a Python pair loop."""
        model = self._make_model(num_worlds=1, shapes_per_world=7)
        shape_types = np.array(
            [
                int(GeoType.CONVEX_MESH),
                int(GeoType.BOX),
                int(GeoType.SPHERE),
                int(GeoType.SPHERE),
                int(GeoType.MESH),
                int(GeoType.PLANE),
                int(GeoType.CAPSULE),
            ],
            dtype=np.int32,
        )
        model.shape_type = wp.array(shape_types, dtype=wp.int32)
        shape_pairs_np = np.array([[0, 1], [1, 6], [2, 3], [4, 0], [5, 6]], dtype=np.int32)
        shape_pairs = wp.array(shape_pairs_np, dtype=wp.vec2i)
        pair_types = shape_types[shape_pairs_np]

        np.testing.assert_array_equal(
            _GENERIC_CONVEX_PAIR_LOOKUP[pair_types[:, 0], pair_types[:, 1]],
            [True, True, False, False, False],
        )

        with mock.patch(
            "newton._src.sim.collide._pair_requires_generic_convex_narrow_phase",
            side_effect=AssertionError("explicit pair classification must be vectorized"),
        ):
            has_generic_convex_pairs, estimate = _compute_generic_convex_pair_stats(
                model,
                broad_phase_mode="explicit",
                shape_pairs_filtered=shape_pairs,
                candidate_pair_work_estimate=len(shape_pairs_np),
            )

        self.assertTrue(has_generic_convex_pairs)
        self.assertEqual(estimate, 2)

    def test_mesh_work_buffers_use_category_bounds(self):
        """Size mesh work buffers from exact routed shape categories."""
        builder = newton.ModelBuilder()
        mesh = newton.Mesh.create_box(0.1, 0.1, 0.1)
        for x in (-0.5, 0.5):
            body = builder.add_body(xform=wp.transform(wp.vec3(x, 0.0, 0.0)))
            builder.add_shape_mesh(body, mesh=mesh)
        for x in range(6):
            body = builder.add_body(xform=wp.transform(wp.vec3(float(x), 2.0, 0.0)))
            builder.add_shape_box(body)
        builder.add_ground_plane()
        model = builder.finalize()
        pipeline = newton.CollisionPipeline(model, broad_phase="nxn", reduce_contacts=True)
        narrow_phase = pipeline.narrow_phase

        self.assertEqual(narrow_phase.max_mesh_mesh_pairs, 1)
        self.assertEqual(narrow_phase.shape_pairs_mesh_mesh.shape[0], 1)
        self.assertEqual(narrow_phase.mesh_mesh_block_offsets.shape[0], 2)
        self.assertEqual(narrow_phase.max_mesh_plane_pairs, 2)
        self.assertEqual(narrow_phase.shape_pairs_mesh_plane.shape[0], 2)
        self.assertEqual(narrow_phase.mesh_plane_block_offsets.shape[0], 3)

    def test_explicit_mesh_convex_omits_unrelated_mesh_stages(self):
        """Omit mesh-mesh and mesh-plane stages for explicit mesh-convex pairs."""
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        mesh_body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.0)))
        builder.add_shape_mesh(mesh_body, mesh=newton.Mesh.create_box(0.5, 0.5, 0.5))
        box_body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.9)))
        builder.add_shape_box(box_body, hx=0.5, hy=0.5, hz=0.5)
        model = builder.finalize(device="cpu")
        shape_pairs = wp.array(np.array([[0, 1]], dtype=np.int32), dtype=wp.vec2i, device="cpu")
        pipeline = newton.CollisionPipeline(
            model,
            broad_phase="explicit",
            shape_pairs_filtered=shape_pairs,
            reduce_contacts=True,
        )
        contacts = pipeline.contacts()

        self.assertEqual(pipeline.narrow_phase.max_mesh_mesh_pairs, 0)
        self.assertEqual(pipeline.narrow_phase.max_mesh_plane_pairs, 0)
        pipeline.collide(model.state(), contacts)
        self.assertGreater(int(contacts.rigid_contact_count.numpy()[0]), 0)

    def test_explicit_nonmesh_pairs_skip_mesh_stage_classification(self):
        """Read explicit pairs only for generic convex classification when mesh stages are absent."""
        for geometry in ("box", "convex", "heightfield"):
            with self.subTest(geometry=geometry):
                builder = newton.ModelBuilder()
                builder.add_shape_box(body=builder.add_body())
                if geometry == "box":
                    builder.add_shape_box(body=builder.add_body())
                elif geometry == "convex":
                    builder.add_shape_convex_hull(body=builder.add_body(), mesh=newton.Mesh.create_box(0.5, 0.5, 0.5))
                else:
                    builder.add_shape_heightfield(
                        heightfield=newton.Heightfield(
                            data=np.zeros((3, 3), dtype=np.float32),
                            nrow=3,
                            ncol=3,
                            hx=1.0,
                            hy=1.0,
                            min_z=0.0,
                            max_z=0.0,
                        )
                    )
                model = builder.finalize(device="cpu")
                shape_pairs = wp.array([[0, 1]], dtype=wp.vec2i, device="cpu")
                with mock.patch.object(shape_pairs, "numpy", wraps=shape_pairs.numpy) as read_pairs:
                    pipeline = newton.CollisionPipeline(model, broad_phase="explicit", shape_pairs_filtered=shape_pairs)

                self.assertEqual(read_pairs.call_count, 1)
                self.assertEqual(pipeline.narrow_phase.max_mesh_mesh_pairs, 0)
                self.assertEqual(pipeline.narrow_phase.max_mesh_plane_pairs, 0)
                self.assertEqual(pipeline.narrow_phase.has_generic_convex_pairs, geometry != "heightfield")

    def test_stages_skip_shapes_outside_every_contact_pair(self):
        """Skip mesh and heightfield stages for shapes that can never reach the narrow phase."""
        heightfield = newton.Heightfield(
            data=np.zeros((3, 3), dtype=np.float32), nrow=3, ncol=3, hx=1.0, hy=1.0, min_z=0.0, max_z=0.0
        )
        cases = (
            # A colliding mesh filtered against the only shape it could touch is in no contact pair.
            ("filtered_mesh", "explicit"),
            # A heightfield without shape collision is in no contact pair in any broad phase.
            ("visual_heightfield", "explicit"),
            ("visual_heightfield", "nxn"),
            ("visual_heightfield", "sap"),
        )
        for scene, broad_phase in cases:
            with self.subTest(scene=scene, broad_phase=broad_phase):
                builder = newton.ModelBuilder()
                builder.add_ground_plane()
                box_body = builder.add_body(xform=wp.transform(wp.vec3(3.0, 0.0, 0.09)))
                builder.add_shape_box(box_body, hx=0.1, hy=0.1, hz=0.1)
                if scene == "filtered_mesh":
                    mesh_body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 2.0)))
                    mesh = builder.add_shape_mesh(mesh_body, mesh=newton.Mesh.create_box(0.5, 0.5, 0.5))
                    builder.add_shape_collision_filter_pair(mesh, 0)
                    builder.add_shape_collision_filter_pair(mesh, 1)
                else:
                    builder.add_shape_heightfield(
                        heightfield=heightfield, cfg=newton.ModelBuilder.ShapeConfig(has_shape_collision=False)
                    )
                model = builder.finalize(device="cpu")
                self.assertEqual(model.shape_contact_pair_count, 1)

                pipeline = newton.CollisionPipeline(model, broad_phase=broad_phase)
                narrow_phase = pipeline.narrow_phase
                self.assertFalse(narrow_phase.has_meshes)
                self.assertFalse(narrow_phase.has_heightfields)
                self.assertIsNone(narrow_phase.mesh_triangle_contacts_kernel)
                self.assertIsNone(narrow_phase.triangle_pairs)

                contacts = pipeline.contacts()
                pipeline.collide(model.state(), contacts)
                self.assertGreater(int(contacts.rigid_contact_count.numpy()[0]), 0)

    def test_absent_texture_sdfs_skip_shape_iteration(self):
        """Skip per-shape texture classification when no texture SDF storage exists."""

        class NonIterableIndices(np.ndarray):
            def __iter__(self):
                raise AssertionError("absent texture SDFs need no per-shape iteration")

        builder = newton.ModelBuilder()
        builder.add_shape_box(body=builder.add_body())
        model = builder.finalize(device="cpu")
        shape_sdf_index = model._shape_sdf_index.numpy().view(NonIterableIndices)
        for textures in (None, []):
            with (
                self.subTest(textures=textures),
                mock.patch.object(model, "_texture_sdf_coarse_textures", textures),
                mock.patch.object(model._shape_sdf_index, "numpy", return_value=shape_sdf_index),
            ):
                pipeline = newton.CollisionPipeline(model, broad_phase="explicit")
                self.assertFalse(pipeline.narrow_phase.mesh_sdf_texture_only)

    def test_explicit_mesh_plane_keeps_required_stage(self):
        """Keep the mesh-plane stage for explicit mesh-infinite-plane pairs."""
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        mesh_body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.25)))
        builder.add_shape_mesh(mesh_body, mesh=newton.Mesh.create_box(0.5, 0.5, 0.5))
        builder.add_ground_plane()
        model = builder.finalize(device="cpu")
        shape_pairs = wp.array(np.array([[0, 1]], dtype=np.int32), dtype=wp.vec2i, device="cpu")
        pipeline = newton.CollisionPipeline(
            model,
            broad_phase="explicit",
            shape_pairs_filtered=shape_pairs,
            reduce_contacts=True,
        )
        contacts = pipeline.contacts()

        self.assertEqual(pipeline.narrow_phase.max_mesh_mesh_pairs, 0)
        self.assertEqual(pipeline.narrow_phase.max_mesh_plane_pairs, 1)
        pipeline.collide(model.state(), contacts)
        self.assertGreater(int(contacts.rigid_contact_count.numpy()[0]), 0)

    def test_mesh_plane_contact_admission_is_translation_invariant(self):
        """Keep shallow separation and penetration at a translated, rotated plane."""
        rotation = wp.quat_from_axis_angle(wp.normalize(wp.vec3(1.0, 2.0, 3.0)), 0.7)
        box = newton.Mesh.create_box(0.25, 0.25, 0.1, duplicate_vertices=False)
        cfg = newton.ModelBuilder.ShapeConfig(gap=0.0, margin=0.0)
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        pairs = []
        for position in (wp.vec3(0.0), wp.vec3(32768.0, -32768.0, 32768.0)):
            pose = wp.transform(position, rotation)
            plane = builder.add_shape_plane(xform=pose, width=0.0, length=0.0, cfg=cfg)
            for height in (0.1002, 0.0998):
                vertices = box.vertices.copy()
                vertices[:, 2] += height
                mesh = newton.Mesh(vertices, box.indices)
                shape = builder.add_shape_mesh(builder.add_body(xform=pose), mesh=mesh, cfg=cfg)
                pairs.append((shape, plane))
        model = builder.finalize(device="cpu")
        shape_pairs = wp.array(pairs, dtype=wp.vec2i, device="cpu")
        for reduce_contacts in (False, True):
            with self.subTest(reduce_contacts=reduce_contacts):
                pipeline = newton.CollisionPipeline(
                    model, broad_phase="explicit", shape_pairs_filtered=shape_pairs, reduce_contacts=reduce_contacts
                )
                contacts = pipeline.contacts()
                pipeline.collide(model.state(), contacts)
                count = int(contacts.rigid_contact_count.numpy()[0])
                a = contacts.rigid_contact_shape0.numpy()[:count]
                b = contacts.rigid_contact_shape1.numpy()[:count]
                for i, (mesh_shape, _plane) in enumerate(pairs):
                    rows = np.count_nonzero((a == mesh_shape) | (b == mesh_shape))
                    self.assertEqual(rows, 4 if i % 2 else 0, f"pair {i}")

    def test_explicit_cross_world_mesh_pair_uses_explicit_bound(self):
        """Keep explicit cross-world mesh pairs in mesh work buffers."""
        world = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        world.add_shape_mesh(body=world.add_body(), mesh=newton.Mesh.create_box(0.5, 0.5, 0.5))
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        builder.add_world(world)
        builder.add_world(world)
        model = builder.finalize(device="cpu")
        shape_pairs = wp.array(np.array([[0, 1]], dtype=np.int32), dtype=wp.vec2i, device="cpu")

        for reduce_contacts in (False, True):
            with self.subTest(reduce_contacts=reduce_contacts):
                pipeline = newton.CollisionPipeline(
                    model,
                    broad_phase="explicit",
                    shape_pairs_filtered=shape_pairs,
                    reduce_contacts=reduce_contacts,
                )
                contacts = pipeline.contacts()

                self.assertEqual(pipeline.narrow_phase.max_mesh_mesh_pairs, 1)
                # A mesh-only pipeline still needs reducer capacity, but can skip
                # the mesh-versus-convex triangle buffer and its kernels.
                self.assertIsNone(pipeline.narrow_phase.triangle_pairs)
                pipeline.collide(model.state(), contacts)
                self.assertGreater(int(contacts.rigid_contact_count.numpy()[0]), 0)

    def test_finite_plane_pair_keeps_generic_convex_stage(self):
        """Preserve finite-plane intersections and reject hulls beyond the plane edges."""
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        builder.add_shape_plane(body=-1, width=1.0, length=1.0)
        kinematic_body = builder.add_body(
            xform=wp.transform(
                wp.vec3(0.0, 0.0, 0.0),
                wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), np.pi / 2.0),
            ),
            is_kinematic=True,
        )
        builder.add_shape_plane(
            body=kinematic_body,
            width=1.0,
            length=1.0,
        )
        hull_body = builder.add_body(xform=wp.transform(wp.vec3(2.0, 0.0, 0.05)))
        hull_shape = builder.add_shape_convex_hull(hull_body, mesh=newton.Mesh.create_box(0.1))
        model = builder.finalize(device="cpu")
        shape_pairs = wp.array(np.array([[0, 1], [0, hull_shape]], dtype=np.int32), dtype=wp.vec2i, device="cpu")
        pipeline = newton.CollisionPipeline(
            model,
            broad_phase="explicit",
            shape_pairs_filtered=shape_pairs,
            include_static_kinematic_pairs=True,
        )
        contacts = pipeline.contacts()

        self.assertTrue(pipeline.narrow_phase.has_generic_convex_pairs)
        state = model.state()
        pipeline.collide(state, contacts)
        count = int(contacts.rigid_contact_count.numpy()[0])
        self.assertGreater(count, 0)
        self.assertNotIn(hull_shape, contacts.rigid_contact_shape1.numpy()[:count])

        poses = state.body_q.numpy()
        poses[hull_body, 0] = 0.25
        state.body_q.assign(poses)
        pipeline.collide(state, contacts)
        count = int(contacts.rigid_contact_count.numpy()[0])
        self.assertIn(hull_shape, contacts.rigid_contact_shape1.numpy()[:count])

    def test_zero_capacity_mesh_stages_preserve_mesh_convex_contacts(self):
        """Keep mesh-convex contacts when unrelated mesh stages have zero capacity."""
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        mesh_body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()))
        builder.add_shape_mesh(mesh_body, mesh=newton.Mesh.create_box(0.5, 0.5, 0.5))
        box_body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.9), wp.quat_identity()))
        builder.add_shape_box(box_body, hx=0.5, hy=0.5, hz=0.5)
        model = builder.finalize()
        state = model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state)
        pipeline = newton.CollisionPipeline(model, broad_phase="nxn", reduce_contacts=True)
        contacts = pipeline.contacts()

        self.assertEqual(pipeline.narrow_phase.max_mesh_mesh_pairs, 0)
        self.assertEqual(pipeline.narrow_phase.max_mesh_plane_pairs, 0)
        pipeline.collide(state, contacts)
        self.assertGreater(int(contacts.rigid_contact_count.numpy()[0]), 0)

    def test_nonuniform_world_shape_counts(self):
        """Sum candidate bounds from each world actual shape count."""
        world_ids = np.array([0, 0, 1, 1, 1, 1, 1, 3, -1, -1], dtype=np.int32)
        model = newton.Model()
        model.shape_count = len(world_ids)
        model.shape_world = wp.array(world_ids, dtype=wp.int32)
        model.shape_flags = wp.full(
            len(world_ids),
            int(ShapeFlags.COLLIDE_SHAPES),
            dtype=wp.int32,
        )

        # Local counts 2, 5, and 1 each include two global shapes; the
        # dedicated global segment contributes one additional pair.
        self.assertEqual(_compute_per_world_shape_pairs_max(model), 6 + 21 + 3 + 1)

    def test_single_world_matches_global_formula(self):
        """Single world should give the same result as the naive N*(N-1)/2."""
        model = self._make_model(num_worlds=1, shapes_per_world=20)
        result = _compute_per_world_shape_pairs_max(model)
        self.assertEqual(result, 20 * 19 // 2)

    def test_multi_world_scales_linearly(self):
        """Doubling worlds should roughly double shape_pairs_max, not quadruple it."""
        model_w1 = self._make_model(num_worlds=1, shapes_per_world=20)
        model_w2 = self._make_model(num_worlds=2, shapes_per_world=20)
        model_w4 = self._make_model(num_worlds=4, shapes_per_world=20)

        pairs_w1 = _compute_per_world_shape_pairs_max(model_w1)
        pairs_w2 = _compute_per_world_shape_pairs_max(model_w2)
        pairs_w4 = _compute_per_world_shape_pairs_max(model_w4)

        self.assertEqual(pairs_w1, 190)
        self.assertEqual(pairs_w2, 2 * 190)
        self.assertEqual(pairs_w4, 4 * 190)

    def test_many_worlds_no_quadratic_blowup(self):
        """At 256 worlds the per-world sum must be far below the global N^2 formula."""
        num_worlds = 256
        spw = 10
        model = self._make_model(num_worlds=num_worlds, shapes_per_world=spw)
        result = _compute_per_world_shape_pairs_max(model)

        per_world_expected = num_worlds * (spw * (spw - 1) // 2)
        global_n = num_worlds * spw
        global_quadratic = global_n * (global_n - 1) // 2

        self.assertEqual(result, per_world_expected)
        self.assertLess(result, global_quadratic / 100, "shape_pairs_max must not scale quadratically with world count")

    def test_global_shapes_included_per_world(self):
        """Global shapes (world=-1) are added to each world's segment."""
        model = self._make_model(num_worlds=2, shapes_per_world=3, num_global=1)
        result = _compute_per_world_shape_pairs_max(model)
        # Each world: 3 local + 1 global = 4 shapes -> 6 pairs
        # Dedicated -1 segment: 1 shape -> 0 pairs
        self.assertEqual(result, 2 * 6)

    def test_global_shapes_dedicated_segment(self):
        """Multiple global shapes get their own dedicated segment."""
        model = self._make_model(num_worlds=2, shapes_per_world=3, num_global=2)
        result = _compute_per_world_shape_pairs_max(model)
        # Each world: 3 + 2 = 5 -> 10 pairs. Dedicated: 2 -> 1 pair.
        self.assertEqual(result, 2 * 10 + 1)

    def test_no_shapes(self):
        model = newton.Model()
        model.shape_count = 0
        model.shape_world = None
        self.assertEqual(_compute_per_world_shape_pairs_max(model), 0)

    def test_pipeline_buffer_size_scales_linearly(self):
        """End-to-end: CollisionPipeline buffers must not explode with many worlds."""
        num_worlds = 64
        spw = 5

        robot_builder = newton.ModelBuilder()
        for _ in range(spw):
            b = robot_builder.add_body()
            robot_builder.add_shape_box(body=b, hx=0.1, hy=0.1, hz=0.1)

        builder = newton.ModelBuilder()
        for _ in range(num_worlds):
            builder.add_world(robot_builder)

        model = builder.finalize()

        for bp_mode in ("nxn", "sap"):
            pipeline = newton.CollisionPipeline(model, broad_phase=bp_mode)

            global_n = model.shape_count
            global_quadratic = global_n * (global_n - 1) // 2
            per_world_linear = num_worlds * (spw * (spw - 1) // 2)

            self.assertEqual(
                pipeline.shape_pairs_max,
                per_world_linear,
                f"broad_phase={bp_mode}: shape_pairs_max should scale linearly",
            )
            self.assertLess(
                pipeline.shape_pairs_max,
                global_quadratic / 10,
                f"broad_phase={bp_mode}: shape_pairs_max must not be quadratic",
            )

    def test_visual_only_mesh_does_not_enable_mesh_narrow_phase(self):
        """Visual meshes should not opt the pipeline into mesh contact kernels."""
        builder = newton.ModelBuilder()
        body_a = builder.add_body(xform=wp.transform(wp.vec3(-1.0, 0.0, 0.0), wp.quat_identity()))
        body_b = builder.add_body(xform=wp.transform(wp.vec3(1.0, 0.0, 0.0), wp.quat_identity()))
        builder.add_shape_box(body=body_a, hx=0.1, hy=0.1, hz=0.1)
        builder.add_shape_box(body=body_b, hx=0.1, hy=0.1, hz=0.1)

        visual_cfg = newton.ModelBuilder.ShapeConfig(
            density=0.0,
            has_shape_collision=False,
            has_particle_collision=False,
            is_visible=True,
        )
        visual_mesh = newton.Mesh.create_box(
            0.2,
            0.2,
            0.2,
            duplicate_vertices=False,
            compute_normals=False,
            compute_uvs=False,
            compute_inertia=False,
        )
        builder.add_shape_mesh(body=body_a, mesh=visual_mesh, cfg=visual_cfg)

        model = builder.finalize()
        pipeline = newton.CollisionPipeline(model, broad_phase="sap")

        self.assertFalse(pipeline.narrow_phase.has_meshes)


def test_particle_shape_contacts(test, device, shape_type: GeoType):
    """
    Test that particle-shape contacts are correctly generated.

    Creates a cloth grid (particles) above a shape and verifies that
    soft contacts are generated when the particles are within contact margin.
    """
    with wp.ScopedDevice(device):
        builder = newton.ModelBuilder()

        # Add a shape for particles to collide with
        if shape_type == GeoType.PLANE:
            builder.add_ground_plane()
        elif shape_type == GeoType.BOX:
            builder.add_shape_box(
                body=-1,  # static shape
                xform=wp.transform(wp.vec3(0.0, 0.0, -0.5), wp.quat_identity()),
                hx=2.0,
                hy=2.0,
                hz=0.5,
            )
        elif shape_type == GeoType.SPHERE:
            builder.add_shape_sphere(
                body=-1,
                xform=wp.transform(wp.vec3(0.0, 0.0, -1.0), wp.quat_identity()),
                radius=1.0,
            )

        # Add cloth grid (particles) slightly above the shape
        # Position them within the soft contact margin
        particle_z = 0.05  # Just above ground plane at z=0
        soft_contact_gap = 0.1
        builder.add_cloth_grid(
            pos=wp.vec3(-0.5, -0.5, particle_z),
            rot=wp.quat_identity(),
            vel=wp.vec3(0.0, 0.0, 0.0),
            dim_x=5,
            dim_y=5,
            cell_x=0.2,
            cell_y=0.2,
            mass=0.1,
        )

        model = builder.finalize(device=device)

        # Create collision pipeline
        collision_pipeline = newton.CollisionPipeline(
            model,
            broad_phase="nxn",
            soft_contact_gap=soft_contact_gap,
        )

        state = model.state()

        # Run collision detection
        contacts = collision_pipeline.contacts()
        collision_pipeline.collide(state, contacts)

        # Verify soft contacts were generated
        soft_count = contacts.soft_contact_count.numpy()[0]

        # All particles should be within contact margin of the shape
        # For a 6x6 grid (dim+1), that's 36 particles
        expected_particle_count = 36
        test.assertEqual(model.particle_count, expected_particle_count, f"Expected {expected_particle_count} particles")

        # Each particle should generate a contact with the shape
        test.assertGreater(
            soft_count,
            0,
            f"Expected soft contacts to be generated (got {soft_count})",
        )

        # Verify contact data is valid
        if soft_count > 0:
            contact_particles = contacts.soft_contact_particle.numpy()[:soft_count]
            contact_shapes = contacts.soft_contact_shape.numpy()[:soft_count]
            contact_normals = contacts.soft_contact_normal.numpy()[:soft_count]

            # All particle indices should be valid
            test.assertTrue(
                (contact_particles >= 0).all() and (contact_particles < model.particle_count).all(),
                "Contact particle indices should be valid",
            )

            # All shape indices should be valid
            test.assertTrue(
                (contact_shapes >= 0).all() and (contact_shapes < model.shape_count).all(),
                "Contact shape indices should be valid",
            )

            # Contact normals should be normalized (or close to it)
            normal_lengths = np.linalg.norm(contact_normals, axis=1)
            test.assertTrue(
                np.allclose(normal_lengths, 1.0, atol=0.01),
                f"Contact normals should be normalized, got lengths: {normal_lengths}",
            )


def test_particle_contacts_below_one_sided_shapes(test, device):
    """Deeply penetrating particles must not be rejected by surface-thin rigid AABBs."""
    for shape_kind in ("infinite plane", "heightfield"):
        with test.subTest(shape_kind=shape_kind):
            builder = newton.ModelBuilder()
            if shape_kind == "infinite plane":
                builder.add_shape_plane(width=0.0, length=0.0)
            else:
                builder.add_shape_heightfield(
                    heightfield=newton.Heightfield(
                        data=np.zeros((3, 3), dtype=np.float32),
                        nrow=3,
                        ncol=3,
                        hx=1.0,
                        hy=1.0,
                    )
                )
            builder.add_particle(pos=wp.vec3(0.0, 0.0, -1.0), vel=wp.vec3(), mass=1.0, radius=0.0)
            model = builder.finalize(device=device)
            pipeline = newton.CollisionPipeline(model, broad_phase="nxn", soft_contact_gap=0.01)
            contacts = pipeline.contacts()
            pipeline.collide(model.state(), contacts)
            test.assertEqual(int(contacts.soft_contact_count.numpy()[0]), 1)


add_function_test(
    TestParticleShapeContacts,
    "test_particle_contacts_below_one_sided_shapes",
    test_particle_contacts_below_one_sided_shapes,
    devices=get_test_devices(),
)


# Shape types to test for particle-shape contacts
particle_shape_tests = [
    GeoType.PLANE,
    GeoType.BOX,
    GeoType.SPHERE,
]


# Add tests for collision pipeline
for shape_type in particle_shape_tests:
    add_function_test(
        TestParticleShapeContacts,
        f"test_particle_{type_to_str(shape_type)}",
        test_particle_shape_contacts,
        devices=devices,
        shape_type=shape_type,
    )


# ============================================================================
# Full-scene deterministic contact pipeline test
# ============================================================================


class TestDeterministicPipeline(unittest.TestCase):
    """Test that deterministic=RUN_TO_RUN yields bit-identical contacts across collide calls."""

    pass


class TestMeshConvexMidphase(unittest.TestCase):
    """Test mesh-vs-convex triangle candidate generation."""

    pass


class TestHeightfieldConvexMidphase(unittest.TestCase):
    """Test heightfield-vs-convex triangle candidate generation."""

    pass


class TestPlanarSDFRouting(unittest.TestCase):
    """Test normal SDF contact routing for planar-faced non-mesh shapes."""

    pass


class TestCurvedPrimitiveSDFExclusion(unittest.TestCase):
    def test_non_hydro_sphere_sdf_config_does_not_build_general_sdf(self):
        builder = newton.ModelBuilder()
        body = builder.add_body()
        cfg = newton.ModelBuilder.ShapeConfig(sdf_max_resolution=32)
        sphere = builder.add_shape_sphere(body=body, radius=0.5, cfg=cfg)

        model = builder.finalize()

        self.assertEqual(int(model._shape_sdf_index.numpy()[sphere]), -1)


class TestPlanarSDFOptIn(unittest.TestCase):
    def test_default_box_does_not_build_general_sdf(self):
        """Keep default boxes on the analytic path without SDF edge data."""
        builder = newton.ModelBuilder()
        body = builder.add_body()
        box = builder.add_shape_box(body=body, hx=0.5, hy=0.5, hz=0.5)

        model = builder.finalize()

        self.assertEqual(int(model._shape_sdf_index.numpy()[box]), -1)
        self.assertEqual(int(model._shape_edge_range.numpy()[box][1]), 0)

    def test_default_convex_hull_does_not_build_general_sdf(self):
        builder = newton.ModelBuilder()
        body = builder.add_body()
        mesh = newton.Mesh.create_box(0.5, 0.5, 0.5, duplicate_vertices=False, compute_inertia=False)
        convex = builder.add_shape_convex_hull(body=body, mesh=mesh)

        model = builder.finalize()

        self.assertEqual(int(model._shape_sdf_index.numpy()[convex]), -1)


def test_triangle_contact_independent_of_convex_origin(test, device):
    """Preserve triangle contacts when shifting the convex hull's local origin."""
    rotation = wp.quat_from_axis_angle(wp.normalize(wp.vec3(0.3, 0.4, 0.5)), 0.6)
    pose = wp.transform(wp.vec3(1.0, -2.0, 3.0), rotation)
    # Place the authoring origin on the top face, at the center, and outside
    # the hull while keeping the world-space geometry unchanged.
    for offset in (0.0, 0.5, -2.0):
        builder = newton.ModelBuilder()
        cfg = builder.ShapeConfig(density=0.0, gap=0.01)
        body = builder.add_body(xform=pose, mass=1.0, inertia=wp.mat33(np.eye(3)), lock_inertia=True)
        builder.add_shape_mesh(
            body,
            mesh=newton.Mesh(
                [[-0.02, -0.02, -0.002], [0.0, 0.02, -0.002], [0.02, -0.02, -0.002]],
                [0, 1, 2],
                compute_inertia=False,
            ),
            cfg=cfg,
        )
        hull = newton.Mesh.create_box(1.0, 1.0, 0.5, duplicate_vertices=False, compute_inertia=False)
        hull.vertices += np.array([0.0, 0.0, offset - 0.5])
        hull_pose = wp.transform_multiply(pose, wp.transform(wp.vec3(0.0, 0.0, -offset), wp.quat_identity()))
        builder.add_shape_convex_hull(-1, mesh=hull, xform=hull_pose, scale=wp.vec3(1.5, 0.75, 1.0), cfg=cfg)
        model = builder.finalize(device=device)
        state = model.state()
        for reduction in (False, True):
            with test.subTest(offset=offset, reduce_contacts=reduction):
                pipeline = newton.CollisionPipeline(model, reduce_contacts=reduction)
                contacts = pipeline.contacts()
                pipeline.collide(state, contacts)
                count = int(contacts.rigid_contact_count.numpy()[0])
                test.assertGreater(count, 0)
                distances = wp.empty(contacts.rigid_contact_max, dtype=float, device=device)
                newton.eval_rigid_contact_kinematics(model, state, contacts, out_distance=distances)
                np.testing.assert_allclose(distances.numpy()[:count], -0.002, atol=1.0e-5)


add_function_test(
    TestMeshConvexMidphase,
    "test_triangle_contact_independent_of_convex_origin",
    test_triangle_contact_independent_of_convex_origin,
    devices=get_test_devices(),
)


@requires("scipy")
def test_triangle_contact_with_hull_aabb_center_outside(test, device):
    """Keep triangle contacts for hulls whose AABB center is not interior."""
    rotation = wp.quat_from_axis_angle(wp.normalize(wp.vec3(0.3, 0.4, 0.5)), 0.6)
    pose = wp.transform(wp.vec3(1.0, -2.0, 3.0), rotation)
    tetrahedron = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    wedge = np.array([[x, y, z] for y in (-0.5, 0.5) for x, z in ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0))])
    # The tetrahedron's AABB center lies outside its sloped face, and the
    # wedge's lies on it. Each triangle faces the hull across that face.
    cases = (
        ("tetrahedron", tetrahedron, np.ones(3) / np.sqrt(3.0), 0.005, np.full(3, 1.0 / 3.0)),
        ("wedge", wedge, np.array([1.0, 0.0, 1.0]) / np.sqrt(2.0), -0.002, np.array([0.5, 0.0, 0.5])),
    )
    for name, vertices, normal, distance, face_center in cases:
        builder = newton.ModelBuilder()
        cfg = builder.ShapeConfig(density=0.0, gap=0.02)
        body = builder.add_body(xform=pose, mass=1.0, inertia=wp.mat33(np.eye(3)), lock_inertia=True)
        tangent = np.cross(normal, [0.0, 1.0, 0.0] if abs(normal[1]) < 0.9 else [1.0, 0.0, 0.0])
        tangent /= np.linalg.norm(tangent)
        bitangent = np.cross(normal, tangent)
        center = face_center + distance * normal
        # Wind the triangle so its front face points back into the hull.
        triangle = [center + 0.02 * tangent, center + 0.02 * bitangent, center - 0.02 * (tangent + bitangent)]
        builder.add_shape_mesh(body, mesh=newton.Mesh(triangle, [0, 2, 1], compute_inertia=False), cfg=cfg)
        hull = newton.Mesh(vertices, [0, 1, 2], compute_inertia=False).compute_convex_hull()
        builder.add_shape_convex_hull(-1, mesh=hull, xform=pose, cfg=cfg)
        model = builder.finalize(device=device)
        state = model.state()
        interior_point = model._shape_interior_point
        # Cover both the finalized interior points and the narrow-phase fallback.
        for reduction, precomputed in itertools.product((False, True), (True, False)):
            with test.subTest(hull=name, reduce_contacts=reduction, precomputed=precomputed):
                model._shape_interior_point = interior_point if precomputed else None
                pipeline = newton.CollisionPipeline(model, reduce_contacts=reduction)
                contacts = pipeline.contacts()
                pipeline.collide(state, contacts)
                count = int(contacts.rigid_contact_count.numpy()[0])
                test.assertGreater(count, 0)
                distances = wp.empty(contacts.rigid_contact_max, dtype=float, device=device)
                newton.eval_rigid_contact_kinematics(model, state, contacts, out_distance=distances)
                np.testing.assert_allclose(distances.numpy()[:count], distance, atol=1.0e-5)


add_function_test(
    TestMeshConvexMidphase,
    "test_triangle_contact_with_hull_aabb_center_outside",
    test_triangle_contact_with_hull_aabb_center_outside,
    devices=get_test_devices(),
)


@requires("scipy")
def test_triangle_contact_independent_of_hull_tessellation(test, device):
    """Keep triangle contacts for a hull sunk below the mean of its unevenly spaced vertices."""
    # A 41 x 54 x 13 mm sole whose 5 mm bottom fillets carry most of its
    # vertices. Its vertex mean sits 3.0 mm above the bottom and its volume
    # centroid 6.6 mm. Sunk 5 mm into a floor, it must keep the floor contacts.
    half_x, half_y, half_z, radius = 0.0205, 0.027, 0.0065, 0.005
    profile = [(-half_x, half_z), (half_x, half_z)]
    for center_x, start in ((half_x - radius, 0.0), (radius - half_x, -0.5 * np.pi)):
        for angle in np.linspace(start, start - 0.5 * np.pi, 9):
            profile.append((center_x + radius * np.cos(angle), radius - half_z + radius * np.sin(angle)))
    vertices = np.array([[x, y, z] for y in (-half_y, half_y) for x, z in profile])
    hull = newton.Mesh(vertices, [0, 1, 2], compute_inertia=False).compute_convex_hull()
    depth = 0.005
    builder = newton.ModelBuilder()
    cfg = builder.ShapeConfig(margin=0.0, gap=0.01)
    floor = [[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0]]
    builder.add_shape_mesh(-1, mesh=newton.Mesh(floor, [0, 1, 2, 0, 2, 3], compute_inertia=False), cfg=cfg)
    body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, half_z - depth), wp.quat_identity()))
    builder.add_shape_convex_hull(body, mesh=hull, cfg=cfg)
    model = builder.finalize(device=device)
    state = model.state()
    interior_point = model._shape_interior_point
    # Cover both the finalized interior points and the narrow-phase fallback.
    for reduction, precomputed in itertools.product((False, True), (True, False)):
        with test.subTest(reduce_contacts=reduction, precomputed=precomputed):
            model._shape_interior_point = interior_point if precomputed else None
            pipeline = newton.CollisionPipeline(model, reduce_contacts=reduction)
            contacts = pipeline.contacts()
            pipeline.collide(state, contacts)
            count = int(contacts.rigid_contact_count.numpy()[0])
            test.assertGreater(count, 0)
            distances = wp.empty(contacts.rigid_contact_max, dtype=float, device=device)
            newton.eval_rigid_contact_kinematics(model, state, contacts, out_distance=distances)
            test.assertAlmostEqual(float(distances.numpy()[:count].min()), -depth, delta=1.0e-5)


add_function_test(
    TestMeshConvexMidphase,
    "test_triangle_contact_independent_of_hull_tessellation",
    test_triangle_contact_independent_of_hull_tessellation,
    devices=get_test_devices(),
)


def test_mesh_convex_midphase_queries_margin_shell(test, device):
    margin = 0.02
    gap = 0.005
    radius = 0.1
    surface_separation = 0.03

    cfg = newton.ModelBuilder.ShapeConfig(margin=margin, gap=gap)
    builder = newton.ModelBuilder()

    vertices = np.array(
        [
            [-1.0, -1.0, 0.0],
            [1.0, -1.0, 0.0],
            [1.0, 1.0, 0.0],
            [-1.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    indices = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    builder.add_shape_mesh(body=-1, mesh=newton.Mesh(vertices, indices), cfg=cfg)

    body = builder.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, radius + surface_separation), wp.quat_identity()))
    joint = builder.add_joint_free(child=body)
    builder.add_articulation([joint])
    builder.add_shape_sphere(body=body, radius=radius, cfg=cfg)

    model = builder.finalize(device=device)
    state = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)

    pipeline = newton.CollisionPipeline(model, broad_phase="nxn")
    contacts = pipeline.contacts()
    pipeline.collide(state, contacts)

    contact_count = int(contacts.rigid_contact_count.numpy()[0])
    test.assertGreater(contact_count, 0)


def test_mesh_convex_midphase_per_thread_matches_tiled(test, device):
    """Find the same triangles with one thread per query as with one tiled block per query."""
    rng = np.random.default_rng(3)
    cfg = newton.ModelBuilder.ShapeConfig(margin=0.002, gap=0.004)
    builder = newton.ModelBuilder()
    # A wavy plate, plus a wall whose bounds cover queries that touch none of its triangles.
    n = 12
    gx, gy = np.meshgrid(np.linspace(-1.5, 1.5, n + 1), np.linspace(-1.5, 1.5, n + 1))
    plate = np.c_[gx.ravel(), gy.ravel(), 0.02 * np.sin(4.0 * gx.ravel()) * np.cos(3.0 * gy.ravel())]
    quads = np.array(
        [
            (j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1, (j + 1) * (n + 1) + i)
            for j in range(n)
            for i in range(n)
        ]
    )
    indices = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    builder.add_shape_mesh(body=-1, mesh=newton.Mesh(plate.astype(np.float32), indices.astype(np.int32)), cfg=cfg)
    wall = newton.Mesh.create_box(0.02, 1.5, 0.3, compute_inertia=False)
    builder.add_shape_mesh(body=-1, xform=wp.transform((1.5, 0.0, 0.3), wp.quat_identity()), mesh=wall, cfg=cfg)
    hull = newton.Mesh.create_cylinder(0.03, 0.01, compute_inertia=False)
    for k in range(64):
        x, y = rng.uniform(-1.45, 1.45, 2)
        q = wp.quat_rpy(*rng.uniform(-0.4, 0.4, 3))
        body = builder.add_body(xform=wp.transform((x, y, rng.uniform(0.0, 0.08)), q))
        kind = k % 4
        if kind == 0:
            builder.add_shape_sphere(body, radius=0.03, cfg=cfg)
        elif kind == 1:
            builder.add_shape_box(body, hx=0.03, hy=0.02, hz=0.025, cfg=cfg)
        elif kind == 2:
            builder.add_shape_cylinder(body, radius=0.03, half_height=0.04, cfg=cfg)
        else:
            builder.add_shape_convex_hull(body, mesh=hull, cfg=cfg)
    # A slab over much of the plate overlaps too many triangles for one thread.
    slab = builder.add_body(xform=wp.transform((0.0, 0.0, 0.03), wp.quat_identity()))
    builder.add_shape_box(slab, hx=0.8, hy=0.8, hz=0.01, cfg=cfg)
    model = builder.finalize(device=device)
    state = model.state()
    pipeline = newton.CollisionPipeline(model, broad_phase="sap", rigid_contact_max=8192)
    narrow = pipeline.narrow_phase
    contacts = pipeline.contacts()

    def triangles(blocks):
        narrow.num_tile_blocks = blocks
        pipeline.collide(state, contacts)
        pair_count = int(narrow.shape_pairs_mesh_count.numpy()[0])
        count = int(narrow.triangle_pairs_count.numpy()[0])
        found = {tuple(t) for t in narrow.triangle_pairs.numpy()[:count]}
        test.assertEqual(len(found), count)
        return pair_count, found

    blocks = 2
    pair_count, per_thread = triangles(blocks)
    # Past one query per block, the per-thread kernel runs and defers the slab to a warp.
    test.assertGreater(pair_count, blocks)
    deferred = int(narrow._midphase_deferred_count.numpy()[0])
    test.assertGreater(deferred, 0)
    test.assertLess(deferred, pair_count)
    # Give the narrow launch one warp per pair, including the slab.
    ratio = narrow._midphase_narrow_ratio
    direct_count, direct = triangles((pair_count + ratio - 1) // ratio)
    test.assertEqual(direct_count, pair_count)
    test.assertEqual(int(narrow._midphase_deferred_count.numpy()[0]), 0)
    test.assertEqual(direct, per_thread)
    tiled_pair_count, tiled = triangles(pair_count)
    test.assertEqual(tiled_pair_count, pair_count)
    test.assertGreater(len(per_thread), 0)
    test.assertEqual(per_thread, tiled)


def test_rigid_mesh_contacts_export_surface_velocity(test, device, convex=False):
    """Transform and export a varying mesh velocity field at contacts."""
    vertices = np.array(
        [
            [-1.0, -1.0, 0.0],
            [1.0, -1.0, 0.0],
            [1.0, 1.0, 0.0],
            [-1.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    indices = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    if convex:
        hull = newton.Mesh.create_box(1.0, 1.0, 0.1, duplicate_vertices=True)
        vertices = hull.vertices.copy()
        vertices[:, 2] -= 0.1
        indices = hull.indices
    mesh = newton.Mesh(vertices, indices, compute_inertia=False, enable_surface_velocity=True)
    mesh_xform = wp.transform(
        wp.vec3(0.4, -0.3, 0.0),
        wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 0.5 * np.pi),
    )
    mesh_scale = wp.vec3(2.0, 0.5, 1.0)
    contact_point_world = np.array([0.525, 0.2, 0.0], dtype=np.float32)
    velocity_local = vertices.copy()

    builder = newton.ModelBuilder()
    add_mesh = builder.add_shape_convex_hull if convex else builder.add_shape_mesh
    mesh_shape = add_mesh(body=-1, xform=mesh_xform, mesh=mesh, scale=mesh_scale)
    disabled_cfg = builder.ShapeConfig(has_shape_collision=False, has_particle_collision=False)
    disabled_shape = add_mesh(body=-1, xform=mesh_xform, mesh=mesh, scale=mesh_scale, cfg=disabled_cfg)
    sphere_body = builder.add_body(xform=wp.transform(wp.vec3(*contact_point_world[:2], 0.09), wp.quat_identity()))
    sphere_shape = builder.add_shape_sphere(
        body=sphere_body,
        radius=0.1,
    )
    model = builder.finalize(device=device)
    mesh.mesh.velocities.assign(velocity_local)

    pairs = wp.array([(disabled_shape, sphere_shape)], dtype=wp.vec2i, device=device)
    for mode, selected, filtered in (("nxn", mesh_shape, None), ("explicit", disabled_shape, pairs)):
        pipeline = newton.CollisionPipeline(model, broad_phase=mode, shape_pairs_filtered=filtered)
        contacts = pipeline.contacts()
        pipeline.collide(model.state(), contacts)

        count = int(contacts.rigid_contact_count.numpy()[0])
        test.assertGreater(count, 0)
        shape0 = contacts.rigid_contact_shape0.numpy()[:count]
        shape1 = contacts.rigid_contact_shape1.numpy()[:count]
        point0 = contacts.rigid_contact_point0.numpy()[:count]
        point1 = contacts.rigid_contact_point1.numpy()[:count]
        test.assertIsNotNone(contacts.rigid_contact_surface_velocity)
        contact_velocity = contacts.rigid_contact_surface_velocity.numpy()[:count]
        for i in range(count):
            mesh_point = point1[i] if shape1[i] == selected else point0[i]
            expected_mesh_velocity = mesh_point - np.array([0.4, -0.3, 0.0], dtype=np.float32)
            expected = expected_mesh_velocity if shape1[i] == selected else -expected_mesh_velocity
            test.assertIn(sphere_shape, (shape0[i], shape1[i]))
            test.assertIn(selected, (shape0[i], shape1[i]))
            np.testing.assert_allclose(contact_velocity[i], expected, atol=1.0e-6)


add_function_test(
    TestMeshConvexMidphase,
    "test_rigid_mesh_contacts_export_surface_velocity",
    test_rigid_mesh_contacts_export_surface_velocity,
    devices=get_test_devices(),
)


add_function_test(
    TestMeshConvexMidphase,
    "test_rigid_convex_contacts_export_surface_velocity",
    test_rigid_mesh_contacts_export_surface_velocity,
    devices=get_test_devices(),
    convex=True,
)


def test_mesh_convex_with_sdf_routes_to_sdf_contact(test, device):
    """A convex mesh with SDF should use the SDF pair route against a triangle mesh."""
    mesh = newton.Mesh.create_box(0.5, 0.5, 0.5, duplicate_vertices=False, compute_inertia=False)
    mesh.enable_surface_velocity = True
    convex = newton.Mesh.create_box(0.5, 0.5, 0.5, duplicate_vertices=False, compute_inertia=False)
    mesh.build_sdf(max_resolution=32, device=device)
    convex.build_sdf(max_resolution=32, device=device)

    builder = newton.ModelBuilder()
    body_mesh = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()))
    body_convex = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.9), wp.quat_identity()))
    mesh_shape = builder.add_shape_mesh(body=body_mesh, mesh=mesh)
    builder.add_shape_convex_hull(body=body_convex, mesh=convex)

    model = builder.finalize(device=device)
    surface_velocity = np.array([0.5, 0.0, 0.0], dtype=np.float32)
    mesh.mesh.velocities.assign(np.tile(surface_velocity, (len(mesh.vertices), 1)))
    pipeline = newton.CollisionPipeline(model, broad_phase="sap", rigid_contact_max=256)
    contacts = pipeline.contacts()
    pipeline.collide(model.state(), contacts)

    sdf_pair_count = int(pipeline.narrow_phase.shape_pairs_mesh_mesh_count.numpy()[0])
    mesh_convex_pair_count = int(pipeline.narrow_phase.shape_pairs_mesh_count.numpy()[0])
    contact_count = int(contacts.rigid_contact_count.numpy()[0])
    test.assertGreater(sdf_pair_count, 0)
    test.assertEqual(mesh_convex_pair_count, 0)
    test.assertGreater(contact_count, 0)
    shape1 = contacts.rigid_contact_shape1.numpy()[:contact_count]
    contact_velocity = contacts.rigid_contact_surface_velocity.numpy()[:contact_count]
    for i in range(contact_count):
        expected = surface_velocity if shape1[i] == mesh_shape else -surface_velocity
        np.testing.assert_allclose(contact_velocity[i], expected, atol=1.0e-6)

    shape_pairs = wp.array(np.array([[0, 1]], dtype=np.int32), dtype=wp.vec2i, device=device)
    explicit_pipeline = newton.CollisionPipeline(
        model,
        broad_phase="explicit",
        shape_pairs_filtered=shape_pairs,
        rigid_contact_max=256,
    )
    explicit_contacts = explicit_pipeline.contacts()

    test.assertEqual(explicit_pipeline.narrow_phase.max_mesh_mesh_pairs, 1)
    test.assertEqual(explicit_pipeline.narrow_phase.max_mesh_plane_pairs, 0)
    explicit_pipeline.collide(model.state(), explicit_contacts)
    test.assertGreater(int(explicit_contacts.rigid_contact_count.numpy()[0]), 0)


def test_deferred_convex_sdf_edges_use_deduplicated_topology(test, device):
    """Finalize deferred convex SDF edges against deduplicated vertices."""
    convex = newton.Mesh.create_box(0.5, 0.5, 0.5, duplicate_vertices=True, compute_inertia=False)
    builder = newton.ModelBuilder()
    shape = builder.add_shape_convex_hull(body=-1, mesh=convex)
    builder.shape_sdf_max_resolution[shape] = 16

    model = builder.finalize(device=device)

    test.assertGreater(int(model._shape_edge_range.numpy()[shape][1]), 0)
    test.assertEqual(model._mesh_keep_alive[0].points.shape[0], 8)


def test_deferred_sdf_cache_distinguishes_mesh_topology(test, device):
    """Keep deferred SDFs separate for regular and convex mesh topology."""
    for regular_first in (True, False):
        source = newton.Mesh.create_box(0.5, 0.5, 0.5, duplicate_vertices=True, compute_inertia=False)
        builder = newton.ModelBuilder()
        add_shapes = (builder.add_shape_mesh, builder.add_shape_convex_hull)
        if not regular_first:
            add_shapes = tuple(reversed(add_shapes))

        shapes = [add_shape(body=-1, mesh=source) for add_shape in add_shapes]
        for shape in shapes:
            builder.shape_sdf_max_resolution[shape] = 16

        model = builder.finalize(device=device)
        sdf_indices = model._shape_sdf_index.numpy()

        test.assertNotEqual(int(sdf_indices[shapes[0]]), int(sdf_indices[shapes[1]]))


def test_scalar_sdf_texture_routes_to_sdf_contact(test, device):
    """Preserve mesh-SDF contacts across paired and scalar texture storage."""

    def collide(paired_samples):
        mesh = newton.Mesh.create_box(0.5, 0.5, 0.5, duplicate_vertices=False, compute_inertia=False)
        convex = newton.Mesh.create_box(0.5, 0.5, 0.5, duplicate_vertices=False, compute_inertia=False)
        mesh.build_sdf(max_resolution=32, paired_samples=paired_samples, device=device)
        convex.build_sdf(max_resolution=32, paired_samples=paired_samples, device=device)

        builder = newton.ModelBuilder(sdf_texture_paired_samples=paired_samples)
        body_mesh = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()))
        body_convex = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.9), wp.quat_identity()))
        builder.add_shape_mesh(body=body_mesh, mesh=mesh)
        builder.add_shape_convex_hull(body=body_convex, mesh=convex)

        model = builder.finalize(device=device)
        state = model.state()
        pipeline = newton.CollisionPipeline(model, broad_phase="sap", rigid_contact_max=256)
        contacts = pipeline.contacts()
        pipeline.collide(state, contacts)

        count = int(contacts.rigid_contact_count.numpy()[0])
        test.assertGreater(count, 0)
        shape0 = contacts.rigid_contact_shape0.numpy()[:count]
        shape1 = contacts.rigid_contact_shape1.numpy()[:count]
        point0 = contacts.rigid_contact_point0.numpy()[:count]
        point1 = contacts.rigid_contact_point1.numpy()[:count]
        normal = contacts.rigid_contact_normal.numpy()[:count]
        order = np.lexsort(
            (point1[:, 2], point1[:, 1], point1[:, 0], point0[:, 2], point0[:, 1], point0[:, 0], shape1, shape0)
        )
        body_q = state.body_q.numpy()
        body0 = model.shape_body.numpy()[shape0]
        body1 = model.shape_body.numpy()[shape1]
        point0_world = point0 + body_q[body0, :3]
        point1_world = point1 + body_q[body1, :3]
        penetration = np.einsum("ij,ij->i", point1_world - point0_world, normal)
        return mesh.sdf._coarse_texture.num_channels, tuple(
            values[order] for values in (shape0, shape1, point0, point1, normal, penetration)
        )

    paired_channels, paired = collide(True)
    scalar_channels, scalar = collide(False)
    toolkit_version = wp.get_cuda_toolkit_version()
    paired_samples_supported = device.arch >= 90 or (toolkit_version is not None and toolkit_version >= (13, 1))
    test.assertEqual(paired_channels, 2 if paired_samples_supported else 1)
    test.assertEqual(scalar_channels, 1)
    for name, paired_values, scalar_values in zip(
        ("shape0", "shape1", "point0", "point1", "normal", "penetration"), paired, scalar, strict=True
    ):
        if name.startswith("shape"):
            np.testing.assert_array_equal(scalar_values, paired_values, err_msg=name)
        else:
            np.testing.assert_allclose(scalar_values, paired_values, rtol=1.0e-5, atol=1.0e-6, err_msg=name)


def test_mesh_convex_one_sdf_keeps_existing_route(test, device):
    """Avoid SDF routing when it would require expensive BVH fallback on one side."""
    mesh = newton.Mesh.create_box(0.5, 0.5, 0.5, duplicate_vertices=False, compute_inertia=False)
    convex = newton.Mesh.create_box(0.5, 0.5, 0.5, duplicate_vertices=False, compute_inertia=False)
    convex.build_sdf(max_resolution=32, device=device)

    builder = newton.ModelBuilder()
    body_mesh = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()))
    body_convex = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.9), wp.quat_identity()))
    builder.add_shape_mesh(body=body_mesh, mesh=mesh)
    builder.add_shape_convex_hull(body=body_convex, mesh=convex)

    model = builder.finalize(device=device)
    pipeline = newton.CollisionPipeline(model, broad_phase="sap", rigid_contact_max=256)
    contacts = pipeline.contacts()
    pipeline.collide(model.state(), contacts)

    sdf_pair_count = int(pipeline.narrow_phase.shape_pairs_mesh_mesh_count.numpy()[0])
    mesh_convex_pair_count = int(pipeline.narrow_phase.shape_pairs_mesh_count.numpy()[0])
    test.assertEqual(sdf_pair_count, 0)
    test.assertGreater(mesh_convex_pair_count, 0)


def test_mesh_box_with_sdf_routes_to_sdf_contact(test, device):
    """An explicitly SDF-configured box should use the SDF pair route against a mesh."""
    mesh = newton.Mesh.create_box(0.5, 0.5, 0.5, duplicate_vertices=False, compute_inertia=False)
    mesh.build_sdf(max_resolution=32, device=device)

    builder = newton.ModelBuilder()
    body_mesh = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()))
    body_box = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.9), wp.quat_identity()))
    builder.add_shape_mesh(body=body_mesh, mesh=mesh)
    box_cfg = newton.ModelBuilder.ShapeConfig(sdf_max_resolution=32)
    box = builder.add_shape_box(body=body_box, hx=0.5, hy=0.5, hz=0.5, cfg=box_cfg)

    model = builder.finalize(device=device)
    test.assertGreaterEqual(int(model._shape_sdf_index.numpy()[box]), 0)
    test.assertEqual(int(model._shape_edge_range.numpy()[box][1]), 12)

    pipeline = newton.CollisionPipeline(model, broad_phase="sap", rigid_contact_max=256)
    contacts = pipeline.contacts()
    pipeline.collide(model.state(), contacts)

    sdf_pair_count = int(pipeline.narrow_phase.shape_pairs_mesh_mesh_count.numpy()[0])
    mesh_convex_pair_count = int(pipeline.narrow_phase.shape_pairs_mesh_count.numpy()[0])
    contact_count = int(contacts.rigid_contact_count.numpy()[0])
    test.assertGreater(sdf_pair_count, 0)
    test.assertEqual(mesh_convex_pair_count, 0)
    test.assertGreater(contact_count, 0)


def test_box_box_with_sdf_keeps_primitive_route(test, device):
    """Box-box contacts should keep the primitive path even when both boxes have SDFs."""
    cfg = newton.ModelBuilder.ShapeConfig(sdf_max_resolution=32)
    builder = newton.ModelBuilder()
    body_a = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()))
    body_b = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.9), wp.quat_identity()))
    box_a = builder.add_shape_box(body=body_a, hx=0.5, hy=0.5, hz=0.5, cfg=cfg)
    box_b = builder.add_shape_box(body=body_b, hx=0.5, hy=0.5, hz=0.5, cfg=cfg)

    model = builder.finalize(device=device)
    shape_sdf_index = model._shape_sdf_index.numpy()
    test.assertGreaterEqual(int(shape_sdf_index[box_a]), 0)
    test.assertGreaterEqual(int(shape_sdf_index[box_b]), 0)

    pipeline = newton.CollisionPipeline(model, broad_phase="sap", rigid_contact_max=256)
    contacts = pipeline.contacts()
    pipeline.collide(model.state(), contacts)

    sdf_pair_count = int(pipeline.narrow_phase.shape_pairs_mesh_mesh_count.numpy()[0])
    gjk_pair_count = int(pipeline.narrow_phase.gjk_candidate_pairs_count.numpy()[0])
    contact_count = int(contacts.rigid_contact_count.numpy()[0])
    test.assertEqual(sdf_pair_count, 0)
    test.assertGreater(gjk_pair_count, 0)
    test.assertGreater(contact_count, 0)


def test_convex_convex_with_sdf_routes_to_sdf_contact(test, device):
    """Two SDF-backed convex meshes should use the SDF path and produce contacts."""
    mesh_a = newton.Mesh.create_box(0.5, 0.5, 0.5, duplicate_vertices=False, compute_inertia=False)
    mesh_b = newton.Mesh.create_box(0.5, 0.5, 0.5, duplicate_vertices=False, compute_inertia=False)
    mesh_a.build_sdf(max_resolution=32, device=device)
    mesh_b.build_sdf(max_resolution=32, device=device)

    builder = newton.ModelBuilder()
    body_a = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()))
    body_b = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.9), wp.quat_identity()))
    builder.add_shape_convex_hull(body=body_a, mesh=mesh_a)
    builder.add_shape_convex_hull(body=body_b, mesh=mesh_b)

    model = builder.finalize(device=device)
    pipeline = newton.CollisionPipeline(model, broad_phase="sap", rigid_contact_max=256)
    contacts = pipeline.contacts()
    pipeline.collide(model.state(), contacts)

    sdf_pair_count = int(pipeline.narrow_phase.shape_pairs_mesh_mesh_count.numpy()[0])
    gjk_pair_count = int(pipeline.narrow_phase.gjk_candidate_pairs_count.numpy()[0])
    contact_count = int(contacts.rigid_contact_count.numpy()[0])
    test.assertGreater(sdf_pair_count, 0)
    test.assertEqual(gjk_pair_count, 0)
    test.assertGreater(contact_count, 0)


def test_mesh_face_contacts_fit_automatic_capacity(test, device):
    """Hold every contact of mesh pairs that keep many reduced contacts in the automatic capacity.

    Also for a supplied pair array whose ground meshes have collision off, since the narrow phase routes them too.
    """
    ground = _flat_mesh(8)
    plate = newton.Mesh.create_box(0.9, 0.9, 0.02, duplicate_vertices=False, compute_inertia=False)
    for supplied in (False, True):
        with test.subTest(supplied=supplied):
            ground_cfg = newton.ModelBuilder.ShapeConfig(has_shape_collision=not supplied)
            builder = newton.ModelBuilder()
            pairs = []
            for _ in range(32):
                builder.begin_world()
                ground_shape = builder.add_shape_mesh(body=-1, mesh=ground, cfg=ground_cfg)
                body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.019), wp.quat_identity()))
                if supplied:
                    plate_shape = builder.add_shape_box(body=body, hx=0.9, hy=0.9, hz=0.02)
                else:
                    plate_shape = builder.add_shape_mesh(body=body, mesh=plate)
                pairs.append((ground_shape, plate_shape))
                builder.end_world()
            model = builder.finalize(device=device)
            if supplied:
                model.shape_contact_pairs = wp.array(pairs, dtype=wp.vec2i, device=device)
            pipeline = newton.CollisionPipeline(model, broad_phase="explicit" if supplied else None)
            contacts = pipeline.contacts()
            pipeline.collide(model.state(), contacts)
            count = int(contacts.rigid_contact_count.numpy()[0])
            # Each resting plate keeps far more contacts than a typical mesh pair.
            test.assertGreater(count, 2 * 32 * 40)
            test.assertLessEqual(count, contacts.rigid_contact_max)


def _resting_mesh_worlds(device, world_count: int) -> newton.Model:
    """Build worlds with a mesh plate and a box resting on a mesh ground, so every mesh buffer is used."""
    ground = _flat_mesh(8)
    plate = newton.Mesh.create_box(0.4, 0.4, 0.02, duplicate_vertices=False, compute_inertia=False)
    builder = newton.ModelBuilder()
    for _ in range(world_count):
        builder.begin_world()
        builder.add_shape_mesh(body=-1, mesh=ground)
        body = builder.add_body(xform=wp.transform(wp.vec3(-0.5, 0.0, 0.019), wp.quat_identity()))
        builder.add_shape_mesh(body=body, mesh=plate)
        body = builder.add_body(xform=wp.transform(wp.vec3(0.5, 0.0, 0.099), wp.quat_identity()))
        builder.add_shape_box(body=body, hx=0.1, hy=0.1, hz=0.1)
        builder.end_world()
    return builder.finalize(device=device)


def test_buffer_usage_sizes_a_larger_batch(test, device):
    """Size a large batch from the peaks of a small one, and keep every contact."""
    small = _resting_mesh_worlds(device, 2)
    pipeline = newton.CollisionPipeline(small, publish_capacity=False)
    contacts = pipeline.contacts()
    pipeline.collide(small.state(), contacts)
    small_count = int(contacts.rigid_contact_count.numpy()[0])
    usage = pipeline.buffer_usage()
    test.assertEqual(
        set(usage),
        {"broad_phase_pairs", "triangle_pairs", "contact_reduction", "contact_reduction_hashtable", "rigid_contacts"},
    )
    test.assertEqual(
        usage["rigid_contacts"], {"peak": small_count, "capacity": pipeline.rigid_contact_max, "overflow_passes": 0}
    )
    test.assertGreater(usage["triangle_pairs"]["peak"], 0)
    test.assertGreater(usage["contact_reduction"]["peak"], 0)
    for name, entry in usage.items():
        test.assertEqual(entry["overflow_passes"], 0, name)
        test.assertLessEqual(entry["peak"], entry["capacity"], name)

    # Scale by the world ratio with a margin of two.
    worlds = 8
    scale = 2 * worlds // 2
    large = _resting_mesh_worlds(device, worlds)
    # max_triangle_pairs also sizes the reduction hashtable, by the default factor of 0.25.
    candidates = max(
        usage["triangle_pairs"]["peak"],
        usage["contact_reduction"]["peak"],
        usage["contact_reduction_hashtable"]["peak"] * 4,
    )
    sized = newton.CollisionPipeline(
        large,
        rigid_contact_max=scale * usage["rigid_contacts"]["peak"],
        max_triangle_pairs=scale * candidates,
        publish_capacity=False,
    )
    automatic = newton.CollisionPipeline(large, publish_capacity=False)
    test.assertLess(sized.rigid_contact_max, automatic.rigid_contact_max)
    counts = []
    for p in (sized, automatic):
        contacts = p.contacts()
        p.collide(large.state(), contacts)
        counts.append(int(contacts.rigid_contact_count.numpy()[0]))
        test.assertTrue(all(entry["overflow_passes"] == 0 for entry in p.buffer_usage().values()))
    test.assertEqual(counts, [worlds // 2 * small_count] * 2)


def test_buffer_usage_primitive_scene(test, device):
    """Report only the buffers a primitive scene allocates, at the unchanged automatic capacity."""
    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    for i in range(3):
        body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.1 + 0.2 * i), wp.quat_identity()))
        builder.add_shape_box(body=body, hx=0.1, hy=0.1, hz=0.1)
    model = builder.finalize(device=device)
    pipeline = newton.CollisionPipeline(model, publish_capacity=False)
    contacts = pipeline.contacts()
    state = model.state()
    pipeline.collide(state, contacts)
    usage = pipeline.buffer_usage()
    test.assertEqual(set(usage), {"broad_phase_pairs", "rigid_contacts"})
    test.assertEqual(usage["rigid_contacts"]["capacity"], _estimate_rigid_contact_max(model))
    test.assertEqual(usage["rigid_contacts"]["peak"], int(contacts.rigid_contact_count.numpy()[0]))
    test.assertGreater(usage["rigid_contacts"]["peak"], 0)

    # A quieter pass with the boxes apart and in the air keeps the earlier peaks.
    body_q = state.body_q.numpy()
    body_q[:, 0] = 5.0 * np.arange(len(body_q))
    body_q[:, 2] += 5.0
    state.body_q.assign(body_q)
    pipeline.collide(state, contacts)
    test.assertEqual(int(contacts.rigid_contact_count.numpy()[0]), 0)
    test.assertLess(int(pipeline.broad_phase_pair_count.numpy()[0]), usage["broad_phase_pairs"]["peak"])
    test.assertEqual(pipeline.buffer_usage(), usage)


def test_buffer_overflow_warns(test, device):
    """Warn once per overflowing buffer, from collide() every few passes and from buffer_usage()."""
    model = _resting_mesh_worlds(device, 2)
    state = model.state()
    for name, option, kwargs in (
        ("rigid_contacts", "rigid_contact_max", {"rigid_contact_max": 8}),
        ("triangle_pairs", "max_triangle_pairs", {"max_triangle_pairs": 4}),
    ):
        with test.subTest(name=name):
            # verify_buffers=False turns off the device printf, not the usage record.
            pipeline = newton.CollisionPipeline(model, verify_buffers=False, publish_capacity=False, **kwargs)
            pipeline._buffer_usage_poll_interval = 2
            contacts = pipeline.contacts()
            with warnings.catch_warnings():
                warnings.simplefilter("error", newton.NewtonWarning)
                pipeline.collide(state, contacts)
            with test.assertWarnsRegex(newton.NewtonWarning, rf"{name} in 2 passes \(peak .*increase {option}\)"):
                pipeline.collide(state, contacts)
            with warnings.catch_warnings():
                warnings.simplefilter("error", newton.NewtonWarning)
                for _ in range(2):
                    pipeline.collide(state, contacts)
                usage = pipeline.buffer_usage()[name]
            test.assertEqual(usage["overflow_passes"], 4)
            test.assertGreater(usage["peak"], usage["capacity"])

    # A pipeline that has not polled yet warns from buffer_usage().
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=8, verify_buffers=False, publish_capacity=False)
    pipeline.collide(state, pipeline.contacts())
    with test.assertWarnsRegex(newton.NewtonWarning, "rigid_contacts in 1 passes"):
        pipeline.buffer_usage()


def _mesh_on_plane_model(device) -> newton.Model:
    """Build a flat mesh with 25 vertices that touch the ground plane."""
    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.001), wp.quat_identity()))
    builder.add_shape_mesh(body=body, mesh=_flat_mesh(4))
    return builder.finalize(device=device)


@wp.func
def _write_even_vertex_contact(contact_data: ContactData, writer_data: ContactWriterData, output_index: int):
    """Accept only the contacts of even mesh vertices, like a custom writer that filters contacts."""
    if output_index < 0 and contact_data.sort_sub_key % 2 != 0:
        return False
    return write_contact(contact_data, writer_data, output_index)


def test_buffer_usage_counts_clipped_mesh_plane_contacts(test, device):
    """Count the mesh-plane contacts that a full rigid-contact buffer drops without contact reduction."""
    model = _mesh_on_plane_model(device)
    state = model.state()
    pipeline = newton.CollisionPipeline(model, reduce_contacts=False, publish_capacity=False)
    contacts = pipeline.contacts()
    pipeline.collide(state, contacts)
    needed = int(contacts.rigid_contact_count.numpy()[0])
    test.assertEqual(needed, 25)

    pipeline = newton.CollisionPipeline(
        model, reduce_contacts=False, rigid_contact_max=8, verify_buffers=False, publish_capacity=False
    )
    pipeline.collide(state, pipeline.contacts())
    with test.assertWarnsRegex(newton.NewtonWarning, "rigid_contacts in 1 passes"):
        usage = pipeline.buffer_usage()["rigid_contacts"]
    test.assertEqual(usage, {"peak": needed, "capacity": 8, "overflow_passes": 1})


def test_mesh_plane_overflow_follows_custom_writer(test, device):
    """Count only the mesh-plane contacts that a filtering writer accepts, also when the buffer is full."""
    model = _mesh_on_plane_model(device)
    state = model.state()
    counts = []
    for rigid_contact_max in (64, 4):
        narrow_phase = NarrowPhase(
            max_candidate_pairs=8,
            reduce_contacts=False,
            device=device,
            shape_aabb_lower=wp.zeros(model.shape_count, dtype=wp.vec3, device=device),
            shape_aabb_upper=wp.zeros(model.shape_count, dtype=wp.vec3, device=device),
            contact_writer_warp_func=_write_even_vertex_contact,
        )
        pipeline = newton.CollisionPipeline(
            model,
            broad_phase=BroadPhaseAllPairs(model.shape_world, model.shape_flags, device=device),
            narrow_phase=narrow_phase,
            rigid_contact_max=rigid_contact_max,
            verify_buffers=False,
            publish_capacity=False,
        )
        contacts = pipeline.contacts()
        pipeline.collide(state, contacts)
        counts.append(int(contacts.rigid_contact_count.numpy()[0]))
    # The writer accepts the 13 even vertices of 25; a full buffer counts the same contacts.
    test.assertEqual(counts, [13, 13])


def test_buffer_overflow_error_after_complete_pass(test, device):
    """Raise an overflow warning as an error only after collide() completes the pass."""
    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.001), wp.quat_identity()))
    builder.add_shape_mesh(body=body, mesh=_flat_mesh(4))
    builder.add_particle(wp.vec3(1.0, 0.0, 0.01), wp.vec3(0.0, 0.0, 0.0), mass=1.0, radius=0.05)
    model = builder.finalize(device=device)
    state = model.state()
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=8, verify_buffers=False, publish_capacity=False)
    pipeline._buffer_usage_poll_interval = 2
    contacts = pipeline.contacts()
    pipeline.collide(state, contacts)
    test.assertGreater(int(contacts.soft_contact_count.numpy()[0]), 0)
    contacts.soft_contact_count.zero_()
    with warnings.catch_warnings():
        warnings.simplefilter("error", newton.NewtonWarning)
        with test.assertRaisesRegex(newton.NewtonWarning, "rigid_contacts in 2 passes"):
            pipeline.collide(state, contacts)
    # The soft contacts come after the rigid contacts in the pass.
    test.assertGreater(int(contacts.soft_contact_count.numpy()[0]), 0)

    # The error does not count as a reported warning: the next check warns once, with the record kept.
    with test.assertWarnsRegex(newton.NewtonWarning, "rigid_contacts in 2 passes"):
        usage = pipeline.buffer_usage()
    test.assertEqual(usage["rigid_contacts"]["overflow_passes"], 2)
    test.assertEqual(usage["rigid_contacts"]["capacity"], 8)
    test.assertGreater(usage["rigid_contacts"]["peak"], 8)
    with warnings.catch_warnings():
        warnings.simplefilter("error", newton.NewtonWarning)
        test.assertEqual(pipeline.buffer_usage(), usage)


def test_buffer_usage_reports_hydroelastic_stages(test, device):
    """Report the hydroelastic stages of two resting cubes within their capacities."""
    builder = newton.ModelBuilder()
    builder.default_shape_cfg = newton.ModelBuilder.ShapeConfig(
        sdf_max_resolution=32, is_hydroelastic=True, sdf_narrow_band_range=(-0.1, 0.1), gap=0.1
    )
    builder.add_ground_plane()
    for i in range(2):
        body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.5 + i), wp.quat_identity()))
        builder.add_shape_box(body=body, hx=0.5, hy=0.5, hz=0.5)
    model = builder.finalize(device=device)
    pipeline = newton.CollisionPipeline(
        model, broad_phase="explicit", sdf_hydroelastic_config=newton.geometry.HydroelasticSDF.Config()
    )
    pipeline.collide(model.state(), pipeline.contacts())
    usage = pipeline.buffer_usage()
    stages = [name for name in usage if name.startswith("hydroelastic_")]
    test.assertEqual(len(stages), 7)
    for name in stages:
        test.assertGreater(usage[name]["peak"], 0, name)
        test.assertLessEqual(usage[name]["peak"], usage[name]["capacity"], name)
        test.assertEqual(usage[name]["overflow_passes"], 0, name)


def test_buffer_usage_reports_hydroelastic_hashtable_failures(test, device):
    """Count the passes in which the hydroelastic reduction hashtable failed an insert."""
    builder = newton.ModelBuilder()
    builder.default_shape_cfg = newton.ModelBuilder.ShapeConfig(
        sdf_max_resolution=16, is_hydroelastic=True, sdf_narrow_band_range=(-0.1, 0.1), gap=0.1
    )
    builder.add_ground_plane()
    # 49 small cubes on the ground need more than the smallest hashtable of 1024 entries.
    for i in range(7):
        for j in range(7):
            body = builder.add_body(xform=wp.transform(wp.vec3(0.3 * i, 0.3 * j, 0.1), wp.quat_identity()))
            builder.add_shape_box(body=body, hx=0.1, hy=0.1, hz=0.1)
    model = builder.finalize(device=device)
    config = newton.geometry.HydroelasticSDF.Config(contact_reduction_hashtable_size_factor=1.0e-6)
    pipeline = newton.CollisionPipeline(
        model, broad_phase="explicit", sdf_hydroelastic_config=config, publish_capacity=False
    )
    contacts = pipeline.contacts()
    for _ in range(2):
        pipeline.collide(model.state(), contacts)
    usage = pipeline.buffer_usage()
    test.assertEqual(usage["hydroelastic_face_contacts"]["overflow_passes"], 0)
    usage = usage["hydroelastic_contact_reduction_hashtable"]
    test.assertEqual(usage, {"peak": 1024, "capacity": 1024, "overflow_passes": 2})


def test_buffer_usage_reports_pre_pruned_face_overflow(test, device):
    """Count the passes in which pre-pruned hydroelastic faces overflowed the face-contact buffer."""
    builder = newton.ModelBuilder()
    builder.default_shape_cfg = newton.ModelBuilder.ShapeConfig(
        sdf_max_resolution=16, is_hydroelastic=True, sdf_narrow_band_range=(-0.1, 0.1), gap=0.1
    )
    builder.add_ground_plane()
    for i in range(7):
        for j in range(7):
            body = builder.add_body(xform=wp.transform(wp.vec3(0.3 * i, 0.3 * j, 0.1), wp.quat_identity()))
            builder.add_shape_box(body=body, hx=0.1, hy=0.1, hz=0.1)
    model = builder.finalize(device=device)
    # Pre-pruning is on by default; this fraction gives the smallest face-contact buffer of 64 entries.
    config = newton.geometry.HydroelasticSDF.Config(contact_buffer_fraction=1.0e-6)
    test.assertTrue(config.reduce_contacts and config.pre_prune_contacts)
    pipeline = newton.CollisionPipeline(
        model, broad_phase="explicit", sdf_hydroelastic_config=config, publish_capacity=False
    )
    contacts = pipeline.contacts()
    for _ in range(2):
        pipeline.collide(model.state(), contacts)
    usage = pipeline.buffer_usage()["hydroelastic_face_contacts"]
    test.assertEqual(usage["capacity"], 64)
    test.assertGreater(usage["peak"], usage["capacity"])
    test.assertEqual(usage["overflow_passes"], 2)


def test_buffer_usage_records_graph_replays(test, device):
    """Record buffer use and overflows in every replay of a captured collision pass."""
    model = _resting_mesh_worlds(device, 2)
    state = model.state()
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=8, verify_buffers=False, publish_capacity=False)
    contacts = pipeline.contacts()
    pipeline.collide(state, contacts)
    with wp.ScopedCapture(device) as capture:
        pipeline.collide(state, contacts)
    for _ in range(3):
        wp.capture_launch(capture.graph)
    with test.assertWarnsRegex(newton.NewtonWarning, "rigid_contacts in 4 passes"):
        usage = pipeline.buffer_usage()["rigid_contacts"]
    test.assertEqual(usage["capacity"], 8)
    test.assertGreater(usage["peak"], 8)


def test_buffer_overflow_poll_counts_only_eager_calls(test, device):
    """Poll every few eager collide() calls, also when captured calls come between them."""
    model = _resting_mesh_worlds(device, 2)
    state = model.state()
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=8, verify_buffers=False, publish_capacity=False)
    pipeline._buffer_usage_poll_interval = 2
    contacts = pipeline.contacts()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for _ in range(2):
            pipeline.collide(state, contacts)
            with wp.ScopedCapture(device):
                pipeline.collide(state, contacts)
    messages = [str(w.message) for w in caught if "buffers overflowed" in str(w.message)]
    test.assertEqual(len(messages), 1, messages)
    test.assertIn("rigid_contacts in 2 passes", messages[0])


def test_buffer_usage_reports_replayed_contact_capacity(test, device):
    """Report the rigid-contact capacity that the latest pass checked, also when it was a graph replay."""
    model = _resting_mesh_worlds(device, 2)
    state = model.state()
    pipeline = newton.CollisionPipeline(model, verify_buffers=False, publish_capacity=False)
    small = newton.Contacts(8, 0, device=device)
    large = pipeline.contacts()
    pipeline.collide(state, small)
    with wp.ScopedCapture(device) as capture:
        pipeline.collide(state, small)
    # Capture does not run the pass. An eager pass with a larger buffer, then a replay that checks the
    # captured small buffer.
    pipeline.collide(state, large)
    with test.assertWarnsRegex(newton.NewtonWarning, "rigid_contacts in 1 passes"):
        usage = pipeline.buffer_usage()["rigid_contacts"]
    test.assertEqual(usage["capacity"], pipeline.rigid_contact_max)
    wp.capture_launch(capture.graph)
    usage = pipeline.buffer_usage()["rigid_contacts"]
    test.assertEqual(usage["overflow_passes"], 2)
    test.assertEqual(usage["capacity"], 8)
    test.assertGreater(usage["peak"], usage["capacity"])


def test_sdf_edge_pairs_get_mesh_pair_budget(test, device):
    """Budget pairs routed to the SDF path, except box-box, at the mesh-pair cap in the automatic capacity."""
    mesh = newton.Mesh.create_box(0.5, 0.5, 0.5, duplicate_vertices=False, compute_inertia=False)
    mesh.build_sdf(max_resolution=32, device=device)
    box_cfg = newton.ModelBuilder.ShapeConfig(sdf_max_resolution=32)
    builder = newton.ModelBuilder()
    for _ in range(2):
        builder.begin_world()
        for i in range(2):
            body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, float(i)), wp.quat_identity()))
            builder.add_shape_convex_hull(body=body, mesh=mesh)
            body = builder.add_body(xform=wp.transform(wp.vec3(2.0, 0.0, float(i)), wp.quat_identity()))
            builder.add_shape_box(body=body, hx=0.5, hy=0.5, hz=0.5, cfg=box_cfg)
        builder.end_world()
    model = builder.finalize(device=device)

    # Per world: five SDF-routed pairs and one box-box pair.
    test.assertEqual(model.shape_contact_pair_count, 12)
    expected = 2 * (5 * _MESH_PAIR_MAX_CONTACTS + _CONVEX_PAIR_MAX_CONTACTS)
    test.assertEqual(_estimate_rigid_contact_max(model), expected)


def test_heightfield_convex_midphase_queries_margin_shell_at_lateral_edge(test, device):
    margin = 0.02
    gap = 0.005
    radius = 0.1
    surface_separation = 0.03

    cfg = newton.ModelBuilder.ShapeConfig(margin=margin, gap=gap)
    builder = newton.ModelBuilder()

    heightfield = newton.Heightfield(
        data=np.zeros((3, 3), dtype=np.float32),
        nrow=3,
        ncol=3,
        hx=1.0,
        hy=1.0,
        min_z=0.0,
        max_z=0.0,
    )
    builder.add_shape_heightfield(heightfield=heightfield, cfg=cfg)

    body = builder.add_link(
        xform=wp.transform(wp.vec3(1.0 + radius + surface_separation, 0.0, 0.0), wp.quat_identity())
    )
    joint = builder.add_joint_free(child=body)
    builder.add_articulation([joint])
    builder.add_shape_sphere(body=body, radius=radius, cfg=cfg)

    model = builder.finalize(device=device)
    state = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)

    pipeline = newton.CollisionPipeline(model, broad_phase="nxn")
    contacts = pipeline.contacts()
    pipeline.collide(state, contacts)

    contact_count = int(contacts.rigid_contact_count.numpy()[0])
    test.assertGreater(contact_count, 0)


def _build_deterministic_scene(device):
    """Build the mixed-shape scene from example_basic_shapes6_determinism."""
    builder = newton.ModelBuilder()

    # Procedural mesh terrain ground
    terrain_vertices, terrain_indices = create_mesh_terrain(
        grid_size=(6, 6),
        block_size=(5.0, 5.0),
        terrain_types=["pyramid_stairs"],
        terrain_params={
            "pyramid_stairs": {"step_width": 0.4, "step_height": 0.05, "platform_width": 0.8},
        },
        seed=42,
    )
    terrain_mesh = newton.Mesh(terrain_vertices, terrain_indices)
    terrain_mesh.build_sdf(max_resolution=512)
    builder.add_shape_mesh(body=-1, mesh=terrain_mesh, xform=wp.transform(p=wp.vec3(-15.0, -15.0, -0.5)))

    # Icosahedron mesh
    phi = (1.0 + np.sqrt(5.0)) / 2.0
    ico_radius = 0.35
    ico_base_vertices = np.array(
        [
            [-1, phi, 0],
            [1, phi, 0],
            [-1, -phi, 0],
            [1, -phi, 0],
            [0, -1, phi],
            [0, 1, phi],
            [0, -1, -phi],
            [0, 1, -phi],
            [phi, 0, -1],
            [phi, 0, 1],
            [-phi, 0, -1],
            [-phi, 0, 1],
        ],
        dtype=np.float32,
    )
    for i in range(len(ico_base_vertices)):
        ico_base_vertices[i] = ico_base_vertices[i] / np.linalg.norm(ico_base_vertices[i]) * ico_radius
    ico_face_indices = [
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ]
    ico_vertices, ico_normals, ico_indices = [], [], []
    for face_idx, face in enumerate(ico_face_indices):
        v0, v1, v2 = ico_base_vertices[face[0]], ico_base_vertices[face[1]], ico_base_vertices[face[2]]
        normal = np.cross(v1 - v0, v2 - v0)
        normal = normal / np.linalg.norm(normal)
        ico_vertices.extend([v0, v1, v2])
        ico_normals.extend([normal, normal, normal])
        base = face_idx * 3
        ico_indices.extend([base, base + 1, base + 2])
    ico_mesh = newton.Mesh(
        np.array(ico_vertices, dtype=np.float32),
        np.array(ico_indices, dtype=np.int32),
        normals=np.array(ico_normals, dtype=np.float32),
    )

    # Cube mesh with SDF
    hs = 0.3
    cube_verts = np.array(
        [
            [-hs, -hs, -hs],
            [hs, -hs, -hs],
            [hs, hs, -hs],
            [-hs, hs, -hs],
            [-hs, -hs, hs],
            [hs, -hs, hs],
            [hs, hs, hs],
            [-hs, hs, hs],
        ],
        dtype=np.float32,
    )
    cube_tris = np.array(
        [0, 3, 2, 0, 2, 1, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 2, 3, 7, 2, 7, 6, 0, 4, 7, 0, 7, 3, 1, 2, 6, 1, 6, 5],
        dtype=np.int32,
    )
    cube_mesh = newton.Mesh(cube_verts, cube_tris)
    cube_mesh.build_sdf(max_resolution=64)

    # 4x4x4 grid of mixed shapes
    shape_types = ["sphere", "box", "capsule", "mesh_cube", "cylinder", "cone", "icosahedron"]
    grid_offset = wp.vec3(-5.0, -5.0, 0.5)
    rng = np.random.default_rng(42)
    shape_index = 0
    for ix in range(4):
        for iy in range(4):
            for iz in range(4):
                pos = wp.vec3(
                    float(grid_offset[0]) + ix * 1.5 + (rng.random() - 0.5) * 0.4,
                    float(grid_offset[1]) + iy * 1.5 + (rng.random() - 0.5) * 0.4,
                    float(grid_offset[2]) + iz * 1.5 + (rng.random() - 0.5) * 0.4,
                )
                shape_type = shape_types[shape_index % len(shape_types)]
                shape_index += 1
                body = builder.add_link(xform=wp.transform(p=pos, q=wp.quat_identity()))
                if shape_type == "sphere":
                    builder.add_shape_sphere(body, radius=0.3)
                elif shape_type == "box":
                    builder.add_shape_box(body, hx=0.3, hy=0.3, hz=0.3)
                elif shape_type == "capsule":
                    builder.add_shape_capsule(body, radius=0.2, half_height=0.4)
                elif shape_type == "cylinder":
                    builder.add_shape_cylinder(body, radius=0.25, half_height=0.35)
                elif shape_type == "cone":
                    builder.add_shape_cone(body, radius=0.3, half_height=0.4)
                elif shape_type == "mesh_cube":
                    builder.add_shape_mesh(body, mesh=cube_mesh)
                elif shape_type == "icosahedron":
                    builder.add_shape_convex_hull(body, mesh=ico_mesh)
                joint = builder.add_joint_free(body)
                builder.add_articulation([joint])

    model = builder.finalize(device=device)
    return model


def test_deterministic_pipeline_500_steps(test, device):
    """Run 500 frames of the mixed-shape scene and assert bit-identical contacts on every frame.

    GPU-only by construction (registered with ``get_cuda_test_devices``).
    All per-frame GPU work -- ``sim_substeps`` iterations of
    ``clear_forces`` / ``collide`` (both pipelines) / ``solver.step`` /
    Python state swap -- is captured into a single CUDA graph and
    replayed via ``wp.capture_launch``.  ``sim_substeps`` is even, so
    after one full frame the Python ``state_0``/``state_1`` references
    end up in their original orientation and the captured kernels
    reference the correct buffers on every replay.

    The contact arrays are checked at the frame boundary (rather than
    every substep) because graph capture serialises the substep loop
    into one launch; reading contacts mid-graph would require splitting
    or breaking out of capture.
    """
    test.assertTrue(wp.get_device(device).is_cuda, "Deterministic pipeline test requires a CUDA device")
    with wp.ScopedDevice(device):
        model = _build_deterministic_scene(device)

        pipeline_a = newton.CollisionPipeline(
            model,
            broad_phase="nxn",
            deterministic=wp.DeterministicMode.RUN_TO_RUN,
            reduce_contacts=True,
            rigid_contact_max=50000,
        )
        pipeline_b = newton.CollisionPipeline(
            model,
            broad_phase="nxn",
            deterministic=wp.DeterministicMode.RUN_TO_RUN,
            reduce_contacts=True,
            rigid_contact_max=50000,
        )
        contacts_a = pipeline_a.contacts()
        contacts_b = pipeline_b.contacts()

        solver = newton.solvers.SolverXPBD(model, iterations=2, rigid_contact_relaxation=0.8)
        state_0 = model.state()
        state_1 = model.state()
        control = model.control()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)

        fps = 100
        sim_substeps = 10
        sim_dt = 1.0 / fps / sim_substeps
        assert sim_substeps % 2 == 0, (
            "Even sim_substeps required so state ref parity is preserved across the captured graph"
        )

        checked_arrays = [
            "rigid_contact_shape0",
            "rigid_contact_shape1",
            "rigid_contact_point0",
            "rigid_contact_point1",
            "rigid_contact_normal",
            "rigid_contact_offset0",
            "rigid_contact_offset1",
            "rigid_contact_margin0",
            "rigid_contact_margin1",
        ]

        # Capture the per-frame substep loop.  ``state_0``/``state_1``
        # are local Python names that get rebound by the swap inside the
        # loop; because ``sim_substeps`` is even, the names end up in
        # their original orientation by the time the graph closes, so
        # replays operate on the same buffers in the same order.
        def _frame():
            nonlocal state_0, state_1
            for _ in range(sim_substeps):
                state_0.clear_forces()
                pipeline_a.collide(state_0, contacts_a)
                pipeline_b.collide(state_0, contacts_b)
                solver.step(state_0, state_1, control, contacts_a, sim_dt)
                state_0, state_1 = state_1, state_0

        # Warm-up frame outside capture so lazy module loads / JIT
        # finish before recording.  This advances the simulation by one
        # frame; that's harmless for a determinism check (both pipelines
        # see the same warm-up state) and is the standard Newton
        # graph-capture pattern (see ``test_rigid_contact``,
        # ``example_basic_pendulum``).
        _frame()

        with wp.ScopedCapture(device=device) as capture:
            _frame()
        graph = capture.graph

        for _frame_idx in range(500):
            wp.capture_launch(graph)

            count_a = int(contacts_a.rigid_contact_count.numpy()[0])
            count_b = int(contacts_b.rigid_contact_count.numpy()[0])
            test.assertEqual(
                count_a,
                count_b,
                f"Contact count mismatch at frame {_frame_idx}: {count_a} vs {count_b}",
            )
            if count_a > 0:
                # Also compare sort keys to distinguish ordering vs value issues
                keys_a = pipeline_a._sort_key_array.numpy()[:count_a]
                keys_b = pipeline_b._sort_key_array.numpy()[:count_a]
                keys_match = np.array_equal(keys_a, keys_b)

                for name in checked_arrays:
                    a = getattr(contacts_a, name).numpy()[:count_a]
                    b = getattr(contacts_b, name).numpy()[:count_a]
                    if not np.array_equal(a, b):
                        diff_mask = a != b
                        diff_indices = np.argwhere(diff_mask)
                        msg = (
                            f"Determinism failure in {name} at frame {_frame_idx} "
                            f"({int(np.count_nonzero(diff_mask))} elements differ, {count_a} contacts)\n"
                            f"  sort_keys_match={keys_match}\n"
                        )
                        for raw_idx in diff_indices[:5]:
                            tidx = tuple(raw_idx)
                            msg += f"  [{tidx}]: a={a[tidx]!r}  b={b[tidx]!r}  diff={float(a[tidx]) - float(b[tidx]):.18e}\n"
                        if not keys_match:
                            key_diff = np.argwhere(keys_a != keys_b)
                            msg += f"  sort_key diffs at indices: {key_diff[:10].flatten().tolist()}\n"
                            for ki in key_diff[:5].flatten():
                                msg += f"    key[{ki}]: a=0x{keys_a[ki]:016x}  b=0x{keys_b[ki]:016x}\n"
                        # Show shape pairs for differing contacts
                        s0_a = contacts_a.rigid_contact_shape0.numpy()[:count_a]
                        s1_a = contacts_a.rigid_contact_shape1.numpy()[:count_a]
                        for idx in diff_indices[:5]:
                            ci = idx[0] if len(idx) > 1 else int(idx)
                            msg += f"  contact[{ci}]: shapes=({s0_a[ci]}, {s1_a[ci]}), key_a=0x{keys_a[ci]:016x}\n"
                        test.assertTrue(False, msg)


def test_static_empty_gjk_specialization_under_graph_capture(test, device, broad_phase):
    """Preserve contacts when graph capture omits a provably empty GJK stage."""
    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    for _ in range(2):
        builder.begin_world()
        body = builder.add_body(xform=wp.transform(p=wp.vec3(0.0, 0.0, 0.15)))
        builder.add_shape_box(body, hx=0.2, hy=0.2, hz=0.2)
        builder.end_world()
    model = builder.finalize(device=device)

    specialized = newton.CollisionPipeline(
        model,
        broad_phase=broad_phase,
        deterministic=wp.DeterministicMode.RUN_TO_RUN,
        rigid_contact_max=64,
    )
    reference = newton.CollisionPipeline(
        model,
        broad_phase=broad_phase,
        deterministic=wp.DeterministicMode.RUN_TO_RUN,
        rigid_contact_max=64,
    )
    test.assertFalse(specialized.narrow_phase.has_generic_convex_pairs)
    reference.narrow_phase.has_generic_convex_pairs = True

    state = model.state()
    contacts = specialized.contacts()
    reference_contacts = reference.contacts()
    with wp.ScopedCapture(device=device) as capture:
        specialized.collide(state, contacts)
        reference.collide(state, reference_contacts)
    for _ in range(2):
        wp.capture_launch(capture.graph)

    active = int(contacts.rigid_contact_count.numpy()[0])
    test.assertGreater(active, 0)
    test.assertEqual(active, int(reference_contacts.rigid_contact_count.numpy()[0]))
    for name in (
        "rigid_contact_shape0",
        "rigid_contact_shape1",
        "rigid_contact_point0",
        "rigid_contact_point1",
        "rigid_contact_normal",
        "rigid_contact_offset0",
        "rigid_contact_offset1",
        "rigid_contact_margin0",
        "rigid_contact_margin1",
    ):
        np.testing.assert_array_equal(
            getattr(contacts, name).numpy()[:active],
            getattr(reference_contacts, name).numpy()[:active],
        )


for broad_phase in ("explicit", "nxn", "sap"):
    add_function_test(
        TestDeterministicPipeline,
        f"test_static_empty_gjk_specialization_under_graph_capture_{broad_phase}",
        test_static_empty_gjk_specialization_under_graph_capture,
        devices=get_cuda_test_devices(),
        check_output=False,
        broad_phase=broad_phase,
    )


def test_explicit_warp_convex_launch_uses_collision_pairs(test, device):
    """Launch the unsplit warp kernel only for a non-plane pair with a warp-sized collision hull."""
    builder = newton.ModelBuilder()
    plane = builder.add_ground_plane()
    large_mesh = newton.Mesh.create_sphere(0.4, num_latitudes=8, num_longitudes=16)
    large_body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.2)))
    large_hull = builder.add_shape_convex_hull(large_body, mesh=large_mesh)
    box_mesh = newton.Mesh.create_box(0.3, duplicate_vertices=False, compute_inertia=False)
    vertices = box_mesh.vertices[box_mesh.indices]
    small_mesh = newton.Mesh(vertices, np.arange(len(vertices), dtype=np.int32))
    small_body = builder.add_body(xform=wp.transform(wp.vec3(0.1, 0.0, 0.2)))
    small_hull = builder.add_shape_convex_hull(small_body, mesh=small_mesh)
    box_body = builder.add_body(xform=wp.transform(wp.vec3(0.2, 0.0, 0.2)))
    box = builder.add_shape_box(box_body, hx=0.3, hy=0.3, hz=0.3)
    model = builder.finalize(device=device)
    state = model.state()

    for pair, use_warp in (((plane, large_hull), False), ((small_hull, box), False), ((large_hull, box), True)):
        with test.subTest(pair=pair):
            pipeline = newton.CollisionPipeline(
                model, broad_phase="explicit", shape_pairs_filtered=wp.array([pair], dtype=wp.vec2i, device=device)
            )
            test.assertEqual(pipeline.narrow_phase._warp_convex_pairs, use_warp)
            test.assertEqual(pipeline.narrow_phase._split_refine_stream is not None, use_warp)
            contacts = pipeline.contacts()
            pipeline.collide(state, contacts)
            eager_count = int(contacts.rigid_contact_count.numpy()[0])
            test.assertGreater(eager_count, 0)
            with wp.ScopedCapture(device=device) as capture:
                pipeline.collide(state, contacts)
            wp.capture_launch(capture.graph)
            test.assertEqual(int(contacts.rigid_contact_count.numpy()[0]), eager_count)


add_function_test(
    TestDeterministicPipeline,
    "test_explicit_warp_convex_launch_uses_collision_pairs",
    test_explicit_warp_convex_launch_uses_collision_pairs,
    devices=get_cuda_test_devices(),
    check_output=False,
)


def test_split_gjk_mpr_matches_fused_under_graph_capture(test, device):
    """Match fused convex contacts when replaying the split work queues."""
    builder = newton.ModelBuilder()
    convex = newton.Mesh(
        np.array(
            [
                [-0.4, -0.3, -0.35],
                [-0.3, -0.4, 0.3],
                [-0.35, 0.4, -0.25],
                [-0.25, 0.3, 0.4],
                [0.4, -0.35, -0.3],
                [0.3, -0.25, 0.4],
                [0.45, 0.35, -0.4],
                [0.3, 0.4, 0.3],
            ],
            dtype=np.float32,
        ),
        np.array(
            [
                0,
                2,
                1,
                1,
                2,
                3,
                4,
                5,
                6,
                5,
                7,
                6,
                0,
                1,
                4,
                1,
                5,
                4,
                2,
                6,
                3,
                3,
                6,
                7,
                0,
                4,
                2,
                2,
                4,
                6,
                1,
                3,
                5,
                3,
                7,
                5,
            ],
            dtype=np.int32,
        ),
    )

    def add_pair(x, add_a, add_b):
        body_a = builder.add_body(xform=wp.transform(wp.vec3(x - 0.15, 0.0, 0.0)))
        body_b = builder.add_body(xform=wp.transform(wp.vec3(x + 0.15, 0.0, 0.0)))
        add_a(body_a)
        add_b(body_b)

    add_pair(
        -8.0,
        lambda body: builder.add_shape_convex_hull(body, mesh=convex),
        lambda body: builder.add_shape_convex_hull(body, mesh=convex),
    )
    add_pair(
        -4.0,
        lambda body: builder.add_shape_box(body, hx=0.4, hy=0.35, hz=0.3),
        lambda body: builder.add_shape_box(body, hx=0.35, hy=0.4, hz=0.3),
    )
    for index in range(7):
        body = builder.add_body(xform=wp.transform(wp.vec3(100.0 + 4.0 * index, 0.0, 0.0)))
        builder.add_shape_box(body, hx=0.25, hy=0.25, hz=0.25)

    replicated_builder = newton.ModelBuilder()
    replicated_builder.replicate(builder, copy_count=768)
    model = replicated_builder.finalize(device=device)
    split = newton.CollisionPipeline(
        model,
        broad_phase="sap",
        shape_pairs_max=_SPLIT_GJK_MPR_LEAN_PAIR_COUNT_THRESHOLD,
        deterministic=wp.DeterministicMode.RUN_TO_RUN,
        rigid_contact_max=16384,
        verify_buffers=False,
    )
    fused = newton.CollisionPipeline(
        model,
        broad_phase="sap",
        shape_pairs_max=_SPLIT_GJK_MPR_LEAN_PAIR_COUNT_THRESHOLD - 1,
        deterministic=wp.DeterministicMode.RUN_TO_RUN,
        rigid_contact_max=16384,
        verify_buffers=False,
    )
    test.assertTrue(split.narrow_phase.split_gjk_mpr)
    test.assertFalse(fused.narrow_phase.split_gjk_mpr)

    state = model.state()
    body_q = state.body_q.numpy()
    rng = np.random.default_rng(7)
    body_q[:, :3] += rng.uniform(-0.08, 0.08, size=body_q[:, :3].shape).astype(np.float32)
    state.body_q.assign(body_q)
    split_contacts = split.contacts()
    fused_contacts = fused.contacts()
    split.collide(state, split_contacts)
    fused.collide(state, fused_contacts)
    with wp.ScopedCapture(device=device) as capture:
        split.collide(state, split_contacts)
        fused.collide(state, fused_contacts)
    wp.capture_launch(capture.graph)

    active = int(split_contacts.rigid_contact_count.numpy()[0])
    test.assertGreater(active, 0)
    test.assertEqual(active, int(fused_contacts.rigid_contact_count.numpy()[0]))
    for name in ("rigid_contact_shape0", "rigid_contact_shape1"):
        np.testing.assert_array_equal(
            getattr(split_contacts, name).numpy()[:active],
            getattr(fused_contacts, name).numpy()[:active],
        )
    for name in (
        "rigid_contact_point0",
        "rigid_contact_point1",
        "rigid_contact_normal",
        "rigid_contact_offset0",
        "rigid_contact_offset1",
        "rigid_contact_margin0",
        "rigid_contact_margin1",
    ):
        np.testing.assert_allclose(
            getattr(split_contacts, name).numpy()[:active],
            getattr(fused_contacts, name).numpy()[:active],
            rtol=1.0e-5,
            atol=1.0e-5,
        )

    # Replay the same graph across empty, sparse, and dense query batches.
    # Both the work counters and the fused kernel's runtime assignment must
    # follow the new poses rather than the batch used while recording.
    body_world = model.body_world.numpy()
    for active_worlds in (0, 1, 768):
        replay_q = body_q.copy()
        inactive = body_world >= active_worlds
        replay_q[inactive, 0] += 1000.0 + 10.0 * np.arange(len(body_world))[inactive]
        replay_q[inactive, 2] += 100.0
        state.body_q.assign(replay_q)
        wp.capture_launch(capture.graph)
        test.assertEqual(int(fused.narrow_phase.gjk_candidate_pairs_count.numpy()[0]), 2 * active_worlds)
        replay_count = int(fused_contacts.rigid_contact_count.numpy()[0])
        test.assertEqual(replay_count, int(split_contacts.rigid_contact_count.numpy()[0]))
        if active_worlds:
            test.assertGreater(replay_count, 0)
        else:
            test.assertEqual(replay_count, 0)


add_function_test(
    TestDeterministicPipeline,
    "test_split_gjk_mpr_matches_fused_under_graph_capture",
    test_split_gjk_mpr_matches_fused_under_graph_capture,
    devices=get_cuda_test_devices(),
    check_output=False,
)


def test_split_gjk_mpr_uses_natural_pair_bound(test, device):
    """Keep the fused path when only an oversized pair buffer crosses the split threshold."""
    builder = newton.ModelBuilder()
    for x in (-0.2, 0.2):
        body = builder.add_body(xform=wp.transform(wp.vec3(x, 0.0, 0.0)))
        builder.add_shape_box(body, hx=0.3, hy=0.3, hz=0.3)
    model = builder.finalize(device=device)
    pipeline = newton.CollisionPipeline(model, broad_phase="sap", shape_pairs_max=4096)
    test.assertFalse(pipeline.narrow_phase.split_gjk_mpr)


add_function_test(
    TestDeterministicPipeline,
    "test_split_gjk_mpr_uses_natural_pair_bound",
    test_split_gjk_mpr_uses_natural_pair_bound,
    devices=get_cuda_test_devices(),
    check_output=False,
)


def test_separated_analytic_pair_skips_gjk_queue(test, device):
    """Keep separated analytic pairs out of the generic-convex queue."""
    builder = newton.ModelBuilder()
    body = builder.add_body(xform=wp.transform(p=wp.vec3(0.0, 0.0, 5.0)))
    builder.add_shape_box(body, hx=0.2, hy=0.2, hz=0.2)
    builder.add_ground_plane()
    model = builder.finalize(device=device)
    pipeline = newton.CollisionPipeline(model, broad_phase="explicit", verify_buffers=False)
    test.assertFalse(pipeline.narrow_phase.has_generic_convex_pairs)

    state = model.state()
    contacts = pipeline.contacts()
    for _ in range(3):
        pipeline.collide(state, contacts)

    test.assertEqual(int(contacts.rigid_contact_count.numpy()[0]), 0)
    test.assertEqual(int(pipeline.narrow_phase.gjk_candidate_pairs_count.numpy()[0]), 0)


def test_cylinder_scale_update_keeps_generic_stage(test, device):
    """Keep GJK available when a straight cylinder gains a barrel radius."""
    builder = newton.ModelBuilder()
    body = builder.add_body(
        xform=wp.transform(
            p=wp.vec3(0.0, 0.0, 0.4),
            q=wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), np.pi / 2.0),
        )
    )
    builder.add_shape_cylinder(body, radius=0.2, half_height=0.5)
    builder.add_ground_plane()
    model = builder.finalize(device=device)

    pipeline = newton.CollisionPipeline(model, broad_phase="explicit")
    test.assertTrue(pipeline.narrow_phase.has_generic_convex_pairs)

    shape_scale = model.shape_scale.numpy()
    shape_scale[0, 2] = 0.6
    model.shape_scale.assign(shape_scale)

    state = model.state()
    contacts = pipeline.contacts()
    pipeline.collide(state, contacts)
    reused_count = int(contacts.rigid_contact_count.numpy()[0])

    rebuilt_pipeline = newton.CollisionPipeline(model, broad_phase="explicit")
    rebuilt_contacts = rebuilt_pipeline.contacts()
    rebuilt_pipeline.collide(state, rebuilt_contacts)

    test.assertGreater(reused_count, 0)
    test.assertEqual(reused_count, int(rebuilt_contacts.rigid_contact_count.numpy()[0]))


def _build_meshes_on_terrain(device, terrain, mesh, scales):
    """Build a heightfield or mesh slab with one rotated mesh body per scale."""
    n = 17
    xs = np.linspace(-1.0, 1.0, n)
    elevation = (0.5 + 0.5 * np.sin(3.0 * xs)[None, :] * np.cos(2.0 * xs)[:, None]).astype(np.float32)
    rotation = wp.quat_from_axis_angle(wp.normalize(wp.vec3(0.3, 0.2, 1.0)), 0.4)
    builder = newton.ModelBuilder()
    if terrain == "heightfield":
        builder.add_shape_heightfield(
            heightfield=newton.Heightfield(data=elevation, nrow=n, ncol=n, hx=1.0, hy=1.0, min_z=0.0, max_z=0.04)
        )
    else:
        slab = newton.Mesh.create_box(1.0, 1.0, 0.05, compute_inertia=False)
        builder.add_shape_mesh(body=-1, mesh=slab, xform=wp.transform((0.0, 0.0, -0.05), wp.quat_identity()))
    for i, scale in enumerate(scales):
        body = builder.add_body(xform=wp.transform((-0.4 + 0.5 * i, 0.1 * i, 0.07), rotation))
        builder.add_shape_mesh(body=body, mesh=mesh, scale=scale)
    return builder.finalize(device=device)


def _assign_rebuilt_shape_scale(model, rebuilt):
    for name in ("shape_scale", "shape_collision_radius", "shape_collision_aabb_lower", "shape_collision_aabb_upper"):
        getattr(model, name).assign(getattr(rebuilt, name))


def _sorted_contact_points(contacts):
    count = int(contacts.rigid_contact_count.numpy()[0])
    points = np.concatenate(
        (contacts.rigid_contact_point0.numpy()[:count], contacts.rigid_contact_point1.numpy()[:count]), axis=1
    )
    return points[np.lexsort(points.T[::-1])]


_INITIAL_MESH_SCALES = ((1.0, 1.0, 1.0), (1.0, 1.0, 1.0))
_UPDATED_MESH_SCALES = ((2.0, 1.6, 1.8), (1.8, 2.0, 2.0))


def test_mesh_scale_update_matches_rebuild(test, device):
    """Match a rebuilt model's contacts after changing a mesh's shape_scale on non-planar terrain."""
    cube = newton.Mesh.create_box(0.05, 0.05, 0.05, compute_inertia=False)
    cube_with_sdf = newton.Mesh.create_box(0.05, 0.05, 0.05, compute_inertia=False)
    if device.is_cuda:
        cube_with_sdf.build_sdf(max_resolution=32, device=device)

    def collide(model, pipeline):
        contacts = pipeline.contacts()
        pipeline.collide(model.state(), contacts)
        return _sorted_contact_points(contacts)

    meshes = {"no_sdf": cube, "texture_sdf": cube_with_sdf} if device.is_cuda else {"no_sdf": cube}
    for terrain in ("heightfield", "mesh"):
        for mesh_name, mesh in meshes.items():
            with test.subTest(terrain=terrain, mesh=mesh_name):
                model = _build_meshes_on_terrain(device, terrain, mesh, _INITIAL_MESH_SCALES)
                pipeline = newton.CollisionPipeline(
                    model, deterministic=wp.DeterministicMode.RUN_TO_RUN, dynamic_shape_scale=True
                )
                rebuilt = _build_meshes_on_terrain(device, terrain, mesh, _UPDATED_MESH_SCALES)
                _assign_rebuilt_shape_scale(model, rebuilt)

                points = collide(model, pipeline)
                expected = collide(
                    rebuilt, newton.CollisionPipeline(rebuilt, deterministic=wp.DeterministicMode.RUN_TO_RUN)
                )
                test.assertGreater(len(expected), 0)
                test.assertEqual(len(points), len(expected))
                np.testing.assert_allclose(points, expected, atol=1.0e-5)


def test_dynamic_shape_scale_selects_sdf_scale_path(test, device):
    """Specialize unit-scale texture SDFs unless dynamic_shape_scale is set; baked SDFs always qualify."""
    runtime_cube = newton.Mesh.create_box(0.05, 0.05, 0.05, compute_inertia=False)
    runtime_cube.build_sdf(max_resolution=32, device=device)
    baked_cube = newton.Mesh.create_box(0.05, 0.05, 0.05, compute_inertia=False)
    baked_cube.build_sdf(max_resolution=32, device=device, scale=(1.0, 1.0, 1.0))
    for mesh_name, mesh, dynamic, expected_identity, expected_checked in (
        ("runtime", runtime_cube, False, True, True),
        ("runtime", runtime_cube, True, False, False),
        ("baked", baked_cube, False, True, False),
        ("baked", baked_cube, True, True, False),
    ):
        with test.subTest(mesh=mesh_name, dynamic_shape_scale=dynamic):
            model = _build_meshes_on_terrain(device, "heightfield", mesh, _INITIAL_MESH_SCALES)
            pipeline = newton.CollisionPipeline(model, dynamic_shape_scale=dynamic)
            test.assertTrue(pipeline.narrow_phase.mesh_sdf_texture_only)
            test.assertEqual(pipeline.narrow_phase.mesh_sdf_identity_scale_only, expected_identity)
            test.assertEqual(pipeline._shape_unit_scale_sdf.shape[0] > 0, expected_checked)


def test_unit_scale_sdf_rescale_raises(test, device):
    """Raise on a later eager collide() after rescaling a unit-scale texture SDF, in eager and replayed graphs."""
    cube = newton.Mesh.create_box(0.05, 0.05, 0.05, compute_inertia=False)
    cube.build_sdf(max_resolution=32, device=device)
    rebuilt = _build_meshes_on_terrain(device, "heightfield", cube, _UPDATED_MESH_SCALES)
    for use_graph in (False, True):
        with test.subTest(use_graph=use_graph):
            model = _build_meshes_on_terrain(device, "heightfield", cube, _INITIAL_MESH_SCALES)
            pipeline = newton.CollisionPipeline(model)
            test.assertTrue(pipeline.narrow_phase.mesh_sdf_identity_scale_only)
            contacts = pipeline.contacts()
            state = model.state()
            pipeline.collide(state, contacts)
            if use_graph:
                with wp.ScopedCapture(device=device) as capture:
                    pipeline.collide(state, contacts)
                wp.capture_launch(capture.graph)
            pipeline.collide(state, contacts)
            wp.synchronize_device(device)
            pipeline.collide(state, contacts)
            test.assertEqual(int(pipeline._unit_scale_sdf_rescaled.numpy()[0]), 0)

            _assign_rebuilt_shape_scale(model, rebuilt)
            if use_graph:
                wp.capture_launch(capture.graph)
                wp.capture_launch(capture.graph)
            else:
                pipeline.collide(state, contacts)
            wp.synchronize()
            test.assertEqual(int(pipeline._unit_scale_sdf_rescaled.numpy()[0]), 1)
            # The host reads a copy queued by an earlier eager call, so the raise may need one more call.
            try:
                pipeline.collide(state, contacts)
            except RuntimeError as error:
                test.assertIn("dynamic_shape_scale=True", str(error))
            else:
                wp.synchronize()
                with test.assertRaisesRegex(RuntimeError, "dynamic_shape_scale=True"):
                    pipeline.collide(state, contacts)
            with test.assertRaisesRegex(RuntimeError, "dynamic_shape_scale=True"):
                pipeline.collide(state, contacts)


def test_unit_scale_sdf_rescale_on_plane_matches_rebuild(test, device):
    """Allow rescaled SDF meshes on planes through eager calls and captured graphs."""
    cube = newton.Mesh.create_box(0.05, 0.05, 0.05, compute_inertia=False)
    cube.build_sdf(max_resolution=32, device=device)

    def build(scale, with_terrain):
        builder = newton.ModelBuilder()
        builder.add_ground_plane()
        body = builder.add_body(xform=wp.transform((0.0, 0.0, 0.06), wp.quat_identity()))
        builder.add_shape_mesh(body=body, mesh=cube, scale=scale)
        if with_terrain:
            # Keep another SDF route active, away from the rescaled mesh.
            builder.add_shape_heightfield(
                heightfield=newton.Heightfield(data=np.zeros((3, 3), dtype=np.float32), nrow=3, ncol=3, hx=1.0, hy=1.0),
                xform=wp.transform((5.0, 0.0, 0.0), wp.quat_identity()),
            )
            other_body = builder.add_body(xform=wp.transform((5.0, 0.0, 0.04), wp.quat_identity()))
            builder.add_shape_mesh(body=other_body, mesh=cube)
        return builder.finalize(device=device)

    for broad_phase in ("nxn", "sap", "explicit"):
        for with_terrain in (False, True):
            for use_graph in (False, True):
                with test.subTest(broad_phase=broad_phase, with_terrain=with_terrain, use_graph=use_graph):
                    model = build((1.0, 1.0, 1.0), with_terrain)
                    rebuilt = build((2.0, 2.0, 2.0), with_terrain)
                    pipeline = newton.CollisionPipeline(
                        model, broad_phase=broad_phase, deterministic=wp.DeterministicMode.RUN_TO_RUN
                    )
                    contacts = pipeline.contacts()
                    state = model.state()
                    pipeline.collide(state, contacts)
                    if use_graph:
                        with wp.ScopedCapture(device=device) as capture:
                            pipeline.collide(state, contacts)
                    _assign_rebuilt_shape_scale(model, rebuilt)
                    if use_graph:
                        wp.capture_launch(capture.graph)
                    else:
                        pipeline.collide(state, contacts)
                    points = _sorted_contact_points(contacts)
                    expected_pipeline = newton.CollisionPipeline(
                        rebuilt, broad_phase=broad_phase, deterministic=wp.DeterministicMode.RUN_TO_RUN
                    )
                    if with_terrain:
                        test.assertGreater(int(pipeline.narrow_phase.shape_pairs_mesh_mesh_count.numpy()[0]), 0)
                    expected = expected_pipeline.contacts()
                    expected_pipeline.collide(rebuilt.state(), expected)
                    expected_points = _sorted_contact_points(expected)
                    test.assertGreater(len(expected_points), 0)
                    test.assertEqual(len(points), len(expected_points))
                    np.testing.assert_allclose(points, expected_points, atol=1.0e-5)
                    test.assertEqual(int(pipeline._unit_scale_sdf_rescaled.numpy()[0]), 0)
                    pipeline.collide(state, contacts)
                    test.assertEqual(int(pipeline._unit_scale_sdf_rescaled.numpy()[0]), 0)
                    pipeline.collide(state, contacts)


def test_dynamic_shape_scale_graph_replay_matches_rebuild(test, device):
    """Replay a graph captured before a texture-SDF rescale and match a rebuilt model's contacts."""
    cube = newton.Mesh.create_box(0.05, 0.05, 0.05, compute_inertia=False)
    cube.build_sdf(max_resolution=32, device=device)
    model = _build_meshes_on_terrain(device, "heightfield", cube, _INITIAL_MESH_SCALES)
    pipeline = newton.CollisionPipeline(model, deterministic=wp.DeterministicMode.RUN_TO_RUN, dynamic_shape_scale=True)
    contacts = pipeline.contacts()
    state = model.state()
    pipeline.collide(state, contacts)
    with wp.ScopedCapture(device=device) as capture:
        pipeline.collide(state, contacts)
    wp.capture_launch(capture.graph)
    initial_points = _sorted_contact_points(contacts)

    rebuilt = _build_meshes_on_terrain(device, "heightfield", cube, _UPDATED_MESH_SCALES)
    _assign_rebuilt_shape_scale(model, rebuilt)
    wp.capture_launch(capture.graph)
    rebuilt_pipeline = newton.CollisionPipeline(rebuilt, deterministic=wp.DeterministicMode.RUN_TO_RUN)
    expected = rebuilt_pipeline.contacts()
    rebuilt_pipeline.collide(rebuilt.state(), expected)
    points = _sorted_contact_points(contacts)
    expected_points = _sorted_contact_points(expected)
    test.assertGreater(len(expected_points), 0)
    test.assertEqual(len(points), len(expected_points))
    np.testing.assert_allclose(points, expected_points, atol=1.0e-5)
    test.assertFalse(np.array_equal(points, initial_points))


def test_mesh_edge_cluster_replay(test, device):
    """Culling consecutive edge groups must preserve contacts across mesh and block boundaries."""
    sphere = newton.Mesh.create_sphere(1.0, num_latitudes=64, num_longitudes=96, compute_inertia=False)
    box = newton.Mesh.create_box(0.12, 0.12, 0.12)
    for mesh in (box, sphere):
        mesh.build_sdf(max_resolution=32, device=device, edge_lower_angle_threshold_rad=0.0)

    builder = newton.ModelBuilder()
    # The box offsets the sphere's first edge within the packed cluster.
    body = builder.add_body(xform=wp.transform((1.24, 0.0, 0.0), wp.quat_identity()))
    builder.add_shape_mesh(body, mesh=box)
    builder.add_shape_mesh(-1, mesh=sphere, scale=(1.2, 1.0, 0.9))
    model = builder.finalize(device=device)
    state = model.state()
    pipeline = newton.CollisionPipeline(model, deterministic=wp.DeterministicMode.RUN_TO_RUN, dynamic_shape_scale=True)
    phase = pipeline.narrow_phase
    test.assertIsNotNone(phase._edge_cluster_bounds)
    # Force more than one window per block with a partial cluster at their boundary.
    phase.num_mesh_mesh_blocks = 2
    contacts = pipeline.contacts()
    pipeline.collide(state, contacts)
    with wp.ScopedCapture(device=device) as capture:
        pipeline.collide(state, contacts)

    # The graph retains the original bounds. Eager collision walks every edge.
    block_count = int(phase.mesh_mesh_block_offsets.numpy()[1])
    test.assertEqual(block_count, 2)
    test.assertGreater(int(model._shape_edge_range.numpy()[1, 1]), block_count * MESH_SDF_CLUSTER_MIN_EDGES)
    with mock.patch.object(phase, "_edge_cluster_bounds", None):
        for scale in (1.2, 1.16):
            model.shape_scale.assign(np.array([[1.0, 1.0, 1.0], [scale, 1.0, 0.9]], dtype=np.float32))
            wp.capture_launch(capture.graph)
            actual = _sorted_contact_points(contacts)
            pipeline.collide(state, contacts)
            expected = _sorted_contact_points(contacts)
            test.assertGreater(len(expected), 0)
            np.testing.assert_array_equal(actual, expected)


def test_packed_mesh_edges_use_mesh_coordinates(test, device):
    """Read caller-packed edges in unscaled mesh coordinates, matching edges read from the mesh."""
    scale = np.array((2.0, 1.6, 1.8), dtype=np.float32)
    n = 17
    xs = np.linspace(-1.0, 1.0, n)
    elevation = (0.5 + 0.5 * np.sin(3.0 * xs)[None, :] * np.cos(2.0 * xs)[:, None]).astype(np.float32)
    rotation = wp.quat_from_axis_angle(wp.normalize(wp.vec3(0.3, 0.2, 1.0)), 0.4)
    cube = newton.Mesh.create_box(0.05, 0.05, 0.05, compute_inertia=False)
    builder = newton.ModelBuilder()
    builder.add_shape_heightfield(
        heightfield=newton.Heightfield(data=elevation, nrow=n, ncol=n, hx=1.0, hy=1.0, min_z=0.0, max_z=0.04)
    )
    for i in range(2):
        body = builder.add_body(xform=wp.transform((-0.4 + 0.5 * i, 0.1 * i, 0.07), rotation))
        builder.add_shape_mesh(body=body, mesh=cube, scale=tuple(float(value) for value in scale))
    model = builder.finalize(device=device)

    # Ownership code zero allows both endpoints, as edges read from the mesh do.
    edges = model._mesh_edge_indices.numpy()
    vertices = np.asarray(cube.vertices, dtype=np.float32)
    edge_v0, edge_v1 = vertices[edges[:, 0]], vertices[edges[:, 1]]
    halves = (edge_v1 - edge_v0) * 0.5
    radii = np.linalg.norm(halves, axis=1, keepdims=True)
    centers = np.concatenate(((edge_v0 + edge_v1) * 0.5, radii), axis=1)
    halves = np.concatenate((halves, np.zeros_like(radii)), axis=1)
    np.testing.assert_allclose(model._mesh_edge_centers.numpy(), centers, rtol=1e-6)
    np.testing.assert_allclose(model._mesh_edge_halves.numpy()[:, :3], halves[:, :3], rtol=1e-6)

    class PackedEdgeNarrowPhase(NarrowPhase):
        def __init__(self, wrapped, edge_centers, edge_halves):
            self.__dict__ = wrapped.__dict__
            self.edge_centers = edge_centers
            self.edge_halves = edge_halves

        def launch_custom_write(self, **kwargs):
            kwargs["mesh_edge_centers"] = self.edge_centers
            kwargs["mesh_edge_halves"] = self.edge_halves
            return super().launch_custom_write(**kwargs)

    def collide(edge_centers, edge_halves):
        pipeline = newton.CollisionPipeline(model, deterministic=wp.DeterministicMode.RUN_TO_RUN)
        pipeline.narrow_phase = PackedEdgeNarrowPhase(pipeline.narrow_phase, edge_centers, edge_halves)
        contacts = pipeline.contacts()
        pipeline.collide(model.state(), contacts)
        count = int(contacts.rigid_contact_count.numpy()[0])
        points = np.concatenate(
            (contacts.rigid_contact_point0.numpy()[:count], contacts.rigid_contact_point1.numpy()[:count]), axis=1
        )
        return points[np.lexsort(points.T[::-1])]

    expected = collide(None, None)
    points = collide(wp.array(centers, dtype=wp.vec4, device=device), wp.array(halves, dtype=wp.vec4, device=device))
    test.assertGreater(len(expected), 0)
    test.assertEqual(len(points), len(expected))
    np.testing.assert_allclose(points, expected, atol=1.0e-5)


add_function_test(
    TestDeterministicPipeline,
    "test_separated_analytic_pair_skips_gjk_queue",
    test_separated_analytic_pair_skips_gjk_queue,
    devices=get_test_devices(),
)
add_function_test(
    TestDeterministicPipeline,
    "test_cylinder_scale_update_keeps_generic_stage",
    test_cylinder_scale_update_keeps_generic_stage,
    devices=get_test_devices(),
)
add_function_test(
    TestDeterministicPipeline,
    "test_mesh_scale_update_matches_rebuild",
    test_mesh_scale_update_matches_rebuild,
    devices=get_test_devices(),
)
add_function_test(
    TestDeterministicPipeline,
    "test_dynamic_shape_scale_selects_sdf_scale_path",
    test_dynamic_shape_scale_selects_sdf_scale_path,
    devices=get_cuda_test_devices(),
)
add_function_test(
    TestDeterministicPipeline,
    "test_unit_scale_sdf_rescale_raises",
    test_unit_scale_sdf_rescale_raises,
    devices=get_cuda_test_devices(),
    check_output=False,
)
add_function_test(
    TestDeterministicPipeline,
    "test_unit_scale_sdf_rescale_on_plane_matches_rebuild",
    test_unit_scale_sdf_rescale_on_plane_matches_rebuild,
    devices=get_cuda_test_devices(),
    check_output=False,
)
add_function_test(
    TestDeterministicPipeline,
    "test_dynamic_shape_scale_graph_replay_matches_rebuild",
    test_dynamic_shape_scale_graph_replay_matches_rebuild,
    devices=get_cuda_test_devices(),
)
add_function_test(
    TestDeterministicPipeline,
    "test_mesh_edge_cluster_replay",
    test_mesh_edge_cluster_replay,
    devices=get_cuda_test_devices(),
)
add_function_test(
    TestDeterministicPipeline,
    "test_packed_mesh_edges_use_mesh_coordinates",
    test_packed_mesh_edges_use_mesh_coordinates,
    devices=get_test_devices(),
)
add_function_test(
    TestDeterministicPipeline,
    "test_deterministic_pipeline_500_steps",
    test_deterministic_pipeline_500_steps,
    devices=get_cuda_test_devices(),
    check_output=False,
)


def test_deterministic_pipeline_sticky_500_steps(test, device):
    """Same scene as ``test_deterministic_pipeline_500_steps`` but with sticky
    contact matching enabled.

    Sticky mode runs the matcher (which carries cross-frame state) and then
    overwrites matched rows with the previous frame's body-frame contact
    geometry via ``replay_matched``.  Two parallel pipelines starting from
    the same state and stepping the same input must therefore evolve
    identical match indices and identical replayed contact geometry every
    frame -- this is the regression test for the sticky-mode tie-break
    determinism fix in the contact matcher.

    GPU-only and graph-captured (see
    ``test_deterministic_pipeline_500_steps`` for the rationale).
    """
    test.assertTrue(wp.get_device(device).is_cuda, "Sticky deterministic pipeline test requires a CUDA device")
    with wp.ScopedDevice(device):
        model = _build_deterministic_scene(device)

        common_kwargs = {
            "broad_phase": "nxn",
            "reduce_contacts": True,
            "rigid_contact_max": 50000,
            # contact_matching="sticky" implies deterministic=RUN_TO_RUN.
            "contact_matching": "sticky",
        }
        pipeline_a = newton.CollisionPipeline(model, **common_kwargs)
        pipeline_b = newton.CollisionPipeline(model, **common_kwargs)
        contacts_a = pipeline_a.contacts()
        contacts_b = pipeline_b.contacts()

        solver = newton.solvers.SolverXPBD(model, iterations=2, rigid_contact_relaxation=0.8)
        state_0 = model.state()
        state_1 = model.state()
        control = model.control()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)

        fps = 100
        sim_substeps = 10
        sim_dt = 1.0 / fps / sim_substeps
        assert sim_substeps % 2 == 0, (
            "Even sim_substeps required so state ref parity is preserved across the captured graph"
        )

        checked_arrays = [
            "rigid_contact_shape0",
            "rigid_contact_shape1",
            "rigid_contact_point0",
            "rigid_contact_point1",
            "rigid_contact_normal",
            "rigid_contact_offset0",
            "rigid_contact_offset1",
            "rigid_contact_margin0",
            "rigid_contact_margin1",
            "rigid_contact_match_index",
        ]

        def _frame():
            nonlocal state_0, state_1
            for _ in range(sim_substeps):
                state_0.clear_forces()
                pipeline_a.collide(state_0, contacts_a)
                pipeline_b.collide(state_0, contacts_b)
                solver.step(state_0, state_1, control, contacts_a, sim_dt)
                state_0, state_1 = state_1, state_0

        # Warm-up frame outside capture so lazy module loads / JIT
        # finish before recording.  This advances the simulation by one
        # frame; harmless for a determinism check (both pipelines see
        # the same warm-up state).
        _frame()

        with wp.ScopedCapture(device=device) as capture:
            _frame()
        graph = capture.graph

        # Sticky adds per-step work; 100 frames * 10 substeps = 1000
        # collide calls is enough to let cross-frame state accumulate
        # and exercise the resolve/replay paths thoroughly.
        num_frames = 100
        for _frame_idx in range(num_frames):
            wp.capture_launch(graph)

            count_a = int(contacts_a.rigid_contact_count.numpy()[0])
            count_b = int(contacts_b.rigid_contact_count.numpy()[0])
            test.assertEqual(
                count_a,
                count_b,
                f"Sticky contact count mismatch at frame {_frame_idx}: {count_a} vs {count_b}",
            )
            if count_a > 0:
                keys_a = pipeline_a._sort_key_array.numpy()[:count_a]
                keys_b = pipeline_b._sort_key_array.numpy()[:count_a]
                keys_match = np.array_equal(keys_a, keys_b)

                for name in checked_arrays:
                    a = getattr(contacts_a, name).numpy()[:count_a]
                    b = getattr(contacts_b, name).numpy()[:count_a]
                    if not np.array_equal(a, b):
                        diff_mask = a != b
                        diff_indices = np.argwhere(diff_mask)
                        msg = (
                            f"Sticky determinism failure in {name} at frame {_frame_idx} "
                            f"({int(np.count_nonzero(diff_mask))} elements differ, {count_a} contacts)\n"
                            f"  sort_keys_match={keys_match}\n"
                        )
                        for raw_idx in diff_indices[:5]:
                            tidx = tuple(raw_idx)
                            msg += f"  [{tidx}]: a={a[tidx]!r}  b={b[tidx]!r}\n"
                        test.assertTrue(False, msg)


add_function_test(
    TestDeterministicPipeline,
    "test_deterministic_pipeline_sticky_500_steps",
    test_deterministic_pipeline_sticky_500_steps,
    devices=get_cuda_test_devices(),
    check_output=False,
)


def test_mesh_query_tile_width_follows_geometry(test, device):
    """Use wider CUDA query tiles only when heightfields are absent."""
    mesh_builder = newton.ModelBuilder()
    mesh_builder.add_shape_mesh(body=-1, mesh=newton.Mesh.create_box(0.5, compute_inertia=False))
    mesh_model = mesh_builder.finalize(device=device)
    mesh_pipeline = newton.CollisionPipeline(mesh_model, broad_phase="nxn")

    heightfield_builder = newton.ModelBuilder()
    heightfield_builder.add_shape_heightfield(
        heightfield=newton.Heightfield(
            data=np.zeros((3, 3), dtype=np.float32),
            nrow=3,
            ncol=3,
            hx=1.0,
            hy=1.0,
            min_z=0.0,
            max_z=0.0,
        )
    )
    heightfield_model = heightfield_builder.finalize(device=device)
    heightfield_pipeline = newton.CollisionPipeline(heightfield_model, broad_phase="nxn")

    if wp.get_device(device).is_cpu:
        test.assertEqual(mesh_pipeline.narrow_phase.tile_size_mesh_convex, 1)
        test.assertEqual(heightfield_pipeline.narrow_phase.tile_size_mesh_convex, 1)
    else:
        test.assertEqual(mesh_pipeline.narrow_phase.tile_size_mesh_convex, 256)
        test.assertEqual(heightfield_pipeline.narrow_phase.tile_size_mesh_convex, 128)


add_function_test(
    TestMeshConvexMidphase,
    "test_mesh_query_tile_width_follows_geometry",
    test_mesh_query_tile_width_follows_geometry,
    devices=get_test_devices(),
    check_output=False,
)

add_function_test(
    TestMeshConvexMidphase,
    "test_mesh_convex_midphase_queries_margin_shell",
    test_mesh_convex_midphase_queries_margin_shell,
    devices=get_cuda_test_devices(),
    check_output=False,
)

add_function_test(
    TestMeshConvexMidphase,
    "test_mesh_convex_midphase_per_thread_matches_tiled",
    test_mesh_convex_midphase_per_thread_matches_tiled,
    devices=get_cuda_test_devices(),
    check_output=False,
)

add_function_test(
    TestPlanarSDFRouting,
    "test_mesh_convex_with_sdf_routes_to_sdf_contact",
    test_mesh_convex_with_sdf_routes_to_sdf_contact,
    devices=get_cuda_test_devices(),
    check_output=False,
)

add_function_test(
    TestPlanarSDFRouting,
    "test_deferred_convex_sdf_edges_use_deduplicated_topology",
    test_deferred_convex_sdf_edges_use_deduplicated_topology,
    devices=get_cuda_test_devices(),
    check_output=False,
)

add_function_test(
    TestPlanarSDFRouting,
    "test_deferred_sdf_cache_distinguishes_mesh_topology",
    test_deferred_sdf_cache_distinguishes_mesh_topology,
    devices=get_cuda_test_devices(),
    check_output=False,
)

add_function_test(
    TestPlanarSDFRouting,
    "test_scalar_sdf_texture_routes_to_sdf_contact",
    test_scalar_sdf_texture_routes_to_sdf_contact,
    devices=get_cuda_test_devices(),
    check_output=False,
)

add_function_test(
    TestPlanarSDFRouting,
    "test_mesh_convex_one_sdf_keeps_existing_route",
    test_mesh_convex_one_sdf_keeps_existing_route,
    devices=get_cuda_test_devices(),
    check_output=False,
)

add_function_test(
    TestPlanarSDFRouting,
    "test_mesh_box_with_sdf_routes_to_sdf_contact",
    test_mesh_box_with_sdf_routes_to_sdf_contact,
    devices=get_cuda_test_devices(),
    check_output=False,
)

add_function_test(
    TestPlanarSDFRouting,
    "test_box_box_with_sdf_keeps_primitive_route",
    test_box_box_with_sdf_keeps_primitive_route,
    devices=get_cuda_test_devices(),
    check_output=False,
)

add_function_test(
    TestPlanarSDFRouting,
    "test_convex_convex_with_sdf_routes_to_sdf_contact",
    test_convex_convex_with_sdf_routes_to_sdf_contact,
    devices=get_cuda_test_devices(),
    check_output=False,
)

add_function_test(
    TestContactCountEstimator,
    "test_mesh_face_contacts_fit_automatic_capacity",
    test_mesh_face_contacts_fit_automatic_capacity,
    devices=get_test_devices(),
)
add_function_test(
    TestContactCountEstimator,
    "test_buffer_usage_sizes_a_larger_batch",
    test_buffer_usage_sizes_a_larger_batch,
    devices=get_test_devices(),
)
add_function_test(
    TestContactCountEstimator,
    "test_buffer_usage_primitive_scene",
    test_buffer_usage_primitive_scene,
    devices=get_test_devices(),
)
add_function_test(
    TestContactCountEstimator,
    "test_buffer_overflow_warns",
    test_buffer_overflow_warns,
    devices=get_test_devices(),
)
add_function_test(
    TestContactCountEstimator,
    "test_buffer_usage_counts_clipped_mesh_plane_contacts",
    test_buffer_usage_counts_clipped_mesh_plane_contacts,
    devices=get_test_devices(),
)
add_function_test(
    TestContactCountEstimator,
    "test_mesh_plane_overflow_follows_custom_writer",
    test_mesh_plane_overflow_follows_custom_writer,
    devices=get_test_devices(),
    check_output=False,  # The narrow phase prints its own overflow message.
)
add_function_test(
    TestContactCountEstimator,
    "test_buffer_overflow_error_after_complete_pass",
    test_buffer_overflow_error_after_complete_pass,
    devices=get_test_devices(),
)
add_function_test(
    TestContactCountEstimator,
    "test_buffer_usage_reports_hydroelastic_stages",
    test_buffer_usage_reports_hydroelastic_stages,
    devices=get_cuda_test_devices(),
)
add_function_test(
    TestContactCountEstimator,
    "test_buffer_usage_reports_hydroelastic_hashtable_failures",
    test_buffer_usage_reports_hydroelastic_hashtable_failures,
    devices=get_cuda_test_devices(),
    check_output=False,  # The hydroelastic stage prints its own overflow message.
)
add_function_test(
    TestContactCountEstimator,
    "test_buffer_usage_reports_pre_pruned_face_overflow",
    test_buffer_usage_reports_pre_pruned_face_overflow,
    devices=get_cuda_test_devices(),
    check_output=False,  # The hydroelastic stage prints its own overflow message.
)
add_function_test(
    TestContactCountEstimator,
    "test_buffer_usage_records_graph_replays",
    test_buffer_usage_records_graph_replays,
    devices=get_cuda_test_devices(),
)
add_function_test(
    TestContactCountEstimator,
    "test_buffer_overflow_poll_counts_only_eager_calls",
    test_buffer_overflow_poll_counts_only_eager_calls,
    devices=get_cuda_test_devices(),
)
add_function_test(
    TestContactCountEstimator,
    "test_buffer_usage_reports_replayed_contact_capacity",
    test_buffer_usage_reports_replayed_contact_capacity,
    devices=get_cuda_test_devices(),
)

add_function_test(
    TestPlanarSDFRouting,
    "test_sdf_edge_pairs_get_mesh_pair_budget",
    test_sdf_edge_pairs_get_mesh_pair_budget,
    devices=get_cuda_test_devices(),
)

add_function_test(
    TestHeightfieldConvexMidphase,
    "test_heightfield_convex_midphase_queries_margin_shell_at_lateral_edge",
    test_heightfield_convex_midphase_queries_margin_shell_at_lateral_edge,
    devices=get_cuda_test_devices(),
    check_output=False,
)


def _build_cloth_over_plane(device, particle_z: float = 0.05):
    """A 5x5 cloth grid hovering just above a ground plane (particles overlap within margin)."""
    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    builder.add_cloth_grid(
        pos=wp.vec3(-0.5, -0.5, particle_z),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0, 0.0, 0.0),
        dim_x=5,
        dim_y=5,
        cell_x=0.2,
        cell_y=0.2,
        mass=0.1,
    )
    return builder.finalize(device=device)


def test_soft_contact_schema(test, device):
    """soft_contact_count is a 1-element total; unified soft_contact_indices + barycentric added."""
    model = _build_cloth_over_plane(device)
    pipeline = newton.CollisionPipeline(model, broad_phase="nxn", soft_contact_gap=0.1)
    contacts = pipeline.contacts()

    # Single total soft counter (bit-identical in shape to a build without the feature).
    test.assertEqual(tuple(contacts.soft_contact_count.shape), (1,))
    test.assertFalse(contacts._enable_rigid_soft_full_surface_contact)  # flag off by default

    # Unified record fields + the particle-only view, all sized to soft_contact_max.
    test.assertEqual(contacts.soft_contact_indices.shape[0], contacts.soft_contact_max)
    test.assertEqual(contacts.soft_contact_indices.dtype, wp.vec3i)
    test.assertEqual(contacts.soft_contact_particle.shape[0], contacts.soft_contact_max)
    test.assertEqual(contacts.soft_contact_barycentric.shape[0], contacts.soft_contact_max)

    # Rigid counter untouched and independent of the soft counter.
    test.assertEqual(tuple(contacts.rigid_contact_count.shape), (1,))

    # Flag-off collide: only the particle pass runs, so every record is a particle: (p, -1, -1).
    state = model.state()
    pipeline.collide(state, contacts)
    total = int(contacts.soft_contact_count.numpy()[0])
    test.assertGreater(total, 0)
    idx = contacts.soft_contact_indices.numpy()[:total]
    test.assertTrue(np.all(idx[:, 1] < 0))  # no edge/face records
    test.assertTrue(np.all(idx[:, 0] >= 0))
    # soft_contact_particle mirrors index slot 0 for particle contacts.
    test.assertTrue(np.array_equal(contacts.soft_contact_particle.numpy()[:total], idx[:, 0]))


soft_devices = get_test_devices()


class TestFullSurfaceSoftContact(unittest.TestCase):
    pass


add_function_test(
    TestFullSurfaceSoftContact,
    "test_soft_contact_schema",
    test_soft_contact_schema,
    devices=soft_devices,
)


# ---------------------------------------------------------------------------
# SDF optimizers (Macklin 2020) validated against a brute-force grid min.
# The brute-force reference samples phi on a fine grid and takes the argmin,
# so these isolate "does the optimizer find the minimum of phi".
# ---------------------------------------------------------------------------


def _box_sdf_np(point, half):
    """Reference box SDF (matches geometry.kernels.sdf_box) for brute-force comparison."""
    q = np.abs(point) - half
    return float(np.linalg.norm(np.maximum(q, 0.0)) + min(max(q[0], q[1], q[2]), 0.0))


@wp.kernel
def _edge_opt_kernel(
    geo: wp.int32,
    scale: wp.vec3,
    p: wp.vec3,
    q: wp.vec3,
    shape_sdf_index: wp.int32,
    table: wp.array[TextureSDFData],
    n_iter: wp.int32,
    out_u: wp.array[float],
    out_phi: wp.array[float],
    out_x: wp.array[wp.vec3],
):
    u, x, phi, _grad = optimize_edge_sdf(geo, scale, p, q, shape_sdf_index, table, n_iter)
    out_u[0] = u
    out_phi[0] = phi
    out_x[0] = x


@wp.kernel
def _face_opt_kernel(
    geo: wp.int32,
    scale: wp.vec3,
    a: wp.vec3,
    b: wp.vec3,
    c: wp.vec3,
    shape_sdf_index: wp.int32,
    table: wp.array[TextureSDFData],
    n_iter: wp.int32,
    ls_iter: wp.int32,
    out_bary: wp.array[wp.vec3],
    out_phi: wp.array[float],
    out_x: wp.array[wp.vec3],
):
    bary, x, phi, _grad = optimize_face_sdf(geo, scale, a, b, c, shape_sdf_index, table, n_iter, ls_iter)
    out_bary[0] = bary
    out_phi[0] = phi
    out_x[0] = x


def _empty_sdf_table(device):
    return wp.zeros(0, dtype=TextureSDFData, device=device)


@wp.kernel
def _soft_feature_aabb_miss_kernel(
    shape_type: wp.array[wp.int32],
    shape_gap: wp.array[float],
    shape_aabb_lower: wp.array[wp.vec3],
    shape_aabb_upper: wp.array[wp.vec3],
    feature_lower: wp.vec3,
    feature_upper: wp.vec3,
    margin: float,
    radius: float,
    out: wp.array[wp.int32],
):
    out[0] = 0
    if _soft_feature_aabb_misses_shape(
        shape_type[0],
        0,
        shape_gap,
        shape_aabb_lower,
        shape_aabb_upper,
        feature_lower,
        feature_upper,
        margin,
        radius,
    ):
        out[0] = 1


def _eval_soft_feature_aabb_miss(
    device, geo: GeoType, gap: float, feature_lower: wp.vec3, feature_upper: wp.vec3
) -> bool:
    shape_type = wp.array([int(geo)], dtype=wp.int32, device=device)
    shape_gap = wp.array([gap], dtype=float, device=device)
    shape_aabb_lower = wp.array([wp.vec3(-0.45, -0.45, -0.45)], dtype=wp.vec3, device=device)
    shape_aabb_upper = wp.array([wp.vec3(0.45, 0.45, 0.45)], dtype=wp.vec3, device=device)
    out = wp.zeros(1, dtype=wp.int32, device=device)
    wp.launch(
        _soft_feature_aabb_miss_kernel,
        dim=1,
        inputs=[
            shape_type,
            shape_gap,
            shape_aabb_lower,
            shape_aabb_upper,
            feature_lower,
            feature_upper,
            0.1,
            0.05,
        ],
        outputs=[out],
        device=device,
    )
    return bool(out.numpy()[0])


def test_soft_feature_aabb_cull_boundary(test, device):
    """AABB touching is retained, negative shape gaps are restored, and planes bypass the cull."""
    # expansion = soft margin + radius + max(0, -gap) = 0.55. At x=1.0 the expanded feature lower
    # exactly touches the rigid upper bound 0.45 and must be retained; a small separation may reject.
    point = wp.vec3(1.0, 0.0, 0.0)
    test.assertFalse(_eval_soft_feature_aabb_miss(device, GeoType.BOX, -0.4, point, point))
    separated = wp.vec3(1.0001, 0.0, 0.0)
    test.assertTrue(_eval_soft_feature_aabb_miss(device, GeoType.BOX, -0.4, separated, separated))
    far = wp.vec3(100.0, 100.0, 100.0)
    test.assertFalse(_eval_soft_feature_aabb_miss(device, GeoType.PLANE, -0.4, far, far))


def test_optimize_edge_sdf_box(test, device):
    """Golden-section edge optimizer finds the deepest point of phi along the segment."""
    half = (0.5, 0.5, 0.5)
    p = (0.8, 0.0, 0.0)
    q = (0.0, 0.8, 0.0)
    out_u = wp.zeros(1, dtype=float, device=device)
    out_phi = wp.zeros(1, dtype=float, device=device)
    out_x = wp.zeros(1, dtype=wp.vec3, device=device)
    wp.launch(
        _edge_opt_kernel,
        dim=1,
        inputs=[
            int(GeoType.BOX),
            wp.vec3(*half),
            wp.vec3(*p),
            wp.vec3(*q),
            -1,
            _empty_sdf_table(device),
            SDF_EDGE_ITERS,
        ],
        outputs=[out_u, out_phi, out_x],
        device=device,
    )
    phi_opt = float(out_phi.numpy()[0])
    pa, qa, ha = np.array(p), np.array(q), np.array(half)
    phi_brute = min(_box_sdf_np((1.0 - u) * pa + u * qa, ha) for u in np.linspace(0.0, 1.0, 20001))
    test.assertLess(abs(phi_opt - phi_brute), 1.0e-4)


def test_optimize_face_sdf_box(test, device):
    """Frank-Wolfe face optimizer finds the deepest point of phi over the triangle."""
    half = (0.5, 0.5, 0.5)
    a = (0.9, 0.0, 0.0)
    b = (0.0, 0.9, 0.0)
    c = (0.0, 0.0, 0.9)
    out_bary = wp.zeros(1, dtype=wp.vec3, device=device)
    out_phi = wp.zeros(1, dtype=float, device=device)
    out_x = wp.zeros(1, dtype=wp.vec3, device=device)
    wp.launch(
        _face_opt_kernel,
        dim=1,
        inputs=[
            int(GeoType.BOX),
            wp.vec3(*half),
            wp.vec3(*a),
            wp.vec3(*b),
            wp.vec3(*c),
            -1,
            _empty_sdf_table(device),
            SDF_FACE_ITERS,
            SDF_LS_ITERS,
        ],
        outputs=[out_bary, out_phi, out_x],
        device=device,
    )
    phi_opt = float(out_phi.numpy()[0])
    aa, ba, ca, ha = np.array(a), np.array(b), np.array(c), np.array(half)
    n = 200
    best = min(
        _box_sdf_np((i / n) * aa + (j / n) * ba + (1.0 - i / n - j / n) * ca, ha)
        for i in range(n + 1)
        for j in range(n + 1 - i)
    )
    test.assertLess(abs(phi_opt - best), 2.0e-3)


def _sphere_sdf_np(point, radius):
    """Reference sphere SDF (matches geometry.kernels.sdf_sphere)."""
    return float(np.linalg.norm(point) - radius)


def test_optimize_edge_sdf_sphere(test, device):
    """Golden-section on a smooth field finds the segment's closest approach to the sphere."""
    r = 0.5
    p = (1.0, 0.5, 0.0)
    q = (0.5, 1.0, 0.3)
    out_u = wp.zeros(1, dtype=float, device=device)
    out_phi = wp.zeros(1, dtype=float, device=device)
    out_x = wp.zeros(1, dtype=wp.vec3, device=device)
    wp.launch(
        _edge_opt_kernel,
        dim=1,
        inputs=[
            int(GeoType.SPHERE),
            wp.vec3(r, r, r),
            wp.vec3(*p),
            wp.vec3(*q),
            -1,
            _empty_sdf_table(device),
            SDF_EDGE_ITERS,
        ],
        outputs=[out_u, out_phi, out_x],
        device=device,
    )
    phi_opt = float(out_phi.numpy()[0])
    pa, qa = np.array(p), np.array(q)
    phi_brute = min(_sphere_sdf_np((1.0 - u) * pa + u * qa, r) for u in np.linspace(0.0, 1.0, 20001))
    test.assertLess(abs(phi_opt - phi_brute), 1.0e-4)


def test_optimize_face_sdf_sphere(test, device):
    """Frank-Wolfe on a smooth field moves to a non-centroid optimum (asymmetric triangle)."""
    r = 0.5
    a = (1.0, 0.0, 0.2)
    b = (0.0, 1.0, 0.2)
    c = (0.3, 0.3, 1.2)
    out_bary = wp.zeros(1, dtype=wp.vec3, device=device)
    out_phi = wp.zeros(1, dtype=float, device=device)
    out_x = wp.zeros(1, dtype=wp.vec3, device=device)
    wp.launch(
        _face_opt_kernel,
        dim=1,
        inputs=[
            int(GeoType.SPHERE),
            wp.vec3(r, r, r),
            wp.vec3(*a),
            wp.vec3(*b),
            wp.vec3(*c),
            -1,
            _empty_sdf_table(device),
            SDF_FACE_ITERS,
            SDF_LS_ITERS,
        ],
        outputs=[out_bary, out_phi, out_x],
        device=device,
    )
    phi_opt = float(out_phi.numpy()[0])
    aa, ba, ca = np.array(a), np.array(b), np.array(c)
    n = 200
    best = min(
        _sphere_sdf_np((i / n) * aa + (j / n) * ba + (1.0 - i / n - j / n) * ca, r)
        for i in range(n + 1)
        for j in range(n + 1 - i)
    )
    # Face Frank-Wolfe tail at SDF_FACE_ITERS on a smooth field (~6.5e-3 at 12 iterations for this 1.4 m
    # triangle on a 0.5 m sphere); ample for contact-within-margin.
    test.assertLess(abs(phi_opt - best), 1.0e-2)


# ---------------------------------------------------------------------------
# Edge + face pass kernels (record emission).
# ---------------------------------------------------------------------------


def test_edge_face_passes_box(test, device):
    """A cloth sheet inside a box: every unique soft edge and triangle emits exactly one record."""
    builder = newton.ModelBuilder()
    builder.add_shape_box(
        body=-1, xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()), hx=0.5, hy=0.5, hz=0.5
    )
    builder.add_cloth_grid(
        pos=wp.vec3(-0.4, -0.4, 0.45),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0, 0.0, 0.0),
        dim_x=4,
        dim_y=4,
        cell_x=0.2,
        cell_y=0.2,
        mass=0.1,
    )
    model = builder.finalize(device=device)
    # Large fixed buffer to isolate the kernels; the flag-aware default sizing is covered separately.
    pipeline = newton.CollisionPipeline(model, broad_phase="nxn", soft_contact_gap=0.1, soft_contact_max=4096)
    contacts = pipeline.contacts()
    state = model.state()
    contacts.soft_contact_count.zero_()
    edge_pairs = _build_soft_edge_rigid_contact_pairs(model)
    face_pairs = _build_soft_face_rigid_contact_pairs(model)
    face_fallback_tids = wp.empty(len(face_pairs), dtype=wp.int32, device=device)
    face_fallback_count = wp.zeros(1, dtype=wp.int32, device=device)
    # Isolated launch (no particle pass), so this pass's tids start at 0.
    with wp.Tape() as tape:
        launch_soft_ef_contacts(
            model=model,
            state=state,
            contacts=contacts,
            margin=0.1,
            device=device,
            edge_pairs=edge_pairs,
            face_pairs=face_pairs,
            sdf_fallback_tids=face_fallback_tids,
            sdf_fallback_count=face_fallback_count,
            n_particle_pairs=0,
        )
    test.assertEqual(tape.launches, [])
    # Small candidate sets stay fused instead of paying compaction launch overhead.
    test.assertEqual(int(face_fallback_count.numpy()[0]), 0)

    total = int(contacts.soft_contact_count.numpy()[0])
    idx = contacts.soft_contact_indices.numpy()[:total]
    # Records self-describe by -1 padding: edge (v0, v1, -1), face (v0, v1, v2).
    n_edge = int(np.sum((idx[:, 1] >= 0) & (idx[:, 2] < 0)))
    n_face = int(np.sum(idx[:, 2] >= 0))
    n_edges = model.edge_count
    # Structural dedup: the sheet is entirely inside the box, so every unique edge / triangle
    # emits exactly once (one thread per unique edge / triangle).
    test.assertEqual(n_edge, n_edges)
    test.assertEqual(n_face, model.tri_count)
    test.assertEqual(n_edge + n_face, total)  # no particle records in this isolated launch

    barys = contacts.soft_contact_barycentric.numpy()[:total]
    normals = contacts.soft_contact_normal.numpy()[:total]
    body_pos = contacts.soft_contact_body_pos.numpy()[:total]
    half = np.array([0.5, 0.5, 0.5])
    n_particles = model.particle_count

    for i in range(total):
        c = idx[i]
        n_valid = int(np.sum(c >= 0))
        test.assertIn(n_valid, (2, 3))  # edge or face
        for k in range(n_valid):
            test.assertTrue(0 <= int(c[k]) < n_particles)  # corners are soft particle ids
        test.assertAlmostEqual(float(barys[i].sum()), 1.0, places=4)
        test.assertGreater(float(normals[i][2]), 0.99)  # +z face of the box
        test.assertLess(abs(_box_sdf_np(body_pos[i], half)), 1.0e-2)  # closest point on the box surface


def test_specialized_edge_face_contacts_match_fused(test, device):
    """Generic and geometry-specialized compact work must reproduce fused edge/face contacts."""
    builder = newton.ModelBuilder()
    builder.add_shape_box(body=-1, hx=0.5, hy=0.5, hz=0.5)
    builder.add_cloth_grid(
        pos=wp.vec3(-0.4, -0.4, 0.45),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0),
        dim_x=4,
        dim_y=4,
        cell_x=0.2,
        cell_y=0.2,
        mass=0.1,
    )
    model = builder.finalize(device=device)
    pipeline = newton.CollisionPipeline(model, broad_phase="nxn", soft_contact_gap=0.1, soft_contact_max=4096)
    contacts = pipeline.contacts()
    state = model.state()
    edge_pairs = _build_soft_edge_rigid_contact_pairs(model)
    face_pairs = _build_soft_face_rigid_contact_pairs(model)
    fallback_tids = wp.empty(max(len(edge_pairs), len(face_pairs)), dtype=wp.int32, device=device)
    fallback_count = wp.zeros(1, dtype=wp.int32, device=device)

    def run(compaction_threshold, specialize=False):
        contacts.soft_contact_count.zero_()

        def launch():
            launch_soft_ef_contacts(
                model=model,
                state=state,
                contacts=contacts,
                margin=0.1,
                device=device,
                edge_pairs=edge_pairs,
                face_pairs=face_pairs,
                sdf_fallback_tids=fallback_tids,
                sdf_fallback_count=fallback_count,
                n_particle_pairs=0,
                edge_sdf_geo_types=(int(GeoType.BOX),) if specialize else None,
                face_sdf_geo_types=(int(GeoType.BOX),) if specialize else None,
            )

        with (
            mock.patch("newton._src.geometry.soft_contacts_sdf._SDF_COMPACTION_MIN_PAIRS", compaction_threshold),
            mock.patch("newton._src.geometry.soft_contacts_sdf._SDF_SPECIALIZATION_MIN_PAIRS_PER_GEO", 0),
        ):
            if compaction_threshold == 0:
                with wp.ScopedCapture(device=device) as capture:
                    launch()
                wp.capture_launch(capture.graph)
            else:
                launch()
        wp.synchronize_device(device)
        count = int(contacts.soft_contact_count.numpy()[0])
        indices = contacts.soft_contact_indices.numpy()[:count]
        shapes = contacts.soft_contact_shape.numpy()[:count]
        order = np.lexsort((indices[:, 2], indices[:, 1], indices[:, 0], shapes))
        return (
            int(fallback_count.numpy()[0]),
            shapes[order].copy(),
            indices[order].copy(),
            contacts.soft_contact_barycentric.numpy()[:count][order].copy(),
            contacts.soft_contact_body_pos.numpy()[:count][order].copy(),
            contacts.soft_contact_normal.numpy()[:count][order].copy(),
        )

    fused = run(10**9)
    compact_generic = run(0)
    compact_specialized = run(0, specialize=True)
    test.assertEqual(fused[0], 0)
    test.assertGreater(compact_generic[0], 0)
    test.assertGreater(compact_specialized[0], 0)
    for compact in (compact_generic, compact_specialized):
        for fused_array, compact_array in zip(fused[1:], compact[1:], strict=True):
            np.testing.assert_array_equal(compact_array, fused_array)
    # An unavailable workspace must fall back to direct evaluation without dropping contacts.
    fallback_tids = wp.empty(0, dtype=wp.int32, device=device)
    fallback_count.zero_()
    no_workspace = run(0)
    test.assertEqual(no_workspace[0], 0)
    for expected, actual in zip(fused[1:], no_workspace[1:], strict=True):
        np.testing.assert_array_equal(actual, expected)


def test_edge_face_respect_shape_margin(test, device):
    """EDGE/FACE culls must include the per-shape margin (#2994) like the legacy particle pass:
    a sheet beyond ``soft_contact_gap`` but within ``soft_contact_gap + shape margin``
    must still emit every edge/face record."""
    margin = 0.05
    shape_margin = 0.2
    builder = newton.ModelBuilder()
    builder.default_particle_radius = 0.01
    builder.add_shape_box(
        body=-1,
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()),
        hx=0.5,
        hy=0.5,
        hz=0.5,
        cfg=newton.ModelBuilder.ShapeConfig(margin=shape_margin),
    )
    # Sheet 0.15 above the box top face: outside margin + radius (0.06), inside
    # margin + shape_margin + radius (0.26).
    builder.add_cloth_grid(
        pos=wp.vec3(-0.4, -0.4, 0.65),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0, 0.0, 0.0),
        dim_x=4,
        dim_y=4,
        cell_x=0.2,
        cell_y=0.2,
        mass=0.1,
    )
    model = builder.finalize(device=device)
    pipeline = newton.CollisionPipeline(model, broad_phase="nxn", soft_contact_gap=margin, soft_contact_max=4096)
    contacts = pipeline.contacts()
    state = model.state()
    contacts.soft_contact_count.zero_()
    edge_pairs = _build_soft_edge_rigid_contact_pairs(model)
    face_pairs = _build_soft_face_rigid_contact_pairs(model)
    face_fallback_tids = wp.empty(len(face_pairs), dtype=wp.int32, device=device)
    face_fallback_count = wp.zeros(1, dtype=wp.int32, device=device)
    launch_soft_ef_contacts(
        model=model,
        state=state,
        contacts=contacts,
        margin=margin,
        device=device,
        edge_pairs=edge_pairs,
        face_pairs=face_pairs,
        sdf_fallback_tids=face_fallback_tids,
        sdf_fallback_count=face_fallback_count,
        n_particle_pairs=0,
    )

    # Sanity: the gap really is beyond the threshold without the shape margin, so any record
    # emitted below can only come from the per-shape margin term.
    max_radius = float(model.particle_radius.numpy().max())
    test.assertGreater(0.15, margin + max_radius)

    total = int(contacts.soft_contact_count.numpy()[0])
    idx = contacts.soft_contact_indices.numpy()[:total]
    n_edge = int(np.sum((idx[:, 1] >= 0) & (idx[:, 2] < 0)))
    n_face = int(np.sum(idx[:, 2] >= 0))
    test.assertEqual(n_edge, model.edge_count)
    test.assertEqual(n_face, model.tri_count)


# ---------------------------------------------------------------------------
# Dispatch flag — backward-compat (bit-for-bit) and full-surface regression.
# ---------------------------------------------------------------------------


def _sorted_particle_records(contacts, c0):
    """Particle-range records sorted by particle id (emission order is non-deterministic on GPU).

    The particle pass runs first, so the first ``c0`` records are the particle contacts.
    """
    prim = contacts.soft_contact_particle.numpy()[:c0]
    order = np.argsort(prim, kind="stable")
    return (
        prim[order],
        contacts.soft_contact_shape.numpy()[:c0][order],
        contacts.soft_contact_body_pos.numpy()[:c0][order],
        contacts.soft_contact_normal.numpy()[:c0][order],
    )


def test_backward_compat_bit_for_bit(test, device):
    """Flag on vs off (same buffer): the particle range is bit-identical; on only adds E/F records."""
    builder = newton.ModelBuilder()
    builder.add_shape_box(
        body=-1, xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()), hx=0.5, hy=0.5, hz=0.5
    )
    builder.add_cloth_grid(
        pos=wp.vec3(-0.4, -0.4, 0.45),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0, 0.0, 0.0),
        dim_x=4,
        dim_y=4,
        cell_x=0.2,
        cell_y=0.2,
        mass=0.1,
    )
    model = builder.finalize(device=device)
    state = model.state()

    # The flag is fixed at construction, so off vs on are two separately-sized pipelines.
    pipeline_off = newton.CollisionPipeline(
        model, broad_phase="nxn", soft_contact_gap=0.1, enable_rigid_soft_full_surface_contact=False
    )
    contacts_off = pipeline_off.contacts()
    pipeline_off.collide(state, contacts_off)
    c0 = int(contacts_off.soft_contact_count.numpy()[0])
    test.assertGreater(c0, 0)
    # Flag off: every record is a particle contact (p, -1, -1).
    test.assertTrue(np.all(contacts_off.soft_contact_indices.numpy()[:c0][:, 1] < 0))
    prim_off, shape_off, pos_off, nrm_off = _sorted_particle_records(contacts_off, c0)

    pipeline_on = newton.CollisionPipeline(
        model, broad_phase="nxn", soft_contact_gap=0.1, enable_rigid_soft_full_surface_contact=True
    )
    contacts_on = pipeline_on.contacts()
    pipeline_on.collide(state, contacts_on)
    total_on = int(contacts_on.soft_contact_count.numpy()[0])
    idx_on = contacts_on.soft_contact_indices.numpy()[:total_on]
    n_particle_on = int(np.sum(idx_on[:, 1] < 0))
    test.assertEqual(n_particle_on, c0)  # particle-contact count unchanged; E/F only added
    prim_on, shape_on, pos_on, nrm_on = _sorted_particle_records(contacts_on, c0)

    # Bit-identical particle range (same legacy kernel, same inputs; particle records come first).
    test.assertTrue(np.array_equal(prim_on, prim_off))
    test.assertTrue(np.array_equal(shape_on, shape_off))
    test.assertTrue(np.array_equal(pos_on, pos_off))
    test.assertTrue(np.array_equal(nrm_on, nrm_off))
    # Flag on only ADDS edge/face records.
    test.assertGreater(total_on - n_particle_on, 0)


def test_full_surface_catches_what_particles_miss(test, device):
    """A soft quad spanning a box with all corners outside margin: per-particle misses, E/F catches."""
    builder = newton.ModelBuilder()
    builder.add_shape_box(
        body=-1, xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()), hx=0.5, hy=0.5, hz=0.5
    )
    # 1x1 cloth = one quad (2 tris); corners at (+-1, +-1, 0.45) are far outside the box margin,
    # but the quad's interior/diagonal cross the box's +z face within margin.
    builder.add_cloth_grid(
        pos=wp.vec3(-1.0, -1.0, 0.45),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0, 0.0, 0.0),
        dim_x=1,
        dim_y=1,
        cell_x=2.0,
        cell_y=2.0,
        mass=0.1,
    )
    model = builder.finalize(device=device)
    state = model.state()

    # Per-particle path alone (flag off at construction): every corner is outside margin -> no contact.
    pipeline_off = newton.CollisionPipeline(
        model, broad_phase="nxn", soft_contact_gap=0.1, enable_rigid_soft_full_surface_contact=False
    )
    contacts_off = pipeline_off.contacts()
    pipeline_off.collide(state, contacts_off)
    test.assertEqual(int(contacts_off.soft_contact_count.numpy()[0]), 0)

    # Full-surface path (flag on): the edge/face passes detect the crossing the particles miss.
    pipeline_on = newton.CollisionPipeline(
        model, broad_phase="nxn", soft_contact_gap=0.1, enable_rigid_soft_full_surface_contact=True
    )
    contacts_on = pipeline_on.contacts()
    pipeline_on.collide(state, contacts_on)
    total = int(contacts_on.soft_contact_count.numpy()[0])
    idx = contacts_on.soft_contact_indices.numpy()[:total]
    test.assertEqual(int(np.sum(idx[:, 1] < 0)), 0)  # still no per-particle contact
    test.assertGreater(total, 0)  # caught by edge/face


def test_sphere_face_contact_is_exact(test, device):
    """A face contact against a sphere uses the exact closest point and barycentric coordinates."""
    builder = newton.ModelBuilder()
    builder.add_shape_sphere(body=-1, radius=0.2)
    a = builder.add_particle(wp.vec3(-1.0, -1.0, 0.25), wp.vec3(0.0), 0.1, radius=0.0)
    b = builder.add_particle(wp.vec3(1.0, -1.0, 0.25), wp.vec3(0.0), 0.1, radius=0.0)
    c = builder.add_particle(wp.vec3(0.0, 1.0, 0.25), wp.vec3(0.0), 0.1, radius=0.0)
    builder.add_triangle(a, b, c)
    model = builder.finalize(device=device)
    pipeline = newton.CollisionPipeline(
        model, broad_phase="nxn", soft_contact_gap=0.1, enable_rigid_soft_full_surface_contact=True
    )
    contacts = pipeline.contacts()
    pipeline.collide(model.state(), contacts)

    total = int(contacts.soft_contact_count.numpy()[0])
    indices = contacts.soft_contact_indices.numpy()[:total]
    face_rows = np.flatnonzero(indices[:, 2] >= 0)
    test.assertEqual(len(face_rows), 1)
    row = int(face_rows[0])
    np.testing.assert_allclose(contacts.soft_contact_barycentric.numpy()[row], np.array((0.25, 0.25, 0.5)), atol=1.0e-6)
    np.testing.assert_allclose(contacts.soft_contact_body_pos.numpy()[row], np.array((0.0, 0.0, 0.2)), atol=1.0e-6)
    np.testing.assert_allclose(contacts.soft_contact_normal.numpy()[row], np.array((0.0, 0.0, 1.0)), atol=1.0e-6)


for _name, _fn in (
    ("test_soft_feature_aabb_cull_boundary", test_soft_feature_aabb_cull_boundary),
    ("test_optimize_edge_sdf_box", test_optimize_edge_sdf_box),
    ("test_optimize_face_sdf_box", test_optimize_face_sdf_box),
    ("test_optimize_edge_sdf_sphere", test_optimize_edge_sdf_sphere),
    ("test_optimize_face_sdf_sphere", test_optimize_face_sdf_sphere),
    ("test_edge_face_passes_box", test_edge_face_passes_box),
    ("test_edge_face_respect_shape_margin", test_edge_face_respect_shape_margin),
    ("test_backward_compat_bit_for_bit", test_backward_compat_bit_for_bit),
    ("test_full_surface_catches_what_particles_miss", test_full_surface_catches_what_particles_miss),
    ("test_sphere_face_contact_is_exact", test_sphere_face_contact_is_exact),
):
    add_function_test(TestFullSurfaceSoftContact, _name, _fn, devices=soft_devices)


add_function_test(
    TestFullSurfaceSoftContact,
    "test_specialized_edge_face_contacts_match_fused",
    test_specialized_edge_face_contacts_match_fused,
    devices=[device for device in soft_devices if device.is_cuda],
)

# ---------------------------------------------------------------------------
# Mesh volume-SDF provisioning at finalize. Texture SDFs are CUDA-only.
# ---------------------------------------------------------------------------


def test_mesh_sdf_provisioned_and_emits(test, device):
    """A participating MESH shape gets a volume SDF baked at finalize and emits EDGE/FACE records."""
    box_mesh = newton.Mesh.create_box(0.5, 0.5, 0.5)
    builder = newton.ModelBuilder()
    mesh_shape = builder.add_shape_mesh(body=-1, mesh=box_mesh)
    builder.add_cloth_grid(
        pos=wp.vec3(-0.4, -0.4, 0.45),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0, 0.0, 0.0),
        dim_x=4,
        dim_y=4,
        cell_x=0.2,
        cell_y=0.2,
        mass=0.1,
    )
    configure_sdf_for_collision_shapes(builder)
    model = builder.finalize(device=device)
    # The participating mesh now carries a provisioned volume SDF.
    test.assertGreaterEqual(int(model._shape_sdf_index.numpy()[mesh_shape]), 0)

    pipeline = newton.CollisionPipeline(
        model, broad_phase="nxn", soft_contact_gap=0.1, enable_rigid_soft_full_surface_contact=True
    )
    contacts = pipeline.contacts()
    state = model.state()
    pipeline.collide(state, contacts)
    total = int(contacts.soft_contact_count.numpy()[0])
    idx = contacts.soft_contact_indices.numpy()[:total]
    # The mesh's volume SDF feeds the edge/face passes -> edge/face records emitted.
    test.assertGreater(int(np.sum(idx[:, 1] >= 0)), 0)


def test_force_sdf_provisions_collision_meshes(test, device):
    """ShapeConfig.configure_sdf(force_sdf=True) marks a mesh/convex COLLIDE_PARTICLES shape for SDF
    construction; analytic primitives are skipped (builder-level; no SDF is built here)."""
    builder = newton.ModelBuilder()
    cfg = newton.ModelBuilder.ShapeConfig()
    cfg.configure_sdf(force_sdf=True)
    m0 = builder.add_shape_mesh(body=-1, mesh=newton.Mesh.create_box(0.5, 0.5, 0.5), cfg=cfg)
    m1 = builder.add_shape_mesh(body=-1, mesh=newton.Mesh.create_box(0.5, 0.5, 0.5))  # default cfg, no force_sdf
    box = builder.add_shape_box(body=-1, hx=0.5, hy=0.5, hz=0.5, cfg=cfg)  # analytic: never provisioned

    test.assertTrue(builder.shape_force_sdf[m0])
    test.assertFalse(builder.shape_force_sdf[m1])
    # force_sdf on an analytic shape is captured but harmless: finalize only builds mesh/convex SDFs.
    test.assertTrue(builder.shape_force_sdf[box])

    # configure_sdf still rejects both resolution knobs at once.
    with test.assertRaises(ValueError):
        newton.ModelBuilder.ShapeConfig().configure_sdf(max_resolution=64, target_voxel_size=0.01)


def test_particle_only_mesh_sdf_emits_full_surface_contacts(test, device):
    """Preserve prebuilt SDFs and emit accurate edge/face contacts for particle-only meshes."""
    for provisioning in ("prebuilt", "deferred", "force_sdf"):
        with test.subTest(provisioning=provisioning):
            mesh = newton.Mesh.create_box(0.5, 0.5, 0.5)
            if provisioning == "prebuilt":
                mesh.build_sdf(max_resolution=32, device=device)
            builder = newton.ModelBuilder()
            cfg = newton.ModelBuilder.ShapeConfig(has_shape_collision=False, has_particle_collision=True)
            cfg.configure_sdf(force_sdf=provisioning != "deferred")
            shape = builder.add_shape_mesh(body=-1, mesh=mesh, scale=(1.0, 1.0, 2.0), cfg=cfg)
            if provisioning == "deferred":
                # Exercise retained internal provisioning; ShapeConfig rejects mesh resolution settings.
                builder.shape_sdf_max_resolution[shape] = 32
            builder.add_cloth_grid(
                # Cover rigid vertices and edges to exercise exact face-vertex and
                # edge-edge contacts as well as vertex-face contacts.
                pos=wp.vec3(-0.6, -0.6, 1.03),
                rot=wp.quat_identity(),
                vel=wp.vec3(0.0),
                dim_x=2,
                dim_y=2,
                cell_x=0.6,
                cell_y=0.6,
                mass=0.1,
            )
            model = builder.finalize(device=device)
            sdf_idx = int(model._shape_sdf_index.numpy()[shape])
            test.assertGreaterEqual(sdf_idx, 0)
            test.assertIsNotNone(model._texture_sdf_coarse_textures[sdf_idx])
            if provisioning == "prebuilt":
                test.assertIs(model._texture_sdf_coarse_textures[sdf_idx], mesh.sdf._coarse_texture)
            else:
                test.assertIsNone(mesh.sdf)

            pipeline = newton.CollisionPipeline(
                model, broad_phase="nxn", soft_contact_gap=0.06, enable_rigid_soft_full_surface_contact=True
            )
            contacts = pipeline.contacts()
            pipeline.collide(model.state(), contacts)
            total = int(contacts.soft_contact_count.numpy()[0])
            indices = contacts.soft_contact_indices.numpy()[:total]
            edge_contacts = (indices[:, 1] >= 0) & (indices[:, 2] < 0)
            face_contacts = indices[:, 2] >= 0
            test.assertTrue(np.any(edge_contacts))
            test.assertTrue(np.any(face_contacts))
            surface_z = contacts.soft_contact_body_pos.numpy()[:total, 2][edge_contacts | face_contacts]
            np.testing.assert_allclose(surface_z, 1.0, atol=5.0e-3)


@requires("pxr.Usd")
def test_particle_only_usd_mesh_sdf_near_surface_contacts(test, device):
    """Keep imported mesh contact normals unit length and contact points on the surface."""
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics

    mesh = newton.Mesh.create_box(0.5, 0.5, 0.5)
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    prim = UsdGeom.Mesh.Define(stage, "/Collider")
    prim.CreatePointsAttr(mesh.vertices.tolist())
    prim.CreateFaceVertexCountsAttr([3] * (len(mesh.indices) // 3))
    prim.CreateFaceVertexIndicesAttr(mesh.indices.tolist())
    prim.AddScaleOp().Set((1.0, 1.0, 2.0))
    UsdPhysics.CollisionAPI.Apply(prim.GetPrim())
    resolution_attr = prim.GetPrim().CreateAttribute("newton:sdfMaxResolution", Sdf.ValueTypeNames.Int)

    for resolution in (32, 64, 128):
        with test.subTest(resolution=resolution):
            resolution_attr.Set(resolution)
            builder = newton.ModelBuilder()
            imported = builder.add_usd(stage, load_visual_shapes=False)
            shape = imported["path_shape_map"]["/Collider"]
            test.assertEqual(builder.shape_sdf_max_resolution[shape], resolution)
            builder.shape_flags[shape] &= ~ShapeFlags.COLLIDE_SHAPES
            builder.add_cloth_grid(
                # Rigid vertices must overlap the cloth for exact face-vertex contacts.
                pos=wp.vec3(-0.6, -0.6, 0.9995),
                rot=wp.quat_identity(),
                vel=wp.vec3(0.0),
                dim_x=2,
                dim_y=2,
                cell_x=0.6,
                cell_y=0.6,
                mass=0.1,
            )
            model = builder.finalize(device=device)
            pipeline = newton.CollisionPipeline(
                model, broad_phase="nxn", soft_contact_gap=0.01, enable_rigid_soft_full_surface_contact=True
            )
            contacts = pipeline.contacts()
            pipeline.collide(model.state(), contacts)
            count = int(contacts.soft_contact_count.numpy()[0])
            indices = contacts.soft_contact_indices.numpy()[:count]
            test.assertTrue(np.any((indices[:, 1] >= 0) & (indices[:, 2] < 0)))
            test.assertTrue(np.any(indices[:, 2] >= 0))
            full_surface = indices[:, 1] >= 0
            normals = contacts.soft_contact_normal.numpy()[:count][full_surface]
            np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.0, atol=1.0e-5)
            positions = contacts.soft_contact_body_pos.numpy()[:count][full_surface]
            # Crossing soft edges can also contact the box's side faces below its top.
            half_extents = np.array([0.5, 0.5, 1.0])
            np.testing.assert_allclose(np.max(np.abs(positions) / half_extents, axis=1), 1.0, atol=5.0e-5)
            np.testing.assert_allclose(
                contacts.soft_contact_body_pos.numpy()[:count][indices[:, 2] >= 0, 2], 1.0, atol=5.0e-5
            )


def test_particle_only_convex_sdf_preserves_voxel_size(test, device):
    """Preserve deferred SDF resolution and distances for a scaled particle-only convex mesh."""
    mesh = newton.Mesh.create_box(0.5, 0.5, 0.5, duplicate_vertices=True, compute_inertia=False)
    scale = np.array([1.0, 1.0, 2.0], dtype=np.float32)
    target_voxel_size = 0.05
    builder = newton.ModelBuilder()
    cfg = newton.ModelBuilder.ShapeConfig(has_shape_collision=False, has_particle_collision=True)
    shape = builder.add_shape_convex_hull(body=-1, mesh=mesh, scale=tuple(scale), cfg=cfg)
    # Exercise retained internal provisioning; ShapeConfig rejects mesh resolution settings.
    builder.shape_sdf_target_voxel_size[shape] = target_voxel_size
    model = builder.finalize(device=device)

    convex_mesh = model._mesh_keep_alive[0]
    test.assertEqual(convex_mesh.points.shape[0], 8)
    test.assertLess(int(convex_mesh.indices.numpy().max()), 8)
    test.assertIsNone(mesh.sdf)
    sdf_idx = int(model._shape_sdf_index.numpy()[shape])
    test.assertGreaterEqual(sdf_idx, 0)
    sdf = model._texture_sdf_data.numpy()[sdf_idx]
    # The requested voxel size is in meters, including the shape's nonuniform scale.
    physical_voxel_size = sdf["voxel_size"] * (1.0 if sdf["scale_baked"] else scale)
    test.assertLessEqual(float(np.max(physical_voxel_size)), target_voxel_size + 1.0e-6)

    out_phi = wp.zeros(1, dtype=float, device=device)
    out_grad = wp.zeros(1, dtype=wp.vec3, device=device)
    for distance in (-0.03, 0.03):
        with test.subTest(distance=distance):
            wp.launch(
                _eval_shape_sdf_kernel,
                dim=1,
                inputs=[
                    int(GeoType.CONVEX_MESH),
                    wp.vec3(*scale),
                    wp.vec3(0.0, 0.0, 1.0 + distance),
                    sdf_idx,
                    model._texture_sdf_data,
                ],
                outputs=[out_phi, out_grad],
                device=device,
            )
            test.assertAlmostEqual(float(out_phi.numpy()[0]), distance, delta=5.0e-3)
            np.testing.assert_allclose(out_grad.numpy()[0], [0.0, 0.0, 1.0], atol=5.0e-3)


add_function_test(
    TestFullSurfaceSoftContact,
    "test_particle_only_mesh_sdf_emits_full_surface_contacts",
    test_particle_only_mesh_sdf_emits_full_surface_contacts,
    devices=get_cuda_test_devices(),
)


add_function_test(
    TestFullSurfaceSoftContact,
    "test_particle_only_usd_mesh_sdf_near_surface_contacts",
    test_particle_only_usd_mesh_sdf_near_surface_contacts,
    devices=get_cuda_test_devices(),
)


add_function_test(
    TestFullSurfaceSoftContact,
    "test_particle_only_convex_sdf_preserves_voxel_size",
    test_particle_only_convex_sdf_preserves_voxel_size,
    devices=get_cuda_test_devices(),
)


add_function_test(
    TestFullSurfaceSoftContact,
    "test_force_sdf_provisions_collision_meshes",
    test_force_sdf_provisions_collision_meshes,
    devices=soft_devices,
)


def test_optimize_against_mesh_texture_sdf(test, device):
    """optimize_edge/face_sdf against a MESH's provisioned texture SDF match the box it represents.

    Validates the volume-SDF branch of eval_shape_sdf (texture sampling + query-time scaling) end to
    end through the optimizers, to within the texture grid's resolution.
    """
    box_mesh = newton.Mesh.create_box(0.5, 0.5, 0.5)
    builder = newton.ModelBuilder()
    builder.add_shape_mesh(body=-1, mesh=box_mesh)
    configure_sdf_for_collision_shapes(builder)
    model = builder.finalize(device=device)
    sdf_idx = int(model._shape_sdf_index.numpy()[0])
    test.assertGreaterEqual(sdf_idx, 0)
    table = model._texture_sdf_data
    scale = wp.vec3(*(float(s) for s in model.shape_scale.numpy()[0]))
    half = np.array([0.5, 0.5, 0.5])
    tol = 3.0e-2  # texture SDF grid resolution (default 64^3 over a unit box) + optimizer tail

    # Edge: from just inside the +z face to outside; the minimum is the inside endpoint.
    p, q = (0.0, 0.0, 0.45), (0.0, 0.0, 0.65)
    out_u = wp.zeros(1, dtype=float, device=device)
    out_phi = wp.zeros(1, dtype=float, device=device)
    out_x = wp.zeros(1, dtype=wp.vec3, device=device)
    wp.launch(
        _edge_opt_kernel,
        dim=1,
        inputs=[int(GeoType.MESH), scale, wp.vec3(*p), wp.vec3(*q), sdf_idx, table, SDF_EDGE_ITERS],
        outputs=[out_u, out_phi, out_x],
        device=device,
    )
    pa, qa = np.array(p), np.array(q)
    phi_ref_edge = min(_box_sdf_np((1.0 - u) * pa + u * qa, half) for u in np.linspace(0.0, 1.0, 4001))
    test.assertLess(abs(float(out_phi.numpy()[0]) - phi_ref_edge), tol)

    # Face: a small triangle grazing the +z face.
    a, b, c = (0.2, 0.0, 0.45), (-0.2, 0.1, 0.45), (0.0, -0.2, 0.45)
    out_bary = wp.zeros(1, dtype=wp.vec3, device=device)
    out_phi2 = wp.zeros(1, dtype=float, device=device)
    out_x2 = wp.zeros(1, dtype=wp.vec3, device=device)
    wp.launch(
        _face_opt_kernel,
        dim=1,
        inputs=[
            int(GeoType.MESH),
            scale,
            wp.vec3(*a),
            wp.vec3(*b),
            wp.vec3(*c),
            sdf_idx,
            table,
            SDF_FACE_ITERS,
            SDF_LS_ITERS,
        ],
        outputs=[out_bary, out_phi2, out_x2],
        device=device,
    )
    aa, ba, ca = np.array(a), np.array(b), np.array(c)
    n = 80
    phi_ref_face = min(
        _box_sdf_np((i / n) * aa + (j / n) * ba + (1.0 - i / n - j / n) * ca, half)
        for i in range(n + 1)
        for j in range(n + 1 - i)
    )
    test.assertLess(abs(float(out_phi2.numpy()[0]) - phi_ref_face), tol)


def test_mesh_face_bvh_cull_preserves_contacts(test, device):
    """Return exact mesh surface points without a candidate or SDF fallback pool."""
    rng = np.random.default_rng(91)
    centers = np.vstack(
        (
            np.zeros((1, 3)),  # wholly inside: no surface BVH overlap, but a penetrating contact
            np.array(((0.0, 0.0, 0.62), (1.0, 0.0, 0.0), (0.0, 0.36, 0.0))),
            rng.uniform((-1.6, -0.8, -1.2), (1.6, 0.8, 1.2), size=(60, 3)),
        )
    )
    vertices = []
    indices = []
    for center in centers:
        base = len(vertices)
        points = center + rng.normal(0.0, 0.06, size=(3, 3))
        vertices.extend(wp.vec3(*point) for point in points)
        indices.extend((base, base + 1, base + 2))

    builder = newton.ModelBuilder()
    box_mesh = newton.Mesh.create_box(0.5, 0.5, 0.5)
    builder.add_shape_mesh(
        body=-1,
        mesh=box_mesh,
        scale=(2.0, 0.7, 1.2),
    )
    builder.add_shape_convex_hull(
        body=-1,
        mesh=box_mesh,
        scale=(2.0, 0.7, 1.2),
    )
    builder.add_cloth_mesh(
        pos=wp.vec3(0.0),
        rot=wp.quat_identity(),
        scale=1.0,
        vel=wp.vec3(0.0),
        vertices=vertices,
        indices=indices,
        density=0.1,
        particle_radius=0.0,
    )
    configure_sdf_for_collision_shapes(builder)
    model = builder.finalize(device=device)
    pipeline = newton.CollisionPipeline(
        model,
        broad_phase="nxn",
        soft_contact_gap=0.08,
        enable_rigid_soft_full_surface_contact=True,
    )
    test.assertIsNotNone(pipeline._soft_mesh_contact_data)
    test.assertEqual(pipeline._soft_sdf_fallback_tids.size, 0)
    state = model.state()
    contacts = pipeline.contacts()
    pipeline.collide(state, contacts)
    count = int(contacts.soft_contact_count.numpy()[0])
    test.assertGreater(count, 0)
    test.assertLessEqual(count, contacts.soft_contact_max)
    ids = contacts.soft_contact_indices.numpy()[:count]
    bary = contacts.soft_contact_barycentric.numpy()[:count]
    body_pos = contacts.soft_contact_body_pos.numpy()[:count]
    normal = contacts.soft_contact_normal.numpy()[:count]
    soft_point = np.sum(state.particle_q.numpy()[np.maximum(ids, 0)] * bary[:, :, None], axis=1)
    delta = soft_point - body_pos
    tangent = delta - np.sum(delta * normal, axis=1)[:, None] * normal
    np.testing.assert_allclose(np.linalg.norm(normal, axis=1), 1.0, atol=2.0e-5)
    test.assertLess(float(np.max(np.linalg.norm(tangent, axis=1))), 5.0e-4)
    half_extents = np.array((1.0, 0.35, 0.6), dtype=np.float32)
    test.assertTrue(bool(np.all(np.abs(body_pos) <= half_extents + 2.0e-5)))
    surface_error = np.min(np.abs(np.abs(body_pos) - half_extents), axis=1)
    test.assertLess(float(np.max(surface_error)), 2.0e-5)


def test_mesh_face_exact_corner_contact(test, device):
    """A scaled mesh edge yields its exact closest point and outward normal."""
    builder = newton.ModelBuilder()
    builder.add_shape_mesh(
        body=-1,
        mesh=newton.Mesh.create_box(0.5, 0.5, 0.5),
        scale=(2.0, 0.7, 1.2),
    )
    builder.add_cloth_mesh(
        pos=wp.vec3(0.0),
        rot=wp.quat_identity(),
        scale=1.0,
        vel=wp.vec3(0.0),
        vertices=(
            wp.vec3(1.03, 0.40, -0.2),
            wp.vec3(1.03, 0.40, 0.2),
            wp.vec3(1.20, 0.60, 0.0),
        ),
        indices=(0, 1, 2),
        density=0.1,
        particle_radius=0.0,
    )
    configure_sdf_for_collision_shapes(builder)
    model = builder.finalize(device=device)
    pipeline = newton.CollisionPipeline(
        model,
        broad_phase="nxn",
        soft_contact_gap=0.08,
        enable_rigid_soft_full_surface_contact=True,
    )
    contacts = pipeline.contacts()
    pipeline.collide(model.state(), contacts)
    count = int(contacts.soft_contact_count.numpy()[0])
    records = contacts.soft_contact_indices.numpy()[:count]
    test.assertGreater(len(records), 0)
    body_pos = contacts.soft_contact_body_pos.numpy()[:count]
    normal = contacts.soft_contact_normal.numpy()[:count]
    np.testing.assert_allclose(body_pos[:, :2], np.tile((1.0, 0.35), (count, 1)), rtol=0.0, atol=2.0e-5)
    expected_normal = np.array((0.03, 0.05, 0.0)) / np.sqrt(0.03**2 + 0.05**2)
    np.testing.assert_allclose(normal, np.tile(expected_normal, (count, 1)), rtol=0.0, atol=2.0e-5)


for _name, _fn in (
    ("test_mesh_sdf_provisioned_and_emits", test_mesh_sdf_provisioned_and_emits),
    ("test_optimize_against_mesh_texture_sdf", test_optimize_against_mesh_texture_sdf),
    ("test_mesh_face_bvh_cull_preserves_contacts", test_mesh_face_bvh_cull_preserves_contacts),
    ("test_mesh_face_exact_corner_contact", test_mesh_face_exact_corner_contact),
):
    add_function_test(TestFullSurfaceSoftContact, _name, _fn, devices=get_cuda_test_devices())


@wp.kernel
def _eval_shape_sdf_kernel(
    geo: wp.int32,
    scale: wp.vec3,
    x: wp.vec3,
    sdf_idx: wp.int32,
    table: wp.array[TextureSDFData],
    out_phi: wp.array[float],
    out_grad: wp.array[wp.vec3],
):
    _phi_l, phi, grad = eval_shape_sdf(geo, scale, x, sdf_idx, table)
    out_phi[0] = phi
    out_grad[0] = grad


def _make_box_mesh_sdf_model(device):
    """A single box MESH with a provisioned (unscaled) volume SDF, for eval_shape_sdf tests."""
    builder = newton.ModelBuilder()
    builder.add_shape_mesh(body=-1, mesh=newton.Mesh.create_box(0.5, 0.5, 0.5))
    configure_sdf_for_collision_shapes(builder)
    model = builder.finalize(device=device)
    return model, int(model._shape_sdf_index.numpy()[0])


def test_eval_shape_sdf_mesh_distance(test, device):
    """Evaluate the correct distance outside a builder-generated mesh SDF."""
    model, sdf_idx = _make_box_mesh_sdf_model(device)
    test.assertGreaterEqual(sdf_idx, 0)
    out_phi = wp.zeros(1, dtype=float, device=device)
    out_grad = wp.zeros(1, dtype=wp.vec3, device=device)

    wp.launch(
        _eval_shape_sdf_kernel,
        dim=1,
        inputs=[
            int(GeoType.MESH),
            wp.vec3(1.0, 1.0, 1.0),
            wp.vec3(1.0, 0.0, 0.0),
            sdf_idx,
            model._texture_sdf_data,
        ],
        outputs=[out_phi, out_grad],
        device=device,
    )

    test.assertAlmostEqual(float(out_phi.numpy()[0]), 0.5, delta=1.0e-6)


def test_eval_shape_sdf_mirrored_mesh_scale_preserves_sign(test, device):
    """A mirrored (negative) mesh scale must not flip the SDF sign (E3). wp.min(scale) would go
    negative and invert an outside distance; wp.min(wp.abs(scale)) keeps the magnitude positive."""
    model, sdf_idx = _make_box_mesh_sdf_model(device)
    test.assertGreaterEqual(sdf_idx, 0)
    table = model._texture_sdf_data
    x_out = wp.vec3(1.0, 0.0, 0.0)  # clearly outside the |x| <= 0.5 box
    out_phi = wp.zeros(1, dtype=float, device=device)
    out_grad = wp.zeros(1, dtype=wp.vec3, device=device)

    def _sample(scl):
        wp.launch(
            _eval_shape_sdf_kernel,
            dim=1,
            inputs=[int(GeoType.MESH), scl, x_out, sdf_idx, table],
            outputs=[out_phi, out_grad],
            device=device,
        )
        return float(out_phi.numpy()[0]), out_grad.numpy()[0].copy()

    phi_id, grad_id = _sample(wp.vec3(1.0, 1.0, 1.0))
    phi_mir, grad_mir = _sample(wp.vec3(-1.0, 1.0, 1.0))

    test.assertGreater(phi_id, 0.0, "identity-scale SDF must be positive outside the box")
    test.assertGreater(phi_mir, 0.0, "mirrored mesh scale must not flip the SDF sign")
    # On sm_89 GPUs the paired-samples texture SDF returns wrong out-of-band values on one
    # side (0.4 vs the true 0.5 at |x| = 1 for this box; upstream issue #4147), so exact
    # mirror symmetry of |phi| cannot be asserted across devices. The E3 regression
    # target is the sign and gradient direction below; keep a loose magnitude sanity bound.
    test.assertLess(abs(phi_id - phi_mir), 1.5e-1, "mirrored |phi| must stay near the identity result")
    test.assertGreater(float(grad_id[0]), 0.0, "gradient must point outward (+x)")
    test.assertGreater(float(grad_mir[0]), 0.0, "mirrored gradient must still point outward (+x)")


def test_eval_shape_sdf_barrel_cylinder(test, device):
    """Evaluate the bulged cylinder profile in the soft-contact SDF path."""
    radius = 0.5
    half_height = 1.0
    barrel_radius = 2.0
    equator_radius = radius + barrel_radius - np.sqrt(barrel_radius**2 - half_height**2)
    table = wp.empty(0, dtype=TextureSDFData, device=device)
    out_phi = wp.zeros(1, dtype=float, device=device)
    out_grad = wp.zeros(1, dtype=wp.vec3, device=device)

    wp.launch(
        _eval_shape_sdf_kernel,
        dim=1,
        inputs=[
            int(GeoType.CYLINDER),
            wp.vec3(radius, half_height, barrel_radius),
            wp.vec3(equator_radius, 0.0, 0.0),
            -1,
            table,
        ],
        outputs=[out_phi, out_grad],
        device=device,
    )

    test.assertAlmostEqual(float(out_phi.numpy()[0]), 0.0, delta=1.0e-5)
    np.testing.assert_allclose(out_grad.numpy()[0], np.array([1.0, 0.0, 0.0]), atol=1.0e-5)


def test_full_surface_empty_sdf_descriptor_unused(test, device):
    """Avoid sampling empty SDF descriptors when generating exact mesh contacts."""
    builder = newton.ModelBuilder()
    builder.add_shape_mesh(body=-1, mesh=newton.Mesh.create_box(0.5, 0.5, 0.5))
    _add_soft_triangle(builder, z=0.505)
    model = builder.finalize(device=device)
    model._shape_sdf_index.assign([0])
    model._texture_sdf_data = wp.array([TextureSDFData()], dtype=TextureSDFData, device=device)
    model._texture_sdf_coarse_textures = [None]
    pipeline = newton.CollisionPipeline(model, broad_phase="nxn", enable_rigid_soft_full_surface_contact=True)
    contacts = pipeline.contacts()
    pipeline.collide(model.state(), contacts)
    test.assertGreater(int(contacts.soft_contact_count.numpy()[0]), 0)


def _add_soft_triangle(builder, z=1.0):
    p0 = builder.add_particle(wp.vec3(-0.2, -0.2, z), wp.vec3(0.0), 0.1, radius=0.0)
    p1 = builder.add_particle(wp.vec3(0.2, -0.2, z), wp.vec3(0.0), 0.1, radius=0.0)
    p2 = builder.add_particle(wp.vec3(0.0, 0.2, z), wp.vec3(0.0), 0.1, radius=0.0)
    builder.add_triangle(p0, p1, p2)


def test_soft_contact_tids_decoupled_from_capacity(test, device):
    """soft_contact_tids is sized independently of soft_contact_max so a small custom capacity cannot
    drop a launch thread's replay slot (E2, unit)."""
    from newton._src.sim.contacts import Contacts  # noqa: PLC0415

    c = Contacts(rigid_contact_max=4, soft_contact_max=1, soft_contact_tids_size=37, device=device)
    test.assertEqual(c.soft_contact_tids.shape[0], 37)
    c_default = Contacts(rigid_contact_max=4, soft_contact_max=9, device=device)
    test.assertEqual(c_default.soft_contact_tids.shape[0], 9)


def test_full_surface_contact_order(test, device):
    """Assign consecutive replay slots in producer order across worlds and stale buffers."""
    world = newton.ModelBuilder()
    world.add_shape_sphere(body=-1, radius=0.5)
    world.add_cloth_grid(
        pos=wp.vec3(-0.4, -0.4, 0.45),
        rot=wp.quat_identity(),
        vel=wp.vec3(),
        dim_x=12,
        dim_y=12,
        cell_x=0.06,
        cell_y=0.06,
        mass=0.1,
    )
    builder = newton.ModelBuilder()
    builder.replicate(world, 4)
    model = builder.finalize(device=device)
    pipeline = newton.CollisionPipeline(
        model,
        soft_contact_gap=0.1,
        enable_rigid_soft_full_surface_contact=True,
        deterministic=wp.DeterministicMode.RUN_TO_RUN,
    )
    contacts = pipeline.contacts()
    state = model.state()

    def check_order():
        count = int(contacts.soft_contact_count.numpy()[0])
        ids = contacts.soft_contact_tids.numpy()
        test.assertGreater(count, model.particle_count)
        np.testing.assert_array_equal(ids[ids >= 0], np.arange(count))
        corners = contacts.soft_contact_indices.numpy()[:count]
        test.assertTrue(np.any(corners[:, 2] >= 0))
        test.assertTrue(np.any((corners[:, 1] >= 0) & (corners[:, 2] < 0)))
        return count

    pipeline.collide(state, contacts)
    initial_count = check_order()

    # A smaller gap exercises stale slots and proves that the graph ran.
    pipeline.soft_contact_gap = 0.01
    if (
        wp.get_device(device).is_cuda
        and wp.is_conditional_graph_supported()
        and hasattr(wp.utils, "array_scan_temp_storage_size")
    ):
        enabled = wp.ones(1, dtype=wp.int32, device=device)
        with wp.ScopedCapture(device=device) as capture:
            wp.capture_if(enabled, on_true=lambda: pipeline.collide(state, contacts))
        wp.capture_launch(capture.graph)
    else:
        pipeline.collide(state, contacts)
    test.assertLess(check_order(), initial_count)


def test_full_surface_backward_preserves_contacts(test, device):
    """Keep edge and face records fixed when differentiating through collision detection."""
    builder = newton.ModelBuilder()
    builder.add_shape_box(body=-1, hx=0.5, hy=0.5, hz=0.5)
    builder.add_cloth_grid(
        pos=wp.vec3(-0.1, -0.1, 0.45),
        rot=wp.quat_identity(),
        vel=wp.vec3(),
        dim_x=1,
        dim_y=1,
        cell_x=0.2,
        cell_y=0.2,
        mass=0.1,
    )
    model = builder.finalize(device=device, requires_grad=True)
    pipeline = newton.CollisionPipeline(
        model, enable_rigid_soft_full_surface_contact=True, soft_contact_gap=0.1, soft_contact_max=64
    )
    state, contacts = model.state(), pipeline.contacts()
    with wp.Tape() as tape:
        pipeline.collide(state, contacts)

    count = int(contacts.soft_contact_count.numpy()[0])
    tids = contacts.soft_contact_tids.numpy().copy()
    corners = contacts.soft_contact_indices.numpy()[:count]
    test.assertTrue(np.any((corners[:, 1] >= 0) & (corners[:, 2] < 0)))
    test.assertTrue(np.any(corners[:, 2] >= 0))

    # Edge and face locations are frozen. Only seed those rows, leaving particle contacts alone.
    seed = np.zeros((contacts.soft_contact_max, 3), dtype=np.float32)
    seed[np.flatnonzero(corners[:, 1] >= 0)] = 1.0
    tape.backward(grads={contacts.soft_contact_body_pos: wp.array(seed, dtype=wp.vec3, device=device)})
    test.assertEqual(int(contacts.soft_contact_count.numpy()[0]), count)
    np.testing.assert_array_equal(contacts.soft_contact_tids.numpy(), tids)
    np.testing.assert_array_equal(state.particle_q.grad.numpy(), 0.0)


def test_full_surface_replay_spans_candidate_space(test, device):
    """The pipeline sizes soft_contact_tids to the full particle+edge+face candidate space even when
    soft_contact_max is overridden smaller, so differentiable backward never loses a thread (E2)."""
    builder = newton.ModelBuilder()
    builder.add_shape_box(body=-1, hx=0.5, hy=0.5, hz=0.5)
    _add_soft_triangle(builder)
    model = builder.finalize(device=device)

    pipeline = newton.CollisionPipeline(
        model, broad_phase="nxn", enable_rigid_soft_full_surface_contact=True, soft_contact_max=1
    )
    contacts = pipeline.contacts()
    candidate = (
        pipeline.soft_contact_pair_count
        + len(pipeline.soft_edge_rigid_pairs)
        + len(pipeline.soft_face_rigid_pairs)
        + len(pipeline._soft_heightfield_face_pairs)
    )
    test.assertGreater(candidate, 1, "test needs a candidate space larger than the capacity override")
    test.assertEqual(contacts.soft_contact_max, 1, "explicit soft_contact_max capacity must be honored")
    test.assertEqual(contacts.soft_contact_tids.shape[0], candidate, "replay array must span the full candidate space")


def test_collide_syncs_full_surface_marker(test, device):
    """collide() sets the buffer's full-surface capability marker on every call so a buffer created
    elsewhere (or by a flag-off pipeline) cannot silently misroute edge/face records (E6)."""
    builder = newton.ModelBuilder()
    builder.add_shape_box(body=-1, hx=0.5, hy=0.5, hz=0.5)
    _add_soft_triangle(builder, z=0.5)
    model = builder.finalize(device=device)

    pipeline = newton.CollisionPipeline(
        model, broad_phase="nxn", soft_contact_gap=0.1, enable_rigid_soft_full_surface_contact=True
    )
    contacts = pipeline.contacts()
    # Simulate a buffer whose marker was left False (e.g. constructed by a flag-off pipeline).
    contacts._enable_rigid_soft_full_surface_contact = False
    pipeline.collide(model.state(), contacts)
    test.assertTrue(
        contacts._enable_rigid_soft_full_surface_contact,
        "collide() must re-sync the full-surface marker so particle-only solvers can refuse the buffer",
    )


def test_full_surface_supports_finite_plane(test, device):
    """A finite plane participates in full-surface edge and face contact generation."""
    builder = newton.ModelBuilder()
    plane = builder.add_shape_plane(plane=(0.0, 0.0, 1.0, 0.0), width=5.0, length=5.0)
    _add_soft_triangle(builder)
    model = builder.finalize(device=device)
    pipeline = newton.CollisionPipeline(model, broad_phase="nxn", enable_rigid_soft_full_surface_contact=True)
    face_shapes = {int(s) for s in pipeline.soft_face_rigid_pairs.numpy()[:, 1]}
    test.assertIn(plane, face_shapes)


def test_full_surface_supports_heightfield(test, device):
    """A heightfield participates in exact full-surface face contact generation."""
    builder = newton.ModelBuilder()
    hf = builder.add_shape_heightfield(
        heightfield=newton.Heightfield(
            data=np.zeros((3, 3), dtype=np.float32), nrow=3, ncol=3, hx=1.0, hy=1.0, min_z=0.0, max_z=0.0
        )
    )
    _add_soft_triangle(builder)
    model = builder.finalize(device=device)
    pipeline = newton.CollisionPipeline(model, broad_phase="nxn", enable_rigid_soft_full_surface_contact=True)
    face_shapes = {int(s) for s in pipeline._soft_heightfield_face_pairs.numpy()[:, 1]}
    test.assertIn(hf, face_shapes)


def test_small_finite_plane_between_deformable_vertices(test, device):
    """A finite plane inside a large deformable triangle must not rely on its vertices."""
    builder = newton.ModelBuilder()
    builder.add_shape_plane(plane=(0.0, 0.0, 1.0, 0.0), width=0.2, length=0.2)
    a = builder.add_particle(wp.vec3(-1.0, -1.0, 0.02), wp.vec3(0.0), 0.1, radius=0.0)
    b = builder.add_particle(wp.vec3(1.0, -1.0, 0.02), wp.vec3(0.0), 0.1, radius=0.0)
    c = builder.add_particle(wp.vec3(0.0, 1.0, 0.02), wp.vec3(0.0), 0.1, radius=0.0)
    builder.add_triangle(a, b, c)
    model = builder.finalize(device=device)
    pipeline = newton.CollisionPipeline(
        model,
        broad_phase="nxn",
        soft_contact_gap=0.05,
        enable_rigid_soft_full_surface_contact=True,
    )
    contacts = pipeline.contacts()
    pipeline.collide(model.state(), contacts)
    total = int(contacts.soft_contact_count.numpy()[0])
    test.assertGreater(total, 0)
    indices = contacts.soft_contact_indices.numpy()[:total]
    test.assertGreater(int(np.sum(indices[:, 1] >= 0)), 0)


add_function_test(
    TestFullSurfaceSoftContact,
    "test_small_finite_plane_between_deformable_vertices",
    test_small_finite_plane_between_deformable_vertices,
    devices=soft_devices,
)


def _full_surface_mesh_contacts(vertices, faces, points, gap, device):
    """Collide radius-zero particles against one static mesh and keep the filtered full-surface contacts."""
    builder = newton.ModelBuilder(gravity=wp.vec3(0.0))
    builder.add_shape_mesh(body=-1, mesh=newton.Mesh(vertices, faces.reshape(-1), compute_inertia=False))
    for point in points:
        builder.add_particle(wp.vec3(*point), wp.vec3(0.0), 1.0, radius=0.0)
    model = builder.finalize(device=device)
    pipeline = newton.CollisionPipeline(model, soft_contact_gap=gap, enable_rigid_soft_full_surface_contact=True)
    contacts = pipeline.contacts()
    state = model.state()
    pipeline.collide(state, contacts)
    # Keep the pairs the solver applies forces to.
    mask = evaluate_soft_contact_force_mask(model, state, contacts)
    count = int(contacts.soft_contact_count.numpy()[0])
    rows = np.flatnonzero(mask.numpy()[:count])
    particles = contacts.soft_contact_particle.numpy()[rows]
    normals = contacts.soft_contact_normal.numpy()[rows]
    # Signed separation along each contact normal, as consumed by the VBD contact model.
    separation = np.einsum(
        "ij,ij->i", normals, state.particle_q.numpy()[particles] - contacts.soft_contact_body_pos.numpy()[rows]
    )
    return particles, normals, separation


def test_full_surface_mixed_winding_contact_normal(test, device):
    """Full-surface mesh contacts use parity for watertight meshes with inconsistent winding."""
    vertices, faces = _make_mixed_winding_convex_pile_proxy()
    points = np.array([[0.13, 0.018, 0.012]], dtype=np.float32)
    _particles, normals, separation = _full_surface_mesh_contacts(vertices, faces, points, 0.05, device)
    test.assertGreater(len(normals), 0)
    test.assertTrue(np.all(normals[:, 0] > 0.99), normals)
    test.assertTrue(np.all(separation > 0.0), separation)


def test_full_surface_thin_gap_points_stay_outside(test, device):
    """Points in a thin gap between watertight boxes are outside, not penetrating, under parity."""
    vertices, faces = _make_thin_gap_box_pair()
    points = _sample_thin_gap_points(256)
    particles, _normals, separation = _full_surface_mesh_contacts(vertices, faces, points, 1.0e-3, device)
    test.assertGreater(len(particles), 0)
    test.assertTrue(np.all(separation >= 0.0), separation[separation < 0.0])


for _name, _fn in (
    ("test_full_surface_mixed_winding_contact_normal", test_full_surface_mixed_winding_contact_normal),
    ("test_full_surface_thin_gap_points_stay_outside", test_full_surface_thin_gap_points_stay_outside),
):
    add_function_test(TestFullSurfaceSoftContact, _name, _fn, devices=soft_devices)


def test_small_heightfield_between_deformable_vertices(test, device):
    """A sloped heightfield inside a large deformable triangle must not rely on soft vertices."""
    builder = newton.ModelBuilder()
    builder.add_shape_heightfield(
        heightfield=newton.Heightfield(
            data=np.array(((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 0.0)), dtype=np.float32),
            nrow=3,
            ncol=3,
            hx=0.1,
            hy=0.1,
            min_z=0.0,
            max_z=0.01,
        )
    )
    a = builder.add_particle(wp.vec3(-1.0, -1.0, 0.02), wp.vec3(0.0), 0.1, radius=0.0)
    b = builder.add_particle(wp.vec3(1.0, -1.0, 0.02), wp.vec3(0.0), 0.1, radius=0.0)
    c = builder.add_particle(wp.vec3(0.0, 1.0, 0.02), wp.vec3(0.0), 0.1, radius=0.0)
    builder.add_triangle(a, b, c)
    model = builder.finalize(device=device)
    pipeline = newton.CollisionPipeline(
        model,
        broad_phase="nxn",
        soft_contact_gap=0.05,
        enable_rigid_soft_full_surface_contact=True,
    )
    state = model.state()
    contacts = pipeline.contacts()
    with wp.Tape() as tape:
        pipeline.collide(state, contacts)
    total = int(contacts.soft_contact_count.numpy()[0])
    test.assertGreater(total, 0)
    indices = contacts.soft_contact_indices.numpy()[:total]
    test.assertGreater(int(np.sum(indices[:, 1] >= 0)), 0)
    tape.backward()
    test.assertEqual(int(contacts.soft_contact_count.numpy()[0]), total)

    positions = state.particle_q.numpy()
    positions[:, 2] = 0.08
    state.particle_q.assign(positions)
    pipeline.collide(state, contacts)
    test.assertEqual(
        int(contacts.soft_contact_count.numpy()[0]),
        0,
        "heightfield outside the gap must not create a ghost contact",
    )


add_function_test(
    TestFullSurfaceSoftContact,
    "test_small_heightfield_between_deformable_vertices",
    test_small_heightfield_between_deformable_vertices,
    devices=soft_devices,
)


def test_full_surface_allows_infinite_plane(test, device):
    """An infinite plane (width=length=0) is supported by full-surface (+Z normal is correct
    everywhere), so the common ground-plane case keeps working (E4 regression guard)."""
    builder = newton.ModelBuilder()
    builder.add_ground_plane()  # infinite
    _add_soft_triangle(builder, z=0.005)
    model = builder.finalize(device=device)
    pipeline = newton.CollisionPipeline(
        model,
        broad_phase="nxn",
        soft_contact_gap=0.01,
        enable_rigid_soft_full_surface_contact=True,
    )
    contacts = pipeline.contacts()
    pipeline.collide(model.state(), contacts)
    total = int(contacts.soft_contact_count.numpy()[0])
    indices = contacts.soft_contact_indices.numpy()[:total]
    test.assertEqual(int(np.sum(indices[:, 2] >= 0)), 1)
    test.assertEqual(int(pipeline._soft_sdf_fallback_count.numpy()[0]), 0)


def _nonuniform_box_mesh_gap_model(device, tri_x):
    """Box MESH scaled (2, 1, 1) at the origin -> its +x face sits at body x = 0.5 * 2 = 1.0. A soft
    triangle parallel to that face at x = ``tri_x`` (within the face's y/z extent) has a uniform gap of
    ``tri_x - 1.0``. Used to probe the nonuniform-scale distance (E8)."""
    builder = newton.ModelBuilder()
    builder.add_shape_mesh(body=-1, mesh=newton.Mesh.create_box(0.5, 0.5, 0.5), scale=(2.0, 1.0, 1.0))
    configure_sdf_for_collision_shapes(builder)
    p0 = builder.add_particle(wp.vec3(tri_x, -0.2, -0.2), wp.vec3(0.0), 0.1, radius=0.0)
    p1 = builder.add_particle(wp.vec3(tri_x, 0.2, -0.2), wp.vec3(0.0), 0.1, radius=0.0)
    p2 = builder.add_particle(wp.vec3(tri_x, 0.0, 0.2), wp.vec3(0.0), 0.1, radius=0.0)
    builder.add_triangle(p0, p1, p2)
    return builder.finalize(device=device)


def test_full_surface_nonuniform_mesh_accurate_distance(test, device):
    """Under nonuniform mesh scale the volume-SDF distance stretches along the surface normal, not by
    the smallest scale factor -- so full-surface keeps working (no fallback) and the distance is right:
    a soft triangle 0.08 m outside a (2,1,1) box's +x face (0.06 m margin) yields NO ghost contact, and
    one 0.03 m inside is caught and projected onto the true surface x=1.0, not past it. min_scale would
    report 0.04 (ghost) and project to ~1.015 (E8)."""
    # 0.08 m gap, 0.06 m margin -> outside -> no contact. min_scale would under-report 0.04 < 0.06.
    model_out = _nonuniform_box_mesh_gap_model(device, tri_x=1.08)
    pipe_out = newton.CollisionPipeline(
        model_out, broad_phase="nxn", soft_contact_gap=0.06, enable_rigid_soft_full_surface_contact=True
    )
    contacts_out = pipe_out.contacts()
    pipe_out.collide(model_out.state(), contacts_out)
    test.assertEqual(
        int(contacts_out.soft_contact_count.numpy()[0]), 0, "no ghost contact 0.08 m outside a 0.06 m margin"
    )

    # 0.03 m gap -> inside the margin -> contact, projected onto the true +x surface at x = 1.0.
    model_in = _nonuniform_box_mesh_gap_model(device, tri_x=1.03)
    pipe_in = newton.CollisionPipeline(
        model_in, broad_phase="nxn", soft_contact_gap=0.06, enable_rigid_soft_full_surface_contact=True
    )
    contacts_in = pipe_in.contacts()
    pipe_in.collide(model_in.state(), contacts_in)
    n_in = int(contacts_in.soft_contact_count.numpy()[0])
    test.assertGreater(
        n_in, 0, "a 0.03 m gap is within the 0.06 m margin -> full-surface still active for nonuniform scale"
    )
    body_pos_x = contacts_in.soft_contact_body_pos.numpy()[:n_in, 0]
    test.assertTrue(
        bool(np.all(np.abs(body_pos_x - 1.0) < 5e-3)),
        f"contact projects onto the true surface x=1.0 (min_scale would land ~1.015), got {body_pos_x}",
    )


for _name, _fn in (
    ("test_soft_contact_tids_decoupled_from_capacity", test_soft_contact_tids_decoupled_from_capacity),
    ("test_full_surface_contact_order", test_full_surface_contact_order),
    ("test_full_surface_backward_preserves_contacts", test_full_surface_backward_preserves_contacts),
    ("test_full_surface_replay_spans_candidate_space", test_full_surface_replay_spans_candidate_space),
    ("test_collide_syncs_full_surface_marker", test_collide_syncs_full_surface_marker),
    ("test_full_surface_supports_finite_plane", test_full_surface_supports_finite_plane),
    ("test_full_surface_supports_heightfield", test_full_surface_supports_heightfield),
    ("test_full_surface_allows_infinite_plane", test_full_surface_allows_infinite_plane),
    ("test_eval_shape_sdf_barrel_cylinder", test_eval_shape_sdf_barrel_cylinder),
):
    add_function_test(TestFullSurfaceSoftContact, _name, _fn, devices=soft_devices)

for _name, _fn in (
    ("test_eval_shape_sdf_mesh_distance", test_eval_shape_sdf_mesh_distance),
    ("test_eval_shape_sdf_mirrored_mesh_scale_preserves_sign", test_eval_shape_sdf_mirrored_mesh_scale_preserves_sign),
    ("test_full_surface_empty_sdf_descriptor_unused", test_full_surface_empty_sdf_descriptor_unused),
    ("test_full_surface_nonuniform_mesh_accurate_distance", test_full_surface_nonuniform_mesh_accurate_distance),
):
    add_function_test(TestFullSurfaceSoftContact, _name, _fn, devices=get_cuda_test_devices())


def test_unprovisioned_mesh_contacts(test, device):
    """Generate full-surface mesh contacts without provisioning an SDF."""
    box_mesh = newton.Mesh.create_box(0.5, 0.5, 0.5)
    builder = newton.ModelBuilder()
    builder.add_shape_mesh(body=-1, mesh=box_mesh)
    builder.add_cloth_grid(
        pos=wp.vec3(-0.4, -0.4, 0.45),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0, 0.0, 0.0),
        dim_x=2,
        dim_y=2,
        cell_x=0.2,
        cell_y=0.2,
        mass=0.1,
    )
    # SDF provisioning intentionally skipped -> the mesh carries no SDF.
    model = builder.finalize(device=device)
    pipeline = newton.CollisionPipeline(
        model, broad_phase="nxn", soft_contact_gap=0.1, enable_rigid_soft_full_surface_contact=True
    )
    contacts = pipeline.contacts()
    pipeline.collide(model.state(), contacts)
    test.assertGreater(int(contacts.soft_contact_count.numpy()[0]), 0)


add_function_test(
    TestFullSurfaceSoftContact,
    "test_unprovisioned_mesh_contacts",
    test_unprovisioned_mesh_contacts,
    devices=soft_devices,
)


# ---------------------------------------------------------------------------
# rigid_soft_full_surface_mesh_backend="sdf": meshes with a volume SDF sample it
# for vertex, edge, and face contacts; meshes without one keep BVH contacts.
# ---------------------------------------------------------------------------

_MESH_BACKEND_BOX_HALF_EXTENT = 0.5


def _exact_cube_sdf(points, half_extent=_MESH_BACKEND_BOX_HALF_EXTENT):
    """Exact signed distance [m] and outward unit gradient of an origin-centered cube."""
    points = np.asarray(points, dtype=np.float64)
    q = np.abs(points) - half_extent
    phi = np.linalg.norm(np.maximum(q, 0.0), axis=-1) + np.minimum(q.max(axis=-1), 0.0)
    grad = np.zeros_like(points)
    for i, (point, offset) in enumerate(zip(points, q, strict=True)):
        if phi[i] > 0.0:
            outside = np.maximum(offset, 0.0)
            grad[i] = np.sign(point) * outside / np.linalg.norm(outside)
        else:
            axis = int(np.argmax(offset))
            grad[i, axis] = 1.0 if point[axis] >= 0.0 else -1.0
    return phi, grad


def _add_soft_triangle_with_edges(builder, points):
    """Add one soft triangle and its three edges so that vertex, edge, and face passes all run."""
    ids = [builder.add_particle(wp.vec3(*point), wp.vec3(0.0), 0.1, radius=0.0) for point in points]
    builder.add_triangle(*ids)
    for a, b in ((0, 1), (1, 2), (2, 0)):
        builder.add_edge(-1, -1, ids[a], ids[b])
    return ids


def _mesh_backend_cube_model(device, points, *, force_sdf=True):
    """A static cube mesh of half extent 0.5 m at the origin plus one soft triangle."""
    builder = newton.ModelBuilder()
    cfg = newton.ModelBuilder.ShapeConfig(has_shape_collision=False, has_particle_collision=True)
    cfg.configure_sdf(force_sdf=force_sdf)
    half = _MESH_BACKEND_BOX_HALF_EXTENT
    builder.add_shape_mesh(body=-1, mesh=newton.Mesh.create_box(half, half, half), cfg=cfg, label="cube_mesh")
    _add_soft_triangle_with_edges(builder, points)
    return builder.finalize(device=device)


def _collide_mesh_backend(model, backend, *, gap=0.02, full_surface=True):
    pipeline = newton.CollisionPipeline(
        model,
        broad_phase="nxn",
        soft_contact_gap=gap,
        enable_rigid_soft_full_surface_contact=full_surface,
        rigid_soft_full_surface_mesh_backend=backend,
    )
    contacts = pipeline.contacts()
    state = model.state()
    pipeline.collide(state, contacts)
    return pipeline, contacts, state


def _soft_contact_rows(contacts, state):
    """Return per-row kind, soft-side point, rigid point, normal, shape, and soft indices."""
    count = int(contacts.soft_contact_count.numpy()[0])
    indices = contacts.soft_contact_indices.numpy()[:count]
    weights = contacts.soft_contact_barycentric.numpy()[:count]
    particle_q = state.particle_q.numpy()
    points = np.zeros((count, 3))
    for row in range(count):
        for corner in range(3):
            if indices[row, corner] >= 0:
                points[row] += weights[row, corner] * particle_q[indices[row, corner]]
    kinds = np.where(indices[:, 1] < 0, "V", np.where(indices[:, 2] < 0, "E", "F"))
    return (
        kinds,
        points,
        contacts.soft_contact_body_pos.numpy()[:count].astype(np.float64),
        contacts.soft_contact_normal.numpy()[:count].astype(np.float64),
        contacts.soft_contact_shape.numpy()[:count],
        indices,
    )


def _sorted_soft_contact_rows(contacts):
    count = int(contacts.soft_contact_count.numpy()[0])
    rows = np.concatenate(
        [
            contacts.soft_contact_shape.numpy()[:count, None].astype(np.float64),
            contacts.soft_contact_indices.numpy()[:count].astype(np.float64),
            contacts.soft_contact_barycentric.numpy()[:count],
            contacts.soft_contact_body_pos.numpy()[:count],
            contacts.soft_contact_normal.numpy()[:count],
        ],
        axis=1,
    )
    return rows[np.lexsort(np.round(rows, 5).T[::-1])]


def _check_soft_replay_slots(test, model, pipeline, contacts):
    """Check that every soft-contact row sits in the replay slot of the pass and pair that made it.

    The fixed-size passes share ``soft_contact_tids`` in this order: per-particle, edge, face,
    heightfield face, SDF mesh vertex. Valid for scenes without BVH mesh contacts, which use no slot.
    """
    count = int(contacts.soft_contact_count.numpy()[0])
    tids = contacts.soft_contact_tids.numpy()
    indices = contacts.soft_contact_indices.numpy()
    shapes = contacts.soft_contact_shape.numpy()
    edge_corners = model.edge_indices.numpy()[:, 2:4]
    tri_corners = model.tri_indices.numpy()
    passes = (
        ("particle", pipeline.soft_rigid_contact_pairs, None),
        ("edge", pipeline.soft_edge_rigid_pairs, edge_corners),
        ("face", pipeline.soft_face_rigid_pairs, tri_corners),
        ("heightfield face", pipeline._soft_heightfield_face_pairs, tri_corners),
        ("SDF mesh vertex", pipeline._soft_sdf_vertex_pairs, None),
    )
    test.assertEqual(tids.shape[0], sum(len(pairs) for _name, pairs, _corners in passes))
    base = 0
    rows = []
    for name, pair_array, corners in passes:
        pairs = pair_array.numpy().reshape(-1, 2)
        slots = tids[base : base + len(pairs)]
        used = slots >= 0
        row = slots[used]
        feature = pairs[used, 0]
        expected = feature[:, None] if corners is None else corners[feature]
        np.testing.assert_array_equal(shapes[row], pairs[used, 1], err_msg=name)
        np.testing.assert_array_equal(indices[row, : expected.shape[1]], expected, err_msg=name)
        np.testing.assert_array_equal(indices[row, expected.shape[1] :], -1, err_msg=name)
        rows.append(row)
        base += len(pairs)
    np.testing.assert_array_equal(np.sort(np.concatenate(rows)), np.arange(count))


def test_mesh_backend_rejects_unknown_value(test, device):
    """Reject an unsupported full-surface mesh back-end name."""
    builder = newton.ModelBuilder()
    builder.add_shape_box(body=-1, hx=0.5, hy=0.5, hz=0.5)
    model = builder.finalize(device=device)
    with test.assertRaisesRegex(ValueError, "rigid_soft_full_surface_mesh_backend"):
        newton.CollisionPipeline(model, rigid_soft_full_surface_mesh_backend="volume")


def test_mesh_sdf_backend_keeps_bvh_without_volume_sdf(test, device):
    """Keep BVH feature contacts, with a warning, for a mesh that has no volume SDF."""
    model = _mesh_backend_cube_model(
        device, [(-0.2, -0.2, 0.505), (0.2, -0.2, 0.505), (0.0, 0.2, 0.505)], force_sdf=False
    )
    _pipeline, expected, _state = _collide_mesh_backend(model, "bvh")
    with test.assertWarnsRegex(newton.NewtonWarning, "cube_mesh"):
        pipeline, contacts, _state = _collide_mesh_backend(model, "sdf")
    test.assertEqual(len(pipeline._soft_sdf_mesh_shapes), 0)
    test.assertIsNotNone(pipeline._soft_mesh_contact_data)
    test.assertGreater(int(contacts.soft_contact_count.numpy()[0]), 0)
    np.testing.assert_allclose(_sorted_soft_contact_rows(contacts), _sorted_soft_contact_rows(expected), atol=1.0e-6)


def test_mesh_sdf_backend_deep_triangle_matches_exact_distance(test, device):
    """Report the true depth and exit direction for a triangle deep inside a mesh.

    The triangle sits 0.15 m below the cube's top face, far beyond the 0.02 m contact band and
    far from every other face. Every vertex, edge, and face row must point to the top face.
    The same model then checks an inactive particle, particle collision enabled after
    construction, and that the back-end is ignored without full-surface contact.
    """
    points = [(-0.05, -0.04, 0.35), (0.06, -0.03, 0.35), (0.0, 0.07, 0.36)]
    model = _mesh_backend_cube_model(device, points)
    with warnings.catch_warnings():
        warnings.simplefilter("error", newton.NewtonWarning)
        pipeline, contacts, state = _collide_mesh_backend(model, "sdf")
    np.testing.assert_array_equal(pipeline._soft_sdf_mesh_shapes, [0])
    test.assertIsNone(pipeline._soft_mesh_contact_data)
    test.assertIsNone(contacts._soft_contact_mesh_features)

    kinds, soft_points, rigid_points, normals, _shapes, indices = _soft_contact_rows(contacts, state)
    test.assertEqual(Counter(kinds.tolist()), Counter({"V": 3, "E": 3, "F": 1}))
    # Each deeply penetrating vertex keeps its own row.
    test.assertEqual(sorted(indices[kinds == "V", 0].tolist()), [0, 1, 2])
    exact_phi, exact_grad = _exact_cube_sdf(soft_points)
    signed_distance = np.einsum("ij,ij->i", normals, soft_points - rigid_points)
    np.testing.assert_allclose(signed_distance, exact_phi, atol=5.0e-3)
    np.testing.assert_allclose(normals, exact_grad, atol=2.0e-2)
    np.testing.assert_allclose(rigid_points[:, 2], _MESH_BACKEND_BOX_HALF_EXTENT, atol=5.0e-3)

    with test.subTest(check="deterministic ordering preserves all three vertex rows"):
        ordered = newton.CollisionPipeline(
            model,
            broad_phase="nxn",
            soft_contact_gap=0.02,
            enable_rigid_soft_full_surface_contact=True,
            rigid_soft_full_surface_mesh_backend="sdf",
            deterministic=wp.DeterministicMode.RUN_TO_RUN,
        )
        ordered_contacts = ordered.contacts()
        ordered.collide(state, ordered_contacts)
        np.testing.assert_allclose(_sorted_soft_contact_rows(ordered_contacts), _sorted_soft_contact_rows(contacts))

    with test.subTest(check="inactive particle"):
        # An inactive particle loses its vertex row.
        active_flags = model.particle_flags.numpy()
        flags = active_flags.copy()
        flags[0] &= ~int(ParticleFlags.ACTIVE)
        model.particle_flags.assign(flags)
        _pipeline, contacts, state = _collide_mesh_backend(model, "sdf")
        kinds, _soft_points, _rigid_points, _normals, _shapes, indices = _soft_contact_rows(contacts, state)
        test.assertEqual(sorted(indices[kinds == "V", 0].tolist()), [1, 2])
        model.particle_flags.assign(active_flags)

    with test.subTest(check="particle collision enabled after construction"):
        # A mesh with a volume SDF uses SDF contacts once its particle collision is enabled.
        enabled = model.shape_flags.numpy()
        model.shape_flags.assign(enabled & ~int(ShapeFlags.COLLIDE_PARTICLES))
        with warnings.catch_warnings():
            warnings.simplefilter("error", newton.NewtonWarning)
            pipeline = newton.CollisionPipeline(
                model,
                broad_phase="nxn",
                soft_contact_gap=0.02,
                enable_rigid_soft_full_surface_contact=True,
                rigid_soft_full_surface_mesh_backend="sdf",
            )
        np.testing.assert_array_equal(pipeline._soft_sdf_mesh_shapes, [0])
        contacts = pipeline.contacts()
        state = model.state()
        pipeline.collide(state, contacts)
        test.assertEqual(int(contacts.soft_contact_count.numpy()[0]), 0)
        model.shape_flags.assign(enabled)
        pipeline.collide(state, contacts)
        kinds, _soft_points, _rigid_points, _normals, _shapes, _indices = _soft_contact_rows(contacts, state)
        test.assertEqual(Counter(kinds.tolist()), Counter({"V": 3, "E": 3, "F": 1}))

    with test.subTest(check="ignored without full-surface contact"):
        _pipeline, expected, _state = _collide_mesh_backend(model, "bvh", full_surface=False)
        with warnings.catch_warnings():
            warnings.simplefilter("error", newton.NewtonWarning)
            pipeline, contacts, _state = _collide_mesh_backend(model, "sdf", full_surface=False)
        test.assertEqual(len(pipeline._soft_sdf_mesh_shapes), 0)
        test.assertEqual(len(pipeline._soft_sdf_vertex_pairs), 0)
        np.testing.assert_array_equal(_sorted_soft_contact_rows(contacts), _sorted_soft_contact_rows(expected))


def test_mesh_sdf_backend_edge_crosses_one_of_two_boxes(test, device):
    """Find the penetrating minimum when a second box passes close to the edge."""
    box = newton.Mesh.create_box(0.2, 0.2, 0.2)
    vertices = np.asarray(box.vertices).reshape(-1, 3)
    indices = np.asarray(box.indices).reshape(-1)
    # The x-axis crosses the first box and misses the second by 0.12 m. A single
    # golden-section search discards the first box on its first comparison.
    centers = np.array([(-0.72, 0.0, 0.0), (0.2, 0.32, 0.0)], dtype=np.float32)
    mesh = newton.Mesh(
        vertices=np.vstack([vertices + center for center in centers]),
        indices=np.concatenate((indices, indices + len(vertices))),
    )
    builder = newton.ModelBuilder()
    cfg = newton.ModelBuilder.ShapeConfig(has_shape_collision=False, has_particle_collision=True)
    cfg.configure_sdf(force_sdf=True)
    builder.add_shape_mesh(body=-1, mesh=mesh, cfg=cfg)
    for x in (-1.0, 1.0):
        builder.add_particle(wp.vec3(x, 0.0, 0.0), wp.vec3(0.0), 0.1, radius=0.0)
    builder.add_edge(-1, -1, 0, 1)
    model = builder.finalize(device=device)
    _pipeline, contacts, state = _collide_mesh_backend(model, "sdf")
    kinds, points, _rigid, _normals, _shapes, _indices = _soft_contact_rows(contacts, state)
    test.assertEqual(kinds.tolist(), ["E"])
    test.assertAlmostEqual(points[0, 0], -0.72, delta=0.02)


def test_mesh_sdf_backend_pierced_corner_points_outward(test, device):
    """Push the inside part of a triangle that pierces a mesh corner region outward.

    One vertex lies inside the cube near its +x face; the other two lie outside above the top
    face. Each row must report the true depth of its soft point and an outward direction.
    """
    points = [(0.30, 0.0, 0.62), (0.44, 0.0, 0.30), (0.30, 0.25, 0.62)]
    model = _mesh_backend_cube_model(device, points)
    _pipeline, contacts, state = _collide_mesh_backend(model, "sdf")
    kinds, soft_points, rigid_points, normals, _shapes, indices = _soft_contact_rows(contacts, state)
    test.assertEqual(Counter(kinds.tolist()), Counter({"V": 1, "E": 2, "F": 1}))
    test.assertEqual(indices[kinds == "V", 0].tolist(), [1])
    exact_phi, exact_grad = _exact_cube_sdf(soft_points)
    test.assertTrue(np.all(exact_phi < 0.0), "every row must sit on the penetrating part")
    signed_distance = np.einsum("ij,ij->i", normals, soft_points - rigid_points)
    np.testing.assert_allclose(signed_distance, exact_phi, atol=5.0e-3)
    np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.0, atol=1.0e-4)
    # Rows near the corner's interior bisector blend the two exit directions; none points inward.
    test.assertTrue(np.all(normals[:, 0] > 0.5))
    test.assertTrue(np.all(normals[:, 2] > -1.0e-3))
    test.assertTrue(np.all(np.einsum("ij,ij->i", normals, exact_grad) > 0.7))
    # The vertex row is away from the bisector and matches the exact direction.
    np.testing.assert_allclose(normals[kinds == "V"], exact_grad[kinds == "V"], atol=2.0e-2)


def test_mesh_sdf_backend_mixed_scene_routes_each_mesh(test, device):
    """Route a mesh with a volume SDF to SDF contacts while its neighbor keeps BVH contacts."""
    builder = newton.ModelBuilder()
    half = _MESH_BACKEND_BOX_HALF_EXTENT
    for label, x, force_sdf in (("sdf_mesh", -1.0, True), ("bvh_mesh", 1.0, False)):
        cfg = newton.ModelBuilder.ShapeConfig(has_shape_collision=False, has_particle_collision=True)
        cfg.configure_sdf(force_sdf=force_sdf)
        builder.add_shape_mesh(
            body=-1,
            xform=wp.transform(wp.vec3(x, 0.0, 0.0), wp.quat_identity()),
            mesh=newton.Mesh.create_box(half, half, half),
            cfg=cfg,
            label=label,
        )
        _add_soft_triangle_with_edges(builder, [(x - 0.2, -0.2, 0.505), (x + 0.2, -0.2, 0.505), (x, 0.2, 0.505)])
    model = builder.finalize(device=device)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pipeline, contacts, state = _collide_mesh_backend(model, "sdf")
    messages = [str(w.message) for w in caught if issubclass(w.category, newton.NewtonWarning)]
    test.assertEqual(len(messages), 1)
    test.assertIn("bvh_mesh", messages[0])
    test.assertNotIn("sdf_mesh", messages[0])
    np.testing.assert_array_equal(pipeline._soft_sdf_mesh_shapes, [0])
    test.assertIsNotNone(pipeline._soft_mesh_contact_data)

    kinds, _soft_points, _rigid_points, _normals, shapes, _indices = _soft_contact_rows(contacts, state)
    features = contacts._soft_contact_mesh_features.numpy()[: len(kinds)]
    test.assertEqual(Counter(kinds[shapes == 0].tolist()), Counter({"V": 3, "E": 3, "F": 1}))
    np.testing.assert_array_equal(features[shapes == 0], -1)
    test.assertGreater(int(np.count_nonzero(shapes == 1)), 0)
    test.assertTrue(np.all(np.any(features[shapes == 1] >= 0, axis=1)), "BVH rows carry rigid feature ids")

    # The BVH mesh alone produces the same rows as it does in the mixed scene.
    _pipeline, bvh_contacts, _state = _collide_mesh_backend(model, "bvh")
    bvh_rows = _sorted_soft_contact_rows(bvh_contacts)
    mixed_rows = _sorted_soft_contact_rows(contacts)
    np.testing.assert_allclose(mixed_rows[mixed_rows[:, 0] == 1], bvh_rows[bvh_rows[:, 0] == 1], atol=1.0e-6)


def test_mesh_sdf_backend_moving_body_frames(test, device):
    """Report SDF mesh contacts in the body frame and their normals in the world frame.

    The second pose is set on the state after the pipeline is built, so the contacts must follow
    the body pose of the state and not the initial pose of the model.
    """
    half = _MESH_BACKEND_BOX_HALF_EXTENT
    body_xform = wp.transform(wp.vec3(1.0, -2.0, 0.5), wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), 0.5 * wp.pi))
    moved_xform = wp.transform(wp.vec3(-0.5, 1.0, 2.0), wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), 0.3 * wp.pi))
    shape_xform = wp.transform(wp.vec3(0.1, 0.0, 0.0), wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 0.25 * wp.pi))
    local_points = [(-0.05, -0.04, 0.35), (0.06, -0.03, 0.35), (0.0, 0.07, 0.36)]

    def world_points(xform):
        shape_to_world = wp.transform_multiply(xform, shape_xform)
        return [wp.transform_point(shape_to_world, wp.vec3(*p)) for p in local_points]

    builder = newton.ModelBuilder()
    body = builder.add_body(xform=body_xform, mass=1.0, inertia=wp.mat33(np.eye(3)))
    cfg = newton.ModelBuilder.ShapeConfig(density=0.0, has_shape_collision=False, has_particle_collision=True)
    cfg.configure_sdf(force_sdf=True)
    builder.add_shape_mesh(body=body, xform=shape_xform, mesh=newton.Mesh.create_box(half, half, half), cfg=cfg)
    _add_soft_triangle_with_edges(builder, world_points(body_xform))
    model = builder.finalize(device=device)
    pipeline, contacts, state = _collide_mesh_backend(model, "sdf")

    for pose, xform in (("initial", body_xform), ("moved after construction", moved_xform)):
        with test.subTest(pose=pose):
            state.body_q.assign(wp.array([xform], dtype=wp.transform, device=device))
            state.particle_q.assign(wp.array(world_points(xform), dtype=wp.vec3, device=device))
            pipeline.collide(state, contacts)
            kinds, soft_points, body_points, normals, _shapes, _indices = _soft_contact_rows(contacts, state)
            test.assertEqual(Counter(kinds.tolist()), Counter({"V": 3, "E": 3, "F": 1}))
            world_to_shape = wp.transform_inverse(wp.transform_multiply(xform, shape_xform))
            body_to_shape = wp.transform_inverse(shape_xform)
            soft_local = np.array([wp.transform_point(world_to_shape, wp.vec3(*p)) for p in soft_points])
            rigid_local = np.array([wp.transform_point(body_to_shape, wp.vec3(*p)) for p in body_points])
            normals_local = np.array([wp.transform_vector(world_to_shape, wp.vec3(*n)) for n in normals])
            exact_phi, exact_grad = _exact_cube_sdf(soft_local)
            np.testing.assert_allclose(
                np.einsum("ij,ij->i", normals_local, soft_local - rigid_local), exact_phi, atol=5.0e-3
            )
            np.testing.assert_allclose(normals_local, exact_grad, atol=2.0e-2)
            np.testing.assert_allclose(rigid_local[:, 2], half, atol=5.0e-3)


def test_mesh_sdf_backend_multi_world_pairs(test, device):
    """Pair SDF mesh contacts within a world and with global shapes, never across worlds."""
    half = _MESH_BACKEND_BOX_HALF_EXTENT
    points = [(-0.05, -0.04, 0.35), (0.06, -0.03, 0.35), (0.0, 0.07, 0.36)]
    cfg = newton.ModelBuilder.ShapeConfig(has_shape_collision=False, has_particle_collision=True)
    cfg.configure_sdf(force_sdf=True)

    def world_builder(with_mesh):
        sub = newton.ModelBuilder()
        if with_mesh:
            sub.add_shape_mesh(body=-1, mesh=newton.Mesh.create_box(half, half, half), cfg=cfg)
        _add_soft_triangle_with_edges(sub, points)
        return sub

    with test.subTest(layout="per-world meshes"):
        builder = newton.ModelBuilder()
        builder.add_world(world_builder(True))
        builder.add_world(world_builder(True))
        model = builder.finalize(device=device)
        pipeline, contacts, state = _collide_mesh_backend(model, "sdf")
        test.assertEqual(len(pipeline._soft_sdf_mesh_shapes), 2)
        kinds, _soft, _rigid, _normals, shapes, indices = _soft_contact_rows(contacts, state)
        test.assertEqual(Counter(kinds.tolist()), Counter({"V": 6, "E": 6, "F": 2}))
        particle_world = model.particle_world.numpy()
        shape_world = model.shape_world.numpy()
        np.testing.assert_array_equal(particle_world[indices[:, 0]], shape_world[shapes])

    with test.subTest(layout="global mesh"):
        builder = newton.ModelBuilder()
        builder.add_shape_mesh(body=-1, mesh=newton.Mesh.create_box(half, half, half), cfg=cfg)
        builder.add_world(world_builder(False))
        builder.add_world(world_builder(False))
        model = builder.finalize(device=device)
        _pipeline, contacts, state = _collide_mesh_backend(model, "sdf")
        kinds, _soft, _rigid, _normals, _shapes, _indices = _soft_contact_rows(contacts, state)
        test.assertEqual(Counter(kinds.tolist()), Counter({"V": 6, "E": 6, "F": 2}))


def test_mesh_sdf_backend_nonuniform_scale(test, device):
    """Keep SDF mesh contacts accurate under nonuniform shape scale, including vertex rows."""
    with test.subTest(gap="outside"):
        model = _nonuniform_box_mesh_gap_model(device, tri_x=1.08)
        _pipeline, contacts, _state = _collide_mesh_backend(model, "sdf", gap=0.06)
        test.assertEqual(int(contacts.soft_contact_count.numpy()[0]), 0)
    with test.subTest(gap="inside"):
        model = _nonuniform_box_mesh_gap_model(device, tri_x=1.03)
        pipeline, contacts, state = _collide_mesh_backend(model, "sdf", gap=0.06)
        np.testing.assert_array_equal(pipeline._soft_sdf_mesh_shapes, [0])
        kinds, _soft_points, rigid_points, normals, _shapes, _indices = _soft_contact_rows(contacts, state)
        test.assertEqual(Counter(kinds.tolist()), Counter({"V": 3, "F": 1}))
        np.testing.assert_allclose(rigid_points[:, 0], 1.0, atol=5.0e-3)
        np.testing.assert_allclose(normals, np.broadcast_to([1.0, 0.0, 0.0], normals.shape), atol=2.0e-2)


def test_mesh_sdf_backend_oblique_face_nonuniform_scale(test, device):
    """Report the true distance to a face that is oblique to a nonuniform shape scale.

    A cube rotated 45 degrees about z and scaled by (4, 1, 1) has a face with normal
    ``normalize(S^-1 (1, 1, 0))``. A point 0.06 m off that face before scaling is 0.0823 m off
    it after scaling; scaling the distance by ``|S n|`` would report 0.175 m and drop the contact.
    """
    cube = newton.Mesh.create_box(0.5, 0.5, 0.5)
    c = math.sqrt(0.5)
    rotation = np.array([[c, -c, 0.0], [c, c, 0.0], [0.0, 0.0, 1.0]])
    rotated = newton.Mesh(
        vertices=(np.asarray(cube.vertices) @ rotation.T).astype(np.float32), indices=np.asarray(cube.indices).copy()
    )
    normal = np.array([c, c, 0.0])
    scale = np.array([4.0, 1.0, 1.0])
    point = scale * (0.56 * normal)
    scaled_normal = (normal / scale) / np.linalg.norm(normal / scale)
    true_distance = 0.06 / np.linalg.norm(normal / scale)

    builder = newton.ModelBuilder()
    cfg = newton.ModelBuilder.ShapeConfig(has_shape_collision=False, has_particle_collision=True)
    cfg.configure_sdf(force_sdf=True)
    builder.add_shape_mesh(body=-1, mesh=rotated, scale=tuple(scale), cfg=cfg)
    builder.add_particle(wp.vec3(*point), wp.vec3(0.0), 0.1, radius=0.0)
    model = builder.finalize(device=device)
    _pipeline, contacts, state = _collide_mesh_backend(model, "sdf", gap=0.1)
    kinds, soft_points, rigid_points, normals, _shapes, _indices = _soft_contact_rows(contacts, state)
    test.assertEqual(kinds.tolist(), ["V"])
    test.assertAlmostEqual(float(np.dot(normals[0], soft_points[0] - rigid_points[0])), true_distance, delta=5.0e-3)
    np.testing.assert_allclose(normals[0], scaled_normal, atol=2.0e-2)
    test.assertAlmostEqual(float(np.dot(rigid_points[0] - scale * (0.5 * normal), scaled_normal)), 0.0, delta=5.0e-3)


def test_mesh_sdf_backend_negative_margin_nonuniform_scale(test, device):
    """Keep edge and face contacts whose acceptance threshold is negative under nonuniform scale.

    A negative shape margin beyond the contact gap accepts only penetrating features. The cull
    bound must then stay below the accurate distance for points inside the shape. The scale is
    mirrored, so the bound must also use the magnitude of each scale component.
    """
    builder = newton.ModelBuilder()
    cfg = newton.ModelBuilder.ShapeConfig(has_shape_collision=False, has_particle_collision=True, margin=-0.06)
    cfg.configure_sdf(force_sdf=True)
    builder.add_shape_mesh(body=-1, mesh=newton.Mesh.create_box(0.5, 0.5, 0.5), scale=(-4.0, 1.0, 1.0), cfg=cfg)
    # A small triangle 0.08 m inside the scaled +x face at x = 2.0.
    _add_soft_triangle_with_edges(builder, [(1.92, -0.001, -0.001), (1.92, 0.001, -0.001), (1.92, 0.0, 0.001)])
    model = builder.finalize(device=device)
    _pipeline, contacts, state = _collide_mesh_backend(model, "sdf", gap=0.01)
    kinds, soft_points, rigid_points, normals, _shapes, _indices = _soft_contact_rows(contacts, state)
    test.assertEqual(Counter(kinds.tolist()), Counter({"V": 3, "E": 3, "F": 1}))
    np.testing.assert_allclose(np.einsum("ij,ij->i", normals, soft_points - rigid_points), -0.08, atol=5.0e-3)


def test_mesh_sdf_backend_compact_search_keeps_mesh_rows(test, device):
    """Keep mesh rows when the compact search dispatches geometry-specialized kernels.

    The specialized kernels process one analytic geometry type each, so a mesh sharing the pair
    stream with a box needs its own compact kernel.
    """
    builder = newton.ModelBuilder()
    half = _MESH_BACKEND_BOX_HALF_EXTENT
    cfg = newton.ModelBuilder.ShapeConfig(has_shape_collision=False, has_particle_collision=True)
    cfg.configure_sdf(force_sdf=True)
    builder.add_shape_mesh(
        body=-1,
        xform=wp.transform(wp.vec3(-0.6, 0.0, 0.0), wp.quat_identity()),
        mesh=newton.Mesh.create_box(half, half, half),
        cfg=cfg,
    )
    builder.add_shape_box(
        body=-1, xform=wp.transform(wp.vec3(0.6, 0.0, 0.0), wp.quat_identity()), hx=half, hy=half, hz=half
    )
    builder.add_cloth_grid(
        pos=wp.vec3(-1.0, -0.4, 0.51),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0),
        dim_x=10,
        dim_y=4,
        cell_x=0.2,
        cell_y=0.2,
        mass=0.1,
    )
    model = builder.finalize(device=device)

    def collide(compact):
        patches = [
            mock.patch(f"newton._src.{module}._SDF_COMPACTION_MIN_PAIRS", 0)
            for module in ("sim.collide", "geometry.soft_contacts_sdf")
        ] + [
            mock.patch(f"newton._src.geometry.soft_contacts_sdf.{name}", 0)
            for name in ("_SDF_SPECIALIZATION_MIN_PAIRS_PER_GEO", "_SDF_EDGE_MIXED_SPECIALIZATION_MIN_PAIRS_PER_GEO")
        ]
        with contextlib.ExitStack() as stack:
            if compact:
                for patch in patches:
                    stack.enter_context(patch)
            pipeline, contacts, state = _collide_mesh_backend(model, "sdf", gap=0.05)
            wp.synchronize_device(device)
        test.assertEqual(pipeline._soft_sdf_fallback_tids.shape[0] > 0, compact)
        # The SDF mesh vertex pass shares the replay slots with the per-particle, edge, and face passes.
        test.assertGreater(pipeline.soft_contact_pair_count, 0)
        test.assertGreater(len(pipeline._soft_sdf_vertex_pairs), 0)
        _check_soft_replay_slots(test, model, pipeline, contacts)
        return contacts, state

    fused, state = collide(compact=False)
    compact, _state = collide(compact=True)
    kinds, _soft_points, _rigid_points, _normals, shapes, _indices = _soft_contact_rows(compact, state)
    for shape in (0, 1):
        for kind in ("E", "F"):
            test.assertGreater(int(np.count_nonzero((shapes == shape) & (kinds == kind))), 0, (shape, kind))
    # The fused and compact kernels are separately compiled variants of the same math.
    np.testing.assert_allclose(_sorted_soft_contact_rows(compact), _sorted_soft_contact_rows(fused), atol=1.0e-6)


# Host-side argument validation; one device is enough.
add_function_test(
    TestFullSurfaceSoftContact,
    "test_mesh_backend_rejects_unknown_value",
    test_mesh_backend_rejects_unknown_value,
    devices=soft_devices[:1],
)
add_function_test(
    TestFullSurfaceSoftContact,
    "test_mesh_sdf_backend_keeps_bvh_without_volume_sdf",
    test_mesh_sdf_backend_keeps_bvh_without_volume_sdf,
    devices=soft_devices,
)
for _name, _fn in (
    (
        "test_mesh_sdf_backend_deep_triangle_matches_exact_distance",
        test_mesh_sdf_backend_deep_triangle_matches_exact_distance,
    ),
    ("test_mesh_sdf_backend_edge_crosses_one_of_two_boxes", test_mesh_sdf_backend_edge_crosses_one_of_two_boxes),
    ("test_mesh_sdf_backend_pierced_corner_points_outward", test_mesh_sdf_backend_pierced_corner_points_outward),
    ("test_mesh_sdf_backend_mixed_scene_routes_each_mesh", test_mesh_sdf_backend_mixed_scene_routes_each_mesh),
    ("test_mesh_sdf_backend_moving_body_frames", test_mesh_sdf_backend_moving_body_frames),
    ("test_mesh_sdf_backend_multi_world_pairs", test_mesh_sdf_backend_multi_world_pairs),
    ("test_mesh_sdf_backend_nonuniform_scale", test_mesh_sdf_backend_nonuniform_scale),
    (
        "test_mesh_sdf_backend_oblique_face_nonuniform_scale",
        test_mesh_sdf_backend_oblique_face_nonuniform_scale,
    ),
    (
        "test_mesh_sdf_backend_negative_margin_nonuniform_scale",
        test_mesh_sdf_backend_negative_margin_nonuniform_scale,
    ),
    ("test_mesh_sdf_backend_compact_search_keeps_mesh_rows", test_mesh_sdf_backend_compact_search_keeps_mesh_rows),
):
    # Volume SDFs are built with CUDA kernels and 3D textures.
    add_function_test(TestFullSurfaceSoftContact, _name, _fn, devices=get_cuda_test_devices())


# ---------------------------------------------------------------------------
# End-to-end: all shape types + random soft triangles, full-surface on, no
# false positives / false negatives vs a brute-force grid min of the same
# eval_shape_sdf. (For analytic shapes the optimizer evaluates phi on the
# feature, so phi* >= true min => false positives are structurally impossible;
# this guards false negatives and the dispatch/record matching too.)
# ---------------------------------------------------------------------------


@wp.kernel
def _brute_face_min_kernel(
    n_tris: wp.int32,
    particle_q: wp.array[wp.vec3],
    tri_indices: wp.array2d[wp.int32],
    shape_body: wp.array[wp.int32],
    shape_type: wp.array[wp.int32],
    shape_flags: wp.array[wp.int32],
    shape_transform: wp.array[wp.transform],
    shape_scale: wp.array[wp.vec3],
    body_q: wp.array[wp.transform],
    shape_sdf_index: wp.array[wp.int32],
    texture_sdf_table: wp.array[TextureSDFData],
    n_grid: wp.int32,
    out_min: wp.array[float],
):
    tid = wp.tid()
    shape_index = tid // n_tris
    t = tid % n_tris
    out_min[tid] = 1.0e10
    if (shape_flags[shape_index] & ShapeFlags.COLLIDE_PARTICLES) == 0:
        return
    geo = shape_type[shape_index]
    sdf_idx = shape_sdf_index[shape_index]
    if (not _is_analytic(geo)) and sdf_idx < 0:
        return
    _X_bs, _X_ws, X_sw = _shape_frames(shape_body, body_q, shape_transform, shape_index)
    a = wp.transform_point(X_sw, particle_q[tri_indices[t, 0]])
    b = wp.transform_point(X_sw, particle_q[tri_indices[t, 1]])
    c = wp.transform_point(X_sw, particle_q[tri_indices[t, 2]])
    scale = shape_scale[shape_index]
    m = float(1.0e10)
    for k in range((n_grid + 1) * (n_grid + 1)):
        i = k // (n_grid + 1)
        j = k % (n_grid + 1)
        if i + j <= n_grid:
            u = float(i) / float(n_grid)
            v = float(j) / float(n_grid)
            _phi_l, phi, _g = eval_shape_sdf(geo, scale, u * a + v * b + (1.0 - u - v) * c, sdf_idx, texture_sdf_table)
            m = wp.min(m, phi)
    out_min[tid] = m


@wp.kernel
def _brute_edge_min_kernel(
    n_edges: wp.int32,
    particle_q: wp.array[wp.vec3],
    edge_indices: wp.array2d[wp.int32],
    shape_body: wp.array[wp.int32],
    shape_type: wp.array[wp.int32],
    shape_flags: wp.array[wp.int32],
    shape_transform: wp.array[wp.transform],
    shape_scale: wp.array[wp.vec3],
    body_q: wp.array[wp.transform],
    shape_sdf_index: wp.array[wp.int32],
    texture_sdf_table: wp.array[TextureSDFData],
    n_grid: wp.int32,
    out_min: wp.array[float],
):
    tid = wp.tid()
    shape_index = tid // n_edges
    e = tid % n_edges
    out_min[tid] = 1.0e10
    if (shape_flags[shape_index] & ShapeFlags.COLLIDE_PARTICLES) == 0:
        return
    geo = shape_type[shape_index]
    sdf_idx = shape_sdf_index[shape_index]
    if (not _is_analytic(geo)) and sdf_idx < 0:
        return
    _X_bs, _X_ws, X_sw = _shape_frames(shape_body, body_q, shape_transform, shape_index)
    p = wp.transform_point(X_sw, particle_q[edge_indices[e, 2]])
    q = wp.transform_point(X_sw, particle_q[edge_indices[e, 3]])
    scale = shape_scale[shape_index]
    m = float(1.0e10)
    for i in range(n_grid + 1):
        u = float(i) / float(n_grid)
        _phi_l, phi, _g = eval_shape_sdf(geo, scale, (1.0 - u) * p + u * q, sdf_idx, texture_sdf_table)
        m = wp.min(m, phi)
    out_min[tid] = m


def _build_all_shapes_scene(device, rng):
    """Ground plane + the six analytic primitives, with random soft triangles seeded near each."""
    z = 1.0
    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    box_mesh = newton.Mesh.create_box(0.5, 0.5, 0.5)
    primitives = [
        (
            lambda: builder.add_shape_sphere(
                body=-1, xform=wp.transform(wp.vec3(0.0, 0.0, z), wp.quat_identity()), radius=0.5
            ),
            (0.0, 0.0, z),
            0.5,
        ),
        (
            lambda: builder.add_shape_box(
                body=-1, xform=wp.transform(wp.vec3(2.0, 0.0, z), wp.quat_identity()), hx=0.5, hy=0.5, hz=0.5
            ),
            (2.0, 0.0, z),
            0.6,
        ),
        (
            lambda: builder.add_shape_capsule(
                body=-1, xform=wp.transform(wp.vec3(4.0, 0.0, z), wp.quat_identity()), radius=0.4, half_height=0.4
            ),
            (4.0, 0.0, z),
            0.55,
        ),
        (
            lambda: builder.add_shape_cylinder(
                body=-1, xform=wp.transform(wp.vec3(6.0, 0.0, z), wp.quat_identity()), radius=0.5, half_height=0.4
            ),
            (6.0, 0.0, z),
            0.6,
        ),
        (
            lambda: builder.add_shape_cone(
                body=-1, xform=wp.transform(wp.vec3(8.0, 0.0, z), wp.quat_identity()), radius=0.5, half_height=0.5
            ),
            (8.0, 0.0, z),
            0.6,
        ),
        (
            lambda: builder.add_shape_ellipsoid(
                body=-1, xform=wp.transform(wp.vec3(10.0, 0.0, z), wp.quat_identity()), rx=0.5, ry=0.4, rz=0.6
            ),
            (10.0, 0.0, z),
            0.6,
        ),
        # MESH (a box-shaped triangle mesh): on CUDA its texture SDF is provisioned at finalize and
        # validated; on CPU texture SDFs are unavailable so the passes and the brute-force reference
        # both gate it out identically.
        (
            lambda: builder.add_shape_mesh(
                body=-1, xform=wp.transform(wp.vec3(12.0, 0.0, z), wp.quat_identity()), mesh=box_mesh
            ),
            (12.0, 0.0, z),
            0.6,
        ),
    ]
    centers, sizes = [], []
    for add, center, size in primitives:
        add()
        centers.append(np.array(center))
        sizes.append(size)

    verts, indices = [], []

    def add_tri(centroid):
        base = len(verts)
        for _ in range(3):
            off = rng.normal(0.0, 0.12, 3)
            verts.append(wp.vec3(float(centroid[0] + off[0]), float(centroid[1] + off[1]), float(centroid[2] + off[2])))
        indices.extend([base, base + 1, base + 2])

    for center, size in zip(centers, sizes, strict=True):
        for _ in range(5):
            d = rng.normal(0.0, 1.0, 3)
            d = d / np.linalg.norm(d)
            add_tri(center + d * (size + rng.uniform(-0.12, 0.18)))
    for _ in range(6):  # near the ground plane (z ~ 0)
        add_tri(np.array([rng.uniform(0.0, 10.0), rng.uniform(-1.0, 1.0), rng.uniform(-0.05, 0.22)]))

    builder.add_cloth_mesh(
        pos=wp.vec3(0.0, 0.0, 0.0),
        rot=wp.quat_identity(),
        scale=1.0,
        vel=wp.vec3(0.0, 0.0, 0.0),
        vertices=verts,
        indices=indices,
        density=0.1,
        particle_radius=0.0,  # so the pass threshold is exactly `margin` (matches the brute-force check)
    )
    configure_sdf_for_collision_shapes(builder)
    return builder.finalize(device=device)


def _soft_ef_contact_multiset(contacts):
    """Return order-independent, bit-exact edge/face records from a contacts buffer."""
    total = int(contacts.soft_contact_count.numpy()[0])
    capacity = int(contacts.soft_contact_max)
    if total > capacity:
        raise AssertionError(f"soft-contact overflow in equivalence test: {total} > {capacity}")

    corners = contacts.soft_contact_indices.numpy()[:total]
    shape = contacts.soft_contact_shape.numpy()[:total]
    bary_bits = np.ascontiguousarray(contacts.soft_contact_barycentric.numpy()[:total]).view(np.uint32).reshape(-1, 3)
    pos_bits = np.ascontiguousarray(contacts.soft_contact_body_pos.numpy()[:total]).view(np.uint32).reshape(-1, 3)
    vel_bits = np.ascontiguousarray(contacts.soft_contact_body_vel.numpy()[:total]).view(np.uint32).reshape(-1, 3)
    normal_bits = np.ascontiguousarray(contacts.soft_contact_normal.numpy()[:total]).view(np.uint32).reshape(-1, 3)
    return Counter(
        (
            int(shape[i]),
            *(int(v) for v in corners[i]),
            *(int(v) for v in bary_bits[i]),
            *(int(v) for v in pos_bits[i]),
            *(int(v) for v in vel_bits[i]),
            *(int(v) for v in normal_bits[i]),
        )
        for i in range(total)
    )


def _launch_soft_ef_multiset(pipeline, state, *, use_shape_aabbs: bool):
    contacts = pipeline.contacts()
    contacts.soft_contact_count.zero_()
    launch_soft_ef_contacts(
        model=pipeline.model,
        state=state,
        contacts=contacts,
        margin=pipeline.soft_contact_gap,
        device=pipeline.device,
        edge_pairs=pipeline.soft_edge_rigid_pairs,
        face_pairs=pipeline.soft_face_rigid_pairs,
        sdf_fallback_tids=pipeline._soft_sdf_fallback_tids,
        sdf_fallback_count=pipeline._soft_sdf_fallback_count,
        n_particle_pairs=0,
        shape_aabb_lower=pipeline.narrow_phase.shape_aabb_lower if use_shape_aabbs else None,
        shape_aabb_upper=pipeline.narrow_phase.shape_aabb_upper if use_shape_aabbs else None,
    )
    return _soft_ef_contact_multiset(contacts)


def test_soft_feature_aabb_cull_contact_multiset(test, device):
    """AABB culling and static evaluators preserve random mixed-shape edge/face contacts."""
    model = _build_all_shapes_scene(device, np.random.default_rng(17))
    pipeline = newton.CollisionPipeline(
        model,
        broad_phase="nxn",
        soft_contact_gap=0.1,
        enable_rigid_soft_full_surface_contact=True,
    )
    state = model.state()

    # Populate the narrow phase's current world AABBs before the isolated edge/face launches.
    pipeline.collide(state, pipeline.contacts())
    reference = _launch_soft_ef_multiset(pipeline, state, use_shape_aabbs=False)
    culled = _launch_soft_ef_multiset(pipeline, state, use_shape_aabbs=True)
    test.assertGreater(len(reference), 0)
    test.assertEqual(culled, reference)


def test_soft_feature_aabb_cull_multiset_margin_negative_gap(test, device):
    """AABB culling preserves the contact multiset with nonzero shape margins and negative gaps."""
    model = _build_all_shapes_scene(device, np.random.default_rng(23))
    model.shape_margin.fill_(0.03)
    model.shape_gap.fill_(-0.02)
    pipeline = newton.CollisionPipeline(
        model,
        broad_phase="nxn",
        soft_contact_gap=0.1,
        enable_rigid_soft_full_surface_contact=True,
    )
    state = model.state()

    # Populate the narrow phase's current world AABBs before the isolated edge/face launches.
    pipeline.collide(state, pipeline.contacts())
    reference = _launch_soft_ef_multiset(pipeline, state, use_shape_aabbs=False)
    culled = _launch_soft_ef_multiset(pipeline, state, use_shape_aabbs=True)
    test.assertGreater(len(reference), 0)
    test.assertEqual(culled, reference)


def test_end_to_end_no_false_pos_neg(test, device):
    """All shapes + random triangles: full-surface emissions match a brute-force grid min (no FP/FN)."""
    margin = 0.1
    model = _build_all_shapes_scene(device, np.random.default_rng(0))
    n_tris = model.tri_count
    n_edges = model.soft_mesh_adjacency.edge_indices.shape[0]
    n_shapes = model.shape_count

    pipeline = newton.CollisionPipeline(
        model,
        broad_phase="nxn",
        soft_contact_gap=margin,
        soft_contact_max=n_shapes * (n_tris + n_edges) + 16,
        enable_rigid_soft_full_surface_contact=True,
    )
    contacts = pipeline.contacts()
    state = model.state()
    contacts.soft_contact_count.zero_()
    edge_pairs = _build_soft_edge_rigid_contact_pairs(model)
    face_pairs = _build_soft_face_rigid_contact_pairs(model)
    face_fallback_tids = wp.empty(len(face_pairs), dtype=wp.int32, device=device)
    face_fallback_count = wp.zeros(1, dtype=wp.int32, device=device)
    launch_soft_ef_contacts(
        model=model,
        state=state,
        contacts=contacts,
        margin=margin,
        device=device,
        edge_pairs=edge_pairs,
        face_pairs=face_pairs,
        sdf_fallback_tids=face_fallback_tids,
        sdf_fallback_count=face_fallback_count,
        n_particle_pairs=0,
    )

    total = int(contacts.soft_contact_count.numpy()[0])
    rec_idx = contacts.soft_contact_indices.numpy()[:total]
    n_edge_rec = int(np.sum((rec_idx[:, 1] >= 0) & (rec_idx[:, 2] < 0)))
    n_face_rec = int(np.sum(rec_idx[:, 2] >= 0))
    test.assertGreater(n_edge_rec + n_face_rec, 0)  # the scene actually generates contacts

    # Brute-force ground truth: min phi per (shape, feature) using the same eval_shape_sdf.
    face_min = wp.empty(n_shapes * n_tris, dtype=float, device=device)
    edge_min = wp.empty(n_shapes * n_edges, dtype=float, device=device)
    shape_args = [
        model.shape_body,
        model.shape_type,
        model.shape_flags,
        model.shape_transform,
        model.shape_scale,
        state.body_q,
        model._shape_sdf_index,
        model._texture_sdf_data,
    ]
    # MeshAdjacency.edge_indices is host numpy; upload for the brute-force kernel.
    edge_indices_dev = wp.array(
        np.ascontiguousarray(model.soft_mesh_adjacency.edge_indices, dtype=np.int32), dtype=wp.int32, device=device
    )
    wp.launch(
        _brute_face_min_kernel,
        dim=n_shapes * n_tris,
        inputs=[n_tris, state.particle_q, model.tri_indices, *shape_args, 40],
        outputs=[face_min],
        device=device,
    )
    wp.launch(
        _brute_edge_min_kernel,
        dim=n_shapes * n_edges,
        inputs=[n_edges, state.particle_q, edge_indices_dev, *shape_args, 200],
        outputs=[edge_min],
        device=device,
    )
    face_min = face_min.numpy().reshape(n_shapes, n_tris)
    edge_min = edge_min.numpy().reshape(n_shapes, n_edges)

    # Emitted records self-describe via -1 padding; map each back to its (shape, feature) by matching
    # its corner set to the mesh's triangles / edges (records store particle ids, not a feature id).
    rec_shape = contacts.soft_contact_shape.numpy()[:total]
    tri_np = model.tri_indices.numpy()
    tri_by_corners = {frozenset(int(x) for x in tri_np[t]): t for t in range(n_tris)}
    adj_edges = np.asarray(model.soft_mesh_adjacency.edge_indices)  # matches edge_min's indexing
    edge_by_endpoints = {frozenset((int(adj_edges[e, 2]), int(adj_edges[e, 3]))): e for e in range(n_edges)}
    edge_owner = np.asarray(model.soft_mesh_adjacency.edge_tri_indices)[:, 0]

    emitted_faces = set()
    emitted_edge_owner = Counter()
    for i in range(total):
        c = rec_idx[i]
        if int(c[2]) >= 0:  # face record (v0, v1, v2)
            t = tri_by_corners.get(frozenset(int(x) for x in c))
            if t is not None:
                emitted_faces.add((int(rec_shape[i]), t))
        elif int(c[1]) >= 0:  # edge record (v0, v1, -1)
            e = edge_by_endpoints.get(frozenset((int(c[0]), int(c[1]))))
            if e is not None:
                emitted_edge_owner[(int(rec_shape[i]), int(edge_owner[e]))] += 1

    delta = 0.03  # margin band: optimizer tail + brute grid step; borderline cases are not asserted

    # Faces match exactly on (shape, tri).
    for s in range(n_shapes):
        for t in range(n_tris):
            if face_min[s, t] < margin - delta:
                test.assertIn(
                    (s, t), emitted_faces, f"false negative: face (shape {s}, tri {t}) phi={face_min[s, t]:.4f}"
                )
    for s, t in emitted_faces:
        test.assertLess(face_min[s, t], margin + delta, f"false positive: face (shape {s}, tri {t})")

    # Edges: one record per near owned edge, but the bary degenerates to a vertex when the contact is
    # at an endpoint, so match by owner triangle + count. For each (shape, owner-tri) the number of
    # emitted edge records must lie within [#edges clearly inside, #edges possibly inside].
    for s in range(n_shapes):
        for t in range(n_tris):
            near_lo = sum(1 for e in range(n_edges) if edge_owner[e] == t and edge_min[s, e] < margin - delta)
            near_hi = sum(1 for e in range(n_edges) if edge_owner[e] == t and edge_min[s, e] < margin + delta)
            got = emitted_edge_owner[(s, t)]
            test.assertGreaterEqual(got, near_lo, f"false negative: edges of (shape {s}, tri {t}): {got} < {near_lo}")
            test.assertLessEqual(got, near_hi, f"false positive: edges of (shape {s}, tri {t}): {got} > {near_hi}")


add_function_test(
    TestFullSurfaceSoftContact,
    "test_end_to_end_no_false_pos_neg",
    test_end_to_end_no_false_pos_neg,
    devices=soft_devices,
    check_output=False,  # CPU emits a benign warning when the mesh's texture SDF cannot be provisioned
)

add_function_test(
    TestFullSurfaceSoftContact,
    "test_soft_feature_aabb_cull_contact_multiset",
    test_soft_feature_aabb_cull_contact_multiset,
    devices=get_cuda_test_devices(),
)
add_function_test(
    TestFullSurfaceSoftContact,
    "test_soft_feature_aabb_cull_multiset_margin_negative_gap",
    test_soft_feature_aabb_cull_multiset_margin_negative_gap,
    devices=get_cuda_test_devices(),
)


def test_graph_capture_stable(test, device):
    """A flag-on collide is CUDA-graph-capturable and replays identical soft contacts."""
    builder = newton.ModelBuilder()
    builder.add_shape_box(
        body=-1, xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()), hx=0.5, hy=0.5, hz=0.5
    )
    builder.add_shape_mesh(body=-1, mesh=newton.Mesh.create_box(0.5, 0.5, 0.5))
    builder.add_cloth_grid(
        pos=wp.vec3(-0.4, -0.4, 0.45),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0, 0.0, 0.0),
        dim_x=4,
        dim_y=4,
        cell_x=0.2,
        cell_y=0.2,
        mass=0.1,
    )
    configure_sdf_for_collision_shapes(builder)
    model = builder.finalize(device=device)
    pipeline = newton.CollisionPipeline(
        model, broad_phase="nxn", soft_contact_gap=0.1, enable_rigid_soft_full_surface_contact=True
    )
    contacts = pipeline.contacts()
    state = model.state()

    # Warm up so all kernels are compiled before capture.
    pipeline.collide(state, contacts)
    counts0 = contacts.soft_contact_count.numpy().copy()
    total0 = int(counts0[0])
    test.assertGreater(int(np.sum(contacts.soft_contact_indices.numpy()[:total0][:, 1] >= 0)), 0)
    contact_multiset0 = _soft_ef_contact_multiset(contacts)

    # Capture the flag-on collide and replay it; counts must be stable across replays.
    with wp.ScopedCapture(device) as capture:
        pipeline.collide(state, contacts)
    for _ in range(3):
        wp.capture_launch(capture.graph)
        test.assertTrue(np.array_equal(contacts.soft_contact_count.numpy(), counts0))
        test.assertEqual(_soft_ef_contact_multiset(contacts), contact_multiset0)


add_function_test(
    TestFullSurfaceSoftContact,
    "test_graph_capture_stable",
    test_graph_capture_stable,
    devices=get_cuda_test_devices(),
)


def test_face_cull_uses_max_vertex_reach(test, device):
    """Regression: the FACE cull reach must be the max centroid-to-vertex distance, not circumradius.

    A deliberately non-equilateral triangle whose near vertex is also the one *farthest* from the
    centroid, so circumradius (~0.124) is smaller than the true reach (~0.163). The near vertex sits
    inside the sphere's contact margin (phi ~= 0.005 < 0.01), so a real FACE contact exists -- but the
    centroid SDF (~0.168) exceeds ``margin + circumradius`` (~0.134), so the old circumradius cull
    dropped the whole triangle. The correct reach keeps it (``margin + reach`` ~= 0.173 > 0.168).
    A sphere gives an unambiguous radial SDF, so the culled point is genuinely within margin.
    """
    builder = newton.ModelBuilder()
    builder.add_shape_sphere(body=-1, xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()), radius=0.1)
    # Near vertex b0 (just outside the sphere along +x) is farthest from the centroid; the a0/c0
    # cluster sits far out along +x, making the triangle strongly non-equilateral.
    b0 = builder.add_particle(wp.vec3(0.105, 0.0, 0.0), wp.vec3(0.0), 0.0, radius=0.0)
    a0 = builder.add_particle(wp.vec3(0.35, 0.03, 0.0), wp.vec3(0.0), 0.0, radius=0.0)
    c0 = builder.add_particle(wp.vec3(0.35, -0.03, 0.0), wp.vec3(0.0), 0.0, radius=0.0)
    builder.add_triangle(b0, a0, c0)

    builder.color()
    configure_sdf_for_collision_shapes(builder)
    model = builder.finalize(device=device)
    pipeline = newton.CollisionPipeline(
        model, broad_phase="nxn", soft_contact_gap=0.01, enable_rigid_soft_full_surface_contact=True
    )
    contacts = pipeline.contacts()
    state = model.state()

    pipeline.collide(state, contacts)
    total = int(contacts.soft_contact_count.numpy()[0])
    idx = contacts.soft_contact_indices.numpy()[:total]
    n_face = int(np.sum(idx[:, 2] >= 0))  # face records are (v0, v1, v2)
    test.assertGreater(
        n_face, 0, "FACE contact wrongly culled: the cull reach must be the max centroid-to-vertex distance"
    )


add_function_test(
    TestFullSurfaceSoftContact,
    "test_face_cull_uses_max_vertex_reach",
    test_face_cull_uses_max_vertex_reach,
    devices=soft_devices,
)


def test_edge_face_pairs_respect_worlds(test, device):
    """Multi-world: the full-surface edge/face candidate pairs never cross worlds.

    Two worlds, each with two rigid shapes and a triangle mesh. The edge/face pair builders emit the
    world-compatible (feature, shape) pairs (same world, or either global -1) -- matching a
    brute-force reference -- and must strictly exclude the cross-world combinations, mirroring the
    particle path's ``_build_soft_particle_rigid_contact_pairs``.
    """

    def _sub():
        # A cloth grid (not a bare triangle) so finalize builds soft-mesh edge adjacency.
        b = newton.ModelBuilder()
        b.add_shape_box(body=-1, xform=wp.transform(wp.vec3(0.0), wp.quat_identity()), hx=0.5, hy=0.5, hz=0.5)
        b.add_shape_sphere(body=-1, xform=wp.transform(wp.vec3(1.0, 0.0, 0.0), wp.quat_identity()), radius=0.25)
        b.add_cloth_grid(
            pos=wp.vec3(0.0, 0.0, 0.0),
            rot=wp.quat_identity(),
            vel=wp.vec3(0.0),
            dim_x=2,
            dim_y=2,
            cell_x=0.2,
            cell_y=0.2,
            mass=0.1,
        )
        return b

    builder = newton.ModelBuilder()
    builder.add_world(_sub())
    builder.add_world(_sub())
    model = builder.finalize(device=device)

    particle_pairs = _build_soft_particle_rigid_contact_pairs(model)
    edge_pairs = _build_soft_edge_rigid_contact_pairs(model)
    face_pairs = _build_soft_face_rigid_contact_pairs(model)
    pw = model.particle_world.numpy()
    sw = model.shape_world.numpy()
    tri = model.tri_indices.numpy()
    owner = np.asarray(model.soft_mesh_adjacency.edge_tri_indices)[:, 0]
    n_shapes = int(model.shape_count)
    n_tris = int(model.tri_count)
    n_edges = int(model.soft_mesh_adjacency.edge_indices.shape[0])

    # The setup must actually span multiple worlds, else there is nothing to isolate.
    test.assertGreaterEqual(len(set(pw.tolist())), 2)

    def _compat(feature_world, s):
        return feature_world == sw[s] or feature_world < 0 or sw[s] < 0

    expected_particle = {(p, s) for p in range(model.particle_count) for s in range(n_shapes) if _compat(pw[p], s)}
    test.assertEqual({tuple(int(v) for v in pair) for pair in particle_pairs.numpy()}, expected_particle)

    face_world = pw[tri[:, 0]]
    expected_face = {(t, s) for t in range(n_tris) for s in range(n_shapes) if _compat(face_world[t], s)}
    face_pairs_np = face_pairs.numpy()
    test.assertEqual({tuple(int(v) for v in p) for p in face_pairs_np}, expected_face)
    test.assertTrue(np.all(face_pairs_np[:-1, 1] <= face_pairs_np[1:, 1]))

    edge_world = pw[tri[owner, 0]]
    expected_edge = {(e, s) for e in range(n_edges) for s in range(n_shapes) if _compat(edge_world[e], s)}
    edge_pairs_np = edge_pairs.numpy()
    test.assertEqual({tuple(int(v) for v in p) for p in edge_pairs_np}, expected_edge)
    test.assertTrue(np.all(edge_pairs_np[:-1, 1] <= edge_pairs_np[1:, 1]))

    # Filtering must drop the cross-world combinations (fewer than the naive full cross product).
    test.assertLess(len(face_pairs), n_tris * n_shapes)
    test.assertLess(len(edge_pairs), n_edges * n_shapes)

    # Candidate lists are shape-major on every device, leaving each shape's work in one
    # contiguous run (locality/branch coherence on CUDA; deterministic order everywhere).
    for pairs in (particle_pairs, edge_pairs, face_pairs):
        shape_ids = pairs.numpy()[:, 1]
        test.assertTrue(np.all(shape_ids[:-1] <= shape_ids[1:]))


add_function_test(
    TestFullSurfaceSoftContact,
    "test_edge_face_pairs_respect_worlds",
    test_edge_face_pairs_respect_worlds,
    devices=soft_devices,
)


for _expert_test in (
    test_expert_narrow_phase_default_voxel_resolution,
    test_expert_narrow_phase_preserves_voxel_resolution,
    test_expert_narrow_phase_rejects_voxel_resolution_length,
    test_expert_narrow_phase_rejects_voxel_resolution_device,
    test_expert_narrow_phase_empty_voxel_resolution,
):
    add_function_test(TestCollisionPipeline, _expert_test.__name__, _expert_test, devices=get_test_devices())


def test_mesh_midphase_many_pairs(test, device):
    """Find mesh contacts when there are more mesh pairs than midphase thread blocks.

    Past one pair per block, the CUDA midphase switches from one tile block per
    query to a launch with several one-warp blocks per tile block. Boxes and
    cube hulls cover both query-bound builders.
    """
    side = 18
    spacing = 0.5
    half = 0.1
    depth = 0.01
    extent = 0.5 * spacing * side + 1.0
    cells = 2 * side
    grid = np.linspace(-extent, extent, cells + 1, dtype=np.float32)
    xs, ys = np.meshgrid(grid, grid, indexing="ij")
    ground_vertices = np.stack((xs.ravel(), ys.ravel(), np.zeros(xs.size, dtype=np.float32)), axis=1)
    ground_indices = []
    for i, j in itertools.product(range(cells), range(cells)):
        v = i * (cells + 1) + j
        ground_indices += [v, v + cells + 1, v + 1, v + 1, v + cells + 1, v + cells + 2]
    cube_vertices = np.array(list(itertools.product((-1.0, 1.0), repeat=3)), dtype=np.float32)
    cube_indices = [
        0,
        2,
        1,
        1,
        2,
        3,
        4,
        5,
        6,
        5,
        7,
        6,
        0,
        1,
        4,
        1,
        5,
        4,
        2,
        6,
        3,
        3,
        6,
        7,
        0,
        4,
        2,
        2,
        4,
        6,
        1,
        3,
        5,
        3,
        7,
        5,
    ]
    cube = newton.Mesh(cube_vertices, np.array(cube_indices, dtype=np.int32), compute_inertia=False)

    builder = newton.ModelBuilder()
    # The ground (group -1) collides with every shape. Distinct positive groups
    # keep the other shapes from pairing with each other, so the pair count
    # stays small enough for the minimum number of midphase tile blocks.
    cfg = builder.ShapeConfig(margin=0.0, gap=1.0e-3, density=0.0, collision_group=-1)
    ground = builder.add_shape_mesh(
        -1, mesh=newton.Mesh(ground_vertices, np.array(ground_indices, dtype=np.int32), compute_inertia=False), cfg=cfg
    )
    shapes = []
    for i, j in itertools.product(range(side), range(side)):
        cfg = builder.ShapeConfig(margin=0.0, gap=1.0e-3, density=0.0, collision_group=len(shapes) + 1)
        position = wp.vec3((i - 0.5 * side) * spacing, (j - 0.5 * side) * spacing, half - depth)
        body = builder.add_body(xform=wp.transform(position, wp.quat_identity()), mass=1.0, inertia=wp.mat33(np.eye(3)))
        if (i + j) % 2:
            shapes.append(builder.add_shape_convex_hull(body, mesh=cube, scale=(half, half, half), cfg=cfg))
        else:
            shapes.append(builder.add_shape_box(body, hx=half, hy=half, hz=half, cfg=cfg))
    model = builder.finalize(device)
    pipeline = newton.CollisionPipeline(model, broad_phase="explicit", rigid_contact_max=64 * len(shapes))
    contacts = pipeline.contacts()
    pipeline.collide(model.state(), contacts)

    narrow_phase = pipeline.narrow_phase
    mesh_pairs = int(narrow_phase.shape_pairs_mesh_count.numpy()[0])
    test.assertEqual(mesh_pairs, len(shapes))
    if device.is_cuda:
        test.assertIsNotNone(narrow_phase._midphase_narrow_kernel)
        test.assertGreater(mesh_pairs, narrow_phase.num_tile_blocks)

    triangle_count = int(narrow_phase.triangle_pairs_count.numpy()[0])
    triangle_pairs = narrow_phase.triangle_pairs.numpy()[:triangle_count]
    test.assertEqual(len(np.unique(triangle_pairs, axis=0)), triangle_count)

    count = int(contacts.rigid_contact_count.numpy()[0])
    shape0 = contacts.rigid_contact_shape0.numpy()[:count]
    shape1 = contacts.rigid_contact_shape1.numpy()[:count]
    points0 = contacts.rigid_contact_point0.numpy()[:count]
    points1 = contacts.rigid_contact_point1.numpy()[:count]
    normals = contacts.rigid_contact_normal.numpy()[:count]
    body_q = model.body_q.numpy()
    shape_body = model.shape_body.numpy()
    deepest = dict.fromkeys(shapes, -np.inf)
    for i in range(count):
        test.assertIn(ground, (shape0[i], shape1[i]))
        shape = shape1[i] if shape0[i] == ground else shape0[i]
        world = []
        for index, point in ((shape0[i], points0[i]), (shape1[i], points1[i])):
            body = shape_body[index]
            pose = wp.transform(*body_q[body]) if body >= 0 else wp.transform_identity()
            world.append(np.asarray(wp.transform_point(pose, wp.vec3(point))))
        # Triangles that clip a box side can report lateral normals; the
        # face contact must still match the resting depth.
        if abs(float(normals[i][2])) < 0.99:
            continue
        # Normals point from shape 0 to shape 1.
        deepest[shape] = max(deepest[shape], -float(np.dot(world[1] - world[0], normals[i])))
    for shape in shapes:
        test.assertAlmostEqual(deepest[shape], depth, delta=1.0e-4, msg=f"shape {shape}")


add_function_test(
    TestCollisionPipeline, "test_mesh_midphase_many_pairs", test_mesh_midphase_many_pairs, devices=get_test_devices()
)


def test_plane_convex_support(test, device):
    """Preserve analytic plane normals and support depths in the fused narrow phase."""
    builder = newton.ModelBuilder()
    rotation_plane = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), 0.4)
    normal = np.asarray(wp.quat_rotate(rotation_plane, wp.vec3(0.0, 0.0, 1.0)))
    expected = []
    for scale, segments, tilt in itertools.product((0.001, 0.1), (32, 128), (0.0, 0.5)):
        mesh = newton.Mesh.create_cylinder(scale, 0.4 * scale, up_axis=newton.Axis.Z, segments=segments)
        # Exercise hulls whose authoring origin is outside their bounds.
        vertices = np.asarray(mesh.vertices) + np.array([0.3, -0.2, 0.7], dtype=np.float32) * scale
        hull = newton.Mesh(vertices, mesh.indices)
        rotation = rotation_plane * wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), tilt)
        shape_scale = (0.75, 1.25, 0.6) if tilt else (1.0, 1.0, 1.0)
        surface_vertices = vertices.astype(np.float64) * shape_scale
        rotated = surface_vertices @ np.asarray(wp.quat_to_matrix(rotation)).reshape(3, 3).T
        triangles = surface_vertices[np.asarray(mesh.indices).reshape(-1, 3)]
        face_normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        face_normals /= np.linalg.norm(face_normals, axis=1)[:, None]
        inward = np.sum(face_normals * (surface_vertices.mean(axis=0) - triangles[:, 0]), axis=1) > 0
        face_normals[inward] *= -1
        support_height = -float(np.min(rotated @ normal))
        margin = 0.0005 * scale
        cfg = builder.ShapeConfig(gap=0.002 * scale, margin=margin)
        for clearance, plane_first in itertools.product((-0.001 * scale, 0.001 * scale, 0.02 * scale), (True, False)):
            builder.begin_world()
            if plane_first:
                builder.add_shape_plane(
                    xform=wp.transform(wp.vec3(0.0), rotation_plane), width=0.0, length=0.0, cfg=cfg
                )
            body = builder.add_body(
                xform=wp.transform(wp.vec3(*(normal * (support_height + clearance))), rotation),
                mass=1.0,
                inertia=wp.mat33(np.eye(3)),
                lock_inertia=True,
            )
            builder.add_shape_convex_hull(body, mesh=hull, scale=shape_scale, cfg=cfg)
            if not plane_first:
                builder.add_shape_plane(
                    xform=wp.transform(wp.vec3(0.0), rotation_plane), width=0.0, length=0.0, cfg=cfg
                )
            builder.end_world()
            expected.append((scale, clearance - 2 * margin, clearance < 0.005 * scale, triangles[:, 0], face_normals))
    model = builder.finalize(device=device)
    test.assertGreater(model._convex_support_lut.shape[0], 1)
    state = model.state()
    for deterministic in (wp.DeterministicMode.NOT_GUARANTEED, wp.DeterministicMode.RUN_TO_RUN):
        pipeline = newton.CollisionPipeline(model, deterministic=deterministic)
        pipeline.narrow_phase.split_gjk_mpr = False
        contacts = pipeline.contacts()
        pipeline.collide(state, contacts)
        if wp.get_device(device).is_cuda:
            with wp.ScopedCapture(device=device) as capture:
                pipeline.collide(state, contacts)
            wp.capture_launch(capture.graph)
        distance = wp.empty(contacts.rigid_contact_max, dtype=float, device=device)
        newton.eval_rigid_contact_kinematics(model, state, contacts, out_distance=distance)
        count = int(contacts.rigid_contact_count.numpy()[0])
        shapes = contacts.rigid_contact_shape1.numpy()[:count]
        plane_shapes = contacts.rigid_contact_shape0.numpy()[:count]
        shape_types = model.shape_type.numpy()
        # Narrow-phase routing orders by type, regardless of shape creation order.
        np.testing.assert_array_equal(shape_types[plane_shapes], GeoType.PLANE)
        np.testing.assert_array_equal(shape_types[shapes], GeoType.CONVEX_MESH)
        normals = contacts.rigid_contact_normal.numpy()[:count]
        points_plane = contacts.rigid_contact_point0.numpy()[:count]
        points_hull = contacts.rigid_contact_point1.numpy()[:count]
        distances = distance.numpy()[:count]
        worlds = model.shape_world.numpy()[shapes]
        np.testing.assert_allclose(normals, np.broadcast_to(normal, normals.shape), atol=2.0e-6, rtol=0.0)
        for world, (scale, separation, admitted, face_points, face_normals) in enumerate(expected):
            values = distances[worlds == world]
            with test.subTest(world=world, deterministic=deterministic):
                test.assertEqual(len(values) > 0, admitted)
                if admitted:
                    test.assertAlmostEqual(float(values.min()), separation, delta=2.0e-5 * scale)
                    np.testing.assert_allclose(points_plane[worlds == world] @ normal, 0.0, atol=2.0e-5 * scale)
                    signed_faces = np.sum((points_hull[worlds == world, None] - face_points) * face_normals, axis=-1)
                    np.testing.assert_allclose(signed_faces.max(axis=1), 0.0, atol=2.0e-5 * scale)


add_function_test(
    TestCollisionPipeline,
    "test_plane_convex_support",
    test_plane_convex_support,
    devices=get_test_devices(),
)


def test_small_hull_broad_phase_bounds(test, device):
    """Cull separated tetrahedra using padded world vertices, including reflected and off-origin hulls."""
    vertices = np.array([[-0.5, -0.5, -0.5], [0.5, 0.5, -0.5], [0.5, -0.5, 0.5], [-0.5, 0.5, 0.5]], dtype=np.float32)
    vertices += np.array([0.3, -0.2, 0.7], dtype=np.float32)
    offset = np.array([1000.0, -2000.0, 3000.0], dtype=np.float32)
    meshes = [
        newton.Mesh(v, [0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3], compute_inertia=False)
        for v in (vertices, vertices + offset)
    ]
    expected_vertices = []
    builder = newton.ModelBuilder()
    cfg = builder.ShapeConfig(margin=0.003, gap=0.007)
    rotation = wp.quat_from_axis_angle(wp.normalize(wp.vec3(1.0, 2.0, 3.0)), 0.63)
    local = wp.transform(wp.vec3(0.1, -0.03, 0.05), wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), 0.2))
    # 128 routed hulls activate the CUDA specialization; two additional worlds
    # cover static transforms, which do not produce static-static candidate pairs.
    for world in range(66):
        builder.begin_world()
        scale = (-1.0, 0.7, 1.2) if world % 2 else (1.0, 0.7, 1.2)
        mesh = meshes[int(world >= 32)]
        shift = (
            wp.quat_rotate(rotation * wp.transform_get_rotation(local), wp.vec3(*(offset * scale)))
            if world >= 32
            else wp.vec3(0.0)
        )
        position = wp.vec3(10.0, -2.0, 3.0) - shift
        xform = wp.transform_multiply(wp.transform(position, rotation), local)
        points = np.array([wp.transform_point(xform, wp.vec3(*(v * scale))) for v in mesh.vertices])
        spacing = float(np.ptp(points[:, 0])) + 2.0 * (cfg.margin + cfg.gap) + 0.08
        for side in range(2):
            pose = wp.transform(position + wp.vec3(side * spacing, 0.0, 0.0), rotation)
            if world < 64:
                body = builder.add_body(xform=pose, mass=1.0, inertia=wp.mat33(np.eye(3)), lock_inertia=True)
                builder.add_shape_convex_hull(body, mesh=mesh, scale=scale, xform=local, cfg=cfg)
            else:
                builder.add_shape_convex_hull(
                    -1, mesh=mesh, scale=scale, xform=wp.transform_multiply(pose, local), cfg=cfg
                )
            expected_vertices.append(np.asarray(mesh.vertices, dtype=np.float64))
        builder.end_world()
    # Retain excluded parent geometry to exercise prefix-view classification.
    prefix_body_count = builder.body_count
    prefix_shape_count = builder.shape_count
    builder.begin_world()
    body = builder.add_body()
    builder.add_shape_sphere(body, radius=0.1)
    builder.end_world()
    parent = builder.finalize(device=device)
    model = ModelView(parent, "prefix")
    model.body_count = prefix_body_count
    model.shape_count = prefix_shape_count
    # Only listed shapes get bounds, so list the static pairs too; the broad phase filters them.
    model.shape_contact_pairs = wp.array(
        [[2 * world, 2 * world + 1] for world in range(66)], dtype=wp.vec2i, device=device
    )
    test.assertGreater(len(model.shape_source), model.shape_count)
    state = model.state()
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    pipeline.collide(state, contacts)
    test.assertEqual(int(pipeline.broad_phase_pair_count.numpy()[0]), 0)

    def check_bounds():
        poses = state.body_q.numpy()
        transforms, bodies = model.shape_transform.numpy(), model.shape_body.numpy()
        scales = model.shape_scale.numpy()
        lower, upper = pipeline.narrow_phase.shape_aabb_lower.numpy(), pipeline.narrow_phase.shape_aabb_upper.numpy()
        for shape, body in enumerate(bodies):
            transform = wp.transform(*transforms[shape])
            if body >= 0:
                transform = wp.transform_multiply(wp.transform(*poses[body]), transform)
            rotation_matrix = np.asarray(wp.quat_to_matrix(wp.transform_get_rotation(transform))).reshape(3, 3)
            scaled_vertices = expected_vertices[shape] * scales[shape]
            points = scaled_vertices @ rotation_matrix.astype(np.float64).T
            points += np.asarray(wp.transform_get_translation(transform))
            expected_lower = points.min(axis=0) - cfg.margin - cfg.gap
            expected_upper = points.max(axis=0) + cfg.margin + cfg.gap
            np.testing.assert_array_less(lower[shape], expected_lower)
            np.testing.assert_array_less(expected_upper, upper[shape])
            # Roundoff scales with the transformed input coordinates, including
            # cases whose large authoring offset cancels the body translation.
            magnitude = max(
                1.0, np.max(np.abs(scaled_vertices)), np.max(np.abs(wp.transform_get_translation(transform)))
            )
            np.testing.assert_allclose(lower[shape], expected_lower, atol=1e-5 * magnitude, rtol=0)
            np.testing.assert_allclose(upper[shape], expected_upper, atol=1e-5 * magnitude, rtol=0)

    check_bounds()
    poses = state.body_q.numpy()
    poses[1, :3] = poses[0, :3] + np.array([0.05, 0.0, 0.0])
    state.body_q.assign(poses)
    pipeline.collide(state, contacts)
    count = int(contacts.rigid_contact_count.numpy()[0])
    test.assertGreater(count, 0)
    np.testing.assert_array_equal(contacts.rigid_contact_shape0.numpy()[:count], 0)
    np.testing.assert_array_equal(contacts.rigid_contact_shape1.numpy()[:count], 1)
    for pose in poses:
        pose[3:] = np.asarray(wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 0.3) * wp.quat(*pose[3:]))
    with wp.ScopedCapture(device=device) as capture:
        pipeline.collide(state, contacts)
    state.body_q.assign(poses)
    wp.capture_launch(capture.graph)
    check_bounds()


add_function_test(
    TestCollisionPipeline,
    "test_small_hull_broad_phase_bounds",
    test_small_hull_broad_phase_bounds,
    devices=get_cuda_test_devices(),
)


def test_tetrahedron_local_bounds_routing(test, device):
    """Reject distant tetrahedra while retaining overlap and near-gap queries across graph replays."""
    vertices = np.array([[-0.5, -0.5, -0.5], [0.5, 0.5, -0.5], [0.5, -0.5, 0.5], [-0.5, 0.5, 0.5]])
    # Finalization deduplicates face-local authoring vertices for collision.
    indices = [0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3]
    mesh = newton.Mesh(vertices[indices], list(range(12)), compute_inertia=False)
    rotation = wp.quat_from_axis_angle(wp.normalize(wp.vec3(1.0, 2.0, 3.0)), 0.63)
    offsets = (
        wp.vec3(0.96, 0.96, 0.0),
        wp.vec3(0.96, 0.0, 0.0),
        wp.quat_rotate(rotation, wp.vec3(1.005, 0.0, 0.0)),
        wp.quat_rotate(rotation, wp.vec3(1.1, 0.0, 0.0)),
    )
    builder = newton.ModelBuilder()
    cfg = builder.ShapeConfig(margin=0.0, gap=0.01)
    # The minimum 128 routed hulls activate the specialization.
    for world in range(64):
        builder.begin_world()
        for side in range(2):
            position = wp.vec3(0.0, 0.0, 2.0) + (offsets[world % 4] if side else wp.vec3(0.0))
            body = builder.add_body(
                xform=wp.transform(position, rotation), mass=1.0, inertia=wp.mat33(np.eye(3)), lock_inertia=True
            )
            builder.add_shape_convex_hull(body, mesh=mesh, cfg=cfg)
        builder.end_world()
    model = builder.finalize(device=device)
    state = model.state()
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    pipeline.collide(state, contacts)
    test.assertEqual(int(pipeline.broad_phase_pair_count.numpy()[0]), 64)
    test.assertEqual(int(pipeline.narrow_phase.gjk_candidate_pairs_count.numpy()[0]), 32)
    count = int(contacts.rigid_contact_count.numpy()[0])
    worlds = set((contacts.rigid_contact_shape0.numpy()[:count] // 2).tolist())
    test.assertEqual(worlds, {world for world in range(64) if world % 4 in (1, 2)})

    with wp.ScopedCapture(device=device) as capture:
        pipeline.collide(state, contacts)
    poses = state.body_q.numpy()
    poses[1::2, :3] = poses[::2, :3] + np.array([0.96, 0.0, 0.0])
    state.body_q.assign(poses)
    wp.capture_launch(capture.graph)
    test.assertEqual(int(pipeline.narrow_phase.gjk_candidate_pairs_count.numpy()[0]), 64)
    count = int(contacts.rigid_contact_count.numpy()[0])
    test.assertEqual(set((contacts.rigid_contact_shape0.numpy()[:count] // 2).tolist()), set(range(64)))

    # Keep the original routing for mixed convex geometry, including NumPy
    # boolean classification results at the Python/Warp specialization boundary.
    builder.begin_world()
    cube = newton.Mesh.create_box(0.5, 0.5, 0.5, duplicate_vertices=False, compute_inertia=False)
    for x in (0.0, 0.8):
        body = builder.add_body(
            xform=wp.transform(wp.vec3(x, 0.0, 2.0)), mass=1.0, inertia=wp.mat33(np.eye(3)), lock_inertia=True
        )
        builder.add_shape_convex_hull(body, mesh=cube, cfg=cfg)
    builder.end_world()
    mixed = builder.finalize(device=device)
    mixed_pipeline = newton.CollisionPipeline(mixed)
    mixed_contacts = mixed_pipeline.contacts()
    mixed_pipeline.collide(mixed.state(), mixed_contacts)
    test.assertEqual(int(mixed_pipeline.broad_phase_pair_count.numpy()[0]), 65)
    test.assertEqual(int(mixed_pipeline.narrow_phase.gjk_candidate_pairs_count.numpy()[0]), 65)


add_function_test(
    TestCollisionPipeline,
    "test_tetrahedron_local_bounds_routing",
    test_tetrahedron_local_bounds_routing,
    devices=get_cuda_test_devices(),
)


if __name__ == "__main__":
    unittest.main(verbosity=2, failfast=False)
