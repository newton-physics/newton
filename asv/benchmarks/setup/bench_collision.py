# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import gc

import warp as wp

import newton


class CollisionPipelineSetup:
    """Measure collision setup for replicated rigid worlds."""

    params = ([1, 1024, 4096], ["sap", "nxn", "explicit"])
    param_names = ["world_count", "broad_phase"]
    number = 1
    repeat = 3

    def setup(self, world_count, broad_phase):
        world = newton.ModelBuilder()
        for i in range(16):
            body = world.add_body(xform=wp.transform((i * 0.4, 0.0, 0.5), wp.quat_identity()))
            if i % 2:
                world.add_shape_cylinder(body, radius=0.15, half_height=0.3)
            else:
                world.add_shape_box(body, hx=0.15, hy=0.15, hz=0.3)
        builder = newton.ModelBuilder()
        builder.add_ground_plane()
        builder.replicate(world, world_count)
        self.model = builder.finalize()
        # Warm up without keeping the pipeline, so the timed call does not release it.
        newton.CollisionPipeline(self.model, broad_phase=broad_phase)
        gc.collect()
        wp.synchronize_device(self.model.device)

    def time_construct(self, world_count, broad_phase):
        self.pipeline = newton.CollisionPipeline(self.model, broad_phase=broad_phase)
        wp.synchronize_device(self.model.device)

    def teardown(self, world_count, broad_phase):
        # ASV keeps the instance across samples; release the timed pipeline outside the next one.
        del self.pipeline


class TriMeshFilterSetup:
    """Measure TriMeshCollisionDetector construction with topological n-ring filtering."""

    params = ([1, 8, 64], [2, 3])
    param_names = ["world_count", "threshold"]
    number = 1
    repeat = 3

    def setup(self, world_count, threshold):
        from newton._src.geometry.tri_mesh_collision import TriMeshCollisionDetector  # noqa: PLC0415

        self._detector_cls = TriMeshCollisionDetector
        world = newton.ModelBuilder()
        world.add_cloth_grid(
            pos=wp.vec3(0.0, 0.0, 0.5),
            rot=wp.quat_identity(),
            vel=wp.vec3(0.0),
            dim_x=20,
            dim_y=20,
            cell_x=0.05,
            cell_y=0.05,
            mass=0.01,
        )
        builder = newton.ModelBuilder()
        builder.replicate(world, world_count)
        self.model = builder.finalize()
        # Warm up adjacency and kernels without retaining the detector.
        self._detector_cls(self.model, topological_contact_filter_threshold=threshold)
        gc.collect()
        wp.synchronize_device(self.model.device)

    def time_construct(self, world_count, threshold):
        self.detector = self._detector_cls(self.model, topological_contact_filter_threshold=threshold)
        wp.synchronize_device(self.model.device)

    def teardown(self, world_count, threshold):
        del self.detector
