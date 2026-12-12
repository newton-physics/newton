# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Benchmark automatic body-pair reduction on dense, compound plate contacts."""

import warp as wp
from asv_runner.benchmarks.mark import SkipNotImplemented

import newton


def _compound_plate_stack(world_count: int, tilt: float) -> newton.Model:
    """Build identically tiled worlds with a known small plate overlap."""
    template = newton.ModelBuilder()
    cfg = template.default_shape_cfg.copy()
    cfg.gap = 0.001
    half_tile = 0.02
    half_thickness = 0.01
    grid = 8
    offset = (grid - 1) * half_tile

    for layer in range(4):
        angle = tilt if layer % 2 else 0.0
        quat = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), angle)
        height = half_thickness * (2 * layer + 1) - 0.0001 * layer
        body = template.add_body(xform=wp.transform((0.0, 0.0, height), quat), mass=1.0)
        for i in range(grid):
            for j in range(grid):
                template.add_shape_box(
                    body,
                    xform=wp.transform(
                        (2 * half_tile * i - offset, 2 * half_tile * j - offset, 0.0), wp.quat_identity()
                    ),
                    hx=half_tile,
                    hy=half_tile,
                    hz=half_thickness,
                    cfg=cfg,
                )

    builder = newton.ModelBuilder()
    builder.replicate(template, world_count, spacing=(2.0, 2.0, 0.0))
    builder.add_ground_plane(cfg=cfg)
    return builder.finalize()


class CompoundBodyPairReduction:
    """Measure setup, collision, and forward solve from the same warmed input state."""

    params = (["cpu", "cuda:0"], ["flush", "tilted"], ["unreduced", "automatic"])
    param_names = ["device_name", "geometry", "reduction"]
    number = 1
    repeat = 7

    def _new_pipeline(self):
        config = newton.CollisionPipeline.BodyPairReductionConfig() if self.automatic else None
        pipeline = newton.CollisionPipeline(
            self.model,
            broad_phase="sap",
            deterministic=wp.DeterministicMode.RUN_TO_RUN,
            body_pair_reduction=config,
            rigid_contact_max=8192 * self.world_count,
        )
        return pipeline, pipeline.contacts()

    def setup(self, device_name, geometry, reduction):
        if device_name == "cuda:0" and wp.get_cuda_device_count() == 0:
            raise SkipNotImplemented
        self.automatic = reduction == "automatic"
        self.world_count = 1 if device_name == "cpu" else 16
        self.measured_pipeline = None
        with wp.ScopedDevice(device_name):
            self.model = _compound_plate_stack(self.world_count, 0.002 if geometry == "tilted" else 0.0)
            self.state = self.model.state()
            self.next_state = self.model.state()
            self.control = self.model.control()
            self.pipeline, self.contacts = self._new_pipeline()
            self.solver = newton.solvers.SolverSemiImplicit(self.model)

        # Keep first-use compilation and pipeline initialization outside the
        # samples. The input pose stays fixed so every sample has the same rows.
        for _ in range(5):
            self._step()
        wp.synchronize_device(self.model.device)
        self.kept_rows = int(self.contacts.rigid_contact_count.numpy()[0])
        if not 0 < self.kept_rows < self.contacts.rigid_contact_max:
            raise RuntimeError("Compound contact workload is empty or overflowed")
        self.raw_rows = self.kept_rows
        self.table_capacity = self.table_peak_entries = 0
        self.coverage_fallback_rows_per_pass = 0.0
        if self.automatic:
            stats = self.pipeline.body_pair_reduction_stats()
            self.raw_rows = stats["max_contacts_in"]
            self.table_capacity = stats["hashtable_capacity"]
            self.table_peak_entries = stats["max_hashtable_entries"]
            if (
                not stats["total_frames"]
                or self.kept_rows >= self.raw_rows
                or stats["fallback_frames"]
                or stats["input_overflow_frames"]
            ):
                raise RuntimeError("Compound contact workload did not exercise automatic reduction")
            self.coverage_fallback_rows_per_pass = stats["coverage_fallback_contacts"] / stats["total_frames"]

    def _step(self):
        self.state.clear_forces()
        self.pipeline.collide(self.state, self.contacts)
        self.solver.step(self.state, self.next_state, self.control, self.contacts, 0.001)

    def time_pipeline_setup(self, device_name, geometry, reduction):
        self.measured_pipeline = self._new_pipeline()
        wp.synchronize_device(self.model.device)

    def time_collision(self, device_name, geometry, reduction):
        self.pipeline.collide(self.state, self.contacts)
        wp.synchronize_device(self.model.device)

    def time_full_step(self, device_name, geometry, reduction):
        self._step()
        wp.synchronize_device(self.model.device)

    def track_input_contact_rows(self, device_name, geometry, reduction):
        return self.raw_rows

    def track_solver_contact_rows(self, device_name, geometry, reduction):
        return self.kept_rows

    def track_group_table_capacity(self, device_name, geometry, reduction):
        return self.table_capacity

    def track_peak_group_table_entries(self, device_name, geometry, reduction):
        return self.table_peak_entries

    def track_coverage_fallback_rows_per_pass(self, device_name, geometry, reduction):
        return self.coverage_fallback_rows_per_pass

    def teardown(self, device_name, geometry, reduction):
        self.measured_pipeline = None
