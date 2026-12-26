# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Compare SAP and implicit-tree collision timings on a single world of boxes.

Run with `uv run python -m scripts.benchmark_implicit_tree --shape-count 17000`.
The scene touches neighboring boxes in each horizontal layer. Both pipelines
use the same pair and contact capacities. Timings include host dispatch and
GPU execution, exclude setup, and use fixed poses to make runs comparable.
Pass ``--grounded-shuffle`` to add a ground plane and insert boxes in a
reproducibly shuffled order.
"""

import argparse
import math
import random
import time
from collections.abc import Callable

import warp as wp

import newton


def measure(step: Callable[[], None], device: wp.Device, iterations: int) -> float:
    """Time warmed-up steps in milliseconds per update."""
    for _ in range(3):
        step()
    wp.synchronize_device(device)
    start = time.perf_counter()
    for _ in range(iterations):
        step()
    wp.synchronize_device(device)
    return (time.perf_counter() - start) * 1000.0 / iterations


def measure_pipeline(
    model: newton.Model, state: newton.State, mode: str, pair_capacity: int, contact_capacity: int, iterations: int
) -> tuple[float, float, int, int]:
    """Measure both update paths with one pipeline and inspect its output counts."""
    pipeline = newton.CollisionPipeline(
        model, broad_phase=mode, shape_pairs_max=pair_capacity, rigid_contact_max=contact_capacity
    )
    contacts = pipeline.contacts()
    world_args = (model.shape_world,) if mode == "sap" else ()

    def collide() -> None:
        pipeline.collide(state, contacts)

    def broad_phase() -> None:
        # Use the expanded AABBs written by collide(), identical for both modes.
        pipeline.broad_phase.launch(
            pipeline.narrow_phase.shape_aabb_lower,
            pipeline.narrow_phase.shape_aabb_upper,
            None,
            model.shape_collision_group,
            *world_args,
            model.shape_count,
            pipeline.broad_phase_shape_pairs,
            pipeline.broad_phase_pair_count,
            shape_body=model.shape_body,
            body_flags=model.body_flags,
        )

    pipeline_ms = measure(collide, model.device, iterations)
    pair_count = int(pipeline.broad_phase_pair_count.numpy()[0])
    contact_count = int(contacts.rigid_contact_count.numpy()[0])
    if pair_count >= pair_capacity or contact_count >= contact_capacity:
        raise RuntimeError(f"Benchmark may have hit a capacity: {pair_count} pairs, {contact_count} contacts")
    broad_ms = measure(broad_phase, model.device, iterations)
    return broad_ms, pipeline_ms, pair_count, contact_count


def benchmark(shape_count: int, iterations: int, device: wp.Device, *, grounded_shuffle: bool = False) -> None:
    """Measure standalone broad phase and full pipeline on the same model."""
    builder = newton.ModelBuilder()
    builder.rigid_gap = 0.0
    side = math.ceil(math.sqrt(shape_count / 8))
    box_indices = list(range(shape_count))
    if grounded_shuffle:
        builder.add_ground_plane()
        box_indices = random.Random(42).sample(box_indices, shape_count)
    for i in box_indices:
        position = (0.49 * (i % side), 0.49 * (i // side % side), 0.60 * (i // (side * side)))
        body = builder.add_link(xform=wp.transform(position, wp.quat_identity()))
        builder.add_shape_box(body, hx=0.25, hy=0.25, hz=0.25)
    model = builder.finalize(device=device)
    state = model.state()
    # Each box can overlap eight neighbors in its layer and the ground plane.
    target_pairs = (5 if grounded_shuffle else 4) * shape_count
    target_contacts = 4 * target_pairs
    print(f"{device.name}, Warp {wp.__version__}, {shape_count:,} boxes")
    print(
        f"Pair capacity: {target_pairs:,} ({8 * target_pairs / 2**20:.2f} MiB); contact capacity: {target_contacts:,}"
    )
    reference_counts = None
    for mode in ("sap", "tree"):
        broad_ms, pipeline_ms, pair_count, contact_count = measure_pipeline(
            model, state, mode, target_pairs, target_contacts, iterations
        )
        if reference_counts is None:
            reference_counts = (pair_count, contact_count)
        elif (pair_count, contact_count) != reference_counts:
            raise RuntimeError("The broad phases produced different pair or contact counts")
        print(f"{mode}: {broad_ms:.3f} ms broad phase, {pipeline_ms:.3f} ms collide, {pair_count:,} pairs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape-count", type=int, default=17_000)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--grounded-shuffle", action="store_true")
    args = parser.parse_args()
    if args.shape_count < 2 or args.iterations < 1:
        parser.error("Use at least two shapes and one iteration")
    benchmark(args.shape_count, args.iterations, wp.get_device(args.device), grounded_shuffle=args.grounded_shuffle)
