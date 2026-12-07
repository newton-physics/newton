# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Contact fidelity of resting soft-body stacks with ``SolverVBD`` self-contact.

Free cloth sheets or tetrahedral pads settle on a ground plane and then rest. The exact
rest state does not move and the ground carries the weight of the stack, so every
tracked value has the ideal value zero, except the layer gap, which is positive while
no layer passes through its neighbor.
"""

import itertools
from dataclasses import dataclass

import numpy as np
import warp as wp
from asv_runner.benchmarks.mark import skip_benchmark_if

wp.config.log_level = wp.LOG_WARNING

import newton
from newton.solvers import SolverVBD

FRAME_DT = 1.0 / 30.0
SUBSTEPS = 16
NUM_FRAMES = 150
"""Simulated frames: the stacks land in the first second and rest for the remaining four."""
REST_FRAMES = 45
"""Frames at the end of the run that the rest metrics average over."""

SELF_CONTACT_MARGIN = 0.008
PARTICLE_RADIUS = 0.004
SOFT_CONTACT_KE = 30000.0
SOFT_CONTACT_KD = 0.1
SOFT_CONTACT_MU = 0.5

SCENES = ("cloth_stack_5", "pad_stack_2")
ITERATIONS = (10, 20, 40)


@dataclass(frozen=True)
class ContactFidelityMetrics:
    """Rest-state contact fidelity of one stack configuration."""

    lateral_drift_mm: float
    rest_jitter_um: float
    rest_speed_mm_s: float
    ground_reaction_error_pct: float
    min_layer_gap_mm: float


def build_stack(scene: str) -> tuple[newton.ModelBuilder, list[tuple[int, int]]]:
    """Build one stack scene.

    Args:
        scene: ``"cloth_stack_<n>"`` for ``n`` free cloth sheets or ``"pad_stack_<n>"``
            for ``n`` free tetrahedral pads, each over a ground plane.

    Returns:
        The model builder and the particle index range ``(begin, end)`` of each layer,
        from the lowest layer to the highest.
    """
    kind, _stack, count = scene.rsplit("_", 2)
    builder = newton.ModelBuilder(gravity=wp.vec3(0.0, 0.0, -9.81))
    layers = []
    for layer in range(int(count)):
        begin = builder.particle_count
        if kind == "cloth":
            # Successive sheets have an 8 mm horizontal offset and start 16 mm apart.
            builder.add_cloth_grid(
                pos=wp.vec3(-0.45 + 0.008 * layer, -0.45, 0.025 + 0.016 * layer),
                rot=wp.quat_identity(),
                vel=wp.vec3(0.0),
                dim_x=12,
                dim_y=12,
                cell_x=0.075,
                cell_y=0.075,
                mass=0.002,
                tri_ke=2000.0,
                tri_ka=2000.0,
                tri_kd=0.05,
                edge_ke=0.02,
                edge_kd=0.00005,
                particle_radius=PARTICLE_RADIUS,
            )
        elif kind == "pad":
            # Pads are 0.6 m x 0.45 m x 0.12 m and start 16 mm apart.
            builder.add_soft_grid(
                pos=wp.vec3(-0.3, -0.225, 0.01 + 0.136 * layer),
                rot=wp.quat_identity(),
                vel=wp.vec3(0.0),
                dim_x=6,
                dim_y=5,
                dim_z=2,
                cell_x=0.1,
                cell_y=0.09,
                cell_z=0.06,
                density=180.0,
                k_mu=20000.0,
                k_lambda=40000.0,
                k_damp=0.02,
                particle_radius=PARTICLE_RADIUS,
            )
        else:
            raise ValueError(f"Unknown stack scene {scene!r}")
        layers.append((begin, builder.particle_count))
    builder.add_ground_plane()
    builder.color(include_bending=True)
    return builder, layers


def ground_reaction_error(
    particle_z: np.ndarray, contact_radius: np.ndarray, contact_ke: float, weight: float
) -> float:
    """Return the relative error of the ground penalty force against the stack weight.

    The ground contact is a linear penalty: a particle at height ``z`` below its contact
    radius receives the force ``contact_ke * (contact_radius - z)``. At rest the sum of
    these forces equals the weight of all particles.

    Args:
        particle_z: Particle heights above the ground plane [m].
        contact_radius: Particle contact radius plus the ground shape margin [m].
        contact_ke: Stiffness of the particle-ground penalty [N/m].
        weight: Weight of all particles [N].

    Returns:
        ``|reaction - weight| / weight``.
    """
    reaction = contact_ke * float(np.maximum(contact_radius - particle_z, 0.0).sum())
    return abs(reaction - weight) / weight


def compute_contact_fidelity(
    positions: np.ndarray,
    velocities: np.ndarray,
    initial_positions: np.ndarray,
    layers: list[tuple[int, int]],
    contact_radius: np.ndarray,
    contact_ke: float,
    weight: float,
) -> ContactFidelityMetrics:
    """Compute the rest-state metrics of a stack.

    Args:
        positions: Particle positions of the rest frames, shape ``(frames, particles, 3)`` [m].
        velocities: Particle velocities of the rest frames, shape ``(frames, particles, 3)`` [m/s].
        initial_positions: Particle positions at the start of the run [m].
        layers: Particle index range of each layer, lowest first.
        contact_radius: Particle contact radius plus the ground shape margin [m].
        contact_ke: Stiffness of the particle-ground penalty [N/m].
        weight: Weight of all particles [N].

    Returns:
        The contact fidelity metrics.
    """
    if not (np.isfinite(positions).all() and np.isfinite(velocities).all()):
        raise RuntimeError("The stack simulation produced a non-finite state")
    final = positions[-1]
    drift = max(
        np.linalg.norm(final[begin:end, :2].mean(axis=0) - initial_positions[begin:end, :2].mean(axis=0))
        for begin, end in layers
    )
    # Distance of each vertex from the midpoint of its positions one frame earlier and later:
    # zero for a steady motion, so it isolates frame-to-frame jitter from slow drift.
    midpoint_offset = positions[1:-1] - 0.5 * (positions[:-2] + positions[2:])
    jitter = np.sqrt(np.mean(np.sum(midpoint_offset * midpoint_offset, axis=-1)))
    speed = np.sqrt(np.mean(np.sum(velocities * velocities, axis=-1)))
    reaction_error = np.mean(
        [ground_reaction_error(frame[:, 2], contact_radius, contact_ke, weight) for frame in positions]
    )
    if len(layers) > 1:
        layer_gap = min(
            final[upper[0] : upper[1], 2].min() - final[lower[0] : lower[1], 2].max()
            for lower, upper in itertools.pairwise(layers)
        )
    else:
        layer_gap = float("nan")
    return ContactFidelityMetrics(
        lateral_drift_mm=1.0e3 * float(drift),
        rest_jitter_um=1.0e6 * float(jitter),
        rest_speed_mm_s=1.0e3 * float(speed),
        ground_reaction_error_pct=1.0e2 * float(reaction_error),
        min_layer_gap_mm=1.0e3 * float(layer_gap),
    )


def run_stack(
    scene: str, hessian_scaling: bool, iterations: int, num_frames: int = NUM_FRAMES, device=None
) -> ContactFidelityMetrics:
    """Simulate one stack and return its contact fidelity metrics."""
    builder, layers = build_stack(scene)
    initial_positions = np.asarray(builder.particle_q, dtype=np.float32).copy()
    model = builder.finalize(device=device)
    model.soft_contact_ke = SOFT_CONTACT_KE
    model.soft_contact_kd = SOFT_CONTACT_KD
    model.soft_contact_mu = SOFT_CONTACT_MU
    solver = SolverVBD(
        model,
        iterations=iterations,
        particle_enable_self_contact=True,
        particle_self_contact_hessian_scaling=hessian_scaling,
        particle_self_contact_margin=SELF_CONTACT_MARGIN,
        particle_self_contact_gap=SELF_CONTACT_MARGIN,
        particle_vertex_contact_buffer_size=64,
        particle_edge_contact_buffer_size=128,
    )
    pipeline = newton.CollisionPipeline(model, soft_contact_gap=SELF_CONTACT_MARGIN)
    contacts = pipeline.contacts()
    states = [model.state(), model.state()]
    control = model.control()
    sim_dt = FRAME_DT / SUBSTEPS

    def simulate_frame():
        # An even substep count returns the result to states[0], which CUDA graph replay needs.
        for _ in range(SUBSTEPS):
            states[0].clear_forces()
            pipeline.collide(states[0], contacts)
            solver.step(states[0], states[1], control, contacts, sim_dt)
            states[0], states[1] = states[1], states[0]

    graph = None
    first_frame = 0
    if model.device.is_cuda:
        with wp.ScopedCapture(device=model.device) as capture:
            simulate_frame()
        graph = capture.graph
        first_frame = 1

    positions = []
    velocities = []
    for frame in range(first_frame, num_frames):
        if graph is None:
            simulate_frame()
        else:
            wp.capture_launch(graph)
        if frame >= num_frames - REST_FRAMES:
            positions.append(states[0].particle_q.numpy().copy())
            velocities.append(states[0].particle_qd.numpy().copy())

    # Particle-ground material: the mean of the particle side and the ground shape, as SolverVBD mixes it.
    ground = model.shape_count - 1
    contact_ke = 0.5 * (model.soft_contact_ke + float(model.shape_material_ke.numpy()[ground]))
    contact_radius = model.particle_radius.numpy() + float(model.shape_margin.numpy()[ground])
    weight = float(model.particle_mass.numpy().sum()) * 9.81
    return compute_contact_fidelity(
        np.stack(positions), np.stack(velocities), initial_positions, layers, contact_radius, contact_ke, weight
    )


class SoftContactFidelity:
    """Rest-state contact fidelity of soft stacks, with and without self-contact Hessian scaling.

    The parameters sweep the iteration count, so the tracked values also show how the
    fidelity of each solver setting responds to a larger iteration budget.
    """

    params = (SCENES, (False, True), ITERATIONS)
    param_names = ["scene", "hessian_scaling", "iterations"]

    def setup_cache(self):
        if wp.get_cuda_device_count() == 0:
            return None
        return {
            (scene, hessian_scaling, iterations): run_stack(scene, hessian_scaling, iterations)
            for scene in SCENES
            for hessian_scaling in (False, True)
            for iterations in ITERATIONS
        }

    setup_cache.timeout = 1800

    @skip_benchmark_if(wp.get_cuda_device_count() == 0)
    def track_lateral_drift(self, metrics, scene, hessian_scaling, iterations):
        return metrics[scene, hessian_scaling, iterations].lateral_drift_mm

    track_lateral_drift.unit = "mm"

    @skip_benchmark_if(wp.get_cuda_device_count() == 0)
    def track_rest_jitter(self, metrics, scene, hessian_scaling, iterations):
        return metrics[scene, hessian_scaling, iterations].rest_jitter_um

    track_rest_jitter.unit = "um"

    @skip_benchmark_if(wp.get_cuda_device_count() == 0)
    def track_rest_speed(self, metrics, scene, hessian_scaling, iterations):
        return metrics[scene, hessian_scaling, iterations].rest_speed_mm_s

    track_rest_speed.unit = "mm/s"

    @skip_benchmark_if(wp.get_cuda_device_count() == 0)
    def track_ground_reaction_error(self, metrics, scene, hessian_scaling, iterations):
        return metrics[scene, hessian_scaling, iterations].ground_reaction_error_pct

    track_ground_reaction_error.unit = "%"

    @skip_benchmark_if(wp.get_cuda_device_count() == 0)
    def track_min_layer_gap(self, metrics, scene, hessian_scaling, iterations):
        return metrics[scene, hessian_scaling, iterations].min_layer_gap_mm

    track_min_layer_gap.unit = "mm"


if __name__ == "__main__":
    import argparse
    import dataclasses
    import json

    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--scene", default=SCENES[0], help="cloth_stack_<n> or pad_stack_<n>.")
    parser.add_argument("--hessian-scaling", type=int, default=1, choices=(0, 1), help="Self-contact Hessian scaling.")
    parser.add_argument("--iterations", type=int, default=20, help="VBD iterations per substep.")
    parser.add_argument("--num-frames", type=int, default=NUM_FRAMES, help="Simulated frames.")
    args = parser.parse_args()

    result = run_stack(args.scene, bool(args.hessian_scaling), args.iterations, args.num_frames)
    print(
        json.dumps(
            {
                "scene": args.scene,
                "hessian_scaling": bool(args.hessian_scaling),
                "iterations": args.iterations,
                **dataclasses.asdict(result),
            }
        )
    )
