# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Example Steel Cube Pile

Drop cubes into a pile and recycle the oldest cubes at the live limit.
Warp kernels allocate and release prebuilt free bodies. One CUDA graph
replays membership changes, collision detection and simulation.

Requires a CUDA device.

Success criteria:
- Cubes fall from separated spawn points and form a pile on the ground.
- The pile grows to the requested limit and keeps churning as the oldest cubes disappear.
- Poses and velocities remain finite and cubes stay above the floor.

Runs:
- `python -m newton.examples steel_cube_pile`
- `python -m newton.examples steel_cube_pile --max-cubes 40000`
"""

import numpy as np
import warp as wp

import newton
import newton.examples
from newton.solvers import SolverSteel
from newton.solvers.experimental import slots

DEFAULT_CUBES = 10_000
HALF = 0.05  # cube half-extent [m]
SPAWN_HEIGHT = 3.5  # [m]
SPAWN_SPEED = 2.0  # initial downward speed [m/s]
SPOT_SPACING = 0.25  # [m], more than a cube's diagonal (0.173 m)
SPAWN_RADIUS = 1.6  # [m]
CLEARANCE = 0.25  # a spot spawns again once its last cube is this far below [m]
PALETTE = (
    (0.86, 0.06, 0.02),
    (0.94, 0.42, 0.01),
    (0.78, 0.72, 0.01),
    (0.46, 0.72, 0.01),
    (0.03, 0.60, 0.12),
    (0.00, 0.58, 0.38),
    (0.00, 0.62, 0.68),
    (0.00, 0.53, 0.88),
    (0.06, 0.30, 0.88),
    (0.22, 0.12, 0.78),
    (0.42, 0.10, 0.76),
    (0.58, 0.08, 0.68),
)


@wp.kernel(enable_backward=False)
def spawn(
    pool: slots.SlotPool,
    active: wp.array[bool],
    poses: wp.array[wp.transform],
    spots: wp.array[wp.vec3],
    last: wp.array[slots.SlotHandle],
    counters: wp.array[int],
    ring: wp.array[slots.SlotHandle],
    q: wp.array[float],
    qd: wp.array[float],
    budget: int,
):
    frame = counters[0]
    n = spots.shape[0]
    spot = (wp.tid() + frame * 37) % n
    prev = last[spot]
    if active[prev.row] and slots.is_live(pool, prev):
        if wp.transform_get_translation(poses[prev.row])[2] > spots[spot][2] - CLEARANCE:
            return
    if wp.atomic_add(counters, 1, 1) >= budget:
        return
    handle = slots.acquire(pool)
    if handle.row < 0:
        wp.atomic_add(counters, 4, 1)
        return
    rng = wp.rand_init(1234, frame * n + spot)
    jitter = wp.vec3(wp.randf(rng, -0.02, 0.02), wp.randf(rng, -0.02, 0.02), 0.0)
    axis = wp.normalize(wp.vec3(wp.randf(rng, -1.0, 1.0), wp.randf(rng, -1.0, 1.0), wp.randf(rng, -1.0, 1.0)))
    p = spots[spot] + jitter
    r = wp.quat_from_axis_angle(axis, wp.randf(rng, 0.0, 3.14))
    i = handle.row
    for j in range(3):
        q[7 * i + j] = p[j]
    for j in range(4):
        q[7 * i + 3 + j] = r[j]
    for j in range(6):
        qd[6 * i + j] = 0.0
    qd[6 * i + 2] = -SPAWN_SPEED
    last[spot] = handle
    ring[wp.atomic_add(counters, 2, 1) % ring.shape[0]] = handle


@wp.kernel(enable_backward=False)
def retire(pool: slots.SlotPool, counters: wp.array[int], ring: wp.array[slots.SlotHandle], target: int):
    while counters[2] - counters[3] > target:
        if not slots.release(pool, ring[counters[3] % ring.shape[0]]):
            counters[4] += 1
        counters[3] += 1
    counters[0] += 1
    counters[1] = 0


@wp.kernel(enable_backward=False)
def hide_unused(active: wp.array[bool], poses: wp.array[wp.transform]):
    # Viewer.log_state draws all model shapes, including inactive ones.
    i = wp.tid()
    if not active[i]:
        poses[i] = wp.transform(wp.vec3(0.0, 0.0, -1000.0), wp.quat_identity())


class Example:
    def __init__(self, viewer, args):
        if not wp.get_device().is_cuda:
            raise RuntimeError("The Steel cube pile example requires a CUDA device.")
        max_cubes = args.max_cubes
        if max_cubes < 1:
            raise ValueError("--max-cubes must be positive")
        self.viewer = viewer
        self.frame = 0
        self.frame_dt = 1.0 / 60.0
        # Scale lengths with pile volume and throughput with the area of the spawner.
        self.target = max_cubes
        self.scale = max(1.0, (max_cubes / DEFAULT_CUBES) ** (1 / 3))
        self.height = SPAWN_HEIGHT * self.scale
        radius = SPAWN_RADIUS * self.scale
        self.budget = min(max_cubes, round(1000 / 60 * self.scale**2))
        # Acquire before releasing to leave retired slots out of collision for one pass.
        capacity = max_cubes + self.budget
        builder = newton.ModelBuilder()
        builder.add_ground_plane()
        cfg = builder.ShapeConfig(mu=0.6, gap=0.01, density=1000.0)
        for color in np.random.default_rng(7).integers(0, len(PALETTE), capacity):
            body = builder.add_body(xform=wp.transform((0.0, 0.0, -1000.0), wp.quat_identity()))
            builder.add_shape_box(body, hx=HALF, hy=HALF, hz=HALF, cfg=cfg, color=PALETTE[color])
        self.model = m = builder.finalize()
        self.pipeline = newton.CollisionPipeline(
            m,
            broad_phase="tree",
            contact_matching="latest",
            speculative_contact_gap_max=0.16 * self.scale**0.5,
            shape_pairs_max=64 * capacity,
            rigid_contact_max=64 * capacity,
        )
        self.solver = SolverSteel(
            m,
            substeps=4,
            iterations=4,
            articulated_contact_response="propagation",
            solve_mode="colored",
            # Grouped pairs with a split tail solve a 10,000-cube pile about six times faster.
            propagation_grouped_pairs=capacity >= 1024,
            propagation_color_order="split" if capacity >= 1024 else "contact",
            contact_hertz=120.0,
            contact_warmstart=True,
            contact_friction_gap_max=0.002,
            propagation_constraint_max=192 * capacity,
        )
        self.contacts = self.pipeline.contacts()
        self.control = m.control()
        self.state, self.out = m.state(), m.state()
        coords = np.arange(-radius, radius + 1.0e-6, SPOT_SPACING)
        spots = [(x, y, self.height) for x in coords for y in coords if x * x + y * y <= radius**2]
        self.spots = wp.array(spots, dtype=wp.vec3)
        self.pool = slots.TemplatePool(0, capacity, m.device)
        self.active = wp.zeros(capacity, dtype=bool)
        self.last = wp.zeros(len(spots), dtype=slots.SlotHandle)
        self.ring = wp.zeros(capacity, dtype=slots.SlotHandle)
        # Frame, attempts this frame, births, removals, errors.
        self.counters = wp.zeros(5, dtype=int)
        self.solver.set_articulation_activity(self.state, self.active)
        viewer.set_model(m)
        viewer.set_camera(wp.vec3(6.5, -6.5, 3.5) * self.scale, pitch=-20.0, yaw=135.0)
        with wp.ScopedCapture() as capture:
            a = self.state
            wp.launch(
                spawn,
                len(spots),
                [
                    self.pool.data,
                    self.active,
                    a.body_q,
                    self.spots,
                    self.last,
                    self.counters,
                    self.ring,
                    a.joint_q,
                    a.joint_qd,
                    self.budget,
                ],
            )
            wp.launch(retire, 1, [self.pool.data, self.counters, self.ring, self.target])
            self.pool.commit(self.active)
            body_active = self.solver.set_articulation_activity(a, self.active)
            a.clear_forces()
            viewer.apply_forces(a)
            self.pipeline.collide(a, self.contacts, dt=self.frame_dt, body_active=body_active)
            self.solver.step(a, self.out, self.control, self.contacts, self.frame_dt)
            a.assign(self.out)
            wp.launch(hide_unused, capacity, [self.active, a.body_q])
        self.graph = capture.graph

    def step(self):
        wp.capture_launch(self.graph)
        self.frame += 1

    def render(self):
        self.viewer.begin_frame(self.frame * self.frame_dt)
        self.viewer.log_state(self.state)
        self.viewer.end_frame()

    def test_final(self):
        self.solver.check_constraint_capacity()
        assert np.isfinite(self.state.body_qd.numpy()).all()
        frames, _, births, removed, errors = self.counters.numpy()
        live = self.active.numpy()
        assert frames == self.frame and errors == 0
        assert births == self.frame * self.budget
        assert live.sum() == births - removed == min(self.target, births)
        assert self.pipeline.broad_phase_pair_count.numpy()[0] <= self.pipeline.shape_pairs_max
        assert self.contacts.rigid_contact_count.numpy()[0] <= self.contacts.rigid_contact_max
        positions = self.state.body_q.numpy()[live, :3]
        assert np.isfinite(positions).all(), "nonfinite cube pose"
        assert positions[:, 2].min() > HALF - 0.03, f"cube sank through the ground: {positions[:, 2].min():.4f} m"
        fresh = positions[positions[:, 2] > self.height - 0.5]
        if len(fresh) > 1:
            gaps = np.linalg.norm(fresh[:, None, :] - fresh[None, :, :], axis=-1) + np.eye(len(fresh)) * 1.0e3
            assert gaps.min() > 2.0 * np.sqrt(3.0) * HALF, f"spawned cubes overlap: {gaps.min():.4f} m"

    @staticmethod
    def create_parser():
        parser = newton.examples.create_parser()
        parser.add_argument("--max-cubes", type=int, default=DEFAULT_CUBES, help="Maximum number of live cubes.")
        return parser


if __name__ == "__main__":
    viewer, args = newton.examples.init(Example.create_parser())
    newton.examples.run(Example(viewer, args), args)
