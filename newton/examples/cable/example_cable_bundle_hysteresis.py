# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Example Cable Bundle Hysteresis

Demonstrates Dahl friction model for cable bending hysteresis.
Creates a bundle of 7 cables passing through moving obstacles that
apply cyclic loading (load -> hold -> release). Dahl friction can hold a residual bend after the obstacles are removed.

Success criteria:
- Seven cables are bent by four vertical capsules into an S pattern.
- After the capsules disappear, the cables settle without exploding.

Runs:
- `python -m newton.examples cable_bundle_hysteresis --no-dahl`
  - The cables are mostly straight.
- `python -m newton.examples cable_bundle_hysteresis`
  - The cables keep a clear S shape.
- `python -m newton.examples cable_bundle_hysteresis --segments 15`
  - The cables have a more irregular S shape with visibly coarser segmentation.
- `python -m newton.examples cable_bundle_hysteresis --max-persistent-curvature 3.0`
  - The cables retain a less-pronounced S shape than the default run.
- `python -m newton.examples cable_bundle_hysteresis --transition-curvature 100.0`
  - The cables become mostly straight.
"""

import numpy as np
import warp as wp

import newton
import newton.examples


@wp.kernel
def move_obstacles_triwave(
    bodies: wp.array[int],
    init_y: wp.array[float],
    init_z: wp.array[float],
    amp_scale: float,
    period: float,
    t: wp.array[float],
    stop_time: float,
    release_time: float,
    body_q0: wp.array[wp.transform],
    body_q1: wp.array[wp.transform],
):
    """Move obstacles in a triangle wave pattern in Y direction with phase transitions."""
    i = wp.tid()
    b = bodies[i]
    X = body_q0[b]
    p = wp.transform_get_translation(X)
    q = wp.transform_get_rotation(X)

    cur_t = t[0]

    # Phase 3: Release - teleport obstacles far away
    if cur_t >= release_time:
        new_p = wp.vec3(p[0], p[1], init_z[i] + 10.0)
    # Phase 2: Hold - freeze at stop_time position
    elif cur_t >= stop_time:
        # Use stop_time for triangle wave calculation (frozen)
        cycles = stop_time / period
        frac = cycles - wp.floor(cycles)
        frac = frac + 0.5
        frac = frac - wp.floor(frac)
        tri01 = 1.0 - wp.abs(2.0 * frac - 1.0)
        tri = 2.0 * tri01 - 1.0

        px = p[0]
        pz = init_z[i]
        y0 = init_y[i]
        new_p = wp.vec3(px, tri * (y0 * amp_scale), pz)
    # Phase 1: Load - move obstacles in triangle wave
    else:
        cycles = cur_t / period
        frac = cycles - wp.floor(cycles)
        frac = frac + 0.5
        frac = frac - wp.floor(frac)
        tri01 = 1.0 - wp.abs(2.0 * frac - 1.0)
        tri = 2.0 * tri01 - 1.0

        px = p[0]
        pz = init_z[i]
        y0 = init_y[i]
        new_p = wp.vec3(px, tri * (y0 * amp_scale), pz)

    T = wp.transform(new_p, q)
    body_q0[b] = T
    body_q1[b] = T


@wp.kernel
def advance_time(t: wp.array[float], dt: float):
    """Advance a device-side time accumulator (single-threaded, graph-capture friendly)."""
    i = wp.tid()
    if i == 0:
        t[0] = t[0] + dt


class Example:
    def bundle_start_offsets_yz(self, num_cables: int, cable_radius: float, gap_multiplier: float):
        """Create cross-sectional positions for cable bundle arrangement.

        Arranges cables in a compact bundle with one central cable and others in
        concentric rings. For 7 cables: 1 center + 6 in first ring. For more cables:
        1 center + 6 inner ring + N outer ring.

        Args:
            num_cables: Total number of cables in bundle.
            cable_radius: Radius of each cable.
            gap_multiplier: Spacing between cable centers (as multiple of diameter).

        Returns:
            List of (y, z) offset positions for each cable in bundle cross-section.
        """
        positions = []
        if num_cables == 1:
            return [(0.0, 0.0)]

        # Central cable at origin
        positions.append((0.0, 0.0))
        remaining = num_cables - 1
        min_center_distance = 2.0 * cable_radius * gap_multiplier

        if remaining <= 6:
            # Single ring around center
            ring_radius = min_center_distance
            if remaining > 1:
                chord_distance = 2.0 * ring_radius * np.sin(np.pi / remaining)
                if chord_distance < min_center_distance:
                    ring_radius = min_center_distance / (2.0 * np.sin(np.pi / remaining))
            for i in range(remaining):
                angle = 2.0 * np.pi * i / remaining
                positions.append((float(ring_radius * np.cos(angle)), float(ring_radius * np.sin(angle))))
        else:
            # Two rings: inner (6 cables) and outer (remaining)
            inner_count = 6
            outer_count = remaining - inner_count
            inner_radius = min_center_distance
            inner_chord = 2.0 * inner_radius * np.sin(np.pi / inner_count)
            if inner_chord < min_center_distance:
                inner_radius = min_center_distance / (2.0 * np.sin(np.pi / inner_count))
            for i in range(inner_count):
                angle = 2.0 * np.pi * i / inner_count
                positions.append((float(inner_radius * np.cos(angle)), float(inner_radius * np.sin(angle))))

            outer_radius = inner_radius + min_center_distance
            if outer_count > 1:
                outer_chord = 2.0 * outer_radius * np.sin(np.pi / outer_count)
                if outer_chord < min_center_distance:
                    outer_radius = min_center_distance / (2.0 * np.sin(np.pi / outer_count))
            for i in range(outer_count):
                angle = 2.0 * np.pi * i / outer_count
                positions.append((float(outer_radius * np.cos(angle)), float(outer_radius * np.sin(angle))))

        return positions

    def __init__(self, viewer, args):
        # Store viewer and arguments
        self.viewer = viewer
        self.args = args

        # CLI-driven configuration. Read here (not from the __main__ block)
        # so the example browser's reset/switch produces a faithful re-run.
        cable_length = 4.0
        # Per-joint options retain their angular defaults when the segment length changes.
        if args.eps_max is not None or args.tau is not None:
            inverse_segment_length = args.segments / cable_length
            max_persistent_curvature = (2.0 if args.eps_max is None else args.eps_max) * inverse_segment_length
            transition_curvature = (0.1 if args.tau is None else args.tau) * inverse_segment_length
        else:
            max_persistent_curvature, transition_curvature = 20.0, 1.0
        if args.max_persistent_curvature is not None:
            max_persistent_curvature = args.max_persistent_curvature
        if args.transition_curvature is not None:
            transition_curvature = args.transition_curvature
        with_dahl = not args.no_dahl and max_persistent_curvature > 0.0 and transition_curvature > 0.0
        self.with_dahl = with_dahl

        # Simulation cadence
        self.fps = 60
        self.frame_dt = 1.0 / self.fps
        self.sim_time = 0.0
        self.sim_substeps = 10
        self.sim_iterations = 5
        self.update_step_interval = 10
        self.sim_dt = self.frame_dt / self.sim_substeps

        # Cable bundle parameters
        self.num_cables = 7
        self.num_elements = args.segments
        self.cable_length = cable_length
        self.cable_radius = 0.02
        self.cable_gap_multiplier = 1.1
        bend_stiffness = 1.0e2
        bend_damping = 5.0e0

        builder = newton.ModelBuilder()
        builder.rigid_gap = 0.05

        # One rod material holds the Dahl friction coefficients [rad/m] for every cable in the bundle.
        material = None
        if with_dahl:
            material = builder.add_rod_material(
                dahl_max_persistent_curvature=float(max_persistent_curvature),
                dahl_transition_curvature=float(transition_curvature),
            )
        builder.gravity = (0.0, 0.0, -9.81)

        # Set default material properties for cables (cable-to-cable contact)
        builder.default_shape_cfg.ke = 1.0e5  # Contact stiffness
        builder.default_shape_cfg.kd = 1.0e1
        builder.default_shape_cfg.mu = 1.0e0  # Friction coefficient

        # Bundle layout: align cable center with obstacle center
        # Obstacles span x in [0.5, 2.5], center at x=1.5
        # With cable_length=4.0, choose start_x so cable center aligns with obstacle center
        start_x = 1.5 - self.cable_length / 2.0  # = -0.5
        start_y = 0.0
        # Obstacle capsule center is at z=0.3, align cable with this
        start_z = 0.3

        # Create bundle cross-section layout
        bundle_positions = self.bundle_start_offsets_yz(self.num_cables, self.cable_radius, self.cable_gap_multiplier)
        self.cable_body_ids: list[list[int]] = []

        # Build each cable in the bundle
        for i in range(self.num_cables):
            off_y, off_z = bundle_positions[i]
            cable_start = wp.vec3(start_x, start_y + off_y, start_z + off_z)

            rod = newton.Rod.create_straight(
                start=cable_start,
                direction=wp.vec3(1.0, 0.0, 0.0),
                length=float(self.cable_length),
                segment_count=int(self.num_elements),
                twist_total=0.0,
                radius=self.cable_radius,
            )

            rod_bodies, _rod_joints = builder.add_rod(
                rod=rod,
                rod_material_id=material,
                bend_stiffness=bend_stiffness,
                bend_damping=bend_damping,
                label=f"bundle_cable_{i}",
            )
            self.cable_body_ids.append(rod_bodies)

        # Create moving obstacles (capsules arranged along X axis)
        obstacle_cfg = newton.ModelBuilder.ShapeConfig(
            density=builder.default_shape_cfg.density,
            kf=builder.default_shape_cfg.kf,
            ka=builder.default_shape_cfg.ka,
            mu=0.0,  # Frictionless obstacles
            restitution=builder.default_shape_cfg.restitution,
        )

        num_obstacles = 4
        x_min = 0.5
        x_max = 2.5
        obstacle_radius = 0.05
        obstacle_height = 0.8
        obstacle_half_height = obstacle_height * 0.5 - obstacle_radius
        base_amplitude = 0.3
        amplitude = 1.0 * base_amplitude

        self.obstacle_bodies = []
        obstacle_init_z_list = []
        for i in range(num_obstacles):
            # Distribute obstacles evenly along X
            x = x_min + (x_max - x_min) * (i / max(1, num_obstacles - 1))
            # Alternate initial Y positions (+/- amplitude)
            y = (+amplitude) if (i % 2 == 0) else (-amplitude)
            z = obstacle_height * 0.5 - 0.1

            body = builder.add_body(xform=wp.transform(wp.vec3(x, y, z), wp.quat(0.0, 0.0, 0.0, 1.0)))
            builder.add_shape_capsule(
                body=body, radius=obstacle_radius, half_height=obstacle_half_height, cfg=obstacle_cfg
            )

            # Make obstacle kinematic
            builder.body_mass[body] = 0.0
            builder.body_inv_mass[body] = 0.0
            builder.body_inertia[body] = wp.mat33(0.0)
            builder.body_inv_inertia[body] = wp.mat33(0.0)

            self.obstacle_bodies.append(body)
            obstacle_init_z_list.append(float(z))

        # Add ground plane
        ground_cfg = newton.ModelBuilder.ShapeConfig(
            density=builder.default_shape_cfg.density,
            kf=builder.default_shape_cfg.kf,
            ka=builder.default_shape_cfg.ka,
            mu=1.0,
            restitution=builder.default_shape_cfg.restitution,
        )
        builder.add_ground_plane(cfg=ground_cfg)

        # Color bodies for VBD solver
        builder.color()

        # Finalize model
        self.model = builder.finalize()

        self.collision_pipeline = newton.CollisionPipeline(self.model)
        self.solver = newton.solvers.SolverVBD(
            self.model,
            iterations=self.sim_iterations,
        )

        # Initialize states and contacts
        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()

        self.contacts = self.collision_pipeline.contacts()
        self.viewer.set_model(self.model)

        # Obstacle kinematics parameters
        self.obstacle_bodies_wp = wp.array(self.obstacle_bodies, dtype=int, device=self.solver.device)

        # Store initial obstacle positions for kinematic motion
        init_y_list = []
        for i in range(num_obstacles):
            y = (+amplitude) if (i % 2 == 0) else (-amplitude)
            init_y_list.append(float(y))
        self.obstacle_init_y = wp.array(init_y_list, dtype=float, device=self.solver.device)
        self.obstacle_init_z = wp.array(obstacle_init_z_list, dtype=float, device=self.solver.device)

        # Triangle wave parameters
        self.obstacle_amp_scale = 1.0
        self.obstacle_period = 2.0

        # Loading cycle: load -> hold -> release
        self.obstacle_stop_time = 0.5 * self.obstacle_period  # Stop triangle wave
        self.obstacle_release_time = 2.0 * self.obstacle_stop_time  # Teleport obstacles away

        # Time tracking for obstacle motion (stored in device array for graph capture)
        self.sim_time_array = wp.zeros(1, dtype=float, device=self.solver.device)

        # Initialize graph capture
        self.capture()

    def capture(self):
        """Capture the simulation loop into a graph for optimal performance."""
        with wp.ScopedCapture() as capture:
            self.simulate()
        self.graph = capture.graph

    def simulate(self):
        """Execute all simulation substeps for one frame."""
        for substep in range(self.sim_substeps):
            self.state_0.clear_forces()

            # Apply forces to the model
            self.viewer.apply_forces(self.state_0)

            # Update obstacle positions (all phases handled inside kernel)
            wp.launch(
                move_obstacles_triwave,
                dim=len(self.obstacle_bodies),
                inputs=[
                    self.obstacle_bodies_wp,
                    self.obstacle_init_y,
                    self.obstacle_init_z,
                    float(self.obstacle_amp_scale),
                    float(self.obstacle_period),
                    self.sim_time_array,
                    float(self.obstacle_stop_time),
                    float(self.obstacle_release_time),
                    self.state_0.body_q,
                    self.state_1.body_q,
                ],
                device=self.solver.device,
            )
            # Advance time in a separate 1-thread kernel to avoid races in move_obstacles_triwave().
            wp.launch(
                advance_time,
                dim=1,
                inputs=[
                    self.sim_time_array,
                    self.sim_dt,
                ],
                device=self.solver.device,
            )

            # Collision detection and contact refresh cadence.
            refresh_contacts = (substep % self.update_step_interval) == 0
            if refresh_contacts:
                self.collision_pipeline.collide(self.state_0, self.contacts)

            self.solver.set_rigid_history_update(refresh_contacts)
            self.solver.step(
                self.state_0,
                self.state_1,
                self.control,
                self.contacts,
                self.sim_dt,
            )

            # Swap states
            self.state_0, self.state_1 = self.state_1, self.state_0

    def step(self):
        """Advance simulation by one frame."""
        if self.graph:
            wp.capture_launch(self.graph)
        else:
            self.simulate()
        # Note: self.sim_time is updated from device array in render()

    def render(self):
        """Render the current simulation state to the viewer."""
        # Sync host time with device time for accurate display
        self.sim_time = float(self.sim_time_array.numpy()[0])

        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state_0)
        self.viewer.log_contacts(self.contacts, self.state_0)
        self.viewer.end_frame()

    def test_final(self):
        """Test cable bundle hysteresis simulation for stability and correctness (called after simulation)."""
        if self.with_dahl:
            for name in ("max_persistent_curvature", "transition_curvature"):
                override = getattr(self.args, name)
                if override is not None:
                    np.testing.assert_allclose(getattr(self.model, f"rod_material_dahl_{name}").numpy(), [override])
        if self.sim_time < self.obstacle_release_time + 0.4:
            return

        rest_positions = self.model.body_q.numpy()[:, :3]
        body_positions = self.state_0.body_q.numpy()[:, :3]
        arc_length_ratios = []
        straightness = []
        for body_ids in self.cable_body_ids:
            points = body_positions[body_ids]
            rest_points = rest_positions[body_ids]
            arc_length = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
            rest_arc_length = float(np.linalg.norm(np.diff(rest_points, axis=0), axis=1).sum())
            end_to_end = float(np.linalg.norm(points[-1] - points[0]))
            arc_length_ratios.append(arc_length / rest_arc_length)
            straightness.append(end_to_end / max(arc_length, 1.0e-8))

        arc_length_ratios = np.asarray(arc_length_ratios)
        straightness = np.asarray(straightness)
        metrics = f"arc-length ratios={arc_length_ratios.round(3)}, straightness={straightness.round(3)}"
        if not np.all(np.isfinite(arc_length_ratios)) or not np.all(np.isfinite(straightness)):
            raise ValueError(f"Cable bundle metrics are not finite: {metrics}")
        if np.min(arc_length_ratios) < 0.8 or np.max(arc_length_ratios) > 1.2:
            raise ValueError(f"Cable bundle changed length excessively: {metrics}")

        if self.with_dahl and (np.min(straightness) < 0.5 or np.max(straightness) > 0.9):
            raise ValueError(f"Dahl cable bundle did not retain plausible curvature: {metrics}")
        if not self.with_dahl and np.min(straightness) < 0.9:
            raise ValueError(f"Elastic cable bundle did not recover: {metrics}")

    @staticmethod
    def create_parser():
        parser = newton.examples.create_parser()
        parser.add_argument("--segments", type=int, default=40, help="Number of cable segments")
        parser.add_argument("--no-dahl", action="store_true", help="Disable Dahl friction (purely elastic)")
        persistent = parser.add_mutually_exclusive_group()
        persistent.add_argument(
            "--max-persistent-curvature",
            type=float,
            help="Override the largest bend or twist strain per length held without load [rad/m], normally 20",
        )
        persistent.add_argument(
            "--eps-max", type=float, help="Per-joint maximum persistent strain [rad], 2 when only --tau is supplied"
        )
        transition = parser.add_mutually_exclusive_group()
        transition.add_argument(
            "--transition-curvature",
            type=float,
            help="Override the change of bend or twist strain per length for the Dahl transition [rad/m], normally 1",
        )
        transition.add_argument(
            "--tau", type=float, help="Per-joint Dahl transition strain [rad], 0.1 when only --eps-max is supplied"
        )
        return parser


if __name__ == "__main__":
    parser = Example.create_parser()
    viewer, args = newton.examples.init(parser)

    newton.examples.run(Example(viewer, args), args)
