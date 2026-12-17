# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Example Cloth PiPER

This experimental manipulation sequence uses two AgileX PiPER arms with stock
parallel grippers and the Franka example's unisex_shirt.usd laid front-down on a flat table.
The current cell uses the original garment at half its authored width and length.
Newton IK generates joint targets. VBD evolves the arms and garment together
with contact-based particle initialization, self-contact and full-surface contact
between cloth and rigid bodies. The grippers hold the cloth by friction alone.
The controller checks for opposing loads before lifting an edge and monitors
both plies during transport. After a missed grasp, the arms can retry from
the measured garment pose. If the fabric has already turned over, the hands
can withdraw even when a wrinkle or recoil fails the placement test.

The first run downloads the PiPER model from MuJoCo Menagerie. The short
test checks both cuff pickups. The full test also checks all seven released
folds. The experimental trajectory can stop early after a missed placement
or finish with a thicker or less accurately aligned packet than the test accepts.

Success criteria:
- Both stock grippers pick up material by frictional contact.
- The sleeves and sides turn inward and the hem and neckline meet.
- The released garment rests in a flat, layered packet.

Runs:
- `python -m newton.examples cloth_piper`
- `python -m newton.examples cloth_piper --viewer null --test --num-frames 300`
- `python -m newton.examples cloth_piper --viewer null --test`
"""

import numpy as np
import warp as wp
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

import newton
import newton.examples
from newton.examples.cloth._piper import PiperArms, tool_rotation, upright_grasp_rotation
from newton.examples.cloth._piper_backing_guard import BackingGuard
from newton.examples.cloth._piper_collar import CollarFold
from newton.examples.cloth._piper_cuff import CuffPress, SleeveFolds
from newton.examples.cloth._piper_fold import PacketFold, edge_travel
from newton.examples.cloth._piper_side import SideFold, SideRegistration, SideShoulder
from newton.examples.cloth._shirt import add_shirt_and_table, create_cloth_solver


class Example:
    fps = 60
    frame_dt = 1.0 / fps
    substeps = 10
    shirt_scale = 0.5
    max_packet_height = 0.030
    # Convert the normalized fold-guide coordinates to meters for this cell.
    scale = 1.5
    transit_schedule = (0.55, 1.05, 1.85)
    # Reserve time for the longest fold. A completed stage advances the clock.
    fold_duration = transit_schedule[-1] + CollarFold.duration
    cuff_duration = SleeveFolds.max_duration
    total_duration = cuff_duration + 5 * fold_duration
    creases = (
        (0, -0.080, -1),
        (0, 0.080, 1),
        (0, -0.042, -1),
        (0, 0.042, 1),
        (1, -0.0525, -1),
        (1, 0.0525, 1),
        (1, 0.0, -1),
    )

    @staticmethod
    def create_parser():
        parser = newton.examples.create_parser()
        # The number of frames depends on contact feedback and grasp retries.
        parser.set_defaults(num_frames=None)
        return parser

    def __init__(self, viewer, args):
        self.viewer = viewer
        self.run_to_completion = getattr(args, "num_frames", 0) is None and hasattr(viewer, "num_frames")
        if self.run_to_completion:
            viewer.num_frames = round((self.total_duration + 2.0) * self.fps)
        self.frame = 0
        self.skipped_frames = 0
        self.sim_time = 0.0
        self.stage = -1
        self.sleeves = None
        self.cuff_press = None
        self.side_refinement = None
        self.side_passes = {}
        self.side_repairs = {1: 0, 2: 0}
        self.unconfirmed_shoulders = set()
        self.side_verification_frame = None
        self.verified_grasps = np.zeros(7, dtype=bool)
        self.end_attempts = np.zeros(6, dtype=int)
        self.grasp_recovery = None
        self.retreat_frame = None
        self.failed_fold = None
        builder = newton.ModelBuilder()
        self.arms = PiperArms(builder)
        shirt = add_shirt_and_table(builder, scale=self.shirt_scale)
        self.pattern = shirt.positions
        self.cuff_rims = shirt.cuff_rims
        self.hem_rim = shirt.hem_rim
        self.collar_rim = shirt.collar_rim
        self.upper_panel = shirt.upper_panel
        self.side_seam = shirt.side_seam
        builder.color()
        self.model = builder.finalize()
        self.arms.setup(self.model)
        self.state_0, self.state_1 = self.model.state(), self.model.state()
        self.control = self.model.control()
        newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, self.state_0)
        self.solver, self.pipeline, self.contacts = create_cloth_solver(self.model)
        self.observables = self.solver.observables(contacts=self.contacts, kinds={self.solver.ObservableKind.CONTACT_F})
        self.shape_bodies = self.model.shape_body.numpy()
        self.shape_arms = np.array([name.partition("/")[0] for name in self.model.shape_label])
        self.particle_radius = self.model.particle_radius.numpy()
        self.positions = np.array(self.arms.initial_positions)
        self.rotations = [wp.quat(*q) for q in self.arms.initial_rotations]
        self.openings = np.full(2, 0.038)
        self.viewer.set_model(self.model)
        self.viewer.set_camera(wp.vec3(0.13, -0.72, 0.85), -44.5, 100.2)
        self.graph = None
        if self.model.device.is_cuda:
            # The IK objectives read model and problem-index arrays on
            # separate streams. Finish setup before capturing their first use.
            wp.synchronize_stream(wp.get_stream(self.model.device))
            with wp.ScopedCapture(device=self.model.device) as capture:
                self._simulate()
            self.graph = capture.graph

    def _begin_fold(self, stage):
        self.end_attempts[stage] += 1
        self.previous = self.positions.copy()
        self.previous_rotations = self.rotations.copy()
        particles = self.state_0.particle_q.numpy()
        _, crease, side = self.creases[stage + 1]
        reference = (np.abs(self.pattern[:, 0]) < 0.030) & (self.pattern[:, 1] > 0.006) & (self.pattern[:, 1] < 0.046)
        rest = self.pattern[reference, :2]
        current = particles[reference, :2]
        r, c = rest - rest.mean(axis=0), current - current.mean(axis=0)
        theta = np.arctan2(np.sum(r[:, 0] * c[:, 1] - r[:, 1] * c[:, 0]), np.sum(r * c))
        cos, sin = np.cos(theta), np.sin(theta)
        rotation = np.array([[cos, -sin], [sin, cos]])
        origin = current.mean(axis=0) - rotation @ rest.mean(axis=0)
        self.pattern_rotation = rotation
        self.pick = np.zeros((2, 3))
        self.place = np.zeros((2, 3))
        if stage < 3:
            self.side_registration = SideRegistration(
                self.pattern, self.upper_panel, self.model.tri_indices.numpy(), crease * self.scale, side
            )
            self.side_fold = SideFold(
                self.pattern,
                particles,
                self.side_seam,
                self.hem_rim,
                self.cuff_rims[int(side > 0)],
                self.upper_panel,
                side,
                crease * self.scale,
                rotation,
                origin,
                self.previous,
                self.previous_rotations,
                self.arms,
            )
            faces = self.side_registration.triangles
            backing = ~self.side_fold.moving_material
            self.backing_guard = BackingGuard(
                self.arms, faces[np.any(backing[faces], axis=1)], self.particle_radius.max()
            )
            self.pick[:, :2] = self.side_fold.grasp_centers
            self.place[:, :2] = self.side_fold.landing
            self.baseline = particles.copy()
            self.cuff_slip_frames = np.zeros(2, dtype=int)
            self.stage = stage
            return

        if stage == 4:
            self.collar = CollarFold(self.pattern, particles, rotation, origin, self.scale, self.side_seam, self.arms)
            self.end_edge = self.collar_rim
        else:
            hem_crease = self.creases[4][1] * self.scale
            self.end_edge = (
                self.hem_rim if stage == 3 else np.flatnonzero(np.abs(self.pattern[:, 1] - hem_crease) < 0.008)
            )
            inputs = (
                particles,
                self.end_edge,
                rotation,
                origin,
                crease * self.scale,
                self.previous,
                self.previous_rotations,
            )
            self.end_fold = PacketFold(*inputs, self.arms.pad_support, self.end_attempts[stage], open_hem=stage == 3)
            self.pick[:, :2] = self.end_fold.grasp_centers
            self.place[:, :2] = self.end_fold.landing
            self.measured = [False, False]
        self.baseline = particles.copy()
        self._start_end_grasp_check(stage, particles)
        self.stage = stage

    def _cloth_contacts(self, body_ids, material=None):
        """Return cloth material supporting compressive force on the selected rigid bodies."""
        count = min(int(self.contacts.soft_contact_count.numpy()[0]), self.contacts.soft_contact_max)
        shapes = self.contacts.soft_contact_shape[:count].numpy()
        bodies = self.shape_bodies[shapes]
        selected = np.flatnonzero(np.isin(bodies, body_ids))
        if not len(selected):
            return selected, selected, np.empty((0, 3))
        offset = self.contacts.rigid_contact_max
        force = self.observables.contact_f[offset : offset + count].numpy()[selected, :3]
        normals = self.contacts.soft_contact_normal[:count].numpy()[selected]
        # VBD reports the wrench on the rigid surface; compression acts
        # opposite its outward normal. Inactive feature candidates have zero force.
        supported = np.einsum("ij,ij->i", force, normals) < -1.0e-6
        rows = selected[supported]
        corners = self.contacts.soft_contact_indices[:count].numpy()[rows]
        weights = self.contacts.soft_contact_barycentric[:count].numpy()[rows]
        active = (corners >= 0) & (weights > 1.0e-4)
        if material is not None:
            # Material labels interpolate over a triangle. An edge contact
            # beside a seam can load a vertex on the other side with only a
            # tiny barycentric weight. Attribute the witness to the region
            # containing the contact point before counting either jaw.
            inside = active & material[np.maximum(corners, 0)]
            active = inside & (np.sum(weights * inside, axis=1) > 0.5)[:, None]
        row, corner = np.nonzero(active)
        return bodies[rows[row]], corners[row, corner], normals[supported][row]

    def _upward_cloth_force(self, bodies):
        """Measure the upward support exerted by the fabric on the selected rigid bodies."""
        count = min(int(self.contacts.soft_contact_count.numpy()[0]), self.contacts.soft_contact_max)
        shapes = self.contacts.soft_contact_shape[:count].numpy()
        offset = self.contacts.rigid_contact_max
        force = self.observables.contact_f[offset : offset + count].numpy()
        # Contacts can arrive in a different order on each step. Round the
        # measured load only after summing all contributions to the pad.
        return max(0.0, float(force[np.isin(self.shape_bodies[shapes], bodies), 2].sum(dtype=np.float32)))

    def _fingers_loaded(self, arm):
        """Check whether either stock finger on this arm still bears against the garment."""
        _, material, _ = self._cloth_contacts(self.arms.finger_bodies[arm])
        return len(material) > 0

    def _seating_finger(self, arm, material):
        """Identify a single loaded stock finger pressing the specified native material."""
        fingers = self.arms.finger_bodies[arm]
        loaded, _, _ = self._cloth_contacts(fingers)
        active = np.unique(loaded)
        if len(active) != 1:
            return None
        _, patch, _ = self._cloth_contacts(active, material)
        return int(active[0]) if len(patch) else None

    def _tool_pose(self, arm):
        wrist = wp.transform(*self.state_0.body_q.numpy()[self.arms.tip_bodies[arm]])
        return np.asarray(wp.transform_point(wrist, self.arms.tip_offset)), wrist.q

    def _clear_cuff_pose(self, arm, particles, *, parked=True):
        """Return the measured tool pose once the metal clears the garment and both fingers unload."""
        poses = self.state_0.body_q.numpy()
        wrist = wp.transform(*poses[self.arms.tip_bodies[arm]])
        across = np.asarray(wp.quat_rotate(wrist.q, wp.vec3(0, 1, 0)))
        first, second = self.arms.finger_bodies[arm]
        opening = float(np.dot(poses[second, :3] - poses[first, :3], across))
        tip = wp.transform_point(wrist, self.arms.tip_offset)
        _, to_bottom = self.arms.pad_support(wrist.q, opening)
        clearance = 0.003 if parked else 0.0006
        if (parked and opening < 0.030) or tip[2] - to_bottom <= particles[:, 2].max() + clearance:
            return None
        if self._fingers_loaded(arm):
            return None
        return np.asarray(tip), wrist.q

    def _pinched_material(self, arm, material=None, *, witness=None):
        """Return loaded material inside a local opposed grasp, optionally restricted to a particular ply."""
        jaws = self.arms.finger_bodies[arm]
        bodies, ids, normals = self._cloth_contacts(jaws, material)
        if not len(ids):
            return ids, np.empty((0, 3))
        transforms = self.state_0.body_q.numpy()
        wrist = transforms[self.arms.tip_bodies[arm]]
        basis = np.asarray(wp.quat_to_matrix(wp.quat(*wrist[3:]))).reshape(3, 3)
        particles = self.state_0.particle_q.numpy()
        inside = (normals @ basis[:, 1]) * np.where(bodies == jaws[0], 1, -1) > 0.55
        if not all(np.any(inside & (bodies == j)) for j in jaws):
            return np.empty(0, dtype=int), np.empty((0, 3))
        ids = np.unique(ids[inside])
        if witness is not None:
            # Each jaw can load a different ply of the same cuff. Require
            # both jaws in the local region and a compressive witness on the
            # failed ply itself, which can bear against either inner face.
            witness_bodies, witness_ids, witness_normals = self._cloth_contacts(jaws, witness)
            facing = (witness_normals @ basis[:, 1]) * np.where(witness_bodies == jaws[0], 1, -1) > 0.55
            ids = np.intersect1d(ids, witness_ids[facing])
        return ids, (particles[ids] - wrist[:3]) @ basis - np.asarray(self.arms.tip_offset)

    def _held_end_material(self, arm):
        return self._pinched_material(arm, self.grasp_patches[arm])

    def _start_end_grasp_check(self, stage, particles):
        # Follow the intended edge by its original USD particle IDs. Picking a
        # different ply at the landing site must not repair a failed carry.
        if stage == 4:
            centers = particles[self.collar.shoulders, :2]
            ends = self.collar.place
        else:
            centers = self.pick[:, :2]
            ends = self.place[:, :2]
        material = self.pattern[:, :2].copy()
        base_panel = self.upper_panel.copy()
        for axis, line, side in self.creases[: stage + 1]:
            crease = line * self.scale
            moved = side * (material[:, axis] - crease) > 0
            base_panel[moved] = False
            material[moved, axis] = 2.0 * crease - material[moved, axis]
        axis, line, side = self.creases[stage + 1]
        moving = side * (material[:, axis] - line * self.scale) > 0
        self.stationary_material = ~moving
        self.grasp_patches = [
            moving & (np.linalg.norm(particles[:, :2] - center, axis=1) < 0.025) for center in centers
        ]
        # A hand can lift the front ply while the back stays on the table.
        # Follow the free rim (or the packet's outer bend) on both panels
        # independently, against stationary material on the other side.
        edges = self.end_edge[moving[self.end_edge]]
        expected = material[edges].copy()
        expected[:, axis] = 2.0 * line * self.scale - expected[:, axis]
        support = np.flatnonzero(~moving & base_panel)
        tree = cKDTree(material[support])
        closest = tree.query(expected)[1]
        # Track the crease on the backing itself. It moves when a loaded
        # gripper draws the entire garment across the work surface.
        crease_points = material[edges].copy()
        crease_points[:, axis] = line * self.scale
        hinge = support[tree.query(crease_points)[1]]
        crease_points[:, axis] -= 0.025 * side
        inside = support[tree.query(crease_points)[1]]
        self.end_backing = edges, support, hinge, inside
        self.end_registration = [
            (edges[group], support[closest[group]]) for group in (self.upper_panel[edges], ~self.upper_panel[edges])
        ]
        # Track both halves of a tubular rim independently. One jaw can
        # capture a ridge in the top ply and leave the other on the table.
        # Use each ply's original edge near each hand, including a buried
        # ply that moves through ordinary fabric-to-fabric contact.
        self.grasp_edges = [[], []]
        for edge, _ in self.end_registration:
            distances = np.linalg.norm(particles[edge, None, :2] - centers, axis=2)
            nearest = np.argmin(distances, axis=1)
            for arm, groups in enumerate(self.grasp_edges):
                lane = nearest == arm
                distance = distances[lane, arm]
                groups.append(edge[lane][distance <= distance.min(initial=np.inf) + 0.012])
        self.edge_lift = np.zeros((2, 2), dtype=bool)
        self.carry_travel = ends - centers
        self.grip_wait_frames = 0
        self.grip_loaded_frames = 0
        self.ready_to_lift = False
        if stage == 4:
            # A previously folded sleeve can cover the intended shoulder.
            # Require contact with neckline material on each opposing face.
            side_line = self.creases[3][1] * self.scale
            neck_material = (np.abs(self.pattern[:, 0]) <= side_line) | (
                self.side_seam & (self.pattern[:, 1] > 0.095 * self.scale)
            )
            self.grasp_patches = [patch & neck_material for patch in self.grasp_patches]
        self.carry_lift = np.zeros(2, dtype=bool)
        self.carry_misses = np.zeros(2, dtype=int)
        self.unintended_lifts = np.zeros(2, dtype=int)
        self.carry_lost = False
        self.carried_edge = False

    def _end_edge_placed(self, *, position_tolerance=0.020, height_tolerance=None):
        if height_tolerance is None:
            height_tolerance = self.max_packet_height
        particles = self.state_0.particle_q.numpy()
        for edge, support in self.end_registration:
            if not len(edge):
                return False
            error = np.linalg.norm(particles[edge, :2] - particles[support, :2], axis=1)
            gap = particles[edge, 2] - particles[support, 2]
            stacked = (gap >= -self.particle_radius[edge]) & (gap <= height_tolerance)
            if np.mean((error <= position_tolerance) & stacked) < 0.75:
                return False
        # A single lower finger can still carry both plies after the rack
        # opens. Check the actual load after both wrists have withdrawn.
        _, supported, _ = self._cloth_contacts(np.asarray(self.arms.finger_bodies).ravel())
        return len(supported) == 0

    def _end_transferred(self):
        if not self.carried_edge:
            return False
        if self._end_edge_placed(position_tolerance=0.036, height_tolerance=0.045):
            return True
        # A released edge can recoil from its nominal landing while still
        # resting entirely on the opposite side. Scooping it again through
        # the pile would undo the fold. Keep the placement failure separate.
        if any(self._fingers_loaded(arm) for arm in range(2)):
            return False
        edges, support, hinge, inside = self.end_backing
        if not len(edges):
            return False
        x = self.state_0.particle_q.numpy()
        direction = x[inside, :2] - x[hinge, :2]
        offset = x[edges, :2] - x[hinge, :2]
        if not np.all(np.sum(offset * direction, axis=1) > 0):
            return False
        if self.stage == 5:
            # The outer bend can overhang a rounded corner of the stack.
            # Both plies crossed in full, and the empty hands have cleared
            # the packet. There is no unturned edge left to scoop again.
            # Judge its final alignment and height after it settles.
            return True
        # Require a backing vertex below every sample of both plies,
        # within one local mesh spacing in the plane of the table.
        backing = cKDTree(x[support, :2])
        gap, nearest = backing.query(x[edges, :2])
        vertex = support[nearest]
        spacing = backing.query(x[vertex, :2], k=4)[0][:, -1]
        return np.all((gap <= spacing) & (x[edges, 2] > x[vertex, 2]))

    def _observe_end_grasp(self, progress):
        # Each hand must lift its own material and still have opposing jaw
        # contacts on that material as it reaches the far side of the crease.
        if self.frame % 3 or not 0.08 <= progress <= 1.0:
            return
        particles = self.state_0.particle_q.numpy()
        delivered = np.zeros(2, dtype=bool)
        for arm, patch in enumerate(self.grasp_patches):
            ids, _ = self._pinched_material(arm, patch)
            if len(ids) < 2:
                self.carry_misses[arm] += 1
                continue
            self.carry_misses[arm] = 0
            # A pinch through the pile can carry the intended edge and the
            # supporting torso together. Track any backing material actually
            # squeezed on both faces and lifted with this wrist.
            fixed, _ = self._pinched_material(arm, self.stationary_material)
            dragged = len(fixed) >= 2 and np.median(particles[fixed, 2] - self.baseline[fixed, 2]) > 0.006
            self.unintended_lifts[arm] = self.unintended_lifts[arm] + 1 if dragged else 0
            delta = np.array([np.median(particles[g] - self.baseline[g], axis=0) for g in self.grasp_edges[arm]])
            self.edge_lift[arm] |= delta[:, 2] > 0.006
            self.carry_lift[arm] = self.edge_lift[arm].all()
            travel = self.carry_travel[arm]
            delivered[arm] = np.all(delta[:, :2] @ travel >= 0.70 * (travel @ travel))
        self.carry_lost |= np.any(self.carry_misses >= 3) or np.any(self.unintended_lifts >= 3)
        if progress >= 0.90:
            # A loaded rim can still bow between the wrists or sit above the
            # pile. Judge the placement after opening and retracting.
            self.carried_edge = self.carry_lift.all() and delivered.all() and not self.carry_lost

    def _correct_landing(self, arm):
        ids, _ = self._pinched_material(arm, self.grasp_patches[arm])
        if len(ids):
            fold = self.end_fold
            travel = edge_travel(
                arm,
                self.state_0.particle_q.numpy(),
                self.end_registration,
                fold.grasp_centers,
                fold.across,
                fold.inward,
            )
            correction = np.clip(travel - fold.travel[arm], -0.052, 0.052)
            fold.travel[arm] += correction
            shift = correction * fold.inward
            self.carry_travel[arm] += shift
            self.place[arm, :2] += shift
            self.measured[arm] = True

    def _skip_frames(self, frames):
        self.skipped_frames += frames
        self.total_duration -= frames * self.frame_dt

    def _check_end_transport(self, elapsed, motion):
        if not self.ready_to_lift and elapsed >= motion.lift_time:
            loaded = all(len(edge) for hand in self.grasp_edges for edge in hand)
            for arm, patch in enumerate(self.grasp_patches):
                ids, _ = self._pinched_material(arm, patch)
                loaded &= len(ids) >= 2
            self.grip_loaded_frames = self.grip_loaded_frames + 1 if loaded else 0
            self.ready_to_lift = self.grip_loaded_frames >= 2
            if not self.ready_to_lift:
                self.grip_wait_frames += 1
                if self.grip_wait_frames >= 8:
                    self._start_grasp_recovery()
                else:
                    # Keep squeezing in place while the physical jaws take load.
                    self._skip_frames(-1)
                return True
        start, end = motion.carry_interval
        progress = (elapsed - start) / (end - start)
        self._observe_end_grasp(progress)
        if not self.carry_lost and (progress < 1.0 or self.carried_edge):
            return False
        self._start_grasp_recovery()
        return True

    def _start_grasp_recovery(self):
        self.verified_grasps[self.stage + 1] = False
        self.grasp_recovery = self.frame, self.positions.copy(), self.openings.copy()
        self.release_clear_frames = np.zeros(2, dtype=int)
        self.recovery_draw = np.zeros(2)
        self.recovery_rise = np.zeros(2)
        self.side_pivots = [None, None]

    def _unload_side_finger(self, arm, gap, loaded):
        """Turn an open, loaded finger upright about its actual fabric contact."""
        pivot = self.side_pivots[arm]
        rotation = self.rotations[arm]
        if pivot is None:
            if not loaded or gap < 0.024 or len(self._pinched_material(arm)[0]):
                return
            _, ids, _ = self._cloth_contacts(self.arms.finger_bodies[arm])
            wrist = wp.transform(*self.state_0.body_q.numpy()[self.arms.tip_bodies[arm]])
            fabric = np.median(self.state_0.particle_q.numpy()[np.unique(ids)], axis=0)
            local = wp.transform_point(wp.transform_inverse(wrist), wp.vec3(*fabric)) - self.arms.tip_offset
            center = self.positions[arm] + np.asarray(wp.quat_rotate(rotation, local))
            pivot = self.side_pivots[arm] = self.frame, rotation, local, center
        start, initial, local, center = pivot
        progress = min(1.0, (self.frame - start) / 32)
        upright = upright_grasp_rotation(initial)
        rotation = wp.quat_slerp(initial, upright, progress**2 * (3.0 - 2.0 * progress))
        self.rotations[arm] = rotation
        self.positions[arm] = center - np.asarray(wp.quat_rotate(rotation, local))
        if progress == 1.0 and loaded:
            # Relieve downward pressure first. If a single open finger is
            # still inside the tubular hem, slide it out through the open end
            # before lifting the wrist. Never pull up on the hooked layer.
            if self._upward_cloth_force(self.arms.finger_bodies[arm]) > 0.12:
                self.recovery_rise[arm] = min(0.042, self.recovery_rise[arm] + 0.039 * self.frame_dt)
            elif arm == self.side_fold.hem_arm and not len(self._pinched_material(arm)[0]):
                self.recovery_draw[arm] = min(0.034, self.recovery_draw[arm] + 0.055 * self.frame_dt)
        self.positions[arm, 1] -= self.recovery_draw[arm]

    def _recover_end_grasp(self):
        start, xyz, width = self.grasp_recovery
        elapsed = (self.frame - start) * self.frame_dt
        u = np.clip(elapsed / 0.4, 0.0, 1.0)
        u = u * u * (3.0 - 2.0 * u)
        previous_openings = self.openings
        self.openings = (1.0 - u) * width + u * 0.045
        racks = self.state_0.joint_q.numpy()[self.arms.finger_dofs]
        measured = racks[:, 0] - racks[:, 1]
        wrists = self.state_0.body_q.numpy()[self.arms.tip_bodies]
        gaps = np.maximum(self.openings, measured)
        self.positions[:] = xyz
        goal_height = np.maximum(0.092, xyz[:, 2] + 0.025)
        for arm, gap in enumerate(gaps):
            point = self.positions[arm]
            loaded = self._fingers_loaded(arm)
            if self.stage in (1, 2) and elapsed >= 0.4:
                self._unload_side_finger(arm, measured[arm], loaded)
            rotation = self.rotations[arm]
            clear = not loaded and measured[arm] > 0.024
            self.release_clear_frames[arm] = self.release_clear_frames[arm] + 1 if clear else 0
            # The open tubular hem can stay draped on a single oblique tine.
            # Lower and slide the open hand back along its approach to let
            # that material rest on the table before commanding a high retreat.
            outward = np.asarray(wp.quat_rotate(rotation, wp.vec3(0.0, 0.0, -1.0)))[:2]
            horizontal = np.linalg.norm(outward)
            if self.stage >= 3 and horizontal >= 0.4:
                if loaded and measured[arm] > 0.024 and not len(self._pinched_material(arm)[0]):
                    self.recovery_draw[arm] = min(0.050, self.recovery_draw[arm] + 0.060 * self.frame_dt)
                point[:2] += self.recovery_draw[arm] * outward / horizontal
                point[2] -= min(0.018, 0.55 * self.recovery_draw[arm])
            wrist = wp.transform(*wrists[arm])
            tcp_z = wp.transform_point(wrist, self.arms.tip_offset)[2]
            closed_floor = self.arms.pad_support(wrist.q, 0.0)[1]
            spread_floor = self.arms.pad_support(wrist.q, gap)[1]
            if spread_floor > closed_floor + 0.0001:
                # Opening an oblique rack lowers one stock finger. Raise
                # the wrist and pause the rack until the measured pose has
                # room for it. Keep the release command monotonic.
                point[2] = max(point[2], spread_floor + 0.004)
                fraction = np.clip((tcp_z - 0.0016 - closed_floor) / (spread_floor - closed_floor), 0.0, 1.0)
                self.openings[arm] = min(self.openings[arm], max(previous_openings[arm], fraction * gap))
            point[2] = max(point[2], self.arms.pad_support(rotation, gap)[1] + 0.00065)
            if self.release_clear_frames[arm] >= 3:
                self.recovery_rise[arm] += 0.096 * self.frame_dt
            point[2] = min(goal_height[arm], point[2] + self.recovery_rise[arm])
        if np.any(self.positions[:, 2] < goal_height) or np.any(self.release_clear_frames < 3):
            pivot_time = 0.0
            if self.stage in (1, 2) and any(pivot is not None for pivot in self.side_pivots):
                pivot_time = 32 * self.frame_dt
            if elapsed > 1.5 + pivot_time + np.max(goal_height - xyz[:, 2]) / 0.096:
                self.retreat_frame = self.frame
                self.failed_fold = self.stage + 2
                self.total_duration = self.sim_time
            return
        self.grasp_recovery = None
        failed_fold = self.stage + 2 if self.end_attempts[self.stage] >= 2 else None
        if self.stage in (1, 2):
            # The side grip can peel a cuff off the torso. Once both wrists
            # are clear, a second side grip would move the displaced sleeve
            # farther from its backing. Check the released material first.
            particles = self.state_0.particle_q.numpy()
            paired = np.array([self._cuff_still_paired(arm, particles) for arm in range(2)])
            self.verified_grasps[:2] &= paired
            displaced = np.flatnonzero(~paired)
            if displaced.size:
                failed_fold = int(displaced[0]) + 1
        if failed_fold is not None:
            self.retreat_frame = self.frame
            self.failed_fold = failed_fold
            self.total_duration = self.sim_time
            return
        start_time = 0.6 + self.cuff_duration + (self.stage - 1) * self.fold_duration
        start_frame = int(np.ceil(start_time * self.fps - 1.0e-8))
        # Advance physical time continuously while restarting the waypoint
        # clock. Plan the new purchase from the fabric where it actually fell.
        self._skip_frames(start_frame - (self.frame + 1 + self.skipped_frames))
        self._begin_fold(self.stage)

    def _cuff_still_paired(self, index, particles):
        # Later creases can turn the cuff and its supporting fabric together.
        # Check their separation without imposing the original stacking order.
        return self.sleeves.hands[index].plies_still_paired(particles)

    def _cuff_on_side(self, index, particles):
        # A curl can increase the 3D distance to the backing during the
        # lift. Guard against dropping a sleeve using the same clearance
        # as the rest of the stack. Score its placement after release.
        return self.sleeves.hands[index].plies_still_paired(particles, tolerance=0.028)

    def _cuff_enclosed(self, index, particles):
        """Check the actual layer order after the side has covered the sleeve."""
        # A sleeve can slide along the crease while staying entirely inside
        # the fold. Each point on the opening must have the fixed torso below
        # it and the correct side above it within one mesh spacing.
        rim = particles[self.cuff_rims[index]]
        across = (2 * index - 1) * self.pattern[:, 0]
        crease = abs(self.creases[index + 2][1]) * self.scale
        shoulder = abs(self.creases[index][1]) * self.scale
        torso = self.upper_panel & (np.abs(across) <= crease)
        flap = (across > crease) & (across < shoulder)
        for mask, direction in ((torso, -1), (flap, 1)):
            delta = particles[mask][None, :, :] - rim[:, None, :]
            height = direction * delta[:, :, 2]
            nearby = np.linalg.norm(delta[:, :, :2], axis=2) <= 0.005
            if not np.all(np.any(nearby & (height > 0.0) & (height <= self.max_packet_height), axis=1)):
                return False
        return True

    def _sides_transferred(self, particles):
        # A wrinkle at a corner can fail the local face-normal check even
        # with both plies on the torso. Regripping that corner through the
        # pile would also lift its backing. Do not mark it as verified.
        return (
            len(self.side_passes) == 2
            and not self.unconfirmed_shoulders
            and all(
                fold.lifted.all()
                and fold.delivered.all()
                and registration.gross_placed(particles)
                and registration.still_paired(particles)
                and (self._cuff_on_side(stage - 1, particles) or self._cuff_enclosed(stage - 1, particles))
                for stage, (fold, registration) in self.side_passes.items()
            )
            and not any(self._fingers_loaded(arm) for arm in range(2))
        )

    def _finish_sides(self, particles, remaining):
        # Recheck BOTH released sides after every action. A pull on the
        # second side can move material previously placed on the first.
        for stage, (_, registration) in self.side_passes.items():
            self.verified_grasps[stage + 1] = (
                stage not in self.unconfirmed_shoulders
                and registration.placed(particles)
                and self._cuff_still_paired(stage - 1, particles)
            )
        if self._sides_transferred(particles):
            self.side_verification_frame = self.frame + 1
            self._skip_frames(remaining)
            return
        pending = [
            stage
            for stage, (_, registration) in self.side_passes.items()
            if self.side_repairs[stage] < 2
            # A thumb can slide underneath a shoulder already on its
            # backing and peel the cuff out. A tilted local normal alone
            # does not justify another pickup of that stack.
            and (
                stage in self.unconfirmed_shoulders
                or not np.all(registration.shoulder_quality(particles)[:, 0] >= 0.75)
            )
        ]
        if pending:
            # Give each pending shoulder a turn before repeating a purchase.
            stage = min(pending, key=lambda candidate: (self.side_repairs[candidate], candidate))
            fold, registration = self.side_passes[stage]
            shoulder = SideShoulder(fold, registration, self.pattern, particles, self.positions, self.rotations)
            self.side_repairs[stage] += 1
            self.side_refinement = self.frame + 1, remaining, stage, shoulder
        else:
            # The hands have cleared the garment. Repeating an entire side
            # here would undo material that is already folded onto the torso.
            self.retreat_frame = self.frame
            # Both sides can pass the placement check while a finger
            # is still loaded. In that case the current release failed.
            missing = np.flatnonzero(~self.verified_grasps[2:4])
            self.failed_fold = 3 + int(missing[0]) if missing.size else self.stage + 2
            self.total_duration = self.sim_time

    def _targets(self):
        if self.retreat_frame is not None:
            return
        if self.grasp_recovery is not None:
            self._recover_end_grasp()
            return
        if self.side_refinement is not None:
            start, remaining, side, shoulder = self.side_refinement
            elapsed = (self.frame - start) * self.frame_dt
            particles = self.state_0.particle_q.numpy()
            if elapsed >= shoulder.grasp_duration and not shoulder.carried:
                self.side_refinement = None
                self.unconfirmed_shoulders.add(side)
                self._finish_sides(particles, remaining)
                return
            racks = self.state_0.joint_q.numpy()[self.arms.finger_dofs]
            self.positions, self.rotations, self.openings = shoulder.sample(
                elapsed,
                particles,
                self.state_0.body_q.numpy()[self.arms.tip_bodies],
                racks[:, 0] - racks[:, 1],
                self._pinched_material,
                self._cloth_contacts,
                self._upward_cloth_force,
            )
            # Correct this side from the released cloth without advancing the
            # nominal crease clock or resetting any physical state.
            self._skip_frames(-1)
            if shoulder.finished or elapsed >= shoulder.duration:
                self.side_refinement = None
                self.unconfirmed_shoulders.discard(side)
                self._finish_sides(particles, remaining)
            return
        t = self.frame * self.frame_dt - 0.6
        if not 0 <= t < self.total_duration:
            return
        t += self.skipped_frames * self.frame_dt
        if self.sleeves is None or self.stage == 0:
            if self.sleeves is None:
                lines = [self.scale * c for _, c, _ in self.creases[:2]]
                self.sleeves = SleeveFolds(
                    self.pattern,
                    self.cuff_rims,
                    self.side_seam,
                    self.upper_panel,
                    lines,
                    self.positions,
                    self.rotations,
                    self.openings,
                    self.arms.pad_support,
                )
                self.stage = 0
            particles = self.state_0.particle_q.numpy()
            if self.cuff_press is None:
                both_parked = all(self.sleeves.finished)
                rack_q = self.state_0.joint_q.numpy()[self.arms.finger_dofs]
                self.positions, self.rotations, self.openings = self.sleeves.sample(
                    t,
                    self.frame,
                    particles,
                    self._pinched_material,
                    rack_q[:, 0] - rack_q[:, 1],
                    self._clear_cuff_pose,
                    self._seating_finger,
                    self._tool_pose,
                )
                # Use the settled state after the final wrist command as the
                # starting state for the side fold. Either cuff can still slip
                # while the other hand finishes its last withdrawal step.
                if not both_parked or not all(self.sleeves.finished):
                    return
                self.verified_grasps[:2] = self.sleeves.placed
                # The second sleeve waits on the table during the first side
                # fold. Smooth it if the underside is still standing proud.
                hand = self.sleeves.hands[1]
                gap = np.linalg.norm(particles[hand.rim] - particles[hand.partners], axis=1)
                if self.verified_grasps[:2].all() and np.quantile(gap[~hand.upper_rim], 0.75) > 0.016:
                    self.cuff_press = CuffPress(hand, particles, self.arms.pad_support)
                    self.press_start = self.frame
            if self.cuff_press is not None:
                elapsed = (self.frame - self.press_start) * self.frame_dt
                if elapsed <= self.cuff_press.duration:
                    force = self._upward_cloth_force(self.arms.finger_bodies[self.cuff_press.arm])
                    self.cuff_press.sample(elapsed, force, self.positions, self.rotations, self.openings)
                    return
                self.verified_grasps[:2] &= [
                    hand._both_plies_placed(particles) and hand.plies_still_paired(particles)
                    for hand in self.sleeves.hands
                ]
            self.cuff_duration = self.frame * self.frame_dt - 0.6
            self.total_duration = self.cuff_duration + 5 * self.fold_duration
            for arm, hand in enumerate(self.sleeves.hands):
                # A slightly misaligned sleeve can already lie completely
                # on the torso. Keep its failed score, but avoid picking up
                # the backing in a second pinch through the stack.
                if self.verified_grasps[arm]:
                    continue
                if not hand.supported(particles) or self._clear_cuff_pose(arm, particles) is None:
                    self.failed_fold = arm + 1
                    self.retreat_frame = self.frame
                    self.total_duration = self.sim_time
                    return
        # Count integer frames at crease boundaries so a retry returns to the
        # same stage even when its start time has no exact binary representation.
        elapsed_frames = self.frame + self.skipped_frames - round((0.6 + self.cuff_duration) * self.fps)
        stage_frames = round(self.fold_duration * self.fps)
        stage = min(5, 1 + elapsed_frames // stage_frames)
        if stage != self.stage:
            if self.stage in (1, 2) and self.stage not in self.side_passes:
                self._start_grasp_recovery()
                return
            if self.stage == 2:
                particles = self.state_0.particle_q.numpy()
                if len(self.side_passes) != 2:
                    self._start_grasp_recovery()
                    return
                if not self._sides_transferred(particles):
                    self._finish_sides(particles, 0)
                    return
            if self.stage == 4:
                if not self.collar.retracted or not self._end_transferred():
                    self._start_grasp_recovery()
                    return
                self.verified_grasps[self.stage + 1] = self._end_edge_placed()
            self._begin_fold(stage)
        local = (elapsed_frames - (stage - 1) * stage_frames) * self.frame_dt
        if stage in (1, 2):
            particles = self.state_0.particle_q.numpy()
            poses = self.state_0.body_q.numpy()
            self.side_fold.check_grasps(local, self._pinched_material, particles, poses)
            if self.side_fold.grips_confirmed and self.side_fold.release is None:
                # During the roll the free cuff can bow away from its backing
                # and come back down as the seam lands. The other cuff stays
                # on the table and should never move with this hand.
                paired = [self._cuff_on_side(arm, particles) for arm in range(2)]
                self.cuff_slip_frames = np.where(paired, 0, self.cuff_slip_frames + 1)
            moving = stage - 1
            slipped = self.cuff_slip_frames[moving] >= self.fps or self.cuff_slip_frames[1 - moving] >= round(
                0.4 * self.fps
            )
            if self.side_fold.missed_grasp or slipped:
                self._start_grasp_recovery()
                return
            if self.side_fold.waiting_for_grasp:
                # Continue the contact solve at the closed pose while checking
                # both purchases. Keep the transfer waypoint clock at the table.
                self._skip_frames(-1)
            wrists = poses[self.arms.tip_bodies]
            racks = self.state_0.joint_q.numpy()[self.arms.finger_dofs]
            self.positions, self.rotations, self.openings = self.side_fold.sample(
                local, particles, wrists, racks[:, 0] - racks[:, 1], self._pinched_material, self._cloth_contacts
            )
            if self.side_fold.finished:
                transported = self.side_fold.lifted.all() and self.side_fold.delivered.all()
                remaining = round((self.fold_duration - local) * self.fps)
                if not transported or not self.side_registration.gross_placed(particles):
                    self._start_grasp_recovery()
                    return
                self.side_passes[stage] = self.side_fold, self.side_registration
                self.verified_grasps[stage + 1] = self.side_registration.placed(particles) and self._cuff_still_paired(
                    stage - 1, particles
                )
                if stage == 1:
                    self._skip_frames(remaining)
                else:
                    self._finish_sides(particles, remaining)
            return
        if stage in (3, 5):
            start, _ = self.end_fold.carry_interval
            if self._check_end_transport(local, self.end_fold):
                return
            if start - 0.12 <= local < start + 0.12:
                for arm in range(2):
                    if not self.measured[arm]:
                        self._correct_landing(arm)
            if self.end_fold.seat is None:
                if local >= self.end_fold.seat_interval[0]:
                    self.end_fold.register_seat(self.state_0.particle_q.numpy(), self.end_registration)
            racks = self.state_0.joint_q.numpy()[self.arms.finger_dofs]
            openings = np.maximum(0.0, racks[:, 0] - racks[:, 1])
            self.positions, self.rotations, self.openings = self.end_fold.sample(
                local, openings, self._held_end_material, self._fingers_loaded
            )
            if local >= self.end_fold.duration and not self.end_fold.finished:
                # A loaded finger can clear late. Allow the full withdrawal
                # stroke once both hands have started moving away.
                released = np.all(self.end_fold.release.withdraw_time > 0.0)
                deadline = self.end_fold.duration + (1.25 if released else 0.60)
                if not self.end_fold.retracted and local < deadline:
                    return
                if not self.end_fold.retracted or not self._end_transferred():
                    self._start_grasp_recovery()
                    return
                self.verified_grasps[stage + 1] = self._end_edge_placed()
                self.end_fold.finished = True
                self._skip_frames(round((self.fold_duration - local) * self.fps))
            return
        if local < self.transit_schedule[-1]:
            self._collar_transit(local)
            return
        elapsed = local - self.transit_schedule[-1]
        if self._check_end_transport(elapsed, self.collar):
            return
        if elapsed >= self.collar.duration and (not self.collar.retracted or not self._end_transferred()):
            self._start_grasp_recovery()
            return
        racks = self.state_0.joint_q.numpy()[self.arms.finger_dofs]
        self.positions, self.rotations, self.openings = self.collar.sample(
            elapsed, self._held_end_material, self.state_0.particle_q, racks[:, 0] - racks[:, 1], self._fingers_loaded
        )

    def _collar_transit(self, elapsed):
        """Move the open wrists to the shoulder hover poses in separated lanes."""
        high = self.collar.high_positions
        separated = self.previous.copy()
        separated[:, 0] = (-0.145, 0.145)
        separated[:, 2] = 0.080
        queued = separated.copy()
        queued[:, 1] = high[:, 1]
        if self.previous[1, 0] - self.previous[0, 0] > 0.075:
            queued[0, 0] = min(-0.105, self.previous[0, 0], high[0, 0] - 0.025)
            queued[1, 0] = max(0.105, self.previous[1, 0], high[1, 0] + 0.025)
            points = (self.previous, queued, high)
            times = (0.0, *self.transit_schedule[1:])
        else:
            points = (self.previous, separated, queued, high)
            times = (0.0, *self.transit_schedule)

        leg = min(len(times) - 2, int(np.searchsorted(times[1:], elapsed, side="right")))
        travel = np.clip((elapsed - times[leg]) / (times[leg + 1] - times[leg]), 0.0, 1.0)
        travel = travel * travel * (3.0 - 2.0 * travel)
        self.positions[:] = (1.0 - travel) * points[leg] + travel * points[leg + 1]
        self.openings[:] = self.collar.opening

        direction = self.pattern_rotation[:, 1]
        axis = np.argmax(np.abs(direction))
        progress = np.clip(elapsed / times[-1], 0.0, 1.0)
        progress = progress * progress * (3.0 - 2.0 * progress)
        blend = np.clip((elapsed - times[-2]) / (times[-1] - times[-2]), 0.0, 1.0)
        down = np.array([0.0, 0.0, -1.0])
        tilt = np.deg2rad(17.0)
        for arm in range(2):
            # Use the same symmetric-jaw wrist branch throughout the approach,
            # then match the orientation used to lower the open fingers.
            closing = np.r_[direction, 0.0]
            if closing[axis] * (1 - 2 * arm) < 0.0:
                closing = -closing
            radial = self.positions[arm, :2] - self.arms.base_xy[arm]
            radial /= max(1.0e-6, np.linalg.norm(radial))
            tilted = np.r_[radial * np.sin(tilt), 0.0] + down * np.cos(tilt)
            amount = np.clip((self.positions[arm, 2] - 0.021) / 0.045, 0.0, 1.0)
            orientation = tool_rotation((1.0 - amount) * down + amount * tilted, closing)
            orientation = wp.quat_slerp(self.previous_rotations[arm], orientation, float(progress))
            self.rotations[arm] = wp.quat_slerp(orientation, self.collar.hover_rotations[arm], float(blend))

    def _simulate(self):
        self.arms.solve(self.state_0, self.control, self.frame_dt)
        self.solver.rebuild_bvh(self.state_0)
        for substep in range(self.substeps):
            self.state_0.clear_forces()
            self.viewer.apply_forces(self.state_0)
            self.arms.apply_gripper_control(self.state_0, self.control)
            self.pipeline.collide(self.state_0, self.contacts)
            self.solver.step(
                self.state_0,
                self.state_1,
                self.control,
                self.contacts,
                self.frame_dt / self.substeps,
                observables=self.observables if substep == self.substeps - 1 else None,
            )
            self.state_0, self.state_1 = self.state_1, self.state_0

    def _guard_transport(self):
        if (
            self.stage in (1, 2)
            and self.grasp_recovery is None
            and self.side_refinement is None
            and self.side_fold.grips_confirmed
        ):
            self.positions, deficit = self.backing_guard.clear_transport(
                self.arms, self.state_0, self.positions, self.rotations, self.frame_dt
            )
            if deficit > 0.0001:
                # Release at the achieved grip if the requested transport pose
                # still intersects the backing after the IK clearance checks.
                wrists = [wp.transform(*pose) for pose in self.state_0.body_q.numpy()[self.arms.tip_bodies]]
                self.positions = np.array([wp.transform_point(wrist, self.arms.tip_offset) for wrist in wrists])
                self.rotations = [wrist.q for wrist in wrists]
                self._start_grasp_recovery()
            elif self.side_fold.release is None:
                self.side_fold.positions = self.positions.copy()

    def step(self):
        self._targets()
        self._guard_transport()
        self.arms.set_targets(self.positions, self.rotations, self.openings)
        if self.graph is None:
            self._simulate()
        else:
            wp.capture_launch(self.graph)
        self.frame += 1
        self.sim_time = self.frame * self.frame_dt
        if self.run_to_completion:
            # A physical regrasp extends the sequence. Successful proof lifts
            # skip unused waypoints and shorten it. Leave time to observe release.
            self.viewer.num_frames = round((self.total_duration + 2.0) * self.fps)

    def gui(self, ui):
        stages = ("Sleeves", "Left side", "Right side", "Hem", "Collar", "Final fold")
        if self.failed_fold is not None:
            ui.text(f"Stopped on fold {self.failed_fold}")
        elif self.stage < 0:
            ui.text("Settling on the table")
        elif self.sim_time >= self.total_duration:
            ui.text("Settling after release")
        else:
            ui.text(stages[self.stage])
            if self.stage == 0:
                for name, hand in zip(("Left", "Right"), self.sleeves.hands, strict=True):
                    ui.text(f"{name} hand — {hand.phase} (attempt {hand.attempt})")
            elif self.grasp_recovery is not None:
                ui.text("Releasing before retry")
        ui.text(f"{self.verified_grasps.sum()} of 7 placements verified")

    def render(self):
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state_0)
        self.viewer.end_frame()

    def _test_released_folds(self):
        positions = self.state_0.particle_q.numpy()
        for index, name in enumerate(("left", "right")):
            pending = index + 1 in self.side_passes and not self.verified_grasps[index + 2]
            if self.verified_grasps[index] and not pending and not self._cuff_still_paired(index, positions):
                raise AssertionError(f"The {name} cuff slipped out of the fold at frame {self.frame}.")
            if not self.verified_grasps[index + 2]:
                continue
            # A gross pass remains pending during work on the opposite
            # side. A completed side must retain all three sampled regions
            # on both original plies. Later end folds turn the whole stack.
            _, registration = self.side_passes[index + 1]
            correct = registration.placed(positions) if self.stage <= 2 else registration.still_paired(positions)
            if not correct:
                raise AssertionError(f"The {name} side lost its original two-ply registration at frame {self.frame}.")

    def _test_arm_clearance(self):
        """Measure inter-arm collision witnesses at the solved poses of the stock links."""
        count = min(int(self.contacts.rigid_contact_count.numpy()[0]), self.contacts.rigid_contact_max)
        shapes = [getattr(self.contacts, f"rigid_contact_shape{i}")[:count].numpy() for i in (0, 1)]
        first, second = (self.shape_arms[ids] for ids in shapes)
        inter_arm = ((first == "piper_0") & (second == "piper_1")) | ((first == "piper_1") & (second == "piper_0"))
        if not inter_arm.any():
            return
        poses = self.state_0.body_q.numpy()
        points = []
        for i, ids in enumerate(shapes):
            pose = poses[self.shape_bodies[ids[inter_arm]]]
            local = getattr(self.contacts, f"rigid_contact_point{i}")[:count].numpy()[inter_arm]
            points.append(pose[:, :3] + Rotation.from_quat(pose[:, 3:]).apply(local))
        normal = self.contacts.rigid_contact_normal[:count].numpy()[inter_arm]
        separation = np.einsum("ij,ij->i", points[1] - points[0], normal)
        closest = np.argmin(separation)
        if separation[closest] < -0.0002:
            a, b = (self.model.shape_label[ids[inter_arm][closest]] for ids in shapes)
            depth = -1000 * separation[closest]
            raise AssertionError(f"{a} and {b} overlap by {depth:.2f} mm at frame {self.frame}.")

    def test_post_step(self):
        self._test_arm_clearance()
        poses = self.state_0.body_q.numpy()
        for hand in range(len(self.arms.tip_bodies)):
            height = self.arms.lowest_point(hand, poses)
            if height < -1.0e-5:
                raise AssertionError(
                    f"PiPER {hand + 1} penetrated the table by {-height * 1000:.2f} mm at frame {self.frame}."
                )
        if self.sleeves is not None and all(self.sleeves.finished):
            end = 0.6 + self.cuff_duration
            released = self.frame == self.side_verification_frame
            for offset in range(6):
                if self.frame + self.skipped_frames == round((end + offset * self.fold_duration) * self.fps):
                    released = True
                    if offset >= 3 and self.stage == offset and not self._end_edge_placed():
                        raise AssertionError(f"The two plies of fold {offset + 2} lost registration after release.")
            if released:
                self._test_released_folds()
        if self.frame % 12:
            return
        for i, wrist in enumerate(self.arms.tip_bodies):
            tip = wp.transform_point(wp.transform(*poses[wrist]), self.arms.tip_offset)
            # At zero opening the two stock rack origins coincide along
            # the closing axis. Measure the solved bodies after contact.
            first, second = self.arms.finger_bodies[i]
            across = wp.quat_rotate(wp.quat(*poses[wrist, 3:]), wp.vec3(0, 1, 0))
            aperture = np.dot(poses[second, :3] - poses[first, :3], np.asarray(across))
            if aperture < -0.00005:
                raise AssertionError(f"PiPER {i + 1} closed past its mechanical stop at frame {self.frame}.")
            if self.openings[i] < 0.004:
                # A joint-limited wrist can reach the TCP with its jaws too
                # steep to get under the edge. Check the actual jaw orientation.
                cosine = min(1.0, abs(float(np.dot(poses[wrist, 3:], self.rotations[i]))))
                if 2.0 * np.arccos(cosine) > np.radians(18.0):
                    raise AssertionError(f"PiPER {i + 1} missed its grasp orientation at frame {self.frame}.")
            if np.linalg.norm(np.asarray(tip) - self.positions[i]) > 0.035:
                raise AssertionError(f"PiPER {i + 1} lost its workspace trajectory at frame {self.frame}.")
        links = np.setdiff1d(np.arange(self.model.body_count), self.arms.finger_bodies)
        bodies, _, _ = self._cloth_contacts(links)
        if len(bodies):
            raise AssertionError(
                f"An arm link touched the shirt at frame {self.frame}: {self.model.body_label[bodies[0]]}."
            )

    def test_final(self):
        positions = self.state_0.particle_q.numpy()
        if not np.isfinite(positions).all():
            raise AssertionError("The T-shirt has nonfinite particle positions.")
        table = self.model.shape_label.index("table")
        pose = wp.transform(*self.model.shape_transform.numpy()[table])
        axes = np.asarray(wp.quat_to_matrix(pose.q)).reshape(3, 3)
        local = (positions - np.asarray(pose.p)) @ axes
        extents = self.model.shape_scale.numpy()[table]
        initial = (self.pattern - np.asarray(pose.p)) @ axes
        if np.any(np.abs(initial[:, :2]) > extents[:2]) or np.any(initial[:, 2] < extents[2]):
            raise AssertionError("The entire T-shirt must start on top of the table.")
        if np.any(np.all(np.abs(local) < extents - 0.003, axis=1)):
            raise AssertionError("The T-shirt penetrated the table block.")
        if self.failed_fold is not None:
            if self.stage >= 1 and self.failed_fold in (1, 2):
                side = "left" if self.failed_fold == 1 else "right"
                raise AssertionError(f"The released {side} cuff slipped off its backing during the side fold.")
            raise AssertionError(
                f"The grippers could not carry and register the intended material on fold {self.failed_fold}."
            )
        if self.sleeves is not None:
            # At five seconds both cuffs should have traveled most of the
            # way to their destinations under load. This also checks the
            # short test before the delayed release and placement checks.
            for cuff, hand in enumerate(self.sleeves.hands):
                if self.sim_time >= 5.0 and not hand.carried_cuff:
                    raise AssertionError(f"PiPER {cuff + 1} did not lift and carry its cuff between the jaws.")
                if hand.finished and not hand.placed:
                    raise AssertionError(f"PiPER {cuff + 1} did not carry and place its cuff on the torso.")
        if self.sim_time < self.total_duration + 1:
            return
        if np.any(np.abs(local[:, :2]) > extents[:2]) or np.min(local[:, 2]) < extents[2] - 0.003:
            raise AssertionError("The released packet must rest on top of the table.")
        if not self.verified_grasps.all():
            missing = np.flatnonzero(~self.verified_grasps) + 1
            raise AssertionError(f"Pickup or placement missed its target on folds {missing.tolist()}.")
        # Compare the material with the pattern after its seven intended crease
        # reflections. Measure relative to the unchanged bottom layer to allow
        # the whole packet to translate and rotate.
        folded = self.pattern[:, :2].copy()
        # The free upper panel begins above the lower panel; shoulder and
        # side stitches are shared vertices. Reflections reverse layer order.
        layer = self.upper_panel.astype(int)
        for axis, pattern_crease, sign in self.creases:
            crease = pattern_crease * self.scale
            moving = sign * (folded[:, axis] - crease) > 0
            folded[moving, axis] = 2 * crease - folded[moving, axis]
            layer[moving] = 2 * layer.max() + 1 - layer[moving]
        ordered = []
        base_ids = np.flatnonzero(layer == 0)
        for point in np.array([[-0.025, 0.015], [0.025, 0.015], [-0.025, 0.035], [0.025, 0.035]]) * self.scale:
            anchor = base_ids[np.argmin(np.linalg.norm(folded[base_ids] - point, axis=1))]
            distance = np.linalg.norm(folded - folded[anchor], axis=1)
            column = distance < 0.0025 * self.scale
            error = np.abs(np.linalg.norm(positions[:, :2] - positions[anchor, :2], axis=1) - distance)
            if np.quantile(error, 0.95) > 0.015 * self.scale or error.max() > 0.030 * self.scale:
                raise AssertionError(f"Fabric is out of place around folded pattern point {point}.")
            heights = [np.median(positions[column & (layer == k), 2]) for k in np.unique(layer[column])]
            ordered.extend(np.diff(heights) > 0)
        if not ordered or np.mean(ordered) < 0.75 or np.ptp(positions[:, 2]) > self.max_packet_height:
            raise AssertionError("The released T-shirt must lie in a flat, ordered stack.")
        count = min(int(self.contacts.soft_contact_count.numpy()[0]), self.contacts.soft_contact_max)
        if count and np.any(self.model.shape_body.numpy()[self.contacts.soft_contact_shape[:count].numpy()] >= 0):
            raise AssertionError("Both hands must clear the released shirt.")


if __name__ == "__main__":
    viewer, args = newton.examples.init(Example.create_parser())
    newton.examples.run(Example(viewer, args), args)
