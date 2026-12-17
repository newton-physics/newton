# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check the released longitudinal fold against the material of the original shirt."""

import numpy as np
import warp as wp
from scipy.spatial import cKDTree

from newton.examples.cloth._piper import ramp, tool_rotation, upright_grasp_rotation


class SideRegistration:
    """Track the hem, underarm and shoulder against their intended backing on each ply."""

    def __init__(self, pattern, upper_panel, triangles, crease, side):
        # Exclude points next to the crease, which are close to their expected
        # positions even if the entire flap is left unfolded.
        distance = side * pattern[:, 0]
        distal = (distance > 0.086) & (distance < 0.119)
        height = pattern[:, 1]
        torso = np.flatnonzero(upper_panel & (np.abs(pattern[:, 0]) <= abs(crease)))
        reflected = pattern[:, :2].copy()
        reflected[:, 0] = 2.0 * crease - reflected[:, 0]
        self.backing = torso[cKDTree(pattern[torso, :2]).query(reflected)[1]]

        self.triangles = triangles
        faces = pattern[triangles]
        normal = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])
        self.initial_sign = np.sign(normal[:, 2])
        horizontal = np.abs(normal[:, 2]) > 0.5 * np.linalg.norm(normal, axis=1)
        self.patches = []
        for low, high in ((-0.157, -0.116), (-0.025, 0.050), (0.081, 0.139)):
            strip = distal & (height > low) & (height < high)
            for ply in (upper_panel, ~upper_panel):
                mask = strip & ply
                self.patches.append((np.flatnonzero(mask), np.flatnonzero(horizontal & (mask[triangles].sum(1) >= 2))))

        # Follow a strip of material from the crease to the underarm on
        # each ply. A local wrinkle can tilt individual faces past vertical
        # even when the entire strip has turned over.
        self.underarm = []
        for points, _ in self.patches[2:4]:
            near = np.flatnonzero(
                (upper_panel == upper_panel[points[0]])
                & (distance > abs(crease) + 0.004)
                & (distance < abs(crease) + 0.017)
            )
            targets = pattern[points, :2].copy()
            targets[:, 0] = crease + side * 0.008
            inside = near[cKDTree(pattern[near, :2]).query(targets)[1]]
            length_sq = np.sum((pattern[points, :2] - pattern[inside, :2]) ** 2, axis=1)
            self.underarm.append((points, inside, length_sq))

    def _underarm_turned(self, particles):
        # Compare to the reflected strip on the torso in its current pose.
        # Translation of a flat flap has the opposite sign. A collapsed
        # strip has near-zero projection and cannot count as a turnover.
        for outer, inner, length_sq in self.underarm:
            span = particles[outer, :2] - particles[inner, :2]
            target = particles[self.backing[outer], :2] - particles[self.backing[inner], :2]
            if np.mean(np.sum(span * target, axis=1) > 0.25 * length_sq) < 0.90:
                return False
        return True

    def placed(self, particles):
        """Require registration and physical turnover in every sampled region of both plies."""
        return bool(np.all(self._quality(particles, self.patches) >= (0.75, 0.70)))

    def still_paired(self, particles):
        """Check proximity on both plies after a later crease has rotated the whole stack."""
        return all(
            np.mean(np.linalg.norm(particles[points] - particles[self.backing[points]], axis=1) <= 0.028) >= 0.75
            for points, _ in self.patches
        )

    def gross_placed(self, particles):
        """Check that both hem and underarm plies actually moved onto the torso."""
        hem_and_underarm = self._quality(particles, self.patches[:4], tolerance=0.036)
        # A side can have a tucked shoulder or partly rolled hem. Preserve it
        # for repair once the other side supports the torso. Sliding the whole
        # side flat is insufficient: the underarm must actually be overturned.
        return (
            np.all(hem_and_underarm[:, 0] >= 0.65)
            and np.all(hem_and_underarm[:2, 1] >= 0.30)
            and self._underarm_turned(particles)
        )

    def shoulder_quality(self, particles):
        """Return the registered and turned fractions of each original shoulder ply."""
        return self._quality(particles, self.patches[-2:])

    def _quality(self, particles, patches, tolerance=0.022):
        result = []
        for points, faces in patches:
            gap = particles[points] - particles[self.backing[points]]
            # A hanging loop can align in an overhead view while remaining
            # well above the torso. Check the released plies in three dimensions.
            registered = (np.linalg.norm(gap, axis=1) <= tolerance) & (gap[:, 2] >= -0.0012)
            positions = particles[self.triangles[faces]]
            normals = np.cross(positions[:, 1] - positions[:, 0], positions[:, 2] - positions[:, 0])
            turned = -self.initial_sign[faces] * normals[:, 2] > 0.5 * np.linalg.norm(normals, axis=1)
            result.append((np.mean(registered), np.mean(turned)))
        return np.array(result)


class SideRelease:
    """Relax each stock clamp above the backing pile, then extract its empty fingers."""

    def __init__(self, arms, wrists, openings, pinched, particles, backing, upper_arm):
        self.arms = arms
        self.upper_arm = upper_arm
        self.start = [wp.quat(*pose[3:]) for pose in wrists]
        self.tcp = np.array(
            [
                pose[:3] + np.asarray(wp.quat_rotate(rotation, arms.tip_offset))
                for pose, rotation in zip(wrists, self.start, strict=True)
            ]
        )
        self.pivot = []
        self.height = []
        for hand in range(2):
            ids, local = pinched(hand)
            self.pivot.append(wp.vec3(*np.median(local, axis=0)) if len(ids) else wp.vec3(0, 0, 0.007))
            near = np.linalg.norm(particles[:, :2] - self.tcp[hand, :2], axis=1) < 0.018
            support = particles[near & backing, 2]
            self.height.append(float(np.quantile(support, 0.72)) if len(support) else 0.002)
        self.free_gap = np.clip(openings + 0.006, 0.008, 0.023)
        self.extra = np.zeros(2)
        self.quiet = [0, 0]
        self.proof = [None, None]
        self.lift = [None, None]
        self.open = [None, None]

    def sample(self, hand, time, upright, opening, pinched, cloth_contacts):
        rotation = wp.quat_slerp(self.start[hand], upright, float(ramp(time, 0, 0.53)))
        pivot = self.pivot[hand]
        position = (
            self.tcp[hand]
            + np.asarray(wp.quat_rotate(self.start[hand], pivot))
            - np.asarray(wp.quat_rotate(rotation, pivot))
        )
        # Rotating about the original material keeps the load on the same
        # part of the pad. Seat the jaw against the actual backing height.
        floor = self.arms.pad_support(rotation, max(0.00005, opening))[1] + self.height[hand] + 0.003
        position[2] += max(0.0, floor - self.tcp[hand, 2]) * ramp(time, 0, 0.45)
        position[2] = max(position[2], floor - 0.0015 * (1 - ramp(time, 0, 0.30)))
        width = 0.00005
        if time < 0.53:
            return position, rotation, width
        elapsed = time - 0.53
        ids, _ = pinched(hand)
        _, touching, normals = cloth_contacts(self.arms.finger_bodies[hand])
        supports = np.any(normals[:, 2] > 0.22)
        if elapsed > 0.21 and (len(ids) or supports):
            self.extra[hand] = min(0.015, self.extra[hand] + 0.000225)
        width += (self.free_gap[hand] - width) * ramp(elapsed, 0, 0.26) + self.extra[hand]
        self.quiet[hand] = self.quiet[hand] + 1 if not len(ids) and not supports else 0
        if self.proof[hand] is None and ((self.quiet[hand] >= 3 and elapsed > 0.15) or elapsed > 0.65):
            self.proof[hand] = time
        if self.proof[hand] is None:
            return position, rotation, width
        dt = time - self.proof[hand]
        position[2] += 0.004 * ramp(dt, 0, 0.22)
        if dt > 0.15 and not supports and not len(ids) and self.lift[hand] is None:
            self.lift[hand] = time
        if self.lift[hand] is None and dt > 0.30:
            position[1] += (1 if hand == self.upper_arm else -1) * 0.019 * ramp(dt, 0.30, 0.85)
        if self.lift[hand] is not None:
            position[2] += 0.070 * ramp(time, self.lift[hand], self.lift[hand] + 0.63)
            if time > self.lift[hand] + 0.30 and not len(touching) and self.open[hand] is None:
                self.open[hand] = time
        if self.open[hand] is not None:
            width += (0.046 - width) * ramp(time, self.open[hand], self.open[hand] + 0.30)
        return position, rotation, width

    def finished(self, time):
        return all(self.open[i] is not None and time >= max(self.open[i] + 0.30, self.lift[i] + 0.63) for i in range(2))


def _exposed_stitch(particles, tree, candidates, clearance):
    neighbors = tree.query_ball_point(particles[candidates, :2], 0.006)
    cover = np.array([particles[ids, 2].max() for ids in neighbors]) - particles[candidates, 2]
    exposed = candidates[cover <= max(clearance, cover.min() + 0.0003)]
    return exposed[np.argmax(particles[exposed, 2])]


class SideFold:
    """Fold a side inward by lifting two exposed sections of its sewn edge."""

    def __init__(
        self, pattern, particles, seam, hem, cuff, upper, side, crease, axes, origin, previous, rotations, arms
    ):
        self.side = side
        self.arms = arms
        self.previous = previous.copy()
        self.previous_rotations = rotations.copy()
        across = side * pattern[:, 0]
        self.upper_panel = upper
        self.pattern_xy = pattern[:, :2]
        guide = pattern[:, :2].copy()
        for line in (side * 0.120, crease):
            moving = side * (guide[:, 0] - line) > 0
            guide[moving, 0] = 2.0 * line - guide[moving, 0]
        self.moving_material = moving
        self.upper_arm = int(side > 0)
        self.hem_arm = 1 - self.upper_arm
        self.axis = axes[:, 0]
        self.inward = -side * self.axis
        self.sites = np.empty((2, 2))
        self.material = []
        tree = cKDTree(particles[:, :2])
        self.seams = []
        self.seam_trees = []
        self.grasped_plies = [None, None]
        clear_pickups = True
        self.lower_shoulder = False
        # Pick the sewn shoulder and the corner where the side seam meets
        # the open hem. Both are raised above the supporting table.
        cuff_tree = cKDTree(particles[cuff, :2])
        # The right shoulder is more tucked under the sleeve in the original
        # tabletop pose. Start on its outer shoulder seam, clear of the cuff.
        shoulder_min = 0.113 if side < 0 else 0.129
        for hand in range(2):
            low, high = (shoulder_min, 0.148) if hand == self.upper_arm else (-0.165, -0.148)
            left, right = (0.105, 0.120) if hand == self.upper_arm else (0.085, 0.126)
            seam_points = seam & moving & (across > left) & (across < right)
            choices = np.flatnonzero(seam_points & (pattern[:, 1] > low) & (pattern[:, 1] < high))
            if hand == self.hem_arm:
                choices = np.intersect1d(choices, hem)
            clear = cuff_tree.query(particles[choices, :2])[0] > 0.024
            clear_pickups &= bool(clear.any())
            cover = 0.0012 if hand == self.upper_arm else 0.0024
            index = _exposed_stitch(particles, tree, choices[clear] if clear.any() else choices, cover)
            if hand == self.upper_arm and side > 0 and particles[index, 2] < 0.00625:
                # A flattened shoulder does not reach between the closing
                # faces. Look along the same seam for an exposed ridge.
                candidates = np.flatnonzero(
                    seam
                    & moving
                    & (across > 0.105)
                    & (across < 0.128)
                    & (pattern[:, 1] > 0.118)
                    & (pattern[:, 1] < 0.125)
                )
                candidates = candidates[cuff_tree.query(particles[candidates, :2])[0] > 0.024]
                if len(candidates):
                    raised = _exposed_stitch(particles, tree, candidates, cover)
                    if particles[raised, 2] > particles[index, 2]:
                        index = raised
                        self.lower_shoulder = True
            self.sites[hand] = particles[index, :2]
            if hand == self.upper_arm:
                patch = moving & (across > 0.067) & (across < 0.125) & (pattern[:, 1] > 0.096)
                if self.lower_shoulder:
                    # The alternate seam extends into the sleeve. Follow the
                    # two actual plies around this stitch, not a strip ending
                    # above it in the original pattern.
                    patch = moving & (np.linalg.norm(pattern[:, :2] - pattern[index, :2], axis=1) < 0.022)
            else:
                # The shallow scoop reaches farther along the open hem than
                # the vertical pinch. Both must enclose the corner stitch.
                patch = moving & (
                    np.linalg.norm(pattern[:, :2] - pattern[index, :2], axis=1) < (0.030 if side < 0 else 0.039)
                )
            self.material.append(patch)
            stitches = np.flatnonzero(seam & patch)
            self.seams.append(stitches)
            self.seam_trees.append(cKDTree(self.pattern_xy[stitches]))
        # The left corner has a raised ridge. Straddle it obliquely. The
        # flatter right corner needs an approach from outside the shirt.
        if side < 0:
            yaw = np.deg2rad(14.0)
            closing = np.r_[np.cos(yaw) * self.inward + np.sin(yaw) * axes[:, 1], 0.0]
            candidates = (tool_rotation((0, 0, -1), closing), tool_rotation((0, 0, -1), -closing))
            self.edge_rotation = max(candidates, key=lambda q: abs(np.dot(q, rotations[self.hem_arm])))
            self.hem_center = self.sites[self.hem_arm] + 0.0015 * self.inward + 0.0025 * axes[:, 1]
            self.toe_height, self.closure_lift = 0.0009, 0.0016
        else:
            self.toe_height, self.closure_lift = 0.00095, 0.0036 if self.lower_shoulder else 0.003
        self.landing = self.sites + 2.0 * np.outer(crease - (self.sites - origin) @ self.axis, self.axis)
        self.grasp_centers = self.sites.copy()
        self.grasp_frames = 0
        self.lost_grasp_frames = np.zeros(2, dtype=int)
        self.grasp_wait = 0
        self.grips_confirmed = False
        self.waiting_for_grasp = False
        self.missed_grasp = not clear_pickups
        stationary = np.flatnonzero(upper & (np.abs(pattern[:, 0]) < 0.063))
        self.backing = stationary[cKDTree(pattern[stationary, :2]).query(guide)[1]]
        span = (across > 0.087) & (across < 0.124) & upper
        self.strips = [
            np.flatnonzero(
                span
                & (
                    (pattern[:, 1] > 0.005) & (pattern[:, 1] < 0.140)
                    if i == self.upper_arm
                    else (pattern[:, 1] > -0.157) & (pattern[:, 1] < -0.015)
                )
            )
            for i in range(2)
        ]
        self.upright = [upright_grasp_rotation(rotation) for rotation in self.previous_rotations]
        self.tracked = [None, None]
        self.adjustment = np.zeros((2, 3))
        self.bias = np.zeros((2, 2))
        self.positions = previous.copy()
        self.rotations = rotations.copy()
        self.release = None
        self.backing_material = across < 0.068
        self.lifted = np.zeros(2, dtype=bool)
        self.delivered = np.zeros(2, dtype=bool)
        self.baseline = particles.copy()
        self.finished = False

    def _motion_time(self, local):
        if self.side > 0:
            return local * 1.04 / 1.58 if local < 1.58 else local - 0.54
        return local

    def _enclosed_stitches(self, hand, ids, particles, poses):
        neighbors = self.seam_trees[hand].query_ball_point(self.pattern_xy[ids], r=0.004)
        candidates = [index for group in neighbors for index in group]
        if not candidates:
            return np.empty(0, dtype=int)
        stitches = self.seams[hand][np.unique(candidates)]
        return stitches[self.arms.between_finger_surfaces(hand, particles[stitches], poses)]

    def _has_purchase(self, hand, ids, particles, poses):
        if len(ids) < 2:
            return False
        upper = self.upper_panel[ids]
        return bool(np.any(upper) and np.any(~upper) and self._enclosed_stitches(hand, ids, particles, poses).size)

    def _retains_plies(self, hand, ids, particles, poses, stitched):
        """Check whether the originally pinched plies still follow a compressively loaded wrist."""
        if len(ids) < 2:
            return stitched
        wrist = poses[self.arms.tip_bodies[hand]]
        basis = np.asarray(wp.quat_to_matrix(wp.quat(*wrist[3:]))).reshape(3, 3)
        if self.grasped_plies[hand] is None:
            if not stitched:
                return False
            upper = self.upper_panel[ids]
            groups = (ids[upper], ids[~upper])
            if min(map(len, groups)) < 2:
                return False
            anchors = [(particles[group] - wrist[:3]) @ basis for group in groups]
            radius = np.array([np.quantile(np.linalg.norm(a - np.median(a, axis=0), axis=1), 0.9) for a in anchors])
            enclosed = self._enclosed_stitches(hand, ids, particles, poses)
            center = enclosed[
                np.argmin(np.linalg.norm(particles[enclosed] - np.median(particles[ids], axis=0), axis=1))
            ]
            # Measure the working width of the opposing stock faces AT the loaded
            # stitch's depth. The gripper is considerably wider near the finger base.
            offsets = np.linspace(-0.030, 0.030, 81)
            line = particles[center] + np.outer(offsets, basis[:, 0])
            across = offsets[self.arms.between_finger_surfaces(hand, line, poses)]
            half_width = 0.5 * np.ptp(across) if across.size else 0.0
            self.grasped_plies[hand] = groups, anchors, radius, half_width, np.zeros(2)
        groups, anchors, radius, half_width, seated_drift = self.grasped_plies[hand]
        drift = np.array(
            [
                np.median(np.linalg.norm((particles[group] - wrist[:3]) @ basis - anchor, axis=1))
                for group, anchor in zip(groups, anchors, strict=True)
            ]
        )
        if stitched:
            np.maximum(seated_drift, drift, out=seated_drift)
            return True
        # Force can migrate to the adjoining ply while both sides of its sewn
        # edge still move with the tool. Reject either ply peeling from the pad.
        return bool(np.all(drift <= np.minimum(seated_drift + radius, half_width)))

    def check_grasps(self, local, pinched, particles, poses):
        """Require both stock clamps to engage their intended moving fabric before lifting."""
        time = self._motion_time(local)
        if time < 2.60 or (self.grips_confirmed and not 2.90 <= time < 4.90):
            return
        loaded = []
        candidates = []
        for hand, target in enumerate(self.material):
            # The force query restricted to this patch must find both opposing
            # faces. A pad can touch an unrelated underlying torso panel.
            intended, _ = pinched(hand, target)
            all_ids, _ = pinched(hand)
            stitched = self._has_purchase(hand, intended, particles, poses)
            purchase = (
                self._retains_plies(hand, intended, particles, poses, stitched) if self.grips_confirmed else stitched
            )
            if purchase and not self.grips_confirmed:
                # The lift check follows two original vertices on each ply.
                # A single corner witness cannot initialize that measurement.
                upper_count = np.count_nonzero(self.upper_panel[intended])
                purchase = min(upper_count, len(intended) - upper_count) >= 2
            candidates.append(intended)
            loaded.append(purchase and np.all(self.moving_material[all_ids]))
        if self.grips_confirmed:
            # A brief loss of contact can occur as the fabric rolls between
            # the pads. A wrist that has dropped its moving material for a
            # sustained interval must open and retract before carrying on.
            self.lost_grasp_frames = np.where(loaded, 0, self.lost_grasp_frames + 1)
            self.missed_grasp = bool(np.any(self.lost_grasp_frames >= 12))
            return
        self.grasp_frames = self.grasp_frames + 1 if all(loaded) else 0
        self.grips_confirmed = self.grasp_frames >= 3
        if self.grips_confirmed:
            for hand, ids in enumerate(candidates):
                self._retains_plies(hand, ids, particles, poses, stitched=True)
        self.waiting_for_grasp = not self.grips_confirmed and time >= 2.70
        if self.waiting_for_grasp:
            self.grasp_wait += 1
            self.missed_grasp = self.grasp_wait >= 18

    def _follow_material(self, hand, particles, wrist, ids, local, time):
        if self.tracked[hand] is None and len(ids) >= 2:
            self.tracked[hand] = ids, local
        if self.tracked[hand] is None:
            return
        tagged, original = self.tracked[hand]
        basis = np.asarray(wp.quat_to_matrix(wp.quat(*wrist[3:]))).reshape(3, 3)
        in_jaw = (particles[tagged] - wrist[:3]) @ basis - np.asarray(self.arms.tip_offset)
        delta = in_jaw - original
        near = np.linalg.norm(delta, axis=1) < 0.026
        if time < 5.25 and np.count_nonzero(near) >= 2:
            # Follow lateral slip across the width of the pad. A fixed hand
            # can travel to its goal while the original cloth slides off its side.
            slip = np.median(delta[near], axis=0)
            across = slip[0] - np.clip(slip[0], -0.0004, 0.0004)
            axial = slip[2] - np.clip(slip[2], -0.0012, 0.0012)
            correction = np.array(
                [np.clip(0.45 * across, -0.0012, 0.0012), 0.0, np.clip(0.16 * axial, -0.00035, 0.0005)]
            )
            self.adjustment[hand] += basis @ correction
            self.adjustment[hand] = np.clip(self.adjustment[hand], (-0.008, -0.044, -0.010), (0.008, 0.044, 0.010))
        original_ids = ids[self.material[hand][ids]]
        if self.grasped_plies[hand] is None or len(original_ids) < 2:
            return
        groups = self.grasped_plies[hand][0]
        if all(len(group) >= 2 for group in groups):
            # A hand can lift the outer ply while the lower one stays flat.
            # Independently check the original material carried by each ply.
            displacement = np.array([np.median(particles[group] - self.baseline[group], axis=0) for group in groups])
            self.lifted[hand] |= np.all(displacement[:, 2] > 0.006)
            # The lower ply can sit a few centimetres farther into the
            # garment than the outer stitch. Compare each gripped region
            # with its own reflected backing, just as for the end folds.
            travel = np.array(
                [
                    np.median((self.baseline[self.backing[group], :2] - self.baseline[group, :2]) @ self.inward)
                    for group in groups
                ]
            )
            self.delivered[hand] |= np.all((travel > 0) & (displacement[:, :2] @ self.inward > 0.70 * travel))

    def sample(self, local, particles, wrists, openings, pinched, cloth_contacts):
        time = self._motion_time(local)
        progress = ramp(time, 3.35, 5.35)
        travel = 0.5 * (1.0 - np.cos(np.pi * progress))
        travel += 0.19 * ramp(time, 2.88, 3.52) * (1.0 - ramp(time, 3.6, 5.35))
        positions = np.empty((2, 3))
        rotations = self.upright.copy()
        widths = np.empty(2)
        release_at = 5.10
        if time >= release_at:
            if self.release is None:
                self.release = SideRelease(
                    self.arms, wrists, openings, pinched, particles, self.backing_material, self.upper_arm
                )
            elapsed = time - release_at
            for hand, upright in enumerate(self.upright):
                positions[hand], rotations[hand], widths[hand] = self.release.sample(
                    hand, elapsed, upright, openings[hand], pinched, cloth_contacts
                )
            # If a loaded tool deflected, remove the previous control error
            # continuously before straightening around its measured material.
            settle = ramp(elapsed, 0.0, 0.15)
            if settle < 1.0:
                positions = (1.0 - settle) * self.positions + settle * positions
                rotations = [
                    wp.quat_slerp(start, goal, float(settle))
                    for start, goal in zip(self.rotations, rotations, strict=True)
                ]
            self.finished = self.release.finished(elapsed)
            return positions, rotations, widths
        for hand, site in enumerate(self.sites):
            rotation = self.upright[hand]
            rear = hand == self.upper_arm
            if rear:
                # Bring the lower nose in from outside the stitch before closing
                # the other jaw. Lift through the close to avoid pinning the seam
                # against the table. Unroll about the grasp above the torso.
                angle = np.radians(32.0) * self.side * (1.0 - ramp(time, 4.20, 4.95))
                tilted = wp.quat_from_axis_angle(wp.vec3(0, 1, 0), float(angle)) * rotation
                width = 0.040 - 0.0399 * ramp(time, 2.02, 2.51)
                toe, floor = self.arms.pad_support(tilted, max(width, openings[hand]))
                along = 0.019 - 0.026 * ramp(time, 1.46, 2.10)
                start = site - self.inward * along - toe
                xy = start + travel * (self.landing[hand] - start)
                z = (
                    floor
                    + self.toe_height
                    + self.closure_lift * ramp(time, 2.0, 2.38)
                    + (0.0015 if self.side < 0 or self.lower_shoulder else 0.0) * ramp(time, 2.32, 2.61)
                    + 0.006 * ramp(time, 2.70, 3.31)
                    + (0.027 if self.lower_shoulder else 0.037) * np.sin(np.pi * progress)
                    + 0.007 * travel
                    + 0.064 * (1.0 - ramp(time, 1.02, 1.52))
                )
                blend = ramp(time, 0.0, 1.02)
                position = np.r_[xy, z]
            elif self.side > 0:
                # A shallow approach slides one nose under the flatter
                # edge. Roll back as the corner crosses the backing.
                tilt = 12 + 8 * ramp(time, 3.3, 4.1) - 48 * ramp(time, 4.03, 4.84)
                tilted = wp.quat_from_axis_angle(wp.vec3(0, 1, 0), float(np.radians(tilt))) * rotation
                width = 0.033 - 0.0329 * ramp(time, 1.98, 2.47)
                toe, floor = self.arms.pad_support(tilted, max(width, openings[hand]))
                start = site + self.inward * (-0.014 + 0.022 * ramp(time, 1.50, 2.04)) - toe
                xy = start + travel * (self.landing[hand] - start)
                xy[1] += 0.009 * (1.0 - travel)
                z = (
                    floor
                    + 1.0e-3
                    + 0.002 * ramp(time, 1.93, 2.38)
                    + 0.006 * ramp(time, 2.65, 3.18)
                    + 0.022 * np.sin(np.pi * progress)
                    + 0.002 * travel
                )
                position = np.r_[xy, z + 0.065 * (1.0 - ramp(time, 0.98, 1.55))]
                blend = ramp(time, 0, 0.98)
            else:
                # The upper ply forms a lip here. A low arc keeps the
                # lower ply seated while the wrist rolls the corner.
                angle = np.radians(37.0) * ramp(time, 3.65, 4.86)
                tilted = wp.quat_from_axis_angle(wp.vec3(0, 1, 0), float(angle)) * self.edge_rotation
                width = 0.027 + (0.00005 - 0.027) * ramp(time, 1.65, 2.36)
                floor = self.arms.pad_support(tilted, max(width, openings[hand]))[1]
                xy = self.hem_center + travel * (self.landing[hand] - site)
                z = (
                    floor
                    + 0.00065
                    + 0.002 * ramp(time, 2.13, 2.43)
                    + 0.005 * ramp(time, 2.82, 3.35)
                    + 0.018 * np.sin(np.pi * progress)
                )
                position = np.r_[xy, z + 0.066 * (1.0 - ramp(time, 0.98, 1.63))]
                blend = ramp(time, 0, 0.98)
            if self.side > 0 and time < 0.98:
                # Exchange ends in lanes on opposite sides of the shirt.
                away = self.previous[hand].copy()
                away[0], away[2] = (2 * hand - 1) * 0.140, max(0.102, away[2])
                aligned = away.copy()
                aligned[1] = position[1]
                times = (0.0, 0.44, 1.00, 1.58 * 0.98 / 1.04)
                path = (self.previous[hand], away, aligned, position)
                leg = min(2, int(np.searchsorted(times[1:], local, side="right")))
                u = ramp(local, times[leg], times[leg + 1])
                position = (1.0 - u) * path[leg] + u * path[leg + 1]
            else:
                position = (1.0 - blend) * self.previous[hand] + blend * position
            tilted = wp.quat_slerp(self.previous_rotations[hand], tilted, float(blend))
            if time >= 2.80:
                ids, jaw = pinched(hand)
                self._follow_material(hand, particles, wrists[hand], ids, jaw, time)
                if time >= 4.25 and len(ids) >= 3:
                    group = self.strips[hand]
                    error = np.median(particles[self.backing[group], :2] - particles[group, :2], axis=0)
                    update = 0.077 * (error - (self.landing[hand] - position[:2]))
                    update *= min(1.0, 0.0006 / max(np.linalg.norm(update), 1e-8))
                    self.bias[hand] += update
                    self.bias[hand, 1] = np.clip(self.bias[hand, 1], -0.017, 0.017)
                    self.bias[hand] *= min(1.0, 0.043 / max(np.linalg.norm(self.bias[hand]), 1e-8))
                position[:2] += self.bias[hand]
                position += self.adjustment[hand]
                position[:2] += (
                    self.inward * (0.009 if rear else (0.015 if self.side < 0 else 0.012)) * ramp(time, 3.96, 4.88)
                )
                # Keep the grasp span as the torso turns over. If both pads follow
                # slip down the seam, the two ends meet while the middle stays put.
                along = np.array([-self.axis[1], self.axis[0]])
                drift = (position[:2] - self.sites[hand]) @ along
                pull = (0.006 if rear else (-0.002 if self.side < 0 else -0.006)) * ramp(time, 3.1, 4.3)
                if self.side > 0 and not rear:
                    pull *= 0.3
                position[:2] += (pull + np.clip(drift, -0.003, 0.003) - drift) * along
                if self.side > 0 and not rear:
                    position[:2] += (0.006 * self.axis - 0.003 * along) * ramp(time, 4.18, 5.05)
                position[2] = max(position[2], self.arms.pad_support(tilted, width)[1] + 0.0001)
            positions[hand], rotations[hand], widths[hand] = position, tilted, width
        self.positions, self.rotations = positions.copy(), rotations.copy()
        return positions, rotations, widths


class SidePress:
    """Smooth the released shoulder from the crease to the free edge under measured normal load."""

    duration = 4.23

    def __init__(self, side, arms, pattern, particles, positions, rotations):
        self.arms = arms
        self.active = int(side > 0)
        self.anchor = 1 - self.active
        self.side = side
        self.positions = positions.copy()
        self.rotations = rotations.copy()
        crest = (np.abs(side * pattern[:, 0] - 0.072) < 0.009) & (np.abs(pattern[:, 1] - 0.107) < 0.010)
        self.sites = np.empty((2, 2))
        self.sites[self.active] = np.median(particles[crest, :2], axis=0)
        self.sites[self.active, 0] += side * 0.006
        self.sites[self.anchor] = [-0.035 * side, -0.075]
        self.press_rotations = [tool_rotation((0, 0, -1), (1 - 2 * i, 0, 0)) for i in range(2)]
        yaw = np.radians(20.0)
        self.press_rotations[self.active] = tool_rotation(
            (0, 0, -1), ((1 - 2 * self.active) * np.cos(yaw), (1 - 2 * self.active) * np.sin(yaw), 0)
        )
        self.widths = np.full(2, 0.008)
        self.widths[self.active] = 0.015
        self.floor = np.array(
            [arms.pad_support(q, gap)[1] + 0.00012 for q, gap in zip(self.press_rotations, self.widths, strict=True)]
        )
        self.height = self.floor.copy()
        for i in range(2):
            near = np.linalg.norm(particles[:, :2] - self.sites[i], axis=1) < 0.014
            self.height[i] += (np.quantile(particles[near, 2], 0.85) if near.any() else 0.002) + 0.0004

    def sample(self, time, support_force):
        positions = np.column_stack((self.sites, self.height))
        positions[self.active, 0] -= self.side * 0.055 * ramp(time, 1.65, 3.15)
        rotations = self.press_rotations.copy()
        widths = self.widths.copy()
        for i in range(2):
            if 1.25 <= time < 3.40:
                load = support_force(self.arms.finger_bodies[i])
                desired = 1.5 if i == self.active else 0.8
                self.height[i] += np.clip((load - desired) * 0.00015, -0.00028, 0.0007)
                self.height[i] = np.clip(self.height[i], self.floor[i], self.floor[i] + 0.039)
            position = self.height[i] + 0.062 * (1 - ramp(time, 0.84, 1.30))
            start, end = (3.37, 3.99) if i == self.active else (3.51, 4.09)
            positions[i, 2] = position + 0.075 * ramp(time, start, end)
            if time < 0.84:
                blend = ramp(time, 0, 0.84)
                positions[i] = (1 - blend) * self.positions[i] + blend * positions[i]
                rotations[i] = wp.quat_slerp(self.rotations[i], rotations[i], float(blend))
                widths[i] = (1 - blend) * (0.046 if i == self.active else 0.010) + blend * widths[i]
        return positions, rotations, widths


class SideShoulder:
    """Seat the stock lower jaw beneath a raised shoulder while the other hand supports the torso."""

    grasp_duration = 7.30
    duration = grasp_duration + SidePress.duration

    def __init__(self, fold, registration, pattern, particles, positions, rotations):
        self.arms = fold.arms
        self.registration = registration
        self.finished = False
        self.press_start_quality = None
        self.worsening = 0
        self.withdrawal = None
        self.pattern = pattern
        self.smooth = None
        self.side = fold.side
        self.active = fold.upper_arm
        self.anchor = 1 - self.active
        self.backing = fold.backing
        self.home = positions.copy()
        self.home_rotations = rotations.copy()
        self.start = particles.copy()
        across = self.side * pattern[:, 0]
        self.material = (across > 0.085) & (across < 0.145) & (np.abs(pattern[:, 1] - 0.118) < 0.026)
        delta = particles[self.backing, :2] - particles[:, :2]
        # On a rolled shoulder the uppermost fabric presents a bight that a
        # stock finger can enter. Approach it from the outside of the shirt.
        distal = self.material & (np.linalg.norm(delta, axis=1) > 0.020)
        if not distal.any():
            distal = self.material
        candidates = np.flatnonzero(distal)
        crest = candidates[np.argmax(particles[candidates, 2] - 0.12 * np.abs(pattern[candidates, 1] - 0.118))]
        row = distal & (np.abs(particles[:, 1] - particles[crest, 1]) < 0.013)
        outside = np.quantile(self.side * particles[row, 0], 0.93)
        self.site = np.array([self.side * outside, particles[crest, 1]])
        self.patch = np.flatnonzero(row & (self.side * particles[:, 0] > outside - 0.022))
        self.travel = np.median(delta[self.patch], axis=0)
        self.travel[0] -= self.side * 0.005
        yaw, pitch = np.radians([-35.0, 57.0])
        self.direction = np.array([-self.side * np.cos(yaw), np.sin(yaw)])
        normal = -(1 - 2 * self.active) * np.r_[self.direction * np.sin(pitch), np.cos(pitch)]
        self.rotation = tool_rotation((*self.direction * np.cos(pitch), -np.sin(pitch)), normal)
        # Keep the supporting hand in the hem half. The active wrist
        # crosses the centreline as it reaches under the shoulder.
        self.support = np.array([-0.035 * self.side, -0.075])
        near = np.linalg.norm(particles[:, :2] - self.support, axis=1) < 0.014
        self.support_height = float(np.quantile(particles[near, 2], 0.83)) if near.any() else 0.003
        self.anchor_z = self.support_height + 0.010
        self.anchor_rotation = tool_rotation((0, 0, -1), (1 - 2 * self.anchor, 0, 0))
        self.tracked = None
        self.adjustment = np.zeros(3)
        self.correction = np.zeros(2)
        self.pull = None
        self.lift = None
        self.quiet = 0
        self.carried = False

    def sample(self, elapsed, particles, wrists, gaps, pinched, contacts, support_force):
        if elapsed >= self.grasp_duration:
            time = elapsed - self.grasp_duration
            quality = self.registration.shoulder_quality(particles)
            rotations = [wp.quat(*wrist[3:]) for wrist in wrists]
            positions = np.array(
                [
                    wrist[:3] + np.asarray(wp.quat_rotate(q, self.arms.tip_offset))
                    for wrist, q in zip(wrists, rotations, strict=True)
                ]
            )
            if self.smooth is None:
                # Pressing a merely translated shoulder can flatten it facing
                # the wrong way. Smooth only an already turned, seated pleat.
                if np.any(quality < (0.70, 0.50)) or np.all(quality >= (0.75, 0.70)):
                    self.finished = True
                    return positions, rotations, gaps.copy()
                self.smooth = SidePress(self.side, self.arms, self.pattern, particles, positions, rotations)
            if time >= 1.60 and self.press_start_quality is None:
                self.press_start_quality = quality
            if self.press_start_quality is not None and 1.65 <= time < 3.40:
                loss = self.press_start_quality - quality
                self.worsening = self.worsening + 1 if np.any(loss > (0.15, 0.08)) else 0
                if self.worsening >= 4 and self.withdrawal is None:
                    self.withdrawal = time, positions, rotations, gaps.copy()
            if self.withdrawal is not None:
                start, pose, rotations, widths = self.withdrawal
                positions = pose.copy()
                positions[:, 2] += 0.070 * ramp(time, start, start + 0.55)
                self.finished = time >= start + 0.55
                return positions, rotations, widths
            return self.smooth.sample(time, support_force)
        hand = self.active
        time = elapsed * 0.86 / 1.53 if elapsed < 1.53 else elapsed - 0.67
        width = 0.044 * (1 - ramp(time, 1.94, 2.52)) + 0.00005 * ramp(time, 1.94, 2.52) + 0.046 * ramp(time, 5.15, 5.54)
        toe, actual_height = self.arms.pad_support(self.rotation, max(0.0, gaps[hand]))
        height = max(self.arms.pad_support(self.rotation, width)[1], actual_height)
        phase = ramp(time, 3.05, 4.88)
        progress = 0.5 * (1 - np.cos(np.pi * phase))
        inset = -0.030 + 0.066 * ramp(time, 1.32, 1.96) + 0.002 * ramp(time, 2.60, 3.06)
        xy = self.site + self.direction * inset - toe
        z = height + 0.0004 + 0.003 * ramp(time, 2.68, 3.05) + 0.006 * np.sin(np.pi * phase) + 0.008 * progress
        if 1.92 <= time < 5.15:
            ids, local = pinched(hand)
            keep = self.material[ids]
            tagged = ids[keep]
            if time < 3.02 and len(tagged) >= 3:
                self.travel = np.median(particles[self.backing[tagged], :2] - particles[tagged, :2], axis=0)
                self.travel[0] -= self.side * 0.005
            if self.tracked is None and time >= 2.69 and len(tagged) >= 3:
                self.tracked = tagged, local[keep]
            if self.tracked is not None and 2.69 < time < 4.93:
                tracked, original = self.tracked
                wrist = wrists[hand]
                basis = np.asarray(wp.quat_to_matrix(wp.quat(*wrist[3:]))).reshape(3, 3)
                slip = (particles[tracked] - wrist[:3]) @ basis - np.asarray(self.arms.tip_offset) - original
                retained = np.linalg.norm(slip, axis=1) < 0.022
                if np.count_nonzero(retained) >= 2:
                    drift = np.median(slip[retained], axis=0)
                    correction = np.array(
                        [
                            np.clip(0.34 * drift[0], -0.0009, 0.0009),
                            0.0,
                            np.clip(0.32 * (drift[2] - np.clip(drift[2], -0.0012, 0.0012)), -0.00065, 0.0009),
                        ]
                    )
                    self.adjustment += basis @ correction
                    self.adjustment *= min(1.0, 0.038 / max(np.linalg.norm(self.adjustment), 1e-8))
            if 4.43 < time < 5.14 and len(tagged) >= 2:
                error = (
                    np.median(particles[self.backing[self.patch], :2] - particles[self.patch, :2], axis=0)
                    - (1 - progress) * self.travel
                )
                update = 0.060 * error
                update *= min(1.0, 0.00057 / max(np.linalg.norm(update), 1e-8))
                self.correction += update
                self.correction *= min(1.0, 0.025 / max(np.linalg.norm(self.correction), 1e-8))
                displacement = np.median(particles[tagged] - self.start[tagged], axis=0)
                self.carried |= -self.side * displacement[0] > 0.025 and displacement[2] > 0.003
        lead = 0.35 * ramp(time, 2.85, 3.55) * (1 - ramp(time, 3.8, 4.88))
        target = np.r_[xy + self.travel * (progress + lead) + self.correction, z] + self.adjustment * (
            1 - ramp(time, 5.1, 5.4)
        )
        target[2] = max(target[2], height + 0.0002) + 0.058 * (1 - ramp(time, 0.86, 1.32))
        if time >= 5.5:
            if self.pull is None:
                self.pull = target.copy()
            target = self.pull.copy()
            target[:2] -= self.direction * 0.045 * ramp(time, 5.48, 6.09)
            target[2] = max(target[2], height + 0.0002)
            _, _, normals = contacts(self.arms.finger_bodies[hand])
            self.quiet = self.quiet + 1 if not np.any(normals[:, 2] > 0.24) else 0
            if self.lift is None and time > 5.73 and self.quiet >= 3:
                self.lift = time
            if self.lift is not None:
                target[2] += 0.065 * ramp(time, self.lift, self.lift + 0.48)
        if 1.35 <= time < 5.76:
            load = support_force(self.arms.finger_bodies[self.anchor])
            self.anchor_z += np.clip((load - 1) * 0.0001, -0.00005, 0.000167)
            self.anchor_z = np.clip(self.anchor_z, self.support_height + 0.0075, self.support_height + 0.014)
        anchor = np.r_[
            self.support, self.anchor_z + 0.065 * (1 - ramp(time, 0.6, 1.30)) + 0.075 * ramp(time, 5.77, 6.57)
        ]
        positions = np.empty((2, 3))
        positions[hand], positions[self.anchor] = target, anchor
        rotations = [self.anchor_rotation, self.anchor_rotation]
        rotations[hand] = self.rotation
        widths = np.full(2, 0.010)
        widths[hand] = width
        if elapsed < 1.53:
            for i in range(2):
                wide = self.home[i].copy()
                wide[0], wide[2] = (2 * i - 1) * 0.135, max(0.100, wide[2])
                aligned = wide.copy()
                aligned[1] = positions[i, 1]
                knots = (0.0, 0.39, 0.94, 1.53)
                path = (self.home[i], wide, aligned, positions[i].copy())
                leg = min(2, int(np.searchsorted(knots[1:], elapsed, side="right")))
                blend = ramp(elapsed, knots[leg], knots[leg + 1])
                positions[i] = path[leg] * (1 - blend) + path[leg + 1] * blend
                rotations[i] = wp.quat_slerp(self.home_rotations[i], rotations[i], float(ramp(elapsed, 0, 1.53)))
        return positions, rotations, widths
