# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Turn both sleeves with the stock grippers and reacquire a sleeve if its cuff slips."""

import numpy as np
import warp as wp

from newton.examples.cloth._piper import ramp, tool_rotation, upright_grasp_rotation


class _Sleeve:
    def __init__(self, arm, pattern, rim, seam, upper, crease, positions, rotation, opening, pad_support):
        self.arm = arm
        self.side = 2 * arm - 1
        self.pattern = pattern
        self.rim = rim
        self.upper_panel = upper
        self.upper_rim = upper[rim]
        self.seam = np.flatnonzero(seam)
        self.sewn_ends = np.flatnonzero(seam[rim])
        self.crease = crease
        # Pair each moving cuff vertex with the upper torso material that
        # should lie immediately underneath it after this fold.
        expected = pattern[rim, :2].copy()
        expected[:, 0] = 2 * crease - expected[:, 0]
        torso = np.flatnonzero(upper & (self.side * (pattern[:, 0] - crease) < 0))
        distances = np.linalg.norm(pattern[torso, :2] - expected[:, None], axis=-1)
        self.torso = torso
        self.partners = torso[np.argmin(distances, axis=1)]
        self.attempt = 0
        self.carried_cuff = False
        self.finished = self.placed = False
        self.phase = "approach"
        self.xyz = np.array(positions)
        self.rotation = wp.quat(*rotation)
        self.opening = opening
        self.pad_support = pad_support
        self.start = None

    def registration(self, x, tolerance=0.015, *, recoil=0.0):
        cloth, supporting = x[self.rim], x[self.partners]
        delta = cloth[:, :2] - supporting[:, :2]
        delta[:, 0] += self.side * recoil
        error = np.linalg.norm(delta, axis=1)
        # The cuff must be on the top side of the torso at the destination.
        above = cloth[:, 2] >= supporting[:, 2] - 0.0012
        return (error < tolerance) & above

    def _both_plies_placed(self, x, tolerance=0.015, *, recoil=0.0):
        aligned = self.registration(x, tolerance, recoil=recoil)
        return np.mean(aligned[self.upper_rim]) >= 0.75 and np.mean(aligned[~self.upper_rim]) >= 0.75

    def plies_still_paired(self, x, tolerance=0.020):
        """Check the spatial gap from each cuff ply to its original backing."""
        distance = np.linalg.norm(x[self.rim] - x[self.partners], axis=1)
        return all(np.mean(distance[ply] <= tolerance) >= 0.75 for ply in (self.upper_rim, ~self.upper_rim))

    def supported(self, x):
        """Avoid pinching through a turned cuff into the torso beneath it."""
        if not self.carried_cuff or not self.plies_still_paired(x):
            return False
        # Require backing under every point of the released rim within
        # one local mesh spacing. This is a planning decision only. The
        # placement check still uses each point's original partner.
        delta = x[self.rim, None] - x[self.torso]
        near = np.linalg.norm(delta[:, :, :2], axis=2) < 0.006
        above = (delta[:, :, 2] > 0.0) & (delta[:, :, 2] < 0.030)
        return np.all(np.any(near & above, axis=1))

    def _rim_advanced(self, x):
        """Measure progress of each missed ply against its original backing."""
        for ids, support, _ in self.reseat_patches:
            toward = self.original[support] - self.original[ids]
            gap = np.linalg.norm(toward, axis=1)
            displacement = x[ids] - self.original[ids]
            travel = np.sum(displacement * toward, axis=1) / np.maximum(gap, 1.0e-8)
            improvement = gap - np.linalg.norm(x[ids] - x[support], axis=1)
            if np.median(np.minimum(travel, improvement)) < 0.0024:
                return False
        return bool(self.reseat_patches)

    def _correction_improved(self, x):
        if self.correction_rim.size == 0:
            return False
        gap = np.linalg.norm(x[self.correction_rim] - x[self.correction_backing], axis=1)
        # Require a change larger than one cloth contact diameter on the
        # part of the native rim that failed its previous release.
        return np.median(self.correction_gap - gap) >= 0.0024

    def _observe_seating(self, frame, x, seating_finger):
        """Track a previously carried cuff that one stock finger presses onto its backing."""
        if not self.correction_rim.size or self.seated_by_finger:
            return
        finger = seating_finger(self.arm, self.seating_patch)
        if finger is None:
            self.seating_start = None
            return
        rim = x[self.correction_rim]
        backing = x[self.correction_backing]
        if self.seating_start is None or self.seating_start[0] != finger:
            self.seating_start = finger, frame, rim.copy(), backing.copy()
            return
        _, first_frame, original, support = self.seating_start
        if frame - first_frame < 2:
            return
        toward = support - original
        initial_gap = np.linalg.norm(toward, axis=1)
        motion = np.sum((rim - original) * toward, axis=1) / np.maximum(initial_gap, 1.0e-8)
        reduction = initial_gap - np.linalg.norm(rim - backing, axis=1)
        # The rim itself must travel toward its backing under the same finger.
        # A moving backing or passive settling after release cannot prove this.
        self.seated_by_finger = np.median(np.minimum(motion, reduction)) >= 0.0024

    def _pick_stitched_edge(self, x, rim_vertex):
        # Grasp a raised point just inside the opening where the two native
        # plies share a stitched edge. The open rim can slip off the end
        # of the stock finger during the wrist turn.
        radius = np.linalg.norm(self.pattern[self.seam, :2] - self.pattern[rim_vertex, :2], axis=1)
        nearby = (radius >= 0.005) & (radius <= 0.018)
        if not np.any(nearby):
            return False
        seam = self.seam[nearby]
        score = x[seam, 2] - 0.22 * np.abs(radius[nearby] - 0.010)
        vertex = seam[np.argmax(score)]
        expected = self.pattern[vertex, :2].copy()
        expected[0] = 2 * self.crease - expected[0]
        partner = self.torso[np.argmin(np.linalg.norm(self.pattern[self.torso, :2] - expected, axis=1))]
        self.site = x[vertex, :2].copy()
        self.dest = x[partner, :2].copy()
        self.patch = np.linalg.norm(self.pattern[:, :2] - self.pattern[vertex, :2], axis=1) < 0.035
        return True

    def _locate(self, now, x):
        self.start = now
        self.attempt += 1
        self.phase = "approach"
        self.home = self.xyz.copy()
        self.home_rotation = self.rotation
        self.home_width = self.opening
        rim = x[self.rim]
        gap = np.linalg.norm(rim - x[self.partners], axis=1)
        # A transferred cuff may already have most of both plies on their
        # backing while its turned-up corner also misses in plan view.
        mostly_paired = all(np.mean(gap[ply] <= 0.020) >= 0.60 for ply in (self.upper_rim, ~self.upper_rim))
        missed = ((gap > 0.020) | ~self.registration(x)) & self.carried_cuff
        failed = missed & (self._both_plies_placed(x) or mostly_paired)
        self.reseat_patches = []
        self.reseat_samples = 0
        self.reseated = False
        self.settled_since = None
        # If a previously carried cuff landed just short, the next pinch
        # can seat it without a second lift. Require motion of
        # the missed rim on every affected ply under local pressure.
        if missed.any() and not failed.any() and np.quantile(gap, 0.75) < 0.035:
            for ply in (self.upper_rim, ~self.upper_rim):
                mask = missed & ply
                ids = self.rim[mask]
                if ids.size:
                    distances = np.linalg.norm(self.pattern[:, None, :2] - self.pattern[ids, :2], axis=2)
                    patch = (distances.min(axis=1) < 0.015) & (self.upper_panel == self.upper_panel[ids[0]])
                    self.reseat_patches.append((ids, self.partners[mask], patch))
        self.correction_grip_frames = 0
        self.axial_release = False
        self.correction_start = None
        # A localized correction should move one cluster of missed
        # landmarks. Opposite ends of a turned cuff can need opposite motions.
        if np.any(failed):
            candidates = np.flatnonzero(failed)
            offsets = rim[candidates, :2] - rim[candidates, None, :2]
            neighbors = np.linalg.norm(offsets, axis=-1) <= 0.018
            counts = neighbors.sum(axis=1)
            crest = np.argmax(np.where(counts == counts.max(), rim[candidates, 2], -np.inf))
            failed[candidates] = neighbors[crest]
        self.correction_rim = self.rim[failed]
        self.correction_backing = self.partners[failed]
        self.correction_gap = gap[failed]
        self.correction_samples = 0
        self.corrected_under_load = False
        self.seating_start = None
        self.seated_by_finger = False
        self.seating_region = np.zeros(len(x), dtype=bool)
        self.seating_patch = np.zeros(len(x), dtype=bool)
        for vertex in self.correction_rim:
            nearby = np.linalg.norm(self.pattern[:, :2] - self.pattern[vertex, :2], axis=1) <= 0.015
            self.seating_region |= nearby
            self.seating_patch |= nearby & (self.upper_panel == self.upper_panel[vertex])
        self.sewn_grasp = self.attempt == 1
        if self.sewn_grasp:
            # Follow the cut to its outer seam on both sleeves. The highest
            # exposed rim vertex can belong to just one of the two loose plies.
            corners = self.rim[self.sewn_ends]
            index = self.sewn_ends[np.argmax(self.side * self.pattern[corners, 0])]
        else:
            # Move the portion still out of registration. Favor the crest of
            # the exposed rim so the noses can close deeper on the second bite.
            error = np.linalg.norm(rim[:, :2] - x[self.partners, :2], axis=1)
            # Once a carried cuff has landed, the measured departure from
            # its backing identifies the rim that actually needs the retry.
            # Another exposed corner can be several centimeters away.
            outside = failed if self.correction_rim.size else error >= np.median(error)
            exposed = rim[:, 2] + np.minimum(error, 0.06) * 0.10
            index = np.argmax(np.where(outside, exposed, -np.inf))
        site = self.rim[index]
        distance_to_site = np.linalg.norm(self.pattern[:, :2] - self.pattern[site, :2], axis=1)
        self.patch = distance_to_site < 0.035
        self.site = rim[index, :2].copy()
        self.dest = x[self.partners[index], :2].copy()
        inset = 0.007
        if self.sewn_grasp:
            inset = 0.0015 if self._pick_stitched_edge(x, site) else 0.004
        if self.correction_rim.size:
            # Aim just inside this lip on its folded ply. Its inward
            # direction in the world can reverse during the side turn.
            interior = (distance_to_site < 0.014) & (self.upper_panel == self.upper_panel[site])
            interior[self.rim] = False
            if np.any(interior):
                inward = np.mean(x[interior, :2], axis=0) - self.site
                self.site += inward * min(1.0, 0.0035 / max(1.0e-8, np.linalg.norm(inward)))
        else:
            self.site[0] -= self.side * inset
        self.floor = 0.01097 + max(0.0, rim[index, 2] - 0.009)
        self.pad_offset = np.zeros(3)
        self.contact_pivot = None
        self.turn_start = None
        self.turn_origin = None
        self.landing_offset = None
        self.tangent_offset = np.zeros(2)
        self.along_crease = 0.0
        self.original = x.copy()
        self.lifted = False
        self.reached = False
        self.empty = 0
        self.withdraw = None
        self.placement_offset = np.zeros(2)
        self.seated_since = None

    def _orientation(self, pitch):
        # The two equivalent parallel-jaw poses differ by one half turn at
        # joint 6. Use the branch that stays away from its limit during carry.
        theta = np.radians(pitch)
        return tool_rotation(
            (self.side * np.sin(theta), 0.0, -np.cos(theta)),
            (-np.cos(theta), 0.0, -self.side * np.sin(theta)),
        )

    def _scoop_cuff(self, t, width):
        # Start outside the sewn edge and slide the lower stock finger under
        # it. Keep the toe at the edge as the upper jaw closes. A vertical
        # approach leaves the bottom ply on the last millimeter of the pad.
        rotation = self._orientation(-35.0)
        opening = 0.040 - 0.0399 * ramp(t, 1.95, 2.43)
        toe, height = self.pad_support(rotation, max(opening, width))
        offset = 0.028 - 0.036 * ramp(t, 1.35, 2.02)
        xy = self.site + np.array([self.side * offset, 0.0]) - toe
        # As the loaded racks close, the compliant wrist and the lower
        # finger lag their targets. Lift the two jaws together while
        # closing so that the physical lower finger clears the table.
        clearance = 0.00095 + 0.0016 * ramp(t, 1.92, 2.30)
        # The load peaks near the end stop, after the racks have taken
        # up the slack. Maintain clearance during that last part of closure.
        clearance += 0.0032 * ramp(t, 2.23, 2.49)
        xyz = np.r_[xy, height + clearance + 0.059 * (1.0 - ramp(t, 0.70, 1.39))]
        return xyz, rotation, opening

    def _align_cuff(self, x):
        # The plies can shear during the turn. Steer toward each ply's
        # misaligned half and give priority to the larger placement error.
        error = x[self.partners, :2] - x[self.rim, :2]
        offsets, priorities = [], []
        for group in (self.upper_rim, ~self.upper_rim):
            gap = np.linalg.norm(error[group], axis=1)
            offsets.append(np.median(error[group][gap >= np.median(gap)], axis=0))
            priorities.append(max(0.001, np.quantile(gap, 0.75) - 0.009))
        correction = np.average(offsets, axis=0, weights=priorities)
        # A pleat standing between the closed fingers unfolds on release.
        # If the two edges straddle the target by more than the radius
        # of the pickup patch, chasing the outer edge drags the seated
        # half too far inward. Keep the tangential correction active.
        lateral = -self.side * error[:, 0]
        if self.sewn_grasp and np.ptp(lateral) > 0.035 and np.quantile(lateral, 0.25) < -0.004:
            correction[0] = self.side * max(0.0, self.side * correction[0])
        self.placement_offset += np.clip(0.22 * correction, -0.0015, 0.0015)
        self.placement_offset = np.clip(self.placement_offset, -0.018, 0.018)

    def _turn_cuff_toward_backing(self, x, pinched_ids):
        # A cuff can reach the torso while its opening is skewed. Translate
        # the off-center purchase tangentially when both plies need the same
        # correction. This turns the cloth without twisting the robot wrist.
        measured = x[self.rim, :2]
        angles = []
        for ply in (self.upper_rim, ~self.upper_rim):
            cuff = measured[ply]
            target = x[self.partners[ply], :2]
            cuff = cuff - cuff.mean(axis=0)
            target = target - target.mean(axis=0)
            cross = np.sum(cuff[:, 0] * target[:, 1] - cuff[:, 1] * target[:, 0])
            angles.append(np.arctan2(cross, np.sum(cuff * target)))
        if min(angles) > 0.22 or max(angles) < -0.22:
            lever = np.median(x[pinched_ids, :2], axis=0) - np.mean(measured, axis=0)
            angle = np.clip(0.20 * np.mean(angles), -0.053, 0.053)
            translation = angle * np.array([-lever[1], lever[0]])
            self.tangent_offset += np.clip(translation, -0.0018, 0.0018)
            self.tangent_offset = np.clip(self.tangent_offset, -0.017, 0.017)

    def _seat_contact(self, x):
        # Estimate a planar translation that registers at least three
        # quarters of each ply. Leave some room for the cuff to relax
        # outward when the fingers open.
        error = x[self.partners, :2] - x[self.rim, :2]
        offsets = np.mgrid[-0.009:0.00901:0.003, -0.009:0.00901:0.003].reshape(2, -1).T
        distances = np.linalg.norm(offsets[:, None] - error[None], axis=2)
        upper = np.quantile(distances[:, self.upper_rim], 0.75, axis=1)
        lower = np.quantile(distances[:, ~self.upper_rim], 0.75, axis=1)
        score = np.maximum(upper, lower) + 0.08 * np.linalg.norm(offsets, axis=1)
        shift = offsets[np.argmin(score)]
        shift[0] -= self.side * 0.0025
        self.placement_offset += np.clip(0.36 * shift, -0.0018, 0.0018)
        self.placement_offset = np.clip(self.placement_offset, -0.024, 0.024)
        return np.linalg.norm(shift) < 0.0032

    def _guide_correction(self, now, x, pinched, width):
        """Seat a previously carried, locally curled lip under opposed stock-jaw contact."""
        if self.correction_start is None:
            if now - self.start < 1.92:
                return False
            ids, local = pinched(self.arm, self.seating_region, witness=self.seating_patch)
            if len(ids) >= 2:
                self.correction_grip_frames += 1
            else:
                self.correction_grip_frames = 0
            if self.correction_grip_frames < 5 or now - self.start < 2.32:
                return False
            # Align the wrist to its current command about the actual fabric
            # purchase. This starts from its measured contact position even
            # when the loaded wrist deflects from the previous target.
            basis = np.asarray(wp.quat_to_matrix(self.rotation)).reshape(3, 3)
            self.correction_origin = np.median(x[ids] - local @ basis.T, axis=0)
            motion = np.median(x[self.correction_backing] - x[self.correction_rim], axis=0)
            motion[:2] *= min(1.0, 0.015 / max(1.0e-8, np.linalg.norm(motion[:2])))
            floor = self.pad_support(self.rotation, width)[1] + 0.004
            motion[2] = max(motion[2], -0.013, floor - self.correction_origin[2])
            self.correction_motion = motion
            self.correction_start = now
            self.correction_unloaded = 0
        elapsed = now - self.correction_start
        self.phase = "seat cuff corner"
        self.xyz = self.correction_origin + ramp(elapsed, 0.0, 0.73) * self.correction_motion
        self.opening = 0.0001
        ids, local = pinched(self.arm, self.seating_region, witness=self.seating_patch)
        if len(ids):
            # Hold the contact face nearest the failed rim in place as the
            # opposite rack opens away from the material. The two stock
            # fingers move half the measured aperture change on each side.
            distances = np.linalg.norm(x[ids, None] - x[self.correction_rim], axis=2).min(axis=1)
            self.release_face = np.sign(local[np.argmin(distances), 1])
        self.correction_unloaded = 0 if len(ids) >= 2 else self.correction_unloaded + 1
        self.corrected_under_load |= elapsed > 0.0 and len(ids) >= 2 and self._correction_improved(x)
        if elapsed >= 0.85 or self.correction_unloaded >= 4:
            self._begin_withdrawal(now, width)
        return True

    def _begin_withdrawal(self, now, width):
        self.withdraw = now
        self.withdraw_xyz = self.xyz.copy()
        self.withdraw_rotation = self.rotation
        self.withdraw_opening = self.opening
        self.fixed_nose, self.fixed_height = self.pad_support(self.rotation, width)
        self.clear_since = None
        if self.correction_start is not None:
            self.release_width = width
            self.release_lift_start = None
            self.release_gap = float(np.clip(width + 0.0034, 0.006, 0.038))

    def sample(self, now, frame, x, pinched, width, clear_pose, seating_finger, tool_pose):
        if self.finished:
            return
        if self.start is None:
            self._locate(now, x)
        t = now - self.start
        self._observe_seating(frame, x, seating_finger)
        if self.attempt > 1 and self.carried_cuff and t < 0.85:
            # An elastic cuff can settle after the hand has cleared it.
            # Recheck both plies during the free-space approach, before
            # a second pinch can undo an otherwise successful turn.
            if not self._both_plies_placed(x) or not self.plies_still_paired(x) or clear_pose(self.arm, x) is None:
                self.settled_since = None
            elif self.settled_since is None:
                self.settled_since = now
            elif now - self.settled_since >= 0.10:
                self.finished = self.placed = True
                self.phase = "park"
                return
        if self.withdraw is not None:
            self.phase = "withdraw"
            if self.axial_release:
                elapsed = now - self.withdraw
                relief = self.release_gap
                if elapsed >= 0.16 and self.clear_since is None:
                    held, _ = pinched(self.arm)
                    if not len(held) and width >= self.release_width + 0.002:
                        self.clear_since = now
                    elif elapsed >= 0.24:
                        self.release_gap = min(0.030, self.release_gap + 0.0005)
                self.opening = self.withdraw_opening + (relief - self.withdraw_opening) * ramp(elapsed, 0, 0.21)
                # Leave the low face level as the aperture opens. Back away
                # along the tool axis before turning upright away from the rim.
                toe, height = self.pad_support(self.withdraw_rotation, width)
                self.xyz = self.withdraw_xyz + np.r_[self.fixed_nose - toe, height - self.fixed_height]
                t = 0 if self.clear_since is None else now - self.clear_since
                axis = np.asarray(wp.quat_rotate(self.withdraw_rotation, wp.vec3(0, 0, 1)))
                retreat = ramp(t, 0.0, 0.64)
                self.xyz -= axis * (0.031 * ramp(t, 0, 0.42))
                lift = ramp(t, 0.22, 0.64)
                self.xyz[2] += max(0.0, 0.079 - self.xyz[2]) * lift
                # The housings span more than the distance between the two
                # landed cuffs. Clear them laterally before straightening.
                self.xyz[0] += (self.side * 0.112 - self.xyz[0]) * ramp(t, 0.22, 0.58)
                self.opening += (0.038 - relief) * lift
                self.rotation = wp.quat_slerp(self.withdraw_rotation, self._orientation(0), float(ramp(t, 0.30, 0.64)))
                clearance_timed_out = t > 1.15
            elif self.correction_start is not None:
                # A stock finger can still pass through the cuff opening.
                # Unload the local pinch before drawing the jaws out along
                # their axes. Leave the face touching the failed lip in
                # place as the opposite rack opens.
                elapsed = now - self.withdraw
                relief = self.release_gap
                if self.clear_since is None and elapsed >= 0.33:
                    pose = clear_pose(self.arm, x, parked=False)
                    if pose is not None:
                        self.withdraw_xyz, self.withdraw_rotation = pose
                        self.clear_since = now
                if self.clear_since is None:
                    if self.release_lift_start is None:
                        held, _ = pinched(self.arm, self.seating_region, witness=self.seating_patch)
                        if (elapsed >= 0.27 and not len(held)) or elapsed >= 0.75:
                            self.release_lift_start = now
                        if len(held) and elapsed >= 0.22:
                            self.release_gap = min(0.023, self.release_gap + 0.00048)
                    relief = self.release_gap
                    self.opening = self.withdraw_opening + (relief - self.withdraw_opening) * ramp(elapsed, 0.0, 0.27)
                    retreat = (
                        0.0
                        if self.release_lift_start is None
                        else ramp(now, self.release_lift_start, self.release_lift_start + 1.0)
                    )
                    axis = np.asarray(wp.quat_rotate(self.withdraw_rotation, wp.vec3(0.0, 0.0, 1.0)))
                    across = np.asarray(wp.quat_rotate(self.withdraw_rotation, wp.vec3(0.0, 1.0, 0.0)))
                    unchanged_face = -0.5 * self.release_face * max(0.0, min(width, relief) - self.release_width)
                    self.xyz = self.withdraw_xyz + across * unchanged_face - 0.067 * retreat * axis
                    self.opening += (0.038 - relief) * ramp(retreat, 0.85, 1.0)
                    clearance_timed_out = elapsed >= 2.2
                else:
                    # Once clear, continued axial travel can put the tilted wrist directly
                    # over its own base. Straighten and lift from the achieved tool pose.
                    retreat = ramp(now, self.clear_since, self.clear_since + 0.58)
                    self.xyz = self.withdraw_xyz + np.array([0.0, 0.0, 0.043 * retreat])
                    self.rotation = wp.quat_slerp(self.withdraw_rotation, self._orientation(0.0), float(retreat))
                    self.opening = relief + (0.038 - relief) * retreat
                    clearance_timed_out = now - self.clear_since >= 1.0
            else:
                opening = ramp(now, self.withdraw, self.withdraw + 0.30)
                self.opening = self.withdraw_opening + (0.038 - self.withdraw_opening) * opening
                nose, height = self.pad_support(self.withdraw_rotation, width)
                # At the landing angle the lower jaw travels along the table as
                # the rack opens. Compensate its measured travel so that this
                # finger stays at the placement while the upper finger unloads.
                self.xyz = self.withdraw_xyz + np.r_[self.fixed_nose - nose, height - self.fixed_height]
                if self.clear_since is None and width > 0.012:
                    held, _ = pinched(self.arm)
                    if len(held) == 0:
                        self.clear_since = now
                retreat = 0.0 if self.clear_since is None else ramp(now, self.clear_since, self.clear_since + 0.42)
                self.xyz[0] += self.side * 0.050 * retreat
                self.xyz[2] += (max(0.080, self.xyz[2] + 0.035) - self.xyz[2]) * retreat
                self.rotation = wp.quat_slerp(self.withdraw_rotation, self._orientation(0.0), float(retreat))
                self.xyz[2] = max(self.xyz[2], self.pad_support(self.rotation, width)[1] + 0.0005)
                clearance_timed_out = self.clear_since is not None and now - self.clear_since >= 0.90
            if self.correction_start is None and self.clear_since is None and now - self.withdraw > 1.20:
                # Keep a loaded hand in place if the rack could not release.
                self.finished = True
                self.phase = "park"
                return
            if retreat == 1:
                if clear_pose(self.arm, x) is None:
                    if clearance_timed_out:
                        self.finished = True
                        self.phase = "park"
                    return
                corrected = (self.corrected_under_load or self.seated_by_finger) and self._correction_improved(x)
                reseated = self.reseated and self._rim_advanced(x) and self.plies_still_paired(x)
                self.placed = (self.reached or corrected or reseated) and self._both_plies_placed(x)
                if self.correction_start is not None:
                    self.placed &= self.plies_still_paired(x)
                self.finished = self.placed or self.supported(x) or self.attempt >= 3
                if self.finished:
                    self.phase = "park"
                else:
                    self._locate(now, x)
            return
        if self.correction_rim.size and self._guide_correction(now, x, pinched, width):
            return
        upright = self._orientation(0.0)
        if t < 2.5:
            self.phase = "approach" if t < 1.5 else "grasp"
            if self.sewn_grasp:
                contact, rotation, opening = self._scoop_cuff(t, width)
                u = ramp(t, 0.0, 0.83)
                self.xyz = (1.0 - u) * self.home + u * contact
                self.rotation = wp.quat_slerp(self.home_rotation, rotation, float(u))
                self.opening = (1.0 - u) * self.home_width + u * opening
                return
            u = ramp(t, 0.0, 0.85)
            if self.correction_rim.size:
                # Center in free space before descending to the raised lip.
                # A sweep across the folded plies changes their registration.
                hover = np.r_[self.site, self.floor + 0.055 * (1.0 - ramp(t, 0.85, 1.6))]
                self.xyz = (1 - u) * self.home + u * hover
                self.rotation = wp.quat_slerp(self.home_rotation, upright, float(u))
                opening = 0.030 - 0.0299 * ramp(t, 1.86, 2.35)
                self.opening = (1 - u) * self.home_width + u * opening
                return
            dist = 0.020 - 0.009 * ramp(t, 0.85, 1.5) - 0.011 * ramp(t, 1.5, 1.92)
            hover = np.r_[
                self.site + np.array([self.side * dist, 0.0]), self.floor + 0.055 * (1.0 - ramp(t, 0.85, 1.5))
            ]
            self.xyz = (1 - u) * self.home + u * hover
            self.rotation = wp.quat_slerp(self.home_rotation, upright, float(u))
            self.opening = (1 - u) * self.home_width + u * (0.040 - 0.0399 * ramp(t, 1.92, 2.4))
            return

        if self.correction_rim.size:
            self.phase = "grasp cuff corner"
            self.opening = 0.0001
            if t >= 2.82:
                self._begin_withdrawal(now, width)
            return
        self.phase = "carry"
        travel = self.dest - self.site
        # Both cuffs spring back toward their outer seams after opening.
        # Allow for that travel only when planning the turn and release.
        # All checks on the released shirt use the measured positions.
        recoil = 0.005 if self.sewn_grasp else 0.0
        allowance = (0.008 + recoil, 0.005) if self.side < 0 else (-0.005 - recoil, -0.003)
        travel += np.array(allowance) * ramp(t, 3.18, 4.20)
        progress = ramp(t, 2.5, 4.7)
        angle = np.pi * progress
        f = 0.5 * (1.0 - np.cos(angle)) + 0.16 * ramp(t, 2.5, 2.95) * (1.0 - ramp(t, 3.0, 4.7))
        pitch = -48.0 * ramp(t, 2.5, 3.25)
        if self.sewn_grasp:
            # The back of the wide housing swings down as the sewn cuff
            # approaches the table. Roll it clear before the final turn.
            pitch += 6.0 * ramp(t, 3.76, 4.26)
        else:
            # Raise the outside of the wrist clear of the table on approach.
            pitch += 13.0 * ramp(t, 3.63, 4.27)
            # A second pinch starts farther inboard on a raised rim.
            pitch += 18.0 * ramp(t, 3.76, 4.48)
        self.rotation = self._orientation(pitch)
        nose = np.r_[
            self.site + f * travel + self.placement_offset,
            self.floor - 0.00977 + 0.27 * np.linalg.norm(travel) * np.sin(angle) + 0.004 * ramp(t, 2.6, 3.1),
        ]
        nose += self.pad_offset * (1.0 - ramp(t, 3.95, 4.7))
        nose[1] += self.along_crease
        nose[:2] += self.tangent_offset
        if self.turn_origin is not None:
            nose[:2] = (
                self.turn_origin
                + self.landing_offset * ramp(t, self.turn_start, self.turn_start + 0.42)
                + self.placement_offset
            )
        self.xyz = nose - np.asarray(wp.quat_rotate(self.rotation, wp.vec3(0, 0, 0.00977)))
        if self.sewn_grasp and self.contact_pivot is not None and self.turn_start is not None and t >= self.turn_start:
            # Straighten the stock jaws around the measured purchase while
            # still above the torso. Landing at the original pitch inserts
            # the lower finger into the cuff, which can lift the ply again.
            turn = float(ramp(t, self.turn_start, self.turn_start + (0.48 if self.turn_origin is not None else 0.70)))
            release_rotation = wp.quat_slerp(self.rotation, self._orientation(-6.0), turn)
            pivot = wp.vec3(*self.contact_pivot)
            self.xyz += np.asarray(wp.quat_rotate(self.rotation, pivot)) - np.asarray(
                wp.quat_rotate(release_rotation, pivot)
            )
            clearance = 0.006 * turn
            self.xyz[2] = max(self.xyz[2], self.pad_support(release_rotation, width)[1]) + clearance
            self.rotation = release_rotation
        self.opening = 0.0001
        if frame % 3 == 0 and t >= 2.62:
            ids, local = pinched(self.arm, self.patch)
            if self.sewn_grasp and len(ids) >= 2 and (self.turn_start is None or t < self.turn_start):
                self.contact_pivot = np.median(local, axis=0)
                if t < 3.95:
                    # Material near the tip can pry the racks open as the cuff
                    # accelerates. Follow its measured purchase into the flat
                    # portion of the stock faces while centering the clamp.
                    across = self.contact_pivot[1]
                    across -= np.clip(across, -0.0012, 0.0012)
                    depth = max(0.0, self.contact_pivot[2] - 0.0063)
                    shift = wp.vec3(
                        0.0, float(np.clip(0.35 * across, -0.0005, 0.0005)), float(min(0.00055, 0.28 * depth))
                    )
                    self.pad_offset += np.asarray(wp.quat_rotate(self.rotation, shift))
                    self.pad_offset *= min(1.0, 0.006 / max(1.0e-9, np.linalg.norm(self.pad_offset)))
                if (
                    self.turn_start is None
                    and t >= 3.99
                    and (self._both_plies_placed(x, 0.013, recoil=recoil) or t >= 4.55)
                ):
                    # Once both plies arrive, finish the wrist rotation
                    # about this purchase and follow the remaining gap.
                    self.turn_start = t
                    self.turn_origin = nose[:2].copy()
                    error = x[self.partners, :2] - x[self.rim, :2]
                    error[:, 0] -= self.side * recoil
                    self.landing_offset = np.clip(np.median(error, axis=0), -0.008, 0.008)
                    self.placement_offset[:] = 0.0
            if 3.2 <= t <= 4.30 and len(ids) >= 2:
                # Remove drift parallel to the crease while the sleeve is
                # still airborne. After touchdown, dragging a misaligned cuff
                # also moves the torso. Ignore small offsets on a first lift.
                miss = x[self.partners, 1] - x[self.rim, 1]
                error = np.median(miss)
                if self.sewn_grasp:
                    error -= np.clip(error, -0.006, 0.006)
                shift = np.clip(0.20 * error, -0.0010, 0.0010)
                self.along_crease = np.clip(self.along_crease + shift, -0.012, 0.012)
            self.empty = 0 if len(ids) >= 2 else self.empty + 1
            if self.reseat_patches:
                loaded = all(np.count_nonzero(patch[ids]) >= 2 for _, _, patch in self.reseat_patches)
                self.reseat_samples = self.reseat_samples + 1 if loaded and self._rim_advanced(x) else 0
                self.reseated |= self.reseat_samples >= 3
            if self.correction_rim.size:
                # A small corrective grasp can seat an already transferred
                # cuff. Require sustained opposed material contact and a
                # measured improvement in the original failed region.
                self.correction_samples = self.correction_samples + 1 if len(ids) >= 2 else 0
                self.corrected_under_load |= self.correction_samples >= 3 and self._correction_improved(x)
            if len(ids) >= 2:
                if 3.87 <= t < 4.68 and not self._both_plies_placed(x, 0.012):
                    self._turn_cuff_toward_backing(x, ids)
                moved = x[ids] - self.original[ids]
                # Stop carrying as soon as both plies are above their receiving
                # patch and close in 3D. Continuing to drive can peel the rim.
                # Once the cuff is down, the wrapped fabric can stop the
                # loaded tool. Continuing to integrate placement corrections
                # then makes the wrist spring forward when the jaws open.
                # Unload at the measured pose and check both plies after release.
                stalled = False
                if self.sewn_grasp and t >= 4.60:
                    tip, orientation = tool_pose(self.arm)
                    if np.linalg.norm(tip - self.xyz) > 0.012:
                        self.xyz, self.rotation = tip, orientation
                        stalled = True
                if stalled or (
                    (self.reseated or (t >= 3.99 and self.reached))
                    and self._both_plies_placed(x, 0.0135, recoil=recoil)
                    and self.plies_still_paired(x)
                ):
                    self.axial_release = True
                    self.release_width = width
                    # The sewn corner wraps around the inner face. Clear
                    # both layers before the upright fingers lift away.
                    relief = 0.016 if self.sewn_grasp else 0.008
                    self.release_gap = min(0.028, width + relief)
                    self._begin_withdrawal(now, width)
                    return
                if t >= 4.60:
                    # Release with a placement margin for the small elastic
                    # relaxation after opening, and verify it again once clear.
                    seat = self.sewn_grasp or self._seat_contact(x)
                    if self._both_plies_placed(x, 0.012) and (seat or t >= 5.23):
                        if self.seated_since is None:
                            self.seated_since = now
                    else:
                        self.seated_since = None
                        if self.sewn_grasp:
                            self._align_cuff(x)
                self.lifted |= np.median(moved[:, 2]) >= 0.005
                self.reached |= self.lifted and np.median(moved[:, :2] @ travel) >= 0.72 * (travel @ travel)
                self.carried_cuff |= self.reached
            if self.empty >= 3:
                self._begin_withdrawal(now, width)
        if self.sewn_grasp and t < 3.25 and self.withdraw is None:
            # Lift from the seated stock jaws and ease into the ordinary
            # side-turn path over its first rising section.
            start, rotation, _ = self._scoop_cuff(2.5, width)
            u = ramp(t, 2.5, 3.25)
            self.xyz += (1.0 - u) * (start - np.r_[self.site, self.floor])
            self.rotation = wp.quat_slerp(rotation, self.rotation, float(u))
            # Lift before rolling. The heel sweeps down during the first
            # part of this rotation while the loaded wrist still trails.
            self.xyz[2] += 0.005 * ramp(t, 2.50, 2.68) * (1.0 - ramp(t, 3.00, 3.25))
        if self.sewn_grasp and t < 3.95:
            self.xyz[2] = max(self.xyz[2], self.pad_support(self.rotation, width)[1] + 0.00065)
        turned = self.turn_origin is None or t >= self.turn_start + 0.49
        settled = turned and self.seated_since is not None and now - self.seated_since >= 0.10
        if t >= 5.75 or (t >= 4.84 and settled):
            self._begin_withdrawal(now, width)


class CuffPress:
    """Smooth the folded sleeve against the torso with the closed stock pads."""

    duration = 2.15

    def __init__(self, hand, particles, pad_support):
        self.arm = hand.arm
        self.start = hand.xyz.copy()
        self.angle = hand.rotation
        self.opening = hand.opening
        self.upright = upright_grasp_rotation(self.angle)
        self.floor = pad_support(self.upright, 0.002)[1]
        # Begin outside the loose cuff and slide inwards to take up slack.
        self.xy = np.median(particles[hand.rim, :2], axis=0) + np.array([hand.side * 0.010, -0.003])
        self.stroke = np.array([-hand.side * 0.012, 0.004])
        patch = np.linalg.norm(particles[:, :2] - self.xy, axis=1) < 0.014
        surface = np.quantile(particles[patch, 2], 0.86) if patch.any() else 0.0
        self.height = self.floor + surface + 0.0002

    def sample(self, elapsed, force, positions, rotations, openings):
        # Admittance control of the wrist normal to the table. Only the
        # gravity-loaded fabric and the pads provide resistance to this stroke.
        if 0.64 <= elapsed <= 1.71:
            self.height += np.clip((force - 1.6) * 0.00024, -0.00042, 0.00064)
            self.height = np.clip(self.height, self.floor + 0.003, self.floor + 0.032)
        z = self.height + 0.042 * (1.0 - ramp(elapsed, 0.34, 0.70)) + 0.064 * ramp(elapsed, 1.72, self.duration)
        goal = np.r_[self.xy + self.stroke * ramp(elapsed, 0.94, 1.65), z]
        u = ramp(elapsed, 0.0, 0.41)
        positions[self.arm] = (1.0 - u) * self.start + u * goal
        openings[self.arm] = (1.0 - u) * self.opening + u * 0.002
        rotations[self.arm] = wp.quat_slerp(self.angle, self.upright, float(u))


class SleeveFolds:
    # Duration includes three complete grasp attempts and withdrawal.
    max_duration = 21.0

    def __init__(self, pattern, rims, seam, upper, creases, positions, rotations, openings, pad_support):
        self.hands = [
            _Sleeve(i, pattern, rims[i], seam, upper, creases[i], positions[i], rotations[i], openings[i], pad_support)
            for i in range(2)
        ]

    @property
    def phase(self):
        return [h.phase for h in self.hands]

    @property
    def finished(self):
        return [h.finished for h in self.hands]

    @property
    def placed(self):
        return [h.placed for h in self.hands]

    def sample(self, elapsed, frame, x, pinched, widths, clear_pose, seating_finger, tool_pose):
        for hand in self.hands:
            hand.sample(elapsed, frame, x, pinched, widths[hand.arm], clear_pose, seating_finger, tool_pose)
        if all(self.finished):
            # One arm can finish earlier. Recheck both original cuffs on the
            # same frame after the other gripper has released the garment.
            for hand in self.hands:
                if clear_pose(hand.arm, x) is None:
                    hand.placed = False
                    hand.finished = True
                elif not hand.placed or not hand._both_plies_placed(x) or not hand.plies_still_paired(x):
                    hand.placed = False
                    hand.finished = hand.supported(x) or hand.attempt >= 3
                    if not hand.finished:
                        hand._locate(elapsed, x)
        return (
            np.array([h.xyz for h in self.hands]),
            [h.rotation for h in self.hands],
            np.array([h.opening for h in self.hands]),
        )
