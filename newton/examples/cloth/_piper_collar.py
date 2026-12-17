# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Fold the neckline by gathering the exposed sewn edges of both shoulders."""

import numpy as np
import warp as wp

from newton.examples.cloth._piper import ramp, tool_rotation
from newton.examples.cloth._piper_fold import _Release


class CollarFold:
    duration = 7.5
    opening = 0.034
    lift_time = (153 - 15) / 60
    closure_interval = (85 / 60, 130 / 60)
    carry_interval = (167 / 60, 318 / 60)
    release_interval = (318 / 60, 342 / 60)

    def __init__(self, pattern, particles, rotation, origin, scale, side_seam, arms):
        self.pattern = pattern
        self.axes = rotation
        self.origin = origin
        self.arms = arms
        self.crease = 0.0525 * scale
        self.inward = -rotation[:, 1]
        self.closing = np.r_[self.inward, 0.0]
        self.span_axis = np.r_[rotation[:, 0], 0.0]

        # Only the shoulder stitches join both panels. A previously folded
        # sleeve can cover part of a stitch line, so choose its exposed end.
        seam = side_seam & (pattern[:, 1] > 0.095 * scale)
        candidates = []
        for side in (-1, 1):
            x = side * pattern[:, 0]
            sites = []
            for index in np.flatnonzero(seam & (x >= 0.024 * scale) & (x <= 0.041 * scale)):
                point = particles[index]
                patch = np.linalg.norm(particles[:, :2] - point[:2], axis=1) < 0.010
                cover = np.max(particles[patch, 2]) - point[2]
                sites.append((index, cover + 0.05 * abs(x[index] - 0.035 * scale)))
            candidates.append(sites)
        pairs = []
        for left, left_cost in candidates[0]:
            for right, right_cost in candidates[1]:
                span = (particles[right] - particles[left]) @ self.span_axis
                pairs.append((max(0.0, 0.085 - span), left_cost + right_cost, left, right))
        _, _, left, right = min(pairs)
        self.shoulders = [left, right]
        edges = particles[self.shoulders, :2]
        self.edges = edges
        self.outside = edges - 0.005 * self.inward
        self.high_positions = np.column_stack((self.outside, np.full(2, 0.072)))
        self.hover_rotations = [self._rotation(i, position, 0.0) for i, position in enumerate(self.high_positions)]
        self._separate_hands(self.high_positions, self.hover_rotations, self.opening)
        local = (edges - origin) @ rotation
        local[:, 1] = 2.0 * self.crease - local[:, 1]
        self.place = local @ rotation.T + origin
        self.place_height = np.full(2, 0.016)
        self.measured = False
        self.loaded_at_release = None
        self.release = _Release()
        self.retracted = False
        self.empty_frames = np.zeros(2, dtype=int)
        self.empty_hand_withdrawal = None
        self.previous_targets = None

    def _separate_hands(self, positions, rotations, width, fixed_arm=None):
        # Project conservative bounds of the original link6 housing and both
        # opened fingers, in the link6 TCP frame, onto one separating axis.
        axes = np.array([wp.quat_rotate_inv(r, wp.vec3(*self.span_axis)) for r in rotations])
        palm_center = axes @ np.array([-0.00475, 0.0, -0.0965])
        palm_radius = np.abs(axes) @ np.array([0.036, 0.073, 0.0345])
        finger_center = -0.02825 * axes[:, 2]
        finger_radius = np.abs(axes) @ np.array([0.0285, 0.025, 0.039]) + 0.5 * width * np.abs(axes[:, 1])
        left = max(palm_center[0] + palm_radius[0], finger_center[0] + finger_radius[0])
        right = min(palm_center[1] - palm_radius[1], finger_center[1] - finger_radius[1])
        span = (positions[1] - positions[0]) @ self.span_axis
        correction = 0.5 * max(0.0, left - right + 0.005 - span) * self.span_axis
        if fixed_arm is None:
            positions[0] -= correction
            positions[1] += correction
        else:
            positions[1 - fixed_arm] += (2.0 if fixed_arm == 0 else -2.0) * correction

    def _clear_empty_hand(self, elapsed, pinched_material, fingers_loaded, positions, rotations, widths):
        if self.empty_hand_withdrawal is None and self.previous_targets is not None:
            start, end = self.carry_interval
            if start <= elapsed < end:
                held = np.array([len(pinched_material(i)[0]) > 0 for i in range(2)])
                clear = [not held[i] and not fingers_loaded(i) for i in range(2)]
                self.empty_frames = np.where(clear, self.empty_frames + 1, 0)
                if np.any(held) and np.max(self.empty_frames) >= 3:
                    arm = int(np.argmax(self.empty_frames))
                    xyz, angles, openings = self.previous_targets
                    self.empty_hand_withdrawal = arm, elapsed, xyz[arm].copy(), angles[arm], openings[arm]
        if self.empty_hand_withdrawal is not None:
            arm, start, xyz, angle, opening = self.empty_hand_withdrawal
            travel = ramp(elapsed, start, start + 0.6)
            positions[arm] = xyz
            positions[arm, 2] += travel * (max(0.092, xyz[2] + 0.022) - xyz[2])
            rotations[arm] = angle
            widths[arm] = opening + travel * (0.038 - opening)
            # Give all additional clearance to the empty hand so the other
            # hand can finish placing the material it is still holding.
            self._separate_hands(positions, rotations, widths, fixed_arm=1 - arm)
        self.previous_targets = positions, rotations, widths

    def _rotation(self, arm, position, pitch):
        up = np.array([0.0, 0.0, 1.0])
        angle = np.radians(pitch)
        normal = np.cos(angle) * self.closing + np.sin(angle) * up
        forward = np.sin(angle) * self.closing - np.cos(angle) * up
        radial = np.r_[position[:2] - self.arms.base_xy[arm], 0.0]
        radial /= max(1.0e-6, np.linalg.norm(radial))
        blend = np.clip((position[2] - 0.025) / 0.060, 0.0, 1.0)
        tilt = np.radians(14.0)
        forward = (1.0 - blend) * forward + blend * (np.sin(tilt) * radial - np.cos(tilt) * up)
        if normal[1] * (1 - 2 * arm) < 0.0:
            normal = -normal
        return tool_rotation(forward, normal)

    def _measure(self, pinched_material, particles):
        for arm in range(2):
            ids, local = pinched_material(arm)
            if len(ids):
                # Preserve the transverse registration already achieved by
                # the side folds. Reflect the held material across the crease.
                expected = (particles[ids, :2] - self.origin) @ self.axes
                expected[:, 1] = 2.0 * self.crease - self.pattern[ids, 1]
                pose = self._rotation(arm, np.r_[self.place[arm], self.place_height[arm]], -19.0)
                carried = local @ np.asarray(wp.quat_to_matrix(pose)).reshape(3, 3).T
                self.place[arm] = np.median(expected @ self.axes.T + self.origin - carried[:, :2], axis=0)
            nearby = np.linalg.norm(particles[:, :2] - self.place[arm], axis=1) < 0.015
            surface = np.quantile(particles[nearby, 2], 0.6) if np.any(nearby) else 0.0
            self.place_height[arm] = np.clip(surface + 0.005, 0.018, 0.023)
            self.place[arm] += self.inward * 0.006
        self.measured = True

    def sample(self, elapsed_after_transit, pinched_material, particle_q, measured_openings, fingers_loaded):
        """Return TCP poses and openings after both wrists reach their high approach poses."""
        frame = 15.0 + 60.0 * elapsed_after_transit
        # Work in the shirt frame. Advance the low toe below the shoulder
        # stitch, then lift as the upper jaw closes. The height depends on
        # the actual aperture of the loaded stock fingers.
        z = np.empty(2)
        width = self.opening
        if frame < 333:
            # Finish rotating the wrist, then pause briefly as the shoulder
            # settles. Advancing at this point pushes the hem back open.
            frame = min(frame, 327.0)
            width += ramp(frame, 100, 143) * (0.0001 - width)
            # Roll the wrists into the fold while the loaded cloth changes
            # direction. Straighten them before opening above the stack.
            pitch = 14 * ramp(frame, 15, 53) + 20 * ramp(frame, 234, 278) - 34 * ramp(frame, 296, 327)
            # Rock the low jaw back as the racks begin to close. This
            # unloads the toe before the upper pad reaches the fabric.
            rock = ramp(frame, 100, 101)
            advance = -0.014 + (0.015 - 0.001 * rock) * ramp(frame, 59, 104)
            advance += 0.008 * ramp(frame, 139, 188)
            if frame >= 182 and not self.measured:
                self._measure(pinched_material, particle_q.numpy())
            angle = np.pi * ramp(frame, 182, 355)
            # Start translating while there is slack in the lifted edge.
            # Lower the packet before straightening out the last wrinkles.
            u = 0.5 * (1.0 - np.cos(angle)) + 0.09 * ramp(frame, 183, 245) * (1.0 - ramp(frame, 246, 301))
            seat = ramp(frame, 233, 322)
            xy = self.edges.copy()
            for arm in range(2):
                rot = self._rotation(arm, np.r_[self.edges[arm], 0.018], pitch)
                toe, height = self.arms.pad_support(rot, max(width, measured_openings[arm]))
                approach = ramp(frame, 15, 52)
                # Align on the seam once the low toe finishes approaching.
                # The two shoulders can be skewed after the side folds.
                pick = self.edges[arm] + advance * self.inward - toe
                if frame >= 50.5:
                    offset = (self.edges.mean(axis=0) - self.edges[arm]) @ self.inward
                    pick = self.edges[arm] + (advance + np.clip(offset, -0.005, 0.005) - 0.0015) * self.inward - toe
                origin = (1.0 - approach) * self.outside[arm] + approach * pick
                xy[arm] = (1.0 - u) * origin + u * self.place[arm]
                xy[arm] -= 0.004 * self.inward * seat
                # The left shoulder lands on the earlier side fold. Stop
                # 6 mm short to avoid pulling it out of the pads.
                if arm == 0:
                    xy[arm] -= 0.006 * self.inward * ramp(frame, 290, 318)
                takeup = 0.0007 + 0.00045 * rock + 0.0025 * ramp(frame, 100, 142) + 0.005 * ramp(frame, 147, 180)
                z[arm] = (
                    (1.0 - u) * (height + takeup) + u * self.place_height[arm] + (0.033 - 0.022 * seat) * np.sin(angle)
                )
                z[arm] += (0.072 - z[arm]) * (1.0 - ramp(frame, 15, 60))
        else:
            if self.loaded_at_release is None:
                positions = self.previous_targets[0]
                self.place = positions[:, :2].copy()
                self.place_height = positions[:, 2].copy()
                self.loaded_at_release = np.array([fingers_loaded(arm) for arm in range(2)])
            held = self.loaded_at_release
            opening = ramp(frame, 333, 358)
            draw = ramp(frame, 348, 376)
            # Hold the outer pad nearly stationary as the jaws part.
            # Move up before the inner pad can push into the opposite hem.
            clearing = self.release.sample(
                elapsed_after_transit, self.release_interval[1], measured_openings, fingers_loaded
            )
            self.retracted = np.all(clearing >= 1)
            xy = self.place.copy()
            xy[held] += (0.008 * opening - 0.003 * draw) * self.inward
            z = self.place_height + 0.032 * ramp(frame, 342, 363) + 0.052 * clearing
            pitch = 0.0
            width = 0.0001 * (1.0 - opening) + 0.0165 * opening
        positions = np.column_stack((xy, z))
        pitches = np.broadcast_to(pitch, (2,))
        widths = np.broadcast_to(width, (2,)).copy()
        rotations = [self._rotation(i, position, pitches[i]) for i, position in enumerate(positions)]
        if frame >= 333:
            for arm, rotation in enumerate(rotations):
                gap = max(widths[arm], measured_openings[arm])
                positions[arm, 2] = max(positions[arm, 2], self.arms.pad_support(rotation, gap)[1] + 0.0005)
        self._separate_hands(positions, rotations, widths)
        self._clear_empty_hand(elapsed_after_transit, pinched_material, fingers_loaded, positions, rotations, widths)
        return positions, rotations, widths
