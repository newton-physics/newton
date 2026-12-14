# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Workspace grasps and crease trajectories for the two ends of the shirt."""

import numpy as np
import warp as wp

from newton.examples.cloth._piper import ramp, tool_rotation


def _approach(start, target, time, spread_first):
    progress = ramp(time, 0.0, 0.98)
    xyz = (1.0 - progress) * start + progress * target
    if spread_first:
        # Coming from opposite ends of a side fold, the wrist housings pass
        # each other lengthwise. Give them lateral clearance before that pass.
        lateral = ramp(time, 0.0, 0.65)
        along = ramp(time, 0.30, 0.98)
        xyz[0] = start[0] + lateral * (target[0] - start[0])
        xyz[1] = start[1] + along * (target[1] - start[1])
    return xyz


def _seat_offsets(particles, panels, sites, crosswise, inward, allowance):
    axes = np.column_stack((crosswise, inward))
    middle = sites.mean(axis=0) @ crosswise
    seat = np.zeros((2, 2))
    for arm in range(2):
        offsets = []
        for edge, backing in panels:
            half = (particles[edge, :2] @ crosswise < middle) == (arm == 0)
            if np.any(half):
                offsets.append((particles[backing[half], :2] - particles[edge[half], :2]) @ axes)
        if offsets:
            # A free edge can bow between the grasps. Keep the two plies
            # distinct when measuring which one still trails its backing.
            across = np.median(np.concatenate(offsets)[:, 0])
            along = max(np.quantile(delta[:, 1], 0.70) for delta in offsets)
            seat[arm] = axes @ np.clip([across, along + allowance], [-0.008, -0.018], [0.008, 0.022])
    return seat


class _Release:
    """Retract each open wrist only while neither of its stock fingers bears cloth."""

    def __init__(self):
        self.last_time = None
        self.free_frames = np.zeros(2, dtype=int)
        self.withdraw_time = np.zeros(2)

    def sample(self, time, opens_at, openings, fingers_loaded):
        if time >= opens_at:
            dt = 0.0 if self.last_time is None else max(0.0, time - self.last_time)
            for arm in range(2):
                # An open tubular hem can hang from a single tine after all
                # opposed pressure is gone. Keep this wrist at its current
                # withdrawal height for as long as either finger carries cloth.
                free = openings[arm] >= 0.015 and not fingers_loaded(arm)
                self.free_frames[arm] = self.free_frames[arm] + 1 if free else 0
                if self.free_frames[arm] > 3:
                    self.withdraw_time[arm] += dt
            self.last_time = time
        return ramp(self.withdraw_time, 0.0, 0.65)


def edge_travel(arm, particles, panels, sites, crosswise, inward):
    """Measure the displacement from each native ply to its stationary backing in a grasp lane."""
    travel = []
    for edge, backing in panels:
        across = np.abs((particles[edge, :2] - sites[arm]) @ crosswise)
        lane = across <= across.min() + 0.020
        delta = (particles[backing[lane], :2] - particles[edge[lane], :2]) @ inward
        travel.append(np.median(delta))
    return np.mean(travel)


class PacketFold:
    """Slide the lower stock fingers beneath an exposed stack to turn it over."""

    duration = 7.55
    lift_time = 3.06
    carry_interval = (3.42, 5.94)
    seat_interval = (5.29, 5.89)
    opening = 0.044

    def __init__(
        self, particles, edge_ids, axes, origin, crease, previous, rotations, pad_support, attempt, open_hem=False
    ):
        self.previous = previous.copy()
        self.spread_first = previous[1, 0] - previous[0, 0] < 0.075
        self.previous_rotations = rotations.copy()
        self.inward = axes[:, 1]
        self.across = axes[:, 0]
        self.open_hem = open_hem
        self.held_offsets = [None, None]
        self.seat = None
        self.surface = np.full(2, 0.0124)
        local = (particles[:, :2] - origin) @ axes
        rim = local[edge_ids]
        lo, hi = np.quantile(rim[:, 0], (0.015, 0.985))
        # After a miss the turn can move or wrinkle. Sense its edge again,
        # and try slightly farther inboard on a fresh section of the material.
        inset = 0.014 if attempt == 1 else 0.020
        half_span = min(0.063, max(0.0, 0.5 * (hi - lo) - inset))
        if self.open_hem and attempt == 1:
            # Leave enough room between the two wrists as the hem rolls over.
            half_span = max(half_span, 0.040)
        across = (lo + hi) * 0.5 + np.array([-half_span, half_span])
        self.sites = np.empty((2, 2))
        self.direction = []
        self.rotations = []
        self.pad_support = pad_support
        yaw = np.deg2rad(30.0)
        pitch = np.deg2rad(47.0)
        for arm, x in enumerate(across):
            # Find the outside of the actual stack in this hand's lane. Other
            # regions may stick out near an unfinished sleeve or collar fold.
            offset = np.abs(local[:, 0] - x)
            lane = local[offset <= offset.min() + 0.009, 1]
            edge = np.quantile(lane, 0.008)
            self.sites[arm] = origin + axes @ np.array([x, edge])
            side = 1 - 2 * arm
            direction = self.inward * np.cos(yaw) + side * axes[:, 0] * np.sin(yaw)
            self.direction.append(direction)
            forward = np.r_[direction * np.cos(pitch), -np.sin(pitch)]
            closing = side * np.r_[direction * np.sin(pitch), np.cos(pitch)]
            self.rotations.append(tool_rotation(forward, closing))
        self.direction = np.asarray(self.direction)
        self.travel = 2.0 * (crease - (self.sites - origin) @ self.inward)
        self.grasp_centers = self.sites + self.direction * 0.009
        # Register the landing in TCP coordinates. Once the fingers load the
        # fabric, its measured depth in the jaws refines this first estimate.
        closed_toes = np.asarray([pad_support(q, 0.00005)[0] for q in self.rotations])
        loaded_centers = self.sites + self.direction * 0.023 - closed_toes
        self.landing = loaded_centers + np.outer(self.travel, self.inward)
        self.release = _Release()
        self.finished = False
        self.retracted = False

    def register_seat(self, particles, panels):
        self.seat = _seat_offsets(particles, panels, self.sites, self.across, self.inward, 0.002)
        backing = np.concatenate([fixed for _, fixed in panels])
        for arm in range(2):
            across = np.abs((particles[backing, :2] - self.grasp_centers[arm]) @ self.across)
            local = backing[across <= across.min() + 0.018]
            self.surface[arm] = np.clip(np.quantile(particles[local, 2], 0.75) + 0.001, 0.003, 0.018)

    def _roll_hem(self, arm, time, point, opening, measured_opening, pinched):
        # The bottom finger can remain inside an open tubular shirt even
        # after the racks separate. Rotate about the crease direction to
        # keep the two hands spread as the tips turn down for release.
        rotation = self.rotations[arm]
        amount = ramp(time, 3.84, 5.43)
        turn = wp.quat_from_axis_angle(wp.vec3(*self.across, 0.0), float(-np.deg2rad(57.0) * amount))
        turned = turn * rotation
        if self.held_offsets[arm] is None:
            ids, points = pinched(arm)
            self.held_offsets[arm] = wp.vec3(*np.median(points, axis=0)) if len(ids) else wp.vec3()
        # Rotate around the measured purchase inside the stock fingers.
        offset = self.held_offsets[arm]
        point += np.asarray(wp.quat_rotate(rotation, offset)) - np.asarray(wp.quat_rotate(turned, offset))
        point[:2] += (2 * arm - 1) * self.across * 0.008 * ramp(time, 4.14, 5.40)
        point[:2] -= 0.005 * self.across * ramp(time, 4.38, 5.43)
        floor = max(self.pad_support(turned, w)[1] for w in (opening, measured_opening))
        # Seat the outer bend before the rack opens. Keep the lower pad
        # clear of the table even if the measured backing is unusually thin.
        seating = (0.002 if self.open_hem else -0.002) * ramp(time, 5.22, 5.78)
        point[2] = max(max(point[2], floor + 0.0015) + seating, floor + 0.0015)
        point[:2] -= 0.021 * self.inward * ramp(time, 4.21, 5.88)
        # Use less jaw travel at the closed edge. The taller stack needs
        # more vertical clearance before the fingers can leave it behind.
        if self.open_hem:
            retract = ramp(time, 6.15, 6.78)
            point[:2] += (2 * arm - 1) * self.across * 0.005 * retract
            point[2] += 0.032 * retract
        else:
            # Pull the nose back along the finger as the free pad opens.
            point[2] += 0.006 * ramp(time, 5.28, 5.89)
            point[:2] += 0.035 * self.inward * ramp(time, 4.38, 5.92)
            point[:2] += (2 * arm - 1) * self.across * 0.001 * ramp(time, 6.13, 6.65)
            point[:2] += 0.012 * self.inward * ramp(time, 5.85, 6.38)
            point[2] += 0.040 * ramp(time, 6.24, 6.82)
        return turned

    def sample(self, time, measured_openings, pinched, fingers_loaded):
        """Return Cartesian TCP poses and rack openings without prescribing any cloth motion."""
        if not self.open_hem:
            # Ease into the release while the loaded layers slide into place.
            # The clock stays monotonic and both wrists continue moving.
            time -= 0.31 * ramp(time, 5.83, 6.68)
        squeeze = ramp(time, 2.10, 2.67)
        release = ramp(time, 5.98, 6.35)
        withdraw = self.release.sample(time, 6.35, measured_openings, fingers_loaded)
        self.retracted = np.all(withdraw >= 1.0)
        width = self.opening * (1.0 - squeeze) + 0.00005 * squeeze + (0.020 if self.open_hem else 0.024) * release
        inset = -0.028 + 0.039 * ramp(time, 1.45, 2.10) + 0.003 * ramp(time, 2.68, 3.35)
        angle = np.pi * ramp(time, self.carry_interval[0], 5.35)
        travel = 0.5 * (1.0 - np.cos(angle))
        # The loaded racks can lag the close command. Allow for the
        # downward deflection of the lower nose while taking up the load.
        approach_clearance = 0.0005 + 0.004 * ramp(time, 2.12, 2.52)
        if not self.open_hem:
            # The lower nose takes load earlier under the folded packet.
            approach_clearance += 0.0012 * ramp(time, 1.54, 1.92)
        z = (
            approach_clearance
            + 0.054 * (1.0 - ramp(time, 0.98, 1.45))
            + 0.008 * ramp(time, self.lift_time, 3.40)
            + 0.042 * np.sin(angle)
            + 0.004 * travel
        )
        positions = np.empty((2, 3))
        angles = self.rotations.copy()
        approach = ramp(time, 0.0, 0.98)
        for arm, rotation in enumerate(self.rotations):
            path_width = width
            support_width = max(width, measured_openings[arm])
            if time > 5.98:
                # Open around the held hem without translating the TCP with
                # the former lower finger. The turned CAD clears the table.
                path_width = support_width = 0.00005
            toe, height = self.pad_support(rotation, path_width)
            if support_width > path_width:
                height = self.pad_support(rotation, support_width)[1]
            positions[arm, :2] = (
                self.sites[arm] + self.direction[arm] * inset - toe + self.inward * self.travel[arm] * travel
            )
            seat = ramp(time, *self.seat_interval)
            if self.seat is not None:
                positions[arm, :2] += seat * self.seat[arm]
            positions[arm, 2] = height + z + seat * (self.surface[arm] - 0.0124) + 0.060 * withdraw[arm]
            if time > 3.84:
                angles[arm] = self._roll_hem(arm, time, positions[arm], width, measured_openings[arm], pinched)
            if time < 0.98:
                positions[arm] = _approach(self.previous[arm], positions[arm], time, self.spread_first)
                angles[arm] = wp.quat_slerp(self.previous_rotations[arm], rotation, float(approach))
        return positions, angles, np.full(2, width)
