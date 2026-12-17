# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Minimum vertical lift of a stock PiPER CAD reference above a deforming backing mesh."""

from itertools import product

import numpy as np
import warp as wp
from scipy.spatial import ConvexHull

import newton


def _cross2(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _vertex_gap(points, faces, sign):
    # Compare each vertex over the other triangle's projected interior.
    start, e1, e2 = faces[:, :1], faces[:, 1:2] - faces[:, :1], faces[:, 2:3] - faces[:, :1]
    relative = points - start
    det = _cross2(e1, e2)
    det = np.where(abs(det) > 1.0e-14, det, np.nan)
    u, v = _cross2(relative, e2) / det, _cross2(e1, relative) / det
    inside = (u >= -1.0e-8) & (v >= -1.0e-8) & (u + v <= 1.0 + 1.0e-8)
    gap = sign * (relative[..., 2] - u * e1[..., 2] - v * e2[..., 2])
    return np.max(np.where(inside, gap, 0.0), initial=0.0)


def _overlap_gap(cloth, tool):
    # Heights vary linearly on each triangle. Their maximum difference occurs
    # at an enclosed vertex or at one of the nine pairs of intersecting edges.
    first, second = cloth[:, :, None, :], tool[:, None, :, :]
    a = np.roll(first, -1, axis=1) - first
    b = np.roll(second, -1, axis=2) - second
    delta = second - first
    det = _cross2(a, b)
    det = np.where(abs(det) > 1.0e-14, det, np.nan)
    u, v = _cross2(delta, b) / det, _cross2(delta, a) / det
    cross = (u >= 0.0) & (u <= 1.0) & (v >= 0.0) & (v <= 1.0)
    gap = first[..., 2] + u * a[..., 2] - second[..., 2] - v * b[..., 2]
    return max(
        _vertex_gap(cloth, tool, 1.0),
        _vertex_gap(tool, cloth, -1.0),
        np.max(np.where(cross, gap, 0.0), initial=0.0),
    )


class BackingGuard:
    """Keep the full stock housing and jaws above the stationary garment during transport."""

    def __init__(self, arms, backing_faces, radius, table_z=0.0):
        self.reference = arms.model.state()
        self.preview_q = wp.empty_like(arms.ik_q)
        self.extra = np.zeros(len(arms.tip_bodies))
        self.faces = backing_faces
        self.table_z = table_z
        self.parts = []
        # A cube circumscribing the particle sphere is conservative under
        # rotation. Cache the expanded housing and jaw hulls once per stage.
        corners = radius * np.array(list(product((-1.0, 1.0), repeat=3)))
        for points in arms.pad_hulls:
            expanded = (points[:, None] + corners).reshape(-1, 3)
            hull = ConvexHull(expanded)
            self.parts.append((expanded[hull.simplices], hull.equations[:, :3]))

    def lift(self, particles, tcp, rotation, racks):
        """Return world-Z lift required at the effective Newton IK reference."""
        cloth = particles[self.faces]
        low, high = cloth.min(axis=1), cloth.max(axis=1)
        basis = np.asarray(wp.quat_to_matrix(wp.quat(*rotation))).reshape(3, 3)
        correction = 0.0
        # Measured rack offsets preserve jaw centre shifts under an asymmetric load.
        rack_offsets = (0.0, *-racks)
        for (faces, normals), offset in zip(self.parts, rack_offsets, strict=True):
            lower = (normals @ basis[2]) < -1.0e-8
            tool = faces[lower] @ basis.T + tcp + offset * basis[:, 1]
            lo, hi = tool.min(axis=1), tool.max(axis=1)
            floor = lo[:, 2].min()
            correction = max(correction, self.table_z - floor)
            mask = np.all((high[:, :2] >= lo[:, :2].min(0)) & (low[:, :2] <= hi[:, :2].max(0)), axis=1)
            mask &= high[:, 2] >= floor + correction
            if np.any(mask):
                xlo, xhi = low[mask, None, :], high[mask, None, :]
                overlap = np.all((xhi[..., :2] >= lo[:, :2]) & (xlo[..., :2] <= hi[:, :2]), axis=2)
                ci, ti = np.nonzero(overlap & (xhi[..., 2] >= lo[:, 2] + correction))
                if len(ci):
                    correction = max(correction, _overlap_gap(cloth[mask][ci], tool[ti]))
        return correction

    def clear_transport(self, arms, state, positions, rotations, dt):
        """Return table- and cloth-clear TCP commands and the largest unresolved deficit."""
        wrists = state.body_q.numpy()[arms.tip_bodies]
        measured = np.array([wp.transform_point(wp.transform(*wrist), arms.tip_offset) for wrist in wrists])
        # Preview the same bounded TCP integral as PiperArms.solve without
        # advancing it. Include the effective reference when checking clearance.
        trim = arms.tip_trim.numpy() + 10.0 * dt * (arms.previous_positions.numpy() - measured)
        trim *= np.minimum(1.0, 0.004 / np.maximum(np.linalg.norm(trim, axis=1), 1e-8))[:, None]
        particles = state.particle_q.numpy()
        racks = state.joint_q.numpy()[arms.finger_dofs]
        measured_deficit = np.array(
            [self.lift(particles, measured[i], wrists[i, 3:], racks[i]) for i in range(len(wrists))]
        )
        command = positions.copy()
        # Gradually remove previously required lift as the backing falls away.
        extra = np.maximum(0.0, self.extra - 0.030 * dt)
        residual = np.zeros(len(wrists))
        seed = arms.ik_q.numpy()
        for iteration in range(4):
            for hand, rotation in enumerate(rotations):
                target = command[hand] + trim[hand] + (0.0, 0.0, extra[hand])
                arms.positions[hand].set_target_position(0, wp.vec3(*target))
                arms.rotations[hand].set_target_rotation(0, wp.vec4(*rotation))
            self.preview_q.assign(seed)
            arms.ik.step(self.preview_q, self.preview_q, iterations=8)
            newton.eval_fk(arms.model, self.preview_q.flatten(), arms.model.joint_qd, self.reference)
            references = self.reference.body_q.numpy()[arms.tip_bodies]
            for hand, wrist in enumerate(references):
                tcp = np.asarray(wp.transform_point(wp.transform(*wrist), arms.tip_offset))
                deficit = self.lift(particles, tcp, wrist[3:], racks[hand])
                if iteration == 0 and measured_deficit[hand] > 0.001:
                    # A driven wrist can deflect under load. Give the real hand
                    # room to climb before commanding additional lateral travel.
                    advance = command[hand, :2] - measured[hand, :2]
                    distance = np.linalg.norm(advance)
                    if distance > 0.003:
                        command[hand, :2] = measured[hand, :2] + advance * 0.003 / distance
                    deficit = max(deficit, measured_deficit[hand] - (tcp[2] - measured[hand, 2]))
                residual[hand] = max(0.0, deficit)
            if iteration > 0 and np.max(residual) <= 0.00002:
                break
            if iteration < 3:
                extra += np.where(residual > 0.00002, residual + 0.00005, 0.0)
        self.extra = extra
        command[:, 2] += extra
        return command, float(np.max(residual))
