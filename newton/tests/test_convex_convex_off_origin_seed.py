# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Regression test for convex-vs-convex MPR seeding at the hull AABB centre.

Issue #5803: two separated convex hulls (~5.06 mm apart) were reported as a
single deep (-166 mm) contact when a hull's local AABB centre lies outside the
hull (common for thin, slanted, CoACD-style collision hulls).  MPR seeds at the
AABB centre, which is not guaranteed to be interior for a convex hull.  The
convex-vs-convex path must seed from the hull interior point (volume centroid),
exactly as the convex-vs-triangle-mesh path already does.
"""

from __future__ import annotations

import contextlib
import unittest
from unittest.mock import patch

import numpy as np
import warp as wp

import newton
from newton.tests.unittest_utils import add_function_test, get_test_devices, requires

# Geometry data from the issue report (metres).  Transforms use
# ((x, y, z), (qx, qy, qz, qw)).
A_VERTS = np.array(
    [
        [-0.348919, 0.19065, -0.009604],
        [-0.348886, 0.190619, -0.038818],
        [-0.348837, 0.190577, 0.081177],
        [-0.348251, 0.190036, 0.052924],
        [-0.348079, 0.189883, 0.134726],
        [-0.344826, 0.189647, -0.070865],
        [-0.332197, 0.176036, -0.09032],
        [-0.32509, 0.168898, -0.100896],
        [-0.318441, 0.162722, -0.110436],
        [-0.292768, 0.190657, -0.110433],
        [-0.228874, 0.080653, 0.135592],
        [-0.209913, 0.190516, 0.131967],
        [-0.165493, 0.149669, 0.135504],
        [-0.13789, 0.190715, -0.103516],
        [-0.051243, 0.190703, 0.007223],
        [-0.046877, 0.040782, 0.13559],
        [0.014595, -0.142446, 0.135525],
        [0.053679, -0.178258, -0.110436],
        [0.068505, -0.064572, 0.135452],
        [0.074526, -0.197278, -0.080773],
        [0.111614, -0.230954, -0.028112],
        [0.11669, -0.109506, -0.110436],
        [0.119562, 0.190684, 0.004588],
        [0.122662, -0.054216, 0.135306],
        [0.123944, -0.242646, 0.135127],
        [0.128311, -0.244702, -0.005409],
        [0.130123, 0.190612, -0.097296],
        [0.133782, -0.126203, -0.085331],
        [0.139172, -0.256601, 0.135011],
        [0.141686, -0.087007, -0.106716],
        [0.14188, -0.13186, 0.134413],
        [0.141995, -0.060384, -0.109097],
        [0.14204, -0.250684, 0.009477],
        [0.142386, 0.189742, 0.007651],
        [0.142828, -0.037149, -0.108072],
        [0.143008, 0.169803, 0.010341],
        [0.143082, -0.10624, 0.133743],
        [0.143088, -0.26019, 0.115468],
        [0.143131, -0.239408, 0.002316],
        [0.143145, -0.094476, -0.100325],
        [0.143349, -0.111917, -0.087903],
        [0.143408, -0.003625, -0.106571],
        [0.143461, -0.138623, -0.069009],
        [0.143463, 0.074302, 0.050278],
        [0.143475, -0.260545, 0.024935],
        [0.143477, 0.100528, -0.101849],
        [0.143482, -0.126264, -0.077717],
        [0.143482, 0.186515, -0.097948],
        [0.143551, -0.029195, 0.133555],
    ],
    dtype=np.float32,
)
A_POSE = np.array([-26.731113, 36.324768, 0.590928, 0.0, 0.0, 0.0, 1.0], dtype=np.float64)
B_VERTS = np.array(
    [
        [-0.111073, 0.01017, -0.085059],
        [-0.114058, 0.012863, -0.085059],
        [-0.087849, -0.005558, -0.081193],
        [-0.148974, 0.044327, -0.085059],
        [-0.081412, -0.009796, -0.080031],
        [-0.007557, -0.058044, -0.066419],
        [-0.120203, 0.01397, -0.085059],
        [-0.147595, 0.080094, -0.057542],
        [-0.14721, 0.081944, -0.055907],
        [-0.146626, 0.083382, -0.054448],
        [-0.143797, 0.088425, -0.048802],
        [-0.147675, 0.036568, -0.085059],
        [-0.147347, 0.035202, -0.085059],
        [-0.131215, 0.106312, -0.027073],
        [0.400016, -0.317627, 0.013674],
        [0.404974, -0.319317, 0.015738],
        [-0.122544, 0.116925, -0.013373],
        [-0.108239, 0.132794, 0.008012],
        [0.404974, -0.285309, 0.041023],
        [-0.107073, 0.134083, 0.009751],
        [-0.096367, 0.145897, 0.025709],
        [-0.088446, 0.154625, 0.037505],
        [-0.085791, 0.157524, 0.041441],
        [-0.08704, 0.156159, 0.04144],
        [-0.091275, 0.151448, 0.041436],
        [-0.091979, 0.150658, 0.041435],
        [-0.092535, 0.150028, 0.041434],
        [-0.135964, 0.047211, -0.050623],
        [0.404974, -0.310013, 0.041001],
        [0.391731, -0.310684, 0.033446],
        [0.404974, -0.315181, 0.039073],
        [0.404974, -0.312546, 0.040999],
        [0.394453, -0.305526, 0.041005],
        [0.354078, -0.275497, 0.041034],
        [-0.129891, 0.105381, 0.001864],
        [0.343204, -0.267055, 0.041042],
        [0.306573, -0.238624, 0.041069],
        [-0.104847, 0.136032, 0.041422],
        [-0.124691, 0.056774, -0.021094],
        [-0.11163, 0.126713, 0.041413],
        [-0.115819, 0.119816, 0.041407],
        [-0.127373, 0.102535, 0.028272],
        [-0.127373, 0.096558, 0.028272],
        [-0.121766, 0.109024, 0.041397],
        [-0.12184, 0.108036, 0.041396],
        [-0.121844, 0.101513, 0.04139],
        [-0.116698, 0.096249, 0.041385],
        [-0.101305, 0.081536, 0.041371],
    ],
    dtype=np.float32,
)
B_POSE = np.array(
    [-27.077871, 36.4786, 0.650464, 0.248377, -0.222281, -0.004389, 0.942805],
    dtype=np.float64,
)

TRUE_GAP_M = 0.00506


def _quat_mat(q):
    """Rotation matrix from a quaternion in (x, y, z, w) order."""
    x, y, z, w = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _to_world(local, pose):
    return local @ _quat_mat(pose[3:]).T + pose[:3]


def _build_pair(device, a, pa, b, pb, *, scales=((1.0, 1.0, 1.0), (1.0, 1.0, 1.0))):
    from scipy.spatial import ConvexHull

    builder = newton.ModelBuilder()
    builder.default_shape_cfg.gap = 0.0
    builder.default_shape_cfg.margin = 0.0
    # Collision-only shapes: the explicit body mass properties below stand alone.
    builder.default_shape_cfg.density = 0.0
    for v, pose, scale in zip((a, b), (pa, pb), scales, strict=True):
        body = builder.add_body(
            xform=(
                (float(pose[0]), float(pose[1]), float(pose[2])),
                (float(pose[3]), float(pose[4]), float(pose[5]), float(pose[6])),
            ),
            mass=1.0,
            inertia=wp.mat33(np.eye(3, dtype=np.float32) * 1.0e-3),
            is_kinematic=True,
        )
        mesh = newton.Mesh(
            np.asarray(v, np.float32),
            np.asarray(ConvexHull(v).simplices, np.int32).ravel(),
            compute_inertia=False,
            is_solid=False,
        )
        builder.add_shape_convex_hull(body, mesh=mesh, scale=scale)
    model = builder.finalize(device=device)
    return model, model.state()


def _min_signed_gap(model, state, pipeline):
    contacts = pipeline.contacts()
    pipeline.collide(state, contacts)
    reported = int(contacts.rigid_contact_count.numpy()[0])
    n = min(reported, contacts.rigid_contact_max)
    if n == 0:
        return None
    s0 = contacts.rigid_contact_shape0.numpy()[:n]
    s1 = contacts.rigid_contact_shape1.numpy()[:n]
    p0 = contacts.rigid_contact_point0.numpy()[:n]
    p1 = contacts.rigid_contact_point1.numpy()[:n]
    nrm = contacts.rigid_contact_normal.numpy()[:n]
    m0 = contacts.rigid_contact_margin0.numpy()[:n]
    m1 = contacts.rigid_contact_margin1.numpy()[:n]
    body_q = state.body_q.numpy()
    shape_body = model.shape_body.numpy()

    def to_world(shape_idx, local):
        body_idx = int(shape_body[shape_idx])
        if body_idx < 0:
            return local
        bx = body_q[body_idx]
        return _to_world(local, np.r_[bx[:3], bx[3:]])

    worst = np.inf
    for i in range(n):
        gap = float(np.dot(nrm[i], to_world(int(s1[i]), p1[i]) - to_world(int(s0[i]), p0[i])) - m0[i] - m1[i])
        worst = min(worst, gap)
    return worst


def _principal(verts, pose):
    """Re-frame a hull onto its principal axes, keeping the same world geometry."""
    from scipy.spatial.transform import Rotation

    _, _, vt = np.linalg.svd(verts.astype(np.float64) - verts.mean(0))
    r = vt.T if np.linalg.det(vt.T) > 0 else vt.T @ np.diag([1, 1, -1])
    return verts @ r, np.r_[pose[:3], Rotation.from_matrix(_quat_mat(pose[3:]) @ r).as_quat()]


def _force_split_gjk_mpr():
    """Select the CUDA split GJK/MPR path regardless of the pair count."""
    stack = contextlib.ExitStack()
    stack.enter_context(patch("newton._src.sim.collide._SPLIT_GJK_MPR_LEAN_PAIR_COUNT_THRESHOLD", 0))
    stack.enter_context(patch("newton._src.sim.collide._SPLIT_GJK_MPR_FULL_PAIR_COUNT_THRESHOLD", 0))
    return stack


@requires("scipy")
def test_separated_hulls_no_false_penetration(test, device):
    """Separated (~5 mm) hulls must report no contact, in either local frame and narrow-phase path."""
    a2, pa2 = _principal(A_VERTS, A_POSE)
    b2, pb2 = _principal(B_VERTS, B_POSE)
    frames = {
        "given": (A_VERTS, A_POSE, B_VERTS, B_POSE),
        "principal": (a2, pa2, b2, pb2),
    }
    split_modes = (False, True) if device.is_cuda else (False,)
    for split in split_modes:
        for name, (a, pa, b, pb) in frames.items():
            with test.subTest(device=str(device), frame=name, split=split):
                model, state = _build_pair(device, a, pa, b, pb)
                with _force_split_gjk_mpr() if split else contextlib.nullcontext():
                    pipeline = newton.CollisionPipeline(
                        model, reduce_contacts=False, include_static_kinematic_pairs=True
                    )
                test.assertEqual(pipeline.narrow_phase.split_gjk_mpr, split)
                gap = _min_signed_gap(model, state, pipeline)
                # Gap and margin are zero, so any contact between these separated hulls is false.
                test.assertIsNone(
                    gap,
                    f"frame '{name}': separated hulls (true gap {TRUE_GAP_M * 1e3:.2f} mm) reported "
                    f"signed gap {gap if gap is None else round(gap * 1e3, 2)} mm (#5803).",
                )


@requires("scipy")
def test_rescaled_hulls_no_false_penetration(test, device):
    """Keep hull seeds interior after a runtime scale change."""
    # Offset the issue's second hull so a separating plane leaves a 0.74 mm gap.
    b_pose = B_POSE.copy()
    b_pose[:3] += (0.02021803, -0.01266822, -0.02919116)
    shapes = (A_VERTS, A_POSE, B_VERTS, b_pose)
    unit_model, _ = _build_pair(device, *shapes)
    model, state = _build_pair(
        device,
        *shapes,
        scales=((4.00479089, 0.2536174, 2.26969199), (4.4098518, 0.60355128, 2.86350258)),
    )

    split_modes = (False, True) if device.is_cuda else (False,)
    pipelines = []
    for split in split_modes:
        with _force_split_gjk_mpr() if split else contextlib.nullcontext():
            pipeline = newton.CollisionPipeline(model, reduce_contacts=False, include_static_kinematic_pairs=True)
        pipelines.append(pipeline)

    # Update the scale and the derived bounds documented by CollisionPipeline.
    model.shape_scale.assign(unit_model.shape_scale)
    model.shape_collision_radius.assign(unit_model.shape_collision_radius)
    model.shape_collision_aabb_lower.assign(unit_model.shape_collision_aabb_lower)
    model.shape_collision_aabb_upper.assign(unit_model.shape_collision_aabb_upper)
    for split, pipeline in zip(split_modes, pipelines, strict=True):
        with test.subTest(split=split):
            test.assertEqual(pipeline.narrow_phase.split_gjk_mpr, split)
            gap = _min_signed_gap(model, state, pipeline)
            test.assertIsNone(gap, f"Separated rescaled hulls reported a signed gap of {gap} m")


class TestConvexConvexOffOriginSeed(unittest.TestCase):
    pass


add_function_test(
    TestConvexConvexOffOriginSeed,
    "test_separated_hulls_no_false_penetration",
    test_separated_hulls_no_false_penetration,
    devices=get_test_devices(),
)
add_function_test(
    TestConvexConvexOffOriginSeed,
    "test_rescaled_hulls_no_false_penetration",
    test_rescaled_hulls_no_false_penetration,
    devices=get_test_devices(),
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
