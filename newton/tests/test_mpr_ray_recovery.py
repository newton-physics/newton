# SPDX-FileCopyrightText: Copyright (c) 2027 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check ray recovery and the precedence of already certified contacts."""

import unittest

import numpy as np
import warp as wp

import newton
from newton.tests.unittest_utils import add_function_test, get_test_devices


def _contact(test, device, poses, axes, box_first=False):
    builder = newton.ModelBuilder()
    cfg = builder.ShapeConfig(gap=0.0, margin=0.0)
    for i, (x, y, z) in enumerate(axes):
        body = builder.add_body()
        if box_first and i == 0:
            builder.add_shape_box(body, hx=x, hy=y, hz=z, cfg=cfg)
        else:
            builder.add_shape_ellipsoid(body, rx=x, ry=y, rz=z, cfg=cfg)
    model = builder.finalize(device=device)
    state = model.state()
    state.body_q.assign(poses)
    pipeline = newton.CollisionPipeline(model, reduce_contacts=False)
    contacts = pipeline.contacts()
    pipeline.collide(state, contacts)
    test.assertEqual(int(contacts.rigid_contact_count.numpy()[0]), 1)
    normal = contacts.rigid_contact_normal.numpy()[0].astype(float)
    if contacts.rigid_contact_shape0.numpy()[0] != 0:
        normal = -normal
    test.assertAlmostEqual(float(np.linalg.norm(normal)), 1.0, delta=1.0e-5)
    gap = wp.zeros(contacts.rigid_contact_max, dtype=float, device=device)
    newton.eval_rigid_contact_kinematics(model, state, contacts, out_distance=gap)
    depth = -float(gap.numpy()[0])
    test.assertGreater(depth, 0.0)
    return normal, depth


def test_oblique_overlap(test, device):
    """Require physical support witnesses when the first four rays and portal fail."""
    poses = [
        [0.17, 0.05, -0.12, -0.400406748, 0.588710189, -0.701645672, -0.0280733742],
        [0.17, 0.05, 0.15, 0.0252021682, 0.949439287, 0.0956463665, -0.297962219],
    ]
    axes = [(0.23, 0.32, 0.18), (0.28, 0.17, 0.24)]
    normal, depth = _contact(test, device, poses, axes)
    test.assertGreaterEqual(depth, 0.18 + 0.17 - 0.27 - 1.0e-5)
    test.assertGreater(normal[2], 0.0)
    projected = -0.27 * normal[2]
    for pose, radii in zip(poses, axes, strict=True):
        local = wp.quat_rotate_inv(wp.quat(*pose[3:]), wp.vec3(*normal))
        projected += np.linalg.norm(np.asarray(local) * radii)
    test.assertAlmostEqual(depth, projected, delta=5.0e-5)


def test_keep_physical_portal(test, device):
    """Preserve the physical portal contact when another ray could select a deeper face."""
    poses = [
        [-0.043383751, 0.148012891, -0.098010629, -0.60062152, 0.25891221, -0.25374842, 0.71262193],
        [0.085305363, 0.109809905, -0.28488716, 0.49612689, 0.46701205, 0.21195814, -0.70059377],
    ]
    axes = [(0.23, 0.32, 0.18), (0.28, 0.17, 0.24)]
    normal, depth = _contact(test, device, poses, axes, box_first=True)
    # A supporting plane in this direction gives a separation bound of 0.333044 m.
    test.assertGreater(np.dot(normal, [0.73717, -0.67265, -0.06421]), 0.99)
    test.assertLessEqual(depth, 0.3331)


def test_coincident_centers(test, device):
    """Verify a finite contact depth for concentric spherical ellipsoids."""
    pose = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    _, depth = _contact(test, device, [pose, pose], [(0.18,) * 3, (0.24,) * 3])
    test.assertAlmostEqual(depth, 0.42, delta=5.0e-5)


class TestMPRRayRecovery(unittest.TestCase):
    pass


for case in (test_oblique_overlap, test_keep_physical_portal, test_coincident_centers):
    add_function_test(TestMPRRayRecovery, case.__name__, case, devices=get_test_devices())


if __name__ == "__main__":
    unittest.main()
