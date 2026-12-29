# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for Kamino core math's body pose update."""

import unittest

import numpy as np
import warp as wp

import newton
from newton._src.solvers.kamino._src.core.math import compute_body_pose_update_with_logmap
from newton.tests.kamino import setup_test_output, setup_tests
from newton.tests.unittest_utils import NewtonTestCase


@wp.kernel
def _integrate_spinning_body(
    num_steps: int,
    omega: wp.array[wp.vec3f],
    result: wp.array[wp.transformf],
):
    tid = wp.tid()
    pose = wp.transformf(wp.vec3f(0.0), wp.quat_identity(dtype=wp.float32))
    for _ in range(num_steps):
        pose = compute_body_pose_update_with_logmap(1.0e-4, pose, wp.vec3f(0.0), omega[tid])
    result[tid] = pose


class TestKaminoPoseUpdate(NewtonTestCase):
    def setUp(self):
        setup_test_output(self)

    def test_pose_update_keeps_unit_quaternions(self):
        """Keep the orientation normalized over many updates, where float32 rounding makes its norm drift."""
        omega = np.random.default_rng(42).uniform(-20.0, 20.0, size=(64, 3))
        for device in [wp.get_device("cpu"), *wp.get_cuda_devices()]:
            with self.subTest(device=device):
                result = wp.empty(len(omega), dtype=wp.transformf, device=device)
                wp.launch(
                    _integrate_spinning_body,
                    dim=len(omega),
                    inputs=[10000, wp.array(omega, dtype=wp.vec3f, device=device)],
                    outputs=[result],
                    device=device,
                )
                norms = np.linalg.norm(result.numpy()[:, 3:], axis=1)
                np.testing.assert_allclose(norms, 1.0, atol=1.0e-6)


if __name__ == "__main__":
    newton.utils.setup_console_logging()
    setup_tests()
    unittest.main()
