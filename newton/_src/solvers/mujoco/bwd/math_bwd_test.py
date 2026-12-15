# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: TID253 - loaded only with the optional MuJoCo backend.

"""Tests for adjoints of mathematical operations."""

import mujoco
import numpy as np
import warp as wp
from absl.testing import absltest, parameterized
from mujoco_warp import test_data
from mujoco_warp._src import math

from . import mjw


@wp.kernel(enable_backward=False)
def _native_sqrt_half(
    # In:
    x: wp.array[wp.float16],
    # Out:
    y_out: wp.array[wp.float16],
):
    i = wp.tid()
    y_out[i] = wp.sqrt(x[i])


@wp.kernel(enable_backward=True)
def _integrate_quat(
    # In:
    rotation: wp.array[wp.quat],
    velocity: wp.array[wp.vec3],
    timestep: wp.array[float],
    # Out:
    rotation_out: wp.array[wp.quat],
):
    i = wp.tid()
    rotation_out[i] = math.quat_integrate(rotation[i], velocity[i], timestep[i])


@wp.kernel(enable_backward=True)
def _quat_to_vel(
    # In:
    rotation: wp.array[wp.quat],
    # Out:
    velocity_out: wp.array[wp.vec3],
):
    i = wp.tid()
    velocity_out[i] = math.quat_to_vel(rotation[i])


class MathTest(parameterized.TestCase):
    """Singular forward values retain finite, useful adjoints."""

    def test_context_preserves_warp_sqrt(self):
        """Initializing adjoints preserves Warp's native square-root overloads."""
        native_sqrt = wp.sqrt
        _, _, m, d = test_data.fixture(xml="<mujoco/>", nconmax=0, njmax=0)
        with wp.Tape():
            mjw.fwd_kinematics(m, d)
        self.assertIs(wp.sqrt, native_sqrt)
        x = wp.array([0.0, 1.0, 4.0], dtype=wp.float16)
        out = wp.full(3, wp.inf, dtype=wp.float16)
        wp.launch(_native_sqrt_half, dim=3, inputs=[x], outputs=[out])
        np.testing.assert_array_equal(out.numpy(), [0.0, 1.0, 2.0])

    def test_quaternion_gradient_at_rest(self):
        """Quaternion integration retains its velocity derivative at rest."""
        rotation = wp.array([[1.0, 0.0, 0.0, 0.0]], dtype=wp.quat, requires_grad=True)
        velocity = wp.zeros(1, dtype=wp.vec3, requires_grad=True)
        timestep = wp.array([0.1], dtype=float, requires_grad=True)
        out = wp.full(1, wp.quat(wp.inf), dtype=wp.quat, requires_grad=True)
        seed = np.array([[0.0, 0.3, -0.2, 0.4]], np.float32)
        with wp.Tape() as tape:
            wp.launch(_integrate_quat, dim=1, inputs=[rotation, velocity, timestep], outputs=[out])
        tape.backward(grads={out: wp.array(seed, dtype=wp.quat)})
        np.testing.assert_allclose(out.numpy(), rotation.numpy(), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(rotation.grad.numpy(), seed, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(velocity.grad.numpy(), 0.05 * seed[:, 1:], rtol=1e-5, atol=1e-5)
        np.testing.assert_array_equal(timestep.grad.numpy(), 0.0)

    @parameterized.parameters(1, 2)
    def test_quaternion_duration(self, nworld):
        """A native kernel using quat_integrate can differentiate its duration."""
        rotation = wp.full(nworld, wp.quat(1.0, 0.0, 0.0, 0.0), dtype=wp.quat)
        velocity = wp.full(nworld, wp.vec3(2.0, 0.0, 0.0), dtype=wp.vec3)
        times = np.array([0.3, 0.0], np.float32)[:nworld]
        timestep = wp.array(times, requires_grad=True)
        out = wp.full(nworld, wp.quat(wp.inf), dtype=wp.quat, requires_grad=True)
        seed = wp.full(nworld, wp.quat(1.0, 1.0, 0.0, 0.0), dtype=wp.quat)
        with wp.Tape() as tape:
            wp.launch(_integrate_quat, nworld, inputs=[rotation, velocity, timestep], outputs=[out])
        tape.backward(grads={out: seed})
        np.testing.assert_allclose(timestep.grad.numpy(), np.cos(times) - np.sin(times), atol=1e-6)
        if nworld == 2:
            self.assertFalse(np.allclose(*timestep.grad.numpy()))

    @parameterized.parameters((0.0, 1), (1e-4, 1), (0.8, -1), (3.5, 1))
    def test_quaternion_to_velocity(self, angle, sign):
        """Quaternion velocity gradients match native finite differences."""
        axis = np.array([0.3, -0.4, 0.5])
        q = sign * np.r_[np.cos(angle / 2), np.sin(angle / 2) * axis / np.linalg.norm(axis)].astype(np.float32)
        rotation = wp.array([q], dtype=wp.quat, requires_grad=True)
        out = wp.full(1, wp.vec3(wp.inf), dtype=wp.vec3, requires_grad=True)
        seed = np.array([[0.3, -0.2, 0.4]], np.float32)
        with wp.Tape() as tape:
            wp.launch(_quat_to_vel, dim=1, inputs=[rotation], outputs=[out])
        tape.backward(grads={out: wp.array(seed, dtype=wp.vec3)})
        native = np.zeros(3)
        mujoco.mju_quat2Vel(native, q.astype(float), 1.0)
        np.testing.assert_allclose(out.numpy()[0], native, rtol=1e-5, atol=1e-5)
        expected = np.zeros(4)
        for column in range(4):
            values = []
            for direction in (-1, 1):
                perturbed = q.astype(float)
                perturbed[column] += direction * 1e-6
                mujoco.mju_quat2Vel(native, perturbed, 1.0)
                values.append(seed[0] @ native)
            expected[column] = (values[1] - values[0]) / 2e-6
        np.testing.assert_allclose(rotation.grad.numpy()[0], expected, rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    wp.init()
    absltest.main()
