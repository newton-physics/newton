# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: TID253 - loaded only with the optional MuJoCo backend.

"""Tests for flex force adjoints."""

import mujoco
import numpy as np
import warp as wp
from absl.testing import absltest, parameterized
from mujoco_warp import test_data

from . import mjw


class FlexAdjointTest(parameterized.TestCase):
    """Shell bending differentiates the same dihedral energy as forward simulation."""

    @parameterized.product(nworld=(1, 2), refresh=(False, True))
    def test_shell_bending(self, nworld, refresh):
        """Check curved, moving triangles, including shared and boundary edges."""
        mjm, _, m, d = test_data.fixture(
            xml="""
      <mujoco>
        <option gravity="0 0 0" timestep=".001" solver="Newton" integrator="Euler">
          <flag contact="disable"/>
        </option>
        <worldbody>
          <flexcomp name="cloth" type="grid" count="3 3 1" spacing=".2 .2 .2" dim="2" mass="1" radius=".005">
            <elasticity young="500" poisson=".2" thickness=".04" damping=".03" elastic2d="bend"/>
            <contact selfcollide="none"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=0,
            njmax=0,
        )
        out = mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0)
        rng = np.random.default_rng(13)
        qpos = rng.normal(0, 0.015, (nworld, m.nq)).astype(np.float32)
        qvel = rng.normal(0, 0.2, (nworld, m.nv)).astype(np.float32)
        seed = rng.normal(size=qvel.shape).astype(np.float32)
        d.qpos.assign(qpos)
        d.qvel.assign(qvel)
        m.flex_bending.requires_grad = True
        m.flex_damping.requires_grad = True
        out.qacc.fill_(wp.inf)
        with wp.Tape() as tape:
            mjw.step(m, d, out)
            if refresh:
                mjw.fwd_kinematics(m, out)
        positions = out.flexvert_xpos.numpy().copy()
        tape.backward(grads={out.qacc: wp.array(seed)})
        np.testing.assert_array_equal(out.flexvert_xpos.numpy(), positions)

        def cost():
            total = 0.0
            for w in range(nworld):
                mujoco.mj_forward(mjm, native[w])
                total += np.dot(seed[w], native[w].qacc)
            return total

        native = [mujoco.MjData(mjm) for _ in range(nworld)]
        for w, state in enumerate(native):
            state.qpos[:], state.qvel[:] = qpos[w], qvel[w]
            mujoco.mj_forward(mjm, state)
            np.testing.assert_allclose(out.qacc.numpy()[w], state.qacc, rtol=1e-5, atol=1e-5)

        for inputs, grad in (
            ([s.qpos for s in native], d.qpos.grad),
            ([s.qvel for s in native], d.qvel.grad),
            ([mjm.flex_bending], m.flex_bending.grad),
            ([mjm.flex_damping], m.flex_damping.grad),
        ):
            expected = np.empty_like(grad.numpy(), dtype=float).reshape(len(inputs), -1)
            for w, values in enumerate(inputs):
                for i, value in enumerate(values):
                    values[i] = value + 1e-6
                    plus = cost()
                    values[i] = value - 1e-6
                    minus = cost()
                    values[i] = value
                    expected[w, i] = (plus - minus) / 2e-6
            np.testing.assert_allclose(grad.numpy().reshape(expected.shape), expected, rtol=1e-5, atol=1e-5)
        if nworld == 2:
            self.assertFalse(np.allclose(*out.qacc.numpy()))
            self.assertFalse(np.allclose(*d.qpos.grad.numpy()))


if __name__ == "__main__":
    wp.init()
    absltest.main()
