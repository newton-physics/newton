# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: TID253 - loaded only with the optional MuJoCo backend.

"""Tests for convex and heightfield contact adjoints."""

import mujoco
import numpy as np
import warp as wp
from absl.testing import absltest, parameterized
from mujoco_warp import test_data

from .. import diff
from . import mjw


def _velocity_loss_grad(mjm, d, seed, nstep, eps):
    """Use double precision to resolve contact normal changes above GJK search noise."""
    mjd = mujoco.MjData(mjm)
    qvel = d.qvel.numpy()

    def loss(w, qpos):
        mujoco.mj_resetData(mjm, mjd)
        mjd.qpos[:], mjd.qvel[:] = qpos, qvel[w]
        mujoco.mj_step(mjm, mjd, nstep)
        return mjd.qvel @ seed[w]

    return np.array(
        [
            [(loss(w, q + dq) - loss(w, q - dq)) / (2 * eps) for dq in eps * np.eye(mjm.nq)]
            for w, q in enumerate(d.qpos.numpy())
        ]
    )


class ConvexContactTest(parameterized.TestCase):
    def test_epa_contact(self):
        """Compare a penetration gradient across a cylinder cap and an ellipsoid with finite differences."""
        mjm, _, m, d = test_data.fixture(
            xml="""
            <mujoco>
              <option timestep=".002" tolerance="1e-10" iterations="80" ccd_tolerance="1e-10" gravity="0 0 0">
                <flag multiccd="disable"/>
              </option>
              <worldbody>
                <geom type="ellipsoid" size=".4 .3 .2"/>
                <body pos=".04 .02 .28">
                  <joint type="slide" axis="1 0 0"/>
                  <joint type="slide" axis="0 0 1"/>
                  <geom type="cylinder" size=".12 .13" euler="6 7 9" mass=".7"/>
                </body>
              </worldbody>
            </mujoco>
            """,
            nconmax=8,
            njmax=16,
        )
        d.qvel.assign(np.array([[0.13, -0.08]], np.float32))
        seed = np.array([[0.4, -0.8]], np.float32)
        out = mjw.make_data(mjm, nconmax=8, njmax=16)
        with wp.Tape() as tape:
            mjw.step(m, d, out)
        tape.backward(grads={out.qvel: wp.array(seed)})
        _, step = next(diff.recorded_states(tape))
        self.assertGreater(int(step.context.collision_ctx.probe_count.numpy()[0]), 0)
        expected = _velocity_loss_grad(mjm, d, seed, nstep=1, eps=1e-4)
        np.testing.assert_allclose(d.qpos.grad.numpy(), expected, rtol=2e-3, atol=2e-4)

    @parameterized.product(nworld=(1, 2), terrain=(False, True), cone=("pyramidal", "elliptic"))
    def test_contact_replay(self, nworld, terrain, cone):
        """Reuse the contact workspace across steps and compare the result to the forward derivative."""
        floor = 'type="hfield" hfield="slope"' if terrain else 'type="ellipsoid" size=".4 .3 .2" pos="-.3 .22 -.15"'
        mjm, _, m, d = test_data.fixture(
            xml=f"""
      <mujoco>
        <option cone="{cone}" iterations="80" timestep=".002" tolerance="1e-10" ccd_tolerance="1e-10" gravity="0 0 0"/>
        <asset><hfield name="slope" nrow="2" ncol="2" size="1 1 .1 .1" elevation="0 .6 .4 1"/></asset>
        <worldbody>
          <geom {floor}/>
          <body pos="-.27 .21 .17">
            <joint type="slide" axis="1 0 0"/>
            <joint type="slide" axis="0 0 1"/>
            <geom type="sphere" size=".15" mass=".7"/>
          </body>
        </worldbody>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=8,
            njmax=16,
        )
        m.opt.tolerance.fill_(1.0e-10)
        mid, out = [mjw.make_data(mjm, nworld=nworld, nconmax=8, njmax=16) for _ in range(2)]
        qpos = np.array([[0.02, 0.01], [-0.04, -0.012]], np.float32)[:nworld]
        d.qpos.assign(qpos)
        d.qvel.assign(np.array([[0.13, -0.08], [-0.04, -0.06]], np.float32)[:nworld])
        seed = np.array([[0.4, -0.8], [-0.3, 0.9]], np.float32)[:nworld]

        mid.qvel.fill_(wp.inf)
        out.qvel.fill_(wp.inf)
        with wp.Tape() as tape:
            mjw.step(m, d, mid)
            mjw.step(m, mid, out)
        second, first = (state for _, state in diff.recorded_states(tape))
        self.assertIs(first.context, second.context)
        self.assertIsNone(first.context.collision_ctx)
        tape.backward(grads={out.qvel: wp.array(seed)})
        ctx = first.context.collision_ctx
        self.assertIsNotNone(ctx)
        self.assertEqual(ctx.prism.size > 0, terrain)
        np.testing.assert_array_equal(ctx.overflow.numpy(), 0)
        self.assertTrue(np.all(out.nefc.numpy() > 0))
        actual = d.qpos.grad.numpy().copy()
        tape.zero()
        tape.backward(grads={out.qvel: wp.array(seed)})
        self.assertIs(first.context.collision_ctx, ctx)
        np.testing.assert_allclose(d.qpos.grad.numpy(), actual, rtol=1e-5, atol=1e-6)

        expected = _velocity_loss_grad(mjm, d, seed, nstep=2, eps=1e-4)
        np.testing.assert_allclose(actual, expected, rtol=2e-3, atol=2e-4)
        if nworld == 2:
            self.assertFalse(np.allclose(*actual))

    @parameterized.parameters(1, 2)
    def test_heightfield_pairs(self, nworld):
        """Sphere and capsule contacts retain their own features on a shared heightfield."""
        mjm, _, m, d = test_data.fixture(
            xml="""
      <mujoco>
        <option gravity="0 0 0" tolerance="1e-10"/>
        <default><geom condim="1" mass="1"/></default>
        <asset><hfield name="slope" nrow="2" ncol="2" size="1 1 .1 .1" elevation="0 .6 .4 1"/></asset>
        <worldbody>
          <geom type="hfield" hfield="slope"/>
          <body pos="-.3 .2 .17"><joint type="slide"/><geom type="sphere" size=".15"/></body>
          <body pos=".3 -.2 .19"><joint type="slide"/><geom type="capsule" size=".1 .06"/></body>
        </worldbody>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=8,
            njmax=16,
        )
        out = mjw.make_data(mjm, nworld=nworld, nconmax=8, njmax=16)
        seed = np.array([[0.5, -0.2], [-0.3, 0.7]], np.float32)[:nworld]
        qpos = np.array([[0.0, 0.0], [0.008, -0.006]], np.float32)[:nworld]
        d.qpos.assign(qpos)
        d.qvel.assign(seed)
        out.qvel.fill_(wp.inf)
        with wp.Tape() as tape:
            mjw.step(m, d, out)
        tape.backward(grads={out.qvel: wp.array(seed)})
        actual = d.qpos.grad.numpy()
        np.testing.assert_array_equal(out.nefc.numpy(), 2)

        expected = _velocity_loss_grad(mjm, d, seed, nstep=1, eps=1e-6)
        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
        if nworld == 2:
            self.assertFalse(np.allclose(*actual))


if __name__ == "__main__":
    wp.init()
    absltest.main()
