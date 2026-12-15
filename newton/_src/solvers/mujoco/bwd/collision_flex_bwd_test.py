# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: TID253 - loaded only with the optional MuJoCo backend.

"""Tests for flex contact adjoints."""

import numpy as np
import warp as wp
from absl.testing import absltest, parameterized
from mujoco_warp import test_data

from . import mjw


class FlexContactTest(parameterized.TestCase):
    @parameterized.parameters("box", "mesh")
    def test_flex_contact_replay(self, floor):
        """Flex replay differentiates the contacts selected by the Warp forward step."""
        geom = 'type="box" size="1 1 .05" pos="0 0 -.05"' if floor == "box" else 'type="mesh" mesh="floor"'
        mjm, _, m, d = test_data.fixture(
            xml=f"""
      <mujoco>
        <option solver="Newton" iterations="100" tolerance="1e-10" cone="elliptic"/>
        <asset><mesh name="floor" vertex="-1 -1 -.1 1 -1 -.1 1 1 -.1 -1 1 -.1 -1 -1 0 1 -1 0 1 1 0 -1 1 0"/></asset>
        <worldbody>
          <geom {geom} friction=".4 .01 .001"/>
          <flexcomp name="sheet" type="grid" count="2 2 1" dim="2" mass="1" spacing=".2 .2 .2" pos=".02 .03 .015" radius=".02">
            <contact selfcollide="none" friction=".6 .02 .002"/>
            <elasticity young="1000" poisson=".3" damping=".1"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
            nconmax=32,
            njmax=128,
        )
        rng = np.random.default_rng(51)
        qpos = d.qpos.numpy().copy() + rng.uniform(-0.001, 0.001, d.qpos.shape).astype(np.float32)
        qvel = rng.uniform(-0.3, 0.4, d.qvel.shape).astype(np.float32)
        d.qpos.assign(qpos)
        d.qvel.assign(qvel)
        m.flex_friction.requires_grad = True
        out = mjw.make_data(mjm, nconmax=32, njmax=128)
        out.qvel.fill_(wp.inf)
        seed = rng.normal(size=d.qvel.shape).astype(np.float32)
        with wp.Tape() as tape:
            mjw.step(m, d, out)
        tape.backward(grads={out.qvel: wp.array(seed)})
        gradients = {name: getattr(d, name).grad.numpy().copy() for name in ("qpos", "qvel")}
        self.assertGreater(out.nacon.numpy()[0], 0)
        self.assertFalse(out.overflow.numpy().any())
        self.assertTrue(np.isfinite(m.flex_friction.grad.numpy()).all())
        # Use the actual forward manifold as the oracle; native contact selection can differ.
        for name, initial, epsilon in (("qpos", qpos, 1e-5), ("qvel", qvel, 1e-3)):
            for _ in range(3):
                direction = rng.normal(size=initial.shape).astype(np.float32)
                values = []
                for sign in (-1, 1):
                    d.qpos.assign(qpos)
                    d.qvel.assign(qvel)
                    getattr(d, name).assign(initial + sign * epsilon * direction)
                    mjw.step(m, d, out)
                    values.append(np.sum(seed.astype(float) * out.qvel.numpy()))
                np.testing.assert_allclose(
                    np.sum(gradients[name] * direction),
                    (values[1] - values[0]) / (2 * epsilon),
                    rtol=2e-3,
                    atol=1e-4,
                    err_msg=name,
                )

    @parameterized.product(
        nworld=(1, 2),
        triangle=(
            ".16 .12 .04  -.115 .01 -.03  .19 .01 .11",  # Clipped box face.
            ".05 .04 .20  -.18 -.16 .05  .12 .07 -.09",  # Triangle normal.
            ".02 -.16 -.01  .04 .08 .11  -.04 .16 -.04",  # Intersecting edges.
            ".06 .15 -.16  -.17 .12 -.22  .12 .17 -.07",  # Separated edges.
        ),
    )
    def test_box_triangle(self, nworld, triangle):
        """Differentiate a step with a rounded triangle clipped against a box."""
        mjm, _, m, d = test_data.fixture(
            xml=f"""
      <mujoco>
        <option timestep=".001" iterations="80" tolerance="1e-10" gravity="0 0 0"/>
        <worldbody>
          <geom type="box" size=".1 .13 .12"/>
          <flexcomp name="sheet" type="direct" dim="2" point="{triangle}" element="0 1 2" radius=".025" mass=".9">
            <contact selfcollide="none"/>
            <elasticity young="100" damping=".001"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=16,
            njmax=64,
        )
        m.opt.tolerance.fill_(1e-10)
        out = mjw.make_data(mjm, nworld=nworld, nconmax=16, njmax=64)
        rng = np.random.default_rng(105)
        qpos = rng.normal(0, 0.0003, size=d.qpos.shape).astype(np.float32)
        d.qpos.assign(qpos)
        d.qvel.assign(rng.normal(0, 0.02, size=d.qvel.shape).astype(np.float32))
        seed = rng.normal(size=d.qvel.shape).astype(np.float32)
        with wp.Tape() as tape:
            mjw.step(m, d, out)
        rows = out.nefc.numpy().copy()
        self.assertTrue(np.all(rows > 0))
        tape.backward(grads={out.qvel: wp.array(seed)})
        gradient = d.qpos.grad.numpy()
        if nworld == 2:
            self.assertFalse(np.allclose(*gradient))

        # The Warp and CPU collision routines can select different manifolds.
        # Perturb the vertices on the same branch of the Warp forward pass.
        reference = np.empty_like(gradient)
        for i, delta in enumerate(np.eye(m.nq, dtype=np.float32) * 2e-4):
            values = []
            for position in (qpos - delta, qpos + delta):
                d.qpos.assign(position)
                mjw.step(m, d, out)
                np.testing.assert_array_equal(out.nefc.numpy(), rows)
                values.append(np.sum(seed * out.qvel.numpy().astype(float), axis=1))
            reference[:, i] = (values[1] - values[0]) / (2 * delta[i])
        for actual, expected in zip(gradient, reference, strict=True):
            self.assertLess(np.linalg.norm(actual - expected), 2e-3 * np.linalg.norm(expected) + 1e-4)


if __name__ == "__main__":
    wp.init()
    absltest.main()
