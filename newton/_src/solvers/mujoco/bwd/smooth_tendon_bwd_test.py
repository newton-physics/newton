# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: TID253 - loaded only with the optional MuJoCo backend.

"""Tests for tendon adjoints."""

import dataclasses
from itertools import pairwise

import mujoco
import numpy as np
import warp as wp
from absl.testing import absltest, parameterized
from mujoco_warp import test_data

from . import mjw
from .types_bwd import BackwardFields


class TendonTest(parameterized.TestCase):
    @parameterized.parameters(1, 2)
    def test_inside_cylinder(self, nworld):
        """An inside wrap of zero arc length has finite derivatives through the tangent points."""
        mjm, mjd, m, d = test_data.fixture(
            xml="""
      <mujoco>
        <worldbody>
          <geom name="cylinder" type="cylinder" size=".4 .6"/>
          <site name="inside" pos=".1 0 0"/>
          <body pos="1.2 -.36 .2"><joint type="slide" axis="1 0 0"/><geom size=".05"/><site name="start"/></body>
          <body pos=".92 .52 -.2"><joint type="slide" axis="0 1 0"/><geom size=".05"/><site name="end"/></body>
        </worldbody>
        <tendon>
          <spatial><site site="start"/><geom geom="cylinder" sidesite="inside"/><site site="end"/></spatial>
        </tendon>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=0,
            njmax=0,
        )
        qpos = np.array([[0.03, -0.04], [-0.11, 0.17]], np.float32)[:nworld]
        d.qpos.assign(qpos)
        d.ten_length.fill_(wp.inf)
        with wp.Tape() as tape:
            mjw.fwd_kinematics(m, d)
        tape.backward(grads={d.ten_length: wp.ones_like(d.ten_length)})
        actual = d.qpos.grad.numpy()
        for w in range(nworld):
            mjd.qpos[:] = qpos[w]
            mujoco.mj_forward(mjm, mjd)
            self.assertGreater(mjd.ten_wrapnum[0], 2)
            np.testing.assert_allclose(d.ten_length.numpy()[w], mjd.ten_length, rtol=1e-5, atol=1e-6)
            np.testing.assert_allclose(actual[w], mjd.ten_J.ravel(), rtol=1e-5, atol=1e-5)
        if nworld == 2:
            self.assertFalse(np.allclose(*actual))

    @parameterized.product(nworld=(1, 2), steps=(1, 4))
    def test_free_body_tendon_implicit(self, nworld, steps):
        """Full free-body integration blocks retain passive and actuator tendon couplings."""
        mjm, _, m, d = test_data.fixture(
            xml="""
      <mujoco>
        <option timestep=".03" solver="Newton" integrator="implicitfast" gravity="0 0 -2"/>
        <worldbody>
          <site name="anchor" pos="-.3 .4 1.1"/>
          <body pos=".2 -.1 .5">
            <joint type="free" damping=".2" armature=".03"/>
            <inertial pos="0 0 0" mass="1" diaginertia=".2 .3 .4"/>
            <geom type="box" size=".1 .2 .3" contype="0" conaffinity="0"/>
            <site name="end" pos=".15 .07 .05"/>
          </body>
        </worldbody>
        <tendon><spatial name="t0" stiffness="2" damping=".4" springlength=".6">
          <site site="anchor"/><site site="end"/>
        </spatial></tendon>
        <actuator><general tendon="t0" gaintype="affine" gainprm="1 0 -.03"
          biastype="affine" biasprm="0 -.2 -.2"/></actuator>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=0,
            njmax=0,
        )
        self.assertEqual(m.body_freeadr.size, 1)
        self.assertEqual(m.M_rownnz.numpy()[-1], 1)
        qpos = d.qpos.numpy()
        if nworld == 2:
            position = qpos[1].astype(float)
            mujoco.mj_integratePos(mjm, position, np.array([0.3, -0.2, 0.1, -0.4, 0.2, 0.3]), 0.2)
            qpos[1] = position
        qvel = np.array([[0.2, -0.3, 0.4, 0.5, -0.7, 0.3], [-0.3, 0.1, -0.2, -0.4, 0.6, -0.5]], np.float32)[:nworld]
        ctrl = np.array([[0.4], [-0.3]], np.float32)[:nworld]
        d.qpos.assign(qpos)
        d.qvel.assign(qvel)
        d.ctrl.assign(ctrl)
        out = mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0)
        out.qvel.fill_(wp.inf)
        seed = np.linspace(-0.3, 0.7, nworld * m.nv, dtype=np.float32).reshape(nworld, m.nv)
        states = [d]
        if steps == 4:
            a, b = [mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0) for _ in range(2)]
            # Reusing a's workspace requires rebuilding both the tendon path and its velocity.
            c = dataclasses.replace(a, **{name: wp.empty_like(getattr(a, name)) for name in BackwardFields.STEP_SAVED})
            states.extend((a, b, c))
        states.append(out)
        with wp.Tape() as tape:
            for src, dst in pairwise(states):
                mjw.step(m, src, dst)
        tape.backward(grads={out.qvel: wp.array(seed)})
        for world in range(nworld):
            native = mujoco.MjData(mjm)
            native.qpos[:], native.qvel[:], native.ctrl[:] = qpos[world], qvel[world], ctrl[world]
            mujoco.mj_step(mjm, native, nstep=steps)
            np.testing.assert_allclose(out.qvel.numpy()[world], native.qvel, rtol=1e-5, atol=1e-5)
            for field, columns in (("qpos", m.nv), ("qvel", m.nv), ("ctrl", m.nu)):
                gradient = getattr(d, field).grad.numpy()[world]
                for column in range(columns):
                    values, positions = [], []
                    for sign in (-1, 1):
                        mujoco.mj_resetData(mjm, native)
                        native.qpos[:], native.qvel[:], native.ctrl[:] = qpos[world], qvel[world], ctrl[world]
                        if field == "qpos":
                            mujoco.mj_integratePos(mjm, native.qpos, np.eye(m.nv)[column], sign * 1e-6)
                        else:
                            getattr(native, field)[column] += sign * 1e-6
                        positions.append(native.qpos.copy())
                        mujoco.mj_step(mjm, native, nstep=steps)
                        values.append(seed[world] @ native.qvel)
                    actual = gradient @ ((positions[1] - positions[0]) / 2e-6) if field == "qpos" else gradient[column]
                    np.testing.assert_allclose(
                        actual, (values[1] - values[0]) / 2e-6, rtol=2e-4, atol=1e-5, err_msg=field
                    )
        if nworld == 2:
            self.assertFalse(np.allclose(*out.qvel.numpy()))

    @parameterized.product(nworld=(1, 2), geom=("sphere", "cylinder"))
    def test_wrap_tangency(self, nworld, geom):
        """Check path length and moment arms with a moving obstacle and two moving endpoints."""
        mjm, mjd, m, d = test_data.fixture(
            xml=f"""
      <mujoco>
        <default><geom mass="1" contype="0" conaffinity="0"/></default>
        <worldbody>
          <body pos=".05 -.03 0">
            <joint axis="0 1 0"/>
            <geom name="obstacle" type="{geom}" size=".35 .6"/>
            <site name="side" pos="0 .7 0"/>
          </body>
          <body pos="1.1 .06 .17"><joint type="slide" axis="0 1 0"/><geom size=".05"/><site name="a"/></body>
          <body pos="-1 .09 -.1"><joint type="slide" axis="1 0 0"/><geom size=".05"/><site name="b"/></body>
        </worldbody>
        <tendon>
          <spatial><site site="a"/><geom geom="obstacle" sidesite="side"/><site site="b"/></spatial>
        </tendon>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=0,
            njmax=0,
        )
        qpos = np.array([[0.07, -0.05, 0.1], [-0.13, 0.04, -0.1]], np.float32)[:nworld]
        d.qpos.assign(qpos)
        with wp.Tape() as tape:
            mjw.fwd_kinematics(m, d)
        jacobian_bar = np.array([[0.1, -0.3, 0.2], [0.12, 0.25, -0.17]], np.float32)[:nworld]
        tape.backward(grads={d.ten_length: wp.full_like(d.ten_length, 30.0), d.ten_J: wp.array(jacobian_bar)})
        actual = d.qpos.grad.numpy()

        def objective(position, seed):
            mjd.qpos[:] = position
            mujoco.mj_forward(mjm, mjd)
            self.assertEqual(mjd.ten_wrapnum[0], 4)
            return 30.0 * mjd.ten_length[0] + mjd.ten_J.ravel() @ seed

        for w, position in enumerate(qpos):
            seed = jacobian_bar[w]
            reference = [
                (objective(position + h, seed) - objective(position - h, seed)) / 2e-6 for h in np.eye(m.nq) * 1e-6
            ]
            np.testing.assert_allclose(actual[w], reference, rtol=1e-5, atol=1e-5)
        if nworld == 2:
            self.assertFalse(np.allclose(*actual))


if __name__ == "__main__":
    wp.init()
    absltest.main()
