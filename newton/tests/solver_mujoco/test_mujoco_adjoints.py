# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Exercise Newton's independent MuJoCo Warp bindings."""

import unittest

import numpy as np
import warp as wp

from newton.solvers import SolverMuJoCo
from newton.tests.unittest_utils import MUJOCO_MODULES, requires


@requires(*MUJOCO_MODULES)
class TestMuJoCoAdjoints(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import mujoco_warp

        cls.upstream = mujoco_warp
        cls.original_get_state = staticmethod(mujoco_warp.get_state)
        mujoco, cls.mjw = SolverMuJoCo.import_mujoco()
        cls.model = mujoco.MjModel.from_xml_string("""
            <mujoco>
              <option timestep="0.01" gravity="0 0 0"/>
              <worldbody>
                <body>
                  <joint type="slide" axis="1 0 0"/>
                  <geom size="0.1"/>
                  <site pos="0.5 0 0"/>
                </body>
              </worldbody>
            </mujoco>
        """)

    def test_local_registration(self):
        """Differentiate a new rule without changing the installed backend."""
        from mujoco_warp._src import support

        from newton._src.solvers.mujoco import diff  # noqa: PLC0415
        from newton._src.solvers.mujoco.bwd import util_bwd  # noqa: PLC0415

        self.assertIs(self.upstream.get_state, self.original_get_state)
        self.assertIs(self.mjw.get_state.__wrapped__, support.get_state)
        self.assertIsNot(self.mjw.get_state, self.upstream.get_state)
        self.assertIs(self.mjw.Data, self.upstream.Data)
        self.addCleanup(diff.RULES.__setitem__, "get_state", diff.RULES["get_state"])
        raw = {"get_state": support.get_state}
        diff.differentiable(raw)

        @diff.register_adjoint(self.mjw.get_state, in_fields=("qpos",), array_args=("state",))
        def get_qpos_backward(m, d, state, sig):
            wp.launch(util_bwd.accum_cols, d.qpos.shape, inputs=[state.grad], outputs=[d.qpos.grad])
            state.grad.zero_()

        with wp.ScopedDevice("cpu"):
            m = self.mjw.put_model(self.model)
            d = self.mjw.make_data(self.model, nconmax=0, njmax=0)
            d.qpos.fill_(2.0)
            state = wp.empty_like(d.qpos)
            other = wp.empty_like(d.qpos)
            with wp.Tape() as tape:
                self.mjw.get_state(m, d, state, self.mjw.State.QPOS)
                raw["get_state"](m, d, other, self.mjw.State.QPOS)
            tape.backward(grads={state: wp.full_like(state, 3.0), other: wp.full_like(other, 4.0)})
            np.testing.assert_array_equal(state.numpy(), [[2.0]])
            np.testing.assert_array_equal(other.numpy(), [[2.0]])
            np.testing.assert_array_equal(d.qpos.grad.numpy(), [[7.0]])
            self.assertIs(self.upstream.get_state, self.original_get_state)

    def test_step_and_kinematics(self):
        """Propagate a site seed through the local kinematics and step rules."""
        from newton._src.solvers.mujoco import diff  # noqa: PLC0415
        from newton._src.solvers.mujoco.bwd.types_bwd import SavedFwdKinematics, SavedStep  # noqa: PLC0415

        with wp.ScopedDevice("cpu"):
            m = self.mjw.put_model(self.model)
            d = self.mjw.make_data(self.model, nconmax=0, njmax=0)
            out = self.mjw.make_data(self.model, nconmax=0, njmax=0)
            d.qvel.fill_(2.0)
            with wp.Tape() as tape:
                self.mjw.step(m, d, out)
                self.mjw.fwd_kinematics(m, out)
            states = [type(state) for _, state in diff.recorded_states(tape)]
            self.assertEqual(states, [SavedFwdKinematics, SavedStep])
            tape.backward(grads={out.site_xpos: wp.full_like(out.site_xpos, wp.vec3(1.0, 0.0, 0.0))})
            np.testing.assert_array_equal(d.qpos.numpy(), [[0.0]])
            np.testing.assert_allclose(out.site_xpos.numpy()[0, 0], [0.52, 0.0, 0.0])
            np.testing.assert_allclose(d.qpos.grad.numpy(), [[1.0]])
            np.testing.assert_allclose(d.qvel.grad.numpy(), [[0.01]])
