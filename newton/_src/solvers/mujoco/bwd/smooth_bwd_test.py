# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: TID253 - loaded only with the optional MuJoCo backend.

"""Tests for smooth dynamics adjoints."""

from itertools import pairwise

import mujoco
import numpy as np
import warp as wp
from absl.testing import absltest, parameterized
from mujoco_warp import test_data

from .. import diff
from . import forward_bwd, io_bwd, mjw, smooth_bwd


class SmoothAdjointKinematicsTest(parameterized.TestCase):
    """Kinematic VJPs preserve quaternion tangents and accumulate into qpos."""

    def setUp(self):
        super().setUp()
        saved_rules = diff.RULES.copy()
        self.addCleanup(lambda: (diff.RULES.clear(), diff.RULES.update(saved_rules)))

    @parameterized.product(nworld=(1, 2), source=("inertia", "geom", "contact_jacobian"), fixed_bodies=(0, 129))
    def test_pose_projection(self, nworld, source, fixed_bodies):
        """Check the pose pullback against the projected body forces."""
        contact = source != "inertia"
        mjm, _, m, d = test_data.fixture(
            xml=f"""
      <mujoco>
        <worldbody>
          <body pos=".2 -.1 1" euler="15 -20 10">
            <freejoint/>
            <geom type="box" pos=".1 -.05 .04" size=".08 .12 .1" mass="2" contype="0" conaffinity="0"/>
            <body pos=".2 .1 0">
              <joint axis="0 1 0"/>
              <geom type="capsule" fromto="0 0 0 .2 .1 0" size=".03" mass=".7" contype="0" conaffinity="0"/>
              {'<body pos=".1 -.03 .02"><geom size=".01" mass=".002" contype="0" conaffinity="0"/></body>' * fixed_bodies}
            </body>
          </body>
          <body pos="-.8 .2 .5">
            <joint axis="1 1 0"/>
            <geom size=".06" pos=".1 .03 .02" mass="1.1" contype="0" conaffinity="0"/>
            <body pos=".2 .1 0"/>
          </body>
          <body pos="0 .2 .1">
            <body><joint/><geom size=".04" mass=".7" contype="0" conaffinity="0"/></body>
            <body pos="0 .2 0"><joint axis="0 1 0"/><geom size=".04" mass=".5" contype="0" conaffinity="0"/></body>
            <body pos=".1 .1 0"/>
          </body>
          <body pos="1 0 0">
            <freejoint/>
            <inertial pos="0 0 0" mass="1" diaginertia=".1 .2 .2"/>
            <body pos=".2 .1 0"><geom size=".03" mass=".1" contype="0" conaffinity="0"/></body>
            <body pos=".1 .2 0"/>
          </body>
          <body pos="2 0 0"><freejoint/><inertial pos="0 0 0" mass="1" diaginertia=".1 .2 .2"/></body>
        </worldbody>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=0,
            njmax=0,
        )
        rng = np.random.default_rng(7)
        qpos = d.qpos.numpy()
        for world in range(nworld):
            position = qpos[world].astype(float)
            mujoco.mj_integratePos(mjm, position, rng.normal(size=m.nv), 0.2 * (world + 1))
            qpos[world] = position
        d.qpos.assign(qpos)
        mjw.kinematics(m, d)
        mjw.com_pos(m, d)
        bc = io_bwd.create_context(m, d)
        count = m.ngeom if contact else m.nbody
        pos = rng.normal(size=(nworld, count, 3)).astype(np.float32)
        quat = rng.normal(size=(nworld, count, 4)).astype(np.float32)
        cdof = rng.normal(size=(nworld, m.nv, 6)).astype(np.float32)
        com = np.zeros((nworld, m.nbody, 3), np.float32)
        if source == "contact_jacobian":
            # Translating the reference COM shifts the linear part of each motion axis.
            # Seed equal and opposite contributions as in a Jacobian at a contact point.
            axes = d.cdof.numpy()
            for dof, root in enumerate(mjm.body_rootid[mjm.dof_bodyid]):
                com[:, root] += np.cross(axes[:, dof, :3], cdof[:, dof, 3:])
        else:
            roots = np.flatnonzero(m.body_rootid.numpy() == np.arange(m.nbody))[1:]
            com[:, roots] = rng.normal(size=(nworld, len(roots), 3))
        result = wp.full_like(d.qpos, 0.25)
        bc.ceff.fill_(wp.inf)
        bc.kinematic_res_dof.fill_(wp.inf)
        if contact:
            bc.res_geom_xpos.assign(pos)
            bc.res_geom_xquat.assign(quat)
        else:
            bc.adj_xipos.assign(pos)
            bc.adj_xiquat.assign(quat)
        bc.adj_cdof.assign(cdof)
        bc.adj_subtree_com.assign(com)
        smooth_bwd.kinematics_qpos_vjp(m, d, bc, result, contact=contact, with_com=source != "contact_jacobian")
        actual = result.numpy() - 0.25
        for world in range(nworld):
            native = mujoco.MjData(mjm)
            for direction in np.eye(m.nv):
                values, positions = [], []
                for sign in (-1, 1):
                    position = qpos[world].astype(float)
                    mujoco.mj_integratePos(mjm, position, direction, sign * 1e-6)
                    positions.append(position)
                    native.qpos[:] = position
                    mujoco.mj_forward(mjm, native)
                    rotations = np.zeros((count, 4))
                    for item in range(count):
                        body = mjm.geom_bodyid[item] if contact else item
                        local = mjm.geom_quat[item] if contact else mjm.body_iquat[item]
                        mujoco.mju_mulQuat(rotations[item], native.xquat[body], local)
                    points = native.geom_xpos if contact else native.xipos
                    values.append(
                        np.sum(pos[world] * points)
                        + np.sum(quat[world] * rotations)
                        + np.sum(cdof[world] * native.cdof)
                        + np.sum(com[world] * native.subtree_com)
                    )
                tangent = (positions[1] - positions[0]) / 2e-6
                np.testing.assert_allclose(
                    actual[world] @ tangent, (values[1] - values[0]) / 2e-6, rtol=1e-5, atol=1e-5
                )
        if nworld == 2:
            self.assertFalse(np.allclose(*actual))

    @parameterized.product(nworld=(1, 2), contact=(False, True))
    def test_mocap_subtree_projection(self, nworld, contact):
        """Mocap VJPs use only their own subtree, including bodies with empty geom/DOF ranges."""
        mjm, _, m, d = test_data.fixture(
            xml="""
      <mujoco>
        <default>
          <geom size=".06" mass="1" contype="0" conaffinity="0"/>
        </default>
        <worldbody>
          <body mocap="true" pos=".3 -.2 .8" euler="10 -15 20">
            <body pos=".1 .2 -.1">
              <geom type="box" size=".03 .05 .07" euler="5 -10 15"/>
            </body>
            <body pos=".2 -.1 .1">
              <joint axis="0 1 1"/>
              <geom pos=".1 .03 -.02"/>
            </body>
            <body/>
          </body>
          <body pos="-.8 .1 .5">
            <joint axis="1 0 0"/>
            <geom pos=".1 0 .03"/>
            <body/>
          </body>
          <body mocap="true" pos=".5 .6 .2" euler="-20 5 10">
            <body pos="0 -.1 .1">
              <geom/>
            </body>
          </body>
        </worldbody>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=0,
            njmax=0,
        )
        rng = np.random.default_rng(31)
        qpos = rng.normal(size=d.qpos.shape).astype(np.float32) * 0.25
        mocap_pos, mocap_quat = d.mocap_pos.numpy(), d.mocap_quat.numpy()
        if nworld == 2:
            mocap_pos[1] += [0.07, -0.05, 0.03]
            for index in range(m.nmocap):
                quat = mocap_quat[1, index].astype(float)
                mujoco.mju_quatIntegrate(quat, np.array([-0.2, 0.1, 0.3]), 0.2)
                mocap_quat[1, index] = quat
        d.qpos.assign(qpos)
        d.mocap_pos.assign(mocap_pos)
        d.mocap_quat.assign(mocap_quat)
        mjw.kinematics(m, d)
        mjw.com_pos(m, d)
        bc = io_bwd.create_context(m, d)
        count = m.ngeom if contact else m.nbody
        pos_bar = rng.normal(size=(nworld, count, 3)).astype(np.float32)
        quat_bar = rng.normal(size=(nworld, count, 4)).astype(np.float32)
        cdof_bar = rng.normal(size=(nworld, m.nv, 6)).astype(np.float32)
        com_bar = np.zeros((nworld, m.nbody, 3), np.float32)
        roots = np.flatnonzero(m.body_rootid.numpy() == np.arange(m.nbody))[1:]
        com_bar[:, roots] = rng.normal(size=(nworld, len(roots), 3))
        (bc.res_geom_xpos if contact else bc.adj_xipos).assign(pos_bar)
        (bc.res_geom_xquat if contact else bc.adj_xiquat).assign(quat_bar)
        bc.adj_cdof.assign(cdof_bar)
        bc.adj_subtree_com.assign(com_bar)
        bc.adj_mocap_pos.fill_(wp.vec3(0.125))
        bc.adj_mocap_quat.fill_(wp.quat(-0.125, -0.125, -0.125, -0.125))
        smooth_bwd.kinematics_mocap_backward(m, d, bc, contact=contact, scale=1.0)
        position_grad = bc.adj_mocap_pos.numpy() - 0.125
        rotation_grad = bc.adj_mocap_quat.numpy() + 0.125
        for world in range(nworld):
            native = mujoco.MjData(mjm)

            def evaluate(position, quaternion, native=native, world=world):
                native.qpos[:] = qpos[world]
                native.mocap_pos[:], native.mocap_quat[:] = position, quaternion
                mujoco.mj_forward(mjm, native)
                rotations = np.empty((count, 4))
                for item in range(count):
                    body = mjm.geom_bodyid[item] if contact else item
                    local = mjm.geom_quat[item] if contact else mjm.body_iquat[item]
                    mujoco.mju_mulQuat(rotations[item], native.xquat[body], local)
                points = native.geom_xpos if contact else native.xipos
                return (
                    np.sum(pos_bar[world] * points)
                    + np.sum(quat_bar[world] * rotations)
                    + np.sum(cdof_bar[world] * native.cdof)
                    + np.sum(com_bar[world] * native.subtree_com)
                )

            for mocap in range(m.nmocap):
                for axis, direction in enumerate(np.eye(3)):
                    position_values, rotation_values, quaternions = [], [], []
                    for sign in (-1, 1):
                        position = mocap_pos[world].astype(float)
                        position[mocap, axis] += sign * 1e-6
                        position_values.append(evaluate(position, mocap_quat[world]))
                        quaternion = mocap_quat[world].astype(float)
                        mujoco.mju_quatIntegrate(quaternion[mocap], direction, sign * 1e-6)
                        quaternions.append(quaternion[mocap].copy())
                        rotation_values.append(evaluate(mocap_pos[world], quaternion))
                    tangent = (quaternions[1] - quaternions[0]) / 2e-6
                    np.testing.assert_allclose(
                        position_grad[world, mocap, axis],
                        (position_values[1] - position_values[0]) / 2e-6,
                        rtol=1e-5,
                        atol=1e-5,
                    )
                    np.testing.assert_allclose(
                        rotation_grad[world, mocap] @ tangent,
                        (rotation_values[1] - rotation_values[0]) / 2e-6,
                        rtol=1e-5,
                        atol=1e-5,
                    )
        if nworld == 2:
            self.assertFalse(np.allclose(*position_grad))
            self.assertFalse(np.allclose(*rotation_grad))


class SmoothAdjointTest(parameterized.TestCase):
    """Position and velocity VJPs include gravity and Coriolis forces."""

    def setUp(self):
        super().setUp()
        saved_rules = diff.RULES.copy()
        self.addCleanup(lambda: (diff.RULES.clear(), diff.RULES.update(saved_rules)))

    @parameterized.product(nworld=(1, 2), fixed_bodies=(0, 129))
    def test_comvel_reverse(self, nworld, fixed_bodies):
        """Joint order, shared rotational axes and descendant terms match native comVel."""
        mjm, _, m, d = test_data.fixture(
            xml=f"""
      <mujoco>
        <default>
          <geom size=".04" mass=".5" contype="0" conaffinity="0"/>
        </default>
        <worldbody>
          <body>
            <freejoint/>
            <geom/>
            <body pos=".3 .1 0">
              <joint type="slide" axis="0 1 0"/>
              <joint type="ball"/>
              <geom/>
              <body pos=".1 -.2 .3">
                <joint axis="1 1 0"/>
                <joint axis="0 1 0"/>
                <geom/>
              </body>
              {'<body pos=".1 0 0"><geom/></body>' * fixed_bodies}
            </body>
          </body>
        </worldbody>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=0,
            njmax=0,
            qpos_noise=0.1,
        )
        rng = np.random.default_rng(367)
        d.qvel.assign(rng.normal(size=d.qvel.shape).astype(np.float32))
        mjw.forward(m, d)
        cvel_bar = rng.normal(size=(nworld, m.nbody, 6)).astype(np.float32)
        dot_bar = rng.normal(size=(nworld, m.nv, 6)).astype(np.float32)
        bc = io_bwd.create_context(m, d)
        if fixed_bodies:
            bc.smooth_children.fill_(wp.nan)
        else:
            self.assertIsNone(bc.smooth_children)
        bc.adj_cdof.zero_()
        bc.res_qvel.fill_(0.25)
        bc.adj_cvel.assign(cvel_bar)
        bc.adj_cdof_dot.assign(dot_bar)
        smooth_bwd._com_vel_backward(m, d, bc)
        result = bc.res_qvel.numpy()
        for world in range(nworld):
            native = mujoco.MjData(mjm)
            native.qpos[:] = d.qpos.numpy()[world]
            mujoco.mj_kinematics(mjm, native)
            mujoco.mj_comPos(mjm, native)
            # At fixed qpos both outputs are linear in qvel, so basis vectors give the exact transpose.
            expected = np.zeros(m.nv)
            for dof, direction in enumerate(np.eye(m.nv)):
                native.qvel[:] = direction
                mujoco.mj_comVel(mjm, native)
                expected[dof] = np.sum(native.cvel * cvel_bar[world]) + np.sum(native.cdof_dot * dot_bar[world])
            np.testing.assert_allclose(result[world] - 0.25, expected, rtol=1e-5, atol=1e-5)
        if nworld == 2:
            self.assertFalse(np.allclose(*result))

    @parameterized.product(nworld=(1, 2), fixed_bodies=(0, 129))
    def test_rne(self, nworld, fixed_bodies):
        """Check derivatives of the RNE force residual at fixed acceleration."""
        mjm, _, m, d = test_data.fixture(
            xml=f"""
      <mujoco>
        <worldbody>
          <body pos="0 0 1">
            <joint axis="0 1 0"/>
            <geom type="capsule" fromto="0 0 0 .3 0 0" size=".04" mass="1" contype="0" conaffinity="0"/>
            <body pos=".3 0 0">
              <joint axis="0 1 0"/>
              <geom type="capsule" fromto="0 0 0 .2 0 .1" size=".03" mass=".7" contype="0" conaffinity="0"/>
              {'<body pos=".1 -.03 .02"><geom size=".01" mass=".002" contype="0" conaffinity="0"/></body>' * fixed_bodies}
            </body>
          </body>
        </worldbody>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=0,
            njmax=0,
        )
        qpos = np.array([[0.3, -0.4], [-0.2, 0.5]], np.float32)[:nworld]
        qvel = np.array([[0.7, -0.5], [-0.4, 0.6]], np.float32)[:nworld]
        qacc = np.array([[0.4, -0.8], [-0.6, 0.3]], np.float32)[:nworld]
        seed = np.array([[0.7, -0.3], [-0.2, 0.8]], np.float32)[:nworld]
        d.qpos.assign(qpos)
        d.qvel.assign(qvel)
        mjw.forward(m, d)
        d.qacc.assign(qacc)
        bc = io_bwd.create_context(m, d)
        bc.res_qpos.fill_(0.25)
        bc.res_qvel.fill_(-0.125)
        bc.lam.assign(seed)
        smooth_bwd._rne_backward(m, d, bc, uses_velocity_solve=False)
        for field, actual in (("qpos", bc.res_qpos.numpy() - 0.25), ("qvel", bc.res_qvel.numpy() + 0.125)):
            expected = np.zeros_like(actual)
            for world in range(nworld):
                native = mujoco.MjData(mjm)
                for column in range(m.nv):
                    values = []
                    for sign in (-1, 1):
                        native.qpos[:], native.qvel[:], native.qacc[:] = qpos[world], qvel[world], qacc[world]
                        getattr(native, field)[column] += sign * 1e-6
                        mujoco.mj_kinematics(mjm, native)
                        mujoco.mj_comPos(mjm, native)
                        mujoco.mj_comVel(mjm, native)
                        force = np.zeros(m.nv)
                        mujoco.mj_rne(mjm, native, 1, force)
                        values.append(seed[world] @ force)
                    expected[world, column] = (values[1] - values[0]) / 2e-6
            self.assertGreater(np.linalg.norm(expected), 1e-4)
            np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)
            if nworld == 2:
                self.assertFalse(np.allclose(*actual))

    @parameterized.product(nworld=(1, 3), groups=(1, 34))
    def test_rne_attached_bodies(self, nworld, groups):
        """Check joint and wrench VJPs across fixed supports, welds and two-axis joints."""
        mjm, mjd, m, d = test_data.fixture(
            xml=f"""
      <mujoco>
        <option timestep=".005" integrator="implicitfast">
          <flag contact="disable"/>
        </option>
        <default>
          <joint damping=".2" armature=".1"/>
          <geom size=".04" mass=".3"/>
        </default>
        <worldbody>
          <replicate count="{groups}" offset=".6 0 0">
            <body pos=".1 .2 .3">
              <geom/>
              <body gravcomp=".2">
                <joint axis="1 0 0"/>
                <joint axis="0 0 1" pos=".06 .04 0"/>
                <geom pos=".05 0 0"/>
                <body pos=".1 .03 0" gravcomp=".6">
                  <geom pos=".02 0 0"/>
                  <body pos=".1 0 0">
                    <geom mass="0"/>
                  </body>
                  <body pos=".04 .1 0">
                    <joint type="slide" axis="1 0 0"/>
                    <geom/>
                  </body>
                </body>
              </body>
            </body>
          </replicate>
        </worldbody>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=0,
            njmax=0,
            qpos_noise=0.3,
            qvel_noise=0.2,
        )
        rng = np.random.default_rng(20)
        d.xfrc_applied.assign(rng.normal(size=(nworld, m.nbody, 6), scale=0.15).astype(np.float32))
        inputs = d.qpos, d.qvel, d.qfrc_applied, d.xfrc_applied
        values = [a.numpy().astype(float) for a in inputs]
        seed = rng.standard_normal(d.qvel.shape).astype(np.float32)
        out = mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0)
        with wp.Tape() as tape:
            mjw.step(m, d, out)
        _, record = next(diff.recorded_states(tape))
        # Only the fused rule reconstructs the derivatives of the motion axes.
        self.assertIs(record.d_bwd.cdof_dot, out.cdof_dot)
        if d.qpos.device.is_cuda:
            out.cdof_dot.fill_(wp.nan)
        tape.backward(grads={out.qvel: wp.array(seed)})
        self.assertEqual(smooth_bwd.use_fused_rne(m, record.context.model_info), d.qpos.device.is_cuda)
        gradients = [a.grad.numpy().astype(float) for a in inputs]

        for w in range(nworld):
            for field in range(len(inputs)):
                direction = rng.standard_normal(values[field][w].shape)
                losses = []
                for step in (1e-6, -1e-6):
                    mujoco.mj_resetData(mjm, mjd)
                    state = mjd.qpos, mjd.qvel, mjd.qfrc_applied, mjd.xfrc_applied
                    for a, x in zip(state, values, strict=True):
                        a[:] = x[w]
                    state[field][:] += step * direction
                    mujoco.mj_step(mjm, mjd)
                    losses.append(mjd.qvel @ seed[w])
                expected = (losses[0] - losses[1]) / 2e-6
                np.testing.assert_allclose(np.sum(gradients[field][w] * direction), expected, rtol=1e-5, atol=1e-5)

    @parameterized.parameters((8, True), (32, True), (32, False))
    def test_rne_weld_groups(self, njoint, concentrated):
        """The same welded mass can sit on one slider or be distributed over all of them."""
        welded = "<body><geom/></body>"
        counts = [64] + [0] * (njoint - 1) if concentrated else [64 // njoint] * njoint
        bodies = [f'<body><joint type="slide"/><geom/>{welded * n}</body>' for n in counts]
        mjm, _, m, d = test_data.fixture(
            xml=f"""
      <mujoco>
        <option timestep=".004" gravity="0 0 0">
          <flag contact="disable"/>
        </option>
        <default>
          <geom size=".01" mass=".25"/>
        </default>
        <worldbody>{"".join(bodies)}</worldbody>
      </mujoco>
      """,
            nconmax=0,
            njmax=0,
        )
        m.body_mass.requires_grad = True
        d.qfrc_applied.fill_(1.0)
        out = mjw.make_data(mjm, nconmax=0, njmax=0)
        with wp.Tape() as tape:
            mjw.step(m, d, out)
        tape.backward(grads={out.qvel: wp.ones_like(out.qvel)})
        fused = d.qpos.device.is_cuda and (njoint == 8 or not concentrated)
        self.assertEqual(smooth_bwd.use_fused_rne(m, forward_bwd._model_info(m)), fused)
        mass = mjm.body_subtreemass[mjm.dof_bodyid]
        np.testing.assert_allclose(d.qfrc_applied.grad.numpy()[0], 0.004 / mass, rtol=1e-5)
        expected = np.repeat(-0.004 / mass**2, np.array(counts) + 1)
        np.testing.assert_allclose(m.body_mass.grad.numpy()[0, 1:], expected, rtol=1e-5)

    @parameterized.parameters((6, 9), (11, 9), (60, 1))
    def test_rne_shared_reduction(self, branches, depth):
        """Branches in different warps must see the same partial forces at each round."""
        if not wp.get_device().is_cuda:
            self.skipTest("Requires multiple warps in a block.")
        link = '<body pos=".05 0 .03"><joint axis=".8 -.4 .9" damping=".02" armature=".1"/><geom size=".02" mass=".4"/>'
        chain = link * depth + "</body>" * depth
        _, _, m, d = test_data.fixture(
            xml=f"""
      <mujoco>
        <option integrator="implicitfast">
          <flag contact="disable"/>
        </option>
        <worldbody><body><joint armature=".1"/><geom size=".03" mass=".5"/>{chain * branches}</body></worldbody>
      </mujoco>
      """,
            nworld=1024,
            nconmax=0,
            njmax=0,
            qpos_noise=0.15,
            qvel_noise=0.3,
        )
        mjw.fwd_position(m, d)
        mjw.fwd_velocity(m, d)
        d.qfrc_applied.requires_grad = True
        d.xfrc_applied.requires_grad = True
        bc = io_bwd.create_context(m, d, model_info=forward_bwd._model_info(m))
        self.assertTrue(smooth_bwd.use_fused_rne(m, bc.model_info))
        self.assertGreater(bc.model_info.rne_axis.size, 32)
        rng = np.random.default_rng(51)
        for x in (bc.lam, bc.qacc_delta, bc.adj_efc_Ma, d.qacc):
            x.assign(rng.standard_normal(size=x.shape, dtype=np.float32))

        # Hold every input fixed, including the two solves' outputs. This isolates
        # shared-memory reuse from the summation order of sparse factorization.
        outputs = (bc.adj_qpos, bc.adj_qvel, d.qfrc_applied.grad, d.xfrc_applied.grad)

        def run_fused_rne():
            for x in outputs:
                x.zero_()
            smooth_bwd._rne_backward_fused(m, d, d, bc)

        run_fused_rne()
        expected = [x.numpy().copy() for x in outputs]
        # The staged calculation sums individual descendants without reusing
        # partial sums. It supplies an independent reference for each joint.
        staged = io_bwd.create_context(m, d)
        staged.res_qpos.zero_()
        staged.res_qvel.zero_()
        staged.lam = bc.lam
        staged.adj_efc_Ma = bc.adj_efc_Ma
        staged.qacc_delta = bc.qacc_delta
        smooth_bwd._rne_backward(m, d, staged, uses_velocity_solve=True)
        # A rotation of the entire model about gravity leaves the contraction
        # invariant. Check that identity exactly, avoiding cancellation in the
        # staged projection of the root.
        np.testing.assert_array_equal(expected[0][:, 0], 0.0)
        np.testing.assert_allclose(expected[0][:, 1:], -staged.res_qpos.numpy()[:, 1:], rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(expected[1], -staged.res_qvel.numpy(), rtol=1e-5, atol=1e-5)
        with wp.ScopedCapture() as capture:
            run_fused_rne()
        for _ in range(8):
            wp.capture_launch(capture.graph)
            for x, value in zip(outputs, expected, strict=True):
                np.testing.assert_array_equal(x.numpy(), value)

    @parameterized.product(nworld=(1, 2, 3), extra=(0, 30))
    def test_free_base_rne(self, nworld, extra):
        """Free rotation includes off-center inertias, gravity, an applied wrench and the mass term."""
        mjm, _, m, d = test_data.fixture(
            xml=f"""
      <mujoco>
        <worldbody>
          <body pos=".1 -.2 1" euler="20 10 -15" gravcomp=".25">
            <freejoint/>
            <geom type="box" pos=".03 .05 .02" size=".1 .2 .1" mass="1.3"/>
            <body pos=".1 .02 .15" gravcomp=".6">
              <joint type="ball"/>
              <geom type="capsule" fromto="0 0 0 .25 .1 0" size=".04" mass=".7"/>
              <body pos=".25 .1 0">
                <joint axis="0 1 0"/>
                <geom type="capsule" fromto="0 0 0 .15 0 .1" size=".03" mass=".4"/>
              </body>
            </body>
          </body>
          <body pos="0 0 .7">
            <joint type="slide" axis="0 1 0"/>
            <geom size=".05" mass=".7"/>
            <body pos=".1 .1 0">
              <geom size=".03" mass=".1"/>
            </body>
            {'<body pos=".2 -.1 .02"><geom size=".01" mass=".002"/></body>' * extra}
          </body>
        </worldbody>
        <option>
          <flag contact="disable"/>
        </option>
      </mujoco>
      """,
            nworld=nworld,
            qvel_noise=0.3,
        )
        rng = np.random.default_rng(35)
        qpos = d.qpos.numpy().astype(float)
        for position in qpos:
            mujoco.mj_integratePos(mjm, position, rng.normal(size=m.nv), 0.2)
        d.qpos.assign(qpos.astype(np.float32))
        wrench = rng.normal(size=(nworld, m.nbody, 6)).astype(np.float32)
        d.xfrc_applied.assign(wrench)
        mjw.forward(m, d)
        qacc, lam, y, v = (rng.normal(size=d.qvel.shape).astype(np.float32) for _ in range(4))
        d.qacc.assign(qacc)
        bc = io_bwd.create_context(m, d)
        bc.ceff.fill_(wp.nan)
        bc.adj_subtree_com.fill_(wp.nan)
        bc.res_qpos.fill_(0.25)
        bc.res_qvel.zero_()
        bc.lam.assign(lam)
        bc.adj_efc_Ma.assign(y)
        bc.qacc_delta.assign(v)
        smooth_bwd._rne_backward(m, d, bc, uses_velocity_solve=True)
        actual = bc.res_qpos.numpy() - 0.25
        if d.qpos.device.is_cuda:
            # Check the tiled projection against the staged pullback at exactly the
            # same acceleration, then check the contraction against CPU dynamics.
            d.qfrc_applied.requires_grad = True
            d.xfrc_applied.requires_grad = True
            smooth_bwd._applied_force_backward(m, d, d, bc.lam)
            force_bar = d.xfrc_applied.grad.numpy().copy()
            d.qfrc_applied.grad.zero_()
            d.xfrc_applied.grad.zero_()
            bc.model_info = forward_bwd._model_info(m)
            bc.adj_qpos.zero_()
            bc.adj_qvel.zero_()
            smooth_bwd._rne_backward_fused(m, d, d, bc)
            np.testing.assert_allclose(bc.adj_qpos.numpy(), -actual, rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(bc.adj_qvel.numpy(), -bc.res_qvel.numpy(), rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(d.xfrc_applied.grad.numpy(), force_bar, rtol=1e-5, atol=1e-5)
            np.testing.assert_array_equal(d.qfrc_applied.grad.numpy(), lam)
            actual = -bc.adj_qpos.numpy()
        np.testing.assert_array_equal(actual[:, :3], 0.0)
        qpos, qvel = d.qpos.numpy().astype(float), d.qvel.numpy()
        native = mujoco.MjData(mjm)
        mass = np.empty((m.nv, m.nv))
        for world in range(nworld):
            native.qvel[:] = qvel[world]
            for direction in np.eye(m.nv):
                values, positions = [], []
                for sign in (-1, 1):
                    native.qpos[:] = qpos[world]
                    mujoco.mj_integratePos(mjm, native.qpos, direction, sign * 1e-6)
                    positions.append(native.qpos.copy())
                    mujoco.mj_forward(mjm, native)
                    mujoco.mj_fullM(mjm, native, mass)
                    residual = mass @ qacc[world] + native.qfrc_bias - native.qfrc_gravcomp
                    for body in range(1, m.nbody):
                        load = -wrench[world, body].astype(float)
                        mujoco.mj_applyFT(mjm, native, load[:3], load[3:], native.xipos[body], body, residual)
                    values.append(lam[world] @ residual - y[world] @ mass @ v[world])
                tangent = (positions[0] - positions[1]) / 2e-6
                np.testing.assert_allclose(
                    actual[world] @ tangent, (values[0] - values[1]) / 2e-6, atol=1e-5, rtol=1e-5
                )
        if nworld == 2:
            self.assertFalse(np.allclose(*actual))

    @parameterized.product(nworld=(1, 2), joint=("hinge", "slide", "ball", "free"))
    def test_spring_qpos(self, nworld, joint):
        """Differentiate spring forces with respect to joint position."""
        mjm, _, m, d = test_data.fixture(
            xml=f"""
      <mujoco>
        <option gravity="0 0 0"/>
        <worldbody>
          <body>
            <joint type="{joint}" stiffness="2"/>
            <geom type="box" size=".1 .2 .3" mass="1" contype="0" conaffinity="0"/>
          </body>
        </worldbody>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=0,
            njmax=0,
        )
        qpos = d.qpos.numpy()
        for world in range(nworld):
            position = qpos[world].astype(float)
            mujoco.mj_integratePos(mjm, position, np.linspace(0.3, 0.8, m.nv), 0.4 * (world + 1))
            qpos[world] = position
        d.qpos.assign(qpos)
        seed = np.linspace(-0.7, 0.4, nworld * m.nv, dtype=np.float32).reshape(nworld, m.nv)
        bc = io_bwd.create_context(m, d)
        bc.adj_qpos.fill_(0.25)
        bc.adj_qvel.zero_()
        bc.adj_efc_Ma.zero_()
        bc.lam.assign(seed)
        smooth_bwd._joint_forces_backward(m, d, d, d.qacc, bc)
        actual = 0.25 - bc.adj_qpos.numpy()
        for world in range(nworld):
            native = mujoco.MjData(mjm)
            for direction in np.eye(m.nv):
                values, perturbed = [], []
                for sign in (-1, 1):
                    native.qpos[:] = qpos[world]
                    mujoco.mj_integratePos(mjm, native.qpos, direction, sign * 1e-6)
                    perturbed.append(native.qpos.copy())
                    mujoco.mj_forward(mjm, native)
                    values.append(-seed[world] @ native.qfrc_passive)
                tangent = (perturbed[1] - perturbed[0]) / 2e-6
                np.testing.assert_allclose(
                    actual[world] @ tangent, (values[1] - values[0]) / 2e-6, rtol=1e-5, atol=1e-5
                )
        if nworld == 2:
            self.assertFalse(np.allclose(*actual))


class InertialParameterTest(parameterized.TestCase):
    """Mass and armature gradients include the implicit integration solve."""

    def setUp(self):
        super().setUp()
        saved_rules = diff.RULES.copy()
        self.addCleanup(lambda: (diff.RULES.clear(), diff.RULES.update(saved_rules)))

    @parameterized.product(integrator=("Euler", "implicitfast"), worlds=((1, 1), (2, 1), (2, 2)))
    def test_mass_and_armature(self, integrator, worlds):
        """Mass and armature gradients include both the acceleration and integration terms."""
        nworld, model_worlds = worlds
        mjm, _, m, d = test_data.fixture(
            xml=f"""
      <mujoco>
        <option timestep=".04" gravity="0 0 0" solver="Newton" integrator="{integrator}"/>
        <worldbody>
          <body>
            <joint type="slide" damping="10" armature=".3"/>
            <geom size=".1" mass=".7" contype="0" conaffinity="0"/>
          </body>
        </worldbody>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=0,
            njmax=0,
            batch_sizes={"body_mass": model_worlds, "dof_armature": model_worlds},
        )
        d.qvel.assign(np.array([[0.8], [-0.6]], np.float32)[:nworld])
        d.qfrc_applied.fill_(1.2)
        if model_worlds == 2:
            mass = m.body_mass.numpy()
            mass[1, 1] = 1.1
            m.body_mass.assign(mass)
            m.dof_armature.assign(np.array([[0.3], [0.2]], np.float32))
        m.body_mass.requires_grad = m.dof_armature.requires_grad = True
        out = mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0)
        for name in ("qpos", "qvel", "qacc"):
            vars(out)[name].fill_(wp.inf)
        with wp.Tape() as tape:
            mjw.step(m, d, out)
        m.body_mass.grad.fill_(0.25)
        m.dof_armature.grad.fill_(0.25)
        tape.backward(
            grads={
                out.qpos: wp.full_like(out.qpos, 0.3),
                out.qvel: wp.ones_like(out.qvel),
                out.qacc: wp.full_like(out.qacc, 0.01),
            }
        )
        masses = m.body_mass.numpy()[:, 1] + m.dof_armature.numpy()[:, 0]
        mass = masses[np.arange(nworld) % model_worlds]
        dt = mjm.opt.timestep
        force = 1.2 - 10 * d.qvel.numpy()[:, 0]
        per_world = -dt * (1 + 0.3 * dt) * force / (mass + dt * 10) ** 2 - 0.01 * force / mass**2
        expected = 0.25 + per_world.reshape(-1, model_worlds).sum(axis=0)
        np.testing.assert_allclose(m.body_mass.grad.numpy()[:, 1], expected, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(m.dof_armature.grad.numpy()[:, 0], expected, rtol=1e-5, atol=1e-5)
        for world in range(nworld):
            mjm.body_mass[1] = m.body_mass.numpy()[world % model_worlds, 1]
            mjm.dof_armature[0] = m.dof_armature.numpy()[world % model_worlds, 0]
            native = mujoco.MjData(mjm)
            mujoco.mj_setConst(mjm, native)
            native.qvel[:], native.qfrc_applied[:] = d.qvel.numpy()[world], 1.2
            mujoco.mj_step(mjm, native)
            np.testing.assert_allclose(out.qvel.numpy()[world], native.qvel, rtol=1e-5, atol=1e-5)
        if nworld == 2:
            self.assertFalse(np.allclose(*out.qvel.numpy()))
        tape.zero()
        np.testing.assert_array_equal(m.body_mass.grad.numpy(), 0)
        np.testing.assert_array_equal(m.dof_armature.grad.numpy(), 0)

    @parameterized.product(worlds=((1, 1), (2, 1), (2, 2)), case=(("Euler", "hinge"), ("implicitfast", "free")))
    def test_inertial_parameters(self, worlds, case):
        """Check shared and per-world inertial parameters on joint and welded bodies."""
        nworld, model_worlds = worlds
        integrator, joint = case
        names = ("body_mass", "body_inertia", "body_ipos", "body_iquat")
        mjm, _, m, d = test_data.fixture(
            xml=f"""
      <mujoco>
        <option timestep=".01" solver="Newton" integrator="{integrator}"/>
        <worldbody>
          <body pos=".2 -.1 .3" euler="17 -23 9">
            <joint type="{joint}" axis=".2 .7 .3" damping=".6" armature=".03"/>
            <inertial pos=".13 -.08 .1" mass="1" diaginertia=".2 .3 .4" euler="11 19 -27"/>
            <geom type="box" size=".1 .2 .3" contype="0" conaffinity="0"/>
            <body pos=".3 .1 -.2" euler="21 -13 19">
              <joint type="ball" damping=".2" armature=".02"/>
              <inertial pos="-.1 .05 .07" mass=".6" diaginertia=".04 .06 .07" euler="-9 31 7"/>
              <geom size=".1" contype="0" conaffinity="0"/>
              <body pos=".2 .1 -.1" gravcomp=".3">
                <inertial pos="-.03 .08 .04" mass=".2" diaginertia=".01 .02 .025" euler="5 3 11"/>
              </body>
            </body>
          </body>
        </worldbody>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=0,
            njmax=0,
            batch_sizes=dict.fromkeys((*names, "body_subtreemass"), model_worlds),
        )
        rng = np.random.default_rng(23)
        qpos = d.qpos.numpy().copy()
        for world in range(nworld):
            position = qpos[world].astype(float)
            mujoco.mj_integratePos(mjm, position, rng.normal(size=m.nv), 0.2)
            qpos[world] = position
        d.qpos.assign(qpos)
        qvel = rng.normal(size=d.qvel.shape).astype(np.float32) * 3
        d.qvel.assign(qvel)
        wrench = rng.normal(size=(nworld, m.nbody, 6)).astype(np.float32)
        d.xfrc_applied.assign(wrench)
        for name in names:
            field = vars(m)[name]
            if model_worlds == 2:
                values = field.numpy()
                if name == "body_iquat":
                    for body in range(1, m.nbody):
                        rotation = values[1, body].astype(float)
                        mujoco.mju_quatIntegrate(rotation, np.array([0.2, -0.3, 0.4]), 0.2)
                        values[1, body] = rotation
                else:
                    values[1] *= 1.2
                field.assign(values)
            field.requires_grad = True
        mjw.set_const(m, d, groups=mjw.SetConstGroup.FIXED)
        seed = rng.normal(size=d.qvel.shape).astype(np.float32)
        out = mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0)
        with wp.Tape() as tape:
            mjw.step(m, d, out)
        for name in names:
            vars(m)[name].grad.fill_(0.125)
        tape.backward(grads={out.qvel: wp.array(seed)})
        _, record = next(diff.recorded_states(tape))
        self.assertEqual(smooth_bwd.use_fused_rne(m, record.context.model_info), d.qpos.device.is_cuda)
        parameters = {name: vars(m)[name].numpy().astype(float) for name in names}

        def reference(check_forward=False):
            loss = 0.0
            for world in range(nworld):
                for name in names:
                    getattr(mjm, name)[:] = parameters[name][world % model_worlds]
                native = mujoco.MjData(mjm)
                mujoco.mj_setConst(mjm, native)
                native.qpos[:], native.qvel[:] = qpos[world], qvel[world]
                native.xfrc_applied[:] = wrench[world]
                mujoco.mj_step(mjm, native)
                if check_forward:
                    np.testing.assert_allclose(out.qvel.numpy()[world], native.qvel, rtol=1e-5, atol=1e-5)
                loss += seed[world] @ native.qvel
            return loss

        reference(check_forward=True)
        for name in names:
            actual = vars(m)[name].grad.numpy() - 0.125
            self.assertGreater(np.linalg.norm(actual[:, 1:]), 1e-5)
            for batch in range(model_worlds):
                for body in range(1, m.nbody):
                    original = parameters[name][batch, body].copy()
                    for direction in np.eye(1 if name == "body_mass" else 3):
                        values, perturbed = [], []
                        for sign in (-1, 1):
                            value = original.copy()
                            if name == "body_iquat":
                                mujoco.mju_quatIntegrate(value, direction, sign * 1e-5)
                            else:
                                value += sign * 1e-5 * direction.reshape(value.shape)
                            parameters[name][batch, body] = value
                            perturbed.append(value)
                            values.append(reference())
                        parameters[name][batch, body] = original
                        tangent = (perturbed[1] - perturbed[0]) / 2e-5
                        np.testing.assert_allclose(
                            np.sum(actual[batch, body] * tangent),
                            (values[1] - values[0]) / 2e-5,
                            rtol=2e-4,
                            atol=2e-5,
                            err_msg=f"{name} {batch} {body}",
                        )
        if nworld == 2:
            self.assertFalse(np.allclose(*out.qvel.numpy()))

    @parameterized.parameters("body_ipos", "body_iquat")
    def test_compiled_inertial_layout(self, field):
        """Reject gradients for omitted free-body mass matrix couplings."""
        mjm, _, m, d = test_data.fixture(
            xml="""
      <mujoco><worldbody><body>
        <freejoint/>
        <geom type="box" size=".1 .2 .3" mass="1" contype="0" conaffinity="0"/>
      </body></worldbody></mujoco>
      """,
            nconmax=0,
            njmax=0,
        )
        out = mjw.make_data(mjm, nconmax=0, njmax=0)
        with wp.Tape():
            mjw.step(m, d, out)
        # The layout check remains effective after caching support with no parameter gradients.
        getattr(m, field).requires_grad = True
        with self.assertRaisesRegex(NotImplementedError, f"{field}.*missing couplings"), wp.Tape():
            mjw.step(m, d, out)

    def test_batched_inertial_parameters(self):
        """Each parameter sums only the worlds that share the same model row."""
        nworld = 521  # Several contributions per thread and a partial final batch.
        sizes = {"body_mass": 1, "body_inertia": 2, "body_ipos": 3, "body_iquat": 5}
        mjm, _, m, d = test_data.fixture(
            xml="""
      <mujoco>
        <option integrator="implicitfast">
          <flag contact="disable"/>
        </option>
        <worldbody>
          <body>
            <geom size=".1"/>
          </body>
          <body>
            <joint axis="1 0 0" damping=".2"/>
            <joint axis="0 1 0" damping=".1"/>
            <inertial pos=".1 -.1 .2" mass="1" diaginertia=".2 .3 .4" euler="11 19 -27"/>
            <body pos=".2 .1 0">
              <geom type="box" size=".1 .04 .05" mass=".6"/>
            </body>
          </body>
        </worldbody>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=0,
            njmax=0,
            batch_sizes=sizes,
        )
        rng = np.random.default_rng(47)
        for field in (d.qpos, d.qvel):
            field.assign(rng.standard_normal(field.shape, dtype=np.float32))
        d.xfrc_applied.assign(rng.standard_normal((nworld, m.nbody, 6), dtype=np.float32))
        mid, out = [mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0) for _ in range(2)]
        seed = wp.array(rng.standard_normal(out.qvel.shape, dtype=np.float32))

        def gradients(model):
            for name in sizes:
                vars(model)[name].requires_grad = True
            with wp.Tape() as tape:
                mjw.step(model, d, mid)
                mjw.step(model, mid, out)
                mjw.fwd_kinematics(model, out)
            tape.zero()
            tape.backward(grads={out.qvel: seed})
            return {name: vars(model)[name].grad.numpy() for name in sizes}

        individual = gradients(mjw.put_model(mjm, batch_sizes=dict.fromkeys(sizes, nworld)))
        shared = gradients(m)
        for name, size in sizes.items():
            expected = np.zeros_like(shared[name], dtype=float)
            np.add.at(expected, np.arange(nworld) % size, individual[name])
            np.testing.assert_array_equal(shared[name][:, :2], 0.0)
            np.testing.assert_allclose(shared[name], expected, rtol=1e-5, atol=1e-5, err_msg=name)

    @parameterized.product(nworld=(1, 2), prefix=(0, 28))
    def test_floating_chain(self, nworld, prefix):
        """Check tangent derivatives, including a free rotation across a warp boundary."""
        sliders = (
            ""
            if not prefix
            else f"""
      <replicate count="{prefix}" offset=".2 0 0">
        <body><joint type="slide" damping=".1"/><geom size=".03" mass=".2"/></body>
      </replicate>"""
        )
        mjm, mjd, m, d = test_data.fixture(
            xml=f"""
      <mujoco>
        <option timestep=".004" integrator="implicitfast">
          <flag contact="disable"/>
        </option>
        <worldbody>
          {sliders}
          <body pos="0 0 1" euler="8 4 10" gravcomp=".15">
            <freejoint/>
            <geom type="box" pos=".01 -.03 .02" size=".12 .1 .1" mass="2"/>
            <body pos=".11 0 .05">
              <joint type="ball" armature=".1" damping=".15"/>
              <geom type="capsule" fromto="0 0 0 .3 0 0" size=".03" mass=".4"/>
              <body pos=".3 0 0">
                <joint name="wrist" axis="0 1 0" damping=".35" armature=".04"/>
                <geom pos=".08 .04 0" size=".07" mass=".35"/>
              </body>
            </body>
          </body>
        </worldbody>
        <actuator>
          <position joint="wrist" kp="8" kv=".6"/>
        </actuator>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=0,
            njmax=0,
        )
        rng = np.random.default_rng(191)
        arrays = d.qpos, d.qvel, d.ctrl, d.qfrc_applied, d.xfrc_applied
        for a in arrays[1:]:
            a.assign(rng.normal(scale=0.1, size=a.numpy().shape).astype(np.float32))
        initial = [a.numpy().copy().astype(float) for a in arrays]
        seed = rng.normal(size=(nworld, m.nq + m.nv)).astype(np.float32)
        states = [d] + [mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0) for _ in range(4)]
        out = states[-1]
        with wp.Tape() as tape:
            for src, dst in pairwise(states):
                mjw.step(m, src, dst)
        tape.backward(
            grads={
                a: wp.array(s.copy()) for a, s in zip((out.qpos, out.qvel), np.split(seed, [m.nq], axis=1), strict=True)
            }
        )
        actual = [a.grad.numpy() for a in arrays]
        for w in range(nworld):
            for _ in range(5):
                tangent = rng.normal(size=m.nv)
                directions = [rng.normal(size=a[w].shape) for a in initial[1:]]
                values, positions = [], []
                for sign in (-1, 1):
                    mujoco.mj_resetData(mjm, mjd)
                    mjd.qpos[:] = initial[0][w]
                    mujoco.mj_integratePos(mjm, mjd.qpos, tangent, sign * 1e-6)
                    positions.append(mjd.qpos.copy())
                    fields = mjd.qvel, mjd.ctrl, mjd.qfrc_applied, mjd.xfrc_applied
                    for a, x, h in zip(fields, initial[1:], directions, strict=True):
                        a[:] = x[w] + sign * 1e-6 * h
                    mujoco.mj_step(mjm, mjd, nstep=4)
                    values.append(seed[w] @ np.concatenate([mjd.qpos, mjd.qvel]))
                directions.insert(0, (positions[1] - positions[0]) / 2e-6)
                result = sum(np.sum(a[w] * h) for a, h in zip(actual, directions, strict=True))
                np.testing.assert_allclose(result, (values[1] - values[0]) / 2e-6, rtol=1e-5, atol=1e-5)
        if nworld == 2:
            self.assertFalse(np.allclose(*actual[0]))

    @parameterized.parameters(1, 2)
    def test_gravcomp_update(self, nworld):
        """The position gradient uses the current passive gravity compensation in each world."""
        mjm, mjd, m, d = test_data.fixture(
            xml="""
      <mujoco>
        <option timestep=".01"/>
        <worldbody>
          <body gravcomp="1">
            <joint axis="0 1 0"/>
            <geom type="capsule" fromto="0 0 0 .2 0 0" size=".02" mass="1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=0,
            njmax=0,
            batch_sizes={"body_gravcomp": nworld},
        )
        out = mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0)
        qpos = np.array([[0.4], [-0.2]], np.float32)[:nworld]
        comp = np.array([[0.0, 1.0], [0.0, 0.3]], np.float32)[:nworld]
        d.qpos.assign(qpos)
        d.qvel.fill_(0.2)
        m.body_gravcomp.zero_()
        seed = wp.ones_like(out.qvel)

        def run():
            with wp.Tape() as tape:
                mjw.step(m, d, out)
            tape.zero()
            tape.backward(grads={out.qvel: seed})

        run()
        if d.qpos.device.is_cuda:
            with wp.ScopedCapture() as capture:
                run()
        m.body_gravcomp.assign(comp)
        if d.qpos.device.is_cuda:
            wp.capture_launch(capture.graph)
        else:
            run()

        def velocity(q):
            mujoco.mj_resetData(mjm, mjd)
            mjd.qpos[0], mjd.qvel[0] = q, 0.2
            mujoco.mj_step(mjm, mjd)
            return mjd.qvel[0]

        for w in range(nworld):
            mjm.body_gravcomp[:] = comp[w]
            q = float(qpos[w, 0])
            expected = (velocity(q + 1e-6) - velocity(q - 1e-6)) / 2e-6
            np.testing.assert_allclose(out.qvel.numpy()[w, 0], velocity(q), atol=1e-5, rtol=1e-5)
            np.testing.assert_allclose(d.qpos.grad.numpy()[w, 0], expected, atol=1e-5, rtol=1e-5)
        if nworld == 2:
            self.assertFalse(np.allclose(*d.qpos.grad.numpy()))


class ActuationTest(parameterized.TestCase):
    @parameterized.product(
        nworld=(1, 2),
        integrator=("Euler", "implicitfast"),
        dynamics=(
            ("integrator", False, False),
            ("filter", False, False),
            ("filterexact", False, False),
            ("filter", True, False),
            ("filterexact", True, True),
            ("integrator", True, True),
        ),
    )
    def test_activation_rollout(self, nworld, integrator, dynamics):
        """Pre-step activation and output cotangents remain distinct across retained states."""
        dyntype, early, limited = dynamics
        limits = 'actrange="-.5 .5"' if limited else ""
        mjm, _, m, d = test_data.fixture(
            xml=f"""
      <mujoco>
        <option timestep=".04" gravity="0 0 0" solver="Newton" integrator="{integrator}"/>
        <worldbody>
          <body>
            <joint name="slide" type="slide" damping=".2"/>
            <geom size=".1" mass="2" contype="0" conaffinity="0"/>
          </body>
        </worldbody>
        <actuator>
          <general joint="slide" dyntype="{dyntype}" dynprm=".1" gainprm="2"
                   biastype="affine" biasprm="0 0 -.1" actearly="{str(early).lower()}" {limits}/>
        </actuator>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=0,
            njmax=0,
        )
        activation = np.array([[0.4], [-0.3]] if limited else [[0.12], [-0.2]], np.float32)[:nworld]
        control = np.array([[2.0], [-0.35]] if limited else [[0.35], [-0.45]], np.float32)[:nworld]
        velocity = np.array([[0.2], [-0.3]], np.float32)[:nworld]
        d.act.assign(activation)
        d.ctrl.assign(control)
        d.qvel.assign(velocity)
        d.act.requires_grad = d.ctrl.requires_grad = True
        states = [d, *(mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0) for _ in range(2))]
        weights = {"qpos": 0.3, "qvel": 0.7, "act": -0.2, "act_dot": 0.05}
        for state in states[1:]:
            for field in weights:
                getattr(state, field).fill_(wp.inf)
        with wp.Tape() as tape:
            for source, target in pairwise(states):
                mjw.step(m, source, target)
        d.act.grad.fill_(0.17)
        d.ctrl.grad.fill_(-0.23)
        output = states[-1]
        world_weights = np.array([[1.0], [-0.8]], np.float32)[:nworld]
        tape.backward(
            grads={getattr(output, field): wp.array(weight * world_weights) for field, weight in weights.items()}
        )
        for world in range(nworld):
            native = mujoco.MjData(mjm)
            native.act[:], native.ctrl[:], native.qvel[:] = activation[world], control[world], velocity[world]
            mujoco.mj_step(mjm, native, 2)
            for field in weights:
                np.testing.assert_allclose(
                    getattr(output, field).numpy()[world], getattr(native, field), rtol=1e-5, atol=1e-5
                )
            for field, initial_grad in (("act", 0.17), ("ctrl", -0.23)):
                values = []
                for sign in (-1, 1):
                    mujoco.mj_resetData(mjm, native)
                    native.act[:], native.ctrl[:], native.qvel[:] = activation[world], control[world], velocity[world]
                    getattr(native, field)[0] += sign * 1e-6
                    mujoco.mj_step(mjm, native, 2)
                    values.append(sum(weight * getattr(native, name)[0] for name, weight in weights.items()))
                expected = initial_grad + world_weights[world, 0] * (values[1] - values[0]) / 2e-6
                np.testing.assert_allclose(getattr(d, field).grad.numpy()[world, 0], expected, rtol=1e-4, atol=1e-5)
        np.testing.assert_array_equal(d.act.numpy(), activation)
        if nworld == 2:
            self.assertFalse(np.allclose(*output.act.numpy()))
            self.assertFalse(np.allclose(*d.act.grad.numpy()))
        # Backward's force/velocity replay must see the activation before integration.
        replay = list(diff.recorded_states(tape))[-1][1].d_bwd
        self.assertFalse(np.allclose(states[1].act.numpy(), activation))
        np.testing.assert_array_equal(replay.act.numpy(), activation)

    @parameterized.product(
        nworld=(1, 2),
        integrator=("Euler", "implicitfast"),
        mode=(
            "affine",
            "control",
            "unclamped_control",
            "force",
            "joint",
            "actuation_disabled",
            "damper_disabled",
            "actuator_damping",
            "stateful_bias",
        ),
    )
    def test_affine_velocity_gradient(self, nworld, integrator, mode):
        """Direct velocity derivatives include damping, multiple actuators, and force clamps."""
        ctrl_limit = 'ctrlrange="-.3 .3"' if mode in ("control", "unclamped_control") else ""
        force_limit = 'forcerange="-.1 .1"' if mode == "force" else ""
        joint_limit = 'actuatorfrcrange="-.1 .1"' if mode == "joint" else ""
        damping = 'damping=".0004 .0002 .0001"' if mode == "actuator_damping" else ""
        gain_type = "fixed" if mode == "stateful_bias" else "affine"
        dynamics = 'dyntype="filter" dynprm=".1" actearly="true"' if mode == "stateful_bias" else ""
        second_actuator = (
            '<general joint="slide" gear="-1" gainprm=".7" biastype="affine" biasprm="0 0 -.0005"/>'
            if mode != "actuator_damping"
            else ""
        )
        mjm, _, m, d = test_data.fixture(
            xml=f"""
      <mujoco>
        <option timestep=".001" gravity="0 0 0" solver="Newton" integrator="{integrator}"/>
        <worldbody>
          <body>
            <joint name="slide" type="slide" damping=".003 .002 .001" {joint_limit}/>
            <geom size=".1" mass="100" contype="0" conaffinity="0"/>
          </body>
        </worldbody>
        <actuator>
          <general joint="slide" gear="2" gaintype="{gain_type}" gainprm="1 0 .0007"
                   biastype="affine" biasprm="0 0 -.0009" {ctrl_limit} {force_limit} {damping} {dynamics}/>
          {second_actuator}
        </actuator>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=0,
            njmax=0,
            batch_sizes={"actuator_gainprm": nworld},
        )
        flags = {
            "unclamped_control": mjw.DisableBit.CLAMPCTRL,
            "actuation_disabled": mjw.DisableBit.ACTUATION,
            "damper_disabled": mjw.DisableBit.DAMPER,
        }
        m.opt.disableflags |= flags.get(mode, 0)
        mjm.opt.disableflags = int(m.opt.disableflags)
        gain = m.actuator_gainprm.numpy()
        if nworld == 2:
            gain[1, 0, 2] *= 1.5
            m.actuator_gainprm.assign(gain)
        velocity = np.array([[0.4], [-0.3]], np.float32)[:nworld]
        control = np.array([[0.6, 0.1], [-0.8, -0.2]], np.float32)[:nworld, : m.nu]
        d.qvel.assign(velocity)
        d.ctrl.assign(control)
        out = mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0)
        out.qacc.fill_(wp.inf)
        with wp.Tape() as tape:
            mjw.step(m, d, out)
        tape.backward(grads={out.qacc: wp.ones_like(out.qacc)})
        expected = np.empty((nworld, 1))
        for world in range(nworld):
            mjm.actuator_gainprm[:] = gain[world]
            native = mujoco.MjData(mjm)
            native.qvel[:], native.ctrl[:] = velocity[world], control[world]
            mujoco.mj_forward(mjm, native)
            np.testing.assert_allclose(out.qacc.numpy()[world], native.qacc, rtol=1e-5, atol=1e-7)
            values = []
            for sign in (-1, 1):
                native.qvel[:] = velocity[world].astype(float) + sign * 1e-6
                mujoco.mj_forward(mjm, native)
                values.append(native.qacc.copy())
            expected[world] = (values[1] - values[0]) / 2e-6
        np.testing.assert_allclose(d.qvel.grad.numpy(), expected, rtol=1e-4, atol=1e-9)
        if nworld == 2:
            self.assertFalse(np.allclose(*out.qacc.numpy()))

    @parameterized.product(nworld=(1, 2), integrator=("Euler", "implicitfast"))
    def test_change_gain_type(self, nworld, integrator):
        """Switch a stateless actuator between fixed and affine gains after recording."""
        mjm, mjd, m, d = test_data.fixture(
            xml=f"""
      <mujoco>
        <option gravity="0 0 0" timestep=".01" integrator="{integrator}"/>
        <worldbody>
          <body>
            <joint name="slide" type="slide"/>
            <geom size=".1" mass="1"/>
          </body>
        </worldbody>
        <actuator>
          <general joint="slide" gainprm="1 3 0"/>
        </actuator>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=0,
            njmax=0,
            batch_sizes={"actuator_gainprm": nworld},
        )
        state = np.array([[0.5, 0, 0.5], [-0.3, 0.2, -0.4]], np.float32)[:nworld]
        gain = m.actuator_gainprm.numpy().copy()
        if nworld == 2:
            gain[1, 0, :3] = (0.7, -2, 1.5)
            m.actuator_gainprm.assign(gain)
        inputs = (d.qpos, d.qvel, d.ctrl)
        for arr, x in zip(inputs, np.split(state, 3, axis=1), strict=True):
            arr.assign(x.copy())
        out = mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0)
        seed = wp.ones_like(out.qvel)

        def run():
            with wp.Tape() as tape:
                mjw.step(m, d, out)
            tape.zero()
            tape.backward(grads={out.qvel: seed})

        def velocity(x):
            mujoco.mj_resetData(mjm, mjd)
            mjd.qpos[0], mjd.qvel[0], mjd.ctrl[0] = x
            mujoco.mj_step(mjm, mjd)
            return mjd.qvel[0]

        run()
        if d.qpos.device.is_cuda:
            with wp.ScopedCapture() as capture:
                run()
        for kind in (mjw.GainType.FIXED, mjw.GainType.AFFINE, mjw.GainType.FIXED):
            m.actuator_gaintype.fill_(int(kind))
            mjm.actuator_gaintype[0] = int(kind)
            out.qvel.fill_(wp.inf)
            for arr in inputs:
                arr.grad.fill_(wp.inf)
            if d.qpos.device.is_cuda:
                wp.capture_launch(capture.graph)
            else:
                run()
            actual = np.column_stack([a.grad.numpy() for a in inputs])
            qvel = out.qvel.numpy()[:, 0]
            for w, x in enumerate(state.astype(float)):
                mjm.actuator_gainprm[:] = gain[w]
                np.testing.assert_allclose(qvel[w], velocity(x), rtol=1e-5, atol=1e-7)
                expected = [(velocity(x + h) - velocity(x - h)) / 2e-6 for h in np.eye(3) * 1e-6]
                np.testing.assert_allclose(actual[w], expected, rtol=1e-5, atol=1e-7)
            if nworld == 2:
                self.assertFalse(np.allclose(*actual))

    @parameterized.product(nworld=(1, 2), integrator=("Euler", "implicitfast"), limit=("control", "force"))
    def test_damped_control(self, nworld, integrator, limit):
        """Check the control gradient with velocity-dependent damping."""
        limits = 'ctrlrange="-.5 .5"' if limit == "control" else 'forcerange="-.5 .5"'
        mjm, _, m, d = test_data.fixture(
            xml=f"""
      <mujoco>
        <option timestep=".04" gravity="0 0 0" integrator="{integrator}" solver="Newton"/>
        <worldbody>
          <body>
            <joint name="slide" type="slide" damping=".4" armature=".1"/>
            <geom size=".1" mass="2" contype="0" conaffinity="0"/>
          </body>
        </worldbody>
        <actuator>
          <motor joint="slide" {limits}/>
        </actuator>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=0,
            njmax=0,
        )
        velocity = np.array([[0.4], [-0.3]], np.float32)[:nworld]
        control = np.array([[0.2], [0.8]], np.float32)[:nworld]
        d.qvel.assign(velocity)
        d.ctrl.assign(control)
        m.dof_damping.requires_grad = True
        out = mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0)
        out.qpos.fill_(wp.inf)
        out.qvel.fill_(wp.inf)
        with wp.Tape() as tape:
            mjw.step(m, d, out)
        tape.backward(grads={out.qpos: wp.full_like(out.qpos, 0.3), out.qvel: wp.ones_like(out.qvel)})
        dt, mass, damping = mjm.opt.timestep, 2.1, 0.4
        denominator = mass + dt * damping
        weight = 1 + 0.3 * dt
        expected_ctrl = dt * weight / denominator * (np.abs(control) < 0.5)
        expected_velocity = np.full((nworld, 1), mass * weight / denominator)
        expected_damping = -dt * weight * (mass * velocity + dt * np.clip(control, -0.5, 0.5)) / denominator**2
        np.testing.assert_allclose(d.ctrl.grad.numpy(), expected_ctrl, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(d.qvel.grad.numpy(), expected_velocity, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(
            m.dof_damping.grad.numpy(), expected_damping.sum(0, keepdims=True), rtol=1e-5, atol=1e-5
        )
        for world in range(nworld):
            native = mujoco.MjData(mjm)
            native.qvel[:], native.ctrl[:] = velocity[world], control[world]
            mujoco.mj_step(mjm, native)
            np.testing.assert_allclose(out.qpos.numpy()[world], native.qpos, rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(out.qvel.numpy()[world], native.qvel, rtol=1e-5, atol=1e-5)
        if nworld == 2:
            self.assertFalse(np.allclose(*out.qvel.numpy()))
            self.assertFalse(np.allclose(*d.ctrl.grad.numpy()))

    @parameterized.product(nworld=(1, 2), integration=("Euler", "Euler_explicit", "implicitfast"))
    def test_small_damping_velocity_gradient(self, nworld, integration):
        """Small force derivatives survive when their timestep-scaled value rounds out of M."""
        integrator = "Euler" if integration == "Euler_explicit" else integration
        mjm, _, m, d = test_data.fixture(
            xml=f"""
      <mujoco>
        <option timestep=".001" gravity="0 0 0" solver="Newton" integrator="{integrator}"/>
        <worldbody>
          <body>
            <joint type="slide" damping=".003"/>
            <geom size=".1" mass="100" contype="0" conaffinity="0"/>
          </body>
        </worldbody>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=0,
            njmax=0,
            batch_sizes={"dof_damping": nworld},
        )
        if integration == "Euler_explicit":
            m.opt.disableflags |= mjw.DisableBit.EULERDAMP
        damping = np.array([[0.003], [0.005]], np.float32)[:nworld]
        m.dof_damping.assign(damping)
        d.qvel.assign(np.array([[0.4], [-0.3]], np.float32)[:nworld])
        out = mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0)
        out.qacc.fill_(wp.inf)
        with wp.Tape() as tape:
            mjw.step(m, d, out)
        tape.backward(grads={out.qacc: wp.ones_like(out.qacc)})
        # Seed acceleration so the small derivative is not hidden by an identity state update.
        np.testing.assert_allclose(d.qvel.grad.numpy(), -damping / 100.0, rtol=1e-5, atol=1e-9)
        if nworld == 2:
            self.assertFalse(np.allclose(*d.qvel.grad.numpy()))

    @parameterized.product(
        nworld=(1, 2),
        integrator=("Euler", "implicitfast"),
        dyn=("integrator", "filter", "filterexact"),
        early=(False, True),
        rollout=((2, False), (4, True)),
    )
    def test_activation(self, nworld, integrator, dyn, early, rollout):
        """Activation and its rate both receive seeds on the final step."""
        steps, limited = rollout
        mjm, mjd, m, d = test_data.fixture(
            xml=f"""
      <mujoco>
        <option timestep=".005" integrator="{integrator}" gravity="0 0 0"/>
        <worldbody>
          <body>
            <joint name="slide" type="slide" axis="1 0 0" damping=".2"/>
            <geom size=".1" mass=".3"/>
          </body>
        </worldbody>
        <actuator>
          <general joint="slide" dyntype="{dyn}" dynprm=".025" actearly="{str(early).lower()}"
                   actlimited="{str(limited).lower()}" actrange="-.3 .3" gaintype="affine" gainprm="2 .6 .2"
                   biastype="affine" biasprm="0 -1.3 -.4"/>
        </actuator>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=0,
            njmax=0,
        )
        inputs = d.qpos, d.qvel, d.act, d.ctrl
        state = np.array([[0.14, 0.2, 0.02, 0.12], [-0.12, -0.08, 0.299, 0.6]], np.float32)[:nworld]
        for i, a in enumerate(inputs):
            a.assign(state[:, i : i + 1].copy())
        states = [d] + [mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0) for _ in range(steps)]
        out = states[-1]
        with wp.Tape() as tape:
            for src, dst in pairwise(states):
                mjw.step(m, src, dst)
        weights = np.array([0.08, -0.31, 0.21, 0.024], np.float32)
        outputs = out.qpos, out.qvel, out.act, out.act_dot
        d.act.grad.fill_(0.17)
        d.ctrl.grad.fill_(-0.23)
        tape.backward(grads={a: wp.full_like(a, float(w)) for a, w in zip(outputs, weights, strict=True)})
        actual = np.column_stack([a.grad.numpy() for a in inputs])
        np.testing.assert_array_equal(d.act.numpy()[:, 0], state[:, 2])
        for index, step in diff.recorded_states(tape):
            self.assertIs(step.d_bwd.act, states[index].act)

        def evaluate(x):
            mujoco.mj_resetData(mjm, mjd)
            mjd.qpos[0], mjd.qvel[0], mjd.act[0], mjd.ctrl[0] = x
            mujoco.mj_step(mjm, mjd, nstep=steps)
            return np.array([mjd.qpos[0], mjd.qvel[0], mjd.act[0], mjd.act_dot[0]])

        result = np.column_stack([a.numpy() for a in outputs])
        for w in range(nworld):
            x = state[w].astype(float)
            np.testing.assert_allclose(result[w], evaluate(x), rtol=1e-5, atol=1e-5)
            reference = np.array([0.0, 0.0, 0.17, -0.23])
            reference += [weights @ (evaluate(x + h) - evaluate(x - h)) / 2e-6 for h in np.eye(4) * 1e-6]
            np.testing.assert_allclose(actual[w], reference, rtol=1e-5, atol=1e-5)
        if nworld == 2:
            self.assertFalse(np.allclose(*actual))

    @parameterized.product(nworld=(1, 2), integrator=("Euler", "implicitfast"))
    def test_fixed_tendon_updates(self, nworld, integrator):
        """Change fixed-tendon coefficients from zero after warm-up and after capture."""
        mjm, mjd, m, d = test_data.fixture(
            xml=f"""
      <mujoco>
        <option timestep=".01" integrator="{integrator}" gravity="0 0 0" tolerance="1e-12"/>
        <worldbody>
          <body>
            <joint name="a" type="slide" axis="1 0 0"/>
            <geom size=".05" mass="1"/>
            <body pos="0 0 1">
              <joint name="b" type="slide" axis="1 1 0"/>
              <geom size=".05" mass=".8"/>
            </body>
          </body>
        </worldbody>
        <tendon>
          <fixed name="t" springlength="-.02 .02">
            <joint joint="a" coef=".8"/>
            <joint joint="b" coef="-.3"/>
          </fixed>
        </tendon>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=0,
            njmax=8,
            batch_sizes={"tendon_stiffness": nworld, "tendon_damping": nworld},
        )
        out = mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=8)
        state = np.array([[0.12, -0.03, 0.4, 0.1], [-0.16, 0.08, -0.25, 0.3]], np.float32)[:nworld]
        d.qpos.assign(state[:, :2].copy())
        d.qvel.assign(state[:, 2:].copy())
        seed = wp.ones_like(out.qvel)

        def run():
            with wp.Tape() as tape:
                mjw.step(m, d, out)
                mjw.fwd_kinematics(m, out)
            tape.zero()
            tape.backward(grads={out.qvel: seed})

        run()
        if d.qpos.device.is_cuda:
            with wp.ScopedCapture() as capture:
                run()
        for scale in (1.0, 0.0):
            stiffness = scale * np.array([[40.0], [12.0]], np.float32)[:nworld]
            damping = scale * np.array([[25.0], [8.0]], np.float32)[:nworld]
            m.tendon_stiffness.assign(stiffness)
            m.tendon_damping.assign(damping)
            m.tendon_armature.fill_(0.03)
            m.tendon_stiffnesspoly.fill_(wp.vec2(0.4, 0.8))
            m.tendon_dampingpoly.fill_(wp.vec2(2.0, 0.3))
            mjw.set_const(m, d)
            if d.qpos.device.is_cuda:
                wp.capture_launch(capture.graph)
            else:
                run()

            actual = np.column_stack([d.qpos.grad.numpy(), d.qvel.grad.numpy()])
            for w in range(nworld):
                mjm.tendon_stiffness[:] = stiffness[w]
                mjm.tendon_damping[:] = damping[w]
                mjm.tendon_armature[:] = 0.03
                mjm.tendon_stiffnesspoly[:] = [0.4, 0.8]
                mjm.tendon_dampingpoly[:] = [2.0, 0.3]
                mujoco.mj_setConst(mjm, mjd)

                def evaluate(x):
                    mujoco.mj_resetData(mjm, mjd)
                    mjd.qpos[:], mjd.qvel[:] = np.split(x, 2)
                    mujoco.mj_step(mjm, mjd)
                    return mjd.qvel.copy()

                x = state[w].astype(float)
                np.testing.assert_allclose(out.qvel.numpy()[w], evaluate(x), rtol=1e-5, atol=1e-6)
                expected = [(evaluate(x + h).sum() - evaluate(x - h).sum()) / 2e-6 for h in np.eye(4) * 1e-6]
                np.testing.assert_allclose(actual[w], expected, rtol=1e-5, atol=1e-6)
            if nworld == 2:
                self.assertFalse(np.allclose(*actual))

    @parameterized.product(nworld=(1, 2), integrator=("Euler", "implicitfast"))
    def test_fixed_tendon(self, nworld, integrator):
        """A constant moment row distributes one gripper control to two scalar joints."""
        mjm, mjd, m, d = test_data.fixture(
            xml=f"""
      <mujoco>
        <option timestep=".005" integrator="{integrator}" gravity="0 0 0"/>
        <worldbody>
          <body>
            <joint name="left" type="slide" axis="1 0 0" damping=".2"/>
            <geom size=".01" mass=".3"/>
            <body pos=".25 0 0">
              <joint name="right" type="slide" axis="0 1 0" damping=".12"/>
              <geom size=".01" mass=".5"/>
            </body>
          </body>
        </worldbody>
        <tendon>
          <fixed name="split">
            <joint joint="left" coef=".7"/>
            <joint joint="right" coef="-.3"/>
          </fixed>
        </tendon>
        <actuator>
          <general tendon="split" gear="1.4" gaintype="affine" gainprm="5 .8 .4" biastype="affine" biasprm="0 -3 -1"/>
        </actuator>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=0,
            njmax=0,
        )
        state = np.array([[0.13, -0.04, 0.2, 0.07, 0.43], [-0.25, 0.1, 0.06, -0.07, -0.2]], dtype=np.float32)[:nworld]
        fields = (d.qpos, d.qvel, d.ctrl)
        for a, values in zip(fields, np.split(state, [2, 4], axis=1), strict=True):
            a.assign(values.copy())
        states = [d] + [mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0) for _ in range(4)]
        out = states[-1]
        with wp.Tape() as tape:
            for src, dst in pairwise(states):
                mjw.step(m, src, dst)
            mjw.fwd_kinematics(m, out)
        tape.backward(grads={out.qvel: wp.ones_like(out.qvel)})
        actual = np.column_stack([a.grad.numpy() for a in fields])

        def evaluate(x):
            mujoco.mj_resetData(mjm, mjd)
            mjd.qpos[:], mjd.qvel[:], mjd.ctrl[:] = np.split(x, [2, 4])
            mujoco.mj_step(mjm, mjd, nstep=4)
            return mjd.qvel.sum()

        for w in range(nworld):
            x = state[w].astype(float)
            reference = [(evaluate(x + h) - evaluate(x - h)) / 2e-6 for h in np.eye(5) * 1e-6]
            np.testing.assert_allclose(actual[w], reference, rtol=1e-5, atol=1e-5)
        if nworld == 2:
            self.assertFalse(np.allclose(*actual))

    @parameterized.product(nworld=(1, 2), integrator=("Euler", "implicitfast"), early=(False, True))
    def test_muscle(self, nworld, integrator, early):
        """Muscle force and activation gradients include the implicit force-velocity derivative."""
        mjm, mjd, m, d = test_data.fixture(
            xml=f"""
      <mujoco>
        <option timestep=".004" integrator="{integrator}" gravity="0 0 0"/>
        <worldbody>
          <body><joint name="s" type="slide" damping=".1"/><geom size=".05" mass=".6"/></body>
        </worldbody>
        <actuator><muscle joint="s" force="3" lengthrange="-1 1"/></actuator>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=0,
            njmax=0,
        )
        mjm.actuator_actearly[:] = early
        m.actuator_actearly.fill_(early)
        values = np.array([[0.15, -0.2, 0.12, 0.4], [0.3, 0.11, 0.5, 0.2]], np.float32)[:nworld]
        inputs = (d.qpos, d.qvel, d.act, d.ctrl)
        for array, value in zip(inputs, values.T, strict=True):
            array.assign(value[:, None].copy())
        out = mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0)
        with wp.Tape() as tape:
            mjw.step(m, d, out)
        tape.backward(grads={out.qvel: wp.ones_like(out.qvel), out.act: wp.full_like(out.act, 0.3)})
        actual = np.column_stack([array.grad.numpy() for array in inputs])

        def objective(x):
            mujoco.mj_resetData(mjm, mjd)
            mjd.qpos[0], mjd.qvel[0], mjd.act[0], mjd.ctrl[0] = x
            mujoco.mj_step(mjm, mjd)
            return mjd.qvel[0] + 0.3 * mjd.act[0]

        for w, x in enumerate(values):
            reference = [(objective(x + h) - objective(x - h)) / 2e-6 for h in np.eye(4) * 1e-6]
            np.testing.assert_allclose(actual[w], reference, rtol=1e-5, atol=1e-6)
        if nworld == 2:
            self.assertFalse(np.allclose(*actual))

    @parameterized.parameters(1, 2)
    def test_joint_servos(self, nworld):
        """Two transmissions sharing a joint accumulate with their own gears and clamps."""
        _, _, m, d = test_data.fixture(
            xml="""
      <mujoco>
        <worldbody>
          <body>
            <joint name="slide" type="slide"/>
            <geom size=".1"/>
          </body>
        </worldbody>
        <actuator>
          <position joint="slide" kp="3" kv="2" gear="2" forcerange="-2 2"/>
          <motor joint="slide" gear="-1"/>
        </actuator>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=0,
            njmax=0,
        )
        d.ctrl.assign(np.array([[0.1, 0.4], [2.0, 0.3]], dtype=np.float32)[:nworld])
        d.ctrl.requires_grad = True
        d.qvel.fill_(0.1)
        mjw.forward(m, d)
        bc = io_bwd.create_context(m, d)
        for a in (bc.adj_efc_Ma, bc.adj_qpos, bc.adj_qvel):
            a.zero_()
        d.ctrl.grad.fill_(0.5)
        bc.lam.fill_(1.0)
        smooth_bwd._actuation_backward(m, d, d, d, d.qacc, bc)
        np.testing.assert_allclose(d.ctrl.grad.numpy(), [[6.5, -0.5], [0.5, -0.5]][:nworld])
        np.testing.assert_allclose(bc.adj_qpos.numpy(), [[-12], [0]][:nworld])
        np.testing.assert_allclose(bc.adj_qvel.numpy(), [[-8], [0]][:nworld])

    @parameterized.product(nworld=(1, 2), position_control=((0.1, 0.17), (0.44, 0.98), (-0.15, 0.2), (-0.14, 0.5)))
    def test_servo(self, nworld, position_control):
        """Check the free, control-limited, torque-limited and force-limited branches."""
        mjm, mjd, m, d = test_data.fixture(
            xml="""
      <mujoco>
        <option timestep=".006" gravity="0 0 0" integrator="implicitfast"/>
        <worldbody>
          <body>
            <joint name="slide" type="slide" damping=".2" stiffness=".1" actuatorfrcrange="-.9 .9"/>
            <geom size=".1" mass=".3"/>
          </body>
        </worldbody>
        <actuator>
          <position joint="slide" kp="2.5" kv=".3" gear="1.3" ctrlrange="-.6 .6" forcerange="-1.2 1.2"/>
        </actuator>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=0,
            njmax=0,
            batch_sizes={"dof_damping": nworld, "dof_dampingpoly": nworld, "jnt_stiffness": nworld},
        )
        q, u = position_control
        state = np.array([[q, 0.12, u, 0.2, 0.14], [q + 0.01, -0.13, u, 0.53, 0.38]], np.float32)[:nworld]
        poly = np.array([[[0.23, 0.16]], [[0.42, 0.21]]], np.float32)[:nworld]
        m.dof_dampingpoly.assign(poly)
        fields = d.qpos, d.qvel, d.ctrl, m.dof_damping, m.jnt_stiffness
        for i, a in enumerate(fields):
            a.assign(state[:, i : i + 1].copy())
        m.dof_damping.requires_grad = True
        m.jnt_stiffness.requires_grad = True
        states = [d] + [mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0) for _ in range(4)]
        out = states[-1]
        with wp.Tape() as tape:
            for src, dst in pairwise(states):
                mjw.step(m, src, dst)
        tape.backward(grads={out.qvel: wp.ones_like(out.qvel)})
        actual = np.column_stack([a.grad.numpy() for a in fields])

        def evaluate(x):
            mujoco.mj_resetData(mjm, mjd)
            mjd.qpos[0], mjd.qvel[0], mjd.ctrl[0], mjm.dof_damping[0], mjm.jnt_stiffness[0] = x
            mujoco.mj_step(mjm, mjd, nstep=4)
            return mjd.qvel[0]

        for w in range(nworld):
            x = state[w].astype(float)
            mjm.dof_dampingpoly[:] = poly[w]
            reference = [(evaluate(x + h) - evaluate(x - h)) / 2e-6 for h in np.eye(5) * 1e-6]
            np.testing.assert_allclose(actual[w], reference, rtol=1e-5, atol=1e-5)
        if nworld == 2:
            self.assertFalse(np.allclose(*actual))


if __name__ == "__main__":
    wp.init()
    absltest.main()
