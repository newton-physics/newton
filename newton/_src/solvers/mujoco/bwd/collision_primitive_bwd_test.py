# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: TID253 - loaded only with the optional MuJoCo backend.

"""Tests for primitive contact-geometry adjoints."""

import mujoco
import numpy as np
import warp as wp
from absl.testing import absltest, parameterized
from mujoco_warp import test_data
from mujoco_warp._src import collision_primitive_core, math
from mujoco_warp._src.types import GeomType, vec8i

from .. import diff
from . import collision_primitive_bwd, io_bwd, mjw


@wp.kernel(enable_backward=False)
def _box_box_boundary_witness(
    # In:
    positions_in: wp.array[wp.vec3],
    rotations_in: wp.array[wp.mat33],
    sizes_in: wp.array[wp.vec3],
    margin: float,
    # Out:
    count_out: wp.array[int],
    candidates_out: wp.array[vec8i],
    feature_out: wp.array[wp.vec3i],
    dist_out: wp.array[float],
    pos_out: wp.array[wp.vec3],
    normal_out: wp.array[wp.vec3],
):
    count, dist, pos, normal, candidates, feature = collision_primitive_core.box_box_witness(
        positions_in[0], rotations_in[0], sizes_in[0], positions_in[1], rotations_in[1], sizes_in[1], margin
    )
    count_out[0] = count
    candidates_out[0] = candidates
    feature_out[0] = feature
    for i in range(count):
        dist_out[i] = dist[i]
        pos_out[i] = pos[i]
        normal_out[i] = normal


@wp.kernel(enable_backward=True)
def _box_box_boundary_replay(
    # In:
    positions_in: wp.array[wp.vec3],
    rotations_in: wp.array[wp.mat33],
    sizes_in: wp.array[wp.vec3],
    candidates_in: wp.array[vec8i],
    feature_in: wp.array[wp.vec3i],
    # Out:
    dist_out: wp.array[float],
    pos_out: wp.array[wp.vec3],
    normal_out: wp.array[wp.vec3],
):
    i = wp.tid()
    dist, pos, normal = collision_primitive_bwd._box_box_from_witness(
        positions_in[0],
        rotations_in[0],
        sizes_in[0],
        positions_in[1],
        rotations_in[1],
        sizes_in[1],
        feature_in[0],
        candidates_in[0][i],
    )
    dist_out[i] = dist
    pos_out[i] = pos
    normal_out[i] = normal


@wp.kernel(enable_backward=False)
def _box_box_recover_witness(
    # In:
    positions_in: wp.array[wp.vec3],
    quaternions_in: wp.array[wp.quat],
    sizes_in: wp.array[wp.vec3],
    reference_pos: wp.vec3,
    reference_dist: float,
    margin: float,
    # Out:
    feature_out: wp.array[wp.vec4i],
    dist_out: wp.array[float],
    pos_out: wp.array[wp.vec3],
    normal_out: wp.array[wp.vec3],
):
    _, feature = collision_primitive_bwd._primitive_witness(
        positions_in[0],
        quaternions_in[0],
        positions_in[1],
        quaternions_in[1],
        sizes_in[0],
        sizes_in[1],
        GeomType.BOX,
        GeomType.BOX,
        reference_pos,
        reference_dist,
        wp.mat33(),
        margin,
    )
    dist, pos, normal = collision_primitive_bwd._box_box_from_witness(
        positions_in[0],
        math.quat_to_mat(quaternions_in[0]),
        sizes_in[0],
        positions_in[1],
        math.quat_to_mat(quaternions_in[1]),
        sizes_in[1],
        wp.vec3i(feature[0], feature[1], feature[2]),
        feature[3],
    )
    feature_out[0] = feature
    dist_out[0] = dist
    pos_out[0] = pos
    normal_out[0] = normal


@wp.kernel(enable_backward=True)
def _capsule_box_miss_replay(
    # In:
    capsule_pos_in: wp.array[wp.vec3],
    # Out:
    dist_out: wp.array[float],
    pos_out: wp.array[wp.vec3],
    normal_out: wp.array[wp.vec3],
):
    slot = wp.tid()
    dist, pos, normal = collision_primitive_bwd._capsule_box_from_witness(
        capsule_pos_in[0],
        wp.vec3(0.0, 0.0, 1.0),
        0.125,
        0.5,
        wp.vec3(),
        wp.identity(n=3, dtype=float),
        wp.vec3(1.0),
        slot,
        wp.vec3i(-4, 0, 0),
    )
    dist_out[slot] = dist
    pos_out[slot] = pos
    normal_out[slot] = normal


class CollisionAdjointTest(parameterized.TestCase):
    """Contact distance, position and frame gradients match native geometry."""

    def setUp(self):
        super().setUp()
        saved_rules = diff.RULES.copy()
        self.addCleanup(lambda: (diff.RULES.clear(), diff.RULES.update(saved_rules)))

    @parameterized.named_parameters(
        ("reference_corners", 1.0, False, [96, 160, 144, 80]),
        ("incident_corners", 2.0, False, [41, 34, 22, 24]),
        ("parallel_boundary", 0.1, True, [19, 22]),
    )
    def test_box_box_boundary_witness(self, half_y, parallel, expected_candidates):
        """Boundary witnesses reproduce primal contacts and their fixed-feature derivatives."""
        if parallel:
            positions = [[0.0, 0.0, 0.0], [0.2, 0.0, 0.205]]
            rotations = [np.eye(3), np.eye(3)]
            sizes = [[0.1, half_y, 0.1], [0.1, 0.1, 0.1]]
            margin = 0.01
        else:
            positions = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.19]]
            rotations = [np.eye(3), np.array([[0.6, -0.8, 0.0], [0.8, 0.6, 0.0], [0.0, 0.0, 1.0]])]
            sizes = [[0.25, half_y, 0.1], [1.25, 1.25, 0.1]]
            margin = 0.0
        inputs = [
            wp.array(positions, dtype=wp.vec3),
            wp.array(rotations, dtype=wp.mat33),
            wp.array(sizes, dtype=wp.vec3),
        ]
        count = wp.full(1, -1, dtype=int)
        candidates = wp.full(1, -1, dtype=vec8i)
        feature = wp.full(1, -1, dtype=wp.vec3i)
        forward = [wp.full(8, wp.inf, dtype=dtype) for dtype in (float, wp.vec3, wp.vec3)]
        wp.launch(
            _box_box_boundary_witness,
            dim=1,
            inputs=[*inputs, margin],
            outputs=[count, candidates, feature, *forward],
        )
        n = int(count.numpy()[0])
        self.assertEqual(n, len(expected_candidates))
        np.testing.assert_array_equal(candidates.numpy()[0][:n], expected_candidates)
        np.testing.assert_array_equal(feature.numpy()[0], [2, 1, 4])
        replay = [wp.full(n, wp.inf, dtype=dtype) for dtype in (float, wp.vec3, wp.vec3)]
        wp.launch(_box_box_boundary_replay, dim=n, inputs=[*inputs, candidates, feature], outputs=replay)
        for actual, expected in zip(replay, forward, strict=True):
            np.testing.assert_allclose(actual.numpy(), expected.numpy()[:n], rtol=1e-5, atol=1e-5)

        seeds = [
            np.linspace(0.2, 0.7, n, dtype=np.float32),
            np.linspace(-0.4, 0.6, 3 * n, dtype=np.float32).reshape(n, 3),
            np.linspace(0.3, -0.2, 3 * n, dtype=np.float32).reshape(n, 3),
        ]
        gradients = [wp.zeros_like(array) for array in inputs]
        wp.launch(
            _box_box_boundary_replay,
            dim=n,
            inputs=[*inputs, candidates, feature],
            outputs=replay,
            adjoint=True,
            adj_inputs=[*gradients, None, None],
            adj_outputs=[wp.array(seed, dtype=out.dtype) for out, seed in zip(replay, seeds, strict=True)],
        )
        # Feature selection is nonsmooth at exact ties; differentiate the selected witness.
        step = 1e-3
        for array, gradient in zip(inputs, gradients, strict=True):
            actual = gradient.numpy().copy()
            base = array.numpy().copy()
            expected = np.empty_like(base)
            for index in np.ndindex(base.shape):
                values = []
                for sign in (-1, 1):
                    perturbed = base.copy()
                    perturbed[index] += sign * step
                    array.assign(perturbed)
                    wp.launch(_box_box_boundary_replay, dim=n, inputs=[*inputs, candidates, feature], outputs=replay)
                    values.append(
                        sum(np.sum(out.numpy().astype(float) * seed) for out, seed in zip(replay, seeds, strict=True))
                    )
                expected[index] = (values[1] - values[0]) / (2 * step)
            array.assign(base)
            self.assertTrue(np.isfinite(actual).all())
            np.testing.assert_allclose(actual, expected, rtol=2e-3, atol=2e-4)

    @parameterized.parameters(False, True)
    def test_box_box_witness_recovery(self, separated):
        """A rounded margin retains a witness; a real miss replays zero outputs."""
        positions = wp.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0 if separated else 0.205]], dtype=wp.vec3)
        sizes = wp.full(2, 0.1, dtype=wp.vec3)
        rotations = wp.array([np.eye(3), np.eye(3)], dtype=wp.mat33)
        quaternions = wp.array([[1.0, 0.0, 0.0, 0.0]] * 2, dtype=wp.quat)
        count = wp.full(1, -1, dtype=int)
        candidates = wp.full(1, -1, dtype=vec8i)
        feature = wp.full(1, -1, dtype=wp.vec3i)
        forward = [wp.full(8, wp.inf, dtype=dtype) for dtype in (float, wp.vec3, wp.vec3)]
        wp.launch(
            _box_box_boundary_witness,
            dim=1,
            inputs=[positions, rotations, sizes, 1.0],
            outputs=[count, candidates, feature, *forward],
        )
        self.assertEqual(count.numpy()[0], 4)
        reference_pos = wp.vec3(forward[1].numpy()[0])
        # One ULP models the margin discrepancy from recomputing a rotation in float32.
        margin = 0.0 if separated else float(np.nextafter(forward[0].numpy()[0], np.float32(-np.inf)))
        recovered_feature = wp.full(1, -2, dtype=wp.vec4i)
        replay = [wp.full(1, wp.inf, dtype=dtype) for dtype in (float, wp.vec3, wp.vec3)]
        wp.launch(
            _box_box_recover_witness,
            dim=1,
            inputs=[positions, quaternions, sizes, reference_pos, margin, margin],
            outputs=[recovered_feature, *replay],
        )
        if separated:
            self.assertEqual(recovered_feature.numpy()[0, 0], -1)
            for output in replay:
                np.testing.assert_array_equal(output.numpy(), 0.0)
            candidates.fill_(-1)
            feature.assign([[-1, 0, 0]])
            inputs = [positions, rotations, sizes]
            gradients = [wp.zeros_like(array) for array in inputs]
            wp.launch(
                _box_box_boundary_replay,
                dim=1,
                inputs=[*inputs, candidates, feature],
                outputs=replay,
                adjoint=True,
                adj_inputs=[*gradients, None, None],
                adj_outputs=[wp.ones_like(output) for output in replay],
            )
            for gradient in gradients:
                np.testing.assert_array_equal(gradient.numpy(), 0.0)
        else:
            np.testing.assert_array_equal(recovered_feature.numpy()[0], [2, 1, 4, candidates.numpy()[0, 0]])
            for actual, expected in zip(replay, forward, strict=True):
                np.testing.assert_allclose(actual.numpy()[0], expected.numpy()[0], rtol=1e-5, atol=1e-5)

    def test_capsule_box_missing_witness(self):
        """The capsule-box miss sentinel has zero outputs and no pose derivative."""
        position = wp.array([[2.0, 0.0, 0.0]], dtype=wp.vec3)
        outputs = [wp.full(2, wp.inf, dtype=dtype) for dtype in (float, wp.vec3, wp.vec3)]
        wp.launch(_capsule_box_miss_replay, dim=2, inputs=[position], outputs=outputs)
        for output in outputs:
            np.testing.assert_array_equal(output.numpy(), 0.0)
        gradient = wp.zeros_like(position)
        wp.launch(
            _capsule_box_miss_replay,
            dim=2,
            inputs=[position],
            outputs=outputs,
            adjoint=True,
            adj_inputs=[gradient],
            adj_outputs=[wp.ones_like(output) for output in outputs],
        )
        np.testing.assert_array_equal(gradient.numpy(), 0.0)

    @parameterized.product(
        nworld=(1, 2),
        case=(
            ("plane_sphere", "plane", "sphere", "0 0 0", ".1 -.07 .38", "11 7 5", "13 17 7", "1 1 .1", ".5 .5 .5"),
            ("plane_capsule", "plane", "capsule", "0 0 0", ".1 -.1 .13", "0 0 0", "80 12 23", "1 1 .1", ".3 .6 .3"),
            (
                "plane_ellipsoid",
                "plane",
                "ellipsoid",
                "0 0 0",
                ".12 -.08 .5",
                "8 12 3",
                "20 -13 9",
                "1 1 .1",
                ".7 .4 .6",
            ),
            ("plane_cylinder", "plane", "cylinder", "0 0 0", ".1 -.1 .15", "9 -6 7", "30 10 17", "1 1 .1", ".3 .5 .3"),
            ("plane_box", "plane", "box", "0 0 0", ".1 .08 .3", "12 -4 7", "9 -5 15", "1 1 .1", ".6 .4 .5"),
            (
                "sphere_sphere",
                "sphere",
                "sphere",
                "-.3 .1 -.1",
                ".25 .25 .32",
                "0 0 0",
                "0 0 0",
                ".6 .6 .6",
                ".4 .4 .4",
            ),
            (
                "sphere_capsule",
                "sphere",
                "capsule",
                ".33 .12 .1",
                "0 0 0",
                "0 0 0",
                "15 -10 7",
                ".25 .25 .25",
                ".18 .7 .18",
            ),
            ("sphere_cylinder", "sphere", "cylinder", ".55 .12 .8", "0 0 0", "0 0 0", "0 0 0", ".2 .2 .2", ".5 .7 .5"),
            ("sphere_box", "sphere", "box", ".56 .46 .67", "0 0 0", "0 0 0", "0 0 0", ".2 .2 .2", ".5 .4 .6"),
            ("capsule_capsule", "capsule", "capsule", "0 0 0", "0 .18 .1", "0 0 0", "0 90 0", ".1 .7 .1", ".1 .5 .1"),
            ("capsule_box", "capsule", "box", ".4 .2 .8", "0 0 0", "0 -40 0", "0 0 0", ".5 .8 .5", ".5 .4 .9"),
            ("box_box_face", "box", "box", "0 0 0", "-.28 .4 1.15", "0 0 0", "2 3 9", ".6 .6 .5", ".6 .4 .7"),
            ("box_box_edge", "box", "box", "0 0 0", "0 0 1.6", "0 45 0", "44 0 90", ".5 .5 .5", ".6 .4 .7"),
        ),
    )
    def test_contact_geometry(self, nworld, case):
        """Compare the contact pose gradient to native finite differences."""
        name, first, second, pos0, pos1, euler0, euler1, size0, size1 = case
        first_geom = f'<geom type="{first}" size="{size0}"/>'
        if first == "plane":
            first_geom = f'<geom type="plane" pos="{pos0}" euler="{euler0}" size="{size0}"/>'
        else:
            first_geom = f'<body pos="{pos0}" euler="{euler0}"><freejoint/>{first_geom}</body>'
        mjm, _, m, d = test_data.fixture(
            xml=f"""
      <mujoco>
        <option solver="Newton" iterations="100" tolerance="1e-12"><flag nativeccd="disable"/></option>
        <default>
          <geom condim="1"/>
        </default>
        <worldbody>
          {first_geom}
          <body pos="{pos1}" euler="{euler1}">
            <freejoint/>
            <geom type="{second}" size="{size1}" mass="1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=8,
            njmax=8,
            batch_sizes={"geom_size": nworld},
        )
        qpos = d.qpos.numpy()
        if nworld == 2:
            position = qpos[1].astype(float)
            mujoco.mj_integratePos(mjm, position, np.linspace(-0.3, 0.4, m.nv), 0.001)
            qpos[1] = position
        d.qpos.assign(qpos)
        d.contact.pos.fill_(wp.vec3(wp.inf))
        d.contact.frame.fill_(wp.mat33(wp.inf))
        d.contact.dist.fill_(wp.inf)
        mjw.forward(m, d)
        bc = io_bwd.create_context(m, d)
        count = int(d.nacon.numpy()[0])
        self.assertGreaterEqual(count, nworld)
        position_seed = np.array([0.3, -0.2, 0.1], np.float32)
        frame_seed = np.linspace(-0.2, 0.3, 9, dtype=np.float32).reshape(3, 3)
        positions = np.zeros((*d.contact.pos.shape, 3), np.float32)
        frames = np.zeros((*d.contact.frame.shape, 3, 3), np.float32)
        distances = np.zeros(d.efc.pos.shape, np.float32)
        worlds = d.contact.worldid.numpy()[:count]
        addresses = d.contact.efc_address.numpy()[:count, 0]
        for cid, world in enumerate(worlds):
            self.assertGreaterEqual(addresses[cid], 0)
            scale = (world + 1) * (1 + 0.1 * cid)
            positions[cid] = scale * position_seed
            frames[cid] = scale * frame_seed
            distances[world, addresses[cid]] = 0.7 * scale
        bc.res_qpos.fill_(0.25)
        # Pose residuals must not write an unregistered model-parameter gradient.
        m.geom_size.requires_grad = True
        m.geom_size.grad.fill_(wp.vec3(0.25))
        bc.adj_cdof.zero_()
        bc.adj_subtree_com.zero_()
        bc.ceff.fill_(wp.inf)
        bc.kinematic_res_dof.fill_(wp.inf)
        bc.adj_contact_pos = wp.array(positions, dtype=wp.vec3)
        bc.adj_contact_frame = wp.array(frames, dtype=wp.mat33)
        bc.adj_efc_pos = wp.array(distances)
        collision_primitive_bwd.contact_qpos_vjp(m, d, bc)
        actual = bc.res_qpos.numpy() - 0.25
        for world in range(nworld):
            native = mujoco.MjData(mjm)
            native.qpos[:] = qpos[world]
            mujoco.mj_forward(mjm, native)
            ids = np.flatnonzero(worlds == world)
            points = d.contact.pos.numpy()[ids]

            def contacts(native=native, points=points, ids=ids):
                self.assertEqual(native.ncon, len(ids), msg=name)
                order = np.argmin(np.linalg.norm(points[:, None] - native.contact.pos[None], axis=-1), axis=1)
                self.assertLen(set(order), len(ids))
                return [native.contact[index] for index in order]

            for cid, contact in zip(ids, contacts(), strict=True):
                np.testing.assert_allclose(d.contact.pos.numpy()[cid], contact.pos, rtol=1e-5, atol=1e-5, err_msg=name)
                np.testing.assert_allclose(
                    d.contact.dist.numpy()[cid], contact.dist, rtol=1e-5, atol=1e-5, err_msg=name
                )
                np.testing.assert_allclose(
                    d.contact.frame.numpy()[cid], contact.frame.reshape(3, 3), rtol=1e-5, atol=1e-5, err_msg=name
                )
            for direction in np.eye(mjm.nv):
                values, positions_fd = [], []
                for sign in (-1, 1):
                    position = qpos[world].astype(float)
                    mujoco.mj_integratePos(mjm, position, direction, sign * 1e-6)
                    positions_fd.append(position)
                    native.qpos[:] = position
                    mujoco.mj_forward(mjm, native)
                    values.append(
                        sum(
                            float(distances[world, addresses[cid]]) * contact.dist
                            + positions[cid] @ contact.pos
                            + np.sum(frames[cid] * contact.frame.reshape(3, 3))
                            for cid, contact in zip(ids, contacts(), strict=True)
                        )
                    )
                tangent = (positions_fd[1] - positions_fd[0]) / 2e-6
                np.testing.assert_allclose(
                    actual[world] @ tangent, (values[1] - values[0]) / 2e-6, rtol=2e-4, atol=2e-5, err_msg=name
                )
        if nworld == 2:
            self.assertFalse(np.allclose(*actual))
        np.testing.assert_array_equal(m.geom_size.grad.numpy(), 0.25)
        out = mjw.make_data(mjm, nworld=nworld, nconmax=8, njmax=8)
        with self.assertRaisesRegex(NotImplementedError, "geom_size"), wp.Tape():
            mjw.step(m, d, out)
        np.testing.assert_array_equal(m.geom_size.grad.numpy(), 0.25)

    @parameterized.parameters("unsupported_pair", "nativeccd")
    def test_collision_support(self, case):
        """Reject unsupported contact pairs before recording."""
        first = (
            '<geom type="capsule" size=".1 .2"/>'
            if case == "unsupported_pair"
            else '<geom type="box" size=".1 .2 .3"/>'
        )
        second = (
            '<geom type="mesh" mesh="tetrahedron"/>'
            if case == "unsupported_pair"
            else '<geom type="box" size=".1 .2 .3"/>'
        )
        mjm, _, m, d = test_data.fixture(
            xml=f"""
      <mujoco>
        <asset><mesh name="tetrahedron" vertex="0 0 0 .2 0 0 0 .2 0 0 0 .2"/></asset>
        <worldbody>{first}<body pos="0 0 .3"><freejoint/>{second}</body></worldbody>
      </mujoco>
      """,
            nconmax=8,
            njmax=32,
        )
        out = mjw.make_data(mjm, nconmax=8, njmax=32)
        message = "capsule-mesh" if case == "unsupported_pair" else "nativeccd disabled"
        with self.assertRaisesRegex(NotImplementedError, message), wp.Tape():
            mjw.step(m, d, out)


if __name__ == "__main__":
    wp.init()
    absltest.main()
