# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Tests for the QACC_SMOOTH observable of SolverMuJoCo."""

import unittest

import numpy as np
import warp as wp

import newton
from newton.solvers import SolverMuJoCo
from newton.tests.unittest_utils import MUJOCO_MODULES, requires

_WORLD_COUNT = 2
_DT = 0.005


def _build_model(*, ground: bool = True, hinge_q: float = 0.29, loop: bool = False) -> newton.Model:
    """Build worlds with a limited hinge, a ball joint, and a free box with an offset center of mass.

    By default the hinge starts next to its upper limit and moves toward it,
    and the box rests on the ground, so contacts and the joint limit are active
    from the first step. With ``loop``, a revolute loop joint connects the
    ball joint's child to the world.
    """
    world = newton.ModelBuilder()
    link0 = world.add_link(mass=1.0, com=wp.vec3(0.0, 0.0, -0.2), inertia=wp.diag(wp.vec3(0.01, 0.02, 0.01)))
    world.add_shape_box(link0, hx=0.05, hy=0.05, hz=0.2)
    hinge = world.add_joint_revolute(
        -1,
        link0,
        axis=newton.Axis.Y,
        parent_xform=wp.transform((0.0, 0.0, 1.5), wp.quat_identity()),
        limit_lower=-0.3,
        limit_upper=0.3,
    )
    link1 = world.add_link(mass=0.5, inertia=wp.diag(wp.vec3(0.01, 0.02, 0.03)))
    world.add_shape_sphere(link1, radius=0.1)
    ball = world.add_joint_ball(
        link0,
        link1,
        parent_xform=wp.transform((0.0, 0.0, -0.4), wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 0.4)),
        child_xform=wp.transform((0.0, 0.0, 0.2), wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), 0.3)),
    )
    world.add_articulation([hinge, ball])
    if loop:
        # Close the chain to the world near the ball body's initial position.
        world.add_joint_revolute(-1, link1, parent_xform=wp.transform((0.0, 0.0, 0.9), wp.quat_identity()))
    box = world.add_body(xform=wp.transform((0.6, 0.0, 0.1), wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 0.3)))
    world.add_shape_box(box, hx=0.1, hy=0.15, hz=0.1)
    world.body_com[box] = wp.vec3(0.03, -0.02, 0.01)
    world.joint_q[0] = hinge_q

    builder = newton.ModelBuilder()
    if ground:
        builder.add_ground_plane()
    for _ in range(_WORLD_COUNT):
        builder.add_world(world)
    model = builder.finalize(device="cuda:0")
    qd = np.random.default_rng(0).normal(size=model.joint_dof_count).astype(np.float32)
    qd[model.joint_qd_start.numpy()[:-1][model.joint_type.numpy() == newton.JointType.REVOLUTE]] = 2.0
    model.joint_qd.assign(qd)
    return model


def _dof_ranges(model: newton.Model, joint_type: newton.JointType) -> list[np.ndarray]:
    """Return the Newton DOF indices of each joint of ``joint_type``."""
    start = model.joint_qd_start.numpy()
    return [np.arange(start[j], start[j + 1]) for j in np.flatnonzero(model.joint_type.numpy() == joint_type)]


@unittest.skipUnless(wp.is_cuda_available(), "Requires CUDA")
@requires(*MUJOCO_MODULES)
class TestMuJoCoQaccSmooth(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = _build_model()

    def test_qacc_smooth_observable(self):
        """Report MuJoCo's qacc_smooth as the time derivative of Newton's joint_qd."""
        model = self.model
        solver = SolverMuJoCo(model, integrator="euler", run_qacc_smooth=True)
        observables = solver.observables({SolverMuJoCo.ObservableKind.QACC_SMOOTH})
        state_in, state_out = model.state(), model.state()
        solver.step(state_in, state_out, model.control(), None, _DT, observables=observables)
        qacc_smooth = observables.qacc_smooth.numpy()

        # Hinge DOFs carry MuJoCo's values unchanged.
        mjc_to_newton = solver.mjc_dof_to_newton_dof.numpy()
        mjw_qacc_smooth = solver.mjw_data.qacc_smooth.numpy()
        for dofs in _dof_ranges(model, newton.JointType.REVOLUTE):
            world, column = np.argwhere(mjc_to_newton == dofs[0])[0]
            self.assertEqual(qacc_smooth[dofs[0]], mjw_qacc_smooth[world, column])

        # Without constraints, Euler integrates qacc_smooth, so a finite difference
        # of joint_qd checks the free and ball conventions too. The box's linear
        # acceleration is that of its center of mass, which is gravity.
        free_model = _build_model(ground=False, hinge_q=0.0)
        solver = SolverMuJoCo(free_model, integrator="euler", disable_contacts=True, run_qacc_smooth=True)
        observables = solver.observables({SolverMuJoCo.ObservableKind.QACC_SMOOTH})
        state_in, state_out = free_model.state(), free_model.state()
        dt = 1.0e-3
        solver.step(state_in, state_out, free_model.control(), None, dt, observables=observables)
        qacc_smooth = observables.qacc_smooth.numpy()
        finite_difference = (state_out.joint_qd.numpy() - state_in.joint_qd.numpy()) / dt
        np.testing.assert_allclose(qacc_smooth, finite_difference, atol=2.0e-2)
        for dofs in _dof_ranges(free_model, newton.JointType.FREE):
            np.testing.assert_allclose(qacc_smooth[dofs[:3]], [0.0, 0.0, -9.81], atol=1.0e-4)
        self.assertGreater(
            np.abs(qacc_smooth[np.concatenate(_dof_ranges(free_model, newton.JointType.BALL))]).max(), 1.0
        )

        # Kinematic bodies report zero, although MuJoCo's free-joint qacc_smooth is free fall.
        free_dofs = np.concatenate(_dof_ranges(free_model, newton.JointType.FREE))
        flags = free_model.body_flags.numpy()
        flags[free_model.joint_child.numpy()[free_model.joint_type.numpy() == newton.JointType.FREE]] |= int(
            newton.BodyFlags.KINEMATIC
        )
        free_model.body_flags.assign(flags)
        solver.notify_model_changed(newton.ModelFlags.BODY_PROPERTIES)
        solver.step(free_model.state(), free_model.state(), free_model.control(), None, dt, observables=observables)
        np.testing.assert_array_equal(observables.qacc_smooth.numpy()[free_dofs], 0.0)

        # In-place stepping reads the same input frames, and loop-joint DOFs report zero.
        loop_model = _build_model(loop=True)
        results = []
        for in_place in (False, True):
            solver = SolverMuJoCo(loop_model, integrator="euler", run_qacc_smooth=True)
            observables = solver.observables({SolverMuJoCo.ObservableKind.QACC_SMOOTH})
            observables.qacc_smooth.fill_(float("nan"))
            state_in = loop_model.state()
            state_out = state_in if in_place else loop_model.state()
            solver.step(state_in, state_out, loop_model.control(), None, _DT, observables=observables)
            results.append(observables.qacc_smooth.numpy())
        np.testing.assert_array_equal(results[1], results[0])
        articulation = loop_model.joint_articulation.numpy()
        start = loop_model.joint_qd_start.numpy()
        loop_dofs = [d for j in np.flatnonzero(articulation < 0) for d in range(start[j], start[j + 1])]
        self.assertEqual(len(loop_dofs), _WORLD_COUNT)
        np.testing.assert_array_equal(results[0][loop_dofs], 0.0)
        self.assertTrue(np.isfinite(results[0]).all())

    def test_qacc_smooth_with_speculative_contacts(self):
        """Report qacc_smooth on the staged speculative-contacts path, which runs step1 and step2."""
        model = self.model
        kinds = {SolverMuJoCo.ObservableKind.QACC_SMOOTH}
        native = SolverMuJoCo(model, integrator="implicitfast", run_qacc_smooth=True)
        speculative = SolverMuJoCo(
            model,
            integrator="implicitfast",
            use_mujoco_contacts=False,
            use_speculative_contacts=True,
            run_qacc_smooth=True,
        )
        native_obs, speculative_obs = native.observables(kinds), speculative.observables(kinds)
        pipeline = newton.CollisionPipeline(model, speculative_contact_gap_max=0.1)
        contacts = pipeline.contacts()
        state_in = model.state()
        pipeline.collide(state_in, contacts, dt=_DT)
        native.step(state_in, model.state(), model.control(), None, _DT, observables=native_obs)
        speculative.step(state_in, model.state(), model.control(), contacts, _DT, observables=speculative_obs)
        # qacc_smooth excludes constraints, so it does not depend on the contact path.
        np.testing.assert_allclose(speculative_obs.qacc_smooth.numpy(), native_obs.qacc_smooth.numpy(), atol=1e-4)
        self.assertGreater(np.abs(native_obs.qacc_smooth.numpy()).max(), 1.0)

    def test_unsupported_configurations(self):
        """Leave QACC_SMOOTH out where MuJoCo does not compute it at the input state."""
        builder = newton.ModelBuilder()
        body = builder.add_body()
        builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
        model = builder.finalize(device="cuda:0")
        kind = SolverMuJoCo.ObservableKind.QACC_SMOOTH
        self.assertIn(kind, SolverMuJoCo(model, run_qacc_smooth=True).supported_observables)
        for kwargs in (
            {},
            {"run_qacc_smooth": False},
            {"run_qacc_smooth": True, "integrator": "rk4"},
            {"run_qacc_smooth": True, "enable_sleeping": True},
            {"run_qacc_smooth": True, "use_mujoco_cpu": True},
        ):
            with self.subTest(**kwargs):
                solver = SolverMuJoCo(model, **kwargs)
                self.assertNotIn(kind, solver.supported_observables)
                with self.assertRaisesRegex(ValueError, "does not support solver observable"):
                    solver.observables({kind})

        with self.assertWarns(newton.NewtonDeprecationWarning):
            solver = SolverMuJoCo(model, update_data_interval=2, run_qacc_smooth=True)
        observables = solver.observables({kind})
        with self.assertRaisesRegex(ValueError, "update_data_interval"):
            solver.step(model.state(), model.state(), model.control(), None, _DT, observables=observables)


if __name__ == "__main__":
    unittest.main(verbosity=2)
