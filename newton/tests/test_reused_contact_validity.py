# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Reused Newton contacts are validated against the current finite shape geometry."""

import unittest

import numpy as np
import warp as wp

import newton
from newton.solvers import SolverMuJoCo
from newton.tests.unittest_utils import MUJOCO_MODULES, add_function_test, get_test_devices, requires


def _build_box_on_support(device, penetration: float = 0.02):
    """A dynamic box resting in a finite support box with gravity disabled."""
    builder = newton.ModelBuilder(gravity=wp.vec3(0.0))
    cfg = newton.ModelBuilder.ShapeConfig(mu=0.0)
    builder.add_shape_box(
        -1,
        xform=wp.transform((0.0, 0.0, 0.0), wp.quat_identity()),
        hx=0.25,
        hy=0.25,
        hz=0.1,
        cfg=cfg,
    )
    box = builder.add_body(xform=wp.transform((0.0, 0.0, 0.12 - penetration), wp.quat_identity()))
    builder.add_shape_box(box, hx=0.02, hy=0.02, hz=0.02, cfg=cfg)
    return builder.finalize(device=device), box


def _check_reused_contact_validity_after_tangential_separation(test, device):
    """Reused rows stop supporting a box once it has slid beyond the finite support."""
    model, _box = _build_box_on_support(device)
    state = model.state()
    state_next = model.state()
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)

    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    solver = SolverMuJoCo(model, use_mujoco_contacts=False, integrator="implicitfast", nconmax=32, njmax=64)
    control = model.control()
    observables = solver.observables({SolverMuJoCo.ObservableKind.CONTACT_F}, contacts=contacts)

    # Generate contacts while the box is fully supported, then reuse them below.
    pipeline.collide(state, contacts)
    count = int(contacts.rigid_contact_count.numpy()[0])
    test.assertGreater(count, 0)

    def contact_force_at(y: float) -> float:
        q = state.joint_q.numpy()
        q[1] = y
        state.joint_q.assign(q)
        state.joint_qd.zero_()
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)
        solver.step(state, state_next, control, contacts, 0.01, observables=observables)
        force = observables.contact_f.numpy()[:count]
        return float(np.max(np.abs(force))) if force.size else 0.0

    # Sliding within the support keeps a valid contact.
    test.assertGreater(contact_force_at(0.1), 1.0e-3)

    # The box clears the support edge; the stale rows must no longer apply force.
    test.assertLess(contact_force_at(0.3), 1.0e-7)


def _check_reused_contact_full_path_after_tangential_separation(test, device):
    """The first conversion after moving beyond the support also rejects the stale rows."""
    model, _box = _build_box_on_support(device)
    state = model.state()
    state_next = model.state()
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)

    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    solver = SolverMuJoCo(model, use_mujoco_contacts=False, integrator="implicitfast", nconmax=32, njmax=64)
    observes = solver.observables({SolverMuJoCo.ObservableKind.CONTACT_F}, contacts=contacts)

    pipeline.collide(state, contacts)
    count = int(contacts.rigid_contact_count.numpy()[0])
    test.assertGreater(count, 0)

    q = state.joint_q.numpy()
    q[1] = 0.3
    state.joint_q.assign(q)
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    # This is the first solver step for the new contact set, so it converts every row.
    solver.step(state, state_next, model.control(), contacts, 0.01, observables=observes)
    test.assertLess(float(np.max(np.abs(observes.contact_f.numpy()[:count]))), 1.0e-7)


def _check_speculative_normal_contact_is_retained(test, device):
    """A separated contact whose stored normal still points at the closest features survives."""
    model, _box = _build_box_on_support(device)
    state = model.state()
    state_next = model.state()
    q = state.joint_q.numpy()
    q[2] += 0.01
    qd = state.joint_qd.numpy()
    qd[2] = -2.0
    state.joint_q.assign(q)
    state.joint_qd.assign(qd)
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)

    pipeline = newton.CollisionPipeline(model, speculative_contact_gap_max=0.05)
    contacts = pipeline.contacts()
    pipeline.collide(state, contacts, dt=0.01)
    count = int(contacts.rigid_contact_count.numpy()[0])
    test.assertGreater(count, 0)

    solver = SolverMuJoCo(
        model,
        use_mujoco_contacts=False,
        use_speculative_contacts=True,
        integrator="implicitfast",
        nconmax=32,
        njmax=64,
    )
    observables = solver.observables({SolverMuJoCo.ObservableKind.CONTACT_F}, contacts=contacts)
    solver.step(state, state_next, model.control(), contacts, 0.01, observables=observables)
    force = observables.contact_f.numpy()[:count]
    test.assertGreater(float(np.max(np.abs(force))), 1.0e-3)


devices = get_test_devices()


@requires(*MUJOCO_MODULES)
class TestReusedContactValidity(unittest.TestCase):
    pass


add_function_test(
    TestReusedContactValidity,
    "test_reused_contact_validity_after_tangential_separation",
    _check_reused_contact_validity_after_tangential_separation,
    devices=devices,
)
add_function_test(
    TestReusedContactValidity,
    "test_reused_contact_full_path_after_tangential_separation",
    _check_reused_contact_full_path_after_tangential_separation,
    devices=devices,
)
add_function_test(
    TestReusedContactValidity,
    "test_speculative_normal_contact_is_retained",
    _check_speculative_normal_contact_is_retained,
    devices=devices,
)


if __name__ == "__main__":
    unittest.main()
