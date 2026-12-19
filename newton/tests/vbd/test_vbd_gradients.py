# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check gradient recording at the SolverVBD step boundary."""

import unittest

import numpy as np
import warp as wp

import newton
from newton.tests.unittest_utils import add_function_test, get_test_devices


def test_vbd_gradient_guard(test, device):
    """Reject a recorded step before changing the loaded tetrahedron or consuming solver history."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    for point, mass in zip(np.vstack((np.zeros(3), np.eye(3))), (0.0, 0.0, 0.0, 1.0), strict=True):
        builder.add_particle(pos=tuple(point), vel=wp.vec3(0.0), mass=mass)
    builder.add_tetrahedron(0, 1, 2, 3, k_mu=1200.0, k_lambda=1800.0, k_damp=0.0)
    builder.color()
    model = builder.finalize(device=device, requires_grad=True)
    solver = newton.solvers.SolverVBD(model, iterations=1)
    state_in, state_out = model.state(), model.state()
    state_in.particle_f.assign(np.array([[0.0, 0.0, 0.0]] * 3 + [[0.0, 0.0, 120.0]], dtype=np.float32))
    solver.set_rigid_history_update(False)
    arrays = (state_in.particle_q, state_out.particle_q, state_out.particle_qd, solver.particle_q_prev, solver.inertia)
    before = [array.numpy().copy() for array in arrays]

    with wp.Tape() as tape, test.assertRaisesRegex(NotImplementedError, "SolverVBD.*gradient"):
        solver.step(state_in, state_out, None, None, 0.05)

    test.assertFalse(tape.launches)
    test.assertFalse(solver._update_rigid_history)
    for array, expected in zip(arrays, before, strict=True):
        np.testing.assert_array_equal(array.numpy(), expected)

    # The axial stiffness is (2 mu + lambda) / 6 and the inertial term is m / dt**2.
    solver.step(state_in, state_out, None, None, 0.05)
    test.assertAlmostEqual(state_out.particle_q.numpy()[3, 2], 1.0 + 120.0 / (700.0 + 400.0), delta=2.0e-7)
    test.assertTrue(solver._update_rigid_history)


def test_vbd_gradient_guard_fields(test, device):
    """Detect individually enabled gradients in a mixed scene with a gradient-free model."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -10.0))
    builder.add_shape_sphere(builder.add_body(), radius=0.1)
    builder.add_particle(pos=(0.0, 0.0, 1.0), vel=wp.vec3(0.0), mass=1.0)
    builder.color()
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverVBD(model, iterations=1)
    state_in, state_out = model.state(), model.state()
    control = model.control()
    original = newton.Contacts(0, 1, device=device)
    contacts = newton.Contacts(0, 1, device=device)
    observables = solver.observables({solver.ObservableKind.CONTACT_F}, contacts=original)

    for name, array in (
        ("particle force", state_in.particle_f),
        ("body pose", state_in.body_q),
        ("output velocity", state_out.particle_qd),
        ("control", control.joint_f),
        ("default control", model.joint_f),
        ("contact normal", contacts.soft_contact_normal),
        ("observable", observables.contact_f),
    ):
        array.requires_grad = True
        with test.subTest(field=name), wp.Tape(), test.assertRaisesRegex(NotImplementedError, "SolverVBD.*gradient"):
            solver.step(
                state_in,
                state_out,
                None if array is model.joint_f else control,
                contacts,
                0.01,
                observables=observables,
            )
        array.requires_grad = False
    test.assertIs(observables.contacts, original)

    with wp.Tape():
        solver.step(state_in, state_out, control, contacts, 0.01, observables=observables)
    test.assertIs(observables.contacts, contacts)
    test.assertAlmostEqual(state_out.particle_q.numpy()[0, 2], 0.999, delta=2.0e-7)


class TestVBDGradients(unittest.TestCase):
    pass


devices = get_test_devices()
add_function_test(TestVBDGradients, "test_vbd_gradient_guard", test_vbd_gradient_guard, devices=devices)
add_function_test(TestVBDGradients, "test_vbd_gradient_guard_fields", test_vbd_gradient_guard_fields, devices=devices)


if __name__ == "__main__":
    unittest.main(verbosity=2)
