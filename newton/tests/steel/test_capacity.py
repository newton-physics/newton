# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Row capacities, overflow reporting, watermarks and heterogeneous-world guards of SolverSteel."""

import contextlib
import gc
import hashlib
import inspect
import itertools
import re
import unittest
import unittest.mock
import weakref

import numpy as np
import warp as wp

import newton
from newton._src.solvers.steel.friction_patches import FrictionPatches
from newton._src.solvers.steel.kernels import (
    PGS_CONSTRAINT_TYPE_CONTACT_ROLLING,
    PGS_CONSTRAINT_TYPE_CONTACT_SPIN,
    PGS_CONSTRAINT_TYPE_FRICTION,
    allocate_world_contact_slots,
    finalize_mf_constraint_counts,
)
from newton._src.solvers.steel.solver_steel import _STATIC_SHARED_MEMORY_BYTES, _mfgs_block_shared_bytes
from newton.solvers import SolverSteel
from newton.tests.steel._fixtures import printf_capture_is_reliable
from newton.tests.unittest_utils import StdOutCapture, add_function_test, get_cuda_test_devices, get_test_devices


def _box_on_ground(device, worlds=1):
    template = newton.ModelBuilder()
    body = template.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.1), wp.quat_identity()))
    template.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
    builder = newton.ModelBuilder()
    builder.replicate(template, worlds, spacing=(1.0, 0.0, 0.0))
    builder.add_ground_plane()
    return builder.finalize(device=device)


def test_capacity_failure_is_observable(test, device, solve_mode="serial"):
    """Flag dropped free-body contact rows until reset, without optional telemetry."""
    model = _box_on_ground(device)
    solver = SolverSteel(model, solve_mode=solve_mode, free_body_constraint_max=1, warn_constraint_overflow=False)
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    state_in, state_out = model.state(), model.state()
    pipeline.collide(state_in, contacts)
    solver.step(state_in, state_out, model.control(), contacts, 1.0 / 240.0)
    with test.assertRaisesRegex(RuntimeError, "capacity"):
        solver.check_constraint_capacity()
    test.assertTrue(solver.constraint_overflow.numpy()[0])
    test.assertGreater(int(solver._row_dropped_mf.numpy()[0]), 0)
    solver.reset(state_out)
    solver.check_constraint_capacity()


def test_dense_capacity_failure_is_world_local(test, device, solve_mode="serial"):
    """Flag only the world whose dense rows overflow."""
    template = newton.ModelBuilder()
    link = template.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 0.1), wp.quat_identity()))
    template.add_shape_box(link, hx=0.3, hy=0.3, hz=0.1)
    joint = template.add_joint_prismatic(-1, link, axis=newton.Axis.Z)
    template.add_articulation([joint])
    # The second world's slider starts high above the ground: no contacts there.
    lifted = newton.ModelBuilder()
    lifted_link = lifted.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 2.0), wp.quat_identity()))
    lifted.add_shape_box(lifted_link, hx=0.3, hy=0.3, hz=0.1)
    lifted.add_articulation([lifted.add_joint_prismatic(-1, lifted_link, axis=newton.Axis.Z)])
    builder = newton.ModelBuilder()
    builder.add_world(template)
    builder.add_world(lifted)
    builder.add_ground_plane()
    model = builder.finalize(device=device)

    solver = SolverSteel(model, solve_mode=solve_mode, articulation_constraint_max=3, warn_constraint_overflow=False)
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    state_in, state_out = model.state(), model.state()
    pipeline.collide(state_in, contacts)
    test.assertGreater(int(contacts.rigid_contact_count.numpy()[0]), 1)
    solver.step(state_in, state_out, model.control(), contacts, 1.0 / 240.0)
    np.testing.assert_array_equal(solver.constraint_overflow.numpy(), [True, False, False])
    test.assertLessEqual(int(solver._constraint_count.numpy()[0]), 3)


def test_overflow_warning_is_printed_once(test, device, solve_mode="serial", response="immediate"):
    """Print one device-side warning per overflowing row family, inside this test."""
    check_output = printf_capture_is_reliable()
    model = _box_on_ground(device, worlds=2)
    if response == "propagation":
        # The propagation rows hold every contact, in free_body_constraint_max + articulation_constraint_max rows.
        solver = SolverSteel(
            model, free_body_constraint_max=1, articulation_constraint_max=1, articulated_contact_response=response
        )
    else:
        solver = SolverSteel(model, solve_mode=solve_mode, free_body_constraint_max=1)
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    state_in, state_out = model.state(), model.state()
    step_output = []
    for _ in range(2):
        capture = StdOutCapture()
        if check_output:
            capture.begin()
        try:
            pipeline.collide(state_in, contacts)
            solver.step(state_in, state_out, model.control(), contacts, 1.0 / 240.0)
        finally:
            # Flush the device printf into this capture, also when the step raises.
            try:
                wp.synchronize()
            finally:
                output = capture.end() if check_output else ""
        step_output.append(
            [
                line
                for line in output.splitlines()
                if line.strip() and not (line.startswith("Module") and "load on device" in line)
            ]
        )
    if check_output:
        family = "propagation" if response == "propagation" else "matrix-free"
        test.assertEqual(len(step_output[0]), 1, step_output[0])
        test.assertRegex(step_output[0][0], rf"^Warning: Steel {family} constraint-row overflow in world [01]:")
        test.assertEqual(step_output[1], [])
    expected = [0, 0, 0, 1, 0] if response == "propagation" else [0, 1, 0, 0, 0]
    np.testing.assert_array_equal(solver._row_overflow_warning_emitted.numpy(), expected)


def test_status_snapshot_reports_status_at_snapshot(test, device, solve_mode="serial"):
    """Report the status as copied by snapshot_constraint_status, unchanged by later steps, and retaken by a reset."""
    model = _box_on_ground(device)
    solver = SolverSteel(model, solve_mode=solve_mode, free_body_constraint_max=1, warn_constraint_overflow=False)
    with test.assertRaisesRegex(RuntimeError, "snapshot_constraint_status"):
        solver.check_constraint_capacity(snapshot=True)
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    state_in, state_out = model.state(), model.state()
    solver.snapshot_constraint_status()
    pipeline.collide(state_in, contacts)
    solver.step(state_in, state_out, model.control(), contacts, 1.0 / 240.0)
    solver.check_constraint_capacity(snapshot=True)
    solver.snapshot_constraint_status()
    with test.assertRaisesRegex(RuntimeError, "dropped contacts or constraint rows"):
        solver.check_constraint_capacity(snapshot=True)
    solver.reset(state_out)
    solver.check_constraint_capacity(snapshot=True)
    solver.check_constraint_capacity()
    for name, pattern in (
        ("_disabled_tree_joint", "articulation tree joint"),
        ("_joint_friction_invalid", "joint_friction was invalid"),
    ):
        getattr(solver, name).fill_(True)
        solver.snapshot_constraint_status()
        getattr(solver, name).fill_(False)
        with test.assertRaisesRegex(RuntimeError, pattern):
            solver.check_constraint_capacity(snapshot=True)
        solver.check_constraint_capacity()


def test_unchecked_status_snapshot_is_kept_by_reset(test, device):
    """Report an unchecked snapshot's error after a reset, and retake the snapshot on a reset once it is checked."""
    model = _box_on_ground(device)
    solver = SolverSteel(model, free_body_constraint_max=1, warn_constraint_overflow=False)
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    state_in, state_out = model.state(), model.state()
    pipeline.collide(state_in, contacts)
    solver.step(state_in, state_out, model.control(), contacts, 1.0 / 240.0)
    solver.snapshot_constraint_status()
    solver.reset(state_out)
    solver.check_constraint_capacity()
    with test.assertRaisesRegex(RuntimeError, "dropped contacts or constraint rows"):
        solver.check_constraint_capacity(snapshot=True)
    solver.reset(state_out)
    solver.check_constraint_capacity(snapshot=True)


def test_released_snapshot_solver_keeps_another_capture_valid(test, device):
    """Release a solver that dropped rows in eager steps and read a snapshot while another graph is being captured."""
    model = _box_on_ground(device)
    solver = SolverSteel(model, free_body_constraint_max=1, warn_constraint_overflow=False)
    pipeline = newton.CollisionPipeline(model)
    _step(solver, model, pipeline, pipeline.contacts(), (model.state(), model.state()), steps=2)
    solver.snapshot_constraint_status()
    with test.assertRaisesRegex(RuntimeError, "free_body_constraint_max"):
        solver.check_constraint_capacity(snapshot=True)
    counter = wp.zeros(1, dtype=int, device=device)
    with wp.ScopedCapture(device) as capture:
        counter.fill_(1)
        reference = weakref.ref(solver)
        del solver
        gc.collect()
        test.assertIsNone(reference())
        counter.fill_(2)
    wp.capture_launch(capture.graph)
    test.assertEqual(int(counter.numpy()[0]), 2)


def test_status_snapshot_is_refused_during_capture(test, device):
    """Refuse a snapshot inside CUDA graph capture."""
    model = _box_on_ground(device)
    solver = SolverSteel(model)
    with wp.ScopedCapture(device):
        with test.assertRaisesRegex(RuntimeError, "outside CUDA graph capture"):
            solver.snapshot_constraint_status()


class TestSteelCapacityStatus(unittest.TestCase):
    pass


devices = get_cuda_test_devices()


add_function_test(
    TestSteelCapacityStatus,
    "test_capacity_failure_is_observable",
    test_capacity_failure_is_observable,
    devices=get_test_devices(),
)


add_function_test(
    TestSteelCapacityStatus,
    "test_dense_capacity_failure_is_world_local",
    test_dense_capacity_failure_is_world_local,
    devices=get_test_devices(),
)


# The warning tests check their own output: CheckOutput's capture would receive the device printf.
add_function_test(
    TestSteelCapacityStatus,
    "test_overflow_warning_is_printed_once",
    test_overflow_warning_is_printed_once,
    devices=get_test_devices(),
    check_output=False,
)


add_function_test(
    TestSteelCapacityStatus,
    "test_status_snapshot_reports_status_at_snapshot",
    test_status_snapshot_reports_status_at_snapshot,
    devices=get_test_devices(),
)


add_function_test(
    TestSteelCapacityStatus,
    "test_unchecked_status_snapshot_is_kept_by_reset",
    test_unchecked_status_snapshot_is_kept_by_reset,
    devices=devices,
)


add_function_test(
    TestSteelCapacityStatus,
    "test_released_snapshot_solver_keeps_another_capture_valid",
    test_released_snapshot_solver_keeps_another_capture_valid,
    devices=devices,
)


add_function_test(
    TestSteelCapacityStatus,
    "test_status_snapshot_is_refused_during_capture",
    test_status_snapshot_is_refused_during_capture,
    devices=devices,
)


add_function_test(
    TestSteelCapacityStatus,
    "test_overflow_warning_is_printed_once_propagation",
    test_overflow_warning_is_printed_once,
    devices=devices,
    check_output=False,
    response="propagation",
)


def _pad_template(height=0.0, driven_links=0):
    """A slider plate with 72 sphere pads at ``height`` above the ground (issue #5592), and a driven chain without shapes."""
    template = newton.ModelBuilder()
    plate = template.add_link()
    template.add_articulation([template.add_joint_prismatic(-1, plate, axis=newton.Axis.Z)])
    for i in range(9):
        for j in range(8):
            xform = wp.transform(wp.vec3(0.06 * (i - 4), 0.06 * (j - 3.5), 0.019 + height), wp.quat_identity())
            template.add_shape_sphere(plate, xform=xform, radius=0.02)
    parent, joints = -1, []
    for _ in range(driven_links):
        link = template.add_link(mass=1.0, inertia=wp.mat33(np.eye(3) * 0.01))
        joints.append(template.add_joint_revolute(parent, link, axis=newton.Axis.Y, target_ke=100.0, target_kd=10.0))
        parent = link
    if joints:
        template.add_articulation(joints)
    return template


def _pad_slider(device, worlds=1, lifted_worlds=0, driven_links=0):
    """Pad sliders on the ground, 216 dense contact rows per world, followed by ``lifted_worlds`` without contacts."""
    builder = newton.ModelBuilder()
    builder.replicate(_pad_template(driven_links=driven_links), worlds, spacing=(1.0, 0.0, 0.0))
    for _ in range(lifted_worlds):
        builder.add_world(_pad_template(height=2.0))
    builder.add_ground_plane()
    model = builder.finalize(device=device)
    pipeline = newton.CollisionPipeline(model)
    return model, pipeline, pipeline.contacts()


def _step(solver, model, pipeline, contacts, states, steps=1):
    """Collide and step eagerly, waiting for the device after each step."""
    for _ in range(steps):
        pipeline.collide(states[0], contacts)
        solver.step(states[0], states[1], model.control(), contacts, 1.0 / 240.0)
        wp.synchronize_device(model.device)


def test_default_capacity_keeps_every_pad_contact(test, device):
    """Size the default dense capacity from the model so that 72 pad contacts keep all 216 rows."""
    model, pipeline, contacts = _pad_slider(device, worlds=2)
    solver = SolverSteel(model)
    test.assertEqual(solver.articulation_constraint_max, 256)
    states = (model.state(), model.state())
    _step(solver, model, pipeline, contacts, states, steps=3)
    solver.check_constraint_capacity()
    np.testing.assert_array_equal(solver._constraint_count.numpy(), [216, 216])


def test_explicit_capacity_drops_rows_and_names_it(test, device):
    """Keep an explicit capacity, drop the rows beyond it and name that capacity in the check until reset."""
    model, pipeline, contacts = _pad_slider(device)
    solver = SolverSteel(model, articulation_constraint_max=32, warn_constraint_overflow=False)
    test.assertEqual(solver.articulation_constraint_max, 32)
    states = (model.state(), model.state())
    _step(solver, model, pipeline, contacts, states)
    test.assertTrue(solver.constraint_overflow.numpy()[0])
    test.assertLessEqual(int(solver._constraint_count.numpy()[0]), 32)
    with test.assertRaisesRegex(RuntimeError, r"For the flagged worlds: raise articulation_constraint_max\.$"):
        solver.check_constraint_capacity()
    solver.reset(states[0])
    solver.check_constraint_capacity()


def test_auto_capacity_counts_joint_rows(test, device):
    """Size the automatic capacity for every row the joints can take, beyond the cap when they need it."""

    def chain(links):
        builder = newton.ModelBuilder()
        parent, joints = -1, []
        for _ in range(links):
            link = builder.add_link()
            joints.append(
                builder.add_joint_revolute(parent, link, axis=newton.Axis.Y, limit_lower=-1.0, limit_upper=1.0)
            )
            parent = link
        builder.add_articulation(joints)
        return builder.finalize(device=device)

    test.assertEqual(SolverSteel(chain(8), enable_joint_limits=False).articulation_constraint_max, 32)
    test.assertEqual(SolverSteel(chain(40), enable_joint_limits=True).articulation_constraint_max, 80)
    test.assertEqual(
        SolverSteel(chain(40), enable_joint_limits=True, drive_mode="rows").articulation_constraint_max, 120
    )
    test.assertEqual(SolverSteel(chain(300), enable_joint_limits=True).articulation_constraint_max, 600)
    # A velocity-limited DOF can take a lower and an upper row.
    test.assertEqual(
        SolverSteel(
            chain(40), enable_joint_limits=False, enable_joint_velocity_limits=True
        ).articulation_constraint_max,
        80,
    )


def test_auto_capacity_counts_dense_self_contacts_under_propagation(test, device):
    """Size the dense rows for contacts between links of one articulation, which stay dense under propagation."""
    builder = newton.ModelBuilder()
    parent, joints = -1, []
    for _ in range(6):
        link = builder.add_link()
        builder.add_shape_sphere(link, radius=0.1)
        joints.append(builder.add_joint_revolute(parent, link, axis=newton.Axis.Y))
        parent = link
    builder.add_articulation(joints)
    model = builder.finalize(device=device)
    # Ten pairs of non-adjacent links, five contacts per primitive pair, three rows per contact.
    test.assertEqual(SolverSteel(model).articulation_constraint_max, 150)
    test.assertEqual(SolverSteel(model, articulated_contact_response="propagation").articulation_constraint_max, 150)
    moved = SolverSteel(model, articulated_contact_response="propagation", propagation_same_articulation_rows=True)
    test.assertEqual(moved.articulation_constraint_max, 32)


def test_auto_capacity_follows_the_contact_response(test, device):
    """Size the dense rows for each contact response so that every pad contact and drive row is kept."""
    model, pipeline, contacts = _pad_slider(device, driven_links=36)
    kept = {}
    for response in ("immediate", "propagation"):
        solver = SolverSteel(model, drive_mode="rows", articulated_contact_response=response)
        _step(solver, model, pipeline, contacts, (model.state(), model.state()))
        solver.check_constraint_capacity()
        propagation_rows = 0 if response == "immediate" else int(solver._propagation_constraint_count.numpy()[0])
        kept[response] = (
            solver.articulation_constraint_max,
            int(solver._constraint_count.numpy()[0]),
            propagation_rows,
        )
    # Immediate: 36 drive rows and 216 pad contact rows stay dense; the estimate reaches the 256-row cap.
    test.assertEqual(kept["immediate"], (256, 252, 0))
    # Propagation: the pad contacts take propagation rows, and the 37 joint rows alone size the dense rows.
    test.assertEqual(kept["propagation"], (37, 36, 216))
    test.assertEqual(SolverSteel(model, articulation_constraint_max=40).articulation_constraint_max, 40)
    with test.assertRaisesRegex(ValueError, "articulation_constraint_max must be >= 1"):
        SolverSteel(model, articulation_constraint_max=0)


def test_auto_capacity_counts_global_articulation_contacts_in_world_zero(test, device):
    """Count the contacts of a global slider with the shapes of every world in world 0, where they are solved."""
    builder = newton.ModelBuilder()
    plate = builder.add_link()
    builder.add_articulation([builder.add_joint_prismatic(-1, plate, axis=newton.Axis.Z)])
    builder.add_shape_box(
        plate, hx=1.2, hy=0.2, hz=0.02, xform=wp.transform(wp.vec3(0.0, 0.0, 0.039), wp.quat_identity())
    )
    for i in range(12):
        builder.begin_world()
        xform = wp.transform(wp.vec3(0.1 * i - 0.55, 0.0, 0.0), wp.quat_identity())
        builder.add_shape_sphere(-1, xform=xform, radius=0.02)
        builder.end_world()
    model = builder.finalize(device=device)
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    solver = SolverSteel(model)
    # Twelve primitive pairs, five contacts each, three rows per contact.
    test.assertEqual(solver.articulation_constraint_max, 180)
    states = (model.state(), model.state())
    _step(solver, model, pipeline, contacts, states)
    solver.check_constraint_capacity()
    test.assertEqual(int(solver._constraint_count.numpy()[0]), 36)


def _pad_plate(device, global_plate, pad_worlds, dynamic_floor):
    """A slider plate with one sphere pad per entry of ``pad_worlds`` (-1 for a global pad) on a floor.

    The plate is global or in world 1 of six worlds; the floor is a global ground plane, or a free box in the plate's
    world.
    """
    builder = newton.ModelBuilder()
    pad_worlds = np.asarray(pad_worlds)
    plate = None

    def add_plate():
        nonlocal plate
        plate = builder.add_link()
        builder.add_articulation([builder.add_joint_prismatic(-1, plate, axis=newton.Axis.Z)])
        if dynamic_floor:
            floor = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, -0.1), wp.quat_identity()))
            builder.add_shape_box(floor, hx=0.6, hy=0.1, hz=0.1)

    def add_pads(world):
        for i in np.flatnonzero(pad_worlds == world):
            xform = wp.transform(wp.vec3(0.09 * i - 0.5, 0.0, 0.019), wp.quat_identity())
            builder.add_shape_sphere(plate, xform=xform, radius=0.02)

    if global_plate:
        add_plate()
    for world in range(6):
        builder.begin_world()
        if world == 0 and not global_plate:
            # Shape worlds must be contiguous from world 0; this shape collides with nothing.
            builder.add_shape_sphere(-1, radius=0.1, cfg=newton.ModelBuilder.ShapeConfig(has_shape_collision=False))
        if world == 1 and not global_plate:
            add_plate()
        add_pads(world)
        builder.end_world()
    add_pads(-1)
    if not dynamic_floor:
        builder.add_ground_plane()
    return builder.finalize(device=device)


def test_auto_capacity_counts_contacts_in_their_solve_world(test, device):
    """Count each pad contact in the world that solves it, whatever the worlds of the plate, its pads and the floor."""
    local_pads = [world for world in range(6) for _ in range(2)]
    for global_plate, pads, dynamic_floor in itertools.product(
        (True, False), ("local", "global", "mixed"), (False, True)
    ):
        with test.subTest(global_plate=global_plate, pads=pads, dynamic_floor=dynamic_floor):
            plate_world = 0 if global_plate else 1
            local = local_pads if global_plate else [1] * 12
            pad_worlds = {"local": local, "global": [-1] * 12, "mixed": local[:2] + [-1] * 10}[pads]
            model = _pad_plate(device, global_plate, pad_worlds, dynamic_floor)
            pipeline = newton.CollisionPipeline(model)
            contacts = pipeline.contacts()
            solver = SolverSteel(model)
            # Twelve primitive pairs, five contacts each, three rows per contact, all solved in the plate's world.
            test.assertEqual(solver.articulation_constraint_max, 180)
            _step(solver, model, pipeline, contacts, (model.state(), model.state()))
            solver.check_constraint_capacity()
            test.assertEqual(int(solver._constraint_count.numpy()[plate_world]), 36)


def test_default_step_reads_nothing_back(test, device):
    """Copy nothing to the host and never synchronize in clean eager steps."""
    core = wp._src.context.runtime.core
    names = ("wp_memcpy_d2h", "wp_cuda_stream_synchronize", "wp_cuda_context_synchronize", "wp_cuda_event_synchronize")
    calls = dict.fromkeys(names, 0)
    stepping = False

    def counted(name):
        original = getattr(core, name)

        def call(*args):
            if stepping:
                calls[name] += 1
            return original(*args)

        return call

    model, pipeline, contacts = _pad_slider(device)
    states = (model.state(), model.state())
    solver = SolverSteel(model)
    _step(solver, model, pipeline, contacts, states)
    with contextlib.ExitStack() as stack:
        for name in names:
            stack.enter_context(unittest.mock.patch.object(core, name, counted(name)))
        for _ in range(10):
            pipeline.collide(states[0], contacts)
            stepping = True
            solver.step(states[0], states[1], model.control(), contacts, 1.0 / 240.0)
            stepping = False
        wp.synchronize_device(device)
    solver.check_constraint_capacity()
    test.assertEqual(calls, dict.fromkeys(names, 0))


for name, function in (
    ("test_default_capacity_keeps_every_pad_contact", test_default_capacity_keeps_every_pad_contact),
    ("test_explicit_capacity_drops_rows_and_names_it", test_explicit_capacity_drops_rows_and_names_it),
    ("test_auto_capacity_counts_joint_rows", test_auto_capacity_counts_joint_rows),
    ("test_auto_capacity_follows_the_contact_response", test_auto_capacity_follows_the_contact_response),
    (
        "test_auto_capacity_counts_global_articulation_contacts_in_world_zero",
        test_auto_capacity_counts_global_articulation_contacts_in_world_zero,
    ),
    (
        "test_auto_capacity_counts_contacts_in_their_solve_world",
        test_auto_capacity_counts_contacts_in_their_solve_world,
    ),
    (
        "test_auto_capacity_counts_dense_self_contacts_under_propagation",
        test_auto_capacity_counts_dense_self_contacts_under_propagation,
    ),
):
    add_function_test(TestSteelCapacityStatus, name, function, devices=get_test_devices())


add_function_test(
    TestSteelCapacityStatus,
    "test_default_step_reads_nothing_back",
    test_default_step_reads_nothing_back,
    devices=devices,
)


def _driven_model(device, worlds=2):
    """One driven slider per world plus one global (world -1) free body, without gravity."""
    template = newton.ModelBuilder(gravity=wp.vec3(0.0))
    body = template.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
    joint = template.add_joint_prismatic(
        -1, body, axis=newton.Axis.X, target_ke=10000.0, target_kd=0.0, armature=0.0, damping=0.0
    )
    template.add_articulation([joint])
    builder = newton.ModelBuilder(gravity=wp.vec3(0.0))
    for _ in range(worlds):
        builder.add_world(template)
    builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)))
    return builder.finalize(device=device)


def test_partial_reset_refreshes_only_selected_mass_factors(test, device, solve_mode="serial"):
    """Refresh only the selected world's (or the global slot's) factors, eagerly and under graph replay."""
    model = _driven_model(device)
    solver = SolverSteel(model, solve_mode=solve_mode, update_mass_matrix_interval=100)
    state, output = model.state(), model.state()
    control = model.control()
    solver.step(state, output, control, None, 0.01)

    mask = wp.array([True, False, False], dtype=wp.bool, device=device)
    solver.reset(state, mask)
    solver.step(state, output, control, None, 0.01)
    np.testing.assert_array_equal(solver._mass_update_mask.numpy(), [1, 0, 0])
    if not wp.get_device(device).is_cuda:
        return

    first_mask = wp.empty_like(solver._mass_update_mask)
    with wp.ScopedCapture(device=device) as capture:
        solver.reset(state, mask)
        solver.step(state, output, control, None, 0.01)
        wp.copy(first_mask, solver._mass_update_mask)
        solver.step(state, output, control, None, 0.01)

    for selected, expected in (([False, True, False], [0, 1, 0]), ([False, False, True], [0, 0, 1])):
        with test.subTest(mask=selected):
            mask.assign(np.array(selected))
            wp.capture_launch(capture.graph)
            np.testing.assert_array_equal(first_mask.numpy(), expected)
            # The request is consumed by the first step; the second reuses every factor.
            np.testing.assert_array_equal(solver._mass_update_mask.numpy(), [0, 0, 0])


def _cylinder_foot(builder, pos, num_cyl=7, radius=0.02, half_height=0.015):
    """Add one free body whose collision is ``num_cyl`` small cylinders in a row."""
    body = builder.add_body(xform=wp.transform(wp.vec3(*pos), wp.quat_identity()), mass=1.0)
    for i in range(num_cyl):
        x = (i - (num_cyl - 1) / 2.0) * (2.2 * radius)
        builder.add_shape_cylinder(
            body, xform=wp.transform(wp.vec3(x, 0.0, 0.0), wp.quat_identity()), radius=radius, half_height=half_height
        )
    return body


def test_unmatched_pipeline_clears_stale_contact_identity(test, device):
    """Cold-start a matched buffer when its current producer disables matching.

    Warm starting reads ``rigid_contact_match_index``; a stale index left by an earlier
    matching producer would seed impulses into unrelated contacts.
    """
    builder = newton.ModelBuilder()
    _cylinder_foot(builder, wp.vec3(0.0, 0.0, 0.015))
    builder.add_ground_plane()
    model = builder.finalize(device=device)
    matched = newton.CollisionPipeline(model, contact_matching="latest")
    unmatched = newton.CollisionPipeline(model, deterministic=wp.DeterministicMode.RUN_TO_RUN)
    state, contacts = model.state(), matched.contacts()
    matched.collide(state, contacts)
    matched.collide(state, contacts)
    count = int(contacts.rigid_contact_count.numpy()[0])
    test.assertTrue(np.any(contacts.rigid_contact_match_index.numpy()[:count] >= 0))
    unmatched.collide(state, contacts)
    count = int(contacts.rigid_contact_count.numpy()[0])
    test.assertGreater(count, 0)
    test.assertTrue(np.all(contacts.rigid_contact_match_index.numpy()[:count] == -1))


class TestSteelSafety(unittest.TestCase):
    pass


add_function_test(
    TestSteelSafety,
    "test_partial_reset_refreshes_only_selected_mass_factors",
    test_partial_reset_refreshes_only_selected_mass_factors,
    devices=get_test_devices(),
)


add_function_test(
    TestSteelSafety,
    "test_unmatched_pipeline_clears_stale_contact_identity",
    test_unmatched_pipeline_clears_stale_contact_identity,
    devices=get_test_devices(),
)


_UNBOUNDED = 2**31 - 1


def _point_friction(device):
    """Return the disabled friction-patch view: every contact gets point friction rows."""
    patches = FrictionPatches()
    patches.enabled = 0
    patches.weight = wp.zeros(0, dtype=float, device=device)
    patches.next_contact = wp.zeros(0, dtype=int, device=device)
    patches.point_a = wp.zeros(0, dtype=wp.vec3, device=device)
    patches.point_b = wp.zeros(0, dtype=wp.vec3, device=device)
    patches.phi = wp.zeros(1, dtype=wp.vec2, device=device)
    return patches


def test_allocator_rejects_incomplete_contact_frame(test, device):
    """Route no contact of a frame whose reported count exceeds its materialized capacity."""
    capacity = 2
    contact_slot = wp.full((capacity,), -7, dtype=wp.int32, device=device)
    contact_path = wp.full((capacity,), -7, dtype=wp.int32, device=device)
    world_slot_counter = wp.zeros((1,), dtype=wp.int32, device=device)
    wp.launch(
        allocate_world_contact_slots,
        dim=capacity,
        inputs=[
            wp.array([capacity + 1], dtype=wp.int32, device=device),
            capacity,
            wp.zeros((capacity,), dtype=wp.int32, device=device),
            wp.full((capacity,), -1, dtype=wp.int32, device=device),
            wp.zeros((capacity,), dtype=wp.vec3, device=device),
            wp.zeros((capacity,), dtype=wp.vec3, device=device),
            wp.zeros((capacity,), dtype=wp.vec3, device=device),
            wp.zeros((capacity,), dtype=wp.float32, device=device),
            wp.zeros((capacity,), dtype=wp.float32, device=device),
            wp.zeros((1,), dtype=wp.transform, device=device),
            wp.array([0], dtype=wp.int32, device=device),
            wp.array([0], dtype=wp.int32, device=device),
            wp.array([0], dtype=wp.int32, device=device),
            wp.array([6], dtype=wp.int32, device=device),
            wp.zeros((1,), dtype=wp.int32, device=device),
            wp.ones((1,), dtype=wp.int32, device=device),
            wp.zeros((1,), dtype=wp.int32, device=device),
            0,
            0,
            0,
            0,
            8,
            8,
            8,
            wp.zeros((1,), dtype=wp.int32, device=device),
            float("inf"),
            None,
            float("inf"),
            _point_friction(device),
            0,
            wp.zeros((1,), dtype=wp.int32, device=device),
            wp.zeros((1,), dtype=wp.float32, device=device),
            wp.zeros((1,), dtype=wp.float32, device=device),
            0,
            wp.zeros((1,), dtype=wp.float32, device=device),
            0,
            None,
        ],
        outputs=[
            wp.zeros((capacity,), dtype=wp.int32, device=device),
            contact_slot,
            wp.zeros((capacity,), dtype=wp.int32, device=device),
            wp.zeros((capacity,), dtype=wp.int32, device=device),
            wp.zeros((capacity,), dtype=wp.int32, device=device),
            world_slot_counter,
            contact_path,
            wp.zeros((1,), dtype=wp.int32, device=device),
            wp.zeros((1,), dtype=wp.int32, device=device),
            wp.zeros((1,), dtype=wp.int32, device=device),
            wp.zeros((1,), dtype=wp.int32, device=device),
            wp.zeros((1,), dtype=wp.int32, device=device),
            wp.zeros((1,), dtype=wp.int32, device=device),
            wp.full((1,), _UNBOUNDED, dtype=wp.int32, device=device),
            wp.full((1,), _UNBOUNDED, dtype=wp.int32, device=device),
            wp.full((1,), _UNBOUNDED, dtype=wp.int32, device=device),
            wp.zeros((2,), dtype=wp.int32, device=device),
        ],
        device=device,
    )
    np.testing.assert_array_equal(contact_slot.numpy(), np.full(capacity, -1, dtype=np.int32))
    np.testing.assert_array_equal(contact_path.numpy(), np.full(capacity, -1, dtype=np.int32))
    test.assertEqual(int(world_slot_counter.numpy()[0]), 0)


def test_step_rejects_contacts_larger_than_scratch(test, device, solve_mode="serial"):
    """Reject a contact buffer larger than the solver's contact scratch before it is read."""
    builder = newton.ModelBuilder()
    body = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
    builder.add_articulation([builder.add_joint_free(parent=-1, child=body)])
    model = builder.finalize(device=device)
    model.rigid_contact_max = 1
    solver = SolverSteel(model, solve_mode=solve_mode)
    contacts = newton.Contacts(rigid_contact_max=2, soft_contact_max=0, device=model.device)
    with test.assertRaisesRegex(ValueError, "contact capacity"):
        solver.step(model.state(), model.state(), model.control(), contacts, 1.0 / 60.0)


def test_overflowed_contact_count_invalidates_every_world(test, device, solve_mode="serial"):
    """Flag every world when the narrow phase reports more contacts than the buffer holds."""
    template = newton.ModelBuilder()
    body = template.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.1), wp.quat_identity()))
    template.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
    builder = newton.ModelBuilder()
    builder.replicate(template, 2, spacing=(1.0, 0.0, 0.0))
    builder.add_ground_plane()
    model = builder.finalize(device=device)
    solver = SolverSteel(model, solve_mode=solve_mode)
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    state_in, state_out = model.state(), model.state()
    pipeline.collide(state_in, contacts)
    contacts.rigid_contact_count.fill_(contacts.rigid_contact_max + 1)
    solver.step(state_in, state_out, model.control(), contacts, 1.0 / 240.0)
    np.testing.assert_array_equal(solver.constraint_overflow.numpy(), [True, True, True])
    np.testing.assert_array_equal(solver._contact_path.numpy()[: contacts.rigid_contact_max], -1)


class TestSteelContactCapacity(unittest.TestCase):
    pass


add_function_test(
    TestSteelContactCapacity,
    "test_allocator_rejects_incomplete_contact_frame",
    test_allocator_rejects_incomplete_contact_frame,
    devices=get_test_devices(),
)


add_function_test(
    TestSteelContactCapacity,
    "test_step_rejects_contacts_larger_than_scratch",
    test_step_rejects_contacts_larger_than_scratch,
    devices=get_test_devices(),
)


add_function_test(
    TestSteelContactCapacity,
    "test_overflowed_contact_count_invalidates_every_world",
    test_overflowed_contact_count_invalidates_every_world,
    devices=get_test_devices(),
)


def _allocate_overflowing_contacts(device, contact_count, row_capacity, propagation=False):
    """Route ``contact_count`` free-body contacts into one world with ``row_capacity`` rows.

    With ``propagation`` the contacts go to the propagation rows of the propagation response.
    """
    contact_slot = wp.full((contact_count,), -1, dtype=wp.int32, device=device)
    contact_path = wp.full((contact_count,), -1, dtype=wp.int32, device=device)
    counters = [wp.zeros((1,), dtype=wp.int32, device=device) for _ in range(3)]
    dropped = [wp.zeros((1,), dtype=wp.int32, device=device) for _ in range(3)]
    first_rejected = [wp.full((1,), _UNBOUNDED, dtype=wp.int32, device=device) for _ in range(3)]
    family = 2 if propagation else 1
    count = wp.zeros((1,), dtype=wp.int32, device=device)
    wp.launch(
        allocate_world_contact_slots,
        dim=contact_count,
        inputs=[
            wp.array([contact_count], dtype=wp.int32, device=device),
            contact_count,
            wp.zeros((contact_count,), dtype=wp.int32, device=device),
            wp.full((contact_count,), -1, dtype=wp.int32, device=device),
            wp.zeros((contact_count,), dtype=wp.vec3, device=device),
            wp.zeros((contact_count,), dtype=wp.vec3, device=device),
            wp.full((contact_count,), wp.vec3(0.0, 0.0, 1.0), dtype=wp.vec3, device=device),
            wp.zeros((contact_count,), dtype=wp.float32, device=device),
            wp.zeros((contact_count,), dtype=wp.float32, device=device),
            wp.zeros((1,), dtype=wp.transform, device=device),
            wp.zeros((1,), dtype=wp.int32, device=device),
            wp.zeros((1,), dtype=wp.int32, device=device),
            wp.zeros((1,), dtype=wp.int32, device=device),
            wp.array([6], dtype=wp.int32, device=device),
            wp.zeros((1,), dtype=wp.int32, device=device),
            wp.ones((1,), dtype=wp.int32, device=device),
            wp.ones((1,), dtype=wp.int32, device=device),
            1,
            int(propagation),
            0,
            int(propagation),
            row_capacity,
            row_capacity,
            row_capacity,
            wp.zeros((1,), dtype=wp.int32, device=device),
            float("inf"),
            None,
            float("inf"),
            _point_friction(device),
            0,
            wp.zeros((1,), dtype=wp.int32, device=device),
            wp.zeros((1,), dtype=wp.float32, device=device),
            wp.zeros((1,), dtype=wp.float32, device=device),
            0,
            wp.zeros((1,), dtype=wp.float32, device=device),
            0,
            None,
        ],
        outputs=[
            wp.zeros((contact_count,), dtype=wp.int32, device=device),
            contact_slot,
            wp.full((contact_count,), -1, dtype=wp.int32, device=device),
            wp.full((contact_count,), -1, dtype=wp.int32, device=device),
            wp.zeros((contact_count,), dtype=wp.int32, device=device),
            counters[0],
            contact_path,
            counters[1],
            counters[2],
            wp.zeros((1,), dtype=wp.int32, device=device),
            dropped[0],
            dropped[1],
            dropped[2],
            first_rejected[0],
            first_rejected[1],
            first_rejected[2],
            wp.zeros((2,), dtype=wp.int32, device=device),
        ],
        device=device,
    )
    wp.launch(
        finalize_mf_constraint_counts,
        dim=1,
        inputs=[counters[family], row_capacity, 3, first_rejected[family]],
        outputs=[count],
        device=device,
    )
    return (
        contact_slot.numpy(),
        contact_path.numpy(),
        int(count.numpy()[0]),
        int(counters[family].numpy()[0]),
        int(dropped[family].numpy()[0]),
    )


def test_overflow_keeps_every_accepted_contact_below_the_count(test, device, propagation=False):
    """Keep every accepted contact's rows inside the finalized count while thousands overflow."""
    row_capacity = 48
    for _ in range(20):
        slot, path, count, counter, dropped = _allocate_overflowing_contacts(device, 3000, row_capacity, propagation)
        accepted = slot >= 0
        test.assertTrue(np.all(path[accepted] == (2 if propagation else 1)))
        test.assertTrue(np.all(path[~accepted] == -1))
        test.assertEqual(count, 3 * int(accepted.sum()))
        test.assertLessEqual(count, row_capacity)
        test.assertEqual(counter, 3 * int(accepted.sum()) + dropped)
        test.assertTrue(np.all(slot[accepted] + 3 <= count))
        np.testing.assert_array_equal(np.sort(slot[accepted]), np.arange(0, count, 3))


class TestSteelRowAllocation(unittest.TestCase):
    pass


add_function_test(
    TestSteelRowAllocation,
    "test_overflow_keeps_every_accepted_contact_below_the_count",
    test_overflow_keeps_every_accepted_contact_below_the_count,
    devices=get_test_devices(),
)


add_function_test(
    TestSteelRowAllocation,
    "test_overflow_keeps_every_accepted_contact_below_the_count_propagation",
    test_overflow_keeps_every_accepted_contact_below_the_count,
    devices=get_cuda_test_devices(),
    propagation=True,
)


def _scene(device):
    """Two worlds: a box on the ground next to a fixed-base slider resting on it, one world without contacts."""
    template = newton.ModelBuilder()
    box = template.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.1), wp.quat_identity()))
    template.add_shape_box(box, hx=0.1, hy=0.1, hz=0.1)
    link = template.add_link(xform=wp.transform(wp.vec3(0.5, 0.0, 0.1), wp.quat_identity()))
    template.add_shape_box(link, hx=0.1, hy=0.1, hz=0.1)
    template.add_articulation(
        [
            template.add_joint_prismatic(
                -1, link, axis=newton.Axis.Z, parent_xform=wp.transform(wp.vec3(0.5, 0.0, 0.1), wp.quat_identity())
            )
        ]
    )
    lifted = newton.ModelBuilder()
    lifted.add_shape_box(
        lifted.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 3.0), wp.quat_identity())), hx=0.1, hy=0.1, hz=0.1
    )
    builder = newton.ModelBuilder()
    builder.add_world(template)
    builder.add_world(lifted)
    builder.add_ground_plane()
    return builder.finalize(device=device)


def _run(model, solver, steps):
    """Step and return the host-side per-step maxima of every row family and the contact count."""
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    state_0, state_1 = model.state(), model.state()
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
    control = model.control()
    observed = {"dense": 0, "dense_raw": 0, "mf": 0, "mf_raw": 0, "contact": 0}
    for _ in range(steps):
        pipeline.collide(state_0, contacts)
        solver.step(state_0, state_1, control, contacts, 1.0 / 240.0)
        state_0, state_1 = state_1, state_0
        observed["dense"] = max(observed["dense"], int(solver._constraint_count.numpy().max()))
        observed["dense_raw"] = max(observed["dense_raw"], int(solver._slot_counter.numpy().max()))
        observed["mf"] = max(observed["mf"], int(solver._mf_constraint_count.numpy().max()))
        observed["mf_raw"] = max(observed["mf_raw"], int(solver._mf_slot_counter.numpy().max()))
        observed["contact"] = max(observed["contact"], int(contacts.rigid_contact_count.numpy()[0]))
        if solver._propagation_active:
            observed["propagation"] = max(
                observed.get("propagation", 0), int(solver._propagation_constraint_count.numpy().max())
            )
    return observed, state_0


def test_watermarks_are_zero_when_disabled(test, device, solve_mode="serial"):
    """Report zeros and allocate nothing without ``row_watermark``."""
    model = _scene(device)
    solver = SolverSteel(model, solve_mode=solve_mode)
    _run(model, solver, 4)
    test.assertIsNone(solver._row_watermarks)
    marks = solver.constraint_row_watermarks()
    test.assertEqual(len(marks), 16)
    test.assertTrue(all(value == 0 for value in marks.values()))


def test_watermarks_track_the_largest_row_counts(test, device, solve_mode="serial"):
    """Match the per-step maxima of the retained and requested rows and the contact count."""
    model = _scene(device)
    solver = SolverSteel(model, solve_mode=solve_mode, row_watermark=True, friction_anchor_beta=0.0)
    observed, state = _run(model, solver, 30)
    marks = solver.constraint_row_watermarks()
    test.assertGreater(observed["dense"], 0)
    test.assertGreater(observed["mf"], 0)
    test.assertEqual(marks["articulation_high_water"], observed["dense"])
    test.assertEqual(marks["articulation_raw_high_water"], observed["dense_raw"])
    test.assertEqual(marks["free_body_high_water"], observed["mf"])
    test.assertEqual(marks["free_body_raw_high_water"], observed["mf_raw"])
    test.assertEqual(marks["contact_high_water"], observed["contact"])
    for family in ("articulation", "free_body", "propagation"):
        with test.subTest(family=family):
            test.assertEqual(marks[f"{family}_dropped_contact_rows_high_water"], 0)
            test.assertEqual(marks[f"{family}_overflow_excess_high_water"], 0)
            test.assertEqual(marks[f"{family}_overflow_world_steps"], 0)
    # The marks survive a reset; they cover the whole run.
    solver.reset(state)
    test.assertEqual(solver.constraint_row_watermarks(), marks)


def test_watermarks_track_propagation_rows(test, device):
    """Track the propagation row family of the propagation response."""
    model = _scene(device)
    solver = SolverSteel(model, row_watermark=True, articulated_contact_response="propagation")
    observed, _ = _run(model, solver, 10)
    marks = solver.constraint_row_watermarks()
    test.assertGreater(observed["propagation"], 0)
    test.assertEqual(marks["propagation_high_water"], observed["propagation"])
    test.assertEqual(marks["propagation_overflow_world_steps"], 0)


def test_watermarks_record_capacity_overflow(test, device, solve_mode="serial"):
    """Record the dropped rows, the excess over capacity and the overflowing world-steps."""
    model = _scene(device)
    capacity = 3
    solver = SolverSteel(
        model,
        solve_mode=solve_mode,
        row_watermark=True,
        friction_anchor_beta=0.0,
        free_body_constraint_max=capacity,
        warn_constraint_overflow=False,
    )
    steps = 5
    observed, _ = _run(model, solver, steps)
    marks = solver.constraint_row_watermarks()
    test.assertGreater(observed["mf_raw"], capacity)
    test.assertEqual(marks["free_body_high_water"], capacity)
    test.assertEqual(marks["free_body_raw_high_water"], observed["mf_raw"])
    test.assertEqual(marks["free_body_overflow_excess_high_water"], observed["mf_raw"] - capacity)
    test.assertGreater(marks["free_body_dropped_contact_rows_high_water"], 0)
    # Only the world with the resting box overflows, in every step.
    test.assertEqual(marks["free_body_overflow_world_steps"], steps)
    test.assertEqual(marks["articulation_overflow_world_steps"], 0)


def test_watermarks_accumulate_in_captured_steps(test, device):
    """Accumulate the same marks under CUDA graph replay as in eager steps; reading them during capture raises."""
    results = []
    for capture in (False, True):
        model = _scene(device)
        solver = SolverSteel(model, row_watermark=True, friction_anchor_beta=0.0)
        pipeline = newton.CollisionPipeline(model)
        contacts = pipeline.contacts()
        state_0, state_1 = model.state(), model.state()
        newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
        control = model.control()

        def substep(
            state_0=state_0, state_1=state_1, contacts=contacts, solver=solver, control=control, pipeline=pipeline
        ):
            pipeline.collide(state_0, contacts)
            solver.step(state_0, state_1, control, contacts, 1.0 / 240.0)
            wp.copy(state_0.joint_q, state_1.joint_q)
            wp.copy(state_0.joint_qd, state_1.joint_qd)
            wp.copy(state_0.body_q, state_1.body_q)
            wp.copy(state_0.body_qd, state_1.body_qd)

        if capture:
            substep()
            with wp.ScopedCapture(device) as capture_scope:
                substep()
                with test.assertRaisesRegex(RuntimeError, "outside CUDA graph capture"):
                    solver.constraint_row_watermarks()
            for _ in range(9):
                wp.capture_launch(capture_scope.graph)
        else:
            for _ in range(11):
                substep()
        results.append(solver.constraint_row_watermarks())
    test.assertEqual(results[0], results[1])
    test.assertGreater(results[1]["articulation_high_water"], 0)


class TestSteelRowWatermark(unittest.TestCase):
    pass


cuda_devices = get_cuda_test_devices()


for _fn in (
    test_watermarks_are_zero_when_disabled,
    test_watermarks_track_the_largest_row_counts,
    test_watermarks_record_capacity_overflow,
):
    add_function_test(TestSteelRowWatermark, _fn.__name__, _fn, devices=get_test_devices())


add_function_test(
    TestSteelRowWatermark,
    "test_watermarks_track_propagation_rows",
    test_watermarks_track_propagation_rows,
    devices=cuda_devices,
)


add_function_test(
    TestSteelRowWatermark,
    "test_watermarks_accumulate_in_captured_steps",
    test_watermarks_accumulate_in_captured_steps,
    devices=cuda_devices,
)


def _make_chain_world(n_links: int, root_height: float = 1.0, free_box: bool = False) -> newton.ModelBuilder:
    """A fixed-base serial chain of ``n_links`` revolute links (n_links DOFs), optionally with a free box."""
    builder = newton.ModelBuilder()
    joints = []
    prev = -1
    for _ in range(n_links):
        link = builder.add_link()
        builder.add_shape_box(link, hx=0.15, hy=0.03, hz=0.03)
        if prev == -1:
            parent_xform = wp.transform(p=wp.vec3(0.0, 0.0, root_height), q=wp.quat_identity())
        else:
            parent_xform = wp.transform(p=wp.vec3(0.15, 0.0, 0.0), q=wp.quat_identity())
        joints.append(
            builder.add_joint_revolute(
                parent=prev,
                child=link,
                axis=wp.vec3(0.0, 1.0, 0.0),
                parent_xform=parent_xform,
                child_xform=wp.transform(p=wp.vec3(-0.15, 0.0, 0.0), q=wp.quat_identity()),
            )
        )
        prev = link
    builder.add_articulation(joints)
    if free_box:
        body = builder.add_body(xform=wp.transform(wp.vec3(-1.0, 0.0, 0.1), wp.quat_identity()))
        builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
    return builder


def _build_model(world_link_counts: list[int], device, root_height: float = 1.0, free_box=None) -> newton.Model:
    """One chain world per entry in ``world_link_counts``, plus a ground plane."""
    scene = newton.ModelBuilder()
    for world, n_links in enumerate(world_link_counts):
        scene.add_world(_make_chain_world(n_links, root_height, free_box is not None and free_box[world]))
    scene.add_ground_plane()
    return scene.finalize(device=device)


def _final_joint_q(model, steps=60, solve_mode="serial", response="immediate", from_fk=False, deterministic=False):
    solver = SolverSteel(
        model,
        solve_mode=solve_mode,
        articulation_constraint_max=64,
        articulated_contact_response=response,
        deterministic=wp.DeterministicMode.RUN_TO_RUN if deterministic else None,
    )
    pipeline = newton.CollisionPipeline(
        model, deterministic=wp.DeterministicMode.RUN_TO_RUN if deterministic else wp.DeterministicMode.NOT_GUARANTEED
    )
    contacts = pipeline.contacts()
    state_0, state_1 = model.state(), model.state()
    if from_fk:
        # Start from the joint-space pose instead of the builder's body placement.
        newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
    control = model.control()
    for _ in range(steps):
        pipeline.collide(state_0, contacts)
        solver.step(state_0, state_1, control, contacts, 1.0 / 120.0)
        state_0, state_1 = state_1, state_0
    return state_0.joint_q.numpy()


def test_hetero_serial_constructs(test, device):
    """Construct on worlds whose DOF counts differ."""
    solver = SolverSteel(_build_model([1, 3, 1, 3], device))
    np.testing.assert_array_equal(solver._world_dof_count.numpy(), [1, 3, 1, 3])
    test.assertEqual(solver._size_groups, [3, 1])


def test_homogeneous_serial_constructs(test, device):
    """Construct on worlds with identical DOF counts."""
    solver = SolverSteel(_build_model([3, 3, 3, 3], device))
    np.testing.assert_array_equal(solver._world_dof_count.numpy(), [3, 3, 3, 3])
    test.assertEqual(solver._size_groups, [3])


def test_hetero_worlds_match_isolated_worlds(test, device, solve_mode="serial"):
    """Simulate each world of a heterogeneous model exactly as it simulates alone."""
    combined = _final_joint_q(_build_model([1, 3], device), solve_mode=solve_mode)
    single = _final_joint_q(_build_model([1], device), solve_mode=solve_mode)
    triple = _final_joint_q(_build_model([3], device), solve_mode=solve_mode)
    np.testing.assert_allclose(combined, np.concatenate([single, triple]), rtol=0.0, atol=1.0e-5)


def test_homogeneous_propagation_constructs(test, device):
    """Construct both propagation responses on worlds with identical DOF counts."""
    model = _build_model([3, 3, 3, 3], device)
    for solve_mode in ("serial", "colored"):
        with test.subTest(solve_mode=solve_mode):
            solver = SolverSteel(model, solve_mode=solve_mode, articulated_contact_response="propagation")
            test.assertEqual(solver.solve_mode, solve_mode)
            test.assertEqual(solver.articulated_contact_response, "propagation")
            np.testing.assert_array_equal(solver._world_dof_count.numpy(), [3, 3, 3, 3])


def test_hetero_propagation_matches_isolated_worlds(test, device):
    """Simulate each world of a heterogeneous model with a propagation response exactly as it simulates alone.

    The chains hang low enough to hit the ground, so every world solves propagation contact rows.
    """

    def run(link_counts, free_box, solve_mode):
        model = _build_model(link_counts, device, 0.35, free_box)
        # Without a deterministic mode these chains can reach a different contact outcome from run to run.
        return _final_joint_q(model, solve_mode=solve_mode, response="propagation", from_fk=True, deterministic=True)

    for response in ("serial", "colored"):
        with test.subTest(solve_mode=response):
            combined = run([1, 3], None, response)
            single = run([1], None, response)
            triple = run([3], None, response)
            # The cached response sizes its reductions by the model's body capacity, so the sums reassociate.
            np.testing.assert_allclose(combined, np.concatenate([single, triple]), rtol=0.0, atol=1.0e-4)
            # One articulation size, with a free box that still makes the world DOF counts differ.
            combined = run([3, 3], [False, True], response)
            plain = run([3], [False], response)
            boxed = run([3], [True], response)
            np.testing.assert_allclose(combined, np.concatenate([plain, boxed]), rtol=0.0, atol=1.0e-4)


class TestSteelHeteroGuard(unittest.TestCase):
    pass


add_function_test(
    TestSteelHeteroGuard, "test_hetero_serial_constructs", test_hetero_serial_constructs, devices=get_test_devices()
)


add_function_test(
    TestSteelHeteroGuard,
    "test_homogeneous_serial_constructs",
    test_homogeneous_serial_constructs,
    devices=get_test_devices(),
)


add_function_test(
    TestSteelHeteroGuard,
    "test_hetero_worlds_match_isolated_worlds",
    test_hetero_worlds_match_isolated_worlds,
    devices=get_test_devices(),
)


add_function_test(
    TestSteelHeteroGuard,
    "test_homogeneous_propagation_constructs",
    test_homogeneous_propagation_constructs,
    devices=devices,
)


add_function_test(
    TestSteelHeteroGuard,
    "test_hetero_propagation_matches_isolated_worlds",
    test_hetero_propagation_matches_isolated_worlds,
    devices=devices,
)


def test_propagation_constraint_max_sizes_the_propagation_family(test, device):
    """Size the propagation rows from ``propagation_constraint_max`` instead of the summed budgets."""
    model = _box_on_ground(device)
    options = {"solve_mode": "colored", "articulated_contact_response": "propagation"}
    summed = SolverSteel(model, articulation_constraint_max=32, free_body_constraint_max=256, **options)
    test.assertIsNone(summed.propagation_constraint_max)
    test.assertEqual(summed._propagation_max_constraints, 256 + 32)
    decoupled = SolverSteel(
        model, articulation_constraint_max=32, free_body_constraint_max=16, propagation_constraint_max=288, **options
    )
    test.assertEqual(decoupled.propagation_constraint_max, 288)
    test.assertEqual(decoupled._propagation_max_constraints, 288)
    test.assertEqual(decoupled.free_body_constraint_max, 16)
    with test.assertRaisesRegex(ValueError, "propagation_constraint_max must be >= 1"):
        SolverSteel(model, propagation_constraint_max=0, **options)
    with test.assertRaisesRegex(ValueError, "propagation_constraint_max requires"):
        SolverSteel(model, propagation_constraint_max=64)


def test_propagation_constraint_max_keeps_contact_rows_with_a_small_free_body_budget(test, device):
    """Keep every contact row when the propagation family is sized for them and the free-body budget is small."""
    model = _box_on_ground(device)
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    state_in, state_out = model.state(), model.state()
    pipeline.collide(state_in, contacts)

    def step(solve_mode, free_body_constraint_max=1, **options):
        # A summed capacity of 1 + 1 rows is far below the rows of one resting box.
        solver = SolverSteel(
            model,
            solve_mode=solve_mode,
            articulated_contact_response="propagation",
            free_body_constraint_max=free_body_constraint_max,
            articulation_constraint_max=1,
            row_watermark=True,
            warn_constraint_overflow=False,
            **options,
        )
        solver.step(state_in, state_out, model.control(), contacts, 1.0 / 240.0)
        return solver.constraint_row_watermarks(), state_out.body_qd.numpy()

    for response in ("serial", "colored"):
        with test.subTest(solve_mode=response):
            summed, _ = step(response)
            test.assertGreater(summed["propagation_dropped_contact_rows_high_water"], 0)
            sized, sized_qd = step(response, propagation_constraint_max=16)
            test.assertEqual(sized["propagation_dropped_contact_rows_high_water"], 0)
            test.assertEqual(sized["propagation_high_water"], summed["propagation_raw_high_water"])
            # The retained rows reach the solve: it matches a summed budget large enough for them.
            _, ample_qd = step(response, free_body_constraint_max=15)
            np.testing.assert_allclose(sized_qd, ample_qd, atol=1e-6)


add_function_test(
    TestSteelRowAllocation,
    "test_propagation_constraint_max_sizes_the_propagation_family",
    test_propagation_constraint_max_sizes_the_propagation_family,
    devices=get_cuda_test_devices(),
)
add_function_test(
    TestSteelRowAllocation,
    "test_propagation_constraint_max_keeps_contact_rows_with_a_small_free_body_budget",
    test_propagation_constraint_max_keeps_contact_rows_with_a_small_free_body_budget,
    devices=get_cuda_test_devices(),
)


def _stacked_boxes(device):
    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    for i in range(4):
        body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.1 + 0.2 * i), wp.quat_identity()))
        builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
    return builder.finalize(device=device)


def _rollout(model, steps=30, **options):
    solver = SolverSteel(model, deterministic=wp.DeterministicMode.RUN_TO_RUN, **options)
    pipeline = newton.CollisionPipeline(model, deterministic=wp.DeterministicMode.RUN_TO_RUN)
    contacts = pipeline.contacts()
    state_0, state_1 = model.state(), model.state()
    for _ in range(steps):
        pipeline.collide(state_0, contacts)
        solver.step(state_0, state_1, model.control(), contacts, 1.0 / 240.0)
        state_0, state_1 = state_1, state_0
    return solver, state_0.body_q.numpy(), state_0.body_qd.numpy()


def _sweep_block_bytes(solver):
    mf_rows = solver._mf_meta_packed.shape[1] // 4
    return _mfgs_block_shared_bytes(
        solver._articulation_constraint_max,
        mf_rows,
        solver._max_world_dofs,
        shared_metadata=solver._mfgs_shared_metadata,
        has_drive_rows=solver._has_drive_rows,
        fuse_vel_limits=solver._velocity_limits_fused,
        pair_cache=solver._mfgs_pair_cache,
        torsion_links=solver._mfgs_torsion_links,
        stream_mf_lambda=solver._mfgs_stream_mf_lambda,
    )


def test_free_body_capacity_past_sweep_shared_memory(test, device):
    """Step with a free-body capacity whose impulses do not fit the sweep's shared memory, as a small capacity does."""
    model = _stacked_boxes(device)
    small, small_q, small_qd = _rollout(model, free_body_constraint_max=1024)
    large, large_q, large_qd = _rollout(model, free_body_constraint_max=16384)
    test.assertFalse(small._mfgs_stream_mf_lambda)
    test.assertTrue(large._mfgs_stream_mf_lambda)
    test.assertTrue(np.isfinite(large_q).all())
    np.testing.assert_array_equal(large_q, small_q)
    np.testing.assert_array_equal(large_qd, small_qd)


def test_sweep_shared_memory_fits_static_limit(test, device):
    """Keep the selected sweep layout within static shared memory on both sides of the free-body boundary."""
    model = _stacked_boxes(device)
    probe = SolverSteel(model)
    dims = (probe._articulation_constraint_max, probe._max_world_dofs)
    rows = {"has_drive_rows": probe._has_drive_rows, "fuse_vel_limits": probe._velocity_limits_fused}

    def fits(mf_rows):
        return _mfgs_block_shared_bytes(dims[0], mf_rows, dims[1], shared_metadata=False, **rows) <= (
            _STATIC_SHARED_MEMORY_BYTES
        )

    boundary = next(n for n in range(_STATIC_SHARED_MEMORY_BYTES // 4, 0, -1) if fits(n))
    for capacity, streamed in ((boundary, False), (boundary + 1, True)):
        with test.subTest(free_body_constraint_max=capacity):
            solver, body_q, _ = _rollout(model, steps=2, free_body_constraint_max=capacity)
            test.assertEqual(solver._mfgs_stream_mf_lambda, streamed)
            test.assertLessEqual(_sweep_block_bytes(solver), _STATIC_SHARED_MEMORY_BYTES)
            test.assertTrue(np.isfinite(body_q).all())
    with test.assertRaisesRegex(ValueError, "articulation_constraint_max=16384"):
        SolverSteel(model, articulation_constraint_max=16384)
    # Warp 1.19 adds 128 B of tile storage to each sweep block; later releases allocate only the sweep's arrays.
    tile_storage = 128 if tuple(int(part) for part in wp.config.version.split(".")[:2]) < (1, 20) else 0
    largest = (_STATIC_SHARED_MEMORY_BYTES - tile_storage) // 4 - dims[1]
    _, body_q, _ = _rollout(model, steps=2, articulation_constraint_max=largest)
    test.assertTrue(np.isfinite(body_q).all())
    with test.assertRaisesRegex(ValueError, f"articulation_constraint_max={largest + 1} "):
        SolverSteel(model, articulation_constraint_max=largest + 1)
    # A 6-DOF world with 12,251 dense and 8 free-body rows needs 49,060 B, which fits without the tile storage.
    box = _box_on_ground(device)
    if tile_storage:
        with test.assertRaisesRegex(ValueError, "articulation_constraint_max=12251 "):
            SolverSteel(box, articulation_constraint_max=12251, free_body_constraint_max=8)
    else:
        solver, body_q, _ = _rollout(box, steps=2, articulation_constraint_max=12251, free_body_constraint_max=8)
        test.assertFalse(solver._mfgs_stream_mf_lambda)
        test.assertTrue(np.isfinite(body_q).all())
    with test.assertRaisesRegex(ValueError, "articulation_constraint_max=16384"):
        SolverSteel(model, iterations=0, velocity_iterations=1, articulation_constraint_max=16384)
    # A solve without sweeps never compiles the sweep, so its shared memory does not limit the shape.
    _, body_q, _ = _rollout(model, steps=2, iterations=0, articulation_constraint_max=16384)
    test.assertTrue(np.isfinite(body_q).all())


def test_free_body_rows_past_16_bit_parent_index(test, device):
    """Apply the sliding rows of free-body contacts whose normal row index is 32768 or more."""
    # 900 bodies of nine boxes each: about 36,000 live rows from 5,400 DOFs.
    builder = newton.ModelBuilder()
    builder.rigid_gap = 0.002
    builder.add_ground_plane()
    for ix in range(30):
        for iy in range(30):
            body = builder.add_body(xform=wp.transform(wp.vec3(0.1 * ix, 0.1 * iy, 0.01), wp.quat_identity()))
            for k in range(9):
                offset = wp.vec3(0.025 * (k % 3), 0.025 * (k // 3), 0.0)
                builder.add_shape_box(body, xform=wp.transform(offset, wp.quat_identity()), hx=0.01, hy=0.01, hz=0.01)
    model = builder.finalize(device=device)
    solver = SolverSteel(model, free_body_constraint_max=65536)
    pipeline = newton.CollisionPipeline(model, broad_phase="sap", shape_pairs_max=1 << 18)
    contacts = pipeline.contacts()
    state_0, state_1 = model.state(), model.state()
    joint_qd = state_0.joint_qd.numpy()
    joint_qd[0::6] = 0.5
    state_0.joint_qd.assign(joint_qd)
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
    for _ in range(12):
        pipeline.collide(state_0, contacts)
        solver.step(state_0, state_1, model.control(), contacts, 1.0 / 240.0)
        state_0, state_1 = state_1, state_0
    test.assertFalse(solver.constraint_overflow.numpy().any())
    live_rows = int(solver._mf_constraint_count.numpy()[0])
    row_type = solver._mf_row_type.numpy()[0, :live_rows]
    row_parent = solver._mf_row_parent.numpy()[0, :live_rows]
    test.assertTrue((row_parent[row_type == PGS_CONSTRAINT_TYPE_FRICTION] >= 32768).any())
    # Friction of mu 1 over 0.05 s stops every box; a box whose sliding rows were skipped keeps 0.5 m/s.
    np.testing.assert_array_less(np.abs(state_0.body_qd.numpy()[:, 0]), 0.1)
    with test.assertRaisesRegex(ValueError, "free_body_constraint_max must be at most 8388608 on CUDA"):
        SolverSteel(model, free_body_constraint_max=(1 << 23) + 1)
    # 43 worlds of 2**23 rows hold more than 2**31 floats in the six-wide free-body arrays.
    with test.assertRaisesRegex(ValueError, "free-body row Jacobians.*at most 42 worlds fit.*free_body_constraint_max"):
        SolverSteel(_box_on_ground(device, worlds=43), free_body_constraint_max=1 << 23)


def test_free_body_angular_rows_past_16_bit_parent_index(test, device):
    """Bound the spin rows of free-body friction patches whose normal row index is 65536 or more by the pooled load."""
    # 1,024 spinning bodies of 16 boxes each, one 64-contact patch per body: about 73,000 rows.
    torsional, spin, dt, steps = 2.0e-3, 6.0, 1.0 / 240.0, 8
    builder = newton.ModelBuilder()
    builder.rigid_gap = 0.002
    builder.default_shape_cfg.friction_mode = newton.ShapeFrictionMode.SLIDING_TORSIONAL_ROLLING
    builder.default_shape_cfg.mu = 0.0
    builder.default_shape_cfg.mu_torsional = torsional
    builder.default_shape_cfg.mu_rolling = 1.0e-3
    builder.add_ground_plane()
    for ix in range(32):
        for iy in range(32):
            body = builder.add_body(xform=wp.transform(wp.vec3(0.16 * ix, 0.16 * iy, 0.01), wp.quat_identity()))
            for k in range(16):
                offset = wp.vec3(0.025 * (k % 4 - 1.5), 0.025 * (k // 4 - 1.5), 0.0)
                builder.add_shape_box(body, xform=wp.transform(offset, wp.quat_identity()), hx=0.01, hy=0.01, hz=0.01)
    model = builder.finalize(device=device)
    solver = SolverSteel(model, free_body_constraint_max=1 << 17, friction_anchor_beta=0.2)
    pipeline = newton.CollisionPipeline(model, broad_phase="sap", shape_pairs_max=1 << 18)
    contacts = pipeline.contacts()
    state_0, state_1 = model.state(), model.state()
    joint_qd = state_0.joint_qd.numpy()
    joint_qd[5::6] = spin
    state_0.joint_qd.assign(joint_qd)
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
    for _ in range(steps):
        pipeline.collide(state_0, contacts)
        solver.step(state_0, state_1, model.control(), contacts, dt)
        state_0, state_1 = state_1, state_0
    test.assertFalse(solver.constraint_overflow.numpy().any())
    live_rows = int(solver._mf_constraint_count.numpy()[0])
    row_type = solver._mf_row_type.numpy()[0, :live_rows]
    row_parent = solver._mf_row_parent.numpy()[0, :live_rows]
    for angular_type in (PGS_CONSTRAINT_TYPE_CONTACT_ROLLING, PGS_CONSTRAINT_TYPE_CONTACT_SPIN):
        test.assertTrue((row_parent[row_type == angular_type] >= 65536).any())
    # The spin row takes the whole patch's load; one anchor's load would barely slow the spin.
    loss = torsional * 9.81 * model.body_mass.numpy() / model.body_inertia.numpy()[:, 2, 2] * steps * dt
    np.testing.assert_allclose(state_0.body_qd.numpy()[:, 5], spin - loss, atol=0.25 * loss.min())


def test_cpu_free_body_capacity_past_the_cuda_index_limit(test, device):
    """Construct and step on CPU with a free-body capacity above the CUDA sweep's 8,388,608-row limit."""
    builder = newton.ModelBuilder()
    link = builder.add_link()
    builder.add_shape_sphere(link, radius=0.1)
    builder.add_articulation([builder.add_joint_revolute(-1, link, axis=(1.0, 0.0, 0.0))])
    model = builder.finalize(device=device)
    solver = SolverSteel(model, free_body_constraint_max=(1 << 23) + 1)
    state_0, state_1 = model.state(), model.state()
    for _ in range(3):
        solver.step(state_0, state_1, model.control(), None, 1.0 / 240.0)
        state_0, state_1 = state_1, state_0
    test.assertTrue(np.isfinite(state_0.joint_q.numpy()).all())


class TestSteelSweepSharedMemory(unittest.TestCase):
    pass


def test_dense_row_offsets_do_not_wrap_at_large_world_counts(test, device):
    """The sweep's dense row bases stay exact past 2**31 elements, where the old 32-bit products wrapped.

    ``jy_world_base`` and every integer declaration derived from it, directly or through another one, are taken
    from the generated sweep, including the pair cache, the velocity-limit passes, bisection friction and the
    Nesterov response update. Every dense J/Y read must index through one of them. They are evaluated at the first
    world counts that overflowed int32: the Hoberman flower at resolution 2 (921 rows x 360 DOFs, 6,477 worlds) and
    the SMPL-X humanoid (320 rows x 159 DOFs, 42,207 worlds). Each must have a 64-bit type.
    """
    from newton._src.solvers.steel.solver_steel import _get_pgs_solve_mf_gs_kernel  # noqa: PLC0415

    sweeps = (
        {"friction_mode": "fixed_normal", "pair_cache": True, "fuse_vel_limits": True, "has_drive_rows": True},
        {"friction_mode": "bisection"},
    )
    declaration = re.compile(
        r"^\s*((?:const )?(?:unsigned )?(?:long long|long|int|auto|size_t|u?int(?:32|64)_t)) (\w+) = ([^;]*);",
        re.MULTILINE,
    )
    for rows, dofs, world in ((921, 360, 6477), (320, 159, 42207)):
        base, declarations = None, []
        for options in sweeps:
            sweep = _get_pgs_solve_mf_gs_kernel(
                rows,
                512,
                dofs,
                wp.get_device(device).arch,
                has_dense_velocity_limit_rows=True,
                shared_metadata=True,
                nesterov_momentum=True,
                **options,
            )
            source = inspect.getclosurevars(sweep.func).nonlocals["pgs_solve_mf_gs_native"].native_snippet
            match = re.search(r"^\s*((?:const )?\w[\w ]*) jy_world_base = ([^;]*);", source, re.MULTILINE)
            test.assertIsNotNone(match)
            test.assertIn(base, (None, match.groups()))
            base = match.groups()
            # Follow the derived names to a fixed point; a value loaded from an array does not derive from its index.
            names, found = {"jy_world_base"}, []
            while True:
                new = [
                    d
                    for d in dict.fromkeys(declaration.findall(source))
                    if d not in found and set(re.findall(r"\w+", re.sub(r"\w+\.data\[[^\]]*\]", "", d[2]))) & names
                ]
                if not new:
                    break
                found += new
                names |= {name for _, name, _ in new}
            reads = re.findall(r"\b[JY]_world\.data\[([^\]]*)\]", source)
            test.assertTrue(reads)
            for index in reads:
                test.assertTrue(set(re.findall(r"\w+", index)) & names, index)
            declarations += [d for d in found if d not in declarations]

        row = rows - 3
        rows_by_name = {"i": row, "sib": row + 1, "parent_idx": row, "i_t1": row + 1, "i_t2": row + 2}
        lines = [
            "const int i = row, sib = row + 1, parent_idx = row, i_t1 = row + 1, i_t2 = row + 2;",
            f"{base[0]} jy_world_base = {base[1]};",
            'static_assert(sizeof(jy_world_base) == sizeof(long long), "jy_world_base formed in 32 bits");',
            "out.data[0] = jy_world_base;",
        ]
        # Nested scopes keep earlier declarations visible to the ones derived from them.
        for k, (declared_type, name, expression) in enumerate(declarations, 1):
            lines.append(
                f"{{ {declared_type} {name} = {expression}; "
                f'static_assert(sizeof({name}) == sizeof(long long), "{name} formed in 32 bits"); '
                f"out.data[{k}] = {name};"
            )
        lines.append("}" * len(declarations))
        values = _evaluate_native_snippet("\n".join(lines), world, row, len(declarations) + 1, device)

        jy_world_base = world * rows * dofs
        test.assertGreater(jy_world_base, 2**31 - 1)
        expected = [jy_world_base]
        for _, _, expression in declarations:
            terms = re.fullmatch(rf"jy_world_base \+ \(?(\w+)(?: \+ (\d+)\))? \* {dofs}", expression)
            test.assertIsNotNone(terms, expression)
            expected.append(jy_world_base + (rows_by_name[terms.group(1)] + int(terms.group(2) or 0)) * dofs)
        test.assertEqual(values, expected)


def _evaluate_native_snippet(snippet, world, row, count, device):
    """Run a native snippet that writes ``count`` int64 values to ``out`` given ``world`` and ``row``."""

    @wp.func_native(snippet)
    def snippet_native(world: int, row: int, out: wp.array[wp.int64]): ...

    def snippet_kernel(world: int, row: int, out: wp.array[wp.int64]):
        snippet_native(world, row, out)

    snippet_kernel.__name__ = f"native_snippet_{hashlib.sha1(snippet.encode()).hexdigest()[:12]}"
    snippet_kernel.__qualname__ = snippet_kernel.__name__
    kernel = wp.kernel(enable_backward=False, module="unique")(snippet_kernel)
    out = wp.zeros(count, dtype=wp.int64, device=device)
    wp.launch(kernel, dim=1, inputs=[world, row, out], device=device)
    return [int(value) for value in out.numpy()]


def _evaluate_native_index(expression, variable, value, device):
    """Evaluate a generated kernel's index expression with ``variable`` set to ``value`` in native code.

    The expression must have a 64-bit type: a wrapping ``int`` product is undefined, so its value alone proves nothing.
    """
    snippet = f"""
    const int {variable} = value;
    static_assert(sizeof({expression}) == sizeof(long long), "index formed in 32 bits");
    const long long index = {expression};
    out.data[0] = index;
    """

    @wp.func_native(snippet)
    def index_native(value: int, out: wp.array[wp.int64]): ...

    def index_kernel(value: int, out: wp.array[wp.int64]):
        index_native(value, out)

    index_kernel.__name__ = f"native_index_{hashlib.sha1(snippet.encode()).hexdigest()[:12]}"
    index_kernel.__qualname__ = index_kernel.__name__
    kernel = wp.kernel(enable_backward=False, module="unique")(index_kernel)
    out = wp.zeros(1, dtype=wp.int64, device=device)
    wp.launch(kernel, dim=1, inputs=[value, out], device=device)
    return int(out.numpy()[0])


def test_generated_block_offsets_do_not_wrap(test, device):
    """Per-block bases that the generated kernels form outside ``offset64`` stay exact past 2**31 elements.

    Each base is taken from the generated kernel source and evaluated at the first block index whose 32-bit
    product wraps: the free-body L^-1 base of the sparse contact projection (6 x 6 per articulation group)
    and the Nesterov momentum history of the matrix-free sweep (2 x (dense + free-body rows) per world).
    CUDA only: both bases index CUDA kernels, and the CPU compiler may widen the overflowing product.
    """
    from newton._src.solvers.steel.solver_steel import _get_pgs_solve_mf_gs_kernel  # noqa: PLC0415
    from newton._src.solvers.steel.sparse_contact import _get_sparse_contact_response_kernel  # noqa: PLC0415

    contact = _get_sparse_contact_response_kernel(8)
    source = inspect.getclosurevars(contact.func).nonlocals["project_native"].native_snippet
    match = re.search(r"factor_base = ([^;]*\b36\b[^;]*);", source)
    test.assertIsNotNone(match)
    group = 2**31 // 36 + 1
    test.assertEqual(_evaluate_native_index(match.group(1), "group", group, device), group * 36)

    dense_rows, free_body_rows = 128, 512
    sweep = _get_pgs_solve_mf_gs_kernel(
        dense_rows,
        free_body_rows,
        12,
        wp.get_device(device).arch,
        has_dense_velocity_limit_rows=False,
        shared_metadata=True,
        nesterov_momentum=True,
    )
    source = inspect.getclosurevars(sweep.func).nonlocals["pgs_solve_mf_gs_native"].native_snippet
    match = re.search(r"&momentum_scratch\.data\[(.*)\];", source)
    test.assertIsNotNone(match)
    stride = 2 * (dense_rows + free_body_rows)
    world = 2**31 // stride + 1
    test.assertEqual(_evaluate_native_index(match.group(1), "world", world, device), world * stride)


def test_capacity_past_the_32_bit_index_range_fails_at_construction(test, device):
    """A capacity whose 32-bit indexed rows pass 2**31 elements raises before any row buffer is allocated."""
    model = _box_on_ground(device)
    rows = 2**31 // 6 + 1  # 6-wide rows of one world past 2**31 - 1 elements
    with test.assertRaisesRegex(
        ValueError, r"propagation row Jacobians.*not even one world.*propagation_constraint_max"
    ):
        SolverSteel(model, articulated_contact_response="propagation", propagation_constraint_max=rows)
    SolverSteel(model)
    # The CUDA sweep takes at most 2**23 free-body rows per world, so the free-body rows pass 2**31 across worlds.
    free_rows = 1 << 23
    worlds = 2**31 // (6 * free_rows) + 1
    model = _box_on_ground(device, worlds=worlds)
    with test.assertRaisesRegex(
        ValueError, rf"free-body row Jacobians.*at most {worlds - 1} worlds fit.*free_body_constraint_max"
    ):
        SolverSteel(model, free_body_constraint_max=free_rows)


class TestSteelIndexRange(unittest.TestCase):
    def test_int32_index_guard_bounds_worlds_by_capacity(self):
        """The guard admits the last world count whose 32-bit indexed buffers fit and rejects the next one.

        The bounds follow from the per-world widths of the buffers: the DOF map of the largest world, 6-wide
        free-body and propagation rows and 12-int colored unit records. The 64-bit dense J/Y blocks of large scenes are not bounded by it.
        """
        from newton._src.solvers.steel.solver_steel import _check_int32_index_range  # noqa: PLC0415

        limit = 2**31 - 1
        cases = (
            ("per-world DOF maps", "the DOFs per world", 4096, {"world_dofs": 4096}),
            ("free-body row Jacobians", "free_body_constraint_max", 512 * 6, {"free_body_rows": 512}),
            ("propagation row Jacobians", "propagation_constraint_max", 544 * 6, {"propagation_rows": 544}),
            (
                "colored-sweep unit records",
                "propagation_constraint_max",
                544 * 12,
                {"propagation_rows": 544, "colored": True},
            ),
        )
        for buffer, option, per_world, case_sizes in cases:
            fit = limit // per_world
            sizes = {"dense_rows": 32, "world_dofs": 6, **case_sizes}
            _check_int32_index_range(worlds=fit, **sizes)
            with self.assertRaisesRegex(ValueError, rf"{buffer}.*at most {fit:,} worlds fit.*{option}"):
                _check_int32_index_range(worlds=fit + 1, **sizes)
        # SMPL-X (320 rows x 159 DOFs) at 65,536 worlds and the resolution-2 flower (921 x 360) at 8,192 worlds.
        for worlds, rows, dofs in ((65536, 320, 159), (8192, 921, 360)):
            _check_int32_index_range(worlds=worlds, dense_rows=rows, world_dofs=dofs, dense_group_articulations=worlds)


add_function_test(
    TestSteelSweepSharedMemory,
    "test_free_body_capacity_past_sweep_shared_memory",
    test_free_body_capacity_past_sweep_shared_memory,
    devices=get_cuda_test_devices(),
)
add_function_test(
    TestSteelSweepSharedMemory,
    "test_sweep_shared_memory_fits_static_limit",
    test_sweep_shared_memory_fits_static_limit,
    devices=get_cuda_test_devices(),
)
add_function_test(
    TestSteelSweepSharedMemory,
    "test_free_body_rows_past_16_bit_parent_index",
    test_free_body_rows_past_16_bit_parent_index,
    devices=get_cuda_test_devices(),
)
add_function_test(
    TestSteelSweepSharedMemory,
    "test_free_body_angular_rows_past_16_bit_parent_index",
    test_free_body_angular_rows_past_16_bit_parent_index,
    devices=get_cuda_test_devices(),
)
add_function_test(
    TestSteelSweepSharedMemory,
    "test_cpu_free_body_capacity_past_the_cuda_index_limit",
    test_cpu_free_body_capacity_past_the_cuda_index_limit,
    devices=["cpu"],
)
add_function_test(
    TestSteelIndexRange,
    "test_dense_row_offsets_do_not_wrap_at_large_world_counts",
    test_dense_row_offsets_do_not_wrap_at_large_world_counts,
    devices=get_test_devices(),
)
add_function_test(
    TestSteelIndexRange,
    "test_generated_block_offsets_do_not_wrap",
    test_generated_block_offsets_do_not_wrap,
    devices=get_cuda_test_devices(),
)
add_function_test(
    TestSteelIndexRange,
    "test_capacity_past_the_32_bit_index_range_fails_at_construction",
    test_capacity_past_the_32_bit_index_range_fails_at_construction,
    devices=get_cuda_test_devices(),
)


if __name__ == "__main__":
    unittest.main()
