# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check packed tendon material projection with current guide routes."""

import sys
import unittest
from functools import partial
from itertools import product

import numpy as np
import warp as wp

import newton
from newton._src.solvers.tendon_material import TendonMaterialStatus
from newton._src.solvers.tendon_material_rigidity import RigidityLaw
from newton._src.solvers.tendon_material_state import (
    _accept_material_candidate,
    _create_tendon_material_workspace,
    _project_tendon_material,
    _TendonMaterialWorkspace,
)
from newton.tests.test_tendon_capstan import (
    _check_coincident_bypass,
    _route_material_length,
    build_explicit_inactive_dynamic_route,
    build_stiff_pinhole_capstan,
)
from newton.tests.test_tendon_capstan import (
    test_dynamic_route_signed_arc_inventory as _check_dynamic_route_signed_arc_inventory,
)
from newton.tests.test_tendon_capstan import (
    test_routed_damping_during_pull_and_slide as _check_routed_damping,
)
from newton.tests.test_tendon_capstan import (
    test_xpbd_tendon_observables_after_rebound as _check_rebound,
)
from newton.tests.test_tendon_material_direct import _reference_taut
from newton.tests.unittest_utils import NewtonTestCase, add_function_test, get_test_devices


@wp.kernel(enable_backward=False)
def _project_routes(
    workspace: _TendonMaterialWorkspace,
    starts: wp.array[int],
    kinds: wp.array[int],
    guide_active: wp.array[bool],
    guide_active_step: wp.array[bool],
    cone_l: wp.array[int],
    cone_r: wp.array[int],
    caps: wp.array[float],
    segment_active: wp.array[int],
    rolling_l: wp.array[float],
    rolling_r: wp.array[float],
    rolling: int,
    pinhole: int,
    stretch: wp.array[float],
    transfer: wp.array[float],
    accepted: wp.array[bool],
    law: RigidityLaw,
):
    tendon = wp.tid()
    accepted[tendon] = _project_tendon_material(
        workspace,
        tendon,
        starts[tendon],
        starts[tendon + 1],
        starts[tendon] - tendon,
        starts[tendon + 1] - tendon - 1,
        kinds,
        guide_active,
        guide_active_step,
        cone_l,
        cone_r,
        caps,
        segment_active,
        rolling_l,
        rolling_r,
        rolling,
        pinhole,
        stretch,
        transfer,
        law,
    )


class _MaterialFixture:
    """Project real solver arrays at prescribed, frozen material trials."""

    def __init__(self, device, kinds, *, copies=1):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        for copy in range(copies):
            guides = []
            for i, kind in enumerate(kinds):
                guides.append(
                    newton.TendonGuide(
                        body=-1,
                        offset=(float(copy), 0.0, float(i)),
                        guide_type=kind,
                        axis=(0.0, 1.0, 0.0),
                        radius=0.1 if kind == newton.TendonGuideType.ROLLER else 0.0,
                        wrap_split_count=0 if kind == newton.TendonGuideType.ROLLER else None,
                        mu=0.3,
                        material_length=0.1 if i else -1.0,
                    )
                )
            builder.add_tendon(guides, compliance=0.01)
        self.model = builder.finalize(device=device)
        self.solver = newton.solvers.SolverXPBD(self.model, iterations=1)
        self.workspace = _create_tendon_material_workspace(self.model)
        self.transfer = wp.full(self.model.tendon_guide_count, -77.0, dtype=float, device=device)
        self.accepted = wp.zeros(copies, dtype=bool, device=device)
        self.law = RigidityLaw()
        # A binding compliance floor gives the routing tests a simple analytical reference.
        self.law.ea = 1.0e6
        self.law.floor = 0.001
        self.law.length = self.solver.tendon_segment_length
        self.law.damping = wp.zeros(self.model.tendon_segment_count, dtype=wp.vec4, device=device)
        solver = self.solver
        solver.tendon_segment_length.fill_(0.1)
        solver.tendon_segment_active.fill_(1)
        solver.tendon_segment_damping_tension.zero_()
        solver.tendon_segment_rolling_delta_l.zero_()
        solver.tendon_segment_rolling_delta_r.zero_()
        solver.tendon_guide_active.fill_(True)
        solver.tendon_guide_cap_ratio.fill_(2.0)
        n = len(kinds) - 1
        cone_l = np.full(copies * (n + 1), -1, dtype=np.int32)
        cone_r = cone_l.copy()
        for copy in range(copies):
            for guide in range(1, n):
                if kinds[guide] != newton.TendonGuideType.ANCHOR:
                    cone_l[copy * (n + 1) + guide] = copy * n + guide - 1
                    cone_r[copy * (n + 1) + guide] = copy * n + guide
        solver.tendon_guide_cone_seg_l.assign(cone_l)
        solver.tendon_guide_cone_seg_r.assign(cone_r)

    def set_extension(self, extension):
        self.solver.tendon_segment_stretch.assign(np.asarray(extension, dtype=np.float32))

    def set_motion(self, differential, common=0.0):
        self.solver.tendon_segment_rolling_delta_l.assign(np.array([0.0, common - differential], dtype=np.float32))
        self.solver.tendon_segment_rolling_delta_r.assign(np.array([common + differential, 0.0], dtype=np.float32))

    def launch(self, *, rolling=True, pinhole=True):
        model, solver = self.model, self.solver
        wp.launch(
            _project_routes,
            dim=model.tendon_count,
            inputs=[
                self.workspace,
                model.tendon_start,
                model.tendon_guide_type,
                solver.tendon_guide_active,
                solver.tendon_guide_active_step,
                solver.tendon_guide_cone_seg_l,
                solver.tendon_guide_cone_seg_r,
                solver.tendon_guide_cap_ratio,
                solver.tendon_segment_active,
                solver.tendon_segment_rolling_delta_l,
                solver.tendon_segment_rolling_delta_r,
                int(rolling),
                int(pinhole),
                solver.tendon_segment_stretch,
                self.transfer,
                self.accepted,
                self.law,
            ],
            device=model.device,
        )


def test_rigidity_direct_friction_and_damping(test, device, floored=False):
    """Recover prescribed slip in both directions, a sticking guide, and saturated damping."""
    anchor, pin, roller = newton.TendonGuideType.ANCHOR, newton.TendonGuideType.PINHOLE, newton.TendonGuideType.ROLLER
    f = _MaterialFixture(device, [anchor, pin, roller, pin, roller, anchor])
    law = f.law
    law.ea = 110.0
    # Straddle the compliance floor within the same sliding block.
    law.floor = 0.007 if floored else 0.0
    law.length = f.solver.tendon_segment_length
    rest = np.array([0.62, 0.96, 0.42, 1.3, 0.76])
    total = np.array([20.0, 10.0, 15.0, 30.0, 20.0])
    slope = np.full(5, 100.0)
    low = np.array([-1.0, -3.0, -3.0, -4.0, -1.0])
    high = np.array([2.0, 3.0, 5.0, 2.0, 3.0])
    raw_damping = np.array([4.0, -1.0, 3.0, -6.0, 1.0])
    extension = np.maximum(rest / law.ea, law.floor) * (total - np.clip(raw_damping, low, high))
    length = rest + extension
    start = extension / rest - raw_damping / slope
    law.length.assign(length.astype(np.float32))
    law.damping = wp.array(np.stack([start, slope, low, high], axis=-1), dtype=wp.vec4, device=device)
    f.solver.tendon_guide_cap_ratio.assign(np.array([1, 2, 2, 2, 1.5, 1], dtype=np.float32))
    flux = np.array([0.0, 0.04, 0.0, -0.025, 0.02, 0.0])
    trial = extension + np.diff(flux)
    for warm in (False, True):
        f.set_extension(trial)
        f.launch()
        test.assertTrue(f.accepted.numpy()[0])
        test.assertEqual(
            f.workspace.status.numpy()[0], TendonMaterialStatus.WARM if warm else TendonMaterialStatus.COLD
        )
        actual = f.solver.tendon_segment_stretch.numpy().astype(np.float64)
        np.testing.assert_allclose(f.transfer.numpy(), flux, atol=2e-7)
        np.testing.assert_allclose(actual, extension, atol=2e-7)
        np.testing.assert_allclose(
            actual / np.maximum((length - actual) / law.ea, law.floor)
            + np.clip(slope * (actual / (length - actual) - start), low, high),
            total,
            atol=2e-5,
        )
    if wp.get_device(device).is_cuda:
        f.set_extension(trial)
        with wp.ScopedCapture(device=device) as cap:
            f.launch()
        f.workspace.valid.zero_()
        f.set_extension(trial)
        wp.capture_launch(cap.graph)
        test.assertTrue(f.accepted.numpy()[0])
        np.testing.assert_allclose(f.transfer.numpy(), flux, atol=2e-7)


def test_rigidity_direct_mixed_sliding_blocks(test, device):
    """Recover prescribed positive, negative, and sticking transfers after load reversals."""
    anchor, pin = newton.TendonGuideType.ANCHOR, newton.TendonGuideType.PINHOLE
    n, copies = 16, 48
    fixture = _MaterialFixture(device, [anchor] + [pin] * (n - 1) + [anchor], copies=copies)
    law = fixture.law
    law.ea, law.floor = 1500.0, 0.0
    rng = np.random.default_rng(5900)
    material = rng.uniform(0.02, 1.8, (copies, n))
    caps = rng.uniform(1.01, 1.45, (copies, n - 1)).astype(np.float32)
    faces = rng.integers(-1, 2, (copies, n - 1))
    cap = np.pad(caps, ((0, 0), (1, 1)), constant_values=1)
    fixture.solver.tendon_guide_cap_ratio.assign(cap.ravel())
    for direction in (1, 1, -1, -1):
        t = np.empty_like(material)
        t[:, 0] = np.geomspace(1.0, 1000.0, copies)
        t[:, 1:] = t[:, :1] * np.cumprod(caps.astype(float) ** (-direction * faces), axis=1)
        viscous = 0.03 * t * np.sin(np.arange(n))
        bound = 0.02 * t
        strain = (t - np.clip(viscous, -bound, bound)) / law.ea
        x = material * strain
        length = material + x
        slope = 600.0
        d = np.stack((strain - viscous / slope, np.full_like(t, slope), -bound, bound), axis=-1)
        law.length.assign(length.ravel().astype(np.float32))
        law.damping.assign(d.reshape(-1, 4).astype(np.float32))
        flow = np.pad(direction * faces * 0.15 * np.minimum(x[:, :-1], x[:, 1:]), ((0, 0), (1, 1)))
        fixture.set_extension((x + np.diff(flow, axis=1)).ravel())
        fixture.launch()
        np.testing.assert_array_equal(fixture.accepted.numpy(), True)
        actual = fixture.solver.tendon_segment_stretch.numpy().reshape(copies, n).astype(float)
        np.testing.assert_allclose(actual, x, rtol=3e-6, atol=1e-8)
        np.testing.assert_allclose(fixture.transfer.numpy().reshape(copies, n + 1), flow, rtol=2e-5, atol=1e-7)
        actual_strain = actual / (length - actual)
        actual_force = law.ea * actual_strain + np.clip(slope * (actual_strain - d[:, :, 0]), -bound, bound)
        np.testing.assert_allclose(actual_force, t, rtol=4e-6, atol=1e-5)


def test_uniform_tendon_pull_and_slide(test, device):
    """A guide changes the material split, not the tension required for a given strain rate."""
    dt = 0.01
    models = []
    for split in (False, True):
        b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        left = b.add_body(mass=1.0e5, inertia=wp.mat33(np.eye(3)))
        right = b.add_body(xform=wp.transform(p=(2.0, 0.0, 0.0)), mass=1.0e5, inertia=wp.mat33(np.eye(3)))
        guides = [newton.TendonGuide(body=left)]
        if split:
            guides.append(
                newton.TendonGuide(
                    body=-1,
                    offset=(0.5, 0.0, 0.0),
                    guide_type=newton.TendonGuideType.PINHOLE,
                    mu=0.4,
                    material_length=0.4,
                )
            )
        guides.append(newton.TendonGuide(body=right, material_length=1.2 if split else 1.6))
        b.add_tendon(guides, compliance=0.05, damping=3.2)
        b.color()
        models.append(b.finalize(device=device))
    for model, cls, direct, sliding in product(
        models, (newton.solvers.SolverXPBD, newton.solvers.SolverVBD), (False, True), (False, True)
    ):
        with test.subTest(segments=model.tendon_segment_count, solver=cls.__name__, direct=direct, sliding=sliding):
            solver = cls(model, iterations=8, tendon_material_direct=direct, tendon_settle_tol=1e-5)
            a, b = model.state(), model.state()
            v = a.body_qd.numpy()
            v[:, 0] = [0.5 if sliding else 0.0, 0.5]
            a.body_qd.assign(v)
            solver.step(a, b, model.control(), None, dt)
            if direct:
                solver.check_tendon_material(b)
                test.assertEqual(solver.tendon_cone_sweep_count.numpy()[0], 0)
            # Total rest is 1.6 m, preload is 25% strain, and the pull adds 0.5 m/s.
            rate = 0.0 if sliding else 0.5 / 1.6
            np.testing.assert_allclose(solver.tendon_segment_damping_tension.numpy(), 3.2 * rate, atol=1e-3)
            np.testing.assert_allclose(
                solver.tendon_segment_material_tension.numpy(), (0.25 + dt * rate) / 0.05, atol=2e-4
            )
            if sliding and model.tendon_segment_count == 2:
                test.assertLess(b.tendon_segment_material_length.numpy()[0], 0.399)


def test_uniform_material_notification(test, device):
    """In-place and replacement material edits take effect on the next step."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    tip = builder.add_body(xform=wp.transform(p=(2.0, 0.0, 0.0)), mass=1e5, inertia=wp.mat33(np.eye(3)))
    builder.add_tendon(
        [newton.TendonGuide(body=-1), newton.TendonGuide(body=tip, material_length=1.6)], compliance=0.05
    )
    builder.color()
    model = builder.finalize(device=device)
    for cls, direct, replace in product(
        (newton.solvers.SolverXPBD, newton.solvers.SolverVBD), (False, True), (False, True)
    ):
        with test.subTest(solver=cls.__name__, direct=direct, replace=replace):
            model.tendon_compliance.fill_(0.05)
            model.tendon_damping.fill_(6.4)
            solver = cls(model, iterations=4, tendon_material_direct=direct)
            for name, value in (("tendon_compliance", 0.025), ("tendon_damping", 12.8)):
                if replace:
                    setattr(model, name, wp.array([value], dtype=float, device=device))
                else:
                    getattr(model, name).fill_(value)
            solver.notify_model_changed(newton.ModelFlags.TENDON_PROPERTIES)
            a, b = model.state(), model.state()
            a.body_qd.assign(np.array([[0.5, 0, 0, 0, 0, 0]], dtype=np.float32))
            solver.step(a, b, model.control(), None, 0.01)
            if direct:
                solver.check_tendon_material(b)
            # At 0.01 s: strain = (2.005 - 1.6) / 1.6; strain rate = 0.5 / 1.6.
            np.testing.assert_allclose(solver.tendon_segment_material_tension.numpy(), [10.125], atol=2e-4)
            np.testing.assert_allclose(solver.tendon_segment_damping_tension.numpy(), [4.0], atol=1e-3)

    for name in ("tendon_compliance", "tendon_damping"):
        original = getattr(model, name)
        for values, message in (([], name), ([float("nan")], name.removeprefix("tendon_"))):
            with test.subTest(name=name, values=values), test.assertRaisesRegex(ValueError, message):
                setattr(model, name, wp.array(values, dtype=float, device=device))
                solver.notify_model_changed(newton.ModelFlags.TENDON_PROPERTIES)
        with test.subTest(name=name), test.assertRaisesRegex(ValueError, "float32"):
            setattr(model, name, wp.array([1.0], dtype=wp.float64, device=device))
            solver.notify_model_changed(newton.ModelFlags.TENDON_PROPERTIES)
        setattr(model, name, original)


def test_large_segment_compliance(test, device):
    """Reject overflowing compliance and check that a very soft tendon still applies damping."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    tip = builder.add_body(xform=wp.transform(p=(20.0, 0.0, 0.0)), mass=1.0, inertia=wp.mat33(np.eye(3)))
    builder.add_tendon(
        [newton.TendonGuide(body=-1), newton.TendonGuide(body=tip, material_length=4.0)], compliance=1e38
    )
    builder.color()
    model = builder.finalize(device=device)
    for cls in (newton.solvers.SolverXPBD, newton.solvers.SolverVBD):
        model.tendon_damping.fill_(0.0)
        model.tendon_compliance.fill_(1e38)
        with test.assertRaisesRegex(ValueError, "available material length"):
            cls(model)
        model.tendon_compliance.fill_(4e37)
        solver = cls(model, iterations=2)
        state = model.state()
        solver.step(model.state(), state, None, None, 1 / 60)
        test.assertTrue(np.isfinite(state.body_q.numpy()).all())
        # A 16 m extension on 4 m of material has strain 4, so T = 4 / (4e37).
        np.testing.assert_allclose(solver.tendon_segment_material_tension.numpy(), 1e-37, atol=1e-42, rtol=0)

        model.tendon_damping.fill_(1.0)
        solver.notify_model_changed(newton.ModelFlags.TENDON_PROPERTIES)
        moving = model.state()
        moving.body_qd.fill_(wp.spatial_vector(1.0, 0.0, 0.0, 0.0, 0.0, 0.0))
        dt = 1 / 60
        solver.step(moving, state, None, None, dt)
        # At 1 m/s the strain rate is 1/4 per second: damping exerts 0.25 N on the 1 kg tip.
        test.assertAlmostEqual(state.body_qd.numpy()[0, 0], 1.0 - 0.25 * dt, delta=0.001)

        model.tendon_compliance.fill_(1e38)
        with test.assertRaisesRegex(ValueError, "available material length"):
            solver.notify_model_changed(newton.ModelFlags.TENDON_PROPERTIES)


def test_uniform_zero_compliance(test, device):
    """Implicit and explicit zero compliance give the same inextensible constraint."""

    def model_for(material):
        b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        body = b.add_body(xform=wp.transform(p=(1.0, 0.0, 0.0)), mass=1.0, inertia=wp.mat33(np.eye(3)))
        b.add_tendon([newton.TendonGuide(body=-1), newton.TendonGuide(body=body, material_length=1.0)], **material)
        b.color()
        return b.finalize(device=device)

    for material in ({"damping": 3.0}, {"compliance": 0.0, "damping": 3.0}):
        with test.assertRaisesRegex(ValueError, "damping requires positive tendon compliance"):
            model_for(material)

    for cls, direct in product((newton.solvers.SolverXPBD, newton.solvers.SolverVBD), (False, True)):
        reference = None
        for material in ({}, {"compliance": 0.0}):
            model = model_for(material)
            solver = cls(model, iterations=8, tendon_material_direct=direct)
            a, b = model.state(), model.state()
            a.body_qd.assign(np.array([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32))
            solver.step(a, b, model.control(), None, 0.01)
            if direct:
                solver.check_tendon_material(b)
            np.testing.assert_array_equal(solver.tendon_segment_damping_tension.numpy(), [0.0])
            result = [b.body_q.numpy(), b.body_qd.numpy(), solver.tendon_segment_material_tension.numpy()]
            test.assertGreater(result[-1][0], 0.0)
            if reference is None:
                reference = result
            else:
                for actual, expected in zip(result, reference, strict=True):
                    np.testing.assert_array_equal(actual, expected)

        model.tendon_damping.fill_(3.0)
        with test.assertRaisesRegex(ValueError, "damping requires positive tendon compliance"):
            solver.notify_model_changed(newton.ModelFlags.TENDON_PROPERTIES)


@wp.kernel(enable_backward=False)
def _check_published_pair(
    workspace: _TendonMaterialWorkspace,
    starts: wp.array[int],
    law: RigidityLaw,
    active: wp.array[int],
    stretch: wp.array[float],
    prepared_stretch: wp.array[float],
    zero: wp.array[float],
    other_rates: wp.array[wp.vec2],
    cap: wp.array[float],
    cone_l: wp.array[int],
    cone_r: wp.array[int],
    transfer: wp.array[float],
    accepted: wp.array[bool],
):
    accepted[0] = _accept_material_candidate(
        workspace,
        0,
        starts[0],
        starts[1],
        law,
        active,
        stretch,
        prepared_stretch,
        zero,
        zero,
        other_rates,
        zero,
        cap,
        cone_l,
        cone_r,
        transfer,
        0.002,
        0.0,
        1.0e-6,
        0.0,
    )


def test_material_candidate_rollback(test, device):
    """A candidate outside the capstan cone must leave sweeps their original stretch and zero transfer."""
    anchor = newton.TendonGuideType.ANCHOR
    f = _MaterialFixture(device, [anchor, newton.TendonGuideType.PINHOLE, anchor])
    s = f.solver
    f.law.ea = 100.0
    f.law.floor = 0.0
    f.law.length = s.tendon_segment_length
    f.law.length.fill_(1.0)
    s.tendon_segment_material_length.fill_(0.9)
    f.workspace.next_guide.assign([1, -1])
    # The prepared stretch can retain more precision than subtracting the rounded rest length.
    original = np.full(2, 0.1, dtype=np.float32)
    prepared = wp.array(original, dtype=float, device=device)
    zero = wp.zeros(2, dtype=float, device=device)
    rates = wp.zeros(2, dtype=wp.vec2, device=device)
    for slip in (0.0, -0.07):
        with test.subTest(slip=slip):
            # Moving 7 cm to the right changes the tensions from 11:11 N to 20:3 N, outside the 2:1 cone.
            f.set_extension(original + np.array([-slip, slip]))
            f.transfer.assign([0.0, slip, 0.0])
            wp.launch(
                _check_published_pair,
                dim=1,
                device=device,
                inputs=[
                    f.workspace,
                    f.model.tendon_start,
                    f.law,
                    s.tendon_segment_active,
                    s.tendon_segment_stretch,
                    prepared,
                    zero,
                    rates,
                    s.tendon_guide_cap_ratio,
                    s.tendon_guide_cone_seg_l,
                    s.tendon_guide_cone_seg_r,
                    f.transfer,
                    f.accepted,
                ],
            )
            test.assertEqual(bool(f.accepted.numpy()[0]), slip == 0.0)
            if slip != 0.0:
                test.assertEqual(f.workspace.status.numpy()[0], TendonMaterialStatus.SWEEPS_REQUIRED)
                test.assertEqual(f.workspace.failed_component.numpy()[0], 0)
            np.testing.assert_array_equal(s.tendon_segment_stretch.numpy(), original)
            np.testing.assert_array_equal(f.transfer.numpy(), [0.0, 0.0, 0.0])


def _damped_pinhole_model(device, damping):
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    tip = builder.add_body(mass=1.0e8, inertia=wp.mat33(np.eye(3) * 1.0e8))
    # Start at breakaway (5 N and 10 N across a 2:1 capstan); pulling the tip adds viscous tension.
    builder.add_tendon(
        [
            newton.TendonGuide(body=-1),
            newton.TendonGuide(
                body=-1,
                guide_type=newton.TendonGuideType.PINHOLE,
                offset=(0.0, 0.525, 0.0),
                mu=np.log(2.0) / (np.pi / 2.0),
                material_length=0.5,
            ),
            newton.TendonGuide(body=tip, offset=(0.66, 0.525, 0.0), material_length=0.6),
        ],
        compliance=0.01,
        damping=damping,
    )
    builder.color()
    return builder.finalize(device=device)


def test_settled_pinhole_transfer(test, device):
    """Extra sweeps at a sliding guide must not record transfer without moving material."""
    model = _damped_pinhole_model(device, damping=100.0)
    for cls in (newton.solvers.SolverXPBD, newton.solvers.SolverVBD):
        for budget in (16, 256, 1024):
            with test.subTest(solver=cls.__name__, sweeps=budget):
                solver = cls(model, iterations=1, tendon_settle_tol=0.0, tendon_max_sweeps=budget)
                a, b = model.state(), model.state()
                a.body_qd.assign(np.array([[0.1, 0, 0, 0, 0, 0]], dtype=np.float32))
                solver.step(a, b, model.control(), None, 0.002)
                moved = float(b.tendon_segment_material_length.numpy()[0]) - 0.5
                recorded = float(solver._tendon_guide_material_transfer.numpy()[1])
                test.assertLess(moved, -1.0e-5)
                test.assertEqual(solver.tendon_cone_sweep_count.numpy()[0], budget)
                test.assertAlmostEqual(recorded, moved, delta=0.5 * np.spacing(np.float32(0.5)))


def test_damped_pinhole_matches_sweeps(test, device):
    """Compare the final damped material and tensions whether direct accepts or retries."""
    damping, dt = 100.0, 0.002
    model = _damped_pinhole_model(device, damping)
    for cls, speed in product((newton.solvers.SolverXPBD, newton.solvers.SolverVBD), (0.02, 0.05, 0.1, 0.5, 0.59)):
        with test.subTest(solver=cls.__name__, speed=speed):
            results = []
            damping_atol = 1.0e-7
            for direct in (False, True):
                solver = cls(model, iterations=1, tendon_material_direct=direct, tendon_settle_tol=0.0)
                a, b = model.state(), model.state()
                a.body_qd.assign(np.array([[speed, 0, 0, 0, 0, 0]], dtype=np.float32))
                solver.step(a, b, model.control(), None, dt)
                if direct:
                    solver.check_tendon_material(b)
                    if solver._tendon_material_workspace.status.numpy()[0] > 0:
                        # Independently rounded strains enter the damping tension as damping * strain change / dt.
                        damping_atol = 2.0 * np.finfo(np.float32).eps * damping / dt
                results.append(
                    (
                        b.tendon_segment_material_length.numpy(),
                        solver._tendon_guide_material_transfer.numpy(),
                        solver.tendon_segment_material_tension.numpy(),
                        solver.tendon_segment_damping_tension.numpy(),
                    )
                )
            for actual, expected in zip(results[1][:3], results[0][:3], strict=True):
                np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=1e-7)
            np.testing.assert_allclose(results[1][3], results[0][3], rtol=2e-5, atol=damping_atol)


def test_rigidity_direct_long_route_retry(test, device):
    """The oversized-route fallback must use the same EA, friction, and damping as sweeps."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    end = builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)))
    guides = [newton.TendonGuide(body=-1)]
    for i in range(1, 34):
        last = i == 33
        guides.append(
            newton.TendonGuide(
                body=end if last else -1,
                offset=(0.1 * i, 0.02 * (i % 2), 0.0),
                guide_type=newton.TendonGuideType.ANCHOR if last else newton.TendonGuideType.PINHOLE,
                material_length=0.095 if last else 0.1,
                mu=0.35,
            )
        )
    builder.add_tendon(guides, compliance=1 / 60.0, damping=0.06)
    builder.color()
    model = builder.finalize(device=device)
    for cls in (newton.solvers.SolverXPBD, newton.solvers.SolverVBD):
        reference = None
        for direct in (False, True):
            solver = cls(model, iterations=2, tendon_max_sweeps=4, tendon_material_direct=direct)
            a, b, control = model.state(), model.state(), model.control()
            a.body_qd.assign(np.array([[0.5, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32))
            solver.step(a, b, control, None, 0.002)
            solver.check_tendon_material(b)
            values = [
                v.numpy().copy()
                for v in (
                    b.tendon_segment_material_length,
                    solver.tendon_segment_material_tension,
                    solver.tendon_segment_damping_tension,
                    b.body_qd,
                )
            ]
            test.assertGreater(np.max(values[1]), 1.0)
            test.assertGreater(np.max(np.abs(values[2])), 1.0e-5)
            if direct:
                test.assertEqual(
                    solver._tendon_material_workspace.status.numpy()[0], TendonMaterialStatus.SWEEPS_REQUIRED
                )
                test.assertGreater(solver.tendon_cone_sweep_count.numpy()[0], 0)
                for actual, expected in zip(values, reference, strict=True):
                    np.testing.assert_allclose(actual, expected, atol=1e-6)
            else:
                reference = values


def test_rigidity_direct_damped_unloading(test, device):
    """Redistribute to the signed-damping zero-force boundary without unnecessary slip."""
    anchor, pin = newton.TendonGuideType.ANCHOR, newton.TendonGuideType.PINHOLE
    f = _MaterialFixture(device, [anchor, pin, anchor])
    f.law.ea = 100.0
    f.law.length = f.solver.tendon_segment_length
    f.law.length.fill_(1.02)
    f.law.damping = wp.array([[0.2, 100.0, -2.0, 0.0]] * 2, dtype=wp.vec4, device=device)
    f.solver.tendon_guide_cap_ratio.fill_(2.0)
    for trial, expected, status in (
        ([0.01, 0.01], [0.01, 0.01], TendonMaterialStatus.SLACK_UNCHANGED),
        ([0.05, -0.02], [0.02, 0.01], TendonMaterialStatus.SLACK_REDISTRIBUTED),
    ):
        f.set_extension(trial)
        f.launch()
        test.assertTrue(f.accepted.numpy()[0])
        test.assertEqual(f.workspace.status.numpy()[0], status)
        np.testing.assert_allclose(f.solver.tendon_segment_stretch.numpy(), expected, atol=2e-7)


def test_rolling_trial_and_slide(test, device):
    """Project both slip directions after full rolling and signed arc exchange."""
    a, r = newton.TendonGuideType.ANCHOR, newton.TendonGuideType.ROLLER
    fixture = _MaterialFixture(device, [a, r, a])
    for differential, common in ((0.001, 0.0), (-0.008, 0.0), (0.008, 0.0), (0.11, 0.0), (0.001, 0.0005)):
        with test.subTest(differential=differential, common=common):
            initial = np.array([0.01, 0.01])
            fixture.set_extension(initial)
            fixture.set_motion(differential, common)
            fixture.launch()
            test.assertTrue(fixture.accepted.numpy()[0])
            trial = initial - common + np.array([-differential, differential])
            expected, _ = _reference_taut(trial, [0.001, 0.001], [2.0])
            result = fixture.solver.tendon_segment_stretch.numpy()
            np.testing.assert_allclose(result, expected, atol=1.0e-8, rtol=0)
            test.assertAlmostEqual(float(result.sum()), float(initial.sum() - 2.0 * common), delta=2.0e-8)
            transfer = fixture.transfer.numpy()
            test.assertAlmostEqual(float(transfer[1]), float(trial[0] - expected[0]), delta=1.0e-8)
            np.testing.assert_array_equal(transfer[[0, 2]], 0.0)

    # Route activation already apportions the material for this roller.
    fixture.solver.tendon_guide_active_step.assign([True, False, True])
    fixture.set_extension([0.01, 0.01])
    fixture.set_motion(0.008, 0.001)
    fixture.launch()
    test.assertTrue(fixture.accepted.numpy()[0])
    np.testing.assert_allclose(fixture.solver.tendon_segment_stretch.numpy(), 0.01, atol=1.0e-8)
    test.assertEqual(fixture.transfer.numpy()[1], 0.0)


def test_damped_pinhole_and_disabled_connections(test, device):
    """Project total linear-law tension and honor disabled material connections."""
    a, p = newton.TendonGuideType.ANCHOR, newton.TendonGuideType.PINHOLE
    fixture = _MaterialFixture(device, [a, p, a])
    initial = np.array([0.008, 0.004])
    # With equal elastic tensions after slip, the prescribed bounds add 3 N and subtract 1 N.
    damping = np.array([3.0, -1.0], dtype=np.float32)
    fixture.law.damping.assign(np.column_stack((np.zeros((2, 2)), damping, damping)).astype(np.float32))
    fixture.set_extension(initial)
    fixture.launch()
    effective, _ = _reference_taut(initial + 0.001 * damping, [0.001, 0.001], [2.0])
    np.testing.assert_allclose(fixture.solver.tendon_segment_stretch.numpy(), effective - 0.001 * damping, atol=1.0e-9)
    fixture.set_extension(initial)
    fixture.launch(pinhole=False)
    test.assertTrue(fixture.accepted.numpy()[0])
    np.testing.assert_allclose(fixture.solver.tendon_segment_stretch.numpy(), initial, atol=1.0e-9)
    np.testing.assert_array_equal(fixture.transfer.numpy(), 0.0)


def test_damping_preserves_sticking_material(test, device):
    """Keep isolated and frictionally sticking spans unchanged under strong damping."""
    a, p = newton.TendonGuideType.ANCHOR, newton.TendonGuideType.PINHOLE
    for kinds in ([a, a], [a, p, a, p, a]):
        fixture = _MaterialFixture(device, kinds)
        initial = np.full(len(kinds) - 1, 0.001, dtype=np.float32)
        fixture.law.damping.fill_(wp.vec4(0.0, 0.0, 100000.0, 100000.0))
        fixture.set_extension(initial)
        fixture.launch()
        test.assertTrue(fixture.accepted.numpy()[0])
        np.testing.assert_array_equal(fixture.solver.tendon_segment_stretch.numpy(), initial)
        np.testing.assert_array_equal(fixture.transfer.numpy(), 0.0)


def test_damped_sliding_conserves_material(test, device):
    """Apply equal and opposite material transfers in taut and slack damped components."""
    a, p = newton.TendonGuideType.ANCHOR, newton.TendonGuideType.PINHOLE
    fixture = _MaterialFixture(device, [a, p, a])
    fixture.solver.tendon_segment_length.fill_(2.0)
    initial = np.full(2, 0.001, dtype=np.float32)
    compliance = float(fixture.law.floor)
    fixture.set_extension(initial)
    fixture.launch()
    advance = fixture.launch
    if device.is_cuda:
        with wp.ScopedCapture(device=device) as capture:
            fixture.launch()
        advance = partial(wp.capture_launch, capture.graph)
    for damping in ([2.0, 0.0], [0.0, 2.0], [-2.0, -2.0]):
        fixture.set_extension(initial)
        fixture.law.damping.assign(np.column_stack((np.zeros((2, 2)), damping, damping)).astype(np.float32))
        advance()
        test.assertTrue(fixture.accepted.numpy()[0])
        x = fixture.solver.tendon_segment_stretch.numpy().astype(float)
        flow = fixture.transfer.numpy()[1]
        np.testing.assert_allclose(x, initial + np.array([-flow, flow]), atol=1e-9)
        tension = np.maximum(x / compliance + damping, 0)
        if max(damping) < 0:
            np.testing.assert_array_equal(tension, 0)
            test.assertEqual(flow, 0)
        else:
            test.assertAlmostEqual(max(tension), 2 * min(tension), places=5)


def test_damped_isolated_span_preserves_rest_history(test, device):
    """Preserve anchored material through repeated damped XPBD and VBD steps."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    body = builder.add_body(xform=wp.transform((0.1, 0.0, 0.0), wp.quat_identity()), is_kinematic=True)
    builder.add_tendon(
        [
            newton.TendonGuide(body=-1),
            newton.TendonGuide(body=body, material_length=0.099),
        ],
        compliance=0.1 / 0.099,
        damping=1000.0 * 0.099,
    )
    builder.color()
    model = builder.finalize(device=device)
    expected = model.tendon_segment_material_length.numpy()
    for solver_type in (newton.solvers.SolverXPBD, newton.solvers.SolverVBD):
        with test.subTest(solver=solver_type.__name__):
            solver = solver_type(model, iterations=1, tendon_material_direct=True)
            a, b = model.state(), model.state()
            control = model.control()
            for i in range(16):
                pose = a.body_q.numpy()
                pose[0, 0] = 0.1 + 0.001 * i
                a.body_q.assign(pose)
                a.body_qd.assign(np.array([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32))
                solver.step(a, b, control, None, 0.001)
                a, b = b, a
            solver.check_tendon_material(a)
            np.testing.assert_array_equal(a.tendon_segment_material_length.numpy(), expected)


def test_components_and_tendons_are_independent(test, device):
    """Keep anchor-separated components and packed tendon offsets independent."""
    a, r, p = newton.TendonGuideType.ANCHOR, newton.TendonGuideType.ROLLER, newton.TendonGuideType.PINHOLE
    fixture = _MaterialFixture(device, [a, r, a, p, a], copies=2)
    initial = np.array([0.02, 0.0, 0.001, 0.029, 0.0, 0.006, 0.004, 0.004], dtype=np.float32)
    fixture.set_extension(initial)
    fixture.launch()
    np.testing.assert_array_equal(fixture.accepted.numpy(), True)
    expected = np.array([0.04 / 3, 0.02 / 3, 0.01, 0.02, 0.002, 0.004, 0.004, 0.004])
    np.testing.assert_allclose(fixture.solver.tendon_segment_stretch.numpy(), expected, atol=1.0e-8, rtol=0)
    transfer = fixture.transfer.numpy()
    np.testing.assert_array_equal(transfer[[0, 2, 4, 5, 7, 9]], 0.0)
    test.assertEqual(float(transfer[8]), 0.0)


def test_inactive_slots_and_reactivation(test, device):
    """Invalidate packed face caches as a bypassed guide re-enters the route."""
    a, r = newton.TendonGuideType.ANCHOR, newton.TendonGuideType.ROLLER
    fixture = _MaterialFixture(device, [a, r, r, r, a])
    initial = np.array([0.02, 0.007, 0.001, 0.002], dtype=np.float32)
    solver = fixture.solver
    fixture.set_extension(initial)
    solver.tendon_guide_active.assign(np.array([True, True, False, True, True]))
    solver.tendon_segment_active.assign(np.array([1, 0, 1, 1], dtype=np.int32))
    solver.tendon_guide_cone_seg_l.assign(np.array([-1, 0, -1, 2, -1], dtype=np.int32))
    solver.tendon_guide_cone_seg_r.assign(np.array([-1, 2, -1, 3, -1], dtype=np.int32))
    fixture.launch()
    test.assertTrue(fixture.accepted.numpy()[0])
    expected, _ = _reference_taut(initial[[0, 2, 3]], [0.001] * 3, [2.0] * 2)
    np.testing.assert_allclose(solver.tendon_segment_stretch.numpy()[[0, 2, 3]], expected, atol=1.0e-8)
    test.assertEqual(float(solver.tendon_segment_stretch.numpy()[1]), float(initial[1]))
    test.assertEqual(float(fixture.transfer.numpy()[2]), 0.0)
    fixture.set_extension(initial)
    solver.tendon_guide_active.fill_(True)
    solver.tendon_segment_active.fill_(1)
    solver.tendon_guide_cone_seg_l.assign(np.array([-1, 0, 1, 2, -1], dtype=np.int32))
    solver.tendon_guide_cone_seg_r.assign(np.array([-1, 1, 2, 3, -1], dtype=np.int32))
    fixture.launch()
    test.assertTrue(fixture.accepted.numpy()[0])
    expected, _ = _reference_taut(initial, [0.001] * 4, [2.0] * 3)
    np.testing.assert_allclose(solver.tendon_segment_stretch.numpy(), expected, atol=1.0e-8)
    test.assertEqual(int(fixture.workspace.count.numpy()[0]), 4)


def test_failure_does_not_publish_partial_tendon(test, device):
    """Preserve stretch and slip when a later component fails, then permit retry."""
    a, r = newton.TendonGuideType.ANCHOR, newton.TendonGuideType.ROLLER
    fixture = _MaterialFixture(device, [a, r, a, r, a])
    initial = np.array([0.02, 0.0, 0.1, 0.1], dtype=np.float32)
    fixture.set_extension(initial)
    fixture.solver.tendon_segment_rolling_delta_r.assign(np.array([0.001, 0.0, 0.0, 0.0], dtype=np.float32))
    fixture.solver.tendon_segment_rolling_delta_l.assign(np.array([0.0, -0.001, 0.0, 0.0], dtype=np.float32))
    fixture.launch()
    test.assertFalse(fixture.accepted.numpy()[0])
    test.assertEqual(int(fixture.workspace.failed_component.numpy()[0]), 2)
    test.assertEqual(int(fixture.workspace.status.numpy()[2]), int(TendonMaterialStatus.BOUND_INCOMPATIBLE))
    np.testing.assert_array_equal(fixture.solver.tendon_segment_stretch.numpy(), initial)
    np.testing.assert_array_equal(fixture.transfer.numpy(), -77.0)
    initial[2:] = 0.01
    fixture.set_extension(initial)
    fixture.launch()
    test.assertTrue(fixture.accepted.numpy()[0])
    test.assertEqual(int(fixture.workspace.failed_component.numpy()[0]), -1)
    np.testing.assert_allclose(
        fixture.solver.tendon_segment_stretch.numpy(), [0.04 / 3, 0.02 / 3, 0.01, 0.01], atol=1e-8
    )


def test_invalid_route_and_material_are_rejected(test, device):
    """Reject inconsistent span connectivity and unsupported material inputs."""
    a, r = newton.TendonGuideType.ANCHOR, newton.TendonGuideType.ROLLER
    fixture = _MaterialFixture(device, [a, r, a])
    initial = np.array([0.01, 0.01], dtype=np.float32)
    fixture.set_extension(initial)
    fixture.solver.tendon_guide_cone_seg_r.assign(np.array([-1, -1, -1], dtype=np.int32))
    fixture.launch()
    test.assertFalse(fixture.accepted.numpy()[0])
    test.assertEqual(int(fixture.workspace.status.numpy()[0]), int(TendonMaterialStatus.INVALID_ROUTE))
    for active in ([1, 0], [0, 1]):
        fixture.solver.tendon_segment_active.assign(np.asarray(active, dtype=np.int32))
        fixture.launch()
        test.assertTrue(fixture.accepted.numpy()[0], "Missing rows next to inactive spans remain skippable")
        np.testing.assert_array_equal(fixture.solver.tendon_segment_stretch.numpy(), initial)
    fixture.solver.tendon_segment_active.fill_(1)
    fixture.transfer.fill_(-77.0)
    fixture.solver.tendon_guide_cone_seg_r.assign(np.array([-1, 2, -1], dtype=np.int32))
    fixture.launch()
    test.assertFalse(fixture.accepted.numpy()[0])
    test.assertEqual(int(fixture.workspace.status.numpy()[0]), int(TendonMaterialStatus.INVALID_ROUTE))
    np.testing.assert_array_equal(fixture.solver.tendon_segment_stretch.numpy(), initial)
    fixture.solver.tendon_guide_cone_seg_r.assign(np.array([-1, 1, -1], dtype=np.int32))
    fixture.solver.tendon_guide_cap_ratio.fill_(0.5)
    fixture.launch()
    test.assertFalse(fixture.accepted.numpy()[0])
    test.assertEqual(int(fixture.workspace.status.numpy()[0]), int(TendonMaterialStatus.BAD_INPUT))
    np.testing.assert_array_equal(fixture.transfer.numpy(), -77.0)
    fixture.solver.tendon_guide_cap_ratio.fill_(2.0)
    with test.assertRaisesRegex(ValueError, "compliance"):
        fixture.model.tendon_compliance.fill_(-0.1)
        fixture.solver.notify_model_changed(newton.ModelFlags.TENDON_PROPERTIES)


def test_direct_missing_pinhole_connection_is_rejected(test, device):
    """Reject unresolved pinhole directions instead of accepting disconnected active spans."""
    expect_output = test.allowOutputRegex if sys.platform == "win32" else test.expectOutputRegex
    expect_output(
        r"^Error: direct tendon material solve rejected accepted pose "
        r"\(tendon=0, component=0, status=-5\)\. "
        r"Discard this trajectory and call solver\.check_tendon_material\(state\)\.\r?$",
        stream="stdout",
    )
    for length in (0.0, 1.0e-6):
        for reverse in (False, True):
            points = [(0.0, 0.0, 0.0), (length, 0.0, 0.0), (1.0, 1.0, 0.0)]
            rest = [0.001, 1.2]
            if reverse:
                points.reverse()
                rest.reverse()
            builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
            builder.add_tendon(
                [
                    newton.TendonGuide(body=-1, offset=points[0]),
                    newton.TendonGuide(
                        body=-1,
                        guide_type=newton.TendonGuideType.PINHOLE,
                        offset=points[1],
                        mu=0.1,
                        material_length=rest[0],
                    ),
                    newton.TendonGuide(body=-1, offset=points[2], material_length=rest[1]),
                ],
                compliance=0.01,
            )
            model = builder.finalize(device=device)
            for solver_type in (newton.solvers.SolverXPBD, newton.solvers.SolverVBD):
                with test.subTest(length=length, reverse=reverse, solver=solver_type.__name__):
                    solver = solver_type(model, iterations=1, tendon_material_direct=True)
                    state_in, state_out = model.state(), model.state()
                    control = model.control()
                    solver.step(state_in, state_out, control, None, 0.01)
                    np.testing.assert_array_equal(solver.tendon_segment_active.numpy(), 1)
                    test.assertEqual(int(solver.tendon_guide_cone_seg_l.numpy()[1]), -1)
                    test.assertEqual(int(solver.tendon_guide_cone_seg_r.numpy()[1]), -1)
                    with test.assertRaisesRegex(RuntimeError, "INVALID_ROUTE"):
                        solver.check_tendon_material(state_out)
                    np.testing.assert_array_equal(
                        state_out.tendon_segment_material_length.numpy(), np.asarray(rest, dtype=np.float32)
                    )
                    if device.is_cuda and length == 0.0 and not reverse:
                        with wp.ScopedCapture(device=device) as capture:
                            solver.step(state_in, state_out, control, None, 0.01)
                        state_out._tendon_material_failure.fill_(wp.vec2i(0, -1))
                        solver.check_tendon_material(state_out)
                        wp.capture_launch(capture.graph)
                        with test.assertRaisesRegex(RuntimeError, "INVALID_ROUTE"):
                            solver.check_tendon_material(state_out)


def test_graph_replay_uses_current_trial(test, device):
    """Replay projection with changed input, including slip reversal and slack."""
    a, r = newton.TendonGuideType.ANCHOR, newton.TendonGuideType.ROLLER
    fixture = _MaterialFixture(device, [a, r, a])
    fixture.set_extension([0.01, 0.01])
    fixture.launch()
    advance = fixture.launch
    if device.is_cuda:
        with wp.ScopedCapture(device=device) as capture:
            fixture.launch()
        advance = partial(wp.capture_launch, capture.graph)
    for initial, expected in (
        ([0.02, 0.0], [0.04 / 3, 0.02 / 3]),
        ([0.0, 0.02], [0.02 / 3, 0.04 / 3]),
        ([-0.01, -0.003], [-0.01, -0.003]),
        ([0.005, 0.005], [0.005, 0.005]),
    ):
        fixture.set_extension(initial)
        advance()
        test.assertTrue(fixture.accepted.numpy()[0])
        np.testing.assert_allclose(fixture.solver.tendon_segment_stretch.numpy(), expected, atol=1.0e-8)


def test_workspace_limits_each_anchor_component(test, device):
    """Select sweeps only if an authored anchor-to-anchor component exceeds 32 spans."""
    a, p = newton.TendonGuideType.ANCHOR, newton.TendonGuideType.PINHOLE
    for component_sizes, valid in (((32, 32), True), ((33,), False)):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        guides = [newton.TendonGuide(body=-1)]
        for count in component_sizes:
            for span in range(count):
                guides.append(
                    newton.TendonGuide(
                        body=-1,
                        offset=(0.0, 0.0, float(len(guides))),
                        guide_type=a if span == count - 1 else p,
                        mu=0.3,
                    )
                )
        builder.add_tendon(guides, compliance=0.001)
        model = builder.finalize(device=device)
        workspace = _create_tendon_material_workspace(model)
        test.assertEqual(workspace.initial.size, sum(component_sizes))
        test.assertEqual(bool(workspace.oversized.numpy()[0]), not valid)


def _world_material_model(device, *, worlds=1, mu=0.0):
    """Build two orthogonal fixed spans with unequal initial material allocation."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    for _ in range(worlds):
        builder.begin_world()
        builder.add_tendon(
            [
                newton.TendonGuide(body=-1, offset=(-1.0, 0.0, 0.0)),
                newton.TendonGuide(
                    body=-1,
                    guide_type=newton.TendonGuideType.PINHOLE,
                    material_length=0.8,
                    mu=mu,
                ),
                newton.TendonGuide(body=-1, offset=(0.0, 1.0, 0.0), material_length=1.0),
            ],
            compliance=0.01,
            damping=0.3,
        )
        builder.end_world()
    builder.color()
    return builder.finalize(device=device)


def test_high_friction_matches_sweeps_without_retry(test, device):
    """Slide at a capstan ratio above four without falling back in either solver."""
    model = _world_material_model(device, mu=1.0)
    ratio = np.exp(np.pi / 2)
    # At slip, the tension ratio is fixed and material length sums to 1.8 m.
    # Each unit-length segment holds 1 / (1 + compliance * tension) metres.
    a, b, c = 1.8 * ratio, 0.8 * (1 + ratio), -0.2
    low_strain = -2 * c / (b + np.sqrt(b * b - 4 * a * c))
    expected = 100.0 * low_strain * np.array([ratio, 1])
    for solver_type in (newton.solvers.SolverXPBD, newton.solvers.SolverVBD):
        for direct in (False, True):
            solver = solver_type(model, iterations=2, tendon_material_direct=direct)
            state, output = model.state(), model.state()
            solver.step(state, output, model.control(), None, 0.01)
            solver.check_tendon_material(output)
            np.testing.assert_allclose(solver.tendon_segment_material_tension.numpy(), expected, atol=2e-5)
            test.assertEqual(int(solver.tendon_cone_sweep_count.numpy()[0]) == 0, direct)


def test_checked_sweep_fallback(test, device):
    """Keep the ordinary sweep result when a rejected tendon uses its full budget."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    for size in (2, 32, 33):
        builder.begin_world()
        guides = [newton.TendonGuide(body=-1)]
        for i in range(size):
            kind = newton.TendonGuideType.ANCHOR if i + 1 == size else newton.TendonGuideType.PINHOLE
            guides.append(newton.TendonGuide(body=-1, guide_type=kind, offset=(i + 1, 0.0, 0.0)))
        builder.add_tendon(guides, compliance=1.0e-5)
        builder.end_world()
    model = builder.finalize(device=device)
    rest = np.full(67, 0.004, dtype=np.float32)
    rest[[0, 2, 34]] -= np.float32(0.001)
    outputs = []
    for solver_type, direct in product((newton.solvers.SolverXPBD, newton.solvers.SolverVBD), (False, True)):
        solver = solver_type(
            model,
            iterations=1,
            tendon_material_direct=direct,
            tendon_max_sweeps=256,
            tendon_settle_tol=1e-6,
            tendon_settle_atol=1e-6,
        )
        solver._update_tendon_cone_rows(model, None, False)
        solver.tendon_segment_length.fill_(0.004)
        solver.tendon_segment_route_rest_length.assign(rest)
        solver.tendon_segment_material_length_step.assign(rest)
        # The 32-segment route fits the direct solve; the 33-segment route must retry.
        solver.tendon_guide_cap_ratio.fill_(8.0)

        def run(solver=solver):
            solver._solve_tendon_material(None, None, None, 0.01, damping_from_pose_delta=False, accepted_pose=False)

        run()
        if device.is_cuda:
            with wp.ScopedCapture(device=device) as capture:
                run()
            wp.capture_launch(capture.graph)
        outputs.append(solver.tendon_segment_stretch.numpy())
        if not direct:
            sweep_solver = solver
        if direct:
            counts = solver.tendon_cone_sweep_count.numpy()
            test.assertEqual(counts[0], 0)
            test.assertEqual(counts[1], 0)
            test.assertGreater(counts[2], 0)
            workspace = solver._tendon_material_workspace
            test.assertGreater(workspace.status.numpy()[2], 0)
            test.assertEqual(workspace.status.numpy()[34], TendonMaterialStatus.SWEEPS_REQUIRED)
            np.testing.assert_array_equal(outputs[-2][34:], outputs[-1][34:])
            for start, end in ((0, 2), (2, 34), (34, 67)):
                test.assertAlmostEqual(outputs[-1][start:end].sum(dtype=float), 0.001, delta=1e-9)
            for tol, budget in ((1e-6, 1), (0.0, 3)):
                for candidate in (sweep_solver, solver):
                    candidate.tendon_max_sweeps = budget
                    candidate.tendon_settle_tol = tol
                    candidate.tendon_segment_material_length.assign(rest)
                    candidate._solve_tendon_material(
                        None, None, None, 0.01, damping_from_pose_delta=False, accepted_pose=True
                    )
                np.testing.assert_array_equal(solver._tendon_material_failure.numpy()[:, 0], 0)
                np.testing.assert_array_equal(solver.tendon_cone_sweep_count.numpy(), [0, 0, budget])
                actual = solver.tendon_segment_material_length.numpy()[34:]
                test.assertFalse(np.array_equal(actual, rest[34:]))
                np.testing.assert_array_equal(actual, sweep_solver.tendon_segment_material_length.numpy()[34:])
                np.testing.assert_array_equal(
                    solver._tendon_guide_material_transfer.numpy()[36:],
                    sweep_solver._tendon_guide_material_transfer.numpy()[36:],
                )


def test_oversized_tendon_keeps_sweep_progress(test, device):
    """Carry an exhausted fallback's material forward under load, just as in sweep mode."""
    with wp.ScopedDevice(device):
        model, slider = build_stiff_pinhole_capstan(n_pinholes=40, mu=0.25, compliance=1e-5)
        pull = np.zeros((model.body_count, 6), dtype=np.float32)
        pull[slider, 2] = -10.0
        reference = []
        for direct in (False, True):
            solver = newton.solvers.SolverXPBD(
                model, iterations=64, joint_linear_relaxation=0.8, tendon_material_direct=direct
            )
            a, b, control = model.state(), model.state(), model.control()
            a.body_f.assign(pull)
            b.body_f.assign(pull)
            for step in range(2):
                solver.step(a, b, control, None, 1 / 2400)
                solver.check_tendon_material(b)
                test.assertEqual(int(solver.tendon_cone_sweep_count.numpy()[0]), solver._tendon_sweep_budget)
                rest = b.tendon_segment_material_length.numpy()
                tension = solver.tendon_segment_material_tension.numpy()
                if direct:
                    np.testing.assert_array_equal(rest, reference[step][0])
                    np.testing.assert_array_equal(tension, reference[step][1])
                else:
                    test.assertGreater(float(tension[0]), 0.0)
                    reference.append((rest.copy(), tension.copy()))
                a, b = b, a


def test_fallback_restarts_all_components(test, device):
    """Apply rolling once whether a whole tendon falls back before or after a component projects."""
    for oversized, inextensible in ((False, False), (True, False), (True, True)):
        with test.subTest(oversized=oversized, inextensible=inextensible):
            _check_fallback_rolling(test, device, oversized, inextensible)


def _check_fallback_rolling(test, device, oversized, inextensible):
    a, r, p = newton.TendonGuideType.ANCHOR, newton.TendonGuideType.ROLLER, newton.TendonGuideType.PINHOLE
    fixture = _MaterialFixture(device, [a, r, a, *([p] * (32 if oversized else 1)), a])
    model = fixture.model
    n = model.tendon_segment_count
    model.tendon_compliance.fill_(0.0 if inextensible else 0.01)
    length = np.full(n, 0.004, dtype=np.float32)
    length[:2] = 0.1
    initial = length.copy()
    initial[:2] = [0.08, 0.09]
    if oversized:
        initial[2] -= np.float32(0.001)
    else:
        # Only component 2 is bound-limited. Component 1 should project before the retry.
        length[2:] = [1.0e-7, 0.1]
        initial[2:] = [1.0e-6, 0.06]
    expected = []
    for direct in (False, True):
        solver = newton.solvers.SolverXPBD(model, iterations=1, tendon_material_direct=direct)
        solver.tendon_segment_length.assign(length)
        solver.tendon_segment_route_rest_length.assign(initial)
        solver.tendon_segment_material_length_step.assign(initial)
        solver.tendon_guide_active_step.fill_(True)
        solver.tendon_guide_active.fill_(True)
        wp.copy(solver.tendon_guide_cone_seg_l, fixture.solver.tendon_guide_cone_seg_l)
        wp.copy(solver.tendon_guide_cone_seg_r, fixture.solver.tendon_guide_cone_seg_r)
        solver.tendon_guide_cap_ratio.assign([1.0, 2.0, *([8.0] * (n - 1))])
        solver.tendon_segment_rolling_delta_r.assign([0.002, *([0.0] * (n - 1))])
        solver.tendon_segment_rolling_delta_l.assign([0.0, -0.001, *([0.0] * (n - 2))])
        solver._solve_tendon_material(None, None, None, 0.01, damping_from_pose_delta=False, accepted_pose=True)
        rest = solver.tendon_segment_material_length.numpy()
        test.assertAlmostEqual(float(rest[:2].sum()), 0.171, delta=3e-8)
        expected.append(rest)
        if direct:
            test.assertGreater(solver.tendon_cone_sweep_count.numpy()[0], 0)
            np.testing.assert_array_equal(solver._tendon_material_failure.numpy()[:, 0], 0)
            workspace = solver._tendon_material_workspace
            if oversized:
                test.assertEqual(workspace.status.numpy()[0], TendonMaterialStatus.SWEEPS_REQUIRED)
            else:
                test.assertGreater(workspace.status.numpy()[0], 0)
                test.assertEqual(workspace.failed_component.numpy()[0], 2)
                test.assertEqual(workspace.status.numpy()[2], TendonMaterialStatus.BOUND_INCOMPATIBLE)
            np.testing.assert_array_equal(expected[-2], expected[-1])


def test_xpbd_material_numerical_limits(test, device):
    """A stationary pinhole has equal tensions, even at the numerical compliance floor or with an unused damping slope."""
    for lengths, material, compliance, damping, tension in (
        ([101.0, 101.0], [100.0, 100.0], 0.01, 1.0e37, 1.0),
        ([0.125, 0.25], [0.0625, 0.125], 1.0e-30, 0.0, 0.09375e30),
    ):
        b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        end = b.add_body(mass=0.0)
        b.add_tendon(
            [
                newton.TendonGuide(body=-1),
                newton.TendonGuide(
                    body=-1,
                    offset=(lengths[0], 0.0, 0.0),
                    guide_type=newton.TendonGuideType.PINHOLE,
                    material_length=material[0],
                ),
                newton.TendonGuide(body=end, offset=(lengths[0], lengths[1], 0.0), material_length=material[1]),
            ],
            compliance=compliance,
            damping=damping,
        )
        model = b.finalize(device=device)
        for direct in (False, True):
            with test.subTest(compliance=compliance, direct=direct):
                solver = newton.solvers.SolverXPBD(model, iterations=1, tendon_material_direct=direct)
                a, z = model.state(), model.state()
                solver.step(a, z, model.control(), None, 0.01)
                if direct:
                    solver.check_tendon_material(z)
                np.testing.assert_allclose(solver.tendon_segment_material_tension.numpy(), tension, rtol=2.0e-5)


def test_direct_steps_and_state_replay(test, device):
    """Equilibrate real XPBD/VBD steps and keep material history with each State."""
    model = _world_material_model(device)
    for solver_type in (newton.solvers.SolverXPBD, newton.solvers.SolverVBD):
        with test.subTest(solver=solver_type.__name__):
            solver = solver_type(model, iterations=2, tendon_material_direct=True)
            initial, state, output, saved = (model.state() for _ in range(4))
            control = model.control()

            def advance(solver=solver, state=state, output=output, control=control):
                solver.step(state, output, control, None, 0.01)
                solver.step(output, state, control, None, 0.01)

            advance()
            solver.check_tendon_material(state)
            np.testing.assert_allclose(state.tendon_segment_material_length.numpy(), [0.9, 0.9], atol=1e-6)
            np.testing.assert_allclose(
                solver.tendon_segment_material_tension.numpy(), (1.0 / 0.9 - 1.0) / 0.01, atol=1e-4
            )
            saved.assign(state)
            state.tendon_segment_material_length.fill_(0.7)
            advance()
            np.testing.assert_allclose(
                solver.tendon_segment_material_tension.numpy(), (1.0 / 0.7 - 1.0) / 0.01, atol=1e-4
            )
            state.assign(saved)
            advance()
            np.testing.assert_allclose(
                solver.tendon_segment_material_tension.numpy(), (1.0 / 0.9 - 1.0) / 0.01, atol=1e-4
            )

            if wp.get_device(device).is_cuda:
                with wp.ScopedCapture(device=device) as capture:
                    advance()
                state.assign(initial)
                wp.capture_launch(capture.graph)
                solver.check_tendon_material(state)
                np.testing.assert_allclose(state.tendon_segment_material_length.numpy(), [0.9, 0.9], atol=1e-6)
                state.tendon_segment_material_length.fill_(0.7)
                wp.capture_launch(capture.graph)
                np.testing.assert_allclose(
                    solver.tendon_segment_material_tension.numpy(), (1.0 / 0.7 - 1.0) / 0.01, atol=1e-4
                )

            model.tendon_compliance.fill_(0.02)
            solver.notify_model_changed(newton.ModelFlags.TENDON_PROPERTIES)
            state.assign(saved)
            advance()
            np.testing.assert_allclose(
                solver.tendon_segment_material_tension.numpy(), (1.0 / 0.9 - 1.0) / 0.02, atol=1e-4
            )
            model.tendon_compliance.fill_(0.01)


def test_direct_rest_edit_and_partial_reset(test, device):
    """Refresh authored rest lengths without changing history or captured array addresses."""
    for solver_type in (newton.solvers.SolverXPBD, newton.solvers.SolverVBD):
        with test.subTest(solver=solver_type.__name__):
            model = _world_material_model(device, worlds=2, mu=0.2)
            solver = solver_type(model, iterations=2, tendon_material_direct=True)
            a, b, saved = (model.state() for _ in range(3))
            control = model.control()

            def advance(solver=solver, a=a, b=b, control=control):
                solver.step(a, b, control, None, 0.01)
                solver.step(b, a, control, None, 0.01)

            advance()
            saved.assign(a)
            rest = a.tendon_segment_material_length.numpy().copy()
            graph = None
            if wp.get_device(device).is_cuda:
                with wp.ScopedCapture(device=device) as capture:
                    advance()
                graph = capture.graph
            a.assign(saved)
            model.tendon_segment_material_length.fill_(0.7)
            solver.notify_model_changed(newton.ModelFlags.TENDON_PROPERTIES)
            if graph is None:
                advance()
            else:
                wp.capture_launch(graph)
            np.testing.assert_allclose(a.tendon_segment_material_length.numpy(), rest, atol=1e-6)

            mask = wp.array([True, False, False], dtype=bool, device=device)
            solver.reset(a, flags=0, world_mask=mask)
            if graph is None:
                advance()
            else:
                wp.capture_launch(graph)
            solver.check_tendon_material(a)
            np.testing.assert_allclose(a.tendon_segment_material_length.numpy()[:2], [0.7, 0.7], atol=1e-6)
            np.testing.assert_allclose(a.tendon_segment_material_length.numpy()[2:], rest[2:], atol=1e-6)
            np.testing.assert_allclose(
                solver.tendon_segment_material_tension.numpy()[:2], (1.0 / 0.7 - 1.0) / 0.01, atol=1e-4
            )


def test_accepted_failure_follows_state(test, device):
    """Latch accepted failures across steps/copies/graphs without poisoning other trajectories."""
    # Warp's native stdout capture is unreliable on Windows; keep all state/error checks below.
    expect_output = test.allowOutputRegex if sys.platform == "win32" else test.expectOutputRegex
    expect_output(
        r"^Error: direct tendon material solve rejected accepted pose "
        r"\(tendon=[01], component=[02], status=-1\)\. "
        r"Discard this trajectory and call solver\.check_tendon_material\(state\)\.\r?$",
        stream="stdout",
    )
    model = _world_material_model(device, worlds=2, mu=1.0)
    for solver_type in (newton.solvers.SolverXPBD, newton.solvers.SolverVBD):
        with test.subTest(solver=solver_type.__name__):
            model.tendon_guide_mu.assign(np.array([0.0, 1.0, 0.0] * 2, dtype=np.float32))
            solver = solver_type(model, iterations=2, tendon_material_direct=True)
            model.tendon_compliance.fill_(-0.1)
            a, b, clean, copied = (model.state() for _ in range(4))
            control = model.control()
            solver.step(a, b, control, None, 0.01)
            with test.assertRaisesRegex(RuntimeError, r"BAD_INPUT.*world 0, tendon 0.*BAD_INPUT.*world 1, tendon 1"):
                solver.check_tendon_material(b)
            failure = b._tendon_material_failure.numpy().copy()
            np.testing.assert_array_equal(failure[:, 0], int(TendonMaterialStatus.BAD_INPUT))
            copied.assign(b)
            np.testing.assert_array_equal(copied._tendon_material_failure.numpy(), failure)
            solver.check_tendon_material(clean)

            # Fix the parameter, not the trajectory: its earlier rejection must remain visible.
            model.tendon_compliance.fill_(0.01)
            solver.notify_model_changed(newton.ModelFlags.TENDON_PROPERTIES)
            solver.step(b, a, control, None, 0.01)
            np.testing.assert_array_equal(a._tendon_material_failure.numpy(), failure)
            solver.step(clean, b, control, None, 0.01)
            solver.check_tendon_material(b)
            np.testing.assert_array_equal(b._tendon_material_failure.numpy()[:, 0], 0)
            with test.assertRaisesRegex(RuntimeError, "BAD_INPUT"):
                solver.check_tendon_material(copied)

            mask = wp.array([True, False, False], dtype=bool, device=device)
            solver.reset(copied, world_mask=mask, flags=0)
            np.testing.assert_array_equal(
                copied._tendon_material_failure.numpy()[:, 0], [0, int(TendonMaterialStatus.BAD_INPUT)]
            )
            with test.assertRaises(RuntimeError) as error:
                solver.check_tendon_material(copied)
            test.assertIn("world 1, tendon 1", str(error.exception))
            test.assertNotIn("world 0, tendon 0", str(error.exception))
            solver.reset(copied, flags=0)
            solver.check_tendon_material(copied)

            if wp.get_device(device).is_cuda:
                with wp.ScopedCapture(device=device) as capture:
                    solver.step(clean, b, control, None, 0.01)
                    solver.step(b, clean, control, None, 0.01)
                model.tendon_compliance.fill_(-0.1)
                wp.capture_launch(capture.graph)
                with test.assertRaisesRegex(RuntimeError, "BAD_INPUT"):
                    solver.check_tendon_material(clean)
                model.tendon_compliance.fill_(0.01)
                wp.capture_launch(capture.graph)
                with test.assertRaisesRegex(RuntimeError, "BAD_INPUT"):
                    solver.check_tendon_material(clean)


def test_provisional_material_failure_can_retry(test, device):
    """Retry rejected intermediate iterates without publishing or latching their errors."""
    model = _world_material_model(device, mu=1.0)
    solver = newton.solvers.SolverXPBD(model, tendon_material_direct=True)
    state = model.state()
    solver._load_tendon_history(state)
    solver._update_tendon_cone_rows(model, state.body_q, False)
    solver.tendon_guide_cap_ratio.fill_(0.5)
    before = solver.tendon_segment_material_length.numpy().copy()
    solver._solve_tendon_material(None, None, None, 0.01, damping_from_pose_delta=False, accepted_pose=False)
    np.testing.assert_array_equal(solver.tendon_segment_material_length.numpy(), before)
    np.testing.assert_array_equal(solver._tendon_material_failure.numpy()[:, 0], 0)
    test.assertLess(int(solver._tendon_material_workspace.status.numpy()[0]), 0)
    solver.tendon_guide_cap_ratio.fill_(1.0)
    solver._solve_tendon_material(None, None, None, 0.01, damping_from_pose_delta=False, accepted_pose=True)
    np.testing.assert_allclose(solver.tendon_segment_material_length.numpy(), [0.9, 0.9], atol=1e-6)
    np.testing.assert_array_equal(solver._tendon_material_failure.numpy()[:, 0], 0)


def test_direct_dynamics_match_converged_sweeps(test, device):
    """Match a moving off-center frictional roller's pose, spin, rest lengths, and damped forces."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    body = builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)), com=(0.1, 0.0, 0.0))
    builder.add_tendon(
        [
            newton.TendonGuide(body=-1, offset=(-1.0, 0.0, -1.0)),
            newton.TendonGuide(
                body=body,
                guide_type=newton.TendonGuideType.ROLLER,
                radius=0.2,
                axis=(0.0, 1.0, 0.0),
                mu=0.2,
                material_length=1.1,
            ),
            newton.TendonGuide(
                body=-1,
                offset=(1.0, 0.0, -1.0),
                material_length=1.3,
            ),
        ],
        compliance=0.01,
        damping=0.5,
    )
    builder.color()
    model = builder.finalize(device=device)
    for solver_type in (newton.solvers.SolverXPBD, newton.solvers.SolverVBD):
        with test.subTest(solver=solver_type.__name__):
            results = []
            for direct in (False, True):
                options = (
                    {"deterministic": wp.DeterministicMode.RUN_TO_RUN}
                    if solver_type is newton.solvers.SolverXPBD
                    else {}
                )
                solver = solver_type(
                    model, iterations=8, tendon_material_direct=direct, tendon_settle_tol=1e-6, **options
                )
                a, b = model.state(), model.state()
                control = model.control()
                a.body_qd.assign(np.array([[0.1, 0.0, -0.2, 0.0, 0.4, 0.0]], dtype=np.float32))
                for _ in range(8):
                    solver.step(a, b, control, None, 0.002)
                    a, b = b, a
                solver.check_tendon_material(a)
                results.append(
                    [
                        a.body_q.numpy().copy(),
                        a.body_qd.numpy().copy(),
                        a.tendon_segment_material_length.numpy().copy(),
                        solver.tendon_segment_material_tension.numpy().copy(),
                        solver.tendon_segment_damping_tension.numpy().copy(),
                    ]
                )
                if direct:
                    test.assertGreater(solver._wrap_material.workspace.status.numpy()[0], 0)
                    test.assertEqual(solver.tendon_cone_sweep_count.numpy()[0], 0)
                    test.assertGreater(np.max(np.abs(results[-1][-1])), 1e-5)
                    saved, expected = model.state(), model.state()
                    saved.assign(a)
                    solver.step(a, b, control, None, 0.002)
                    expected.assign(b)
                    # Change the last material cache before restoring the saved trajectory.
                    solver.step(b, a, control, None, 0.002)
                    solver.reset(a, flags=0)
                    a.assign(saved)
                    solver.step(a, b, control, None, 0.002)
                    for name in ("body_q", "body_qd", "tendon_segment_material_length"):
                        if solver_type is newton.solvers.SolverXPBD:
                            np.testing.assert_array_equal(getattr(b, name).numpy(), getattr(expected, name).numpy())
                        else:
                            np.testing.assert_allclose(
                                getattr(b, name).numpy(), getattr(expected, name).numpy(), atol=1e-6, rtol=1e-6
                            )
            test.assertGreater(float(np.max(results[1][3])), 1.0)
            test.assertGreater(float(np.linalg.norm(results[1][0][:, :3])), 1e-4)
            for expected, actual in zip(*results, strict=True):
                np.testing.assert_allclose(actual, expected, atol=5e-4, rtol=5e-4)


def test_direct_dynamic_route_reactivation(test, device):
    """Preserve cable material when a world roller repeatedly activates and detaches."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    endpoints = builder.add_body(mass=0.0)
    builder.add_tendon(
        [
            newton.TendonGuide(body=endpoints, offset=(0.0, 0.0, -0.5), axis=(0.0, 1.0, 0.0)),
            newton.TendonGuide(
                body=-1,
                guide_type=newton.TendonGuideType.ROLLER,
                offset=(0.25, 0.0, 0.0),
                axis=(0.0, 1.0, 0.0),
                radius=0.1,
                dynamic=True,
                mu=0.2,
            ),
            newton.TendonGuide(body=endpoints, offset=(0.0, 0.0, 0.5), axis=(0.0, 1.0, 0.0)),
        ],
        compliance=0.01,
        damping=0.5,
    )
    builder.color()
    model = builder.finalize(device=device)
    for solver_type in (newton.solvers.SolverXPBD, newton.solvers.SolverVBD):
        with test.subTest(solver=solver_type.__name__):
            solver = solver_type(model, iterations=2, tendon_material_direct=True)
            a, b = model.state(), model.state()
            control = model.control()
            baseline = float(
                np.sum(solver.tendon_segment_material_length.numpy()[solver.tendon_segment_active.numpy() != 0])
            )
            for x, active in ((0.2, True), (0.0, False), (0.2, True)):
                pose = a.body_q.numpy()
                pose[0, 0] = x
                a.body_q.assign(pose)
                solver.step(a, b, control, None, 0.01)
                a, b = b, a
                solver.check_tendon_material(a)
                test.assertEqual(bool(a.tendon_guide_active.numpy()[1]), active)
                material = _route_material_length(solver, model, a)
                test.assertAlmostEqual(material, baseline, delta=1e-6)


def test_wrap_failure_segment(test, device):
    """Report the same authored segment in the kernel diagnostic and trajectory failure."""
    builder = newton.ModelBuilder()
    for _ in range(2):
        builder.add_tendon(
            [
                newton.TendonGuide(body=-1, offset=(-0.4, 0.0, 0.1)),
                newton.TendonGuide(
                    body=-1, guide_type=newton.TendonGuideType.ROLLER, radius=0.1, axis=(0, 1, 0), wrap_split_count=4
                ),
                newton.TendonGuide(body=-1, offset=(0.1, 0.0, -0.4)),
            ],
            compliance=0.01,
        )
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverXPBD(model, iterations=1, tendon_material_direct=True)
    output = model.state()
    # Fail the second tendon, whose first segment is 2 for the user and 6 in the expanded route.
    expect = test.allowOutputRegex if sys.platform == "win32" else test.expectOutputRegex
    expect(
        r"^Error: direct tendon material solve rejected accepted pose \(tendon=1, component=2, status=-1\)\..*",
        stream="stdout",
    )
    model.tendon_compliance.assign([0.01, -0.01])
    solver.step(model.state(), output, None, None, 1.0 / 240.0)
    with test.assertRaisesRegex(RuntimeError, "tendon 1, component starting at segment 2"):
        solver.check_tendon_material(output)


def test_coincident_bypass_without_material(test, device):
    """Latch the engagement failure for a bypass initialized with only the minimum material length."""
    test.allowOutputRegex(r"^ERROR: tendon 0 wrapped-material solve .*", stream="stdout")
    _check_coincident_bypass(test, device, authored=False)


def test_direct_activation_rejects_material_deficit(test, device):
    """Reject an activated arc that consumes more material than its bypass contains."""
    test.allowOutputRegex(r"^Error: direct tendon material solve rejected accepted pose .*", stream="stdout")
    for cells, available in ((0, 0.001), (8, 4e-7)):
        with test.subTest(cells=cells):
            _check_activation_deficit(test, device, cells, available)


def test_elastic_sweeps_reject_material_deficit(test, device):
    """A newly active roller cannot create unstretched material to fill its cells."""
    test.allowOutputRegex(r"^ERROR: tendon 0 wrapped-material solve .*", stream="stdout")
    _check_activation_deficit(test, device, 8, 4e-7, direct=False)


def _check_activation_deficit(test, device, cells, available, direct=True):
    model, candidate = build_explicit_inactive_dynamic_route(device, wrap_split_count=cells)
    model.body_color_groups = [wp.array([i], dtype=int, device=device) for i in range(model.body_count)]
    model.tendon_compliance.fill_(0.1)
    model.tendon_guide_mu.fill_(0.2)
    moved_body = int(model.tendon_guide_body.numpy()[candidate])
    for solver_type in (newton.solvers.SolverXPBD, newton.solvers.SolverVBD):
        solver = solver_type(model, iterations=4, tendon_material_direct=direct)
        state, output, baseline = (model.state() for _ in range(3))
        control = model.control()
        solver.reset(state)
        solver.step(state, output, control, None, 1.0 / 60.0)
        baseline.assign(output)
        graph = None
        if wp.get_device(device).is_cuda:
            with wp.ScopedCapture(device=device) as capture:
                solver.step(state, output, control, None, 1.0 / 60.0)
            graph = capture.graph
        for use_graph in (False, True) if graph is not None else (False,):
            with test.subTest(solver=solver_type.__name__, graph=use_graph):
                state.assign(baseline)
                output._tendon_material_failure.fill_(wp.vec2i(0, -1))
                output.tendon_guide_active.fill_(False)
                state.tendon_segment_material_length.assign([available, 0.0])
                poses = state.body_q.numpy()
                poses[moved_body, :3] = 0.0
                state.body_q.assign(poses)
                if use_graph:
                    wp.capture_launch(graph)
                else:
                    solver.step(state, output, control, None, 1.0 / 60.0)
                test.assertTrue(bool(output.tendon_guide_active.numpy()[candidate]))
                with test.assertRaisesRegex(RuntimeError, "BOUND_INCOMPATIBLE"):
                    solver.check_tendon_material(output)
                if cells:
                    np.testing.assert_array_equal(
                        output.tendon_segment_material_length.numpy(), state.tendon_segment_material_length.numpy()
                    )
                    np.testing.assert_array_equal(
                        output._tendon_wrap_material_prefix.numpy(), state._tendon_wrap_material_prefix.numpy()
                    )


def test_direct_input_contract(test, device):
    """Reject unsupported material edits, gradient states, and mutable solver selection."""
    model = _world_material_model(device)
    for solver_type in (newton.solvers.SolverXPBD, newton.solvers.SolverVBD):
        solver = solver_type(model, iterations=1, tendon_material_direct=True)
        model.tendon_compliance.fill_(-0.01)
        with test.assertRaisesRegex(ValueError, "compliance"):
            solver.notify_model_changed(newton.ModelFlags.TENDON_PROPERTIES)
        with test.assertRaisesRegex(ValueError, "compliance"):
            solver_type(model, tendon_material_direct=True)
        model.tendon_compliance.fill_(0.01)
        solver.tendon_material_direct = False
        with test.assertRaisesRegex(ValueError, "Reconstruct"):
            solver.step(model.state(), model.state(), model.control(), None, 0.01)
    solver = newton.solvers.SolverVBD(model, iterations=1, tendon_material_direct=True)
    state, output = model.state(), model.state()
    control = model.control()
    fields = ("tendon_segment_material_length", "_tendon_initialized", "_tendon_material_failure")
    initial = [[getattr(s, field).numpy().copy() for field in fields] for s in (state, output)]
    for options in ({"iterations": 0}, {"iterations": -1}, {"integrate_with_external_rigid_solver": True}):
        with test.subTest(options=options):
            with test.assertRaisesRegex(ValueError, "Direct tendon"):
                newton.solvers.SolverVBD(model, tendon_material_direct=True, **options)
            name, value = next(iter(options.items()))
            original = getattr(solver, name)
            setattr(solver, name, value)
            for capture in (False, True) if wp.get_device(device).is_cuda else (False,):
                with test.subTest(capture=capture), test.assertRaisesRegex(ValueError, "Direct tendon"):
                    if capture:
                        with wp.ScopedCapture(device=device):
                            solver.step(state, output, control, None, 0.01)
                    else:
                        solver.step(state, output, control, None, 0.01)
            for s, expected in zip((state, output), initial, strict=True):
                for field, value in zip(fields, expected, strict=True):
                    np.testing.assert_array_equal(getattr(s, field).numpy(), value)
            setattr(solver, name, original)
    solver.step(state, output, control, None, 0.01)
    solver.check_tendon_material(output)
    np.testing.assert_allclose(
        solver.tendon_segment_material_tension.numpy(), (1.0 / 0.9 - 1.0) / 0.01, atol=1e-4, rtol=0.0
    )

    # State.requires_grad is derived from body/particle arrays, so use a body here.
    builder = newton.ModelBuilder()
    builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)))
    builder.color()
    grad_model = builder.finalize(device=device)
    for solver_type in (newton.solvers.SolverXPBD, newton.solvers.SolverVBD):
        solver = solver_type(grad_model, tendon_material_direct=True)
        a, b = grad_model.state(requires_grad=True), grad_model.state()
        for state_in, state_out in ((a, b), (b, a)):
            with test.assertRaisesRegex(NotImplementedError, "not differentiable"):
                solver.step(state_in, state_out, grad_model.control(), None, 0.01)


def test_stiff_pinhole_projection_matches_reference(test, device):
    """Resolve tiny strains on long spans before rest-length rounding loses force precision."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    points = [(-0.005, 0.0, -0.15)]
    points.extend((0.005 * np.cos(a), 0.0, 0.005 * np.sin(a)) for a in np.linspace(np.pi, 0.0, 9))
    points.append((0.005, 0.0, -0.15))
    builder.add_tendon(
        [
            newton.TendonGuide(
                body=-1,
                offset=point,
                guide_type=newton.TendonGuideType.ANCHOR
                if i in (0, len(points) - 1)
                else newton.TendonGuideType.PINHOLE,
                mu=0.25,
            )
            for i, point in enumerate(points)
        ],
        compliance=2.0e-8,
    )
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverXPBD(model, tendon_material_direct=True)
    solver._update_tendon_cone_rows(model, None, False)
    lengths = solver.tendon_segment_length.numpy().copy()
    rest = lengths.copy()
    rest[-1] -= np.float32(4e-6)
    solver.tendon_segment_route_rest_length.assign(rest)
    solver.tendon_segment_material_length_step.assign(rest)
    c = float(model.tendon_compliance.numpy()[0])
    trial = (lengths - rest).astype(np.float64)
    caps = solver.tendon_guide_cap_ratio.numpy()[1:-1].astype(np.float64)
    # Only the last segment was stretched. All interfaces slip toward it;
    # the capstan ratios fix the tension profile up to one scale.
    ratios = np.r_[1.0 / np.cumprod(caps[::-1])[::-1], 1.0]
    lo, hi = 0.0, float(trial[-1] / (c * rest[-1]))
    length64 = lengths.astype(np.float64)
    for _ in range(64):
        mid = (lo + hi) * 0.5
        if (length64 / (1.0 + c * mid * ratios)).sum() > rest.sum(dtype=np.float64):
            lo = mid
        else:
            hi = mid
    expected_tension = (lo + hi) * 0.5 * ratios
    solver._solve_tendon_material(None, None, None, 1 / 2400, damping_from_pose_delta=False, accepted_pose=True)
    projected = solver.tendon_segment_stretch.numpy().astype(np.float64)
    np.testing.assert_allclose(projected / ((length64 - projected) * c), expected_tension, atol=1e-5, rtol=1e-6)
    test.assertAlmostEqual(float(projected.sum()), float(trial.sum()), delta=5e-12)
    # Rest history is float32; its round trip must be within the actual per-span ULP.
    rebuilt = (lengths - solver.tendon_segment_material_length.numpy()).astype(np.float64)
    bound = np.spacing(rest).astype(np.float64) * 0.51
    test.assertTrue(np.all(abs(rebuilt - projected) <= bound))
    np.testing.assert_array_equal(solver._tendon_material_failure.numpy()[:, 0], 0)


def test_stiff_pinhole_body_force_balance(test, device):
    """Balance a 10 N load after body convergence rather than accepting a near-static pose alone."""
    with wp.ScopedDevice(device):
        for solver_type in (newton.solvers.SolverXPBD, newton.solvers.SolverVBD):
            with test.subTest(solver=solver_type.__name__):
                model, slider = build_stiff_pinhole_capstan(n_pinholes=9, mu=0.25)
                model.body_color_groups = [wp.array([body], dtype=int) for body in range(model.body_count)]
                options = {"joint_linear_relaxation": 0.8} if solver_type is newton.solvers.SolverXPBD else {}
                solver = solver_type(model, iterations=64, tendon_material_direct=True, **options)
                a, b = model.state(), model.state()
                control = model.control()
                force = np.zeros((model.body_count, 6), dtype=np.float32)
                force[slider, 2] = -10.0
                # Both buffers keep the same external pull.
                a.body_f.assign(force)
                b.body_f.assign(force)
                dt = 1 / 2400
                # Check the cold step and reuse of its persisted material history.
                for _ in range(2):
                    solver.step(a, b, control, None, dt)
                    a, b = b, a
                    solver.check_tendon_material(a)
                    tension = solver.tendon_segment_material_tension.numpy()
                    compliance = a.tendon_segment_material_length.numpy() * model.tendon_compliance.numpy()[0]
                    resolution = float(np.spacing(a.tendon_segment_material_length.numpy()[-1]) / compliance[-1])
                    test.assertLess(resolution, 0.75)
                    test.assertAlmostEqual(float(tension[-1]), 10.0, delta=resolution)
                    test.assertGreater(float(tension[0]), 0.4 * float(tension[-1]))
                    test.assertLess(float(tension[0]), 0.6 * float(tension[-1]))


class TestTendonMaterialTransfer(NewtonTestCase):
    def setUp(self):
        """Allow Warp's module-loading diagnostics while checking all other output."""
        self.allowOutputRegex(r"^Module .* load on device .*", stream="stdout")


for function in (
    test_rolling_trial_and_slide,
    test_damped_pinhole_and_disabled_connections,
    test_damping_preserves_sticking_material,
    test_damped_sliding_conserves_material,
    test_damped_isolated_span_preserves_rest_history,
    test_components_and_tendons_are_independent,
    test_inactive_slots_and_reactivation,
    test_failure_does_not_publish_partial_tendon,
    test_invalid_route_and_material_are_rejected,
    test_direct_missing_pinhole_connection_is_rejected,
    test_graph_replay_uses_current_trial,
    test_workspace_limits_each_anchor_component,
    test_rigidity_direct_friction_and_damping,
    test_rigidity_direct_damped_unloading,
    test_rigidity_direct_long_route_retry,
    test_rigidity_direct_mixed_sliding_blocks,
    test_material_candidate_rollback,
    test_damped_pinhole_matches_sweeps,
    test_settled_pinhole_transfer,
    test_xpbd_material_numerical_limits,
    test_uniform_tendon_pull_and_slide,
    test_uniform_material_notification,
    test_large_segment_compliance,
    test_uniform_zero_compliance,
    test_high_friction_matches_sweeps_without_retry,
    test_checked_sweep_fallback,
    test_oversized_tendon_keeps_sweep_progress,
    test_fallback_restarts_all_components,
    test_direct_steps_and_state_replay,
    test_direct_rest_edit_and_partial_reset,
    test_accepted_failure_follows_state,
    test_provisional_material_failure_can_retry,
    test_direct_dynamics_match_converged_sweeps,
    test_direct_dynamic_route_reactivation,
    test_direct_activation_rejects_material_deficit,
    test_wrap_failure_segment,
    test_coincident_bypass_without_material,
    test_elastic_sweeps_reject_material_deficit,
    test_direct_input_contract,
    test_stiff_pinhole_projection_matches_reference,
    test_stiff_pinhole_body_force_balance,
):
    add_function_test(TestTendonMaterialTransfer, function.__name__, function, devices=get_test_devices())

add_function_test(
    TestTendonMaterialTransfer,
    "test_direct_dynamic_route_signed_arc_inventory",
    partial(_check_dynamic_route_signed_arc_inventory, direct=True),
    devices=get_test_devices(),
)


for name, check in (
    ("test_direct_tendon_observables_after_rebound", _check_rebound),
    ("test_direct_routed_damping_during_pull_and_slide", _check_routed_damping),
):
    add_function_test(TestTendonMaterialTransfer, name, partial(check, direct=True), devices=get_test_devices())


add_function_test(
    TestTendonMaterialTransfer,
    "test_direct_damped_capstan_compliance_floor",
    partial(test_rigidity_direct_friction_and_damping, floored=True),
    devices=get_test_devices(),
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
