# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Canonical Coulomb-friction tests.

Two complementary tests share this file as the canonical friction benchmark:

  * ``test_friction_ramp`` — (mu, theta) grid of static ramps with a box on
    each. Each cell's expected behavior follows from its critical friction
    angle theta_crit = atan(mu):

      * theta < crit - margin: box at rest (~zero velocity, no displacement).
      * theta > crit + margin: box slides at least ``min_slide`` metres.

  * ``test_friction_stopping_distance`` — sliding boxes on flat ground decelerate
    under kinetic Coulomb friction and stop at d = v0^2 / (2 mu g). Provides
    the precise kinetic-friction oracle for Coulomb-cone solvers and a tight
    empirical regression envelope for compliant-ALM VBD contact friction.
"""

import math
import time
import unittest
from functools import partial
from typing import NamedTuple

import numpy as np
import warp as wp

import newton
from newton.tests.unittest_utils import (
    MUJOCO_MODULES,
    add_function_test,
    get_selected_cuda_test_devices,
    get_test_devices,
    requires,
)

# --- Scene / sim configuration ---

GRAVITY = -9.81
UP_AXIS = newton.Axis.Z

COL_PITCH = 2.5
ROW_PITCH = 6.0
GRID_Z = 2.0

RAMP_HX = 0.5
RAMP_HY = 2.5  # long enough that fast cells (low mu, high theta) stay on the ramp through measurement
RAMP_HZ = 0.05
# Flat slab so the box doesn't tip over on steep slopes — tipping needs tan(theta) > BOX_HY / BOX_HZ.
BOX_HX = 0.2
BOX_HY = 0.2
BOX_HZ = 0.05
BOX_GAP = 0.001  # initial offset above the ramp surface to avoid initial contact transient
VBD_STOPPING_CONTACT_KE = 1.0e6  # Near-rigid normal for VBD kinetic-friction oracle

SIM_DT = 1.0 / 60.0
SIM_SUBSTEPS = 30
# VBD takes its velocity from float32 positions, so 1800 Hz substeps cannot resolve a ramp cell's
# acceleration several meters from the origin: the box keeps its landing speed instead of sliding.
VBD_RAMP_SUBSTEPS = 2
SETTLE_FRAMES = 30  # 0.5 s, lets the contact-stiffness transient decay
MEASURE_FRAMES = 15  # 0.25 s window for sliding cells to accumulate a measurable displacement
VIEWER_FRAMES = 600

# Sweeps. Non-VBD solvers cover a wide mu range. VBD uses a denser low-mu
# sweep around the static/sliding transition, where finite-step errors are
# easiest to expose. Higher-mu kinetic accuracy is
# covered by test_friction_stopping_distance. Angles are capped at 40 deg
# because constraint-solver friction enforcement on a steep slope from rest
# is noisy near 50 deg. mu=1.00 therefore exercises only the static side.
_DEFAULT_MUS = (0.10, 0.30, 0.50, 0.70, 1.00)
_DEFAULT_ANGLES_DEG = (3.0, 10.0, 20.0, 30.0, 40.0)
_VBD_MUS = (0.10, 0.15, 0.20, 0.25, 0.30)
_VBD_ANGLES_DEG = (5.0, 7.5, 10.0, 12.5, 15.0, 17.5, 20.0)


# Thresholds. Below-crit cells: |v| < v_rest AND post-settle disp < eps_pos.
# Above-crit cells: post-settle disp >= min_slide (a sanity bound — the precise
# kinetic-friction oracle is in test_friction_stopping_distance).
class _Thresholds(NamedTuple):
    margin_deg: float
    v_rest: float
    eps_pos: float
    min_slide: float


_DEFAULT_THRESHOLDS = _Thresholds(margin_deg=2.0, v_rest=0.10, eps_pos=0.02, min_slide=0.02)

# --- Stopping-distance config ---

# Each box slides on its own static ground patch with matching mu (Newton averages
# mu at contact, so a shared ground would dilute the per-box mu).
STOPPING_V0 = 2.0
STOPPING_MUS = (0.20, 0.40, 0.70)
STOPPING_BOX_HALF = 0.25
STOPPING_PATCH_HX = 5.0  # comfortably exceeds d_stop(mu_min) ~ 1.02 m
STOPPING_PATCH_HY = 0.6
STOPPING_PATCH_HZ = 0.05
STOPPING_BOX_PITCH_Y = 5.0
STOPPING_SETTLE_FRAMES = 30
STOPPING_REST_FRAMES = 15  # 0.25 s window for averaging residual planar motion
STOPPING_REST_SPEED_MAX = 0.05  # m/s - sanity bound on average planar motion after stopping

_ROW_COLORS = (
    (0.90, 0.30, 0.30),
    (0.90, 0.65, 0.20),
    (0.85, 0.85, 0.20),
    (0.30, 0.75, 0.35),
    (0.30, 0.55, 0.90),
)


def build_friction_grid(device, mus, angles_deg, contact_kf=0.0):
    builder = newton.ModelBuilder(
        gravity=tuple(component * GRAVITY for component in UP_AXIS.to_vector()), up_axis=UP_AXIS
    )

    box_ids = []
    for row, mu in enumerate(mus):
        row_box_ids = []
        for col, angle_deg in enumerate(angles_deg):
            cfg = newton.ModelBuilder.ShapeConfig(collision_group=col + len(mus) * row + 1)
            cfg.mu = mu
            cfg.ke = 1.0e5
            cfg.kd = 1.0e3
            cfg.kf = contact_kf
            cfg.gap = 0.0
            cfg.color = _ROW_COLORS[row % len(_ROW_COLORS)]

            angle = math.radians(angle_deg)
            ramp_quat = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), float(angle))
            ramp_center = wp.vec3(float(col * COL_PITCH), float(row * ROW_PITCH), float(GRID_Z))

            builder.add_shape_box(
                body=-1,
                xform=wp.transform(p=ramp_center, q=ramp_quat),
                hx=RAMP_HX,
                hy=RAMP_HY,
                hz=RAMP_HZ,
                cfg=cfg,
            )

            ramp_up = wp.quat_rotate(ramp_quat, wp.vec3(0.0, 0.0, 1.0))
            box_center = ramp_center + (RAMP_HZ + BOX_HZ + BOX_GAP) * ramp_up
            box_id = builder.add_body(
                xform=wp.transform(p=box_center, q=ramp_quat),
                label=f"box_r{row}_c{col}",
            )
            builder.add_shape_box(body=box_id, hx=BOX_HX, hy=BOX_HY, hz=BOX_HZ, cfg=cfg)
            row_box_ids.append(box_id)

        box_ids.append(row_box_ids)

    builder.color()  # required for VBD
    model = builder.finalize(device=device)
    # Set conservative limit on number of contacts to avoid unnecessary allocations and work
    total_boxes = sum(len(row) for row in box_ids)
    model.rigid_contact_max = 8 * total_boxes
    return model, box_ids


def simulate(
    solver,
    model,
    state_0,
    state_1,
    control,
    collision_pipeline,
    contacts,
    num_frames,
    graph=None,
    substeps=SIM_SUBSTEPS,
):
    dt_sub = SIM_DT / substeps
    for _ in range(num_frames):
        if graph is not None:
            wp.capture_launch(graph)
            continue
        for _ in range(substeps):
            state_0.clear_forces()
            if contacts is not None:
                collision_pipeline.collide(state_0, contacts)
            solver.step(state_0, state_1, control, contacts, dt_sub)
            state_0, state_1 = state_1, state_0
    return state_0, state_1


def capture_frame(solver, model, state_0, state_1, control, collision_pipeline, contacts, substeps=SIM_SUBSTEPS):
    """Capture one frame on CUDA; launch overhead dominates these small scenes."""
    # An even substep count returns both states to their roles, so the graph replays as-is.
    assert substeps % 2 == 0
    if not (model.device.is_cuda and wp.is_mempool_enabled(model.device)):
        return None
    with wp.ScopedCapture(model.device) as capture:
        simulate(solver, model, state_0, state_1, control, collision_pipeline, contacts, 1, substeps=substeps)
    return capture.graph


def assert_grid_behavior(test, settle_q, final_q, final_qd, mus, angles_deg, box_ids, thresholds):
    failures = []

    for row, mu in enumerate(mus):
        crit_deg = math.degrees(math.atan(mu))
        for col, theta_deg in enumerate(angles_deg):
            bid = box_ids[row][col]
            v_final = float(np.linalg.norm(final_qd[bid, :3]))
            disp = float(np.linalg.norm(final_q[bid, :3] - settle_q[bid, :3]))
            tag = f"(mu={mu:.2f}, theta={theta_deg:.1f}deg, crit={crit_deg:.1f}deg)"

            if theta_deg < crit_deg - thresholds.margin_deg:
                if v_final >= thresholds.v_rest:
                    failures.append(f"{tag}: expected static but |v|={v_final:.4f} >= {thresholds.v_rest}")
                if disp >= thresholds.eps_pos:
                    failures.append(f"{tag}: expected static but disp={disp:.4f} >= {thresholds.eps_pos}")
            elif theta_deg > crit_deg + thresholds.margin_deg:
                if disp < thresholds.min_slide:
                    failures.append(f"{tag}: expected sliding but disp={disp:.4f} < {thresholds.min_slide}")

    if failures:
        test.fail("\n  ".join([f"{len(failures)} friction-ramp cell(s) failed:", *failures]))


def test_friction_ramp(
    test,
    device,
    solver_fn,
    mus,
    angles_deg,
    thresholds,
    native_contacts=False,
    contact_kf=0.0,
    substeps=SIM_SUBSTEPS,
):
    """Verify static and sliding behavior across a friction-ramp grid."""
    model, box_ids = build_friction_grid(device, mus, angles_deg, contact_kf=contact_kf)

    solver = solver_fn(model)
    state_0 = model.state()
    state_1 = model.state()
    control = model.control()
    if native_contacts:
        collision_pipeline = None
        contacts = None
    else:
        collision_pipeline = newton.CollisionPipeline(model)
        contacts = collision_pipeline.contacts()

    graph = capture_frame(solver, model, state_0, state_1, control, collision_pipeline, contacts, substeps)
    state_0, state_1 = simulate(
        solver, model, state_0, state_1, control, collision_pipeline, contacts, SETTLE_FRAMES, graph, substeps
    )
    settle_q = state_0.body_q.numpy().copy()

    state_0, state_1 = simulate(
        solver, model, state_0, state_1, control, collision_pipeline, contacts, MEASURE_FRAMES, graph, substeps
    )
    final_q = state_0.body_q.numpy()
    final_qd = state_0.body_qd.numpy()

    if np.any(np.isnan(final_q)) or np.any(np.isnan(final_qd)):
        test.fail("Simulation produced NaN values (numerical instability)")

    assert_grid_behavior(test, settle_q, final_q, final_qd, mus, angles_deg, box_ids, thresholds)


def build_stopping_distance_scene(device, contact_ke=1.0e5, contact_kf=0.0):
    """Boxes on per-box static ground patches with matching mu.

    Newton averages mu across the two contact shapes, so a shared ground would
    give effective mu = (mu_box + mu_patch) / 2. Per-box patches keep the
    effective mu equal to the per-box value.
    """
    builder = newton.ModelBuilder(
        gravity=tuple(component * GRAVITY for component in UP_AXIS.to_vector()), up_axis=UP_AXIS
    )

    box_ids = []
    for i, mu in enumerate(STOPPING_MUS):
        cfg = newton.ModelBuilder.ShapeConfig(collision_group=i + 1)
        cfg.mu = mu
        cfg.ke = contact_ke
        cfg.kd = 0.0
        cfg.kf = contact_kf
        cfg.gap = 0.0
        cfg.color = _ROW_COLORS[i % len(_ROW_COLORS)]

        patch_y = float(i * STOPPING_BOX_PITCH_Y)
        # Shift the patch forward so the box (starting at x=0) has the full
        # patch length ahead of it for stopping room.
        patch_x = STOPPING_PATCH_HX - 0.5
        builder.add_shape_box(
            body=-1,
            xform=wp.transform(p=wp.vec3(patch_x, patch_y, -STOPPING_PATCH_HZ), q=wp.quat_identity()),
            hx=STOPPING_PATCH_HX,
            hy=STOPPING_PATCH_HY,
            hz=STOPPING_PATCH_HZ,
            cfg=cfg,
        )
        box_id = builder.add_body(
            xform=wp.transform(p=wp.vec3(0.0, patch_y, STOPPING_BOX_HALF + BOX_GAP), q=wp.quat_identity()),
            label=f"box_mu{mu:.2f}",
        )
        builder.add_shape_box(
            body=box_id,
            hx=STOPPING_BOX_HALF,
            hy=STOPPING_BOX_HALF,
            hz=STOPPING_BOX_HALF,
            cfg=cfg,
        )
        box_ids.append(box_id)

    builder.color()  # required for VBD
    model = builder.finalize(device=device)
    # Set conservative limit on number of contacts to avoid unnecessary allocations and work
    model.rigid_contact_max = 8 * len(box_ids)
    return model, box_ids


def test_friction_stopping_distance(
    test, device, solver_fn, rel_tol, rest_speed_max, native_contacts=False, contact_ke=1.0e5, contact_kf=0.0
):
    """Verify a sliding box stops at d = v0^2 / (2 mu g).

    Three boxes at mu in STOPPING_MUS settle on matching ground patches, then
    start with v0 along world-X. Run for 1.5 * t_stop(mu_min) so every box has
    come to rest for Coulomb-cone solvers, then compare measured stopping
    distance against the analytical value and check average planar motion over
    a short trailing rest window.
    """
    model, box_ids = build_stopping_distance_scene(device, contact_ke=contact_ke, contact_kf=contact_kf)
    solver = solver_fn(model)

    state_0 = model.state()
    state_1 = model.state()
    control = model.control()
    is_mujoco = isinstance(solver, newton.solvers.SolverMuJoCo)
    collision_pipeline = None if native_contacts else newton.CollisionPipeline(model)
    contacts = collision_pipeline.contacts() if collision_pipeline is not None else None

    # Establish resting contacts so the measurement excludes landing impulses.
    graph = capture_frame(solver, model, state_0, state_1, control, collision_pipeline, contacts)
    state_0, state_1 = simulate(
        solver, model, state_0, state_1, control, collision_pipeline, contacts, STOPPING_SETTLE_FRAMES, graph
    )
    initial_q = state_0.body_q.numpy().copy()

    qd = state_0.body_qd.numpy()
    for bid in box_ids:
        qd[bid] = 0.0
        qd[bid, 0] = STOPPING_V0  # body_qd: [v_lin (0:3), omega (3:6)]
    state_0.body_qd.assign(qd)

    # MuJoCo integrates in generalized coordinates; sync joint state from body state
    # so the imposed body_qd takes effect.
    if is_mujoco:
        q_ik = wp.zeros_like(model.joint_q, device=device)
        qd_ik = wp.zeros_like(model.joint_qd, device=device)
        newton.eval_ik(model, state_0, q_ik, qd_ik)
        state_0.joint_q.assign(q_ik)
        state_0.joint_qd.assign(qd_ik)

    g = abs(GRAVITY)
    t_stop_max = STOPPING_V0 / (min(STOPPING_MUS) * g)
    num_frames = int(math.ceil(1.5 * t_stop_max / SIM_DT))

    state_0, state_1 = simulate(
        solver, model, state_0, state_1, control, collision_pipeline, contacts, num_frames, graph
    )

    final_q = state_0.body_q.numpy().copy()
    final_qd = state_0.body_qd.numpy().copy()

    # A trailing displacement is insensitive to one-frame normal contact jitter
    # while still detecting residual sliding after the stopping-distance check.
    state_0, state_1 = simulate(
        solver, model, state_0, state_1, control, collision_pipeline, contacts, STOPPING_REST_FRAMES, graph
    )
    rest_q = state_0.body_q.numpy()
    rest_qd = state_0.body_qd.numpy()

    if any(np.any(np.isnan(values)) for values in (final_q, final_qd, rest_q, rest_qd)):
        test.fail("Simulation produced NaN values (numerical instability)")

    rest_duration = STOPPING_REST_FRAMES * SIM_DT
    failures = []
    for bid, mu in zip(box_ids, STOPPING_MUS, strict=True):
        d_expected = STOPPING_V0 * STOPPING_V0 / (2.0 * mu * g)
        dx = final_q[bid, 0] - initial_q[bid, 0]
        dy = final_q[bid, 1] - initial_q[bid, 1]
        d_measured = float(math.sqrt(dx * dx + dy * dy))
        rel_err = (d_measured - d_expected) / d_expected
        rest_displacement = float(np.linalg.norm(rest_q[bid, :2] - final_q[bid, :2]))
        rest_speed = rest_displacement / rest_duration
        tag = f"(mu={mu:.2f})"
        if abs(rel_err) > rel_tol:
            failures.append(
                f"{tag}: d_measured={d_measured:.4f} m vs d_expected={d_expected:.4f} m "
                f"(rel_err={rel_err:+.2%}, tol={rel_tol:.0%})"
            )
        if rest_speed >= rest_speed_max:
            v_start = final_qd[bid, :3]
            v_end = rest_qd[bid, :3]
            failures.append(
                f"{tag}: average planar drift={rest_speed:.4f} m/s >= {rest_speed_max} "
                f"over {rest_duration:.2f} s rest window; "
                f"v_start_xyz=({v_start[0]:+.4f}, {v_start[1]:+.4f}, {v_start[2]:+.4f}) m/s, "
                f"v_end_xyz=({v_end[0]:+.4f}, {v_end[1]:+.4f}, {v_end[2]:+.4f}) m/s"
            )

    if failures:
        test.fail("\n  ".join([f"{len(failures)} stopping-distance failure(s):", *failures]))


# --- Solver matrix ---


def _make_kamino_scc_solver(model, *, unilateral_solver, sparse):
    """Exercise SCC friction through the public solver with Newton contacts."""
    config = newton.solvers.SolverKamino.Config(
        dynamics_solver="scc",
        sparse_jacobian=sparse,
        sparse_dynamics=sparse,
    )
    config.scc.unilateral_solver = unilateral_solver
    return newton.solvers.SolverKamino(model, config=config)


devices = get_test_devices()
cuda_devices = get_selected_cuda_test_devices()

# Featherstone and SemiImplicit use viscous (kf) friction rather than Coulomb,
# so the critical-angle criterion does not apply; excluded here.
# stopping_distance_rel_tol: per-solver tolerance on d_measured/d_expected. Coulomb-cone
# solvers (XPBD, MuJoCo) hit ~0.05-0.2% in practice. VBD still has finite-step and
# finite-iteration error, so keep a small empirical margin above the precise
# Coulomb stopping-distance oracle.
_SOLVERS = {
    "xpbd": {
        "factory": lambda model: newton.solvers.SolverXPBD(model, iterations=10),
        "mus": _DEFAULT_MUS,
        "angles_deg": _DEFAULT_ANGLES_DEG,
        "thresholds": _DEFAULT_THRESHOLDS,
        "stopping_distance_rel_tol": 0.01,
        "stopping_distance_rest_speed_max": STOPPING_REST_SPEED_MAX,
    },
    "mujoco_warp": {
        "factory": requires(*MUJOCO_MODULES)(
            lambda model: newton.solvers.SolverMuJoCo(
                model,
                use_mujoco_cpu=False,
                use_mujoco_contacts=False,
                njmax=800,
                nconmax=500,
                cone="elliptic",
                impratio=10.0,
                iterations=200,
                ls_iterations=100,
            )
        ),
        # Elliptic Newton contacts need nonzero kf to create friction rows.
        # For the stopping box, 1e4 is close to the gain from MuJoCo's native
        # friction rows and keeps the viscous tail within the distance tolerance.
        "friction_ramp_contact_kf": 1.0e4,
        "stopping_distance_contact_kf": 1.0e4,
        "mus": _DEFAULT_MUS,
        "angles_deg": _DEFAULT_ANGLES_DEG,
        "thresholds": _DEFAULT_THRESHOLDS,
        "stopping_distance_rel_tol": 0.01,
        "stopping_distance_rest_speed_max": STOPPING_REST_SPEED_MAX,
    },
    "mujoco_cpu": {
        "factory": requires(*MUJOCO_MODULES)(
            lambda model: newton.solvers.SolverMuJoCo(
                model,
                use_mujoco_cpu=True,
                cone="elliptic",
                impratio=10.0,
                iterations=200,
                ls_iterations=100,
            )
        ),
        "native_contacts": True,
        "mus": _DEFAULT_MUS,
        "angles_deg": _DEFAULT_ANGLES_DEG,
        "thresholds": _DEFAULT_THRESHOLDS,
        "stopping_distance_rel_tol": 0.01,
        "stopping_distance_rest_speed_max": STOPPING_REST_SPEED_MAX,
    },
    "vbd": {
        "factory": lambda model: newton.solvers.SolverVBD(
            model,
            iterations=40,
        ),
        "friction_ramp_substeps": VBD_RAMP_SUBSTEPS,
        "mus": _VBD_MUS,
        "angles_deg": _VBD_ANGLES_DEG,
        "thresholds": _DEFAULT_THRESHOLDS,
        "stopping_distance_contact_ke": VBD_STOPPING_CONTACT_KE,
        "stopping_distance_rel_tol": 0.02,
        "stopping_distance_rest_speed_max": STOPPING_REST_SPEED_MAX,
    },
    "kamino": {
        "factory": newton.solvers.SolverKamino,
        "mus": _DEFAULT_MUS,
        "angles_deg": _DEFAULT_ANGLES_DEG,
        "thresholds": _DEFAULT_THRESHOLDS,
        "stopping_distance_rel_tol": 0.01,
        "stopping_distance_rest_speed_max": STOPPING_REST_SPEED_MAX,
    },
}

_SOLVERS["mujoco_warp_newton_contacts"] = {
    **_SOLVERS["mujoco_warp"],
    "friction_ramp_contact_kf": 1.0e3,
    "stopping_distance_contact_kf": 0.0,
    # The low gain leaves a viscous tail outside the Coulomb distance tolerance.
    "run_stopping_distance": False,
}

for _backend in ("pgs", "apgd"):
    for _sparse in (False, True):
        _name = f"kamino_scc_{_backend}_{'sparse' if _sparse else 'dense'}"
        _SOLVERS[_name] = {
            **_SOLVERS["kamino"],
            "factory": partial(_make_kamino_scc_solver, unilateral_solver=_backend, sparse=_sparse),
        }


class TestRigidFrictionRamp(unittest.TestCase):
    def test_simulation_groups_use_separate_suites(self):
        """Keep the two long-running simulation groups independently schedulable."""
        ramp_tests = {name for name in dir(TestRigidFrictionRamp) if name.startswith("test_friction_ramp_")}
        stopping_tests = {
            name
            for name in dir(TestRigidFrictionStoppingDistance)
            if name.startswith("test_friction_stopping_distance_")
        }
        self.assertTrue(ramp_tests)
        self.assertTrue(stopping_tests)
        self.assertFalse(
            any(name.startswith("test_friction_stopping_distance_") for name in dir(TestRigidFrictionRamp))
        )

        self.assertIsNot(_RAMP_SUITES["kamino"], _RAMP_SUITES["vbd"])
        self.assertIsNot(_STOPPING_SUITES["kamino"], _STOPPING_SUITES["vbd"])

    def test_kamino_ramp_uses_full_grid(self):
        """Keep the full Kamino coefficient and angle sweep."""
        cfg = _SOLVERS["kamino"]
        self.assertEqual(cfg["mus"], _DEFAULT_MUS)
        self.assertEqual(cfg["angles_deg"], _DEFAULT_ANGLES_DEG)

    @unittest.skip("Visual debugging - run manually to view simulation")
    def test_view_friction_grid_xpbd(self):
        self._run_viewer("xpbd")

    @unittest.skip("Visual debugging - run manually to view simulation")
    def test_view_friction_grid_vbd(self):
        self._run_viewer("vbd")

    @unittest.skip("Visual debugging - run manually to view simulation")
    def test_view_friction_grid_mujoco_warp(self):
        self._run_viewer("mujoco_warp")

    @unittest.skip("Visual debugging - run manually to view simulation")
    def test_view_friction_grid_kamino(self):
        self._run_viewer("kamino")

    @unittest.skip("Visual debugging - run manually to view simulation")
    def test_view_stopping_distance_xpbd(self):
        self._run_stopping_distance_viewer("xpbd")

    @unittest.skip("Visual debugging - run manually to view simulation")
    def test_view_stopping_distance_vbd(self):
        self._run_stopping_distance_viewer("vbd")

    @unittest.skip("Visual debugging - run manually to view simulation")
    def test_view_stopping_distance_mujoco_warp(self):
        self._run_stopping_distance_viewer("mujoco_warp")

    @unittest.skip("Visual debugging - run manually to view simulation")
    def test_view_stopping_distance_kamino(self):
        self._run_stopping_distance_viewer("kamino")

    def _run_viewer(self, solver_name):
        device = wp.get_device("cuda:0")
        cfg = _SOLVERS[solver_name]

        model, _ = build_friction_grid(
            device, cfg["mus"], cfg["angles_deg"], contact_kf=cfg.get("friction_ramp_contact_kf", 0.0)
        )
        solver = cfg["factory"](model)
        state_0 = model.state()
        state_1 = model.state()
        control = model.control()
        if cfg.get("native_contacts", False):
            collision_pipeline = None
            contacts = None
        else:
            collision_pipeline = newton.CollisionPipeline(model)
            contacts = collision_pipeline.contacts()

        try:
            viewer = newton.viewer.ViewerGL()
            viewer.set_model(model)
            viewer.set_camera(pos=wp.vec3(6.0, -14.0, 10.0), pitch=-22.0, yaw=90.0)
        except Exception as e:
            self.skipTest(f"ViewerGL not available: {e}")
            return

        print(f"\nFriction-ramp grid with '{solver_name}' solver for {VIEWER_FRAMES} frames...")
        print("Close the viewer window or press Ctrl+C to stop.")

        sim_time = 0.0
        try:
            for _ in range(VIEWER_FRAMES):
                viewer.begin_frame(sim_time)
                viewer.log_state(state_0)
                if contacts is not None:
                    viewer.log_contacts(contacts, state_0)
                viewer.end_frame()

                state_0, state_1 = simulate(
                    solver,
                    model,
                    state_0,
                    state_1,
                    control,
                    collision_pipeline,
                    contacts,
                    1,
                    substeps=cfg.get("friction_ramp_substeps", SIM_SUBSTEPS),
                )
                sim_time += SIM_DT
                time.sleep(SIM_DT)
        except KeyboardInterrupt:
            print("\nStopped by user.")

    def _run_stopping_distance_viewer(self, solver_name):
        device = wp.get_device("cuda:0")
        cfg = _SOLVERS[solver_name]

        model, box_ids = build_stopping_distance_scene(
            device,
            contact_ke=cfg.get("stopping_distance_contact_ke", 1.0e5),
            contact_kf=cfg.get("stopping_distance_contact_kf", 0.0),
        )
        solver = cfg["factory"](model)
        state_0 = model.state()
        state_1 = model.state()
        control = model.control()
        is_mujoco = isinstance(solver, newton.solvers.SolverMuJoCo)
        collision_pipeline = None if cfg.get("native_contacts", False) else newton.CollisionPipeline(model)
        contacts = collision_pipeline.contacts() if collision_pipeline is not None else None

        qd = state_0.body_qd.numpy()
        for bid in box_ids:
            qd[bid, 0] = STOPPING_V0
        state_0.body_qd.assign(qd)

        if is_mujoco:
            q_ik = wp.zeros_like(model.joint_q, device=device)
            qd_ik = wp.zeros_like(model.joint_qd, device=device)
            newton.eval_ik(model, state_0, q_ik, qd_ik)
            state_0.joint_q.assign(q_ik)
            state_0.joint_qd.assign(qd_ik)

        try:
            viewer = newton.viewer.ViewerGL()
            viewer.set_model(model)
            viewer.set_camera(pos=wp.vec3(4.0, -12.0, 8.0), pitch=-25.0, yaw=90.0)
        except Exception as e:
            self.skipTest(f"ViewerGL not available: {e}")
            return

        print(f"\nStopping-distance scene with '{solver_name}' solver for {VIEWER_FRAMES} frames...")
        print("Close the viewer window or press Ctrl+C to stop.")

        sim_time = 0.0
        try:
            for _ in range(VIEWER_FRAMES):
                viewer.begin_frame(sim_time)
                viewer.log_state(state_0)
                if contacts is not None:
                    viewer.log_contacts(contacts, state_0)
                viewer.end_frame()

                state_0, state_1 = simulate(solver, model, state_0, state_1, control, collision_pipeline, contacts, 1)
                sim_time += SIM_DT
                time.sleep(SIM_DT)
        except KeyboardInterrupt:
            print("\nStopped by user.")


class TestRigidFrictionStoppingDistance(unittest.TestCase):
    """Stopping-distance simulations scheduled independently from ramp simulations."""


class TestRigidFrictionRampKamino(unittest.TestCase):
    """Kamino ramp simulation scheduled independently."""


class TestRigidFrictionRampVBD(unittest.TestCase):
    """VBD ramp simulation scheduled independently."""


class TestRigidFrictionStoppingDistanceKamino(unittest.TestCase):
    """Kamino stopping-distance simulation scheduled independently."""


class TestRigidFrictionStoppingDistanceVBD(unittest.TestCase):
    """VBD stopping-distance simulation scheduled independently."""


_RAMP_SUITES = {
    "kamino": TestRigidFrictionRampKamino,
    "vbd": TestRigidFrictionRampVBD,
}
_STOPPING_SUITES = {
    "kamino": TestRigidFrictionStoppingDistanceKamino,
    "vbd": TestRigidFrictionStoppingDistanceVBD,
}

for device in devices:
    for solver_name, cfg in _SOLVERS.items():
        if device.is_cpu and solver_name.startswith("mujoco_warp"):
            continue
        if device.is_cuda and solver_name == "mujoco_cpu":
            continue
        add_function_test(
            _RAMP_SUITES.get(solver_name, TestRigidFrictionRamp),
            f"test_friction_ramp_{solver_name}",
            test_friction_ramp,
            devices=[device],
            check_output=False,
            solver_fn=cfg["factory"],
            mus=cfg["mus"],
            angles_deg=cfg["angles_deg"],
            thresholds=cfg["thresholds"],
            native_contacts=cfg.get("native_contacts", False),
            contact_kf=cfg.get("friction_ramp_contact_kf", 0.0),
            substeps=cfg.get("friction_ramp_substeps", SIM_SUBSTEPS),
        )
        if not cfg.get("run_stopping_distance", True):
            continue
        add_function_test(
            _STOPPING_SUITES.get(solver_name, TestRigidFrictionStoppingDistance),
            f"test_friction_stopping_distance_{solver_name}",
            test_friction_stopping_distance,
            devices=[device],
            check_output=False,
            solver_fn=cfg["factory"],
            rel_tol=cfg["stopping_distance_rel_tol"],
            rest_speed_max=cfg["stopping_distance_rest_speed_max"],
            native_contacts=cfg.get("native_contacts", False),
            contact_ke=cfg.get("stopping_distance_contact_ke", 1.0e5),
            contact_kf=cfg.get("stopping_distance_contact_kf", 0.0),
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
