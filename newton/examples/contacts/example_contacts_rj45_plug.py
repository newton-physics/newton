# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Example SDF RJ45 Plug-Socket Insertion

Use the translation gizmo to move the plug toward the socket.
Click an axis arrow to slide along one axis, or a plane square
for two-axis motion. The latch deflects on entry and locks
the plug once fully inserted. Right-drag the latch down and back
to unplug.

In test mode, the first 100 frames exercise insertion and withdrawal
with the latch first engaged and then pressed.

Success criteria:
- A cable-attached RJ45 plug and matching socket appear.
- Drag the translation gizmo along the insertion axis: the latch deflects and the plug seats in the
  socket.
- The seated latch prevents simply withdrawing the plug.
- Right-drag the latch down and pull back, with or without the gizmo: the plug releases without
  passing through the socket walls.

Runs:
- `python -m newton.examples contacts_rj45_plug`
"""

import dataclasses
import logging

import numpy as np
import warp as wp
from pxr import Usd, UsdGeom

import newton
import newton.examples
import newton.usd
from newton.math import quat_between_vectors_robust
from newton.solvers import SolverVBD

logger = logging.getLogger(__name__)

CONTACT_KE = 1.0e5
CONTACT_KD = 0.0

SHAPE_CFG = newton.ModelBuilder.ShapeConfig(
    mu=0.0,
    ke=CONTACT_KE,
    kd=CONTACT_KD,
    gap=0.002,
    density=1.0e6,
    mu_torsional=0.0,
    mu_rolling=0.0,
)

# Picking commands an acceleration, so its force on the latch scales with the latch's inertia. A
# denser latch gets a press strong enough to hold it down against its return spring while the plug
# is pulled out.
LATCH_SHAPE_CFG = dataclasses.replace(SHAPE_CFG, density=30.0 * SHAPE_CFG.density)

MESH_SDF_MAX_RESOLUTION = 128
MESH_SDF_NARROW_BAND_RANGE = (-2.0 * SHAPE_CFG.gap, 2.0 * SHAPE_CFG.gap)

PLUG_Y_OFFSET = -0.025

CABLE_RADIUS = 0.00325
CABLE_KINEMATIC_COUNT = 4  # first N rod bodies are inside the plug and follow it
SOCKET_OPACITY = 0.35

# Contact parameters for cable and ground plane (tuned for VBD).
CABLE_MU = 2.0

# Latch revolute-joint tuning.
LATCH_LIMIT_LOWER = -0.2  # max inward deflection [rad]
LATCH_LIMIT_UPPER = 0.3  # max outward deflection [rad]
LATCH_SPRING_KE = 0.15  # angular return-spring stiffness [N*m/rad]
LATCH_SPRING_KD = 0.03  # angular return-spring damping [N*m*s/rad]
LATCH_LIMIT_KD = 1.0e-4  # angular limit damping [N*m*s/rad]


@wp.kernel
def _apply_gizmo_force(
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_f: wp.array[wp.spatial_vector],
    body_mass: wp.array[float],
    pick_target: wp.array[wp.vec3],
    stiffness: float,
    damping: float,
    pick_body: wp.array[int],
    plug_idx: int,
    latch_idx: int,
    gravity: wp.vec3,
):
    """Apply the gizmo spring to the plug and latch, and cancel their gravity.

    The spring pulls the plug toward ``pick_target[0]``, and gives the latch the same acceleration so
    it moves with the plug. The body the viewer picks, ``pick_body[0]``, gets no gizmo force: the pick
    drives it, while the gizmo keeps driving the other body. Gravity is canceled on both bodies, so
    only the cable sags.
    """
    # Cancel gravity for plug and latch unconditionally.
    anti_g0 = -gravity * body_mass[plug_idx]
    anti_g1 = -gravity * body_mass[latch_idx]
    wp.atomic_add(body_f, plug_idx, wp.spatial_vector(anti_g0, wp.vec3(0.0)))
    wp.atomic_add(body_f, latch_idx, wp.spatial_vector(anti_g1, wp.vec3(0.0)))

    target = pick_target[0]
    picked_body = pick_body[0]

    pos0 = wp.transform_get_translation(body_q[plug_idx])
    mass0 = body_mass[plug_idx]
    mult0 = 10.0 + mass0

    if picked_body != plug_idx:
        vel0 = wp.spatial_top(body_qd[plug_idx])
        f0 = mult0 * (stiffness * (target - pos0) - damping * vel0)
        wp.atomic_add(body_f, plug_idx, wp.spatial_vector(f0, wp.vec3(0.0)))

    if picked_body != latch_idx:
        vel1 = wp.spatial_top(body_qd[latch_idx])
        mass1 = body_mass[latch_idx]
        spring_accel = (target - pos0) * (mult0 * stiffness / mass0)
        f1 = spring_accel * mass1 - vel1 * ((10.0 + mass1) * damping)
        wp.atomic_add(body_f, latch_idx, wp.spatial_vector(f1, wp.vec3(0.0)))


@wp.kernel
def _sync_cable_anchors(
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    plug_idx: int,
    anchor_indices: wp.array[int],
    anchor_offsets: wp.array[wp.vec3],
    anchor_rotations: wp.array[wp.quat],
):
    """Copy the plug transform into kinematic cable bodies."""
    tid = wp.tid()
    plug_tf = body_q[plug_idx]
    plug_pos = wp.transform_get_translation(plug_tf)
    plug_rot = wp.transform_get_rotation(plug_tf)
    idx = anchor_indices[tid]
    anchor_world = plug_pos + wp.quat_rotate(plug_rot, anchor_offsets[tid])
    cable_rot = wp.normalize(wp.mul(plug_rot, anchor_rotations[tid]))
    body_q[idx] = wp.transform(anchor_world, cable_rot)
    body_qd[idx] = wp.spatial_vector(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


@wp.kernel
def _align_cable_orientations(
    body_q: wp.array[wp.transform],
    cable_body_idx: wp.array[int],
    cable_next_idx: wp.array[int],
    cable_next_start_offsets: wp.array[wp.vec3],
):
    """Swing-correct each dynamic cable capsule to its deformed segment direction.

    Keeps the body origin (capsule midpoint/COM) fixed and only updates
    the rotation so +Z points toward the next capsule's start endpoint.
    """
    tid = wp.tid()
    bi = cable_body_idx[tid]
    bi_next = cable_next_idx[tid]

    tf = body_q[bi]
    pos = wp.transform_get_translation(tf)
    rot = wp.transform_get_rotation(tf)

    next_tf = body_q[bi_next]
    next_pos = wp.transform_get_translation(next_tf)
    next_rot = wp.transform_get_rotation(next_tf)
    seg = next_pos + wp.quat_rotate(next_rot, cable_next_start_offsets[tid]) - pos
    seg_len = wp.length(seg)
    if seg_len < 1.0e-10:
        return
    d = seg / seg_len

    z_current = wp.quat_rotate(rot, wp.vec3(0.0, 0.0, 1.0))
    q_swing = quat_between_vectors_robust(z_current, d)
    rot_new = wp.normalize(wp.mul(q_swing, rot))

    body_q[bi] = wp.transform(pos, rot_new)


def _load_mesh(stage, prim_path: str) -> tuple[newton.Mesh, wp.vec3]:
    """Load a mesh from USD, center at prim origin, and build SDF.

    Returns:
        Tuple of (mesh, prim_pos) where prim_pos is the prim world-space
        translation [m], usable as the body/shape position.
    """
    prim = stage.GetPrimAtPath(prim_path)
    usd_mesh = newton.usd.get_mesh(prim, load_normals=True)

    tf = newton.usd.get_transform(prim, local=False)
    prim_pos = wp.transform_get_translation(tf)

    vertices = np.array(usd_mesh.vertices, dtype=np.float32)
    indices = np.array(usd_mesh.indices, dtype=np.int32)
    normals = np.array(usd_mesh.normals, dtype=np.float32) if usd_mesh.normals is not None else None

    mesh = newton.Mesh(vertices, indices, normals=normals)
    mesh.build_sdf(
        max_resolution=MESH_SDF_MAX_RESOLUTION,
        narrow_band_range=MESH_SDF_NARROW_BAND_RANGE,
        margin=SHAPE_CFG.gap,
    )
    return mesh, prim_pos


def _load_cable_centerline(stage) -> tuple[wp.vec3, ...]:
    """Load cable centerline from the ``/World/CableCurve`` BasisCurves prim.

    Returns world-space positions with :data:`PLUG_Y_OFFSET` applied.
    """
    prim = stage.GetPrimAtPath("/World/CableCurve")
    all_points = UsdGeom.BasisCurves(prim).GetPointsAttr().Get()

    tf = newton.usd.get_transform(prim, local=False)
    prim_pos = wp.transform_get_translation(tf)

    return tuple(
        wp.vec3(
            float(p[0]) + float(prim_pos[0]),
            float(p[1]) + float(prim_pos[1]) + PLUG_Y_OFFSET,
            float(p[2]) + float(prim_pos[2]),
        )
        for p in all_points
    )


class Example:
    def __init__(self, viewer, args=None):
        self.fps = 60
        self.frame_dt = 1.0 / self.fps
        self.sim_time = 0.0
        self.sim_substeps = 6
        self.sim_dt = self.frame_dt / self.sim_substeps

        self.viewer = viewer
        self.pick_stiffness = 50.0
        self.pick_damping = 10.0

        usd_path = newton.examples.get_asset("rj45_plug.usd")
        stage = Usd.Stage.Open(usd_path)

        socket_mesh, sc = _load_mesh(stage, "/World/Socket")
        plug_mesh, pc = _load_mesh(stage, "/World/Plug")
        latch_mesh, lc = _load_mesh(stage, "/World/Latch")

        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        builder.rigid_gap = 0.005

        builder.add_ground_plane()

        # Socket (static body)
        socket_shape = builder.add_shape_mesh(
            -1,
            mesh=socket_mesh,
            xform=wp.transform(sc, wp.quat_identity()),
            cfg=SHAPE_CFG,
            opacity=SOCKET_OPACITY,
            label="socket",
        )

        # Plug (dynamic body, offset along -Y insertion axis)
        plug_pos = wp.vec3(pc[0], pc[1] + PLUG_Y_OFFSET, pc[2])
        self._plug_body = builder.add_link(
            xform=wp.transform(plug_pos, wp.quat_identity()),
            label="plug",
        )
        plug_shape = builder.add_shape_mesh(
            self._plug_body,
            mesh=plug_mesh,
            cfg=SHAPE_CFG,
        )

        # Latch (dynamic body, same Y offset as plug)
        latch_pos = wp.vec3(lc[0], lc[1] + PLUG_Y_OFFSET, lc[2])
        self._latch_body = builder.add_link(
            xform=wp.transform(latch_pos, wp.quat_identity()),
            label="latch",
        )
        latch_shape = builder.add_shape_mesh(
            self._latch_body,
            mesh=latch_mesh,
            cfg=LATCH_SHAPE_CFG,
        )
        connector_shapes = (socket_shape, plug_shape, latch_shape)

        # D6 joint: world -> plug (free translation, locked rotation)
        JointDof = newton.ModelBuilder.JointDofConfig
        d6_joint = builder.add_joint_d6(
            parent=-1,
            child=self._plug_body,
            linear_axes=(
                JointDof(axis=(1.0, 0.0, 0.0)),
                JointDof(axis=(0.0, 1.0, 0.0)),
                JointDof(axis=(0.0, 0.0, 1.0)),
            ),
            angular_axes=None,
            parent_xform=wp.transform(plug_pos, wp.quat_identity()),
            child_xform=wp.transform_identity(),
        )

        # Revolute joint: plug -> latch (hinge along -X axis)
        rev_joint = builder.add_joint_revolute(
            parent=self._plug_body,
            child=self._latch_body,
            axis=(-1.0, 0.0, 0.0),
            parent_xform=wp.transform(lc - pc, wp.quat_identity()),
            child_xform=wp.transform_identity(),
            target_ke=LATCH_SPRING_KE,
            target_kd=LATCH_SPRING_KD,
            limit_lower=LATCH_LIMIT_LOWER,
            limit_upper=LATCH_LIMIT_UPPER,
            limit_kd=LATCH_LIMIT_KD,
            collision_filter_parent=True,
        )

        builder.add_articulation([d6_joint, rev_joint])

        cable_points = _load_cable_centerline(stage)
        rod = newton.Rod(cable_points, radius=CABLE_RADIUS)
        cable_quats = [wp.quat(*(float(value) for value in frame)) for frame in rod.quaternions]
        bend_stiffness = 1.0e1

        rod_bodies, _ = builder.add_rod(
            rod=rod,
            cfg=dataclasses.replace(
                builder.default_shape_cfg,
                ke=CONTACT_KE,
                kd=CONTACT_KD,
                mu=CABLE_MU,
            ),
            bend_stiffness=bend_stiffness,
            bend_damping=1.0e0,
            label="cable",
        )

        # Collision-filter cable segments that overlap the plug at rest.
        for body_idx in rod_bodies[:CABLE_KINEMATIC_COUNT]:
            for cable_shape in builder.body_shapes[body_idx]:
                for conn_shape in connector_shapes:
                    builder.add_shape_collision_filter_pair(cable_shape, conn_shape)

        # Lock the kinematic prefix and the far cable end.
        for idx in (*rod_bodies[:CABLE_KINEMATIC_COUNT], rod_bodies[-1]):
            builder.body_mass[idx] = 0.0
            builder.body_inv_mass[idx] = 0.0
            builder.body_inertia[idx] = wp.mat33(0.0)
            builder.body_inv_inertia[idx] = wp.mat33(0.0)

        anchor_body_ids = tuple(rod_bodies[:CABLE_KINEMATIC_COUNT])
        anchor_offsets = tuple(
            0.5 * (cable_points[i] + cable_points[i + 1]) - plug_pos for i in range(CABLE_KINEMATIC_COUNT)
        )
        anchor_rots = tuple(cable_quats[i] for i in range(CABLE_KINEMATIC_COUNT))

        builder.color()
        self.model = builder.finalize()

        self._cable_anchor_indices = wp.array(anchor_body_ids, dtype=int, device=self.model.device)
        self._cable_anchor_offsets = wp.array(anchor_offsets, dtype=wp.vec3, device=self.model.device)
        self._cable_anchor_rotations = wp.array(anchor_rots, dtype=wp.quat, device=self.model.device)

        # Endpoint alignment: include the last kinematic body so it aims toward
        # the first dynamic body's start endpoint after deformation. The
        # kinematic prefix is reset by _sync_cable_anchors before each solve;
        # dynamic body rotations carry into the next collision pass.
        align_start = max(CABLE_KINEMATIC_COUNT - 1, 0)
        align_bodies = tuple(rod_bodies[align_start:-1])
        align_next = tuple(rod_bodies[align_start + 1 :])
        align_next_start_offsets = tuple(
            wp.vec3(0.0, 0.0, -0.5 * float(wp.length(cable_points[i + 2] - cable_points[i + 1])))
            for i in range(align_start, len(rod_bodies) - 1)
        )
        self._cable_align_indices = wp.array(align_bodies, dtype=int, device=self.model.device)
        self._cable_align_next = wp.array(align_next, dtype=int, device=self.model.device)
        self._cable_align_next_start_offsets = wp.array(
            align_next_start_offsets, dtype=wp.vec3, device=self.model.device
        )
        self._cable_align_count = len(align_bodies)

        self.viewer.set_model(self.model)
        self.viewer.picking_enabled = True

        self.viewer.set_camera(
            pos=wp.vec3(0.125, plug_pos[1] - 0.025, 0.03),
            pitch=-10.0,
            yaw=180.0,
        )
        self.viewer.camera_speed = 0.2

        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()
        self.collision_pipeline = newton.CollisionPipeline(self.model)
        self.contacts = self.collision_pipeline.contacts()

        self._initial_body_q = self.state_0.body_q.numpy().copy()

        self.solver = SolverVBD(
            self.model,
            iterations=12,
            rigid_body_contact_buffer_size=256,
        )

        self._rest_pos = plug_pos
        self.gizmo_tf = wp.transform(plug_pos, wp.quat_identity())

        self._pick_body = wp.array([-1], dtype=int, device=self.model.device)
        self._pick_target = wp.zeros(1, dtype=wp.vec3, device=self.model.device)
        self._gravity = wp.vec3(*self.model.gravity.numpy()[-1])

        # The null viewer has no mouse. Capture the same picking spring used by the interactive viewer.
        self._test_picking = newton.viewer.Picking(self.model) if getattr(args, "test", False) else None
        self._min_latch_angle = 0.0

        self.capture()

    def capture(self):
        with wp.ScopedCapture() as capture:
            self.simulate()
        self.graph = capture.graph

    def simulate(self):
        for _ in range(self.sim_substeps):
            self.state_0.clear_forces()
            wp.launch(
                kernel=_apply_gizmo_force,
                dim=1,
                inputs=(
                    self.state_0.body_q,
                    self.state_0.body_qd,
                    self.state_0.body_f,
                    self.model.body_mass,
                    self._pick_target,
                    self.pick_stiffness,
                    self.pick_damping,
                    self._pick_body,
                    self._plug_body,
                    self._latch_body,
                    self._gravity,
                ),
                device=self.model.device,
            )
            if self._test_picking is not None:
                self._test_picking.apply_force(self.state_0)
            else:
                self.viewer.apply_forces(self.state_0)

            # Teleport kinematic cable bodies to follow the plug before the
            # solver runs, so joint constraints at the boundary see the
            # correct anchor positions and rest-relative rotations.
            wp.launch(
                kernel=_sync_cable_anchors,
                dim=CABLE_KINEMATIC_COUNT,
                inputs=(
                    self.state_0.body_q,
                    self.state_0.body_qd,
                    self._plug_body,
                    self._cable_anchor_indices,
                    self._cable_anchor_offsets,
                    self._cable_anchor_rotations,
                ),
                device=self.model.device,
            )
            self.collision_pipeline.collide(self.state_0, self.contacts)
            self.solver.step(self.state_0, self.state_1, self.control, self.contacts, self.sim_dt)
            self.state_0, self.state_1 = self.state_1, self.state_0

            # Snap each capsule's +Z to the next capsule's start endpoint so
            # collision/render geometry follows the deformed centerline.
            wp.launch(
                kernel=_align_cable_orientations,
                dim=self._cable_align_count,
                inputs=(
                    self.state_0.body_q,
                    self._cable_align_indices,
                    self._cable_align_next,
                    self._cable_align_next_start_offsets,
                ),
                device=self.model.device,
            )

    def step(self):
        gp = wp.transform_get_translation(self.gizmo_tf)

        picking = self._test_picking or getattr(self.viewer, "picking", None)
        picked_body = picking.pick_body if picking is not None else -1

        self._pick_body.assign([picked_body])
        self._pick_target.assign([gp])

        if self.graph:
            wp.capture_launch(self.graph)
        else:
            self.simulate()

        self.sim_time += self.frame_dt

        counts = self.solver.body_body_contact_counts.numpy()
        buf = self.solver.body_body_contact_buffer_pre_alloc
        overflow = np.where(counts > buf)[0]
        if len(overflow):
            for i in overflow:
                label = self.model.body_label[i] if hasattr(self.model, "body_label") else i
                logger.warning(
                    "Contact overflow on body %s (idx=%d): %d contacts (buffer=%d)", label, i, counts[i], buf
                )

        # Snap gizmo to the plug when the user isn't dragging it.
        gizmo_active = bool(getattr(self.viewer, "gizmo_is_using", False))
        if not gizmo_active:
            plug_tf = self.state_0.body_q.numpy()[self._plug_body]
            if picked_body >= 0:
                snap = wp.vec3(*plug_tf[:3])
            else:
                snap = wp.vec3(self._rest_pos[0], plug_tf[1], self._rest_pos[2])
            self.gizmo_tf[:] = wp.transform(snap, wp.quat_identity())

    def render(self):
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_gizmo("plug", self.gizmo_tf, rotate=())
        self.viewer.log_state(self.state_0)
        self.viewer.log_contacts(self.contacts, self.state_0)
        self.viewer.end_frame()

    def test_post_step(self):
        """Verify that the latch resists an axial pull until pressed."""
        frame = round(self.sim_time / self.frame_dt)
        if frame > 100:
            return

        body_q = self.state_0.body_q.numpy()
        plug = body_q[self._plug_body]
        latch = body_q[self._latch_body]
        seat_y = self._rest_pos[1] - PLUG_Y_OFFSET
        gap = seat_y - plug[1]
        lateral = np.hypot(plug[0] - self._rest_pos[0], plug[2] - self._rest_pos[2])
        assert lateral < 0.001, f"Plug moved {lateral * 1000:.2f} mm off axis at frame {frame}"
        relative = wp.quat_inverse(wp.quat(*plug[3:])) * wp.quat(*latch[3:])
        angle = wp.quat_twist_angle_signed(wp.vec3(-1.0, 0.0, 0.0), relative)

        # Aim 5 mm past the seated pose to load the spring, then pull back to the starting position.
        self.gizmo_tf[:] = wp.transform(self._rest_pos, wp.quat_identity())
        if frame < 50:
            self.gizmo_tf[1] = seat_y + 0.005
            self._min_latch_angle = min(self._min_latch_angle, angle)
        elif frame == 50:
            assert self._min_latch_angle < -0.08, "Latch did not deflect on insertion"
            assert abs(gap) < 0.001, f"Plug did not seat (gap {gap * 1000:.2f} mm)"
        elif frame <= 60:
            assert abs(gap) < 0.001, f"Plug slipped out with the latch engaged (gap {gap * 1000:.2f} mm)"

        if frame == 60:
            # Pick the exposed tip from above and press straight down. Only the gizmo pulls back.
            origin = wp.vec3(*latch[:3]) + wp.vec3(0.0, -0.012, 0.020)
            self._test_picking.pick(self.state_0, origin, wp.vec3(0.0, 0.0, -1.0))
            assert self._test_picking.pick_body == self._latch_body, "Pick missed the latch"
            self._test_picking.pick_target -= wp.vec3(0.0, 0.0, 0.015)
        elif frame == 80:
            # A gizmo disabled during picking can still withdraw the plug once the pick ends.
            assert gap > 0.0015, f"Plug did not move while pressing the latch (gap {gap * 1000:.2f} mm)"
            assert angle < -0.08, f"Latch did not depress (angle {angle:.3f} rad)"
            self._test_picking.release()
        elif frame == 100:
            # The plug tip sits about 10 mm inside the socket when seated.
            assert gap > 0.015, f"Plug did not clear the socket (gap {gap * 1000:.2f} mm)"

    def test_final(self):
        body_q = self.state_0.body_q.numpy()
        initial_q = self._initial_body_q
        for i in range(len(body_q)):
            assert np.all(np.isfinite(body_q[i])), f"Body {i} has non-finite transform"
            drift = np.linalg.norm(body_q[i] - initial_q[i])
            assert drift < 1.0, f"Body {i} drifted {drift:.4f} from initial transform"


if __name__ == "__main__":
    viewer, args = newton.examples.init()
    newton.examples.run(Example(viewer, args), args)
