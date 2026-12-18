# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Body-pair contact reduction ("contact compiler").

Multi-shape bodies multiply narrow-phase candidates: a foot approximated by 7
cylinders emits up to 28 points against the ground and up to 49 against another
such foot. The body-pair reduction pass approximates each body-pair/normal-bin
patch with one depth slot and six sampled footprint-support slots, so the
registered contact count reflects the physical patch more closely than the
collider decomposition. Directional sampling has no shape-independent support
bound.

The tests here assert both halves of the contract:

* the registered count drops on multi-shape pairs (and why: interior points of
  a single flat patch are the ones discarded), and
* ordinary reduced rows work across Newton-contact consumers, solver-owned
  pipelines, and coupled streams. SolverSteel's settling conformance lives
  in ``newton/tests/steel/test_contact_reduction.py``.
"""

import unittest
import unittest.mock

import numpy as np
import warp as wp

import newton
from newton._src.geometry.contact_reduction_body_pairs import build_reduction_group_pair_bound
from newton._src.geometry.contact_reduction_global import (
    GROUP_CELL_COORD_MAX,
    _group_pos_key,
    encode_oct,
    register_group_contacts_kernel,
)
from newton._src.sim.contacts import Contacts
from newton.geometry import HydroelasticSDF
from newton.solvers.experimental.coupled import SolverCoupled
from newton.tests.steel._fixtures import printf_capture_is_reliable
from newton.tests.unittest_utils import MUJOCO_MODULES, StdOutCapture, requires

DT = 1.0 / 240.0


def _cylinder_foot(builder, pos, mass=1.0, num_cyl=7, radius=0.02, half_height=0.015):
    """One free body whose collision is ``num_cyl`` small cylinders in a row.

    Mimics the URDF-exported G1 foot: several primitive colliders on one link,
    all reaching the ground at nearly the same height, so a plane contact
    produces a multiple of ``num_cyl`` candidate contacts for a single patch.
    """
    body = builder.add_body(xform=wp.transform(wp.vec3(*pos), wp.quat_identity()), mass=mass)
    for i in range(num_cyl):
        x = (i - (num_cyl - 1) / 2.0) * (2.2 * radius)
        builder.add_shape_cylinder(
            body,
            xform=wp.transform(wp.vec3(x, 0.0, 0.0), wp.quat_identity()),
            radius=radius,
            half_height=half_height,
        )
    return body


def _free_jointed_foot(builder, pos, num_cyl=7, radius=0.02, half_height=0.015):
    """A cylinder-row foot with its free articulation written explicitly.

    ``ModelBuilder.add_body`` creates the same free articulation as a
    convenience. This expanded form is useful in tests that need to contrast
    free-root routing with non-free propagation paths.
    """
    link = builder.add_link(xform=wp.transform(wp.vec3(*pos), wp.quat_identity()))
    for i in range(num_cyl):
        x = (i - (num_cyl - 1) / 2.0) * (2.2 * radius)
        builder.add_shape_cylinder(
            link,
            xform=wp.transform(wp.vec3(x, 0.0, 0.0), wp.quat_identity()),
            radius=radius,
            half_height=half_height,
        )
    joint = builder.add_joint_free(parent=-1, child=link)
    builder.add_articulation([joint])
    return link


def _prismatic_jointed_foot(builder, pos, num_cyl=7, radius=0.02, half_height=0.015):
    """A cylinder-row foot on a world-rooted prismatic joint.

    Unlike a single-link free articulation, this is a non-free articulation.
    Contacts on it must therefore take the articulated propagation-row path in
    every propagation response mode.
    """
    link = builder.add_link()
    for i in range(num_cyl):
        x = (i - (num_cyl - 1) / 2.0) * (2.2 * radius)
        builder.add_shape_cylinder(
            link,
            xform=wp.transform(wp.vec3(x, 0.0, 0.0), wp.quat_identity()),
            radius=radius,
            half_height=half_height,
        )
    joint = builder.add_joint_prismatic(
        parent=-1,
        child=link,
        axis=newton.Axis.Z,
        parent_xform=wp.transform(wp.vec3(*pos), wp.quat_identity()),
        child_xform=wp.transform_identity(),
        limit_lower=-1.0,
        limit_upper=1.0,
    )
    builder.add_articulation([joint])
    return link


def _same_articulation_scissor(builder):
    """Build two overlapping sibling links in one non-free articulation."""
    no_collision = builder.default_shape_cfg.copy()
    no_collision.has_shape_collision = False
    no_collision.collision_group = 0

    base = builder.add_link()
    builder.add_shape_box(base, hx=0.04, hy=0.04, hz=0.04, cfg=no_collision)
    joints = [
        builder.add_joint_revolute(
            parent=-1,
            child=base,
            axis=newton.Axis.Z,
            parent_xform=wp.transform(wp.vec3(0.0, 0.0, 0.5), wp.quat_identity()),
            child_xform=wp.transform_identity(),
        )
    ]
    for side in (-1.0, 1.0):
        link = builder.add_link()
        # The siblings overlap. Three slightly overlapping boxes on each link
        # make several box-box manifolds for one body pair, guaranteeing that
        # body-pair reduction has more than one manifold's worth of real work.
        for x in (-0.06, 0.0, 0.06):
            builder.add_shape_box(
                link,
                xform=wp.transform(wp.vec3(x, 0.0, 0.0), wp.quat_identity()),
                hx=0.05,
                hy=0.04,
                hz=0.04,
            )
        joints.append(
            builder.add_joint_revolute(
                parent=base,
                child=link,
                axis=newton.Axis.Z,
                parent_xform=wp.transform(wp.vec3(0.06, side * 0.02, 0.0), wp.quat_identity()),
                child_xform=wp.transform(wp.vec3(-0.12, 0.0, 0.0), wp.quat_identity()),
                collision_filter_parent=False,
            )
        )
    builder.add_articulation(joints)
    return base


def _plate_stack_model(worlds, plates, grid=4, half_thickness=0.01, tile=0.02):
    """Replicated flush stacks of plates on a ground plane; each plate is one body of ``grid x grid`` boxes."""
    template = newton.ModelBuilder()
    offset = (grid - 1) * tile
    for k in range(plates):
        body = template.add_body(
            xform=wp.transform(wp.vec3(0.0, 0.0, half_thickness * (2 * k + 1)), wp.quat_identity()), mass=1.0
        )
        for i in range(grid):
            for j in range(grid):
                template.add_shape_box(
                    body,
                    xform=wp.transform(wp.vec3(2 * tile * i - offset, 2 * tile * j - offset, 0.0), wp.quat_identity()),
                    hx=tile,
                    hy=tile,
                    hz=half_thickness,
                )
    builder = newton.ModelBuilder()
    builder.replicate(template, worlds, spacing=(2.0, 2.0, 0.0))
    builder.add_ground_plane()
    return builder.finalize(device=wp.get_device())


def _collide_capturing_output(pipeline, state, contacts, passes=1):
    """Run collision passes and return the device printf output they produce, or ``None`` where it is not captured."""
    check_output = printf_capture_is_reliable()
    wp.synchronize()
    capture = StdOutCapture()
    if check_output:
        capture.begin()
    try:
        for _ in range(passes):
            pipeline.collide(state, contacts)
        wp.synchronize()
    finally:
        output = capture.end() if check_output else None
    return output


def _sphere_grid_body(builder, pos, n=5, spacing=0.05, radius=0.01, mass=1.0, center_dz=0.0):
    """One free body with an ``n x n`` grid of sphere colliders on its underside.

    Resting on a plane this emits ``n * n`` same-normal contacts -- one flat
    patch whose only irredundant members are the grid's outer ring (hull) and
    the deepest point. ``center_dz`` lowers the center sphere.
    """
    body = builder.add_body(xform=wp.transform(wp.vec3(*pos), wp.quat_identity()), mass=mass)
    for i in range(n):
        for j in range(n):
            builder.add_shape_sphere(
                body,
                xform=wp.transform(
                    wp.vec3(
                        (i - (n - 1) / 2.0) * spacing,
                        (j - (n - 1) / 2.0) * spacing,
                        center_dz if (i, j) == (n // 2, n // 2) else 0.0,
                    ),
                    wp.quat_identity(),
                ),
                radius=radius,
            )
    return body


def _speculative_ring_body(
    builder,
    pos,
    *,
    base_half=0.015,
    base_hz=0.0015,
    ring_radius=0.028,
    ring_n=8,
    ring_lift=0.002,
    ring_half=0.003,
    ring_hz=0.01,
    mass=0.04,
):
    """Thin base slab ringed by boxes raised ``ring_lift`` above it: a tumbler.

    The ring emits speculative candidates further out than every touching base
    contact.  The touching face is at ``pos.z - base_hz``.
    """
    body = builder.add_body(xform=wp.transform(wp.vec3(*pos), wp.quat_identity()), mass=mass)
    builder.add_shape_box(body, hx=base_half, hy=base_half, hz=base_hz)
    for k in range(ring_n):
        a = 2.0 * np.pi * (k + 0.5) / ring_n
        z = -base_hz + ring_lift + ring_hz
        builder.add_shape_box(
            body,
            xform=wp.transform(wp.vec3(ring_radius * np.cos(a), ring_radius * np.sin(a), z), wp.quat_identity()),
            hx=ring_half,
            hy=ring_half,
            hz=ring_hz,
        )
    return body


def _world_gaps(model, state, contacts):
    """Canonical signed separation of every live contact (positive = speculative)."""
    n = int(contacts.rigid_contact_count.numpy()[0])
    s0 = contacts.rigid_contact_shape0.numpy()[:n]
    s1 = contacts.rigid_contact_shape1.numpy()[:n]
    p0 = contacts.rigid_contact_point0.numpy()[:n]
    p1 = contacts.rigid_contact_point1.numpy()[:n]
    nrm = contacts.rigid_contact_normal.numpy()[:n]
    m0 = contacts.rigid_contact_margin0.numpy()[:n]
    m1 = contacts.rigid_contact_margin1.numpy()[:n]
    shape_body = model.shape_body.numpy()
    body_q = state.body_q.numpy()

    def to_world(shape, p):
        b = shape_body[shape]
        if b < 0:
            return p
        pos, quat = body_q[b][:3], body_q[b][3:7]
        u = np.array(quat[:3])
        return pos + p + 2.0 * np.cross(u, np.cross(u, p) + quat[3] * p)

    w0 = np.array([to_world(s0[k], p0[k]) for k in range(n)]).reshape(n, 3)
    w1 = np.array([to_world(s1[k], p1[k]) for k in range(n)]).reshape(n, 3)
    gaps = np.einsum("ij,ij->i", nrm, w1 - w0) - m0 - m1
    return gaps, 0.5 * (w0 + w1)


def _max_angular_hole(points_xy, center_xy):
    """Largest angular gap [rad] between consecutive points seen from ``center_xy``."""
    if len(points_xy) < 2:
        return 2.0 * np.pi
    ang = np.sort(np.arctan2(points_xy[:, 1] - center_xy[1], points_xy[:, 0] - center_xy[0]))
    holes = np.diff(np.concatenate([ang, [ang[0] + 2.0 * np.pi]]))
    return float(holes.max())


@wp.kernel
def _group_pos_key_kernel(points: wp.array[wp.vec2], cell_size: float, out: wp.array[wp.uint64]):
    i = wp.tid()
    out[i] = _group_pos_key(points[i], cell_size)


@wp.kernel
def _encode_oct_kernel(normals: wp.array[wp.vec3], out: wp.array[wp.vec2]):
    tid = wp.tid()
    out[tid] = encode_oct(normals[tid])


def _encode_oct(normal):
    """Octahedral-encode one unit normal the way the reducer stages it."""
    out = wp.zeros(1, dtype=wp.vec2)
    wp.launch(_encode_oct_kernel, dim=1, inputs=[wp.array([normal], dtype=wp.vec3), out])
    return out.numpy()[0]


def _make_pipeline(model, reduce_body_pairs, *, reduce_mesh_contacts=True, body_pair_verify=False, **kwargs):
    config_kwargs = {
        name: kwargs.pop(f"body_pair_{name}")
        for name in ("cell_size", "hashtable_size_factor", "material_attributes")
        if f"body_pair_{name}" in kwargs
    }
    deterministic = kwargs.pop("deterministic", True)
    pipeline = newton.CollisionPipeline(
        model,
        broad_phase="nxn",
        deterministic=wp.DeterministicMode.RUN_TO_RUN if deterministic else wp.DeterministicMode.NOT_GUARANTEED,
        reduce_contacts=reduce_mesh_contacts,
        body_pair_reduction=(
            newton.CollisionPipeline.BodyPairReductionConfig(**config_kwargs) if reduce_body_pairs else None
        ),
        **kwargs,
    )
    if body_pair_verify:
        pipeline._body_pair_reducer.verify = True
    return pipeline


def _collide_once(model, state, reduce_body_pairs, **kwargs):
    pipeline = _make_pipeline(model, reduce_body_pairs, **kwargs)
    contacts = pipeline.contacts()
    pipeline.collide(state, contacts)
    return contacts


def _contact_snapshot(contacts):
    """Return (count, shape0, shape1, normal, point0) copies of the active contacts."""
    n = int(contacts.rigid_contact_count.numpy()[0])
    return (
        n,
        contacts.rigid_contact_shape0.numpy()[:n].copy(),
        contacts.rigid_contact_shape1.numpy()[:n].copy(),
        contacts.rigid_contact_normal.numpy()[:n].copy(),
        contacts.rigid_contact_point0.numpy()[:n].copy(),
    )


def _full_contact_rows(contacts, *, canonical=False):
    """Return rows over every solver-visible rigid-contact input field.

    The materialized length is clamped to capacity because Newton deliberately
    preserves an over-capacity raw counter for diagnostics.  Buffer order is
    retained by default because sequential PGS can observe it.
    """
    raw_count = int(contacts.rigid_contact_count.numpy()[0])
    n = min(raw_count, contacts.rigid_contact_max)
    cols = [
        contacts.rigid_contact_shape0.numpy()[:n],
        contacts.rigid_contact_shape1.numpy()[:n],
        contacts.rigid_contact_point0.numpy()[:n],
        contacts.rigid_contact_point1.numpy()[:n],
        contacts.rigid_contact_offset0.numpy()[:n],
        contacts.rigid_contact_offset1.numpy()[:n],
        contacts.rigid_contact_normal.numpy()[:n],
        contacts.rigid_contact_margin0.numpy()[:n],
        contacts.rigid_contact_margin1.numpy()[:n],
        contacts.rigid_contact_point_id.numpy()[:n],
    ]
    for name in ("rigid_contact_stiffness", "rigid_contact_damping", "rigid_contact_friction"):
        arr = getattr(contacts, name, None)
        if arr is not None:
            cols.append(arr.numpy()[:n])
    rows = []
    for k in range(n):
        row = []
        for col in cols:
            row.extend(round(float(x), 6) for x in np.atleast_1d(col[k]))
        rows.append(tuple(row))
    return sorted(rows) if canonical else rows


def _world_points0(model, state, contacts):
    """World positions of contact witness points on shape0's body."""
    n = int(contacts.rigid_contact_count.numpy()[0])
    s0 = contacts.rigid_contact_shape0.numpy()[:n]
    p0 = contacts.rigid_contact_point0.numpy()[:n]
    shape_body = model.shape_body.numpy()
    body_q = state.body_q.numpy()
    out = np.zeros((n, 3))
    for k in range(n):
        b = shape_body[s0[k]]
        if b < 0:
            out[k] = p0[k]
            continue
        q = body_q[b]
        pos, quat = q[:3], q[3:7]
        x, y, z, w = quat
        v = p0[k]
        # quaternion rotate (xyzw)
        u = np.array([x, y, z])
        out[k] = pos + v + 2.0 * np.cross(u, np.cross(u, v) + w * v)
    return out


def _two_cluster_body(builder, spread=1.0):
    """One rigid body with two 9-sphere feet ``spread`` apart on the same plane.

    Nine contacts per cluster exceed the 7-slot budget, so each cluster is
    both fully represented (deepest + extremes) AND strictly reduced --
    the plank settle test asserts the latter to stay non-vacuous.
    """
    body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.0095), wp.quat_identity()), mass=2.0)
    for end in (-spread / 2.0, spread / 2.0):
        for i, j in ((0, 0), (1, 0), (0, 1), (1, 1), (2, 0), (2, 1), (0, 2), (1, 2), (2, 2)):
            builder.add_shape_sphere(
                body,
                xform=wp.transform(wp.vec3(end + 0.03 * i, 0.03 * j, 0.0), wp.quat_identity()),
                radius=0.01,
            )
    return body


def _undamped(solver):
    """Turn off the default angular damping of the free roots."""
    solver._rigid_body_angular_damping.zero_()
    return solver


class TestBodyPairReductionCounts(unittest.TestCase):
    """Registered contacts drop to patch-descriptive sets on multi-shape pairs."""

    def test_default_reduction_is_scale_independent(self):
        """Reduce uniformly scaled compound boxes without a length parameter or cell clamping."""
        counts = []
        for scale in (0.01, 1.0, 100.0):
            builder = newton.ModelBuilder()
            cfg = builder.default_shape_cfg.copy()
            cfg.gap = 0.0
            cfg.margin = 0.0
            body = builder.add_body(xform=wp.transform((0.0, 0.0, 0.52 * scale), wp.quat_identity()))
            builder.add_shape_box(body, hx=0.5 * scale, hy=0.5 * scale, hz=0.5 * scale, cfg=cfg)
            for i in range(12):
                for j in range(12):
                    builder.add_shape_box(
                        body,
                        xform=wp.transform(
                            ((i - 5.5) * scale / 12, (j - 5.5) * scale / 12, -0.5 * scale),
                            wp.quat_identity(),
                        ),
                        hx=scale / 24,
                        hy=scale / 24,
                        hz=0.0201 * scale,
                        cfg=cfg,
                    )
            builder.add_ground_plane(cfg=cfg)
            model = builder.finalize(device=wp.get_device())
            pipeline = _make_pipeline(model, True)
            contacts = pipeline.contacts()
            state = model.state()
            pipeline.collide(state, contacts)
            counts.append(int(contacts.rigid_contact_count.numpy()[0]))
            self.assertLess(counts[-1], 12 * 12 * 4)
            self.assertEqual(pipeline._body_pair_reducer.stats()["cell_clamp_events"], 0)
            points = _world_points0(model, state, contacts) / scale
            np.testing.assert_allclose(points[:, :2].min(axis=0), (-0.5, -0.5), atol=1e-5)
            np.testing.assert_allclose(points[:, :2].max(axis=0), (0.5, 0.5), atol=1e-5)
        self.assertEqual(counts, [counts[0]] * len(counts))

    def _check_default_depth_coverage(self, depth_offset, *, preserve_all=False):
        builder = newton.ModelBuilder()
        cfg = builder.default_shape_cfg.copy()
        cfg.gap = 0.0
        cfg.margin = 0.0
        body = builder.add_body(xform=wp.transform((0.0, 0.0, 0.5199), wp.quat_identity()))
        builder.add_shape_box(body, hx=0.5, hy=0.5, hz=0.5, cfg=cfg)
        for x, y in ((-0.04, -0.04), (-0.04, 0.04), (0.04, -0.04), (0.04, 0.04)):
            builder.add_shape_box(
                body,
                xform=wp.transform((x, y, -0.5), wp.quat_identity()),
                hx=0.005,
                hy=0.005,
                hz=0.02,
                cfg=cfg,
            )
        pad = builder.add_shape_box(
            body,
            xform=wp.transform((0.02, 0.02, -0.5 + depth_offset), wp.quat_identity()),
            hx=0.001,
            hy=0.001,
            hz=0.02,
            cfg=cfg,
        )
        builder.add_ground_plane(cfg=cfg)
        model = builder.finalize(device=wp.get_device())
        pipeline = _make_pipeline(model, True)
        contacts = pipeline.contacts()
        state = model.state()
        pipeline.collide(state, contacts)
        n, s0, s1, *_ = _contact_snapshot(contacts)
        self.assertGreater(n, 0)
        kept_pad_contacts = np.count_nonzero((s0 == pad) | (s1 == pad))
        self.assertGreater(kept_pad_contacts, 0, "shallower touching pad lost every contact")
        if preserve_all:
            _, raw_s0, raw_s1, *_ = _contact_snapshot(_collide_once(model, state, False))
            self.assertEqual(kept_pad_contacts, np.count_nonzero((raw_s0 == pad) | (raw_s1 == pad)))
        return pipeline._body_pair_reducer.stats()["coverage_fallback_contacts"]

    def test_default_separates_shallower_interior_patch(self):
        """Keep a shallow pad in its own depth bucket within a shared voxel."""
        self.assertEqual(self._check_default_depth_coverage(5.0e-5), 0)

    def test_default_preserves_aliased_depth_bands(self):
        """Keep every contact on a shallow pad whose depth band aliases."""
        self.assertGreater(self._check_default_depth_coverage(4.0e-5, preserve_all=True), 0)

    def test_default_reduces_tilted_compound_plate_contacts(self):
        """Resolve depth variation across a tilted stack without a frame-wide fallback."""
        model = _plate_stack_model(worlds=1, plates=4, grid=8)
        model.shape_gap.fill_(0.001)
        state = model.state()
        poses = state.body_q.numpy()
        poses[:, 2] -= 0.0001 * np.arange(len(poses))
        poses[1::2, 3:7] = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), 0.002)
        state.body_q.assign(poses)

        raw = _collide_once(model, state, False)
        raw_count = int(raw.rigid_contact_count.numpy()[0])
        self.assertGreater(raw_count, 3000)
        self.assertLess(raw_count, raw.rigid_contact_max)

        pipeline = _make_pipeline(model, True)
        reduced = pipeline.contacts()
        pipeline.collide(state, reduced)
        kept = int(reduced.rigid_contact_count.numpy()[0])
        stats = pipeline._body_pair_reducer.stats()
        self.assertEqual(stats["fallback_frames"], 0)
        self.assertLess(stats["coverage_fallback_contacts"], raw_count // 5)
        self.assertGreater(kept, 0)
        self.assertLess(kept, raw_count // 2)

    def test_default_reduces_margin_surface_contacts(self):
        """Reduce a flat sphere patch whose margin surfaces extend beyond its core bounds."""
        builder = newton.ModelBuilder()
        builder.default_shape_cfg.margin = 0.001
        _sphere_grid_body(builder, (0.0, 0.0, 0.0095), n=9, spacing=0.03)
        builder.add_ground_plane()
        model = builder.finalize(device=wp.get_device())
        state = model.state()
        pipeline = _make_pipeline(model, True)
        contacts = pipeline.contacts()
        pipeline.collide(state, contacts)
        stats = pipeline._body_pair_reducer.stats()
        self.assertEqual(stats["sum_contacts_in"], 81)
        self.assertGreater(stats["sum_contacts_kept"], 0)
        self.assertLess(stats["sum_contacts_kept"], stats["sum_contacts_in"])
        points = _world_points0(model, state, contacts)
        np.testing.assert_allclose(points[:, :2].min(axis=0), (-0.12, -0.12), atol=1e-6)
        np.testing.assert_allclose(points[:, :2].max(axis=0), (0.12, 0.12), atol=1e-6)

    def test_stats_doc_tracks_packed_cell_range(self):
        """Keep the public clamp telemetry contract aligned with its bit layout."""
        self.assertIn(f"+/-{GROUP_CELL_COORD_MAX} range", newton.CollisionPipeline.body_pair_reduction_stats.__doc__)

    def _grid_on_plane(self, reduce_body_pairs):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        # off-origin placement is deliberate: cells are measured from the pair's
        # own reference body, so distance from the world origin must not matter
        # spheres just touching the plane; the center one is uniquely deepest
        _sphere_grid_body(builder, (5.13, 5.07, 0.0095), center_dz=-0.002)
        builder.add_ground_plane()
        model = builder.finalize(device=wp.get_device())
        state = model.state()
        # one spatial cell: this test asserts the tight single-patch slot bound
        return model, state, _collide_once(model, state, reduce_body_pairs, body_pair_cell_size=10.0)

    def test_flat_patch_keeps_extremes_and_deepest(self):
        """Reduce a 25-point flat patch to at most 7 while keeping its footprint.

        The 5x5 sphere grid on a plane is one patch with one normal. The pass
        must keep no more than the per-bin slot count (6 spatial extremes + 1
        deepest), and the kept points must still span the patch: the bounding
        box of the kept footprint must cover most of the original one, and the
        deepest contact of the pair must survive.
        """
        model, state, base = self._grid_on_plane(reduce_body_pairs=False)
        n_base, *_ = _contact_snapshot(base)
        self.assertGreaterEqual(n_base, 25)

        model2, state2, red = self._grid_on_plane(reduce_body_pairs=True)
        n_red, *_ = _contact_snapshot(red)
        self.assertLessEqual(n_red, 7)
        self.assertGreaterEqual(n_red, 3)

        pts_base = _world_points0(model, state, base)
        pts_red = _world_points0(model2, state2, red)
        for axis in (0, 1):
            span_base = pts_base[:, axis].max() - pts_base[:, axis].min()
            span_red = pts_red[:, axis].max() - pts_red[:, axis].min()
            self.assertGreaterEqual(span_red, 0.7 * span_base)
        # The center is interior to the footprint, so only the depth slot can keep it.
        center_dist = np.linalg.norm(pts_red[:, :2] - np.array([5.13, 5.07]), axis=1)
        self.assertLess(center_dist.min(), 1.0e-3, "deepest contact was dropped")

    def test_two_normal_patches_never_merge(self):
        """Keep both patches when one body touches ground and wall simultaneously.

        A body with sphere colliders near a floor and near a vertical wall has
        two normal clusters in the same body pair... reduction must keep
        representatives of BOTH normals -- collapsing them into one patch would
        delete a support direction entirely.
        """
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.05), wp.quat_identity()), mass=1.0)
        for i in range(4):
            builder.add_shape_sphere(
                body,
                xform=wp.transform(wp.vec3(0.02 * i, 0.0, -0.0405), wp.quat_identity()),
                radius=0.01,
            )
        # second cluster of shapes near a box acting as a wall
        for i in range(4):
            builder.add_shape_sphere(
                body,
                xform=wp.transform(wp.vec3(-0.0405, 0.0, -0.02 * i), wp.quat_identity()),
                radius=0.01,
            )
        # static wall box to the -x side, floor below
        builder.add_shape_box(
            -1,
            xform=wp.transform(wp.vec3(-0.11, 0.0, 0.0), wp.quat_identity()),
            hx=0.06,
            hy=0.5,
            hz=0.5,
        )
        builder.add_ground_plane()
        model = builder.finalize(device=wp.get_device())
        state = model.state()

        red = _collide_once(model, state, reduce_body_pairs=True)
        n, _s0, _s1, normals, _ = _contact_snapshot(red)
        self.assertGreater(n, 0)
        # classify kept normals: floor-ish (+z) vs wall-ish (+/-x)
        up = np.abs(normals @ np.array([0.0, 0.0, 1.0])) > 0.7
        side = np.abs(normals @ np.array([1.0, 0.0, 0.0])) > 0.7
        self.assertTrue(up.any(), "floor patch was dropped entirely")
        self.assertTrue(side.any(), "wall patch was dropped entirely")

    def test_single_contact_untouched(self):
        """Pass a lone sphere-on-plane contact through unchanged.

        One sphere emits one contact; there is nothing to reduce and the pass
        must not perturb the contact's data.
        """
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.0095), wp.quat_identity()), mass=1.0)
        builder.add_shape_sphere(body, radius=0.01)
        builder.add_ground_plane()
        model = builder.finalize(device=wp.get_device())
        state = model.state()

        base = _collide_once(model, state, reduce_body_pairs=False)
        red = _collide_once(model, state, reduce_body_pairs=True)
        nb, _s0b, _s1b, nrmb, p0b = _contact_snapshot(base)
        nr, _s0r, _s1r, nrmr, p0r = _contact_snapshot(red)
        self.assertEqual(nb, nr)
        np.testing.assert_allclose(np.sort(p0b, axis=0), np.sort(p0r, axis=0), atol=1e-7)
        np.testing.assert_allclose(np.sort(nrmb, axis=0), np.sort(nrmr, axis=0), atol=1e-7)

    def test_seven_cylinder_foot_on_plane(self):
        """Collapse the 7-cylinder foot's plane manifold to a patch-descriptive set.

        This is the measured G1 pathology in miniature: ~4 points per cylinder
        against the plane for one flat patch. After reduction the pair must
        register at most 7 contacts, and the deepest candidate must be kept.
        """
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        _cylinder_foot(builder, (5.13, 5.07, 0.0149))  # slightly penetrating, inside one cell
        builder.add_ground_plane()
        model = builder.finalize(device=wp.get_device())
        state = model.state()

        base = _collide_once(model, state, reduce_body_pairs=False)
        # one spatial cell: the foot spans two default cells, this asserts the per-cell bound
        red = _collide_once(model, state, reduce_body_pairs=True, body_pair_cell_size=10.0)
        n_base, *_ = _contact_snapshot(base)
        n_red, *_ = _contact_snapshot(red)
        self.assertGreaterEqual(n_base, 7)
        self.assertLessEqual(n_red, 7)
        self.assertLess(n_red, n_base)

    def test_deterministic_output(self):
        """Produce an identical kept set on repeated collides of the same state."""
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        _cylinder_foot(builder, (0.0, 0.0, 0.0149))
        builder.add_ground_plane()
        model = builder.finalize(device=wp.get_device())
        state = model.state()

        pipeline = _make_pipeline(model, True)
        contacts = pipeline.contacts()
        pipeline.collide(state, contacts)
        snap1 = _contact_snapshot(contacts)
        pipeline.collide(state, contacts)
        snap2 = _contact_snapshot(contacts)
        self.assertEqual(snap1[0], snap2[0])
        np.testing.assert_array_equal(snap1[1], snap2[1])
        np.testing.assert_array_equal(snap1[2], snap2[2])
        np.testing.assert_allclose(snap1[3], snap2[3], atol=0.0)
        np.testing.assert_allclose(snap1[4], snap2[4], atol=0.0)


class TestBodyPairReductionGuarantees(unittest.TestCase):
    """Unsupported configurations are rejected at construction or solver start."""

    def _foot_model(self):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        _cylinder_foot(builder, (0.0, 0.0, 0.020))
        builder.add_ground_plane()
        return builder.finalize(device=wp.get_device())

    def test_config_enables_body_pair_stage(self):
        """Enable body-pair reduction through its own argument, leaving reduce_contacts alone."""
        model = self._foot_model()
        config = newton.CollisionPipeline.BodyPairReductionConfig()
        pipeline = newton.CollisionPipeline(model, broad_phase="nxn", body_pair_reduction=config)
        self.assertTrue(pipeline.reduce_contacts)
        self.assertIs(pipeline.body_pair_reduction, config)
        self.assertIsNotNone(pipeline._body_pair_reducer)
        plain = newton.CollisionPipeline(model, broad_phase="nxn")
        self.assertIsNone(plain.body_pair_reduction)
        self.assertIsNone(plain._body_pair_reducer)

    def test_sap_and_nxn_reduce_whatever_pair_array_the_model_carries(self):
        """Reduce with SAP and NXN even when the model's explicit pair array is empty or unset.

        Those broad phases collide by topology, not by the model's pair array, so
        the pipeline must not take an empty array as proof there is nothing to reduce.
        An explicit broad phase on the empty array is the control.
        """
        for pairs in (None, "empty"):
            model = self._foot_model()
            model.shape_contact_pairs = None if pairs is None else wp.empty(0, dtype=wp.vec2i, device=model.device)
            state = model.state()
            for broad_phase in ("nxn", "sap"):
                with self.subTest(pairs=pairs, broad_phase=broad_phase):
                    pipeline = newton.CollisionPipeline(
                        model,
                        broad_phase=broad_phase,
                        rigid_contact_max=1024,
                        body_pair_reduction=newton.CollisionPipeline.BodyPairReductionConfig(),
                    )
                    contacts = pipeline.contacts()
                    pipeline.collide(state, contacts)
                    stats = pipeline._body_pair_reducer.stats()
                    self.assertGreater(stats["sum_contacts_in"], 0, "group reduction was skipped")
                    self.assertLess(stats["sum_contacts_kept"], stats["sum_contacts_in"])
                    self.assertEqual(int(contacts.rigid_contact_count.numpy()[0]), stats["sum_contacts_kept"])
        explicit = newton.CollisionPipeline(
            model,
            broad_phase="explicit",
            rigid_contact_max=1024,
            body_pair_reduction=newton.CollisionPipeline.BodyPairReductionConfig(),
        )
        contacts = explicit.contacts()
        explicit.collide(state, contacts)
        self.assertEqual(int(contacts.rigid_contact_count.numpy()[0]), 0)

    def test_mixed_scene_reduces_only_primitive_contacts(self):
        """Group a compound foot's contacts while a mesh body's contacts keep mesh reduction."""
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        _cylinder_foot(builder, (0.0, 0.0, 0.020))
        mesh_body = builder.add_body(xform=wp.transform(wp.vec3(1.0, 0.0, 0.249), wp.quat_identity()))
        mesh = newton.Mesh.create_box(0.25, 0.25, 0.25, duplicate_vertices=False, compute_inertia=False)
        mesh_shape = builder.add_shape_mesh(mesh_body, mesh=mesh)
        builder.add_ground_plane()
        model = builder.finalize(device=wp.get_device())
        state = model.state()

        def mesh_and_other_rows(body_pair_reduction):
            pipeline = newton.CollisionPipeline(
                model,
                broad_phase="nxn",
                deterministic=wp.DeterministicMode.RUN_TO_RUN,
                body_pair_reduction=body_pair_reduction,
            )
            contacts = pipeline.contacts()
            pipeline.collide(state, contacts)
            rows = _full_contact_rows(contacts)
            mesh_rows = [row for row in rows if mesh_shape in (int(row[0]), int(row[1]))]
            return pipeline, mesh_rows, len(rows) - len(mesh_rows)

        _, plain_mesh, plain_other = mesh_and_other_rows(None)
        reduced, reduced_mesh, reduced_other = mesh_and_other_rows(newton.CollisionPipeline.BodyPairReductionConfig())
        stats = reduced._body_pair_reducer.stats()
        self.assertGreater(len(plain_mesh), 0)
        self.assertEqual(reduced_mesh, plain_mesh, "body-pair reduction changed the mesh contacts")
        self.assertEqual(stats["sum_contacts_in"], plain_other)
        self.assertEqual(stats["sum_contacts_kept"], reduced_other)
        self.assertLess(reduced_other, plain_other, "the compound foot was not reduced")

    def test_unreduced_mesh_contacts_pass_through(self):
        """Deliver unreduced mesh contacts unchanged when mesh reduction is off."""
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.249), wp.quat_identity()))
        mesh = newton.Mesh.create_box(0.25, 0.25, 0.25, duplicate_vertices=False, compute_inertia=False)
        builder.add_shape_mesh(body, mesh=mesh)
        builder.add_ground_plane()
        model = builder.finalize(device=wp.get_device())
        state = model.state()
        rows = []
        for body_pair_reduction in (None, newton.CollisionPipeline.BodyPairReductionConfig()):
            pipeline = newton.CollisionPipeline(
                model,
                broad_phase="nxn",
                deterministic=wp.DeterministicMode.RUN_TO_RUN,
                reduce_contacts=False,
                body_pair_reduction=body_pair_reduction,
            )
            contacts = pipeline.contacts()
            pipeline.collide(state, contacts)
            rows.append(_full_contact_rows(contacts))
        self.assertGreater(len(rows[0]), 0)
        self.assertEqual(rows[1], rows[0])

    def test_mesh_contacts_keep_shape_pair_reduction(self):
        """Leave mesh contacts to mesh reduction; only primitive and convex contacts reduce by group.

        A body of four mesh tiles produces only mesh contacts, so body-pair
        reduction must deliver exactly mesh reduction's rows and stage none.
        """
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        body = builder.add_body(
            xform=wp.transform(wp.vec3(0.0, 0.0, -0.0005), wp.quat_identity()),
            mass=1.0,
            inertia=wp.mat33(np.eye(3) * 1.0e-3),
        )
        # Twelve-by-twelve is deliberately denser than mesh reduction's per-pair
        # voxel and normal-slot budget, so that reduction is observable.
        grid_size = 12
        grid = np.linspace(-0.035, 0.035, grid_size, dtype=np.float32)
        vertices = np.array([(x, y, 0.0) for x in grid for y in grid], dtype=np.float32)
        indices = []
        for i in range(grid_size - 1):
            for j in range(grid_size - 1):
                a = i * grid_size + j
                b = (i + 1) * grid_size + j
                c = (i + 1) * grid_size + j + 1
                d = i * grid_size + j + 1
                indices.extend((a, b, c, a, c, d))
        tile = newton.Mesh(vertices, np.asarray(indices, dtype=np.int32), compute_inertia=False, is_solid=False)
        for x in (-0.04, 0.04):
            for y in (-0.04, 0.04):
                builder.add_shape_mesh(
                    body,
                    mesh=tile,
                    xform=wp.transform(wp.vec3(x, y, 0.0), wp.quat_identity()),
                )
        builder.add_ground_plane()
        model = builder.finalize(device=wp.get_device())
        state = model.state()
        rigid_contact_max = 4096

        def contact_count(reduce_contacts, body_pair_reduction=None):
            pipeline = newton.CollisionPipeline(
                model,
                broad_phase="nxn",
                deterministic=wp.DeterministicMode.RUN_TO_RUN,
                rigid_contact_max=rigid_contact_max,
                reduce_contacts=reduce_contacts,
                body_pair_reduction=body_pair_reduction,
            )
            contacts = pipeline.contacts()
            pipeline.collide(state, contacts)
            return pipeline, int(contacts.rigid_contact_count.numpy()[0]), _full_contact_rows(contacts)

        raw, raw_count, _ = contact_count(False)
        mesh_only, mesh_count, mesh_rows = contact_count(True)
        both, both_count, both_rows = contact_count(
            True, newton.CollisionPipeline.BodyPairReductionConfig(cell_size=1.0)
        )
        stats = both._body_pair_reducer.stats()
        self.assertFalse(raw.narrow_phase.reduce_contacts)
        self.assertTrue(mesh_only.narrow_phase.reduce_contacts, "mesh reduction was not active")
        self.assertTrue(both.narrow_phase.reduce_contacts)
        self.assertGreater(raw_count, mesh_count, "mesh reduction did not reduce raw mesh-plane vertex contacts")
        self.assertEqual(both_count, mesh_count)
        self.assertEqual(both_rows, mesh_rows, "body-pair reduction changed mesh-reduced contacts")
        self.assertEqual(stats["sum_contacts_in"], 0, "mesh contacts entered group reduction")
        # Nothing is reduced by group, so the buffers stay unstamped and every solver accepts them.
        self.assertFalse(both.contacts().rigid_contact_body_pair_reduced)
        # Also when replacing the pair array has dropped the model's pair topology.
        model.shape_contact_pairs = None
        for broad_phase in ("nxn", "sap"):
            pipeline = newton.CollisionPipeline(
                model,
                broad_phase=broad_phase,
                rigid_contact_max=rigid_contact_max,
                body_pair_reduction=newton.CollisionPipeline.BodyPairReductionConfig(),
            )
            self.assertFalse(pipeline.contacts().rigid_contact_body_pair_reduced, broad_phase)

    def test_group_mode_narrow_phase_rejects_simple_launch(self):
        """Group reduction runs only through launch_custom_write, which takes the body poses."""
        narrow_phase = _make_pipeline(self._foot_model(), True).narrow_phase
        with self.assertRaisesRegex(ValueError, "launch_custom_write"):
            narrow_phase.launch(
                candidate_pair=None,
                candidate_pair_count=None,
                shape_types=None,
                shape_data=None,
                shape_transform=None,
                shape_source=None,
                shape_gap=None,
                shape_collision_radius=None,
                shape_flags=None,
                shape_voxel_resolution=None,
                contact_pair=None,
                contact_position=None,
                contact_normal=None,
                contact_penetration=None,
                contact_count=None,
            )

    def test_body_pair_reduction_rejects_other_types(self):
        """Reject values that are not a BodyPairReductionConfig."""
        model = self._foot_model()
        with self.assertRaisesRegex(TypeError, "BodyPairReductionConfig"):
            newton.CollisionPipeline(model, broad_phase="nxn", body_pair_reduction=True)

    def test_unused_hydroelastic_config_is_allowed(self):
        """Allow a hydroelastic config when the model has no active hydro pair.

        Merely supplying the independent hydro configuration must not disable
        body-pair reduction for an ordinary-contact-only model.
        """
        model = self._foot_model()
        pipeline = newton.CollisionPipeline(
            model,
            broad_phase="nxn",
            deterministic=wp.DeterministicMode.RUN_TO_RUN,
            body_pair_reduction=newton.CollisionPipeline.BodyPairReductionConfig(),
            sdf_hydroelastic_config=HydroelasticSDF.Config(),
        )
        self.assertIsNone(pipeline.narrow_phase.hydroelastic_sdf)

    def test_active_hydroelastic_contacts_rejected_at_construction(self):
        """Reject body-pair reduction when hydroelastic contacts are active."""
        device = wp.get_device()
        if not device.is_cuda:
            self.skipTest("hydroelastic contacts require a CUDA device")
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        builder.default_shape_cfg = newton.ModelBuilder.ShapeConfig(
            is_hydroelastic=True,
            sdf_max_resolution=16,
            sdf_narrow_band_range=(-0.02, 0.02),
            gap=0.01,
        )
        body0 = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()))
        body1 = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.08), wp.quat_identity()))
        builder.add_shape_box(body0, hx=0.05, hy=0.05, hz=0.05)
        builder.add_shape_box(body1, hx=0.05, hy=0.05, hz=0.05)
        model = builder.finalize(device=device)
        with self.assertRaisesRegex(ValueError, "hydroelastic"):
            newton.CollisionPipeline(
                model,
                broad_phase="nxn",
                body_pair_reduction=newton.CollisionPipeline.BodyPairReductionConfig(),
                sdf_hydroelastic_config=HydroelasticSDF.Config(),
            )

    def test_set_deterministic_without_sort(self):
        """Produce the same kept set with the deterministic sorter disabled.

        Winner selection packs score plus quantized pair-relative position,
        and contacts self-identify as winners, so the kept SET is a pure
        function of the physical state -- no sorting required. Compare kept sets as
        order-independent multisets across repeated collides of one state.
        """
        model = self._foot_model()
        state = model.state()

        def kept_set(contacts):
            n = int(contacts.rigid_contact_count.numpy()[0])
            s0 = contacts.rigid_contact_shape0.numpy()[:n]
            s1 = contacts.rigid_contact_shape1.numpy()[:n]
            p0 = np.round(contacts.rigid_contact_point0.numpy()[:n], 6)
            rows = sorted(map(tuple, np.column_stack([s0, s1, p0[:, 0], p0[:, 1], p0[:, 2]]).tolist()))
            return rows

        pipeline = newton.CollisionPipeline(
            model,
            broad_phase="nxn",
            deterministic=wp.DeterministicMode.NOT_GUARANTEED,
            body_pair_reduction=newton.CollisionPipeline.BodyPairReductionConfig(),
        )
        contacts = pipeline.contacts()
        pipeline.collide(state, contacts)
        first = kept_set(contacts)
        for _ in range(3):
            pipeline.collide(state, contacts)
            self.assertEqual(kept_set(contacts), first)
        # and it matches the sorted pipeline's kept set
        sorted_pipe = _make_pipeline(model, True)
        sorted_contacts = sorted_pipe.contacts()
        sorted_pipe.collide(state, sorted_contacts)
        self.assertEqual(kept_set(sorted_contacts), first)

    def test_builtin_solvers_consume_reduced_contacts(self):
        """Resolve a penetrating compound patch with the shared collision buffer across rigid solvers."""
        builder = newton.ModelBuilder()
        _sphere_grid_body(builder, (0.0, 0.0, 0.0095))
        builder.add_ground_plane()
        builder.color()
        model = builder.finalize(device=wp.get_device())
        pipeline = _make_pipeline(model, True)
        contacts = pipeline.contacts()
        for solver in (
            newton.solvers.SolverSemiImplicit(model),
            newton.solvers.SolverXPBD(model),
            newton.solvers.SolverFeatherstone(model),
            newton.solvers.SolverVBD(model, iterations=4),
        ):
            with self.subTest(solver=type(solver).__name__):
                state_0, state_1 = model.state(), model.state()
                pipeline.collide(state_0, contacts)
                n = int(contacts.rigid_contact_count.numpy()[0])
                self.assertGreater(n, 0)
                self.assertLess(n, 25)
                initial_z = float(state_0.body_q.numpy()[0, 2])
                state_0.clear_forces()
                solver.step(state_0, state_1, model.control(), contacts, DT)
                pose = state_1.body_q.numpy()[0]
                self.assertTrue(np.isfinite(pose).all())
                self.assertGreater(float(pose[2]), initial_z - 0.9 * 9.81 * DT * DT)

    def test_coupled_entry_contacts_keep_the_stamp(self):
        """Carry the reduction stamp into a coupled entry's filtered contacts, refreshed per source."""
        model = self._foot_model()
        state = model.state()
        coupled = SolverCoupled(
            model,
            entries=[
                SolverCoupled.Entry(
                    name="all", solver=newton.solvers.SolverSemiImplicit, bodies=list(range(model.body_count))
                )
            ],
        )
        reduced_pipeline = _make_pipeline(model, True)
        reduced = reduced_pipeline.contacts()
        reduced_pipeline.collide(state, reduced)
        plain_pipeline = _make_pipeline(model, False)
        plain = plain_pipeline.contacts()
        plain_pipeline.collide(state, plain)
        self.assertTrue(coupled.entry_contacts("all", reduced).rigid_contact_body_pair_reduced)
        out = model.state()
        coupled.step(state, out, model.control(), reduced, DT)
        self.assertTrue(np.isfinite(out.body_q.numpy()).all())
        self.assertFalse(coupled.entry_contacts("all", plain).rigid_contact_body_pair_reduced)
        self.assertTrue(coupled.entry_contacts("all", reduced).rigid_contact_body_pair_reduced)

    def test_coupled_entry_contacts_keep_the_fallback_flag(self):
        """Mirror the source pass's fallback flag into a coupled entry's filtered contacts, cached or refreshed."""
        model = _plate_stack_model(worlds=2, plates=8)
        state = model.state()
        separated = model.state()
        body_q = separated.body_q.numpy()
        body_q[:, 2] += 1.0 + 0.5 * np.arange(len(body_q))
        separated.body_q.assign(body_q)
        coupled = SolverCoupled(
            model,
            entries=[
                SolverCoupled.Entry(
                    name="all", solver=newton.solvers.SolverSemiImplicit, bodies=list(range(model.body_count))
                )
            ],
        )
        pipeline = _make_pipeline(model, True, rigid_contact_max=65536, body_pair_hashtable_size_factor=1e-6)
        contacts = pipeline.contacts()

        def filtered_flag(source):
            filtered = coupled.entry_contacts("all", source)
            self.assertIsNot(filtered, source)
            return int(filtered.body_pair_reduction_fallback.numpy()[0])

        # A fallback pass, a cached reuse of it, a pass that fits, then a fallback pass again.
        _collide_capturing_output(pipeline, state, contacts)
        self.assertEqual(int(contacts.body_pair_reduction_fallback.numpy()[0]), 1)
        self.assertEqual(filtered_flag(contacts), 1)
        self.assertEqual(filtered_flag(contacts), 1)
        pipeline.collide(separated, contacts)
        self.assertEqual(int(contacts.body_pair_reduction_fallback.numpy()[0]), 0)
        self.assertEqual(filtered_flag(contacts), 0)
        pipeline.collide(state, contacts)
        self.assertEqual(filtered_flag(contacts), 1)
        # A different source buffer refreshes the cached entry buffer and its flag.
        other = pipeline.contacts()
        pipeline.collide(separated, other)
        self.assertEqual(filtered_flag(other), 0)

    @requires(*MUJOCO_MODULES)
    def test_mujoco_consumes_reduced_newton_contacts(self):
        """Resolve a penetrating compound patch through MuJoCo Warp's Newton contact adapter."""
        if not wp.get_device().is_cuda:
            self.skipTest("MuJoCo Warp requires CUDA")
        builder = newton.ModelBuilder()
        newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
        _sphere_grid_body(builder, (0.0, 0.0, 0.0095))
        builder.add_ground_plane()
        model = builder.finalize(device=wp.get_device())
        pipeline = _make_pipeline(model, True)
        contacts = pipeline.contacts()
        state, out = model.state(), model.state()
        pipeline.collide(state, contacts)
        solver = newton.solvers.SolverMuJoCo(model, use_mujoco_contacts=False, nconmax=64, njmax=256)
        solver.step(state, out, model.control(), contacts, DT)
        self.assertTrue(np.isfinite(out.body_q.numpy()).all())
        self.assertGreater(float(out.body_q.numpy()[0, 2]), 0.0095 - 0.9 * 9.81 * DT * DT)

    def test_kamino_consumes_reduced_newton_contacts(self):
        """Resolve a penetrating compound patch through Kamino's Newton contact adapter."""
        builder = newton.ModelBuilder()
        newton.solvers.SolverKamino.register_custom_attributes(builder)
        _sphere_grid_body(builder, (0.0, 0.0, 0.0095))
        builder.add_ground_plane()
        model = builder.finalize(device=wp.get_device())
        pipeline = _make_pipeline(model, True)
        contacts = pipeline.contacts()
        state, out = model.state(), model.state()
        pipeline.collide(state, contacts)
        solver = newton.solvers.SolverKamino(model, config=newton.solvers.SolverKamino.Config())
        solver.step(state, out, model.control(), contacts, DT)
        self.assertTrue(np.isfinite(out.body_q.numpy()).all())
        self.assertGreater(float(out.body_q.numpy()[0, 2]), 0.0095 - 0.9 * 9.81 * DT * DT)

    def test_config_is_fixed_at_construction(self):
        """Reject reassigning the pipeline's body-pair configuration after construction."""
        pipeline = _make_pipeline(self._foot_model(), True)
        with self.assertRaises(AttributeError):
            pipeline.body_pair_reduction = None

    def test_vbd_owns_a_reducing_pipeline(self):
        """Support a penetrating foot using reduced contacts from a solver-owned pipeline."""
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        _cylinder_foot(builder, (0.0, 0.0, 0.0149))
        builder.add_ground_plane()
        builder.color()
        model = builder.finalize(device=wp.get_device())
        pipeline = _make_pipeline(model, True)
        solver = newton.solvers.SolverVBD(model, collision_pipeline=pipeline, iterations=4)
        state, out = model.state(), model.state()
        initial_z = float(state.body_q.numpy()[0, 2])
        solver.step(state, out, model.control(), None, DT)
        stats = pipeline._body_pair_reducer.stats()
        self.assertGreater(stats["total_frames"], 0)
        self.assertLess(stats["sum_contacts_kept"], stats["sum_contacts_in"])
        self.assertTrue(np.isfinite(out.body_q.numpy()).all())
        # Without contact, semi-implicit gravity drops the foot by g * dt**2.
        self.assertGreater(float(out.body_q.numpy()[0, 2]), initial_z - 0.5 * 9.81 * DT * DT)


class TestBodyPairReductionMultiPatch(unittest.TestCase):
    """Same-normal patches far apart on ONE shape pair each keep full representation."""

    def test_both_clusters_fully_kept(self):
        """Keep deepest + extremes for each cluster, not one shared slot set.

        Both clusters contact the SAME ground shape with the SAME normal --
        without spatial cells they would compete for a single (pair, bin)
        entry and one cluster could lose all representation. With cells, each
        cluster (1 m apart >> 0.25 m cell) must keep at least 3 contacts.
        """
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        _two_cluster_body(builder)
        builder.add_ground_plane()
        model = builder.finalize(device=wp.get_device())
        state = model.state()
        red = _collide_once(model, state, reduce_body_pairs=True)
        n, _s0, _s1, _, _p0 = _contact_snapshot(red)
        self.assertGreater(n, 0)
        pts = _world_points0(model, state, red)
        left = (pts[:, 0] < -0.2).sum()
        right = (pts[:, 0] > 0.2).sum()
        self.assertGreaterEqual(int(left), 3, "left cluster under-represented")
        self.assertGreaterEqual(int(right), 3, "right cluster under-represented")

    def test_both_clusters_fully_kept_far_from_origin(self):
        """Keep both clusters for a body 200 m from the origin, not just near it.

        The spatial cell is packed as two signed 6-bit values. Measured from the
        world origin those saturate past ~8 m, so both clusters of a distant
        body land in the same border cell, compete for one slot set, and one
        loses its support points -- while the identical scene at the origin
        passes. Anchoring the cell grid at the pair's reference body makes the
        coordinates relative, so distance from the origin cannot matter.
        """
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        body = _two_cluster_body(builder)
        builder.add_ground_plane()
        model = builder.finalize(device=wp.get_device())
        state = model.state()
        q = state.body_q.numpy()
        q[body][0] += 200.0
        q[body][1] += 200.0
        state.body_q.assign(q)
        pipeline = _make_pipeline(model, True)
        contacts = pipeline.contacts()
        pipeline.collide(state, contacts)
        pts = _world_points0(model, state, contacts)
        left = int((pts[:, 0] < 199.8).sum())
        right = int((pts[:, 0] > 200.2).sum())
        self.assertGreaterEqual(left, 3, "left cluster under-represented far from origin")
        self.assertGreaterEqual(right, 3, "right cluster under-represented far from origin")
        self.assertEqual(
            pipeline._body_pair_reducer.stats()["cell_clamp_events"],
            0,
            "cell coordinates should be relative to the body pair, so nothing clamps",
        )

    def test_position_keys_distinct_across_the_cell_range(self):
        """Give contacts in one cell distinct tie-break keys anywhere in the packed cell range.

        Slot values tie on score whenever contacts tie on depth or projection, and then
        the position key alone names the winner, so two contacts of one entry sharing a
        key would both keep the slot.
        """
        cell_size = 0.25
        edge = GROUP_CELL_COORD_MAX * cell_size
        pairs = [((0.0, 5.0), (0.0, 5.05)), ((edge, 0.0), (edge - 0.05, 0.0)), ((0.0, -edge), (0.0, 0.05 - edge))]
        points = wp.array([p for pair in pairs for p in pair], dtype=wp.vec2, device=wp.get_device())
        keys = wp.zeros(len(points), dtype=wp.uint64, device=wp.get_device())
        wp.launch(_group_pos_key_kernel, dim=len(points), inputs=[points, cell_size, keys], device=wp.get_device())
        keys = keys.numpy()
        for k, pair in enumerate(pairs):
            self.assertNotEqual(keys[2 * k], keys[2 * k + 1], pair)
            self.assertLess(int(max(keys[2 * k], keys[2 * k + 1])), 1 << 31)


class TestBodyPairReductionTableSizing(unittest.TestCase):
    """The group table is sized from scene topology, not from contact capacity."""

    def test_replicated_compound_feet_do_not_exhaust_default_table(self):
        """Replication must retain the patch budget without tuning hashtable_size_factor."""
        template = newton.ModelBuilder()
        _cylinder_foot(template, wp.vec3(0.0, 0.0, 0.015))
        builder = newton.ModelBuilder()
        builder.replicate(template, 512, spacing=(1.0, 0.0, 0.0))
        builder.add_ground_plane()
        model = builder.finalize(device=wp.get_device())
        state = model.state()
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)
        pipeline = _make_pipeline(model, True)
        contacts = pipeline.contacts()
        pipeline.collide(state, contacts)
        stats = pipeline._body_pair_reducer.stats()
        self.assertEqual(stats["fallback_frames"], 0)
        self.assertEqual(stats["probe_failures"], 0)
        self.assertLess(stats["max_contacts_kept"], stats["max_contacts_in"])

    def test_automatic_coverage_sizes_for_bin_and_cell_fan_out(self):
        """Fit flush multi-box stacks at the default factor: a pair spans several bins, voxels and layers."""
        model = _plate_stack_model(worlds=2, plates=8)
        state = model.state()
        pipeline = _make_pipeline(model, True, rigid_contact_max=65536)
        contacts = pipeline.contacts()
        pipeline.collide(state, contacts)
        stats = pipeline.body_pair_reduction_stats()
        self.assertEqual(stats["input_overflow_frames"], 0)
        self.assertEqual(stats["fallback_frames"], 0)
        self.assertEqual(int(contacts.body_pair_reduction_fallback.numpy()[0]), 0)
        self.assertLess(stats["sum_contacts_kept"], stats["sum_contacts_in"])

    def _scene(self, n_bodies, *, with_visual_primitive=False):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        for k in range(n_bodies):
            body = builder.add_body(xform=wp.transform(wp.vec3(k * 0.5, 0.0, 0.02), wp.quat_identity()), mass=1.0)
            builder.add_shape_sphere(body, radius=0.01)
            if with_visual_primitive and k == 0:
                cfg = builder.default_shape_cfg.copy()
                cfg.has_shape_collision = False
                cfg.has_particle_collision = False
                builder.add_shape_sphere(body, radius=0.02, cfg=cfg)
        builder.add_ground_plane()
        return builder.finalize(device=wp.get_device())

    def test_capacity_tracks_group_pairs_not_contact_capacity(self):
        """Derive the table capacity from the model's reachable group pairs.

        The entry count is a function of scene topology, so a table anchored to
        ``rigid_contact_max`` scales with contact density instead -- the very
        quantity the reduction varies. Doubling the contact buffer at fixed
        topology must not change the capacity; adding bodies must.
        """
        model = self._scene(8)
        pipeline = _make_pipeline(model, True)
        desc = pipeline._body_pair_reducer.describe()
        self.assertGreater(desc["group_pair_bound"], 0, "topology anchor was not derived")
        # Capped at the staging capacity (a group needs a contact to create it),
        # except that a minimum viable table always wins.
        self.assertGreaterEqual(desc["hashtable_capacity_request"], 1024)
        self.assertLessEqual(desc["hashtable_capacity_request"], max(1024, desc["staging_capacity"]))
        # Same topology, 4x the contact buffer -> identical request.
        wide = _make_pipeline(model, True, rigid_contact_max=model.rigid_contact_max * 4)
        wide_desc = wide._body_pair_reducer.describe()
        self.assertEqual(wide_desc["group_pair_bound"], desc["group_pair_bound"])
        self.assertEqual(wide_desc["hashtable_capacity_request"], desc["hashtable_capacity_request"])
        # More bodies -> more reachable group pairs -> a larger anchor.
        bigger = _make_pipeline(self._scene(24), True)
        self.assertGreater(bigger._body_pair_reducer.describe()["group_pair_bound"], desc["group_pair_bound"])

    def test_visual_primitive_does_not_raise_automatic_capacity(self):
        """Exclude unpaired visual shapes from the automatic capacity budget."""
        plain = self._scene(8)
        decorated = self._scene(8, with_visual_primitive=True)
        config = newton.CollisionPipeline.BodyPairReductionConfig()
        for broad_phase in ("nxn", "sap"):
            with self.subTest(broad_phase=broad_phase):
                requests = [
                    newton.CollisionPipeline(
                        model, broad_phase=broad_phase, body_pair_reduction=config, rigid_contact_max=65536
                    )._body_pair_reducer.describe()["hashtable_capacity_request"]
                    for model in (plain, decorated)
                ]
                self.assertEqual(requests[0], requests[1])

    def test_isolated_compound_does_not_raise_automatic_capacity(self):
        """Two colliders on one body need a compatible partner on another body."""
        model = self._scene(24, with_visual_primitive=True)
        flags = model.shape_flags.numpy().copy()
        flags[1] |= int(newton.ShapeFlags.COLLIDE_SHAPES)
        model.shape_flags.assign(flags)
        groups = model.shape_collision_group.numpy().copy()
        config = newton.CollisionPipeline.BodyPairReductionConfig()
        for broad_phase in ("nxn", "sap"):
            with self.subTest(broad_phase=broad_phase):
                requests = []
                for group in (0, 2, 1):
                    groups[:2] = group
                    model.shape_collision_group.assign(groups)
                    pipeline = newton.CollisionPipeline(
                        model, broad_phase=broad_phase, body_pair_reduction=config, rigid_contact_max=65536
                    )
                    requests.append(pipeline._body_pair_reducer.describe()["hashtable_capacity_request"])
                self.assertEqual(requests[0], requests[1])
                self.assertGreater(requests[2], requests[1])

    def test_current_shape_flags_control_depth_capacity(self):
        """Budget compound collisions using the shape flags at pipeline construction."""
        model = self._scene(8, with_visual_primitive=True)
        config = newton.CollisionPipeline.BodyPairReductionConfig()
        flags = model.shape_flags.numpy().copy()
        # The second shape is the visual sphere on the first dynamic body.
        enabled_flags = flags.copy()
        enabled_flags[1] |= int(newton.ShapeFlags.COLLIDE_SHAPES)
        for broad_phase in ("nxn", "sap"):
            with self.subTest(broad_phase=broad_phase):
                requests = []
                for shape_flags in (flags, enabled_flags):
                    model.shape_flags.assign(shape_flags)
                    pipeline = newton.CollisionPipeline(
                        model, broad_phase=broad_phase, body_pair_reduction=config, rigid_contact_max=65536
                    )
                    requests.append(pipeline._body_pair_reducer.describe()["hashtable_capacity_request"])
                self.assertGreater(requests[1], requests[0])

    def test_explicit_pairs_control_depth_capacity(self):
        """Budget a visual collider only when the caller explicitly pairs it."""
        model = self._scene(8, with_visual_primitive=True)
        pairs = model.shape_contact_pairs.numpy()
        # The first body has collider 0 and visual sphere 1, and the ground is last.
        with_visual_pair = np.vstack((pairs, (1, model.shape_count - 1)))
        config = newton.CollisionPipeline.BodyPairReductionConfig()
        requests = [
            newton.CollisionPipeline(
                model,
                broad_phase="explicit",
                shape_pairs_filtered=wp.array(candidate_pairs, dtype=wp.vec2i, device=model.device),
                body_pair_reduction=config,
                rigid_contact_max=65536,
            )._body_pair_reducer.describe()
            for candidate_pairs in (pairs, with_visual_pair)
        ]
        self.assertEqual(requests[0]["group_pair_bound"], requests[1]["group_pair_bound"])
        self.assertGreater(requests[1]["hashtable_capacity_request"], requests[0]["hashtable_capacity_request"])

    def test_bound_counts_the_pipeline_candidate_pairs(self):
        """Count group pairs from the broad phase's own candidates without building the model pair array."""
        model = self._scene(8)
        nxn = _make_pipeline(model, True)
        self.assertIsNone(model._shape_contact_pairs, "NXN sizing built the model's device pair array")
        self.assertEqual(nxn._body_pair_reducer.describe()["group_pair_bound"], model.shape_contact_pair_count)
        explicit = newton.CollisionPipeline(
            model,
            broad_phase="explicit",
            shape_pairs_filtered=wp.array(model.shape_contact_pairs.numpy()[:3], dtype=wp.vec2i, device=model.device),
            body_pair_reduction=newton.CollisionPipeline.BodyPairReductionConfig(),
        )
        self.assertEqual(explicit._body_pair_reducer.describe()["group_pair_bound"], 3)

    def test_default_pair_bound_does_not_enumerate_pairs(self):
        """Bound SAP and NXN group pairs without enumerating shape pairs, and never below the exact count."""
        template = newton.ModelBuilder()
        _cylinder_foot(template, wp.vec3(0.0, 0.0, 0.015))
        body = template.add_body(xform=wp.transform(wp.vec3(0.5, 0.0, 0.02), wp.quat_identity()), mass=1.0)
        template.add_shape_sphere(body, radius=0.01)
        template.add_shape_box(
            -1, xform=wp.transform(wp.vec3(0.0, 0.5, 0.0), wp.quat_identity()), hx=0.1, hy=0.1, hz=0.1
        )
        builder = newton.ModelBuilder()
        builder.replicate(template, 3, spacing=(2.0, 0.0, 0.0))
        builder.add_ground_plane()
        model = builder.finalize(device=wp.get_device())
        topology = type(model._shape_contact_pair_data)
        for broad_phase in ("nxn", "sap"):
            with unittest.mock.patch.object(topology, "build_pairs", side_effect=AssertionError("enumerated pairs")):
                pipeline = newton.CollisionPipeline(
                    model,
                    broad_phase=broad_phase,
                    body_pair_reduction=newton.CollisionPipeline.BodyPairReductionConfig(),
                )
            bound = pipeline._body_pair_reducer.describe()["group_pair_bound"]
            exact = build_reduction_group_pair_bound(
                model.shape_contact_pairs.numpy(), pipeline._body_pair_reducer.reducer.shape_group.numpy()
            )
            # Per world: foot-sphere, each body against the world's box and against the global ground.
            self.assertEqual(exact, 15)
            self.assertEqual(bound, exact, broad_phase)

    def test_size_factor_scales_the_derived_capacity(self):
        """Scale the derived capacity by ``hashtable_size_factor``."""
        model = self._scene(24)
        # A wide stage keeps both requests below the staging cap.
        small = _make_pipeline(model, True, rigid_contact_max=1 << 17, body_pair_hashtable_size_factor=1.0)
        large = _make_pipeline(model, True, rigid_contact_max=1 << 17, body_pair_hashtable_size_factor=8.0)
        self.assertGreater(
            large._body_pair_reducer.describe()["hashtable_capacity_request"],
            small._body_pair_reducer.describe()["hashtable_capacity_request"],
        )
        # An extreme size factor caps at the staging capacity instead of overflowing the conversion.
        huge = _make_pipeline(model, True, body_pair_hashtable_size_factor=1.0e308)
        desc = huge._body_pair_reducer.describe()
        self.assertEqual(desc["hashtable_capacity_request"], max(1024, desc["staging_capacity"]))


class TestBodyPairReductionGrouping(unittest.TestCase):
    """Contacts may only compete when merging them cannot change the physics."""

    def test_automatic_grid_refreshes_materials_and_local_bounds(self):
        """Refresh split materials and moved colliders without replacing captured grid arrays."""
        builder = newton.ModelBuilder()
        body = builder.add_body(xform=wp.transform((0.0, 0.0, 0.0199), wp.quat_identity()))
        for x in (-0.1, 0.1):
            builder.add_shape_box(
                body, xform=wp.transform((x, 0.0, 0.0), wp.quat_identity()), hx=0.02, hy=0.02, hz=0.02
            )
        builder.add_ground_plane()
        model = builder.finalize(device=wp.get_device())
        pipeline = _make_pipeline(model, True)
        state = model.state()
        contacts = pipeline.contacts()
        pipeline.collide(state, contacts)
        reducer = pipeline.narrow_phase.group_contact_reducer
        pointer = reducer.group_lower.ptr
        graph = None
        if model.device.is_cuda:
            with wp.ScopedCapture(device=model.device) as capture:
                pipeline.collide(state, contacts)
            graph = capture.graph
        mu = model.shape_material_mu.numpy()
        mu[1] = 0.9
        model.shape_material_mu.assign(mu)
        transforms = model.shape_transform.numpy()
        transforms[1, 0] = 0.5
        model.shape_transform.assign(transforms)
        margins = model.shape_margin.numpy()
        margins[1] = 0.003
        model.shape_margin.assign(margins)
        pipeline.refresh_body_pair_reduction_groups()
        self.assertEqual(reducer.group_lower.ptr, pointer)
        groups = reducer.shape_group.numpy()
        self.assertNotEqual(groups[0], groups[1])
        np.testing.assert_allclose(reducer.group_lower.numpy()[groups[1]], (0.477, -0.023, -0.023), atol=1e-7)
        if graph is not None:
            wp.capture_launch(graph)
        else:
            pipeline.collide(state, contacts)
        _n, s0, s1, *_ = _contact_snapshot(contacts)
        self.assertTrue(np.any((s0 == 0) | (s1 == 0)))
        self.assertTrue(np.any((s0 == 1) | (s1 == 1)))

    def _pad_body(self, mu_pad, mu_ring):
        """One body: a 5x5 low-mu sphere grid with one center pad sphere of mu_pad.

        The pad sits at the patch's interior, the exact position body-level
        grouping discards.
        """
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.0095), wp.quat_identity()), mass=1.0)
        ring_cfg = newton.ModelBuilder.ShapeConfig(mu=mu_ring)
        pad_cfg = newton.ModelBuilder.ShapeConfig(mu=mu_pad)
        for i in range(5):
            for j in range(5):
                if i == 2 and j == 2:
                    continue
                builder.add_shape_sphere(
                    body,
                    xform=wp.transform(wp.vec3((i - 2.0) * 0.04, (j - 2.0) * 0.04, 0.0), wp.quat_identity()),
                    radius=0.01,
                    cfg=ring_cfg,
                )
        builder.add_shape_sphere(
            body, xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()), radius=0.01, cfg=pad_cfg
        )
        builder.add_ground_plane()
        model = builder.finalize(device=wp.get_device())
        state = model.state()
        contacts = _collide_once(model, state, True, body_pair_cell_size=10.0)
        n, s0, s1, _n2, _p0 = _contact_snapshot(contacts)
        mu_arr = model.shape_material_mu.numpy()
        sb = model.shape_body.numpy()
        kept_mus = {round(float(mu_arr[a if sb[a] >= 0 else b]), 3) for a, b in zip(s0, s1, strict=True)}
        return n, kept_mus

    def test_heterogeneous_materials_never_compete(self):
        """Keep a high-friction center pad that body-level grouping would delete.

        Solvers read material laws from the surviving shape ids. A center pad
        is an interior point of the merged patch -- exactly what the reduction
        discards -- so merging it with the surrounding low-friction colliders
        deletes the high-friction law entirely. With material-equivalence
        classes the pad is its own group and must survive. Identical materials
        must still merge into one group (the point of body-level grouping).
        """
        _n_hetero, mus_hetero = self._pad_body(1.0, 0.2)
        self.assertIn(1.0, mus_hetero, "the high-friction pad's contact was deleted")
        n_homo, _mus_homo = self._pad_body(0.2, 0.2)
        self.assertLessEqual(n_homo, 7, "identical materials must merge into one group")

    def test_material_mutation_requires_refresh_and_then_splits(self):
        """Split reduction groups after a runtime material mutation + refresh.

        Group ids are construction-time snapshots; mutating one collider's
        friction afterwards must not silently keep it competing in its old
        class once the caller refreshes the grouping.
        """
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.0095), wp.quat_identity()), mass=1.0)
        cfg = newton.ModelBuilder.ShapeConfig(mu=0.2)
        for i in range(5):
            for j in range(5):
                builder.add_shape_sphere(
                    body,
                    xform=wp.transform(wp.vec3((i - 2.0) * 0.04, (j - 2.0) * 0.04, 0.0), wp.quat_identity()),
                    radius=0.01,
                    cfg=cfg,
                )
        builder.add_ground_plane()
        model = builder.finalize(device=wp.get_device())
        state = model.state()
        pipeline = _make_pipeline(model, True, body_pair_cell_size=10.0)
        contacts = pipeline.contacts()

        # mutate the CENTER collider (index 12: interior point of the patch)
        mu = model.shape_material_mu.numpy()
        mu[12] = 1.0
        model.shape_material_mu.assign(mu)

        pipeline.collide(state, contacts)  # stale classes: center still merged
        _n, s0, s1, _n1, _p0 = _contact_snapshot(contacts)
        sb = model.shape_body.numpy()
        kept_mus_stale = {round(float(mu[a if sb[a] >= 0 else b]), 3) for a, b in zip(s0, s1, strict=True)}
        self.assertNotIn(1.0, kept_mus_stale, "scene no longer discards the interior point: rebuild it")

        pipeline.refresh_body_pair_reduction_groups()
        pipeline.collide(state, contacts)
        _n2b, s0, s1, _n2, _p0 = _contact_snapshot(contacts)
        kept_mus = {round(float(mu[a if sb[a] >= 0 else b]), 3) for a, b in zip(s0, s1, strict=True)}
        self.assertIn(1.0, kept_mus, "refreshed classes did not separate the mutated collider")

    def _torsion_pad_model(self, pad_radius):
        """One articulated body: a 5x5 sphere grid whose center sphere has ``pad_radius`` torsion."""
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        newton.solvers.SolverSteel.register_custom_attributes(builder)
        body = builder.add_link(mass=1.0)
        joint = builder.add_joint_prismatic(
            parent=-1,
            child=body,
            axis=newton.Axis.Z,
            parent_xform=wp.transform(wp.vec3(0.0, 0.0, 0.0095), wp.quat_identity()),
        )
        builder.add_articulation([joint])
        for i in range(5):
            for j in range(5):
                if i == 2 and j == 2:
                    continue
                builder.add_shape_sphere(
                    body,
                    xform=wp.transform(wp.vec3((i - 2.0) * 0.04, (j - 2.0) * 0.04, 0.0), wp.quat_identity()),
                    radius=0.01,
                )
        pad = builder.add_shape_sphere(
            body, radius=0.01, custom_attributes={"steel:min_torsional_patch_radius": pad_radius}
        )
        builder.add_ground_plane()
        model = builder.finalize(device=wp.get_device())
        state = model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state)
        return model, state, pad

    @staticmethod
    def _pad_contact_count(contacts, pad):
        _count, s0, s1, _n, _p0 = _contact_snapshot(contacts)
        return int(np.sum((s0 == pad) | (s1 == pad)))

    def test_torsion_pad_is_its_own_group(self):
        """Keep the contact of an interior collider whose Steel torsional radius differs."""
        model, state, pad = self._torsion_pad_model(0.05)
        contacts = _collide_once(model, state, True, body_pair_cell_size=10.0)
        self.assertGreater(self._pad_contact_count(contacts, pad), 0, "the torsion pad's contact was deleted")

    def test_torsion_radius_mutation_splits_after_refresh(self):
        """Split groups after a runtime torsional-radius change and a refresh."""
        model, state, pad = self._torsion_pad_model(0.0)
        pipeline = _make_pipeline(model, True, body_pair_cell_size=10.0)
        contacts = pipeline.contacts()
        radius = model.steel.min_torsional_patch_radius.numpy()
        radius[pad] = 0.05
        model.steel.min_torsional_patch_radius.assign(radius)

        pipeline.collide(state, contacts)
        self.assertEqual(self._pad_contact_count(contacts, pad), 0, "scene no longer discards the interior pad")
        pipeline.refresh_body_pair_reduction_groups()
        pipeline.collide(state, contacts)
        self.assertGreater(self._pad_contact_count(contacts, pad), 0, "refresh did not separate the torsion pad")

    def test_material_attributes_select_the_split(self):
        """Split groups on exactly the per-shape attributes the config names.

        ``None`` uses every per-shape custom array attribute the model registers,
        so the Steel torsion pad stays separate; an empty tuple merges it back into
        the body's group; an unknown name is rejected.
        """
        model, state, pad = self._torsion_pad_model(0.05)
        self.assertEqual(
            newton.CollisionPipeline.BodyPairReductionConfig().material_attributes,
            None,
        )
        named = _collide_once(
            model,
            state,
            True,
            body_pair_cell_size=10.0,
            body_pair_material_attributes=["steel:min_torsional_patch_radius"],
        )
        self.assertGreater(self._pad_contact_count(named, pad), 0)
        merged = _collide_once(model, state, True, body_pair_cell_size=10.0, body_pair_material_attributes=())
        self.assertEqual(self._pad_contact_count(merged, pad), 0, "an unnamed attribute still split the group")
        with self.assertRaisesRegex(ValueError, "steel:missing"):
            _make_pipeline(model, True, body_pair_material_attributes=("steel:missing",))

    def test_runtime_registered_attribute_splits_groups(self):
        """Split groups on a per-shape attribute registered through ``Model.add_attribute()``."""
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.0195), wp.quat_identity()), mass=1.0)
        builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.02)
        inner = builder.add_shape_box(body, hx=0.02, hy=0.02, hz=0.02)
        builder.add_ground_plane()
        model = builder.finalize(device=wp.get_device())
        radii = np.zeros(model.shape_count, dtype=np.float32)
        radii[inner] = 0.05
        model.add_attribute(
            "min_torsional_patch_radius",
            wp.array(radii, dtype=wp.float32, device=model.device),
            frequency=newton.Model.AttributeFrequency.SHAPE,
            namespace="steel",
        )
        state = model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state)
        for material_attributes in (None, ("steel:min_torsional_patch_radius",)):
            contacts = _collide_once(
                model, state, True, body_pair_cell_size=10.0, body_pair_material_attributes=material_attributes
            )
            self.assertGreater(
                self._pad_contact_count(contacts, inner), 0, f"material_attributes={material_attributes!r}"
            )
        merged = _collide_once(model, state, True, body_pair_cell_size=10.0, body_pair_material_attributes=())
        self.assertEqual(self._pad_contact_count(merged, inner), 0, "the scene does not exercise the split")

    def test_string_attribute_keeps_groups(self):
        """Merge shapes that differ only in a string attribute, such as a name, unless it is named."""
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        builder.add_custom_attribute(
            newton.ModelBuilder.CustomAttribute(
                name="shape_label",
                frequency=newton.Model.AttributeFrequency.SHAPE,
                assignment=newton.Model.AttributeAssignment.MODEL,
                dtype=str,
                default="",
                namespace="test",
            )
        )
        body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.0195), wp.quat_identity()), mass=1.0)
        builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.02, custom_attributes={"test:shape_label": "outer"})
        inner = builder.add_shape_box(body, hx=0.02, hy=0.02, hz=0.02, custom_attributes={"test:shape_label": "inner"})
        builder.add_ground_plane()
        model = builder.finalize(device=wp.get_device())
        state = model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state)
        merged = _collide_once(model, state, True, body_pair_cell_size=10.0)
        self.assertEqual(self._pad_contact_count(merged, inner), 0, "a string attribute split the group")
        named = _collide_once(
            model, state, True, body_pair_cell_size=10.0, body_pair_material_attributes=("test:shape_label",)
        )
        self.assertGreater(self._pad_contact_count(named, inner), 0, "the scene does not exercise the split")

    def test_swapped_endpoints_share_one_group(self):
        """Merge one physical patch whose contacts arrive with both endpoint orders.

        The narrow phase orders each shape pair by geometry type, so a flat
        interface between two bodies with interleaved sphere/box colliders
        produces contacts in BOTH directions for the same body pair. Without a
        canonical group normal they bin as two opposite-normal groups and keep
        two slot sets for one patch.
        """
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        base = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.1), wp.quat_identity()), mass=0.0)
        builder.add_shape_box(base, hx=0.3, hy=0.1, hz=0.1)
        top = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.2195), wp.quat_identity()), mass=1.0)
        for i in range(4):
            x = (i - 1.5) * 0.12
            if i % 2 == 0:
                builder.add_shape_sphere(top, xform=wp.transform(wp.vec3(x, 0.0, 0.0), wp.quat_identity()), radius=0.02)
            else:
                builder.add_shape_box(
                    top, xform=wp.transform(wp.vec3(x, 0.0, 0.0), wp.quat_identity()), hx=0.02, hy=0.02, hz=0.02
                )
        model = builder.finalize(device=wp.get_device())
        state = model.state()
        pipeline = _make_pipeline(model, True, body_pair_cell_size=10.0)
        contacts = pipeline.contacts()
        pipeline.collide(state, contacts)
        n, _s0, _s1, _nrm, _p0 = _contact_snapshot(contacts)
        self.assertGreater(n, 0)
        # the raw narrow-phase output must actually contain both orientations,
        # or this test is vacuous (geometry-type dispatch produces the swap)
        base_pipe = newton.CollisionPipeline(model, broad_phase="nxn")
        base_contacts = base_pipe.contacts()
        base_pipe.collide(state, base_contacts)
        nb = int(base_contacts.rigid_contact_count.numpy()[0])
        nz = base_contacts.rigid_contact_normal.numpy()[:nb, 2]
        self.assertGreater(int((nz > 0).sum()), 0)
        self.assertGreater(int((nz < 0).sum()), 0, "scene no longer produces swapped endpoint orders")
        # one flat patch between one body pair must occupy exactly ONE group;
        # without the canonical normal the two orientations bin separately
        stats = pipeline._body_pair_reducer.stats()
        self.assertEqual(stats["max_hashtable_entries"], 1, "endpoint order leaked into grouping")
        self.assertLessEqual(n, 7)


class TestBodyPairReductionSafety(unittest.TestCase):
    """Resource exhaustion must fail open deterministically, never corrupt memory."""

    def test_staging_overflow_is_reported(self):
        """Report contacts that overflow the staging buffer and keep the rest reduced.

        Every narrow-phase contact is staged before reduction, so a staging
        buffer smaller than the scene's contacts drops some of them. The frame
        is counted, the contact stream's reduction-overflow flag is set for the
        solver, and the staged contacts are still reduced.
        """
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        _sphere_grid_body(builder, (0.0, 0.0, 0.0095))  # 25 same-plane contacts
        builder.add_ground_plane()
        model = builder.finalize(device=wp.get_device())
        state = model.state()
        # The stage holds at least the automatic estimate; shrink it far below the ~25 candidates.
        with unittest.mock.patch("newton._src.sim.collide._estimate_rigid_contact_max", return_value=8):
            reduced = newton.CollisionPipeline(
                model,
                broad_phase="nxn",
                deterministic=wp.DeterministicMode.RUN_TO_RUN,
                rigid_contact_max=8,
                # Keep all eight admitted candidates in one cell so this tests
                # overflow reporting and actual reduction of the partial stage.
                body_pair_reduction=newton.CollisionPipeline.BodyPairReductionConfig(cell_size=10.0),
            )
        contacts = reduced.contacts()
        reduced.collide(state, contacts)
        stats = reduced._body_pair_reducer.stats()
        self.assertEqual(stats["total_frames"], 1)
        self.assertEqual(stats["input_overflow_frames"], 1)
        self.assertEqual(stats["sum_contacts_in"], 8)
        self.assertLess(stats["sum_contacts_kept"], stats["sum_contacts_in"])
        self.assertEqual(int(contacts.rigid_contact_count.numpy()[0]), stats["sum_contacts_kept"])
        self.assertNotEqual(int(contacts._reduction_overflow.numpy()[0]), 0)

    def test_output_capacity_need_not_hold_raw_contacts(self):
        """Stage every raw contact when ``rigid_contact_max`` holds only the reduced output."""
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        for k in range(10):
            _cylinder_foot(builder, ((k % 5) * 0.5, (k // 5) * 0.5, 0.0149))
        builder.add_ground_plane()
        model = builder.finalize(device=wp.get_device())
        state = model.state()
        raw = _collide_once(model, state, False, rigid_contact_max=4096)
        wide = _collide_once(model, state, True, rigid_contact_max=4096)
        n_raw = int(raw.rigid_contact_count.numpy()[0])
        n_kept = int(wide.rigid_contact_count.numpy()[0])
        self.assertLess(n_kept + 8, n_raw)
        pipeline = _make_pipeline(model, True, rigid_contact_max=n_kept + 8)
        contacts = pipeline.contacts()
        pipeline.collide(state, contacts)
        self.assertEqual(pipeline._body_pair_reducer.stats()["input_overflow_frames"], 0)
        self.assertEqual(int(contacts._reduction_overflow.numpy()[0]), 0)
        self.assertEqual(_full_contact_rows(contacts), _full_contact_rows(wide))

    def test_hashtable_saturation_keeps_whole_frame(self):
        """Keep the entire unreduced set when the group table budget is exceeded.

        Per-contact fail-open would let CUDA scheduling decide which groups get
        the last table entries -- a scheduling-dependent kept set. Exceeding
        the budget must instead fall back for the whole frame: every staged
        contact written unreduced, which is deterministic, and counted in telemetry.
        """
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        rng = np.random.default_rng(9)
        n_bodies = 1200  # > the 1024 minimum table capacity, one group each
        for k in range(n_bodies):
            x, y = (k % 40) * 0.5, (k // 40) * 0.5
            body = builder.add_body(
                xform=wp.transform(wp.vec3(x, y, 0.0095 + float(rng.uniform(0, 0.001))), wp.quat_identity()),
                mass=1.0,
            )
            builder.add_shape_sphere(body, radius=0.01)
        builder.add_ground_plane()
        model = builder.finalize(device=wp.get_device())
        state = model.state()

        base = newton.CollisionPipeline(model, broad_phase="nxn", deterministic=wp.DeterministicMode.RUN_TO_RUN)
        contacts_base = base.contacts()
        base.collide(state, contacts_base)
        n_base = int(contacts_base.rigid_contact_count.numpy()[0])
        self.assertGreater(n_base, 1024)

        # a size factor small enough to hit the 1024-entry floor: 1200 groups cannot fit
        pipeline = _make_pipeline(model, True, body_pair_hashtable_size_factor=1e-6)
        contacts = pipeline.contacts()
        output = _collide_capturing_output(pipeline, state, contacts)
        if output is not None:
            self.assertIn("hashtable_size_factor", output)
        self.assertEqual(int(contacts.body_pair_reduction_fallback.numpy()[0]), 1)
        n_red = int(contacts.rigid_contact_count.numpy()[0])
        stats = pipeline._body_pair_reducer.stats()
        self.assertEqual(n_red, n_base, "saturated frame must keep the whole unreduced set")
        self.assertEqual(
            _full_contact_rows(contacts),
            _full_contact_rows(contacts_base),
            "whole-frame fallback changed a solver-visible contact field or row order",
        )
        self.assertEqual(stats["fallback_frames"], 1)
        self.assertGreater(stats["probe_failures"], 0)
        self.assertEqual(stats["total_frames"], 1)
        self.assertEqual(stats["sum_contacts_in"], n_base)
        self.assertEqual(stats["sum_contacts_kept"], n_base)

    def test_saturation_is_flagged_and_warned_once(self):
        """Flag every saturated pass on the contact stream and warn once; a large factor clears both."""
        model = _plate_stack_model(worlds=2, plates=8)
        state = model.state()
        small = _make_pipeline(model, True, rigid_contact_max=65536, body_pair_hashtable_size_factor=1e-6)
        contacts = small.contacts()
        output = _collide_capturing_output(small, state, contacts, passes=2)
        stats = small.body_pair_reduction_stats()
        self.assertEqual(stats["fallback_frames"], 2)
        self.assertEqual(int(contacts.body_pair_reduction_fallback.numpy()[0]), 1)
        self.assertEqual(int(contacts._reduction_overflow.numpy()[0]), 0, "a fallback pass loses no contact")
        self.assertEqual(int(small.narrow_phase.group_contact_reducer.group_fallback.numpy()[1]), 1, "warned flag")
        if output is not None:
            self.assertEqual(output.count("Increase BodyPairReductionConfig.hashtable_size_factor"), 1, output)

        # The fallback writes the staged contacts unreduced, so a small buffer still overflows.
        tight = _make_pipeline(model, True, rigid_contact_max=32, body_pair_hashtable_size_factor=1e-6)
        tight_contacts = tight.contacts()
        _collide_capturing_output(tight, state, tight_contacts)
        self.assertEqual(int(tight_contacts.body_pair_reduction_fallback.numpy()[0]), 1)
        self.assertEqual(int(tight_contacts._reduction_overflow.numpy()[0]), 1)

        large = _make_pipeline(model, True, rigid_contact_max=65536, body_pair_hashtable_size_factor=8.0)
        large_contacts = large.contacts()
        output = _collide_capturing_output(large, state, large_contacts)
        self.assertEqual(large.body_pair_reduction_stats()["fallback_frames"], 0)
        self.assertEqual(int(large_contacts.body_pair_reduction_fallback.numpy()[0]), 0)
        if output is not None:
            self.assertNotIn("hashtable_size_factor", output)

    def test_buffer_stamp_must_match_pipeline(self):
        """Pair stamped buffers with reducing pipelines only, at the reducer's own capacity.

        The stamp is fixed at allocation, so it holds through clear() and graph
        replay. An unstamped buffer cannot be reduced, a stamped one cannot be
        refilled unreduced, and a stamped buffer of another capacity would let
        the narrow phase write past the reducer's scratch.
        """
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        _cylinder_foot(builder, (0.0, 0.0, 0.0175))
        builder.add_ground_plane()
        model = builder.finalize(device=wp.get_device())
        state = model.state()
        pipeline = _make_pipeline(model, True)
        plain = newton.CollisionPipeline(model, broad_phase="nxn")
        contacts = pipeline.contacts()
        self.assertTrue(contacts.rigid_contact_body_pair_reduced)
        contacts.clear()
        self.assertTrue(contacts.rigid_contact_body_pair_reduced)
        self.assertFalse(plain.contacts().rigid_contact_body_pair_reduced)
        with self.assertRaisesRegex(ValueError, "contacts\\(\\)"):
            plain.collide(state, contacts)
        for unstamped in (
            plain.contacts(),
            Contacts(rigid_contact_max=pipeline.rigid_contact_max, soft_contact_max=0, device=wp.get_device()),
        ):
            with self.assertRaisesRegex(ValueError, "contacts\\(\\)"):
                pipeline.collide(state, unstamped)
        oversized = _make_pipeline(model, True, rigid_contact_max=pipeline.rigid_contact_max * 2).contacts()
        with self.assertRaisesRegex(ValueError, "contacts\\(\\)"):
            pipeline.collide(state, oversized)
        self.assertEqual(int(oversized.rigid_contact_count.numpy()[0]), 0, "rejected buffer was written")

    def test_invalid_configuration_rejected(self):
        """Reject non-finite or non-positive reduction configuration at construction."""
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        _cylinder_foot(builder, (0.0, 0.0, 0.0175))
        builder.add_ground_plane()
        model = builder.finalize(device=wp.get_device())
        for kwargs in (
            {"body_pair_cell_size": 0.0},
            {"body_pair_cell_size": float("inf")},
            {"body_pair_cell_size": float("nan")},
            {"body_pair_cell_size": 1.0e-50},
            {"body_pair_hashtable_size_factor": 0.0},
        ):
            with self.assertRaises(ValueError, msg=f"accepted invalid {kwargs}"):
                _make_pipeline(model, True, **kwargs)
        for material_attributes in ("steel:min_torsional_patch_radius", (name for name in ("steel:x",)), [1]):
            with self.assertRaises(TypeError, msg=f"accepted material_attributes={material_attributes!r}"):
                _make_pipeline(model, True, body_pair_material_attributes=material_attributes)
        with self.assertRaises(TypeError, msg="accepted positional fields"):
            newton.CollisionPipeline.BodyPairReductionConfig(0.1, 2.0)

    def test_single_contact_groups_keep_every_contact(self):
        """Deliver the unreduced contacts when every group holds one contact.

        Single-collider bodies produce one contact per group; reduction cannot
        remove anything, so the result must match an unreduced pipeline.
        """
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        rng = np.random.default_rng(4)
        for k in range(24):
            body = builder.add_body(
                xform=wp.transform(
                    wp.vec3((k % 6) * 0.5, (k // 6) * 0.5, 0.0095 + float(rng.uniform(0, 0.001))),
                    wp.quat_identity(),
                ),
                mass=1.0,
            )
            builder.add_shape_sphere(body, radius=0.01)
        builder.add_ground_plane()
        model = builder.finalize(device=wp.get_device())
        state = model.state()

        base = newton.CollisionPipeline(model, broad_phase="nxn", deterministic=wp.DeterministicMode.RUN_TO_RUN)
        contacts_base = base.contacts()
        base.collide(state, contacts_base)
        n_base = int(contacts_base.rigid_contact_count.numpy()[0])

        pipeline = _make_pipeline(model, True)
        contacts = pipeline.contacts()
        pipeline.collide(state, contacts)
        n_red = int(contacts.rigid_contact_count.numpy()[0])

        self.assertEqual(n_red, n_base, "identity frame must keep every contact")
        self.assertEqual(
            _full_contact_rows(contacts),
            _full_contact_rows(contacts_base),
            "reduction changed a solver-visible contact field or row order",
        )
        stats = pipeline._body_pair_reducer.stats()
        self.assertEqual(stats["total_frames"], 1)
        self.assertEqual(stats["sum_contacts_in"], n_base)
        self.assertEqual(stats["sum_contacts_kept"], n_base)

    def test_groups_within_the_slot_budget_keep_every_contact(self):
        """Keep every contact of a group smaller than its slot budget.

        A plain box on the ground is ONE group of four contacts that all win a
        slot, so the result must match an unreduced pipeline.
        """
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.0495), wp.quat_identity()), mass=1.0)
        builder.add_shape_box(body, hx=0.05, hy=0.05, hz=0.05)
        builder.add_ground_plane()
        model = builder.finalize(device=wp.get_device())
        state = model.state()

        base = newton.CollisionPipeline(model, broad_phase="nxn", deterministic=wp.DeterministicMode.RUN_TO_RUN)
        contacts_base = base.contacts()
        base.collide(state, contacts_base)
        n_base = int(contacts_base.rigid_contact_count.numpy()[0])
        self.assertGreater(n_base, 1, "a box should rest on several contacts")

        pipeline = _make_pipeline(model, True)
        contacts = pipeline.contacts()
        pipeline.collide(state, contacts)
        n_red = int(contacts.rigid_contact_count.numpy()[0])
        self.assertEqual(n_red, n_base)
        self.assertEqual(
            _full_contact_rows(contacts),
            _full_contact_rows(contacts_base),
            "reduction changed a solver-visible contact field or row order",
        )

    def test_stats_totals_give_achieved_ratio(self):
        """Accumulate paired frame totals that yield the achieved reduction ratio.

        The max watermarks are independent and cannot form a ratio; the sums
        are paired per frame, so on a statically reducing scene the achieved
        ratio is exact: total_frames counts every collide, sum_contacts_in is
        frame-count times the (deterministic) input count, and kept stays
        strictly below in.  Clearing resets every accumulator, including the
        64-bit ones.
        """
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        _cylinder_foot(builder, (0.0, 0.0, 0.0175))
        builder.add_ground_plane()
        model = builder.finalize(device=wp.get_device())
        state = model.state()
        pipeline = _make_pipeline(model, True)
        contacts = pipeline.contacts()
        raw = newton.CollisionPipeline(model, broad_phase="nxn", deterministic=wp.DeterministicMode.RUN_TO_RUN)
        raw_contacts = raw.contacts()
        observed_in = 0
        observed_kept = 0
        observed_max_in = 0
        observed_max_kept = 0
        for _ in range(4):
            raw.collide(state, raw_contacts)
            frame_in = int(raw_contacts.rigid_contact_count.numpy()[0])
            pipeline.collide(state, contacts)
            frame_kept = int(contacts.rigid_contact_count.numpy()[0])
            observed_in += frame_in
            observed_kept += frame_kept
            observed_max_in = max(observed_max_in, frame_in)
            observed_max_kept = max(observed_max_kept, frame_kept)
        stats = pipeline._body_pair_reducer.stats()
        self.assertEqual(stats["total_frames"], 4)
        self.assertEqual(stats["sum_contacts_in"], observed_in)
        self.assertEqual(stats["sum_contacts_kept"], observed_kept)
        self.assertEqual(stats["max_contacts_in"], observed_max_in)
        self.assertEqual(stats["max_contacts_kept"], observed_max_kept)
        self.assertLess(stats["sum_contacts_kept"], stats["sum_contacts_in"], "cylinder foot must reduce")
        pipeline._body_pair_reducer.clear_stats()
        cleared = pipeline._body_pair_reducer.stats()
        for key in (
            "total_frames",
            "sum_contacts_in",
            "sum_contacts_kept",
            "max_contacts_in",
            "max_contacts_kept",
            "probe_failures",
            "cell_clamp_events",
            "invariant_violations",
            "input_overflow_frames",
            "fallback_frames",
        ):
            self.assertEqual(cleared[key], 0, f"{key} survived clear")

    def test_telemetry_rejected_during_capture(self):
        """Reject stats reads, clears and group refreshes while a CUDA graph capture is active.

        stats() would die on its device sync anyway, but cryptically;
        clear_stats() would silently record its zeroing into the graph and
        wipe telemetry on every replay.  Skipped on CPU devices.
        """
        device = wp.get_device()
        if not device.is_cuda:
            self.skipTest("CUDA graph capture requires a CUDA device")
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        _cylinder_foot(builder, (0.0, 0.0, 0.0175))
        builder.add_ground_plane()
        model = builder.finalize(device=device)
        state = model.state()
        pipeline = _make_pipeline(model, True)
        contacts = pipeline.contacts()
        with wp.ScopedCapture(device) as capture:
            # Record real reducer work first so the guard is exercised during
            # a non-empty capture, not only in an otherwise empty graph.
            pipeline.collide(state, contacts)
            with self.assertRaisesRegex(RuntimeError, "outside CUDA graph capture"):
                pipeline._body_pair_reducer.stats()
            with self.assertRaisesRegex(RuntimeError, "outside CUDA graph capture"):
                pipeline._body_pair_reducer.clear_stats()
            with self.assertRaisesRegex(RuntimeError, "outside CUDA graph capture"):
                pipeline.refresh_body_pair_reduction_groups()
        self.assertIsNotNone(capture.graph)


class TestBodyPairReductionRobustness(unittest.TestCase):
    """Remaining contract edges: matching, capacity, graph capture, grad, worlds."""

    def _foot_scene(self, pos=(5.13, 5.07, 0.0149)):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        _cylinder_foot(builder, pos)
        builder.add_ground_plane()
        return builder.finalize(device=wp.get_device())

    def test_sticky_matching_rejected_at_construction(self):
        """Reject replay that can change geometry after selecting support extremes."""
        model = self._foot_scene()
        with self.assertRaisesRegex(ValueError, "contact_matching"):
            newton.CollisionPipeline(
                model,
                broad_phase="nxn",
                deterministic=wp.DeterministicMode.RUN_TO_RUN,
                contact_matching="sticky",
                body_pair_reduction=newton.CollisionPipeline.BodyPairReductionConfig(),
            )

    def test_group_id_capacity_rejected_at_construction(self):
        """Reject scenes whose reduction-group count exceeds the exact key budget.

        Group ids pack exactly into the reduction key; overflow would alias
        two groups and could evict a patch's deepest contact, so the pipeline
        must refuse at construction rather than mask bits at runtime. Groups
        are material-equivalence classes: five bodies with distinct friction
        coefficients plus the ground are six groups against a patched budget
        of five (ids are 0-based, so a patched MAX_GROUP_ID of 4 admits five).
        """
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        for k in range(5):
            body = builder.add_body(xform=wp.transform(wp.vec3(0.2 * k, 0.0, 0.0095), wp.quat_identity()), mass=1.0)
            builder.add_shape_sphere(body, radius=0.01, cfg=newton.ModelBuilder.ShapeConfig(mu=0.1 * (k + 1)))
        builder.add_ground_plane()
        model = builder.finalize(device=wp.get_device())
        with unittest.mock.patch("newton._src.geometry.contact_reduction_body_pairs.MAX_GROUP_ID", 4):
            with self.assertRaisesRegex(ValueError, "at most 5 groups"):
                _make_pipeline(model, True)

    def test_cuda_graph_capture(self):
        """Capture collide() cold and replay it on changing states against an uncaptured reference.

        All reducer buffers are allocated at construction, so the very first
        collide on a fresh buffer can be captured.  Every solver-visible contact
        field is compared, on the settled pose and again after pitching the
        foot in place.  Skipped on CPU devices.
        """
        device = wp.get_device()
        if not device.is_cuda:
            self.skipTest("CUDA graph capture requires a CUDA device")
        model = self._foot_scene()
        state = model.state()
        pipeline = _make_pipeline(model, True)
        contacts = pipeline.contacts()
        with wp.ScopedCapture(device) as capture:
            pipeline.collide(state, contacts)
        wp.capture_launch(capture.graph)
        wp.capture_launch(capture.graph)

        state_ref = model.state()
        ref = _make_pipeline(model, True)
        contacts_ref = ref.contacts()
        ref.collide(state_ref, contacts_ref)
        self.assertEqual(_full_contact_rows(contacts), _full_contact_rows(contacts_ref), "captured rows changed")

        # mutate the captured state IN PLACE (the graph holds the pointers):
        # pitch shifts depth ownership across the foot, changing the kept set
        q = state.body_q.numpy()
        pitch = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), 0.05)
        q[0][3:7] = [pitch[0], pitch[1], pitch[2], pitch[3]]
        state.body_q.assign(q)
        state_ref.body_q.assign(q)
        wp.capture_launch(capture.graph)
        rows_before = _full_contact_rows(contacts_ref, canonical=True)
        ref.collide(state_ref, contacts_ref)
        rows_after = _full_contact_rows(contacts_ref, canonical=True)
        self.assertNotEqual(
            rows_before, rows_after, "pitch did not change the reference output; the changing-state leg is vacuous"
        )
        self.assertGreater(int(contacts.rigid_contact_count.numpy()[0]), 0)
        self.assertEqual(_full_contact_rows(contacts), _full_contact_rows(contacts_ref), "captured rows changed")

    def test_graphs_share_buffers_and_pipeline(self):
        """Capture several graphs, and buffers, on one reducing pipeline and replay them in any order.

        The reducer keeps no state across frames, so separate substep and
        reset graphs into one buffer, or graphs into two double-buffered
        Contacts, replay to the eager result.  Skipped on CPU devices.
        """
        device = wp.get_device()
        if not device.is_cuda:
            self.skipTest("CUDA graph capture requires a CUDA device")
        model = self._foot_scene()
        state = model.state()
        pipeline = _make_pipeline(model, True, contact_matching="latest")
        contacts_a = pipeline.contacts()
        contacts_b = pipeline.contacts()
        with wp.ScopedCapture(device) as step_a:
            pipeline.collide(state, contacts_a)
        with wp.ScopedCapture(device) as reset_a:
            pipeline.reset_contact_matching()
            pipeline.collide(state, contacts_a)
        with wp.ScopedCapture(device) as step_b:
            pipeline.collide(state, contacts_b)
        ref = _make_pipeline(model, True)
        contacts_ref = ref.contacts()
        ref.collide(state, contacts_ref)
        expected = _full_contact_rows(contacts_ref)
        for graph in (step_a, step_b, reset_a, step_b, step_a, step_a):
            wp.capture_launch(graph.graph)
        contacts_a.clear()
        wp.capture_launch(step_a.graph)
        self.assertEqual(_full_contact_rows(contacts_a), expected)
        self.assertEqual(_full_contact_rows(contacts_b), expected)
        self.assertTrue(contacts_a.rigid_contact_body_pair_reduced)

    def test_semi_implicit_consumes_reduced_contacts_in_capture(self):
        """Replay collision and a semi-implicit step using the same reduced contact buffer."""
        device = wp.get_device()
        if not device.is_cuda:
            self.skipTest("CUDA graph capture requires a CUDA device")
        model = self._foot_scene()
        state_0, state_1 = model.state(), model.state()
        pipeline = _make_pipeline(model, True)
        contacts = pipeline.contacts()
        solver = newton.solvers.SolverSemiImplicit(model)
        control = model.control()
        pipeline.collide(state_0, contacts)
        solver.step(state_0, state_1, control, contacts, DT)
        with wp.ScopedCapture(device) as capture:
            state_0.clear_forces()
            pipeline.collide(state_0, contacts)
            solver.step(state_0, state_1, control, contacts, DT)
        wp.capture_launch(capture.graph)
        self.assertTrue(np.isfinite(state_1.body_q.numpy()).all())

    def test_reducer_launches_stay_off_the_tape(self):
        """Record no reducer bookkeeping launches on an active autodiff tape.

        Every reducer kernel has backward disabled; recording them would only
        bloat the tape. This guards the whole collide() path including the
        hashtable maintenance kernels.
        """
        model = self._foot_scene()
        state = model.state()
        pipeline = _make_pipeline(model, True)
        contacts = pipeline.contacts()
        pipeline.collide(state, contacts)
        tape = wp.Tape()
        with tape:
            pipeline.collide(state, contacts)
        recorded = [launch[0].key for launch in tape.launches if isinstance(launch, (list, tuple))]
        reducer_kernels = [key for key in recorded if "group" in key or "clear_active" in key or "active_count" in key]
        self.assertEqual(reducer_kernels, [], "reducer bookkeeping was recorded on the tape")

    def test_requires_grad_diff_augmentation(self):
        """Evaluate finite differentiable contact distances on the compacted set."""
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        _cylinder_foot(builder, (5.13, 5.07, 0.0149))
        builder.add_ground_plane()
        model = builder.finalize(device=wp.get_device(), requires_grad=True)
        state = model.state()
        pipeline = newton.CollisionPipeline(
            model,
            broad_phase="nxn",
            deterministic=wp.DeterministicMode.RUN_TO_RUN,
            body_pair_reduction=newton.CollisionPipeline.BodyPairReductionConfig(),
            requires_grad=True,
        )
        contacts = pipeline.contacts()
        pipeline.collide(state, contacts)
        n = int(contacts.rigid_contact_count.numpy()[0])
        self.assertGreater(n, 0)
        distance = wp.zeros(contacts.rigid_contact_max, dtype=float, device=model.device, requires_grad=True)
        newton.eval_rigid_contact_kinematics(model, state, contacts, out_distance=distance)
        d = distance.numpy()[:n]
        self.assertTrue(np.isfinite(d).all())

    def test_multi_world_independence(self):
        """Reduce two worlds' identical feet to identical per-world kept sets.

        Worlds must not share groups: each world's foot keeps its own deepest
        and extremes, and the kept count is the same for identical scenes.
        """
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        for _ in range(2):
            builder.begin_world()
            _cylinder_foot(builder, (5.13, 5.07, 0.0149))
            builder.end_world()
        builder.add_ground_plane()
        model = builder.finalize(device=wp.get_device())
        state = model.state()
        red = _collide_once(model, state, reduce_body_pairs=True, body_pair_cell_size=10.0)
        n, s0, s1, _, _ = _contact_snapshot(red)
        shape_body = model.shape_body.numpy()
        per_world = [0, 0]
        for k in range(n):
            b = shape_body[s0[k]] if shape_body[s0[k]] >= 0 else shape_body[s1[k]]
            per_world[0 if b < model.body_count // 2 else 1] += 1
        self.assertEqual(per_world[0], per_world[1])
        self.assertGreaterEqual(per_world[0], 3)
        self.assertLessEqual(per_world[0], 7)


class TestBodyPairReductionGroupAssignment(unittest.TestCase):
    """Group assignment must be stable at world axes and under rigid translation."""

    def test_grouping_uses_effective_surface_midpoint(self):
        """Keep unequal-margin contacts together by their physical surface center.

        The two staged contacts have different centerline midpoints but exactly
        the same midpoint after applying their shapes' margins. The tilted
        normal gives the centerline displacement a component on the selected
        bin plane, large enough to cross the 2 cm cell grid. A centerline
        implementation therefore creates two table entries; the
        effective-surface implementation creates one.
        """
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        body = builder.add_body(xform=wp.transform_identity(), mass=1.0)
        shape_a = builder.add_shape_sphere(body, radius=0.01)
        shape_b = builder.add_shape_sphere(body, radius=0.01, cfg=newton.ModelBuilder.ShapeConfig(margin=0.2))
        ground = builder.add_ground_plane()
        model = builder.finalize(device=wp.get_device())
        state = model.state()
        pipeline = _make_pipeline(model, True, body_pair_cell_size=0.02)
        reducer = pipeline.narrow_phase.group_contact_reducer

        normal = np.array([0.3, 0.0, np.sqrt(1.0 - 0.3**2)], dtype=np.float32)
        margin_b = float(model.shape_margin.numpy()[shape_b])
        self.assertGreater(margin_b, 0.1)
        pipeline.collide(state, pipeline.contacts())  # fills the pipeline's per-shape data
        reducer.clear_active()
        # Staged IDs start at one. Both contacts touch: separation is distance minus margins.
        position_depth = np.zeros((reducer.position_depth.shape[0], 4), dtype=np.float32)
        position_depth[1] = (0.0, 0.0, 0.0, 0.0)
        position_depth[2, :3] = -0.5 * margin_b * normal
        position_depth[2, 3] = margin_b
        reducer.position_depth.assign(position_depth)
        encoded = np.zeros((reducer.normal.shape[0], 2), dtype=np.float32)
        encoded[1:3] = _encode_oct(normal)
        reducer.normal.assign(encoded)
        pairs = np.zeros((reducer.shape_pairs.shape[0], 2), dtype=np.int32)
        pairs[1] = (shape_a, ground)
        pairs[2] = (shape_b, ground)
        reducer.shape_pairs.assign(pairs)
        reducer.contact_count.assign(np.array([2], dtype=np.int32))
        wp.launch(
            register_group_contacts_kernel,
            dim=1,
            inputs=[
                reducer.get_data_struct(),
                reducer.get_group_data_struct(state.body_q, model.shape_body),
                model.shape_type,
                pipeline.geom_data,
                model.shape_gap,
                pipeline.geom_transform,
                wp.zeros(0, dtype=wp.vec3),
                wp.zeros(0, dtype=wp.vec3),
                0.0,
                0.0,
                0,
                wp.zeros(1, dtype=int),
                1,
            ],
        )
        entries = reducer.group_contact_entry.numpy()[1:3]
        self.assertTrue(np.all(entries >= 0), "a staged contact was not admitted")
        self.assertEqual(entries[0], entries[1])
        pos = reducer.group_contact_pos2d.numpy()[1:3]
        np.testing.assert_allclose(pos[0], pos[1], atol=1e-6)

    def test_kept_set_invariant_under_translation(self):
        """Keep the identical relative contact set after translating the scene.

        Symmetric collider layouts tie in the scan directions constantly (a row
        of foot cylinders shares a coordinate exactly). The old tie-break hashed
        contact content, and a static shape's witness point is world-space, so
        pure translation flipped winners: a foot sliding in a straight line
        churned its kept set. The geometric tie-break is measured in the
        pair-anchored face frame and cannot see translation.
        """
        offsets = ((0.0, 0.0), (0.37, 0.53), (1.24, -0.86))
        kept_sets = []
        for ox, oy in offsets:
            builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
            body = _cylinder_foot(builder, (ox, oy, 0.0175))
            builder.add_ground_plane()
            model = builder.finalize(device=wp.get_device())
            state = model.state()
            contacts = _collide_once(model, state, reduce_body_pairs=True)
            n, s0, s1, _nrm, _p0 = _contact_snapshot(contacts)
            self.assertGreater(n, 0)
            # canonicalize in the BODY frame: witness points on the static plane
            # are stored world-space and legitimately move with the scene, so
            # compare positions relative to the foot instead.
            pts = _world_points0(model, state, contacts) - state.body_q.numpy()[body][:3]
            rows = sorted(
                (int(a), int(b), *(round(float(v), 5) for v in p)) for a, b, p in zip(s0, s1, pts, strict=True)
            )
            kept_sets.append(rows)
        self.assertEqual(kept_sets[0], kept_sets[1], "kept set changed under translation")
        self.assertEqual(kept_sets[0], kept_sets[2], "kept set changed under translation")


class TestBodyPairReductionVerifier(unittest.TestCase):
    """The verify mode re-derives every keep/discard decision and finds zero disagreements."""

    def test_kept_set_independent_of_previous_step(self):
        """Reduce a state to the same kept set whether or not a busier step preceded it.

        The pass carries capacity-sized scratch across steps -- keep flags, the
        per-contact hashtable-entry cache, and the per-entry slot values -- and
        refreshes only the live range each step, so nothing may depend on how
        busy the previous step was. Drive one pipeline through a three-foot step
        and then a one-foot step, and require the one-foot result to match a
        pipeline that only ever saw that state.
        """
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        feet = [_cylinder_foot(builder, (1.5 * k, 0.0, 0.020)) for k in range(3)]
        builder.add_ground_plane()
        model = builder.finalize(device=wp.get_device())

        state_busy = model.state()
        state_quiet = model.state()
        q = state_quiet.body_q.numpy()
        for b in feet[1:]:
            q[b][2] += 5.0  # lift two feet clear of the ground
        state_quiet.body_q.assign(q)

        with_history = _make_pipeline(model, True, body_pair_verify=True)
        contacts_h = with_history.contacts()
        with_history.collide(state_busy, contacts_h)
        n_busy = int(contacts_h.rigid_contact_count.numpy()[0])
        with_history.collide(state_quiet, contacts_h)

        fresh = _make_pipeline(model, True, body_pair_verify=True)
        contacts_f = fresh.contacts()
        fresh.collide(state_quiet, contacts_f)

        n_h, s0_h, s1_h, _nrm_h, p0_h = _contact_snapshot(contacts_h)
        n_f, s0_f, s1_f, _nrm_f, p0_f = _contact_snapshot(contacts_f)
        self.assertGreater(n_busy, n_f, "the busy step must really register more contacts")
        self.assertEqual(n_h, n_f, "kept count depends on the previous step")

        def canonical(s0, s1, p0):
            rows = [(int(a), int(b), *(round(float(v), 6) for v in p)) for a, b, p in zip(s0, s1, p0, strict=True)]
            return sorted(rows)

        self.assertEqual(canonical(s0_h, s1_h, p0_h), canonical(s0_f, s1_f, p0_f))
        for pipe in (with_history, fresh):
            stats = pipe._body_pair_reducer.stats()
            self.assertEqual(stats["invariant_violations"], 0)


class TestBodyPairReductionTouchingFootprint(unittest.TestCase):
    """Speculative candidates must not displace the touching support polygon."""

    GAP = 0.005

    def _model(self, *, device, penetration=0.0005):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        builder.rigid_gap = self.GAP
        body = _speculative_ring_body(builder, (0.0, 0.0, 0.0015 - penetration))
        builder.add_ground_plane()
        model = builder.finalize(device=device)
        return model, body

    def test_touching_footprint_survives_speculative_ring(self):
        """Keep at least three spanning touching contacts next to the speculative ring."""
        model, body = self._model(device=wp.get_device())
        state = model.state()
        raw = _collide_once(model, state, False)
        red = _collide_once(model, state, True)
        n_raw = int(raw.rigid_contact_count.numpy()[0])
        n_red = int(red.rigid_contact_count.numpy()[0])
        center = state.body_q.numpy()[body][:2]

        raw_gaps, raw_mid = _world_gaps(model, state, raw)
        raw_touch = raw_mid[raw_gaps <= 0.0]
        raw_spec = raw_mid[raw_gaps > 0.0]
        self.assertGreaterEqual(len(raw_touch), 3, "scene has no touching footprint; the probe is vacuous")
        self.assertGreaterEqual(len(raw_spec), 6, "scene has no speculative ring; the probe is vacuous")
        self.assertLess(_max_angular_hole(raw_touch[:, :2], center), np.pi)
        self.assertGreater(
            float(np.linalg.norm(raw_spec[:, :2] - center, axis=1).min()),
            float(np.linalg.norm(raw_touch[:, :2] - center, axis=1).max()),
            "speculative ring must lie outside the touching footprint for this probe to bite",
        )

        self.assertLess(n_red, n_raw, "reducer removed nothing")
        red_gaps, red_mid = _world_gaps(model, state, red)
        red_touch = red_mid[red_gaps <= 0.0]
        red_spec = red_mid[red_gaps > 0.0]
        self.assertGreaterEqual(len(red_touch), 3, f"touching footprint collapsed to {len(red_touch)} contact(s)")
        self.assertLess(
            _max_angular_hole(red_touch[:, :2], center),
            np.pi,
            "kept touching contacts do not surround the body: it would tip",
        )
        self.assertGreaterEqual(len(red_spec), 1, "speculative envelope must stay represented")

    def test_touching_footprint_kept_set_is_stable_at_rest(self):
        """Repeat collides of the resting body keep the same touching representatives."""
        model, _ = self._model(device=wp.get_device())
        state = model.state()
        pipeline = _make_pipeline(model, True)
        contacts = pipeline.contacts()
        previous = None
        for _ in range(5):
            pipeline.collide(state, contacts)
            gaps, mid = _world_gaps(model, state, contacts)
            touch = np.round(mid[gaps <= 0.0][:, :2] * 1.0e4).astype(int)
            rows = sorted(map(tuple, touch.tolist()))
            if previous is not None:
                self.assertEqual(rows, previous, "touching representatives changed on an unchanged state")
            previous = rows


if __name__ == "__main__":
    unittest.main()
