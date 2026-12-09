# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""
Unit tests for `geometry/contacts.py`.

Tests all components of the ContactsKamino data types and operations.
"""

import logging
import unittest
from collections.abc import Callable
from types import SimpleNamespace

import numpy as np
import warp as wp

import newton
from newton._src.sim import Model, ModelBuilder, State
from newton._src.sim.contacts import Contacts
from newton._src.solvers.kamino._src.core.model import ModelKamino
from newton._src.solvers.kamino._src.geometry.contacts import (
    ContactMode,
    ContactsKamino,
    convert_contacts_kamino_to_newton,
    convert_contacts_newton_to_kamino,
    make_contact_frame_xnorm,
    make_contact_frame_znorm,
)
from newton._src.solvers.kamino._src.geometry.keying import KeySorter
from newton._src.solvers.kamino._src.geometry.primitive.pipeline import CollisionPipelinePrimitive
from newton._src.solvers.kamino._src.geometry.unified import CollisionPipelineUnifiedKamino
from newton._src.solvers.kamino._src.solvers.warmstart import (
    _count_current_contacts_by_cached_pair,
    warmstart_contacts_by_matched_geom_pair_key_and_position_with_net_force_backup,
)
from newton.tests.kamino import expect_contact_capacity_warning, setup_test_output, setup_tests, test_context
from newton.tests.unittest_utils import NewtonTestCase

logger = logging.getLogger(__name__)

_NEWTON_CONTACT_CAPACITY = 64

###
# Builders
###


def build_nunchaku_scene(
    builder: ModelBuilder | None = None,
    ground: bool = True,
) -> ModelBuilder:
    """
    Constructs a nunchaku model: two boxes connected by a sphere via ball joints.

    Three bodies (two boxes + one sphere) connected by spherical joints,
    optionally resting on a ground plane. With the ground plane present the
    scene produces 9 contacts (4 per box + 1 sphere), all between a dynamic
    body and the static ground -- i.e. every contact exercises the static-swap
    branch of N->K (Kamino ``bid_A == -1``).

    Args:
        builder: An optional existing model builder to populate.
            If ``None``, a new builder is created.
        ground: Whether to add a static ground plane.

    Returns:
        The populated :class:`ModelBuilder`.
    """
    if builder is None:
        builder = ModelBuilder()

    d, w, h, r = 0.5, 0.1, 0.1, 0.05
    no_gap = ModelBuilder.ShapeConfig(gap=0.0)

    b0 = builder.add_link()
    builder.add_shape_box(b0, hx=0.5 * d, hy=0.5 * w, hz=0.5 * h, cfg=no_gap)

    b1 = builder.add_link()
    builder.add_shape_sphere(b1, radius=r, cfg=no_gap)

    b2 = builder.add_link()
    builder.add_shape_box(b2, hx=0.5 * d, hy=0.5 * w, hz=0.5 * h, cfg=no_gap)

    j0 = builder.add_joint_ball(
        parent=-1,
        child=b0,
        parent_xform=wp.transform(p=wp.vec3(0.5 * d, 0.0, 0.5 * h), q=wp.quat_identity()),
        child_xform=wp.transform(p=wp.vec3(0.0, 0.0, 0.0), q=wp.quat_identity()),
    )
    j1 = builder.add_joint_ball(
        parent=b0,
        child=b1,
        parent_xform=wp.transform(p=wp.vec3(0.5 * d, 0.0, 0.0), q=wp.quat_identity()),
        child_xform=wp.transform(p=wp.vec3(-r, 0.0, 0.0), q=wp.quat_identity()),
    )
    j2 = builder.add_joint_ball(
        parent=b1,
        child=b2,
        parent_xform=wp.transform(p=wp.vec3(r, 0.0, 0.0), q=wp.quat_identity()),
        child_xform=wp.transform(p=wp.vec3(-0.5 * d, 0.0, 0.0), q=wp.quat_identity()),
    )
    builder.add_articulation([j0, j1, j2])

    if ground:
        builder.add_ground_plane()

    return builder


def build_two_box_stack_scene(
    builder: ModelBuilder | None = None,
    penetration: float = 0.02,
) -> ModelBuilder:
    """
    Constructs a two-free-body box stack with no ground plane.

    Both boxes are dynamic (free joints), so every contact between them
    exercises the *no-swap* branch of N->K (Kamino A = Newton shape0,
    Kamino B = Newton shape1, both with ``bid >= 0``).

    Args:
        builder: An optional existing model builder to populate.
            If ``None``, a new builder is created.
        penetration: How deeply the upper box is pushed into the lower box
            along the Z axis. Must be small enough that Newton's contact
            detector reports the resulting points as penetrating
            (``distance <= 0``).

    Returns:
        The populated :class:`ModelBuilder`.
    """
    if builder is None:
        builder = ModelBuilder()

    h = 0.25
    no_gap = ModelBuilder.ShapeConfig(gap=0.0)

    b0 = builder.add_link()
    builder.add_shape_box(b0, hx=h, hy=h, hz=h, cfg=no_gap)
    j0 = builder.add_joint_free(
        parent=-1,
        child=b0,
        parent_xform=wp.transform(p=wp.vec3(0.0, 0.0, h), q=wp.quat_identity()),
        child_xform=wp.transform_identity(),
    )
    builder.add_articulation([j0])

    b1 = builder.add_link()
    builder.add_shape_box(b1, hx=h, hy=h, hz=h, cfg=no_gap)
    j1 = builder.add_joint_free(
        parent=-1,
        child=b1,
        parent_xform=wp.transform(
            p=wp.vec3(0.0, 0.0, 3.0 * h - penetration),
            q=wp.quat_identity(),
        ),
        child_xform=wp.transform_identity(),
    )
    builder.add_articulation([j1])

    return builder


def build_dynamic_static_sphere_scene(
    builder: ModelBuilder | None = None,
    penetration: float = 0.02,
) -> ModelBuilder:
    """
    Constructs a dynamic sphere resting against a static (world-attached) sphere.

    The dynamic sphere is added first (shape 0, ``body == 0``) and a
    world-static sphere is added second (shape 1, ``body == -1``). Newton's
    collision detector preserves this ordering, so the resulting contact has
    ``shape0`` = dynamic and ``shape1`` = static. This is the only scene
    in this file that exercises the *swap* branch of the N->K kernel
    (``bid_1 < 0`` triggers Kamino A <- shape1, Kamino B <- shape0). The
    ``add_ground_plane`` builder, by contrast, gets re-ordered by Newton to
    appear as ``shape0`` and thus only exercises the no-swap branch.
    """
    if builder is None:
        builder = ModelBuilder()

    r = 0.1
    no_gap = ModelBuilder.ShapeConfig(gap=0.0)

    b = builder.add_link()
    builder.add_shape_sphere(b, radius=r, cfg=no_gap)
    j = builder.add_joint_free(
        parent=-1,
        child=b,
        parent_xform=wp.transform(
            p=wp.vec3(0.0, 0.0, 2.0 * r - penetration),
            q=wp.quat_identity(),
        ),
        child_xform=wp.transform_identity(),
    )
    builder.add_articulation([j])

    builder.add_shape_sphere(-1, radius=r, cfg=no_gap)
    return builder


def build_box_on_plane_scene(
    box_z: float,
    margin: float = 0.0,
    gap: float = 0.0,
    half_extent: float = 0.25,
) -> ModelBuilder:
    """Construct a single free box hovering above / resting on a static ground plane.

    The box centre is placed at ``box_z`` so that its bottom face sits at
    ``box_z - half_extent`` above the ground surface (``z = 0``).
    """
    cfg = ModelBuilder.ShapeConfig(margin=margin, gap=gap)
    builder = ModelBuilder()
    builder.begin_world()
    body = builder.add_link(xform=wp.transform(p=wp.vec3(0.0, 0.0, box_z), q=wp.quat_identity()))
    builder.add_shape_box(body, hx=half_extent, hy=half_extent, hz=half_extent, cfg=cfg)
    joint = builder.add_joint_free(
        parent=-1,
        child=body,
        parent_xform=wp.transform_identity(),
        child_xform=wp.transform_identity(),
    )
    builder.add_articulation([joint])
    builder.add_ground_plane(cfg=cfg)
    builder.end_world()
    return builder


###
# Module configs
###

wp.set_module_options({"enable_backward": False, "default_grid_stride": False})

###
# Kernels
###


@wp.kernel
def _compute_contact_frame_znorm(
    # Inputs:
    normal: wp.array[wp.vec3f],
    # Outputs:
    frame: wp.array[wp.mat33f],
):
    tid = wp.tid()
    frame[tid] = make_contact_frame_znorm(normal[tid])


@wp.kernel
def _compute_contact_frame_xnorm(
    # Inputs:
    normal: wp.array[wp.vec3f],
    # Outputs:
    frame: wp.array[wp.mat33f],
):
    tid = wp.tid()
    frame[tid] = make_contact_frame_xnorm(normal[tid])


@wp.kernel
def _compute_contact_mode(
    # Inputs:
    velocity: wp.array[wp.vec3f],
    # Outputs:
    mode: wp.array[wp.int32],
):
    tid = wp.tid()
    mode[tid] = wp.static(ContactMode.make_compute_mode_func())(velocity[tid])


###
# Launchers
###


def compute_contact_frame_znorm(normal: wp.array[wp.vec3f], frame: wp.array[wp.mat33f], num_threads: int = 1):
    wp.launch(
        _compute_contact_frame_znorm,
        dim=num_threads,
        inputs=[normal],
        outputs=[frame],
        device=normal.device,
    )


def compute_contact_frame_xnorm(normal: wp.array[wp.vec3f], frame: wp.array[wp.mat33f], num_threads: int = 1):
    wp.launch(
        _compute_contact_frame_xnorm,
        dim=num_threads,
        inputs=[normal],
        outputs=[frame],
        device=normal.device,
    )


def compute_contact_mode(velocity: wp.array[wp.vec3f], mode: wp.array[wp.int32], num_threads: int = 1):
    wp.launch(
        _compute_contact_mode,
        dim=num_threads,
        inputs=[velocity],
        outputs=[mode],
        device=velocity.device,
    )


###
# Functions
###


def _quat_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate vector v by quaternion q (x, y, z, w convention from Warp transforms)."""
    qx, qy, qz, qw = q[0], q[1], q[2], q[3]
    t = 2.0 * np.cross(np.array([qx, qy, qz]), v)
    return v + qw * t + np.cross(np.array([qx, qy, qz]), t)


def _transform_point(xform: np.ndarray, point: np.ndarray) -> np.ndarray:
    """Apply a Warp transform (p[0:3], q[3:7]) to a point."""
    return xform[:3] + _quat_rotate(xform[3:], point)


def _make_contact_frame_znorm_np(n: np.ndarray) -> np.ndarray:
    """NumPy reference of :func:`make_contact_frame_znorm`.

    Returns the 3x3 rotation ``R = world <- contact`` whose columns are
    ``[t, o, n]`` (tangent, other, normal), built with the same tangent-axis
    selection rule as the Warp ``@wp.func`` (`UNIT_X` unless ``|n . X| >=
    cos(pi/6)``, in which case `UNIT_Y`).
    """
    cos_pi_6 = 0.8660254037844387
    unit_x = np.array([1.0, 0.0, 0.0])
    unit_y = np.array([0.0, 1.0, 0.0])

    n = np.asarray(n, dtype=np.float64)
    n = n / np.linalg.norm(n)
    e = unit_x if abs(np.dot(n, unit_x)) < cos_pi_6 else unit_y
    o = np.cross(n, e)
    o = o / np.linalg.norm(o)
    t = np.cross(o, n)
    t = t / np.linalg.norm(t)
    return np.column_stack([t, o, n])


###
# Tests
###


class TestGeometryContactFrames(NewtonTestCase):
    def setUp(self):
        if not test_context.setup_done:
            setup_tests(clear_cache=False)
        self.default_device = wp.get_device(test_context.device)
        self.verbose = test_context.verbose  # Set to True for detailed output

        setup_test_output(self, verbose=self.verbose)

    def test_01_make_contact_frame_znorm(self):
        # Create a normal vectors
        test_normals: list[wp.vec3f] = []

        # Add normals for which to test contact frame creation
        test_normals.append(wp.vec3f(1.0, 0.0, 0.0))
        test_normals.append(wp.vec3f(0.0, 1.0, 0.0))
        test_normals.append(wp.vec3f(0.0, 0.0, 1.0))
        test_normals.append(wp.vec3f(-1.0, 0.0, 0.0))
        test_normals.append(wp.vec3f(0.0, -1.0, 0.0))
        test_normals.append(wp.vec3f(0.0, 0.0, -1.0))

        # Create the input output arrays
        normals = wp.array(test_normals, dtype=wp.vec3f, device=self.default_device)
        frames = wp.zeros(shape=(len(test_normals),), dtype=wp.mat33f, device=self.default_device)

        # Compute the contact frames
        compute_contact_frame_znorm(normal=normals, frame=frames, num_threads=len(test_normals))
        logger.debug("normals:\n%s\n", normals)
        logger.debug("frames:\n%s\n", frames)

        # Extract numpy arrays for comparison
        frames_np = frames.numpy()

        # Check determinants of each frame
        for i in range(len(test_normals)):
            det = np.linalg.det(frames_np[i])
            self.assertTrue(np.isclose(det, 1.0, atol=1e-6))

        # Check each primitive frame
        self.assertTrue(
            np.allclose(frames_np[0], np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]), atol=1e-6)
        )
        self.assertTrue(
            np.allclose(frames_np[1], np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]]), atol=1e-6)
        )
        self.assertTrue(
            np.allclose(frames_np[2], np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]), atol=1e-6)
        )
        self.assertTrue(
            np.allclose(frames_np[3], np.array([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]), atol=1e-6)
        )
        self.assertTrue(
            np.allclose(frames_np[4], np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]]), atol=1e-6)
        )
        self.assertTrue(
            np.allclose(frames_np[5], np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]]), atol=1e-6)
        )

    def test_02_make_contact_frame_xnorm(self):
        # Create a normal vectors
        test_normals: list[wp.vec3f] = []

        # Add normals for which to test contact frame creation
        test_normals.append(wp.vec3f(1.0, 0.0, 0.0))
        test_normals.append(wp.vec3f(0.0, 1.0, 0.0))
        test_normals.append(wp.vec3f(0.0, 0.0, 1.0))
        test_normals.append(wp.vec3f(-1.0, 0.0, 0.0))
        test_normals.append(wp.vec3f(0.0, -1.0, 0.0))
        test_normals.append(wp.vec3f(0.0, 0.0, -1.0))

        # Create the input output arrays
        normals = wp.array(test_normals, dtype=wp.vec3f, device=self.default_device)
        frames = wp.zeros(shape=(len(test_normals),), dtype=wp.mat33f, device=self.default_device)

        # Compute the contact frames
        compute_contact_frame_xnorm(normal=normals, frame=frames, num_threads=len(test_normals))
        logger.debug("normals:\n%s\n", normals)
        logger.debug("frames:\n%s\n", frames)

        # Extract numpy arrays for comparison
        frames_np = frames.numpy()

        # Check determinants of each frame
        for i in range(len(test_normals)):
            det = np.linalg.det(frames_np[i])
            self.assertTrue(np.isclose(det, 1.0, atol=1e-6))


class TestGeometryContactMode(NewtonTestCase):
    def setUp(self):
        if not test_context.setup_done:
            setup_tests(clear_cache=False)
        self.default_device = wp.get_device(test_context.device)
        self.verbose = test_context.verbose  # Set to True for detailed output

        setup_test_output(self, verbose=self.verbose)

    def test_01_contact_mode_opening(self):
        v_input = wp.array([wp.vec3f(0.0, 0.0, 0.01)], dtype=wp.vec3f, device=self.default_device)
        mode_output = wp.zeros(shape=(1,), dtype=wp.int32, device=self.default_device)
        compute_contact_mode(velocity=v_input, mode=mode_output, num_threads=1)
        mode_int32 = mode_output.numpy()[0]
        mode = ContactMode(int(mode_int32))
        logger.debug("mode: %s (int: %s)", mode, int(mode_int32))
        self.assertEqual(mode, ContactMode.OPENING)

    def test_02_contact_mode_sticking(self):
        v_input = wp.array([wp.vec3f(0.0, 0.0, 1e-7)], dtype=wp.vec3f, device=self.default_device)
        mode_output = wp.zeros(shape=(1,), dtype=wp.int32, device=self.default_device)
        compute_contact_mode(velocity=v_input, mode=mode_output, num_threads=1)
        mode_int32 = mode_output.numpy()[0]
        mode = ContactMode(int(mode_int32))
        logger.debug("mode: %s (int: %s)", mode, int(mode_int32))
        self.assertEqual(mode, ContactMode.STICKING)

    def test_03_contact_mode_slipping(self):
        v_input = wp.array([wp.vec3f(0.1, 0.0, 0.0)], dtype=wp.vec3f, device=self.default_device)
        mode_output = wp.zeros(shape=(1,), dtype=wp.int32, device=self.default_device)
        compute_contact_mode(velocity=v_input, mode=mode_output, num_threads=1)
        mode_int32 = mode_output.numpy()[0]
        mode = ContactMode(int(mode_int32))
        logger.debug("mode: %s (int: %s)", mode, int(mode_int32))
        self.assertEqual(mode, ContactMode.SLIDING)


class TestGeometryContacts(NewtonTestCase):
    def setUp(self):
        if not test_context.setup_done:
            setup_tests(clear_cache=False)
        self.default_device = wp.get_device(test_context.device)
        self.verbose = test_context.verbose  # Set to True for detailed output

        setup_test_output(self, verbose=self.verbose)

    def test_current_pair_counts_match_legacy_warmstart_scan(self):
        """Match legacy fallback pair counts at cached sorted range starts."""
        old_keys = np.array([9, 4, 9, 7, 4, 12], dtype=np.uint64)
        current_keys = np.array([9, 4, 9, 9, 12, 5, 4], dtype=np.uint64)
        old_count = len(old_keys)
        sorter = KeySorter(max_num_keys=old_count, device=self.default_device)
        active_old = wp.array([old_count], dtype=wp.int32, device=self.default_device)
        sorter.sort(active_old, wp.array(old_keys, device=self.default_device))
        counts = wp.zeros(old_count, dtype=wp.int32, device=self.default_device)
        wp.launch(
            kernel=_count_current_contacts_by_cached_pair,
            dim=len(current_keys),
            inputs=[
                sorter.sorted_keys,
                active_old,
                wp.array(current_keys, device=self.default_device),
                wp.array([len(current_keys)], dtype=wp.int32, device=self.default_device),
                counts,
            ],
            device=self.default_device,
        )
        sorted_old = np.sort(old_keys)
        expected = np.zeros(old_count, dtype=np.int32)
        starts = np.flatnonzero(np.r_[True, sorted_old[1:] != sorted_old[:-1]])
        for start in starts:
            expected[start] = np.count_nonzero(current_keys == sorted_old[start])
        np.testing.assert_array_equal(counts.numpy(), expected)

    def test_combined_warmstart_preserves_tangent_force_across_manifold_sizes(self):
        """Preserve cached net tangent force when manifold contact counts change."""

        def run_case(old_count: int, current_count: int):
            capacity = max(old_count, current_count)
            key = wp.uint64(7)
            frame = wp.quat_identity()
            cached_tangent = 4.0 / old_count

            cache = SimpleNamespace(
                model_max_contacts_host=capacity,
                model_active_contacts=wp.array([old_count], dtype=wp.int32, device=self.default_device),
                key=wp.array([key] * capacity, dtype=wp.uint64, device=self.default_device),
                position_B=wp.zeros(capacity, dtype=wp.vec3f, device=self.default_device),
                frame=wp.array([frame] * capacity, dtype=wp.quatf, device=self.default_device),
                reaction=wp.array(
                    [wp.vec3f(cached_tangent, 0.0, 10.0)] * capacity,
                    dtype=wp.vec3f,
                    device=self.default_device,
                ),
                velocity=wp.zeros(capacity, dtype=wp.vec3f, device=self.default_device),
            )
            contacts = SimpleNamespace(
                model_max_contacts_host=capacity,
                model_active_contacts=wp.array([current_count], dtype=wp.int32, device=self.default_device),
                key=wp.array([key] * capacity, dtype=wp.uint64, device=self.default_device),
                wid=wp.zeros(capacity, dtype=wp.int32, device=self.default_device),
                bid_AB=wp.array([wp.vec2i(-1, 0)] * capacity, dtype=wp.vec2i, device=self.default_device),
                position_A=wp.zeros(capacity, dtype=wp.vec3f, device=self.default_device),
                position_B=wp.zeros(capacity, dtype=wp.vec3f, device=self.default_device),
                frame=wp.array([frame] * capacity, dtype=wp.quatf, device=self.default_device),
                material=wp.array([wp.vec2f(10.0, 0.0)] * capacity, dtype=wp.vec2f, device=self.default_device),
                reaction=wp.zeros(capacity, dtype=wp.vec3f, device=self.default_device),
                velocity=wp.zeros(capacity, dtype=wp.vec3f, device=self.default_device),
            )
            model = SimpleNamespace(
                device=self.default_device,
                time=SimpleNamespace(dt=wp.ones(1, dtype=wp.float32, device=self.default_device)),
            )
            data = SimpleNamespace(
                bodies=SimpleNamespace(
                    q_i=wp.array([wp.transform_identity()], dtype=wp.transformf, device=self.default_device),
                    u_i=wp.zeros(1, dtype=wp.spatial_vectorf, device=self.default_device),
                )
            )
            sorter = KeySorter(max_num_keys=capacity, device=self.default_device)
            tangent_force_sums = wp.zeros(capacity, dtype=wp.vec3f, device=self.default_device)
            cached_pair_counts = wp.zeros(capacity, dtype=wp.int32, device=self.default_device)
            current_pair_counts = wp.zeros(capacity, dtype=wp.int32, device=self.default_device)

            warmstart_contacts_by_matched_geom_pair_key_and_position_with_net_force_backup(
                model=model,
                data=data,
                sorter=sorter,
                cache=cache,
                contacts=contacts,
                balance_tangential=True,
                tangent_force_sums=tangent_force_sums,
                pair_contact_counts=cached_pair_counts,
                current_pair_contact_counts=current_pair_counts,
            )

            reactions = contacts.reaction.numpy()[:current_count]
            np.testing.assert_allclose(reactions[:, 0], 4.0 / current_count, rtol=1.0e-6)
            np.testing.assert_allclose(reactions[:, 2], 10.0, rtol=1.0e-6)
            self.assertAlmostEqual(float(reactions[:, 0].sum()), 4.0, places=6)
            self.assertEqual(int(cached_pair_counts.numpy()[0]), old_count)
            self.assertEqual(int(current_pair_counts.numpy()[0]), current_count)

        run_case(old_count=4, current_count=2)
        run_case(old_count=2, current_count=4)

    def test_single_default_allocation(self):
        contacts = ContactsKamino(capacity=0, device=self.default_device, remappable=True)
        self.assertEqual(contacts.model_max_contacts_host, contacts.default_max_world_contacts)
        self.assertEqual(contacts.world_max_contacts_host[0], contacts.default_max_world_contacts)
        self.assertEqual(len(contacts.model_max_contacts), 1)
        self.assertEqual(len(contacts.model_active_contacts), 1)
        self.assertEqual(len(contacts.world_max_contacts), 1)
        self.assertEqual(len(contacts.world_active_contacts), 1)
        self.assertEqual(contacts.model_max_contacts.numpy()[0], contacts.default_max_world_contacts)
        self.assertEqual(contacts.model_active_contacts.numpy()[0], 0)
        self.assertEqual(contacts.world_max_contacts.numpy()[0], contacts.default_max_world_contacts)
        self.assertEqual(contacts.world_active_contacts.numpy()[0], 0)
        self.assertEqual(len(contacts.wid), contacts.default_max_world_contacts)
        self.assertEqual(len(contacts.cid), contacts.default_max_world_contacts)
        self.assertEqual(len(contacts.gid_AB), contacts.default_max_world_contacts)
        self.assertEqual(len(contacts.bid_AB), contacts.default_max_world_contacts)
        self.assertEqual(len(contacts.position_A), contacts.default_max_world_contacts)
        self.assertEqual(len(contacts.position_B), contacts.default_max_world_contacts)
        self.assertEqual(len(contacts.gapfunc), contacts.default_max_world_contacts)
        self.assertEqual(len(contacts.frame), contacts.default_max_world_contacts)
        self.assertEqual(len(contacts.material), contacts.default_max_world_contacts)
        self.assertEqual(len(contacts.margins), contacts.default_max_world_contacts)
        self.assertEqual(len(contacts.key), contacts.default_max_world_contacts)
        self.assertEqual(len(contacts.reaction), contacts.default_max_world_contacts)
        self.assertEqual(len(contacts.velocity), contacts.default_max_world_contacts)
        self.assertEqual(len(contacts.mode), contacts.default_max_world_contacts)
        self.assertEqual(len(contacts.remap), contacts.default_max_world_contacts)

    def test_multiple_default_allocations(self):
        num_worlds = 10
        capacities = [0] * num_worlds
        contacts = ContactsKamino(capacity=capacities, device=self.default_device, remappable=True)

        model_max_contacts = contacts.model_max_contacts.numpy()
        model_active_contacts = contacts.model_active_contacts.numpy()
        self.assertEqual(len(contacts.model_max_contacts), 1)
        self.assertEqual(len(contacts.model_active_contacts), 1)
        self.assertEqual(model_max_contacts[0], num_worlds * contacts.default_max_world_contacts)
        self.assertEqual(model_active_contacts[0], 0)

        world_max_contacts = contacts.world_max_contacts.numpy()
        world_active_contacts = contacts.world_active_contacts.numpy()
        self.assertEqual(len(contacts.world_max_contacts), num_worlds)
        self.assertEqual(len(contacts.world_active_contacts), num_worlds)
        for i in range(num_worlds):
            self.assertEqual(world_max_contacts[i], contacts.default_max_world_contacts)
            self.assertEqual(world_active_contacts[i], 0)
        self.assertEqual(len(contacts.wid), num_worlds * contacts.default_max_world_contacts)
        self.assertEqual(len(contacts.cid), num_worlds * contacts.default_max_world_contacts)
        self.assertEqual(len(contacts.gid_AB), num_worlds * contacts.default_max_world_contacts)
        self.assertEqual(len(contacts.bid_AB), num_worlds * contacts.default_max_world_contacts)
        self.assertEqual(len(contacts.position_A), num_worlds * contacts.default_max_world_contacts)
        self.assertEqual(len(contacts.position_B), num_worlds * contacts.default_max_world_contacts)
        self.assertEqual(len(contacts.gapfunc), num_worlds * contacts.default_max_world_contacts)
        self.assertEqual(len(contacts.frame), num_worlds * contacts.default_max_world_contacts)
        self.assertEqual(len(contacts.material), num_worlds * contacts.default_max_world_contacts)
        self.assertEqual(len(contacts.margins), num_worlds * contacts.default_max_world_contacts)
        self.assertEqual(len(contacts.key), num_worlds * contacts.default_max_world_contacts)
        self.assertEqual(len(contacts.reaction), num_worlds * contacts.default_max_world_contacts)
        self.assertEqual(len(contacts.velocity), num_worlds * contacts.default_max_world_contacts)
        self.assertEqual(len(contacts.mode), num_worlds * contacts.default_max_world_contacts)
        self.assertEqual(len(contacts.remap), num_worlds * contacts.default_max_world_contacts)

    def test_multiple_custom_allocations(self):
        capacities = [10, 20, 30, 40, 50, 60]
        contacts = ContactsKamino(capacity=capacities, device=self.default_device, remappable=True)

        num_worlds = len(capacities)
        model_max_contacts = contacts.model_max_contacts.numpy()
        model_active_contacts = contacts.model_active_contacts.numpy()
        self.assertEqual(len(contacts.model_max_contacts), 1)
        self.assertEqual(len(contacts.model_active_contacts), 1)
        self.assertEqual(model_max_contacts[0], sum(capacities))
        self.assertEqual(model_active_contacts[0], 0)

        world_max_contacts = contacts.world_max_contacts.numpy()
        world_active_contacts = contacts.world_active_contacts.numpy()
        self.assertEqual(len(contacts.world_max_contacts), num_worlds)
        self.assertEqual(len(contacts.world_active_contacts), num_worlds)
        for i in range(num_worlds):
            self.assertEqual(world_max_contacts[i], capacities[i])
            self.assertEqual(world_active_contacts[i], 0)

        maxnc = sum(capacities)
        self.assertEqual(len(contacts.wid), maxnc)
        self.assertEqual(len(contacts.cid), maxnc)
        self.assertEqual(len(contacts.gid_AB), maxnc)
        self.assertEqual(len(contacts.bid_AB), maxnc)
        self.assertEqual(len(contacts.position_A), maxnc)
        self.assertEqual(len(contacts.position_B), maxnc)
        self.assertEqual(len(contacts.gapfunc), maxnc)
        self.assertEqual(len(contacts.frame), maxnc)
        self.assertEqual(len(contacts.material), maxnc)
        self.assertEqual(len(contacts.margins), maxnc)
        self.assertEqual(len(contacts.key), maxnc)
        self.assertEqual(len(contacts.reaction), maxnc)
        self.assertEqual(len(contacts.velocity), maxnc)
        self.assertEqual(len(contacts.mode), maxnc)
        self.assertEqual(len(contacts.remap), maxnc)


class TestGeometryContactConversions(NewtonTestCase):
    """Tests for Newton <-> Kamino contact conversion functions.

    Three reference scenes are used here:

    - ``build_nunchaku_scene`` (with ground) -- every contact pairs a dynamic
      body with the static ground plane. Newton's collision detector re-orders
      the ``add_ground_plane`` shape so it appears as ``shape0`` and the
      dynamic body as ``shape1``, so the N->K kernel takes the *no-swap*
      branch with Kamino A = Newton shape0 = ground (``bid_A == -1``).
    - ``build_two_box_stack_scene`` -- two free-body boxes stacked on top of
      each other with no ground plane. Newton's ordering produces ``shape0``
      = bottom box, ``shape1`` = top box, so the N->K kernel takes the
      *no-swap* branch but with both ``bid_A`` and ``bid_B`` dynamic.
    - ``build_dynamic_static_sphere_scene`` -- a dynamic sphere (added first)
      resting against a world-static sphere (added second). Newton preserves
      this insertion order, so ``shape0 = dynamic`` and ``shape1 = static``
      (``bid_1 < 0``) and the N->K kernel takes the *swap* branch.

    Together these scenes cover the three contact configurations:
    static-vs-dynamic with the static body as Newton ``shape0`` (no-swap),
    dynamic-vs-dynamic (no-swap), and static-vs-dynamic with the static
    body as Newton ``shape1`` (swap).
    """

    def setUp(self):
        if not test_context.setup_done:
            setup_tests(clear_cache=False)
        self.default_device = wp.get_device(test_context.device)
        self.verbose = test_context.verbose

        setup_test_output(self, verbose=self.verbose)

    ###
    # Helpers
    ###

    def _setup_newton_scene(
        self,
        builder_fn: Callable[[], ModelBuilder] = build_nunchaku_scene,
    ) -> tuple[Model, State, Contacts]:
        """Finalize a scene and return ``(model, state, contacts)``.

        Args:
            builder_fn: Scene builder function returning a populated
                :class:`ModelBuilder`.

        Returns:
            Tuple ``(newton_model, newton_state, newton_contacts)``.
        """
        builder = builder_fn()
        model = builder.finalize(self.default_device)

        state = model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state)
        collision_pipeline = newton.CollisionPipeline(
            model,
            rigid_contact_max=_NEWTON_CONTACT_CAPACITY,
        )
        contacts = collision_pipeline.contacts()
        collision_pipeline.collide(state, contacts)
        return model, state, contacts

    @staticmethod
    def _alloc_contact_f(contacts: Contacts) -> wp.array:
        """Allocate zeroed Newton contact wrenches indexed like ``contacts``."""
        return wp.zeros(
            contacts.rigid_contact_max + contacts.soft_contact_max,
            dtype=wp.spatial_vector,
            device=contacts.device,
        )

    @staticmethod
    def _seed_constant_linear_force(contacts: Contacts, f_world: np.ndarray) -> wp.array:
        """Return contact wrenches whose active slots hold the linear force ``f_world``.

        Models a "pure force at the contact point" (zero torque) as the input
        to N->K. Note that Newton's wrench is stored at the CoM of body0, so a
        non-zero ``f_world`` with zero torque does not generally round-trip
        back to zero torque through the existing-contacts K->N path -- the
        reconstructed torque is ``(r_pt_on_body0 - r_com_body0) x f_world``.
        """
        nc = int(contacts.rigid_contact_count.numpy()[0])
        contact_f = TestGeometryContactConversions._alloc_contact_f(contacts)
        force_np = contact_f.numpy()
        force_np[:nc, :3] = f_world.astype(force_np.dtype, copy=False)
        contact_f.assign(force_np)
        return contact_f

    @staticmethod
    def _compute_expected_existing_torque(
        model,
        state,
        contacts: Contacts,
        f_world: np.ndarray,
    ) -> np.ndarray:
        """Compute the expected torque produced by the existing-contacts K->N path.

        For each contact ``cid``, the kernel reconstructs the wrench as
        ``tau = (r_pt_on_body0 - r_com_body0) x f_world`` (world coordinates),
        where ``r_pt_on_body0`` is the surface point of shape0.
        Contacts whose ``body0`` is static produce zero torque.
        """
        nc = int(contacts.rigid_contact_count.numpy()[0])
        body_q = state.body_q.numpy()
        body_com = model.body_com.numpy()
        shape_body = model.shape_body.numpy()
        shape_margin = model.shape_margin.numpy()
        shape0 = contacts.rigid_contact_shape0.numpy()[:nc]
        point0 = contacts.rigid_contact_point0.numpy()[:nc]
        offset0 = contacts.rigid_contact_offset0.numpy()[:nc]
        margin0 = contacts.rigid_contact_margin0.numpy()[:nc]
        out = np.zeros((nc, 3), dtype=np.float64)
        for i in range(nc):
            b0 = int(shape_body[int(shape0[i])])
            if b0 < 0:
                continue
            offset_scale = (margin0[i] - shape_margin[int(shape0[i])]) / margin0[i] if margin0[i] != 0.0 else 0.0
            r_pt = _transform_point(body_q[b0], point0[i] + offset0[i] * offset_scale)
            r_com = _transform_point(body_q[b0], body_com[b0])
            out[i] = np.cross(r_pt - r_com, f_world)
        return out

    ###
    # N->K
    ###

    def test_01_newton_to_kamino(self):
        """N->K populates geometry + (with ``convert_forces=True``) reaction.

        Verifies for the nunchaku-ground scene:
          - Active count > 0; ``bid_AB[:, 1] >= 0`` for every active contact
            (Kamino's A/B convention).
          - ``bid_AB[:, 0] == -1`` because Newton orders the static ground as
            shape0 and the kernel takes the no-swap branch (Kamino A = Newton
            shape0 = ground).
          - Gap-function normal is a unit vector pointing roughly +Z and
            signed distance <= 0.
          - Material properties are non-negative.
          - With a seeded constant ``f_world`` and ``convert_forces=True``,
            every reaction equals ``-R(normal)^T @ f_world``. Newton stores
            ``force[cid] = wrench on body0 (=ground) by body1 (=dynamic)``,
            and Kamino's ``reaction`` is the force on B (=dynamic) by A
            (=ground), so the linear parts are negatives of each other in
            world coordinates and a frame rotation introduces the inverse
            rotation.
        """
        f_world = np.array([0.5, -0.7, 0.3], dtype=np.float64)
        model, state, newton_contacts = self._setup_newton_scene()
        nc = int(newton_contacts.rigid_contact_count.numpy()[0])
        self.assertGreater(nc, 0, "Newton collision detection must produce contacts")
        contact_f = self._seed_constant_linear_force(newton_contacts, f_world)

        kamino_out = ContactsKamino(capacity=newton_contacts.rigid_contact_max, device=self.default_device)
        convert_contacts_newton_to_kamino(
            model, state, newton_contacts, kamino_out, convert_forces=True, contact_f=contact_f
        )

        nc_kamino = int(kamino_out.model_active_contacts.numpy()[0])
        self.assertGreater(nc_kamino, 0, "Conversion must produce Kamino contacts")

        # A/B convention: bid_B must always be >= 0.
        bid_AB = kamino_out.bid_AB.numpy()[:nc_kamino]
        for i in range(nc_kamino):
            self.assertGreaterEqual(int(bid_AB[i, 1]), 0, f"Contact {i}: bid_B must be >= 0")

        # Newton orders the static ground first (shape0), so the N->K kernel
        # takes the no-swap branch and Kamino A is the static ground.
        np.testing.assert_array_equal(
            bid_AB[:, 0],
            np.full(nc_kamino, -1, dtype=bid_AB.dtype),
            err_msg="Nunchaku-ground scene must keep the ground as Kamino A (no-swap branch)",
        )

        gapfunc = kamino_out.gapfunc.numpy()[:nc_kamino]
        for i in range(nc_kamino):
            n = gapfunc[i, :3]
            self.assertTrue(np.isclose(np.linalg.norm(n), 1.0, atol=1e-5), f"Contact {i}: normal not unit")
            self.assertLessEqual(gapfunc[i, 3], 0.0, f"Contact {i}: distance must be <= 0")
            self.assertGreater(n[2], 0.5, f"Contact {i}: ground normal expected near +Z")

        material = kamino_out.material.numpy()[:nc_kamino]
        self.assertTrue(np.all(material >= 0.0), "Material values must be non-negative")

        # Wrench: no-swap branch stores ``reaction = -R(normal)^T @ f_world``.
        reactions = kamino_out.reaction.numpy()[:nc_kamino]
        for i in range(nc_kamino):
            r_wc = _make_contact_frame_znorm_np(gapfunc[i, :3].astype(np.float64))
            np.testing.assert_allclose(
                reactions[i].astype(np.float64),
                -(r_wc.T @ f_world),
                atol=1e-5,
                err_msg=f"Contact {i}: reaction does not match -R(normal)^T @ f_world",
            )
        logger.debug("N->K: %d contacts converted, max |reaction| = %g", nc_kamino, float(np.max(np.abs(reactions))))

    ###
    # K->N (active path)
    ###

    def test_02_kamino_to_newton_active(self):
        """K->N active path repopulates geometry and (with forces) writes f_world on body0.

        For the nunchaku-ground scene the active path writes Newton's
        ``shape0`` = Kamino A = ground (static) and ``shape1`` = Kamino B =
        dynamic body. body0 is the ground (``shape_body == -1``), so the
        active kernel writes a zero-torque wrench whose linear part is
        ``-quat_rotate(frame, reaction)``.
        """
        model, state, newton_contacts_orig = self._setup_newton_scene()
        nc = int(newton_contacts_orig.rigid_contact_count.numpy()[0])
        self.assertGreater(nc, 0)

        kamino = ContactsKamino(capacity=newton_contacts_orig.rigid_contact_max, device=self.default_device)
        convert_contacts_newton_to_kamino(model, state, newton_contacts_orig, kamino)

        nc_kamino = int(kamino.model_active_contacts.numpy()[0])
        self.assertGreater(nc_kamino, 0)

        # Stuff a known local-frame reaction so we can verify K->N's rotation
        # independently of the inverse-rotation performed in N->K.
        reaction_local = np.tile(
            np.array([0.11, -0.22, 0.33], dtype=np.float32),
            (kamino.model_max_contacts_host, 1),
        )
        kamino.reaction.assign(reaction_local)

        newton_out = Contacts(
            rigid_contact_max=kamino.model_max_contacts_host,
            soft_contact_max=0,
            device=self.default_device,
        )

        newton_out_f = self._alloc_contact_f(newton_out)
        convert_contacts_kamino_to_newton(
            model,
            state,
            kamino,
            newton_out,
            clear_output=True,
            convert_forces=True,
            contact_f=newton_out_f,
        )

        nc_out = int(newton_out.rigid_contact_count.numpy()[0])
        self.assertEqual(nc_out, nc_kamino)

        # In nunchaku-ground every Kamino A is the ground, so Newton's shape0
        # must correspond to a shape with no body (shape_body == -1).
        shape_body = model.shape_body.numpy()
        shape0 = newton_out.rigid_contact_shape0.numpy()[:nc_out]
        for i in range(nc_out):
            self.assertEqual(
                int(shape_body[int(shape0[i])]),
                -1,
                f"Contact {i}: active path must write Newton shape0 = Kamino A (ground)",
            )

        # Verify body-local point0 transforms back to Kamino position_A.
        body_q = state.body_q.numpy()
        point0 = newton_out.rigid_contact_point0.numpy()[:nc_out]
        point1 = newton_out.rigid_contact_point1.numpy()[:nc_out]
        shape1 = newton_out.rigid_contact_shape1.numpy()[:nc_out]
        pos_A = kamino.position_A.numpy()[:nc_kamino]
        pos_B = kamino.position_B.numpy()[:nc_kamino]
        for i in range(nc_out):
            np.testing.assert_allclose(point0[i], pos_A[i], atol=1e-5)
            b1 = int(shape_body[int(shape1[i])])
            p1w = _transform_point(body_q[b1], point1[i]) if b1 >= 0 else point1[i]
            np.testing.assert_allclose(p1w, pos_B[i], atol=1e-4)

        # Wrench: linear part on body0 is ``-R(frame) @ reaction``, torque is
        # zero (body0 is the static ground -> no moment arm in the kernel).
        gapfunc = kamino.gapfunc.numpy()[:nc_kamino]
        force_out = newton_out_f.numpy()[:nc_out]
        for i in range(nc_out):
            r_wc = _make_contact_frame_znorm_np(gapfunc[i, :3].astype(np.float64))
            expected_linear = -(r_wc @ reaction_local[i].astype(np.float64))
            np.testing.assert_allclose(
                force_out[i, :3].astype(np.float64),
                expected_linear,
                atol=1e-5,
                err_msg=f"Contact {i}: linear force mismatch",
            )
            np.testing.assert_allclose(
                force_out[i, 3:].astype(np.float64),
                np.zeros(3),
                atol=1e-6,
                err_msg=f"Contact {i}: torque must be zero when body0 is static",
            )

    def test_02b_kamino_to_newton_active_resets_offsets(self):
        """K->N active path zeroes the offsets of reused Newton contacts, since its points are surface points."""
        model, state, newton_contacts = self._setup_newton_scene()
        nc = int(newton_contacts.rigid_contact_count.numpy()[0])
        offsets = np.concatenate(
            (newton_contacts.rigid_contact_offset0.numpy()[:nc], newton_contacts.rigid_contact_offset1.numpy()[:nc])
        )
        self.assertGreater(np.max(np.abs(offsets)), 0.0)

        kamino = ContactsKamino(capacity=newton_contacts.rigid_contact_max, device=self.default_device)
        convert_contacts_newton_to_kamino(model, state, newton_contacts, kamino)
        convert_contacts_kamino_to_newton(model, state, kamino, newton_contacts, clear_output=True)

        nc_out = int(newton_contacts.rigid_contact_count.numpy()[0])
        self.assertGreater(nc_out, 0)
        np.testing.assert_array_equal(newton_contacts.rigid_contact_offset0.numpy()[:nc_out], 0.0)
        np.testing.assert_array_equal(newton_contacts.rigid_contact_offset1.numpy()[:nc_out], 0.0)

    ###
    # K->N (existing path)
    ###

    def test_03_kamino_to_newton_existing(self):
        """K->N existing path writes Newton's wrench back at the original cid.

        Verifies that the existing-contacts path:
          - Preserves Newton's original ``rigid_contact_shape0/shape1`` and
            count (no clear).
          - Correctly identifies the static-swap and applies the sign such
            that ``force[cid_orig].linear`` recovers the input ``f_world``.
          - Reconstructs the torque as ``(r_pt - r_com) x f_world`` against
            Newton's preserved ``body0`` / ``point0``.
        """
        f_world = np.array([0.2, 0.4, -0.6], dtype=np.float64)
        model, state, newton_contacts = self._setup_newton_scene()
        nc = int(newton_contacts.rigid_contact_count.numpy()[0])
        self.assertGreater(nc, 0)
        contact_f = self._seed_constant_linear_force(newton_contacts, f_world)

        # Snapshot the original geometry so we can verify it's preserved.
        shape0_orig = newton_contacts.rigid_contact_shape0.numpy()[:nc].copy()
        shape1_orig = newton_contacts.rigid_contact_shape1.numpy()[:nc].copy()
        expected_torque = self._compute_expected_existing_torque(model, state, newton_contacts, f_world)

        # N->K with remappable=True so the K->N existing path has remap data.
        kamino = ContactsKamino(
            capacity=newton_contacts.rigid_contact_max,
            device=self.default_device,
            remappable=True,
        )
        convert_contacts_newton_to_kamino(
            model, state, newton_contacts, kamino, convert_forces=True, contact_f=contact_f
        )
        nc_kamino = int(kamino.model_active_contacts.numpy()[0])
        self.assertGreater(nc_kamino, 0)

        # Wipe the Newton-side ``force`` to make sure K->N actually rewrites it.
        contact_f.zero_()

        # K->N existing path: only writes ``force``, keeps geometry intact.
        convert_contacts_kamino_to_newton(
            model,
            state,
            kamino,
            newton_contacts,
            clear_output=False,
            convert_forces=True,
            contact_f=contact_f,
        )

        self.assertEqual(int(newton_contacts.rigid_contact_count.numpy()[0]), nc, "Count must be unchanged")
        np.testing.assert_array_equal(
            newton_contacts.rigid_contact_shape0.numpy()[:nc],
            shape0_orig,
            err_msg="shape0 must be preserved by the existing-contacts path",
        )
        np.testing.assert_array_equal(
            newton_contacts.rigid_contact_shape1.numpy()[:nc],
            shape1_orig,
            err_msg="shape1 must be preserved by the existing-contacts path",
        )

        # Only the contacts that were mapped through Kamino should have non-zero
        # forces. Build the set of written cids from the remap.
        remap = kamino.remap.numpy()[:nc_kamino]
        cids_out = remap[remap >= 0]
        self.assertGreater(len(cids_out), 0, "remap must produce at least one valid target index")

        force = contact_f.numpy()
        for cid_out in cids_out:
            np.testing.assert_allclose(
                force[cid_out, :3].astype(np.float64),
                f_world,
                atol=1e-5,
                err_msg=f"Contact cid={cid_out}: linear force must equal input f_world",
            )
            np.testing.assert_allclose(
                force[cid_out, 3:].astype(np.float64),
                expected_torque[cid_out],
                atol=1e-5,
                err_msg=f"Contact cid={cid_out}: torque must equal (r_pt - r_com) x f_world",
            )

    ###
    # Force round-trip across both K->N paths and both swap branches
    ###

    def _run_active_roundtrip(self, builder_fn, f_world: np.ndarray, expected_linear_sign: int = 1):
        """Helper: round-trip the linear force through the K->N active path.

        The active path writes ``f_linear = -R(frame) @ reaction`` on Newton's
        output ``body0``, which equals Kamino A. Whether this is also Newton's
        *original* body0 depends on whether N->K took the swap branch:

        - no-swap (``bid_1 >= 0``): Kamino A = Newton shape0, the output
          force is still "on body0_in", and the round-trip preserves
          ``+f_world`` (``expected_linear_sign = +1``).
        - swap (``bid_1 < 0``): Kamino A = Newton shape1, the output
          force is now "on body0_out = body1_in", which by Newton's third
          law is ``-f_world`` (``expected_linear_sign = -1``).
        """
        model, state, contacts = self._setup_newton_scene(builder_fn=builder_fn)
        nc = int(contacts.rigid_contact_count.numpy()[0])
        self.assertGreater(nc, 0)
        contact_f = self._seed_constant_linear_force(contacts, f_world)

        kamino = ContactsKamino(capacity=contacts.rigid_contact_max, device=self.default_device)
        convert_contacts_newton_to_kamino(model, state, contacts, kamino, convert_forces=True, contact_f=contact_f)
        nc_kamino = int(kamino.model_active_contacts.numpy()[0])
        self.assertGreater(nc_kamino, 0)

        newton_rt = Contacts(
            rigid_contact_max=kamino.model_max_contacts_host,
            soft_contact_max=0,
            device=self.default_device,
        )

        newton_rt_f = self._alloc_contact_f(newton_rt)
        convert_contacts_kamino_to_newton(
            model,
            state,
            kamino,
            newton_rt,
            clear_output=True,
            convert_forces=True,
            contact_f=newton_rt_f,
        )

        nc_rt = int(newton_rt.rigid_contact_count.numpy()[0])
        self.assertEqual(nc_rt, nc_kamino)

        force_rt = newton_rt_f.numpy()[:nc_rt]
        for i in range(nc_rt):
            np.testing.assert_allclose(
                force_rt[i, :3].astype(np.float64),
                expected_linear_sign * f_world,
                atol=1e-5,
                err_msg=f"Active-path round-trip: contact {i} linear force mismatch",
            )

    def _run_existing_roundtrip(self, builder_fn, f_world: np.ndarray):
        """Helper: round-trip the linear force through the K->N existing path."""
        model, state, contacts = self._setup_newton_scene(builder_fn=builder_fn)
        nc = int(contacts.rigid_contact_count.numpy()[0])
        self.assertGreater(nc, 0)
        contact_f = self._seed_constant_linear_force(contacts, f_world)
        expected_torque = self._compute_expected_existing_torque(model, state, contacts, f_world)

        kamino = ContactsKamino(
            capacity=contacts.rigid_contact_max,
            device=self.default_device,
            remappable=True,
        )
        convert_contacts_newton_to_kamino(model, state, contacts, kamino, convert_forces=True, contact_f=contact_f)
        nc_kamino = int(kamino.model_active_contacts.numpy()[0])
        self.assertGreater(nc_kamino, 0)

        contact_f.zero_()
        convert_contacts_kamino_to_newton(
            model,
            state,
            kamino,
            contacts,
            clear_output=False,
            convert_forces=True,
            contact_f=contact_f,
        )

        remap = kamino.remap.numpy()[:nc_kamino]
        force = contact_f.numpy()
        for cid_out in remap[remap >= 0]:
            np.testing.assert_allclose(
                force[cid_out, :3].astype(np.float64),
                f_world,
                atol=1e-5,
                err_msg=f"Existing-path round-trip: cid={cid_out} linear force mismatch",
            )
            np.testing.assert_allclose(
                force[cid_out, 3:].astype(np.float64),
                expected_torque[cid_out],
                atol=1e-5,
                err_msg=f"Existing-path round-trip: cid={cid_out} torque mismatch",
            )

    def test_04_roundtrip_force(self):
        """Round-trip forces through both K->N paths and both N->K branches.

        For each ``(scene, path)`` combination, seed Newton with a constant
        linear ``f_world`` and verify that the round-trip recovers the linear
        force on the correct Newton body0 and the torque expected from the
        reconstructed moment arm.

        Scenes used:

        - ``build_nunchaku_scene`` -- ground plane is re-ordered by Newton
          to ``shape0``, so N->K takes the no-swap branch.
        - ``build_two_box_stack_scene`` -- both bodies are dynamic and N->K
          again takes the no-swap branch.
        - ``build_dynamic_static_sphere_scene`` -- the static (world)
          sphere stays at ``shape1`` (Newton does not reorder non-ground
          static shapes), so N->K takes the swap branch (``bid_1 < 0``).

        Active path: writes the wrench on Newton's output body0, which is
        Kamino A. In the no-swap cases that equals Newton's original
        body0, so ``force_rt.linear = +f_world``. In the swap case the
        output body0 becomes the body originally identified by ``shape1``
        (Newton's third law gives ``force_rt.linear = -f_world``).

        Existing path: keeps Newton's original ``shape0``/``point0`` and
        detects the swap via the preserved ``shape0``, so it always
        recovers ``+f_world`` on the original body0.
        """
        f_world = np.array([0.25, -0.4, 0.65], dtype=np.float64)

        # Active path -- no-swap scenes preserve sign, swap scene flips it.
        self._run_active_roundtrip(build_nunchaku_scene, f_world, expected_linear_sign=+1)
        self._run_active_roundtrip(build_two_box_stack_scene, f_world, expected_linear_sign=+1)
        self._run_active_roundtrip(build_dynamic_static_sphere_scene, f_world, expected_linear_sign=-1)

        # Existing path -- always recovers +f_world on the original body0.
        self._run_existing_roundtrip(build_nunchaku_scene, f_world)
        self._run_existing_roundtrip(build_two_box_stack_scene, f_world)
        self._run_existing_roundtrip(build_dynamic_static_sphere_scene, f_world)

    ###
    # Multi-world
    ###

    def test_05_multi_world(self):
        """Multi-world N->K->N round-trip preserves geometry across heterogeneous worlds.

        Scene layout (ground plane added first, shared across all worlds):
          - World 0: nunchaku (2 boxes + 1 sphere)
          - World 1: nunchaku (2 boxes + 1 sphere)
          - World 2: single box
        Expected total: 22 contacts (9 + 9 + 4).

        Also runs a force-seeding sanity check to ensure the multi-world
        wrench round-trip preserves the linear force on the (swap-branch)
        ground contacts.
        """
        f_world = np.array([0.0, 0.0, 1.25], dtype=np.float64)

        nunchaku_blueprint = build_nunchaku_scene(ground=False)
        box_blueprint = build_two_box_stack_scene()  # two boxes, no ground

        scene = ModelBuilder()
        scene.add_ground_plane()
        scene.add_world(nunchaku_blueprint, xform=wp.transform(p=wp.vec3(0.0, 0.0, 0.0)))
        scene.add_world(nunchaku_blueprint, xform=wp.transform(p=wp.vec3(5.0, 0.0, 0.0)))
        # Single-box blueprint: just take a fresh nunchaku-less box scene with one body.
        single_box = ModelBuilder()
        b = single_box.add_link()
        no_gap = ModelBuilder.ShapeConfig(gap=0.0)
        single_box.add_shape_box(b, hx=0.25, hy=0.25, hz=0.25, cfg=no_gap)
        j = single_box.add_joint_free(
            parent=-1,
            child=b,
            parent_xform=wp.transform(p=wp.vec3(0.0, 0.0, 0.25), q=wp.quat_identity()),
            child_xform=wp.transform_identity(),
        )
        single_box.add_articulation([j])
        scene.add_world(single_box, xform=wp.transform(p=wp.vec3(10.0, 0.0, 0.0)))
        # Suppress the unused-name warning from the box stack helper; we keep
        # the call above just to maintain symmetry with builder_fn use elsewhere.
        del box_blueprint

        model = scene.finalize(self.default_device)
        self.assertEqual(model.world_count, 3)

        state = model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state)
        capacity_per_world = [9 + 10, 9 + 10, 4 + 10]
        collision_pipeline = newton.CollisionPipeline(model, rigid_contact_max=sum(capacity_per_world))
        contacts = collision_pipeline.contacts()
        collision_pipeline.collide(state, contacts)
        nc_orig = int(contacts.rigid_contact_count.numpy()[0])
        self.assertEqual(nc_orig, 9 + 9 + 4, f"Expected 22 contacts (9+9+4), got {nc_orig}")

        contact_f = self._seed_constant_linear_force(contacts, f_world)

        kamino_out = ContactsKamino(capacity=capacity_per_world, device=self.default_device)
        convert_contacts_newton_to_kamino(model, state, contacts, kamino_out, convert_forces=True, contact_f=contact_f)
        nc_kamino = int(kamino_out.model_active_contacts.numpy()[0])
        self.assertGreater(nc_kamino, 0)

        newton_rt = Contacts(
            rigid_contact_max=kamino_out.model_max_contacts_host,
            soft_contact_max=0,
            device=self.default_device,
        )

        newton_rt_f = self._alloc_contact_f(newton_rt)
        convert_contacts_kamino_to_newton(
            model,
            state,
            kamino_out,
            newton_rt,
            clear_output=True,
            convert_forces=True,
            contact_f=newton_rt_f,
        )
        nc_rt = int(newton_rt.rigid_contact_count.numpy()[0])
        self.assertEqual(nc_rt, nc_kamino)

        # Geometry: round-tripped body-local points map back to Kamino world.
        shape_body = model.shape_body.numpy()
        body_q = state.body_q.numpy()
        shape0 = newton_rt.rigid_contact_shape0.numpy()[:nc_rt]
        shape1 = newton_rt.rigid_contact_shape1.numpy()[:nc_rt]
        point0 = newton_rt.rigid_contact_point0.numpy()[:nc_rt]
        point1 = newton_rt.rigid_contact_point1.numpy()[:nc_rt]
        pos_A = kamino_out.position_A.numpy()[:nc_kamino]
        pos_B = kamino_out.position_B.numpy()[:nc_kamino]
        for i in range(nc_rt):
            b0 = int(shape_body[int(shape0[i])])
            b1 = int(shape_body[int(shape1[i])])
            p0w = _transform_point(body_q[b0], point0[i]) if b0 >= 0 else point0[i]
            p1w = _transform_point(body_q[b1], point1[i]) if b1 >= 0 else point1[i]
            np.testing.assert_allclose(p0w, pos_A[i], atol=1e-4)
            np.testing.assert_allclose(p1w, pos_B[i], atol=1e-4)

        # Force sanity: every contact in this scene is dynamic-vs-ground, and
        # Newton orders the ground as shape0, so the N->K kernel hits the
        # no-swap branch and the active K->N round-trip writes ``+f_world``
        # on the ground (body0 == -1, torque zero).
        force_rt = newton_rt_f.numpy()[:nc_rt]
        for i in range(nc_rt):
            self.assertEqual(int(shape_body[int(shape0[i])]), -1, f"Contact {i}: shape0 must map to ground")
            np.testing.assert_allclose(
                force_rt[i, :3].astype(np.float64),
                f_world,
                atol=1e-5,
                err_msg=f"Contact {i}: linear force mismatch",
            )

    ###
    # N->K margin handling
    ###

    def test_06_newton_to_kamino_surface_anchors_strip_shape_margin(self):
        """Newton->Kamino conversion anchors sphere contacts on geometry surfaces, excluding margins."""
        radius = 0.25
        # Sphere seated exactly on the ground: the surface contact is the world origin,
        # independent of the collision margin (an unstripped margin would shift it by ~margin in z).
        expected_anchor = np.array([0.0, 0.0, 0.0])
        anchors_by_margin = {}

        for margin in (0.0, 0.05):
            with self.subTest(margin=margin):
                sphere = ModelBuilder()
                body = sphere.add_link(xform=wp.transform(p=wp.vec3(0.0, 0.0, radius), q=wp.quat_identity()))
                sphere.add_shape_sphere(
                    body,
                    radius=radius,
                    cfg=ModelBuilder.ShapeConfig(margin=margin, gap=0.0),
                )
                joint = sphere.add_joint_free(
                    parent=-1,
                    child=body,
                    parent_xform=wp.transform_identity(),
                    child_xform=wp.transform_identity(),
                )
                sphere.add_articulation([joint])

                scene = ModelBuilder()
                scene.add_ground_plane(cfg=ModelBuilder.ShapeConfig(gap=0.0))
                scene.add_world(sphere)
                model = scene.finalize(self.default_device)

                state = model.state()
                newton.eval_fk(model, model.joint_q, model.joint_qd, state)
                collision_pipeline = newton.CollisionPipeline(model, rigid_contact_max=2)
                contacts = collision_pipeline.contacts()
                collision_pipeline.collide(state, contacts)
                contact_count = int(contacts.rigid_contact_count.numpy()[0])
                self.assertEqual(contact_count, 1)

                kamino_contacts = ContactsKamino(capacity=contacts.rigid_contact_max, device=self.default_device)
                convert_contacts_newton_to_kamino(model, state, contacts, kamino_contacts)
                kamino_count = int(kamino_contacts.model_active_contacts.numpy()[0])
                self.assertEqual(kamino_count, 1)

                # Ground is world-static (Kamino A, bid -1); the sphere body is B (bid >= 0).
                bid_ab = kamino_contacts.bid_AB.numpy()[0]
                self.assertEqual(int(bid_ab[0]), -1)
                self.assertGreaterEqual(int(bid_ab[1]), 0)

                # Normal points A->B (ground -> sphere) = +z.
                normal = kamino_contacts.gapfunc.numpy()[0, :3]
                np.testing.assert_allclose(normal, np.array([0.0, 0.0, 1.0]), atol=1e-6)

                # Both anchors sit on the physical surfaces at the contact point regardless of margin.
                position_a = kamino_contacts.position_A.numpy()[0]
                position_b = kamino_contacts.position_B.numpy()[0]
                np.testing.assert_allclose(position_a, expected_anchor, atol=1e-6)
                np.testing.assert_allclose(position_b, expected_anchor, atol=1e-6)
                anchors_by_margin[margin] = (position_a.copy(), position_b.copy())

        self.assertEqual(set(anchors_by_margin), {0.0, 0.05})
        np.testing.assert_allclose(anchors_by_margin[0.05][0], anchors_by_margin[0.0][0], atol=1e-6)
        np.testing.assert_allclose(anchors_by_margin[0.05][1], anchors_by_margin[0.0][1], atol=1e-6)

    ###
    # Optional contact wrench handling
    ###

    def test_07_force_optional(self):
        """Both conversion launchers tolerate missing contact wrenches.

        - N->K with ``convert_forces=False`` (the default) and no
          ``contact_f`` leaves Kamino's ``reaction`` at zero.
        - K->N active with ``convert_forces=False`` updates geometry only
          and does not require ``contact_f``.
        - K->N existing with ``convert_forces=False`` is a no-op.
        """
        model, state, contacts_no_force = self._setup_newton_scene()
        nc = int(contacts_no_force.rigid_contact_count.numpy()[0])
        self.assertGreater(nc, 0)

        # N->K without forces -> reactions remain zero.
        kamino = ContactsKamino(
            capacity=contacts_no_force.rigid_contact_max,
            device=self.default_device,
            remappable=True,
        )
        convert_contacts_newton_to_kamino(model, state, contacts_no_force, kamino)
        nc_kamino = int(kamino.model_active_contacts.numpy()[0])
        self.assertGreater(nc_kamino, 0)
        reactions = kamino.reaction.numpy()[:nc_kamino]
        np.testing.assert_array_equal(
            reactions,
            np.zeros_like(reactions),
            err_msg="Reactions must be zero when no contact wrenches are given",
        )

        # K->N active path: geometry updates, no force write.
        newton_out_no_force = Contacts(
            rigid_contact_max=kamino.model_max_contacts_host,
            soft_contact_max=0,
            device=self.default_device,
        )
        convert_contacts_kamino_to_newton(
            model,
            state,
            kamino,
            newton_out_no_force,
            clear_output=True,
            convert_forces=False,
        )
        self.assertEqual(int(newton_out_no_force.rigid_contact_count.numpy()[0]), nc_kamino)

        # K->N existing path with no force is a no-op (returns without launch).
        # We pre-populate Newton's contacts (geometry only) and check that
        # this call doesn't raise and doesn't allocate force.
        convert_contacts_kamino_to_newton(
            model,
            state,
            kamino,
            newton_out_no_force,
            clear_output=False,
            convert_forces=False,
        )

    ###
    # Edge cases
    ###

    def test_08_edge_cases(self):
        """Edge cases for the contact conversion pipeline.

        - No-collision scene: Newton produces zero contacts, N->K also
          produces zero Kamino contacts (kernel correctly handles empty
          input).
        - Capacity overflow: when Kamino's capacity is smaller than Newton's
          contact count, the active count saturates at the capacity (no
          out-of-bounds writes), and the atomic-add bookkeeping keeps the
          model count consistent with the capacity.
        - Missing ``remap`` array on the existing-contacts path raises a
          clear ``ValueError`` when ``convert_forces=True``.
        - Contacts that a coupling filter disabled with negative shape
          indices are skipped.
        """
        expect_contact_capacity_warning(self)
        # 1) No-collision scene -> 0 Kamino contacts.
        model_nc, state_nc, contacts_nc = self._setup_newton_scene(
            builder_fn=lambda: build_nunchaku_scene(ground=False),
        )
        nc_nc = int(contacts_nc.rigid_contact_count.numpy()[0])
        self.assertEqual(nc_nc, 0, "Nunchaku without ground must produce no Newton contacts")
        kamino_nc = ContactsKamino(capacity=contacts_nc.rigid_contact_max, device=self.default_device)
        with self.assertNoLogs(level="WARNING"):
            convert_contacts_newton_to_kamino(model_nc, state_nc, contacts_nc, kamino_nc)
        self.assertEqual(int(kamino_nc.model_active_contacts.numpy()[0]), 0)

        # 2) Capacity overflow.
        model, state, contacts = self._setup_newton_scene()
        nc = int(contacts.rigid_contact_count.numpy()[0])
        self.assertGreater(nc, 2, "Need a few contacts to test capacity overflow")
        small_capacity = max(1, nc // 3)
        self.assertLess(small_capacity, nc)
        kamino_small = ContactsKamino(capacity=small_capacity, device=self.default_device)
        with self.assertLogs(level="WARNING") as logs:
            convert_contacts_newton_to_kamino(model, state, contacts, kamino_small)
        self.assertTrue(
            any("active contacts may be truncated" in message for message in logs.output),
            "An undersized Kamino contact buffer must warn about possible truncation",
        )
        nc_small = int(kamino_small.model_active_contacts.numpy()[0])
        self.assertLessEqual(
            nc_small,
            small_capacity,
            f"Active count {nc_small} must not exceed Kamino capacity {small_capacity}",
        )
        self.assertEqual(int(kamino_small._data._contact_overflow_warning_emitted.numpy()[0]), 1)

        with self.assertLogs(level="WARNING"):
            convert_contacts_newton_to_kamino(model_nc, state_nc, contacts_nc, kamino_small)
        self.assertEqual(int(kamino_small._data._contact_overflow_warning_emitted.numpy()[0]), 0)

        with self.assertLogs(level="WARNING"):
            convert_contacts_newton_to_kamino(model, state, contacts, kamino_small)
        self.assertEqual(int(kamino_small._data._contact_overflow_warning_emitted.numpy()[0]), 1)
        # Geometry must be sound for whatever was kept.
        bid_AB = kamino_small.bid_AB.numpy()[:nc_small]
        for i in range(nc_small):
            self.assertGreaterEqual(int(bid_AB[i, 1]), 0)

        # 3) Missing remap on the existing-contacts path raises.
        kamino_no_remap = ContactsKamino(
            capacity=contacts.rigid_contact_max,
            device=self.default_device,
            remappable=False,
        )
        convert_contacts_newton_to_kamino(model, state, contacts, kamino_no_remap)
        contacts_with_force = Contacts(
            rigid_contact_max=nc + 16,
            soft_contact_max=0,
            device=self.default_device,
        )
        contacts_with_force_f = self._alloc_contact_f(contacts_with_force)
        with self.assertRaises(ValueError):
            convert_contacts_kamino_to_newton(
                model,
                state,
                kamino_no_remap,
                contacts_with_force,
                clear_output=False,
                convert_forces=True,
                contact_f=contacts_with_force_f,
            )

        # 4) Contacts disabled like SolverCoupledProxy's filter, with shape index -s - 2, are skipped.
        disabled = nc // 2
        shape0 = contacts.rigid_contact_shape0.numpy()
        shape0[:disabled] = -shape0[:disabled] - 2
        contacts.rigid_contact_shape0.assign(shape0)
        kamino_filtered = ContactsKamino(
            capacity=contacts.rigid_contact_max,
            device=self.default_device,
            remappable=True,
        )
        convert_contacts_newton_to_kamino(model, state, contacts, kamino_filtered)
        num_kept = int(kamino_filtered.model_active_contacts.numpy()[0])
        self.assertEqual(num_kept, nc - disabled)
        self.assertEqual(sorted(kamino_filtered.remap.numpy()[:num_kept].tolist()), list(range(disabled, nc)))

    def test_09_multi_world_per_world_capacity_not_starved(self):
        """Preserve capacity for later worlds when earlier worlds are saturated.

        The conversion must examine all Newton contact slots so a saturated
        world cannot prevent a later world from filling its own contact cap.

        Test the following regression:
        Scanning with the lower Kamino contact capacity would miss contacts.
        """
        expect_contact_capacity_warning(self)
        scene = ModelBuilder()
        scene.add_ground_plane()
        scene.add_world(build_nunchaku_scene(ground=False))

        single_box = ModelBuilder()
        body = single_box.add_link()
        no_gap = ModelBuilder.ShapeConfig(gap=0.0)
        single_box.add_shape_box(body, hx=0.25, hy=0.25, hz=0.25, cfg=no_gap)
        joint = single_box.add_joint_free(
            parent=-1,
            child=body,
            parent_xform=wp.transform(p=wp.vec3(0.0, 0.0, 0.25), q=wp.quat_identity()),
            child_xform=wp.transform_identity(),
        )
        single_box.add_articulation([joint])
        scene.add_world(single_box, xform=wp.transform(p=wp.vec3(10.0, 0.0, 0.0)))

        model = scene.finalize(self.default_device)
        self.assertEqual(model.world_count, 2)
        state = model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state)
        collision_pipeline = newton.CollisionPipeline(
            model,
            rigid_contact_max=_NEWTON_CONTACT_CAPACITY,
        )
        contacts = collision_pipeline.contacts()
        collision_pipeline.collide(state, contacts)

        input_count = int(contacts.rigid_contact_count.numpy()[0])
        self.assertGreater(input_count, 2)

        kamino = ContactsKamino(capacity=[1, 1], device=self.default_device)
        with self.assertLogs(level="WARNING") as logs:
            convert_contacts_newton_to_kamino(model, state, contacts, kamino)
        self.assertTrue(
            any("active contacts may be truncated" in message for message in logs.output),
            "An undersized per-world contact buffer must warn about possible truncation",
        )

        np.testing.assert_array_equal(kamino.world_active_contacts.numpy(), [1, 1])
        self.assertEqual(int(kamino.model_active_contacts.numpy()[0]), 2)
        bid_AB = kamino.bid_AB.numpy()[:2]
        self.assertTrue(np.all(bid_AB[:, 1] >= 0))

    def test_10_speculative_contacts_culled(self):
        """Speculative box-plane contacts of a box at rest are dropped by the unreachable cull.

        Both configurations use a non-zero gap so that the collision detector
        reports contacts while the box still hovers above the rest offset.
        """
        half_extent = 0.25

        for margin, gap, box_z in (
            (0.0, 0.1, half_extent + 0.05),
            (0.02, 0.1, half_extent + 0.08),
        ):
            with self.subTest(margin=margin, gap=gap):
                scene = build_box_on_plane_scene(box_z, margin=margin, gap=gap, half_extent=half_extent)
                model = scene.finalize(self.default_device)
                state = model.state()
                collision_pipeline = newton.CollisionPipeline(model, rigid_contact_max=_NEWTON_CONTACT_CAPACITY)
                contacts = collision_pipeline.contacts()
                collision_pipeline.collide(state, contacts)
                nc = int(contacts.rigid_contact_count.numpy()[0])
                self.assertGreater(nc, 0, "Detector must report the hovering box as a (speculative) contact")

                # Sanity: without culling every converted contact is speculative.
                kamino_off = ContactsKamino(capacity=contacts.rigid_contact_max, device=self.default_device)
                convert_contacts_newton_to_kamino(model, state, contacts, kamino_off)
                n_off = int(kamino_off.model_active_contacts.numpy()[0])
                self.assertEqual(n_off, nc, "Disabling culling must keep every detected contact")
                w = kamino_off.gapfunc.numpy()[:n_off, 3]
                self.assertTrue(np.all(w > 0.0), f"Expected speculative contacts (w > 0), got {w}")

                # The box cannot close its gap within the step, so all contacts are culled.
                kamino_on = ContactsKamino(capacity=contacts.rigid_contact_max, device=self.default_device)
                convert_contacts_newton_to_kamino(
                    model, state, contacts, kamino_on, cull_unreachable_contacts=True, dt=1.0e-3
                )
                self.assertEqual(
                    int(kamino_on.model_active_contacts.numpy()[0]),
                    0,
                    "Unreachable speculative contacts must be culled",
                )

    def test_11_genuine_contacts_kept(self):
        """Genuine box-plane contacts (gapfunc.w <= 0) survive culling.

        Covers the full ``(gap, margin)`` matrix with the box placed at or below
        the rest offset so no contact is speculative, and a box that rounding
        could leave just above it.
        """
        half_extent = 0.25

        for margin, gap, box_z in (
            (0.0, 0.0, half_extent - 0.01),
            (0.0, 0.1, half_extent - 0.01),
            (0.02, 0.0, half_extent + 0.02),
            (0.02, 0.1, half_extent + 0.02),
            (0.0, 0.1, half_extent + 5.0e-7),
        ):
            with self.subTest(margin=margin, gap=gap, box_z=box_z):
                scene = build_box_on_plane_scene(box_z, margin=margin, gap=gap, half_extent=half_extent)
                model = scene.finalize(self.default_device)
                state = model.state()
                collision_pipeline = newton.CollisionPipeline(model, rigid_contact_max=_NEWTON_CONTACT_CAPACITY)
                contacts = collision_pipeline.contacts()
                collision_pipeline.collide(state, contacts)
                nc = int(contacts.rigid_contact_count.numpy()[0])
                self.assertGreater(nc, 0, "Detector must report the penetrating box as a contact")

                kamino = ContactsKamino(capacity=contacts.rigid_contact_max, device=self.default_device)
                convert_contacts_newton_to_kamino(
                    model, state, contacts, kamino, cull_unreachable_contacts=True, dt=1.0e-3
                )
                n_kamino = int(kamino.model_active_contacts.numpy()[0])
                self.assertEqual(n_kamino, nc, "Genuine contacts must not be culled")
                w = kamino.gapfunc.numpy()[:n_kamino, 3]
                self.assertTrue(np.all(w <= 1e-6), f"Expected genuine contacts (w <= 0), got {w}")

    def test_12_culled_contacts_report_zero_force(self):
        """Culled contacts report zero force through the K->N existing path.

        Regression: the existing-contacts write-back only touches surviving
        (remapped) contacts, so culled slots must be zeroed rather than left
        holding stale prior-frame force data.
        """
        half_extent = 0.25

        # Box hovering within the detection gap -> every contact is speculative.
        scene = build_box_on_plane_scene(half_extent + 0.05, margin=0.0, gap=0.1, half_extent=half_extent)
        model = scene.finalize(self.default_device)
        state = model.state()
        collision_pipeline = newton.CollisionPipeline(model, rigid_contact_max=_NEWTON_CONTACT_CAPACITY)
        contacts = collision_pipeline.contacts()
        collision_pipeline.collide(state, contacts)
        nc = int(contacts.rigid_contact_count.numpy()[0])
        self.assertGreater(nc, 0)

        # Seed stale prior-frame force data on every active contact slot.
        contact_f = self._alloc_contact_f(contacts)
        force_np = contact_f.numpy()
        force_np[:nc] = 9.0
        contact_f.assign(force_np)

        # N->K culls every (speculative) contact.
        kamino = ContactsKamino(
            capacity=contacts.rigid_contact_max,
            device=self.default_device,
            remappable=True,
        )
        convert_contacts_newton_to_kamino(
            model,
            state,
            contacts,
            kamino,
            convert_forces=True,
            contact_f=contact_f,
            cull_unreachable_contacts=True,
            dt=1.0e-3,
        )
        self.assertEqual(int(kamino.model_active_contacts.numpy()[0]), 0, "All contacts should be culled")

        # K->N existing path must not leave stale force on the culled contacts.
        convert_contacts_kamino_to_newton(
            model, state, kamino, contacts, clear_output=False, convert_forces=True, contact_f=contact_f
        )

        force_after = contact_f.numpy()[:nc]
        np.testing.assert_array_equal(
            force_after,
            np.zeros_like(force_after),
            err_msg="Culled contacts must not retain stale force data",
        )

    def test_13_unreachable_speculative_contacts_culled(self):
        """Speculative contacts are kept only if their approach velocity can close the gap within the step."""
        half_extent, hover, dt = 0.25, 0.05, 1.0e-3

        # Each case sets the downward box velocity and whether its contacts are reachable,
        # i.e. whether `hover <= dt * (2 * approach_speed + 1 m/s)`
        for approach_speed, reachable in ((0.0, False), (20.0, False), (30.0, True)):
            with self.subTest(approach_speed=approach_speed):
                scene = build_box_on_plane_scene(half_extent + hover, margin=0.0, gap=0.1, half_extent=half_extent)
                model = scene.finalize(self.default_device)
                state = model.state()
                body_qd = state.body_qd.numpy()
                body_qd[:, 2] = -approach_speed
                state.body_qd.assign(body_qd)
                collision_pipeline = newton.CollisionPipeline(model, rigid_contact_max=_NEWTON_CONTACT_CAPACITY)
                contacts = collision_pipeline.contacts()
                collision_pipeline.collide(state, contacts)
                nc = int(contacts.rigid_contact_count.numpy()[0])
                self.assertGreater(nc, 0, "Detector must report the hovering box as a (speculative) contact")

                # Give the time step either uniformly or per world
                world_dt = wp.full(model.world_count, dt, dtype=wp.float32, device=self.default_device)
                for step in (dt, world_dt):
                    kamino = ContactsKamino(capacity=contacts.rigid_contact_max, device=self.default_device)
                    convert_contacts_newton_to_kamino(
                        model,
                        state,
                        contacts,
                        kamino,
                        cull_unreachable_contacts=True,
                        dt=step,
                    )
                    n_kamino = int(kamino.model_active_contacts.numpy()[0])
                    self.assertEqual(n_kamino, nc if reachable else 0)

    def test_13b_unreachable_contact_cull_preserves_impacts(self):
        """Culling unreachable contacts keeps the trajectory of a fast impact unchanged and free of penetration."""
        radius, speed, dt, num_steps = 0.1, 4.0, 0.01, 12

        def drop_sphere(gap: float, cull_unreachable_contacts: bool) -> tuple[np.ndarray, np.ndarray]:
            # Drop a sphere at a speed covering a third of its radius per step
            builder = newton.ModelBuilder()
            shape_cfg = newton.ModelBuilder.ShapeConfig(margin=0.0, gap=gap, mu=0.5, restitution=0.0)
            body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, radius + 0.15), wp.quat_identity()))
            builder.body_qd[body] = wp.spatial_vector(0.0, 0.0, -speed, 0.0, 0.0, 0.0)
            builder.add_shape_sphere(body, radius=radius, cfg=shape_cfg)
            builder.add_ground_plane(cfg=shape_cfg)
            model = builder.finalize(device=self.default_device)

            # Simulate the impact and record the height and vertical velocity of the sphere
            config = newton.solvers.SolverKamino.Config(dynamics_solver="padmm")
            config.dynamics.cull_unreachable_contacts = cull_unreachable_contacts
            solver = newton.solvers.SolverKamino(model, config=config)
            pipeline = newton.CollisionPipeline(model, rigid_contact_max=_NEWTON_CONTACT_CAPACITY)
            contacts = pipeline.contacts()
            state_0, state_1 = model.state(), model.state()
            heights, velocities = [], []
            for _ in range(num_steps):
                pipeline.collide(state_0, contacts)
                solver.step(state_0, state_1, model.control(), contacts, dt)
                state_0, state_1 = state_1, state_0
                heights.append(float(state_0.body_q.numpy()[0, 2]))
                velocities.append(float(state_0.body_qd.numpy()[0, 2]))
            return np.array(heights), np.array(velocities)

        # Detect contacts far beyond the per-step travel, so that unreachable ones exist before the impact
        heights_keep, velocities_keep = drop_sphere(gap=0.5, cull_unreachable_contacts=False)
        heights_cull, velocities_cull = drop_sphere(gap=0.5, cull_unreachable_contacts=True)
        self.assertGreater(np.min(heights_keep), radius - 1.0e-3, "Speculative contacts must prevent penetration")
        np.testing.assert_allclose(heights_cull, heights_keep, atol=1.0e-5)
        np.testing.assert_allclose(velocities_cull, velocities_keep, atol=1.0e-4)

        # Without speculative contacts, the sphere penetrates the ground on impact
        heights_touch, _ = drop_sphere(gap=0.0, cull_unreachable_contacts=True)
        self.assertLess(np.min(heights_touch), radius - 1.0e-2)

    def test_14_angular_friction_transport(self):
        """Transport angular friction through the unified and external paths, ignoring it in the primitive path."""
        with wp.ScopedDevice(self.default_device):
            builder = ModelBuilder()
            body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.49), wp.quat_identity()))
            builder.add_shape_sphere(
                body,
                radius=0.5,
                cfg=builder.ShapeConfig(mu=0.5, mu_torsional=0.02, mu_rolling=0.04),
            )
            builder.add_shape_sphere(
                -1,
                xform=wp.transform(wp.vec3(0.0, 0.0, -0.5), wp.quat_identity()),
                radius=0.5,
                cfg=builder.ShapeConfig(mu=0.5, mu_torsional=0.06, mu_rolling=0.08),
            )
            model = builder.finalize(device=self.default_device)
            kamino = ModelKamino.from_newton(model)
            contacts = ContactsKamino(model=kamino, device=self.default_device, remappable=True)
            detector = CollisionPipelineUnifiedKamino(kamino)
            primitive = CollisionPipelinePrimitive(kamino)
            state = model.state()
            data = kamino.data()
            external_pipeline = newton.CollisionPipeline(model, rigid_contact_max=contacts.model_max_contacts_host)
            external = external_pipeline.contacts()

            for torsion, rolling in (([0.02, 0.06], [0.04, 0.08]), ([0.1, 0.3], [0.2, 0.6])):
                model.shape_material_mu_torsional.assign(np.asarray(torsion, dtype=np.float32))
                model.shape_material_mu_rolling.assign(np.asarray(rolling, dtype=np.float32))
                expected = np.asarray([np.mean(torsion), np.mean(rolling)], dtype=np.float32)
                for route in ("unified", "primitive", "external"):
                    with self.subTest(route=route, expected=expected):
                        if route == "unified":
                            detector.collide(data, contacts)
                        elif route == "primitive":
                            primitive.collide(data, contacts)
                        else:
                            external_pipeline.collide(state, external)
                            convert_contacts_newton_to_kamino(model, state, external, contacts)
                        count = int(contacts.model_active_contacts.numpy()[0])
                        self.assertGreater(count, 0)
                        np.testing.assert_allclose(
                            contacts.angular_friction.numpy()[:count],
                            np.tile(0.0 * expected if route == "primitive" else expected, (count, 1)),
                            rtol=1.0e-6,
                        )

            # The external route mixes angular friction like sliding friction
            convert_contacts_newton_to_kamino(model, state, external, contacts, friction_mix_mode="max")
            count = int(contacts.model_active_contacts.numpy()[0])
            self.assertGreater(count, 0)
            np.testing.assert_allclose(contacts.angular_friction.numpy()[:count], np.tile([0.3, 0.6], (count, 1)))

            # Native geometries without angular material arrays get zero friction
            kamino.geoms.torsional_friction = None
            kamino.geoms.rolling_friction = None
            CollisionPipelineUnifiedKamino(kamino).collide(data, contacts)
            count = int(contacts.model_active_contacts.numpy()[0])
            self.assertGreater(count, 0)
            np.testing.assert_array_equal(contacts.angular_friction.numpy()[:count], 0.0)

    def test_15_contact_stiffness_transport(self):
        """Transport per-contact stiffness and damping from Newton contacts; Kamino's own pipelines leave contacts hard."""
        with wp.ScopedDevice(self.default_device):
            builder = ModelBuilder()
            body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.49), wp.quat_identity()))
            builder.add_shape_sphere(body, radius=0.5)
            builder.add_shape_sphere(-1, xform=wp.transform(wp.vec3(0.0, 0.0, -0.5), wp.quat_identity()), radius=0.5)
            model = builder.finalize(device=self.default_device)
            kamino = ModelKamino.from_newton(model)
            contacts = ContactsKamino(model=kamino, device=self.default_device, remappable=True)
            detector = CollisionPipelineUnifiedKamino(kamino)
            primitive = CollisionPipelinePrimitive(kamino)
            state = model.state()
            data = kamino.data()
            external_pipeline = newton.CollisionPipeline(model, rigid_contact_max=contacts.model_max_contacts_host)
            external = external_pipeline.contacts()

            # Alternate the routes so each one overwrites the stiffness of the previous one
            for route, expected in (("external", 1234.0), ("unified", 0.0), ("external", 0.0), ("primitive", 0.0)):
                with self.subTest(route=route, expected=expected):
                    if route == "unified":
                        detector.collide(data, contacts)
                    elif route == "primitive":
                        contacts.stiffness.fill_(1.0)
                        contacts.damping.fill_(1.0)
                        primitive.collide(data, contacts)
                    else:
                        external_pipeline.collide(state, external)
                        # Allocate the per-contact properties together, as hydroelastic contacts do
                        for name, value in (
                            ("rigid_contact_stiffness", expected),
                            ("rigid_contact_damping", 0.5 * expected),
                            ("rigid_contact_friction", 0.0),
                        ):
                            array = wp.full(external.rigid_contact_max, value, dtype=wp.float32)
                            setattr(external, name, array if expected > 0.0 else None)
                        convert_contacts_newton_to_kamino(model, state, external, contacts)
                    count = int(contacts.model_active_contacts.numpy()[0])
                    self.assertGreater(count, 0)
                    np.testing.assert_array_equal(contacts.stiffness.numpy()[:count], expected)
                    np.testing.assert_array_equal(contacts.damping.numpy()[:count], 0.5 * expected)

    def test_16_deterministic_slots(self):
        """Deterministic conversion orders slots by world and source index, independent of thread order."""
        box_pair = ModelBuilder()
        no_gap = ModelBuilder.ShapeConfig(gap=0.0)
        for k in range(2):
            body = box_pair.add_link(xform=wp.transform(p=wp.vec3(0.0, 0.0, 0.25 + 0.5 * k), q=wp.quat_identity()))
            box_pair.add_shape_box(body, hx=0.25, hy=0.25, hz=0.25, cfg=no_gap)
            box_pair.add_articulation([box_pair.add_joint_free(parent=-1, child=body)])
        num_worlds = 5
        scene = ModelBuilder()
        scene.add_ground_plane()
        for w in range(num_worlds):
            scene.add_world(box_pair, xform=wp.transform(p=wp.vec3(3.0 * w, 0.0, 0.0)))
        model = scene.finalize(self.default_device)
        state = model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state)
        pipeline = newton.CollisionPipeline(
            model, rigid_contact_max=16 * num_worlds, deterministic=wp.DeterministicMode.RUN_TO_RUN
        )
        contacts = pipeline.contacts()
        pipeline.collide(state, contacts)

        fields = ("wid", "cid", "gid_AB", "bid_AB", "position_A", "position_B", "gapfunc", "remap")

        def convert(capacity: int, deterministic: bool) -> dict[str, np.ndarray]:
            out = ContactsKamino(capacity=[capacity] * num_worlds, device=self.default_device, remappable=True)
            convert_contacts_newton_to_kamino(model, state, contacts, out, deterministic=deterministic)
            count = int(out.model_active_contacts.numpy()[0])
            data = {name: getattr(out, name).numpy()[:count].copy() for name in fields}
            data["world_active"] = out.world_active_contacts.numpy().copy()
            return data

        atomic = convert(16, deterministic=False)
        ordered = convert(16, deterministic=True)

        with self.subTest("same contacts as the atomic path"):
            np.testing.assert_array_equal(ordered["world_active"], atomic["world_active"])
            self.assertEqual(len(ordered["remap"]), int(contacts.rigid_contact_count.numpy()[0]))
            by_source_atomic, by_source_ordered = np.argsort(atomic["remap"]), np.argsort(ordered["remap"])
            for name in ("gid_AB", "bid_AB", "position_A", "position_B", "gapfunc", "remap"):
                np.testing.assert_array_equal(ordered[name][by_source_ordered], atomic[name][by_source_atomic], name)

        with self.subTest("slots grouped by world and ordered by source index"):
            self.assertTrue(np.all(np.diff(ordered["wid"]) >= 0))
            for w in range(num_worlds):
                rows = np.flatnonzero(ordered["wid"] == w)
                np.testing.assert_array_equal(ordered["cid"][rows], np.arange(len(rows)))
                self.assertTrue(np.all(np.diff(ordered["remap"][rows]) > 0))

        with self.subTest("repeated conversion is identical"):
            again = convert(16, deterministic=True)
            for name, values in ordered.items():
                np.testing.assert_array_equal(again[name], values, name)

        with self.subTest("a full world keeps its first contacts"):
            expect_contact_capacity_warning(self)
            with self.assertLogs(level="WARNING"):
                clipped = convert(3, deterministic=True)
            np.testing.assert_array_equal(clipped["world_active"], [3] * num_worlds)
            for w in range(num_worlds):
                np.testing.assert_array_equal(
                    clipped["remap"][clipped["wid"] == w], ordered["remap"][ordered["wid"] == w][:3]
                )

    def test_17_deterministic_slots_single_world(self):
        """Without explicit worlds, deterministic conversion keeps the source order."""
        scene = ModelBuilder()
        no_gap = ModelBuilder.ShapeConfig(gap=0.0)
        # The ground plane sits between the boxes in shape order, so it pairs with a lower and a higher shape.
        for k in range(2):
            if k == 1:
                scene.add_ground_plane()
            body = scene.add_link(xform=wp.transform(p=wp.vec3(2.0 * k, 0.0, 0.25), q=wp.quat_identity()))
            scene.add_shape_box(body, hx=0.25, hy=0.25, hz=0.25, cfg=no_gap)
            scene.add_articulation([scene.add_joint_free(parent=-1, child=body)])
        model = scene.finalize(self.default_device)
        state = model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state)
        pipeline = newton.CollisionPipeline(model, rigid_contact_max=32, deterministic=wp.DeterministicMode.RUN_TO_RUN)
        contacts = pipeline.contacts()
        pipeline.collide(state, contacts)
        count = int(contacts.rigid_contact_count.numpy()[0])
        shape1 = contacts.rigid_contact_shape1.numpy()[:count]
        self.assertEqual(set(shape1.tolist()), {0, 2}, "the ground plane must pair with both boxes")

        out = ContactsKamino(capacity=[32], device=self.default_device, remappable=True)
        convert_contacts_newton_to_kamino(model, state, contacts, out, deterministic=True)
        np.testing.assert_array_equal(out.remap.numpy()[:count], np.arange(count))

        # No input slot is left empty, so no rejected contact sorts after the world's range.
        full = newton.CollisionPipeline(model, rigid_contact_max=count, deterministic=wp.DeterministicMode.RUN_TO_RUN)
        full_contacts = full.contacts()
        full.collide(state, full_contacts)
        self.assertEqual(int(full_contacts.rigid_contact_count.numpy()[0]), count)
        convert_contacts_newton_to_kamino(model, state, full_contacts, out, deterministic=True)
        self.assertEqual(int(out.model_active_contacts.numpy()[0]), count)

        expect_contact_capacity_warning(self)
        clipped = ContactsKamino(capacity=[1], device=self.default_device, remappable=True)
        with self.assertLogs(level="WARNING"):
            convert_contacts_newton_to_kamino(model, state, contacts, clipped, deterministic=True)
        np.testing.assert_array_equal(clipped.remap.numpy()[:1], [0])

    def test_18_deterministic_slots_ignore_visual_shapes(self):
        """Global shapes without collision leave the deterministic slots in source order."""
        box = ModelBuilder()
        body = box.add_link(xform=wp.transform(p=wp.vec3(0.0, 0.0, 0.25), q=wp.quat_identity()))
        box.add_shape_box(body, hx=0.25, hy=0.25, hz=0.25, cfg=ModelBuilder.ShapeConfig(gap=0.0))
        box.add_articulation([box.add_joint_free(parent=-1, child=body)])
        num_worlds = 3
        scene = ModelBuilder()
        visual = ModelBuilder.ShapeConfig(has_shape_collision=False)
        scene.add_shape_sphere(-1, radius=0.1, cfg=visual)
        scene.add_ground_plane()
        scene.add_shape_sphere(-1, radius=0.1, cfg=visual)
        for w in range(num_worlds):
            scene.add_world(box, xform=wp.transform(p=wp.vec3(3.0 * w, 0.0, 0.0)))
        scene.add_shape_sphere(-1, radius=0.1, cfg=visual)
        model = scene.finalize(self.default_device)
        state = model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state)
        pipeline = newton.CollisionPipeline(
            model, rigid_contact_max=16 * num_worlds, deterministic=wp.DeterministicMode.RUN_TO_RUN
        )
        contacts = pipeline.contacts()
        pipeline.collide(state, contacts)

        out = ContactsKamino(capacity=[16] * num_worlds, device=self.default_device, remappable=True)
        convert_contacts_newton_to_kamino(model, state, contacts, out, deterministic=True)
        count = int(out.model_active_contacts.numpy()[0])
        self.assertEqual(count, int(contacts.rigid_contact_count.numpy()[0]))
        np.testing.assert_array_equal(out.remap.numpy()[:count], np.arange(count))

    def test_19_deterministic_slots_grow_inside_graph_capture(self):
        """A conversion captured with more source contacts than the scratch holds leaves the scratch usable."""
        device = self.default_device
        if not (device.is_cuda and device.is_mempool_enabled):
            self.skipTest("Allocating during CUDA graph capture requires a CUDA device with its memory pool")
        box = ModelBuilder()
        body = box.add_link(xform=wp.transform(p=wp.vec3(0.0, 0.0, 0.25), q=wp.quat_identity()))
        box.add_shape_box(body, hx=0.25, hy=0.25, hz=0.25, cfg=ModelBuilder.ShapeConfig(gap=0.0))
        box.add_articulation([box.add_joint_free(parent=-1, child=body)])
        num_worlds = 3
        scene = ModelBuilder()
        scene.add_ground_plane()
        for w in range(num_worlds):
            scene.add_world(box, xform=wp.transform(p=wp.vec3(3.0 * w, 0.0, 0.0)))
        model = scene.finalize(device)
        state = model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state)

        def collide(rigid_contact_max):
            pipeline = newton.CollisionPipeline(
                model, rigid_contact_max=rigid_contact_max, deterministic=wp.DeterministicMode.RUN_TO_RUN
            )
            contacts = pipeline.contacts()
            pipeline.collide(state, contacts)
            return contacts

        small, large = collide(16 * num_worlds), collide(32 * num_worlds)
        out = ContactsKamino(capacity=[64] * num_worlds, device=device, remappable=True)

        def convert(contacts):
            convert_contacts_newton_to_kamino(model, state, contacts, out, deterministic=True)

        def converted():
            count = int(out.model_active_contacts.numpy()[0])
            return out.remap.numpy()[:count].copy()

        convert(small)
        expected = converted()
        self.assertGreater(len(expected), 0)
        scratch = out._rank_scratch
        self.assertEqual(scratch.capacity, small.rigid_contact_max)

        with wp.ScopedCapture(device=device) as capture:
            convert(large)
        # Storage allocated during the capture exists only once the graph runs, so it must not replace the scratch.
        self.assertIs(out._rank_scratch, scratch)
        self.assertEqual(scratch.capacity, small.rigid_contact_max)

        convert(small)
        np.testing.assert_array_equal(converted(), expected)
        out.clear()
        wp.capture_launch(capture.graph)
        np.testing.assert_array_equal(converted(), expected)
        convert(large)
        np.testing.assert_array_equal(converted(), expected)
        self.assertEqual(scratch.capacity, large.rigid_contact_max)


###
# Test execution
###


if __name__ == "__main__":
    # Test setup
    newton.utils.setup_console_logging()
    setup_tests()

    # Run all tests
    unittest.main(verbosity=2)
