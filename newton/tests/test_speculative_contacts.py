# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Tests for velocity-expanded rigid-contact candidate generation."""

import unittest

import numpy as np
import warp as wp

import newton
from newton._src.geometry.contact_reduction_global import (
    EXPORT_REDUCED_CONTACTS_BLOCK_DIM,
    PREDICTIVE_BIN_ID,
    GlobalContactReducer,
    GlobalContactReducerData,
    create_export_marked_contacts_kernel,
    create_export_reduced_contacts_kernel,
    export_and_reduce_contact_centered_two_spatial_depths,
    export_and_reduce_predictive_contact,
    export_contact_to_buffer,
    make_contact_value,
    reclaim_contact_id,
    reduce_buffered_contacts_speculative_kernel,
    reduction_finalize_slot,
)
from newton._src.geometry.narrow_phase import (
    ContactWriterData,
    NarrowPhase,
    create_prepare_convex_pair,
    write_contact_simple,
)
from newton._src.geometry.types import GeoType
from newton.tests.unittest_utils import add_function_test, get_cuda_test_devices, get_test_devices

_prepare_speculative_convex_pair = create_prepare_convex_pair(
    external_aabb=True,
    speculative=True,
)


@wp.kernel
def _mark_contact_detected(contact_count: wp.array[wp.int32], detected: wp.array[wp.int32]):
    """Persist whether any scheduled collision pass emitted a rigid contact."""
    if contact_count[0] > 0:
        detected[0] = 1


@wp.kernel
def _increment_counter(counter: wp.array[wp.int32]):
    """Increment a scalar callback counter for schedule tests."""
    counter[0] += 1


@wp.kernel
def _measure_rod_clearance(body_q: wp.array[wp.transform], minimum: wp.array[float]):
    corner = wp.tid()
    point = wp.vec3(
        0.5 if (corner & 1) != 0 else -0.5,
        0.04 if (corner & 2) != 0 else -0.04,
        0.04 if (corner & 4) != 0 else -0.04,
    )
    height = wp.transform_point(body_q[0], point)[2]
    wp.atomic_min(minimum, 0, height - 0.02)


@wp.kernel
def _extract_speculative_plane_proxy_scale(
    shape_types: wp.array[wp.int32],
    shape_data: wp.array[wp.vec4],
    shape_transform: wp.array[wp.transform],
    shape_source: wp.array[wp.handle],
    shape_gap: wp.array[wp.float32],
    shape_collision_radius: wp.array[wp.float32],
    shape_aabb_lower: wp.array[wp.vec3],
    shape_aabb_upper: wp.array[wp.vec3],
    shape_collision_aabb_lower: wp.array[wp.vec3],
    shape_collision_aabb_upper: wp.array[wp.vec3],
    shape_interior_point: wp.array[wp.vec3],
    proxy_scale: wp.array[wp.vec3],
    valid_result: wp.array[wp.int32],
):
    valid, query = wp.static(_prepare_speculative_convex_pair)(
        wp.vec2i(0, 1),
        shape_types,
        shape_data,
        shape_transform,
        shape_source,
        shape_gap,
        shape_collision_radius,
        shape_aabb_lower,
        shape_aabb_upper,
        shape_collision_aabb_lower,
        shape_collision_aabb_upper,
        shape_interior_point,
    )
    valid_result[0] = int(valid)
    proxy_scale[0] = query.geom_a.scale


@wp.kernel
def _register_regular_and_predictive_contact(
    reducer_data: GlobalContactReducerData,
    shape_transform: wp.array[wp.transform],
    shape_linear_velocity: wp.array[wp.vec3],
    shape_angular_velocity: wp.array[wp.vec3],
    contact_ids: wp.array[wp.int32],
):
    position = wp.vec3(0.0)
    normal = wp.vec3(1.0, 0.0, 0.0)
    contact_id = export_and_reduce_contact_centered_two_spatial_depths(
        0,
        1,
        position,
        normal,
        0.05,
        17,
        position,
        0.0,
        0.1,
        position,
        wp.vec3(-1.0),
        wp.vec3(1.0),
        wp.vec3i(1),
        reducer_data,
    )
    contact_ids[0] = contact_id
    contact_ids[1] = export_and_reduce_predictive_contact(
        0,
        1,
        position,
        normal,
        0.05,
        0.0,
        0.0,
        0.0,
        17,
        shape_transform,
        shape_linear_velocity,
        shape_angular_velocity,
        0.1,
        0.1,
        contact_id,
        reducer_data,
    )
    contact_ids[2] = export_and_reduce_predictive_contact(
        0,
        1,
        position,
        normal,
        0.05,
        0.0,
        0.0,
        0.0,
        17,
        shape_transform,
        shape_linear_velocity,
        shape_angular_velocity,
        0.1,
        0.1,
        contact_id,
        reducer_data,
    )


@wp.kernel
def _register_inner_and_rotating_leading_contact(
    reducer_data: GlobalContactReducerData,
    shape_transform: wp.array[wp.transform],
    shape_linear_velocity: wp.array[wp.vec3],
    shape_angular_velocity: wp.array[wp.vec3],
    contact_ids: wp.array[wp.int32],
):
    normal = wp.vec3(1.0, 0.0, 0.0)
    inner_position = wp.vec3(0.0)
    contact_ids[0] = export_and_reduce_contact_centered_two_spatial_depths(
        0,
        1,
        inner_position,
        normal,
        -0.01,
        11,
        inner_position,
        0.01,
        0.1,
        inner_position,
        wp.vec3(-2.0),
        wp.vec3(2.0),
        wp.vec3i(1),
        reducer_data,
    )

    leading_position = wp.vec3(0.0, 1.0, 0.0)
    regular_contact_id = export_and_reduce_contact_centered_two_spatial_depths(
        0,
        1,
        leading_position,
        normal,
        0.05,
        23,
        leading_position,
        0.01,
        0.1,
        leading_position,
        wp.vec3(-2.0),
        wp.vec3(2.0),
        wp.vec3i(1),
        reducer_data,
    )
    contact_ids[1] = regular_contact_id
    contact_ids[2] = export_and_reduce_predictive_contact(
        0,
        1,
        leading_position,
        normal,
        0.05,
        0.0,
        0.0,
        0.0,
        23,
        shape_transform,
        shape_linear_velocity,
        shape_angular_velocity,
        0.1,
        0.1,
        regular_contact_id,
        reducer_data,
    )


@wp.kernel
def _register_predictive_clearance_candidates(
    reducer_data: GlobalContactReducerData,
    shape_transform: wp.array[wp.transform],
    shape_linear_velocity: wp.array[wp.vec3],
    shape_angular_velocity: wp.array[wp.vec3],
    contact_ids: wp.array[wp.int32],
):
    normal = wp.vec3(1.0, 0.0, 0.0)
    for candidate_idx in range(8):
        clearance = float(0.07)
        fingerprint = int(7)
        position_y = float(0.0)
        if candidate_idx == 1:
            clearance = 0.06
            fingerprint = 3
        elif candidate_idx == 2:
            clearance = 0.05
            fingerprint = 14
        elif candidate_idx == 3:
            clearance = 0.04
            fingerprint = 2
        elif candidate_idx == 4:
            clearance = 0.03
            fingerprint = 1
        elif candidate_idx == 5:
            clearance = 0.02
            fingerprint = 16
        elif candidate_idx == 6:
            clearance = 0.01
            fingerprint = 12
        elif candidate_idx == 7:
            clearance = 0.08
            fingerprint = 18
            position_y = 10.0
        contact_ids[candidate_idx] = export_and_reduce_predictive_contact(
            0,
            1,
            wp.vec3(0.0, position_y, clearance),
            normal,
            clearance,
            0.0,
            0.0,
            0.0,
            fingerprint,
            shape_transform,
            shape_linear_velocity,
            shape_angular_velocity,
            0.1,
            0.1,
            -1,
            reducer_data,
        )


@wp.kernel
def _register_predictive_clearance_candidates_contended(
    reducer_data: GlobalContactReducerData,
    shape_transform: wp.array[wp.transform],
    shape_linear_velocity: wp.array[wp.vec3],
    shape_angular_velocity: wp.array[wp.vec3],
    clearance_order: int,
):
    candidate_idx = wp.tid()
    clearance_rank = candidate_idx
    if clearance_order == 1:
        clearance_rank = 254 - wp.min(candidate_idx, 254)
    elif clearance_order == 2:
        clearance_rank = (candidate_idx * 73) % 255
    clearance = 0.01 + float(clearance_rank) * 0.0001
    fingerprint = (candidate_idx << 2) | ((candidate_idx & 1) << 1)
    position_y = 0.0
    if candidate_idx == 255:
        clearance = 0.08
        position_y = 10.0
    export_and_reduce_predictive_contact(
        0,
        1,
        wp.vec3(0.0, position_y, clearance),
        wp.vec3(1.0, 0.0, 0.0),
        clearance,
        0.0,
        0.0,
        0.0,
        fingerprint,
        shape_transform,
        shape_linear_velocity,
        shape_angular_velocity,
        0.1,
        0.1,
        -1,
        reducer_data,
    )


@wp.kernel
def _buffer_one_contact(reducer_data: GlobalContactReducerData):
    export_contact_to_buffer(
        0,
        1,
        wp.vec3(0.25, -0.5, 0.75),
        wp.vec3(1.0, 0.0, 0.0),
        -0.01,
        7,
        reducer_data,
    )


@wp.kernel
def _buffer_separated_axial_contact(reducer_data: GlobalContactReducerData):
    """Buffer one separated axial-shape contact produced by a mesh triangle."""
    export_contact_to_buffer(
        0,
        1,
        wp.vec3(0.0),
        wp.vec3(1.0, 0.0, 0.0),
        0.05,
        7,
        reducer_data,
    )


@wp.kernel
def _replace_full_buffer_predictive_winner(
    reducer_data: GlobalContactReducerData,
    shape_transform: wp.array[wp.transform],
    shape_linear_velocity: wp.array[wp.vec3],
    shape_angular_velocity: wp.array[wp.vec3],
    contact_ids: wp.array[wp.int32],
):
    normal = wp.vec3(1.0, 0.0, 0.0)
    fingerprint = int(7)
    original_clearance = 0.08
    original_contact_id = export_contact_to_buffer(
        0,
        1,
        wp.vec3(0.0, 0.0, original_clearance),
        normal,
        original_clearance,
        fingerprint,
        reducer_data,
    )
    contact_ids[0] = export_and_reduce_predictive_contact(
        0,
        1,
        wp.vec3(0.0, 0.0, original_clearance),
        normal,
        original_clearance,
        0.0,
        0.0,
        0.0,
        fingerprint,
        shape_transform,
        shape_linear_velocity,
        shape_angular_velocity,
        0.1,
        0.1,
        original_contact_id,
        reducer_data,
    )
    contact_ids[1] = export_and_reduce_predictive_contact(
        0,
        1,
        wp.vec3(0.0, 0.0, 0.05),
        normal,
        0.05,
        0.0,
        0.0,
        0.0,
        fingerprint,
        shape_transform,
        shape_linear_velocity,
        shape_angular_velocity,
        0.1,
        0.1,
        -1,
        reducer_data,
    )


@wp.kernel
def _replace_validated_predictive_claims(
    reducer_data: GlobalContactReducerData,
    allocated_ids: wp.array[wp.int32],
):
    entry_idx = int(0)
    clearance_slot = int(0)
    impact_slot = int(6)
    fingerprint = int(7)
    provisional_clearance = make_contact_value(-0.1, fingerprint, 0, reducer_data.deterministic)
    provisional_impact = make_contact_value(0.1, fingerprint, 0, reducer_data.deterministic)
    clearance_idx = clearance_slot * reducer_data.ht_capacity + entry_idx
    impact_idx = impact_slot * reducer_data.ht_capacity + entry_idx
    reducer_data.ht_values[clearance_idx] = provisional_clearance
    reducer_data.ht_values[impact_idx] = provisional_impact

    contact_id = export_contact_to_buffer(
        0,
        1,
        wp.vec3(0.0),
        wp.vec3(1.0, 0.0, 0.0),
        0.1,
        fingerprint,
        reducer_data,
    )

    # Reproduce two stronger contenders replacing both claims after validation.
    reducer_data.ht_values[clearance_idx] = make_contact_value(0.0, fingerprint + 1, 0, reducer_data.deterministic)
    reducer_data.ht_values[impact_idx] = make_contact_value(0.2, fingerprint + 1, 0, reducer_data.deterministic)
    clearance_final = make_contact_value(-0.1, fingerprint, contact_id, reducer_data.deterministic)
    impact_final = make_contact_value(0.1, fingerprint, contact_id, reducer_data.deterministic)
    retained = reduction_finalize_slot(
        entry_idx,
        clearance_slot,
        provisional_clearance,
        clearance_final,
        reducer_data.ht_values,
        reducer_data.ht_capacity,
    )
    if reduction_finalize_slot(
        entry_idx,
        impact_slot,
        provisional_impact,
        impact_final,
        reducer_data.ht_values,
        reducer_data.ht_capacity,
    ):
        retained = True
    if not retained:
        reclaim_contact_id(contact_id, reducer_data)

    for i in range(reducer_data.capacity):
        allocated_ids[i] = export_contact_to_buffer(
            0,
            1,
            wp.vec3(float(i), 0.0, 0.0),
            wp.vec3(1.0, 0.0, 0.0),
            0.0,
            i,
            reducer_data,
        )


@wp.kernel
def _reclaim_and_allocate_contact_ids(
    reducer_data: GlobalContactReducerData,
    stride: int,
    allocated_ids: wp.array[wp.int32],
):
    """Reclaim one ID per ``stride`` threads while every thread contends for one."""
    tid = wp.tid()
    if tid % stride == 0:
        reclaim_contact_id(tid / stride + 1, reducer_data)
    allocated_ids[tid] = export_contact_to_buffer(
        0,
        1,
        wp.vec3(float(tid), 0.0, 0.0),
        wp.vec3(1.0, 0.0, 0.0),
        0.0,
        tid,
        reducer_data,
    )


@wp.kernel
def _register_predictive_clearance_candidates_sequential(
    reducer_data: GlobalContactReducerData,
    shape_transform: wp.array[wp.transform],
    shape_linear_velocity: wp.array[wp.vec3],
    shape_angular_velocity: wp.array[wp.vec3],
):
    candidate_idx = int(0)
    while candidate_idx < 256:
        clearance_rank = (candidate_idx * 73) % 255
        clearance = 0.01 + float(clearance_rank) * 0.0001
        fingerprint = (candidate_idx << 2) | ((candidate_idx & 1) << 1)
        position_y = 0.0
        if candidate_idx == 255:
            clearance = 0.08
            position_y = 10.0
        export_and_reduce_predictive_contact(
            0,
            1,
            wp.vec3(0.0, position_y, clearance),
            wp.vec3(1.0, 0.0, 0.0),
            clearance,
            0.0,
            0.0,
            0.0,
            fingerprint,
            shape_transform,
            shape_linear_velocity,
            shape_angular_velocity,
            0.1,
            0.1,
            -1,
            reducer_data,
        )
        candidate_idx = candidate_idx + 1


def _expected_contended_clearances(clearance_order: int) -> list[float]:
    """Return the nearest clearance in each fingerprint shard plus the impact guard."""
    nearest_by_shard: dict[int, float] = {}
    for candidate_idx in range(255):
        if clearance_order == 0:
            clearance_rank = candidate_idx
        elif clearance_order == 1:
            clearance_rank = 254 - candidate_idx
        else:
            clearance_rank = (candidate_idx * 73) % 255
        clearance = 0.01 + clearance_rank * 0.0001
        fingerprint = (candidate_idx << 2) | ((candidate_idx & 1) << 1)
        shard_hash = fingerprint
        shard_hash ^= shard_hash >> 16
        shard_hash = (shard_hash * 0x7FEB352D) & 0xFFFFFFFF
        shard_hash ^= shard_hash >> 15
        shard_hash = (shard_hash * 0x846CA68B) & 0xFFFFFFFF
        shard_hash ^= shard_hash >> 16
        shard = shard_hash % 6
        nearest_by_shard[shard] = min(clearance, nearest_by_shard.get(shard, float("inf")))
    return sorted([*nearest_by_shard.values(), 0.08])


_export_reduced_contacts = create_export_reduced_contacts_kernel(write_contact_simple)
_export_marked_contacts = create_export_marked_contacts_kernel(write_contact_simple)


def _make_predictive_reducer(capacity, device, deterministic):
    """Create reducer storage for predictive reservation tests."""
    return GlobalContactReducer(
        capacity=capacity,
        device=device,
        deterministic=deterministic,
        enable_contact_reclamation=True,
    )


def _build_spheres(device, velocity: float, separation: float = 0.3, gap: float = 0.0):
    """Build two spheres separated along X with the first sphere moving."""
    builder = newton.ModelBuilder(gravity=wp.vec3(0.0))
    builder.rigid_gap = gap
    body_a = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.0)))
    builder.add_shape_sphere(body_a, radius=0.1)
    builder.body_qd[body_a] = (velocity, 0.0, 0.0, 0.0, 0.0, 0.0)
    body_b = builder.add_body(xform=wp.transform(wp.vec3(separation, 0.0, 0.0)))
    builder.add_shape_sphere(body_b, radius=0.1)
    model = builder.finalize(device=device)
    return model, model.state()


def _build_opposing_capsules(device, speed_a: float, speed_b: float, gap: float, margin: float):
    """Build two side-on capsules moving toward one another along X."""
    builder = newton.ModelBuilder(gravity=wp.vec3(0.0))
    builder.rigid_gap = 0.0
    cfg = newton.ModelBuilder.ShapeConfig(gap=gap, margin=margin, mu=0.0)

    body_a = builder.add_body(xform=wp.transform(wp.vec3(-0.5, 0.0, 0.0)))
    builder.add_shape_capsule(body_a, radius=0.05, half_height=0.1, cfg=cfg)
    builder.body_qd[body_a] = (speed_a, 0.0, 0.0, 0.0, 0.0, 0.0)

    body_b = builder.add_body(xform=wp.transform(wp.vec3(0.5, 0.0, 0.0)))
    builder.add_shape_capsule(body_b, radius=0.05, half_height=0.1, cfg=cfg)
    builder.body_qd[body_b] = (-speed_b, 0.0, 0.0, 0.0, 0.0, 0.0)

    return builder.finalize(device=device), body_a, body_b


def _step_opposing_capsules(model, body_a, body_b, frame_dt, substeps, max_speculative_extension):
    """Advance one frame with collision detection before every equal substep."""
    pipeline = newton.CollisionPipeline(
        model,
        broad_phase="nxn",
        speculative_contact_gap_max=max_speculative_extension,
    )
    contacts = pipeline.contacts()
    solver = newton.solvers.SolverXPBD(model, iterations=5)
    state_in = model.state()
    state_out = model.state()
    substep_dt = frame_dt / substeps
    detected_contact = False
    for _ in range(substeps):
        state_in.clear_forces()
        pipeline.collide(state_in, contacts, dt=substep_dt)
        detected_contact |= int(contacts.rigid_contact_count.numpy()[0]) > 0
        solver.step(state_in, state_out, None, contacts, substep_dt)
        state_in, state_out = state_out, state_in

    positions = state_in.body_q.numpy()
    return float(positions[body_a, 0]), float(positions[body_b, 0]), detected_contact


def _collide(model, state, speculative: bool):
    """Run one collision pass and return the populated contact buffer."""
    speculative_contact_gap_max = 0.25 if speculative else None
    pipeline = newton.CollisionPipeline(
        model,
        broad_phase="nxn",
        speculative_contact_gap_max=speculative_contact_gap_max,
    )
    contacts = pipeline.contacts()
    pipeline.collide(state, contacts, dt=0.02)
    return contacts


def _export_reducer_contacts(reducer: GlobalContactReducer, device):
    """Export reducer winners and return their count and world positions."""
    contact_count = wp.zeros(1, dtype=wp.int32, device=device)
    contact_position = wp.zeros(8, dtype=wp.vec3, device=device)
    writer_data = ContactWriterData()
    writer_data.contact_max = 8
    writer_data.contact_count = contact_count
    writer_data.contact_pair = wp.zeros(8, dtype=wp.vec2i, device=device)
    writer_data.contact_position = contact_position
    writer_data.contact_normal = wp.zeros(8, dtype=wp.vec3, device=device)
    writer_data.contact_penetration = wp.zeros(8, dtype=wp.float32, device=device)
    writer_data.contact_tangent = wp.empty(0, dtype=wp.vec3, device=device)
    writer_data.contact_sort_key = wp.empty(0, dtype=wp.int64, device=device)
    shape_gap = wp.full(2, 0.1, dtype=wp.float32, device=device)
    writer_data.shape_gap = shape_gap
    writer_data.shape_transform = wp.empty(0, dtype=wp.transform, device=device)
    writer_data.shape_linear_velocity = wp.empty(0, dtype=wp.vec3, device=device)
    writer_data.shape_angular_velocity = wp.empty(0, dtype=wp.vec3, device=device)
    writer_data.collision_update_dt = 0.0
    writer_data.max_speculative_extension = 0.0
    reducer.exported_flags.zero_()
    shape_types = wp.zeros(2, dtype=wp.int32, device=device)
    shape_data = wp.zeros(2, dtype=wp.vec4, device=device)
    total_blocks = 128
    wp.launch_tiled(
        _export_reduced_contacts,
        dim=total_blocks,
        inputs=[
            reducer.hashtable.keys,
            reducer.ht_values,
            reducer.hashtable.active_slots,
            reducer.position_depth,
            reducer.normal,
            reducer.shape_pairs,
            reducer.contact_fingerprints,
            reducer.exported_flags,
            shape_types,
            shape_data,
            shape_gap,
            writer_data,
            total_blocks,
            int(not device.is_cpu),
            int(reducer.deterministic),
        ],
        device=device,
        block_dim=EXPORT_REDUCED_CONTACTS_BLOCK_DIM,
    )
    if reducer.deterministic:
        wp.launch(
            _export_marked_contacts,
            dim=total_blocks,
            inputs=[reducer.get_data_struct(), shape_types, shape_data, shape_gap, writer_data, total_blocks],
            device=device,
        )
    return int(contact_count.numpy()[0]), contact_position.numpy()


def test_speculative_candidates_are_opt_in(test, device):
    """Verify separated approaching shapes only emit a candidate when enabled."""
    model, state = _build_spheres(device, velocity=10.0)
    test.assertEqual(int(_collide(model, state, speculative=False).rigid_contact_count.numpy()[0]), 0)
    test.assertGreater(int(_collide(model, state, speculative=True).rigid_contact_count.numpy()[0]), 0)


def test_speculative_candidates_require_approach(test, device):
    """Verify separated stationary and diverging shapes emit no candidate."""
    for velocity in (0.0, -10.0):
        model, state = _build_spheres(device, velocity=velocity)
        contacts = _collide(model, state, speculative=True)
        test.assertEqual(int(contacts.rigid_contact_count.numpy()[0]), 0)


def test_speculative_candidates_require_dt(test, device):
    """Require a current horizon and suppress candidates that cannot reach it."""
    model, state = _build_spheres(device, velocity=10.0)
    pipeline = newton.CollisionPipeline(model, broad_phase="nxn", speculative_contact_gap_max=0.25)

    contacts = pipeline.contacts()
    with test.assertRaisesRegex(ValueError, "dt must be provided"):
        pipeline.collide(state, contacts)

    pipeline.collide(state, contacts, dt=0.02)
    test.assertGreater(int(contacts.rigid_contact_count.numpy()[0]), 0)

    pipeline.collide(state, contacts, dt=0.005)
    test.assertEqual(int(contacts.rigid_contact_count.numpy()[0]), 0)


def test_speculative_gap_uses_larger_fixed_or_velocity_distance(test, device):
    """Use the larger fixed or velocity-based gap without adding them."""
    model, state = _build_spheres(device, velocity=1.0, separation=0.33, gap=0.05)
    pipeline = newton.CollisionPipeline(
        model,
        broad_phase="nxn",
        speculative_contact_gap_max=0.25,
    )

    contacts = pipeline.contacts()
    pipeline.collide(state, contacts, dt=0.05)
    test.assertEqual(int(contacts.rigid_contact_count.numpy()[0]), 0)

    pipeline.collide(state, contacts, dt=0.15)
    test.assertGreater(int(contacts.rigid_contact_count.numpy()[0]), 0)


def test_speculative_candidates_reject_invalid_dt_override(test, device):
    """Reject negative and non-finite per-call speculative horizons."""
    model, state = _build_spheres(device, velocity=10.0)
    pipeline = newton.CollisionPipeline(
        model,
        broad_phase="nxn",
        speculative_contact_gap_max=0.1,
    )
    contacts = pipeline.contacts()
    for dt in (-0.01, float("nan"), float("inf"), float("-inf")):
        with test.subTest(dt=dt), test.assertRaisesRegex(ValueError, "dt must be a non-negative finite number"):
            pipeline.collide(state, contacts, dt=dt)


def test_speculative_candidates_reject_invalid_gap_max(test, device):
    """Reject negative and non-finite speculative gap limits."""
    model, _state = _build_spheres(device, velocity=10.0)
    for value in (-0.01, float("nan"), float("inf"), float("-inf")):
        with (
            test.subTest(value=value),
            test.assertRaisesRegex(
                ValueError, "speculative_contact_gap_max must be a non-negative finite number or None"
            ),
        ):
            newton.CollisionPipeline(model, broad_phase="nxn", speculative_contact_gap_max=value)


def test_speculative_candidates_reject_common_motion(test, device):
    """Reject separated shapes whose large common motion makes their swept unions overlap."""
    builder = newton.ModelBuilder(gravity=wp.vec3(0.0))
    builder.rigid_gap = 0.0
    body_a = builder.add_body(xform=wp.transform_identity())
    builder.add_shape_sphere(body_a, radius=0.1)
    builder.body_qd[body_a] = (20.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    body_b = builder.add_body(xform=wp.transform(wp.vec3(0.4, 0.0, 0.0)))
    builder.add_shape_sphere(body_b, radius=0.1)
    builder.body_qd[body_b] = (20.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    model = builder.finalize(device=device)
    shape_pairs = wp.array([wp.vec2i(0, 1)], dtype=wp.vec2i, device=device)
    for broad_phase in ("nxn", "sap", "explicit"):
        with test.subTest(broad_phase=broad_phase):
            pipeline = newton.CollisionPipeline(
                model,
                broad_phase=broad_phase,
                shape_pairs_filtered=shape_pairs if broad_phase == "explicit" else None,
                speculative_contact_gap_max=0.25,
            )
            contacts = pipeline.contacts()
            pipeline.collide(model.state(), contacts, dt=0.1)
            test.assertEqual(int(pipeline.broad_phase_pair_count.numpy()[0]), 0)
            test.assertEqual(int(contacts.rigid_contact_count.numpy()[0]), 0)


def test_speculative_candidates_preserve_physical_geometry(test, device):
    """Verify candidate generation does not enlarge stored physical margins."""
    model, state = _build_spheres(device, velocity=10.0)
    contacts = _collide(model, state, speculative=True)
    test.assertGreater(int(contacts.rigid_contact_count.numpy()[0]), 0)
    test.assertAlmostEqual(float(contacts.rigid_contact_margin0.numpy()[0]), 0.1, places=6)
    test.assertAlmostEqual(float(contacts.rigid_contact_margin1.numpy()[0]), 0.1, places=6)


def test_speculative_candidates_include_angular_motion(test, device):
    """Verify an offset shape's angular motion expands and filters candidates."""
    builder = newton.ModelBuilder(gravity=wp.vec3(0.0))
    builder.rigid_gap = 0.0
    body = builder.add_body(
        xform=wp.transform_identity(),
        mass=1.0,
        inertia=wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
        lock_inertia=True,
    )
    builder.add_shape_sphere(body, radius=0.1, xform=wp.transform(wp.vec3(0.0, 1.0, 0.0)))
    builder.body_qd[body] = (0.0, 0.0, 0.0, 0.0, 0.0, -10.0)
    builder.add_shape_sphere(-1, radius=0.1, xform=wp.transform(wp.vec3(0.3, 1.0, 0.0)))
    model = builder.finalize(device=device)
    pipeline = newton.CollisionPipeline(
        model,
        broad_phase="nxn",
        speculative_contact_gap_max=0.25,
    )
    contacts = pipeline.contacts()
    pipeline.collide(model.state(), contacts, dt=0.02)
    test.assertGreater(int(pipeline.broad_phase_pair_count.numpy()[0]), 0)
    test.assertGreater(int(contacts.rigid_contact_count.numpy()[0]), 0)


def test_speculative_cone_reaches_infinite_plane(test, device):
    """Retain a swept GJK candidate before its current bounds reach an infinite plane."""
    builder = newton.ModelBuilder(gravity=wp.vec3(0.0))
    builder.rigid_gap = 0.0
    body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.5)))
    builder.add_shape_cone(body, radius=0.1, half_height=0.1)
    builder.body_qd[body] = (0.0, 0.0, -20.0, 0.0, 0.0, 0.0)
    builder.add_shape_plane(width=0.0, length=0.0)
    model = builder.finalize(device=device)
    pipeline = newton.CollisionPipeline(
        model,
        broad_phase="nxn",
        speculative_contact_gap_max=0.75,
    )
    contacts = pipeline.contacts()
    pipeline.collide(model.state(), contacts, dt=0.03)

    test.assertGreater(int(pipeline.broad_phase_pair_count.numpy()[0]), 0)
    test.assertGreater(int(contacts.rigid_contact_count.numpy()[0]), 0)


def test_speculative_plane_proxy_adds_gap_once(test, device):
    """Size an infinite-plane proxy from the base radius plus one pair gap."""
    shape_types = wp.array([int(GeoType.PLANE), int(GeoType.CONE)], dtype=wp.int32, device=device)
    shape_data = wp.array(
        [wp.vec4(0.0), wp.vec4(0.1, 0.1, 0.0, 0.0)],
        dtype=wp.vec4,
        device=device,
    )
    shape_transform = wp.array(
        [wp.transform_identity(), wp.transform(wp.vec3(0.0, 0.0, 0.5))],
        dtype=wp.transform,
        device=device,
    )
    shape_aabb_lower = wp.array([wp.vec3(0.0), wp.vec3(-0.1, -0.1, 0.4)], dtype=wp.vec3, device=device)
    shape_aabb_upper = wp.array([wp.vec3(0.0), wp.vec3(0.1, 0.1, 0.6)], dtype=wp.vec3, device=device)
    shape_collision_aabb_lower = wp.array(
        [wp.vec3(0.0), wp.vec3(-0.1)],
        dtype=wp.vec3,
        device=device,
    )
    shape_collision_aabb_upper = wp.array(
        [wp.vec3(0.0), wp.vec3(0.1)],
        dtype=wp.vec3,
        device=device,
    )
    proxy_scale = wp.zeros(1, dtype=wp.vec3, device=device)
    valid_result = wp.zeros(1, dtype=wp.int32, device=device)
    wp.launch(
        _extract_speculative_plane_proxy_scale,
        dim=1,
        inputs=[
            shape_types,
            shape_data,
            shape_transform,
            wp.zeros(2, dtype=wp.handle, device=device),
            wp.array([0.2, 0.3], dtype=wp.float32, device=device),
            wp.zeros(2, dtype=wp.float32, device=device),
            shape_aabb_lower,
            shape_aabb_upper,
            shape_collision_aabb_lower,
            shape_collision_aabb_upper,
            wp.zeros(2, dtype=wp.vec3, device=device),
        ],
        outputs=[proxy_scale, valid_result],
        device=device,
    )

    test.assertEqual(int(valid_result.numpy()[0]), 1)
    base_radius = np.linalg.norm([0.1, 0.1, 0.1])
    expected_half_extent = 10.0 * (base_radius + 0.2 + 0.3)
    np.testing.assert_allclose(proxy_scale.numpy()[0], expected_half_extent, rtol=1.0e-6, atol=1.0e-6)


def test_stationary_contacts_match_non_speculative_pipeline(test, device):
    """Match contacts for non-moving shapes with speculative generation on and off."""
    builder = newton.ModelBuilder(gravity=wp.vec3(0.0))
    builder.rigid_gap = 0.0
    body_a = builder.add_body()
    builder.add_shape_box(body_a, hx=0.1, hy=0.1, hz=0.1)
    body_b = builder.add_body(xform=wp.transform(wp.vec3(0.15, 0.0, 0.0)))
    builder.add_shape_box(
        body_b,
        hx=0.1,
        hy=0.1,
        hz=0.1,
    )
    model = builder.finalize(device=device)
    state = model.state()

    pipelines = (
        newton.CollisionPipeline(model, broad_phase="nxn", deterministic=wp.DeterministicMode.RUN_TO_RUN),
        newton.CollisionPipeline(
            model,
            broad_phase="nxn",
            deterministic=wp.DeterministicMode.RUN_TO_RUN,
            speculative_contact_gap_max=0.25,
        ),
    )
    outputs = []
    for pipeline in pipelines:
        contacts = pipeline.contacts()
        pipeline.collide(state, contacts, dt=0.03)
        count = int(contacts.rigid_contact_count.numpy()[0])
        test.assertGreater(count, 0)
        outputs.append(
            (
                contacts.rigid_contact_shape0.numpy()[:count],
                contacts.rigid_contact_shape1.numpy()[:count],
                contacts.rigid_contact_point0.numpy()[:count],
                contacts.rigid_contact_point1.numpy()[:count],
                contacts.rigid_contact_normal.numpy()[:count],
                contacts.rigid_contact_margin0.numpy()[:count],
                contacts.rigid_contact_margin1.numpy()[:count],
            )
        )

    for regular, speculative in zip(*outputs, strict=True):
        np.testing.assert_allclose(speculative, regular, rtol=0.0, atol=1.0e-6)


def test_speculative_contacts_prevent_dynamic_tunneling(test, device):
    """Prevent a fast dynamic sphere from crossing an infinite plane in one XPBD step."""
    builder = newton.ModelBuilder(gravity=wp.vec3(0.0))
    builder.rigid_gap = 0.0
    body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.5)))
    builder.add_shape_sphere(body, radius=0.05)
    builder.body_qd[body] = (0.0, 0.0, -20.0, 0.0, 0.0, 0.0)
    builder.add_shape_plane(width=0.0, length=0.0)
    model = builder.finalize(device=device)
    dt = 0.03

    def step(speculative):
        speculative_contact_gap_max = 0.75 if speculative else None
        pipeline = newton.CollisionPipeline(
            model,
            broad_phase="nxn",
            speculative_contact_gap_max=speculative_contact_gap_max,
        )
        contacts = pipeline.contacts()
        state_in = model.state()
        state_out = model.state()
        pipeline.collide(state_in, contacts, dt=dt)
        newton.solvers.SolverXPBD(model, iterations=5).step(state_in, state_out, None, contacts, dt)
        return float(state_out.body_q.numpy()[body, 2])

    test.assertLess(step(False), 0.0)
    test.assertGreaterEqual(step(True), 0.04)


def test_adaptive_collision_schedule_prevents_capsule_tunneling(test, device, external_capture=False):
    """Refresh collisions often enough to prevent opposing capsules from tunneling."""
    if external_capture and not wp.is_conditional_graph_supported():
        test.skipTest("CUDA graph capture requires conditional graph support")
    frame_dt = 0.01
    substeps = 10
    max_speculative_extension = 0.2
    speed_a = 100.0
    speed_b = 100.0

    fixed_model, fixed_a, fixed_b = _build_opposing_capsules(device, speed_a, speed_b, 0.0, 0.0)
    fixed_x_a, fixed_x_b, fixed_detected = _step_opposing_capsules(
        fixed_model,
        fixed_a,
        fixed_b,
        frame_dt,
        1,
        max_speculative_extension,
    )
    test.assertFalse(fixed_detected)
    test.assertGreater(fixed_x_a, fixed_x_b)

    adaptive_model, adaptive_a, adaptive_b = _build_opposing_capsules(device, speed_a, speed_b, 0.0, 0.0)
    states = (adaptive_model.state(), adaptive_model.state())
    pipeline = newton.CollisionPipeline(
        adaptive_model,
        broad_phase="nxn",
        speculative_contact_gap_max=max_speculative_extension,
    )
    contacts = pipeline.contacts()
    solver = newton.solvers.SolverXPBD(adaptive_model, iterations=5)
    detected = wp.zeros(1, dtype=wp.int32, device=device)
    collision_calls = wp.zeros(1, dtype=wp.int32, device=device)
    substep_calls = wp.zeros(1, dtype=wp.int32, device=device)

    def collide(state, dt):
        state.clear_forces()
        pipeline.collide(state, contacts, dt=dt)
        wp.launch(_increment_counter, dim=1, inputs=[collision_calls], device=device)
        wp.launch(
            _mark_contact_detected,
            dim=1,
            inputs=[contacts.rigid_contact_count, detected],
            device=device,
        )

    def substep(state_in, state_out, dt):
        solver.step(state_in, state_out, None, contacts, dt)
        wp.launch(_increment_counter, dim=1, inputs=[substep_calls], device=device)

    scheduler = newton.CollisionSubstepScheduler(
        pipeline,
        states,
        collision_callback=collide,
        substep_callback=substep,
        frame_dt=frame_dt,
        substeps=substeps,
    )
    if external_capture:
        with wp.ScopedCapture(device=device) as capture:
            scheduler.step()
        wp.capture_launch(capture.graph)
    else:
        scheduler.step()

    test.assertEqual(int(scheduler.interval_overflow.numpy()[0]), 0)
    test.assertGreaterEqual(int(collision_calls.numpy()[0]), 2)
    test.assertLessEqual(int(collision_calls.numpy()[0]), substeps)
    test.assertEqual(int(substep_calls.numpy()[0]), substeps)
    test.assertEqual(int(detected.numpy()[0]), 1)
    positions = states[0].body_q.numpy()
    adaptive_x_a = float(positions[adaptive_a, 0])
    adaptive_x_b = float(positions[adaptive_b, 0])
    test.assertLess(adaptive_x_a, adaptive_x_b)


def test_adaptive_collision_schedule_reacts_to_acceleration(test, device):
    """Refresh collision detection after observed speed grows during the frame."""
    frame_dt = 1.0
    substeps = 10
    travel_budget = 2.0

    builder = newton.ModelBuilder(gravity=wp.vec3(0.0, -10.0, 0.0))
    body = builder.add_body()
    builder.add_shape_sphere(body, radius=0.1)
    model = builder.finalize(device=device)
    states = (model.state(), model.state())
    pipeline = newton.CollisionPipeline(model, broad_phase="nxn", speculative_contact_gap_max=travel_budget)
    solver = newton.solvers.SolverXPBD(model, iterations=1)
    collision_calls = wp.zeros(1, dtype=wp.int32, device=device)

    def collide(state, dt):
        del state, dt
        wp.launch(_increment_counter, dim=1, inputs=[collision_calls], device=device)

    def substep(state_in, state_out, dt):
        state_in.clear_forces()
        solver.step(state_in, state_out, None, None, dt)

    scheduler = newton.CollisionSubstepScheduler(
        pipeline,
        states,
        collision_callback=collide,
        substep_callback=substep,
        frame_dt=frame_dt,
        substeps=substeps,
    )
    scheduler.step()

    test.assertGreater(int(collision_calls.numpy()[0]), 1)
    # Refreshing after each observed speed increase keeps travel within budget.
    test.assertEqual(int(scheduler.interval_overflow.numpy()[0]), 0)


def test_adaptive_collision_schedule_limits_refresh_interval(test, device):
    """Refresh collisions at least as often as the configured time limit."""
    frame_dt = 1.0 / 60.0
    substeps = 12

    builder = newton.ModelBuilder(gravity=wp.vec3(0.0))
    body = builder.add_body()
    builder.add_shape_sphere(body, radius=0.1)
    model = builder.finalize(device=device)
    states = (model.state(), model.state())
    pipeline = newton.CollisionPipeline(model, speculative_contact_gap_max=0.1)
    collision_calls = wp.zeros(1, dtype=wp.int32, device=device)

    def collide(state, dt):
        del state, dt
        wp.launch(_increment_counter, dim=1, inputs=[collision_calls], device=device)

    def substep(state_in, state_out, dt):
        del state_in, state_out, dt

    scheduler = newton.CollisionSubstepScheduler(
        pipeline,
        states,
        collision_callback=collide,
        substep_callback=substep,
        frame_dt=frame_dt,
        substeps=substeps,
        collision_dt_max=1.0 / 120.0,
    )
    scheduler.step()

    test.assertEqual(int(collision_calls.numpy()[0]), 2)


def test_adaptive_collision_schedule_rejects_unsupported_inputs(test, device):
    """Reject particles, aliased states, and undersized rigid-body buffers."""

    def noop(*args):
        del args

    builder = newton.ModelBuilder()
    body = builder.add_body()
    builder.add_shape_sphere(body, radius=0.1)
    model = builder.finalize(device=device)
    pipeline = newton.CollisionPipeline(model, speculative_contact_gap_max=0.1)
    state = model.state()

    with test.assertRaisesRegex(ValueError, "at least the solver substep duration"):
        newton.CollisionSubstepScheduler(
            pipeline,
            (state, model.state()),
            collision_callback=noop,
            substep_callback=noop,
            frame_dt=0.01,
            substeps=2,
            collision_dt_max=0.004,
        )

    with test.assertRaisesRegex(ValueError, "distinct ping-pong buffers"):
        newton.CollisionSubstepScheduler(
            pipeline,
            (state, state),
            collision_callback=noop,
            substep_callback=noop,
            frame_dt=0.01,
            substeps=2,
        )

    short_state = model.state()
    short_state.body_q = wp.empty(0, dtype=wp.transform, device=device)
    short_state.body_qd = wp.empty(0, dtype=wp.spatial_vector, device=device)
    with test.assertRaisesRegex(ValueError, "must contain all bodies"):
        newton.CollisionSubstepScheduler(
            pipeline,
            (short_state, model.state()),
            collision_callback=noop,
            substep_callback=noop,
            frame_dt=0.01,
            substeps=2,
        )

    particle_builder = newton.ModelBuilder()
    particle_builder.add_particle(pos=wp.vec3(), vel=wp.vec3(), mass=1.0)
    particle_model = particle_builder.finalize(device=device)
    particle_pipeline = newton.CollisionPipeline(particle_model, speculative_contact_gap_max=0.1)
    with test.assertRaisesRegex(ValueError, "rigid contacts only"):
        newton.CollisionSubstepScheduler(
            particle_pipeline,
            (particle_model.state(), particle_model.state()),
            collision_callback=noop,
            substep_callback=noop,
            frame_dt=0.01,
            substeps=2,
        )


def test_speculative_narrow_phase_launch(test, device):
    """Verify the public narrow-phase convenience API performs exact admission."""
    shape_transform = wp.array(
        [wp.transform_identity(), wp.transform(wp.vec3(0.3, 0.0, 0.0))],
        dtype=wp.transform,
        device=device,
    )
    shape_aabb_lower = wp.full(2, wp.vec3(-0.1), dtype=wp.vec3, device=device)
    shape_aabb_upper = wp.full(2, wp.vec3(0.1), dtype=wp.vec3, device=device)
    narrow_phase = NarrowPhase(
        max_candidate_pairs=1,
        reduce_contacts=False,
        device=device,
        shape_aabb_lower=shape_aabb_lower,
        shape_aabb_upper=shape_aabb_upper,
        shape_voxel_resolution=wp.full(2, wp.vec3i(1), dtype=wp.vec3i, device=device),
        has_meshes=False,
        contact_max=4,
        verify_buffers=False,
        speculative=True,
    )

    candidate_pair = wp.array([wp.vec2i(0, 1)], dtype=wp.vec2i, device=device)
    candidate_pair_count = wp.array([1], dtype=wp.int32, device=device)
    shape_types = wp.array([int(GeoType.SPHERE), int(GeoType.SPHERE)], dtype=wp.int32, device=device)
    shape_data = wp.array(
        [wp.vec4(0.1, 0.1, 0.1, 0.0), wp.vec4(0.1, 0.1, 0.1, 0.0)],
        dtype=wp.vec4,
        device=device,
    )
    shape_gap = wp.array([0.2, 0.0], dtype=wp.float32, device=device)
    shape_base_gap = wp.zeros(2, dtype=wp.float32, device=device)
    shape_angular_velocity = wp.zeros(2, dtype=wp.vec3, device=device)

    for velocity, expected_count in ((10.0, 1), (-10.0, 0)):
        contact_count = wp.zeros(1, dtype=wp.int32, device=device)
        narrow_phase.launch(
            candidate_pair=candidate_pair,
            candidate_pair_count=candidate_pair_count,
            shape_types=shape_types,
            shape_data=shape_data,
            shape_transform=shape_transform,
            shape_source=wp.zeros(2, dtype=wp.handle, device=device),
            shape_sdf_index=wp.full(2, -1, dtype=wp.int32, device=device),
            shape_gap=shape_gap,
            shape_base_gap=shape_base_gap,
            shape_collision_radius=wp.full(2, 0.1, dtype=wp.float32, device=device),
            shape_flags=wp.zeros(2, dtype=wp.int32, device=device),
            shape_collision_aabb_lower=shape_aabb_lower,
            shape_collision_aabb_upper=shape_aabb_upper,
            shape_voxel_resolution=wp.full(2, wp.vec3i(1), dtype=wp.vec3i, device=device),
            contact_pair=wp.zeros(4, dtype=wp.vec2i, device=device),
            contact_position=wp.zeros(4, dtype=wp.vec3, device=device),
            contact_normal=wp.zeros(4, dtype=wp.vec3, device=device),
            contact_penetration=wp.zeros(4, dtype=wp.float32, device=device),
            contact_count=contact_count,
            contact_tangent=wp.empty(0, dtype=wp.vec3, device=device),
            shape_linear_velocity=wp.array([wp.vec3(velocity, 0.0, 0.0), wp.vec3(0.0)], dtype=wp.vec3, device=device),
            shape_angular_velocity=shape_angular_velocity,
            collision_update_dt=0.02,
            max_speculative_extension=0.25,
            device=device,
        )
        test.assertEqual(int(contact_count.numpy()[0]), expected_count)


def test_speculative_narrow_phase_rejects_hydroelastic(test, device):
    """Verify indexed hydroelastic writers cannot silently bypass exact admission."""
    with test.assertRaisesRegex(NotImplementedError, "does not yet support hydroelastic"):
        NarrowPhase(
            max_candidate_pairs=1,
            device=device,
            hydroelastic_sdf=object(),
            speculative=True,
        )


def test_speculative_narrow_phase_rejects_unmarked_custom_writer(test, device):
    """Reject custom writers that do not explicitly implement speculative admission."""
    with test.assertRaisesRegex(ValueError, "contact_writer_supports_speculative=True"):
        NarrowPhase(
            max_candidate_pairs=1,
            device=device,
            contact_writer_warp_func=write_contact_simple,
            speculative=True,
        )


def test_speculative_pipeline_rejects_hydroelastic_before_sdf_construction(test, device):
    """Reject speculative hydroelastic pairs before constructing their SDF pipeline."""
    builder = newton.ModelBuilder(gravity=wp.vec3(0.0))
    body_a = builder.add_body()
    builder.add_shape_sphere(body_a, radius=0.1)
    body_b = builder.add_body(xform=wp.transform(wp.vec3(0.15, 0.0, 0.0)))
    builder.add_shape_sphere(body_b, radius=0.1)
    model = builder.finalize(device=device)
    shape_flags = model.shape_flags.numpy()
    shape_flags |= int(newton.ShapeFlags.HYDROELASTIC)
    model.shape_flags.assign(shape_flags)

    with test.assertRaisesRegex(NotImplementedError, "does not yet support hydroelastic"):
        newton.CollisionPipeline(
            model,
            speculative_contact_gap_max=0.1,
        )


def test_speculative_pipeline_allows_missing_explicit_pairs(test, device):
    """Allow non-explicit speculative pipelines when the model pair array is absent."""
    model, _state = _build_spheres(device, velocity=0.0)
    model.shape_contact_pairs = None
    newton.CollisionPipeline(
        model,
        broad_phase="nxn",
        speculative_contact_gap_max=0.1,
    )


def test_speculative_mesh_sdf_candidates(test, device):
    """Verify separated approaching mesh SDFs retain leading candidates."""
    projectile = newton.Mesh.create_box(0.05, compute_normals=False, compute_uvs=False)
    projectile.build_sdf(device=device, max_resolution=32)
    wall = newton.Mesh.create_box(0.02, 0.3, 0.3, compute_normals=False, compute_uvs=False)
    wall.build_sdf(device=device, max_resolution=32)

    builder = newton.ModelBuilder(gravity=wp.vec3(0.0))
    builder.rigid_gap = 0.0
    body = builder.add_body(xform=wp.transform(wp.vec3(-0.2, 0.0, 0.0)))
    builder.add_shape_mesh(body, mesh=projectile)
    builder.body_qd[body] = (20.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    builder.add_shape_mesh(-1, mesh=wall)
    model = builder.finalize(device=device)

    contacts = _collide(model, model.state(), speculative=True)
    test.assertGreater(int(contacts.rigid_contact_count.numpy()[0]), 0)


def test_speculative_mesh_sweep_rejects_flyby(test, device):
    """Keep a crossing of a rotated wall and reject a glancing path that clears its end."""
    rotation = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 0.61086524)
    start = wp.quat_rotate(rotation, wp.vec3(-0.18, -0.115, 0.0))
    builder = newton.ModelBuilder(gravity=wp.vec3(0.0))
    cfg = newton.ModelBuilder.ShapeConfig(gap=0.0, margin=0.0)
    body = builder.add_body(xform=wp.transform(start, rotation))
    box = newton.Mesh.create_box(0.025, duplicate_vertices=False)
    wall = newton.Mesh.create_box(0.01, 0.15, 0.15, duplicate_vertices=False)
    builder.add_shape_mesh(body, mesh=box, cfg=cfg)
    builder.add_shape_mesh(-1, xform=wp.transform(wp.vec3(0.0), rotation), mesh=wall, cfg=cfg)
    model = builder.finalize(device=device)
    state = model.state()
    pipeline = newton.CollisionPipeline(model, broad_phase="explicit", speculative_contact_gap_max=0.5)
    contacts = pipeline.contacts()

    graph = None
    if wp.get_device(device).is_cuda:
        pipeline.collide(state, contacts, dt=0.03)
        with wp.ScopedCapture(device=device) as capture:
            pipeline.collide(state, contacts, dt=0.03)
        graph = capture.graph

    for side_speed in (0.0, 24.0, 0.0):
        velocity = wp.quat_rotate(rotation, wp.vec3(10.0, side_speed, 0.0))
        state.body_qd.fill_(wp.spatial_vector(velocity[0], velocity[1], velocity[2], 0.0, 0.0, 0.0))
        if graph is None:
            pipeline.collide(state, contacts, dt=0.03)
        else:
            wp.capture_launch(graph)
        count = int(contacts.rigid_contact_count.numpy()[0])
        test.assertEqual(count > 0, side_speed == 0.0, f"Wall-tangent speed {side_speed} m/s")


def test_speculative_mesh_sweep_preserves_scaled_bvh_contacts(test, device):
    """Preserve contacts admitted by the BVH distance for a nonuniformly scaled mesh."""
    builder = newton.ModelBuilder(gravity=wp.vec3(0.0))
    cfg = newton.ModelBuilder.ShapeConfig(gap=0.005, margin=0.0)
    # Rotate the scene so the world bounds overlap while the target-local bounds are separated.
    rotation = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 0.61086524)
    start = wp.quat_rotate(rotation, wp.vec3(0.0, 1.075, 0.0))
    body = builder.add_body(xform=wp.transform(start, rotation))
    velocity = wp.quat_rotate(rotation, wp.vec3(10.0, 0.0, 0.0))
    builder.body_qd[body] = (velocity[0], velocity[1], velocity[2], 0.0, 0.0, 0.0)
    probe = newton.Mesh.create_box(0.025, duplicate_vertices=False)
    target = newton.Mesh.create_box(1.0, duplicate_vertices=False)
    builder.add_shape_mesh(body, mesh=probe, cfg=cfg)
    builder.add_shape_mesh(-1, xform=wp.transform(wp.vec3(0.0), rotation), mesh=target, scale=(0.1, 1.0, 1.0), cfg=cfg)
    model = builder.finalize(device=device)
    state = model.state()
    # The geometric Y gap is 0.05 m, while the BVH admission distance is 0.005 m.
    pipeline = newton.CollisionPipeline(model, broad_phase="explicit", speculative_contact_gap_max=0.5)
    contacts = pipeline.contacts()
    pipeline.collide(state, contacts, dt=0.03)
    test.assertGreater(int(contacts.rigid_contact_count.numpy()[0]), 0)


def _mesh_pair(mesh: newton.Mesh, offset: tuple[float, float, float]) -> newton.Mesh:
    """Return two copies of ``mesh`` displaced by ``-offset`` and ``+offset``."""
    offset = np.array(offset, dtype=np.float32)
    return newton.Mesh(
        np.concatenate((mesh.vertices - offset, mesh.vertices + offset)),
        np.concatenate((mesh.indices, mesh.indices + len(mesh.vertices))),
    )


def test_speculative_mesh_sweep_keeps_opening_clear(test, device, *, field="bvh"):
    """Reject BVH flybys through mesh openings and preserve texture-SDF contacts."""
    box = newton.Mesh.create_box(0.025, duplicate_vertices=False)
    post = newton.Mesh.create_box(0.025, 0.06, 0.15, duplicate_vertices=False)
    target = _mesh_pair(post, (0.0, 0.11, 0.0))
    if field == "custom":
        solid = newton.Mesh.create_box(0.025, 0.17, 0.15, duplicate_vertices=False)
        target.sdf = solid.build_sdf(max_resolution=64, device=device)
    elif field == "baked":
        target.build_sdf(max_resolution=64, device=device)
    if field != "bvh":
        box.build_sdf(max_resolution=64, device=device)
    cfg = newton.ModelBuilder.ShapeConfig(gap=0.0, margin=0.0)
    builder = newton.ModelBuilder(gravity=wp.vec3(0.0))
    body = builder.add_body(xform=wp.transform(wp.vec3(-0.2, 0.0, 0.0)))
    builder.body_qd[body] = (10.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    builder.add_shape_mesh(body, mesh=box, cfg=cfg)
    builder.add_shape_mesh(-1, mesh=target, cfg=cfg)
    model = builder.finalize(device=device)
    state = model.state()
    pipeline = newton.CollisionPipeline(model, broad_phase="explicit", speculative_contact_gap_max=0.5)
    contacts = pipeline.contacts()

    for y in (0.0, 0.11, 0.0):
        state.body_q.fill_(wp.transform(wp.vec3(-0.2, y, 0.0)))
        pipeline.collide(state, contacts, dt=0.03)
        count = int(contacts.rigid_contact_count.numpy()[0])
        test.assertEqual(count > 0, y != 0.0 or field != "bvh", f"Initial y position {y} m")


def test_speculative_mesh_sweep_ignores_shape_order(test, device):
    """Reject a flyby through an opening whichever mesh of an equal-sized pair comes first."""
    box = newton.Mesh.create_box(0.025, duplicate_vertices=False)
    post = newton.Mesh.create_box(0.025, 0.06, 0.15, duplicate_vertices=False)
    # Both meshes have the same edge count, so neither is preferred as the sweep probe.
    probe = _mesh_pair(box, (0.0, 0.0, 0.045))
    target = _mesh_pair(post, (0.0, 0.11, 0.0))
    cfg = newton.ModelBuilder.ShapeConfig(gap=0.0, margin=0.0)
    for probe_first in (True, False):
        with test.subTest(probe_first=probe_first):
            builder = newton.ModelBuilder(gravity=wp.vec3(0.0))
            body = builder.add_body(xform=wp.transform(wp.vec3(-0.2, 0.0, 0.0)))
            builder.body_qd[body] = (10.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            if probe_first:
                builder.add_shape_mesh(body, mesh=probe, cfg=cfg)
                builder.add_shape_mesh(-1, mesh=target, cfg=cfg)
            else:
                builder.add_shape_mesh(-1, mesh=target, cfg=cfg)
                builder.add_shape_mesh(body, mesh=probe, cfg=cfg)
            model = builder.finalize(device=device)
            pipeline = newton.CollisionPipeline(model, broad_phase="explicit", speculative_contact_gap_max=0.5)
            contacts = pipeline.contacts()
            pipeline.collide(model.state(), contacts, dt=0.03)
            test.assertEqual(int(contacts.rigid_contact_count.numpy()[0]), 0)


def test_speculative_axial_shapes_reach_triangle_mesh(test, device):
    """Retain separated sphere and capsule contacts against a triangle mesh."""
    for shape_type in ("sphere", "capsule"):
        with test.subTest(shape_type=shape_type):
            wall = newton.Mesh.create_box(0.02, 0.3, 0.3, compute_normals=False, compute_uvs=False)
            builder = newton.ModelBuilder(gravity=wp.vec3(0.0))
            builder.rigid_gap = 0.0
            body = builder.add_body(xform=wp.transform(wp.vec3(-0.25, 0.0, 0.0)))
            if shape_type == "sphere":
                builder.add_shape_sphere(body, radius=0.1)
            else:
                builder.add_shape_capsule(body, radius=0.1, half_height=0.1)
            builder.body_qd[body] = (10.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            builder.add_shape_mesh(-1, mesh=wall)
            model = builder.finalize(device=device)

            contacts = _collide(model, model.state(), speculative=True)
            test.assertGreater(int(contacts.rigid_contact_count.numpy()[0]), 0)


def test_speculative_mesh_sdf_manifold_is_bounded(test, device):
    """Limit a separated mesh-SDF shape pair to seven predictive contacts."""
    projectile = newton.Mesh.create_sphere(
        0.2,
        num_latitudes=32,
        num_longitudes=32,
        compute_normals=False,
        compute_uvs=False,
    )
    projectile.build_sdf(device=device, max_resolution=64)
    wall = newton.Mesh.create_box(0.02, 0.5, 0.5, compute_normals=False, compute_uvs=False)
    wall.build_sdf(device=device, max_resolution=64)

    builder = newton.ModelBuilder(gravity=wp.vec3(0.0))
    builder.rigid_gap = 0.0
    body = builder.add_body(xform=wp.transform(wp.vec3(-0.35, 0.0, 0.0)))
    builder.add_shape_mesh(body, mesh=projectile)
    builder.body_qd[body] = (10.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    builder.add_shape_mesh(-1, mesh=wall)
    model = builder.finalize(device=device)

    pipeline = newton.CollisionPipeline(
        model,
        broad_phase="nxn",
        speculative_contact_gap_max=0.25,
    )
    contacts = pipeline.contacts()
    pipeline.collide(model.state(), contacts, dt=0.03)

    count = int(contacts.rigid_contact_count.numpy()[0])
    test.assertGreater(count, 0)
    test.assertLessEqual(count, 7)


def test_speculative_mesh_sdf_retains_rotating_leading_feature(test, device, scheduled=False):
    """Verify an inner SDF contact cannot hide the rod end rotating toward the board."""
    rod = newton.Mesh.create_box(0.5, 0.04, 0.04, compute_normals=False, compute_uvs=False)
    rod.build_sdf(device=device, max_resolution=64)
    board = newton.Mesh.create_box(0.7, 0.3, 0.02, compute_normals=False, compute_uvs=False)
    board.build_sdf(device=device, max_resolution=64)

    builder = newton.ModelBuilder(gravity=wp.vec3(0.0))
    builder.rigid_gap = 0.0
    rod_body = builder.add_body(
        xform=wp.transform(
            wp.vec3(0.0, 0.0, 0.09 if scheduled else 0.095),
            wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), -0.05 if scheduled else -0.1),
        )
    )
    builder.add_shape_mesh(rod_body, mesh=rod)
    builder.body_qd[rod_body] = (0.0, 0.0, 0.0, 0.0, 10.0, 0.0)
    builder.add_shape_mesh(-1, mesh=board)
    model = builder.finalize(device=device)

    pipeline = newton.CollisionPipeline(
        model,
        broad_phase="nxn",
        speculative_contact_gap_max=0.15,
    )
    contacts = pipeline.contacts()
    states = (model.state(), model.state())
    first_points = []
    if scheduled:
        solver = newton.solvers.SolverXPBD(model, iterations=20)
        minimum = wp.full(1, 1.0, dtype=float, device=device)

        def collide(state, horizon):
            pipeline.collide(state, contacts, dt=horizon)
            if not first_points:
                count = int(contacts.rigid_contact_count.numpy()[0])
                # A one-substep horizon may initially admit no contacts while
                # the rod is separated. Inspect the first admitted manifold.
                if count > 0:
                    first_points.append(contacts.rigid_contact_point0.numpy()[:count])

        def step(state_in, state_out, dt):
            solver.step(state_in, state_out, None, contacts, dt)
            wp.launch(_measure_rod_clearance, dim=8, inputs=[state_out.body_q, minimum], device=device)

        schedule = newton.CollisionSubstepScheduler(
            pipeline, states, collision_callback=collide, substep_callback=step, frame_dt=0.03, substeps=30
        )
        schedule.step()
        test.assertEqual(int(schedule.interval_overflow.numpy()[0]), 0)
        # Millimeter-scale SDF error is acceptable; losing the leading end
        # allows centimeter-scale penetration even with 1 ms substeps.
        test.assertGreater(float(minimum.numpy()[0]), -0.002)
        test.assertTrue(first_points, "The rotating rod must generate contacts")
        rod_points = first_points[0]
    else:
        pipeline.collide(states[0], contacts, dt=0.03)
        count = int(contacts.rigid_contact_count.numpy()[0])
        rod_points = contacts.rigid_contact_point0.numpy()[:count]

    test.assertGreater(len(rod_points), 1)
    if not scheduled:
        # This fixture starts with the negative end penetrating the board.
        # In the scheduled fixture that end is separated by about 5 mm and
        # receding, so velocity-guided admission may correctly omit it.
        test.assertLess(float(rod_points[:, 0].min()), -0.3)
    test.assertGreater(float(rod_points[:, 0].max()), 0.3)


def test_predictive_reducer_reuses_regular_contact(test, device, deterministic):
    """Verify one candidate winning regular and predictive keys exports once."""
    reducer = GlobalContactReducer(capacity=8, device=device, deterministic=deterministic)
    shape_transform = wp.array([wp.transform_identity(), wp.transform_identity()], dtype=wp.transform, device=device)
    shape_linear_velocity = wp.array([wp.vec3(1.0, 0.0, 0.0), wp.vec3(0.0)], dtype=wp.vec3, device=device)
    shape_angular_velocity = wp.zeros(2, dtype=wp.vec3, device=device)
    contact_ids = wp.zeros(3, dtype=wp.int32, device=device)
    wp.launch(
        _register_regular_and_predictive_contact,
        dim=1,
        inputs=[
            reducer.get_data_struct(),
            shape_transform,
            shape_linear_velocity,
            shape_angular_velocity,
            contact_ids,
        ],
        device=device,
    )

    ids = contact_ids.numpy()
    test.assertGreaterEqual(int(ids[0]), 0)
    test.assertEqual(int(ids[1]), int(ids[0]))
    test.assertEqual(int(ids[2]), int(ids[0]))
    test.assertEqual(int(reducer.contact_count.numpy()[0]), 1)
    exported_count, _ = _export_reducer_contacts(reducer, device)
    test.assertEqual(exported_count, 1)


def test_speculative_buffered_reducer_uses_one_based_ids(test, device, deterministic):
    """Verify buffered speculative reduction processes every real contact and skips reserved ID zero."""
    reducer = GlobalContactReducer(capacity=8, device=device, deterministic=deterministic)
    wp.launch(_buffer_one_contact, dim=1, inputs=[reducer.get_data_struct()], device=device)

    shape_transform = wp.array([wp.transform_identity(), wp.transform_identity()], dtype=wp.transform, device=device)
    wp.launch(
        reduce_buffered_contacts_speculative_kernel,
        dim=1,
        inputs=[
            reducer.get_data_struct(),
            wp.full(2, int(GeoType.BOX), dtype=wp.int32, device=device),
            wp.zeros(2, dtype=wp.vec4, device=device),
            wp.zeros(2, dtype=wp.float32, device=device),
            shape_transform,
            wp.zeros(2, dtype=wp.vec3, device=device),
            wp.zeros(2, dtype=wp.vec3, device=device),
            wp.full(2, wp.vec3(-1.0), dtype=wp.vec3, device=device),
            wp.full(2, wp.vec3(1.0), dtype=wp.vec3, device=device),
            wp.full(2, wp.vec3i(1), dtype=wp.vec3i, device=device),
            0.1,
            0.1,
            1,
        ],
        device=device,
    )

    test.assertEqual(int(reducer.contact_count.numpy()[0]), 1)
    exported_count, positions = _export_reducer_contacts(reducer, device)
    test.assertEqual(exported_count, 1)
    for actual, expected in zip(positions[0], (0.25, -0.5, 0.75), strict=True):
        test.assertAlmostEqual(float(actual), expected, places=6)


def test_speculative_buffered_axial_contacts_use_predictive_manifold(test, device):
    """Route separated sphere and capsule mesh contacts by their physical clearance."""
    for shape_type in (GeoType.SPHERE, GeoType.CAPSULE):
        with test.subTest(shape_type=shape_type):
            reducer = GlobalContactReducer(capacity=8, device=device)
            wp.launch(_buffer_separated_axial_contact, dim=1, inputs=[reducer.get_data_struct()], device=device)

            wp.launch(
                reduce_buffered_contacts_speculative_kernel,
                dim=1,
                inputs=[
                    reducer.get_data_struct(),
                    wp.array([int(shape_type), int(GeoType.MESH)], dtype=wp.int32, device=device),
                    wp.array([wp.vec4(0.1, 0.1, 0.1, 0.0), wp.vec4(0.0)], dtype=wp.vec4, device=device),
                    wp.zeros(2, dtype=wp.float32, device=device),
                    wp.array([wp.transform_identity(), wp.transform_identity()], dtype=wp.transform, device=device),
                    wp.array([wp.vec3(1.0, 0.0, 0.0), wp.vec3(0.0)], dtype=wp.vec3, device=device),
                    wp.zeros(2, dtype=wp.vec3, device=device),
                    wp.full(2, wp.vec3(-1.0), dtype=wp.vec3, device=device),
                    wp.full(2, wp.vec3(1.0), dtype=wp.vec3, device=device),
                    wp.full(2, wp.vec3i(1), dtype=wp.vec3i, device=device),
                    0.1,
                    0.1,
                    1,
                ],
                device=device,
            )

            bins = (reducer.hashtable.keys.numpy() >> np.uint64(55)) & np.uint64(0xFF)
            test.assertIn(PREDICTIVE_BIN_ID, bins)


def test_predictive_reducer_reclaims_replaced_reservation(test, device, deterministic):
    """Reclaim capacity when both validated predictive claims are replaced."""
    capacity = 8
    reducer = _make_predictive_reducer(capacity, device, deterministic)
    allocated_ids = wp.full(capacity, -1, dtype=wp.int32, device=device)
    wp.launch(
        _replace_validated_predictive_claims,
        dim=1,
        inputs=[reducer.get_data_struct(), allocated_ids],
        device=device,
    )

    test.assertEqual(sorted(int(contact_id) for contact_id in allocated_ids.numpy()), list(range(1, capacity + 1)))
    test.assertEqual(int(reducer.contact_count.numpy()[0]), capacity)


def test_predictive_reducer_retains_rotating_leading_contact(test, device, deterministic):
    """Verify an inner winner cannot suppress an imminent angular-only feature."""
    reducer = _make_predictive_reducer(8, device, deterministic)
    shape_transform = wp.array([wp.transform_identity(), wp.transform_identity()], dtype=wp.transform, device=device)
    shape_linear_velocity = wp.zeros(2, dtype=wp.vec3, device=device)
    shape_angular_velocity = wp.array([wp.vec3(0.0, 0.0, -1.0), wp.vec3(0.0)], dtype=wp.vec3, device=device)
    contact_ids = wp.zeros(3, dtype=wp.int32, device=device)
    wp.launch(
        _register_inner_and_rotating_leading_contact,
        dim=1,
        inputs=[
            reducer.get_data_struct(),
            shape_transform,
            shape_linear_velocity,
            shape_angular_velocity,
            contact_ids,
        ],
        device=device,
    )

    ids = contact_ids.numpy()
    test.assertGreaterEqual(int(ids[0]), 0)
    test.assertEqual(int(ids[1]), -1)
    test.assertGreaterEqual(int(ids[2]), 0)
    test.assertNotEqual(int(ids[2]), int(ids[0]))
    test.assertEqual(int(reducer.contact_count.numpy()[0]), 2)
    exported_count, positions = _export_reducer_contacts(reducer, device)
    test.assertEqual(exported_count, 2)
    test.assertAlmostEqual(float(max(positions[:exported_count, 1])), 1.0, places=6)


def test_predictive_reducer_retains_clearance_manifold(test, device, deterministic):
    """Verify the nearest clearance in each deterministic shard and the impact guard survive."""
    reducer = _make_predictive_reducer(16, device, deterministic)
    shape_transform = wp.array([wp.transform_identity(), wp.transform_identity()], dtype=wp.transform, device=device)
    shape_linear_velocity = wp.array([wp.vec3(1.0, 0.0, 0.0), wp.vec3(0.0)], dtype=wp.vec3, device=device)
    shape_angular_velocity = wp.array([wp.vec3(0.0, 0.0, -1.0), wp.vec3(0.0)], dtype=wp.vec3, device=device)
    contact_ids = wp.full(8, -1, dtype=wp.int32, device=device)
    wp.launch(
        _register_predictive_clearance_candidates,
        dim=1,
        inputs=[
            reducer.get_data_struct(),
            shape_transform,
            shape_linear_velocity,
            shape_angular_velocity,
            contact_ids,
        ],
        device=device,
    )

    test.assertEqual(int(reducer.contact_count.numpy()[0]), 8)
    exported_count, positions = _export_reducer_contacts(reducer, device)
    test.assertEqual(exported_count, 7)
    clearances = sorted(float(position[2]) for position in positions[:exported_count])
    for actual, expected in zip(clearances, (0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08), strict=True):
        test.assertAlmostEqual(actual, expected, places=6)


def test_predictive_reducer_retains_clearance_manifold_under_contention(test, device, deterministic):
    """Verify concurrent blocks retain all winners within a bounded contact buffer."""
    shape_transform = wp.array([wp.transform_identity(), wp.transform_identity()], dtype=wp.transform, device=device)
    shape_linear_velocity = wp.array([wp.vec3(1.0, 0.0, 0.0), wp.vec3(0.0)], dtype=wp.vec3, device=device)
    shape_angular_velocity = wp.array([wp.vec3(0.0, 0.0, -1.0), wp.vec3(0.0)], dtype=wp.vec3, device=device)
    for clearance_order in (0, 1, 2):
        with test.subTest(clearance_order=clearance_order):
            reducer = _make_predictive_reducer(16, device, deterministic)
            wp.launch(
                _register_predictive_clearance_candidates_contended,
                dim=256,
                inputs=[
                    reducer.get_data_struct(),
                    shape_transform,
                    shape_linear_velocity,
                    shape_angular_velocity,
                    clearance_order,
                ],
                block_dim=32,
                device=device,
            )

            test.assertLessEqual(int(reducer.contact_count.numpy()[0]), reducer.capacity)
            exported_count, positions = _export_reducer_contacts(reducer, device)
            test.assertEqual(exported_count, 7)
            clearances = sorted(float(position[2]) for position in positions[:exported_count])
            expected = _expected_contended_clearances(clearance_order)
            for actual, expected_clearance in zip(clearances, expected, strict=True):
                test.assertAlmostEqual(actual, expected_clearance, places=6)


def test_predictive_reducer_preserves_winners_with_small_buffer(test, device, deterministic):
    """Verify 256 ordered contenders preserve shard winners within a 16-contact buffer."""
    reducer = _make_predictive_reducer(16, device, deterministic)
    shape_transform = wp.array([wp.transform_identity(), wp.transform_identity()], dtype=wp.transform, device=device)
    shape_linear_velocity = wp.array([wp.vec3(1.0, 0.0, 0.0), wp.vec3(0.0)], dtype=wp.vec3, device=device)
    shape_angular_velocity = wp.array([wp.vec3(0.0, 0.0, -1.0), wp.vec3(0.0)], dtype=wp.vec3, device=device)
    wp.launch(
        _register_predictive_clearance_candidates_sequential,
        dim=1,
        inputs=[
            reducer.get_data_struct(),
            shape_transform,
            shape_linear_velocity,
            shape_angular_velocity,
        ],
        device=device,
    )

    allocated_count = int(reducer.contact_count.numpy()[0])
    test.assertLessEqual(allocated_count, reducer.capacity)
    exported_count, positions = _export_reducer_contacts(reducer, device)
    test.assertEqual(exported_count, 7)
    test.assertLessEqual(exported_count, allocated_count)
    clearances = sorted(float(position[2]) for position in positions[:exported_count])
    for actual, expected in zip(clearances, (0.01, 0.0101, 0.0102, 0.0104, 0.0107, 0.011, 0.08), strict=True):
        test.assertAlmostEqual(actual, expected, places=6)


def test_predictive_reducer_restores_winner_when_buffer_is_full(test, device, deterministic):
    """Preserve displaced winners when a stronger candidate cannot allocate storage."""
    reducer = _make_predictive_reducer(1, device, deterministic)
    shape_transform = wp.array([wp.transform_identity(), wp.transform_identity()], dtype=wp.transform, device=device)
    shape_linear_velocity = wp.array([wp.vec3(1.0, 0.0, 0.0), wp.vec3(0.0)], dtype=wp.vec3, device=device)
    shape_angular_velocity = wp.zeros(2, dtype=wp.vec3, device=device)
    contact_ids = wp.full(2, -1, dtype=wp.int32, device=device)
    wp.launch(
        _replace_full_buffer_predictive_winner,
        dim=1,
        inputs=[
            reducer.get_data_struct(),
            shape_transform,
            shape_linear_velocity,
            shape_angular_velocity,
            contact_ids,
        ],
        device=device,
    )

    ids = contact_ids.numpy()
    test.assertEqual(int(ids[0]), 1)
    test.assertEqual(int(ids[1]), -1)
    exported_count, positions = _export_reducer_contacts(reducer, device)
    test.assertEqual(exported_count, 1)
    test.assertAlmostEqual(float(positions[0, 2]), 0.08, places=6)


def test_predictive_reducer_reclamation_storage_is_opt_in(test, device):
    """Avoid allocating predictive reservation storage in the default reducer."""
    reducer = GlobalContactReducer(capacity=32, device=device)
    test.assertEqual(reducer.reclaimed_contact_bits.shape[0], 0)
    test.assertEqual(reducer.reclaimed_contact_count.shape[0], 0)


def test_predictive_reducer_reclaims_ids_without_duplicates(test, device):
    """Reuse every concurrently reclaimed contact ID exactly once."""
    # Enough threads to outlast one resident wave, so pops race later reclaims.
    is_cuda = wp.get_device(device).is_cuda
    num_threads = 1 << 17 if is_cuda else 1024
    allocated_ids = wp.empty(num_threads, dtype=wp.int32, device=device)

    # Stride 1 races pops against reclaims behind their scan; stride 8 keeps
    # the pool near empty so failed pops race the few reclaims.
    for stride in (1, 8):
        capacity = num_threads // stride
        reducer = _make_predictive_reducer(capacity, device, deterministic=False)
        for trial in range(4 if is_cuda else 1):
            with test.subTest(stride=stride, trial=trial):
                reducer.clear()
                reducer.contact_count.fill_(capacity)
                allocated_ids.fill_(-2)
                wp.launch(
                    _reclaim_and_allocate_contact_ids,
                    dim=num_threads,
                    inputs=[reducer.get_data_struct(), stride, allocated_ids],
                    device=device,
                )

                # Each reclaim precedes a pop on the same thread, so none may remain.
                ids = allocated_ids.numpy()
                np.testing.assert_array_equal(np.sort(ids[ids > 0]), np.arange(1, capacity + 1, dtype=np.int32))
                test.assertEqual(int(np.count_nonzero(ids == -1)), num_threads - capacity)
                test.assertEqual(int(reducer.contact_count.numpy()[0]), capacity)
                test.assertEqual(int(np.count_nonzero(reducer.reclaimed_contact_bits.numpy())), 0)
                test.assertEqual(int(reducer.reclaimed_contact_count.numpy()[0]), 0)


class TestSpeculativeContacts(unittest.TestCase):
    """Test inexpensive speculative-candidate behavior."""


class TestSpeculativeMeshContacts(unittest.TestCase):
    """Test speculative mesh/SDF candidate generation on CUDA."""


for _name, _test in (
    ("test_speculative_candidates_are_opt_in", test_speculative_candidates_are_opt_in),
    ("test_speculative_candidates_require_approach", test_speculative_candidates_require_approach),
    ("test_speculative_candidates_require_dt", test_speculative_candidates_require_dt),
    (
        "test_speculative_gap_uses_larger_fixed_or_velocity_distance",
        test_speculative_gap_uses_larger_fixed_or_velocity_distance,
    ),
    ("test_speculative_candidates_reject_invalid_dt_override", test_speculative_candidates_reject_invalid_dt_override),
    ("test_speculative_candidates_reject_invalid_gap_max", test_speculative_candidates_reject_invalid_gap_max),
    ("test_speculative_candidates_reject_common_motion", test_speculative_candidates_reject_common_motion),
    ("test_speculative_candidates_preserve_physical_geometry", test_speculative_candidates_preserve_physical_geometry),
    ("test_speculative_candidates_include_angular_motion", test_speculative_candidates_include_angular_motion),
    ("test_speculative_cone_reaches_infinite_plane", test_speculative_cone_reaches_infinite_plane),
    ("test_speculative_plane_proxy_adds_gap_once", test_speculative_plane_proxy_adds_gap_once),
    (
        "test_stationary_contacts_match_non_speculative_pipeline",
        test_stationary_contacts_match_non_speculative_pipeline,
    ),
    ("test_speculative_contacts_prevent_dynamic_tunneling", test_speculative_contacts_prevent_dynamic_tunneling),
    (
        "test_adaptive_collision_schedule_prevents_capsule_tunneling",
        test_adaptive_collision_schedule_prevents_capsule_tunneling,
    ),
    (
        "test_adaptive_collision_schedule_reacts_to_acceleration",
        test_adaptive_collision_schedule_reacts_to_acceleration,
    ),
    (
        "test_adaptive_collision_schedule_limits_refresh_interval",
        test_adaptive_collision_schedule_limits_refresh_interval,
    ),
    (
        "test_adaptive_collision_schedule_rejects_unsupported_inputs",
        test_adaptive_collision_schedule_rejects_unsupported_inputs,
    ),
    ("test_speculative_narrow_phase_launch", test_speculative_narrow_phase_launch),
    (
        "test_speculative_narrow_phase_rejects_hydroelastic",
        test_speculative_narrow_phase_rejects_hydroelastic,
    ),
    (
        "test_speculative_narrow_phase_rejects_unmarked_custom_writer",
        test_speculative_narrow_phase_rejects_unmarked_custom_writer,
    ),
    (
        "test_speculative_pipeline_rejects_hydroelastic_before_sdf_construction",
        test_speculative_pipeline_rejects_hydroelastic_before_sdf_construction,
    ),
    (
        "test_speculative_pipeline_allows_missing_explicit_pairs",
        test_speculative_pipeline_allows_missing_explicit_pairs,
    ),
    (
        "test_predictive_reducer_reclamation_storage_is_opt_in",
        test_predictive_reducer_reclamation_storage_is_opt_in,
    ),
    (
        "test_speculative_buffered_axial_contacts_use_predictive_manifold",
        test_speculative_buffered_axial_contacts_use_predictive_manifold,
    ),
    (
        "test_predictive_reducer_reclaims_ids_without_duplicates",
        test_predictive_reducer_reclaims_ids_without_duplicates,
    ),
):
    add_function_test(TestSpeculativeContacts, _name, _test, devices=get_test_devices())

for _deterministic in (False, True):
    _suffix = "deterministic" if _deterministic else "fast"
    add_function_test(
        TestSpeculativeContacts,
        f"test_predictive_reducer_reuses_regular_contact_{_suffix}",
        test_predictive_reducer_reuses_regular_contact,
        devices=get_test_devices(),
        deterministic=_deterministic,
    )
    add_function_test(
        TestSpeculativeContacts,
        f"test_speculative_buffered_reducer_uses_one_based_ids_{_suffix}",
        test_speculative_buffered_reducer_uses_one_based_ids,
        devices=get_test_devices(),
        deterministic=_deterministic,
    )
    add_function_test(
        TestSpeculativeContacts,
        f"test_predictive_reducer_reclaims_replaced_reservation_{_suffix}",
        test_predictive_reducer_reclaims_replaced_reservation,
        devices=get_test_devices(),
        deterministic=_deterministic,
    )
    add_function_test(
        TestSpeculativeContacts,
        f"test_predictive_reducer_retains_rotating_leading_contact_{_suffix}",
        test_predictive_reducer_retains_rotating_leading_contact,
        devices=get_test_devices(),
        deterministic=_deterministic,
    )
    add_function_test(
        TestSpeculativeContacts,
        f"test_predictive_reducer_retains_clearance_manifold_{_suffix}",
        test_predictive_reducer_retains_clearance_manifold,
        devices=get_test_devices(),
        deterministic=_deterministic,
    )
    add_function_test(
        TestSpeculativeContacts,
        f"test_predictive_reducer_retains_clearance_manifold_under_contention_{_suffix}",
        test_predictive_reducer_retains_clearance_manifold_under_contention,
        devices=get_cuda_test_devices(),
        deterministic=_deterministic,
    )
    add_function_test(
        TestSpeculativeContacts,
        f"test_predictive_reducer_preserves_winners_with_small_buffer_{_suffix}",
        test_predictive_reducer_preserves_winners_with_small_buffer,
        devices=get_test_devices(),
        deterministic=_deterministic,
    )
    add_function_test(
        TestSpeculativeContacts,
        f"test_predictive_reducer_restores_winner_when_buffer_is_full_{_suffix}",
        test_predictive_reducer_restores_winner_when_buffer_is_full,
        devices=get_test_devices(),
        deterministic=_deterministic,
    )

add_function_test(
    TestSpeculativeContacts,
    "test_adaptive_collision_schedule_external_capture",
    test_adaptive_collision_schedule_prevents_capsule_tunneling,
    devices=get_cuda_test_devices(),
    external_capture=True,
)

add_function_test(
    TestSpeculativeMeshContacts,
    "test_speculative_axial_shapes_reach_triangle_mesh",
    test_speculative_axial_shapes_reach_triangle_mesh,
    devices=get_test_devices(),
)
add_function_test(
    TestSpeculativeMeshContacts,
    "test_speculative_mesh_sdf_candidates",
    test_speculative_mesh_sdf_candidates,
    devices=get_cuda_test_devices(),
)
add_function_test(
    TestSpeculativeMeshContacts,
    "test_speculative_mesh_sweep_rejects_flyby",
    test_speculative_mesh_sweep_rejects_flyby,
    devices=get_test_devices(),
)
add_function_test(
    TestSpeculativeMeshContacts,
    "test_speculative_mesh_sweep_preserves_scaled_bvh_contacts",
    test_speculative_mesh_sweep_preserves_scaled_bvh_contacts,
    devices=["cpu"],
)
add_function_test(
    TestSpeculativeMeshContacts,
    "test_speculative_mesh_sweep_keeps_opening_clear",
    test_speculative_mesh_sweep_keeps_opening_clear,
    devices=get_test_devices(),
)
add_function_test(
    TestSpeculativeMeshContacts,
    "test_speculative_mesh_sweep_ignores_shape_order",
    test_speculative_mesh_sweep_ignores_shape_order,
    devices=get_test_devices(),
)
add_function_test(
    TestSpeculativeMeshContacts,
    "test_speculative_mesh_sweep_preserves_baked_sdf",
    test_speculative_mesh_sweep_keeps_opening_clear,
    devices=get_cuda_test_devices(),
    field="baked",
)
add_function_test(
    TestSpeculativeMeshContacts,
    "test_speculative_mesh_sweep_preserves_custom_sdf",
    test_speculative_mesh_sweep_keeps_opening_clear,
    devices=get_cuda_test_devices(),
    field="custom",
)
add_function_test(
    TestSpeculativeMeshContacts,
    "test_speculative_mesh_sdf_manifold_is_bounded",
    test_speculative_mesh_sdf_manifold_is_bounded,
    devices=get_cuda_test_devices(),
)
add_function_test(
    TestSpeculativeMeshContacts,
    "test_speculative_mesh_sdf_retains_rotating_leading_feature",
    test_speculative_mesh_sdf_retains_rotating_leading_feature,
    devices=get_cuda_test_devices(),
)
add_function_test(
    TestSpeculativeMeshContacts,
    "test_scheduled_mesh_sdf_retains_rotating_leading_feature",
    test_speculative_mesh_sdf_retains_rotating_leading_feature,
    devices=get_cuda_test_devices(),
    scheduled=True,
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
