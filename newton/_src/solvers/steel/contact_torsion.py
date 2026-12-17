# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Bounded, local-only spin resistance with an explicit per-shape effective radius.

Only shapes with a positive ``steel:min_torsional_patch_radius`` and a torsional friction mode get torsion. This diagnostic adds one angular
row per coherent contact group, not one full torque budget per witness. With
point friction a group is a coplanar cluster of one exact shape pair, and every
member carries its own tangent pair. With persistent friction patches a group is
one patch region: its budget is the region's pooled normal load times the
undivided friction coefficient, and only the anchor rows that exist consume the
shared sliding budget. Normal rows stay independent in both cases. It uses the
same articulated response and bilateral projection as existing dense rows. All
state is rebuilt per step; there is no anchor or elastic orientation memory.
Host grouping precludes graphs and throughput use.
"""

import warnings
from dataclasses import dataclass

import numpy as np
import warp as wp

from ...exceptions import NewtonWarning
from ...geometry import GeoType
from ...sim.enums import FRICTION_TORSIONAL_BIT
from .kernels import (
    _CONTACT_END_GAP_SLOP,
    PGS_CONSTRAINT_TYPE_CONTACT,
    PGS_CONSTRAINT_TYPE_FRICTION,
    PGS_CONSTRAINT_TYPE_TORSION,
    WARP_DETERMINISM_OFF,
)

# SolverSteel rejects models with ``requires_grad``, so no kernel needs an adjoint.
wp.set_module_options({"enable_backward": False, **WARP_DETERMINISM_OFF})

_TOUCH_TOLERANCE = 1.0e-5
_NORMAL_COSINE = 0.999
_MAX_GROUP_CONTACTS = 4096

# Entry of the solver's row-overflow warning flags that the torsion rows use.
_TORSION_WARNING = 4

# Normal rows store their spin-row index in the membership array. A spin row
# has no parent membership, so its otherwise-unused cell records admission.
# Both host and device preparation reset every cell to -1 each step.
_TORSION_SPIN_RETIRED = -2
_SUPPORTED_TYPES = (
    GeoType.SPHERE,
    GeoType.BOX,
    GeoType.CAPSULE,
    GeoType.CYLINDER,
    GeoType.CONE,
    GeoType.ELLIPSOID,
    GeoType.PLANE,
    GeoType.CONVEX_MESH,
)


def configure_contact_torsion(solver):
    """Enable contact torsion when any shape has a positive torsion radius, and validate the radii.

    A body variant row takes the radius and type of the variant shape it holds, so each row is
    checked with every variant shape it can hold.
    """
    model = solver.model
    radius_array = solver._contact_torsion_shape_radius
    radii = radius_array.numpy() if radius_array is not None else np.zeros(0, dtype=np.float32)
    if not np.all(np.isfinite(radii)) or np.any(radii < 0.0):
        raise ValueError("steel:min_torsional_patch_radius must be finite and non-negative [m]")
    # Shapes with a positive radius, and those of them with an unsupported type.
    positive = [np.flatnonzero(radii > 0.0)]
    unsupported = [positive[0][~np.isin(model.shape_type.numpy()[positive[0]], _SUPPORTED_TYPES)]]
    variant_radius = model._variant_shape_custom.get("steel:min_torsional_patch_radius")
    if radius_array is not None and variant_radius is not None:
        variant_radii = variant_radius[0].numpy()
        variant_types = model._variant_shape_geometry["shape_type"].numpy()
        for row_starts, offsets, options in model._variant_set_options():
            option_radii = variant_radii[options]
            if not np.all(np.isfinite(option_radii)) or np.any(option_radii < 0.0):
                raise ValueError("steel:min_torsional_patch_radius must be finite and non-negative [m]")
            option_positive = option_radii > 0.0
            option_unsupported = option_positive & ~np.isin(variant_types[options], _SUPPORTED_TYPES)
            positive.append((row_starts[:, None] + np.unique(offsets[option_positive])).ravel())
            unsupported.append((row_starts[:, None] + np.unique(offsets[option_unsupported])).ravel())
    positive = np.concatenate(positive)
    modes = model.shape_material_friction_mode.numpy()
    without_torsion = np.unique(positive[modes[positive] & FRICTION_TORSIONAL_BIT == 0]).tolist()
    if without_torsion:
        raise ValueError(
            "steel:min_torsional_patch_radius needs ShapeFrictionMode.SLIDING_TORSIONAL or "
            f"SLIDING_TORSIONAL_ROLLING on shapes {without_torsion}; set ShapeConfig.friction_mode, or "
            "Model.shape_material_friction_mode before constructing the solver"
        )
    enabled = len(positive) > 0
    if enabled:
        unsupported = np.unique(np.concatenate(unsupported)).tolist()
        if unsupported:
            raise ValueError(f"Contact torsion does not support the geometry of shapes {unsupported}")
    solver._contact_torsion_enabled = enabled
    solver._torsion_stats = {}
    if enabled:
        _validate_torsion_mode(solver)


def _validate_torsion_mode(solver):
    """Reject unsupported construction and runtime mode combinations."""
    if not solver.model.device.is_cuda or solver.model.requires_grad or solver._contact_warmstart:
        raise ValueError("Contact torsion requires a non-differentiable CUDA model and contact_warmstart=False")
    if solver._friction_mode != "fixed_normal":
        raise ValueError(
            f"Contact torsion requires SolverSteel(friction_mode='fixed_normal'), got {solver._friction_mode!r}"
        )


@dataclass
class _Witness:
    """Represent one dense contact normal row admitted to torsion grouping."""

    world: int
    slot: int
    shape_a: int
    shape_b: int
    body_a: int
    body_b: int
    normal: np.ndarray
    point: np.ndarray
    gap: float
    anchor: bool
    """Whether this normal row is followed by its own tangent pair."""


def _dot3(a, b):
    """Round three float32 products and sum in float64, independent of BLAS.

    Admission and grouping thresholds must use the same operation order as
    device preparation. NumPy dot can choose different reductions by platform.
    """
    x = float(np.float32(a[0] * b[0]))
    y = float(np.float32(a[1] * b[1]))
    z = float(np.float32(a[2] * b[2]))
    return np.float32((x + y) + z)


def _transform_point(pose, point):
    """Transform a body-frame witness using scalar-last quaternion storage."""
    q = pose[3:]
    cross = 2.0 * np.cross(q[:3], point)
    return point + q[3] * cross + np.cross(q[:3], cross) + pose[:3]


def _contact_groups(solver, state, contacts):
    """Group current dense witnesses without anchor or impulse history.

    Point friction clusters touching witnesses of one exact shape pair by normal
    and contact plane. Persistent patches already define the friction unit, so
    each patch region becomes one group holding every dense normal of its load
    ring, touching or not, and a region with any inadmissible member is skipped.
    """
    count = int(contacts.rigid_contact_count.numpy()[0])
    if count > contacts.rigid_contact_max:
        raise RuntimeError("Contact input overflow before contact torsion")
    if count == 0:
        return []
    stiffness = contacts.rigid_contact_stiffness
    if stiffness is not None and np.any(stiffness.numpy()[:count] > 0):
        raise ValueError("Contact torsion does not support hydroelastic contacts")
    paths = solver._contact_path.numpy()[:count]
    slots = solver._contact_slot.numpy()[:count]
    worlds = solver._contact_world.numpy()[:count]
    slots_needed = solver._contact_slots_needed.numpy()[:count]
    shape_a = contacts.rigid_contact_shape0.numpy()[:count]
    shape_b = contacts.rigid_contact_shape1.numpy()[:count]
    normals = -contacts.rigid_contact_normal.numpy()[:count]
    points_a = contacts.rigid_contact_point0.numpy()[:count]
    points_b = contacts.rigid_contact_point1.numpy()[:count]
    margins_a = contacts.rigid_contact_margin0.numpy()[:count]
    margins_b = contacts.rigid_contact_margin1.numpy()[:count]
    shape_body = solver.model.shape_body.numpy()
    shape_types = solver.model.shape_type.numpy()
    poses = state.body_q.numpy()
    row_types = solver._row_type.numpy()
    parents = solver._row_parent.numpy()
    row_counts = solver._constraint_count.numpy()
    dense_dropped = solver._row_dropped_dense.numpy()
    patches = bool(solver._friction_anchors_enabled)
    owners = solver._friction_patches.current.owner.numpy()[:count] if patches else None
    groups = {}
    rejected = set()
    radius_array = solver._contact_torsion_shape_radius
    radii = radius_array.numpy() if radius_array is not None else None
    admitted = 0
    for c in range(count):
        world, slot = int(worlds[c]), int(slots[c])
        if paths[c] != 0 or slot < 0:
            continue
        # The surviving dense rows of a world that dropped some cannot prove complete groups.
        if 0 <= world < len(dense_dropped) and dense_dropped[world] != 0:
            continue
        region = (world, int(owners[c])) if patches else None
        a, b = int(shape_a[c]), int(shape_b[c])
        if a < 0 or b < 0 or radii is None or max(radii[a], radii[b]) <= 0.0:
            rejected.add(region)
            continue
        if shape_types[a] not in _SUPPORTED_TYPES or shape_types[b] not in _SUPPORTED_TYPES:
            rejected.add(region)
            continue
        # Point friction gives every admitted normal its tangent pair. Patches give
        # tangent rows only to the selected anchors; other normals occupy one slot.
        anchor = int(slots_needed[c]) == 3
        if (
            world < 0
            or world >= len(row_counts)
            or slot >= row_counts[world]
            or slot >= row_types.shape[1]
            or row_types[world, slot] != PGS_CONSTRAINT_TYPE_CONTACT
            or (not anchor and not patches)
            or (
                anchor
                and (
                    slot + 2 >= row_counts[world]
                    or slot + 2 >= row_types.shape[1]
                    or any(
                        row_types[world, slot + k] != PGS_CONSTRAINT_TYPE_FRICTION or parents[world, slot + k] != slot
                        for k in (1, 2)
                    )
                )
            )
        ):
            rejected.add(region)
            continue
        ba, bb = int(shape_body[a]), int(shape_body[b])
        pa, pb = points_a[c].copy(), points_b[c].copy()
        if ba >= 0:
            pa = _transform_point(poses[ba], pa)
        if bb >= 0:
            pb = _transform_point(poses[bb], pb)
        pa -= margins_a[c] * normals[c]
        pb += margins_b[c] * normals[c]
        gap = float(_dot3(normals[c], pa - pb))
        if gap > _TOUCH_TOLERANCE and not patches:
            continue
        admitted += 1
        if admitted > _MAX_GROUP_CONTACTS:
            raise RuntimeError("Contact torsion host grouping capacity exceeded; refusing dropped work")
        witness = _Witness(world, slot, a, b, ba, bb, normals[c], (pa + pb) * 0.5, gap, anchor)
        if patches:
            groups.setdefault(region, []).append(witness)
            continue
        clusters = groups.setdefault((world, a, b, ba, bb), [])
        for cluster in clusters:
            if all(
                _dot3(witness.normal, other.normal) >= _NORMAL_COSINE
                and abs(_dot3(witness.normal, witness.point - other.point)) <= _TOUCH_TOLERANCE
                for other in cluster
            ):
                cluster.append(witness)
                break
        else:
            clusters.append([witness])
    if not patches:
        return [cluster for clusters in groups.values() for cluster in clusters]
    regions = [group for region, group in groups.items() if region not in rejected]
    for group in regions:
        # The pooled load walks the normal-parent ring; the budget is only exact
        # when that ring and this group hold the same rows.
        members = {witness.slot for witness in group}
        if any(int(parents[witness.world, witness.slot]) not in members for witness in group):
            raise RuntimeError("Persistent friction patch load ring does not match its contact torsion group")
    return regions


def _group_budget(solver, group, row_mu):
    """Return the undivided Coulomb coefficient, anchor witnesses and touching witnesses of a group.

    Point friction gives every member the full coefficient on its own tangent
    pair. Persistent patches divide the coefficient on each anchor's tangent pair
    by the number of anchors that received rows, so the region's budget is that
    coefficient multiplied back. Returns None when the group cannot carry spin.
    """
    anchors = [witness for witness in group if witness.anchor]
    touching = [witness for witness in group if witness.gap <= _TOUCH_TOLERANCE]
    if not anchors or not touching:
        return None
    coefficient = float(row_mu[group[0].world, anchors[0].slot + 1])
    if solver._friction_anchors_enabled:
        coefficient *= len(anchors)
    if coefficient <= 0:
        return None
    return coefficient, anchors, touching


def validate_torsion_step(solver):
    """Reject incompatible runtime state before any solver stage consumes it."""
    _validate_torsion_mode(solver)
    if wp.get_stream(solver.model.device).is_capturing:
        device = getattr(solver, "_device_torsion", None)
        if device is None:
            raise RuntimeError("Contact torsion graph capture requires contact_torsion_device=True")


@wp.kernel
def _prepare_velocity_torsion_rows(
    count: wp.array[int],
    capacity: int,
    row_type: wp.array2d[int],
    group: wp.array2d[int],
    phi: wp.array2d[float],
    target: wp.array2d[float],
    position_velocity: wp.array[float],
    dof_count: wp.array[int],
    dof_indices: wp.array2d[int],
    jacobian: wp.array3d[float],
    dt: float,
    rhs: wp.array2d[float],
):
    """Conclude speculative spin admission without discarding touching support."""
    tid = wp.tid()
    world = tid // capacity
    spin = tid % capacity
    if spin >= count[world] or row_type[world, spin] != PGS_CONSTRAINT_TYPE_TORSION:
        return
    touching = bool(False)
    for row in range(count[world]):
        if row_type[world, row] == PGS_CONSTRAINT_TYPE_CONTACT and group[world, row] == spin:
            speed = float(0.0)
            for dof in range(dof_count[world]):
                global_dof = dof_indices[world, dof]
                if global_dof >= 0:
                    speed += jacobian[world, row, dof] * position_velocity[global_dof]
            end_gap = phi[world, row] + dt * (speed - target[world, row])
            # Retain touching support through rebound, with the existing end-gap
            # slop as the initial touching tolerance. Otherwise require contact
            # by the position end. Final normal load still bounds all traction.
            if phi[world, row] <= _CONTACT_END_GAP_SLOP or end_gap <= _CONTACT_END_GAP_SLOP:
                touching = True
    # The angular row has no positional spring: retain prescribed angular
    # target motion but not position-solve contact correction or restitution.
    rhs[world, spin] = -target[world, spin]
    # Keep the undivided coefficient: still-loaded normal rows retain sliding
    # friction even when separated support retires the additional spin row.
    group[world, spin] = -1 if touching else _TORSION_SPIN_RETIRED
    # Do not zero lambda here. The coupled sweep must apply Y * (new - old)
    # to refund position-phase spin and tangential impulses coherently.


def prepare_torsion_velocity_pass(solver, dt):
    """Conclude touching eligibility and angular RHS for the unbiased pass.

    Keep accumulated impulses and their velocity response from the position
    solve. Each velocity sweep then recomputes the shared sliding/spin bound
    from its final normal load and applies every impulse delta once. Initially
    touching rows retain admission through rebound, using end-gap slop as the
    initial touching tolerance. Final normal load remains authoritative, even
    within this tolerance. Unreached groups refund carried spin.
    """
    wp.launch(
        _prepare_velocity_torsion_rows,
        dim=solver._world_count * solver._articulation_constraint_max,
        inputs=[
            solver._constraint_count,
            solver._articulation_constraint_max,
            solver._row_type,
            solver._contact_torsion_group,
            solver._phi,
            solver._target_velocity,
            solver._v_out_snap,
            solver._world_dof_count,
            solver._world_dof_indices,
            solver._J_world,
            dt,
        ],
        outputs=[solver._rhs_unbiased],
        device=solver.model.device,
    )


def prepare_torsion_rows(solver, state, augmented_state, contacts):
    """Append current touching-group angular rows before H-inverse/J response."""
    validate_torsion_step(solver)
    if getattr(solver, "_device_torsion", None) is not None:
        solver._device_torsion.prepare(state, augmented_state, contacts)
        return
    solver._torsion_stats = {"rows": 0, "groups": []}
    if contacts is None:
        return
    groups = _contact_groups(solver, state, contacts)
    if not groups:
        return
    count = solver._constraint_count.numpy()
    membership = np.full(solver._contact_torsion_group.shape, -1, dtype=np.int32)
    fields = {
        key: getattr(solver, f"_{key}").numpy()
        for key in ("row_type", "row_parent", "row_mu", "phi", "target_velocity", "row_rebound_velocity")
    }
    jacobians = {size: array.numpy() for size, array in solver._J_by_size.items()}
    body_joint = solver._body_to_joint.numpy()
    body_art = solver._body_to_articulation.numpy()
    ancestor = solver.model.joint_ancestor.numpy()
    qd_start = solver.model.joint_qd_start.numpy()
    art_start = solver._articulation_dof_start.numpy()
    art_size = solver._articulation_response_dof_count.numpy()
    art_group = solver._art_group_idx.numpy()
    motions = augmented_state._joint_S_s.numpy()
    prescribed = solver._prescribed_articulation.numpy()
    body_velocities = augmented_state._body_v_s.numpy()
    shape_radius = solver._contact_torsion_shape_radius.numpy()
    row_radius = solver._torsion_row_radius.numpy()
    requested = count.copy()
    for group in groups:
        world = group[0].world
        budget = _group_budget(solver, group, fields["row_mu"])
        if budget is None:
            continue
        coefficient, anchors, touching = budget
        lead = touching[0]
        requested[world] += 1
        row = int(count[world])
        if row >= solver._articulation_constraint_max:
            continue
        count[world] += 1
        for field in fields.values():
            field[world, row] = 0
        fields["row_type"][world, row] = PGS_CONSTRAINT_TYPE_TORSION
        fields["row_parent"][world, row] = lead.slot
        # The sweep reads the group's coefficient from its own row; anchor tangent
        # rows carry it divided by the anchor count under persistent patches.
        fields["row_mu"][world, row] = coefficient
        # A patch can span shape pairs; it takes the largest radius, as one pair takes the larger of its two.
        radius = float(max(max(shape_radius[w.shape_a], shape_radius[w.shape_b]) for w in group))
        row_radius[world, row] = radius
        for witness in group:
            membership[world, witness.slot] = row
        normal = lead.normal
        for body, sign in ((lead.body_a, 1.0), (lead.body_b, -1.0)):
            if body < 0:
                continue
            art = int(body_art[body])
            if art < 0:
                continue
            if prescribed[art]:
                fields["target_velocity"][world, row] -= sign * _dot3(normal, body_velocities[body, 3:])
                continue
            size, index = int(art_size[art]), int(art_group[art])
            joint = int(body_joint[body])
            while joint >= 0:
                for global_dof in range(int(qd_start[joint]), int(qd_start[joint + 1])):
                    local = global_dof - int(art_start[art])
                    if 0 <= local < size:
                        jacobians[size][index, row, local] += sign * _dot3(normal, motions[global_dof, 3:])
                joint = int(ancestor[joint])
        solver._torsion_stats["groups"].append(
            {
                "world": int(world),
                "row": row,
                "normal_rows": [w.slot for w in group],
                "anchor_rows": [w.slot for w in anchors],
                "shape_pair": [lead.shape_a, lead.shape_b],
                "effective_radius_m": radius,
                "mu": coefficient,
                "gap_max_m": max(w.gap for w in touching),
            }
        )
    solver._torsion_stats["rows"] = len(solver._torsion_stats["groups"])
    _flag_torsion_overflow(solver, requested, count)
    # The row watermarks read the slot counter as the world's requested rows.
    solver._slot_counter.assign(np.maximum(solver._slot_counter.numpy(), requested))
    if not solver._torsion_stats["rows"]:
        return
    for name, values in fields.items():
        getattr(solver, f"_{name}").assign(values)
    solver._torsion_row_radius.assign(row_radius)
    for size, values in jacobians.items():
        solver._J_by_size[size].assign(values)
    solver._constraint_count.assign(count)
    solver._contact_torsion_group.assign(membership)


def _flag_torsion_overflow(solver, requested, count):
    """Flag the worlds whose torsion groups did not all get a row, and warn once as the device path does."""
    overflowed = np.flatnonzero(requested > count)
    if not overflowed.size:
        return
    overflow = solver.constraint_overflow.numpy()
    overflow[overflowed] = True
    # Global articulations are solved in world 0's rows.
    if overflowed[0] == 0 and solver._has_responding_global:
        overflow[-1] = True
    solver.constraint_overflow.assign(overflow)
    emitted = solver._row_overflow_warning_emitted.numpy()
    if not solver._warn_constraint_overflow or emitted[_TORSION_WARNING]:
        return
    emitted[_TORSION_WARNING] = 1
    solver._row_overflow_warning_emitted.assign(emitted)
    world = int(overflowed[0])
    warnings.warn(
        f"Steel contact torsion row overflow in world {world}: requested {int(requested[world])} rows, "
        f"limit {solver._articulation_constraint_max}; dropped {int(requested[world] - count[world])} torsion rows. "
        "Increase articulation_constraint_max.",
        NewtonWarning,
        stacklevel=5,
    )


def torque_links_shared_bytes(max_constraints):
    """Return the shared-memory footprint [B] of :func:`torque_links_source`'s two lists, each padded to 4 bytes."""
    return 2 * ((max_constraints * (2 if max_constraints <= 32767 else 4) + 3) // 4 * 4)


def torque_links_source(max_constraints):
    """Return the once-per-launch build of the torsion row lists the sweep walks.

    Defines ``torsion_head``, the first torsion row, and two shared arrays: for a torsion row,
    ``s_torsion_next`` is the next torsion row and ``s_torsion_first`` its first member contact row;
    for a member, ``s_torsion_next`` is the next member. Every list ascends, so the sweep visits rows
    in the order of a full scan.
    """
    index_type = "short" if max_constraints <= 32767 else "int"
    return f"""
    __shared__ {index_type} s_torsion_next[{max_constraints}];
    __shared__ {index_type} s_torsion_first[{max_constraints}];
    int torsion_head = -1;
    if (contact_rows) {{
        if (lane == 0) {{
            for (int n = m_dense - 1; n >= 0; --n) {{
                if (world_row_type.data[off_dense + n] != {PGS_CONSTRAINT_TYPE_TORSION}) continue;
                s_torsion_next[n] = torsion_head;
                s_torsion_first[n] = -1;
                torsion_head = n;
            }}
            if (torsion_head >= 0) {{
                for (int n = m_dense - 1; n >= 0; --n) {{
                    if (world_row_type.data[off_dense + n] != {PGS_CONSTRAINT_TYPE_CONTACT}) continue;
                    int spin = world_torsion_group.data[off_dense + n];
                    if (spin < 0 || spin >= m_dense ||
                        world_row_type.data[off_dense + spin] != {PGS_CONSTRAINT_TYPE_TORSION}) continue;
                    s_torsion_next[n] = s_torsion_first[spin];
                    s_torsion_first[spin] = n;
                }}
            }}
        }}
        torsion_head = __shfl_sync(0xFFFFFFFF, torsion_head, 0);
        __syncwarp();
    }}
"""


def torque_sweep_source(dofs, *, linked=False):
    """Return the coupled residual-budget angular solve inside each PGS sweep.

    ``linked`` walks the lists of :func:`torque_links_source`; otherwise every dense row is scanned
    for torsion rows and their members, in the same ascending order.
    """
    if linked:
        torsion_rows = "for (int spin = torsion_head; spin >= 0; spin = s_torsion_next[spin]) {"
        members = "for (int n = s_torsion_first[spin]; n >= 0; n = s_torsion_next[n]) {"
        non_member = ""
    else:
        torsion_rows = f"""for (int spin = 0; spin < m_dense; ++spin) {{
                if (world_row_type.data[off_dense + spin] != {PGS_CONSTRAINT_TYPE_TORSION}) continue;"""
        members = "for (int n = 0; n < m_dense; ++n) {"
        non_member = f"""world_row_type.data[off_dense + n] != {PGS_CONSTRAINT_TYPE_CONTACT} ||
                        world_torsion_group.data[off_dense + n] != spin"""
    first_skip = f"if ({non_member}) continue;" if non_member else ""
    rescale_skip = f"{non_member} ||" if non_member else ""
    lanes = [f"lane + {k * 32}" if k else "lane" for k in range((dofs + 31) // 32)]
    # The spin row's own loads do not depend on the member walk, so they are issued before it.
    row_loads = "\n".join(
        f"""                float spin_J_{k} = {d} < {dofs} ? J_world.data[jy_world_base + spin * {dofs} + {d}] : 0.0f;
                float spin_Y_{k} = {d} < {dofs} ? Y_world.data[jy_world_base + spin * {dofs} + {d}] : 0.0f;"""
        for k, d in enumerate(lanes)
    )
    spin_dot = "\n".join(
        f"                if ({d} < {dofs}) dot += spin_J_{k} * s_v[{d}];" for k, d in enumerate(lanes)
    )
    spin_update = "\n".join(
        f"                    if ({d} < {dofs}) s_v[{d}] += spin_Y_{k} * delta;" for k, d in enumerate(lanes)
    )
    return f"""
        {{
            {torsion_rows}
                float radius = torsion_row_radius.data[off_dense + spin];
                // The torsion row carries its group's undivided coefficient. Persistent
                // patches divide the anchor tangent rows' coefficient by the anchor count.
                float mu = fmaxf(world_row_mu.data[off_dense + spin], 0.0f);
{row_loads}
                float spin_rhs = rhs_bias.data[off_dense + spin];
                float spin_diag = world_diag.data[off_dense + spin];
                int spin_group = world_torsion_group.data[off_dense + spin];
                float normal_load = 0.0f;
                float sliding_used = 0.0f;
                {members}
                    {first_skip}
                    normal_load += fmaxf(s_lam_dense[n], 0.0f);
                    // Only a normal followed by its own tangent pair consumes sliding budget;
                    // under persistent patches, non-anchor normals occupy a single slot.
                    if (n + 2 < m_dense &&
                        world_row_type.data[off_dense + n + 1] == {PGS_CONSTRAINT_TYPE_FRICTION} &&
                        world_row_parent.data[off_dense + n + 1] == n &&
                        world_row_type.data[off_dense + n + 2] == {PGS_CONSTRAINT_TYPE_FRICTION} &&
                        world_row_parent.data[off_dense + n + 2] == n) {{
                        float a = s_lam_dense[n + 1], b = s_lam_dense[n + 2];
                        sliding_used += sqrtf(a * a + b * b);
                    }}
                }}
                // Normal rows have already applied their accumulated-impulse
                // update (regularized positions, unbiased velocity cleanup).
                // Use the actual final load without a second contact_w factor.
                float normal_budget = mu * normal_load;
                // Later normal-only rows can lower a patch's load after its
                // anchors have been solved. Project against the final load
                // and apply the velocity response, not just the stored impulses.
                if (sliding_used > normal_budget) {{
                    float scale = normal_budget / sliding_used;
                    sliding_used = 0.0f;
                    {members}
                        if ({rescale_skip}
                            n + 2 >= m_dense ||
                            world_row_type.data[off_dense + n + 1] != {PGS_CONSTRAINT_TYPE_FRICTION} ||
                            world_row_parent.data[off_dense + n + 1] != n ||
                            world_row_type.data[off_dense + n + 2] != {PGS_CONSTRAINT_TYPE_FRICTION} ||
                            world_row_parent.data[off_dense + n + 2] != n) continue;
                        float t1 = s_lam_dense[n + 1] * scale;
                        float t2 = s_lam_dense[n + 2] * scale;
                        float delta1 = t1 - s_lam_dense[n + 1];
                        float delta2 = t2 - s_lam_dense[n + 2];
                        // Every lane has read the tangent pair before lane 0 rescales it.
                        __syncwarp();
                        if (delta1 != 0.0f || delta2 != 0.0f) {{
                            iteration_changed = 1;
                            if (lane == 0) {{
                                s_lam_dense[n + 1] = t1;
                                s_lam_dense[n + 2] = t2;
                            }}
                            for (int d = lane; d < {dofs}; d += 32) {{
                                s_v[d] += Y_world.data[jy_world_base + (n + 1) * {dofs} + d] * delta1
                                    + Y_world.data[jy_world_base + (n + 2) * {dofs} + d] * delta2;
                            }}
                        }}
                        sliding_used += sqrtf(t1 * t1 + t2 * t2);
                        __syncwarp();
                    }}
                }}
                float bound = radius * fmaxf(normal_budget - sliding_used, 0.0f);
                if (spin_group == {_TORSION_SPIN_RETIRED}) bound = 0.0f;
                float dot = 0.0f;
{spin_dot}
                float residual = warp_sum(dot) + spin_rhs;
                float old = s_lam_dense[spin];
                float diagonal = spin_diag;
                float trial = diagonal > 0.0f ? old - omega * residual / diagonal : 0.0f;
                float next = fminf(fmaxf(trial, -bound), bound);
                float delta = next - old;
                // Every lane has read the torsion impulse before lane 0 overwrites it.
                __syncwarp();
                if (delta != 0.0f) {{
                    iteration_changed = 1;
                    if (lane == 0) s_lam_dense[spin] = next;
{spin_update}
                }}
                __syncwarp();
            }}
        }}
"""
