# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass
from functools import cache

import warp as wp

from ...geometry.sdf_planar_recovery import MeshRecoveryData, active_recovery_contact, recovery_step_depth
from ...sim import BodyFlags, JointType, ShapeFrictionMode
from ...sim.articulation import (
    eval_single_articulation_fk,
)
from ...sim.contacts import GENERATION_SENTINEL
from ..featherstone.kernels import (
    compute_link_transform,
    dense_cholesky,
    dense_index,
    jcalc_motion,
    jcalc_transform,
    spatial_cross,
    spatial_cross_dual,
    transform_spatial_inertia,
)
from ..solver import contact_friction_mode
from .friction import contact_tangent_basis
from .friction_patches import (
    WARP_DETERMINISM_OFF,
    FrictionPatches,
    free_rigid_angular_friction_coefficients,
    warmstart_dt_scale,
)

# SolverSteel rejects models with ``requires_grad``, so no kernel needs an adjoint.
wp.set_module_options({"enable_backward": False, **WARP_DETERMINISM_OFF})


# The restart tests the projected correction against the previous lookahead.
# Changing the active operator (e.g. enabling friction) starts a fresh sequence.
_MOMENTUM_AGE = "interrupted || dot < 0.0f ? 0 : previous_age + 1"
_MOMENTUM_BETA = """
    if (age < 2) return 0.0f;
    float beta = static_cast<float>(age - 1) / static_cast<float>(age + 2);
    // Anchors retain tangential traction across solves. Its common component
    // in both directions regularizes the cosine around a loaded equilibrium.
    dot += anchor_sq;
    correction_sq += anchor_sq;
    lookahead_sq += anchor_sq;
    if (correction_sq > 0.0f && lookahead_sq > 0.0f) {
        // Project the lookahead onto the last correction and back onto its direction.
        const float cosine_sq = (dot / correction_sq) * (dot / lookahead_sq);
        beta *= fminf(1.0f, cosine_sq);
    }
    // A torque impulse is measured in N m s. Limit its extrapolation by the
    // angular correction itself, independently of the linear contact impulses.
    if (beta * beta * torque_move_sq > torque_correction_sq)
        beta = sqrtf(torque_correction_sq / torque_move_sq);
    return beta;
"""


@dataclass(frozen=True)
class SweepField:
    """A lane-strided vector in the sweep's own coordinates."""

    value: str  # CUDA lvalue, indexed by i
    count: str
    capacity: int
    impulse: bool = False
    history: tuple[str, str] | None = None  # optional global previous value and lookahead
    movable: str = "true"  # stateless velocity-limit rows keep their last clamp
    torque: str = ""  # rows carrying angular impulses
    patch_rows: tuple[str, str] | None = None  # row kind at i and parent at {row}


def warp_momentum(
    enabled: bool,
    fields: list[SweepField],
    *,
    lanes: int = 32,
    iteration: str = "iteration",
    restart: str = "false",
    check_response_roundoff: bool = False,
    patch_anchors: bool = False,
) -> tuple[str, str]:
    """Emit a projected sweep's gradient restart and update its impulses and affine images together."""
    if not enabled:
        return "", ""
    declarations = ["int momentum_age = 0;"]
    anchor_load = []
    products = []
    motion = []
    updates = []
    for k, field in enumerate(fields):
        if field.history is None:
            slots = (field.capacity + lanes - 1) // lanes
            declarations.append(f"float previous_{k}[{slots}];")
            if field.impulse:
                declarations.append(f"float extrap_{k}[{slots}];")
            previous, extrap = f"previous_{k}[j]", f"extrap_{k}[j]"
        else:
            previous, extrap = field.history
        loop = f"for (int i = lane, j = 0; i < {field.count}; i += {lanes}, ++j)"
        if patch_anchors and field.patch_rows:
            kind, parent = field.patch_rows
            anchor_load.append(f"""{loop} if (({kind}) == {int(PGS_CONSTRAINT_TYPE_FRICTION)}) {{
                const int normal = {parent.format(row="i")};
                if (normal >= 0 && ({parent.format(row="normal")}) >= 0)
                    anchor_sq += {field.value} * {field.value};
            }}""")
        if field.impulse:
            torque_progress = ""
            if field.torque:
                torque_progress = f"""if ({field.torque}) {{
                    torque_correction_sq += correction * correction;
                    torque_move_sq += move * move;
                }}"""
            products.append(f"""{loop} {{
                {f"if (!({field.movable})) continue;" if field.movable != "true" else ""}
                const float move = {field.value} - {previous};
                const float correction = move - {extrap};
                dot += correction * {extrap};
                correction_sq += correction * correction;
                lookahead_sq += {extrap} * {extrap};
                {torque_progress}
            }}""")
        else:
            motion.append(f"{loop} moved |= {field.value} != {previous};")
        roundoff = ""
        if check_response_roundoff and field.impulse:
            roundoff = f"""if (beta != 0.0f && ({field.movable})) {{
                const float move = x - {previous};
                const float lost = (y - x) - beta * move;
                reapply_impulses |= (y == x && move != 0.0f) || fabsf(lost) > fabsf(move - {extrap});
            }}"""
        updates.append(f"""{loop} {{
            const float x = {field.value};
            const float y = beta != 0.0f && ({field.movable}) ? x + beta * (x - {previous}) : x;
            {roundoff}
            {previous} = x;
            {f"{extrap} = y - x;" if field.impulse else ""}
            if (beta != 0.0f) {field.value} = y;
        }}""")
    # Only a patch normal links to itself or another normal; point contacts have parent -1.
    declarations.append("float anchor_sq = 0.0f;" if anchor_load else "constexpr float anchor_sq = 0.0f;")
    seed = ""
    if anchor_load:
        seed = f"""if ({iteration} == 0) {{
            {chr(10).join(anchor_load)}
            for (int d = {lanes // 2}; d; d >>= 1)
                anchor_sq += __shfl_xor_sync(MASK, anchor_sq, d, {lanes});
        }}"""
    metrics = ["dot", "correction_sq", "lookahead_sq"]
    if any(field.torque for field in fields):
        metrics.extend(("torque_correction_sq", "torque_move_sq"))
    reductions = "\n".join(f"{name} += __shfl_xor_sync(MASK, {name}, d, {lanes});" for name in metrics)
    step = f"""
        {"bool reapply_impulses = false;" if check_response_roundoff else ""}
        float beta = 0.0f;
        {seed}
        if ({iteration} > 0) {{
            float dot = 0.0f, correction_sq = 0.0f, lookahead_sq = 0.0f;
            float torque_correction_sq = 0.0f, torque_move_sq = 0.0f;
            if (momentum_age > 1) {{
                {chr(10).join(products)}
                for (int d = {lanes // 2}; d; d >>= 1) {{ {reductions} }}
            }}
            // In a redundant system the impulses can still move in a null direction
            // after every represented velocity has reached a fixed point.
            bool moved = false;
            {chr(10).join(motion)}
            const bool interrupted = {restart} || !__any_sync(MASK, moved);
            const int previous_age = momentum_age;
            const int age = {_MOMENTUM_AGE};
            beta = [&]() {{ {_MOMENTUM_BETA} }}();
            momentum_age = age;
        }}
        {chr(10).join(updates)}
        __syncwarp(MASK);
"""
    return "\n".join(declarations), step


def _steel_module(name: str) -> wp.Module:
    """Create a Warp module for Steel kernels, outside Warp's deterministic lowering."""
    module = wp.Module(name)
    wp.set_module_options(WARP_DETERMINISM_OFF, module=module)
    return module


def offset64(index: str, stride: int | str) -> str:
    """Return the CUDA expression ``index * stride`` evaluated in 64-bit integers.

    Native kernels index per-world blocks of the dense row system (rows x DOFs) and of the
    mass matrices (DOFs x DOFs) by hand. Their totals pass 2**31 elements at large world
    counts, for example 6,477 worlds of 921 rows x 360 DOFs or 42,207 worlds of 320 rows x
    159 DOFs, where a 32-bit product wraps and reads or writes outside the buffer. Indices
    derived from this offset must stay ``long long``.

    Args:
        index: CUDA expression of the block index, such as a world or articulation group.
        stride: Elements per block, as a number or a CUDA expression.
    """
    return f"((long long)({index}) * ({stride}))"


PGS_CONSTRAINT_TYPE_CONTACT = 0
# PGS joint drive row (``drive_mode="rows"``): a bilateral row per driven DOF whose
# impulse follows the PhysX force-drive update each iteration; the velocity-only
# iterations can freeze these rows.
PGS_CONSTRAINT_TYPE_JOINT_TARGET = 1
PGS_CONSTRAINT_TYPE_FRICTION = 2
PGS_CONSTRAINT_TYPE_JOINT_LIMIT = 3
# Joint velocity-limit row: a per-DOF velocity clamp with one unilateral row per
# bound and no position bias.
PGS_CONSTRAINT_TYPE_JOINT_VELOCITY_LIMIT = 4
# Mimic row: the bilateral equality ``q_follower - coef1 * q_leader - coef0 = 0`` between
# two DOFs of one articulation, with an unbounded impulse.
PGS_CONSTRAINT_TYPE_MIMIC = 5
# Connect row: one world axis of the point coincidence of a loop-closing joint's parent
# and child anchors, or one hinge-axis alignment row of a REVOLUTE closure, with an
# unbounded impulse.
PGS_CONSTRAINT_TYPE_CONNECT = 6
# Experimental contact torsion row: one bounded angular row per contact group about the
# group normal (see ``contact_torsion.py``).
PGS_CONSTRAINT_TYPE_TORSION = 7
# Dry joint friction row: ``J = e_dof`` with a zero target velocity and no bias. The
# impulse is boxed to ``[-f dt, f dt]`` (the bound is stored in the row's ``mu``), so
# the DOF sticks until the required impulse saturates the box.
PGS_CONSTRAINT_TYPE_JOINT_FRICTION = 8
# Experimental free-rigid contact rows after the sliding pair: a rolling pair about the tangents, then a spin row about
# the normal, each present only for a positive pair coefficient [m] and bounded by that coefficient times the normal load.
PGS_CONSTRAINT_TYPE_CONTACT_ROLLING = 9
PGS_CONSTRAINT_TYPE_CONTACT_SPIN = 10
# The free-body sweep's packed row metadata keeps the row type in the low bits of ``.w`` and the signed parent row above.
MF_META_ROW_TYPE_BITS = 8
MF_META_ROW_TYPE_MASK = (1 << MF_META_ROW_TYPE_BITS) - 1

# Positive gaps below this slop [m] count as touching: it absorbs float32 residuals of
# rows that land exactly at contact.
_CONTACT_END_GAP_SLOP = wp.constant(1.0e-6)

# Warm-start history generation of a step without a contact set; no contact set has it.
CONTACT_GENERATION_NONE = wp.constant(GENERATION_SENTINEL)

# Row-slot reservation modes of the joint-row families. ATOMIC reserves from the per-world counter, so a
# family's rows land in thread-scheduling order. COUNT and WRITE run a family twice around a scan of the
# counted rows (:func:`reserve_world_row_slots`), so each element's rows land in world-element order.
ROW_SLOTS_ATOMIC = wp.constant(0)
ROW_SLOTS_COUNT = wp.constant(1)
ROW_SLOTS_WRITE = wp.constant(2)
# Slot returned by a COUNT pass; callers test the mode before using a slot.
ROW_SLOT_COUNT_PASS = wp.constant(1 << 30)
# Contact row families, in ``contact_path`` order: dense, matrix-free, propagation.
CONTACT_ROW_FAMILIES = wp.constant(3)


@wp.func
def reserve_world_rows(
    mode: int,
    world_slot_counter: wp.array[int],
    world: int,
    count: int,
    element_row_cursor: wp.array[int],
    element: int,
) -> int:
    """Reserve ``count`` consecutive rows of ``world`` for ``element`` and return the first slot."""
    if mode == ROW_SLOTS_ATOMIC:
        return wp.atomic_add(world_slot_counter, world, count)
    # One thread owns each element, so its cursor needs no atomics.
    first = element_row_cursor[element]
    element_row_cursor[element] = first + count
    if mode == ROW_SLOTS_COUNT:
        return ROW_SLOT_COUNT_PASS
    return first


@wp.func_native("""
#if defined(__CUDA_ARCH__)
    __shared__ int warp_totals[32];
    const int lane = thread & 31;
    const int warp = thread >> 5;
    const int warp_count = blockDim.x >> 5;
    const int start = world_element_start.data[world];
    const int end = world_element_start.data[world + 1];
    int slot = world_slot_counter.data[world];
    for (int base = start; base < end; base += blockDim.x) {
        const int i = base + thread;
        int element = -1;
        int count = 0;
        if (i < end) {
            element = world_elements.data[i];
            count = element_row_cursor.data[element];
        }
        int inclusive = count;
        for (int offset = 1; offset < 32; offset <<= 1) {
            const int below = __shfl_up_sync(0xFFFFFFFF, inclusive, offset);
            if (lane >= offset) inclusive += below;
        }
        if (warp_count == 1) {
            // One warp: the shuffle total carries the chunk, with no shared totals or barriers.
            if (i < end) element_row_cursor.data[element] = slot + inclusive - count;
            slot += __shfl_sync(0xFFFFFFFF, inclusive, 31);
            continue;
        }
        if (lane == 31) warp_totals[warp] = inclusive;
        __syncthreads();
        if (warp == 0) {
            int total = lane < warp_count ? warp_totals[lane] : 0;
            for (int offset = 1; offset < 32; offset <<= 1) {
                const int below = __shfl_up_sync(0xFFFFFFFF, total, offset);
                if (lane >= offset) total += below;
            }
            warp_totals[lane] = total;
        }
        __syncthreads();
        const int warp_offset = warp > 0 ? warp_totals[warp - 1] : 0;
        if (i < end) element_row_cursor.data[element] = slot + warp_offset + inclusive - count;
        slot += warp_totals[warp_count - 1];
        // Every thread reads the totals before the next chunk overwrites them.
        __syncthreads();
    }
    if (thread == 0) world_slot_counter.data[world] = slot;
#endif
""")
def _reserve_world_row_slots(
    world: int,
    thread: int,
    world_element_start: wp.array[int],
    world_elements: wp.array[int],
    world_slot_counter: wp.array[int],
    element_row_cursor: wp.array[int],
):
    """Scan one world's element row counts into first slots with one block, a block's width at a time."""


# Its own module: each launch block size compiles this kernel alone, not all of the Steel kernels.
@wp.kernel(enable_backward=False, module="unique", module_options=WARP_DETERMINISM_OFF)
def reserve_world_row_slots(
    worlds: wp.array[int],
    world_element_start: wp.array[int],
    world_elements: wp.array[int],
    # in/out
    world_slot_counter: wp.array[int],
    element_row_cursor: wp.array[int],
):
    """Turn a COUNT pass's row counts into first slots in world-element order and advance the world counters.

    Launch tiled with one block per entry of ``worlds`` and a multiple of 32 threads, at most 1024 (CUDA only).
    """
    block, thread = wp.tid()
    _reserve_world_row_slots(
        worlds[block], thread, world_element_start, world_elements, world_slot_counter, element_row_cursor
    )


@wp.kernel(enable_backward=False)
def reserve_world_row_slots_serial(
    world_element_start: wp.array[int],
    world_elements: wp.array[int],
    # in/out
    world_slot_counter: wp.array[int],
    element_row_cursor: wp.array[int],
):
    """The one-thread-per-world form of :func:`reserve_world_row_slots`, for CPU."""
    world = wp.tid()
    slot = world_slot_counter[world]
    for i in range(world_element_start[world], world_element_start[world + 1]):
        element = world_elements[i]
        count = element_row_cursor[element]
        element_row_cursor[element] = slot
        slot += count
    world_slot_counter[world] = slot


@wp.kernel
def fill_contact_family_sort_keys(
    contact_count: wp.array[int],
    contact_path: wp.array[int],
    contact_world: wp.array[int],
    segment_count: int,
    contact_max: int,
    # outputs
    keys: wp.array[int],
    values: wp.array[int],
    slot_scan_length: wp.array[int],
):
    """Key every contact by its solve world and row family; contacts without rows sort last.

    ``slot_scan_length`` gets the active contact count plus one, the sorted row counts the reservation reads.
    """
    c = wp.tid()
    if c == 0:
        slot_scan_length[0] = wp.clamp(contact_count[0], 0, contact_max) + 1
    key = segment_count
    if c < contact_count[0] and contact_path[c] >= 0:
        key = contact_world[c] * CONTACT_ROW_FAMILIES + contact_path[c]
    keys[c] = key
    values[c] = c


@wp.kernel
def find_contact_family_segments(
    keys: wp.array[int],
    sorted_contacts: wp.array[int],
    contact_slots_needed: wp.array[int],
    count: int,
    segment_count: int,
    # outputs
    segment_start: wp.array[int],
    segment_end: wp.array[int],
    sorted_slots_needed: wp.array[int],
):
    """Record each world and row family's segment of the sorted contacts and list their row counts, then a zero."""
    i = wp.tid()
    needed = int(0)
    if i < count:
        key = keys[i]
        if key < segment_count:
            needed = contact_slots_needed[sorted_contacts[i]]
            if i == 0 or keys[i - 1] != key:
                segment_start[key] = i
            if i == count - 1 or keys[i + 1] != key:
                segment_end[key] = i + 1
    sorted_slots_needed[i] = needed


@wp.kernel
def assign_world_contact_slots(
    keys: wp.array[int],
    sorted_contacts: wp.array[int],
    segment_start: wp.array[int],
    segment_end: wp.array[int],
    slot_offsets: wp.array[int],
    contact_slots_needed: wp.array[int],
    segment_count: int,
    max_constraints: int,
    mf_max_constraints: int,
    propagation_max_constraints: int,
    world_slot_counter: wp.array[int],
    mf_slot_counter: wp.array[int],
    propagation_slot_counter: wp.array[int],
    # in/out
    contact_path: wp.array[int],
    # outputs
    contact_slot: wp.array[int],
    dense_contact_world_flag: wp.array[int],
    dense_dropped_contact_rows: wp.array[int],
    mf_dropped_contact_rows: wp.array[int],
    propagation_dropped_contact_rows: wp.array[int],
    dense_first_rejected_slot: wp.array[int],
    mf_first_rejected_slot: wp.array[int],
    propagation_first_rejected_slot: wp.array[int],
):
    """Give a world's routed contacts their row slots in contact-index order, one thread per sorted contact.

    Follows the reservation rules of :func:`allocate_world_contact_slots`: a contact that does not fit is
    dropped and every later contact of its row family in that world is dropped with it.
    """
    i = wp.tid()
    key = keys[i]
    if key >= segment_count:
        return
    world = key // CONTACT_ROW_FAMILIES
    family = key - world * CONTACT_ROW_FAMILIES
    start = segment_start[key]
    c = sorted_contacts[i]
    needed = contact_slots_needed[c]
    offset = slot_offsets[i] - slot_offsets[start]
    slot = int(0)
    capacity = int(0)
    if family == 1:
        slot = mf_slot_counter[world] + offset
        capacity = mf_max_constraints
    elif family == 2:
        slot = propagation_slot_counter[world] + offset
        capacity = propagation_max_constraints
    else:
        slot = world_slot_counter[world] + offset
        capacity = max_constraints
    if slot + needed <= capacity:
        contact_slot[c] = slot
        if family == 0 and i == start:
            dense_contact_world_flag[world] = 1
        return
    contact_slot[c] = -1
    contact_path[c] = -1
    # Slots grow along the segment, so only its first dropped contact sees a slot within capacity.
    if i != start and slot > capacity:
        return
    dropped = slot_offsets[segment_end[key]] - slot_offsets[i]
    if family == 1:
        mf_first_rejected_slot[world] = wp.min(mf_first_rejected_slot[world], slot)
        mf_dropped_contact_rows[world] += dropped
    elif family == 2:
        propagation_first_rejected_slot[world] = wp.min(propagation_first_rejected_slot[world], slot)
        propagation_dropped_contact_rows[world] += dropped
    else:
        dense_first_rejected_slot[world] = wp.min(dense_first_rejected_slot[world], slot)
        dense_dropped_contact_rows[world] += dropped


@wp.kernel
def advance_world_contact_counters(
    segment_start: wp.array[int],
    segment_end: wp.array[int],
    slot_offsets: wp.array[int],
    # in/out
    world_slot_counter: wp.array[int],
    mf_slot_counter: wp.array[int],
    propagation_slot_counter: wp.array[int],
):
    """Advance each world's row-family counter past every row its contacts requested, dropped ones included."""
    key = wp.tid()
    requested = slot_offsets[segment_end[key]] - slot_offsets[segment_start[key]]
    if requested == 0:
        return
    world = key // CONTACT_ROW_FAMILIES
    family = key - world * CONTACT_ROW_FAMILIES
    if family == 1:
        mf_slot_counter[world] += requested
    elif family == 2:
        propagation_slot_counter[world] += requested
    else:
        world_slot_counter[world] += requested


# Keep launch-geometry-specific dynamics kernels out of the large general
# kernel module. Warp compiles one whole module variant per block dimension.
_KINEMATICS_KERNEL_MODULE = _steel_module(f"{__name__}.kinematics")
_INVERSE_DYNAMICS_KERNEL_MODULE = _steel_module(f"{__name__}.inverse_dynamics")
_MASS_DYNAMICS_KERNEL_MODULE = _steel_module(f"{__name__}.mass_dynamics")

# Owner of a world's dense and free-body rows in the matrix-free solve: the general
# world sweep, or one of the articulation-local solves (one articulation, one
# articulation with a free body, or that pair together with its free-body rows).
PGS_LOCAL_SOLVE_OWNER_GENERAL = 0
PGS_LOCAL_SOLVE_OWNER_SINGLE = 1
PGS_LOCAL_SOLVE_OWNER_PAIR = 2
PGS_LOCAL_SOLVE_OWNER_PAIR_RESIDUAL = 3


@wp.kernel
def local_solve_launch_gate():
    """Create a minimal graph dependency ahead of the bulk local solves."""
    pass


@wp.kernel
def compute_spatial_inertia(
    body_inertia: wp.array[wp.mat33],
    body_mass: wp.array[float],
    # outputs
    body_I_m: wp.array[wp.spatial_matrix],
):
    tid = wp.tid()
    I = body_inertia[tid]
    m = body_mass[tid]
    # fmt: off
    body_I_m[tid] = wp.spatial_matrix(
        m,   0.0, 0.0, 0.0,     0.0,     0.0,
        0.0, m,   0.0, 0.0,     0.0,     0.0,
        0.0, 0.0, m,   0.0,     0.0,     0.0,
        0.0, 0.0, 0.0, I[0, 0], I[0, 1], I[0, 2],
        0.0, 0.0, 0.0, I[1, 0], I[1, 1], I[1, 2],
        0.0, 0.0, 0.0, I[2, 0], I[2, 1], I[2, 2],
    )
    # fmt: on


@wp.kernel
def compute_com_transforms(
    body_com: wp.array[wp.vec3],
    # outputs
    body_X_com: wp.array[wp.transform],
):
    tid = wp.tid()
    com = body_com[tid]
    body_X_com[tid] = wp.transform(com, wp.quat_identity())


@wp.kernel
def mask_passive_spring_stiffness(
    joint_stiffness: wp.array[float],
    spring_dof_mask: wp.array[wp.int32],
    # outputs
    spring_stiffness: wp.array[float],
):
    dof = wp.tid()
    if spring_dof_mask[dof] != 0:
        spring_stiffness[dof] = joint_stiffness[dof]
    else:
        spring_stiffness[dof] = 0.0


@wp.kernel
def compute_effective_joint_armature(
    joint_armature: wp.array[float],
    kinematic_dof_mask: wp.array[wp.int32],
    # outputs
    armature_effective: wp.array[float],
):
    dof = wp.tid()
    # Kinematic DOFs take a large armature so the factorization ignores their dynamics.
    if kinematic_dof_mask[dof] != 0:
        armature_effective[dof] = 1.0e10
    else:
        armature_effective[dof] = joint_armature[dof]


@wp.kernel
def gather_group_armature(
    group_to_art: wp.array[wp.int32],
    articulation_dof_start: wp.array[wp.int32],
    articulation_dof_count: wp.array[wp.int32],
    armature_effective: wp.array[float],
    # outputs
    group_armature: wp.array2d[float],
):
    group, column = wp.tid()
    art = group_to_art[group]
    value = float(0.0)
    if column < articulation_dof_count[art]:
        value = armature_effective[articulation_dof_start[art] + column]
    group_armature[group, column] = value


@wp.kernel
def flag_invalid_joint_friction(
    joint_friction: wp.array[float],
    friction_dof_supported: wp.array[wp.int32],
    friction_dof_world: wp.array[wp.int32],
    # outputs
    joint_friction_invalid: wp.array[wp.bool],
):
    dof = wp.tid()
    friction = joint_friction[dof]
    if not wp.isfinite(friction) or friction < 0.0 or (friction > 0.0 and friction_dof_supported[dof] == 0):
        joint_friction_invalid[friction_dof_world[dof]] = True


@wp.kernel
def prescale_joint_velocity_limits(
    articulation_start: wp.array[int],
    articulation_joint_end: wp.array[int],
    joint_type: wp.array[int],
    joint_child: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_dof_dim: wp.array2d[int],
    joint_velocity_limit: wp.array[float],
    body_flags: wp.array[wp.int32],
    drive_slot: wp.array[int],
    skip_driven: int,
    articulation_active: wp.array[int],
    joint_qd: wp.array[float],
):
    """PhysX-style pre-solve joint velocity scaling.

    PhysX computes a single ratio per articulation from maxJointVelocity and
    applies that ratio to all articulation DOFs before building link velocities.
    This is separate from the velocity-limit constraint rows solved later.

    ``skip_driven != 0`` (``fuse_joint_velocity_limits``) excludes DOFs with a drive
    row (``drive_slot[dof] >= 0``) from the ratio and the scaling: the fused clamp
    limits them inside the solve. With ``skip_driven == 0`` ``drive_slot`` is not read.
    """
    art = wp.tid()
    if articulation_active[art] == 0:
        return
    joint_start = articulation_start[art]
    joint_end = articulation_joint_end[art]

    ratio = float(1.0)
    for j in range(joint_start, joint_end):
        if (body_flags[joint_child[j]] & BodyFlags.KINEMATIC) != 0:
            continue
        jtype = joint_type[j]
        if jtype != JointType.PRISMATIC and jtype != JointType.REVOLUTE and jtype != JointType.D6:
            continue

        lin_count = joint_dof_dim[j, 0]
        ang_count = joint_dof_dim[j, 1]
        axis_count = lin_count + ang_count
        qd_start = joint_qd_start[j]

        for axis in range(axis_count):
            dof = qd_start + axis
            if skip_driven != 0:
                if drive_slot[dof] >= 0:
                    continue
            limit = joint_velocity_limit[dof]
            qd_abs = wp.abs(joint_qd[dof])
            if limit > 0.0 and wp.isfinite(limit) and qd_abs > 0.0:
                scale = limit / qd_abs
                if scale < ratio:
                    ratio = scale

    if ratio >= 1.0:
        return

    for j in range(joint_start, joint_end):
        if (body_flags[joint_child[j]] & BodyFlags.KINEMATIC) != 0:
            continue
        jtype = joint_type[j]
        if jtype != JointType.PRISMATIC and jtype != JointType.REVOLUTE and jtype != JointType.D6:
            continue

        lin_count = joint_dof_dim[j, 0]
        ang_count = joint_dof_dim[j, 1]
        axis_count = lin_count + ang_count
        qd_start = joint_qd_start[j]

        for axis in range(axis_count):
            dof = qd_start + axis
            if skip_driven != 0:
                if drive_slot[dof] >= 0:
                    continue
            joint_qd[dof] = joint_qd[dof] * ratio


@wp.func
def transform_com_inertia_terms(t: wp.transform, mass: float, inertia_com: wp.mat33):
    """Rotate COM inertia and shift its angular block to the solve origin."""
    rotation = wp.quat_to_matrix(wp.transform_get_rotation(t))
    com = wp.transform_get_translation(t)
    com_cross = wp.skew(com)
    inertia_origin = rotation * inertia_com * wp.transpose(rotation) - mass * com_cross * com_cross
    return com, inertia_origin


@wp.func
def assemble_com_spatial_inertia(mass: float, com: wp.vec3, inertia_origin: wp.mat33):
    """Assemble a solve-frame spatial inertia from compact COM terms."""
    mass_com_cross = mass * wp.skew(com)
    # fmt: off
    return wp.spatial_matrix(
        mass, 0.0,  0.0,  -mass_com_cross[0, 0], -mass_com_cross[0, 1], -mass_com_cross[0, 2],
        0.0,  mass, 0.0,  -mass_com_cross[1, 0], -mass_com_cross[1, 1], -mass_com_cross[1, 2],
        0.0,  0.0,  mass, -mass_com_cross[2, 0], -mass_com_cross[2, 1], -mass_com_cross[2, 2],
        mass_com_cross[0, 0], mass_com_cross[0, 1], mass_com_cross[0, 2],
        inertia_origin[0, 0], inertia_origin[0, 1], inertia_origin[0, 2],
        mass_com_cross[1, 0], mass_com_cross[1, 1], mass_com_cross[1, 2],
        inertia_origin[1, 0], inertia_origin[1, 1], inertia_origin[1, 2],
        mass_com_cross[2, 0], mass_com_cross[2, 1], mass_com_cross[2, 2],
        inertia_origin[2, 0], inertia_origin[2, 1], inertia_origin[2, 2],
    )
    # fmt: on


@wp.func
def mul_com_spatial_inertia(mass: float, com: wp.vec3, inertia_origin: wp.mat33, velocity: wp.spatial_vector):
    """Multiply a solve-frame twist by a COM-centered rigid-body inertia."""
    linear = wp.spatial_top(velocity)
    angular = wp.spatial_bottom(velocity)
    return wp.spatial_vector(
        mass * (linear - wp.cross(com, angular)),
        mass * wp.cross(com, linear) + inertia_origin * angular,
    )


# computes joint space forces/torques in tau
@wp.func
def jcalc_tau(
    type: int,
    joint_S_s: wp.array[wp.spatial_vector],
    joint_f: wp.array[float],
    joint_q: wp.array[float],
    joint_qd: wp.array[float],
    joint_stiffness: wp.array[float],
    joint_rest_q: wp.array[float],
    joint_damping: wp.array[float],
    coord_start: int,
    dof_start: int,
    lin_axis_count: int,
    ang_axis_count: int,
    body_f_s: wp.spatial_vector,
    add_existing_tau: int,
    # outputs
    tau: wp.array[float],
):
    if type == JointType.BALL:
        for i in range(3):
            j = dof_start + i
            # Passive damping enters the RHS and the positive damping adds to the
            # implicit mass diagonal; a ball joint has no passive spring.
            value = -wp.dot(joint_S_s[j], body_f_s) + joint_f[j] - joint_damping[j] * joint_qd[j]
            if add_existing_tau != 0:
                value += tau[j]
            tau[j] = value

        return

    if type == JointType.FREE or type == JointType.DISTANCE:
        for i in range(6):
            S_s = joint_S_s[dof_start + i]
            value = -wp.dot(S_s, body_f_s) + joint_f[dof_start + i]
            if add_existing_tau != 0:
                value += tau[dof_start + i]
            tau[dof_start + i] = value

        return

    if type == JointType.PRISMATIC or type == JointType.REVOLUTE or type == JointType.D6:
        axis_count = lin_axis_count + ang_axis_count

        for i in range(axis_count):
            j = dof_start + i
            S_s = joint_S_s[j]
            # Passive forces enter the RHS; positive damping also adds its velocity
            # derivative to the mass diagonal. Spring rest positions use coordinate indices.
            passive_f = joint_stiffness[j] * (joint_rest_q[coord_start + i] - joint_q[coord_start + i])
            passive_f -= joint_damping[j] * joint_qd[j]
            # total torque / force on the joint (drive forces handled via augmented mass)
            value = -wp.dot(S_s, body_f_s) + joint_f[j] + passive_f
            if add_existing_tau != 0:
                value += tau[j]
            tau[j] = value

        return


@wp.func
def jcalc_integrate(
    type: int,
    child: int,
    body_com: wp.array[wp.vec3],
    X_cj: wp.transform,
    joint_q: wp.array[float],
    joint_qd: wp.array[float],
    joint_qdd: wp.array[float],
    coord_start: int,
    dof_start: int,
    lin_axis_count: int,
    ang_axis_count: int,
    dt: float,
    angular_damping: float,
    linear_damping: float,
    parent: int,
    # outputs
    joint_q_new: wp.array[float],
    joint_qd_new: wp.array[float],
):
    if type == JointType.FIXED:
        return

    # prismatic / revolute
    if type == JointType.PRISMATIC or type == JointType.REVOLUTE:
        qdd = joint_qdd[dof_start]
        qd = joint_qd[dof_start]
        q = joint_q[coord_start]

        qd_new = qd + qdd * dt
        q_new = q + qd_new * dt

        joint_qd_new[dof_start] = qd_new
        joint_q_new[coord_start] = q_new

        return

    # ball
    if type == JointType.BALL:
        m_j = wp.vec3(joint_qdd[dof_start + 0], joint_qdd[dof_start + 1], joint_qdd[dof_start + 2])
        w_j = wp.vec3(joint_qd[dof_start + 0], joint_qd[dof_start + 1], joint_qd[dof_start + 2])

        r_j = wp.quat(
            joint_q[coord_start + 0], joint_q[coord_start + 1], joint_q[coord_start + 2], joint_q[coord_start + 3]
        )

        # symplectic Euler
        w_j_new = w_j + m_j * dt

        drdt_j = wp.quat(w_j_new, 0.0) * r_j * 0.5

        # new orientation (normalized)
        r_j_new = wp.normalize(r_j + drdt_j * dt)

        # update joint coords
        joint_q_new[coord_start + 0] = r_j_new[0]
        joint_q_new[coord_start + 1] = r_j_new[1]
        joint_q_new[coord_start + 2] = r_j_new[2]
        joint_q_new[coord_start + 3] = r_j_new[3]

        # update joint vel
        joint_qd_new[dof_start + 0] = w_j_new[0]
        joint_qd_new[dof_start + 1] = w_j_new[1]
        joint_qd_new[dof_start + 2] = w_j_new[2]

        return

    if type == JointType.FREE or type == JointType.DISTANCE:
        a_s = wp.vec3(joint_qdd[dof_start + 0], joint_qdd[dof_start + 1], joint_qdd[dof_start + 2])
        m_s = wp.vec3(joint_qdd[dof_start + 3], joint_qdd[dof_start + 4], joint_qdd[dof_start + 5])

        v_com = wp.vec3(joint_qd[dof_start + 0], joint_qd[dof_start + 1], joint_qd[dof_start + 2])
        w_s = wp.vec3(joint_qd[dof_start + 3], joint_qd[dof_start + 4], joint_qd[dof_start + 5])

        # symplectic Euler. joint_qdd's linear rows give the acceleration of the articulation-frame
        # origin, a point fixed in the root body, so its velocity also changes by transport as the
        # body rotates: that is the omega x v term. SolverFeatherstone performs the same conversion
        # explicitly (a_com = a + alpha x x_com + omega x v_com); omitting it leaves the free base
        # short by a term proportional to the spin. The same term must appear in the velocity
        # predictor and be removed by the velocity-to-acceleration conversion (see
        # apply_free_root_transport_to_predictor / remove_free_root_transport_from_qdd), or
        # constraint rows are built against a velocity this integration never realizes.
        w_prev = w_s
        w_s = w_s + m_s * dt
        if parent < 0:
            v_com = v_com + (a_s + wp.cross(w_prev, v_com)) * dt
        else:
            # A descendant free joint's coordinate is a RELATIVE twist in the parent anchor
            # frame; the root transport rule above is not derived for it, so integrate
            # component-wise until the parent-frame transport is.
            v_com = v_com + a_s * dt
        w_s_integrate = w_s

        p_s = wp.vec3(joint_q[coord_start + 0], joint_q[coord_start + 1], joint_q[coord_start + 2])

        r_s = wp.quat(
            joint_q[coord_start + 3], joint_q[coord_start + 4], joint_q[coord_start + 5], joint_q[coord_start + 6]
        )
        # (p_s, r_s) track the child ANCHOR frame, so the lever to the COM must go through the
        # child anchor transform: with a non-identity X_cj the COM does not sit at
        # body_com[child] in anchor coordinates.
        r_ac = wp.transform_point(wp.transform_inverse(X_cj), body_com[child])

        drdt_s = wp.quat(w_s_integrate, 0.0) * r_s * 0.5
        r_s_new = wp.normalize(r_s + drdt_s * dt)

        if parent < 0:
            # Reconstruct the root anchor from the integrated COM instead of
            # advancing it with the linearized lever velocity: the COM is the
            # point whose velocity the coordinate stores, so integrate it
            # directly and place the anchor at x_com - R_new * r_ac.  A
            # force-free COM then stays stationary to roundoff, where the
            # linearized form (p += (v - w x R_old*r_ac) * dt) has
            # O(omega^2 * |r_ac| * dt^2) local error, which accumulates into
            # first-order global drift.
            # SolverFeatherstone integrates body poses around the COM the
            # same way.
            x_com_new = p_s + wp.quat_rotate(r_s, r_ac) + v_com * dt
            p_s_new = x_com_new - wp.quat_rotate(r_s_new, r_ac)
        else:
            # Descendant free joints keep the linearized relative update until
            # the moving-parent-frame transport is derived.
            dpdt_s = v_com - wp.cross(w_s_integrate, wp.quat_rotate(r_s, r_ac))
            p_s_new = p_s + dpdt_s * dt

        if parent < 0:
            # Clamped at 0 like PhysX, so a damping beyond 1 / dt stops the body.
            w_s = w_s * wp.max(1.0 - angular_damping * dt, 0.0)
            v_com = v_com * wp.max(1.0 - linear_damping * dt, 0.0)

        # update transform
        joint_q_new[coord_start + 0] = p_s_new[0]
        joint_q_new[coord_start + 1] = p_s_new[1]
        joint_q_new[coord_start + 2] = p_s_new[2]

        joint_q_new[coord_start + 3] = r_s_new[0]
        joint_q_new[coord_start + 4] = r_s_new[1]
        joint_q_new[coord_start + 5] = r_s_new[2]
        joint_q_new[coord_start + 6] = r_s_new[3]

        joint_qd_new[dof_start + 0] = v_com[0]
        joint_qd_new[dof_start + 1] = v_com[1]
        joint_qd_new[dof_start + 2] = v_com[2]
        joint_qd_new[dof_start + 3] = w_s[0]
        joint_qd_new[dof_start + 4] = w_s[1]
        joint_qd_new[dof_start + 5] = w_s[2]

        return

    # other joint types (compound, universal, D6)
    if type == JointType.D6:
        axis_count = lin_axis_count + ang_axis_count

        for i in range(axis_count):
            qdd = joint_qdd[dof_start + i]
            qd = joint_qd[dof_start + i]
            q = joint_q[coord_start + i]

            qd_new = qd + qdd * dt
            q_new = q + qd_new * dt

            joint_qd_new[dof_start + i] = qd_new
            joint_q_new[coord_start + i] = q_new

        return


@wp.func
def compute_link_kinematics_values(
    parent: int,
    child: int,
    parent_v_s: wp.spatial_vector,
    parent_a_s: wp.spatial_vector,
    origin: wp.vec3,
    is_root: bool,
    type: int,
    q_start: int,
    qd_start: int,
    lin_axis_count: int,
    ang_axis_count: int,
    X_pj: wp.transform,
    joint_q: wp.array[float],
    joint_qd: wp.array[float],
    joint_axis: wp.array[wp.vec3],
    body_q: wp.array[wp.transform],
    body_q_com: wp.array[wp.transform],
    # outputs
    joint_S_s: wp.array[wp.spatial_vector],
    body_v_s: wp.array[wp.spatial_vector],
    body_a_s: wp.array[wp.spatial_vector],
):
    """Propagate a link's velocity and acceleration across its joint, with the joint's model data passed by value.

    ``is_root`` marks the articulation's first joint. The per-articulation and shared-layout kernels both call this.
    """
    # parent anchor frame in world space
    X_wpj = X_pj
    if parent >= 0:
        X_wp = body_q[parent]
        X_wpj = X_wp * X_wpj
    X_wpj_local = wp.transform(
        wp.transform_get_translation(X_wpj) - origin,
        wp.transform_get_rotation(X_wpj),
    )

    # compute motion subspace and velocity across the joint (also stores S_s to global memory)
    X_sc = X_wpj_local
    free_like = type == JointType.FREE or type == JointType.DISTANCE
    if free_like:
        # A FREE/DISTANCE ``joint_qd`` is the child-COM twist in the parent anchor frame, so its
        # rotation columns pivot about the child COM. For an articulation's root that point is the
        # solve origin; for any other FREE joint (a second root, or one below a body) it is not, and
        # pivoting about the origin would read the linear coordinate as the velocity of the origin.
        # The articulation's root joint's child COM is the origin: skip its load.
        pivot = wp.vec3()
        if not is_root:
            pivot = wp.transform_get_translation(body_q_com[child]) - origin
        X_sc = wp.transform(pivot, wp.transform_get_rotation(X_wpj_local))
    v_j_s, c_app_s = jcalc_motion(
        type,
        joint_axis,
        joint_q,
        lin_axis_count,
        ang_axis_count,
        X_sc,
        joint_qd,
        q_start,
        qd_start,
        joint_S_s,
    )
    if free_like and parent >= 0:
        # The rotation columns pivot about the child COM, which moves through the parent frame
        # with the relative linear velocity: their apparent derivative is (v_rel x w_rel, 0), as
        # for a D6 joint with linear axes before angular ones. A world-parented FREE joint leaves
        # this term to the transport that jcalc_integrate and the free-root kernels apply instead.
        rotation = wp.transform_get_rotation(X_wpj_local)
        v_rel = wp.quat_rotate(
            rotation, wp.vec3(joint_qd[qd_start + 0], joint_qd[qd_start + 1], joint_qd[qd_start + 2])
        )
        w_rel = wp.quat_rotate(
            rotation, wp.vec3(joint_qd[qd_start + 3], joint_qd[qd_start + 4], joint_qd[qd_start + 5])
        )
        c_app_s = wp.spatial_vector(wp.cross(v_rel, w_rel), wp.vec3())

    # body velocity, acceleration
    v_s = parent_v_s + v_j_s
    a_s = parent_a_s + spatial_cross(v_s, v_j_s) + c_app_s

    body_v_s[child] = v_s
    body_a_s[child] = a_s
    return v_s, a_s


@wp.func
def compute_link_kinematics(
    i: int,
    parent: int,
    child: int,
    parent_v_s: wp.spatial_vector,
    parent_a_s: wp.spatial_vector,
    origin: wp.vec3,
    root_joint: int,
    joint_type: wp.array[int],
    joint_q_start: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_q: wp.array[float],
    joint_qd: wp.array[float],
    joint_axis: wp.array[wp.vec3],
    joint_dof_dim: wp.array2d[int],
    body_q: wp.array[wp.transform],
    body_q_com: wp.array[wp.transform],
    joint_X_p: wp.array[wp.transform],
    # outputs
    joint_S_s: wp.array[wp.spatial_vector],
    body_v_s: wp.array[wp.spatial_vector],
    body_a_s: wp.array[wp.spatial_vector],
):
    """:func:`compute_link_kinematics_values` with joint ``i``'s model data read from the model arrays."""
    return compute_link_kinematics_values(
        parent,
        child,
        parent_v_s,
        parent_a_s,
        origin,
        i == root_joint,
        joint_type[i],
        joint_q_start[i],
        joint_qd_start[i],
        joint_dof_dim[i, 0],
        joint_dof_dim[i, 1],
        joint_X_p[i],
        joint_q,
        joint_qd,
        joint_axis,
        body_q,
        body_q_com,
        joint_S_s,
        body_v_s,
        body_a_s,
    )


@wp.func
def write_body_dynamics(
    body: int,
    origin: wp.vec3,
    gravity: wp.vec3,
    X_sm: wp.transform,
    mass: float,
    inertia: wp.mat33,
    v_s: wp.spatial_vector,
    a_s: wp.spatial_vector,
    write_body_inertia: int,
    write_body_inertia_terms: int,
    body_I_s: wp.array[wp.spatial_matrix],
    body_inertia_terms: wp.array2d[float],
    body_f_s: wp.array[wp.spatial_vector],
):
    """Form a body's spatial inertia, inertia terms and bias wrench in the solve frame centred at ``origin``.

    The fused FK/ID kernel calls this inside its per-joint loop and :func:`finalize_body_dynamics`
    one body per thread, so the two paths share one arithmetic.
    """
    X_sm_local = wp.transform(
        wp.transform_get_translation(X_sm) - origin,
        wp.transform_get_rotation(X_sm),
    )
    # gravity and external forces (expressed in frame aligned with s but centered at body mass)
    f_g = mass * gravity
    com, inertia_origin = transform_com_inertia_terms(X_sm_local, mass, inertia)
    f_g_s = wp.spatial_vector(f_g, wp.cross(com, f_g))

    if write_body_inertia != 0:
        body_I_s[body] = assemble_com_spatial_inertia(mass, com, inertia_origin)
    if write_body_inertia_terms != 0:
        body_inertia_terms[body, 0] = com[0]
        body_inertia_terms[body, 1] = com[1]
        body_inertia_terms[body, 2] = com[2]
        for row in range(3):
            for col in range(3):
                body_inertia_terms[body, 3 + 3 * row + col] = inertia_origin[row, col]

    # The root's linear inertial wrench is NOT spurious: the solve frame is centred on a material
    # point of the root body, so that point accelerates as the body rotates and this term is what
    # carries it. SolverFeatherstone keeps it and conserves momentum; zeroing it here leaked
    # momentum on every rotating multi-link articulation.
    coriolis = spatial_cross_dual(v_s, mul_com_spatial_inertia(mass, com, inertia_origin, v_s))
    f_b_s = mul_com_spatial_inertia(mass, com, inertia_origin, a_s) + coriolis
    body_f_s[body] = f_b_s - f_g_s


@wp.func
def compute_link_velocity_values(
    parent: int,
    child: int,
    parent_v_s: wp.spatial_vector,
    parent_a_s: wp.spatial_vector,
    origin: wp.vec3,
    is_root: bool,
    gravity: wp.vec3,
    type: int,
    q_start: int,
    qd_start: int,
    lin_axis_count: int,
    ang_axis_count: int,
    X_pj: wp.transform,
    mass: float,
    inertia: wp.mat33,
    write_body_inertia: int,
    write_body_inertia_terms: int,
    joint_q: wp.array[float],
    joint_qd: wp.array[float],
    joint_axis: wp.array[wp.vec3],
    body_q: wp.array[wp.transform],
    body_q_com: wp.array[wp.transform],
    # outputs
    joint_S_s: wp.array[wp.spatial_vector],
    body_I_s: wp.array[wp.spatial_matrix],
    body_inertia_terms: wp.array2d[float],
    body_v_s: wp.array[wp.spatial_vector],
    body_f_s: wp.array[wp.spatial_vector],
    body_a_s: wp.array[wp.spatial_vector],
):
    """:func:`compute_link_kinematics_values`, then :func:`write_body_dynamics` with mass and inertia by value."""
    v_s, a_s = compute_link_kinematics_values(
        parent,
        child,
        parent_v_s,
        parent_a_s,
        origin,
        is_root,
        type,
        q_start,
        qd_start,
        lin_axis_count,
        ang_axis_count,
        X_pj,
        joint_q,
        joint_qd,
        joint_axis,
        body_q,
        body_q_com,
        joint_S_s,
        body_v_s,
        body_a_s,
    )
    write_body_dynamics(
        child,
        origin,
        gravity,
        body_q_com[child],
        mass,
        inertia,
        v_s,
        a_s,
        write_body_inertia,
        write_body_inertia_terms,
        body_I_s,
        body_inertia_terms,
        body_f_s,
    )
    return v_s, a_s


@wp.func
def compute_link_velocity(
    i: int,
    parent: int,
    child: int,
    parent_v_s: wp.spatial_vector,
    parent_a_s: wp.spatial_vector,
    origin: wp.vec3,
    root_joint: int,
    gravity: wp.vec3,
    joint_type: wp.array[int],
    joint_q_start: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_q: wp.array[float],
    joint_qd: wp.array[float],
    joint_axis: wp.array[wp.vec3],
    joint_dof_dim: wp.array2d[int],
    body_mass: wp.array[float],
    body_inertia: wp.array[wp.mat33],
    write_body_inertia: int,
    write_body_inertia_terms: int,
    body_q: wp.array[wp.transform],
    body_q_com: wp.array[wp.transform],
    joint_X_p: wp.array[wp.transform],
    # outputs
    joint_S_s: wp.array[wp.spatial_vector],
    body_I_s: wp.array[wp.spatial_matrix],
    body_inertia_terms: wp.array2d[float],
    body_v_s: wp.array[wp.spatial_vector],
    body_f_s: wp.array[wp.spatial_vector],
    body_a_s: wp.array[wp.spatial_vector],
):
    """:func:`compute_link_velocity_values` with joint ``i``'s and its child's model data read from the model arrays."""
    return compute_link_velocity_values(
        parent,
        child,
        parent_v_s,
        parent_a_s,
        origin,
        i == root_joint,
        gravity,
        joint_type[i],
        joint_q_start[i],
        joint_qd_start[i],
        joint_dof_dim[i, 0],
        joint_dof_dim[i, 1],
        joint_X_p[i],
        body_mass[child],
        body_inertia[child],
        write_body_inertia,
        write_body_inertia_terms,
        joint_q,
        joint_qd,
        joint_axis,
        body_q,
        body_q_com,
        joint_S_s,
        body_I_s,
        body_inertia_terms,
        body_v_s,
        body_f_s,
        body_a_s,
    )


@wp.kernel(module=_KINEMATICS_KERNEL_MODULE, enable_backward=False)
def eval_rigid_fk_id(
    articulation_start: wp.array[int],
    articulation_joint_end: wp.array[int],
    joint_type: wp.array[int],
    joint_parent: wp.array[int],
    joint_child: wp.array[int],
    joint_q_start: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_q: wp.array[float],
    joint_qd: wp.array[float],
    joint_X_p: wp.array[wp.transform],
    joint_X_c: wp.array[wp.transform],
    body_X_com: wp.array[wp.transform],
    joint_axis: wp.array[wp.vec3],
    joint_dof_dim: wp.array2d[int],
    body_com: wp.array[wp.vec3],
    body_mass: wp.array[float],
    body_inertia: wp.array[wp.mat33],
    is_free_rigid: wp.array[int],
    materialize_all_body_inertia: int,
    materialize_body_inertia_terms: int,
    body_world: wp.array[int],
    gravity: wp.array[wp.vec3],
    articulation_active: wp.array[int],
    # outputs
    body_q: wp.array[wp.transform],
    body_q_com: wp.array[wp.transform],
    articulation_origin: wp.array[wp.vec3],
    joint_S_s: wp.array[wp.spatial_vector],
    body_I_s: wp.array[wp.spatial_matrix],
    body_inertia_terms: wp.array2d[float],
    body_v_s: wp.array[wp.spatial_vector],
    body_f_s: wp.array[wp.spatial_vector],
    body_a_s: wp.array[wp.spatial_vector],
):
    """Evaluate articulation poses and the inverse-dynamics bias wrenches in one serial pass.

    The solver runs :func:`eval_rigid_fk_kinematics` and :func:`finalize_body_dynamics` instead, and the
    parallel tree has kernels of its own over :func:`compute_link_velocity`; this fused kernel remains the
    bitwise reference the split is tested against.
    """
    index = wp.tid()
    if articulation_active[index] == 0:
        return
    start = articulation_start[index]
    end = articulation_joint_end[index]

    for i in range(start, end):
        compute_link_transform(
            i,
            joint_type,
            joint_parent,
            joint_child,
            joint_q_start,
            joint_qd_start,
            joint_q,
            joint_X_p,
            joint_X_c,
            body_X_com,
            joint_axis,
            joint_dof_dim,
            body_q,
            body_q_com,
        )

    origin = wp.vec3()
    if start < articulation_start[index + 1]:
        root_body = joint_child[start]
        if root_body >= 0:
            origin = wp.transform_point(body_q[root_body], body_com[root_body])
    articulation_origin[index] = origin

    write_body_inertia = materialize_all_body_inertia
    if is_free_rigid[index] != 0:
        write_body_inertia = 1
    cached_child = int(-1)
    cached_v_s = wp.spatial_vector()
    cached_a_s = wp.spatial_vector()
    for i in range(start, end):
        parent = joint_parent[i]
        child = joint_child[i]
        gravity_s = gravity[body_world[child]]
        parent_v_s = wp.spatial_vector()
        parent_a_s = wp.spatial_vector()
        if parent >= 0:
            if parent == cached_child:
                parent_v_s = cached_v_s
                parent_a_s = cached_a_s
            else:
                parent_v_s = body_v_s[parent]
                parent_a_s = body_a_s[parent]
        cached_v_s, cached_a_s = compute_link_velocity(
            i,
            parent,
            child,
            parent_v_s,
            parent_a_s,
            origin,
            start,
            gravity_s,
            joint_type,
            joint_q_start,
            joint_qd_start,
            joint_q,
            joint_qd,
            joint_axis,
            joint_dof_dim,
            body_mass,
            body_inertia,
            write_body_inertia,
            materialize_body_inertia_terms,
            body_q,
            body_q_com,
            joint_X_p,
            joint_S_s,
            body_I_s,
            body_inertia_terms,
            body_v_s,
            body_f_s,
            body_a_s,
        )
        cached_child = child


@wp.kernel(module=_KINEMATICS_KERNEL_MODULE, enable_backward=False)
def eval_rigid_fk_kinematics(
    articulation_start: wp.array[int],
    articulation_joint_end: wp.array[int],
    joint_type: wp.array[int],
    joint_parent: wp.array[int],
    joint_child: wp.array[int],
    joint_q_start: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_q: wp.array[float],
    joint_qd: wp.array[float],
    joint_X_p: wp.array[wp.transform],
    joint_X_c: wp.array[wp.transform],
    body_X_com: wp.array[wp.transform],
    joint_axis: wp.array[wp.vec3],
    joint_dof_dim: wp.array2d[int],
    body_com: wp.array[wp.vec3],
    articulation_active: wp.array[int],
    reuse_valid: wp.array[int],
    # outputs
    body_q: wp.array[wp.transform],
    body_q_com: wp.array[wp.transform],
    articulation_origin: wp.array[wp.vec3],
    joint_S_s: wp.array[wp.spatial_vector],
    body_v_s: wp.array[wp.spatial_vector],
    body_a_s: wp.array[wp.spatial_vector],
    valid_out: wp.array[int],
):
    """Propagate articulation poses, motion subspaces, velocities and accelerations.

    The serial part of :func:`eval_rigid_fk_id`; :func:`finalize_body_dynamics` forms the
    per-body inertias and bias wrenches from these results in parallel. An articulation whose
    ``reuse_valid`` entry is set keeps its stored results; every computed articulation sets its
    ``valid_out`` entry.
    """
    index = wp.tid()
    if articulation_active[index] == 0:
        return
    if reuse_valid[index] != 0:
        return
    start = articulation_start[index]
    end = articulation_joint_end[index]

    for i in range(start, end):
        compute_link_transform(
            i,
            joint_type,
            joint_parent,
            joint_child,
            joint_q_start,
            joint_qd_start,
            joint_q,
            joint_X_p,
            joint_X_c,
            body_X_com,
            joint_axis,
            joint_dof_dim,
            body_q,
            body_q_com,
        )

    origin = wp.vec3()
    if start < articulation_start[index + 1]:
        root_body = joint_child[start]
        if root_body >= 0:
            origin = wp.transform_point(body_q[root_body], body_com[root_body])
    articulation_origin[index] = origin

    cached_child = int(-1)
    cached_v_s = wp.spatial_vector()
    cached_a_s = wp.spatial_vector()
    for i in range(start, end):
        parent = joint_parent[i]
        child = joint_child[i]
        parent_v_s = wp.spatial_vector()
        parent_a_s = wp.spatial_vector()
        if parent >= 0:
            if parent == cached_child:
                parent_v_s = cached_v_s
                parent_a_s = cached_a_s
            else:
                parent_v_s = body_v_s[parent]
                parent_a_s = body_a_s[parent]
        cached_v_s, cached_a_s = compute_link_kinematics(
            i,
            parent,
            child,
            parent_v_s,
            parent_a_s,
            origin,
            start,
            joint_type,
            joint_q_start,
            joint_qd_start,
            joint_q,
            joint_qd,
            joint_axis,
            joint_dof_dim,
            body_q,
            body_q_com,
            joint_X_p,
            joint_S_s,
            body_v_s,
            body_a_s,
        )
        cached_child = child
    valid_out[index] = 1


@wp.func
def compute_link_transform_at(
    type: int,
    parent: int,
    child: int,
    q_start: int,
    qd_start: int,
    lin_axis_count: int,
    ang_axis_count: int,
    parent_frame: int,
    child_frame: int,
    com_frame: int,
    joint_q: wp.array[float],
    joint_X_p: wp.array[wp.transform],
    joint_X_c: wp.array[wp.transform],
    body_X_com: wp.array[wp.transform],
    joint_axis: wp.array[wp.vec3],
    # outputs
    body_q: wp.array[wp.transform],
    body_q_com: wp.array[wp.transform],
):
    """:func:`compute_link_transform` with the joint's layout passed by value and its frames read at given indices.

    The statements follow :func:`compute_link_transform` so that the compiler contracts the same products into
    fused multiply-adds; passing the frames by value instead changes results by up to one ulp.
    """
    X_pj = joint_X_p[parent_frame]
    X_cj = joint_X_c[child_frame]
    X_wpj = X_pj
    if parent >= 0:
        X_wp = body_q[parent]
        X_wpj = X_wp * X_wpj
    X_j = jcalc_transform(type, joint_axis, qd_start, lin_axis_count, ang_axis_count, joint_q, q_start)
    X_wcj = X_wpj * X_j
    X_wc = X_wcj * wp.transform_inverse(X_cj)
    X_cm = body_X_com[com_frame]
    X_sm = X_wc * X_cm
    body_q[child] = X_wc
    body_q_com[child] = X_sm


@wp.func
def shared_joint_frame_index(k: int, joint_base: int, source_joint: int):
    """Return the parent-frame index of template joint ``k``: the copy's own root frame, else the source's joint ``k``."""
    if k == 0:
        return joint_base
    return source_joint + k


@wp.func
def same_float_bits(a: float, b: float):
    """Whether two floats are bitwise equal; a NaN compares unequal, and so does ``-0.0`` to ``0.0``."""
    if a != b:
        return False
    if a != 0.0:
        return True
    return wp.copysign(1.0, a) == wp.copysign(1.0, b)


@wp.func
def same_transform_bits(a: wp.transform, b: wp.transform):
    same = True
    for i in range(7):
        if not same_float_bits(a[i], b[i]):
            same = False
    return same


@wp.kernel(module=_KINEMATICS_KERNEL_MODULE, enable_backward=False)
def find_shared_model_mismatch(
    joint_count: int,
    body_count: int,
    articulation_joint_base: wp.array[int],
    articulation_body_base: wp.array[int],
    joint_X_p: wp.array[wp.transform],
    joint_X_c: wp.array[wp.transform],
    body_X_com: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    body_mass: wp.array[float],
    body_inertia: wp.array[wp.mat33],
    # outputs
    mismatch: wp.array[int],
):
    """Flag any joint frame or body inertial datum of an articulation that differs bitwise from articulation 0's.

    Thread ``(a, k)`` compares joint ``k`` and body ``k`` of articulation ``a``; the root joint's parent
    frame, which places each copy, is not compared.
    """
    a, k = wp.tid()
    differs = False
    if k < joint_count:
        own = articulation_joint_base[a] + k
        first = articulation_joint_base[0] + k
        if k > 0 and not same_transform_bits(joint_X_p[own], joint_X_p[first]):
            differs = True
        if not same_transform_bits(joint_X_c[own], joint_X_c[first]):
            differs = True
    if k < body_count:
        own = articulation_body_base[a] + k
        first = articulation_body_base[0] + k
        if not same_transform_bits(body_X_com[own], body_X_com[first]):
            differs = True
        for i in range(3):
            if not same_float_bits(body_com[own][i], body_com[first][i]):
                differs = True
            for j in range(3):
                if not same_float_bits(body_inertia[own][i, j], body_inertia[first][i, j]):
                    differs = True
        if not same_float_bits(body_mass[own], body_mass[first]):
            differs = True
    if differs:
        mismatch[0] = 1


@wp.kernel(module=_KINEMATICS_KERNEL_MODULE, enable_backward=False)
def select_shared_model_sources(
    articulation_joint_base: wp.array[int],
    articulation_body_base: wp.array[int],
    mismatch: wp.array[int],
    # outputs
    source_joint_base: wp.array[int],
    source_body_base: wp.array[int],
):
    """Point every articulation at articulation 0's model data, or at its own once any copy differs."""
    a = wp.tid()
    if mismatch[0] == 0:
        source_joint_base[a] = articulation_joint_base[0]
        source_body_base[a] = articulation_body_base[0]
    else:
        source_joint_base[a] = articulation_joint_base[a]
        source_body_base[a] = articulation_body_base[a]


@wp.kernel(module=_KINEMATICS_KERNEL_MODULE, enable_backward=False)
def eval_rigid_fk_kinematics_shared(
    template_joint_count: int,
    articulation_body_base: wp.array[int],
    articulation_q_base: wp.array[int],
    articulation_qd_base: wp.array[int],
    articulation_joint_base: wp.array[int],
    source_joint_base: wp.array[int],
    source_body_base: wp.array[int],
    t_joint_type: wp.array[int],
    t_joint_parent: wp.array[int],
    t_joint_child: wp.array[int],
    t_joint_q_start: wp.array[int],
    t_joint_qd_start: wp.array[int],
    joint_q: wp.array[float],
    joint_qd: wp.array[float],
    joint_X_p: wp.array[wp.transform],
    joint_X_c: wp.array[wp.transform],
    body_X_com: wp.array[wp.transform],
    joint_axis: wp.array[wp.vec3],
    t_joint_dof_dim: wp.array2d[int],
    body_com: wp.array[wp.vec3],
    articulation_active: wp.array[int],
    reuse_valid: wp.array[int],
    # outputs
    body_q: wp.array[wp.transform],
    body_q_com: wp.array[wp.transform],
    articulation_origin: wp.array[wp.vec3],
    joint_S_s: wp.array[wp.spatial_vector],
    body_v_s: wp.array[wp.spatial_vector],
    body_a_s: wp.array[wp.spatial_vector],
    valid_out: wp.array[int],
):
    """:func:`eval_rigid_fk_kinematics` for articulations that all share one layout.

    The layout (joint types, parents, children, coordinate and DOF offsets) is the template's, ``t_*``
    arrays indexed by the joint's position in its articulation. Joint, body, coordinate and DOF indices
    of articulation ``a`` are the template's plus ``articulation_{joint,body,q,qd}_base[a]``. Joint frames
    and body COM frames are read at ``source_{joint,body}_base[a]`` plus the template index: articulation
    0's while every copy matches it, so the threads of a warp read one address, else the articulation's
    own. The root joint's parent frame and the joint axes are always the articulation's own. Same results
    as :func:`eval_rigid_fk_kinematics` bit for bit.
    """
    index = wp.tid()
    if articulation_active[index] == 0:
        return
    if reuse_valid[index] != 0:
        return
    body_base = articulation_body_base[index]
    q_base = articulation_q_base[index]
    qd_base = articulation_qd_base[index]
    joint_base = articulation_joint_base[index]
    source_joint = source_joint_base[index]
    source_body = source_body_base[index]

    for k in range(template_joint_count):
        p = t_joint_parent[k]
        parent = int(-1)
        if p >= 0:
            parent = p + body_base
        tc = t_joint_child[k]
        compute_link_transform_at(
            t_joint_type[k],
            parent,
            tc + body_base,
            t_joint_q_start[k] + q_base,
            t_joint_qd_start[k] + qd_base,
            t_joint_dof_dim[k, 0],
            t_joint_dof_dim[k, 1],
            shared_joint_frame_index(k, joint_base, source_joint),
            source_joint + k,
            source_body + tc,
            joint_q,
            joint_X_p,
            joint_X_c,
            body_X_com,
            joint_axis,
            body_q,
            body_q_com,
        )

    origin = wp.vec3()
    if template_joint_count > 0:
        root = t_joint_child[0]
        origin = wp.transform_point(body_q[root + body_base], body_com[source_body + root])
    articulation_origin[index] = origin

    cached_child = int(-1)
    cached_v_s = wp.spatial_vector()
    cached_a_s = wp.spatial_vector()
    for k in range(template_joint_count):
        p = t_joint_parent[k]
        parent = int(-1)
        if p >= 0:
            parent = p + body_base
        child = t_joint_child[k] + body_base
        parent_v_s = wp.spatial_vector()
        parent_a_s = wp.spatial_vector()
        if parent >= 0:
            if parent == cached_child:
                parent_v_s = cached_v_s
                parent_a_s = cached_a_s
            else:
                parent_v_s = body_v_s[parent]
                parent_a_s = body_a_s[parent]
        cached_v_s, cached_a_s = compute_link_kinematics_values(
            parent,
            child,
            parent_v_s,
            parent_a_s,
            origin,
            k == 0,
            t_joint_type[k],
            t_joint_q_start[k] + q_base,
            t_joint_qd_start[k] + qd_base,
            t_joint_dof_dim[k, 0],
            t_joint_dof_dim[k, 1],
            joint_X_p[shared_joint_frame_index(k, joint_base, source_joint)],
            joint_q,
            joint_qd,
            joint_axis,
            body_q,
            body_q_com,
            joint_S_s,
            body_v_s,
            body_a_s,
        )
        cached_child = child
    valid_out[index] = 1


@wp.kernel(module=_KINEMATICS_KERNEL_MODULE, enable_backward=False)
def eval_body_relative_poses(
    articulation_start: wp.array[int],
    articulation_joint_end: wp.array[int],
    body_to_articulation: wp.array[int],
    joint_type: wp.array[int],
    joint_parent: wp.array[int],
    joint_child: wp.array[int],
    joint_q_start: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_q: wp.array[float],
    joint_X_p: wp.array[wp.transform],
    joint_X_c: wp.array[wp.transform],
    joint_axis: wp.array[wp.vec3],
    joint_dof_dim: wp.array2d[int],
    body_q: wp.array[wp.transform],
    joint_order: wp.array[int],
    # outputs
    body_rel_t: wp.array[wp.vec3],
    articulation_ref_t: wp.array[wp.vec3],
    joint_pivot_rel_t: wp.array[wp.vec3],
):
    """Compose each articulation's body positions relative to a reference point of its root joint.

    ``body_rel_t[b]`` is body ``b``'s origin measured from ``articulation_ref_t[art]`` [m], in world
    orientation. The forward kinematics composes world poses, so a body far from the world origin
    carries the float32 rounding of its world position (about ``|x| * 6e-8`` per composition), and
    the difference of two nearby points, such as a loop closure's gap, inherits it in full.
    Composing from the reference keeps those differences at the precision of the articulation's
    own size. The reference is near a point the model or state holds exactly: for a root joint to
    the world, its parent frame origin moved by the joint's own translation (``joint_X_p`` for a
    fixed or hinged base, the free joint's position for a floating base), rounded once, with the
    rounding residual kept in the offsets; for a root joint to a body outside the tree, that
    body's position. World anchors and other articulations' bodies then subtract it without
    rounding a far-away position. Rotations do not depend on the world position, so the chain
    takes them from ``body_q`` and only the translations are stored. ``joint_pivot_rel_t[j]`` is
    the point joint ``j``'s rotation axes pass through, after its own translation, measured the
    same way. Joints run in ``joint_order``, which puts each articulation's root joint first and a
    parent's joint before its children's. One thread per articulation.
    """
    art = wp.tid()
    start = articulation_start[art]
    end = articulation_joint_end[art]
    if start >= end:
        return
    # The articulation's root joint in the parent-first order: usually its first joint.
    seed = joint_order[start]
    root_parent = joint_parent[seed]
    X_j = jcalc_transform(
        joint_type[seed],
        joint_axis,
        joint_qd_start[seed],
        joint_dof_dim[seed, 0],
        joint_dof_dim[seed, 1],
        joint_q,
        joint_q_start[seed],
    )
    X_pj = joint_X_p[seed]
    X_cinv = wp.transform_inverse(joint_X_c[seed])
    if root_parent < 0:
        frame_t = wp.transform_get_translation(X_pj)
        move_t = wp.quat_rotate(wp.transform_get_rotation(X_pj), wp.transform_get_translation(X_j))
        ref_t = frame_t + move_t
        # Two-sum: frame_t + move_t == ref_t + residual exactly, so a small joint translation that the
        # rounded reference loses far from the origin stays in the offsets.
        move_rounded = ref_t - frame_t
        residual = (frame_t - (ref_t - move_rounded)) + (move_t - move_rounded)
        pivot_rel = residual
        # The root body's offset from the reference: the residual plus the child-frame lever, rotated by the
        # parent frame and joint.
        root_rel = residual + wp.quat_rotate(
            wp.transform_get_rotation(X_pj) * wp.transform_get_rotation(X_j), wp.transform_get_translation(X_cinv)
        )
    else:
        X_parent = body_q[root_parent]
        ref_t = wp.transform_get_translation(X_parent)
        R_parent = wp.transform_get_rotation(X_parent)
        pivot_rel = wp.quat_rotate(R_parent, wp.transform_point(X_pj, wp.transform_get_translation(X_j)))
        root_rel = wp.quat_rotate(R_parent, wp.transform_get_translation(X_pj * X_j * X_cinv))
    articulation_ref_t[art] = ref_t
    body_rel_t[joint_child[seed]] = root_rel
    joint_pivot_rel_t[seed] = pivot_rel
    for slot in range(start + 1, end):
        i = joint_order[slot]
        parent = joint_parent[i]
        X_wpj = joint_X_p[i]
        in_tree = False
        if parent >= 0:
            in_tree = body_to_articulation[parent] == art
        if in_tree:
            X_wpj = wp.transform(body_rel_t[parent], wp.transform_get_rotation(body_q[parent])) * X_wpj
        elif parent >= 0:
            # Another root joint under a body outside the tree: take that body's position from the reference
            # before composing, so the joint offset is not rounded at the body's world position.
            X_parent = body_q[parent]
            X_wpj = (
                wp.transform(wp.transform_get_translation(X_parent) - ref_t, wp.transform_get_rotation(X_parent))
                * X_wpj
            )
        else:
            # Another root joint to the world: its parent frame is held exactly in world coordinates.
            X_wpj = wp.transform(wp.transform_get_translation(X_wpj) - ref_t, wp.transform_get_rotation(X_wpj))
        X_j = jcalc_transform(
            joint_type[i],
            joint_axis,
            joint_qd_start[i],
            joint_dof_dim[i, 0],
            joint_dof_dim[i, 1],
            joint_q,
            joint_q_start[i],
        )
        joint_pivot_rel_t[i] = wp.transform_point(X_wpj, wp.transform_get_translation(X_j))
        body_rel_t[joint_child[i]] = wp.transform_get_translation(X_wpj * X_j * wp.transform_inverse(joint_X_c[i]))


@wp.kernel(module=_KINEMATICS_KERNEL_MODULE, enable_backward=False)
def finalize_body_dynamics(
    body_to_articulation: wp.array[int],
    body_q: wp.array[wp.transform],
    body_q_com: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    body_mass: wp.array[float],
    body_inertia: wp.array[wp.mat33],
    is_free_rigid: wp.array[int],
    articulation_origin: wp.array[wp.vec3],
    materialize_all_body_inertia: int,
    materialize_body_inertia_terms: int,
    body_world: wp.array[int],
    gravity: wp.array[wp.vec3],
    body_v_s: wp.array[wp.spatial_vector],
    body_a_s: wp.array[wp.spatial_vector],
    body_active: wp.array[int],
    articulation_reuse: wp.array[int],
    # outputs
    body_I_s: wp.array[wp.spatial_matrix],
    body_inertia_terms: wp.array2d[float],
    body_f_s: wp.array[wp.spatial_vector],
    body_qd: wp.array[wp.spatial_vector],
):
    """Form each articulated body's spatial inertia and bias wrench, and publish its COM velocity.

    One thread per body, after :func:`eval_rigid_fk_kinematics`; the same arithmetic as the
    per-joint tail of :func:`eval_rigid_fk_id` plus :func:`update_body_qd_from_featherstone`.
    Bodies outside every articulation are left to copy_unarticulated_body_state; bodies of an
    articulation whose ``articulation_reuse`` entry is set keep their stored results.
    """
    body = wp.tid()
    articulation = body_to_articulation[body]
    if body_active[body] == 0 or articulation < 0:
        return
    if articulation_reuse[articulation] != 0:
        return
    origin = articulation_origin[articulation]
    write_body_inertia = materialize_all_body_inertia
    if is_free_rigid[articulation] != 0:
        write_body_inertia = 1
    v_s = body_v_s[body]
    write_body_dynamics(
        body,
        origin,
        gravity[body_world[body]],
        body_q_com[body],
        body_mass[body],
        body_inertia[body],
        v_s,
        body_a_s[body],
        write_body_inertia,
        materialize_body_inertia_terms,
        body_I_s,
        body_inertia_terms,
        body_f_s,
    )

    com_world = wp.transform_point(body_q[body], body_com[body])
    com_rel = com_world - origin
    v_com = wp.spatial_top(v_s) + wp.cross(wp.spatial_bottom(v_s), com_rel)
    body_qd[body] = wp.spatial_vector(v_com, wp.spatial_bottom(v_s))


@wp.kernel(enable_backward=False)
def check_fk_id_source(
    source_token: int,
    published_token: wp.array[int],
    # outputs
    valid: wp.array[int],
):
    """Drop every carried articulation unless the input state is the one the terms were published into."""
    if published_token[0] != source_token:
        valid[wp.tid()] = 0


@wp.kernel(enable_backward=False)
def publish_fk_id_source(
    source_token: int,
    # outputs
    published_token: wp.array[int],
):
    """Record the state the carried kinematics were published into."""
    published_token[0] = source_token


@wp.func_native("""
#if defined(__CUDA_ARCH__)
    __syncwarp();
#endif
""")
def _tree_warp_sync():
    """Order dependent tree levels within one complete CUDA warp."""


@cache
def _get_tree_fk_kernel(lanes: int, mode: str):
    """Build a cooperative traversal of independent tree branches.

    Each articulation is assigned ``lanes`` threads of a warp. Its branches are
    grouped into levels; the branches of one level run in parallel and levels are
    separated by a warp barrier. The per-joint mathematics is the serial kernels'.

    ``mode`` ``"id"`` evaluates poses and the inverse-dynamics bias with the
    :func:`eval_rigid_fk_id` signature after the six schedule arguments;
    ``"public"`` publishes ``body_q`` / ``body_qd`` like :func:`newton.eval_fk`.
    Launch complete 32-thread warps.
    """
    if lanes not in (1, 2, 4, 8, 16, 32):
        raise ValueError("Tree traversal lanes must be a power of two between 1 and 32")
    if mode not in ("id", "public"):
        raise ValueError(f"Unknown tree traversal mode: {mode}")
    module = _steel_module(f"{__name__}.tree_fk_{mode}_{lanes}")

    if mode == "public":

        @wp.kernel(module=module, enable_backward=False)
        def tree_fk_public(
            group_count: int,
            max_levels: int,
            art_indices: wp.array[int],
            level_offsets: wp.array2d[int],
            segment_offsets: wp.array[int],
            segment_joints: wp.array[int],
            joint_order: wp.array[int],
            joint_articulation: wp.array[int],
            joint_q: wp.array[float],
            joint_qd: wp.array[float],
            joint_q_start: wp.array[int],
            joint_qd_start: wp.array[int],
            joint_type: wp.array[int],
            joint_parent: wp.array[int],
            joint_child: wp.array[int],
            joint_X_p: wp.array[wp.transform],
            joint_X_c: wp.array[wp.transform],
            joint_axis: wp.array[wp.vec3],
            joint_dof_dim: wp.array2d[int],
            body_com: wp.array[wp.vec3],
            body_flags: wp.array[wp.int32],
            body_flag_filter: int,
            articulation_active: wp.array[int],
            joint_mask: wp.array[bool],
            body_q: wp.array[wp.transform],
            body_qd: wp.array[wp.spatial_vector],
        ):
            block, lane = wp.tid()
            group = block * (32 // lanes) + lane // lanes
            local = lane % lanes
            active = group < group_count
            if active:
                active = articulation_active[art_indices[group]] != 0
            for level in range(max_levels):
                if active:
                    segment = level_offsets[group, level] + local
                    end = level_offsets[group, level + 1]
                    while segment < end:
                        for entry in range(segment_offsets[segment], segment_offsets[segment + 1]):
                            joint = segment_joints[entry]
                            eval_single_articulation_fk(
                                joint,
                                joint + 1,
                                joint_order,
                                joint_articulation,
                                joint_q,
                                joint_qd,
                                joint_q_start,
                                joint_qd_start,
                                joint_type,
                                joint_parent,
                                joint_child,
                                joint_X_p,
                                joint_X_c,
                                joint_axis,
                                joint_dof_dim,
                                body_com,
                                body_flags,
                                body_flag_filter,
                                joint_mask,
                                body_q,
                                body_qd,
                            )
                        segment += lanes
                # Inactive groups still participate in every full-warp barrier.
                if wp.static(lanes > 1):
                    _tree_warp_sync()

        return tree_fk_public

    @wp.kernel(module=module, enable_backward=False)
    def tree_fk_id(
        group_count: int,
        max_levels: int,
        art_indices: wp.array[int],
        level_offsets: wp.array2d[int],
        segment_offsets: wp.array[int],
        segment_joints: wp.array[int],
        articulation_start: wp.array[int],
        articulation_joint_end: wp.array[int],
        joint_type: wp.array[int],
        joint_parent: wp.array[int],
        joint_child: wp.array[int],
        joint_q_start: wp.array[int],
        joint_qd_start: wp.array[int],
        joint_q: wp.array[float],
        joint_qd: wp.array[float],
        joint_X_p: wp.array[wp.transform],
        joint_X_c: wp.array[wp.transform],
        body_X_com: wp.array[wp.transform],
        joint_axis: wp.array[wp.vec3],
        joint_dof_dim: wp.array2d[int],
        body_com: wp.array[wp.vec3],
        body_mass: wp.array[float],
        body_inertia: wp.array[wp.mat33],
        is_free_rigid: wp.array[int],
        materialize_all_body_inertia: int,
        materialize_body_inertia_terms: int,
        body_world: wp.array[int],
        gravity: wp.array[wp.vec3],
        articulation_active: wp.array[int],
        body_q: wp.array[wp.transform],
        body_q_com: wp.array[wp.transform],
        articulation_origin: wp.array[wp.vec3],
        joint_S_s: wp.array[wp.spatial_vector],
        body_I_s: wp.array[wp.spatial_matrix],
        body_inertia_terms: wp.array2d[float],
        body_v_s: wp.array[wp.spatial_vector],
        body_f_s: wp.array[wp.spatial_vector],
        body_a_s: wp.array[wp.spatial_vector],
    ):
        block, lane = wp.tid()
        group = block * (32 // lanes) + lane // lanes
        local = lane % lanes
        active = group < group_count
        articulation = int(0)
        if active:
            articulation = art_indices[group]
            if articulation_active[articulation] == 0:
                active = False

        # The first root joint defines the articulation's frame origin, as in the serial kernel.
        seed_joint = int(-1)
        if active:
            start = articulation_start[articulation]
            if start < articulation_joint_end[articulation]:
                seed_joint = start
            if local == 0:
                origin = wp.vec3()
                if seed_joint >= 0:
                    compute_link_transform(
                        seed_joint,
                        joint_type,
                        joint_parent,
                        joint_child,
                        joint_q_start,
                        joint_qd_start,
                        joint_q,
                        joint_X_p,
                        joint_X_c,
                        body_X_com,
                        joint_axis,
                        joint_dof_dim,
                        body_q,
                        body_q_com,
                    )
                    root_body = joint_child[seed_joint]
                    if root_body >= 0:
                        origin = wp.transform_point(body_q[root_body], body_com[root_body])
                articulation_origin[articulation] = origin
        if wp.static(lanes > 1):
            _tree_warp_sync()

        origin = wp.vec3()
        write_body_inertia = materialize_all_body_inertia
        if active:
            origin = articulation_origin[articulation]
            if is_free_rigid[articulation] != 0:
                write_body_inertia = 1

        # A joint needs only its parent's pose and motion and the articulation origin, so
        # one pass evaluates both, carrying the parent motion along each unary chain.
        for level in range(max_levels):
            if active:
                segment = level_offsets[group, level] + local
                end = level_offsets[group, level + 1]
                while segment < end:
                    begin = segment_offsets[segment]
                    finish = segment_offsets[segment + 1]
                    parent = joint_parent[segment_joints[begin]]
                    parent_v_s = wp.spatial_vector()
                    parent_a_s = wp.spatial_vector()
                    if parent >= 0:
                        parent_v_s = body_v_s[parent]
                        parent_a_s = body_a_s[parent]
                    for entry in range(begin, finish):
                        joint = segment_joints[entry]
                        parent = joint_parent[joint]
                        child = joint_child[joint]
                        if joint != seed_joint:
                            compute_link_transform(
                                joint,
                                joint_type,
                                joint_parent,
                                joint_child,
                                joint_q_start,
                                joint_qd_start,
                                joint_q,
                                joint_X_p,
                                joint_X_c,
                                body_X_com,
                                joint_axis,
                                joint_dof_dim,
                                body_q,
                                body_q_com,
                            )
                        gravity_s = gravity[body_world[child]]
                        parent_v_s, parent_a_s = compute_link_velocity(
                            joint,
                            parent,
                            child,
                            parent_v_s,
                            parent_a_s,
                            origin,
                            seed_joint,
                            gravity_s,
                            joint_type,
                            joint_q_start,
                            joint_qd_start,
                            joint_q,
                            joint_qd,
                            joint_axis,
                            joint_dof_dim,
                            body_mass,
                            body_inertia,
                            write_body_inertia,
                            materialize_body_inertia_terms,
                            body_q,
                            body_q_com,
                            joint_X_p,
                            joint_S_s,
                            body_I_s,
                            body_inertia_terms,
                            body_v_s,
                            body_f_s,
                            body_a_s,
                        )
                    segment += lanes
            # Inactive groups still participate in every full-warp barrier.
            if wp.static(lanes > 1):
                _tree_warp_sync()

    return tree_fk_id


@cache
def _get_tree_fk_id_shared_kernel(lanes: int):
    """Build the ``"id"`` traversal of :func:`_get_tree_fk_kernel` for articulations that all share one layout.

    The schedule (``t_level_offsets``, ``t_segment_offsets``, ``t_segment_joints``) and the layout are the
    template's, indexed by the joint's position in its articulation; joint frames and body inertial data are
    read as in :func:`eval_rigid_fk_kinematics_shared`. Same results as the per-articulation tree kernel bit
    for bit.
    """
    if lanes not in (1, 2, 4, 8, 16, 32):
        raise ValueError("Tree traversal lanes must be a power of two between 1 and 32")
    module = _steel_module(f"{__name__}.tree_fk_id_shared_{lanes}")

    @wp.kernel(module=module, enable_backward=False)
    def tree_fk_id_shared(
        group_count: int,
        max_levels: int,
        art_indices: wp.array[int],
        t_level_offsets: wp.array[int],
        t_segment_offsets: wp.array[int],
        t_segment_joints: wp.array[int],
        articulation_body_base: wp.array[int],
        articulation_q_base: wp.array[int],
        articulation_qd_base: wp.array[int],
        articulation_joint_base: wp.array[int],
        source_joint_base: wp.array[int],
        source_body_base: wp.array[int],
        t_joint_type: wp.array[int],
        t_joint_parent: wp.array[int],
        t_joint_child: wp.array[int],
        t_joint_q_start: wp.array[int],
        t_joint_qd_start: wp.array[int],
        joint_q: wp.array[float],
        joint_qd: wp.array[float],
        joint_X_p: wp.array[wp.transform],
        joint_X_c: wp.array[wp.transform],
        body_X_com: wp.array[wp.transform],
        joint_axis: wp.array[wp.vec3],
        t_joint_dof_dim: wp.array2d[int],
        body_com: wp.array[wp.vec3],
        body_mass: wp.array[float],
        body_inertia: wp.array[wp.mat33],
        is_free_rigid: wp.array[int],
        materialize_all_body_inertia: int,
        materialize_body_inertia_terms: int,
        body_world: wp.array[int],
        gravity: wp.array[wp.vec3],
        articulation_active: wp.array[int],
        body_q: wp.array[wp.transform],
        body_q_com: wp.array[wp.transform],
        articulation_origin: wp.array[wp.vec3],
        joint_S_s: wp.array[wp.spatial_vector],
        body_I_s: wp.array[wp.spatial_matrix],
        body_inertia_terms: wp.array2d[float],
        body_v_s: wp.array[wp.spatial_vector],
        body_f_s: wp.array[wp.spatial_vector],
        body_a_s: wp.array[wp.spatial_vector],
    ):
        block, lane = wp.tid()
        group = block * (32 // lanes) + lane // lanes
        local = lane % lanes
        active = group < group_count
        articulation = int(0)
        if active:
            articulation = art_indices[group]
            if articulation_active[articulation] == 0:
                active = False
        body_base = int(0)
        q_base = int(0)
        qd_base = int(0)
        joint_base = int(0)
        source_joint = int(0)
        source_body = int(0)
        if active:
            body_base = articulation_body_base[articulation]
            q_base = articulation_q_base[articulation]
            qd_base = articulation_qd_base[articulation]
            joint_base = articulation_joint_base[articulation]
            source_joint = source_joint_base[articulation]
            source_body = source_body_base[articulation]
            if local == 0:
                root = t_joint_child[0]
                compute_link_transform_at(
                    t_joint_type[0],
                    int(-1),
                    root + body_base,
                    t_joint_q_start[0] + q_base,
                    t_joint_qd_start[0] + qd_base,
                    t_joint_dof_dim[0, 0],
                    t_joint_dof_dim[0, 1],
                    joint_base,
                    source_joint,
                    source_body + root,
                    joint_q,
                    joint_X_p,
                    joint_X_c,
                    body_X_com,
                    joint_axis,
                    body_q,
                    body_q_com,
                )
                articulation_origin[articulation] = wp.transform_point(
                    body_q[root + body_base], body_com[source_body + root]
                )
        if wp.static(lanes > 1):
            _tree_warp_sync()

        origin = wp.vec3()
        write_body_inertia = materialize_all_body_inertia
        if active:
            origin = articulation_origin[articulation]
            if is_free_rigid[articulation] != 0:
                write_body_inertia = 1

        for level in range(max_levels):
            if active:
                segment = t_level_offsets[level] + local
                end = t_level_offsets[level + 1]
                while segment < end:
                    begin = t_segment_offsets[segment]
                    finish = t_segment_offsets[segment + 1]
                    p0 = t_joint_parent[t_segment_joints[begin]]
                    parent_v_s = wp.spatial_vector()
                    parent_a_s = wp.spatial_vector()
                    if p0 >= 0:
                        parent_v_s = body_v_s[p0 + body_base]
                        parent_a_s = body_a_s[p0 + body_base]
                    for entry in range(begin, finish):
                        k = t_segment_joints[entry]
                        p = t_joint_parent[k]
                        parent = int(-1)
                        if p >= 0:
                            parent = p + body_base
                        tc = t_joint_child[k]
                        child = tc + body_base
                        if k != 0:
                            compute_link_transform_at(
                                t_joint_type[k],
                                parent,
                                child,
                                t_joint_q_start[k] + q_base,
                                t_joint_qd_start[k] + qd_base,
                                t_joint_dof_dim[k, 0],
                                t_joint_dof_dim[k, 1],
                                shared_joint_frame_index(k, joint_base, source_joint),
                                source_joint + k,
                                source_body + tc,
                                joint_q,
                                joint_X_p,
                                joint_X_c,
                                body_X_com,
                                joint_axis,
                                body_q,
                                body_q_com,
                            )
                        gravity_s = gravity[body_world[child]]
                        parent_v_s, parent_a_s = compute_link_velocity_values(
                            parent,
                            child,
                            parent_v_s,
                            parent_a_s,
                            origin,
                            k == 0,
                            gravity_s,
                            t_joint_type[k],
                            t_joint_q_start[k] + q_base,
                            t_joint_qd_start[k] + qd_base,
                            t_joint_dof_dim[k, 0],
                            t_joint_dof_dim[k, 1],
                            joint_X_p[shared_joint_frame_index(k, joint_base, source_joint)],
                            body_mass[source_body + tc],
                            body_inertia[source_body + tc],
                            write_body_inertia,
                            materialize_body_inertia_terms,
                            joint_q,
                            joint_qd,
                            joint_axis,
                            body_q,
                            body_q_com,
                            joint_S_s,
                            body_I_s,
                            body_inertia_terms,
                            body_v_s,
                            body_f_s,
                            body_a_s,
                        )
                    segment += lanes
            # Inactive groups still participate in every full-warp barrier.
            if wp.static(lanes > 1):
                _tree_warp_sync()

    return tree_fk_id_shared


@wp.kernel
def refresh_masked_body_inertia(
    articulation_joint_end: wp.array[int],
    joint_articulation: wp.array[int],
    joint_child: wp.array[int],
    mass_update_mask: wp.array[int],
    body_q_com: wp.array[wp.transform],
    articulation_origin: wp.array[wp.vec3],
    body_mass: wp.array[float],
    body_inertia: wp.array[wp.mat33],
    write_body_inertia_terms: int,
    # outputs
    body_I_s: wp.array[wp.spatial_matrix],
    body_inertia_terms: wp.array2d[float],
):
    """Materialize current link inertias selected by a reuse-step mass update mask.

    The compact COM terms feed the direct diagonal inertia owner, which bypasses ``body_I_s``; refresh them
    under the same mask so a masked inertial update reaches every mass consumer.
    """
    joint = wp.tid()
    articulation = joint_articulation[joint]
    if articulation < 0 or joint >= articulation_joint_end[articulation] or mass_update_mask[articulation] == 0:
        return
    child = joint_child[joint]
    X_sm = body_q_com[child]
    X_sm_local = wp.transform(
        wp.transform_get_translation(X_sm) - articulation_origin[articulation],
        wp.transform_get_rotation(X_sm),
    )
    # Match write_body_dynamics arithmetic so fused and unfused factorization see the same symmetric matrix.
    com, inertia_origin = transform_com_inertia_terms(X_sm_local, body_mass[child], body_inertia[child])
    body_I_s[child] = assemble_com_spatial_inertia(body_mass[child], com, inertia_origin)
    if write_body_inertia_terms != 0:
        body_inertia_terms[child, 0] = com[0]
        body_inertia_terms[child, 1] = com[1]
        body_inertia_terms[child, 2] = com[2]
        for row in range(3):
            for col in range(3):
                body_inertia_terms[child, 3 + 3 * row + col] = inertia_origin[row, col]


@wp.func
def _compute_body_net_wrench(
    child: int,
    f_t_s: wp.spatial_vector,
    origin: wp.vec3,
    body_fb_s: wp.array[wp.spatial_vector],
    body_f_ext: wp.array[wp.spatial_vector],
    body_flags: wp.array[wp.int32],
    body_q: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
):
    """Subtract the external COM wrench in the articulation's origin frame."""
    f_ext_com = wp.spatial_vector()
    if (body_flags[child] & BodyFlags.KINEMATIC) == 0:
        f_ext_com = body_f_ext[child]
    f_ext_f = wp.spatial_bottom(f_ext_com)
    f_ext_t = wp.spatial_top(f_ext_com)
    com_world = wp.transform_point(body_q[child], body_com[child])
    com_rel = com_world - origin
    tau_origin = f_ext_f + wp.cross(com_rel, f_ext_t)
    f_ext_origin = wp.spatial_vector(f_ext_t, tau_origin)
    return body_fb_s[child] + f_t_s - f_ext_origin


_FLOAT32_MAX = wp.constant(3.4028234663852886e38)


@wp.kernel
def eval_joint_friction_load(
    articulation_start: wp.array[int],
    articulation_joint_end: wp.array[int],
    joint_parent: wp.array[int],
    joint_child: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_dof_dim: wp.array2d[int],
    joint_S_s: wp.array[wp.spatial_vector],
    joint_qdd: wp.array[float],
    body_fb_s: wp.array[wp.spatial_vector],
    body_f_ext: wp.array[wp.spatial_vector],
    body_flags: wp.array[wp.int32],
    body_q: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    body_mass: wp.array[float],
    body_inertia: wp.array[wp.mat33],
    articulation_origin: wp.array[wp.vec3],
    articulation_active: wp.array[int],
    friction_dof_supported: wp.array[wp.int32],
    joint_friction: wp.array[float],
    joint_friction_load_coefficient: wp.array[float],
    # scratch
    body_a_s: wp.array[wp.spatial_vector],
    body_ft_s: wp.array[wp.spatial_vector],
    # outputs
    joint_friction_total: wp.array[float],
):
    """Write each DOF's friction plus ``c (|F| + |T|)`` of the wrench its joint transmits under the free dynamics.

    ``F`` and ``T`` are taken about the child's center of mass for the stage-3 accelerations ``joint_qdd``.
    """
    articulation = wp.tid()
    start = articulation_start[articulation]
    end = articulation_joint_end[articulation]
    active = articulation_active[articulation] != 0
    origin = articulation_origin[articulation]
    if active:
        for i in range(start, end):
            parent = joint_parent[i]
            child = joint_child[i]
            a_s = wp.spatial_vector()
            if parent >= 0:
                a_s = body_a_s[parent]
            dof_start = joint_qd_start[i]
            for dof in range(dof_start, dof_start + joint_dof_dim[i, 0] + joint_dof_dim[i, 1]):
                a_s += joint_S_s[dof] * joint_qdd[dof]
            body_a_s[child] = a_s
            body_ft_s[child] = wp.spatial_vector()
    for offset in range(end - start):
        i = end - offset - 1
        load = float(0.0)
        if active:
            parent = joint_parent[i]
            child = joint_child[i]
            X_wb = body_q[child]
            com_rel = wp.transform_point(X_wb, body_com[child]) - origin
            mass = body_mass[child]
            com, inertia_origin = transform_com_inertia_terms(
                wp.transform(com_rel, wp.transform_get_rotation(X_wb)), mass, body_inertia[child]
            )
            f_s = _compute_body_net_wrench(
                child,
                body_ft_s[child] + mul_com_spatial_inertia(mass, com, inertia_origin, body_a_s[child]),
                origin,
                body_fb_s,
                body_f_ext,
                body_flags,
                body_q,
                body_com,
            )
            if parent >= 0:
                body_ft_s[parent] = body_ft_s[parent] + f_s
            force = wp.spatial_top(f_s)
            load = wp.length(force) + wp.length(wp.spatial_bottom(f_s) - wp.cross(com_rel, force))
        dof_start = joint_qd_start[i]
        for dof in range(dof_start, dof_start + joint_dof_dim[i, 0] + joint_dof_dim[i, 1]):
            total = joint_friction[dof]
            coefficient = joint_friction_load_coefficient[dof]
            # Invalid friction stays as is so the DOF builds no row; invalid coefficients add nothing.
            if (
                coefficient > 0.0
                and wp.isfinite(coefficient)
                and total >= 0.0
                and wp.isfinite(total)
                and friction_dof_supported[dof] != 0
            ):
                # Saturate so a finite coefficient keeps its row when the product overflows float32.
                total = wp.min(total + coefficient * load, _FLOAT32_MAX)
            joint_friction_total[dof] = total


@wp.func
def accumulate_articulation_tau(
    index: int,
    articulation_start: wp.array[int],
    articulation_joint_end: wp.array[int],
    joint_type: wp.array[int],
    joint_parent: wp.array[int],
    joint_child: wp.array[int],
    joint_articulation: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_q_start: wp.array[int],
    joint_dof_dim: wp.array2d[int],
    joint_f: wp.array[float],
    joint_q: wp.array[float],
    joint_qd: wp.array[float],
    joint_stiffness: wp.array[float],
    joint_rest_q: wp.array[float],
    joint_damping: wp.array[float],
    joint_S_s: wp.array[wp.spatial_vector],
    body_fb_s: wp.array[wp.spatial_vector],
    body_f_ext: wp.array[wp.spatial_vector],
    body_flags: wp.array[wp.int32],
    body_q: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    articulation_origin: wp.array[wp.vec3],
    add_existing_tau: int,
    # outputs
    body_ft_s: wp.array[wp.spatial_vector],
    tau: wp.array[float],
):
    start = articulation_start[index]
    # Tree prefix only: trailing loop-closing joints are handled as constraint rows.
    end = articulation_joint_end[index]
    count = end - start

    # compute joint forces
    for offset in range(count):
        # for backwards traversal
        i = end - offset - 1

        type = joint_type[i]
        parent = joint_parent[i]
        child = joint_child[i]
        articulation = joint_articulation[i]
        dof_start = joint_qd_start[i]
        lin_axis_count = joint_dof_dim[i, 0]
        ang_axis_count = joint_dof_dim[i, 1]
        origin = wp.vec3()
        if articulation >= 0:
            origin = articulation_origin[articulation]

        f_s = _compute_body_net_wrench(
            child, body_ft_s[child], origin, body_fb_s, body_f_ext, body_flags, body_q, body_com
        )

        # compute joint-space forces, writes out tau
        jcalc_tau(
            type,
            joint_S_s,
            joint_f,
            joint_q,
            joint_qd,
            joint_stiffness,
            joint_rest_q,
            joint_damping,
            joint_q_start[i],
            dof_start,
            lin_axis_count,
            ang_axis_count,
            f_s,
            add_existing_tau,
            tau,
        )

        if parent >= 0:
            # One thread owns the complete articulation and visits children
            # before parents, so no other thread can update this accumulator.
            body_ft_s[parent] = body_ft_s[parent] + f_s


@wp.kernel(module=_INVERSE_DYNAMICS_KERNEL_MODULE, enable_backward=False)
def eval_rigid_tau(
    articulation_start: wp.array[int],
    articulation_joint_end: wp.array[int],
    joint_type: wp.array[int],
    joint_parent: wp.array[int],
    joint_child: wp.array[int],
    joint_articulation: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_q_start: wp.array[int],
    joint_dof_dim: wp.array2d[int],
    joint_f: wp.array[float],
    joint_q: wp.array[float],
    joint_qd: wp.array[float],
    joint_stiffness: wp.array[float],
    joint_rest_q: wp.array[float],
    joint_damping: wp.array[float],
    joint_S_s: wp.array[wp.spatial_vector],
    body_fb_s: wp.array[wp.spatial_vector],
    body_f_ext: wp.array[wp.spatial_vector],
    body_flags: wp.array[wp.int32],
    body_q: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    articulation_origin: wp.array[wp.vec3],
    articulation_active: wp.array[int],
    body_ft_s: wp.array[wp.spatial_vector],
    tau: wp.array[float],
):
    # one thread per articulation
    if articulation_active[wp.tid()] == 0:
        return
    accumulate_articulation_tau(
        wp.tid(),
        articulation_start,
        articulation_joint_end,
        joint_type,
        joint_parent,
        joint_child,
        joint_articulation,
        joint_qd_start,
        joint_q_start,
        joint_dof_dim,
        joint_f,
        joint_q,
        joint_qd,
        joint_stiffness,
        joint_rest_q,
        joint_damping,
        joint_S_s,
        body_fb_s,
        body_f_ext,
        body_flags,
        body_q,
        body_com,
        articulation_origin,
        0,
        body_ft_s,
        tau,
    )


@cache
def _get_tree_tau_kernel(lanes: int):
    """Build the cooperative backward pass of :func:`eval_rigid_tau` over independent branches.

    Branch wrenches are reduced without atomics; the immediate children of a branch are
    summed in descending joint order, the order of the serial pass.
    """
    if lanes not in (1, 2, 4, 8, 16, 32):
        raise ValueError("Tree traversal lanes must be a power of two between 1 and 32")
    module = _steel_module(f"{__name__}.tree_tau_{lanes}")

    @wp.kernel(module=module, enable_backward=False)
    def tree_tau(
        group_count: int,
        max_levels: int,
        art_indices: wp.array[int],
        level_offsets: wp.array2d[int],
        segment_offsets: wp.array[int],
        segment_joints: wp.array[int],
        child_offsets: wp.array[int],
        child_segments: wp.array[int],
        joint_type: wp.array[int],
        joint_child: wp.array[int],
        joint_articulation: wp.array[int],
        joint_qd_start: wp.array[int],
        joint_q_start: wp.array[int],
        joint_dof_dim: wp.array2d[int],
        joint_f: wp.array[float],
        joint_q: wp.array[float],
        joint_qd: wp.array[float],
        joint_stiffness: wp.array[float],
        joint_rest_q: wp.array[float],
        joint_damping: wp.array[float],
        joint_S_s: wp.array[wp.spatial_vector],
        body_fb_s: wp.array[wp.spatial_vector],
        body_f_ext: wp.array[wp.spatial_vector],
        body_flags: wp.array[wp.int32],
        body_q: wp.array[wp.transform],
        body_com: wp.array[wp.vec3],
        articulation_origin: wp.array[wp.vec3],
        articulation_active: wp.array[int],
        body_ft_s: wp.array[wp.spatial_vector],
        tau: wp.array[float],
        segment_net: wp.array[wp.spatial_vector],
    ):
        block, lane = wp.tid()
        group = block * (32 // lanes) + lane // lanes
        local = lane % lanes
        active = group < group_count
        if active:
            active = articulation_active[art_indices[group]] != 0
        for reverse_level in range(max_levels):
            level = max_levels - reverse_level - 1
            if active:
                segment = level_offsets[group, level] + local
                end = level_offsets[group, level + 1]
                while segment < end:
                    begin = segment_offsets[segment]
                    finish = segment_offsets[segment + 1]
                    tail_body = joint_child[segment_joints[finish - 1]]
                    f_t_s = body_ft_s[tail_body]
                    for entry in range(child_offsets[segment], child_offsets[segment + 1]):
                        f_t_s = f_t_s + segment_net[child_segments[entry]]
                    f_s = wp.spatial_vector()
                    for offset in range(finish - begin):
                        joint = segment_joints[finish - offset - 1]
                        child = joint_child[joint]
                        if offset > 0:
                            f_t_s = body_ft_s[child] + f_s
                        body_ft_s[child] = f_t_s
                        articulation = joint_articulation[joint]
                        origin = wp.vec3()
                        if articulation >= 0:
                            origin = articulation_origin[articulation]
                        f_s = _compute_body_net_wrench(
                            child, f_t_s, origin, body_fb_s, body_f_ext, body_flags, body_q, body_com
                        )
                        jcalc_tau(
                            joint_type[joint],
                            joint_S_s,
                            joint_f,
                            joint_q,
                            joint_qd,
                            joint_stiffness,
                            joint_rest_q,
                            joint_damping,
                            joint_q_start[joint],
                            joint_qd_start[joint],
                            joint_dof_dim[joint, 0],
                            joint_dof_dim[joint, 1],
                            f_s,
                            0,
                            tau,
                        )
                    segment_net[segment] = f_s
                    segment += lanes
            # Inactive groups still participate in every full-warp barrier.
            if wp.static(lanes > 1):
                _tree_warp_sync()

    return tree_tau


@wp.func_native("""
#if defined(__CUDA_ARCH__)
    int v = value;
    const int local = threadIdx.x & (width - 1);
    for (int offset = 1; offset < width; offset <<= 1) {
        const int n = __shfl_up_sync(0xffffffffu, v, offset, width);
        if (local >= offset)
            v += n;
    }
    return v;
#else
    return value;
#endif
""")
def _tree_lane_inclusive_scan(value: int, width: int) -> int:
    """Inclusive prefix sum over the ``width`` lanes of one articulation; every warp lane must call it."""
    ...


@wp.func_native("""
#if defined(__CUDA_ARCH__)
    return __shfl_sync(0xffffffffu, value, width - 1, width);
#else
    return value;
#endif
""")
def _tree_lane_last(value: int, width: int) -> int:
    """Return the last lane's ``value`` within the ``width`` lanes of one articulation; every warp lane must call it."""
    ...


@cache
def _get_tree_augmented_drives_kernel(lanes: int):
    """Build the drive pass of :func:`prepare_articulation_augmented_drives` with an articulation's joints split over its lanes.

    The lanes take consecutive joints; a prefix sum over their row counts gives every row the slot
    of the serial pass, so the row lists and ``tau`` match it bit for bit. Launch complete warps.
    """
    if lanes not in (1, 2, 4, 8, 16, 32):
        raise ValueError("Tree traversal lanes must be a power of two between 1 and 32")
    module = _steel_module(f"{__name__}.tree_augmented_drives_{lanes}")

    @wp.kernel(module=module, enable_backward=False)
    def tree_augmented_drives(
        group_count: int,
        max_joints: int,
        art_indices: wp.array[int],
        articulation_start: wp.array[int],
        articulation_joint_end: wp.array[int],
        articulation_H_rows: wp.array[int],
        joint_type: wp.array[int],
        joint_qd_start: wp.array[int],
        joint_q_start: wp.array[int],
        joint_dof_dim: wp.array2d[int],
        joint_q: wp.array[float],
        joint_qd: wp.array[float],
        joint_damping: wp.array[float],
        augment_drives: bool,
        joint_target_ke: wp.array[float],
        joint_target_kd: wp.array[float],
        joint_target_pos: wp.array[float],
        joint_target_q_start: wp.array[int],
        joint_target_vel: wp.array[float],
        joint_effort_limit: wp.array[float],
        max_dofs: int,
        dt: float,
        stiffness_theta: float,
        articulation_active: wp.array[int],
        row_counts: wp.array[int],
        row_dof_index: wp.array[int],
        row_K: wp.array[float],
        tau: wp.array[float],
    ):
        block, lane = wp.tid()
        group = block * (32 // lanes) + lane // lanes
        local = lane % lanes
        active = group < group_count
        art = int(0)
        if active:
            art = art_indices[group]
            active = articulation_active[art] != 0
        if active:
            if articulation_H_rows[art] == 0:
                if local == 0:
                    row_counts[art] = 0
                active = False
        joint_start = int(0)
        joint_end = int(0)
        if active:
            joint_start = articulation_start[art]
            joint_end = articulation_joint_end[art]
        base = int(0)
        # Every lane runs the same number of chunks: the scan synchronizes the whole warp.
        for chunk in range(0, max_joints, lanes):
            joint = joint_start + chunk + local
            mine = joint < joint_end
            count = int(0)
            type = int(0)
            if mine:
                type = joint_type[joint]
                if (
                    type != JointType.PRISMATIC
                    and type != JointType.REVOLUTE
                    and type != JointType.D6
                    and type != JointType.BALL
                ):
                    mine = False
            if mine:
                for axis in range(joint_dof_dim[joint, 0] + joint_dof_dim[joint, 1]):
                    dof = joint_qd_start[joint] + axis
                    K = wp.max(joint_damping[dof], 0.0) * dt
                    # A drive keeps its row even when theta zeroes its diagonal, as in the serial pass.
                    drive = False
                    if augment_drives and type != JointType.BALL:
                        ke = joint_target_ke[dof]
                        kd = joint_target_kd[dof]
                        drive = (ke > 0.0 or kd > 0.0) and ke * dt * dt + kd * dt > 0.0
                    if drive or K > 0.0:
                        count += 1
            inclusive = _tree_lane_inclusive_scan(count, lanes)
            slot = base + inclusive - count
            if mine:
                axis_count = joint_dof_dim[joint, 0] + joint_dof_dim[joint, 1]
                qd_start = joint_qd_start[joint]
                coord_start = joint_q_start[joint]
                for axis in range(axis_count):
                    if slot >= max_dofs:
                        break
                    dof_index = qd_start + axis
                    ke = float(0.0)
                    kd = float(0.0)
                    if augment_drives and type != JointType.BALL:
                        ke = joint_target_ke[dof_index]
                        kd = joint_target_kd[dof_index]
                    drive = augment_drives and type != JointType.BALL and (ke > 0.0 or kd > 0.0)
                    drive = drive and ke * dt * dt + kd * dt > 0.0
                    drive_K = float(0.0)
                    if drive:
                        drive_K = stiffness_theta * ke * dt * dt + kd * dt
                    K = drive_K + wp.max(joint_damping[dof_index], 0.0) * dt
                    if not drive and K <= 0.0:
                        continue
                    u0 = float(0.0)
                    if drive:
                        q = joint_q[coord_start + axis]
                        qd = joint_qd[dof_index]
                        target_pos = joint_target_pos[joint_target_q_start[joint] + axis]
                        u0 = -(
                            ke * (q - target_pos + stiffness_theta * dt * qd) + kd * (qd - joint_target_vel[dof_index])
                        )
                        effort_limit = joint_effort_limit[dof_index]
                        if effort_limit > 0.0:
                            u0 = wp.clamp(u0, -effort_limit, effort_limit)
                    row_index = art * max_dofs + slot
                    row_dof_index[row_index] = dof_index
                    row_K[row_index] = K
                    tau[dof_index] = tau[dof_index] + u0
                    slot += 1
            base += _tree_lane_last(inclusive, lanes)
        if active and local == 0:
            row_counts[art] = wp.min(base, max_dofs)

    return tree_augmented_drives


@cache
def _get_tree_composite_inertia_kernel(lanes: int):
    """Build :func:`compute_composite_inertia` over independent tree branches.

    Each launch row selects one articulation of the tree plan by its plan row. Levels run deepest
    first. A segment's tail adds its children's composite inertias in descending joint order, the
    order of the serial reduction, so the results match it bit for bit.
    """
    if lanes not in (1, 2, 4, 8, 16, 32):
        raise ValueError("Tree traversal lanes must be a power of two between 1 and 32")
    module = _steel_module(f"{__name__}.tree_composite_inertia_{lanes}")

    @wp.kernel(module=module, enable_backward=False)
    def tree_composite_inertia(
        row_count: int,
        max_levels: int,
        plan_rows: wp.array[int],
        art_indices: wp.array[int],
        level_offsets: wp.array2d[int],
        segment_offsets: wp.array[int],
        segment_joints: wp.array[int],
        child_offsets: wp.array[int],
        child_segments: wp.array[int],
        joint_child: wp.array[int],
        body_I_s: wp.array[wp.spatial_matrix],
        mass_update_mask: wp.array[int],
        # outputs
        body_I_c: wp.array[wp.spatial_matrix],
    ):
        block, lane = wp.tid()
        row = block * (32 // lanes) + lane // lanes
        local = lane % lanes
        active = row < row_count
        plan_row = int(0)
        if active:
            plan_row = plan_rows[row]
            active = mass_update_mask[art_indices[plan_row]] != 0
        for reverse_level in range(max_levels):
            level = max_levels - reverse_level - 1
            if active:
                segment = level_offsets[plan_row, level] + local
                end = level_offsets[plan_row, level + 1]
                while segment < end:
                    begin = segment_offsets[segment]
                    finish = segment_offsets[segment + 1]
                    Ic = body_I_s[joint_child[segment_joints[finish - 1]]]
                    for entry in range(child_offsets[segment], child_offsets[segment + 1]):
                        Ic = Ic + body_I_c[joint_child[segment_joints[segment_offsets[child_segments[entry]]]]]
                    for offset in range(finish - begin):
                        child = joint_child[segment_joints[finish - offset - 1]]
                        if offset > 0:
                            Ic = body_I_s[child] + Ic
                        body_I_c[child] = Ic
                    segment += lanes
            # Inactive rows still participate in every full-warp barrier.
            if wp.static(lanes > 1):
                _tree_warp_sync()

    return tree_composite_inertia


@wp.kernel(module=_MASS_DYNAMICS_KERNEL_MODULE, enable_backward=False)
def compute_composite_inertia(
    articulation_start: wp.array[int],
    articulation_joint_end: wp.array[int],
    mass_update_mask: wp.array[int],
    joint_ancestor: wp.array[int],
    joint_child: wp.array[int],
    body_I_s: wp.array[wp.spatial_matrix],
    # outputs
    body_I_c: wp.array[wp.spatial_matrix],
):
    art_idx = wp.tid()

    if mass_update_mask[art_idx] == 0:
        return

    start = articulation_start[art_idx]
    # Tree prefix only: trailing loop-closing joints carry no link inertia.
    end = articulation_joint_end[art_idx]
    count = end - start

    # body_I_s/body_I_c are BODY-indexed (see compute_link_velocity); index them through
    # joint_child. Joint index and child body index only coincide in loop-free models —
    # a loop joint shifts every later joint index off its body row.
    for i in range(count):
        body_I_c[joint_child[start + i]] = body_I_s[joint_child[start + i]]

    for i in range(count - 1, -1, -1):
        joint_i = start + i
        parent_joint = joint_ancestor[joint_i]

        if parent_joint >= start:
            body_I_c[joint_child[parent_joint]] += body_I_c[joint_child[joint_i]]


@wp.kernel
def cholesky_loop(
    H_group: wp.array3d[float],  # [n_arts, n_dofs, n_dofs]
    R_group: wp.array2d[float],  # [n_arts, n_dofs]
    group_to_art: wp.array[int],
    mass_update_mask: wp.array[int],
    n_dofs: int,
    # output
    L_group: wp.array3d[float],  # [n_arts, n_dofs, n_dofs]
):
    """Non-tiled Cholesky for grouped articulation storage.

    One thread per articulation, loop-based Cholesky decomposition.
    Efficient for small articulations where tile overhead dominates.
    """
    group_idx = wp.tid()
    art_idx = group_to_art[group_idx]

    if mass_update_mask[art_idx] == 0:
        return

    # Cholesky decomposition with regularization: L L^T = H + diag(R)
    for j in range(n_dofs):
        # Compute diagonal element L[j,j]
        s = H_group[group_idx, j, j] + R_group[group_idx, j]

        for k in range(j):
            r = L_group[group_idx, j, k]
            s -= r * r

        s = wp.sqrt(s)
        inv_s = 1.0 / s
        L_group[group_idx, j, j] = s

        # Compute off-diagonal elements L[i,j] for i > j
        for i in range(j + 1, n_dofs):
            s = H_group[group_idx, i, j]

            for k in range(j):
                s -= L_group[group_idx, i, k] * L_group[group_idx, j, k]

            L_group[group_idx, i, j] = s * inv_s


@wp.func
def _is_identity_rotation(q: wp.quat):
    return q[0] == 0.0 and q[1] == 0.0 and q[2] == 0.0


@wp.func
def _anchor_to_world(anchor: wp.quat, v: wp.vec3):
    if _is_identity_rotation(anchor):
        return v
    return wp.quat_rotate(anchor, v)


@wp.func
def _spatial_matrix_world_to_anchor(M: wp.spatial_matrix, anchor: wp.quat):
    """Return S' M S for S = diag(R, R), R the anchor rotation."""
    if _is_identity_rotation(anchor):
        return M
    R = wp.quat_to_matrix(anchor)
    out = wp.spatial_matrix(0.0)
    for bi in range(2):
        for bj in range(2):
            block = wp.mat33(0.0)
            for r in range(3):
                for c in range(3):
                    block[r, c] = M[3 * bi + r, 3 * bj + c]
            block = wp.transpose(R) * block * R
            for r in range(3):
                for c in range(3):
                    out[3 * bi + r, 3 * bj + c] = block[r, c]
    return out


@wp.func
def _rotate_row_to_anchor(J: wp.array3d[float], world: int, row: int, anchor: wp.quat):
    if _is_identity_rotation(anchor):
        return
    linear = wp.quat_rotate_inv(anchor, wp.vec3(J[world, row, 0], J[world, row, 1], J[world, row, 2]))
    angular = wp.quat_rotate_inv(anchor, wp.vec3(J[world, row, 3], J[world, row, 4], J[world, row, 5]))
    for k in range(3):
        J[world, row, k] = linear[k]
        J[world, row, 3 + k] = angular[k]


@wp.kernel
def gather_free_root_anchors(
    articulation_start: wp.array[int],
    is_free_rigid: wp.array[int],
    joint_X_p: wp.array[wp.transform],
    # outputs
    free_root_anchor: wp.array[wp.quat],
):
    """Record each free rigid articulation's FREE-joint parent-anchor rotation; identity elsewhere."""
    art = wp.tid()
    anchor = wp.quat_identity()
    if is_free_rigid[art] != 0:
        anchor = wp.transform_get_rotation(joint_X_p[articulation_start[art]])
    free_root_anchor[art] = anchor


@wp.func
def _active_free_root_dof_start(
    free_root_joint_indices: wp.array[int],
    joint_qd_start: wp.array[int],
    kinematic_joint_mask: wp.array[int],
    root_index: int,
):
    """DOF start of an active free/distance root, or ``-1`` when kinematic.

    Structural eligibility is precomputed once; the device-side kinematic
    check remains live so model-property notifications and graph replay keep
    the same launch topology. Eligibility never depends on the numeric value
    of ``omega x v`` because its forward value can be zero while its derivative
    is not. Each root owns all six of its DOFs, so writing its three linear
    entries unconditionally races with nobody.
    """
    joint = free_root_joint_indices[root_index]
    if kinematic_joint_mask[joint] != 0:
        return -1
    return joint_qd_start[joint]


@wp.kernel
def apply_free_root_transport_to_predictor(
    free_root_joint_indices: wp.array[int],
    joint_qd_start: wp.array[int],
    kinematic_joint_mask: wp.array[int],
    joint_qd: wp.array[float],
    dt: float,
    joint_active: wp.array[int],
    v_hat: wp.array[float],
):
    """Lift the free root's velocity predictor onto the integrator's convention.

    ``jcalc_integrate`` realizes ``qd + (qdd + omega x v) * dt`` for the root's
    linear coordinate. Constraint rows are built against ``v_hat``, so without
    the same term here every contact, friction, and velocity-limit row sees a
    COM velocity the integrator never produces, off by ``dt * (omega x v)``.
    """
    root_index = wp.tid()
    if joint_active[free_root_joint_indices[root_index]] == 0:
        return
    d = _active_free_root_dof_start(free_root_joint_indices, joint_qd_start, kinematic_joint_mask, root_index)
    if d < 0:
        return
    v = wp.vec3(joint_qd[d + 0], joint_qd[d + 1], joint_qd[d + 2])
    w = wp.vec3(joint_qd[d + 3], joint_qd[d + 4], joint_qd[d + 5])
    c = wp.cross(w, v)
    v_hat[d + 0] = v_hat[d + 0] + c[0] * dt
    v_hat[d + 1] = v_hat[d + 1] + c[1] * dt
    v_hat[d + 2] = v_hat[d + 2] + c[2] * dt


@wp.func
def _gyro_skew(v: wp.vec3):
    return wp.mat33(0.0, -v[2], v[1], v[2], 0.0, -v[0], -v[1], v[0], 0.0)


@wp.func
def _gyroscopic_velocity(inertia: wp.mat33, effective_inertia: wp.mat33, omega: wp.vec3, predicted: wp.vec3, dt: float):
    """Replace the explicit gyroscopic kick with energy-preserving Cayley updates.

    Every solve has the form ``(A-S) w = (A+S) u``, with symmetric positive
    definite ``A`` and skew ``S``. Thus ``w.T A w == u.T A u`` independently
    of fixed-point convergence. Updating S from the midpoint approximates
    implicit midpoint without an unconverged Newton step injecting energy.
    External torque remains in u; only the gyroscopic kick is replaced.
    """
    scale = wp.max(effective_inertia[0, 0], wp.max(effective_inertia[1, 1], effective_inertia[2, 2]))
    a = effective_inertia / scale
    physical = inertia / scale
    inverse = wp.inverse(a)
    u = predicted + dt * (inverse * wp.cross(omega, physical * omega))
    # An energy bound on angular speed chooses inexpensive local gyro
    # microsteps. Geometry and the constraint solver still run once per step.
    # The fixed cap bounds work; energy preservation does not depend on it.
    speed_bound = wp.sqrt(wp.max(wp.dot(u, a * u) * wp.trace(inverse), 0.0))
    microsteps = wp.int32(wp.clamp(wp.ceil(2.0 * wp.abs(dt) * speed_bound), 1.0, 32.0))
    h = dt / float(microsteps)
    w = u
    for _ in range(microsteps):
        u = w
        energy = wp.dot(u, a * u)
        for _iteration in range(8):
            s = (0.5 * h) * _gyro_skew(physical * (0.5 * (u + w)))
            candidate = wp.inverse(a - s) * ((a + s) * u)
            delta = candidate - w
            w = candidate
            if wp.dot(delta, a * delta) <= 1.0e-12 * energy:
                break
    return w


@wp.kernel
def compute_free_root_rotation(
    free_root_joint_indices: wp.array[int],
    joint_child: wp.array[int],
    body_to_articulation: wp.array[int],
    free_root_anchor: wp.array[wp.quat],
    body_q: wp.array[wp.transform],
    # outputs
    free_root_rotation: wp.array[wp.quat],
):
    """Orient each FREE root's body relative to its parent anchor, the frame of its ``joint_qd``.

    A separate launch keeps the gyroscopic update's arithmetic unchanged for world-aligned anchors.
    """
    root_index = wp.tid()
    body = joint_child[free_root_joint_indices[root_index]]
    rotation = wp.transform_get_rotation(body_q[body])
    art = body_to_articulation[body]
    if art >= 0:
        anchor = free_root_anchor[art]
        if not _is_identity_rotation(anchor):
            rotation = wp.quat_inverse(anchor) * rotation
    free_root_rotation[root_index] = rotation


@wp.kernel
def apply_free_root_velocity_corrections(
    free_root_joint_indices: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_child: wp.array[int],
    body_to_articulation: wp.array[int],
    is_free_rigid: wp.array[int],
    art_group_index: wp.array[int],
    kinematic_joint_mask: wp.array[int],
    free_root_rotation: wp.array[wp.quat],
    body_inertia: wp.array[wp.mat33],
    cholesky: wp.array3d[float],
    joint_qd: wp.array[float],
    dt: float,
    joint_active: wp.array[int],
    v_hat: wp.array[float],
):
    """Fuse free-root transport with the isolated rigid-body gyroscopic update."""
    root_index = wp.tid()
    if joint_active[free_root_joint_indices[root_index]] == 0:
        return
    d = _active_free_root_dof_start(free_root_joint_indices, joint_qd_start, kinematic_joint_mask, root_index)
    if d < 0:
        return
    v = wp.vec3(joint_qd[d + 0], joint_qd[d + 1], joint_qd[d + 2])
    w = wp.vec3(joint_qd[d + 3], joint_qd[d + 4], joint_qd[d + 5])
    c = wp.cross(w, v)
    v_hat[d + 0] = v_hat[d + 0] + c[0] * dt
    v_hat[d + 1] = v_hat[d + 1] + c[1] * dt
    v_hat[d + 2] = v_hat[d + 2] + c[2] * dt

    body = joint_child[free_root_joint_indices[root_index]]
    art = body_to_articulation[body]
    if is_free_rigid[art] == 0:
        return
    predicted_world = wp.vec3(v_hat[d + 3], v_hat[d + 4], v_hat[d + 5])
    # A stationary angular predictor has no gyroscopic work to do.
    if (
        w[0] == 0.0
        and w[1] == 0.0
        and w[2] == 0.0
        and predicted_world[0] == 0.0
        and predicted_world[1] == 0.0
        and predicted_world[2] == 0.0
    ):
        return
    inertia = body_inertia[body]
    # Isotropic inertia has identically zero gyroscopic bias: keep the predictor exact.
    if (
        inertia[0, 0] == inertia[1, 1]
        and inertia[1, 1] == inertia[2, 2]
        and inertia[0, 1] == 0.0
        and inertia[0, 2] == 0.0
        and inertia[1, 0] == 0.0
        and inertia[1, 2] == 0.0
        and inertia[2, 0] == 0.0
        and inertia[2, 1] == 0.0
    ):
        return
    group = art_group_index[art]
    # At the root COM, translation and rotation decouple. The angular
    # Cholesky block includes armature and the factorization's pivot floor.
    lower = wp.mat33(0.0)
    for r in range(3):
        for c in range(r + 1):
            lower[r, c] = cholesky[group, r + 3, c + 3]
    rotation = free_root_rotation[root_index]
    basis = wp.quat_to_matrix(rotation)
    effective = wp.transpose(basis) * (lower * wp.transpose(lower)) * basis
    omega = wp.quat_rotate_inv(rotation, w)
    predicted = wp.quat_rotate_inv(rotation, predicted_world)
    corrected = wp.quat_rotate(rotation, _gyroscopic_velocity(inertia, effective, omega, predicted, dt))
    for k in range(3):
        v_hat[d + 3 + k] = corrected[k]


@wp.kernel
def remove_free_root_transport_from_qdd(
    free_root_joint_indices: wp.array[int],
    joint_qd_start: wp.array[int],
    kinematic_joint_mask: wp.array[int],
    joint_qd: wp.array[float],
    joint_active: wp.array[int],
    joint_qdd: wp.array[float],
):
    """Make ``jcalc_integrate`` reproduce the solved velocity exactly.

    The solver commits to ``v_out``; ``qdd = (v_out - qd) / dt`` alone would let
    the integrator's transport term push the realized root velocity to
    ``v_out + dt * (omega x v)``. Subtracting the term here closes the loop, and
    in the contact-free case recovers the dynamics' own ``qdd`` bit for bit.
    """
    root_index = wp.tid()
    if joint_active[free_root_joint_indices[root_index]] == 0:
        return
    d = _active_free_root_dof_start(free_root_joint_indices, joint_qd_start, kinematic_joint_mask, root_index)
    if d < 0:
        return
    v = wp.vec3(joint_qd[d + 0], joint_qd[d + 1], joint_qd[d + 2])
    w = wp.vec3(joint_qd[d + 3], joint_qd[d + 4], joint_qd[d + 5])
    c = wp.cross(w, v)
    joint_qdd[d + 0] = joint_qdd[d + 0] - c[0]
    joint_qdd[d + 1] = joint_qdd[d + 1] - c[1]
    joint_qdd[d + 2] = joint_qdd[d + 2] - c[2]


@wp.kernel
def apply_free_root_damping(
    free_root_joint_indices: wp.array[int],
    joint_qd_start: wp.array[int],
    kinematic_joint_mask: wp.array[int],
    joint_child: wp.array[int],
    body_angular_damping: wp.array[float],
    body_linear_damping: wp.array[float],
    dt: float,
    joint_qd: wp.array[float],
):
    """Scale each active free root's velocity by the decay ``jcalc_integrate`` applies."""
    root_index = wp.tid()
    d = _active_free_root_dof_start(free_root_joint_indices, joint_qd_start, kinematic_joint_mask, root_index)
    if d < 0:
        return
    child = joint_child[free_root_joint_indices[root_index]]
    linear_scale = wp.max(1.0 - body_linear_damping[child] * dt, 0.0)
    angular_scale = wp.max(1.0 - body_angular_damping[child] * dt, 0.0)
    for i in range(3):
        joint_qd[d + i] = joint_qd[d + i] * linear_scale
        joint_qd[d + 3 + i] = joint_qd[d + 3 + i] * angular_scale


@wp.kernel
def integrate_generalized_joints(
    joint_type: wp.array[int],
    joint_parent: wp.array[int],
    joint_child: wp.array[int],
    joint_q_start: wp.array[int],
    joint_qd_start: wp.array[int],
    kinematic_joint_mask: wp.array[int],
    joint_dof_dim: wp.array2d[int],
    body_com: wp.array[wp.vec3],
    joint_X_c: wp.array[wp.transform],
    joint_q: wp.array[float],
    joint_qd: wp.array[float],
    joint_qdd: wp.array[float],
    dt: float,
    body_angular_damping: wp.array[float],
    body_linear_damping: wp.array[float],
    joint_active: wp.array[int],
    joint_q_new: wp.array[float],
    joint_qd_new: wp.array[float],
):
    # one thread per joint
    index = wp.tid()
    if joint_active[index] == 0:
        return

    type = joint_type[index]
    parent = joint_parent[index]
    child = joint_child[index]
    coord_start = joint_q_start[index]
    dof_start = joint_qd_start[index]
    if kinematic_joint_mask[index] != 0:
        for coord in range(coord_start, joint_q_start[index + 1]):
            joint_q_new[coord] = joint_q[coord]
        for dof in range(dof_start, joint_qd_start[index + 1]):
            joint_qd_new[dof] = joint_qd[dof]
        return

    lin_axis_count = joint_dof_dim[index, 0]
    ang_axis_count = joint_dof_dim[index, 1]

    jcalc_integrate(
        type,
        child,
        body_com,
        joint_X_c[index],
        joint_q,
        joint_qd,
        joint_qdd,
        coord_start,
        dof_start,
        lin_axis_count,
        ang_axis_count,
        dt,
        body_angular_damping[child],
        body_linear_damping[child],
        parent,
        joint_q_new,
        joint_qd_new,
    )


@wp.kernel
def compute_velocity_predictor(
    joint_qd: wp.array[float],
    kinematic_dof_mask: wp.array[int],
    dt: float,
    dof_active: wp.array[int],
    # outputs
    joint_qdd: wp.array[float],
    v_hat: wp.array[float],
):
    tid = wp.tid()
    if dof_active[tid] == 0:
        return
    if kinematic_dof_mask[tid] != 0:
        joint_qdd[tid] = 0.0
    v_hat[tid] = joint_qd[tid] + joint_qdd[tid] * dt


@wp.kernel
def update_qdd_from_velocity(
    joint_qd: wp.array[float],
    kinematic_dof_mask: wp.array[int],
    inv_dt: float,
    dof_active: wp.array[int],
    # output
    v_new: wp.array[float],
    joint_qdd: wp.array[float],
):
    tid = wp.tid()
    if dof_active[tid] == 0:
        return
    if kinematic_dof_mask[tid] != 0:
        v_new[tid] = joint_qd[tid]
        joint_qdd[tid] = 0.0
    else:
        joint_qdd[tid] = (v_new[tid] - joint_qd[tid]) * inv_dt


@wp.func
def contact_row_impulses(
    c: int,
    contact_world: wp.array[wp.int32],
    contact_slot: wp.array[wp.int32],
    contact_path: wp.array[wp.int32],
    contact_slots_needed: wp.array[wp.int32],
    world_impulses: wp.array2d[wp.float32],
    mf_impulses: wp.array2d[wp.float32],
    propagation_impulses: wp.array2d[wp.float32],
    world_constraint_count: wp.array[wp.int32],
    mf_constraint_count: wp.array[wp.int32],
    propagation_constraint_count: wp.array[wp.int32],
):
    """Return contact ``c``'s solved normal and two friction impulses; zero for dropped rows.

    Contacts without friction rows (filtered by a gap threshold, or not a friction anchor of
    their patch) report their normal impulse only.
    """
    lam_n = float(0.0)
    lam_t0 = float(0.0)
    lam_t1 = float(0.0)
    slot = contact_slot[c]
    path = contact_path[c]
    if slot >= 0 and path >= 0:
        world = contact_world[c]
        count = mf_constraint_count[world]
        if path == 0:
            count = world_constraint_count[world]
        elif path == 2:
            count = propagation_constraint_count[world]
        has_friction = contact_slots_needed[c] >= 3 and slot + 2 < count
        if slot < count:
            if path == 0:
                lam_n = world_impulses[world, slot]
                if has_friction:
                    lam_t0 = world_impulses[world, slot + 1]
                    lam_t1 = world_impulses[world, slot + 2]
            elif path == 1:
                lam_n = mf_impulses[world, slot]
                if has_friction:
                    lam_t0 = mf_impulses[world, slot + 1]
                    lam_t1 = mf_impulses[world, slot + 2]
            else:
                lam_n = propagation_impulses[world, slot]
                if has_friction:
                    lam_t0 = propagation_impulses[world, slot + 1]
                    lam_t1 = propagation_impulses[world, slot + 2]
    return wp.vec3(lam_n, lam_t0, lam_t1)


@wp.func
def contact_linear_force_from_impulses(
    c: int,
    contact_normal: wp.array[wp.vec3],
    contact_world: wp.array[wp.int32],
    contact_slot: wp.array[wp.int32],
    contact_path: wp.array[wp.int32],
    contact_slots_needed: wp.array[wp.int32],
    world_impulses: wp.array2d[wp.float32],
    mf_impulses: wp.array2d[wp.float32],
    propagation_impulses: wp.array2d[wp.float32],
    world_constraint_count: wp.array[wp.int32],
    mf_constraint_count: wp.array[wp.int32],
    propagation_constraint_count: wp.array[wp.int32],
    inv_dt: float,
):
    """Return the world-frame force on shape 0's body from contact ``c``'s solved impulses."""
    force = wp.vec3(0.0)
    if contact_slot[c] >= 0 and contact_path[c] >= 0 and inv_dt > 0.0:
        lam = contact_row_impulses(
            c,
            contact_world,
            contact_slot,
            contact_path,
            contact_slots_needed,
            world_impulses,
            mf_impulses,
            propagation_impulses,
            world_constraint_count,
            mf_constraint_count,
            propagation_constraint_count,
        )
        # Rows use the normal from shape 1 toward shape 0, i.e. the force on shape 0.
        normal = -contact_normal[c]
        tangent0, tangent1 = contact_tangent_basis(normal)
        force = lam[0] * normal
        force += lam[1] * tangent0 + lam[2] * tangent1
        force *= inv_dt
    return force


@wp.kernel
def compute_contact_spatial_force_from_impulses(
    contact_count: wp.array[wp.int32],
    contact_normal: wp.array[wp.vec3],
    contact_world: wp.array[wp.int32],
    contact_slot: wp.array[wp.int32],
    contact_path: wp.array[wp.int32],
    contact_slots_needed: wp.array[wp.int32],
    world_impulses: wp.array2d[wp.float32],
    mf_impulses: wp.array2d[wp.float32],
    propagation_impulses: wp.array2d[wp.float32],
    world_constraint_count: wp.array[wp.int32],
    mf_constraint_count: wp.array[wp.int32],
    propagation_constraint_count: wp.array[wp.int32],
    inv_dt: float,
    rigid_contact_max: int,
    # outputs
    contact_f: wp.array[wp.spatial_vector],
):
    """Write every row of a ``CONTACT_F`` observable: the linear force of live rigid contacts, zero elsewhere.

    The collision count can exceed the rigid capacity, so rigid rows stop at the capacity.
    """
    c = wp.tid()
    force = wp.vec3(0.0)
    if c < wp.min(contact_count[0], rigid_contact_max):
        force = contact_linear_force_from_impulses(
            c,
            contact_normal,
            contact_world,
            contact_slot,
            contact_path,
            contact_slots_needed,
            world_impulses,
            mf_impulses,
            propagation_impulses,
            world_constraint_count,
            mf_constraint_count,
            propagation_constraint_count,
            inv_dt,
        )
    contact_f[c] = wp.spatial_vector(force, wp.vec3(0.0))


@wp.kernel
def subtract_arrays(a: wp.array[float], b: wp.array[float], out: wp.array[float]):
    i = wp.tid()
    out[i] = a[i] - b[i]


@wp.func
def _add_point_force(
    body: int,
    force: wp.vec3,
    point: wp.vec3,
    body_to_articulation: wp.array[int],
    articulation_origin: wp.array[wp.vec3],
    body_wrench: wp.array[wp.spatial_vector],
):
    """Add ``force`` at world ``point`` to ``body``'s wrench about its articulation origin."""
    if body >= 0:
        origin = wp.vec3()
        if body_to_articulation[body] >= 0:
            origin = articulation_origin[body_to_articulation[body]]
        wp.atomic_add(body_wrench, body, wp.spatial_vector(force, wp.cross(point - origin, force)))


@wp.kernel
def accumulate_contact_wrenches_from_impulses(
    contact_count: wp.array[wp.int32],
    rigid_contact_max: int,
    contact_point0: wp.array[wp.vec3],
    contact_point1: wp.array[wp.vec3],
    contact_normal: wp.array[wp.vec3],
    contact_shape0: wp.array[int],
    contact_shape1: wp.array[int],
    contact_thickness0: wp.array[float],
    contact_thickness1: wp.array[float],
    shape_body: wp.array[int],
    body_q: wp.array[wp.transform],
    body_to_articulation: wp.array[int],
    articulation_origin: wp.array[wp.vec3],
    contact_world: wp.array[wp.int32],
    contact_slot: wp.array[wp.int32],
    contact_path: wp.array[wp.int32],
    contact_slots_needed: wp.array[wp.int32],
    world_impulses: wp.array2d[wp.float32],
    mf_impulses: wp.array2d[wp.float32],
    propagation_impulses: wp.array2d[wp.float32],
    world_constraint_count: wp.array[wp.int32],
    mf_constraint_count: wp.array[wp.int32],
    propagation_constraint_count: wp.array[wp.int32],
    contact_shared_anchor: int,
    contact_friction_shared_anchor: int,
    friction_patches: FrictionPatches,
    inv_dt: float,
    # outputs
    body_contact_wrench: wp.array[wp.spatial_vector],
    dense_slot_contact: wp.array2d[int],
    propagation_slot_contact: wp.array2d[int],
):
    """Add each contact's solved force on its two bodies at the points its rows act on.

    Wrenches are world-frame force and torque about the body's articulation origin. With slot maps,
    dense and propagation contacts record their index at their normal slot for spin rows.
    """
    c = wp.tid()
    if c >= wp.min(contact_count[0], rigid_contact_max):
        return
    lam = contact_row_impulses(
        c,
        contact_world,
        contact_slot,
        contact_path,
        contact_slots_needed,
        world_impulses,
        mf_impulses,
        propagation_impulses,
        world_constraint_count,
        mf_constraint_count,
        propagation_constraint_count,
    )
    slot = contact_slot[c]
    if dense_slot_contact:
        if contact_path[c] == 0 and slot >= 0:
            dense_slot_contact[contact_world[c], slot] = c
    if propagation_slot_contact:
        if contact_path[c] == 2 and slot >= 0:
            propagation_slot_contact[contact_world[c], slot] = c
    if lam[0] == 0.0 and lam[1] == 0.0 and lam[2] == 0.0:
        return
    shape_a = contact_shape0[c]
    shape_b = contact_shape1[c]
    body_a = -1
    body_b = -1
    if shape_a >= 0:
        body_a = shape_body[shape_a]
    if shape_b >= 0:
        body_b = shape_body[shape_b]
    # The rows act along the B-to-A normal at the points the row builders use.
    normal = -contact_normal[c]
    point_a, point_b = _contact_points_world(
        c, body_a, body_b, normal, contact_point0, contact_point1, contact_thickness0, contact_thickness1, body_q
    )
    normal_a, normal_b = contact_row_points(
        c, 0, point_a, point_b, contact_shared_anchor, contact_friction_shared_anchor, friction_patches
    )
    friction_a, friction_b = contact_row_points(
        c, 1, point_a, point_b, contact_shared_anchor, contact_friction_shared_anchor, friction_patches
    )
    normal_force = lam[0] * inv_dt * normal
    tangent0, tangent1 = contact_tangent_basis(normal)
    friction_force = (lam[1] * tangent0 + lam[2] * tangent1) * inv_dt
    _add_point_force(body_a, normal_force, normal_a, body_to_articulation, articulation_origin, body_contact_wrench)
    _add_point_force(body_b, -normal_force, normal_b, body_to_articulation, articulation_origin, body_contact_wrench)
    _add_point_force(body_a, friction_force, friction_a, body_to_articulation, articulation_origin, body_contact_wrench)
    _add_point_force(
        body_b, -friction_force, friction_b, body_to_articulation, articulation_origin, body_contact_wrench
    )


@wp.kernel
def accumulate_torsion_wrenches_from_impulses(
    world_constraint_count: wp.array[wp.int32],
    world_row_type: wp.array2d[wp.int32],
    world_row_parent: wp.array2d[wp.int32],
    world_impulses: wp.array2d[wp.float32],
    dense_slot_contact: wp.array2d[int],
    path: int,
    contact_count: wp.array[wp.int32],
    rigid_contact_max: int,
    contact_world: wp.array[wp.int32],
    contact_slot: wp.array[wp.int32],
    contact_path: wp.array[wp.int32],
    contact_normal: wp.array[wp.vec3],
    contact_shape0: wp.array[int],
    contact_shape1: wp.array[int],
    shape_body: wp.array[int],
    inv_dt: float,
    # outputs
    body_contact_wrench: wp.array[wp.spatial_vector],
):
    """Add each spin row of family ``path`` (0 dense, 2 propagation) to its lead contact's bodies as a torque."""
    world, row = wp.tid()
    if row >= world_constraint_count[world] or world_row_type[world, row] != PGS_CONSTRAINT_TYPE_TORSION:
        return
    lead = world_row_parent[world, row]
    if lead < 0:
        return
    c = dense_slot_contact[world, lead]
    # The map is never cleared, so confirm the entry belongs to this step's lead contact.
    if c < 0 or c >= wp.min(contact_count[0], rigid_contact_max):
        return
    if contact_path[c] != path or contact_world[c] != world or contact_slot[c] != lead:
        return
    torque = world_impulses[world, row] * inv_dt * (-contact_normal[c])
    if contact_shape0[c] >= 0 and shape_body[contact_shape0[c]] >= 0:
        wp.atomic_add(body_contact_wrench, shape_body[contact_shape0[c]], wp.spatial_vector(wp.vec3(0.0), torque))
    if contact_shape1[c] >= 0 and shape_body[contact_shape1[c]] >= 0:
        wp.atomic_add(body_contact_wrench, shape_body[contact_shape1[c]], wp.spatial_vector(wp.vec3(0.0), -torque))


@wp.kernel
def accumulate_connect_wrenches_from_impulses(
    connect_slot: wp.array[int],
    connect_art: wp.array[int],
    connect_body_p: wp.array[int],
    connect_body_c: wp.array[int],
    connect_joint: wp.array[int],
    connect_rows: wp.array[int],
    joint_axis: wp.array[wp.vec3],
    joint_qd_start: wp.array[int],
    joint_X_p: wp.array[wp.transform],
    joint_X_c: wp.array[wp.transform],
    connect_at_midpoint: wp.array[int],
    connect_lever: wp.array2d[wp.vec3],
    connect_row_inv_norm: wp.array2d[float],
    art_to_world: wp.array[int],
    body_q: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    body_to_articulation: wp.array[int],
    articulation_origin: wp.array[wp.vec3],
    world_constraint_count: wp.array[wp.int32],
    world_row_type: wp.array2d[wp.int32],
    world_impulses: wp.array2d[wp.float32],
    inv_dt: float,
    # outputs
    body_contact_wrench: wp.array[wp.spatial_vector],
):
    """Add each loop closure's solved force along its world axes at the parent and child anchors.

    The row builder normalizes each axis row and stores the factor it applied, so a row impulse
    maps back to the force ``e * lambda * inv_norm / dt``: ``+`` on the parent and ``-`` on the
    child, at the points the row's Jacobian uses (the anchors' midpoint where the row builder set
    ``connect_at_midpoint``, otherwise each body's own anchor). A body of the closure's
    articulation takes the row builder's anchor offset from its COM, ``connect_lever``, placed at
    its COM about the articulation origin as the report's other terms are, so the reported torque
    about the COM is the one the solved row applied. At a midpoint both reactions take the
    parent's arm, so they add no couple. A prescribed parent outside the articulation takes its
    world anchor. A REVOLUTE closure's two hinge rows and a FIXED closure's three rotation rows
    map back to the couple ``e_i * lambda * inv_norm / dt`` the same way.
    """
    k = wp.tid()
    base_slot = connect_slot[k]
    if base_slot < 0:
        return
    world = art_to_world[connect_art[k]]
    body_p = connect_body_p[k]
    body_c = connect_body_c[k]
    joint = connect_joint[k]
    parent_in_articulation = body_p >= 0 and body_to_articulation[body_p] == connect_art[k]
    # A parent outside the articulation is prescribed, so its rows keep its own world anchor.
    p_a = wp.transform_get_translation(joint_X_p[joint])
    if body_p >= 0 and not parent_in_articulation:
        p_a = wp.transform_point(body_q[body_p], p_a)
    origin = articulation_origin[connect_art[k]]
    arm_a = wp.vec3(0.0)
    if parent_in_articulation:
        arm_a = wp.transform_point(body_q[body_p], body_com[body_p]) - origin + connect_lever[k, 0]
    arm_b = wp.transform_point(body_q[body_c], body_com[body_c]) - origin + connect_lever[k, 1]
    if connect_at_midpoint[k] != 0:
        # Both reactions act at the midpoint: one arm keeps their couple at zero.
        arm_b = arm_a
    for axis in range(3):
        slot = base_slot + axis
        if slot >= world_constraint_count[world] or world_row_type[world, slot] != PGS_CONSTRAINT_TYPE_CONNECT:
            continue
        inv_norm = connect_row_inv_norm[k, axis]
        if inv_norm == 0.0:
            continue
        e = wp.vec3(0.0)
        e[axis] = 1.0
        force = e * (world_impulses[world, slot] * inv_dt * inv_norm)
        if parent_in_articulation:
            wp.atomic_add(body_contact_wrench, body_p, wp.spatial_vector(force, wp.cross(arm_a, force)))
        else:
            _add_point_force(body_p, force, p_a, body_to_articulation, articulation_origin, body_contact_wrench)
        wp.atomic_add(body_contact_wrench, body_c, wp.spatial_vector(-force, wp.cross(arm_b, -force)))
    rows = connect_rows[k]
    if rows < 5:
        return
    dirs, _phi = _connect_rotation_rows(
        rows, body_p, body_c, joint, joint_axis, joint_qd_start, joint_X_p, joint_X_c, body_q
    )
    for i in range(rows - 3):
        slot = base_slot + 3 + i
        if slot >= world_constraint_count[world] or world_row_type[world, slot] != PGS_CONSTRAINT_TYPE_CONNECT:
            continue
        inv_norm = connect_row_inv_norm[k, 3 + i]
        if inv_norm == 0.0:
            continue
        torque = dirs[i] * (world_impulses[world, slot] * inv_dt * inv_norm)
        if body_p >= 0:
            wp.atomic_add(body_contact_wrench, body_p, wp.spatial_vector(wp.vec3(0.0), torque))
        wp.atomic_add(body_contact_wrench, body_c, wp.spatial_vector(wp.vec3(0.0), -torque))


@wp.kernel
def zero_unattached_parent_wrenches(
    body_to_articulation: wp.array[int],
    # outputs
    body_parent_f: wp.array[wp.spatial_vector],
):
    """Bodies outside every articulation have no inbound joint and transmit nothing."""
    body = wp.tid()
    if body_to_articulation[body] < 0:
        body_parent_f[body] = wp.spatial_vector()


@wp.kernel
def eval_post_solve_parent_wrenches(
    articulation_start: wp.array[int],
    articulation_joint_end: wp.array[int],
    joint_parent: wp.array[int],
    joint_child: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_dof_dim: wp.array2d[int],
    joint_S_s: wp.array[wp.spatial_vector],
    joint_qdd: wp.array[float],
    prescale: wp.array[float],
    inv_dt: float,
    body_fb_s: wp.array[wp.spatial_vector],
    body_f_ext: wp.array[wp.spatial_vector],
    body_contact_wrench: wp.array[wp.spatial_vector],
    body_flags: wp.array[wp.int32],
    body_q: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    body_mass: wp.array[float],
    body_inertia: wp.array[wp.mat33],
    articulation_origin: wp.array[wp.vec3],
    articulation_active: wp.array[int],
    # scratch
    body_a_s: wp.array[wp.spatial_vector],
    body_ft_s: wp.array[wp.spatial_vector],
    # outputs
    body_parent_f: wp.array[wp.spatial_vector],
):
    """Publish each body's incoming joint wrench consistent with the step's solved accelerations.

    Inverse dynamics runs with the post-solve acceleration, measured from the velocities the
    dynamics start from (``prescale`` holds what velocity-limit prescaling removed), on top of
    the start-of-step bias wrench ``body_fb_s``, and subtracts the applied and solved contact
    wrenches, so the result includes joint drives, limits and every contact impulse on the subtree.
    """
    articulation = wp.tid()
    if articulation_active[articulation] == 0:
        return
    start = articulation_start[articulation]
    end = articulation_joint_end[articulation]
    origin = articulation_origin[articulation]
    for i in range(start, end):
        parent = joint_parent[i]
        child = joint_child[i]
        a_s = wp.spatial_vector()
        if parent >= 0:
            a_s = body_a_s[parent]
        dof_start = joint_qd_start[i]
        for dof in range(dof_start, dof_start + joint_dof_dim[i, 0] + joint_dof_dim[i, 1]):
            qdd = joint_qdd[dof]
            if prescale:
                qdd += prescale[dof] * inv_dt
            a_s += joint_S_s[dof] * qdd
        body_a_s[child] = a_s
        body_ft_s[child] = wp.spatial_vector()
    for offset in range(end - start):
        i = end - offset - 1
        parent = joint_parent[i]
        child = joint_child[i]
        X_wb = body_q[child]
        com_world = wp.transform_point(X_wb, body_com[child])
        com_rel = com_world - origin
        mass = body_mass[child]
        com, inertia_origin = transform_com_inertia_terms(
            wp.transform(com_rel, wp.transform_get_rotation(X_wb)), mass, body_inertia[child]
        )
        f_s = _compute_body_net_wrench(
            child,
            body_ft_s[child]
            + mul_com_spatial_inertia(mass, com, inertia_origin, body_a_s[child])
            - body_contact_wrench[child],
            origin,
            body_fb_s,
            body_f_ext,
            body_flags,
            body_q,
            body_com,
        )
        if parent >= 0:
            body_ft_s[parent] = body_ft_s[parent] + f_s
        force = wp.spatial_top(f_s)
        body_parent_f[child] = wp.spatial_vector(force, wp.spatial_bottom(f_s) - wp.cross(com_rel, force))


@wp.func
def prepare_articulation_augmented_drives(
    articulation: int,
    articulation_start: wp.array[int],
    articulation_joint_end: wp.array[int],
    articulation_H_rows: wp.array[int],
    joint_type: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_q_start: wp.array[int],
    joint_dof_dim: wp.array2d[int],
    joint_q: wp.array[float],
    joint_qd: wp.array[float],
    joint_damping: wp.array[float],
    augment_drives: bool,
    joint_target_ke: wp.array[float],
    joint_target_kd: wp.array[float],
    joint_target_pos: wp.array[float],
    joint_target_q_start: wp.array[int],
    joint_target_vel: wp.array[float],
    joint_effort_limit: wp.array[float],
    max_dofs: int,
    dt: float,
    stiffness_theta: float,
    reset_tau: int,
    # outputs
    row_counts: wp.array[int],
    row_dof_index: wp.array[int],
    row_K: wp.array[float],
    tau: wp.array[float],
):
    """Prepare implicit drive/damping rows and the explicit drive force."""
    joint_start = articulation_start[articulation]
    joint_end = articulation_joint_end[articulation]
    if reset_tau != 0:
        dof_start = joint_qd_start[joint_start]
        dof_end = dof_start + articulation_H_rows[articulation]
        for dof_index in range(dof_start, dof_end):
            tau[dof_index] = 0.0

    if articulation_H_rows[articulation] == 0:
        row_counts[articulation] = 0
        return

    slot = int(0)
    for joint_index in range(joint_start, joint_end):
        type = joint_type[joint_index]
        if (
            type != JointType.PRISMATIC
            and type != JointType.REVOLUTE
            and type != JointType.D6
            and type != JointType.BALL
        ):
            continue

        axis_count = joint_dof_dim[joint_index, 0] + joint_dof_dim[joint_index, 1]
        qd_start = joint_qd_start[joint_index]
        coord_start = joint_q_start[joint_index]
        for axis in range(axis_count):
            if slot >= max_dofs:
                break
            dof_index = qd_start + axis
            ke = float(0.0)
            kd = float(0.0)
            if augment_drives and type != JointType.BALL:
                ke = joint_target_ke[dof_index]
                kd = joint_target_kd[dof_index]
            # Preserve the existing rule that a nonpositive drive diagonal is skipped.
            # Activity uses the backward-Euler diagonal, so it does not depend on theta.
            drive = augment_drives and type != JointType.BALL and (ke > 0.0 or kd > 0.0)
            drive = drive and ke * dt * dt + kd * dt > 0.0
            drive_K = float(0.0)
            if drive:
                # theta weights the end-of-step position in the spring force (1: backward Euler).
                drive_K = stiffness_theta * ke * dt * dt + kd * dt
            # The explicit -damping * qd remains in tau. This diagonal makes
            # its velocity dependence implicit without applying drive limits.
            K = drive_K + wp.max(joint_damping[dof_index], 0.0) * dt
            if not drive and K <= 0.0:
                continue

            u0 = float(0.0)
            if drive:
                q = joint_q[coord_start + axis]
                qd = joint_qd[dof_index]
                target_pos = joint_target_pos[joint_target_q_start[joint_index] + axis]
                u0 = -(ke * (q - target_pos + stiffness_theta * dt * qd) + kd * (qd - joint_target_vel[dof_index]))
                effort_limit = joint_effort_limit[dof_index]
                if effort_limit > 0.0:
                    u0 = wp.clamp(u0, -effort_limit, effort_limit)

            row_index = articulation * max_dofs + slot
            row_dof_index[row_index] = dof_index
            row_K[row_index] = K
            if reset_tau != 0:
                tau[dof_index] = u0
            else:
                tau[dof_index] = tau[dof_index] + u0
            slot += 1
            if slot >= max_dofs:
                break

    row_counts[articulation] = slot


@wp.kernel(module=_INVERSE_DYNAMICS_KERNEL_MODULE, enable_backward=False)
def eval_rigid_tau_and_augmented_drives(
    articulation_start: wp.array[int],
    articulation_joint_end: wp.array[int],
    articulation_H_rows: wp.array[int],
    joint_type: wp.array[int],
    joint_parent: wp.array[int],
    joint_child: wp.array[int],
    joint_articulation: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_q_start: wp.array[int],
    joint_dof_dim: wp.array2d[int],
    joint_f: wp.array[float],
    joint_q: wp.array[float],
    joint_qd: wp.array[float],
    joint_stiffness: wp.array[float],
    joint_rest_q: wp.array[float],
    joint_damping: wp.array[float],
    joint_S_s: wp.array[wp.spatial_vector],
    body_fb_s: wp.array[wp.spatial_vector],
    body_f_ext: wp.array[wp.spatial_vector],
    body_flags: wp.array[wp.int32],
    body_q: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    articulation_origin: wp.array[wp.vec3],
    drive_joint_qd: wp.array[float],
    augment_drives: bool,
    joint_target_ke: wp.array[float],
    joint_target_kd: wp.array[float],
    joint_target_pos: wp.array[float],
    joint_target_q_start: wp.array[int],
    joint_target_vel: wp.array[float],
    joint_effort_limit: wp.array[float],
    max_dofs: int,
    dt: float,
    stiffness_theta: float,
    articulation_active: wp.array[int],
    body_ft_s: wp.array[wp.spatial_vector],
    row_counts: wp.array[int],
    row_dof_index: wp.array[int],
    row_K: wp.array[float],
    tau: wp.array[float],
):
    """Accumulate articulation forces and augmented drives in one launch."""
    articulation = wp.tid()
    if articulation_active[articulation] == 0:
        return
    accumulate_articulation_tau(
        articulation,
        articulation_start,
        articulation_joint_end,
        joint_type,
        joint_parent,
        joint_child,
        joint_articulation,
        joint_qd_start,
        joint_q_start,
        joint_dof_dim,
        joint_f,
        joint_q,
        joint_qd,
        joint_stiffness,
        joint_rest_q,
        joint_damping,
        joint_S_s,
        body_fb_s,
        body_f_ext,
        body_flags,
        body_q,
        body_com,
        articulation_origin,
        0,
        body_ft_s,
        tau,
    )

    prepare_articulation_augmented_drives(
        articulation,
        articulation_start,
        articulation_joint_end,
        articulation_H_rows,
        joint_type,
        joint_qd_start,
        joint_q_start,
        joint_dof_dim,
        joint_q,
        drive_joint_qd,
        joint_damping,
        augment_drives,
        joint_target_ke,
        joint_target_kd,
        joint_target_pos,
        joint_target_q_start,
        joint_target_vel,
        joint_effort_limit,
        max_dofs,
        dt,
        stiffness_theta,
        0,
        row_counts,
        row_dof_index,
        row_K,
        tau,
    )


@wp.kernel
def build_mass_update_mask(
    interval: int,
    dt: float,
    mass_update_phase: wp.array[int],
    mass_update_requested: wp.array[int],
    articulation_active: wp.array[int],
    mass_update_mask: wp.array[int],
    mass_factor_dt: wp.array[float],
):
    """Advance the refresh cadence and check active factors, including during graph replay."""
    tid = wp.tid()
    phase = mass_update_phase[tid]
    flag = 1 if phase == 0 else 0
    # Ignore float-rounding jitter, but retain relative sensitivity for tiny timesteps.
    factor_dt = mass_factor_dt[tid]
    dt_changed = wp.abs(factor_dt - dt) > 1.0e-6 * wp.max(wp.abs(factor_dt), wp.abs(dt))
    if mass_update_requested[tid] != 0 or dt_changed:
        flag = 1
    if articulation_active[tid] == 0:
        flag = 0
    mass_update_mask[tid] = flag
    if flag != 0:
        mass_factor_dt[tid] = dt
    mass_update_phase[tid] = (phase + 1) % interval


# =============================================================================
# Bilateral Constraint Kernels (mimic and connect rows)
# =============================================================================
# Mimic rows enforce ``q_follower = coef0 + coef1 * q_leader`` between two DOFs of
# one articulation, one row per follower coordinate. Connect rows close a kinematic
# loop: three rows per loop-closing BALL, REVOLUTE or FIXED joint pin its parent and child
# anchors together, a REVOLUTE closure adds two hinge-axis rows and a FIXED closure three
# rotation rows. Both are bilateral equality rows with an unbounded impulse and the
# Baumgarte bias ``baumgarte * phi / dt``.
# Coefficients, enable flags and anchors are read from device arrays every step, so
# runtime changes need no re-initialization and stay compatible with CUDA graph capture.


@wp.func
def _reserve_bilateral_rows(
    world: int,
    row_count: int,
    max_constraints: int,
    world_slot_counter: wp.array[int],
    first_rejected_slot: wp.array[int],
    dropped_rows: wp.array[int],
    row_slot_mode: int,
    element_row_cursor: wp.array[int],
    element: int,
) -> int:
    """Reserve ``row_count`` consecutive rows of a world, or reject the whole group.

    A rejected group records its first slot so the row count is truncated before it,
    and counts its rows as dropped; the raised slot counter latches the overflow status.
    """
    slot = reserve_world_rows(row_slot_mode, world_slot_counter, world, row_count, element_row_cursor, element)
    if row_slot_mode == ROW_SLOTS_COUNT:
        return -1
    if slot + row_count <= max_constraints:
        return slot
    wp.atomic_min(first_rejected_slot, world, slot)
    wp.atomic_add(dropped_rows, world, row_count)
    return -1


@wp.kernel
def allocate_mimic_slots(
    mimic_equality: wp.array[int],
    equality_enabled: wp.array[wp.bool],
    mimic_world: wp.array[int],
    max_constraints: int,
    # outputs
    mimic_slot: wp.array[int],
    world_slot_counter: wp.array[int],
    first_rejected_slot: wp.array[int],
    dropped_rows: wp.array[int],
    row_slot_mode: int,
    element_row_cursor: wp.array[int],
):
    """Allocate one dense row per enabled mimic row.

    Launched with one thread per mimic row. A row from a disabled MuJoCo joint equality
    gets ``mimic_slot = -1``; joint-owned rows are always enabled.
    """
    k = wp.tid()
    mimic_slot[k] = -1
    equality = mimic_equality[k]
    if equality >= 0:
        if not equality_enabled[equality]:
            return
    mimic_slot[k] = _reserve_bilateral_rows(
        mimic_world[k],
        1,
        max_constraints,
        world_slot_counter,
        first_rejected_slot,
        dropped_rows,
        row_slot_mode,
        element_row_cursor,
        k,
    )


@wp.kernel
def populate_mimic_J_for_size(
    articulation_dof_start: wp.array[int],
    art_to_world: wp.array[int],
    group_to_art: wp.array[int],
    mimic_slot: wp.array[int],
    mimic_art_start: wp.array[int],
    mimic_art_list: wp.array[int],
    mimic_dof0: wp.array[int],
    mimic_dof1: wp.array[int],
    mimic_q0: wp.array[int],
    mimic_q1: wp.array[int],
    mimic_equality: wp.array[int],
    mimic_owner: wp.array[int],
    equality_polycoef: wp.array2d[float],
    joint_mimic_coeffs: wp.array[wp.vec2],
    joint_q: wp.array[float],
    # outputs
    J_group: wp.array3d[float],
    world_row_type: wp.array2d[int],
    world_row_parent: wp.array2d[int],
    world_row_mu: wp.array2d[float],
    world_phi: wp.array2d[float],
    world_target_velocity: wp.array2d[float],
):
    """Fill the Jacobian and metadata of the mimic rows of one size group.

    One thread per articulation of the group visits the articulation's range of the
    mimic table. The row is ``J = e_follower - coef1 * e_leader`` with the signed
    violation ``phi = q_follower - coef1 * q_leader - coef0``.
    """
    group_idx = wp.tid()
    art = group_to_art[group_idx]
    world = art_to_world[art]
    dof_start = articulation_dof_start[art]

    for m in range(mimic_art_start[art], mimic_art_start[art + 1]):
        k = mimic_art_list[m]
        slot = mimic_slot[k]
        if slot < 0:
            continue

        equality = mimic_equality[k]
        c0 = float(0.0)
        c1 = float(0.0)
        if equality >= 0:
            c0 = equality_polycoef[equality, 0]
            c1 = equality_polycoef[equality, 1]
        else:
            coeffs = joint_mimic_coeffs[mimic_owner[k]]
            c0 = coeffs[0]
            c1 = coeffs[1]

        # The construction-time plan guarantees two distinct DOFs of this articulation.
        J_group[group_idx, slot, mimic_dof0[k] - dof_start] = 1.0
        J_group[group_idx, slot, mimic_dof1[k] - dof_start] = -c1

        world_row_type[world, slot] = PGS_CONSTRAINT_TYPE_MIMIC
        world_row_parent[world, slot] = -1
        world_row_mu[world, slot] = 0.0
        world_phi[world, slot] = joint_q[mimic_q0[k]] - c1 * joint_q[mimic_q1[k]] - c0
        world_target_velocity[world, slot] = 0.0


@wp.kernel
def allocate_connect_slots(
    connect_joint: wp.array[int],
    connect_rows: wp.array[int],
    joint_enabled: wp.array[bool],
    connect_world: wp.array[int],
    max_constraints: int,
    # outputs
    connect_slot: wp.array[int],
    world_slot_counter: wp.array[int],
    first_rejected_slot: wp.array[int],
    dropped_rows: wp.array[int],
    row_slot_mode: int,
    element_row_cursor: wp.array[int],
):
    """Allocate consecutive dense rows per loop closure enabled in ``Model.joint_enabled``.

    A BALL closure takes three rows, a REVOLUTE closure five and a FIXED closure six (``connect_rows``). A
    closure that does not fit is dropped whole (``connect_slot = -1``) rather than
    enforced along some axes only.
    """
    k = wp.tid()
    connect_slot[k] = -1
    if not joint_enabled[connect_joint[k]]:
        return
    connect_slot[k] = _reserve_bilateral_rows(
        connect_world[k],
        connect_rows[k],
        max_constraints,
        world_slot_counter,
        first_rejected_slot,
        dropped_rows,
        row_slot_mode,
        element_row_cursor,
        k,
    )


@wp.func
def _connect_hinge_frame(
    body_p: int,
    body_c: int,
    joint: int,
    axis_local: wp.vec3,
    joint_X_p: wp.array[wp.transform],
    joint_X_c: wp.array[wp.transform],
    body_q: wp.array[wp.transform],
):
    """Return a REVOLUTE closure's world hinge axis in the parent and child anchor frames, and two normals.

    ``(a_p, a_c, e1, e2)``: ``e1`` and ``e2`` are the parent frame's images of a fixed orthonormal
    pair around the local axis, the two rotations the hinge forbids.
    """
    q_p = wp.transform_get_rotation(joint_X_p[joint])
    if body_p >= 0:
        q_p = wp.transform_get_rotation(body_q[body_p]) * q_p
    q_c = wp.transform_get_rotation(body_q[body_c]) * wp.transform_get_rotation(joint_X_c[joint])
    u = wp.normalize(axis_local)
    helper = wp.vec3(0.0, 0.0, 1.0)
    if wp.abs(u[2]) > 0.9:
        helper = wp.vec3(1.0, 0.0, 0.0)
    t1 = wp.normalize(wp.cross(u, helper))
    t2 = wp.cross(u, t1)
    return wp.quat_rotate(q_p, u), wp.quat_rotate(q_c, u), wp.quat_rotate(q_p, t1), wp.quat_rotate(q_p, t2)


@wp.func
def _connect_weld_rotation(
    body_p: int,
    body_c: int,
    joint: int,
    joint_X_p: wp.array[wp.transform],
    joint_X_c: wp.array[wp.transform],
    body_q: wp.array[wp.transform],
):
    """Return the world rotation vector [rad] of a FIXED closure's parent anchor frame relative to its child's.

    Its rate is ``omega_parent - omega_child`` for a small misalignment, the sign convention of the hinge rows.
    """
    q_p = wp.transform_get_rotation(joint_X_p[joint])
    if body_p >= 0:
        q_p = wp.transform_get_rotation(body_q[body_p]) * q_p
    q_c = wp.transform_get_rotation(body_q[body_c]) * wp.transform_get_rotation(joint_X_c[joint])
    q = q_p * wp.quat_inverse(q_c)
    v = wp.vec3(q[0], q[1], q[2])
    w = q[3]
    if w < 0.0:
        v = -v
        w = -w
    s = wp.length(v)
    if s < 1.0e-9:
        return 2.0 * v
    return v * (2.0 * wp.atan2(s, w) / s)


@wp.func
def _connect_rotation_rows(
    rows: int,
    body_p: int,
    body_c: int,
    joint: int,
    joint_axis: wp.array[wp.vec3],
    joint_qd_start: wp.array[int],
    joint_X_p: wp.array[wp.transform],
    joint_X_c: wp.array[wp.transform],
    body_q: wp.array[wp.transform],
):
    """Return the directions (matrix rows) and position errors of a closure's rotation rows.

    REVOLUTE (5 rows): the two normals of the live hinge axis, realigning toward the nearer axis direction.
    FIXED (6 rows): the three world axes, ``phi = r`` with ``r`` the weld's rotation vector.
    """
    if rows == 5:
        a_p, a_c, e1, e2 = _connect_hinge_frame(
            body_p, body_c, joint, joint_axis[joint_qd_start[joint]], joint_X_p, joint_X_c, body_q
        )
        misalign = wp.cross(a_c, a_p)
        # A closure has no joint coordinate, so it holds the hinge line and realigns toward the nearer direction.
        if wp.dot(a_c, a_p) < 0.0:
            misalign = -misalign
        return wp.matrix_from_rows(e1, e2, wp.vec3(0.0)), wp.vec3(wp.dot(e1, misalign), wp.dot(e2, misalign), 0.0)
    return wp.identity(n=3, dtype=float), _connect_weld_rotation(body_p, body_c, joint, joint_X_p, joint_X_c, body_q)


@wp.func
def _accumulate_angular_jacobian_row(
    body: int,
    sign: float,
    axis: wp.vec3,
    body_to_joint: wp.array[int],
    joint_ancestor: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_S_s: wp.array[wp.spatial_vector],
    dof_start: int,
    group_idx: int,
    row: int,
    J_group: wp.array3d[float],
):
    """Add ``sign * axis . omega(body)`` to a Jacobian row by walking up the body's tree."""
    curr = body_to_joint[body]
    while curr != -1:
        for d in range(joint_qd_start[curr], joint_qd_start[curr + 1]):
            S = joint_S_s[d]
            J_group[group_idx, row, d - dof_start] += sign * wp.dot(axis, wp.vec3(S[3], S[4], S[5]))
        curr = joint_ancestor[curr]


CONNECT_PHI_MAX = wp.constant(0.5)
"""Bound on a closure row's normalized ``phi``, a numerical safeguard for gaps along nearly degenerate rows."""


@wp.func
def _finish_connect_row(
    group_idx: int,
    slot: int,
    n_dofs: int,
    world: int,
    phi: float,
    target: float,
    J_group: wp.array3d[float],
    world_row_type: wp.array2d[int],
    world_row_parent: wp.array2d[int],
    world_row_mu: wp.array2d[float],
    world_phi: wp.array2d[float],
    world_target_velocity: wp.array2d[float],
) -> float:
    """Normalize a connect row's Jacobian, ``phi`` and target, write its metadata, and return the factor applied.

    A row with ``|J|^2 <= 1e-8`` or a NaN norm is left inert and returns zero.
    """
    norm_sq = float(0.0)
    for d in range(n_dofs):
        norm_sq += J_group[group_idx, slot, d] * J_group[group_idx, slot, d]
    row_phi = phi
    row_target = target
    inv_norm = float(0.0)
    if norm_sq > 1.0e-8:
        inv_norm = 1.0 / wp.sqrt(norm_sq)
        for d in range(n_dofs):
            J_group[group_idx, slot, d] *= inv_norm
        row_phi *= inv_norm
        row_target *= inv_norm
    else:
        for d in range(n_dofs):
            J_group[group_idx, slot, d] = 0.0
        row_phi = 0.0
        row_target = 0.0
    world_row_type[world, slot] = PGS_CONSTRAINT_TYPE_CONNECT
    world_row_parent[world, slot] = -1
    world_row_mu[world, slot] = 0.0
    world_phi[world, slot] = row_phi
    world_target_velocity[world, slot] = row_target
    return inv_norm


@wp.func
def _saturate_closure_phi(world: int, base_slot: int, rows: int, peak: float, world_phi: wp.array2d[float]):
    """Scale a closure's finite normalized errors together when the largest, ``peak``, exceeds ``CONNECT_PHI_MAX``."""
    if peak > CONNECT_PHI_MAX:
        scale = CONNECT_PHI_MAX / peak
        # A non-finite error passes through so a bad anchor reaches the state's finiteness checks.
        for i in range(rows):
            phi = world_phi[world, base_slot + i]
            if wp.isfinite(phi):
                world_phi[world, base_slot + i] = phi * scale


@wp.func
def _walk_has_free_dof(
    body: int,
    body_to_joint: wp.array[int],
    joint_ancestor: wp.array[int],
    joint_qd_start: wp.array[int],
    kinematic_dof_mask: wp.array[int],
) -> bool:
    """Return whether a body's ancestor walk has a DOF that is not kinematic."""
    curr = body_to_joint[body]
    while curr != -1:
        for d in range(joint_qd_start[curr], joint_qd_start[curr + 1]):
            if kinematic_dof_mask[d] == 0:
                return True
        curr = joint_ancestor[curr]
    return False


@wp.func
def _closure_anchor_parts(
    body: int,
    anchor: wp.vec3,
    body_q: wp.array[wp.transform],
    body_to_articulation: wp.array[int],
    body_rel_t: wp.array[wp.vec3],
    articulation_ref_t: wp.array[wp.vec3],
):
    """Split a closure anchor's world position [m] into a reference point and a small offset.

    A body of an articulation takes that articulation's reference and its root-relative position
    (:func:`eval_body_relative_poses`); the world (``body < 0``) takes the anchor itself; a body
    outside every articulation takes its ``body_q`` position. The offset is the rest.
    """
    if body < 0:
        return anchor, wp.vec3(0.0, 0.0, 0.0)
    X = body_q[body]
    offset = wp.quat_rotate(wp.transform_get_rotation(X), anchor)
    art = body_to_articulation[body]
    if art >= 0:
        return articulation_ref_t[art], body_rel_t[body] + offset
    return wp.transform_get_translation(X), offset


@wp.func
def _closure_dof_point_velocity(S: wp.spatial_vector, joint_type: int, pivot: wp.vec3, point: wp.vec3) -> wp.vec3:
    """Velocity [m/s per unit qd] of ``point`` from one DOF with motion subspace ``S``.

    ``point`` and ``pivot`` (the joint's rotation center: the child COM for FREE and DISTANCE) are
    relative to the articulation origin. A rotation DOF turns ``point`` about ``pivot`` taken from
    root-relative poses: ``S`` places its axis at the world position rounded to float32, which far
    from the origin would not match a root-relative ``point``.
    """
    lin = wp.vec3(S[0], S[1], S[2])
    ang = wp.vec3(S[3], S[4], S[5])
    if (
        joint_type == JointType.REVOLUTE
        or joint_type == JointType.BALL
        or joint_type == JointType.D6
        or joint_type == JointType.FREE
        or joint_type == JointType.DISTANCE
    ) and wp.length_sq(ang) > 0.0:
        return wp.cross(ang, point - pivot)
    return lin + wp.cross(ang, point)


@wp.func
def _closure_dof_pivot(
    joint: int,
    joint_type: wp.array[int],
    joint_child: wp.array[int],
    joint_pivot_rel_t: wp.array[wp.vec3],
    body_rel_t: wp.array[wp.vec3],
    body_q: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    origin: wp.vec3,
) -> wp.vec3:
    """Rotation center [m] of ``joint``'s DOFs relative to the articulation origin, from root-relative poses."""
    type = joint_type[joint]
    if type == JointType.FREE or type == JointType.DISTANCE:
        # A FREE/DISTANCE twist turns about the child COM (see ``compute_link_kinematics``).
        child = joint_child[joint]
        return body_rel_t[child] + wp.quat_rotate(wp.transform_get_rotation(body_q[child]), body_com[child]) - origin
    return joint_pivot_rel_t[joint] - origin


CONNECT_MAX_ROWS = 6
"""Rows of the largest closure (FIXED); the connect kernel runs this many threads per closure."""


@wp.kernel
def populate_connect_J_for_size(
    articulation_dof_start: wp.array[int],
    art_to_world: wp.array[int],
    group_to_art: wp.array[int],
    art_group_idx: wp.array[int],
    n_dofs: int,
    connect_slot: wp.array[int],
    connect_art: wp.array[int],
    connect_joint: wp.array[int],
    connect_body_p: wp.array[int],
    connect_body_c: wp.array[int],
    connect_rows: wp.array[int],
    joint_axis: wp.array[wp.vec3],
    joint_X_p: wp.array[wp.transform],
    joint_X_c: wp.array[wp.transform],
    connect_parent_prescribed: wp.array[int],
    kinematic_dof_mask: wp.array[int],
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_com: wp.array[wp.vec3],
    body_to_joint: wp.array[int],
    joint_ancestor: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_S_s: wp.array[wp.spatial_vector],
    body_rel_t: wp.array[wp.vec3],
    articulation_ref_t: wp.array[wp.vec3],
    joint_pivot_rel_t: wp.array[wp.vec3],
    joint_type: wp.array[int],
    articulation_start: wp.array[int],
    joint_child: wp.array[int],
    body_to_articulation: wp.array[int],
    # outputs
    J_group: wp.array3d[float],
    world_row_type: wp.array2d[int],
    world_row_parent: wp.array2d[int],
    world_row_mu: wp.array2d[float],
    world_phi: wp.array2d[float],
    world_target_velocity: wp.array2d[float],
    connect_row_inv_norm: wp.array2d[float],
    connect_at_midpoint: wp.array[int],
    connect_lever: wp.array2d[wp.vec3],
):
    """Fill the Jacobian and metadata of the connect rows of one size group.

    One thread per closure row (``CONNECT_MAX_ROWS`` threads per closure) writes the rows of
    the closures owned by an articulation of this group; ``art_group_idx`` maps an
    articulation to its index within its size group. A closure has three point rows: for world axis ``e``, ``phi = e . (p_A - p_B)`` and
    ``J = e . (J_point(parent, p_M) - J_point(child, p_M))``, built with the ancestor
    walk of the contact rows. ``p_M`` is the midpoint of the two anchors, so each impulse
    pair acts at one world point and adds no couple while the closure is open. Once the
    closure is satisfied this is the per-anchor Jacobian. Shared ancestors cancel. The
    anchors are the translations of the closure joint's ``joint_X_p`` / ``joint_X_c``,
    read every step. If either body's ancestor walk has no non-kinematic DOF (such as a
    fixed or kinematic root of the articulation), only one side takes the impulse, so each
    body keeps its own anchor. ``connect_at_midpoint`` records the choice for the force report.

    A prescribed parent (a kinematic body outside the child's articulation, or the world
    when ``connect_body_p[k] < 0``) contributes no DOFs and takes no reaction, so the row
    keeps each body's own anchor: ``J = -e . J_point(child, p_B)``, and the parent's
    velocity at ``p_A`` enters the row target (``J v = -e . v_A``).

    A REVOLUTE closure adds two rows ``J = e_i . (omega_parent - omega_child)`` for the two
    directions ``e_i`` perpendicular to the hinge axis, with ``phi_i = e_i . (a_child x a_parent)``,
    the small rotation that realigns the child's hinge axis with the parent's, or with its reverse
    when they are more than 90 degrees apart. The axis is read from ``Model.joint_axis`` every step.
    A FIXED (weld) closure adds three rows, one per world axis ``e_k``, with ``phi_k = e_k . r`` and
    ``r`` the rotation vector of the parent anchor frame relative to the child's. These rows are
    pure couples.

    Each row is normalized. On a planar linkage one axis is nearly redundant with the
    tree (``|J|`` around ``1e-4``), and an unnormalized row would relax a real velocity
    error against a near-zero diagonal. Degenerate rows are left inert (zero ``J``,
    ``phi`` and target). ``connect_row_inv_norm`` keeps each row's factor (zero when
    inert) so a solved impulse maps back to a force. The normalized error is ``phi / |J|``;
    near a singular configuration ``|J|`` is small, and an open gap along that row asks for a
    joint-space speed of ``baumgarte * phi / (dt |J|)``. :func:`saturate_connect_phi` then
    saturates each closure's finite normalized errors together at ``CONNECT_PHI_MAX``: all of its
    rows (point, hinge and weld rows alike) are scaled by one factor so the largest is at most that
    bound, which bounds the closure's Baumgarte position correction and keeps its direction; ``J``,
    the target velocity and the force mapping are unchanged. On a row that is not degenerate, a
    non-finite normalized error passes through unscaled.

    The gap and lever arms are measured from the articulation's reference point
    ``articulation_ref_t`` (see :func:`eval_body_relative_poses`), not from world positions.
    Each anchor is a reference plus a small offset: a body of an articulation (the closure's, or
    a kinematic parent's) takes that articulation's reference and its root-relative position
    ``body_rel_t``; the world anchor of a world-parent closure is its own reference; a body
    outside every articulation takes its ``body_q`` position. The large parts are subtracted first, which is exact for nearby points,
    and only then the offsets are added. The world poses of an articulation far from the origin
    carry the float32 rounding of its position, which the gap of two nearby anchors would
    inherit and the normalization above would amplify. A rotation DOF turns the anchors about its
    joint's pivot from the same relative poses (``joint_pivot_rel_t``, or the child COM for FREE
    and DISTANCE joints), so an anchor on a hinge axis stays inert there too. ``connect_lever`` keeps the parent and child anchors relative to
    each body's COM, for the force report.
    """
    tid = wp.tid()
    k = tid // CONNECT_MAX_ROWS
    r = tid - k * CONNECT_MAX_ROWS
    if r >= connect_rows[k]:
        return
    art = connect_art[k]
    group_idx = art_group_idx[art]
    if group_idx < 0 or group_idx >= group_to_art.shape[0]:
        return
    if group_to_art[group_idx] != art:
        return
    base_slot = connect_slot[k]
    if base_slot < 0:
        return
    world = art_to_world[art]
    dof_start = articulation_dof_start[art]

    body_p = connect_body_p[k]
    body_c = connect_body_c[k]
    prescribed = connect_parent_prescribed[k] != 0
    joint = connect_joint[k]
    anchor_p = wp.transform_get_translation(joint_X_p[joint])
    v_a = wp.vec3(0.0, 0.0, 0.0)
    if body_p >= 0 and prescribed:
        # The anchor velocity of a prescribed parent comes from its body twist.
        twist = body_qd[body_p]
        lever = wp.quat_rotate(wp.transform_get_rotation(body_q[body_p]), anchor_p - body_com[body_p])
        v_a = wp.spatial_top(twist) + wp.cross(wp.spatial_bottom(twist), lever)
    # Each anchor as a large reference part plus a small offset, measured in the frame of the
    # articulation's reference point.
    frame_t = articulation_ref_t[art]
    root = joint_child[articulation_start[art]]
    origin = body_rel_t[root] + wp.quat_rotate(wp.transform_get_rotation(body_q[root]), body_com[root])
    big_a, small_a = _closure_anchor_parts(
        body_p, anchor_p, body_q, body_to_articulation, body_rel_t, articulation_ref_t
    )
    big_b, small_b = _closure_anchor_parts(
        body_c,
        wp.transform_get_translation(joint_X_c[joint]),
        body_q,
        body_to_articulation,
        body_rel_t,
        articulation_ref_t,
    )
    rel_a = (big_a - frame_t) + small_a - origin
    rel_b = (big_b - frame_t) + small_b - origin
    delta = (big_a - big_b) + (small_a - small_b)
    at_midpoint = (
        not prescribed
        and _walk_has_free_dof(body_p, body_to_joint, joint_ancestor, joint_qd_start, kinematic_dof_mask)
        and _walk_has_free_dof(body_c, body_to_joint, joint_ancestor, joint_qd_start, kinematic_dof_mask)
    )
    if at_midpoint:
        # Both walks take their lever arm from the anchors' midpoint, so the impulse pair
        # is not a couple across an open closure.
        rel_a = rel_a - 0.5 * delta
        rel_b = rel_a
    if r == 0:
        connect_at_midpoint[k] = int(at_midpoint)
        # The force report places each lever at its body's COM, in the frame of its other terms.
        if body_p >= 0 and not prescribed:
            com_a = body_rel_t[body_p] + wp.quat_rotate(wp.transform_get_rotation(body_q[body_p]), body_com[body_p])
            connect_lever[k, 0] = rel_a - (com_a - origin)
        com_b = body_rel_t[body_c] + wp.quat_rotate(wp.transform_get_rotation(body_q[body_c]), body_com[body_c])
        connect_lever[k, 1] = rel_b - (com_b - origin)

    if r < 3:
        axis = r
        slot = base_slot + axis
        e = wp.vec3(0.0, 0.0, 0.0)
        e[axis] = 1.0
        target = float(0.0)

        # Both walks accumulate into the row, which the caller zeroed this step.
        if prescribed:
            target = -wp.dot(e, v_a)
        else:
            curr = body_to_joint[body_p]
            while curr != -1:
                pivot = _closure_dof_pivot(
                    curr, joint_type, joint_child, joint_pivot_rel_t, body_rel_t, body_q, body_com, origin
                )
                for d in range(joint_qd_start[curr], joint_qd_start[curr + 1]):
                    v = _closure_dof_point_velocity(joint_S_s[d], joint_type[curr], pivot, rel_a)
                    J_group[group_idx, slot, d - dof_start] += wp.dot(e, v)
                curr = joint_ancestor[curr]
        curr = body_to_joint[body_c]
        while curr != -1:
            pivot = _closure_dof_pivot(
                curr, joint_type, joint_child, joint_pivot_rel_t, body_rel_t, body_q, body_com, origin
            )
            for d in range(joint_qd_start[curr], joint_qd_start[curr + 1]):
                v = _closure_dof_point_velocity(joint_S_s[d], joint_type[curr], pivot, rel_b)
                J_group[group_idx, slot, d - dof_start] -= wp.dot(e, v)
            curr = joint_ancestor[curr]

        connect_row_inv_norm[k, axis] = _finish_connect_row(
            group_idx,
            slot,
            n_dofs,
            world,
            delta[axis],
            target,
            J_group,
            world_row_type,
            world_row_parent,
            world_row_mu,
            world_phi,
            world_target_velocity,
        )
        return

    rows = connect_rows[k]
    dirs, phis = _connect_rotation_rows(
        rows, body_p, body_c, joint, joint_axis, joint_qd_start, joint_X_p, joint_X_c, body_q
    )
    omega_a = wp.vec3(0.0, 0.0, 0.0)
    if prescribed and body_p >= 0:
        omega_a = wp.spatial_bottom(body_qd[body_p])
    # Rotation rows: two hinge-alignment rows for REVOLUTE, three weld rows for FIXED.
    i = r - 3
    slot = base_slot + 3 + i
    e = dirs[i]
    target = float(0.0)
    if prescribed:
        target = -wp.dot(e, omega_a)
    else:
        _accumulate_angular_jacobian_row(
            body_p,
            1.0,
            e,
            body_to_joint,
            joint_ancestor,
            joint_qd_start,
            joint_S_s,
            dof_start,
            group_idx,
            slot,
            J_group,
        )
    _accumulate_angular_jacobian_row(
        body_c,
        -1.0,
        e,
        body_to_joint,
        joint_ancestor,
        joint_qd_start,
        joint_S_s,
        dof_start,
        group_idx,
        slot,
        J_group,
    )
    connect_row_inv_norm[k, 3 + i] = _finish_connect_row(
        group_idx,
        slot,
        n_dofs,
        world,
        phis[i],
        target,
        J_group,
        world_row_type,
        world_row_parent,
        world_row_mu,
        world_phi,
        world_target_velocity,
    )


@wp.kernel
def saturate_connect_phi(
    connect_slot: wp.array[int],
    connect_art: wp.array[int],
    connect_rows: wp.array[int],
    art_group_idx: wp.array[int],
    art_to_world: wp.array[int],
    # outputs
    world_phi: wp.array2d[float],
):
    """Scale each closure's finite normalized errors together so the largest is at most ``CONNECT_PHI_MAX``.

    Runs after :func:`populate_connect_J_for_size` has written every row of the closure. One thread per closure.
    """
    k = wp.tid()
    base_slot = connect_slot[k]
    if base_slot < 0:
        return
    art = connect_art[k]
    if art_group_idx[art] < 0:
        return
    world = art_to_world[art]
    rows = connect_rows[k]
    peak = float(0.0)
    for i in range(rows):
        a = wp.abs(world_phi[world, base_slot + i])
        if wp.isfinite(a) and a > peak:
            peak = a
    _saturate_closure_phi(world, base_slot, rows, peak, world_phi)


# =============================================================================
# Bilateral Pre-elimination Kernels
# =============================================================================
# Fold the bilateral rows B of an articulation into the response of its other rows
# (a Schur complement): with Y_B = H^-1 J_B^T and S = J_B Y_B (+ regularization),
# every other row's response becomes Y'_i = Y_i - Y_B S^-1 (J_B Y_i), so J_B Y'_i is
# only a regularization residual and sweep impulses nearly preserve the closures. The
# corrected row diagonals follow from the unchanged J Y diagonal pass. The predictor
# velocity is projected once (J_B v + b_B ~ 0, up to the same residual), which replaces
# the Baumgarte work of the eliminated rows.

PREELIM_MAX_ROWS = 8
"""Per-articulation capacity of the pre-eliminated bilateral block, for example one
mimic row plus two three-row loop closures of a parallel gripper."""

_preelim_vec = wp.types.vector(length=PREELIM_MAX_ROWS, dtype=wp.float32)


@wp.func
def preelim_solve(
    n: int,
    L: wp.array[float],
    L_start: int,
    b: _preelim_vec,
) -> _preelim_vec:
    """Solve ``(L L^T) x = b`` for a packed per-articulation Cholesky factor."""
    x = _preelim_vec()
    for i in range(n):
        s = b[i]
        for j in range(i):
            s -= L[L_start + dense_index(n, i, j)] * x[j]
        x[i] = s / L[L_start + dense_index(n, i, i)]
    for ii in range(n):
        i = n - 1 - ii
        s = x[i]
        for j in range(i + 1, n):
            s -= L[L_start + dense_index(n, j, i)] * x[j]
        x[i] = s / L[L_start + dense_index(n, i, i)]
    return x


@wp.kernel
def preelim_setup_for_size(
    group_to_art: wp.array[int],
    art_to_preelim: wp.array[int],
    mimic_slot: wp.array[int],
    mimic_art_start: wp.array[int],
    mimic_art_list: wp.array[int],
    n_mimic: int,
    connect_slot: wp.array[int],
    connect_art: wp.array[int],
    connect_rows: wp.array[int],
    n_connect: int,
    J_group: wp.array3d[float],
    Y_group: wp.array3d[float],
    n_dofs: int,
    reg_rel: float,
    reg_floor: float,
    # outputs
    preelim_slots: wp.array[int],
    preelim_nB: wp.array[int],
    S_scratch: wp.array[float],
    reg: wp.array[float],
    LS: wp.array[float],
):
    """Gather the bilateral block of each articulation, form ``S = J_B Y_B`` and factor it.

    One thread per articulation of the group, after ``Y = H^-1 J^T``. Ownership comes
    from the per-row articulation tables, not from the per-world row type, which would
    admit zero rows of other articulations and make ``S`` singular. Zero rows (inert
    degenerate connect axes) are dropped for the same reason.
    """
    group_idx = wp.tid()
    art = group_to_art[group_idx]
    pe = art_to_preelim[art]
    if pe < 0:
        return
    base = pe * PREELIM_MAX_ROWS

    n = int(0)
    if n_mimic > 0:
        for m in range(mimic_art_start[art], mimic_art_start[art + 1]):
            k = mimic_art_list[m]
            if mimic_slot[k] >= 0 and n < PREELIM_MAX_ROWS:
                preelim_slots[base + n] = mimic_slot[k]
                n += 1
    for k in range(n_connect):
        if connect_art[k] == art and connect_slot[k] >= 0:
            for a in range(connect_rows[k]):
                if n < PREELIM_MAX_ROWS:
                    preelim_slots[base + n] = connect_slot[k] + a
                    n += 1

    m = int(0)
    for p in range(n):
        s = preelim_slots[base + p]
        nrm = float(0.0)
        for d in range(n_dofs):
            nrm += J_group[group_idx, s, d] * J_group[group_idx, s, d]
        if nrm > 1.0e-10:
            preelim_slots[base + m] = s
            m += 1
    for p in range(m, PREELIM_MAX_ROWS):
        preelim_slots[base + p] = -1
    preelim_nB[pe] = m
    if m == 0:
        return

    s_base = pe * PREELIM_MAX_ROWS * PREELIM_MAX_ROWS
    for p in range(m):
        sp = preelim_slots[base + p]
        for q in range(m):
            sq = preelim_slots[base + q]
            acc = float(0.0)
            for d in range(n_dofs):
                acc += J_group[group_idx, sp, d] * Y_group[group_idx, sq, d]
            S_scratch[s_base + dense_index(m, p, q)] = acc

    # Relative diagonal regularization. A planar four-bar closure has a nearly dependent
    # axis whose last pivot is float32 cancellation noise; an absolute epsilon below the
    # Delassus scale of light links can turn it negative. Scaling by each row's own
    # diagonal keeps the factor positive definite at any mass scale and leaves the
    # redundant axis slightly soft, a direction the tree already enforces.
    for p in range(m):
        reg[base + p] = reg_rel * S_scratch[s_base + dense_index(m, p, p)] + reg_floor

    dense_cholesky(m, S_scratch, reg, s_base, base, LS)


@wp.kernel
def preelim_correct_Y_for_size(
    group_to_art: wp.array[int],
    art_to_world: wp.array[int],
    art_to_preelim: wp.array[int],
    constraint_count: wp.array[int],
    preelim_slots: wp.array[int],
    preelim_nB: wp.array[int],
    LS: wp.array[float],
    J_group: wp.array3d[float],
    n_dofs: int,
    max_constraints: int,
    n_arts: int,
    # outputs
    Y_group: wp.array3d[float],
):
    """Correct the response of every row outside the block: ``Y_i -= Y_B (S + R)^-1 (J_B Y_i)``.

    One thread per (articulation, row). Rows of the block keep their response for the
    projection and stay in the sweep, where they only see the small residual that the
    regularization ``R`` leaves, see :func:`preelim_project_velocity_for_size`.
    """
    idx = wp.tid()
    group_idx = idx // max_constraints
    i = idx % max_constraints
    if group_idx >= n_arts:
        return
    art = group_to_art[group_idx]
    pe = art_to_preelim[art]
    if pe < 0:
        return
    world = art_to_world[art]
    if i >= constraint_count[world]:
        return
    base = pe * PREELIM_MAX_ROWS
    m = preelim_nB[pe]
    if m == 0:
        return
    for p in range(m):
        if preelim_slots[base + p] == i:
            return

    w = _preelim_vec()
    nonzero = int(0)
    for p in range(m):
        sp = preelim_slots[base + p]
        acc = float(0.0)
        for d in range(n_dofs):
            acc += J_group[group_idx, sp, d] * Y_group[group_idx, i, d]
        w[p] = acc
        if acc != 0.0:
            nonzero = 1
    if nonzero == 0:
        return

    z = preelim_solve(m, LS, pe * PREELIM_MAX_ROWS * PREELIM_MAX_ROWS, w)

    for d in range(n_dofs):
        acc = float(0.0)
        for p in range(m):
            acc += Y_group[group_idx, preelim_slots[base + p], d] * z[p]
        Y_group[group_idx, i, d] -= acc


@wp.kernel
def preelim_project_velocity_for_size(
    group_to_art: wp.array[int],
    art_to_world: wp.array[int],
    art_to_preelim: wp.array[int],
    articulation_dof_start: wp.array[int],
    preelim_slots: wp.array[int],
    preelim_nB: wp.array[int],
    LS: wp.array[float],
    J_group: wp.array3d[float],
    Y_group: wp.array3d[float],
    world_rhs: wp.array2d[float],
    n_dofs: int,
    # outputs
    v_out: wp.array[float],
):
    """Project the predictor velocity once: ``v -= Y_B (S + R)^-1 (J_B v + b_B)``.

    Runs after the solve velocity is seeded with the predictor. ``R`` is the diagonal
    regularization of :func:`preelim_setup_for_size`, so the projection is not exact:
    afterwards ``J_B v + b_B = R (S + R)^-1 (J_B v_0 + b_B)`` for the predictor ``v_0``,
    and a corrected response ``Y_i`` still changes ``J_B v`` by ``R (S + R)^-1 J_B Y_i``
    per unit impulse. The bilateral rows stay in the sweep and reduce this residual. Each
    thread owns one articulation's DOF range.
    """
    group_idx = wp.tid()
    art = group_to_art[group_idx]
    pe = art_to_preelim[art]
    if pe < 0:
        return
    m = preelim_nB[pe]
    if m == 0:
        return
    base = pe * PREELIM_MAX_ROWS
    world = art_to_world[art]
    dof_start = articulation_dof_start[art]

    r = _preelim_vec()
    for p in range(m):
        sp = preelim_slots[base + p]
        acc = world_rhs[world, sp]
        for d in range(n_dofs):
            acc += J_group[group_idx, sp, d] * v_out[dof_start + d]
        r[p] = acc

    z = preelim_solve(m, LS, pe * PREELIM_MAX_ROWS * PREELIM_MAX_ROWS, r)

    for d in range(n_dofs):
        acc = float(0.0)
        for p in range(m):
            acc += Y_group[group_idx, preelim_slots[base + p], d] * z[p]
        if acc != 0.0:
            v_out[dof_start + d] -= acc


# =============================================================================
# Joint Velocity-Limit Constraint Kernels
# =============================================================================
# These kernels clamp per-DOF joint speeds. They reuse the allocation / populate
# shape of the joint-position-limit kernels; a finite velocity limit allocates
# both bounds once the speed reaches the activation fraction of the limit.


@wp.kernel
def allocate_joint_velocity_limit_slots(
    articulation_start: wp.array[int],
    articulation_joint_end: wp.array[int],
    articulation_dof_start: wp.array[int],
    articulation_H_rows: wp.array[int],
    joint_type: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_dof_dim: wp.array2d[int],
    joint_velocity_limit: wp.array[float],
    joint_qd: wp.array[float],
    velocity_limit_activation_fraction: float,
    drive_slot: wp.array[int],
    skip_driven: int,
    art_to_world: wp.array[int],
    max_constraints: int,
    articulation_rows_active: wp.array[int],
    velocity_limit_slot: wp.array[int],
    velocity_limit_sign: wp.array[float],
    world_slot_counter: wp.array[int],
    row_slot_mode: int,
    element_row_cursor: wp.array[int],
):
    """Allocate lower/upper velocity-limit rows for every finitely limited DOF.

    For each non-locked DOF of a PRISMATIC / REVOLUTE / D6 joint
    with a finite, positive ``joint_velocity_limit[i]``, two slots are reserved in
    the per-world counter. The sign encodes which side of the bilateral box
    ``[-qdot_max, +qdot_max]`` each row enforces:

    * ``sign = +1`` — lower-limit violation (``qdot_i < -qdot_max``). The row
      pushes velocity back up (``J = +e_i``, ``target_vel = -qdot_max``).
    * ``sign = -1`` — upper-limit violation (``qdot_i > +qdot_max``). The row
      pushes velocity back down (``J = -e_i``, ``target_vel = -qdot_max``).

    The matrix-free solver treats these rows as stateless PhysX-style clamp
    rows: satisfied sides apply no impulse, and a violated side applies only
    the current velocity overshoot correction.

    ``velocity_limit_activation_fraction`` proximity-gates the allocation:
    with a positive fraction the lower/upper pair is reserved only when
    ``|joint_qd[dof]| >= fraction * qdot_max``, i.e. the DOF is close enough
    to the velocity box edge that the rows could act. A fraction of ``0.0``
    skips the velocity check and reserves a pair for each eligible DOF.
    Nonfinite limits leave no gaps in the slot sequence. Because the gate
    samples the pre-solve velocity, a DOF that crosses the threshold
    during a step is clamped one step late.

    ``skip_driven != 0`` (``fuse_joint_velocity_limits``) skips DOFs with a drive
    row (``drive_slot[dof] >= 0``): the solve clamps their velocity at the end of
    every iteration instead. DOFs without a drive row keep their rows. With
    ``skip_driven == 0`` ``drive_slot`` is not read.

    Outputs two entries per DOF in ``velocity_limit_slot`` (world-constraint
    row, or -1) and ``velocity_limit_sign`` (+1 / -1).
    """
    art = wp.tid()
    world = art_to_world[art]

    # Initialize all DOFs of this articulation to "no limit active"
    dof_base = articulation_dof_start[art]
    dof_count = articulation_H_rows[art]
    for d in range(dof_count):
        lower_idx = 2 * (dof_base + d)
        upper_idx = lower_idx + 1
        velocity_limit_slot[lower_idx] = -1
        velocity_limit_slot[upper_idx] = -1
        velocity_limit_sign[lower_idx] = 0.0
        velocity_limit_sign[upper_idx] = 0.0
    # Sleeping articulations reserve no rows.
    if articulation_rows_active[art] == 0:
        return

    joint_start = articulation_start[art]
    joint_end = articulation_joint_end[art]

    for j in range(joint_start, joint_end):
        jtype = joint_type[j]
        if jtype != JointType.PRISMATIC and jtype != JointType.REVOLUTE and jtype != JointType.D6:
            continue

        lin_count = joint_dof_dim[j, 0]
        ang_count = joint_dof_dim[j, 1]
        axis_count = lin_count + ang_count
        qd_start = joint_qd_start[j]

        for axis in range(axis_count):
            dof = qd_start + axis
            qdot_max = joint_velocity_limit[dof]

            # Match prescaling and the fused clamp. Unbounded DOFs must not
            # consume slots needed by finite velocity limits or contacts.
            if qdot_max <= 0.0 or not wp.isfinite(qdot_max):
                continue

            # Fused clamp: driven DOFs are limited inside the solve.
            if skip_driven != 0:
                if drive_slot[dof] >= 0:
                    continue

            # A zero activation fraction skips the joint_qd read. Only DOFs
            # that passed the limit and drive checks above reserve slots.
            if velocity_limit_activation_fraction > 0.0:
                if wp.abs(joint_qd[dof]) < velocity_limit_activation_fraction * qdot_max:
                    continue

            lower_idx = 2 * dof
            upper_idx = lower_idx + 1

            lower_slot = reserve_world_rows(row_slot_mode, world_slot_counter, world, 1, element_row_cursor, art)
            if row_slot_mode != ROW_SLOTS_COUNT and lower_slot < max_constraints:
                velocity_limit_slot[lower_idx] = lower_slot
                velocity_limit_sign[lower_idx] = 1.0

            upper_slot = reserve_world_rows(row_slot_mode, world_slot_counter, world, 1, element_row_cursor, art)
            if row_slot_mode != ROW_SLOTS_COUNT and upper_slot < max_constraints:
                velocity_limit_slot[upper_idx] = upper_slot
                velocity_limit_sign[upper_idx] = -1.0


@wp.kernel
def populate_joint_velocity_limit_J_for_size(
    articulation_start: wp.array[int],
    articulation_joint_end: wp.array[int],
    articulation_dof_start: wp.array[int],
    joint_type: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_dof_dim: wp.array2d[int],
    joint_velocity_limit: wp.array[float],
    art_to_world: wp.array[int],
    velocity_limit_slot: wp.array[int],
    velocity_limit_sign: wp.array[float],
    group_to_art: wp.array[int],
    # outputs
    J_group: wp.array3d[float],
    world_row_type: wp.array2d[int],
    world_row_parent: wp.array2d[int],
    world_row_mu: wp.array2d[float],
    world_phi: wp.array2d[float],
    world_target_velocity: wp.array2d[float],
):
    """Populate Jacobian and metadata for joint velocity-limit rows.

    Launched once per size group with ``dim = n_arts_of_size``. For every DOF
    whose two ``velocity_limit_slot`` entries are non-negative, writes signed
    ±1 entries into the local DOF column of the grouped Jacobian and sets the
    constraint metadata. The rows have no Baumgarte bias (``phi = 0``). The
    target velocity is ``-qdot_max`` for both sides of the box: combined with
    the sign flip on ``J``, this encodes the bilateral projection as two
    unilateral ``J*v >= target_vel`` rows.

    DOFs skipped by :func:`allocate_joint_velocity_limit_slots` (activation
    gate) carry ``velocity_limit_slot == -1`` and are skipped here through the
    same per-row slot check.
    """
    group_idx = wp.tid()
    art = group_to_art[group_idx]
    world = art_to_world[art]
    dof_start = articulation_dof_start[art]

    for j in range(articulation_start[art], articulation_joint_end[art]):
        jtype = joint_type[j]
        if jtype != JointType.PRISMATIC and jtype != JointType.REVOLUTE and jtype != JointType.D6:
            continue

        axis_count = joint_dof_dim[j, 0] + joint_dof_dim[j, 1]
        qd_start = joint_qd_start[j]
        for axis in range(axis_count):
            dof = qd_start + axis
            qdot_max = joint_velocity_limit[dof]
            if qdot_max <= 0.0:
                continue

            local_dof = dof - dof_start
            for side in range(2):
                row_idx = 2 * dof + side
                slot = velocity_limit_slot[row_idx]
                if slot < 0:
                    continue
                # Selector row J = sign * e_i on the generalized velocity; its
                # articulated response J M^-1 J^T comes from the ordinary
                # H^-1 J^T and diagonal kernels.
                J_group[group_idx, slot, local_dof] = velocity_limit_sign[row_idx]
                world_row_type[world, slot] = PGS_CONSTRAINT_TYPE_JOINT_VELOCITY_LIMIT
                world_row_parent[world, slot] = -1
                world_row_mu[world, slot] = 0.0
                world_phi[world, slot] = 0.0
                # rhs = -target + J v = qdot_max +/- qdot_i, negative exactly when
                # that side of the velocity box is violated.
                world_target_velocity[world, slot] = -qdot_max


@wp.kernel
def allocate_physx_drive_slots(
    articulation_start: wp.array[int],
    articulation_joint_end: wp.array[int],
    articulation_dof_start: wp.array[int],
    articulation_H_rows: wp.array[int],
    joint_type: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_dof_dim: wp.array2d[int],
    joint_target_ke: wp.array[float],
    joint_target_kd: wp.array[float],
    art_to_world: wp.array[int],
    max_constraints: int,
    # outputs
    drive_slot: wp.array[int],
    world_slot_counter: wp.array[int],
    row_slot_mode: int,
    element_row_cursor: wp.array[int],
):
    """Reserve one dense PGS drive row for every driven PRISMATIC, REVOLUTE or D6 DOF.

    A DOF is driven when its target stiffness or damping is positive. Reservations
    past ``max_constraints`` leave ``drive_slot[dof] = -1``; the raw counter still
    counts them, so the world's capacity status records the loss.
    """
    art = wp.tid()
    world = art_to_world[art]

    dof_base = articulation_dof_start[art]
    for d in range(articulation_H_rows[art]):
        drive_slot[dof_base + d] = -1

    for j in range(articulation_start[art], articulation_joint_end[art]):
        jtype = joint_type[j]
        if jtype != JointType.PRISMATIC and jtype != JointType.REVOLUTE and jtype != JointType.D6:
            continue

        axis_count = joint_dof_dim[j, 0] + joint_dof_dim[j, 1]
        qd_start = joint_qd_start[j]
        for axis in range(axis_count):
            dof = qd_start + axis
            if joint_target_ke[dof] <= 0.0 and joint_target_kd[dof] <= 0.0:
                continue
            slot = reserve_world_rows(row_slot_mode, world_slot_counter, world, 1, element_row_cursor, art)
            if row_slot_mode != ROW_SLOTS_COUNT and slot < max_constraints:
                drive_slot[dof] = slot


@wp.kernel
def populate_physx_drive_J_for_size(
    articulation_start: wp.array[int],
    articulation_joint_end: wp.array[int],
    articulation_dof_start: wp.array[int],
    joint_type: wp.array[int],
    joint_q_start: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_dof_dim: wp.array2d[int],
    joint_target_ke: wp.array[float],
    joint_target_kd: wp.array[float],
    joint_effort_limit: wp.array[float],
    joint_q: wp.array[float],
    joint_target_pos: wp.array[float],
    joint_target_q_start: wp.array[int],
    joint_target_vel: wp.array[float],
    joint_velocity_limit: wp.array[float],
    fuse_vel_limits: int,
    art_to_world: wp.array[int],
    drive_slot: wp.array[int],
    group_to_art: wp.array[int],
    # outputs
    J_group: wp.array3d[float],
    world_row_type: wp.array2d[int],
    world_row_parent: wp.array2d[int],
    world_row_mu: wp.array2d[float],
    world_phi: wp.array2d[float],
    world_target_velocity: wp.array2d[float],
    world_drive_stiffness: wp.array2d[float],
    world_drive_damping: wp.array2d[float],
    world_drive_geom_error: wp.array2d[float],
    world_drive_max_force: wp.array2d[float],
    world_drive_vel_limit: wp.array2d[float],
):
    """Fill the selector Jacobian ``J = e_i`` and the drive parameters of each drive row.

    Launched once per size group with ``dim = n_arts_of_size``. With
    ``fuse_vel_limits != 0`` each row also records its DOF's velocity limit for the
    fused clamp; non-positive or non-finite limits are stored as ``inf`` (no clamp).
    With ``fuse_vel_limits == 0`` neither ``joint_velocity_limit`` nor
    ``world_drive_vel_limit`` is accessed.
    """
    group_idx = wp.tid()
    art = group_to_art[group_idx]
    world = art_to_world[art]
    dof_start = articulation_dof_start[art]

    for j in range(articulation_start[art], articulation_joint_end[art]):
        jtype = joint_type[j]
        if jtype != JointType.PRISMATIC and jtype != JointType.REVOLUTE and jtype != JointType.D6:
            continue

        axis_count = joint_dof_dim[j, 0] + joint_dof_dim[j, 1]
        qd_start = joint_qd_start[j]
        q_start = joint_q_start[j]
        for axis in range(axis_count):
            dof = qd_start + axis
            slot = drive_slot[dof]
            if slot < 0:
                continue

            J_group[group_idx, slot, dof - dof_start] = 1.0
            world_row_type[world, slot] = PGS_CONSTRAINT_TYPE_JOINT_TARGET
            world_row_parent[world, slot] = -1
            world_row_mu[world, slot] = 0.0
            world_phi[world, slot] = 0.0
            world_target_velocity[world, slot] = joint_target_vel[dof]
            world_drive_stiffness[world, slot] = joint_target_ke[dof]
            world_drive_damping[world, slot] = joint_target_kd[dof]
            world_drive_geom_error[world, slot] = (
                joint_target_pos[joint_target_q_start[j] + axis] - joint_q[q_start + axis]
            )
            world_drive_max_force[world, slot] = joint_effort_limit[dof]
            if fuse_vel_limits != 0:
                qdot_max = joint_velocity_limit[dof]
                if qdot_max <= 0.0 or not wp.isfinite(qdot_max):
                    qdot_max = float(wp.inf)
                world_drive_vel_limit[world, slot] = qdot_max


@wp.kernel
def compute_physx_pgs_drive_desc(
    world_constraint_count: wp.array[int],
    world_row_type: wp.array2d[int],
    world_diag: wp.array2d[float],
    world_target_velocity: wp.array2d[float],
    world_drive_stiffness: wp.array2d[float],
    world_drive_damping: wp.array2d[float],
    world_drive_geom_error: wp.array2d[float],
    world_drive_max_force: wp.array2d[float],
    dt: float,
    # outputs
    world_drive_target_vel_bias: wp.array2d[float],
    world_drive_vel_multiplier: wp.array2d[float],
    world_drive_impulse_multiplier: wp.array2d[float],
    world_drive_max_impulse: wp.array2d[float],
):
    """Precompute the force-drive impulse update of every drive row.

    With stiffness ``ke``, damping ``kd``, unit response ``r = J H^-1 J^T`` (the row
    diagonal), ``a = dt * (dt * ke + kd)`` and ``x = 1 / (1 + a * r)``, the solve updates
    a drive row's impulse each iteration as

    ``lambda = (1 - x) * lambda - x * a * (J v) + x * dt * kd * v_target + x * dt * ke * (q_target - q)``

    clamped to ``+/- joint_effort_limit * dt`` when the effort limit is positive and
    finite. This is the PGS force-drive update of PhysX articulations (zero elapsed
    time, no accumulated position delta).
    """
    world = wp.tid()
    for i in range(world_constraint_count[world]):
        if world_row_type[world, i] != PGS_CONSTRAINT_TYPE_JOINT_TARGET:
            world_drive_target_vel_bias[world, i] = 0.0
            world_drive_vel_multiplier[world, i] = 0.0
            world_drive_impulse_multiplier[world, i] = 0.0
            world_drive_max_impulse[world, i] = 0.0
            continue

        stiffness = world_drive_stiffness[world, i]
        damping = world_drive_damping[world, i]
        unit_response = world_diag[world, i]

        a = dt * (dt * stiffness + damping)
        b = dt * (damping * world_target_velocity[world, i])
        x = float(0.0)
        if unit_response > 0.0:
            x = 1.0 / (1.0 + a * unit_response)

        world_drive_target_vel_bias[world, i] = x * b + stiffness * x * dt * world_drive_geom_error[world, i]
        world_drive_vel_multiplier[world, i] = -x * a
        world_drive_impulse_multiplier[world, i] = 1.0 - x

        max_force = world_drive_max_force[world, i]
        max_impulse = float(1.0e20)
        if max_force > 0.0 and wp.isfinite(max_force):
            max_impulse = max_force * dt
        world_drive_max_impulse[world, i] = max_impulse


# =============================================================================
# Multi-Articulation Contact Building Kernels
# =============================================================================
# These kernels enable contacts between multiple articulations within the same
# world. The constraint system becomes world-level instead of per-articulation.


@wp.func
def _contact_points_world(
    c: int,
    body_a: int,
    body_b: int,
    normal: wp.vec3,
    contact_point0: wp.array[wp.vec3],
    contact_point1: wp.array[wp.vec3],
    contact_thickness0: wp.array[float],
    contact_thickness1: wp.array[float],
    body_q: wp.array[wp.transform],
):
    """Return both world-space contact points on the shape surfaces (thickness applied)."""
    point_a_world = contact_point0[c] - contact_thickness0[c] * normal
    point_b_world = contact_point1[c] + contact_thickness1[c] * normal
    if body_a >= 0:
        point_a_world = wp.transform_point(body_q[body_a], contact_point0[c]) - contact_thickness0[c] * normal
    if body_b >= 0:
        point_b_world = wp.transform_point(body_q[body_b], contact_point1[c]) + contact_thickness1[c] * normal
    return point_a_world, point_b_world


@wp.kernel
def prepare_contact_recovery(
    count: wp.array[int],
    threads: int,
    point0: wp.array[wp.vec3],
    point1: wp.array[wp.vec3],
    normal: wp.array[wp.vec3],
    shape0: wp.array[int],
    shape1: wp.array[int],
    margin0: wp.array[float],
    margin1: wp.array[float],
    shape_body: wp.array[int],
    body_q: wp.array[wp.transform],
    recovery: MeshRecoveryData,
    generation: wp.array[int],
    baumgarte: float,
    recovery_phi: wp.array[float],
):
    # The row builders use nonpositive values as recovery depths, finite
    # positive values as ordinary contacts, and infinity as expired contacts.
    total = count[0]
    if total > shape0.shape[0]:
        return
    for c in range(wp.tid(), total, threads):
        recovery_phi[c] = 1.0
        a = shape0[c]
        b = shape1[c]
        if a < 0 or b < 0:
            continue
        body_a = shape_body[a]
        body_b = shape_body[b]
        pose_a = body_q[body_a] if body_a >= 0 else wp.transform_identity()
        pose_b = body_q[body_b] if body_b >= 0 else wp.transform_identity()
        slot = active_recovery_contact(recovery, generation[0], a, b, pose_a, pose_b, normal[c])
        if slot < -1:
            recovery_phi[c] = wp.inf
        elif slot >= 0:
            n = -normal[c]
            pa, pb = _contact_points_world(c, body_a, body_b, n, point0, point1, margin0, margin1, body_q)
            depth = recovery_step_depth(recovery.contacts[slot].thickness, wp.max(wp.dot(n, pb - pa), 0.0))
            # Keep large user-supplied Baumgarte gains within the certified step depth.
            recovery_phi[c] = -depth / wp.max(baumgarte, 1.0)


@wp.func
def contact_row_points(
    c: int,
    row_offset: int,
    point_a_world: wp.vec3,
    point_b_world: wp.vec3,
    contact_shared_anchor: int,
    contact_friction_shared_anchor: int,
    friction_patches: FrictionPatches,
):
    """Return the Jacobian points of row ``row_offset`` (0 normal, 1-2 friction) of contact ``c``.

    Shared anchors put both bodies' points at the witness midpoint; patch friction rows act at
    the patch anchors. ``phi`` always comes from the witness points.
    """
    if row_offset > 0 and friction_patches.enabled != 0:
        return friction_patches.point_a[c], friction_patches.point_b[c]
    if contact_shared_anchor != 0 or (row_offset > 0 and contact_friction_shared_anchor != 0):
        midpoint = 0.5 * (point_a_world + point_b_world)
        return midpoint, midpoint
    return point_a_world, point_b_world


@wp.func
def free_rigid_angular_slots(torsional: float, rolling: float):
    """Return a free-body contact's row count with sliding friction: normal, sliding pair, rolling pair, spin."""
    slots = int(3)
    if rolling > 0.0:
        slots += 2
    if torsional > 0.0:
        slots += 1
    return slots


@wp.func
def _first_patch_anchor(patches: FrictionPatches, c: int):
    """Return whether no anchor of contact ``c``'s friction patch precedes it in contact order."""
    row = patches.next_contact[c]
    while row >= 0 and row != c:
        if row < c and patches.weight[row] > 0.0:
            return False
        row = patches.next_contact[row]
    return True


@wp.func
def contact_base_rows(slots_needed: int):
    """Return a contact's normal and friction row count, without its propagation torsion spare."""
    if slots_needed >= 3:
        return 3
    return wp.min(slots_needed, 1)


@wp.func
def _has_torsion_radius(shape_a: int, shape_b: int, shape_torsion_radius: wp.array[float]):
    radius = float(0.0)
    if shape_a >= 0:
        radius = shape_torsion_radius[shape_a]
    if shape_b >= 0:
        radius = wp.max(radius, shape_torsion_radius[shape_b])
    return radius > 0.0


@wp.func
def _allocate_world_contact_slot(
    c: int,
    contact_shape0: wp.array[int],
    contact_shape1: wp.array[int],
    contact_point0: wp.array[wp.vec3],
    contact_point1: wp.array[wp.vec3],
    contact_normal: wp.array[wp.vec3],
    contact_thickness0: wp.array[float],
    contact_thickness1: wp.array[float],
    body_q: wp.array[wp.transform],
    shape_body: wp.array[int],
    body_to_articulation: wp.array[int],
    art_to_world: wp.array[int],
    articulation_response_dof_count: wp.array[int],
    body_flags: wp.array[wp.int32],
    body_has_response_dofs: wp.array[int],
    is_free_rigid: wp.array[int],
    has_free_rigid: int,
    propagation_articulated: int,
    propagation_same_articulation: int,
    propagation_free_free: int,
    max_constraints: int,
    mf_max_constraints: int,
    propagation_max_constraints: int,
    art_model_world: wp.array[int],
    contact_gap_limit: float,
    contact_friction_gap_limit: float,
    friction_patches: FrictionPatches,
    free_rigid_angular: int,
    shape_material_friction_mode: wp.array[wp.int32],
    free_rigid_mu_torsional: wp.array[float],
    free_rigid_mu_rolling: wp.array[float],
    classify_only: int,
    shape_torsion_radius: wp.array[float],
    torsion_spares: int,
    recovery_phi: wp.array[float],
    # outputs
    contact_world: wp.array[int],
    contact_slot: wp.array[int],
    contact_art_a: wp.array[int],
    contact_art_b: wp.array[int],
    contact_slots_needed: wp.array[int],
    world_slot_counter: wp.array[int],
    contact_path: wp.array[int],
    mf_slot_counter: wp.array[int],
    propagation_slot_counter: wp.array[int],
    dense_contact_world_flag: wp.array[int],
    dense_dropped_contact_rows: wp.array[int],
    mf_dropped_contact_rows: wp.array[int],
    propagation_dropped_contact_rows: wp.array[int],
    dense_first_rejected_slot: wp.array[int],
    mf_first_rejected_slot: wp.array[int],
    propagation_first_rejected_slot: wp.array[int],
    cross_world_contacts: wp.array[int],
):
    """Classify one contact and reserve its normal row and, when it has friction, two friction rows.

    Contacts whose responding sides are only free bodies (or ground) go to the
    free-body rows (``contact_path == 1``); every other contact with a responding
    side goes to the dense rows of its world (``contact_path == 0``). Contacts
    without a responding side, beyond their gap gate or past a capacity get
    ``contact_path == -1``.

    A contact reserves one normal row, plus two adjacent friction rows when its gap
    is within the friction gap threshold and, with friction patches, when it is one
    of its region's friction anchors. With ``free_rigid_angular``, a free-body contact with
    friction also reserves a rolling pair and a spin row for its positive pair coefficients,
    on the first anchor of its patch. With ``torsion_spares``, a propagation contact that is not
    between free bodies and whose shapes have a torsion radius reserves one more row after them,
    for its contact torsion group (see :func:`contact_base_rows`). ``contact_slots_needed`` records
    the reservation (1, 3, up to 6 with free-body angular rows, or 4 with a torsion spare), which
    every later row builder follows.

    With a propagation response (``propagation_articulated``), contacts touching an
    articulation that is not a free body go to the body-space propagation rows
    (``contact_path == 2``) instead, except contacts between two links of the same
    articulation unless ``propagation_same_articulation`` is set.
    ``propagation_free_free`` also moves the free-body contacts to the propagation
    rows. ``dense_contact_world_flag`` marks the worlds that keep dense contact rows.

    The solve world comes from the responding sides only, so a global (world ``-1``)
    kinematic or prescribed body touches the bodies of every world; its motion enters
    through the row target velocity. A contact that would couple two solve worlds (a
    dynamic global body, solved in world 0, touching a body of another world), or whose
    non-responding side keeps response DOFs in another world, cannot be solved. It gets
    ``contact_path == -1`` and is counted in ``cross_world_contacts`` for each side's
    model world, the final entry standing for global bodies.
    """
    shape_a = contact_shape0[c]
    shape_b = contact_shape1[c]

    body_a = -1
    body_b = -1
    if shape_a >= 0:
        body_a = shape_body[shape_a]
    if shape_b >= 0:
        body_b = shape_body[shape_b]

    art_a = -1
    art_b = -1
    if body_a >= 0:
        art_a = body_to_articulation[body_a]
    if body_b >= 0:
        art_b = body_to_articulation[body_b]

    a_has_dofs = art_a >= 0 and articulation_response_dof_count[art_a] > 0
    b_has_dofs = art_b >= 0 and articulation_response_dof_count[art_b] > 0
    a_can_respond = (
        a_has_dofs and body_has_response_dofs[body_a] != 0 and (body_flags[body_a] & BodyFlags.KINEMATIC) == 0
    )
    b_can_respond = (
        b_has_dofs and body_has_response_dofs[body_b] != 0 and (body_flags[body_b] & BodyFlags.KINEMATIC) == 0
    )
    contact_slots_needed[c] = 0
    if (not a_can_respond and not b_can_respond) or (recovery_phi and wp.isinf(recovery_phi[c])):
        contact_slot[c] = -1
        contact_path[c] = -1
        return

    # Gap gates drop wide speculative contacts before any row is reserved, using the
    # same eligibility as the friction patch selection.
    normal = -contact_normal[c]
    point_a_world, point_b_world = _contact_points_world(
        c, body_a, body_b, normal, contact_point0, contact_point1, contact_thickness0, contact_thickness1, body_q
    )
    phi = wp.dot(normal, point_a_world - point_b_world)
    a_non_free = art_a >= 0 and is_free_rigid[art_a] == 0
    b_non_free = art_b >= 0 and is_free_rigid[art_b] == 0
    if phi > contact_gap_limit:
        contact_slot[c] = -1
        contact_path[c] = -1
        return

    # The responding sides select the solve world; a non-responding side must not need
    # response DOFs of another world.
    world = -1
    if a_can_respond:
        world = art_to_world[art_a]
    if b_can_respond:
        world_b = art_to_world[art_b]
        if world >= 0 and world_b != world:
            world = -2
        elif world != -2:
            world = world_b
    if world >= 0:
        if not a_can_respond and a_has_dofs and art_to_world[art_a] != world:
            world = -2
        if not b_can_respond and b_has_dofs and art_to_world[art_b] != world:
            world = -2
    if world == -2:
        global_slot = cross_world_contacts.shape[0] - 1
        for side in range(2):
            art = art_a
            if side == 1:
                art = art_b
            if art >= 0:
                model_world = art_model_world[art]
                if model_world < 0 or model_world >= global_slot:
                    model_world = global_slot
                wp.atomic_add(cross_world_contacts, model_world, 1)
        contact_slot[c] = -1
        contact_path[c] = -1
        return
    if world < 0:
        contact_slot[c] = -1
        contact_path[c] = -1
        return

    is_mf = False
    if has_free_rigid != 0:
        a_is_mf_compatible = not a_has_dofs or is_free_rigid[art_a] != 0
        b_is_mf_compatible = not b_has_dofs or is_free_rigid[art_b] != 0
        is_mf = a_is_mf_compatible and b_is_mf_compatible
    # The immediate response solves free-body contacts without torsion, whichever family they route to.
    free_body_pair = is_mf
    is_propagation = False
    if propagation_free_free != 0 and is_mf:
        is_mf = False
        is_propagation = True
    if propagation_articulated != 0 and not is_mf and not is_propagation:
        a_non_free = art_a >= 0 and is_free_rigid[art_a] == 0
        b_non_free = art_b >= 0 and is_free_rigid[art_b] == 0
        same_articulation = a_non_free and b_non_free and art_a == art_b
        if (a_non_free or b_non_free) and (propagation_same_articulation != 0 or not same_articulation):
            is_propagation = True

    # Every normal row survives; only the selected patch anchors receive friction rows.
    slots_needed = 1
    add_friction = phi <= contact_friction_gap_limit
    if friction_patches.enabled != 0:
        add_friction = add_friction and friction_patches.weight[c] > 0.0
    if add_friction:
        slots_needed = 3
        # A friction patch carries one set of angular rows, on its first anchor, with the patch's whole budget.
        if (
            free_rigid_angular != 0
            and is_mf
            and (friction_patches.enabled == 0 or _first_patch_anchor(friction_patches, c))
        ):
            torsional, rolling = free_rigid_angular_friction_coefficients(
                contact_shape0[c],
                contact_shape1[c],
                shape_material_friction_mode,
                free_rigid_mu_torsional,
                free_rigid_mu_rolling,
            )
            slots_needed = free_rigid_angular_slots(torsional, rolling)
    if (
        torsion_spares != 0
        and is_propagation
        and not free_body_pair
        and _has_torsion_radius(shape_a, shape_b, shape_torsion_radius)
    ):
        slots_needed += 1
    contact_slots_needed[c] = slots_needed

    if classify_only != 0:
        # assign_world_contact_slots reserves the rows after the contacts are sorted by world.
        contact_world[c] = world
        contact_slot[c] = -1
        contact_art_a[c] = art_a
        contact_art_b[c] = art_b
        if is_mf:
            contact_path[c] = 1
        elif is_propagation:
            contact_path[c] = 2
        else:
            contact_path[c] = 0
        return

    # A reservation that does not fit records its slot instead of rolling the counter
    # back, so the finalize kernels truncate every world's row count there.
    if is_mf:
        slot = wp.atomic_add(mf_slot_counter, world, slots_needed)
        if slot + slots_needed > mf_max_constraints:
            wp.atomic_min(mf_first_rejected_slot, world, slot)
            wp.atomic_add(mf_dropped_contact_rows, world, slots_needed)
            contact_slot[c] = -1
            contact_path[c] = -1
            return
        contact_path[c] = 1
    elif is_propagation:
        slot = wp.atomic_add(propagation_slot_counter, world, slots_needed)
        if slot + slots_needed > propagation_max_constraints:
            wp.atomic_min(propagation_first_rejected_slot, world, slot)
            wp.atomic_add(propagation_dropped_contact_rows, world, slots_needed)
            contact_slot[c] = -1
            contact_path[c] = -1
            return
        contact_path[c] = 2
    else:
        slot = wp.atomic_add(world_slot_counter, world, slots_needed)
        if slot + slots_needed > max_constraints:
            wp.atomic_min(dense_first_rejected_slot, world, slot)
            wp.atomic_add(dense_dropped_contact_rows, world, slots_needed)
            contact_slot[c] = -1
            contact_path[c] = -1
            return
        contact_path[c] = 0
        dense_contact_world_flag[world] = 1
    contact_world[c] = world
    contact_slot[c] = slot
    contact_art_a[c] = art_a
    contact_art_b[c] = art_b


@wp.kernel
def allocate_world_contact_slots(
    contact_count: wp.array[int],
    total_num_threads: int,
    contact_shape0: wp.array[int],
    contact_shape1: wp.array[int],
    contact_point0: wp.array[wp.vec3],
    contact_point1: wp.array[wp.vec3],
    contact_normal: wp.array[wp.vec3],
    contact_thickness0: wp.array[float],
    contact_thickness1: wp.array[float],
    body_q: wp.array[wp.transform],
    shape_body: wp.array[int],
    body_to_articulation: wp.array[int],
    art_to_world: wp.array[int],
    articulation_response_dof_count: wp.array[int],
    body_flags: wp.array[wp.int32],
    body_has_response_dofs: wp.array[int],
    is_free_rigid: wp.array[int],
    has_free_rigid: int,
    propagation_articulated: int,
    propagation_same_articulation: int,
    propagation_free_free: int,
    max_constraints: int,
    mf_max_constraints: int,
    propagation_max_constraints: int,
    art_model_world: wp.array[int],
    contact_gap_limit: float,
    contact_friction_gap_limit: float,
    friction_patches: FrictionPatches,
    free_rigid_angular: int,
    shape_material_friction_mode: wp.array[wp.int32],
    free_rigid_mu_torsional: wp.array[float],
    free_rigid_mu_rolling: wp.array[float],
    classify_only: int,
    shape_torsion_radius: wp.array[float],
    torsion_spares: int,
    recovery_phi: wp.array[float],
    # outputs
    contact_world: wp.array[int],
    contact_slot: wp.array[int],
    contact_art_a: wp.array[int],
    contact_art_b: wp.array[int],
    contact_slots_needed: wp.array[int],
    world_slot_counter: wp.array[int],
    contact_path: wp.array[int],
    mf_slot_counter: wp.array[int],
    propagation_slot_counter: wp.array[int],
    dense_contact_world_flag: wp.array[int],
    dense_dropped_contact_rows: wp.array[int],
    mf_dropped_contact_rows: wp.array[int],
    propagation_dropped_contact_rows: wp.array[int],
    dense_first_rejected_slot: wp.array[int],
    mf_first_rejected_slot: wp.array[int],
    propagation_first_rejected_slot: wp.array[int],
    cross_world_contacts: wp.array[int],
):
    """Allocate the rows of every active contact with a grid-stride loop.

    The narrow phase increments ``contact_count`` before checking its output
    capacity, so a count above the buffer size does not describe a fully
    materialized prefix: such a frame routes no contact (and is reported through
    the solver's capacity status).

    With ``classify_only`` the kernel routes contacts and counts their rows only;
    :func:`assign_world_contact_slots` reserves them in contact order.
    """
    thread = wp.tid()
    total_contacts = contact_count[0]
    capacity = contact_shape0.shape[0]
    if total_contacts > capacity:
        for c in range(thread, capacity, total_num_threads):
            contact_slot[c] = -1
            contact_path[c] = -1
            contact_slots_needed[c] = 0
        return

    for c in range(thread, total_contacts, total_num_threads):
        _allocate_world_contact_slot(
            c,
            contact_shape0,
            contact_shape1,
            contact_point0,
            contact_point1,
            contact_normal,
            contact_thickness0,
            contact_thickness1,
            body_q,
            shape_body,
            body_to_articulation,
            art_to_world,
            articulation_response_dof_count,
            body_flags,
            body_has_response_dofs,
            is_free_rigid,
            has_free_rigid,
            propagation_articulated,
            propagation_same_articulation,
            propagation_free_free,
            max_constraints,
            mf_max_constraints,
            propagation_max_constraints,
            art_model_world,
            contact_gap_limit,
            contact_friction_gap_limit,
            friction_patches,
            free_rigid_angular,
            shape_material_friction_mode,
            free_rigid_mu_torsional,
            free_rigid_mu_rolling,
            classify_only,
            shape_torsion_radius,
            torsion_spares,
            recovery_phi,
            contact_world,
            contact_slot,
            contact_art_a,
            contact_art_b,
            contact_slots_needed,
            world_slot_counter,
            contact_path,
            mf_slot_counter,
            propagation_slot_counter,
            dense_contact_world_flag,
            dense_dropped_contact_rows,
            mf_dropped_contact_rows,
            propagation_dropped_contact_rows,
            dense_first_rejected_slot,
            mf_first_rejected_slot,
            propagation_first_rejected_slot,
            cross_world_contacts,
        )


@wp.func
def accumulate_jacobian_row_world(
    body_index: int,
    sign: float,
    point_world: wp.vec3,
    origin: wp.vec3,
    direction: wp.vec3,
    body_to_joint: wp.array[int],
    joint_ancestor: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_S_s: wp.array[wp.spatial_vector],
    art_dof_start: int,
    n_dofs: int,
    group_idx: int,
    row: int,
    J_group: wp.array3d[float],
):
    """Accumulate Jacobian contributions by walking up the kinematic tree."""
    if body_index < 0:
        return

    point_rel = point_world - origin
    curr_joint = body_to_joint[body_index]

    while curr_joint >= 0:
        dof_start = joint_qd_start[curr_joint]
        dof_end = joint_qd_start[curr_joint + 1]

        for global_dof in range(dof_start, dof_end):
            S = joint_S_s[global_dof]
            lin = wp.vec3(S[0], S[1], S[2])
            ang = wp.vec3(S[3], S[4], S[5])

            # Velocity at contact point from this joint
            v = lin + wp.cross(ang, point_rel)
            proj = wp.dot(direction, v)

            local_dof = global_dof - art_dof_start
            if local_dof >= 0 and local_dof < n_dofs:
                J_group[group_idx, row, local_dof] += sign * proj

        curr_joint = joint_ancestor[curr_joint]


@wp.func
def prescribed_contact_velocity(
    body: int,
    art: int,
    sign: float,
    point_world: wp.vec3,
    direction: wp.vec3,
    prescribed_articulation: wp.array[int],
    articulation_origin: wp.array[wp.vec3],
    body_v_s: wp.array[wp.spatial_vector],
):
    """Return one prescribed articulation's signed contact-point velocity."""
    value = float(0.0)
    if body >= 0 and art >= 0 and prescribed_articulation[art] != 0:
        value = sign * contact_point_velocity(body, art, point_world, direction, articulation_origin, body_v_s)
    return value


@wp.func
def contact_point_velocity(
    body: int,
    art: int,
    point_world: wp.vec3,
    direction: wp.vec3,
    articulation_origin: wp.array[wp.vec3],
    body_v_s: wp.array[wp.spatial_vector],
):
    """Return the step-start velocity of a body's contact point along ``direction``; zero for the world."""
    value = float(0.0)
    if body >= 0 and art >= 0:
        twist = body_v_s[body]
        point_velocity = wp.spatial_top(twist) + wp.cross(
            wp.spatial_bottom(twist), point_world - articulation_origin[art]
        )
        value = wp.dot(direction, point_velocity)
    return value


@wp.func
def prescribed_relative_contact_target(
    body_a: int,
    art_a: int,
    body_b: int,
    art_b: int,
    point_a_world: wp.vec3,
    point_b_world: wp.vec3,
    direction: wp.vec3,
    prescribed_articulation: wp.array[int],
    articulation_origin: wp.array[wp.vec3],
    body_v_s: wp.array[wp.spatial_vector],
):
    """Return the target velocity induced by prescribed contact motion."""
    known_jv = prescribed_contact_velocity(
        body_a,
        art_a,
        1.0,
        point_a_world,
        direction,
        prescribed_articulation,
        articulation_origin,
        body_v_s,
    )
    known_jv += prescribed_contact_velocity(
        body_b,
        art_b,
        -1.0,
        point_b_world,
        direction,
        prescribed_articulation,
        articulation_origin,
        body_v_s,
    )
    return -known_jv


@wp.func
def surface_contact_target(contact_surface_velocity: wp.array[wp.vec3], c: int, direction: wp.vec3):
    """Return the friction-row target velocity of contact ``c``'s moving shape surfaces."""
    value = float(0.0)
    if contact_surface_velocity:
        value = wp.dot(direction, contact_surface_velocity[c])
    return value


@wp.func
def _contact_mu(
    shape_a: int, shape_b: int, shape_material_mu: wp.array[float], shape_material_friction_mode: wp.array[wp.int32]
):
    """Return the arithmetic-mean friction coefficient of one shape pair, zero for frictionless pairs.

    The mean of two finite coefficients is finite: halving each before the sum keeps it in float32 range.
    """
    mu = float(0.0)
    if shape_a >= 0 and shape_b >= 0:
        mu = 0.5 * shape_material_mu[shape_a] + 0.5 * shape_material_mu[shape_b]
    elif shape_a >= 0:
        mu = shape_material_mu[shape_a]
    elif shape_b >= 0:
        mu = shape_material_mu[shape_b]
    if contact_friction_mode(shape_material_friction_mode, shape_a, shape_b) == int(ShapeFrictionMode.NONE):
        mu = 0.0
    return mu


@wp.func
def mixed_contact_restitution(
    shape_a: int,
    shape_b: int,
    shape_material_restitution: wp.array[float],
):
    """Return the arithmetic-mean restitution coefficient of one shape pair.

    Finite coefficients are clamped to ``[0, 1]``; non-finite coefficients count as zero.
    """
    restitution = float(0.0)
    material_count = int(0)
    if shape_a >= 0:
        value_a = shape_material_restitution[shape_a]
        if wp.isfinite(value_a):
            restitution += wp.clamp(value_a, 0.0, 1.0)
        material_count += 1
    if shape_b >= 0:
        value_b = shape_material_restitution[shape_b]
        if wp.isfinite(value_b):
            restitution += wp.clamp(value_b, 0.0, 1.0)
        material_count += 1
    if material_count > 0:
        restitution /= float(material_count)
    return restitution


@wp.func
def contact_rebound_velocity(
    restitution: float,
    body_a: int,
    art_a: int,
    body_b: int,
    art_b: int,
    point_a_world: wp.vec3,
    point_b_world: wp.vec3,
    normal: wp.vec3,
    articulation_origin: wp.array[wp.vec3],
    body_v_s: wp.array[wp.spatial_vector],
    restitution_velocity_threshold: float,
):
    """Return the separating speed ``-e * u_start`` a contact closing at ``u_start`` must leave with, else zero.

    ``u_start`` is the step-start relative normal velocity at the normal row's points, so this step's forces
    neither qualify an impact nor enlarge its rebound.
    """
    if restitution <= 0.0:
        return 0.0
    start_velocity = contact_point_velocity(
        body_a, art_a, point_a_world, normal, articulation_origin, body_v_s
    ) - contact_point_velocity(body_b, art_b, point_b_world, normal, articulation_origin, body_v_s)
    if start_velocity >= -restitution_velocity_threshold:
        return 0.0
    return -restitution * start_velocity


@wp.func
def contact_restitution_fires(
    phi: float,
    relative_incident: float,
    dt: float,
):
    """Return whether a contact with a rebound target touches the surface or is predicted to reach it this step.

    The end-gap slop absorbs float32 residuals on rows that land exactly at contact.
    """
    if phi <= _CONTACT_END_GAP_SLOP:
        return True
    return phi + dt * relative_incident <= _CONTACT_END_GAP_SLOP


@wp.func
def world_contact_row_dot(
    world_dof_count: wp.array[int],
    world_dof_indices: wp.array2d[int],
    world_J: wp.array3d[float],
    velocity: wp.array[float],
    world: int,
    i: int,
):
    """Dot one dense row's Jacobian with a generalized velocity."""
    out = float(0.0)
    for d in range(world_dof_count[world]):
        global_dof = world_dof_indices[world, d]
        if global_dof >= 0:
            out += world_J[world, i, d] * velocity[global_dof]
    return out


@wp.func
def mf_contact_row_dot(
    mf_J_a: wp.array3d[float],
    mf_J_b: wp.array3d[float],
    dof_a: int,
    dof_b: int,
    world_dof_indices: wp.array2d[int],
    velocity: wp.array[float],
    world: int,
    i: int,
):
    """Dot one free-body row's two body Jacobians with a generalized velocity."""
    out = float(0.0)
    if dof_a >= 0:
        for k in range(6):
            global_dof = world_dof_indices[world, dof_a + k]
            if global_dof >= 0:
                out += mf_J_a[world, i, k] * velocity[global_dof]
    if dof_b >= 0:
        for k in range(6):
            global_dof = world_dof_indices[world, dof_b + k]
            if global_dof >= 0:
                out += mf_J_b[world, i, k] * velocity[global_dof]
    return out


@wp.func
def contact_max_depenetration_velocity(
    body_a: int, body_b: int, rigid_body_max_depenetration_velocity: wp.array[float]
) -> float:
    """Return the smaller positive finite maximum depenetration velocity of a contact's bodies, else infinity."""
    bound = float(wp.inf)
    if body_a >= 0:
        bound_a = rigid_body_max_depenetration_velocity[body_a]
        if bound_a > 0.0 and bound_a < bound:
            bound = bound_a
    if body_b >= 0:
        bound_b = rigid_body_max_depenetration_velocity[body_b]
        if bound_b > 0.0 and bound_b < bound:
            bound = bound_b
    return bound


@wp.kernel
def prepare_world_contact_rows(
    contact_count: wp.array[int],
    total_num_threads: int,
    contact_point0: wp.array[wp.vec3],
    contact_point1: wp.array[wp.vec3],
    contact_normal: wp.array[wp.vec3],
    contact_shape0: wp.array[int],
    contact_shape1: wp.array[int],
    contact_thickness0: wp.array[float],
    contact_thickness1: wp.array[float],
    contact_world: wp.array[int],
    contact_slot: wp.array[int],
    contact_art_a: wp.array[int],
    contact_art_b: wp.array[int],
    contact_path: wp.array[int],
    contact_slots_needed: wp.array[int],
    shape_body: wp.array[int],
    body_q: wp.array[wp.transform],
    body_v_s: wp.array[wp.spatial_vector],
    contact_surface_velocity: wp.array[wp.vec3],
    prescribed_articulation: wp.array[int],
    articulation_origin: wp.array[wp.vec3],
    shape_material_mu: wp.array[float],
    shape_material_friction_mode: wp.array[wp.int32],
    shape_material_restitution: wp.array[float],
    friction_patches: FrictionPatches,
    contact_shared_anchor: int,
    contact_friction_shared_anchor: int,
    restitution_velocity_threshold: float,
    recovery_phi: wp.array[float],
    rigid_body_max_depenetration_velocity: wp.array[float],
    # outputs
    world_row_type: wp.array2d[int],
    world_row_parent: wp.array2d[int],
    world_row_mu: wp.array2d[float],
    world_phi: wp.array2d[float],
    world_target_velocity: wp.array2d[float],
    world_row_rebound_velocity: wp.array2d[float],
    world_row_max_depenetration_velocity: wp.array2d[float],
):
    """Write the metadata of every dense contact's normal row and, when allocated, its friction rows.

    Rows of prescribed (kinematic) articulations enter through the target velocity.
    With friction patches the friction rows act at the patch anchor points and their
    ``phi`` holds the anchor's tangential displacement.
    """
    total_contacts = wp.min(contact_count[0], contact_point0.shape[0])
    for c in range(wp.tid(), total_contacts, total_num_threads):
        if contact_path[c] != 0:
            continue
        slot = contact_slot[c]
        if slot < 0:
            continue

        world = contact_world[c]
        art_a = contact_art_a[c]
        art_b = contact_art_b[c]
        # The contact normal is stored A-to-B; rows use B-to-A.
        normal = -contact_normal[c]
        shape_a = contact_shape0[c]
        shape_b = contact_shape1[c]
        body_a = -1
        body_b = -1
        if shape_a >= 0:
            body_a = shape_body[shape_a]
        if shape_b >= 0:
            body_b = shape_body[shape_b]
        point_a_world, point_b_world = _contact_points_world(
            c, body_a, body_b, normal, contact_point0, contact_point1, contact_thickness0, contact_thickness1, body_q
        )
        phi = wp.dot(normal, point_a_world - point_b_world)
        restitution = mixed_contact_restitution(shape_a, shape_b, shape_material_restitution)
        if recovery_phi and recovery_phi[c] <= 0.0:
            phi = recovery_phi[c]
            restitution = 0.0
        mu = _contact_mu(shape_a, shape_b, shape_material_mu, shape_material_friction_mode)
        tangent0, tangent1 = contact_tangent_basis(normal)

        world_row_type[world, slot] = PGS_CONSTRAINT_TYPE_CONTACT
        world_row_parent[world, slot] = -1
        world_row_mu[world, slot] = mu
        world_phi[world, slot] = phi
        world_row_max_depenetration_velocity[world, slot] = contact_max_depenetration_velocity(
            body_a, body_b, rigid_body_max_depenetration_velocity
        )
        point_a_normal, point_b_normal = contact_row_points(
            c, 0, point_a_world, point_b_world, contact_shared_anchor, contact_friction_shared_anchor, friction_patches
        )
        world_row_rebound_velocity[world, slot] = contact_rebound_velocity(
            restitution,
            body_a,
            art_a,
            body_b,
            art_b,
            point_a_normal,
            point_b_normal,
            normal,
            articulation_origin,
            body_v_s,
            restitution_velocity_threshold,
        )
        world_target_velocity[world, slot] = prescribed_relative_contact_target(
            body_a,
            art_a,
            body_b,
            art_b,
            point_a_normal,
            point_b_normal,
            normal,
            prescribed_articulation,
            articulation_origin,
            body_v_s,
        )
        # The allocation owns the row extent; recomputing the friction eligibility here
        # could cross a floating-point threshold and overwrite the next contact's rows.
        if contact_slots_needed[c] < 3:
            continue
        point_a_friction, point_b_friction = contact_row_points(
            c, 1, point_a_world, point_b_world, contact_shared_anchor, contact_friction_shared_anchor, friction_patches
        )
        for k in range(2):
            tangent = tangent0
            if k == 1:
                tangent = tangent1
            row = slot + 1 + k
            world_row_type[world, row] = PGS_CONSTRAINT_TYPE_FRICTION
            world_row_parent[world, row] = slot
            world_row_mu[world, row] = mu
            world_phi[world, row] = friction_patches.phi[c][k]
            world_row_rebound_velocity[world, row] = 0.0
            world_target_velocity[world, row] = prescribed_relative_contact_target(
                body_a,
                art_a,
                body_b,
                art_b,
                point_a_friction,
                point_b_friction,
                tangent,
                prescribed_articulation,
                articulation_origin,
                body_v_s,
            ) + surface_contact_target(contact_surface_velocity, c, tangent)


@wp.kernel
def populate_world_J_for_compact_size(
    contact_count: wp.array[int],
    total_num_workers: int,
    contact_point0: wp.array[wp.vec3],
    contact_point1: wp.array[wp.vec3],
    contact_normal: wp.array[wp.vec3],
    contact_shape0: wp.array[int],
    contact_shape1: wp.array[int],
    contact_thickness0: wp.array[float],
    contact_thickness1: wp.array[float],
    contact_slot: wp.array[int],
    contact_art_a: wp.array[int],
    contact_art_b: wp.array[int],
    contact_path: wp.array[int],
    contact_slots_needed: wp.array[int],
    target_size: int,
    articulation_response_dof_count: wp.array[int],
    art_group_idx: wp.array[int],
    art_dof_start: wp.array[int],
    articulation_origin: wp.array[wp.vec3],
    body_response_dof_mask: wp.array[wp.uint32],
    joint_S_s: wp.array[wp.spatial_vector],
    shape_body: wp.array[int],
    body_q: wp.array[wp.transform],
    friction_patches: FrictionPatches,
    contact_shared_anchor: int,
    contact_friction_shared_anchor: int,
    # output
    J_group: wp.array3d[float],
):
    """Project one dense contact row and DOF per lane for compact articulations."""
    worker, lane = wp.tid()
    total_contacts = wp.min(contact_count[0], contact_point0.shape[0])
    row = lane // target_size
    local_dof = lane - row * target_size
    if row >= 3 or local_dof >= target_size:
        return

    for c in range(worker, total_contacts, total_num_workers):
        if contact_path[c] != 0 or contact_slot[c] < 0 or row >= contact_slots_needed[c]:
            continue

        shape_a = contact_shape0[c]
        shape_b = contact_shape1[c]
        body_a = -1
        body_b = -1
        if shape_a >= 0:
            body_a = shape_body[shape_a]
        if shape_b >= 0:
            body_b = shape_body[shape_b]

        normal = -contact_normal[c]
        point_a_world, point_b_world = _contact_points_world(
            c, body_a, body_b, normal, contact_point0, contact_point1, contact_thickness0, contact_thickness1, body_q
        )
        point_a, point_b = contact_row_points(
            c,
            row,
            point_a_world,
            point_b_world,
            contact_shared_anchor,
            contact_friction_shared_anchor,
            friction_patches,
        )
        direction = normal
        if row > 0:
            tangent0, tangent1 = contact_tangent_basis(normal)
            if row == 1:
                direction = tangent0
            else:
                direction = tangent1

        art_a = contact_art_a[c]
        art_b = contact_art_b[c]
        group_a = -1
        group_b = -1
        value_a = float(0.0)
        value_b = float(0.0)
        bit = wp.uint32(1) << wp.uint32(local_dof)

        if art_a >= 0 and articulation_response_dof_count[art_a] == target_size:
            group_a = art_group_idx[art_a]
            if body_a >= 0 and (body_response_dof_mask[body_a] & bit) != wp.uint32(0):
                motion_a = joint_S_s[art_dof_start[art_a] + local_dof]
                linear_a = wp.vec3(motion_a[0], motion_a[1], motion_a[2])
                angular_a = wp.vec3(motion_a[3], motion_a[4], motion_a[5])
                velocity_a = linear_a + wp.cross(angular_a, point_a - articulation_origin[art_a])
                value_a = wp.dot(direction, velocity_a)

        if art_b >= 0 and articulation_response_dof_count[art_b] == target_size:
            group_b = art_group_idx[art_b]
            if body_b >= 0 and (body_response_dof_mask[body_b] & bit) != wp.uint32(0):
                motion_b = joint_S_s[art_dof_start[art_b] + local_dof]
                linear_b = wp.vec3(motion_b[0], motion_b[1], motion_b[2])
                angular_b = wp.vec3(motion_b[3], motion_b[4], motion_b[5])
                velocity_b = linear_b + wp.cross(angular_b, point_b - articulation_origin[art_b])
                value_b = -wp.dot(direction, velocity_b)

        slot = contact_slot[c] + row
        if group_a >= 0:
            if group_b == group_a:
                J_group[group_a, slot, local_dof] = value_a + value_b
            else:
                J_group[group_a, slot, local_dof] = value_a
        if group_b >= 0 and group_b != group_a:
            J_group[group_b, slot, local_dof] = value_b


@wp.func
def _populate_world_J_for_size_contact(
    c: int,
    contact_point0: wp.array[wp.vec3],
    contact_point1: wp.array[wp.vec3],
    contact_normal: wp.array[wp.vec3],
    contact_shape0: wp.array[int],
    contact_shape1: wp.array[int],
    contact_thickness0: wp.array[float],
    contact_thickness1: wp.array[float],
    contact_slot: wp.array[int],
    contact_art_a: wp.array[int],
    contact_art_b: wp.array[int],
    contact_path: wp.array[int],
    contact_slots_needed: wp.array[int],
    target_size: int,
    articulation_response_dof_count: wp.array[int],
    art_group_idx: wp.array[int],
    art_dof_start: wp.array[int],
    articulation_origin: wp.array[wp.vec3],
    body_to_joint: wp.array[int],
    joint_ancestor: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_S_s: wp.array[wp.spatial_vector],
    shape_body: wp.array[int],
    body_q: wp.array[wp.transform],
    friction_patches: FrictionPatches,
    contact_shared_anchor: int,
    contact_friction_shared_anchor: int,
    # outputs
    J_group: wp.array3d[float],
):
    """Accumulate one dense contact's Jacobian rows into the size group's articulations."""
    if contact_path[c] != 0:
        return
    slot = contact_slot[c]
    if slot < 0:
        return

    art_a = contact_art_a[c]
    art_b = contact_art_b[c]
    normal = -contact_normal[c]
    shape_a = contact_shape0[c]
    shape_b = contact_shape1[c]
    body_a = -1
    body_b = -1
    if shape_a >= 0:
        body_a = shape_body[shape_a]
    if shape_b >= 0:
        body_b = shape_body[shape_b]
    point_a_world, point_b_world = _contact_points_world(
        c, body_a, body_b, normal, contact_point0, contact_point1, contact_thickness0, contact_thickness1, body_q
    )
    t0, t1 = contact_tangent_basis(normal)
    row_count = contact_slots_needed[c]
    normal_point_a, normal_point_b = contact_row_points(
        c, 0, point_a_world, point_b_world, contact_shared_anchor, contact_friction_shared_anchor, friction_patches
    )
    friction_point_a, friction_point_b = contact_row_points(
        c, 1, point_a_world, point_b_world, contact_shared_anchor, contact_friction_shared_anchor, friction_patches
    )

    for side in range(2):
        art = art_a
        body = body_a
        point = normal_point_a
        friction_point = friction_point_a
        sign = 1.0
        if side == 1:
            art = art_b
            body = body_b
            point = normal_point_b
            friction_point = friction_point_b
            sign = -1.0
        if art < 0 or articulation_response_dof_count[art] != target_size:
            continue
        group_idx = art_group_idx[art]
        dof_start = art_dof_start[art]
        origin = articulation_origin[art]
        for row in range(row_count):
            direction = normal
            row_point = point
            if row == 1:
                direction = t0
                row_point = friction_point
            elif row == 2:
                direction = t1
                row_point = friction_point
            accumulate_jacobian_row_world(
                body,
                sign,
                row_point,
                origin,
                direction,
                body_to_joint,
                joint_ancestor,
                joint_qd_start,
                joint_S_s,
                dof_start,
                target_size,
                group_idx,
                slot + row,
                J_group,
            )


@wp.kernel
def populate_world_J_for_size(
    contact_count: wp.array[int],
    total_num_threads: int,
    contact_point0: wp.array[wp.vec3],
    contact_point1: wp.array[wp.vec3],
    contact_normal: wp.array[wp.vec3],
    contact_shape0: wp.array[int],
    contact_shape1: wp.array[int],
    contact_thickness0: wp.array[float],
    contact_thickness1: wp.array[float],
    contact_slot: wp.array[int],
    contact_art_a: wp.array[int],
    contact_art_b: wp.array[int],
    contact_path: wp.array[int],
    contact_slots_needed: wp.array[int],
    target_size: int,
    articulation_response_dof_count: wp.array[int],
    art_group_idx: wp.array[int],
    art_dof_start: wp.array[int],
    articulation_origin: wp.array[wp.vec3],
    body_to_joint: wp.array[int],
    joint_ancestor: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_S_s: wp.array[wp.spatial_vector],
    shape_body: wp.array[int],
    body_q: wp.array[wp.transform],
    friction_patches: FrictionPatches,
    contact_shared_anchor: int,
    contact_friction_shared_anchor: int,
    # outputs
    J_group: wp.array3d[float],
):
    """Populate the dense contact Jacobians of one articulation-size group."""
    total_contacts = wp.min(contact_count[0], contact_point0.shape[0])
    for c in range(wp.tid(), total_contacts, total_num_threads):
        _populate_world_J_for_size_contact(
            c,
            contact_point0,
            contact_point1,
            contact_normal,
            contact_shape0,
            contact_shape1,
            contact_thickness0,
            contact_thickness1,
            contact_slot,
            contact_art_a,
            contact_art_b,
            contact_path,
            contact_slots_needed,
            target_size,
            articulation_response_dof_count,
            art_group_idx,
            art_dof_start,
            articulation_origin,
            body_to_joint,
            joint_ancestor,
            joint_qd_start,
            joint_S_s,
            shape_body,
            body_q,
            friction_patches,
            contact_shared_anchor,
            contact_friction_shared_anchor,
            J_group,
        )


@wp.kernel
def finalize_world_constraint_counts(
    world_slot_counter: wp.array[int],
    max_constraints: int,
    slots_per_contact: int,
    first_rejected_slot: wp.array[int],
    # outputs
    world_constraint_count: wp.array[int],
):
    """Turn the monotone slot counter into the row count.

    The count is the counter truncated at the first rejected reservation and at
    ``max_constraints``: rows at or past the first rejected slot were reserved by
    contacts the allocator dropped, so every accepted contact lies below it.

    The ``slots_per_contact`` argument is accepted for backwards
    compatibility but is no longer used for rounding, because the
    constraint buffer may now contain a mix of 3-row contact groups and
    single-row joint-limit constraints.
    """
    world = wp.tid()
    count = wp.min(world_slot_counter[world], first_rejected_slot[world])
    if count > max_constraints:
        count = max_constraints
    world_constraint_count[world] = count


@wp.kernel
def apply_augmented_mass_diagonal_grouped(
    group_to_art: wp.array[int],
    articulation_dof_start: wp.array[int],
    n_dofs: int,
    max_dofs: int,
    mass_update_mask: wp.array[int],
    row_counts: wp.array[int],
    row_dof_index: wp.array[int],
    row_K: wp.array[float],
    # outputs
    H_group: wp.array3d[float],  # [n_arts, n_dofs, n_dofs]
):
    """Apply augmented mass diagonal for grouped H storage."""
    idx = wp.tid()
    articulation = group_to_art[idx]

    if mass_update_mask[articulation] == 0:
        return

    count = row_counts[articulation]
    if count == 0:
        return

    dof_start = articulation_dof_start[articulation]

    for i in range(count):
        row_index = articulation * max_dofs + i
        dof = row_dof_index[row_index]
        local = dof - dof_start
        if local < 0 or local >= n_dofs:
            continue

        K = row_K[row_index]
        if K <= 0.0:
            continue

        H_group[idx, local, local] += K


@wp.kernel
def scatter_augmented_drive_dof_K(
    group_to_art: wp.array[int],
    articulation_dof_start: wp.array[int],
    n_dofs: int,
    max_dofs: int,
    mass_update_mask: wp.array[int],
    row_counts: wp.array[int],
    row_dof_index: wp.array[int],
    row_K: wp.array[float],
    # outputs
    dof_K: wp.array[float],
):
    """Write each DOF's combined implicit drive and passive damping diagonal for a mass refresh.

    The DOF-indexed form of :func:`apply_augmented_mass_diagonal_grouped`, consumed by the
    sparse mass factors, which assemble the mass matrix without dense storage.
    """
    idx = wp.tid()
    articulation = group_to_art[idx]
    if mass_update_mask[articulation] == 0:
        return
    dof_start = articulation_dof_start[articulation]
    for local in range(n_dofs):
        dof_K[dof_start + local] = 0.0
    for i in range(row_counts[articulation]):
        row_index = articulation * max_dofs + i
        dof = row_dof_index[row_index]
        local = dof - dof_start
        K = row_K[row_index]
        if local >= 0 and local < n_dofs and K > 0.0:
            dof_K[dof] = K


@wp.kernel
def invert_lower_factor_grouped(
    group_to_art: wp.array[int],
    mass_update_mask: wp.array[int],
    n_dofs: int,
    L_group: wp.array3d[float],
    # outputs
    Linv_group: wp.array3d[float],
):
    """Invert each refreshed lower Cholesky factor of a size group by forward substitution."""
    idx = wp.tid()
    if mass_update_mask[group_to_art[idx]] == 0:
        return
    for col in range(n_dofs):
        for row in range(n_dofs):
            if row < col:
                Linv_group[idx, row, col] = 0.0
                continue
            value = float(0.0)
            if row == col:
                value = 1.0
            for k in range(col, row):
                value -= L_group[idx, row, k] * Linv_group[idx, k, col]
            Linv_group[idx, row, col] = value / L_group[idx, row, row]


@wp.kernel(enable_backward=False)
def copy_unarticulated_body_state(
    bodies: wp.array[int],
    body_q_in: wp.array[wp.transform],
    body_qd_in: wp.array[wp.spatial_vector],
    # outputs
    body_q_out: wp.array[wp.transform],
    body_qd_out: wp.array[wp.spatial_vector],
):
    """Pass the prescribed state of bodies outside every articulation through the step."""
    body = bodies[wp.tid()]
    body_q_out[body] = body_q_in[body]
    body_qd_out[body] = body_qd_in[body]


@wp.kernel
def stash_body_velocities(
    bodies: wp.array[int],
    # outputs
    body_qd: wp.array[wp.spatial_vector],
    saved_qd: wp.array[wp.spatial_vector],
):
    """Save the listed bodies' velocities and zero them."""
    i = wp.tid()
    body = bodies[i]
    saved_qd[i] = body_qd[body]
    body_qd[body] = wp.spatial_vector()


@wp.kernel
def restore_body_velocities(
    bodies: wp.array[int],
    saved_qd: wp.array[wp.spatial_vector],
    # outputs
    body_qd: wp.array[wp.spatial_vector],
):
    """Restore the velocities :func:`stash_body_velocities` saved."""
    i = wp.tid()
    body_qd[bodies[i]] = saved_qd[i]


@wp.kernel
def update_body_qd_from_featherstone(
    body_v_s: wp.array[wp.spatial_vector],
    body_q: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    body_to_articulation: wp.array[int],
    articulation_origin: wp.array[wp.vec3],
    body_active: wp.array[int],
    body_qd_out: wp.array[wp.spatial_vector],
):
    tid = wp.tid()
    art = body_to_articulation[tid]
    # copy_unarticulated_body_state publishes bodies outside every articulation.
    if body_active[tid] == 0 or art < 0:
        return

    twist = body_v_s[tid]  # spatial twist about origin
    v0 = wp.spatial_top(twist)
    w = wp.spatial_bottom(twist)

    X_wb = body_q[tid]
    com_local = body_com[tid]
    com_world = wp.transform_point(X_wb, com_local)
    com_rel = com_world - articulation_origin[art]

    v_com = v0 + wp.cross(w, com_rel)

    body_qd_out[tid] = wp.spatial_vector(v_com, w)


# =============================================================================
# World-Level PGS and Velocity Kernels for Multi-Articulation
# =============================================================================


@wp.kernel
def compute_world_contact_bias(
    world_constraint_count: wp.array[int],
    world_phi: wp.array2d[float],
    world_row_type: wp.array2d[int],
    world_target_velocity: wp.array2d[float],
    pgs_beta: float,
    friction_anchor_beta: float,
    contact_speculative_scale: float,
    contact_w: float,
    dt: float,
    # outputs
    world_rhs: wp.array2d[float],
    world_row_w: wp.array2d[float],
):
    """Compute the bias of each dense row; the solve adds ``J v`` every iteration.

    ``rhs = -target_velocity + bias``. Penetrating contacts and violated joint limits
    get the Baumgarte term ``beta * phi / dt``; separated contacts may close
    ``contact_speculative_scale`` times their gap during the step, and limits within
    their activation gap the remaining gap. Mimic and connect rows get the Baumgarte
    term for either sign of ``phi``. Friction rows of persistent patches get
    ``friction_anchor_beta * phi / dt`` from the anchor displacement ``phi`` (zero for
    point friction). Velocity-limit rows have no position bias.

    ``world_row_w`` receives the regularization weight of each row: ``contact_w`` for
    penetrating contacts and 1 otherwise. It is written only when regularization is on
    (``contact_w < 1``).
    """
    world = wp.tid()
    inv_dt = 1.0 / dt
    for i in range(world_constraint_count[world]):
        phi = world_phi[world, i]
        row_type = world_row_type[world, i]
        rhs = -world_target_velocity[world, i]
        row_w = float(1.0)
        if row_type == PGS_CONSTRAINT_TYPE_CONTACT:
            if phi <= 0.0:
                rhs += pgs_beta * phi * inv_dt
                row_w = contact_w
            else:
                rhs += contact_speculative_scale * phi * inv_dt
        elif row_type == PGS_CONSTRAINT_TYPE_FRICTION:
            rhs += friction_anchor_beta * phi * inv_dt
        elif row_type == PGS_CONSTRAINT_TYPE_JOINT_LIMIT:
            if phi < 0.0:
                rhs += pgs_beta * phi * inv_dt
            else:
                rhs += phi * inv_dt
        elif row_type == PGS_CONSTRAINT_TYPE_MIMIC or row_type == PGS_CONSTRAINT_TYPE_CONNECT:
            # Equality rows correct the violation in both directions.
            rhs += pgs_beta * phi * inv_dt
        world_rhs[world, i] = rhs
        if contact_w < 1.0:
            world_row_w[world, i] = row_w


@wp.kernel
def bound_world_contact_depenetration_bias(
    world_constraint_count: wp.array[int],
    max_constraints: int,
    world_phi: wp.array2d[float],
    world_row_type: wp.array2d[int],
    world_target_velocity: wp.array2d[float],
    world_row_max_depenetration_velocity: wp.array2d[float],
    pgs_beta: float,
    dt: float,
    # in/out
    world_rhs: wp.array2d[float],
):
    """Bound the Baumgarte term of each penetrating dense contact by the row's maximum depenetration velocity.

    Must run right after :func:`compute_world_contact_bias`.
    """
    tid = wp.tid()
    world = tid // max_constraints
    i = tid - world * max_constraints
    if i >= world_constraint_count[world] or world_row_type[world, i] != PGS_CONSTRAINT_TYPE_CONTACT:
        return
    phi = world_phi[world, i]
    bound = world_row_max_depenetration_velocity[world, i]
    if phi <= 0.0 and pgs_beta * phi * (1.0 / dt) < -bound:
        world_rhs[world, i] = -world_target_velocity[world, i] - bound


@wp.kernel
def apply_world_contact_restitution(
    world_constraint_count: wp.array[int],
    max_constraints: int,
    world_dof_count: wp.array[int],
    world_phi: wp.array2d[float],
    world_row_type: wp.array2d[int],
    world_target_velocity: wp.array2d[float],
    world_row_rebound_velocity: wp.array2d[float],
    world_incident_velocity: wp.array[float],
    world_dof_indices: wp.array2d[int],
    world_J: wp.array3d[float],
    dt: float,
    write_row_w: int,
    # in/out
    world_rhs: wp.array2d[float],
    world_row_w: wp.array2d[float],
):
    """Replace the bias of an impacting dense contact by its rebound target.

    The incident velocity is the unconstrained velocity of the step. A contact with a
    rebound velocity that fires (see :func:`contact_restitution_fires`) gets ``rhs =
    -target - rebound``, solved rigidly (weight 1); the solve adds the live ``J v``.
    """
    tid = wp.tid()
    world = tid // max_constraints
    i = tid - world * max_constraints
    if i >= world_constraint_count[world]:
        return
    if world_row_type[world, i] != PGS_CONSTRAINT_TYPE_CONTACT:
        return
    rebound_velocity = world_row_rebound_velocity[world, i]
    if rebound_velocity <= 0.0:
        return

    phi = world_phi[world, i]
    target_vel = world_target_velocity[world, i]
    relative_incident = (
        world_contact_row_dot(world_dof_count, world_dof_indices, world_J, world_incident_velocity, world, i)
        - target_vel
    )
    if contact_restitution_fires(phi, relative_incident, dt):
        world_rhs[world, i] = -target_vel - rebound_velocity
        if write_row_w != 0:
            world_row_w[world, i] = 1.0


@wp.kernel
def compute_world_contact_velocity_bias(
    world_constraint_count: wp.array[int],
    max_constraints: int,
    world_dof_count: wp.array[int],
    world_phi: wp.array2d[float],
    world_row_type: wp.array2d[int],
    world_target_velocity: wp.array2d[float],
    world_row_rebound_velocity: wp.array2d[float],
    world_position_velocity: wp.array[float],
    world_incident_velocity: wp.array[float],
    world_dof_indices: wp.array2d[int],
    world_J: wp.array3d[float],
    dt: float,
    # outputs
    world_rhs: wp.array2d[float],
):
    """Build the dense right-hand side of the velocity-only iterations.

    The rows keep their position-solve Jacobians but drop the position bias. A positive
    gap row whose end gap after the position solve, ``phi + dt * (J v_position -
    target)``, stays above the slop keeps its speculative allowance ``phi / dt``, so a
    falling body is not stopped short of the surface; impacting contacts keep their
    rebound target. Joint limits keep their speculative allowance.
    """
    tid = wp.tid()
    world = tid // max_constraints
    i = tid - world * max_constraints
    if i >= world_constraint_count[world]:
        return
    inv_dt = 1.0 / dt
    phi = world_phi[world, i]
    row_type = world_row_type[world, i]
    target_vel = world_target_velocity[world, i]
    rhs = -target_vel

    if row_type == PGS_CONSTRAINT_TYPE_CONTACT:
        rebound_velocity = world_row_rebound_velocity[world, i]
        relative_incident = float(0.0)
        bounce = False
        if rebound_velocity > 0.0:
            relative_incident = (
                world_contact_row_dot(world_dof_count, world_dof_indices, world_J, world_incident_velocity, world, i)
                - target_vel
            )
            bounce = contact_restitution_fires(phi, relative_incident, dt)
        if bounce:
            rhs -= rebound_velocity
        elif phi > 0.0:
            jv_position = world_contact_row_dot(
                world_dof_count, world_dof_indices, world_J, world_position_velocity, world, i
            )
            end_gap = phi + dt * (jv_position - target_vel)
            if end_gap > _CONTACT_END_GAP_SLOP:
                rhs += phi * inv_dt
    elif row_type == PGS_CONSTRAINT_TYPE_JOINT_LIMIT:
        if phi >= 0.0:
            rhs += phi * inv_dt

    world_rhs[world, i] = rhs


@wp.kernel
def prepare_world_impulses(
    world_constraint_count: wp.array[int],
    max_constraints: int,
    warmstart: int,
    # in/out
    world_impulses: wp.array2d[float],
):
    """Cold-start the dense rows of each world before the contact warm-start gather.

    Cold solves clear the active rows only. Warm-started solves clear the whole
    capacity: only contact and friction rows carry an identity across steps, so every
    other row starts cold and no stale impulse survives a change of the row layout.
    """
    world = wp.tid()
    clear_count = max_constraints
    if warmstart == 0:
        clear_count = world_constraint_count[world]
    for i in range(clear_count):
        world_impulses[world, i] = 0.0


# =============================================================================
# Contact warm start
# =============================================================================


@wp.func
def _transport_warmstart_contact(
    normal: wp.vec3,
    previous_normal: wp.vec3,
    world: int,
    slot: int,
    count: int,
    row_type: wp.array2d[int],
    row_parent: wp.array2d[int],
    row_mu: wp.array2d[float],
    impulses: wp.array2d[float],
):
    """Rotate a carried tangent impulse into the current tangent frame and clamp it to the current cone.

    A carried normal impulse is dropped when it is not finite or the normal reversed.
    """
    normal_impulse = impulses[world, slot]
    if not wp.isfinite(normal_impulse) or wp.dot(normal, previous_normal) <= 0.0:
        normal_impulse = 0.0
    normal_impulse = wp.max(normal_impulse, 0.0)
    impulses[world, slot] = normal_impulse
    if slot + 2 >= count:
        return
    if (
        row_type[world, slot + 1] != PGS_CONSTRAINT_TYPE_FRICTION
        or row_type[world, slot + 2] != PGS_CONSTRAINT_TYPE_FRICTION
        or row_parent[world, slot + 1] != slot
        or row_parent[world, slot + 2] != slot
    ):
        return

    # Collision normals are A-to-B; every contact Jacobian uses B-to-A.
    old_t0, old_t1 = contact_tangent_basis(-previous_normal)
    new_t0, new_t1 = contact_tangent_basis(-normal)
    tangent_world = impulses[world, slot + 1] * old_t0 + impulses[world, slot + 2] * old_t1
    tangent = wp.vec2(wp.dot(tangent_world, new_t0), wp.dot(tangent_world, new_t1))
    magnitude = wp.length(tangent)
    radius = wp.max(row_mu[world, slot + 1] * normal_impulse, 0.0)
    if not wp.isfinite(magnitude) or radius <= 0.0:
        tangent = wp.vec2(0.0)
    elif magnitude > radius:
        tangent *= radius / magnitude
    impulses[world, slot + 1] = tangent[0]
    impulses[world, slot + 2] = tangent[1]


@wp.kernel
def snapshot_step_warmstart(
    dt: float,
    contact_generation: wp.array[wp.int32],
    contact_stream: int,
    # outputs
    history: wp.array[float],
    history_generation: wp.array[wp.int32],
    history_stream: wp.array[wp.int32],
):
    """Record the step and the contact set it solved on the device, so graph replays stay current.

    ``contact_stream`` identifies the contact buffer (0: the step had none); generations
    are only comparable within one buffer.
    """
    history[0] = dt
    history_stream[0] = contact_stream
    if contact_stream != 0:
        history_generation[0] = contact_generation[0]
    else:
        history_generation[0] = CONTACT_GENERATION_NONE


@wp.func
def warmstart_history_relation(
    contact_generation: wp.array[wp.int32],
    match_generation: wp.array[wp.int32],
    contact_stream: int,
    history_generation: wp.array[wp.int32],
    history_stream: wp.array[wp.int32],
):
    """Relate the current contact set to the solved history: 0 unrelated, 1 same set, 2 matched to it.

    ``match_generation`` is the generation of this buffer that the match indices refer
    to (:attr:`~newton.Contacts.rigid_contact_match_generation`). Only the solved
    generation makes them usable: after a pass into another buffer or a skipped pass,
    they refer to a contact set this solver never solved.
    """
    if contact_stream == 0 or history_stream[0] != contact_stream:
        return 0
    previous = history_generation[0]
    if previous == CONTACT_GENERATION_NONE:
        return 0
    if contact_generation[0] == previous:
        return 1
    if match_generation[0] == previous:
        return 2
    return 0


@wp.kernel
def gather_contact_warmstart(
    contact_count: wp.array[int],
    route: int,
    contact_path: wp.array[int],
    contact_slot: wp.array[int],
    contact_world: wp.array[int],
    match_index: wp.array[int],
    match_generation: wp.array[wp.int32],
    prev_slot_sorted: wp.array[int],
    prev_impulses: wp.array2d[float],
    prev_row_type: wp.array2d[int],
    prev_row_parent: wp.array2d[int],
    constraint_count: wp.array[int],
    row_type: wp.array2d[int],
    row_parent: wp.array2d[int],
    contact_normal: wp.array[wp.vec3],
    previous_normal: wp.array[wp.vec3],
    row_mu: wp.array2d[float],
    decay: float,
    dt: float,
    history: wp.array[float],
    contact_generation: wp.array[wp.int32],
    contact_stream: int,
    history_generation: wp.array[wp.int32],
    history_stream: wp.array[wp.int32],
    max_constraints: int,
    # in/out
    impulses: wp.array2d[float],
):
    """Seed the impulses of one row family (dense or free-body) from the previous step by contact identity.

    ``prev_slot_sorted`` maps a contact's index in the contact set the previous step
    solved to its first row then, so contacts keep their impulses when their rows move.
    When the solver steps again on the same contact set (same buffer ``contact_stream``,
    unchanged generation) the index is ``c`` itself. When the buffer's last collision
    pass matched against the solved set (``match_generation`` equals the solved
    generation), ``match_index[c]`` is contact ``c``'s index in that set. Any other
    relation (another buffer, skipped collision passes, a pass after the pipeline wrote
    another buffer, no history) starts every contact cold, since the match indices then
    refer to an unsolved set.
    A friction row is seeded only when both steps allocated it for the contact
    (contacts may change between one and three rows). Unmatched contacts stay cold.
    Seeded impulses are scaled by ``decay`` and by ``dt / history[0]``, the ratio of the
    step to the previous one (impulses are proportional to the step for steady loads),
    then the tangent impulse is transported to the current tangent frame and clamped to
    the current friction cone.
    """
    c = wp.tid()
    if c >= contact_count[0] or contact_path[c] != route:
        return
    new_slot = contact_slot[c]
    if new_slot < 0:
        return
    world = contact_world[c]
    count = constraint_count[world]
    if new_slot >= count:
        return

    relation = warmstart_history_relation(
        contact_generation, match_generation, contact_stream, history_generation, history_stream
    )
    if relation == 0:
        return
    mi = match_index[c]
    if relation == 1:
        mi = c
    if mi < 0:
        return
    dt_scale = warmstart_dt_scale(dt, history)
    prev_slot = prev_slot_sorted[mi]
    if prev_slot < 0 or prev_slot >= max_constraints:
        return

    if (
        row_type[world, new_slot] == PGS_CONSTRAINT_TYPE_CONTACT
        and prev_row_type[world, prev_slot] == PGS_CONSTRAINT_TYPE_CONTACT
    ):
        impulses[world, new_slot] = decay * dt_scale * prev_impulses[world, prev_slot]
    for r in range(1, 3):
        new_r = new_slot + r
        prev_r = prev_slot + r
        if (
            new_r < count
            and prev_r < max_constraints
            and row_type[world, new_r] == PGS_CONSTRAINT_TYPE_FRICTION
            and row_parent[world, new_r] == new_slot
            and prev_row_type[world, prev_r] == PGS_CONSTRAINT_TYPE_FRICTION
            and prev_row_parent[world, prev_r] == prev_slot
        ):
            impulses[world, new_r] = decay * dt_scale * prev_impulses[world, prev_r]

    _transport_warmstart_contact(
        contact_normal[c],
        previous_normal[mi],
        world,
        new_slot,
        count,
        row_type,
        row_parent,
        row_mu,
        impulses,
    )


@wp.kernel
def snapshot_contact_warmstart(
    contact_count: wp.array[int],
    contact_path: wp.array[int],
    contact_slot: wp.array[int],
    contact_normal: wp.array[wp.vec3],
    previous_dense_slot: wp.array[int],
    previous_mf_slot: wp.array[int],
    previous_propagation_slot: wp.array[int],
    previous_normal: wp.array[wp.vec3],
):
    """Record each contact's first row per family and its normal for the next step's gather."""
    contact = wp.tid()
    count = contact_count[0]
    active = contact < count and count <= contact_normal.shape[0]
    path = int(-1)
    slot = int(-1)
    if active:
        path = contact_path[contact]
        slot = contact_slot[contact]
        previous_normal[contact] = contact_normal[contact]
    previous_dense_slot[contact] = wp.where(path == 0, slot, -1)
    previous_mf_slot[contact] = wp.where(path == 1, slot, -1)
    previous_propagation_slot[contact] = wp.where(path == 2, slot, -1)


@wp.kernel
def snapshot_row_warmstart(
    impulses: wp.array2d[float],
    row_type: wp.array2d[int],
    row_parent: wp.array2d[int],
    has_contacts: int,
    # outputs
    prev_impulses: wp.array2d[float],
    prev_row_type: wp.array2d[int],
    prev_row_parent: wp.array2d[int],
):
    """Save one row family's impulses and row layout; a step without contacts carries nothing."""
    world, row = wp.tid()
    prev_impulses[world, row] = impulses[world, row]
    if has_contacts != 0:
        prev_row_type[world, row] = row_type[world, row]
        prev_row_parent[world, row] = row_parent[world, row]
    else:
        prev_row_type[world, row] = -1
        prev_row_parent[world, row] = -1


@wp.kernel
def reset_row_warmstart(
    world_mask: wp.array[wp.bool],
    world_count: int,
    global_shares_world_zero: int,
    prev_impulses: wp.array2d[float],
    prev_row_type: wp.array2d[int],
    prev_row_parent: wp.array2d[int],
):
    """Discard the carried impulses of the worlds selected by a ``(world_count + 1,)`` mask.

    Global (world ``-1``) articulations are solved in world 0's rows, so a reset of the
    global entry also discards world 0's carry while a responding global articulation
    exists.
    """
    world, row = wp.tid()
    if world_mask:
        selected = False
        if world < world_count:
            selected = world_mask[world]
        if world == 0 and global_shares_world_zero != 0 and world_mask[world_count]:
            selected = True
        if not selected:
            return
    prev_impulses[world, row] = 0.0
    prev_row_type[world, row] = -1
    prev_row_parent[world, row] = -1


@wp.kernel
def apply_world_impulses_to_velocity(
    world_constraint_count: wp.array[int],
    world_dof_indices: wp.array2d[int],
    max_world_dofs: int,
    Y_world: wp.array3d[float],
    world_impulses: wp.array2d[float],
    # in/out
    velocity: wp.array[float],
):
    """Add the velocity ``Y lambda`` of the seeded dense impulses to the world velocity."""
    tid = wp.tid()
    world = tid // max_world_dofs
    d = tid - world * max_world_dofs
    global_dof = world_dof_indices[world, d]
    if global_dof < 0:
        return
    delta_v = float(0.0)
    for i in range(world_constraint_count[world]):
        delta_v += Y_world[world, i, d] * world_impulses[world, i]
    velocity[global_dof] += delta_v


@wp.kernel
def build_mf_body_map(
    mf_constraint_count: wp.array[int],
    mf_body_a: wp.array2d[int],
    mf_body_b: wp.array2d[int],
    body_to_articulation: wp.array[int],
    art_dof_start: wp.array[int],
    max_mf_bodies: int,
    # outputs
    mf_body_list: wp.array2d[int],
    mf_body_dof_start: wp.array2d[int],
    mf_body_count: wp.array[int],
    mf_local_body_a: wp.array2d[int],
    mf_local_body_b: wp.array2d[int],
):
    """Build each world's table of free bodies with rows and map every row's bodies into it."""
    world = wp.tid()
    m = mf_constraint_count[world]
    n_bodies = int(0)
    for i in range(m):
        for side in range(2):
            body = mf_body_a[world, i]
            if side == 1:
                body = mf_body_b[world, i]
            local = int(-1)
            if body >= 0:
                for b in range(n_bodies):
                    if mf_body_list[world, b] == body:
                        local = b
                        break
                if local < 0 and n_bodies < max_mf_bodies:
                    local = n_bodies
                    mf_body_list[world, n_bodies] = body
                    mf_body_dof_start[world, n_bodies] = art_dof_start[body_to_articulation[body]]
                    n_bodies += 1
            if side == 0:
                mf_local_body_a[world, i] = local
            else:
                mf_local_body_b[world, i] = local
    mf_body_count[world] = n_bodies


@wp.kernel
def apply_mf_warmstart_impulses(
    mf_constraint_count: wp.array[int],
    mf_body_count: wp.array[int],
    mf_body_dof_start: wp.array2d[int],
    mf_local_body_a: wp.array2d[int],
    mf_local_body_b: wp.array2d[int],
    mf_MiJt_a: wp.array3d[float],
    mf_MiJt_b: wp.array3d[float],
    mf_impulses: wp.array2d[float],
    max_mf_bodies: int,
    # in/out
    velocity: wp.array[float],
):
    """Add the velocity of the seeded free-body impulses, so velocity and impulses start consistent.

    The solve updates the velocity by ``M^-1 J^T (lambda_new - lambda_old)``; without
    this, retracting a seeded normal impulse would pull the bodies together.
    """
    tid = wp.tid()
    component = tid % 6
    local_body = (tid // 6) % max_mf_bodies
    world = tid // (6 * max_mf_bodies)
    if local_body >= mf_body_count[world]:
        return

    global_dof = mf_body_dof_start[world, local_body] + component
    delta_velocity = float(0.0)
    for i in range(mf_constraint_count[world]):
        impulse = mf_impulses[world, i]
        if impulse == 0.0:
            continue
        if mf_local_body_a[world, i] == local_body:
            delta_velocity += mf_MiJt_a[world, i, component] * impulse
        if mf_local_body_b[world, i] == local_body:
            delta_velocity += mf_MiJt_b[world, i, component] * impulse
    velocity[global_dof] += delta_velocity


# =============================================================================
# Fully Matrix-Free PGS Kernels (velocity-space Jacobi)
# =============================================================================


@wp.kernel
def diag_from_JY_par_art(
    J_group: wp.array3d[float],  # [n_arts_of_size, max_constraints, n_dofs]
    Y_group: wp.array3d[float],  # [n_arts_of_size, max_constraints, n_dofs]
    group_to_art: wp.array[int],
    art_to_world: wp.array[int],
    world_constraint_count: wp.array[int],
    n_dofs: int,
    max_constraints: int,
    n_arts: int,
    # output
    world_diag: wp.array2d[float],
):
    """Compute diagonal of Delassus from J and Y without assembling the full matrix.

    diag[w,c] += sum_k J[idx,c,k] * Y[idx,c,k]. Thread dim: n_arts * max_constraints.
    """
    tid = wp.tid()
    c = tid % max_constraints
    idx = tid // max_constraints
    if idx >= n_arts:
        return
    art = group_to_art[idx]
    world = art_to_world[art]
    if c >= world_constraint_count[world]:
        return
    val = float(0.0)
    for k in range(n_dofs):
        val += J_group[idx, c, k] * Y_group[idx, c, k]
    if val != 0.0:
        wp.atomic_add(world_diag, world, c, val)


@wp.kernel
def accumulate_group_diag_worlds(
    group_diag: wp.array2d[float],
    world_group_art_start: wp.array[int],
    world_group_to_art: wp.array[int],
    art_group_idx: wp.array[int],
    world_constraint_count: wp.array[int],
    max_constraints: int,
    # output
    world_diag: wp.array2d[float],
):
    """Accumulate one size group's response diagonal in deterministic world order."""
    tid = wp.tid()
    c = tid % max_constraints
    world = tid // max_constraints
    if c >= world_constraint_count[world]:
        return
    value = float(0.0)
    for offset in range(world_group_art_start[world], world_group_art_start[world + 1]):
        art = world_group_to_art[offset]
        value += group_diag[art_group_idx[art], c]
    if value != 0.0:
        world_diag[world, c] += value


@wp.kernel
def gather_JY_to_world(
    group_to_art: wp.array[int],
    art_to_world: wp.array[int],
    articulation_world_dof_offset: wp.array[int],
    world_constraint_count: wp.array[int],
    J_group: wp.array3d[float],
    Y_group: wp.array3d[float],
    n_dofs: int,
    max_constraints: int,
    n_arts: int,
    # outputs
    J_world: wp.array3d[float],
    Y_world: wp.array3d[float],
):
    """Gather per-size-group J/Y into world-indexed arrays.

    Thread dim: n_arts * max_constraints * n_dofs.
    """
    tid = wp.tid()
    d = tid % n_dofs
    remainder = tid // n_dofs
    c = remainder % max_constraints
    idx = remainder // max_constraints
    if idx >= n_arts:
        return
    art = group_to_art[idx]
    world = art_to_world[art]
    if c >= world_constraint_count[world]:
        return
    local_d = articulation_world_dof_offset[art] + d
    # Write unconditionally (including zeros) so J_world/Y_world don't need pre-zeroing
    J_world[world, c, local_d] = J_group[idx, c, d]
    Y_world[world, c, local_d] = Y_group[idx, c, d]


@wp.kernel
def diag_from_JY_world(
    world_constraint_count: wp.array[int],
    local_solve_owner: wp.array[int],
    world_dof_count: wp.array[int],
    J_world: wp.array3d[float],
    Y_world: wp.array3d[float],
    max_constraints: int,
    # output
    world_diag: wp.array2d[float],
):
    """Compute the matrix-free Delassus diagonal from world-indexed J/Y buffers."""
    tid = wp.tid()
    row = tid % max_constraints
    world = tid // max_constraints
    if row >= world_constraint_count[world]:
        return
    # Local owners compute their response diagonals in their fused solve.
    if local_solve_owner[world] != PGS_LOCAL_SOLVE_OWNER_GENERAL:
        return

    value = float(0.0)
    for dof in range(world_dof_count[world]):
        value += J_world[world, row, dof] * Y_world[world, row, dof]
    world_diag[world, row] = value


# =============================================================================
# Matrix-Free PGS Kernels for Free Rigid Bodies
# =============================================================================


@wp.func
def _build_mf_contact_row(
    c: int,
    contact_point0: wp.array[wp.vec3],
    contact_point1: wp.array[wp.vec3],
    contact_normal: wp.array[wp.vec3],
    contact_shape0: wp.array[int],
    contact_shape1: wp.array[int],
    contact_thickness0: wp.array[float],
    contact_thickness1: wp.array[float],
    contact_world: wp.array[int],
    contact_slot: wp.array[int],
    contact_path: wp.array[int],
    contact_art_a: wp.array[int],
    contact_art_b: wp.array[int],
    articulation_response_dof_count: wp.array[int],
    articulation_origin: wp.array[wp.vec3],
    shape_body: wp.array[int],
    body_q: wp.array[wp.transform],
    body_v_s: wp.array[wp.spatial_vector],
    contact_surface_velocity: wp.array[wp.vec3],
    prescribed_articulation: wp.array[int],
    has_target_velocity: int,
    shape_material_mu: wp.array[float],
    shape_material_friction_mode: wp.array[wp.int32],
    contact_slots_needed: wp.array[int],
    shape_material_restitution: wp.array[float],
    friction_patches: FrictionPatches,
    friction_anchor_beta: float,
    contact_shared_anchor: int,
    contact_friction_shared_anchor: int,
    restitution_velocity_threshold: float,
    recovery_phi: wp.array[float],
    rigid_body_max_depenetration_velocity: wp.array[float],
    # outputs
    mf_body_a: wp.array2d[int],
    mf_body_b: wp.array2d[int],
    mf_J_a: wp.array3d[float],
    mf_J_b: wp.array3d[float],
    mf_row_type: wp.array2d[int],
    mf_row_parent: wp.array2d[int],
    mf_row_mu: wp.array2d[float],
    mf_phi: wp.array2d[float],
    mf_target_velocity: wp.array2d[float],
    mf_row_rebound_velocity: wp.array2d[float],
    mf_row_max_depenetration_velocity: wp.array2d[float],
):
    """Build the normal row and, when allocated, the two sliding friction rows of a free-body contact.

    A free body's generalized velocity is ``[v, omega]`` of its articulation origin, so
    each side's row is ``J = [d, r x d]`` with ``r`` the contact point relative to that
    origin. With friction patches the friction rows act at the patch anchor points and
    their ``phi`` holds ``friction_anchor_beta`` times the anchor's tangential displacement.
    """
    if contact_path[c] != 1:
        return
    slot = contact_slot[c]
    if slot < 0:
        return

    world = contact_world[c]
    shape_a = contact_shape0[c]
    shape_b = contact_shape1[c]
    normal = -contact_normal[c]
    body_a = -1
    body_b = -1
    if shape_a >= 0:
        body_a = shape_body[shape_a]
    if shape_b >= 0:
        body_b = shape_body[shape_b]

    # Zero-DOF articulations contribute collision geometry but own no response;
    # treat them like ground after using their transforms for the contact points.
    response_body_a = -1
    response_body_b = -1
    if body_a >= 0 and contact_art_a[c] >= 0 and articulation_response_dof_count[contact_art_a[c]] > 0:
        response_body_a = body_a
    if body_b >= 0 and contact_art_b[c] >= 0 and articulation_response_dof_count[contact_art_b[c]] > 0:
        response_body_b = body_b

    point_a_world, point_b_world = _contact_points_world(
        c, body_a, body_b, normal, contact_point0, contact_point1, contact_thickness0, contact_thickness1, body_q
    )
    phi = wp.dot(normal, point_a_world - point_b_world)
    restitution = mixed_contact_restitution(shape_a, shape_b, shape_material_restitution)
    if recovery_phi and recovery_phi[c] <= 0.0:
        phi = recovery_phi[c]
        restitution = 0.0
    mu = _contact_mu(shape_a, shape_b, shape_material_mu, shape_material_friction_mode)
    point_a_normal, point_b_normal = contact_row_points(
        c, 0, point_a_world, point_b_world, contact_shared_anchor, contact_friction_shared_anchor, friction_patches
    )
    rebound_velocity = contact_rebound_velocity(
        restitution,
        body_a,
        contact_art_a[c],
        body_b,
        contact_art_b[c],
        point_a_normal,
        point_b_normal,
        normal,
        articulation_origin,
        body_v_s,
        restitution_velocity_threshold,
    )
    t0, t1 = contact_tangent_basis(normal)

    # The data-dependent bound keeps this loop from being unrolled, which would change its float rounding.
    for row_offset in range(contact_slots_needed[c]):
        # Rows past the sliding pair are angular; build_mf_angular_friction_rows writes them.
        if row_offset >= 3:
            continue
        row_idx = slot + row_offset
        d = normal
        if row_offset == 1:
            d = t0
        elif row_offset == 2:
            d = t1
        row_point_a, row_point_b = contact_row_points(
            c,
            row_offset,
            point_a_world,
            point_b_world,
            contact_shared_anchor,
            contact_friction_shared_anchor,
            friction_patches,
        )

        if response_body_a >= 0:
            ang_a = wp.cross(row_point_a - articulation_origin[contact_art_a[c]], d)
            mf_J_a[world, row_idx, 0] = d[0]
            mf_J_a[world, row_idx, 1] = d[1]
            mf_J_a[world, row_idx, 2] = d[2]
            mf_J_a[world, row_idx, 3] = ang_a[0]
            mf_J_a[world, row_idx, 4] = ang_a[1]
            mf_J_a[world, row_idx, 5] = ang_a[2]
        if response_body_b >= 0:
            ang_b = wp.cross(row_point_b - articulation_origin[contact_art_b[c]], d)
            mf_J_b[world, row_idx, 0] = -d[0]
            mf_J_b[world, row_idx, 1] = -d[1]
            mf_J_b[world, row_idx, 2] = -d[2]
            mf_J_b[world, row_idx, 3] = -ang_b[0]
            mf_J_b[world, row_idx, 4] = -ang_b[1]
            mf_J_b[world, row_idx, 5] = -ang_b[2]

        mf_body_a[world, row_idx] = response_body_a
        mf_body_b[world, row_idx] = response_body_b
        mf_row_mu[world, row_idx] = mu
        if row_offset == 0:
            mf_row_type[world, row_idx] = PGS_CONSTRAINT_TYPE_CONTACT
            mf_row_parent[world, row_idx] = -1
            mf_phi[world, row_idx] = phi
            mf_row_rebound_velocity[world, row_idx] = rebound_velocity
            mf_row_max_depenetration_velocity[world, row_idx] = contact_max_depenetration_velocity(
                body_a, body_b, rigid_body_max_depenetration_velocity
            )
        else:
            mf_row_type[world, row_idx] = PGS_CONSTRAINT_TYPE_FRICTION
            mf_row_parent[world, row_idx] = slot
            mf_phi[world, row_idx] = friction_anchor_beta * friction_patches.phi[c][row_offset - 1]
            mf_row_rebound_velocity[world, row_idx] = 0.0
        if has_target_velocity != 0:
            target = prescribed_relative_contact_target(
                body_a,
                contact_art_a[c],
                body_b,
                contact_art_b[c],
                row_point_a,
                row_point_b,
                d,
                prescribed_articulation,
                articulation_origin,
                body_v_s,
            )
            if row_offset > 0:
                target += surface_contact_target(contact_surface_velocity, c, d)
            mf_target_velocity[world, row_idx] = target


@wp.kernel
def build_mf_contact_rows(
    contact_count: wp.array[int],
    total_num_threads: int,
    contact_point0: wp.array[wp.vec3],
    contact_point1: wp.array[wp.vec3],
    contact_normal: wp.array[wp.vec3],
    contact_shape0: wp.array[int],
    contact_shape1: wp.array[int],
    contact_thickness0: wp.array[float],
    contact_thickness1: wp.array[float],
    contact_world: wp.array[int],
    contact_slot: wp.array[int],
    contact_path: wp.array[int],
    contact_art_a: wp.array[int],
    contact_art_b: wp.array[int],
    articulation_response_dof_count: wp.array[int],
    articulation_origin: wp.array[wp.vec3],
    shape_body: wp.array[int],
    body_q: wp.array[wp.transform],
    body_v_s: wp.array[wp.spatial_vector],
    contact_surface_velocity: wp.array[wp.vec3],
    prescribed_articulation: wp.array[int],
    has_target_velocity: int,
    shape_material_mu: wp.array[float],
    shape_material_friction_mode: wp.array[wp.int32],
    contact_slots_needed: wp.array[int],
    shape_material_restitution: wp.array[float],
    friction_patches: FrictionPatches,
    friction_anchor_beta: float,
    contact_shared_anchor: int,
    contact_friction_shared_anchor: int,
    restitution_velocity_threshold: float,
    recovery_phi: wp.array[float],
    rigid_body_max_depenetration_velocity: wp.array[float],
    # outputs
    mf_body_a: wp.array2d[int],
    mf_body_b: wp.array2d[int],
    mf_J_a: wp.array3d[float],
    mf_J_b: wp.array3d[float],
    mf_row_type: wp.array2d[int],
    mf_row_parent: wp.array2d[int],
    mf_row_mu: wp.array2d[float],
    mf_phi: wp.array2d[float],
    mf_target_velocity: wp.array2d[float],
    mf_row_rebound_velocity: wp.array2d[float],
    mf_row_max_depenetration_velocity: wp.array2d[float],
):
    """Build the free-body contact rows with a grid-stride loop."""
    total_contacts = wp.min(contact_count[0], contact_point0.shape[0])
    for c in range(wp.tid(), total_contacts, total_num_threads):
        _build_mf_contact_row(
            c,
            contact_point0,
            contact_point1,
            contact_normal,
            contact_shape0,
            contact_shape1,
            contact_thickness0,
            contact_thickness1,
            contact_world,
            contact_slot,
            contact_path,
            contact_art_a,
            contact_art_b,
            articulation_response_dof_count,
            articulation_origin,
            shape_body,
            body_q,
            body_v_s,
            contact_surface_velocity,
            prescribed_articulation,
            has_target_velocity,
            shape_material_mu,
            shape_material_friction_mode,
            contact_slots_needed,
            shape_material_restitution,
            friction_patches,
            friction_anchor_beta,
            contact_shared_anchor,
            contact_friction_shared_anchor,
            restitution_velocity_threshold,
            recovery_phi,
            rigid_body_max_depenetration_velocity,
            mf_body_a,
            mf_body_b,
            mf_J_a,
            mf_J_b,
            mf_row_type,
            mf_row_parent,
            mf_row_mu,
            mf_phi,
            mf_target_velocity,
            mf_row_rebound_velocity,
            mf_row_max_depenetration_velocity,
        )


@wp.kernel
def clamp_free_rigid_angular_coefficients(
    shape_mu_torsional: wp.array[float],
    shape_mu_rolling: wp.array[float],
    scale: float,
    # outputs
    free_rigid_mu_torsional: wp.array[float],
    free_rigid_mu_rolling: wp.array[float],
):
    """Write each shape's torsional and rolling coefficients [m] times ``scale``, zero if negative or non-finite."""
    shape = wp.tid()
    torsional = shape_mu_torsional[shape] * scale
    rolling = shape_mu_rolling[shape] * scale
    if not wp.isfinite(torsional) or torsional < 0.0:
        torsional = 0.0
    if not wp.isfinite(rolling) or rolling < 0.0:
        rolling = 0.0
    free_rigid_mu_torsional[shape] = torsional
    free_rigid_mu_rolling[shape] = rolling


@wp.kernel
def build_mf_angular_friction_rows(
    contact_count: wp.array[int],
    total_num_threads: int,
    contact_normal: wp.array[wp.vec3],
    contact_shape0: wp.array[int],
    contact_shape1: wp.array[int],
    contact_world: wp.array[int],
    contact_slot: wp.array[int],
    contact_path: wp.array[int],
    contact_slots_needed: wp.array[int],
    contact_art_a: wp.array[int],
    contact_art_b: wp.array[int],
    articulation_response_dof_count: wp.array[int],
    shape_body: wp.array[int],
    body_v_s: wp.array[wp.spatial_vector],
    prescribed_articulation: wp.array[int],
    has_target_velocity: int,
    shape_material_friction_mode: wp.array[wp.int32],
    free_rigid_mu_torsional: wp.array[float],
    free_rigid_mu_rolling: wp.array[float],
    # outputs
    mf_body_a: wp.array2d[int],
    mf_body_b: wp.array2d[int],
    mf_J_a: wp.array3d[float],
    mf_J_b: wp.array3d[float],
    mf_row_type: wp.array2d[int],
    mf_row_parent: wp.array2d[int],
    mf_row_mu: wp.array2d[float],
    mf_phi: wp.array2d[float],
    mf_target_velocity: wp.array2d[float],
    mf_row_rebound_velocity: wp.array2d[float],
):
    """Write the rolling pair and spin row that follow a free-body contact's sliding pair.

    The rows are pure angular, ``J = [0, axis]`` on body A and ``[0, -axis]`` on body B, about the sliding
    rows' tangents and the B-to-A normal. Their coefficient [m] times the pooled normal load bounds them.
    """
    total_contacts = wp.min(contact_count[0], contact_normal.shape[0])
    for c in range(wp.tid(), total_contacts, total_num_threads):
        slots = contact_slots_needed[c]
        slot = contact_slot[c]
        if contact_path[c] != 1 or slot < 0 or slots <= 3:
            continue
        world = contact_world[c]
        shape_a = contact_shape0[c]
        shape_b = contact_shape1[c]
        torsional, rolling = free_rigid_angular_friction_coefficients(
            shape_a, shape_b, shape_material_friction_mode, free_rigid_mu_torsional, free_rigid_mu_rolling
        )
        body_a = -1
        body_b = -1
        if shape_a >= 0:
            body_a = shape_body[shape_a]
        if shape_b >= 0:
            body_b = shape_body[shape_b]
        response_body_a = -1
        response_body_b = -1
        if body_a >= 0 and contact_art_a[c] >= 0 and articulation_response_dof_count[contact_art_a[c]] > 0:
            response_body_a = body_a
        if body_b >= 0 and contact_art_b[c] >= 0 and articulation_response_dof_count[contact_art_b[c]] > 0:
            response_body_b = body_b
        normal = -contact_normal[c]
        t0, t1 = contact_tangent_basis(normal)
        for row_offset in range(3, slots):
            axis = normal
            row_type = PGS_CONSTRAINT_TYPE_CONTACT_SPIN
            mu = torsional
            if rolling > 0.0 and row_offset < 5:
                row_type = PGS_CONSTRAINT_TYPE_CONTACT_ROLLING
                mu = rolling
                axis = t0
                if row_offset == 4:
                    axis = t1
            row = slot + row_offset
            for k in range(3):
                mf_J_a[world, row, k] = 0.0
                mf_J_b[world, row, k] = 0.0
                mf_J_a[world, row, 3 + k] = axis[k]
                mf_J_b[world, row, 3 + k] = -axis[k]
            mf_body_a[world, row] = response_body_a
            mf_body_b[world, row] = response_body_b
            mf_row_type[world, row] = row_type
            mf_row_parent[world, row] = slot
            mf_row_mu[world, row] = mu
            mf_phi[world, row] = 0.0
            mf_row_rebound_velocity[world, row] = 0.0
            if has_target_velocity != 0:
                # A prescribed side's angular rate moves into the target, as its linear rate does for sliding rows.
                known = float(0.0)
                art_a = contact_art_a[c]
                art_b = contact_art_b[c]
                if body_a >= 0 and art_a >= 0 and prescribed_articulation[art_a] != 0:
                    known += wp.dot(axis, wp.spatial_bottom(body_v_s[body_a]))
                if body_b >= 0 and art_b >= 0 and prescribed_articulation[art_b] != 0:
                    known -= wp.dot(axis, wp.spatial_bottom(body_v_s[body_b]))
                mf_target_velocity[world, row] = -known


@wp.kernel
def accumulate_free_rigid_angular_wrenches_from_impulses(
    contact_count: wp.array[wp.int32],
    rigid_contact_max: int,
    contact_world: wp.array[wp.int32],
    contact_slot: wp.array[wp.int32],
    contact_path: wp.array[wp.int32],
    contact_slots_needed: wp.array[wp.int32],
    contact_normal: wp.array[wp.vec3],
    contact_shape0: wp.array[int],
    contact_shape1: wp.array[int],
    shape_body: wp.array[int],
    mf_constraint_count: wp.array[wp.int32],
    mf_row_type: wp.array2d[int],
    mf_impulses: wp.array2d[wp.float32],
    inv_dt: float,
    # outputs
    body_contact_wrench: wp.array[wp.spatial_vector],
):
    """Add the rolling and spin rows of each free-body contact to its two bodies as world-frame torques."""
    c = wp.tid()
    if c >= wp.min(contact_count[0], rigid_contact_max) or contact_path[c] != 1:
        return
    slot = contact_slot[c]
    if slot < 0:
        return
    world = contact_world[c]
    # Rebuild the row axes from the world contact basis; the rows' J is in each free body's anchor frame.
    normal = -contact_normal[c]
    t0, t1 = contact_tangent_basis(normal)
    torque = wp.vec3(0.0)
    for row in range(slot + 3, wp.min(slot + contact_slots_needed[c], mf_constraint_count[world])):
        axis = normal
        if mf_row_type[world, row] == PGS_CONSTRAINT_TYPE_CONTACT_ROLLING:
            axis = t0
            if row == slot + 4:
                axis = t1
        torque += mf_impulses[world, row] * inv_dt * axis
    if contact_shape0[c] >= 0 and shape_body[contact_shape0[c]] >= 0:
        wp.atomic_add(body_contact_wrench, shape_body[contact_shape0[c]], wp.spatial_vector(wp.vec3(0.0), torque))
    if contact_shape1[c] >= 0 and shape_body[contact_shape1[c]] >= 0:
        wp.atomic_add(body_contact_wrench, shape_body[contact_shape1[c]], wp.spatial_vector(wp.vec3(0.0), -torque))


@wp.kernel
def allocate_rigid_velocity_limit_slots(
    free_rigid_body_indices: wp.array[int],
    body_to_articulation: wp.array[int],
    art_to_world: wp.array[int],
    is_free_rigid: wp.array[int],
    body_flags: wp.array[wp.int32],
    rigid_body_max_linear_velocity: wp.array[float],
    rigid_body_max_angular_velocity: wp.array[float],
    articulation_root_dof_start: wp.array[int],
    joint_qd: wp.array[float],
    free_root_anchor: wp.array[wp.quat],
    velocity_limit_activation_fraction: float,
    mf_max_constraints: int,
    articulation_rows_active: wp.array[int],
    rigid_velocity_limit_slot: wp.array[int],
    rigid_velocity_limit_sign: wp.array[float],
    mf_slot_counter: wp.array[int],
    row_slot_mode: int,
    element_row_cursor: wp.array[int],
):
    """Allocate two signed MF velocity-limit rows per limited rigid velocity axis.

    Free-rigid generalized velocity is stored as six root DOFs:
    ``[lin_x, lin_y, lin_z, ang_x, ang_y, ang_z]``.  Each finite max speed
    contributes lower/upper unilateral rows with Jacobians ``+e_i`` and
    ``-e_i`` so the same stateless row projection used by articulated joint
    velocity limits can clamp the current scalar speed.

    ``velocity_limit_activation_fraction`` proximity-gates the allocation per
    axis, mirroring :func:`allocate_joint_velocity_limit_slots`: a positive
    fraction reserves the lower/upper pair only when the axis speed read from
    ``joint_qd`` at the free root's DOFs satisfies
    ``|qd[axis]| >= fraction * limit``. A fraction of ``0.0`` short-circuits
    the gate (``articulation_root_dof_start`` / ``joint_qd`` are not read) so
    the default allocation and slot ordering match the historical behavior
    exactly.
    """
    candidate = wp.tid()
    body = free_rigid_body_indices[candidate]
    base = 12 * candidate

    for row in range(12):
        rigid_velocity_limit_slot[base + row] = -1
        rigid_velocity_limit_sign[base + row] = 0.0

    art = body_to_articulation[body]
    if art < 0:
        return
    if is_free_rigid[art] == 0:
        return
    if (body_flags[body] & BodyFlags.KINEMATIC) != 0:
        return
    if articulation_rows_active[art] == 0:
        return

    world = art_to_world[art]
    if world < 0:
        return

    lin_limit = rigid_body_max_linear_velocity[body]
    ang_limit = rigid_body_max_angular_velocity[body]

    for axis in range(6):
        limit = lin_limit
        if axis >= 3:
            limit = ang_limit
        if limit <= 0.0 or not wp.isfinite(limit):
            continue

        # Proximity gate: only reserve the pair when this axis is within
        # ``fraction * limit`` of the box edge. The fraction==0 branch
        # short-circuits before any velocity read so the default path
        # allocates exactly as before (same slots, same order).
        if velocity_limit_activation_fraction > 0.0:
            # The limits bound world-axis components; joint_qd is in the parent-anchor frame.
            root_dof = articulation_root_dof_start[art] + 3 * (axis // 3)
            local = wp.vec3(joint_qd[root_dof], joint_qd[root_dof + 1], joint_qd[root_dof + 2])
            speed = _anchor_to_world(free_root_anchor[art], local)[axis % 3]
            if wp.abs(speed) < velocity_limit_activation_fraction * limit:
                continue

        lower_idx = base + 2 * axis
        upper_idx = lower_idx + 1

        lower_slot = reserve_world_rows(row_slot_mode, mf_slot_counter, world, 1, element_row_cursor, candidate)
        if row_slot_mode != ROW_SLOTS_COUNT and lower_slot < mf_max_constraints:
            rigid_velocity_limit_slot[lower_idx] = lower_slot
            rigid_velocity_limit_sign[lower_idx] = 1.0

        upper_slot = reserve_world_rows(row_slot_mode, mf_slot_counter, world, 1, element_row_cursor, candidate)
        if row_slot_mode != ROW_SLOTS_COUNT and upper_slot < mf_max_constraints:
            rigid_velocity_limit_slot[upper_idx] = upper_slot
            rigid_velocity_limit_sign[upper_idx] = -1.0


@wp.kernel
def populate_rigid_velocity_limit_rows(
    free_rigid_body_indices: wp.array[int],
    body_to_articulation: wp.array[int],
    art_to_world: wp.array[int],
    is_free_rigid: wp.array[int],
    rigid_body_max_linear_velocity: wp.array[float],
    rigid_body_max_angular_velocity: wp.array[float],
    rigid_velocity_limit_slot: wp.array[int],
    rigid_velocity_limit_sign: wp.array[float],
    # outputs
    mf_body_a: wp.array2d[int],
    mf_body_b: wp.array2d[int],
    mf_J_a: wp.array3d[float],
    mf_J_b: wp.array3d[float],
    mf_row_type: wp.array2d[int],
    mf_row_parent: wp.array2d[int],
    mf_row_mu: wp.array2d[float],
    mf_phi: wp.array2d[float],
):
    """Populate MF rows for rigid-body linear/angular velocity limits."""
    candidate = wp.tid()
    body = free_rigid_body_indices[candidate]
    art = body_to_articulation[body]
    if art < 0:
        return
    if is_free_rigid[art] == 0:
        return

    world = art_to_world[art]
    if world < 0:
        return

    lin_limit = rigid_body_max_linear_velocity[body]
    ang_limit = rigid_body_max_angular_velocity[body]
    base = 12 * candidate

    for axis in range(6):
        limit = lin_limit
        if axis >= 3:
            limit = ang_limit

        for side in range(2):
            row_idx = base + 2 * axis + side
            slot = rigid_velocity_limit_slot[row_idx]
            if slot < 0:
                continue

            sign = rigid_velocity_limit_sign[row_idx]
            for k in range(6):
                mf_J_a[world, slot, k] = 0.0
                mf_J_b[world, slot, k] = 0.0
            mf_J_a[world, slot, axis] = sign

            mf_body_a[world, slot] = body
            mf_body_b[world, slot] = -1
            mf_row_type[world, slot] = PGS_CONSTRAINT_TYPE_JOINT_VELOCITY_LIMIT
            mf_row_parent[world, slot] = -1
            mf_row_mu[world, slot] = 0.0
            # For velocity-limit rows mf_phi stores qdot_max; contact rows
            # use it as geometric gap. Row type disambiguates the meaning.
            mf_phi[world, slot] = limit


@wp.func
def spatial_matrix_block_inverse(M: wp.spatial_matrix):
    """Invert a 6x6 spatial matrix using 3x3 block inversion.

    Partition M = [A B; C D] into 3x3 blocks, then:
        S = D - C * A^-1 * B   (Schur complement)
        M^-1 = [A^-1 + A^-1*B*S^-1*C*A^-1,  -A^-1*B*S^-1]
               [-S^-1*C*A^-1,                 S^-1]
    """
    A = wp.mat33(
        M[0, 0],
        M[0, 1],
        M[0, 2],
        M[1, 0],
        M[1, 1],
        M[1, 2],
        M[2, 0],
        M[2, 1],
        M[2, 2],
    )
    B = wp.mat33(
        M[0, 3],
        M[0, 4],
        M[0, 5],
        M[1, 3],
        M[1, 4],
        M[1, 5],
        M[2, 3],
        M[2, 4],
        M[2, 5],
    )
    C = wp.mat33(
        M[3, 0],
        M[3, 1],
        M[3, 2],
        M[4, 0],
        M[4, 1],
        M[4, 2],
        M[5, 0],
        M[5, 1],
        M[5, 2],
    )
    D = wp.mat33(
        M[3, 3],
        M[3, 4],
        M[3, 5],
        M[4, 3],
        M[4, 4],
        M[4, 5],
        M[5, 3],
        M[5, 4],
        M[5, 5],
    )

    Ainv = wp.inverse(A)
    AinvB = Ainv * B
    S = D - C * AinvB
    Sinv = wp.inverse(S)
    SinvCAinv = Sinv * C * Ainv

    # Top-left: Ainv + AinvB * SinvCAinv
    TL = Ainv + AinvB * SinvCAinv
    # Top-right: -AinvB * Sinv
    TR = -AinvB * Sinv
    # Bottom-left: -SinvCAinv
    BL = -SinvCAinv
    # Bottom-right: Sinv
    BR = Sinv

    return wp.spatial_matrix(
        TL[0, 0],
        TL[0, 1],
        TL[0, 2],
        TR[0, 0],
        TR[0, 1],
        TR[0, 2],
        TL[1, 0],
        TL[1, 1],
        TL[1, 2],
        TR[1, 0],
        TR[1, 1],
        TR[1, 2],
        TL[2, 0],
        TL[2, 1],
        TL[2, 2],
        TR[2, 0],
        TR[2, 1],
        TR[2, 2],
        BL[0, 0],
        BL[0, 1],
        BL[0, 2],
        BR[0, 0],
        BR[0, 1],
        BR[0, 2],
        BL[1, 0],
        BL[1, 1],
        BL[1, 2],
        BR[1, 0],
        BR[1, 1],
        BR[1, 2],
        BL[2, 0],
        BL[2, 1],
        BL[2, 2],
        BR[2, 0],
        BR[2, 1],
        BR[2, 2],
    )


@wp.kernel
def compute_mf_body_Hinv(
    free_rigid_body_indices: wp.array[int],
    body_I_s: wp.array[wp.spatial_matrix],
    is_free_rigid: wp.array[int],
    body_to_articulation: wp.array[int],
    body_flags: wp.array[wp.int32],
    articulation_dof_start: wp.array[int],
    joint_armature: wp.array[float],
    # outputs
    mf_body_Hinv: wp.array[wp.spatial_matrix],
):
    """Compute H^-1 = inverse(body_I_s + diag(armature)) for free rigid bodies.

    For root free joints, H = body_I_s in articulation-local coordinates, plus the free
    joint's armature on the diagonal as in the articulated mass matrix. This remains a
    full 6x6 matrix for bodies with non-zero CoM offsets.
    """
    b = free_rigid_body_indices[wp.tid()]
    art = body_to_articulation[b]
    if art < 0:
        return
    if is_free_rigid[art] == 0:
        return
    if (body_flags[b] & BodyFlags.KINEMATIC) != 0:
        mf_body_Hinv[b] = wp.spatial_matrix(0.0)
        return

    H = body_I_s[b]
    dof_start = articulation_dof_start[art]
    for k in range(6):
        H[k, k] = H[k, k] + joint_armature[dof_start + k]
    mf_body_Hinv[b] = spatial_matrix_block_inverse(H)


@wp.kernel
def rotate_mf_rows_to_free_root_anchor(
    mf_constraint_count: wp.array[int],
    mf_max_constraints: int,
    body_to_articulation: wp.array[int],
    free_root_anchor: wp.array[wp.quat],
    mf_body_a: wp.array2d[int],
    mf_body_b: wp.array2d[int],
    # in-out
    mf_J_a: wp.array3d[float],
    mf_J_b: wp.array3d[float],
):
    """Express this step's world-frame matrix-free rows in each body's FREE-joint parent-anchor frame.

    A free rigid body's ``joint_qd`` is expressed in that frame. World-aligned anchors are skipped, so the
    row builders' arithmetic is unchanged for them.
    """
    tid = wp.tid()
    world = tid // mf_max_constraints
    row = tid - world * mf_max_constraints
    if row >= mf_constraint_count[world]:
        return
    body_a = mf_body_a[world, row]
    if body_a >= 0:
        _rotate_row_to_anchor(mf_J_a, world, row, free_root_anchor[body_to_articulation[body_a]])
    body_b = mf_body_b[world, row]
    if body_b >= 0:
        _rotate_row_to_anchor(mf_J_b, world, row, free_root_anchor[body_to_articulation[body_b]])


@wp.kernel
def rotate_mf_body_Hinv_to_free_root_anchor(
    free_rigid_body_indices: wp.array[int],
    body_I_s: wp.array[wp.spatial_matrix],
    body_to_articulation: wp.array[int],
    body_flags: wp.array[wp.int32],
    articulation_dof_start: wp.array[int],
    joint_armature: wp.array[float],
    free_root_anchor: wp.array[wp.quat],
    # in-out
    mf_body_Hinv: wp.array[wp.spatial_matrix],
):
    """Recompute H^-1 = inverse(S' body_I_s S + diag(armature)) for free rigid bodies with a rotated anchor.

    S = diag(R, R) for the anchor rotation R. World-aligned anchors and kinematic bodies keep
    :func:`compute_mf_body_Hinv`'s result.
    """
    b = free_rigid_body_indices[wp.tid()]
    art = body_to_articulation[b]
    if art < 0:
        return
    anchor = free_root_anchor[art]
    if _is_identity_rotation(anchor) or (body_flags[b] & BodyFlags.KINEMATIC) != 0:
        return
    H = _spatial_matrix_world_to_anchor(body_I_s[b], anchor)
    dof_start = articulation_dof_start[art]
    for k in range(6):
        H[k, k] = H[k, k] + joint_armature[dof_start + k]
    mf_body_Hinv[b] = spatial_matrix_block_inverse(H)


@wp.kernel
def compute_mf_effective_mass_and_rhs(
    mf_constraint_count: wp.array[int],
    mf_body_a: wp.array2d[int],
    mf_body_b: wp.array2d[int],
    mf_J_a: wp.array3d[float],
    mf_J_b: wp.array3d[float],
    mf_body_Hinv: wp.array[wp.spatial_matrix],
    mf_phi: wp.array2d[float],
    mf_row_type: wp.array2d[int],
    mf_target_velocity: wp.array2d[float],
    mf_row_rebound_velocity: wp.array2d[float],
    has_target_velocity: int,
    body_to_articulation: wp.array[int],
    articulation_dof_start: wp.array[int],
    incident_velocity: wp.array[float],
    mf_row_max_depenetration_velocity: wp.array2d[float],
    pgs_cfm: float,
    pgs_beta: float,
    contact_w: float,
    dt: float,
    contact_speculative_scale: float,
    mf_max_constraints: int,
    # outputs
    mf_eff_mass_inv: wp.array2d[float],
    mf_MiJt_a: wp.array3d[float],
    mf_MiJt_b: wp.array3d[float],
    mf_rhs: wp.array2d[float],
    mf_row_w: wp.array2d[float],
):
    """Compute the response ``H^-1 J^T``, inverse effective mass and bias of each free-body row.

    The step denominator is ``J_a H_a^-1 J_a^T + J_b H_b^-1 J_b^T + cfm`` with the full
    6x6 inverse spatial inertia of each free body. The right-hand side holds only the
    bias; the solve recomputes ``J v`` every iteration. Penetrating contacts get the
    Baumgarte term, bounded by the bodies' maximum depenetration velocity; separated
    contacts may close ``contact_speculative_scale`` times their gap during the step.
    An impacting contact whose rebound fires gets its restitution target instead.
    Patch friction rows get their anchor bias (``phi`` already holds the gain).

    ``mf_row_w`` receives the regularization weight (``contact_w`` for penetrating
    contacts without a rebound, 1 otherwise) when regularization is on.
    """
    tid = wp.tid()
    world = tid // mf_max_constraints
    i = tid % mf_max_constraints
    if i >= mf_constraint_count[world]:
        return

    ba = mf_body_a[world, i]
    bb = mf_body_b[world, i]
    Ja = wp.spatial_vector(
        mf_J_a[world, i, 0],
        mf_J_a[world, i, 1],
        mf_J_a[world, i, 2],
        mf_J_a[world, i, 3],
        mf_J_a[world, i, 4],
        mf_J_a[world, i, 5],
    )
    Jb = wp.spatial_vector(
        mf_J_b[world, i, 0],
        mf_J_b[world, i, 1],
        mf_J_b[world, i, 2],
        mf_J_b[world, i, 3],
        mf_J_b[world, i, 4],
        mf_J_b[world, i, 5],
    )

    d = pgs_cfm
    if ba >= 0:
        MiJt_a = mf_body_Hinv[ba] * Ja
        d += wp.dot(Ja, MiJt_a)
        for k in range(6):
            mf_MiJt_a[world, i, k] = MiJt_a[k]
    if bb >= 0:
        MiJt_b = mf_body_Hinv[bb] * Jb
        d += wp.dot(Jb, MiJt_b)
        for k in range(6):
            mf_MiJt_b[world, i, k] = MiJt_b[k]

    if d > 0.0:
        mf_eff_mass_inv[world, i] = 1.0 / d
    else:
        mf_eff_mass_inv[world, i] = 0.0

    bias = float(0.0)
    row_w = float(1.0)
    rtype = mf_row_type[world, i]
    if rtype == PGS_CONSTRAINT_TYPE_CONTACT:
        phi_val = mf_phi[world, i]
        if phi_val <= 0.0:
            # Speculative rows stay rigid so a closing contact reaches the surface
            # instead of leaking closing speed into penetration.
            row_w = contact_w
        if phi_val < 0.0:
            bias = pgs_beta * phi_val / dt
            bound = mf_row_max_depenetration_velocity[world, i]
            if wp.isfinite(bound):
                bias = wp.max(bias, -bound)
        else:
            bias = contact_speculative_scale * phi_val / dt
        rebound_velocity = mf_row_rebound_velocity[world, i]
        if rebound_velocity > 0.0:
            relative_incident = float(0.0)
            if ba >= 0:
                dof_start = articulation_dof_start[body_to_articulation[ba]]
                for k in range(6):
                    relative_incident += mf_J_a[world, i, k] * incident_velocity[dof_start + k]
            if bb >= 0:
                dof_start = articulation_dof_start[body_to_articulation[bb]]
                for k in range(6):
                    relative_incident += mf_J_b[world, i, k] * incident_velocity[dof_start + k]
            if has_target_velocity != 0:
                relative_incident -= mf_target_velocity[world, i]
            if contact_restitution_fires(phi_val, relative_incident, dt):
                bias = -rebound_velocity
                # An impact is impulsive, not a spring: keep the rebound exact.
                row_w = 1.0
    elif rtype == PGS_CONSTRAINT_TYPE_FRICTION:
        bias = mf_phi[world, i] / dt
    elif rtype == PGS_CONSTRAINT_TYPE_JOINT_VELOCITY_LIMIT:
        bias = mf_phi[world, i]

    if has_target_velocity != 0:
        bias -= mf_target_velocity[world, i]
    mf_rhs[world, i] = bias
    if contact_w < 1.0:
        mf_row_w[world, i] = row_w


@wp.kernel
def compute_mf_velocity_rhs(
    mf_constraint_count: wp.array[int],
    mf_dof_a: wp.array2d[int],
    mf_dof_b: wp.array2d[int],
    mf_J_a: wp.array3d[float],
    mf_J_b: wp.array3d[float],
    world_dof_indices: wp.array2d[int],
    mf_phi: wp.array2d[float],
    mf_row_type: wp.array2d[int],
    mf_target_velocity: wp.array2d[float],
    mf_row_rebound_velocity: wp.array2d[float],
    has_target_velocity: int,
    dt: float,
    position_velocity: wp.array[float],
    incident_velocity: wp.array[float],
    mf_max_constraints: int,
    # outputs
    mf_rhs: wp.array2d[float],
):
    """Build the free-body right-hand side of the velocity-only iterations.

    Mirrors :func:`compute_world_contact_velocity_bias`: no position bias, except that a
    positive-gap contact whose end gap after the position solve stays above the slop
    keeps ``phi / dt`` and an impacting contact keeps its rebound target. Velocity-limit
    rows keep their bound.
    """
    tid = wp.tid()
    world = tid // mf_max_constraints
    i = tid % mf_max_constraints
    if i >= mf_constraint_count[world]:
        return

    target_velocity = float(0.0)
    if has_target_velocity != 0:
        target_velocity = mf_target_velocity[world, i]
    bias = float(0.0)
    row_type = mf_row_type[world, i]
    if row_type == PGS_CONSTRAINT_TYPE_CONTACT:
        phi_val = mf_phi[world, i]
        dof_a = mf_dof_a[world, i]
        dof_b = mf_dof_b[world, i]
        rebound_velocity = mf_row_rebound_velocity[world, i]
        relative_incident = float(0.0)
        bounce = False
        if rebound_velocity > 0.0:
            relative_incident = (
                mf_contact_row_dot(mf_J_a, mf_J_b, dof_a, dof_b, world_dof_indices, incident_velocity, world, i)
                - target_velocity
            )
            bounce = contact_restitution_fires(phi_val, relative_incident, dt)
        if bounce:
            bias = -rebound_velocity
        elif phi_val > 0.0:
            jv_position = mf_contact_row_dot(
                mf_J_a, mf_J_b, dof_a, dof_b, world_dof_indices, position_velocity, world, i
            )
            end_gap = phi_val + dt * (jv_position - target_velocity)
            if end_gap > _CONTACT_END_GAP_SLOP:
                bias = phi_val / dt
    elif row_type == PGS_CONSTRAINT_TYPE_JOINT_VELOCITY_LIMIT:
        bias = mf_phi[world, i]

    mf_rhs[world, i] = bias - target_velocity


@wp.kernel
def finalize_mf_constraint_counts(
    mf_slot_counter: wp.array[int],
    mf_max_constraints: int,
    slots_per_contact: int,
    first_rejected_slot: wp.array[int],
    # outputs
    mf_constraint_count: wp.array[int],
):
    """Turn the monotone MF slot counter into the row count.

    Truncates at the first rejected reservation and at ``free_body_constraint_max``
    (see :func:`finalize_world_constraint_counts`). ``slots_per_contact`` is
    kept for call-site compatibility.  The MF buffer may contain a mix of 3-row
    normal+friction contacts and 1-row speculative normal contacts, so rounding
    to a fixed stride would drop valid rows.
    """
    world = wp.tid()
    count = wp.min(mf_slot_counter[world], first_rejected_slot[world])
    if count > mf_max_constraints:
        count = mf_max_constraints
    mf_constraint_count[world] = count


@wp.kernel
def compute_mf_world_dof_offsets(
    mf_constraint_count: wp.array[int],
    mf_body_a: wp.array2d[int],
    mf_body_b: wp.array2d[int],
    body_to_articulation: wp.array[int],
    articulation_world_dof_offset: wp.array[int],
    mf_max_constraints: int,
    # outputs
    mf_dof_a: wp.array2d[int],
    mf_dof_b: wp.array2d[int],
):
    """Compute world-relative DOF offsets for each MF contact body.

    For each MF constraint, stores the articulation's compact response
    offset. The two-phase GS kernel uses these offsets to index its shared
    velocity vector.
    """
    tid = wp.tid()
    world = tid // mf_max_constraints
    c = tid % mf_max_constraints
    if c >= mf_constraint_count[world]:
        return
    ba = mf_body_a[world, c]
    bb = mf_body_b[world, c]
    if ba >= 0:
        mf_dof_a[world, c] = articulation_world_dof_offset[body_to_articulation[ba]]
    else:
        mf_dof_a[world, c] = -1
    if bb >= 0:
        mf_dof_b[world, c] = articulation_world_dof_offset[body_to_articulation[bb]]
    else:
        mf_dof_b[world, c] = -1


@wp.kernel
def finalize_world_diag_cfm(
    world_constraint_count: wp.array[int],
    world_row_type: wp.array2d[int],
    pgs_cfm: float,
    # in/out
    world_diag: wp.array2d[float],
):
    """Add constraint force mixing to the diagonal of every dense row except drive rows.

    A drive row's diagonal is its unit response ``J H^-1 J^T``: the force-drive update
    and the fused velocity clamp divide by the exact response, and the drive is already
    regularized by its own stiffness and damping.
    """
    world = wp.tid()
    for i in range(world_constraint_count[world]):
        if world_row_type[world, i] != PGS_CONSTRAINT_TYPE_JOINT_TARGET:
            world_diag[world, i] += pgs_cfm


# =============================================================================
# Parallelized Non-Tiled Kernels for Heterogeneous Multi-Articulation
# =============================================================================
# These kernels parallelize across constraints (and constraint pairs) to achieve
# much better GPU utilization than the single-thread-per-articulation versions.


@wp.kernel
def hinv_jt_par_row(
    # Grouped Cholesky factor storage [n_arts, n_dofs, n_dofs]
    L_group: wp.array3d[float],
    # Size-grouped Jacobian [n_arts_of_size, max_constraints, n_dofs]
    J_group: wp.array3d[float],
    # Indirection arrays
    group_to_art: wp.array[int],
    art_to_world: wp.array[int],
    articulation_world_dof_offset: wp.array[int],
    world_constraint_count: wp.array[int],
    # Size parameters
    n_dofs: int,
    max_constraints: int,
    n_arts: int,
    write_world: int,
    # Output: Y = H^-1 * J^T [n_arts_of_size, max_constraints, n_dofs]
    Y_group: wp.array3d[float],
    J_world: wp.array3d[float],
    Y_world: wp.array3d[float],
):
    """
    Compute Y = H^-1 * J^T for one size group using forward/backward substitution.

    Uses L_group (3D array) grouped by DOF size.
    Efficient for small articulations where tile overhead dominates.

    Each thread handles one (articulation, constraint) pair.

    For each articulation in the group, solves:
        L * L^T * Y = J^T
    Using:
        1. Forward substitution: L * Z = J^T
        2. Backward substitution: L^T * Y = Z

    Thread dimension: n_arts_of_size * max_constraints
    """
    tid = wp.tid()

    # Decode thread index
    c = tid % max_constraints  # constraint index
    idx = tid // max_constraints  # group index (articulation within size group)

    # Bounds check for articulation
    if idx >= n_arts:
        return

    art = group_to_art[idx]
    world = art_to_world[art]
    n_constraints = world_constraint_count[world]

    # Early exit if this constraint is beyond the actual count
    if c >= n_constraints:
        return

    # ----------------------------------------------------------------
    # Forward substitution: L * z = j
    # L is lower triangular, so solve from top to bottom
    # ----------------------------------------------------------------
    for i in range(n_dofs):
        # z[i] = (j[i] - sum_{k<i} L[i,k] * z[k]) / L[i,i]
        val = J_group[idx, c, i]

        for k in range(i):
            # z[k] is stored in Y_group temporarily
            val -= L_group[idx, i, k] * Y_group[idx, c, k]

        L_ii = L_group[idx, i, i]
        if L_ii != 0.0:
            Y_group[idx, c, i] = val / L_ii
        else:
            Y_group[idx, c, i] = 0.0

    # ----------------------------------------------------------------
    # Backward substitution: L^T * y = z
    # L^T is upper triangular, so solve from bottom to top
    # z is currently stored in Y_group, we overwrite with y
    # ----------------------------------------------------------------
    for i_rev in range(n_dofs):
        i = n_dofs - 1 - i_rev

        # y[i] = (z[i] - sum_{k>i} L[k,i] * y[k]) / L[i,i]
        # Note: L^T[i,k] = L[k,i], so we read L[k,i] for k > i
        val = Y_group[idx, c, i]  # This is z[i] from forward pass

        for k in range(i + 1, n_dofs):
            val -= L_group[idx, k, i] * Y_group[idx, c, k]

        L_ii = L_group[idx, i, i]
        if L_ii != 0.0:
            Y_group[idx, c, i] = val / L_ii
        else:
            Y_group[idx, c, i] = 0.0

    if write_world != 0:
        dof_offset = articulation_world_dof_offset[art]
        for i in range(n_dofs):
            J_world[world, c, dof_offset + i] = J_group[idx, c, i]
            Y_world[world, c, dof_offset + i] = Y_group[idx, c, i]


# =============================================================================
# Tiled kernels for homogenous multi-articulation support
# =============================================================================


@wp.kernel(module=_MASS_DYNAMICS_KERNEL_MODULE, enable_backward=False)
def crba_fill_par_dof(
    articulation_start: wp.array[int],
    articulation_dof_start: wp.array[int],
    mass_update_mask: wp.array[int],
    joint_ancestor: wp.array[int],
    joint_child: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_dof_dim: wp.array2d[int],
    joint_S_s: wp.array[wp.spatial_vector],
    body_I_c: wp.array[wp.spatial_matrix],
    # Size-group parameters
    group_to_art: wp.array[int],
    n_dofs: int,  # = TILE_DOF for tiled path
    # outputs
    H_group: wp.array3d[float],  # [n_arts_of_size, n_dofs, n_dofs]
):
    """
    CRBA fill kernel that writes directly to size-grouped H storage.

    Thread dimension: n_arts_of_size * n_dofs (one thread per articulation-column pair)

    This version is for homogenous multi-articulation where all articulations have
    the same DOF count equal to TILE_DOF.
    """
    tid = wp.tid()

    group_idx = tid // n_dofs
    col_idx = tid % n_dofs

    art_idx = group_to_art[group_idx]

    if mass_update_mask[art_idx] == 0:
        return

    # All articulations in this group have exactly n_dofs DOFs
    if col_idx >= n_dofs:
        return

    global_dof_start = articulation_dof_start[art_idx]
    target_dof_global = global_dof_start + col_idx

    joint_start = articulation_start[art_idx]
    joint_end = articulation_start[art_idx + 1]

    # Find the joint that owns this DOF
    pivot_joint = int(-1)
    for j in range(joint_start, joint_end):
        q_start = joint_qd_start[j]
        q_end = joint_qd_start[j + 1]
        if target_dof_global >= q_start and target_dof_global < q_end:
            pivot_joint = j
            break

    if pivot_joint == -1:
        return

    # Compute Force F = I_c[pivot] * S[column]
    S_col = joint_S_s[target_dof_global]
    # body_I_c is BODY-indexed; joint index only coincides with the child body
    # index in loop-free models.
    I_comp = body_I_c[joint_child[pivot_joint]]
    F = I_comp * S_col

    # Walk up the tree and project F onto ancestors
    # H[row, col] = S[row] * F
    curr = pivot_joint

    while curr != -1:
        if curr < joint_start:
            break

        q_start = joint_qd_start[curr]
        q_dim = joint_dof_dim[curr]
        count = q_dim[0] + q_dim[1]

        dof_offset_local = q_start - global_dof_start

        for k in range(count):
            row_idx = dof_offset_local + k
            # Both column threads of a multi-DOF joint reach each same-joint pair with
            # differently rounded values; the row <= col thread alone stores it.
            if curr == pivot_joint and row_idx > col_idx:
                continue

            S_row = joint_S_s[q_start + k]
            val = wp.dot(S_row, F)

            # Write to grouped 3D array
            H_group[group_idx, row_idx, col_idx] = val
            H_group[group_idx, col_idx, row_idx] = val

        curr = joint_ancestor[curr]


@wp.kernel
def trisolve_loop(
    L_group: wp.array3d[float],  # [n_arts_of_size, n_dofs, n_dofs]
    group_to_art: wp.array[int],
    articulation_dof_start: wp.array[int],
    n_dofs: int,
    joint_tau: wp.array[float],  # [total_dofs]
    articulation_active: wp.array[int],
    joint_qdd: wp.array[float],  # [total_dofs]
):
    """
    Solve L * L^T * qdd = tau for grouped articulations using forward/backward substitution.

    Thread dimension: n_arts_of_size (one thread per articulation in this size group)
    """
    idx = wp.tid()
    art = group_to_art[idx]
    if articulation_active[art] == 0:
        return
    dof_start = articulation_dof_start[art]

    # Forward substitution: L * z = tau
    # z is stored temporarily in joint_qdd
    for i in range(n_dofs):
        val = joint_tau[dof_start + i]
        for k in range(i):
            L_ik = L_group[idx, i, k]
            val -= L_ik * joint_qdd[dof_start + k]

        L_ii = L_group[idx, i, i]
        if L_ii != 0.0:
            joint_qdd[dof_start + i] = val / L_ii
        else:
            joint_qdd[dof_start + i] = 0.0

    # Backward substitution: L^T * qdd = z
    for i_rev in range(n_dofs):
        i = n_dofs - 1 - i_rev

        val = joint_qdd[dof_start + i]
        for k in range(i + 1, n_dofs):
            L_ki = L_group[idx, k, i]
            val -= L_ki * joint_qdd[dof_start + k]

        L_ii = L_group[idx, i, i]
        if L_ii != 0.0:
            joint_qdd[dof_start + i] = val / L_ii
        else:
            joint_qdd[dof_start + i] = 0.0


@wp.kernel
def factor_diagonal_mass(
    H_group: wp.array3d[float],  # [n_arts, n_dofs, n_dofs]
    R_group: wp.array2d[float],  # [n_arts, n_dofs]
    group_to_art: wp.array[int],
    mass_update_mask: wp.array[int],
    n_dofs: int,
    # output
    L_group: wp.array3d[float],  # [n_arts, n_dofs, n_dofs]
):
    """Factor structurally diagonal mass matrices, one thread per DOF.

    Writes only the diagonal of ``L``; its off-diagonal entries stay zero, so the result
    equals :func:`cholesky_loop` on the same matrix.
    """
    element = wp.tid()
    group = element // n_dofs
    dof = element - group * n_dofs
    art = group_to_art[group]
    if mass_update_mask[art] != 0:
        L_group[group, dof, dof] = wp.sqrt(H_group[group, dof, dof] + R_group[group, dof])


@wp.kernel
def solve_diagonal_mass(
    L_group: wp.array3d[float],  # [n_arts, n_dofs, n_dofs]
    group_to_art: wp.array[int],
    articulation_dof_start: wp.array[int],
    n_dofs: int,
    joint_tau: wp.array[float],  # [total_dofs]
    articulation_active: wp.array[int],
    # output
    joint_qdd: wp.array[float],  # [total_dofs]
):
    """Solve ``L L^T qdd = tau`` for a diagonal factor, one thread per DOF.

    Divides by the factor twice, in the order of :func:`trisolve_loop`.
    """
    element = wp.tid()
    group = element // n_dofs
    if articulation_active[group_to_art[group]] == 0:
        return
    dof = element - group * n_dofs
    global_dof = articulation_dof_start[group_to_art[group]] + dof
    factor = L_group[group, dof, dof]
    value = float(0.0)
    if factor != 0.0:
        value = joint_tau[global_dof] / factor
        value = value / factor
    joint_qdd[global_dof] = value


@wp.kernel
def hinv_jt_diagonal(
    L_group: wp.array3d[float],  # [n_arts, n_dofs, n_dofs]
    J_group: wp.array3d[float],  # [n_arts, max_constraints, n_dofs]
    group_to_art: wp.array[int],
    art_to_world: wp.array[int],
    articulation_world_dof_offset: wp.array[int],
    world_constraint_count: wp.array[int],
    n_dofs: int,
    max_constraints: int,
    n_arts: int,
    write_world: int,
    # outputs
    Y_group: wp.array3d[float],
    J_world: wp.array3d[float],
    Y_world: wp.array3d[float],
):
    """Compute ``Y = H^-1 J^T`` for a diagonal factor, one thread per row.

    The same outputs and division order as :func:`hinv_jt_par_row`, without its
    triangular substitutions.
    """
    tid = wp.tid()
    c = tid % max_constraints
    idx = tid // max_constraints
    if idx >= n_arts:
        return
    art = group_to_art[idx]
    world = art_to_world[art]
    if c >= world_constraint_count[world]:
        return
    dof_offset = int(0)
    if write_world != 0:
        dof_offset = articulation_world_dof_offset[art]
    for i in range(n_dofs):
        jacobian = J_group[idx, c, i]
        factor = L_group[idx, i, i]
        response = float(0.0)
        if factor != 0.0:
            response = jacobian / factor
            response = response / factor
        Y_group[idx, c, i] = response
        if write_world != 0:
            J_world[world, c, dof_offset + i] = jacobian
            Y_world[world, c, dof_offset + i] = response


@wp.kernel
def gather_tau_to_groups(
    joint_tau: wp.array[float],  # [total_dofs]
    group_to_art: wp.array[int],
    articulation_dof_start: wp.array[int],
    n_dofs: int,
    articulation_active: wp.array[int],
    tau_group: wp.array3d[float],  # [n_arts, n_dofs, 1]
):
    """Gather joint_tau from 1D array into grouped 3D buffer for tiled solve.

    Thread dimension: n_arts_of_size (one thread per articulation in this size group)
    """
    idx = wp.tid()
    art = group_to_art[idx]
    if articulation_active[art] == 0:
        return
    dof_start = articulation_dof_start[art]
    for i in range(n_dofs):
        tau_group[idx, i, 0] = joint_tau[dof_start + i]


@wp.kernel
def scatter_qdd_from_groups(
    qdd_group: wp.array3d[float],  # [n_arts, n_dofs, 1]
    group_to_art: wp.array[int],
    articulation_dof_start: wp.array[int],
    n_dofs: int,
    articulation_active: wp.array[int],
    joint_qdd: wp.array[float],  # [total_dofs]
):
    """Scatter qdd from grouped 3D buffer back to 1D array after tiled solve.

    Thread dimension: n_arts_of_size (one thread per articulation in this size group)
    """
    idx = wp.tid()
    art = group_to_art[idx]
    if articulation_active[art] == 0:
        return
    dof_start = articulation_dof_start[art]
    for i in range(n_dofs):
        joint_qdd[dof_start + i] = qdd_group[idx, i, 0]


@wp.kernel
def build_joint_limit_rows(
    articulation_dof_start: wp.array[int],
    art_to_world: wp.array[int],
    group_to_art: wp.array[int],
    limit_q_index: wp.array[int],
    joint_limit_lower: wp.array[float],
    joint_limit_upper: wp.array[float],
    joint_q: wp.array[float],
    activation_gap: float,
    max_constraints: int,
    n_dofs: int,
    # outputs
    world_slot_counter: wp.array[int],
    J_group: wp.array3d[float],
    world_row_type: wp.array2d[int],
    world_row_parent: wp.array2d[int],
    world_row_mu: wp.array2d[float],
    world_phi: wp.array2d[float],
    world_target_velocity: wp.array2d[float],
    row_slot_mode: int,
    element_row_cursor: wp.array[int],
):
    """Allocate and fill the active joint-limit rows of one articulation per thread.

    Visits the lower and then the upper bound of each limited DOF in DOF order, the
    candidate order of the one-warp-per-articulation CUDA builder.
    """
    group_idx = wp.tid()
    art = group_to_art[group_idx]
    world = art_to_world[art]
    dof_start = articulation_dof_start[art]
    for local_dof in range(n_dofs):
        dof = dof_start + local_dof
        q_index = limit_q_index[dof]
        if q_index < 0:
            continue
        q = joint_q[q_index]
        for side in range(2):
            bound = joint_limit_lower[dof]
            phi = q - bound
            active = wp.isfinite(bound) and q <= bound + activation_gap
            sign = 1.0
            if side == 1:
                bound = joint_limit_upper[dof]
                phi = bound - q
                active = wp.isfinite(bound) and q >= bound - activation_gap
                sign = -1.0
            if not active:
                continue
            slot = reserve_world_rows(row_slot_mode, world_slot_counter, world, 1, element_row_cursor, art)
            if row_slot_mode == ROW_SLOTS_COUNT or slot >= max_constraints:
                continue
            J_group[group_idx, slot, local_dof] = sign
            world_row_type[world, slot] = PGS_CONSTRAINT_TYPE_JOINT_LIMIT
            world_row_parent[world, slot] = -1
            world_row_mu[world, slot] = 0.0
            world_phi[world, slot] = phi
            world_target_velocity[world, slot] = 0.0


@wp.kernel
def build_distance_limit_rows(
    articulation_dof_start: wp.array[int],
    art_to_world: wp.array[int],
    group_to_art: wp.array[int],
    articulation_active: wp.array[int],
    distance_start: wp.array[int],
    distance_joint: wp.array[int],
    kinematic_joint_mask: wp.array[int],
    joint_child: wp.array[int],
    joint_X_c: wp.array[wp.transform],
    joint_q_start: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_limit_lower: wp.array[float],
    joint_limit_upper: wp.array[float],
    body_com: wp.array[wp.vec3],
    joint_q: wp.array[float],
    activation_gap: float,
    joint_qd: wp.array[float],
    dt: float,
    max_constraints: int,
    # outputs
    world_slot_counter: wp.array[int],
    J_group: wp.array3d[float],
    world_row_type: wp.array2d[int],
    world_row_parent: wp.array2d[int],
    world_row_mu: wp.array2d[float],
    world_phi: wp.array2d[float],
    world_target_velocity: wp.array2d[float],
    row_slot_mode: int,
    element_row_cursor: wp.array[int],
):
    """Allocate and fill the anchor-distance limit rows of the root DISTANCE joint of one articulation per thread.

    A lower bound is active when positive and an upper bound when non-negative, both finite, as in
    :class:`~newton.solvers.SolverXPBD`; a zero minimum distance is no bound. The distance is
    ``|p|``, the child anchor's position in the parent anchor frame (the joint's linear coordinates). With the
    joint velocity ``(v, w)`` of the child COM in that frame, the anchor moves at ``u = v + w x r`` for
    ``r = p - p_com``, and a row along a unit ``n`` has the rate ``n . v + (r x n) . w``, so each row spans only the
    joint's own six DOFs. Both bounds act along the predicted end-of-step separation ``p + dt u``, which keeps the
    anchor on the bounds when it moves across ``p`` or through the parent anchor, as long as the anchor's
    translational response is isotropic, as for a lone body whose COM is at the anchor; the lower row's
    target velocity carries the part of its gap along that direction beyond the distance gap. When the step crosses
    the parent anchor, the lower bound acts along ``p / |p|`` instead, or along ``u`` at coincident anchors, so that
    it stops the anchor on the near side; with an upper bound active in the same step, the two rows then act along
    different directions. With an offset COM or descendant bodies, the impulse also changes the anchor's transverse
    velocity. A zero maximum distance bounds each axis of ``p`` at zero with two opposing rows, which are always active,
    and the minimum is ignored. What the rows leave past a bound (an offset COM, descendant bodies, that crossing step,
    or a velocity change from contacts in the same step) :func:`project_distance_limits` moves back onto it after
    integration. A kinematic root follows its prescribed motion and gets no rows.
    """
    group_idx = wp.tid()
    art = group_to_art[group_idx]
    if articulation_active[art] == 0:
        return
    world = art_to_world[art]
    dof_start = articulation_dof_start[art]
    for k in range(distance_start[art], distance_start[art + 1]):
        joint = distance_joint[k]
        if kinematic_joint_mask[joint] != 0:
            continue
        dof = joint_qd_start[joint]
        lower = joint_limit_lower[dof]
        upper = joint_limit_upper[dof]
        has_lower = lower > 0.0 and wp.isfinite(lower)
        has_upper = upper >= 0.0 and wp.isfinite(upper)
        if not has_lower and not has_upper:
            continue
        q = joint_q_start[joint]
        p = wp.vec3(joint_q[q], joint_q[q + 1], joint_q[q + 2])
        X_j = wp.transform(p, wp.quat(joint_q[q + 3], joint_q[q + 4], joint_q[q + 5], joint_q[q + 6]))
        com = wp.transform_point(X_j * wp.transform_inverse(joint_X_c[joint]), body_com[joint_child[joint]])
        local = dof - dof_start
        if has_upper and upper == 0.0:
            # The distance has no direction at coincident anchors, so bound each axis of p instead.
            for row in range(6):
                axis = row // 2
                sign = 1.0 - 2.0 * float(row % 2)
                e = wp.vec3(0.0, 0.0, 0.0)
                e[axis] = sign
                slot = reserve_world_rows(row_slot_mode, world_slot_counter, world, 1, element_row_cursor, art)
                if row_slot_mode == ROW_SLOTS_COUNT or slot >= max_constraints:
                    continue
                e_w = wp.cross(p - com, e)
                for i in range(3):
                    J_group[group_idx, slot, local + i] = e[i]
                    J_group[group_idx, slot, local + 3 + i] = e_w[i]
                world_row_type[world, slot] = PGS_CONSTRAINT_TYPE_JOINT_LIMIT
                world_row_parent[world, slot] = -1
                world_row_mu[world, slot] = 0.0
                world_phi[world, slot] = sign * p[axis]
                world_target_velocity[world, slot] = 0.0
            continue
        distance = wp.length(p)
        r = p - com
        v = wp.vec3(joint_qd[dof], joint_qd[dof + 1], joint_qd[dof + 2])
        w = wp.vec3(joint_qd[dof + 3], joint_qd[dof + 4], joint_qd[dof + 5])
        u = v + wp.cross(w, r)
        n = wp.vec3(1.0, 0.0, 0.0)
        if distance > 1.0e-9:
            n = p / distance
        elif wp.length(u) > 1.0e-9:
            # Coincident anchors separate along the anchor's predicted velocity, so bound that direction.
            n = wp.normalize(u)
        n_lower = n
        target_lower = 0.0
        n_upper = n
        phi_upper = upper - distance
        p_end = p + dt * u
        end_distance = wp.length(p_end)
        if end_distance > 1.0e-9:
            n_upper = p_end / end_distance
            phi_upper = upper - wp.dot(n_upper, p)
            # The lower bound shares the direction unless the step crosses the parent anchor, so it stops the anchor
            # on the near side.
            if wp.dot(p_end, p) > 0.0:
                n_lower = n_upper
                # phi stays the distance gap, so only a real violation is stabilized; the target adds the rest.
                target_lower = (distance - wp.dot(n_upper, p)) / dt
        for side in range(2):
            phi = distance - lower
            target = target_lower
            active = has_lower and distance <= lower + activation_gap
            d = n_lower
            if side == 1:
                phi = phi_upper
                target = 0.0
                active = has_upper and distance >= upper - activation_gap
                d = -n_upper
            if not active:
                continue
            slot = reserve_world_rows(row_slot_mode, world_slot_counter, world, 1, element_row_cursor, art)
            if row_slot_mode == ROW_SLOTS_COUNT or slot >= max_constraints:
                continue
            d_w = wp.cross(r, d)
            for i in range(3):
                J_group[group_idx, slot, local + i] = d[i]
                J_group[group_idx, slot, local + 3 + i] = d_w[i]
            world_row_type[world, slot] = PGS_CONSTRAINT_TYPE_JOINT_LIMIT
            world_row_parent[world, slot] = -1
            world_row_mu[world, slot] = 0.0
            world_phi[world, slot] = phi
            world_target_velocity[world, slot] = target


@wp.kernel
def project_distance_limits(
    distance_joint: wp.array[int],
    distance_closure_start: wp.array[int],
    distance_closure_joint: wp.array[int],
    joint_enabled: wp.array[bool],
    joint_articulation: wp.array[int],
    articulation_active: wp.array[int],
    kinematic_joint_mask: wp.array[int],
    joint_q_start: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_limit_lower: wp.array[float],
    joint_limit_upper: wp.array[float],
    joint_q_prev: wp.array[float],
    # in/out
    joint_q: wp.array[float],
):
    """Translate the articulation of a root DISTANCE joint so that its integrated anchor is back on a bound it passed.

    Orientation, joint velocities and descendant coordinates are unchanged, and so is the kinetic energy. The rate out
    of the bound is left to the next step's rows, which need not remove it, so the move can recur every step.
    """
    tid = wp.tid()
    joint = distance_joint[tid]
    if articulation_active[joint_articulation[joint]] == 0 or kinematic_joint_mask[joint] != 0:
        return
    for k in range(distance_closure_start[tid], distance_closure_start[tid + 1]):
        # The move would open an enabled closure to the world or a kinematic body.
        if joint_enabled[distance_closure_joint[k]]:
            return
    dof = joint_qd_start[joint]
    lower = joint_limit_lower[dof]
    upper = joint_limit_upper[dof]
    q = joint_q_start[joint]
    p = wp.vec3(joint_q[q], joint_q[q + 1], joint_q[q + 2])
    distance = wp.length(p)
    target = distance
    has_upper = upper >= 0.0 and wp.isfinite(upper)
    if has_upper and distance > upper:
        target = upper
    elif lower > 0.0 and wp.isfinite(lower) and distance < lower and not (has_upper and upper == 0.0):
        # A zero maximum distance overrides the minimum, as for the rows.
        target = lower
    if target == distance:
        return
    n = wp.vec3(1.0, 0.0, 0.0)
    p_prev = wp.vec3(joint_q_prev[q], joint_q_prev[q + 1], joint_q_prev[q + 2])
    if distance > 1.0e-9:
        n = p / distance
    elif wp.length(p_prev) > 1.0e-9:
        n = wp.normalize(p_prev)
    p = n * target
    for i in range(3):
        joint_q[q + i] = p[i]


@wp.kernel
def scale_shape_friction(
    shape_material_mu: wp.array[float],
    scale: float,
    shape_world: wp.array[wp.int32],
    world_count: int,
    # outputs
    shape_mu: wp.array[float],
    shape_mu_invalid: wp.array[wp.int32],
    shape_mu_invalid_world: wp.array[wp.bool],
    shape_friction_rejected: wp.array[wp.bool],
):
    """Write ``scale * shape_material_mu``, flagging shapes whose scaled coefficient is not finite and zeroing them.

    ``shape_mu_invalid_world`` and ``shape_friction_rejected`` (``world_count + 1`` entries) mark the worlds
    a flagged shape collides in.
    """
    shape = wp.tid()
    mu = shape_material_mu[shape] * scale
    if not wp.isfinite(mu):
        wp.atomic_min(shape_mu_invalid, 0, shape)
        mu = 0.0
        world = shape_world[shape]
        if world >= 0:
            shape_mu_invalid_world[world] = True
            shape_friction_rejected[world] = True
        else:
            # A global shape collides with every world.
            for entry in range(world_count + 1):
                shape_mu_invalid_world[entry] = True
                shape_friction_rejected[entry] = True
    shape_mu[shape] = mu


# ---------------------------------------------------------------------------
# Propagation contact response
#
# Contacts touching an articulated (non-free) body are solved as fixed-size
# body-space rows ``J = [d, r x d]`` at the body's center of mass. The row solve
# accumulates each impulse on the touched bodies, and the articulated-body
# factorization of the tree (Featherstone's articulated-body algorithm) carries
# the accumulated impulses to the joint velocities once per iteration. Body
# twists and wrenches are world-aligned and referenced at each body's center of
# mass, whose position relative to the articulation origin is
# ``propagation_body_com_rel``.
# ---------------------------------------------------------------------------


@wp.func
def translate_twist_between_parallel_frames(twist: wp.spatial_vector, dest_minus_source: wp.vec3):
    """Translate a world-aligned twist from one origin to another."""
    lin = wp.spatial_top(twist)
    ang = wp.spatial_bottom(twist)
    return wp.spatial_vector(lin + wp.cross(ang, dest_minus_source), ang)


@wp.func
def translate_wrench_between_parallel_frames(wrench: wp.spatial_vector, source_minus_dest: wp.vec3):
    """Translate a world-aligned wrench from one origin to another."""
    force = wp.spatial_top(wrench)
    torque = wp.spatial_bottom(wrench)
    return wp.spatial_vector(force, torque + wp.cross(source_minus_dest, force))


@wp.func
def _spatial_row(values: wp.array2d[float], row: int):
    """Load one row of a ``[n, 6]`` array as a spatial vector."""
    return wp.spatial_vector(
        values[row, 0], values[row, 1], values[row, 2], values[row, 3], values[row, 4], values[row, 5]
    )


@wp.func
def _com_edge(propagation_body_com_rel: wp.array2d[float], child: int, parent: int):
    """Return the vector from the parent's to the child's center of mass."""
    return wp.vec3(
        propagation_body_com_rel[child, 0] - propagation_body_com_rel[parent, 0],
        propagation_body_com_rel[child, 1] - propagation_body_com_rel[parent, 1],
        propagation_body_com_rel[child, 2] - propagation_body_com_rel[parent, 2],
    )


@wp.func
def _unit_spatial_vector(k: int):
    """Return the ``k``-th spatial basis vector."""
    e = wp.spatial_vector()
    e[k] = 1.0
    return e


@wp.kernel
def build_propagation_contact_rows(
    contact_count: wp.array[int],
    total_num_threads: int,
    contact_point0: wp.array[wp.vec3],
    contact_point1: wp.array[wp.vec3],
    contact_normal: wp.array[wp.vec3],
    contact_shape0: wp.array[int],
    contact_shape1: wp.array[int],
    contact_thickness0: wp.array[float],
    contact_thickness1: wp.array[float],
    contact_world: wp.array[int],
    contact_slot: wp.array[int],
    contact_path: wp.array[int],
    contact_art_a: wp.array[int],
    contact_art_b: wp.array[int],
    articulation_response_dof_count: wp.array[int],
    shape_body: wp.array[int],
    body_q: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    body_v_s: wp.array[wp.spatial_vector],
    contact_surface_velocity: wp.array[wp.vec3],
    prescribed_articulation: wp.array[int],
    articulation_origin: wp.array[wp.vec3],
    shape_material_mu: wp.array[float],
    shape_material_friction_mode: wp.array[wp.int32],
    shape_material_restitution: wp.array[float],
    contact_slots_needed: wp.array[int],
    contact_shared_anchor: int,
    contact_friction_shared_anchor: int,
    friction_patches: FrictionPatches,
    friction_anchor_beta: float,
    restitution_velocity_threshold: float,
    recovery_phi: wp.array[float],
    rigid_body_max_depenetration_velocity: wp.array[float],
    # outputs
    propagation_body_a: wp.array2d[int],
    propagation_body_b: wp.array2d[int],
    propagation_J_a: wp.array3d[float],
    propagation_J_b: wp.array3d[float],
    propagation_row_type: wp.array2d[int],
    propagation_row_parent: wp.array2d[int],
    propagation_row_mu: wp.array2d[float],
    propagation_phi: wp.array2d[float],
    propagation_target_velocity: wp.array2d[float],
    propagation_row_rebound_velocity: wp.array2d[float],
    propagation_row_max_depenetration_velocity: wp.array2d[float],
):
    """Build the body-space normal row and, when allocated, the two friction rows of every propagation contact.

    Each side's row is ``J = [d, r x d]`` with ``r`` the contact point relative to the
    body's center of mass. A side without response DOFs (ground, a zero-DOF articulation
    or a prescribed kinematic body) gets body ``-1``; its prescribed motion enters
    through the row target velocity. With friction patches the friction rows act at the
    patch anchor points and their ``phi`` holds ``friction_anchor_beta`` times the anchor's
    tangential displacement. A reserved contact torsion spare becomes an inert torsion row
    without bodies, which contact torsion preparation may then take for its group.
    """
    total_contacts = wp.min(contact_count[0], contact_point0.shape[0])
    for c in range(wp.tid(), total_contacts, total_num_threads):
        if contact_path[c] != 2:
            continue
        slot = contact_slot[c]
        if slot < 0:
            continue

        world = contact_world[c]
        art_a = contact_art_a[c]
        art_b = contact_art_b[c]
        shape_a = contact_shape0[c]
        shape_b = contact_shape1[c]
        # The contact normal is stored A-to-B; rows use B-to-A.
        normal = -contact_normal[c]
        body_a = -1
        body_b = -1
        if shape_a >= 0:
            body_a = shape_body[shape_a]
        if shape_b >= 0:
            body_b = shape_body[shape_b]
        response_body_a = -1
        response_body_b = -1
        if body_a >= 0 and art_a >= 0 and articulation_response_dof_count[art_a] > 0:
            response_body_a = body_a
        if body_b >= 0 and art_b >= 0 and articulation_response_dof_count[art_b] > 0:
            response_body_b = body_b

        point_a_world, point_b_world = _contact_points_world(
            c, body_a, body_b, normal, contact_point0, contact_point1, contact_thickness0, contact_thickness1, body_q
        )
        phi = wp.dot(normal, point_a_world - point_b_world)
        restitution = mixed_contact_restitution(shape_a, shape_b, shape_material_restitution)
        if recovery_phi and recovery_phi[c] <= 0.0:
            phi = recovery_phi[c]
            restitution = 0.0
        mu = _contact_mu(shape_a, shape_b, shape_material_mu, shape_material_friction_mode)
        tangent0, tangent1 = contact_tangent_basis(normal)
        com_a = wp.vec3(0.0)
        com_b = wp.vec3(0.0)
        if response_body_a >= 0:
            com_a = wp.transform_point(body_q[response_body_a], body_com[response_body_a])
        if response_body_b >= 0:
            com_b = wp.transform_point(body_q[response_body_b], body_com[response_body_b])

        point_a_normal, point_b_normal = contact_row_points(
            c, 0, point_a_world, point_b_world, contact_shared_anchor, contact_friction_shared_anchor, friction_patches
        )
        rebound_velocity = contact_rebound_velocity(
            restitution,
            body_a,
            art_a,
            body_b,
            art_b,
            point_a_normal,
            point_b_normal,
            normal,
            articulation_origin,
            body_v_s,
            restitution_velocity_threshold,
        )
        base_rows = contact_base_rows(contact_slots_needed[c])
        if contact_slots_needed[c] > base_rows:
            # The step cleared its Jacobians.
            spare = slot + base_rows
            propagation_body_a[world, spare] = -1
            propagation_body_b[world, spare] = -1
            propagation_row_type[world, spare] = PGS_CONSTRAINT_TYPE_TORSION
            propagation_row_parent[world, spare] = -1
            propagation_row_mu[world, spare] = 0.0
            propagation_phi[world, spare] = 0.0
            propagation_target_velocity[world, spare] = 0.0
            propagation_row_rebound_velocity[world, spare] = 0.0
        for row_offset in range(base_rows):
            row = slot + row_offset
            d = normal
            if row_offset == 1:
                d = tangent0
            elif row_offset == 2:
                d = tangent1
            row_point_a, row_point_b = contact_row_points(
                c,
                row_offset,
                point_a_world,
                point_b_world,
                contact_shared_anchor,
                contact_friction_shared_anchor,
                friction_patches,
            )
            if response_body_a >= 0:
                ang_a = wp.cross(row_point_a - com_a, d)
                for k in range(3):
                    propagation_J_a[world, row, k] = d[k]
                    propagation_J_a[world, row, 3 + k] = ang_a[k]
            if response_body_b >= 0:
                ang_b = wp.cross(row_point_b - com_b, d)
                for k in range(3):
                    propagation_J_b[world, row, k] = -d[k]
                    propagation_J_b[world, row, 3 + k] = -ang_b[k]
            propagation_body_a[world, row] = response_body_a
            propagation_body_b[world, row] = response_body_b
            propagation_row_mu[world, row] = mu
            if row_offset == 0:
                propagation_row_type[world, row] = PGS_CONSTRAINT_TYPE_CONTACT
                propagation_row_parent[world, row] = -1
                propagation_phi[world, row] = phi
                propagation_row_rebound_velocity[world, row] = rebound_velocity
                propagation_row_max_depenetration_velocity[world, row] = contact_max_depenetration_velocity(
                    body_a, body_b, rigid_body_max_depenetration_velocity
                )
            else:
                propagation_row_type[world, row] = PGS_CONSTRAINT_TYPE_FRICTION
                propagation_row_parent[world, row] = slot
                propagation_phi[world, row] = friction_anchor_beta * friction_patches.phi[c][row_offset - 1]
                propagation_row_rebound_velocity[world, row] = 0.0
            target = prescribed_relative_contact_target(
                body_a,
                art_a,
                body_b,
                art_b,
                row_point_a,
                row_point_b,
                d,
                prescribed_articulation,
                articulation_origin,
                body_v_s,
            )
            if row_offset > 0:
                target += surface_contact_target(contact_surface_velocity, c, d)
            propagation_target_velocity[world, row] = target


@wp.kernel
def rotate_propagation_rows_to_free_root_anchor(
    propagation_constraint_count: wp.array[int],
    propagation_max_constraints: int,
    body_to_articulation: wp.array[int],
    free_root_anchor: wp.array[wp.quat],
    propagation_body_a: wp.array2d[int],
    propagation_body_b: wp.array2d[int],
    # in-out
    propagation_J_a: wp.array3d[float],
    propagation_J_b: wp.array3d[float],
):
    """Express free rigid bodies' propagation rows in their FREE-joint parent-anchor frame.

    Their propagation velocity and response are plain copies of the generalized ones, so only the rows rotate.
    Articulated links and world-aligned anchors are skipped.
    """
    tid = wp.tid()
    world = tid // propagation_max_constraints
    row = tid - world * propagation_max_constraints
    if row >= wp.min(propagation_constraint_count[world], propagation_max_constraints):
        return
    body_a = propagation_body_a[world, row]
    if body_a >= 0 and body_to_articulation[body_a] >= 0:
        _rotate_row_to_anchor(propagation_J_a, world, row, free_root_anchor[body_to_articulation[body_a]])
    body_b = propagation_body_b[world, row]
    if body_b >= 0 and body_to_articulation[body_b] >= 0:
        _rotate_row_to_anchor(propagation_J_b, world, row, free_root_anchor[body_to_articulation[body_b]])


@wp.kernel
def copy_free_rigid_propagation_body_response(
    free_rigid_body_indices: wp.array[int],
    mf_body_Hinv: wp.array[wp.spatial_matrix],
    # outputs
    propagation_body_response: wp.array3d[float],
    propagation_body_response_split: wp.array3d[float],
):
    """Seed the 6x6 propagation response of free bodies with their inverse inertia.

    Articulated links get their response from the tree factorization; a free body's
    response is the same inverse spatial inertia its free-body rows use. A free body
    shares no joint, so its split response is the same matrix.
    """
    body = free_rigid_body_indices[wp.tid()]
    Hinv = mf_body_Hinv[body]
    for r in range(6):
        for c in range(6):
            propagation_body_response[body, r, c] = Hinv[r, c]
            propagation_body_response_split[body, r, c] = Hinv[r, c]


@wp.func
def propagation_contact_row_dot(
    J_a: wp.array3d[float],
    J_b: wp.array3d[float],
    body_qd: wp.array2d[float],
    world: int,
    row: int,
    body_a: int,
    body_b: int,
):
    """Return ``J v`` of one propagation row from the body twists."""
    value = float(0.0)
    for k in range(6):
        if body_a >= 0:
            value += J_a[world, row, k] * body_qd[body_a, k]
        if body_b >= 0:
            value += J_b[world, row, k] * body_qd[body_b, k]
    return value


@wp.kernel
def count_propagation_joint_split(
    propagation_constraint_count: wp.array[int],
    propagation_body_a: wp.array2d[int],
    propagation_body_b: wp.array2d[int],
    propagation_max_constraints: int,
    body_to_joint: wp.array[int],
    joint_parent: wp.array[int],
    max_depth: int,
    # outputs
    propagation_body_split_seen: wp.array[int],
    propagation_joint_split: wp.array[int],
):
    """Count, per joint, the distinct row-bearing bodies whose root path contains it."""
    tid = wp.tid()
    world = tid // propagation_max_constraints
    i = tid - world * propagation_max_constraints
    if i >= wp.min(propagation_constraint_count[world], propagation_max_constraints):
        return
    for side in range(2):
        body = propagation_body_a[world, i]
        if side == 1:
            body = propagation_body_b[world, i]
        if body < 0 or wp.atomic_add(propagation_body_split_seen, body, 1) != 0:
            continue
        joint = body_to_joint[body]
        for _depth in range(max_depth):
            if joint < 0:
                break
            wp.atomic_add(propagation_joint_split, joint, 1)
            parent = joint_parent[joint]
            joint = -1
            if parent >= 0:
                joint = body_to_joint[parent]


@wp.kernel
def compute_propagation_effective_mass_and_rhs(
    propagation_constraint_count: wp.array[int],
    propagation_body_a: wp.array2d[int],
    propagation_body_b: wp.array2d[int],
    propagation_J_a: wp.array3d[float],
    propagation_J_b: wp.array3d[float],
    propagation_body_response: wp.array3d[float],
    propagation_body_response_split: wp.array3d[float],
    propagation_phi: wp.array2d[float],
    propagation_row_type: wp.array2d[int],
    propagation_target_velocity: wp.array2d[float],
    propagation_row_rebound_velocity: wp.array2d[float],
    propagation_body_qd: wp.array2d[float],
    propagation_row_max_depenetration_velocity: wp.array2d[float],
    pgs_cfm: float,
    pgs_beta: float,
    contact_w: float,
    dt: float,
    contact_speculative_scale: float,
    propagation_max_constraints: int,
    # outputs
    propagation_eff_mass_inv: wp.array2d[float],
    propagation_MiJt_a: wp.array3d[float],
    propagation_MiJt_b: wp.array3d[float],
    propagation_rhs: wp.array2d[float],
    propagation_restitution_bias: wp.array2d[float],
    propagation_row_w: wp.array2d[float],
):
    """Compute the response ``M^-1 J^T``, inverse effective mass and bias of each propagation row.

    ``M^-1`` is each touched body's own 6x6 response, so a row between two links of one
    articulation misses their cross term here; see
    :func:`refine_same_articulation_propagation_rows`. ``M^-1 J^T`` and the step use the split
    response (mass splitting), the regularization fixed point the exact one. The bias follows the free-body
    rows: penetrating contacts get the Baumgarte term, bounded by the bodies' maximum
    depenetration velocity, and separated contacts may close ``contact_speculative_scale``
    times their gap during the step. An impacting contact whose rebound fires, judged from
    the twists in ``propagation_body_qd`` (the unconstrained velocity), gets its rebound
    target, which ``propagation_restitution_bias`` keeps for the velocity-only iterations.
    Patch friction rows get their anchor bias. ``propagation_row_w`` receives the
    regularization weight when regularization is on.
    """
    tid = wp.tid()
    world = tid // propagation_max_constraints
    i = tid - world * propagation_max_constraints
    if i >= propagation_constraint_count[world]:
        return

    ba = propagation_body_a[world, i]
    bb = propagation_body_b[world, i]
    d = pgs_cfm
    d_unsplit = pgs_cfm
    # Mass splitting: a sweep sees only each body's own response, so the step uses the split
    # response, which scales each joint's share of the mobility by the row-bearing bodies sharing it.
    if ba >= 0:
        for r in range(6):
            exact = float(0.0)
            value = float(0.0)
            for c in range(6):
                exact += propagation_body_response[ba, r, c] * propagation_J_a[world, i, c]
                value += propagation_body_response_split[ba, r, c] * propagation_J_a[world, i, c]
            d_unsplit += propagation_J_a[world, i, r] * exact
            propagation_MiJt_a[world, i, r] = value
            d += propagation_J_a[world, i, r] * value
    if bb >= 0:
        for r in range(6):
            exact = float(0.0)
            value = float(0.0)
            for c in range(6):
                exact += propagation_body_response[bb, r, c] * propagation_J_b[world, i, c]
                value += propagation_body_response_split[bb, r, c] * propagation_J_b[world, i, c]
            d_unsplit += propagation_J_b[world, i, r] * exact
            propagation_MiJt_b[world, i, r] = value
            d += propagation_J_b[world, i, r] * value
    if d > 0.0:
        propagation_eff_mass_inv[world, i] = 1.0 / d
    else:
        propagation_eff_mass_inv[world, i] = 0.0

    bias = float(0.0)
    restitution_bias = float(0.0)
    row_w = float(1.0)
    row_type = propagation_row_type[world, i]
    target_velocity = propagation_target_velocity[world, i]
    if row_type == PGS_CONSTRAINT_TYPE_CONTACT:
        phi = propagation_phi[world, i]
        if phi <= 0.0:
            # Speculative rows stay rigid so a closing contact reaches the surface.
            row_w = contact_w
        if phi < 0.0:
            bias = pgs_beta * phi / dt
            bound = propagation_row_max_depenetration_velocity[world, i]
            if wp.isfinite(bound):
                bias = wp.max(bias, -bound)
        else:
            bias = contact_speculative_scale * phi / dt
        rebound_velocity = propagation_row_rebound_velocity[world, i]
        if rebound_velocity > 0.0:
            relative_incident = (
                propagation_contact_row_dot(propagation_J_a, propagation_J_b, propagation_body_qd, world, i, ba, bb)
                - target_velocity
            )
            if contact_restitution_fires(phi, relative_incident, dt):
                bias = -rebound_velocity
                restitution_bias = bias
                # An impact is impulsive, not a spring: keep the rebound exact.
                row_w = 1.0
    elif row_type == PGS_CONSTRAINT_TYPE_FRICTION:
        bias = propagation_phi[world, i] / dt
    propagation_rhs[world, i] = bias - target_velocity
    propagation_restitution_bias[world, i] = restitution_bias
    if contact_w < 1.0:
        if row_w < 1.0 and d != d_unsplit:
            # Regularize against the unsplit diagonal so splitting changes the step, not the fixed point.
            row_w = contact_w * d / (contact_w * d + (1.0 - contact_w) * d_unsplit)
        propagation_row_w[world, i] = row_w


@wp.kernel
def compute_propagation_velocity_rhs(
    propagation_constraint_count: wp.array[int],
    propagation_body_a: wp.array2d[int],
    propagation_body_b: wp.array2d[int],
    propagation_J_a: wp.array3d[float],
    propagation_J_b: wp.array3d[float],
    propagation_phi: wp.array2d[float],
    propagation_row_type: wp.array2d[int],
    propagation_target_velocity: wp.array2d[float],
    propagation_restitution_bias: wp.array2d[float],
    position_body_qd: wp.array2d[float],
    dt: float,
    propagation_max_constraints: int,
    # outputs
    propagation_rhs: wp.array2d[float],
):
    """Build the propagation right-hand side of the velocity-only iterations.

    Mirrors :func:`compute_mf_velocity_rhs`: no position bias, except that a positive-gap
    contact whose end gap after the position solve stays above the slop keeps
    ``phi / dt`` and an impacting contact keeps the rebound target frozen before the
    position solve. ``position_body_qd`` holds the body twists after the position solve.
    """
    tid = wp.tid()
    world = tid // propagation_max_constraints
    i = tid - world * propagation_max_constraints
    if i >= propagation_constraint_count[world]:
        return

    target_velocity = propagation_target_velocity[world, i]
    bias = float(0.0)
    if propagation_row_type[world, i] == PGS_CONSTRAINT_TYPE_CONTACT:
        restitution_bias = propagation_restitution_bias[world, i]
        phi = propagation_phi[world, i]
        if restitution_bias != 0.0:
            bias = restitution_bias
        elif phi > 0.0:
            jv_position = propagation_contact_row_dot(
                propagation_J_a,
                propagation_J_b,
                position_body_qd,
                world,
                i,
                propagation_body_a[world, i],
                propagation_body_b[world, i],
            )
            end_gap = phi + dt * (jv_position - target_velocity)
            if end_gap > _CONTACT_END_GAP_SLOP:
                bias = phi / dt
    propagation_rhs[world, i] = bias - target_velocity


@wp.kernel
def accumulate_propagation_warmstart_body_impulses(
    propagation_constraint_count: wp.array[int],
    propagation_body_a: wp.array2d[int],
    propagation_body_b: wp.array2d[int],
    propagation_J_a: wp.array3d[float],
    propagation_J_b: wp.array3d[float],
    propagation_MiJt_a: wp.array3d[float],
    propagation_MiJt_b: wp.array3d[float],
    propagation_impulses: wp.array2d[float],
    propagation_max_constraints: int,
    # in/out
    propagation_body_qd: wp.array2d[float],
    propagation_body_impulses: wp.array2d[float],
):
    """Turn the seeded propagation impulses into body twists and pending body impulses.

    The tree propagation then applies the pending impulses to the joint velocities.
    """
    tid = wp.tid()
    world = tid // propagation_max_constraints
    row = tid - world * propagation_max_constraints
    if row >= propagation_constraint_count[world]:
        return
    impulse = propagation_impulses[world, row]
    if impulse == 0.0:
        return
    ba = propagation_body_a[world, row]
    bb = propagation_body_b[world, row]
    for k in range(6):
        if ba >= 0:
            wp.atomic_add(propagation_body_qd, ba, k, propagation_MiJt_a[world, row, k] * impulse)
            wp.atomic_add(propagation_body_impulses, ba, k, propagation_J_a[world, row, k] * impulse)
        if bb >= 0:
            wp.atomic_add(propagation_body_qd, bb, k, propagation_MiJt_b[world, row, k] * impulse)
            wp.atomic_add(propagation_body_impulses, bb, k, propagation_J_b[world, row, k] * impulse)


@wp.kernel
def accumulate_propagation_warmstart_body_impulses_ordered(
    propagation_constraint_count: wp.array[int],
    propagation_body_a: wp.array2d[int],
    propagation_body_b: wp.array2d[int],
    propagation_J_a: wp.array3d[float],
    propagation_J_b: wp.array3d[float],
    propagation_MiJt_a: wp.array3d[float],
    propagation_MiJt_b: wp.array3d[float],
    propagation_impulses: wp.array2d[float],
    propagation_max_constraints: int,
    # in/out
    propagation_body_qd: wp.array2d[float],
    propagation_body_impulses: wp.array2d[float],
):
    """Turn the seeded propagation impulses into body twists and pending body impulses, summed in row order.

    One thread per world and twist component walks the rows; a row's bodies belong to the row's world.
    """
    world, k = wp.tid()
    count = wp.min(propagation_constraint_count[world], propagation_max_constraints)
    for row in range(count):
        impulse = propagation_impulses[world, row]
        if impulse == 0.0:
            continue
        ba = propagation_body_a[world, row]
        bb = propagation_body_b[world, row]
        if ba >= 0:
            propagation_body_qd[ba, k] = propagation_body_qd[ba, k] + propagation_MiJt_a[world, row, k] * impulse
            propagation_body_impulses[ba, k] = (
                propagation_body_impulses[ba, k] + propagation_J_a[world, row, k] * impulse
            )
        if bb >= 0:
            propagation_body_qd[bb, k] = propagation_body_qd[bb, k] + propagation_MiJt_b[world, row, k] * impulse
            propagation_body_impulses[bb, k] = (
                propagation_body_impulses[bb, k] + propagation_J_b[world, row, k] * impulse
            )


# Coloring of the propagation contact units (solve_mode="colored").
#
# Two units conflict when they share a body with a response: their twist updates and deferred
# impulses overlap. The units of one color are body-disjoint and solve in parallel; colors run in
# sequence, a Gauss-Seidel reordering of the serial sweep. A unit's friction rows share its bodies,
# so a friction pair's sibling write has one writer. The coloring is first-fit greedy over the
# world's units in contact-index order, after row count with propagation_color_order="longest_first",
# which uses at most 2 * degree - 1 colors; units left
# without a color below the cap run in an ordered serial tail.

PROPAGATION_COLOR_TAIL = 512
"""Color cap of the unit coloring; the index of the serial tail bucket."""

PROPAGATION_UNIT_RING = 4
"""Patch-ring members carried in a unit record; longer rings resume the walk after them."""

PROPAGATION_UNIT_META = 12
"""Words per unit record of the colored solve, ``7 + PROPAGATION_UNIT_RING`` padded for 16-byte copies."""


@wp.kernel(enable_backward=False)
def collect_propagation_units(
    contact_count: wp.array[int],
    contact_path: wp.array[int],
    contact_world: wp.array[int],
    contact_shape0: wp.array[int],
    contact_shape1: wp.array[int],
    contact_art_a: wp.array[int],
    contact_art_b: wp.array[int],
    articulation_response_dof_count: wp.array[int],
    shape_body: wp.array[int],
    contact_slots_needed: wp.array[int],
    propagation_max_constraints: int,
    # in/out
    world_unit_cursor: wp.array[int],
    # outputs
    unit_contact: wp.array[int],
    unit_body_a: wp.array[int],
    unit_body_b: wp.array[int],
    unit_len: wp.array[int],
):
    """Gather the propagation contacts into per-world unit lists for the coloring.

    A side without response DOFs (ground or a prescribed kinematic body) is recorded as ``-1``,
    as in the rows, so it never conflicts.
    """
    c = wp.tid()
    if c >= contact_count[0]:
        return
    if contact_path[c] != 2:
        return
    world = contact_world[c]
    idx = wp.atomic_add(world_unit_cursor, world, 1)
    if idx >= propagation_max_constraints:
        return
    base = world * propagation_max_constraints
    body_a = -1
    body_b = -1
    art_a = contact_art_a[c]
    art_b = contact_art_b[c]
    shape_a = contact_shape0[c]
    shape_b = contact_shape1[c]
    if shape_a >= 0 and art_a >= 0 and articulation_response_dof_count[art_a] > 0:
        body_a = shape_body[shape_a]
    if shape_b >= 0 and art_b >= 0 and articulation_response_dof_count[art_b] > 0:
        body_b = shape_body[shape_b]
    unit_contact[base + idx] = c
    unit_body_a[base + idx] = body_a
    unit_body_b[base + idx] = body_b
    unit_len[base + idx] = contact_slots_needed[c]


@wp.kernel(enable_backward=False)
def collect_propagation_units_ordered(
    keys: wp.array[int],
    sorted_contacts: wp.array[int],
    segment_start: wp.array[int],
    segment_count: int,
    contact_path: wp.array[int],
    contact_shape0: wp.array[int],
    contact_shape1: wp.array[int],
    contact_art_a: wp.array[int],
    contact_art_b: wp.array[int],
    articulation_response_dof_count: wp.array[int],
    shape_body: wp.array[int],
    contact_slots_needed: wp.array[int],
    propagation_max_constraints: int,
    # in/out
    world_unit_cursor: wp.array[int],
    # outputs
    unit_contact: wp.array[int],
    unit_body_a: wp.array[int],
    unit_body_b: wp.array[int],
    unit_len: wp.array[int],
):
    """Gather the propagation contacts into per-world unit lists in contact-index order.

    Reads the contacts sorted by world and row family; the kept contacts of a world are a prefix
    of its propagation segment, so a contact's unit index is its position in the segment.
    """
    i = wp.tid()
    key = keys[i]
    if key >= segment_count:
        return
    c = sorted_contacts[i]
    if contact_path[c] != 2:
        return
    world = key // CONTACT_ROW_FAMILIES
    idx = i - segment_start[key]
    if idx >= propagation_max_constraints:
        return
    base = world * propagation_max_constraints
    body_a = -1
    body_b = -1
    art_a = contact_art_a[c]
    art_b = contact_art_b[c]
    shape_a = contact_shape0[c]
    shape_b = contact_shape1[c]
    if shape_a >= 0 and art_a >= 0 and articulation_response_dof_count[art_a] > 0:
        body_a = shape_body[shape_a]
    if shape_b >= 0 and art_b >= 0 and articulation_response_dof_count[art_b] > 0:
        body_b = shape_body[shape_b]
    unit_contact[base + idx] = c
    unit_body_a[base + idx] = body_a
    unit_body_b[base + idx] = body_b
    unit_len[base + idx] = contact_slots_needed[c]
    wp.atomic_max(world_unit_cursor, world, idx + 1)


@wp.kernel(enable_backward=False)
def gather_propagation_unit_meta(
    propagation_max_constraints: int,
    n_color_entries: int,
    world_color_offsets: wp.array[int],
    world_row_order: wp.array[int],
    row_type: wp.array2d[int],
    row_parent: wp.array2d[int],
    body_a: wp.array2d[int],
    body_b: wp.array2d[int],
    body_local_slot: wp.array[int],
    constraint_count: wp.array[int],
    straight_line: int,
    # out
    unit_meta: wp.array[int],
    ring_overflow_count: wp.array[int],
):
    """Pack the static record of every colored unit, indexed by its position in color order.

    Words: start slot, local slots of bodies a and b, the stored patch-ring length, the first
    ``PROPAGATION_UNIT_RING`` ring members, the member after them, the row count, the
    straight-line kind (1 a contact row with its friction pair, 2 a lone contact row, 0 the
    row loop) and the overflow-list word, -1 until :func:`place_propagation_ring_overflow` fills it.
    ``ring_overflow_count`` gets the length of the rest of each unit's ring.
    """
    tid = wp.tid()
    world = tid // propagation_max_constraints
    pos = tid - world * propagation_max_constraints
    if pos >= world_color_offsets[world * n_color_entries + n_color_entries - 1]:
        ring_overflow_count[tid] = 0
        return
    slot = world_row_order[tid]
    ba = body_a[world, slot]
    bb = body_b[world, slot]
    la = int(-1)
    lb = int(-1)
    if ba >= 0:
        la = body_local_slot[ba]
    if bb >= 0:
        lb = body_local_slot[bb]
    base = tid * PROPAGATION_UNIT_META
    unit_meta[base + 0] = slot
    unit_meta[base + 1] = la
    unit_meta[base + 2] = lb
    n = int(0)
    member = int(-1)
    if row_type[world, slot] == PGS_CONSTRAINT_TYPE_CONTACT:
        member = row_parent[world, slot]
        while member >= 0 and member != slot and n < PROPAGATION_UNIT_RING:
            unit_meta[base + 4 + n] = member
            n += 1
            member = row_parent[world, member]
    for q in range(n, PROPAGATION_UNIT_RING):
        unit_meta[base + 4 + q] = -1
    # Past the stored members: -1 when the ring closed within them.
    if member == slot:
        member = -1
    unit_meta[base + 3] = n
    unit_meta[base + 4 + PROPAGATION_UNIT_RING] = member
    count = int(0)
    if member >= 0:
        walk = member
        while walk >= 0 and walk != slot:
            count += 1
            walk = row_parent[world, walk]
    ring_overflow_count[tid] = count
    unit_meta[base + 7 + PROPAGATION_UNIT_RING] = -1
    # Rows of the unit: its first row and the friction rows following it, then its contact torsion row.
    m = wp.min(constraint_count[world], int(row_type.shape[1]))
    rows = int(1)
    while slot + rows < m and row_type[world, slot + rows] == PGS_CONSTRAINT_TYPE_FRICTION:
        rows += 1
    torsion = int(0)
    if slot + rows < m and row_type[world, slot + rows] == PGS_CONSTRAINT_TYPE_TORSION:
        torsion = 1
    unit_meta[base + 5 + PROPAGATION_UNIT_RING] = rows + torsion
    # Straight-line kinds: a contact row with its friction pair on the unit's two bodies, or a lone contact row.
    # The sweep solves a torsion row after either.
    standard = int(0)
    if (
        straight_line != 0
        and rows == 3
        and row_type[world, slot] == PGS_CONSTRAINT_TYPE_CONTACT
        and (la != lb or la < 0)
    ):
        if row_parent[world, slot + 1] == slot and row_parent[world, slot + 2] == slot:
            if body_a[world, slot + 1] == ba and body_b[world, slot + 1] == bb:
                if body_a[world, slot + 2] == ba and body_b[world, slot + 2] == bb:
                    standard = 1
    if (
        straight_line != 0
        and rows == 1
        and row_type[world, slot] == PGS_CONSTRAINT_TYPE_CONTACT
        and (la != lb or la < 0)
    ):
        standard = 2  # a lone contact row
    unit_meta[base + 6 + PROPAGATION_UNIT_RING] = standard


@wp.kernel(enable_backward=False)
def place_propagation_ring_overflow(
    propagation_max_constraints: int,
    row_parent: wp.array2d[int],
    ring_overflow_count: wp.array[int],
    ring_overflow_offset: wp.array[int],
    # out
    unit_meta: wp.array[int],
    ring_overflow: wp.array[int],
):
    """Copy the rest of each long ring, in ring order, to its world's overflow list at the unit's scanned offset."""
    tid = wp.tid()
    count = ring_overflow_count[tid]
    if count == 0:
        return
    world = tid // propagation_max_constraints
    world_base = world * propagation_max_constraints
    offset = ring_overflow_offset[tid] - ring_overflow_offset[world_base]
    if offset + count > propagation_max_constraints or offset >= (1 << 20) or count >= 1024:
        return
    base = tid * PROPAGATION_UNIT_META
    slot = unit_meta[base + 0]
    walk = unit_meta[base + 4 + PROPAGATION_UNIT_RING]
    q = int(0)
    while walk >= 0 and walk != slot:
        ring_overflow[world_base + offset + q] = walk
        q += 1
        walk = row_parent[world, walk]
    unit_meta[base + 7 + PROPAGATION_UNIT_RING] = offset | (count << 20)


@wp.kernel
def build_propagation_body_map(
    propagation_constraint_count: wp.array[int],
    propagation_body_a: wp.array2d[int],
    propagation_body_b: wp.array2d[int],
    propagation_max_constraints: int,
    max_propagation_bodies: int,
    propagation_body_seen: wp.array[int],
    # outputs
    propagation_body_list: wp.array2d[int],
    propagation_body_count: wp.array[int],
    propagation_body_local_slot: wp.array[int],
):
    """List the distinct bodies touched by each world's propagation rows."""
    tid = wp.tid()
    world = tid // propagation_max_constraints
    i = tid - world * propagation_max_constraints
    m = wp.min(propagation_constraint_count[world], propagation_max_constraints)
    if i >= m:
        return

    for side in range(2):
        body = propagation_body_a[world, i]
        if side == 1:
            body = propagation_body_b[world, i]
        if body < 0:
            continue
        if wp.atomic_add(propagation_body_seen, body, 1) == 0:
            slot = wp.atomic_add(propagation_body_count, world, 1)
            if slot < max_propagation_bodies:
                propagation_body_list[world, slot] = body
                propagation_body_local_slot[body] = slot


@wp.kernel
def build_propagation_body_map_partitioned(
    propagation_constraint_count: wp.array[int],
    propagation_body_a: wp.array2d[int],
    propagation_body_b: wp.array2d[int],
    propagation_max_constraints: int,
    max_propagation_bodies: int,
    body_to_articulation: wp.array[int],
    propagation_cache_art_eligible: wp.array[int],
    want_eligible: int,
    propagation_body_seen: wp.array[int],
    # outputs
    propagation_body_list: wp.array2d[int],
    propagation_body_count: wp.array[int],
    propagation_body_local_slot: wp.array[int],
):
    """One partition pass of the body-map build.

    Same claim logic as :func:`build_propagation_body_map`, restricted to
    bodies whose articulation's cache eligibility equals ``want_eligible``.
    The cached-response path launches this twice — eligible bodies first,
    everything else second — so cache-eligible bodies occupy a contiguous
    slot prefix and the capacity gate can ignore free-rigid clutter and
    non-cacheable articulations (their impulses go through the flush / the
    unconditional tree walk, never through the cache). The eligibility
    predicate runs BEFORE the seen-claim so the second pass can still claim
    the bodies the first pass skipped.
    """
    tid = wp.tid()
    world = tid // propagation_max_constraints
    i = tid - world * propagation_max_constraints
    m = propagation_constraint_count[world]
    if m > propagation_max_constraints:
        m = propagation_max_constraints
    if i >= m:
        return

    ba = propagation_body_a[world, i]
    if ba >= 0:
        elig_a = int(0)
        art_a = body_to_articulation[ba]
        if art_a >= 0:
            elig_a = propagation_cache_art_eligible[art_a]
        if elig_a == want_eligible:
            old = wp.atomic_add(propagation_body_seen, ba, 1)
            if old == 0:
                slot = wp.atomic_add(propagation_body_count, world, 1)
                if slot < max_propagation_bodies:
                    propagation_body_list[world, slot] = ba
                    propagation_body_local_slot[ba] = slot

    bb = propagation_body_b[world, i]
    if bb >= 0:
        elig_b = int(0)
        art_b = body_to_articulation[bb]
        if art_b >= 0:
            elig_b = propagation_cache_art_eligible[art_b]
        if elig_b == want_eligible:
            old = wp.atomic_add(propagation_body_seen, bb, 1)
            if old == 0:
                slot = wp.atomic_add(propagation_body_count, world, 1)
                if slot < max_propagation_bodies:
                    propagation_body_list[world, slot] = bb
                    propagation_body_local_slot[bb] = slot


@wp.kernel
def mark_propagation_bodies(
    propagation_constraint_count: wp.array[int],
    propagation_body_a: wp.array2d[int],
    propagation_body_b: wp.array2d[int],
    propagation_max_constraints: int,
    # outputs
    propagation_body_seen: wp.array[int],
):
    """Flag the bodies touched by each world's propagation rows."""
    world, i = wp.tid()
    if i >= wp.min(propagation_constraint_count[world], propagation_max_constraints):
        return
    body_a = propagation_body_a[world, i]
    body_b = propagation_body_b[world, i]
    if body_a >= 0:
        propagation_body_seen[body_a] = 1
    if body_b >= 0:
        propagation_body_seen[body_b] = 1


@wp.kernel
def build_propagation_body_map_ordered(
    world_body_start: wp.array[int],
    world_bodies: wp.array[int],
    propagation_body_seen: wp.array[int],
    body_to_articulation: wp.array[int],
    propagation_cache_art_eligible: wp.array[int],
    partitioned: int,
    # outputs
    propagation_body_list: wp.array2d[int],
    propagation_body_count: wp.array[int],
    propagation_cache_body_count: wp.array[int],
    propagation_body_local_slot: wp.array[int],
):
    """List each world's flagged bodies by body index, cache-eligible bodies first when ``partitioned``.

    One block per world scans the world's candidate bodies, so the slots follow body order rather than
    the order in which GPU threads claim them.
    """
    world, lane = wp.tid()
    block_dim = wp.block_dim()
    start = world_body_start[world]
    end = world_body_start[world + 1]
    count = int(0)
    for pass_index in range(1 + partitioned):
        want_eligible = 1 - pass_index
        for chunk in range(start, end, block_dim):
            i = chunk + lane
            body = int(-1)
            listed = int(0)
            if i < end:
                body = world_bodies[i]
                if propagation_body_seen[body] != 0:
                    listed = 1
                    if partitioned != 0:
                        if propagation_cache_art_eligible[body_to_articulation[body]] != want_eligible:
                            listed = 0
            inclusive = wp.tile_scan_inclusive(wp.tile(listed))
            if listed != 0:
                slot = count + wp.untile(inclusive) - 1
                propagation_body_list[world, slot] = body
                propagation_body_local_slot[body] = slot
            count += wp.tile_extract(inclusive, block_dim - 1)
        if pass_index == 0 and lane == 0:
            propagation_cache_body_count[world] = count
    if lane == 0:
        propagation_body_count[world] = count


@wp.kernel
def compute_propagation_cache_world_flag(
    propagation_cache_body_count: wp.array[int],
    cache_max_bodies: int,
    # outputs
    propagation_cache_world_flag: wp.array[int],
):
    """Mark worlds whose cache-ELIGIBLE active bodies fit the response cache.

    The count input is the length of the eligible slot prefix written by the
    partitioned body-map build — free-rigid clutter and non-cacheable
    articulations never take the GEMV path, so they must not evict the robot
    from the cache. Worlds whose eligible count exceeds the capacity keep the
    exact per-iteration tree-walk fallback (flag 0); worlds under the cap
    take the cached-response GEMV path (flag 1). A zero-body world is
    trivially "cached": both paths are no-ops there.
    """
    world = wp.tid()
    flag = int(0)
    if propagation_cache_body_count[world] <= cache_max_bodies:
        flag = int(1)
    propagation_cache_world_flag[world] = flag


@wp.kernel
def snapshot_propagation_cache_qd_base(
    propagation_cache_world_flag: wp.array[int],
    propagation_body_count: wp.array[int],
    propagation_body_list: wp.array2d[int],
    cache_max_bodies: int,
    propagation_body_qd: wp.array2d[float],
    # outputs
    propagation_cache_qd_base: wp.array3d[float],
):
    """Snapshot active bodies' live COM twists before a propagation GS sweep.

    The sweep updates ``propagation_body_qd`` in place with diagonal-response
    estimates; the cached-response GEMV afterwards must rebuild the exact
    velocities as (pre-sweep twist) + (response x accumulated impulses), so
    the consistent pre-sweep value is captured here. Pre-sweep consistency
    holds because either the forced refresh just recomputed body_qd from
    v_out, or v_out is unchanged since the previous exact update.
    """
    tid = wp.tid()
    world = tid // cache_max_bodies
    slot = tid - world * cache_max_bodies
    if propagation_cache_world_flag[world] == 0:
        return
    n = propagation_body_count[world]
    if n > cache_max_bodies:
        n = cache_max_bodies
    if slot >= n:
        return
    body = propagation_body_list[world, slot]
    if body < 0:
        return
    for r in range(6):
        propagation_cache_qd_base[world, slot, r] = propagation_body_qd[body, r]


@wp.kernel
def compute_propagation_body_com_rel(
    body_to_articulation: wp.array[int],
    body_q: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    articulation_origin: wp.array[wp.vec3],
    # outputs
    propagation_body_com_rel: wp.array2d[float],
):
    """Store each articulated body's center of mass relative to its articulation origin."""
    body = wp.tid()
    art = body_to_articulation[body]
    if art < 0:
        return
    rel = wp.transform_point(body_q[body], body_com[body]) - articulation_origin[art]
    for k in range(3):
        propagation_body_com_rel[body, k] = rel[k]


@wp.kernel
def flatten_propagation_joint_S(
    joint_child: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_S_s: wp.array[wp.spatial_vector],
    propagation_body_com_rel: wp.array2d[float],
    # outputs
    propagation_joint_S_flat: wp.array2d[float],
):
    """Re-reference each joint motion subspace from the articulation origin to the child's center of mass."""
    joint = wp.tid()
    child = joint_child[joint]
    if child < 0:
        return
    child_rel = wp.vec3(
        propagation_body_com_rel[child, 0], propagation_body_com_rel[child, 1], propagation_body_com_rel[child, 2]
    )
    for dof in range(joint_qd_start[joint], joint_qd_start[joint + 1]):
        S = joint_S_s[dof]
        ang = wp.spatial_bottom(S)
        lin_child = wp.spatial_top(S) + wp.cross(ang, child_rel)
        for k in range(3):
            propagation_joint_S_flat[dof, k] = lin_child[k]
            propagation_joint_S_flat[dof, 3 + k] = ang[k]


@wp.kernel
def factor_propagation_tree_for_size(
    group_to_art: wp.array[int],
    articulation_active: wp.array[int],
    articulation_start: wp.array[int],
    joint_parent: wp.array[int],
    joint_child: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_dof_dim: wp.array2d[int],
    propagation_joint_S_flat: wp.array2d[float],
    joint_armature: wp.array[float],
    max_dofs: int,
    aug_row_counts: wp.array[int],
    aug_row_dof_index: wp.array[int],
    aug_row_K: wp.array[float],
    body_I_m: wp.array[wp.spatial_matrix],
    body_q_com: wp.array[wp.transform],
    propagation_body_com_rel: wp.array2d[float],
    # outputs
    propagation_tree_Ia: wp.array3d[float],
    propagation_tree_U: wp.array2d[float],
    propagation_tree_D_chol: wp.array3d[float],
    propagation_tree_D_inv: wp.array3d[float],
):
    """Factor the articulations of one size group into articulated-body inertia terms.

    One thread per articulation, for any joint DOF count. Stores the articulated
    inertia ``I_a`` of each link, ``U = I_a S`` and ``D^-1 = (S^T U + armature + K)^-1``
    of each inbound joint, where ``K`` is the implicit drive term folded into the mass
    matrix. ``joint_armature`` is the effective armature, so kinematic DOFs do not
    respond.
    """
    group_idx = wp.tid()
    art = group_to_art[group_idx]
    if articulation_active.shape[0] > 0:
        if articulation_active[art] == 0:
            return
    joint_start = articulation_start[art]
    joint_end = articulation_start[art + 1]

    for joint in range(joint_start, joint_end):
        body = joint_child[joint]
        X_com_world = wp.transform(wp.vec3(), wp.transform_get_rotation(body_q_com[body]))
        I = transform_spatial_inertia(X_com_world, body_I_m[body])
        for r in range(6):
            for c in range(6):
                propagation_tree_Ia[body, r, c] = I[r, c]
        for dof in range(joint_qd_start[joint], joint_qd_start[joint + 1]):
            for r in range(6):
                propagation_tree_U[dof, r] = 0.0
        for r in range(6):
            for c in range(6):
                propagation_tree_D_chol[joint, r, c] = 0.0
                propagation_tree_D_inv[joint, r, c] = 0.0

    for offset in range(joint_end - joint_start):
        joint = joint_end - 1 - offset
        child = joint_child[joint]
        parent = joint_parent[joint]
        dof_start = joint_qd_start[joint]
        dof_count = joint_dof_dim[joint, 0] + joint_dof_dim[joint, 1]

        for a in range(dof_count):
            gdof = dof_start + a
            for r in range(6):
                value = float(0.0)
                for c in range(6):
                    value += propagation_tree_Ia[child, r, c] * propagation_joint_S_flat[gdof, c]
                propagation_tree_U[gdof, r] = value

        for a in range(dof_count):
            gdof_a = dof_start + a
            for b in range(dof_count):
                gdof_b = dof_start + b
                value = float(0.0)
                for r in range(6):
                    value += propagation_joint_S_flat[gdof_a, r] * propagation_tree_U[gdof_b, r]
                if a == b:
                    value += joint_armature[gdof_a]
                    for aug_i in range(aug_row_counts[art]):
                        row_index = art * max_dofs + aug_i
                        if aug_row_dof_index[row_index] == gdof_a:
                            K = aug_row_K[row_index]
                            if K > 0.0:
                                value += K
                propagation_tree_D_chol[joint, a, b] = value

        # Cholesky factorization of the joint-space block D.
        for j in range(dof_count):
            s = propagation_tree_D_chol[joint, j, j]
            for k in range(j):
                chol_jk = propagation_tree_D_chol[joint, j, k]
                s -= chol_jk * chol_jk
            if s <= 1.0e-12:
                s = 1.0e-12
            s = wp.sqrt(s)
            propagation_tree_D_chol[joint, j, j] = s
            inv_s = 1.0 / s
            for i in range(j + 1, dof_count):
                v = propagation_tree_D_chol[joint, i, j]
                for k in range(j):
                    v -= propagation_tree_D_chol[joint, i, k] * propagation_tree_D_chol[joint, j, k]
                propagation_tree_D_chol[joint, i, j] = v * inv_s

        # Invert D one column at a time with forward and backward solves.
        for col in range(dof_count):
            for i in range(dof_count):
                v = float(0.0)
                if i == col:
                    v = 1.0
                for k in range(i):
                    v -= propagation_tree_D_chol[joint, i, k] * propagation_tree_D_inv[joint, k, col]
                propagation_tree_D_inv[joint, i, col] = v / propagation_tree_D_chol[joint, i, i]
            for i_rev in range(dof_count):
                i = dof_count - 1 - i_rev
                v = propagation_tree_D_inv[joint, i, col]
                for k in range(i + 1, dof_count):
                    v -= propagation_tree_D_chol[joint, k, i] * propagation_tree_D_inv[joint, k, col]
                propagation_tree_D_inv[joint, i, col] = v / propagation_tree_D_chol[joint, i, i]

        # Reduce the child's articulated inertia across this joint.
        for r in range(6):
            for c in range(6):
                reduced = propagation_tree_Ia[child, r, c]
                for a in range(dof_count):
                    U_ar = propagation_tree_U[dof_start + a, r]
                    for b in range(dof_count):
                        reduced -= U_ar * propagation_tree_D_inv[joint, a, b] * propagation_tree_U[dof_start + b, c]
                propagation_tree_Ia[child, r, c] = reduced

        if parent >= 0:
            # Add the reduced child inertia to the parent, referenced at the parent's COM.
            edge = _com_edge(propagation_body_com_rel, child, parent)
            I_child = wp.spatial_matrix()
            for r in range(6):
                for c in range(6):
                    I_child[r, c] = propagation_tree_Ia[child, r, c]
            for c in range(6):
                v_child = translate_twist_between_parallel_frames(_unit_spatial_vector(c), edge)
                w_parent = translate_wrench_between_parallel_frames(I_child * v_child, edge)
                for r in range(6):
                    propagation_tree_Ia[parent, r, c] = propagation_tree_Ia[parent, r, c] + w_parent[r]


@wp.func
def _propagation_tree_backward(
    joint_start: int,
    joint_end: int,
    joint_parent: wp.array[int],
    joint_child: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_dof_dim: wp.array2d[int],
    propagation_joint_S_flat: wp.array2d[float],
    propagation_body_com_rel: wp.array2d[float],
    propagation_tree_U: wp.array2d[float],
    propagation_tree_D_inv: wp.array3d[float],
    propagation_tree_pA: wp.array2d[float],
    propagation_tree_u: wp.array[float],
):
    """Leaf-to-root pass: articulated bias forces and joint terms ``u`` of the impulses in ``pA``."""
    for offset in range(joint_end - joint_start):
        joint = joint_end - 1 - offset
        child = joint_child[joint]
        parent = joint_parent[joint]
        dof_start = joint_qd_start[joint]
        dof_count = joint_dof_dim[joint, 0] + joint_dof_dim[joint, 1]

        for a in range(dof_count):
            gdof = dof_start + a
            v = float(0.0)
            for r in range(6):
                v -= propagation_joint_S_flat[gdof, r] * propagation_tree_pA[child, r]
            propagation_tree_u[gdof] = v

        if parent >= 0:
            propagated_child = _spatial_row(propagation_tree_pA, child)
            for a in range(dof_count):
                coeff = float(0.0)
                for b in range(dof_count):
                    coeff += propagation_tree_D_inv[joint, a, b] * propagation_tree_u[dof_start + b]
                propagated_child += _spatial_row(propagation_tree_U, dof_start + a) * coeff
            propagated_parent = translate_wrench_between_parallel_frames(
                propagated_child, _com_edge(propagation_body_com_rel, child, parent)
            )
            for r in range(6):
                propagation_tree_pA[parent, r] = propagation_tree_pA[parent, r] + propagated_parent[r]


@wp.func
def _propagation_joint_qdd(
    joint: int,
    child: int,
    parent: int,
    dof_start: int,
    dof_count: int,
    propagation_body_com_rel: wp.array2d[float],
    propagation_tree_U: wp.array2d[float],
    propagation_tree_D_inv: wp.array3d[float],
    propagation_tree_u: wp.array[float],
    propagation_tree_body_delta: wp.array2d[float],
    propagation_tree_qdd: wp.array[float],
):
    """Root-to-leaf step of one joint: store its ``qdd`` and return the parent's twist change at the child."""
    parent_delta_child = wp.spatial_vector()
    if parent >= 0:
        parent_delta_child = translate_twist_between_parallel_frames(
            _spatial_row(propagation_tree_body_delta, parent), _com_edge(propagation_body_com_rel, child, parent)
        )
    for a in range(dof_count):
        qdd = float(0.0)
        for b in range(dof_count):
            gdof_b = dof_start + b
            parent_term = float(0.0)
            if parent >= 0:
                parent_term = wp.dot(_spatial_row(propagation_tree_U, gdof_b), parent_delta_child)
            qdd += propagation_tree_D_inv[joint, a, b] * (propagation_tree_u[gdof_b] - parent_term)
        propagation_tree_qdd[dof_start + a] = qdd
    return parent_delta_child


@wp.kernel
def refine_same_articulation_propagation_rows(
    is_free_rigid: wp.array[int],
    art_to_world: wp.array[int],
    body_to_articulation: wp.array[int],
    articulation_start: wp.array[int],
    joint_parent: wp.array[int],
    joint_child: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_dof_dim: wp.array2d[int],
    propagation_joint_S_flat: wp.array2d[float],
    propagation_body_com_rel: wp.array2d[float],
    propagation_tree_U: wp.array2d[float],
    propagation_tree_D_inv: wp.array3d[float],
    propagation_constraint_count: wp.array[int],
    propagation_body_a: wp.array2d[int],
    propagation_body_b: wp.array2d[int],
    propagation_J_a: wp.array3d[float],
    propagation_J_b: wp.array3d[float],
    pgs_cfm: float,
    contact_w: float,
    propagation_max_constraints: int,
    # scratch
    propagation_tree_pA: wp.array2d[float],
    propagation_tree_u: wp.array[float],
    propagation_tree_qdd: wp.array[float],
    propagation_tree_body_delta: wp.array2d[float],
    # outputs
    propagation_eff_mass_inv: wp.array2d[float],
    propagation_MiJt_a: wp.array3d[float],
    propagation_MiJt_b: wp.array3d[float],
    propagation_row_w: wp.array2d[float],
):
    """Exact response of rows whose two bodies are links of one articulation.

    The per-link responses miss the cross term ``J_a (X_a H^-1 X_b^T) J_b^T``. The
    row's combined test impulse (``J_a`` at body a, ``J_b`` at body b) is propagated
    once through the articulated-body factorization and the resulting link velocity
    changes replace ``M^-1 J^T`` of both sides, so the effective mass includes the cross
    term. One thread per articulation, serial over its same-articulation rows.
    """
    art = wp.tid()
    if is_free_rigid[art] != 0:
        return
    world = art_to_world[art]
    m_count = wp.min(propagation_constraint_count[world], propagation_max_constraints)
    joint_start = articulation_start[art]
    joint_end = articulation_start[art + 1]

    for i in range(m_count):
        ba = propagation_body_a[world, i]
        bb = propagation_body_b[world, i]
        if ba < 0 or bb < 0:
            continue
        if body_to_articulation[ba] != art or body_to_articulation[bb] != art:
            continue

        for joint in range(joint_start, joint_end):
            body = joint_child[joint]
            for r in range(6):
                propagation_tree_pA[body, r] = 0.0
                propagation_tree_body_delta[body, r] = 0.0
            for dof in range(joint_qd_start[joint], joint_qd_start[joint + 1]):
                propagation_tree_u[dof] = 0.0
                propagation_tree_qdd[dof] = 0.0
        for r in range(6):
            propagation_tree_pA[ba, r] = propagation_tree_pA[ba, r] - propagation_J_a[world, i, r]
            propagation_tree_pA[bb, r] = propagation_tree_pA[bb, r] - propagation_J_b[world, i, r]

        _propagation_tree_backward(
            joint_start,
            joint_end,
            joint_parent,
            joint_child,
            joint_qd_start,
            joint_dof_dim,
            propagation_joint_S_flat,
            propagation_body_com_rel,
            propagation_tree_U,
            propagation_tree_D_inv,
            propagation_tree_pA,
            propagation_tree_u,
        )
        for joint in range(joint_start, joint_end):
            child = joint_child[joint]
            dof_start = joint_qd_start[joint]
            dof_count = joint_dof_dim[joint, 0] + joint_dof_dim[joint, 1]
            value = _propagation_joint_qdd(
                joint,
                child,
                joint_parent[joint],
                dof_start,
                dof_count,
                propagation_body_com_rel,
                propagation_tree_U,
                propagation_tree_D_inv,
                propagation_tree_u,
                propagation_tree_body_delta,
                propagation_tree_qdd,
            )
            for a in range(dof_count):
                value += _spatial_row(propagation_joint_S_flat, dof_start + a) * propagation_tree_qdd[dof_start + a]
            for r in range(6):
                propagation_tree_body_delta[child, r] = value[r]

        d = pgs_cfm
        for r in range(6):
            mi_a = propagation_tree_body_delta[ba, r]
            mi_b = propagation_tree_body_delta[bb, r]
            propagation_MiJt_a[world, i, r] = mi_a
            propagation_MiJt_b[world, i, r] = mi_b
            d += propagation_J_a[world, i, r] * mi_a
            d += propagation_J_b[world, i, r] * mi_b
        if d > 0.0:
            propagation_eff_mass_inv[world, i] = 1.0 / d
        else:
            propagation_eff_mass_inv[world, i] = 0.0
        # The exact response is unsplit, so the row keeps the uniform regularization weight.
        if contact_w < 1.0 and propagation_row_w[world, i] < 1.0:
            propagation_row_w[world, i] = contact_w


@wp.kernel
def compute_propagation_tree_body_response_for_size(
    propagation_body_count: wp.array[int],
    propagation_body_list: wp.array2d[int],
    body_to_articulation: wp.array[int],
    body_to_joint: wp.array[int],
    group_to_art: wp.array[int],
    articulation_active: wp.array[int],
    art_to_world: wp.array[int],
    articulation_start: wp.array[int],
    joint_parent: wp.array[int],
    joint_child: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_dof_dim: wp.array2d[int],
    propagation_joint_S_flat: wp.array2d[float],
    max_propagation_bodies: int,
    propagation_body_com_rel: wp.array2d[float],
    propagation_tree_U: wp.array2d[float],
    propagation_tree_D_inv: wp.array3d[float],
    propagation_joint_split: wp.array[int],
    # scratch
    propagation_tree_pA: wp.array2d[float],
    propagation_tree_u: wp.array[float],
    propagation_tree_u_basis: wp.array2d[float],
    propagation_tree_qdd: wp.array[float],
    propagation_tree_body_delta: wp.array2d[float],
    # outputs
    propagation_body_response: wp.array3d[float],
    propagation_body_response_split: wp.array3d[float],
):
    """Compute the exact and split 6x6 center-of-mass responses of each contact-touched link by tree solves.

    For any joint DOF count. A unit wrench at a link only couples to the joints on its
    path to the root, so each of the six basis solves walks that path only. The walk is
    capped at the articulation's joint count. The exact response is ``sum_j u_j^T D_j^-1 u_j``
    over the path joints, with ``u_j`` the joint's backward-sweep projection of the six unit
    wrenches; the split response weights each term by the joint's ``propagation_joint_split`` count.
    """
    group_idx = wp.tid()
    art = group_to_art[group_idx]
    if articulation_active.shape[0] > 0:
        if articulation_active[art] == 0:
            return
    world = art_to_world[art]
    joint_start = articulation_start[art]
    joint_end = articulation_start[art + 1]

    for local_body in range(wp.min(propagation_body_count[world], max_propagation_bodies)):
        target_body = propagation_body_list[world, local_body]
        if target_body < 0 or body_to_articulation[target_body] != art:
            continue

        path_len = int(0)
        walk = body_to_joint[target_body]
        for _cap in range(joint_end - joint_start):
            if walk < 0:
                break
            path_len += 1
            walk_parent = joint_parent[walk]
            if walk_parent >= 0:
                walk = body_to_joint[walk_parent]
            else:
                walk = int(-1)

        for basis in range(6):
            walk = body_to_joint[target_body]
            for _k in range(path_len):
                joint = walk
                walk_parent = joint_parent[joint]
                if walk_parent >= 0:
                    walk = body_to_joint[walk_parent]
                else:
                    walk = int(-1)
                body = joint_child[joint]
                for r in range(6):
                    propagation_tree_pA[body, r] = 0.0
                    propagation_tree_body_delta[body, r] = 0.0
                for dof in range(joint_qd_start[joint], joint_qd_start[joint + 1]):
                    propagation_tree_u[dof] = 0.0
                    propagation_tree_qdd[dof] = 0.0
            for r in range(6):
                propagation_tree_pA[target_body, r] = 0.0
            propagation_tree_pA[target_body, basis] = -1.0

            # Backward sweep, target to root along the path.
            walk = body_to_joint[target_body]
            for _k in range(path_len):
                joint = walk
                walk_parent = joint_parent[joint]
                if walk_parent >= 0:
                    walk = body_to_joint[walk_parent]
                else:
                    walk = int(-1)
                child = joint_child[joint]
                parent = joint_parent[joint]
                dof_start = joint_qd_start[joint]
                dof_count = joint_dof_dim[joint, 0] + joint_dof_dim[joint, 1]
                for a in range(dof_count):
                    gdof = dof_start + a
                    v = float(0.0)
                    for r in range(6):
                        v -= propagation_joint_S_flat[gdof, r] * propagation_tree_pA[child, r]
                    propagation_tree_u[gdof] = v
                    propagation_tree_u_basis[gdof, basis] = v
                if parent >= 0:
                    propagated_child = _spatial_row(propagation_tree_pA, child)
                    for a in range(dof_count):
                        coeff = float(0.0)
                        for b in range(dof_count):
                            coeff += propagation_tree_D_inv[joint, a, b] * propagation_tree_u[dof_start + b]
                        propagated_child += _spatial_row(propagation_tree_U, dof_start + a) * coeff
                    propagated_parent = translate_wrench_between_parallel_frames(
                        propagated_child, _com_edge(propagation_body_com_rel, child, parent)
                    )
                    for r in range(6):
                        propagation_tree_pA[parent, r] = propagation_tree_pA[parent, r] + propagated_parent[r]

            # Forward sweep, root to target: level i visits the (path_len - 1 - i)-th ancestor.
            for level in range(path_len):
                joint = body_to_joint[target_body]
                for _s in range(path_len - 1 - level):
                    joint = body_to_joint[joint_parent[joint]]
                child = joint_child[joint]
                dof_start = joint_qd_start[joint]
                dof_count = joint_dof_dim[joint, 0] + joint_dof_dim[joint, 1]
                value = _propagation_joint_qdd(
                    joint,
                    child,
                    joint_parent[joint],
                    dof_start,
                    dof_count,
                    propagation_body_com_rel,
                    propagation_tree_U,
                    propagation_tree_D_inv,
                    propagation_tree_u,
                    propagation_tree_body_delta,
                    propagation_tree_qdd,
                )
                for a in range(dof_count):
                    value += _spatial_row(propagation_joint_S_flat, dof_start + a) * propagation_tree_qdd[dof_start + a]
                for r in range(6):
                    propagation_tree_body_delta[child, r] = value[r]

            for r in range(6):
                propagation_body_response[target_body, r, basis] = propagation_tree_body_delta[target_body, r]

        # Split response: add (n_j - 1) u_j^T D_j^-1 u_j for each path joint shared by n_j > 1 bodies.
        extra_response = wp.spatial_matrix()
        walk = body_to_joint[target_body]
        for _k in range(path_len):
            joint = walk
            walk_parent = joint_parent[joint]
            if walk_parent >= 0:
                walk = body_to_joint[walk_parent]
            else:
                walk = int(-1)
            extra = float(propagation_joint_split[joint] - 1)
            if extra <= 0.0:
                continue
            dof_start = joint_qd_start[joint]
            dof_count = joint_dof_dim[joint, 0] + joint_dof_dim[joint, 1]
            for a in range(dof_count):
                weighted = wp.spatial_vector()
                for b in range(dof_count):
                    weighted += propagation_tree_D_inv[joint, a, b] * _spatial_row(
                        propagation_tree_u_basis, dof_start + b
                    )
                extra_response += wp.outer(_spatial_row(propagation_tree_u_basis, dof_start + a), extra * weighted)
        for r in range(6):
            for c in range(6):
                propagation_body_response_split[target_body, r, c] = (
                    propagation_body_response[target_body, r, c] + extra_response[r, c]
                )


@wp.kernel
def refresh_propagation_tree_body_qd_for_size(
    group_to_art: wp.array[int],
    articulation_active: wp.array[int],
    art_to_world: wp.array[int],
    dense_contact_world_flag: wp.array[int],
    force_refresh: int,
    articulation_start: wp.array[int],
    joint_parent: wp.array[int],
    joint_child: wp.array[int],
    joint_qd_start: wp.array[int],
    propagation_joint_S_flat: wp.array2d[float],
    propagation_body_com_rel: wp.array2d[float],
    v_out: wp.array[float],
    # outputs
    propagation_body_qd: wp.array2d[float],
):
    """Recompute the center-of-mass twists of an articulation's links from ``v_out``.

    One root-to-leaf pass. Without ``force_refresh`` the pass is skipped for worlds
    without dense contact rows, whose generalized velocities only change through the
    propagation solve (which leaves the twists consistent).
    """
    group_idx = wp.tid()
    art = group_to_art[group_idx]
    if articulation_active.shape[0] > 0:
        if articulation_active[art] == 0:
            return
    if force_refresh == 0:
        world = art_to_world[art]
        if world >= 0 and dense_contact_world_flag[world] == 0:
            return

    for joint in range(articulation_start[art], articulation_start[art + 1]):
        child = joint_child[joint]
        parent = joint_parent[joint]
        value = wp.spatial_vector()
        if parent >= 0:
            value = translate_twist_between_parallel_frames(
                _spatial_row(propagation_body_qd, parent), _com_edge(propagation_body_com_rel, child, parent)
            )
        for dof in range(joint_qd_start[joint], joint_qd_start[joint + 1]):
            value += _spatial_row(propagation_joint_S_flat, dof) * v_out[dof]
        for r in range(6):
            propagation_body_qd[child, r] = value[r]


@wp.kernel
def flush_propagation_free_body_qd_to_vout(
    free_rigid_body_indices: wp.array[int],
    body_to_articulation: wp.array[int],
    articulation_dof_start: wp.array[int],
    # in/out
    propagation_body_qd: wp.array2d[float],
    propagation_body_impulses: wp.array2d[float],
    v_out: wp.array[float],
):
    """Write the solved free-body twists back to ``v_out`` and clear their impulses.

    A free body's generalized velocity and its propagation twist are both referenced at
    its center of mass, so the write-back is a copy.
    """
    body = free_rigid_body_indices[wp.tid()]
    dof_start = articulation_dof_start[body_to_articulation[body]]
    for r in range(6):
        v_out[dof_start + r] = propagation_body_qd[body, r]
        propagation_body_impulses[body, r] = 0.0


@wp.kernel
def refresh_propagation_free_body_qd_from_vout(
    free_rigid_body_indices: wp.array[int],
    body_to_articulation: wp.array[int],
    articulation_dof_start: wp.array[int],
    v_out: wp.array[float],
    # outputs
    propagation_body_qd: wp.array2d[float],
):
    """Copy the free-body generalized velocities in ``v_out`` to their propagation twists."""
    body = free_rigid_body_indices[wp.tid()]
    dof_start = articulation_dof_start[body_to_articulation[body]]
    for r in range(6):
        propagation_body_qd[body, r] = v_out[dof_start + r]


@wp.kernel
def propagate_tree_impulses_for_size(
    group_to_art: wp.array[int],
    articulation_active: wp.array[int],
    articulation_start: wp.array[int],
    joint_parent: wp.array[int],
    joint_child: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_dof_dim: wp.array2d[int],
    propagation_joint_S_flat: wp.array2d[float],
    propagation_body_com_rel: wp.array2d[float],
    propagation_tree_U: wp.array2d[float],
    propagation_tree_D_inv: wp.array3d[float],
    # scratch
    propagation_tree_pA: wp.array2d[float],
    propagation_tree_u: wp.array[float],
    propagation_tree_qdd: wp.array[float],
    propagation_tree_body_delta: wp.array2d[float],
    # in/out
    propagation_body_impulses: wp.array2d[float],
    propagation_body_qd: wp.array2d[float],
    v_out: wp.array[float],
):
    """Apply an articulation's accumulated link impulses to its joint velocities.

    For any joint DOF count. Runs the articulated-body backward and forward passes on
    the impulses the row solve accumulated, adds the joint velocity change to ``v_out``,
    recomputes the links' twists from ``v_out`` (replacing the row solve's per-link
    estimates) and clears the accumulated impulses. Articulations without impulses are
    already consistent and are skipped.
    """
    group_idx = wp.tid()
    art = group_to_art[group_idx]
    if articulation_active.shape[0] > 0:
        if articulation_active[art] == 0:
            return
    joint_start = articulation_start[art]
    joint_end = articulation_start[art + 1]

    has_impulse = int(0)
    for joint in range(joint_start, joint_end):
        body = joint_child[joint]
        for r in range(6):
            impulse = propagation_body_impulses[body, r]
            if impulse != 0.0:
                has_impulse = int(1)
            propagation_tree_pA[body, r] = -impulse
            propagation_tree_body_delta[body, r] = 0.0
        for dof in range(joint_qd_start[joint], joint_qd_start[joint + 1]):
            propagation_tree_u[dof] = 0.0
            propagation_tree_qdd[dof] = 0.0
    if has_impulse == 0:
        return

    _propagation_tree_backward(
        joint_start,
        joint_end,
        joint_parent,
        joint_child,
        joint_qd_start,
        joint_dof_dim,
        propagation_joint_S_flat,
        propagation_body_com_rel,
        propagation_tree_U,
        propagation_tree_D_inv,
        propagation_tree_pA,
        propagation_tree_u,
    )
    for joint in range(joint_start, joint_end):
        child = joint_child[joint]
        dof_start = joint_qd_start[joint]
        dof_count = joint_dof_dim[joint, 0] + joint_dof_dim[joint, 1]
        value = _propagation_joint_qdd(
            joint,
            child,
            joint_parent[joint],
            dof_start,
            dof_count,
            propagation_body_com_rel,
            propagation_tree_U,
            propagation_tree_D_inv,
            propagation_tree_u,
            propagation_tree_body_delta,
            propagation_tree_qdd,
        )
        for a in range(dof_count):
            gdof = dof_start + a
            qdd = propagation_tree_qdd[gdof]
            v_out[gdof] = v_out[gdof] + qdd
            value += _spatial_row(propagation_joint_S_flat, gdof) * qdd
        for r in range(6):
            propagation_tree_body_delta[child, r] = value[r]

    for joint in range(joint_start, joint_end):
        child = joint_child[joint]
        parent = joint_parent[joint]
        value = wp.spatial_vector()
        if parent >= 0:
            value = translate_twist_between_parallel_frames(
                _spatial_row(propagation_body_qd, parent), _com_edge(propagation_body_com_rel, child, parent)
            )
        for dof in range(joint_qd_start[joint], joint_qd_start[joint + 1]):
            value += _spatial_row(propagation_joint_S_flat, dof) * v_out[dof]
        for r in range(6):
            propagation_body_qd[child, r] = value[r]
            propagation_body_impulses[child, r] = 0.0


# Slots of the row high-water array, per row family (dense, free-body, propagation) and the contact count.
ROW_WATERMARK_FAMILY_STRIDE = 5
ROW_WATERMARK_CONTACT_SLOT = 3 * ROW_WATERMARK_FAMILY_STRIDE


@wp.kernel
def accumulate_row_watermarks(
    constraint_count: wp.array[wp.int32],
    slot_counter: wp.array[wp.int32],
    dropped_contact_rows: wp.array[wp.int32],
    capacity: int,
    base: int,
    # outputs
    watermarks: wp.array[wp.int32],
):
    """Accumulate one row family's high-water marks without changing solver state.

    Slots from ``base``: retained rows, requested rows (accepted plus rejected reservations),
    dropped contact rows, excess over ``capacity`` (maxima) and overflowing world-steps (a sum).
    """
    world = wp.tid()
    requested = slot_counter[world]
    wp.atomic_max(watermarks, base, constraint_count[world])
    wp.atomic_max(watermarks, base + 1, requested)
    wp.atomic_max(watermarks, base + 2, dropped_contact_rows[world])
    if requested > capacity:
        wp.atomic_max(watermarks, base + 3, requested - capacity)
        wp.atomic_add(watermarks, base + 4, 1)


@wp.kernel
def accumulate_contact_watermark(
    contact_count: wp.array[wp.int32],
    # outputs
    watermarks: wp.array[wp.int32],
):
    """Accumulate the high-water mark of the rigid contact count."""
    wp.atomic_max(watermarks, ROW_WATERMARK_CONTACT_SLOT, contact_count[0])


@wp.kernel
def compute_dense_contact_bounds(
    world_constraint_count: wp.array[int],
    world_row_type: wp.array2d[int],
    # outputs
    dense_contact_bounds: wp.array2d[int],
):
    """Write each world's first contact or friction row, where its internal-row prefix ends, twice.

    The two entries end the drive and position-limit prefix and the velocity-limit segment; the
    paired factor-coordinate solve has no velocity-limit rows, so both name the contact start.
    """
    world = wp.tid()
    count = wp.min(world_constraint_count[world], world_row_type.shape[1])
    start = count
    for i in range(count):
        row_type = world_row_type[world, i]
        if row_type == PGS_CONSTRAINT_TYPE_CONTACT or row_type == PGS_CONSTRAINT_TYPE_FRICTION:
            start = i
            break
    dense_contact_bounds[world, 0] = start
    dense_contact_bounds[world, 1] = start


# ---------------------------------------------------------------------------
# Sparse-diagonal contact response
#
# Worlds made of one articulation with an uncoupled (diagonal) mass matrix and one small
# dense articulation solve their dense rows over the dense articulation's DOFs plus at most
# two diagonal coordinates per row. The diagonal articulation's inverse mass is stored per
# DOF, its contact rows store only the two touched coordinates, and its position limits are
# projected per DOF inside the solve instead of occupying dense rows.
# ---------------------------------------------------------------------------


@wp.kernel(module=_MASS_DYNAMICS_KERNEL_MODULE, enable_backward=False)
def compute_compact_diagonal_inverse_mass(
    articulation_start: wp.array[int],
    articulation_dof_start: wp.array[int],
    mass_update_mask: wp.array[int],
    joint_child: wp.array[int],
    joint_S_s: wp.array[wp.spatial_vector],
    body_I_c: wp.array[wp.spatial_matrix],
    group_to_art: wp.array[int],
    dof_joint_offset: wp.array[int],
    armature: wp.array2d[float],
    drive_dof_K: wp.array[float],
    n_dofs: int,
    # output
    diagonal_inverse_mass: wp.array[float],
):
    """Store the inverse diagonal mass of independent articulation branches, drive stiffness included."""
    element = wp.tid()
    group = element // n_dofs
    dof = element - group * n_dofs
    art = group_to_art[group]
    if mass_update_mask[art] == 0:
        return
    global_dof = articulation_dof_start[art] + dof
    joint = articulation_start[art] + dof_joint_offset[dof]
    motion = joint_S_s[global_dof]
    mass = wp.dot(motion, body_I_c[joint_child[joint]] * motion) + armature[group, dof]
    stiffness = drive_dof_K[global_dof]
    if stiffness > 0.0:
        mass += stiffness
    diagonal_inverse_mass[global_dof] = 1.0 / mass


@wp.kernel(module=_MASS_DYNAMICS_KERNEL_MODULE, enable_backward=False)
def solve_compact_diagonal_mass(
    diagonal_inverse_mass: wp.array[float],
    group_to_art: wp.array[int],
    articulation_dof_start: wp.array[int],
    n_dofs: int,
    joint_tau: wp.array[float],
    articulation_active: wp.array[int],
    # output
    joint_qdd: wp.array[float],
):
    """Apply a stored inverse diagonal mass to the generalized forces."""
    element = wp.tid()
    group = element // n_dofs
    dof = element - group * n_dofs
    art = group_to_art[group]
    if articulation_active[art] == 0:
        return
    global_dof = articulation_dof_start[art] + dof
    joint_qdd[global_dof] = joint_tau[global_dof] * diagonal_inverse_mass[global_dof]


@wp.kernel
def prepare_fused_diagonal_joint_limits(
    world_dof_indices: wp.array2d[int],
    max_world_dofs: int,
    fused_limit_dof_mask: wp.array[int],
    limit_q_index: wp.array[int],
    joint_limit_lower: wp.array[float],
    joint_limit_upper: wp.array[float],
    joint_q: wp.array[float],
    activation_gap: float,
    pgs_beta: float,
    dt: float,
    # outputs
    active_sides: wp.array2d[int],
    lower_rhs: wp.array2d[float],
    upper_rhs: wp.array2d[float],
):
    """Prepare the per-coordinate position-limit projections of the diagonal articulation."""
    element = wp.tid()
    world = element // max_world_dofs
    local_dof = element - world * max_world_dofs
    global_dof = world_dof_indices[world, local_dof]

    active = int(0)
    rhs_lower = float(0.0)
    rhs_upper = float(0.0)
    if global_dof >= 0 and fused_limit_dof_mask[global_dof] != 0:
        q_index = limit_q_index[global_dof]
        if q_index >= 0:
            q = joint_q[q_index]
            lower = joint_limit_lower[global_dof]
            upper = joint_limit_upper[global_dof]
            inv_dt = 1.0 / dt
            if wp.isfinite(lower) and q <= lower + activation_gap:
                phi = q - lower
                scale = 1.0
                if phi < 0.0:
                    scale = pgs_beta
                rhs_lower = scale * phi * inv_dt
                active |= 1
            if wp.isfinite(upper) and q >= upper - activation_gap:
                phi = upper - q
                scale = 1.0
                if phi < 0.0:
                    scale = pgs_beta
                rhs_upper = scale * phi * inv_dt
                active |= 2

    active_sides[world, local_dof] = active
    lower_rhs[world, local_dof] = rhs_lower
    upper_rhs[world, local_dof] = rhs_upper


@wp.kernel
def snapshot_dense_contact_row_start(
    world_slot_counter: wp.array[int],
    max_constraints: int,
    # output
    dense_contact_row_start: wp.array[int],
):
    """Record where each world's dense contact rows begin: after its internal rows."""
    world = wp.tid()
    dense_contact_row_start[world] = wp.min(world_slot_counter[world], max_constraints)


@wp.kernel
def populate_sparse_diagonal_contact_response(
    contact_count: wp.array[int],
    total_num_workers: int,
    contact_point0: wp.array[wp.vec3],
    contact_point1: wp.array[wp.vec3],
    contact_normal: wp.array[wp.vec3],
    contact_shape0: wp.array[int],
    contact_shape1: wp.array[int],
    contact_thickness0: wp.array[float],
    contact_thickness1: wp.array[float],
    contact_world: wp.array[int],
    contact_slot: wp.array[int],
    contact_art_a: wp.array[int],
    contact_art_b: wp.array[int],
    contact_path: wp.array[int],
    contact_slots_needed: wp.array[int],
    target_size: int,
    articulation_response_dof_count: wp.array[int],
    articulation_dof_start: wp.array[int],
    articulation_world_dof_offset: wp.array[int],
    articulation_origin: wp.array[wp.vec3],
    body_single_response_dof: wp.array[int],
    diagonal_inverse_mass: wp.array[float],
    joint_S_s: wp.array[wp.spatial_vector],
    shape_body: wp.array[int],
    body_q: wp.array[wp.transform],
    friction_patches: FrictionPatches,
    contact_shared_anchor: int,
    contact_friction_shared_anchor: int,
    # outputs
    sparse_row_dof: wp.array3d[int],
    sparse_row_jy: wp.array3d[float],
):
    """Store the two diagonal-articulation coordinates of each dense contact row with their ``J`` and ``Y``.

    Row points follow the dense builders (:func:`contact_row_points`), so the sparse entries see the same
    row geometry. Entries are ``[J_a, Y_a, J_b, Y_b]``; both sides on one coordinate are merged.
    """
    worker = wp.tid()
    total_contacts = wp.min(contact_count[0], contact_point0.shape[0])
    for c in range(worker, total_contacts, total_num_workers):
        slot = contact_slot[c]
        if contact_path[c] != 0 or slot < 0:
            continue
        shape_a = contact_shape0[c]
        shape_b = contact_shape1[c]
        body_a = -1
        body_b = -1
        if shape_a >= 0:
            body_a = shape_body[shape_a]
        if shape_b >= 0:
            body_b = shape_body[shape_b]
        normal = -contact_normal[c]
        point_a_world, point_b_world = _contact_points_world(
            c, body_a, body_b, normal, contact_point0, contact_point1, contact_thickness0, contact_thickness1, body_q
        )
        tangent0, tangent1 = contact_tangent_basis(normal)
        world = contact_world[c]
        art_a = contact_art_a[c]
        art_b = contact_art_b[c]
        rows = contact_slots_needed[c]
        for row in range(3):
            if row >= rows:
                continue
            direction = normal
            if row == 1:
                direction = tangent0
            elif row == 2:
                direction = tangent1
            point_a, point_b = contact_row_points(
                c,
                row,
                point_a_world,
                point_b_world,
                contact_shared_anchor,
                contact_friction_shared_anchor,
                friction_patches,
            )
            dof_a = int(-1)
            dof_b = int(-1)
            coord_a = int(-1)
            coord_b = int(-1)
            value_a = float(0.0)
            value_b = float(0.0)
            if art_a >= 0 and body_a >= 0 and articulation_response_dof_count[art_a] == target_size:
                dof_a = body_single_response_dof[body_a]
                if dof_a >= 0:
                    local_dof_a = dof_a - articulation_dof_start[art_a]
                    if local_dof_a >= 0 and local_dof_a < target_size:
                        motion_a = joint_S_s[dof_a]
                        linear_a = wp.vec3(motion_a[0], motion_a[1], motion_a[2])
                        angular_a = wp.vec3(motion_a[3], motion_a[4], motion_a[5])
                        value_a = wp.dot(
                            direction, linear_a + wp.cross(angular_a, point_a - articulation_origin[art_a])
                        )
                        coord_a = articulation_world_dof_offset[art_a] + local_dof_a
            if art_b >= 0 and body_b >= 0 and articulation_response_dof_count[art_b] == target_size:
                dof_b = body_single_response_dof[body_b]
                if dof_b >= 0:
                    local_dof_b = dof_b - articulation_dof_start[art_b]
                    if local_dof_b >= 0 and local_dof_b < target_size:
                        motion_b = joint_S_s[dof_b]
                        linear_b = wp.vec3(motion_b[0], motion_b[1], motion_b[2])
                        angular_b = wp.vec3(motion_b[3], motion_b[4], motion_b[5])
                        value_b = -wp.dot(
                            direction, linear_b + wp.cross(angular_b, point_b - articulation_origin[art_b])
                        )
                        coord_b = articulation_world_dof_offset[art_b] + local_dof_b
            response_a = float(0.0)
            response_b = float(0.0)
            if dof_a >= 0:
                response_a = value_a * diagonal_inverse_mass[dof_a]
            if dof_b >= 0:
                response_b = value_b * diagonal_inverse_mass[dof_b]
            if coord_a >= 0 and coord_a == coord_b:
                value_a += value_b
                response_a += response_b
                coord_b = -1
                value_b = 0.0
                response_b = 0.0
            output_row = slot + row
            sparse_row_dof[world, output_row, 0] = coord_a
            sparse_row_dof[world, output_row, 1] = coord_b
            sparse_row_jy[world, output_row, 0] = value_a
            sparse_row_jy[world, output_row, 1] = response_a
            sparse_row_jy[world, output_row, 2] = value_b
            sparse_row_jy[world, output_row, 3] = response_b


@wp.kernel
def accumulate_sparse_diagonal_response_diag(
    world_constraint_count: wp.array[int],
    max_constraints: int,
    sparse_row_dof: wp.array3d[int],
    sparse_row_jy: wp.array3d[float],
    # in/out
    world_diag: wp.array2d[float],
):
    """Add the two sparse response entries of each active row to its diagonal."""
    tid = wp.tid()
    world = tid // max_constraints
    row = tid - world * max_constraints
    if row >= world_constraint_count[world]:
        return
    value = float(0.0)
    if sparse_row_dof[world, row, 0] >= 0:
        value += sparse_row_jy[world, row, 0] * sparse_row_jy[world, row, 1]
    if sparse_row_dof[world, row, 1] >= 0:
        value += sparse_row_jy[world, row, 2] * sparse_row_jy[world, row, 3]
    world_diag[world, row] += value


@wp.kernel
def apply_sparse_diagonal_contact_restitution(
    world_constraint_count: wp.array[int],
    max_constraints: int,
    world_phi: wp.array2d[float],
    world_row_type: wp.array2d[int],
    world_target_velocity: wp.array2d[float],
    world_row_rebound_velocity: wp.array2d[float],
    world_incident_velocity: wp.array[float],
    world_dof_indices: wp.array2d[int],
    dense_offsets: wp.array[int],
    dense_groups: wp.array[int],
    dense_dofs: int,
    dense_J: wp.array3d[float],
    sparse_row_dof: wp.array3d[int],
    sparse_row_jy: wp.array3d[float],
    dt: float,
    # in/out
    world_rhs: wp.array2d[float],
):
    """Replace the bias of an impacting contact by its rebound target, from the dense and sparse coordinates.

    The counterpart of :func:`apply_world_contact_restitution` for sparse-diagonal worlds.
    """
    tid = wp.tid()
    world = tid // max_constraints
    row = tid - world * max_constraints
    if row >= world_constraint_count[world] or world_row_type[world, row] != PGS_CONSTRAINT_TYPE_CONTACT:
        return
    rebound_velocity = world_row_rebound_velocity[world, row]
    if rebound_velocity <= 0.0:
        return
    relative_incident = float(0.0)
    dense_offset = dense_offsets[world]
    dense_group = dense_groups[world]
    for local_dof in range(dense_dofs):
        global_dof = world_dof_indices[world, dense_offset + local_dof]
        if global_dof >= 0:
            relative_incident += dense_J[dense_group, row, local_dof] * world_incident_velocity[global_dof]
    for sparse_slot in range(2):
        world_dof = sparse_row_dof[world, row, sparse_slot]
        if world_dof >= 0:
            global_dof = world_dof_indices[world, world_dof]
            if global_dof >= 0:
                relative_incident += sparse_row_jy[world, row, sparse_slot * 2] * world_incident_velocity[global_dof]
    target_vel = world_target_velocity[world, row]
    relative_incident -= target_vel
    if contact_restitution_fires(world_phi[world, row], relative_incident, dt):
        world_rhs[world, row] = -target_vel - rebound_velocity


@wp.kernel
def hinv_jt_par_row_contact_fallback(
    L_group: wp.array3d[float],
    J_group: wp.array3d[float],
    group_to_art: wp.array[int],
    art_to_world: wp.array[int],
    articulation_world_dof_offset: wp.array[int],
    world_constraint_count: wp.array[int],
    local_solve_owner: wp.array[int],
    world_row_rebound_velocity: wp.array2d[float],
    n_dofs: int,
    n_arts: int,
    write_world: int,
    Y_group: wp.array3d[float],
    J_world: wp.array3d[float],
    Y_world: wp.array3d[float],
):
    """Compute ``Y = H^-1 J^T`` only for worlds that the general sweep solves, one warp per articulation."""
    tid = wp.tid()
    group_index = tid // 32
    lane = tid % 32
    if group_index >= n_arts:
        return

    art = group_to_art[group_index]
    world = art_to_world[art]
    constraint_count = world_constraint_count[world]
    if local_solve_owner[world] != PGS_LOCAL_SOLVE_OWNER_GENERAL:
        # Local owners build their response in their fused solve. Only impact rows need a
        # world Jacobian, for the restitution target pass.
        if write_world != 0:
            dof_offset = articulation_world_dof_offset[art]
            constraint = lane
            while constraint < constraint_count:
                if world_row_rebound_velocity[world, constraint] > 0.0:
                    for i in range(n_dofs):
                        J_world[world, constraint, dof_offset + i] = J_group[group_index, constraint, i]
                constraint += 32
        return

    constraint = lane
    while constraint < constraint_count:
        for i in range(n_dofs):
            value = J_group[group_index, constraint, i]
            for k in range(i):
                value -= L_group[group_index, i, k] * Y_group[group_index, constraint, k]

            diagonal = L_group[group_index, i, i]
            if diagonal != 0.0:
                Y_group[group_index, constraint, i] = value / diagonal
            else:
                Y_group[group_index, constraint, i] = 0.0

        for reverse in range(n_dofs):
            i = n_dofs - 1 - reverse
            value = Y_group[group_index, constraint, i]
            for k in range(i + 1, n_dofs):
                value -= L_group[group_index, k, i] * Y_group[group_index, constraint, k]

            diagonal = L_group[group_index, i, i]
            if diagonal != 0.0:
                Y_group[group_index, constraint, i] = value / diagonal
            else:
                Y_group[group_index, constraint, i] = 0.0

        if write_world != 0:
            dof_offset = articulation_world_dof_offset[art]
            for i in range(n_dofs):
                J_world[world, constraint, dof_offset + i] = J_group[group_index, constraint, i]
                Y_world[world, constraint, dof_offset + i] = Y_group[group_index, constraint, i]
        constraint += 32


@wp.kernel
def classify_local_solve_worlds(
    world_constraint_count: wp.array[int],
    world_row_type: wp.array2d[int],
    mf_constraint_count: wp.array[int],
    mf_body_a: wp.array2d[int],
    mf_body_b: wp.array2d[int],
    mf_row_type: wp.array2d[int],
    body_to_articulation: wp.array[int],
    articulation_dof_count: wp.array[int],
    local_primary_articulation: wp.array[int],
    local_pair_articulation: wp.array[int],
    local_residual_pair_articulation: wp.array[int],
    local_max_constraints: int,
    local_residual_max_constraints: int,
    local_residual_mf_max_constraints: int,
    # outputs
    local_solve_owner: wp.array[int],
):
    """Assign each world's solver owner.

    A world whose dense rows are all internal (no contact rows) and fit the articulation's
    DOF count goes to the single-articulation solve; a world whose articulation also touches
    its one free body goes to the pair solve; the residual pair solve also takes that free
    body's own contact rows. Every other world with rows stays with the general sweep.
    """
    world = wp.tid()
    row_count = world_constraint_count[world]
    mf_count = mf_constraint_count[world]
    primary_articulation = local_primary_articulation[world]
    pair_articulation = local_pair_articulation[world]
    residual_pair_articulation = local_residual_pair_articulation[world]
    # A world without contact rows solves internal rows only.
    contact_rows = int(0)
    for row in range(row_count):
        row_type = world_row_type[world, row]
        if row_type == PGS_CONSTRAINT_TYPE_CONTACT or row_type == PGS_CONSTRAINT_TYPE_FRICTION:
            contact_rows += 1
    single_phase = contact_rows == 0

    local_mf = mf_count > 0 and mf_count <= local_residual_mf_max_constraints and residual_pair_articulation >= 0
    mf_row = int(0)
    while mf_row < mf_count and local_mf:
        body_a = mf_body_a[world, mf_row]
        body_b = mf_body_b[world, mf_row]
        if body_a >= 0 and body_to_articulation[body_a] != residual_pair_articulation:
            local_mf = False
        if body_b >= 0 and body_to_articulation[body_b] != residual_pair_articulation:
            local_mf = False
        # The residual loop does not implement the free-body velocity-limit law.
        if mf_row_type[world, mf_row] == PGS_CONSTRAINT_TYPE_JOINT_VELOCITY_LIMIT:
            local_mf = False
        mf_row += 1

    owner = PGS_LOCAL_SOLVE_OWNER_GENERAL
    single_row_capacity = int(0)
    if primary_articulation >= 0:
        single_row_capacity = wp.min(local_max_constraints, articulation_dof_count[primary_articulation])
    if row_count > 0 and mf_count == 0:
        if single_phase and row_count <= single_row_capacity:
            owner = PGS_LOCAL_SOLVE_OWNER_SINGLE
        elif not single_phase and row_count <= local_max_constraints and pair_articulation >= 0:
            owner = PGS_LOCAL_SOLVE_OWNER_PAIR
    if owner == PGS_LOCAL_SOLVE_OWNER_GENERAL and (
        row_count > 0
        and row_count <= local_residual_max_constraints
        and residual_pair_articulation >= 0
        and ((mf_count == 0 and not single_phase) or local_mf)
    ):
        owner = PGS_LOCAL_SOLVE_OWNER_PAIR_RESIDUAL
    local_solve_owner[world] = owner


@wp.kernel
def compact_local_pair_candidates(
    candidate_articulations: wp.array[int],
    candidate_secondary_articulations: wp.array[int],
    articulation_world: wp.array[int],
    local_solve_owner: wp.array[int],
    expected_owner: int,
    # outputs
    active_count: wp.array[int],
    active_articulations: wp.array[int],
    active_secondary_articulations: wp.array[int],
):
    """Compact the pair candidates whose world selected the given local owner."""
    candidate = wp.tid()
    articulation = candidate_articulations[candidate]
    world = articulation_world[articulation]
    if local_solve_owner[world] == expected_owner:
        active_index = wp.atomic_add(active_count, 0, 1)
        active_articulations[active_index] = articulation
        active_secondary_articulations[active_index] = candidate_secondary_articulations[candidate]


@wp.kernel
def clear_local_solve_diag(
    world_constraint_count: wp.array[int],
    local_solve_owner: wp.array[int],
    max_constraints: int,
    # output
    world_diag: wp.array2d[float],
):
    """Discard stale response diagonals of locally owned worlds."""
    tid = wp.tid()
    row = tid % max_constraints
    world = tid // max_constraints
    if local_solve_owner[world] != PGS_LOCAL_SOLVE_OWNER_GENERAL and row < world_constraint_count[world]:
        world_diag[world, row] = 0.0
