# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Warp kernels for SolverMuJoCo."""

from __future__ import annotations

from typing import Any

import warp as wp

from ...core.types import vec5
from ...geometry.heightfield_recovery import heightfield_recovery_speed
from ...geometry.inertia import _eig_inertia
from ...geometry.sdf_planar_recovery import (
    MeshRecoveryData,
    active_recovery_contact,
    has_recovery_contacts,
    recovery_step_depth,
)
from ...sim import BodyFlags, JointTargetMode, JointType, ShapeFrictionMode
from ...sim.articulation import eval_joint_motion
from ...sim.contacts import contact_surface_point, contact_surface_separation
from ...sim.enums import FRICTION_TORSIONAL_BIT
from .constants import (
    DEFAULT_LIMIT_SOLREF_DAMPRATIO,
    DEFAULT_LIMIT_SOLREF_TIMECONST,
    FLOAT64_EPS,
    HINGE_CONNECT_HALF_SPAN,
    MJ_MAXIMP,
    MJ_MINIMP,
    MJ_MINMU,
    SOLREF_MODE_FORCE_SPACE,
    SOLREF_MODE_MJCF_DEFAULT,
    SOLREF_MODE_RAW,
)
from .enums import EqType, _JointType


def _import_contact_force_fn():
    from mujoco_warp._src.support import contact_force_fn

    return contact_force_fn


# Custom vector types
vec10 = wp.types.vector(length=10, dtype=wp.float32)
vec12 = wp.types.vector(length=12, dtype=wp.float32)


# Utility functions
@wp.func
def safe_div(x: float, y: float) -> float:
    return x / wp.where(y != 0.0, y, FLOAT64_EPS)


@wp.func
def upper_tri_index(n: int, i: int, j: int) -> int:
    """Return the index of ``(i, j)``, ``i < j``, in MuJoCo Warp's ``nxn_pairid``."""
    return (i * (2 * n - i - 3)) // 2 + j - 1


@wp.func
def orthogonals(a: wp.vec3):
    y = wp.vec3(0.0, 1.0, 0.0)
    z = wp.vec3(0.0, 0.0, 1.0)
    b = wp.where((-0.5 < a[1]) and (a[1] < 0.5), y, z)
    b = b - a * wp.dot(a, b)
    b = wp.normalize(b)
    if wp.length(a) == 0.0:
        b = wp.vec3(0.0, 0.0, 0.0)
    c = wp.cross(a, b)

    return b, c


@wp.func
def make_frame(a: wp.vec3):
    a = wp.normalize(a)
    b, c = orthogonals(a)

    # fmt: off
    return wp.mat33(
    a.x, a.y, a.z,
    b.x, b.y, b.z,
    c.x, c.y, c.z
  )
    # fmt: on


@wp.func
def write_contact(
    # Data in:
    # In:
    dist_in: float,
    pos_in: wp.vec3,
    frame_in: wp.mat33,
    margin_in: float,
    condim_in: int,
    friction_in: vec5,
    solref_in: wp.vec2f,
    solreffriction_in: wp.vec2f,
    solimp_in: vec5,
    geoms_in: wp.vec2i,
    worldid_in: int,
    contact_id_in: int,
    # Data out:
    contact_dist_out: wp.array[float],
    contact_pos_out: wp.array[wp.vec3],
    contact_frame_out: wp.array[wp.mat33],
    contact_includemargin_out: wp.array[float],
    contact_friction_out: wp.array[vec5],
    contact_solref_out: wp.array[wp.vec2],
    contact_solreffriction_out: wp.array[wp.vec2],
    contact_solimp_out: wp.array[vec5],
    contact_dim_out: wp.array[int],
    contact_geom_out: wp.array[wp.vec2i],
    contact_efc_address_out: wp.array2d[int],
    contact_worldid_out: wp.array[int],
):
    # See function write_contact in mujoco_warp, file collision_primitive.py

    cid = contact_id_in
    contact_dist_out[cid] = dist_in
    contact_pos_out[cid] = pos_in
    contact_frame_out[cid] = frame_in
    contact_geom_out[cid] = geoms_in
    contact_worldid_out[cid] = worldid_in
    contact_includemargin_out[cid] = margin_in
    contact_dim_out[cid] = condim_in
    contact_friction_out[cid] = friction_in
    contact_solref_out[cid] = solref_in
    contact_solreffriction_out[cid] = solreffriction_in
    contact_solimp_out[cid] = solimp_in

    # initialize constraint address to -1 (max 10 elements; populated during constraint generation)
    for i in range(contact_efc_address_out.shape[1]):
        contact_efc_address_out[cid, i] = -1


@wp.func
def contact_params(
    geom_condim: wp.array[int],
    geom_priority: wp.array[int],
    geom_solref: wp.array2d[wp.vec2],
    geom_solimp: wp.array2d[vec5],
    friction_a: wp.vec3,
    friction_b: wp.vec3,
    geom_margin: wp.array2d[float],
    geom_gap: wp.array2d[float],
    geoms: wp.vec2i,
    worldid: int,
):
    # See function contact_params in mujoco_warp, file collision_core.py

    g1 = geoms[0]
    g2 = geoms[1]

    p1 = geom_priority[g1]
    p2 = geom_priority[g2]

    condim1 = geom_condim[g1]
    condim2 = geom_condim[g2]

    if p1 > p2:
        mix = 1.0
        condim = condim1
        resolved_friction = friction_a
    elif p2 > p1:
        mix = 0.0
        condim = condim2
        resolved_friction = friction_b
    else:
        # MuJoCo 4.1 averages equal-priority parameters (option solmix="average").
        mix = 0.5
        condim = wp.max(condim1, condim2)
        resolved_friction = wp.max(friction_a, friction_b)

    # Sum margins for consistency with thickness summing
    margin = geom_margin[worldid, g1] + geom_margin[worldid, g2]
    gap = geom_gap[worldid, g1] + geom_gap[worldid, g2]

    solref1 = geom_solref[worldid, g1]
    solref2 = geom_solref[worldid, g2]
    if p1 > p2:
        solref = solref1
    elif p2 > p1:
        solref = solref2
    elif solref1.x > 0.0 and solref2.x > 0.0:
        # Average standard (time constant, damping ratio) references.
        solref = mix * solref1 + (1.0 - mix) * solref2
    else:
        # Take the stiffer reference if either uses the direct (-stiffness, -damping) format.
        solref = wp.min(solref1, solref2)

    solreffriction = wp.vec2(0.0, 0.0)

    solimp = mix * geom_solimp[worldid, g1] + (1.0 - mix) * geom_solimp[worldid, g2]

    return margin, gap, condim, resolved_friction, solref, solreffriction, solimp, mix


@wp.func
def convert_solref(ke: float, kd: float, d_width: float, d_r: float) -> wp.vec2:
    """Convert from stiffness and damping to time constant and damp ratio
    based on d(r) and d(width)."""

    if ke > 0.0 and kd > 0.0:
        # ke = d(r) / (d_width^2 * timeconst^2 * dampratio^2)
        # kd = 2 / (d_width * timeconst)
        timeconst = 2.0 / (kd * d_width)
        dampratio = kd / 2.0 * wp.sqrt(d_r / ke)
    else:
        timeconst = DEFAULT_LIMIT_SOLREF_TIMECONST
        dampratio = DEFAULT_LIMIT_SOLREF_DAMPRATIO
    # see https://mujoco.readthedocs.io/en/latest/modeling.html#solver-parameters

    return wp.vec2(timeconst, dampratio)


@wp.func
def _normal_contact_gain_factor(
    invweight: float,
    impedance: float,
    friction: float,
    condim: int,
    impratio_invsqrt: float,
    is_elliptic: bool,
) -> float:
    """Scale normal force gains for MuJoCo's resting-contact regularization."""
    factor = invweight * (1.0 - impedance)
    if not is_elliptic and condim > 1:
        # Sum 2 * (condim - 1) pyramid edges, each with the same regularizer.
        mu2 = friction * friction
        factor *= mu2 * (1.0 + mu2) * impratio_invsqrt * impratio_invsqrt / float(condim - 1)
    return factor


@wp.func
def quat_wxyz_to_xyzw(q: wp.quat) -> wp.quat:
    """Convert a quaternion from MuJoCo wxyz storage to Warp xyzw format."""
    return wp.quat(q[1], q[2], q[3], q[0])


@wp.func
def quat_xyzw_to_wxyz(q: wp.quat) -> wp.quat:
    """Convert a Warp xyzw quaternion to MuJoCo wxyz storage order.

    The returned wp.quat is NOT valid for Warp math — it is a container
    for writing components to MuJoCo arrays.
    """
    return wp.quat(q[3], q[0], q[1], q[2])


@wp.func_native("""
auto rotate_f64 = [](float x, float y, float z, float w, float a, float b, float c) -> wp::vec3 {
    double ux = x, uy = y, uz = z, uw = w, va = a, vb = b, vc = c;
    double n = ux * ux + uy * uy + uz * uz + uw * uw;
    if (n == 0.0) return wp::vec3(a, b, c);  // no rotation instead of NaN
    double cx = uy * vc - uz * vb, cy = uz * va - ux * vc, cz = ux * vb - uy * va;
    double tx = uw * cx + (uy * cz - uz * cy), ty = uw * cy + (uz * cx - ux * cz), tz = uw * cz + (ux * cy - uy * cx);
    double s = 2.0 / n;
    return wp::vec3((float)(va + s * tx), (float)(vb + s * ty), (float)(vc + s * tz));
};
#if !defined(__CUDACC__)
return rotate_f64(x, y, z, w, a, b, c);
#else
// FP64 runs at a small fraction of the FP32 rate on most RTX GPUs. Carry each intermediate as an
// unevaluated (high, low) float32 pair instead, like cuda::fp32mp2 in CCCL: TwoSum (Knuth),
// Fast2Sum (Dekker) and an FMA product, with __fmul_rn so no product is fused into a later add.
struct ff { float h; float l; };
auto two_sum = [](float p, float q) -> ff { float s = p + q; float t = s - p; return ff{s, (p - (s - t)) + (q - t)}; };
auto fast_two_sum = [](float p, float q) -> ff { float s = p + q; return ff{s, q - (s - p)}; };
auto two_prod = [](float p, float q) -> ff { float m = __fmul_rn(p, q); return ff{m, fmaf(p, q, -m)}; };
auto add = [&](ff p, ff q) -> ff { ff s = two_sum(p.h, q.h); return fast_two_sum(s.h, s.l + (p.l + q.l)); };
auto sub = [&](ff p, ff q) -> ff { ff s = two_sum(p.h, -q.h); return fast_two_sum(s.h, s.l + (p.l - q.l)); };
auto mul = [&](ff p, float q) -> ff { ff m = two_prod(p.h, q); return fast_two_sum(m.h, m.l + p.l * q); };

// eps = |q|^2 - 1
ff ww = two_prod(w, w);
ff acc = two_sum(ww.h, -1.0f);
acc.l += ww.l;
acc = add(acc, two_prod(x, x));
acc = add(acc, two_prod(y, y));
acc = add(acc, two_prod(z, z));
float eps = acc.h + acc.l;
if (!(eps > -1.0e-4f && eps < 1.0e-4f)) return rotate_f64(x, y, z, w, a, b, c);
float k = eps * eps - eps;  // 1 / (1 + eps) - 1, up to eps^3

ff cx = sub(two_prod(y, c), two_prod(z, b));
ff cy = sub(two_prod(z, a), two_prod(x, c));
ff cz = sub(two_prod(x, b), two_prod(y, a));
ff tx = add(mul(cx, w), sub(mul(cz, y), mul(cy, z)));
ff ty = add(mul(cy, w), sub(mul(cx, z), mul(cz, x)));
ff tz = add(mul(cz, w), sub(mul(cy, x), mul(cx, y)));
ff rx = two_sum(a, 2.0f * tx.h);
ff ry = two_sum(b, 2.0f * ty.h);
ff rz = two_sum(c, 2.0f * tz.h);
return wp::vec3(
    rx.h + (rx.l + 2.0f * tx.l + 2.0f * k * tx.h),
    ry.h + (ry.l + 2.0f * ty.l + 2.0f * k * ty.h),
    rz.h + (rz.l + 2.0f * tz.l + 2.0f * k * tz.h));
#endif
""")
def _quat_rotate_exact(x: float, y: float, z: float, w: float, a: float, b: float, c: float) -> wp.vec3:
    """``v + 2 (w (u x v) + u x (u x v)) / |q|^2`` for ``q = (u, w) = (x, y, z, w)`` and ``v = (a, b, c)``."""
    ...


@wp.func
def quat_rotate_normalized(q: wp.quat, v: wp.vec3) -> wp.vec3:
    """Rotate ``v`` by ``q / |q|``, rounding only the result.

    ``wp.quat_rotate`` assumes ``|q| == 1`` and otherwise returns
    ``|q|^2 R v + (|q|^2 - 1) v``. Float32 quaternions miss unit norm by a
    positively biased ~1e-7, and float32 rounding inside the rotation repeats
    while the state changes slowly, so repeating the FREE/BALL frame changes
    on every :class:`SolverMuJoCo` step would scale velocities and
    anchor-relative positions geometrically.
    """
    if q[0] == 0.0 and q[1] == 0.0 and q[2] == 0.0 and q[3] == 1.0:
        return v
    return _quat_rotate_exact(q[0], q[1], q[2], q[3], v[0], v[1], v[2])


@wp.func
def quat_rotate_inv_normalized(q: wp.quat, v: wp.vec3) -> wp.vec3:
    """Rotate ``v`` by the inverse of ``q / |q|``; see :func:`quat_rotate_normalized`."""
    if q[0] == 0.0 and q[1] == 0.0 and q[2] == 0.0 and q[3] == 1.0:
        return v
    return _quat_rotate_exact(-q[0], -q[1], -q[2], q[3], v[0], v[1], v[2])


# Coupling kernels
@wp.func
def find_mujoco_body_from_newton_body(
    world: int,
    newton_body: int,
    mjc_body_to_newton: wp.array2d[wp.int32],
) -> int:
    mjc_body = int(-1)
    if world >= 0 and world < mjc_body_to_newton.shape[0]:
        for candidate in range(mjc_body_to_newton.shape[1]):
            if mjc_body_to_newton[world, candidate] == newton_body:
                mjc_body = candidate
    return mjc_body


@wp.kernel
def eval_mujoco_coupling_gravity_acceleration_kernel(
    gravity: wp.array[wp.vec3],
    body_world: wp.array[wp.int32],
    body_gravity_scale: wp.array[wp.float32],
    mjc_body_to_newton: wp.array2d[wp.int32],
    body_gravcomp: wp.array2d[float],
    option_world: int,
    gravity_enabled: int,
    gravcomp_enabled: int,
    out: wp.array[wp.vec3],
):
    body = wp.tid()
    gravity_world = int(-1)
    if body < body_world.shape[0]:
        gravity_world = body_world[body]

    mujoco_world = int(0)
    if body_gravcomp.shape[0] > 1:
        if gravity_world >= 0:
            mujoco_world = gravity_world
    else:
        # A single MuJoCo world applies one gravity to all its bodies; see update_model_properties_kernel.
        gravity_world = option_world

    g = wp.vec3(0.0, 0.0, 0.0)
    if gravity_world >= -1 and gravity_world < gravity.shape[0]:
        g = gravity[gravity_world]

    gravcomp = float(0.0)
    mjc_body = find_mujoco_body_from_newton_body(mujoco_world, body, mjc_body_to_newton)
    if gravcomp_enabled != 0 and mjc_body >= 0 and mjc_body < body_gravcomp.shape[1]:
        gravcomp = body_gravcomp[mujoco_world, mjc_body]

    # MuJoCo's gravcomp is already scaled, s * mujoco:gravcomp.
    out[body] = wp.where(gravity_enabled != 0, (body_gravity_scale[body] - gravcomp) * g, wp.vec3(0.0, 0.0, 0.0))


@wp.kernel
def eval_mujoco_coupling_effective_mass_kernel(
    endpoint_kind: wp.array[int],
    endpoint_index: wp.array[int],
    endpoint_local_pos: wp.array[wp.vec3],
    body_kind: int,
    particle_kind: int,
    body_mass: wp.array[float],
    particle_mass: wp.array[float],
    body_world: wp.array[int],
    mjc_body_to_newton: wp.array2d[wp.int32],
    body_invweight0: wp.array2d[wp.vec2],
    out: wp.array[float],
):
    tid = wp.tid()
    kind = endpoint_kind[tid]
    index = endpoint_index[tid]

    value = float(0.0)
    if kind == body_kind:
        if index >= 0 and index < body_mass.shape[0]:
            value = body_mass[index]

        if index >= 0:
            world = int(0)
            if body_invweight0.shape[0] > 1:
                if index < body_world.shape[0]:
                    world = body_world[index]
                else:
                    world = int(-1)
            mjc_body = find_mujoco_body_from_newton_body(world, index, mjc_body_to_newton)
            if (
                world >= 0
                and world < body_invweight0.shape[0]
                and mjc_body >= 0
                and mjc_body < body_invweight0.shape[1]
            ):
                invweight = body_invweight0[world, mjc_body]
                inv_mass = invweight[0]
                inv_rot = invweight[1]
                r = endpoint_local_pos[tid]
                inv_eff = inv_mass + (2.0 / 3.0) * inv_rot * wp.dot(r, r)
                if inv_eff > 0.0:
                    value = 1.0 / inv_eff
    elif kind == particle_kind:
        if index >= 0 and index < particle_mass.shape[0]:
            value = particle_mass[index]

    out[tid] = value


@wp.kernel
def eval_mujoco_coupling_effective_mass_block_kernel(
    endpoint_kind: wp.array[int],
    endpoint_index: wp.array[int],
    endpoint_local_pos: wp.array[wp.vec3],
    body_kind: int,
    particle_kind: int,
    body_mass: wp.array[float],
    body_inertia: wp.array[wp.mat33],
    particle_mass: wp.array[float],
    body_world: wp.array[int],
    mjc_body_to_newton: wp.array2d[wp.int32],
    body_invweight0: wp.array2d[wp.vec2],
    out_mass: wp.array[float],
    out_inertia: wp.array[wp.mat33],
):
    tid = wp.tid()
    kind = endpoint_kind[tid]
    index = endpoint_index[tid]

    mass = float(0.0)
    inertia = wp.mat33(0.0)
    if kind == body_kind:
        if index >= 0 and index < body_mass.shape[0]:
            mass = body_mass[index]
        if index >= 0 and index < body_inertia.shape[0]:
            inertia = body_inertia[index]

        if index >= 0:
            world = int(0)
            if body_invweight0.shape[0] > 1:
                if index < body_world.shape[0]:
                    world = body_world[index]
                else:
                    world = int(-1)
            mjc_body = find_mujoco_body_from_newton_body(world, index, mjc_body_to_newton)
            if (
                world >= 0
                and world < body_invweight0.shape[0]
                and mjc_body >= 0
                and mjc_body < body_invweight0.shape[1]
            ):
                invweight = body_invweight0[world, mjc_body]
                inv_mass = invweight[0]
                inv_rot = invweight[1]
                r = endpoint_local_pos[tid]
                inv_eff = inv_mass + (2.0 / 3.0) * inv_rot * wp.dot(r, r)
                if inv_eff > 0.0:
                    mass = 1.0 / inv_eff

                determinant = wp.determinant(inertia)
                if inv_rot > 0.0 and wp.abs(determinant) > 1.0e-30:
                    # Fit MuJoCo's mean angular compliance without reducing free-body inertia.
                    free_inv_rot = wp.trace(wp.inverse(inertia)) / 3.0
                    inertia = inertia * wp.max(free_inv_rot / inv_rot, 1.0)
                elif index >= 0 and index < body_mass.shape[0] and body_mass[index] > 0.0:
                    inertia = inertia * wp.max(mass / body_mass[index], 1.0)
    elif kind == particle_kind:
        if index >= 0 and index < particle_mass.shape[0]:
            mass = particle_mass[index]

    out_mass[tid] = mass
    out_inertia[tid] = inertia


@wp.struct
class ConvertedContactSet:
    """Contact set and timestep of the last contact conversion.

    Tracked only while the hydroelastic patch response is enabled.
    """

    buffer_id: wp.int64
    """Identity of the converted :class:`~newton.Contacts` buffer."""
    generation: wp.int32
    """Contact generation of that buffer."""
    timestep: float
    """Timestep [s] of the converted contact parameters."""


@wp.func
def _contact_conversion_mode(
    generation: int,
    last_generation: int,
    contact_buffer_id: wp.int64,
    converted_set: wp.array[ConvertedContactSet],
    timestep: float,
    recovery: MeshRecoveryData,
    compact_stale: bool,
):
    """Return whether to convert every contact field and whether the contact set is new."""
    # An expired recovery row must release its slot even when the detection
    # generation is held. Actuators also consume the packed table directly.
    full = generation != last_generation or (compact_stale and has_recovery_contacts(recovery, generation))
    new_set = False
    if converted_set:
        last = converted_set[0]
        new_set = last.buffer_id != contact_buffer_id or last.generation != generation
        # Pressure contact parameters depend on the timestep.
        full = full or new_set or last.timestep != timestep
    return full, new_set


@wp.func
def _hydroelastic_solref(stiffness: float, damping: float, invweight: float, timestep: float, is_discrete: bool):
    """Map an implicit spring-damper through native MuJoCo contact parameters."""
    damping = wp.max(damping, 0.0)
    imp = float(MJ_MINIMP)
    # Discrete integration already makes the spring and damper implicit.
    if not is_discrete:
        damping += timestep * stiffness
        scaled_weight = invweight * timestep * damping
        # Reciprocal form avoids inf / inf for very stiff contacts.
        imp = wp.clamp(1.0 / (1.0 + 1.0 / wp.max(scaled_weight, FLOAT64_EPS)), MJ_MINIMP, MJ_MAXIMP)
    factor = invweight * (1.0 - imp)
    if not is_discrete:
        # Do not amplify the reference acceleration at the upper impedance bound.
        factor = wp.min(factor, imp / (timestep * damping))
    return wp.vec2(-stiffness * factor, -damping * factor), vec5(imp, imp, 0.001, 1.0, 0.5)


@wp.func
def _recovery_solref(thickness: float, depth: float, dt: float, solimp: vec5) -> wp.vec2:
    """Limit the positional recovery target independently of the contact distance."""
    imp_max = wp.clamp(solimp[1], 0.0001, 0.9999)
    target_speed = recovery_step_depth(thickness, depth) / dt
    damping = 1.0 / dt
    stiffness = damping * target_speed / depth * imp_max
    return wp.vec2(-stiffness, -damping * imp_max)


@wp.func
def _limit_heightfield_solref(
    solref: wp.vec2, solimp: vec5, depth: float, speed: float, dt: float, refsafe: bool
) -> wp.vec2:
    """Cap penetration recovery by reducing stiffness while retaining contact damping."""
    if depth <= 0.0 or not wp.isfinite(speed):
        return solref
    stiffness = -solref[0]
    damping = -solref[1]
    if solref[0] > 0.0:
        timeconst = solref[0]
        if refsafe:
            timeconst = wp.max(timeconst, 2.0 * dt)
        stiffness = 1.0 / (timeconst * timeconst * solref[1] * solref[1])
        damping = 2.0 / timeconst
    imp_max = wp.clamp(solimp[1], 0.0001, 0.9999)
    # MuJoCo scales stiffness by 1/dmax^2 and damping by 1/dmax.
    # Bound their ratio times depth, the spring-damper's separating speed.
    bound = damping * speed * imp_max / depth
    if stiffness <= bound:
        return solref
    if damping <= 0.0:
        damping = imp_max / dt
    return wp.vec2(-wp.min(stiffness, damping * speed * imp_max / depth), -damping)


@wp.func
def kinematic_point_velocity(
    body_rootid: wp.array[int],
    body_mocapid: wp.array[int],
    mocap_pos: wp.array2d[wp.vec3],
    mocap_twist: wp.array2d[wp.spatial_vector],
    worldid: int,
    mj_body: int,
    point: wp.vec3,
):
    """Velocity at ``point`` and angular velocity that the mocap root above ``mj_body`` prescribes."""
    mocap = body_mocapid[body_rootid[mj_body]]
    if mocap < 0:
        return wp.vec3(0.0), wp.vec3(0.0)
    twist = mocap_twist[worldid, mocap]
    angular = wp.spatial_bottom(twist)
    return wp.spatial_top(twist) + wp.cross(angular, point - mocap_pos[worldid, mocap]), angular


@wp.func
def kinematic_surface_velocity(
    geom_bodyid: wp.array[int],
    body_rootid: wp.array[int],
    body_mocapid: wp.array[int],
    mocap_pos: wp.array2d[wp.vec3],
    mocap_twist: wp.array2d[wp.spatial_vector],
    worldid: int,
    geoms: wp.vec2i,
    point: wp.vec3,
):
    """Velocity and angular velocity of the second geom relative to the first from their mocap roots."""
    linear_a, angular_a = kinematic_point_velocity(
        body_rootid, body_mocapid, mocap_pos, mocap_twist, worldid, geom_bodyid[geoms[0]], point
    )
    linear_b, angular_b = kinematic_point_velocity(
        body_rootid, body_mocapid, mocap_pos, mocap_twist, worldid, geom_bodyid[geoms[1]], point
    )
    return linear_b - linear_a, angular_b - angular_a


# Kernel functions
# fast math only approximates div/sqrt here; keep transcendentals out of this kernel
@wp.kernel(module="unique", module_options={"fast_math": True})
def convert_newton_contacts_to_mjwarp_kernel(
    body_q: wp.array[wp.transform],
    shape_body: wp.array[int],
    shape_types: wp.array[int],
    body_flags: wp.array[int],
    # Model:
    geom_bodyid: wp.array[int],
    body_weldid: wp.array[int],
    body_dofnum: wp.array[int],
    body_invweight0: wp.array2d[wp.vec2],
    geom_condim: wp.array[int],
    geom_priority: wp.array[int],
    geom_solref: wp.array2d[wp.vec2],
    geom_solimp: wp.array2d[vec5],
    geom_friction: wp.array2d[wp.vec3],
    geom_margin: wp.array2d[float],
    geom_gap: wp.array2d[float],
    nxn_pairid: wp.array[wp.vec2i],
    pair_dim: wp.array[int],
    pair_solref: wp.array2d[wp.vec2],
    pair_solreffriction: wp.array2d[wp.vec2],
    pair_solimp: wp.array2d[vec5],
    pair_margin: wp.array2d[float],
    pair_friction: wp.array2d[vec5],
    # Newton shape-material force-space inputs (issue #2009)
    shape_material_ke: wp.array[float],
    shape_material_kd: wp.array[float],
    shape_mjc_solref_mode: wp.array[wp.int32],
    shape_material_friction_mode: wp.array[wp.int32],
    # Newton contacts
    rigid_contact_count: wp.array[wp.int32],
    rigid_contact_shape0: wp.array[wp.int32],
    rigid_contact_shape1: wp.array[wp.int32],
    rigid_contact_point0: wp.array[wp.vec3],
    rigid_contact_point1: wp.array[wp.vec3],
    rigid_contact_normal: wp.array[wp.vec3],
    rigid_contact_offset0: wp.array[wp.vec3],
    rigid_contact_offset1: wp.array[wp.vec3],
    rigid_contact_margin0: wp.array[wp.float32],
    rigid_contact_margin1: wp.array[wp.float32],
    rigid_contact_stiffness: wp.array[wp.float32],
    rigid_contact_damping: wp.array[wp.float32],
    rigid_contact_friction: wp.array[wp.float32],
    rigid_contact_surface_velocity: wp.array[wp.vec3],
    shape_margin: wp.array[float],
    shape_material_kf: wp.array[float],
    opt_impratio_invsqrt: wp.array[float],
    is_elliptic: bool,
    bodies_per_world: int,
    newton_shape_to_mjc_geom: wp.array[wp.int32],
    # Mujoco warp contacts
    naconmax: int,
    nacon_out: wp.array[int],
    contact_dist_out: wp.array[float],
    contact_pos_out: wp.array[wp.vec3],
    contact_frame_out: wp.array[wp.mat33],
    contact_includemargin_out: wp.array[float],
    contact_friction_out: wp.array[vec5],
    contact_solref_out: wp.array[wp.vec2],
    contact_solreffriction_out: wp.array[wp.vec2],
    contact_solimp_out: wp.array[vec5],
    contact_dim_out: wp.array[int],
    contact_geom_out: wp.array[wp.vec2i],
    contact_efc_address_out: wp.array2d[int],
    contact_worldid_out: wp.array[int],
    contact_type_out: wp.array[int],
    constraint_contact_type: int,
    contact_surfacevel_out: wp.array[wp.vec3],
    # Mocap roots whose velocity contacts must see
    body_rootid: wp.array[int],
    body_mocapid: wp.array[int],
    mocap_pos: wp.array2d[wp.vec3],
    mocap_twist: wp.array2d[wp.spatial_vector],
    # Fast-path generation tracking
    contact_generation: wp.array[wp.int32],
    last_contact_generation: wp.array[wp.int32],
    tid_to_cid: wp.array[wp.int32],
    unlimited_solref: wp.array[wp.vec2],
    contact_buffer_id: wp.int64,
    converted_set: wp.array[ConvertedContactSet],
    hydroelastic_shape_enabled: wp.array[bool],
    hydroelastic_pressure: wp.array[bool],
    is_discrete: bool,
    recovery: MeshRecoveryData,
    world_timestep: wp.array[float],
    refsafe: bool,
    compact_stale: bool,
):
    # nacon_out is scratch storage, initialized to zero by the solver and
    # reset by _sync_nacon_count after each pass.
    #
    # When the contact set hasn't changed since the last full pass
    # (see _contact_conversion_mode), the kernel takes a
    # fast path that only recomputes the body-q-dependent fields (dist, pos)
    # and resets efc_address.  All other MJWarp contact fields (frame,
    # friction, solref, solimp, condim, geom, worldid, includemargin) are
    # still valid from the previous full pass.

    tid = wp.tid()

    count = rigid_contact_count[0]
    if tid >= count:
        return

    gen = contact_generation[0]
    # step() sets one timestep for every world.
    needs_full, new_contact_set = _contact_conversion_mode(
        gen,
        last_contact_generation[0],
        contact_buffer_id,
        converted_set,
        world_timestep[0],
        recovery,
        compact_stale,
    )

    if needs_full:
        # ── FULL PATH ────────────────────────────────────────────────────
        # Runs when _contact_conversion_mode asks for it, normally on the first
        # substep after collision detection.  Records the tid→cid mapping.

        if new_contact_set:
            # A row that is skipped below stays an ordinary contact while this set is held.
            hydroelastic_pressure[tid] = False

        if tid == 0 and not compact_stale and count > naconmax:
            wp.printf(
                "Number of Newton contacts (%d) exceeded MJWarp limit (%d). Increase nconmax.\n",
                count,
                naconmax,
            )

        shape_a = rigid_contact_shape0[tid]
        shape_b = rigid_contact_shape1[tid]

        if shape_a < 0 or shape_b < 0:
            tid_to_cid[tid] = -1
            return

        geom_a = newton_shape_to_mjc_geom[shape_a]
        geom_b = newton_shape_to_mjc_geom[shape_b]

        body_a = shape_body[shape_a]
        body_b = shape_body[shape_b]

        mj_body_a = geom_bodyid[geom_a]
        mj_body_b = geom_bodyid[geom_b]

        # Skip pairs where both sides are immovable; MuJoCo produces degenerate efc_D for them.
        # Immovable means the weld group has no dofs (welded to the worldbody, or mocap, which is
        # how Newton represents fixed roots) or BodyFlags.KINEMATIC. `body < 0` guards body_flags.
        a_dofless = body_dofnum[body_weldid[mj_body_a]] == 0
        b_dofless = body_dofnum[body_weldid[mj_body_b]] == 0
        a_immovable = body_a < 0 or (body_flags[body_a] & BodyFlags.KINEMATIC) != 0 or a_dofless
        b_immovable = body_b < 0 or (body_flags[body_b] & BodyFlags.KINEMATIC) != 0 or b_dofless

        if a_immovable and b_immovable:
            tid_to_cid[tid] = -1
            return

        X_wb_a = wp.transform_identity()
        X_wb_b = wp.transform_identity()
        if body_a >= 0:
            X_wb_a = body_q[body_a]
        if body_b >= 0:
            X_wb_b = body_q[body_b]

        recovery_slot = active_recovery_contact(
            recovery,
            gen,
            shape_a,
            shape_b,
            X_wb_a,
            X_wb_b,
            rigid_contact_normal[tid],
        )

        if compact_stale and recovery_slot < -1:
            tid_to_cid[tid] = -1
            return

        # Strip artificial shape margins from Newton offsets before computing MuJoCo's geometry-surface anchor.
        offset_scale_a = safe_div(rigid_contact_margin0[tid] - shape_margin[shape_a], rigid_contact_margin0[tid])
        offset_scale_b = safe_div(rigid_contact_margin1[tid] - shape_margin[shape_b], rigid_contact_margin1[tid])
        offset_a = rigid_contact_offset0[tid] * offset_scale_a
        offset_b = rigid_contact_offset1[tid] * offset_scale_b

        bx_a = wp.transform_point(X_wb_a, rigid_contact_point0[tid])
        bx_b = wp.transform_point(X_wb_b, rigid_contact_point1[tid])
        point_a = contact_surface_point(X_wb_a, rigid_contact_point0[tid], offset_a)
        point_b = contact_surface_point(X_wb_b, rigid_contact_point1[tid], offset_b)

        n = rigid_contact_normal[tid]
        # rigid_contact_margin includes shape_margin; MuJoCo handles it explicitly, subtract to recover radius_eff.
        dist = contact_surface_separation(
            bx_a,
            bx_b,
            n,
            rigid_contact_margin0[tid] - shape_margin[shape_a],
            rigid_contact_margin1[tid] - shape_margin[shape_b],
        )
        pos = 0.5 * (point_a + point_b)

        frame = make_frame(n)

        geoms = wp.vec2i(geom_a, geom_b)

        worldid = body_a // bodies_per_world
        if body_a < 0:
            worldid = body_b // bodies_per_world

        pairid = int(-1)
        if nxn_pairid and geom_a != geom_b:
            ngeom = geom_condim.shape[0]
            pairid = nxn_pairid[upper_tri_index(ngeom, wp.min(geom_a, geom_b), wp.max(geom_a, geom_b))][0]

        friction_a = geom_friction[worldid, geom_a]
        friction_b = geom_friction[worldid, geom_b]
        friction_mode_a = int(ShapeFrictionMode.NONE)
        friction_mode_b = int(ShapeFrictionMode.NONE)
        if shape_material_friction_mode:
            friction_mode_a = shape_material_friction_mode[shape_a]
            friction_mode_b = shape_material_friction_mode[shape_b]
            # Rolling-only geoms store the floor for their disabled torsional row. Restore
            # zero before mixing so the placeholder is distinct from positive friction.
            if friction_mode_a == int(ShapeFrictionMode.SLIDING_ROLLING):
                friction_a[1] = 0.0
            if friction_mode_b == int(ShapeFrictionMode.SLIDING_ROLLING):
                friction_b[1] = 0.0

        margin, _gap, condim, resolved_friction, solref, solreffriction, solimp, mix = contact_params(
            geom_condim,
            geom_priority,
            geom_solref,
            geom_solimp,
            friction_a,
            friction_b,
            geom_margin,
            geom_gap,
            geoms,
            worldid,
        )

        if pairid >= 0:
            pair_world = worldid % pair_solref.shape[0]
            margin = pair_margin[pair_world, pairid]
            solref = pair_solref[pair_world, pairid]
            solreffriction = pair_solreffriction[pair_world, pairid]
            solimp = pair_solimp[pair_world, pairid]

        is_pressure = False
        if hydroelastic_shape_enabled:
            if new_contact_set:
                # A speculative row carries an activation stiffness, not a pressure stiffness, and
                # keeps it after it closes. Classify each row once, when its set is first converted.
                hydroelastic_pressure[tid] = (
                    hydroelastic_shape_enabled[shape_a] and hydroelastic_shape_enabled[shape_b] and dist < margin
                )
            is_pressure = hydroelastic_pressure[tid]

        # Only SLIDING_ROLLING shapes give condim 6 to a contact in which no shape enables torsional friction.
        if shape_material_friction_mode and condim == 6:
            if ((friction_mode_a | friction_mode_b) & FRICTION_TORSIONAL_BIT) == 0:
                resolved_friction[1] = 0.0

        friction_scale = 1.0
        if rigid_contact_stiffness:
            scale_override = rigid_contact_friction[tid]
            if scale_override > 0.0:
                friction_scale = scale_override
        sliding = wp.max(MJ_MINMU, resolved_friction[0]) * friction_scale
        if not is_elliptic and condim > 1:
            sliding = wp.max(MJ_MINMU, sliding)
        torsional = wp.max(MJ_MINMU, resolved_friction[1])
        rolling = wp.max(MJ_MINMU, resolved_friction[2])
        friction = vec5(sliding, sliding, torsional, rolling, rolling)

        # Drop only trailing rows using the unclamped coefficients. Positive rolling
        # needs condim 6 even without torsion. The pyramid gain uses the final condim.
        if condim == 6 and resolved_friction[2] <= 0.0:
            condim = 4
        if condim == 4 and resolved_friction[1] <= 0.0:
            condim = 3
        if condim == 3 and resolved_friction[0] * friction_scale <= 0.0:
            condim = 1
        if pairid >= 0:
            # Explicit pairs keep their authored friction and condim, as in MuJoCo.
            condim = pair_dim[pairid]
            friction = wp.max(pair_friction[worldid % pair_friction.shape[0], pairid], vec5(MJ_MINMU))
            friction[0] = friction[0] * friction_scale
            friction[1] = friction[1] * friction_scale
            if not is_elliptic and condim > 1:
                friction[0] = wp.max(MJ_MINMU, friction[0])
                friction[1] = wp.max(MJ_MINMU, friction[1])
        elif shape_material_kf and is_elliptic:
            kf1 = shape_material_kf[shape_a]
            kf2 = shape_material_kf[shape_b]
            kf = mix * kf1 + (1.0 - mix) * kf2
            if kf > 0.0:
                invw = body_invweight0[worldid, mj_body_a][0] + body_invweight0[worldid, mj_body_b][0]
                ir = opt_impratio_invsqrt[worldid % opt_impratio_invsqrt.shape[0]]
                imp = solimp[1]
                denom = kf * invw * ((1.0 - imp) * ir * ir + imp)
                if denom > 0.0 and wp.isfinite(denom):
                    timeconst = 2.0 / denom
                    if wp.isfinite(timeconst):
                        solreffriction = wp.vec2(timeconst, 1.0)
            elif kf == 0.0:
                # A zero gain omits sliding, torsional, and rolling rows.
                condim = 1

        # FORCE_SPACE per-contact override: bypass contact_params' per-geom
        # solref averaging and recompute the solref from the combined
        # two-body factor. See docs/solvers/mujoco.rst > "Shape-material
        # contact stiffness and damping" for the mechanism.
        if pairid < 0 and shape_mjc_solref_mode:
            mode_a = shape_mjc_solref_mode[shape_a]
            mode_b = shape_mjc_solref_mode[shape_b]
            if mode_a == SOLREF_MODE_FORCE_SPACE and mode_b == SOLREF_MODE_FORCE_SPACE:
                ke_a = shape_material_ke[shape_a]
                kd_a = shape_material_kd[shape_a]
                ke_b = shape_material_ke[shape_b]
                kd_b = shape_material_kd[shape_b]
                # Reuse mix from contact_params so heterogeneous materials
                # combine consistently with friction/solimp.
                ke = mix * ke_a + (1.0 - mix) * ke_b
                kd = mix * kd_a + (1.0 - mix) * kd_b
                invw_a = float(0.0)
                invw_b = float(0.0)
                if body_a >= 0:
                    invw_a = body_invweight0[worldid, mj_body_a][0]
                if body_b >= 0:
                    invw_b = body_invweight0[worldid, mj_body_b][0]
                m_inv = invw_a + invw_b
                dmax = solimp[1]
                if m_inv > 0.0 and dmax < 1.0:
                    gain = _normal_contact_gain_factor(
                        1.0,
                        dmax,
                        friction[0],
                        condim,
                        opt_impratio_invsqrt[worldid % opt_impratio_invsqrt.shape[0]],
                        is_elliptic,
                    )
                    critical_timeconst = 1.0 / wp.sqrt(wp.max(ke * m_inv * gain, FLOAT64_EPS))
                    # Compensate the single-contact damping ratio for impedance's added inertia.
                    scaled_damping = wp.max(kd * m_inv * wp.sqrt(gain * (dmax + gain)), FLOAT64_EPS)
                    timeconst = 2.0 / scaled_damping
                    if refsafe and timeconst < critical_timeconst:
                        dt = world_timestep[worldid % world_timestep.shape[0]]
                        timeconst = wp.min(wp.max(timeconst, 2.0 * dt), critical_timeconst)
                    solref = wp.vec2(timeconst, critical_timeconst / timeconst)

        # Convert Newton per-contact stiffness/damping to MuJoCo solref
        # (timeconst, dampratio). Per-contact overrides take precedence over
        # the shape-material force-space override above. solimp is set to
        # approximate a linear force-displacement relationship at rest,
        # compensating for impedance scaling. See
        # https://mujoco.readthedocs.io/en/latest/modeling.html#solver-parameters
        if rigid_contact_stiffness:
            contact_ke = rigid_contact_stiffness[tid]
            invweight = body_invweight0[worldid, mj_body_a][0] + body_invweight0[worldid, mj_body_b][0]
            if is_pressure and contact_ke > 0.0 and invweight > 0.0:
                h = world_timestep[worldid % world_timestep.shape[0]]
                solref, solimp = _hydroelastic_solref(contact_ke, rigid_contact_damping[tid], invweight, h, is_discrete)
                if condim > 1:
                    # Match normal damping even when impedance reaches its lower bound.
                    rate = -solref[1] / solimp[1]
                    if is_discrete:
                        # Compensate discrete's b / (1 + h*b), to the impedance-floor accuracy.
                        rate = 1.0 / (h * MJ_MINIMP)
                    solreffriction = wp.vec2(0.0, -rate * solimp[1])
            elif contact_ke > 0.0 and invweight > 0.0 and solimp[1] < 1.0:
                imp = solimp[1]
                factor = _normal_contact_gain_factor(
                    invweight,
                    imp,
                    friction[0],
                    condim,
                    opt_impratio_invsqrt[worldid % opt_impratio_invsqrt.shape[0]],
                    is_elliptic,
                )
                solimp = vec5(imp, imp, 0.001, 1.0, 0.5)
                contact_ke = wp.max(contact_ke * factor, FLOAT64_EPS)
                kd = rigid_contact_damping[tid]
                critical_timeconst = wp.sqrt(1.0 / contact_ke)
                timeconst = critical_timeconst
                if kd > 0.0:
                    timeconst = 2.0 / wp.max(kd * factor, FLOAT64_EPS)
                    if refsafe and timeconst < critical_timeconst:
                        # Keep the stiffness; cap overdamped damping at the refsafe floor.
                        dt = world_timestep[worldid % world_timestep.shape[0]]
                        timeconst = wp.min(wp.max(timeconst, 2.0 * dt), critical_timeconst)
                dampratio = critical_timeconst / timeconst
                solref = wp.vec2(timeconst, dampratio)

        if recovery_slot >= 0 and dist < margin:
            dt = world_timestep[worldid % world_timestep.shape[0]]
            solref = _recovery_solref(recovery.contacts[recovery_slot].thickness, margin - dist, dt, solimp)

        # Reused contacts limit this value again at their new depth; limiting
        # their own limited output could only ever lower the stiffness.
        unlimited_solref[tid] = solref
        solref = _limit_heightfield_solref(
            solref,
            solimp,
            margin - dist,
            heightfield_recovery_speed(shape_types, shape_a, shape_b),
            world_timestep[worldid % world_timestep.shape[0]],
            refsafe and not is_discrete,
        )

        cid = wp.atomic_add(nacon_out, 0, 1)
        if cid >= naconmax:
            tid_to_cid[tid] = -1
            return

        tid_to_cid[tid] = cid
        # Keep a stable compacted slot for a held certificate. Its validity
        # can change at each predictor pose without moving ordinary rows.
        contact_type_out[cid] = 0 if recovery_slot < -1 else constraint_contact_type

        write_contact(
            dist_in=dist,
            pos_in=pos,
            frame_in=frame,
            margin_in=margin,
            condim_in=condim,
            friction_in=friction,
            solref_in=solref,
            solreffriction_in=solreffriction,
            solimp_in=solimp,
            geoms_in=geoms,
            worldid_in=worldid,
            contact_id_in=cid,
            contact_dist_out=contact_dist_out,
            contact_pos_out=contact_pos_out,
            contact_frame_out=contact_frame_out,
            contact_includemargin_out=contact_includemargin_out,
            contact_friction_out=contact_friction_out,
            contact_solref_out=contact_solref_out,
            contact_solreffriction_out=contact_solreffriction_out,
            contact_solimp_out=contact_solimp_out,
            contact_dim_out=contact_dim_out,
            contact_geom_out=contact_geom_out,
            contact_efc_address_out=contact_efc_address_out,
            contact_worldid_out=contact_worldid_out,
        )

        if rigid_contact_surface_velocity or mocap_twist:
            # Newton contacts carry a linear surface velocity only; mocap roots add their twist.
            velocity = wp.vec3(0.0)
            spin = wp.vec3(0.0)
            if rigid_contact_surface_velocity:
                velocity = rigid_contact_surface_velocity[tid]
            if mocap_twist:
                linear, spin = kinematic_surface_velocity(
                    geom_bodyid, body_rootid, body_mocapid, mocap_pos, mocap_twist, worldid, geoms, pos
                )
                velocity += linear
            contact_surfacevel_out[cid] = wp.vec3(
                wp.dot(frame[1], velocity), wp.dot(frame[2], velocity), wp.dot(frame[0], spin)
            )
    else:
        # ── FAST PATH ────────────────────────────────────────────────────
        # Subsequent substeps with the same contact set.  Only dist, pos,
        # and efc_address need updating; all other MJWarp fields are still
        # valid from the full pass.
        #
        # NOTE: rigid_contact_normal is computed once by the narrow phase
        # and is invariant across substeps.  The fast path is only correct
        # when collide() has not been called since the last full pass.

        cid = tid_to_cid[tid]
        # Defensive bounds check: a stale tid_to_cid (e.g. cached from a
        # previous mjw_data with larger naconmax) could otherwise produce
        # out-of-bounds writes that corrupt the GPU allocator state.
        if cid < 0 or cid >= naconmax:
            return

        shape_a = rigid_contact_shape0[tid]
        shape_b = rigid_contact_shape1[tid]
        if shape_a < 0 or shape_b < 0:
            return
        body_a = shape_body[shape_a]
        body_b = shape_body[shape_b]

        X_wb_a = wp.transform_identity()
        X_wb_b = wp.transform_identity()
        if body_a >= 0:
            X_wb_a = body_q[body_a]
        if body_b >= 0:
            X_wb_b = body_q[body_b]

        offset_scale_a = safe_div(rigid_contact_margin0[tid] - shape_margin[shape_a], rigid_contact_margin0[tid])
        offset_scale_b = safe_div(rigid_contact_margin1[tid] - shape_margin[shape_b], rigid_contact_margin1[tid])
        offset_a = rigid_contact_offset0[tid] * offset_scale_a
        offset_b = rigid_contact_offset1[tid] * offset_scale_b

        bx_a = wp.transform_point(X_wb_a, rigid_contact_point0[tid])
        bx_b = wp.transform_point(X_wb_b, rigid_contact_point1[tid])
        point_a = contact_surface_point(X_wb_a, rigid_contact_point0[tid], offset_a)
        point_b = contact_surface_point(X_wb_b, rigid_contact_point1[tid], offset_b)

        n = rigid_contact_normal[tid]
        # rigid_contact_margin includes shape_margin; MuJoCo handles it explicitly, subtract to recover radius_eff.
        dist = contact_surface_separation(
            bx_a,
            bx_b,
            n,
            rigid_contact_margin0[tid] - shape_margin[shape_a],
            rigid_contact_margin1[tid] - shape_margin[shape_b],
        )
        contact_dist_out[cid] = dist
        pos = 0.5 * (point_a + point_b)
        contact_pos_out[cid] = pos
        if mocap_twist:
            # The twist and the contact point change between substeps.
            velocity, spin = kinematic_surface_velocity(
                geom_bodyid,
                body_rootid,
                body_mocapid,
                mocap_pos,
                mocap_twist,
                contact_worldid_out[cid],
                contact_geom_out[cid],
                pos,
            )
            if rigid_contact_surface_velocity:
                velocity += rigid_contact_surface_velocity[tid]
            frame = contact_frame_out[cid]
            contact_surfacevel_out[cid] = wp.vec3(
                wp.dot(frame[1], velocity), wp.dot(frame[2], velocity), wp.dot(frame[0], spin)
            )
        speed = heightfield_recovery_speed(shape_types, shape_a, shape_b)
        depth = contact_includemargin_out[cid] - dist
        if wp.isfinite(speed):
            world = contact_worldid_out[cid]
            dt = world_timestep[world % world_timestep.shape[0]]
            contact_solref_out[cid] = _limit_heightfield_solref(
                unlimited_solref[tid], contact_solimp_out[cid], depth, speed, dt, refsafe and not is_discrete
            )
        if recovery.keys.shape[0]:
            slot = active_recovery_contact(recovery, gen, shape_a, shape_b, X_wb_a, X_wb_b, n)
            if slot != -1:
                contact_type_out[cid] = constraint_contact_type if slot >= 0 else 0
                depth = contact_includemargin_out[cid] - dist
                if slot >= 0 and depth > 0.0:
                    world = contact_worldid_out[cid]
                    dt = world_timestep[world % world_timestep.shape[0]]
                    contact_solref_out[cid] = _recovery_solref(
                        recovery.contacts[slot].thickness, depth, dt, contact_solimp_out[cid]
                    )

        for i in range(contact_efc_address_out.shape[1]):
            contact_efc_address_out[cid, i] = -1


@wp.kernel(enable_backward=False)
def _sync_nacon_count(
    nacon: wp.array[wp.int32],
    contact_count: wp.array[wp.int32],
    ncollision: wp.array[wp.int32],
    last_nacon_count: wp.array[wp.int32],
    contact_generation: wp.array[wp.int32],
    last_contact_generation: wp.array[wp.int32],
    contact_buffer_id: wp.int64,
    converted_set: wp.array[ConvertedContactSet],
    world_timestep: wp.array[float],
    recovery: MeshRecoveryData,
    compact_stale: bool,
    naconmax: int,
):
    """Publish the compacted count and reset scratch storage for the next pass."""
    gen = contact_generation[0]
    needs_full, _new_contact_set = _contact_conversion_mode(
        gen,
        last_contact_generation[0],
        contact_buffer_id,
        converted_set,
        world_timestep[0],
        recovery,
        compact_stale,
    )
    if converted_set:
        converted = ConvertedContactSet()
        converted.buffer_id = contact_buffer_id
        converted.generation = gen
        converted.timestep = world_timestep[0]
        converted_set[0] = converted
    if needs_full:
        last_nacon_count[0] = contact_count[0]
        last_contact_generation[0] = gen
        if compact_stale and contact_count[0] > naconmax:
            wp.printf(
                "Number of eligible Newton contacts (%d) exceeded MJWarp limit (%d). Increase nconmax.\n",
                contact_count[0],
                naconmax,
            )
    nacon[0] = wp.min(last_nacon_count[0], naconmax)
    contact_count[0] = 0
    ncollision[0] = 0


@wp.kernel
def convert_mj_coords_to_warp_kernel(
    qpos: wp.array2d[wp.float32],
    qvel: wp.array2d[wp.float32],
    joints_per_world: int,
    joint_type: wp.array[wp.int32],
    joint_q_start: wp.array[wp.int32],
    joint_qd_start: wp.array[wp.int32],
    joint_dof_dim: wp.array2d[wp.int32],
    joint_child: wp.array[wp.int32],
    joint_X_p: wp.array[wp.transform],
    joint_X_c: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    dof_ref: wp.array[wp.float32],
    body_flags: wp.array[wp.int32],
    joint_q_in: wp.array[wp.float32],
    joint_qd_in: wp.array[wp.float32],
    mj_q_start: wp.array[wp.int32],
    mj_qd_start: wp.array[wp.int32],
    # outputs
    joint_q: wp.array[wp.float32],
    joint_qd: wp.array[wp.float32],
):
    worldid, jntid = wp.tid()

    joint_id = joints_per_world * worldid + jntid
    wq_i = joint_q_start[joint_id]
    wqd_i = joint_qd_start[joint_id]
    child = joint_child[joint_id]

    # Previous joint states pass through for kinematic bodies, including mocap
    # roots that have no MuJoCo coordinates.
    if (body_flags[child] & BodyFlags.KINEMATIC) != 0:
        wq_end = joint_q_start[joint_id + 1]
        for i in range(wq_i, wq_end):
            joint_q[i] = joint_q_in[i]

        wqd_end = joint_qd_start[joint_id + 1]
        for i in range(wqd_i, wqd_end):
            joint_qd[i] = joint_qd_in[i]
        return

    # Skip loop joints — they have no MuJoCo qpos/qvel entries
    q_i = mj_q_start[jntid]
    if q_i < 0:
        return

    qd_i = mj_qd_start[jntid]
    type = joint_type[joint_id]

    if type == JointType.FREE:
        # MuJoCo qpos[0:7] holds the body's world pose. Recover Newton's
        # relative transform between the parent and child joint anchors.
        # joint_qd[0:6] follows the parent-frame contract from State.joint_qd:
        # linear is child-COM velocity, angular is angular velocity, both
        # expressed in the joint parent frame. MuJoCo only allows FREE joints
        # at the worldbody root, so X_wpj == joint_X_p.
        world_pos = wp.vec3(qpos[worldid, q_i + 0], qpos[worldid, q_i + 1], qpos[worldid, q_i + 2])
        world_rot = quat_wxyz_to_xyzw(
            wp.quat(
                qpos[worldid, q_i + 3],
                qpos[worldid, q_i + 4],
                qpos[worldid, q_i + 5],
                qpos[worldid, q_i + 6],
            )
        )
        # inv(joint_X_p) * world_xform * joint_X_c, with the translation rotated
        # by normalized quaternions so the push/pull round trip stays unbiased.
        q_p = wp.transform_get_rotation(joint_X_p[joint_id])
        joint_rot = wp.quat_inverse(q_p) * world_rot * wp.transform_get_rotation(joint_X_c[joint_id])
        anchor_offset_world = quat_rotate_normalized(world_rot, wp.transform_get_translation(joint_X_c[joint_id]))
        joint_pos = quat_rotate_inv_normalized(
            q_p, world_pos - wp.transform_get_translation(joint_X_p[joint_id]) + anchor_offset_world
        )
        joint_q[wq_i + 0] = joint_pos[0]
        joint_q[wq_i + 1] = joint_pos[1]
        joint_q[wq_i + 2] = joint_pos[2]
        joint_q[wq_i + 3] = joint_rot[0]
        joint_q[wq_i + 4] = joint_rot[1]
        joint_q[wq_i + 5] = joint_rot[2]
        joint_q[wq_i + 6] = joint_rot[3]

        # MuJoCo qvel for FREE: linear is body-origin velocity in world,
        # angular is in body frame. Convert origin→COM in world, then rotate
        # the twist into the parent joint frame.
        w_body = wp.vec3(qvel[worldid, qd_i + 3], qvel[worldid, qd_i + 4], qvel[worldid, qd_i + 5])
        w_world = quat_rotate_normalized(world_rot, w_body)

        com_world = quat_rotate_normalized(world_rot, body_com[child])
        v_origin_world = wp.vec3(qvel[worldid, qd_i + 0], qvel[worldid, qd_i + 1], qvel[worldid, qd_i + 2])
        v_com_world = v_origin_world + wp.cross(w_world, com_world)

        v_com_parent = quat_rotate_inv_normalized(q_p, v_com_world)
        w_parent = quat_rotate_inv_normalized(q_p, w_world)

        joint_qd[wqd_i + 0] = v_com_parent[0]
        joint_qd[wqd_i + 1] = v_com_parent[1]
        joint_qd[wqd_i + 2] = v_com_parent[2]
        joint_qd[wqd_i + 3] = w_parent[0]
        joint_qd[wqd_i + 4] = w_parent[1]
        joint_qd[wqd_i + 5] = w_parent[2]
    elif type == JointType.BALL:
        # Newton uses the parent anchor frame for both qpos and qvel.
        # MuJoCo splits them: qpos in the child rest frame, qvel/qfrc in the current (post-qpos) body frame.
        q_cj = joint_X_c[joint_id].q
        q_mj = quat_wxyz_to_xyzw(
            wp.quat(qpos[worldid, q_i + 0], qpos[worldid, q_i + 1], qpos[worldid, q_i + 2], qpos[worldid, q_i + 3])
        )

        mj_to_anchor = wp.quat_inverse(q_cj) * q_mj  # common to qpos similarity transform and the qvel rotation
        r = mj_to_anchor * q_cj
        joint_q[wq_i + 0] = r[0]
        joint_q[wq_i + 1] = r[1]
        joint_q[wq_i + 2] = r[2]
        joint_q[wq_i + 3] = r[3]

        omega_mj = wp.vec3(qvel[worldid, qd_i + 0], qvel[worldid, qd_i + 1], qvel[worldid, qd_i + 2])
        w_newton = quat_rotate_normalized(mj_to_anchor, omega_mj)
        joint_qd[wqd_i + 0] = w_newton[0]
        joint_qd[wqd_i + 1] = w_newton[1]
        joint_qd[wqd_i + 2] = w_newton[2]
    else:
        axis_count = joint_dof_dim[joint_id, 0] + joint_dof_dim[joint_id, 1]
        for i in range(axis_count):
            ref = float(0.0)
            if dof_ref:
                ref = dof_ref[wqd_i + i]
            joint_q[wq_i + i] = qpos[worldid, q_i + i] - ref
        for i in range(axis_count):
            # convert velocity components
            joint_qd[wqd_i + i] = qvel[worldid, qd_i + i]


@wp.func
def convert_warp_coords_to_mj_func(
    joint_q: wp.array[wp.float32],
    joint_qd: wp.array[wp.float32],
    world_mask: wp.array[wp.bool],
    joints_per_world: int,
    joint_type: wp.array[wp.int32],
    joint_q_start: wp.array[wp.int32],
    joint_qd_start: wp.array[wp.int32],
    joint_dof_dim: wp.array2d[wp.int32],
    joint_child: wp.array[wp.int32],
    joint_X_p: wp.array[wp.transform],
    joint_X_c: wp.array[wp.transform],
    joint_axis: wp.array[wp.vec3],
    body_com: wp.array[wp.vec3],
    dof_ref: wp.array[wp.float32],
    mj_q_start: wp.array[wp.int32],
    mj_qd_start: wp.array[wp.int32],
    jnt_mocap: wp.array[wp.int32],
    write_state: bool,
    # outputs
    qpos: wp.array2d[wp.float32],
    qvel: wp.array2d[wp.float32],
    mocap_pos: wp.array2d[wp.vec3],
    mocap_quat: wp.array2d[wp.quat],
    mocap_root_moved: wp.array[wp.bool],
    mocap_twist: wp.array2d[wp.spatial_vector],
    worldid: int,
    jntid: int,
):
    """Push Newton joint coordinates to MuJoCo and pose the mocap roots driven by Newton joints.

    ``jnt_mocap`` maps template joints to the mocap body of their child (``-1``
    if none): fixed roots and massless kinematic roots. With ``write_state``
    False, as after a joint-frame notification without a state, only fixed-root
    poses are written. ``mocap_root_moved`` flags worlds whose mocap roots moved,
    since MuJoCo does not wake trees resting on a moving mocap body. ``mocap_twist``
    receives each mocap root's world twist at its origin, which MuJoCo does not hold.
    """

    if world_mask and not world_mask[worldid]:
        return

    joint_id = joints_per_world * worldid + jntid

    mocap = int(-1)
    # Without a state only fixed roots, whose pose does not depend on joint coordinates, are current.
    if jnt_mocap and (write_state or joint_dof_dim[joint_id, 0] + joint_dof_dim[joint_id, 1] == 0):
        mocap = jnt_mocap[jntid]

    if mocap >= 0:
        X_j, v_j = eval_joint_motion(
            joint_type[joint_id],
            joint_q_start[joint_id],
            joint_qd_start[joint_id],
            joint_dof_dim[joint_id, 0],
            joint_dof_dim[joint_id, 1],
            joint_q,
            joint_qd,
            joint_axis,
        )
        X_wj = joint_X_p[joint_id] * X_j
        pose = X_wj * wp.transform_inverse(joint_X_c[joint_id])
        quat = quat_xyzw_to_wxyz(pose.q)
        if mocap_root_moved:
            old_quat = mocap_quat[worldid, mocap]
            delta = wp.length(pose.p - mocap_pos[worldid, mocap]) + wp.length(
                wp.vec4(quat[0] - old_quat[0], quat[1] - old_quat[1], quat[2] - old_quat[2], quat[3] - old_quat[3])
            )
            if delta > 1.0e-6:
                mocap_root_moved[worldid] = True
        mocap_pos[worldid, mocap] = pose.p
        mocap_quat[worldid, mocap] = quat
        if mocap_twist:
            # World twist at the body origin, as eval_joint_child_state derives it.
            linear = wp.transform_vector(joint_X_p[joint_id], wp.spatial_top(v_j))
            angular = wp.transform_vector(joint_X_p[joint_id], wp.spatial_bottom(v_j))
            root_type = joint_type[joint_id]
            if root_type == JointType.FREE or root_type == JointType.DISTANCE or root_type == JointType.ROD:
                linear -= wp.cross(angular, wp.quat_rotate(pose.q, body_com[joint_child[joint_id]]))
            else:
                linear += wp.cross(angular, pose.p - wp.transform_get_translation(X_wj))
            mocap_twist[worldid, mocap] = wp.spatial_vector(linear, angular)

    if not write_state:
        return

    # Skip loop joints — they have no MuJoCo qpos/qvel entries
    q_i = mj_q_start[jntid]
    if q_i < 0:
        return

    qd_i = mj_qd_start[jntid]
    jtype = joint_type[joint_id]
    wq_i = joint_q_start[joint_id]
    wqd_i = joint_qd_start[joint_id]

    if jtype == JointType.FREE:
        # MuJoCo qpos[0:7] holds the body's world pose. Compose it from
        # Newton's relative transform between the joint anchors.
        # joint_qd[0:6] follows the parent-frame contract from State.joint_qd.
        # MuJoCo only allows FREE joints at the worldbody root, so the parent
        # anchor's world transform is joint_X_p.
        joint_pos = wp.vec3(joint_q[wq_i + 0], joint_q[wq_i + 1], joint_q[wq_i + 2])
        joint_rot = wp.quat(joint_q[wq_i + 3], joint_q[wq_i + 4], joint_q[wq_i + 5], joint_q[wq_i + 6])
        q_p = wp.transform_get_rotation(joint_X_p[joint_id])
        world_rot = q_p * joint_rot * wp.quat_inverse(wp.transform_get_rotation(joint_X_c[joint_id]))
        anchor_offset_world = quat_rotate_normalized(world_rot, wp.transform_get_translation(joint_X_c[joint_id]))
        world_pos = (
            wp.transform_get_translation(joint_X_p[joint_id])
            + quat_rotate_normalized(q_p, joint_pos)
            - anchor_offset_world
        )

        qpos[worldid, q_i + 0] = world_pos[0]
        qpos[worldid, q_i + 1] = world_pos[1]
        qpos[worldid, q_i + 2] = world_pos[2]

        # change quaternion order from xyzw to wxyz
        rot_wxyz = quat_xyzw_to_wxyz(world_rot)
        qpos[worldid, q_i + 3] = rot_wxyz[0]
        qpos[worldid, q_i + 4] = rot_wxyz[1]
        qpos[worldid, q_i + 5] = rot_wxyz[2]
        qpos[worldid, q_i + 6] = rot_wxyz[3]

        # Velocities: rotate parent-frame twist into world, then apply CoM→origin
        # and world→body conversions to match MuJoCo qvel.
        v_com_parent = wp.vec3(joint_qd[wqd_i + 0], joint_qd[wqd_i + 1], joint_qd[wqd_i + 2])
        w_parent = wp.vec3(joint_qd[wqd_i + 3], joint_qd[wqd_i + 4], joint_qd[wqd_i + 5])

        v_com_world = quat_rotate_normalized(q_p, v_com_parent)
        w_world = quat_rotate_normalized(q_p, w_parent)

        child = joint_child[joint_id]
        com_world = quat_rotate_normalized(world_rot, body_com[child])
        v_origin_world = v_com_world - wp.cross(w_world, com_world)
        qvel[worldid, qd_i + 0] = v_origin_world[0]
        qvel[worldid, qd_i + 1] = v_origin_world[1]
        qvel[worldid, qd_i + 2] = v_origin_world[2]

        w_body = quat_rotate_inv_normalized(world_rot, w_world)
        qvel[worldid, qd_i + 3] = w_body[0]
        qvel[worldid, qd_i + 4] = w_body[1]
        qvel[worldid, qd_i + 5] = w_body[2]

    elif jtype == JointType.BALL:
        # Inverse of convert_mj_coords_to_warp_kernel.
        q_cj = joint_X_c[joint_id].q
        r = wp.quat(joint_q[wq_i + 0], joint_q[wq_i + 1], joint_q[wq_i + 2], joint_q[wq_i + 3])
        q_mj = q_cj * r * wp.quat_inverse(q_cj)
        ball_q_wxyz = quat_xyzw_to_wxyz(q_mj)
        qpos[worldid, q_i + 0] = ball_q_wxyz[0]
        qpos[worldid, q_i + 1] = ball_q_wxyz[1]
        qpos[worldid, q_i + 2] = ball_q_wxyz[2]
        qpos[worldid, q_i + 3] = ball_q_wxyz[3]

        w_newton = wp.vec3(joint_qd[wqd_i + 0], joint_qd[wqd_i + 1], joint_qd[wqd_i + 2])
        w_mj = quat_rotate_normalized(q_cj * wp.quat_inverse(r), w_newton)
        qvel[worldid, qd_i + 0] = w_mj[0]
        qvel[worldid, qd_i + 1] = w_mj[1]
        qvel[worldid, qd_i + 2] = w_mj[2]
    else:
        axis_count = joint_dof_dim[joint_id, 0] + joint_dof_dim[joint_id, 1]
        for i in range(axis_count):
            ref = float(0.0)
            if dof_ref:
                ref = dof_ref[wqd_i + i]
            qpos[worldid, q_i + i] = joint_q[wq_i + i] + ref
        for i in range(axis_count):
            # convert velocity components
            qvel[worldid, qd_i + i] = joint_qd[wqd_i + i]


@wp.kernel
def convert_warp_coords_to_mj_kernel(
    joint_q: wp.array[wp.float32],
    joint_qd: wp.array[wp.float32],
    world_mask: wp.array[wp.bool],
    joints_per_world: int,
    joint_type: wp.array[wp.int32],
    joint_q_start: wp.array[wp.int32],
    joint_qd_start: wp.array[wp.int32],
    joint_dof_dim: wp.array2d[wp.int32],
    joint_child: wp.array[wp.int32],
    joint_X_p: wp.array[wp.transform],
    joint_X_c: wp.array[wp.transform],
    joint_axis: wp.array[wp.vec3],
    body_com: wp.array[wp.vec3],
    dof_ref: wp.array[wp.float32],
    mj_q_start: wp.array[wp.int32],
    mj_qd_start: wp.array[wp.int32],
    jnt_mocap: wp.array[wp.int32],
    write_state: bool,
    # outputs
    qpos: wp.array2d[wp.float32],
    qvel: wp.array2d[wp.float32],
    mocap_pos: wp.array2d[wp.vec3],
    mocap_quat: wp.array2d[wp.quat],
    mocap_root_moved: wp.array[wp.bool],
    mocap_twist: wp.array2d[wp.spatial_vector],
):
    worldid, jntid = wp.tid()
    convert_warp_coords_to_mj_func(
        joint_q,
        joint_qd,
        world_mask,
        joints_per_world,
        joint_type,
        joint_q_start,
        joint_qd_start,
        joint_dof_dim,
        joint_child,
        joint_X_p,
        joint_X_c,
        joint_axis,
        body_com,
        dof_ref,
        mj_q_start,
        mj_qd_start,
        jnt_mocap,
        write_state,
        qpos,
        qvel,
        mocap_pos,
        mocap_quat,
        mocap_root_moved,
        mocap_twist,
        worldid,
        jntid,
    )


@wp.kernel
def sync_qpos0_kernel(
    joints_per_world: int,
    bodies_per_world: int,
    joint_type: wp.array[wp.int32],
    joint_q_start: wp.array[wp.int32],
    joint_qd_start: wp.array[wp.int32],
    joint_dof_dim: wp.array2d[wp.int32],
    joint_child: wp.array[wp.int32],
    joint_X_c: wp.array[wp.transform],
    body_q: wp.array[wp.transform],
    dof_ref: wp.array[wp.float32],
    joint_rest_q: wp.array[wp.float32],
    mj_q_start: wp.array[wp.int32],
    # outputs
    qpos0: wp.array2d[wp.float32],
    qpos_spring: wp.array2d[wp.float32],
):
    """Sync MuJoCo qpos0 and qpos_spring from Newton model data.

    For hinge/slide: qpos0 = ref, qpos_spring = joint_rest_q + ref.
    For free: qpos0 from body_q (pos + quat in wxyz order).
    For ball: qpos0 = [1, 0, 0, 0] (identity quaternion in wxyz), qpos_spring from joint_rest_q.
    """
    worldid, jntid = wp.tid()

    # Skip loop joints — they have no MuJoCo qpos entries
    q_i = mj_q_start[jntid]
    if q_i < 0:
        return

    type = joint_type[jntid]
    wqd_i = joint_qd_start[joints_per_world * worldid + jntid]
    wq_i = joint_q_start[joints_per_world * worldid + jntid]

    if type == JointType.FREE:
        child = joint_child[jntid]
        world_body = worldid * bodies_per_world + child
        bq = body_q[world_body]
        pos = wp.transform_get_translation(bq)
        rot = wp.transform_get_rotation(bq)

        # Position
        for i in range(3):
            qpos0[worldid, q_i + i] = pos[i]
            qpos_spring[worldid, q_i + i] = pos[i]

        # Quaternion: Newton stores xyzw, MuJoCo uses wxyz
        rot_wxyz = quat_xyzw_to_wxyz(rot)
        for i in range(4):
            qpos0[worldid, q_i + 3 + i] = rot_wxyz[i]
            qpos_spring[worldid, q_i + 3 + i] = rot_wxyz[i]
    elif type == JointType.BALL:
        # Identity quaternion in wxyz order
        qpos0[worldid, q_i + 0] = 1.0
        qpos0[worldid, q_i + 1] = 0.0
        qpos0[worldid, q_i + 2] = 0.0
        qpos0[worldid, q_i + 3] = 0.0
        rest_wxyz = ball_spring_rest_wxyz(joint_X_c[joints_per_world * worldid + jntid], joint_rest_q, wq_i)
        for i in range(4):
            qpos_spring[worldid, q_i + i] = rest_wxyz[i]
    else:
        axis_count = joint_dof_dim[jntid, 0] + joint_dof_dim[jntid, 1]
        for i in range(axis_count):
            ref = float(0.0)
            springref = float(0.0)
            if dof_ref:
                ref = dof_ref[wqd_i + i]
            springref = joint_rest_q[wq_i + i] + ref
            qpos0[worldid, q_i + i] = ref
            qpos_spring[worldid, q_i + i] = springref


@wp.kernel
def sync_ball_qpos_spring_kernel(
    joints_per_world: int,
    joint_type: wp.array[wp.int32],
    joint_q_start: wp.array[wp.int32],
    joint_X_c: wp.array[wp.transform],
    joint_rest_q: wp.array[wp.float32],
    mj_q_start: wp.array[wp.int32],
    # outputs
    qpos_spring: wp.array2d[wp.float32],
):
    """Refresh BALL qpos_spring after a child joint frame change."""
    worldid, jntid = wp.tid()
    q_i = mj_q_start[jntid]
    if q_i < 0 or joint_type[jntid] != JointType.BALL:
        return
    wj = joints_per_world * worldid + jntid
    rest_wxyz = ball_spring_rest_wxyz(joint_X_c[wj], joint_rest_q, joint_q_start[wj])
    for i in range(4):
        qpos_spring[worldid, q_i + i] = rest_wxyz[i]


@wp.func
def ball_spring_rest_wxyz(X_c: wp.transform, joint_rest_q: wp.array[wp.float32], wq_i: int) -> wp.quat:
    """Express a BALL rest quaternion in MuJoCo's wxyz child-frame coordinates."""
    # Same child-frame conjugation as convert_warp_coords_to_mj_kernel applies to joint_q.
    q_cj = X_c.q
    rest = wp.quat(joint_rest_q[wq_i + 0], joint_rest_q[wq_i + 1], joint_rest_q[wq_i + 2], joint_rest_q[wq_i + 3])
    return quat_xyzw_to_wxyz(q_cj * rest * wp.quat_inverse(q_cj))


@wp.kernel
def build_ref_q_kernel(
    joint_type: wp.array[wp.int32],
    joint_q: wp.array[wp.float32],
    joint_q_start: wp.array[wp.int32],
    joint_dof_dim: wp.array2d[wp.int32],
    # output
    ref_q: wp.array[wp.float32],
):
    """Build the joint coordinates of the reference pose.

    Iterates over joints ``[j]``. Produces joint coordinates in Newton
    convention (xyzw quaternions) suitable for ``eval_fk``.
    Per joint type:

    - **FREE / DISTANCE**: copies position and quaternion [xyzw] from
      ``joint_q``.
    - **BALL**: identity quaternion [xyzw].
    - **PRISMATIC / REVOLUTE / D6**: zero. Since ``qpos = joint_q + ref``, the authored pose is at zero scalar
      joint coordinates regardless of ``dof_ref``.
    - **FIXED** and others: no DOFs, no writes.

    Args:
        joint_type: Joint type enum per joint, shape ``[joint_count]``.
        joint_q: Joint coordinates [m or rad], shape
            ``[joint_coord_count]``.
        joint_q_start: Start index into ``ref_q`` for each joint,
            shape ``[joint_count]``.
        joint_dof_dim: Positional and rotational DOF counts per joint,
            shape ``[joint_count, 2]``.
        ref_q: *(output)* Reference joint coordinates [m or rad],
            shape ``[joint_coord_count]``.
    """
    j = wp.tid()
    jtype = joint_type[j]
    q_start = joint_q_start[j]

    if jtype == JointType.FREE or jtype == JointType.DISTANCE:
        for i in range(7):
            ref_q[q_start + i] = joint_q[q_start + i]
    elif jtype == JointType.BALL:
        ref_q[q_start + 0] = 0.0
        ref_q[q_start + 1] = 0.0
        ref_q[q_start + 2] = 0.0
        ref_q[q_start + 3] = 1.0
    elif jtype == JointType.PRISMATIC or jtype == JointType.REVOLUTE or jtype == JointType.D6:
        coord_count = joint_dof_dim[j, 0] + joint_dof_dim[j, 1]
        for k in range(coord_count):
            ref_q[q_start + k] = 0.0


@wp.func
def hinge_connect_anchor(anchor: wp.vec3, side: int, hinge_axis: wp.vec3) -> wp.vec3:
    """Return a revolute loop joint's CONNECT point on ``side`` (``-1`` or ``+1``) of ``anchor``."""
    return anchor + (HINGE_CONNECT_HALF_SPAN * float(side)) * hinge_axis


@wp.func
def connect_row_source(
    world: int,
    mjc_eq: int,
    mjc_eq_to_newton_eq: wp.array2d[wp.int32],
    mjc_eq_to_newton_jnt: wp.array2d[wp.int32],
    eq_constraint_type: wp.array[wp.int32],
) -> wp.vec2i:
    """Return ``(newton_eq, newton_jnt)`` of a MuJoCo CONNECT row; both are ``-1`` for other rows."""
    newton_eq = mjc_eq_to_newton_eq[world, mjc_eq]
    if newton_eq >= 0:
        if eq_constraint_type[newton_eq] != EqType.CONNECT:
            newton_eq = -1
    return wp.vec2i(newton_eq, mjc_eq_to_newton_jnt[world, mjc_eq])


@wp.func
def body_tree_parent(body: int, body_tree_joint: wp.array[wp.int32], joint_parent: wp.array[wp.int32]) -> int:
    """Return the parent body of ``body`` in its articulation tree, ``-1`` for a root or the world."""
    if body < 0:
        return -1
    joint = body_tree_joint[body]
    if joint < 0:
        return -1
    return joint_parent[joint]


@wp.func
def is_tree_ancestor_or_self(
    ancestor: int, body: int, body_tree_joint: wp.array[wp.int32], joint_parent: wp.array[wp.int32]
) -> bool:
    """Return whether ``ancestor`` is ``body`` or one of its articulation tree ancestors."""
    b = int(body)
    while b >= 0:
        if b == ancestor:
            return True
        b = body_tree_parent(b, body_tree_joint, joint_parent)
    return False


@wp.func
def body_pose_in_ancestor_at_qref(
    body: int,
    ancestor: int,
    body_tree_joint: wp.array[wp.int32],
    joint_type: wp.array[wp.int32],
    joint_parent: wp.array[wp.int32],
    joint_X_p: wp.array[wp.transform],
    joint_X_c: wp.array[wp.transform],
    joint_q_start: wp.array[wp.int32],
    joint_qd_start: wp.array[wp.int32],
    joint_dof_dim: wp.array2d[wp.int32],
    joint_axis: wp.array[wp.vec3],
    ref_q: wp.array[float],
    ref_qd: wp.array[float],
) -> wp.transform:
    """Return the pose of ``body`` in the frame of its tree ancestor ``ancestor`` at the reference pose.

    Composes only the joints between the two bodies, so the result keeps the precision of their
    local offsets rather than that of world-space poses. Roots and the world (``-1``) are at identity.
    """
    X = wp.transform_identity()
    b = int(body)
    while b >= 0 and b != ancestor:
        joint = body_tree_joint[b]
        if joint < 0:
            break
        X_j, _v_j = eval_joint_motion(
            joint_type[joint],
            joint_q_start[joint],
            joint_qd_start[joint],
            joint_dof_dim[joint, 0],
            joint_dof_dim[joint, 1],
            ref_q,
            ref_qd,
            joint_axis,
        )
        X = joint_X_p[joint] * X_j * wp.transform_inverse(joint_X_c[joint]) * X
        b = joint_parent[joint]
    return X


@wp.kernel
def update_connect_constraint_rel_xform_at_qref_kernel(
    mjc_eq_to_newton_eq: wp.array2d[wp.int32],
    mjc_eq_to_newton_jnt: wp.array2d[wp.int32],
    eq_constraint_type: wp.array[wp.int32],
    eq_constraint_body1: wp.array[wp.int32],
    eq_constraint_body2: wp.array[wp.int32],
    body_tree_joint: wp.array[wp.int32],
    joint_type: wp.array[wp.int32],
    joint_parent: wp.array[wp.int32],
    joint_child: wp.array[wp.int32],
    joint_X_p: wp.array[wp.transform],
    joint_X_c: wp.array[wp.transform],
    joint_q_start: wp.array[wp.int32],
    joint_qd_start: wp.array[wp.int32],
    joint_dof_dim: wp.array2d[wp.int32],
    joint_axis: wp.array[wp.vec3],
    ref_q: wp.array[float],
    ref_qd: wp.array[float],
    update_joint_anchors: bool,
    # output
    X_rel_out: wp.array2d[wp.transform],
):
    """Compute ``inv(X_body2) * X_body1`` at the reference pose for each MuJoCo CONNECT row.

    Rows stem from either a Newton CONNECT equality constraint or a loop joint
    (parent as body 1, child as body 2). Caching the relative pose lets anchor
    updates skip forward kinematics.

    Both poses are taken relative to the bodies' lowest common tree ancestor, so
    nearby bodies deep in a chain keep the precision MuJoCo's double-precision
    ``mj_setConst`` gives their anchors; stiff constraints amplify any anchor error.

    Args:
        body_tree_joint: Incoming articulation joint of each body, ``-1`` for
            none, shape ``[body_count]``.
        ref_q: Reference joint coordinates [m or rad], shape ``[joint_coord_count]``.
        ref_qd: Zero joint velocities, shape ``[joint_dof_count]``.
        X_rel_out: *(output)* Relative body pose per ``[world, eq]``,
            shape ``[world_count, neq]``.
    """
    world, mjc_eq = wp.tid()
    src = connect_row_source(world, mjc_eq, mjc_eq_to_newton_eq, mjc_eq_to_newton_jnt, eq_constraint_type)
    newton_eq = src[0]
    newton_jnt = src[1]

    body1 = int(-1)
    body2 = int(-1)
    if newton_jnt >= 0:
        if joint_type[newton_jnt] == JointType.BALL:
            # Depends on the joint frames only, which are published with the first anchor.
            if update_joint_anchors:
                X_rel_out[world, mjc_eq] = joint_X_c[newton_jnt] * wp.transform_inverse(joint_X_p[newton_jnt])
            return
        body1 = joint_parent[newton_jnt]
        body2 = joint_child[newton_jnt]
    elif newton_eq >= 0:
        body1 = eq_constraint_body1[newton_eq]
        body2 = eq_constraint_body2[newton_eq]
    else:
        return

    # Lowest common ancestor: the first of body1 and its ancestors that is body2 or one of its ancestors.
    ancestor = int(body1)
    while ancestor >= 0 and not is_tree_ancestor_or_self(ancestor, body2, body_tree_joint, joint_parent):
        ancestor = body_tree_parent(ancestor, body_tree_joint, joint_parent)

    X1 = body_pose_in_ancestor_at_qref(
        body1,
        ancestor,
        body_tree_joint,
        joint_type,
        joint_parent,
        joint_X_p,
        joint_X_c,
        joint_q_start,
        joint_qd_start,
        joint_dof_dim,
        joint_axis,
        ref_q,
        ref_qd,
    )
    X2 = body_pose_in_ancestor_at_qref(
        body2,
        ancestor,
        body_tree_joint,
        joint_type,
        joint_parent,
        joint_X_p,
        joint_X_c,
        joint_q_start,
        joint_qd_start,
        joint_dof_dim,
        joint_axis,
        ref_q,
        ref_qd,
    )
    # Rotate the position difference rather than each position, to keep precision far from the origin.
    q2_inv = wp.quat_inverse(wp.transform_get_rotation(X2))
    p_rel = wp.quat_rotate(q2_inv, wp.transform_get_translation(X1) - wp.transform_get_translation(X2))
    X_rel_out[world, mjc_eq] = wp.transform(p_rel, q2_inv * wp.transform_get_rotation(X1))


@wp.kernel
def update_connect_constraint_anchors_kernel(
    mjc_eq_to_newton_eq: wp.array2d[wp.int32],
    mjc_eq_to_newton_jnt: wp.array2d[wp.int32],
    eq_constraint_type: wp.array[wp.int32],
    jnt_connect_hinge_side: wp.array2d[wp.int32],
    joint_X_p: wp.array[wp.transform],
    joint_axis: wp.array[wp.vec3],
    joint_qd_start: wp.array[wp.int32],
    connect_X_rel: wp.array2d[wp.transform],
    update_joint_anchors: bool,
    # output
    eq_data_out: wp.array2d[vec12],
):
    """Write ``anchor1`` and ``anchor2 = transform_point(X_rel, anchor1)`` into ``eq_data[0:6]`` of CONNECT rows.

    ``anchor1`` [m] is the Newton constraint's anchor, or for loop joints the
    translation of ``joint_X_p``, offset along the hinge axis for revolute
    joints (see :func:`hinge_connect_anchor`).

    Args:
        jnt_connect_hinge_side: Side (``-1`` or ``+1``) along the hinge axis
            of revolute loop-joint rows, ``0`` otherwise,
            shape ``[world_count, neq]``.
        connect_X_rel: Relative body pose per ``[world, eq]`` from
            :func:`update_connect_constraint_rel_xform_at_qref_kernel`.
    """
    world, mjc_eq = wp.tid()
    src = connect_row_source(world, mjc_eq, mjc_eq_to_newton_eq, mjc_eq_to_newton_jnt, eq_constraint_type)
    newton_eq = src[0]
    newton_jnt = src[1]

    data = eq_data_out[world, mjc_eq]
    if newton_eq < 0 and newton_jnt < 0:
        return

    # Constant refreshes must not publish pending constraint or joint edits.
    anchor = wp.vec3(data[0], data[1], data[2])
    if newton_jnt >= 0 and update_joint_anchors:
        X_p = joint_X_p[newton_jnt]
        anchor = wp.transform_get_translation(X_p)
        side = jnt_connect_hinge_side[world, mjc_eq]
        if side != 0:
            axis = wp.quat_rotate(wp.transform_get_rotation(X_p), joint_axis[joint_qd_start[newton_jnt]])
            anchor = hinge_connect_anchor(anchor, side, axis)

    anchor2 = wp.transform_point(connect_X_rel[world, mjc_eq], anchor)

    data[0] = anchor[0]
    data[1] = anchor[1]
    data[2] = anchor[2]
    data[3] = anchor2[0]
    data[4] = anchor2[1]
    data[5] = anchor2[2]
    eq_data_out[world, mjc_eq] = data


def create_convert_mjw_contacts_to_newton_kernel():
    """Create contact conversion kernel; deferred so ``wp.static`` doesn't import mujoco_warp at module load."""

    @wp.kernel(module="unique")
    def convert_mjw_contacts_to_newton_kernel(
        # inputs
        mjc_geom_to_newton_shape: wp.array2d[wp.int32],
        mj_opt_cone: int,
        mj_nacon: wp.array[wp.int32],
        mj_contact_pos: wp.array[wp.vec3],
        mj_contact_frame: wp.array[wp.mat33f],
        mj_contact_friction: wp.array[vec5],
        mj_contact_dist: wp.array[float],
        mj_contact_dim: wp.array[int],
        mj_contact_geom: wp.array[wp.vec2i],
        mj_contact_efc_address: wp.array2d[int],
        mj_contact_worldid: wp.array[wp.int32],
        mj_contact_adhesion: wp.array[float],
        mj_efc_force: wp.array2d[float],
        mj_geom_bodyid: wp.array[int],
        mj_xpos: wp.array2d[wp.vec3],
        mj_xquat: wp.array2d[wp.quatf],
        newton_to_mjw: wp.array[wp.int32],
        mj_xipos: wp.array2d[wp.vec3],
        # outputs
        rigid_contact_count: wp.array[wp.int32],
        rigid_contact_shape0: wp.array[wp.int32],
        rigid_contact_shape1: wp.array[wp.int32],
        rigid_contact_point0: wp.array[wp.vec3],
        rigid_contact_point1: wp.array[wp.vec3],
        rigid_contact_normal: wp.array[wp.vec3],
        contact_force: wp.array[wp.spatial_vector],
    ):
        """Convert MuJoCo contacts to Newton contact format.

        Uses mjc_geom_to_newton_shape to convert MuJoCo geom indices to Newton shape indices.
        Contact positions are converted from MuJoCo world frame to Newton body-local frame.
        Contact forces are computed via ``mujoco_warp`` ``contact_force_fn``.
        """
        output_idx = wp.tid()
        contact_idx = output_idx
        n_contacts = mj_nacon[0]

        if newton_to_mjw:
            # External collision rows must remain untouched: their order and
            # geometry are cached by the converter across solver substeps.
            if output_idx >= rigid_contact_count[0] or output_idx >= newton_to_mjw.shape[0]:
                return
            contact_idx = newton_to_mjw[output_idx]
        elif output_idx == 0:
            rigid_contact_count[0] = n_contacts

        if contact_idx < 0 or contact_idx >= n_contacts:
            return

        world = mj_contact_worldid[contact_idx]
        if not newton_to_mjw:
            geoms_mjw = mj_contact_geom[contact_idx]
            normal = mj_contact_frame[contact_idx][0]
            pos_world = mj_contact_pos[contact_idx]

            # A flex side of the contact has geom -1; it has no Newton shape and stays in world frame.
            shape_a = int(-1)
            shape_b = int(-1)
            body_a = int(0)
            body_b = int(0)
            if geoms_mjw[0] >= 0:
                shape_a = mjc_geom_to_newton_shape[world, geoms_mjw[0]]
                body_a = mj_geom_bodyid[geoms_mjw[0]]
            if geoms_mjw[1] >= 0:
                shape_b = mjc_geom_to_newton_shape[world, geoms_mjw[1]]
                body_b = mj_geom_bodyid[geoms_mjw[1]]
            rigid_contact_shape0[output_idx] = shape_a
            rigid_contact_shape1[output_idx] = shape_b
            rigid_contact_normal[output_idx] = normal

            # MuJoCo stores the contact midpoint in world coordinates. Reconstruct
            # the two surface points and express them in Newton's body frames.
            X_wb_a = wp.transform_identity()
            X_wb_b = wp.transform_identity()
            if body_a > 0:
                X_wb_a = wp.transform(mj_xpos[world, body_a], quat_wxyz_to_xyzw(mj_xquat[world, body_a]))
            if body_b > 0:
                X_wb_b = wp.transform(mj_xpos[world, body_b], quat_wxyz_to_xyzw(mj_xquat[world, body_b]))

            dist = mj_contact_dist[contact_idx]
            point0_world = pos_world - 0.5 * dist * normal
            point1_world = pos_world + 0.5 * dist * normal
            rigid_contact_point0[output_idx] = wp.transform_point(wp.transform_inverse(X_wb_a), point0_world)
            rigid_contact_point1[output_idx] = wp.transform_point(wp.transform_inverse(X_wb_b), point1_world)

        if contact_force:
            # Negate: contact_force_fn returns force on geom2; Newton stores force on shape0 (geom1).
            wrench = -wp.static(_import_contact_force_fn())(
                mj_opt_cone,
                mj_contact_frame,
                mj_contact_friction,
                mj_contact_dim,
                mj_contact_efc_address,
                mj_contact_adhesion,
                mj_efc_force,
                mj_nacon,
                world,
                contact_idx,
                True,
            )
            # Shift from the contact point to shape 0's COM at the force
            # evaluation stage (which can be an intermediate RK4 pose).
            geom = mj_contact_geom[contact_idx][0]
            body = mj_geom_bodyid[geom] if geom >= 0 else 0
            reference = mj_xipos[world, body] if body > 0 else wp.vec3()
            force = wp.spatial_top(wrench)
            torque = wp.spatial_bottom(wrench) + wp.cross(mj_contact_pos[contact_idx] - reference, force)
            contact_force[output_idx] = wp.spatial_vector(force, torque)

    return convert_mjw_contacts_to_newton_kernel


# Import control source/type enums and create warp constants

CTRL_SOURCE_JOINT_TARGET = wp.constant(0)
CTRL_SOURCE_CTRL_DIRECT = wp.constant(1)
CTRL_TYPE_DCMOTOR = wp.constant(3)
# Target-axis slot of a scalar POSITION_VELOCITY actuator that applies kp and kd in one actuator.
TARGET_AXIS_SCALAR_PD = wp.constant(-2)


@wp.func
def _quat_to_axis_angle(qx: float, qy: float, qz: float, qw: float) -> wp.vec3:
    """Convert an XYZW quaternion to its axis-angle vector ``θ * n̂`` with ``θ`` in ``[-π, π]``.

    Matches ``mujoco_warp.math.quat_to_vel``, so its components are in the units of ``actuator_length`` for a
    ball-joint transmission.
    """
    nrm = wp.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if nrm < 1.0e-20:
        return wp.vec3(0.0, 0.0, 0.0)
    inv = 1.0 / nrm
    x = qx * inv
    y = qy * inv
    z = qz * inv
    w = qw * inv
    sin_a_2 = wp.sqrt(x * x + y * y + z * z)
    if sin_a_2 == 0.0:
        return wp.vec3(0.0, 0.0, 0.0)
    speed = 2.0 * wp.atan2(sin_a_2, w)
    if speed > wp.pi:
        speed = speed - 2.0 * wp.pi
    return wp.vec3(x, y, z) * (speed / sin_a_2)


@wp.func
def ball_newton_to_mj_rotation(
    joint_q: wp.array[wp.float32],
    q_start: int,
    q_cj: wp.quat,
    mj_qpos: wp.array2d[wp.float32],
    mj_q_start: int,
    worldid: int,
    from_mj_qpos: bool,
):
    """Rotation from a ball joint's Newton parent-anchor frame into MuJoCo's current child body frame.

    Newton's orientation is ``r = q_cj^-1 * q_mj * q_cj``, so ``q_cj * r^-1 = q_mj^-1 * q_cj``.
    """
    if from_mj_qpos:
        q_mj = quat_wxyz_to_xyzw(
            wp.quat(
                mj_qpos[worldid, mj_q_start + 0],
                mj_qpos[worldid, mj_q_start + 1],
                mj_qpos[worldid, mj_q_start + 2],
                mj_qpos[worldid, mj_q_start + 3],
            )
        )
        return wp.quat_inverse(q_mj) * q_cj
    r = wp.quat(joint_q[q_start + 0], joint_q[q_start + 1], joint_q[q_start + 2], joint_q[q_start + 3])
    return q_cj * wp.quat_inverse(r)


@wp.func
def ball_position_error(
    q_target: wp.quat,
    q_cj: wp.quat,
    rot: wp.quat,
    limited: bool,
    limits: wp.vec2,
):
    """Rotation from a ball joint's current orientation to its target, as an axis-angle vector [rad].

    Args:
        q_target: Target orientation in Newton's anchor frames.
        q_cj: Rotation of the child anchor frame.
        rot: Rotation from :func:`ball_newton_to_mj_rotation`.
        limited: Clamp the axis-angle components of the target to ``limits`` first, as MuJoCo clamps ``ctrl``.
        limits: Authored control range [rad].

    Returns:
        ``log(q_mj^-1 * q_target_mj)`` in MuJoCo's current child body frame, the frame of the joint's DOFs.
    """
    if limited:
        aa = wp.quat_rotate(q_cj, _quat_to_axis_angle(q_target[0], q_target[1], q_target[2], q_target[3]))
        clamped = wp.vec3(
            wp.clamp(aa[0], limits[0], limits[1]),
            wp.clamp(aa[1], limits[0], limits[1]),
            wp.clamp(aa[2], limits[0], limits[1]),
        )
        if wp.length_sq(clamped - aa) > 0.0:
            q_target = wp.quat_from_axis_angle(wp.quat_rotate_inv(q_cj, wp.normalize(clamped)), wp.length(clamped))
    q_error = rot * q_target * wp.quat_inverse(q_cj)
    return _quat_to_axis_angle(q_error[0], q_error[1], q_error[2], q_error[3])


@wp.func
def apply_mjc_control_func(
    mjc_actuator_ctrl_source: wp.array[wp.int32],
    mjc_actuator_to_newton_idx: wp.array[wp.int32],
    mjc_actuator_to_newton_actuator: wp.array2d[wp.int32],
    mjc_actuator_to_newton_target_q_idx: wp.array[wp.int32],
    mjc_actuator_to_target_q_axis_idx: wp.array[wp.int32],
    mjc_actuator_to_newton_ball_jnt: wp.array[wp.int32],
    joint_X_c: wp.array[wp.transform],
    joint_target_q: wp.array[wp.float32],
    joint_target_qd: wp.array[wp.float32],
    actuator_biasprm: wp.array2d[vec10],
    held_target_q: wp.array2d[wp.float32],
    held_target_qd: wp.array2d[wp.float32],
    held_ball_target: wp.array2d[wp.quat],
    ball_target_limited: wp.array[wp.bool],
    clamp_ball_target: bool,
    actuator_ctrlrange: wp.array2d[wp.vec2],
    joint_q_start: wp.array[wp.int32],
    joint_q: wp.array[wp.float32],
    mujoco_ctrl: wp.array[wp.float32],
    dof_ref: wp.array[wp.float32],
    target_q_per_world: wp.int32,
    coords_per_world: wp.int32,
    dofs_per_world: wp.int32,
    joints_per_world: wp.int32,
    mj_qpos: wp.array2d[wp.float32],
    mj_q_start: wp.array[wp.int32],
    joint_child: wp.array[wp.int32],
    body_flags: wp.array[wp.int32],
    # outputs
    mj_ctrl: wp.array2d[wp.float32],
    world: int,
    actuator: int,
):
    """Apply Newton control inputs to MuJoCo control array.

    For JOINT_TARGET (source=0), uses sign encoding in mjc_actuator_to_newton_idx:
    - Positive value (>=0): position actuator; the value is the per-world DOF index. The ``joint_target_q`` index
      comes from ``mjc_actuator_to_newton_target_q_idx``. Scalar targets add ``dof_ref`` [m or rad] because Newton
      targets are relative to the authored pose while MuJoCo ctrl is absolute qpos.
    - Value of -1: unmapped/skip
    - Negative value (<=-2): velocity actuator, newton_axis = -(value + 2)

    A scalar position actuator with ``axis_idx == TARGET_AXIS_SCALAR_PD`` carries both targets of a
    POSITION_VELOCITY DOF: its gain is 1 and its bias holds ``-kp`` and ``-kd``, so its ctrl is the force
    ``kp * target_q + kd * target_qd``. Each target is held in ``held_target_q``/``held_target_qd`` while its
    array is missing, as a separate actuator's ctrl would be, and the gains come from ``actuator_biasprm``.

    For ball-joint actuators, ``axis_idx >= 0`` selects the angular component to feed MuJoCo.
    The ctrl of a position actuator is the rotation from the joint's current orientation to the target (see
    :func:`ball_position_error`), and the actuator has no length bias. MuJoCo's own position drive takes the
    difference of two axis-angle vectors, which is not the rotation between them and makes the drive unstable away
    from the reference pose. The target quaternion is held in ``held_ball_target`` while ``joint_target_q`` is missing,
    and clamped to ``actuator_ctrlrange`` where ``ball_target_limited`` is set, if ``clamp_ball_target`` allows it.
    ``mjc_actuator_to_newton_ball_jnt`` and the current world select the child anchor ``q_cj`` in ``joint_X_c``.
    RK4 updates this ctrl for each of its stages with :func:`update_ball_position_ctrl_kernel`.

    Velocity targets read the current quaternion start from ``mjc_actuator_to_newton_target_q_idx`` and rotate by
    ``q_cj * r^{-1}`` (mirroring the qpos / qvel bridges in :func:`convert_warp_coords_to_mj_kernel` BALL). The
    velocity case reuses the existing target-q lookup slot.

    For CTRL_DIRECT (source=1), ``mjc_actuator_to_newton_actuator[world, actuator]`` indexes ``mujoco_ctrl``.
    """
    source = mjc_actuator_ctrl_source[actuator]
    idx = mjc_actuator_to_newton_idx[actuator]

    if source == CTRL_SOURCE_JOINT_TARGET:
        if idx >= 0:
            target_q_idx = mjc_actuator_to_newton_target_q_idx[actuator]
            if target_q_idx < 0:
                return
            world_target_q = world * target_q_per_world + target_q_idx
            axis_idx = mjc_actuator_to_target_q_axis_idx[actuator]
            if axis_idx == TARGET_AXIS_SCALAR_PD:
                world_dof = world * dofs_per_world + idx
                if world_target_q < joint_target_q.shape[0]:
                    ref = float(0.0)
                    if dof_ref:
                        ref = dof_ref[world_dof]
                    held_target_q[world, actuator] = joint_target_q[world_target_q] + ref
                if world_dof < joint_target_qd.shape[0]:
                    held_target_qd[world, actuator] = joint_target_qd[world_dof]
                # Gains from the bias: edits apply once notified, also to held targets.
                bias = actuator_biasprm[world % actuator_biasprm.shape[0], actuator]
                mj_ctrl[world, actuator] = (
                    -bias[1] * held_target_q[world, actuator] - bias[2] * held_target_qd[world, actuator]
                )
            elif axis_idx < 0:
                if world_target_q < joint_target_q.shape[0]:
                    ref = float(0.0)
                    if dof_ref:
                        ref = dof_ref[world * dofs_per_world + idx]
                    mj_ctrl[world, actuator] = joint_target_q[world_target_q] + ref
            else:
                # Ball-joint position target: a quaternion at the joint's coordinate base.
                if joint_target_q:
                    assert world_target_q + 3 < joint_target_q.shape[0]
                    if world_target_q + 3 < joint_target_q.shape[0]:
                        target = wp.quat(
                            joint_target_q[world_target_q + 0],
                            joint_target_q[world_target_q + 1],
                            joint_target_q[world_target_q + 2],
                            joint_target_q[world_target_q + 3],
                        )
                        if wp.length_sq(target) == 0.0:
                            target = wp.quat_identity()
                        held_ball_target[world, actuator] = target
                jnt = mjc_actuator_to_newton_ball_jnt[actuator]
                assert jnt >= 0
                template_jnt = jnt % joints_per_world
                joint_id = world * joints_per_world + template_jnt
                q_cj = joint_X_c[joint_id].q
                # Kinematic joints are pushed from joint_q in this step, so they convert with it.
                from_mj_qpos = False
                if mj_qpos:
                    from_mj_qpos = (body_flags[joint_child[joint_id]] & BodyFlags.KINEMATIC) == 0
                rot = ball_newton_to_mj_rotation(
                    joint_q,
                    joint_q_start[joint_id],
                    q_cj,
                    mj_qpos,
                    mj_q_start[template_jnt],
                    world,
                    from_mj_qpos,
                )
                error = ball_position_error(
                    held_ball_target[world, actuator],
                    q_cj,
                    rot,
                    clamp_ball_target and ball_target_limited[actuator],
                    actuator_ctrlrange[world % actuator_ctrlrange.shape[0], actuator],
                )
                mj_ctrl[world, actuator] = error[axis_idx]
        elif idx == -1:
            return
        else:
            # Velocity actuator: newton_axis = -(idx + 2)
            newton_axis = -(idx + 2)
            axis_idx = mjc_actuator_to_target_q_axis_idx[actuator]
            if axis_idx < 0:
                world_dof = world * dofs_per_world + newton_axis
                if world_dof < joint_target_qd.shape[0]:
                    mj_ctrl[world, actuator] = joint_target_qd[world_dof]
            else:
                # Ball-joint velocity target: rotate into MuJoCo's current child body frame.
                qd_start = newton_axis - axis_idx
                qd_base = world * dofs_per_world + qd_start
                if not qd_base + 2 < joint_target_qd.shape[0]:
                    return
                # target_q_idx for ball-velocity points at the coord-indexed q_start of the ball
                # quat in joint_q (which is always coord-indexed regardless of layout).
                target_q_idx = mjc_actuator_to_newton_target_q_idx[actuator]
                q_base = world * coords_per_world + target_q_idx
                w_newton = wp.vec3(
                    joint_target_qd[qd_base + 0],
                    joint_target_qd[qd_base + 1],
                    joint_target_qd[qd_base + 2],
                )
                jnt = mjc_actuator_to_newton_ball_jnt[actuator]
                assert jnt >= 0
                template_jnt = jnt % joints_per_world
                joint_id = world * joints_per_world + template_jnt
                # Kinematic joints are pushed from joint_q in this step, so they convert with it.
                from_mj_qpos = False
                if mj_qpos:
                    from_mj_qpos = (body_flags[joint_child[joint_id]] & BodyFlags.KINEMATIC) == 0
                rot = ball_newton_to_mj_rotation(
                    joint_q, q_base, joint_X_c[joint_id].q, mj_qpos, mj_q_start[template_jnt], world, from_mj_qpos
                )
                w_mj = wp.quat_rotate(rot, w_newton)
                mj_ctrl[world, actuator] = w_mj[axis_idx]
    else:  # CTRL_SOURCE_CTRL_DIRECT
        world_ctrl_idx = mjc_actuator_to_newton_actuator[world, actuator]
        if world_ctrl_idx >= 0 and world_ctrl_idx < mujoco_ctrl.shape[0]:
            mj_ctrl[world, actuator] = mujoco_ctrl[world_ctrl_idx]


@wp.kernel
def apply_mjc_control_kernel(
    mjc_actuator_ctrl_source: wp.array[wp.int32],
    mjc_actuator_to_newton_idx: wp.array[wp.int32],
    mjc_actuator_to_newton_actuator: wp.array2d[wp.int32],
    mjc_actuator_to_newton_target_q_idx: wp.array[wp.int32],
    mjc_actuator_to_target_q_axis_idx: wp.array[wp.int32],
    mjc_actuator_to_newton_ball_jnt: wp.array[wp.int32],
    joint_X_c: wp.array[wp.transform],
    joint_target_q: wp.array[wp.float32],
    joint_target_qd: wp.array[wp.float32],
    actuator_biasprm: wp.array2d[vec10],
    held_target_q: wp.array2d[wp.float32],
    held_target_qd: wp.array2d[wp.float32],
    held_ball_target: wp.array2d[wp.quat],
    ball_target_limited: wp.array[wp.bool],
    clamp_ball_target: bool,
    actuator_ctrlrange: wp.array2d[wp.vec2],
    joint_q_start: wp.array[wp.int32],
    joint_q: wp.array[wp.float32],
    mujoco_ctrl: wp.array[wp.float32],
    dof_ref: wp.array[wp.float32],
    target_q_per_world: wp.int32,
    coords_per_world: wp.int32,
    dofs_per_world: wp.int32,
    joints_per_world: wp.int32,
    mj_qpos: wp.array2d[wp.float32],
    mj_q_start: wp.array[wp.int32],
    joint_child: wp.array[wp.int32],
    body_flags: wp.array[wp.int32],
    # outputs
    mj_ctrl: wp.array2d[wp.float32],
):
    world, actuator = wp.tid()
    apply_mjc_control_func(
        mjc_actuator_ctrl_source,
        mjc_actuator_to_newton_idx,
        mjc_actuator_to_newton_actuator,
        mjc_actuator_to_newton_target_q_idx,
        mjc_actuator_to_target_q_axis_idx,
        mjc_actuator_to_newton_ball_jnt,
        joint_X_c,
        joint_target_q,
        joint_target_qd,
        actuator_biasprm,
        held_target_q,
        held_target_qd,
        held_ball_target,
        ball_target_limited,
        clamp_ball_target,
        actuator_ctrlrange,
        joint_q_start,
        joint_q,
        mujoco_ctrl,
        dof_ref,
        target_q_per_world,
        coords_per_world,
        dofs_per_world,
        joints_per_world,
        mj_qpos,
        mj_q_start,
        joint_child,
        body_flags,
        mj_ctrl,
        world,
        actuator,
    )


@wp.kernel(enable_backward=False)
def update_ball_position_ctrl_kernel(
    mjc_actuator_ctrl_source: wp.array[wp.int32],
    mjc_actuator_to_newton_idx: wp.array[wp.int32],
    mjc_actuator_to_target_q_axis_idx: wp.array[wp.int32],
    mjc_actuator_to_newton_ball_jnt: wp.array[wp.int32],
    joint_X_c: wp.array[wp.transform],
    held_ball_target: wp.array2d[wp.quat],
    ball_target_limited: wp.array[wp.bool],
    clamp_ball_target: bool,
    actuator_ctrlrange: wp.array2d[wp.vec2],
    joints_per_world: wp.int32,
    mj_qpos: wp.array2d[wp.float32],
    mj_q_start: wp.array[wp.int32],
    # outputs
    mj_ctrl: wp.array2d[wp.float32],
):
    """Write the ctrl of the ball-joint position actuators for the pose in ``mj_qpos``, such as an RK4 stage.

    See :func:`apply_mjc_control_func`, which writes it for the start of the step.
    """
    world, actuator = wp.tid()
    axis_idx = mjc_actuator_to_target_q_axis_idx[actuator]
    is_joint_target = mjc_actuator_ctrl_source[actuator] == CTRL_SOURCE_JOINT_TARGET
    if not is_joint_target or mjc_actuator_to_newton_idx[actuator] < 0 or axis_idx < 0:
        return
    template_jnt = mjc_actuator_to_newton_ball_jnt[actuator] % joints_per_world
    q_cj = joint_X_c[world * joints_per_world + template_jnt].q
    q = mj_q_start[template_jnt]
    q_mj = wp.quat(mj_qpos[world, q + 1], mj_qpos[world, q + 2], mj_qpos[world, q + 3], mj_qpos[world, q])
    error = ball_position_error(
        held_ball_target[world, actuator],
        q_cj,
        wp.quat_inverse(wp.normalize(q_mj)) * q_cj,
        clamp_ball_target and ball_target_limited[actuator],
        actuator_ctrlrange[world % actuator_ctrlrange.shape[0], actuator],
    )
    mj_ctrl[world, actuator] = error[axis_idx]


@wp.func
def apply_mjc_particle_f_func(
    particle_f: wp.array[wp.vec3],
    particle_qvel_adr: wp.array[wp.int32],
    # outputs
    qfrc_applied: wp.array2d[float],
    worldid: int,
    p: int,
):
    """Apply particle forces to the slide joints of the particle bodies, which follow the world axes."""
    adr = particle_qvel_adr[p]
    if adr < 0:
        return
    f = particle_f[worldid * particle_qvel_adr.shape[0] + p]
    for axis in range(3):
        qfrc_applied[worldid, adr + axis] = f[axis]


@wp.kernel(enable_backward=False)
def apply_mjc_particle_f_kernel(
    particle_f: wp.array[wp.vec3],
    particle_qvel_adr: wp.array[wp.int32],
    # outputs
    qfrc_applied: wp.array2d[float],
):
    worldid, p = wp.tid()
    apply_mjc_particle_f_func(particle_f, particle_qvel_adr, qfrc_applied, worldid, p)


@wp.func
def body_gravity_scale_correction_func(
    body_mass: wp.array[float],
    body_gravity_scale: wp.array[wp.float32],
    gravity: wp.array[wp.vec3],
    option_world: int,
    world: int,
    newton_body: int,
) -> wp.vec3:
    """Return the force ``m * (s - 1) * g`` that applies a body's gravity scale on top of MuJoCo's gravity."""
    # The gravity MuJoCo applies to this world; see update_model_properties_kernel.
    gravity_index = world
    if option_world < 0:
        gravity_index = gravity.shape[0] - 1
    return body_mass[newton_body] * (body_gravity_scale[newton_body] - 1.0) * gravity[gravity_index]


@wp.func
def apply_mjc_body_f_func(
    mjc_body_to_newton: wp.array2d[wp.int32],
    body_flags: wp.array[wp.int32],
    body_f: wp.array[wp.spatial_vector],
    body_mass: wp.array[float],
    body_gravity_scale: wp.array[wp.float32],
    gravity: wp.array[wp.vec3],
    option_world: int,
    gravity_enabled: int,
    # outputs
    xfrc_applied: wp.array2d[wp.spatial_vector],
    world: int,
    mjc_body: int,
):
    """Apply Newton body forces to MuJoCo xfrc_applied array.

    Iterates over MuJoCo bodies [world, mjc_body], looks up the Newton body
    index, and writes its force (zero if ``body_f`` is not given) plus the
    gravity scale correction ``m * (s - 1) * g`` at its center of mass.
    """
    newton_body = mjc_body_to_newton[world, mjc_body]
    if newton_body < 0 or (body_flags[newton_body] & BodyFlags.KINEMATIC) != 0:
        xfrc_applied[world, mjc_body] = wp.spatial_vector(wp.vec3(0.0, 0.0, 0.0), wp.vec3(0.0, 0.0, 0.0))
        return

    f = wp.spatial_vector(wp.vec3(0.0, 0.0, 0.0), wp.vec3(0.0, 0.0, 0.0))
    if body_f:
        f = body_f[newton_body]
    if gravity_enabled != 0 and body_gravity_scale[newton_body] != 1.0:
        correction = body_gravity_scale_correction_func(
            body_mass, body_gravity_scale, gravity, option_world, world, newton_body
        )
        f = f + wp.spatial_vector(correction, wp.vec3(0.0, 0.0, 0.0))
    xfrc_applied[world, mjc_body] = f


@wp.kernel
def apply_mjc_body_f_kernel(
    mjc_body_to_newton: wp.array2d[wp.int32],
    body_flags: wp.array[wp.int32],
    body_f: wp.array[wp.spatial_vector],
    body_mass: wp.array[float],
    body_gravity_scale: wp.array[wp.float32],
    gravity: wp.array[wp.vec3],
    option_world: int,
    gravity_enabled: int,
    # outputs
    xfrc_applied: wp.array2d[wp.spatial_vector],
):
    world, mjc_body = wp.tid()
    apply_mjc_body_f_func(
        mjc_body_to_newton,
        body_flags,
        body_f,
        body_mass,
        body_gravity_scale,
        gravity,
        option_world,
        gravity_enabled,
        xfrc_applied,
        world,
        mjc_body,
    )


@wp.kernel
def update_xfrc_gravity_correction_kernel(
    mjc_body_to_newton: wp.array2d[wp.int32],
    body_flags: wp.array[wp.int32],
    body_mass: wp.array[float],
    body_gravity_scale: wp.array[wp.float32],
    gravity: wp.array[wp.vec3],
    option_world: int,
    gravity_enabled: int,
    world_mask: wp.array[wp.bool],
    replace: bool,
    # outputs
    xfrc_applied: wp.array2d[wp.spatial_vector],
    xfrc_gravity_correction: wp.array2d[wp.vec3],
):
    """Swap the gravity scale correction ``xfrc_gravity_correction`` holds in ``xfrc_applied`` for the current one.

    The rest of ``xfrc_applied`` is kept, or cleared with ``replace``, in the worlds ``world_mask`` selects (all
    if ``None``).
    """
    world, mjc_body = wp.tid()
    if world_mask and not world_mask[world]:
        return
    # The correction apply_mjc_body_f_func adds.
    correction = wp.vec3(0.0, 0.0, 0.0)
    newton_body = mjc_body_to_newton[world, mjc_body]
    if newton_body >= 0 and gravity_enabled != 0:
        if (body_flags[newton_body] & BodyFlags.KINEMATIC) == 0 and body_gravity_scale[newton_body] != 1.0:
            correction = body_gravity_scale_correction_func(
                body_mass, body_gravity_scale, gravity, option_world, world, newton_body
            )
    f = wp.spatial_vector(correction, wp.vec3(0.0, 0.0, 0.0))
    if not replace:
        previous = xfrc_gravity_correction[world, mjc_body]
        f = xfrc_applied[world, mjc_body] + wp.spatial_vector(correction - previous, wp.vec3(0.0, 0.0, 0.0))
    xfrc_applied[world, mjc_body] = f
    xfrc_gravity_correction[world, mjc_body] = correction


@wp.func
def apply_mjc_qfrc_func(
    joint_f: wp.array[wp.float32],
    joint_q: wp.array[wp.float32],
    joint_type: wp.array[wp.int32],
    joint_child: wp.array[wp.int32],
    body_flags: wp.array[wp.int32],
    joint_q_start: wp.array[wp.int32],
    joint_qd_start: wp.array[wp.int32],
    joint_dof_dim: wp.array2d[wp.int32],
    joint_X_c: wp.array[wp.transform],
    joints_per_world: int,
    mj_qd_start: wp.array[wp.int32],
    mj_qpos: wp.array2d[wp.float32],
    mj_q_start: wp.array[wp.int32],
    # outputs
    qfrc_applied: wp.array2d[wp.float32],
    worldid: int,
    jntid: int,
):
    """With ``mj_qpos``, ball joints take their orientation from MuJoCo instead of ``joint_q``."""

    # Skip loop joints — they have no MuJoCo DOF entries
    qd_i = mj_qd_start[jntid]
    if qd_i < 0:
        return

    joint_id = joints_per_world * worldid + jntid
    wq_i = joint_q_start[joint_id]
    wqd_i = joint_qd_start[joint_id]
    jtype = joint_type[joint_id]
    dof_count = joint_dof_dim[joint_id, 0] + joint_dof_dim[joint_id, 1]

    for i in range(dof_count):
        qfrc_applied[worldid, qd_i + i] = 0.0

    if not joint_f or (body_flags[joint_child[joint_id]] & BodyFlags.KINEMATIC) != 0:
        return

    # Free/DISTANCE joint forces are routed via xfrc_applied in a separate kernel
    # to preserve COM-wrench semantics; skip them here.
    if jtype == JointType.FREE or jtype == JointType.DISTANCE:
        return
    elif jtype == JointType.BALL:
        # Torque uses the same map as the qvel writeback in convert_warp_coords_to_mj_kernel.
        tau = wp.vec3(joint_f[wqd_i + 0], joint_f[wqd_i + 1], joint_f[wqd_i + 2])
        from_mj_qpos = False
        if mj_qpos:
            from_mj_qpos = True
        rot = ball_newton_to_mj_rotation(
            joint_q, wq_i, joint_X_c[joint_id].q, mj_qpos, mj_q_start[jntid], worldid, from_mj_qpos
        )
        tau_mj = wp.quat_rotate(rot, tau)
        qfrc_applied[worldid, qd_i + 0] = tau_mj[0]
        qfrc_applied[worldid, qd_i + 1] = tau_mj[1]
        qfrc_applied[worldid, qd_i + 2] = tau_mj[2]
    else:
        for i in range(dof_count):
            qfrc_applied[worldid, qd_i + i] = joint_f[wqd_i + i]


@wp.kernel
def apply_mjc_qfrc_kernel(
    joint_f: wp.array[wp.float32],
    joint_q: wp.array[wp.float32],
    joint_type: wp.array[wp.int32],
    joint_child: wp.array[wp.int32],
    body_flags: wp.array[wp.int32],
    joint_q_start: wp.array[wp.int32],
    joint_qd_start: wp.array[wp.int32],
    joint_dof_dim: wp.array2d[wp.int32],
    joint_X_c: wp.array[wp.transform],
    joints_per_world: int,
    mj_qd_start: wp.array[wp.int32],
    mj_qpos: wp.array2d[wp.float32],
    mj_q_start: wp.array[wp.int32],
    ball_only: bool,
    # outputs
    qfrc_applied: wp.array2d[wp.float32],
):
    worldid, jntid = wp.tid()
    if ball_only and joint_type[joints_per_world * worldid + jntid] != JointType.BALL:
        return
    apply_mjc_qfrc_func(
        joint_f,
        joint_q,
        joint_type,
        joint_child,
        body_flags,
        joint_q_start,
        joint_qd_start,
        joint_dof_dim,
        joint_X_c,
        joints_per_world,
        mj_qd_start,
        mj_qpos,
        mj_q_start,
        qfrc_applied,
        worldid,
        jntid,
    )


@wp.func
def apply_mjc_free_joint_f_to_body_f_func(
    mjc_body_to_newton: wp.array2d[wp.int32],
    body_flags: wp.array[wp.int32],
    body_free_qd_start: wp.array[wp.int32],
    joint_f: wp.array[wp.float32],
    # outputs
    xfrc_applied: wp.array2d[wp.spatial_vector],
    worldid: int,
    mjc_body: int,
):
    newton_body = mjc_body_to_newton[worldid, mjc_body]
    if newton_body < 0 or (body_flags[newton_body] & BodyFlags.KINEMATIC) != 0:
        return

    qd_start = body_free_qd_start[newton_body]
    if qd_start < 0:
        return

    v = wp.vec3(joint_f[qd_start + 0], joint_f[qd_start + 1], joint_f[qd_start + 2])
    w = wp.vec3(joint_f[qd_start + 3], joint_f[qd_start + 4], joint_f[qd_start + 5])
    xfrc = xfrc_applied[worldid, mjc_body]
    xfrc_applied[worldid, mjc_body] = wp.spatial_vector(
        wp.spatial_top(xfrc) + v,
        wp.spatial_bottom(xfrc) + w,
    )


@wp.kernel
def apply_mjc_free_joint_f_to_body_f_kernel(
    mjc_body_to_newton: wp.array2d[wp.int32],
    body_flags: wp.array[wp.int32],
    body_free_qd_start: wp.array[wp.int32],
    joint_f: wp.array[wp.float32],
    # outputs
    xfrc_applied: wp.array2d[wp.spatial_vector],
):
    worldid, mjc_body = wp.tid()
    apply_mjc_free_joint_f_to_body_f_func(
        mjc_body_to_newton,
        body_flags,
        body_free_qd_start,
        joint_f,
        xfrc_applied,
        worldid,
        mjc_body,
    )


@wp.kernel
def update_body_mass_ipos_kernel(
    mjc_body_to_newton: wp.array2d[wp.int32],
    body_com: wp.array[wp.vec3f],
    body_mass: wp.array[float],
    body_gravcomp: wp.array[float],
    # outputs
    body_ipos: wp.array2d[wp.vec3f],
    body_mass_out: wp.array2d[float],
    body_gravcomp_out: wp.array2d[float],
):
    """Update MuJoCo body mass and inertial position from Newton body properties.

    Iterates over MuJoCo bodies [world, mjc_body], looks up Newton body index,
    and copies mass, COM, and gravcomp.
    """
    world, mjc_body = wp.tid()
    newton_body = mjc_body_to_newton[world, mjc_body]
    if newton_body < 0:
        return

    # update COM position
    body_ipos[world, mjc_body] = body_com[newton_body]

    # update mass
    body_mass_out[world, mjc_body] = body_mass[newton_body]

    # update gravcomp
    if body_gravcomp:
        body_gravcomp_out[world, mjc_body] = body_gravcomp[newton_body]


@wp.kernel
def update_body_gravcomp_kernel(
    mjc_body_to_newton: wp.array2d[wp.int32],
    body_gravcomp: wp.array[float],
    body_gravity_scale: wp.array[wp.float32],
    # outputs
    body_gravcomp_out: wp.array2d[float],
):
    """Write MuJoCo body gravcomp ``s * gravcomp`` for each body's gravity scale ``s``."""
    world, mjc_body = wp.tid()
    newton_body = mjc_body_to_newton[world, mjc_body]
    if newton_body < 0:
        return
    body_gravcomp_out[world, mjc_body] = body_gravity_scale[newton_body] * body_gravcomp[newton_body]


@wp.func
def _sort_eigenpairs_descending(eigenvalues: wp.vec3f, eigenvectors: wp.mat33f) -> tuple[wp.vec3f, wp.mat33f]:
    """Sort eigenvalues descending and reorder eigenvector columns to match."""
    # Transpose to work with rows (easier swapping)
    vecs_t = wp.transpose(eigenvectors)
    vals = eigenvalues

    # Bubble sort for 3 elements
    for i in range(2):
        for j in range(2 - i):
            if vals[j] < vals[j + 1]:
                # Swap eigenvalues
                tmp_val = vals[j]
                vals[j] = vals[j + 1]
                vals[j + 1] = tmp_val
                # Swap eigenvector rows
                tmp_vec = vecs_t[j]
                vecs_t[j] = vecs_t[j + 1]
                vecs_t[j + 1] = tmp_vec

    return vals, wp.transpose(vecs_t)


@wp.func
def _ensure_proper_rotation(V: wp.mat33f) -> wp.mat33f:
    """Ensure matrix is a proper rotation (det=+1) by negating a column if needed.

    wp.eig3 can return eigenvector matrices with det=-1 (reflections), which
    cannot be converted to valid quaternions. This fixes it by negating the
    third column when det < 0.
    """
    if wp.determinant(V) < 0.0:
        # Negate third column to flip determinant sign
        return wp.mat33(
            V[0, 0],
            V[0, 1],
            -V[0, 2],
            V[1, 0],
            V[1, 1],
            -V[1, 2],
            V[2, 0],
            V[2, 1],
            -V[2, 2],
        )
    return V


@wp.kernel
def update_body_inertia_kernel(
    mjc_body_to_newton: wp.array2d[wp.int32],
    body_inertia: wp.array[wp.mat33f],
    # outputs
    body_inertia_out: wp.array2d[wp.vec3f],
    body_iquat_out: wp.array2d[wp.quatf],
):
    """Update MuJoCo body inertia from Newton body inertia tensor.

    Iterates over MuJoCo bodies [world, mjc_body], looks up Newton body index,
    computes eigendecomposition, and writes to MuJoCo arrays.
    """
    world, mjc_body = wp.tid()
    newton_body = mjc_body_to_newton[world, mjc_body]
    if newton_body < 0:
        return

    # Eigendecomposition of inertia tensor
    eigenvectors, eigenvalues = _eig_inertia(body_inertia[newton_body])

    # Sort descending (MuJoCo convention)
    eigenvalues, V = _sort_eigenpairs_descending(eigenvalues, eigenvectors)

    # Ensure proper rotation matrix (det=+1) for valid quaternion conversion
    V = _ensure_proper_rotation(V)

    # Convert to quaternion (Warp uses xyzw, mujoco_warp stores wxyz)
    q = wp.normalize(wp.quat_from_matrix(V))

    # Convert from xyzw to wxyz
    q = quat_xyzw_to_wxyz(q)

    # Store results
    body_inertia_out[world, mjc_body] = eigenvalues
    body_iquat_out[world, mjc_body] = q


@wp.kernel(module="unique", enable_backward=False)
def repeat_array_kernel(
    src: wp.array[Any],
    nelems_per_world: int,
    dst: wp.array[Any],
):
    tid = wp.tid()
    src_idx = tid % nelems_per_world
    dst[tid] = src[src_idx]


@wp.kernel
def update_solver_options_kernel(
    # WORLD frequency inputs (None if overridden/unavailable)
    newton_impratio: wp.array[float],
    newton_tolerance: wp.array[float],
    newton_ls_tolerance: wp.array[float],
    newton_ccd_tolerance: wp.array[float],
    newton_sleep_tolerance: wp.array[float],
    newton_density: wp.array[float],
    newton_viscosity: wp.array[float],
    newton_wind: wp.array[wp.vec3],
    newton_magnetic: wp.array[wp.vec3],
    # outputs - MuJoCo per-world arrays
    opt_impratio_invsqrt: wp.array[float],
    opt_tolerance: wp.array[float],
    opt_ls_tolerance: wp.array[float],
    opt_ccd_tolerance: wp.array[float],
    opt_sleep_tolerance: wp.array[float],
    opt_density: wp.array[float],
    opt_viscosity: wp.array[float],
    opt_wind: wp.array[wp.vec3],
    opt_magnetic: wp.array[wp.vec3],
):
    """Update per-world solver options from Newton model.

    Args:
        newton_impratio: Per-world impratio values from Newton model (None if overridden)
        newton_tolerance: Per-world tolerance values (None if overridden)
        newton_ls_tolerance: Per-world line search tolerance values (None if overridden)
        newton_ccd_tolerance: Per-world CCD tolerance values (None if overridden)
        newton_sleep_tolerance: Per-world sleep tolerance values (None if overridden)
        newton_density: Per-world medium density values (None if overridden)
        newton_viscosity: Per-world medium viscosity values (None if overridden)
        newton_wind: Per-world wind velocity vectors (None if overridden)
        newton_magnetic: Per-world magnetic flux vectors (None if overridden)
        opt_impratio_invsqrt: MuJoCo Warp opt.impratio_invsqrt array (shape: nworld)
        opt_tolerance: MuJoCo Warp opt.tolerance array (shape: nworld)
        opt_ls_tolerance: MuJoCo Warp opt.ls_tolerance array (shape: nworld)
        opt_ccd_tolerance: MuJoCo Warp opt.ccd_tolerance array (shape: nworld)
        opt_sleep_tolerance: MuJoCo Warp opt.sleep_tolerance array (shape: nworld)
        opt_density: MuJoCo Warp opt.density array (shape: nworld)
        opt_viscosity: MuJoCo Warp opt.viscosity array (shape: nworld)
        opt_wind: MuJoCo Warp opt.wind array (shape: nworld)
        opt_magnetic: MuJoCo Warp opt.magnetic array (shape: nworld)
    """
    worldid = wp.tid()

    # Only update if Newton array exists (None means overridden or not available)
    if newton_impratio:
        # MuJoCo stores impratio as inverse square root
        # Guard against zero/negative values to avoid NaN/Inf
        impratio_val = newton_impratio[worldid]
        if impratio_val > 0.0:
            opt_impratio_invsqrt[worldid] = 1.0 / wp.sqrt(impratio_val)
        # else: skip update, keep existing MuJoCo default value

    if newton_tolerance:
        # MuJoCo Warp clamps tolerance to 1e-6 for float32 precision
        # See mujoco_warp/_src/io.py: opt.tolerance = max(opt.tolerance, 1e-6)
        opt_tolerance[worldid] = wp.max(newton_tolerance[worldid], 1.0e-6)

    if newton_ls_tolerance:
        opt_ls_tolerance[worldid] = newton_ls_tolerance[worldid]

    if newton_ccd_tolerance:
        opt_ccd_tolerance[worldid] = newton_ccd_tolerance[worldid]

    if newton_sleep_tolerance:
        opt_sleep_tolerance[worldid] = newton_sleep_tolerance[worldid]

    if newton_density:
        opt_density[worldid] = newton_density[worldid]

    if newton_viscosity:
        opt_viscosity[worldid] = newton_viscosity[worldid]

    if newton_wind:
        opt_wind[worldid] = newton_wind[worldid]

    if newton_magnetic:
        opt_magnetic[worldid] = newton_magnetic[worldid]


@wp.kernel
def update_axis_properties_kernel(
    mjc_actuator_ctrl_source: wp.array[wp.int32],
    mjc_actuator_to_newton_idx: wp.array[wp.int32],
    mjc_actuator_to_target_q_axis_idx: wp.array[wp.int32],
    joint_target_ke: wp.array[float],
    joint_target_kd: wp.array[float],
    joint_target_mode: wp.array[wp.int32],
    mjc_actuator_effort_limited: wp.array2d[wp.int32],
    joint_effort_limit: wp.array[float],
    dofs_per_world: wp.int32,
    # outputs
    actuator_bias: wp.array2d[vec10],
    actuator_gain: wp.array2d[vec10],
    actuator_forcerange: wp.array2d[wp.vec2],
):
    """Update MuJoCo actuator gains from Newton per-DOF arrays.

    Only updates JOINT_TARGET actuators. CTRL_DIRECT actuators keep their gains
    from custom attributes.

    For JOINT_TARGET, uses sign encoding in mjc_actuator_to_newton_idx:
    - Positive value (>=0): position actuator, newton_axis = value
    - Value of -1: unmapped/skip
    - Negative value (<=-2): velocity actuator, newton_axis = -(value + 2)

    For POSITION-only actuators (joint_target_mode == JointTargetMode.POSITION), both
    kp and kd are synced since the position actuator includes damping. A single
    POSITION_VELOCITY actuator (``TARGET_AXIS_SCALAR_PD``) gets gain 1 and both gains
    in its bias; with separate actuators, only kp is synced to the position actuator
    (kd goes to the velocity actuator).

    Args:
        mjc_actuator_ctrl_source: 0=JOINT_TARGET, 1=CTRL_DIRECT
        mjc_actuator_to_newton_idx: Index into Newton array (sign-encoded for JOINT_TARGET)
        mjc_actuator_to_target_q_axis_idx: ``TARGET_AXIS_SCALAR_PD`` marks single POSITION_VELOCITY actuators;
            ball-joint actuators are ``>= 0``
        joint_target_ke: Per-DOF position gains (kp)
        joint_target_kd: Per-DOF velocity/damping gains (kd)
        joint_target_mode: Per-DOF target mode from Model.joint_target_mode
        mjc_actuator_effort_limited: Per-world flags, 1 for ball-joint actuators whose force range
            follows ``joint_effort_limit``, 0 otherwise. Actuators with a force range authored in
            that world and actuators MuJoCo compiled without a force limit (MJCF
            ``forcelimited="false"``) are 0.
        joint_effort_limit: Per-DOF effort limits; a ball actuator's force range is
            ``(-limit, limit)`` for its DOF. A runtime zero limit writes a [0, 0] range, which
            clamps the force to zero on an actuator that is already force-limited.
        dofs_per_world: Number of DOFs per world
    """
    world, actuator = wp.tid()
    source = mjc_actuator_ctrl_source[actuator]

    if source != CTRL_SOURCE_JOINT_TARGET:
        # CTRL_DIRECT: gains unchanged (set from custom attributes)
        return

    idx = mjc_actuator_to_newton_idx[actuator]
    if idx >= 0:
        # Position actuator - get kp from per-DOF array
        world_dof = world * dofs_per_world + idx
        kp = joint_target_ke[world_dof]
        # A ball actuator's ctrl is already the position error (see apply_mjc_control_func).
        if mjc_actuator_to_target_q_axis_idx[actuator] < 0:
            actuator_bias[world, actuator][1] = -kp
        actuator_gain[world, actuator][0] = kp

        # POSITION and single POSITION_VELOCITY actuators also carry kd; a separate velocity actuator gets it otherwise
        mode = joint_target_mode[idx]  # Use template DOF index (idx) not world_dof
        if mjc_actuator_to_target_q_axis_idx[actuator] == TARGET_AXIS_SCALAR_PD:
            actuator_gain[world, actuator][0] = 1.0
            actuator_bias[world, actuator][2] = -joint_target_kd[world_dof]
        elif mode == JointTargetMode.POSITION:
            kd = joint_target_kd[world_dof]
            actuator_bias[world, actuator][2] = -kd
    elif idx == -1:
        # Unmapped/skip
        return
    else:
        # Velocity actuator - get kd from per-DOF array
        newton_axis = -(idx + 2)
        world_dof = world * dofs_per_world + newton_axis
        kd = joint_target_kd[world_dof]
        actuator_bias[world, actuator][2] = -kd
        actuator_gain[world, actuator][0] = kd

    if mjc_actuator_effort_limited[world, actuator] != 0:
        effort_limit = joint_effort_limit[world_dof]
        actuator_forcerange[world, actuator] = wp.vec2(-effort_limit, effort_limit)


@wp.kernel
def update_actuator_properties_kernel(
    mjc_actuator_ctrl_source: wp.array[wp.int32],
    mjc_actuator_to_newton_actuator: wp.array2d[wp.int32],
    newton_actuator_ctrl_type: wp.array[wp.int32],
    newton_actuator_gainprm: wp.array[vec10],
    newton_actuator_biasprm: wp.array[vec10],
    newton_actuator_dynprm: wp.array[vec10],
    newton_actuator_ctrlrange: wp.array[wp.vec2],
    newton_actuator_forcerange: wp.array[wp.vec2],
    newton_actuator_has_forcerange: wp.array[wp.int32],
    newton_actuator_actrange: wp.array[wp.vec2],
    newton_actuator_gear: wp.array[wp.spatial_vector],
    newton_actuator_cranklength: wp.array[float],
    # outputs
    actuator_gain: wp.array2d[vec10],
    actuator_bias: wp.array2d[vec10],
    actuator_dynprm: wp.array2d[vec10],
    actuator_ctrlrange: wp.array2d[wp.vec2],
    actuator_forcerange: wp.array2d[wp.vec2],
    actuator_actrange: wp.array2d[wp.vec2],
    actuator_gear: wp.array2d[wp.spatial_vector],
    actuator_cranklength: wp.array2d[float],
):
    """Update MuJoCo actuator properties from Newton custom attributes.

    JOINT_TARGET gains come from joint arrays; control and authored force ranges come from actuator attributes.

    Args:
        mjc_actuator_ctrl_source: 0=JOINT_TARGET, 1=CTRL_DIRECT
        mjc_actuator_to_newton_actuator: Per-world index into Newton's ``mujoco:actuator`` arrays
        newton_actuator_ctrl_type: Intrinsic actuator shortcut type
        newton_actuator_gainprm: Newton's model.mujoco.actuator_gainprm
        newton_actuator_biasprm: Newton's model.mujoco.actuator_biasprm
        newton_actuator_dynprm: Newton's model.mujoco.actuator_dynprm
        newton_actuator_ctrlrange: Newton's model.mujoco.actuator_ctrlrange
        newton_actuator_forcerange: Newton's model.mujoco.actuator_forcerange
        newton_actuator_has_forcerange: Whether each Newton actuator has an authored force range
        newton_actuator_actrange: Newton's model.mujoco.actuator_actrange
        newton_actuator_gear: Newton's model.mujoco.actuator_gear
        newton_actuator_cranklength: Newton's model.mujoco.actuator_cranklength
    """
    world, actuator = wp.tid()
    source = mjc_actuator_ctrl_source[actuator]

    world_newton_idx = mjc_actuator_to_newton_actuator[world, actuator]
    if world_newton_idx < 0:
        return
    actuator_ctrlrange[world, actuator] = newton_actuator_ctrlrange[world_newton_idx]

    if source != CTRL_SOURCE_CTRL_DIRECT:
        if newton_actuator_has_forcerange and newton_actuator_has_forcerange[world_newton_idx]:
            actuator_forcerange[world, actuator] = newton_actuator_forcerange[world_newton_idx]
        return

    # High-level DC-motor parameters and force ranges are resolved together
    # by native MuJoCo; preserve them as construction-time properties.
    if newton_actuator_ctrl_type[world_newton_idx] != CTRL_TYPE_DCMOTOR:
        actuator_gain[world, actuator] = newton_actuator_gainprm[world_newton_idx]
        actuator_bias[world, actuator] = newton_actuator_biasprm[world_newton_idx]
        actuator_dynprm[world, actuator] = newton_actuator_dynprm[world_newton_idx]
        actuator_forcerange[world, actuator] = newton_actuator_forcerange[world_newton_idx]

    actuator_actrange[world, actuator] = newton_actuator_actrange[world_newton_idx]
    actuator_gear[world, actuator] = newton_actuator_gear[world_newton_idx]
    actuator_cranklength[world, actuator] = newton_actuator_cranklength[world_newton_idx]


@wp.kernel
def update_dof_force_properties_kernel(
    mjc_dof_to_newton_dof: wp.array2d[wp.int32],
    joint_friction: wp.array[float],
    joint_damping: wp.array[float],
    dof_solimp: wp.array[vec5],
    dof_solref: wp.array[wp.vec2],
    # outputs
    dof_frictionloss: wp.array2d[float],
    dof_damping: wp.array2d[float],
    dof_solimp_out: wp.array2d[vec5],
    dof_solref_out: wp.array2d[wp.vec2],
):
    """Update MuJoCo DOF properties from Newton DOF properties.

    Iterates over MuJoCo DOFs [world, dof], looks up Newton DOF,
    and copies friction, damping, solimp, and solref.
    """
    world, mjc_dof = wp.tid()
    newton_dof = mjc_dof_to_newton_dof[world, mjc_dof]
    if newton_dof < 0:
        return

    dof_frictionloss[world, mjc_dof] = joint_friction[newton_dof]
    if joint_damping:
        dof_damping[world, mjc_dof] = joint_damping[newton_dof]
    if dof_solimp:
        dof_solimp_out[world, mjc_dof] = dof_solimp[newton_dof]
    if dof_solref:
        dof_solref_out[world, mjc_dof] = dof_solref[newton_dof]


@wp.kernel
def update_dof_armature_kernel(
    mjc_dof_to_newton_dof: wp.array2d[wp.int32],
    joint_armature: wp.array[float],
    newton_dof_to_body: wp.array[wp.int32],
    body_flags: wp.array[wp.int32],
    lock_dof_M0: wp.array2d[float],
    lock_ratio: float,
    # outputs
    dof_armature: wp.array2d[float],
):
    """Update MuJoCo dof_armature from Newton joint_armature, adding ``lock_ratio * lock_dof_M0`` to kinematic DOFs."""
    world, mjc_dof = wp.tid()
    newton_dof = mjc_dof_to_newton_dof[world, mjc_dof]
    if newton_dof < 0:
        return
    armature = joint_armature[newton_dof]
    if lock_dof_M0 and (body_flags[newton_dof_to_body[newton_dof]] & BodyFlags.KINEMATIC) != 0:
        armature += lock_ratio * lock_dof_M0[world % lock_dof_M0.shape[0], mjc_dof]
    dof_armature[world, mjc_dof] = armature


@wp.kernel
def mass_matrix_diagonal_kernel(
    M_rowadr: wp.array[int],
    M_rownnz: wp.array[int],
    M: wp.array2d[float],
    # outputs
    diagonal: wp.array2d[float],
):
    """Extract the diagonal of MuJoCo Warp's CSR mass matrix, the last entry of each row."""
    world = wp.tid()
    for dof in range(diagonal.shape[1]):
        diagonal[world, dof] = M[world, M_rowadr[dof] + M_rownnz[dof] - 1]


@wp.kernel
def update_kinematic_weld_active_kernel(
    weld_jnt: wp.array2d[wp.int32],
    weld_eq: wp.array[wp.int32],
    joint_child: wp.array[wp.int32],
    body_flags: wp.array[wp.int32],
    # outputs
    eq_active: wp.array2d[wp.bool],
):
    """Activate each kinematic weld exactly when its root body is kinematic."""
    world, weld = wp.tid()
    eq_active[world, weld_eq[weld]] = (body_flags[joint_child[weld_jnt[world, weld]]] & BodyFlags.KINEMATIC) != 0


@wp.kernel
def update_mocap_geom_surfacevel_kernel(
    mocap_geom: wp.array[int],
    geom_bodyid: wp.array[int],
    body_parentid: wp.array[int],
    body_mocapid: wp.array[int],
    body_pos: wp.array2d[wp.vec3],
    body_quat: wp.array2d[wp.quat],
    geom_pos: wp.array2d[wp.vec3],
    geom_quat: wp.array2d[wp.quat],
    mocap_quat: wp.array2d[wp.quat],
    mocap_twist: wp.array2d[wp.spatial_vector],
    geom_surfacevel: wp.array2d[wp.spatial_vector],
):
    """Give MuJoCo's own contacts each mocap root's twist as the surface velocity of the geoms fixed to it.

    MuJoCo reads ``geom_surfacevel`` in the geom frame, about the geom origin.
    """
    worldid, i = wp.tid()
    geom = mocap_geom[i]
    # Pose of the geom in the frame of its mocap root.
    pos = geom_pos[worldid, geom]
    quat = quat_wxyz_to_xyzw(geom_quat[worldid, geom])
    body = geom_bodyid[geom]
    while body_mocapid[body] < 0:
        rot = quat_wxyz_to_xyzw(body_quat[worldid, body])
        pos = body_pos[worldid, body] + wp.quat_rotate(rot, pos)
        quat = rot * quat
        body = body_parentid[body]
    mocap = body_mocapid[body]
    twist = mocap_twist[worldid, mocap]
    root_quat = quat_wxyz_to_xyzw(mocap_quat[worldid, mocap])
    angular = wp.quat_rotate_inv(root_quat, wp.spatial_bottom(twist))
    linear = wp.quat_rotate_inv(root_quat, wp.spatial_top(twist)) + wp.cross(angular, pos)
    geom_surfacevel[worldid, geom] = wp.spatial_vector(
        wp.quat_rotate_inv(quat, linear), wp.quat_rotate_inv(quat, angular)
    )


@wp.kernel
def update_kinematic_weld_reference_kernel(
    weld_eq: wp.array[wp.int32],
    eq_obj1id: wp.array[int],
    eq_active: wp.array2d[wp.bool],
    body_jntadr: wp.array[int],
    body_jntnum: wp.array[int],
    body_pos: wp.array2d[wp.vec3],
    body_quat: wp.array2d[wp.quat],
    jnt_type: wp.array[int],
    jnt_qposadr: wp.array[int],
    jnt_pos: wp.array2d[wp.vec3],
    jnt_axis: wp.array2d[wp.vec3],
    qpos0: wp.array2d[float],
    qpos: wp.array2d[float],
    # outputs
    eq_data: wp.array2d[vec12],
):
    """Re-center each active kinematic weld on its root's current MuJoCo pose.

    MuJoCo subtracts Jdot*v from weld rows, and its weld Jacobian depends on the residual, so a residual left by
    MuJoCo's own integration would accelerate the root. The pose follows MuJoCo's kinematics for a body whose
    parent is the world. The anchor sits where the joint's velocity is defined: the body origin for free joints,
    the joint position otherwise.
    """
    world, weld = wp.tid()
    eq = weld_eq[weld]
    if not eq_active[world, eq]:
        return

    body = eq_obj1id[eq]
    jnt = body_jntadr[body]
    q = qpos[world]
    anchor = wp.vec3(0.0)
    pos = wp.vec3(0.0)
    rot = wp.quat_identity()
    if jnt_type[jnt] == _JointType.FREE:
        adr = jnt_qposadr[jnt]
        pos = wp.vec3(q[adr], q[adr + 1], q[adr + 2])
        rot = wp.normalize(wp.quat(q[adr + 4], q[adr + 5], q[adr + 6], q[adr + 3]))
    else:
        anchor = jnt_pos[world % jnt_pos.shape[0], jnt]
        pos = body_pos[world % body_pos.shape[0], body]
        rot = quat_wxyz_to_xyzw(body_quat[world % body_quat.shape[0], body])
        for i in range(body_jntnum[body]):
            j = jnt + i
            adr = jnt_qposadr[j]
            local_pos = jnt_pos[world % jnt_pos.shape[0], j]
            x_anchor = wp.quat_rotate(rot, local_pos) + pos
            if jnt_type[j] == _JointType.BALL:
                rot = rot * wp.normalize(wp.quat(q[adr + 1], q[adr + 2], q[adr + 3], q[adr]))
                pos = x_anchor - wp.quat_rotate(rot, local_pos)
            else:
                axis = jnt_axis[world % jnt_axis.shape[0], j]
                angle = q[adr] - qpos0[world % qpos0.shape[0], adr]
                if jnt_type[j] == _JointType.SLIDE:
                    pos = pos + wp.quat_rotate(rot, axis) * angle
                else:
                    rot = rot * wp.quat_from_axis_angle(axis, angle)
                    pos = x_anchor - wp.quat_rotate(rot, local_pos)
        rot = wp.normalize(rot)

    # relpose is the world's orientation in the body frame, so the residual starts at identity.
    world_anchor = pos + wp.quat_rotate(rot, anchor)
    data = eq_data[world, eq]
    for i in range(3):
        data[i] = world_anchor[i]
        data[3 + i] = anchor[i]
    data[6] = rot[3]
    data[7] = -rot[0]
    data[8] = -rot[1]
    data[9] = -rot[2]
    eq_data[world, eq] = data


@wp.kernel
def update_jnt_properties_kernel(
    mjc_jnt_to_newton_dof: wp.array2d[wp.int32],
    joint_limit_lower: wp.array[float],
    joint_limit_upper: wp.array[float],
    joint_effort_limit: wp.array[float],
    solimplimit: wp.array[vec5],
    joint_stiffness: wp.array[float],
    limit_margin: wp.array[float],
    jnt_type: wp.array[int],
    jnt_qposadr: wp.array[int],
    qpos0: wp.array2d[float],
    # outputs
    jnt_solimp: wp.array2d[vec5],
    jnt_stiffness: wp.array2d[float],
    jnt_margin: wp.array2d[float],
    jnt_range: wp.array2d[wp.vec2],
    jnt_actfrcrange: wp.array2d[wp.vec2],
):
    """Update MuJoCo joint properties from Newton DOF properties.

    Iterates over MuJoCo joints [world, jnt], looks up Newton DOF,
    and copies joint-level properties (limits, stiffness, solimp).

    ``jnt_solref`` for joint limits is **not** written here. This kernel writes
    the current ``jnt_solimp`` values; ``update_jnt_solref_from_invweight0_kernel``
    runs later using the cached ``dof_invweight0``, refreshed first if inertia
    or reference poses also changed.
    """
    world, mjc_jnt = wp.tid()
    newton_dof = mjc_jnt_to_newton_dof[world, mjc_jnt]
    if newton_dof < 0:
        return

    # Update solimplimit
    if solimplimit:
        jnt_solimp[world, mjc_jnt] = solimplimit[newton_dof]

    # Update passive stiffness
    if joint_stiffness:
        jnt_stiffness[world, mjc_jnt] = joint_stiffness[newton_dof]

    # Update limit margin
    if limit_margin:
        jnt_margin[world, mjc_jnt] = limit_margin[newton_dof]

    ref = float(0.0)
    if jnt_type[mjc_jnt] >= _JointType.SLIDE:
        ref = qpos0[world, jnt_qposadr[mjc_jnt]]
    jnt_range[world, mjc_jnt] = wp.vec2(joint_limit_lower[newton_dof] + ref, joint_limit_upper[newton_dof] + ref)
    # update joint actuator force range (effort limit)
    effort_limit = joint_effort_limit[newton_dof]
    jnt_actfrcrange[world, mjc_jnt] = wp.vec2(-effort_limit, effort_limit)


@wp.kernel
def update_jnt_reference_kernel(
    mjc_jnt_to_newton_dof: wp.array2d[int],
    jnt_type: wp.array[int],
    jnt_qposadr: wp.array[int],
    qpos0: wp.array2d[float],
    dof_ref: wp.array[float],
    jnt_range: wp.array2d[wp.vec2],
):
    """Shift scalar joint limits to a new reference without changing their relative bounds."""
    world, jnt = wp.tid()
    dof = mjc_jnt_to_newton_dof[world, jnt]
    if dof < 0 or jnt_type[jnt] < _JointType.SLIDE:
        return
    ref = float(0.0)
    if dof_ref:
        ref = dof_ref[dof]
    delta = ref - qpos0[world, jnt_qposadr[jnt]]
    jnt_range[world, jnt] = jnt_range[world, jnt] + wp.vec2(delta, delta)


@wp.kernel
def update_joint_transforms_kernel(
    mjc_jnt_to_newton_jnt: wp.array2d[wp.int32],
    mjc_jnt_to_newton_dof: wp.array2d[wp.int32],
    mjc_jnt_bodyid: wp.array[wp.int32],
    mjc_jnt_type: wp.array[wp.int32],
    # Newton model data (joint-indexed)
    newton_joint_X_p: wp.array[wp.transform],
    newton_joint_X_c: wp.array[wp.transform],
    # Newton model data (DOF-indexed)
    newton_joint_axis: wp.array[wp.vec3],
    # outputs
    jnt_pos: wp.array2d[wp.vec3],
    jnt_axis: wp.array2d[wp.vec3],
    body_pos: wp.array2d[wp.vec3],
    body_quat: wp.array2d[wp.quat],
):
    """Update MuJoCo joint transforms and body positions from Newton joint data.

    Iterates over MuJoCo joints [world, jnt]. For each joint:
    - Updates MuJoCo body_pos/body_quat from Newton joint transforms
    - Updates MuJoCo jnt_pos and jnt_axis

    Free joints are skipped because their motion is encoded directly in qpos/qvel.
    """
    world, mjc_jnt = wp.tid()

    # Get the Newton joint index for this MuJoCo joint (for joint-indexed arrays)
    newton_jnt = mjc_jnt_to_newton_jnt[world, mjc_jnt]
    if newton_jnt < 0:
        return

    # Get the Newton DOF for this MuJoCo joint (for DOF-indexed arrays like axis)
    newton_dof = mjc_jnt_to_newton_dof[world, mjc_jnt]

    # Skip free joints
    jtype = mjc_jnt_type[mjc_jnt]
    if jtype == _JointType.FREE:
        return

    # Get transforms from Newton (indexed by Newton joint)
    child_xform = newton_joint_X_c[newton_jnt]
    parent_xform = newton_joint_X_p[newton_jnt]

    # Update body pos and quat from parent joint transform
    tf = parent_xform * wp.transform_inverse(child_xform)

    # Get the MuJoCo body for this joint and update its transform
    mjc_body = mjc_jnt_bodyid[mjc_jnt]
    body_pos[world, mjc_body] = tf.p
    body_quat[world, mjc_body] = quat_xyzw_to_wxyz(tf.q)

    # Only hinge and slide joints use a motion axis.
    if newton_dof >= 0 and jtype >= _JointType.SLIDE:
        axis = newton_joint_axis[newton_dof]
        jnt_axis[world, mjc_jnt] = wp.quat_rotate(child_xform.q, axis)
    jnt_pos[world, mjc_jnt] = child_xform.p


@wp.kernel
def update_jointless_body_transforms_kernel(
    mjc_body_ids: wp.array[wp.int32],
    body_to_newton_jnt: wp.array2d[wp.int32],
    newton_joint_X_p: wp.array[wp.transform],
    newton_joint_X_c: wp.array[wp.transform],
    body_pos: wp.array2d[wp.vec3],
    body_quat: wp.array2d[wp.quat],
):
    """Update relative poses of bodies that have no MuJoCo joint."""
    world, idx = wp.tid()
    joint = body_to_newton_jnt[world, idx]
    tf = newton_joint_X_p[joint] * wp.transform_inverse(newton_joint_X_c[joint])
    mjc_body = mjc_body_ids[idx]
    body_pos[world, mjc_body] = tf.p
    body_quat[world, mjc_body] = quat_xyzw_to_wxyz(tf.q)


@wp.kernel
def update_model_properties_kernel(
    # Newton model properties
    gravity_src: wp.array[wp.vec3],
    option_world: int,
    # MuJoCo model properties
    gravity_dst: wp.array[wp.vec3f],
):
    world_idx = wp.tid()
    # A single MuJoCo world that simulates global world -1 (option_world < 0) uses its gravity.
    gravity_dst[world_idx] = gravity_src[wp.where(option_world < 0, option_world, world_idx)]


@wp.kernel
def update_geom_properties_kernel(
    shape_mu: wp.array[float],
    shape_ke: wp.array[float],
    shape_kd: wp.array[float],
    shape_size: wp.array[wp.vec3f],
    shape_transform: wp.array[wp.transform],
    mjc_geom_to_newton_shape: wp.array2d[wp.int32],
    geom_type: wp.array[int],
    GEOM_TYPE_MESH: int,
    GEOM_TYPE_HFIELD: int,
    GEOM_TYPE_SPHERE: int,
    GEOM_TYPE_CAPSULE: int,
    GEOM_TYPE_ELLIPSOID: int,
    GEOM_TYPE_CYLINDER: int,
    GEOM_TYPE_BOX: int,
    geom_dataid: wp.array2d[int],
    mesh_pos: wp.array[wp.vec3],
    mesh_quat: wp.array[wp.quat],
    shape_hfield_offset: wp.array[float],
    shape_mu_torsional: wp.array[float],
    shape_mu_rolling: wp.array[float],
    shape_material_friction_mode: wp.array[wp.int32],
    shape_geom_solimp: wp.array[vec5],
    shape_mjc_solref: wp.array[wp.vec2f],
    shape_mjc_solref_mode: wp.array[wp.int32],
    shape_margin: wp.array[float],
    shape_gap: wp.array[float],
    # outputs
    geom_friction: wp.array2d[wp.vec3f],
    geom_solref: wp.array2d[wp.vec2f],
    geom_size: wp.array2d[wp.vec3f],
    geom_pos: wp.array2d[wp.vec3f],
    geom_quat: wp.array2d[wp.quatf],
    geom_solimp: wp.array2d[vec5],
    geom_gap: wp.array2d[float],
    geom_margin: wp.array2d[float],
    geom_aabb: wp.array3d[wp.vec3f],
    geom_rbound: wp.array2d[float],
):
    """Update MuJoCo geom properties from Newton shape properties.

    Iterates over MuJoCo geoms [world, geom], looks up Newton shape index,
    and copies shape properties to geom properties.

    Note: geom_aabb and geom_rbound are recomputed for primitive geoms only;
    other geoms keep the bounds compiled by MuJoCo.

    Note: geom_margin and geom_gap are forwarded directly from shape_margin and
    shape_gap (MuJoCo 3.9+ semantics: gap widens the detection envelope without
    affecting force generation).
    """
    world, geom_idx = wp.tid()

    shape_idx = mjc_geom_to_newton_shape[world, geom_idx]
    if shape_idx < 0:
        return

    # update friction (slide, torsion, roll)
    mu = shape_mu[shape_idx]
    torsional = shape_mu_torsional[shape_idx]
    rolling = shape_mu_rolling[shape_idx]
    if shape_material_friction_mode:
        # condim 6 without torsional friction
        if shape_material_friction_mode[shape_idx] == int(ShapeFrictionMode.SLIDING_ROLLING):
            torsional = MJ_MINMU
    geom_friction[world, geom_idx] = wp.vec3f(mu, torsional, rolling)

    # geom_solref per shape_mjc_solref_mode. See docs/solvers/mujoco.rst
    # > "Shape-material contact stiffness and damping". FORCE_SPACE and
    # MJCF_DEFAULT both write the legacy convert_solref round-trip here;
    # FORCE_SPACE additionally triggers the per-contact override in
    # convert_newton_contacts_to_mjwarp_kernel.
    if shape_mjc_solref_mode and shape_mjc_solref:
        mode = shape_mjc_solref_mode[shape_idx]
        if mode == SOLREF_MODE_RAW:
            geom_solref[world, geom_idx] = shape_mjc_solref[shape_idx]
        else:
            geom_solref[world, geom_idx] = convert_solref(shape_ke[shape_idx], shape_kd[shape_idx], 1.0, 1.0)
    else:
        geom_solref[world, geom_idx] = convert_solref(shape_ke[shape_idx], shape_kd[shape_idx], 1.0, 1.0)

    # update geom_solimp from custom attribute
    if shape_geom_solimp:
        geom_solimp[world, geom_idx] = shape_geom_solimp[shape_idx]

    geom_gap[world, geom_idx] = shape_gap[shape_idx]
    geom_margin[world, geom_idx] = shape_margin[shape_idx]

    size = shape_size[shape_idx]
    gtype = geom_type[geom_idx]
    # Per-world mesh bounds are compiled from the scaled vertices.
    if gtype != GEOM_TYPE_MESH or geom_dataid.shape[0] == 1:
        geom_size[world, geom_idx] = size
    # Mirrors mj_setConst; TODO: use mujoco_warp.set_const(FIXED) once it computes bounds.
    half = size
    rbound = -1.0
    if gtype == GEOM_TYPE_SPHERE:
        half = wp.vec3f(size[0])
        rbound = size[0]
    elif gtype == GEOM_TYPE_CAPSULE:
        half = wp.vec3f(size[0], size[0], size[0] + size[1])
        rbound = size[0] + size[1]
    elif gtype == GEOM_TYPE_CYLINDER:
        half = wp.vec3f(size[0], size[0], size[1])
        rbound = wp.sqrt(size[0] * size[0] + size[1] * size[1])
    elif gtype == GEOM_TYPE_ELLIPSOID:
        rbound = wp.max(wp.max(size[0], size[1]), size[2])
    elif gtype == GEOM_TYPE_BOX:
        rbound = wp.length(size)
    if rbound >= 0.0:
        geom_aabb[world, geom_idx, 0] = wp.vec3f(0.0)
        geom_aabb[world, geom_idx, 1] = half
        geom_rbound[world, geom_idx] = rbound

    # update position and orientation

    # get shape transform
    tf = shape_transform[shape_idx]

    # check if this is a mesh geom and apply mesh transformation
    if geom_type[geom_idx] == GEOM_TYPE_MESH:
        mesh_id = geom_dataid[world % geom_dataid.shape[0], geom_idx]
        mesh_p = mesh_pos[mesh_id]
        mesh_q = mesh_quat[mesh_id]
        mesh_tf = wp.transform(mesh_p, quat_wxyz_to_xyzw(mesh_q))
        tf = tf * mesh_tf
    elif geom_type[geom_idx] == GEOM_TYPE_HFIELD:
        # MuJoCo elevations start at the geom origin, Newton's at min_z along
        # the heightfield's own z axis, scaled as at construction.
        tf = tf * wp.transform(wp.vec3(0.0, 0.0, shape_hfield_offset[shape_idx]), wp.quat_identity())

    # store position and orientation
    geom_pos[world, geom_idx] = tf.p
    geom_quat[world, geom_idx] = quat_xyzw_to_wxyz(tf.q)


@wp.kernel
def update_site_properties_kernel(
    shape_transform: wp.array[wp.transform],
    shape_scale: wp.array[wp.vec3],
    site_to_shape: wp.array2d[wp.int32],
    site_pos: wp.array2d[wp.vec3],
    site_quat: wp.array2d[wp.quat],
    site_size: wp.array2d[wp.vec3],
):
    """Update MuJoCo site poses and sizes from Newton shape properties."""
    world, site = wp.tid()
    shape = site_to_shape[world, site]
    if shape < 0:
        return

    tf = shape_transform[shape]
    site_pos[world, site] = tf.p
    site_quat[world, site] = quat_xyzw_to_wxyz(tf.q)

    scale = shape_scale[shape]
    # Mirror export: fill zero components with the first positive one.
    nonzero = 0.0
    if scale[0] > 0.0:
        nonzero = scale[0]
    elif scale[1] > 0.0:
        nonzero = scale[1]
    elif scale[2] > 0.0:
        nonzero = scale[2]
    if nonzero > 0.0:
        site_size[world, site] = wp.vec3(
            wp.where(scale[0] == 0.0, nonzero, scale[0]),
            wp.where(scale[1] == 0.0, nonzero, scale[1]),
            wp.where(scale[2] == 0.0, nonzero, scale[2]),
        )
    else:
        site_size[world, site] = wp.vec3(0.01, 0.01, 0.01)


@wp.kernel
def sync_static_geom_xposes_kernel(
    geom_bodyid: wp.array[int],
    body_weldid: wp.array[int],
    geom_pos: wp.array2d[wp.vec3],
    geom_quat: wp.array2d[wp.quat],
    body_xpos: wp.array2d[wp.vec3],
    body_xquat: wp.array2d[wp.quat],
    geom_xpos: wp.array2d[wp.vec3],
    geom_xquat: wp.array2d[wp.quat],
):
    """Refresh per-world poses for geoms on bodies welded to the world."""
    world, geom = wp.tid()
    body = geom_bodyid[geom]
    if body_weldid[body] != 0:
        return

    body_q = quat_wxyz_to_xyzw(body_xquat[world, body])
    geom_q = quat_wxyz_to_xyzw(geom_quat[world, geom])
    geom_xpos[world, geom] = body_xpos[world, body] + wp.quat_rotate(body_q, geom_pos[world, geom])
    geom_xquat[world, geom] = quat_xyzw_to_wxyz(body_q * geom_q)


@wp.kernel
def sync_site_xposes_kernel(
    site_bodyid: wp.array[int],
    site_pos: wp.array2d[wp.vec3],
    site_quat: wp.array2d[wp.quat],
    body_xpos: wp.array2d[wp.vec3],
    body_xquat: wp.array2d[wp.quat],
    site_xpos: wp.array2d[wp.vec3],
    site_xquat: wp.array2d[wp.quat],
):
    """Refresh derived site poses after per-world model updates."""
    world, site = wp.tid()
    body = site_bodyid[site]
    body_q = quat_wxyz_to_xyzw(body_xquat[world, body])
    site_q = quat_wxyz_to_xyzw(site_quat[world, site])
    site_xpos[world, site] = body_xpos[world, body] + wp.quat_rotate(body_q, site_pos[world, site])
    site_xquat[world, site] = quat_xyzw_to_wxyz(body_q * site_q)


@wp.kernel
def update_joint_limit_solref_mode_kernel(
    joint_limit_ke: wp.array[float],
    joint_limit_kd: wp.array[float],
    joint_limit_solref_mode: wp.array[wp.int32],
    joint_limit_ke_snapshot: wp.array[float],
    joint_limit_kd_snapshot: wp.array[float],
    solreflimit_mode_snapshot: wp.array[wp.int32],
):
    """Promote edited MJCF-default limit gains and retain their history during graph replay."""
    dof = wp.tid()
    ke = joint_limit_ke[dof]
    kd = joint_limit_kd[dof]
    mode = joint_limit_solref_mode[dof]
    if (
        mode == SOLREF_MODE_MJCF_DEFAULT
        and solreflimit_mode_snapshot[dof] == SOLREF_MODE_MJCF_DEFAULT
        and (ke != joint_limit_ke_snapshot[dof] or kd != joint_limit_kd_snapshot[dof])
    ):
        mode = SOLREF_MODE_FORCE_SPACE
        joint_limit_solref_mode[dof] = mode

    joint_limit_ke_snapshot[dof] = ke
    joint_limit_kd_snapshot[dof] = kd
    solreflimit_mode_snapshot[dof] = mode


@wp.kernel
def update_jnt_solref_from_invweight0_kernel(
    mjc_jnt_to_newton_dof: wp.array2d[wp.int32],
    joint_limit_ke: wp.array[float],
    joint_limit_kd: wp.array[float],
    joint_limit_solref: wp.array[wp.vec2],
    joint_limit_solref_mode: wp.array[wp.int32],
    jnt_dofadr: wp.array[wp.int32],
    dof_invweight0: wp.array2d[float],
    jnt_solimp: wp.array2d[vec5],
    # outputs
    jnt_solref: wp.array2d[wp.vec2],
):
    """Scale joint-limit ``jnt_solref`` so MuJoCo's ``k_eff`` matches Newton's ``limit_ke``/``limit_kd``.

    Newton's ``joint_limit_ke``/``joint_limit_kd`` are force-space
    stiffness and damping (N·m/rad, N·m·s/rad for revolute joints). MuJoCo's
    limit constraint uses ``k_eff = k / (invweight * (1 - dmax))`` where
    ``invweight = dof_invweight0`` for the DOF that owns this joint. Pre-scaling
    ``solref`` by ``dof_invweight0 * (1 - dmax)`` cancels that scaling so the
    simulated restoring torque matches the user-specified ``limit_ke`` /
    ``limit_kd``.

    The force-space path converts the scaled direct stiffness/damping pair to
    MuJoCo's positive ``(timeconst, dampratio)`` convention. This lets MuJoCo's
    ``refsafe`` clamp soften constraints that are too stiff for the timestep.
    When ``ke <= 0`` or ``kd <= 0``, Newton restores MuJoCo's default
    ``(0.02, 1.0)`` pair so runtime disablement matches a fresh model compiled
    without ``solreflimit``. MJCF-imported raw ``solreflimit`` values are
    forwarded unchanged when present; MJCF joints that rely on the implicit
    default keep MuJoCo's native ``(0.02, 1.0)`` until ``joint_limit_ke`` /
    ``joint_limit_kd`` are changed by the user.
    ``dof_invweight0`` is only valid after MuJoCo's ``set_const_0`` /
    ``mj_setConst`` has run, so this kernel must be launched from
    :meth:`SolverMuJoCo.notify_model_changed` after those calls (and once at
    initialisation right after ``put_model``).

    Args:
        mjc_jnt_to_newton_dof: ``[world, mjc_jnt] → newton_dof`` mapping, ``-1``
            for unmapped MuJoCo joints (e.g. injected internal constraints).
        joint_limit_ke: Newton force-space limit stiffness per DOF
            [N/m or N·m/rad].
        joint_limit_kd: Newton force-space limit damping per DOF
            [N·s/m or N·m·s/rad].
        joint_limit_solref: Optional authored ``mujoco.solreflimit`` per DOF;
            forwarded unchanged when ``joint_limit_solref_mode`` indicates
            ``SOLREF_MODE_RAW``.
        joint_limit_solref_mode: Optional ``mujoco.solreflimit_mode`` per DOF
            (``SOLREF_MODE_FORCE_SPACE`` / ``SOLREF_MODE_RAW`` /
            ``SOLREF_MODE_MJCF_DEFAULT``).
        jnt_dofadr: Per-``mjc_jnt`` index of the first DOF in MuJoCo's flat
            ``qvel`` layout; used to look up ``dof_invweight0`` for the joint's
            owning DOF.
        dof_invweight0: Frozen ``mean_diag(J · M⁻¹ · J')`` per DOF [1/kg],
            shape ``[world, dof]``; valid only after ``mj_setConst``.
        jnt_solimp: MuJoCo limit ``solimp`` per joint, shape ``[world, mjc_jnt]``
            with component ``[..., 1]`` carrying ``dmax``.
        jnt_solref: Output ``solref`` per joint, shape ``[world, mjc_jnt]``,
            written in MuJoCo's positive ``(timeconst, dampratio)`` convention.
    """
    world, mjc_jnt = wp.tid()
    newton_dof = mjc_jnt_to_newton_dof[world, mjc_jnt]
    if newton_dof < 0:
        return

    # When ``joint_limit_solref_mode`` is present it is authoritative: only
    # ``SOLREF_MODE_RAW`` forwards the authored ``mujoco.solreflimit`` value
    # unscaled. Otherwise (legacy back-compat without the mode field) we fall
    # back to inferring intent from a non-zero ``solreflimit``.
    solref_mode = SOLREF_MODE_FORCE_SPACE
    mode_present = False
    if joint_limit_solref_mode:
        mode_present = True
        solref_mode = joint_limit_solref_mode[newton_dof]

    if joint_limit_solref:
        raw_solref = joint_limit_solref[newton_dof]
        if mode_present:
            if solref_mode == SOLREF_MODE_RAW:
                jnt_solref[world, mjc_jnt] = raw_solref
                return
        else:
            raw_solref_is_set = raw_solref[0] != 0.0 or raw_solref[1] != 0.0
            if raw_solref_is_set:
                jnt_solref[world, mjc_jnt] = raw_solref
                return

    if solref_mode == SOLREF_MODE_MJCF_DEFAULT:
        jnt_solref[world, mjc_jnt] = wp.vec2(DEFAULT_LIMIT_SOLREF_TIMECONST, DEFAULT_LIMIT_SOLREF_DAMPRATIO)
        return

    ke = joint_limit_ke[newton_dof]
    kd = joint_limit_kd[newton_dof]
    if ke <= 0.0 or kd <= 0.0:
        # Restore MuJoCo's compiled default so runtime ``ke -> 0`` or ``kd -> 0``
        # updates behave the same as a fresh model built without a custom limit
        # solref. Without the ``kd <= 0`` guard, a ``(ke>0, kd=0)`` pair would
        # produce an infinite time constant in the positive solref conversion.
        jnt_solref[world, mjc_jnt] = wp.vec2(DEFAULT_LIMIT_SOLREF_TIMECONST, DEFAULT_LIMIT_SOLREF_DAMPRATIO)
        return

    dof_idx = jnt_dofadr[mjc_jnt]
    invw = dof_invweight0[world, dof_idx]
    dmax = jnt_solimp[world, mjc_jnt][1]

    factor = float(1.0)
    if invw > 0.0 and dmax < 1.0:
        factor = invw * (1.0 - dmax)

    direct_stiffness = wp.max(ke * factor, FLOAT64_EPS)
    direct_damping = wp.max(kd * factor, FLOAT64_EPS)
    jnt_solref[world, mjc_jnt] = convert_solref(direct_stiffness, direct_damping, 1.0, 1.0)


@wp.kernel
def copy_actuator_moment_kernel(
    actuator: int,
    moment_rownnz: wp.array2d[int],
    moment_rowadr: wp.array2d[int],
    moment_colind: wp.array2d[int],
    actuator_moment: wp.array2d[float],
    moment_out: wp.array2d[float],
):
    """Scatter one row of MuJoCo Warp's sparse actuator moment into a dense ``[world, nv]`` array."""
    world = wp.tid()
    for i in range(moment_out.shape[1]):
        moment_out[world, i] = 0.0
    adr = moment_rowadr[world, actuator]
    for i in range(moment_rownnz[world, actuator]):
        moment_out[world, moment_colind[world, adr + i]] = actuator_moment[world, adr + i]


@wp.kernel
def capture_actuator_dampratio_kernel(
    actuators: wp.array[wp.int32],
    actuator_gainprm: wp.array2d[vec10],
    actuator_biasprm: wp.array2d[vec10],
    # outputs
    dampratio_out: wp.array2d[float],
):
    """Store each position-like actuator's ``dampratio`` placeholder (a positive ``biasprm[2]``), or zero."""
    world, i = wp.tid()
    actuator = actuators[i]
    kp = actuator_gainprm[world % actuator_gainprm.shape[0], actuator][0]
    bias = actuator_biasprm[world, actuator]
    ratio = float(0.0)
    if bias[2] > 0.0 and wp.abs(kp + bias[1]) <= FLOAT64_EPS:
        ratio = bias[2]
    dampratio_out[world, actuator] = ratio


@wp.func
def _dampratio_damping(ratio: float, kp: float, inv_weight: float):
    """Return the damping for a ``dampratio`` given the inverse reflected inertia ``J M^-1 J^T``, as MuJoCo's compiler."""
    inertia = float(0.0)
    if inv_weight > FLOAT64_EPS:
        inertia = 1.0 / inv_weight
    return ratio * 2.0 * wp.sqrt(kp * inertia)


@wp.kernel
def resolve_actuator_dampratio_invweight_kernel(
    actuators: wp.array[wp.int32],
    actuator_dofs: wp.array[wp.int32],
    actuator_tendons: wp.array[wp.int32],
    dampratio: wp.array2d[float],
    actuator_gainprm: wp.array2d[vec10],
    actuator_gear: wp.array2d[wp.spatial_vector],
    dof_invweight0: wp.array2d[float],
    tendon_invweight0: wp.array2d[float],
    # outputs
    actuator_biasprm: wp.array2d[vec10],
):
    """Resolve ``dampratio`` on scalar-joint and tendon actuators from ``set_const_0``'s exact inverse weights."""
    world, i = wp.tid()
    actuator = actuators[i]
    ratio = dampratio[world, actuator]
    if ratio <= 0.0:
        return
    inv_weight = float(0.0)
    if actuator_dofs[i] >= 0:
        inv_weight = dof_invweight0[world % dof_invweight0.shape[0], actuator_dofs[i]]
    else:
        inv_weight = tendon_invweight0[world % tendon_invweight0.shape[0], actuator_tendons[i]]
    gear = actuator_gear[world % actuator_gear.shape[0], actuator][0]
    kp = actuator_gainprm[world % actuator_gainprm.shape[0], actuator][0]
    bias = actuator_biasprm[world, actuator]
    bias[2] = -_dampratio_damping(ratio, kp, gear * gear * inv_weight)
    actuator_biasprm[world, actuator] = bias


@wp.kernel
def resolve_actuator_dampratio_kernel(
    actuator: int,
    dampratio: wp.array2d[float],
    actuator_gainprm: wp.array2d[vec10],
    moment: wp.array2d[float],
    inv_mass_moment: wp.array2d[float],
    # outputs
    actuator_biasprm: wp.array2d[vec10],
):
    """Convert a ``dampratio`` to damping using the reflected inertia ``1 / (J M^-1 J^T)``, as MuJoCo's compiler."""
    world = wp.tid()
    ratio = dampratio[world, actuator]
    if ratio <= 0.0:
        return
    inv_weight = float(0.0)
    for i in range(moment.shape[1]):
        inv_weight += moment[world, i] * inv_mass_moment[world, i]
    bias = actuator_biasprm[world, actuator]
    kp = actuator_gainprm[world % actuator_gainprm.shape[0], actuator][0]
    bias[2] = -_dampratio_damping(ratio, kp, inv_weight)
    actuator_biasprm[world, actuator] = bias


@wp.kernel(enable_backward=False)
def update_tendon_limit_gains_kernel(
    tendon_mapping: wp.array2d[wp.int32],
    solref_mode: wp.array[wp.int32],
    limit_ke: wp.array[float],
    limit_kd: wp.array[float],
    authored_solref: wp.array[wp.vec2],
    authored_range: wp.array[wp.vec2],
    invweight0: wp.array2d[float],
    solimp: wp.array2d[vec5],
    solref: wp.array2d[wp.vec2],
    tendon_range: wp.array2d[wp.vec2],
):
    """Convert tendon force gains after MuJoCo recomputes inverse inertia."""
    world, tendon = wp.tid()
    source = tendon_mapping[world, tendon]
    if source < 0:
        return

    invw = invweight0[world, tendon]
    dmax = solimp[world, tendon][1]
    factor = float(1.0)
    if invw > 0.0 and dmax < 1.0:
        factor = invw * (1.0 - dmax)
    tendon_range[world, tendon] = authored_range[source]
    solref[world, tendon] = authored_solref[source]
    mode = solref_mode[source]
    if mode == SOLREF_MODE_MJCF_DEFAULT:
        solref[world, tendon] = wp.vec2(DEFAULT_LIMIT_SOLREF_TIMECONST, DEFAULT_LIMIT_SOLREF_DAMPRATIO)
    if mode != SOLREF_MODE_FORCE_SPACE:
        # Report physical gains for readback/randomization without changing native dynamics.
        raw = solref[world, tendon]
        stiffness = wp.max(-raw[0], 0.0)
        damping = wp.max(-raw[1], 0.0)
        if raw[0] > 0.0 and raw[1] > 0.0:
            stiffness = 1.0 / (raw[0] * raw[0] * raw[1] * raw[1])
            damping = 2.0 / raw[0]
        if factor > 0.0:
            limit_ke[source] = stiffness / factor
            limit_kd[source] = damping / factor
        return
    ke = limit_ke[source]
    if ke == 0.0:
        # Removing the row also removes its acceleration-dependent constraint force.
        tendon_range[world, tendon] = wp.vec2(-wp.inf, wp.inf)
        return

    stiffness = ke * factor
    damping = limit_kd[source] * factor
    if damping > 0.0:
        solref[world, tendon] = convert_solref(stiffness, damping, 1.0, 1.0)
    else:
        # The direct convention represents an undamped spring without a default fallback.
        solref[world, tendon] = wp.vec2(-stiffness, 0.0)


@wp.kernel(enable_backward=False)
def create_inverse_shape_mapping_kernel(
    mjc_geom_to_newton_shape: wp.array2d[wp.int32],
    # output
    newton_shape_to_mjc_geom: wp.array[wp.int32],
):
    """
    Create partial inverse mapping from Newton shape index to MuJoCo geom index.

    Note: The full inverse mapping (Newton [shape] -> MuJoCo [world, geom]) is not possible because
    shape-to-geom is one-to-many: the same global Newton shape maps to one MuJoCo geom in every
    world. This kernel only stores the geom index; world ID is computed from body indices
    in the contact conversion kernel.
    """
    world, geom_idx = wp.tid()
    newton_shape_idx = mjc_geom_to_newton_shape[world, geom_idx]
    if newton_shape_idx >= 0:
        newton_shape_to_mjc_geom[newton_shape_idx] = geom_idx


@wp.kernel
def update_eq_properties_kernel(
    mjc_eq_to_newton_eq: wp.array2d[wp.int32],
    eq_solref: wp.array[wp.vec2],
    eq_solimp: wp.array[vec5],
    # outputs
    eq_solref_out: wp.array2d[wp.vec2],
    eq_solimp_out: wp.array2d[vec5],
):
    """Update MuJoCo equality constraint properties from Newton equality constraint properties.

    Iterates over MuJoCo equality constraints [world, eq], looks up Newton eq constraint,
    and copies solref and solimp.
    """
    world, mjc_eq = wp.tid()
    newton_eq = mjc_eq_to_newton_eq[world, mjc_eq]
    if newton_eq < 0:
        return

    if eq_solref:
        eq_solref_out[world, mjc_eq] = eq_solref[newton_eq]

    if eq_solimp:
        eq_solimp_out[world, mjc_eq] = eq_solimp[newton_eq]


@wp.kernel
def update_tendon_properties_kernel(
    mjc_tendon_to_newton_tendon: wp.array2d[wp.int32],
    # Newton tendon properties (inputs)
    tendon_stiffness: wp.array[wp.float32],
    tendon_damping: wp.array[wp.float32],
    tendon_frictionloss: wp.array[wp.float32],
    tendon_range: wp.array[wp.vec2],
    tendon_margin: wp.array[wp.float32],
    tendon_solref_limit: wp.array[wp.vec2],
    tendon_solimp_limit: wp.array[vec5],
    tendon_solref_friction: wp.array[wp.vec2],
    tendon_solimp_friction: wp.array[vec5],
    tendon_armature: wp.array[wp.float32],
    tendon_actfrcrange: wp.array[wp.vec2],
    # MuJoCo tendon properties (outputs)
    tendon_stiffness_out: wp.array2d[wp.float32],
    tendon_damping_out: wp.array2d[wp.float32],
    tendon_frictionloss_out: wp.array2d[wp.float32],
    tendon_range_out: wp.array2d[wp.vec2],
    tendon_margin_out: wp.array2d[wp.float32],
    tendon_solref_lim_out: wp.array2d[wp.vec2],
    tendon_solimp_lim_out: wp.array2d[vec5],
    tendon_solref_fri_out: wp.array2d[wp.vec2],
    tendon_solimp_fri_out: wp.array2d[vec5],
    tendon_armature_out: wp.array2d[wp.float32],
    tendon_actfrcrange_out: wp.array2d[wp.vec2],
):
    """Update MuJoCo tendon properties from Newton tendon custom attributes.

    Iterates over MuJoCo tendons [world, tendon], looks up Newton tendon,
    and copies properties.

    Note: tendon_lengthspring is NOT updated at runtime because it has special
    initialization semantics in MuJoCo (value -1.0 means auto-compute from initial state).
    """
    world, mjc_tendon = wp.tid()
    newton_tendon = mjc_tendon_to_newton_tendon[world, mjc_tendon]
    if newton_tendon < 0:
        return

    if tendon_stiffness:
        tendon_stiffness_out[world, mjc_tendon] = tendon_stiffness[newton_tendon]
    if tendon_damping:
        tendon_damping_out[world, mjc_tendon] = tendon_damping[newton_tendon]
    if tendon_frictionloss:
        tendon_frictionloss_out[world, mjc_tendon] = tendon_frictionloss[newton_tendon]
    if tendon_range:
        tendon_range_out[world, mjc_tendon] = tendon_range[newton_tendon]
    if tendon_margin:
        tendon_margin_out[world, mjc_tendon] = tendon_margin[newton_tendon]
    if tendon_solref_limit:
        tendon_solref_lim_out[world, mjc_tendon] = tendon_solref_limit[newton_tendon]
    if tendon_solimp_limit:
        tendon_solimp_lim_out[world, mjc_tendon] = tendon_solimp_limit[newton_tendon]
    if tendon_solref_friction:
        tendon_solref_fri_out[world, mjc_tendon] = tendon_solref_friction[newton_tendon]
    if tendon_solimp_friction:
        tendon_solimp_fri_out[world, mjc_tendon] = tendon_solimp_friction[newton_tendon]
    if tendon_armature:
        tendon_armature_out[world, mjc_tendon] = tendon_armature[newton_tendon]
    if tendon_actfrcrange:
        tendon_actfrcrange_out[world, mjc_tendon] = tendon_actfrcrange[newton_tendon]


@wp.kernel
def update_eq_data_and_active_kernel(
    mjc_eq_to_newton_eq: wp.array2d[wp.int32],
    # Newton equality constraint data
    eq_constraint_type: wp.array[wp.int32],
    eq_constraint_anchor: wp.array[wp.vec3],
    eq_constraint_relpose: wp.array[wp.transform],
    eq_constraint_polycoef: wp.array2d[wp.float32],
    eq_constraint_torquescale: wp.array[wp.float32],
    eq_constraint_enabled: wp.array[wp.bool],
    # outputs
    eq_data_out: wp.array2d[vec12],
    eq_active_out: wp.array2d[wp.bool],
):
    """Update MuJoCo equality constraint data and active status from Newton properties.

    Iterates over MuJoCo equality constraints [world, eq], looks up Newton eq constraint,
    and copies:
    - eq_data based on constraint type:
      - CONNECT: data[0:3] = anchor
      - JOINT, TENDON: data[0:5] = polycoef
      - WELD: data[0:3] = anchor, data[3:6] = relpose translation, data[6:10] = relpose quaternion, data[10] = torquescale
    - eq_active from model.mujoco equality_constraint_enabled
    """
    world, mjc_eq = wp.tid()
    newton_eq = mjc_eq_to_newton_eq[world, mjc_eq]
    if newton_eq < 0:
        return

    constraint_type = eq_constraint_type[newton_eq]

    # Read existing data to preserve fields we don't update
    data = eq_data_out[world, mjc_eq]

    if constraint_type == EqType.CONNECT:
        # CONNECT: data[0:3] = anchor
        anchor = eq_constraint_anchor[newton_eq]
        data[0] = anchor[0]
        data[1] = anchor[1]
        data[2] = anchor[2]

    elif constraint_type == EqType.JOINT or constraint_type == EqType.TENDON:
        # JOINT/TENDON: data[0:5] = polycoef
        for i in range(5):
            data[i] = eq_constraint_polycoef[newton_eq, i]

    elif constraint_type == EqType.WELD:
        # WELD: data[0:3] = anchor
        anchor = eq_constraint_anchor[newton_eq]
        data[0] = anchor[0]
        data[1] = anchor[1]
        data[2] = anchor[2]

        # A zero quaternion keeps the relpose MuJoCo inferred at construction.
        relpose = eq_constraint_relpose[newton_eq]
        quat = quat_xyzw_to_wxyz(wp.transform_get_rotation(relpose))
        if wp.dot(quat, quat) > 0.0:
            pos = wp.transform_get_translation(relpose)
            data[3] = pos[0]
            data[4] = pos[1]
            data[5] = pos[2]
            for i in range(4):
                data[6 + i] = quat[i]

        # data[10] = torquescale
        data[10] = eq_constraint_torquescale[newton_eq]

    eq_data_out[world, mjc_eq] = data
    eq_active_out[world, mjc_eq] = eq_constraint_enabled[newton_eq]


@wp.kernel
def update_joint_mimic_eq_data_kernel(
    mjc_eq_to_newton_joint_mimic: wp.array2d[wp.int32],
    joint_mimic_coeffs: wp.array[wp.vec2],
    # outputs
    eq_data_out: wp.array2d[vec12],
):
    """Update MuJoCo equality data from joint-owned mimic coefficients."""
    world, mjc_eq = wp.tid()
    follower_joint = mjc_eq_to_newton_joint_mimic[world, mjc_eq]
    if follower_joint < 0:
        return

    coeffs = joint_mimic_coeffs[follower_joint]
    data = eq_data_out[world, mjc_eq]
    data[0] = coeffs[0]
    data[1] = coeffs[1]
    data[2] = 0.0
    data[3] = 0.0
    data[4] = 0.0
    eq_data_out[world, mjc_eq] = data


@wp.func
def mj_body_acceleration(
    body_rootid: wp.array[int],
    xipos_in: wp.array2d[wp.vec3],
    subtree_com_in: wp.array2d[wp.vec3],
    cvel_in: wp.array2d[wp.spatial_vector],
    cacc_in: wp.array2d[wp.spatial_vector],
    worldid: int,
    bodyid: int,
) -> wp.vec3:
    """Compute accelerations for bodies from mjwarp data."""
    cacc = cacc_in[worldid, bodyid]
    cvel = cvel_in[worldid, bodyid]
    offset = xipos_in[worldid, bodyid] - subtree_com_in[worldid, body_rootid[bodyid]]
    ang = wp.spatial_top(cvel)
    lin = wp.spatial_bottom(cvel) - wp.cross(offset, ang)
    acc = wp.spatial_bottom(cacc) - wp.cross(offset, wp.spatial_top(cacc))
    correction = wp.cross(ang, lin)

    return acc + correction


@wp.kernel
def convert_rigid_forces_from_mj_kernel(
    mjc_body_to_newton: wp.array2d[wp.int32],
    # mjw sources
    mjw_body_rootid: wp.array[wp.int32],
    mjw_gravity: wp.array[wp.vec3],
    mjw_xipos: wp.array2d[wp.vec3],
    mjw_subtree_com: wp.array2d[wp.vec3],
    mjw_cacc: wp.array2d[wp.spatial_vector],
    mjw_cvel: wp.array2d[wp.spatial_vector],
    mjw_cint: wp.array2d[wp.spatial_vector],
    # outputs
    body_qdd: wp.array[wp.spatial_vector],
    body_parent_f: wp.array[wp.spatial_vector],
):
    """Update RNE-computed rigid forces from mj_warp com-based forces."""
    world, mjc_body = wp.tid()
    newton_body = mjc_body_to_newton[world, mjc_body]

    if newton_body < 0:
        return

    if body_qdd:
        cacc = mjw_cacc[world, mjc_body]
        qdd_lin = mj_body_acceleration(
            mjw_body_rootid,
            mjw_xipos,
            mjw_subtree_com,
            mjw_cvel,
            mjw_cacc,
            world,
            mjc_body,
        )
        body_qdd[newton_body] = wp.spatial_vector(qdd_lin + mjw_gravity[world], wp.spatial_top(cacc))

    if body_parent_f:
        cint = mjw_cint[world, mjc_body]
        parent_f_ang = wp.spatial_top(cint)
        parent_f_lin = wp.spatial_bottom(cint)

        offset = mjw_xipos[world, mjc_body] - mjw_subtree_com[world, mjw_body_rootid[mjc_body]]

        body_parent_f[newton_body] = wp.spatial_vector(parent_f_lin, parent_f_ang - wp.cross(offset, parent_f_lin))


@wp.kernel
def frictionloss_force_from_efc_kernel(
    nefc: wp.array[wp.int32],
    efc_type: wp.array2d[wp.int32],
    efc_id: wp.array2d[wp.int32],
    efc_force: wp.array2d[wp.float32],
    friction_dof_type: int,
    # output
    qfrc_frictionloss: wp.array2d[wp.float32],
):
    """Scatter the forces of MuJoCo's DOF friction-loss rows into ``[nworld, nv]``."""
    worldid, efcid = wp.tid()
    if efcid >= nefc[worldid]:
        return
    if efc_type[worldid, efcid] != friction_dof_type:
        return
    qfrc_frictionloss[worldid, efc_id[worldid, efcid]] = efc_force[worldid, efcid]


@wp.kernel
def convert_qfrc_from_mj_kernel(
    mjw_qfrc: wp.array2d[wp.float32],
    qpos: wp.array2d[wp.float32],
    joints_per_world: int,
    joint_type: wp.array[wp.int32],
    joint_q_start: wp.array[wp.int32],
    joint_qd_start: wp.array[wp.int32],
    joint_dof_dim: wp.array2d[wp.int32],
    joint_child: wp.array[wp.int32],
    joint_X_c: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    mj_q_start: wp.array[wp.int32],
    mj_qd_start: wp.array[wp.int32],
    # output
    qfrc: wp.array[wp.float32],
):
    """Convert a MuJoCo generalized force [nworld, nv], e.g. qfrc_actuator, into Newton flat DOF array.

    Uses the same joint-based DOF mapping as the coordinate conversion
    kernels. For free joints the wrench is transformed from MuJoCo's
    (origin, body-frame) convention to the CoM/world convention used on the
    MuJoCo side of Newton. For ball joints, the torque is rotated from
    MuJoCo's current child body frame into Newton's parent anchor frame;
    see :func:`apply_mjc_qfrc_kernel` for the inverse map. Other joints
    are copied directly.
    """
    worldid, jntid = wp.tid()

    joint_id = joints_per_world * worldid + jntid

    # Skip loop joints — they have no MuJoCo DOF entries
    q_i = mj_q_start[jntid]
    if q_i < 0:
        return

    qd_i = mj_qd_start[jntid]
    wqd_i = joint_qd_start[joint_id]

    jtype = joint_type[joint_id]

    if jtype == JointType.FREE:
        # MuJoCo qfrc for free joint:
        #   [f_x, f_y, f_z] = linear force at body origin (world frame)
        #   [τ_x, τ_y, τ_z] = torque in body frame
        # Newton convention (dual of velocity transform):
        #   f_lin_newton = f_lin_mujoco            (unchanged)
        #   tau_newton    = R * tau_body - r_com x f_lin

        f_lin = wp.vec3(
            mjw_qfrc[worldid, qd_i + 0],
            mjw_qfrc[worldid, qd_i + 1],
            mjw_qfrc[worldid, qd_i + 2],
        )
        tau_body = wp.vec3(
            mjw_qfrc[worldid, qd_i + 3],
            mjw_qfrc[worldid, qd_i + 4],
            mjw_qfrc[worldid, qd_i + 5],
        )

        # Body rotation (MuJoCo quaternion wxyz)
        rot = wp.quat(
            qpos[worldid, q_i + 4],
            qpos[worldid, q_i + 5],
            qpos[worldid, q_i + 6],
            qpos[worldid, q_i + 3],
        )

        # CoM offset in world frame
        child = joint_child[joint_id]
        com_world = wp.quat_rotate(rot, body_com[child])

        # Rotate torque body -> world and shift reference origin -> CoM
        tau_world = wp.quat_rotate(rot, tau_body) - wp.cross(com_world, f_lin)

        qfrc[wqd_i + 0] = f_lin[0]
        qfrc[wqd_i + 1] = f_lin[1]
        qfrc[wqd_i + 2] = f_lin[2]
        qfrc[wqd_i + 3] = tau_world[0]
        qfrc[wqd_i + 4] = tau_world[1]
        qfrc[wqd_i + 5] = tau_world[2]
    elif jtype == JointType.BALL:
        # Inverse of apply_mjc_qfrc_kernel BALL; same map as the qvel readback in convert_mj_coords_to_warp_kernel.
        q_cj = joint_X_c[joint_id].q
        q_mj = quat_wxyz_to_xyzw(
            wp.quat(qpos[worldid, q_i + 0], qpos[worldid, q_i + 1], qpos[worldid, q_i + 2], qpos[worldid, q_i + 3])
        )
        tau_mj = wp.vec3(
            mjw_qfrc[worldid, qd_i + 0],
            mjw_qfrc[worldid, qd_i + 1],
            mjw_qfrc[worldid, qd_i + 2],
        )
        tau = wp.quat_rotate(wp.quat_inverse(q_cj) * q_mj, tau_mj)
        qfrc[wqd_i + 0] = tau[0]
        qfrc[wqd_i + 1] = tau[1]
        qfrc[wqd_i + 2] = tau[2]
    else:
        axis_count = joint_dof_dim[joint_id, 0] + joint_dof_dim[joint_id, 1]
        for i in range(axis_count):
            qfrc[wqd_i + i] = mjw_qfrc[worldid, qd_i + i]


@wp.func
def free_qacc_mj_to_newton(
    a_origin_world: wp.vec3,
    alpha_body: wp.vec3,
    world_rot: wp.quat,
    q_p: wp.quat,
    w_world: wp.vec3,
    com_body: wp.vec3,
):
    """Convert a MuJoCo FREE-joint acceleration to the time derivative of Newton's ``joint_qd``.

    Differentiates the velocity map of :func:`convert_mj_coords_to_warp_kernel`.
    The angular term is a pure rotation because the frame rotates with the
    angular velocity it maps. The linear term moves the reference point from the
    body origin to the COM, which adds the centripetal acceleration.
    """
    alpha_world = quat_rotate_normalized(world_rot, alpha_body)
    com_world = quat_rotate_normalized(world_rot, com_body)
    a_com_world = a_origin_world + wp.cross(alpha_world, com_world) + wp.cross(w_world, wp.cross(w_world, com_world))
    return quat_rotate_inv_normalized(q_p, a_com_world), quat_rotate_inv_normalized(q_p, alpha_world)


@wp.kernel
def convert_qacc_from_mj_kernel(
    mjw_qacc: wp.array2d[wp.float32],
    joints_per_world: int,
    joint_type: wp.array[wp.int32],
    joint_q_start: wp.array[wp.int32],
    joint_qd_start: wp.array[wp.int32],
    joint_dof_dim: wp.array2d[wp.int32],
    joint_child: wp.array[wp.int32],
    joint_X_p: wp.array[wp.transform],
    joint_X_c: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    body_flags: wp.array[wp.int32],
    joint_q: wp.array[wp.float32],
    joint_qd: wp.array[wp.float32],
    mj_q_start: wp.array[wp.int32],
    mj_qd_start: wp.array[wp.int32],
    # output
    qacc: wp.array[wp.float32],
):
    """Convert a MuJoCo generalized acceleration [nworld, nv] to the time derivative of Newton's ``joint_qd``.

    FREE and BALL frames come from the Newton state ``joint_q``/``joint_qd`` at
    which MuJoCo evaluated the acceleration, since MuJoCo's ``qpos``/``qvel``
    have advanced by the time the step returns. Other joints are copied
    directly. Loop joints, which have no MuJoCo DOFs, and kinematic bodies,
    whose motion the user prescribes, report zero.
    """
    worldid, jntid = wp.tid()
    joint_id = joints_per_world * worldid + jntid
    wq_i = joint_q_start[joint_id]
    wqd_i = joint_qd_start[joint_id]

    if mj_q_start[jntid] < 0 or (body_flags[joint_child[joint_id]] & BodyFlags.KINEMATIC) != 0:
        for i in range(wqd_i, joint_qd_start[joint_id + 1]):
            qacc[i] = 0.0
        return

    qd_i = mj_qd_start[jntid]
    jtype = joint_type[joint_id]

    if jtype == JointType.FREE:
        q_p = wp.transform_get_rotation(joint_X_p[joint_id])
        joint_rot = wp.quat(joint_q[wq_i + 3], joint_q[wq_i + 4], joint_q[wq_i + 5], joint_q[wq_i + 6])
        # Inverse of joint_rot = inv(q_p) * world_rot * q_c in convert_mj_coords_to_warp_kernel.
        world_rot = q_p * joint_rot * wp.quat_inverse(wp.transform_get_rotation(joint_X_c[joint_id]))
        w_world = quat_rotate_normalized(q_p, wp.vec3(joint_qd[wqd_i + 3], joint_qd[wqd_i + 4], joint_qd[wqd_i + 5]))
        a_com, alpha = free_qacc_mj_to_newton(
            wp.vec3(mjw_qacc[worldid, qd_i + 0], mjw_qacc[worldid, qd_i + 1], mjw_qacc[worldid, qd_i + 2]),
            wp.vec3(mjw_qacc[worldid, qd_i + 3], mjw_qacc[worldid, qd_i + 4], mjw_qacc[worldid, qd_i + 5]),
            world_rot,
            q_p,
            w_world,
            body_com[joint_child[joint_id]],
        )
        for i in range(3):
            qacc[wqd_i + i] = a_com[i]
            qacc[wqd_i + 3 + i] = alpha[i]
    elif jtype == JointType.BALL:
        # Newton's ball rotation is mj_to_anchor * q_cj; see convert_mj_coords_to_warp_kernel.
        r = wp.quat(joint_q[wq_i + 0], joint_q[wq_i + 1], joint_q[wq_i + 2], joint_q[wq_i + 3])
        mj_to_anchor = r * wp.quat_inverse(joint_X_c[joint_id].q)
        alpha = quat_rotate_normalized(
            mj_to_anchor, wp.vec3(mjw_qacc[worldid, qd_i + 0], mjw_qacc[worldid, qd_i + 1], mjw_qacc[worldid, qd_i + 2])
        )
        for i in range(3):
            qacc[wqd_i + i] = alpha[i]
    else:
        axis_count = joint_dof_dim[joint_id, 0] + joint_dof_dim[joint_id, 1]
        for i in range(axis_count):
            qacc[wqd_i + i] = mjw_qacc[worldid, qd_i + i]


@wp.kernel
def update_pair_properties_kernel(
    mjc_pair_to_newton_pair: wp.array2d[wp.int32],
    pair_solref_in: wp.array[wp.vec2],
    pair_solreffriction_in: wp.array[wp.vec2],
    pair_solimp_in: wp.array[vec5],
    pair_margin_in: wp.array[float],
    pair_gap_in: wp.array[float],
    pair_friction_in: wp.array[vec5],
    # outputs
    pair_solref_out: wp.array2d[wp.vec2],
    pair_solreffriction_out: wp.array2d[wp.vec2],
    pair_solimp_out: wp.array2d[vec5],
    pair_margin_out: wp.array2d[float],
    pair_gap_out: wp.array2d[float],
    pair_friction_out: wp.array2d[vec5],
):
    """Update MuJoCo contact pair properties from Newton custom attributes.

    Iterates over MuJoCo pairs [world, pair] and copies solver properties
    (solref, solimp, margin, gap, friction) from Newton custom attributes.
    ``mjc_pair_to_newton_pair`` resolves each slot to the Newton row that produced
    it, so a slot is read by the world that authored it: template-world rows are
    resolved by rank within each world, global rows are read by every world at
    their absolute index.
    An unmapped slot is -1 and is left at MuJoCo's own value.
    """
    world, mjc_pair = wp.tid()
    newton_pair = mjc_pair_to_newton_pair[world, mjc_pair]

    if newton_pair < 0:
        return

    if pair_solref_in:
        pair_solref_out[world, mjc_pair] = pair_solref_in[newton_pair]

    if pair_solreffriction_in:
        pair_solreffriction_out[world, mjc_pair] = pair_solreffriction_in[newton_pair]

    if pair_solimp_in:
        pair_solimp_out[world, mjc_pair] = pair_solimp_in[newton_pair]

    if pair_margin_in:
        pair_margin_out[world, mjc_pair] = pair_margin_in[newton_pair]

    if pair_gap_in:
        pair_gap_out[world, mjc_pair] = pair_gap_in[newton_pair]

    if pair_friction_in:
        pair_friction_out[world, mjc_pair] = pair_friction_in[newton_pair]


@wp.kernel(enable_backward=False)
def reset_world_buffers_kernel(
    world_mask: wp.array[wp.bool],
    qacc_warmstart: wp.array2d[wp.float32],
    qfrc_applied: wp.array2d[wp.float32],
    ctrl: wp.array2d[wp.float32],
    act: wp.array2d[wp.float32],
    xfrc_applied: wp.array2d[wp.spatial_vector],
    held_target_q: wp.array2d[wp.float32],
    held_target_qd: wp.array2d[wp.float32],
    held_ball_target: wp.array2d[wp.quat],
):
    """Zero the persistent MuJoCo buffers for the worlds selected by ``world_mask``.

    A ``None`` ``world_mask`` resets every world. Launched over
    ``(world, max_dim)`` where ``max_dim`` covers the widest buffer; each buffer
    is guarded by its own column count. ``qacc_warmstart`` and ``qfrc_applied``
    share the DOF dimension. ``qacc`` is intentionally omitted: the solver
    overwrites it from ``qacc_warmstart`` at the start of every step.
    """
    worldid, i = wp.tid()
    if world_mask and not world_mask[worldid]:
        return
    if i < qacc_warmstart.shape[1]:
        qacc_warmstart[worldid, i] = 0.0
        qfrc_applied[worldid, i] = 0.0
    if i < ctrl.shape[1]:
        ctrl[worldid, i] = 0.0
        if held_target_q:
            held_target_q[worldid, i] = 0.0
            held_target_qd[worldid, i] = 0.0
        if held_ball_target:
            held_ball_target[worldid, i] = wp.quat_identity()
    if i < act.shape[1]:
        act[worldid, i] = 0.0
    if i < xfrc_applied.shape[1]:
        xfrc_applied[worldid, i] = wp.spatial_vector(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


@wp.kernel(enable_backward=False)
def reset_sleeping_state_kernel(
    world_mask: wp.array[wp.bool],
    clear_overflow: int,
    nv: int,
    nbody: int,
    ntree: int,
    awake_value: int,
    sleep_state_static: int,
    sleep_state_awake: int,
    body_rootid: wp.array[wp.int32],
    body_mocapid: wp.array[wp.int32],
    body_treeid: wp.array[wp.int32],
    tree_asleep: wp.array2d[wp.int32],
    tree_awake: wp.array2d[wp.int32],
    body_awake: wp.array2d[wp.int32],
    body_awake_ind: wp.array2d[wp.int32],
    dof_awake_ind: wp.array2d[wp.int32],
    ntree_awake: wp.array[wp.int32],
    nbody_awake: wp.array[wp.int32],
    nv_awake: wp.array[wp.int32],
    overflow: wp.array[wp.int32],
):
    """Wake every tree and rebuild sleep bookkeeping in selected worlds."""
    worldid, elemid = wp.tid()
    if world_mask and not world_mask[worldid]:
        return

    if elemid < ntree:
        tree_asleep[worldid, elemid] = awake_value
        tree_awake[worldid, elemid] = 1

    if elemid < nbody:
        if body_treeid[elemid] < 0:
            rootid = body_rootid[elemid]
            if body_mocapid[rootid] < 0:
                body_awake[worldid, elemid] = sleep_state_static
            else:
                body_awake[worldid, elemid] = sleep_state_awake
        else:
            body_awake[worldid, elemid] = sleep_state_awake
        body_awake_ind[worldid, elemid] = elemid

    if elemid < nv:
        dof_awake_ind[worldid, elemid] = elemid

    if elemid == 0:
        ntree_awake[worldid] = ntree
        nbody_awake[worldid] = nbody
        nv_awake[worldid] = nv
        if clear_overflow:
            overflow[worldid] = 0


@wp.kernel(enable_backward=False)
def restore_sleeping_state_kernel(
    world_mask: wp.array[wp.bool],
    clear_overflow: int,
    nv: int,
    nbody: int,
    ntree: int,
    initial_ntree_awake: int,
    initial_nbody_awake: int,
    initial_nv_awake: int,
    initial_tree_asleep: wp.array[wp.int32],
    initial_tree_awake: wp.array[wp.int32],
    initial_body_awake: wp.array[wp.int32],
    initial_body_awake_ind: wp.array[wp.int32],
    initial_dof_awake_ind: wp.array[wp.int32],
    tree_asleep: wp.array2d[wp.int32],
    tree_awake: wp.array2d[wp.int32],
    body_awake: wp.array2d[wp.int32],
    body_awake_ind: wp.array2d[wp.int32],
    dof_awake_ind: wp.array2d[wp.int32],
    ntree_awake: wp.array[wp.int32],
    nbody_awake: wp.array[wp.int32],
    nv_awake: wp.array[wp.int32],
    overflow: wp.array[wp.int32],
):
    """Restore the initial sleep bookkeeping in selected worlds."""
    worldid, elemid = wp.tid()
    if world_mask and not world_mask[worldid]:
        return

    if elemid < ntree:
        tree_asleep[worldid, elemid] = initial_tree_asleep[elemid]
        tree_awake[worldid, elemid] = initial_tree_awake[elemid]

    if elemid < nbody:
        body_awake[worldid, elemid] = initial_body_awake[elemid]
        body_awake_ind[worldid, elemid] = initial_body_awake_ind[elemid]

    if elemid < nv:
        dof_awake_ind[worldid, elemid] = initial_dof_awake_ind[elemid]

    if elemid == 0:
        ntree_awake[worldid] = initial_ntree_awake
        nbody_awake[worldid] = initial_nbody_awake
        nv_awake[worldid] = initial_nv_awake
        if clear_overflow:
            overflow[worldid] = 0


@wp.kernel(enable_backward=False)
def copy_qpos_and_detect_tree_change_kernel(
    qpos_new: wp.array2d[wp.float32],
    world_mask: wp.array[wp.bool],
    tolerance: float,
    qpos_treeid: wp.array[wp.int32],
    qpos: wp.array2d[wp.float32],
    tree_changed: wp.array2d[wp.int32],
):
    """Copy converted coordinates and flag trees with external pose edits."""
    worldid, i = wp.tid()
    if world_mask and not world_mask[worldid]:
        return
    value = qpos_new[worldid, i]
    if wp.abs(value - qpos[worldid, i]) > tolerance:
        treeid = qpos_treeid[i]
        if treeid >= 0:
            wp.atomic_max(tree_changed, worldid, treeid, 1)
    qpos[worldid, i] = value


@wp.kernel(enable_backward=False)
def wake_changed_trees_kernel(
    tree_changed: wp.array2d[wp.int32],
    ntree: int,
    awake_value: int,
    tree_asleep: wp.array2d[wp.int32],
):
    """Wake edited trees and every tree in their sleeping-island cycles."""
    # Negative values mean awake; non-negative values link the next tree in a
    # sleeping-island cycle. The O(ntree) scan intentionally uses one walker
    # per world because parallel walkers for overlapping edits could overwrite
    # a link before a peer reads it.
    worldid = wp.tid()
    for treeid in range(ntree):
        if tree_changed[worldid, treeid] == 0:
            continue

        asleep_value = tree_asleep[worldid, treeid]
        if asleep_value < 0:
            if awake_value < asleep_value:
                tree_asleep[worldid, treeid] = awake_value
            continue

        current = treeid
        for _step in range(ntree + 1):
            next_tree = tree_asleep[worldid, current]
            tree_asleep[worldid, current] = awake_value
            current = next_tree
            if current == treeid:
                break


@wp.kernel(enable_backward=False)
def reset_particle_state_kernel(
    world_mask: wp.array[wp.bool],
    particle_qpos_adr: wp.array[wp.int32],
    particle_pinned_body: wp.array[wp.int32],
    default_particle_q: wp.array[wp.vec3],
    default_particle_qd: wp.array[wp.vec3],
    particle_q: wp.array[wp.vec3],
    particle_qd: wp.array[wp.vec3],
):
    """Reset per-world flex particle positions/velocities to the model defaults.

    Particles without a flex body are skipped. ``particle_q`` and/or ``particle_qd``
    may be ``None`` to leave that quantity untouched.
    """
    worldid, p = wp.tid()
    if world_mask and not world_mask[worldid]:
        return
    if particle_qpos_adr[p] < 0 and particle_pinned_body[p] < 0:
        return
    i = worldid * particle_qpos_adr.shape[0] + p
    if particle_q:
        particle_q[i] = default_particle_q[i]
    if particle_qd:
        particle_qd[i] = default_particle_qd[i]


@wp.kernel(enable_backward=False)
def reset_joint_state_kernel(
    world_mask: wp.array[wp.bool],
    coords_per_world: int,
    dofs_per_world: int,
    default_joint_q: wp.array[wp.float32],
    default_joint_qd: wp.array[wp.float32],
    joint_q: wp.array[wp.float32],
    joint_qd: wp.array[wp.float32],
):
    """Reset per-world joint coordinates/velocities to the model defaults.

    A ``None`` ``world_mask`` resets every world. ``joint_q`` and/or
    ``joint_qd`` may be ``None`` to leave that quantity untouched. Worlds are
    assumed to hold contiguous, equal-sized coordinate/DOF blocks (the same
    layout the MuJoCo state-conversion kernels rely on).
    """
    worldid, i = wp.tid()
    if world_mask and not world_mask[worldid]:
        return
    if joint_q and i < coords_per_world:
        qi = worldid * coords_per_world + i
        joint_q[qi] = default_joint_q[qi]
    if joint_qd and i < dofs_per_world:
        di = worldid * dofs_per_world + i
        joint_qd[di] = default_joint_qd[di]


# Newton-defined overflow bits written into the MuJoCo solver's overflow observable.
# Bits 0-15 are reserved for mujoco-warp's OverflowType bitmask (NEFC, NJMAX_NNZ,
# BROADPHASE, NARROWPHASE, CCD, HFIELD, CONTACT_MATCH, NVMAX, EPA_HORIZON).
OVERFLOW_CONTACT_PIPELINE = wp.constant(wp.int32(1 << 16))
"""Collision pipeline overflowed: rigid_contact_count exceeded rigid_contact_max."""

OVERFLOW_SOLVER_NCONMAX = wp.constant(wp.int32(1 << 17))
"""Solver nconmax overflow: the inputs to the solver exceeded naconmax."""


@wp.kernel
def collect_overflow_kernel(
    # Newton collision pipeline diagnostics
    rigid_contact_count: wp.array[wp.int32],  # [1] — total contacts generated
    rigid_contact_max: int,  # collision pipeline buffer capacity
    solver_contact_count: wp.array[wp.int32],  # [1] — before truncation to solver capacity
    naconmax: int,  # solver contact buffer capacity
    # 1 when Newton fed contacts to the solver (use_mujoco_contacts=False);
    # 0 when MuJoCo Warp ran its own collision detection — bits 16-17 are
    # meaningless in that mode and must not be set.
    newton_contacts: int,
    # MuJoCo Warp per-world overflow bitmask (NEFC, NJMAX_NNZ, etc.)
    mjw_overflow: wp.array[wp.int32],  # [nworld]
    # Output — written into the overflow observable
    overflow_out: wp.array[wp.int32],  # [nworld]
):
    """Collect overflow signals from the collision pipeline and solver into a per-world bitmask.

    Each world receives the shared contact overflow bits and its own MuJoCo Warp bits.

    Newton-defined bits (16-17) are only set when ``newton_contacts=1``.  When
    MuJoCo Warp performs its own collision detection the ``contacts`` argument
    is unused by the solver, so ``rigid_contact_count`` may be stale or zero
    and must not be interpreted as an overflow signal.
    """
    worldid = wp.tid()

    # Newton contact overflow: only meaningful when Newton fed contacts in.
    newton_bits = wp.int32(0)
    if newton_contacts:
        count = rigid_contact_count[0]
        if count > rigid_contact_max:
            newton_bits = newton_bits | OVERFLOW_CONTACT_PIPELINE
        if solver_contact_count[0] > naconmax:
            newton_bits = newton_bits | OVERFLOW_SOLVER_NCONMAX

    # Merge Newton bits and this world's mujoco-warp bits into the output.
    overflow_out[worldid] = newton_bits | mjw_overflow[worldid]


@wp.func
def convert_warp_particles_to_mj_func(
    particle_q: wp.array[wp.vec3],
    particle_qd: wp.array[wp.vec3],
    world_mask: wp.array[wp.bool],
    particle_q0: wp.array[wp.vec3],
    particle_qpos_adr: wp.array[wp.int32],
    particle_qvel_adr: wp.array[wp.int32],
    particle_pinned_body: wp.array[wp.int32],
    pinned_only: bool,
    # outputs
    qpos: wp.array2d[wp.float32],
    qvel: wp.array2d[wp.float32],
    body_pos: wp.array2d[wp.vec3],
    world: int,
    p: int,
):
    """Write particles to their flex bodies: slide joints hold the displacement from ``particle_q0``
    and the velocity, and pinned particles set their static body's per-world position."""
    if world_mask and not world_mask[world]:
        return
    i = world * particle_qpos_adr.shape[0] + p
    qa = particle_qpos_adr[p]
    if qa < 0:
        body = particle_pinned_body[p]
        if body >= 0:
            body_pos[world, body] = particle_q[i]
        return
    if pinned_only:
        return
    va = particle_qvel_adr[p]
    x = particle_q[i] - particle_q0[p]
    v = particle_qd[i]
    for k in range(3):
        qpos[world, qa + k] = x[k]
        qvel[world, va + k] = v[k]


@wp.kernel(enable_backward=False)
def solver_residual_kernel(
    nv: int,
    M_rowadr: wp.array[wp.int32],  # [nv]
    M_rownnz: wp.array[wp.int32],  # [nv]
    M: wp.array2d[wp.float32],  # [nworld, nC], MuJoCo Warp sparse mass matrix
    M_qacc: wp.array2d[wp.float32],  # [nworld, nv], M qacc
    qfrc_smooth: wp.array2d[wp.float32],  # [nworld, nv]
    qfrc_constraint: wp.array2d[wp.float32],  # [nworld, nv]
    # Output
    residual_out: wp.array[wp.float32],  # [nworld]
):
    """Write ``|M qacc - qfrc_smooth - qfrc_constraint| / trace(M)`` per world.

    This is the gradient norm of MuJoCo's constraint-solver cost at the returned ``qacc``, scaled as MuJoCo's own
    termination test does. ``qfrc_smooth`` is used instead of ``M qacc_smooth`` because MuJoCo Warp does not compute
    ``qacc_smooth`` when it solves with a warm start. Non-finite values report infinity.
    """
    worldid = wp.tid()
    sum_sq = float(0.0)
    trace = float(0.0)
    for i in range(nv):
        r = M_qacc[worldid, i] - qfrc_smooth[worldid, i] - qfrc_constraint[worldid, i]
        sum_sq += r * r
        trace += M[worldid, M_rowadr[i] + M_rownnz[i] - 1]
    value = wp.sqrt(sum_sq) / wp.max(1.0e-15, trace)
    if not wp.isfinite(value):
        value = wp.inf
    residual_out[worldid] = value


@wp.kernel(enable_backward=False)
def convert_warp_particles_to_mj_kernel(
    particle_q: wp.array[wp.vec3],
    particle_qd: wp.array[wp.vec3],
    world_mask: wp.array[wp.bool],
    particle_q0: wp.array[wp.vec3],
    particle_qpos_adr: wp.array[wp.int32],
    particle_qvel_adr: wp.array[wp.int32],
    particle_pinned_body: wp.array[wp.int32],
    # outputs
    qpos: wp.array2d[wp.float32],
    qvel: wp.array2d[wp.float32],
    body_pos: wp.array2d[wp.vec3],
):
    world, p = wp.tid()
    convert_warp_particles_to_mj_func(
        particle_q,
        particle_qd,
        world_mask,
        particle_q0,
        particle_qpos_adr,
        particle_qvel_adr,
        particle_pinned_body,
        False,
        qpos,
        qvel,
        body_pos,
        world,
        p,
    )


@wp.kernel(enable_backward=False)
def convert_mj_particles_to_warp_kernel(
    qpos: wp.array2d[wp.float32],
    qvel: wp.array2d[wp.float32],
    particle_q0: wp.array[wp.vec3],
    particle_qpos_adr: wp.array[wp.int32],
    particle_qvel_adr: wp.array[wp.int32],
    particle_q_in: wp.array[wp.vec3],
    particle_qd_in: wp.array[wp.vec3],
    pinned_only: bool,
    # outputs
    particle_q: wp.array[wp.vec3],
    particle_qd: wp.array[wp.vec3],
):
    """Read flex slide joints back into particle state; pinned particles keep their input state."""
    world, p = wp.tid()
    i = world * particle_qpos_adr.shape[0] + p
    qa = particle_qpos_adr[p]
    if qa < 0:
        particle_q[i] = particle_q_in[i]
        particle_qd[i] = particle_qd_in[i]
        return
    if pinned_only:
        return
    va = particle_qvel_adr[p]
    particle_q[i] = particle_q0[p] + wp.vec3(qpos[world, qa], qpos[world, qa + 1], qpos[world, qa + 2])
    particle_qd[i] = wp.vec3(qvel[world, va], qvel[world, va + 1], qvel[world, va + 2])


@wp.kernel
def push_inputs_to_mjwarp_kernel(
    joint_q: wp.array[wp.float32],
    joint_qd: wp.array[wp.float32],
    world_mask: wp.array[wp.bool],
    joints_per_world: int,
    joint_type: wp.array[wp.int32],
    joint_q_start: wp.array[wp.int32],
    joint_qd_start: wp.array[wp.int32],
    joint_dof_dim: wp.array2d[wp.int32],
    joint_child: wp.array[wp.int32],
    joint_X_p: wp.array[wp.transform],
    joint_X_c: wp.array[wp.transform],
    joint_axis: wp.array[wp.vec3],
    body_com: wp.array[wp.vec3],
    dof_ref: wp.array[wp.float32],
    mj_q_start: wp.array[wp.int32],
    mj_qd_start: wp.array[wp.int32],
    jnt_mocap: wp.array[wp.int32],
    write_state: bool,
    qpos: wp.array2d[wp.float32],
    qvel: wp.array2d[wp.float32],
    mocap_pos: wp.array2d[wp.vec3],
    mocap_quat: wp.array2d[wp.quat],
    mocap_root_moved: wp.array[wp.bool],
    mocap_twist: wp.array2d[wp.spatial_vector],
    joint_f: wp.array[wp.float32],
    body_flags: wp.array[wp.int32],
    qfrc_applied: wp.array2d[wp.float32],
    mjc_body_to_newton: wp.array2d[wp.int32],
    body_f: wp.array[wp.spatial_vector],
    body_mass: wp.array[float],
    body_gravity_scale: wp.array[wp.float32],
    gravity: wp.array[wp.vec3],
    option_world: int,
    gravity_enabled: int,
    xfrc_applied: wp.array2d[wp.spatial_vector],
    body_free_qd_start: wp.array[wp.int32],
    mjc_actuator_ctrl_source: wp.array[wp.int32],
    mjc_actuator_to_newton_idx: wp.array[wp.int32],
    mjc_actuator_to_newton_actuator: wp.array2d[wp.int32],
    mjc_actuator_to_newton_target_q_idx: wp.array[wp.int32],
    mjc_actuator_to_target_q_axis_idx: wp.array[wp.int32],
    mjc_actuator_to_newton_ball_jnt: wp.array[wp.int32],
    joint_target_q: wp.array[wp.float32],
    joint_target_qd: wp.array[wp.float32],
    actuator_biasprm: wp.array2d[vec10],
    held_target_q: wp.array2d[wp.float32],
    held_target_qd: wp.array2d[wp.float32],
    held_ball_target: wp.array2d[wp.quat],
    ball_target_limited: wp.array[wp.bool],
    clamp_ball_target: bool,
    actuator_ctrlrange: wp.array2d[wp.vec2],
    mujoco_ctrl: wp.array[wp.float32],
    target_q_per_world: wp.int32,
    coords_per_world: wp.int32,
    dofs_per_world: wp.int32,
    mj_ctrl: wp.array2d[wp.float32],
    nbody: int,
    nu: int,
    apply_control: bool,
    apply_ctrl: bool,
    has_joint_f: bool,
    dt: float,
    opt_timestep: wp.array[float],
    overflow: wp.array[int],
    push_state: bool,
    mj_qpos_in: wp.array2d[wp.float32],
    particle_q: wp.array[wp.vec3],
    particle_qd: wp.array[wp.vec3],
    particle_f: wp.array[wp.vec3],
    particle_q0: wp.array[wp.vec3],
    particle_qpos_adr: wp.array[wp.int32],
    particle_qvel_adr: wp.array[wp.int32],
    particle_pinned_body: wp.array[wp.int32],
    body_pos: wp.array2d[wp.vec3],
    push_particles: bool,
    sync: bool,
    kinematic_possible: bool,
    push_forces: bool,
    joint_q_out: wp.array[wp.float32],
    joint_qd_out: wp.array[wp.float32],
):
    """Push the joint and particle state, control and applied forces to MuJoCo Warp, set the timestep and clear the
    overflow bits.

    Without ``push_state`` (``push_particles``) MuJoCo keeps its joint (particle) state; on ``sync`` steps, kinematic
    joints and pinned particles, which follow the input state, are still pushed. Kinematic joints also pass through to
    ``joint_q_out`` if given, for steps that don't pull the joint state. Ball joints convert forces and targets with
    ``mj_qpos_in`` if given. Without ``push_forces`` MuJoCo keeps its applied forces, except for
    ball joints, whose joint forces turn with them.
    """
    worldid, tid = wp.tid()
    if tid == 0:
        if worldid < opt_timestep.shape[0]:
            opt_timestep[worldid] = dt
        overflow[worldid] = 0
    # Only steps that skip the joint push or pull look for kinematic joints.
    kinematic = False
    if kinematic_possible and tid < joints_per_world and (not push_state or joint_q_out):
        kinematic = (body_flags[joint_child[joints_per_world * worldid + tid]] & BodyFlags.KINEMATIC) != 0
    if kinematic and joint_q_out:
        joint_id = joints_per_world * worldid + tid
        for i in range(joint_q_start[joint_id], joint_q_start[joint_id + 1]):
            joint_q_out[i] = joint_q[i]
        for i in range(joint_qd_start[joint_id], joint_qd_start[joint_id + 1]):
            joint_qd_out[i] = joint_qd[i]
    if tid < joints_per_world and (push_state or (sync and kinematic)):
        convert_warp_coords_to_mj_func(
            joint_q,
            joint_qd,
            world_mask,
            joints_per_world,
            joint_type,
            joint_q_start,
            joint_qd_start,
            joint_dof_dim,
            joint_child,
            joint_X_p,
            joint_X_c,
            joint_axis,
            body_com,
            dof_ref,
            mj_q_start,
            mj_qd_start,
            jnt_mocap,
            write_state,
            qpos,
            qvel,
            mocap_pos,
            mocap_quat,
            mocap_root_moved,
            mocap_twist,
            worldid,
            tid,
        )
    # A ball joint's force turns with the joint, so it is converted again even without push_forces.
    if (
        apply_control
        and tid < joints_per_world
        and (push_forces or joint_type[joints_per_world * worldid + tid] == JointType.BALL)
    ):
        apply_mjc_qfrc_func(
            joint_f,
            joint_q,
            joint_type,
            joint_child,
            body_flags,
            joint_q_start,
            joint_qd_start,
            joint_dof_dim,
            joint_X_c,
            joints_per_world,
            mj_qd_start,
            mj_qpos_in,
            mj_q_start,
            qfrc_applied,
            worldid,
            tid,
        )
    if push_forces and tid < nbody:
        apply_mjc_body_f_func(
            mjc_body_to_newton,
            body_flags,
            body_f,
            body_mass,
            body_gravity_scale,
            gravity,
            option_world,
            gravity_enabled,
            xfrc_applied,
            worldid,
            tid,
        )
        if has_joint_f:
            apply_mjc_free_joint_f_to_body_f_func(
                mjc_body_to_newton, body_flags, body_free_qd_start, joint_f, xfrc_applied, worldid, tid
            )
    if apply_ctrl and tid < nu:
        apply_mjc_control_func(
            mjc_actuator_ctrl_source,
            mjc_actuator_to_newton_idx,
            mjc_actuator_to_newton_actuator,
            mjc_actuator_to_newton_target_q_idx,
            mjc_actuator_to_target_q_axis_idx,
            mjc_actuator_to_newton_ball_jnt,
            joint_X_c,
            joint_target_q,
            joint_target_qd,
            actuator_biasprm,
            held_target_q,
            held_target_qd,
            held_ball_target,
            ball_target_limited,
            clamp_ball_target,
            actuator_ctrlrange,
            joint_q_start,
            joint_q,
            mujoco_ctrl,
            dof_ref,
            target_q_per_world,
            coords_per_world,
            dofs_per_world,
            joints_per_world,
            mj_qpos_in,
            mj_q_start,
            joint_child,
            body_flags,
            mj_ctrl,
            worldid,
            tid,
        )
    if tid < particle_qpos_adr.shape[0]:
        if push_particles or sync:
            convert_warp_particles_to_mj_func(
                particle_q,
                particle_qd,
                world_mask,
                particle_q0,
                particle_qpos_adr,
                particle_qvel_adr,
                particle_pinned_body,
                not push_particles,
                qpos,
                qvel,
                body_pos,
                worldid,
                tid,
            )
        if push_forces and particle_f:
            apply_mjc_particle_f_func(particle_f, particle_qvel_adr, qfrc_applied, worldid, tid)
