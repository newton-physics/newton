# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Warp kernels for massless routed tendon simulation in the XPBD solver.

Route geometry follows Müller et al., "Cable Joints" (SCA 2018). The solver
supports rolling contacts, fixed attachments, frictional pinholes, and finite
capstan slip through the guide friction coefficient.
"""

import warp as wp

from ...sim.tendon import TendonGuideType
from ..tendon_kernels import (
    tendon_body_pose,
    tendon_damping_bounds,
    tendon_damping_tangent,
    tendon_damping_tension,
    tendon_material_tension,
    tendon_segment_length_rate,
)


@wp.kernel
def refresh_tendon_damping_rates(
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_com: wp.array[wp.vec3],
    tendon_start: wp.array[int],
    guide_body: wp.array[int],
    guide_type: wp.array[int],
    guide_offset: wp.array[wp.vec3],
    guide_axis: wp.array[wp.vec3],
    active: wp.array[int],
    guide_l: wp.array[int],
    guide_r: wp.array[int],
    attachment_l: wp.array[wp.vec3],
    attachment_r: wp.array[wp.vec3],
    other_rates: wp.array[wp.vec2],
):
    """Refresh anchor-to-anchor velocity bounds after restitution, without transferring material."""
    tendon = wp.tid()
    first = tendon_start[tendon] - tendon
    end = tendon_start[tendon + 1] - tendon - 1
    total = wp.vec2()
    for seg in range(first, end):
        rate = float(0.0)
        if active[seg]:
            rate = tendon_segment_length_rate(
                body_q,
                body_qd,
                body_com,
                guide_body,
                guide_type,
                guide_offset,
                guide_axis,
                guide_l[seg],
                guide_r[seg],
                attachment_l[seg],
                attachment_r[seg],
            )
        other_rates[seg] = wp.vec2(wp.min(rate, 0.0), wp.max(rate, 0.0))
        total += other_rates[seg]
        if seg + 1 == end or guide_type[seg + tendon + 1] == int(TendonGuideType.ANCHOR):
            for i in range(first, seg + 1):
                other_rates[i] = total - other_rates[i]
            first = seg + 1
            total = wp.vec2()


@wp.kernel
def update_tendon_diagnostics(
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_com: wp.array[wp.vec3],
    tendon_guide_body: wp.array[int],
    tendon_guide_type: wp.array[int],
    tendon_guide_offset: wp.array[wp.vec3],
    tendon_guide_axis: wp.array[wp.vec3],
    seg_rest_length: wp.array[float],
    seg_attachment_l: wp.array[wp.vec3],
    seg_attachment_r: wp.array[wp.vec3],
    seg_compliance: wp.array[float],
    seg_damping: wp.array[float],
    seg_lambda: wp.array[float],
    extension_start: wp.array[float],
    other_rates: wp.array[wp.vec2],
    seg_active: wp.array[int],
    seg_active_guide_l: wp.array[int],
    seg_active_guide_r: wp.array[int],
    dt: float,
    seg_material_tension: wp.array[float],
    seg_damping_tension: wp.array[float],
):
    """Update XPBD tendon tensions from the accepted pose and velocity."""
    seg = wp.tid()
    seg_material_tension[seg] = 0.0
    seg_damping_tension[seg] = 0.0
    if seg_active[seg] == 0:
        return
    if seg_compliance[seg] <= 0.0:
        # Hard segments transmit the constraint impulse without elastic extension.
        seg_material_tension[seg] = wp.max(-seg_lambda[seg] / dt, 0.0)
        return

    guide_l = seg_active_guide_l[seg]
    guide_r = seg_active_guide_r[seg]
    attachment_l = seg_attachment_l[seg]
    attachment_r = seg_attachment_r[seg]
    length = wp.length(attachment_r - attachment_l)
    seg_material_tension[seg] = tendon_material_tension(length, seg_rest_length[seg], seg_compliance[seg])
    length_rate = tendon_segment_length_rate(
        body_q,
        body_qd,
        body_com,
        tendon_guide_body,
        tendon_guide_type,
        tendon_guide_offset,
        tendon_guide_axis,
        guide_l,
        guide_r,
        attachment_l,
        attachment_r,
    )
    damping = seg_damping[seg]
    seg_damping_tension[seg] = tendon_damping_tension(
        length - seg_rest_length[seg],
        extension_start[seg],
        tendon_damping_bounds(damping * length_rate, damping, other_rates[seg]),
        damping / dt,
    )


@wp.kernel
def solve_tendon_stretch(
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_com: wp.array[wp.vec3],
    body_inv_mass: wp.array[float],
    body_inv_inertia: wp.array[wp.mat33],
    tendon_guide_body: wp.array[int],
    tendon_guide_type: wp.array[int],
    tendon_guide_offset: wp.array[wp.vec3],
    tendon_guide_axis: wp.array[wp.vec3],
    seg_rest_length: wp.array[float],
    seg_length: wp.array[float],
    seg_attachment_l: wp.array[wp.vec3],
    seg_attachment_r: wp.array[wp.vec3],
    seg_compliance: wp.array[float],
    seg_damping: wp.array[float],
    extension_start: wp.array[float],
    other_rates: wp.array[wp.vec2],
    seg_lambda: wp.array[float],
    seg_delta_lambda: wp.array[float],
    seg_active: wp.array[int],
    seg_active_guide_l: wp.array[int],
    seg_active_guide_r: wp.array[int],
    compliance_lambda_scale: float,
    relaxation: float,
    dt: float,
    # outputs
    seg_material_tension: wp.array[float],
    body_deltas: wp.array[wp.spatial_vector],
):
    """Solve unilateral distance constraints for each tendon segment.

    Launched with dim = tendon_segment_count. Each segment is a distance
    constraint between attachment points on two rigid bodies.
    """
    seg = wp.tid()
    seg_material_tension[seg] = 0.0
    if seg_active[seg] == 0:
        seg_lambda[seg] = 0.0
        seg_delta_lambda[seg] = 0.0
        return

    guide_l = seg_active_guide_l[seg]
    guide_r = seg_active_guide_r[seg]

    body_l = tendon_guide_body[guide_l]
    body_r = tendon_guide_body[guide_r]
    guide_type_l = tendon_guide_type[guide_l]
    guide_type_r = tendon_guide_type[guide_r]

    pose_l = tendon_body_pose(body_q, body_l)
    pose_r = tendon_body_pose(body_q, body_r)
    vel_l = wp.vec3(0.0)
    omega_l = wp.vec3(0.0)
    vel_r = wp.vec3(0.0)
    omega_r = wp.vec3(0.0)
    com_l = wp.vec3(0.0)
    com_r = wp.vec3(0.0)
    m_inv_l = float(0.0)
    m_inv_r = float(0.0)
    I_inv_l = wp.mat33(0.0)
    I_inv_r = wp.mat33(0.0)
    if body_l >= 0:
        vel_l = wp.spatial_top(body_qd[body_l])
        omega_l = wp.spatial_bottom(body_qd[body_l])
        com_l = body_com[body_l]
        m_inv_l = body_inv_mass[body_l]
        I_inv_l = body_inv_inertia[body_l]
    if body_r >= 0:
        vel_r = wp.spatial_top(body_qd[body_r])
        omega_r = wp.spatial_bottom(body_qd[body_r])
        com_r = body_com[body_r]
        m_inv_r = body_inv_mass[body_r]
        I_inv_r = body_inv_inertia[body_r]

    # Routing used this same pose. A world/local/world round trip can turn
    # an unloaded segment into a small unilateral pull on every iteration.
    x_l = seg_attachment_l[seg]
    x_r = seg_attachment_r[seg]
    rest = seg_rest_length[seg]
    compliance = seg_compliance[seg]
    damping = seg_damping[seg]

    diff = x_r - x_l
    d = seg_length[seg]

    # Keep the signed gap so slack can release an accumulated multiplier.
    err = d - rest
    if d <= 1.0e-8:
        seg_lambda[seg] = 0.0
        seg_delta_lambda[seg] = 0.0
        return

    material_tension = tendon_material_tension(d, rest, compliance)
    seg_material_tension[seg] = material_tension

    # constraint direction
    n = diff / d

    world_com_l = wp.transform_point(pose_l, com_l)
    world_com_r = wp.transform_point(pose_r, com_r)

    r_l = x_l - world_com_l
    r_r = x_r - world_com_r

    # Jacobians
    linear_l = -n
    linear_r = n
    angular_l = -wp.cross(r_l, n)
    angular_r = wp.cross(r_r, n)
    # Remove only spin about the roller center; motion of an off-center roller
    # remains part of the rigid-body Jacobian.
    if guide_type_l == int(TendonGuideType.ROLLER):
        center_l = wp.transform_point(pose_l, tendon_guide_offset[guide_l])
        normal_l = wp.transform_vector(pose_l, tendon_guide_axis[guide_l])
        radial_l = x_l - center_l
        angular_l = angular_l - wp.dot(wp.cross(radial_l, linear_l), normal_l) * normal_l
    if guide_type_r == int(TendonGuideType.ROLLER):
        center_r = wp.transform_point(pose_r, tendon_guide_offset[guide_r])
        normal_r = wp.transform_vector(pose_r, tendon_guide_axis[guide_r])
        radial_r = x_r - center_r
        angular_r = angular_r - wp.dot(wp.cross(radial_r, linear_r), normal_r) * normal_r

    rot_l = wp.transform_get_rotation(pose_l)
    rot_r = wp.transform_get_rotation(pose_r)

    derr = 0.0
    denom = 0.0
    if body_l == body_r:
        # A shared body has one velocity, so combine its endpoint Jacobians before
        # forming the effective mass instead of treating it as two independent bodies.
        linear = linear_l + linear_r
        angular = angular_l + angular_r
        derr = wp.dot(linear, vel_l) + wp.dot(angular, omega_l)
        rot_ang = wp.quat_rotate_inv(rot_l, angular)
        denom = wp.length_sq(linear) * m_inv_l + wp.dot(rot_ang, I_inv_l * rot_ang)
    else:
        derr = (
            wp.dot(linear_l, vel_l) + wp.dot(linear_r, vel_r) + wp.dot(angular_l, omega_l) + wp.dot(angular_r, omega_r)
        )
        denom = wp.length_sq(linear_l) * m_inv_l + wp.length_sq(linear_r) * m_inv_r
        rot_ang_l = wp.quat_rotate_inv(rot_l, angular_l)
        rot_ang_r = wp.quat_rotate_inv(rot_r, angular_r)
        denom += wp.dot(rot_ang_l, I_inv_l * rot_ang_l)
        denom += wp.dot(rot_ang_r, I_inv_r * rot_ang_r)

    lambda_prev = seg_lambda[seg]
    alpha = compliance * compliance_lambda_scale
    gamma = compliance * tendon_damping_tangent(err, extension_start[seg], derr, other_rates[seg], dt, damping)
    viscous = tendon_damping_tension(
        err, extension_start[seg], tendon_damping_bounds(damping * derr, damping, other_rates[seg]), damping / dt
    )
    d_lambda = -(err + alpha * lambda_prev + compliance * viscous)
    linear_denom = (dt + gamma) * denom + compliance / dt
    if linear_denom > 0.0:
        d_lambda = d_lambda / linear_denom

    d_lambda = d_lambda * relaxation

    # A cable may transmit tension but not compression.
    lambda_new = wp.min(lambda_prev + d_lambda, 0.0)
    d_lambda = lambda_new - lambda_prev
    seg_lambda[seg] = lambda_new
    seg_delta_lambda[seg] = d_lambda

    # apply positional corrections
    lin_delta_l = linear_l * d_lambda
    ang_delta_l = angular_l * d_lambda
    lin_delta_r = linear_r * d_lambda
    ang_delta_r = angular_r * d_lambda

    if body_l == body_r:
        if body_l >= 0:
            wp.atomic_add(
                body_deltas,
                body_l,
                wp.spatial_vector(lin_delta_l + lin_delta_r, ang_delta_l + ang_delta_r),
            )
    else:
        if body_l >= 0:
            wp.atomic_add(body_deltas, body_l, wp.spatial_vector(lin_delta_l, ang_delta_l))
        if body_r >= 0:
            wp.atomic_add(body_deltas, body_r, wp.spatial_vector(lin_delta_r, ang_delta_r))


@wp.kernel
def solve_tendon_slip(
    body_q: wp.array[wp.transform],
    tendon_guide_cone_seg_l: wp.array[int],
    tendon_guide_cone_seg_r: wp.array[int],
    tendon_guide_body: wp.array[int],
    tendon_guide_type: wp.array[int],
    tendon_guide_radius: wp.array[float],
    tendon_guide_mu: wp.array[float],
    tendon_guide_active: wp.array[bool],
    tendon_guide_offset: wp.array[wp.vec3],
    tendon_guide_axis: wp.array[wp.vec3],
    seg_attachment_l: wp.array[wp.vec3],
    seg_attachment_r: wp.array[wp.vec3],
    seg_compliance: wp.array[float],
    seg_material_tension: wp.array[float],
    seg_damping_tension: wp.array[float],
    seg_lambda: wp.array[float],
    dt: float,
    guide_spin_impulse: wp.array[wp.vec3],
    # outputs
    body_deltas: wp.array[wp.spatial_vector],
):
    """Solve one rolling slip/friction row per authored tendon guide.

    Stretch carries the common cable load.  This pass handles the tangential
    coupling between adjacent spans and pulley rim motion.  The capstan cone
    controls both rest-length transfer and the admissible spin-axis torque.
    """
    guide_idx = wp.tid()
    if tendon_guide_type[guide_idx] != int(TendonGuideType.ROLLER):
        return
    body = tendon_guide_body[guide_idx]
    if body < 0:
        return
    if not tendon_guide_active[guide_idx]:
        wp.atomic_add(body_deltas, body, wp.spatial_vector(wp.vec3(0.0), -guide_spin_impulse[guide_idx]))
        guide_spin_impulse[guide_idx] = wp.vec3(0.0)
        return

    radius = tendon_guide_radius[guide_idx]
    seg_left = tendon_guide_cone_seg_l[guide_idx]
    seg_right = tendon_guide_cone_seg_r[guide_idx]
    if radius <= 0.0 or seg_left < 0 or seg_right < 0:
        return
    pose = body_q[body]
    center = wp.transform_point(pose, tendon_guide_offset[guide_idx])
    normal = wp.transform_vector(pose, tendon_guide_axis[guide_idx])

    pt_left = seg_attachment_r[seg_left]
    pt_right = seg_attachment_l[seg_right]
    r_left = pt_left - center
    r_right = pt_right - center
    r_left = r_left - wp.dot(r_left, normal) * normal
    r_right = r_right - wp.dot(r_right, normal) * normal
    len_rl = wp.length(r_left)
    len_rr = wp.length(r_right)
    theta = wp.pi
    if len_rl > 1.0e-8 and len_rr > 1.0e-8:
        u_left = r_left / len_rl
        u_right = r_right / len_rr
        theta = wp.abs(wp.atan2(wp.dot(wp.cross(u_left, u_right), normal), wp.dot(u_left, u_right)))

    cap_ratio = wp.exp(wp.min(wp.max(tendon_guide_mu[guide_idx], 0.0) * theta, 20.0))
    beta = (cap_ratio - 1.0) / (cap_ratio + 1.0)

    # Match the stretch row's constitutive tension and add its damping component.
    compliance_l = seg_compliance[seg_left]
    compliance_r = seg_compliance[seg_right]
    damping_tension_l = seg_damping_tension[seg_left] if compliance_l > 0.0 else 0.0
    damping_tension_r = seg_damping_tension[seg_right] if compliance_r > 0.0 else 0.0
    force_l = wp.max(seg_material_tension[seg_left] + damping_tension_l, 0.0)
    force_r = wp.max(seg_material_tension[seg_right] + damping_tension_r, 0.0)
    # An inextensible span carries tension in its constraint multiplier;
    # dividing residual stretch by near-zero compliance cannot recover it.
    if compliance_l <= 0.0:
        force_l = wp.max(-seg_lambda[seg_left] / dt, 0.0)
    if compliance_r <= 0.0:
        force_r = wp.max(-seg_lambda[seg_right] / dt, 0.0)

    force_sum = force_l + force_r
    allowed_diff = beta * force_sum

    # Stretch retains center-motion torque; add only friction-limited spin
    # about the roller center here.
    spin_delta = wp.vec3(0.0, 0.0, 0.0)

    x_l = seg_attachment_l[seg_left]
    x_r = seg_attachment_r[seg_left]
    diff = x_r - x_l
    dist = wp.length(diff)
    if dist > 1.0e-8:
        n = diff / dist
        r = x_r - center
        angular = wp.cross(r, n)
        candidate = angular * seg_lambda[seg_left]
        spin_delta = spin_delta + normal * wp.dot(candidate, normal)

    x_l = seg_attachment_l[seg_right]
    x_r = seg_attachment_r[seg_right]
    diff = x_r - x_l
    dist = wp.length(diff)
    if dist > 1.0e-8:
        n = diff / dist
        r = x_l - center
        angular = -wp.cross(r, n)
        candidate = angular * seg_lambda[seg_right]
        spin_delta = spin_delta + normal * wp.dot(candidate, normal)

    # Bound the accumulated reaction, not each iteration's increment. This
    # also retracts a previous reaction when the cable unloads. Lambda has
    # impulse units, so convert the capstan force bound using dt.
    bound = radius * dt * allowed_diff
    spin_total = normal * wp.clamp(wp.dot(spin_delta, normal), -bound, bound)
    spin_delta = spin_total - guide_spin_impulse[guide_idx]
    guide_spin_impulse[guide_idx] = spin_total
    wp.atomic_add(body_deltas, body, wp.spatial_vector(wp.vec3(0.0, 0.0, 0.0), spin_delta))
