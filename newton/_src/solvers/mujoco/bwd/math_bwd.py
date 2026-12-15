# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: TID253 - loaded only with the optional MuJoCo backend.

"""Adjoints for mathematical operations."""

import warp as wp
from mujoco_warp._src import math

wp.set_module_options({"enable_backward": False})


@wp.func
def adj_quat_rotation(rotation: wp.quat, rotation_bar: wp.quat) -> wp.vec3:
    """Maps a wxyz quaternion cotangent to its world angular tangent cotangent."""
    angular_bar = math.mul_quat(rotation_bar, math.quat_inv(rotation))
    return 0.5 * wp.vec3(angular_bar[1], angular_bar[2], angular_bar[3])


@wp.func
def _sinc(x: float) -> float:
    """sin(x)/x with a series fallback near zero."""
    if x * x < 1.0e-4:
        return 1.0 - x * x / 6.0
    return wp.sin(x) / x


@wp.func
def _dsinc_x(x: float) -> float:
    """sinc'(x)/x = (x*cos(x) - sin(x))/x^3, smooth and even; series near zero."""
    if x * x < 1.0e-4:
        return -1.0 / 3.0 + x * x / 30.0
    return (x * wp.cos(x) - wp.sin(x)) / (x * x * x)


@wp.func_grad(math.quat_integrate)
def _adj_quat_integrate(q: wp.quat, v: wp.vec3, dt: float, adj_ret: wp.quat):
    # smooth-form recompute: out = normalize(qn*r), qn = normalize(q), r = (cos(x), (dt/2)*sinc(x)*v)
    nq2 = wp.dot(q, q)
    if nq2 == 0.0:
        return
    half_dt = 0.5 * dt
    speed = wp.length(v)
    x = half_dt * speed
    sinc, cos = _sinc(x), wp.cos(x)
    s = half_dt * sinc
    r = wp.quat(cos, s * v[0], s * v[1], s * v[2])
    # sqrt is only evaluated here, not differentiated; nq2 == 0 was handled above.
    nq = wp.sqrt(nq2)
    qn = q / nq
    u = math.mul_quat(qn, r)
    nu = wp.length(u)
    out = u / nu
    # final normalize
    u_bar = (adj_ret - out * wp.dot(out, adj_ret)) / nu
    # u = qn*r: transpose of quaternion left/right multiplication is multiplication by the conjugate
    qn_bar = math.mul_quat(u_bar, math.quat_inv(r))
    r_bar = math.mul_quat(math.quat_inv(qn), u_bar)
    # qn = normalize(q)
    q_bar = (qn_bar - qn * wp.dot(qn, qn_bar)) / nq
    # r's x-chain collapses to smooth even functions of x times v (no v/|v| left):
    # d(cos x)/dv = -sinc(x)*(dt/2)^2*v, d((dt/2)sinc(x))/dv = (dt/2)^3*(sinc'(x)/x)*v
    rv_bar = wp.vec3(r_bar[1], r_bar[2], r_bar[3])
    projection = wp.dot(v, rv_bar)
    coef = half_dt * half_dt * (-r_bar[0] * sinc + half_dt * projection * _dsinc_x(x))
    wp.adjoint[q] += q_bar
    wp.adjoint[v] += s * rv_bar + coef * v
    wp.adjoint[dt] += 0.5 * (cos * projection - speed * wp.sin(x) * r_bar[0])


@wp.func_grad(math.quat_to_vel)
def _adj_quat_to_vel(quat: wp.quat, adj_ret: wp.vec3):
    axis = wp.vec3(quat[1], quat[2], quat[3])
    s2 = wp.dot(axis, axis)
    w = quat[0]
    w2 = w * w
    n2 = s2 + w2
    if n2 == 0.0:
        return
    ga = wp.dot(axis, adj_ret)
    # vel = scale*axis with scale = wrapped_speed/|axis|; dd = (d scale/d|axis|)/|axis|
    if s2 < 1.0e-4 * w2:
        # atan series in t2 = (|axis|/w)^2, valid for either sign of w (angle near 0 or 2*pi)
        t2 = s2 / w2
        scale = (2.0 / w) * (1.0 - t2 / 3.0)
        dd = -(4.0 / (3.0 * w * w2)) * (1.0 - 1.2 * t2)
    else:
        sin_a_2 = wp.sqrt(s2)
        speed = 2.0 * wp.atan2(sin_a_2, w)
        # same pi-wrap branch as the forward: the adjoint is the taken branch's one-sided derivative
        if speed > wp.pi:
            speed -= 2.0 * wp.pi
        scale = speed / sin_a_2
        dd = (2.0 * w / n2 - scale) / s2
    axis_bar = scale * adj_ret + (ga * dd) * axis
    # d scale/d w = -2/n2 exactly, in both branches (the wrap shift is constant in w)
    wp.adjoint[quat] += wp.quat(-2.0 * ga / n2, axis_bar[0], axis_bar[1], axis_bar[2])
