# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Affine body dynamics and joint constraint assembly."""

import warp as wp

from ...core.types import MAXVAL
from ...math import orthonormal_basis, velocity_at_point
from ...sim import BodyFlags, Control, JointTargetMode, JointType, Model, State
from ...sim.articulation import eval_angular_coordinates, transform_2d_rotational_axes
from ..solver import integrate_rigid_body


@wp.func
def inertia_to_second_moment(inertia: wp.mat33) -> wp.mat33:
    """Convert a COM inertia tensor to its mass second-moment matrix.

    For positions r relative to the COM, the mass second moment is
    S = integral(r r^T dm). The inertia tensor satisfies I = trace(S) Id - S,
    where Id is the identity matrix. In 3D, trace(I) = 2 trace(S), so
    S = 0.5 trace(I) Id - I. Both tensors have units of kg*m^2.
    """
    return 0.5 * wp.trace(inertia) * wp.identity(3, float) - inertia


@wp.func
def affine_rigidity(inertia: wp.mat33, rigidity_ratio: float, dt: float) -> float:
    """Return the SO(3) penalty stiffness [J] from the COM inertia tensor.

    k = rigidity_ratio * trace(S) / (3 dt^2) = rigidity_ratio * trace(I) / (6 dt^2),
    since trace(I) = 2 trace(S). rigidity_ratio is dimensionless.
    """
    return rigidity_ratio * wp.trace(inertia) / (6.0 * dt * dt)


@wp.func
def affine_mass_multiply(
    mass: float,
    inertia: wp.mat33,
    v_com: wp.vec3,
    v_a0: wp.vec3,
    v_a1: wp.vec3,
    v_a2: wp.vec3,
) -> tuple[wp.vec3, wp.vec3, wp.vec3, wp.vec3]:
    """Return all four blocks of M v for v = [v_com, v_a0, v_a1, v_a2]."""
    moment = inertia_to_second_moment(inertia)

    return (
        mass * v_com,
        moment[0, 0] * v_a0 + moment[0, 1] * v_a1 + moment[0, 2] * v_a2,
        moment[1, 0] * v_a0 + moment[1, 1] * v_a1 + moment[1, 2] * v_a2,
        moment[2, 0] * v_a0 + moment[2, 1] * v_a1 + moment[2, 2] * v_a2,
    )


@wp.kernel
def eval_affine_orthogonality_kernel(
    x: wp.array[wp.vec3],
    body_mass: wp.array[float],
    body_inertia: wp.array[wp.mat33],
    body_flags: wp.array[int],
    rigidity_ratio: float,
    dt: float,
    rho_scale: float,
    multipliers: wp.array[wp.mat33],
    # outputs
    rhs: wp.array[wp.vec3],
    hessian_diag: wp.array[wp.mat33],
    scaled_rotation: wp.array[wp.mat33],
):
    """Accumulate the SO(3) penalty force and prepare its normal-space tangent.

    E(A) = k/2 min_{R in SO(3)} ||A - R||_F^2,
    k = rigidity_ratio * trace(S) / (3 dt^2), where S is the COM mass
    second moment. trace(S)/3 = trace(I)/6 is the mean directional inertia,
    so rigidity_ratio is dimensionless and k has units of energy.
    With R the closest proper rotation, P_R(X) = R sym(R^T X).
    The penalty force is -k P_R(A - R), removing tangential SVD roundoff.
    With AL, add the augmented term rho to the user penalty and apply the
    unscaled symmetric multiplier force. Use H(X) = (k + rho) P_R(X), a
    positive-semidefinite approximation that is
    exact at A = R and annihilates infinitesimal rotations R Omega.
    It is not the exact Hessian of the reduced energy away from SO(3).

    For columns r_i of R, H_ii = (k + rho)/2 (Id + r_i r_i^T) and
    H_ij = (k + rho)/2 r_j r_i^T for i != j. Cache B = sqrt((k + rho)/2) R so that
    off-diagonal products use only b_j dot(b_i, x_j).
    Overwrite constraint-only diagonal blocks and cache each nonlinear
    iteration; the caller combines these blocks with the mass diagonal.
    """
    body = wp.tid()
    start = 4 * body
    hessian_diag[start] = wp.mat33(0.0)
    if (
        (rigidity_ratio <= 0.0 and rho_scale <= 0.0)
        or body_mass[body] <= 0.0
        or (body_flags[body] & (BodyFlags.DYNAMIC | BodyFlags.KINEMATIC)) == 0
    ):
        hessian_diag[start + 1] = wp.mat33(0.0)
        hessian_diag[start + 2] = wp.mat33(0.0)
        hessian_diag[start + 3] = wp.mat33(0.0)
        scaled_rotation[body] = wp.mat33(0.0)
        return

    affine = wp.matrix_from_cols(x[start + 1], x[start + 2], x[start + 3])
    # Warp's signed SVD has det(U) = det(V) = +1, including for reflections.
    U, _, V = wp.svd3(affine)
    rotation = wp.quat_to_matrix(wp.normalize(wp.quat_from_matrix(U @ wp.transpose(V))))
    residual_local = wp.transpose(rotation) @ (affine - rotation)
    constraint_local = 0.5 * (residual_local + wp.transpose(residual_local))
    stiffness = affine_rigidity(body_inertia[body], rigidity_ratio, dt)
    effective_stiffness = stiffness
    if rho_scale > 0.0:
        support = rho_scale * affine_rigidity(body_inertia[body], 1.0, dt)
        effective_stiffness += support
    multiplier = 0.5 * (multipliers[body] + wp.transpose(multipliers[body]))
    if rho_scale <= 0.0:
        multiplier = wp.mat33(0.0)
    force_columns = wp.transpose(-rotation @ (effective_stiffness * constraint_local + multiplier))
    scaled = wp.sqrt(0.5 * effective_stiffness) * rotation
    scaled_rotation[body] = scaled
    scaled_columns = wp.transpose(scaled)

    rhs[start + 1] += force_columns[0]
    rhs[start + 2] += force_columns[1]
    rhs[start + 3] += force_columns[2]

    hessian_diag[start + 1] = 0.5 * effective_stiffness * wp.identity(3, float) + wp.outer(
        scaled_columns[0], scaled_columns[0]
    )
    hessian_diag[start + 2] = 0.5 * effective_stiffness * wp.identity(3, float) + wp.outer(
        scaled_columns[1], scaled_columns[1]
    )
    hessian_diag[start + 3] = 0.5 * effective_stiffness * wp.identity(3, float) + wp.outer(
        scaled_columns[2], scaled_columns[2]
    )


@wp.kernel
def update_affine_orthogonality_multipliers_kernel(
    x: wp.array[wp.vec3],
    body_mass: wp.array[float],
    body_inertia: wp.array[wp.mat33],
    body_flags: wp.array[int],
    dt: float,
    rho_scale: float,
    multipliers: wp.array[wp.mat33],
):
    """Update the symmetric SO(3) AL multiplier after a nonlinear iteration."""
    body = wp.tid()
    if (
        rho_scale <= 0.0
        or body_mass[body] <= 0.0
        or (body_flags[body] & (BodyFlags.DYNAMIC | BodyFlags.KINEMATIC)) == 0
    ):
        multipliers[body] = wp.mat33(0.0)
        return

    start = 4 * body
    affine = wp.matrix_from_cols(x[start + 1], x[start + 2], x[start + 3])
    U, _, V = wp.svd3(affine)
    rotation = wp.quat_to_matrix(wp.normalize(wp.quat_from_matrix(U @ wp.transpose(V))))
    residual_local = 0.5 * (
        wp.transpose(rotation) @ (affine - rotation) + wp.transpose(wp.transpose(rotation) @ (affine - rotation))
    )
    support = rho_scale * affine_rigidity(body_inertia[body], 1.0, dt)
    multipliers[body] = multipliers[body] + support * residual_local


@wp.kernel
def affine_off_diag_multiply_kernel(
    x: wp.array[wp.vec3],
    mass_off_diag: wp.array[wp.vec3],
    scaled_rotation: wp.array[wp.mat33],
    # outputs
    Ax: wp.array[wp.vec3],
):
    body = wp.tid()
    start = 4 * body
    coupling = mass_off_diag[body]

    x1 = x[start + 1]
    x2 = x[start + 2]
    x3 = x[start + 3]
    scaled_columns = wp.transpose(scaled_rotation[body])
    b1 = scaled_columns[0]
    b2 = scaled_columns[1]
    b3 = scaled_columns[2]

    # The assembled matrix already contains m / dt^2 and S_ii / dt^2.
    # Add only cross-direction mass and SO(3) terms; diagonal blocks are separate.
    Ax[start + 0] = wp.vec3(0.0)
    Ax[start + 1] = coupling[0] * x2 + coupling[1] * x3 + b2 * wp.dot(b1, x2) + b3 * wp.dot(b1, x3)
    Ax[start + 2] = coupling[0] * x1 + coupling[2] * x3 + b1 * wp.dot(b2, x1) + b3 * wp.dot(b2, x3)
    Ax[start + 3] = coupling[1] * x1 + coupling[2] * x2 + b1 * wp.dot(b3, x1) + b2 * wp.dot(b3, x2)


@wp.kernel
def clear_affine_history_kernel(
    body_world: wp.array[int],
    world_mask: wp.array[bool],
    last_body_q: wp.array[wp.transform],
):
    body = wp.tid()
    world = body_world[body]
    if world_mask[world if world >= 0 else world_mask.shape[0] - 1]:
        last_body_q[body] = wp.transform(0.0)


@wp.kernel
def body_to_affine_kernel(
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_f: wp.array[wp.spatial_vector],
    body_fixed: wp.array[bool],
    fixed_pose: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    body_inertia: wp.array[wp.mat33],
    body_inv_mass: wp.array[float],
    body_inv_inertia: wp.array[wp.mat33],
    body_flags: wp.array[int],
    body_gravity_scale: wp.array[float],
    body_world: wp.array[int],
    gravity: wp.array[wp.vec3],
    dt: float,
    last_body_q: wp.array[wp.transform],
    last_body_qd: wp.array[wp.spatial_vector],
    # outputs
    x: wp.array[wp.vec3],
    x_inertia: wp.array[wp.vec3],
):
    body = wp.tid()
    start = 4 * body
    pose = fixed_pose[body] if body_fixed[body] else body_q[body]

    # Anchor the affine map at the COM, accounting for the local body-frame offset.
    center = wp.transform_point(pose, body_com[body])
    if (body_flags[body] & BodyFlags.KINEMATIC) != 0:
        # Prescribed motion depends only on the input twist, regardless of mass or forces.
        velocity = body_qd[body]
        rotation = wp.transform_get_rotation(pose)
        angular = wp.spatial_bottom(velocity)
        next_center = center + wp.spatial_top(velocity) * dt
        # Skip renormalization without spin so roundoff cannot create contact velocity.
        next_rotation = rotation
        if wp.length_sq(angular) > 0.0:
            next_rotation = wp.normalize(rotation + wp.quat(angular, 0.0) * rotation * (0.5 * dt))
    else:
        next_pose, _ = integrate_rigid_body(
            pose,
            body_qd[body],
            body_f[body],
            body_com[body],
            body_inertia[body],
            body_inv_mass[body],
            body_inv_inertia[body],
            gravity[body_world[body]] * body_gravity_scale[body],
            0.0,  # angular_damping
            dt,
        )
        next_center = wp.transform_point(next_pose, body_com[body])
        next_rotation = wp.transform_get_rotation(next_pose)

    # A rigid pose loses the stretch and shear in the solved affine map. Keep
    # the original COM and columns only for an exact continuation of that body.
    reuse = (
        not body_fixed[body]
        and (body_flags[body] & BodyFlags.DYNAMIC) != 0
        and body_inv_mass[body] > 0.0
        and last_body_q[body] == pose
        and last_body_qd[body] == body_qd[body]
    )
    if not reuse:
        x[start + 0] = center
        x[start + 1] = wp.transform_vector(pose, wp.vec3(1.0, 0.0, 0.0))
        x[start + 2] = wp.transform_vector(pose, wp.vec3(0.0, 1.0, 0.0))
        x[start + 3] = wp.transform_vector(pose, wp.vec3(0.0, 0.0, 1.0))

    # Keep inertial targets in the same affine coordinates as the current state.
    x_inertia[start + 0] = next_center
    x_inertia[start + 1] = wp.quat_rotate(next_rotation, wp.vec3(1.0, 0.0, 0.0))
    x_inertia[start + 2] = wp.quat_rotate(next_rotation, wp.vec3(0.0, 1.0, 0.0))
    x_inertia[start + 3] = wp.quat_rotate(next_rotation, wp.vec3(0.0, 0.0, 1.0))


@wp.func
def fit_affine_rotation(covariance: wp.mat33) -> wp.quat:
    """Fit a proper rotation to the mass-weighted affine map."""
    u, sigma, v = wp.svd3(covariance)
    rotation = wp.normalize(wp.quat_from_matrix(u @ wp.transpose(v)))

    # At the optimum R^T M is symmetric. One Newton correction reduces SVD
    # roundoff before differencing the rotations amplifies it by 1/dt.
    # In the right singular basis the rotational Hessian has pairwise sums
    # of the signed singular values. Skip the correction for ill-conditioned
    # fits, where dividing by a small curvature would amplify roundoff.
    curvature = wp.vec3(sigma[1] + sigma[2], sigma[0] + sigma[2], sigma[0] + sigma[1])
    if wp.min(curvature) > 1.0e-5 * wp.max(curvature):
        local = wp.transpose(wp.quat_to_matrix(rotation)) @ covariance
        torque = wp.vec3(local[2, 1] - local[1, 2], local[0, 2] - local[2, 0], local[1, 0] - local[0, 1])
        correction = v @ wp.cw_div(wp.transpose(v) @ torque, curvature)
        rotation = wp.normalize(rotation * wp.quat(0.5 * correction, 1.0))
    return rotation


@wp.kernel
def affine_to_body_kernel(
    x: wp.array[wp.vec3],
    v: wp.array[wp.vec3],
    body_q_in: wp.array[wp.transform],
    body_qd_in: wp.array[wp.spatial_vector],
    body_com: wp.array[wp.vec3],
    body_inertia: wp.array[wp.mat33],
    dt: float,
    body_mass: wp.array[float],
    body_flags: wp.array[int],
    body_fixed: wp.array[bool],
    fixed_pose: wp.array[wp.transform],
    # outputs
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    last_body_q: wp.array[wp.transform],
    last_body_qd: wp.array[wp.spatial_vector],
):
    body = wp.tid()
    last_body_q[body] = wp.transform(0.0)

    # Preserve prescribed state across buffer swaps, including zero-mass bodies.
    if (body_flags[body] & BodyFlags.KINEMATIC) != 0:
        body_q[body] = body_q_in[body]
        body_qd[body] = body_qd_in[body]
        return

    # Other bodies outside the ABD solve remain owned by another solver or caller.
    if body_mass[body] <= 0.0 or (body_flags[body] & BodyFlags.DYNAMIC) == 0:
        return

    start = 4 * body
    if body_fixed[body]:
        body_q[body] = fixed_pose[body]
        body_qd[body] = wp.spatial_vector(wp.vec3(0.0), wp.vec3(0.0))
        return
    center = x[start]
    linear = v[start]
    affine = wp.matrix_from_cols(x[start + 1], x[start + 2], x[start + 3])
    affine_velocity = wp.matrix_from_cols(v[start + 1], v[start + 2], v[start + 3])

    # The COM second moment defines the mass metric for the rigid fit.
    moment = inertia_to_second_moment(body_inertia[body])
    moment_scale = wp.trace(moment)
    if moment_scale > 0.0:
        moment = moment / moment_scale
    else:
        # Bodies without inertia still need a geometric pose fit.
        moment = wp.identity(3, float)

    rotation = fit_affine_rotation(affine @ moment)

    # Recover the previous configuration from the finite-difference velocity.
    previous_affine = affine - dt * affine_velocity
    previous_rotation = fit_affine_rotation(previous_affine @ moment)

    # Invert integrate_rigid_body's normalized Euler quaternion update:
    # delta_rotation = normalize(quat(0.5 * dt * angular, 1.0)).
    delta_rotation = rotation * wp.quat_inverse(previous_rotation)
    angular = wp.vec3(delta_rotation[0], delta_rotation[1], delta_rotation[2]) * (2.0 / (dt * delta_rotation[3]))

    pose = wp.transform(center - wp.quat_rotate(rotation, body_com[body]), rotation)
    twist = wp.spatial_vector(linear, angular)
    body_q[body] = pose
    body_qd[body] = twist
    last_body_q[body] = pose
    last_body_qd[body] = twist


# A fully limited/driven D6 needs at most six pairs, including its structural rows.
# Reference primitives still need only four slots (the prismatic markers).
_JOINT_PAIR_CAPACITY = 6
_mat43f = wp.types.matrix((4, 3), wp.float32)
_mat83f = wp.types.matrix((8, 3), wp.float32)
_mat243f = wp.types.matrix((24, 3), wp.float32)


@wp.struct
class AffineJointTangent:
    """PCG header; pair data occupy slots joint * capacity + [0, pair_count)."""

    body_a: int
    body_b: int
    pair_count: int
    direction_mask: int  # Bit i selects [0, r] instead of [1, r] for pair i.


@wp.struct
class AffineJointPrimitives:
    """Reference geometry and mass coefficients, read only during force evaluation."""

    world_fixed: bool
    pair_count: int
    anchors_a: _mat43f
    origins_b: _mat43f  # Parent point anchors or line/plane origins [m], or unit directions.
    stiffness_coefficients: wp.vec4  # Effective masses [kg] or revolute axis inertia [kg m^2].
    tangent_u: wp.vec3  # Shared parent-local sliding direction for prismatic pairs.
    segment_limits: wp.vec2  # Shared lower/upper coordinates along tangent_u [m].


@wp.func
def affine_body_frame(body: int, x: wp.array[wp.vec3], x_inertia: wp.array[wp.vec3], body_flags: wp.array[int]):
    if body < 0:
        return wp.vec3(0.0), wp.identity(3, float)
    positions = x
    if (body_flags[body] & BodyFlags.KINEMATIC) != 0:
        positions = x_inertia
    row = 4 * body
    return positions[row], wp.matrix_from_cols(positions[row + 1], positions[row + 2], positions[row + 3])


@wp.func
def affine_point_inverse_mass(mass: float, inertia: wp.mat33, weights: wp.vec4) -> float:
    """Return the reference inverse mass [1/kg] used to scale an affine joint row."""
    inverse_mass = weights[0] * weights[0] / mass
    anchor = wp.vec3(weights[1], weights[2], weights[3])
    if wp.length_sq(anchor) == 0.0:
        return inverse_mass
    scale = wp.trace(inertia)
    if scale <= 0.0:
        return wp.inf
    # Normalize the second moment S = trace(I) / 2 * Id - I.
    moment = (0.5 * scale * wp.identity(3, float) - inertia) / scale
    if wp.determinant(moment) > 1.0e-7:
        return inverse_mass + wp.dot(anchor, wp.inverse(moment) * anchor) / scale

    # Off-plane markers on a thin body couple to a massless affine direction.
    # Use the mean second moment trace(I)/6 for that mode in the penalty
    # metric only. An infinite inverse mass would disable the entire row.
    axes, moments = wp.eig3(moment)
    r = wp.transpose(axes) * anchor
    for axis in range(3):
        normalized = moments[axis] if moments[axis] > 1.0e-7 else 1.0 / 6.0
        inverse_mass += r[axis] * r[axis] / (scale * normalized)
    return inverse_mass


@wp.func
def affine_point_pair_jacobian(
    body_a: int, body_b: int, anchor_a: wp.vec3, anchor_b: wp.vec3, translation_weight: float
):
    """Map a point pair with [1, r], or a direction pair with [0, r], to affine blocks."""
    bodies = wp.vec2i(body_a, body_b)
    wa = wp.vec4(translation_weight, anchor_a[0], anchor_a[1], anchor_a[2])
    wb = -wp.vec4(translation_weight, anchor_b[0], anchor_b[1], anchor_b[2])
    if body_a == body_b:
        # Both anchors share the same four columns of J.
        wa += wb
        bodies[1] = -1
    return bodies, wp.matrix_from_rows(wa, wb)


@wp.func
def affine_point_pair_effective_mass(
    body_a: int,
    body_b: int,
    anchor_a: wp.vec3,
    anchor_b: wp.vec3,
    translation_weight: float,
    body_mass: wp.array[float],
    body_inertia: wp.array[wp.mat33],
    body_flags: wp.array[int],
) -> float:
    """Return reference effective mass [kg], excluding COM motion for direction pairs."""
    bodies, weights = affine_point_pair_jacobian(body_a, body_b, anchor_a, anchor_b, translation_weight)
    inverse_mass = float(0.0)
    for side in range(2):
        body = bodies[side]
        if body >= 0 and (body_flags[body] & BodyFlags.DYNAMIC) != 0 and body_mass[body] > 0.0:
            inverse_mass += affine_point_inverse_mass(body_mass[body], body_inertia[body], weights[side])
    if inverse_mass > 0.0:
        return 1.0 / inverse_mass
    return 0.0


@wp.func
def inverse_transverse_inertia(
    body: int,
    axis: wp.vec3,
    body_mass: wp.array[float],
    body_inertia: wp.array[wp.mat33],
    body_flags: wp.array[int],
) -> float:
    """Return the reciprocal mean COM inertia about the two axes perpendicular to the hinge."""
    if body < 0:
        return 0.0
    if (body_flags[body] & BodyFlags.DYNAMIC) == 0 or body_mass[body] <= 0.0:
        return 0.0
    inertia = body_inertia[body]
    transverse = 0.5 * (wp.trace(inertia) - wp.dot(axis, inertia * axis))
    if transverse <= 0.0:
        return wp.inf
    return 1.0 / transverse


@wp.func
def project_affine_point_pair(
    center_a: wp.vec3,
    frame_a: wp.mat33,
    anchor_a: wp.vec3,
    center_b: wp.vec3,
    frame_b: wp.mat33,
    origin: wp.vec3,
    local_u: wp.vec3,
    local_v: wp.vec3,
    limits: wp.vec2,
    project: bool,
):
    """Return the projected B anchor, separation, sliding direction, and plane normal.

    Anchors and projection tangents are COM-local (world-space for a world body).
    With project=False, origin is the point anchor. Otherwise use the span of u/v,
    or clamp a rank-one projection to limits. Interior lines have no axial curvature.
    The final vectors are the unit sliding direction for an interior line and the
    unit normal for a plane; both are zero for points and clamped endpoints.
    """
    offset = (center_a - center_b) + (frame_a * anchor_a - frame_b * origin)
    separation = offset
    sliding_direction = wp.vec3(0.0)
    plane_normal = wp.vec3(0.0)

    anchor_b = origin
    if project:
        u = frame_b * local_u
        v = frame_b * local_v
        normal = wp.cross(u, v)
        normal_sq = wp.length_sq(normal)
        u_sq = wp.length_sq(u)
        v_sq = wp.length_sq(v)
        # sin(angle)^2 makes the rank test independent of tangent scale.
        if normal_sq > 1.0e-12 * u_sq * v_sq:
            # Measure the projection in world space to account for affine shear.
            # The same coefficients locate the projected anchor in B's local frame.
            s = wp.dot(wp.cross(offset, v), normal) / normal_sq
            t = wp.dot(wp.cross(u, offset), normal) / normal_sq
            anchor_b = origin + s * local_u + t * local_v
            separation = (wp.dot(offset, normal) / normal_sq) * normal
            plane_normal = normal / wp.sqrt(normal_sq)
        else:
            # Project onto the longer surviving tangent, or keep the origin if both vanish.
            if v_sq > u_sq:
                u, local_u, u_sq = v, local_v, v_sq
            if u_sq > 0.0:
                t = wp.dot(offset, u) / u_sq
                lower, upper = limits[0], limits[1]
                if t < lower or t > upper:
                    # Outside the segment, the full point-to-endpoint displacement drives the spring.
                    t = wp.clamp(t, lower, upper)
                    separation = offset - t * u
                else:
                    separation = wp.cross(u, wp.cross(offset, u)) / u_sq
                    sliding_direction = u / wp.sqrt(u_sq)
                anchor_b = origin + t * local_u

    return anchor_b, separation, sliding_direction, plane_normal


@wp.func
def is_weld(kind: int, linear_count: int, angular_count: int):
    return kind == JointType.FIXED or (kind == JointType.D6 and linear_count == 0 and angular_count == 0)


@wp.func
def d6_pair_geometry(
    index: int,
    linear_count: int,
    angular_count: int,
    axis_start: int,
    axes: wp.array[wp.vec3],
):
    """Return joint-local child marker, parent origin, projection tangents, and direction flag.

    One point/line/plane row constrains translation when fewer than three axes
    are free. Angular rows use directions, independent of the joint origins:
    two matching directions lock rotation, one leaves twist free, and a
    direction in a plane leaves two intrinsic angular coordinates free.
    All angular markers have a reference length of 1 m.
    """
    marker = wp.vec3(0.0)
    origin = wp.vec3(0.0)
    u = wp.vec3(0.0)
    v = wp.vec3(0.0)
    translation_count = int(linear_count < 3)
    direction_only = index >= translation_count
    if not direction_only:
        if linear_count >= 1:
            u = axes[axis_start]
        if linear_count == 2:
            v = axes[axis_start + 1]
    else:
        angular_index = index - translation_count
        angular_start = axis_start + linear_count
        if angular_count == 0:
            marker = wp.vec3(1.0, 0.0, 0.0)
            if angular_index == 1:
                marker = wp.vec3(0.0, 1.0, 0.0)
            origin = marker
        elif angular_count == 1:
            marker = wp.normalize(axes[angular_start])
            origin = marker
        elif angular_count == 2:
            # For R = R0(q0) R1(q1), the child second axis stays perpendicular
            # to the parent first axis. Use the same reference basis as FK.
            axis0, axis1 = transform_2d_rotational_axes(axes[angular_start], axes[angular_start + 1], 0.0)
            marker = axis1
            u = axis1
            v = wp.cross(axis0, axis1)
    return marker, origin, u, v, direction_only


@wp.func
def affine_joint_rotation(frame: wp.mat33):
    """Extract a proper rotation for angular coordinates from the current affine frame."""
    u, _s, v = wp.svd3(frame)
    return wp.normalize(wp.quat_from_matrix(u * wp.transpose(v)))


@wp.func
def joint_limit_error(value: float, lower: float, upper: float):
    """Return signed violation; MAXVAL endpoints denote unlimited coordinates."""
    error = float(0.0)
    if lower > -MAXVAL and value < lower:
        error = value - lower
    elif upper < MAXVAL and value > upper:
        error = value - upper
    return error


@wp.func
def affine_linear_covectors(frame: wp.mat33, axes: wp.array[wp.vec3], start: int, count: int):
    """Rows of the dual sliding basis, so other free axes have zero limit curvature."""
    dual = wp.mat33(0.0)
    if count > 0:
        u = frame * axes[start]
        if count == 1 and wp.length_sq(u) > 1.0e-12:
            dual[0] = u / wp.length_sq(u)
        elif count >= 2:
            v = frame * axes[start + 1]
            normal = wp.cross(u, v)
            if count == 2 and wp.length_sq(normal) > 1.0e-12 * wp.length_sq(u) * wp.length_sq(v):
                dual[0] = wp.cross(v, normal) / wp.length_sq(normal)
                dual[1] = wp.cross(normal, u) / wp.length_sq(normal)
            elif count == 3:
                w = frame * axes[start + 2]
                basis = wp.matrix_from_cols(u, v, w)
                if wp.abs(wp.determinant(basis)) > 1.0e-8:
                    dual = wp.inverse(basis)
    return dual


@wp.func
def affine_angular_coordinates(axes: wp.array[wp.vec3], start: int, count: int, q_p: wp.quat, q_c: wp.quat):
    """Use Newton's signed twist / intrinsic Euler coordinates and their angular covectors."""
    angles = wp.vec3(0.0)
    covectors = wp.mat33(0.0)
    if count == 1:
        axis = wp.normalize(axes[start])
        relative = wp.quat_inverse(q_p) * q_c
        # SVD may choose either quaternion sign. Limits use the principal signed
        # angle, independent of that choice (no accumulated multi-turn coordinate).
        if relative[3] < 0.0:
            relative = -relative
        angles[0] = wp.quat_twist_angle_signed(axis, relative)
        # Derivative of 2 atan2(dot(axis, q.xyz), q.w), including off-axis swing.
        v = wp.vec3(relative[0], relative[1], relative[2])
        w = relative[3]
        t = wp.dot(axis, v)
        denominator = w * w + t * t
        gradient = axis
        if denominator > 1.0e-8:
            gradient = (w * w * axis + w * wp.cross(v, axis) + t * v) / denominator
        covectors[0] = wp.quat_rotate(q_p, gradient)
    elif count >= 2:
        angles, covectors = eval_angular_coordinates(axes, start, count, q_p, q_c)
    return angles, covectors


@wp.func
def affine_joint_drive(
    mode: int,
    q: float,
    qd: float,
    target_q: float,
    target_qd: float,
    kp: float,
    kd: float,
    effort_limit: float,
    applied_effort: float,
    inv_dt: float,
):
    """Return scalar effort and a PSD implicit solve tangent in joint-coordinate units.

    POSITION damps toward zero velocity; only VELOCITY/POSITION_VELOCITY read
    target_qd. NONE and EFFORT have no target feedback. joint_f is an independent
    applied generalized force, including in EFFORT mode, so actuator saturation
    does not clip it. This also avoids clipping external Actuator outputs twice.

    Saturated feedback integrates to a Huber potential in the current coordinate,
    with unsaturated curvature h = kp + kd/dt. Use its quadratic majorizer
    h * min(1, limit/abs(raw_effort)), not the zero derivative of the constant
    force branch: an undamped Newton step with that derivative can jump between
    opposite saturation branches indefinitely on low-inertia bodies. The bound
    touches the potential and has the correct gradient at the current iterate;
    it changes convergence, not the clipped force or the converged equilibrium.
    """
    position_gain = float(0.0)
    velocity_gain = float(0.0)
    velocity_target = float(0.0)
    if mode == JointTargetMode.POSITION or mode == JointTargetMode.POSITION_VELOCITY:
        position_gain = wp.max(kp, 0.0)
        velocity_gain = wp.max(kd, 0.0)
    if mode == JointTargetMode.VELOCITY or mode == JointTargetMode.POSITION_VELOCITY:
        velocity_gain = wp.max(kd, 0.0)
        velocity_target = target_qd
    effort = position_gain * (target_q - q) + velocity_gain * (velocity_target - qd)
    tangent = position_gain + velocity_gain * inv_dt
    bound = wp.max(effort_limit, 0.0)
    if wp.abs(effort) >= bound:
        if wp.abs(effort) > 0.0:
            tangent *= bound / wp.abs(effort)
        else:
            tangent = 0.0
        effort = wp.clamp(effort, -bound, bound)
    return effort + applied_effort, tangent


@wp.kernel
def propagate_world_fixed_bodies_kernel(
    joint_world_start: wp.array[int],
    joint_type: wp.array[int],
    joint_dof_dim: wp.array2d[int],
    joint_enabled: wp.array[bool],
    joint_parent: wp.array[int],
    joint_child: wp.array[int],
    joint_X_p: wp.array[wp.transform],
    joint_X_c: wp.array[wp.transform],
    body_flags: wp.array[int],
    # outputs
    body_fixed: wp.array[bool],
    fixed_pose: wp.array[wp.transform],
):
    """Mark descendants of enabled world welds in an initially cleared mask.

    One thread owns each world's joints, avoiding races between propagation
    levels. Repeat until unchanged to handle unordered joints and fixed loops.
    The last thread owns global joints, which can precede and follow the worlds.
    """
    world = wp.tid()
    start = joint_world_start[world]
    end = joint_world_start[world + 1]
    prefix_count = int(0)
    if world == joint_world_start.shape[0] - 2:
        prefix_count = joint_world_start[0]
    changed = bool(True)
    while changed:
        changed = bool(False)
        for index in range(prefix_count + end - start):
            joint = index if index < prefix_count else start + index - prefix_count
            if joint_enabled[joint] and is_weld(joint_type[joint], joint_dof_dim[joint, 0], joint_dof_dim[joint, 1]):
                parent = joint_parent[joint]
                child = joint_child[joint]
                anchored = parent == -1
                if parent >= 0:
                    anchored = body_fixed[parent]
                if anchored and not body_fixed[child] and (body_flags[child] & BodyFlags.KINEMATIC) == 0:
                    anchor = joint_X_p[joint]
                    if parent >= 0:
                        anchor = wp.transform_multiply(fixed_pose[parent], anchor)
                    fixed_pose[child] = wp.transform_multiply(anchor, wp.transform_inverse(joint_X_c[joint]))
                    body_fixed[child] = True
                    changed = True


@wp.kernel
def update_joint_primitives_kernel(
    body_fixed: wp.array[bool],
    joint_type: wp.array[int],
    joint_dof_dim: wp.array2d[int],
    joint_parent: wp.array[int],
    joint_child: wp.array[int],
    joint_X_p: wp.array[wp.transform],
    joint_X_c: wp.array[wp.transform],
    joint_qd_start: wp.array[int],
    joint_axis: wp.array[wp.vec3],
    joint_limit_lower: wp.array[float],
    joint_limit_upper: wp.array[float],
    body_com: wp.array[wp.vec3],
    body_mass: wp.array[float],
    body_inertia: wp.array[wp.mat33],
    body_flags: wp.array[int],
    # outputs
    primitives: wp.array[AffineJointPrimitives],
    tangents: wp.array[AffineJointTangent],
):
    """Prepare one fixed-capacity record per joint without counting or compacting pairs."""
    joint = wp.tid()
    child = joint_child[joint]
    parent = joint_parent[joint]
    kind = joint_type[joint]
    linear_count = joint_dof_dim[joint, 0]
    angular_count = joint_dof_dim[joint, 1]
    weld = is_weld(kind, linear_count, angular_count)
    primitive = AffineJointPrimitives()
    tangent = AffineJointTangent()
    tangent.body_a = child
    tangent.body_b = parent
    # A world weld or a loop between two fixed bodies has no active DOFs.
    # Reconsider it on the next step in case an upstream weld is released.
    parent_fixed = parent < 0 or body_fixed[parent]
    if parent_fixed and (weld or body_fixed[child]):
        primitive.world_fixed = True
        primitives[joint] = primitive
        tangents[joint] = tangent
        return

    # Leave the tangent inactive until eval; disabled joints can be enabled later.
    if kind == JointType.BALL:
        primitive.pair_count = 1
    elif kind == JointType.REVOLUTE:
        primitive.pair_count = 2
    elif weld:
        primitive.pair_count = 3
    elif kind == JointType.PRISMATIC:
        primitive.pair_count = 4
    elif kind == JointType.D6 and not weld:
        primitive.pair_count = int(linear_count < 3)
        if angular_count == 0:
            primitive.pair_count += 2
        elif angular_count < 3:
            primitive.pair_count += 1

    parent_com = wp.vec3(0.0)
    if parent >= 0:
        parent_com = body_com[parent]
    # World-fixed bodies contribute zero inverse mass, but retain their body-local geometry.
    mass_body_a = -1 if body_fixed[child] else child
    mass_body_b = -1 if parent_fixed else parent

    axis = wp.vec3(0.0)
    transverse = wp.vec3(0.0)
    reference_offset = wp.vec3(0.0)
    if kind == JointType.REVOLUTE or kind == JointType.PRISMATIC:
        axis = wp.normalize(joint_axis[joint_qd_start[joint]])
    if kind == JointType.PRISMATIC:
        dof = joint_qd_start[joint]
        lower, upper = joint_limit_lower[dof], joint_limit_upper[dof]
        transverse, _ = orthonormal_basis(axis)
        primitive.tangent_u = wp.transform_vector(joint_X_p[joint], axis)
        # Child markers lie at +/-0.5 m; expand the parent's interval accordingly.
        # Infinite endpoints stay separate from the origin to avoid cancellation.
        primitive.segment_limits = wp.vec2(
            lower - 0.5 if lower > -MAXVAL else -wp.inf,
            upper + 0.5 if upper < MAXVAL else wp.inf,
        )
        reference_offset = wp.clamp(0.0, lower, upper) * axis

    for index in range(primitive.pair_count):
        local_anchor = wp.vec3(0.0)
        line_offset = wp.vec3(0.0)
        if kind == JointType.PRISMATIC:
            # Four child markers project onto two parent lines, 1 m apart.
            line_offset = (float(index // 2) - 0.5) * transverse
            local_anchor = line_offset + (float(index % 2) - 0.5) * axis
        elif weld:
            # Three non-collinear markers lock rigid translation and rotation.
            if index == 1:
                local_anchor = wp.vec3(1.0, 0.0, 0.0)
            elif index == 2:
                local_anchor = wp.vec3(0.0, 1.0, 0.0)
        elif kind == JointType.REVOLUTE and index == 1:
            # Tilt resistance depends on transverse inertia, independent of the hinge location.
            axis_a = wp.transform_vector(joint_X_c[joint], axis)
            axis_b = wp.transform_vector(joint_X_p[joint], axis)
            primitive.anchors_a[index] = axis_a
            primitive.origins_b[index] = axis_b
            tangent.direction_mask = tangent.direction_mask | (1 << index)
            inverse_inertia = inverse_transverse_inertia(mass_body_a, axis_a, body_mass, body_inertia, body_flags)
            inverse_inertia += inverse_transverse_inertia(mass_body_b, axis_b, body_mass, body_inertia, body_flags)
            if inverse_inertia > 0.0:
                primitive.stiffness_coefficients[index] = 1.0 / inverse_inertia
            continue

        anchor_a = wp.transform_point(joint_X_c[joint], local_anchor) - body_com[child]
        anchor_b = wp.transform_point(joint_X_p[joint], local_anchor + reference_offset) - parent_com
        primitive.anchors_a[index] = anchor_a
        primitive.origins_b[index] = anchor_b
        if kind == JointType.PRISMATIC:
            primitive.origins_b[index] = wp.transform_point(joint_X_p[joint], line_offset) - parent_com
        translation_weight = float(1.0)
        if kind == JointType.D6 and not weld:
            marker, origin, _u, _v, direction_only = d6_pair_geometry(
                index, linear_count, angular_count, joint_qd_start[joint], joint_axis
            )
            anchor_a = wp.transform_point(joint_X_c[joint], marker) - body_com[child]
            anchor_b = wp.transform_point(joint_X_p[joint], marker) - parent_com
            primitive.origins_b[index] = wp.transform_point(joint_X_p[joint], origin) - parent_com
            if direction_only:
                # Direction rows never depend on COM or joint-frame translations.
                translation_weight = 0.0
                anchor_a = wp.transform_vector(joint_X_c[joint], marker)
                anchor_b = wp.transform_vector(joint_X_p[joint], marker)
                primitive.origins_b[index] = wp.transform_vector(joint_X_p[joint], origin)
                tangent.direction_mask = tangent.direction_mask | (1 << index)
            primitive.anchors_a[index] = anchor_a
        primitive.stiffness_coefficients[index] = affine_point_pair_effective_mass(
            mass_body_a, mass_body_b, anchor_a, anchor_b, translation_weight, body_mass, body_inertia, body_flags
        )
    primitives[joint] = primitive
    tangents[joint] = tangent


@wp.func
def project_limit_reactions(multipliers: wp.vec2, rhos: wp.vec2, gaps: wp.vec2) -> wp.vec2:
    """Project each bound independently, including iterates just inside the interval."""
    reactions = wp.vec2(0.0)
    for side in range(2):
        if rhos[side] > 0.0 and gaps[side] > -MAXVAL:
            reactions[side] = wp.max(0.0, multipliers[side] + rhos[side] * gaps[side])
    return reactions


@wp.kernel
def eval_affine_joints_kernel(
    x: wp.array[wp.vec3],
    x_inertia: wp.array[wp.vec3],
    x_prev: wp.array[wp.vec3],
    body_qd: wp.array[wp.spatial_vector],
    body_flags: wp.array[int],
    body_com: wp.array[wp.vec3],
    body_mass: wp.array[float],
    body_inertia: wp.array[wp.mat33],
    joint_type: wp.array[int],
    joint_dof_dim: wp.array2d[int],
    joint_qd_start: wp.array[int],
    joint_target_q_start: wp.array[int],
    joint_axis: wp.array[wp.vec3],
    joint_armature: wp.array[float],
    joint_X_p: wp.array[wp.transform],
    joint_X_c: wp.array[wp.transform],
    joint_limit_lower: wp.array[float],
    joint_limit_upper: wp.array[float],
    joint_target_mode: wp.array[int],
    joint_target_ke: wp.array[float],
    joint_target_kd: wp.array[float],
    joint_effort_limit: wp.array[float],
    joint_target_q: wp.array[float],
    joint_target_qd: wp.array[float],
    joint_f: wp.array[float],
    joint_enabled: wp.array[bool],
    body_fixed: wp.array[bool],
    primitives: wp.array[AffineJointPrimitives],
    pair_multipliers: wp.array[wp.vec3],
    limit_multipliers: wp.array[wp.vec2],
    stiffness_ratio: float,
    rho_scale: float,
    inv_dt_sq: float,
    joint_qd_count: int,
    assemble: bool,
    # in/out
    tangents: wp.array[AffineJointTangent],
    # outputs
    pair_anchors_a: wp.array[wp.vec3],
    pair_anchors_b: wp.array[wp.vec3],
    pair_hessians: wp.array[wp.vec4],
    pair_residuals: wp.array[wp.vec3],
    limit_errors: wp.array[wp.vec2],
    limit_rhos: wp.array[wp.vec2],
    rhs: wp.array[wp.vec3],
    hessian_diag: wp.array[wp.mat33],
):
    """Evaluate structural pairs, limits, and drives; atomically add each body block once.

    Limits are frozen active during PCG and reevaluated each nonlinear iteration.
    Their PSD tangent is rank one along the boundary normal, never k I. Angular
    limits use a direction pair with a 1 m lever and the coordinate's angular
    covector; this preserves the other rigid angular DOFs and all translations.
    As with projected structural pairs, the affine extension is a frozen-geometry
    approximation, not the exact Hessian away from the rigid constraint manifold.
    Drives share the coordinate's limit pair. qd uses the displacement from the
    step's input pose to this iterate, so kd/dt participates in the implicit solve.
    Drive gains retain their physical units; joint_stiffness_ratio scales limits
    and structural constraints only. With AL enabled, every constrained row also
    receives rho based on its effective mass or inertia, even when the user ratio
    is zero. Effort and tangent are assembled independently.
    Prismatic, revolute, and D6 armature contributes generalized inertia using
    the relative motion of the input bodies as its inertial predictor.
    """
    joint = wp.tid()
    previous = tangents[joint]
    tangent = AffineJointTangent()
    tangent.body_a = previous.body_a
    tangent.body_b = previous.body_b
    primitive = primitives[joint]
    # Only the structural bits survive; active limit slots may change order this iteration.
    tangent.direction_mask = previous.direction_mask & ((1 << primitive.pair_count) - 1)
    slot_start = joint * _JOINT_PAIR_CAPACITY
    enabled = joint_enabled[joint] and not primitive.world_fixed
    kind = joint_type[joint]
    linear_count = joint_dof_dim[joint, 0]
    angular_count = joint_dof_dim[joint, 1]
    weld = is_weld(kind, linear_count, angular_count)
    coordinate_count = int(0)
    if kind == JointType.D6:
        coordinate_count = linear_count + angular_count
    elif kind == JointType.REVOLUTE or kind == JointType.PRISMATIC or kind == JointType.DISTANCE:
        coordinate_count = 1
    qd_start = joint_qd_start[joint]
    qd_end = joint_qd_count
    if joint + 1 < joint_qd_start.shape[0]:
        qd_end = joint_qd_start[joint + 1]
    for dof in range(qd_start, qd_end):
        limit_errors[dof] = wp.vec2(-MAXVAL, -MAXVAL)
        if assemble:
            limit_rhos[dof] = wp.vec2(0.0)
    if not enabled or (primitive.pair_count == 0 and coordinate_count == 0):
        # Clear both count and cached Hessians so PCG cannot reuse an inactive joint.
        tangents[joint] = tangent
        for index in range(_JOINT_PAIR_CAPACITY):
            pair_hessians[slot_start + index] = wp.vec4(0.0)
            pair_residuals[slot_start + index] = wp.vec3(0.0)
        return

    center_a, frame_a = affine_body_frame(tangent.body_a, x, x_inertia, body_flags)
    center_b, frame_b = affine_body_frame(tangent.body_b, x, x_inertia, body_flags)
    # Build geometry from the current nonlinear iterate, including prescribed kinematic poses.
    origin_a = wp.vec3(0.0)
    origin_b = wp.vec3(0.0)
    inv_frame_a = wp.mat33(0.0)
    inv_frame_b = wp.mat33(0.0)
    linear_covectors = wp.mat33(0.0)
    angles = wp.vec3(0.0)
    angular_covectors = wp.mat33(0.0)
    previous_angles = wp.vec3(0.0)
    previous_linear = wp.vec3(0.0)
    linear_velocity = wp.vec3(0.0)
    angular_velocity = wp.vec3(0.0)
    inv_dt = wp.sqrt(inv_dt_sq)
    mass_body_a = tangent.body_a
    mass_body_b = tangent.body_b
    if body_fixed[tangent.body_a]:
        mass_body_a = -1
    if tangent.body_b >= 0:
        if body_fixed[tangent.body_b]:
            mass_body_b = -1
    axis_start = joint_qd_start[joint]
    if coordinate_count > 0:
        origin_a = wp.transform_get_translation(joint_X_c[joint]) - body_com[tangent.body_a]
        origin_b = wp.transform_get_translation(joint_X_p[joint])
        if tangent.body_b >= 0:
            origin_b -= body_com[tangent.body_b]
        # An invalid affine frame has no inverse projection; structural/rigidity
        # rows must recover it before limits can be evaluated safely.
        if wp.abs(wp.determinant(frame_a)) < 1.0e-8 or wp.abs(wp.determinant(frame_b)) < 1.0e-8:
            coordinate_count = 0
        else:
            inv_frame_a = wp.inverse(frame_a)
            inv_frame_b = wp.inverse(frame_b)
            prev_center_a, prev_frame_a = affine_body_frame(tangent.body_a, x_prev, x_prev, body_flags)
            prev_center_b, prev_frame_b = affine_body_frame(tangent.body_b, x_prev, x_prev, body_flags)
            child_twist = body_qd[tangent.body_a]
            parent_twist = wp.spatial_vector()
            if tangent.body_b >= 0:
                parent_twist = body_qd[tangent.body_b]
            if kind == JointType.D6 or kind == JointType.PRISMATIC:
                parent_joint_frame = frame_b * wp.quat_to_matrix(wp.transform_get_rotation(joint_X_p[joint]))
                linear_covectors = affine_linear_covectors(parent_joint_frame, joint_axis, axis_start, linear_count)
                previous_joint_frame = prev_frame_b * wp.quat_to_matrix(wp.transform_get_rotation(joint_X_p[joint]))
                previous_covectors = affine_linear_covectors(previous_joint_frame, joint_axis, axis_start, linear_count)
                child_offset = prev_frame_a * origin_a
                parent_offset = prev_center_a + child_offset - prev_center_b
                previous_delta = parent_offset - prev_frame_b * origin_b
                previous_linear = previous_covectors * previous_delta
                # Evaluate both twists at the child anchor to account for rotation of the parent frame.
                linear_velocity = previous_covectors * (
                    velocity_at_point(child_twist, child_offset) - velocity_at_point(parent_twist, parent_offset)
                )
            needs_angles = bool(False)
            if kind == JointType.D6 or kind == JointType.REVOLUTE:
                for axis in range(angular_count):
                    dof = axis_start + linear_count + axis
                    if joint_limit_lower[dof] > -MAXVAL or joint_limit_upper[dof] < MAXVAL:
                        needs_angles = True
                    if joint_target_mode[dof] != JointTargetMode.NONE:
                        needs_angles = True
                    if joint_f and joint_f[dof] != 0.0:
                        needs_angles = True
                    if joint_armature[dof] > 0.0:
                        needs_angles = True
            if needs_angles:
                q_p = affine_joint_rotation(frame_b) * wp.transform_get_rotation(joint_X_p[joint])
                q_c = affine_joint_rotation(frame_a) * wp.transform_get_rotation(joint_X_c[joint])
                angles, angular_covectors = affine_angular_coordinates(
                    joint_axis, axis_start + linear_count, angular_count, q_p, q_c
                )
                previous_q_p = affine_joint_rotation(prev_frame_b) * wp.transform_get_rotation(joint_X_p[joint])
                previous_q_c = affine_joint_rotation(prev_frame_a) * wp.transform_get_rotation(joint_X_c[joint])
                previous_angles, previous_angular_covectors = affine_angular_coordinates(
                    joint_axis, axis_start + linear_count, angular_count, previous_q_p, previous_q_c
                )
                angular_velocity = previous_angular_covectors * (
                    wp.spatial_bottom(child_twist) - wp.spatial_bottom(parent_twist)
                )
    forces = _mat83f()
    diagonals = _mat243f()
    bodies = wp.vec2i(tangent.body_a, tangent.body_b)
    if bodies[0] == bodies[1]:
        bodies[1] = -1

    for index in range(primitive.pair_count + coordinate_count):
        slot = slot_start + tangent.pair_count
        anchor_a = wp.vec3(0.0)
        anchor_b = wp.vec3(0.0)
        translation_weight = float(1.0)
        stiffness = float(0.0)
        force = wp.vec3(0.0)
        sliding_direction = wp.vec3(0.0)
        plane_normal = wp.vec3(0.0)
        if index < primitive.pair_count:
            anchor_a = primitive.anchors_a[index]
            stiffness = primitive.stiffness_coefficients[index] * stiffness_ratio * inv_dt_sq
            if rho_scale > 0.0:
                stiffness += rho_scale * primitive.stiffness_coefficients[index] * inv_dt_sq
            if (tangent.direction_mask & (1 << index)) != 0:
                translation_weight = 0.0
            u = primitive.tangent_u
            v = wp.vec3(0.0)
            limits = primitive.segment_limits
            project = kind == JointType.PRISMATIC
            if kind == JointType.D6 and not weld:
                _marker, _origin, local_u, local_v, _direction_only = d6_pair_geometry(
                    index, linear_count, angular_count, axis_start, joint_axis
                )
                u = wp.transform_vector(joint_X_p[joint], local_u)
                v = wp.transform_vector(joint_X_p[joint], local_v)
                limits = wp.vec2(-wp.inf, wp.inf)
                project = wp.length_sq(u) > 0.0 or wp.length_sq(v) > 0.0
            anchor_b, separation, sliding_direction, plane_normal = project_affine_point_pair(
                translation_weight * center_a,
                frame_a,
                anchor_a,
                translation_weight * center_b,
                frame_b,
                primitive.origins_b[index],
                u,
                v,
                limits,
                project,
            )
            force = -stiffness * separation
            augmented_multiplier = pair_multipliers[slot]
            if wp.length_sq(plane_normal) > 0.0:
                augmented_multiplier = wp.dot(augmented_multiplier, plane_normal) * plane_normal
            elif wp.length_sq(sliding_direction) > 0.0:
                augmented_multiplier = (
                    augmented_multiplier - wp.dot(augmented_multiplier, sliding_direction) * sliding_direction
                )
            if rho_scale > 0.0:
                force -= augmented_multiplier
            pair_residuals[slot] = separation
        else:
            axis = index - primitive.pair_count
            dof = axis_start + axis
            lower = joint_limit_lower[dof]
            upper = joint_limit_upper[dof]
            delta = center_a + frame_a * origin_a - center_b - frame_b * origin_b
            error = float(0.0)
            drive_effort = float(0.0)
            drive_tangent = float(0.0)
            scale = float(1.0)
            coordinate = float(0.0)
            velocity = float(0.0)
            reference_a = origin_a
            reference_b = origin_b
            anchor_a = origin_a
            if kind == JointType.DISTANCE:
                # Use the same disabled bounds for the penalty and multiplier updates.
                lower = lower if lower >= 0.0 else -MAXVAL
                upper = upper if upper >= 0.0 else MAXVAL
                coordinate = wp.length(delta)
                error = joint_limit_error(coordinate, lower, upper)
                # At coincidence, choose a stable parent-frame direction to open a minimum distance.
                plane_normal = wp.normalize(wp.transform_vector(joint_X_p[joint], wp.vec3(1.0, 0.0, 0.0)))
                plane_normal = wp.normalize(frame_b * plane_normal)
                if coordinate > 1.0e-8:
                    plane_normal = delta / coordinate
                anchor_b = origin_b + inv_frame_b * ((coordinate - error) * plane_normal)
                reference_b = anchor_b
            elif axis < linear_count:
                covector = linear_covectors[axis]
                scale = wp.length(covector)
                if scale < 1.0e-8:
                    continue
                coordinate = wp.dot(covector, delta)
                velocity = (coordinate - previous_linear[axis]) * inv_dt
                # Prismatic segment endpoints already enforce its limits.
                if kind != JointType.PRISMATIC:
                    error = joint_limit_error(coordinate, lower, upper) / scale
                plane_normal = covector / scale
                anchor_b = origin_b + inv_frame_b * (delta - error * plane_normal)
                reference_b = anchor_b
            else:
                angular_axis = axis - linear_count
                covector = angular_covectors[angular_axis]
                scale = wp.length(covector)
                if scale < 1.0e-8 or not wp.isfinite(scale):
                    continue
                coordinate = angles[angular_axis]
                angle_increment = coordinate - previous_angles[angular_axis]
                velocity = wp.atan2(wp.sin(angle_increment), wp.cos(angle_increment)) * inv_dt
                error = joint_limit_error(coordinate, lower, upper) / scale
                # A pure direction pair makes a force couple with no COM force.
                # r x n = normalized(covector), so its rigid Jacobian is dq / |covector|.
                # The linearized boundary target avoids the sin(error) reversal of a
                # chord spring for large angular violations. Other angular coordinates
                # remain in the nullspace of the rank-one tangent.
                lever, _unused = orthonormal_basis(covector / scale)
                plane_normal = wp.cross(covector / scale, lever)
                anchor_a = inv_frame_a * lever
                anchor_b = inv_frame_b * (lever - error * plane_normal)
                reference_a = anchor_a
                reference_b = inv_frame_b * lever
                translation_weight = 0.0
            lower_gap = float(-MAXVAL)
            upper_gap = float(-MAXVAL)
            if kind != JointType.PRISMATIC:
                if lower > -MAXVAL:
                    lower_gap = (lower - coordinate) / scale
                if upper < MAXVAL:
                    upper_gap = (coordinate - upper) / scale
            gaps = wp.vec2(lower_gap, upper_gap)
            limit_errors[dof] = gaps
            if not assemble:
                # Use the active set and metric from the solve. A newly
                # crossed bound has not yet resisted the load, so feeding its
                # free displacement into the multiplier would overshoot.
                continue
            if kind == JointType.PRISMATIC or kind == JointType.REVOLUTE or kind == JointType.D6:
                target = float(0.0)
                target_velocity = float(0.0)
                applied_effort = float(0.0)
                if joint_target_q:
                    target = wp.clamp(joint_target_q[joint_target_q_start[joint] + axis], lower, upper)
                if joint_target_qd:
                    target_velocity = joint_target_qd[dof]
                if joint_f:
                    applied_effort = joint_f[dof]
                drive_effort, drive_tangent = affine_joint_drive(
                    joint_target_mode[dof],
                    coordinate,
                    velocity,
                    target,
                    target_velocity,
                    joint_target_ke[dof],
                    joint_target_kd[dof],
                    joint_effort_limit[dof],
                    applied_effort,
                    inv_dt,
                )
            # Armature resists changes from the input speed. Style3D advances
            # body twists, so the state's generalized velocities can be stale.
            if (kind == JointType.PRISMATIC or kind == JointType.REVOLUTE or kind == JointType.D6) and joint_armature[
                dof
            ] > 0.0:
                if axis < linear_count:
                    input_velocity = linear_velocity[axis]
                else:
                    input_velocity = angular_velocity[axis - linear_count]
                drive_effort += joint_armature[dof] * inv_dt * (input_velocity - velocity)
                drive_tangent += joint_armature[dof] * inv_dt_sq
            # Use the feasible projected anchors for the mass coefficient; ratio/dt^2
            # is applied here just as for structural rows, independently of joint_limit_ke.
            effective_mass = affine_point_pair_effective_mass(
                mass_body_a,
                mass_body_b,
                reference_a,
                reference_b,
                translation_weight,
                body_mass,
                body_inertia,
                body_flags,
            )
            base_stiffness = effective_mass * stiffness_ratio * inv_dt_sq
            rho = rho_scale * effective_mass * inv_dt_sq
            reactions = project_limit_reactions(limit_multipliers[dof], wp.vec2(rho), gaps)
            if (
                error == 0.0
                and reactions[0] == 0.0
                and reactions[1] == 0.0
                and drive_effort == 0.0
                and drive_tangent == 0.0
            ):
                continue
            # The base penalty follows the gap. The AL tangent follows the
            # projected reaction, which can persist after crossing the bound.
            stiffness = base_stiffness if lower_gap >= 0.0 or upper_gap >= 0.0 else 0.0
            active_rhos = wp.vec2(0.0)
            for side in range(2):
                if reactions[side] > 0.0:
                    stiffness += rho
                    active_rhos[side] = rho
            limit_rhos[dof] = active_rhos
            if translation_weight == 0.0:
                tangent.direction_mask = tangent.direction_mask | (1 << tangent.pair_count)
            # The pair has unit normal (and a 1 m angular lever): J_q = scale J_pair.
            # Preserve the authored N/m or N*m/rad gain through both mappings.
            force += (reactions[0] - reactions[1] - base_stiffness * error + scale * drive_effort) * plane_normal
            stiffness += scale * scale * drive_tangent
            pair_residuals[slot] = wp.vec3(0.0)
        tangent.pair_count += 1
        pair_anchors_a[slot] = anchor_a
        pair_anchors_b[slot] = anchor_b
        # A zero first component encodes H = v v^T for planes. Otherwise H = k I - v v^T:
        # interior lines use v = sqrt(k) u; points and clamped endpoints use v = 0.
        v = wp.sqrt(stiffness) * sliding_direction
        hessian = stiffness * wp.identity(3, float) - wp.outer(v, v)
        packed_stiffness = stiffness
        if wp.length_sq(plane_normal) > 0.0:
            v = wp.sqrt(stiffness) * plane_normal
            packed_stiffness = 0.0
            hessian = wp.outer(v, v)
        pair_hessians[slot] = wp.vec4(packed_stiffness, v[0], v[1], v[2])
        if not assemble:
            continue
        # Assemble the diagonal from the same representation that PCG multiplies.
        _, weights = affine_point_pair_jacobian(tangent.body_a, tangent.body_b, anchor_a, anchor_b, translation_weight)
        # Different anchors have different Jacobians: map each pair before summing.
        for side in range(2):
            if bodies[side] >= 0:
                for block in range(4):
                    row = 4 * side + block
                    w = weights[side, block]
                    forces[row] += w * force
                    for component in range(3):
                        diagonals[3 * row + component] += (w * w) * hessian[component]

    tangents[joint] = tangent
    for index in range(tangent.pair_count, _JOINT_PAIR_CAPACITY):
        pair_hessians[slot_start + index] = wp.vec4(0.0)
        pair_residuals[slot_start + index] = wp.vec3(0.0)
    if not assemble:
        return
    for side in range(2):
        if bodies[side] >= 0:
            for block in range(4):
                row = 4 * side + block
                diagonal = wp.matrix_from_rows(diagonals[3 * row], diagonals[3 * row + 1], diagonals[3 * row + 2])
                wp.atomic_add(rhs, 4 * bodies[side] + block, forces[row])
                wp.atomic_add(hessian_diag, 4 * bodies[side] + block, diagonal)


@wp.kernel
def update_affine_joint_multipliers_kernel(
    joint_qd_start: wp.array[int],
    joint_qd_count: int,
    joint_enabled: wp.array[bool],
    primitives: wp.array[AffineJointPrimitives],
    pair_residuals: wp.array[wp.vec3],
    limit_errors: wp.array[wp.vec2],
    limit_rhos: wp.array[wp.vec2],
    rho_scale: float,
    inv_dt_sq: float,
    pair_multipliers: wp.array[wp.vec3],
    limit_multipliers: wp.array[wp.vec2],
):
    """Update structural and active-limit AL multipliers after a nonlinear iteration."""
    joint = wp.tid()
    slot_start = joint * _JOINT_PAIR_CAPACITY
    qd_start = joint_qd_start[joint]
    qd_end = joint_qd_count
    if joint + 1 < joint_qd_start.shape[0]:
        qd_end = joint_qd_start[joint + 1]

    primitive = primitives[joint]
    if not joint_enabled[joint] or primitive.world_fixed or rho_scale <= 0.0:
        for index in range(_JOINT_PAIR_CAPACITY):
            pair_multipliers[slot_start + index] = wp.vec3(0.0)
        for dof in range(qd_start, qd_end):
            limit_multipliers[dof] = wp.vec2(0.0)
        return

    for index in range(primitive.pair_count):
        support = rho_scale * primitive.stiffness_coefficients[index] * inv_dt_sq
        if support > 0.0:
            pair_multipliers[slot_start + index] = (
                pair_multipliers[slot_start + index] + support * pair_residuals[slot_start + index]
            )
        else:
            pair_multipliers[slot_start + index] = wp.vec3(0.0)
    for dof in range(qd_start, qd_end):
        limit_multipliers[dof] = project_limit_reactions(limit_multipliers[dof], limit_rhos[dof], limit_errors[dof])


@wp.kernel
def affine_joint_off_diag_multiply_kernel(
    x: wp.array[wp.vec3],
    tangents: wp.array[AffineJointTangent],
    pair_anchors_a: wp.array[wp.vec3],
    pair_anchors_b: wp.array[wp.vec3],
    pair_hessians: wp.array[wp.vec4],
    # outputs
    Ax: wp.array[wp.vec3],
):
    """Multiply one joint's cached off-diagonal blocks, writing each body block once."""
    joint = wp.tid()
    tangent = tangents[joint]
    if tangent.pair_count == 0:
        return
    bodies = wp.vec2i(tangent.body_a, tangent.body_b)
    if bodies[0] == bodies[1]:
        bodies[1] = -1
    values = _mat83f()
    products = _mat83f()
    for side in range(2):
        if bodies[side] >= 0:
            for block in range(4):
                values[4 * side + block] = x[4 * bodies[side] + block]

    for index in range(tangent.pair_count):
        slot = joint * _JOINT_PAIR_CAPACITY + index
        translation_weight = float(1.0)
        if (tangent.direction_mask & (1 << index)) != 0:
            translation_weight = 0.0
        _, weights = affine_point_pair_jacobian(
            tangent.body_a, tangent.body_b, pair_anchors_a[slot], pair_anchors_b[slot], translation_weight
        )
        packed = pair_hessians[slot]
        stiffness = packed[0]
        rank_one_sign = float(-1.0)
        if stiffness == 0.0:
            rank_one_sign = 1.0
        v = wp.vec3(packed[1], packed[2], packed[3])
        delta = wp.vec3(0.0)
        for side in range(2):
            for block in range(4):
                delta += weights[side, block] * values[4 * side + block]
        for side in range(2):
            if bodies[side] >= 0:
                for block in range(4):
                    row = 4 * side + block
                    w = weights[side, block]
                    # The assembled diagonal already contains w^2 H for this pair.
                    displacement = delta - w * values[row]
                    products[row] += w * (stiffness * displacement + rank_one_sign * v * wp.dot(v, displacement))

    for side in range(2):
        if bodies[side] >= 0:
            for block in range(4):
                wp.atomic_add(Ax, 4 * bodies[side] + block, products[4 * side + block])


def init_joint_primitives(affine: "AffineBody") -> None:
    """Allocate structural joint data and fixed-capacity scratch space for nonlinear iterations."""
    model = affine.model
    affine._body_fixed = wp.zeros(model.body_count, dtype=bool, device=model.device)
    affine._fixed_pose = wp.empty(model.body_count, dtype=wp.transform, device=model.device)
    affine._joint_primitives = wp.empty(model.joint_count, dtype=AffineJointPrimitives, device=model.device)
    affine._joint_tangents = wp.empty(model.joint_count, dtype=AffineJointTangent, device=model.device)
    pair_capacity = _JOINT_PAIR_CAPACITY * model.joint_count
    # Separate slot arrays keep the joint header small and let PCG load only active pairs.
    # Anchors are COM-local [m], or body-local direction markers when the mask is set.
    # Body -1 uses world coordinates. Hessians store (k, v), representing k I - v v^T
    # when k > 0, or v v^T when k == 0 (plane); units are N/m and sqrt(N/m).
    affine._joint_pair_anchors_a = wp.empty(pair_capacity, dtype=wp.vec3, device=model.device)
    affine._joint_pair_anchors_b = wp.empty(pair_capacity, dtype=wp.vec3, device=model.device)
    affine._joint_pair_hessians = wp.zeros(pair_capacity, dtype=wp.vec4, device=model.device)
    affine._joint_pair_multipliers = wp.zeros(pair_capacity, dtype=wp.vec3, device=model.device)
    affine._joint_pair_residuals = wp.zeros(pair_capacity, dtype=wp.vec3, device=model.device)
    affine._joint_limit_multipliers = wp.zeros(model.joint_dof_count, dtype=wp.vec2, device=model.device)
    affine._joint_limit_errors = wp.zeros(model.joint_dof_count, dtype=wp.vec2, device=model.device)
    affine._joint_limit_rhos = wp.zeros(model.joint_dof_count, dtype=wp.vec2, device=model.device)
    update_joint_primitives(affine)


def update_joint_primitives(affine: "AffineBody") -> None:
    """Cache geometry and effective masses for this step after propagating world welds on the device."""
    model = affine.model
    if affine._has_non_free_joints:
        affine._body_fixed.zero_()
        wp.launch(
            propagate_world_fixed_bodies_kernel,
            dim=model.world_count + 1,
            inputs=[
                model.joint_world_start,
                model.joint_type,
                model.joint_dof_dim,
                model.joint_enabled,
                model.joint_parent,
                model.joint_child,
                model.joint_X_p,
                model.joint_X_c,
                model.body_flags,
            ],
            outputs=[affine._body_fixed, affine._fixed_pose],
            device=model.device,
        )
        wp.launch(
            update_joint_primitives_kernel,
            dim=model.joint_count,
            inputs=[
                affine._body_fixed,
                model.joint_type,
                model.joint_dof_dim,
                model.joint_parent,
                model.joint_child,
                model.joint_X_p,
                model.joint_X_c,
                model.joint_qd_start,
                model.joint_axis,
                model.joint_limit_lower,
                model.joint_limit_upper,
                model.body_com,
                model.body_mass,
                model.body_inertia,
                model.body_flags,
            ],
            outputs=[affine._joint_primitives, affine._joint_tangents],
            device=model.device,
        )


class AffineBody:
    """Represent model bodies by a position and three basis vectors in caller-owned buffers.

    Each body occupies four consecutive vectors: its world-space center of
    mass followed by the three columns of its affine matrix. The columns
    encode directions, independent of translation.
    Inertial targets use rigid-body integration for dynamic bodies and
    constant input velocities for kinematic bodies.
    Rigid poses are recovered by mass-weighted least squares, using an isotropic
    metric for bodies with zero inertia. Angular velocities invert the rigid
    integrator's normalized Euler quaternion update.
    """

    def __init__(self, model: Model) -> None:
        self._has_non_free_joints = False
        if model.joint_count:
            # Validate topology once, before indexing the three-axis bases in Warp.
            kinds = model.joint_type.numpy()
            # FREE joints add no constraint rows or fixed poses.
            self._has_non_free_joints = bool((kinds != JointType.FREE).any())
            if (kinds == JointType.ROD).any():
                raise ValueError("Style3D affine body dynamics do not support ROD joints.")
            d6 = kinds == JointType.D6
            if d6.any() and (model.joint_dof_dim.numpy()[d6] > 3).any():
                raise ValueError("Style3D D6 joints support at most three linear and three angular axes.")
        self.model = model
        self.device = model.device
        # Clearing only the pose invalidates both entries because a valid rotation cannot be all zeros.
        self._last_body_q = wp.zeros(model.body_count, dtype=wp.transform, device=model.device)
        self._last_body_qd = wp.zeros(model.body_count, dtype=wp.spatial_vector, device=model.device)
        init_joint_primitives(self)
        # Zero until orthogonality is evaluated; refreshed once per nonlinear iteration.
        self._orthogonality_scaled_rotation = wp.zeros(model.body_count, dtype=wp.mat33, device=model.device)
        self._orthogonality_multipliers = wp.zeros(model.body_count, dtype=wp.mat33, device=model.device)

    def begin_augmented_lagrangian(self) -> None:
        """Clear AL multipliers for a new timestep."""
        self._orthogonality_multipliers.zero_()
        if self._has_non_free_joints:
            self._joint_pair_multipliers.zero_()
            self._joint_limit_multipliers.zero_()

    def eval_orthogonality(
        self,
        x: wp.array[wp.vec3],
        rhs: wp.array[wp.vec3],
        hessian_diag: wp.array[wp.mat33],
        rigidity_ratio: float,
        dt: float,
        rho_scale: float = 0.0,
    ) -> None:
        """Accumulate SO(3) forces and overwrite the constraint-only diagonal blocks.

        Pass affine views of length 4 * body_count for x, rhs, and hessian_diag.
        Call once per nonlinear iteration before off_diag_multiply, with a
        positive dt and nonnegative rigidity_ratio. The cached tangent remains
        fixed throughout the linear solve. A ratio of zero clears the user
        penalty; a positive rho_scale adds the effective-mass AL curvature.
        """
        wp.launch(
            eval_affine_orthogonality_kernel,
            dim=self.model.body_count,
            inputs=[
                x,
                self.model.body_mass,
                self.model.body_inertia,
                self.model.body_flags,
                rigidity_ratio,
                dt,
                rho_scale,
                self._orthogonality_multipliers,
            ],
            outputs=[rhs, hessian_diag, self._orthogonality_scaled_rotation],
            device=self.model.device,
        )

    def update_orthogonality_multipliers(self, x: wp.array[wp.vec3], dt: float, rho_scale: float = 0.0) -> None:
        """Update SO(3) multipliers from the current affine configuration."""
        wp.launch(
            update_affine_orthogonality_multipliers_kernel,
            dim=self.model.body_count,
            inputs=[
                x,
                self.model.body_mass,
                self.model.body_inertia,
                self.model.body_flags,
                dt,
                rho_scale,
            ],
            outputs=[self._orthogonality_multipliers],
            device=self.model.device,
        )

    def eval_joints(
        self,
        x: wp.array[wp.vec3],
        x_inertia: wp.array[wp.vec3],
        rhs: wp.array[wp.vec3],
        hessian_diag: wp.array[wp.mat33],
        stiffness_ratio: float,
        dt: float,
        *,
        x_prev: wp.array[wp.vec3] | None = None,
        control: Control | None = None,
        body_qd: wp.array[wp.spatial_vector] | None = None,
        rho_scale: float = 0.0,
        assemble: bool = True,
    ) -> None:
        """Assemble one joint per thread and freeze its tangent for the next PCG solve.

        ``body_qd`` supplies the input body twists for armature prediction.
        It defaults to the model's body velocities for direct use.
        Set ``assemble=False`` to refresh constraint residual caches without
        adding forces or diagonal blocks to the current linear system.
        """
        if not self._has_non_free_joints:
            return

        wp.launch(
            eval_affine_joints_kernel,
            dim=self.model.joint_count,
            inputs=[
                x,
                x_inertia,
                x if x_prev is None else x_prev,
                self.model.body_qd if body_qd is None else body_qd,
                self.model.body_flags,
                self.model.body_com,
                self.model.body_mass,
                self.model.body_inertia,
                self.model.joint_type,
                self.model.joint_dof_dim,
                self.model.joint_qd_start,
                self.model.joint_target_q_start,
                self.model.joint_axis,
                self.model.joint_armature,
                self.model.joint_X_p,
                self.model.joint_X_c,
                self.model.joint_limit_lower,
                self.model.joint_limit_upper,
                self.model.joint_target_mode,
                self.model.joint_target_ke,
                self.model.joint_target_kd,
                self.model.joint_effort_limit,
                self.model.joint_target_q
                if control is None or control.joint_target_q is None
                else control.joint_target_q,
                self.model.joint_target_qd
                if control is None or control.joint_target_qd is None
                else control.joint_target_qd,
                self.model.joint_f if control is None or control.joint_f is None else control.joint_f,
                self.model.joint_enabled,
                self._body_fixed,
                self._joint_primitives,
                self._joint_pair_multipliers,
                self._joint_limit_multipliers,
                max(0.0, stiffness_ratio),
                rho_scale,
                1.0 / (dt * dt),
                self.model.joint_dof_count,
                assemble,
            ],
            outputs=[
                self._joint_tangents,
                self._joint_pair_anchors_a,
                self._joint_pair_anchors_b,
                self._joint_pair_hessians,
                self._joint_pair_residuals,
                self._joint_limit_errors,
                self._joint_limit_rhos,
                rhs,
                hessian_diag,
            ],
            device=self.model.device,
        )

    def update_joint_multipliers(self, dt: float, rho_scale: float = 0.0) -> None:
        """Update joint structural and active-limit AL multipliers."""
        if not self._has_non_free_joints:
            return
        wp.launch(
            update_affine_joint_multipliers_kernel,
            dim=self.model.joint_count,
            inputs=[
                self.model.joint_qd_start,
                self.model.joint_dof_count,
                self.model.joint_enabled,
                self._joint_primitives,
                self._joint_pair_residuals,
                self._joint_limit_errors,
                self._joint_limit_rhos,
                rho_scale,
                1.0 / (dt * dt),
            ],
            outputs=[self._joint_pair_multipliers, self._joint_limit_multipliers],
            device=self.model.device,
        )

    def off_diag_multiply(self, x: wp.array[wp.vec3], mass_off_diag: wp.array[wp.vec3], Ax: wp.array[wp.vec3]) -> None:
        """Write the affine off-diagonal contribution to A x."""
        wp.launch(
            affine_off_diag_multiply_kernel,
            dim=self.model.body_count,
            inputs=[x, mass_off_diag, self._orthogonality_scaled_rotation],
            outputs=[Ax],
            device=self.model.device,
        )
        if not self._has_non_free_joints:
            return
        wp.launch(
            affine_joint_off_diag_multiply_kernel,
            dim=self.model.joint_count,
            inputs=[
                x,
                self._joint_tangents,
                self._joint_pair_anchors_a,
                self._joint_pair_anchors_b,
                self._joint_pair_hessians,
            ],
            outputs=[Ax],
            device=self.model.device,
        )

    def to_internal_state(self, state: State, x: wp.array[wp.vec3], x_inertia: wp.array[wp.vec3], dt: float) -> None:
        """Refresh inertial targets and retain the last solve's coordinates for unchanged bodies.

        The caller keeps the same affine slice of ``x`` between steps.
        """
        wp.launch(
            body_to_affine_kernel,
            dim=self.model.body_count,
            inputs=[
                state.body_q,
                state.body_qd,
                state.body_f,
                self._body_fixed,
                self._fixed_pose,
                self.model.body_com,
                self.model.body_inertia,
                self.model.body_inv_mass,
                self.model.body_inv_inertia,
                self.model.body_flags,
                self.model.body_gravity_scale,
                self.model.body_world,
                self.model.gravity,
                dt,
                self._last_body_q,
                self._last_body_qd,
            ],
            outputs=[x, x_inertia],
            device=self.model.device,
        )

    def from_internal_state(
        self,
        state_in: State,
        state_out: State,
        x: wp.array[wp.vec3],
        v: wp.array[wp.vec3],
        dt: float,
    ) -> None:
        """Fit solved rigid states and copy prescribed kinematic states unchanged."""
        wp.launch(
            affine_to_body_kernel,
            dim=self.model.body_count,
            inputs=[
                x,
                v,
                state_in.body_q,
                state_in.body_qd,
                self.model.body_com,
                self.model.body_inertia,
                dt,
                self.model.body_mass,
                self.model.body_flags,
                self._body_fixed,
                self._fixed_pose,
            ],
            outputs=[state_out.body_q, state_out.body_qd, self._last_body_q, self._last_body_qd],
            device=self.model.device,
        )
