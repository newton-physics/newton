# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""
Rigid body VBD solver kernels and utilities.

This module assembles rigid-body and joint forces for VBD. The optional rod relaxation
kernels in ``rod_relaxation_kernels`` prepare each step's material response and commit history.

Rigid joint and body-body contact rows use compliant ALM, which pairs finite
material stiffness with an augmented-Lagrangian metric. Body-particle contacts
are penalty contacts at their averaged material stiffness.

Organization, in file order:
- Constants: Solver parameters and thresholds
- Compliant ALM coefficient algebra: Row coefficients and automatic rho policies
- Helper classes and device functions: Rigid body dynamics, constraint rows
- Data structures: RigidForceElementAdjacencyInfo and related structs
- Utility kernels: Adjacency building
- Pre-iteration kernels: Forward integration, contact history restore, rho seeding,
  Dahl parameter computation
- Iteration kernels: Contact accumulation, rigid body solve, dual updates
- Post-iteration kernels: Velocity updates, Dahl state updates
"""

import functools
from typing import Any

import warp as wp

from newton._src.core.types import MAXVAL
from newton._src.geometry.kernels import triangle_closest_point
from newton._src.geometry.sdf_planar_recovery import MeshRecoveryData, active_recovery_contact, recovery_step_depth
from newton._src.geometry.soft_contacts_mesh import _soft_contact_force_enabled, _SoftContactFilterData
from newton._src.math import orthonormal_basis, quat_velocity
from newton._src.sim import JointType, ShapeFrictionMode
from newton._src.sim.articulation import eval_angular_coordinates
from newton._src.sim.contacts import contact_surface_point, contact_surface_separation
from newton._src.sim.enums import FRICTION_ROLLING_BIT, FRICTION_SLIDING_BIT, FRICTION_TORSIONAL_BIT
from newton._src.solvers.rod_kernels import (
    assemble_geometric_rod_kappa_z,
    compute_geometric_rod_kappa_cached_z,
    measure_rod_bend_twist_z,
    quat_rotate_local_z,
    rod_bend_twist_delta,
    rod_bend_twist_jacobian_z_from_measure,
)
from newton._src.solvers.solver import contact_friction_mode, integrate_rigid_body
from newton._src.solvers.vbd.interval_arithmetic import (
    rigid_point_plane_signed_distance_derivative_interval,
    rigid_point_plane_signed_distance_interval,
)

from ..tendon_kernels import TendonElasticity
from .rod_relaxation_kernels import _rod_visco_twist_shift
from .tendon_kernels import TendonForceElementAdjacencyInfo, evaluate_tendon_force_hessians

wp.set_module_options({"enable_backward": False})

# ---------------------------------
# Constants
# ---------------------------------

_SMALL_ANGLE_EPS = wp.constant(1.0e-7)
"""Small-angle threshold [rad] for guards and series expansions"""

_HINGE_ANCHOR_BOUND_TOLERANCE = wp.constant(0.1)
"""Largest distance [rad] past a limit bound at which a re-anchored hinge still counts as resting on that bound"""

_DRIVE_LIMIT_MODE_NONE = wp.constant(0)
_DRIVE_LIMIT_MODE_LIMIT_LOWER = wp.constant(1)
_DRIVE_LIMIT_MODE_LIMIT_UPPER = wp.constant(2)
_DRIVE_LIMIT_MODE_DRIVE = wp.constant(3)

_SMALL_LENGTH_EPS = wp.constant(1.0e-9)
"""Small length tolerance (e.g., segment length checks)"""

_METRIC_RELATIVE_EIGENGAP_TOLERANCE = wp.constant(8.0 * 1.1920929e-7)
"""Trace-relative eigenvalue-gap cutoff for approximating a contact tangent metric as isotropic."""

_SQRT3_UPPER = wp.constant(1.7320509)
"""Float32 upper bound on sqrt(3), used for the quick friction-limit check."""

_FLOAT32_MIN_NORMAL = wp.constant(1.1754944e-38)
"""Smallest positive normal float32 value."""

_USE_SMALL_ANGLE_APPROX = wp.constant(True)
"""If True use first-order small-angle rotation approximation; if False use closed-form rotation update.

Keep enabled when using fast math: the closed form needs accurate small-angle sin/cos.
"""

_DAHL_KAPPADOT_DEADBAND = wp.constant(1.0e-6)
"""Deadband threshold for hysteresis direction selection"""

_NUM_CONTACT_THREADS_PER_BODY = wp.constant(4)
"""Threads per body for contact accumulation using strided iteration"""

_COMPLIANT_ALM_BILATERAL_MIN_MATERIAL_FRACTION = 0.9
"""Smallest local ``k_eff/K`` a bilateral row may realize within one sweep."""

_COMPLIANT_ALM_BILATERAL_MIN_RHO_OVER_K = wp.constant(
    _COMPLIANT_ALM_BILATERAL_MIN_MATERIAL_FRACTION / (1.0 - _COMPLIANT_ALM_BILATERAL_MIN_MATERIAL_FRACTION)
)
"""Floor on ``rho/K`` realizing that fraction, inverted from ``k_eff = K*rho/(K+rho)``.

Applied to bilateral structural and drive rows. Joint-limit forces also target
this floor, subject to a cap from their inertial support and structural
stiffness; their multipliers still step at the inertial support.
"""

# ---------------------------------
# Compliant ALM coefficient algebra
# ---------------------------------


@wp.func
def _compliant_alm_coefficients(material_k: float, rho: float):
    """Return stable ``(s, k_eff, a)`` coefficients for compliant ALM.

    ``s=K/(K+rho)``, ``a=rho/(K+rho)``, ``k_eff=K*a``, branched to preserve
    whichever of ``s`` and ``a`` is small. A nonpositive input retires the row:
    ``a=1``, not the ``rho -> 0`` limit, lets the ascent clear its dual too.
    """
    if material_k <= 0.0 or rho <= 0.0:
        return 0.0, 0.0, 1.0

    if material_k >= rho:
        r = rho / material_k
        s = 1.0 / (1.0 + r)
        return s, rho * s, r * s

    r = material_k / rho
    a = 1.0 / (1.0 + r)
    return r * a, material_k * a, a


@wp.func
def _alm_relaxed_ascent(lam: Any, R: Any, material_k: float, rho: float) -> Any:
    """Advance one compliant-ALM dual: ``lam <- s*(lam + rho*R)``.

    Both branches evaluate that expression without forming ``rho*R``, which
    can overflow at large rho. The increment form preserves small ``a`` when
    ``rho <= K``; the distributed form preserves small ``s`` otherwise.
    Instantiated for scalar and ``wp.vec3`` duals.
    """
    s, k_eff, a = _compliant_alm_coefficients(material_k, rho)
    if material_k >= rho:
        return lam + (k_eff * R - a * lam)
    return s * lam + k_eff * R


@wp.func
def _alm_relaxed_ascent_and_stiffness(lam: float, R: float, material_k: float, rho: float):
    """Return ``(lam_new, k_eff)``: :func:`_alm_relaxed_ascent` and the row's primal stiffness.

    Both come from one coefficient set.
    """
    s, k_eff, a = _compliant_alm_coefficients(material_k, rho)
    if material_k >= rho:
        return lam + (k_eff * R - a * lam), k_eff
    return s * lam + k_eff * R, k_eff


@wp.func
def _material_force_terms(rho: float, material_k: float, dual: Any):
    """Return ``(k_eff, s * dual)``, the ``(k, lam_eff)`` pair of a row force ``k*C + lam_eff``.

    ``s`` and ``k_eff`` come from :func:`_compliant_alm_coefficients`. Coulomb
    tangents bypass this: their dual is not scaled by ``s``.
    """
    s, k_eff, _a = _compliant_alm_coefficients(material_k, rho)
    return k_eff, dual * s


# ---------------------------------
# Automatic rho policies
# ---------------------------------
#
# Each policy maps inverse-Delassus row support (scaled by 1/dt^2), plus any
# row-specific material or structural inputs, to an ALM rho. Joint and contact
# supports are computed by step_joint_C0_lambda_rho and
# step_body_body_contact_C0_lambda; attachment supports by
# step_particle_body_attachment_lambda_rho. Separate wrappers keep each row class's
# policy explicit even when formulas currently coincide.


@wp.func
def _bilateral_auto_rho(row_support: float, material_k: float):
    """Return ``max(H, 9K)``, ensuring ``k_eff >= 0.9K`` in each local solve."""
    if material_k <= 0.0:
        return 0.0
    return wp.max(row_support, _COMPLIANT_ALM_BILATERAL_MIN_RHO_OVER_K * material_k)


@wp.func
def _structural_joint_auto_rho(joint_support: float, material_k: float):
    """Bilateral auto-rho for a structural joint row."""
    return _bilateral_auto_rho(joint_support, material_k)


@wp.func
def _drive_auto_rho(axis_support: float, material_k: float):
    """Bilateral auto-rho for one drive axis."""
    return _bilateral_auto_rho(axis_support, material_k)


@wp.func
def _limit_auto_rho(axis_support: float, material_k: float, structural_ke: float):
    """Return the limit force metric: responsive for soft limits, conditioned for stiff ones.

    With raw support as rho, a light link's effective limit stiffness stays far
    below its material stiffness, leaving the multiplier to build the reaction
    over several steps. Cap the material floor by support plus structural stiffness: an arbitrarily
    stiff limit should not overwhelm the body solve and lose its active gap to
    float32 rounding. The cap uses the solver's configured linear/angular
    structural stiffness, including fully free D6 classes whose structural
    slots are inactive.
    """
    if axis_support <= 0.0 or material_k <= 0.0:
        return 0.0
    return wp.min(_bilateral_auto_rho(axis_support, material_k), axis_support + structural_ke)


@wp.func
def _attachment_auto_rho(row_support: float, material_k: float):
    """Return support as particle-body attachment rho, or zero if the row is off."""
    if row_support <= 0.0 or material_k <= 0.0:
        return 0.0
    return row_support


@wp.func
def _contact_auto_normal_rho(
    normal_support: float,
    material_k: float,
):
    """Return support as contact-normal rho, or zero if the row is off."""
    if normal_support <= 0.0 or material_k <= 0.0:
        return 0.0
    return normal_support


@wp.func
def _contact_auto_tangent_rho(
    tangent_support: wp.mat22,
    structural_support: float,
):
    """Apply the structural floor to both cached tangent eigenvalues."""
    return wp.mat22(
        wp.max(tangent_support[0, 0], structural_support),
        wp.max(tangent_support[0, 1], structural_support),
        tangent_support[1, 0],
        tangent_support[1, 1],
    )


# ---------------------------------
# Helper classes and device functions
# ---------------------------------


@wp.struct
class RigidContactHistory:
    lambda_: wp.array[wp.vec3]
    lambda_normal: wp.array[float]
    lambda_angular: wp.array[wp.vec3]
    normal: wp.array[wp.vec3]


CONTACT_HISTORY_NO_BUFFER = wp.constant(wp.int32(0))
"""Contact history buffer id of a history that holds no contact set."""


@wp.func
def _contact_history_slot(
    i: int,
    match_index: wp.array[wp.int32],
    match_generation: wp.array[wp.int32],
    contact_generation: wp.array[wp.int32],
    contact_buffer_id: int,
    history_frame: wp.array[wp.int32],
):
    """Return the history row of contact ``i``, or -1 when it has none.

    ``history_frame`` holds ``[buffer id, contact generation]`` of the contact set
    the history was snapshotted from. The same contact set (same buffer, unchanged
    generation) restores each row from itself. Otherwise ``match_index`` applies only
    when the buffer's last collision pass matched against that snapshotted set, as
    :attr:`~newton.Contacts.rigid_contact_match_generation` reports; the indices of
    any other pass refer to contacts this history never stored.
    """
    # Buffer ids are positive, so an empty history (CONTACT_HISTORY_NO_BUFFER) never matches.
    if history_frame[0] != contact_buffer_id:
        return -1
    saved_generation = history_frame[1]
    if contact_generation[0] == saved_generation:
        return i
    if match_generation[0] == saved_generation:
        return match_index[i]
    return -1


@wp.func
def _world_selected(world: int, mask: wp.array[wp.bool]):
    """Query an internal world mask whose final entry selects global entities."""
    mask_index = world
    if world < 0:
        mask_index = mask.shape[0] - 1
    return mask[mask_index]


@wp.func
def _reset_world_selected(
    world: int,
    world_mask: wp.array[wp.bool],
    reset_all: bool,
    world_count: int,
):
    """Query a public reset mask whose final entry selects global entities."""
    if reset_all:
        return True
    if world < 0:
        world = world_count
    return world_mask[world]


@wp.func
def _shape_world_selected(
    shape: int,
    shape_world: wp.array[wp.int32],
    shape_body: wp.array[wp.int32],
    body_world: wp.array[wp.int32],
    mask: wp.array[wp.bool],
):
    """Return whether a shape's world (its own, or its attached body's) is selected by ``mask``."""
    if _world_selected(shape_world[shape], mask):
        return True
    body = shape_body[shape]
    return body >= 0 and _world_selected(body_world[body], mask)


@wp.func
def _contact_world_selected(
    shape0: int,
    shape1: int,
    shape_world: wp.array[wp.int32],
    shape_body: wp.array[wp.int32],
    body_world: wp.array[wp.int32],
    mask: wp.array[wp.bool],
):
    """Return whether either contact endpoint's world is selected by ``mask``."""
    if _shape_world_selected(shape0, shape_world, shape_body, body_world, mask):
        return True
    return _shape_world_selected(shape1, shape_world, shape_body, body_world, mask)


@wp.func
def ldlt6_solve(h_ll: wp.mat33, h_aa: wp.mat33, h_al: wp.mat33, rhs_lin: wp.vec3, rhs_ang: wp.vec3):
    """Solve the 6x6 SPD block system via direct LDL^T factorization.

    Returns (x_lin, x_ang).
    """
    A11 = h_ll[0, 0]
    A21 = h_ll[1, 0]
    A22 = h_ll[1, 1]
    A31 = h_ll[2, 0]
    A32 = h_ll[2, 1]
    A33 = h_ll[2, 2]
    A41 = h_al[0, 0]
    A42 = h_al[0, 1]
    A43 = h_al[0, 2]
    A44 = h_aa[0, 0]
    A51 = h_al[1, 0]
    A52 = h_al[1, 1]
    A53 = h_al[1, 2]
    A54 = h_aa[1, 0]
    A55 = h_aa[1, 1]
    A61 = h_al[2, 0]
    A62 = h_al[2, 1]
    A63 = h_al[2, 2]
    A64 = h_aa[2, 0]
    A65 = h_aa[2, 1]
    A66 = h_aa[2, 2]

    # LDL^T decomposition
    L21 = A21 / A11
    L31 = A31 / A11
    L41 = A41 / A11
    L51 = A51 / A11
    L61 = A61 / A11

    D2 = A22 - L21 * L21 * A11

    L32 = (A32 - L21 * L31 * A11) / D2
    L42 = (A42 - L21 * L41 * A11) / D2
    L52 = (A52 - L21 * L51 * A11) / D2
    L62 = (A62 - L21 * L61 * A11) / D2

    D3 = A33 - (L31 * L31 * A11 + L32 * L32 * D2)

    L43 = (A43 - L31 * L41 * A11 - L32 * L42 * D2) / D3
    L53 = (A53 - L31 * L51 * A11 - L32 * L52 * D2) / D3
    L63 = (A63 - L31 * L61 * A11 - L32 * L62 * D2) / D3

    D4 = A44 - (L41 * L41 * A11 + L42 * L42 * D2 + L43 * L43 * D3)

    L54 = (A54 - L41 * L51 * A11 - L42 * L52 * D2 - L43 * L53 * D3) / D4
    L64 = (A64 - L41 * L61 * A11 - L42 * L62 * D2 - L43 * L63 * D3) / D4

    D5 = A55 - (L51 * L51 * A11 + L52 * L52 * D2 + L53 * L53 * D3 + L54 * L54 * D4)

    L65 = (A65 - L51 * L61 * A11 - L52 * L62 * D2 - L53 * L63 * D3 - L54 * L64 * D4) / D5

    D6 = A66 - (L61 * L61 * A11 + L62 * L62 * D2 + L63 * L63 * D3 + L64 * L64 * D4 + L65 * L65 * D5)

    # Forward substitution: L y = b
    y1 = rhs_lin[0]
    y2 = rhs_lin[1] - L21 * y1
    y3 = rhs_lin[2] - L31 * y1 - L32 * y2
    y4 = rhs_ang[0] - L41 * y1 - L42 * y2 - L43 * y3
    y5 = rhs_ang[1] - L51 * y1 - L52 * y2 - L53 * y3 - L54 * y4
    y6 = rhs_ang[2] - L61 * y1 - L62 * y2 - L63 * y3 - L64 * y4 - L65 * y5

    # Diagonal solve: D z = y
    z1 = y1 / A11
    z2 = y2 / D2
    z3 = y3 / D3
    z4 = y4 / D4
    z5 = y5 / D5
    z6 = y6 / D6

    # Back-substitution: L^T x = z
    x6 = z6
    x5 = z5 - L65 * x6
    x4 = z4 - L54 * x5 - L64 * x6
    x3 = z3 - L43 * x4 - L53 * x5 - L63 * x6
    x2 = z2 - L32 * x3 - L42 * x4 - L52 * x5 - L62 * x6
    x1 = z1 - L21 * x2 - L31 * x3 - L41 * x4 - L51 * x5 - L61 * x6

    return wp.vec3(x1, x2, x3), wp.vec3(x4, x5, x6)


@wp.func
def _angular_compliance_from_hessian(h_ll: wp.mat33, h_aa: wp.mat33, h_al: wp.mat33) -> wp.mat33:
    """Return ``[H^-1]_aa`` for ``H=[[h_ll, h_al.T], [h_al, h_aa]]``.

    A single LDL^T factorization recovers the angular compliance while
    retaining linear-angular coupling, avoiding three full spatial solves.
    This uses the same 6x6 LDL^T factorization as ``ldlt6_solve()``.
    """
    A11 = h_ll[0, 0]
    A21 = h_ll[1, 0]
    A22 = h_ll[1, 1]
    A31 = h_ll[2, 0]
    A32 = h_ll[2, 1]
    A33 = h_ll[2, 2]
    A41 = h_al[0, 0]
    A42 = h_al[0, 1]
    A43 = h_al[0, 2]
    A44 = h_aa[0, 0]
    A51 = h_al[1, 0]
    A52 = h_al[1, 1]
    A53 = h_al[1, 2]
    A54 = h_aa[1, 0]
    A55 = h_aa[1, 1]
    A61 = h_al[2, 0]
    A62 = h_al[2, 1]
    A63 = h_al[2, 2]
    A64 = h_aa[2, 0]
    A65 = h_aa[2, 1]
    A66 = h_aa[2, 2]

    L21 = A21 / A11
    L31 = A31 / A11
    L41 = A41 / A11
    L51 = A51 / A11
    L61 = A61 / A11

    D2 = A22 - L21 * L21 * A11

    L32 = (A32 - L21 * L31 * A11) / D2
    L42 = (A42 - L21 * L41 * A11) / D2
    L52 = (A52 - L21 * L51 * A11) / D2
    L62 = (A62 - L21 * L61 * A11) / D2

    D3 = A33 - (L31 * L31 * A11 + L32 * L32 * D2)

    L43 = (A43 - L31 * L41 * A11 - L32 * L42 * D2) / D3
    L53 = (A53 - L31 * L51 * A11 - L32 * L52 * D2) / D3
    L63 = (A63 - L31 * L61 * A11 - L32 * L62 * D2) / D3

    D4 = A44 - (L41 * L41 * A11 + L42 * L42 * D2 + L43 * L43 * D3)

    L54 = (A54 - L41 * L51 * A11 - L42 * L52 * D2 - L43 * L53 * D3) / D4
    L64 = (A64 - L41 * L61 * A11 - L42 * L62 * D2 - L43 * L63 * D3) / D4

    D5 = A55 - (L51 * L51 * A11 + L52 * L52 * D2 + L53 * L53 * D3 + L54 * L54 * D4)

    L65 = (A65 - L51 * L61 * A11 - L52 * L62 * D2 - L53 * L63 * D3 - L54 * L64 * D4) / D5

    D6 = A66 - (L61 * L61 * A11 + L62 * L62 * D2 + L63 * L63 * D3 + L64 * L64 * D4 + L65 * L65 * D5)

    # Recover only the inverse's angular block.
    inv_D4 = 1.0 / D4
    inv_D5 = 1.0 / D5
    inv_D6 = 1.0 / D6
    L_inv_20 = L54 * L65 - L64
    C00 = inv_D4 + L54 * L54 * inv_D5 + L_inv_20 * L_inv_20 * inv_D6
    C01 = -L54 * inv_D5 - L_inv_20 * L65 * inv_D6
    C02 = L_inv_20 * inv_D6
    C11 = inv_D5 + L65 * L65 * inv_D6
    C12 = -L65 * inv_D6
    C22 = inv_D6
    return wp.mat33(C00, C01, C02, C01, C11, C12, C02, C12, C22)


@wp.func
def compute_kappa(q_wp: wp.quat, q_wc: wp.quat, q_wp_rest: wp.quat, q_wc_rest: wp.quat) -> wp.vec3:
    """Compute rest-relative angular rotation vector kappa in the parent frame.

    Kappa is the rotation vector (theta*axis) from the rest-aligned relative rotation.

    Args:
        q_wp: Parent orientation (world).
        q_wc: Child orientation (world).
        q_wp_rest: Parent rest orientation (world).
        q_wc_rest: Child rest orientation (world).

    Returns:
        wp.vec3: Rotation vector kappa in parent frame.
    """
    # Build R_align = R_rel * R_rel_rest^T using quaternions
    q_rel = wp.quat_inverse(q_wp) * q_wc
    q_rel_rest = wp.quat_inverse(q_wp_rest) * q_wc_rest
    q_align = q_rel * wp.quat_inverse(q_rel_rest)

    # Enforce shortest path (w > 0) to avoid double-cover ambiguity
    if q_align[3] < 0.0:
        q_align = wp.quat(-q_align[0], -q_align[1], -q_align[2], -q_align[3])

    # Log map to rotation vector
    axis, angle = wp.quat_to_axis_angle(q_align)
    return axis * angle


@wp.func
def _diag_mul_mat33(d: wp.vec3, m: wp.mat33) -> wp.mat33:
    """Return diag(d) * m without building a dense diagonal matrix."""
    return wp.matrix_from_rows(
        d[0] * wp.vec3(m[0, 0], m[0, 1], m[0, 2]),
        d[1] * wp.vec3(m[1, 0], m[1, 1], m[1, 2]),
        d[2] * wp.vec3(m[2, 0], m[2, 1], m[2, 2]),
    )


@wp.func
def compute_right_jacobian_inverse(kappa: wp.vec3) -> wp.mat33:
    """Inverse right Jacobian Jr^{-1}(kappa) for SO(3) rotation vectors.

    Args:
        kappa: Rotation vector theta*axis (any frame).

    Returns:
        wp.mat33: Jr^{-1}(kappa) in the same frame as kappa.
    """
    theta = wp.length(kappa)
    kappa_skew = wp.skew(kappa)

    if (theta < _SMALL_ANGLE_EPS) or (_USE_SMALL_ANGLE_APPROX):
        return wp.identity(3, float) + 0.5 * kappa_skew + (1.0 / 12.0) * (kappa_skew * kappa_skew)

    sin_theta = wp.sin(theta)
    cos_theta = wp.cos(theta)
    b = (1.0 / (theta * theta)) - (1.0 + cos_theta) / (2.0 * theta * sin_theta)
    return wp.identity(3, float) + 0.5 * kappa_skew + b * (kappa_skew * kappa_skew)


@wp.func
def compute_kappa_dot(
    J_world: wp.mat33,
    omega_p_world: wp.vec3,
    omega_c_world: wp.vec3,
) -> wp.vec3:
    """Time derivative of the rotation-vector residual d(kappa)/dt in parent frame.

    Exploits J_world^T = Jr_inv * R_align^T * R_wp^T, so
    kappa_dot = J_world^T * (omega_c - omega_p).

    Args:
        J_world: World-frame force Jacobian from compute_kappa_and_jacobian.
        omega_p_world: Parent angular velocity (world) [rad/s].
        omega_c_world: Child angular velocity (world) [rad/s].

    Returns:
        wp.vec3: Rotation-vector rate kappa_dot in parent frame [rad/s].
    """
    return wp.transpose(J_world) * (omega_c_world - omega_p_world)


@wp.func
def compute_kappa_and_jacobian(
    q_wp: wp.quat,
    q_wc: wp.quat,
    q_wp_rest: wp.quat,
    q_wc_rest: wp.quat,
):
    """Compute rotation-vector residual and world-frame Jacobian from quaternion poses.

    Returns:
        (kappa, J_world) -- rotation vector and world-frame force Jacobian.
    """
    q_rel = wp.quat_inverse(q_wp) * q_wc
    q_rel_rest = wp.quat_inverse(q_wp_rest) * q_wc_rest
    q_align = q_rel * wp.quat_inverse(q_rel_rest)
    if q_align[3] < 0.0:
        q_align = wp.quat(-q_align[0], -q_align[1], -q_align[2], -q_align[3])
    axis, angle = wp.quat_to_axis_angle(q_align)
    kappa = axis * angle

    Jr_inv = compute_right_jacobian_inverse(kappa)
    R_wp = wp.quat_to_matrix(q_wp)
    R_align = wp.quat_to_matrix(q_align)
    J_world = R_wp * (R_align * wp.transpose(Jr_inv))
    return kappa, J_world


@wp.func
def compute_joint_kappa_and_jacobian(
    joint_axis: wp.array[wp.vec3],
    ang_start: int,
    ang_count: int,
    q_wp: wp.quat,
    q_wc: wp.quat,
    q_wp_rest: wp.quat,
    q_wc_rest: wp.quat,
):
    """:func:`compute_kappa_and_jacobian` with D6 coordinates for joints with 2-3 angular axes.

    Such joints use the absolute coordinates of ``eval_fk`` expressed in their joint-axis basis, so
    ``dot(kappa, a_k)`` is coordinate ``k`` and ``J_world * a_k`` its world-frame covector.
    """
    if ang_count < 2:
        return compute_kappa_and_jacobian(q_wp, q_wc, q_wp_rest, q_wc_rest)
    coords, covectors = eval_angular_coordinates(joint_axis, ang_start, ang_count, q_wp, q_wc)
    a0 = wp.normalize(joint_axis[ang_start])
    a1 = wp.normalize(joint_axis[ang_start + 1])
    a2 = wp.cross(a0, a1)
    if ang_count == 3:
        a2 = wp.normalize(joint_axis[ang_start + 2])
    axes = wp.matrix_from_cols(a0, a1, a2)
    return axes * coords, wp.transpose(covectors) * wp.transpose(axes)


@wp.func
def build_joint_projectors(
    jt: int,
    joint_axis: wp.array[wp.vec3],
    qd_start: int,
    lin_count: int,
    ang_count: int,
    q_wp_rot: wp.quat,
):
    """Build orthogonal-complement projectors P_lin and P_ang.

    P = I - sum(ai * ai^T) over free axes (must be orthonormal).
    P_lin projects the world linear residual: axes rotated by q_wp_rot per call,
      so re-project stored multipliers at each read site.
    P_ang projects the parent-frame angular residual (kappa): axes constant,
      so stored multipliers stay in-basis automatically.
    """
    P_lin = wp.identity(3, float)
    P_ang = wp.identity(3, float)

    if jt == JointType.PRISMATIC:
        a_w = wp.normalize(wp.quat_rotate(q_wp_rot, joint_axis[qd_start]))
        P_lin = P_lin - wp.outer(a_w, a_w)
    elif jt == JointType.D6:
        if lin_count > 0:
            a0_w = wp.normalize(wp.quat_rotate(q_wp_rot, joint_axis[qd_start]))
            P_lin = P_lin - wp.outer(a0_w, a0_w)
        if lin_count > 1:
            a1_w = wp.normalize(wp.quat_rotate(q_wp_rot, joint_axis[qd_start + 1]))
            P_lin = P_lin - wp.outer(a1_w, a1_w)
        if lin_count > 2:
            a2_w = wp.normalize(wp.quat_rotate(q_wp_rot, joint_axis[qd_start + 2]))
            P_lin = P_lin - wp.outer(a2_w, a2_w)

    if jt == JointType.REVOLUTE:
        a = wp.normalize(joint_axis[qd_start])
        P_ang = P_ang - wp.outer(a, a)
    elif jt == JointType.D6:
        if ang_count > 0:
            a0 = wp.normalize(joint_axis[qd_start + lin_count])
            P_ang = P_ang - wp.outer(a0, a0)
        if ang_count > 1:
            a1 = wp.normalize(joint_axis[qd_start + lin_count + 1])
            P_ang = P_ang - wp.outer(a1, a1)
        if ang_count > 2:
            a2 = wp.normalize(joint_axis[qd_start + lin_count + 2])
            P_ang = P_ang - wp.outer(a2, a2)

    return P_lin, P_ang


@wp.func
def _average_contact_material(
    ke0: float,
    kd0: float,
    mu0: float,
    ke1: float,
    kd1: float,
    mu1: float,
):
    """Average material properties for a contact pair.

    ke, kd: arithmetic mean.
    mu: geometric mean.
    """
    # A finite pair must not overflow into the hard-contact branch during mixing.
    avg_ke = 0.5 * ke0 + 0.5 * ke1
    avg_kd = 0.5 * kd0 + 0.5 * kd1
    avg_mu = wp.sqrt(mu0 * mu1)
    return avg_ke, avg_kd, avg_mu


@wp.func
def _average_rigid_contact_material(
    ke0: float,
    kd0: float,
    mu0: float,
    mu_torsional0: float,
    mu_rolling0: float,
    ke1: float,
    kd1: float,
    mu1: float,
    mu_torsional1: float,
    mu_rolling1: float,
    friction_mode: int,
):
    """Average material properties for a rigid contact pair.

    ke, kd: arithmetic mean.
    mu, mu_torsional, mu_rolling: geometric mean, zero unless ``friction_mode`` enables the component.
    """
    avg_ke, avg_kd, avg_mu = _average_contact_material(ke0, kd0, mu0, ke1, kd1, mu1)
    avg_mu_torsional = wp.sqrt(mu_torsional0) * wp.sqrt(mu_torsional1)
    avg_mu_rolling = wp.sqrt(mu_rolling0) * wp.sqrt(mu_rolling1)
    if (friction_mode & FRICTION_SLIDING_BIT) == 0:
        avg_mu = 0.0
    if (friction_mode & FRICTION_TORSIONAL_BIT) == 0:
        avg_mu_torsional = 0.0
    if (friction_mode & FRICTION_ROLLING_BIT) == 0:
        avg_mu_rolling = 0.0
    return avg_ke, avg_kd, avg_mu, avg_mu_torsional, avg_mu_rolling


@wp.func
def _project_coulomb_tangent(tangent: wp.vec3, tangent_length: float, cone_limit: float):
    """Project a tangent vector onto the Coulomb friction disk."""
    if cone_limit <= 0.0:
        return wp.vec3(0.0)
    if tangent_length > cone_limit:
        return tangent * (cone_limit / tangent_length)
    return tangent


@wp.func
def _regularized_coulomb_scale(u_norm: float, eps_u: float) -> float:
    """Return a linearly regularized reciprocal-slip factor.

    A positive ``eps_u`` continues ``1/u`` below the threshold with matching
    value and slope; otherwise the exact reciprocal is used for positive slip.
    """
    if u_norm > eps_u and u_norm > 0.0:
        return 1.0 / u_norm
    if eps_u > 0.0:
        return (-u_norm / eps_u + 2.0) / eps_u
    return 0.0


@wp.func
def _contact_start_compression(prev_a: wp.vec3, prev_b: wp.vec3, normal: wp.vec3, contact_margin: float):
    """Return a row's compression at its previous poses in its current contact frame.

    The poses are fixed during a step, so contact setup stores this once per row. The closing
    damper acts on compression gained above it, less the row's normal stabilization bias.
    """
    return wp.max(contact_margin - wp.dot(normal, prev_b - prev_a), 0.0)


@wp.func
def _contact_tangent_reference(reference: wp.vec4):
    return wp.vec3(reference[0], reference[1], reference[2])


@wp.func
def _contact_damping_activation(start_compression: float, normal_bias: float, raw_penetration: float):
    # Measure travel before subtracting the bias, which can round distinct depths to the same float.
    return start_compression - normal_bias, raw_penetration - start_compression


@wp.func
def _contact_damped_normal_response(
    penetration: float,
    activation_penetration: float,
    material_k: float,
    material_kd: float,
    rho: float,
    lambda_normal: float,
    dt: float,
    geometric_increment: float,
):
    """Eliminate a unilateral spring and closing damper (``material_kd > 0``), using an elastic normal multiplier.

    ``activation_penetration`` is the row's step-start compression less its normal stabilization
    bias. The signed travel relative to activation is passed as ``geometric_increment``.
    Return ``(total_force, elastic_force, primal_k)``: ``total_force`` is the row's
    reaction and the Coulomb normal load, ``elastic_force`` the stored multiplier.
    """
    if material_k <= 0.0 or rho <= 0.0:
        return 0.0, 0.0, 0.0

    if activation_penetration < 0.0:
        # The damper can load before the stabilized spring. Keep the spring multiplier elastic.
        elastic, spring_metric = _alm_relaxed_ascent_and_stiffness(lambda_normal, penetration, material_k, rho)
        if elastic <= 0.0:
            elastic = 0.0
            spring_metric = 0.0
        if geometric_increment > 0.0:
            damping_k = material_kd / dt
            return elastic + damping_k * geometric_increment, elastic, spring_metric + damping_k
        return elastic, elastic, spring_metric

    transition_force = material_k * activation_penetration
    damping_k = material_kd / dt

    # Only the spring's part of the reaction is stored. Its excess above the transition force
    # (the spring force before this step's compression) is material_k * d for the compression d
    # gained in this step, and the damper adds damping_k * d for the same d: the total excess is
    # the stored excess times (1 + damping_k / material_k). Contact setup scales a retained
    # excess so that this holds for it too.
    total_lambda = wp.max(lambda_normal, 0.0)
    coupled_lam_excess = total_lambda - transition_force
    if coupled_lam_excess > 0.0:
        coupled_lam_excess += damping_k * (coupled_lam_excess / material_k)
        total_lambda = transition_force + coupled_lam_excess
    # Loading branch: spring and damper share the row.
    total_k = material_k + damping_k
    force_excess, total_primal_k = _alm_relaxed_ascent_and_stiffness(
        coupled_lam_excess, geometric_increment, total_k, rho
    )
    if force_excess > 0.0:
        elastic_excess = material_k * (force_excess / total_k)
        if wp.isinf(total_k) and not wp.isinf(damping_k):
            elastic_excess = force_excess * ((0.5 * material_k) / (0.5 * material_k + 0.5 * damping_k))
        elastic_force = transition_force + elastic_excess
        return transition_force + force_excess, elastic_force, total_primal_k

    # Elastic branch: the plain compliant row. A converted seed stays converted here, which keeps the
    # response continuous where the loading branch ends.
    force, elastic_k = _alm_relaxed_ascent_and_stiffness(total_lambda, penetration, material_k, rho)
    if force <= 0.0:
        return 0.0, 0.0, 0.0
    return force, force, elastic_k


@wp.func
def _contact_delassus_w(
    body_id: int,
    point_local: wp.vec3,
    n: wp.vec3,
    body_q: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    body_inv_mass: wp.array[float],
    body_inv_inertia: wp.array[wp.mat33],
):
    """Return one body's scalar Delassus term along the contact normal.

    ``inv_m + (r x n)^T I^-1 (r x n)`` with ``r`` from the COM, evaluated in the
    body frame where ``body_inv_inertia`` lives. ``body_id`` must be nonnegative.
    """
    w = body_inv_mass[body_id]
    if w > 0.0:
        q = body_q[body_id]
        # Both the contact point and COM are body-local. Keeping the lever arm
        # local avoids cancellation when the body is far from the world origin.
        r_local = point_local - body_com[body_id]
        n_local = wp.quat_rotate_inv(wp.transform_get_rotation(q), n)
        u_local = wp.cross(r_local, n_local)
        w = w + wp.dot(u_local, body_inv_inertia[body_id] * u_local)
    return w


@wp.func
def _invert_identity_plus_mat33(a: wp.mat33):
    """Return ``(I + a)^-1``, scaling the rows first so the float32 determinant of ``wp.inverse`` cannot overflow."""
    m = wp.identity(3, float) + a
    s = wp.diag(
        wp.vec3(
            1.0 / wp.max(wp.max(wp.abs(m[0])), 1.0),
            1.0 / wp.max(wp.max(wp.abs(m[1])), 1.0),
            1.0 / wp.max(wp.max(wp.abs(m[2])), 1.0),
        )
    )
    # (S M)^-1 S = M^-1 for the diagonal row scale S.
    return wp.inverse(s * m) * s


@wp.func
def _invert_identity_plus_mat33_f64(a: wp.mat33d):
    """Return ``(I + a)^-1`` in float64 when stiff oblique joint blocks exceed float32 conditioning."""
    one = wp.float64(1.0)
    m = wp.identity(3, wp.float64) + a
    s = wp.diag(
        wp.vec3d(
            one / wp.max(wp.max(wp.abs(m[0])), one),
            one / wp.max(wp.max(wp.abs(m[1])), one),
            one / wp.max(wp.max(wp.abs(m[2])), one),
        )
    )
    return wp.inverse(s * m) * s


@wp.func
def _contact_opposing_holder(
    body_id: int,
    contact: int,
    push: wp.vec3,
    rigid_contact_shape0: wp.array[int],
    rigid_contact_shape1: wp.array[int],
    rigid_contact_point0: wp.array[wp.vec3],
    rigid_contact_point1: wp.array[wp.vec3],
    rigid_contact_normal: wp.array[wp.vec3],
    rigid_contact_margin0: wp.array[float],
    rigid_contact_margin1: wp.array[float],
    contact_material_ke: wp.array[float],
    shape_body: wp.array[wp.int32],
    body_q: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    body_inv_mass: wp.array[float],
    body_inv_inertia: wp.array[wp.mat33],
    recovery: MeshRecoveryData,
    contact_generation: wp.array[int],
    reach: float,
):
    """Return ``(material_k, w_other, on_shape0)`` of a contact that holds ``body_id`` against ``push``.

    ``material_k`` is zero unless the contact touches, penetrates or closes when the body travels
    ``reach`` along ``push``, its normal pushes the body against ``push``,
    and its material stiffness is positive and finite; hard recovery rows use their cached finite
    stiffness, and a recovery row rejected by the solve cannot hold. ``w_other`` is the Delassus term
    along the normal of the body on the contact's other side, zero for a world, static, or kinematic
    shape. ``on_shape0`` tells whether ``body_id`` owns the contact's shape 0.
    """
    s0 = rigid_contact_shape0[contact]
    s1 = rigid_contact_shape1[contact]
    b0 = shape_body[s0] if s0 >= 0 else -1
    b1 = shape_body[s1] if s1 >= 0 else -1
    on_shape0 = b0 == body_id
    # The normal points from shape 0 to shape 1: the contact pushes body 1 along it and body 0 against it.
    n = rigid_contact_normal[contact]
    p0 = rigid_contact_point0[contact]
    p1 = rigid_contact_point1[contact]
    other = b0
    other_point = p0
    push_j = n
    if on_shape0:
        other = b1
        other_point = p1
        push_j = -n
    if wp.dot(push, push_j) >= 0.0:
        return 0.0, 0.0, on_shape0
    # A recovery row rejected by the solve cannot hold another contact.
    if _recovery_slot(recovery, contact_generation, s0, s1, b0, b1, body_q, n) < -1:
        return 0.0, 0.0, on_shape0
    material_k = contact_material_ke[contact]
    if material_k <= 0.0 or wp.isinf(material_k):
        return 0.0, 0.0, on_shape0
    cp0 = wp.transform_point(body_q[b0], p0) if b0 >= 0 else p0
    cp1 = wp.transform_point(body_q[b1], p1) if b1 >= 0 else p1
    penetration = -contact_surface_separation(
        cp0, cp1, n, rigid_contact_margin0[contact], rigid_contact_margin1[contact]
    )
    # A contact at zero depth holds: it carries load as soon as the body is pushed into it. So does an
    # open contact that closes while the pushing row's stored force carries the body over ``reach``
    # along ``push``: the gap shrinks by that travel times the cosine between the two pushes.
    if penetration < reach * wp.dot(push, push_j):
        return 0.0, 0.0, on_shape0
    w_other = float(0.0)
    if other >= 0:
        w_other = _contact_delassus_w(other, other_point, n, body_q, body_com, body_inv_mass, body_inv_inertia)
    return material_k, w_other, on_shape0


@wp.func
def _body_has_joint_conditioning(
    body_id: int,
    body_joint_h_ll: wp.array[wp.mat33],
    body_joint_h_aa: wp.array[wp.mat33],
):
    if body_id < 0 or body_joint_h_ll.shape[0] == 0:
        return False
    return wp.trace(body_joint_h_ll[body_id]) + wp.trace(body_joint_h_aa[body_id]) > 0.0


@wp.func
def _contact_holder_backing(
    body_id: int,
    holder: int,
    row: int,
    push: wp.vec3,
    body_contact_buffer_pre_alloc: int,
    body_contact_counts: wp.array[wp.int32],
    body_contact_indices: wp.array[wp.int32],
    rigid_contact_shape0: wp.array[int],
    rigid_contact_shape1: wp.array[int],
    rigid_contact_point0: wp.array[wp.vec3],
    rigid_contact_point1: wp.array[wp.vec3],
    rigid_contact_normal: wp.array[wp.vec3],
    rigid_contact_margin0: wp.array[float],
    rigid_contact_margin1: wp.array[float],
    contact_material_ke: wp.array[float],
    shape_body: wp.array[wp.int32],
    body_q: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    body_inv_mass: wp.array[float],
    body_inv_inertia: wp.array[wp.mat33],
    recovery: MeshRecoveryData,
    contact_generation: wp.array[int],
    inv_dt_sq: float,
    reach: float,
):
    """Return total backing stiffness and the portion due to prescribed supports.

    ``body_id`` is the body behind the contact ``holder``, which pushes it along the unit vector
    ``push`` while holding another body against the row ``row``. Each contact that holds ``body_id``
    against ``push`` (:func:`_contact_opposing_holder`) adds its material stiffness, in series with
    the inertial stiffness behind it, times the squared cosine between its normal and ``push``. When
    checking for a fixed support, a free neighbor's inertia alone does not qualify.
    """
    backing = float(0.0)
    fixed = float(0.0)
    num_contacts = wp.min(body_contact_counts[body_id], body_contact_buffer_pre_alloc)
    for slot in range(num_contacts):
        j = body_contact_indices[body_id * body_contact_buffer_pre_alloc + slot]
        if j == holder or j == row:
            continue
        material_k, w_other, _on_shape0 = _contact_opposing_holder(
            body_id,
            j,
            push,
            rigid_contact_shape0,
            rigid_contact_shape1,
            rigid_contact_point0,
            rigid_contact_point1,
            rigid_contact_normal,
            rigid_contact_margin0,
            rigid_contact_margin1,
            contact_material_ke,
            shape_body,
            body_q,
            body_com,
            body_inv_mass,
            body_inv_inertia,
            recovery,
            contact_generation,
            reach,
        )
        if material_k > 0.0:
            along = wp.dot(rigid_contact_normal[j], push)
            k = along * along * (material_k / (1.0 + material_k * w_other / inv_dt_sq))
            backing += k
            if w_other == 0.0:
                fixed += k
    return backing, fixed


@wp.func
def _contact_opposing_support(
    body_id: int,
    jointed: bool,
    neighbor: int,
    anchored: bool,
    own_contact: int,
    push: wp.vec3,
    body_contact_buffer_pre_alloc: int,
    body_contact_counts: wp.array[wp.int32],
    body_contact_indices: wp.array[wp.int32],
    rigid_contact_shape0: wp.array[int],
    rigid_contact_shape1: wp.array[int],
    rigid_contact_point0: wp.array[wp.vec3],
    rigid_contact_point1: wp.array[wp.vec3],
    rigid_contact_normal: wp.array[wp.vec3],
    rigid_contact_margin0: wp.array[float],
    rigid_contact_margin1: wp.array[float],
    contact_material_ke: wp.array[float],
    shape_body: wp.array[wp.int32],
    body_q: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    body_inv_mass: wp.array[float],
    body_inv_inertia: wp.array[wp.mat33],
    body_joint_h_ll: wp.array[wp.mat33],
    body_joint_h_aa: wp.array[wp.mat33],
    recovery: MeshRecoveryData,
    contact_generation: wp.array[int],
    inv_dt_sq: float,
    reach: float,
):
    """Return the ``(ll, al, aa)`` Hessian blocks with which a body's other contacts hold it against ``push``.

    ``push`` is the direction in which the row ``own_contact`` pushes the body. This translational
    approximation selects touching or penetrating contacts whose normals push against it
    (:func:`_contact_opposing_holder`); support arising only through lever-arm coupling is omitted.
    ``reach`` is the distance over which the row's stored force would carry the body alone in this
    step. A free endpoint can use this reach for its immediate contact with a
    jointed neighbor. That neighbor's own stop must actually be touching.
    Each holder is a spring along its normal at its lever from the COM, in the layout of the joint
    blocks.

    Combine a holder's stiffness in series with the response behind it. A
    jointed holder can itself be backed by other contacts. A free endpoint
    can extend the estimate by one contact for an existing load. Require
    a joint or prescribed support on the path so floating impacts retain
    their inertial weights. Scale indirect support down for soft pads.
    """
    h_ll = wp.mat33(0.0)
    h_al = wp.mat33(0.0)
    h_aa = wp.mat33(0.0)
    rotation = wp.transform_get_rotation(body_q[body_id])
    num_contacts = wp.min(body_contact_counts[body_id], body_contact_buffer_pre_alloc)
    neighbor_checked = bool(False)
    fixed_weight = float(0.0)
    other_fixed = float(0.0)
    previous_body = int(-1)
    previous_push = wp.vec3(0.0)
    backing = float(0.0)
    for slot in range(num_contacts):
        j = body_contact_indices[body_id * body_contact_buffer_pre_alloc + slot]
        if j == own_contact:
            continue
        material_k, w_other, on_shape0 = _contact_opposing_holder(
            body_id,
            j,
            push,
            rigid_contact_shape0,
            rigid_contact_shape1,
            rigid_contact_point0,
            rigid_contact_point1,
            rigid_contact_normal,
            rigid_contact_margin0,
            rigid_contact_margin1,
            contact_material_ke,
            shape_body,
            body_q,
            body_com,
            body_inv_mass,
            body_inv_inertia,
            recovery,
            contact_generation,
            reach,
        )
        if material_k <= 0.0:
            continue
        n = rigid_contact_normal[j]
        point = rigid_contact_point1[j]
        other_shape = rigid_contact_shape0[j]
        push_other = -n
        if on_shape0:
            point = rigid_contact_point0[j]
            other_shape = rigid_contact_shape1[j]
            push_other = n
        weight = float(1.0)
        if w_other > 0.0:
            # A dynamic body behind the holder. With joint stiffness it is backed by its own opposing
            # contacts: add their stiffness to its inertial stiffness inv_dt_sq / w_other.
            other = shape_body[other_shape]
            joint_holder = _body_has_joint_conditioning(other, body_joint_h_ll, body_joint_h_aa)
            # Do not stiffen a floating impact just because it contains opposing contacts.
            # Trace the two ends of the load path by one additional contact. Cache the
            # result for the endpoint shared by every holder of this row.
            if (
                reach > 0.0
                and not anchored
                and not neighbor_checked
                and not joint_holder
                and body_contact_counts[neighbor] > 1
            ):
                neighbor_checked = True
                _total, fixed_backing = _contact_holder_backing(
                    neighbor,
                    own_contact,
                    own_contact,
                    -push,
                    body_contact_buffer_pre_alloc,
                    body_contact_counts,
                    body_contact_indices,
                    rigid_contact_shape0,
                    rigid_contact_shape1,
                    rigid_contact_point0,
                    rigid_contact_point1,
                    rigid_contact_normal,
                    rigid_contact_margin0,
                    rigid_contact_margin1,
                    contact_material_ke,
                    shape_body,
                    body_q,
                    body_com,
                    body_inv_mass,
                    body_inv_inertia,
                    recovery,
                    contact_generation,
                    inv_dt_sq,
                    reach,
                )
                fixed_weight = wp.min(1.0, fixed_backing * body_inv_mass[neighbor] / inv_dt_sq)
            if joint_holder or (not jointed and reach > 0.0 and body_contact_counts[other] > 1):
                # Holders with the same neighbor and the same signed normal share one backing: the
                # backing depends on the holder only through them, since a holder pushes its neighbor
                # along that normal and so never backs it. Reuse it for the next such holder.
                if (
                    other != previous_body
                    or push_other[0] != previous_push[0]
                    or push_other[1] != previous_push[1]
                    or push_other[2] != previous_push[2]
                ):
                    backing, other_fixed = _contact_holder_backing(
                        other,
                        j,
                        own_contact,
                        push_other,
                        body_contact_buffer_pre_alloc,
                        body_contact_counts,
                        body_contact_indices,
                        rigid_contact_shape0,
                        rigid_contact_shape1,
                        rigid_contact_point0,
                        rigid_contact_point1,
                        rigid_contact_normal,
                        rigid_contact_margin0,
                        rigid_contact_margin1,
                        contact_material_ke,
                        shape_body,
                        body_q,
                        body_com,
                        body_inv_mass,
                        body_inv_inertia,
                        recovery,
                        contact_generation,
                        inv_dt_sq,
                        reach if jointed or not joint_holder else 0.0,
                    )
                    previous_body = other
                    previous_push = push_other
                w_other = w_other / (1.0 + w_other * backing / inv_dt_sq)
                if not anchored and not joint_holder:
                    weight = wp.max(fixed_weight, wp.min(1.0, other_fixed * body_inv_mass[other] / inv_dt_sq))
            elif not anchored:
                weight = fixed_weight
        k = weight * (material_k / (1.0 + material_k * w_other / inv_dt_sq))
        if k > 0.0:
            # A normal contact at arm r contributes k J J^T for J = (n, r x n).
            angular = wp.cross(wp.quat_rotate(rotation, point - body_com[body_id]), n)
            h_ll = h_ll + k * wp.outer(n, n)
            h_al = h_al + k * wp.outer(angular, n)
            h_aa = h_aa + k * wp.outer(angular, angular)
    return h_ll, h_al, h_aa


@wp.func
def _contact_body_conditioning_scale(
    shape_id: int,
    point_local: wp.vec3,
    n: wp.vec3,
    shape_body: wp.array[wp.int32],
    body_q: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    body_inv_mass: wp.array[float],
    body_inv_inertia: wp.array[wp.mat33],
    body_joint_h_ll: wp.array[wp.mat33],
    body_joint_h_al: wp.array[wp.mat33],
    body_joint_h_aa: wp.array[wp.mat33],
    own_contact: int,
    push: wp.vec3,
    body_contact_buffer_pre_alloc: int,
    body_contact_counts: wp.array[wp.int32],
    body_contact_indices: wp.array[wp.int32],
    rigid_contact_shape0: wp.array[int],
    rigid_contact_shape1: wp.array[int],
    rigid_contact_point0: wp.array[wp.vec3],
    rigid_contact_point1: wp.array[wp.vec3],
    rigid_contact_normal: wp.array[wp.vec3],
    rigid_contact_margin0: wp.array[float],
    rigid_contact_margin1: wp.array[float],
    contact_material_ke: wp.array[float],
    recovery: MeshRecoveryData,
    contact_generation: wp.array[int],
    inv_dt_sq: float,
    stored_force: float,
):
    """Return one body's contact conditioning scale along the normal.

    The inverse of the body's own response at the contact point, with its joints'
    neighbors held: ``1 / (j^T (M/dt^2 + H)^-1 j)``, ``j = (n, r x n)``. A
    body without support gives the inertial stiffness ``1/(dt^2*w_b)``; a joint
    adds stiffness only along the directions it holds. A body can also be
    held by its other active contacts that push it against ``push``, the direction
    in which the row ``own_contact`` pushes it (:func:`_contact_opposing_support`), and by those the
    row's stored force ``stored_force`` would close in this step: the body alone would travel
    ``stored_force * dt^2 * w_b`` under it.
    World, static, and kinematic shapes return zero.
    """
    if shape_id < 0:
        return 0.0
    body_id = shape_body[shape_id]
    if body_id < 0:
        return 0.0
    w_b = _contact_delassus_w(body_id, point_local, n, body_q, body_com, body_inv_mass, body_inv_inertia)
    if w_b <= 0.0:
        return 0.0
    inertial = inv_dt_sq / w_b
    joint_ll = wp.mat33(0.0)
    joint_aa = wp.mat33(0.0)
    joint_al = wp.mat33(0.0)
    if body_joint_h_ll.shape[0] > 0:
        joint_ll = body_joint_h_ll[body_id]
        joint_aa = body_joint_h_aa[body_id]
        joint_al = body_joint_h_al[body_id]
    jointed = wp.trace(joint_ll) + wp.trace(joint_aa) > 0.0
    if not jointed and (body_contact_buffer_pre_alloc < 2 or body_contact_counts[body_id] < 2):
        return inertial
    neighbor = int(-1)
    if not jointed:
        s0 = rigid_contact_shape0[own_contact]
        s1 = rigid_contact_shape1[own_contact]
        b0 = shape_body[s0] if s0 >= 0 else -1
        b1 = shape_body[s1] if s1 >= 0 else -1
        neighbor = b1 if b0 == body_id else b0
    prescribed = neighbor < 0 or body_inv_mass[neighbor] <= 0.0
    mixed = not jointed and not prescribed and _body_has_joint_conditioning(neighbor, body_joint_h_ll, body_joint_h_aa)
    # A free body can still escape a new grasp by rotating. For a retained
    # load, cap the estimate at the geometric mean of the unconstrained and
    # rotation-locked scales. A central contact already reaches this cap.
    if mixed and (stored_force <= 0.0 or w_b == body_inv_mass[body_id]):
        return inertial
    anchored = jointed or mixed or prescribed
    support_ll, support_al, support_aa = _contact_opposing_support(
        body_id,
        jointed,
        neighbor,
        anchored,
        own_contact,
        push,
        body_contact_buffer_pre_alloc,
        body_contact_counts,
        body_contact_indices,
        rigid_contact_shape0,
        rigid_contact_shape1,
        rigid_contact_point0,
        rigid_contact_point1,
        rigid_contact_normal,
        rigid_contact_margin0,
        rigid_contact_margin1,
        contact_material_ke,
        shape_body,
        body_q,
        body_com,
        body_inv_mass,
        body_inv_inertia,
        body_joint_h_ll,
        body_joint_h_aa,
        recovery,
        contact_generation,
        inv_dt_sq,
        stored_force / inertial,
    )
    # H contains joint stiffness and the selected contact support.
    if not jointed and wp.trace(support_ll) == 0.0:
        return inertial
    h_ll = joint_ll + support_ll
    h_al = joint_al + support_al
    h_aa = joint_aa + support_aa
    # Rewrite (M/dt^2 + H)^-1 as (I_6 + W_0 H)^-1 W_0, with W_0 = dt^2 M^-1,
    # so body_inv_inertia is used directly and never inverted (it is singular when rotational
    # axes are locked and can overflow float32 on tiny bodies).
    dt_sq = 1.0 / inv_dt_sq
    inv_m = body_inv_mass[body_id]
    w_m = inv_m * dt_sq
    q = wp.transform_get_rotation(body_q[body_id])
    rotation = wp.quat_to_matrix(q)
    max_h_ll = wp.max(wp.max(wp.abs(h_ll[0])), wp.max(wp.max(wp.abs(h_ll[1])), wp.max(wp.abs(h_ll[2]))))
    # Promote the 6x6 Schur-complement solve to float64 when w_m * |H_ll| approaches float32
    # cancellation (1 + w_m * k losing orthogonal free compliance on stiff oblique drives).
    if w_m * max_h_ll > 2.0e4:
        one_d = wp.float64(1.0)
        zero_d = wp.float64(0.0)
        inv_dt_sq_d = wp.float64(inv_dt_sq)
        inv_m_d = wp.float64(inv_m)
        w_m_d = inv_m_d / inv_dt_sq_d
        h_ll_d = wp.mat33d(h_ll)
        h_al_d = wp.mat33d(h_al)
        h_aa_d = wp.mat33d(h_aa)
        c_ll_d = w_m_d * _invert_identity_plus_mat33_f64(w_m_d * h_ll_d)
        rot_d = wp.mat33d(rotation)
        w_ang_d = (one_d / inv_dt_sq_d) * (rot_d * wp.mat33d(body_inv_inertia[body_id]) * wp.transpose(rot_d))
        n_d = wp.vec3d(n)
        lever_d = wp.cross(rot_d * wp.vec3d(point_local - body_com[body_id]), n_d)
        ll_inv_n_d = c_ll_d * n_d
        residual_d = lever_d - h_al_d * ll_inv_n_d
        schur_aa_d = h_aa_d - h_al_d * c_ll_d * wp.transpose(h_al_d)
        theta_d = _invert_identity_plus_mat33_f64(w_ang_d * schur_aa_d) * (w_ang_d * residual_d)
        compliance_d = wp.dot(n_d, ll_inv_n_d) + wp.dot(residual_d, theta_d)
        scale_d = inv_dt_sq_d / inv_m_d + wp.max(wp.dot(n_d, h_ll_d * n_d), zero_d)
        if compliance_d > zero_d:
            scale_d = wp.min(one_d / compliance_d, scale_d)
        if mixed:
            scale_d = wp.min(scale_d, wp.sqrt(wp.float64(inertial) * (inv_dt_sq_d / inv_m_d)))
        return wp.max(float(scale_d), inertial)
    w_ang = dt_sq * (rotation * body_inv_inertia[body_id] * wp.transpose(rotation))
    c_ll = w_m * _invert_identity_plus_mat33(w_m * h_ll)
    lever_normal = wp.cross(wp.quat_rotate(q, point_local - body_com[body_id]), n)
    ll_inv_n = c_ll * n
    residual = lever_normal - h_al * ll_inv_n
    schur_aa = h_aa - h_al * c_ll * wp.transpose(h_al)
    rhs = w_ang * residual
    w_schur = w_ang * schur_aa
    theta = _invert_identity_plus_mat33(w_schur) * rhs
    angular_compliance = wp.dot(residual, theta)
    max_w_schur = wp.max(wp.max(wp.abs(w_schur[0])), wp.max(wp.max(wp.abs(w_schur[1])), wp.max(wp.abs(w_schur[2]))))
    # A positive mobility along the load gives positive compliance after finite joint stiffening;
    # promote to float64 when float32 sign flips or stiff oblique coupling loses free compliance.
    if (angular_compliance <= 0.0 or max_w_schur > 2.0e6) and wp.dot(residual, rhs) > 0.0:
        w_ang_d = wp.mat33d(w_ang)
        residual_d = wp.vec3d(residual)
        theta_d = _invert_identity_plus_mat33_f64(w_ang_d * wp.mat33d(schur_aa)) * (w_ang_d * residual_d)
        angular_compliance = float(wp.dot(residual_d, theta_d))
    compliance = wp.dot(n, ll_inv_n) + angular_compliance
    # Pure translation (v = n, omega = 0) gives the upper bound m / dt^2 + n^T H_ll n
    # (w_b > 0 implies inv_m > 0); clamp 1 / compliance into [inertial, upper bound].
    scale = inv_dt_sq / inv_m + wp.max(wp.dot(n, h_ll * n), 0.0)
    if compliance > 0.0:
        scale = wp.min(1.0 / compliance, scale)
    if mixed:
        # The cap is representable even when its squared value overflows.
        translational = inv_dt_sq / inv_m
        product = inertial * translational
        limit = wp.sqrt(product)
        if wp.isinf(product) or product == 0.0:
            limit = wp.sqrt(inertial) * wp.sqrt(translational)
        scale = wp.min(scale, limit)
    return wp.max(scale, inertial)


@wp.func
def _series_scale(a: float, b: float):
    """Combine two stiffness scales in series, ``a*b/(a+b)``, or zero if either is absent.

    The product overflows float32 for two large scales, so the equivalent
    ``lo/(1 + lo/hi)`` is used instead; it stays within ``[lo/2, lo]``.
    """
    if a <= 0.0 or b <= 0.0:
        return 0.0
    lo = wp.min(a, b)
    hi = wp.max(a, b)
    return lo / (1.0 + lo / hi)


@wp.func
def _contact_conditioning_scale(
    shape_id_0: int,
    shape_id_1: int,
    point0_local: wp.vec3,
    point1_local: wp.vec3,
    n: wp.vec3,
    shape_body: wp.array[wp.int32],
    body_q: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    body_inv_mass: wp.array[float],
    body_inv_inertia: wp.array[wp.mat33],
    body_joint_h_ll: wp.array[wp.mat33],
    body_joint_h_al: wp.array[wp.mat33],
    body_joint_h_aa: wp.array[wp.mat33],
    own_contact: int,
    body_contact_buffer_pre_alloc: int,
    body_contact_counts: wp.array[wp.int32],
    body_contact_indices: wp.array[wp.int32],
    rigid_contact_shape0: wp.array[int],
    rigid_contact_shape1: wp.array[int],
    rigid_contact_point0: wp.array[wp.vec3],
    rigid_contact_point1: wp.array[wp.vec3],
    rigid_contact_normal: wp.array[wp.vec3],
    rigid_contact_margin0: wp.array[float],
    rigid_contact_margin1: wp.array[float],
    contact_material_ke: wp.array[float],
    recovery: MeshRecoveryData,
    contact_generation: wp.array[int],
    inv_dt_sq: float,
    stored_force: float,
):
    """Combine the per-body scales through contact compliance.

    For dynamic bodies ``b`` with scale ``A_b`` (the body's own response along
    the normal, joints included), the pair scale is ``A = 1 / sum_b(1 / A_b)``.
    It reduces to the ordinary normal Delassus scale without support and to
    ``A_b`` against the world. The normal points from shape 0 to shape 1, so the row
    ``own_contact`` pushes body 0 along ``-n`` and body 1 along ``n``.
    """
    scale_0 = _contact_body_conditioning_scale(
        shape_id_0,
        point0_local,
        n,
        shape_body,
        body_q,
        body_com,
        body_inv_mass,
        body_inv_inertia,
        body_joint_h_ll,
        body_joint_h_al,
        body_joint_h_aa,
        own_contact,
        -n,
        body_contact_buffer_pre_alloc,
        body_contact_counts,
        body_contact_indices,
        rigid_contact_shape0,
        rigid_contact_shape1,
        rigid_contact_point0,
        rigid_contact_point1,
        rigid_contact_normal,
        rigid_contact_margin0,
        rigid_contact_margin1,
        contact_material_ke,
        recovery,
        contact_generation,
        inv_dt_sq,
        stored_force,
    )
    scale_1 = _contact_body_conditioning_scale(
        shape_id_1,
        point1_local,
        n,
        shape_body,
        body_q,
        body_com,
        body_inv_mass,
        body_inv_inertia,
        body_joint_h_ll,
        body_joint_h_al,
        body_joint_h_aa,
        own_contact,
        n,
        body_contact_buffer_pre_alloc,
        body_contact_counts,
        body_contact_indices,
        rigid_contact_shape0,
        rigid_contact_shape1,
        rigid_contact_point0,
        rigid_contact_point1,
        rigid_contact_normal,
        rigid_contact_margin0,
        rigid_contact_margin1,
        contact_material_ke,
        recovery,
        contact_generation,
        inv_dt_sq,
        stored_force,
    )
    if scale_0 > 0.0 and scale_1 > 0.0:
        return _series_scale(scale_0, scale_1)
    return wp.max(scale_0, scale_1)


@wp.func
def _contact_pair_structural_scale(
    body_id_0: int,
    body_id_1: int,
    body_flags: wp.array[wp.int32],
    body_inv_mass: wp.array[float],
    body_structural_k: wp.array[float],
    proxy_flag: int,
):
    """Return the structural stiffness shared by solver-updated contact endpoints."""
    # A proxy's inverse mass is a coupling metric; its pose is not advanced as
    # an independent VBD structural endpoint.
    dynamic_0 = body_id_0 >= 0 and body_inv_mass[body_id_0] > 0.0 and (body_flags[body_id_0] & proxy_flag) == 0
    dynamic_1 = body_id_1 >= 0 and body_inv_mass[body_id_1] > 0.0 and (body_flags[body_id_1] & proxy_flag) == 0
    scale_0 = body_structural_k[body_id_0] if dynamic_0 else 0.0
    scale_1 = body_structural_k[body_id_1] if dynamic_1 else 0.0
    if dynamic_0 and dynamic_1:
        return _series_scale(scale_0, scale_1)
    return wp.max(scale_0, scale_1)


@wp.func
def _contact_body_tangent_block(
    shape_id: int,
    anchor_local: wp.vec3,
    tangent_0: wp.vec3,
    tangent_1: wp.vec3,
    shape_body: wp.array[wp.int32],
    body_q: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    body_inv_mass: wp.array[float],
    body_inv_inertia: wp.array[wp.mat33],
):
    """Return one body's tangent Delassus block as ``(w00, w01, w11)``."""
    if shape_id < 0:
        return wp.vec3(0.0)
    body_id = shape_body[shape_id]
    if body_id < 0 or body_inv_mass[body_id] <= 0.0:
        return wp.vec3(0.0)

    rot = wp.transform_get_rotation(body_q[body_id])
    tangent_0_local = wp.quat_rotate_inv(rot, tangent_0)
    tangent_1_local = wp.quat_rotate_inv(rot, tangent_1)
    r_local = anchor_local - body_com[body_id]
    u0 = wp.cross(r_local, tangent_0_local)
    u1 = wp.cross(r_local, tangent_1_local)
    inv_inertia = body_inv_inertia[body_id]
    inv_mass = body_inv_mass[body_id]
    w00 = inv_mass + wp.dot(u0, inv_inertia * u0)
    w11 = inv_mass + wp.dot(u1, inv_inertia * u1)
    w01 = wp.dot(u0, inv_inertia * u1)
    return wp.vec3(w00, w01, w11)


@wp.func
def _joint_anchor_tangent_block(
    q: wp.transform,
    arm_local: wp.vec3,
    t0: wp.vec3,
    t1: wp.vec3,
    inv_m: float,
    inv_i: wp.mat33,
    h_ll: wp.mat33,
    h_al: wp.mat33,
    h_aa: wp.mat33,
    inv_dt_sq: float,
):
    """Return the tangent block of (M/dt^2 + H_joint)^-1 at a jointed contact anchor."""
    # Schur complement of the jointed body with its neighbors held, as for the normal.
    # Stiff oblique drives can lose their free direction in float32.
    dt_sq = wp.float64(1.0) / wp.float64(inv_dt_sq)
    w = dt_sq * wp.float64(inv_m)
    ll = w * _invert_identity_plus_mat33_f64(w * wp.mat33d(h_ll))
    rot = wp.mat33d(wp.quat_to_matrix(wp.transform_get_rotation(q)))
    arm = rot * wp.vec3d(arm_local)
    ang = dt_sq * (rot * wp.mat33d(inv_i) * wp.transpose(rot))
    al = wp.mat33d(h_al)
    schur = wp.mat33d(h_aa) - al * ll * wp.transpose(al)
    aa = _invert_identity_plus_mat33_f64(ang * schur) * ang
    u = wp.vec3d(t0)
    v = wp.vec3d(t1)
    a = wp.cross(arm, u) - al * (ll * u)
    b = wp.cross(arm, v) - al * (ll * v)
    return wp.vec3(
        float(wp.dot(u, ll * u) + wp.dot(a, aa * a)),
        float(wp.dot(u, ll * v) + wp.dot(a, aa * b)),
        float(wp.dot(v, ll * v) + wp.dot(b, aa * b)),
    )


@wp.func
def _contact_tangent_conditioning_scale(
    shape_id_0: int,
    shape_id_1: int,
    anchor0_local: wp.vec3,
    anchor1_local: wp.vec3,
    n: wp.vec3,
    shape_body: wp.array[wp.int32],
    body_q: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    body_inv_mass: wp.array[float],
    body_inv_inertia: wp.array[wp.mat33],
    inv_dt_sq: float,
):
    """Return the pair's inverse tangent response as a packed metric (see :func:`_pack_tangent_metric`)."""
    tangent_0, tangent_1 = orthonormal_basis(n)
    w = _contact_body_tangent_block(
        shape_id_0,
        anchor0_local,
        tangent_0,
        tangent_1,
        shape_body,
        body_q,
        body_com,
        body_inv_mass,
        body_inv_inertia,
    ) + _contact_body_tangent_block(
        shape_id_1,
        anchor1_local,
        tangent_0,
        tangent_1,
        shape_body,
        body_q,
        body_com,
        body_inv_mass,
        body_inv_inertia,
    )
    return _tangent_response_rho(w[0], w[1], w[2], inv_dt_sq)


@wp.func
def _contact_body_angular_block(
    body_id: int,
    body_q: wp.array[wp.transform],
    body_inv_mass: wp.array[float],
    body_inv_inertia: wp.array[wp.mat33],
) -> wp.mat33:
    """Return one dynamic body's world-space angular Delassus block.

    The block ``R * I^-1 * R^T`` maps world torque to angular acceleration.
    World, static, and kinematic endpoints return zero.
    """
    if body_id < 0 or body_inv_mass[body_id] <= 0.0:
        return wp.mat33(0.0)
    rot = wp.transform_get_rotation(body_q[body_id])
    R = wp.quat_to_matrix(rot)
    return R * body_inv_inertia[body_id] * wp.transpose(R)


@wp.func
def _pack_tangent_metric(R: wp.mat22):
    """Cache a tangent metric as [[rho_high, rho_low], [axis_x, axis_y]].

    The axis is expressed in ``orthonormal_basis(normal)``. Diagonalization
    happens when rho is refreshed, not during each friction evaluation.
    """
    a = R[0, 0]
    b = R[0, 1]
    c = R[1, 1]
    # Scale by the largest entry so the squared terms below stay within float32 range.
    magnitude = wp.max(wp.abs(a), wp.max(wp.abs(b), wp.abs(c)))
    if magnitude == 0.0:
        return wp.mat22(0.0, 0.0, 1.0, 0.0)
    a /= magnitude
    b /= magnitude
    c /= magnitude
    determinant = a * c - b * b
    gap = wp.sqrt(wp.max((a - c) * (a - c) + 4.0 * b * b, 0.0))
    high = wp.max(a, c) + 0.5 * (gap - wp.abs(a - c))
    if high <= 0.0:
        return wp.mat22(high * magnitude, high * magnitude, 1.0, 0.0)

    low = (determinant / high) * magnitude
    # Recover cancellation or underflow from the original entries.
    if determinant <= _FLOAT32_MIN_NORMAL or (b != 0.0 and determinant <= 1.0e-3 * (b * b)):
        low = float(
            (wp.float64(R[0, 0]) * wp.float64(R[1, 1]) - wp.float64(R[0, 1]) * wp.float64(R[0, 1]))
            / (wp.float64(high) * wp.float64(magnitude))
        )
    high *= magnitude
    # Approximate near-isotropic SPD conditioning with high*I.
    # The cutoff gives about 2e-6 relative spectral error in exact arithmetic.
    if gap <= _METRIC_RELATIVE_EIGENGAP_TOLERANCE * (a + c) or low <= 0.0:
        return wp.mat22(high, high, 1.0, 0.0)
    low = wp.min(high, low)
    axis = wp.vec2(0.5 * (gap + wp.abs(a - c)), b)
    if c > a:
        axis = wp.vec2(b, 0.5 * (gap + wp.abs(a - c)))
    axis = wp.normalize(axis / wp.max(wp.abs(axis[0]), wp.abs(axis[1])))
    return wp.mat22(high, low, axis[0], axis[1])


@wp.func
def _tangent_metric_axes(R: wp.mat22, n: wp.vec3):
    """Return a cached tangent metric's world-space high and low eigenaxes."""
    t0, t1 = orthonormal_basis(n)
    return t0 * R[1, 0] + t1 * R[1, 1], -t0 * R[1, 1] + t1 * R[1, 0]


@wp.func
def _world_tangent_metric(R: wp.mat22, eh: wp.vec3, el: wp.vec3):
    """Expand a cached tangent metric into world space."""
    return R[0, 0] * wp.outer(eh, eh) + R[0, 1] * wp.outer(el, el)


@wp.func
def _tangent_response_rho(a: float, b: float, c: float, scale: float):
    """Invert [[a, b], [b, c]] and cache rho's eigenvalues and tangent-frame axis."""
    # Invert the eigenvalues without forming a potentially overflowing determinant.
    mobility = _pack_tangent_metric(wp.mat22(a, b, b, c))
    if mobility[0, 1] > 0.0:
        return wp.mat22(scale / mobility[0, 1], scale / mobility[0, 0], -mobility[1, 1], mobility[1, 0])
    return wp.mat22(0.0)


@wp.func
def _project_friction_disk_metric(trial: wp.vec3, n: wp.vec3, R: wp.mat22, limit: float):
    """Project onto the Coulomb disk in the inverse conditioning metric.

    ``R`` is packed by :func:`_pack_tangent_metric`. Return the projected
    reaction and a positive-semidefinite secant metric for the body solve.
    """
    eh, el = _tangent_metric_axes(R, n)
    return _project_friction_disk_axes(trial, n, R, eh, el, limit)


@wp.func
def _project_friction_update(lam: wp.vec3, displacement: wp.vec3, n: wp.vec3, R: wp.mat22, limit: float):
    """Project the ALM friction trial ``lam + R displacement`` onto the Coulomb disk in the ``R^-1`` metric.

    Return the projected reaction (force or torque) and a positive-semidefinite
    secant metric for the body solve.
    One tangent basis serves the trial, the projection and the secant metric.
    """
    if limit <= 0.0:
        return wp.vec3(0.0), wp.mat33(0.0)
    eh, el = _tangent_metric_axes(R, n)
    trial = lam + (eh * (R[0, 0] * wp.dot(eh, displacement)) + el * (R[0, 1] * wp.dot(el, displacement)))
    return _project_friction_disk_axes(trial, n, R, eh, el, limit)


@wp.func
def _solve_friction_disk_root(vh: float, vl: float, bound: float, ratio: float, root: float):
    """Advance the scaled disk multiplier from its lower bound; return the final axis quotients and root."""
    ih = float(0.0)
    ql = float(0.0)
    stopped = bool(False)
    for _ in range(24):
        ih = 1.0 / (bound + root)
        dl = bound + root * ratio
        ql = vl / dl
        th = (vh * ih) * (vh * ih)
        tl = ql * ql
        norm_sq = th + tl
        residual = norm_sq - 1.0
        if wp.abs(residual) <= 4.0e-7:
            stopped = True
            break
        slope = th * ih + tl * (ratio / dl)
        next_root = root + norm_sq * residual / ((wp.sqrt(norm_sq) + 1.0) * slope)
        if next_root <= root:
            stopped = True
            break
        root = next_root
    if not stopped:
        ih = 1.0 / (bound + root)
        ql = vl / (bound + root * ratio)
    return ih, ql, root


@wp.func
def _project_friction_update_force_only(lam: wp.vec3, displacement: wp.vec3, n: wp.vec3, R: wp.mat22, limit: float):
    """Return the projected reaction of :func:`_project_friction_update` without its secant metric.

    An exactly isotropic response uses radial clipping.
    Callers remove normal displacement first; the isotropic branch projects it again before
    scaling by rho to suppress residual normal roundoff.
    """
    if limit <= 0.0:
        return wp.vec3(0.0)
    if R[0, 0] == R[0, 1]:
        rho_iso = R[0, 0]
        disp_t = displacement - n * wp.dot(n, displacement)
        lam_t = lam - n * wp.dot(n, lam)
        tangent_iso = lam_t + rho_iso * disp_t
        largest_iso = wp.max(wp.abs(tangent_iso[0]), wp.max(wp.abs(tangent_iso[1]), wp.abs(tangent_iso[2])))
        if _SQRT3_UPPER * largest_iso <= limit:
            return tangent_iso
        mag_iso = wp.max(limit, largest_iso)
        sc_iso = tangent_iso / mag_iso
        bnd_iso = limit / mag_iso
        lsq_iso = wp.length_sq(sc_iso)
        if lsq_iso <= bnd_iso * bnd_iso:
            return tangent_iso
        return (bnd_iso / wp.sqrt(lsq_iso)) * tangent_iso
    eh, el = _tangent_metric_axes(R, n)
    trial = lam + (eh * (R[0, 0] * wp.dot(eh, displacement)) + el * (R[0, 1] * wp.dot(el, displacement)))
    tangent = trial - n * wp.dot(n, trial)
    largest = wp.max(wp.abs(tangent[0]), wp.max(wp.abs(tangent[1]), wp.abs(tangent[2])))
    if _SQRT3_UPPER * largest <= limit:
        return tangent
    magnitude = wp.max(limit, largest)
    scaled = tangent / magnitude
    bound = limit / magnitude
    length_sq = wp.length_sq(scaled)
    if length_sq <= bound * bound:
        return tangent
    high = R[0, 0]
    low = R[0, 1]
    if high == low or low <= 0.0:
        return (bound / wp.sqrt(length_sq)) * tangent
    ratio = low / high
    vh = wp.dot(eh, scaled)
    vl = wp.dot(el, scaled)
    high_sq = vh * vh
    low_sq = vl * vl
    total = high_sq + low_sq
    if total <= bound * bound:
        return magnitude * (eh * vh + el * vl)
    mean_ratio = (high_sq + ratio * low_sq) / total
    root = wp.max(wp.max((wp.sqrt(total) - bound) / mean_ratio, (wp.abs(vl) - bound) / ratio), 0.0)
    ih, ql, _root = _solve_friction_disk_root(vh, vl, bound, ratio, root)
    unit_force = eh * (vh * ih) + el * ql
    unit_force *= 1.0 / wp.max(1.0, wp.length(unit_force))
    return limit * unit_force


@wp.func
def _project_friction_disk_axes(trial: wp.vec3, n: wp.vec3, R: wp.mat22, eh: wp.vec3, el: wp.vec3, limit: float):
    """Project ``trial`` onto the Coulomb disk in the ``R^-1`` metric, given ``R``'s world eigenaxes ``eh``, ``el``.

    Return the projected reaction and a positive-semidefinite secant metric for the body solve.
    Normalize force/torque units before squaring, so the scaled root stays
    bounded as a positive ``limit`` decays toward zero.
    """
    if limit <= 0.0:
        return wp.vec3(0.0), wp.mat33(0.0)
    tangent = trial - n * wp.dot(n, trial)
    largest = wp.max(wp.abs(tangent[0]), wp.max(wp.abs(tangent[1]), wp.abs(tangent[2])))
    # ||t|| <= sqrt(3) * max|t_i| allows an early return without division.
    if _SQRT3_UPPER * largest <= limit:
        return tangent, _world_tangent_metric(R, eh, el)
    magnitude = wp.max(limit, largest)
    scaled = tangent / magnitude
    bound = limit / magnitude
    length_sq = wp.length_sq(scaled)
    if length_sq <= bound * bound:
        return tangent, _world_tangent_metric(R, eh, el)
    high = R[0, 0]
    low = R[0, 1]
    if high == low or low <= 0.0:
        scale = bound / wp.sqrt(length_sq)
        return scale * tangent, scale * _world_tangent_metric(R, eh, el)
    # In the metric's eigenbasis, vh/vl are the scaled trial components. The projection multiplier
    # alpha gives f_i = v_i / (1 + alpha * rho_i); with root = alpha * high * bound and ratio = low / high,
    # f_h / limit = vh / (bound + root) and f_l / limit = vl / (bound + root * ratio).
    ratio = low / high
    vh = wp.dot(eh, scaled)
    vl = wp.dot(el, scaled)
    high_sq = vh * vh
    low_sq = vl * vl
    total = high_sq + low_sq
    # Rounded bases can remove a tiny normal leakage from the initial tangent.
    if total <= bound * bound:
        return magnitude * (eh * vh + el * vl), _world_tangent_metric(R, eh, el)
    mean_ratio = (high_sq + ratio * low_sq) / total
    # Initialize with the larger lower bound from Jensen's inequality and |f_l| <= limit.
    root = wp.max(wp.max((wp.sqrt(total) - bound) / mean_ratio, (wp.abs(vl) - bound) / ratio), 0.0)
    # Advance from the lower bound with Newton's method on 1 / sqrt(norm_sq(root)) - 1 = 0; 24 is only a cap.
    # Root only grows, so both denominators stay bounded below:
    # bound + root >= sqrt(total) > bound and bound + root * ratio >= max(bound, |vl|).
    ih, ql, root = _solve_friction_disk_root(vh, vl, bound, ratio, root)
    dl = bound + root * ratio
    unit_force = eh * (vh * ih) + el * ql
    # Enforce the limit after the finite-precision solve.
    unit_force *= 1.0 / wp.max(1.0, wp.length(unit_force))
    # Avoid 1/dl overflow and low*bound underflow by forming the bounded low-axis quotient first.
    metric = (high * bound * ih) * wp.outer(eh, eh) + (low * (bound / dl)) * wp.outer(el, el)
    return limit * unit_force, metric


@wp.func
def _contact_angular_conditioning_scales_from_mobility(W: wp.mat33, n: wp.vec3, stiffness_scale: float):
    """Return torsional and rolling rho as ``stiffness_scale / directional_response``.

    Use ``inv_dt_sq`` for inverse-inertia mobility and one for an already
    timestep-discretized compliance.
    """
    w_torsional = wp.dot(n, W * n)
    torsional_rho = float(0.0)
    if w_torsional > 0.0:
        torsional_rho = stiffness_scale / w_torsional

    tangent_0, tangent_1 = orthonormal_basis(n)
    w00 = wp.dot(tangent_0, W * tangent_0)
    w01 = wp.dot(tangent_0, W * tangent_1)
    w11 = wp.dot(tangent_1, W * tangent_1)
    return torsional_rho, _tangent_response_rho(w00, w01, w11, stiffness_scale)


@wp.func
def _contact_angular_conditioning_scales(
    body_id_0: int,
    body_id_1: int,
    n: wp.vec3,
    body_q: wp.array[wp.transform],
    body_inv_mass: wp.array[float],
    body_inv_inertia: wp.array[wp.mat33],
    inv_dt_sq: float,
):
    """Return the pair inertial stiffnesses for torsional and rolling rows.

    Endpoint angular Delassus blocks add to form the pair's relative angular
    mobility. Torsion uses its normal-axis mobility; rolling inverts the
    tangent-plane response to retain directional conditioning.
    """
    W = _contact_body_angular_block(body_id_0, body_q, body_inv_mass, body_inv_inertia) + _contact_body_angular_block(
        body_id_1, body_q, body_inv_mass, body_inv_inertia
    )
    return _contact_angular_conditioning_scales_from_mobility(W, n, inv_dt_sq)


@wp.func
def _body_angular_displacement(
    body_id: int,
    body_q: wp.array[wp.transform],
    body_q_prev: wp.array[wp.transform],
) -> wp.vec3:
    """Return the shortest-path world-space angular displacement from the step baseline."""
    if body_id < 0:
        return wp.vec3(0.0)
    q = wp.transform_get_rotation(body_q[body_id])
    q_prev = wp.transform_get_rotation(body_q_prev[body_id])
    # The vector part and dot product share the scale |q| |q_prev|, which cancels from
    # the angle and axis. Avoid intermediate normalizations for small rotations.
    if wp.dot(q, q_prev) < 0.0:
        q_prev = wp.quat(-q_prev[0], -q_prev[1], -q_prev[2], -q_prev[3])
    # Subtract first so identical orientations give exactly zero.
    difference = wp.mul(q - q_prev, wp.quat(-q_prev[0], -q_prev[1], -q_prev[2], q_prev[3]))
    v = wp.vec3(difference[0], difference[1], difference[2])
    v_length = wp.length(v)
    if v_length == 0.0:
        return wp.vec3(0.0)
    return v * (2.0 * wp.atan2(v_length, wp.dot(q, q_prev)) / v_length)


@wp.func
def _relative_angular_displacement(
    body_id_0: int,
    body_id_1: int,
    body_q: wp.array[wp.transform],
    body_q_prev: wp.array[wp.transform],
) -> wp.vec3:
    """Return body1-minus-body0 world-space angular displacement from the step baseline [rad]."""
    return _body_angular_displacement(body_id_1, body_q, body_q_prev) - _body_angular_displacement(
        body_id_0, body_q, body_q_prev
    )


@wp.func
def _project_angular_friction(
    torque_trial: wp.vec3,
    n: wp.vec3,
    torsional_limit: float,
    rolling_limit: float,
) -> wp.vec3:
    """Project an angular reaction onto separate torsional and rolling Coulomb bounds."""
    torsional_trial = wp.dot(torque_trial, n)
    torsional = n * wp.clamp(torsional_trial, -torsional_limit, torsional_limit)
    rolling = torque_trial - n * torsional_trial
    rolling = _project_coulomb_tangent(rolling, wp.length(rolling), rolling_limit)
    return torsional + rolling


@wp.func
def evaluate_rigid_contact_angular_friction(
    body_id_0: int,
    body_id_1: int,
    body_q: wp.array[wp.transform],
    body_q_prev: wp.array[wp.transform],
    n: wp.vec3,
    normal_load: float,
    mu_torsional: float,
    mu_rolling: float,
    torsional_rho: float,
    rolling_rho: wp.mat22,
    contact_lam_angular: wp.vec3,
):
    """Evaluate the ALM torsional/rolling torque on body1 and its PSD rotational solve metric.

    With ``d`` the rotation of body0 relative to body1 since ``body_q_prev``, torsion clamps
    ``n . lambda + rho_t (n . d)`` to ``mu_t N`` and rolling projects the tangent part of
    ``lambda + R_r d`` onto ``||tau|| <= mu_r N`` in the ``R_r^-1`` metric.
    """
    if normal_load <= 0.0 or (mu_torsional <= 0.0 and mu_rolling <= 0.0):
        return wp.vec3(0.0), wp.mat33(0.0)

    angular_disp = -_relative_angular_displacement(body_id_0, body_id_1, body_q, body_q_prev)

    torsional_limit = mu_torsional * normal_load
    torsional_trial = wp.dot(contact_lam_angular, n) + torsional_rho * wp.dot(angular_disp, n)
    torsional_metric = float(0.0)
    if mu_torsional > 0.0 and torsional_rho > 0.0:
        torsional_metric = torsional_rho
        if wp.abs(torsional_trial) > torsional_limit:
            # Use the full trial state so the metric stays finite as the increment vanishes.
            torsional_metric *= torsional_limit / wp.abs(torsional_trial)

    rolling_torque, rolling_metric = _project_friction_update(
        contact_lam_angular, angular_disp, n, rolling_rho, mu_rolling * normal_load
    )

    torque = n * wp.clamp(torsional_trial, -torsional_limit, torsional_limit) + rolling_torque
    return torque, torsional_metric * wp.outer(n, n) + rolling_metric


@wp.func
def _update_dual_vec3(
    C_vec: wp.vec3,
    C0: wp.vec3,
    alpha: float,
    solve_weight: float,
    material_k: float,
    lam: wp.vec3,
):
    """Update one vec3 dual using finite-material relaxed ascent."""

    C_update = C_vec - alpha * C0
    return _alm_relaxed_ascent(lam, C_update, material_k, solve_weight)


@wp.func
def _update_joint_structural_dual(
    residual: wp.vec3,
    C0: wp.vec3,
    alpha: float,
    rho: wp.array[float],
    material_k: wp.array[float],
    idx: int,
    lam: wp.vec3,
) -> wp.vec3:
    """Update one structural dual using its material stiffness and ALM metric."""
    row_material_k = material_k[idx]
    solve_weight = rho[idx]

    lam_new = _update_dual_vec3(
        residual,
        C0,
        alpha,
        solve_weight,
        row_material_k,
        lam,
    )
    return lam_new


@wp.func
def evaluate_angular_constraint_force_hessian(
    q_wp: wp.quat,
    q_wc: wp.quat,
    kappa_now_vec: wp.vec3,
    J_world: wp.mat33,
    q_wp_prev: wp.quat,
    q_wc_prev: wp.quat,
    is_parent: bool,
    solve_weight: float,
    material_k: float,
    P: wp.mat33,
    lambda_ang: wp.vec3,
    C0_ang: wp.vec3,
    alpha: float,
    damping: float,
    dt: float,
):
    """Projected angular constraint force/Hessian for an angular error ``kappa`` with Jacobian ``J_world``.

    Generic evaluator for non-rod angular constraints. Computes force and
    Hessian in the constrained subspace defined by the orthogonal-complement
    projector P. Angular Dahl friction is rod-only and handled separately, so
    this evaluator carries no friction term.

    C0 stabilization: when alpha > 0 and C0_ang is nonzero, the effective
    kappa is kappa - alpha*C0_ang (initial violation snapshot).

    Special cases by projector:
      - P = I: isotropic (FIXED angular)
      - P = I - a*a^T: revolute (1 free angular axis)
      - arbitrary P: D6 (0-3 free angular axes)

    ``solve_weight`` is ALM ``rho``; ``material_k`` is the finite material stiffness.
    Returns:
        (tau_world, H_aa) -- constraint torque and Hessian in world frame.
    """
    inv_dt = 1.0 / dt

    kappa_stab = kappa_now_vec - alpha * C0_ang
    kappa_perp = P * kappa_stab
    joint_primal_k, lambda_eff = _material_force_terms(solve_weight, material_k, lambda_ang)

    # P_ang is constant for joint angular residuals, so lambda_ang should already
    # be in-basis. Project here too so stale or externally edited state cannot
    # apply force along a free angular DOF.
    f_local = joint_primal_k * kappa_perp + P * lambda_eff
    H_local = joint_primal_k * P

    if damping > 0.0:
        omega_p_world = quat_velocity(q_wp, q_wp_prev, dt)
        omega_c_world = quat_velocity(q_wc, q_wc_prev, dt)

        dkappa_dt_vec = compute_kappa_dot(J_world, omega_p_world, omega_c_world)
        dkappa_perp = P * dkappa_dt_vec
        f_damp_local = damping * dkappa_perp
        f_local = f_local + f_damp_local

        k_damp = damping * inv_dt
        H_local = H_local + k_damp * P

    H_aa = J_world * (H_local * wp.transpose(J_world))

    tau_world = J_world * f_local
    if not is_parent:
        tau_world = -tau_world

    return tau_world, H_aa


@wp.func
def evaluate_rod_bend_twist_force_hessian_z(
    q_wp: wp.quat,
    q_wc: wp.quat,
    kb_rest_local: wp.vec3,
    twist_rest: float,
    q_wp_prev: wp.quat,
    q_wc_prev: wp.quat,
    is_parent: bool,
    K_elastic_diag: wp.vec3,
    C0_force: wp.vec3,
    sigma0: wp.vec3,
    H_history_diag: wp.vec3,
    lambda_projected: wp.vec3,
    K_damp_diag: wp.vec3,
    damping_active: bool,
    dt: float,
):
    """Bend/twist torque and Hessian for SolverVBD local +Z rod joints.

    In the fixed rod material basis, local angular operators are diagonal:
    ``[bend_x, bend_y, twist_z]``. Keep them as vec3 row scales in the hot path
    instead of building dense local matrices.
    """
    inv_dt = 1.0 / dt

    measure = measure_rod_bend_twist_z(q_wp, q_wc)
    kappa_now_vec = assemble_geometric_rod_kappa_z(q_wp, measure.kb_world, measure.twist, kb_rest_local, twist_rest)

    # Bend and twist decouple in the material basis: the angular energy is a sum
    # of independent quadratics in [bend_x, bend_y, twist_z], so elastic stiffness
    # and the history-dependent Hessian are diagonal in rod coordinates.
    # The dense angular block reappears below via J^T diag(H) J.
    f_local = wp.cw_mul(K_elastic_diag, kappa_now_vec) - C0_force + sigma0 + lambda_projected
    H_local_diag = K_elastic_diag + H_history_diag

    if damping_active:
        prev_measure = measure_rod_bend_twist_z(q_wp_prev, q_wc_prev)
        kappa_prev_vec = assemble_geometric_rod_kappa_z(
            q_wp_prev, prev_measure.kb_world, prev_measure.twist, kb_rest_local, twist_rest
        )
        dkappa_dt = rod_bend_twist_delta(kappa_now_vec, kappa_prev_vec) * inv_dt
        f_local = f_local + wp.cw_mul(K_damp_diag, dkappa_dt)
        H_local_diag = H_local_diag + inv_dt * K_damp_diag

    J_body = rod_bend_twist_jacobian_z_from_measure(measure, is_parent)
    # Gauss-Newton self Hessian: J^T diag(H_local_diag) J.
    H_aa = wp.transpose(J_body) * _diag_mul_mat33(H_local_diag, J_body)
    tau_world = -(wp.transpose(J_body) * f_local)

    return tau_world, H_aa, kappa_now_vec, J_body


@wp.func
def _point_force_to_body_torque_and_hessian(r: wp.vec3, force: wp.vec3, H_linear: wp.mat33):
    """Convert a linear force/Hessian applied at body-relative offset ``r`` into body torque and angular Hessian blocks.

    Shared by joint linear constraints, particle-body attachments, and body-particle contacts:
    any force applied at a point offset by ``r`` from the body's center of mass produces a torque
    ``r x force`` and rotates the linear Hessian block into angular-linear/angular-angular blocks
    via the skew matrix of ``r``.
    """
    rx = wp.skew(r)
    torque = wp.cross(r, force)
    H_al = rx * H_linear
    H_aa = wp.transpose(rx) * H_linear * rx
    return torque, H_al, H_aa


@wp.func
def evaluate_linear_constraint_force_hessian(
    X_wp: wp.transform,
    X_wc: wp.transform,
    X_wp_prev: wp.transform,
    X_wc_prev: wp.transform,
    parent_pose: wp.transform,
    child_pose: wp.transform,
    parent_com: wp.vec3,
    child_com: wp.vec3,
    is_parent: bool,
    solve_weight: float,
    material_k: float,
    P: wp.mat33,
    lambda_lin: wp.vec3,
    C0_lin: wp.vec3,
    alpha: float,
    damping: float,
    dt: float,
):
    """Projected linear constraint force/Hessian for anchor coincidence.

    Generic evaluator for non-rod linear constraints. Computes C = x_c - x_p,
    projects with P, and returns force/Hessian in world frame.

    C0 stabilization: when alpha > 0 and C0_lin is nonzero, the effective
    constraint violation is C - alpha*C0 (initial violation snapshot).

    Special cases by projector:
      - P = I: isotropic (BALL, FIXED linear, REVOLUTE linear)
      - P = I - a*a^T: prismatic (1 free linear axis)
      - arbitrary P: D6 (0-3 free linear axes)

    ``solve_weight`` is ALM ``rho``; ``material_k`` is the finite material stiffness.

    Returns:
      - force (wp.vec3): Linear force (world)
      - torque (wp.vec3): Angular torque (world)
      - H_ll (wp.mat33): Linear-linear block
      - H_al (wp.mat33): Angular-linear block
      - H_aa (wp.mat33): Angular-angular block
    """
    x_p = wp.transform_get_translation(X_wp)
    x_c = wp.transform_get_translation(X_wc)

    if is_parent:
        com_w = wp.transform_point(parent_pose, parent_com)
        r = x_p - com_w
    else:
        com_w = wp.transform_point(child_pose, child_com)
        r = x_c - com_w

    C_vec = x_c - x_p
    C_stab = C_vec - alpha * C0_lin
    C_perp = P * C_stab
    joint_primal_k, lambda_eff = _material_force_terms(solve_weight, material_k, lambda_lin)

    # P_lin rotates per call -> must re-project lambda_lin (see build_joint_projectors).
    f_attachment = joint_primal_k * C_perp + P * lambda_eff

    K_eff = joint_primal_k * P
    if damping > 0.0:
        inv_dt = 1.0 / dt

        x_p_prev = wp.transform_get_translation(X_wp_prev)
        x_c_prev = wp.transform_get_translation(X_wc_prev)
        C_vec_prev = x_c_prev - x_p_prev
        dC_dt_perp = P * ((C_vec - C_vec_prev) * inv_dt)
        f_attachment = f_attachment + damping * dC_dt_perp
        K_eff = K_eff + (damping * inv_dt) * P

    H_ll = K_eff
    force = f_attachment if is_parent else -f_attachment
    torque, H_al, H_aa = _point_force_to_body_torque_and_hessian(r, force, K_eff)

    return force, torque, H_ll, H_al, H_aa


@wp.func
def evaluate_body_particle_attachment_particle_force_hessian(
    particle_pos: wp.vec3,
    particle_pos_prev: wp.vec3,
    body_pose: wp.transform,
    body_pose_prev: wp.transform,
    body_point: wp.vec3,
    rho: float,
    stiffness: float,
    damping: float,
    attachment_lambda: wp.vec3,
    dt: float,
):
    """Evaluate the particle-side compliant-ALM force and Hessian of an attachment.

    Infinite ``stiffness`` is the hard limit of the same row; its damping is ignored.
    """
    anchor = wp.transform_point(body_pose, body_point)
    anchor_prev = wp.transform_point(body_pose_prev, body_point)

    C = particle_pos - anchor
    C_prev = particle_pos_prev - anchor_prev
    k_eff, lambda_eff = _material_force_terms(rho, stiffness, attachment_lambda)
    force_body = k_eff * C + lambda_eff
    hessian = k_eff * wp.identity(3, float)
    if damping > 0.0 and not wp.isinf(stiffness):
        inv_dt = 1.0 / dt
        force_body = force_body + damping * (C - C_prev) * inv_dt
        hessian = hessian + (damping * inv_dt) * wp.identity(3, float)

    return -force_body, hessian


@wp.kernel
def update_duals_particle_body_attachments(
    attachment_body: wp.array[int],
    attachment_particle: wp.array[int],
    attachment_body_point: wp.array[wp.vec3],
    attachment_stiffness: wp.array[float],
    attachment_enabled: wp.array[bool],
    particle_q: wp.array[wp.vec3],
    body_q: wp.array[wp.transform],
    rho: wp.array[float],
    attachment_lambda: wp.array[wp.vec3],
):
    """Advance attachment multipliers after both primal blocks of an iteration."""
    i = wp.tid()
    if not attachment_enabled[i]:
        return
    anchor = wp.transform_point(body_q[attachment_body[i]], attachment_body_point[i])
    C = particle_q[attachment_particle[i]] - anchor
    attachment_lambda[i] = _alm_relaxed_ascent(attachment_lambda[i], C, attachment_stiffness[i], rho[i])


@wp.kernel
def reset_particle_body_attachment_state(
    world_mask: wp.array[wp.bool],
    reset_all: bool,
    world_count: int,
    attachment_world: wp.array[int],
    attachment_lambda: wp.array[wp.vec3],
):
    """Clear selected worlds' retained attachment multipliers."""
    i = wp.tid()
    if _reset_world_selected(attachment_world[i], world_mask, reset_all, world_count):
        attachment_lambda[i] = wp.vec3(0.0)


@wp.func
def evaluate_rod_stretch_shear_force_hessian(
    X_wp: wp.transform,
    X_wc: wp.transform,
    X_wp_prev: wp.transform,
    X_wc_prev: wp.transform,
    parent_pose: wp.transform,
    child_pose: wp.transform,
    parent_com: wp.vec3,
    child_com: wp.vec3,
    is_parent: bool,
    k_diag: wp.vec3,
    C0_force_local: wp.vec3,
    lambda_local: wp.vec3,
    kd_diag: wp.vec3,
    damping_active: bool,
    dt: float,
    visco_gain: float = 0.0,
    visco_center: float = 0.0,
    visco_center_force: float = 0.0,
):
    """Rod-joint stretch/shear anchor force, torque, and PSD Gauss-Newton self-Hessian.

    All inputs are parent-material: residual ``u = R_p^T (x_c - x_p) =
    [shear_x, shear_y, stretch_z]``, diagonal ``k_diag = (k_shear, k_shear,
    k_stretch)`` / ``kd_diag``, and local ``C0_force_local`` / ``lambda_local``.
    Elastic and AL are energy gradients, damping is dissipative in ``u``, and both
    bodies react at the shared child anchor, so the net internal wrench is zero.
    """
    x_p = wp.transform_get_translation(X_wp)
    x_c = wp.transform_get_translation(X_wc)
    q_wp = wp.transform_get_rotation(X_wp)

    if is_parent:
        com_w = wp.transform_point(parent_pose, parent_com)
    else:
        com_w = wp.transform_point(child_pose, child_com)
    r = x_c - com_w

    C_vec = x_c - x_p
    u = wp.quat_rotate_inv(q_wp, C_vec)
    psi = wp.cw_mul(k_diag, u) - C0_force_local + lambda_local

    k_s = k_diag[0]
    k_z = k_diag[2]
    # Split off the frame-invariant elastic term before adding smaller material tangents.
    # Subtracting it from the rounded total can erase damping or relaxation on the parent arm.
    k_iso = wp.min(k_s, k_z) if is_parent else 0.0
    h_s = k_s - k_iso
    h_z = k_z - k_iso
    if visco_gain > 0.0:
        psi[2] += visco_center_force + visco_gain * (u[2] - visco_center)
        h_z += visco_gain
    if damping_active:
        inv_dt = 1.0 / dt
        x_p_prev = wp.transform_get_translation(X_wp_prev)
        x_c_prev = wp.transform_get_translation(X_wc_prev)
        u_prev = wp.quat_rotate_inv(wp.transform_get_rotation(X_wp_prev), x_c_prev - x_p_prev)
        psi = psi + wp.cw_mul(kd_diag, (u - u_prev) * inv_dt)
        h_s = h_s + kd_diag[0] * inv_dt
        h_z = h_z + kd_diag[2] * inv_dt

    f_world = wp.quat_rotate(q_wp, psi)
    force = f_world if is_parent else -f_world

    t = quat_rotate_local_z(q_wp)
    identity = wp.identity(3, float)
    axial = wp.outer(t, t)
    # Add the stiffness difference in the stiffer subspace to reduce cancellation.
    stiff_projector = wp.where(h_z >= h_s, axial, identity - axial)
    K_material = wp.min(h_s, h_z) * identity + wp.abs(h_z - h_s) * stiff_projector
    H_ll = K_material
    if is_parent:
        # Only isotropic elasticity uses the parent anchor. Frozen references use the material arm.
        H_ll = K_material + k_iso * identity
        r_elastic = x_p - com_w
        rx_material = wp.skew(r)
        H_al = k_iso * wp.skew(r_elastic) + rx_material * K_material
        H_aa = k_iso * (wp.length_sq(r_elastic) * identity - wp.outer(r_elastic, r_elastic))
        H_aa = H_aa + wp.transpose(rx_material) * K_material * rx_material
    else:
        rx = wp.skew(r)
        H_al = rx * K_material
        H_aa = wp.transpose(rx) * K_material * rx

    torque = wp.cross(r, force)
    return force, torque, H_ll, H_al, H_aa


# ---------------------------------
# Data structures
# ---------------------------------


@wp.struct
class RigidForceElementAdjacencyInfo:
    r"""
    Stores adjacency information for rigid bodies and constrained joints using CSR (Compressed Sparse Row) format.

    FREE joints are excluded; disabled constraints are retained because they can be enabled between steps.

    - body_adj_joints: Flattened array of joint IDs. Size is sum over all bodies of N_i, where N_i is the
      number of constrained joints connected to body i.

    - body_adj_joints_offsets: Offset array indicating where each body's joint list starts.
      Size is |B|+1 (number of bodies + 1).
      The number of joints adjacent to body i is: body_adj_joints_offsets[i+1] - body_adj_joints_offsets[i]
    """

    # Rigid body joint adjacency
    body_adj_joints: wp.array[wp.int32]
    body_adj_joints_offsets: wp.array[wp.int32]


@wp.func
def get_body_num_adjacent_joints(adjacency: RigidForceElementAdjacencyInfo, body: wp.int32):
    """Number of joints adjacent to the given body from CSR offsets."""
    return adjacency.body_adj_joints_offsets[body + 1] - adjacency.body_adj_joints_offsets[body]


@wp.func
def get_body_adjacent_joint_id(adjacency: RigidForceElementAdjacencyInfo, body: wp.int32, joint: wp.int32):
    """Joint id at local index `joint` within the body's CSR-adjacent joint list."""
    offset = adjacency.body_adj_joints_offsets[body]
    return adjacency.body_adj_joints[offset + joint]


@wp.func
def _evaluate_rigid_contact_for_body(
    is_body_a: bool,
    body_a_index: int,
    body_b_index: int,
    body_q_prev: wp.array[wp.transform],
    body_com_own: wp.vec3,
    cp_a_local: wp.vec3,
    cp_b_local: wp.vec3,
    surface_velocity: wp.vec3,
    offset_a_local: wp.vec3,
    offset_b_local: wp.vec3,
    contact_normal: wp.vec3,
    normal_primal_k: float,
    f_n: float,
    lam_n: float,
    contact_lam: wp.vec3,
    contact_tangent_rho: wp.mat22,
    friction_mu: float,
    dt: float,
    friction_c0: wp.vec3,
    X_wa: wp.transform,
    X_wb: wp.transform,
):
    """Evaluate normal/sliding contact force, torque, and 3x3 Hessian blocks for one body of an active contact.

    The caller supplies the active normal row and adds torsional/rolling friction separately.
    ``f_n`` is the total compressive reaction used for the normal force and Coulomb limit.
    The body solve evaluates its own body; force export evaluates body 0.

    Returns:
        5-tuple: (force, torque, H_ll, H_al, H_aa) on body a if ``is_body_a`` else on body b.
    """
    X_own = X_wa if is_body_a else X_wb
    x_com_own = wp.transform_point(X_own, body_com_own)
    x_s_own_now = wp.transform_point(X_own, cp_a_local if is_body_a else cp_b_local)
    r_s = x_s_own_now - x_com_own

    # Normal block at the geometric contact point.
    n_outer = wp.outer(contact_normal, contact_normal)
    f_n_vec = contact_normal * f_n
    K_n = normal_primal_k * n_outer

    r_s_skew = wp.skew(r_s)
    r_s_skew_T = wp.transpose(r_s_skew)
    h_al = -(r_s_skew_T * K_n)
    h_aa = r_s_skew_T * K_n * r_s_skew

    # Tangential friction block, applied at the surface-anchor lever.
    f_t_vec = wp.vec3(0.0)
    K_t = wp.mat33(0.0)
    r_c = wp.vec3(0.0)
    if friction_mu > 0.0 and f_n > 0.0:
        X_wa_prev = body_q_prev[body_a_index] if body_a_index >= 0 else wp.transform_identity()
        X_wb_prev = body_q_prev[body_b_index] if body_b_index >= 0 else wp.transform_identity()
        x_c_a_now = contact_surface_point(X_wa, cp_a_local, offset_a_local)
        x_c_b_now = contact_surface_point(X_wb, cp_b_local, offset_b_local)
        x_c_a_prev = contact_surface_point(X_wa_prev, cp_a_local, offset_a_local)
        x_c_b_prev = contact_surface_point(X_wb_prev, cp_b_local, offset_b_local)
        # Tangential slip from the surface anchor (required for finite-radius friction).
        # Subtract each anchor separately to preserve small slip far from the origin.
        v_rel_t = ((x_c_b_now - x_c_b_prev) - (x_c_a_now - x_c_a_prev)) / dt + surface_velocity
        v_t = v_rel_t - contact_normal * wp.dot(contact_normal, v_rel_t)
        tangential_disp = -(v_t * dt)
        # Coulomb projection of rho_t*(disp + friction_c0) + lambda_t.
        # friction_c0 is (1-alpha)*C0_t from the caller.
        lam_t = contact_lam - contact_normal * lam_n
        cone_limit = friction_mu * f_n
        f_t_vec, K_t = _project_friction_update(
            lam_t, tangential_disp + friction_c0, contact_normal, contact_tangent_rho, cone_limit
        )
        r_c = (x_c_a_now if is_body_a else x_c_b_now) - x_com_own
        r_c_skew = wp.skew(r_c)
        r_c_skew_T = wp.transpose(r_c_skew)
        h_al -= r_c_skew_T * K_t
        h_aa += r_c_skew_T * K_t * r_c_skew

    f_total = f_n_vec + f_t_vec
    K_total = K_n + K_t

    force_own = -f_total if is_body_a else f_total
    f_n_own = -f_n_vec if is_body_a else f_n_vec
    f_t_own = -f_t_vec if is_body_a else f_t_vec
    torque_own = wp.cross(r_s, f_n_own) + wp.cross(r_c, f_t_own)

    return force_own, torque_own, K_total, h_al, h_aa


@wp.func
def _evaluate_contact_normal_row(
    start_compression: float,
    normal_bias: float,
    penetration_depth: float,
    raw_penetration_depth: float,
    normal_solve_weight: float,
    contact_material_ke: float,
    contact_kd: float,
    lambda_normal: float,
    dt: float,
    stabilize_normal: bool = False,
):
    """Evaluate the normal reaction and primal metric, including closing damping on finite-stiffness rows.

    The reaction also bounds Coulomb friction. Hard recovery rows use the undamped normal law.

    Returns:
        (active, normal force, primal stiffness), all zero for an inactive row.
    """
    # Match the dual update even for sub-nanometer strokes at first touch.
    if raw_penetration_depth <= 0.0 and lambda_normal <= 0.0:
        return False, 0.0, 0.0

    normal_primal_k, lam_n_eff = _material_force_terms(normal_solve_weight, contact_material_ke, lambda_normal)
    damped = contact_kd > 0.0 and not wp.isinf(contact_material_ke)
    geometric_loading = (
        damped and stabilize_normal and start_compression < normal_bias and raw_penetration_depth > start_compression
    )
    if normal_primal_k <= 0.0 or (penetration_depth <= 0.0 and lam_n_eff <= 0.0 and not geometric_loading):
        return False, 0.0, 0.0

    f_n = float(0.0)
    if damped:
        activation_penetration, increment = _contact_damping_activation(
            start_compression, normal_bias, raw_penetration_depth
        )
        # The row's whole reaction, spring and closing damper together, also bounds Coulomb friction.
        f_n, _elastic_force, normal_primal_k = _contact_damped_normal_response(
            penetration_depth,
            activation_penetration,
            contact_material_ke,
            contact_kd,
            normal_solve_weight,
            lambda_normal,
            dt,
            increment,
        )
    else:
        f_n = wp.max(normal_primal_k * penetration_depth + lam_n_eff, 0.0)
    # Release the Hessian so separated contacts do not resist free motion.
    if f_n <= 0.0:
        return False, 0.0, 0.0

    return True, f_n, normal_primal_k


@wp.func
def _evaluate_rigid_soft_contact_force_norm(
    distance: float,
    collision_radius: float,
    k: float,
    use_log_barrier: bool,
):
    """Return ``dE/dd`` and ``d2E/dd2`` for rigid-soft normal contact.

    The log-barrier branch intentionally matches
    ``particle_vbd_kernels.evaluate_self_contact_force_norm``.  A zero contact
    radius cannot define its positive-distance barrier interval, so it retains
    the quadratic penalty law.  ``d_min`` follows ``tau`` for radii below 20 um
    so the barrier interval never empties and the law stays C1 (C2 energy).
    """
    penetration_depth = collision_radius - distance
    if not use_log_barrier or collision_radius <= 0.0:
        return -k * penetration_depth, k

    tau = collision_radius * 0.5
    d_min = wp.min(1.0e-5, 0.5 * tau)
    if tau > distance > d_min:
        k2 = tau * tau * k
        return -k2 / distance, k2 / (distance * distance)
    elif distance <= d_min:
        k2 = tau * tau * k
        d_min_sq = d_min * d_min
        return k2 * (distance - 2.0 * d_min) / d_min_sq, k2 / d_min_sq
    else:
        return -k * penetration_depth, k


@wp.func
def _compute_body_particle_contact_force(
    distance: float,
    collision_radius: float,
    n: wp.vec3,
    relative_translation: wp.vec3,
    ke: float,
    kd: float,
    mu: float,
    friction_epsilon: float,
    dt: float,
    use_log_barrier: bool,
):
    """Pure force law for body-particle contacts: normal elasticity + damping + friction.

    All geometry and kinematics (distance, contact radius, normal, relative displacement) are
    resolved by the caller.  This function only computes the contact force and
    Hessian from those scalar/vector inputs. Damping acts only while the gap closes, and only over
    the penetration gained in this step: a contact separated at the step start is damped from the
    moment it touches, not over the free flight before it.
    """
    dE_dD, d2E_dDdD = _evaluate_rigid_soft_contact_force_norm(distance, collision_radius, ke, use_log_barrier)
    f_n = -dE_dD
    force = n * f_n
    hessian = d2E_dDdD * wp.outer(n, n)

    closing_travel = -wp.dot(n, relative_translation)
    damping_stroke = wp.max(0.0, wp.min(closing_travel, collision_radius - distance))
    if damping_stroke > 0.0:
        damping_hessian = (kd / dt) * wp.outer(n, n)
        hessian = hessian + damping_hessian
        force = force + (kd / dt) * damping_stroke * n

    eps_u = friction_epsilon * dt
    friction_force, friction_hessian = compute_projected_isotropic_friction(mu, f_n, n, relative_translation, eps_u)
    force = force + friction_force
    hessian = hessian + friction_hessian

    return force, hessian


@wp.func
def _eval_body_particle_contact(
    particle_index: int,
    particle_pos: wp.vec3,
    particle_prev_pos: wp.vec3,
    contact_index: int,
    body_particle_contact_ke: float,
    body_particle_contact_kd: float,
    friction_mu: float,
    friction_epsilon: float,
    particle_radius: wp.array[float],
    shape_body: wp.array[wp.int32],
    body_q: wp.array[wp.transform],
    body_q_prev: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_com: wp.array[wp.vec3],
    contact_shape: wp.array[int],
    contact_body_pos: wp.array[wp.vec3],
    contact_body_vel: wp.array[wp.vec3],
    contact_normal: wp.array[wp.vec3],
    shape_margin: wp.array[float],
    dt: float,
    use_log_barrier: bool,
):
    """Particle-rigid contact force/Hessian - resolves geometry from arrays then
    delegates to ``_compute_body_particle_contact_force``.

    Prefer calling ``_compute_body_particle_contact_force`` directly when the
    caller already has the contact geometry and relative displacement.
    """
    shape_index = contact_shape[contact_index]
    body_index = shape_body[shape_index]

    X_wb = wp.transform_identity()
    X_com = wp.vec3()
    if body_index >= 0:
        X_wb = body_q[body_index]
        X_com = body_com[body_index]

    bx = wp.transform_point(X_wb, contact_body_pos[contact_index])
    n = contact_normal[contact_index]

    margin = shape_margin[shape_index] if shape_margin.shape[0] > 0 else 0.0
    distance = wp.dot(n, particle_pos - bx)
    collision_radius = particle_radius[particle_index] + margin
    penetration_depth = collision_radius - distance
    if penetration_depth > 0.0:
        dx = particle_pos - particle_prev_pos

        if body_q_prev:
            X_wb_prev = wp.transform_identity()
            if body_index >= 0:
                X_wb_prev = body_q_prev[body_index]
            bx_prev = wp.transform_point(X_wb_prev, contact_body_pos[contact_index])
            bv = (bx - bx_prev) / dt + wp.transform_vector(X_wb, contact_body_vel[contact_index])
        else:
            r = bx - wp.transform_point(X_wb, X_com)
            body_v_s = wp.spatial_vector()
            if body_index >= 0:
                body_v_s = body_qd[body_index]
            body_w = wp.spatial_bottom(body_v_s)
            body_v = wp.spatial_top(body_v_s)
            bv = body_v + wp.cross(body_w, r) + wp.transform_vector(X_wb, contact_body_vel[contact_index])

        relative_translation = dx - bv * dt

        return _compute_body_particle_contact_force(
            distance,
            collision_radius,
            n,
            relative_translation,
            body_particle_contact_ke,
            body_particle_contact_kd,
            friction_mu,
            friction_epsilon,
            dt,
            use_log_barrier,
        )
    else:
        return wp.vec3(0.0), wp.mat33(0.0)


@wp.func
def _eval_soft_ef_contact(
    contact_index: int,
    corners: wp.vec3i,
    bary: wp.vec3,
    pos: wp.array[wp.vec3],
    pos_prev: wp.array[wp.vec3],
    particle_radius: wp.array[float],
    contact_ke: float,
    contact_kd: float,
    contact_mu: float,
    friction_epsilon: float,
    shape_body: wp.array[int],
    body_q: wp.array[wp.transform],
    body_q_prev: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_com: wp.array[wp.vec3],
    contact_shape: wp.array[int],
    contact_body_pos: wp.array[wp.vec3],
    contact_body_vel: wp.array[wp.vec3],
    contact_normal: wp.array[wp.vec3],
    shape_margin: wp.array[float],
    dt: float,
    use_log_barrier: bool,
):
    """Soft-contact force/Hessian at a barycentric contact point over a record's soft particles.

    The contact point is ``x = sum_i bary[i] * pos[corners[i]]`` over the -1-padded ``corners``:
    a particle record ``(p, -1, -1)`` with ``bary = (1, 0, 0)`` reduces to the single-vertex
    particle-vs-surface case, an edge ``(v0, v1, -1)`` uses two corners, a face all three. Geometry
    and body kinematics are resolved as in :func:`_eval_body_particle_contact`, then the shared force
    law :func:`_compute_body_particle_contact_force` is applied. Returns the contact force and Hessian
    *at the contact point* (the caller distributes them by barycentric weight) and the world-space
    rigid contact point ``bx`` for the body-side reaction. Force/Hessian are zero without penetration.
    """
    v0 = corners[0]  # corner 0 is always valid; corners 1/2 are -1 for edge/particle records
    c1 = corners[1]
    c2 = corners[2]

    x = bary[0] * pos[v0]
    x_prev = bary[0] * pos_prev[v0]
    radius = particle_radius[v0]
    if c1 >= 0:
        x += bary[1] * pos[c1]
        x_prev += bary[1] * pos_prev[c1]
        radius = wp.max(radius, particle_radius[c1])
    if c2 >= 0:
        x += bary[2] * pos[c2]
        x_prev += bary[2] * pos_prev[c2]
        radius = wp.max(radius, particle_radius[c2])

    shape_index = contact_shape[contact_index]
    body_index = shape_body[shape_index]

    X_wb = wp.transform_identity()
    X_com = wp.vec3()
    if body_index >= 0:
        X_wb = body_q[body_index]
        X_com = body_com[body_index]

    bx = wp.transform_point(X_wb, contact_body_pos[contact_index])
    n = contact_normal[contact_index]

    # per-shape contact margin (#2994), applied the same way as the particle-vs-surface path
    margin = shape_margin[shape_index] if shape_margin.shape[0] > 0 else 0.0

    force = wp.vec3(0.0)
    hessian = wp.mat33(0.0)

    distance = wp.dot(n, x - bx)
    collision_radius = radius + margin
    penetration_depth = collision_radius - distance
    if penetration_depth > 0.0:
        dx = x - x_prev

        if body_q_prev:
            X_wb_prev = wp.transform_identity()
            if body_index >= 0:
                X_wb_prev = body_q_prev[body_index]
            bx_prev = wp.transform_point(X_wb_prev, contact_body_pos[contact_index])
            bv = (bx - bx_prev) / dt + wp.transform_vector(X_wb, contact_body_vel[contact_index])
        else:
            r = bx - wp.transform_point(X_wb, X_com)
            body_v_s = wp.spatial_vector()
            if body_index >= 0:
                body_v_s = body_qd[body_index]
            body_w = wp.spatial_bottom(body_v_s)
            body_v = wp.spatial_top(body_v_s)
            bv = body_v + wp.cross(body_w, r) + wp.transform_vector(X_wb, contact_body_vel[contact_index])

        relative_translation = dx - bv * dt

        # Use the same pre-mixed material as the particle path.
        force, hessian = _compute_body_particle_contact_force(
            distance,
            collision_radius,
            n,
            relative_translation,
            contact_ke,
            contact_kd,
            contact_mu,
            friction_epsilon,
            dt,
            use_log_barrier,
        )

    return force, hessian, bx


@wp.func
def evaluate_body_particle_contact(
    particle_index: int,
    particle_pos: wp.vec3,
    particle_prev_pos: wp.vec3,
    contact_index: int,
    body_particle_contact_ke: float,
    body_particle_contact_kd: float,
    friction_mu: float,
    friction_epsilon: float,
    particle_radius: wp.array[float],
    shape_material_mu: wp.array[float],
    shape_body: wp.array[int],
    body_q: wp.array[wp.transform],
    body_q_prev: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_com: wp.array[wp.vec3],
    contact_shape: wp.array[int],
    contact_body_pos: wp.array[wp.vec3],
    contact_body_vel: wp.array[wp.vec3],
    contact_normal: wp.array[wp.vec3],
    shape_margin: wp.array[float],
    dt: float,
):
    """Particle-rigid contact force/Hessian with per-shape mu mixing.

    VBD rigid-side uses ``_eval_body_particle_contact`` directly (mu is
    pre-averaged per contact).  This wrapper is kept for other solvers
    that pass raw mu and need per-shape mixing. It keeps the quadratic
    normal law and one-sided (closing only) damping.
    """
    shape_index = contact_shape[contact_index]
    mixed_mu = wp.sqrt(friction_mu * shape_material_mu[shape_index])
    return _eval_body_particle_contact(
        particle_index,
        particle_pos,
        particle_prev_pos,
        contact_index,
        body_particle_contact_ke,
        body_particle_contact_kd,
        mixed_mu,
        friction_epsilon,
        particle_radius,
        shape_body,
        body_q,
        body_q_prev,
        body_qd,
        body_com,
        contact_shape,
        contact_body_pos,
        contact_body_vel,
        contact_normal,
        shape_margin,
        dt,
        False,
    )


@wp.func
def compute_projected_isotropic_friction(
    friction_mu: float,
    normal_load: float,
    n_hat: wp.vec3,
    slip_u: wp.vec3,
    eps_u: float,
) -> tuple[wp.vec3, wp.mat33]:
    """Isotropic Coulomb friction in world frame using projector P = I - n n^T.

    Regularization: if ||u_t|| <= eps_u, uses a linear ramp; otherwise 1/||u_t||.

    Args:
        friction_mu: Coulomb friction coefficient (>= 0).
        normal_load: Normal load magnitude (>= 0).
        n_hat: Unit contact normal (world frame).
        slip_u: Tangential slip displacement over dt (world frame).
        eps_u: Smoothing distance (same units as slip_u, > 0).

    Returns:
        tuple[wp.vec3, wp.mat33]: (force, Hessian) in world frame.
    """
    # Tangential slip in the contact tangent plane without forming P: u_t = u - n * (n dot u)
    dot_nu = wp.dot(n_hat, slip_u)
    u_t = slip_u - n_hat * dot_nu
    u_norm = wp.length(u_t)

    if u_norm > 0.0:
        # Factor common scalar; force aligned with u_t, Hessian proportional to projector
        scale = friction_mu * normal_load * _regularized_coulomb_scale(u_norm, eps_u)
        f = -(scale * u_t)
        K = scale * (wp.identity(3, float) - wp.outer(n_hat, n_hat))
    else:
        f = wp.vec3(0.0)
        K = wp.mat33(0.0)

    return f, K


@wp.func
def _resolve_active_drive_row(
    q: float,
    target_pos: float,
    lim_lower: float,
    lim_upper: float,
    has_drive: bool,
    has_limits: bool,
):
    """Clamp the drive target so it never fights the separate limit row."""

    if not has_drive:
        return _DRIVE_LIMIT_MODE_NONE, 0.0

    drive_target = target_pos
    if has_limits:
        drive_target = wp.clamp(target_pos, lim_lower, lim_upper)
    return _DRIVE_LIMIT_MODE_DRIVE, q - drive_target


@wp.func
def _nearest_limit_bound(q: float, lim_lower: float, lim_upper: float, has_limits: bool):
    """Pick the nearer finite bound for the limit residual (not the violated one).

    Violation-gated selection chatters at a resting bound where gap is zero but
    the multiplier is nonzero. Proximity keeps the bound stable through that
    fixed point.
    """
    if not has_limits:
        return _DRIVE_LIMIT_MODE_NONE
    if lim_lower <= -MAXVAL:
        return _DRIVE_LIMIT_MODE_LIMIT_UPPER
    if lim_upper >= MAXVAL:
        return _DRIVE_LIMIT_MODE_LIMIT_LOWER
    if q - lim_lower <= lim_upper - q:
        return _DRIVE_LIMIT_MODE_LIMIT_LOWER
    return _DRIVE_LIMIT_MODE_LIMIT_UPPER


@wp.func
def _limit_signed_gap(q: float, lim_lower: float, lim_upper: float, bound: int):
    """Return ``q - bound`` for the selected limit, or zero if none."""
    if bound == _DRIVE_LIMIT_MODE_LIMIT_LOWER:
        return q - lim_lower
    if bound == _DRIVE_LIMIT_MODE_LIMIT_UPPER:
        return q - lim_upper
    return 0.0


@wp.func
def _spring_damper_step(error: float, rate_error: float, material_k: float, material_d: float, inv_dt: float):
    """Return ``(e_row, K + D/dt)`` so ``K*e + D*rate = (K + D/dt)*e_row``."""
    step_k = material_k + material_d * inv_dt
    if step_k <= 0.0:
        return 0.0, 0.0
    return (material_k * error + material_d * rate_error) / step_k, step_k


@wp.func
def _evaluate_drive_axis(
    error: float,
    rate: float,
    target_rate: float,
    active_mode: int,
    drive_k: float,
    drive_d: float,
    axis_support: float,
    drive_lambda: float,
    inv_dt: float,
):
    """Compliant ALM bilateral drive force/Hessian."""
    if active_mode != _DRIVE_LIMIT_MODE_DRIVE or axis_support <= 0.0:
        return 0.0, 0.0
    row_error, row_k = _spring_damper_step(error, rate - target_rate, drive_k, drive_d, inv_dt)
    if row_k <= 0.0:
        return 0.0, 0.0
    rho = _drive_auto_rho(axis_support, row_k)
    s, k_eff, _a = _compliant_alm_coefficients(row_k, rho)
    return k_eff * row_error + s * drive_lambda, k_eff


@wp.func
def _update_drive_lambda(
    error: float,
    rate: float,
    target_rate: float,
    active_mode: int,
    drive_k: float,
    drive_d: float,
    axis_support: float,
    drive_lambda: float,
    inv_dt: float,
):
    """Advance a compliant bilateral drive dual.

    Inactive rows clear the multiplier; bilateral drives require no sign projection.
    """
    if active_mode != _DRIVE_LIMIT_MODE_DRIVE or axis_support <= 0.0:
        return 0.0
    row_error, row_k = _spring_damper_step(error, rate - target_rate, drive_k, drive_d, inv_dt)
    if row_k <= 0.0:
        return 0.0
    return _alm_relaxed_ascent(drive_lambda, row_error, row_k, _drive_auto_rho(axis_support, row_k))


@wp.func
def _evaluate_limit_axis(
    q: float,
    lim_lower: float,
    lim_upper: float,
    has_limits: bool,
    limit_k: float,
    limit_d: float,
    rate: float,
    axis_support: float,
    structural_ke: float,
    limit_lambda: float,
    inv_dt: float,
):
    """Evaluate a compliant unilateral limit alongside the independent drive row.

    Keep only forces directed into the selected bound, allowing a resting limit
    to retain its multiplier while releasing forces directed away.
    """
    bound = _nearest_limit_bound(q, lim_lower, lim_upper, has_limits)
    if bound == _DRIVE_LIMIT_MODE_NONE or limit_k <= 0.0 or axis_support <= 0.0:
        return 0.0, 0.0
    gap = _limit_signed_gap(q, lim_lower, lim_upper, bound)
    row_error, row_k = _spring_damper_step(gap, rate, limit_k, limit_d, inv_dt)
    rho = _limit_auto_rho(axis_support, row_k, structural_ke)
    s, k_eff, _a = _compliant_alm_coefficients(row_k, rho)
    force = k_eff * row_error + s * limit_lambda
    if bound == _DRIVE_LIMIT_MODE_LIMIT_LOWER and force >= 0.0:
        return 0.0, 0.0
    if bound == _DRIVE_LIMIT_MODE_LIMIT_UPPER and force <= 0.0:
        return 0.0, 0.0
    return force, k_eff


@wp.func
def _update_limit_lambda(
    q: float,
    lim_lower: float,
    lim_upper: float,
    has_limits: bool,
    limit_k: float,
    limit_d: float,
    rate: float,
    axis_support: float,
    limit_lambda: float,
    inv_dt: float,
):
    """Advance the compliant unilateral limit multiplier independently of the drive.

    Nearest-bound selection preserves resting reactions. Sign projection keeps
    lower multipliers nonpositive and upper multipliers nonnegative, clearing
    stale state after a bound switch. The ascent steps at the row's inertial
    support rather than the stronger force metric of :func:`_limit_auto_rho`:
    a larger step taken from an unconverged violation can push the next body
    solve back inside the limit, so the active set alternates between sweeps.
    """
    bound = _nearest_limit_bound(q, lim_lower, lim_upper, has_limits)
    if bound == _DRIVE_LIMIT_MODE_NONE or limit_k <= 0.0 or axis_support <= 0.0:
        return 0.0
    gap = _limit_signed_gap(q, lim_lower, lim_upper, bound)
    row_error, row_k = _spring_damper_step(gap, rate, limit_k, limit_d, inv_dt)
    lambda_new = _alm_relaxed_ascent(limit_lambda, row_error, row_k, axis_support)
    if bound == _DRIVE_LIMIT_MODE_LIMIT_LOWER:
        return wp.min(lambda_new, 0.0)
    return wp.max(lambda_new, 0.0)


# Drive/limit row predicates shared by support seeding, force, and dual paths.
@wp.func
def _drive_row_applies_force(drive_ke: float, drive_kd: float):
    """Return whether authored drive coefficients activate force and multiplier updates.

    A pure damper (zero stiffness, nonzero damping) is a valid authored drive,
    so damping alone activates the row.
    """
    return drive_ke > 0.0 or drive_kd > 0.0


@wp.func
def _limit_row_exists(limit_ke: float, lower: float, upper: float):
    """Whether an authored limit row exists (stiffness and a finite bound)."""
    return limit_ke > 0.0 and (lower > -MAXVAL or upper < MAXVAL)


@wp.func
def _drive_limit_needs_support(
    dof: int,
    joint_target_ke: wp.array[float],
    joint_target_kd: wp.array[float],
    joint_limit_lower: wp.array[float],
    joint_limit_upper: wp.array[float],
    joint_limit_ke: wp.array[float],
):
    """Whether this DOF has an authored drive/limit row that needs support seeding."""
    return _drive_row_applies_force(joint_target_ke[dof], joint_target_kd[dof]) or _limit_row_exists(
        joint_limit_ke[dof], joint_limit_lower[dof], joint_limit_upper[dof]
    )


@wp.struct
class JointAxisDriveLimit:
    """Drive and limit data for one joint DOF.

    Drive damping may independently activate a drive row.
    """

    material_drive_ke: float
    material_limit_ke: float
    structural_ke: float
    drive_kd: float
    limit_kd: float
    target_pos: float
    target_vel: float
    lower: float
    upper: float


@wp.func
def _load_joint_axis_drive_limit(
    dof_idx: int,
    target_q_idx: int,
    joint_target_ke: wp.array[float],
    joint_target_kd: wp.array[float],
    joint_target_q: wp.array[float],
    joint_target_qd: wp.array[float],
    joint_limit_lower: wp.array[float],
    joint_limit_upper: wp.array[float],
    joint_limit_ke: wp.array[float],
    joint_limit_kd: wp.array[float],
    structural_ke: float,
):
    """Gather one DOF's drive/limit coefficients from the model arrays."""
    axis = JointAxisDriveLimit()
    axis.material_drive_ke = joint_target_ke[dof_idx]
    axis.material_limit_ke = joint_limit_ke[dof_idx]
    axis.structural_ke = structural_ke
    axis.drive_kd = joint_target_kd[dof_idx]
    axis.limit_kd = joint_limit_kd[dof_idx]
    axis.target_pos = joint_target_q[target_q_idx]
    axis.target_vel = joint_target_qd[dof_idx]
    axis.lower = joint_limit_lower[dof_idx]
    axis.upper = joint_limit_upper[dof_idx]

    return axis


@wp.func
def _eval_joint_axis_drive_limit(
    axis: JointAxisDriveLimit,
    q: float,
    rate: float,
    has_drive: bool,
    has_limits: bool,
    axis_support: float,
    drive_lambda: float,
    limit_lambda: float,
    inv_dt: float,
):
    """Superpose the drive and limit force and Hessian for one DOF."""
    active_mode, err_pos = _resolve_active_drive_row(q, axis.target_pos, axis.lower, axis.upper, has_drive, has_limits)

    f_drive, H_drive = _evaluate_drive_axis(
        err_pos,
        rate,
        axis.target_vel,
        active_mode,
        axis.material_drive_ke,
        axis.drive_kd,
        axis_support,
        drive_lambda,
        inv_dt,
    )
    f_limit, H_limit = _evaluate_limit_axis(
        q,
        axis.lower,
        axis.upper,
        has_limits,
        axis.material_limit_ke,
        axis.limit_kd,
        rate,
        axis_support,
        axis.structural_ke,
        limit_lambda,
        inv_dt,
    )
    return f_drive + f_limit, H_drive + H_limit


@wp.func
def _update_joint_axis_drive_limit_state(
    axis: JointAxisDriveLimit,
    q: float,
    rate: float,
    has_drive: bool,
    has_limits: bool,
    dof_idx: int,
    inv_dt: float,
    joint_drive_limit_support: wp.array[float],
    joint_drive_lambda: wp.array[float],
    joint_limit_lambda: wp.array[float],
):
    """Update compliant drive/limit multipliers."""
    active_mode, err_pos = _resolve_active_drive_row(q, axis.target_pos, axis.lower, axis.upper, has_drive, has_limits)

    axis_support = joint_drive_limit_support[dof_idx]
    joint_drive_lambda[dof_idx] = _update_drive_lambda(
        err_pos,
        rate,
        axis.target_vel,
        active_mode,
        axis.material_drive_ke,
        axis.drive_kd,
        axis_support,
        joint_drive_lambda[dof_idx],
        inv_dt,
    )

    joint_limit_lambda[dof_idx] = _update_limit_lambda(
        q,
        axis.lower,
        axis.upper,
        has_limits,
        axis.material_limit_ke,
        axis.limit_kd,
        rate,
        axis_support,
        joint_limit_lambda[dof_idx],
        inv_dt,
    )


@wp.func
def apply_angular_drive_limit_torque(
    a: wp.vec3,
    J_world: wp.mat33,
    is_parent: bool,
    f_scalar: float,
    H_scalar: float,
):
    """Rank-1 angular drive/limit torque and Hessian along local axis a.

    Maps scalar spring-damper (f_scalar, H_scalar) through J_world to
    world-frame torque and H_aa.
    """
    Ja = J_world * a
    tau = f_scalar * Ja
    Haa = H_scalar * wp.outer(Ja, Ja)
    if not is_parent:
        tau = -tau
    return tau, Haa


@wp.func
def apply_linear_drive_limit_force(
    axis_w: wp.vec3,
    r: wp.vec3,
    is_parent: bool,
    f_scalar: float,
    H_scalar: float,
):
    """Rank-1 linear drive/limit force and Hessian along world axis.

    Maps scalar spring-damper (f_scalar, H_scalar) to world-frame force,
    torque, and Hessian blocks (H_ll, H_al, H_aa) via the moment arm r.
    """
    f_attachment = f_scalar * axis_w
    ra = wp.cross(r, axis_w)
    Hll = H_scalar * wp.outer(axis_w, axis_w)
    Hal = H_scalar * wp.outer(ra, axis_w)
    Haa = H_scalar * wp.outer(ra, ra)
    force = f_attachment if is_parent else -f_attachment
    torque = wp.cross(r, force)
    return force, torque, Hll, Hal, Haa


@wp.func
def _zero_force_hessian():
    """Zero (force, torque, H_ll, H_al, H_aa) tuple for early-exit paths."""
    return wp.vec3(0.0), wp.vec3(0.0), wp.mat33(0.0), wp.mat33(0.0), wp.mat33(0.0)


@wp.func
def _unwrap_hinge_angle(angle: float, reference: float) -> float:
    """Select the equivalent hinge angle nearest its previous-step value."""
    return angle + 2.0 * wp.pi * wp.round((reference - angle) / (2.0 * wp.pi))


@wp.func
def _anchor_hinge_angle(angle: float, rest: float, lower: float, upper: float, limit_ke: float) -> float:
    """Select the equivalent hinge angle nearest ``rest``, or least violating active limits narrower than a turn."""
    theta = _unwrap_hinge_angle(angle, rest)
    if not (limit_ke > 0.0 and lower > -MAXVAL and upper < MAXVAL and lower <= upper):
        return theta
    two_pi = 2.0 * wp.pi
    # Only a range narrower than a full turn holds at most one equivalent. Leave a few
    # float32 spacings so shifted or degree-converted full-turn ranges still keep nearest rest.
    full_turn_tol = 4.0 * _FLOAT32_EPS * wp.max(two_pi, wp.max(wp.abs(lower), wp.abs(upper)))
    if upper - lower >= two_pi - full_turn_tol:
        return theta
    # Compare the two equivalents that straddle the bound the nearest-rest angle violates.
    other = theta
    if theta < lower:
        theta = theta + two_pi * wp.ceil((lower - theta) / two_pi)
        other = theta - two_pi
    elif theta > upper:
        theta = theta - two_pi * wp.ceil((theta - upper) / two_pi)
        other = theta + two_pi
    # A range just under a full turn (such as URDF +-3.14) leaves a forbidden arc thinner than
    # a stop's compliance. Within the tolerance both equivalents tie, so a stop keeps its turn.
    tolerance = _HINGE_ANCHOR_BOUND_TOLERANCE
    violation = wp.max(wp.max(lower - theta, theta - upper) - tolerance, 0.0)
    other_violation = wp.max(wp.max(lower - other, other - upper) - tolerance, 0.0)
    if other_violation < violation or (other_violation == violation and wp.abs(other - rest) < wp.abs(theta - rest)):
        return other
    return theta


@wp.func
def evaluate_joint_force_hessian(
    body_index: int,
    joint_index: int,
    body_q: wp.array[wp.transform],
    body_q_prev: wp.array[wp.transform],
    body_q_rest: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    joint_type: wp.array[int],
    joint_enabled: wp.array[bool],
    joint_parent: wp.array[int],
    joint_child: wp.array[int],
    joint_X_p: wp.array[wp.transform],
    joint_X_c: wp.array[wp.transform],
    joint_axis: wp.array[wp.vec3],
    joint_rod_rest_kb_local: wp.array[wp.vec3],
    joint_rod_rest_twist: wp.array[float],
    joint_qd_start: wp.array[int],
    joint_target_q_start: wp.array[int],
    joint_constraint_start: wp.array[int],
    joint_rho: wp.array[float],
    joint_material_k: wp.array[float],
    joint_structural_linear_ke: float,
    joint_structural_angular_ke: float,
    joint_penalty_kd: wp.array[float],
    joint_sigma_start: wp.array[wp.vec3],
    joint_C_fric: wp.array[wp.vec3],
    visco_step: wp.vec4,
    visco_center: wp.vec4,
    visco_center_force: wp.vec4,
    # Drive parameters (DOF-indexed via joint_qd_start)
    joint_target_ke: wp.array[float],
    joint_target_kd: wp.array[float],
    joint_target_q: wp.array[float],
    joint_target_qd: wp.array[float],
    # Limit parameters (DOF-indexed via joint_qd_start)
    joint_limit_lower: wp.array[float],
    joint_limit_upper: wp.array[float],
    joint_limit_ke: wp.array[float],
    joint_limit_kd: wp.array[float],
    joint_drive_limit_support: wp.array[float],
    joint_drive_lambda: wp.array[float],
    joint_limit_lambda: wp.array[float],
    joint_lambda_lin: wp.array[wp.vec3],
    joint_lambda_ang: wp.array[wp.vec3],
    joint_C0_lin: wp.array[wp.vec3],
    joint_C0_ang: wp.array[wp.vec3],
    stab_alpha: float,
    joint_dof_dim: wp.array2d[int],
    joint_rest_angle: wp.array[float],
    joint_angle_prev: wp.array[float],
    dt: float,
):
    """Compute VBD joint force and Hessian contributions for one body.

    ``visco_step`` holds the bend, twist and stretch step stiffnesses and the input twist angle.
    ``visco_center`` is the rounded gain-weighted deformation (bend_x, bend_y, twist, axial).
    ``visco_center_force`` holds the remaining branch force in each row at that center.

    Supported joint types: ROD, BALL, FIXED, REVOLUTE, PRISMATIC, D6.
    Rod joints use split stretch/shear and bend/twist helpers; other joints use
    projector-based linear/angular evaluators.

    Indexing:
        joint_constraint_start[j] is a solver-owned start offset into the per-constraint
        arrays (joint_penalty_kd, joint_material_k, joint_rho). Layout per joint type:
          - ROD:   4 scalars -> [stretch, shear, bend, twist]
          - BALL:  1 scalar  -> [linear]
          - FIXED: 2 scalars -> [linear, angular]
          - REVOLUTE, PRISMATIC, D6: 2 scalars -> [linear, angular]
        Each free DOF is a separate scalar finite-material row with its
        own multiplier; active limits project onto the appropriate half-line.
    """
    jt = joint_type[joint_index]
    if (
        jt != JointType.ROD
        and jt != JointType.BALL
        and jt != JointType.FIXED
        and jt != JointType.REVOLUTE
        and jt != JointType.PRISMATIC
        and jt != JointType.D6
    ):
        return _zero_force_hessian()

    if not joint_enabled[joint_index]:
        return _zero_force_hessian()

    parent_index = joint_parent[joint_index]
    child_index = joint_child[joint_index]
    if body_index != child_index and (parent_index < 0 or body_index != parent_index):
        return _zero_force_hessian()

    is_parent_body = parent_index >= 0 and body_index == parent_index

    X_pj = joint_X_p[joint_index]
    X_cj = joint_X_c[joint_index]

    if parent_index >= 0:
        parent_pose = body_q[parent_index]
        parent_pose_prev = body_q_prev[parent_index]
        parent_com = body_com[parent_index]
    else:
        parent_pose = wp.transform(wp.vec3(0.0), wp.quat_identity())
        parent_pose_prev = parent_pose
        parent_com = wp.vec3(0.0)

    child_pose = body_q[child_index]
    child_pose_prev = body_q_prev[child_index]
    child_com = body_com[child_index]

    X_wp = parent_pose * X_pj
    X_wc = child_pose * X_cj
    X_wp_prev = parent_pose_prev * X_pj
    X_wc_prev = child_pose_prev * X_cj

    c_start = joint_constraint_start[joint_index]

    # Hoist quaternion extraction (shared by all angular constraints and drive/limits)
    q_wp = wp.transform_get_rotation(X_wp)
    q_wc = wp.transform_get_rotation(X_wc)
    q_wp_prev = wp.transform_get_rotation(X_wp_prev)
    q_wc_prev = wp.transform_get_rotation(X_wc_prev)

    if jt == JointType.ROD:
        stretch_idx = c_start
        shear_idx = c_start + 1
        bend_idx = c_start + 2
        twist_idx = c_start + 3

        solve_weight_stretch = joint_rho[stretch_idx]
        solve_weight_shear = joint_rho[shear_idx]
        solve_weight_bend = joint_rho[bend_idx]
        solve_weight_twist = joint_rho[twist_idx]

        material_stretch = joint_material_k[stretch_idx]
        material_shear = joint_material_k[shear_idx]
        material_bend = joint_material_k[bend_idx]
        material_twist = joint_material_k[twist_idx]

        kd_stretch = joint_penalty_kd[stretch_idx]
        kd_shear = joint_penalty_kd[shear_idx]
        kd_bend = joint_penalty_kd[bend_idx]
        kd_twist = joint_penalty_kd[twist_idx]

        total_force = wp.vec3(0.0)
        total_torque = wp.vec3(0.0)
        total_H_ll = wp.mat33(0.0)
        total_H_al = wp.mat33(0.0)
        total_H_aa = wp.mat33(0.0)

        bend_stiff = material_bend > 0.0
        twist_stiff = material_twist > 0.0
        bend_active = bend_stiff or kd_bend > 0.0 or visco_step[0] > 0.0
        twist_active = twist_stiff or kd_twist > 0.0 or visco_step[1] > 0.0
        if bend_active or twist_active:
            lambda_ang = joint_lambda_ang[joint_index]
            C0_ang = joint_C0_ang[joint_index]

            bend_dual = wp.vec3(lambda_ang[0], lambda_ang[1], 0.0)
            twist_dual = wp.vec3(0.0, 0.0, lambda_ang[2])

            bend_primal_k, bend_dual_eff = _material_force_terms(solve_weight_bend, material_bend, bend_dual)
            twist_primal_k, twist_dual_eff = _material_force_terms(solve_weight_twist, material_twist, twist_dual)

            K_elastic_diag = wp.vec3(bend_primal_k, bend_primal_k, twist_primal_k)
            K_damp_diag = wp.vec3(kd_bend, kd_bend, kd_twist)
            damping_active = kd_bend > 0.0 or kd_twist > 0.0

            sigma = wp.vec3(0.0)
            H_history_diag = wp.vec3(0.0)
            lambda_projected = bend_dual_eff + twist_dual_eff
            C0_force = bend_primal_k * stab_alpha * wp.vec3(C0_ang[0], C0_ang[1], 0.0)
            C0_force = C0_force + twist_primal_k * stab_alpha * wp.vec3(0.0, 0.0, C0_ang[2])
            dahl_sigma = joint_sigma_start[joint_index]
            dahl_fric = joint_C_fric[joint_index]
            if bend_stiff:
                sigma = sigma + wp.vec3(dahl_sigma[0], dahl_sigma[1], 0.0)
                H_history_diag = H_history_diag + wp.vec3(dahl_fric[0], dahl_fric[1], 0.0)
            if twist_stiff:
                sigma = sigma + wp.vec3(0.0, 0.0, dahl_sigma[2])
                H_history_diag = H_history_diag + wp.vec3(0.0, 0.0, dahl_fric[2])
            # Transient rows add their tangents and moments independently of the equilibrium ALM terms.
            if visco_step[0] > 0.0:
                H_history_diag = H_history_diag + wp.vec3(visco_step[0], visco_step[0], 0.0)
            rod_torque, rod_H_aa, rod_kappa, rod_J = evaluate_rod_bend_twist_force_hessian_z(
                q_wp,
                q_wc,
                joint_rod_rest_kb_local[joint_index],
                joint_rod_rest_twist[joint_index],
                q_wp_prev,
                q_wc_prev,
                is_parent_body,
                K_elastic_diag,
                C0_force,
                sigma,
                H_history_diag,
                lambda_projected,
                K_damp_diag,
                damping_active,
                dt,
            )
            if visco_step[0] > 0.0:
                moment_bend = wp.vec3(
                    visco_center_force[0] + visco_step[0] * (rod_kappa[0] - visco_center[0]),
                    visco_center_force[1] + visco_step[0] * (rod_kappa[1] - visco_center[1]),
                    0.0,
                )
                rod_torque = rod_torque - wp.transpose(rod_J) * moment_bend
            if visco_step[1] > 0.0:
                # The transient twist follows the input angle's chart; the equilibrium row stays principal.
                twist = rod_kappa[2] - _rod_visco_twist_shift(rod_kappa[2], visco_step[3])
                moment = visco_center_force[2] + visco_step[1] * (twist - visco_center[2])
                J_twist = wp.vec3(rod_J[2, 0], rod_J[2, 1], rod_J[2, 2])
                rod_torque = rod_torque - moment * J_twist
                rod_H_aa = rod_H_aa + visco_step[1] * wp.outer(J_twist, J_twist)
            total_torque = total_torque + rod_torque
            total_H_aa = total_H_aa + rod_H_aa

        stretch_stiff = material_stretch > 0.0
        shear_stiff = material_shear > 0.0
        stretch_active = stretch_stiff or kd_stretch > 0.0 or visco_step[2] > 0.0
        shear_active = shear_stiff or kd_shear > 0.0
        if stretch_active or shear_active:
            lambda_lin = joint_lambda_lin[joint_index]
            C0_lin = joint_C0_lin[joint_index]

            stretch_dual = wp.vec3(0.0, 0.0, lambda_lin[2])
            shear_dual = wp.vec3(lambda_lin[0], lambda_lin[1], 0.0)

            stretch_primal_k, stretch_dual_eff = _material_force_terms(
                solve_weight_stretch, material_stretch, stretch_dual
            )
            shear_primal_k, shear_dual_eff = _material_force_terms(solve_weight_shear, material_shear, shear_dual)

            k_diag = wp.vec3(shear_primal_k, shear_primal_k, stretch_primal_k)
            kd_diag = wp.vec3(kd_shear, kd_shear, kd_stretch)
            damping_active = kd_stretch > 0.0 or kd_shear > 0.0

            lambda_local = stretch_dual_eff + shear_dual_eff
            C0_force_local = shear_primal_k * stab_alpha * wp.vec3(C0_lin[0], C0_lin[1], 0.0)
            C0_force_local = C0_force_local + stretch_primal_k * stab_alpha * wp.vec3(0.0, 0.0, C0_lin[2])

            f_l, t_l, Hll_l, Hal_l, Haa_l = evaluate_rod_stretch_shear_force_hessian(
                X_wp,
                X_wc,
                X_wp_prev,
                X_wc_prev,
                parent_pose,
                child_pose,
                parent_com,
                child_com,
                is_parent_body,
                k_diag,
                C0_force_local,
                lambda_local,
                kd_diag,
                damping_active,
                dt,
                visco_step[2],
                visco_center[3],
                visco_center_force[3],
            )
            total_force = total_force + f_l
            total_torque = total_torque + t_l
            total_H_ll = total_H_ll + Hll_l
            total_H_al = total_H_al + Hal_l
            total_H_aa = total_H_aa + Haa_l

        return total_force, total_torque, total_H_ll, total_H_al, total_H_aa

    P_I = wp.identity(3, float)

    # Linear structural state for non-Rod joints.
    lin_lambda = joint_lambda_lin[joint_index]
    lin_C0 = joint_C0_lin[joint_index]

    # BALL has no angular structural slot; other non-rod joints do.
    ang_lambda = wp.vec3(0.0)
    ang_C0 = wp.vec3(0.0)
    ang_alpha = float(0.0)
    if jt != JointType.BALL:
        ang_lambda = joint_lambda_ang[joint_index]
        ang_C0 = joint_C0_ang[joint_index]
        ang_alpha = stab_alpha

    if jt == JointType.BALL:
        solve_weight = joint_rho[c_start]
        damping = joint_penalty_kd[c_start]
        if solve_weight > 0.0:
            return evaluate_linear_constraint_force_hessian(
                X_wp,
                X_wc,
                X_wp_prev,
                X_wc_prev,
                parent_pose,
                child_pose,
                parent_com,
                child_com,
                is_parent_body,
                solve_weight,
                joint_material_k[c_start],
                P_I,
                lin_lambda,
                lin_C0,
                stab_alpha,
                damping,
                dt,
            )
        return _zero_force_hessian()

    if parent_index >= 0:
        X_wp_rest = body_q_rest[parent_index] * X_pj
    else:
        X_wp_rest = X_pj
    X_wc_rest = body_q_rest[child_index] * X_cj
    q_wp_rest = wp.transform_get_rotation(X_wp_rest)
    q_wc_rest = wp.transform_get_rotation(X_wc_rest)

    if jt == JointType.FIXED:
        solve_weight_lin = joint_rho[c_start + 0]
        kd_lin = joint_penalty_kd[c_start + 0]
        if solve_weight_lin > 0.0:
            f_lin, t_lin, Hll_lin, Hal_lin, Haa_lin = evaluate_linear_constraint_force_hessian(
                X_wp,
                X_wc,
                X_wp_prev,
                X_wc_prev,
                parent_pose,
                child_pose,
                parent_com,
                child_com,
                is_parent_body,
                solve_weight_lin,
                joint_material_k[c_start + 0],
                P_I,
                lin_lambda,
                lin_C0,
                stab_alpha,
                kd_lin,
                dt,
            )
        else:
            f_lin = wp.vec3(0.0)
            t_lin = wp.vec3(0.0)
            Hll_lin = wp.mat33(0.0)
            Hal_lin = wp.mat33(0.0)
            Haa_lin = wp.mat33(0.0)

        solve_weight_ang = joint_rho[c_start + 1]
        kd_ang = joint_penalty_kd[c_start + 1]
        if solve_weight_ang > 0.0:
            kappa, J_world = compute_kappa_and_jacobian(q_wp, q_wc, q_wp_rest, q_wc_rest)
            t_ang, Haa_ang = evaluate_angular_constraint_force_hessian(
                q_wp,
                q_wc,
                kappa,
                J_world,
                q_wp_prev,
                q_wc_prev,
                is_parent_body,
                solve_weight_ang,
                joint_material_k[c_start + 1],
                P_I,
                ang_lambda,
                ang_C0,
                ang_alpha,
                kd_ang,
                dt,
            )
        else:
            t_ang = wp.vec3(0.0)
            Haa_ang = wp.mat33(0.0)

        return f_lin, t_lin + t_ang, Hll_lin, Hal_lin, Haa_lin + Haa_ang

    elif jt == JointType.REVOLUTE:
        qd_start = joint_qd_start[joint_index]
        P_lin, P_ang = build_joint_projectors(jt, joint_axis, qd_start, 0, 1, q_wp)
        a = wp.normalize(joint_axis[qd_start])

        solve_weight_lin = joint_rho[c_start + 0]
        kd_lin = joint_penalty_kd[c_start + 0]
        if solve_weight_lin > 0.0:
            f_lin, t_lin, Hll_lin, Hal_lin, Haa_lin = evaluate_linear_constraint_force_hessian(
                X_wp,
                X_wc,
                X_wp_prev,
                X_wc_prev,
                parent_pose,
                child_pose,
                parent_com,
                child_com,
                is_parent_body,
                solve_weight_lin,
                joint_material_k[c_start + 0],
                P_lin,
                lin_lambda,
                lin_C0,
                stab_alpha,
                kd_lin,
                dt,
            )
        else:
            f_lin = wp.vec3(0.0)
            t_lin = wp.vec3(0.0)
            Hll_lin = wp.mat33(0.0)
            Hal_lin = wp.mat33(0.0)
            Haa_lin = wp.mat33(0.0)

        solve_weight_ang = joint_rho[c_start + 1]
        kd_ang = joint_penalty_kd[c_start + 1]

        kappa, J_world = compute_kappa_and_jacobian(q_wp, q_wc, q_wp_rest, q_wc_rest)

        if solve_weight_ang > 0.0:
            t_ang, Haa_ang = evaluate_angular_constraint_force_hessian(
                q_wp,
                q_wc,
                kappa,
                J_world,
                q_wp_prev,
                q_wc_prev,
                is_parent_body,
                solve_weight_ang,
                joint_material_k[c_start + 1],
                P_ang,
                ang_lambda,
                ang_C0,
                ang_alpha,
                kd_ang,
                dt,
            )
        else:
            t_ang = wp.vec3(0.0)
            Haa_ang = wp.mat33(0.0)

        # Drive + limits on the free angular DOF.
        dof_idx = qd_start
        axis_dl = _load_joint_axis_drive_limit(
            dof_idx,
            joint_target_q_start[joint_index],
            joint_target_ke,
            joint_target_kd,
            joint_target_q,
            joint_target_qd,
            joint_limit_lower,
            joint_limit_upper,
            joint_limit_ke,
            joint_limit_kd,
            joint_structural_angular_ke,
        )
        has_drive = _drive_row_applies_force(axis_dl.material_drive_ke, axis_dl.drive_kd)
        has_limits = _limit_row_exists(axis_dl.material_limit_ke, axis_dl.lower, axis_dl.upper)

        if has_drive or has_limits:
            inv_dt = 1.0 / dt

            theta = wp.dot(kappa, a)
            theta_abs = _unwrap_hinge_angle(theta + joint_rest_angle[dof_idx], joint_angle_prev[dof_idx])
            omega_p = quat_velocity(q_wp, q_wp_prev, dt)
            omega_c = quat_velocity(q_wc, q_wc_prev, dt)
            dkappa_dt = compute_kappa_dot(J_world, omega_p, omega_c)
            dtheta_dt = wp.dot(dkappa_dt, a)

            f_scalar, H_scalar = _eval_joint_axis_drive_limit(
                axis_dl,
                theta_abs,
                dtheta_dt,
                has_drive,
                has_limits,
                joint_drive_limit_support[dof_idx],
                joint_drive_lambda[dof_idx],
                joint_limit_lambda[dof_idx],
                inv_dt,
            )
            if H_scalar > 0.0:
                tau_drive, Haa_drive = apply_angular_drive_limit_torque(a, J_world, is_parent_body, f_scalar, H_scalar)
                t_ang = t_ang + tau_drive
                Haa_ang = Haa_ang + Haa_drive

        return f_lin, t_lin + t_ang, Hll_lin, Hal_lin, Haa_lin + Haa_ang

    elif jt == JointType.PRISMATIC:
        qd_start = joint_qd_start[joint_index]
        axis_local = joint_axis[qd_start]
        P_lin, P_ang = build_joint_projectors(jt, joint_axis, qd_start, 1, 0, q_wp)

        solve_weight_lin = joint_rho[c_start + 0]
        kd_lin = joint_penalty_kd[c_start + 0]
        if solve_weight_lin > 0.0:
            f_lin, t_lin, Hll_lin, Hal_lin, Haa_lin = evaluate_linear_constraint_force_hessian(
                X_wp,
                X_wc,
                X_wp_prev,
                X_wc_prev,
                parent_pose,
                child_pose,
                parent_com,
                child_com,
                is_parent_body,
                solve_weight_lin,
                joint_material_k[c_start + 0],
                P_lin,
                lin_lambda,
                lin_C0,
                stab_alpha,
                kd_lin,
                dt,
            )
        else:
            f_lin = wp.vec3(0.0)
            t_lin = wp.vec3(0.0)
            Hll_lin = wp.mat33(0.0)
            Hal_lin = wp.mat33(0.0)
            Haa_lin = wp.mat33(0.0)

        solve_weight_ang = joint_rho[c_start + 1]
        kd_ang = joint_penalty_kd[c_start + 1]
        if solve_weight_ang > 0.0:
            kappa, J_world = compute_kappa_and_jacobian(q_wp, q_wc, q_wp_rest, q_wc_rest)
            t_ang, Haa_ang = evaluate_angular_constraint_force_hessian(
                q_wp,
                q_wc,
                kappa,
                J_world,
                q_wp_prev,
                q_wc_prev,
                is_parent_body,
                solve_weight_ang,
                joint_material_k[c_start + 1],
                P_ang,
                ang_lambda,
                ang_C0,
                ang_alpha,
                kd_ang,
                dt,
            )
        else:
            t_ang = wp.vec3(0.0)
            Haa_ang = wp.mat33(0.0)

        # Drive + limits on the free linear DOF.
        dof_idx = qd_start
        axis_dl = _load_joint_axis_drive_limit(
            dof_idx,
            joint_target_q_start[joint_index],
            joint_target_ke,
            joint_target_kd,
            joint_target_q,
            joint_target_qd,
            joint_limit_lower,
            joint_limit_upper,
            joint_limit_ke,
            joint_limit_kd,
            joint_structural_linear_ke,
        )
        has_drive = _drive_row_applies_force(axis_dl.material_drive_ke, axis_dl.drive_kd)
        has_limits = _limit_row_exists(axis_dl.material_limit_ke, axis_dl.lower, axis_dl.upper)

        if has_drive or has_limits:
            inv_dt = 1.0 / dt

            x_p = wp.transform_get_translation(X_wp)
            x_c = wp.transform_get_translation(X_wc)
            C_vec = x_c - x_p
            axis_w = wp.normalize(wp.quat_rotate(q_wp, axis_local))

            d_along = wp.dot(C_vec, axis_w)
            x_p_prev = wp.transform_get_translation(X_wp_prev)
            x_c_prev = wp.transform_get_translation(X_wc_prev)
            C_vec_prev = x_c_prev - x_p_prev
            dC_dt = (C_vec - C_vec_prev) * inv_dt
            dd_dt = wp.dot(dC_dt, axis_w)

            f_scalar, H_scalar = _eval_joint_axis_drive_limit(
                axis_dl,
                d_along,
                dd_dt,
                has_drive,
                has_limits,
                joint_drive_limit_support[dof_idx],
                joint_drive_lambda[dof_idx],
                joint_limit_lambda[dof_idx],
                inv_dt,
            )
            if H_scalar > 0.0:
                if is_parent_body:
                    com_w = wp.transform_point(parent_pose, parent_com)
                    r = x_p - com_w
                else:
                    com_w = wp.transform_point(child_pose, child_com)
                    r = x_c - com_w

                force_drive, torque_drive, Hll_drive, Hal_drive, Haa_drive = apply_linear_drive_limit_force(
                    axis_w, r, is_parent_body, f_scalar, H_scalar
                )

                f_lin = f_lin + force_drive
                t_lin = t_lin + torque_drive
                Hll_lin = Hll_lin + Hll_drive
                Hal_lin = Hal_lin + Hal_drive
                Haa_lin = Haa_lin + Haa_drive

        return f_lin, t_lin + t_ang, Hll_lin, Hal_lin, Haa_lin + Haa_ang

    elif jt == JointType.D6:
        lin_count = joint_dof_dim[joint_index, 0]
        ang_count = joint_dof_dim[joint_index, 1]
        qd_start = joint_qd_start[joint_index]

        P_lin, P_ang = build_joint_projectors(
            jt,
            joint_axis,
            qd_start,
            lin_count,
            ang_count,
            q_wp,
        )

        total_force = wp.vec3(0.0)
        total_torque = wp.vec3(0.0)
        total_H_ll = wp.mat33(0.0)
        total_H_al = wp.mat33(0.0)
        total_H_aa = wp.mat33(0.0)

        # Linear constraint (constrained when lin_count < 3)
        solve_weight_lin = joint_rho[c_start + 0]
        kd_lin = joint_penalty_kd[c_start + 0]

        if lin_count < 3 and solve_weight_lin > 0.0:
            f_l, t_l, Hll_l, Hal_l, Haa_l = evaluate_linear_constraint_force_hessian(
                X_wp,
                X_wc,
                X_wp_prev,
                X_wc_prev,
                parent_pose,
                child_pose,
                parent_com,
                child_com,
                is_parent_body,
                solve_weight_lin,
                joint_material_k[c_start + 0],
                P_lin,
                lin_lambda,
                lin_C0,
                stab_alpha,
                kd_lin,
                dt,
            )
            total_force = total_force + f_l
            total_torque = total_torque + t_l
            total_H_ll = total_H_ll + Hll_l
            total_H_al = total_H_al + Hal_l
            total_H_aa = total_H_aa + Haa_l

        # Angular constraint (constrained when ang_count < 3)
        solve_weight_ang = joint_rho[c_start + 1]
        kd_ang = joint_penalty_kd[c_start + 1]

        kappa, J_world = compute_joint_kappa_and_jacobian(
            joint_axis, qd_start + lin_count, ang_count, q_wp, q_wc, q_wp_rest, q_wc_rest
        )

        if ang_count < 3 and solve_weight_ang > 0.0:
            t_ang, Haa_ang = evaluate_angular_constraint_force_hessian(
                q_wp,
                q_wc,
                kappa,
                J_world,
                q_wp_prev,
                q_wc_prev,
                is_parent_body,
                solve_weight_ang,
                joint_material_k[c_start + 1],
                P_ang,
                ang_lambda,
                ang_C0,
                ang_alpha,
                kd_ang,
                dt,
            )

            total_torque = total_torque + t_ang
            total_H_aa = total_H_aa + Haa_ang

        # Linear drives/limits (per free linear DOF)
        if lin_count > 0:
            x_p = wp.transform_get_translation(X_wp)
            x_c = wp.transform_get_translation(X_wc)
            C_vec = x_c - x_p
            q_wp_rot = q_wp
            x_p_prev = wp.transform_get_translation(X_wp_prev)
            x_c_prev = wp.transform_get_translation(X_wc_prev)
            C_vec_prev = x_c_prev - x_p_prev
            inv_dt = 1.0 / dt
            dC_dt = (C_vec - C_vec_prev) * inv_dt

            if is_parent_body:
                com_w = wp.transform_point(parent_pose, parent_com)
                r_drive = x_p - com_w
            else:
                com_w = wp.transform_point(child_pose, child_com)
                r_drive = x_c - com_w

            target_q_base = joint_target_q_start[joint_index]
            for li in range(3):
                if li < lin_count:
                    dof_idx = qd_start + li
                    axis_dl = _load_joint_axis_drive_limit(
                        dof_idx,
                        target_q_base + li,
                        joint_target_ke,
                        joint_target_kd,
                        joint_target_q,
                        joint_target_qd,
                        joint_limit_lower,
                        joint_limit_upper,
                        joint_limit_ke,
                        joint_limit_kd,
                        joint_structural_linear_ke,
                    )
                    has_drive = _drive_row_applies_force(axis_dl.material_drive_ke, axis_dl.drive_kd)
                    has_limits = _limit_row_exists(axis_dl.material_limit_ke, axis_dl.lower, axis_dl.upper)

                    if has_drive or has_limits:
                        axis_w = wp.normalize(wp.quat_rotate(q_wp_rot, joint_axis[dof_idx]))
                        d_along = wp.dot(C_vec, axis_w)
                        dd_dt = wp.dot(dC_dt, axis_w)

                        f_scalar, H_scalar = _eval_joint_axis_drive_limit(
                            axis_dl,
                            d_along,
                            dd_dt,
                            has_drive,
                            has_limits,
                            joint_drive_limit_support[dof_idx],
                            joint_drive_lambda[dof_idx],
                            joint_limit_lambda[dof_idx],
                            inv_dt,
                        )
                        if H_scalar > 0.0:
                            force_drive, torque_drive, Hll_drive, Hal_drive, Haa_drive = apply_linear_drive_limit_force(
                                axis_w, r_drive, is_parent_body, f_scalar, H_scalar
                            )

                            total_force = total_force + force_drive
                            total_torque = total_torque + torque_drive
                            total_H_ll = total_H_ll + Hll_drive
                            total_H_al = total_H_al + Hal_drive
                            total_H_aa = total_H_aa + Haa_drive

        # Angular drives/limits (per free angular DOF)
        if ang_count > 0:
            inv_dt = 1.0 / dt

            omega_p = quat_velocity(q_wp, q_wp_prev, dt)
            omega_c = quat_velocity(q_wc, q_wc_prev, dt)
            dkappa_dt = compute_kappa_dot(J_world, omega_p, omega_c)

            target_q_base = joint_target_q_start[joint_index]
            for ai in range(3):
                if ai < ang_count:
                    dof_idx = qd_start + lin_count + ai
                    axis_dl = _load_joint_axis_drive_limit(
                        dof_idx,
                        target_q_base + lin_count + ai,
                        joint_target_ke,
                        joint_target_kd,
                        joint_target_q,
                        joint_target_qd,
                        joint_limit_lower,
                        joint_limit_upper,
                        joint_limit_ke,
                        joint_limit_kd,
                        joint_structural_angular_ke,
                    )
                    has_drive = _drive_row_applies_force(axis_dl.material_drive_ke, axis_dl.drive_kd)
                    has_limits = _limit_row_exists(axis_dl.material_limit_ke, axis_dl.lower, axis_dl.upper)

                    if has_drive or has_limits:
                        a = wp.normalize(joint_axis[dof_idx])
                        theta = wp.dot(kappa, a)
                        theta_abs = theta + joint_rest_angle[dof_idx]
                        if ang_count == 1:
                            theta_abs = _unwrap_hinge_angle(theta_abs, joint_angle_prev[dof_idx])
                        dtheta_dt = wp.dot(dkappa_dt, a)

                        f_scalar, H_scalar = _eval_joint_axis_drive_limit(
                            axis_dl,
                            theta_abs,
                            dtheta_dt,
                            has_drive,
                            has_limits,
                            joint_drive_limit_support[dof_idx],
                            joint_drive_lambda[dof_idx],
                            joint_limit_lambda[dof_idx],
                            inv_dt,
                        )
                        if H_scalar > 0.0:
                            tau_drive, Haa_drive = apply_angular_drive_limit_torque(
                                a, J_world, is_parent_body, f_scalar, H_scalar
                            )
                            total_torque = total_torque + tau_drive
                            total_H_aa = total_H_aa + Haa_drive

        return total_force, total_torque, total_H_ll, total_H_al, total_H_aa

    return _zero_force_hessian()


# -----------------------------
# Utility kernels
# -----------------------------
@wp.func
def _reset_joint_history(
    joint: int,
    joint_C0_lin: wp.array[wp.vec3],
    joint_C0_ang: wp.array[wp.vec3],
    joint_lambda_lin: wp.array[wp.vec3],
    joint_lambda_ang: wp.array[wp.vec3],
):
    """Reset immediately available joint solver history.

    The rod-joint Dahl friction state (kappa/sigma/increment: curvature,
    hysteretic stress, and increment) is left untouched here: an enabled rod
    joint rebaselines it from the next pre-step pose, while a disabled rod joint
    refreshes it in the end-of-step finalizer. DOF-indexed drive/limit state is
    reset by the caller.
    """
    joint_C0_lin[joint] = wp.vec3(0.0)
    joint_C0_ang[joint] = wp.vec3(0.0)
    joint_lambda_lin[joint] = wp.vec3(0.0)
    joint_lambda_ang[joint] = wp.vec3(0.0)


@wp.kernel(enable_backward=False)
def reset_rigid_state(
    world_mask: wp.array[wp.bool],
    reset_all: bool,
    world_count: int,
    body_world: wp.array[wp.int32],
    joint_world: wp.array[wp.int32],
    joint_qd_start: wp.array[wp.int32],
    joint_dof_dim: wp.array2d[wp.int32],
    model_body_q: wp.array[wp.transform],
    model_body_qd: wp.array[wp.spatial_vector],
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    joint_C0_lin: wp.array[wp.vec3],
    joint_C0_ang: wp.array[wp.vec3],
    joint_lambda_lin: wp.array[wp.vec3],
    joint_lambda_ang: wp.array[wp.vec3],
    joint_drive_lambda: wp.array[float],
    joint_limit_lambda: wp.array[float],
    joint_mimic_lambda: wp.array2d[float],
    rigid_pose_rebaseline_mask: wp.array[wp.bool],
    contact_history_reset_mask: wp.array[wp.bool],
    contact_history_reset_pending: wp.array[wp.int32],
):
    """Apply rigid resets in parallel by mask slot, body, and joint."""
    tid = wp.tid()

    if tid < world_count + 1:
        world = tid
        if tid == world_count:
            world = -1
        select_slot = _reset_world_selected(world, world_mask, reset_all, world_count)
        if select_slot:
            rigid_pose_rebaseline_mask[tid] = True
            # Contact-reset state is allocated only with contact warm-starting on.
            if contact_history_reset_mask:
                contact_history_reset_mask[tid] = True
                if reset_all:
                    if tid == world_count:
                        contact_history_reset_pending[0] = 1
                else:
                    wp.atomic_max(contact_history_reset_pending, 0, 1)

    # A non-null output is the caller's request to reset that field.
    if (body_q or body_qd) and tid < body_world.shape[0]:
        body_selected = _reset_world_selected(body_world[tid], world_mask, reset_all, world_count)
        if body_selected:
            if body_q:
                body_q[tid] = model_body_q[tid]
            if body_qd:
                body_qd[tid] = model_body_qd[tid]

    if tid < joint_world.shape[0]:
        joint_selected = _reset_world_selected(joint_world[tid], world_mask, reset_all, world_count)
        if joint_selected:
            _reset_joint_history(
                tid,
                joint_C0_lin,
                joint_C0_ang,
                joint_lambda_lin,
                joint_lambda_ang,
            )
            dof_start = joint_qd_start[tid]
            dof_count = joint_dof_dim[tid, 0] + joint_dof_dim[tid, 1]
            for offset in range(dof_count):
                dof = dof_start + offset
                joint_drive_lambda[dof] = 0.0
                joint_limit_lambda[dof] = 0.0
            if joint_mimic_lambda:
                for component in range(6):
                    joint_mimic_lambda[tid, component] = 0.0


@wp.kernel
def refresh_body_structural_k(
    joint_type: wp.array[int],
    joint_enabled: wp.array[bool],
    joint_parent: wp.array[int],
    joint_child: wp.array[int],
    joint_constraint_start: wp.array[wp.int32],
    joint_constraint_dim: wp.array[wp.int32],
    joint_material_k: wp.array[float],
    body_structural_k: wp.array[float],
):
    """Accumulate enabled linear-joint stiffness into a caller-zeroed output.

    Uses the first constraint slot for ordinary joints. Rod joints take
    ``max(stretch, shear)`` so independently authored shear is not ignored.
    """
    joint_id = wp.tid()
    if not joint_enabled[joint_id] or joint_constraint_dim[joint_id] <= 0:
        return

    c_start = joint_constraint_start[joint_id]
    k_linear = joint_material_k[c_start]
    if joint_type[joint_id] == JointType.ROD and joint_constraint_dim[joint_id] > 1:
        k_linear = wp.max(k_linear, joint_material_k[c_start + 1])
    if k_linear > 0.0:
        parent_id = joint_parent[joint_id]
        child_id = joint_child[joint_id]
        if parent_id >= 0:
            wp.atomic_max(body_structural_k, parent_id, k_linear)
        if child_id >= 0:
            wp.atomic_max(body_structural_k, child_id, k_linear)


@wp.kernel
def refresh_body_joint_hessian(
    adjacency: RigidForceElementAdjacencyInfo,
    joint_type: wp.array[int],
    joint_enabled: wp.array[bool],
    joint_parent: wp.array[int],
    joint_child: wp.array[int],
    joint_X_p: wp.array[wp.transform],
    joint_X_c: wp.array[wp.transform],
    joint_axis: wp.array[wp.vec3],
    joint_qd_start: wp.array[int],
    joint_dof_dim: wp.array2d[int],
    joint_constraint_start: wp.array[wp.int32],
    joint_constraint_dim: wp.array[wp.int32],
    joint_material_k: wp.array[float],
    joint_target_ke: wp.array[float],
    joint_target_kd: wp.array[float],
    joint_limit_ke: wp.array[float],
    joint_limit_lambda: wp.array[float],
    inv_dt: float,
    body_q: wp.array[wp.transform],
    body_q_rest: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    body_joint_h_ll: wp.array[wp.mat33],
    body_joint_h_al: wp.array[wp.mat33],
    body_joint_h_aa: wp.array[wp.mat33],
    contact_support_changed: wp.array[wp.int32],
):
    """Accumulate each body's enabled joint stiffness into its 6x6 diagonal block (dim = body_count).

    With neighboring bodies held, a linear stiffness ``K`` at arm ``r`` contributes ``K``,
    ``[r]_x K`` and ``-[r]_x K [r]_x`` to the linear, angular-linear and angular blocks.
    Rod stretch/shear uses the force solve's anchor arms. Rod bend/twist uses the solve's posed
    strain rows.
    Drive damping enters as ``target_kd / dt``. Mimic rows are added separately.
    A nonzero available limit multiplier adds elastic stiffness along its coordinate as a lagged
    support estimate. Structural joint damping is excluded. Bodies without joints keep their
    zero-initialized blocks.
    """
    body_id = wp.tid()
    if contact_support_changed:
        # One stamp per body and a shared early-out flag for the sweep.
        contact_support_changed[body_id] = 0
        if body_id == 0:
            contact_support_changed[contact_support_changed.shape[0] - 1] = 0
    num_joints = get_body_num_adjacent_joints(adjacency, body_id)
    if num_joints == 0:
        return
    h_ll = wp.mat33(0.0)
    h_al = wp.mat33(0.0)
    h_aa = wp.mat33(0.0)
    com_world = wp.transform_point(body_q[body_id], body_com[body_id])
    for local_joint in range(num_joints):
        # The adjacency lists only joints with constraint rows.
        joint_id = get_body_adjacent_joint_id(adjacency, body_id, local_joint)
        if not joint_enabled[joint_id]:
            continue
        c_dim = joint_constraint_dim[joint_id]
        c_start = joint_constraint_start[joint_id]
        parent_id = joint_parent[joint_id]
        X_wp = joint_X_p[joint_id]
        if parent_id >= 0:
            X_wp = body_q[parent_id] * X_wp
        q_wp = wp.transform_get_rotation(X_wp)

        jt = joint_type[joint_id]
        k_lin = wp.mat33(0.0)
        k_ang = wp.mat33(0.0)
        if jt == JointType.ROD:
            X_wc = body_q[joint_child[joint_id]] * joint_X_c[joint_id]
            stretch = wp.max(joint_material_k[c_start], 0.0)
            shear = wp.max(joint_material_k[c_start + 1], 0.0)
            # The isotropic share acts at each body's anchor. The remaining material rows act at the child anchor.
            k_lin = wp.min(stretch, shear) * wp.identity(3, float)
            if stretch != shear:
                t = quat_rotate_local_z(q_wp)
                if stretch > shear:
                    k_material = (stretch - shear) * wp.outer(t, t)
                else:
                    tx = wp.skew(t)
                    k_material = (shear - stretch) * (wp.transpose(tx) * tx)
                rx = wp.skew(wp.transform_get_translation(X_wc) - com_world)
                h_ll = h_ll + k_material
                h_al = h_al + rx * k_material
                h_aa = h_aa + wp.transpose(rx) * k_material * rx
            bend = wp.max(joint_material_k[c_start + 2], 0.0)
            twist = wp.max(joint_material_k[c_start + 3], 0.0)
            if bend > 0.0 or twist > 0.0:
                # The rod solve's bend/twist block for this body: the material stiffness on its posed strain rows.
                measure = measure_rod_bend_twist_z(q_wp, wp.transform_get_rotation(X_wc))
                jacobian = rod_bend_twist_jacobian_z_from_measure(measure, parent_id == body_id)
                k_ang = wp.transpose(jacobian) * _diag_mul_mat33(wp.vec3(bend, bend, twist), jacobian)
        else:
            linear_count = 0
            angular_count = 0
            if jt == JointType.PRISMATIC:
                linear_count = 1
            elif jt == JointType.REVOLUTE:
                angular_count = 1
            elif jt == JointType.D6:
                linear_count = joint_dof_dim[joint_id, 0]
                angular_count = joint_dof_dim[joint_id, 1]
            qd_start = joint_qd_start[joint_id]
            P_lin, P_ang = build_joint_projectors(jt, joint_axis, qd_start, linear_count, angular_count, q_wp)
            angular_covectors = wp.mat33(0.0)
            if jt == JointType.D6 and angular_count >= 2:
                X_wc = body_q[joint_child[joint_id]] * joint_X_c[joint_id]
                _, angular_covectors = eval_angular_coordinates(
                    joint_axis,
                    qd_start + linear_count,
                    angular_count,
                    q_wp,
                    wp.transform_get_rotation(X_wc),
                )
            if joint_material_k[c_start] > 0.0:
                k_lin = joint_material_k[c_start] * P_lin
            if c_dim > 1 and angular_count < 3 and joint_material_k[c_start + 1] > 0.0:
                if jt == JointType.D6 and angular_count == 2:
                    # The third D6 coordinate is the locked rotation.
                    locked = angular_covectors[2]
                    k_ang = joint_material_k[c_start + 1] * wp.outer(locked, locked)
                else:
                    k_ang = joint_material_k[c_start + 1] * P_ang
            for free_axis in range(linear_count + angular_count):
                dof = qd_start + free_axis
                k_drive = wp.max(joint_target_ke[dof], 0.0) + wp.max(joint_target_kd[dof], 0.0) * inv_dt
                # Available limit history estimates support along this coordinate.
                if joint_limit_lambda[dof] != 0.0:
                    k_drive = k_drive + wp.max(joint_limit_ke[dof], 0.0)
                if k_drive > 0.0:
                    if free_axis < linear_count:
                        axis_world = wp.normalize(wp.quat_rotate(q_wp, joint_axis[dof]))
                        k_lin = k_lin + k_drive * wp.outer(axis_world, axis_world)
                    else:
                        if angular_count == 1:
                            axis = wp.normalize(joint_axis[dof])
                        else:
                            axis = angular_covectors[free_axis - linear_count]
                        k_ang = k_ang + k_drive * wp.outer(axis, axis)
            if angular_count < 2 and wp.trace(k_ang) > 0.0:
                # These angular rows act on the rest-relative rotation vector.
                child_id = joint_child[joint_id]
                X_cj = joint_X_c[joint_id]
                X_wp_rest = joint_X_p[joint_id]
                if parent_id >= 0:
                    X_wp_rest = body_q_rest[parent_id] * X_wp_rest
                _, J_world = compute_kappa_and_jacobian(
                    q_wp,
                    wp.transform_get_rotation(body_q[child_id] * X_cj),
                    wp.transform_get_rotation(X_wp_rest),
                    wp.transform_get_rotation(body_q_rest[child_id] * X_cj),
                )
                k_ang = J_world * (k_ang * wp.transpose(J_world))

        # The joint's anchor on this body: the parent's side of the joint frame, or the child's.
        anchor = wp.transform_get_translation(X_wp)
        if parent_id != body_id:
            anchor = wp.transform_point(body_q[body_id], wp.transform_get_translation(joint_X_c[joint_id]))
        skew_r = wp.skew(anchor - com_world)
        h_ll = h_ll + k_lin
        h_al = h_al + skew_r * k_lin
        h_aa = h_aa + (k_ang - skew_r * k_lin * skew_r)
    body_joint_h_ll[body_id] = h_ll
    body_joint_h_al[body_id] = h_al
    body_joint_h_aa[body_id] = h_aa


@wp.kernel
def refresh_joint_material_params(
    joint_type: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_constraint_start: wp.array[wp.int32],
    joint_target_ke: wp.array[float],
    joint_target_kd: wp.array[float],
    joint_material_k: wp.array[float],
    joint_penalty_kd: wp.array[float],
):
    """Refresh Rod material stiffness and damping from joint DOF properties.

    Non-Rod joints take structural stiffness and damping from the solver-wide
    constants; the stepping kernels read their drive/limit coefficients live.
    """
    joint_id = wp.tid()
    jt = joint_type[joint_id]
    if jt != JointType.ROD:
        return

    c0 = joint_constraint_start[joint_id]
    dof0 = joint_qd_start[joint_id]
    for s in range(4):  # 0=stretch, 1=shear, 2=bend, 3=twist
        # Rod slots read the canonical DOFs: stretch = linear Z, shear = linear X,
        # bend = angular X, twist = angular Z.
        dof = dof0
        if s == 0:
            dof = dof0 + 2
        elif s == 1:
            dof = dof0
        elif s == 2:
            dof = dof0 + 3
        else:
            dof = dof0 + 5
        joint_material_k[c0 + s] = joint_target_ke[dof]
        joint_penalty_kd[c0 + s] = joint_target_kd[dof]


# -----------------------------
# Pre-iteration kernels (once per step)
# -----------------------------
@wp.kernel
def forward_step_rigid_bodies(
    # Inputs
    dt: float,
    gravity: wp.array[wp.vec3],
    body_world: wp.array[wp.int32],
    pose_rebaseline_mask: wp.array[wp.bool],
    body_f: wp.array[wp.spatial_vector],
    body_com: wp.array[wp.vec3],
    body_inertia: wp.array[wp.mat33],
    body_inv_mass: wp.array[float],
    body_inv_inertia: wp.array[wp.mat33],
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_q_prev: wp.array[wp.transform],
    body_inertia_q: wp.array[wp.transform],
    recovery_step_start_q: wp.array[wp.transform],
    recovery_body: wp.array[int],
):
    """
    Forward integration step for rigid bodies in SolverVBD.

    Args:
        dt: Time step [s].
        gravity: Gravity vector array (world frame).
        body_world: World index for each body.
        pose_rebaseline_mask: Per-world flags for the ``body_q_prev`` rebaseline below.
        body_f: External forces on bodies (spatial wrenches, world frame).
        body_com: Centers of mass (local body frame).
        body_inertia: Inertia tensors (local body frame).
        body_inv_mass: Inverse masses (0 for kinematic bodies).
        body_inv_inertia: Inverse inertia tensors (local body frame).
        body_q: Body transforms (input: start-of-step pose, output: integrated pose).
        body_qd: Body velocities (input: start-of-step velocity, output: integrated velocity).
        body_q_prev: Previous body transforms (output). Rebaselined to the current
            pre-step pose for worlds selected by ``pose_rebaseline_mask`` (first step
            after construction or reset); left unchanged otherwise.
        body_inertia_q: Inertial target body transforms for the rigid solve (output).
        recovery_step_start_q: Optional step-start poses for contact refreshes (output).
        recovery_body: Bodies whose initial primal iterate is the certified pose.
    """
    tid = wp.tid()

    world_idx = body_world[tid]
    q_current = body_q[tid]
    if recovery_step_start_q:
        recovery_step_start_q[tid] = q_current
    hold_pose = False
    if recovery_body:
        hold_pose = recovery_body[tid] != 0
        if hold_pose:
            recovery_body[tid] = 0
    if _world_selected(world_idx, pose_rebaseline_mask):
        # The constructor or reset() may precede state pose preparation.
        body_q_prev[tid] = q_current

    # Early exit for kinematic bodies (inv_mass == 0).
    inv_m = body_inv_mass[tid]
    if inv_m == 0.0:
        body_inertia_q[tid] = q_current
        return

    # Read body state (only for dynamic bodies)
    qd_current = body_qd[tid]
    f_current = body_f[tid]
    com_local = body_com[tid]
    I_local = body_inertia[tid]
    inv_I = body_inv_inertia[tid]
    world_g = gravity[world_idx]

    # Integrate rigid body motion (semi-implicit Euler, no angular damping)
    q_new, qd_new = integrate_rigid_body(
        q_current,
        qd_current,
        f_current,
        com_local,
        I_local,
        inv_m,
        inv_I,
        world_g,
        0.0,  # angular_damping = 0 (consistent with particle VBD)
        dt,
    )

    # Update current transform, velocity, and set inertial target
    # Keep the full unconstrained inertial target, including applied loads.
    # Start constrained iterations at the witness when prediction alone could
    # carry a deeply embedded body past its certified region.
    body_q[tid] = q_current if hold_pose else q_new
    body_qd[tid] = qd_new
    body_inertia_q[tid] = q_new


@wp.kernel
def build_body_body_contact_lists(
    rigid_contact_count: wp.array[int],
    rigid_contact_shape0: wp.array[int],
    rigid_contact_shape1: wp.array[int],
    shape_body: wp.array[wp.int32],
    body_inv_mass_effective: wp.array[float],
    body_colors: wp.array[wp.int32],
    body_contact_buffer_pre_alloc: int,
    body_contact_counts: wp.array[wp.int32],
    body_contact_indices: wp.array[wp.int32],
    body_contact_bodies: wp.array[wp.vec3i],
    body_contact_overflow_max: wp.array[wp.int32],
):
    """
    Build per-body contact lists for body-centric per-color contact evaluation.

    Each contact is listed only under its dynamic bodies (effective inverse
    mass > 0); static/kinematic bodies are skipped since VBD never moves them.
    Each entry also stores the contact's two body indices and whether both are
    dynamic bodies of one color, so the per-body walk needs no shape or body lookup.
    Overflow is tracked in body_contact_overflow_max for diagnostics.
    """
    t_id = wp.tid()
    if t_id >= rigid_contact_count[0]:
        return

    s0 = rigid_contact_shape0[t_id]
    s1 = rigid_contact_shape1[t_id]
    b0 = shape_body[s0] if s0 >= 0 else -1
    b1 = shape_body[s1] if s1 >= 0 else -1
    # 1 when both bodies are dynamic and share a color, so one color sweep moves both.
    same_color_pair = int(0)
    if b0 >= 0 and b1 >= 0:
        if body_inv_mass_effective[b0] > 0.0 and body_inv_mass_effective[b1] > 0.0:
            if body_colors[b0] == body_colors[b1]:
                same_color_pair = 1
    entry = wp.vec3i(b0, b1, same_color_pair)

    if b0 >= 0 and body_inv_mass_effective[b0] > 0.0:
        idx = wp.atomic_add(body_contact_counts, b0, 1)
        if idx < body_contact_buffer_pre_alloc:
            body_contact_indices[b0 * body_contact_buffer_pre_alloc + idx] = t_id
            body_contact_bodies[b0 * body_contact_buffer_pre_alloc + idx] = entry
        else:
            wp.atomic_max(body_contact_overflow_max, 0, idx + 1)

    if b1 >= 0 and body_inv_mass_effective[b1] > 0.0:
        idx = wp.atomic_add(body_contact_counts, b1, 1)
        if idx < body_contact_buffer_pre_alloc:
            body_contact_indices[b1 * body_contact_buffer_pre_alloc + idx] = t_id
            body_contact_bodies[b1 * body_contact_buffer_pre_alloc + idx] = entry
        else:
            wp.atomic_max(body_contact_overflow_max, 0, idx + 1)


@wp.kernel
def build_body_particle_contact_lists(
    body_particle_contact_count: wp.array[int],
    body_particle_contact_shape: wp.array[int],
    shape_body: wp.array[wp.int32],
    body_inv_mass_effective: wp.array[float],
    body_particle_contact_buffer_pre_alloc: int,
    body_particle_contact_counts: wp.array[wp.int32],
    body_particle_contact_indices: wp.array[wp.int32],
    body_particle_contact_overflow_max: wp.array[wp.int32],
):
    """
    Build per-body candidate lists independent of current force eligibility.

    Each contact is listed only if its body is dynamic (effective inverse
    mass > 0); static/kinematic bodies are skipped since VBD never moves them.
    Overflow is tracked in body_particle_contact_overflow_max for diagnostics.
    """
    tid = wp.tid()
    # Bucket every soft contact (particle + edge + face; single total count) by its rigid body, so
    # the per-body kernel drives all reactions from one adjacency list.
    if tid >= body_particle_contact_count[0]:
        return

    shape = body_particle_contact_shape[tid]
    body = shape_body[shape] if shape >= 0 else -1

    if body < 0 or body_inv_mass_effective[body] <= 0.0:
        return

    idx = wp.atomic_add(body_particle_contact_counts, body, 1)
    if idx < body_particle_contact_buffer_pre_alloc:
        body_particle_contact_indices[body * body_particle_contact_buffer_pre_alloc + idx] = tid
    else:
        wp.atomic_max(body_particle_contact_overflow_max, 0, idx + 1)


@wp.kernel
def check_contact_overflow(
    overflow_max: wp.array[wp.int32],
    buffer_size: int,
    contact_type: int,
):
    """Print a warning if per-body contact buffer overflowed. Launched with dim=1."""
    omax = overflow_max[0]
    if omax > buffer_size:
        if contact_type == 0:
            wp.printf(
                "Warning: Per-body rigid contact buffer overflowed %d > %d.\n",
                omax,
                buffer_size,
            )
        else:
            wp.printf(
                "Warning: Per-body particle contact buffer overflowed %d > %d; scanning all stored contacts.\n",
                omax,
                buffer_size,
            )


@wp.func
def _body_angular_mobility_scalar(body: int, body_inv_mass: wp.array[float], body_inv_inertia: wp.array[wp.mat33]):
    """Return the direction-averaged angular mobility of one dynamic body."""
    if body < 0 or body_inv_mass[body] <= 0.0:
        return 0.0

    inv_I = body_inv_inertia[body]
    return wp.trace(inv_I) / 3.0


@wp.func
def _joint_linear_rho_seed(
    parent: int,
    child: int,
    body_inv_mass: wp.array[float],
    inv_dt_sq: float,
):
    """Reduced-mass scalar seed; deliberately excludes anchor-arm mobility."""
    inv_m_eff = float(0.0)
    if parent >= 0:
        inv_m_eff = inv_m_eff + body_inv_mass[parent]
    if child >= 0:
        inv_m_eff = inv_m_eff + body_inv_mass[child]

    if inv_m_eff > 0.0:
        return inv_dt_sq / inv_m_eff
    return 0.0


@wp.func
def _joint_angular_rho_seed(
    parent: int,
    child: int,
    body_inv_mass: wp.array[float],
    body_inv_inertia: wp.array[wp.mat33],
    inv_dt_sq: float,
):
    """Mean angular-mobility scalar shared by all active angular directions."""
    angular_mobility = float(0.0)
    angular_mobility = angular_mobility + _body_angular_mobility_scalar(parent, body_inv_mass, body_inv_inertia)
    angular_mobility = angular_mobility + _body_angular_mobility_scalar(child, body_inv_mass, body_inv_inertia)

    if angular_mobility > 0.0:
        return inv_dt_sq / angular_mobility
    return 0.0


@wp.func
def _joint_axis_linear_support(
    parent: int,
    child: int,
    parent_pose: wp.transform,
    child_pose: wp.transform,
    parent_anchor: wp.transform,
    child_anchor: wp.transform,
    axis_world: wp.vec3,
    body_com: wp.array[wp.vec3],
    body_inv_mass: wp.array[float],
    body_inv_inertia: wp.array[wp.mat33],
    inv_dt_sq: float,
):
    """Return the scalar inverse-Delassus support of a translational axis."""
    w = 0.0
    if parent >= 0 and body_inv_mass[parent] > 0.0:
        axis_local = wp.quat_rotate_inv(wp.transform_get_rotation(parent_pose), axis_world)
        lever_local = wp.transform_get_translation(parent_anchor) - body_com[parent]
        moment_local = wp.cross(lever_local, axis_local)
        w = body_inv_mass[parent] + wp.dot(moment_local, body_inv_inertia[parent] * moment_local)
    if child >= 0 and body_inv_mass[child] > 0.0:
        axis_local = wp.quat_rotate_inv(wp.transform_get_rotation(child_pose), axis_world)
        lever_local = wp.transform_get_translation(child_anchor) - body_com[child]
        moment_local = wp.cross(lever_local, axis_local)
        w = w + body_inv_mass[child] + wp.dot(moment_local, body_inv_inertia[child] * moment_local)
    if w > 0.0:
        return inv_dt_sq / w
    return 0.0


@wp.func
def _joint_axis_angular_support(
    parent: int,
    child: int,
    parent_pose: wp.transform,
    child_pose: wp.transform,
    angular_gradient_world: wp.vec3,
    body_inv_mass: wp.array[float],
    body_inv_inertia: wp.array[wp.mat33],
    inv_dt_sq: float,
):
    """Return the scalar inverse-Delassus support of an angular axis."""
    w = 0.0
    if parent >= 0 and body_inv_mass[parent] > 0.0:
        gradient_local = wp.quat_rotate_inv(wp.transform_get_rotation(parent_pose), angular_gradient_world)
        w = wp.dot(gradient_local, body_inv_inertia[parent] * gradient_local)
    if child >= 0 and body_inv_mass[child] > 0.0:
        gradient_local = wp.quat_rotate_inv(wp.transform_get_rotation(child_pose), angular_gradient_world)
        w = w + wp.dot(gradient_local, body_inv_inertia[child] * gradient_local)
    if w > 0.0:
        return inv_dt_sq / w
    return 0.0


@wp.kernel
def init_rod_rest_bend_twist(
    joint_type: wp.array[int],
    joint_q_start: wp.array[int],
    joint_rest_q: wp.array[float],
    joint_rod_rest_kb_local: wp.array[wp.vec3],
    joint_rod_rest_twist: wp.array[float],
):
    """Precompute rod-joint rest angular deformation invariants."""
    j = wp.tid()
    joint_rod_rest_kb_local[j] = wp.vec3(0.0)
    joint_rod_rest_twist[j] = 0.0

    if joint_type[j] != JointType.ROD:
        return

    q_start = joint_q_start[j]
    q_wc_rest = wp.quat(
        joint_rest_q[q_start + 3],
        joint_rest_q[q_start + 4],
        joint_rest_q[q_start + 5],
        joint_rest_q[q_start + 6],
    )
    q_wc_rest = wp.normalize(q_wc_rest)

    # Rest DER bend (parent-local curvature binormal) and rest twist (transported
    # material spin), measured once so a pre-curved rest yields zero strain.
    rest_measure = measure_rod_bend_twist_z(wp.quat_identity(), q_wc_rest)
    joint_rod_rest_kb_local[j] = rest_measure.kb_world
    joint_rod_rest_twist[j] = rest_measure.twist


@wp.kernel
def step_joint_C0_lambda_rho(
    joint_type: wp.array[int],
    joint_world: wp.array[int],
    joint_enabled: wp.array[bool],
    joint_parent: wp.array[int],
    joint_child: wp.array[int],
    joint_X_p: wp.array[wp.transform],
    joint_X_c: wp.array[wp.transform],
    joint_axis: wp.array[wp.vec3],
    joint_qd_start: wp.array[int],
    joint_dof_dim: wp.array2d[int],
    joint_rod_rest_kb_local: wp.array[wp.vec3],
    joint_rod_rest_twist: wp.array[float],
    body_q: wp.array[wp.transform],
    body_q_prev: wp.array[wp.transform],
    body_q_rest: wp.array[wp.transform],
    joint_rest_angle: wp.array[float],
    pose_rebaseline_mask: wp.array[wp.bool],
    joint_constraint_start: wp.array[wp.int32],
    joint_constraint_dim: wp.array[wp.int32],
    lambda_retention: float,
    joint_material_k: wp.array[float],
    joint_target_ke: wp.array[float],
    joint_target_kd: wp.array[float],
    joint_limit_lower: wp.array[float],
    joint_limit_upper: wp.array[float],
    joint_limit_ke: wp.array[float],
    inv_dt_sq: float,
    body_com: wp.array[wp.vec3],
    body_inv_mass: wp.array[float],
    body_inv_inertia: wp.array[wp.mat33],
    joint_C0_lin: wp.array[wp.vec3],
    joint_C0_ang: wp.array[wp.vec3],
    joint_lambda_lin: wp.array[wp.vec3],
    joint_lambda_ang: wp.array[wp.vec3],
    joint_rho: wp.array[float],
    joint_drive_limit_support: wp.array[float],
    joint_drive_lambda: wp.array[float],
    joint_limit_lambda: wp.array[float],
    joint_angle_prev: wp.array[float],
):
    """Once-per-step joint setup before the iteration loop (dim = joint_count).

    Sole owner of hinge-angle history and all per-step joint maintenance:
      0. revolute and one-axis-D6 winding history (enabled or not; reset-selected
         worlds re-anchor near the rest coordinate, or by least violation of active limits narrower than a turn);
      1. compliant-ALM auto-``rho`` refresh for structural rows;
      2. directional support + multiplier retention for drive/limit rows;
      3. C0 snapshot + lambda retention for stabilized structural rows.

    Bilateral structural and drive auto-rho keep ``k_eff >= 0.9K`` in each local
    solve. Limit forces raise their directional support toward the same floor,
    capped by support plus the solver's structural stiffness; limit multipliers
    step at the support itself.
    """
    j = wp.tid()
    zero = wp.vec3(0.0)
    c_start = int(joint_constraint_start[j])
    c_dim = int(joint_constraint_dim[j])
    child = joint_child[j]
    parent = joint_parent[j]

    # body_q already holds the forward prediction for dynamic bodies, so use
    # body_q_prev there. Kinematic bodies are not integrated and may be caller-moved.
    jt = joint_type[j]
    ang_count = joint_dof_dim[j, 1]
    if (jt == JointType.REVOLUTE or (jt == JointType.D6 and ang_count == 1)) and child >= 0:
        X_wp = joint_X_p[j]
        X_wp_rest = X_wp
        if parent >= 0:
            parent_pose = body_q_prev[parent] if body_inv_mass[parent] > 0.0 else body_q[parent]
            X_wp = parent_pose * X_wp
            X_wp_rest = body_q_rest[parent] * X_wp_rest
        child_pose = body_q_prev[child] if body_inv_mass[child] > 0.0 else body_q[child]
        X_wc = child_pose * joint_X_c[j]
        X_wc_rest = body_q_rest[child] * joint_X_c[j]
        dof = joint_qd_start[j]
        if jt == JointType.D6:
            dof = dof + joint_dof_dim[j, 0]
        kappa = compute_kappa(X_wp.q, X_wc.q, X_wp_rest.q, X_wc_rest.q)
        angle = wp.dot(kappa, wp.normalize(joint_axis[dof])) + joint_rest_angle[dof]
        reference = joint_angle_prev[dof]
        # Re-anchor winding after construction or reset instead of retaining old turns.
        if _world_selected(joint_world[j], pose_rebaseline_mask):
            reference = _anchor_hinge_angle(
                angle, joint_rest_angle[dof], joint_limit_lower[dof], joint_limit_upper[dof], joint_limit_ke[dof]
            )
        joint_angle_prev[dof] = _unwrap_hinge_angle(angle, reference)

    # Auto-rho refresh has no enabled gate; a disabled joint's rho is unused.
    if c_dim > 0 and child >= 0:
        jt = joint_type[j]
        if jt == JointType.ROD:
            linear_support = _joint_linear_rho_seed(parent, child, body_inv_mass, inv_dt_sq)
            angular_support = _joint_angular_rho_seed(parent, child, body_inv_mass, body_inv_inertia, inv_dt_sq)
            joint_rho[c_start] = _bilateral_auto_rho(linear_support, joint_material_k[c_start])
            joint_rho[c_start + 1] = _bilateral_auto_rho(linear_support, joint_material_k[c_start + 1])
            joint_rho[c_start + 2] = _bilateral_auto_rho(angular_support, joint_material_k[c_start + 2])
            joint_rho[c_start + 3] = _bilateral_auto_rho(angular_support, joint_material_k[c_start + 3])
        else:
            if joint_material_k[c_start] > 0.0:
                linear_support = _joint_linear_rho_seed(parent, child, body_inv_mass, inv_dt_sq)
                joint_rho[c_start] = _structural_joint_auto_rho(linear_support, joint_material_k[c_start])

            if c_dim > 1 and joint_material_k[c_start + 1] > 0.0:
                angular_support = _joint_angular_rho_seed(parent, child, body_inv_mass, body_inv_inertia, inv_dt_sq)
                joint_rho[c_start + 1] = _structural_joint_auto_rho(angular_support, joint_material_k[c_start + 1])

    # Free DOFs use their exact scalar support; structural vec3 slots use
    # the isotropic seeds above.
    jt = joint_type[j]
    linear_count = 0
    angular_count = 0
    if jt == JointType.PRISMATIC:
        linear_count = 1
    elif jt == JointType.REVOLUTE:
        angular_count = 1
    elif jt == JointType.D6:
        linear_count = joint_dof_dim[j, 0]
        angular_count = joint_dof_dim[j, 1]

    qd_start = joint_qd_start[j]
    has_material_row = bool(False)
    has_angular_material_row = bool(False)
    for axis in range(linear_count + angular_count):
        dof = qd_start + axis
        joint_drive_limit_support[dof] = 0.0
        if _drive_limit_needs_support(
            dof,
            joint_target_ke,
            joint_target_kd,
            joint_limit_lower,
            joint_limit_upper,
            joint_limit_ke,
        ):
            has_material_row = True
            if axis >= linear_count:
                has_angular_material_row = True
            if joint_enabled[j] and child >= 0:
                joint_drive_lambda[dof] = lambda_retention * joint_drive_lambda[dof]
                joint_limit_lambda[dof] = lambda_retention * joint_limit_lambda[dof]
            else:
                joint_drive_lambda[dof] = 0.0
                joint_limit_lambda[dof] = 0.0
        else:
            joint_drive_lambda[dof] = 0.0
            joint_limit_lambda[dof] = 0.0

    if joint_enabled[j] and child >= 0 and has_material_row:
        parent_pose = wp.transform_identity()
        if parent >= 0:
            parent_pose = body_q_prev[parent]
        child_pose = body_q_prev[child]
        X_wp = parent_pose * joint_X_p[j]
        X_wc = child_pose * joint_X_c[j]
        q_wp = wp.transform_get_rotation(X_wp)
        q_wc = wp.transform_get_rotation(X_wc)
        for axis in range(linear_count):
            dof = qd_start + axis
            if _drive_limit_needs_support(
                dof,
                joint_target_ke,
                joint_target_kd,
                joint_limit_lower,
                joint_limit_upper,
                joint_limit_ke,
            ):
                axis_world = wp.normalize(wp.quat_rotate(q_wp, joint_axis[dof]))
                joint_drive_limit_support[dof] = _joint_axis_linear_support(
                    parent,
                    child,
                    parent_pose,
                    child_pose,
                    joint_X_p[j],
                    joint_X_c[j],
                    axis_world,
                    body_com,
                    body_inv_mass,
                    body_inv_inertia,
                    inv_dt_sq,
                )

        if has_angular_material_row:
            q_wp_rest = wp.transform_get_rotation((body_q_rest[parent] * joint_X_p[j]) if parent >= 0 else joint_X_p[j])
            q_wc_rest = wp.transform_get_rotation(body_q_rest[child] * joint_X_c[j])
            _kappa, angular_jacobian_world = compute_joint_kappa_and_jacobian(
                joint_axis, qd_start + linear_count, angular_count, q_wp, q_wc, q_wp_rest, q_wc_rest
            )
            for axis in range(angular_count):
                dof = qd_start + linear_count + axis
                if _drive_limit_needs_support(
                    dof,
                    joint_target_ke,
                    joint_target_kd,
                    joint_limit_lower,
                    joint_limit_upper,
                    joint_limit_ke,
                ):
                    gradient_world = angular_jacobian_world * wp.normalize(joint_axis[dof])
                    joint_drive_limit_support[dof] = _joint_axis_angular_support(
                        parent,
                        child,
                        parent_pose,
                        child_pose,
                        gradient_world,
                        body_inv_mass,
                        body_inv_inertia,
                        inv_dt_sq,
                    )

    # C0 snapshot + lambda retention for stabilized structural slots.
    if not joint_enabled[j] or c_dim == 0 or child < 0:
        joint_C0_lin[j] = zero
        joint_lambda_lin[j] = zero
        joint_C0_ang[j] = zero
        joint_lambda_ang[j] = zero
        return

    jt = joint_type[j]

    # Rod joints have four structural slots, but AL state is stored as two vec3
    # blocks: linear = stretch/shear, angular = bend/twist.
    if jt == JointType.ROD:
        stretch_idx = c_start
        shear_idx = c_start + 1
        bend_idx = c_start + 2
        twist_idx = c_start + 3

        has_linear = int(0)
        has_angular = int(0)
        if joint_material_k[stretch_idx] > 0.0 or joint_material_k[shear_idx] > 0.0:
            has_linear = 1
        if joint_material_k[bend_idx] > 0.0 or joint_material_k[twist_idx] > 0.0:
            has_angular = 1

        if has_linear == 0 and has_angular == 0:
            joint_C0_lin[j] = zero
            joint_lambda_lin[j] = zero
            joint_C0_ang[j] = zero
            joint_lambda_ang[j] = zero
            return

        if parent >= 0:
            X_wp = body_q_prev[parent] * joint_X_p[j]
        else:
            X_wp = joint_X_p[j]
        X_wc = body_q_prev[child] * joint_X_c[j]

        if has_linear == 1:
            x_p = wp.transform_get_translation(X_wp)
            x_c = wp.transform_get_translation(X_wc)
            # Parent-material residual: [shear_x, shear_y, stretch_z].
            joint_C0_lin[j] = wp.quat_rotate_inv(wp.transform_get_rotation(X_wp), x_c - x_p)
            joint_lambda_lin[j] = joint_lambda_lin[j] * lambda_retention
        else:
            joint_C0_lin[j] = zero
            joint_lambda_lin[j] = zero

        if has_angular == 1:
            q_wp = wp.transform_get_rotation(X_wp)
            q_wc = wp.transform_get_rotation(X_wc)
            joint_C0_ang[j] = compute_geometric_rod_kappa_cached_z(
                q_wp,
                q_wc,
                joint_rod_rest_kb_local[j],
                joint_rod_rest_twist[j],
            )
            joint_lambda_ang[j] = joint_lambda_ang[j] * lambda_retention
        else:
            joint_C0_ang[j] = zero
            joint_lambda_ang[j] = zero
        return

    # Non-rod joints have at most two structural slots here; drive/limit
    # slots are maintained separately.
    has_linear = int(0)
    has_angular = int(0)
    if joint_material_k[c_start] > 0.0:
        has_linear = 1
    if c_dim > 1 and joint_material_k[c_start + 1] > 0.0:
        has_angular = 1

    if has_linear == 0 and has_angular == 0:
        joint_C0_lin[j] = zero
        joint_lambda_lin[j] = zero
        joint_C0_ang[j] = zero
        joint_lambda_ang[j] = zero
        return

    if parent >= 0:
        X_wp = body_q_prev[parent] * joint_X_p[j]
    else:
        X_wp = joint_X_p[j]
    X_wc = body_q_prev[child] * joint_X_c[j]

    if has_linear == 1:
        x_p = wp.transform_get_translation(X_wp)
        x_c = wp.transform_get_translation(X_wc)
        joint_C0_lin[j] = x_c - x_p
        joint_lambda_lin[j] = joint_lambda_lin[j] * lambda_retention
    else:
        joint_C0_lin[j] = zero
        joint_lambda_lin[j] = zero

    if has_angular == 1:
        q_wp = wp.transform_get_rotation(X_wp)
        q_wc = wp.transform_get_rotation(X_wc)
        if parent >= 0:
            X_wp_rest = body_q_rest[parent] * joint_X_p[j]
        else:
            X_wp_rest = joint_X_p[j]
        X_wc_rest = body_q_rest[child] * joint_X_c[j]
        q_wp_rest = wp.transform_get_rotation(X_wp_rest)
        q_wc_rest = wp.transform_get_rotation(X_wc_rest)
        ang_count = int(0)
        if jt == JointType.D6:
            ang_count = joint_dof_dim[j, 1]
        kappa, _J_world = compute_joint_kappa_and_jacobian(
            joint_axis, joint_qd_start[j] + joint_dof_dim[j, 0], ang_count, q_wp, q_wc, q_wp_rest, q_wc_rest
        )
        joint_C0_ang[j] = kappa
        joint_lambda_ang[j] = joint_lambda_ang[j] * lambda_retention
    else:
        joint_C0_ang[j] = zero
        joint_lambda_ang[j] = zero


@wp.kernel
def init_body_body_contacts_cold(
    rigid_contact_count: wp.array[int],
    rigid_contact_shape0: wp.array[int],
    rigid_contact_shape1: wp.array[int],
    shape_material_ke: wp.array[float],
    shape_material_kd: wp.array[float],
    shape_material_mu: wp.array[float],
    shape_material_mu_torsional: wp.array[float],
    shape_material_mu_rolling: wp.array[float],
    shape_material_friction_mode: wp.array[wp.int32],
    # Outputs
    contact_lambda: wp.array[wp.vec3],
    contact_lambda_normal: wp.array[float],
    contact_material_kd: wp.array[float],
    contact_material_mu: wp.array[wp.vec3],
    contact_material_ke: wp.array[float],
):
    """Cold-start the linear multiplier and cache the material properties averaged from both shapes.

    Rho has a single owner: the per-step setup
    kernel ``step_body_body_contact_C0_lambda`` resolves it every step.
    """
    i = wp.tid()
    contact_lambda[i] = wp.vec3()
    contact_lambda_normal[i] = 0.0
    if i >= rigid_contact_count[0]:
        return

    shape_id_0 = rigid_contact_shape0[i]
    shape_id_1 = rigid_contact_shape1[i]
    if shape_id_0 < 0 or shape_id_1 < 0:
        return

    avg_ke, avg_kd, avg_mu, avg_mu_torsional, avg_mu_rolling = _average_rigid_contact_material(
        shape_material_ke[shape_id_0],
        shape_material_kd[shape_id_0],
        shape_material_mu[shape_id_0],
        shape_material_mu_torsional[shape_id_0],
        shape_material_mu_rolling[shape_id_0],
        shape_material_ke[shape_id_1],
        shape_material_kd[shape_id_1],
        shape_material_mu[shape_id_1],
        shape_material_mu_torsional[shape_id_1],
        shape_material_mu_rolling[shape_id_1],
        contact_friction_mode(shape_material_friction_mode, shape_id_0, shape_id_1),
    )

    contact_material_kd[i] = avg_kd
    contact_material_mu[i] = wp.vec3(avg_mu, avg_mu_torsional, avg_mu_rolling)
    contact_material_ke[i] = avg_ke


@wp.kernel
def init_body_body_contacts_alm(
    # Dimensioning
    rigid_contact_count: wp.array[int],
    # Constraint data
    rigid_contact_shape0: wp.array[int],
    rigid_contact_shape1: wp.array[int],
    rigid_contact_normal: wp.array[wp.vec3],
    # Material
    shape_material_ke: wp.array[float],
    shape_material_kd: wp.array[float],
    shape_material_mu: wp.array[float],
    shape_material_mu_torsional: wp.array[float],
    shape_material_mu_rolling: wp.array[float],
    shape_material_friction_mode: wp.array[wp.int32],
    restore_compliant_tangent_warmstart: int,
    defer_friction_projection: bool,
    # Pipeline-owned correspondence and VBD-owned cross-step state
    match_index: wp.array[wp.int32],
    match_generation: wp.array[wp.int32],
    contact_generation: wp.array[wp.int32],
    contact_buffer_id: int,
    history: RigidContactHistory,
    history_frame: wp.array[wp.int32],
    # Optional reset context; a null pending array disables masked invalidation.
    contact_history_reset_pending: wp.array[wp.int32],
    contact_history_reset_mask: wp.array[wp.bool],
    shape_world: wp.array[wp.int32],
    shape_body: wp.array[wp.int32],
    body_world: wp.array[wp.int32],
    # Outputs
    contact_lambda: wp.array[wp.vec3],
    contact_lambda_normal: wp.array[float],
    contact_lambda_angular: wp.array[wp.vec3],
    contact_material_kd: wp.array[float],
    contact_material_mu: wp.array[wp.vec3],
    contact_material_ke: wp.array[float],
):
    """Warm-start body-body contact state from the snapshotted contact set.

    Each row restores from the history row :func:`_contact_history_slot` names (its
    own row on the same contact set, else its match index when the indices refer to
    the snapshotted set) and starts cold otherwise.

    Always restore matched ``lambda_n``; with ``latest`` matching also
    restore ``lambda_t``. Sticky matching keeps tangent memory in
    the replayed material anchor (via C0), not in ``lambda_t``. Matched contacts
    restore angular multipliers in the current contact frame. At a step start,
    clamp restored friction against the retained elastic normal load. An in-step
    refresh of closing-damped rows defers that clamp to the immediately following
    :func:`step_body_body_contact_C0_lambda`, which has the geometry needed for
    the current total normal load. No solve or force export occurs between them.
    """
    i = wp.tid()
    if i >= rigid_contact_count[0]:
        return

    # Every unmatched row remains zero; matched multiplier paths overwrite it.
    contact_lambda[i] = wp.vec3(0.0)
    contact_lambda_normal[i] = 0.0
    contact_lambda_angular[i] = wp.vec3(0.0)
    s0 = rigid_contact_shape0[i]
    s1 = rigid_contact_shape1[i]
    if s0 < 0 or s1 < 0:
        return

    avg_ke, avg_kd, avg_mu, avg_mu_torsional, avg_mu_rolling = _average_rigid_contact_material(
        shape_material_ke[s0],
        shape_material_kd[s0],
        shape_material_mu[s0],
        shape_material_mu_torsional[s0],
        shape_material_mu_rolling[s0],
        shape_material_ke[s1],
        shape_material_kd[s1],
        shape_material_mu[s1],
        shape_material_mu_torsional[s1],
        shape_material_mu_rolling[s1],
        contact_friction_mode(shape_material_friction_mode, s0, s1),
    )
    contact_material_ke[i] = avg_ke
    contact_material_kd[i] = avg_kd
    contact_material_mu[i] = wp.vec3(avg_mu, avg_mu_torsional, avg_mu_rolling)

    slot = _contact_history_slot(i, match_index, match_generation, contact_generation, contact_buffer_id, history_frame)
    # Drop the saved match for reset-selected worlds so they cold-start instead
    # of warm-starting from pre-reset history.
    if slot >= 0 and contact_history_reset_pending:
        if contact_history_reset_pending[0] != 0:
            if _contact_world_selected(s0, s1, shape_world, shape_body, body_world, contact_history_reset_mask):
                slot = -1

    if slot >= 0:
        lam_hist = history.lambda_[slot]
        n_new = rigid_contact_normal[i]
        n_old = history.normal[slot]
        lam_n = history.lambda_normal[slot]
        normal_load = wp.max(lam_n, 0.0)
        defer_projection = defer_friction_projection and avg_kd > 0.0 and avg_ke > 0.0 and not wp.isinf(avg_ke)
        lam_new = n_new * lam_n
        if restore_compliant_tangent_warmstart == 1:
            lam_t_old = lam_hist - n_old * lam_n
            lam_t_new = lam_t_old - n_new * wp.dot(lam_t_old, n_new)
            if not defer_projection:
                lam_t_new = _project_coulomb_tangent(
                    lam_t_new,
                    wp.length(lam_t_new),
                    avg_mu * normal_load,
                )
            lam_new += lam_t_new
        contact_lambda[i] = lam_new
        contact_lambda_normal[i] = lam_n
        lam_angular_hist = history.lambda_angular[slot]
        lam_torsional = n_new * wp.dot(lam_angular_hist, n_old)
        lam_rolling = lam_angular_hist - n_old * wp.dot(lam_angular_hist, n_old)
        lam_rolling = lam_rolling - n_new * wp.dot(lam_rolling, n_new)
        lam_angular_new = lam_torsional + lam_rolling
        if not defer_projection:
            lam_angular_new = _project_angular_friction(
                lam_angular_new,
                n_new,
                avg_mu_torsional * normal_load,
                avg_mu_rolling * normal_load,
            )
        contact_lambda_angular[i] = lam_angular_new


@wp.kernel
def clamp_reused_contact_friction(
    rigid_contact_count: wp.array[int],
    rigid_contact_normal: wp.array[wp.vec3],
    contact_material_mu: wp.array[wp.vec3],
    contact_lambda_normal: wp.array[float],
    contact_lambda: wp.array[wp.vec3],
    contact_lambda_angular: wp.array[wp.vec3],
):
    """Bound in-place friction by the retained normal force before step-start seed rescaling."""
    i = wp.tid()
    if i >= rigid_contact_count[0]:
        return
    n = rigid_contact_normal[i]
    lam = contact_lambda[i]
    normal_load = contact_lambda_normal[i]
    if normal_load <= 0.0:
        return  # Frame setup drops unsupported warm starts.
    mu = contact_material_mu[i]
    tangent = lam - n * normal_load
    length = wp.length(tangent)
    if length > mu[0] * normal_load:
        contact_lambda[i] = n * normal_load + _project_coulomb_tangent(tangent, length, mu[0] * normal_load)
    torque = contact_lambda_angular[i]
    torsion = wp.dot(torque, n)
    if wp.abs(torsion) > mu[1] * normal_load or wp.length(torque - n * torsion) > mu[2] * normal_load:
        contact_lambda_angular[i] = _project_angular_friction(torque, n, mu[1] * normal_load, mu[2] * normal_load)


@wp.kernel
def snapshot_body_body_contact_history(
    rigid_contact_count: wp.array[int],
    rigid_contact_normal: wp.array[wp.vec3],
    contact_lambda: wp.array[wp.vec3],
    contact_lambda_normal: wp.array[float],
    contact_lambda_angular: wp.array[wp.vec3],
    contact_generation: wp.array[wp.int32],
    contact_buffer_id: int,
    # Persistent outputs, in RigidContactHistory order
    prev_lambda: wp.array[wp.vec3],
    prev_lambda_normal: wp.array[float],
    prev_lambda_angular: wp.array[wp.vec3],
    prev_normal: wp.array[wp.vec3],
    history_frame: wp.array[wp.int32],
):
    """Snapshot post-iteration contact state by contact row.

    Also records ``[buffer id, contact generation]`` of the contact set in
    ``history_frame`` on the device, so captured graphs replay it; restoring checks
    that the match indices refer to this set (:func:`_contact_history_slot`).
    """
    i = wp.tid()
    if i == 0:
        history_frame[0] = contact_buffer_id
        history_frame[1] = contact_generation[0]
    if i >= rigid_contact_count[0]:
        return

    prev_lambda[i] = contact_lambda[i]
    prev_lambda_normal[i] = contact_lambda_normal[i]
    prev_normal[i] = rigid_contact_normal[i]
    prev_lambda_angular[i] = contact_lambda_angular[i]


@wp.kernel
def refresh_body_body_contact_normal_rho(
    rigid_contact_count: wp.array[int],
    rigid_contact_shape0: wp.array[int],
    rigid_contact_shape1: wp.array[int],
    rigid_contact_point0: wp.array[wp.vec3],
    rigid_contact_point1: wp.array[wp.vec3],
    rigid_contact_normal: wp.array[wp.vec3],
    rigid_contact_margin0: wp.array[float],
    rigid_contact_margin1: wp.array[float],
    shape_body: wp.array[int],
    body_inv_mass: wp.array[float],
    body_inv_inertia: wp.array[wp.mat33],
    body_com: wp.array[wp.vec3],
    body_joint_h_ll: wp.array[wp.mat33],
    body_joint_h_al: wp.array[wp.mat33],
    body_joint_h_aa: wp.array[wp.mat33],
    body_contact_buffer_pre_alloc: int,
    body_contact_counts: wp.array[wp.int32],
    body_contact_indices: wp.array[wp.int32],
    body_q: wp.array[wp.transform],
    inv_dt_sq: float,
    contact_material_ke: wp.array[float],
    recovery: MeshRecoveryData,
    contact_generation: wp.array[int],
    support_stamp: int,
    contact_support_changed: wp.array[wp.int32],
    contact_normal_rho: wp.array[float],
    contact_counted: wp.array[wp.uint8],
):
    """Recompute the normal contact weight of rows on jointed bodies from the current poses.

    A jointed body's weight counts the contacts that hold it. The step start sets it before any
    sweep, so a holder that closes during the early sweeps is missing there; this pass sees it.
    Rows without a jointed endpoint retain their setup weight until the next contact refresh.
    """
    any_slot = contact_support_changed.shape[0] - 1
    if contact_support_changed[any_slot] != support_stamp:
        return
    i = wp.tid()
    if i >= rigid_contact_count[0] or contact_normal_rho[i] <= 0.0:
        return
    s0 = rigid_contact_shape0[i]
    s1 = rigid_contact_shape1[i]
    body0 = shape_body[s0] if s0 >= 0 else -1
    body1 = shape_body[s1] if s1 >= 0 else -1
    # Only update newly supported jointed endpoints and their supporting contacts here.
    refresh = bool(False)
    for side in range(2):
        body = body0 if side == 0 else body1
        if body < 0 or body_inv_mass[body] <= 0.0:
            continue
        if wp.trace(body_joint_h_ll[body]) + wp.trace(body_joint_h_aa[body]) <= 0.0:
            continue
        if contact_support_changed[body] == support_stamp:
            refresh = True
            break
        for slot in range(wp.min(body_contact_counts[body], body_contact_buffer_pre_alloc)):
            j = body_contact_indices[body * body_contact_buffer_pre_alloc + slot]
            a = rigid_contact_shape0[j]
            b = rigid_contact_shape1[j]
            if a >= 0 and b >= 0:
                other = shape_body[a] if shape_body[b] == body else shape_body[b]
                if other >= 0 and contact_support_changed[other] == support_stamp:
                    refresh = True
                    break
    if not refresh:
        return
    normal_support = _contact_conditioning_scale(
        s0,
        s1,
        rigid_contact_point0[i],
        rigid_contact_point1[i],
        rigid_contact_normal[i],
        shape_body,
        body_q,
        body_com,
        body_inv_mass,
        body_inv_inertia,
        body_joint_h_ll,
        body_joint_h_al,
        body_joint_h_aa,
        i,
        body_contact_buffer_pre_alloc,
        body_contact_counts,
        body_contact_indices,
        rigid_contact_shape0,
        rigid_contact_shape1,
        rigid_contact_point0,
        rigid_contact_point1,
        rigid_contact_normal,
        rigid_contact_margin0,
        rigid_contact_margin1,
        contact_material_ke,
        recovery,
        contact_generation,
        inv_dt_sq,
        0.0,
    )
    # A holder seen at the step start or here counts: the weight only rises within a step. A lower
    # weight would lengthen the reach of the row's stored force (force over weight).
    refreshed = _contact_auto_normal_rho(normal_support, contact_material_ke[i])
    contact_normal_rho[i] = wp.max(contact_normal_rho[i], refreshed)
    point0 = wp.transform_point(body_q[body0], rigid_contact_point0[i]) if body0 >= 0 else rigid_contact_point0[i]
    point1 = wp.transform_point(body_q[body1], rigid_contact_point1[i]) if body1 >= 0 else rigid_contact_point1[i]
    sep = contact_surface_separation(
        point0, point1, rigid_contact_normal[i], rigid_contact_margin0[i], rigid_contact_margin1[i]
    )
    contact_counted[i] = wp.uint8(1) if sep <= 0.0 else wp.uint8(0)


@wp.func
def _body_impact_support(
    body_id: int,
    ref_n_out: wp.vec3,
    dt_step: float,
    ref_cap: float,
    body_contact_buffer_pre_alloc: int,
    body_contact_counts: wp.array[wp.int32],
    body_contact_indices: wp.array[wp.int32],
    rigid_contact_shape0: wp.array[int],
    rigid_contact_shape1: wp.array[int],
    rigid_contact_point0: wp.array[wp.vec3],
    rigid_contact_point1: wp.array[wp.vec3],
    rigid_contact_normal: wp.array[wp.vec3],
    rigid_contact_margin0: wp.array[float],
    rigid_contact_margin1: wp.array[float],
    contact_material_ke: wp.array[float],
    shape_body: wp.array[int],
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_com: wp.array[wp.vec3],
    body_inv_mass: wp.array[float],
    body_inv_inertia: wp.array[wp.mat33],
    recovery: MeshRecoveryData,
    contact_generation: wp.array[int],
):
    """Estimate impact support from the spread and closing travel of nearly parallel contacts.

    Scale each contribution by its stiffness up to the reference cap. A very soft
    pad then changes the weight gradually. Exclude active mesh recovery rows.
    """
    num_c = wp.min(body_contact_counts[body_id], body_contact_buffer_pre_alloc)
    # The impact floor requires strictly more than one effective supporting point.
    if num_c <= 1:
        return 0.0
    twist = body_qd[body_id]
    vel = wp.spatial_top(twist)
    omega = wp.spatial_bottom(twist)
    pose = body_q[body_id]
    rot = wp.transform_get_rotation(pose)
    com_world = wp.transform_point(pose, body_com[body_id])
    has_recovery = recovery.keys.shape[0] > 0
    gen = contact_generation[0] if has_recovery else 0
    eff_cnt = float(0.0)
    normal_moment_sum = wp.vec3(0.0)
    rot_m = wp.quat_to_matrix(rot)
    inv_inertia_world = rot_m * body_inv_inertia[body_id] * wp.transpose(rot_m)
    moment_square_sum = float(0.0)
    travel = float(0.0)
    compression = float(0.0)
    for slot_idx in range(num_c):
        j = body_contact_indices[body_id * body_contact_buffer_pre_alloc + slot_idx]
        sj0 = rigid_contact_shape0[j]
        sj1 = rigid_contact_shape1[j]
        ke_j = contact_material_ke[j]
        if sj0 < 0 or sj1 < 0 or ke_j <= 0.0:
            continue
        bj0 = shape_body[sj0]
        bj1 = shape_body[sj1]
        nj = rigid_contact_normal[j]
        if has_recovery:
            pose0 = body_q[bj0] if bj0 >= 0 else wp.transform_identity()
            pose1 = body_q[bj1] if bj1 >= 0 else wp.transform_identity()
            if active_recovery_contact(recovery, gen, sj0, sj1, pose0, pose1, nj) != -1:
                continue
        on0 = bj0 == body_id
        other = bj1 if on0 else bj0
        pj0 = wp.transform_point(body_q[bj0], rigid_contact_point0[j]) if bj0 >= 0 else rigid_contact_point0[j]
        pj1 = wp.transform_point(body_q[bj1], rigid_contact_point1[j]) if bj1 >= 0 else rigid_contact_point1[j]
        sep = contact_surface_separation(pj0, pj1, nj, rigid_contact_margin0[j], rigid_contact_margin1[j])
        if other >= 0 and body_inv_mass[other] > 0.0:
            if sep <= 0.0:
                return 0.0
            continue
        n_out = -nj if on0 else nj
        if wp.dot(n_out, ref_n_out) < 0.99:
            continue
        pt_mov = pj0 if on0 else pj1
        lever = pt_mov - com_world
        v_other = wp.vec3(0.0)
        if other >= 0:
            twist_other = body_qd[other]
            pt_other = pj1 if on0 else pj0
            com_other = wp.transform_point(body_q[other], body_com[other])
            v_other = wp.spatial_top(twist_other) + wp.cross(wp.spatial_bottom(twist_other), pt_other - com_other)
        vn = wp.dot(vel + wp.cross(omega, lever) - v_other, n_out)
        if vn < 0.0 and -vn * dt_step > wp.abs(sep):
            w_j = wp.clamp(ke_j / ref_cap, 0.0, 1.0)
            travel += w_j * (-vn * dt_step)
            compression += w_j * (-vn * dt_step - wp.max(sep, 0.0))
            eff_cnt += w_j
            moment = wp.cross(lever, n_out)
            moment_square_sum += w_j * wp.dot(moment, inv_inertia_world * moment)
            normal_moment_sum = normal_moment_sum + w_j * moment
    if eff_cnt <= 1.0:
        return 0.0
    # A pair of nearly coincident points can act like a single off-center hit.
    # Require the angular spread of the patch to cover the resultant offset.
    mean_moment = normal_moment_sum / eff_cnt
    angular = wp.dot(mean_moment, inv_inertia_world * mean_moment)
    spread = moment_square_sum / eff_cnt - angular
    # Limit rotation from arresting the incoming translation to the energy
    # scale of the predicted motion after touch.
    fraction = compression / travel
    if angular > wp.min(spread, fraction * fraction * body_inv_mass[body_id]):
        return 0.0
    return eff_cnt


@wp.kernel
def step_body_body_contact_C0_lambda(
    rigid_contact_count: wp.array[int],
    rigid_contact_shape0: wp.array[int],
    rigid_contact_shape1: wp.array[int],
    rigid_contact_point0: wp.array[wp.vec3],
    rigid_contact_point1: wp.array[wp.vec3],
    rigid_contact_offset0: wp.array[wp.vec3],
    rigid_contact_offset1: wp.array[wp.vec3],
    rigid_contact_normal: wp.array[wp.vec3],
    rigid_contact_margin0: wp.array[float],
    rigid_contact_margin1: wp.array[float],
    shape_body: wp.array[int],
    body_flags: wp.array[int],
    body_inv_mass: wp.array[float],
    body_inv_inertia: wp.array[wp.mat33],
    body_com: wp.array[wp.vec3],
    body_structural_k: wp.array[float],
    body_joint_h_ll: wp.array[wp.mat33],
    body_joint_h_al: wp.array[wp.mat33],
    body_joint_h_aa: wp.array[wp.mat33],
    body_contact_buffer_pre_alloc: int,
    body_contact_counts: wp.array[wp.int32],
    body_contact_indices: wp.array[wp.int32],
    proxy_flag: int,
    body_q: wp.array[wp.transform],
    lambda_retention: float,
    inv_dt_sq: float,
    contact_material_ke: wp.array[float],
    normal_alpha: float,
    recovery: MeshRecoveryData,
    contact_generation: wp.array[int],
    step_start_q: wp.array[wp.transform],
    recovery_body: wp.array[int],
    contact_material_mu: wp.array[wp.vec3],
    contact_material_kd: wp.array[float],
    mid_step: bool,
    encode_warm_start: bool,
    body_q_prev: wp.array[wp.transform],
    body_world: wp.array[wp.int32],
    pose_rebaseline_mask: wp.array[wp.bool],
    body_qd: wp.array[wp.spatial_vector],
    # In/out
    contact_normal_rho: wp.array[float],
    contact_C0: wp.array[wp.vec4],
    contact_lambda: wp.array[wp.vec3],
    contact_lambda_normal: wp.array[float],
    contact_tangent_rho: wp.array[wp.mat22],
    contact_torsional_rho: wp.array[float],
    contact_rolling_rho: wp.array[wp.mat22],
    contact_lambda_angular: wp.array[wp.vec3],
    contact_start_compression: wp.array[float],
    contact_applied: wp.array[wp.uint8],
    contact_counted: wp.array[wp.uint8],
):
    """Apply per-step lambda retention and refresh contact C0 and ALM rho.

    ALM retention needs a positive elastic normal multiplier, a live row
    (``ke > 0`` and ``rho_n > 0``), and positive ``lambda_retention``.
    Normal rho is recomputed from support. The retained normal force can bring
    open contacts into that estimate.
    For finite-stiffness damped rows, ``body_q_prev`` supplies the poses used to
    compute starting compression (input poses for first/reset worlds).
    Encode retained load against the last contact frame before the first sweep,
    since a refresh after prediction can change the row's transition force.
    During a mid-step refresh, project transported friction against the current total reaction.
    Hard recovery keeps its elastic bound.
    """
    i = wp.tid()
    if i >= rigid_contact_count[0]:
        return

    ke = contact_material_ke[i]
    s0 = rigid_contact_shape0[i]
    s1 = rigid_contact_shape1[i]
    lam = contact_lambda[i]
    # Friction record: (sliding, torsional, rolling).
    friction_mu = contact_material_mu[i]
    mu_torsional = friction_mu[1]
    mu_rolling = friction_mu[2]

    # Every output is written once, at the end, from these locals; nothing stored here is read back.
    torsional_rho = float(0.0)
    rolling_rho = wp.mat22(0.0)

    # Snapshot the fresh residual before validating warm-start support; the
    # dual uses it to release truly separated rows.
    n = rigid_contact_normal[i]
    b0 = shape_body[s0] if s0 >= 0 else -1
    b1 = shape_body[s1] if s1 >= 0 else -1
    p0 = rigid_contact_point0[i]
    p1 = rigid_contact_point1[i]
    anchor0_local = p0 + rigid_contact_offset0[i]
    anchor1_local = p1 + rigid_contact_offset1[i]
    cp0 = wp.transform_point(body_q[b0], p0) if b0 >= 0 else p0
    cp1 = wp.transform_point(body_q[b1], p1) if b1 >= 0 else p1
    C0_n = -contact_surface_separation(cp0, cp1, n, rigid_contact_margin0[i], rigid_contact_margin1[i])
    a0 = wp.transform_point(body_q[b0], anchor0_local) if b0 >= 0 else anchor0_local
    a1 = wp.transform_point(body_q[b1], anchor1_local) if b1 >= 0 else anchor1_local
    d_surf = a1 - a0
    C0_t = -(d_surf - n * wp.dot(n, d_surf))
    normal_bias = normal_alpha * wp.max(C0_n, 0.0)
    slot = int(-1)
    if recovery.keys.shape[0] > 0:
        pose0 = body_q[b0] if b0 >= 0 else wp.transform_identity()
        pose1 = body_q[b1] if b1 >= 0 else wp.transform_identity()
        slot = active_recovery_contact(recovery, contact_generation[0], s0, s1, pose0, pose1, n)
        if slot < -1:
            contact_C0[i] = wp.vec4()
            contact_lambda[i] = wp.vec3()
            contact_lambda_normal[i] = 0.0
            contact_lambda_angular[i] = wp.vec3()
            if contact_applied:
                contact_applied[i] = wp.uint8(0)
            if contact_counted:
                contact_counted[i] = wp.uint8(1)
            return
        if slot >= 0:
            if recovery_body and ke > 0.0:
                if b0 >= 0:
                    wp.atomic_max(recovery_body, b0, 1)
                if b1 >= 0:
                    wp.atomic_max(recovery_body, b1, 1)
            # Mid-iteration detection may refresh the manifold several times
            # per step. Measure the target from the same initial state.
            start0 = wp.transform_point(step_start_q[b0], p0) if b0 >= 0 else p0
            start1 = wp.transform_point(step_start_q[b1], p1) if b1 >= 0 else p1
            initial = -contact_surface_separation(start0, start1, n, rigid_contact_margin0[i], rigid_contact_margin1[i])
            target = recovery_step_depth(recovery.contacts[slot].thickness, wp.max(initial, 0.0))
            normal_bias = initial - target
    normal_support = _contact_conditioning_scale(
        s0,
        s1,
        p0,
        p1,
        n,
        shape_body,
        body_q,
        body_com,
        body_inv_mass,
        body_inv_inertia,
        body_joint_h_ll,
        body_joint_h_al,
        body_joint_h_aa,
        i,
        body_contact_buffer_pre_alloc,
        body_contact_counts,
        body_contact_indices,
        rigid_contact_shape0,
        rigid_contact_shape1,
        rigid_contact_point0,
        rigid_contact_point1,
        rigid_contact_normal,
        rigid_contact_margin0,
        rigid_contact_margin1,
        contact_material_ke,
        recovery,
        contact_generation,
        inv_dt_sq,
        wp.max(contact_lambda_normal[i], 0.0) * lambda_retention,
    )
    normal_rho = _contact_auto_normal_rho(normal_support, ke)
    dyn0 = b0 >= 0 and body_inv_mass[b0] > 0.0
    dyn1 = b1 >= 0 and body_inv_mass[b1] > 0.0
    joint0 = dyn0 and _body_has_joint_conditioning(b0, body_joint_h_ll, body_joint_h_aa)
    joint1 = dyn1 and _body_has_joint_conditioning(b1, body_joint_h_ll, body_joint_h_aa)
    # With one free body, no joint stiffness reaches the contact through the
    # structural floor. Condition an unseeded row by the two point compliances.
    tangent_support = wp.mat22(0.0)
    if (
        lambda_retention == 0.0
        and friction_mu[0] > 0.0
        and dyn0
        and dyn1
        and joint0 != joint1
        and ((body_flags[b0] | body_flags[b1]) & proxy_flag) == 0
    ):
        j = b0 if joint0 else b1
        anchor = anchor0_local if joint0 else anchor1_local
        t0, t1 = orthonormal_basis(n)
        joint_block = _joint_anchor_tangent_block(
            body_q[j],
            anchor - body_com[j],
            t0,
            t1,
            body_inv_mass[j],
            body_inv_inertia[j],
            body_joint_h_ll[j],
            body_joint_h_al[j],
            body_joint_h_aa[j],
            inv_dt_sq,
        )
        free_block = _contact_body_tangent_block(
            s1 if joint0 else s0,
            anchor1_local if joint0 else anchor0_local,
            t0,
            t1,
            shape_body,
            body_q,
            body_com,
            body_inv_mass,
            body_inv_inertia,
        )
        block = joint_block + free_block * (1.0 / inv_dt_sq)
        tangent_support = _tangent_response_rho(block[0], block[1], block[2], 1.0)
    if tangent_support[0, 1] <= 0.0 or not wp.isfinite(tangent_support[0, 0]):
        tangent_support = _contact_tangent_conditioning_scale(
            s0,
            s1,
            anchor0_local,
            anchor1_local,
            n,
            shape_body,
            body_q,
            body_com,
            body_inv_mass,
            body_inv_inertia,
            inv_dt_sq,
        )
    structural_support = _contact_pair_structural_scale(
        b0,
        b1,
        body_flags,
        body_inv_mass,
        body_structural_k,
        proxy_flag,
    )
    tangent_rho = _contact_auto_tangent_rho(tangent_support, structural_support)

    if mu_torsional > 0.0 or mu_rolling > 0.0:
        torsional_support, rolling_support = _contact_angular_conditioning_scales(
            b0,
            b1,
            n,
            body_q,
            body_inv_mass,
            body_inv_inertia,
            inv_dt_sq,
        )
        if mu_torsional > 0.0:
            torsional_rho = torsional_support
        if mu_rolling > 0.0:
            rolling_rho = rolling_support
    # Keep the bias separate. Even a tiny normal projection of the tangential
    # anchor can switch a closing damper to the branch with an inactive spring.
    tangent = C0_t - n * wp.dot(n, C0_t)
    contact_C0[i] = wp.vec4(tangent[0], tangent[1], tangent[2], normal_bias)

    # A disabled channel or one without a solve weight drops its angular part.
    lam_n = contact_lambda_normal[i]
    lam_n_kept = lam_n * lambda_retention
    lam_new = lam * lambda_retention
    lam_angular_new = wp.vec3(0.0)
    # In-step damping can support friction even at zero elastic load. Project against the total load below.
    defer_projection = mid_step and contact_material_kd[i] > 0.0 and not wp.isinf(ke)
    if (lam_n > 0.0 or defer_projection) and ke > 0.0 and normal_rho > 0.0 and lambda_retention > 0.0:
        drop_torsional = mu_torsional <= 0.0 or torsional_rho <= 0.0
        drop_rolling = mu_rolling <= 0.0 or rolling_rho[0, 0] <= 0.0
        if not (drop_torsional and drop_rolling):
            lam_angular = contact_lambda_angular[i] * lambda_retention
            lam_torsional = n * wp.dot(lam_angular, n)
            lam_rolling = lam_angular - lam_torsional
            if drop_torsional:
                lam_torsional = wp.vec3(0.0)
            if drop_rolling:
                lam_rolling = wp.vec3(0.0)
            lam_angular_new = lam_torsional + lam_rolling
    else:
        lam_new = wp.vec3(0.0)
        lam_n_kept = 0.0
    start_compression = float(0.0)
    if body_q_prev and contact_material_kd[i] > 0.0 and not wp.isinf(ke):
        # A step-start setup precedes forward integration, which rebases selected worlds to the input poses.
        prev0 = cp0
        prev1 = cp1
        if b0 >= 0 and (mid_step or not _world_selected(body_world[b0], pose_rebaseline_mask)):
            prev0 = wp.transform_point(body_q_prev[b0], p0)
        if b1 >= 0 and (mid_step or not _world_selected(body_world[b1], pose_rebaseline_mask)):
            prev1 = wp.transform_point(body_q_prev[b1], p1)
        start_compression = _contact_start_compression(
            prev0, prev1, n, rigid_contact_margin0[i] + rigid_contact_margin1[i]
        )
        if encode_warm_start and slot < 0 and lam_n_kept > 0.0 and start_compression >= normal_bias:
            # Undo the normal row's seed conversion so it reconstructs the retained force without amplification.
            lam_n_spring = ke * wp.max(start_compression - normal_bias, 0.0)
            if lam_n_kept > lam_n_spring:
                damping_k = contact_material_kd[i] * wp.sqrt(inv_dt_sq)
                total_k = ke + damping_k
                elastic_share = ke / total_k
                if wp.isinf(total_k) and not wp.isinf(damping_k):
                    elastic_share = (0.5 * ke) / (0.5 * ke + 0.5 * damping_k)
                excess = (lam_n_kept - lam_n_spring) * elastic_share
                tangent = lam_new - n * lam_n_kept
                lam_n_kept = lam_n_spring + excess
                lam_new = tangent + n * lam_n_kept
        if mid_step:
            # The history restore left this row's friction unprojected (``defer_friction_projection``).
            # Project it with the load of the same geometry, material and normal law as the body solve.
            normal_load = wp.max(lam_n_kept, 0.0)
            if slot < 0 and ke > 0.0:
                _active, normal_load, _metric = _evaluate_contact_normal_row(
                    start_compression,
                    normal_bias,
                    C0_n - normal_bias,
                    C0_n,
                    normal_rho,
                    ke,
                    contact_material_kd[i],
                    lam_n_kept,
                    1.0 / wp.sqrt(inv_dt_sq),
                    normal_alpha > 0.0,
                )
            lam_t = lam_new - n * lam_n_kept
            lam_new = n * lam_n_kept + _project_coulomb_tangent(lam_t, wp.length(lam_t), friction_mu[0] * normal_load)
            lam_angular_new = _project_angular_friction(
                lam_angular_new, n, mu_torsional * normal_load, mu_rolling * normal_load
            )
    if contact_applied:
        contact_applied[i] = wp.uint8(0)
    direct_joint = joint0 or joint1
    if (
        not mid_step
        and slot < 0
        and not direct_joint
        and normal_rho > 0.0
        and contact_material_kd[i] > 0.0
        and not wp.isinf(ke)
        and body_qd
    ):
        if int(dyn0) + int(dyn1) == 1:
            dt_step = 1.0 / wp.sqrt(inv_dt_sq)
            damp_cap = wp.min(ke, contact_material_kd[i] / dt_step)
            if damp_cap > normal_rho:
                b_mov = b0 if dyn0 else b1
                b_sup = b1 if dyn0 else b0
                n_out = -n if dyn0 else n
                pt_mov = cp0 if dyn0 else cp1
                pt_sup = cp1 if dyn0 else cp0
                com_mov = wp.transform_point(body_q[b_mov], body_com[b_mov])
                tw_mov = body_qd[b_mov]
                v_mov = wp.spatial_top(tw_mov) + wp.cross(wp.spatial_bottom(tw_mov), pt_mov - com_mov)
                v_sup = wp.vec3(0.0)
                if b_sup >= 0:
                    tw_sup = body_qd[b_sup]
                    com_sup = wp.transform_point(body_q[b_sup], body_com[b_sup])
                    v_sup = wp.spatial_top(tw_sup) + wp.cross(wp.spatial_bottom(tw_sup), pt_sup - com_sup)
                vn_i = wp.dot(v_mov - v_sup, n_out)
                # Impact: the predicted travel towards the support exceeds the start gap or depth.
                # A body at rest or sliding closes too, but stays at its depth.
                if vn_i < 0.0 and -vn_i * dt_step > wp.abs(C0_n):
                    eff_cnt = _body_impact_support(
                        b_mov,
                        n_out,
                        dt_step,
                        damp_cap,
                        body_contact_buffer_pre_alloc,
                        body_contact_counts,
                        body_contact_indices,
                        rigid_contact_shape0,
                        rigid_contact_shape1,
                        rigid_contact_point0,
                        rigid_contact_point1,
                        rigid_contact_normal,
                        rigid_contact_margin0,
                        rigid_contact_margin1,
                        contact_material_ke,
                        shape_body,
                        body_q,
                        body_qd,
                        body_com,
                        body_inv_mass,
                        body_inv_inertia,
                        recovery,
                        contact_generation,
                    )
                    if eff_cnt > 1.0:
                        # Smooth the onset so a soft second contact has no first-order effect.
                        weight = wp.clamp(eff_cnt - 1.0, 0.0, 1.0)
                        blend = weight * weight * (3.0 - 2.0 * weight)
                        trans_k = (12.0 / eff_cnt) * (inv_dt_sq / body_inv_mass[b_mov])
                        # The elastic branch has the smaller active slope. Invert k * rho / (k + rho)
                        # before applying the material cap to keep the same floor on both branches.
                        target_rho = damp_cap
                        if trans_k < damp_cap:
                            target_rho = wp.min(trans_k / (1.0 - trans_k / ke), damp_cap)
                        if target_rho > normal_rho:
                            normal_rho = normal_rho + blend * (target_rho - normal_rho)
    if contact_counted:
        counted = wp.uint8(1)
        if C0_n < 0.0 and direct_joint:
            counted = wp.uint8(0)
        contact_counted[i] = counted
    contact_start_compression[i] = start_compression
    contact_normal_rho[i] = normal_rho
    contact_tangent_rho[i] = tangent_rho
    contact_torsional_rho[i] = torsional_rho
    contact_rolling_rho[i] = rolling_rho
    contact_lambda[i] = lam_new
    contact_lambda_normal[i] = lam_n_kept
    contact_lambda_angular[i] = lam_angular_new


@wp.kernel
def init_body_particle_contacts(
    body_particle_contact_count: wp.array[int],
    body_particle_contact_shape: wp.array[int],
    soft_contact_ke: float,
    soft_contact_kd: float,
    soft_contact_mu: float,
    shape_material_ke: wp.array[float],
    shape_material_kd: wp.array[float],
    shape_material_mu: wp.array[float],
    shape_material_friction_mode: wp.array[wp.int32],
    body_particle_contact_material_ke: wp.array[float],
    body_particle_contact_material_kd: wp.array[float],
    body_particle_contact_material_mu: wp.array[float],
):
    """Cache the averaged body-particle material properties.

    Averages particle-side material (scalar `soft_contact_ke/kd/mu`) with the
    rigid shape's material.
    """
    i = wp.tid()
    # Process every soft contact (single total count) so edge/face records get the same pre-mixed
    # material as particle contacts.
    if i >= body_particle_contact_count[0]:
        return

    shape_idx = body_particle_contact_shape[i]

    avg_ke, avg_kd, avg_mu = _average_contact_material(
        soft_contact_ke,
        soft_contact_kd,
        soft_contact_mu,
        shape_material_ke[shape_idx],
        shape_material_kd[shape_idx],
        shape_material_mu[shape_idx],
    )

    body_particle_contact_material_ke[i] = avg_ke
    body_particle_contact_material_kd[i] = avg_kd
    if contact_friction_mode(shape_material_friction_mode, shape_idx, -1) == int(ShapeFrictionMode.NONE):
        avg_mu = 0.0
    body_particle_contact_material_mu[i] = avg_mu


@wp.func
def _rod_dahl_active_stiffness(
    c_start: int,
    joint_material_k: wp.array[float],
) -> wp.vec3:
    """Return bend/twist stiffness that carries Dahl hysteresis."""
    bend_idx = c_start + 2
    twist_idx = c_start + 3

    k_bend = joint_material_k[bend_idx]
    k_twist = joint_material_k[twist_idx]

    return wp.vec3(k_bend, k_bend, k_twist)


@wp.func
def _dahl_axis_direction(d_kappa: float, d_kappa_prev: float) -> float:
    """Loading direction for one scalar Dahl component."""
    direction = float(1.0)
    if d_kappa > _DAHL_KAPPADOT_DEADBAND:
        direction = 1.0
    elif d_kappa < -_DAHL_KAPPADOT_DEADBAND:
        direction = -1.0
    else:
        direction = 1.0 if d_kappa_prev >= 0.0 else -1.0
    return direction


@wp.func
def _advance_dahl_axis(
    d_kappa: float,
    d_kappa_prev: float,
    sigma_prev: float,
    sigma_max: float,
    tau: float,
):
    """Advance one scalar Dahl component from a supplied strain increment.

    Args:
        d_kappa: Current strain increment.
        d_kappa_prev: Previous increment used inside the direction deadband.
        sigma_prev: Previous Dahl stress.
        sigma_max: Magnitude of the Dahl stress envelope.
        tau: Dahl transition length in strain units.

    Returns:
        Updated Dahl stress and loading direction.
    """
    direction = _dahl_axis_direction(d_kappa, d_kappa_prev)
    exp_term = wp.exp(-direction * d_kappa / tau)
    sigma = direction * sigma_max * (1.0 - exp_term) + sigma_prev * exp_term
    return sigma, direction


@wp.kernel
def compute_rod_dahl_parameters(
    # Inputs
    joint_type: wp.array[int],
    joint_enabled: wp.array[bool],
    joint_world: wp.array[wp.int32],
    pose_rebaseline_mask: wp.array[wp.bool],
    joint_parent: wp.array[int],
    joint_child: wp.array[int],
    joint_X_p: wp.array[wp.transform],
    joint_X_c: wp.array[wp.transform],
    joint_constraint_start: wp.array[int],
    joint_material_k: wp.array[float],
    joint_rod_rest_kb_local: wp.array[wp.vec3],
    joint_rod_rest_twist: wp.array[float],
    body_q: wp.array[wp.transform],
    joint_sigma_prev: wp.array[wp.vec3],
    joint_kappa_prev: wp.array[wp.vec3],
    joint_dkappa_prev: wp.array[wp.vec3],
    joint_eps_max: wp.array[float],
    joint_tau: wp.array[float],
    # Outputs
    joint_sigma_start: wp.array[wp.vec3],
    joint_C_fric: wp.array[wp.vec3],
):
    """
    Compute shared rod Dahl hysteresis parameters (sigma0, C_fric) from
    the current bend/twist strain and the stored previous Dahl state.

    The outputs are:
      - sigma0: linearized friction stress at the start of the step (per component)
      - C_fric: tangent stiffness d(sigma)/d(kappa) (per component)

    Dahl ``eps_max`` and ``tau`` are per-joint scalars. Bend and twist
    receive separate envelopes from their respective active stiffnesses.
    Inactive (zero-stiffness) subspaces produce zero Dahl stress and tangent
    stiffness.

    On a selected first/reset step, curvature is rebased to the current
    start-of-step pose and the stored stress and curvature increment are
    cleared. This pre-solve rebaseline covers enabled rod joints; a disabled rod joint
    refreshes its history in ``update_rod_dahl_state`` (the end-of-step
    finalizer) instead, so a reset while disabled is applied there.
    """
    j = wp.tid()
    zero = wp.vec3(0.0)

    # Default to no friction; the success path overwrites both outputs below.
    joint_sigma_start[j] = zero
    joint_C_fric[j] = zero

    # Only rod joints own Dahl state. Disabled rods are not solved, and
    # the finalizer refreshes their Dahl history every step, so they need no
    # begin-of-step rebaseline.
    if not joint_enabled[j] or joint_type[j] != JointType.ROD:
        return

    parent = joint_parent[j]
    child = joint_child[j]
    # World-parent joints are valid; child body must exist.
    if child < 0:
        return

    rebaseline = _world_selected(joint_world[j], pose_rebaseline_mask)

    eps_max = joint_eps_max[j]
    tau = joint_tau[j]
    c_start = joint_constraint_start[j]
    k_dahl = _rod_dahl_active_stiffness(
        c_start,
        joint_material_k,
    )
    # A gated joint (no Dahl this step) still owes state clearing on a
    # rebaseline step, so stale pre-reset stress can never resurface when a
    # subspace later reactivates.
    dahl_active = tau > 0.0 and eps_max > 0.0 and (k_dahl[0] > 0.0 or k_dahl[1] > 0.0 or k_dahl[2] > 0.0)
    if not dahl_active and not rebaseline:
        return

    # Compute joint frames in world space and the current bend/twist strain.
    if parent >= 0:
        X_wp = body_q[parent] * joint_X_p[j]
    else:
        X_wp = joint_X_p[j]
    X_wc = body_q[child] * joint_X_c[j]
    q_wp = wp.transform_get_rotation(X_wp)
    q_wc = wp.transform_get_rotation(X_wc)
    kappa_now = compute_geometric_rod_kappa_cached_z(
        q_wp,
        q_wc,
        joint_rod_rest_kb_local[j],
        joint_rod_rest_twist[j],
    )

    # Previous Dahl state (from last converged timestep).
    kappa_prev = joint_kappa_prev[j]
    d_kappa_prev = joint_dkappa_prev[j]
    sigma_prev = joint_sigma_prev[j]
    if rebaseline:
        kappa_prev = kappa_now
        d_kappa_prev = wp.vec3(0.0)
        sigma_prev = wp.vec3(0.0)
        joint_kappa_prev[j] = kappa_prev
        joint_dkappa_prev[j] = d_kappa_prev
        joint_sigma_prev[j] = sigma_prev

    if not dahl_active:
        return

    d_kappa = rod_bend_twist_delta(kappa_now, kappa_prev)
    sigma_out = zero
    C_fric_out = zero
    for axis in range(3):
        sigma_max = k_dahl[axis] * eps_max
        if sigma_max <= 0.0:
            continue

        sigma0_i, direction = _advance_dahl_axis(
            d_kappa[axis],
            d_kappa_prev[axis],
            sigma_prev[axis],
            sigma_max,
            tau,
        )
        sigma0_i = wp.clamp(sigma0_i, -sigma_max, sigma_max)

        # Tangent stiffness K = (sigma_max - dir*sigma0) / (tau + |d_kappa|).
        numerator = sigma_max - direction * sigma0_i
        denominator = tau + wp.abs(d_kappa[axis])
        sigma_out[axis] = sigma0_i
        C_fric_out[axis] = wp.max(numerator / denominator, 0.0)

    joint_sigma_start[j] = sigma_out
    joint_C_fric[j] = C_fric_out


# -----------------------------
# Iteration kernels (per color per iteration)
# -----------------------------
@wp.func
def _recovery_slot(
    recovery: MeshRecoveryData,
    generation: wp.array[int],
    s0: int,
    s1: int,
    b0: int,
    b1: int,
    body_q: wp.array[wp.transform],
    normal: wp.vec3,
) -> int:
    if recovery.keys.shape[0] == 0:
        return -1
    pose0 = body_q[b0] if b0 >= 0 else wp.transform_identity()
    pose1 = body_q[b1] if b1 >= 0 else wp.transform_identity()
    return active_recovery_contact(recovery, generation[0], s0, s1, pose0, pose1, normal)


@wp.func
def _normal_material(material_k: float, slot: int):
    # A verified recovery row has a bounded displacement target. Hard ALM
    # support lets it resist external loads independently of that small bias.
    return wp.inf if slot >= 0 and material_k > 0.0 else material_k


@functools.cache
def create_accumulate_body_body_contacts_per_body(track_applied: bool = False):
    """Create the rigid contact accumulation kernel."""

    @wp.kernel(module="unique")
    def accumulate_body_body_contacts_per_body(
        dt: float,
        color_group: wp.array[wp.int32],
        body_q_prev: wp.array[wp.transform],
        body_q: wp.array[wp.transform],
        body_com: wp.array[wp.vec3],
        contact_normal_rho: wp.array[float],
        contact_material_ke: wp.array[float],
        contact_material_kd: wp.array[float],
        contact_start_compression: wp.array[float],
        contact_material_mu: wp.array[wp.vec3],
        contact_tangent_rho: wp.array[wp.mat22],
        contact_torsional_rho: wp.array[float],
        contact_rolling_rho: wp.array[wp.mat22],
        contact_lambda: wp.array[wp.vec3],
        contact_lambda_normal: wp.array[float],
        contact_lambda_angular: wp.array[wp.vec3],
        contact_C0: wp.array[wp.vec4],
        recovery: MeshRecoveryData,
        contact_generation: wp.array[int],
        stab_alpha: float,
        rigid_contact_count: wp.array[int],
        rigid_contact_shape0: wp.array[int],
        rigid_contact_shape1: wp.array[int],
        rigid_contact_point0: wp.array[wp.vec3],
        rigid_contact_point1: wp.array[wp.vec3],
        rigid_contact_surface_velocity: wp.array[wp.vec3],
        rigid_contact_offset0: wp.array[wp.vec3],
        rigid_contact_offset1: wp.array[wp.vec3],
        rigid_contact_normal: wp.array[wp.vec3],
        rigid_contact_margin0: wp.array[float],
        rigid_contact_margin1: wp.array[float],
        body_contact_buffer_pre_alloc: int,
        body_contact_counts: wp.array[wp.int32],
        body_contact_indices: wp.array[wp.int32],
        body_contact_bodies: wp.array[wp.vec3i],
        body_forces: wp.array[wp.vec3],
        body_torques: wp.array[wp.vec3],
        body_hessian_ll: wp.array[wp.mat33],
        body_hessian_al: wp.array[wp.mat33],
        body_hessian_aa: wp.array[wp.mat33],
        contact_applied: wp.array[wp.uint8],
    ):
        """
        Per-body compliant-ALM contact force/Hessian accumulation
        with _NUM_CONTACT_THREADS_PER_BODY strided threads.
        """
        tid = wp.tid()
        body_idx_in_group = tid // _NUM_CONTACT_THREADS_PER_BODY
        thread_id_within_body = tid % _NUM_CONTACT_THREADS_PER_BODY

        if body_idx_in_group >= color_group.shape[0]:
            return

        body_id = color_group[body_idx_in_group]
        # Contacts are listed only under dynamic bodies: an immovable body has a zero count and returns below.
        num_contacts = body_contact_counts[body_id]
        if num_contacts > body_contact_buffer_pre_alloc:
            num_contacts = body_contact_buffer_pre_alloc
        if thread_id_within_body >= num_contacts:
            return

        contact_count = rigid_contact_count[0]

        force_acc = wp.vec3(0.0)
        torque_acc = wp.vec3(0.0)
        h_ll_acc = wp.mat33(0.0)
        h_al_acc = wp.mat33(0.0)
        h_aa_acc = wp.mat33(0.0)

        contributed = bool(False)
        i = thread_id_within_body
        while i < num_contacts:
            # The list entry carries the contact's two bodies and the same-color flag.
            slot = body_id * body_contact_buffer_pre_alloc + i
            contact_idx = body_contact_indices[slot]
            bodies = body_contact_bodies[slot]
            if contact_idx >= contact_count:
                i += _NUM_CONTACT_THREADS_PER_BODY
                continue

            s0 = rigid_contact_shape0[contact_idx]
            s1 = rigid_contact_shape1[contact_idx]
            b0 = bodies[0]
            b1 = bodies[1]

            slot = _recovery_slot(
                recovery, contact_generation, s0, s1, b0, b1, body_q, rigid_contact_normal[contact_idx]
            )
            if (b0 != body_id and b1 != body_id) or slot < -1:
                i += _NUM_CONTACT_THREADS_PER_BODY
                continue

            cp0_local = rigid_contact_point0[contact_idx]
            cp1_local = rigid_contact_point1[contact_idx]
            contact_normal = rigid_contact_normal[contact_idx]
            margin0 = rigid_contact_margin0[contact_idx]
            margin1 = rigid_contact_margin1[contact_idx]
            normal_solve_weight = contact_normal_rho[contact_idx]
            material_k = _normal_material(contact_material_ke[contact_idx], slot)
            lam_n = contact_lambda_normal[contact_idx]
            C0_vec = contact_C0[contact_idx]

            X_wa = body_q[b0] if b0 >= 0 else wp.transform_identity()
            X_wb = body_q[b1] if b1 >= 0 else wp.transform_identity()
            # Normal C_n uses the unprojected (skeleton) points: ``thickness`` already accounts
            # for the radial extent, so adding the offset here would double-count it.
            cp0_world = wp.transform_point(X_wa, cp0_local) if b0 >= 0 else cp0_local
            cp1_world = wp.transform_point(X_wb, cp1_local) if b1 >= 0 else cp1_local
            C_n = -contact_surface_separation(
                cp0_world,
                cp1_world,
                contact_normal,
                margin0,
                margin1,
            )

            C0_n, C0_t = C0_vec[3], _contact_tangent_reference(C0_vec)
            C_eff = C_n - C0_n
            friction_c0 = (1.0 - stab_alpha) * C0_t

            normal_active, f_n, normal_primal_k = _evaluate_contact_normal_row(
                contact_start_compression[contact_idx],
                C0_n,
                C_eff,
                C_n,
                normal_solve_weight,
                material_k,
                contact_material_kd[contact_idx],
                lam_n,
                dt,
                stab_alpha > 0.0,
            )
            if not normal_active:
                i += _NUM_CONTACT_THREADS_PER_BODY
                continue
            if wp.static(track_applied):
                # Same-color bodies read the same poses. Let only one write the shared flag.
                if bodies[2] == 0 or body_id == b0:
                    contact_applied[contact_idx] = wp.uint8(1)

            surface_velocity = wp.vec3(0.0)
            if rigid_contact_surface_velocity:
                surface_velocity = rigid_contact_surface_velocity[contact_idx]

            is_body_a = body_id == b0
            # One friction record per contact: (sliding, torsional, rolling).
            friction_mu = contact_material_mu[contact_idx]
            mu_torsional = friction_mu[1]
            mu_rolling = friction_mu[2]
            force_own, torque_own, h_ll_own, h_al_own, h_aa_own = _evaluate_rigid_contact_for_body(
                is_body_a,
                b0,
                b1,
                body_q_prev,
                body_com[body_id],
                cp0_local,
                cp1_local,
                surface_velocity,
                rigid_contact_offset0[contact_idx],
                rigid_contact_offset1[contact_idx],
                contact_normal,
                normal_primal_k,
                f_n,
                lam_n,
                contact_lambda[contact_idx],
                contact_tangent_rho[contact_idx],
                friction_mu[0],
                dt,
                friction_c0,
                X_wa,
                X_wb,
            )

            # Contacts without angular friction skip its rho and multiplier loads.
            if mu_torsional > 0.0 or mu_rolling > 0.0:
                pure_torque_b, K_angular = evaluate_rigid_contact_angular_friction(
                    b0,
                    b1,
                    body_q,
                    body_q_prev,
                    contact_normal,
                    f_n,
                    mu_torsional,
                    mu_rolling,
                    contact_torsional_rho[contact_idx],
                    contact_rolling_rho[contact_idx],
                    contact_lambda_angular[contact_idx],
                )
                torque_own += -pure_torque_b if is_body_a else pure_torque_b
                h_aa_own += K_angular

            pair_hessian_scale = float(1.0)
            if bodies[2] == 1:
                # ||u-v||_K^2 <= 2 ||u||_K^2 + 2 ||v||_K^2 for PSD K.
                pair_hessian_scale = 2.0

            contributed = True
            force_acc += force_own
            torque_acc += torque_own
            h_ll_acc += pair_hessian_scale * h_ll_own
            h_al_acc += pair_hessian_scale * h_al_own
            h_aa_acc += pair_hessian_scale * h_aa_own

            i += _NUM_CONTACT_THREADS_PER_BODY

        # A lane with only inactive rows has nothing to add to the shared body blocks.
        if not contributed:
            return
        wp.atomic_add(body_forces, body_id, force_acc)
        wp.atomic_add(body_torques, body_id, torque_acc)
        wp.atomic_add(body_hessian_ll, body_id, h_ll_acc)
        wp.atomic_add(body_hessian_al, body_id, h_al_acc)
        wp.atomic_add(body_hessian_aa, body_id, h_aa_acc)

    # ``module="unique"`` kernels do not inherit this file's module options.
    wp.set_module_options({"enable_backward": False}, module=accumulate_body_body_contacts_per_body.module)
    return accumulate_body_body_contacts_per_body


@wp.func
def _evaluate_body_body_contact_slot(
    contact_idx: int,
    dt: float,
    # Contact data
    rigid_contact_shape0: wp.array[int],
    rigid_contact_shape1: wp.array[int],
    rigid_contact_point0: wp.array[wp.vec3],
    rigid_contact_point1: wp.array[wp.vec3],
    rigid_contact_surface_velocity: wp.array[wp.vec3],
    rigid_contact_offset0: wp.array[wp.vec3],
    rigid_contact_offset1: wp.array[wp.vec3],
    rigid_contact_normal: wp.array[wp.vec3],
    rigid_contact_margin0: wp.array[float],
    rigid_contact_margin1: wp.array[float],
    # Model/state
    shape_body: wp.array[wp.int32],
    body_q: wp.array[wp.transform],
    body_q_prev: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    # Contact material properties (per-contact)
    contact_normal_rho: wp.array[float],
    contact_material_ke: wp.array[float],
    contact_material_kd: wp.array[float],
    contact_start_compression: wp.array[float],
    contact_material_mu: wp.array[wp.vec3],
    contact_tangent_rho: wp.array[wp.mat22],
    contact_lambda: wp.array[wp.vec3],
    contact_lambda_normal: wp.array[float],
    contact_lambda_angular: wp.array[wp.vec3],
    contact_C0: wp.array[wp.vec4],
    recovery: MeshRecoveryData,
    contact_generation: wp.array[int],
    stab_alpha: float,
):
    """Evaluate one active body-body contact slot at the given poses.

    Shared by the contact force reporting kernels. Returns ``(body0, body1, point0_world,
    point1_world, force_0, torque_0, force_1, pure_torque_1)``: the bodies of shape 0 and shape 1 (``-1`` for a
    static shape, or both ``-1`` for an invalid slot), the offset-shifted world-space surface
    points, the force on body 0 with its torque about body 0's COM (the world origin for a static
    shape), the force on body 1, and its solved angular-friction couple. Forces use the body
    solve's normal row (:func:`_evaluate_contact_normal_row`) and
    :func:`_evaluate_rigid_contact_for_body` for body 0; body 1 receives the opposite force.
    Invalid slots return zeros. Inactive rows return zero forces with valid bodies and points.
    A retained load can remain positive across a gap until the iterations release it.
    """
    zero = wp.vec3(0.0)
    s0 = rigid_contact_shape0[contact_idx]
    s1 = rigid_contact_shape1[contact_idx]
    if s0 < 0 or s1 < 0:
        return wp.int32(-1), wp.int32(-1), zero, zero, zero, zero, zero, zero

    b0 = shape_body[s0]
    b1 = shape_body[s1]

    cp0_local = rigid_contact_point0[contact_idx]
    cp1_local = rigid_contact_point1[contact_idx]
    cp0_offset_local = rigid_contact_offset0[contact_idx]
    cp1_offset_local = rigid_contact_offset1[contact_idx]
    contact_normal = rigid_contact_normal[contact_idx]

    # Normal C_n uses the unprojected (skeleton) points: ``thickness`` already accounts
    # for the radial extent, so adding the offset here would double-count it.
    cp0_world = wp.transform_point(body_q[b0], cp0_local) if b0 >= 0 else cp0_local
    cp1_world = wp.transform_point(body_q[b1], cp1_local) if b1 >= 0 else cp1_local
    point0_world = (
        wp.transform_point(body_q[b0], cp0_local + cp0_offset_local) if b0 >= 0 else cp0_local + cp0_offset_local
    )
    point1_world = (
        wp.transform_point(body_q[b1], cp1_local + cp1_offset_local) if b1 >= 0 else cp1_local + cp1_offset_local
    )
    slot = _recovery_slot(recovery, contact_generation, s0, s1, b0, b1, body_q, contact_normal)
    if slot < -1:
        return b0, b1, point0_world, point1_world, zero, zero, zero, zero

    C_n = -contact_surface_separation(
        cp0_world, cp1_world, contact_normal, rigid_contact_margin0[contact_idx], rigid_contact_margin1[contact_idx]
    )

    normal_solve_weight = contact_normal_rho[contact_idx]
    material_k = _normal_material(contact_material_ke[contact_idx], slot)

    lam_n = contact_lambda_normal[contact_idx]
    C0_vec = contact_C0[contact_idx]
    C0_n, C0_t = C0_vec[3], _contact_tangent_reference(C0_vec)
    C_eff = C_n - C0_n
    friction_c0 = (1.0 - stab_alpha) * C0_t

    start_compression = float(0.0)
    if contact_start_compression:
        start_compression = contact_start_compression[contact_idx]
    elif contact_material_kd[contact_idx] > 0.0 and not wp.isinf(material_k):
        # Coupled feedback can span several VBD substeps and supplies its own previous poses.
        prev0 = wp.transform_point(body_q_prev[b0], cp0_local) if b0 >= 0 else cp0_local
        prev1 = wp.transform_point(body_q_prev[b1], cp1_local) if b1 >= 0 else cp1_local
        start_compression = _contact_start_compression(
            prev0, prev1, contact_normal, rigid_contact_margin0[contact_idx] + rigid_contact_margin1[contact_idx]
        )
    normal_active, f_n, normal_primal_k = _evaluate_contact_normal_row(
        start_compression,
        C0_n,
        C_eff,
        C_n,
        normal_solve_weight,
        material_k,
        contact_material_kd[contact_idx],
        lam_n,
        dt,
        stab_alpha > 0.0,
    )
    if not normal_active:
        return b0, b1, point0_world, point1_world, zero, zero, zero, zero

    # Friction record: (sliding, torsional, rolling).
    friction_mu = contact_material_mu[contact_idx]

    surface_velocity = wp.vec3(0.0)
    if rigid_contact_surface_velocity:
        surface_velocity = rigid_contact_surface_velocity[contact_idx]

    X_w0 = body_q[b0] if b0 >= 0 else wp.transform_identity()
    X_w1 = body_q[b1] if b1 >= 0 else wp.transform_identity()
    body_0_com_local = body_com[b0] if b0 >= 0 else zero
    force_0, torque_0, _h_ll_0, _h_al_0, _h_aa_0 = _evaluate_rigid_contact_for_body(
        True,
        int(b0),
        int(b1),
        body_q_prev,
        body_0_com_local,
        cp0_local,
        cp1_local,
        surface_velocity,
        cp0_offset_local,
        cp1_offset_local,
        contact_normal,
        normal_primal_k,
        f_n,
        lam_n,
        contact_lambda[contact_idx],
        contact_tangent_rho[contact_idx],
        friction_mu[0],
        dt,
        friction_c0,
        X_w0,
        X_w1,
    )
    force_1 = -force_0

    # Preserve the solved angular couple. Normal/sliding are reevaluated above, so at finite
    # iterations their reported normal load can differ from the load that bounded this dual.
    pure_torque_1 = contact_lambda_angular[contact_idx]
    torque_0 -= pure_torque_1
    return b0, b1, point0_world, point1_world, force_0, torque_0, force_1, pure_torque_1


@functools.cache
def create_compute_rigid_contact_forces():
    """Create the rigid contact force kernel."""

    @wp.kernel(module="unique")
    def compute_rigid_contact_forces(
        dt: float,
        # Contact data
        rigid_contact_count: wp.array[int],
        rigid_contact_shape0: wp.array[int],
        rigid_contact_shape1: wp.array[int],
        rigid_contact_point0: wp.array[wp.vec3],
        rigid_contact_point1: wp.array[wp.vec3],
        rigid_contact_surface_velocity: wp.array[wp.vec3],
        rigid_contact_offset0: wp.array[wp.vec3],
        rigid_contact_offset1: wp.array[wp.vec3],
        rigid_contact_normal: wp.array[wp.vec3],
        rigid_contact_margin0: wp.array[float],
        rigid_contact_margin1: wp.array[float],
        # Model/state
        shape_body: wp.array[wp.int32],
        body_q: wp.array[wp.transform],
        body_q_prev: wp.array[wp.transform],
        body_com: wp.array[wp.vec3],
        # Contact material properties (per-contact)
        contact_normal_rho: wp.array[float],
        contact_material_ke: wp.array[float],
        contact_material_kd: wp.array[float],
        contact_start_compression: wp.array[float],
        contact_material_mu: wp.array[wp.vec3],
        contact_tangent_rho: wp.array[wp.mat22],
        contact_lambda: wp.array[wp.vec3],
        contact_lambda_normal: wp.array[float],
        contact_lambda_angular: wp.array[wp.vec3],
        contact_C0: wp.array[wp.vec4],
        recovery: MeshRecoveryData,
        contact_generation: wp.array[int],
        stab_alpha: float,
        # Outputs (length = rigid_contact_max)
        out_body0: wp.array[wp.int32],
        out_body1: wp.array[wp.int32],
        out_point0_world: wp.array[wp.vec3],
        out_point1_world: wp.array[wp.vec3],
        out_force_on_body1: wp.array[wp.vec3],
        out_pure_torque_on_body1: wp.array[wp.vec3],
    ):
        """Compute per-contact forces in world space."""
        contact_idx = wp.tid()

        rc = rigid_contact_count[0]
        if contact_idx >= rc:
            # Fill sentinel values for inactive entries (useful when launching with rigid_contact_max)
            out_body0[contact_idx] = wp.int32(-1)
            out_body1[contact_idx] = wp.int32(-1)
            out_point0_world[contact_idx] = wp.vec3(0.0)
            out_point1_world[contact_idx] = wp.vec3(0.0)
            out_force_on_body1[contact_idx] = wp.vec3(0.0)
            out_pure_torque_on_body1[contact_idx] = wp.vec3(0.0)
            return

        b0, b1, point0_world, point1_world, _force_0, _torque_0, force_1, couple_1 = _evaluate_body_body_contact_slot(
            contact_idx,
            dt,
            rigid_contact_shape0,
            rigid_contact_shape1,
            rigid_contact_point0,
            rigid_contact_point1,
            rigid_contact_surface_velocity,
            rigid_contact_offset0,
            rigid_contact_offset1,
            rigid_contact_normal,
            rigid_contact_margin0,
            rigid_contact_margin1,
            shape_body,
            body_q,
            body_q_prev,
            body_com,
            contact_normal_rho,
            contact_material_ke,
            contact_material_kd,
            contact_start_compression,
            contact_material_mu,
            contact_tangent_rho,
            contact_lambda,
            contact_lambda_normal,
            contact_lambda_angular,
            contact_C0,
            recovery,
            contact_generation,
            stab_alpha,
        )
        out_body0[contact_idx] = b0
        out_body1[contact_idx] = b1
        out_point0_world[contact_idx] = point0_world
        out_point1_world[contact_idx] = point1_world
        out_force_on_body1[contact_idx] = force_1
        out_pure_torque_on_body1[contact_idx] = couple_1

    # ``module="unique"`` kernels do not inherit this file's module options.
    wp.set_module_options({"enable_backward": False}, module=compute_rigid_contact_forces.module)
    return compute_rigid_contact_forces


compute_rigid_contact_forces = create_compute_rigid_contact_forces()


@wp.kernel
def compute_body_body_contact_forces(
    dt: float,
    # Contact data
    rigid_contact_count: wp.array[int],
    rigid_contact_shape0: wp.array[int],
    rigid_contact_shape1: wp.array[int],
    rigid_contact_point0: wp.array[wp.vec3],
    rigid_contact_point1: wp.array[wp.vec3],
    rigid_contact_surface_velocity: wp.array[wp.vec3],
    rigid_contact_offset0: wp.array[wp.vec3],
    rigid_contact_offset1: wp.array[wp.vec3],
    rigid_contact_normal: wp.array[wp.vec3],
    rigid_contact_margin0: wp.array[float],
    rigid_contact_margin1: wp.array[float],
    # Model/state
    shape_body: wp.array[wp.int32],
    body_q: wp.array[wp.transform],
    body_q_prev: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    # Contact material properties (per-contact)
    contact_normal_rho: wp.array[float],
    contact_material_ke: wp.array[float],
    contact_material_kd: wp.array[float],
    contact_start_compression: wp.array[float],
    contact_material_mu: wp.array[wp.vec3],
    contact_tangent_rho: wp.array[wp.mat22],
    contact_lambda: wp.array[wp.vec3],
    contact_lambda_normal: wp.array[float],
    contact_lambda_angular: wp.array[wp.vec3],
    contact_C0: wp.array[wp.vec4],
    recovery: MeshRecoveryData,
    contact_generation: wp.array[int],
    stab_alpha: float,
    # Output (length >= rigid_contact_max)
    contact_force: wp.array[wp.spatial_vector],
):
    """Evaluate one wrench per body-body contact record at the given poses.

    One thread per rigid-contact slot. Each active record is written as the force on body 0 (the
    body of shape 0) with its torque about that body's COM -- the world origin for a static
    shape -- in world frame, using the final contact estimates (see
    :func:`_evaluate_body_body_contact_slot`). Slots at or beyond the active count, invalid slots,
    and inactive rows are zero. This read-only evaluation leaves solver state unchanged.
    """
    contact_idx = wp.tid()
    if contact_idx >= rigid_contact_count[0]:
        contact_force[contact_idx] = wp.spatial_vector()
        return

    _b0, _b1, _point0_world, _point1_world, force_0, torque_0, _force_1, _couple_1 = _evaluate_body_body_contact_slot(
        contact_idx,
        dt,
        rigid_contact_shape0,
        rigid_contact_shape1,
        rigid_contact_point0,
        rigid_contact_point1,
        rigid_contact_surface_velocity,
        rigid_contact_offset0,
        rigid_contact_offset1,
        rigid_contact_normal,
        rigid_contact_margin0,
        rigid_contact_margin1,
        shape_body,
        body_q,
        body_q_prev,
        body_com,
        contact_normal_rho,
        contact_material_ke,
        contact_material_kd,
        contact_start_compression,
        contact_material_mu,
        contact_tangent_rho,
        contact_lambda,
        contact_lambda_normal,
        contact_lambda_angular,
        contact_C0,
        recovery,
        contact_generation,
        stab_alpha,
    )
    contact_force[contact_idx] = wp.spatial_vector(force_0, torque_0)


accumulate_body_body_contacts_per_body = create_accumulate_body_body_contacts_per_body()


@wp.kernel
def _count_body_particle_attachments_per_body(
    attachment_body: wp.array[wp.int32], body_attachment_counts: wp.array[wp.int32]
):
    num_attachments = attachment_body.shape[0]
    for attachment_id in range(num_attachments):
        body_id = attachment_body[attachment_id]
        body_attachment_counts[body_id] = body_attachment_counts[body_id] + 1


@wp.kernel
def _fill_body_particle_attachments_per_body(
    attachment_body: wp.array[wp.int32],
    body_attachment_offsets: wp.array[wp.int32],
    body_attachment_fill_count: wp.array[wp.int32],
    body_attachment_indices: wp.array[wp.int32],
):
    num_attachments = attachment_body.shape[0]
    for attachment_id in range(num_attachments):
        body_id = attachment_body[attachment_id]
        fill_count = body_attachment_fill_count[body_id]
        offset = body_attachment_offsets[body_id]
        body_attachment_indices[offset + fill_count] = attachment_id
        body_attachment_fill_count[body_id] = fill_count + 1


@wp.kernel
def accumulate_body_particle_attachments_per_body(
    dt: float,
    color_group: wp.array[int],
    particle_q: wp.array[wp.vec3],
    particle_q_prev: wp.array[wp.vec3],
    body_q: wp.array[wp.transform],
    body_q_prev: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    body_inv_mass: wp.array[float],
    attachment_particle: wp.array[int],
    attachment_body_point: wp.array[wp.vec3],
    attachment_stiffness: wp.array[float],
    attachment_damping: wp.array[float],
    attachment_enabled: wp.array[bool],
    attachment_rho: wp.array[float],
    attachment_lambda: wp.array[wp.vec3],
    body_attachment_offsets: wp.array[int],
    body_attachment_indices: wp.array[int],
    body_forces: wp.array[wp.vec3],
    body_torques: wp.array[wp.vec3],
    body_hessian_ll: wp.array[wp.mat33],
    body_hessian_al: wp.array[wp.mat33],
    body_hessian_aa: wp.array[wp.mat33],
):
    """Accumulate particle-body attachment forces and Hessians on each rigid body."""
    body_idx_in_group = wp.tid()
    body_id = color_group[body_idx_in_group]
    if body_inv_mass[body_id] <= 0.0:
        return

    force_acc = wp.vec3(0.0)
    torque_acc = wp.vec3(0.0)
    h_ll_acc = wp.mat33(0.0)
    h_al_acc = wp.mat33(0.0)
    h_aa_acc = wp.mat33(0.0)

    start = body_attachment_offsets[body_id]
    end = body_attachment_offsets[body_id + 1]
    for i in range(start, end):
        attachment = body_attachment_indices[i]
        if not attachment_enabled[attachment]:
            continue

        particle = attachment_particle[attachment]
        body_point = attachment_body_point[attachment]
        force_particle, h_ll = evaluate_body_particle_attachment_particle_force_hessian(
            particle_q[particle],
            particle_q_prev[particle],
            body_q[body_id],
            body_q_prev[body_id],
            body_point,
            attachment_rho[attachment],
            attachment_stiffness[attachment],
            attachment_damping[attachment],
            attachment_lambda[attachment],
            dt,
        )
        force_body = -force_particle
        anchor = wp.transform_point(body_q[body_id], body_point)
        com_world = wp.transform_point(body_q[body_id], body_com[body_id])
        r = anchor - com_world
        torque_body, h_al, h_aa = _point_force_to_body_torque_and_hessian(r, force_body, h_ll)

        force_acc += force_body
        torque_acc += torque_body
        h_ll_acc += h_ll
        h_al_acc += h_al
        h_aa_acc += h_aa

    # One thread per body_id in this launch (unlike the contact kernels below, which run
    # several threads per body), so a plain read-add-write cannot race within this kernel.
    body_forces[body_id] = body_forces[body_id] + force_acc
    body_torques[body_id] = body_torques[body_id] + torque_acc
    body_hessian_ll[body_id] = body_hessian_ll[body_id] + h_ll_acc
    body_hessian_al[body_id] = body_hessian_al[body_id] + h_al_acc
    body_hessian_aa[body_id] = body_hessian_aa[body_id] + h_aa_acc


@wp.kernel
def accumulate_body_particle_contacts_per_body(
    dt: float,
    color_group: wp.array[wp.int32],
    threads_per_body: int,
    # Particle state
    particle_q: wp.array[wp.vec3],
    particle_q_prev: wp.array[wp.vec3],
    particle_radius: wp.array[float],
    # Rigid body state
    body_q_prev: wp.array[wp.transform],
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_com: wp.array[wp.vec3],
    body_inv_mass: wp.array[float],
    shape_body: wp.array[int],
    # Body-particle contact material properties
    friction_epsilon: float,
    rigid_body_particle_contact_use_log_barrier: bool,
    body_particle_contact_material_ke: wp.array[float],
    body_particle_contact_material_kd: wp.array[float],
    body_particle_contact_material_mu: wp.array[float],
    # Soft contact data (body-particle)
    body_particle_contact_count: wp.array[int],
    soft_contact_indices: wp.array[wp.vec3i],
    body_particle_contact_shape: wp.array[int],
    body_particle_contact_body_pos: wp.array[wp.vec3],
    body_particle_contact_body_vel: wp.array[wp.vec3],
    body_particle_contact_normal: wp.array[wp.vec3],
    # Barycentric weights on each record's soft particles; (1, 0, 0) for a particle contact.
    soft_contact_barycentric: wp.array[wp.vec3],
    shape_margin: wp.array[float],
    # Per-body soft-contact adjacency (body-particle)
    body_particle_contact_buffer_pre_alloc: int,
    body_particle_contact_counts: wp.array[wp.int32],
    body_particle_contact_indices: wp.array[wp.int32],
    contact_filter: _SoftContactFilterData,
    # Outputs
    body_forces: wp.array[wp.vec3],
    body_torques: wp.array[wp.vec3],
    body_hessian_ll: wp.array[wp.mat33],
    body_hessian_al: wp.array[wp.mat33],
    body_hessian_aa: wp.array[wp.mat33],
):
    """
    Per-body accumulation of body-particle soft contact forces and Hessians on rigid bodies.

    Handles both contact kinds from one per-body adjacency list, dispatching on each record's
    -1-padded ``soft_contact_indices``: a particle record ``(p, -1, -1)`` resolves single-particle
    geometry inline; an edge/face record evaluates the barycentric contact point over its 2-3 soft
    particles via ``_eval_soft_ef_contact``. Both apply the shared force law
    ``_compute_body_particle_contact_force`` and the equal-and-opposite body reaction. Body surface
    velocity uses the displacement-based path (body_q_prev).

    Notes:
      - Only dynamic bodies (inv_mass > 0) are updated.
      - Hessian contributions are accumulated into body_hessian_ll/al/aa.
      - Uses per-contact material parameters initialized once per step.
    """
    tid = wp.tid()
    body_idx_in_group = tid // threads_per_body
    thread_id_within_body = tid % threads_per_body

    if body_idx_in_group >= color_group.shape[0]:
        return

    body_id = color_group[body_idx_in_group]
    if body_inv_mass[body_id] <= 0.0:
        return

    max_contacts = wp.min(body_particle_contact_count[0], body_particle_contact_shape.shape[0])
    num_contacts = body_particle_contact_counts[body_id]
    overflow = num_contacts > body_particle_contact_buffer_pre_alloc
    if overflow:
        # The bounded list is only a fast path. Preserve every stored candidate
        # so particle forces never lose their corresponding body reactions.
        num_contacts = max_contacts
    if thread_id_within_body >= num_contacts:
        return

    X_wb = body_q[body_id]
    X_wb_prev = body_q_prev[body_id]
    com_world = wp.transform_point(X_wb, body_com[body_id])

    force_acc = wp.vec3(0.0)
    torque_acc = wp.vec3(0.0)
    h_ll_acc = wp.mat33(0.0)
    h_al_acc = wp.mat33(0.0)
    h_aa_acc = wp.mat33(0.0)

    i = thread_id_within_body
    while i < num_contacts:
        contact_idx = i
        if not overflow:
            contact_idx = body_particle_contact_indices[body_id * body_particle_contact_buffer_pre_alloc + i]
        i += threads_per_body
        if contact_idx >= max_contacts:
            continue
        if overflow:
            shape_idx = body_particle_contact_shape[contact_idx]
            if shape_idx < 0 or shape_body[shape_idx] != body_id:
                continue
        if not _soft_contact_force_enabled(contact_idx, contact_filter):
            continue

        f_soft = wp.vec3(0.0)
        h_soft = wp.mat33(0.0)
        cp_world = wp.vec3(0.0)

        corners = soft_contact_indices[contact_idx]

        if corners[1] < 0:
            # Particle-vs-surface (p, -1, -1): single-particle geometry, resolved inline.
            particle_idx = corners[0]
            if particle_idx < 0:
                continue

            particle_pos = particle_q[particle_idx]
            cp_local = body_particle_contact_body_pos[contact_idx]
            cp_world = wp.transform_point(X_wb, cp_local)
            n = body_particle_contact_normal[contact_idx]
            radius = particle_radius[particle_idx]
            s_idx = body_particle_contact_shape[contact_idx]
            margin = shape_margin[s_idx] if s_idx >= 0 and shape_margin.shape[0] > 0 else 0.0
            distance = wp.dot(n, particle_pos - cp_world)
            collision_radius = radius + margin
            penetration_depth = collision_radius - distance
            if penetration_depth <= 0.0:
                continue

            bx_prev = wp.transform_point(X_wb_prev, cp_local)
            bv = (cp_world - bx_prev) / dt + wp.transform_vector(X_wb, body_particle_contact_body_vel[contact_idx])
            dx = particle_pos - particle_q_prev[particle_idx]
            relative_translation = dx - bv * dt

            f_soft, h_soft = _compute_body_particle_contact_force(
                distance,
                collision_radius,
                n,
                relative_translation,
                body_particle_contact_material_ke[contact_idx],
                body_particle_contact_material_kd[contact_idx],
                body_particle_contact_material_mu[contact_idx],
                friction_epsilon,
                dt,
                rigid_body_particle_contact_use_log_barrier,
            )
        else:
            # Edge/face: barycentric contact point over the record's 2-3 soft particles. Uses the
            # shared force law via _eval_soft_ef_contact -- the same evaluation as the particle side.
            bary = soft_contact_barycentric[contact_idx]
            f_soft, h_soft, cp_world = _eval_soft_ef_contact(
                contact_idx,
                corners,
                bary,
                particle_q,
                particle_q_prev,
                particle_radius,
                body_particle_contact_material_ke[contact_idx],
                body_particle_contact_material_kd[contact_idx],
                body_particle_contact_material_mu[contact_idx],
                friction_epsilon,
                shape_body,
                body_q,
                body_q_prev,
                body_qd,
                body_com,
                body_particle_contact_shape,
                body_particle_contact_body_pos,
                body_particle_contact_body_vel,
                body_particle_contact_normal,
                shape_margin,
                dt,
                rigid_body_particle_contact_use_log_barrier,
            )

        # Equal-and-opposite reaction on the body at the rigid contact point (shared by both kinds).
        f_body = -f_soft
        r = cp_world - com_world
        tau_body, h_al, h_aa = _point_force_to_body_torque_and_hessian(r, f_body, h_soft)

        force_acc += f_body
        torque_acc += tau_body
        h_ll_acc += h_soft
        h_al_acc += h_al
        h_aa_acc += h_aa

    wp.atomic_add(body_forces, body_id, force_acc)
    wp.atomic_add(body_torques, body_id, torque_acc)
    wp.atomic_add(body_hessian_ll, body_id, h_ll_acc)
    wp.atomic_add(body_hessian_al, body_id, h_al_acc)
    wp.atomic_add(body_hessian_aa, body_id, h_aa_acc)


@wp.kernel
def compute_body_particle_contact_forces(
    dt: float,
    # Particle state
    particle_q: wp.array[wp.vec3],
    particle_q_prev: wp.array[wp.vec3],
    particle_radius: wp.array[float],
    # Rigid body state
    shape_body: wp.array[wp.int32],
    body_q: wp.array[wp.transform],
    body_q_prev: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_com: wp.array[wp.vec3],
    # Body-particle contact material properties
    friction_epsilon: float,
    rigid_body_particle_contact_use_log_barrier: bool,
    body_particle_contact_material_ke: wp.array[float],
    body_particle_contact_material_kd: wp.array[float],
    body_particle_contact_material_mu: wp.array[float],
    # Soft contact data (body-particle)
    body_particle_contact_count: wp.array[int],
    contact_filter: _SoftContactFilterData,
    soft_contact_indices: wp.array[wp.vec3i],
    body_particle_contact_shape: wp.array[int],
    body_particle_contact_body_pos: wp.array[wp.vec3],
    body_particle_contact_body_vel: wp.array[wp.vec3],
    body_particle_contact_normal: wp.array[wp.vec3],
    soft_contact_barycentric: wp.array[wp.vec3],
    shape_margin: wp.array[float],
    # Output (length >= soft_contact_max)
    contact_force: wp.array[wp.spatial_vector],
):
    """Evaluate one wrench per body-particle soft contact record at the given configuration.

    One thread per soft-contact slot. Active records use the same dispatch and force law as the
    solve (``_eval_body_particle_contact`` for a particle record, ``_eval_soft_ef_contact`` for an
    edge/face record) with the pre-mixed contact material. Each row stores the
    force on the contacted shape's body (the reaction to the force on the soft point) and its torque
    about that body's COM -- the world origin for a static shape -- in world frame. Slots at or
    beyond the active count are zeroed. This is a read-only evaluation: nothing is accumulated into
    solver state.
    """
    tid = wp.tid()
    if tid >= body_particle_contact_count[0] or not _soft_contact_force_enabled(tid, contact_filter):
        contact_force[tid] = wp.spatial_vector()
        return

    corners = soft_contact_indices[tid]
    shape_index = body_particle_contact_shape[tid]
    if corners[0] < 0 or shape_index < 0:
        contact_force[tid] = wp.spatial_vector()
        return

    body_index = shape_body[shape_index]
    X_wb = wp.transform_identity()
    com_world = wp.vec3(0.0)
    if body_index >= 0:
        X_wb = body_q[body_index]
        com_world = wp.transform_point(X_wb, body_com[body_index])

    contact_ke = body_particle_contact_material_ke[tid]
    contact_kd = body_particle_contact_material_kd[tid]
    contact_mu = body_particle_contact_material_mu[tid]

    f_soft = wp.vec3(0.0)
    cp_world = wp.vec3(0.0)
    if corners[1] < 0:
        # Particle record (p, -1, -1): same single-particle evaluation as the particle-side gather.
        particle_index = corners[0]
        f_soft, _h_soft = _eval_body_particle_contact(
            particle_index,
            particle_q[particle_index],
            particle_q_prev[particle_index],
            tid,
            contact_ke,
            contact_kd,
            contact_mu,
            friction_epsilon,
            particle_radius,
            shape_body,
            body_q,
            body_q_prev,
            body_qd,
            body_com,
            body_particle_contact_shape,
            body_particle_contact_body_pos,
            body_particle_contact_body_vel,
            body_particle_contact_normal,
            shape_margin,
            dt,
            rigid_body_particle_contact_use_log_barrier,
        )
        cp_world = wp.transform_point(X_wb, body_particle_contact_body_pos[tid])
    else:
        # Edge/face record: barycentric contact point over the record's 2-3 soft particles.
        f_soft, _h_soft, cp_world = _eval_soft_ef_contact(
            tid,
            corners,
            soft_contact_barycentric[tid],
            particle_q,
            particle_q_prev,
            particle_radius,
            contact_ke,
            contact_kd,
            contact_mu,
            friction_epsilon,
            shape_body,
            body_q,
            body_q_prev,
            body_qd,
            body_com,
            body_particle_contact_shape,
            body_particle_contact_body_pos,
            body_particle_contact_body_vel,
            body_particle_contact_normal,
            shape_margin,
            dt,
            rigid_body_particle_contact_use_log_barrier,
        )

    f_body = -f_soft
    contact_force[tid] = wp.spatial_vector(f_body, wp.cross(cp_world - com_world, f_body))


@wp.func
def record_world_residual(world_residual: wp.array[float], world: int, decrement: float):
    """Raise a world's residual to a block's stationarity residual ``rᵀ H⁻¹ r`` [J].

    ``r`` is the block's residual of the implicit Euler equations, including inertia,
    and ``H`` its Hessian. The solve kernels hold the force ``f = -r``, so callers pass
    ``f · Δx`` with ``Δx = H⁻¹ f``, which is equal. Global world ``-1`` uses the final
    entry of the ``(world_count + 1,)`` array. Non-finite values record infinity,
    because ``atomic_max`` drops NaN.
    """
    w = world
    if w < 0:
        w = world_residual.shape[0] - 1
    value = wp.abs(decrement)
    if not wp.isfinite(value):
        value = wp.inf
    wp.atomic_max(world_residual, w, value)


@functools.cache
def create_solve_rigid_body(has_tendons: bool, has_joint_constraints: bool, has_rod_visco: bool):
    """Specialize tendon and joint assembly and joint-aware contact compliance to the model.

    Args:
        has_tendons: Compile tendon assembly.
        has_joint_constraints: Compile joint assembly and the joint-aware contact compliance refresh.
        has_rod_visco: Compile rod relaxation.
    """

    # Separate module so SolverVBD can enable fast math; keep small-angle sin/cos out of reachable code
    @wp.kernel(module="unique", enable_backward=False)
    def solve_rigid_body(
        dt: float,
        refresh_contact_angular_conditioning: int,
        body_ids_in_color: wp.array[wp.int32],
        body_q: wp.array[wp.transform],
        body_q_prev: wp.array[wp.transform],
        body_q_rest: wp.array[wp.transform],
        body_mass: wp.array[float],
        body_inv_mass: wp.array[float],
        body_inertia: wp.array[wp.mat33],
        body_inv_inertia: wp.array[wp.mat33],
        body_inertia_q: wp.array[wp.transform],
        body_com: wp.array[wp.vec3],
        body_contact_counts: wp.array[wp.int32],
        adjacency: RigidForceElementAdjacencyInfo,
        # Joint data
        joint_type: wp.array[int],
        joint_enabled: wp.array[bool],
        joint_parent: wp.array[int],
        joint_child: wp.array[int],
        joint_X_p: wp.array[wp.transform],
        joint_X_c: wp.array[wp.transform],
        joint_axis: wp.array[wp.vec3],
        joint_rod_rest_kb_local: wp.array[wp.vec3],
        joint_rod_rest_twist: wp.array[float],
        joint_qd_start: wp.array[int],
        joint_target_q_start: wp.array[int],
        joint_constraint_start: wp.array[int],
        # Joint constraint state (scalar constraints indexed via joint_constraint_start)
        joint_rho: wp.array[float],
        joint_material_k: wp.array[float],
        joint_structural_linear_ke: float,
        joint_structural_angular_ke: float,
        joint_penalty_kd: wp.array[float],
        # Dahl hysteresis parameters (frozen for this timestep, component-wise vec3 per joint)
        joint_sigma_start: wp.array[wp.vec3],
        joint_C_fric: wp.array[wp.vec3],
        # Rod relaxation terms frozen for this timestep (read only with has_rod_visco)
        joint_visco_step: wp.array[wp.vec4],
        joint_visco_center: wp.array[wp.vec4],
        joint_visco_center_force: wp.array[wp.vec4],
        # Drive parameters (DOF-indexed via joint_qd_start)
        joint_target_ke: wp.array[float],
        joint_target_kd: wp.array[float],
        joint_target_q: wp.array[float],
        joint_target_qd: wp.array[float],
        # Limit parameters (DOF-indexed via joint_qd_start)
        joint_limit_lower: wp.array[float],
        joint_limit_upper: wp.array[float],
        joint_limit_ke: wp.array[float],
        joint_limit_kd: wp.array[float],
        joint_drive_limit_support: wp.array[float],
        joint_drive_lambda: wp.array[float],
        joint_limit_lambda: wp.array[float],
        joint_lambda_lin: wp.array[wp.vec3],
        joint_lambda_ang: wp.array[wp.vec3],
        joint_C0_lin: wp.array[wp.vec3],
        joint_C0_ang: wp.array[wp.vec3],
        stab_alpha: float,
        joint_dof_dim: wp.array2d[int],
        joint_rest_angle: wp.array[float],
        joint_angle_prev: wp.array[float],
        external_forces: wp.array[wp.vec3],
        external_torques: wp.array[wp.vec3],
        # Preaccumulated rigid-contact Hessian contributions
        external_hessian_ll: wp.array[wp.mat33],
        external_hessian_al: wp.array[wp.mat33],
        external_hessian_aa: wp.array[wp.mat33],
        # Tendon data
        tendon_adjacency: TendonForceElementAdjacencyInfo,
        tendon_guide_body: wp.array[int],
        tendon_guide_type: wp.array[int],
        tendon_guide_offset: wp.array[wp.vec3],
        tendon_guide_axis: wp.array[wp.vec3],
        tendon_guide_cone_seg_l: wp.array[int],
        tendon_guide_cone_seg_r: wp.array[int],
        tendon_guide_cap_ratio: wp.array[float],
        tendon_segment_material_length: wp.array[float],
        tendon_segment_attachment_l_local: wp.array[wp.vec3],
        tendon_segment_attachment_r_local: wp.array[wp.vec3],
        tendon_elasticity: TendonElasticity,
        tendon_segment_active_damping: wp.array[float],
        tendon_extension_start: wp.array[float],
        tendon_other_rates: wp.array[wp.vec2],
        tendon_segment_active: wp.array[int],
        tendon_segment_active_guide_l: wp.array[int],
        tendon_segment_active_guide_r: wp.array[int],
        body_world: wp.array[wp.int32],
        # Output
        body_q_new: wp.array[wp.transform],
        body_contact_free_angular_compliance: wp.array[wp.mat33],
        world_residual: wp.array[float],
    ):
        """
        VBD block solve step for rigid bodies.

        Assembles inertial, joint, and collision contributions into a 6x6 SPD
        block system and solves via direct LDL^T.

        Algorithm:
          1. Compute inertial forces/Hessians
          2. Accumulate contact and joint forces/Hessians
          3. Update the pose from one 6x6 LDL^T solve

        Args:
            dt: Time step.
            refresh_contact_angular_conditioning: Whether to refresh per-body angular contact compliance.
            body_ids_in_color: Body indices in current color group (for parallel coloring).
            body_q_prev: Previous body transforms (for damping and friction).
            body_q_rest: Rest transforms (for joint targets).
            body_mass: Body masses.
            body_inv_mass: Inverse masses (0 for kinematic bodies).
            body_inertia: Inertia tensors (local body frame).
            body_inv_inertia: Inverse inertia tensors (local body frame).
            body_inertia_q: Inertial target transforms (from forward integration).
            body_com: Center of mass offsets (local body frame).
            body_contact_counts: Number of rigid contacts incident on each body.
            adjacency: Body-joint adjacency (CSR format).
            joint_*: Joint configuration arrays.
            joint_sigma_start: Dahl hysteresis state at start of step.
            joint_C_fric: Dahl friction configuration per joint.
            external_forces: External linear forces from rigid contacts.
            external_torques: External angular torques from rigid contacts.
            external_hessian_ll: Preaccumulated rigid-contact linear block.
            external_hessian_al: Preaccumulated rigid-contact angular-linear block.
            external_hessian_aa: Preaccumulated rigid-contact angular block.
            body_q: Current body transforms (input).
            body_q_new: Updated body transforms (output) for the current solve sweep.
            body_contact_free_angular_compliance: Angular block of the inverse contact-free body Hessian.

        Note:
          - All forces, torques, and Hessian blocks are expressed in the world frame.
        """
        tid = wp.tid()
        body_index = body_ids_in_color[tid]

        q_current = body_q[body_index]

        # Early exit for kinematic bodies
        if body_inv_mass[body_index] == 0.0:
            if wp.static(has_joint_constraints) and refresh_contact_angular_conditioning == 1:
                body_contact_free_angular_compliance[body_index] = wp.mat33(0.0)
            body_q_new[body_index] = q_current
            return

        # Inertial force and Hessian
        dt_sqr_reciprocal = 1.0 / (dt * dt)

        # Read body properties
        q_inertial = body_inertia_q[body_index]
        body_com_local = body_com[body_index]
        m = body_mass[body_index]
        I_body = body_inertia[body_index]

        # Extract poses
        pos_current = wp.transform_get_translation(q_current)
        rot_current = wp.transform_get_rotation(q_current)
        pos_star = wp.transform_get_translation(q_inertial)
        rot_star = wp.transform_get_rotation(q_inertial)

        # Compute COM positions
        com_current = pos_current + wp.quat_rotate(rot_current, body_com_local)
        com_star = pos_star + wp.quat_rotate(rot_star, body_com_local)

        # Linear inertial force and Hessian
        inertial_coeff = m * dt_sqr_reciprocal
        f_lin = (com_star - com_current) * inertial_coeff

        # Compute relative rotation via quaternion difference
        # dq = q_current^-1 * q_star
        q_delta = wp.mul(wp.quat_inverse(rot_current), rot_star)

        # Enforce shortest path (w > 0) to avoid double-cover ambiguity
        if q_delta[3] < 0.0:
            q_delta = wp.quat(-q_delta[0], -q_delta[1], -q_delta[2], -q_delta[3])

        # Rotation vector
        axis_body, angle_body = wp.quat_to_axis_angle(q_delta)
        theta_body = axis_body * angle_body

        # Angular inertial torque
        tau_body = I_body * (theta_body * dt_sqr_reciprocal)
        tau_world = wp.quat_rotate(rot_current, tau_body)

        # Angular Hessian in world frame: use full inertia (supports off-diagonal products of inertia)
        R_cur = wp.quat_to_matrix(rot_current)
        I_world = R_cur * I_body * wp.transpose(R_cur)
        angular_hessian = dt_sqr_reciprocal * I_world

        # Joint-free models compile a zero joint count, which removes the joint loop below.
        num_adj_joints = 0
        if wp.static(has_joint_constraints):
            num_adj_joints = get_body_num_adjacent_joints(adjacency, body_index)

        # A joint-free model keeps the inertia seed from contact-frame setup.
        refresh_body_angular_compliance = bool(False)
        compute_joint_aware_angular_compliance = bool(False)
        if wp.static(has_joint_constraints):
            refresh_body_angular_compliance = (
                refresh_contact_angular_conditioning == 1 and body_contact_counts[body_index] != 0
            )
            compute_joint_aware_angular_compliance = refresh_body_angular_compliance and num_adj_joints > 0

        # Accumulate external forces (rigid contacts)
        # Read external contributions
        ext_torque = external_torques[body_index]
        ext_force = external_forces[body_index]
        ext_h_aa = external_hessian_aa[body_index]
        ext_h_al = external_hessian_al[body_index]
        ext_h_ll = external_hessian_ll[body_index]

        f_torque = tau_world + ext_torque
        f_force = f_lin + ext_force

        if compute_joint_aware_angular_compliance:
            # Exclude contact Hessians so a contact row does not condition itself.
            h_aa = angular_hessian
            h_al = wp.mat33(0.0)
            h_ll = wp.identity(3, float) * inertial_coeff
        else:
            h_aa = angular_hessian + ext_h_aa
            h_al = ext_h_al
            h_ll = wp.mat33(
                ext_h_ll[0, 0] + inertial_coeff,
                ext_h_ll[0, 1],
                ext_h_ll[0, 2],
                ext_h_ll[1, 0],
                ext_h_ll[1, 1] + inertial_coeff,
                ext_h_ll[1, 2],
                ext_h_ll[2, 0],
                ext_h_ll[2, 1],
                ext_h_ll[2, 2] + inertial_coeff,
            )

        if wp.static(has_tendons):
            tendon_force, tendon_torque, tendon_h_ll, tendon_h_al, tendon_h_aa = evaluate_tendon_force_hessians(
                body_index,
                dt,
                body_q,
                body_q_prev,
                body_com,
                tendon_adjacency,
                tendon_guide_body,
                tendon_guide_type,
                tendon_guide_offset,
                tendon_guide_axis,
                tendon_guide_cone_seg_l,
                tendon_guide_cone_seg_r,
                tendon_guide_cap_ratio,
                tendon_segment_material_length,
                tendon_segment_attachment_l_local,
                tendon_segment_attachment_r_local,
                tendon_elasticity,
                tendon_segment_active_damping,
                tendon_extension_start,
                tendon_other_rates,
                tendon_segment_active,
                tendon_segment_active_guide_l,
                tendon_segment_active_guide_r,
            )
            f_force = f_force + tendon_force
            f_torque = f_torque + tendon_torque
            h_ll = h_ll + tendon_h_ll
            h_al = h_al + tendon_h_al
            h_aa = h_aa + tendon_h_aa

        # Accumulate joint forces (constraints)
        for joint_counter in range(num_adj_joints):
            joint_idx = get_body_adjacent_joint_id(adjacency, body_index, joint_counter)
            visco_step = wp.vec4(0.0)
            visco_center = wp.vec4(0.0)
            visco_center_force = wp.vec4(0.0)
            if wp.static(has_rod_visco):
                visco_step = joint_visco_step[joint_idx]
                visco_center = joint_visco_center[joint_idx]
                visco_center_force = joint_visco_center_force[joint_idx]
            joint_force, joint_torque, joint_H_ll, joint_H_al, joint_H_aa = evaluate_joint_force_hessian(
                body_index,
                joint_idx,
                body_q,
                body_q_prev,
                body_q_rest,
                body_com,
                joint_type,
                joint_enabled,
                joint_parent,
                joint_child,
                joint_X_p,
                joint_X_c,
                joint_axis,
                joint_rod_rest_kb_local,
                joint_rod_rest_twist,
                joint_qd_start,
                joint_target_q_start,
                joint_constraint_start,
                joint_rho,
                joint_material_k,
                joint_structural_linear_ke,
                joint_structural_angular_ke,
                joint_penalty_kd,
                joint_sigma_start,
                joint_C_fric,
                visco_step,
                visco_center,
                visco_center_force,
                joint_target_ke,
                joint_target_kd,
                joint_target_q,
                joint_target_qd,
                joint_limit_lower,
                joint_limit_upper,
                joint_limit_ke,
                joint_limit_kd,
                joint_drive_limit_support,
                joint_drive_lambda,
                joint_limit_lambda,
                joint_lambda_lin,
                joint_lambda_ang,
                joint_C0_lin,
                joint_C0_ang,
                stab_alpha,
                joint_dof_dim,
                joint_rest_angle,
                joint_angle_prev,
                dt,
            )

            f_force = f_force + joint_force
            f_torque = f_torque + joint_torque

            h_ll = h_ll + joint_H_ll
            h_al = h_al + joint_H_al
            h_aa = h_aa + joint_H_aa

        if compute_joint_aware_angular_compliance:
            conditioning_h_aa = h_aa
            # Regularize the contact-free angular block before inversion.
            conditioning_trace = wp.trace(conditioning_h_aa) / 3.0
            conditioning_epsilon = 1.0e-9 * (conditioning_trace + 1.0)
            conditioning_h_aa[0, 0] += conditioning_epsilon
            conditioning_h_aa[1, 1] += conditioning_epsilon
            conditioning_h_aa[2, 2] += conditioning_epsilon
            body_contact_free_angular_compliance[body_index] = _angular_compliance_from_hessian(
                h_ll, conditioning_h_aa, h_al
            )
            h_ll += ext_h_ll
            h_al += ext_h_al
            h_aa += ext_h_aa
        elif refresh_body_angular_compliance:
            body_contact_free_angular_compliance[body_index] = (
                dt * dt * R_cur * body_inv_inertia[body_index] * wp.transpose(R_cur)
            )

        # Regularize angular Hessian
        trA = wp.trace(h_aa) / 3.0
        epsA = 1.0e-9 * (trA + 1.0)
        h_aa[0, 0] = h_aa[0, 0] + epsA
        h_aa[1, 1] = h_aa[1, 1] + epsA
        h_aa[2, 2] = h_aa[2, 2] + epsA

        # Solve 6x6 system via direct LDL^T
        x_inc, w_world = ldlt6_solve(h_ll, h_aa, h_al, f_force, f_torque)
        if world_residual:
            record_world_residual(
                world_residual, body_world[body_index], wp.dot(f_force, x_inc) + wp.dot(f_torque, w_world)
            )

        # Update pose from increments
        # Convert angular increment to quaternion
        if _USE_SMALL_ANGLE_APPROX:
            half_w = w_world * 0.5
            dq_world = wp.quat(half_w[0], half_w[1], half_w[2], 1.0)
            dq_world = wp.normalize(dq_world)
        else:
            ang_mag = wp.length(w_world)
            if ang_mag > _SMALL_ANGLE_EPS:
                dq_world = wp.quat_from_axis_angle(w_world / ang_mag, ang_mag)
            else:
                half_w = w_world * 0.5
                dq_world = wp.quat(half_w[0], half_w[1], half_w[2], 1.0)
                dq_world = wp.normalize(dq_world)

        # Apply rotation
        rot_new = wp.mul(dq_world, rot_current)
        rot_new = wp.normalize(rot_new)

        # Update position
        com_new = com_current + x_inc
        pos_new = com_new - wp.quat_rotate(rot_new, body_com_local)

        body_q_new[body_index] = wp.transform(pos_new, rot_new)

    return solve_rigid_body


# Separate module for fast math, same constraint as solve_rigid_body
@wp.kernel(module="unique", enable_backward=False)
def update_duals_joint(
    # Inputs
    joint_type: wp.array[int],
    joint_enabled: wp.array[bool],
    joint_parent: wp.array[int],
    joint_child: wp.array[int],
    joint_X_p: wp.array[wp.transform],
    joint_X_c: wp.array[wp.transform],
    joint_axis: wp.array[wp.vec3],
    joint_rod_rest_kb_local: wp.array[wp.vec3],
    joint_rod_rest_twist: wp.array[float],
    joint_qd_start: wp.array[int],
    joint_target_q_start: wp.array[int],
    joint_constraint_start: wp.array[int],
    body_q: wp.array[wp.transform],
    body_q_prev: wp.array[wp.transform],
    body_q_rest: wp.array[wp.transform],
    joint_dof_dim: wp.array2d[int],
    joint_C0_lin: wp.array[wp.vec3],
    joint_C0_ang: wp.array[wp.vec3],
    stab_alpha: float,
    joint_material_k: wp.array[float],
    joint_rho: wp.array[float],
    joint_target_ke: wp.array[float],
    joint_target_kd: wp.array[float],
    joint_target_q: wp.array[float],
    joint_target_qd: wp.array[float],
    joint_limit_lower: wp.array[float],
    joint_limit_upper: wp.array[float],
    joint_limit_ke: wp.array[float],
    joint_limit_kd: wp.array[float],
    joint_rest_angle: wp.array[float],
    joint_angle_prev: wp.array[float],
    joint_drive_limit_support: wp.array[float],
    dt: float,
    # Input/output
    joint_lambda_lin: wp.array[wp.vec3],
    joint_lambda_ang: wp.array[wp.vec3],
    joint_drive_lambda: wp.array[float],
    joint_limit_lambda: wp.array[float],
):
    """Update joint duals each iteration.

    Structural slots update vector multipliers; drives and limits use separate
    scalar lambdas (limits half-line projected). Rho is fixed within the step.
    """
    j = wp.tid()

    if not joint_enabled[j]:
        return

    parent = joint_parent[j]
    child = joint_child[j]

    # Early exit for invalid joints
    if child < 0:
        return

    jt = joint_type[j]
    if (
        jt != JointType.ROD
        and jt != JointType.BALL
        and jt != JointType.FIXED
        and jt != JointType.REVOLUTE
        and jt != JointType.PRISMATIC
        and jt != JointType.D6
    ):
        return

    # Read solver constraint start index
    c_start = joint_constraint_start[j]

    # Compute joint frames in world space
    if parent >= 0:
        X_wp = body_q[parent] * joint_X_p[j]
        X_wp_prev = body_q_prev[parent] * joint_X_p[j]
    else:
        X_wp = joint_X_p[j]
        X_wp_prev = joint_X_p[j]
    X_wc = body_q[child] * joint_X_c[j]
    X_wc_prev = body_q_prev[child] * joint_X_c[j]

    # ROD joint: fixed stretch/shear/bend/twist slots.
    if jt == JointType.ROD:
        q_wp = wp.transform_get_rotation(X_wp)
        q_wc = wp.transform_get_rotation(X_wc)

        x_p = wp.transform_get_translation(X_wp)
        x_c = wp.transform_get_translation(X_wc)
        C_vec = x_c - x_p

        kappa = compute_geometric_rod_kappa_cached_z(
            q_wp,
            q_wc,
            joint_rod_rest_kb_local[j],
            joint_rod_rest_twist[j],
        )

        # Linear dual update in the parent-material frame: local
        # u = [shear_x, shear_y, stretch_z], so stretch is z and shear is xy.
        stretch_idx = c_start
        shear_idx = c_start + 1
        u = wp.quat_rotate_inv(q_wp, C_vec)
        lambda_lin = joint_lambda_lin[j]
        C0_lin = joint_C0_lin[j]

        u_stretch = wp.vec3(0.0, 0.0, u[2])
        lam_stretch = _update_joint_structural_dual(
            u_stretch,
            wp.vec3(0.0, 0.0, C0_lin[2]),
            stab_alpha,
            joint_rho,
            joint_material_k,
            stretch_idx,
            wp.vec3(0.0, 0.0, lambda_lin[2]),
        )

        u_shear = wp.vec3(u[0], u[1], 0.0)
        lam_shear = _update_joint_structural_dual(
            u_shear,
            wp.vec3(C0_lin[0], C0_lin[1], 0.0),
            stab_alpha,
            joint_rho,
            joint_material_k,
            shear_idx,
            wp.vec3(lambda_lin[0], lambda_lin[1], 0.0),
        )
        joint_lambda_lin[j] = lam_stretch + lam_shear

        bend_idx = c_start + 2
        twist_idx = c_start + 3
        lambda_ang = joint_lambda_ang[j]
        C0_ang = joint_C0_ang[j]

        kappa_bend = wp.vec3(kappa[0], kappa[1], 0.0)
        lam_bend = _update_joint_structural_dual(
            kappa_bend,
            wp.vec3(C0_ang[0], C0_ang[1], 0.0),
            stab_alpha,
            joint_rho,
            joint_material_k,
            bend_idx,
            wp.vec3(lambda_ang[0], lambda_ang[1], 0.0),
        )

        kappa_twist = wp.vec3(0.0, 0.0, kappa[2])
        lam_twist = _update_joint_structural_dual(
            kappa_twist,
            wp.vec3(0.0, 0.0, C0_ang[2]),
            stab_alpha,
            joint_rho,
            joint_material_k,
            twist_idx,
            wp.vec3(0.0, 0.0, lambda_ang[2]),
        )
        joint_lambda_ang[j] = lam_bend + lam_twist
        return

    # BALL joint: update the isotropic linear anchor-coincidence dual.
    if jt == JointType.BALL:
        x_p = wp.transform_get_translation(X_wp)
        x_c = wp.transform_get_translation(X_wc)
        C_vec = x_c - x_p

        i0 = c_start
        joint_lambda_lin[j] = _update_joint_structural_dual(
            C_vec,
            joint_C0_lin[j],
            stab_alpha,
            joint_rho,
            joint_material_k,
            i0,
            joint_lambda_lin[j],
        )
        return

    if parent >= 0:
        X_wp_rest = body_q_rest[parent] * joint_X_p[j]
    else:
        X_wp_rest = joint_X_p[j]
    X_wc_rest = body_q_rest[child] * joint_X_c[j]

    # FIXED joint: update isotropic linear and angular duals.
    if jt == JointType.FIXED:
        i_lin = c_start + 0
        i_ang = c_start + 1

        x_p = wp.transform_get_translation(X_wp)
        x_c = wp.transform_get_translation(X_wc)
        C_vec_lin = x_c - x_p
        joint_lambda_lin[j] = _update_joint_structural_dual(
            C_vec_lin,
            joint_C0_lin[j],
            stab_alpha,
            joint_rho,
            joint_material_k,
            i_lin,
            joint_lambda_lin[j],
        )

        q_wp = wp.transform_get_rotation(X_wp)
        q_wc = wp.transform_get_rotation(X_wc)
        q_wp_rest = wp.transform_get_rotation(X_wp_rest)
        q_wc_rest = wp.transform_get_rotation(X_wc_rest)
        kappa = compute_kappa(q_wp, q_wc, q_wp_rest, q_wc_rest)
        joint_lambda_ang[j] = _update_joint_structural_dual(
            kappa,
            joint_C0_ang[j],
            stab_alpha,
            joint_rho,
            joint_material_k,
            i_ang,
            joint_lambda_ang[j],
        )
        return

    # REVOLUTE joint: update isotropic linear and perpendicular angular duals.
    if jt == JointType.REVOLUTE:
        i_lin = c_start + 0
        i_ang = c_start + 1
        qd_start = joint_qd_start[j]
        q_wp = wp.transform_get_rotation(X_wp)
        P_lin, P_ang = build_joint_projectors(jt, joint_axis, qd_start, 0, 1, q_wp)

        x_p = wp.transform_get_translation(X_wp)
        x_c = wp.transform_get_translation(X_wc)
        C_vec_lin = P_lin * (x_c - x_p)
        joint_lambda_lin[j] = _update_joint_structural_dual(
            C_vec_lin,
            P_lin * joint_C0_lin[j],
            stab_alpha,
            joint_rho,
            joint_material_k,
            i_lin,
            joint_lambda_lin[j],
        )

        q_wc = wp.transform_get_rotation(X_wc)
        q_wp_rest = wp.transform_get_rotation(X_wp_rest)
        q_wc_rest = wp.transform_get_rotation(X_wc_rest)
        kappa = compute_kappa(q_wp, q_wc, q_wp_rest, q_wc_rest)
        kappa_perp = P_ang * kappa
        lam_old = P_ang * joint_lambda_ang[j]
        joint_lambda_ang[j] = _update_joint_structural_dual(
            kappa_perp,
            P_ang * joint_C0_ang[j],
            stab_alpha,
            joint_rho,
            joint_material_k,
            i_ang,
            lam_old,
        )

        # Drive/limit dual update for the free angular DOF.
        dof_idx = qd_start
        axis_dl = _load_joint_axis_drive_limit(
            dof_idx,
            joint_target_q_start[j],
            joint_target_ke,
            joint_target_kd,
            joint_target_q,
            joint_target_qd,
            joint_limit_lower,
            joint_limit_upper,
            joint_limit_ke,
            joint_limit_kd,
            0.0,  # Only the force metric reads the structural cap.
        )
        has_drive = _drive_row_applies_force(axis_dl.material_drive_ke, axis_dl.drive_kd)
        has_limits = _limit_row_exists(axis_dl.material_limit_ke, axis_dl.lower, axis_dl.upper)

        if has_drive or has_limits:
            a = wp.normalize(joint_axis[qd_start])
            theta_abs = _unwrap_hinge_angle(wp.dot(kappa, a) + joint_rest_angle[dof_idx], joint_angle_prev[dof_idx])
            q_wp_prev = wp.transform_get_rotation(X_wp_prev)
            q_wc_prev = wp.transform_get_rotation(X_wc_prev)
            omega_p = quat_velocity(q_wp, q_wp_prev, dt)
            omega_c = quat_velocity(q_wc, q_wc_prev, dt)
            _kappa, J_world = compute_kappa_and_jacobian(q_wp, q_wc, q_wp_rest, q_wc_rest)
            rate = wp.dot(compute_kappa_dot(J_world, omega_p, omega_c), a)
            _update_joint_axis_drive_limit_state(
                axis_dl,
                theta_abs,
                rate,
                has_drive,
                has_limits,
                dof_idx,
                1.0 / dt,
                joint_drive_limit_support,
                joint_drive_lambda,
                joint_limit_lambda,
            )
        return

    # PRISMATIC joint: update perpendicular linear and isotropic angular duals.
    if jt == JointType.PRISMATIC:
        i_lin = c_start + 0
        i_ang = c_start + 1
        qd_start = joint_qd_start[j]
        q_wp = wp.transform_get_rotation(X_wp)
        P_lin, P_ang = build_joint_projectors(jt, joint_axis, qd_start, 1, 0, q_wp)

        x_p = wp.transform_get_translation(X_wp)
        x_c = wp.transform_get_translation(X_wc)
        C_vec = x_c - x_p
        C_vec_perp = P_lin * C_vec
        # P_lin rotates with the parent; re-project stored lambda into the current
        # constrained subspace before accumulating.
        lam_old = P_lin * joint_lambda_lin[j]
        joint_lambda_lin[j] = _update_joint_structural_dual(
            C_vec_perp,
            P_lin * joint_C0_lin[j],
            stab_alpha,
            joint_rho,
            joint_material_k,
            i_lin,
            lam_old,
        )

        q_wc = wp.transform_get_rotation(X_wc)
        q_wp_rest = wp.transform_get_rotation(X_wp_rest)
        q_wc_rest = wp.transform_get_rotation(X_wc_rest)
        kappa = compute_kappa(q_wp, q_wc, q_wp_rest, q_wc_rest)
        kappa_perp = P_ang * kappa
        joint_lambda_ang[j] = _update_joint_structural_dual(
            kappa_perp,
            P_ang * joint_C0_ang[j],
            stab_alpha,
            joint_rho,
            joint_material_k,
            i_ang,
            joint_lambda_ang[j],
        )

        # Drive/limit dual update for the free linear DOF.
        dof_idx = qd_start
        axis_dl = _load_joint_axis_drive_limit(
            dof_idx,
            joint_target_q_start[j],
            joint_target_ke,
            joint_target_kd,
            joint_target_q,
            joint_target_qd,
            joint_limit_lower,
            joint_limit_upper,
            joint_limit_ke,
            joint_limit_kd,
            0.0,  # Only the force metric reads the structural cap.
        )
        has_drive = _drive_row_applies_force(axis_dl.material_drive_ke, axis_dl.drive_kd)
        has_limits = _limit_row_exists(axis_dl.material_limit_ke, axis_dl.lower, axis_dl.upper)

        if has_drive or has_limits:
            axis_w_dl = wp.normalize(wp.quat_rotate(q_wp, joint_axis[qd_start]))
            d_along = wp.dot(C_vec, axis_w_dl)
            x_p_prev = wp.transform_get_translation(X_wp_prev)
            x_c_prev = wp.transform_get_translation(X_wc_prev)
            rate = wp.dot((C_vec - (x_c_prev - x_p_prev)) / dt, axis_w_dl)
            _update_joint_axis_drive_limit_state(
                axis_dl,
                d_along,
                rate,
                has_drive,
                has_limits,
                dof_idx,
                1.0 / dt,
                joint_drive_limit_support,
                joint_drive_lambda,
                joint_limit_lambda,
            )
        return

    # D6 joint: update projected linear and projected angular duals.
    if jt == JointType.D6:
        i_lin = c_start + 0
        i_ang = c_start + 1
        lin_count = joint_dof_dim[j, 0]
        ang_count = joint_dof_dim[j, 1]
        qd_start = joint_qd_start[j]
        q_wp_rot = wp.transform_get_rotation(X_wp)
        P_lin, P_ang = build_joint_projectors(jt, joint_axis, qd_start, lin_count, ang_count, q_wp_rot)

        x_p = wp.transform_get_translation(X_wp)
        x_c = wp.transform_get_translation(X_wc)
        C_vec = x_c - x_p
        x_p_prev = wp.transform_get_translation(X_wp_prev)
        x_c_prev = wp.transform_get_translation(X_wc_prev)
        C_vec_prev = x_c_prev - x_p_prev
        if lin_count < 3:
            C_vec_perp = P_lin * C_vec
            # P_lin rotates with the parent; re-project stored lambda into the current
            # constrained subspace before accumulating.
            lam_old = P_lin * joint_lambda_lin[j]
            joint_lambda_lin[j] = _update_joint_structural_dual(
                C_vec_perp,
                P_lin * joint_C0_lin[j],
                stab_alpha,
                joint_rho,
                joint_material_k,
                i_lin,
                lam_old,
            )

        q_wc = wp.transform_get_rotation(X_wc)
        q_wp_prev = wp.transform_get_rotation(X_wp_prev)
        q_wc_prev = wp.transform_get_rotation(X_wc_prev)
        q_wp_rest = wp.transform_get_rotation(X_wp_rest)
        q_wc_rest = wp.transform_get_rotation(X_wc_rest)
        kappa, J_world = compute_joint_kappa_and_jacobian(
            joint_axis, qd_start + lin_count, ang_count, q_wp_rot, q_wc, q_wp_rest, q_wc_rest
        )
        omega_p = quat_velocity(q_wp_rot, q_wp_prev, dt)
        omega_c = quat_velocity(q_wc, q_wc_prev, dt)
        dkappa_dt = compute_kappa_dot(J_world, omega_p, omega_c)
        inv_dt = 1.0 / dt
        if ang_count < 3:
            kappa_perp = P_ang * kappa
            lam_old = P_ang * joint_lambda_ang[j]
            joint_lambda_ang[j] = _update_joint_structural_dual(
                kappa_perp,
                P_ang * joint_C0_ang[j],
                stab_alpha,
                joint_rho,
                joint_material_k,
                i_ang,
                lam_old,
            )

        # Drive/limit dual update for D6 free DOFs
        target_q_base = joint_target_q_start[j]
        for li in range(3):
            if li < lin_count:
                dof_idx = qd_start + li
                axis_dl = _load_joint_axis_drive_limit(
                    dof_idx,
                    target_q_base + li,
                    joint_target_ke,
                    joint_target_kd,
                    joint_target_q,
                    joint_target_qd,
                    joint_limit_lower,
                    joint_limit_upper,
                    joint_limit_ke,
                    joint_limit_kd,
                    0.0,  # Only the force metric reads the structural cap.
                )
                has_drive = _drive_row_applies_force(axis_dl.material_drive_ke, axis_dl.drive_kd)
                has_limits = _limit_row_exists(axis_dl.material_limit_ke, axis_dl.lower, axis_dl.upper)

                if has_drive or has_limits:
                    axis_w_dl = wp.normalize(wp.quat_rotate(q_wp_rot, joint_axis[dof_idx]))
                    _update_joint_axis_drive_limit_state(
                        axis_dl,
                        wp.dot(C_vec, axis_w_dl),
                        wp.dot((C_vec - C_vec_prev) / dt, axis_w_dl),
                        has_drive,
                        has_limits,
                        dof_idx,
                        inv_dt,
                        joint_drive_limit_support,
                        joint_drive_lambda,
                        joint_limit_lambda,
                    )

        for ai in range(3):
            if ai < ang_count:
                dof_idx = qd_start + lin_count + ai
                axis_dl = _load_joint_axis_drive_limit(
                    dof_idx,
                    target_q_base + lin_count + ai,
                    joint_target_ke,
                    joint_target_kd,
                    joint_target_q,
                    joint_target_qd,
                    joint_limit_lower,
                    joint_limit_upper,
                    joint_limit_ke,
                    joint_limit_kd,
                    0.0,  # Only the force metric reads the structural cap.
                )
                has_drive = _drive_row_applies_force(axis_dl.material_drive_ke, axis_dl.drive_kd)
                has_limits = _limit_row_exists(axis_dl.material_limit_ke, axis_dl.lower, axis_dl.upper)

                if has_drive or has_limits:
                    a_dl = wp.normalize(joint_axis[dof_idx])
                    theta_abs = wp.dot(kappa, a_dl) + joint_rest_angle[dof_idx]
                    if ang_count == 1:
                        theta_abs = _unwrap_hinge_angle(theta_abs, joint_angle_prev[dof_idx])
                    _update_joint_axis_drive_limit_state(
                        axis_dl,
                        theta_abs,
                        wp.dot(dkappa_dt, a_dl),
                        has_drive,
                        has_limits,
                        dof_idx,
                        inv_dt,
                        joint_drive_limit_support,
                        joint_drive_lambda,
                        joint_limit_lambda,
                    )
        return


@functools.cache
def create_update_duals_body_body_contacts(
    refresh_angular_conditioning: bool = True,
    track_applied: bool = True,
    track_support_changes: bool = True,
):
    """Create the rigid contact dual update kernel.

    Args:
        refresh_angular_conditioning: Compile the angular-conditioning refresh selected by the
            ``refresh_contact_angular_conditioning`` launch flag. The solver sets that flag on one
            iteration per refresh and launches a ``False`` specialization on the others.
        track_applied: Freeze normal-multiplier rises on rows that no body solve applied in this sweep.
        track_support_changes: Mark dynamic bodies when a new contact on a jointed body takes load.
    """

    @wp.kernel(module="unique")
    def update_duals_body_body_contacts(
        rigid_contact_count: wp.array[int],
        rigid_contact_shape0: wp.array[int],
        rigid_contact_shape1: wp.array[int],
        rigid_contact_point0: wp.array[wp.vec3],
        rigid_contact_point1: wp.array[wp.vec3],
        rigid_contact_surface_velocity: wp.array[wp.vec3],
        rigid_contact_offset0: wp.array[wp.vec3],
        rigid_contact_offset1: wp.array[wp.vec3],
        rigid_contact_normal: wp.array[wp.vec3],
        rigid_contact_margin0: wp.array[float],
        rigid_contact_margin1: wp.array[float],
        shape_body: wp.array[int],
        body_q: wp.array[wp.transform],
        body_q_prev: wp.array[wp.transform],
        body_contact_free_angular_compliance: wp.array[wp.mat33],
        refresh_contact_angular_conditioning: int,
        dt: float,
        contact_material_mu: wp.array[wp.vec3],
        contact_C0: wp.array[wp.vec4],
        recovery: MeshRecoveryData,
        contact_generation: wp.array[int],
        stab_alpha: float,
        contact_material_ke: wp.array[float],
        contact_material_kd: wp.array[float],
        contact_start_compression: wp.array[float],
        contact_tangent_rho: wp.array[wp.mat22],
        contact_normal_rho: wp.array[float],
        contact_torsional_rho: wp.array[float],
        contact_rolling_rho: wp.array[wp.mat22],
        body_inv_mass: wp.array[float],
        support_stamp: int,
        # Input/output
        contact_lambda: wp.array[wp.vec3],
        contact_lambda_normal: wp.array[float],
        contact_lambda_angular: wp.array[wp.vec3],
        contact_support_changed: wp.array[wp.int32],
        contact_applied: wp.array[wp.uint8],
        contact_counted: wp.array[wp.uint8],
    ):
        """Update body-body contact duals."""
        idx = wp.tid()
        if idx >= rigid_contact_count[0]:
            return
        applied = int(1)
        if wp.static(track_applied):
            if contact_applied:
                applied = int(contact_applied[idx])
                contact_applied[idx] = wp.uint8(0)

        shape_id_0 = rigid_contact_shape0[idx]
        shape_id_1 = rigid_contact_shape1[idx]
        if shape_id_0 < 0 or shape_id_1 < 0:
            return
        body_id_0 = shape_body[shape_id_0]
        body_id_1 = shape_body[shape_id_1]

        if body_id_0 < 0 and body_id_1 < 0:
            return

        slot = _recovery_slot(
            recovery,
            contact_generation,
            shape_id_0,
            shape_id_1,
            body_id_0,
            body_id_1,
            body_q,
            rigid_contact_normal[idx],
        )
        if slot < -1:
            contact_lambda[idx] = wp.vec3()
            contact_lambda_normal[idx] = 0.0
            contact_lambda_angular[idx] = wp.vec3()
            return

        cp0_local = rigid_contact_point0[idx]
        cp1_local = rigid_contact_point1[idx]
        anchor0_local = cp0_local + rigid_contact_offset0[idx]
        anchor1_local = cp1_local + rigid_contact_offset1[idx]

        if body_id_0 >= 0:
            p0_world = wp.transform_point(body_q[body_id_0], cp0_local)
            a0_world = wp.transform_point(body_q[body_id_0], anchor0_local)
            a0_prev = wp.transform_point(body_q_prev[body_id_0], anchor0_local)
        else:
            p0_world = cp0_local
            a0_world = anchor0_local
            a0_prev = anchor0_local

        if body_id_1 >= 0:
            p1_world = wp.transform_point(body_q[body_id_1], cp1_local)
            a1_world = wp.transform_point(body_q[body_id_1], anchor1_local)
            a1_prev = wp.transform_point(body_q_prev[body_id_1], anchor1_local)
        else:
            p1_world = cp1_local
            a1_world = anchor1_local
            a1_prev = anchor1_local

        n = rigid_contact_normal[idx]
        C_n_raw = -contact_surface_separation(
            p0_world, p1_world, n, rigid_contact_margin0[idx], rigid_contact_margin1[idx]
        )

        rho_n = contact_normal_rho[idx]
        material_k = _normal_material(contact_material_ke[idx], slot)
        lam_vec = contact_lambda[idx]
        # Friction record: (sliding, torsional, rolling).
        friction_mu = contact_material_mu[idx]
        mu = friction_mu[0]
        mu_torsional = friction_mu[1]
        mu_rolling = friction_mu[2]

        C0_vec = contact_C0[idx]
        normal_bias, C0_t_vec = C0_vec[3], _contact_tangent_reference(C0_vec)
        # Ordinary rows must use the same bias as the body solve on both sides
        # of touch. Dropping a positive bias at a gap can revive a released load.
        # Hard mesh recovery still releases its displacement target on separation.
        if slot >= 0 and C_n_raw < 0.0:
            normal_bias = 0.0
        C_stab_n = C_n_raw - normal_bias

        rel_disp = (a0_world - a0_prev) - (a1_world - a1_prev)
        if rigid_contact_surface_velocity:
            rel_disp -= rigid_contact_surface_velocity[idx] * dt
        tangential_disp = rel_disp - n * wp.dot(n, rel_disp)
        tangent_residual = tangential_disp + (1.0 - stab_alpha) * C0_t_vec

        lam_n_old = contact_lambda_normal[idx]
        lam_n_new = float(0.0)
        normal_load = float(0.0)
        if contact_material_kd[idx] > 0.0 and not wp.isinf(material_k):
            if (
                C_stab_n > 0.0
                or lam_n_old > 0.0
                or (
                    stab_alpha > 0.0
                    and contact_start_compression[idx] < normal_bias
                    and C_n_raw > contact_start_compression[idx]
                )
            ):
                activation_penetration, increment = _contact_damping_activation(
                    contact_start_compression[idx], normal_bias, C_n_raw
                )
                normal_load, lam_n_new, _metric = _contact_damped_normal_response(
                    C_stab_n,
                    activation_penetration,
                    material_k,
                    contact_material_kd[idx],
                    rho_n,
                    lam_n_old,
                    dt,
                    increment,
                )
        else:
            lam_n_new = wp.max(_alm_relaxed_ascent(lam_n_old, C_stab_n, material_k, rho_n), 0.0)
            normal_load = lam_n_new
        if wp.static(track_support_changes):
            if contact_counted[idx] == wp.uint8(0) and lam_n_new > 0.0:
                contact_counted[idx] = wp.uint8(1)
                next_stamp = support_stamp + 1
                wp.atomic_max(contact_support_changed, contact_support_changed.shape[0] - 1, next_stamp)
                if body_id_0 >= 0 and body_inv_mass[body_id_0] > 0.0:
                    wp.atomic_max(contact_support_changed, body_id_0, next_stamp)
                if body_id_1 >= 0 and body_inv_mass[body_id_1] > 0.0:
                    wp.atomic_max(contact_support_changed, body_id_1, next_stamp)
        if wp.static(track_applied):
            if applied == 0 and lam_n_new > lam_n_old:
                lam_n_new = wp.max(lam_n_old, 0.0)
        # The tangent trial is projected into the Coulomb disk of the updated normal load.
        lam_t_new = _project_friction_update_force_only(
            lam_vec - n * lam_n_old, tangent_residual, n, contact_tangent_rho[idx], mu * normal_load
        )
        lam_new = n * lam_n_new + lam_t_new

        # Read everything before the first store; a load after a may-alias store waits for it.
        # Contact-frame setup zeroed the angular multiplier of a row without angular friction.
        if mu_torsional > 0.0 or mu_rolling > 0.0:
            torsional_rho = contact_torsional_rho[idx]
            rolling_rho = contact_rolling_rho[idx]
            if wp.static(refresh_angular_conditioning) and refresh_contact_angular_conditioning == 1:
                pair_angular_compliance = wp.mat33(0.0)
                if body_id_0 >= 0:
                    pair_angular_compliance += body_contact_free_angular_compliance[body_id_0]
                if body_id_1 >= 0:
                    pair_angular_compliance += body_contact_free_angular_compliance[body_id_1]
                refreshed_torsional_rho, refreshed_rolling_rho = _contact_angular_conditioning_scales_from_mobility(
                    pair_angular_compliance, n, 1.0
                )
                # Keep the inertia seed from contact-frame setup if the local factorization is invalid;
                # frame setup already zeroed the rho of a channel without friction.
                if mu_torsional > 0.0 and wp.isfinite(refreshed_torsional_rho) and refreshed_torsional_rho > 0.0:
                    torsional_rho = refreshed_torsional_rho
                if mu_rolling > 0.0 and wp.isfinite(refreshed_rolling_rho[0, 0]) and refreshed_rolling_rho[0, 0] > 0.0:
                    rolling_rho = refreshed_rolling_rho

            # Use the body solve's angular law with the updated normal load,
            # omitting the unused 3x3 solve metric.
            lam_angular_new = wp.vec3(0.0)
            if normal_load > 0.0:
                ang_disp = -_relative_angular_displacement(body_id_0, body_id_1, body_q, body_q_prev)
                ang_disp_n = wp.dot(ang_disp, n)
                tor_lim = mu_torsional * normal_load
                tor_trial = wp.dot(contact_lambda_angular[idx], n) + torsional_rho * ang_disp_n
                # Remove the spin before the rolling projection scales its float32 residual by rho.
                rol_disp = ang_disp - n * ang_disp_n
                rol_torque = _project_friction_update_force_only(
                    contact_lambda_angular[idx], rol_disp, n, rolling_rho, mu_rolling * normal_load
                )
                lam_angular_new = n * wp.clamp(tor_trial, -tor_lim, tor_lim) + rol_torque
            if wp.static(refresh_angular_conditioning) and refresh_contact_angular_conditioning == 1:
                contact_torsional_rho[idx] = torsional_rho
                contact_rolling_rho[idx] = rolling_rho
            contact_lambda_angular[idx] = lam_angular_new
        contact_lambda[idx] = lam_new
        contact_lambda_normal[idx] = lam_n_new

    # ``module="unique"`` kernels do not inherit this file's module options.
    wp.set_module_options({"enable_backward": False}, module=update_duals_body_body_contacts.module)
    return update_duals_body_body_contacts


update_duals_body_body_contacts = create_update_duals_body_body_contacts()


# -----------------------------
# Post-iteration kernels (after all iterations)
# -----------------------------
@wp.kernel
def update_body_velocity(
    dt: float,
    body_q: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    body_q_prev: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_qd_mirror: wp.array[wp.spatial_vector],
    body_q_out: wp.array[wp.transform],
):
    """
    Update body velocities from position changes (world frame).

    Computes linear and angular velocities using finite differences.
    Also transfers the final body poses to body_q_out (fused copy from
    the in-place Gauss-Seidel iteration buffer to state_out).

    Linear: v = (com_current - com_prev) / dt
    Angular: omega from quaternion difference dq = q * q_prev^-1

    Args:
        dt: Time step.
        body_q: Current body transforms (world), from state_in (in-place iteration buffer).
        body_com: Center of mass offsets (local frame).
        body_q_prev: Previous body transforms (input/output), advanced to the
            current pose for the next step. ``SolverVBD.reset()`` is the supported
            way to establish a new baseline after a discontinuous pose change.
        body_qd: Output body velocities (spatial vectors, world frame), bound to state_out.
        body_qd_mirror: Output body velocities, bound to state_in. Mirrors body_qd so the
            next step's forward integrator sees the finalized velocity even when the
            caller's Python-level state swap is not recorded in a captured CUDA graph.
        body_q_out: Output body transforms (state_out), fused copy of body_q.
    """
    tid = wp.tid()

    # Read transforms
    pose = body_q[tid]
    pose_prev = body_q_prev[tid]

    x = wp.transform_get_translation(pose)
    x_prev = wp.transform_get_translation(pose_prev)
    q = wp.transform_get_rotation(pose)
    q_prev = wp.transform_get_rotation(pose_prev)

    # Compute COM positions
    com_local = body_com[tid]
    x_com = x + wp.quat_rotate(q, com_local)
    x_com_prev = x_prev + wp.quat_rotate(q_prev, com_local)

    # Linear velocity
    v = (x_com - x_com_prev) / dt

    # Angular velocity
    omega = quat_velocity(q, q_prev, dt)

    body_qd[tid] = wp.spatial_vector(v, omega)

    # Mirror to state_in (CUDA-graph-capture safety).
    body_qd_mirror[tid] = wp.spatial_vector(v, omega)

    # Advance body_q_prev for next step (for kinematic bodies this is the only write).
    body_q_prev[tid] = pose

    body_q_out[tid] = pose


@wp.kernel
def update_rod_dahl_state(
    # Joint geometry
    joint_type: wp.array[int],
    joint_enabled: wp.array[bool],
    joint_parent: wp.array[int],
    joint_child: wp.array[int],
    joint_X_p: wp.array[wp.transform],
    joint_X_c: wp.array[wp.transform],
    joint_constraint_start: wp.array[int],
    joint_material_k: wp.array[float],
    joint_rod_rest_kb_local: wp.array[wp.vec3],
    joint_rod_rest_twist: wp.array[float],
    # Body states (final, after solver convergence)
    body_q: wp.array[wp.transform],
    # Dahl model parameters (PER-JOINT arrays, isotropic)
    joint_eps_max: wp.array[float],
    joint_tau: wp.array[float],
    # Dahl state (inputs - from previous timestep, outputs - to next timestep) - component-wise (vec3)
    joint_sigma_prev: wp.array[wp.vec3],  # input/output
    joint_kappa_prev: wp.array[wp.vec3],  # input/output
    joint_dkappa_prev: wp.array[wp.vec3],  # input/output (stores Delta kappa)
):
    """
    Persist rod Dahl hysteresis state after solver convergence.

    State is diagonal in [bend_x, bend_y, twist_z] and uses the authored bend/twist
    stiffness.
    """
    j = wp.tid()
    zero = wp.vec3(0.0)

    if joint_type[j] != JointType.ROD:
        return

    parent = joint_parent[j]
    child = joint_child[j]
    if child < 0:
        return

    if parent >= 0:
        X_wp = body_q[parent] * joint_X_p[j]
    else:
        X_wp = joint_X_p[j]
    X_wc = body_q[child] * joint_X_c[j]

    q_wp = wp.transform_get_rotation(X_wp)
    q_wc = wp.transform_get_rotation(X_wc)

    kappa_final = compute_geometric_rod_kappa_cached_z(
        q_wp,
        q_wc,
        joint_rod_rest_kb_local[j],
        joint_rod_rest_twist[j],
    )

    c_start = joint_constraint_start[j]
    k_dahl = _rod_dahl_active_stiffness(
        c_start,
        joint_material_k,
    )

    # Inactive modes clear stress and use the current strain as the next baseline.
    if not joint_enabled[j] or (k_dahl[0] <= 0.0 and k_dahl[1] <= 0.0 and k_dahl[2] <= 0.0):
        joint_kappa_prev[j] = kappa_final
        joint_sigma_prev[j] = zero
        joint_dkappa_prev[j] = zero
        return

    # Stored Dahl state from the previous converged timestep.
    kappa_old = joint_kappa_prev[j]
    d_kappa_old = joint_dkappa_prev[j]
    sigma_old = joint_sigma_prev[j]
    d_kappa = rod_bend_twist_delta(kappa_final, kappa_old)

    eps_max = joint_eps_max[j]  # Maximum persistent strain [rad]
    tau = joint_tau[j]  # Memory decay length [rad]

    if eps_max <= 0.0 or tau <= 0.0:
        joint_sigma_prev[j] = zero
        joint_kappa_prev[j] = kappa_final
        joint_dkappa_prev[j] = d_kappa
        return

    sigma_final_out = zero
    d_kappa_out = zero

    for axis in range(3):
        sigma_max = k_dahl[axis] * eps_max  # [N*m]
        if sigma_max <= 0.0:
            continue

        sigma_i_next, _direction = _advance_dahl_axis(
            d_kappa[axis],
            d_kappa_old[axis],
            sigma_old[axis],
            sigma_max,
            tau,
        )
        sigma_final_out[axis] = sigma_i_next
        d_kappa_out[axis] = d_kappa[axis]

    # Store final vector state for next timestep: [bend_x, bend_y, twist_z].
    joint_sigma_prev[j] = sigma_final_out
    joint_kappa_prev[j] = kappa_final
    joint_dkappa_prev[j] = d_kappa_out


# =====================================================================================
# Rigid-body Divide-and-Truncate (DAT) penetration-free truncation.
#
# Reference: "Divide and Truncate: A Penetration and Inversion Free Framework for Coupled
# Multi-physics Systems" (SIGGRAPH 2026), Algorithm 1.
#
# Rigid bodies follow curved vertex trajectories under interpolated pose updates. Per-contact
# division planes are enforced by sampling + bisection (Alg. 1, Stage 1), optionally
# followed by interval verification of the complete prefix arc (Alg. 1, Stage 2).
#
# The kernels consume only the abstract ``Contacts`` record fields (shape ids, points,
# normals, margins, soft feature indices + barycentrics) plus reference/candidate poses,
# so they are insensitive to which detection backend produced the contacts.
# =====================================================================================

# Uniform samples along the trajectory used to bracket the first plane crossing.
DAT_TRAJECTORY_SAMPLES = wp.constant(8)
# Bisection refinements of the bracketed crossing time.
DAT_BISECTION_ITERATIONS = wp.constant(16)
# Empty half-width kept on each side of a DAT plane. This is large relative to
# the nanometer-scale FP32 plane-crossing failures observed in the meter-scale
# examples, while remaining visually negligible.
DAT_SEPARATION_EPS = wp.constant(1.0e-6)

_FLOAT32_EPS = wp.constant(1.1920929e-7)
"""Distance from 1.0 to the next float32.

For a normal float32 value ``S = m * 2**e``, where ``1 <= m < 2``, adjacent
values are ``2**(e - 23)`` apart. Because ``_FLOAT32_EPS = 2**-23``, the
product ``_FLOAT32_EPS * abs(S) = m * 2**(e - 23)`` is between one and two
such spacings.
"""
DAT_ULP_FACTOR = wp.constant(4.0)
"""Keep the DAT separation band roughly four to eight float32 spacings wide when needed."""


@wp.func
def dat_separation_epsilon(coordinate_scale: float):
    """Return a representable DAT half-band at the given coordinate scale."""
    return wp.max(DAT_SEPARATION_EPS, DAT_ULP_FACTOR * _FLOAT32_EPS * coordinate_scale)


@wp.func
def _certify_primitive_pair_separator(
    raw_n: wp.vec3,
    soft_vertices: wp.mat33,
    soft_count: int,
    rigid_vertices: wp.mat33,
    rigid_count: int,
):
    """Normalize one candidate axis and certify the assigned complete-primitive sides."""
    length = wp.length(raw_n)
    if length <= _SMALL_LENGTH_EPS:
        return False, wp.vec3(0.0), soft_vertices[0], rigid_vertices[0], float(0.0)
    n = raw_n / length

    # Translate the projection origin to a primitive vertex. Subtracting two
    # absolute world-space projections loses a micrometer gap at meter-scale
    # coordinates.
    origin = rigid_vertices[0]
    soft_support = soft_vertices[0]
    soft_projection = wp.dot(n, soft_vertices[0] - origin)
    for i in range(1, soft_count):
        vertex = soft_vertices[i]
        projection = wp.dot(n, vertex - origin)
        if projection < soft_projection:
            soft_projection = projection
            soft_support = vertex

    rigid_support = rigid_vertices[0]
    rigid_projection = float(0.0)
    for i in range(1, rigid_count):
        vertex = rigid_vertices[i]
        projection = wp.dot(n, vertex - origin)
        if projection > rigid_projection:
            rigid_projection = projection
            rigid_support = vertex

    gap = soft_projection - rigid_projection
    # Closed half-spaces at zero gap do not preserve strict material-primitive
    # separation: VT/TV can intersect tangentially in a face plane just as EE
    # can cross inside a shared plane. DAT's backoff should keep a safe reference
    # strictly separated, so every zero-gap row fails closed.
    valid = gap > 0.0
    return valid, n, soft_support, rigid_support, gap


@wp.func
def _certify_unoriented_primitive_pair_separator(
    axis: wp.vec3,
    positive_vertices: wp.mat33,
    positive_count: int,
    negative_vertices: wp.mat33,
    negative_count: int,
):
    """Orient and certify one candidate axis against two complete primitives."""
    valid, n, positive_support, negative_support, gap = _certify_primitive_pair_separator(
        axis,
        positive_vertices,
        positive_count,
        negative_vertices,
        negative_count,
    )
    if valid:
        return valid, n, positive_support, negative_support, gap
    return _certify_primitive_pair_separator(
        -axis,
        positive_vertices,
        positive_count,
        negative_vertices,
        negative_count,
    )


@wp.func
def _normalized_feature_cross(first: wp.vec3, second: wp.vec3):
    """Return a unit cross product only when its relative sine is well-conditioned."""
    first_length_sq = wp.length_sq(first)
    second_length_sq = wp.length_sq(second)
    if (
        first_length_sq <= _SMALL_LENGTH_EPS * _SMALL_LENGTH_EPS
        or second_length_sq <= _SMALL_LENGTH_EPS * _SMALL_LENGTH_EPS
    ):
        return wp.vec3(0.0)
    feature_cross = wp.cross(first, second)
    cross_length_sq = wp.length_sq(feature_cross)
    # Below a relative sine of 1e-4 (squared: 1e-8) the cross product is too poorly
    # conditioned to normalize reliably in float32; EE then uses its parallel-edge fallback.
    threshold_sq = 1.0e-8 * first_length_sq * second_length_sq
    if cross_length_sq <= threshold_sq:
        return wp.vec3(0.0)
    # Normalize before generic candidate certification: the raw cross product
    # has units of length squared, whereas a candidate normal is dimensionless.
    return feature_cross / wp.sqrt(cross_length_sq)


@wp.func
def _closest_point_on_segment_stable(point: wp.vec3, segment_a: wp.vec3, segment_b: wp.vec3):
    """Project a point onto a segment from the numerically nearer endpoint."""
    direction = segment_b - segment_a
    length_sq = wp.length_sq(direction)
    if length_sq <= _SMALL_LENGTH_EPS * _SMALL_LENGTH_EPS:
        return segment_a

    if wp.length_sq(point - segment_a) <= wp.length_sq(point - segment_b):
        t = wp.clamp(wp.dot(point - segment_a, direction) / length_sq, 0.0, 1.0)
        return segment_a + t * direction

    reverse_direction = -direction
    t = wp.clamp(wp.dot(point - segment_b, reverse_direction) / length_sq, 0.0, 1.0)
    return segment_b + t * reverse_direction


@wp.func
def find_vertex_triangle_separator(
    vertex: wp.vec3,
    triangle_a: wp.vec3,
    triangle_b: wp.vec3,
    triangle_c: wp.vec3,
    normal_hint: wp.vec3,
    separation_eps: float = DAT_SEPARATION_EPS,
):
    """Find a certified separator pointing from a triangle toward a vertex.

    Candidate indices are the recomputed closest-point direction, triangle face
    normal, the three in-plane edge support axes (AB, AC, BC), and ``normal_hint``.
    Both signs are tested, and every triangle vertex must lie on the negative side.
    ``normal_hint`` is an optional caller-supplied axis (zero skips it). Soft
    self-contact passes zero; rigid-soft BVH rows pass the collision-pipeline normal.
    """
    vertex_primitive = wp.mat33(0.0)
    vertex_primitive[0] = vertex
    triangle = wp.mat33(0.0)
    triangle[0] = triangle_a
    triangle[1] = triangle_b
    triangle[2] = triangle_c

    closest, _bary, _feature = triangle_closest_point(triangle_a, triangle_b, triangle_c, vertex)
    closest_axis = vertex - closest
    closest_axis_length = wp.length(closest_axis)

    # The closest-point distance is only a cheap gate. Return this axis only
    # when its certified complete-primitive support gap also spans the DAT band.
    if closest_axis_length >= 2.0 * separation_eps:
        valid, n, vertex_support, triangle_support, gap = _certify_primitive_pair_separator(
            closest_axis,
            vertex_primitive,
            1,
            triangle,
            3,
        )
        if valid and gap >= 2.0 * separation_eps:
            return valid, n, vertex_support, triangle_support, gap, 0

    face_axis = _normalized_feature_cross(triangle_b - triangle_a, triangle_c - triangle_a)
    best_valid = False
    best_n = wp.vec3(0.0)
    best_vertex_support = vertex
    best_triangle_support = triangle_a
    best_gap = float(0.0)
    best_candidate_index = int(-1)

    for candidate_index in range(6):
        candidate_axis = closest_axis
        if candidate_index == 1:
            candidate_axis = face_axis
        elif candidate_index >= 2 and candidate_index <= 4:
            edge_start = int(0)
            edge_end = candidate_index - 1
            if candidate_index == 4:
                edge_start = int(1)
                edge_end = int(2)
            candidate_axis = wp.cross(face_axis, triangle[edge_end] - triangle[edge_start])
        elif candidate_index == 5:
            candidate_axis = normal_hint

        valid, n, vertex_support, triangle_support, gap = _certify_unoriented_primitive_pair_separator(
            candidate_axis,
            vertex_primitive,
            1,
            triangle,
            3,
        )
        if valid and (not best_valid or gap > best_gap):
            best_valid = True
            best_n = n
            best_vertex_support = vertex_support
            best_triangle_support = triangle_support
            best_gap = gap
            best_candidate_index = candidate_index

    return best_valid, best_n, best_vertex_support, best_triangle_support, best_gap, best_candidate_index


@wp.func
def find_edge_edge_separator(
    edge0_a: wp.vec3,
    edge0_b: wp.vec3,
    edge1_a: wp.vec3,
    edge1_b: wp.vec3,
    normal_hint: wp.vec3,
    separation_eps: float = DAT_SEPARATION_EPS,
):
    """Find a certified separator pointing from ``edge1`` toward ``edge0``.

    Candidate zero is Warp's ordinary closest-point direction. If it cannot
    provide the full DAT separation band, candidates one through eight are the
    edge cross product, the four endpoint-to-opposite-segment directions, the
    closest direction projected perpendicular to each edge, and ``normal_hint``.
    Every candidate is tested in both orientations against both complete edges.
    ``normal_hint`` is an optional caller-supplied axis (zero skips it). Soft
    self-contact passes zero; rigid-soft BVH rows pass the collision-pipeline normal.
    """
    edge0_vertices = wp.mat33(0.0)
    edge0_vertices[0] = edge0_a
    edge0_vertices[1] = edge0_b
    edge1_vertices = wp.mat33(0.0)
    edge1_vertices[0] = edge1_a
    edge1_vertices[1] = edge1_b

    edge0 = edge0_b - edge0_a
    edge1 = edge1_b - edge1_a
    # Warp compares its final argument against squared edge lengths.
    closest_parameters = wp.closest_point_edge_edge(
        edge0_a,
        edge0_b,
        edge1_a,
        edge1_b,
        _SMALL_LENGTH_EPS * _SMALL_LENGTH_EPS,
    )
    general_closest_axis = edge0_a + closest_parameters[0] * edge0 - edge1_a - closest_parameters[1] * edge1

    best_valid, best_n, best_edge0_support, best_edge1_support, best_gap = _certify_unoriented_primitive_pair_separator(
        general_closest_axis,
        edge0_vertices,
        2,
        edge1_vertices,
        2,
    )
    best_candidate_index = int(0)
    if not best_valid:
        best_candidate_index = int(-1)
    elif best_gap >= 2.0 * separation_eps:
        return best_valid, best_n, best_edge0_support, best_edge1_support, best_gap, best_candidate_index

    edge0_length_sq = wp.length_sq(edge0)
    edge1_length_sq = wp.length_sq(edge1)
    edge_cross_axis = _normalized_feature_cross(edge1, edge0)

    for candidate_index in range(1, 9):
        candidate_axis = edge_cross_axis
        if candidate_index == 2:
            candidate_axis = edge0_a - _closest_point_on_segment_stable(edge0_a, edge1_a, edge1_b)
        elif candidate_index == 3:
            candidate_axis = edge0_b - _closest_point_on_segment_stable(edge0_b, edge1_a, edge1_b)
        elif candidate_index == 4:
            candidate_axis = _closest_point_on_segment_stable(edge1_a, edge0_a, edge0_b) - edge1_a
        elif candidate_index == 5:
            candidate_axis = _closest_point_on_segment_stable(edge1_b, edge0_a, edge0_b) - edge1_b
        elif candidate_index == 6:
            candidate_axis = wp.vec3(0.0)
            if edge0_length_sq > _SMALL_LENGTH_EPS * _SMALL_LENGTH_EPS:
                candidate_axis = general_closest_axis - wp.dot(general_closest_axis, edge0) / edge0_length_sq * edge0
        elif candidate_index == 7:
            candidate_axis = wp.vec3(0.0)
            if edge1_length_sq > _SMALL_LENGTH_EPS * _SMALL_LENGTH_EPS:
                candidate_axis = general_closest_axis - wp.dot(general_closest_axis, edge1) / edge1_length_sq * edge1
        elif candidate_index == 8:
            candidate_axis = normal_hint

        valid, n, edge0_support, edge1_support, gap = _certify_unoriented_primitive_pair_separator(
            candidate_axis,
            edge0_vertices,
            2,
            edge1_vertices,
            2,
        )
        if valid and (not best_valid or gap > best_gap):
            best_valid = True
            best_n = n
            best_edge0_support = edge0_support
            best_edge1_support = edge1_support
            best_gap = gap
            best_candidate_index = candidate_index

    return best_valid, best_n, best_edge0_support, best_edge1_support, best_gap, best_candidate_index


@wp.func
def find_primitive_pair_separator(
    soft_indices: wp.vec3i,
    rigid_indices: wp.vec3i,
    soft_vertices: wp.mat33,
    rigid_vertices: wp.mat33,
    collision_normal: wp.vec3,
    separation_eps: float,
):
    """Dispatch one rigid-soft BVH pair using prepared reference-world positions.

    Matrix rows correspond to the ``-1``-padded indices identifying VT, TV, or EE.
    Returned ``n`` always points from the rigid primitive toward the soft primitive,
    independent of which side supplies the vertex in a VT pair.
    """
    is_vt = (
        soft_indices[0] >= 0
        and soft_indices[1] < 0
        and soft_indices[2] < 0
        and rigid_indices[0] >= 0
        and rigid_indices[1] >= 0
        and rigid_indices[2] >= 0
    )
    is_tv = (
        soft_indices[0] >= 0
        and soft_indices[1] >= 0
        and soft_indices[2] >= 0
        and rigid_indices[0] >= 0
        and rigid_indices[1] < 0
        and rigid_indices[2] < 0
    )
    is_ee = (
        soft_indices[0] >= 0
        and soft_indices[1] >= 0
        and soft_indices[2] < 0
        and rigid_indices[0] >= 0
        and rigid_indices[1] >= 0
        and rigid_indices[2] < 0
    )

    if is_vt:
        valid, n, soft_support, rigid_support, gap, candidate_index = find_vertex_triangle_separator(
            soft_vertices[0],
            rigid_vertices[0],
            rigid_vertices[1],
            rigid_vertices[2],
            collision_normal,
            separation_eps,
        )
        return valid, n, soft_support, rigid_support, gap, candidate_index

    if is_tv:
        valid, point_n, rigid_support, soft_support, gap, candidate_index = find_vertex_triangle_separator(
            rigid_vertices[0],
            soft_vertices[0],
            soft_vertices[1],
            soft_vertices[2],
            collision_normal,
            separation_eps,
        )
        return valid, -point_n, soft_support, rigid_support, gap, candidate_index

    if is_ee:
        valid, n, soft_support, rigid_support, gap, candidate_index = find_edge_edge_separator(
            soft_vertices[0],
            soft_vertices[1],
            rigid_vertices[0],
            rigid_vertices[1],
            collision_normal,
            separation_eps,
        )
        return valid, n, soft_support, rigid_support, gap, candidate_index

    wp.printf(
        "Warning: Unsupported rigid-soft DAT primitive layout: soft=(%d, %d, %d), rigid=(%d, %d, %d)\n",
        soft_indices[0],
        soft_indices[1],
        soft_indices[2],
        rigid_indices[0],
        rigid_indices[1],
        rigid_indices[2],
    )
    return False, wp.vec3(0.0), soft_vertices[0], rigid_vertices[0], float(0.0), int(-1)


@wp.func
def place_dat_division_plane(
    n: wp.vec3,
    negative_support: wp.vec3,
    gap: float,
    positive_approach: float,
    negative_approach: float,
    separation_eps: float = DAT_SEPARATION_EPS,
):
    """Place a DAT plane between the supports while reserving clearance on both sides.

    ``n`` points from ``negative_support`` toward the positive-side primitive.
    The approach values are the largest motions of the corresponding primitive
    toward the other side. Each side keeps at least 5 % of the gap and at least
    ``separation_eps``.
    """
    lmbd = float(0.5)
    if gap >= 2.0 * separation_eps:
        total_approach = positive_approach + negative_approach
        if total_approach > 0.0:
            lmbd = negative_approach / total_approach

        # Clamp the adaptive placement so each side keeps a fraction of the gap (the
        # rigid trajectory is evaluated at absolute float32 positions and needs real
        # clearance to its boundary) and, for small gaps, at least the (-eps, eps)
        # band that keeps the two primitive supports strictly separated.
        minimum_fraction = wp.max(0.05, separation_eps / gap)
        lmbd = wp.clamp(lmbd, minimum_fraction, 1.0 - minimum_fraction)

    # When the gap is smaller than 2*eps, lambda remains 0.5: the midpoint
    # maximizes the available clearance even though the full band cannot fit.
    plane_distance = lmbd * gap
    plane_point = negative_support + plane_distance * n
    return plane_point, lmbd


@wp.func
def planar_truncation_t(
    v: wp.vec3,
    delta_v: wp.vec3,
    n: wp.vec3,
    d: wp.vec3,
    gamma_r: float,
    minimum_signed_distance: float = 0.0,
):
    """Keep a straight vertex trajectory in the positive plane half-space.

    The allowed side satisfies
    ``dot(n, x - d) >= minimum_signed_distance``. Endpoint signs, rather than
    an absolute displacement tolerance, determine whether the segment crosses
    that boundary. A wrong-side start may move toward the allowed side but may
    not make its signed distance more negative.
    """
    s0 = wp.dot(n, v - d) - minimum_signed_distance
    normal_displacement = wp.dot(n, delta_v)
    s1 = s0 + normal_displacement

    if s0 < 0.0:
        if s1 >= s0:
            return 1.0
        return 0.0

    if s1 >= 0.0:
        return 1.0

    # s0 >= 0 and s1 < 0 imply a unique crossing on the segment.
    t = s0 / (s0 - s1)
    t = wp.clamp(t * gamma_r, 0.0, 1.0)
    return t


@wp.func
def rigid_pose_delta(q_ref: wp.transform, q_cur: wp.transform, com: wp.vec3):
    """Decompose the update from ``q_ref`` to ``q_cur`` into a COM translation and a
    world-frame rotation vector (shortest arc) about the COM.

    Returns (c0, dx, axis, angle): reference world COM, COM translation, and the
    axis-angle of the relative rotation.
    """
    c0 = wp.transform_point(q_ref, com)
    c1 = wp.transform_point(q_cur, com)
    q_rel = wp.transform_get_rotation(q_cur) * wp.quat_inverse(wp.transform_get_rotation(q_ref))
    q_rel = wp.normalize(q_rel)
    if q_rel[3] < 0.0:
        q_rel = wp.quat(-q_rel[0], -q_rel[1], -q_rel[2], -q_rel[3])
    axis, angle = wp.quat_to_axis_angle(q_rel)
    return c0, c1 - c0, axis, angle


@wp.func
def rigid_point_trajectory(
    t: float, c0: wp.vec3, dx: wp.vec3, axis: wp.vec3, angle: float, offset0: wp.vec3
) -> wp.vec3:
    """Position at ``t`` under linear translation and Rodrigues rotation.

    ``axis`` must be a unit world-space axis when ``angle`` is nonzero. A zero
    axis is permitted for the zero-angle identity trajectory.
    """
    ta = t * angle
    parallel = axis * wp.dot(axis, offset0)
    perpendicular = offset0 - parallel
    rotated = parallel + wp.cos(ta) * perpendicular + wp.sin(ta) * wp.cross(axis, offset0)
    return c0 + t * dx + rotated


@wp.func
def _rigid_trajectory_prefix_is_interval_safe(
    t: float,
    n: wp.vec3,
    d: wp.vec3,
    c0: wp.vec3,
    dx: wp.vec3,
    axis: wp.vec3,
    angle: float,
    offset0: wp.vec3,
    s0: float,
    maximum_signed_distance: float,
) -> bool:
    """Certify that the complete prefix trajectory ``[0, t]`` stays safe."""

    trajectory_range = rigid_point_plane_signed_distance_interval(0.0, t, n, d, c0, dx, axis, angle, offset0)
    if trajectory_range.upper < maximum_signed_distance:
        return True

    if s0 <= 0.0:
        # If the trajectory starts on or behind its assigned rigid-side boundary
        # and its signed plane distance is nonincreasing, the entire prefix is safe.
        derivative_range = rigid_point_plane_signed_distance_derivative_interval(0.0, t, n, dx, axis, angle, offset0)
        return derivative_range.upper <= 0.0

    return False


@wp.func
def rigid_trajectory_truncation_t(
    n: wp.vec3,
    d: wp.vec3,
    c0: wp.vec3,
    dx: wp.vec3,
    axis: wp.vec3,
    angle: float,
    offset0: wp.vec3,
    gamma_r: float,
    gamma_min: float = 1e-3,
    use_interval_arithmetic: bool = False,
    trajectory_samples: int = DAT_TRAJECTORY_SAMPLES,
    maximum_signed_distance: float = 0.0,
):
    """Return a backed-off interpolation parameter before a rigid point crosses a plane.

    Stage 1 always samples the trajectory and bisects the first bracketed
    crossing. The optional interval-arithmetic path additionally runs Stage 2:
    certify the complete prefix arc ``[0, t*]`` and shorten it by prefix
    bisection when needed.

    Args:
        n: World-space plane normal away from the rigid side. The allowed rigid
            side satisfies
            ``dot(n, x - d) <= maximum_signed_distance``.
        d: A world-space point on the division plane.
        c0: Body center of mass in world space at the reference pose (``t = 0``).
        dx: Proposed world-space COM displacement from the reference pose to the
            current pose. The trajectory translates the COM as ``c0 + t * dx``.
        axis: Unit world-space axis of the shortest-arc rotation from the
            reference orientation to the current orientation. It may be zero
            only when ``angle`` is zero.
        angle: Total shortest-arc rotation angle in radians. At parameter ``t``,
            the point has rotated by ``t * angle`` about ``axis``.
        offset0: World-space vector from ``c0`` to the body-fixed point at the
            reference pose.
        gamma_r: Multiplicative DAT safety factor applied to the last certified
            pre-crossing parameter.
        gamma_min: Additive parameter-space backoff from that parameter. The
            returned value uses the more conservative of ``gamma_r * t`` and
            ``t - gamma_min``.
        use_interval_arithmetic: Run the experimental interval-arithmetic Stage
            2 after the common sampling and bisection Stage 1.
        trajectory_samples: Number of uniform Stage-1 endpoint samples. The
            production default is ``DAT_TRAJECTORY_SAMPLES``; exposing it here
            allows focused tests to demonstrate sampling-parity failures.
        maximum_signed_distance: Signed boundary assigned to the rigid side.
            Rigid-soft DAT passes ``-epsilon`` to keep the rigid primitive
            outside the negative edge of the empty band.

    Returns:
        A truncation parameter in ``[0, 1]``. ``1`` accepts the complete proposed
        rigid update, while ``0`` blocks it at the reference pose.
    """
    s0 = wp.dot(n, rigid_point_trajectory(0.0, c0, dx, axis, angle, offset0) - d) - maximum_signed_distance
    candidate_t = float(1.0)
    crossed = bool(False)
    if s0 > 0.0:
        # Algorithm 1 assumes a valid starting half-space. A point already
        # inside the forbidden band may move only monotonically away from it.
        s_end = wp.dot(n, rigid_point_trajectory(1.0, c0, dx, axis, angle, offset0) - d) - maximum_signed_distance
        # An endpoint-only test is insufficient for rotation: an arc can first
        # worsen and then recover. Requiring the derivative to be nonpositive.
        derivative_range = rigid_point_plane_signed_distance_derivative_interval(0.0, 1.0, n, dx, axis, angle, offset0)
        if s_end <= s0 and derivative_range.upper <= _FLOAT32_MIN_NORMAL:
            return 1.0
        return 0.0
    else:
        # DAT Paper Algorithm 1, Stage 1: locate the first sampled sign change, then refine
        # that pointwise root bracket by ordinary bisection.
        t_lo = float(0.0)
        t_hi = float(1.0)
        for k in range(trajectory_samples):
            t_k = float(k + 1) / float(trajectory_samples)
            s_k = wp.dot(n, rigid_point_trajectory(t_k, c0, dx, axis, angle, offset0) - d) - maximum_signed_distance
            if s_k > 0.0:
                t_lo = float(k) / float(trajectory_samples)
                t_hi = t_k
                crossed = True
                break

        if crossed:
            for _j in range(DAT_BISECTION_ITERATIONS):
                t_mid = 0.5 * (t_lo + t_hi)
                s_mid = (
                    wp.dot(n, rigid_point_trajectory(t_mid, c0, dx, axis, angle, offset0) - d) - maximum_signed_distance
                )
                if s_mid <= 0.0:
                    t_lo = t_mid
                else:
                    t_hi = t_mid
            candidate_t = t_lo

    if use_interval_arithmetic:
        if not _rigid_trajectory_prefix_is_interval_safe(
            candidate_t, n, d, c0, dx, axis, angle, offset0, s0, maximum_signed_distance
        ):
            # DAT Paper Algorithm 1, Stage 2: prefix safety is monotone. Search for the
            # largest t whose complete trajectory prefix can be certified safe.
            t_lo = float(0.0)
            t_hi = candidate_t
            for _j in range(DAT_BISECTION_ITERATIONS):
                t_mid = 0.5 * (t_lo + t_hi)
                if _rigid_trajectory_prefix_is_interval_safe(
                    t_mid, n, d, c0, dx, axis, angle, offset0, s0, maximum_signed_distance
                ):
                    t_lo = t_mid
                else:
                    t_hi = t_mid
            candidate_t = t_lo
            crossed = True

    if crossed:
        return wp.clamp(wp.min(candidate_t * gamma_r, candidate_t - gamma_min), 0.0, 1.0)
    return 1.0


@wp.kernel
def apply_rigid_soft_truncation(
    # inputs
    soft_contact_count: wp.array[wp.int32],
    soft_contact_indices: wp.array[wp.vec3i],
    soft_contact_shape: wp.array[wp.int32],
    soft_contact_body_pos: wp.array[wp.vec3],
    soft_contact_normal: wp.array[wp.vec3],
    soft_contact_barycentric: wp.array[wp.vec3],
    soft_contact_rigid_indices: wp.array[wp.vec3i],
    shape_body: wp.array[wp.int32],
    shape_transform: wp.array[wp.transform],
    shape_scale: wp.array[wp.vec3],
    shape_source_ptr: wp.array[wp.handle],
    pos_prev_collision_detection: wp.array[wp.vec3],
    particle_displacements: wp.array[wp.vec3],
    body_q_ref: wp.array[wp.transform],
    body_q: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    gamma: float,
    use_interval_arithmetic: bool,
    # outputs
    truncation_ts: wp.array[float],
    body_truncation_ts: wp.array[float],
):
    """Joint DAT truncation for one rigid-soft contact: build the division plane from the
    reference configuration and atomically min-reduce the truncation scalars of the soft
    vertices (straight rays) and rigid primitive vertices (curved trajectories).

    Contacts self-describe their soft feature through ``soft_contact_indices`` (-1 padded
    particle ids) + barycentrics, uniformly for particle/edge/face records and independent
    of the detection backend that produced them. Dense BVH rows additionally identify the
    exact rigid triangle, edge, or vertex through ``soft_contact_rigid_indices``. This is
    the primitive-pair information required by Planar-DAT. Analytic SDF rows and SDF mesh
    rows leave those indices negative and truncate only their stored rigid surface point.

    Both sides of each contact are constrained against the same plane within a single
    thread, which is what preserves the separating property of the plane. One thread
    handles one contact row: it builds the plane once, truncates the soft primitive's at
    most three vertices, then locally reduces the rigid primitive's at most three curved
    vertex trajectories before one atomic body update.

    The soft straight-ray guard treats a vertex numerically on its plane as a
    boundary case: approach is blocked and separation remains free. Rigid curved
    trajectories instead distinguish only valid and wrong-side initial states.
    """
    contact_index = wp.tid()

    if contact_index >= soft_contact_count[0]:
        return

    indices = soft_contact_indices[contact_index]
    if indices[0] < 0:
        return
    bary = soft_contact_barycentric[contact_index]
    rigid_indices = soft_contact_rigid_indices[contact_index]

    # Reuse the same reference geometry for the separator and both DAT phases.
    soft_vertices = wp.mat33(0.0)
    for i in range(3):
        vi = indices[i]
        if vi >= 0:
            soft_vertices[i] = pos_prev_collision_detection[vi]
    # Analytic SDF rows use the stored soft anchor; BVH rows use complete primitives.
    x_ref = bary[0] * soft_vertices[0]
    for i in range(1, 3):
        vi = indices[i]
        if vi >= 0:
            x_ref += bary[i] * soft_vertices[i]

    shape_index = soft_contact_shape[contact_index]
    body_index = shape_body[shape_index]

    # Contact anchor on the rigid surface at the reference pose (world frame for statics).
    X_wb_ref = wp.transform_identity()
    if body_index >= 0:
        X_wb_ref = body_q_ref[body_index]
    # contact position on body, transformed to world frame
    bx0 = wp.transform_point(X_wb_ref, soft_contact_body_pos[contact_index])

    rigid_vertices = wp.mat33(0.0)
    rigid_vertices_body = wp.mat33(0.0)

    # Use a one-micrometer band around meter-scale scenes. At larger
    # world-coordinate magnitudes, increase it so the band remains several
    # representable float32 steps wide.
    coordinate_scale = float(1.0)
    for i in range(3):
        vi = indices[i]
        if vi >= 0:
            coordinate_scale = wp.max(coordinate_scale, wp.max(wp.abs(soft_vertices[i])))
    if rigid_indices[0] >= 0:
        mesh = shape_source_ptr[shape_index]
        X_bs = shape_transform[shape_index]
        X_wr_ref = wp.transform_multiply(X_wb_ref, X_bs)
        rigid_scale = shape_scale[shape_index]
        for i in range(3):
            rigid_index = rigid_indices[i]
            if rigid_index >= 0:
                x_shape = wp.cw_mul(wp.mesh_get_point(mesh, rigid_index), rigid_scale)
                # Body-local positions evaluate the candidate pose without reconstructing
                # them from rounded world coordinates; world positions serve the separator.
                rigid_vertices_body[i] = wp.transform_point(X_bs, x_shape)
                rigid_vertices[i] = wp.transform_point(X_wr_ref, x_shape)
                coordinate_scale = wp.max(coordinate_scale, wp.max(wp.abs(rigid_vertices[i])))
    else:
        coordinate_scale = wp.max(coordinate_scale, wp.max(wp.abs(bx0)))
    separation_eps = dat_separation_epsilon(coordinate_scale)

    if rigid_indices[0] >= 0:
        # Certify a separator for the prepared complete primitive pair.
        valid_plane, n, x_ref, bx0, gap, _candidate_index = find_primitive_pair_separator(
            indices,
            rigid_indices,
            soft_vertices,
            rigid_vertices,
            soft_contact_normal[contact_index],
            separation_eps,
        )
        if not valid_plane:
            wp.printf(
                "Warning: Rigid-soft DAT found no separating normal for BVH row %d: "
                "shape=%d, soft=(%d, %d, %d), rigid=(%d, %d, %d)\n",
                contact_index,
                shape_index,
                indices[0],
                indices[1],
                indices[2],
                rigid_indices[0],
                rigid_indices[1],
                rigid_indices[2],
            )
            # A failed dense row must not silently become a no-op: preserve the
            # reference configuration until a valid separator is available.
            for i in range(3):
                vi = indices[i]
                if vi >= 0:
                    wp.atomic_min(truncation_ts, vi, 0.0)
            if body_index >= 0:
                wp.atomic_min(body_truncation_ts, body_index, 0.0)
            return
    else:
        # Analytic SDF rows have no complete rigid primitive and retain their
        # stored surface point and normal. Clamp an existing penetration to a
        # zero plane gap so DAT does not construct a deeper target.
        n = soft_contact_normal[contact_index]
        pair_delta = x_ref - bx0
        gap = wp.max(wp.dot(n, pair_delta), 0.0)

    # Rigid-body update accumulated since the reference pose.
    c0 = wp.vec3(0.0)
    dx_body = wp.vec3(0.0)
    rot_axis = wp.vec3(0.0)
    rot_angle = float(0.0)
    body_is_moving = bool(False)
    if body_index >= 0:
        c0, dx_body, rot_axis, rot_angle = rigid_pose_delta(X_wb_ref, body_q[body_index], body_com[body_index])
        body_is_moving = wp.length_sq(dx_body) > 0.0 or rot_angle != 0.0

    # Adaptive plane placement follows Planar-DAT Eq. (10)/(12): each side's
    # approach is the maximum normal displacement of the complete paired
    # primitive, not the displacement interpolated at its closest point.
    # Here n points from the rigid primitive toward the soft primitive.
    delta_soft = float(0.0)
    for i in range(3):
        vi = indices[i]
        if vi >= 0:
            delta_soft = wp.max(delta_soft, -wp.dot(n, particle_displacements[vi]))
    delta_rigid = float(0.0)
    if body_is_moving:
        if rigid_indices[0] >= 0:
            # BVH mesh query
            for i in range(3):
                rigid_index = rigid_indices[i]
                if rigid_index >= 0:
                    x_rigid_end = wp.transform_point(body_q[body_index], rigid_vertices_body[i])
                    delta_rigid = wp.max(delta_rigid, wp.dot(n, x_rigid_end - rigid_vertices[i]))
        else:
            # SDF query
            anchor_end = wp.transform_point(body_q[body_index], soft_contact_body_pos[contact_index])
            delta_rigid = wp.max(wp.dot(n, anchor_end - bx0), 0.0)

    # BVH rows supply a certified complete-primitive support gap; SDF rows use
    # their non-negative signed contact gap. Only the normal coordinate defines
    # the plane, so the same placement formula applies to both representations.
    plane_point, _lmbd = place_dat_division_plane(n, bx0, gap, delta_soft, delta_rigid, separation_eps)

    # Soft side: n points toward its allowed positive half-space. Dense BVH
    # rows constrain every vertex of the complete soft primitive. The allowed
    # side begins epsilon beyond the division plane.
    for i in range(3):
        vi = indices[i]
        # DAT constrains the complete primitive, not only vertices carrying a
        # positive closest-point barycentric weight.  Endpoint/edge cases still
        # require every vertex of the paired edge or triangle to stay on its side.
        if vi >= 0:
            x_v = soft_vertices[i]
            t_v = planar_truncation_t(
                x_v,
                particle_displacements[vi],
                n,
                plane_point,
                gamma,
                separation_eps,
            )
            if t_v < 1.0:
                wp.atomic_min(truncation_ts, vi, t_v)

    # Rigid side: BVH rows truncate the exact rigid triangle/edge/vertex in the
    # detected primitive pair. Analytic SDF rows have no rigid primitive identity
    # and conservatively use only their stored surface point.
    if body_is_moving:
        t_b = float(1.0)
        if rigid_indices[0] >= 0:
            for i in range(3):
                rigid_index = rigid_indices[i]
                if rigid_index >= 0:
                    t_v = rigid_trajectory_truncation_t(
                        n,
                        plane_point,
                        c0,
                        dx_body,
                        rot_axis,
                        rot_angle,
                        rigid_vertices[i] - c0,
                        gamma,
                        1.0e-3,
                        use_interval_arithmetic,
                        DAT_TRAJECTORY_SAMPLES,
                        -separation_eps,
                    )
                    t_b = wp.min(t_b, t_v)
        else:
            t_b = rigid_trajectory_truncation_t(
                n,
                plane_point,
                c0,
                dx_body,
                rot_axis,
                rot_angle,
                bx0 - c0,
                gamma,
                1.0e-3,
                use_interval_arithmetic,
                DAT_TRAJECTORY_SAMPLES,
                -separation_eps,
            )
        if t_b < 1.0:
            wp.atomic_min(body_truncation_ts, body_index, t_b)


@wp.kernel
def apply_body_truncation_ts(
    # inputs
    body_q_ref: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    body_truncation_ts: wp.array[float],
    rigid_dat_body_bounding_radius: wp.array[float],
    rigid_dat_body_max_displacement: wp.array[float],
    # input/output
    body_q: wp.array[wp.transform],
):
    """Scale each body's accumulated pose update (reference -> candidate) by its truncation
    scalar, interpolating translation and rotation about the COM.

    Also applies the conservative isotropic bound: no point of the body may move farther
    than its rigid-soft budget (0.5 * gamma * soft-contact query gap) since the
    last collision detection, using
    |dx| + |angle| * bounding_radius as an upper bound of the largest point motion.
    """
    b = wp.tid()

    q_cur = body_q[b]
    q_ref = body_q_ref[b]
    com = body_com[b]
    c0, dx, axis, angle = rigid_pose_delta(q_ref, q_cur, com)

    t = body_truncation_ts[b]

    motion_bound = wp.length(dx) + wp.abs(angle) * rigid_dat_body_bounding_radius[b]
    max_point_displacement = rigid_dat_body_max_displacement[b]
    if motion_bound > max_point_displacement:
        # For any represented collision point,
        # ||x(t) - x(0)|| <= t * (||dx|| + |angle| * bounding_radius)
        #                  = t * motion_bound.
        # Therefore, t <= max_point_displacement / motion_bound guarantees
        # ||x(t) - x(0)|| <= max_point_displacement.
        t = wp.min(t, max_point_displacement / motion_bound)

    if t < 1.0:
        c_new = c0 + t * dx
        q_rot = wp.transform_get_rotation(q_ref)
        ta = t * angle
        if wp.abs(ta) > _SMALL_ANGLE_EPS:
            q_new = wp.normalize(wp.quat_from_axis_angle(axis, ta) * q_rot)
        else:
            half_w = axis * (ta * 0.5)
            q_new = wp.normalize(wp.quat(half_w[0], half_w[1], half_w[2], 1.0) * q_rot)
        body_q[b] = wp.transform(c_new - wp.quat_rotate(q_new, com), q_new)


@wp.kernel(enable_backward=False)
def select_variant_bounding_radius(
    body_variant: wp.array[wp.int32],
    variant_radius_start: wp.array[wp.int32],
    variant_radius: wp.array[float],
    # outputs
    rigid_dat_body_bounding_radius: wp.array[float],
):
    """Set each body's DAT bounding radius to that of its selected variant."""
    b = wp.tid()
    variant = body_variant[b]
    start = variant_radius_start[b]
    if variant >= 0 and start >= 0:
        rigid_dat_body_bounding_radius[b] = variant_radius[start + variant]
