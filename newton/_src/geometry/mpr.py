# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

# This code is based on the MPR implementation from Jitter Physics 2
# Original: https://github.com/notgiven688/jitterphysics2
# Copyright (c) Thorben Linneweber (MIT License)
# The code has been translated from C# to Python and modified for use in Newton.
#
# Jitter Physics 2's MPR implementation is itself based on XenoCollide.
# The XenoCollide license (zlib) is preserved in the function docstrings below
# as required by the zlib license terms.

"""
Minkowski Portal Refinement (MPR) collision detection algorithm.

This module implements the MPR algorithm for detecting collisions between convex shapes
and computing signed distance and contact information. MPR is an alternative to the
GJK+EPA approach that can be more efficient for penetrating contacts.

The algorithm works by:
1. Constructing an initial portal (triangle) in Minkowski space that contains the origin
2. Iteratively refining the portal by moving it closer to the origin
3. Computing signed distance and contact points once the origin is enclosed

Key features:
- Works directly with penetrating contacts (no need for EPA as a separate step)
- More numerically stable than EPA for deep penetrations
- Returns collision normal, signed distance, and witness points

The implementation uses support mapping to query shape geometry, making it applicable
to any convex shape that provides a support function.
"""

from typing import Any

import warp as wp

from .support_function import (
    _has_verified_hull,
    create_shape_center_function,
    create_shape_support_function,
)

_RAY_STEPS = wp.constant(4)


@wp.struct
class Vert:
    """Vertex structure for MPR algorithm containing points on both shapes."""

    B: wp.vec3  # Point on shape B
    BtoA: wp.vec3  # Vector from B to A


@wp.func
def vert_a(vert: Vert) -> wp.vec3:
    """Get point A by reconstructing from B and BtoA."""
    return vert.B + vert.BtoA


def create_support_map_function(support_func: Any, use_precomputed_center: bool = False, roll_sides: bool = False):
    """
    Factory function to create support mapping functions for MPR algorithm.

    This function creates specialized support mapping functions that work in Minkowski
    space (A - B) and handle coordinate transformations between local and world space.

    Args:
        support_func: Support mapping function for individual shapes that takes
                     (geometry, direction, data_provider) and returns a support point
        use_precomputed_center: Whether the geometry data supplies a cached center.
        roll_sides: Whether the Minkowski support queries both shapes from one call site.

    Returns:
        Tuple of three functions:
        - support_map_b: Support mapping for shape B with world space transformation
        - minkowski_support: Support mapping for Minkowski difference A - B
        - geometric_center: Computes geometric center of Minkowski difference
    """

    shape_support = create_shape_support_function(support_func)
    geometric_center = create_shape_center_function(use_precomputed_center)

    # Support mapping functions (these replace the MinkowskiDiff struct methods)
    @wp.func
    def support_map_b(
        geom_b: Any,
        direction: wp.vec3,
        orientation_b: wp.quat,
        position_b: wp.vec3,
        data_provider: Any,
    ) -> wp.vec3:
        """
        Support mapping for shape B with transformation.

        Args:
            geom_b: Shape B geometry data
            direction: Support direction in world space
            orientation_b: Orientation of shape B
            position_b: Position of shape B
            data_provider: Support mapping data provider

        Returns:
            Support point in world space
        """
        # Transform direction to local space of shape B
        tmp = wp.quat_rotate_inv(orientation_b, direction)

        # Get support point in local space
        result = shape_support(geom_b, tmp, data_provider)

        # Transform result to world space
        result = wp.quat_rotate(orientation_b, result)
        result = result + position_b

        return result

    @wp.func
    def minkowski_support(
        geom_a: Any,
        geom_b: Any,
        direction: wp.vec3,
        orientation_b: wp.quat,
        position_b: wp.vec3,
        extend: float,
        data_provider: Any,
    ) -> Vert:
        """
        Compute support point on Minkowski difference A - B.

        Args:
            geom_a: Shape A geometry data
            geom_b: Shape B geometry data
            direction: Support direction
            orientation_b: Orientation of shape B
            position_b: Position of shape B
            extend: Combined margin extension [m]
            data_provider: Support mapping data provider

        Returns:
            Vert containing support points
        """
        v = Vert()
        point_a = wp.vec3(0.0)
        if wp.static(roll_sides):
            # One call site for both shapes halves the inlined support copies; a runtime trip count keeps it rolled.
            sides = int(2)
            for side in range(sides):
                geom = geom_a
                local_direction = direction
                if side == 1:
                    geom = geom_b
                    local_direction = wp.quat_rotate_inv(orientation_b, -direction)
                point = shape_support(geom, local_direction, data_provider)
                if side == 0:
                    point_a = point
                else:
                    v.B = wp.quat_rotate(orientation_b, point) + position_b
        else:
            point_a = shape_support(geom_a, direction, data_provider)
            v.B = support_map_b(geom_b, -direction, orientation_b, position_b, data_provider)

        # Apply contact offset extension (skip normalize when extend is zero)
        if extend != 0.0:
            d = wp.normalize(direction) * extend * 0.5
            point_a = point_a + d
            v.B = v.B - d

        # Store BtoA vector
        v.BtoA = point_a - v.B

        return v

    return support_map_b, minkowski_support, geometric_center


@wp.func
def _enclosing_box_depth(
    half_a: wp.vec3, half_b: wp.vec3, rotation: wp.quat, position: wp.vec3
) -> tuple[wp.vec3, float]:
    """Bound the overlap depth along the face normals of two enclosing boxes."""
    axes_b = wp.quat_to_matrix(rotation)
    normal = wp.vec3(1.0, 0.0, 0.0)
    depth = float(1.0e30)
    for index in range(3):
        axis_a = wp.vec3(0.0)
        axis_a[index] = 1.0
        overlap_a = half_a[index] + wp.dot(wp.abs(axes_b[index]), half_b) - wp.abs(position[index])
        if overlap_a < depth:
            depth = overlap_a
            normal = axis_a if position[index] >= 0.0 else -axis_a
        axis_b = axes_b * axis_a
        offset_b = wp.dot(axis_b, position)
        overlap_b = half_b[index] + wp.dot(wp.abs(axis_b), half_a) - wp.abs(offset_b)
        if overlap_b < depth:
            depth = overlap_b
            normal = axis_b if offset_b >= 0.0 else -axis_b
    return normal, depth


def _no_depth_certificate():
    """Depth certificate for solvers without shape-specific minimum-depth tests."""

    @wp.func
    def applies(a: Any, b: Any) -> bool:
        return False

    @wp.func
    def solve(
        a: Any, b: Any, rotation: wp.quat, position: wp.vec3, provider: Any, hint: wp.vec3
    ) -> tuple[wp.vec3, float, bool]:
        return hint, 0.0, False

    @wp.func
    def cooperative(
        a: Any, b: Any, rotation: wp.quat, position: wp.vec3, provider: Any, hint: wp.vec3, lane: int, lanes: int
    ) -> tuple[bool, wp.vec3, float]:
        return False, hint, 0.0

    solve.applies = applies
    solve.cooperative = cooperative
    return solve


def create_solve_mpr(
    support_func: Any,
    _support_funcs: Any = None,
    depth_certificate: Any = None,
    _roll_sides: bool = False,
    extra_ray_steps: Any = None,
):
    """
    Factory function to create MPR solver with specific support and center functions.

    Args:
        support_func: Support mapping function for shapes.
        _support_funcs: Pre-built support functions tuple from
            :func:`create_support_map_function`. When provided, these are reused
            instead of creating new ones, allowing multiple solvers to share
            compiled support code.
        depth_certificate: Optional factory ``f(support) -> certificate`` for
            shape pairs whose minimum depth has a closed-form or otherwise
            exact test, such as :func:`~newton._src.geometry.penetration.create_solve_box_penetration`.
            ``certificate.applies(a, b)`` selects the pairs,
            ``certificate(a, b, rotation, position, provider, hint)`` returns
            ``(normal, depth, verified)``, and ``certificate.cooperative`` is
            the block-cooperative variant used by the split refinement
            kernel. MPR itself stays shape-agnostic.
        _roll_sides: ``roll_sides`` of the solver's own center-tie support, see
            :func:`create_support_map_function`.
        extra_ray_steps: Optional policy ``(geom_a, geom_b) -> int`` setting the extra
            directions per ray after all standard recovery paths fail. Nonpositive
            values disable recovery. The caller supplies the upper bound.

    Returns:
        ``solve_mpr`` wrapper function.  The core function is available as
        ``solve_mpr.core`` for callers that want to handle the relative-frame
        transform themselves (e.g. fused MPR+GJK). Split kernels use
        ``solve_mpr.portal_core`` for the bare portal pass, which also reports
        whether its witnesses are valid, and ``solve_mpr.refine_core`` to
        refine overlaps whose witnesses are not or for which the depth
        certificate applies.
    """

    has_extra_steps = extra_ray_steps is not None
    if _support_funcs is not None:
        _support_map_b, _minkowski_support, geometric_center = _support_funcs
    else:
        _support_map_b, _minkowski_support, geometric_center = create_support_map_function(support_func)

    shape_support = create_shape_support_function(support_func, center_ties=True)
    _, mpr_support, _ = create_support_map_function(shape_support, roll_sides=_roll_sides)

    # Import here because the simplex solver shares MPR's support-map types.
    from .simplex_solver import create_solve_closest_distance  # noqa: PLC0415

    solve_gjk = create_solve_closest_distance(
        support_func, _support_funcs=(_support_map_b, _minkowski_support, geometric_center)
    ).core

    @wp.func
    def certificate_support(
        a: Any, b: Any, direction: wp.vec3, rotation: wp.quat, position: wp.vec3, extend: float, provider: Any
    ) -> Vert:
        # A loose support walk supplies real vertices but not a proven upper
        # support bound. Query all vertices when certifying unverified hulls.
        query_a = a
        query_b = b
        if not _has_verified_hull(query_a, provider):
            query_a.shape_index = -1
        if not _has_verified_hull(query_b, provider):
            query_b.shape_index = -1
        return _minkowski_support(query_a, query_b, direction, rotation, position, extend, provider)

    if depth_certificate is not None:
        certificate = depth_certificate(certificate_support)
    else:
        certificate = _no_depth_certificate()

    @wp.func
    def portal_retry_seed(v0: Any, v1: Vert, v2: Vert, v3: Vert, normal: wp.vec3, seed: wp.vec3) -> wp.vec3:
        """Return an interior retry seed while preserving the first overlap ball."""
        # Shrinking the radius on retries can make the portal degenerate.
        radius = 2.0 * wp.length(seed)
        if radius == 0.0:
            radius = wp.abs(wp.dot(normal, v1.BtoA))
            for edge in range(3):
                edge_a = v1.BtoA
                edge_b = v2.BtoA
                if edge == 1:
                    edge_a = v2.BtoA
                    edge_b = v3.BtoA
                elif edge == 2:
                    edge_a = v3.BtoA
                    edge_b = v1.BtoA
                face = wp.cross(edge_a - v0.BtoA, edge_b - v0.BtoA)
                face_length = wp.length(face)
                if face_length > 0.0:
                    radius = wp.min(radius, wp.abs(wp.dot(face, v0.BtoA)) / face_length)
        return -normal * (0.5 * radius)

    @wp.func
    def solve_mpr_portal(
        geom_a: Any,
        geom_b: Any,
        orientation_b: wp.quat,
        position_b: wp.vec3,
        extend: float,
        data_provider: Any,
        seed: wp.vec3,
        MAX_ITER: int = 30,
        COLLIDE_EPSILON: float = 1e-5,
        retry_depth: float = 1.0e30,
    ) -> tuple[bool, wp.vec3, wp.vec3, wp.vec3, float, wp.vec3, bool]:
        """
        Core MPR algorithm implementation.

            XenoCollide is available under the zlib license:

            XenoCollide Collision Detection and Physics Library
            Copyright (c) 2007-2014 Gary Snethen http://xenocollide.com

            This software is provided 'as-is', without any express or implied warranty.
            In no event will the authors be held liable for any damages arising
            from the use of this software.
            Permission is granted to anyone to use this software for any purpose,
            including commercial applications, and to alter it and redistribute it freely,
            subject to the following restrictions:

            1. The origin of this software must not be misrepresented; you must
            not claim that you wrote the original software. If you use this
            software in a product, an acknowledgment in the product documentation
            would be appreciated but is not required.
            2. Altered source versions must be plainly marked as such, and must
            not be misrepresented as being the original software.
            3. This notice may not be removed or altered from any source distribution.

            The XenoCollide implementation below is altered and not identical to the
            original. The license is kept untouched.
        """
        NUMERIC_EPSILON = 1e-16

        # Initialize variables
        penetration = float(0.0)
        point_a = wp.vec3(0.0, 0.0, 0.0)
        point_b = wp.vec3(0.0, 0.0, 0.0)
        normal = wp.vec3(0.0, 0.0, 0.0)

        # Get geometric center
        v0 = geometric_center(geom_a, geom_b, orientation_b, position_b, data_provider)
        if wp.length_sq(seed) > 0.0:
            v0.BtoA = seed
        next_seed = wp.vec3(0.0)
        valid = bool(True)

        normal = v0.BtoA
        if wp.length_sq(normal) < NUMERIC_EPSILON:
            v0.BtoA = geometric_center.fallback(geom_a, v0.B)
            if wp.length_sq(v0.BtoA) < NUMERIC_EPSILON:
                # Probe three axes and use the direction with most support.
                best_dot = float(-1.0e30)
                best_dir = wp.vec3(1.0, 0.0, 0.0)
                for axis_idx in range(3):
                    probe = wp.vec3(0.0, 0.0, 0.0)
                    probe[axis_idx] = 1.0
                    sv = mpr_support(geom_a, geom_b, probe, orientation_b, position_b, extend, data_provider)
                    d = wp.dot(sv.BtoA, probe)
                    if d > best_dot:
                        best_dot = d
                        best_dir = probe
                v0.BtoA = best_dir * 1e-05

        normal = -v0.BtoA

        # First support point
        v1 = mpr_support(geom_a, geom_b, normal, orientation_b, position_b, extend, data_provider)

        point_a = vert_a(v1)
        point_b = v1.B

        if wp.dot(v1.BtoA, normal) <= 0.0:
            return False, point_a, point_b, normal, penetration, next_seed, valid

        normal = wp.cross(v1.BtoA, v0.BtoA)

        if wp.length_sq(normal) < NUMERIC_EPSILON * NUMERIC_EPSILON:
            normal = v1.BtoA - v0.BtoA
            normal = wp.normalize(normal)

            temp1 = v1.BtoA
            penetration = wp.dot(temp1, normal)

            return True, point_a, point_b, normal, penetration, next_seed, valid

        # Second support point
        v2 = mpr_support(geom_a, geom_b, normal, orientation_b, position_b, extend, data_provider)

        if wp.dot(v2.BtoA, normal) <= 0.0:
            return False, point_a, point_b, normal, penetration, next_seed, valid

        # Determine whether origin is on + or - side of plane
        temp1 = v1.BtoA - v0.BtoA
        temp2 = v2.BtoA - v0.BtoA
        normal = wp.cross(temp1, temp2)

        dist = wp.dot(normal, v0.BtoA)

        # If the origin is on the - side of the plane, reverse the direction
        if dist > 0.0:
            # Swap v1 and v2
            tmp_b = v1.B
            tmp_btoa = v1.BtoA
            v1.B = v2.B
            v1.BtoA = v2.BtoA
            v2.B = tmp_b
            v2.BtoA = tmp_btoa
            normal = -normal

        phase1 = int(0)
        phase2 = int(0)
        hit = bool(False)

        # Phase One: Identify a portal
        v3 = Vert()
        while True:
            while True:
                if phase1 > MAX_ITER:
                    return False, point_a, point_b, normal, penetration, next_seed, valid

                phase1 += 1

                v3 = mpr_support(geom_a, geom_b, normal, orientation_b, position_b, extend, data_provider)

                if wp.dot(v3.BtoA, normal) <= 0.0:
                    return False, point_a, point_b, normal, penetration, next_seed, valid

                # If origin is outside (v1.V(),v0.V(),v3.V()), then eliminate v2.V() and loop
                temp1 = wp.cross(v1.BtoA, v3.BtoA)
                if not (wp.dot(temp1, v0.BtoA) < 0.0):
                    break
                v2 = v3
                temp1 = v1.BtoA - v0.BtoA
                temp2 = v3.BtoA - v0.BtoA
                normal = wp.cross(temp1, temp2)

            # If origin is outside (v3.V(),v0.V(),v2.V()), then eliminate v1.V() and loop
            temp1 = wp.cross(v3.BtoA, v2.BtoA)
            if wp.dot(temp1, v0.BtoA) < 0.0:
                v1 = v3
                temp1 = v3.BtoA - v0.BtoA
                temp2 = v2.BtoA - v0.BtoA
                normal = wp.cross(temp1, temp2)
                continue

            break

        # Phase Two: Refine the portal
        v4 = Vert()
        while True:
            phase2 += 1

            # Compute normal of the wedge face
            temp1 = v2.BtoA - v1.BtoA
            temp2 = v3.BtoA - v1.BtoA
            normal = wp.cross(temp1, temp2)

            normal_sq = wp.length_sq(normal)

            # Can this happen??? Can it be handled more cleanly?
            if normal_sq < NUMERIC_EPSILON * NUMERIC_EPSILON:
                return hit, point_a, point_b, normal, penetration, next_seed, False

            if not hit:
                # Compute distance from origin to wedge face
                d = wp.dot(normal, v1.BtoA)
                # If the origin is inside the wedge, we have a hit
                hit = d >= 0.0

            v4 = mpr_support(geom_a, geom_b, normal, orientation_b, position_b, extend, data_provider)

            temp3 = v4.BtoA - v3.BtoA
            delta = wp.dot(temp3, normal)
            penetration = wp.dot(v4.BtoA, normal)

            # If the origin is on the surface of the wedge, return a hit
            if (
                delta * delta <= COLLIDE_EPSILON * COLLIDE_EPSILON * normal_sq
                or penetration <= 0.0
                or phase2 > MAX_ITER
            ):
                if hit:
                    inv_normal = 1.0 / wp.sqrt(normal_sq)
                    penetration *= inv_normal
                    normal = normal * inv_normal

                    # Barycentric interpolation to get witness points
                    temp3 = wp.cross(v1.BtoA, temp1)
                    gamma = wp.dot(temp3, normal) * inv_normal
                    temp3 = wp.cross(temp2, v1.BtoA)
                    beta = wp.dot(temp3, normal) * inv_normal
                    alpha = 1.0 - gamma - beta

                    point_a = alpha * vert_a(v1) + beta * vert_a(v2) + gamma * vert_a(v3)
                    point_b = alpha * v1.B + beta * v2.B + gamma * v3.B
                    # Symmetric contacts often project marginally outside the
                    # portal; only reject extrapolations that move a witness.
                    if alpha < 0.0 or beta < 0.0 or gamma < 0.0:
                        clamped = wp.vec3(wp.max(alpha, 0.0), wp.max(beta, 0.0), wp.max(gamma, 0.0))
                        clamped /= clamped[0] + clamped[1] + clamped[2]
                        offset_a = point_a - (
                            clamped[0] * vert_a(v1) + clamped[1] * vert_a(v2) + clamped[2] * vert_a(v3)
                        )
                        offset_b = point_b - (clamped[0] * v1.B + clamped[1] * v2.B + clamped[2] * v3.B)
                        if wp.max(wp.length_sq(offset_a), wp.length_sq(offset_b)) > COLLIDE_EPSILON * COLLIDE_EPSILON:
                            # The normal projection can lie outside an MPR portal.
                            # Restart along its normal from inside the enclosing tetrahedron.
                            # Reuse the first tetrahedron's inscribed ball on later retries.
                            next_seed = portal_retry_seed(v0, v1, v2, v3, normal, seed)
                            return hit, point_a, point_b, normal, penetration, next_seed, False

                    # Positive barycentric weights alone do not certify a
                    # boundary face when refinement runs out of iterations.
                    if delta * delta > COLLIDE_EPSILON * COLLIDE_EPSILON * normal_sq:
                        return hit, point_a, point_b, normal, penetration, next_seed, False

                    if penetration > retry_depth + COLLIDE_EPSILON:
                        # A valid portal can still land on a deeper face than
                        # the caller's bound. Reuse its interior ball to retry
                        # along the bounded direction without losing witnesses.
                        next_seed = portal_retry_seed(v0, v1, v2, v3, normal, seed)

                return hit, point_a, point_b, normal, penetration, next_seed, valid

            # Determine what region of the wedge the origin is in
            temp1 = wp.cross(v4.BtoA, v0.BtoA)
            dot = wp.dot(temp1, v1.BtoA)

            if dot >= 0.0:
                # Origin is outside of (v4.V(),v0.V(),v1.V())
                dot = wp.dot(temp1, v2.BtoA)
                if dot >= 0.0:
                    v1 = v4
                else:
                    v3 = v4
            else:
                # Origin is outside of (v4.V(),v0.V(),v2.V())
                dot = wp.dot(temp1, v3.BtoA)
                if dot >= 0.0:
                    v2 = v4
                else:
                    v1 = v4

    @wp.func
    def solve_mpr_raycast(
        geom_a: Any,
        geom_b: Any,
        orientation_b: wp.quat,
        position_b: wp.vec3,
        extend: float,
        data_provider: Any,
        normal: wp.vec3,
        COLLIDE_EPSILON: float,
        resume: wp.vec3,
        steps: int,
    ) -> tuple[wp.vec3, wp.vec3, wp.vec3, float, bool, wp.vec3]:
        """Return the next direction only if a moving search exhausted its budget."""
        direction = wp.normalize(normal)
        if wp.length_sq(direction) == 0.0:
            direction = wp.vec3(1.0, 0.0, 0.0)

        # The support plane bounds the depth along the initial ray. A
        # support vertex's length is not a depth: it can reach a far corner
        # of the Minkowski difference. Recover a contact pair within this
        # bound rather than returning the unrelated support vertices.
        support = mpr_support(geom_a, geom_b, direction, orientation_b, position_b, 0.0, data_provider)
        point_a = vert_a(support)
        point_b = support.B
        # GJK uses corner supports, even when MPR selected a face center.
        # Its roundoff follows those corner coordinates, not the much
        # smaller centered witnesses (e.g. a tiny triangle on a wide box).
        corner = _minkowski_support(geom_a, geom_b, direction, orientation_b, position_b, 0.0, data_provider)
        tolerance = wp.max(1.0, wp.max(wp.length(vert_a(corner)), wp.length(corner.B)))
        normal = direction
        penetration = wp.dot(support.BtoA, direction) + extend
        resolved = bool(False)
        # Provisional inflated points are replaced by resolved witnesses.
        point_a += normal * (0.5 * extend)
        point_b -= normal * (0.5 * extend)

        accuracy = COLLIDE_EPSILON * tolerance
        # Keep the initial support bound and tolerance when resuming a ray.
        continuing = wp.length_sq(resume) > 0.0
        if continuing:
            direction = resume
        next_direction = wp.vec3(0.0)
        for _optimization in range(steps):
            depth_before = float(1.0e30)
            if resolved:
                depth_before = penetration
            support = mpr_support(geom_a, geom_b, direction, orientation_b, position_b, 0.0, data_provider)
            translation = wp.dot(support.BtoA, direction) + 1e-5 * tolerance
            gradient = direction
            accepted = bool(False)
            ray_plane_valid = bool(False)
            ray_plane_depth = float(0.0)
            for _ray_step in range(30):
                separated, pa, pb, separating_normal, gap = solve_gjk(
                    geom_a,
                    geom_b,
                    orientation_b,
                    position_b + translation * direction,
                    0.0,
                    data_provider,
                    30,
                    1e-7 * tolerance,
                )
                if not separated or not wp.isfinite(gap) or gap < 0.0:
                    break
                pb = pb - translation * direction
                # Query physical shapes so the witnesses remain inside them.
                # Align the contact normal with their difference, preserving
                # the sign of a physical gap. Midpoint writers can then
                # reconstruct both witnesses without a tangential shift.
                physical_delta = pa - pb
                physical_length = wp.length(physical_delta)
                physical_depth = physical_length
                if wp.dot(physical_delta, separating_normal) < 0.0:
                    physical_depth = -physical_depth
                depth = physical_depth + extend
                # Keep the supporting orientation across zero physical depth.
                candidate = separating_normal
                if physical_length > 1e-7 * tolerance:
                    candidate = physical_delta / physical_depth
                # Certify the reported normal, not the separating one: shifting
                # B back along a ray off that normal tilts the witness
                # difference, which shallow depths amplify. Witnesses inside
                # both hulls support the normal only if they span its
                # support-plane depth, whatever GJK's exit reason.
                certificate = certificate_support(
                    geom_a, geom_b, candidate, orientation_b, position_b, extend, data_provider
                )
                support_gap = wp.dot(certificate.BtoA, candidate) - depth
                # Subtracting large support coordinates can leave a small
                # tangential error in GJK's witnesses. At shallow penetration,
                # normalizing that error tilts the normal enough to select a
                # distant hull corner. The ray direction remains usable if
                # its support plane certifies the depth and the witnesses
                # agree tangentially within float32 roundoff.
                ray_depth = wp.dot(physical_delta, direction)
                tangent_error = physical_delta - ray_depth * direction
                # The direction and physical shapes stay fixed along this ray.
                if not ray_plane_valid:
                    ray_certificate = certificate_support(
                        geom_a, geom_b, direction, orientation_b, position_b, 0.0, data_provider
                    )
                    ray_plane_depth = wp.dot(ray_certificate.BtoA, direction)
                    ray_plane_valid = True
                ray_gap = ray_plane_depth - ray_depth
                roundoff = 2.0e-7 * tolerance
                if wp.length(tangent_error) <= roundoff and wp.abs(ray_gap) <= COLLIDE_EPSILON + roundoff:
                    candidate = direction
                    physical_depth = ray_depth
                    physical_length = wp.abs(ray_depth)
                    depth = ray_depth + extend
                    support_gap = ray_gap
                    center = 0.5 * (pa + pb)
                    pa = center + 0.5 * ray_depth * direction
                    pb = center - 0.5 * ray_depth * direction
                # For physical witnesses inside the hulls, this sum of
                # support deficits bounds each witness's surface error. The
                # budget is the portal's contact tolerance scaled by
                # coordinate magnitude, like the other raycast tolerances.
                # Depths are support-plane depths within that budget; a
                # certified pair as deep as the fallback ray must win.
                if (
                    wp.isfinite(depth)
                    and depth >= 0.0
                    and physical_length <= wp.abs(penetration - extend) + accuracy
                    and wp.abs(wp.length_sq(separating_normal) - 1.0) <= 1e-4
                    and wp.abs(support_gap) <= accuracy
                ):
                    normal = candidate
                    correction = normal * (0.5 * extend)
                    point_a = pa + correction
                    point_b = pb - correction
                    penetration = depth
                    resolved = True
                    accepted = True
                if gap > 2e-6 * tolerance:
                    gradient = separating_normal
                if accepted:
                    # Accept this direction's certified contact and let the
                    # outer search decide whether to explore another direction.
                    break
                if gap < 5e-7 * tolerance:
                    break
                slope = wp.dot(separating_normal, direction)
                if slope <= 1e-8:
                    break
                # Keep a small positive separation; crossing into overlap
                # would lose the boundary witnesses of the distance query.
                translation -= wp.max(gap - 2e-7 * tolerance, 0.0) / slope
            if wp.dot(direction, gradient) > 1.0 - 1e-7:
                break
            if resolved and depth_before - penetration < accuracy:
                # Stop when this direction does not reduce the certified depth
                # by at least the acceptance budget.
                break
            if continuing and resolved:
                break
            direction = gradient
            if _optimization + 1 == steps and not resolved:
                next_direction = direction
        if not resolved and not continuing:
            # An overlap test cannot turn unrelated support vertices into
            # contact witnesses. Accept a physical portal only when it also
            # supplies a valid pair; never emit the fallback support corners.
            physical_hit, pa, pb, physical_normal, physical_depth, physical_seed, physical_valid = solve_mpr_portal(
                geom_a,
                geom_b,
                orientation_b,
                position_b,
                0.0,
                data_provider,
                wp.vec3(0.0),
                retry_depth=penetration - extend,
            )
            for _physical_retry in range(8):
                within_bound = physical_depth <= penetration - extend + COLLIDE_EPSILON * tolerance
                if not physical_hit or (physical_valid and within_bound) or wp.length_sq(physical_seed) == 0.0:
                    break
                if physical_valid:
                    physical_seed = -normal * wp.length(physical_seed)
                physical_hit, pa, pb, physical_normal, physical_depth, physical_seed, physical_valid = solve_mpr_portal(
                    geom_a,
                    geom_b,
                    orientation_b,
                    position_b,
                    0.0,
                    data_provider,
                    physical_seed,
                    retry_depth=penetration - extend,
                )
            if physical_hit and physical_valid and physical_depth <= penetration - extend + COLLIDE_EPSILON * tolerance:
                normal = physical_normal
                point_a = pa + normal * (0.5 * extend)
                point_b = pb - normal * (0.5 * extend)
                penetration = physical_depth + extend
                resolved = True
        return point_a, point_b, normal, penetration, resolved, next_direction

    @wp.func
    def solve_mpr_refine(
        geom_a: Any,
        geom_b: Any,
        orientation_b: wp.quat,
        position_b: wp.vec3,
        extend: float,
        data_provider: Any,
        seed: wp.vec3,
        point_a: wp.vec3,
        point_b: wp.vec3,
        normal: wp.vec3,
        penetration: float,
        valid: bool,
        certificate_ready: bool,
        certificate_normal: wp.vec3,
        certificate_depth: float,
        MAX_ITER: int = 30,
        COLLIDE_EPSILON: float = 1e-5,
    ) -> tuple[wp.vec3, wp.vec3, wp.vec3, float, bool]:
        """Certify or retry a portal overlap and report whether a physical contact is resolved.

        The arguments from ``seed`` to ``valid`` are the portal's result. Split
        and fused kernels pass identical values, so both make the same
        decisions. A ready certificate is a verified minimum-depth normal and
        depth that replaces the separating-axis query of certificate pairs.
        """
        # The first portal's support plane bounds the depth; a deeper retry
        # landed on a worse face (seeds near the boundary are ill-conditioned).
        bound = penetration + COLLIDE_EPSILON
        last_normal = normal
        retry = wp.length_sq(seed) > 0.0
        minimum_depth = float(-1.0)
        minimum_verified = False
        bound_normal = normal
        bound_depth = float(1.0e30)
        if certificate.applies(geom_a, geom_b):
            minimum_normal = certificate_normal
            minimum_depth = certificate_depth
            minimum_verified = certificate_ready
            if not certificate_ready:
                minimum_normal, minimum_depth, minimum_verified = certificate(
                    geom_a, geom_b, orientation_b, position_b, data_provider, normal
                )
            if minimum_verified and minimum_depth > COLLIDE_EPSILON:
                if not valid or wp.abs(penetration - extend - minimum_depth) > COLLIDE_EPSILON:
                    # SAT certifies an interior ball and its nearest plane.
                    seed = -0.5 * minimum_depth * minimum_normal
                    last_normal = minimum_normal
                    bound = wp.max(bound, minimum_depth + extend + COLLIDE_EPSILON)
                    valid = False
                    retry = True
        else:
            if wp.min(geom_a.bounds_half) > 0.0 and wp.min(geom_b.bounds_half) > 0.0:
                offset = position_b + wp.quat_rotate(orientation_b, geom_b.center) - geom_a.center
                bound_normal, bound_depth = _enclosing_box_depth(
                    geom_a.bounds_half, geom_b.bounds_half, orientation_b, offset
                )
                # Separating enclosing boxes separates the shapes. A deeper portal
                # landed on a distant face; refine along the shallower bound instead.
                if penetration > bound_depth + extend + COLLIDE_EPSILON:
                    normal = bound_normal
                    valid = False
                    retry = False
        retry_with_box = bool(False)
        for _attempt in range(3):
            if valid or not retry:
                break
            hit, point_a, point_b, normal, penetration, seed, valid = solve_mpr_portal(
                geom_a, geom_b, orientation_b, position_b, extend, data_provider, seed, MAX_ITER, COLLIDE_EPSILON
            )
            retry = wp.length_sq(seed) > 0.0
            wrong_depth = (
                minimum_verified
                and minimum_depth > COLLIDE_EPSILON
                and wp.abs(penetration - extend - minimum_depth) > COLLIDE_EPSILON
            )
            # Retries only run below the enclosing-box bound, so a deeper retry
            # keeps the last portal normal; the box's shallowest axis may be a cap.
            if not hit or penetration > bound or wrong_depth:
                retry_with_box = penetration > bound_depth + extend + COLLIDE_EPSILON
                normal = last_normal
                valid = False
                break
            last_normal = normal
        if not valid:
            # Try the box axis only if the portal ray fails to certify witnesses.
            ray_count = 2 if retry_with_box else 1
            # Try both ordinary rays, including their physical portals, before
            # resuming either. An extra ray must never displace a valid contact.
            first_normal = normal
            first_resume = wp.vec3(0.0)
            box_resume = wp.vec3(0.0)
            steps = int(_RAY_STEPS)
            for ray in range(2 * ray_count):
                if ray == ray_count:
                    steps = int(0)
                    if wp.static(has_extra_steps):
                        steps = extra_ray_steps(geom_a, geom_b)
                    if steps <= 0:
                        break
                first = ray == 0 or ray == ray_count
                direction = first_normal if first else bound_normal
                resume = first_resume if first else box_resume
                if ray >= ray_count and wp.length_sq(resume) == 0.0:
                    continue
                point_a, point_b, normal, penetration, valid, next_direction = solve_mpr_raycast(
                    geom_a,
                    geom_b,
                    orientation_b,
                    position_b,
                    extend,
                    data_provider,
                    direction,
                    COLLIDE_EPSILON,
                    resume,
                    steps,
                )
                if valid:
                    break
                if first:
                    first_resume = next_direction
                else:
                    box_resume = next_direction
        return point_a, point_b, normal, penetration, valid

    @wp.func
    def solve_mpr_needs_refine(
        geom_a: Any,
        geom_b: Any,
        orientation_b: wp.quat,
        position_b: wp.vec3,
        extend: float,
        penetration: float,
        valid: bool,
        COLLIDE_EPSILON: float = 1e-5,
    ) -> bool:
        """Return whether a portal overlap needs :func:`solve_mpr_refine`.

        Closed-form checks accept the portal exactly when the refinement would
        keep it unchanged, so only pairs that refinement may alter, or whose
        certificate needs support queries, pay for it.
        """
        if not valid:
            return True
        if certificate.applies(geom_a, geom_b):
            # The certificate itself is the cheapest exact test for these
            # pairs; inlining a closed form here would only lengthen the
            # portal pass's latency chain for every pair.
            return True
        if wp.min(geom_a.bounds_half) > 0.0 and wp.min(geom_b.bounds_half) > 0.0:
            offset = position_b + wp.quat_rotate(orientation_b, geom_b.center) - geom_a.center
            _n, bound_depth = _enclosing_box_depth(geom_a.bounds_half, geom_b.bounds_half, orientation_b, offset)
            return penetration > bound_depth + extend + COLLIDE_EPSILON
        return False

    @wp.func
    def solve_mpr_separated(
        geom_a: Any,
        geom_b: Any,
        orientation_b: wp.quat,
        position_b: wp.vec3,
        extend: float,
        data_provider: Any,
        MAX_ITER: int = 30,
        COLLIDE_EPSILON: float = 1e-5,
    ) -> tuple[bool, wp.vec3, wp.vec3, wp.vec3, float]:
        """Resolve a pair whose portal depth is within the margin with a distance query.

        The portal depth is a support value and so bounds the true depth from
        above: such shapes are physically separated, and the distance query
        gives their exact gap, witnesses and normal without any retries. The
        gap is accepted when the support plane of the reported normal confirms
        it, which an unconverged query cannot do.
        """
        # The gaps to resolve are below GJK's default tolerance; query at the
        # raycast's precision, relative to the coordinate scale like its tolerances.
        scale = wp.max(1.0, wp.length(position_b))
        separated, point_a, point_b, normal, gap = solve_gjk(
            geom_a, geom_b, orientation_b, position_b, 0.0, data_provider, MAX_ITER, 1.0e-7 * scale
        )
        if not separated or wp.abs(wp.length_sq(normal) - 1.0) > 1e-4:
            return False, point_a, point_b, normal, gap
        certificate = certificate_support(geom_a, geom_b, normal, orientation_b, position_b, 0.0, data_provider)
        tolerance = COLLIDE_EPSILON * wp.max(1.0, wp.max(wp.length(point_a), wp.length(point_b)))
        if wp.abs(wp.dot(certificate.BtoA, normal) + gap) > tolerance:
            return False, point_a, point_b, normal, gap
        correction = normal * (0.5 * extend)
        return True, point_a + correction, point_b - correction, normal, extend - gap

    @wp.func
    def solve_mpr_core(
        geom_a: Any,
        geom_b: Any,
        orientation_b: wp.quat,
        position_b: wp.vec3,
        extend: float,
        data_provider: Any,
        MAX_ITER: int = 30,
        COLLIDE_EPSILON: float = 1e-5,
    ) -> tuple[bool, wp.vec3, wp.vec3, wp.vec3, float]:
        """Refine unresolved portals with bounded four-vertex GJK raycasts."""
        collision, point_a, point_b, normal, penetration, seed, valid = solve_mpr_portal(
            geom_a, geom_b, orientation_b, position_b, extend, data_provider, wp.vec3(0.0), MAX_ITER, COLLIDE_EPSILON
        )
        if collision and solve_mpr_needs_refine(
            geom_a, geom_b, orientation_b, position_b, extend, penetration, valid, COLLIDE_EPSILON
        ):
            if not valid and penetration <= extend:
                resolved, separated_a, separated_b, separated_normal, separated_depth = solve_mpr_separated(
                    geom_a, geom_b, orientation_b, position_b, extend, data_provider, MAX_ITER, COLLIDE_EPSILON
                )
                if resolved:
                    return True, separated_a, separated_b, separated_normal, separated_depth
            # A rejected distance query must not replace the portal's valid
            # witnesses or its penetration bound for refinement.
            point_a, point_b, normal, penetration, collision = solve_mpr_refine(
                geom_a,
                geom_b,
                orientation_b,
                position_b,
                extend,
                data_provider,
                seed,
                point_a,
                point_b,
                normal,
                penetration,
                valid,
                False,
                wp.vec3(0.0),
                0.0,
                MAX_ITER,
                COLLIDE_EPSILON,
            )
        return collision, point_a, point_b, normal, penetration

    @wp.func
    def solve_mpr(
        geom_a: Any,
        geom_b: Any,
        orientation_a: wp.quat,
        orientation_b: wp.quat,
        position_a: wp.vec3,
        position_b: wp.vec3,
        combined_margin: float,
        data_provider: Any,
        MAX_ITER: int = 30,
        COLLIDE_EPSILON: float = 1e-5,
    ) -> tuple[bool, float, wp.vec3, wp.vec3]:
        """
        Solve MPR (Minkowski Portal Refinement) for collision detection.

        Args:
            geom_a: Shape A geometry data
            geom_b: Shape B geometry data
            orientation_a: Orientation of shape A
            orientation_b: Orientation of shape B
            position_a: Position of shape A
            position_b: Position of shape B
            combined_margin: Sum of margin extensions for both shapes [m]
            data_provider: Support mapping data provider
            MAX_ITER: Maximum number of iterations for MPR algorithm
            COLLIDE_EPSILON: Small number for numerical comparisons

        Returns:
            Tuple of:
                collision detected: True if shapes are colliding
                signed_distance: Signed distance (negative indicates overlap)
                contact point center: Midpoint between witness points in world space
                normal: Contact normal from A to B in world space
        """
        # Transform shape B to local space of shape A
        relative_orientation_b = wp.quat_inverse(orientation_a) * orientation_b
        relative_position_b = wp.quat_rotate_inv(orientation_a, position_b - position_a)

        # Call the core MPR algorithm
        result = solve_mpr_core(
            geom_a,
            geom_b,
            relative_orientation_b,
            relative_position_b,
            combined_margin,
            data_provider,
            MAX_ITER,
            COLLIDE_EPSILON,
        )

        collision, point_a, point_b, normal, penetration = result

        point = 0.5 * (point_a + point_b)

        # Transform results back to world space
        point = wp.quat_rotate(orientation_a, point) + position_a
        normal = wp.quat_rotate(orientation_a, normal)

        # Convert to Newton signed distance convention (negative = overlap, positive = separation)
        signed_distance = -penetration

        return collision, signed_distance, point, normal

    solve_mpr.core = solve_mpr_core
    # Split collision kernels refine unresolved portals in a separate pass so
    # the common MPR pass does not carry the raycast's register/local storage.
    solve_mpr.portal_core = solve_mpr_portal
    solve_mpr.refine_core = solve_mpr_refine
    solve_mpr.separated_core = solve_mpr_separated
    solve_mpr.needs_refine = solve_mpr_needs_refine
    solve_mpr.cooperative_certificate = certificate.cooperative
    return solve_mpr
