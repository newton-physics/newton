# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

# This code is based on the GJK/simplex solver implementation from Jitter Physics 2
# Original: https://github.com/notgiven688/jitterphysics2
# Copyright (c) Thorben Linneweber (MIT License)
# The code has been translated from C# to Python and modified for use in Newton.

"""
Gilbert-Johnson-Keerthi (GJK) algorithm with simplex solver for collision detection.

This module implements the GJK distance algorithm, which computes the minimum distance
between two convex shapes. GJK operates on the Minkowski difference of the shapes and
iteratively builds a simplex (1-4 vertices) that either contains the origin (indicating
collision) or gets progressively closer to it (for distance computation).

The algorithm works by:
1. Building a simplex in Minkowski space using support mapping
2. Finding the point on the simplex closest to the origin
3. Computing a new search direction toward the origin
4. Iterating until convergence or collision detection

Key features:
- Distance computation between separated shapes
- Collision detection when shapes overlap (returns signed_distance = 0)
- Barycentric coordinates (stored as vec4) for witness points
- Numerically stable simplex reduction using Johnson's distance subalgorithm

The implementation uses support mapping to query shape geometry, making it applicable
to any convex shape that provides a support function.
"""

from typing import Any

import warp as wp

from .mpr import Vert, create_support_map_function

EPSILON = 1e-8
FLOAT32_EPS = 1.1920929e-7

# Relative float32 rounding margin of the separation cutoff (64 machine epsilons).
# Scales with the coordinate magnitudes [m] involved in a query.
GJK_CUTOFF_TOLERANCE = 64.0 * FLOAT32_EPS

# Duality gap [m] relative to the coordinate scale at which GJK counts as converged.
GJK_REFINE_TOLERANCE = 4.0 * FLOAT32_EPS

Mat83f = wp.types.matrix(shape=(8, 3), dtype=wp.float32)


def _pack_simplex_slots() -> tuple[int, ...]:
    """Pack occupied slots followed by the highest free slot for each reachable mask."""
    words = [0] * 6
    for mask in range(15):
        occupied = [slot for slot in range(4) if mask & (1 << slot)]
        free = max(slot for slot in range(4) if not mask & (1 << slot))
        order = [*occupied, free]
        values = order + [0] * (4 - len(order)) + [free, len(occupied)]
        for index, value in enumerate(values):
            words[index] |= value << (2 * mask)
    return tuple(words)


_SIMPLEX_SLOT_WORDS = _pack_simplex_slots()


@wp.func
def coordinate_scale(x: wp.vec3) -> float:
    """Return the sum of absolute coordinates, an upper bound on the length [m]."""
    return wp.abs(x[0]) + wp.abs(x[1]) + wp.abs(x[2])


def create_solve_closest_distance(support_func: Any, _support_funcs: Any = None):
    """
    Factory function to create GJK distance solver with specific support and center functions.

    Storage Convention for Simplex Vertices (Mat83f):
    ------------------------------------------------
    The simplex stores up to 4 vertices in a flat array where each vertex uses 2 consecutive vec3 slots:
    - v[2*i]     stores B (point on shape B)
    - v[2*i + 1] stores BtoA (vector from B to A, i.e., the Minkowski difference A - B)

    This storage scheme allows:
    - Direct access to the Minkowski difference (BtoA) which is used in most GJK operations
    - Efficient reconstruction of point A when needed: A = B + BtoA
    - Reduced function call overhead compared to wrapping field access in functions

    Args:
        support_func: Support mapping function for shapes.
        _support_funcs: Pre-built support functions tuple from
            :func:`create_support_map_function`. When provided, these are reused
            instead of creating new ones, allowing multiple solvers to share
            compiled support code.

    Returns:
        ``solve_closest_distance`` wrapper function.  The core function is
        available as ``solve_closest_distance.core`` for callers that want to
        handle the relative-frame transform themselves.
    """

    if _support_funcs is not None:
        _support_map_b, minkowski_support, geometric_center = _support_funcs
    else:
        _support_map_b, minkowski_support, geometric_center = create_support_map_function(support_func)

    @wp.func
    def simplex_get_vertex(v: Mat83f, i: int) -> Vert:
        """
        Get vertex by index from the simplex.

        Storage convention:
        - v[2*i]     stores B (point on shape B)
        - v[2*i + 1] stores BtoA (vector from B to A)
        """
        result = Vert()
        result.B = v[2 * i]
        result.BtoA = v[2 * i + 1]
        return result

    @wp.func
    def closest_segment(
        v: Mat83f,
        i0: int,
        i1: int,
    ) -> tuple[wp.vec3, wp.vec4, wp.uint32]:
        """Find closest point on line segment."""

        # Get Minkowski difference vectors (BtoA) directly
        a = v[2 * i0 + 1]
        b = v[2 * i1 + 1]

        edge = b - a
        vsq = wp.length_sq(edge)

        degenerate = vsq < EPSILON * EPSILON

        # Guard division by zero in degenerate cases
        denom = vsq
        if degenerate:
            denom = EPSILON * EPSILON
        t = -wp.dot(a, edge) / denom
        lambda0 = 1.0 - t
        lambda1 = t

        mask = (wp.uint32(1) << wp.uint32(i0)) | (wp.uint32(1) << wp.uint32(i1))

        bc = wp.vec4(0.0, 0.0, 0.0, 0.0)

        if lambda0 < 0.0 or degenerate:
            mask = wp.uint32(1) << wp.uint32(i1)
            lambda0 = 0.0
            lambda1 = 1.0
        elif lambda1 < 0.0:
            mask = wp.uint32(1) << wp.uint32(i0)
            lambda0 = 1.0
            lambda1 = 0.0

        bc[i0] = lambda0
        bc[i1] = lambda1

        closest = lambda0 * a + lambda1 * b
        if lambda0 > 0.0 and lambda1 > 0.0:
            # The weighted endpoint sum keeps roundoff at the endpoints' scale. When the
            # closest point is far shorter than the endpoints (a nearly touching edge, or a
            # small gap beside a long edge), that roundoff tilts its direction. Projecting
            # onto the edge line removes the part along the edge, which comes from t. About
            # eps * |a| remains across the edge (cross(a, edge) cancels too), so a long edge
            # that is not axis-aligned in this frame can still tilt a millimeter gap by
            # degrees. Project only below 1% of the endpoint length, where the along-edge
            # tilt exceeds ~1e-5 rad. Above it, keep the sum so well-conditioned queries
            # round as before; projecting them too shifted exact-boundary distances on CUDA.
            scale_sq = wp.max(wp.length_sq(a), wp.length_sq(b))
            if wp.length_sq(closest) <= wp.max(EPSILON * EPSILON, 1.0e-4 * scale_sq):
                closest = wp.cross(edge, wp.cross(a, edge)) * (1.0 / vsq)
        return closest, bc, mask

    @wp.func
    def closest_triangle(
        v: Mat83f,
        i0: int,
        i1: int,
        i2: int,
    ) -> tuple[wp.vec3, wp.vec4, wp.uint32]:
        """Find closest point on triangle."""

        # Get Minkowski difference vectors (BtoA) directly
        a = v[2 * i0 + 1]
        b = v[2 * i1 + 1]
        c = v[2 * i2 + 1]

        u = a - b
        w = a - c

        normal = wp.cross(u, w)

        t = wp.length_sq(normal)
        # Squared area has units of length^4; use a scale-relative squared-sine
        # test to retain small, well-shaped faces and reject zero-length edges.
        degenerate = t <= EPSILON * wp.length_sq(u) * wp.length_sq(w)
        # Guard division by zero in degenerate cases
        denom = t
        if degenerate:
            denom = EPSILON
        it = 1.0 / denom

        c1 = wp.cross(u, a)
        c2 = wp.cross(a, w)

        lambda2 = wp.dot(c1, normal) * it
        lambda1 = wp.dot(c2, normal) * it
        lambda0 = 1.0 - lambda2 - lambda1

        best_distance = 1e30  # Large value
        closest_pt = wp.vec3(0.0, 0.0, 0.0)
        bc = wp.vec4(0.0, 0.0, 0.0, 0.0)
        mask = wp.uint32(0)

        # Check if we need to fall back to edges
        if lambda0 < 0.0 or degenerate:
            closest, bc_tmp, m = closest_segment(v, i1, i2)
            dist = wp.length_sq(closest)
            if dist < best_distance:
                bc = bc_tmp
                mask = m
                best_distance = dist
                closest_pt = closest

        if lambda1 < 0.0 or degenerate:
            closest, bc_tmp, m = closest_segment(v, i0, i2)
            dist = wp.length_sq(closest)
            if dist < best_distance:
                bc = bc_tmp
                mask = m
                best_distance = dist
                closest_pt = closest

        if lambda2 < 0.0 or degenerate:
            closest, bc_tmp, m = closest_segment(v, i0, i1)
            dist = wp.length_sq(closest)
            if dist < best_distance:
                bc = bc_tmp
                mask = m
                closest_pt = closest

        if mask != wp.uint32(0):
            return closest_pt, bc, mask

        bc[i0] = lambda0
        bc[i1] = lambda1
        bc[i2] = lambda2

        mask = (wp.uint32(1) << wp.uint32(i0)) | (wp.uint32(1) << wp.uint32(i1)) | (wp.uint32(1) << wp.uint32(i2))
        # Project onto the face directly. Summing large weighted vertices can
        # introduce tangential cancellation error that dominates a small gap.
        return normal * (wp.dot(normal, a) * it), bc, mask

    @wp.func
    def determinant(a: wp.vec3, b: wp.vec3, c: wp.vec3, d: wp.vec3) -> float:
        """Compute determinant for tetrahedron volume."""
        return wp.dot(b - a, wp.cross(c - a, d - a))

    @wp.func
    def closest_tetrahedron(
        v: Mat83f,
    ) -> tuple[wp.vec3, wp.vec4, wp.uint32]:
        """Find closest point on tetrahedron."""

        # Get Minkowski difference vectors (BtoA) directly
        v0 = v[2 * 0 + 1]
        v1 = v[2 * 1 + 1]
        v2 = v[2 * 2 + 1]
        v3 = v[2 * 3 + 1]

        det_t = determinant(v0, v1, v2, v3)
        degenerate = wp.abs(det_t) < EPSILON
        # Guard division by zero in degenerate cases
        denom = det_t
        if degenerate:
            denom = EPSILON
        inverse_det_t = 1.0 / denom

        zero = wp.vec3(0.0, 0.0, 0.0)
        lambda0 = determinant(zero, v1, v2, v3) * inverse_det_t
        lambda1 = determinant(v0, zero, v2, v3) * inverse_det_t
        lambda2 = determinant(v0, v1, zero, v3) * inverse_det_t
        lambda3 = 1.0 - lambda0 - lambda1 - lambda2

        best_distance = 1e30  # Large value
        closest_pt = wp.vec3(0.0, 0.0, 0.0)
        bc = wp.vec4(0.0, 0.0, 0.0, 0.0)
        mask = wp.uint32(0)

        # Check faces
        if lambda0 < 0.0 or degenerate:
            closest, bc_tmp, m = closest_triangle(v, 1, 2, 3)
            dist = wp.length_sq(closest)
            if dist < best_distance:
                bc = bc_tmp
                mask = m
                best_distance = dist
                closest_pt = closest

        if lambda1 < 0.0 or degenerate:
            closest, bc_tmp, m = closest_triangle(v, 0, 2, 3)
            dist = wp.length_sq(closest)
            if dist < best_distance:
                bc = bc_tmp
                mask = m
                best_distance = dist
                closest_pt = closest

        if lambda2 < 0.0 or degenerate:
            closest, bc_tmp, m = closest_triangle(v, 0, 1, 3)
            dist = wp.length_sq(closest)
            if dist < best_distance:
                bc = bc_tmp
                mask = m
                best_distance = dist
                closest_pt = closest

        if lambda3 < 0.0 or degenerate:
            closest, bc_tmp, m = closest_triangle(v, 0, 1, 2)
            dist = wp.length_sq(closest)
            if dist < best_distance:
                bc = bc_tmp
                mask = m
                closest_pt = closest

        if mask != wp.uint32(0):
            return closest_pt, bc, mask

        bc[0] = lambda0
        bc[1] = lambda1
        bc[2] = lambda2
        bc[3] = lambda3

        mask = wp.uint32(15)  # 0b1111
        return zero, bc, mask

    @wp.func
    def simplex_get_closest(v: Mat83f, barycentric: wp.vec4, usage_mask: wp.uint32) -> tuple[wp.vec3, wp.vec3]:
        """Get closest points on both shapes."""
        point_a = wp.vec3(0.0, 0.0, 0.0)
        point_b = wp.vec3(0.0, 0.0, 0.0)

        for i in range(4):
            if (usage_mask & (wp.uint32(1) << wp.uint32(i))) == wp.uint32(0):
                continue

            vertex = simplex_get_vertex(v, i)
            bc_val = barycentric[i]
            # Reconstruct point A from B and BtoA
            point_a = point_a + bc_val * (vertex.B + vertex.BtoA)
            point_b = point_b + bc_val * vertex.B

        return point_a, point_b

    @wp.func
    def solve_closest_distance_core(
        geom_a: Any,
        geom_b: Any,
        orientation_b: wp.quat,
        position_b: wp.vec3,
        extend: float,
        data_provider: Any,
        MAX_ITER: int = 30,
        COLLIDE_EPSILON: float = 1e-4,
        max_dist: float = 0.0,
    ) -> tuple[bool, wp.vec3, wp.vec3, wp.vec3, float]:
        """
        Core GJK distance algorithm implementation.

        This function computes the minimum distance between two convex shapes using the
        GJK algorithm. It builds a simplex iteratively using support mapping and finds
        the point on the simplex closest to the origin in Minkowski space.

        Assumes that shape A is located at the origin (position zero) and not rotated.
        Shape B is transformed relative to shape A using the provided orientation and position.

        Args:
            geom_a: Shape A geometry data (in local frame at origin)
            geom_b: Shape B geometry data
            orientation_b: Orientation of shape B relative to shape A
            position_b: Position of shape B relative to shape A
            extend: Contact offset extension (sum of contact offsets)
            data_provider: Support mapping data provider
            MAX_ITER: Maximum number of GJK iterations (default: 30)
            COLLIDE_EPSILON: Near-contact distance [m] below which the solver checks for
                overlap; a support plane can still certify separation (default: 1e-4).
                Iteration normally continues until the duality gap reaches float32
                rounding, so callers can compare the distance against a threshold.
            max_dist: Separation cutoff [m]. When positive, iteration stops once a
                support-plane lower bound exceeds ``max_dist`` plus a float32 rounding
                margin (``GJK_CUTOFF_TOLERANCE`` times the support-point coordinate scale).
                The bound is exact in real arithmetic; the margin is an empirical allowance
                chosen so the exact query (``max_dist=0.0``) also returns a distance above
                ``max_dist`` in tested cases, not a proven float32 error bound. The
                returned distance is then an upper bound on the true distance that
                still exceeds ``max_dist``, and the witness points are the
                current simplex estimate rather than the closest points. Queries the
                cutoff does not stop follow the exact query's iteration path.
                Independently compiled call sites can differ in floating-point rounding.
                ``0.0`` (default) disables the cutoff.

        Returns:
            Tuple of:
                separated: True if shapes are separated, False if overlapping
                point_a: Witness point on shape A (in A's local frame)
                point_b: Witness point on shape B (in A's local frame)
                normal: Contact normal from A to B (in A's local frame)
                distance: Minimum distance between shapes (0 if overlapping)
        """
        # Initialize variables
        point_a = wp.vec3(0.0, 0.0, 0.0)
        point_b = wp.vec3(0.0, 0.0, 0.0)

        # Initialize simplex state
        simplex_v = Mat83f()
        simplex_barycentric = wp.vec4(0.0, 0.0, 0.0, 0.0)
        simplex_usage_mask = wp.uint32(0)

        iter_count = int(MAX_ITER)

        fallback_dist_sq = float(wp.inf)
        # Negative while recording the closest stalled iteration, positive while replaying to it.
        fallback_iter = int(0)

        # Get geometric center
        center = geometric_center(geom_a, geom_b, orientation_b, position_b, data_provider)

        # Use BtoA directly (Minkowski difference)
        v = center.BtoA
        dist_sq = wp.length_sq(v)

        last_search_dir = wp.vec3(1.0, 0.0, 0.0)
        # Largest support-point coordinate scale seen, for rounding-relative tolerances.
        support_scale = float(0.0)

        while iter_count > 0:
            if iter_count == fallback_iter:
                break
            duplicate_epsilon = wp.max(EPSILON, GJK_REFINE_TOLERANCE * support_scale)

            if dist_sq < COLLIDE_EPSILON * COLLIDE_EPSILON:
                # A small simplex distance is not proof of overlap. Preserve
                # the witness gap and normal when a support plane certifies
                # separation, even below COLLIDE_EPSILON.
                if simplex_usage_mask != wp.uint32(0):
                    near_direction = last_search_dir
                    if dist_sq > 0.0:
                        near_direction = -v
                    if wp.length_sq(near_direction) > 0.0:
                        near_normal = wp.normalize(near_direction)
                        support = minkowski_support(
                            geom_a, geom_b, near_normal, orientation_b, position_b, extend, data_provider
                        )
                        support_plane = wp.dot(near_normal, support.BtoA)
                        if support_plane <= 0.0 and dist_sq <= EPSILON * EPSILON:
                            point_a, point_b = simplex_get_closest(simplex_v, simplex_barycentric, simplex_usage_mask)
                            if support_plane < 0.0:
                                # At the origin tolerance, preserve the certified plane gap.
                                return True, point_a, point_b, near_normal, -support_plane
                            return False, point_a, point_b, near_normal, 0.0
                if simplex_usage_mask != wp.uint32(0) and dist_sq <= EPSILON * EPSILON:
                    # Origin reached without a separating/supporting plane.
                    point_a, point_b = simplex_get_closest(simplex_v, simplex_barycentric, simplex_usage_mask)
                    return False, point_a, point_b, wp.vec3(0.0), 0.0
                # Separation alone does not certify distance convergence.
                # Refine rather than accepting the current witnesses.
                duplicate_epsilon = EPSILON

            search_dir = -v
            # Seeds the near-contact check when the simplex reaches the origin.
            last_search_dir = search_dir

            # Get support point in search direction
            w = minkowski_support(geom_a, geom_b, search_dir, orientation_b, position_b, extend, data_provider)

            # Check for convergence using Frank-Wolfe duality gap
            # Use BtoA directly (Minkowski difference)
            w_v = w.BtoA
            # The support plane orthogonal to v lower-bounds the distance by
            # dot(v, w_v) / |v|. The exact query's float32 distance can fall a few
            # rounding errors below that bound, so exit only once the bound clears
            # max_dist by a margin relative to the coordinates involved. The exit below
            # then returns |v| >= bound > max_dist; the margin is empirical, chosen so the
            # exact query also returns a distance above max_dist in tested cases.
            support_scale = wp.max(support_scale, coordinate_scale(w.B) + coordinate_scale(w_v))
            if max_dist > 0.0:
                cutoff = max_dist + GJK_CUTOFF_TOLERANCE * (support_scale + max_dist)
                if simplex_usage_mask != wp.uint32(0) and wp.dot(v, w_v) > cutoff * wp.sqrt(dist_sq):
                    break
            # delta_dist / |v| bounds how far |v| exceeds the true distance. Converge it to rounding:
            # a looser relative gap lets |v| land above a threshold the true distance is within.
            delta_dist = wp.dot(v, v - w_v)
            # An empty simplex cannot supply surface witnesses, even when the center offset passes this test.
            if simplex_usage_mask != wp.uint32(0) and (
                delta_dist <= 0.0 or delta_dist < GJK_REFINE_TOLERANCE * support_scale * wp.sqrt(dist_sq)
            ):
                break

            # Check for duplicate vertex (numerical stalling)
            is_duplicate = bool(False)
            for i in range(4):
                if (simplex_usage_mask & (wp.uint32(1) << wp.uint32(i))) != wp.uint32(0):
                    # Compare BtoA vectors directly
                    if wp.length_sq(simplex_v[2 * i + 1] - w_v) < duplicate_epsilon * duplicate_epsilon:
                        is_duplicate = bool(True)
                        break
            if is_duplicate:
                break

            previous_mask = simplex_usage_mask
            # Unsigned packed words avoid a slot scan on every GJK iteration.
            shift = wp.uint32(2) * simplex_usage_mask
            index0 = int((wp.static(wp.uint32(_SIMPLEX_SLOT_WORDS[0])) >> shift) & wp.uint32(3))
            index1 = int((wp.static(wp.uint32(_SIMPLEX_SLOT_WORDS[1])) >> shift) & wp.uint32(3))
            index2 = int((wp.static(wp.uint32(_SIMPLEX_SLOT_WORDS[2])) >> shift) & wp.uint32(3))
            index3 = int((wp.static(wp.uint32(_SIMPLEX_SLOT_WORDS[3])) >> shift) & wp.uint32(3))
            free_slot = int((wp.static(wp.uint32(_SIMPLEX_SLOT_WORDS[4])) >> shift) & wp.uint32(3))
            used_count = int((wp.static(wp.uint32(_SIMPLEX_SLOT_WORDS[5])) >> shift) & wp.uint32(3))
            indices = wp.vec4i(index0, index1, index2, index3)
            use_count = used_count + 1

            # Set vertex in simplex using new storage convention: B, then BtoA
            simplex_v[2 * free_slot] = w.B
            simplex_v[2 * free_slot + 1] = w.BtoA

            closest = wp.vec3(0.0, 0.0, 0.0)
            success = True

            if use_count == 1:
                i0 = indices[0]
                # Get BtoA directly (Minkowski difference)
                closest = simplex_v[2 * i0 + 1]
                simplex_usage_mask = wp.uint32(1) << wp.uint32(i0)
                simplex_barycentric[i0] = 1.0
            elif use_count == 2:
                i0 = indices[0]
                i1 = indices[1]
                closest, bc, mask = closest_segment(simplex_v, i0, i1)
                simplex_barycentric = bc
                simplex_usage_mask = mask
            elif use_count == 3:
                i0 = indices[0]
                i1 = indices[1]
                i2 = indices[2]
                closest, bc, mask = closest_triangle(simplex_v, i0, i1, i2)
                simplex_barycentric = bc
                simplex_usage_mask = mask
            elif use_count == 4:
                closest, bc, mask = closest_tetrahedron(simplex_v)
                simplex_barycentric = bc
                simplex_usage_mask = mask
                # If mask == 15 (0b1111), origin is inside tetrahedron (overlap)
                # Return False to indicate overlap detection
                inside_tetrahedron = mask == wp.uint32(15)
                success = not inside_tetrahedron
            else:
                success = False

            new_v = closest

            if not success:
                # Shapes are overlapping
                point_a, point_b = simplex_get_closest(simplex_v, simplex_barycentric, simplex_usage_mask)
                return False, point_a, point_b, wp.vec3(0.0), 0.0

            if simplex_usage_mask == previous_mask and new_v[0] == v[0] and new_v[1] == v[1] and new_v[2] == v[2]:
                # The support point was dropped again without moving the closest
                # point. Skip the identical iterations and replay only if an
                # earlier stalled simplex was closer.
                if dist_sq <= fallback_dist_sq:
                    break
                iter_count = 1
            if previous_mask != wp.uint32(0) and wp.length_sq(new_v) >= dist_sq:
                # |v| decreases strictly in exact arithmetic; rounding can cycle until
                # MAX_ITER and end on a farther simplex with a tilted normal. Record the
                # closest stalled simplex whose support plane separates, so that returning
                # it never reports overlap.
                if dist_sq < fallback_dist_sq and wp.dot(v, w_v) > 0.0:
                    fallback_iter = -iter_count
                    fallback_dist_sq = dist_sq

            v = new_v
            dist_sq = wp.length_sq(v)
            # Decremented last so that a converged exit leaves iter_count > 0.
            iter_count -= 1

            # An exhausted query replays the iterations up to the recorded simplex; a copy of
            # it would spill registers. A converged query keeps its simplex, since a recorded
            # one can be closer by rounding alone.
            if iter_count == 0 and fallback_dist_sq < dist_sq:
                fallback_iter = -fallback_iter
                iter_count = MAX_ITER
                simplex_v = Mat83f()
                simplex_barycentric = wp.vec4(0.0)
                simplex_usage_mask = wp.uint32(0)
                v = center.BtoA
                dist_sq = wp.length_sq(v)
                last_search_dir = wp.vec3(1.0, 0.0, 0.0)
                support_scale = float(0.0)

        # Compute closest points first
        point_a, point_b = simplex_get_closest(simplex_v, simplex_barycentric, simplex_usage_mask)

        if dist_sq < COLLIDE_EPSILON * COLLIDE_EPSILON:
            near_normal = wp.normalize(-v)
            support = minkowski_support(geom_a, geom_b, near_normal, orientation_b, position_b, extend, data_provider)
            if wp.dot(near_normal, support.BtoA) >= 0.0:
                return False, point_a, point_b, wp.vec3(0.0), 0.0

        # Take the normal from the closest point. closest_triangle and closest_segment
        # project it onto the simplex face or edge where a vertex sum would cancel.
        # Rebuilding it from the witnesses sums large support coordinates, and that
        # tangential roundoff tilts the normal of a small gap toward a distant hull
        # corner (e.g. a millimeter gap above a 1000 m ground box).
        normal = wp.normalize(-v)
        return True, point_a, point_b, normal, wp.dot(point_b - point_a, normal)

    @wp.func
    def solve_closest_distance(
        geom_a: Any,
        geom_b: Any,
        orientation_a: wp.quat,
        orientation_b: wp.quat,
        position_a: wp.vec3,
        position_b: wp.vec3,
        combined_margin: float,
        data_provider: Any,
        MAX_ITER: int = 30,
        COLLIDE_EPSILON: float = 1e-4,
    ) -> tuple[bool, float, wp.vec3, wp.vec3]:
        """
        Solve GJK distance computation between two shapes.

        Args:
            geom_a: Shape A geometry data
            geom_b: Shape B geometry data
            orientation_a: Orientation of shape A
            orientation_b: Orientation of shape B
            position_a: Position of shape A
            position_b: Position of shape B
            combined_margin: Sum of margin extensions for both shapes [m]
            data_provider: Support mapping data provider
            MAX_ITER: Maximum number of iterations for GJK algorithm
            COLLIDE_EPSILON: Near-contact distance [m] below which the solver checks for overlap
        Returns:
            Tuple of (collision, distance, contact point center, normal)
        """
        # Transform into reference frame of body A
        relative_orientation_b = wp.quat_inverse(orientation_a) * orientation_b
        relative_position_b = wp.quat_rotate_inv(orientation_a, position_b - position_a)

        # Perform distance test
        result = solve_closest_distance_core(
            geom_a,
            geom_b,
            relative_orientation_b,
            relative_position_b,
            combined_margin,
            data_provider,
            MAX_ITER,
            COLLIDE_EPSILON,
        )

        separated, point_a, point_b, normal, distance = result

        point = 0.5 * (point_a + point_b)

        # Transform results back to world space
        point = wp.quat_rotate(orientation_a, point) + position_a
        normal = wp.quat_rotate(orientation_a, normal)

        # Align semantics with MPR: return collision flag
        collision = not separated

        return collision, distance, point, normal

    solve_closest_distance.core = solve_closest_distance_core
    return solve_closest_distance
