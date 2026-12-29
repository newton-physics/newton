# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""
High-level collision detection functions for convex shapes.

Fused MPR + GJK approach with shared support functions and frame transform:
1. MPR with small inflate — exact normals for overlapping and near-touching shapes.
   Exits early for separated shapes (just a few support queries).
2. Only if MPR finds no overlap: GJK for accurate speculative contacts.

Both algorithms share support mapping code and the relative-frame coordinate
transform, reducing compiled code size and register pressure.
"""

from typing import Any

import warp as wp

from .contact_data import ContactData
from .mpr import create_solve_mpr, create_support_map_function
from .multicontact import create_build_manifold
from .penetration import create_solve_box_penetration
from .raycast import ray_intersect_box, ray_intersect_cylinder
from .simplex_solver import GJK_CUTOFF_TOLERANCE, coordinate_scale, create_solve_closest_distance
from .support_function import (
    _CONVEX_SUPPORT_RESOLUTION_MASK,
    _TRIANGLE_SKIP_EDGE_REFINEMENT,
    GeoTypeEx,
    _has_verified_hull,
    _octahedral_support_seed,
    support_map_accelerated,
    triangle_barycentric,
    triangle_contains_projection,
    triangle_edge_outward,
    triangle_prism_witness_on_proxy_face,
    triangle_seam_normal,
    triangle_witness_tolerance,
    unpack_mesh_ptr,
)
from .types import GeoType


@wp.struct
class ConvexQueryResult:
    """Intermediate local-frame result shared by split convex-contact passes."""

    point_a: wp.vec3
    point_b: wp.vec3
    normal: wp.vec3
    signed_distance: float


@wp.func
def gjk_separation_cutoff(contact_threshold: float, position_a: wp.vec3, position_b: wp.vec3) -> float:
    """Return the GJK separation cutoff [m] for a contact threshold, or zero to disable it.

    Contact writers re-derive the distance from world-space points, so the cutoff is
    widened by an empirical float32 rounding margin (``GJK_CUTOFF_TOLERANCE`` times the
    coordinate scale) so that pairs a writer could still accept are refined to the exact
    distance. The margin is an engineering allowance, not a proven error bound.
    """
    if contact_threshold <= 0.0:
        return 0.0
    world_scale = coordinate_scale(position_a) + coordinate_scale(position_b)
    return contact_threshold + GJK_CUTOFF_TOLERANCE * world_scale


def create_plane_convex_query(support_func: Any):
    """Create an analytic infinite-plane query in the plane proxy's local frame."""

    @wp.func
    def plane_convex_query(
        geom_b: Any,
        orientation_a: wp.quat,
        orientation_b: wp.quat,
        position_a: wp.vec3,
        position_b: wp.vec3,
        plane_position: wp.vec3,
        data_provider: Any,
    ) -> ConvexQueryResult:
        normal = wp.quat_rotate(orientation_a, wp.vec3(0.0, 0.0, 1.0))
        support = wp.static(support_func)(geom_b, wp.quat_rotate_inv(orientation_b, -normal), data_provider)
        point_b_world = wp.quat_rotate(orientation_b, support) + position_b
        result = ConvexQueryResult()
        # Use the authored plane position, avoiding cancellation against the deep box proxy.
        result.signed_distance = wp.dot(point_b_world - plane_position, normal)
        result.normal = wp.vec3(0.0, 0.0, 1.0)
        result.point_b = wp.quat_rotate_inv(orientation_a, point_b_world - position_a)
        result.point_a = result.point_b - result.normal * result.signed_distance
        return result

    return plane_convex_query


def create_write_convex_query_result(
    support_func: Any,
    writer_func: Any,
    post_process_contact: Any,
    use_precomputed_center: bool = False,
):
    """Create the manifold/write tail used after a convex distance query.

    Args:
        support_func: Support mapping function for individual shapes.
        writer_func: Function that writes generated contacts.
        post_process_contact: Function that post-processes generated contacts.
        use_precomputed_center: Whether the geometry data supplies a cached center.

    Returns:
        The specialized manifold and contact writer.
    """
    support_funcs = create_support_map_function(support_func, use_precomputed_center)

    @wp.func
    def write_convex_query_result(
        geom_a: Any,
        geom_b: Any,
        orientation_a: wp.quat,
        orientation_b: wp.quat,
        position_a: wp.vec3,
        position_b: wp.vec3,
        relative_orientation_b: wp.quat,
        relative_position_b: wp.vec3,
        result: ConvexQueryResult,
        data_provider: Any,
        skip_multi_contact: bool,
        writer_data: Any,
        contact_template: ContactData,
    ) -> int:
        if skip_multi_contact:
            point = 0.5 * (result.point_a + result.point_b)
            point = wp.quat_rotate(orientation_a, point) + position_a
            normal_ws = wp.quat_rotate(orientation_a, result.normal)

            contact_data = contact_template
            contact_data.contact_point_center = point
            contact_data.contact_normal_a_to_b = normal_ws
            contact_data.contact_distance = result.signed_distance
            contact_data.sort_sub_key = contact_template.sort_sub_key << 3
            contact_data = post_process_contact(
                contact_data, geom_a, position_a, orientation_a, geom_b, position_b, orientation_b
            )
            writer_func(contact_data, writer_data, -1)
            return 1

        return wp.static(
            create_build_manifold(support_func, writer_func, post_process_contact, _support_funcs=support_funcs)
        )(
            geom_a,
            geom_b,
            orientation_a,
            position_a,
            relative_orientation_b,
            relative_position_b,
            result.point_a,
            result.point_b,
            result.normal,
            data_provider,
            writer_data,
            contact_template,
        )

    return write_convex_query_result


@wp.func(inline=False)
def _boundary_ray(shape: Any, origin: wp.vec3, direction: wp.vec3) -> tuple[float, bool]:
    """Return the first surface hit and whether the ray exits the solid."""
    size = shape.scale
    if shape.shape_type == GeoType.BOX:
        t, normal = ray_intersect_box(origin, direction, size)
        return t, wp.dot(direction, normal) > 0.0
    if shape.shape_type == GeoType.CYLINDER:
        t, normal = ray_intersect_cylinder(origin, direction, size[0], size[1])
        return t, wp.dot(direction, normal) > 0.0
    if wp.min(wp.abs(size)) == 0.0:
        return -1.0, False
    ray = wp.cw_div(direction, size)
    hit = wp.mesh_query_ray(unpack_mesh_ptr(shape.auxiliary), wp.cw_div(origin, size), ray, 1.0e10)
    if hit.result:
        # Hull triangles can have either winding. Orient the normal away from the interior in mesh space.
        from_center = wp.cw_div(origin - shape.center, size) + hit.t * ray
        normal = hit.normal
        if wp.dot(from_center, normal) < 0.0:
            normal = -normal
        return hit.t, wp.dot(ray, normal) > 0.0
    return -1.0, False


@wp.func(inline=False)
def _finite_face_witness(
    triangle: Any,
    shape: Any,
    rotation: wp.quat,
    position: wp.vec3,
    interior: wp.vec3,
    face: wp.vec3,
    deepest: wp.vec3,
    limit: float,
) -> tuple[wp.vec3, float]:
    """Find a point in the intersection of the triangle and the solid, then its exit below the face."""
    # The segment from the interior to the deepest support crosses the plane.
    # This also handles a cross section entirely contained in the triangle.
    height = wp.dot(interior, face)
    anchor = interior + (deepest - interior) * (height / (height - wp.dot(deepest, face)))
    if not triangle_contains_projection(triangle, anchor, 0.0):
        # Otherwise a triangle edge must intersect the solid. Clip the edge
        # from both ends and use an interior point of the surviving segment.
        start = wp.vec3(0.0)
        found = bool(False)
        for edge in range(3):
            end = triangle.scale if edge == 0 else (triangle.auxiliary if edge == 1 else wp.vec3(0.0))
            direction = wp.normalize(end - start)
            local_dir = wp.quat_rotate_inv(rotation, direction)
            entry, inside = _boundary_ray(shape, wp.quat_rotate_inv(rotation, start - position), local_dir)
            length = wp.length(end - start)
            if inside:
                anchor = start
                found = True
                break
            if entry >= 0.0 and entry < length:
                back, end_inside = _boundary_ray(shape, wp.quat_rotate_inv(rotation, end - position), -local_dir)
                exit_t = length if end_inside else length - back
                if back >= 0.0 and entry < exit_t:
                    anchor = start + direction * (0.5 * (entry + exit_t))
                    found = True
                    break
            start = end
        if not found:
            return anchor, 0.0
    depth, exits = _boundary_ray(
        shape, wp.quat_rotate_inv(rotation, anchor - position), wp.quat_rotate_inv(rotation, -face)
    )
    if not exits or depth <= 0.0:
        return anchor, 0.0
    if depth <= limit:
        return anchor, depth
    # A long, nearly upright shape may extend far below a small overhang.
    # Intersect its cross section at the original penetration with the
    # triangle instead. Clamping depth alone would leave B's point inside B.
    origin = wp.quat_rotate_inv(rotation, anchor - limit * face - position)
    for i in range(3):
        vertex = triangle.scale if i == 0 else (triangle.auxiliary if i == 1 else wp.vec3(0.0))
        delta = vertex - anchor
        direction = wp.normalize(delta)
        t, leaving = _boundary_ray(shape, origin, wp.quat_rotate_inv(rotation, direction))
        if leaving and t >= 0.0 and t <= wp.length(delta):
            return anchor + t * direction, limit
    return anchor, 0.0


def _create_triangle_seam_contact(support_map_b: Any):
    """Create the resolution of contacts at coplanar mesh seams."""

    @wp.func
    def reaches_past_boundary(
        geom_a: Any,
        geom_b: Any,
        relative_orientation_b: wp.quat,
        relative_position_b: wp.vec3,
        data_provider: Any,
        tolerance: float,
    ) -> bool:
        """Return whether B extends, in the face plane, past an edge of triangle A without a coplanar neighbor."""
        # Triangle vertex A is the frame origin; B and C are stored relative to it.
        a = wp.vec3(0.0)
        b = geom_a.scale
        c = geom_a.auxiliary
        mask = geom_a.smooth_edges
        # Edge bits: 1 = AB, 2 = BC, 4 = CA.
        if (mask & 1) == 0:
            outward = triangle_edge_outward(a, b, c)
            reach = support_map_b(geom_b, outward, relative_orientation_b, relative_position_b, data_provider)
            if wp.dot(outward, reach - a) > tolerance:
                return True
        if (mask & 2) == 0:
            outward = triangle_edge_outward(b, c, a)
            reach = support_map_b(geom_b, outward, relative_orientation_b, relative_position_b, data_provider)
            if wp.dot(outward, reach - b) > tolerance:
                return True
        if (mask & 4) == 0:
            outward = triangle_edge_outward(c, a, b)
            reach = support_map_b(geom_b, outward, relative_orientation_b, relative_position_b, data_provider)
            if wp.dot(outward, reach - c) > tolerance:
                return True
        return False

    @wp.func
    def triangle_seam_contact(
        geom_a: Any,
        geom_b: Any,
        relative_orientation_b: wp.quat,
        relative_position_b: wp.vec3,
        data_provider: Any,
        point_a: wp.vec3,
        point_b: wp.vec3,
        normal: wp.vec3,
        signed_distance: float,
    ):
        """Return whether to keep a contact, whether it stands alone, its witnesses, normal, and distance.

        At a coplanar seam, the face supports B if no point of B lies deeper
        below the face than the contact found, so the face is a minimum
        penetration direction. Such a contact takes the face normal, measured
        from B's witness. The face also supports B's deepest point when that
        point lies over the triangle, and the contact then moves there.
        If the deepest point overhangs the mesh, a penetrating witness on
        the front side can still be supported by this finite triangle.
        """
        interior_b = wp.quat_rotate(relative_orientation_b, geom_b.center) + relative_position_b
        on_seam, face = triangle_seam_normal(geom_a, point_a, normal, interior_b)
        if not on_seam:
            return True, False, point_a, point_b, normal, signed_distance
        deepest = support_map_b(geom_b, -face, relative_orientation_b, relative_position_b, data_provider)
        # Triangle vertex A is the frame origin, so the face plane passes through it.
        deepest_depth = wp.dot(face, deepest)
        tolerance = triangle_witness_tolerance(point_a)
        if deepest_depth < signed_distance - tolerance:
            # A separated triangle query cannot establish penetration against
            # the infinite plane, even if a distant support point lies below it.
            if signed_distance > 0.0:
                return False, False, point_a, point_b, normal, signed_distance
            # A shape sunk through a flat triangulated surface reaches deepest
            # over the face, while the shallowest direction leans across a seam.
            # The face is the surface there only if B lies within the face's
            # true boundary. Past a crease or open edge, as when a board
            # overhangs the end cap of a belt strand, the deepest point is just
            # B's far end beyond that boundary, not a penetration.
            overhang = reaches_past_boundary(
                geom_a, geom_b, relative_orientation_b, relative_position_b, data_provider, tolerance
            )
            if not overhang and triangle_contains_projection(geom_a, deepest, tolerance):
                return True, False, deepest - deepest_depth * face, deepest, face, deepest_depth
            # A lateral exit across a seam can put both convex witnesses
            # outside the triangle. Recover only a proven finite overlap.
            projects = wp.dot(normal, face) > 0.0 and triangle_contains_projection(geom_a, point_b, tolerance)
            # Roundoff in a tangential exit must not expand a convex hull's
            # overhanging end into a full face manifold.
            limit = -tolerance if overhang and geom_b.shape_type == GeoType.CONVEX_MESH else 0.0
            if not projects or wp.dot(face, point_b) >= limit:
                if overhang and (
                    geom_b.shape_type == GeoType.BOX
                    or (geom_b.shape_type == GeoType.CYLINDER and geom_b.scale[2] == 0.0)
                    or (geom_b.shape_type == GeoType.CONVEX_MESH and _has_verified_hull(geom_b, data_provider))
                ):
                    anchor, distance = _finite_face_witness(
                        geom_a,
                        geom_b,
                        relative_orientation_b,
                        relative_position_b,
                        interior_b,
                        face,
                        deepest,
                        -signed_distance,
                    )
                    if distance > 0.0:
                        # A local intersection is not a supporting plane. Expanding
                        # its manifold could pull in the distant overhanging end.
                        return True, True, anchor, anchor - distance * face, face, -distance
                if not projects:
                    # At a real boundary the original penetration may be the
                    # only witness. Keep it local instead of expanding a manifold.
                    if overhang and signed_distance < 0.0:
                        return True, True, point_a, point_b, normal, signed_distance
                    return False, False, point_a, point_b, normal, signed_distance
        elif not triangle_contains_projection(geom_a, point_b, tolerance):
            return True, False, point_a, point_b, normal, signed_distance
        depth = wp.dot(face, point_b)
        return True, False, point_b - depth * face, point_b, face, depth

    return triangle_seam_contact


def _create_triangle_hull_edge_refiner(support_func: Any, raycast: Any):
    """Find a shorter exit from a finite triangle and recover its physical witnesses."""
    accelerated = support_func is support_map_accelerated

    @wp.func(inline=False)
    def refine(
        triangle: Any,
        hull: Any,
        rotation: wp.quat,
        position: wp.vec3,
        provider: Any,
        point_a: wp.vec3,
        point_b: wp.vec3,
        normal: wp.vec3,
        distance: float,
    ) -> tuple[wp.vec3, wp.vec3, wp.vec3, float]:
        face = wp.normalize(wp.cross(triangle.scale, triangle.auxiliary))
        tolerance = triangle_witness_tolerance(point_a)
        best_depth = -distance - tolerance
        if best_depth <= 0.0 or wp.length_sq(face) == 0.0:
            return point_a, point_b, normal, distance
        # If a disk of radius d fits around the projected witness at depth >= d,
        # any axis at angle theta to the front normal has at least
        # d * (cos(theta) + sin(theta)) >= d overlap in the front hemisphere.
        if wp.dot(face, point_b) <= -best_depth and triangle_contains_projection(triangle, point_b, -best_depth):
            return point_a, point_b, normal, distance
        # Evaluate the triangle and the scaled hull in the same frame.
        a = wp.quat_rotate_inv(rotation, -position)
        ab = wp.quat_rotate_inv(rotation, triangle.scale)
        ac = wp.quat_rotate_inv(rotation, triangle.auxiliary)
        front = wp.quat_rotate_inv(rotation, face)
        anchor = wp.quat_rotate_inv(rotation, point_a - position)
        witness = wp.quat_rotate_inv(rotation, point_b - position)
        mesh_id = unpack_mesh_ptr(hull.auxiliary)
        mesh = wp.mesh_get(mesh_id)
        # As in MPR, a walk on unverified topology cannot certify a bound.
        query = hull
        if wp.static(accelerated):
            resolution = int(0)
            lut_start = int(0)
            if hull.shape_index >= 0 and hull.shape_index < provider.shape_support_data.shape[0]:
                metadata = provider.shape_support_data[hull.shape_index]
                if metadata[3] > 0:
                    resolution = metadata[3] & _CONVEX_SUPPORT_RESOLUTION_MASK
                lut_start = metadata[0]
            if not _has_verified_hull(hull, provider):
                query.shape_index = -1
        best_axis = wp.vec3(0.0)
        nearest = float(1.0e30)
        # At a boundary vertex all three edges may be coplanar seams.
        # In that case try in-plane normals to the nearby hull edges.
        seams = (triangle.smooth_edges >> 6) & 7
        vertex_only = seams == 7
        tangent = front
        ab_hull = wp.vec3(0.0)
        ac_hull = wp.vec3(0.0)
        for feature in range(8):
            axis = front
            if feature < 3:
                # Ignore coplanar seams, where the mesh continues.
                if (seams & (1 << feature)) != 0:
                    continue
                edge = ab if feature == 0 else (ac - ab if feature == 1 else -ac)
                axis = wp.normalize(wp.cross(edge, front))
                start = a + ab if feature == 1 else a
                edge_distance = wp.abs(wp.dot(anchor - start, axis))
                if edge_distance < nearest:
                    nearest = edge_distance
                    tangent = edge
            elif feature > 3:
                # The source mesh need not be the hull. Use one nearby face
                # and its edges only to suggest axes, never to measure depth.
                if feature == 4:
                    size = hull.scale
                    if mesh.indices.shape[0] < 3 or wp.min(wp.abs(size)) == 0.0:
                        break
                    hit = wp.mesh_query_ray(mesh_id, wp.cw_div(anchor, size), wp.cw_div(-front, size), 1.0e10)
                    if not hit.result:
                        break
                    axis = wp.normalize(wp.cw_div(hit.normal, size))
                    offset = 3 * hit.face
                    vertex = mesh.points[mesh.indices[offset]]
                    ab_hull = wp.cw_mul(mesh.points[mesh.indices[offset + 1]] - vertex, size)
                    ac_hull = wp.cw_mul(mesh.points[mesh.indices[offset + 2]] - vertex, size)
                else:
                    chord = ab_hull if feature == 5 else (ac_hull - ab_hull if feature == 6 else -ac_hull)
                    axis = wp.normalize(wp.cross(tangent, chord))
                if wp.length_sq(axis) == 0.0:
                    continue
                # In-plane axes have no front component. Orient them toward the hull.
                reference = hull.center - anchor if vertex_only and feature > 4 else front
                if wp.dot(axis, reference) < 0.0:
                    axis = -axis
            farthest = wp.dot(a, axis) + wp.max(0.0, wp.max(wp.dot(ab, axis), wp.dot(ac, axis)))
            # Both points are in the hull. Skip any direction whose overlap
            # already exceeds the original penetration using either point.
            if farthest - wp.min(wp.dot(hull.center, axis), wp.dot(witness, axis)) >= best_depth:
                continue
            if wp.static(accelerated):
                # The lookup seed alone often rules out an axis without a hull walk.
                if resolution > 0:
                    direction = wp.cw_mul(-axis, hull.scale)
                    seed = _octahedral_support_seed(direction, resolution, lut_start, provider.support_lut)
                    if farthest + wp.dot(mesh.points[seed], direction) >= best_depth:
                        continue
            support = support_func(query, -axis, provider)
            depth = farthest - wp.dot(support, axis)
            if depth < best_depth:
                best_depth = depth
                best_axis = axis

        if wp.length_sq(best_axis) > 0.0:
            # Support planes bound the travel but the two support points may
            # be far apart tangentially. Recover witnesses on the actual shapes.
            axis = wp.quat_rotate(rotation, best_axis)
            pa, pb, n, depth, resolved = raycast(triangle, hull, rotation, position, 0.0, provider, axis, 1.0e-5)
            # Accept a back-leaning normal only if a slide along the triangle
            # plane clears it within the certified travel, as for triangle-box.
            side = wp.dot(n, face)
            lateral = wp.sqrt(wp.max(1.0 - side * side, 0.0)) if side < 0.0 else 1.0
            if resolved and wp.dot(n, axis) > 0.0 and lateral > 0.0 and depth <= (best_depth + tolerance) * lateral:
                # Sliding off a concave crease can enter its neighbor. Require
                # a shorter exit along the front normal itself: moving by the
                # original depth must clear the new support plane.
                concave = (triangle.smooth_edges >> 3) & 7
                if concave != 0 and -distance * side <= depth + tolerance:
                    u, v, _face, area = triangle_barycentric(triangle.scale, triangle.auxiliary, pa)
                    if (
                        ((concave & 1) != 0 and v * area <= tolerance * wp.length(ab))
                        or ((concave & 2) != 0 and (1.0 - u - v) * area <= tolerance * wp.length(ac - ab))
                        or ((concave & 4) != 0 and u * area <= tolerance * wp.length(ac))
                    ):
                        return point_a, point_b, normal, distance
                return pa, pb, n, -depth

        return point_a, point_b, normal, distance

    return refine


def create_solve_convex_multi_contact(
    support_func: Any,
    writer_func: Any,
    post_process_contact: Any,
    use_precomputed_center: bool = False,
    penetration_refiner: Any = None,
    resolve_triangle_seams: bool = False,
):
    """Create a fused MPR/GJK multi-contact solver.

    Args:
        support_func: Support mapping function for individual shapes.
        writer_func: Function that writes generated contacts.
        post_process_contact: Function that post-processes generated contacts.
        use_precomputed_center: Whether the geometry data supplies a cached center.
        penetration_refiner: Optional physical-proxy result refinement function.
        resolve_triangle_seams: Whether to resolve contacts at coplanar mesh seams.

    Returns:
        The specialized contact solver.
    """

    # Create support functions ONCE — shared between MPR and GJK.
    support_funcs = create_support_map_function(support_func, use_precomputed_center)
    solve_mpr = create_solve_mpr(
        support_func,
        _support_funcs=support_funcs,
        depth_certificate=create_solve_box_penetration,
        share_raycast=resolve_triangle_seams,
    )
    solve_gjk = create_solve_closest_distance(support_func, _support_funcs=support_funcs)
    has_penetration_refiner = penetration_refiner is not None
    triangle_seam_contact = _create_triangle_seam_contact(support_funcs[0])
    triangle_hull_edge_refiner = _create_triangle_hull_edge_refiner(support_func, solve_mpr.raycast_core)

    @wp.func
    def solve_convex_multi_contact(
        geom_a: Any,
        geom_b: Any,
        orientation_a: wp.quat,
        orientation_b: wp.quat,
        position_a: wp.vec3,
        position_b: wp.vec3,
        data_provider: Any,
        contact_threshold: float,
        skip_multi_contact: bool,
        writer_data: Any,
        contact_template: ContactData,
    ) -> int:
        # Shared relative-frame transform (computed once for both algorithms).
        relative_orientation_b = wp.quat_inverse(orientation_a) * orientation_b
        relative_position_b = wp.quat_rotate_inv(orientation_a, position_b - position_a)

        # MPR inflate to prevent MPR/GJK flickering for resting contacts.
        # The switchover must never coincide with the resting signed distance
        # (which equals margin_sum when bodies are in stable contact):
        #   - margin == 0:       enlarge = 1e-4  (resting at 0, switch at 1e-4)
        #   - 0 < margin < 1e-4: enlarge = 2e-4  (resting < 1e-4, switch at 2e-4)
        #   - margin >= 1e-4:    enlarge = 0      (resting far from 0, no trick needed)
        margin_sum = contact_template.margin_a + contact_template.margin_b
        eps = 1.0e-4
        if margin_sum <= 0.0:
            enlarge = eps
        elif margin_sum < eps:
            enlarge = 2.0 * eps
        else:
            enlarge = 0.0

        # MPR with inflate for overlapping shapes.
        # Exits early (few support queries) when shapes are separated.
        collision, point_a, point_b, normal, penetration = wp.static(solve_mpr.core)(
            geom_a,
            geom_b,
            relative_orientation_b,
            relative_position_b,
            enlarge,
            data_provider,
        )

        if collision:
            if wp.static(has_penetration_refiner):
                point_a, point_b, normal, penetration = penetration_refiner(
                    geom_a,
                    geom_b,
                    relative_orientation_b,
                    relative_position_b,
                    enlarge,
                    data_provider,
                    point_a,
                    point_b,
                    normal,
                    penetration,
                )
            signed_distance = -penetration + enlarge
            # Undo the inflate on the witness points so downstream consumers
            # (manifold builder, contact writer) see true-surface positions.
            # The midpoint 0.5*(point_a + point_b) is unchanged (corrections cancel).
            half_enlarge = enlarge * 0.5
            point_a = point_a - normal * half_enlarge
            point_b = point_b + normal * half_enlarge
        else:
            # GJK fallback for separated shapes -- no Minkowski inflate; accurate normals/distances.
            # Pairs whose support-plane bound clears contact_threshold plus the rounding margin stop early;
            # no contact is kept for them.
            _separated, point_a, point_b, normal, signed_distance = wp.static(solve_gjk.core)(
                geom_a,
                geom_b,
                relative_orientation_b,
                relative_position_b,
                0.0,
                data_provider,
                max_dist=gjk_separation_cutoff(contact_threshold, position_a, position_b),
            )
            if wp.static(has_penetration_refiner):
                if triangle_prism_witness_on_proxy_face(geom_a, point_a):
                    return 0

        if wp.static(resolve_triangle_seams):
            if (
                geom_a.shape_type == int(GeoTypeEx.TRIANGLE)
                and geom_b.shape_type == GeoType.CONVEX_MESH
                and (geom_a.smooth_edges & _TRIANGLE_SKIP_EDGE_REFINEMENT) == 0
                and signed_distance < 0.0
            ):
                point_a, point_b, normal, signed_distance = triangle_hull_edge_refiner(
                    geom_a,
                    geom_b,
                    relative_orientation_b,
                    relative_position_b,
                    data_provider,
                    point_a,
                    point_b,
                    normal,
                    signed_distance,
                )
            # A refined witness can itself lie on a coplanar seam.
            keep, single_witness, point_a, point_b, normal, signed_distance = triangle_seam_contact(
                geom_a,
                geom_b,
                relative_orientation_b,
                relative_position_b,
                data_provider,
                point_a,
                point_b,
                normal,
                signed_distance,
            )
            if not keep:
                return 0
            skip_multi_contact = skip_multi_contact or single_witness

        if skip_multi_contact or signed_distance > contact_threshold:
            # Transform to world space only for the single-contact early-out.
            point = 0.5 * (point_a + point_b)
            point = wp.quat_rotate(orientation_a, point) + position_a
            normal_ws = wp.quat_rotate(orientation_a, normal)

            contact_data = contact_template
            contact_data.contact_point_center = point
            contact_data.contact_normal_a_to_b = normal_ws
            contact_data.contact_distance = signed_distance
            contact_data.sort_sub_key = contact_template.sort_sub_key << 3
            contact_data = post_process_contact(
                contact_data, geom_a, position_a, orientation_a, geom_b, position_b, orientation_b
            )
            writer_func(contact_data, writer_data, -1)
            return 1

        # Generate multi-contact manifold -- pass A-local-frame data directly
        # to avoid redundant world-space round-trip.
        count = wp.static(
            create_build_manifold(support_func, writer_func, post_process_contact, _support_funcs=support_funcs)
        )(
            geom_a,
            geom_b,
            orientation_a,
            position_a,
            relative_orientation_b,
            relative_position_b,
            point_a,
            point_b,
            normal,
            data_provider,
            writer_data,
            contact_template,
        )

        return count

    return solve_convex_multi_contact
