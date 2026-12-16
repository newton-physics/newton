# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Recovery contacts that cast buried convex shapes out of finite heightfield triangles."""

from typing import Any

import warp as wp

from ..utils.heightfield import HeightfieldData, heightfield_point_below
from .contact_data import CONTACT_SORT_CONVEX_SUB_KEY_BITS, ContactData
from .mpr import create_support_map_function
from .simplex_solver import create_solve_closest_distance
from .support_function import GeoTypeEx
from .types import GeoType

HEIGHTFIELD_RECOVERY_DEPTH = wp.constant(2.0)
"""Downward extension [m] of the heightfield's collision broad-phase bounds."""

HEIGHTFIELD_RECOVERY_SPEED = wp.constant(1.0)
"""Per-contact target speed limit [m/s] for heightfield penetration recovery."""


@wp.func
def heightfield_recovery_speed(shape_types: wp.array[int], shape_a: int, shape_b: int) -> float:
    """Return the penetration recovery limit for a shape pair."""
    if shape_a >= 0 and shape_types[shape_a] == GeoType.HFIELD:
        return HEIGHTFIELD_RECOVERY_SPEED
    if shape_b >= 0 and shape_types[shape_b] == GeoType.HFIELD:
        return HEIGHTFIELD_RECOVERY_SPEED
    return wp.inf


_CAST_TOLERANCE = wp.constant(1.0e-5)
_FOOTPRINT_TOLERANCE = wp.constant(1.0e-5)
_ESCAPE_MAX_CELLS = wp.constant(64)
"""Most grid cells under a buried shape whose normals select its escape direction; larger shapes escape along +Z."""

_cast_func = wp.func(inline=False) if tuple(int(v) for v in wp.__version__.split(".")[:2]) >= (1, 18) else wp.func


@wp.func
def _cell_normals(field: HeightfieldData, elevations: wp.array[float], row: int, col: int):
    """Return the unit normals of a cell's two triangles, in the split of ``get_triangle_shape_from_heightfield``."""
    dx = 2.0 * field.hx / wp.float32(field.ncol - 1)
    dy = 2.0 * field.hy / wp.float32(field.nrow - 1)
    height_range = field.max_z - field.min_z
    i = field.data_offset + row * field.ncol + col
    z00 = elevations[i] * height_range
    z10 = elevations[i + 1] * height_range - z00
    z01 = elevations[i + field.ncol] * height_range - z00
    z11 = elevations[i + field.ncol + 1] * height_range - z00
    diagonal = wp.vec3(dx, dy, z11)
    return (
        wp.normalize(wp.cross(wp.vec3(dx, 0.0, z10), diagonal)),
        wp.normalize(wp.cross(diagonal, wp.vec3(0.0, dy, z01))),
    )


@wp.func
def _cell_range(field: HeightfieldData, lower: wp.vec3, upper: wp.vec3) -> wp.vec4i:
    """Return the inclusive ``(col_begin, col_end, row_begin, row_end)`` cells under an XY rectangle."""
    dx = 2.0 * field.hx / wp.float32(field.ncol - 1)
    dy = 2.0 * field.hy / wp.float32(field.nrow - 1)
    return wp.vec4i(
        wp.clamp(wp.int32(wp.floor((lower[0] + field.hx) / dx)), 0, field.ncol - 2),
        wp.clamp(wp.int32(wp.floor((upper[0] + field.hx) / dx)), 0, field.ncol - 2),
        wp.clamp(wp.int32(wp.floor((lower[1] + field.hy) / dy)), 0, field.nrow - 2),
        wp.clamp(wp.int32(wp.floor((upper[1] + field.hy) / dy)), 0, field.nrow - 2),
    )


@wp.func
def _escape_margins(field: HeightfieldData, elevations: wp.array[float], cells: wp.vec4i, escape: wp.vec3):
    """Return the smallest ``dot(n, escape)`` and the smallest ``n.z`` over the triangle normals ``n`` of ``cells``."""
    worst_escape = float(1.0)
    worst_up = float(1.0)
    for row in range(cells[2], cells[3] + 1):
        for col in range(cells[0], cells[1] + 1):
            n0, n1 = _cell_normals(field, elevations, row, col)
            worst_escape = wp.min(worst_escape, wp.min(wp.dot(n0, escape), wp.dot(n1, escape)))
            worst_up = wp.min(worst_up, wp.min(n0[2], n1[2]))
    return worst_escape, worst_up


@wp.func
def _cell_count(cells: wp.vec4i) -> int:
    return (cells[1] - cells[0] + 1) * (cells[3] - cells[2] + 1)


@wp.func
def _mean_normal(field: HeightfieldData, elevations: wp.array[float], cells: wp.vec4i) -> wp.vec3:
    total = wp.vec3(0.0)
    for row in range(cells[2], cells[3] + 1):
        for col in range(cells[0], cells[1] + 1):
            n0, n1 = _cell_normals(field, elevations, row, col)
            total += n0 + n1
    return wp.normalize(total)


@wp.struct
class HeightfieldRecovery:
    """Cache the shared escape direction and owning triangle of one shape pair."""

    escape: wp.vec3
    owner: int
    # -2: ordinary prism contacts; -1: outside the grid; otherwise the owning triangle.


def create_heightfield_recovery_prepare(support_func: Any):
    """Create the burial and escape-direction query run once per broad-phase pair."""

    @wp.func
    def sweep_travel(
        field: HeightfieldData,
        elevations: wp.array[float],
        cells: wp.vec4i,
        shape: Any,
        position: wp.vec3,
        rotation: wp.quat,
        escape: wp.vec3,
        provider: Any,
    ) -> float:
        """Bound the travel along ``escape`` that clears every face of ``cells``.

        Clearing the plane of a face bounds clearing the face itself, so the
        result covers every recovery contact the shape gets over these cells.
        ``position`` and ``rotation`` place the shape in the heightfield frame.
        """
        travel = float(0.0)
        height_range = field.max_z - field.min_z
        dx = 2.0 * field.hx / wp.float32(field.ncol - 1)
        dy = 2.0 * field.hy / wp.float32(field.nrow - 1)
        for row in range(cells[2], cells[3] + 1):
            for col in range(cells[0], cells[1] + 1):
                # Both triangles of a cell share its lower-left corner.
                corner = wp.vec3(
                    -field.hx + wp.float32(col) * dx,
                    -field.hy + wp.float32(row) * dy,
                    field.min_z + elevations[field.data_offset + row * field.ncol + col] * height_range,
                )
                n0, n1 = _cell_normals(field, elevations, row, col)
                for k in range(2):
                    normal = n0
                    if k == 1:
                        normal = n1
                    deepest = wp.quat_rotate(
                        rotation, support_func(shape, wp.quat_rotate_inv(rotation, -normal), provider)
                    )
                    travel = wp.max(travel, wp.dot(corner - position - deepest, normal) / wp.dot(normal, escape))
        return travel

    @wp.func
    def prepare(
        shape: Any,
        field: HeightfieldData,
        elevations: wp.array[float],
        field_transform: wp.transform,
        position: wp.vec3,
        orientation: wp.quat,
        provider: Any,
    ) -> HeightfieldRecovery:
        result = HeightfieldRecovery()
        result.owner = -2
        result.escape = wp.vec3(0.0, 0.0, 1.0)
        if shape.shape_type == GeoType.PLANE:
            return result
        field_rotation = wp.transform_get_rotation(field_transform)
        local_position = wp.quat_rotate_inv(field_rotation, position - wp.transform_get_translation(field_transform))
        center = local_position
        if shape.shape_type == GeoType.CONVEX_MESH:
            center += wp.quat_rotate_inv(field_rotation, wp.quat_rotate(orientation, shape.center))
        rim = wp.abs(center[0]) > field.hx or wp.abs(center[1]) > field.hy
        if not rim:
            if not heightfield_point_below(field, elevations, center):
                return result
            world_up = wp.quat_rotate(field_rotation, wp.vec3(0.0, 0.0, 1.0))
            local_up = wp.quat_rotate_inv(orientation, world_up)
            highest = support_func(shape, local_up, provider)
            highest = local_position + wp.quat_rotate_inv(field_rotation, wp.quat_rotate(orientation, highest))
            # Test the highest point both over the center and over its own
            # footprint position: on a slope a long shape can be buried
            # everywhere while its top rises above the surface over the center.
            top_over_center = wp.vec3(center[0], center[1], highest[2])
            top_in_footprint = wp.vec3(
                wp.clamp(highest[0], -field.hx, field.hx), wp.clamp(highest[1], -field.hy, field.hy), highest[2]
            )
            if not heightfield_point_below(field, elevations, top_over_center) and not heightfield_point_below(
                field, elevations, top_in_footprint
            ):
                return result

            # Bounds of the shape in heightfield-local space.
            lower = local_position
            upper = local_position
            for axis in range(3):
                local_axis = wp.vec3(0.0)
                local_axis[axis] = 1.0
                world_axis = wp.quat_rotate(field_rotation, local_axis)
                shape_axis = wp.quat_rotate_inv(orientation, world_axis)
                upper[axis] += wp.dot(support_func(shape, shape_axis, provider), shape_axis)
                lower[axis] += wp.dot(support_func(shape, -shape_axis, provider), shape_axis)

            # The triangle under the interior point always yields a contact.
            dx = 2.0 * field.hx / wp.float32(field.ncol - 1)
            dy = 2.0 * field.hy / wp.float32(field.nrow - 1)
            col_f = (center[0] + field.hx) / dx
            row_f = (center[1] + field.hy) / dy
            col = wp.min(wp.int32(col_f), field.ncol - 2)
            row = wp.min(wp.int32(row_f), field.nrow - 2)
            sub = int(0)
            if col_f - wp.float32(col) < row_f - wp.float32(row):
                sub = 1
            result.owner = (row * (field.ncol - 1) + col) * 2 + sub

            # A contact pushed along ``u`` reports the penetration below a face
            # with normal ``n`` as ``depth / dot(n, u)``. Prefer the mean normal
            # of the faces under the shape over +Z when its worst ``dot(n, u)``
            # is larger: on a planar slope it is the face normal and the depth is
            # exact, while in a symmetric valley it is +Z itself.
            cells = _cell_range(field, lower, upper)
            if _cell_count(cells) <= _ESCAPE_MAX_CELLS:
                mean = _mean_normal(field, elevations, cells)
                worst_mean, worst_up = _escape_margins(field, elevations, cells, mean)
                if worst_mean > worst_up:
                    # A tilted push also moves the shape sideways, through terrain
                    # outside its footprint. Bound that travel over every face
                    # under the shape, as the reported depths can come from any
                    # of them, and keep the tilt only if it still beats
                    # +Z over every cell the shape sweeps and the path stays on
                    # the grid. Along +Z the footprint does not move, and every
                    # face has n.z > 0, so the shape always leaves the terrain.
                    travel = sweep_travel(
                        field,
                        elevations,
                        cells,
                        shape,
                        local_position,
                        wp.quat_inverse(field_rotation) * orientation,
                        mean,
                        provider,
                    )
                    shift = travel * wp.vec3(mean[0], mean[1], 0.0)
                    swept_lower = wp.min(lower, lower + shift)
                    swept_upper = wp.max(upper, upper + shift)
                    on_grid = (
                        swept_lower[0] >= -field.hx
                        and swept_upper[0] <= field.hx
                        and swept_lower[1] >= -field.hy
                        and swept_upper[1] <= field.hy
                    )
                    swept = _cell_range(field, swept_lower, swept_upper)
                    if on_grid and _cell_count(swept) <= _ESCAPE_MAX_CELLS:
                        worst_mean, worst_up = _escape_margins(field, elevations, swept, mean)
                        if worst_mean > worst_up:
                            result.escape = mean
        if rim:
            result.owner = -1
        return result

    return prepare


def create_heightfield_recovery(support_func: Any, writer_func: Any):
    """Create recovery contacts that cast a buried shape out of a heightfield top triangle.

    The shape is cast along an escape direction chosen per shape pair, either the mean
    normal of the faces under it or the heightfield's local +Z.
    """
    # Callers cache convex-hull interior points in ``shape.center``; reuse them
    # instead of rescanning the hull vertices on every GJK call of the cast.
    solve_gjk = create_solve_closest_distance(
        support_func, create_support_map_function(support_func, use_precomputed_center=True)
    )

    @_cast_func
    def recover(
        terrain: Any,
        shape: Any,
        field: HeightfieldData,
        elevations: wp.array[float],
        local_origin: wp.vec3,
        rotation: wp.quat,
        origin: wp.vec3,
        relative_rotation: wp.quat,
        relative_position: wp.vec3,
        rim: bool,
        owner: bool,
        escape: wp.vec3,
        provider: Any,
        writer: Any,
        contact: ContactData,
    ) -> bool:
        # Use the physical triangle, with no bottom or skirt in the support map.
        triangle = terrain
        triangle.shape_type = int(GeoTypeEx.TRIANGLE)
        if rim:
            # The exterior has no solid side wall. Require intersection with
            # the real top feature before recovering outside the footprint.
            separated, _a, _b, _n, gap = wp.static(solve_gjk.core)(
                triangle,
                shape,
                relative_rotation,
                relative_position,
                0.0,
                provider,
                max_dist=_CAST_TOLERANCE,
            )
            if separated and gap > _CAST_TOLERANCE:
                return False

        edge_b = triangle.scale
        edge_c = triangle.auxiliary
        normal = wp.cross(edge_b, edge_c)
        rate = wp.dot(normal, escape)
        if rate <= 0.0:
            return False
        direction = wp.quat_rotate_inv(relative_rotation, -wp.normalize(normal))
        support = wp.quat_rotate(relative_rotation, support_func(shape, direction, provider)) + relative_position
        # Advance along the escape direction that brings the deepest point to the face plane.
        plane_lift = -wp.dot(support, normal) / rate
        lift = plane_lift
        if lift <= 0.0:
            return False

        # Barycentric coordinates of the support point projected onto the face
        # along the escape direction. Along +Z this is the XY footprint test,
        # whose conditioning is independent of the slope.
        b = wp.dot(escape, wp.cross(support, edge_c)) / rate
        c = wp.dot(escape, wp.cross(edge_b, support)) / rate
        terrain_point = support + lift * escape

        # The support plane gives the exact hit when the witness lands
        # inside the face. Otherwise advance against the finite triangle.
        if b < -_FOOTPRINT_TOLERANCE or c < -_FOOTPRINT_TOLERANCE or b + c > 1.0 + _FOOTPRINT_TOLERANCE:
            # For a sphere, the owning triangle is sufficient when its surface
            # reaches this support point. Other shapes benefit from a manifold.
            if (
                not owner
                and shape.shape_type == GeoType.SPHERE
                and heightfield_point_below(field, elevations, local_origin + terrain_point - _CAST_TOLERANCE * escape)
            ):
                return False
            plane_point = terrain_point
            direction = wp.quat_rotate_inv(relative_rotation, -escape)
            lowest = wp.quat_rotate(relative_rotation, support_func(shape, direction, provider)) + relative_position
            lift = (
                wp.max(0.0, wp.max(wp.dot(triangle.scale, escape), wp.dot(triangle.auxiliary, escape)))
                - wp.dot(lowest, escape)
                + _CAST_TOLERANCE
            )
            hit = bool(False)
            for _iteration in range(24):
                separated, terrain_point, _b, axis, gap = wp.static(solve_gjk.core)(
                    triangle,
                    shape,
                    relative_rotation,
                    relative_position + lift * escape,
                    0.0,
                    provider,
                )
                if not separated or gap <= _CAST_TOLERANCE:
                    hit = True
                    break
                rate = wp.dot(axis, escape)
                if rate <= 0.0:
                    break
                # The separating support plane gives a lower bound on the
                # advance even when the GJK witness has not fully converged.
                direction = wp.quat_rotate_inv(relative_rotation, -axis)
                support = wp.quat_rotate(relative_rotation, support_func(shape, direction, provider))
                support += relative_position + lift * escape
                bound = wp.dot(support, axis) - wp.max(
                    0.0, wp.max(wp.dot(triangle.scale, axis), wp.dot(triangle.auxiliary, axis))
                )
                if bound <= 0.0:
                    break
                lift -= bound / rate
                if lift <= 0.0:
                    break
            if not hit:
                if not owner:
                    return False
                # The shape's interior point lies behind this face, so its
                # plane always gives a contact. A tilted escape direction can
                # carry the projection past the triangle, and the neighbor
                # that owns it may lie outside the candidate cells.
                terrain_point = plane_point
                lift = plane_lift
        else:
            # Adjacent grid cells can round their shared edge differently.
            b = wp.max(0.0, b)
            c = wp.max(0.0, c)
            terrain_point = (b * edge_b + c * edge_c) / wp.max(1.0, b + c)
            lift = wp.dot(terrain_point - support, escape)

        if shape.shape_type == GeoType.SPHERE or shape.shape_type == GeoType.CAPSULE:
            # Anchor the push on the core nearest the witness, the sphere center
            # or the capsule axis: a push off the core has a lever arm about it
            # and would spin the shape, which friction then turns into rolling.
            witness = wp.quat_rotate_inv(relative_rotation, terrain_point - lift * escape - relative_position)
            core = wp.vec3(0.0)
            if shape.shape_type == GeoType.CAPSULE:
                core = wp.vec3(0.0, 0.0, wp.clamp(witness[2], -shape.scale[1], shape.scale[1]))
            core = wp.quat_rotate(relative_rotation, core) + relative_position
            terrain_point = core + (lift - shape.scale[0]) * escape
        contact.contact_normal_a_to_b = wp.quat_rotate(rotation, escape)
        contact.contact_point_center = wp.quat_rotate(rotation, terrain_point - (0.5 * lift) * escape) + origin
        contact.contact_distance = -lift
        writer_func(contact, writer, -1)
        return True

    @wp.func
    def try_recovery(
        terrain: Any,
        shape: Any,
        field: HeightfieldData,
        elevations: wp.array[float],
        field_transform: wp.transform,
        origin: wp.vec3,
        position: wp.vec3,
        orientation: wp.quat,
        pair: wp.vec3i,
        recovery: HeightfieldRecovery,
        margin_a: float,
        margin_b: float,
        gap: float,
        provider: Any,
        writer: Any,
    ) -> bool:
        if recovery.owner == -2:
            return False
        field_rotation = wp.transform_get_rotation(field_transform)
        local_position = wp.quat_rotate_inv(field_rotation, position - wp.transform_get_translation(field_transform))
        rim = recovery.owner == -1
        owner = recovery.owner == pair[2]
        escape = recovery.escape
        relative_position = wp.quat_rotate_inv(field_rotation, position - origin)
        triangle_top = wp.max(0.0, wp.max(terrain.scale[2], terrain.auxiliary[2]))
        if rim and relative_position[2] >= triangle_top:
            return False

        contact = ContactData()
        contact.shape_a = pair[0]
        contact.shape_b = pair[1]
        contact.margin_a = margin_a
        contact.margin_b = margin_b
        contact.gap_sum = gap
        if shape.shape_type == GeoType.SPHERE or shape.shape_type == GeoType.CAPSULE:
            # Keep the rounded-shape witness convention of the GJK/MPR path and
            # of the contact reducer, which rebuilds this radius per shape type.
            contact.radius_eff_b = shape.scale[0]
        contact.sort_sub_key = ((pair[2] << 1) | 1) << CONTACT_SORT_CONVEX_SUB_KEY_BITS
        recovered = recover(
            terrain,
            shape,
            field,
            elevations,
            local_position - relative_position,
            field_rotation,
            origin,
            wp.quat_inverse(field_rotation) * orientation,
            relative_position,
            rim,
            owner,
            escape,
            provider,
            writer,
            contact,
        )
        # For a buried object only the top triangles supply contacts, so a
        # triangle that the shape's cast misses must not fall back to the
        # prism, whose extruded walls would push the shape sideways. The
        # triangle over the interior point always writes a contact, so the
        # shape keeps at least one.
        return not rim or recovered

    return try_recovery
