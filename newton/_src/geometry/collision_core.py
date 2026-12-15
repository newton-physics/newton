# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
from typing import Any

import warp as wp

from .collision_convex import (
    create_plane_convex_query,
    create_solve_convex_multi_contact,
    create_solve_convex_single_contact,
    create_write_convex_query_result,
)
from .contact_data import ContactData
from .penetration import _box_triangle_depth, _triangle_has_area
from .support_function import (
    GenericShapeData,
    GeoTypeEx,
    SupportMapDataProvider,
    pack_mesh_ptr,
    support_map,
    support_map_lean,
    support_map_lean_accelerated,
    unpack_mesh_ptr,
)
from .types import GeoType

# Configuration flag for multi-contact generation
ENABLE_MULTI_CONTACT = True

# GJK/MPR see a sphere or capsule as its core (point or segment) inflated by this radius; the rest of the radius
# is restored by the post-processors below, so a reported distance is the true surface distance.
MINKOWSKI_CORE_RADIUS = wp.constant(1.0e-4)


@wp.func
def is_discrete_shape(shape_type: int) -> bool:
    """A discrete shape can be represented with a finite amount of flat polygon faces."""
    return (
        shape_type == GeoType.BOX
        or shape_type == GeoType.CONVEX_MESH
        or shape_type == GeoTypeEx.TRIANGLE
        or shape_type == GeoTypeEx.TRIANGLE_PRISM
        or shape_type == GeoType.PLANE
    )


@wp.func
def project_point_onto_plane(point: wp.vec3, plane_point: wp.vec3, plane_normal: wp.vec3) -> wp.vec3:
    """
    Project a point onto a plane defined by a point and normal.

    Args:
        point: The point to project
        plane_point: A point on the plane
        plane_normal: Normal vector of the plane (should be normalized)

    Returns:
        The projected point on the plane
    """
    to_point = point - plane_point
    distance_to_plane = wp.dot(to_point, plane_normal)
    projected_point = point - plane_normal * distance_to_plane
    return projected_point


@wp.func
def post_process_minkowski_only(
    contact_data: ContactData,
    shape_a: GenericShapeData,
    pos_a_adjusted: wp.vec3,
    rot_a: wp.quat,
    shape_b: GenericShapeData,
    pos_b_adjusted: wp.vec3,
    rot_b: wp.quat,
) -> ContactData:
    """Lean post-processor: Minkowski sphere/capsule adjustment only, no axial rolling."""
    type_a = shape_a.shape_type
    type_b = shape_b.shape_type
    normal = contact_data.contact_normal_a_to_b
    radius_eff_a = contact_data.radius_eff_a
    radius_eff_b = contact_data.radius_eff_b

    if type_a == GeoType.SPHERE or type_a == GeoType.CAPSULE:
        restored_a = radius_eff_a - MINKOWSKI_CORE_RADIUS
        contact_data.contact_point_center = contact_data.contact_point_center + normal * (restored_a * 0.5)
        contact_data.contact_distance = contact_data.contact_distance - restored_a

    if type_b == GeoType.SPHERE or type_b == GeoType.CAPSULE:
        restored_b = radius_eff_b - MINKOWSKI_CORE_RADIUS
        contact_data.contact_point_center = contact_data.contact_point_center - normal * (restored_b * 0.5)
        contact_data.contact_distance = contact_data.contact_distance - restored_b

    return contact_data


@wp.func
def post_process_axial_on_discrete_contact(
    contact_data: ContactData,
    shape_a: GenericShapeData,
    pos_a_adjusted: wp.vec3,
    rot_a: wp.quat,
    shape_b: GenericShapeData,
    pos_b_adjusted: wp.vec3,
    rot_b: wp.quat,
) -> ContactData:
    """
    Post-process a single contact for minkowski objects and axial shape rolling.

    This function handles:
    1. Minkowski objects (spheres/capsules): Adjusts contact point and distance for rounded geometry
    2. Axial shapes on discrete surfaces: Projects contact point for rolling stabilization

    Args:
        contact_data: Contact data to post-process
        shape_a: Shape data for shape A
        pos_a_adjusted: Position of shape A
        rot_a: Orientation of shape A
        shape_b: Shape data for shape B
        pos_b_adjusted: Position of shape B
        rot_b: Orientation of shape B

    Returns:
        Post-processed contact data
    """
    type_a = shape_a.shape_type
    type_b = shape_b.shape_type
    normal = contact_data.contact_normal_a_to_b
    radius_eff_a = contact_data.radius_eff_a
    radius_eff_b = contact_data.radius_eff_b

    # 1. Minkowski object processing for spheres and capsules
    # Adjust contact point and distance for sphere/capsule A
    if type_a == GeoType.SPHERE or type_a == GeoType.CAPSULE:
        restored_a = radius_eff_a - MINKOWSKI_CORE_RADIUS
        contact_data.contact_point_center = contact_data.contact_point_center + normal * (restored_a * 0.5)
        contact_data.contact_distance = contact_data.contact_distance - restored_a

    # Adjust contact point and distance for sphere/capsule B
    if type_b == GeoType.SPHERE or type_b == GeoType.CAPSULE:
        restored_b = radius_eff_b - MINKOWSKI_CORE_RADIUS
        contact_data.contact_point_center = contact_data.contact_point_center - normal * (restored_b * 0.5)
        contact_data.contact_distance = contact_data.contact_distance - restored_b

    # 2. Axial shape rolling stabilization (cylinders and cones on discrete surfaces)
    is_discrete_a = is_discrete_shape(type_a)
    is_discrete_b = is_discrete_shape(type_b)
    is_axial_a = type_a == GeoType.CYLINDER or type_a == GeoType.CONE
    is_axial_b = type_b == GeoType.CYLINDER or type_b == GeoType.CONE

    # Only process if we have discrete vs axial configuration
    if (is_discrete_a and is_axial_b) or (is_discrete_b and is_axial_a):
        # Extract the axial shape parameters
        if is_discrete_a and is_axial_b:
            shape_axis = wp.quat_rotate(rot_b, wp.vec3(0.0, 0.0, 1.0))
            shape_radius = shape_b.scale[0]
            shape_half_height = shape_b.scale[1]
            is_cone = type_b == GeoType.CONE
            shape_pos = pos_b_adjusted
            axial_normal = normal
        else:  # is_discrete_b and is_axial_a
            shape_axis = wp.quat_rotate(rot_a, wp.vec3(0.0, 0.0, 1.0))
            shape_radius = shape_a.scale[0]
            shape_half_height = shape_a.scale[1]
            is_cone = type_a == GeoType.CONE
            shape_pos = pos_a_adjusted
            axial_normal = -normal  # Flip normal for shape A

        # Check if shape is in rolling configuration
        axis_normal_dot = wp.abs(wp.dot(shape_axis, axial_normal))

        # Compute threshold based on shape type
        is_rolling = False
        if is_cone:
            # For a cone rolling on its base, the axis makes an angle with the normal
            cone_half_angle = wp.atan2(shape_radius, 2.0 * shape_half_height)
            tolerance_angle = wp.static(2.0 * wp.pi / 180.0)  # 2 degrees
            lower_threshold = wp.sin(cone_half_angle - tolerance_angle)
            upper_threshold = wp.sin(cone_half_angle + tolerance_angle)

            if axis_normal_dot >= lower_threshold and axis_normal_dot <= upper_threshold:
                is_rolling = True
        else:
            # For cylinder: axis should be perpendicular to normal (dot product ≈ 0)
            perpendicular_threshold = wp.static(math.sin(2.0 * math.pi / 180.0))
            if axis_normal_dot <= perpendicular_threshold:
                is_rolling = True

        # If rolling, project contact point onto the projection plane
        if is_rolling:
            projection_plane_normal = wp.normalize(wp.cross(shape_axis, axial_normal))
            point_on_projection_plane = shape_pos

            # Project the contact point
            projected_point = project_point_onto_plane(
                contact_data.contact_point_center, point_on_projection_plane, projection_plane_normal
            )

            # Update the contact with the projected point
            contact_data.contact_point_center = projected_point

    return contact_data


def create_compute_gjk_mpr_contacts(
    writer_func: Any,
    post_process_contact: Any = post_process_axial_on_discrete_contact,
    support_func: Any = None,
    use_precomputed_center: bool = False,
    penetration_refiner: Any = None,
):
    """
    Factory function to create a compute_gjk_mpr_contacts function with a specific writer function.

    Args:
        writer_func: Function to write contact data (signature: (ContactData, writer_data) -> None)
        post_process_contact: Function to post-process contact data
        support_func: Support mapping function (defaults to support_map)
        use_precomputed_center: Whether the geometry data supplies a cached center.
        penetration_refiner: Optional physical-proxy result refinement function.

    Returns:
        A compute_gjk_mpr_contacts function with the writer function baked in
    """
    if support_func is None:
        support_func = support_map

    @wp.func
    def compute_gjk_mpr_contacts(
        shape_a_data: GenericShapeData,
        shape_b_data: GenericShapeData,
        rot_a: wp.quat,
        rot_b: wp.quat,
        pos_a_adjusted: wp.vec3,
        pos_b_adjusted: wp.vec3,
        rigid_gap: float,
        shape_a: int,
        shape_b: int,
        margin_a: float,
        margin_b: float,
        data_provider: Any,
        writer_data: Any,
        sort_sub_key: int = 0,
    ):
        """
        Compute contacts between two shapes using GJK/MPR algorithm and write them.

        Args:
            shape_a_data: Generic shape data for shape A (contains shape_type)
            shape_b_data: Generic shape data for shape B (contains shape_type)
            rot_a: Orientation of shape A
            rot_b: Orientation of shape B
            pos_a_adjusted: Adjusted position of shape A
            pos_b_adjusted: Adjusted position of shape B
            rigid_gap: Contact gap for rigid bodies
            shape_a: Index of shape A
            shape_b: Index of shape B
            margin_a: Per-shape margin offset for shape A (signed distance padding)
            margin_b: Per-shape margin offset for shape B (signed distance padding)
            data_provider: Support-map data provider passed to the configured
                support function. Accelerated providers carry cooked convex
                directional seeds and vertex adjacency.
            writer_data: Data structure for contact writer
            sort_sub_key: Sub-key for deterministic contact sorting (e.g. triangle/edge index)
        """
        radius_eff_a = float(0.0)
        radius_eff_b = float(0.0)

        # Get shape types from shape data
        type_a = shape_a_data.shape_type
        type_b = shape_b_data.shape_type

        # Special treatment for minkowski objects
        if type_a == GeoType.SPHERE or type_a == GeoType.CAPSULE:
            radius_eff_a = shape_a_data.scale[0]
            shape_a_data.scale[0] = MINKOWSKI_CORE_RADIUS

        if type_b == GeoType.SPHERE or type_b == GeoType.CAPSULE:
            radius_eff_b = shape_b_data.scale[0]
            shape_b_data.scale[0] = MINKOWSKI_CORE_RADIUS

        # Pre-pack ContactData template with static information
        contact_template = ContactData()
        contact_template.radius_eff_a = radius_eff_a
        contact_template.radius_eff_b = radius_eff_b
        contact_template.margin_a = margin_a
        contact_template.margin_b = margin_b
        contact_template.shape_a = shape_a
        contact_template.shape_b = shape_b
        contact_template.gap_sum = rigid_gap
        contact_template.sort_sub_key = sort_sub_key

        if wp.static(ENABLE_MULTI_CONTACT):
            wp.static(
                create_solve_convex_multi_contact(
                    support_func,
                    writer_func,
                    post_process_contact,
                    use_precomputed_center,
                    penetration_refiner,
                )
            )(
                shape_a_data,
                shape_b_data,
                rot_a,
                rot_b,
                pos_a_adjusted,
                pos_b_adjusted,
                data_provider,
                rigid_gap + radius_eff_a + radius_eff_b + margin_a + margin_b,
                type_a == GeoType.SPHERE
                or type_b == GeoType.SPHERE
                or type_a == GeoType.ELLIPSOID
                or type_b == GeoType.ELLIPSOID,
                writer_data,
                contact_template,
            )
        else:
            wp.static(
                create_solve_convex_single_contact(
                    support_func,
                    writer_func,
                    post_process_contact,
                    use_precomputed_center,
                    penetration_refiner,
                )
            )(
                shape_a_data,
                shape_b_data,
                rot_a,
                rot_b,
                pos_a_adjusted,
                pos_b_adjusted,
                data_provider,
                rigid_gap + radius_eff_a + radius_eff_b + margin_a + margin_b,
                writer_data,
                contact_template,
            )

    return compute_gjk_mpr_contacts


@wp.func
def compute_tight_aabb_from_support(
    shape_data: GenericShapeData,
    orientation: wp.quat,
    center_pos: wp.vec3,
    data_provider: Any,
) -> tuple[wp.vec3, wp.vec3]:
    """
    Compute tight AABB for a shape using support function.

    Args:
        shape_data: Generic shape data
        orientation: Shape orientation (quaternion)
        center_pos: Center position of the shape
        data_provider: Support map data provider

    Returns:
        Tuple of (aabb_min, aabb_max) in world space
    """
    # Transpose orientation matrix to transform world axes to local space
    # Convert quaternion to 3x3 rotation matrix and transpose (inverse rotation)
    rot_mat = wp.quat_to_matrix(orientation)
    rot_mat_t = wp.transpose(rot_mat)

    # Transform world axes to local space (multiply by transposed rotation = inverse rotation)
    local_x = wp.vec3(rot_mat_t[0, 0], rot_mat_t[1, 0], rot_mat_t[2, 0])
    local_y = wp.vec3(rot_mat_t[0, 1], rot_mat_t[1, 1], rot_mat_t[2, 1])
    local_z = wp.vec3(rot_mat_t[0, 2], rot_mat_t[1, 2], rot_mat_t[2, 2])

    # Compute AABB extents by evaluating support function in local space
    # Dot products are done in local space to avoid expensive rotations

    min_x = float(0.0)
    max_x = float(0.0)
    min_y = float(0.0)
    max_y = float(0.0)
    min_z = float(0.0)
    max_z = float(0.0)

    if shape_data.shape_type == GeoType.CONVEX_MESH:
        # Single-pass AABB: iterate over vertices once, project onto all 3 axes.
        # This replaces 6 separate support_map calls (each iterating all vertices)
        # with 1 pass that computes min/max projections simultaneously.
        mesh_ptr = unpack_mesh_ptr(shape_data.auxiliary)
        mesh = wp.mesh_get(mesh_ptr)
        mesh_scale = shape_data.scale
        num_verts = mesh.points.shape[0]

        # Pre-scale axes: dot(local_axis, scale*v) == dot(scale*local_axis, v)
        scaled_x = wp.cw_mul(local_x, mesh_scale)
        scaled_y = wp.cw_mul(local_y, mesh_scale)
        scaled_z = wp.cw_mul(local_z, mesh_scale)

        min_x = float(1.0e10)
        max_x = float(-1.0e10)
        min_y = float(1.0e10)
        max_y = float(-1.0e10)
        min_z = float(1.0e10)
        max_z = float(-1.0e10)

        for i in range(num_verts):
            p = mesh.points[i]
            vx = wp.dot(p, scaled_x)
            vy = wp.dot(p, scaled_y)
            vz = wp.dot(p, scaled_z)
            min_x = wp.min(min_x, vx)
            max_x = wp.max(max_x, vx)
            min_y = wp.min(min_y, vy)
            max_y = wp.max(max_y, vy)
            min_z = wp.min(min_z, vz)
            max_z = wp.max(max_z, vz)
    else:
        # Generic path: 6 support evaluations for other shape types (all O(1))
        support_point = support_map(shape_data, local_x, data_provider)
        max_x = wp.dot(local_x, support_point)

        support_point = support_map(shape_data, local_y, data_provider)
        max_y = wp.dot(local_y, support_point)

        support_point = support_map(shape_data, local_z, data_provider)
        max_z = wp.dot(local_z, support_point)

        support_point = support_map(shape_data, -local_x, data_provider)
        min_x = wp.dot(local_x, support_point)

        support_point = support_map(shape_data, -local_y, data_provider)
        min_y = wp.dot(local_y, support_point)

        support_point = support_map(shape_data, -local_z, data_provider)
        min_z = wp.dot(local_z, support_point)

    # AABB in world space (add world position to extents)
    aabb_min = wp.vec3(min_x, min_y, min_z) + center_pos
    aabb_max = wp.vec3(max_x, max_y, max_z) + center_pos

    return aabb_min, aabb_max


@wp.func
def compute_bounding_sphere_from_aabb(aabb_lower: wp.vec3, aabb_upper: wp.vec3) -> tuple[wp.vec3, float]:
    """
    Compute a bounding sphere from an AABB.

    Returns:
        Tuple of (center, radius) where center is the AABB center and radius is half the diagonal.
    """
    center = 0.5 * (aabb_lower + aabb_upper)
    half_extents = 0.5 * (aabb_upper - aabb_lower)
    radius = wp.length(half_extents)
    return center, radius


@wp.func
def convert_infinite_plane_to_cube(
    shape_data: GenericShapeData,
    plane_rotation: wp.quat,
    plane_position: wp.vec3,
    other_position: wp.vec3,
    other_radius: float,
) -> tuple[GenericShapeData, wp.vec3]:
    """
    Convert an infinite plane into a cube proxy for GJK/MPR collision detection.

    Since GJK/MPR cannot handle infinite planes, we create a finite cube where:
    - The cube is positioned with its top face at the plane surface
    - The cube's lateral dimensions are sized based on the other object's bounding sphere
    - The cube extends only 'downward' from the plane (half-space in -Z direction in plane's local frame)

    Args:
        shape_data: The plane's shape data (should have shape_type == GeoType.PLANE)
        plane_rotation: The plane's orientation (plane normal is along local +Z)
        plane_position: The plane's position in world space
        other_position: The other object's position in world space
        other_radius: Bounding sphere radius of the colliding object

    Returns:
        Tuple of (modified_shape_data, adjusted_position):
        - modified_shape_data: GenericShapeData configured as a BOX
        - adjusted_position: The cube's center position (centered on other object projected to plane)
    """
    result = GenericShapeData()
    result.shape_type = GeoType.BOX

    # Size the cube based on the other object's bounding sphere radius
    # Make it large enough to always contain potential contact points
    # The lateral dimensions (x, y) should be at least 2x the radius to ensure coverage
    lateral_size = other_radius * 10.0

    # The depth (z) should be large enough to encompass the potential collision region
    # Half-space behavior: cube extends only below the plane surface (negative Z)
    depth = other_radius * 10.0

    # Set the box half-extents
    # x, y: lateral coverage (parallel to plane)
    # z: depth perpendicular to plane
    result.scale = wp.vec3(lateral_size, lateral_size, depth)
    result.auxiliary = wp.vec3(0.0, 0.0, 0.0)
    result.center = wp.vec3(0.0, 0.0, 0.0)

    # Position the cube center at the plane surface, directly under/over the other object
    # Project the other object's position onto the plane
    plane_normal = wp.quat_rotate(plane_rotation, wp.vec3(0.0, 0.0, 1.0))
    to_other = other_position - plane_position
    distance_along_normal = wp.dot(to_other, plane_normal)

    # Point on plane surface closest to the other object
    plane_surface_point = other_position - plane_normal * distance_along_normal

    # Position cube center slightly below the plane surface so the top face is at the surface
    # Since the cube has half-extent 'depth', its top face is at center + depth*normal
    # We want: center + depth*normal = plane_surface, so center = plane_surface - depth*normal
    adjusted_position = plane_surface_point - plane_normal * depth

    return result, adjusted_position


@wp.func
def check_infinite_plane_bsphere_overlap(
    shape_data_a: GenericShapeData,
    shape_data_b: GenericShapeData,
    pos_a: wp.vec3,
    pos_b: wp.vec3,
    quat_a: wp.quat,
    quat_b: wp.quat,
    bsphere_center_a: wp.vec3,
    bsphere_center_b: wp.vec3,
    bsphere_radius_a: float,
    bsphere_radius_b: float,
) -> bool:
    """
    Check if an infinite plane overlaps with another shape's bounding sphere.
    Treats the plane as a half-space: objects on or below the plane (negative side of the normal)
    are considered to overlap and will generate contacts.
    Returns True if they overlap, False otherwise.
    Uses data already extracted by extract_shape_data.
    """
    type_a = shape_data_a.shape_type
    type_b = shape_data_b.shape_type
    scale_a = shape_data_a.scale
    scale_b = shape_data_b.scale

    # Check if either shape is an infinite plane
    is_infinite_plane_a = (type_a == GeoType.PLANE) and (scale_a[0] == 0.0 and scale_a[1] == 0.0)
    is_infinite_plane_b = (type_b == GeoType.PLANE) and (scale_b[0] == 0.0 and scale_b[1] == 0.0)

    # If neither is an infinite plane, return True (no culling)
    if not (is_infinite_plane_a or is_infinite_plane_b):
        return True

    # Determine which is the plane and which is the other shape
    if is_infinite_plane_a:
        plane_pos = pos_a
        plane_quat = quat_a
        other_center = bsphere_center_b
        other_radius = bsphere_radius_b
    else:
        plane_pos = pos_b
        plane_quat = quat_b
        other_center = bsphere_center_a
        other_radius = bsphere_radius_a

    # Compute plane normal (plane's local +Z axis in world space)
    plane_normal = wp.quat_rotate(plane_quat, wp.vec3(0.0, 0.0, 1.0))

    # Distance from sphere center to plane (positive = above plane, negative = below plane)
    center_dist = wp.dot(other_center - plane_pos, plane_normal)

    # Treat plane as a half-space: objects on or below the plane (negative side) generate contacts
    # Remove absolute value to only check penetration side
    return center_dist <= other_radius


def create_find_contacts(writer_func: Any, support_func: Any = None, post_process_contact: Any = None):
    """
    Factory function to create a find_contacts function with a specific writer function.

    The generated function uses precomputed centers. Callers must populate
    :attr:`GenericShapeData.center` for every ``CONVEX_MESH`` shape before
    invoking it.

    Args:
        writer_func: Function to write contact data (signature: (ContactData, writer_data) -> None)
        support_func: Support mapping function (defaults to support_map)
        post_process_contact: Post-processing function (defaults to post_process_axial_on_discrete_contact)

    Returns:
        A find_contacts function with the writer function baked in
    """
    if support_func is None:
        support_func = support_map
    if post_process_contact is None:
        post_process_contact = post_process_axial_on_discrete_contact

    plane_query = create_plane_convex_query(support_func)
    # Keep the full support-map kernel's instruction footprint unchanged.
    use_plane_convex_query = support_func in (support_map_lean, support_map_lean_accelerated)
    write_query = create_write_convex_query_result(
        support_func, writer_func, post_process_contact, use_precomputed_center=True
    )

    @wp.func
    def find_contacts(
        pos_a: wp.vec3,
        pos_b: wp.vec3,
        quat_a: wp.quat,
        quat_b: wp.quat,
        shape_data_a: GenericShapeData,
        shape_data_b: GenericShapeData,
        is_infinite_plane_a: bool,
        is_infinite_plane_b: bool,
        bsphere_radius_a: float,
        bsphere_radius_b: float,
        rigid_gap: float,
        shape_a: int,
        shape_b: int,
        margin_a: float,
        margin_b: float,
        data_provider: Any,
        writer_data: Any,
    ):
        """
        Find contacts between two shapes using GJK/MPR algorithm and write them using the writer function.

        Args:
            pos_a: Position of shape A in world space
            pos_b: Position of shape B in world space
            quat_a: Orientation of shape A
            quat_b: Orientation of shape B
            shape_data_a: Generic shape data for shape A (contains shape_type)
            shape_data_b: Generic shape data for shape B (contains shape_type)
            is_infinite_plane_a: Whether shape A is an infinite plane
            is_infinite_plane_b: Whether shape B is an infinite plane
            bsphere_radius_a: Bounding sphere radius of shape A
            bsphere_radius_b: Bounding sphere radius of shape B
            rigid_gap: Contact gap for rigid bodies
            shape_a: Index of shape A
            shape_b: Index of shape B
            margin_a: Per-shape margin offset for shape A (signed distance padding)
            margin_b: Per-shape margin offset for shape B (signed distance padding)
            data_provider: Support-map data provider passed to the configured
                support function. Accelerated providers carry cooked convex
                directional seeds and vertex adjacency.
            writer_data: Data structure for contact writer
        """
        if writer_data.contact_count[0] >= writer_data.contact_max:
            return

        # Convert infinite planes to cube proxies for GJK/MPR compatibility
        # Use the OTHER object's radius to properly size the cube
        # Only convert if it's an infinite plane (finite planes can be handled normally)
        pos_a_adjusted = pos_a
        if is_infinite_plane_a:
            # Position the cube based on the OTHER object's position (pos_b)
            # Note: convert_infinite_plane_to_cube modifies shape_data_a.shape_type to BOX
            shape_data_a, pos_a_adjusted = convert_infinite_plane_to_cube(
                shape_data_a, quat_a, pos_a, pos_b, bsphere_radius_b + rigid_gap
            )

            if wp.static(use_plane_convex_query):
                if shape_data_b.shape_type == GeoType.CONVEX_MESH:
                    # An infinite plane has a known normal; only the hull support point is needed.
                    result = wp.static(plane_query)(
                        shape_data_b, quat_a, quat_b, pos_a_adjusted, pos_b, pos_a, data_provider
                    )
                    if result.signed_distance <= rigid_gap + margin_a + margin_b:
                        contact = ContactData()
                        contact.shape_a = shape_a
                        contact.shape_b = shape_b
                        contact.margin_a = margin_a
                        contact.margin_b = margin_b
                        contact.gap_sum = rigid_gap
                        wp.static(write_query)(
                            shape_data_a,
                            shape_data_b,
                            quat_a,
                            quat_b,
                            pos_a_adjusted,
                            pos_b,
                            wp.quat_inverse(quat_a) * quat_b,
                            wp.quat_rotate_inv(quat_a, pos_b - pos_a_adjusted),
                            result,
                            data_provider,
                            wp.static(not ENABLE_MULTI_CONTACT),
                            writer_data,
                            contact,
                        )
                    return

        pos_b_adjusted = pos_b
        if is_infinite_plane_b:
            # Position the cube based on the OTHER object's position (pos_a)
            # Note: convert_infinite_plane_to_cube modifies shape_data_b.shape_type to BOX
            shape_data_b, pos_b_adjusted = convert_infinite_plane_to_cube(
                shape_data_b, quat_b, pos_b, pos_a, bsphere_radius_a + rigid_gap
            )

        # Compute and write contacts using GJK/MPR
        wp.static(
            create_compute_gjk_mpr_contacts(
                writer_func,
                post_process_contact=post_process_contact,
                support_func=support_func,
                use_precomputed_center=True,
            )
        )(
            shape_data_a,
            shape_data_b,
            quat_a,
            quat_b,
            pos_a_adjusted,
            pos_b_adjusted,
            rigid_gap,
            shape_a,
            shape_b,
            margin_a,
            margin_b,
            data_provider,
            writer_data,
        )

    return find_contacts


@wp.func
def aabb_to_unscaled(
    aabb_lower: wp.vec3,
    aabb_upper: wp.vec3,
    scale: wp.vec3,
) -> tuple[wp.vec3, wp.vec3, wp.vec3]:
    """Convert an axis-aligned bounding box from scaled local space to unscaled local space.

    Given an AABB ``[aabb_lower, aabb_upper]`` expressed in a frame where geometry has been
    pre-multiplied component-wise by ``scale``, return the equivalent AABB in the unscaled
    frame (i.e. divided component-wise). Negative scale components flip the axis, so per-axis
    min/max are swapped to keep ``lower <= upper``. Zero/near-zero components are guarded with
    a small epsilon, but in practice ``scale`` should be non-zero whenever this is called.

    Returns:
        The unscaled lower bounds, unscaled upper bounds, and component-wise
        inverse scale. Zero or near-zero scale components use the epsilon-guarded
        reciprocal applied by this function.
    """
    eps = float(1.0e-12)
    inv_x = 1.0 / wp.where(wp.abs(scale[0]) > eps, scale[0], wp.where(scale[0] >= 0.0, eps, -eps))
    inv_y = 1.0 / wp.where(wp.abs(scale[1]) > eps, scale[1], wp.where(scale[1] >= 0.0, eps, -eps))
    inv_z = 1.0 / wp.where(wp.abs(scale[2]) > eps, scale[2], wp.where(scale[2] >= 0.0, eps, -eps))

    lx0 = aabb_lower[0] * inv_x
    lx1 = aabb_upper[0] * inv_x
    ly0 = aabb_lower[1] * inv_y
    ly1 = aabb_upper[1] * inv_y
    lz0 = aabb_lower[2] * inv_z
    lz1 = aabb_upper[2] * inv_z

    out_lower = wp.vec3(wp.min(lx0, lx1), wp.min(ly0, ly1), wp.min(lz0, lz1))
    out_upper = wp.vec3(wp.max(lx0, lx1), wp.max(ly0, ly1), wp.max(lz0, lz1))
    return out_lower, out_upper, wp.vec3(inv_x, inv_y, inv_z)


@wp.func
def transform_normal_with_scale(
    transform: wp.transform,
    scale: wp.vec3,
    normal_local: wp.vec3,
) -> wp.vec3:
    """Transform a unit normal from a (translated, rotated, component-wise scaled) local frame
    to world space.

    Under a non-uniform component-wise scale ``S = diag(scale)``, surface normals do **not**
    transform like vectors: the correct rule is ``n_world ∝ R · S^{-T} · n_local`` which, for a
    diagonal scale, reduces to ``R · (n_local / scale)``. The translation component of
    ``transform`` is irrelevant for normals. The returned normal is normalized; if the scaled
    normal is degenerate (zero length), the rotation-only transform of ``normal_local`` is
    returned as a fallback.

    This is the analog of ``wp.transform_vector`` for normals when the local frame includes a
    non-uniform scale (e.g. a triangle mesh shape with ``shape_data.scale = (sx, sy, sz)``).
    """
    eps = float(1.0e-12)
    sx = wp.where(wp.abs(scale[0]) > eps, scale[0], wp.where(scale[0] >= 0.0, eps, -eps))
    sy = wp.where(wp.abs(scale[1]) > eps, scale[1], wp.where(scale[1] >= 0.0, eps, -eps))
    sz = wp.where(wp.abs(scale[2]) > eps, scale[2], wp.where(scale[2] >= 0.0, eps, -eps))

    n_scaled = wp.vec3(normal_local[0] / sx, normal_local[1] / sy, normal_local[2] / sz)
    len_n = wp.length(n_scaled)
    if len_n > eps:
        n_scaled = n_scaled / len_n
    else:
        # Degenerate (e.g. a normal aligned with an axis collapsed to zero scale): fall
        # back to rotating the unscaled local normal so the result is still well-defined.
        n_scaled = normal_local

    return wp.transform_vector(transform, n_scaled)


@wp.func
def convex_mesh_interior_point(mesh_id: wp.handle, scale: wp.vec3) -> wp.vec3:
    """Return the scaled volume centroid of a convex hull, which lies inside it.

    Unlike the vertex mean, the centroid does not depend on how densely each region
    of the hull is tessellated. Degenerate hulls fall back to the vertex mean.
    """
    hull = wp.mesh_get(mesh_id)
    num_verts = hull.points.shape[0]
    mean = wp.vec3(0.0, 0.0, 0.0)
    for i in range(num_verts):
        mean += hull.points[i]
    mean = mean / float(wp.max(num_verts, 1))
    # Fan the faces from the interior vertex mean into tetrahedra.
    volume = float(0.0)
    weighted = wp.vec3(0.0, 0.0, 0.0)
    for tri in range(hull.indices.shape[0] // 3):
        a = hull.points[hull.indices[3 * tri + 0]] - mean
        b = hull.points[hull.indices[3 * tri + 1]] - mean
        c = hull.points[hull.indices[3 * tri + 2]] - mean
        tet = wp.abs(wp.dot(a, wp.cross(b, c)))
        volume += tet
        weighted += tet * (a + b + c)
    center = mean
    if volume > 0.0:
        center = mean + weighted / (4.0 * volume)
    return wp.cw_mul(center, scale)


@wp.func
def _query_aabb_to_bvh(
    lower: wp.vec3,
    upper: wp.vec3,
    X_mesh_shape: wp.transform,
    mesh_data: wp.vec4,
    contact_threshold: float,
    center: wp.vec3,
) -> tuple[wp.vec3, wp.vec3, wp.vec3]:
    """Convert scaled mesh-local query bounds to the unscaled mesh-BVH frame.

    Pads the bounds by the world-space contact threshold and maps the shape's
    interior point ``center`` into the same frame for back-face culling. Both
    midphase bound builders use this so their query boxes stay identical.
    """
    mesh_scale = wp.vec3(mesh_data[0], mesh_data[1], mesh_data[2])
    lower_bvh, upper_bvh, inv_scale = aabb_to_unscaled(lower, upper, mesh_scale)
    margin_vec = wp.vec3(
        contact_threshold / wp.max(wp.abs(mesh_scale[0]), 1.0e-12),
        contact_threshold / wp.max(wp.abs(mesh_scale[1]), 1.0e-12),
        contact_threshold / wp.max(wp.abs(mesh_scale[2]), 1.0e-12),
    )
    # Cull against an interior point. A hull's origin and AABB center can
    # both lie outside it, which discards triangles touching the hull.
    center_in_bvh = wp.cw_mul(wp.transform_point(X_mesh_shape, center), inv_scale)
    return lower_bvh - margin_vec, upper_bvh + margin_vec, center_in_bvh


@wp.func
def _compute_mesh_vs_convex_query_aabb(
    mesh_shape: int,
    non_mesh_shape: int,
    X_mesh_ws: wp.transform,
    X_ws: wp.transform,
    shape_type: wp.array[int],
    shape_data: wp.array[wp.vec4],
    shape_source_ptr: wp.array[wp.handle],
    contact_threshold: float,
    non_mesh_center: wp.vec3,
) -> tuple[wp.vec3, wp.vec3, wp.vec3]:
    """Compute unscaled mesh-BVH bounds for a convex shape."""
    X_mesh_sw = wp.transform_inverse(X_mesh_ws)
    X_mesh_shape = wp.transform_multiply(X_mesh_sw, X_ws)
    pos_in_mesh = wp.transform_get_translation(X_mesh_shape)
    orientation_in_mesh = wp.transform_get_rotation(X_mesh_shape)

    geo_type = shape_type[non_mesh_shape]
    data_vec4 = shape_data[non_mesh_shape]
    scale = wp.vec3(data_vec4[0], data_vec4[1], data_vec4[2])

    generic_shape_data = GenericShapeData()
    generic_shape_data.shape_type = geo_type
    generic_shape_data.scale = scale
    generic_shape_data.auxiliary = wp.vec3(0.0, 0.0, 0.0)
    generic_shape_data.center = wp.vec3(0.0, 0.0, 0.0)
    if geo_type == GeoType.CONVEX_MESH:
        generic_shape_data.auxiliary = pack_mesh_ptr(shape_source_ptr[non_mesh_shape])

    data_provider = SupportMapDataProvider()
    # Support bounds use the scaled mesh-local frame.
    aabb_lower, aabb_upper = compute_tight_aabb_from_support(
        generic_shape_data, orientation_in_mesh, pos_in_mesh, data_provider
    )

    return _query_aabb_to_bvh(
        aabb_lower, aabb_upper, X_mesh_shape, shape_data[mesh_shape], contact_threshold, non_mesh_center
    )


@wp.func
def _mesh_triangle_is_front_facing_local(
    mesh_id: wp.handle,
    mesh_scale: wp.vec3,
    X_mesh_ws: wp.transform,
    center_in_bvh: wp.vec3,
    tri_idx: int,
) -> bool:
    """Check triangle winding against a point in unscaled mesh-local space.

    A triangle without area has no winding and faces every point: the narrow
    phase treats it as two-sided, and the sign of its rounding-noise normal
    must not decide here whether it gets there. Whether it has area is
    decided on the triangle the narrow phase gets, scaled and placed in the
    world by the same routine, so that both see the same edges.
    """
    triangle, _origin = get_triangle_shape_from_mesh(mesh_id, mesh_scale, X_mesh_ws, tri_idx)
    if not _triangle_has_area(triangle.scale, triangle.auxiliary, wp.cross(triangle.scale, triangle.auxiliary)):
        return True

    mesh = wp.mesh_get(mesh_id)
    idx0 = mesh.indices[tri_idx * 3 + 0]
    idx1 = mesh.indices[tri_idx * 3 + 1]
    idx2 = mesh.indices[tri_idx * 3 + 2]

    v0 = mesh.points[idx0]
    v1 = mesh.points[idx1]
    v2 = mesh.points[idx2]
    face_normal = wp.cross(v1 - v0, v2 - v0)
    center_dist = wp.dot(face_normal, center_in_bvh - v0)
    return not (center_dist < 0.0)


@wp.func
def _compute_mesh_vs_hull_query_aabb_tiled(
    mesh_shape: int,
    hull_shape: int,
    X_mesh_ws: wp.transform,
    X_ws: wp.transform,
    shape_data: wp.array[wp.vec4],
    shape_source_ptr: wp.array[wp.handle],
    contact_threshold: float,
    hull_center: wp.vec3,
    lane: int,
) -> tuple[wp.vec3, wp.vec3, wp.vec3]:
    """Compute :func:`_compute_mesh_vs_convex_query_aabb` bounds for a hull with all block threads.

    Every thread of the block must call this for the same pair. Min and max
    reductions are order independent, so the bounds match the serial scan.
    """
    X_mesh_shape = wp.transform_multiply(wp.transform_inverse(X_mesh_ws), X_ws)
    pos_in_mesh = wp.transform_get_translation(X_mesh_shape)
    rot_mat_t = wp.transpose(wp.quat_to_matrix(wp.transform_get_rotation(X_mesh_shape)))
    data_vec4 = shape_data[hull_shape]
    scale = wp.vec3(data_vec4[0], data_vec4[1], data_vec4[2])
    # Pre-scale axes: dot(local_axis, scale*v) == dot(scale*local_axis, v)
    scaled_x = wp.cw_mul(wp.vec3(rot_mat_t[0, 0], rot_mat_t[1, 0], rot_mat_t[2, 0]), scale)
    scaled_y = wp.cw_mul(wp.vec3(rot_mat_t[0, 1], rot_mat_t[1, 1], rot_mat_t[2, 1]), scale)
    scaled_z = wp.cw_mul(wp.vec3(rot_mat_t[0, 2], rot_mat_t[1, 2], rot_mat_t[2, 2]), scale)
    mesh = wp.mesh_get(shape_source_ptr[hull_shape])
    lower = wp.vec3(1.0e10)
    upper = wp.vec3(-1.0e10)
    for i in range(lane, mesh.points.shape[0], wp.block_dim()):
        p = mesh.points[i]
        projection = wp.vec3(wp.dot(p, scaled_x), wp.dot(p, scaled_y), wp.dot(p, scaled_z))
        lower = wp.min(lower, projection)
        upper = wp.max(upper, projection)
    lower = wp.tile_reduce(wp.min, wp.tile(lower, preserve_type=True))[0] + pos_in_mesh
    upper = wp.tile_reduce(wp.max, wp.tile(upper, preserve_type=True))[0] + pos_in_mesh

    return _query_aabb_to_bvh(lower, upper, X_mesh_shape, shape_data[mesh_shape], contact_threshold, hull_center)


@wp.func
def mesh_vs_convex_midphase(
    idx_in_thread_block: int,
    mesh_shape: int,
    non_mesh_shape: int,
    X_mesh_ws: wp.transform,
    X_ws: wp.transform,
    mesh_id: wp.handle,
    shape_type: wp.array[int],
    shape_data: wp.array[wp.vec4],
    shape_source_ptr: wp.array[wp.handle],
    contact_threshold: float,
    non_mesh_center: wp.vec3,
    triangle_pairs: wp.array[wp.vec3i],
    triangle_pairs_count: wp.array[int],
):
    """
    Perform mesh vs convex shape midphase collision detection.

    This function finds all mesh triangles that overlap with the convex shape's AABB
    by querying the mesh BVH. The results are output as triangle pairs for further
    narrow-phase collision detection.

    Args:
        idx_in_thread_block: Lane index within the mesh-query thread block
        mesh_shape: Index of the mesh shape
        non_mesh_shape: Index of the non-mesh (convex) shape
        X_mesh_ws: Mesh world-space transform
        X_ws: Non-mesh shape world-space transform
        mesh_id: Warp mesh ID for the mesh shape
        shape_type: Array of shape types
        shape_data: Array of shape data (vec4: scale.xyz, margin.w)
        shape_source_ptr: Per-shape geometry source IDs, including convex mesh IDs
        contact_threshold: Contact candidate distance [m], including margin and gap
        non_mesh_center: Interior point of the convex shape in its scaled local frame [m]
        triangle_pairs: Output array for triangle pairs (mesh_shape, non_mesh_shape, tri_index)
        triangle_pairs_count: Counter for triangle pairs
    """
    aabb_lower = wp.vec3(0.0)
    aabb_upper = wp.vec3(0.0)
    center_in_bvh = wp.vec3(0.0)
    if shape_type[non_mesh_shape] == GeoType.CONVEX_MESH:
        # A hull's bounds scan every vertex; split that scan across the block.
        aabb_lower, aabb_upper, center_in_bvh = _compute_mesh_vs_hull_query_aabb_tiled(
            mesh_shape,
            non_mesh_shape,
            X_mesh_ws,
            X_ws,
            shape_data,
            shape_source_ptr,
            contact_threshold,
            non_mesh_center,
            idx_in_thread_block,
        )
    else:
        # All lanes query the same pair, so compute the bounds once per block.
        if idx_in_thread_block == 0:
            aabb_lower, aabb_upper, center_in_bvh = _compute_mesh_vs_convex_query_aabb(
                mesh_shape,
                non_mesh_shape,
                X_mesh_ws,
                X_ws,
                shape_type,
                shape_data,
                shape_source_ptr,
                contact_threshold,
                non_mesh_center,
            )
        bounds = wp.mat33(
            aabb_lower[0],
            aabb_lower[1],
            aabb_lower[2],
            aabb_upper[0],
            aabb_upper[1],
            aabb_upper[2],
            center_in_bvh[0],
            center_in_bvh[1],
            center_in_bvh[2],
        )
        bounds_tile = wp.tile_zeros(shape=(1,), dtype=wp.mat33, storage="shared")
        wp.tile_scatter_masked(bounds_tile, 0, bounds, idx_in_thread_block == 0)
        bounds = wp.tile_extract(bounds_tile, 0)
        aabb_lower = wp.vec3(bounds[0, 0], bounds[0, 1], bounds[0, 2])
        aabb_upper = wp.vec3(bounds[1, 0], bounds[1, 1], bounds[1, 2])
        center_in_bvh = wp.vec3(bounds[2, 0], bounds[2, 1], bounds[2, 2])

    # Query mesh BVH for overlapping triangles in mesh local space using tiled version
    query = wp.tile_mesh_query_aabb(mesh_id, aabb_lower, aabb_upper)
    mesh_data = shape_data[mesh_shape]
    mesh_scale = wp.vec3(mesh_data[0], mesh_data[1], mesh_data[2])

    while wp.tile_query_valid(query):
        result_tile = wp.tile_mesh_query_aabb_next(query)
        tri_index = wp.untile(result_tile)
        if tri_index >= 0 and not _mesh_triangle_is_front_facing_local(
            mesh_id, mesh_scale, X_mesh_ws, center_in_bvh, tri_index
        ):
            tri_index = -1

        # Pair order is unconstrained; append without a block-wide scan and broadcast.
        if tri_index >= 0:
            out_idx = wp.atomic_add(triangle_pairs_count, 0, 1)
            if out_idx < triangle_pairs.shape[0]:
                triangle_pairs[out_idx] = wp.vec3i(mesh_shape, non_mesh_shape, tri_index)


@wp.func
def _mesh_reaches_below(
    mesh_id: wp.handle,
    mesh_scale: wp.vec3,
    mesh_aabb_lower: wp.vec3,
    mesh_aabb_upper: wp.vec3,
    normal: wp.vec3,
    level: float,
) -> bool:
    """Check whether a mesh has a vertex with ``dot(normal, p) <= level`` in its scaled local frame.

    The answer does not depend on the frame the mesh was authored in. A mesh
    whose bounds stay above the level is answered from the bounds. Otherwise
    the mesh's BVH is asked for a point farther than the level from a point
    256 bounding radii above it: every vertex below the level is that far,
    and the BVH skips each subtree that is nearer, so the cost does not grow
    with the number of triangles above the level. From that distance the
    level is curved by less than 1/500 of the bounding radius across the
    mesh; a vertex that close above the level, or within the float32 spacing
    of the distances, counts as reaching it.

    The BVH query skips faces that are slivers as authored, so a vertex that
    lies only on such faces is not seen; a face without area is no surface. A
    strongly non-uniform scale can turn authored slivers into real triangles,
    which must not be missed: such a mesh counts as reaching every level.
    """
    lowest = float(1.0e30)
    for corner in range(8):
        lowest = wp.min(
            lowest,
            wp.dot(
                normal,
                wp.vec3(
                    wp.where((corner & 1) != 0, mesh_aabb_upper[0], mesh_aabb_lower[0]),
                    wp.where((corner & 2) != 0, mesh_aabb_upper[1], mesh_aabb_lower[1]),
                    wp.where((corner & 4) != 0, mesh_aabb_upper[2], mesh_aabb_lower[2]),
                ),
            ),
        )
    if lowest > level:
        return False
    stretch = wp.abs(mesh_scale)
    if wp.max(stretch) > 4.0 * wp.min(stretch):
        return True
    # The same plane for unscaled vertices: dot(axis, v) <= height.
    unscaled = wp.cw_mul(normal, mesh_scale)
    length = wp.length(unscaled)
    if length == 0.0:
        return True
    axis = unscaled / length
    first = wp.cw_div(mesh_aabb_lower, mesh_scale)
    second = wp.cw_div(mesh_aabb_upper, mesh_scale)
    center = 0.5 * (first + second)
    radius = 0.5 * wp.length(second - first)
    height = level / length - wp.dot(axis, center)
    if height >= radius:
        return True
    distance = 256.0 * radius
    origin = center + distance * axis
    tolerance = 1.0e-5 * distance + 2.0e-6 * (wp.length(origin) + wp.length(center))
    query = wp.mesh_query_furthest_point_no_sign(mesh_id, origin, wp.max(distance - height - tolerance, 0.0))
    return query.result


@wp.func
def _mesh_is_hit(mesh_id: wp.handle, mesh_scale: wp.vec3, start: wp.vec3, direction: wp.vec3) -> bool:
    """Check whether a ray, given in the mesh's scaled local frame, hits the mesh."""
    if mesh_scale[0] == 0.0 or mesh_scale[1] == 0.0 or mesh_scale[2] == 0.0:
        return True
    unscaled = wp.cw_div(direction, mesh_scale)
    length = wp.length(unscaled)
    if length == 0.0:
        return True
    query = wp.mesh_query_ray(mesh_id, wp.cw_div(start, mesh_scale), unscaled / length, 1.0e10)
    return query.result


@wp.func
def mesh_triangle_leaves_box_with_mesh(
    triangle: GenericShapeData,
    orientation_a: wp.quat,
    position_a: wp.vec3,
    box: GenericShapeData,
    orientation_b: wp.quat,
    position_b: wp.vec3,
    mesh_id: wp.handle,
    mesh_scale: wp.vec3,
    X_mesh_ws: wp.transform,
    mesh_aabb_lower: wp.vec3,
    mesh_aabb_upper: wp.vec3,
) -> bool:
    """Check whether a mesh triangle leaves a box the way its mesh does, not by its front side.

    A one-sided triangle must not push the box behind it. A triangle that
    looks at the box face it would leave through with the least travel
    therefore leaves some other way: across the box, when sliding along its
    plane is longer. Back-face culling by the box's center cannot rule this
    out for a wide box, whose center can lie in front of the plane of a small,
    slightly tilted triangle far to its side although the box reaches much
    further behind that triangle than in front of it.

    When the mesh is a part pressed into that face, the caller resolves the
    triangle from its other side, along the way its mesh leaves. That takes
    all of the following:

    - The whole mesh lies closer to the face than the triangle's exit is
      long. Moving the mesh out through the face then separates the pair
      with less travel, and the triangle's own contact is deeper than the
      pair's penetration. A ground under a thin box reaches deeper, and so
      does a closed mesh that the box has sunk into by less than the mesh is
      thick.
    - No part of the mesh reaches past the box's other faces. A mesh that
      does is something the box lies on or across, like a ground patch
      under one end of a thin box, not a part pressed into this face.
    - The mesh does not lie behind the box's center along the triangle's
      normal. There the box is in front of the mesh itself, not only of the
      triangle's plane.

    Every other mesh keeps its one-sided triangles.

    The triangle's exit is the one the box-triangle depth certificate reports,
    from the same relative frame, so a triangle that can slide out of the
    nearest face keeps its contact and both always agree. The mesh's reach is
    measured on its vertices in the box frame, so it does not depend on the
    frame the mesh was authored in.

    Args:
        triangle: Triangle shape data, with its vertices relative to ``position_a``.
        orientation_a: Triangle frame orientation.
        position_a: Triangle frame position [m].
        box: Box shape data.
        orientation_b: Box orientation.
        position_b: Box position [m].
        mesh_id: Warp mesh ID of the triangle's mesh.
        mesh_scale: Scale of the mesh.
        X_mesh_ws: Mesh world-space transform.
        mesh_aabb_lower: Lower bound of the mesh in its scaled local frame [m].
        mesh_aabb_upper: Upper bound of the mesh in its scaled local frame [m].

    Returns:
        ``True`` if the triangle reaches into the box, looks at the face it
        is nearest to leaving through, no vertex of its mesh lies as deep
        below that face as the triangle's one-sided penetration depth or
        past another face of the box, and the mesh does not lie behind the
        box's center along the triangle's normal.
    """
    # The triangle in the box frame, as the depth certificate computes it.
    rotation = wp.quat_inverse(orientation_a) * orientation_b
    position = wp.quat_rotate_inv(orientation_a, position_b - position_a)
    p0 = wp.quat_rotate_inv(rotation, -position)
    p1 = wp.quat_rotate_inv(rotation, triangle.scale - position)
    p2 = wp.quat_rotate_inv(rotation, triangle.auxiliary - position)
    half = box.scale
    lower = wp.min(p0, wp.min(p1, p2))
    upper = wp.max(p0, wp.max(p1, p2))
    if (
        lower[0] >= half[0]
        or lower[1] >= half[1]
        or lower[2] >= half[2]
        or upper[0] <= -half[0]
        or upper[1] <= -half[1]
        or upper[2] <= -half[2]
    ):
        # A candidate within the contact gap that does not reach into the box.
        return False

    # The nearest way out through a face.
    travel = float(1.0e30)
    outward = wp.vec3(0.0)
    for i in range(3):
        if half[i] - lower[i] < travel:
            travel = half[i] - lower[i]
            outward = wp.vec3(0.0)
            outward[i] = 1.0
        if half[i] + upper[i] < travel:
            travel = half[i] + upper[i]
            outward = wp.vec3(0.0)
            outward[i] = -1.0
    area = wp.cross(p1 - p0, p2 - p0)
    if wp.dot(area, outward) <= 0.0:
        # The triangle does not look at that way out, so it may take it.
        return False

    # The triangle is read from world coordinates and the mesh from its local
    # frame, so the two depths differ by the float32 spacing of the box's
    # extent and of the world positions.
    slack = 1.0e-5 + 1.0e-6 * (wp.max(half) + wp.max(wp.abs(position_a)) + wp.max(wp.abs(position_b)))
    depth, _direction = _box_triangle_depth(half, p0, p1, p2, True)
    if depth <= travel + slack:
        return False
    # The plane ``depth`` below the nearest face, in the mesh's scaled local frame.
    X_box_mesh = wp.transform_multiply(wp.transform_inverse(wp.transform(position_b, orientation_b)), X_mesh_ws)
    normal = wp.quat_rotate_inv(wp.transform_get_rotation(X_box_mesh), outward)
    level = wp.dot(wp.abs(outward), half) - (depth - slack) - wp.dot(outward, wp.transform_get_translation(X_box_mesh))
    if _mesh_reaches_below(mesh_id, mesh_scale, mesh_aabb_lower, mesh_aabb_upper, normal, level):
        return False
    # Does the mesh reach past one of the box's other faces?
    rotation_box_mesh = wp.transform_get_rotation(X_box_mesh)
    translation_box_mesh = wp.transform_get_translation(X_box_mesh)
    for i in range(3):
        if outward[i] == 0.0:
            for side in range(2):
                inward = wp.vec3(0.0)
                inward[i] = 2.0 * float(side) - 1.0
                if _mesh_reaches_below(
                    mesh_id,
                    mesh_scale,
                    mesh_aabb_lower,
                    mesh_aabb_upper,
                    wp.quat_rotate_inv(rotation_box_mesh, inward),
                    -(half[i] + slack) - wp.dot(inward, translation_box_mesh),
                ):
                    return False
    # The box's center is in front of the triangle's plane. Is it in front of the mesh?
    center = wp.quat_rotate_inv(rotation_box_mesh, -translation_box_mesh)
    return not _mesh_is_hit(mesh_id, mesh_scale, center, wp.quat_rotate_inv(rotation_box_mesh, -area))


@wp.func
def get_triangle_shape_from_mesh(
    mesh_id: wp.handle,
    mesh_scale: wp.vec3,
    X_mesh_ws: wp.transform,
    tri_idx: int,
) -> tuple[GenericShapeData, wp.vec3]:
    """
    Extract triangle shape data from a mesh.

    This function retrieves a specific triangle from a mesh and creates a GenericShapeData
    structure for collision detection. The triangle is represented in world space with
    vertex A as the origin.

    Args:
        mesh_id: Warp mesh ID passed to ``wp.mesh_get``
        mesh_scale: Scale to apply to mesh vertices
        X_mesh_ws: Mesh world-space transform
        tri_idx: Triangle index in the mesh

    Returns:
        Tuple of (shape_data, v0_world) where:
        - shape_data: GenericShapeData with triangle geometry (type=TRIANGLE, scale=B-A, auxiliary=C-A)
        - v0_world: First vertex position in world space (used as triangle origin)
    """
    # Get the mesh object from the ID
    mesh = wp.mesh_get(mesh_id)

    # Extract triangle vertices from mesh (indices are stored as flat array: i0, i1, i2, i0, i1, i2, ...)
    idx0 = mesh.indices[tri_idx * 3 + 0]
    idx1 = mesh.indices[tri_idx * 3 + 1]
    idx2 = mesh.indices[tri_idx * 3 + 2]

    # Mirror parity (det(scale) < 0) reflects the geometry, which would invert
    # triangle winding and flip the face-normal sign. Swap the second and third
    # indices so downstream code (back-face culling, GJK/MPR triangle support)
    # always sees a consistently-wound (outward-facing) triangle.
    if mesh_scale[0] * mesh_scale[1] * mesh_scale[2] < 0.0:
        tmp = idx1
        idx1 = idx2
        idx2 = tmp

    # Get vertex positions in mesh local space (with scale applied)
    v0_local = wp.cw_mul(mesh.points[idx0], mesh_scale)
    v1_local = wp.cw_mul(mesh.points[idx1], mesh_scale)
    v2_local = wp.cw_mul(mesh.points[idx2], mesh_scale)

    # Transform vertices to world space
    v0_world = wp.transform_point(X_mesh_ws, v0_local)
    v1_world = wp.transform_point(X_mesh_ws, v1_local)
    v2_world = wp.transform_point(X_mesh_ws, v2_local)

    # Create triangle shape data: vertex A at origin, B-A in scale, C-A in auxiliary
    shape_data = GenericShapeData()
    shape_data.shape_type = int(GeoTypeEx.TRIANGLE)
    shape_data.scale = v1_world - v0_world  # B - A
    shape_data.auxiliary = v2_world - v0_world  # C - A
    shape_data.center = wp.vec3(0.0, 0.0, 0.0)

    return shape_data, v0_world


# OBB collisions by Separating Axis Theorem
@wp.func
def get_box_axes(q: wp.quat) -> wp.mat33:
    """Get the 3 local axes of a box from its quaternion rotation"""
    # Box local axes (x, y, z)
    local_x = wp.vec3(1.0, 0.0, 0.0)
    local_y = wp.vec3(0.0, 1.0, 0.0)
    local_z = wp.vec3(0.0, 0.0, 1.0)

    # Rotate local axes to world space using warp's built-in method
    axis_x = wp.quat_rotate(q, local_x)
    axis_y = wp.quat_rotate(q, local_y)
    axis_z = wp.quat_rotate(q, local_z)

    return wp.matrix_from_rows(axis_x, axis_y, axis_z)


@wp.func
def project_box_onto_axis(transform: wp.transform, extents: wp.vec3, axis: wp.vec3) -> wp.vec2:
    """Project a box onto an axis and return [min, max] projection values"""
    # Get box axes and extents
    axes = get_box_axes(wp.transform_get_rotation(transform))

    # Project box center onto axis
    center_proj = wp.dot(wp.transform_get_translation(transform), axis)

    # Project each axis of the box onto the separating axis and get the extent
    extent = 0.0
    extent += extents[0] * wp.abs(wp.dot(axes[0], axis))  # x-axis contribution
    extent += extents[1] * wp.abs(wp.dot(axes[1], axis))  # y-axis contribution
    extent += extents[2] * wp.abs(wp.dot(axes[2], axis))  # z-axis contribution

    return wp.vec2(center_proj - extent, center_proj + extent)


@wp.func
def test_axis_separation(
    transform_a: wp.transform, extents_a: wp.vec3, transform_b: wp.transform, extents_b: wp.vec3, axis: wp.vec3
) -> bool:
    """Test if two boxes are separated along a given axis. Returns True if separated."""
    # Normalize the axis (handle zero-length axes)
    axis_len = wp.length(axis)
    if axis_len < 1e-8:
        return False  # Invalid axis, assume no separation

    normalized_axis = axis / axis_len

    # Project both boxes onto the axis
    proj_a = project_box_onto_axis(transform_a, extents_a, normalized_axis)
    proj_b = project_box_onto_axis(transform_b, extents_b, normalized_axis)

    # Check if projections overlap - if no overlap, boxes are separated
    return proj_a[1] < proj_b[0] or proj_b[1] < proj_a[0]


@wp.func
def sat_box_intersection(
    transform_a: wp.transform, extents_a: wp.vec3, transform_b: wp.transform, extents_b: wp.vec3
) -> bool:
    """
    Test if two oriented boxes intersect using the Separating Axis Theorem.

    Args:
        transform_a: Transform of first box (position and rotation)
        extents_a: Half-extents of first box
        transform_b: Transform of second box (position and rotation)
        extents_b: Half-extents of second box

    Returns:
        bool: True if boxes intersect, False if separated
    """
    # Get the axes for both boxes
    axes_a = get_box_axes(wp.transform_get_rotation(transform_a))
    axes_b = get_box_axes(wp.transform_get_rotation(transform_b))

    # Test the 15 potential separating axes

    # Test face normals of box A (3 axes)
    for i in range(3):
        if test_axis_separation(transform_a, extents_a, transform_b, extents_b, axes_a[i]):
            return False  # Boxes are separated

    # Test face normals of box B (3 axes)
    for i in range(3):
        if test_axis_separation(transform_a, extents_a, transform_b, extents_b, axes_b[i]):
            return False  # Boxes are separated

    # Test cross products of edge directions (9 axes: 3x3 combinations)
    for i in range(3):
        for j in range(3):
            cross_axis = wp.cross(axes_a[i], axes_b[j])
            if test_axis_separation(transform_a, extents_a, transform_b, extents_b, cross_axis):
                return False  # Boxes are separated

    # If no separating axis found, boxes intersect
    return True
