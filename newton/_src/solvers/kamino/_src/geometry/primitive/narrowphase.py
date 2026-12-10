# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""
Provides a narrow-phase Collision Detection (CD) backend optimized for geometric primitives.

This narrow-phase CD back-end uses the primitive colliders of Newton to compute
discrete contacts, but conforms to the data layout and required by Kamino.
"""

from typing import Any

import warp as wp

from ......geometry.collision_primitive import (
    MAXVAL,
    collide_box_box,
    collide_capsule_box,
    collide_capsule_capsule,
    collide_plane_box,
    collide_plane_capsule,
    collide_plane_cylinder,
    collide_plane_ellipsoid,
    collide_plane_sphere,
    collide_sphere_box,
    collide_sphere_capsule,
    collide_sphere_cylinder,
    collide_sphere_sphere,
)
from ......geometry.materials import MaterialPairTable, material_pair_value, resolve_material_pair
from ......geometry.types import GeoType
from ...core.data import DataKamino
from ...core.model import ModelKamino
from ...geometry.contacts import (
    ContactsKaminoData,
    make_contact_frame_znorm,
    reserve_contact_capacity,
)
from ...geometry.keying import build_pair_key2
from .broadphase import CollisionCandidatesData

###
# Module interface
###

__all__ = [
    "primitive_narrowphase",
]


###
# Module configs
###

wp.set_module_options(
    {"deterministic": wp.DeterministicMode.NOT_GUARANTEED, "enable_backward": False, "default_grid_stride": False}
)


###
# Constants
###


PRIMITIVE_NARROWPHASE_SUPPORTED_SHAPE_PAIRS: list[tuple[GeoType, GeoType]] = [
    (GeoType.BOX, GeoType.BOX),
    (GeoType.CAPSULE, GeoType.BOX),
    (GeoType.CAPSULE, GeoType.CAPSULE),
    (GeoType.PLANE, GeoType.BOX),
    (GeoType.PLANE, GeoType.CAPSULE),
    (GeoType.PLANE, GeoType.CYLINDER),
    (GeoType.PLANE, GeoType.ELLIPSOID),
    (GeoType.PLANE, GeoType.SPHERE),
    (GeoType.SPHERE, GeoType.BOX),
    (GeoType.SPHERE, GeoType.CAPSULE),
    (GeoType.SPHERE, GeoType.CYLINDER),
    (GeoType.SPHERE, GeoType.SPHERE),
]
"""
List of primitive shape combinations supported by the primitive narrow-phase collider.
"""

###
# Geometry helper Types
###


@wp.struct
class Box:
    gid: wp.int32
    bid: wp.int32
    pos: wp.vec3f
    rot: wp.mat33f
    size: wp.vec3f


@wp.struct
class Sphere:
    gid: wp.int32
    bid: wp.int32
    pos: wp.vec3f
    rot: wp.mat33f
    radius: wp.float32


@wp.struct
class Capsule:
    gid: wp.int32
    bid: wp.int32
    pos: wp.vec3f
    rot: wp.mat33f
    axis: wp.vec3f
    radius: wp.float32
    half_length: wp.float32


@wp.struct
class Cylinder:
    gid: wp.int32
    bid: wp.int32
    pos: wp.vec3f
    rot: wp.mat33f
    axis: wp.vec3f
    radius: wp.float32
    half_height: wp.float32


@wp.struct
class Plane:
    gid: wp.int32
    bid: wp.int32
    pos: wp.vec3f
    rot: wp.mat33f
    normal: wp.vec3f
    distance: wp.float32
    width: wp.float32
    length: wp.float32


@wp.struct
class Ellipsoid:
    gid: wp.int32
    bid: wp.int32
    pos: wp.vec3f
    rot: wp.mat33f
    size: wp.vec3f


@wp.func
def make_box(pose: wp.transformf, params: wp.vec3f, gid: wp.int32, bid: wp.int32) -> Box:
    box = Box()
    box.gid = gid
    box.bid = bid
    box.pos = wp.transform_get_translation(pose)
    box.rot = wp.quat_to_matrix(wp.transform_get_rotation(pose))
    box.size = wp.vec3f(params[0], params[1], params[2])
    return box


@wp.func
def make_sphere(pose: wp.transformf, params: wp.vec3f, gid: wp.int32, bid: wp.int32) -> Sphere:
    sphere = Sphere()
    sphere.gid = gid
    sphere.bid = bid
    sphere.pos = wp.transform_get_translation(pose)
    sphere.rot = wp.quat_to_matrix(wp.transform_get_rotation(pose))
    sphere.radius = params[0]
    return sphere


@wp.func
def make_capsule(pose: wp.transformf, params: wp.vec3f, gid: wp.int32, bid: wp.int32) -> Capsule:
    capsule = Capsule()
    capsule.gid = gid
    capsule.bid = bid
    capsule.pos = wp.transform_get_translation(pose)
    rot_mat = wp.quat_to_matrix(wp.transform_get_rotation(pose))
    capsule.rot = rot_mat
    # Capsule axis is along the local Z-axis
    capsule.axis = wp.vec3f(rot_mat[0, 2], rot_mat[1, 2], rot_mat[2, 2])
    capsule.radius = params[0]
    capsule.half_length = params[1]
    return capsule


@wp.func
def make_cylinder(pose: wp.transformf, params: wp.vec3f, gid: wp.int32, bid: wp.int32) -> Cylinder:
    cylinder = Cylinder()
    cylinder.gid = gid
    cylinder.bid = bid
    cylinder.pos = wp.transform_get_translation(pose)
    rot_mat = wp.quat_to_matrix(wp.transform_get_rotation(pose))
    cylinder.rot = rot_mat
    # Cylinder axis is along the local Z-axis
    cylinder.axis = wp.vec3f(rot_mat[0, 2], rot_mat[1, 2], rot_mat[2, 2])
    cylinder.radius = params[0]
    cylinder.half_height = params[1]
    return cylinder


@wp.func
def make_plane(pose: wp.transformf, params: wp.vec3f, gid: wp.int32, bid: wp.int32) -> Plane:
    plane = Plane()
    plane.gid = gid
    plane.bid = bid
    plane.pos = wp.transform_get_translation(pose)
    plane.rot = wp.quat_to_matrix(wp.transform_get_rotation(pose))
    # Plane normal is extracted from the rotation matrix (assuming the plane's local Z-axis is the normal)
    plane.normal = wp.vec3f(plane.rot[0, 2], plane.rot[1, 2], plane.rot[2, 2])
    # Plane distance is extracted from the position along the normal direction
    plane.distance = -(plane.pos.x * plane.normal.x + plane.pos.y * plane.normal.y + plane.pos.z * plane.normal.z)
    # Plane dimensions (width and length) stored in params[0:2]
    plane.width = params[0]
    plane.length = params[1]
    return plane


@wp.func
def make_ellipsoid(pose: wp.transformf, params: wp.vec3f, gid: wp.int32, bid: wp.int32) -> Ellipsoid:
    ellipsoid = Ellipsoid()
    ellipsoid.gid = gid
    ellipsoid.bid = bid
    ellipsoid.pos = wp.transform_get_translation(pose)
    ellipsoid.rot = wp.quat_to_matrix(wp.transform_get_rotation(pose))
    # Ellipsoid size (radii) stored in params[0:3]
    ellipsoid.size = wp.vec3f(params[0], params[1], params[2])
    return ellipsoid


###
# Common Functions
###


@wp.func
def add_single_contact(
    # Inputs:
    model_max_contacts: wp.int32,
    world_max_contacts: wp.int32,
    wid: wp.int32,
    gid_1: wp.int32,
    gid_2: wp.int32,
    bid_1: wp.int32,
    bid_2: wp.int32,
    margin_plus_gap: wp.float32,
    margin: wp.float32,
    distance: wp.float32,
    position: wp.vec3f,
    normal: wp.vec3f,
    friction: wp.float32,
    restitution: wp.float32,
    angular_friction: wp.vec2f,
    # Outputs:
    contact_model_num: wp.array[wp.int32],
    contact_world_num: wp.array[wp.int32],
    contact_wid: wp.array[wp.int32],
    contact_cid: wp.array[wp.int32],
    contact_gid_AB: wp.array[wp.vec2i],
    contact_bid_AB: wp.array[wp.vec2i],
    contact_position_A: wp.array[wp.vec3f],
    contact_position_B: wp.array[wp.vec3f],
    contact_gapfunc: wp.array[wp.vec4f],
    contact_frame: wp.array[wp.quatf],
    contact_material: wp.array[wp.vec2f],
    contact_angular_friction: wp.array[wp.vec2f],
    contact_key: wp.array[wp.uint64],
    contact_overflow_warning_emitted: wp.array[wp.int32],
):
    # Skip if the contact distance exceeds the detection threshold
    if (distance - margin_plus_gap) > 0.0:
        return

    reservation = reserve_contact_capacity(
        model_max_contacts,
        world_max_contacts,
        wid,
        1,
        contact_model_num,
        contact_world_num,
        contact_overflow_warning_emitted,
    )
    if reservation[0] == 0:
        return
    wcid = reservation[1]
    mcid = reservation[2]

    # Perform A/B geom and body assignment
    # NOTE: We want the normal to always point from A to B,
    # and hence body B to be the "effected" body in the contact
    # so we have to ensure that bid_B is always non-negative
    if bid_2 < 0:
        gid_AB = wp.vec2i(gid_2, gid_1)
        bid_AB = wp.vec2i(bid_2, bid_1)
        normal = -normal
    else:
        gid_AB = wp.vec2i(gid_1, gid_2)
        bid_AB = wp.vec2i(bid_1, bid_2)

    # Compute absolute penetration distance
    distance_abs = wp.abs(distance)

    # The colliders compute the contact point in the middle, and thus to get the
    # per-geom contact points we need to offset by the penetration depth along the normal
    position_A = position + 0.5 * distance_abs * normal
    position_B = position - 0.5 * distance_abs * normal

    # Store margin-shifted distance in gapfunc.w: negative means penetration
    # past the resting separation, zero means at rest, positive means within
    # the detection gap but not yet at rest.
    d = distance - margin
    gapfunc = wp.vec4f(normal.x, normal.y, normal.z, d)
    q_frame = wp.quat_from_matrix(make_contact_frame_znorm(normal))
    material = wp.vec2f(friction, restitution)
    key = build_pair_key2(wp.uint32(gid_AB[0]), wp.uint32(gid_AB[1]))

    # Store the active contact output data
    contact_wid[mcid] = wid
    contact_cid[mcid] = wcid
    contact_gid_AB[mcid] = gid_AB
    contact_bid_AB[mcid] = bid_AB
    contact_position_A[mcid] = position_A
    contact_position_B[mcid] = position_B
    contact_gapfunc[mcid] = gapfunc
    contact_frame[mcid] = q_frame
    contact_material[mcid] = material
    contact_angular_friction[mcid] = angular_friction
    contact_key[mcid] = key


def make_add_multiple_contacts(MAX_CONTACTS: int, SHARED_NORMAL: bool):
    # Define the function to add multiple contacts
    @wp.func
    def add_multiple_contacts(
        # Inputs:
        model_max_contacts: wp.int32,
        world_max_contacts: wp.int32,
        wid: wp.int32,
        gid_1: wp.int32,
        gid_2: wp.int32,
        bid_1: wp.int32,
        bid_2: wp.int32,
        margin_plus_gap: wp.float32,
        margin: wp.float32,
        friction: wp.float32,
        restitution: wp.float32,
        angular_friction: wp.vec2f,
        distances: wp.types.vector(MAX_CONTACTS, wp.float32),
        positions: wp.types.matrix((MAX_CONTACTS, 3), wp.float32),
        normals: Any,
        # Outputs:
        contact_model_num: wp.array[wp.int32],
        contact_world_num: wp.array[wp.int32],
        contact_wid: wp.array[wp.int32],
        contact_cid: wp.array[wp.int32],
        contact_gid_AB: wp.array[wp.vec2i],
        contact_bid_AB: wp.array[wp.vec2i],
        contact_position_A: wp.array[wp.vec3f],
        contact_position_B: wp.array[wp.vec3f],
        contact_gapfunc: wp.array[wp.vec4f],
        contact_frame: wp.array[wp.quatf],
        contact_material: wp.array[wp.vec2f],
        contact_angular_friction: wp.array[wp.vec2f],
        contact_key: wp.array[wp.uint64],
        contact_overflow_warning_emitted: wp.array[wp.int32],
    ):
        # Count valid contacts (those within the detection threshold)
        num_contacts = wp.int32(0)
        for k in range(MAX_CONTACTS):
            if distances[k] != wp.inf and distances[k] <= margin_plus_gap:
                num_contacts += 1

        # Skip operation if no contacts were detected
        if num_contacts == 0:
            return

        # Perform A/B geom and body assignment
        # NOTE: We want the normal to always point from A to B,
        # and hence body B to be the "effected" body in the contact
        # so we have to ensure that bid_B is always non-negative
        if bid_2 < 0:
            gid_AB = wp.vec2i(gid_2, gid_1)
            bid_AB = wp.vec2i(bid_2, bid_1)
        else:
            gid_AB = wp.vec2i(gid_1, gid_2)
            bid_AB = wp.vec2i(bid_1, bid_2)

        reservation = reserve_contact_capacity(
            model_max_contacts,
            world_max_contacts,
            wid,
            num_contacts,
            contact_model_num,
            contact_world_num,
            contact_overflow_warning_emitted,
        )
        if reservation[0] == 0:
            return
        max_num_contacts = reservation[0]
        wcio = reservation[1]
        mcio = reservation[2]

        # Create the common material for this contact set
        material = wp.vec2f(friction, restitution)
        key = build_pair_key2(wp.uint32(gid_AB[0]), wp.uint32(gid_AB[1]))

        # Define a separate active contact index
        # NOTE: This is different from k since some contacts
        # may be not meet the criteria for being active
        active_contact_idx = wp.int32(0)

        # Add generated contacts data to the output arrays
        for k in range(MAX_CONTACTS):
            # Break if we've reached the maximum number of contacts for this geom pair
            if active_contact_idx >= max_num_contacts:
                break

            # If contact is valid, store it
            if distances[k] != wp.inf and distances[k] <= margin_plus_gap:
                # Compute the global contact index
                mcid = mcio + active_contact_idx

                # Extract contact data based on whether we have shared or per-contact normals
                distance = distances[k]
                position = wp.vec3f(positions[k, 0], positions[k, 1], positions[k, 2])
                if wp.static(SHARED_NORMAL):
                    normal = normals
                else:
                    normal = wp.vec3f(normals[k, 0], normals[k, 1], normals[k, 2])
                distance_abs = wp.abs(distance)

                # Adjust normal direction based on body assignment
                if bid_2 < 0:
                    normal = -normal

                # This collider computes the contact point in the middle, and thus to get the
                # per-geom contact we need to offset the contact point by the penetration depth
                position_A = position + 0.5 * normal * distance_abs
                position_B = position - 0.5 * normal * distance_abs

                # Store margin-shifted distance in gapfunc.w
                d = distance - margin
                gapfunc = wp.vec4f(normal.x, normal.y, normal.z, d)
                q_frame = wp.quat_from_matrix(make_contact_frame_znorm(normal))

                # Store contact data
                contact_wid[mcid] = wid
                contact_cid[mcid] = wcio + active_contact_idx
                contact_gid_AB[mcid] = gid_AB
                contact_bid_AB[mcid] = bid_AB
                contact_position_A[mcid] = position_A
                contact_position_B[mcid] = position_B
                contact_gapfunc[mcid] = gapfunc
                contact_frame[mcid] = q_frame
                contact_material[mcid] = material
                contact_angular_friction[mcid] = angular_friction
                contact_key[mcid] = key

                # Increment active contact index
                active_contact_idx += 1

    # Return the generated function
    return add_multiple_contacts


###
# Primitive Colliders
###


@wp.func
def sphere_sphere(
    # Inputs:
    model_max_contacts: wp.int32,
    world_max_contacts: wp.int32,
    sphere1: Sphere,
    sphere2: Sphere,
    wid: wp.int32,
    margin_plus_gap: wp.float32,
    margin: wp.float32,
    friction: wp.float32,
    restitution: wp.float32,
    angular_friction: wp.vec2f,
    # Outputs:
    contact_model_num: wp.array[wp.int32],
    contact_world_num: wp.array[wp.int32],
    contact_wid: wp.array[wp.int32],
    contact_cid: wp.array[wp.int32],
    contact_gid_AB: wp.array[wp.vec2i],
    contact_bid_AB: wp.array[wp.vec2i],
    contact_position_A: wp.array[wp.vec3f],
    contact_position_B: wp.array[wp.vec3f],
    contact_gapfunc: wp.array[wp.vec4f],
    contact_frame: wp.array[wp.quatf],
    contact_material: wp.array[wp.vec2f],
    contact_angular_friction: wp.array[wp.vec2f],
    contact_key: wp.array[wp.uint64],
    contact_overflow_warning_emitted: wp.array[wp.int32],
):
    # Run the respective collider function to detect sphere-sphere contacts
    distance, position, normal = collide_sphere_sphere(sphere1.pos, sphere1.radius, sphere2.pos, sphere2.radius)

    # Add the active contact to the global contacts arrays
    add_single_contact(
        model_max_contacts,
        world_max_contacts,
        wid,
        sphere1.gid,
        sphere2.gid,
        sphere1.bid,
        sphere2.bid,
        margin_plus_gap,
        margin,
        distance,
        position,
        normal,
        friction,
        restitution,
        angular_friction,
        contact_model_num,
        contact_world_num,
        contact_wid,
        contact_cid,
        contact_gid_AB,
        contact_bid_AB,
        contact_position_A,
        contact_position_B,
        contact_gapfunc,
        contact_frame,
        contact_material,
        contact_angular_friction,
        contact_key,
        contact_overflow_warning_emitted,
    )


@wp.func
def sphere_cylinder(
    # Inputs:
    model_max_contacts: wp.int32,
    world_max_contacts: wp.int32,
    sphere1: Sphere,
    cylinder2: Cylinder,
    wid: wp.int32,
    margin_plus_gap: wp.float32,
    margin: wp.float32,
    friction: wp.float32,
    restitution: wp.float32,
    angular_friction: wp.vec2f,
    # Outputs:
    contact_model_num: wp.array[wp.int32],
    contact_world_num: wp.array[wp.int32],
    contact_wid: wp.array[wp.int32],
    contact_cid: wp.array[wp.int32],
    contact_gid_AB: wp.array[wp.vec2i],
    contact_bid_AB: wp.array[wp.vec2i],
    contact_position_A: wp.array[wp.vec3f],
    contact_position_B: wp.array[wp.vec3f],
    contact_gapfunc: wp.array[wp.vec4f],
    contact_frame: wp.array[wp.quatf],
    contact_material: wp.array[wp.vec2f],
    contact_angular_friction: wp.array[wp.vec2f],
    contact_key: wp.array[wp.uint64],
    contact_overflow_warning_emitted: wp.array[wp.int32],
):
    # Use the tested collision calculation from collision_primitive.py
    distance, position, normal = collide_sphere_cylinder(
        sphere1.pos,
        sphere1.radius,
        cylinder2.pos,
        cylinder2.axis,
        cylinder2.radius,
        cylinder2.half_height,
    )

    # Add the active contact to the global contacts arrays
    add_single_contact(
        model_max_contacts,
        world_max_contacts,
        wid,
        sphere1.gid,
        cylinder2.gid,
        sphere1.bid,
        cylinder2.bid,
        margin_plus_gap,
        margin,
        distance,
        position,
        normal,
        friction,
        restitution,
        angular_friction,
        contact_model_num,
        contact_world_num,
        contact_wid,
        contact_cid,
        contact_gid_AB,
        contact_bid_AB,
        contact_position_A,
        contact_position_B,
        contact_gapfunc,
        contact_frame,
        contact_material,
        contact_angular_friction,
        contact_key,
        contact_overflow_warning_emitted,
    )


@wp.func
def sphere_cone():
    pass


@wp.func
def sphere_capsule(
    # Inputs:
    model_max_contacts: wp.int32,
    world_max_contacts: wp.int32,
    sphere1: Sphere,
    capsule2: Capsule,
    wid: wp.int32,
    margin_plus_gap: wp.float32,
    margin: wp.float32,
    friction: wp.float32,
    restitution: wp.float32,
    angular_friction: wp.vec2f,
    # Outputs:
    contact_model_num: wp.array[wp.int32],
    contact_world_num: wp.array[wp.int32],
    contact_wid: wp.array[wp.int32],
    contact_cid: wp.array[wp.int32],
    contact_gid_AB: wp.array[wp.vec2i],
    contact_bid_AB: wp.array[wp.vec2i],
    contact_position_A: wp.array[wp.vec3f],
    contact_position_B: wp.array[wp.vec3f],
    contact_gapfunc: wp.array[wp.vec4f],
    contact_frame: wp.array[wp.quatf],
    contact_material: wp.array[wp.vec2f],
    contact_angular_friction: wp.array[wp.vec2f],
    contact_key: wp.array[wp.uint64],
    contact_overflow_warning_emitted: wp.array[wp.int32],
):
    # Use the tested collision calculation from collision_primitive.py
    distance, position, normal = collide_sphere_capsule(
        sphere1.pos,
        sphere1.radius,
        capsule2.pos,
        capsule2.axis,
        capsule2.radius,
        capsule2.half_length,
    )

    # Add the active contact to the global contacts arrays
    add_single_contact(
        model_max_contacts,
        world_max_contacts,
        wid,
        sphere1.gid,
        capsule2.gid,
        sphere1.bid,
        capsule2.bid,
        margin_plus_gap,
        margin,
        distance,
        position,
        normal,
        friction,
        restitution,
        angular_friction,
        contact_model_num,
        contact_world_num,
        contact_wid,
        contact_cid,
        contact_gid_AB,
        contact_bid_AB,
        contact_position_A,
        contact_position_B,
        contact_gapfunc,
        contact_frame,
        contact_material,
        contact_angular_friction,
        contact_key,
        contact_overflow_warning_emitted,
    )


@wp.func
def sphere_box(
    # Inputs:
    model_max_contacts: wp.int32,
    world_max_contacts: wp.int32,
    sphere1: Sphere,
    box2: Box,
    wid: wp.int32,
    margin_plus_gap: wp.float32,
    margin: wp.float32,
    friction: wp.float32,
    restitution: wp.float32,
    angular_friction: wp.vec2f,
    # Outputs:
    contact_model_num: wp.array[wp.int32],
    contact_world_num: wp.array[wp.int32],
    contact_wid: wp.array[wp.int32],
    contact_cid: wp.array[wp.int32],
    contact_gid_AB: wp.array[wp.vec2i],
    contact_bid_AB: wp.array[wp.vec2i],
    contact_position_A: wp.array[wp.vec3f],
    contact_position_B: wp.array[wp.vec3f],
    contact_gapfunc: wp.array[wp.vec4f],
    contact_frame: wp.array[wp.quatf],
    contact_material: wp.array[wp.vec2f],
    contact_angular_friction: wp.array[wp.vec2f],
    contact_key: wp.array[wp.uint64],
    contact_overflow_warning_emitted: wp.array[wp.int32],
):
    # Use the tested collision calculation from collision_primitive.py
    distance, position, normal = collide_sphere_box(sphere1.pos, sphere1.radius, box2.pos, box2.rot, box2.size)

    # Add the active contact to the global contacts arrays
    add_single_contact(
        model_max_contacts,
        world_max_contacts,
        wid,
        sphere1.gid,
        box2.gid,
        sphere1.bid,
        box2.bid,
        margin_plus_gap,
        margin,
        distance,
        position,
        normal,
        friction,
        restitution,
        angular_friction,
        contact_model_num,
        contact_world_num,
        contact_wid,
        contact_cid,
        contact_gid_AB,
        contact_bid_AB,
        contact_position_A,
        contact_position_B,
        contact_gapfunc,
        contact_frame,
        contact_material,
        contact_angular_friction,
        contact_key,
        contact_overflow_warning_emitted,
    )


@wp.func
def sphere_ellipsoid():
    pass


@wp.func
def cylinder_cylinder():
    pass


@wp.func
def cylinder_cone():
    pass


@wp.func
def cylinder_capsule():
    pass


@wp.func
def cylinder_box():
    pass


@wp.func
def cylinder_ellipsoid():
    pass


@wp.func
def cone_cone():
    pass


@wp.func
def cone_capsule():
    pass


@wp.func
def cone_box():
    pass


@wp.func
def cone_ellipsoid():
    pass


@wp.func
def capsule_capsule(
    # Inputs:
    model_max_contacts: wp.int32,
    world_max_contacts: wp.int32,
    capsule1: Capsule,
    capsule2: Capsule,
    wid: wp.int32,
    margin_plus_gap: wp.float32,
    margin: wp.float32,
    friction: wp.float32,
    restitution: wp.float32,
    angular_friction: wp.vec2f,
    # Outputs:
    contact_model_num: wp.array[wp.int32],
    contact_world_num: wp.array[wp.int32],
    contact_wid: wp.array[wp.int32],
    contact_cid: wp.array[wp.int32],
    contact_gid_AB: wp.array[wp.vec2i],
    contact_bid_AB: wp.array[wp.vec2i],
    contact_position_A: wp.array[wp.vec3f],
    contact_position_B: wp.array[wp.vec3f],
    contact_gapfunc: wp.array[wp.vec4f],
    contact_frame: wp.array[wp.quatf],
    contact_material: wp.array[wp.vec2f],
    contact_angular_friction: wp.array[wp.vec2f],
    contact_key: wp.array[wp.uint64],
    contact_overflow_warning_emitted: wp.array[wp.int32],
):
    # Use the tested collision calculation from collision_primitive.py
    distance, position, normal = collide_capsule_capsule(
        capsule1.pos,
        capsule1.axis,
        capsule1.radius,
        capsule1.half_length,
        capsule2.pos,
        capsule2.axis,
        capsule2.radius,
        capsule2.half_length,
    )

    # Add the active contact to the global contacts arrays
    for k in range(2):
        if distance[k] != MAXVAL:
            add_single_contact(
                model_max_contacts,
                world_max_contacts,
                wid,
                capsule1.gid,
                capsule2.gid,
                capsule1.bid,
                capsule2.bid,
                margin_plus_gap,
                margin,
                distance[k],
                position[k],
                normal,
                friction,
                restitution,
                angular_friction,
                contact_model_num,
                contact_world_num,
                contact_wid,
                contact_cid,
                contact_gid_AB,
                contact_bid_AB,
                contact_position_A,
                contact_position_B,
                contact_gapfunc,
                contact_frame,
                contact_material,
                contact_angular_friction,
                contact_key,
                contact_overflow_warning_emitted,
            )


@wp.func
def capsule_box(
    # Inputs:
    model_max_contacts: wp.int32,
    world_max_contacts: wp.int32,
    capsule1: Capsule,
    box2: Box,
    wid: wp.int32,
    margin_plus_gap: wp.float32,
    margin: wp.float32,
    friction: wp.float32,
    restitution: wp.float32,
    angular_friction: wp.vec2f,
    # Outputs:
    contact_model_num: wp.array[wp.int32],
    contact_world_num: wp.array[wp.int32],
    contact_wid: wp.array[wp.int32],
    contact_cid: wp.array[wp.int32],
    contact_gid_AB: wp.array[wp.vec2i],
    contact_bid_AB: wp.array[wp.vec2i],
    contact_position_A: wp.array[wp.vec3f],
    contact_position_B: wp.array[wp.vec3f],
    contact_gapfunc: wp.array[wp.vec4f],
    contact_frame: wp.array[wp.quatf],
    contact_material: wp.array[wp.vec2f],
    contact_angular_friction: wp.array[wp.vec2f],
    contact_key: wp.array[wp.uint64],
    contact_overflow_warning_emitted: wp.array[wp.int32],
):
    # Use the tested collision calculation from collision_primitive.py
    distances, positions, normals = collide_capsule_box(
        capsule1.pos,
        capsule1.axis,
        capsule1.radius,
        capsule1.half_length,
        box2.pos,
        box2.rot,
        box2.size,
    )

    # Add the active contacts to the global contacts arrays (up to 2 contacts with per-contact normals)
    wp.static(make_add_multiple_contacts(2, False))(
        model_max_contacts,
        world_max_contacts,
        wid,
        capsule1.gid,
        box2.gid,
        capsule1.bid,
        box2.bid,
        margin_plus_gap,
        margin,
        friction,
        restitution,
        angular_friction,
        distances,
        positions,
        normals,
        contact_model_num,
        contact_world_num,
        contact_wid,
        contact_cid,
        contact_gid_AB,
        contact_bid_AB,
        contact_position_A,
        contact_position_B,
        contact_gapfunc,
        contact_frame,
        contact_material,
        contact_angular_friction,
        contact_key,
        contact_overflow_warning_emitted,
    )


@wp.func
def capsule_ellipsoid():
    pass


@wp.func
def box_box(
    # Inputs:
    model_max_contacts: wp.int32,
    world_max_contacts: wp.int32,
    box1: Box,
    box2: Box,
    wid: wp.int32,
    margin_plus_gap: wp.float32,
    margin: wp.float32,
    friction: wp.float32,
    restitution: wp.float32,
    angular_friction: wp.vec2f,
    # Outputs:
    contact_model_num: wp.array[wp.int32],
    contact_world_num: wp.array[wp.int32],
    contact_wid: wp.array[wp.int32],
    contact_cid: wp.array[wp.int32],
    contact_gid_AB: wp.array[wp.vec2i],
    contact_bid_AB: wp.array[wp.vec2i],
    contact_position_A: wp.array[wp.vec3f],
    contact_position_B: wp.array[wp.vec3f],
    contact_gapfunc: wp.array[wp.vec4f],
    contact_frame: wp.array[wp.quatf],
    contact_material: wp.array[wp.vec2f],
    contact_angular_friction: wp.array[wp.vec2f],
    contact_key: wp.array[wp.uint64],
    contact_overflow_warning_emitted: wp.array[wp.int32],
):
    # Use the tested collision calculation from collision_primitive.py
    distances, positions, normals = collide_box_box(
        box1.pos, box1.rot, box1.size, box2.pos, box2.rot, box2.size, margin_plus_gap
    )

    # Add the active contacts to the global contacts arrays (up to 8 contacts with per-contact normals)
    wp.static(make_add_multiple_contacts(8, False))(
        model_max_contacts,
        world_max_contacts,
        wid,
        box1.gid,
        box2.gid,
        box1.bid,
        box2.bid,
        margin_plus_gap,
        margin,
        friction,
        restitution,
        angular_friction,
        distances,
        positions,
        normals,
        contact_model_num,
        contact_world_num,
        contact_wid,
        contact_cid,
        contact_gid_AB,
        contact_bid_AB,
        contact_position_A,
        contact_position_B,
        contact_gapfunc,
        contact_frame,
        contact_material,
        contact_angular_friction,
        contact_key,
        contact_overflow_warning_emitted,
    )


@wp.func
def box_ellipsoid():
    pass


@wp.func
def ellipsoid_ellipsoid():
    pass


@wp.func
def plane_sphere(
    # Inputs:
    model_max_contacts: wp.int32,
    world_max_contacts: wp.int32,
    plane1: Plane,
    sphere2: Sphere,
    wid: wp.int32,
    margin_plus_gap: wp.float32,
    margin: wp.float32,
    friction: wp.float32,
    restitution: wp.float32,
    angular_friction: wp.vec2f,
    # Outputs:
    contact_model_num: wp.array[wp.int32],
    contact_world_num: wp.array[wp.int32],
    contact_wid: wp.array[wp.int32],
    contact_cid: wp.array[wp.int32],
    contact_gid_AB: wp.array[wp.vec2i],
    contact_bid_AB: wp.array[wp.vec2i],
    contact_position_A: wp.array[wp.vec3f],
    contact_position_B: wp.array[wp.vec3f],
    contact_gapfunc: wp.array[wp.vec4f],
    contact_frame: wp.array[wp.quatf],
    contact_material: wp.array[wp.vec2f],
    contact_angular_friction: wp.array[wp.vec2f],
    contact_key: wp.array[wp.uint64],
    contact_overflow_warning_emitted: wp.array[wp.int32],
):
    # Use the tested collision calculation from collision_primitive.py
    # Note: collide_plane_sphere returns (distance, position) without normal
    distance, position = collide_plane_sphere(plane1.normal, plane1.pos, sphere2.pos, sphere2.radius)

    # Use plane normal as contact normal
    normal = plane1.normal

    # Add the active contact to the global contacts arrays
    add_single_contact(
        model_max_contacts,
        world_max_contacts,
        wid,
        plane1.gid,
        sphere2.gid,
        plane1.bid,
        sphere2.bid,
        margin_plus_gap,
        margin,
        distance,
        position,
        normal,
        friction,
        restitution,
        angular_friction,
        contact_model_num,
        contact_world_num,
        contact_wid,
        contact_cid,
        contact_gid_AB,
        contact_bid_AB,
        contact_position_A,
        contact_position_B,
        contact_gapfunc,
        contact_frame,
        contact_material,
        contact_angular_friction,
        contact_key,
        contact_overflow_warning_emitted,
    )


@wp.func
def plane_box(
    # Inputs:
    model_max_contacts: wp.int32,
    world_max_contacts: wp.int32,
    plane1: Plane,
    box2: Box,
    wid: wp.int32,
    margin_plus_gap: wp.float32,
    margin: wp.float32,
    friction: wp.float32,
    restitution: wp.float32,
    angular_friction: wp.vec2f,
    # Outputs:
    contact_model_num: wp.array[wp.int32],
    contact_world_num: wp.array[wp.int32],
    contact_wid: wp.array[wp.int32],
    contact_cid: wp.array[wp.int32],
    contact_gid_AB: wp.array[wp.vec2i],
    contact_bid_AB: wp.array[wp.vec2i],
    contact_position_A: wp.array[wp.vec3f],
    contact_position_B: wp.array[wp.vec3f],
    contact_gapfunc: wp.array[wp.vec4f],
    contact_frame: wp.array[wp.quatf],
    contact_material: wp.array[wp.vec2f],
    contact_angular_friction: wp.array[wp.vec2f],
    contact_key: wp.array[wp.uint64],
    contact_overflow_warning_emitted: wp.array[wp.int32],
):
    # Use the tested collision calculation from collision_primitive.py
    distances, positions, normal = collide_plane_box(
        plane1.normal, plane1.pos, box2.pos, box2.rot, box2.size, margin_plus_gap
    )

    # Add the active contacts to the global contacts arrays (up to 4 contacts with shared normal)
    wp.static(make_add_multiple_contacts(4, True))(
        model_max_contacts,
        world_max_contacts,
        wid,
        plane1.gid,
        box2.gid,
        plane1.bid,
        box2.bid,
        margin_plus_gap,
        margin,
        friction,
        restitution,
        angular_friction,
        distances,
        positions,
        normal,
        contact_model_num,
        contact_world_num,
        contact_wid,
        contact_cid,
        contact_gid_AB,
        contact_bid_AB,
        contact_position_A,
        contact_position_B,
        contact_gapfunc,
        contact_frame,
        contact_material,
        contact_angular_friction,
        contact_key,
        contact_overflow_warning_emitted,
    )


@wp.func
def plane_ellipsoid(
    # Inputs:
    model_max_contacts: wp.int32,
    world_max_contacts: wp.int32,
    plane1: Plane,
    ellipsoid2: Ellipsoid,
    wid: wp.int32,
    margin_plus_gap: wp.float32,
    margin: wp.float32,
    friction: wp.float32,
    restitution: wp.float32,
    angular_friction: wp.vec2f,
    # Outputs:
    contact_model_num: wp.array[wp.int32],
    contact_world_num: wp.array[wp.int32],
    contact_wid: wp.array[wp.int32],
    contact_cid: wp.array[wp.int32],
    contact_gid_AB: wp.array[wp.vec2i],
    contact_bid_AB: wp.array[wp.vec2i],
    contact_position_A: wp.array[wp.vec3f],
    contact_position_B: wp.array[wp.vec3f],
    contact_gapfunc: wp.array[wp.vec4f],
    contact_frame: wp.array[wp.quatf],
    contact_material: wp.array[wp.vec2f],
    contact_angular_friction: wp.array[wp.vec2f],
    contact_key: wp.array[wp.uint64],
    contact_overflow_warning_emitted: wp.array[wp.int32],
):
    # Use the tested collision calculation from collision_primitive.py
    distance, position, normal = collide_plane_ellipsoid(
        plane1.normal, plane1.pos, ellipsoid2.pos, ellipsoid2.rot, ellipsoid2.size
    )

    # Add the active contact to the global contacts arrays
    add_single_contact(
        model_max_contacts,
        world_max_contacts,
        wid,
        plane1.gid,
        ellipsoid2.gid,
        plane1.bid,
        ellipsoid2.bid,
        margin_plus_gap,
        margin,
        distance,
        position,
        normal,
        friction,
        restitution,
        angular_friction,
        contact_model_num,
        contact_world_num,
        contact_wid,
        contact_cid,
        contact_gid_AB,
        contact_bid_AB,
        contact_position_A,
        contact_position_B,
        contact_gapfunc,
        contact_frame,
        contact_material,
        contact_angular_friction,
        contact_key,
        contact_overflow_warning_emitted,
    )


@wp.func
def plane_capsule(
    # Inputs:
    model_max_contacts: wp.int32,
    world_max_contacts: wp.int32,
    plane1: Plane,
    capsule2: Capsule,
    wid: wp.int32,
    threshold: wp.float32,
    rest_offset: wp.float32,
    friction: wp.float32,
    restitution: wp.float32,
    angular_friction: wp.vec2f,
    # Outputs:
    contact_model_num: wp.array[wp.int32],
    contact_world_num: wp.array[wp.int32],
    contact_wid: wp.array[wp.int32],
    contact_cid: wp.array[wp.int32],
    contact_gid_AB: wp.array[wp.vec2i],
    contact_bid_AB: wp.array[wp.vec2i],
    contact_position_A: wp.array[wp.vec3f],
    contact_position_B: wp.array[wp.vec3f],
    contact_gapfunc: wp.array[wp.vec4f],
    contact_frame: wp.array[wp.quatf],
    contact_material: wp.array[wp.vec2f],
    contact_angular_friction: wp.array[wp.vec2f],
    contact_key: wp.array[wp.uint64],
    contact_overflow_warning_emitted: wp.array[wp.int32],
):
    # Use the tested collision calculation from collision_primitive.py
    # Note: collide_plane_capsule returns a contact frame, not individual normals
    distances, positions, frame = collide_plane_capsule(
        plane1.normal, plane1.pos, capsule2.pos, capsule2.axis, capsule2.radius, capsule2.half_length
    )

    # Manually add contacts since plane_capsule returns a contact frame instead of normals
    # Count valid contacts
    num_contacts = wp.int32(0)
    for k in range(2):
        if distances[k] != wp.inf and distances[k] <= threshold:
            num_contacts += 1

    # Skip operation if no contacts were detected
    if num_contacts == 0:
        return

    # Extract normal from the contact frame (first column)
    normal = wp.vec3f(frame[0, 0], frame[1, 0], frame[2, 0])

    # Perform A/B geom and body assignment
    # NOTE: We want the normal to always point from A to B,
    # and hence body B to be the "effected" body in the contact
    # so we have to ensure that bid_B is always non-negative
    if capsule2.bid < 0:
        gid_AB = wp.vec2i(capsule2.gid, plane1.gid)
        bid_AB = wp.vec2i(capsule2.bid, plane1.bid)
        normal = -normal
    else:
        gid_AB = wp.vec2i(plane1.gid, capsule2.gid)
        bid_AB = wp.vec2i(plane1.bid, capsule2.bid)

    reservation = reserve_contact_capacity(
        model_max_contacts,
        world_max_contacts,
        wid,
        num_contacts,
        contact_model_num,
        contact_world_num,
        contact_overflow_warning_emitted,
    )
    if reservation[0] == 0:
        return
    max_num_contacts = reservation[0]
    wcio = reservation[1]
    mcio = reservation[2]

    # Create the common properties shared by all contacts in the current set
    q_frame = wp.quat_from_matrix(make_contact_frame_znorm(normal))
    material = wp.vec2f(friction, restitution)
    key = build_pair_key2(wp.uint32(gid_AB[0]), wp.uint32(gid_AB[1]))

    # Add generated contacts data to the output arrays
    active_contact_idx = wp.int32(0)
    for k in range(2):
        # Break if we've reached the maximum number of contacts
        if active_contact_idx >= max_num_contacts:
            break

        # If contact is valid, store it
        if distances[k] != wp.inf and distances[k] <= threshold:
            # Compute the global contact index
            mcid = mcio + active_contact_idx

            # Get contact data
            distance = distances[k]
            position = wp.vec3f(positions[k, 0], positions[k, 1], positions[k, 2])
            distance_abs = wp.abs(distance)

            # Offset contact point by penetration depth
            position_A = position + 0.5 * normal * distance_abs
            position_B = position - 0.5 * normal * distance_abs

            # Generate the gap-function and coordinate frame for this contact
            gapfunc = wp.vec4f(normal.x, normal.y, normal.z, distance - rest_offset)

            # Store contact data
            contact_wid[mcid] = wid
            contact_cid[mcid] = wcio + active_contact_idx
            contact_gid_AB[mcid] = gid_AB
            contact_bid_AB[mcid] = bid_AB
            contact_position_A[mcid] = position_A
            contact_position_B[mcid] = position_B
            contact_gapfunc[mcid] = gapfunc
            contact_frame[mcid] = q_frame
            contact_material[mcid] = material
            contact_angular_friction[mcid] = angular_friction
            contact_key[mcid] = key

            # Increment active contact index
            active_contact_idx += 1


@wp.func
def plane_cylinder(
    # Inputs:
    model_max_contacts: wp.int32,
    world_max_contacts: wp.int32,
    plane1: Plane,
    cylinder2: Cylinder,
    wid: wp.int32,
    threshold: wp.float32,
    rest_offset: wp.float32,
    friction: wp.float32,
    restitution: wp.float32,
    angular_friction: wp.vec2f,
    # Outputs:
    contact_model_num: wp.array[wp.int32],
    contact_world_num: wp.array[wp.int32],
    contact_wid: wp.array[wp.int32],
    contact_cid: wp.array[wp.int32],
    contact_gid_AB: wp.array[wp.vec2i],
    contact_bid_AB: wp.array[wp.vec2i],
    contact_position_A: wp.array[wp.vec3f],
    contact_position_B: wp.array[wp.vec3f],
    contact_gapfunc: wp.array[wp.vec4f],
    contact_frame: wp.array[wp.quatf],
    contact_material: wp.array[wp.vec2f],
    contact_angular_friction: wp.array[wp.vec2f],
    contact_key: wp.array[wp.uint64],
    contact_overflow_warning_emitted: wp.array[wp.int32],
):
    # Use the tested collision calculation from collision_primitive.py
    distances, positions, normal = collide_plane_cylinder(
        plane1.normal, plane1.pos, cylinder2.pos, cylinder2.axis, cylinder2.radius, cylinder2.half_height
    )

    # Add the active contacts to the global contacts arrays (up to 4 contacts with shared normal)
    wp.static(make_add_multiple_contacts(4, True))(
        model_max_contacts,
        world_max_contacts,
        wid,
        plane1.gid,
        cylinder2.gid,
        plane1.bid,
        cylinder2.bid,
        threshold,
        rest_offset,
        friction,
        restitution,
        angular_friction,
        distances,
        positions,
        normal,
        contact_model_num,
        contact_world_num,
        contact_wid,
        contact_cid,
        contact_gid_AB,
        contact_bid_AB,
        contact_position_A,
        contact_position_B,
        contact_gapfunc,
        contact_frame,
        contact_material,
        contact_angular_friction,
        contact_key,
        contact_overflow_warning_emitted,
    )


###
# Kernels
###


@wp.func
def should_cull_contact_by_immovability(
    bid_1: wp.int32,
    bid_2: wp.int32,
    body_is_immovable: wp.array[wp.int32],
) -> bool:
    """Return True when both endpoints are bodies Kamino treats as immovable.

    Contact rows between two such bodies contribute nothing to the constraint
    dynamics (both diagonal Delassus blocks vanish) and would only add solver
    work and warmstart noise. The bid == -1 (world) case is intentionally not
    culled: it exercises the other endpoint against an infinite-mass anchor.
    """
    if bid_1 < 0 or bid_2 < 0:
        return False
    return body_is_immovable[bid_1] != 0 and body_is_immovable[bid_2] != 0


@wp.kernel
def _primitive_narrowphase(
    # Inputs
    default_gap: wp.float32,
    geom_bid: wp.array[wp.int32],
    geom_sid: wp.array[wp.int32],
    geom_params: wp.array[wp.vec3f],
    geom_gap: wp.array[wp.float32],
    geom_margin: wp.array[wp.float32],
    geom_pose: wp.array[wp.transformf],
    body_is_immovable: wp.array[wp.int32],
    candidate_model_num_pairs: wp.array[wp.int32],
    candidate_wid: wp.array[wp.int32],
    candidate_geom_pair: wp.array[wp.vec2i],
    contact_model_max_num: wp.array[wp.int32],
    contact_world_max_num: wp.array[wp.int32],
    material_restitution: wp.array[wp.float32],
    material_dynamic_friction: wp.array[wp.float32],
    material_pair_table: MaterialPairTable,
    shape_material_id: wp.array[wp.int32],
    contact_overflow_warning_emitted: wp.array[wp.int32],
    # Outputs:
    contact_model_num: wp.array[wp.int32],
    contact_world_num: wp.array[wp.int32],
    contact_wid: wp.array[wp.int32],
    contact_cid: wp.array[wp.int32],
    contact_gid_AB: wp.array[wp.vec2i],
    contact_bid_AB: wp.array[wp.vec2i],
    contact_position_A: wp.array[wp.vec3f],
    contact_position_B: wp.array[wp.vec3f],
    contact_gapfunc: wp.array[wp.vec4f],
    contact_frame: wp.array[wp.quatf],
    contact_material: wp.array[wp.vec2f],
    contact_angular_friction: wp.array[wp.vec2f],
    contact_key: wp.array[wp.uint64],
):
    # Retrieve the geom-pair index (gpid) from the thread grid
    gpid = wp.tid()

    # Skip if the thread id is greater than the number of pairs
    if gpid >= candidate_model_num_pairs[0]:
        return

    # Retrieve the world index
    wid = candidate_wid[gpid]

    # Retrieve the maximum number of contacts allocated
    model_max_contacts = contact_model_max_num[0]
    world_max_contacts = contact_world_max_num[wid]

    # Retrieve the geometry indices
    geom_pair = candidate_geom_pair[gpid]
    gid1 = geom_pair[0]
    gid2 = geom_pair[1]

    bid1 = geom_bid[gid1]
    sid1 = geom_sid[gid1]
    params1 = geom_params[gid1]
    gap1 = geom_gap[gid1]
    margin1 = geom_margin[gid1]
    pose1 = geom_pose[gid1]

    bid2 = geom_bid[gid2]
    sid2 = geom_sid[gid2]
    params2 = geom_params[gid2]
    gap2 = geom_gap[gid2]
    margin2 = geom_margin[gid2]
    pose2 = geom_pose[gid2]

    # Skip candidate pairs whose bodies are both immovable in Kamino: the
    # contact row would be structurally singular and never affect motion.
    if should_cull_contact_by_immovability(bid1, bid2, body_is_immovable):
        return

    # Pairwise additive rest offset (margin) determines resting separation
    margin_12 = margin1 + margin2

    # Effective detection threshold: margin + gap (contacts accepted when
    # surface_distance <= margin_12 + gap_12)
    contact_gap_12 = wp.max(default_gap, gap1) + wp.max(default_gap, gap2)
    threshold_12 = margin_12 + contact_gap_12

    # Retrieve the material properties for the geom pair
    pair = resolve_material_pair(material_pair_table, shape_material_id, gid1, gid2, wid)
    restitution_12 = material_pair_value(
        pair.restitution, 0.5 * (material_restitution[gid1] + material_restitution[gid2])
    )
    mu_12 = material_pair_value(pair.mu, 0.5 * (material_dynamic_friction[gid1] + material_dynamic_friction[gid2]))

    angular_12 = wp.vec2f(material_pair_value(pair.mu_torsional, 0.0), material_pair_value(pair.mu_rolling, 0.0))

    # TODO(team): static loop unrolling to remove unnecessary branching
    if sid1 == GeoType.SPHERE and sid2 == GeoType.SPHERE:
        sphere_sphere(
            model_max_contacts,
            world_max_contacts,
            make_sphere(pose1, params1, gid1, bid1),
            make_sphere(pose2, params2, gid2, bid2),
            wid,
            threshold_12,
            margin_12,
            mu_12,
            restitution_12,
            angular_12,
            contact_model_num,
            contact_world_num,
            contact_wid,
            contact_cid,
            contact_gid_AB,
            contact_bid_AB,
            contact_position_A,
            contact_position_B,
            contact_gapfunc,
            contact_frame,
            contact_material,
            contact_angular_friction,
            contact_key,
            contact_overflow_warning_emitted,
        )

    elif sid1 == GeoType.SPHERE and sid2 == GeoType.CYLINDER:
        sphere_cylinder(
            model_max_contacts,
            world_max_contacts,
            make_sphere(pose1, params1, gid1, bid1),
            make_cylinder(pose2, params2, gid2, bid2),
            wid,
            threshold_12,
            margin_12,
            mu_12,
            restitution_12,
            angular_12,
            contact_model_num,
            contact_world_num,
            contact_wid,
            contact_cid,
            contact_gid_AB,
            contact_bid_AB,
            contact_position_A,
            contact_position_B,
            contact_gapfunc,
            contact_frame,
            contact_material,
            contact_angular_friction,
            contact_key,
            contact_overflow_warning_emitted,
        )

    elif sid1 == GeoType.SPHERE and sid2 == GeoType.CONE:
        sphere_cone()

    elif sid1 == GeoType.SPHERE and sid2 == GeoType.CAPSULE:
        sphere_capsule(
            model_max_contacts,
            world_max_contacts,
            make_sphere(pose1, params1, gid1, bid1),
            make_capsule(pose2, params2, gid2, bid2),
            wid,
            threshold_12,
            margin_12,
            mu_12,
            restitution_12,
            angular_12,
            contact_model_num,
            contact_world_num,
            contact_wid,
            contact_cid,
            contact_gid_AB,
            contact_bid_AB,
            contact_position_A,
            contact_position_B,
            contact_gapfunc,
            contact_frame,
            contact_material,
            contact_angular_friction,
            contact_key,
            contact_overflow_warning_emitted,
        )

    elif sid1 == GeoType.SPHERE and sid2 == GeoType.BOX:
        sphere_box(
            model_max_contacts,
            world_max_contacts,
            make_sphere(pose1, params1, gid1, bid1),
            make_box(pose2, params2, gid2, bid2),
            wid,
            threshold_12,
            margin_12,
            mu_12,
            restitution_12,
            angular_12,
            contact_model_num,
            contact_world_num,
            contact_wid,
            contact_cid,
            contact_gid_AB,
            contact_bid_AB,
            contact_position_A,
            contact_position_B,
            contact_gapfunc,
            contact_frame,
            contact_material,
            contact_angular_friction,
            contact_key,
            contact_overflow_warning_emitted,
        )

    elif sid1 == GeoType.SPHERE and sid2 == GeoType.ELLIPSOID:
        sphere_ellipsoid()

    elif sid1 == GeoType.CYLINDER and sid2 == GeoType.CYLINDER:
        cylinder_cylinder()

    elif sid1 == GeoType.CYLINDER and sid2 == GeoType.CONE:
        cylinder_cone()

    elif sid1 == GeoType.CYLINDER and sid2 == GeoType.CAPSULE:
        cylinder_capsule()

    elif sid1 == GeoType.CYLINDER and sid2 == GeoType.BOX:
        cylinder_box()

    elif sid1 == GeoType.CYLINDER and sid2 == GeoType.ELLIPSOID:
        cylinder_ellipsoid()

    elif sid1 == GeoType.CONE and sid2 == GeoType.CONE:
        cone_cone()

    elif sid1 == GeoType.CONE and sid2 == GeoType.CAPSULE:
        cone_capsule()

    elif sid1 == GeoType.CONE and sid2 == GeoType.BOX:
        cone_box()

    elif sid1 == GeoType.CONE and sid2 == GeoType.ELLIPSOID:
        cone_ellipsoid()

    elif sid1 == GeoType.CAPSULE and sid2 == GeoType.CAPSULE:
        capsule_capsule(
            model_max_contacts,
            world_max_contacts,
            make_capsule(pose1, params1, gid1, bid1),
            make_capsule(pose2, params2, gid2, bid2),
            wid,
            threshold_12,
            margin_12,
            mu_12,
            restitution_12,
            angular_12,
            contact_model_num,
            contact_world_num,
            contact_wid,
            contact_cid,
            contact_gid_AB,
            contact_bid_AB,
            contact_position_A,
            contact_position_B,
            contact_gapfunc,
            contact_frame,
            contact_material,
            contact_angular_friction,
            contact_key,
            contact_overflow_warning_emitted,
        )

    elif sid1 == GeoType.CAPSULE and sid2 == GeoType.BOX:
        capsule_box(
            model_max_contacts,
            world_max_contacts,
            make_capsule(pose1, params1, gid1, bid1),
            make_box(pose2, params2, gid2, bid2),
            wid,
            threshold_12,
            margin_12,
            mu_12,
            restitution_12,
            angular_12,
            contact_model_num,
            contact_world_num,
            contact_wid,
            contact_cid,
            contact_gid_AB,
            contact_bid_AB,
            contact_position_A,
            contact_position_B,
            contact_gapfunc,
            contact_frame,
            contact_material,
            contact_angular_friction,
            contact_key,
            contact_overflow_warning_emitted,
        )

    elif sid1 == GeoType.CAPSULE and sid2 == GeoType.ELLIPSOID:
        capsule_ellipsoid()

    elif sid1 == GeoType.BOX and sid2 == GeoType.BOX:
        box_box(
            model_max_contacts,
            world_max_contacts,
            make_box(pose1, params1, gid1, bid1),
            make_box(pose2, params2, gid2, bid2),
            wid,
            threshold_12,
            margin_12,
            mu_12,
            restitution_12,
            angular_12,
            contact_model_num,
            contact_world_num,
            contact_wid,
            contact_cid,
            contact_gid_AB,
            contact_bid_AB,
            contact_position_A,
            contact_position_B,
            contact_gapfunc,
            contact_frame,
            contact_material,
            contact_angular_friction,
            contact_key,
            contact_overflow_warning_emitted,
        )

    elif sid1 == GeoType.BOX and sid2 == GeoType.ELLIPSOID:
        box_ellipsoid()

    elif sid1 == GeoType.ELLIPSOID and sid2 == GeoType.ELLIPSOID:
        ellipsoid_ellipsoid()

    # Plane collisions (plane is always geometry 1, other shapes are geometry 2)
    elif sid1 == GeoType.PLANE and sid2 == GeoType.SPHERE:
        plane_sphere(
            model_max_contacts,
            world_max_contacts,
            make_plane(pose1, params1, gid1, bid1),
            make_sphere(pose2, params2, gid2, bid2),
            wid,
            threshold_12,
            margin_12,
            mu_12,
            restitution_12,
            angular_12,
            contact_model_num,
            contact_world_num,
            contact_wid,
            contact_cid,
            contact_gid_AB,
            contact_bid_AB,
            contact_position_A,
            contact_position_B,
            contact_gapfunc,
            contact_frame,
            contact_material,
            contact_angular_friction,
            contact_key,
            contact_overflow_warning_emitted,
        )

    elif sid1 == GeoType.PLANE and sid2 == GeoType.BOX:
        plane_box(
            model_max_contacts,
            world_max_contacts,
            make_plane(pose1, params1, gid1, bid1),
            make_box(pose2, params2, gid2, bid2),
            wid,
            threshold_12,
            margin_12,
            mu_12,
            restitution_12,
            angular_12,
            contact_model_num,
            contact_world_num,
            contact_wid,
            contact_cid,
            contact_gid_AB,
            contact_bid_AB,
            contact_position_A,
            contact_position_B,
            contact_gapfunc,
            contact_frame,
            contact_material,
            contact_angular_friction,
            contact_key,
            contact_overflow_warning_emitted,
        )

    elif sid1 == GeoType.PLANE and sid2 == GeoType.ELLIPSOID:
        plane_ellipsoid(
            model_max_contacts,
            world_max_contacts,
            make_plane(pose1, params1, gid1, bid1),
            make_ellipsoid(pose2, params2, gid2, bid2),
            wid,
            threshold_12,
            margin_12,
            mu_12,
            restitution_12,
            angular_12,
            contact_model_num,
            contact_world_num,
            contact_wid,
            contact_cid,
            contact_gid_AB,
            contact_bid_AB,
            contact_position_A,
            contact_position_B,
            contact_gapfunc,
            contact_frame,
            contact_material,
            contact_angular_friction,
            contact_key,
            contact_overflow_warning_emitted,
        )

    elif sid1 == GeoType.PLANE and sid2 == GeoType.CAPSULE:
        plane_capsule(
            model_max_contacts,
            world_max_contacts,
            make_plane(pose1, params1, gid1, bid1),
            make_capsule(pose2, params2, gid2, bid2),
            wid,
            threshold_12,
            margin_12,
            mu_12,
            restitution_12,
            angular_12,
            contact_model_num,
            contact_world_num,
            contact_wid,
            contact_cid,
            contact_gid_AB,
            contact_bid_AB,
            contact_position_A,
            contact_position_B,
            contact_gapfunc,
            contact_frame,
            contact_material,
            contact_angular_friction,
            contact_key,
            contact_overflow_warning_emitted,
        )

    elif sid1 == GeoType.PLANE and sid2 == GeoType.CYLINDER:
        plane_cylinder(
            model_max_contacts,
            world_max_contacts,
            make_plane(pose1, params1, gid1, bid1),
            make_cylinder(pose2, params2, gid2, bid2),
            wid,
            threshold_12,
            margin_12,
            mu_12,
            restitution_12,
            angular_12,
            contact_model_num,
            contact_world_num,
            contact_wid,
            contact_cid,
            contact_gid_AB,
            contact_bid_AB,
            contact_position_A,
            contact_position_B,
            contact_gapfunc,
            contact_frame,
            contact_material,
            contact_angular_friction,
            contact_key,
            contact_overflow_warning_emitted,
        )


###
# Kernel Launcher
###


def primitive_narrowphase(
    model: ModelKamino,
    data: DataKamino,
    candidates: CollisionCandidatesData,
    contacts: ContactsKaminoData,
    contact_overflow_warning_emitted: wp.array[wp.int32],
    default_gap: float | None = None,
):
    """
    Launches the narrow-phase collision detection kernel optimized for primitive shapes.

    Args:
        model: The model containing the collision geometries.
        data: The data containing the current state of the geometries.
        candidates: The collision container holding collision pairs.
        contacts: The contacts container to store detected contacts.
        contact_overflow_warning_emitted: Overflow diagnostic flag.
        default_gap: Default detection gap [m] applied as a floor to per-geometry gaps.
            If None, ``0.0`` is used.
    """
    if default_gap is None:
        default_gap = 0.0
    if not isinstance(default_gap, float):
        raise TypeError("default_gap must be of type `float`")

    wp.launch(
        _primitive_narrowphase,
        dim=candidates.num_model_geom_pairs,
        inputs=[
            wp.float32(default_gap),
            model.geoms.bid,
            model.geoms.type,
            model.geoms.params,
            model.geoms.gap,
            model.geoms.margin,
            data.geoms.pose,
            model.bodies.is_immovable,
            candidates.model_num_collisions,
            candidates.wid,
            candidates.geom_pair,
            contacts.model_max_contacts,
            contacts.world_max_contacts,
            model._model.shape_material_restitution,
            model._model.shape_material_mu,
            model.material_pair_table,
            model.shape_material_id,
            contact_overflow_warning_emitted,
        ],
        outputs=[
            contacts.model_active_contacts,
            contacts.world_active_contacts,
            contacts.wid,
            contacts.cid,
            contacts.gid_AB,
            contacts.bid_AB,
            contacts.position_A,
            contacts.position_B,
            contacts.gapfunc,
            contacts.frame,
            contacts.material,
            contacts.angular_friction,
            contacts.key,
        ],
        device=model.device,
    )
