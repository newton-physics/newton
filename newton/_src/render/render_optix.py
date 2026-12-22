# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Camera traversal of :attr:`Model.optix_shapes`, with the Warp traversal signatures.

``bvh_shapes_id`` is the ``wp.uint64`` traversable ID of the OptiX instance structure.
``bvh_shapes_group_roots`` holds flattened :attr:`OptixShapes.world_planes`.
The other Warp BVH arguments are unused.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import warp as wp

from ..geometry import Gaussian, GeoType, raycast
from . import raytrace
from .types import MeshData, RenderConfig

if TYPE_CHECKING:
    from ..geometry.optix import OptixShapes


def create_closest_hit(config: RenderConfig, shapes: OptixShapes) -> wp.Function:
    from ..geometry.optix import wo, world_ray  # noqa: PLC0415

    grid, extent, world_count = shapes.grid, shapes.extent, shapes.world_count
    shape_count = shapes.shape_types.shape[0]
    # Warp retains kernel closures. Capture only the constants needed for traversal.
    global_planes = shapes.planes
    planes_per_world = shapes.world_planes.shape[1]
    has_instances = shapes.has_instances
    traversal_count = 2 if config.enable_global_world and shapes.has_global_instances else 1

    @wp.func
    def plane_hit(
        hit: raytrace.ClosestHit,
        si: int,
        shape_sizes: wp.array[wp.vec3f],
        shape_transforms: wp.array[wp.transformf],
        origin: wp.vec3f,
        direction: wp.vec3f,
    ) -> raytrace.ClosestHit:
        distance, normal = raycast.ray_intersect_shape(
            shape_transforms[si],
            shape_sizes[si],
            GeoType.PLANE,
            origin,
            direction,
            wp.static(config.enable_backface_culling),
        )
        if distance >= 0.0 and distance < hit.distance:
            hit.distance = distance
            hit.normal = normal
            hit.shape_index = wp.uint32(si)
            hit.bary_u = 0.0
            hit.bary_v = 0.0
            hit.face_idx = -1
        return hit

    @wp.func
    def closest_hit_shape(
        hit: raytrace.ClosestHit,
        bvh_shapes_size: wp.int32,
        bvh_shapes_id: wp.uint64,
        bvh_shapes_group_roots: wp.array[wp.int32],
        world_index: wp.int32,
        shape_enabled: wp.array[wp.uint32],
        shape_types: wp.array[wp.int32],
        shape_sizes: wp.array[wp.vec3f],
        shape_transforms: wp.array[wp.transformf],
        shape_source_ptr: wp.array[wp.handle],
        shape_mesh_data_ids: wp.array[wp.int32],
        mesh_data: wp.array[MeshData],
        gaussians_data: wp.array[Gaussian.Data],
        origin: wp.vec3f,
        direction: wp.vec3f,
        camera_forward: wp.vec3f,
    ) -> raytrace.ClosestHit:
        # Planes first: a nearer hit shortens the traversals.
        if wp.static(config.enable_global_world):
            for p in range(wp.static(len(global_planes))):
                hit = plane_hit(hit, wp.static(global_planes[p]), shape_sizes, shape_transforms, origin, direction)
        for p in range(wp.static(planes_per_world)):
            si = bvh_shapes_group_roots[world_index * wp.static(planes_per_world) + p]
            if si >= 0:
                hit = plane_hit(hit, si, shape_sizes, shape_transforms, origin, direction)
        # Unrolled: dynamic traversal loops miscompile with warp-optix 0.3.0.
        for i in range(wp.static(traversal_count)):
            world = wp.where(i == 1, wp.static(world_count), world_index)
            packed_origin, interval, mask = world_ray(
                shape_transforms,
                wp.static(shape_count),
                wp.static(world_count),
                wp.static(grid),
                wp.static(extent),
                world,
                origin,
                direction,
                hit.distance,
            )
            if wp.static(has_instances) and interval[1] >= interval[0]:
                flags = wp.uint32(0)
                if wp.static(config.enable_backface_culling):
                    flags = wp.uint32(wp.static(int(wo.RayFlags.CULL_BACK_FACING_TRIANGLES)))
                query = wo.accel_query_ray(
                    bvh_shapes_id, packed_origin, direction, interval[1], interval[0], mask, flags
                )
                if query.result:
                    if query.t < hit.distance:
                        si = int(query.instance_id)
                        hit.distance = query.t
                        hit.shape_index = wp.uint32(si)
                        if shape_types[si] == GeoType.MESH:
                            mesh = shape_source_ptr[si]
                            face = int(query.primitive_index)
                            u = 1.0 - query.u - query.v
                            v = query.u
                            mesh_data_id = shape_mesh_data_ids[si]
                            smooth = False
                            if mesh_data_id > -1:
                                smooth = mesh_data[mesh_data_id].normals.shape[0] > 0
                            # Vertex normals replace the face normal, so only compute it without them.
                            normal = wp.vec3f(0.0)
                            if not smooth:
                                normal = raycast.safe_div_vec3(wp.mesh_eval_face_normal(mesh, face), shape_sizes[si])
                            hit.normal = raytrace._mesh_hit_normal(
                                shape_transforms[si], shape_sizes[si], mesh, mesh_data_id, mesh_data, normal, face, u, v
                            )
                            hit.bary_u = u
                            hit.bary_v = v
                            hit.face_idx = face
                        else:
                            _distance, normal = raycast.ray_intersect_shape(
                                shape_transforms[si],
                                shape_sizes[si],
                                shape_types[si],
                                origin,
                                direction,
                                wp.static(config.enable_backface_culling),
                            )
                            hit.normal = normal
                            hit.bary_u = 0.0
                            hit.bary_v = 0.0
                            hit.face_idx = -1
        return hit

    return closest_hit_shape


def create_first_hit(config: RenderConfig, shapes: OptixShapes) -> wp.Function:
    from ..geometry.optix import wo, world_ray  # noqa: PLC0415

    grid, extent, world_count = shapes.grid, shapes.extent, shapes.world_count
    shape_count = shapes.shape_types.shape[0]
    global_planes = shapes.planes
    planes_per_world = shapes.world_planes.shape[1]
    has_instances = shapes.has_instances
    traversal_count = 2 if config.enable_global_world and shapes.has_global_instances else 1

    @wp.func
    def plane_blocks(
        si: int,
        shape_sizes: wp.array[wp.vec3f],
        shape_transforms: wp.array[wp.transformf],
        origin: wp.vec3f,
        direction: wp.vec3f,
        max_dist: wp.float32,
    ) -> wp.bool:
        distance, _normal = raycast.ray_intersect_shape_no_normal(
            shape_transforms[si],
            shape_sizes[si],
            GeoType.PLANE,
            origin,
            direction,
            wp.static(config.enable_backface_culling),
        )
        return distance >= 0.0 and distance < max_dist

    @wp.func
    def first_hit_shape(
        bvh_shapes_size: wp.int32,
        bvh_shapes_id: wp.uint64,
        bvh_shapes_group_roots: wp.array[wp.int32],
        world_index: wp.int32,
        shape_enabled: wp.array[wp.uint32],
        shape_types: wp.array[wp.int32],
        shape_sizes: wp.array[wp.vec3f],
        shape_transforms: wp.array[wp.transformf],
        shape_source_ptr: wp.array[wp.handle],
        origin: wp.vec3f,
        direction: wp.vec3f,
        max_dist: wp.float32,
    ) -> wp.bool:
        if wp.static(config.enable_global_world):
            for p in range(wp.static(len(global_planes))):
                if plane_blocks(
                    wp.static(global_planes[p]), shape_sizes, shape_transforms, origin, direction, max_dist
                ):
                    return True
        for p in range(wp.static(planes_per_world)):
            si = bvh_shapes_group_roots[world_index * wp.static(planes_per_world) + p]
            if si >= 0:
                if plane_blocks(si, shape_sizes, shape_transforms, origin, direction, max_dist):
                    return True
        # Unrolled: dynamic traversal loops miscompile with warp-optix 0.3.0.
        for i in range(wp.static(traversal_count)):
            world = wp.where(i == 1, wp.static(world_count), world_index)
            packed_origin, interval, mask = world_ray(
                shape_transforms,
                wp.static(shape_count),
                wp.static(world_count),
                wp.static(grid),
                wp.static(extent),
                world,
                origin,
                direction,
                max_dist,
            )
            if wp.static(has_instances) and interval[1] >= interval[0]:
                if wo.accel_query_ray_anyhit(bvh_shapes_id, packed_origin, direction, interval[1], interval[0], mask):
                    return True
        return False

    return first_hit_shape
