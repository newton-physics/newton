# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import TYPE_CHECKING

import warp as wp

from ..core import MAXVAL
from .flags import ShapeFlags
from .types import Gaussian, GeoType

if TYPE_CHECKING:
    from ..sim import Model, State


BVH_SHAPE_INACTIVE = wp.constant(wp.uint32(0xFFFFFFFF))
SHAPE_BOUNDS_BLOCK_DIM = 256
_SHAPE_FLAG_VISIBLE = wp.constant(wp.int32(int(ShapeFlags.VISIBLE)))


@wp.func
def compute_box_bounds(transform: wp.transformf, size: wp.vec3f) -> tuple[wp.vec3f, wp.vec3f]:
    """World-space bounds of a box centered at the origin of ``transform`` with half extents ``size``."""
    center = wp.transform_get_translation(transform)
    rotation = wp.quat_to_matrix(wp.transform_get_rotation(transform))
    half = wp.abs(size)
    # A box reaches the sum of its rotated axes' absolute components along each world axis.
    extent = wp.vec3f(
        wp.dot(wp.abs(rotation[0]), half), wp.dot(wp.abs(rotation[1]), half), wp.dot(wp.abs(rotation[2]), half)
    )
    return center - extent, center + extent


@wp.func
def compute_shape_bounds(
    transform: wp.transformf, scale: wp.vec3f, shape_min_bounds: wp.vec3f, shape_max_bounds: wp.vec3f
) -> tuple[wp.vec3f, wp.vec3f]:
    """World-space bounds of a shape with the given local bounds, before ``scale``."""
    center = wp.cw_mul(0.5 * (shape_min_bounds + shape_max_bounds), scale)
    size = wp.cw_mul(0.5 * (shape_max_bounds - shape_min_bounds), scale)
    return compute_box_bounds(wp.transform_multiply(transform, wp.transformf(center, wp.quat_identity())), size)


@wp.func
def compute_sphere_bounds(pos: wp.vec3f, radius: wp.float32) -> tuple[wp.vec3f, wp.vec3f]:
    return pos - wp.vec3f(radius), pos + wp.vec3f(radius)


@wp.func
def compute_capsule_bounds(transform: wp.transformf, size: wp.vec3f) -> tuple[wp.vec3f, wp.vec3f]:
    radius = size[0]
    half_length = size[1]
    extent = wp.vec3f(radius, radius, half_length + radius)
    return compute_box_bounds(transform, extent)


@wp.func
def compute_cylinder_bounds(transform: wp.transformf, size: wp.vec3f) -> tuple[wp.vec3f, wp.vec3f]:
    radius = size[0]
    half_length = size[1]
    barrel_radius = size[2]
    radial_extent = radius
    if barrel_radius > 0.0:
        radial_extent += (half_length * half_length) / (
            barrel_radius + wp.sqrt(barrel_radius * barrel_radius - half_length * half_length)
        )
    extent = wp.vec3f(radial_extent, radial_extent, half_length)
    return compute_box_bounds(transform, extent)


@wp.func
def compute_cone_bounds(transform: wp.transformf, size: wp.vec3f) -> tuple[wp.vec3f, wp.vec3f]:
    extent = wp.vec3f(size[0], size[0], size[1])
    return compute_box_bounds(transform, extent)


@wp.func
def compute_plane_bounds(transform: wp.transformf, size: wp.vec3f) -> tuple[wp.vec3f, wp.vec3f]:
    # If plane size is non-positive, treat as infinite plane and use a large default extent
    size_scale = wp.max(size[0], size[1]) * 2.0
    if size[0] <= 0.0 or size[1] <= 0.0:
        size_scale = 1000.0

    min_bound, max_bound = compute_box_bounds(transform, wp.vec3f(size_scale, size_scale, 0.0))
    extent = wp.vec3f(0.1)
    return min_bound - extent, max_bound + extent


@wp.func
def compute_ellipsoid_bounds(transform: wp.transformf, size: wp.vec3f) -> tuple[wp.vec3f, wp.vec3f]:
    center = wp.transform_get_translation(transform)
    rotation = wp.quat_to_matrix(wp.transform_get_rotation(transform))
    # An ellipsoid reaches the length of its scaled rotation row along each world axis.
    extent = wp.vec3f(
        wp.length(wp.cw_mul(rotation[0], size)),
        wp.length(wp.cw_mul(rotation[1], size)),
        wp.length(wp.cw_mul(rotation[2], size)),
    )
    return center - extent, center + extent


@wp.kernel(enable_backward=False)
def mark_inactive_bvh_shapes(
    variant_entries: wp.array[wp.int32],
    flags_mask: wp.int32,
    bvh_shape_enabled: wp.array[wp.uint32],
    shape_variant_shape: wp.array[wp.int32],
    shape_flags: wp.array[wp.int32],
    shape_opacity: wp.array[wp.float32],
    query_shapes: wp.array[wp.uint32],
):
    """Mark the BVH entries of a query's variant rows that are empty, or hold a shape with none of ``flags_mask``
    if it is nonzero, by :data:`BVH_SHAPE_INACTIVE`, and restore the others."""
    entry = variant_entries[wp.tid()]
    shape = bvh_shape_enabled[entry]
    s = wp.int32(shape)
    active = shape_variant_shape[s] >= 0
    if active and flags_mask != 0:
        flags = shape_flags[s]
        if shape_opacity.shape[0] > 0 and shape_opacity[s] <= 0.0:
            flags = flags & ~_SHAPE_FLAG_VISIBLE
        active = (flags & flags_mask) != 0
    query_shapes[entry] = wp.where(active, shape, BVH_SHAPE_INACTIVE)


@wp.func
def compute_gaussian_bounds(gaussians_data: Gaussian.Data, tid: wp.int32) -> tuple[wp.vec3f, wp.vec3f]:
    transform = gaussians_data.transforms[tid]
    scale = gaussians_data.scales[tid]

    mod = gaussians_data.min_response / wp.max(gaussians_data.opacities[tid], wp.float32(1e-6))
    min_response = wp.clamp(mod, wp.float32(1e-6), wp.float32(0.97))
    ks = wp.sqrt(wp.log(min_response) / wp.float32(-0.5))
    scale = wp.vec3f(scale[0] * ks, scale[1] * ks, scale[2] * ks)

    return compute_ellipsoid_bounds(transform, scale)


@wp.kernel(enable_backward=False)
def compute_gaussian_bvh_bounds(
    gaussians_data: Gaussian.Data,
    lowers: wp.array[wp.vec3f],
    uppers: wp.array[wp.vec3f],
):
    tid = wp.tid()
    lower, upper = compute_gaussian_bounds(gaussians_data, tid)
    lowers[tid] = lower
    uppers[tid] = upper


@wp.kernel(enable_backward=False)
def compute_shape_local_bounds(
    in_shape_type: wp.array[wp.int32],
    in_shape_ptr: wp.array[wp.handle],
    in_gaussians: wp.array[Gaussian.Data],
    out_bounds: wp.array2d[wp.vec3f],
):
    shape_index, lane = wp.tid()

    min_point = wp.vec3(MAXVAL)
    max_point = wp.vec3(-MAXVAL)

    if (
        in_shape_type[shape_index] == GeoType.MESH
        or in_shape_type[shape_index] == GeoType.CONVEX_MESH
        or in_shape_type[shape_index] == GeoType.HFIELD
    ):
        # Heightfields and convex meshes store mesh-backed geometry in shape_source_ptr.
        mesh = wp.mesh_get(in_shape_ptr[shape_index])
        for i in range(lane, mesh.points.shape[0], wp.block_dim()):
            min_point = wp.min(min_point, mesh.points[i])
            max_point = wp.max(max_point, mesh.points[i])

    elif in_shape_type[shape_index] == GeoType.GAUSSIAN:
        gaussian_id = int(in_shape_ptr[shape_index])
        for i in range(lane, in_gaussians[gaussian_id].num_points, wp.block_dim()):
            lower, upper = compute_gaussian_bounds(in_gaussians[gaussian_id], i)
            min_point = wp.min(min_point, lower)
            max_point = wp.max(max_point, upper)

    min_point = wp.tile_reduce(wp.min, wp.tile(min_point, preserve_type=True))[0]
    max_point = wp.tile_reduce(wp.max, wp.tile(max_point, preserve_type=True))[0]

    if lane == 0:
        out_bounds[shape_index, 0] = min_point
        out_bounds[shape_index, 1] = max_point


@wp.func
def shape_world_transform(
    body_transforms: wp.array[wp.transform],
    shape_body: wp.array[wp.int32],
    shape_transform: wp.array[wp.transformf],
    shape: wp.int32,
) -> wp.transformf:
    body = shape_body[shape]
    if body < 0:
        return shape_transform[shape]
    return wp.mul(body_transforms[body], shape_transform[shape])


@wp.kernel(enable_backward=False)
def compute_shape_world_transforms(
    body_transforms: wp.array[wp.transform],
    shape_body: wp.array[wp.int32],
    shape_transform: wp.array[wp.transformf],
    out_transforms: wp.array[wp.transformf],
):
    shape = wp.tid()
    out_transforms[shape] = shape_world_transform(body_transforms, shape_body, shape_transform, shape)


@wp.func
def bvh_group(world: wp.int32, world_count: wp.int32) -> wp.int32:
    """BVH group of an item: its world, or the last group if global."""
    return wp.where(world < 0, world_count, world)


def create_shape_bvh_bounds_kernel(compute_groups: bool) -> wp.Kernel:
    """Create the kernel that computes the world transform and bounds of each shape in the BVH.

    Builds also compute the BVH groups; refits keep them.
    """

    @wp.kernel(enable_backward=False)
    def compute_shape_bvh_bounds(
        shape_enabled: wp.array[wp.uint32],
        shape_types: wp.array[wp.int32],
        shape_sizes: wp.array[wp.vec3f],
        body_transforms: wp.array[wp.transform],
        shape_body: wp.array[wp.int32],
        shape_transform: wp.array[wp.transformf],
        shape_bounds: wp.array2d[wp.vec3f],
        out_shape_world_transforms: wp.array[wp.transformf],
        out_bvh_lowers: wp.array[wp.vec3f],
        out_bvh_uppers: wp.array[wp.vec3f],
        shape_world: wp.array[wp.int32],
        world_count: wp.int32,
        out_bvh_groups: wp.array[wp.int32],
    ):
        entry = wp.tid()
        shape_index = wp.int32(shape_enabled[entry])
        transform = shape_world_transform(body_transforms, shape_body, shape_transform, shape_index)
        out_shape_world_transforms[shape_index] = transform
        size = shape_sizes[shape_index]
        geom_type = shape_types[shape_index]

        lower = wp.vec3f()
        upper = wp.vec3f()

        if geom_type == GeoType.SPHERE:
            lower, upper = compute_sphere_bounds(wp.transform_get_translation(transform), size[0])
        elif geom_type == GeoType.CAPSULE:
            lower, upper = compute_capsule_bounds(transform, size)
        elif geom_type == GeoType.CYLINDER:
            lower, upper = compute_cylinder_bounds(transform, size)
        elif geom_type == GeoType.CONE:
            lower, upper = compute_cone_bounds(transform, size)
        elif geom_type == GeoType.PLANE:
            lower, upper = compute_plane_bounds(transform, size)
        elif geom_type == GeoType.ELLIPSOID:
            lower, upper = compute_ellipsoid_bounds(transform, size)
        elif geom_type == GeoType.BOX:
            lower, upper = compute_box_bounds(transform, size)
        elif (
            geom_type == GeoType.MESH
            or geom_type == GeoType.CONVEX_MESH
            or geom_type == GeoType.HFIELD
            or geom_type == GeoType.GAUSSIAN
        ):
            min_bounds = shape_bounds[shape_index, 0]
            max_bounds = shape_bounds[shape_index, 1]
            lower, upper = compute_shape_bounds(transform, size, min_bounds, max_bounds)

        out_bvh_lowers[entry] = lower
        out_bvh_uppers[entry] = upper
        if wp.static(compute_groups):
            out_bvh_groups[entry] = bvh_group(shape_world[shape_index], world_count)

    return compute_shape_bvh_bounds


def create_particle_bvh_bounds_kernel(compute_groups: bool) -> wp.Kernel:
    """Create the particle BVH bounds kernel. Builds also compute the BVH groups; refits keep them."""

    @wp.kernel(enable_backward=False)
    def compute_particle_bvh_bounds(
        particle_position: wp.array[wp.vec3f],
        particle_radius: wp.array[wp.float32],
        out_bvh_lowers: wp.array[wp.vec3f],
        out_bvh_uppers: wp.array[wp.vec3f],
        particle_world: wp.array[wp.int32],
        world_count: wp.int32,
        out_bvh_groups: wp.array[wp.int32],
    ):
        particle = wp.tid()
        lower, upper = compute_sphere_bounds(particle_position[particle], particle_radius[particle])
        out_bvh_lowers[particle] = lower
        out_bvh_uppers[particle] = upper
        if wp.static(compute_groups):
            out_bvh_groups[particle] = bvh_group(particle_world[particle], world_count)

    return compute_particle_bvh_bounds


compute_shape_bvh_bounds = create_shape_bvh_bounds_kernel(compute_groups=False)
compute_shape_bvh_bounds_and_groups = create_shape_bvh_bounds_kernel(compute_groups=True)
compute_particle_bvh_bounds = create_particle_bvh_bounds_kernel(compute_groups=False)
compute_particle_bvh_bounds_and_groups = create_particle_bvh_bounds_kernel(compute_groups=True)


@wp.kernel(enable_backward=False)
def compute_bvh_group_roots(bvh_id: wp.handle, out_bvh_group_roots: wp.array[wp.int32]):
    tid = wp.tid()
    out_bvh_group_roots[tid] = wp.bvh_get_group_root(bvh_id, tid)


def launch_shape_bvh_bounds(
    model: Model,
    state: State,
    lowers: wp.array[wp.vec3f],
    uppers: wp.array[wp.vec3f],
    groups: wp.array[wp.int32] | None = None,
) -> None:
    """Compute ``model.bvh_shape_world_transforms`` and the shape BVH bounds, and the BVH groups if ``groups`` is given."""
    wp.launch(
        kernel=compute_shape_bvh_bounds if groups is None else compute_shape_bvh_bounds_and_groups,
        dim=model.bvh_shape_count_enabled,
        inputs=[
            model.bvh_shape_enabled,
            model.shape_type,
            model.shape_scale,
            state.body_q,
            model.shape_body,
            model.shape_transform,
            model.bvh_shape_bounds,
            model.bvh_shape_world_transforms,
            lowers,
            uppers,
            model.shape_world,
            model.world_count,
            groups,
        ],
        device=model.device,
    )


def launch_mark_inactive_bvh_shapes(model: Model) -> None:
    """Mark the BVH entries of variant rows that each query skips now in ``model._bvh_query_shapes``."""
    if not model._bvh_query_variants:
        return
    opacity = model.shape_opacity
    if opacity is None:
        opacity = wp.empty(0, dtype=wp.float32, device=model.device)
    for name, (entries, flags) in model._bvh_query_variants.items():
        wp.launch(
            kernel=mark_inactive_bvh_shapes,
            dim=len(entries),
            inputs=[
                entries,
                flags,
                model.bvh_shape_enabled,
                model._shape_variant_shape,
                model.shape_flags,
                opacity,
            ],
            outputs=[model._bvh_query_shapes[name]],
            device=model.device,
        )


def launch_particle_bvh_bounds(
    model: Model,
    state: State,
    lowers: wp.array[wp.vec3f],
    uppers: wp.array[wp.vec3f],
    groups: wp.array[wp.int32] | None = None,
) -> None:
    """Compute the particle BVH bounds into ``lowers``/``uppers``, and the BVH groups if ``groups`` is given."""
    wp.launch(
        kernel=compute_particle_bvh_bounds if groups is None else compute_particle_bvh_bounds_and_groups,
        dim=state.particle_count,
        inputs=[
            state.particle_q,
            model.particle_radius,
            lowers,
            uppers,
            model.particle_world,
            model.world_count,
            groups,
        ],
        device=model.device,
    )
