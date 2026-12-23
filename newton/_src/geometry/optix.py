# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""OptiX shape acceleration, built alongside the shape BVH.

Used by :meth:`Model.bvh_build_shapes` and :meth:`Model.bvh_refit_shapes` with ``backend="optix"``. Importing this module
requires the ``newton[optix]`` extra, so import it lazily.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import warp as wp
import warp_optix as wo

from . import raycast
from .bvh import compute_shape_world_transforms, launch_shape_bvh_bounds, launch_shape_local_bounds
from .flags import ShapeFlags
from .types import GeoType

if TYPE_CHECKING:
    from ..sim import Model, State

# Raygen register cap: the occupancy gain outweighs the extra spills.
_MAX_REGISTERS = 80


class UnsupportedError(RuntimeError):
    """OptiX cannot trace this model on its device."""


@dataclass
class OptixShapes:
    """OptiX instance acceleration over a model's shapes, with one cell per world.

    Each world's shapes are packed into a cube of half-width :attr:`extent`, spaced ``3.5 * extent``
    apart, and rays are clipped to their world's cube. The cell grid, world count and extent are fixed
    when the shapes are built, so kernels compile them in. Planes are intersected analytically, filtered
    by the ray's world.
    """

    id: int
    """Traversable handle of :attr:`accel`, or 0 without instances."""
    accel: wo.Accel | None
    """Instance acceleration structure over all worlds."""
    geometry: list[wo.Accel]
    """Triangle and primitive acceleration structures shared by the instances."""
    shape_types: wp.array[wp.int32]
    """Shape types, with convex hulls and heightfields traced as meshes, shape ``[shape_count]``."""
    shape_world_transforms: wp.array[wp.transformf]
    """World-space shape transforms, shape ``[shape_count]``."""
    shape_radii: wp.array[wp.float32]
    """Bounding sphere radius of each shape about its origin [m], shape ``[shape_count]``."""
    shape_traversables: wp.array[wp.uint64]
    """OptiX traversable IDs in the ``wp.uint64`` type required by warp-optix, shape ``[shape_count]``."""
    instance_shapes: wp.array[wp.int32]
    """Shape index of each instance."""
    instances: wp.array[wo.Instance]
    """OptiX instance of each shape in :attr:`instance_shapes`."""
    planes: tuple[int, ...]
    """Global planes."""
    world_planes: wp.array2d[wp.int32]
    """Planes of each world, padded with -1, shape ``[world_count, max planes per world]``."""
    grid: int
    """Cells per axis of the world grid."""
    extent: float
    """Half-width of each world's cell [m]."""
    world_count: int
    """Number of worlds; the global world uses the cell after them."""
    has_global_instances: bool
    """Whether the global world's cell holds any instances."""
    out_of_cell: wp.array[wp.int32]
    """Set to 1 on the device when a refit hides a shape that left its cell; cleared by a rebuild, shape ``[1]``."""
    pipelines: dict = field(default_factory=dict)
    """Camera and raycast pipelines compiled for these shapes."""

    @property
    def has_instances(self) -> bool:
        return self.instance_shapes.shape[0] > 0


@wp.func
def world_offset(world: int, grid: int, extent: float) -> wp.vec3:
    center = float(grid - 1) * 0.5
    cell = wp.vec3(float(world % grid), float((world // grid) % grid), float(world // (grid * grid)))
    return (cell - wp.vec3(center)) * (3.5 * extent)


@wp.func
def ray_interval(origin: wp.vec3, direction: wp.vec3, extent: float, max_distance: float) -> wp.vec2:
    """Clip traversal to one cell, including rays whose origins lie outside it."""
    near = float(0.0)
    far = max_distance
    for axis in range(3):
        if direction[axis] != 0.0:
            a = (-extent - origin[axis]) / direction[axis]
            b = (extent - origin[axis]) / direction[axis]
            near = wp.max(near, wp.min(a, b))
            far = wp.min(far, wp.max(a, b))
        elif wp.abs(origin[axis]) > extent:
            far = -1.0
    return wp.vec2(near, far)


@wp.func
def primitive_half_extents(kind: int, size: wp.vec3) -> wp.vec3:
    """Half extents that scale the shared unit cube to an analytic shape's bounds."""
    if kind == GeoType.SPHERE:
        return wp.vec3(size[0])
    if kind == GeoType.CAPSULE:
        return wp.vec3(size[0], size[0], size[0] + size[1])
    if kind == GeoType.CYLINDER or kind == GeoType.CONE:
        radius = size[0]
        if kind == GeoType.CYLINDER and size[2] > 0.0:
            radius += size[2] - wp.sqrt(wp.max(0.0, size[2] * size[2] - size[1] * size[1]))
        return wp.vec3(radius, radius, size[1])
    return size


@wp.kernel(enable_backward=False)
def compute_optix_shape_instances(
    grid: wp.int32,
    extent: wp.float32,
    world_count: wp.int32,
    instance_shapes: wp.array[wp.int32],
    shape_world: wp.array[wp.int32],
    shape_types: wp.array[wp.int32],
    shape_sizes: wp.array[wp.vec3],
    shape_radii: wp.array[wp.float32],
    shape_transforms: wp.array[wp.transformf],
    shape_traversables: wp.array[wp.uint64],
    out_instances: wp.array[wo.Instance],
    out_of_cell: wp.array[wp.int32],
):
    i = wp.tid()
    si = instance_shapes[i]
    kind = shape_types[si]
    size = shape_sizes[si]
    world = wp.where(shape_world[si] < 0, world_count, shape_world[si])
    transform = shape_transforms[si]
    rotation = wp.quat_to_matrix(wp.transform_get_rotation(transform))
    center = wp.transform_get_translation(transform)
    half = primitive_half_extents(kind, size)
    mask = int(255)
    if wp.max(wp.abs(center)) + shape_radii[si] > extent:
        # Hide shapes that left their cell rather than let them reach another world's.
        mask = 0
        out_of_cell[0] = 1
    out_instances[i] = wo.make_instance(
        rotation @ wp.diag(half),
        center + world_offset(world, grid, extent),
        shape_traversables[si],
        wp.uint32(si),
        wp.uint32(wp.where(kind == GeoType.MESH or kind == GeoType.BOX, 0, 1)),
        wp.uint32(mask),
        # Boxes keep the analytic box's behavior: their inside faces are visible with culling.
        wp.uint32(
            wp.where(
                kind == GeoType.BOX,
                wp.static(int(wo.InstanceFlags.DISABLE_ANYHIT | wo.InstanceFlags.DISABLE_TRIANGLE_FACE_CULLING)),
                wp.static(int(wo.InstanceFlags.DISABLE_ANYHIT)),
            )
        ),
    )


def check_supported(model: Model) -> None:
    """Raise :class:`UnsupportedError` if OptiX cannot trace the model's shapes on its device."""
    if not model.device.is_cuda:
        raise UnsupportedError("The OptiX backend requires a CUDA device")
    try:
        wo.get_context(model.device)
    except Exception as exc:
        raise UnsupportedError(f"OptiX is not supported on {model.device}: {exc}") from exc
    if model.shape_count >= 1 << 24:
        raise UnsupportedError("OptiX shape instance IDs must fit in 24 bits")
    if model._variant_shape_source:
        raise UnsupportedError("The OptiX backend does not support shape variants")
    if model.shape_count and np.any(model.shape_type.numpy() == GeoType.GAUSSIAN):
        raise UnsupportedError("The OptiX backend does not support Gaussian shapes")


def build_shape_geometry(
    model: Model, shapes: np.ndarray, shape_types: np.ndarray
) -> tuple[list[wo.Accel], wp.array[wp.uint64]]:
    """Build the triangle structures of the meshes used by ``shapes``, a triangle cube for boxes, and the
    other primitives' unit cube."""
    sources = model.shape_source_ptr.numpy()
    geometry = []
    mesh_ids = {}
    used_meshes = set(sources[shapes[shape_types[shapes] == GeoType.MESH]].tolist())
    for mesh in [*model._mesh_keep_alive, *model.heightfield_meshes]:
        if mesh.id in used_meshes and mesh.id not in mesh_ids:
            geometry.append(wo.Accel([wo.triangles(mesh.points, mesh.indices)], compact=True))
            mesh_ids[mesh.id] = geometry[-1].id
    # Boxes are traced as hardware triangles: the unit cube, wound outward.
    corners = wp.array(
        [[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=wp.vec3, device=model.device
    )
    faces = [0, 1, 3, 0, 3, 2, 4, 6, 7, 4, 7, 5, 0, 4, 5, 0, 5, 1, 2, 3, 7, 2, 7, 6, 0, 2, 6, 0, 6, 4, 1, 5, 7, 1, 7, 3]
    box = wo.Accel([wo.triangles(corners, wp.array(faces, dtype=wp.int32, device=model.device))], compact=True)
    bounds = wp.array([[-1.001] * 3 + [1.001] * 3], dtype=float, device=model.device)
    primitive = wo.Accel([wo.aabbs(bounds=bounds)], compact=True)
    geometry += [box, primitive]
    traversables = np.zeros(model.shape_count, dtype=np.uint64)
    for si in shapes:
        kind = shape_types[si]
        traversables[si] = (
            mesh_ids[int(sources[si])] if kind == GeoType.MESH else box.id if kind == GeoType.BOX else primitive.id
        )
    return geometry, wp.array(traversables, dtype=wp.uint64, device=model.device)


def launch_optix_shape_instances(model: Model, shapes: OptixShapes) -> None:
    """Write the instance of each shape in ``shapes`` from its current world transform."""
    wp.launch(
        kernel=compute_optix_shape_instances,
        dim=shapes.instance_shapes.shape[0],
        inputs=[
            shapes.grid,
            shapes.extent,
            shapes.world_count,
            shapes.instance_shapes,
            model.shape_world,
            shapes.shape_types,
            model.shape_scale,
            shapes.shape_radii,
            shapes.shape_world_transforms,
            shapes.shape_traversables,
            shapes.instances,
            shapes.out_of_cell,
        ],
        device=model.device,
    )


def build_shapes(model: Model, state: State, shape_flags: ShapeFlags, extent: float | None) -> OptixShapes:
    check_supported(model)
    device = model.device
    shape_count = model.shape_count

    enabled = np.flatnonzero(model._query_shape_flags() & int(shape_flags)).astype(np.int32)
    transforms = wp.zeros(shape_count, dtype=wp.transformf, device=device)
    lowers = wp.zeros(enabled.shape[0], dtype=wp.vec3f, device=device)
    uppers = wp.zeros(enabled.shape[0], dtype=wp.vec3f, device=device)
    if shape_count:
        launch_shape_bvh_bounds(
            model,
            state,
            wp.array(enabled.astype(np.uint32), dtype=wp.uint32, device=device),
            launch_shape_local_bounds(model, model.shape_type, model.shape_source_ptr),
            transforms,
            lowers,
            uppers,
        )

    types = model.shape_type.numpy() if shape_count else np.empty(0, dtype=np.int32)
    # Convex hulls and heightfields are traced as their triangle meshes.
    types = np.where(np.isin(types, (GeoType.CONVEX_MESH, GeoType.HFIELD)), GeoType.MESH, types).astype(np.int32)
    # Bounding spheres about the shape origins.
    origins = transforms.numpy()[enabled, :3]
    radii = np.zeros(shape_count, dtype=np.float32)
    radii[enabled] = np.linalg.norm(
        np.maximum(np.abs(lowers.numpy() - origins), np.abs(uppers.numpy() - origins)), axis=1
    )
    reach = np.abs(origins).max(axis=1, initial=0.0) + radii[enabled]
    # Planes are intersected analytically, outside the cells.
    plane = types[enabled] == GeoType.PLANE
    shape_world = model.shape_world.numpy() if shape_count else np.empty(0, dtype=np.int32)
    instance_shapes = enabled[~plane]
    world_plane_shapes = enabled[plane & (shape_world[enabled] >= 0)]
    world_plane_shapes = world_plane_shapes[np.argsort(shape_world[world_plane_shapes], kind="stable")]
    plane_worlds = shape_world[world_plane_shapes]
    world_planes = np.full((model.world_count, np.bincount(plane_worlds).max(initial=0)), -1, dtype=np.int32)
    world_planes[plane_worlds, np.arange(len(plane_worlds)) - np.searchsorted(plane_worlds, plane_worlds)] = (
        world_plane_shapes
    )
    grid = int(np.ceil((model.world_count + 1) ** (1.0 / 3.0)))
    while grid**3 < model.world_count + 1:
        grid += 1
    geometry, traversables = build_shape_geometry(model, enabled, types)
    shapes = OptixShapes(
        id=0,
        accel=None,
        geometry=geometry,
        shape_types=wp.array(types, dtype=wp.int32, device=device),
        shape_world_transforms=transforms,
        shape_traversables=traversables,
        instance_shapes=wp.array(instance_shapes, dtype=wp.int32, device=device),
        instances=wp.empty(len(instance_shapes), dtype=wo.Instance, device=device),
        shape_radii=wp.array(radii, dtype=wp.float32, device=device),
        planes=tuple(int(si) for si in enabled[plane & (shape_world[enabled] < 0)]),
        world_planes=wp.array(world_planes, dtype=wp.int32, device=device),
        # Room for shapes to move.
        extent=extent or max(2.0 * float(reach[~plane].max(initial=0.0)), 1.0),
        out_of_cell=wp.zeros(1, dtype=wp.int32, device=device),
        grid=grid,
        world_count=model.world_count,
        has_global_instances=bool(np.any(shape_world[instance_shapes] < 0)),
    )
    launch_optix_shape_instances(model, shapes)
    if shapes.has_instances:
        shapes.accel = wo.Accel(
            [wo.instances(shapes.instances, shapes.geometry)],
            flags=wo.BuildFlags.ALLOW_UPDATE | wo.BuildFlags.PREFER_FAST_BUILD,
        )
        shapes.id = shapes.accel.id
    return shapes


def refit_shapes(model: Model, state: State) -> None:
    if model.device.stream.is_capturing:
        raise RuntimeError("Model.bvh_refit_shapes(backend='optix') does not support CUDA graph capture")
    shapes = model.optix_shapes
    if model.shape_count:
        wp.launch(
            kernel=compute_shape_world_transforms,
            dim=model.shape_count,
            inputs=[state.body_q, model.shape_body, model.shape_transform, shapes.shape_world_transforms],
            device=model.device,
        )
    launch_optix_shape_instances(model, shapes)
    if shapes.accel is not None:
        shapes.accel.refit()


def create_pipeline(shapes: OptixShapes, kernel: wp.Kernel, *, enable_backface_culling: bool = False) -> wo.Pipeline:
    """Compile ``kernel`` as the ray generation program of a pipeline over ``shapes``."""

    @wp.kernel(module="unique", enable_backward=False)
    def intersect(
        shape_types: wp.array[wp.int32],
        shape_sizes: wp.array[wp.vec3],
    ):
        # The instance scales the unit cube to the shape, so scaling the object-space ray by
        # the half extents gives the shape-local ray with the same distance.
        si = int(wp.optix_get_instance_id())
        kind = shape_types[si]
        size = shape_sizes[si]
        half = primitive_half_extents(kind, size)
        distance, _normal = raycast.ray_intersect_shape_local(
            size,
            kind,
            wp.cw_mul(wp.optix_get_object_ray_origin(), half),
            wp.cw_mul(wp.optix_get_object_ray_direction(), half),
            wp.static(enable_backface_culling),
        )
        if distance >= wp.optix_get_ray_tmin():
            wp.optix_report_intersection(distance, wp.uint32(0), wp.uint32(0), wp.uint32(0))

    return wo.Pipeline(
        kernel,
        device=shapes.shape_types.device,
        sbt=wo.SbtLayout(hit_groups={"triangles": wo.HitGroup(), "primitives": wo.HitGroup(intersection=intersect)}),
        max_registers=_MAX_REGISTERS,
        module_options={"fast_math": kernel.module.options["fast_math"]},
        graph_flags=wo.TraversableGraphFlags.ALLOW_SINGLE_LEVEL_INSTANCING,
    )


def intersect_rays(
    model: Model,
    ray_origins: wp.array[wp.vec3],
    ray_directions: wp.array[wp.vec3],
    ray_worlds: wp.array[wp.int32],
    *,
    enable_global_world: bool,
    out_dist: wp.array[float] | None,
    out_shape_id: wp.array[wp.int32] | None,
    out_normal: wp.array[wp.vec3] | None,
    fast_math: bool,
) -> None:
    """Intersect rays with :attr:`Model.optix_shapes`."""
    shapes = model.optix_shapes
    if shapes is None:
        raise RuntimeError(
            "OptiX raycasting requires OptiX shapes built for the queried state. Call "
            "model.bvh_build_shapes(state, backend='optix') before first use and "
            "model.bvh_refit_shapes(state, backend='optix') after state changes."
        )
    if model.device.stream.is_capturing:
        raise RuntimeError("The OptiX backend does not support CUDA graph capture")
    key = (enable_global_world, out_dist is not None, out_shape_id is not None, out_normal is not None, fast_math)
    if key not in shapes.pipelines:
        shapes.pipelines[key] = _create_ray_pipeline(shapes, *key)
    wo.launch(
        shapes.pipelines[key],
        dim=ray_origins.shape[0],
        inputs=[
            shapes.id,
            shapes.world_planes,
            shapes.shape_world_transforms,
            shapes.shape_types,
            model.shape_scale,
            model.shape_source_ptr,
            ray_origins,
            ray_directions,
            ray_worlds,
        ],
        outputs=[out_dist, out_shape_id, out_normal],
    )


def _create_ray_pipeline(
    shapes: OptixShapes,
    enable_global_world: bool,
    write_dist: bool,
    write_shape_id: bool,
    write_normal: bool,
    fast_math: bool,
) -> wo.Pipeline:
    grid, extent, world_count = shapes.grid, shapes.extent, shapes.world_count
    # Warp retains kernel closures. Capture only the constants needed for traversal.
    global_planes = shapes.planes
    planes_per_world = shapes.world_planes.shape[1]
    has_instances = shapes.has_instances
    traversal_count = 2 if enable_global_world and shapes.has_global_instances else 1

    @wp.func
    def nearest_plane(
        si: int,
        shape_transforms: wp.array[wp.transform],
        shape_sizes: wp.array[wp.vec3],
        origin: wp.vec3,
        direction: wp.vec3,
        distance: float,
        shape: int,
        normal: wp.vec3,
    ) -> tuple[float, int, wp.vec3]:
        plane_distance, plane_normal = raycast.ray_intersect_shape(
            shape_transforms[si], shape_sizes[si], GeoType.PLANE, origin, direction, False
        )
        if plane_distance >= 0.0 and plane_distance < distance:
            return plane_distance, si, plane_normal
        return distance, shape, normal

    @wp.kernel(enable_backward=False, module="unique", module_options={"fast_math": fast_math})
    def intersect(
        handle: wp.uint64,
        world_planes: wp.array2d[wp.int32],
        shape_transforms: wp.array[wp.transform],
        shape_types: wp.array[wp.int32],
        shape_sizes: wp.array[wp.vec3],
        shape_source_ptr: wp.array[wp.handle],
        ray_origins: wp.array[wp.vec3],
        ray_directions: wp.array[wp.vec3],
        ray_worlds: wp.array[wp.int32],
        out_dist: wp.array[float],
        out_shape_id: wp.array[wp.int32],
        out_normal: wp.array[wp.vec3],
    ):
        tid = wp.tid()
        origin = ray_origins[tid]
        direction = ray_directions[tid]
        distance = float(wp.static(raycast.MAXVAL))
        shape = int(-1)
        normal = wp.vec3(0.0)
        # Planes first: a nearer hit shortens the traversals.
        if wp.static(enable_global_world) or ray_worlds[tid] < 0:
            for p in range(wp.static(len(global_planes))):
                distance, shape, normal = nearest_plane(
                    wp.static(global_planes[p]),
                    shape_transforms,
                    shape_sizes,
                    origin,
                    direction,
                    distance,
                    shape,
                    normal,
                )
        if ray_worlds[tid] >= 0:
            for p in range(wp.static(planes_per_world)):
                si = world_planes[ray_worlds[tid], p]
                if si >= 0:
                    distance, shape, normal = nearest_plane(
                        si, shape_transforms, shape_sizes, origin, direction, distance, shape, normal
                    )
        # Match the camera's unrolled local/global traversal (OptiX 0.3.0).
        for i in range(wp.static(traversal_count)):
            world = wp.where(i == 1 or ray_worlds[tid] < 0, wp.static(world_count), ray_worlds[tid])
            interval = ray_interval(origin, direction, wp.static(extent), distance)
            if wp.static(has_instances) and interval[1] >= interval[0]:
                packed_origin = origin + world_offset(world, wp.static(grid), wp.static(extent))
                query = wo.accel_query_ray(handle, packed_origin, direction, interval[1], interval[0])
                if query.result and query.t < distance:
                    shape = int(query.instance_id)
                    distance = query.t
                    if wp.static(write_normal):
                        if shape_types[shape] == GeoType.MESH:
                            local_normal = raycast.safe_div_vec3(
                                wp.mesh_eval_face_normal(shape_source_ptr[shape], int(query.primitive_index)),
                                shape_sizes[shape],
                            )
                            normal = wp.normalize(wp.transform_vector(shape_transforms[shape], local_normal))
                        else:
                            _t, normal = raycast.ray_intersect_shape(
                                shape_transforms[shape],
                                shape_sizes[shape],
                                shape_types[shape],
                                origin,
                                direction,
                                False,
                            )
        if wp.static(write_dist):
            out_dist[tid] = wp.where(shape < 0, -1.0, distance)
        if wp.static(write_shape_id):
            out_shape_id[tid] = shape
        if wp.static(write_normal):
            out_normal[tid] = normal

    return create_pipeline(shapes, intersect)
