# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import TYPE_CHECKING

import warp as wp

from ..core import MAXVAL
from ..geometry import Gaussian, GeoType
from ..utils.color import ColorSpace, color_srgb_to_linear, linear_to_srgb_wp, srgb_to_linear_wp
from . import lighting, raytrace, textures, tiling
from .camera_utils import pinhole_pixel_ray
from .types import (
    AntiAliasing,
    ClearData,
    MeshData,
    RenderConfig,
    RenderOrder,
    RenderState,
    TextureData,
    WorldRenderFlag,
)

if TYPE_CHECKING:
    from ..geometry.optix import OptixShapes


_MSAA_SURFACE_SLOTS = 4


@wp.struct
class RenderSample:
    """Outputs produced by tracing and shading one camera ray."""

    hit: wp.bool
    distance: wp.float32
    forward_depth: wp.float32
    shape_index: wp.uint32
    normal: wp.vec3f
    albedo: wp.vec3f
    color: wp.vec3f


@wp.struct
class TraceResult:
    """Geometry recovered by tracing one camera ray, retained so shading can be deferred.

    ``MSAA`` traces every subsample first and shades distinct surfaces afterwards, so the
    full :class:`~newton._src.render.raytrace.ClosestHit` and the
    world-space ray are kept to shade later.
    """

    hit: wp.bool
    forward_depth: wp.float32
    ray_origin_world: wp.vec3f
    ray_dir_world: wp.vec3f
    closest_hit: raytrace.ClosestHit


@wp.struct
class ShadeResult:
    """Linear albedo and shaded color produced from a traced hit."""

    albedo: wp.vec3f
    color: wp.vec3f


def _srgb_packed_rgba_to_linear(packed: int) -> int:
    r = packed & 0xFF
    g = (packed >> 8) & 0xFF
    b = (packed >> 16) & 0xFF
    a = (packed >> 24) & 0xFF
    linear = color_srgb_to_linear((r / 255.0, g / 255.0, b / 255.0))
    lr = min(max(int(linear[0] * 255.0), 0), 255)
    lg = min(max(int(linear[1] * 255.0), 0), 255)
    lb = min(max(int(linear[2] * 255.0), 0), 255)
    return (a << 24) | (lb << 16) | (lg << 8) | lr


@wp.func
def _rgba(rgb: wp.vec3f, alpha: wp.float32) -> wp.vec4f:
    return wp.vec4f(rgb[0], rgb[1], rgb[2], alpha)


def create_kernel(
    config: RenderConfig, state: RenderState, clear_data: ClearData, optix: OptixShapes | None = None
) -> wp.Kernel:
    compute_lighting = lighting.create_compute_lighting_function(config, state, optix)
    sample_texture = textures.create_sample_texture_function(config)

    with_normal = (
        state.render_color
        or state.render_hdr_color
        or state.render_normal
        or (state.render_albedo and config.enable_textures)
    )
    raytrace_closest_hit = raytrace.create_closest_hit_function(config, state, with_normal, optix)

    @wp.func
    def generate_ray(
        view_index: wp.int32,
        px: wp.int32,
        py: wp.int32,
        sample_index: wp.int32,
        sample_count: wp.int32,
        img_width: wp.int32,
        img_height: wp.int32,
        camera_rays: wp.array4d[wp.vec3f],
        view_ray_bundle: wp.array[wp.int32],
        view_pinhole: wp.array[wp.vec4f],
    ):
        # A view with a ray bundle (rays of a site, or a camera given rays with set_camera_rays()) reads it;
        # the others generate pinhole rays from
        # view_pinhole = (horizontal aperture, vertical aperture, horizontal offset, vertical offset) / focal.
        # Without a table (null array), every view reads the single bundle in camera_rays.
        bundle = wp.int32(0)
        if view_ray_bundle:
            bundle = view_ray_bundle[view_index]
        if bundle >= 0:
            row = bundle * img_height + py
            return camera_rays[row, px, sample_index, 0], camera_rays[row, px, sample_index, 1]
        direction = pinhole_pixel_ray(
            px, py, sample_index, sample_count, img_width, img_height, view_pinhole[view_index]
        )
        return wp.vec3f(0.0), direction

    if config.output_color_space == ColorSpace.LINEAR:
        clear_data = ClearData(
            clear_color=_srgb_packed_rgba_to_linear(clear_data.clear_color),
            clear_depth=clear_data.clear_depth,
            clear_shape_index=clear_data.clear_shape_index,
            clear_normal=clear_data.clear_normal,
            clear_albedo=_srgb_packed_rgba_to_linear(clear_data.clear_albedo),
        )

    @wp.func
    def write_clear_outputs(
        out_index: wp.int32,
        out_color: wp.array[wp.uint32],
        out_depth: wp.array[wp.float32],
        out_forward_depth: wp.array[wp.float32],
        out_shape_index: wp.array[wp.uint32],
        out_normal: wp.array[wp.vec3f],
        out_albedo: wp.array[wp.uint32],
        out_hdr_color: wp.array[wp.vec3f],
    ):
        if wp.static(state.render_color):
            out_color[out_index] = wp.static(wp.uint32(clear_data.clear_color))
        if wp.static(state.render_albedo):
            out_albedo[out_index] = wp.static(wp.uint32(clear_data.clear_albedo))
        if wp.static(state.render_hdr_color):
            out_hdr_color[out_index] = wp.vec3f(0.0)
        if wp.static(state.render_depth):
            out_depth[out_index] = wp.float32(wp.static(clear_data.clear_depth))
        if wp.static(state.render_forward_depth):
            out_forward_depth[out_index] = wp.float32(wp.static(clear_data.clear_depth))
        if wp.static(state.render_normal):
            out_normal[out_index] = wp.vec3f(
                wp.static(clear_data.clear_normal[0]),
                wp.static(clear_data.clear_normal[1]),
                wp.static(clear_data.clear_normal[2]),
            )
        if wp.static(state.render_shape_index):
            out_shape_index[out_index] = wp.static(wp.uint32(clear_data.clear_shape_index))

    @wp.func
    def unpack_clear_color(packed: wp.uint32) -> wp.vec4f:
        """Linear RGBA of a packed clear value."""
        scale = 1.0 / 255.0
        rgb = wp.vec3f(
            wp.float32(packed & wp.uint32(0xFF)) * scale,
            wp.float32((packed >> wp.uint32(8)) & wp.uint32(0xFF)) * scale,
            wp.float32((packed >> wp.uint32(16)) & wp.uint32(0xFF)) * scale,
        )
        if wp.static(config.output_color_space == ColorSpace.SRGB):
            rgb = srgb_to_linear_wp(rgb)
        return _rgba(rgb, wp.float32((packed >> wp.uint32(24)) & wp.uint32(0xFF)) * scale)

    @wp.func
    def pack_linear_color(rgba: wp.vec4f) -> wp.uint32:
        """Pack a linear color in the output color space."""
        rgb = wp.vec3f(rgba[0], rgba[1], rgba[2])
        if wp.static(config.output_color_space == ColorSpace.SRGB):
            rgb = linear_to_srgb_wp(rgb)
        return tiling.pack_rgba_to_uint32(rgb, rgba[3])

    @wp.func
    def write_outputs(
        out_index: wp.int32,
        nearest: RenderSample,
        albedo: wp.vec4f,
        color: wp.vec4f,
        hdr_color: wp.vec3f,
        out_color: wp.array[wp.uint32],
        out_depth: wp.array[wp.float32],
        out_forward_depth: wp.array[wp.float32],
        out_shape_index: wp.array[wp.uint32],
        out_normal: wp.array[wp.vec3f],
        out_albedo: wp.array[wp.uint32],
        out_hdr_color: wp.array[wp.vec3f],
    ):
        """Write a pixel: the geometry of its nearest hit and its resolved linear colors, or the clear values
        without a hit."""
        if not nearest.hit:
            write_clear_outputs(
                out_index,
                out_color,
                out_depth,
                out_forward_depth,
                out_shape_index,
                out_normal,
                out_albedo,
                out_hdr_color,
            )
            return
        if wp.static(state.render_depth):
            out_depth[out_index] = nearest.distance
        if wp.static(state.render_forward_depth):
            out_forward_depth[out_index] = nearest.forward_depth
        if wp.static(state.render_normal):
            out_normal[out_index] = nearest.normal
        if wp.static(state.render_shape_index):
            out_shape_index[out_index] = nearest.shape_index
        if wp.static(state.render_hdr_color):
            out_hdr_color[out_index] = hdr_color
        if wp.static(state.render_albedo):
            out_albedo[out_index] = pack_linear_color(albedo)
        if wp.static(state.render_color):
            out_color[out_index] = pack_linear_color(color)

    @wp.func
    def trace_sample(
        world_index: wp.int32,
        near: wp.float32,
        far: wp.float32,
        planar_clip: wp.bool,
        camera_transform: wp.transformf,
        camera_forward: wp.vec3f,
        forward_axis: wp.vec3f,
        camera_ray_origin: wp.vec3f,
        camera_ray_direction: wp.vec3f,
        bvh_shapes_size: wp.int32,
        bvh_shapes_id: wp.handle,
        bvh_shapes_group_roots: wp.array[wp.int32],
        shape_enabled: wp.array[wp.uint32],
        shape_types: wp.array[wp.int32],
        shape_sizes: wp.array[wp.vec3f],
        shape_transforms: wp.array[wp.transformf],
        shape_source_ptr: wp.array[wp.handle],
        shape_mesh_data_ids: wp.array[wp.int32],
        bvh_particles_size: wp.int32,
        bvh_particles_id: wp.handle,
        bvh_particles_group_roots: wp.array[wp.int32],
        particles_position: wp.array[wp.vec3f],
        particles_radius: wp.array[wp.float32],
        topology_particle_mask: wp.array[wp.bool],
        triangle_mesh_id: wp.handle,
        triangle_mesh_group_roots: wp.array[wp.int32],
        mesh_data: wp.array[MeshData],
        gaussians_data: wp.array[Gaussian.Data],
    ) -> TraceResult:
        result = TraceResult()
        result.hit = wp.bool(False)
        result.forward_depth = wp.float32(0.0)

        ray_origin_world = wp.transform_point(camera_transform, camera_ray_origin)
        ray_dir_world = wp.transform_vector(camera_transform, camera_ray_direction)
        result.ray_origin_world = ray_origin_world
        result.ray_dir_world = ray_dir_world
        if wp.dot(ray_dir_world, ray_dir_world) <= 1.0e-12:
            return result

        # Near clipping starts the trace ``near`` along the ray; distances stay relative
        # to the unshifted origin.
        trace_origin_world = ray_origin_world
        near_distance = near
        far_distance = far
        if wp.static(state.has_view_clip):
            # Unit directions keep clip and hit distances in meters along the ray.
            ray_length = wp.length(ray_dir_world)
            ray_dir_world = ray_dir_world / ray_length
            result.ray_dir_world = ray_dir_world
            if planar_clip:
                # Pinhole clip planes bound the depth along the camera's -Z axis, as in USD and MJCF.
                forward_cos = -camera_ray_direction[2] / ray_length
                if forward_cos <= 1.0e-6:
                    return result
                near_distance = near / forward_cos
                far_distance = wp.min(far / forward_cos, wp.float32(wp.static(config.max_distance)))
            trace_origin_world = ray_origin_world + ray_dir_world * near_distance

        closest_hit = raytrace_closest_hit(
            bvh_shapes_size,
            bvh_shapes_id,
            bvh_shapes_group_roots,
            bvh_particles_size,
            bvh_particles_id,
            bvh_particles_group_roots,
            world_index,
            far_distance - near_distance,
            shape_enabled,
            shape_types,
            shape_sizes,
            shape_transforms,
            shape_source_ptr,
            shape_mesh_data_ids,
            mesh_data,
            particles_position,
            particles_radius,
            topology_particle_mask,
            triangle_mesh_id,
            triangle_mesh_group_roots,
            gaussians_data,
            trace_origin_world,
            ray_dir_world,
            camera_forward,
        )
        if closest_hit.shape_index == raytrace.NO_HIT_SHAPE_ID:
            result.closest_hit = closest_hit
            return result
        closest_hit.distance = closest_hit.distance + near_distance
        result.closest_hit = closest_hit

        result.hit = wp.bool(True)
        if wp.static(state.render_forward_depth):
            ray_origin_offset_world = wp.transform_vector(camera_transform, camera_ray_origin)
            result.forward_depth = wp.dot(ray_origin_offset_world, forward_axis) + closest_hit.distance * wp.dot(
                ray_dir_world, forward_axis
            )
        return result

    @wp.func
    def shade_trace(
        trace: TraceResult,
        world_index: wp.int32,
        light_count: wp.int32,
        bvh_shapes_size: wp.int32,
        bvh_shapes_id: wp.handle,
        bvh_shapes_group_roots: wp.array[wp.int32],
        shape_enabled: wp.array[wp.uint32],
        shape_types: wp.array[wp.int32],
        shape_sizes: wp.array[wp.vec3f],
        shape_colors: wp.array[wp.vec3f],
        shape_transforms: wp.array[wp.transformf],
        shape_source_ptr: wp.array[wp.handle],
        shape_texture_ids: wp.array[wp.int32],
        shape_mesh_data_ids: wp.array[wp.int32],
        bvh_particles_size: wp.int32,
        bvh_particles_id: wp.handle,
        bvh_particles_group_roots: wp.array[wp.int32],
        particles_position: wp.array[wp.vec3f],
        particles_radius: wp.array[wp.float32],
        topology_particle_mask: wp.array[wp.bool],
        triangle_mesh_id: wp.handle,
        triangle_mesh_group_roots: wp.array[wp.int32],
        triangle_colors: wp.array[wp.vec3f],
        triangle_mesh_uvs: wp.array[wp.vec2f],
        triangle_mesh_texture_ids: wp.array[wp.int32],
        mesh_data: wp.array[MeshData],
        texture_data: wp.array[TextureData],
        light_active: wp.array[wp.bool],
        light_type: wp.array[wp.int32],
        light_cast_shadow: wp.array[wp.bool],
        light_positions: wp.array[wp.vec3f],
        light_orientations: wp.array[wp.vec3f],
        light_colors: wp.array[wp.vec3f],
        ambient_lighting: wp.array[wp.vec3f],
    ) -> ShadeResult:
        result = ShadeResult()
        result.albedo = wp.vec3f(0.0)
        result.color = wp.vec3f(0.0)

        closest_hit = trace.closest_hit
        is_gaussian = wp.bool(False)
        if wp.static(state.num_gaussians > 0):
            if closest_hit.shape_index < raytrace.MAX_SHAPE_ID:
                if shape_types[closest_hit.shape_index] == GeoType.GAUSSIAN:
                    is_gaussian = wp.bool(True)

        albedo_color = wp.vec3f(0.0)
        hit_point = trace.ray_origin_world + trace.ray_dir_world * closest_hit.distance
        if not is_gaussian:
            albedo_color = wp.vec3f(1.0)
            if closest_hit.shape_index < raytrace.MAX_SHAPE_ID:
                albedo_color = srgb_to_linear_wp(shape_colors[closest_hit.shape_index])
            elif closest_hit.shape_index == raytrace.TRIANGLE_MESH_SHAPE_ID:
                if closest_hit.face_idx >= 0 and closest_hit.face_idx < triangle_colors.shape[0]:
                    albedo_color = srgb_to_linear_wp(triangle_colors[closest_hit.face_idx])

            if (
                wp.static(config.enable_textures and state.has_shape_textures)
                and closest_hit.shape_index < raytrace.MAX_SHAPE_ID
            ):
                texture_index = shape_texture_ids[closest_hit.shape_index]
                if texture_index > -1:
                    tex_color = sample_texture(
                        shape_types[closest_hit.shape_index],
                        shape_transforms[closest_hit.shape_index],
                        texture_data,
                        texture_index,
                        shape_source_ptr[closest_hit.shape_index],
                        mesh_data,
                        shape_mesh_data_ids[closest_hit.shape_index],
                        hit_point,
                        closest_hit.normal,
                        closest_hit.bary_u,
                        closest_hit.bary_v,
                        closest_hit.face_idx,
                    )
                    albedo_color = wp.cw_mul(albedo_color, srgb_to_linear_wp(tex_color))
            elif (
                wp.static(config.enable_textures and state.has_triangle_mesh_textures)
                and closest_hit.shape_index == raytrace.TRIANGLE_MESH_SHAPE_ID
            ):
                if closest_hit.face_idx >= 0 and closest_hit.face_idx < triangle_mesh_texture_ids.shape[0]:
                    texture_index = triangle_mesh_texture_ids[closest_hit.face_idx]
                    if texture_index >= 0 and texture_index < texture_data.shape[0] and triangle_mesh_uvs.shape[0] > 0:
                        tex_color = textures.sample_texture_mesh_uvs(
                            closest_hit.bary_u,
                            closest_hit.bary_v,
                            closest_hit.face_idx,
                            triangle_mesh_id,
                            triangle_mesh_uvs,
                            texture_data[texture_index],
                        )
                        albedo_color = wp.cw_mul(albedo_color, srgb_to_linear_wp(tex_color))

        result.albedo = albedo_color
        if not wp.static(state.render_color) and not wp.static(state.render_hdr_color):
            return result

        shaded_color = closest_hit.color
        if not is_gaussian:
            if wp.static(config.enable_ambient_lighting):
                # ambient_lighting holds (sky radiance, ground radiance, up vector).
                sky = ambient_lighting[0]
                ground = ambient_lighting[1]
                up = ambient_lighting[2]
                len_n = wp.length(closest_hit.normal)
                n = closest_hit.normal if len_n > 0.0 else up
                n = wp.normalize(n)
                hemispheric = 0.5 * (wp.dot(n, up) + 1.0)
                ambient_color = sky * hemispheric + ground * (1.0 - hemispheric)
                shaded_color = wp.cw_mul(albedo_color, ambient_color)

            for light_index in range(light_count):
                light_contribution = compute_lighting(
                    world_index,
                    bvh_shapes_size,
                    bvh_shapes_id,
                    bvh_shapes_group_roots,
                    bvh_particles_size,
                    bvh_particles_id,
                    bvh_particles_group_roots,
                    shape_enabled,
                    shape_types,
                    shape_sizes,
                    shape_transforms,
                    shape_source_ptr,
                    light_active[light_index],
                    light_type[light_index],
                    light_cast_shadow[light_index],
                    light_positions[light_index],
                    light_orientations[light_index],
                    particles_position,
                    particles_radius,
                    topology_particle_mask,
                    triangle_mesh_id,
                    triangle_mesh_group_roots,
                    closest_hit.normal,
                    hit_point,
                )
                shaded_color = shaded_color + wp.cw_mul(albedo_color, light_colors[light_index]) * light_contribution

        result.color = shaded_color
        return result

    @wp.func
    def render_sample(
        light_count: wp.int32,
        world_index: wp.int32,
        near: wp.float32,
        far: wp.float32,
        planar_clip: wp.bool,
        camera_transform: wp.transformf,
        camera_forward: wp.vec3f,
        forward_axis: wp.vec3f,
        camera_ray_origin: wp.vec3f,
        camera_ray_direction: wp.vec3f,
        bvh_shapes_size: wp.int32,
        bvh_shapes_id: wp.handle,
        bvh_shapes_group_roots: wp.array[wp.int32],
        shape_enabled: wp.array[wp.uint32],
        shape_types: wp.array[wp.int32],
        shape_sizes: wp.array[wp.vec3f],
        shape_colors: wp.array[wp.vec3f],
        shape_transforms: wp.array[wp.transformf],
        shape_source_ptr: wp.array[wp.handle],
        shape_texture_ids: wp.array[wp.int32],
        shape_mesh_data_ids: wp.array[wp.int32],
        bvh_particles_size: wp.int32,
        bvh_particles_id: wp.handle,
        bvh_particles_group_roots: wp.array[wp.int32],
        particles_position: wp.array[wp.vec3f],
        particles_radius: wp.array[wp.float32],
        topology_particle_mask: wp.array[wp.bool],
        triangle_mesh_id: wp.handle,
        triangle_mesh_group_roots: wp.array[wp.int32],
        triangle_colors: wp.array[wp.vec3f],
        triangle_mesh_uvs: wp.array[wp.vec2f],
        triangle_mesh_texture_ids: wp.array[wp.int32],
        mesh_data: wp.array[MeshData],
        gaussians_data: wp.array[Gaussian.Data],
        texture_data: wp.array[TextureData],
        light_active: wp.array[wp.bool],
        light_type: wp.array[wp.int32],
        light_cast_shadow: wp.array[wp.bool],
        light_positions: wp.array[wp.vec3f],
        light_orientations: wp.array[wp.vec3f],
        light_colors: wp.array[wp.vec3f],
        ambient_lighting: wp.array[wp.vec3f],
    ) -> RenderSample:
        result = RenderSample()
        result.hit = wp.bool(False)
        result.distance = wp.float32(0.0)
        result.forward_depth = wp.float32(0.0)
        result.shape_index = raytrace.NO_HIT_SHAPE_ID
        result.normal = wp.vec3f(0.0)
        result.albedo = wp.vec3f(0.0)
        result.color = wp.vec3f(0.0)

        trace = trace_sample(
            world_index,
            near,
            far,
            planar_clip,
            camera_transform,
            camera_forward,
            forward_axis,
            camera_ray_origin,
            camera_ray_direction,
            bvh_shapes_size,
            bvh_shapes_id,
            bvh_shapes_group_roots,
            shape_enabled,
            shape_types,
            shape_sizes,
            shape_transforms,
            shape_source_ptr,
            shape_mesh_data_ids,
            bvh_particles_size,
            bvh_particles_id,
            bvh_particles_group_roots,
            particles_position,
            particles_radius,
            topology_particle_mask,
            triangle_mesh_id,
            triangle_mesh_group_roots,
            mesh_data,
            gaussians_data,
        )
        if not trace.hit:
            return result

        closest_hit = trace.closest_hit
        result.hit = wp.bool(True)
        result.distance = closest_hit.distance
        result.shape_index = closest_hit.shape_index
        result.normal = closest_hit.normal
        result.forward_depth = trace.forward_depth

        if (
            not wp.static(state.render_color)
            and not wp.static(state.render_albedo)
            and not wp.static(state.render_hdr_color)
        ):
            return result

        shade = shade_trace(
            trace,
            world_index,
            light_count,
            bvh_shapes_size,
            bvh_shapes_id,
            bvh_shapes_group_roots,
            shape_enabled,
            shape_types,
            shape_sizes,
            shape_colors,
            shape_transforms,
            shape_source_ptr,
            shape_texture_ids,
            shape_mesh_data_ids,
            bvh_particles_size,
            bvh_particles_id,
            bvh_particles_group_roots,
            particles_position,
            particles_radius,
            topology_particle_mask,
            triangle_mesh_id,
            triangle_mesh_group_roots,
            triangle_colors,
            triangle_mesh_uvs,
            triangle_mesh_texture_ids,
            mesh_data,
            texture_data,
            light_active,
            light_type,
            light_cast_shadow,
            light_positions,
            light_orientations,
            light_colors,
            ambient_lighting,
        )
        result.albedo = shade.albedo
        result.color = shade.color
        return result

    @wp.kernel(enable_backward=False, module="unique", module_options={"fast_math": config.enable_fast_math})
    def render_megakernel(
        # Model and Config
        view_count: wp.int32,
        world_count: wp.int32,
        light_count: wp.int32,
        img_width: wp.int32,
        img_height: wp.int32,
        # Camera
        camera_rays: wp.array4d[wp.vec3f],
        camera_transforms: wp.array[wp.transformf],
        world_indices: wp.array[wp.int32],
        sample_count: wp.int32,
        view_ray_bundle: wp.array[wp.int32],
        view_pinhole: wp.array[wp.vec4f],
        view_clip: wp.array[wp.vec3f],
        # Shapes BVH
        bvh_shapes_size: wp.int32,
        bvh_shapes_id: wp.handle,
        bvh_shapes_group_roots: wp.array[wp.int32],
        # Shapes
        shape_enabled: wp.array[wp.uint32],
        shape_types: wp.array[wp.int32],
        shape_sizes: wp.array[wp.vec3f],
        shape_colors: wp.array[wp.vec3f],
        shape_transforms: wp.array[wp.transformf],
        shape_source_ptr: wp.array[wp.handle],
        shape_texture_ids: wp.array[wp.int32],
        shape_mesh_data_ids: wp.array[wp.int32],
        # Particle BVH
        bvh_particles_size: wp.int32,
        bvh_particles_id: wp.handle,
        bvh_particles_group_roots: wp.array[wp.int32],
        # Particles
        particles_position: wp.array[wp.vec3f],
        particles_radius: wp.array[wp.float32],
        topology_particle_mask: wp.array[wp.bool],
        # Triangle Mesh:
        triangle_mesh_id: wp.handle,
        triangle_mesh_group_roots: wp.array[wp.int32],
        triangle_colors: wp.array[wp.vec3f],
        triangle_mesh_uvs: wp.array[wp.vec2f],
        triangle_mesh_texture_ids: wp.array[wp.int32],
        # Meshes
        mesh_data: wp.array[MeshData],
        # Gaussians
        gaussians_data: wp.array[Gaussian.Data],
        # Textures
        texture_data: wp.array[TextureData],
        # Lights
        light_active: wp.array[wp.bool],
        light_type: wp.array[wp.int32],
        light_cast_shadow: wp.array[wp.bool],
        light_positions: wp.array[wp.vec3f],
        light_orientations: wp.array[wp.vec3f],
        light_colors: wp.array[wp.vec3f],
        ambient_lighting: wp.array[wp.vec3f],
        # Outputs
        out_color: wp.array[wp.uint32],
        out_depth: wp.array[wp.float32],
        out_forward_depth: wp.array[wp.float32],
        out_shape_index: wp.array[wp.uint32],
        out_normal: wp.array[wp.vec3f],
        out_albedo: wp.array[wp.uint32],
        out_hdr_color: wp.array[wp.vec3f],
    ):
        tid = wp.tid()

        if wp.static(config.render_order == RenderOrder.PIXEL_PRIORITY):
            view_index, py, px = tiling.tid_to_coord_pixel_priority(tid, view_count, img_width)
        elif wp.static(config.render_order == RenderOrder.VIEW_PRIORITY):
            view_index, py, px = tiling.tid_to_coord_view_priority(tid, img_width, img_height)
        elif wp.static(config.render_order == RenderOrder.TILED):
            view_index, py, px = tiling.tid_to_coord_tiled(
                tid, img_width, img_height, wp.static(config.tile_width), wp.static(config.tile_height)
            )
        else:
            return

        if px >= img_width or py >= img_height:
            return

        pixels_per_view = img_width * img_height
        out_index = view_index * pixels_per_view + py * img_width + px

        # With an explicit mapping, a valid entry is a world index in
        # ``[0, world_count)``. ``DISABLE_PRESERVE`` leaves the outputs untouched;
        # every other out-of-range value -- ``DISABLE_CLEAR``, ``-1``, or an index
        # ``>= world_count`` -- clears the outputs, which also avoids reading past
        # the group-root arrays.
        # Without a mapping (``world_indices is None``), each view renders its own
        # world (``world_index == view_index``).
        if wp.static(state.has_world_indices):
            world_index = world_indices[view_index]
            if world_index == wp.static(int(WorldRenderFlag.DISABLE_PRESERVE)):
                return
            if world_index < 0 or world_index >= world_count:
                write_clear_outputs(
                    out_index,
                    out_color,
                    out_depth,
                    out_forward_depth,
                    out_shape_index,
                    out_normal,
                    out_albedo,
                    out_hdr_color,
                )
                return
        else:
            world_index = view_index

        near = wp.float32(0.0)
        far = wp.float32(wp.static(config.max_distance))
        planar_clip = wp.bool(False)
        if wp.static(state.has_view_clip):
            clip = view_clip[view_index]
            near = clip[0]
            far = wp.min(clip[1], far)
            planar_clip = clip[2] > 0.0

        camera_transform = camera_transforms[view_index]
        camera_forward = wp.vec3f(0.0)
        if wp.static(state.num_gaussians > 0):
            camera_forward = wp.transform_vector(camera_transform, wp.vec3f(0.0, 0.0, -1.0))

        forward_axis = wp.vec3f(0.0)
        if wp.static(state.render_forward_depth):
            forward_axis = wp.normalize(wp.transform_vector(camera_transform, wp.vec3f(0.0, 0.0, -1.0)))

        if wp.static(config.anti_aliasing == AntiAliasing.NONE):
            ray_origin, ray_direction = generate_ray(
                view_index,
                px,
                py,
                0,
                sample_count,
                img_width,
                img_height,
                camera_rays,
                view_ray_bundle,
                view_pinhole,
            )
            sample = render_sample(
                light_count,
                world_index,
                near,
                far,
                planar_clip,
                camera_transform,
                camera_forward,
                forward_axis,
                ray_origin,
                ray_direction,
                bvh_shapes_size,
                bvh_shapes_id,
                bvh_shapes_group_roots,
                shape_enabled,
                shape_types,
                shape_sizes,
                shape_colors,
                shape_transforms,
                shape_source_ptr,
                shape_texture_ids,
                shape_mesh_data_ids,
                bvh_particles_size,
                bvh_particles_id,
                bvh_particles_group_roots,
                particles_position,
                particles_radius,
                topology_particle_mask,
                triangle_mesh_id,
                triangle_mesh_group_roots,
                triangle_colors,
                triangle_mesh_uvs,
                triangle_mesh_texture_ids,
                mesh_data,
                gaussians_data,
                texture_data,
                light_active,
                light_type,
                light_cast_shadow,
                light_positions,
                light_orientations,
                light_colors,
                ambient_lighting,
            )
            write_outputs(
                out_index,
                sample,
                _rgba(sample.albedo, 1.0),
                _rgba(sample.color, 1.0),
                sample.color,
                out_color,
                out_depth,
                out_forward_depth,
                out_shape_index,
                out_normal,
                out_albedo,
                out_hdr_color,
            )
            return

        clear_color = unpack_clear_color(wp.uint32(wp.static(clear_data.clear_color)))
        clear_albedo = unpack_clear_color(wp.uint32(wp.static(clear_data.clear_albedo)))
        sample_scale = 1.0 / float(sample_count)
        nearest = RenderSample()
        nearest.distance = wp.float32(MAXVAL)

        if wp.static(config.anti_aliasing == AntiAliasing.SSAA):
            color_sum = wp.vec4f(0.0)
            albedo_sum = wp.vec4f(0.0)
            hdr_color_sum = wp.vec3f(0.0)

            for sample_index in range(sample_count):
                ray_origin, ray_direction = generate_ray(
                    view_index,
                    px,
                    py,
                    sample_index,
                    sample_count,
                    img_width,
                    img_height,
                    camera_rays,
                    view_ray_bundle,
                    view_pinhole,
                )
                sample = render_sample(
                    light_count,
                    world_index,
                    near,
                    far,
                    planar_clip,
                    camera_transform,
                    camera_forward,
                    forward_axis,
                    ray_origin,
                    ray_direction,
                    bvh_shapes_size,
                    bvh_shapes_id,
                    bvh_shapes_group_roots,
                    shape_enabled,
                    shape_types,
                    shape_sizes,
                    shape_colors,
                    shape_transforms,
                    shape_source_ptr,
                    shape_texture_ids,
                    shape_mesh_data_ids,
                    bvh_particles_size,
                    bvh_particles_id,
                    bvh_particles_group_roots,
                    particles_position,
                    particles_radius,
                    topology_particle_mask,
                    triangle_mesh_id,
                    triangle_mesh_group_roots,
                    triangle_colors,
                    triangle_mesh_uvs,
                    triangle_mesh_texture_ids,
                    mesh_data,
                    gaussians_data,
                    texture_data,
                    light_active,
                    light_type,
                    light_cast_shadow,
                    light_positions,
                    light_orientations,
                    light_colors,
                    ambient_lighting,
                )
                if not sample.hit:
                    color_sum += clear_color
                    albedo_sum += clear_albedo
                    continue

                if sample.distance < nearest.distance:
                    nearest = sample
                color_sum += _rgba(sample.color, 1.0)
                albedo_sum += _rgba(sample.albedo, 1.0)
                hdr_color_sum += sample.color

            write_outputs(
                out_index,
                nearest,
                albedo_sum * sample_scale,
                color_sum * sample_scale,
                hdr_color_sum * sample_scale,
                out_color,
                out_depth,
                out_forward_depth,
                out_shape_index,
                out_normal,
                out_albedo,
                out_hdr_color,
            )
            return

        if wp.static(config.anti_aliasing == AntiAliasing.MSAA):
            hit_count = wp.int32(0)
            miss_count = wp.int32(0)

            color_sum = wp.vec3f(0.0)
            albedo_sum = wp.vec3f(0.0)

            slot_shape = wp.vector(length=_MSAA_SURFACE_SLOTS, dtype=wp.uint32)
            slot_shape_sub_index = wp.vector(length=_MSAA_SURFACE_SLOTS, dtype=wp.int32)
            slot_color = wp.matrix(shape=(_MSAA_SURFACE_SLOTS, 3), dtype=wp.float32)
            slot_albedo = wp.matrix(shape=(_MSAA_SURFACE_SLOTS, 3), dtype=wp.float32)
            if wp.static(state.render_color or state.render_albedo or state.render_hdr_color):
                for slot in range(_MSAA_SURFACE_SLOTS):
                    slot_shape[slot] = raytrace.NO_HIT_SHAPE_ID
                    slot_shape_sub_index[slot] = -1

            for sample_index in range(sample_count):
                ray_origin, ray_direction = generate_ray(
                    view_index,
                    px,
                    py,
                    sample_index,
                    sample_count,
                    img_width,
                    img_height,
                    camera_rays,
                    view_ray_bundle,
                    view_pinhole,
                )
                trace = trace_sample(
                    world_index,
                    near,
                    far,
                    planar_clip,
                    camera_transform,
                    camera_forward,
                    forward_axis,
                    ray_origin,
                    ray_direction,
                    bvh_shapes_size,
                    bvh_shapes_id,
                    bvh_shapes_group_roots,
                    shape_enabled,
                    shape_types,
                    shape_sizes,
                    shape_transforms,
                    shape_source_ptr,
                    shape_mesh_data_ids,
                    bvh_particles_size,
                    bvh_particles_id,
                    bvh_particles_group_roots,
                    particles_position,
                    particles_radius,
                    topology_particle_mask,
                    triangle_mesh_id,
                    triangle_mesh_group_roots,
                    mesh_data,
                    gaussians_data,
                )
                if not trace.hit:
                    miss_count += 1
                    continue

                hit_count += 1
                if trace.closest_hit.distance < nearest.distance:
                    nearest.hit = wp.bool(True)
                    nearest.distance = trace.closest_hit.distance
                    nearest.forward_depth = trace.forward_depth
                    nearest.normal = trace.closest_hit.normal
                    nearest.shape_index = trace.closest_hit.shape_index

                if wp.static(state.render_color or state.render_albedo or state.render_hdr_color):
                    surface_id = trace.closest_hit.shape_index
                    shape_sub_index = wp.int32(-1)
                    if surface_id == raytrace.PARTICLES_SHAPE_ID or surface_id == raytrace.TRIANGLE_MESH_SHAPE_ID:
                        shape_sub_index = trace.closest_hit.face_idx
                    sample_color = wp.vec3f(0.0)
                    sample_albedo = wp.vec3f(0.0)
                    found = wp.bool(False)
                    # Sentinel shape IDs need a particle or face index to distinguish hits.
                    if surface_id < raytrace.MAX_SHAPE_ID or shape_sub_index >= 0:
                        for slot in range(_MSAA_SURFACE_SLOTS):
                            if (
                                not found
                                and slot_shape[slot] == surface_id
                                and slot_shape_sub_index[slot] == shape_sub_index
                            ):
                                sample_color = wp.vec3f(slot_color[slot, 0], slot_color[slot, 1], slot_color[slot, 2])
                                sample_albedo = wp.vec3f(
                                    slot_albedo[slot, 0], slot_albedo[slot, 1], slot_albedo[slot, 2]
                                )
                                found = wp.bool(True)

                    if not found:
                        shade = shade_trace(
                            trace,
                            world_index,
                            light_count,
                            bvh_shapes_size,
                            bvh_shapes_id,
                            bvh_shapes_group_roots,
                            shape_enabled,
                            shape_types,
                            shape_sizes,
                            shape_colors,
                            shape_transforms,
                            shape_source_ptr,
                            shape_texture_ids,
                            shape_mesh_data_ids,
                            bvh_particles_size,
                            bvh_particles_id,
                            bvh_particles_group_roots,
                            particles_position,
                            particles_radius,
                            topology_particle_mask,
                            triangle_mesh_id,
                            triangle_mesh_group_roots,
                            triangle_colors,
                            triangle_mesh_uvs,
                            triangle_mesh_texture_ids,
                            mesh_data,
                            texture_data,
                            light_active,
                            light_type,
                            light_cast_shadow,
                            light_positions,
                            light_orientations,
                            light_colors,
                            ambient_lighting,
                        )
                        sample_color = shade.color
                        sample_albedo = shade.albedo
                        if surface_id < raytrace.MAX_SHAPE_ID or shape_sub_index >= 0:
                            inserted = wp.bool(False)
                            for slot in range(_MSAA_SURFACE_SLOTS):
                                if not inserted and slot_shape[slot] == raytrace.NO_HIT_SHAPE_ID:
                                    slot_shape[slot] = surface_id
                                    slot_shape_sub_index[slot] = shape_sub_index
                                    slot_color[slot, 0] = sample_color[0]
                                    slot_color[slot, 1] = sample_color[1]
                                    slot_color[slot, 2] = sample_color[2]
                                    slot_albedo[slot, 0] = sample_albedo[0]
                                    slot_albedo[slot, 1] = sample_albedo[1]
                                    slot_albedo[slot, 2] = sample_albedo[2]
                                    inserted = wp.bool(True)

                    color_sum += sample_color
                    albedo_sum += sample_albedo

            hits = float(hit_count)
            misses = float(miss_count)
            write_outputs(
                out_index,
                nearest,
                (_rgba(albedo_sum, hits) + clear_albedo * misses) * sample_scale,
                (_rgba(color_sum, hits) + clear_color * misses) * sample_scale,
                color_sum * sample_scale,
                out_color,
                out_depth,
                out_forward_depth,
                out_shape_index,
                out_normal,
                out_albedo,
                out_hdr_color,
            )

    return render_megakernel
