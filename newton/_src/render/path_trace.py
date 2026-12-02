# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Monte Carlo path tracing for :attr:`RenderMode.PATH_TRACE`.

Paths start at a camera ray's first hit and use the traversal functions of the selected backend,
so the Warp BVH and OptiX trace the same paths.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import warp as wp

from ..geometry import Gaussian, GeoType
from . import raytrace
from .types import MeshData, RenderConfig, RenderState, TextureData

if TYPE_CHECKING:
    from ..geometry.optix import OptixShapes

DEFAULT_ROUGHNESS = 0.5
"""Roughness of surfaces without one, as in ``UsdPreviewSurface``."""

DEFAULT_METALLIC = 0.0
"""Metallic of surfaces without one, as in ``UsdPreviewSurface``."""

_RAY_OFFSET = 1.0e-4
"""Distance [m] secondary rays start off their surface, so they do not hit it again."""

_MIN_ALPHA = 1.0e-3
"""Smallest GGX alpha, keeping near-mirror surfaces numerically stable."""


@wp.struct
class PathSampling:
    """Per-pixel path sampling inputs, passed at launch so changing them does not recompile."""

    seed: wp.uint32
    """Random seed, distinct per pixel, sample and render call."""
    sample_count: wp.int32
    """Paths averaged per pixel."""


@wp.func
def offset_seed(sampling: PathSampling, offset: wp.int32) -> PathSampling:
    """``sampling`` with its seed offset, for the subsample rays of anti-aliased pixels."""
    result = PathSampling()
    result.seed = sampling.seed + wp.uint32(offset)
    result.sample_count = sampling.sample_count
    return result


@wp.func
def _luminance(c: wp.vec3f) -> wp.float32:
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


@wp.func
def _basis(n: wp.vec3f):
    """Tangent and bitangent completing ``n`` to an orthonormal basis (Duff et al. 2017)."""
    sign = wp.where(n[2] >= 0.0, 1.0, -1.0)
    a = -1.0 / (sign + n[2])
    b = n[0] * n[1] * a
    return (
        wp.vec3f(1.0 + sign * n[0] * n[0] * a, sign * b, -sign * n[0]),
        wp.vec3f(b, sign + n[1] * n[1] * a, -n[1]),
    )


@wp.func
def _ggx_d(n_dot_h: wp.float32, a2: wp.float32) -> wp.float32:
    d = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0
    return a2 / (wp.pi * d * d)


@wp.func
def _smith_g1(n_dot_x: wp.float32, a2: wp.float32) -> wp.float32:
    return 2.0 * n_dot_x / (n_dot_x + wp.sqrt(a2 + (1.0 - a2) * n_dot_x * n_dot_x))


@wp.func
def _specular_probability(metallic: wp.float32) -> wp.float32:
    return 0.25 + 0.75 * metallic


@wp.func
def bsdf_eval(n: wp.vec3f, wo: wp.vec3f, wi: wp.vec3f, albedo: wp.vec3f, roughness: wp.float32, metallic: wp.float32):
    """Metallic-roughness BRDF times the cosine term, and the pdf of :func:`bsdf_sample` choosing ``wi``."""
    n_dot_l = wp.dot(n, wi)
    n_dot_v = wp.dot(n, wo)
    if n_dot_l <= 0.0 or n_dot_v <= 0.0:
        return wp.vec3f(0.0), wp.float32(0.0)
    h = wp.normalize(wo + wi)
    n_dot_h = wp.max(wp.dot(n, h), 0.0)
    v_dot_h = wp.max(wp.dot(wo, h), 1.0e-6)
    alpha = wp.max(roughness * roughness, _MIN_ALPHA)
    a2 = alpha * alpha
    f0 = wp.lerp(wp.vec3f(0.04), albedo, metallic)
    fresnel = f0 + (wp.vec3f(1.0) - f0) * wp.pow(1.0 - v_dot_h, 5.0)
    d = _ggx_d(n_dot_h, a2)
    g = _smith_g1(n_dot_l, a2) * _smith_g1(n_dot_v, a2)
    specular = fresnel * (d * g / (4.0 * n_dot_l * n_dot_v))
    diffuse = albedo * ((1.0 - metallic) * (1.0 - 0.04) / wp.pi)
    p_spec = _specular_probability(metallic)
    pdf = p_spec * d * n_dot_h / (4.0 * v_dot_h) + (1.0 - p_spec) * n_dot_l / wp.pi
    return (diffuse + specular) * n_dot_l, pdf


@wp.func
def bsdf_sample(
    n: wp.vec3f,
    wo: wp.vec3f,
    roughness: wp.float32,
    metallic: wp.float32,
    u0: wp.float32,
    u1: wp.float32,
    u2: wp.float32,
):
    """Sample an incident direction from uniforms in [0, 1): the GGX lobe or the cosine-weighted hemisphere."""
    t, b = _basis(n)
    if u0 < _specular_probability(metallic):
        alpha = wp.max(roughness * roughness, _MIN_ALPHA)
        cos_theta = wp.sqrt((1.0 - u1) / (1.0 + (alpha * alpha - 1.0) * u1))
        sin_theta = wp.sqrt(wp.max(0.0, 1.0 - cos_theta * cos_theta))
        phi = 2.0 * wp.pi * u2
        h = t * (sin_theta * wp.cos(phi)) + b * (sin_theta * wp.sin(phi)) + n * cos_theta
        return 2.0 * wp.dot(wo, h) * h - wo
    r = wp.sqrt(u1)
    phi = 2.0 * wp.pi * u2
    return t * (r * wp.cos(phi)) + b * (r * wp.sin(phi)) + n * wp.sqrt(wp.max(0.0, 1.0 - u1))


@wp.func
def environment(ambient_lighting: wp.array[wp.vec3f], direction: wp.vec3f) -> wp.vec3f:
    """Radiance of the ambient sky and ground seen along ``direction``."""
    up = ambient_lighting[2]
    h = 0.5 * (wp.dot(wp.normalize(direction), up) + 1.0)
    return ambient_lighting[0] * h + ambient_lighting[1] * (1.0 - h)


def create_path_radiance_function(
    config: RenderConfig,
    state: RenderState,
    surface_albedo: wp.Function,
    optix: OptixShapes | None = None,
) -> wp.Function:
    """Build the function returning the mean radiance of the paths leaving a camera ray's first hit.

    Args:
        config: Render settings; :attr:`RenderConfig.path_max_bounces` is compiled in.
        state: Active render outputs and scene contents.
        surface_albedo: Linear albedo of a hit, including textures, as the ray tracer shades it.
        optix: OptiX shapes to traverse instead of the Warp BVH.
    """
    closest_hit = raytrace.create_closest_hit_function(config, state, True, optix)
    first_hit = raytrace.create_first_hit_function(config, state, optix)
    max_bounces = max(int(config.path_max_bounces), 1)
    light_scale = math.pi

    @wp.func
    def material(
        hit: raytrace.ClosestHit,
        shape_roughness: wp.array[wp.float32],
        shape_metallic: wp.array[wp.float32],
        shape_emissive: wp.array[wp.vec3f],
    ):
        if hit.shape_index < raytrace.MAX_SHAPE_ID:
            si = int(hit.shape_index)
            return shape_roughness[si], shape_metallic[si], shape_emissive[si]
        return wp.float32(DEFAULT_ROUGHNESS), wp.float32(DEFAULT_METALLIC), wp.vec3f(0.0)

    @wp.func
    def direct_light(
        world_index: wp.int32,
        light_count: wp.int32,
        point: wp.vec3f,
        n: wp.vec3f,
        wo: wp.vec3f,
        albedo: wp.vec3f,
        roughness: wp.float32,
        metallic: wp.float32,
        bvh_shapes_size: wp.int32,
        bvh_shapes_id: wp.uint64,
        bvh_shapes_group_roots: wp.array[wp.int32],
        shape_enabled: wp.array[wp.uint32],
        shape_types: wp.array[wp.int32],
        shape_sizes: wp.array[wp.vec3f],
        shape_transforms: wp.array[wp.transformf],
        shape_source_ptr: wp.array[wp.uint64],
        bvh_particles_size: wp.int32,
        bvh_particles_id: wp.uint64,
        bvh_particles_group_roots: wp.array[wp.int32],
        particles_position: wp.array[wp.vec3f],
        particles_radius: wp.array[wp.float32],
        topology_particle_mask: wp.array[wp.bool],
        triangle_mesh_id: wp.uint64,
        triangle_mesh_group_roots: wp.array[wp.int32],
        light_active: wp.array[wp.bool],
        light_type: wp.array[wp.int32],
        light_cast_shadow: wp.array[wp.bool],
        light_positions: wp.array[wp.vec3f],
        light_orientations: wp.array[wp.vec3f],
        light_colors: wp.array[wp.vec3f],
    ) -> wp.vec3f:
        """Light reflected toward ``wo`` from every light, with full-visibility shadow rays.

        A light's color is the radiance a white Lambertian surface facing it reflects, so its
        irradiance is ``pi * color`` (divided by the squared distance for spot lights).
        """
        total = wp.vec3f(0.0)
        for li in range(light_count):
            if not light_active[li]:
                continue
            to_light = wp.vec3f(0.0)
            distance = wp.float32(1.0e8)
            irradiance = light_colors[li] * wp.static(light_scale)
            if light_type[li] == 1:  # directional
                to_light = wp.normalize(-light_orientations[li])
            else:
                offset = light_positions[li] - point
                distance = wp.length(offset)
                to_light = offset / wp.max(distance, 1.0e-6)
                irradiance = irradiance / wp.max(distance * distance, 1.0e-6)
                if light_type[li] == 0:  # spot
                    cos_theta = wp.dot(-to_light, wp.normalize(light_orientations[li]))
                    irradiance = irradiance * wp.clamp((cos_theta - 0.85) / (0.95 - 0.85), 0.0, 1.0)
            f_cos, _pdf = bsdf_eval(n, wo, to_light, albedo, roughness, metallic)
            if f_cos[0] + f_cos[1] + f_cos[2] <= 0.0:
                continue
            if wp.static(config.enable_shadows) and light_cast_shadow[li]:
                if first_hit(
                    bvh_shapes_size,
                    bvh_shapes_id,
                    bvh_shapes_group_roots,
                    bvh_particles_size,
                    bvh_particles_id,
                    bvh_particles_group_roots,
                    world_index,
                    shape_enabled,
                    shape_types,
                    shape_sizes,
                    shape_transforms,
                    shape_source_ptr,
                    particles_position,
                    particles_radius,
                    topology_particle_mask,
                    triangle_mesh_id,
                    triangle_mesh_group_roots,
                    point + n * wp.static(_RAY_OFFSET),
                    to_light,
                    wp.max(distance - 1.0e-3, 1.0e-4),
                ):
                    continue
            total = total + wp.cw_mul(f_cos, irradiance)
        return total

    @wp.func
    def path_radiance(
        first: raytrace.ClosestHit,
        first_albedo: wp.vec3f,
        ray_origin: wp.vec3f,
        ray_direction: wp.vec3f,
        sampling: PathSampling,
        world_index: wp.int32,
        light_count: wp.int32,
        bvh_shapes_size: wp.int32,
        bvh_shapes_id: wp.uint64,
        bvh_shapes_group_roots: wp.array[wp.int32],
        shape_enabled: wp.array[wp.uint32],
        shape_types: wp.array[wp.int32],
        shape_sizes: wp.array[wp.vec3f],
        shape_colors: wp.array[wp.vec3f],
        shape_transforms: wp.array[wp.transformf],
        shape_source_ptr: wp.array[wp.uint64],
        shape_texture_ids: wp.array[wp.int32],
        shape_mesh_data_ids: wp.array[wp.int32],
        shape_roughness: wp.array[wp.float32],
        shape_metallic: wp.array[wp.float32],
        shape_emissive: wp.array[wp.vec3f],
        bvh_particles_size: wp.int32,
        bvh_particles_id: wp.uint64,
        bvh_particles_group_roots: wp.array[wp.int32],
        particles_position: wp.array[wp.vec3f],
        particles_radius: wp.array[wp.float32],
        topology_particle_mask: wp.array[wp.bool],
        triangle_mesh_id: wp.uint64,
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
    ) -> wp.vec3f:
        total = wp.vec3f(0.0)
        # The bounce loop is unrolled; the sample loop stays rolled, with its count given at launch.
        sample_count = wp.max(sampling.sample_count, 1)
        for sample in range(sample_count):
            rng = wp.rand_init(wp.int32(sampling.seed), sample)
            hit = first
            albedo = first_albedo
            direction = ray_direction
            point = ray_origin + ray_direction * first.distance
            throughput = wp.vec3f(1.0)
            radiance = wp.vec3f(0.0)
            alive = wp.bool(True)
            for bounce in range(wp.static(max_bounces)):
                if alive:
                    roughness, metallic, emissive = material(hit, shape_roughness, shape_metallic, shape_emissive)
                    radiance = radiance + wp.cw_mul(throughput, emissive)
                    wo = -wp.normalize(direction)
                    n = wp.normalize(hit.normal)
                    if wp.dot(n, wo) < 0.0:
                        n = -n
                    radiance = radiance + wp.cw_mul(
                        throughput,
                        direct_light(
                            world_index,
                            light_count,
                            point,
                            n,
                            wo,
                            albedo,
                            roughness,
                            metallic,
                            bvh_shapes_size,
                            bvh_shapes_id,
                            bvh_shapes_group_roots,
                            shape_enabled,
                            shape_types,
                            shape_sizes,
                            shape_transforms,
                            shape_source_ptr,
                            bvh_particles_size,
                            bvh_particles_id,
                            bvh_particles_group_roots,
                            particles_position,
                            particles_radius,
                            topology_particle_mask,
                            triangle_mesh_id,
                            triangle_mesh_group_roots,
                            light_active,
                            light_type,
                            light_cast_shadow,
                            light_positions,
                            light_orientations,
                            light_colors,
                        ),
                    )
                    if bounce + 1 == wp.static(max_bounces):
                        alive = False
                    else:
                        u0 = wp.randf(rng)
                        u1 = wp.randf(rng)
                        u2 = wp.randf(rng)
                        wi = bsdf_sample(n, wo, roughness, metallic, u0, u1, u2)
                        f_cos, pdf = bsdf_eval(n, wo, wi, albedo, roughness, metallic)
                        if pdf <= 1.0e-8:
                            alive = False
                        else:
                            throughput = wp.cw_mul(throughput, f_cos / pdf)
                            # Russian roulette after the second bounce keeps dim paths unbiased.
                            if bounce >= 1:
                                keep = wp.clamp(wp.max(throughput[0], wp.max(throughput[1], throughput[2])), 0.05, 1.0)
                                if wp.randf(rng) >= keep:
                                    alive = False
                                else:
                                    throughput = throughput / keep
                    if alive:
                        origin = point + n * wp.static(_RAY_OFFSET)
                        hit = closest_hit(
                            bvh_shapes_size,
                            bvh_shapes_id,
                            bvh_shapes_group_roots,
                            bvh_particles_size,
                            bvh_particles_id,
                            bvh_particles_group_roots,
                            world_index,
                            wp.static(config.max_distance),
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
                            origin,
                            wi,
                            wi,
                        )
                        direction = wi
                        if hit.shape_index == raytrace.NO_HIT_SHAPE_ID:
                            if wp.static(config.enable_ambient_lighting):
                                radiance = radiance + wp.cw_mul(throughput, environment(ambient_lighting, wi))
                            alive = False
                        elif hit.shape_index < raytrace.MAX_SHAPE_ID and (
                            shape_types[hit.shape_index] == GeoType.GAUSSIAN
                        ):
                            # Splats carry their own lit color; they end the path.
                            radiance = radiance + wp.cw_mul(throughput, hit.color)
                            alive = False
                        else:
                            point = origin + wi * hit.distance
                            albedo = surface_albedo(
                                hit,
                                point,
                                shape_types,
                                shape_colors,
                                shape_transforms,
                                shape_source_ptr,
                                shape_texture_ids,
                                shape_mesh_data_ids,
                                triangle_mesh_id,
                                triangle_colors,
                                triangle_mesh_uvs,
                                triangle_mesh_texture_ids,
                                mesh_data,
                                texture_data,
                            )
            total = total + radiance
        return total / float(sample_count)

    return path_radiance
