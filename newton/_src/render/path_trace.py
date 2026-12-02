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
class PathScene:
    """Per-shape materials and per-world emitters, as one launch argument."""

    roughness: wp.array[wp.float32]
    """Roughness of each shape, in [0, 1]."""
    metallic: wp.array[wp.float32]
    """Metallic of each shape, in [0, 1]."""
    emissive: wp.array[wp.vec3f]
    """Linear emitted radiance of each shape."""
    emitter_offsets: wp.array[wp.int32]
    """World ``w`` samples the emitters ``emitter_shapes[emitter_offsets[w]:emitter_offsets[w + 1]]``."""
    emitter_shapes: wp.array[wp.int32]
    """Emissive spheres and boxes, sampled toward every path vertex; global ones repeat in every world."""


SAMPLED_EMITTER_TYPES = (GeoType.SPHERE, GeoType.BOX)
"""Shape types whose emission is sampled directly. Other emissive shapes are found only by bounces."""


@wp.struct
class PathSampling:
    """Per-pixel path sampling inputs, passed at launch so changing them does not recompile."""

    seed: wp.uint32
    """Random seed, distinct per pixel, sample and render call."""
    sample_count: wp.int32
    """Paths averaged per pixel."""
    max_indirect: wp.float32
    """Largest component of light a path vertex after the first may add, or 0 for no limit."""


@wp.func
def offset_seed(sampling: PathSampling, offset: wp.int32) -> PathSampling:
    """``sampling`` with its seed offset, for the subsample rays of anti-aliased pixels."""
    result = PathSampling()
    result.seed = sampling.seed + wp.uint32(offset)
    result.sample_count = sampling.sample_count
    result.max_indirect = sampling.max_indirect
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
    v_dot_h = wp.clamp(wp.dot(wo, h), 1.0e-6, 1.0)
    alpha = wp.max(roughness * roughness, _MIN_ALPHA)
    a2 = alpha * alpha
    f0 = wp.lerp(wp.vec3f(0.04), albedo, metallic)
    # v_dot_h is clamped to 1: pow() of a base that rounds negative is NaN on CUDA.
    x = 1.0 - v_dot_h
    x2 = x * x
    fresnel = f0 + (wp.vec3f(1.0) - f0) * (x2 * x2 * x)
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
def _limit(contribution: wp.vec3f, indirect: wp.bool, max_indirect: wp.float32) -> wp.vec3f:
    """``contribution``, scaled down to ``max_indirect`` if it reached the camera through a bounce."""
    peak = wp.max(contribution[0], wp.max(contribution[1], contribution[2]))
    if indirect and max_indirect > 0.0 and peak > max_indirect:
        return contribution * (max_indirect / peak)
    return contribution


@wp.func
def _power_heuristic(pdf: wp.float32, other: wp.float32) -> wp.float32:
    a = pdf * pdf
    return a / wp.max(a + other * other, 1.0e-20)


@wp.func
def _box_visible_areas(local: wp.vec3f, half: wp.vec3f) -> wp.vec3f:
    """Area of the box face along each local axis that faces ``local``, or 0 where neither does."""
    return wp.vec3f(
        wp.where(wp.abs(local[0]) > half[0], 4.0 * half[1] * half[2], 0.0),
        wp.where(wp.abs(local[1]) > half[1], 4.0 * half[0] * half[2], 0.0),
        wp.where(wp.abs(local[2]) > half[2], 4.0 * half[0] * half[1], 0.0),
    )


@wp.func
def emitter_sample(
    shape_type: wp.int32,
    size: wp.vec3f,
    xform: wp.transformf,
    point: wp.vec3f,
    u0: wp.float32,
    u1: wp.float32,
    u2: wp.float32,
):
    """Sample a point on the side of an emissive sphere or box that faces ``point``.

    Spheres sample the cone they subtend; boxes sample the faces facing ``point`` by area.

    Returns:
        The direction and distance to the sampled point, and the pdf of the direction [1/sr]; 0 if none.
    """
    if shape_type == GeoType.SPHERE:
        r = size[0]
        to_center = wp.transform_get_translation(xform) - point
        d2 = wp.dot(to_center, to_center)
        if d2 <= r * r:
            return wp.vec3f(0.0), wp.float32(0.0), wp.float32(0.0)
        d = wp.sqrt(d2)
        w = to_center / d
        sin2_max = r * r / d2
        # 1 - cos(theta_max), written to stay accurate for small, distant spheres.
        cone = sin2_max / (1.0 + wp.sqrt(wp.max(0.0, 1.0 - sin2_max)))
        cos_theta = 1.0 - u1 * cone
        sin_theta = wp.sqrt(wp.max(0.0, 1.0 - cos_theta * cos_theta))
        phi = 2.0 * wp.pi * u2
        t, b = _basis(w)
        direction = t * (sin_theta * wp.cos(phi)) + b * (sin_theta * wp.sin(phi)) + w * cos_theta
        along = d * cos_theta
        distance = along - wp.sqrt(wp.max(r * r - (d2 - along * along), 0.0))
        return direction, distance, 1.0 / (2.0 * wp.pi * cone)
    local = wp.transform_point(wp.transform_inverse(xform), point)
    areas = _box_visible_areas(local, size)
    total = areas[0] + areas[1] + areas[2]
    if total <= 0.0:
        return wp.vec3f(0.0), wp.float32(0.0), wp.float32(0.0)
    pick = u0 * total
    a = 2.0 * u1 - 1.0
    c = 2.0 * u2 - 1.0
    sample = wp.vec3f(0.0)
    normal = wp.vec3f(0.0)
    if pick < areas[0]:
        side = wp.sign(local[0])
        sample = wp.vec3f(side * size[0], a * size[1], c * size[2])
        normal = wp.vec3f(side, 0.0, 0.0)
    elif pick < areas[0] + areas[1]:
        side = wp.sign(local[1])
        sample = wp.vec3f(a * size[0], side * size[1], c * size[2])
        normal = wp.vec3f(0.0, side, 0.0)
    else:
        side = wp.sign(local[2])
        sample = wp.vec3f(a * size[0], c * size[1], side * size[2])
        normal = wp.vec3f(0.0, 0.0, side)
    offset = wp.transform_point(xform, sample) - point
    distance = wp.length(offset)
    direction = offset / wp.max(distance, 1.0e-9)
    cos_light = -wp.dot(wp.transform_vector(xform, normal), direction)
    if cos_light <= 1.0e-6:
        return wp.vec3f(0.0), wp.float32(0.0), wp.float32(0.0)
    return direction, distance, distance * distance / (cos_light * total)


@wp.func
def emitter_pdf(
    shape_type: wp.int32,
    size: wp.vec3f,
    xform: wp.transformf,
    point: wp.vec3f,
    direction: wp.vec3f,
    distance: wp.float32,
    hit_normal: wp.vec3f,
) -> wp.float32:
    """Pdf [1/sr] of :func:`emitter_sample` choosing ``direction``, which hits the emitter at ``distance``."""
    if shape_type == GeoType.SPHERE:
        r = size[0]
        to_center = wp.transform_get_translation(xform) - point
        d2 = wp.dot(to_center, to_center)
        if d2 <= r * r:
            return 0.0
        sin2_max = r * r / d2
        return 1.0 / (2.0 * wp.pi * sin2_max / (1.0 + wp.sqrt(wp.max(0.0, 1.0 - sin2_max))))
    areas = _box_visible_areas(wp.transform_point(wp.transform_inverse(xform), point), size)
    total = areas[0] + areas[1] + areas[2]
    cos_light = wp.abs(wp.dot(hit_normal, direction))
    if total <= 0.0 or cos_light <= 1.0e-6:
        return 0.0
    return distance * distance / (cos_light * total)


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
    def material(hit: raytrace.ClosestHit, path_scene: PathScene):
        if hit.shape_index < raytrace.MAX_SHAPE_ID:
            si = int(hit.shape_index)
            return path_scene.roughness[si], path_scene.metallic[si], path_scene.emissive[si]
        return wp.float32(DEFAULT_ROUGHNESS), wp.float32(DEFAULT_METALLIC), wp.vec3f(0.0)

    @wp.func
    def emitter_light(
        world_index: wp.int32,
        point: wp.vec3f,
        n: wp.vec3f,
        wo: wp.vec3f,
        albedo: wp.vec3f,
        roughness: wp.float32,
        metallic: wp.float32,
        u0: wp.float32,
        u1: wp.float32,
        u2: wp.float32,
        u3: wp.float32,
        path_scene: PathScene,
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
    ) -> wp.vec3f:
        """Light from one emitter sampled uniformly among the world's, weighted against BSDF sampling by the power heuristic."""
        start = path_scene.emitter_offsets[world_index]
        count = path_scene.emitter_offsets[world_index + 1] - start
        if count == 0:
            return wp.vec3f(0.0)
        si = path_scene.emitter_shapes[start + wp.min(wp.int32(u0 * float(count)), count - 1)]
        direction, distance, light_pdf = emitter_sample(
            shape_types[si], shape_sizes[si], shape_transforms[si], point, u1, u2, u3
        )
        if light_pdf <= 0.0:
            return wp.vec3f(0.0)
        light_pdf = light_pdf / float(count)
        f_cos, bsdf_pdf = bsdf_eval(n, wo, direction, albedo, roughness, metallic)
        if f_cos[0] + f_cos[1] + f_cos[2] <= 0.0:
            return wp.vec3f(0.0)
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
            direction,
            # Stop 0.1% short: the traversal's intersection of the emitter differs from the analytic one by ~1e-4 of the distance.
            wp.max(distance * (1.0 - 1.0e-3), 1.0e-4),
        ):
            return wp.vec3f(0.0)
        weight = _power_heuristic(light_pdf, bsdf_pdf) / light_pdf
        return wp.cw_mul(f_cos, path_scene.emissive[si]) * weight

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
        path_scene: PathScene,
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
            previous_point = ray_origin
            bsdf_pdf = wp.float32(0.0)  # pdf of the bounce that found this hit; 0 for the camera ray
            # Vertex ``max_bounces`` only collects the light its incoming ray found.
            for bounce in range(wp.static(max_bounces + 1)):
                if alive:
                    roughness, metallic, emissive = material(hit, path_scene)
                    wo = -wp.normalize(direction)
                    if emissive[0] + emissive[1] + emissive[2] > 0.0:
                        weight = wp.float32(1.0)
                        si = int(hit.shape_index)
                        stype = shape_types[si]
                        if bsdf_pdf > 0.0 and (stype == GeoType.SPHERE or stype == GeoType.BOX):
                            count = (
                                path_scene.emitter_offsets[world_index + 1] - path_scene.emitter_offsets[world_index]
                            )
                            if count > 0:
                                light_pdf = emitter_pdf(
                                    stype,
                                    shape_sizes[si],
                                    shape_transforms[si],
                                    previous_point,
                                    direction,
                                    wp.length(point - previous_point),
                                    hit.normal,
                                ) / float(count)
                                weight = _power_heuristic(bsdf_pdf, light_pdf)
                        radiance = radiance + _limit(
                            wp.cw_mul(throughput, emissive) * weight, bounce >= 2, sampling.max_indirect
                        )
                    if bounce == wp.static(max_bounces):
                        alive = False
                if alive:
                    n = wp.normalize(hit.normal)
                    if wp.dot(n, wo) < 0.0:
                        n = -n
                    radiance = radiance + _limit(
                        wp.cw_mul(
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
                        ),
                        bounce >= 1,
                        sampling.max_indirect,
                    )
                    radiance = radiance + _limit(
                        wp.cw_mul(
                            throughput,
                            emitter_light(
                                world_index,
                                point,
                                n,
                                wo,
                                albedo,
                                roughness,
                                metallic,
                                wp.randf(rng),
                                wp.randf(rng),
                                wp.randf(rng),
                                wp.randf(rng),
                                path_scene,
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
                            ),
                        ),
                        bounce >= 1,
                        sampling.max_indirect,
                    )
                    u0 = wp.randf(rng)
                    u1 = wp.randf(rng)
                    u2 = wp.randf(rng)
                    wi = bsdf_sample(n, wo, roughness, metallic, u0, u1, u2)
                    f_cos, pdf = bsdf_eval(n, wo, wi, albedo, roughness, metallic)
                    bsdf_pdf = pdf
                    previous_point = point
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
                                radiance = radiance + _limit(
                                    wp.cw_mul(throughput, environment(ambient_lighting, wi)),
                                    bounce >= 1,
                                    sampling.max_indirect,
                                )
                            alive = False
                        elif hit.shape_index < raytrace.MAX_SHAPE_ID and (
                            shape_types[hit.shape_index] == GeoType.GAUSSIAN
                        ):
                            # Splats carry their own lit color; they end the path.
                            radiance = radiance + _limit(
                                wp.cw_mul(throughput, hit.color), bounce >= 1, sampling.max_indirect
                            )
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
