# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Monte Carlo path tracing for :attr:`RenderMode.PATH_TRACE`, on the traversal of either backend."""

from __future__ import annotations

from typing import TYPE_CHECKING

import warp as wp

from ..geometry import Gaussian, GeoType
from . import raytrace
from .types import AntiAliasing, MeshData, RenderConfig, RenderState, TextureData

if TYPE_CHECKING:
    from ..geometry.optix import OptixShapes

DEFAULT_ROUGHNESS = 0.5
"""Roughness of shapes without one, as in ``UsdPreviewSurface``."""

DEFAULT_METALLIC = 0.0
"""Metallic of shapes without one, as in ``UsdPreviewSurface``."""

SAMPLED_EMITTER_TYPES = (GeoType.SPHERE, GeoType.BOX)
"""Emissive shape types sampled as area lights; other emitters are found only by bounces."""

_RAY_OFFSET = 1.0e-4
"""Distance [m] secondary rays start off their surface."""

_MIN_ALPHA = 1.0e-3
"""Smallest GGX alpha, keeping mirrors numerically stable."""

FILTER_MIN_ROUGHNESS = 0.2
"""Roughness below which :attr:`PathDenoiser.FILTER` leaves a first hit unfiltered: glossy reflections are not
smooth over albedo."""


@wp.struct
class PathScene:
    """Per-shape materials and per-world emitter lists."""

    roughness: wp.array[wp.float32]
    metallic: wp.array[wp.float32]
    emissive: wp.array[wp.vec3f]
    """Linear emitted radiance."""
    emitter_offsets: wp.array[wp.int32]
    """World ``w`` samples ``emitter_shapes[emitter_offsets[w]:emitter_offsets[w + 1]]``."""
    emitter_shapes: wp.array[wp.int32]


@wp.struct
class PathParams:
    """Launch-time path tracing settings; changing them does not recompile."""

    seed: wp.uint32
    samples: wp.int32
    max_bounces: wp.int32
    max_indirect: wp.float32
    """Largest light a bounce may add, or 0 for no limit."""
    fog_density: wp.float32
    fog_anisotropy: wp.float32


EDGE_SAMPLE_FACTOR = 2
"""How many times :attr:`RenderConfig.path_samples_per_pixel` a pixel takes, in a second pass, when its samples'
camera rays find different surfaces, with :func:`jitters`."""

EDGE_PIXEL_SHARE = 4
"""Up to one in this many pixels takes the second pass; edges past that keep their first samples."""


def jitters(config: RenderConfig) -> bool:
    """Whether path samples spread their camera rays over the pixel: with more than one sample, without fog
    or other anti-aliasing."""
    return (
        config.path_fog_density <= 0.0
        and config.path_samples_per_pixel > 1
        and config.anti_aliasing == AntiAliasing.NONE
    )


@wp.func
def pixel_params(params: PathParams, pixel: wp.int32) -> PathParams:
    """``params`` with a seed distinct to ``pixel``."""
    result = params
    result.seed = wp.uint32(pixel) * wp.uint32(0x9E3779B1) + params.seed
    return result


@wp.func
def _basis(n: wp.vec3f):
    """Tangent and bitangent completing ``n`` (Duff et al. 2017)."""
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
    """Metallic-roughness BRDF times cosine, and the pdf of :func:`bsdf_sample` choosing ``wi``."""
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
    # Clamping v_dot_h keeps the Schlick base non-negative; pow() of a negative base is NaN.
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
    """Incident direction from the GGX lobe or the cosine hemisphere, for uniforms in [0, 1)."""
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
    """``contribution`` scaled down to ``max_indirect`` if it arrived through a bounce."""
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
    """Area of the box face along each local axis that faces ``local``, else 0."""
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
    """Direction, distance and solid-angle pdf of a point on an emitter's side facing ``point``; pdf 0 if none.

    Spheres sample the cone they subtend, boxes their facing faces by area.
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
        # 1 - cos(theta_max), accurate for small distant spheres.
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
    """Solid-angle pdf of :func:`emitter_sample` choosing ``direction``, which hits the emitter at ``distance``."""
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
def _henyey_greenstein(cos_theta: wp.float32, g: wp.float32) -> wp.float32:
    d = 1.0 + g * g - 2.0 * g * cos_theta
    return (1.0 - g * g) / (4.0 * wp.pi * d * wp.sqrt(d))


@wp.func
def light_incidence(
    light_type: wp.int32,
    position: wp.vec3f,
    orientation: wp.vec3f,
    color: wp.vec3f,
    point: wp.vec3f,
):
    """Direction and distance to a light, and its irradiance at ``point`` facing it.

    A light's color is the radiance it gives a white Lambertian surface facing it, so its irradiance is
    ``pi * color``, over the squared distance for spot and point lights.
    """
    if light_type == 1:  # directional
        return wp.normalize(-orientation), wp.float32(1.0e8), color * wp.pi
    offset = position - point
    distance = wp.length(offset)
    to_light = offset / wp.max(distance, 1.0e-6)
    irradiance = color * (wp.pi / wp.max(distance * distance, 1.0e-6))
    if light_type == 0:  # spot
        cos_theta = wp.dot(-to_light, wp.normalize(orientation))
        irradiance = irradiance * wp.clamp((cos_theta - 0.85) / (0.95 - 0.85), 0.0, 1.0)
    return to_light, distance, irradiance


@wp.func
def environment(ambient_lighting: wp.array[wp.vec3f], direction: wp.vec3f) -> wp.vec3f:
    """Ambient sky and ground radiance along ``direction``."""
    up = ambient_lighting[2]
    h = 0.5 * (wp.dot(wp.normalize(direction), up) + 1.0)
    return ambient_lighting[0] * h + ambient_lighting[1] * (1.0 - h)


def create_path_radiance_function(
    config: RenderConfig,
    state: RenderState,
    surface_albedo: wp.Function,
    optix: OptixShapes | None = None,
    background: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> wp.Function:
    """Build the function averaging the paths that leave a camera ray's first hit.

    It returns that radiance, the part of it from the first hit's emission and analytic lights (zero
    unless :attr:`RenderState.render_path_light`), and, when :func:`jitters`, the samples' mean albedo
    and the fraction of their camera rays that hit, and whether they find different surfaces; camera rays
    that miss see linear ``background``.
    """
    trace = raytrace.create_trace_function(config, state, optix)
    fog = config.path_fog_density > 0.0
    # Each sample traces its own camera ray through another point of the pixel, which anti-aliases edges
    # and details smaller than a pixel. A single sample keeps the pixel's camera ray, as does fog, whose
    # scattering needs that one shared ray.
    jitter = jitters(config)
    background_color = wp.vec3f(*background)
    split = state.render_path_light  # also return the first hit's direct light, which has no noise

    @wp.func
    def material(hit: raytrace.ClosestHit, path_scene: PathScene):
        if hit.shape_index < raytrace.MAX_SHAPE_ID:
            si = int(hit.shape_index)
            return path_scene.roughness[si], path_scene.metallic[si], path_scene.emissive[si]
        return wp.float32(DEFAULT_ROUGHNESS), wp.float32(DEFAULT_METALLIC), wp.vec3f(0.0)

    @wp.func
    def path_radiance(
        first: raytrace.ClosestHit,
        first_albedo: wp.vec3f,
        ray_origin: wp.vec3f,
        ray_direction: wp.vec3f,
        pixel_dx: wp.vec3f,
        pixel_dy: wp.vec3f,
        params: PathParams,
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
    ):
        # Every ray of every vertex of every sample is traced from the one ``trace`` call below: each
        # extra call site made OptiX spill the live state around it and serialized divergent lanes.
        # A vertex steps through its rays: one shadow ray per light, one toward a sampled emitter, then
        # the bounce. In fog, the camera segment's scattering point is a vertex without a bounce.
        samples = wp.max(params.samples, 1)
        emitter_start = path_scene.emitter_offsets[world_index]
        emitter_count = path_scene.emitter_offsets[world_index + 1] - emitter_start
        first_wo = -wp.normalize(ray_direction)
        if wp.static(jitter):
            # Each sample's camera ray finds its own first hit; the pixel's center ray may miss.
            first_point = ray_origin
            first_n = first_wo
            first_roughness = wp.float32(1.0)
            first_metallic = wp.float32(0.0)
            first_emissive = wp.vec3f(0.0)
        else:
            first_point = ray_origin + ray_direction * first.distance
            first_n = wp.normalize(first.normal)
            if wp.dot(first_n, first_wo) < 0.0:
                first_n = -first_n
            first_roughness, first_metallic, first_emissive = material(first, path_scene)
        clear = wp.float32(1.0)  # fog transmittance of the camera segment
        if wp.static(fog):
            clear = wp.exp(-params.fog_density * first.distance * wp.length(ray_direction))
        # Emission the camera sees and analytic lights at the first hit are the same for every sample,
        # so they are added once for all of them.
        total = first_emissive * (clear * float(samples))
        bounce = wp.int32(0)
        albedo_sum = wp.vec3f(0.0)  # of the samples' camera ray hits
        hits = wp.int32(0)  # samples whose camera ray hit
        on_center = wp.int32(0)  # samples whose camera ray finds the center ray's surface, or misses with it
        pixel_u = wp.float32(0.0)
        pixel_v = wp.float32(0.0)
        if wp.static(jitter):
            total = wp.vec3f(0.0)
            bounce = wp.int32(-1)  # the camera ray is next
            # The samples' pixel positions follow the R2 sequence from a random start, so few samples
            # still cover the pixel evenly.
            pixel_rng = wp.rand_init(wp.int32(params.seed), -1)
            pixel_u = wp.randf(pixel_rng)
            pixel_v = wp.randf(pixel_rng)
        direct = wp.vec3f(0.0)
        if wp.static(split):
            direct = total
        sample = wp.int32(0)
        step = wp.int32(0)  # the vertex's next ray: lights, then one emitter, then the bounce
        rng = wp.rand_init(wp.int32(params.seed), 0)
        point = first_point
        n = first_n
        wo = first_wo
        albedo = first_albedo
        roughness = first_roughness
        metallic = first_metallic
        throughput = wp.vec3f(clear)
        bsdf_pdf = wp.float32(0.0)  # pdf of the bounce that found the vertex; 0 for the camera ray
        in_fog = wp.bool(wp.static(fog))
        if wp.static(fog):
            # Single scattering on the camera segment, at a distance drawn in proportion to transmittance.
            point = ray_origin - first_wo * (-wp.log(1.0 - wp.randf(rng) * (1.0 - clear)) / params.fog_density)
            throughput = wp.vec3f(1.0 - clear)
        while sample < samples:
            origin = point + n * wp.static(_RAY_OFFSET)
            if wp.static(fog):
                if in_fog:
                    origin = point
            direction = wp.vec3f(0.0)
            max_distance = wp.float32(0.0)
            pending = wp.vec3f(0.0)  # what the shadow ray adds if nothing blocks it
            kind = wp.int32(0)  # 0: no ray yet, 1: shadow, 2: bounce or camera ray
            if wp.static(jitter):
                if bounce < 0:
                    u = pixel_u + float(sample) * 0.7548776662
                    v = pixel_v + float(sample) * 0.5698402910
                    kind = 2
                    origin = ray_origin
                    direction = wp.normalize(
                        ray_direction + pixel_dx * (u - wp.floor(u) - 0.5) + pixel_dy * (v - wp.floor(v) - 0.5)
                    )
                    max_distance = wp.static(config.max_distance)
            while kind == 0 and step <= light_count + 1:
                if step < light_count:
                    if wp.static(jitter):
                        shade_light = light_active[step]
                    else:
                        # The first hit's lights are shaded once, for every sample.
                        shade_light = (bounce > 0 or sample == 0 or in_fog) and light_active[step]
                    if shade_light:
                        to_light, distance, irradiance = light_incidence(
                            light_type[step], light_positions[step], light_orientations[step], light_colors[step], point
                        )
                        light = wp.vec3f(0.0)
                        if wp.static(fog):
                            if in_fog:
                                light = irradiance * _henyey_greenstein(wp.dot(to_light, -wo), params.fog_anisotropy)
                        if not in_fog:
                            f_cos, _pdf = bsdf_eval(n, wo, to_light, albedo, roughness, metallic)
                            light = wp.cw_mul(f_cos, irradiance)
                            if wp.static(not jitter):
                                if bounce == 0:
                                    light = light * float(samples)
                        if light[0] + light[1] + light[2] > 0.0:
                            light = _limit(wp.cw_mul(throughput, light), bounce >= 1, params.max_indirect)
                            if wp.static(config.enable_shadows) and light_cast_shadow[step]:
                                kind = 1
                                direction = to_light
                                max_distance = wp.max(distance - 1.0e-3, 1.0e-4)
                                pending = light
                            else:
                                total = total + light
                                if wp.static(split):
                                    if bounce == 0 and not in_fog:
                                        direct = direct + light
                elif step == light_count:
                    if emitter_count > 0:
                        pick = wp.min(wp.int32(wp.randf(rng) * float(emitter_count)), emitter_count - 1)
                        si = path_scene.emitter_shapes[emitter_start + pick]
                        # Sampling from the shadow ray's origin makes the ray end exactly on the sampled point.
                        to_light, distance, light_pdf = emitter_sample(
                            shape_types[si],
                            shape_sizes[si],
                            shape_transforms[si],
                            origin,
                            wp.randf(rng),
                            wp.randf(rng),
                            wp.randf(rng),
                        )
                        if light_pdf > 0.0:
                            light_pdf = light_pdf / float(emitter_count)
                            light = wp.vec3f(0.0)
                            if wp.static(fog):
                                if in_fog:
                                    phase = _henyey_greenstein(wp.dot(to_light, -wo), params.fog_anisotropy)
                                    light = path_scene.emissive[si] * (phase / light_pdf)
                            if not in_fog:
                                f_cos, pdf = bsdf_eval(n, wo, to_light, albedo, roughness, metallic)
                                light = wp.cw_mul(f_cos, path_scene.emissive[si]) * (
                                    _power_heuristic(light_pdf, pdf) / light_pdf
                                )
                            if light[0] + light[1] + light[2] > 0.0:
                                kind = 1
                                direction = to_light
                                max_distance = wp.max(distance * (1.0 - 1.0e-4) - 1.0e-4, 1.0e-4)
                                pending = _limit(wp.cw_mul(throughput, light), bounce >= 1, params.max_indirect)
                elif not in_fog:
                    wi = bsdf_sample(n, wo, roughness, metallic, wp.randf(rng), wp.randf(rng), wp.randf(rng))
                    f_cos, pdf = bsdf_eval(n, wo, wi, albedo, roughness, metallic)
                    if pdf > 1.0e-8:
                        throughput = wp.cw_mul(throughput, f_cos / pdf)
                        bsdf_pdf = pdf
                        keep = wp.float32(1.0)
                        # Russian roulette from the second bounce keeps dim paths unbiased.
                        if bounce >= 1:
                            keep = wp.clamp(wp.max(throughput[0], wp.max(throughput[1], throughput[2])), 0.05, 1.0)
                            throughput = throughput / keep
                        if keep >= 1.0 or wp.randf(rng) < keep:
                            kind = 2
                            direction = wi
                            max_distance = wp.static(config.max_distance)
                step += 1
            alive = kind != 0
            if alive:
                hit = trace(
                    kind == 1,
                    bvh_shapes_size,
                    bvh_shapes_id,
                    bvh_shapes_group_roots,
                    bvh_particles_size,
                    bvh_particles_id,
                    bvh_particles_group_roots,
                    world_index,
                    max_distance,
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
                    direction,
                )
                if kind == 1:
                    if hit.shape_index == raytrace.NO_HIT_SHAPE_ID:
                        total = total + pending
                        if wp.static(split):
                            # The first hit's lights, shaded once for all samples; not its sampled emitter.
                            if bounce == 0 and not in_fog and step <= light_count:
                                direct = direct + pending
                else:
                    bounce += 1
                    step = 0
                    alive = False
                    if wp.static(jitter):
                        if bounce == 0:
                            if hit.shape_index != raytrace.NO_HIT_SHAPE_ID:
                                hits += 1
                            # The same surface: the same shape, facing about the same way.
                            if hit.shape_index == first.shape_index and wp.dot(
                                hit.normal, first.normal
                            ) >= 0.9 * wp.length(hit.normal) * wp.length(first.normal):
                                on_center += 1
                    if hit.shape_index == raytrace.NO_HIT_SHAPE_ID:
                        sees_sky = wp.bool(wp.static(config.enable_ambient_lighting))
                        if wp.static(jitter):
                            if bounce == 0:
                                # A camera ray past the pixel's surface sees what pixels that miss show.
                                sees_sky = False
                                total = total + background_color
                                if wp.static(split):
                                    direct = direct + background_color
                        if sees_sky:
                            sky = wp.cw_mul(throughput, environment(ambient_lighting, direction))
                            total = total + _limit(sky, bounce >= 2, params.max_indirect)
                    elif (
                        wp.static(state.num_gaussians > 0)
                        and hit.shape_index < raytrace.MAX_SHAPE_ID
                        and shape_types[hit.shape_index] == GeoType.GAUSSIAN
                    ):
                        # Splats carry their own lit color and end the path.
                        splat = _limit(wp.cw_mul(throughput, hit.color), bounce >= 2, params.max_indirect)
                        total = total + splat
                        if wp.static(jitter and split):
                            if bounce == 0:
                                direct = direct + splat
                    else:
                        previous = point
                        point = origin + direction * hit.distance
                        wo = -direction
                        roughness, metallic, emissive = material(hit, path_scene)
                        if emissive[0] + emissive[1] + emissive[2] > 0.0:
                            weight = wp.float32(1.0)
                            si = int(hit.shape_index)
                            # A camera ray sees emitters whole; later bounces weigh them against emitter sampling.
                            if (
                                bounce > 0
                                and emitter_count > 0
                                and (shape_types[si] == GeoType.SPHERE or shape_types[si] == GeoType.BOX)
                            ):
                                light_pdf = emitter_pdf(
                                    shape_types[si],
                                    shape_sizes[si],
                                    shape_transforms[si],
                                    previous,
                                    direction,
                                    wp.length(point - previous),
                                    hit.normal,
                                )
                                weight = _power_heuristic(bsdf_pdf, light_pdf / float(emitter_count))
                            emitted = wp.cw_mul(throughput, emissive) * weight
                            total = total + _limit(emitted, bounce >= 2, params.max_indirect)
                            if wp.static(jitter and split):
                                if bounce == 0:
                                    direct = direct + emitted
                        # The last vertex only collects emission, so it needs no albedo.
                        shade_vertex = bounce < params.max_bounces
                        if wp.static(jitter):
                            shade_vertex = shade_vertex or bounce == 0
                        if shade_vertex:
                            alive = True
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
                            if wp.static(jitter):
                                if bounce == 0:
                                    albedo_sum = albedo_sum + albedo
                            n = wp.normalize(hit.normal)
                            if wp.dot(n, wo) < 0.0:
                                n = -n
            if wp.static(fog):
                if in_fog and not alive:
                    # The scattering vertex is done: continue at the surface, through the fog.
                    in_fog = False
                    alive = True
                    step = 0
                    point = first_point
                    throughput = wp.vec3f(clear)
            if not alive:
                sample += 1
                bounce = 0
                if wp.static(jitter):
                    bounce = -1
                step = 0
                rng = wp.rand_init(wp.int32(params.seed), sample)
                point = first_point
                n = first_n
                wo = first_wo
                albedo = first_albedo
                roughness = first_roughness
                metallic = first_metallic
                throughput = wp.vec3f(clear)
                bsdf_pdf = 0.0
                if wp.static(fog):
                    in_fog = True
                    point = ray_origin - first_wo * (-wp.log(1.0 - wp.randf(rng) * (1.0 - clear)) / params.fog_density)
                    throughput = wp.vec3f(1.0 - clear)
        # Without jitter, the mean albedo, coverage and edge flag are unused.
        return (
            total / float(samples),
            direct / float(samples),
            albedo_sum / float(wp.max(hits, 1)),
            float(hits) / float(samples),
            on_center < samples,
        )

    return path_radiance
