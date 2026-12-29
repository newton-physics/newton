# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import warp as wp

from ..geometry import Gaussian
from ..geometry.bvh import compute_ellipsoid_bounds
from ..geometry.raycast import map_ray_to_local
from ..geometry.types import SH_C0
from ..math import safe_div
from ..utils.color import ColorSpace, linear_to_srgb_wp
from .types import GaussianRenderMode, RenderConfig, RenderState

NO_SPLAT_KEY = wp.constant(wp.int64(0x7FFFFFFFFFFFFFFF))


@wp.struct
class GaussianHit:
    """Splats blended along one ray; ``distance`` and ``shape_index`` are set once ``transmittance`` is below 0.5."""

    color: wp.vec3f
    is_srgb: wp.bool
    transmittance: wp.float32
    distance: wp.float32
    shape_index: wp.uint32


@wp.struct
class SplatHit:
    distance: wp.float32
    alpha: wp.float32
    key: wp.int64


@wp.func
def is_before(a: SplatHit, b: SplatHit) -> wp.bool:
    return a.distance < b.distance or (a.distance == b.distance and a.key < b.key)


@wp.func
def is_surface(hit: GaussianHit) -> wp.bool:
    return hit.transmittance < 0.5


@wp.func
def pack_splat_key(slot: wp.int32, splat_index: wp.int32) -> wp.int64:
    return (wp.int64(slot) << wp.int64(32)) | wp.int64(splat_index)


@wp.func
def unpack_splat_key(key: wp.int64) -> tuple[wp.int32, wp.int32]:
    return wp.int32(key >> wp.int64(32)), wp.int32(key & wp.int64(0xFFFFFFFF))


@wp.func
def compute_gaussian_bounds(gaussians_data: Gaussian.Data, tid: wp.int32) -> tuple[wp.vec3f, wp.vec3f]:
    transform = gaussians_data.transforms[tid]
    scale = gaussians_data.scales[tid]

    mod = gaussians_data.min_response / wp.max(gaussians_data.opacities[tid], wp.float32(1e-6))
    min_response = wp.clamp(mod, wp.float32(1e-6), wp.float32(0.97))
    ks = wp.sqrt(wp.log(min_response) / wp.float32(-0.5))
    scale = wp.vec3f(scale[0] * ks, scale[1] * ks, scale[2] * ks)

    return compute_ellipsoid_bounds(transform, scale)


@wp.kernel
def compute_gaussian_bvh_bounds(
    gaussians_data: Gaussian.Data,
    lowers: wp.array[wp.vec3f],
    uppers: wp.array[wp.vec3f],
):
    tid = wp.tid()
    lower, upper = compute_gaussian_bounds(gaussians_data, tid)
    lowers[tid] = lower
    uppers[tid] = upper


@wp.func
def sorting_mode_ray_hit_distance(ray_origin: wp.vec3f, ray_direction: wp.vec3f) -> wp.float32:
    numerator = -wp.dot(ray_origin, ray_direction)
    return safe_div(numerator, wp.dot(ray_direction, ray_direction))


@wp.func
def sorting_mode_center_plane(
    gaussian_center: wp.vec3f,
    plane_normal: wp.vec3f,
    ray_origin: wp.vec3f,
    ray_direction: wp.vec3f,
) -> wp.float32:
    """Parametric *t* at which the ray reaches the plane through the Gaussian center."""
    return safe_div(wp.dot(plane_normal, gaussian_center - ray_origin), wp.dot(plane_normal, ray_direction))


@wp.func
def canonical_ray_min_squared_distance(ray_origin: wp.vec3f, ray_direction: wp.vec3f) -> wp.float32:
    gcrod = wp.cross(ray_direction, ray_origin)
    return wp.dot(gcrod, gcrod)


@wp.func
def canonical_ray_max_kernel_response(ray_origin: wp.vec3f, ray_direction: wp.vec3f) -> wp.float32:
    return wp.exp(-0.5 * canonical_ray_min_squared_distance(ray_origin, ray_direction))


@wp.func
def ray_gsplat_hit_response(
    transform: wp.transformf,
    scale: wp.vec3f,
    opacity: wp.float32,
    min_response: wp.float32,
    sorting_mode: wp.int32,
    ray_origin_world: wp.vec3f,
    ray_direction_world: wp.vec3f,
    sort_plane_normal: wp.vec3f,
    max_distance: wp.float32,
) -> tuple[wp.float32, wp.float32]:
    ray_origin_local, ray_direction_local = map_ray_to_local(transform, ray_origin_world, ray_direction_world, scale)

    hit_distance = 0.0
    if sorting_mode == wp.static(Gaussian.SortingMode.RAY_HIT_DISTANCE):
        hit_distance = sorting_mode_ray_hit_distance(ray_origin_local, ray_direction_local)
    else:
        hit_distance = sorting_mode_center_plane(
            wp.transform_get_translation(transform), sort_plane_normal, ray_origin_world, ray_direction_world
        )

    if hit_distance > 0.0 and hit_distance <= max_distance:
        max_response = canonical_ray_max_kernel_response(ray_origin_local, wp.normalize(ray_direction_local))

        alpha = wp.min(wp.float32(1.0), max_response * opacity)
        if max_response > min_response and alpha > wp.static(1.0 / 255.0):
            return alpha, hit_distance
    return 0.0, -1.0


@wp.func
def sh_coefficient(sh_coeffs: wp.array2d[wp.float32], splat: wp.int32, basis: wp.int32) -> wp.vec3f:
    return wp.vec3f(
        sh_coeffs[splat, 3 * basis],
        sh_coeffs[splat, 3 * basis + 1],
        sh_coeffs[splat, 3 * basis + 2],
    )


@wp.func
def view_dependent_radiance(
    sh_coeffs: wp.array2d[wp.float32], splat: wp.int32, degree: wp.int32, direction: wp.vec3f
) -> wp.vec3f:
    """Radiance of the SH bands 1 to ``degree`` (at most 3), with the basis signs of 3D Gaussian splatting."""
    radiance = wp.vec3f(0.0)
    x, y, z = direction[0], direction[1], direction[2]
    if degree >= 1:
        radiance += 0.4886025119029199 * (
            z * sh_coefficient(sh_coeffs, splat, 2)
            - y * sh_coefficient(sh_coeffs, splat, 1)
            - x * sh_coefficient(sh_coeffs, splat, 3)
        )
    if degree >= 2:
        xx, yy, zz = x * x, y * y, z * z
        radiance += 1.0925484305920792 * (
            x * y * sh_coefficient(sh_coeffs, splat, 4)
            - y * z * sh_coefficient(sh_coeffs, splat, 5)
            - x * z * sh_coefficient(sh_coeffs, splat, 7)
        )
        radiance += 0.31539156525252005 * (2.0 * zz - xx - yy) * sh_coefficient(sh_coeffs, splat, 6)
        radiance += 0.5462742152960396 * (xx - yy) * sh_coefficient(sh_coeffs, splat, 8)
        if degree >= 3:
            radiance -= 0.5900435899266435 * (
                y * (3.0 * xx - yy) * sh_coefficient(sh_coeffs, splat, 9)
                + x * (xx - 3.0 * yy) * sh_coefficient(sh_coeffs, splat, 15)
            )
            radiance += 2.890611442640554 * x * y * z * sh_coefficient(sh_coeffs, splat, 10)
            radiance -= (
                0.4570457994644658
                * (4.0 * zz - xx - yy)
                * (y * sh_coefficient(sh_coeffs, splat, 11) + x * sh_coefficient(sh_coeffs, splat, 13))
            )
            radiance += 0.3731763325901154 * z * (2.0 * zz - 3.0 * xx - 3.0 * yy) * sh_coefficient(sh_coeffs, splat, 12)
            radiance += 1.445305721320277 * z * (xx - yy) * sh_coefficient(sh_coeffs, splat, 14)
    return radiance


def create_shade_function(config: RenderConfig, state: RenderState) -> wp.Function:
    max_hits = config.gaussians_max_num_hits

    @wp.func
    def shade(
        shapes: wp.types.vector(length=state.num_gaussian_shapes, dtype=wp.uint32),
        shape_count: wp.int32,
        shape_transforms: wp.array[wp.transformf],
        shape_sizes: wp.array[wp.vec3f],
        shape_source_ptr: wp.array[wp.handle],
        gaussians_data: wp.array[Gaussian.Data],
        ray_origin: wp.vec3f,
        ray_direction: wp.vec3f,
        camera_forward: wp.vec3f,
        view_origin: wp.vec3f,
        max_distance: wp.float32,
        result: GaussianHit,
    ) -> GaussianHit:
        no_splat = SplatHit(max_distance, 0.0, NO_SPLAT_KEY)
        last = SplatHit(0.0, 0.0, wp.int64(-1))
        hits = wp.zeros(shape=wp.static(max_hits), dtype=SplatHit)

        while result.transmittance > wp.static(config.gaussians_min_transmittance):
            num_hits = wp.int32(0)

            for i in range(wp.static(max_hits)):
                hits[i] = no_splat

            for slot in range(shape_count):
                si = shapes[slot]
                gaussian_data = gaussians_data[int(shape_source_ptr[si])]
                origin, direction = map_ray_to_local(shape_transforms[si], ray_origin, ray_direction, shape_sizes[si])
                sort_plane_normal = ray_direction
                if gaussian_data.sorting_mode == wp.static(Gaussian.SortingMode.Z_DEPTH):
                    sort_plane_normal = camera_forward
                rotation = wp.transform_get_rotation(shape_transforms[si])
                sort_plane_normal = wp.cw_mul(wp.quat_rotate_inv(rotation, sort_plane_normal), shape_sizes[si])
                query = wp.bvh_query_ray(gaussian_data.bvh_id, origin + direction * last.distance, direction)
                hit_index = wp.int32(0)

                while wp.bvh_query_next(query, hit_index, hits[wp.static(max_hits - 1)].distance - last.distance):
                    hit_alpha, hit_distance = ray_gsplat_hit_response(
                        gaussian_data.transforms[hit_index],
                        gaussian_data.scales[hit_index],
                        gaussian_data.opacities[hit_index],
                        gaussian_data.min_response,
                        gaussian_data.sorting_mode,
                        origin,
                        direction,
                        sort_plane_normal,
                        hits[wp.static(max_hits - 1)].distance,
                    )
                    splat = SplatHit(hit_distance, hit_alpha, pack_splat_key(slot, hit_index))
                    if is_before(last, splat) and is_before(splat, hits[wp.static(max_hits - 1)]):
                        h = wp.min(num_hits, wp.static(max_hits - 1))
                        num_hits = h + 1
                        while h > 0 and is_before(splat, hits[h - 1]):
                            hits[h] = hits[h - 1]
                            h -= 1
                        hits[h] = splat

            if num_hits == 0:
                break

            for hit in range(num_hits):
                slot, hit_index = unpack_splat_key(hits[hit].key)
                si = shapes[slot]
                gaussian_data = gaussians_data[int(shape_source_ptr[si])]

                color = SH_C0 * sh_coefficient(gaussian_data.sh_coeffs, hit_index, 0) + wp.vec3f(0.5)
                if wp.static(state.gaussians_sh_degree > 0):
                    origin, _direction = map_ray_to_local(
                        shape_transforms[si], view_origin, ray_direction, shape_sizes[si]
                    )
                    center = wp.transform_get_translation(gaussian_data.transforms[hit_index])
                    color += view_dependent_radiance(
                        gaussian_data.sh_coeffs, hit_index, gaussian_data.sh_degree, wp.normalize(center - origin)
                    )
                color = wp.max(color, wp.vec3f(0.0))
                if (
                    wp.static(state.has_srgb_gaussians)
                    and result.is_srgb
                    and gaussian_data.sh_color_space != ColorSpace.SRGB
                ):
                    color = linear_to_srgb_wp(color)

                opacity = hits[hit].alpha
                result.color += color * opacity * result.transmittance
                was_surface = is_surface(result)
                result.transmittance *= 1.0 - opacity
                if result.transmittance <= wp.static(config.gaussians_min_transmittance):
                    result.transmittance = wp.float32(0.0)
                if is_surface(result) and not was_surface:
                    result.distance = hits[hit].distance
                    result.shape_index = si
                if result.transmittance == 0.0:
                    break

            last = hits[wp.static(max_hits - 1)]

            if wp.static(config.gaussians_mode) == GaussianRenderMode.FAST:
                break

        return result

    return shade
