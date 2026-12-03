# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Edge-aware filtering for :attr:`PathDenoiser.FILTER`.

The renderer writes the first hit's direct light, which has no noise, as HDR color, and the rest of the
light over albedo with the hit distance (negative on a miss). An a-trous wavelet filter (Dammertz et al.
2010) smooths that light within each view, weighted down across normal and depth edges, and the last pass
multiplies it back by albedo onto the direct light.
"""

from __future__ import annotations

import warp as wp

from ..utils.color import linear_to_srgb_wp, srgb_to_linear_wp
from . import tiling, tone_map
from .types import WorldRenderFlag

PASSES = 3
"""Filter passes, with taps 1, 2 and 4 pixels apart: a 29 pixel footprint."""

_DEPTH_TOLERANCE = 1.0
"""Depth difference [in units of the local depth slope] at which a tap's weight falls to 1/e."""


@wp.func
def _skipped(world_indices: wp.array[wp.int32], view: wp.int32) -> wp.bool:
    """Whether the render left ``view`` untouched."""
    if world_indices:
        return world_indices[view] == wp.static(int(WorldRenderFlag.DISABLE_PRESERVE))
    return False


@wp.func
def _light(value: wp.vec4h) -> wp.vec3f:
    return wp.vec3f(wp.float32(value[0]), wp.float32(value[1]), wp.float32(value[2]))


@wp.func
def _cosine_weight(a: wp.vec3f, b: wp.vec3f) -> wp.float32:
    """``max(dot(a, b), 0) ** 16`` by squaring; steeper powers leave curved surfaces noisy."""
    c = wp.max(wp.dot(a, b), 0.0)
    c = c * c
    c = c * c
    c = c * c
    return c * c


@wp.func
def _tap_weight(dx: wp.int32) -> wp.float32:
    """The B3-spline kernel (1, 4, 6, 4, 1) / 16 at offset ``dx`` in [-2, 2]."""
    if dx == 0:
        return 0.375
    if dx == 1 or dx == -1:
        return 0.25
    return 0.0625


@wp.kernel(enable_backward=False, module="unique", module_options={"fast_math": True})
def _filter_pass(
    width: wp.int32,
    height: wp.int32,
    step: wp.int32,
    final: wp.bool,
    srgb: wp.bool,
    aces: wp.bool,
    world_indices: wp.array[wp.int32],
    light: wp.array[wp.vec4h],
    normal: wp.array[wp.vec3f],
    albedo: wp.array[wp.uint32],
    out_light: wp.array[wp.vec4h],
    hdr_color: wp.array[wp.vec3f],
    out_color: wp.array[wp.uint32],
):
    i = wp.tid()
    pixels = width * height
    p = i % pixels
    if _skipped(world_indices, i / pixels):
        return
    center = light[i]
    depth = wp.float32(center[3])
    if depth < 0.0:  # a miss keeps the clear color
        if not final:
            out_light[i] = center
        return
    first = i - p
    x = p % width
    y = p / width
    # The steepest depth change to a neighbor scales the depth tolerance, so slanted surfaces blend.
    slope = wp.float32(0.0)
    if x > 0:
        slope = wp.max(slope, wp.abs(wp.float32(light[i - 1][3]) - depth))
    if x + 1 < width:
        slope = wp.max(slope, wp.abs(wp.float32(light[i + 1][3]) - depth))
    if y > 0:
        slope = wp.max(slope, wp.abs(wp.float32(light[i - width][3]) - depth))
    if y + 1 < height:
        slope = wp.max(slope, wp.abs(wp.float32(light[i + width][3]) - depth))
    inv_tolerance = 1.0 / (wp.static(_DEPTH_TOLERANCE) * slope * wp.float32(step) + 1.0e-3 * depth)
    n = normal[i]
    total = wp.vec3f(0.0)
    weight_sum = wp.float32(0.0)
    for dy in range(-2, 3):
        ty = y + dy * step
        for dx in range(-2, 3):
            tx = x + dx * step
            if tx >= 0 and tx < width and ty >= 0 and ty < height:
                j = first + ty * width + tx
                tap = light[j]
                tap_depth = wp.float32(tap[3])
                if tap_depth >= 0.0:
                    reach = wp.float32(wp.max(wp.max(wp.abs(dx), wp.abs(dy)), 1))
                    w = (
                        _tap_weight(dx)
                        * _tap_weight(dy)
                        * _cosine_weight(n, normal[j])
                        * wp.exp(-wp.abs(tap_depth - depth) * inv_tolerance / reach)
                    )
                    total = total + _light(tap) * w
                    weight_sum = weight_sum + w
    filtered = total / weight_sum  # the center tap always counts
    if not final:
        out_light[i] = wp.vec4h(wp.float16(filtered[0]), wp.float16(filtered[1]), wp.float16(filtered[2]), center[3])
        return
    packed = albedo[i]
    scale = 1.0 / 255.0
    base = wp.vec3f(
        wp.float32(packed & wp.uint32(0xFF)) * scale,
        wp.float32((packed >> wp.uint32(8)) & wp.uint32(0xFF)) * scale,
        wp.float32((packed >> wp.uint32(16)) & wp.uint32(0xFF)) * scale,
    )
    if srgb:
        base = srgb_to_linear_wp(base)
    radiance = hdr_color[i] + wp.cw_mul(wp.max(base, wp.vec3f(0.02)), filtered)
    hdr_color[i] = radiance
    if out_color:
        if aces:
            radiance = tone_map.aces(radiance)
        if srgb:
            radiance = linear_to_srgb_wp(radiance)
        out_color[i] = tiling.pack_rgba_to_uint32(radiance, 1.0)


def apply(
    srgb: bool,
    aces: bool,
    width: int,
    height: int,
    world_indices: wp.array | None,
    light: wp.array,
    hdr_color: wp.array,
    albedo: wp.array,
    normal: wp.array,
    out_color: wp.array | None,
    swap: wp.array,
) -> None:
    """Filter ``light`` into ``hdr_color`` (holding direct light) and repack ``out_color``, tone mapped with
    :func:`tone_map.aces` if ``aces``; ``swap`` is scratch."""
    count = light.size
    src, dst = light.reshape(count), swap.reshape(count)
    for k in range(PASSES):
        final = k == PASSES - 1
        wp.launch(
            _filter_pass,
            dim=count,
            inputs=[width, height, 1 << k, final, srgb, aces, world_indices, src, normal, albedo],
            outputs=[dst, hdr_color, out_color],
            device=light.device,
        )
        src, dst = dst, src
