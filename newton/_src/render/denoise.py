# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""OptiX AI denoising for :attr:`PathDenoiser.OPTIX`; needs the ``newton[optix]`` extra, so import lazily."""

from __future__ import annotations

import warp as wp
import warp_optix as wo
from warp_optix import native

from ..utils.color import linear_to_srgb_wp, srgb_to_linear_wp
from . import tiling, tone_map
from .types import WorldRenderFlag

_MAX_ROWS = 4096
"""Most image rows per denoiser invocation; taller stacks of views are denoised in chunks."""


@wp.func
def _unpack_rgb(packed: wp.uint32) -> wp.vec3f:
    scale = 1.0 / 255.0
    return wp.vec3f(
        wp.float32(packed & wp.uint32(0xFF)) * scale,
        wp.float32((packed >> wp.uint32(8)) & wp.uint32(0xFF)) * scale,
        wp.float32((packed >> wp.uint32(16)) & wp.uint32(0xFF)) * scale,
    )


@wp.func
def _skipped(world_indices: wp.array[wp.int32], view: wp.int32) -> wp.bool:
    """Whether the render left ``view`` untouched."""
    if world_indices:
        return world_indices[view] == wp.static(int(WorldRenderFlag.DISABLE_PRESERVE))
    return False


@wp.kernel(enable_backward=False)
def _prepare_inputs(
    offset: wp.int32,
    pixels_per_view: wp.int32,
    srgb: wp.bool,
    aces: wp.bool,
    camera_transforms: wp.array[wp.transformf],
    world_indices: wp.array[wp.int32],
    miss_shape_index: wp.uint32,
    shape_index: wp.array[wp.uint32],
    hdr_color: wp.array[wp.vec3f],
    color: wp.array[wp.uint32],
    albedo: wp.array[wp.uint32],
    normal: wp.array[wp.vec3f],
    out_color: wp.array[wp.vec4f],
    out_albedo: wp.array[wp.vec4f],
    out_normal: wp.array[wp.vec4f],
):
    k = wp.tid()
    i = offset + k
    view = i // pixels_per_view
    if _skipped(world_indices, view):
        out_color[k] = wp.vec4f(0.0)
        out_albedo[k] = wp.vec4f(0.0)
        out_normal[k] = wp.vec4f(0.0)
        return
    radiance = hdr_color[i]
    if shape_index[i] == miss_shape_index:
        # Misses hold no radiance; the clear color keeps silhouettes from darkening.
        radiance = _unpack_rgb(color[i])
        if srgb:
            radiance = srgb_to_linear_wp(radiance)
        if aces:
            radiance = tone_map.aces_inverse(radiance)
    base = _unpack_rgb(albedo[i])
    if srgb:
        base = srgb_to_linear_wp(base)
    n = wp.quat_rotate_inv(wp.transform_get_rotation(camera_transforms[view]), normal[i])  # camera space
    out_color[k] = wp.vec4f(radiance[0], radiance[1], radiance[2], 1.0)
    out_albedo[k] = wp.vec4f(base[0], base[1], base[2], 1.0)
    out_normal[k] = wp.vec4f(n[0], n[1], n[2], 0.0)


@wp.kernel(enable_backward=False)
def _write_outputs(
    offset: wp.int32,
    pixels_per_view: wp.int32,
    srgb: wp.bool,
    aces: wp.bool,
    world_indices: wp.array[wp.int32],
    miss_shape_index: wp.uint32,
    shape_index: wp.array[wp.uint32],
    denoised: wp.array[wp.vec4f],
    hdr_color: wp.array[wp.vec3f],
    out_color: wp.array[wp.uint32],
):
    k = wp.tid()
    i = offset + k
    if _skipped(world_indices, i // pixels_per_view) or shape_index[i] == miss_shape_index:
        return
    d = denoised[k]
    radiance = wp.vec3f(wp.max(d[0], 0.0), wp.max(d[1], 0.0), wp.max(d[2], 0.0))
    hdr_color[i] = radiance
    if out_color:
        if aces:
            radiance = tone_map.aces(radiance)
        if srgb:
            radiance = linear_to_srgb_wp(radiance)
        out_color[i] = tiling.pack_rgba_to_uint32(radiance, 1.0)


class Denoiser:
    """The OptiX AOV denoiser for stacked camera views, run on chunks of views that divide the stack."""

    def __init__(self, device: wp.Device, width: int, height: int, view_count: int):
        self.device = device
        self.width, self.height, self.view_count = width, height, view_count
        limit = min(max(_MAX_ROWS // height, 1), view_count)
        self.chunk_views = max(v for v in range(1, limit + 1) if view_count % v == 0)
        rows = self.chunk_views * height
        options = native.DenoiserOptions()
        options.guideAlbedo = 1
        options.guideNormal = 1
        with wp.ScopedDevice(device):
            self._denoiser = wo.get_context(device).native.denoiserCreate(native.DENOISER_MODEL_KIND_AOV, options)
            sizes = self._denoiser.computeMemoryResources(width, rows)
            self._state = wp.empty(max(sizes.stateSizeInBytes, 1), dtype=wp.uint8)
            self._scratch_size = sizes.withoutOverlapScratchSizeInBytes
            self._scratch = wp.empty((self._scratch_size + 7) // 8, dtype=wp.uint64)
            self._average_color = wp.empty(3, dtype=wp.float32)
            self.color, self.albedo, self.normal, self.output = (
                wp.empty(width * rows, dtype=wp.vec4f) for _ in range(4)
            )
            self._denoiser.setup(
                wp.get_stream(device).cuda_stream,
                width,
                rows,
                self._state.ptr,
                self._state.size,
                self._scratch.ptr,
                self._scratch_size,
            )
        self._params = native.DenoiserParams()
        self._params.hdrAverageColor = self._average_color.ptr
        self._guides = native.DenoiserGuideLayer()
        self._guides.albedo = self._image(self.albedo, rows)
        self._guides.normal = self._image(self.normal, rows)
        self._layer = native.DenoiserLayer()
        self._layer.input = self._image(self.color, rows)
        self._layer.output = self._image(self.output, rows)

    def _image(self, array: wp.array, rows: int) -> native.Image2D:
        image = native.Image2D()
        image.data = array.ptr
        image.width = self.width
        image.height = rows
        image.pixelStrideInBytes = 16
        image.rowStrideInBytes = 16 * self.width
        image.format = native.PIXEL_FORMAT_FLOAT4
        return image

    def apply(
        self,
        srgb: bool,
        aces: bool,
        camera_transforms: wp.array,
        world_indices: wp.array | None,
        miss_shape_index: int,
        shape_index: wp.array,
        hdr_color: wp.array,
        color: wp.array,
        albedo: wp.array,
        normal: wp.array,
        out_color: wp.array | None,
    ) -> None:
        """Denoise ``hdr_color`` in place and repack it into ``out_color``; misses and preserved views keep theirs."""
        pixels_per_view = self.width * self.height
        chunk = self.chunk_views * pixels_per_view
        miss = wp.uint32(miss_shape_index)
        stream = wp.get_stream(self.device).cuda_stream
        for offset in range(0, self.view_count * pixels_per_view, chunk):
            wp.launch(
                _prepare_inputs,
                dim=chunk,
                inputs=[offset, pixels_per_view, srgb, aces, camera_transforms, world_indices, miss, shape_index],
                outputs=[hdr_color, color, albedo, normal, self.color, self.albedo, self.normal],
                device=self.device,
            )
            with wp.ScopedDevice(self.device):
                self._denoiser.computeAverageColor(
                    stream, self._layer.input, self._average_color.ptr, self._scratch.ptr, self._scratch_size
                )
                self._denoiser.invoke(
                    stream,
                    self._params,
                    self._state.ptr,
                    self._state.size,
                    self._guides,
                    self._layer,
                    1,
                    0,
                    0,
                    self._scratch.ptr,
                    self._scratch_size,
                )
            wp.launch(
                _write_outputs,
                dim=chunk,
                inputs=[offset, pixels_per_view, srgb, aces, world_indices, miss, shape_index, self.output],
                outputs=[hdr_color, out_color],
                device=self.device,
            )

    def __del__(self):
        denoiser = getattr(self, "_denoiser", None)
        if denoiser is not None:
            try:
                wp.synchronize_device(self.device)
                denoiser.destroy()
            except Exception:
                pass
