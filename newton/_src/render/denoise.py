# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""OptiX AI denoising of path-traced camera images, for :attr:`RenderConfig.path_denoise`.

Importing this module requires the ``newton[optix]`` extra, so import it lazily.
"""

from __future__ import annotations

import warp as wp
import warp_optix as wo
from warp_optix import native

from ..utils.color import linear_to_srgb_wp, srgb_to_linear_wp
from . import tiling
from .types import WorldRenderFlag


@wp.func
def _unpack_rgb(packed: wp.uint32) -> wp.vec3f:
    scale = 1.0 / 255.0
    return wp.vec3f(
        wp.float32(packed & wp.uint32(0xFF)) * scale,
        wp.float32((packed >> wp.uint32(8)) & wp.uint32(0xFF)) * scale,
        wp.float32((packed >> wp.uint32(16)) & wp.uint32(0xFF)) * scale,
    )


@wp.kernel(enable_backward=False)
def _prepare_inputs(
    pixels_per_view: wp.int32,
    srgb: wp.bool,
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
    i = wp.tid()
    if world_indices:
        if world_indices[i // pixels_per_view] == wp.static(int(WorldRenderFlag.DISABLE_PRESERVE)):
            # The render left this view untouched; keep its old contents out of the denoiser.
            out_color[i] = wp.vec4f(0.0)
            out_albedo[i] = wp.vec4f(0.0)
            out_normal[i] = wp.vec4f(0.0)
            return
    radiance = hdr_color[i]
    if shape_index[i] == miss_shape_index:
        # Misses hold no radiance; show the denoiser the clear color around silhouettes instead.
        radiance = _unpack_rgb(color[i])
        if srgb:
            radiance = srgb_to_linear_wp(radiance)
    base = _unpack_rgb(albedo[i])
    if srgb:
        base = srgb_to_linear_wp(base)
    # The denoiser expects camera-space normals.
    n = wp.quat_rotate_inv(wp.transform_get_rotation(camera_transforms[i // pixels_per_view]), normal[i])
    out_color[i] = wp.vec4f(radiance[0], radiance[1], radiance[2], 1.0)
    out_albedo[i] = wp.vec4f(base[0], base[1], base[2], 1.0)
    out_normal[i] = wp.vec4f(n[0], n[1], n[2], 0.0)


@wp.kernel(enable_backward=False)
def _write_outputs(
    pixels_per_view: wp.int32,
    srgb: wp.bool,
    world_indices: wp.array[wp.int32],
    miss_shape_index: wp.uint32,
    shape_index: wp.array[wp.uint32],
    denoised: wp.array[wp.vec4f],
    hdr_color: wp.array[wp.vec3f],
    out_color: wp.array[wp.uint32],
):
    i = wp.tid()
    if world_indices:
        if world_indices[i // pixels_per_view] == wp.static(int(WorldRenderFlag.DISABLE_PRESERVE)):
            return  # the render left this view untouched
    if shape_index[i] == miss_shape_index:
        return  # a miss keeps its clear color
    d = denoised[i]
    radiance = wp.vec3f(wp.max(d[0], 0.0), wp.max(d[1], 0.0), wp.max(d[2], 0.0))
    hdr_color[i] = radiance
    if out_color:
        if srgb:
            radiance = linear_to_srgb_wp(radiance)
        out_color[i] = tiling.pack_rgba_to_uint32(radiance, 1.0)


_MAX_ROWS = 4096
"""Most image rows one denoiser invocation takes; taller stacks of views are denoised in chunks."""


class Denoiser:
    """The OptiX AOV denoiser for a stack of camera views, guided by albedo and normals.

    The views are denoised as images of a few stacked views, at most :data:`_MAX_ROWS` rows each, so a
    few pixels at the top and bottom of a view can see its neighbors.
    """

    def __init__(self, device: wp.Device, width: int, height: int, view_count: int):
        self.device = device
        self.width, self.height, self.view_count = width, height, view_count
        # The largest chunk of views that fits and divides the stack, so every chunk has the set-up size.
        limit = max(_MAX_ROWS // height, 1)
        self.chunk_views = max(v for v in range(1, min(limit, view_count) + 1) if view_count % v == 0)
        self.rows = self.chunk_views * height
        options = native.DenoiserOptions()
        options.guideAlbedo = 1
        options.guideNormal = 1
        with wp.ScopedDevice(device):
            self._denoiser = wo.get_context(device).native.denoiserCreate(native.DENOISER_MODEL_KIND_AOV, options)
            sizes = self._denoiser.computeMemoryResources(width, self.rows)
            self._state = wp.empty(max(sizes.stateSizeInBytes, 1), dtype=wp.uint8)
            self._scratch_size = sizes.withoutOverlapScratchSizeInBytes
            self._scratch = wp.empty((self._scratch_size + 7) // 8, dtype=wp.uint64)
            self._average_color = wp.empty(3, dtype=wp.float32)
            self._params = native.DenoiserParams()
            self._params.hdrAverageColor = self._average_color.ptr
            pixels = width * height * view_count
            self.color, self.albedo, self.normal, self.output = (wp.empty(pixels, dtype=wp.vec4f) for _ in range(4))
            self._denoiser.setup(
                wp.get_stream(device).cuda_stream,
                width,
                self.rows,
                self._state.ptr,
                self._state.size,
                self._scratch.ptr,
                self._scratch_size,
            )
        # One guide and layer binding per chunk, each pointing into the full buffers.
        self._chunks = []
        chunk_bytes = 16 * width * self.rows
        for chunk in range(view_count // self.chunk_views):
            offset = chunk * chunk_bytes
            guides = native.DenoiserGuideLayer()
            guides.albedo = self._image(self.albedo, offset)
            guides.normal = self._image(self.normal, offset)
            layer = native.DenoiserLayer()
            layer.input = self._image(self.color, offset)
            layer.output = self._image(self.output, offset)
            self._chunks.append((guides, layer))

    def _image(self, array: wp.array, offset: int) -> native.Image2D:
        image = native.Image2D()
        image.data = array.ptr + offset
        image.width = self.width
        image.height = self.rows
        image.pixelStrideInBytes = 16
        image.rowStrideInBytes = 16 * self.width
        image.format = native.PIXEL_FORMAT_FLOAT4
        return image

    def apply(
        self,
        srgb: bool,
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
        """Denoise ``hdr_color`` in place and repack it into ``out_color``.

        Misses keep their clear color, and views ``world_indices`` preserves keep every pixel.
        """
        count = self.width * self.height * self.view_count
        wp.launch(
            _prepare_inputs,
            dim=count,
            inputs=[
                self.width * self.height,
                srgb,
                camera_transforms,
                world_indices,
                wp.uint32(miss_shape_index),
                shape_index,
                hdr_color,
                color,
                albedo,
                normal,
            ],
            outputs=[self.color, self.albedo, self.normal],
            device=self.device,
        )
        with wp.ScopedDevice(self.device):
            stream = wp.get_stream(self.device).cuda_stream
            for guides, layer in self._chunks:
                self._denoiser.computeAverageColor(
                    stream, layer.input, self._average_color.ptr, self._scratch.ptr, self._scratch_size
                )
                self._denoiser.invoke(
                    stream,
                    self._params,
                    self._state.ptr,
                    self._state.size,
                    guides,
                    layer,
                    1,
                    0,
                    0,
                    self._scratch.ptr,
                    self._scratch_size,
                )
        wp.launch(
            _write_outputs,
            dim=count,
            inputs=[
                self.width * self.height,
                srgb,
                world_indices,
                wp.uint32(miss_shape_index),
                shape_index,
                self.output,
                hdr_color,
                out_color,
            ],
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
