# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import enum
from dataclasses import dataclass

import warp as wp

from ..utils.color import ColorSpace


class LightType(enum.IntEnum):
    """Light types supported by the Warp raytracer."""

    SPOTLIGHT = 0
    """Spotlight."""

    DIRECTIONAL = 1
    """Directional Light."""


class RenderOrder(enum.IntEnum):
    """Render Order"""

    PIXEL_PRIORITY = 0
    """Render the same pixel of every view before continuing to the next one"""
    VIEW_PRIORITY = 1
    """Render all pixels of a whole view before continuing to the next one"""
    TILED = 2
    """Render pixels in tiles, defined by tile_width x tile_height"""


class WorldRenderFlag(enum.IntEnum):
    """Negative disable sentinels for the per-view ``world_indices`` array.

    Each entry of ``world_indices`` is either a non-negative world index to
    render for that view, or one of these negative sentinels to skip the view.
    """

    DISABLE_PRESERVE = -101
    """Skip rendering and leave output pixels unchanged."""

    DISABLE_CLEAR = -102
    """Skip rendering and write clear values to output pixels."""


class GaussianRenderMode(enum.IntEnum):
    """Gaussian Render Mode"""

    FAST = 0
    """Fast Render Mode"""

    QUALITY = 1
    """Quality Render Mode, collect hits until minimum transmittance is reached"""


class AntiAliasing(enum.IntEnum):
    """Anti-aliasing mode applied to multisampled camera-ray bundles."""

    NONE = 0
    """Resolve a single ray per pixel. Multisample ray bundles are rejected."""

    SSAA = 1
    """Supersample: trace and shade every ray in the bundle, then average the results.

    Highest quality and highest cost; shading runs once per sample.
    """

    MSAA = 2
    """Multisample: resolve every ray against its own nearest hit and reuse shading
    for subsamples covering the same surface.

    Anti-aliases silhouettes against both the background and other objects at a fraction of
    the :attr:`SSAA` cost when shading is expensive. Each surface is shaded using
    the first ray in bundle order that hits it, which may not be the covered ray
    nearest the pixel center. The built-in ray helpers put a center ray first for
    three or more samples, but surfaces missed by that ray can still be shaded
    off-center. Interior shading is not supersampled.
    Standalone particles and deformable triangle meshes use the particle or face index
    alongside their shared hit IDs, so distinct surfaces are shaded separately.
    """


class DeformableSurfaceMode(enum.IntEnum):
    """Which deformable surfaces a :class:`~newton.sensors.SensorCamera` uploads and renders.

    Visual meshes can overlap the simulation surface or lie inside it. Drawing both may
    hide parts of the visual mesh. The choice is made when the sensor is constructed.

    .. experimental::

        This option may change without a formal deprecation cycle while deformable visual
        support is experimental.
    """

    BOTH = 0
    """Render the simulation triangles (cloth and soft-body surfaces) and the visual meshes, as the viewers do."""
    SIMULATION_ONLY = 1
    """Render the simulation triangles only; the model's visual meshes are left out."""
    VISUAL_ONLY = 2
    """Render the visual meshes only; every simulation triangle is left out, including surfaces without a visual mesh."""


class RenderMode(enum.IntEnum):
    """How a camera computes the color of the surfaces its rays hit.

    Depth, normal, shape-index and albedo outputs come from the first hit and are the same in
    every mode, up to floating-point rounding; only color and HDR color differ.

    .. experimental::

        :attr:`PATH_TRACE` is a prototype and may change without a formal deprecation cycle.
    """

    RAYTRACE = 0
    """Direct lighting at the first hit: the lights, hard shadows and hemispheric ambient light.

    One ray per pixel plus one shadow ray per light, for high throughput.
    """

    PATH_TRACE = 1
    """Monte Carlo path tracing with physically based materials, for high fidelity.

    Each pixel averages :attr:`RenderConfig.path_samples_per_pixel` paths of up to
    :attr:`RenderConfig.path_max_bounces` bounces. Surfaces reflect with a metallic-roughness
    BRDF (Lambert diffuse plus GGX specular), emit their emissive color, and receive light from
    the lights and from the ambient sky and ground, which act as an environment light.
    Lights use physical falloff: spot lights fall off with the inverse square of distance.
    Materials come from the ``render`` shape attributes registered with
    :meth:`~newton.sensors.SensorCamera.register_custom_attributes`, falling back to each mesh's
    :attr:`~newton.Mesh.roughness` and :attr:`~newton.Mesh.metallic`.
    """


class TextureProjectionMode(enum.IntEnum):
    """Projection mode for texture-mapped shapes without authored UVs."""

    CUBIC = 0
    """Project from the dominant local axis and sample once."""

    TRIPLANAR = 1
    """Blend samples from all three local axes using normal-based weights."""


@dataclass(unsafe_hash=True)
class RenderConfig:
    """Raytrace render settings shared across all worlds."""

    enable_global_world: bool = True
    """Include shapes that belong to no specific world."""

    enable_textures: bool = False
    """Enable texture-mapped rendering for shapes and skinned meshes."""

    texture_projection_mode: TextureProjectionMode = TextureProjectionMode.CUBIC
    """Projection mode for texture-mapped shapes without UVs."""

    enable_shadows: bool = False
    """Enable shadow rays for directional lights.

    Shadows are only rendered when a light also casts them (e.g. a light created
    via :meth:`~newton.sensors.SensorCamera.create_default_light` with
    ``enable_shadows=True``); with no shadow-casting light this setting has no
    effect.
    """

    enable_ambient_lighting: bool = True
    """Enable ambient lighting for the scene."""

    enable_particles: bool = True
    """Enable standalone particle rendering.

    When the model has simulation triangles, particles referenced by them or by
    tetrahedra are not emitted as spheres, even when that surface is hidden.
    """

    enable_backface_culling: bool = True
    """Cull back-facing triangles of rigid meshes and deformable surfaces.

    When disabled, deformable triangle surfaces render from both sides with
    normals oriented toward the camera.
    """

    enable_fast_math: bool = True
    """Compile render kernels with CUDA fast math."""

    output_color_space: ColorSpace = ColorSpace.SRGB
    """Color space for packed color and albedo outputs.

    Use ``ColorSpace.SRGB`` for display-encoded bytes or
    ``ColorSpace.LINEAR`` for linear RGB bytes.
    """

    render_order: RenderOrder = RenderOrder.PIXEL_PRIORITY
    """Render traversal order (see :class:`RenderOrder`)."""

    anti_aliasing: AntiAliasing = AntiAliasing.NONE
    """Anti-aliasing mode applied to multisampled ray bundles (see :class:`AntiAliasing`).

    Has no effect on single-sample ray bundles. Multisampled bundles require
    :attr:`AntiAliasing.SSAA` or :attr:`AntiAliasing.MSAA`.
    """

    tile_width: int = 16
    """Tile width [px] for ``RenderOrder.TILED`` traversal."""

    tile_height: int = 8
    """Tile height [px] for ``RenderOrder.TILED`` traversal."""

    block_dim: int = 64
    """Thread block dimension forwarded to ``wp.launch`` for the render megakernel.

    Launch-time tuning only: it does not affect kernel codegen, so the renderer
    excludes it from the kernel cache key and changing it never triggers a
    recompilation. The OptiX backend ignores it.
    """

    max_distance: float = 1000.0
    """Maximum ray distance [m]."""

    render_mode: RenderMode = RenderMode.RAYTRACE
    """How color is computed (see :class:`RenderMode`); switch it per render call to trade speed for fidelity."""

    path_samples_per_pixel: int = 16
    """Paths averaged per pixel with :attr:`RenderMode.PATH_TRACE`.

    Launch-time only, like :attr:`block_dim`: changing it does not recompile the kernel.
    """

    path_max_indirect: float = 10.0
    """Largest linear radiance a bounce may add to a path with :attr:`RenderMode.PATH_TRACE`, or 0 for no limit.

    Clamping removes the bright speckles of rare paths, such as caustics through mirrors, at the cost of
    some energy. Launch-time only.
    """

    path_denoise: bool = False
    """Denoise color with the OptiX AI denoiser, guided by albedo and normals, with :attr:`RenderMode.PATH_TRACE`.

    Needs a CUDA device and the ``newton[optix]`` extra, on either backend. Views are denoised in stacks of
    up to 4096 rows, so the top and bottom rows of a view can see a little of its neighbors. Launch-time only.
    """

    path_max_bounces: int = 4
    """Surfaces each path scatters from with :attr:`RenderMode.PATH_TRACE`.

    The ray leaving the last of them still collects the emission or sky it finds. Compiled in.
    """

    gaussians_mode: GaussianRenderMode = GaussianRenderMode.FAST
    """Gaussian splatting render mode (see :class:`GaussianRenderMode`)."""

    gaussians_min_transmittance: float = 0.49
    """Minimum transmittance before early-out during Gaussian rendering."""

    gaussians_max_num_hits: int = 20
    """Maximum Gaussian hits accumulated per ray."""


@dataclass(unsafe_hash=True)
class RenderState:
    """Mutable flags tracking which render outputs are active."""

    num_gaussians: int = 0
    has_particles: bool = False
    has_world_indices: bool = False
    has_shape_textures: bool = False
    has_triangle_mesh_textures: bool = False
    render_color: bool = False
    render_depth: bool = False
    render_forward_depth: bool = False
    render_shape_index: bool = False
    render_normal: bool = False
    render_albedo: bool = False
    render_hdr_color: bool = False
    has_view_clip: bool = False


@dataclass(unsafe_hash=True)
class ClearData:
    """Default values written to output images before rendering."""

    clear_color: int = 0
    """Packed RGBA value written to the color output."""
    clear_depth: float = 0.0
    """Depth value written to the depth and forward-depth outputs [m]."""
    clear_shape_index: int = 0xFFFFFFFF
    """Shape-index sentinel written to the shape-index output."""
    clear_normal: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """Normal vector written to the normal output."""
    clear_albedo: int = 0
    """Packed RGBA value written to the albedo output."""


@wp.struct
class MeshData:
    """Per-mesh auxiliary vertex data for texture mapping and smooth shading.

    Attributes:
        uvs: Per-vertex UV coordinates, shape ``[vertex_count, 2]``, dtype ``vec2f``.
        normals: Per-vertex normals for smooth shading, shape ``[vertex_count, 3]``, dtype ``vec3f``.
    """

    uvs: wp.array[wp.vec2f]
    normals: wp.array[wp.vec3f]


@wp.struct
class TextureData:
    """Texture image data for surface shading during raytracing.

    Uses a hardware-accelerated ``wp.Texture2D`` with bilinear filtering.

    Attributes:
        texture: 2D Texture as ``wp.Texture2D``.
        repeat: UV tiling factors along U and V axes.
    """

    texture: wp.Texture2D
    repeat: wp.vec2f
