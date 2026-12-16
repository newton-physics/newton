# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import ctypes
import logging
import math
import weakref
from collections.abc import Callable, Sequence
from typing import Any, Literal

import numpy as np
import warp as wp

from ..core.types import Devicelike, override
from ..geometry.types import GeoType
from .camera import Camera
from .gui.viewer_gui import ViewerGui
from .kernels import pack_rgb8_frame, update_shape_xforms
from .optix_recording import LiveMp4Recorder
from .picking import Picking
from .viewer import Layer, ViewerBase, _normalize_geo_scale, _plane_dimensions

logger = logging.getLogger(__name__)

_INSTALL_OPTIX = (
    "ViewerOptix requires warp-optix 0.4 with path tracing. Install it with "
    '`uv sync --extra optix` or `pip install "newton[optix]"` on a supported Python 3.12 platform.'
)
_DLSS_QUALITY_NAMES = {
    "performance": "max_perf",
    "balanced": "balanced",
    "quality": "max_quality",
    "ultra_performance": "ultra_performance",
    "native": "dlaa",
}

try:
    from warp_optix.pathtracing import ViewerBackend as _OptixViewerBackend
    from warp_optix.pathtracing import dlss_rr_requirements
except ImportError as error:
    _WARP_OPTIX_IMPORT_ERROR: ImportError | None = error

    class _OptixViewerBackend:
        """Keep :mod:`newton.viewer` importable without the optional backend."""

        def __init__(self, *args, **kwargs):
            del args, kwargs
            raise ImportError(_INSTALL_OPTIX) from _WARP_OPTIX_IMPORT_ERROR

        def end_frame(self):
            return

        def log_mesh(self, *args, **kwargs):
            del args, kwargs

        def log_instances(self, *args, **kwargs):
            del args, kwargs

        def log_lines(self, *args, **kwargs):
            del args, kwargs

        def apply_forces(self, *args, **kwargs):
            del args, kwargs

        def close(self):
            return

else:
    _WARP_OPTIX_IMPORT_ERROR = None


def _make_picking(model, **_backend_gains) -> Picking:
    """Create Newton's picking with its own spring gains.

    The path-tracing backend requests a 50 1/s^2 spring, which pulls a body
    10 cm from the cursor with only 5 m/s^2 and cannot lift it against
    gravity. Newton's defaults hold a picked body near the cursor and limit
    the pull acceleration instead of damping it away.
    """
    return Picking(model)


@wp.kernel
def _apply_optix_color_palette(
    colors: wp.array[wp.vec3],
    indices: wp.array[wp.int32],
    defaults: wp.array[wp.vec3],
    eligible: wp.array[wp.int32],
    palette: wp.array[wp.vec3],
    output: wp.array[wp.vec3],
):
    index = wp.tid()
    color = colors[index]
    default = defaults[index]
    if (
        eligible[index] != 0
        and wp.abs(color[0] - default[0]) <= 1.0e-6
        and wp.abs(color[1] - default[1]) <= 1.0e-6
        and wp.abs(color[2] - default[2]) <= 1.0e-6
    ):
        color = palette[indices[index] % len(palette)]
    output[index] = color


@wp.kernel
def _flag_nonopaque_shapes(
    opacities: wp.array[wp.float32], slot_to_shape: wp.array[wp.int32], flag: wp.array[wp.int32]
):
    if opacities[slot_to_shape[wp.tid()]] != 1.0:
        wp.atomic_or(flag, 0, 1)


@wp.kernel
def _packed_optix_colors(
    model_colors: wp.array[wp.vec3],
    slot_to_shape: wp.array[wp.int32],
    indices: wp.array[wp.int32],
    defaults: wp.array[wp.vec3],
    eligible: wp.array[wp.int32],
    ground: wp.array[wp.int32],
    ground_color: wp.vec3,
    palette: wp.array[wp.vec3],
    raw_colors: wp.array[wp.vec3],
    output: wp.array[wp.vec3],
):
    slot = wp.tid()
    color = model_colors[slot_to_shape[slot]]
    raw_colors[slot] = color
    default = defaults[slot]
    if ground[slot] != 0:
        color = ground_color
    elif (
        eligible[slot] != 0
        and wp.abs(color[0] - default[0]) <= 1.0e-6
        and wp.abs(color[1] - default[1]) <= 1.0e-6
        and wp.abs(color[2] - default[2]) <= 1.0e-6
    ):
        color = palette[indices[slot] % len(palette)]
    output[slot] = color


@wp.kernel
def _apply_optix_plane_checker_material(
    source: wp.array[wp.vec4],
    u_subdiv: float,
    v_subdiv: float,
    output: wp.array[wp.vec4],
):
    index = wp.tid()
    source_index = 0 if len(source) == 1 else index
    material = source[source_index]
    output[index] = wp.vec4(material[0], material[1], u_subdiv, v_subdiv)


def _keep_presented_image(_mapped_image: wp.array, _frame_index: int, _elapsed: float) -> None:
    """Leave the presentation buffer untouched so the last traced image stays on screen."""


class _OptixOverlayRenderer:
    """Rendering controls consumed by the shared Newton GUI."""

    def __init__(self, window):
        self.window = window
        self.line_width = 1.5
        self.arrow_scale = 1.0
        self.arrow_length_scale = 1.0
        self.joint_scale = 1.0


class ViewerOptix(_OptixViewerBackend, ViewerBase):
    """Interactive OptiX path-tracing viewer with DLSS Ray Reconstruction.

    .. experimental::
        :class:`ViewerOptix` and its OptiX-specific options may change without
        the normal deprecation period while the Warp OptiX renderer is at a
        0.x release.

    This viewer adapts Warp OptiX to Newton's common viewer interface. It
    supports model and state logging, camera navigation, body picking, an
    ImGui overlay, and headless frame extraction. Install the ``optix`` extra.

    The supported interface is :class:`~newton.viewer.ViewerBase` plus the
    members documented on this class. Other attributes inherited from the
    Warp OptiX renderer are implementation details.
    """

    _DEFAULT_COLOR_PALETTE = (
        (0.86, 0.06, 0.02),  # red
        (0.92, 0.22, 0.01),  # vermilion
        (0.94, 0.42, 0.01),  # orange
        (0.88, 0.62, 0.01),  # amber
        (0.78, 0.72, 0.01),  # yellow
        (0.46, 0.72, 0.01),  # chartreuse
        (0.03, 0.60, 0.12),  # green
        (0.00, 0.58, 0.38),  # turquoise
        (0.00, 0.62, 0.68),  # cyan
        (0.00, 0.53, 0.88),  # azure
        (0.06, 0.30, 0.88),  # blue
        (0.22, 0.12, 0.78),  # indigo
        (0.42, 0.10, 0.76),  # violet
        (0.58, 0.08, 0.68),  # purple
    )

    def __init__(
        self,
        width: int = 1920,
        height: int = 1080,
        vsync: bool = False,
        headless: bool = False,
        paused: bool = False,
        *,
        fps: int = 0,
        num_frames: int | None = None,
        enable_dlss_rr: bool = True,
        dlss_quality: str = "performance",
        samples_per_frame: int = 1,
        max_bounces: int = 3,
        direct_light_samples: int = 1,
        enable_imgui: bool = True,
        max_instances: int = 16384,
        ground_color: tuple[float, float, float] = (0.7, 0.7, 0.7),
        ground_roughness: float = 0.8,
        ground_checker_size: float | None = 1.0,
        default_roughness: float = 0.42,
        default_ior: float = 1.46,
        default_specular: float = 0.75,
        default_clearcoat: float = 0.03,
        default_clearcoat_roughness: float = 0.4,
        default_color_palette: Sequence[Sequence[float]] | None = None,
        time_of_day: float = 12.0,
        sky_azimuth: float = 0.0,
        sky_intensity: float = 1.0,
        grayscale_sky: float | bool = 0.0,
        exposure: float = 0.68,
        contrast: float = 1.08,
        saturation: float = 1.1,
        headlight_intensity: float = 0.0,
        denoiser: Literal["auto", "dlss", "optix", "none"] | None = None,
        enable_texture_mipmaps: bool = False,
        device: Devicelike = None,
        _api: Any = None,
    ):
        """Initialize the OptiX path-tracing viewer.

        Args:
            width: Render width in pixels.
            height: Render height in pixels.
            vsync: Enable vertical synchronization for the presentation window.
            headless: Render without opening a window.
            paused: Start with simulation stepping paused.
            fps: Standalone presentation frame rate. Use ``0`` for uncapped
                rendering.
            num_frames: Maximum number of headless viewer-loop frames.
                Windowed viewers run until the window closes.
            enable_dlss_rr: Enable DLSS Ray Reconstruction when available.
            dlss_quality: DLSS input-resolution/quality mode. Supported values
                are ``"performance"``, ``"balanced"``, ``"quality"``,
                ``"ultra_performance"``, and ``"native"``.
            samples_per_frame: Path-traced samples per frame when DLSS is disabled.
                DLSS Ray Reconstruction always consumes one sample per frame.
            max_bounces: Maximum number of path bounces. Lower values render faster
                but lose some indirect illumination and reflection depth. The
                rendering panel can raise it up to 16.
            direct_light_samples: Direct-light samples evaluated at each surface hit.
            enable_imgui: Enable the interactive ImGui overlay.
            max_instances: Maximum number of OptiX scene instances.
            ground_color: Display-sRGB color used for plane geometry.
            ground_roughness: Roughness used for plane geometry.
            ground_checker_size: Checker size [m] used for plane geometry.
                ``None`` disables the checker overlay.
            default_roughness: Roughness used for primitive geometry without
                authored material properties.
            default_ior: Index of refraction used for un-authored dielectrics.
            default_specular: Dielectric specular strength in the range [0, 1].
            default_clearcoat: Secondary clearcoat lobe strength in the range [0, 1].
            default_clearcoat_roughness: Secondary clearcoat lobe roughness in
                the range (0, 1].
            default_color_palette: Display-sRGB colors used in place of
                Newton's automatically assigned shape colors. Authored mesh
                colors and explicit shape colors are preserved, except an
                explicit color equal to the automatic color Newton assigns to
                that shape, which is indistinguishable from it. ``None`` uses
                the saturated OptiX palette.
            time_of_day: Procedural-sky time in hours, in the range [0, 24].
            sky_azimuth: Horizontal sun-angle offset [degrees], in the range
                [-180, 180].
            sky_intensity: Procedural-sky illumination multiplier.
            grayscale_sky: Blend toward a grayscale physical sky in [0, 1],
                preserving the maximum RGB component as brightness.
            exposure: Linear display exposure multiplier.
            contrast: Display contrast multiplier.
            saturation: Display saturation multiplier.
            headlight_intensity: Brightness of a small light that follows the
                camera, as the irradiance it adds 1 m in front of the camera.
                ``0`` adds no light.
            denoiser: Denoiser to use: ``"auto"``, ``"dlss"``, ``"optix"``, or
                ``"none"``. ``None`` prefers DLSS Ray Reconstruction when
                ``enable_dlss_rr`` is set and the GPU supports it, and otherwise
                selects automatically.
            enable_texture_mipmaps: Generate full mip chains for mesh textures.
            device: CUDA device for rendering. Defaults to the current CUDA device.
        """
        if _WARP_OPTIX_IMPORT_ERROR is not None:
            raise ImportError(_INSTALL_OPTIX) from _WARP_OPTIX_IMPORT_ERROR

        self.gui: ViewerGui | None = None
        self.show_ui = True
        self._vsync = bool(vsync)
        self._camera_dirty = True
        self._has_rendered_frame = False
        self._rendered_this_frame = False
        self._rendered_output: weakref.ReferenceType[wp.array] | None = None
        self._standalone_mesh_instances: dict[str, int] = {}
        self._double_sided_meshes: set[str] = set()
        self._step_requested = False
        self._reset_callback: Callable[[], None] | None = None
        self._ground_color = tuple(float(channel) for channel in ground_color)
        if len(self._ground_color) != 3 or not all(0.0 <= channel <= 1.0 for channel in self._ground_color):
            raise ValueError("ground_color must contain three values in the range [0, 1]")
        self._ground_roughness = float(ground_roughness)
        self._ground_checker_size = None if ground_checker_size is None else float(ground_checker_size)
        if self._ground_checker_size is not None and self._ground_checker_size <= 0.0:
            raise ValueError("ground_checker_size must be positive or None")
        self._default_roughness = float(default_roughness)
        for name, value in (
            ("ground_roughness", self._ground_roughness),
            ("default_roughness", self._default_roughness),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in the range [0, 1]")

        self._optix_ground_meshes: set[str] = set()
        self._optix_ground_subdivisions: dict[str, tuple[float, float]] = {}
        self._ground_color_arrays: dict[int, wp.array[wp.vec3]] = {}
        self._manual_ground_material_arrays: dict[str, wp.array[wp.vec4]] = {}
        self._optix_default_material_meshes: set[str] = set()
        self._optix_model_shape_batches: dict[str, ViewerBase.ShapeInstances] = {}
        self._optix_palette_metadata: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._optix_palette_device_metadata: dict[str, tuple[wp.array, wp.array, wp.array]] = {}
        self._optix_palette_color_arrays: dict[str, wp.array[wp.vec3]] = {}
        self._optix_palette_array: wp.array[wp.vec3] | None = None
        self._packed_shape_updates = {}
        self._nonopaque_shape_flag = None
        self._default_color_palette = self._validate_color_palette(
            self._DEFAULT_COLOR_PALETTE if default_color_palette is None else default_color_palette
        )
        self._time_of_day = self._validate_time_of_day(time_of_day)
        self._sky_azimuth = self._validate_sky_azimuth(sky_azimuth)
        self._sky_intensity = self._validate_sky_intensity(sky_intensity)
        self._grayscale_sky = self._validate_grayscale_sky(grayscale_sky)
        self._headlight_intensity = self._validate_headlight_intensity(headlight_intensity)
        self._headlight_index: int | None = None
        if int(max_bounces) < 1:
            raise ValueError("max_bounces must be at least 1")
        if num_frames is not None:
            if not isinstance(num_frames, int) or isinstance(num_frames, bool):
                raise TypeError("num_frames must be an integer or None")
            if num_frames < 0:
                raise ValueError("num_frames must be non-negative")
        self.lines = {}
        self._material_arrays: dict[tuple[int, float, float, float], wp.array[wp.vec4]] = {}
        self.arrows = {}
        self.renderer: _OptixOverlayRenderer | None = None
        self._overlay_line_shader = None
        self._overlay_arrow_shader = None
        self._overlay_depth_texture = None
        self._overlay_depth_pbo = None
        self._overlay_depth_cuda = None
        self._overlay_depth_size = (0, 0)
        if denoiser is not None and denoiser not in ("auto", "dlss", "optix", "none"):
            raise ValueError(f"Unsupported denoiser {denoiser!r}")
        # ``_api`` injects a renderer stand-in for tests; it is not public API.
        kwargs: dict[str, Any] = {
            "picking_factory": _make_picking,
            "enable_texture_mipmaps": bool(enable_texture_mipmaps),
        }
        if _api is not None:
            kwargs["api"] = _api
        if denoiser is not None:
            kwargs["denoiser"] = denoiser
        # Shift+R includes the current viewer FPS in the recording.
        self._recorder = LiveMp4Recorder()
        render_device = wp.get_device("cuda" if device is None else device)
        if _api is None and not render_device.is_cuda:
            raise ValueError("ViewerOptix requires a CUDA device.")
        prefer_dlss = False
        if denoiser is None and _api is None:
            kwargs["denoiser"] = "auto"
            if enable_dlss_rr:
                support = dlss_rr_requirements(render_device)
                prefer_dlss = support["supported"]
                if prefer_dlss:
                    kwargs["denoiser"] = "none"
                else:
                    logger.warning("DLSS Ray Reconstruction unavailable: %s", support["reason"])
        with wp.ScopedDevice(render_device):
            super().__init__(
                width=width,
                height=height,
                title="Newton OptiX Viewer",
                fps=fps,
                device=str(render_device),
                headless=headless,
                paused=paused,
                render_when_paused=True,
                dlss_quality=_DLSS_QUALITY_NAMES.get(dlss_quality, dlss_quality),
                samples_per_frame=samples_per_frame,
                max_bounces=max(int(max_bounces), self._MAX_COMPILED_BOUNCES),
                direct_light_samples=direct_light_samples,
                enable_imgui=False,
                vsync=vsync,
                max_instances=max_instances,
                default_ior=default_ior,
                default_specular=default_specular,
                default_clearcoat=default_clearcoat,
                default_clearcoat_roughness=default_clearcoat_roughness,
                **kwargs,
            )
            try:
                self.num_frames = num_frames if headless else None
                self.set_ray_budget(max_bounces=int(max_bounces))
                self.exposure = exposure
                self.tonemap_contrast = contrast
                self.tonemap_saturation = saturation
                self._apply_time_of_day(reset_history=False)
                if prefer_dlss:
                    try:
                        self.set_denoiser("dlss")
                    except RuntimeError as error:
                        logger.warning("DLSS Ray Reconstruction unavailable: %s", error)
                        self.set_denoiser("auto")
                camera_width, camera_height = self.width, self.height
                if self._presenter is not None:
                    camera_width, camera_height = self._presenter.window.get_framebuffer_size()
                self.camera = Camera(width=camera_width, height=camera_height, up_axis="Z")
                self._apply_camera()
                if self._presenter is not None:
                    self._init_gl_overlay()
                    self._presenter.set_draw_overlay(self._draw_newton_overlay)
                    if enable_imgui:
                        self.gui = ViewerGui(self, self._presenter.window)
                        self.gui.register_ui_callback(self._ui_populate_rendering_panel, position="rendering")
            except BaseException:
                self.close()
                raise

    _MAX_COMPILED_BOUNCES = 16
    _HEADLIGHT_RADIUS = 0.05  # [m]
    _HEADLIGHT_BACKOFF = 0.3  # behind the camera, so the light never shows in view [m]

    @staticmethod
    def _validate_headlight_intensity(value: float) -> float:
        value = float(value)
        if not math.isfinite(value) or value < 0.0:
            raise ValueError("headlight_intensity must be finite and nonnegative")
        return value

    @property
    def headlight_intensity(self) -> float:
        """Irradiance the camera headlight adds 1 m in front of the camera; ``0`` disables it."""
        return self._headlight_intensity

    @headlight_intensity.setter
    def headlight_intensity(self, value: float) -> None:
        value = self._validate_headlight_intensity(value)
        if value != self._headlight_intensity:
            self._headlight_intensity = value
            # Rebuilding the scene uploads the new radiance and restarts accumulation.
            self._scene_dirty = True

    def _headlight_entry(self) -> tuple[tuple[float, float, float], float, tuple[float, float, float], float]:
        """Renderer-space sphere light that follows the camera."""
        rotation = self._global_transform[:3, :3]
        position = rotation @ (self._camera_position - self._HEADLIGHT_BACKOFF * self._physics_camera_front())
        # A sphere of radiance L and radius r gives an irradiance of L * pi * r^2 / d^2 at distance d.
        radiance = self._headlight_intensity / (math.pi * self._HEADLIGHT_RADIUS**2)
        return tuple(float(x) for x in position), self._HEADLIGHT_RADIUS, (1.0, 1.0, 1.0), radiance

    def _flush_scene(self) -> None:
        """Flush scene changes and move the camera headlight to the camera."""
        if self._headlight_intensity > 0.0 and self._headlight_index is None:
            self._scene_dirty = True
        if self._scene_dirty and (self._headlight_intensity > 0.0 or self._headlight_index is not None):
            lights = self._api.scene._sphere_lights
            entry = self._headlight_entry()
            if self._headlight_index is not None and self._headlight_index < len(lights):
                lights[self._headlight_index] = entry
            else:
                self._headlight_index = self._api.scene.add_light_sphere(*entry)
        super()._flush_scene()
        if self._headlight_index is not None and self._api.scene._sphere_light_data is not None:
            position, radius, color, radiance = self._headlight_entry()
            row = np.zeros(8, dtype=np.float32)
            row[:3] = position
            row[3] = radius
            row[4:7] = np.asarray(color) * radiance
            self._api.scene._sphere_light_data[self._headlight_index].assign(row)

    @property
    def picking(self):
        """Return the Newton picking helper, if picking is available."""
        return getattr(self, "_picking", None)

    @property
    def paused(self) -> bool:
        """Return whether simulation stepping is paused."""
        return bool(getattr(self, "_paused", False))

    @paused.setter
    def paused(self, value: bool) -> None:
        self._paused = bool(value)

    @property
    def ui(self):
        """Return the shared UI object, matching :class:`ViewerGL`."""
        return self.gui.ui if self.gui is not None else None

    @property
    def vsync(self) -> bool:
        """Return whether presentation waits for vertical synchronization."""
        return self._vsync

    @vsync.setter
    def vsync(self, enabled: bool) -> None:
        self._vsync = bool(enabled)
        if self._presenter is not None:
            self._presenter.window.set_vsync(self._vsync)

    @property
    def exposure(self) -> float:
        """Return the linear display exposure multiplier."""
        return self.tonemap_exposure

    @exposure.setter
    def exposure(self, value: float) -> None:
        """Set the nonnegative linear display exposure multiplier."""
        self.tonemap_exposure = value

    @property
    def dlss_quality(self) -> str:
        """Return the current DLSS quality in Newton's CLI vocabulary."""
        quality = self._api.dlss_quality
        return next((name for name, mode in _DLSS_QUALITY_NAMES.items() if mode == quality), quality)

    @dlss_quality.setter
    def dlss_quality(self, value: str) -> None:
        """Change the DLSS input resolution and reset reconstruction history."""
        self.set_denoiser(self.denoiser, dlss_quality=_DLSS_QUALITY_NAMES.get(value, value))

    def _init_gl_overlay(self) -> None:
        """Initialize shared Newton GL shaders in the OptiX window context."""
        from .gl.opengl import RendererGL  # noqa: PLC0415
        from .gl.shaders import ShaderArrow, ShaderLine  # noqa: PLC0415

        self._presenter.window.switch_to()
        RendererGL.initialize_gl()
        self._overlay_line_shader = ShaderLine(RendererGL.gl)
        self._overlay_arrow_shader = ShaderArrow(RendererGL.gl)
        self.renderer = _OptixOverlayRenderer(self._presenter.window)

    @override
    def _arrow_scale(self) -> float:
        """Return the shared UI's contact-arrow length multiplier."""
        if self.renderer is None:
            return 1.0
        return self.renderer.arrow_length_scale

    @override
    def _joint_scale(self) -> float:
        """Return the shared UI's joint-axis length multiplier."""
        if self.renderer is None:
            return 1.0
        return self.renderer.joint_scale

    def _shape_update_signature(self) -> tuple:
        """Return host-side state that invalidates the packed instance mapping."""
        return (
            id(self.model),
            self._active_layer_id,
            bool(self.layer.visible),
            bool(self.show_collision),
            bool(self.show_visual),
            bool(self.show_ground),
            bool(self.show_static),
            len(self._shape_instances),
        )

    def _log_shapes_packed(self, state) -> bool:
        """Update packed model instances with a constant number of CUDA launches."""
        packed = self._shape_instance_arrays
        if not self.device.is_cuda or not packed or not len(packed["xforms"]) or state.body_q is None:
            return False
        signature = (
            self._shape_update_signature(),
            id(packed),
            self._default_roughness,
            self._ground_roughness,
            id(self._optix_palette_array),
        )
        cached = self._packed_shape_updates.get(self._active_layer_id)
        changed = any(b.colors_changed or b.opacities_changed for b in self._shape_instances.values())
        if self._scene_dirty or self.model_changed or changed or cached is None or cached[0] != signature:
            ViewerBase._log_shapes(self, state)
            self._packed_shape_updates.pop(self._active_layer_id, None)
            if not self._scene_dirty:
                self._cache_packed_shape_updates(packed, signature)
            return True

        _, ids, material_ids, indices, defaults, eligible, ground, colors, properties = cached
        if self.model.shape_opacity is not None:
            # The packed path skips the per-batch opacity checks in log_instances().
            # Download one flag instead of copying the model's opacity array.
            flag = self._nonopaque_shape_flag
            if flag is None or flag.device != self.device:
                flag = self._nonopaque_shape_flag = wp.empty(1, dtype=wp.int32, device=self.device)
            flag.zero_()
            wp.launch(
                _flag_nonopaque_shapes,
                dim=len(ids),
                inputs=[self.model.shape_opacity, self._slot_to_shape_wp],
                outputs=[flag],
                device=self.device,
                record_tape=False,
            )
            if flag.numpy()[0]:
                raise ValueError("ViewerOptix only supports fully opaque instances.")
        wp.launch(
            update_shape_xforms,
            dim=len(ids),
            inputs=[
                packed["xforms"],
                packed["parents"],
                state.body_q,
                packed["worlds"],
                self.world_offsets,
                self.layer.xform,
            ],
            outputs=[packed["world_xforms"]],
            device=self.device,
        )
        wp.launch(
            _packed_optix_colors,
            dim=len(ids),
            inputs=[
                self.model.shape_color,
                self._slot_to_shape_wp,
                indices,
                defaults,
                eligible,
                ground,
                wp.vec3(*self._ground_color),
                self._optix_palette_array,
                packed["colors"],
                colors,
            ],
            device=self.device,
        )
        self._api.set_instance_transform_arrays(ids, packed["world_xforms"], packed["scales"], self._global_transform)
        self._api.set_instance_material_arrays(material_ids, colors, properties)
        self._transforms_dirty = True
        return True

    def _cache_packed_shape_updates(self, packed, signature) -> None:
        """Map packed Newton rows to the backend's stable instance/material IDs."""
        ids, material_ids, indices, defaults, eligible, ground = [], [], [], [], [], []
        properties = wp.empty(len(packed["xforms"]), dtype=wp.vec4, device=self.device)
        offset = 0
        for shapes in self._shape_instances.values():
            count = len(shapes.model_shapes)
            if not count:
                continue
            name = self._qualify_name(shapes.name)
            batch = self._batches[name]
            ids.extend(batch.instance_ids[:count])
            material_ids.extend(batch.device_material_ids[:count])
            is_ground = shapes.mesh in self._optix_ground_meshes
            metadata = self._optix_palette_metadata.get(shapes.name)
            if metadata is None:
                metadata = (
                    np.zeros(count, dtype=np.int32),
                    np.zeros((count, 3), dtype=np.float32),
                    np.zeros(count, bool),
                )
            indices.append(metadata[0])
            defaults.append(metadata[1])
            eligible.append(metadata[2])
            ground.extend([int(is_ground)] * count)
            source = self._device_material_batches[name][2]
            wp.copy(properties, source, dest_offset=offset, count=count)
            offset += count
        self._packed_shape_updates[self._active_layer_id] = (
            signature,
            wp.array(ids, dtype=wp.int32, device=self.device),
            wp.array(material_ids, dtype=wp.int32, device=self.device),
            wp.array(np.concatenate(indices), dtype=wp.int32, device=self.device),
            wp.array(np.concatenate(defaults), dtype=wp.vec3, device=self.device),
            wp.array(np.concatenate(eligible).astype(np.int32), dtype=wp.int32, device=self.device),
            wp.array(ground, dtype=wp.int32, device=self.device),
            wp.empty(len(ids), dtype=wp.vec3, device=self.device),
            properties,
        )

    @override
    def log_state(self, state) -> None:
        """Update shapes efficiently while leaving debug geometry live."""
        self._last_state = state
        if self.model is None or self.is_rendering_paused():
            # A paused image skips the upload; resuming uploads the stored state.
            return
        if not self._log_shapes_packed(state):
            self._log_shapes(state)
        self._log_gaussian_shapes(state)
        self._log_non_shape_state(state)
        self._log_picking_line()
        self.model_changed = False

    def should_step(self) -> bool:
        """Return whether the simulation should advance by one step."""
        if not self.is_paused():
            self._step_requested = False
            return True
        if self._step_requested:
            self._step_requested = False
            return True
        return False

    def set_reset_callback(self, callback: Callable[[], None] | None) -> None:
        """Register the callback invoked by the overlay's Reset button.

        Args:
            callback: Callback to invoke, or ``None`` to remove it.
        """
        if callback is None:
            self._reset_callback = None
            return

        def reset_and_discard_history() -> None:
            try:
                callback()
            finally:
                self.reset_temporal_history()

        self._reset_callback = reset_and_discard_history

    @override
    def register_ui_callback(
        self,
        callback: Callable[[Any], None],
        position: Literal["side", "stats", "free", "panel", "rendering"] = "side",
    ) -> None:
        """Register an ImGui callback using the same positions as ViewerGL.

        Args:
            callback: Function called during UI rendering.
            position: Logical UI location used for callback lifetime and
                compatibility with :class:`ViewerGL`.
        """
        valid_positions = {"side", "stats", "free", "panel", "rendering"}
        if not callable(callback):
            raise TypeError("callback must be callable")
        if position not in valid_positions:
            raise ValueError(f"Invalid position {position!r}. Must be one of: {sorted(valid_positions)}")
        if self.gui is not None:
            self.gui.register_ui_callback(callback, position=position)

    def _ui_populate_rendering_panel(self, imgui) -> None:
        """Render OptiX-specific controls inside the shared rendering panel."""
        modes = ["auto", "dlss", "optix", "none"]
        imgui.text(f"Denoiser: {self.active_denoiser}")
        changed, mode = imgui.combo("Denoiser", modes.index(self.denoiser), modes)
        try:
            if changed:
                self.set_denoiser(modes[mode])
            if self.active_denoiser == "dlss":
                imgui.text_disabled("Powered by NVIDIA DLSS Ray Reconstruction")
                quality_modes = list(_DLSS_QUALITY_NAMES)
                changed, quality = imgui.combo("DLSS Quality", quality_modes.index(self.dlss_quality), quality_modes)
                if changed:
                    self.dlss_quality = quality_modes[quality]
        except (RuntimeError, ValueError) as error:
            logger.warning("Could not change the OptiX denoiser: %s", error)
        changed, max_bounces = imgui.slider_int("Max Bounces", self.max_bounces, 1, self._api.max_compiled_bounces)
        if changed:
            self.set_ray_budget(max_bounces=max_bounces)
        changed, direct_light_samples = imgui.slider_int("Direct Light Samples", self.direct_light_samples, 1, 4)
        if changed:
            self.set_ray_budget(direct_light_samples=direct_light_samples)
        changed, roulette_start = imgui.slider_int(
            "Russian Roulette Start",
            self.russian_roulette_start_bounce,
            1,
            self._api.max_compiled_bounces + 1,
        )
        if changed:
            self.set_ray_budget(russian_roulette_start_bounce=roulette_start)
        if self.active_denoiser != "dlss":
            changed, samples_per_frame = imgui.slider_int("Samples Per Frame", self.samples_per_frame, 1, 8)
            if changed:
                self.set_ray_budget(samples_per_frame=samples_per_frame)
        changed, auto_exposure = imgui.checkbox("Auto Exposure", self.auto_exposure_enabled)
        if changed:
            self.configure_auto_exposure(auto_exposure)
        changed, exposure = imgui.slider_float("Exposure Compensation", self.exposure, 0.05, 4.0)
        if changed:
            self.exposure = exposure
        changed, grayscale_sky = imgui.slider_float("Grayscale Sky", self.grayscale_sky, 0.0, 1.0)
        if changed:
            self.grayscale_sky = grayscale_sky
        changed, sky_intensity = imgui.slider_float("Sky Intensity", self.sky_intensity, 0.0, 5.0)
        if changed:
            self.sky_intensity = sky_intensity
        changed, analytic_light_intensity = imgui.slider_float(
            "Light Source Intensity", self.analytic_light_intensity, 0.0, 5.0
        )
        if changed:
            self.analytic_light_intensity = analytic_light_intensity
        changed, headlight_intensity = imgui.slider_float("Headlight", self.headlight_intensity, 0.0, 100.0)
        if changed:
            self.headlight_intensity = headlight_intensity
        changed, emissive_material_intensity = imgui.slider_float(
            "Emissive Material Intensity", self.emissive_material_intensity, 0.0, 5.0
        )
        if changed:
            self.emissive_material_intensity = emissive_material_intensity
        changed, time_of_day = imgui.slider_float("Time of Day", self.time_of_day, 0.0, 24.0)
        if changed:
            self.time_of_day = time_of_day
        changed, sky_azimuth = imgui.slider_float("Sky Azimuth Offset", self.sky_azimuth, -180.0, 180.0)
        if changed:
            self.sky_azimuth = sky_azimuth
        mode_names = [
            "Final",
            "Radiance",
            "Depth",
            "Motion",
            "Normal",
            "Roughness",
            "Diffuse",
            "Specular",
            "Specular Hit Distance",
        ]
        changed, mode = imgui.combo("Debug Buffer", self._debug_buffer_mode, mode_names)
        if changed:
            self.set_debug_buffer_mode(mode)
        changed, picking = imgui.checkbox("Enable Picking", self.picking_enabled)
        if changed:
            self.picking_enabled = picking
            if not picking and self._picking is not None:
                self._picking.release()

    def show_loading_splash(self, text: str | None = None) -> None:
        """Display the shared Newton loading splash.

        Args:
            text: Optional label shown under the loading animation.
        """
        if self.gui is not None:
            self.gui.show_loading_splash(text)

    def hide_loading_splash(self) -> None:
        """Remove the shared Newton loading splash."""
        if self.gui is not None:
            self.gui.hide_loading_splash()

    def _draw_newton_gui(self) -> None:
        if self.gui is not None:
            self.gui.prepare_frame()
            self.gui.render_prepared_frame()

    def _draw_newton_overlay(self) -> None:
        self._draw_gl_debug_overlay()
        self._draw_newton_gui()

    def _destroy_overlay_depth_resources(self) -> None:
        """Release the CUDA-GL depth bridge while its GL context is current."""
        self._overlay_depth_cuda = None
        if self._presenter is None:
            self._overlay_depth_texture = None
            self._overlay_depth_pbo = None
            self._overlay_depth_size = (0, 0)
            return

        gl = self._presenter.gl
        self._presenter.window.switch_to()
        if self._overlay_depth_texture is not None:
            gl.glDeleteTextures(1, self._overlay_depth_texture)
        if self._overlay_depth_pbo is not None:
            gl.glDeleteBuffers(1, self._overlay_depth_pbo)
        self._overlay_depth_texture = None
        self._overlay_depth_pbo = None
        self._overlay_depth_size = (0, 0)

    def _ensure_overlay_depth_resources(self, width: int, height: int) -> None:
        if self._overlay_depth_size == (width, height):
            return
        self._destroy_overlay_depth_resources()

        gl = self._presenter.gl
        texture = gl.GLuint()
        gl.glGenTextures(1, texture)
        gl.glBindTexture(gl.GL_TEXTURE_2D, texture)
        gl.glTexImage2D(
            gl.GL_TEXTURE_2D,
            0,
            gl.GL_R32F,
            width,
            height,
            0,
            gl.GL_RED,
            gl.GL_FLOAT,
            None,
        )
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MIN_FILTER, gl.GL_NEAREST)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MAG_FILTER, gl.GL_NEAREST)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_WRAP_S, gl.GL_CLAMP_TO_EDGE)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_WRAP_T, gl.GL_CLAMP_TO_EDGE)
        gl.glBindTexture(gl.GL_TEXTURE_2D, 0)

        pbo = gl.GLuint()
        gl.glGenBuffers(1, pbo)
        gl.glBindBuffer(gl.GL_PIXEL_UNPACK_BUFFER, pbo)
        gl.glBufferData(gl.GL_PIXEL_UNPACK_BUFFER, width * height * 4, None, gl.GL_STREAM_DRAW)
        gl.glBindBuffer(gl.GL_PIXEL_UNPACK_BUFFER, 0)

        self._overlay_depth_texture = texture
        self._overlay_depth_pbo = pbo
        self._overlay_depth_cuda = wp.RegisteredGLBuffer(int(pbo.value), device=self.device)
        self._overlay_depth_size = (width, height)

    def _upload_overlay_depth(self) -> bool:
        depth = self._api.linear_depth_output
        if depth is None:
            return False
        width, height = self._api.render_resolution
        self._ensure_overlay_depth_resources(width, height)

        mapped = self._overlay_depth_cuda.map(dtype=wp.float32, shape=(height, width))
        wp.copy(mapped, depth)
        self._overlay_depth_cuda.unmap()

        gl = self._presenter.gl
        gl.glBindBuffer(gl.GL_PIXEL_UNPACK_BUFFER, self._overlay_depth_pbo)
        gl.glBindTexture(gl.GL_TEXTURE_2D, self._overlay_depth_texture)
        gl.glTexSubImage2D(
            gl.GL_TEXTURE_2D,
            0,
            0,
            0,
            width,
            height,
            gl.GL_RED,
            gl.GL_FLOAT,
            ctypes.c_void_p(0),
        )
        gl.glBindBuffer(gl.GL_PIXEL_UNPACK_BUFFER, 0)
        return True

    def _draw_gl_debug_overlay(self) -> None:
        line_batches = [batch for batch in self.lines.values() if not batch.hidden and batch.num_lines > 0]
        arrow_batches = [batch for batch in self.arrows.values() if not batch.hidden and batch.num_lines > 0]
        if not line_batches and not arrow_batches:
            return
        if not self._upload_overlay_depth():
            return

        gl = self._presenter.gl
        framebuffer_width, framebuffer_height = self._presenter.window.get_framebuffer_size()
        inv_aspect = float(framebuffer_height) / float(max(framebuffer_width, 1))
        identity = np.eye(4, dtype=np.float32)
        view = self.camera.get_view_matrix()
        projection = self.camera.get_projection_matrix()
        texture_unit = 3

        gl.glViewport(0, 0, framebuffer_width, framebuffer_height)
        gl.glDisable(gl.GL_DEPTH_TEST)
        gl.glDisable(gl.GL_CULL_FACE)
        gl.glEnable(gl.GL_BLEND)
        gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA)
        gl.glActiveTexture(gl.GL_TEXTURE0 + texture_unit)
        gl.glBindTexture(gl.GL_TEXTURE_2D, self._overlay_depth_texture)

        if line_batches:
            clip_width = max(0.0, self.renderer.line_width) * 2.0 / max(framebuffer_height, 1)
            with self._overlay_line_shader:
                self._overlay_line_shader.update_frame(
                    view,
                    projection,
                    inv_aspect,
                    line_width=clip_width,
                    alpha=1.0,
                    scene_depth_texture_unit=texture_unit,
                    viewport_size=(framebuffer_width, framebuffer_height),
                )
                self._overlay_line_shader.set_world(identity)
                for batch in line_batches:
                    batch.render()

        if arrow_batches:
            scale = max(0.0, self.renderer.arrow_scale)
            with self._overlay_arrow_shader:
                self._overlay_arrow_shader.update_frame(
                    view,
                    projection,
                    inv_aspect,
                    line_width=4.0 * scale / max(framebuffer_height, 1),
                    arrow_size=16.0 * scale / max(framebuffer_height, 1),
                    alpha=1.0,
                    scene_depth_texture_unit=texture_unit,
                    viewport_size=(framebuffer_width, framebuffer_height),
                )
                self._overlay_arrow_shader.set_world(identity)
                for batch in arrow_batches:
                    batch.render()

        gl.glBindTexture(gl.GL_TEXTURE_2D, 0)
        gl.glActiveTexture(gl.GL_TEXTURE0)
        gl.glDisable(gl.GL_BLEND)

    @override
    def clear_model(self) -> None:
        """Clear the active Newton model and its OptiX scene resources."""
        if getattr(self, "_initialized", False):
            _OptixViewerBackend.clear(self)
        self._clear_newton_scene()

    def _clear_newton_scene(self) -> None:
        self._headlight_index = None
        self._has_rendered_frame = False
        self._rendered_output = None
        self._standalone_mesh_instances.clear()
        self._double_sided_meshes.clear()
        owns = self._is_layer_owned_path
        for batches in (getattr(self, "lines", {}), getattr(self, "arrows", {})):
            for name in list(batches):
                if owns(name):
                    batches.pop(name).destroy()
        if hasattr(self, "_optix_ground_meshes"):
            self._optix_ground_meshes.clear()
        if hasattr(self, "_optix_ground_subdivisions"):
            self._optix_ground_subdivisions.clear()
            self._optix_default_material_meshes.clear()
            self._packed_shape_updates.clear()
            self._optix_model_shape_batches.clear()
            self._optix_palette_metadata.clear()
            self._optix_palette_device_metadata.clear()
            self._optix_palette_color_arrays.clear()
            self._optix_palette_array = None
            self._ground_color_arrays.clear()
            for name in list(self._manual_ground_material_arrays):
                if owns(name):
                    del self._manual_ground_material_arrays[name]
            self._material_arrays.clear()
        if self.gui is not None:
            self.gui.clear_example_callbacks()
        if hasattr(self, "_picking"):
            self._picking = None
        if hasattr(self, "_last_state"):
            self._last_state = None
        ViewerBase.clear_model(self)

    def clear(self) -> None:
        """Remove the model and all logged geometry; same as :meth:`clear_model`."""
        self.clear_model()

    def set_time_of_day(self, preset: str) -> None:
        """Reject the renderer's sky presets; set :attr:`time_of_day` instead."""
        raise NotImplementedError("Set ViewerOptix.time_of_day [h] instead of a sky preset.")

    @override
    def apply_forces(self, state) -> None:
        """Apply the picking force to a simulation state.

        Args:
            state: The current simulation state.
        """
        self._last_state = state
        if self.picking_enabled and self._picking is not None:
            self._picking.apply_force(state)

    @override
    def activate(self, layer_id: str) -> Layer:
        """Reject additional layers because the OptiX backend owns one scene."""
        raise NotImplementedError("ViewerOptix supports a single scene layer.")

    @override
    def set_model(self, model) -> None:
        """Set the active model and synchronize shared UI state."""
        if self.model is None and getattr(self, "_initialized", False):
            # ViewerBase clears a previous Newton model. Also replace standalone geometry.
            self.clear_model()
        super().set_model(model)
        if model is not None:
            self.camera.up_axis = model.up_axis
        if self.gui is not None:
            self.gui.update_shape_counts(model)
        self._camera_dirty = True

    @override
    def set_visible_worlds(self, worlds: Sequence[int] | None, *, reflow: bool = True) -> None:
        """Filter visible worlds and keep picking consistent with their layout."""
        ViewerBase.set_visible_worlds(self, worlds, reflow=reflow)
        if self.picking is not None:
            self.picking.visible_worlds_mask = self._visible_worlds_mask
            self.picking.world_offsets = self.world_offsets

    @override
    def _select_shape_instances(self) -> None:
        """Refresh OptiX appearance data when visible worlds or variants change."""
        ViewerBase._select_shape_instances(self)
        sources = self.model._shape_current_sources() if self.model._has_variant_rows else self.model.shape_source
        batches = {shapes.name: shapes for shapes in self._shape_instances.values()}
        for name in self._optix_model_shape_batches.keys() - batches.keys():
            if name in self._batches:
                self.log_instances(name, self._batches[name].mesh_name, None, None, None, None, hidden=True)
        self._optix_model_shape_batches = batches
        self._optix_ground_meshes = {
            shapes.mesh for shapes in self._shape_instances.values() if int(shapes.geo_type) == int(GeoType.PLANE)
        }
        self._optix_ground_subdivisions = {
            mesh: self._checker_subdivisions_for_mesh(mesh) for mesh in self._optix_ground_meshes
        }
        self._optix_default_material_meshes = {
            shapes.mesh
            for shapes in self._shape_instances.values()
            if int(shapes.geo_type) != int(GeoType.PLANE) and not self._has_authored_mesh_material(sources, shapes)
        }
        self._packed_shape_updates.pop(self._active_layer_id, None)
        self._optix_palette_metadata.clear()
        self._optix_palette_device_metadata.clear()
        for shapes in self._shape_instances.values():
            metadata = self._create_palette_metadata(sources, shapes)
            self._optix_palette_metadata[shapes.name] = metadata
            self._optix_palette_device_metadata[shapes.name] = (
                wp.array(metadata[0], dtype=wp.int32, device=self.device),
                wp.array(metadata[1], dtype=wp.vec3, device=self.device),
                wp.array(metadata[2].astype(np.int32), dtype=wp.int32, device=self.device),
            )
        self._optix_palette_color_arrays.clear()

    def _checker_subdivisions_for_mesh(self, mesh: str) -> tuple[float, float]:
        """Return subdivisions that produce world-meter checkers on a plane mesh."""
        if self._ground_checker_size is None:
            return 0.0, 0.0
        mesh_id = self._mesh_ids.get(mesh)
        if mesh_id is None:
            return 0.0, 0.0
        vertices = np.asarray(self._api.scene._meshes[mesh_id].vertices, dtype=np.float32)
        if len(vertices) == 0:
            return 0.0, 0.0
        extents = np.ptp(vertices, axis=0)
        return float(extents[0] / self._ground_checker_size), float(extents[1] / self._ground_checker_size)

    @override
    def log_shapes(
        self,
        name: str,
        geo_type: int,
        geo_scale: float | tuple[float, ...] | list[float] | np.ndarray,
        xforms: wp.array[wp.transform],
        colors: wp.array[wp.vec3] | None = None,
        materials: wp.array[wp.vec4] | None = None,
        geo_thickness: float = 0.0,
        geo_is_solid: bool = True,
        geo_src: Any = None,
        hidden: bool = False,
        opacities: wp.array[wp.float32] | None = None,
    ) -> None:
        """Log shapes, adding metric checker materials to plane geometry."""
        if int(geo_type) == int(GeoType.PLANE) and self._ground_checker_size is not None:
            geo_scale = _normalize_geo_scale(geo_scale, geo_type)
            width, length = _plane_dimensions(geo_scale)
            u_subdiv = width / self._ground_checker_size
            v_subdiv = length / self._ground_checker_size
            count = len(xforms)
            qualified_name = self._qualify(name)
            output = self._manual_ground_material_arrays.get(qualified_name)
            if output is None or len(output) != count:
                output = wp.empty(count, dtype=wp.vec4, device=self.device)
                self._manual_ground_material_arrays[qualified_name] = output
            if materials is None:
                output.fill_(wp.vec4(self._ground_roughness, 0.0, u_subdiv, v_subdiv))
            else:
                if len(materials) not in (1, count):
                    raise ValueError(f"Expected 1 or {count} materials, got {len(materials)}")
                wp.launch(
                    _apply_optix_plane_checker_material,
                    dim=count,
                    inputs=[materials, u_subdiv, v_subdiv],
                    outputs=[output],
                    device=self.device,
                )
            materials = output

        return super().log_shapes(
            name,
            geo_type,
            geo_scale,
            xforms,
            colors,
            materials,
            geo_thickness,
            geo_is_solid,
            geo_src,
            hidden,
            opacities=opacities,
        )

    @staticmethod
    def _create_palette_metadata(sources, shapes) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        indices = np.fromiter(shapes.model_shapes, dtype=np.intp)
        defaults = np.asarray([ViewerBase._shape_color_map(int(index)) for index in indices], dtype=np.float32)
        eligible = np.asarray(
            [getattr(sources[index], "color", None) is None for index in indices],
            dtype=np.bool_,
        )
        return indices, defaults, eligible

    @staticmethod
    def _validate_color_palette(palette: Sequence[Sequence[float]]) -> tuple[tuple[float, float, float], ...]:
        colors = tuple(tuple(float(channel) for channel in color) for color in palette)
        if not colors:
            raise ValueError("default_color_palette must contain at least one color")
        if any(len(color) != 3 or not all(0.0 <= channel <= 1.0 for channel in color) for color in colors):
            raise ValueError("default_color_palette colors must contain three values in the range [0, 1]")
        return colors

    def set_default_color_palette(self, palette: Sequence[Sequence[float]]) -> None:
        """Set the OptiX palette for automatically colored shapes.

        The palette may be changed before or after :meth:`set_model`. Colors
        authored by mesh assets and explicit shape colors are not changed,
        except an explicit color equal to the automatic color Newton assigns
        to that shape, which is indistinguishable from it.

        Args:
            palette: Non-empty sequence of display-sRGB colors in [0, 1].
        """
        self._default_color_palette = self._validate_color_palette(palette)
        self._optix_palette_color_arrays.clear()
        self._optix_palette_array = None
        for shapes in self._shape_instances.values():
            shapes.colors_changed = True

    @staticmethod
    def _validate_time_of_day(value: float) -> float:
        value = float(value)
        if not 0.0 <= value <= 24.0:
            raise ValueError("time_of_day must be in the range [0, 24]")
        return value

    @staticmethod
    def _validate_sky_azimuth(value: float) -> float:
        value = float(value)
        if not math.isfinite(value) or not -180.0 <= value <= 180.0:
            raise ValueError("sky_azimuth must be in the range [-180, 180]")
        return value

    @staticmethod
    def _validate_sky_intensity(value: float) -> float:
        value = float(value)
        if not math.isfinite(value) or value < 0.0:
            raise ValueError("sky_intensity must be finite and non-negative")
        return value

    @staticmethod
    def _validate_grayscale_sky(value: float | bool) -> float:
        value = float(value)
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError("grayscale_sky must be in the range [0, 1]")
        return value

    @property
    def grayscale_sky(self) -> float:
        """Amount blended toward a physical sky without chroma."""
        return self._grayscale_sky

    @grayscale_sky.setter
    def grayscale_sky(self, value: float | bool) -> None:
        value = self._validate_grayscale_sky(value)
        if value == self._grayscale_sky:
            return
        self._grayscale_sky = value
        self._apply_time_of_day(reset_history=True)

    @property
    def sky_intensity(self) -> float:
        """Procedural-sky illumination multiplier."""
        return self._sky_intensity

    @sky_intensity.setter
    def sky_intensity(self, value: float) -> None:
        value = self._validate_sky_intensity(value)
        if value == self._sky_intensity:
            return
        self._sky_intensity = value
        self._apply_time_of_day(reset_history=True)

    @property
    def sky_azimuth(self) -> float:
        """Horizontal sun-angle offset [degrees], in the range [-180, 180]."""
        return self._sky_azimuth

    @sky_azimuth.setter
    def sky_azimuth(self, value: float) -> None:
        value = self._validate_sky_azimuth(value)
        if value == self._sky_azimuth:
            return
        self._sky_azimuth = value
        self._apply_time_of_day(reset_history=True)

    @property
    def time_of_day(self) -> float:
        """Procedural-sky time in hours, in the range [0, 24]."""
        return self._time_of_day

    @time_of_day.setter
    def time_of_day(self, value: float) -> None:
        value = self._validate_time_of_day(value)
        if value == self._time_of_day:
            return
        self._time_of_day = value
        self._apply_time_of_day(reset_history=True)

    @staticmethod
    def _smoothstep(edge0: float, edge1: float, value: float) -> float:
        value = min(max((value - edge0) / (edge1 - edge0), 0.0), 1.0)
        return value * value * (3.0 - 2.0 * value)

    def _apply_time_of_day(self, reset_history: bool) -> None:
        phase = math.pi * (self._time_of_day - 6.0) / 12.0
        sun_height = math.sin(phase)
        elevation = math.radians(60.0 * sun_height)
        azimuth = math.radians(15.0 * (self._time_of_day - 12.0) + self._sky_azimuth)
        cos_elevation = math.cos(elevation)
        sun_direction = (
            cos_elevation * math.sin(azimuth),
            math.sin(elevation),
            cos_elevation * math.cos(azimuth),
        )

        daylight = self._smoothstep(-0.12, 0.08, sun_height)
        horizon = daylight * (1.0 - self._smoothstep(0.0, 0.55, sun_height))
        moonlight = 1.0 - self._smoothstep(-0.25, -0.05, sun_height)
        # The backend stores these values in linear RGB; this wrapper accepts
        # display-sRGB and converts them before forwarding.
        day_ground = (0.665185, 0.665185, 0.665185)
        night_ground = (0.151704, 0.172593, 0.220916)
        ground_color = tuple(
            night + daylight * (day - night) for night, day in zip(night_ground, day_ground, strict=True)
        )
        self.set_sky_parameters(
            sun_direction=sun_direction,
            multiplier=self._sky_intensity * (0.01 + 0.99 * daylight),
            haze=4.0 * horizon,
            red_blue_shift=0.55 * horizon,
            saturation=0.5 + 0.5 * daylight + 0.2 * horizon,
            ground_color=ground_color,
            horizon_blur=1.0 + horizon,
            night_color=tuple(moonlight * channel for channel in (0.002, 0.003, 0.006)),
            sun_disk_intensity=daylight * (1.0 - 0.25 * horizon) + moonlight,
            sun_disk_scale=1.0 + horizon,
            sun_glow_intensity=daylight * (1.0 + 2.0 * horizon) + 0.15 * moonlight,
            y_is_up=1,
            grayscale=self._grayscale_sky,
        )
        if reset_history:
            self.reset_temporal_history()

    def _palette_colors(self, name: str, colors: wp.array[wp.vec3]) -> wp.array[wp.vec3]:
        shapes = self._optix_model_shape_batches.get(name)
        if shapes is None or self.model is None:
            return colors

        device_metadata = self._optix_palette_device_metadata.get(name)
        if device_metadata is None:
            metadata = self._create_palette_metadata(self.model._shape_current_sources(), shapes)
            self._optix_palette_metadata[name] = metadata
            device_metadata = (
                wp.array(metadata[0], dtype=wp.int32, device=self.device),
                wp.array(metadata[1], dtype=wp.vec3, device=self.device),
                wp.array(metadata[2].astype(np.int32), dtype=wp.int32, device=self.device),
            )
            self._optix_palette_device_metadata[name] = device_metadata
        indices, defaults, eligible = device_metadata

        if self._optix_palette_array is None:
            self._optix_palette_array = wp.array(self._default_color_palette, dtype=wp.vec3, device=self.device)

        palette_colors = self._optix_palette_color_arrays.get(name)
        if palette_colors is None or len(palette_colors) != len(colors):
            palette_colors = wp.empty(len(colors), dtype=wp.vec3, device=self.device)
            self._optix_palette_color_arrays[name] = palette_colors
        wp.launch(
            _apply_optix_color_palette,
            dim=len(colors),
            inputs=[colors, indices, defaults, eligible, self._optix_palette_array, palette_colors],
            device=self.device,
        )
        return palette_colors

    @staticmethod
    def _has_authored_mesh_material(sources, shapes) -> bool:
        """Return whether a mesh batch carries authored PBR or texture data."""
        if int(shapes.geo_type) not in (int(GeoType.MESH), int(GeoType.CONVEX_MESH)):
            return False
        for shape_index in shapes.model_shapes:
            source = sources[shape_index]
            if source is not None and any(
                getattr(source, name, None) is not None for name in ("roughness", "metallic", "texture")
            ):
                return True
        return False

    @override
    def load_scene_from_usd(self, usd_path: str, **kwargs) -> bool:
        """Load a USD scene and synchronize the camera with its effective up axis."""
        loaded = super().load_scene_from_usd(usd_path, **kwargs)
        if not loaded:
            return False
        if kwargs.get("clear_existing", True):
            self._clear_newton_scene()

        if kwargs.get("convert_up_axis", True):
            up_axis = 1
        else:
            from pxr import UsdGeom

            up_axis = "XYZ".index(str(UsdGeom.GetStageUpAxis(self.usd_scene.stage)).upper())
        self.set_up_axis(up_axis)
        self.camera.up_axis = up_axis
        self._camera_dirty = True
        return True

    @override
    def set_camera_look_at(
        self,
        position,
        target,
        *,
        fov: float | None = None,
        renderer_space: bool = False,
        force: bool = False,
    ) -> None:
        """Set the shared Newton camera from an eye and target."""
        if self._user_camera_control and not force:
            return
        if force:
            self._camera_override_this_frame = True
        position = np.asarray(position, dtype=np.float32).reshape(3)
        target = np.asarray(target, dtype=np.float32).reshape(3)
        if renderer_space:
            renderer_to_physics = self._global_transform[:3, :3].T
            position = renderer_to_physics @ position
            target = renderer_to_physics @ target
        direction = target - position
        norm = float(np.linalg.norm(direction))
        if norm <= 1.0e-8:
            raise ValueError("Camera position and target must differ")
        direction /= norm

        if self._up_axis == 0:
            pitch = math.degrees(math.asin(float(np.clip(direction[0], -1.0, 1.0))))
            yaw = math.degrees(math.atan2(float(direction[2]), float(direction[1])))
        elif self._up_axis == 2:
            pitch = math.degrees(math.asin(float(np.clip(direction[2], -1.0, 1.0))))
            yaw = math.degrees(math.atan2(float(direction[1]), float(direction[0])))
        else:
            pitch = math.degrees(math.asin(float(np.clip(direction[1], -1.0, 1.0))))
            yaw = math.degrees(math.atan2(float(direction[2]), float(direction[0])))

        self.camera.pos = self.camera._as_vec3(position)
        self.camera.pitch = float(np.clip(pitch, -89.0, 89.0))
        self.camera.yaw = (float(yaw) + 180.0) % 360.0 - 180.0
        if fov is not None:
            self.camera.fov = float(np.clip(fov, 5.0, 120.0))
        self.camera.sync_pivot_to_view()
        self._camera_dirty = True
        self._apply_camera()

    @override
    def set_camera(self, pos: wp.vec3, pitch: float | None = None, yaw: float | None = None) -> None:
        """Set camera pose using the same convention as :class:`ViewerGL`.

        Args:
            pos: Camera position [m].
            pitch: Camera pitch [deg]. If None, keep the current pitch.
            yaw: Camera yaw [deg]. If None, keep the current yaw.
        """
        self.camera.pos = self.camera._as_vec3(pos)
        if pitch is not None:
            self.camera.pitch = max(min(float(pitch), 89.0), -89.0)
        if yaw is not None:
            self.camera.yaw = (float(yaw) + 180.0) % 360.0 - 180.0
        self.camera.sync_pivot_to_view()
        self._camera_dirty = True
        self._apply_camera()

    def _apply_camera(self) -> None:
        self._camera_position = np.array(self.camera.pos, dtype=np.float32)
        self._camera_pitch = float(self.camera.pitch)
        self._camera_yaw = float(self.camera.yaw)
        self._camera_fov = float(self.camera.fov)
        if not self._initialized:
            return
        rotation = self._global_transform[:3, :3]
        position = rotation @ self._camera_position
        front = rotation @ np.asarray(self.camera.get_front(), dtype=np.float32)
        up = rotation @ np.asarray(self.camera.get_up(), dtype=np.float32)
        self._api.set_camera_look_at(position, position + front, up, self.camera.fov)
        self._camera_dirty = False

    def _sync_camera(self) -> None:
        # Warp OptiX calls this after its input handlers have changed the pose.
        if not hasattr(self, "camera"):
            return
        self.camera.pos = self.camera._as_vec3(self._camera_position)
        self.camera.pitch = float(self._camera_pitch)
        self.camera.yaw = float(self._camera_yaw)
        self.camera.fov = float(self._camera_fov)
        self.camera.sync_pivot_to_view()
        self._apply_camera()

    def _update_camera_from_input(self, dt: float) -> None:
        if self.gui is not None:
            self.gui.update_camera_from_keys(dt, self.is_key_down)
        if self._camera_dirty:
            self._apply_camera()
        if self.gui is None:
            super()._update_camera_from_input(dt)

    def _to_framebuffer_coords(self, x: float, y: float) -> tuple[float, float]:
        if self._presenter is None:
            return float(x), float(y)
        window = self._presenter.window
        fb_width, fb_height = window.get_framebuffer_size()
        window_width, window_height = window.get_size()
        if window_width <= 0 or window_height <= 0:
            return float(x), float(y)
        return float(x) * fb_width / window_width, float(y) * fb_height / window_height

    def _is_ctrl_down(self) -> bool:
        if self._presenter is None:
            return False
        key = self._presenter.pyglet.window.key
        return self.is_key_down(key.LCTRL) or self.is_key_down(key.RCTRL)

    def on_mouse_scroll(self, x, y, scroll_x, scroll_y) -> None:
        del x, y, scroll_x
        if self.gui is not None:
            if not self.gui.is_available:
                self.gui.handle_mouse_scroll(scroll_y, is_ctrl_down=self._is_ctrl_down())
        elif not self.is_rendering_paused():
            super().on_mouse_scroll(0, 0, 0, scroll_y)

    def on_mouse_press(self, x, y, button, modifiers) -> None:
        if self.gui is not None:
            if not self.gui.is_available:
                self.gui.handle_mouse_press(x, y, button, self._to_framebuffer_coords, modifiers)
        elif not self.is_rendering_paused():
            super().on_mouse_press(x, y, button, modifiers)

    def on_mouse_release(self, x, y, button, modifiers) -> None:
        if self.gui is not None:
            if not self.gui.is_available:
                self.gui.handle_mouse_release(x, y, button)
        else:
            super().on_mouse_release(x, y, button, modifiers)

    def on_mouse_drag(self, x, y, dx, dy, buttons, modifiers) -> None:
        if self.gui is not None:
            if not self.gui.is_available:
                self.gui.handle_mouse_drag(x, y, dx, dy, buttons, self._to_framebuffer_coords, modifiers)
        elif not self.is_rendering_paused():
            super().on_mouse_drag(x, y, dx, dy, buttons, modifiers)

    def on_key_press(self, symbol: int, modifiers: int) -> None:
        """Handle common ViewerGL keys, recording keys, and OptiX debug keys."""
        if self.gui is not None and self.gui.should_ignore_keyboard_input():
            return
        if self._presenter is not None:
            key = self._presenter.pyglet.window.key
            if symbol == key.R:
                path = self._recorder.start(self.width, self.height, show_fps=bool(modifiers & key.MOD_SHIFT))
                if path is not None:
                    logger.info("Recording to %s (press T to stop)", path)
                return
            if symbol == key.T:
                path = self._recorder.stop()
                if path is not None:
                    dropped = f" ({self._recorder.dropped} frames dropped)" if self._recorder.dropped else ""
                    logger.info("Recording saved to %s%s", path, dropped)
                return
        if self.gui is not None:
            key = self._presenter.pyglet.window.key
            if symbol in (key.SPACE, key.PERIOD, key.H, key.F, key.V, key.ESCAPE):
                self.gui.handle_key_press(symbol, close_fn=self.close, modifiers=modifiers)
                return
        elif self._presenter is not None:
            # These Newton shortcuts are also available without ImGui.
            if symbol == key.PERIOD:
                self._step_requested = True
                return
            if symbol == key.V:
                if not modifiers & ~(key.MOD_CAPSLOCK | key.MOD_NUMLOCK | key.MOD_SCROLLLOCK):
                    self.set_rendering_paused(not self.is_rendering_paused())
                return
        super().on_key_press(symbol, modifiers)

    def on_key_release(self, symbol: int, modifiers: int) -> None:
        super().on_key_release(symbol, modifiers)
        if self.gui is not None:
            self.gui.handle_key_release(symbol)

    def _on_resize(self, width: int, height: int) -> None:
        self._has_rendered_frame = False
        self._rendered_output = None
        super()._on_resize(width, height)
        if getattr(self, "_recorder", None) is not None and self._recorder.is_recording:
            # The recording size is fixed at start; finalize the clip instead of dropping frames.
            path = self._recorder.stop()
            logger.warning("Recording stopped because the window was resized.")
            if path is not None:
                logger.info("Recording saved to %s", path)
        if hasattr(self, "camera"):
            self.camera.update_screen_size(width, height)
            self._camera_dirty = True
        self._destroy_overlay_depth_resources()

    @override
    def log_mesh(
        self,
        name: str,
        points: wp.array[wp.vec3],
        indices: wp.array[wp.int32] | wp.array[wp.uint32],
        normals: wp.array[wp.vec3] | None = None,
        uvs: wp.array[wp.vec2] | None = None,
        texture: np.ndarray | str | None = None,
        hidden: bool = False,
        backface_culling: bool = True,
        color: tuple[float, float, float] | None = None,
        roughness: float | None = None,
        metallic: float | None = None,
        dynamic: bool = False,
        opacity: float | None = None,
    ) -> None:
        """Log a standalone triangle mesh or register a hidden instance prototype.

        Mesh updates may change topology. Visible standalone meshes support opacity
        values of zero (hidden) and one (opaque).
        """
        # Warp OptiX replaces the geometry on every update, including dynamic topology.
        del dynamic
        visible = not hidden and opacity != 0.0
        if visible and opacity not in (None, 1.0):
            raise ValueError("ViewerOptix mesh opacity must be 0 or 1.")
        name = self._qualify_name(name)
        super().log_mesh(
            name, points, indices, normals, uvs, texture, hidden, backface_culling, color, roughness, metallic
        )
        instance_id = self._standalone_mesh_instances.get(name)
        scene = self._api.scene
        double_sided = not backface_culling
        if double_sided != (name in self._double_sided_meshes):
            if double_sided:
                self._double_sided_meshes.add(name)
            else:
                self._double_sided_meshes.discard(name)
            for batch in self._batches.values():
                if batch.mesh_name == name:
                    for batch_instance in batch.instance_ids:
                        scene._instances[batch_instance].double_sided = double_sided
        if instance_id is None:
            if visible:
                if len(scene._instances) >= self._max_instances:
                    raise RuntimeError(f"Viewer instance capacity exceeded ({self._max_instances})")
                self._standalone_mesh_instances[name] = scene.add_instance(
                    self._mesh_ids[name], transform=self._global_transform, double_sided=double_sided
                )
        else:
            scene.set_instance_visible(instance_id, visible)
            scene.set_instance_transform(instance_id, self._global_transform)
            scene._instances[instance_id].double_sided = double_sided

    @override
    def log_instances(
        self,
        name,
        mesh,
        xforms,
        scales,
        colors,
        materials,
        hidden: bool = False,
        opacities: wp.array[wp.float32] | None = None,
    ):
        """Log instances with OptiX defaults for un-authored materials.

        The backend renders instances opaque; per-instance opacity is not
        currently supported. Accept the common viewer argument for opaque scenes.
        """
        if opacities is not None and np.any(opacities.numpy() != 1.0):
            raise ValueError("ViewerOptix only supports fully opaque instances.")
        is_ground = mesh in self._optix_ground_meshes
        count = 0 if xforms is None else len(xforms)
        if colors is not None and not is_ground:
            colors = self._palette_colors(name, colors)
        if is_ground and colors is not None:
            if count not in self._ground_color_arrays:
                ground_colors = wp.zeros(count, dtype=wp.vec3, device=self.device)
                if count > 0:
                    ground_colors.fill_(wp.vec3(*self._ground_color))
                self._ground_color_arrays[count] = ground_colors
            colors = self._ground_color_arrays[count]

        roughness = None
        u_subdiv = 0.0
        v_subdiv = 0.0
        if is_ground:
            roughness = self._ground_roughness
            u_subdiv, v_subdiv = self._optix_ground_subdivisions.get(mesh, (0.0, 0.0))
        elif mesh in self._optix_default_material_meshes:
            roughness = self._default_roughness
        if materials is not None and roughness is not None:
            key = (count, roughness, u_subdiv, v_subdiv)
            if key not in self._material_arrays:
                material_array = wp.zeros(count, dtype=wp.vec4, device=self.device)
                if count > 0:
                    material_array.fill_(wp.vec4(roughness, 0.0, u_subdiv, v_subdiv))
                self._material_arrays[key] = material_array
            materials = self._material_arrays[key]
        cached_materials = self._device_material_batches.get(name)
        if (
            materials is None
            and isinstance(colors, wp.array)
            and colors.device.is_cuda
            and (cached_materials is None or len(cached_materials[0]) != count)
        ):
            # Only a new or resized batch needs defaults; a color-only update keeps its materials.
            key = (count, self._default_roughness, 0.0, 0.0)
            if key not in self._material_arrays:
                material_array = wp.zeros(count, dtype=wp.vec4, device=self.device)
                if count > 0:
                    material_array.fill_(wp.vec4(self._default_roughness, 0.0, 0.0, 0.0))
                self._material_arrays[key] = material_array
            materials = self._material_arrays[key]
        batch_name = self._qualify_name(name)
        mesh_name = self._qualify_name(mesh)
        batch = self._batches.get(batch_name)
        mesh_changed = batch is not None and batch.mesh_name != mesh_name
        existing_count = len(batch.instance_ids) if batch is not None and not mesh_changed else 0
        super().log_instances(name, mesh, xforms, scales, colors, materials, hidden=hidden)
        double_sided = mesh_name in self._double_sided_meshes
        if double_sided or mesh_changed:
            for instance_id in self._batches[batch_name].instance_ids[existing_count:]:
                self._api.scene._instances[instance_id].double_sided = double_sided

    log_capsules = ViewerBase.log_capsules

    @override
    def log_lines(
        self,
        name: str,
        starts: wp.array[wp.vec3] | None,
        ends: wp.array[wp.vec3] | None,
        colors: wp.array[wp.vec3] | wp.array[wp.float32] | tuple[float, float, float] | list[float] | None,
        width: float = 0.01,
        hidden: bool = False,
    ) -> None:
        """Log debug lines through Newton's shared OpenGL overlay path."""
        del width
        if self._presenter is None:
            return
        from .gl.opengl import update_line_batch  # noqa: PLC0415

        update_line_batch(self.lines, self._qualify(name), starts, ends, colors, self.device, hidden=hidden)

    @override
    def log_arrows(
        self,
        name: str,
        starts: wp.array[wp.vec3] | None,
        ends: wp.array[wp.vec3] | None,
        colors: wp.array[wp.vec3] | wp.array[wp.float32] | tuple[float, float, float] | list[float] | None,
        width: float = 0.01,
        hidden: bool = False,
    ) -> None:
        """Log contact arrows through Newton's shared OpenGL overlay path."""
        del width
        if self._presenter is None:
            return
        from .gl.opengl import update_line_batch  # noqa: PLC0415

        update_line_batch(self.arrows, self._qualify(name), starts, ends, colors, self.device, hidden=hidden)

    @override
    def log_points(self, name, points, radii=None, colors=None, hidden: bool = False):
        """Accept point logs without adding geometry to the OptiX scene."""

    @override
    def log_array(self, name, array):
        """Accept numeric array logs. The OptiX overlay does not display heatmaps."""

    @override
    def log_scalar(self, name, value, *, clear: bool = False, smoothing: int = 1):
        """Accept scalar logs. The OptiX overlay does not display plots."""

    @override
    def _render_to_mapped_buffer(self, mapped_image: wp.array, frame_index: int, elapsed: float) -> None:
        # The presenter dispatches key events before invoking the render callback.
        if not self.is_rendering_paused():
            super()._render_to_mapped_buffer(mapped_image, frame_index, elapsed)
            self._rendered_output = weakref.ref(self._api.viewer.tonemapped_output)
            self._rendered_this_frame = True

    @override
    def end_frame(self) -> None:
        """Render and present a frame, including while simulation is paused."""
        if self._closed or (self.num_frames is not None and self.frame_index >= self.num_frames):
            return
        if self.is_rendering_paused():
            # Present the frozen image and UI without rebuilding or tracing the scene, so the
            # title-bar FPS reports the loop rate without the rendering cost.
            if self._presenter is not None:
                self._presenter.render_once(_keep_presented_image)
            self.frame_index += 1
            self._update_fps()
            return
        # Warp OptiX closes at its frame limit. Newton callers may still need
        # to read the final image, then close the viewer themselves.
        frame_limit = self.num_frames
        self.num_frames = None
        self._rendered_this_frame = False
        try:
            with wp.ScopedDevice(self.device):
                super().end_frame()
        finally:
            if self.num_frames is None:
                self.num_frames = frame_limit
        if self._closed or (self._presenter is not None and not self._rendered_this_frame):
            return
        renderer = self._api.viewer
        if self.device.is_cuda:
            image = renderer.tonemapped_output
            if self._presenter is None:
                self._rendered_output = weakref.ref(image)
            elif self._rendered_output is None or self._rendered_output() is not image:
                # Drawing the UI can change the denoiser and replace output storage.
                self._has_rendered_frame = False
                return
        self._has_rendered_frame = True
        if self._recorder.is_recording:
            self._recorder.capture(
                renderer.tonemapped_output, renderer._render_stream, float(self.time), viewer_fps=self.get_fps()
            )

    @override
    def set_rendering_paused(self, paused: bool) -> None:
        """See :meth:`newton.viewer.ViewerBase.set_rendering_paused`."""
        if bool(paused) == self.is_rendering_paused():
            return
        self._rendering_paused = bool(paused)
        if paused:
            if self._picking is not None:
                self._picking.release()
            if self.gui is not None:
                self.gui.on_rendering_paused()
        else:
            # Show the state logged while paused instead of the last uploaded one.
            last_state = getattr(self, "_last_state", None)
            if last_state is not None:
                self.log_state(last_state)

    @override
    def is_key_down(self, key: str | int) -> bool:
        """Return whether a keyboard key is currently held.

        Args:
            key: Character, special-key name, or pyglet key code.

        Returns:
            Whether the key is held.
        """
        if self._presenter is None:
            return False
        key_module = self._presenter.pyglet.window.key
        if isinstance(key, str):
            normalized = key.lower()
            if len(normalized) == 1 and normalized.isalpha():
                key = getattr(key_module, normalized.upper(), None)
            elif len(normalized) == 1 and normalized.isdigit():
                key = getattr(key_module, f"_{normalized}", None)
            else:
                key = {
                    "space": key_module.SPACE,
                    "escape": key_module.ESCAPE,
                    "esc": key_module.ESCAPE,
                    "enter": key_module.ENTER,
                    "return": key_module.ENTER,
                    "tab": key_module.TAB,
                    "shift": key_module.LSHIFT,
                    "ctrl": key_module.LCTRL,
                    "alt": key_module.LALT,
                    "up": key_module.UP,
                    "down": key_module.DOWN,
                    "left": key_module.LEFT,
                    "right": key_module.RIGHT,
                    "backspace": key_module.BACKSPACE,
                    "delete": key_module.DELETE,
                }.get(normalized)
        return key is not None and key in self._keys_down

    @override
    def close(self) -> None:
        """Release the shared UI and OptiX presentation resources."""
        if self._closed:
            return
        path = self._recorder.stop()
        if path is not None:
            logger.info("Recording saved to %s", path)
        ui = self.ui
        if ui is not None:
            ui.shutdown()
        if self._presenter is not None:
            self._presenter.set_draw_overlay(None)
            for batches in (self.lines, self.arrows):
                for batch in batches.values():
                    batch.destroy()
                batches.clear()
            self._destroy_overlay_depth_resources()
        self.gui = None
        with wp.ScopedDevice(self.device):
            super().close()

    @override
    def get_frame(
        self,
        *,
        output: wp.array3d[wp.uint8] | None = None,
        render_ui: bool = False,
    ) -> wp.array3d[wp.uint8]:
        """Return the latest rendered RGB frame as a Warp array.

        Args:
            output: Optional ``(height, width, 3)`` uint8 array on the viewer device.
            render_ui: Must be False. The returned image excludes the UI and debug overlays.

        Returns:
            RGB image with a top-left origin.
        """
        if render_ui:
            raise NotImplementedError("OptiX frame extraction does not include the UI.")
        if self._closed:
            raise RuntimeError("Cannot capture a frame from a closed OptiX viewer.")
        if not self._has_rendered_frame:
            raise RuntimeError("No OptiX frame has been rendered for the current scene and size.")
        expected_shape = (self.height, self.width, 3)
        if output is not None and (
            output.shape != expected_shape or output.dtype != wp.uint8 or output.device != self.device
        ):
            raise ValueError(f"output must be a uint8 array of shape {expected_shape} on {self.device}.")
        if self.device.is_cuda:
            self._ensure_initialized()
            renderer = self._api.viewer
            image = renderer.tonemapped_output
            if self._rendered_output is None or self._rendered_output() is not image:
                raise RuntimeError("No OptiX frame has been rendered into the current image buffer.")
            if image.shape != expected_shape[:2]:
                raise RuntimeError(f"OptiX returned image shape {image.shape}, expected {expected_shape[:2]}")
            if output is None:
                output = wp.empty(expected_shape, dtype=wp.uint8, device=self.device)
            stream = renderer._render_stream
            wp.launch(pack_rgb8_frame, dim=image.shape, inputs=[image, 0.0], outputs=[output], stream=stream)
            wp.synchronize_stream(stream)
            return output
        frame = np.ascontiguousarray(self._api.get_frame_uint8()[::-1, :, :3])
        if frame.shape != expected_shape:
            raise RuntimeError(f"OptiX returned frame shape {frame.shape}, expected {expected_shape}")
        if output is None:
            return wp.array(frame, dtype=wp.uint8, device=self.device)
        output.assign(frame)
        return output
