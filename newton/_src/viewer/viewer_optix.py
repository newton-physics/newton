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

    The backend's default spring is too weak to lift a body against gravity.
    """
    return Picking(model)


@wp.kernel
def _packed_optix_colors(
    model_colors: wp.array[wp.vec3],
    slot_to_shape: wp.array[wp.int32],
    ground: wp.array[wp.int32],
    ground_color: wp.vec3,
    raw_colors: wp.array[wp.vec3],
    output: wp.array[wp.vec3],
):
    slot = wp.tid()
    color = model_colors[slot_to_shape[slot]]
    raw_colors[slot] = color
    if ground[slot] != 0:
        color = ground_color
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

    # Look defaults tuned for Newton scenes. Plane geometry gets a neutral checker
    # ground; un-authored primitives get a moderately rough dielectric.
    _MAX_COMPILED_BOUNCES = 16
    _GROUND_COLOR = (0.7, 0.7, 0.7)  # display sRGB
    _GROUND_ROUGHNESS = 0.8
    _GROUND_CHECKER_SIZE = 1.0  # [m]
    _DEFAULT_ROUGHNESS = 0.42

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
        denoiser: Literal["auto", "dlss", "optix", "none"] = "auto",
        dlss_quality: Literal["performance", "balanced", "quality", "ultra_performance", "native"] = "performance",
        samples_per_frame: int = 1,
        max_bounces: int = 3,
        direct_light_samples: int = 1,
        enable_imgui: bool = True,
        max_instances: int = 16384,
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
            fps: Presentation frame-rate limit. Use ``0`` for uncapped rendering.
            num_frames: Maximum number of headless viewer-loop frames.
                Windowed viewers run until the window closes.
            denoiser: ``"auto"`` uses DLSS Ray Reconstruction when the GPU and
                driver support it and otherwise the OptiX denoiser at full
                render resolution. ``"dlss"``, ``"optix"``, and ``"none"``
                select one explicitly.
            dlss_quality: DLSS input-resolution/quality mode.
            samples_per_frame: Path-traced samples per frame when DLSS is not active.
                DLSS Ray Reconstruction always consumes one sample per frame.
            max_bounces: Maximum number of path bounces, in the range [1, 16].
                Lower values render faster but lose some indirect illumination.
            direct_light_samples: Direct-light samples evaluated at each surface hit.
            enable_imgui: Enable the interactive ImGui overlay.
            max_instances: Maximum number of OptiX scene instances.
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
        self._sky_preset = "noon"
        self._optix_ground_meshes: set[str] = set()
        self._optix_ground_subdivisions: dict[str, tuple[float, float]] = {}
        self._ground_color_arrays: dict[int, wp.array[wp.vec3]] = {}
        self._manual_ground_material_arrays: dict[str, wp.array[wp.vec4]] = {}
        self._optix_default_material_meshes: set[str] = set()
        self._optix_model_shape_batches: dict[str, ViewerBase.ShapeInstances] = {}
        self._packed_shape_updates = {}
        self._warned_opacity = False
        if not 1 <= int(max_bounces) <= self._MAX_COMPILED_BOUNCES:
            raise ValueError(f"max_bounces must be in the range [1, {self._MAX_COMPILED_BOUNCES}]")
        if num_frames is not None:
            if not isinstance(num_frames, int) or isinstance(num_frames, bool):
                raise TypeError("num_frames must be an integer or None")
            if num_frames < 0:
                raise ValueError("num_frames must be non-negative")
        if denoiser not in ("auto", "dlss", "optix", "none"):
            raise ValueError(f"Unsupported denoiser {denoiser!r}")
        if dlss_quality not in _DLSS_QUALITY_NAMES:
            raise ValueError(f"Unsupported dlss_quality {dlss_quality!r}; expected one of {list(_DLSS_QUALITY_NAMES)}")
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
        # Shift+R includes the current viewer FPS in the recording.
        self._recorder = LiveMp4Recorder()
        render_device = wp.get_device("cuda" if device is None else device)
        if _api is None and not render_device.is_cuda:
            raise ValueError("ViewerOptix requires a CUDA device.")
        # DLSS is enabled after construction so an unsupported system falls back cleanly.
        prefer_dlss = False
        if denoiser == "auto" and _api is None:
            support = dlss_rr_requirements(render_device)
            prefer_dlss = support["supported"]
            if not prefer_dlss:
                logger.info("DLSS Ray Reconstruction unavailable, using the OptiX denoiser: %s", support["reason"])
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
                denoiser="none" if prefer_dlss else denoiser,
                dlss_quality=_DLSS_QUALITY_NAMES[dlss_quality],
                samples_per_frame=samples_per_frame,
                max_bounces=self._MAX_COMPILED_BOUNCES,
                direct_light_samples=direct_light_samples,
                enable_imgui=False,
                vsync=vsync,
                max_instances=max_instances,
                picking_factory=_make_picking,
                default_ior=1.46,
                default_specular=0.75,
                default_clearcoat=0.03,
                default_clearcoat_roughness=0.4,
                # ``_api`` injects a renderer stand-in for tests; it is not public API.
                api=_api,
            )
            try:
                self.num_frames = num_frames if headless else None
                self.set_ray_budget(max_bounces=int(max_bounces))
                self.tonemap_exposure = 0.68
                self.tonemap_contrast = 1.08
                self.tonemap_saturation = 1.1
                self._ensure_initialized()
                self.set_time_of_day(self._sky_preset)
                if prefer_dlss:
                    try:
                        self.set_denoiser("dlss")
                    except RuntimeError as error:
                        logger.info("DLSS Ray Reconstruction unavailable, using the OptiX denoiser: %s", error)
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
            self._DEFAULT_ROUGHNESS,
            self._GROUND_ROUGHNESS,
        )
        cached = self._packed_shape_updates.get(self._active_layer_id)
        changed = any(b.colors_changed or b.opacities_changed for b in self._shape_instances.values())
        if self._scene_dirty or self.model_changed or changed or cached is None or cached[0] != signature:
            ViewerBase._log_shapes(self, state)
            self._packed_shape_updates.pop(self._active_layer_id, None)
            if not self._scene_dirty:
                self._cache_packed_shape_updates(packed, signature)
            return True

        _, ids, material_ids, ground, colors, properties = cached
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
                ground,
                wp.vec3(*self._GROUND_COLOR),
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
        ids, material_ids, ground = [], [], []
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
            ground.extend([int(shapes.mesh in self._optix_ground_meshes)] * count)
            source = self._device_material_batches[name][2]
            wp.copy(properties, source, dest_offset=offset, count=count)
            offset += count
        self._packed_shape_updates[self._active_layer_id] = (
            signature,
            wp.array(ids, dtype=wp.int32, device=self.device),
            wp.array(material_ids, dtype=wp.int32, device=self.device),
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

    _SKY_PRESETS = ("dawn", "morning", "noon", "afternoon", "sunset", "dusk", "night")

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
                names = list(_DLSS_QUALITY_NAMES)
                modes = list(_DLSS_QUALITY_NAMES.values())
                current = modes.index(self._api.dlss_quality) if self._api.dlss_quality in modes else 0
                changed, quality = imgui.combo("DLSS Quality", current, names)
                if changed:
                    self.set_denoiser(self.denoiser, dlss_quality=modes[quality])
        except (RuntimeError, ValueError) as error:
            logger.warning("Could not change the OptiX denoiser: %s", error)
        changed, max_bounces = imgui.slider_int("Max Bounces", self.max_bounces, 1, self._api.max_compiled_bounces)
        if changed:
            self.set_ray_budget(max_bounces=max_bounces)
        changed, direct_light_samples = imgui.slider_int("Direct Light Samples", self.direct_light_samples, 1, 4)
        if changed:
            self.set_ray_budget(direct_light_samples=direct_light_samples)
        if self.active_denoiser != "dlss":
            changed, samples_per_frame = imgui.slider_int("Samples Per Frame", self.samples_per_frame, 1, 8)
            if changed:
                self.set_ray_budget(samples_per_frame=samples_per_frame)
        changed, auto_exposure = imgui.checkbox("Auto Exposure", self.auto_exposure_enabled)
        if changed:
            self.configure_auto_exposure(auto_exposure)
        changed, exposure = imgui.slider_float("Exposure", self.tonemap_exposure, 0.05, 4.0)
        if changed:
            self.tonemap_exposure = exposure
        changed, preset = imgui.combo("Sky", self._SKY_PRESETS.index(self._sky_preset), list(self._SKY_PRESETS))
        if changed:
            self._sky_preset = self._SKY_PRESETS[preset]
            self.set_time_of_day(self._sky_preset)
            self.reset_temporal_history()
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
        self._has_rendered_frame = False
        self._rendered_output = None
        self._standalone_mesh_instances.clear()
        self._double_sided_meshes.clear()
        owns = self._is_layer_owned_path
        for batches in (getattr(self, "lines", {}), getattr(self, "arrows", {})):
            for name in list(batches):
                if owns(name):
                    batches.pop(name).destroy()
        self._optix_ground_meshes.clear()
        self._optix_ground_subdivisions.clear()
        self._optix_default_material_meshes.clear()
        self._packed_shape_updates.clear()
        self._optix_model_shape_batches.clear()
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
        self._optix_ground_subdivisions = self._ground_checker_subdivisions()
        self._optix_default_material_meshes = {
            shapes.mesh
            for shapes in self._shape_instances.values()
            if int(shapes.geo_type) != int(GeoType.PLANE) and not self._has_authored_mesh_material(sources, shapes)
        }
        self._packed_shape_updates.pop(self._active_layer_id, None)

    def _ground_checker_subdivisions(self) -> dict[str, tuple[float, float]]:
        """Return checker subdivisions that give 1 m cells on each model plane mesh.

        Plane geometry bakes the shape scale, so every shape of a plane batch shares it.
        """
        planes = [shapes for shapes in self._shape_instances.values() if shapes.mesh in self._optix_ground_meshes]
        if not planes:
            return {}
        scales = self.model.shape_scale.numpy()
        subdivisions = {}
        for shapes in planes:
            if shapes.model_shapes:
                width, length = _plane_dimensions(tuple(float(v) for v in scales[shapes.model_shapes[0]][:2]))
                subdivisions[shapes.mesh] = (width / self._GROUND_CHECKER_SIZE, length / self._GROUND_CHECKER_SIZE)
        return subdivisions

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
        if int(geo_type) == int(GeoType.PLANE):
            geo_scale = _normalize_geo_scale(geo_scale, geo_type)
            width, length = _plane_dimensions(geo_scale)
            u_subdiv = width / self._GROUND_CHECKER_SIZE
            v_subdiv = length / self._GROUND_CHECKER_SIZE
            count = len(xforms)
            qualified_name = self._qualify(name)
            output = self._manual_ground_material_arrays.get(qualified_name)
            if output is None or len(output) != count:
                output = wp.empty(count, dtype=wp.vec4, device=self.device)
                self._manual_ground_material_arrays[qualified_name] = output
            if materials is None:
                output.fill_(wp.vec4(self._GROUND_ROUGHNESS, 0.0, u_subdiv, v_subdiv))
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
        """Handle the common Newton viewer keys, then the backend's camera keys."""
        if self.gui is not None and self.gui.should_ignore_keyboard_input():
            return
        key = self._presenter.pyglet.window.key if self._presenter is not None else None
        if key is not None:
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
            if symbol in (key.SPACE, key.PERIOD, key.H, key.F, key.ESCAPE):
                self.gui.handle_key_press(symbol, close_fn=self.close, modifiers=modifiers)
                return
        elif self._presenter is not None:
            # These Newton shortcuts are also available without ImGui.
            if symbol == key.PERIOD:
                self._step_requested = True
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

        Mesh updates may change topology. An opacity of zero hides the mesh;
        other opacities render opaque.
        """
        # Warp OptiX replaces the geometry on every update, including dynamic topology.
        del dynamic
        visible = not hidden and opacity != 0.0
        if visible and opacity not in (None, 1.0):
            self._warn_translucent()
        name = self._qualify_name(name)
        super().log_mesh(
            name, points, indices, normals, uvs, texture, hidden, backface_culling, color, roughness, metallic
        )
        instance_id = self._standalone_mesh_instances.get(name)
        scene = self._api.scene
        # warp-optix 0.4 ignores log_mesh(backface_culling=...); a later release applies it per mesh
        # through Scene.set_instance_double_sided(), which replaces these Instance writes.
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
                if scene.instance_count >= self._max_instances:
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

        The backend renders every instance opaque.
        """
        if opacities is not None and not self._warned_opacity and np.any(opacities.numpy() != 1.0):
            self._warn_translucent()
        is_ground = mesh in self._optix_ground_meshes
        count = 0 if xforms is None else len(xforms)
        if is_ground and colors is not None:
            if count not in self._ground_color_arrays:
                ground_colors = wp.zeros(count, dtype=wp.vec3, device=self.device)
                if count > 0:
                    ground_colors.fill_(wp.vec3(*self._GROUND_COLOR))
                self._ground_color_arrays[count] = ground_colors
            colors = self._ground_color_arrays[count]

        roughness = None
        u_subdiv = 0.0
        v_subdiv = 0.0
        if is_ground:
            roughness = self._GROUND_ROUGHNESS
            u_subdiv, v_subdiv = self._optix_ground_subdivisions.get(mesh, (0.0, 0.0))
        elif mesh in self._optix_default_material_meshes:
            roughness = self._DEFAULT_ROUGHNESS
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
            key = (count, self._DEFAULT_ROUGHNESS, 0.0, 0.0)
            if key not in self._material_arrays:
                material_array = wp.zeros(count, dtype=wp.vec4, device=self.device)
                if count > 0:
                    material_array.fill_(wp.vec4(self._DEFAULT_ROUGHNESS, 0.0, 0.0, 0.0))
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

    def _warn_translucent(self) -> None:
        if not self._warned_opacity:
            self._warned_opacity = True
            logger.warning("ViewerOptix renders translucent shapes opaque.")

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
            # Use the public Renderer.render_stream once the warp-optix pin includes it.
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
            # Use the public Renderer.render_stream once the warp-optix pin includes it.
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
