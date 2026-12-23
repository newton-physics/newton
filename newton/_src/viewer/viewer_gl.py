# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import ctypes
import enum
import functools
import inspect
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager, nullcontext
from typing import Any, Literal

import numpy as np
import warp as wp

import newton as nt

from ..core.types import Axis, override
from ..utils.render import copy_rgb_frame_uint8
from .camera import Camera
from .gl.frame_cache import FrameCache
from .gl.opengl import LinesGL, MeshGL, MeshInstancerGL, RendererGL
from .gui.viewer_gui import _KEEP_CURRENT, ViewerGui
from .image_logger import ImageLogger
from .picking import Picking
from .plot_logger import PlotLogger
from .utils import OPAQUE_OPACITY_THRESHOLD, gaussian_display_colors
from .viewer import _DEFAULT_LAYER_ID, Layer, ViewerBase
from .viewer_history import FrameHistory
from .wind import Wind

_TRANSPARENT_INSTANCER_SUFFIX = "/__transparent__"


@wp.kernel
def _capsule_render_scales(scales: wp.array[wp.vec3], out_scales: wp.array[wp.vec3]) -> None:
    tid = wp.tid()
    scale = scales[tid]
    # Keep the axial basis nonzero for the zero-length (sphere) case.
    out_scales[tid] = wp.vec3(scale[0], scale[1], scale[0] + scale[2])


@wp.kernel
def _capsule_build_body_scales(
    shape_scale: wp.array[wp.vec3],
    shape_indices: wp.array[wp.int32],
    out_scales: wp.array[wp.vec3],
) -> None:
    # model.shape_scale stores capsule params as (radius, half_height, _unused).
    # ViewerGL instances scale meshes with a full (x, y, z) vector, so we expand to
    # (radius, radius, half_height) for the capsule instance parameters.
    tid = wp.tid()
    s = shape_indices[tid]
    scale = shape_scale[s]
    r = scale[0]
    half_height = scale[1]
    out_scales[tid] = wp.vec3(r, r, half_height)


@wp.kernel
def _update_shape_colors(
    colors: wp.array[wp.vec3],
    slots: wp.array[int],
    packed: wp.array[wp.vec3],
    flags: wp.array[int],
) -> None:
    index = wp.tid()
    if colors:
        color = colors[slots[index]]
        if wp.length_sq(color - packed[index]) > 0.0:
            packed[index] = color
            wp.atomic_max(flags, 2, 1)


@wp.kernel
def _compute_shape_vbo_xforms(
    shape_transform: wp.array[wp.transformf],
    shape_body: wp.array[int],
    body_q: wp.array[wp.transformf],
    shape_scale: wp.array[wp.vec3],
    shape_type: wp.array[int],
    shape_world: wp.array[int],
    world_offsets: wp.array[wp.vec3],
    layer_xform: wp.transform,
    write_indices: wp.array[int],
    shape_opacity: wp.array[wp.float32],
    packed_shape_opacity: wp.array[wp.float32],
    opacity_update_flags: wp.array[wp.int32],
    opacity_check_enabled: int,
    out_world_xforms: wp.array[wp.transformf],
    out_vbo_xforms: wp.array[wp.mat44],
):
    """Process all model shapes, write mat44 to grouped output positions."""
    tid = wp.tid()
    out_idx = write_indices[tid]
    if out_idx < 0:
        return

    local_xform = shape_transform[tid]
    parent = shape_body[tid]

    if parent >= 0:
        xform = wp.transform_multiply(body_q[parent], local_xform)
    else:
        xform = local_xform

    if world_offsets:
        wi = shape_world[tid]
        if wi >= 0 and wi < world_offsets.shape[0]:
            p = wp.transform_get_translation(xform)
            xform = wp.transform(p + world_offsets[wi], wp.transform_get_rotation(xform))

    xform = wp.transform_multiply(layer_xform, xform)
    out_world_xforms[out_idx] = xform

    p = wp.transform_get_translation(xform)
    q = wp.transform_get_rotation(xform)
    R = wp.quat_to_matrix(q)

    # Only mesh/convex_mesh shapes use model scale; other primitives have
    # their dimensions baked into the geometry mesh, so scale is (1,1,1).
    # Capsules deform a shared watertight prototype in the vertex shader.
    geo = shape_type[tid]
    if geo == nt.GeoType.MESH or geo == nt.GeoType.CONVEX_MESH:
        s = shape_scale[tid]
    elif geo == nt.GeoType.CAPSULE:
        dimensions = shape_scale[tid]
        s = wp.vec3(dimensions[0], dimensions[0], dimensions[0] + dimensions[1])
    else:
        s = wp.vec3(1.0, 1.0, 1.0)

    if opacity_check_enabled != 0:
        opacity = wp.clamp(shape_opacity[tid], 0.0, 1.0)
        previous_opacity = wp.clamp(packed_shape_opacity[out_idx], 0.0, 1.0)
        opacity_delta = opacity - previous_opacity
        if opacity_delta < -1.0e-6 or opacity_delta > 1.0e-6:
            wp.atomic_max(opacity_update_flags, 0, 1)
            if (opacity < OPAQUE_OPACITY_THRESHOLD) != (previous_opacity < OPAQUE_OPACITY_THRESHOLD):
                wp.atomic_max(opacity_update_flags, 1, 1)

    out_vbo_xforms[out_idx] = wp.mat44(
        R[0, 0] * s[0],
        R[1, 0] * s[0],
        R[2, 0] * s[0],
        0.0,
        R[0, 1] * s[1],
        R[1, 1] * s[1],
        R[2, 1] * s[1],
        0.0,
        R[0, 2] * s[2],
        R[1, 2] * s[2],
        R[2, 2] * s[2],
        0.0,
        p[0],
        p[1],
        p[2],
        1.0,
    )


_RECORDED_ARRAYS = {"points": ("points", "radii", "colors"), "lines": ("starts", "ends", "colors")}


def _recorded(kind: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Pass the application's outermost logging calls of one kind through the viewer history.

    Calls made while another logging call runs, such as the lines drawn by
    log_contacts(), are viewer output rather than application data and are
    neither recorded nor replaced.
    """

    def decorate(method: Callable[..., Any]) -> Callable[..., Any]:
        signature = inspect.signature(method)

        @functools.wraps(method)
        def wrapper(self: ViewerGL, *args: Any, **kwargs: Any) -> Any:
            history = self._history
            if history is not None and history.frame_open and not self._history_depth:
                bound = signature.bind(self, *args, **kwargs)
                arguments = bound.arguments
                if kind == "state":
                    arguments["state"] = history.state(arguments["state"])
                elif kind == "contacts":
                    contacts, state, observables = history.contacts(
                        arguments["contacts"], arguments["state"], arguments.get("observables")
                    )
                    arguments.update(contacts=contacts, state=state)
                    if observables is not None or "observables" in arguments:
                        arguments["observables"] = observables
                elif kind == "observables":
                    arguments["observables"] = history.observables(arguments["observables"])
                else:
                    names = _RECORDED_ARRAYS[kind]
                    arguments.update(
                        history.arrays(kind, arguments["name"], {name: arguments.get(name) for name in names})
                    )
                args, kwargs = bound.args[1:], bound.kwargs
            self._history_depth += 1
            try:
                return method(self, *args, **kwargs)
            finally:
                self._history_depth -= 1

        return wrapper

    return decorate


class ViewerGL(ViewerBase):
    """
    OpenGL-based interactive viewer and inspection workspace for Newton simulations.

    By default, ``ViewerGL`` presents a docked Dear ImGui workspace around an
    OpenGL 3D viewport for real-time visualization, camera navigation, object
    picking, and interactive model/state/contact inspection (see
    :ref:`viewer-inspection`). Pass ``legacy_gui=True`` for the minimal
    sidebar and overlay layout.

    Key Features:
        - Real-time 3D rendering with **Visual**, **Collision**, **X-ray**, and
          **Wireframe** viewport modes and an interactive orientation gizmo.
        - Hierarchical **Scene** explorer with search filtering and per-object
          visibility and flag controls.
        - **Properties**, **Environment**, **Solver**, and custom **Controls**
          inspector tabs for inspecting ``Model``, ``State``, collision
          pipelines, contacts, and solver observables and editing live
          ``Control`` inputs.
        - Opt-in bounded frame history recording and timeline scrubbing.
        - Dockable scalar plots, logged images, and optional log/warning console
          (``capture_logs=True``).
        - Camera navigation with WASD/QE, orbit/pan/dolly mouse controls,
          selection framing/following, right-click object picking, and wind.
        - Extensible logging of meshes, lines, points, scalars, images, and
          arrays for custom visualization.
    """

    _supports_deformable_visual_meshes = True

    class CudaInterop(enum.IntFlag):
        """Render-geometry categories eligible for CUDA-OpenGL interoperability."""

        NONE = 0
        """Disable CUDA-OpenGL interoperability for render geometry."""

        DYNAMIC_MESH = enum.auto()
        """Meshes logged with ``dynamic=True``. Either mesh flag also enables model-owned skinned meshes."""

        STATIC_MESH = enum.auto()
        """Meshes logged with ``dynamic=False``. Either mesh flag also enables model-owned skinned meshes."""

        POINTS = enum.auto()
        """Point instance-transform buffers."""

        INSTANCES = enum.auto()
        """General and model-shape instance-transform buffers."""

        LINES = enum.auto()
        """Line and arrow vertex buffers."""

        ALL = DYNAMIC_MESH | STATIC_MESH | POINTS | INSTANCES | LINES
        """All supported render-geometry buffers."""

    def __init__(
        self,
        width: int = 1920,
        height: int = 1080,
        vsync: bool = False,
        headless: bool = False,
        paused: bool = False,
        plot_history_size: int = 250,
        num_frames: int | None = None,
        *,
        enable_cuda_interop: ViewerGL.CudaInterop = CudaInterop.DYNAMIC_MESH,
        legacy_gui: bool = False,
        capture_logs: bool = False,
    ):
        """
        Initialize the OpenGL viewer and UI.

        Args:
            width: Window width in pixels.
            height: Window height in pixels.
            vsync: Enable vertical sync.
            headless: Run in headless mode (no window).
            paused: Start the viewer in paused mode.
            plot_history_size: Maximum number of samples kept per
                :meth:`log_scalar` signal for the live time-series plots.
            num_frames: Number of viewer-loop frames in headless mode before
                :meth:`is_running` returns False. If None, headless rendering
                is unbounded; if 0, no frames are rendered. Includes
                rendering-paused frames. Ignored in windowed mode.
            enable_cuda_interop: Render-geometry categories that use CUDA-OpenGL
                interoperability. Combine :class:`CudaInterop` flags with ``|``.
                Defaults to :attr:`CudaInterop.DYNAMIC_MESH`.
            legacy_gui: Use the minimal sidebar, statistics overlay, and
                floating image/plot windows instead of the docked inspection
                workspace, including the sidebar placement of
                :meth:`register_ui_callback` positions. Defaults to False. Has
                no effect in headless mode.
            capture_logs: Mirror ``newton`` log records and Newton warnings into
                the workspace console until :meth:`close`. Attaches a handler
                to the ``newton`` logger and routes :class:`~newton.NewtonWarning`
                through it without altering terminal output or application
                handlers. Defaults to False, leaving logging configuration
                to the application. Has no effect in headless mode or with
                ``legacy_gui``.

                .. experimental::
        """
        self._plot_logger = PlotLogger(plot_history_size, get_window=lambda: self.renderer.window)
        if num_frames is not None:
            if not isinstance(num_frames, int) or isinstance(num_frames, bool):
                raise TypeError("num_frames must be an integer or None")
            if num_frames < 0:
                raise ValueError("num_frames must be >= 0")
        if not isinstance(enable_cuda_interop, ViewerGL.CudaInterop):
            raise TypeError("enable_cuda_interop must be a ViewerGL.CudaInterop value")
        if int(enable_cuda_interop) & ~int(ViewerGL.CudaInterop.ALL):
            raise ValueError("enable_cuda_interop contains unsupported flags")
        self._enable_cuda_interop = enable_cuda_interop

        # Initialized below once self.device is available; declared here so
        # close() can safely run if __init__ raises before that point.
        self._image_logger: ImageLogger | None = None
        self._displayed_frame = FrameCache()
        self._ui_capture_frame = FrameCache()
        self._scene_rendered = False
        """Whether the last displayed frame is a live scene render, not a frozen frame or fullscreen image."""
        self._has_rendered_frame = False
        self._history: FrameHistory | None = None
        """Display history recorded from logging calls; owned by the inspection workspace."""
        self._history_depth = 0
        # Examples the browser switches to are framed on their first state
        # unless they set a camera themselves.
        self._camera_revision = 0
        self._scene_camera_revision = 0
        self._frame_next_model = False

        super().__init__()
        # ViewerGL shows both witnesses of a contact by default, also headless.
        self.show_contact_pairs = True
        self.show_contact_labels = True
        """Number contacts while paused with a Contacts inspector tab open.

        .. experimental::
        """
        self.contact_selection_only: bool = True
        """Restrict contact glyphs to selected shapes/bodies in the inspection workspace.

        .. experimental::
        """
        self.camera_slowdown = 2.0
        """Strength of the camera slowdown near selected surfaces in the inspection workspace.

        ``0`` disables the slowdown, ``1`` slows movement linearly with
        proximity, and larger values slow it more strongly. The camera can
        always cross surfaces.

        .. experimental::
        """

        self.renderer = RendererGL(vsync=vsync, screen_width=width, screen_height=height, headless=headless)
        try:
            self._setup_viewer(headless, paused, num_frames, legacy_gui=legacy_gui, capture_logs=capture_logs)
        except BaseException:
            # Close the renderer's window, as RendererGL does when its own setup fails.
            self.renderer.close()
            raise

    def _setup_viewer(
        self, headless: bool, paused: bool, num_frames: int | None, *, legacy_gui: bool, capture_logs: bool = False
    ) -> None:
        """Set up the camera, input handling, and UI around the new renderer."""
        self.renderer.set_title("Newton Viewer")
        self._image_logger = ImageLogger(device=self.device)

        fb_w, fb_h = self.renderer._screen_width, self.renderer._screen_height
        self.camera = Camera(width=fb_w, height=fb_h, up_axis="Z")

        self._paused = paused
        self._step_requested = False
        self._control_editing_policy: bool | Callable[[], bool] | None = None
        self._reset_callback: Callable[[], None] | None = None

        # Headless has no window-close event, so a frame budget is the only
        # termination signal available to is_running().
        self._headless = headless
        self.num_frames = num_frames
        self._frame_count = 0

        self.renderer.register_key_press(self.on_key_press)
        self.renderer.register_key_release(self.on_key_release)
        self.renderer.register_mouse_press(self.on_mouse_press)
        self.renderer.register_mouse_release(self.on_mouse_release)
        self.renderer.register_mouse_drag(self.on_mouse_drag)
        self.renderer.register_mouse_scroll(self.on_mouse_scroll)
        self.renderer.register_resize(self.on_resize)

        # initialize viewer-local timer for per-frame integration
        self._last_time = time.perf_counter()

        # Only create UI in non-headless mode to avoid OpenGL context dependency
        if not headless:
            self.gui = ViewerGui(
                self, self.renderer.window, workspace_enabled=not legacy_gui, capture_logs=capture_logs
            )
            self.renderer.window.push_handlers(on_scale=self._on_window_scale)
        else:
            self.gui = None
        self._gizmo_log = None
        self.gizmo_is_using = False

        if self.gui is not None:
            # Register GL-specific rendering options (sky, shadows, wireframe, colors)
            self.gui.register_ui_callback(self._ui_populate_rendering_panel, position="rendering")
            # Top-level Layers panel (visible only when multiple layers exist).
            self.gui.register_ui_callback(self._ui_populate_layers_panel, position="panel")

        # a low resolution sphere mesh for point rendering
        self._point_meshes: dict[str, MeshGL] = {}

        # Very low-poly sphere mesh dedicated to Gaussian splat rendering.
        self._gaussian_meshes: dict[str, MeshGL] = {}

        # Per-name cache of numpy arrays for Gaussian point cloud rendering.
        self._gaussian_cache: dict[str, dict] = {}

        # UI visibility toggle
        self.show_ui = True

        # Initialize PBO (Pixel Buffer Object) resources used in the `get_frame` method.
        self._pbo = None
        self._wp_pbo = None
        self._pbo_host_buffer = None

        self._preload_kernels(self.device)
        if self.gui is not None and self.gui.workspace_enabled and self.gui.is_available:
            self.renderer.preload_inspection_shaders()

    def _preload_kernels(self, device: wp.Device) -> None:
        """Warm interactive workspace features without allocating scene resources.

        Include optional display paths (contacts, particles, wind, SDF guides,
        and image capture) so toggling them cannot trigger first-use compilation.
        Headless, legacy, and unavailable GUIs retain on-demand compilation;
        they must not pay for inspection features they cannot use. Apply this
        policy on device changes as well as construction.
        """
        if self.gui is None or not self.gui.workspace_enabled or not self.gui.is_available:
            return
        from ..geometry import sdf_texture, sdf_utils  # noqa: PLC0415
        from ..utils import mesh, render  # noqa: PLC0415
        from . import image_logger, kernels, wind  # noqa: PLC0415
        from .gl import opengl  # noqa: PLC0415

        for module in (sdf_texture, sdf_utils, mesh, render, image_logger, kernels, wind, opengl):
            wp.load_module(module, device=device)
        wp.load_module(__name__, device=device)

    def _cuda_interop_enabled(self, category: CudaInterop) -> bool:
        return bool(self._enable_cuda_interop & category)

    @override
    def _init_extra_layer_state(self, layer):
        super()._init_extra_layer_state(layer)
        layer._packed_groups = []
        layer._packed_write_indices = None
        layer._packed_world_xforms = None
        layer._packed_vbo_xforms = None
        layer._packed_vbo_xforms_host = None
        layer._shape_prepare_graphs = {}
        layer.picking = None
        layer.wind = None

    @property
    def ui(self):
        """Return the underlying UI object (for backward compatibility)."""
        return self.gui.ui if self.gui else None

    def _hash_geometry(
        self, geo_type: int, geo_scale, thickness: float, is_solid: bool, geo_src=None, mirror: bool = False
    ) -> int:
        # For capsules, ignore (radius, half_height) in the geometry hash so varying-length capsules batch together.
        # Capsule dimensions are stored per-shape in model.shape_scale as (radius, half_height, _unused) and
        # are remapped in set_model() to per-instance render scales (radius, radius, half_height).
        if geo_type == nt.GeoType.CAPSULE:
            geo_scale = (1.0, 1.0)
        return super()._hash_geometry(geo_type, geo_scale, thickness, is_solid, geo_src, mirror)

    def _invalidate_pbo(self):
        """Invalidate PBO resources, forcing reallocation on next get_frame() call."""
        if self._wp_pbo is not None:
            self._wp_pbo = None  # Let Python garbage collect the RegisteredGLBuffer
        self._pbo_host_buffer = None
        if self._pbo is not None:
            gl = RendererGL.gl
            pbo_id = (gl.GLuint * 1)(self._pbo)
            gl.glDeleteBuffers(1, pbo_id)
            self._pbo = None

    def register_ui_callback(
        self,
        callback: Callable[[Any], None],
        position: Literal["side", "stats", "free", "panel", "rendering"] = "side",
    ):
        """
        Register a UI callback to be rendered during the UI phase.

        In the default workspace GUI, ``"panel"`` and then ``"side"`` callbacks
        draw in the inspector's Controls tab. ``"stats"`` callbacks draw in the viewport
        statistics overlay and ``"rendering"`` callbacks in the viewport display
        settings. With ``legacy_gui=True``, positions refer to the sidebar.

        Args:
            callback: Function to be called during UI rendering
            position: Position where the UI should be rendered. One of:
                     "side" - Side callback (default)
                     "stats" - Stats/metrics area
                     "free" - Free-floating UI elements
                     "panel" - Top-level collapsing headers in left panel
                     "rendering" - Extra items inside the Rendering Options section
        """
        if self.gui is not None:
            self.gui.register_ui_callback(callback, position=position)

    def show_loading_splash(self, text: str | None = None) -> None:
        """Display a centered Newton's-cradle loading splash with optional sub-label.

        The splash dims the underlying scene and renders even when the rest
        of the ImGui UI is hidden.  Call :meth:`hide_loading_splash` to
        remove it.

        Args:
            text: Optional sub-label drawn below the cradle.

        Note:
            Not thread-safe.  Must be called on the thread that owns this
            viewer's GL context.
        """
        if self.gui is not None:
            self.gui.show_loading_splash(text)

    def hide_loading_splash(self) -> None:
        """Remove the splash set by :meth:`show_loading_splash`."""
        if self.gui is not None:
            self.gui.hide_loading_splash()

    # helper function to create a low resolution sphere mesh for point rendering
    def _create_point_mesh(self) -> MeshGL:
        """Cache a low-resolution sphere prototype on the current simulation device."""
        mesh = nt.Mesh.create_sphere(1.0, num_latitudes=6, num_longitudes=6, compute_inertia=False)
        point_mesh = MeshGL(
            len(mesh.vertices),
            len(mesh.indices),
            self.device,
            enable_cuda_interop=self._cuda_interop_enabled(self.CudaInterop.STATIC_MESH),
        )

        points = wp.array(mesh.vertices, dtype=wp.vec3, device=self.device)
        normals = wp.array(mesh.normals, dtype=wp.vec3, device=self.device)
        uvs = wp.array(mesh.uvs, dtype=wp.vec2, device=self.device)
        indices = wp.array(mesh.indices, dtype=wp.int32, device=self.device)

        point_mesh.update(points, indices, normals, uvs)
        self._point_meshes[str(self.device)] = point_mesh
        return point_mesh

    @override
    def _joint_scale(self) -> float:
        """Joint-axis length multiplier, sourced from the GL renderer."""
        return self.renderer.joint_scale

    @override
    def _com_scale(self) -> float:
        """COM sphere radius multiplier, sourced from the GL renderer."""
        return self.renderer.com_scale

    @override
    def log_gizmo(
        self,
        name: str,
        transform: wp.transform,
        *,
        translate: Sequence[Axis] | None = None,
        rotate: Sequence[Axis] | None = None,
        snap_to: wp.transform | None = None,
    ):
        """Log or update a transform gizmo for the current frame.

        Args:
            name: Unique gizmo path/name.
            transform: Gizmo world transform with translation [m] and a
                unitless rotation quaternion.
            translate: Axes on which the translation handles are shown.
                Defaults to all axes when ``None``. Pass an empty sequence
                to hide all translation handles.
            rotate: Axes on which the rotation rings are shown.
                Defaults to all axes when ``None``. Pass an empty sequence
                to hide all rotation rings.
            snap_to: Optional world transform with translation [m] and a
                unitless rotation quaternion to apply when this gizmo is
                released by the user. Cancelling a drag by removing its handle,
                hiding the UI, pausing rendering, or losing window focus keeps
                the current pose instead.
        """
        axis_order = (Axis.X, Axis.Y, Axis.Z)

        if translate is None:
            t = axis_order
        else:
            translate_axes = {Axis.from_any(axis) for axis in translate}
            t = tuple(axis for axis in axis_order if axis in translate_axes)

        if rotate is None:
            r = axis_order
        else:
            rotate_axes = {Axis.from_any(axis) for axis in rotate}
            r = tuple(axis for axis in axis_order if axis in rotate_axes)

        self._gizmo_log[name] = {
            "transform": transform,
            "snap_to": snap_to,
            "translate": t,
            "rotate": r,
        }

    @override
    def clear_model(self):
        """Reset GL-specific model-dependent state to defaults.

        Called from ``__init__`` (via ``super().__init__`` → ``clear_model``)
        and whenever the current model is discarded. Only resources owned by
        the currently active layer are destroyed so other layers' models
        keep rendering.
        """
        self._displayed_frame.clear()
        self._has_rendered_frame = False

        # Only destroy backend objects owned by the active layer so other
        # live layers retain their meshes / instancers / lines / wireframes.
        owns = self._is_layer_owned_path

        def _filter_destroy(d: dict) -> dict:
            kept: dict = {}
            for k, v in d.items():
                if owns(k):
                    if hasattr(v, "destroy"):
                        v.destroy()
                else:
                    kept[k] = v
            return kept

        self.objects = _filter_destroy(getattr(self, "objects", {}))
        self.lines = _filter_destroy(getattr(self, "lines", {}))
        self.arrows = _filter_destroy(getattr(self, "arrows", {}))

        # Wireframe shapes are keyed on layer-qualified names; filter by ownership.
        # VBO owners are shared across layers by ``id(vertex_data)``; after
        # destroying this layer's shared shapes, drop any owners with no
        # surviving references so their GL buffers are freed immediately
        # instead of leaking until viewer close().
        wireframe_shapes = getattr(self, "wireframe_shapes", {})
        kept_wf: dict = {}
        for k, v in wireframe_shapes.items():
            if owns(k):
                v.destroy()
            else:
                kept_wf[k] = v
        self.wireframe_shapes = kept_wf
        if not hasattr(self, "_wireframe_vbo_owners"):
            self._wireframe_vbo_owners = {}
        else:
            # An owner is still live iff at least one remaining wireframe
            # shape shares its VAO handle (``create_shared`` aliases the
            # GLuint object, so identity is sufficient).
            live_vao_ids = {id(s.vao) for s in kept_wf.values() if hasattr(s, "vao")}
            orphan_keys = [
                key
                for key, owner in self._wireframe_vbo_owners.items()
                if hasattr(owner, "vao") and id(owner.vao) not in live_vao_ids
            ]
            for key in orphan_keys:
                owner = self._wireframe_vbo_owners.pop(key)
                owner.destroy()

        # Interactive picking and wind force helpers
        self.picking = None
        self.wind = None

        # State caching for selection panel
        self._last_control = None

        # Packed GPU arrays for batched shape transform computation
        self._packed_groups = []
        self._packed_write_indices = None
        self._packed_world_xforms = None
        self._packed_vbo_xforms = None
        self._packed_vbo_xforms_host = None
        self._shape_prepare_graphs = {}
        self._shape_opacity_update_flags = None
        self._shape_opacity_update_flags_host = None

        # Scalar, array, and image names are layer-qualified just like
        # geometry names; clear only the active layer's entries.
        self._plot_logger.clear_matching(owns)

        if getattr(self, "_image_logger", None) is not None:
            self._image_logger.clear_matching(owns)

        # Drop example-registered side/free UI callbacks (panel/stats/rendering persist).
        if getattr(self, "gui", None) is not None:
            self.gui.clear_example_callbacks()

        super().clear_model()

    @override
    @contextmanager
    def _preserve_display_options(self, *, switching: bool = False) -> Iterator[None]:
        """Frame the next Model when the example browser switches examples; resets keep the view."""
        if switching:
            # An example that sets no camera of its own is framed on its first state.
            self._frame_next_model = True
            self._scene_camera_revision = self._camera_revision
        with super()._preserve_display_options(switching=switching):
            yield

    @override
    def _init_layer_state(self, layer: Layer) -> None:
        super()._init_layer_state(layer)
        layer._workspace_deformables = None
        layer._last_control = None

    @override
    def set_model(self, model: nt.Model | None):
        """
        Set the Newton model to visualize.

        Args:
            model: The Newton model instance.

        Note:
            Switching between models with the same up-axis preserves the
            existing camera state. Wind settings are preserved across
            non-``None`` model switches because they are independent of the
            model up-axis.
        """
        prev_camera = self.camera
        prev_wind = self.wind

        if model is not None and model.device != self.device:
            self._invalidate_pbo()
            self._preload_kernels(model.device)

        if model is not None and self.gui is not None:
            # Compile for the model's device even if the viewer was created in
            # another device scope. Nothing is loaded from the per-frame path.
            self.gui.preload_kernels(model.device)

        super().set_model(model)

        if model is not None and self._frame_next_model:
            self._frame_next_model = False
            if self.gui is not None:
                self.gui._frame_camera_pending = True

        if self.gui is not None:
            # Reading shape_flags back from the device belongs here, not in the
            # per-frame overlay path.
            self.gui.update_shape_counts(self.model)

        # ``ViewerBase.set_model`` may have switched ``self.device`` to the model's device.
        if self._image_logger is not None:
            self._image_logger.set_device(self.device)

        if self.model is not None:
            # For capsule batches, replace per-instance scales with (radius, radius, half_height)
            # so the capsule instancer path has the needed parameters.
            shape_scale = self.model.shape_scale
            if shape_scale.device != self.device:
                # Defensive: ensure inputs are on the launch device.
                shape_scale = wp.clone(shape_scale, device=self.device)

            def _ensure_indices_wp(model_shapes) -> wp.array:
                # Return shape indices as a Warp array on the viewer device
                if isinstance(model_shapes, wp.array):
                    if model_shapes.device == self.device:
                        return model_shapes
                    return wp.array(model_shapes.numpy().astype(np.int32), dtype=wp.int32, device=self.device)
                return wp.array(model_shapes, dtype=wp.int32, device=self.device)

            for batch in self._shape_instances.values():
                if batch.geo_type != nt.GeoType.CAPSULE:
                    continue

                shape_indices = _ensure_indices_wp(batch.model_shapes)
                num_shapes = len(shape_indices)
                out_scales = wp.empty(num_shapes, dtype=wp.vec3, device=self.device)
                if num_shapes == 0:
                    batch.scales = out_scales
                    continue
                wp.launch(
                    _capsule_build_body_scales,
                    dim=num_shapes,
                    inputs=[shape_scale, shape_indices],
                    outputs=[out_scales],
                    device=self.device,
                    record_tape=False,
                )
                batch.scales = out_scales

        self.picking = None
        if model is not None:
            self.picking = Picking(
                model, world_offsets=self.world_offsets, visible_worlds_mask=self._visible_worlds_mask
            )
            # Workspace startup already warms picking. Other modes compile it
            # on first use instead of compiling raycasts/Jacobians for every model.
        self.wind = Wind(model)

        # Build packed arrays for batched GPU rendering of shape instances
        self._build_packed_vbo_arrays()

        fb_w, fb_h = self.renderer._screen_width, self.renderer._screen_height
        self.camera = Camera(width=fb_w, height=fb_h, up_axis=model.up_axis if model else "Z")

        if prev_camera is not None and model is not None and prev_camera.up_axis == self.camera.up_axis:
            # Reuse the compatible camera so future Camera fields survive model switches too.
            prev_camera.update_screen_size(fb_w, fb_h)
            self.camera = prev_camera

        if prev_wind is not None and model is not None:
            # Wind parameters are model-agnostic, so keep them across model swaps.
            self.wind.time = prev_wind.time
            self.wind.period = prev_wind.period
            self.wind.amplitude = prev_wind.amplitude
            self.wind.frequency = prev_wind.frequency
            self.wind.direction = prev_wind.direction

    def _build_packed_vbo_arrays(self):
        """Build write-index + output arrays for batched shape transform computation.

        The kernel processes all model shapes (coalesced reads), uses a write-index
        array to scatter results into contiguous groups in the output buffer.
        """
        from .gl.opengl import MeshGL, MeshInstancerGL  # noqa: PLC0415

        self._shape_prepare_graphs = {}

        if self.model is None:
            self._packed_groups = []
            self._shape_opacity_update_flags = None
            self._shape_opacity_update_flags_host = None
            return

        shape_count = self.model.shape_count
        device = self.device

        groups = []
        total = 0

        for key, shapes in self._shape_instances.items():
            n = shapes.xforms.shape[0] if isinstance(shapes.xforms, wp.array) else len(shapes.xforms)
            if n == 0 and shapes.name not in self.objects:
                continue
            groups.append((key, shapes, total, n))
            total += n

        self._packed_groups = groups

        if total == 0:
            self._shape_opacity_update_flags = None
            self._shape_opacity_update_flags_host = None
            return

        # Write-index: maps model shape index → packed output position (-1 = skip)
        write_np = np.full(shape_count, -1, dtype=np.int32)
        # World transforms are shared with the base viewer state path.
        all_world_xforms = wp.empty(total, dtype=wp.transform, device=device)

        for _key, shapes, offset, n in groups:
            model_shapes = np.asarray(shapes.model_shapes, dtype=np.int32)
            write_np[model_shapes] = np.arange(offset, offset + n, dtype=np.int32)

            # Empty variant batches already own empty arrays; Warp disallows empty slices.
            if n:
                shapes.world_xforms = all_world_xforms[offset : offset + n]
            mesh_path = self._get_capsule_mesh() if shapes.geo_type == nt.GeoType.CAPSULE else shapes.mesh
            mesh = self.objects.get(mesh_path)
            instancer = self.objects.get(shapes.name)
            # A visibility change can reuse this batch name for another geometry.
            if isinstance(mesh, MeshGL) and (
                instancer is None or instancer.mesh is not mesh or instancer.num_instances < n
            ):
                # Variant rows change batch sizes; preserve capacity when they shrink.
                grown = 2 * instancer.num_instances if instancer is not None and instancer.mesh is mesh else 0
                instancer = MeshInstancerGL(
                    max(n, grown, 1),
                    mesh,
                    enable_cuda_interop=self._cuda_interop_enabled(self.CudaInterop.INSTANCES),
                )
                # Ground planes opt out of the wireframe edge overlay.
                instancer.draw_edge = shapes.geo_type != nt.GeoType.PLANE
                self.objects[shapes.name] = instancer

        self._packed_write_indices = wp.array(write_np, dtype=int, device=device)
        self._packed_world_xforms = all_world_xforms
        self._packed_vbo_xforms = wp.empty(total, dtype=wp.mat44, device=device)
        self._packed_vbo_xforms_host = wp.empty(total, dtype=wp.mat44, device="cpu", pinned=device.is_cuda)
        self._shape_opacity_update_flags = wp.zeros(3, dtype=wp.int32, device=device)
        self._shape_opacity_update_flags_host = wp.empty(3, dtype=wp.int32, device="cpu", pinned=device.is_cuda)

    def _populate_sdf_isomesh_instances(self) -> None:
        super()._populate_sdf_isomesh_instances()
        # Distance-based detail only serves interactive inspection; captured
        # frames and the legacy GUI keep full-resolution isosurfaces.
        if self.gui is None or not self.gui.workspace_enabled:
            return
        from .gl.mesh_lod import SdfMeshLOD  # noqa: PLC0415

        for batch in self._sdf_isomesh_instances.values():
            mesh = self.objects[batch.mesh]
            if mesh.num_indices > 300_000 and mesh._display_lod is None:
                mesh._display_lod = SdfMeshLOD(self, batch)

    def _rebuild_gl_shape_caches(self):
        """Rebuild GL-specific caches after shape instances change.

        Re-applies capsule body-scale arrays and packed VBO arrays that
        ``set_model`` normally sets up after ``_populate_shapes()``.
        """
        if self.model is None:
            return

        # Remove stale MeshInstancerGL objects from previous shape batches.
        # Batch names are generated as /model/shapes/shape_N and may change
        # when _populate_shapes() rebuilds the instance map.
        from .gl.opengl import MeshInstancerGL  # noqa: PLC0415

        current_names = {s.name for s in self._shape_instances.values()}
        owns = self._is_layer_owned_path
        stale = [
            k for k, v in self.objects.items() if isinstance(v, MeshInstancerGL) and owns(k) and k not in current_names
        ]
        for k in stale:
            obj = self.objects.pop(k)
            del obj

        shape_scale = self.model.shape_scale
        if shape_scale.device != self.device:
            shape_scale = wp.clone(shape_scale, device=self.device)

        def _ensure_indices_wp(model_shapes) -> wp.array:
            if isinstance(model_shapes, wp.array):
                if model_shapes.device == self.device:
                    return model_shapes
                return wp.array(model_shapes.numpy().astype(np.int32), dtype=wp.int32, device=self.device)
            return wp.array(model_shapes, dtype=wp.int32, device=self.device)

        for batch in self._shape_instances.values():
            if batch.geo_type != nt.GeoType.CAPSULE:
                continue
            shape_indices = _ensure_indices_wp(batch.model_shapes)
            num_shapes = len(shape_indices)
            out_scales = wp.empty(num_shapes, dtype=wp.vec3, device=self.device)
            if num_shapes == 0:
                batch.scales = out_scales
                continue
            wp.launch(
                _capsule_build_body_scales,
                dim=num_shapes,
                inputs=[shape_scale, shape_indices],
                outputs=[out_scales],
                device=self.device,
                record_tape=False,
            )
            batch.scales = out_scales

        self._build_packed_vbo_arrays()

    def _shape_opacity_groups_changed(self) -> bool:
        """Return True if any rendered shape crossed the opaque/transparent threshold."""
        if (
            self.model is None
            or self.model.shape_opacity is None
            or self._shape_transparent_mask is None
            or self._shape_to_slot is None
        ):
            return False

        opacities = np.clip(self.model.shape_opacity.numpy(), 0.0, 1.0)
        current_mask = np.zeros_like(self._shape_transparent_mask, dtype=bool)
        rendered_shapes = self._shape_to_slot >= 0
        current_mask[rendered_shapes] = opacities[rendered_shapes] < OPAQUE_OPACITY_THRESHOLD
        # Inactive body-variant shapes are not rendered and must not count as changed.
        return bool(np.any(current_mask[rendered_shapes] != self._shape_transparent_mask[rendered_shapes]))

    def _rebuild_shape_batches_for_opacity_groups(self):
        """Rebuild shape batches after opacity changes move shapes between render passes."""
        from .gl.opengl import MeshInstancerGL  # noqa: PLC0415

        shape_prefix = self._qualify("/model/shapes/")
        stale_shape_objects = [
            key
            for key, value in self.objects.items()
            if isinstance(value, MeshInstancerGL) and key.startswith(shape_prefix)
        ]
        for k in stale_shape_objects:
            obj = self.objects.pop(k)
            del obj

        self._shape_instances = {}
        self._gaussian_instances = []
        self._sdf_isomesh_instances = {}
        self._sdf_isomesh_populated = False
        self.model_shape_color = None
        self.model_shape_opacity = None
        self._shape_to_slot = None
        self._slot_to_shape = None
        self._slot_to_shape_wp = None
        self._shape_to_batch = None
        self._shape_transparent_mask = None

        self._populate_shapes()
        self._rebuild_gl_shape_caches()
        self.model_changed = True

    @override
    def notify_model_changed(self, flags: nt.ModelFlags | int) -> None:
        """Refresh GL allocations and existing inspection caches after a Model edit."""
        super().notify_model_changed(flags)
        if self.model is not None and flags & nt.ModelFlags.SHAPE_TYPE_AND_SOURCE:
            self._rebuild_gl_shape_caches()
        if self.model is not None and self.gui is not None and self.gui.workspace is not None:
            self.gui.workspace.notify_model_changed(self.model, flags)

    @override
    def set_visible_worlds(self, worlds: Sequence[int] | None, *, reflow: bool = True) -> None:
        super().set_visible_worlds(worlds, reflow=reflow)
        self._rebuild_gl_shape_caches()
        if hasattr(self, "picking") and self.picking is not None:
            self.picking.visible_worlds_mask = self._visible_worlds_mask

    @override
    def set_world_offsets(self, spacing: tuple[float, float, float] | list[float] | wp.vec3):
        """Set world offsets and update the picking system.

        Args:
            spacing: Spacing between worlds along each axis.
        """
        super().set_world_offsets(spacing)
        # Update picking system with new world offsets
        if hasattr(self, "picking") and self.picking is not None:
            self.picking.world_offsets = self.world_offsets

    @override
    def set_camera(self, pos: wp.vec3, pitch: float | None = None, yaw: float | None = None):
        """
        Set the camera position, pitch, and yaw.

        Args:
            pos: The camera position [m].
            pitch: The camera pitch [deg]. If None, the current pitch is kept.
            yaw: The camera yaw [deg]. If None, the current yaw is kept.
        """
        self.camera.pos = self.camera._as_vec3(pos)
        self._camera_revision += 1
        if pitch is not None:
            self.camera.pitch = max(min(pitch, 89.0), -89.0)
        if yaw is not None:
            self.camera.yaw = (yaw + 180.0) % 360.0 - 180.0
        self.camera.sync_pivot_to_view()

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
    ):
        """
        Log a mesh for rendering.

        Args:
            name: Unique name for the mesh.
            points: Vertex positions.
            indices: Triangle indices.
            normals: Vertex normals.
            uvs: Vertex UVs.
            texture: Texture path/URL or image array (H, W, C).
            hidden: Whether the mesh is hidden.
            backface_culling: Enable backface culling.
            color: Optional base color as an RGB tuple with values in
                [0, 1]. Used when no texture is provided.
            roughness: Surface roughness in ``[0, 1]``. ``0`` is perfectly
                smooth, ``1`` is fully rough.
            metallic: Metallicity in ``[0, 1]``. ``0`` is dielectric, ``1``
                is metal.
            dynamic: Whether mesh topology may change between frames.
            opacity: Optional display opacity in [0, 1].
        """
        self._log_mesh(
            name,
            points,
            indices,
            normals,
            uvs,
            texture,
            hidden,
            backface_culling,
            color,
            roughness,
            metallic,
            dynamic,
            opacity,
        )

    @override
    def _log_deformable_visual_mesh(self, name, points, indices, *, hidden=False, **kwargs):
        name = self._qualify(name)
        existing = self.objects.get(name)
        if hidden and existing is not None:
            existing.hidden = True
            return
        # Skinning changes vertices, not topology. Keep indices fixed with either mesh interop flag.
        self._log_mesh(
            name,
            points,
            indices,
            hidden=hidden,
            reuse_texture=True,
            cuda_interop_category=self.CudaInterop.DYNAMIC_MESH | self.CudaInterop.STATIC_MESH,
            **kwargs,
        )
        # Skinned model visuals share the deformable inspection pass: their
        # vertices already move in display space, so avoid rigid rest-pose LOD.
        self.objects[name]._physics_role = "deformable"

    def _log_mesh(
        self,
        name,
        points,
        indices,
        normals=None,
        uvs=None,
        texture=None,
        hidden=False,
        backface_culling=True,
        color=None,
        roughness=None,
        metallic=None,
        dynamic=False,
        opacity=None,
        *,
        reuse_texture=False,
        cuda_interop_category: CudaInterop | None = None,
    ):
        assert isinstance(points, wp.array)
        assert isinstance(indices, wp.array)
        assert normals is None or isinstance(normals, wp.array)
        assert uvs is None or isinstance(uvs, wp.array)

        # Route user-supplied names through the active layer (idempotent).
        name = self._qualify(name)
        existing = self.objects.get(name)
        replace = existing is None
        if existing is not None:
            replace = dynamic != existing.dynamic
            if dynamic and existing.dynamic:
                replace = replace or len(points) > existing.max_points or len(indices) > existing.max_indices
            else:
                replace = replace or len(points) != existing.num_points or len(indices) != existing.num_indices

        updated = False
        if replace:
            if cuda_interop_category is None:
                cuda_interop_category = self.CudaInterop.DYNAMIC_MESH if dynamic else self.CudaInterop.STATIC_MESH
            point_capacity = len(points)
            index_capacity = len(indices)
            if existing is not None and existing.dynamic and dynamic:
                point_capacity = max(point_capacity, 1, 2 * existing.max_points)
                index_capacity = max(index_capacity, 1, 2 * existing.max_indices)
            replacement = MeshGL(
                point_capacity,
                index_capacity,
                self.device,
                hidden=hidden,
                backface_culling=backface_culling,
                dynamic=dynamic,
                enable_cuda_interop=self._cuda_interop_enabled(cuda_interop_category),
            )
            if existing is not None:
                replacement.color = existing.color
                replacement._color_is_default = existing._color_is_default
                replacement.material = existing.material
            try:
                replacement.update(points, indices, normals, uvs, texture, opacity=opacity, reuse_texture=reuse_texture)
            except Exception:
                replacement.destroy()
                raise
            self.objects[name] = replacement
            updated = True
            if existing is not None:
                for obj in self.objects.values():
                    if isinstance(obj, MeshInstancerGL) and obj.mesh is existing:
                        obj.set_mesh(replacement)
                existing.destroy()

        if not updated:
            self.objects[name].update(
                points, indices, normals, uvs, texture, opacity=opacity, reuse_texture=reuse_texture
            )
        self.objects[name].hidden = hidden
        self.objects[name].backface_culling = backface_culling
        if reuse_texture:
            # Model-owned visuals opt in without changing ordinary log_mesh materials.
            mesh = self.objects[name]
            r, m, c, _t = mesh.material
            mesh.material = (r, m, c, 1.0 if mesh.texture_id else 0.0)
            if mesh._color_is_default:
                # Textures supply their own albedo; retain explicit tints across updates.
                mesh.color = (1.0, 1.0, 1.0) if mesh.texture_id else MeshGL._DEFAULT_COLOR

        if color is not None:
            self.objects[name].color = (float(color[0]), float(color[1]), float(color[2]))
            self.objects[name]._color_is_default = False

        if roughness is not None or metallic is not None:
            r, m, c, t = self.objects[name].material
            if roughness is not None:
                r = float(roughness)
            if metallic is not None:
                m = float(metallic)
            self.objects[name].material = (r, m, c, t)

    def _update_mesh_instancer(
        self,
        name: str,
        mesh: MeshGL,
        xforms: wp.array[wp.transform] | None,
        scales: wp.array[wp.vec3] | None,
        colors: wp.array[wp.vec3] | None,
        materials: wp.array[wp.vec4] | None,
        opacities: wp.array[wp.float32] | None,
        hidden: bool,
    ) -> None:
        """Create or update one homogeneous GL instance batch."""
        instancer = self.objects.get(name, None)
        transform_count = len(xforms) if xforms is not None else 0
        resized = False

        if instancer is None or instancer.mesh is not mesh:
            capacity = max(transform_count, 1)
            instancer = MeshInstancerGL(
                capacity,
                mesh,
                enable_cuda_interop=self._cuda_interop_enabled(self.CudaInterop.INSTANCES),
            )
            self.objects[name] = instancer
            resized = True
        elif transform_count > instancer.num_instances:
            new_capacity = max(transform_count, instancer.num_instances * 2)
            old = instancer
            instancer = MeshInstancerGL(
                new_capacity,
                mesh,
                enable_cuda_interop=self._cuda_interop_enabled(self.CudaInterop.INSTANCES),
            )
            self.objects[name] = instancer
            del old
            resized = True

        if resized or not hidden:
            instancer.update_from_transforms(xforms, scales, colors, materials, opacities)

        instancer.hidden = hidden

    @staticmethod
    def _select_instance_subset(
        values: wp.array[Any] | None, indices: np.ndarray, count: int, label: str
    ) -> wp.array[Any] | None:
        """Copy selected instance values to a compact array on the source device."""
        if values is None:
            return None
        if len(values) != count:
            raise ValueError(f"Number of {label} must match number of transforms")
        return wp.array(values.numpy()[indices], dtype=values.dtype, device=values.device)

    @override
    def log_instances(
        self,
        name: str,
        mesh: str,
        xforms: wp.array[wp.transform] | None,
        scales: wp.array[wp.vec3] | None,
        colors: wp.array[wp.vec3] | None,
        materials: wp.array[wp.vec4] | None,
        hidden: bool = False,
        opacities: wp.array[wp.float32] | None = None,
    ):
        """
        Log a batch of mesh instances for rendering.

        Args:
            name: Unique name for the instancer.
            mesh: Name of the base mesh.
            xforms: Array of transforms.
            scales: Array of scales.
            colors: Array of colors.
            materials: Array of materials.
            hidden: Whether the instances are hidden.
            opacities: Array of display opacities.
        """
        # Route user-supplied names through the active layer (idempotent).
        # ``mesh`` is the path of a previously registered mesh; qualify it
        # the same way so a caller using the bare path produced by
        # ``log_mesh`` finds the prototype the active layer registered.
        name = self._qualify(name)
        mesh = self._qualify(mesh)

        if mesh not in self.objects:
            raise RuntimeError(f"Path {mesh} not found")

        # check it is a mesh object
        if not isinstance(self.objects[mesh], MeshGL):
            raise RuntimeError(f"Path {mesh} is not a Mesh object")

        transform_count = len(xforms) if xforms is not None else 0
        transparent_name = f"{name}{_TRANSPARENT_INSTANCER_SUFFIX}"
        transparent_instancer = self.objects.get(transparent_name)

        if not hidden and transform_count > 0 and opacities is not None:
            if len(opacities) != transform_count:
                raise ValueError("Number of opacities must match number of transforms")

            host_opacities = np.clip(opacities.numpy().reshape(-1), 0.0, 1.0)
            transparent_mask = host_opacities < OPAQUE_OPACITY_THRESHOLD
            if np.any(transparent_mask) and not np.all(transparent_mask):
                opaque_indices = np.flatnonzero(~transparent_mask)
                transparent_indices = np.flatnonzero(transparent_mask)

                opaque_values = [
                    self._select_instance_subset(values, opaque_indices, transform_count, label)
                    for values, label in (
                        (xforms, "transforms"),
                        (scales, "scales"),
                        (colors, "colors"),
                        (materials, "materials"),
                        (opacities, "opacities"),
                    )
                ]
                transparent_values = [
                    self._select_instance_subset(values, transparent_indices, transform_count, label)
                    for values, label in (
                        (xforms, "transforms"),
                        (scales, "scales"),
                        (colors, "colors"),
                        (materials, "materials"),
                        (opacities, "opacities"),
                    )
                ]

                self._update_mesh_instancer(name, self.objects[mesh], *opaque_values, hidden=False)
                self._update_mesh_instancer(
                    transparent_name,
                    self.objects[mesh],
                    *transparent_values,
                    hidden=False,
                )
                return

        self._update_mesh_instancer(
            name, self.objects[mesh], xforms, scales, colors, materials, opacities, hidden=hidden
        )
        if isinstance(transparent_instancer, MeshInstancerGL):
            transparent_instancer.hidden = True

    def _get_capsule_mesh(self) -> str:
        """Share one closed prototype across all capsule sizes in this layer."""
        name = self._qualify("/geometry/_capsule_instancer/mesh")
        if name not in self.objects:
            # Match the unit radius/half-height assumed by gl.shaders.capsule_vertex_transform.
            self.log_geo(name, nt.GeoType.CAPSULE, (1.0, 1.0), 0.0, True, hidden=True)
            self.objects[name]._capsule_instancing = True
        return name

    @override
    def log_capsules(
        self,
        name: str,
        mesh: str,
        xforms: wp.array[wp.transform] | None,
        scales: wp.array[wp.vec3] | None,
        colors: wp.array[wp.vec3] | None,
        materials: wp.array[wp.vec4] | None,
        hidden: bool = False,
        opacities: wp.array[wp.float32] | None = None,
    ) -> None:
        """Render continuous capsule surfaces, batching arbitrary radii and lengths.

        The shared prototype comes from :meth:`newton.Mesh.create_capsule`.
        Instance scales are ``(radius, radius, half_height)``; the shader scales
        the hemispheres uniformly and translates them to the cylinder ends.
        The supplied mesh path is unused in this specialized backend.

        Args:
            name: Unique name for the capsule batch within the active layer.
            mesh: Capsule prototype path, unused by this backend.
            xforms: Per-instance transforms, or ``None`` to clear visible instances.
            scales: Per-instance capsule dimensions [m] as ``(radius, radius, half_height)``.
                Supply these with visible transforms; ``None`` uses unit-radius spheres.
            colors: Per-instance RGB colors, or ``None`` to keep existing colors.
            materials: Per-instance material parameters, or ``None`` to keep existing materials.
            hidden: Whether to hide the batch without updating existing instance buffers.
            opacities: Per-instance display opacities in ``[0, 1]``, or ``None`` to keep existing values.
        """
        render_scales = None
        if not hidden and scales is not None:
            render_scales = wp.empty_like(scales)
            wp.launch(
                _capsule_render_scales,
                dim=len(scales),
                inputs=[scales],
                outputs=[render_scales],
                device=self.device,
                record_tape=False,
            )
        self.log_instances(
            name,
            self._get_capsule_mesh(),
            xforms,
            render_scales,
            colors,
            materials,
            opacities=opacities,
            hidden=hidden,
        )

    @override
    @_recorded("lines")
    def log_lines(
        self,
        name: str,
        starts: wp.array[wp.vec3] | None,
        ends: wp.array[wp.vec3] | None,
        colors: (wp.array[wp.vec3] | wp.array[wp.float32] | tuple[float, float, float] | list[float] | None),
        width: float = 0.01,
        hidden: bool = False,
    ):
        """Log line data for rendering.

        Lines are drawn as screen-space quads whose pixel width is set by
        :attr:`RendererGL.line_width`.  The *width* parameter is currently
        unused and reserved for future world-space width support.

        Args:
            name: Unique identifier for the line batch.
            starts: Array of line start positions (shape: [N, 3]) or None for empty.
            ends: Array of line end positions (shape: [N, 3]) or None for empty.
            colors: Array of line colors (shape: [N, 3]) or tuple/list of RGB or None for empty.
            width: Reserved for future use (world-space line width).
                Currently ignored; pixel width is controlled by
                ``RendererGL.line_width``.
            hidden: Whether the lines are initially hidden.
        """
        # Route user-supplied names through the active layer (idempotent).
        name = self._qualify(name)

        # Handle empty logs by resetting the LinesGL object
        if starts is None or ends is None or colors is None:
            if name in self.lines:
                self.lines[name].update(None, None, None)
            return

        assert isinstance(starts, wp.array)
        assert isinstance(ends, wp.array)
        num_lines = len(starts)
        assert len(ends) == num_lines, "Number of line ends must match line begins"

        # Handle tuple/list colors by expanding to array (only if not already converted above)
        if isinstance(colors, tuple | list):
            if num_lines > 0:
                color_vec = wp.vec3(*colors)
                colors = wp.zeros(num_lines, dtype=wp.vec3, device=self.device)
                colors.fill_(color_vec)  # Efficiently fill on GPU
            else:
                # Handle zero lines case
                colors = wp.array([], dtype=wp.vec3, device=self.device)
        elif isinstance(colors, wp.array) and colors.dtype == wp.float32:
            colors = colors.reshape((num_lines, 3)).view(dtype=wp.vec3)

        assert isinstance(colors, wp.array)
        assert len(colors) == num_lines, "Number of line colors must match line begins"

        # Create or resize LinesGL object based on current requirements
        if name not in self.lines:
            # Start with reasonable default size, will expand as needed
            max_lines = max(num_lines, 1000)  # Reasonable default
            self.lines[name] = LinesGL(
                max_lines,
                self.device,
                hidden=hidden,
                enable_cuda_interop=self._cuda_interop_enabled(self.CudaInterop.LINES),
            )
        elif num_lines > self.lines[name].max_lines:
            # Need to recreate with larger capacity
            self.lines[name].destroy()
            max_lines = max(num_lines, self.lines[name].max_lines * 2)
            self.lines[name] = LinesGL(
                max_lines,
                self.device,
                hidden=hidden,
                enable_cuda_interop=self._cuda_interop_enabled(self.CudaInterop.LINES),
            )

        self.lines[name].update(starts, ends, colors)
        self.lines[name].hidden = hidden

    @override
    def log_arrows(
        self,
        name: str,
        starts: wp.array[wp.vec3] | None,
        ends: wp.array[wp.vec3] | None,
        colors: (wp.array[wp.vec3] | wp.array[wp.float32] | tuple[float, float, float] | list[float] | None),
        width: float = 0.01,
        hidden: bool = False,
    ):
        """Log arrow data for rendering (screen-space quad line + arrowhead per segment).

        Arrow size is controlled in screen-space pixels by
        ``RendererGL.arrow_scale``.

        Args:
            name: Unique identifier for the arrow batch.
            starts: Array of arrow start positions (shape: [N, 3]) or None for empty.
            ends: Array of arrow end positions / arrowhead tips (shape: [N, 3]) or None for empty.
            colors: Array of arrow colors (shape: [N, 3]) or tuple/list of RGB or None for empty.
            width: Reserved for future use (world-space line width).
                Currently ignored; pixel dimensions are controlled by
                ``RendererGL.arrow_scale``.
            hidden: Whether the arrows are initially hidden.
        """
        # Route user-supplied names through the active layer (idempotent).
        name = self._qualify(name)
        if starts is None or ends is None or colors is None:
            if name in self.arrows:
                self.arrows[name].update(None, None, None)
            return

        assert isinstance(starts, wp.array)
        assert isinstance(ends, wp.array)
        num_arrows = len(starts)
        assert len(ends) == num_arrows, "Number of arrow ends must match arrow begins"

        if isinstance(colors, tuple | list):
            if num_arrows > 0:
                color_vec = wp.vec3(*colors)
                colors = wp.zeros(num_arrows, dtype=wp.vec3, device=self.device)
                colors.fill_(color_vec)
            else:
                colors = wp.array([], dtype=wp.vec3, device=self.device)
        elif isinstance(colors, wp.array) and colors.dtype == wp.float32:
            colors = colors.reshape((num_arrows, 3)).view(dtype=wp.vec3)

        assert isinstance(colors, wp.array)
        assert len(colors) == num_arrows, "Number of arrow colors must match arrow begins"

        if name not in self.arrows:
            max_arrows = max(num_arrows, 1000)
            self.arrows[name] = LinesGL(
                max_arrows,
                self.device,
                hidden=hidden,
                enable_cuda_interop=self._cuda_interop_enabled(self.CudaInterop.LINES),
            )
        elif num_arrows > self.arrows[name].max_lines:
            self.arrows[name].destroy()
            max_arrows = max(num_arrows, self.arrows[name].max_lines * 2)
            self.arrows[name] = LinesGL(
                max_arrows,
                self.device,
                hidden=hidden,
                enable_cuda_interop=self._cuda_interop_enabled(self.CudaInterop.LINES),
            )

        self.arrows[name].update(starts, ends, colors)
        self.arrows[name].hidden = hidden

    @override
    def log_wireframe_shape(
        self,
        name: str,
        vertex_data: np.ndarray | None,
        world_matrix: np.ndarray | None,
        hidden: bool = False,
    ):
        """Log a wireframe shape for geometry-shader line rendering.

        Args:
            name: Unique path/name for the wireframe shape.
            vertex_data: ``(N, 6)`` float32 interleaved vertex data, or ``None``
                to keep existing geometry.
                Optional columns 6:12 hold adjacent face normals for X-ray contours.
            world_matrix: 4x4 float32 world matrix, or ``None`` to keep current.
            hidden: Whether the shape is hidden.
        """
        # Route user-supplied names through the active layer (idempotent).
        name = self._qualify(name)
        existing = self.wireframe_shapes.get(name)

        if vertex_data is not None:
            if existing is not None:
                existing.destroy()
            from .gl.opengl import WireframeShapeGL  # noqa: PLC0415

            vbo_key = id(vertex_data)
            owner = self._wireframe_vbo_owners.get(vbo_key)
            if owner is None:
                owner = WireframeShapeGL(vertex_data)
                self._wireframe_vbo_owners[vbo_key] = owner
            obj = WireframeShapeGL.create_shared(owner)
            obj.hidden = hidden
            if world_matrix is not None:
                obj.world_matrix = world_matrix.astype(np.float32)
            self.wireframe_shapes[name] = obj
        elif existing is not None:
            existing.hidden = hidden
            if world_matrix is not None:
                existing.world_matrix = world_matrix.astype(np.float32)

    def _destroy_all_wireframes(self):
        """Destroy all wireframe GL resources (visible shapes and VBO owners)."""
        for obj in getattr(self, "wireframe_shapes", {}).values():
            obj.destroy()
        for owner in getattr(self, "_wireframe_vbo_owners", {}).values():
            owner.destroy()

    def _destroy_render_geometry(self):
        """Destroy all render geometry while the OpenGL context is current."""
        objects = getattr(self, "objects", {})
        destroyed_ids: set[int] = set()

        def destroy_once(obj):
            if id(obj) not in destroyed_ids:
                obj.destroy()
                destroyed_ids.add(id(obj))

        # Instancer VAOs reference prototype mesh buffers, so release them first.
        for obj in objects.values():
            if isinstance(obj, MeshInstancerGL):
                destroy_once(obj)
        for obj in objects.values():
            if not isinstance(obj, MeshInstancerGL) and hasattr(obj, "destroy"):
                destroy_once(obj)
        objects.clear()

        for collection_name in ("lines", "arrows"):
            collection = getattr(self, collection_name, {})
            for obj in collection.values():
                destroy_once(obj)
            collection.clear()

        self._destroy_all_wireframes()
        getattr(self, "wireframe_shapes", {}).clear()
        getattr(self, "_wireframe_vbo_owners", {}).clear()

        for cache_name in ("_point_meshes", "_gaussian_meshes"):
            cache = getattr(self, cache_name, {})
            for mesh in cache.values():
                destroy_once(mesh)
            cache.clear()

    @override
    def clear_wireframe_vbo_cache(self):
        for obj in self.wireframe_shapes.values():
            obj.destroy()
        self.wireframe_shapes.clear()
        for owner in self._wireframe_vbo_owners.values():
            owner.destroy()
        self._wireframe_vbo_owners.clear()

    @override
    def _log_triangles(self, state: nt.State) -> None:
        if not self.model.particle_count:
            return
        if not self.model.tri_count and (not self.show_particles or self._layer_force_hidden()):
            # Nothing would be drawn; allocate display buffers once particles are shown.
            return
        from .viewer_deformables import DeformableDisplay  # noqa: PLC0415

        display = self._workspace_deformables
        if display is None or display.model is not self.model:
            display = self._workspace_deformables = DeformableDisplay(self)
        stale = display.update(self, state)
        current = {name for name, _, _, _ in display.groups}
        for name, indices, color, opacity in (*display.groups, *(g for g in stale if g[0] not in current)):
            obj = self.objects.get(self._qualify(name))
            if obj is not None and getattr(obj, "_workspace_indices", None) is not indices:
                obj.indices = None
            self.log_mesh(
                name,
                display.points,
                indices,
                backface_culling=False,
                color=color,
                opacity=opacity,
                hidden=name not in current or not self.show_triangles or self._layer_force_hidden(),
            )
            obj = self.objects[self._qualify(name)]
            obj._workspace_indices = indices
            obj._physics_role = "deformable"

    def _log_particles(self, state: nt.State):
        if not self.show_particles or self._layer_force_hidden():
            self.log_points(self._qualify("/model/particles"), points=None, hidden=True)
            return
        display = self._workspace_deformables
        if display is not None and display.model is self.model:
            points, radii, colors = display.particle_batch()
            self.log_points(
                self._qualify("/model/particles"), points, radii=radii, colors=colors, hidden=len(points) == 0
            )
        else:
            super()._log_particles(state)

    @override
    def _get_contact_shape_mask(self) -> wp.array[int] | None:
        """Filter contacts on device without transferring live contact indices to the GUI."""
        if self.contact_selection_only and self.gui is not None and self.gui.workspace_enabled:
            workspace = self.gui.workspace
            if workspace is not None:
                return workspace.contact_shape_mask(self.model)
        return None

    @override
    def _get_shape_framing_bounds(self, shapes: ViewerBase.ShapeInstances) -> tuple[np.ndarray, np.ndarray] | None:
        """Reuse prototype bounds in display units for scene and selection focus."""
        if shapes.geo_type == nt.GeoType.CAPSULE:
            # Capsules share one prototype across dimensions; per-instance scales
            # encode (radius, radius, half_height) along the local Z axis.
            scales = np.abs(shapes.scales.numpy()).reshape(-1, 3)
            radius = scales[:, 0]
            half_extent = np.column_stack((radius, scales[:, 1], radius + scales[:, 2])).astype(np.float32, copy=False)
            return -half_extent, half_extent
        mesh = self.objects.get(shapes.mesh)
        if not isinstance(mesh, MeshGL) or mesh._points is None or not len(mesh._points):
            return None
        # Prototypes are immutable between geometry rebuilds. Read each unique
        # mesh only on its first focus, including replacements after a notify.
        if getattr(mesh, "_framing_bounds_points", None) is not mesh._points:
            points = mesh._points.numpy()
            mesh._framing_local_bounds = (points.min(axis=0), points.max(axis=0))
            mesh._framing_bounds_points = mesh._points
        lower, upper = mesh._framing_local_bounds
        scale = shapes.scales.numpy()
        a, b = lower * scale, upper * scale
        return np.minimum(a, b), np.maximum(a, b)

    @override
    def _get_deformable_framing_points(
        self, layer: Layer, state: nt.State
    ) -> Iterator[tuple[np.ndarray, np.ndarray | float]]:
        """Frame GL's world-spaced particles and visibility-filtered surfaces."""
        display = layer._workspace_deformables
        if display is None or display.model is not layer.model:
            yield from super()._get_deformable_framing_points(layer, state)
            return
        if not (layer.show_triangles or layer.show_particles):
            return
        # These positions already include world offsets and the layer transform.
        points = display.points.numpy()
        if layer.show_triangles:
            for _, indices, _, opacity in display.groups:
                if opacity > 0.0:
                    yield points[indices.numpy().reshape(-1)], 0.0
        if layer.show_particles:
            radii = display.radii.numpy()
            visible = radii > 0.0
            yield points[visible], radii[visible, None]

    @override
    @_recorded("points")
    def log_points(
        self,
        name: str,
        points: wp.array[wp.vec3] | None,
        radii: wp.array[wp.float32] | float | None = None,
        colors: (wp.array[wp.vec3] | wp.array[wp.float32] | tuple[float, float, float] | list[float] | None) = None,
        hidden: bool = False,
    ):
        """
        Log a batch of points for rendering as spheres.

        Args:
            name: Unique name for the point batch.
            points: Array of point positions.
            radii: Array of point radius values.
            colors: Array of point colors.
            hidden: Whether the points are hidden.
        """
        # Route user-supplied names through the active layer (idempotent).
        name = self._qualify(name)

        if points is None:
            if name in self.objects:
                self.objects[name].hidden = True
            return

        # Instancers inherit their mesh's Warp device. Keep one prototype per
        # device so a CPU/CUDA model switch cannot feed device pointers to a
        # kernel launched on the previous device. Other layers retain theirs.
        point_mesh = self._point_meshes.get(str(self.device))
        if point_mesh is None:
            point_mesh = self._create_point_mesh()

        num_points = len(points)
        object_recreated = False
        if name not in self.objects:
            # Start with a reasonable default.
            initial_capacity = max(num_points, 256)
            self.objects[name] = MeshInstancerGL(
                initial_capacity,
                point_mesh,
                enable_cuda_interop=self._cuda_interop_enabled(self.CudaInterop.POINTS),
            )
            object_recreated = True
        elif num_points > self.objects[name].num_instances:
            old = self.objects[name]
            new_capacity = max(num_points, old.num_instances * 2)
            self.objects[name] = MeshInstancerGL(
                new_capacity,
                point_mesh,
                enable_cuda_interop=self._cuda_interop_enabled(self.CudaInterop.POINTS),
            )
            del old
            object_recreated = True

        if radii is None:
            radii = wp.full(num_points, 0.1, dtype=wp.float32, device=self.device)
        elif isinstance(radii, (int, float, np.integer, np.floating)):
            radii = wp.full(num_points, float(radii), dtype=wp.float32, device=self.device)

        # If a point object is first created/recreated and no colors are provided,
        # initialize to white to avoid uninitialized instance color buffers.
        if colors is None and object_recreated:
            colors = wp.full(num_points, wp.vec3(1.0, 1.0, 1.0), dtype=wp.vec3, device=self.device)

        self.objects[name].update_from_points(points, radii, colors)
        self.objects[name].hidden = hidden

    def _create_gaussian_mesh(self) -> MeshGL:
        """Create a very low-poly sphere mesh dedicated to Gaussian splat rendering."""
        mesh = nt.Mesh.create_sphere(1.0, num_latitudes=3, num_longitudes=4, compute_inertia=False)
        gaussian_mesh = MeshGL(
            len(mesh.vertices),
            len(mesh.indices),
            self.device,
            enable_cuda_interop=self._cuda_interop_enabled(self.CudaInterop.STATIC_MESH),
        )
        points = wp.array(mesh.vertices, dtype=wp.vec3, device=self.device)
        normals = wp.array(mesh.normals, dtype=wp.vec3, device=self.device)
        uvs = wp.array(mesh.uvs, dtype=wp.vec2, device=self.device)
        indices = wp.array(mesh.indices, dtype=wp.int32, device=self.device)
        gaussian_mesh.update(points, indices, normals, uvs)
        self._gaussian_meshes[str(self.device)] = gaussian_mesh
        return gaussian_mesh

    @override
    def log_gaussian(
        self,
        name: str,
        gaussian: nt.Gaussian,
        xform: wp.transformf | None = None,
        hidden: bool = False,
    ):
        """Log a :class:`newton.Gaussian` as a point cloud of spheres.

        Args:
            name: Unique path/name for the Gaussian point cloud.
            gaussian: The :class:`newton.Gaussian` asset to visualize.
            xform: Optional world-space transform applied to all splat centers.
            hidden: Whether the point cloud should be hidden.
        """
        # Route user-supplied names through the active layer (idempotent).
        name = self._qualify(name)

        if hidden:
            if name in self.objects:
                self.objects[name].hidden = True
            return

        gaussian_mesh = self._gaussian_meshes.get(str(self.device))
        if gaussian_mesh is None:
            gaussian_mesh = self._create_gaussian_mesh()

        gaussian_cache_key = (id(gaussian), gaussian.count)
        cache = self._gaussian_cache.get(name)
        if cache is not None and cache.get("gaussian_cache_key") != gaussian_cache_key:
            cache = None

        if cache is None:
            n = gaussian.count

            # Subsample large Gaussians to keep rendering interactive.
            max_pts = self.gaussians_max_points
            if n > max_pts:
                idx = np.linspace(0, n - 1, max_pts, dtype=np.intp)
                positions = np.ascontiguousarray(gaussian.positions[idx], dtype=np.float32)
                scales = gaussian.scales[idx]
                sh = gaussian.sh_coeffs[idx] if gaussian.sh_coeffs is not None else None
                n = max_pts
            else:
                idx = None
                positions = np.ascontiguousarray(gaussian.positions, dtype=np.float32)
                scales = gaussian.scales
                sh = gaussian.sh_coeffs

            radii = np.average(scales, axis=1).astype(np.float32)

            # Pre-build the VBO mat44 buffer: diagonal = radii, [15] = 1.0.
            vbo = np.zeros((n, 16), dtype=np.float32)
            vbo[:, 0] = radii
            vbo[:, 5] = radii
            vbo[:, 10] = radii
            vbo[:, 15] = 1.0

            if sh is not None and sh.shape[1] >= 3:
                colors = np.ascontiguousarray(gaussian_display_colors(sh, gaussian.sh_color_space))
            else:
                colors = np.ones((n, 3), dtype=np.float32)

            cache = {
                "gaussian_cache_key": gaussian_cache_key,
                "local_pos": positions,
                "vbo": vbo,
                "colors": colors,
                "colors_uploaded": False,
                "world_pos_buf": np.empty((n, 3), dtype=np.float32),
                "last_xform": None,
            }
            self._gaussian_cache[name] = cache

        n = len(cache["local_pos"])

        recreated = False
        if name not in self.objects:
            self.objects[name] = MeshInstancerGL(
                max(n, 256),
                gaussian_mesh,
            )
            self.objects[name].cast_shadow = False
            recreated = True
        elif n > self.objects[name].num_instances:
            old = self.objects[name]
            self.objects[name] = MeshInstancerGL(
                max(n, old.num_instances * 2),
                gaussian_mesh,
            )
            self.objects[name].cast_shadow = False
            del old
            recreated = True

        instancer = self.objects[name]
        instancer.active_instances = n
        instancer.hidden = False

        # Fast-path: skip VBO update when the transform has not changed.
        xform_key: tuple | None = None
        if xform is not None:
            xform_key = (
                float(xform.p[0]),
                float(xform.p[1]),
                float(xform.p[2]),
                float(xform.q[0]),
                float(xform.q[1]),
                float(xform.q[2]),
                float(xform.q[3]),
            )
        if not recreated and cache["last_xform"] == xform_key:
            return
        cache["last_xform"] = xform_key

        # Transform local positions to world space (pure numpy, no GPU round-trip).
        vbo = cache["vbo"]
        if xform is not None:
            qx, qy, qz, qw = xform_key[3], xform_key[4], xform_key[5], xform_key[6]
            R = np.array(
                [
                    [1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qw * qz), 2.0 * (qx * qz + qw * qy)],
                    [2.0 * (qx * qy + qw * qz), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qw * qx)],
                    [2.0 * (qx * qz - qw * qy), 2.0 * (qy * qz + qw * qx), 1.0 - 2.0 * (qx * qx + qy * qy)],
                ],
                dtype=np.float32,
            )
            t = np.array(xform_key[:3], dtype=np.float32)
            wp_buf = cache["world_pos_buf"]
            np.dot(cache["local_pos"], R.T, out=wp_buf)
            wp_buf += t
            vbo[:, 12:15] = wp_buf
        else:
            vbo[:, 12:15] = cache["local_pos"]

        # Upload transforms directly to GL.
        gl = RendererGL.gl
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, instancer.instance_transform_buffer)
        gl.glBufferSubData(gl.GL_ARRAY_BUFFER, 0, n * 64, vbo.ctypes.data)

        if recreated or not cache["colors_uploaded"]:
            gl.glBindBuffer(gl.GL_ARRAY_BUFFER, instancer.instance_color_buffer)
            gl.glBufferSubData(gl.GL_ARRAY_BUFFER, 0, n * 12, cache["colors"].ctypes.data)
            cache["colors_uploaded"] = True

    @override
    def log_array(self, name: str, array: wp.array[Any] | np.ndarray | None):
        """
        Log a numeric array as a live heatmap.

        Scalars appear as a single cell, 1-D arrays as a single row, and
        2-D arrays as a grid. Higher-dimensional arrays are not supported.

        Args:
            name: Unique path/name for the array signal.
            array: Array data to visualize, or ``None`` to remove a previously
                logged array.
        """
        self._plot_logger.log_array(self._qualify(name), array)

    @override
    def log_image(self, name: str, image: wp.array[Any] | np.ndarray, *, fullscreen: bool = False) -> None:
        """See :meth:`~newton.viewer.ViewerBase.log_image`."""
        # Route user-supplied names through the active layer (idempotent)
        # so two layers logging the same image name don't stomp each other.
        self._image_logger.log(self._qualify(name), image, fullscreen=fullscreen)

    @override
    def log_scalar(
        self,
        name: str,
        value: int | float | bool | np.number,
        *,
        clear: bool = False,
        smoothing: int = 1,
    ):
        """
        Log a scalar value as a live time-series plot.

        Each unique *name* creates a separate line plot displayed in an
        auto-generated "Plots" window.  Values are stored in a rolling
        buffer of the last ``plot_history_size`` samples.

        Args:
            name: Unique path/name for the scalar signal.
            value: Scalar value to record.
            clear: If ``True``, discard previously recorded samples for
                *name* before logging the new value.
            smoothing: Number of raw samples to average before committing
                a point to the plot history.  Defaults to ``1`` (no smoothing).
        """
        self._plot_logger.log_scalar(self._qualify(name), value, clear=clear, smoothing=smoothing)

    def _prepare_shape_transforms(self, state: nt.State) -> None:
        """Prepare CUDA draw buffers, capturing only storage reused across frames."""
        inputs = [
            self.model.shape_transform,
            self.model.shape_body,
            state.body_q,
            self.model.shape_scale,
            self.model.shape_type,
            self.model.shape_world,
            self.world_offsets,
            self.layer.xform,
            self._packed_write_indices,
            self.model.shape_opacity,
            self.model_shape_opacity,
            self._shape_opacity_update_flags,
            1,
        ]
        color_inputs = [
            self.model.shape_color,
            self._slot_to_shape_wp,
            self.model_shape_color,
            self._shape_opacity_update_flags,
        ]
        # Captures are specific to array storage and layer transforms, including
        # double-buffered states. Retain inputs for graph lifetime and bound the
        # cache when scrubbing history or replacing model arrays.
        key = tuple(
            (value.ptr, value.shape, value.dtype)
            if isinstance(value, wp.array)
            else value
            if value is None or isinstance(value, (bool, int, float))
            else tuple(value)
            for value in inputs + color_inputs
        )
        previous = self._shape_prepare_graphs.pop(key, None)
        graph = previous[0] if previous is not None else None
        if graph is None:
            # Differentiable simulations can log a fresh State every frame.
            # A first encounter runs directly; capture only after buffer reuse.
            # Retaining inputs also prevents recycled pointers from looking
            # like a second encounter. Evict the least recently used entry.
            if previous is not None:
                wp.load_module(module=__name__, device=self.device)
            context = (
                wp.ScopedCapture(device=self.device, force_module_load=False) if previous is not None else nullcontext()
            )
            with context as capture:
                self._shape_opacity_update_flags.zero_()
                wp.launch(
                    _update_shape_colors,
                    dim=len(self.model_shape_color),
                    inputs=color_inputs,
                    device=self.device,
                    record_tape=False,
                )
                wp.launch(
                    _compute_shape_vbo_xforms,
                    dim=self.model.shape_count,
                    inputs=inputs,
                    outputs=[self._packed_world_xforms, self._packed_vbo_xforms],
                    device=self.device,
                    record_tape=False,
                )
                wp.copy(self._packed_vbo_xforms_host, self._packed_vbo_xforms)
                wp.copy(self._shape_opacity_update_flags_host, self._shape_opacity_update_flags)
            graph = capture.graph if capture is not None else None
        if len(self._shape_prepare_graphs) >= 4:
            del self._shape_prepare_graphs[next(iter(self._shape_prepare_graphs))]
        self._shape_prepare_graphs[key] = graph, inputs, color_inputs
        if graph is not None:
            wp.capture_launch(graph)
        wp.synchronize_stream(wp.get_stream(self.device))

    @override
    @_recorded("state")
    def log_state(self, state: nt.State):
        """
        Log the current simulation state for rendering.

        For shape instances on CUDA, the batched path computes transforms and
        copies them to shared pinned memory. Opacity dirty tracking also copies
        small change flags and conditionally uploads changed appearance data.
        Everything else (capsules, SDF, particles, joints, …) uses the standard path.

        Args:
            state: Current simulation state for all rendered bodies/shapes.
        """
        self._last_state = state

        if self.model is None:
            return

        use_packed_cuda = (
            self._packed_vbo_xforms is not None
            and self.device.is_cuda
            and self.model.shape_opacity is not None
            and self.model_shape_opacity is not None
            and self._shape_opacity_update_flags is not None
            and self._shape_opacity_update_flags_host is not None
        )
        if not use_packed_cuda:
            self._sync_shape_colors_from_model()

        if self.model_changed:
            if self._shape_batches_have_transparency:
                if self._shape_opacity_groups_changed():
                    self._rebuild_shape_batches_for_opacity_groups()
                    return self.log_state(state)
                self._sync_shape_opacities_from_model()
        elif not use_packed_cuda:
            if self._shape_opacity_groups_changed():
                self._rebuild_shape_batches_for_opacity_groups()
                return self.log_state(state)
            self._sync_shape_opacities_from_model()

        if use_packed_cuda:
            self._prepare_shape_transforms(state)
            opacity_flags = self._shape_opacity_update_flags_host.numpy()
            if int(opacity_flags[1]) != 0:
                self._rebuild_shape_batches_for_opacity_groups()
                return self.log_state(state)
            if int(opacity_flags[0]) != 0:
                self._sync_shape_opacities_from_model()
            if int(opacity_flags[2]) != 0:
                for shapes in self._shape_instances.values():
                    shapes.colors_changed = True

            # ---- Upload pinned host slices to GL per instancer ----
            host_np = self._packed_vbo_xforms_host.numpy()

            layer_hidden = self._layer_force_hidden()
            for _key, shapes, offset, count in self._packed_groups:
                visible = (
                    self._should_show_shape(shapes.flags, shapes.static, shapes.geo_type)
                    and not layer_hidden
                    and count > 0
                )
                colors = shapes.colors if self.model_changed or shapes.colors_changed else None
                opacities = (
                    shapes.opacities
                    if shapes.transparent and (self.model_changed or shapes.opacities_changed)
                    else None
                )
                materials = shapes.materials if self.model_changed else None

                instancer = self.objects.get(shapes.name)
                if instancer is not None:
                    instancer.hidden = not visible
                    instancer.update_from_pinned(
                        host_np[offset : offset + count],
                        count,
                        colors,
                        materials,
                        opacities,
                    )

                shapes.colors_changed = False
                shapes.opacities_changed = False

            # ---- Gaussians and non-shape rendering use standard synchronous paths ----
            self._log_gaussian_shapes(state)
            self._log_non_shape_state(state)
            self.model_changed = False
        else:
            # Fallback for CPU or when no packed data is available
            super().log_state(state)

        self._render_picking_line(state)

    def _render_picking_line(self, state):
        """
        Render a line from the mouse cursor to the actual picked point on the geometry.

        Args:
            state: The current simulation state.
        """
        if not self.picking_enabled or self.picking is None or not self.picking.is_picking():
            # Clear the picking line if not picking
            self.log_lines("picking_line", None, None, None)
            return

        pick_body_idx = self.picking.pick_body
        # Get the pick target and current picked point on geometry (in physics space)
        pick_target = self.picking.pick_target
        picked_point = self.picking.pick_point

        # Apply world offset to convert from physics space to visual space
        if self.world_offsets is not None and self.world_offsets.shape[0] > 0:
            if self.model.body_world is not None:
                body_world_idx = self.model.body_world.numpy()[pick_body_idx]
                if body_world_idx >= 0 and body_world_idx < self.world_offsets.shape[0]:
                    world_offset = wp.vec3(*self.world_offsets.numpy()[body_world_idx])
                    pick_target = pick_target + world_offset
                    picked_point = picked_point + world_offset

        # Create line data
        starts = wp.array(
            [wp.vec3(picked_point[0], picked_point[1], picked_point[2])], dtype=wp.vec3, device=self.device
        )
        ends = wp.array([wp.vec3(pick_target[0], pick_target[1], pick_target[2])], dtype=wp.vec3, device=self.device)
        colors = wp.array([wp.vec3(0.0, 1.0, 1.0)], dtype=wp.vec3, device=self.device)

        # Render the line
        self.log_lines("picking_line", starts, ends, colors, hidden=False)

    @override
    def begin_frame(self, time: float):
        """
        Begin a new frame (calls parent implementation).

        With history recording enabled in the inspection workspace, the State,
        contacts, points, and lines logged until :meth:`end_frame` are recorded
        for this time. While the timeline replays history, those logging calls
        display the recorded frame instead of their arguments.

        Args:
            time: Current simulation time [s].
        """
        super().begin_frame(time)
        self._gizmo_log = {}
        if self._history is not None:
            self._history.begin_frame(time)

    @override
    @_recorded("contacts")
    def log_contacts(
        self,
        contacts: nt.Contacts,
        state: nt.State,
        *,
        observables: nt.solvers.SolverBase.Observables | None = None,
    ):
        """Render contact visualizations; see :meth:`ViewerBase.log_contacts`.

        While the timeline replays history, the recorded contacts, contact
        State, and solver observables of that frame are displayed instead.
        """
        super().log_contacts(contacts, state, observables=observables)

    @override
    @_recorded("observables")
    def log_observables(self, observables: nt.solvers.SolverBase.Observables | None) -> None:
        """Log solver observables for inspection; see :meth:`ViewerBase.log_observables`.

        While the timeline replays history, the recorded solver observables of
        that frame are displayed instead.
        """
        super().log_observables(observables)

    @override
    def end_frame(self):
        """
        Finish rendering the current frame and process window events.

        This method first updates the renderer which will poll and process
        window events.  It is possible that the user closes the window during
        this event processing step, which would invalidate the underlying
        OpenGL context.  Trying to issue GL calls after the context has been
        destroyed results in a crash (access violation).  Therefore we check
        whether an exit was requested and early-out before touching GL if so.
        """
        if self._history is not None:
            self._history.end_frame()
        self._update()
        self._frame_count += 1

    @override
    def apply_forces(self, state: nt.State):
        """
        Apply viewer-driven forces (picking, wind) to the model.

        Args:
            state: The current simulation state.
        """
        if self.picking_enabled and self.picking is not None:
            self.picking.apply_force(state)

        if self.wind is not None:
            self.wind._apply_wind_force(state)

    def _update(self):
        """
        Internal update: process events, update camera, wind, render scene and UI.
        """
        self.renderer.update()

        # Integrate camera motion with viewer-owned timing
        now = time.perf_counter()
        dt = max(0.0, min(0.1, now - self._last_time))
        self._last_time = now
        self._update_camera(dt)

        if self.wind is not None:
            self.wind.update(dt)

        fullscreen_name = self._image_logger.pop_fullscreen()

        # If the window was closed during event processing, skip rendering
        if self.renderer.has_exit():
            return

        if self.gui:
            self.gui.prepare_frame()
            if self.gui.workspace_enabled and self.gui.workspace is not None:
                self.gui.workspace.viewport_controls.sync()
        if not self.show_ui or self.gui is None or not getattr(self.gui, "workspace_enabled", False):
            self.renderer._workspace_rect = None
            self.renderer._selection_instances = ()
            self.renderer._joint_triangles = None
            self.camera.width = self.renderer._screen_width
            self.camera.height = self.renderer._screen_height
        if self.gui and self.gui._frame_camera_pending and self._last_state is not None:
            self.gui._frame_camera_pending = False
            # A scene that set its own camera after the previous one was cleared keeps it.
            if self._camera_revision == self._scene_camera_revision:
                self.gui.frame_camera_on_model(selection=False)
        if self.renderer.has_exit():
            return

        if self.gui:
            self.gui.update_camera_follow(self.renderer.is_key_down)

        workspace = getattr(self.gui, "workspace", None)
        viewport_visible = not self.show_ui or workspace is None or workspace.dockspace.viewport_visible
        if not viewport_visible:
            # Inactive viewport tabs do not need scene or shadow rasterization.
            self.renderer.render_texture(None)
        elif self.is_rendering_paused():
            frame = self._displayed_frame
            self.renderer.render_texture(frame.texture, frame.width, frame.height, flip_y=False)
        elif fullscreen_name is not None:
            texture = self._image_logger.get_texture(fullscreen_name, fullscreen=True)
            self.renderer.render_texture(*(texture or (None, 0, 0)))
            self._has_rendered_frame = texture is not None
        else:
            self.renderer.render(self.camera, self.objects, self.lines, self.wireframe_shapes, self.arrows)
            self._has_rendered_frame = True
        self._scene_rendered = viewport_visible and not self.is_rendering_paused() and fullscreen_name is None

        if viewport_visible and not self.is_rendering_paused():
            if self._has_rendered_frame:
                x, y, width, height = self.renderer._get_scene_viewport()
                self._displayed_frame.store(self.renderer._frame_texture, width, height, source_x=x, source_y=y)
            else:
                self._displayed_frame.clear()

        if self.gui:
            self.gui.render_prepared_frame()

        self.renderer.present()

    @override
    def set_rendering_paused(self, paused: bool) -> None:
        """See :meth:`newton.viewer.ViewerBase.set_rendering_paused`."""
        if bool(paused) == self.is_rendering_paused():
            return
        self._rendering_paused = bool(paused)
        if paused:
            if self.picking is not None:
                self.picking.release()
            if self.gui is not None:
                self.gui.on_rendering_paused()

    @override
    def _render_scene_at_window_size(self) -> None:
        """Render the scene into the whole frame target with the window's aspect ratio."""
        renderer, camera = self.renderer, self.camera
        rect, size = renderer._workspace_rect, (camera.width, camera.height)
        renderer._workspace_rect = None
        camera.width, camera.height = renderer._screen_width, renderer._screen_height
        try:
            renderer.render(camera, self.objects, self.lines, self.wireframe_shapes, self.arrows)
        finally:
            renderer._workspace_rect = rect
            camera.width, camera.height = size

    def get_frame(
        self,
        *,
        output: wp.array3d[wp.uint8] | None = None,
        render_ui: bool = False,
    ) -> wp.array3d[wp.uint8]:
        """
        Retrieve the last rendered frame.

        This method uses OpenGL Pixel Buffer Objects (PBO). CUDA viewers use
        CUDA-OpenGL interoperability, while CPU viewers read the PBO into host
        memory.

        Args:
            output:
                Optional pre-allocated Warp array with shape `(height, width, 3)`
                and dtype `wp.uint8`. If `None`, a new array will be created.
            render_ui: Whether to render the UI. If False, the scene fills the
                whole frame even when the inspection workspace shows it in a
                docked viewport; ViewerGL then renders the scene once more at
                window size for the capture. If True, the frame shows the
                window as displayed, with the scene inside the docked viewport.

        Returns:
            wp.array: RGB image data on the viewer device with shape
                `(height, width, 3)` and dtype `wp.uint8`. Origin is top-left
                (OpenGL's bottom-left is flipped).
                If supplied, returns ``output``.

        Raises:
            RuntimeError: Rendering is paused before an image has been displayed.
        """
        if self.is_rendering_paused() and not self._has_rendered_frame:
            raise RuntimeError("Frame capture requires at least one displayed frame")

        gl = RendererGL.gl
        w, h = self.renderer._screen_width, self.renderer._screen_height
        # The workspace rasterizes the scene only inside its docked viewport.
        # Scene-only captures keep the window's framing, as with the legacy GUI.
        full_window = not render_ui and self.renderer._workspace_rect is not None and self._scene_rendered
        if full_window:
            self._render_scene_at_window_size()

        # Lazy initialization of PBO (Pixel Buffer Object).
        if self._pbo is None:
            pbo_id = (gl.GLuint * 1)()
            gl.glGenBuffers(1, pbo_id)
            self._pbo = pbo_id[0]

            # Allocate PBO storage.
            gl.glBindBuffer(gl.GL_PIXEL_PACK_BUFFER, self._pbo)
            gl.glBufferData(gl.GL_PIXEL_PACK_BUFFER, gl.GLsizeiptr(w * h * 3), None, gl.GL_STREAM_READ)
            gl.glBindBuffer(gl.GL_PIXEL_PACK_BUFFER, 0)

            if self.device.is_cuda:
                self._wp_pbo = wp.RegisteredGLBuffer(
                    gl_buffer_id=int(self._pbo),
                    device=self.device,
                    flags=wp.RegisteredGLBuffer.READ_ONLY,
                )

            # Set alignment once.
            gl.glPixelStorei(gl.GL_PACK_ALIGNMENT, 1)

        # UI documents sample the scene texture. Capture into a separate target
        # to avoid reading and writing that texture in the same draw call.
        assert self.renderer._frame_fbo is not None
        if render_ui and self.gui and (self.show_ui or self.gui._loading_splash_active):
            capture = self._ui_capture_frame
            capture.store(self.renderer._frame_texture, w, h)
            gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, capture._fbo)
            gl.glFramebufferTexture2D(gl.GL_FRAMEBUFFER, gl.GL_COLOR_ATTACHMENT0, gl.GL_TEXTURE_2D, capture.texture, 0)
            # Reuse the displayed UI commands; capturing must not run actions twice.
            self.gui.ui.render()
        else:
            gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self.renderer._frame_fbo)
        gl.glBindBuffer(gl.GL_PIXEL_PACK_BUFFER, self._pbo)

        gl.glReadPixels(0, 0, w, h, gl.GL_RGB, gl.GL_UNSIGNED_BYTE, ctypes.c_void_p(0))

        if not self.device.is_cuda:
            shape = (w * h * 3,)
            if self._pbo_host_buffer is None or self._pbo_host_buffer.shape != shape:
                self._pbo_host_buffer = wp.empty(shape=shape, dtype=wp.uint8, device=self.device)
            gl.glGetBufferSubData(
                gl.GL_PIXEL_PACK_BUFFER,
                0,
                w * h * 3,
                self._pbo_host_buffer.ptr,
            )

        gl.glBindBuffer(gl.GL_PIXEL_PACK_BUFFER, 0)
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, 0)
        if full_window:
            # The docked viewport and UI captures sample this texture.
            self.renderer.render(self.camera, self.objects, self.lines, self.wireframe_shapes, self.arrows)

        if self.device.is_cuda:
            assert self._wp_pbo is not None
            buf = self._wp_pbo.map(dtype=wp.uint8, shape=(w * h * 3,))
        else:
            assert self._pbo_host_buffer is not None
            buf = self._pbo_host_buffer

        if output is None:
            output = wp.empty(
                shape=(h, w, 3),
                dtype=wp.uint8,  # pyright: ignore[reportArgumentType]
                device=self.device,
            )

        if output.shape != (h, w, 3):
            raise ValueError(f"Shape of `output` must be ({h}, {w}, 3), got {output.shape}")

        # Launch the RGB kernel.
        wp.launch(
            copy_rgb_frame_uint8,
            dim=(w, h),
            inputs=[buf, w, h],
            outputs=[output],
            device=self.device,
        )

        if self.device.is_cuda:
            assert self._wp_pbo is not None
            self._wp_pbo.unmap()

        return output

    @override
    def is_running(self) -> bool:
        """
        Check if the viewer is still running.

        In headless mode the viewer stops once ``num_frames`` is reached. In
        windowed mode it keeps running until the user closes the window,
        ignoring ``num_frames`` so the window does not disappear unexpectedly.

        Returns:
            bool: True if the viewer should keep rendering, False otherwise.
        """
        if self.renderer.has_exit():
            return False
        if self._headless and self.num_frames is not None:
            return self._frame_count < self.num_frames
        return True

    @override
    def is_paused(self) -> bool:
        """
        Check if the simulation is paused.

        Returns:
            bool: True if paused, False otherwise.
        """
        return self._paused

    @override
    def should_step(self) -> bool:
        """
        Return True if the loop should advance one step.

        Consumes a pending single-step request, so call exactly once per frame.
        While the inspection timeline replays recorded history, the step advances
        playback instead and this returns False; stepping resumes once playback
        reaches the newest recorded frame.
        """
        if self._paused and not self._step_requested:
            return False
        self._step_requested = False
        history = self._history
        if history is not None and history.replaying:
            history.advance(1 if not self._paused else 1 / history.playback_speed)
            return False
        return True

    @override
    def is_step_requested(self) -> bool:
        """Report whether a single-step request is pending without consuming it.

        Does not clear the request or advance history playback. Combine with
        :meth:`is_replaying_history`, or call :meth:`is_live_step_requested`,
        to distinguish a pending live single-step from history playback.

        Returns:
            bool: True when a single-step request is pending.
        """
        return bool(self._step_requested)

    @override
    def is_replaying_history(self) -> bool:
        """Report whether the inspection timeline is replaying recorded history.

        Returns:
            bool: True while recorded history playback is active.
        """
        return self._history is not None and self._history.replaying

    @override
    def clear_history(self) -> None:
        """Discard recorded inspection history frames and return to the live frame."""
        if self._history is not None:
            self._history.clear()

    def set_control_editing_policy(self, policy: bool | Callable[[], bool] | None) -> None:
        """Set whether solver Control inputs may be edited in the inspection workspace.

        By default (``None``), Control inputs are editable on the live frame
        and read-only while replaying recorded history. Passing ``False`` keeps
        Control inputs read-only in the UI; passing a zero-argument callable
        evaluates it on each check. Editing is always disabled during
        historical replay regardless of the policy.

        Args:
            policy: ``True`` or ``None`` to allow live editing, ``False`` to
                keep Control inputs read-only, or a callable returning whether
                live editing is currently allowed.
        """
        if policy is not None and not isinstance(policy, bool) and not callable(policy):
            raise TypeError("policy must be a bool, a callable returning bool, or None")
        self._control_editing_policy = policy

    def configure_example_browser(
        self,
        tree: dict[str, list[tuple[str, str]]],
        callback: Callable[[str], None],
        current: str | None = _KEEP_CURRENT,
    ) -> None:
        """List examples or host programs in the GUI browser.

        Args:
            tree: Entry names and identifiers grouped by category.
            callback: Function called with the selected identifier when the
                user chooses an entry in the UI.
            current: Optional identifier to highlight as active without
                invoking ``callback``. Omitting it keeps the current
                highlight; passing ``None`` clears it.
        """
        if self.gui is not None:
            self.gui.configure_example_browser(tree, callback, current=current)

    def _configure_example_browser(
        self,
        tree: dict[str, list[tuple[str, str]]],
        callback: Callable[[str], None],
        current: str | None = _KEEP_CURRENT,
    ) -> None:
        """List Newton examples in the GUI for the example runner."""
        self.configure_example_browser(tree, callback, current=current)

    def set_reset_callback(self, callback: Callable[[], None] | None) -> None:
        """Register a callback invoked when the user clicks the Reset button.

        Args:
            callback: Called with no arguments on reset, or ``None`` to remove.
        """
        self._reset_callback = callback

    @override
    def close(self):
        """
        Close the viewer and clean up resources.
        """
        self._plot_logger.clear()
        self._displayed_frame.clear()
        self._ui_capture_frame.clear()
        self._invalidate_pbo()
        if getattr(self, "gui", None) is not None:
            self.gui.close_console()
        workspace = getattr(getattr(self, "gui", None), "workspace", None)
        if workspace is not None:
            workspace.detach()
        if self._image_logger is not None:
            self._image_logger.clear()
        self._destroy_render_geometry()
        if self.gui is not None:
            # GUI textures must be released before their GL context is closed.
            self.renderer._make_current()
            self.gui.ui.shutdown()
        self.renderer.close()

    @property
    def vsync(self) -> bool:
        """
        Get the current vsync state.

        Returns:
            bool: True if vsync is enabled, False otherwise.
        """
        return self.renderer.get_vsync()

    @vsync.setter
    def vsync(self, enabled: bool):
        """
        Set the vsync state.

        Args:
            enabled: Enable or disable vsync.
        """
        self.renderer.set_vsync(enabled)

    @override
    def is_key_down(self, key: str | int) -> bool:
        """
        Check if a key is currently pressed.

        Args:
            key: Either a string representing a character/key name, or an int
                 representing a pyglet key constant.

                 String examples: 'w', 'a', 's', 'd', 'space', 'escape', 'enter'
                 Int examples: pyglet.window.key.W, pyglet.window.key.SPACE

        Returns:
            bool: True if the key is currently pressed, False otherwise.
        """
        try:
            import pyglet
        except Exception:
            return False

        if isinstance(key, str):
            # Convert string to pyglet key constant
            key = key.lower()

            # Handle single characters
            if len(key) == 1 and key.isalpha():
                key_code = getattr(pyglet.window.key, key.upper(), None)
            elif len(key) == 1 and key.isdigit():
                key_code = getattr(pyglet.window.key, f"_{key}", None)
            else:
                # Handle special key names
                special_keys = {
                    "space": pyglet.window.key.SPACE,
                    "escape": pyglet.window.key.ESCAPE,
                    "esc": pyglet.window.key.ESCAPE,
                    "enter": pyglet.window.key.ENTER,
                    "return": pyglet.window.key.ENTER,
                    "tab": pyglet.window.key.TAB,
                    "shift": pyglet.window.key.LSHIFT,
                    "ctrl": pyglet.window.key.LCTRL,
                    "alt": pyglet.window.key.LALT,
                    "up": pyglet.window.key.UP,
                    "down": pyglet.window.key.DOWN,
                    "left": pyglet.window.key.LEFT,
                    "right": pyglet.window.key.RIGHT,
                    "backspace": pyglet.window.key.BACKSPACE,
                    "delete": pyglet.window.key.DELETE,
                }
                key_code = special_keys.get(key, None)

            if key_code is None:
                return False
        else:
            # Assume it's already a pyglet key constant
            key_code = key

        return self.renderer.is_key_down(key_code)

    def _is_ctrl_down(self) -> bool:
        """Return True when either Ctrl key is currently held."""
        try:
            import pyglet

            return self.renderer.is_key_down(pyglet.window.key.LCTRL) or self.renderer.is_key_down(
                pyglet.window.key.RCTRL
            )
        except Exception:
            return False

    # events

    def on_mouse_scroll(self, x: float, y: float, scroll_x: float, scroll_y: float):
        """
        Handle mouse scroll for dolly and FOV adjustment.

        Args:
            x: Mouse X position in window coordinates.
            y: Mouse Y position in window coordinates.
            scroll_x: Horizontal scroll delta.
            scroll_y: Vertical scroll delta.
        """
        # With ImGui, mouse input is routed during prepare_frame() so the
        # camera and gizmos see the same processed events and hover state.
        if self.gui and not self.gui.is_available:
            self.gui.handle_mouse_scroll(scroll_y, is_ctrl_down=self._is_ctrl_down())

    def _to_framebuffer_coords(self, x: float, y: float) -> tuple[float, float]:
        """Convert window coordinates to framebuffer coordinates."""
        fb_w, fb_h = self.renderer.window.get_framebuffer_size()
        win_w, win_h = self.renderer.window.get_size()
        if win_w <= 0 or win_h <= 0:
            return float(x), float(y)
        scale_x = fb_w / win_w
        scale_y = fb_h / win_h
        return float(x) * scale_x, float(y) * scale_y

    def on_mouse_press(self, x: float, y: float, button: int, modifiers: int):
        """
        Handle mouse press events (object picking).

        Args:
            x: Mouse X position in window coordinates.
            y: Mouse Y position in window coordinates.
            button: Mouse button pressed.
            modifiers: Modifier keys.
        """
        if self.gui and not self.gui.is_available:
            self.gui.handle_mouse_press(x, y, button, self._to_framebuffer_coords)

    def on_mouse_release(self, x: float, y: float, button: int, modifiers: int):
        """
        Handle mouse release events to stop dragging.

        Args:
            x: Mouse X position in window coordinates.
            y: Mouse Y position in window coordinates.
            button: Mouse button released.
            modifiers: Modifier keys.
        """
        if self.gui and not self.gui.is_available:
            self.gui.handle_mouse_release(x, y, button)

    def on_mouse_drag(
        self,
        x: float,
        y: float,
        dx: float,
        dy: float,
        buttons: int,
        modifiers: int,
    ):
        """
        Handle mouse drag events for camera and picking.

        Args:
            x: Mouse X position in window coordinates.
            y: Mouse Y position in window coordinates.
            dx: Mouse delta along X since previous event.
            dy: Mouse delta along Y since previous event.
            buttons: Mouse buttons pressed.
            modifiers: Modifier keys.
        """
        if self.gui and not self.gui.is_available:
            self.gui.handle_mouse_drag(x, y, dx, dy, buttons, self._to_framebuffer_coords, modifiers)

    def on_mouse_motion(self, x: float, y: float, dx: float, dy: float):
        """
        Handle mouse motion events (not used).

        Args:
            x: Mouse X position in window coordinates.
            y: Mouse Y position in window coordinates.
            dx: Mouse delta along X since previous event.
            dy: Mouse delta along Y since previous event.
        """
        pass

    def on_key_press(self, symbol: int, modifiers: int):
        """
        Handle key press events for UI and simulation control.

        Args:
            symbol: Key symbol.
            modifiers: Modifier keys.
        """
        if self.gui:
            self.gui.handle_key_press(symbol, close_fn=self.renderer.close, modifiers=modifiers)

    def on_key_release(self, symbol: int, modifiers: int):
        """
        Release momentary camera controls.

        Args:
            symbol: Released key code.
            modifiers: Active modifier bitmask for this event.
        """
        if self.gui:
            self.gui.handle_key_release(symbol)

    def _update_camera(self, dt: float):
        """
        Update the camera position and orientation based on user input.

        Args:
            dt: Time delta since last update.
        """
        if self.gui:
            self.gui.update_camera_from_keys(dt, self.renderer.is_key_down)

    def on_resize(self, width: int, height: int):
        """
        Handle window resize events.

        Args:
            width: New window width.
            height: New window height.
        """
        fb_w, fb_h = self.renderer._screen_width, self.renderer._screen_height
        self.camera.update_screen_size(fb_w, fb_h)
        self._invalidate_pbo()

        if self.ui:
            self.ui.resize(width, height)

        self._refresh_dpi_state()

    def _on_window_scale(self, scale: float, dpi: int) -> None:
        """Refresh DPI-dependent layout when pyglet reports a display change.

        pyglet dispatches ``on_scale`` whenever the window crosses to a display
        with a different ``backingScaleFactor`` / DPI. The window size need not
        change, so ``on_resize`` isn't always fired.
        """
        self._refresh_dpi_state(dpi_scale=scale)

    def _refresh_dpi_state(self, dpi_scale: float | None = None) -> None:
        """Propagate the current DPI to all DPI-dependent layout state.

        ``dpi_scale`` is the raw pyglet ``on_scale`` value when available. We
        resolve it against the current framebuffer/window ratio before handing
        it to the UI.
        """
        resolved_scale = self._resolve_dpi_scale(dpi_scale)
        if self.ui is not None and self.ui.is_available:
            self.ui.refresh_dpi(resolved_scale)

    def _resolve_dpi_scale(self, dpi_scale: float | None = None) -> float:
        """Return one DPI scale resolved from event and window signals."""
        scale = self._coerce_dpi_scale(dpi_scale) if dpi_scale is not None else 1.0
        try:
            scale = max(scale, self._coerce_dpi_scale(self.renderer.window.scale))
        except AttributeError:
            pass

        try:
            get_size = self.renderer.window.get_size
            get_framebuffer_size = self.renderer.window.get_framebuffer_size
        except AttributeError:
            return max(1.0, scale)

        ww, wh = get_size()
        fw, fh = get_framebuffer_size()
        if ww > 0 and wh > 0:
            scale = max(scale, fw / ww, fh / wh)
        return max(1.0, scale)

    @staticmethod
    def _coerce_dpi_scale(value: float) -> float:
        try:
            return max(1.0, float(value))
        except (TypeError, ValueError):
            return 1.0

    def _ui_populate_rendering_panel(self, imgui):
        """Render GL-specific items inside the Rendering Options panel section."""
        if not self.gui or not self.gui.workspace_enabled:
            for name, label in (("draw_sky", "Sky"), ("draw_shadows", "Shadows"), ("draw_wireframe", "Wireframe")):
                self._edit_display_option(self.renderer, name, imgui.checkbox, label)

        def _edit_color3(label: str, color: tuple[float, float, float]) -> tuple[bool, tuple[float, float, float]]:
            changed, updated_color = imgui.color_edit3(label, imgui.ImVec4(*color, 1.0))
            return changed, (updated_color.x, updated_color.y, updated_color.z)

        # Light color
        self._edit_display_option(self.renderer, "_light_color", _edit_color3, "Light Color")
        # Sky color
        self._edit_display_option(self.renderer, "sky_upper", _edit_color3, "Sky Color")
        # Ground color
        self._edit_display_option(self.renderer, "sky_lower", _edit_color3, "Ground Color")

    def _ui_populate_layers_panel(self, imgui):
        """Top-level Layers panel — toggle visibility of overlaid solvers/models.

        Only shown when more than just the default layer has been
        registered (i.e., the user opted in via viewer.activate()).
        """
        user_layers = [lyr for lid, lyr in self._layers.items() if lid != _DEFAULT_LAYER_ID]
        if not user_layers:
            return
        imgui.set_next_item_open(True, imgui.Cond_.appearing)
        if imgui.collapsing_header("Layers"):
            imgui.separator()
            for lyr in user_layers:
                changed, new_visible = imgui.checkbox(f"Show '{lyr.layer_id}'", lyr.visible)
                if changed:
                    self.set_layer_visible(lyr.layer_id, new_visible)
