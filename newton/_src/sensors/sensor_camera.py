# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
import os
import re
import warnings
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import warp as wp

from ..core.types import Devicelike
from ..exceptions import NewtonDeprecationWarning
from ..geometry.deformable_visual import DeformableVisuals
from ..geometry.flags import ShapeFlags
from ..render import Utils
from ..render.camera_utils import model_camera_pinhole
from ..render.types import (
    AntiAliasing,
    ClearData,
    DeformableSurfaceMode,
    GaussianRenderMode,
    RenderConfig,
    RenderOrder,
    TextureProjectionMode,
    WorldRenderFlag,
)
from ..sim.camera import CameraLensType
from ..utils.selection import match_labels

if TYPE_CHECKING:
    from ..sim.model import Model
    from ..sim.state import State

# Lens value of site views, which have no intrinsics and always render rays given to the sensor.
_SITE_LENS = -1

# Enable NVTX ranges / timing around SensorCamera.update() when NEWTON_PROFILE is set.
PROFILE_ENABLED = os.environ.get("NEWTON_PROFILE", "0") != "0"


@wp.kernel(enable_backward=False)
def _compute_view_transforms_kernel(
    view_frame: wp.array[wp.int32],
    frame_body: wp.array[wp.int32],
    frame_transform: wp.array[wp.transformf],
    body_q: wp.array[wp.transformf],
    out_transforms: wp.array[wp.transformf],
):
    view = wp.tid()
    frame = view_frame[view]
    body = frame_body[frame]
    transform = frame_transform[frame]
    if body >= 0:
        transform = wp.transform_multiply(body_q[body], transform)
    out_transforms[view] = transform


@wp.kernel(enable_backward=False)
def _gather_view_clip_kernel(
    view_frame: wp.array[wp.int32],
    camera_clipping_range: wp.array[wp.vec2f],
    out_clip: wp.array[wp.vec3f],
):
    view = wp.tid()
    clip = camera_clipping_range[view_frame[view]]
    # The third component (planar clipping) is fixed per view at construction.
    out_clip[view] = wp.vec3f(clip[0], clip[1], out_clip[view][2])


@wp.kernel(enable_backward=False)
def _compute_view_pinhole_kernel(
    view_frame: wp.array[wp.int32],
    camera_focal_length: wp.array[wp.float32],
    camera_aperture: wp.array[wp.vec2f],
    camera_aperture_offset: wp.array[wp.vec2f],
    camera_pixel_aspect_ratio: wp.array[wp.float32],
    aspect: wp.float32,
    out_pinhole: wp.array[wp.vec4f],
):
    view = wp.tid()
    camera = view_frame[view]
    out_pinhole[view] = model_camera_pinhole(
        camera_focal_length[camera],
        camera_aperture[camera],
        camera_aperture_offset[camera],
        camera_pixel_aspect_ratio[camera],
        aspect,
    )


def _validate_camera_ray_output(
    width: int,
    height: int,
    out_rays: wp.array4d[wp.vec3f] | None,
    device: Devicelike = None,
    sample_count: int = 1,
) -> tuple[int, int, int, wp.array4d[wp.vec3f], wp.Device]:
    width = int(width)
    height = int(height)
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive.")

    sample_count = int(sample_count)
    if sample_count < 1:
        raise ValueError("sample_count must be positive.")

    expected_shape = (height, width, sample_count, 2)
    target_device = wp.get_device(device) if device is not None else None

    if out_rays is None:
        out_rays = wp.empty(expected_shape, dtype=wp.vec3f, device=device)
    else:
        if not isinstance(out_rays, wp.array):
            raise TypeError(f"out_rays must be a Warp array, got {type(out_rays).__name__}")
        if out_rays.dtype != wp.vec3f:
            raise ValueError(f"out_rays must have dtype vec3f, got {out_rays.dtype}")
        if out_rays.shape != expected_shape:
            raise ValueError(f"out_rays must have shape {expected_shape}, got {out_rays.shape}")
        if target_device is not None and out_rays.device != target_device:
            raise ValueError(f"out_rays is on {out_rays.device}, expected {target_device}")

    return width, height, sample_count, out_rays, out_rays.device


def _check_shape_group(model: Model, backend: str, shape_group: str | None) -> None:
    """Raise if ``backend`` does not support shape groups or ``shape_group`` is not in the shape BVH."""
    if shape_group is None:
        return
    if backend == "optix":
        raise ValueError("The OptiX camera backend does not support shape_group")
    model._bvh_query_row(shape_group)


class SensorCamera:
    """Raytraced camera sensor that renders a Newton model.

    A camera sensor owns an internal renderer built for a model plus the default
    render settings (:attr:`default_clear_data`, :attr:`default_render_config`)
    used when :meth:`update` is not given per-call overrides. The caller supplies
    the camera-space rays, the world-space per-view camera transforms, and the
    output image buffers to :meth:`update`; the number of views is inferred from
    the leading dimension of the camera transforms.

    Camera frame convention: each camera looks along its local ``-Z`` axis, with
    ``+Y`` up and ``+X`` right (the USD/OpenGL convention). The per-view
    ``camera_transforms`` place that camera frame in world space, and the
    ``camera_rays`` bundle stores per-pixel origins in ``[..., 0]`` and
    directions in ``[..., 1]``, both expressed in camera space.

    Deformable triangle surfaces use :attr:`Model.tri_color` as sRGB albedo,
    like shape colors, and fall back to white when triangle colors are
    unavailable. Deformable visual meshes are skinned from the state each
    frame and render white, or with their UV texture when
    :attr:`RenderConfig.enable_textures` is set. Set
    :attr:`RenderConfig.enable_backface_culling` to ``False`` to render both
    sides with camera-facing normals.

    The scene is lit by the light from :meth:`create_default_light`, if any,
    plus hemispheric ambient light (see :meth:`set_ambient_light`) when
    :attr:`RenderConfig.enable_ambient_lighting` is set.

    Each sensor owns its renderer, including one constructed with ``cameras``
    or ``sites``: lights, ambient light and materials set on a sensor apply
    only to that sensor.

    A sensor constructed with ``cameras`` or ``sites`` is *bound*. It renders
    one view per selected model camera or site and world, and computes view
    poses and rays itself, so :meth:`update` needs only the state. Rays are
    projected from each camera's intrinsics unless rays are given with
    :meth:`set_camera_rays` or :meth:`update`.

    .. experimental::

        The bound-sensor API may change without a formal deprecation cycle:
        the ``cameras``, ``sites``, ``width``, ``height``, ``sample_count``
        and ``clipping_range`` constructor arguments, :meth:`set_camera_rays`,
        :meth:`compute_view_transforms`, :attr:`is_bound`, and the
        :attr:`width`, :attr:`height`, :attr:`sample_count`,
        :attr:`view_count`, :attr:`view_camera`, :attr:`view_site` and
        :attr:`view_world` attributes.

    .. experimental::

        Rendering of lights authored on the model, and how they combine with
        the sensor's own lights, may change without a formal deprecation
        cycle. Future releases are expected to import lights authored in USD
        and MJCF into the model and render them, which changes the color
        output of scenes that author lights.

    The render configuration types are exposed as nested attributes (e.g.
    ``SensorCamera.RenderConfig``, ``SensorCamera.ClearData``,
    ``SensorCamera.WorldRenderFlag``); they are not part of the top-level
    ``newton`` namespace.

    Example::

        import warp as wp
        import newton
        from newton.sensors import SensorCamera

        camera = SensorCamera(model)
        camera.create_default_light()

        width, height = 640, 480
        camera_rays = SensorCamera.compute_camera_rays_pinhole(width, height, fov=1.0, device=model.device)
        camera_transforms = wp.array([wp.transform_identity()], dtype=wp.transformf, device=model.device)
        color = camera.allocate_image_color(camera_transforms.shape[0], width, height)

        camera.update(state, camera_transforms, camera_rays, color_image=color)
    """

    AntiAliasing = AntiAliasing
    ClearData = ClearData
    DeformableSurfaceMode = DeformableSurfaceMode
    GaussianRenderMode = GaussianRenderMode
    RenderConfig = RenderConfig
    RenderOrder = RenderOrder
    TextureProjectionMode = TextureProjectionMode
    Utils = Utils
    WorldRenderFlag = WorldRenderFlag

    def __init__(
        self,
        model: Model,
        *,
        cameras: str | list[str] | re.Pattern[str] | list[int] | None = None,
        sites: str | list[str] | re.Pattern[str] | list[int] | None = None,
        width: int | None = None,
        height: int | None = None,
        sample_count: int = 1,
        clipping_range: tuple[float, float] | None = None,
        default_clear_data: ClearData | None = None,
        default_render_config: RenderConfig | None = None,
        load_textures: bool = True,
        backend: Literal["warp", "optix"] = "warp",
        deformable_surface_mode: DeformableSurfaceMode = DeformableSurfaceMode.BOTH,
        shape_group: str | None = None,
    ):
        """Construct a camera sensor for a model.

        A sensor constructed with ``cameras`` or ``sites`` is *bound* (experimental,
        see the class documentation): it renders one view per selected camera or site
        and world, computes view poses from the state, and needs no camera transforms
        or rays in :meth:`update`.

        Args:
            model: Newton simulation model to render. The sensor builds and owns
                its internal renderer for this model; it shares no lights or
                materials with other sensors.
            cameras: Model cameras to render, by label pattern or index (see
                :ref:`label-matching`). Mutually exclusive with ``sites``.
            sites: Sites to render from, by label pattern or index. Sites only
                provide a frame, so rays come from :meth:`set_camera_rays` or
                :meth:`update`'s ``camera_rays``.
            width: Image width [px] of every view; required with ``cameras`` or
                ``sites``.
            height: Image height [px] of every view; required with ``cameras`` or
                ``sites``.
            sample_count: Rays per pixel. Values above 1 require
                ``default_render_config`` to use :attr:`AntiAliasing.SSAA` or
                :attr:`AntiAliasing.MSAA`.
            clipping_range: Near and far clip distance [m] for every view. Defaults
                to the cameras' clip ranges, or ``(0, 1e6)`` for sites. For rays
                projected from a camera's intrinsics they are depths along the
                camera's ``-Z`` axis, as in USD and MJCF; for rays given with
                :meth:`set_camera_rays` or :meth:`update`, including all rays of sites,
                they are distances along each ray. Distances along a ray are also
                limited by the render config's ``max_distance``.
            default_clear_data: Clear values used by :meth:`update` when its
                ``clear_data`` argument is ``None``. Defaults to ``ClearData()``.
            default_render_config: Render settings used by :meth:`update` when
                its ``render_config`` argument is ``None``. Defaults to
                ``RenderConfig()``, with ``render_order=RenderOrder.TILED`` for the OptiX backend.
            load_textures: Load the textures of shape meshes and deformable visual
                meshes from file paths or in-memory images. A texture that cannot
                be loaded raises ``ValueError`` here, so pass ``False`` for
                depth-only use, for example when replaying a recording whose
                texture files are elsewhere; it leaves all of them untextured.
            backend: ``"warp"`` traverses :attr:`~newton.Model.bvh_shapes`; ``"optix"``
                traverses :attr:`~newton.Model.optix_shapes` (experimental). OptiX requires the
                ``newton[optix]`` extra (Python 3.12 on x86-64 or aarch64 Linux, or x86-64
                Windows) and a CUDA device, cannot be recorded in CUDA graphs, and does not
                support particles, deformable surfaces, Gaussians or shape variants; unsupported
                models raise
                :class:`RuntimeError`. OptiX does not render shapes that have left the region
                set when the OptiX shapes were built (see :meth:`~newton.Model.bvh_build_shapes`).
            deformable_surface_mode: Which deformable surfaces the sensor uploads
                and renders: :attr:`DeformableSurfaceMode.BOTH` renders the
                simulation triangles and the visual meshes, as the viewers do;
                :attr:`DeformableSurfaceMode.SIMULATION_ONLY` leaves the visual
                meshes out; :attr:`DeformableSurfaceMode.VISUAL_ONLY` leaves every
                simulation triangle out, including surfaces without a visual
                mesh, and their particles stay hidden. Like ``load_textures``,
                this is decided at construction and cannot change later;
                per-render switches live on :class:`RenderConfig`. See
                :ref:`deformable-visual-camera-output` for how visual meshes
                relate to the simulation surface.

                .. experimental::
                    This deformable-visual option may change without a formal
                    deprecation cycle.
            shape_group: Shape group to render, which must be in the shape BVH (see
                :attr:`ModelBuilder.BvhConfig.shape_groups <newton.ModelBuilder.BvhConfig.shape_groups>`), or
                ``None`` for the shapes of the ``shape_flags`` of
                :meth:`~newton.Model.bvh_build_shapes`. :meth:`set_shape_group` and :meth:`update` can
                select other groups. Requires ``backend="warp"``; see :ref:`shape-groups`.
        """
        self.default_clear_data: ClearData = default_clear_data if default_clear_data is not None else ClearData()
        """Clear values used by :meth:`update` when its ``clear_data`` argument is ``None``."""
        if default_render_config is None:
            order = RenderOrder.TILED if backend == "optix" else RenderOrder.PIXEL_PRIORITY
            default_render_config = RenderConfig(render_order=order)
        self.default_render_config: RenderConfig = default_render_config
        """Render settings used by :meth:`update` when its ``render_config`` argument is ``None``."""
        self.width: int | None = None
        """Image width [px] of a sensor constructed with ``cameras`` or ``sites``, else ``None``."""
        self.height: int | None = None
        """Image height [px] of a sensor constructed with ``cameras`` or ``sites``, else ``None``."""
        self.sample_count: int | None = None
        """Rays per pixel of a sensor constructed with ``cameras`` or ``sites``, else ``None``."""
        self.view_count: int | None = None
        """Number of views of a sensor constructed with ``cameras`` or ``sites``, else ``None``."""
        self.view_camera: wp.array[wp.int32] | None = None
        """Model camera index of each view, shape ``(view_count,)``, of a sensor constructed with
        ``cameras``; ``None`` otherwise."""
        self.view_site: wp.array[wp.int32] | None = None
        """Site (shape) index of each view, shape ``(view_count,)``, of a sensor constructed with
        ``sites``; ``None`` otherwise."""
        self.view_world: wp.array[wp.int32] | None = None
        """World rendered by each view, shape ``(view_count,)``; ``None`` for a sensor without
        ``cameras`` or ``sites``."""

        from ..render.render_context import RenderContext  # noqa: PLC0415

        _check_shape_group(model, backend, shape_group)
        self._render_context = RenderContext(
            model,
            load_textures=load_textures,
            backend=backend,
            deformable_surface_mode=DeformableSurfaceMode(deformable_surface_mode),
        )
        self._bound = cameras is not None or sites is not None
        if self._bound:
            self._bind(cameras, sites, width, height, sample_count, clipping_range)

        # Index of the shape group of each view, or of each world if unbound, in a list of the groups set so far.
        self._shape_groups: list[str | None] = [shape_group]
        self._shape_group_np = np.zeros(self.view_count if self._bound else max(model.world_count, 1), dtype=np.int32)
        # Updated in place, so graphs captured earlier never read freed memory.
        self._query_rows = wp.zeros(len(self._shape_group_np), dtype=wp.int32, device=model.device)
        self._query_rows_np = np.zeros_like(self._shape_group_np)

    # ------------------------------------------------------------------
    # Bound sensors (model cameras and sites)

    def _bind(self, cameras, sites, width, height, sample_count, clipping_range):
        model = self._render_context.model
        if cameras is not None and sites is not None:
            raise ValueError("cameras and sites are mutually exclusive")
        self._from_sites = sites is not None
        if self._from_sites:
            frames = list(match_labels(model.shape_label, sites))
            if not frames:
                raise ValueError(f"No sites match {sites!r}")
            flags = model.shape_flags.numpy()
            not_sites = [f for f in frames if not (int(flags[f]) & int(ShapeFlags.SITE))]
            if not_sites:
                raise ValueError(f"Shapes {not_sites} are not sites")
            frame_world = model.shape_world.numpy()
            self._frame_labels = model.shape_label
            frame_lens = dict.fromkeys(frames, _SITE_LENS)
        else:
            camera_labels = model.camera_label
            frames = list(match_labels(camera_labels, cameras))
            if not frames:
                raise ValueError(f"No cameras match {cameras!r}")
            frame_world = model.camera_world.numpy()
            self._frame_labels = camera_labels
            lens = model.camera_lens_type.numpy()
            frame_lens = {f: int(lens[f]) for f in frames}

        view_frame, view_world = [], []
        for frame in frames:
            world = int(frame_world[frame])
            worlds = range(model.world_count) if world < 0 else (world,)
            for w in worlds:
                view_frame.append(int(frame))
                view_world.append(int(w))
        if not view_frame:
            raise ValueError("The selection produces no views (the model has no worlds)")

        if width is None or height is None:
            raise ValueError("width and height are required with cameras or sites")
        if int(width) <= 0 or int(height) <= 0 or int(sample_count) <= 0:
            raise ValueError("width, height and sample_count must be positive")
        if int(sample_count) > 1 and AntiAliasing(self.default_render_config.anti_aliasing) == AntiAliasing.NONE:
            raise ValueError(
                "sample_count > 1 requires default_render_config.anti_aliasing to be SSAA or MSAA, "
                f"got {AntiAliasing(self.default_render_config.anti_aliasing).name}"
            )

        device = self.device
        self.width = int(width)
        self.height = int(height)
        self.sample_count = int(sample_count)
        self.view_count = len(view_frame)
        # Kernels index the camera or site arrays through one view-to-frame table.
        self._view_frame = wp.array(view_frame, dtype=wp.int32, device=device)
        if self._from_sites:
            self.view_site = self._view_frame
        else:
            self.view_camera = self._view_frame
        self.view_world = wp.array(view_world, dtype=wp.int32, device=device)

        self._view_frame_np = np.asarray(view_frame, dtype=np.int32)
        self._view_lens_np = np.asarray([frame_lens[f] for f in view_frame], dtype=np.int32)
        self._view_transforms = wp.zeros(self.view_count, dtype=wp.transformf, device=device)
        # Stands in for State.body_q on models without bodies; the kernel never reads it then.
        self._empty_body_q = wp.zeros(1, dtype=wp.transformf, device=device)
        # Per-view (near, far, planar): pinhole cameras that generate their rays from their intrinsics
        # clip on depth along -Z; views with rays from set_camera_rays() or update() clip along each ray.
        self._clip_override = clipping_range
        if clipping_range is None and self._from_sites:
            self._clip_override = (0.0, 1.0e6)
        near, far = 0.0, 0.0
        if self._clip_override is not None:
            near, far = (float(v) for v in self._clip_override)
            if not 0.0 <= near < far:
                raise ValueError(f"clipping_range must satisfy 0 <= near < far, got {self._clip_override}")
        self._view_clip_np = np.zeros((self.view_count, 3), dtype=np.float32)
        self._view_clip_np[:, 0], self._view_clip_np[:, 1] = near, far
        self._view_clip = wp.array(self._view_clip_np, dtype=wp.vec3f, device=device)
        # Clip ranges for rays passed to update(), which every view clips along the ray.
        self._view_clip_rays = wp.array(self._view_clip_np, dtype=wp.vec3f, device=device)
        self._view_pinhole = wp.zeros(self.view_count, dtype=wp.vec4f, device=device)

        # Rays set with set_camera_rays() live in slots of one stacked array, and each view holds the
        # index of its slot. Camera views without a slot (index -1) project rays from the Model's
        # current intrinsics in the render kernel.
        self._view_bundle_np = np.full(self.view_count, -1, dtype=np.int32)
        self._view_ray_bundle = wp.zeros(self.view_count, dtype=wp.int32, device=device)
        self._ray_slot_count = 0
        self._camera_rays = wp.zeros((0, self.width, self.sample_count, 2), dtype=wp.vec3f, device=device)
        self._sync_view_ray_tables()

    @property
    def is_bound(self) -> bool:
        """Whether this sensor renders model cameras or sites selected at construction (experimental)."""
        return self._bound

    def _require_bound(self) -> None:
        if not self._bound:
            raise RuntimeError("This operation requires a sensor constructed with cameras or sites")

    def _select_views(self, cameras, sites) -> np.ndarray:
        """Return the views of the selected cameras or sites, or every view without a selection."""
        self._require_bound()
        if cameras is not None and sites is not None:
            raise ValueError("cameras and sites are mutually exclusive")
        if (cameras is not None and self._from_sites) or (sites is not None and not self._from_sites):
            bound_to = "sites" if self._from_sites else "cameras"
            raise ValueError(f"This sensor was constructed with {bound_to}; select its views with {bound_to}=")
        selection = cameras if cameras is not None else sites
        if selection is None:
            return np.arange(self.view_count)
        frames = set(match_labels(self._frame_labels, selection))
        views = np.flatnonzero(np.isin(self._view_frame_np, list(frames)))
        if len(views) == 0:
            raise ValueError("No views match the selection")
        return views

    def _sync_query_rows(self) -> None:
        """Upload the shape group of each view or world if a group or the shape BVH changed."""
        model = self._render_context.model
        groups, inverse = np.unique(self._shape_group_np, return_inverse=True)
        rows = np.array([model._bvh_query_row(self._shape_groups[group]) for group in groups], dtype=np.int32)[inverse]
        if np.array_equal(rows, self._query_rows_np):
            return
        if self.device.is_capturing:
            raise RuntimeError("The shape BVH was rebuilt; update the sensor once before capturing it in a graph.")
        self._query_rows.assign(rows)
        self._query_rows_np = rows

    def _shape_group_kwargs(self, shape_group: str | None) -> dict[str, Any]:
        """Return the shape selection of a render, limited to ``shape_group`` if it is given."""
        if shape_group is not None:
            return {"shape_group": shape_group}
        if np.all(self._shape_group_np == self._shape_group_np[0]):
            return {"shape_group": self._shape_groups[self._shape_group_np[0]]}
        self._sync_query_rows()
        return {"query_rows": self._query_rows, "query_rows_by_world": not self._bound}

    def _compute_pinhole_params(self, out: wp.array) -> None:
        model = self._render_context.model
        wp.launch(
            _compute_view_pinhole_kernel,
            dim=self.view_count,
            inputs=[
                self._view_frame,
                model.camera_focal_length,
                model.camera_aperture,
                model.camera_aperture_offset,
                model.camera_pixel_aspect_ratio,
                float(self.width) / float(self.height),
            ],
            outputs=[out],
            device=self.device,
        )

    def _sync_view_ray_tables(self) -> None:
        """Upload each view's ray slot and whether it clips on depth (projected rays only)."""
        self._view_ray_bundle.assign(self._view_bundle_np)
        planar = (self._view_lens_np == int(CameraLensType.PINHOLE)) & (self._view_bundle_np < 0)
        self._view_clip_np[:, 2] = planar
        self._view_clip.assign(self._view_clip_np)

    def _exclusive_ray_slot(self, views: np.ndarray) -> int | None:
        """Return the ray slot used by exactly ``views``, or ``None``."""
        slots = self._view_bundle_np[views]
        slot = int(slots[0])
        if slot < 0 or np.any(slots != slot):
            return None
        return slot if np.count_nonzero(self._view_bundle_np == slot) == len(views) else None

    def _grow_ray_slots(self, slot_count: int) -> None:
        """Enlarge the ray storage to ``slot_count`` slots, keeping the rays of existing slots."""
        storage = wp.zeros(
            (slot_count * self.height, self.width, self.sample_count, 2), dtype=wp.vec3f, device=self.device
        )
        if self._ray_slot_count:
            wp.copy(storage[: self._ray_slot_count * self.height], self._camera_rays)
        self._camera_rays = storage
        self._ray_slot_count = slot_count

    def set_camera_rays(
        self,
        rays: wp.array4d[wp.vec3f],
        *,
        cameras: str | list[str] | re.Pattern[str] | list[int] | None = None,
        sites: str | list[str] | re.Pattern[str] | list[int] | None = None,
    ) -> None:
        """Assign camera-space rays to views of a bound sensor.

        Rays use the sensor's frame convention: origins in ``[..., 0]`` and unit
        directions in ``[..., 1]``, in the camera (or site) frame. A zero direction
        marks an unused ray. Cameras given rays this way use them instead of
        their intrinsics and clip along each ray. Sites have no intrinsics and
        need rays from this method or :meth:`update` before they render. To give
        views different rays, call this once per selection.

        The rays are copied into sensor-owned storage with one slot per distinct
        ray set. Repeating a call with the same selection only copies the rays,
        so it can run inside a captured CUDA graph. A call with a new selection
        moves the selected views to a free slot; only when no slot is free does
        the storage grow, which moves it and invalidates CUDA graphs captured
        before the call.

        .. experimental::

            Part of the bound-sensor API; see the class documentation.

        Args:
            rays: One ``(height, width, sample_count, 2)`` bundle shared by the
                selected views.
            cameras: Model cameras whose views to update, by label pattern or index,
                on a sensor constructed with ``cameras``.
            sites: Sites whose views to update, by label pattern or index, on a
                sensor constructed with ``sites``. With neither ``cameras`` nor
                ``sites``, every view of the sensor is updated.
        """
        views = self._select_views(cameras, sites)

        expected = (self.height, self.width, self.sample_count, 2)
        self._validate_render_array("rays", rays, wp.vec3f, self.device)
        if tuple(rays.shape) != expected:
            raise ValueError(f"rays must have shape {expected}, got {tuple(rays.shape)}")

        slot = self._exclusive_ray_slot(views)
        if slot is None:
            # Release the views' current slots, then take the first slot no other view uses. Only
            # when every slot is taken does the storage grow.
            self._view_bundle_np[views] = -1
            used = set(self._view_bundle_np[self._view_bundle_np >= 0].tolist())
            slot = next(s for s in range(self._ray_slot_count + 1) if s not in used)
            if slot == self._ray_slot_count:
                self._grow_ray_slots(slot + 1)
            self._view_bundle_np[views] = slot
            self._sync_view_ray_tables()
        row = slot * self.height
        wp.copy(self._camera_rays[row : row + self.height], rays)

    def set_shape_group(
        self,
        shape_group: str | None,
        *,
        cameras: str | list[str] | re.Pattern[str] | list[int] | None = None,
        sites: str | list[str] | re.Pattern[str] | list[int] | None = None,
        worlds: Sequence[int] | None = None,
    ) -> None:
        """Assign the shape group rendered by the selected cameras or sites in the selected worlds.

        Without a selection, the whole sensor renders the group; see :ref:`shape-groups`. Call this before
        capturing :meth:`update` in a CUDA graph, and capture the graph again after a later call. A call
        during graph capture raises.

        .. experimental::

            This method may change without a formal deprecation cycle.

        Args:
            shape_group: Shape group to render, which must be in the shape BVH, or ``None`` for the
                shapes of the ``shape_flags`` of :meth:`~newton.Model.bvh_build_shapes`. Requires the
                Warp backend.
            cameras: Model cameras to update, by label pattern or index, on a sensor constructed with
                ``cameras``.
            sites: Sites to update, by label pattern or index, on a sensor constructed with ``sites``.
            worlds: Indices of the worlds to update, or ``None`` for every world.
        """
        if self.device.is_capturing:
            raise RuntimeError("set_shape_group() cannot be called during graph capture")
        model = self._render_context.model
        _check_shape_group(model, self.backend, shape_group)

        if self._bound or cameras is not None or sites is not None:
            selected = np.zeros(self.view_count or 0, dtype=bool)
            selected[self._select_views(cameras, sites)] = True
            world = self.view_world.numpy()
        else:
            selected = np.ones(len(self._shape_group_np), dtype=bool)
            world = np.arange(len(self._shape_group_np))
        if worlds is not None:
            worlds = np.asarray(worlds, dtype=np.int64).reshape(-1)
            if np.any((worlds < 0) | (worlds >= model.world_count)):
                raise ValueError(f"worlds must be in [0, {model.world_count}), got {worlds.tolist()}")
            selected &= np.isin(world, worlds)
            if not selected.any():
                raise ValueError("No views match the selection")

        if shape_group not in self._shape_groups:
            self._shape_groups.append(shape_group)
        self._shape_group_np[selected] = self._shape_groups.index(shape_group)
        # Upload now, since a graph capture of the next update cannot.
        self._sync_query_rows()

    def compute_view_transforms(self, state: State, *, out: wp.array[wp.transformf] | None = None) -> wp.array:
        """Compute the world-space pose of every view of a bound sensor.

        .. experimental::

            Part of the bound-sensor API; see the class documentation.

        Args:
            state: State providing ``body_q``.
            out: Optional output array, shape ``(view_count,)``.

        Returns:
            View poses, shape ``(view_count,)`` of ``transformf``.
        """
        self._require_bound()
        model = self._render_context.model
        if out is None:
            out = wp.empty(self.view_count, dtype=wp.transformf, device=self.device)
        else:
            self._validate_render_array("out", out, wp.transformf, self.device)
            if tuple(out.shape) != (self.view_count,):
                raise ValueError(f"out must have shape ({self.view_count},), got {tuple(out.shape)}")
        if self._from_sites:
            frame_body, frame_transform = model.shape_body, model.shape_transform
        else:
            frame_body, frame_transform = model.camera_body, model.camera_transform
        body_q = state.body_q if state.body_q is not None else self._empty_body_q
        wp.launch(
            _compute_view_transforms_kernel,
            dim=self.view_count,
            inputs=[self._view_frame, frame_body, frame_transform, body_q],
            outputs=[out],
            device=self.device,
        )
        return out

    @property
    def device(self) -> wp.Device:
        """Device of the model this sensor renders."""
        return self._render_context.model.device

    @property
    def backend(self) -> Literal["warp", "optix"]:
        """Shape traversal backend, ``"warp"`` or ``"optix"``."""
        return self._render_context.backend

    def allocate_image(self, view_count: int, width: int, height: int, dtype: Any) -> wp.array[Any]:
        """Allocate a zeroed output image array on the model device.

        Args:
            view_count: Number of views (the array's leading dimension).
            width: Image width [px].
            height: Image height [px].
            dtype: Warp element type for the array (e.g. ``wp.uint32``,
                ``wp.float32``, ``wp.vec3f``).

        Returns:
            Zeroed array of shape ``(view_count, height, width)`` and dtype
            *dtype*, on the model device.
        """
        return wp.zeros((int(view_count), int(height), int(width)), dtype=dtype, device=self.device)

    def _image_size(self, view_count: int | None, width: int | None, height: int | None) -> tuple[int, int, int]:
        """Fill unspecified image dimensions from a bound sensor."""
        if view_count is None or width is None or height is None:
            self._require_bound()
            view_count = self.view_count if view_count is None else view_count
            width = self.width if width is None else width
            height = self.height if height is None else height
        return view_count, width, height

    def allocate_image_color(
        self, view_count: int | None = None, width: int | None = None, height: int | None = None
    ) -> wp.array3d[wp.uint32]:
        """Allocate an RGBA color output array (packed ``uint32``).

        Args:
            view_count: Number of views (the array's leading dimension).
                Defaults to :attr:`view_count` on a sensor constructed with
                ``cameras`` or ``sites``.
            width: Image width [px]. Defaults to :attr:`width` on such a sensor.
            height: Image height [px]. Defaults to :attr:`height` on such a sensor.

        Returns:
            Zeroed array of shape ``(view_count, height, width)``, dtype ``uint32``.
        """
        return self.allocate_image(*self._image_size(view_count, width, height), wp.uint32)

    def allocate_image_depth(
        self, view_count: int | None = None, width: int | None = None, height: int | None = None
    ) -> wp.array3d[wp.float32]:
        """Allocate a ray-distance depth output array [m].

        Args:
            view_count: Number of views (the array's leading dimension).
                Defaults to :attr:`view_count` on a sensor constructed with
                ``cameras`` or ``sites``.
            width: Image width [px]. Defaults to :attr:`width` on such a sensor.
            height: Image height [px]. Defaults to :attr:`height` on such a sensor.

        Returns:
            Zeroed array of shape ``(view_count, height, width)``, dtype ``float32``.
        """
        return self.allocate_image(*self._image_size(view_count, width, height), wp.float32)

    def allocate_image_depth_forward(
        self, view_count: int | None = None, width: int | None = None, height: int | None = None
    ) -> wp.array3d[wp.float32]:
        """Allocate a forward (planar) depth output array [m].

        Args:
            view_count: Number of views (the array's leading dimension).
                Defaults to :attr:`view_count` on a sensor constructed with
                ``cameras`` or ``sites``.
            width: Image width [px]. Defaults to :attr:`width` on such a sensor.
            height: Image height [px]. Defaults to :attr:`height` on such a sensor.

        Returns:
            Zeroed array of shape ``(view_count, height, width)``, dtype ``float32``.
        """
        return self.allocate_image_depth(view_count, width, height)

    def allocate_image_shape_index(
        self, view_count: int | None = None, width: int | None = None, height: int | None = None
    ) -> wp.array3d[wp.uint32]:
        """Allocate a shape-index output array.

        Args:
            view_count: Number of views (the array's leading dimension).
                Defaults to :attr:`view_count` on a sensor constructed with
                ``cameras`` or ``sites``.
            width: Image width [px]. Defaults to :attr:`width` on such a sensor.
            height: Image height [px]. Defaults to :attr:`height` on such a sensor.

        Returns:
            Zeroed array of shape ``(view_count, height, width)``, dtype ``uint32``.
        """
        return self.allocate_image(*self._image_size(view_count, width, height), wp.uint32)

    def allocate_image_normal(
        self, view_count: int | None = None, width: int | None = None, height: int | None = None
    ) -> wp.array3d[wp.vec3f]:
        """Allocate a world-space surface-normal output array (``vec3f``).

        Args:
            view_count: Number of views (the array's leading dimension).
                Defaults to :attr:`view_count` on a sensor constructed with
                ``cameras`` or ``sites``.
            width: Image width [px]. Defaults to :attr:`width` on such a sensor.
            height: Image height [px]. Defaults to :attr:`height` on such a sensor.

        Returns:
            Zeroed array of shape ``(view_count, height, width)``, dtype ``vec3f``.
        """
        return self.allocate_image(*self._image_size(view_count, width, height), wp.vec3f)

    def allocate_image_albedo(
        self, view_count: int | None = None, width: int | None = None, height: int | None = None
    ) -> wp.array3d[wp.uint32]:
        """Allocate an RGBA albedo output array (packed ``uint32``).

        Args:
            view_count: Number of views (the array's leading dimension).
                Defaults to :attr:`view_count` on a sensor constructed with
                ``cameras`` or ``sites``.
            width: Image width [px]. Defaults to :attr:`width` on such a sensor.
            height: Image height [px]. Defaults to :attr:`height` on such a sensor.

        Returns:
            Zeroed array of shape ``(view_count, height, width)``, dtype ``uint32``.
        """
        return self.allocate_image(*self._image_size(view_count, width, height), wp.uint32)

    def allocate_image_color_hdr(
        self, view_count: int | None = None, width: int | None = None, height: int | None = None
    ) -> wp.array3d[wp.vec3f]:
        """Allocate a linear HDR color output array (``vec3f``).

        Args:
            view_count: Number of views (the array's leading dimension).
                Defaults to :attr:`view_count` on a sensor constructed with
                ``cameras`` or ``sites``.
            width: Image width [px]. Defaults to :attr:`width` on such a sensor.
            height: Image height [px]. Defaults to :attr:`height` on such a sensor.

        Returns:
            Zeroed array of shape ``(view_count, height, width)``, dtype ``vec3f``.
        """
        return self.allocate_image(*self._image_size(view_count, width, height), wp.vec3f)

    @staticmethod
    def compute_camera_rays_pinhole(
        width: int,
        height: int,
        *,
        fov: float | None = None,
        focal_length: float | None = None,
        horizontal_aperture: float | None = None,
        vertical_aperture: float | None = None,
        horizontal_aperture_offset: float = 0.0,
        vertical_aperture_offset: float = 0.0,
        sample_count: int = 1,
        out_rays: wp.array4d[wp.vec3f] | None = None,
        device: Devicelike = None,
        camera_fov: float | None = None,
    ) -> wp.array4d[wp.vec3f]:
        """Compute camera-space rays for one pinhole camera.

        Provide either ``fov`` or the aperture triple (``focal_length``,
        ``horizontal_aperture``, ``vertical_aperture``), not both. The focal
        length and apertures share consistent units; only their ratios affect
        the ray directions. The apertures always map onto the full image, so an
        aperture whose aspect ratio differs from the image gives non-square
        pixels. Model cameras (:meth:`~newton.ModelBuilder.add_camera`) instead
        widen the aperture to fit the image.

        Args:
            width: Image width [px].
            height: Image height [px].
            fov: Vertical field of view [rad], in ``(0, pi)``, as in
                :meth:`~newton.ModelBuilder.add_camera`. Mutually exclusive with
                the aperture parameters.
            focal_length: Lens focal length; must be positive.
            horizontal_aperture: Horizontal sensor aperture; must be positive.
            vertical_aperture: Vertical sensor aperture; must be positive.
            horizontal_aperture_offset: Horizontal principal-point offset.
            vertical_aperture_offset: Vertical principal-point offset.
            sample_count: Number of rays to generate per pixel. Use one for a
                centered ray per pixel.
            out_rays: Optional output buffer, shape
                ``(height, width, sample_count, 2)`` of ``vec3f``.
            device: Device for the ray bundle. Defaults to the current Warp device.
            camera_fov: Deprecated alias of ``fov``.

        Returns:
            Ray origins and directions, shape
            ``(height, width, sample_count, 2)`` of ``vec3f``.
        """
        from ..render import camera_utils  # noqa: PLC0415

        if camera_fov is not None:
            warnings.warn("camera_fov is deprecated; use fov instead.", NewtonDeprecationWarning, stacklevel=2)
            if fov is not None:
                raise ValueError("fov and camera_fov are mutually exclusive.")
            fov = camera_fov

        width, height, sample_count, out_rays, device = _validate_camera_ray_output(
            width, height, out_rays, device, sample_count=sample_count
        )
        use_aperture = focal_length is not None or horizontal_aperture is not None or vertical_aperture is not None
        if use_aperture:
            if fov is not None:
                raise ValueError("fov cannot be provided with aperture parameters.")
            if focal_length is None or horizontal_aperture is None or vertical_aperture is None:
                raise ValueError("focal_length, horizontal_aperture, and vertical_aperture must be provided together.")
            if float(focal_length) <= 0.0 or float(horizontal_aperture) <= 0.0 or float(vertical_aperture) <= 0.0:
                raise ValueError("focal_length, horizontal_aperture, and vertical_aperture must be positive.")

            wp.launch(
                kernel=camera_utils.compute_camera_rays_pinhole_from_aperture_kernel,
                dim=(height, width, sample_count),
                inputs=[
                    width,
                    height,
                    float(focal_length),
                    float(horizontal_aperture),
                    float(vertical_aperture),
                    float(horizontal_aperture_offset),
                    float(vertical_aperture_offset),
                    sample_count,
                    out_rays,
                ],
                device=device,
            )

            return out_rays

        if fov is None:
            raise ValueError("fov must be provided when aperture parameters are not used.")
        if not 0.0 < float(fov) < math.pi:
            raise ValueError(f"fov must be in (0, pi) radians, got {float(fov)}.")

        wp.launch(
            kernel=camera_utils.compute_camera_rays_pinhole,
            dim=(height, width, sample_count),
            inputs=[
                width,
                height,
                float(fov),
                sample_count,
                out_rays,
            ],
            device=device,
        )

        return out_rays

    @staticmethod
    def compute_camera_rays_pinhole_usd(
        width: int,
        height: int,
        camera: Any,
        *,
        time: Any | None = None,
        sample_count: int = 1,
        out_rays: wp.array4d[wp.vec3f] | None = None,
        device: Devicelike = None,
    ) -> wp.array4d[wp.vec3f]:
        """Compute camera-space rays for one USD pinhole camera.

        Reads the perspective intrinsics (focal length and aperture) from a USD
        camera and builds the matching pinhole ray bundle.

        Args:
            width: Image width [px].
            height: Image height [px].
            camera: A ``UsdGeom.Camera`` or a ``Usd.Prim`` that is a camera. Its
                projection must be ``perspective``.
            time: USD time to sample the camera attributes at (a
                ``Usd.TimeCode`` or a frame number). If ``None``, the default
                time code is used.
            sample_count: Number of rays per pixel. Use one for a centered ray.
            out_rays: Optional output buffer, shape ``(height, width, sample_count, 2)`` of
                ``vec3f``. If ``None``, a new one is allocated.
            device: Device for the ray bundle. Defaults to the current Warp
                device.

        Returns:
            Ray origins (``[..., 0]``) and directions (``[..., 1]``), shape
            ``(height, width, sample_count, 2)`` of ``vec3f``.
        """
        from ..render import camera_utils  # noqa: PLC0415

        width, height, sample_count, out_rays, device = _validate_camera_ray_output(
            width, height, out_rays, device, sample_count=sample_count
        )
        camera_utils.compute_camera_rays_pinhole_usd(
            width,
            height,
            camera,
            device=device,
            time=time,
            sample_count=sample_count,
            out_rays=out_rays,
        )
        return out_rays

    @staticmethod
    def compute_camera_rays_pinhole_opencv(
        width: int,
        height: int,
        fx: float,
        fy: float,
        cx: float,
        cy: float,
        *,
        image_width: float | None = None,
        image_height: float | None = None,
        k1: float = 0.0,
        k2: float = 0.0,
        k3: float = 0.0,
        k4: float = 0.0,
        k5: float = 0.0,
        k6: float = 0.0,
        p1: float = 0.0,
        p2: float = 0.0,
        s1: float = 0.0,
        s2: float = 0.0,
        s3: float = 0.0,
        s4: float = 0.0,
        sample_count: int = 1,
        out_rays: wp.array4d[wp.vec3f] | None = None,
        device: Devicelike = None,
    ) -> wp.array4d[wp.vec3f]:
        """Compute camera-space rays for one OpenCV pinhole camera.

        Inverts OpenCV's rational radial, tangential, and thin-prism distortion
        model with damped Newton iteration. The four- and five-coefficient
        variants are represented by leaving unused coefficients at zero. Pixels
        whose inverse cannot be verified within the solver tolerance receive a
        zero direction.

        Args:
            width: Output image width [px].
            height: Output image height [px].
            fx: Horizontal focal length [px].
            fy: Vertical focal length [px].
            cx: Principal point x-coordinate [px].
            cy: Principal point y-coordinate [px].
            image_width: Calibration image width [px]. If ``None``, uses *width*.
            image_height: Calibration image height [px]. If ``None``, uses
                *height*.
            k1: First numerator radial distortion coefficient.
            k2: Second numerator radial distortion coefficient.
            k3: Third numerator radial distortion coefficient.
            k4: First denominator radial distortion coefficient.
            k5: Second denominator radial distortion coefficient.
            k6: Third denominator radial distortion coefficient.
            p1: First tangential distortion coefficient.
            p2: Second tangential distortion coefficient.
            s1: First thin-prism distortion coefficient.
            s2: Second thin-prism distortion coefficient.
            s3: Third thin-prism distortion coefficient.
            s4: Fourth thin-prism distortion coefficient.
            sample_count: Number of rays per pixel. Use one for a centered ray.
            out_rays: Optional output buffer, shape ``(height, width, sample_count, 2)`` of
                ``vec3f``. If ``None``, a new one is allocated.
            device: Device for the ray bundle. Defaults to the current Warp
                device.

        Returns:
            Ray origins (``[..., 0]``) and directions (``[..., 1]``), shape
            ``(height, width, sample_count, 2)`` of ``vec3f``.

        Raises:
            ValueError: If any focal length or calibration image dimension is
                non-positive, or if any calibration value is non-finite.
        """
        from ..render import camera_utils  # noqa: PLC0415

        width, height, sample_count, out_rays, device = _validate_camera_ray_output(
            width, height, out_rays, device, sample_count=sample_count
        )
        image_width = float(width) if image_width is None else float(image_width)
        image_height = float(height) if image_height is None else float(image_height)
        if not (math.isfinite(fx) and math.isfinite(fy) and fx > 0.0 and fy > 0.0):
            raise ValueError("fx and fy must be finite and positive.")
        if not (
            math.isfinite(image_width) and math.isfinite(image_height) and image_width > 0.0 and image_height > 0.0
        ):
            raise ValueError("image_width and image_height must be finite and positive.")
        if not all(math.isfinite(value) for value in (cx, cy, k1, k2, k3, k4, k5, k6, p1, p2, s1, s2, s3, s4)):
            raise ValueError("cx, cy, and distortion coefficients must be finite.")

        wp.launch(
            kernel=camera_utils.compute_camera_rays_pinhole_opencv_kernel,
            dim=(height, width, sample_count),
            inputs=[
                width,
                height,
                image_width,
                image_height,
                fx,
                fy,
                cx,
                cy,
                k1,
                k2,
                k3,
                k4,
                k5,
                k6,
                p1,
                p2,
                s1,
                s2,
                s3,
                s4,
                sample_count,
                out_rays,
            ],
            device=device,
        )

        return out_rays

    @staticmethod
    def compute_camera_rays_fisheye_opencv(
        width: int,
        height: int,
        fx: float,
        fy: float,
        cx: float,
        cy: float,
        *,
        image_width: float | None = None,
        image_height: float | None = None,
        k1: float = 0.0,
        k2: float = 0.0,
        k3: float = 0.0,
        k4: float = 0.0,
        max_fov: float = 2.0 * math.pi,
        sample_count: int = 1,
        out_rays: wp.array4d[wp.vec3f] | None = None,
        device: Devicelike = None,
    ) -> wp.array4d[wp.vec3f]:
        """Compute camera-space rays for one OpenCV fisheye camera.

        Inverts the OpenCV fisheye radius polynomial
        ``r = theta (1 + k1 theta^2 + k2 theta^4 + k3 theta^6 + k4 theta^8)``,
        which must be monotonic over ``[0, min(max_fov / 2, pi)]``.

        Args:
            width: Output image width [px].
            height: Output image height [px].
            fx: Horizontal focal length [px].
            fy: Vertical focal length [px].
            cx: Principal point x-coordinate [px].
            cy: Principal point y-coordinate [px].
            image_width: Calibration image width [px]. If ``None``, uses *width*.
            image_height: Calibration image height [px]. If ``None``, uses
                *height*.
            k1: First OpenCV fisheye distortion coefficient.
            k2: Second OpenCV fisheye distortion coefficient.
            k3: Third OpenCV fisheye distortion coefficient.
            k4: Fourth OpenCV fisheye distortion coefficient.
            max_fov: Maximum field of view [rad]. Pixels whose undistorted angle
                exceeds ``max_fov / 2`` receive a zero ray.
            sample_count: Number of rays per pixel. Use one for a centered ray.
            out_rays: Optional output buffer, shape ``(height, width, sample_count, 2)`` of
                ``vec3f``. If ``None``, a new one is allocated.
            device: Device for the ray bundle. Defaults to the current Warp
                device.

        Returns:
            Ray origins (``[..., 0]``) and directions (``[..., 1]``), shape
            ``(height, width, sample_count, 2)`` of ``vec3f``.
        """
        from ..render import camera_utils  # noqa: PLC0415

        width, height, sample_count, out_rays, device = _validate_camera_ray_output(
            width, height, out_rays, device, sample_count=sample_count
        )
        image_width = float(width) if image_width is None else float(image_width)
        image_height = float(height) if image_height is None else float(image_height)

        wp.launch(
            kernel=camera_utils.compute_camera_rays_fisheye_opencv_kernel,
            dim=(height, width, sample_count),
            inputs=[
                width,
                height,
                image_width,
                image_height,
                fx,
                fy,
                cx,
                cy,
                k1,
                k2,
                k3,
                k4,
                max_fov,
                sample_count,
                out_rays,
            ],
            device=device,
        )

        return out_rays

    @staticmethod
    def compute_camera_rays_fisheye_ftheta(
        width: int,
        height: int,
        optical_center_x: float,
        optical_center_y: float,
        *,
        image_width: float | None = None,
        image_height: float | None = None,
        k0: float = 0.0,
        k1: float = 1.0,
        k2: float = 0.0,
        k3: float = 0.0,
        k4: float = 0.0,
        max_fov: float = 2.0 * math.pi,
        sample_count: int = 1,
        out_rays: wp.array4d[wp.vec3f] | None = None,
        device: Devicelike = None,
    ) -> wp.array4d[wp.vec3f]:
        """Compute camera-space rays for one F-theta fisheye camera.

        Inverts the F-theta radius polynomial
        ``r = k0 + k1 theta + k2 theta^2 + k3 theta^3 + k4 theta^4``, which must
        be monotonic over ``[0, min(max_fov / 2, pi)]``.

        Args:
            width: Output image width [px].
            height: Output image height [px].
            optical_center_x: Optical center x-coordinate [px].
            optical_center_y: Optical center y-coordinate [px].
            image_width: Calibration image width [px] (the F-theta nominal
                width). If ``None``, uses *width*.
            image_height: Calibration image height [px] (the F-theta nominal
                height). If ``None``, uses *height*.
            k0: Constant F-theta polynomial coefficient [px].
            k1: Linear F-theta polynomial coefficient [px/rad].
            k2: Quadratic F-theta polynomial coefficient [px/rad^2].
            k3: Cubic F-theta polynomial coefficient [px/rad^3].
            k4: Quartic F-theta polynomial coefficient [px/rad^4].
            max_fov: Maximum field of view [rad]. Pixels whose undistorted angle
                exceeds ``max_fov / 2`` receive a zero ray.
            sample_count: Number of rays per pixel. Use one for a centered ray.
            out_rays: Optional output buffer, shape ``(height, width, sample_count, 2)`` of
                ``vec3f``. If ``None``, a new one is allocated.
            device: Device for the ray bundle. Defaults to the current Warp
                device.

        Returns:
            Ray origins (``[..., 0]``) and directions (``[..., 1]``), shape
            ``(height, width, sample_count, 2)`` of ``vec3f``.
        """
        from ..render import camera_utils  # noqa: PLC0415

        width, height, sample_count, out_rays, device = _validate_camera_ray_output(
            width, height, out_rays, device, sample_count=sample_count
        )
        image_width = float(width) if image_width is None else float(image_width)
        image_height = float(height) if image_height is None else float(image_height)

        wp.launch(
            kernel=camera_utils.compute_camera_rays_fisheye_ftheta_kernel,
            dim=(height, width, sample_count),
            inputs=[
                width,
                height,
                image_width,
                image_height,
                optical_center_x,
                optical_center_y,
                k0,
                k1,
                k2,
                k3,
                k4,
                max_fov,
                sample_count,
                out_rays,
            ],
            device=device,
        )

        return out_rays

    @staticmethod
    def compute_camera_rays_fisheye_kannala_brandt(
        width: int,
        height: int,
        optical_center_x: float,
        optical_center_y: float,
        *,
        image_width: float | None = None,
        image_height: float | None = None,
        k0: float = 1.0,
        k1: float = 0.0,
        k2: float = 0.0,
        k3: float = 0.0,
        max_fov: float = 2.0 * math.pi,
        sample_count: int = 1,
        out_rays: wp.array4d[wp.vec3f] | None = None,
        device: Devicelike = None,
    ) -> wp.array4d[wp.vec3f]:
        """Compute camera-space rays for one Kannala-Brandt fisheye camera.

        Inverts the Kannala-Brandt radius polynomial
        ``r = k0 theta + k1 theta^3 + k2 theta^5 + k3 theta^7``, which must be
        monotonic over ``[0, min(max_fov / 2, pi)]``.

        Args:
            width: Output image width [px].
            height: Output image height [px].
            optical_center_x: Optical center x-coordinate [px].
            optical_center_y: Optical center y-coordinate [px].
            image_width: Calibration image width [px]. If ``None``, uses *width*.
            image_height: Calibration image height [px]. If ``None``, uses
                *height*.
            k0: First Kannala-Brandt polynomial coefficient [px/rad].
            k1: Second Kannala-Brandt polynomial coefficient [px/rad^3].
            k2: Third Kannala-Brandt polynomial coefficient [px/rad^5].
            k3: Fourth Kannala-Brandt polynomial coefficient [px/rad^7].
            max_fov: Maximum field of view [rad]. Pixels whose undistorted angle
                exceeds ``max_fov / 2`` receive a zero ray.
            sample_count: Number of rays per pixel. Use one for a centered ray.
            out_rays: Optional output buffer, shape ``(height, width, sample_count, 2)`` of
                ``vec3f``. If ``None``, a new one is allocated.
            device: Device for the ray bundle. Defaults to the current Warp
                device.

        Returns:
            Ray origins (``[..., 0]``) and directions (``[..., 1]``), shape
            ``(height, width, sample_count, 2)`` of ``vec3f``.
        """
        from ..render import camera_utils  # noqa: PLC0415

        width, height, sample_count, out_rays, device = _validate_camera_ray_output(
            width, height, out_rays, device, sample_count=sample_count
        )
        image_width = float(width) if image_width is None else float(image_width)
        image_height = float(height) if image_height is None else float(image_height)

        wp.launch(
            kernel=camera_utils.compute_camera_rays_fisheye_kannala_brandt_kernel,
            dim=(height, width, sample_count),
            inputs=[
                width,
                height,
                image_width,
                image_height,
                optical_center_x,
                optical_center_y,
                k0,
                k1,
                k2,
                k3,
                max_fov,
                sample_count,
                out_rays,
            ],
            device=device,
        )

        return out_rays

    def compute_camera_transforms_usd(
        self,
        cameras: Any,
        *,
        time: Any | None = None,
        xform: Any | None = None,
    ) -> wp.array[wp.transformf]:
        """Read world-space camera transforms from one USD camera per view.

        Converts each camera pose from its USD stage up axis to the rendered
        model's up axis, then composes an optional scene *xform* (e.g. the
        transform passed to ``ModelBuilder.add_usd``). Use the result as the
        ``camera_transforms`` argument to :meth:`update`.

        Args:
            cameras: A single ``UsdGeom.Camera``/``Usd.Prim`` (one view) or a
                sequence of them (one per view, in view order).
            time: USD time to sample the camera poses at (a ``Usd.TimeCode`` or a
                frame number). If ``None``, the default time code is used.
            xform: Optional scene transform ``(pos, quat)`` applied on top of the
                up-axis conversion, matching the pose used when importing the
                stage.

        Returns:
            World-space camera transforms, shape ``(view_count,)`` of
            ``transformf``, on the model device.
        """
        from ..core import Axis  # noqa: PLC0415
        from ..render import camera_utils  # noqa: PLC0415

        model = self._render_context.model
        return camera_utils.compute_camera_transforms_usd(
            cameras,
            device=model.device,
            target_up_axis=Axis(int(model.up_axis)),
            time=time,
            xform=xform,
        )

    def create_default_light(
        self,
        *,
        enable_shadows: bool = True,
        direction: wp.vec3f | None = None,
        color: Sequence[float] | wp.vec3f | None = None,
    ) -> None:
        """Create a default directional light for the rendered scene.

        This light replaces any light created before.

        Args:
            enable_shadows: Enable shadow casting for this light. Shadows are
                only rendered when the render config also enables them, i.e.
                ``enable_shadows=True`` here **and**
                ``render_config.enable_shadows=True`` (the latter defaults to
                ``False``); both switches must be set.
            direction: Normalized light direction. If ``None``, defaults to
                normalized ``(-1, 1, -1)`` for a Z-up model, rotated to the
                model's up axis otherwise, so the light always points down.
            color: Linear RGB radiance of the light. If ``None``, defaults to
                white ``(1, 1, 1)``. Changing it does not recompile the render
                kernel.

                .. experimental::

                    The ``color`` argument may change, for example to separate
                    color from intensity, without a formal deprecation cycle.

        .. experimental::

            How this light combines with lights authored on the model may
            change without a formal deprecation cycle.
        """
        self._render_context.create_default_light(enable_shadows=enable_shadows, direction=direction, color=color)

    def set_ambient_light(
        self,
        sky_color: Sequence[float] | wp.vec3f,
        ground_color: Sequence[float] | wp.vec3f | None = None,
    ) -> None:
        """Set the hemispheric ambient light used when ambient lighting is enabled.

        Surfaces facing the model's up axis receive *sky_color*, surfaces facing
        away receive *ground_color*, and other orientations blend between the
        two. The defaults are ``(0.2, 0.2, 0.225)`` and ``(0.05, 0.05, 0.06)``.
        Changing the colors does not recompile the render kernel.

        Args:
            sky_color: Linear RGB ambient radiance from above.
            ground_color: Linear RGB ambient radiance from below. If ``None``,
                *sky_color* is used, which gives uniform ambient light.

        .. experimental::

            This method, its defaults, and how it combines with ambient light
            authored on the model may change without a formal deprecation
            cycle.
        """
        self._render_context.set_ambient_light(sky_color, ground_color)

    def assign_checkerboard_material(
        self,
        *,
        shape_indices: Sequence[int] | np.ndarray,
        resolution: int = 64,
        checker_size: int = 32,
    ) -> None:
        """Assign a gray checkerboard texture material to selected shapes.

        Each call sets the whole selection: the selected shapes show the
        checkerboard and every other shape is untextured. Skinned visual
        meshes keep their textures.

        Args:
            shape_indices: Shape indices that should use the checkerboard texture.
            resolution: Texture resolution [px] (square texture).
            checker_size: Size of each checkerboard square [px].
        """
        self._render_context.assign_checkerboard_material(
            shape_indices=shape_indices, resolution=resolution, checker_size=checker_size
        )

    def sync_deformable_meshes(self, state: State, *, deformable_visuals: DeformableVisuals | None = None) -> None:
        """Synchronize render-only deformable triangle-mesh points from *state*.

        :meth:`update` calls this by default (pass ``sync_deformables=False`` to
        skip it when you already synced). Call it explicitly only when you opt
        out of the automatic sync. Scenes without simulation triangles or visual
        meshes are a no-op. Shape and particle BVHs are refit separately via
        :meth:`~newton.Model.bvh_refit_shapes` and :meth:`~newton.Model.bvh_refit_particles`.
        Deformable visual meshes are skinned from *state* in at most four launches,
        however many worlds were replicated. Supplied visual buffers are consumed as-is;
        update or replay them before this call. Their source state and freshness
        are not checked.

        Args:
            state: Current particle positions and body transforms.
            deformable_visuals: Experimental precomputed visual buffers for this
                model. Share these with a viewer to avoid skinning twice. If
                omitted, skin directly into the camera's reusable point buffer.

        Raises:
            TypeError: If ``deformable_visuals`` is not :class:`~newton.geometry.DeformableVisuals`.
            ValueError: If the buffers belong to another model, or if this camera
                was constructed with :attr:`DeformableSurfaceMode.SIMULATION_ONLY`
                and cannot render them.
            RuntimeError: If supplied visual buffers have never been updated.

        .. experimental::

            The ``deformable_visuals`` argument is experimental.
        """
        if deformable_visuals is not None:
            if not isinstance(deformable_visuals, DeformableVisuals):
                raise TypeError(
                    f"deformable_visuals must be DeformableVisuals, got {type(deformable_visuals).__name__}"
                )
            if deformable_visuals.model is not self._render_context.model:
                raise ValueError("DeformableVisuals was created for another model.")
            deformable_visuals.wait()
        self._render_context.update(state, deformable_visuals)

    @staticmethod
    def _validate_render_array(name: str, array: Any, dtype: Any, device: wp.Device) -> None:
        if not isinstance(array, wp.array):
            raise TypeError(f"{name} must be a Warp array, got {type(array).__name__}.")
        if array.dtype != dtype:
            raise ValueError(f"{name} must have dtype {dtype}, got {array.dtype}.")
        if array.device != device:
            raise RuntimeError(f"{name} must be on the model device ({device}), got {array.device}.")

    def update(
        self,
        state: State,
        camera_transforms: wp.array[wp.transformf] | None = None,
        camera_rays: wp.array4d[wp.vec3f] | None = None,
        *,
        color_image: wp.array3d[wp.uint32] | None = None,
        depth_image: wp.array3d[wp.float32] | None = None,
        forward_depth_image: wp.array3d[wp.float32] | None = None,
        shape_index_image: wp.array3d[wp.uint32] | None = None,
        normal_image: wp.array3d[wp.vec3f] | None = None,
        albedo_image: wp.array3d[wp.uint32] | None = None,
        hdr_color_image: wp.array3d[wp.vec3f] | None = None,
        world_indices: wp.array[wp.int32] | None = None,
        clear_data: ClearData | None = None,
        render_config: RenderConfig | None = None,
        sync_deformables: bool = True,
        deformable_visuals: DeformableVisuals | None = None,
        shape_group: str | None = None,
    ) -> None:
        """Render this camera sensor.

        On a sensor without ``cameras`` or ``sites``, ``camera_transforms`` and
        ``camera_rays`` are required: the number of views is inferred from
        ``camera_transforms.shape[0]``, and all non-``None`` output arrays must have
        shape ``(view_count, height, width)`` matching the ``camera_rays`` image
        dimensions.

        On a bound sensor both are optional: view poses come from *state*, rays from
        the sensor's ray source, and outputs have shape
        ``(view_count, height, width)`` with :attr:`view_count`, :attr:`height`, and
        :attr:`width` of the sensor. Passing ``camera_transforms`` or ``camera_rays``
        overrides the computed poses or rays for this call; every view then clips
        along the given rays.

        On any frame whose geometry moved, refit the model's shape and particle
        BVHs with :meth:`~newton.Model.bvh_refit_shapes` and
        :meth:`~newton.Model.bvh_refit_particles` (both are built initially by
        :meth:`~newton.ModelBuilder.finalize`) before calling this; otherwise the
        render reads stale bounds. With the OptiX backend, build
        :attr:`~newton.Model.optix_shapes` once with ``bvh_build_shapes(state, backend="optix")``
        and refit them with ``bvh_refit_shapes(state, backend="optix")`` instead. Deformable triangle-mesh points are synced from
        *state* automatically (see ``sync_deformables``).

        The camera looks along its local ``-Z`` axis with ``+Y`` up and ``+X``
        right (the USD/OpenGL convention); ``camera_transforms`` place that frame
        in world space. ``camera_rays[..., 0]`` are per-sample ray origins and
        ``camera_rays[..., 1]`` are ray directions, both in camera space.

        Args:
            state: Simulation state with body and particle transforms.
            camera_transforms: World-space camera transform per view [m, rad],
                shape ``(view_count,)`` of ``transformf``, on the model device.
            camera_rays: Camera-space ray origins and directions, shape
                ``(height, width, sample_count, 2)`` of ``vec3f``, on the
                model device. Bundles with ``sample_count > 1`` require
                ``render_config.anti_aliasing`` to be :attr:`AntiAliasing.SSAA`
                or :attr:`AntiAliasing.MSAA`.
            color_image: Output RGBA color buffer (packed ``uint32``).
            depth_image: Output ray-distance depth from each ray origin [m].
            forward_depth_image: Output depth measured from the camera origin
                along its forward axis [m], including per-ray origin offsets.
            shape_index_image: Output shape-index buffer.
            normal_image: Output world-space surface normals.
            albedo_image: Output albedo buffer (packed ``uint32``).
            hdr_color_image: Output linear HDR color buffer.
            world_indices: Optional per-view world selector, shape
                ``(view_count,)``. Defaults to :attr:`view_world` on a sensor
                constructed with ``cameras`` or ``sites``, and otherwise to the
                identity mapping (view ``i`` renders world ``i``). A valid entry is a world index in
                ``[0, model.world_count)``. A
                :class:`~newton.sensors.SensorCamera.WorldRenderFlag` sentinel
                disables the view (``DISABLE_CLEAR`` clears the outputs,
                ``DISABLE_PRESERVE`` leaves them unchanged). Any other value,
                including ``-1`` and indices ``>= model.world_count``, is treated
                as ``DISABLE_CLEAR``.
            clear_data: Clear values for this call. Defaults to
                :attr:`default_clear_data`.
            render_config: Render settings for this call. Defaults to
                :attr:`default_render_config`.
            sync_deformables: Sync simulation surfaces and visual mesh points
                from *state* before rendering. Set ``False`` if you already
                called :meth:`sync_deformable_meshes` this frame.
            deformable_visuals: Experimental precomputed visual buffers for this
                model. If omitted, skin directly into the camera's point buffer.
                Requires ``sync_deformables=True``; otherwise pass the buffers
                to :meth:`sync_deformable_meshes` explicitly. Update or replay
                supplied buffers before rendering; their freshness is not checked.
            shape_group: Shape group in the shape BVH that every view renders in this call, so that cameras sharing a
                sensor can render different groups. ``None`` renders the groups of :meth:`set_shape_group`
                and the constructor, not the default shapes. Requires the Warp backend; see :ref:`shape-groups`.

        Raises:
            ValueError: If ``deformable_visuals`` is given with
                ``sync_deformables=False``, plus the :meth:`sync_deformable_meshes`
                errors when it syncs.
            TypeError: If supplied visual buffers have the wrong type.
            RuntimeError: If supplied visual buffers have never been updated.

        .. experimental::

            The ``deformable_visuals`` argument is experimental. Other camera
            arguments retain their existing API status.
        """
        render_context = self._render_context
        model = render_context.model

        _check_shape_group(self._render_context.model, self.backend, shape_group)
        if not sync_deformables and deformable_visuals is not None:
            raise ValueError("deformable_visuals requires sync_deformables=True")
        if sync_deformables:
            self.sync_deformable_meshes(state, deformable_visuals=deformable_visuals)

        if self._bound:
            self._update_bound(
                state,
                camera_transforms,
                camera_rays,
                color_image=color_image,
                depth_image=depth_image,
                forward_depth_image=forward_depth_image,
                shape_index_image=shape_index_image,
                normal_image=normal_image,
                albedo_image=albedo_image,
                hdr_color_image=hdr_color_image,
                world_indices=world_indices,
                clear_data=clear_data,
                render_config=render_config,
                shape_group=shape_group,
            )
            return
        if camera_transforms is None or camera_rays is None:
            raise ValueError("camera_transforms and camera_rays are required for sensors without cameras or sites")

        self._validate_render_array("camera_transforms", camera_transforms, wp.transformf, model.device)
        if camera_transforms.ndim != 1 or camera_transforms.shape[0] <= 0:
            raise ValueError(f"camera_transforms must have shape (view_count,), got {tuple(camera_transforms.shape)}.")

        self._validate_render_array("camera_rays", camera_rays, wp.vec3f, model.device)
        multisample_shape = camera_rays.ndim == 4 and camera_rays.shape[2] > 0 and camera_rays.shape[3] == 2
        if not multisample_shape or camera_rays.shape[0] <= 0 or camera_rays.shape[1] <= 0:
            raise ValueError(
                f"camera_rays must have shape (height, width, sample_count, 2), got {tuple(camera_rays.shape)}."
            )

        view_count = int(camera_transforms.shape[0])
        # Without an explicit mapping the renderer uses ``world_index == view_index``
        # (no array is built), which is only valid when there are at least as many
        # worlds as views; otherwise it would index past the model's per-world data.
        if world_indices is None and view_count > int(model.world_count):
            raise ValueError(
                f"view_count ({view_count}) exceeds model.world_count ({int(model.world_count)}); "
                "pass an explicit world_indices mapping for the extra views."
            )

        with wp.ScopedTimer("Newton::SensorCamera::update", active=PROFILE_ENABLED, use_nvtx=True, synchronize=True):
            render_context.render(
                state,
                camera_transforms=camera_transforms,
                camera_rays=camera_rays,
                world_indices=world_indices,
                color_image=color_image,
                hdr_color_image=hdr_color_image,
                depth_image=depth_image,
                forward_depth_image=forward_depth_image,
                shape_index_image=shape_index_image,
                normal_image=normal_image,
                albedo_image=albedo_image,
                clear_data=clear_data if clear_data is not None else self.default_clear_data,
                config=render_config if render_config is not None else self.default_render_config,
                **self._shape_group_kwargs(shape_group),
            )

    def _update_bound(
        self,
        state: State,
        camera_transforms,
        camera_rays,
        *,
        world_indices,
        clear_data,
        render_config,
        shape_group,
        **outputs,
    ) -> None:
        render_context = self._render_context
        model = render_context.model

        if camera_transforms is None:
            camera_transforms = self.compute_view_transforms(state, out=self._view_transforms)
        else:
            self._validate_render_array("camera_transforms", camera_transforms, wp.transformf, self.device)
            if tuple(camera_transforms.shape) != (self.view_count,):
                raise ValueError(f"camera_transforms must have shape ({self.view_count},)")

        view_clip = self._view_clip if camera_rays is None else self._view_clip_rays
        if self._clip_override is None:
            wp.launch(
                _gather_view_clip_kernel,
                dim=self.view_count,
                inputs=[self._view_frame, model.camera_clipping_range],
                outputs=[view_clip],
                device=self.device,
            )

        if world_indices is None:
            world_indices = self.view_world

        ray_kwargs: dict[str, Any] = {"image_size": (self.width, self.height)}
        if camera_rays is not None:
            self._validate_render_array("camera_rays", camera_rays, wp.vec3f, self.device)
            shape = tuple(camera_rays.shape)
            if len(shape) != 4 or shape[:2] != (self.height, self.width) or shape[2] <= 0 or shape[3] != 2:
                raise ValueError(
                    f"camera_rays must have shape ({self.height}, {self.width}, sample_count, 2), got {shape}"
                )
            ray_kwargs["sample_count"] = shape[2]
        else:
            # Camera views without their own bundle project rays from their intrinsics in the
            # kernel; site views need rays.
            missing = np.flatnonzero((self._view_bundle_np < 0) & (self._view_lens_np != int(CameraLensType.PINHOLE)))
            if len(missing):
                labels = sorted({self._frame_labels[int(self._view_frame_np[v])] for v in missing})
                raise RuntimeError(f"No rays for sites {labels}; call set_camera_rays() first")
            camera_rays = self._camera_rays
            # Only pinhole views can lack a bundle here; sites index shapes, not cameras.
            if np.any(self._view_bundle_np < 0):
                self._compute_pinhole_params(self._view_pinhole)
            ray_kwargs.update(
                sample_count=self.sample_count,
                view_ray_bundle=self._view_ray_bundle,
                view_pinhole=self._view_pinhole,
            )

        with wp.ScopedTimer("Newton::SensorCamera::update", active=PROFILE_ENABLED, use_nvtx=True, synchronize=True):
            render_context.render(
                state,
                camera_transforms=camera_transforms,
                camera_rays=camera_rays,
                world_indices=world_indices,
                view_clip=view_clip,
                **self._shape_group_kwargs(shape_group),
                clear_data=clear_data if clear_data is not None else self.default_clear_data,
                config=render_config if render_config is not None else self.default_render_config,
                **ray_kwargs,
                **outputs,
            )
