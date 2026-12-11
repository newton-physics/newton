# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import copy
import enum
import hashlib
import math
import os
import re
import sys
import warnings
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

import numpy as np
import warp as wp

import newton
from newton.utils import compute_world_offsets, solidify_mesh

from ..core.host_transform import (
    quat_rotate_rows,
    transform_add_translation,
    transform_from_array,
    transform_multiply,
    transform_to_matrix,
)
from ..core.types import MAXVAL, Axis
from ..exceptions import NewtonWarning
from .kernels import (
    build_active_particle_mask,
    compact,
    compute_hydro_contact_surface_lines,
    estimate_world_extents,
    flag_changed_floats,
    flag_changed_vec3s,
    repack_shape_colors,
    repack_shape_opacities,
    transform_points,
)
from .utils import OPAQUE_OPACITY_THRESHOLD

if TYPE_CHECKING:
    from ..solvers.solver import SolverBase

MAX_TRIANGLE_OPACITY_GROUPS = 32
MAX_TRIANGLE_APPEARANCE_GROUPS = MAX_TRIANGLE_OPACITY_GROUPS
_DEFAULT_TRIANGLE_COLOR = (0.7, 0.5, 0.3)

#: Sentinel layer id used when no user-defined layer has been activated.
#: Preserves the legacy behavior of unprefixed object names so that existing
#: examples, tests, and viewer backends keep working unchanged.
_DEFAULT_LAYER_ID = "__default__"

#: Fields that configure a layer itself rather than model/runtime state.
_LAYER_CONFIG_FIELDS = frozenset(("layer_id", "visible", "xform"))

# Shared inventories keep reset preservation and GUI change tracking aligned.
_LAYER_DISPLAY_OPTIONS = {
    "sdf_margin_mode",
    "contact_mode_eps_force",
    "contact_mode_eps_velocity",
    "contact_viz_scale",
    "contact_normal_scale",
    "gaussians_max_points",
}
_GLOBAL_DISPLAY_OPTIONS = (
    "show_ui",
    "vsync",
    "_paused",
    "camera_speed",
    "camera_slowdown",
    "show_contact_pairs",
    "show_contact_lines",
    "show_contact_labels",
    "contact_selection_only",
)
_RENDERER_DISPLAY_OPTIONS = (
    "draw_sky",
    "draw_shadows",
    "draw_wireframe",
    "draw_edges",
    "wireframe_line_width",
    "_light_color",
    "sky_upper",
    "sky_lower",
    "arrow_scale",
    "joint_scale",
    "com_scale",
    "contact_arrow_scale",
    "contact_normal_max_pixels",
    "contact_force_max_pixels",
    "contact_disk_scale",
)

_VIEWER_PATH_COMPONENT_RE = re.compile(r"[^A-Za-z0-9_]")


def _viewer_path_component(value: object) -> str:
    """Return a stable viewer path component that is also valid in USD."""
    component = _VIEWER_PATH_COMPONENT_RE.sub("_", str(value)).strip("_")
    return component or "unnamed"


def _mesh_texture_uvs(mesh: newton.Mesh) -> np.ndarray | None:
    """Return authored UVs with the mesh's affine texture transform applied."""
    uvs = mesh._uvs
    texture_transform = mesh.texture_transform
    if uvs is None or mesh.texture is None or texture_transform == ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)):
        return uvs
    transform = np.asarray(texture_transform, dtype=uvs.dtype)
    return uvs @ transform[:, :2].T + transform[:, 2]


class Layer:
    """Container holding per-model viewer state for one layer.

    A layer represents the rendering output of a single model/solver inside
    a viewer. The layer owns the model reference, all shape-instance batches,
    contact/joint/COM caches, world offsets, visibility toggles, and any
    other state that is normally bound to one model.

    Each layer carries a ``visible`` flag, a per-layer rendering ``xform``
    (applied to every drawn position/orientation in the layer; defaults to
    the identity transform so layers overlay), and a stable ``layer_id``
    string used as a prefix for every backend object name emitted while the
    layer is active. The prefix prevents name collisions when more than one
    layer logs into the same backend.

    Layers are managed by :class:`ViewerBase`. Use
    :meth:`ViewerBase.activate` to switch which layer receives subsequent
    ``set_model`` / ``log_state`` / ``log_*`` calls; use
    :meth:`ViewerBase.set_layer_visible` to toggle visibility and
    :meth:`ViewerBase.set_layer_transform` to position layers independently
    (e.g. overlay vs. side-by-side vs. rotated comparison).
    """

    def __init__(self, layer_id: str):
        """Initialize an empty layer.

        Args:
            layer_id: Stable identifier used as a name prefix for objects
                logged while this layer is active.
        """
        self.layer_id = layer_id
        self.visible = True
        self.xform: wp.transform = wp.transform_identity()

    @property
    def name_prefix(self) -> str:
        """Backend-name prefix applied to every logged object in this layer.

        Whitespace in ``layer_id`` is replaced with underscores so the
        prefix remains a valid path segment in backends that disallow
        spaces (e.g. USD prim paths). The original ``layer_id`` (with any
        spaces) is still used for UI display.

        Returns:
            Empty string for the default sentinel layer (preserves legacy
            unprefixed paths), otherwise ``"/layers/<sanitized_layer_id>"``.
        """
        if self.layer_id == _DEFAULT_LAYER_ID:
            return ""
        sanitized = "_".join(self.layer_id.split())
        return f"/layers/{sanitized}"


class ViewerBase(ABC):
    class SDFMarginMode(enum.IntEnum):
        """Controls which offset surface is visualized for SDF debug wireframes."""

        OFF = 0
        """Do not draw SDF margin debug wireframes."""

        MARGIN = 1
        """Wireframe at ``shape_margin`` only."""

        MARGIN_GAP = 2
        """Wireframe at ``shape_margin`` + ``shape_gap`` (outer contact threshold), not gap alone."""

    _supports_deformable_visual_meshes = False

    def __init__(self):
        """Initialize shared viewer state and rendering caches."""
        self.time = 0.0
        self.device = wp.get_device()
        self._deferred_simulation_stream: wp.Stream | None = None
        self._deferred_simulation_raw_stream: Any | None = None
        self._deferred_simulation_cuda_runtime: Any | None = None
        self._deferred_simulation_in_flight = False
        self.picking_enabled = True
        self._camera_speed = 4.0
        self._rendering_paused = False
        self.show_contact_pairs = False
        """Draw contact mode disks at both witness points of each rigid contact.

        Defaults to ``False``; :class:`~newton.viewer.ViewerGL` defaults to ``True``,
        including in headless mode.

        .. experimental::
        """
        self.show_contact_lines = True
        """Connect paired witness points with a line while :attr:`show_contact_pairs` is enabled.

        .. experimental::
        """
        # Built-in display controls record explicit edits for example switching.
        # Constructor defaults must not become preferences for later examples.
        # Contact force scale is stored as a gain relative to model calibration.
        self._display_options_user: dict[str, Any] = {}

        # Layer registry. The default layer is always present and has an
        # empty name prefix to keep backward compatibility for code that
        # never calls activate().
        self._layers: dict[str, Layer] = {}
        self._active_layer_id: str = _DEFAULT_LAYER_ID
        self._layers[_DEFAULT_LAYER_ID] = Layer(_DEFAULT_LAYER_ID)

        # All model-dependent state is initialized by clear_model()
        self.clear_model()
        self._layer_runtime_fields = self._snapshot_layer_runtime_fields(self.layer)

    def __getattr__(self, name: str) -> Any:
        """Fallback for active layer fields not yet loaded on the viewer."""
        if not name.startswith("__"):
            layers = self.__dict__.get("_layers")
            active_layer_id = self.__dict__.get("_active_layer_id")
            if layers is not None and active_layer_id in layers:
                layer = layers[active_layer_id]
                if hasattr(layer, name):
                    return getattr(layer, name)
        raise AttributeError(f"{type(self).__name__!s} object has no attribute {name!r}")

    def __setattr__(self, name: str, value: Any) -> None:
        """Keep active layer-owned fields synchronized on writes."""
        object.__setattr__(self, name, value)
        layer_runtime_fields = self.__dict__.get("_layer_runtime_fields")
        if layer_runtime_fields is None or name not in layer_runtime_fields:
            return
        layers = self.__dict__.get("_layers")
        active_layer_id = self.__dict__.get("_active_layer_id")
        if layers is not None and active_layer_id in layers:
            setattr(layers[active_layer_id], name, value)

    @contextmanager
    def _track_display_options(self) -> Iterator[None]:
        """Remember display changes made during a GUI draw, not scene defaults."""
        names = _LAYER_DISPLAY_OPTIONS | {"contact_force_scale"}
        owners = [(self, [name for name in vars(self.layer) if name.startswith("show_") or name in names])]
        owners.append((self, _GLOBAL_DISPLAY_OPTIONS))
        owners.append((getattr(self, "camera", None), ("fov", "near", "far")))
        owners.append((getattr(self, "renderer", None), _RENDERER_DISPLAY_OPTIONS))
        before = [
            (owner, name, copy.deepcopy(getattr(owner, name)))
            for owner, fields in owners
            for name in fields
            if hasattr(owner, name)
        ]
        try:
            yield
        finally:
            for owner, name, previous in before:
                value = getattr(owner, name)
                if not np.array_equal(value, previous):
                    if name == "contact_force_scale":
                        value /= max(self._contact_force_scale_default, 1e-12)
                    self._display_options_user[name] = copy.deepcopy(value)

    @staticmethod
    def _apply_attrs(target: Any, values: dict[str, Any]) -> None:
        """Apply a saved set of display attributes to its owner."""
        for name, value in values.items():
            setattr(target, name, value)

    def _edit_display_option(self, target: Any, name: str, widget: Callable, label: str, *args) -> None:
        """Apply a widget's value and remember only explicit user edits."""
        changed, value = widget(label, getattr(target, name), *args)
        setattr(target, name, value)
        if changed:
            self._display_options_user[name] = value

    @contextmanager
    def _preserve_display_options(self, *, switching: bool = False) -> Iterator[None]:
        """Restore reset state, or explicit display choices when entering a new example."""
        user_options = self._display_options_user
        option_names = _LAYER_DISPLAY_OPTIONS | {"visible"}
        saved = {
            layer_id: {
                name: value
                for name, value in vars(layer).items()
                if name.startswith("show_") or name in option_names or name in user_options
            }
            for layer_id, layer in self.layers.items()
        }
        force_gains = {
            layer_id: layer.contact_force_scale / layer._contact_force_scale_default
            for layer_id, layer in self.layers.items()
        }
        active_id = self.layer.layer_id
        defaults = {name: value for name, value in saved.get(active_id, {}).items() if name != "visible"}
        globals_saved = {
            name: user_options[name] if switching else getattr(self, name)
            for name in _GLOBAL_DISPLAY_OPTIONS
            if hasattr(self, name) and (not switching or name in user_options)
        }
        camera = getattr(self, "camera", None)
        # Reset keeps the navigated view; switching retains only explicit projection edits.
        camera_saved = {
            name: copy.deepcopy(user_options[name] if switching else getattr(camera, name))
            for name in ("fov", "near", "far", "pos", "pitch", "yaw", "pivot")
            if hasattr(camera, name) and (not switching or (name in ("fov", "near", "far") and name in user_options))
        }
        renderer = getattr(self, "renderer", None)
        # Include recorded names directly so new controls need no switch allowlist.
        render_saved = {
            name: copy.deepcopy(user_options[name] if switching else getattr(renderer, name))
            for name in (*_RENDERER_DISPLAY_OPTIONS, *user_options)
            if hasattr(renderer, name) and (not switching or name in user_options)
        }
        try:
            yield
        finally:
            for layer_id, layer in self.layers.items():
                if switching:
                    options = {name: value for name, value in user_options.items() if hasattr(layer, name)}
                    if "contact_force_scale" in user_options:
                        options["contact_force_scale"] = (
                            layer._contact_force_scale_default * user_options["contact_force_scale"]
                        )
                else:
                    options = dict(saved.get(layer_id, defaults))
                    options["contact_force_scale"] = layer._contact_force_scale_default * force_gains.get(
                        layer_id, force_gains.get(active_id, 1.0)
                    )
                for name, value in options.items():
                    setattr(layer, name, value)
                    if layer is self.layer and name != "visible":
                        setattr(self, name, value)
                layer.model_changed = True
                if layer is self.layer:
                    self.model_changed = True
            self._apply_attrs(self, globals_saved)
            camera = getattr(self, "camera", None)
            if camera is not None:
                self._apply_attrs(camera, camera_saved)
            self._apply_attrs(getattr(self, "renderer", None), render_saved)

    @staticmethod
    def _snapshot_layer_runtime_fields(layer: Layer) -> frozenset[str]:
        """Return the allowlist of per-layer runtime fields from ``layer``."""
        return frozenset(name for name in layer.__dict__ if name not in _LAYER_CONFIG_FIELDS)

    def _validate_layer_runtime_fields(self, layer: Layer) -> None:
        layer_runtime_fields = self.__dict__.get("_layer_runtime_fields")
        if layer_runtime_fields is None:
            return
        actual = self._snapshot_layer_runtime_fields(layer)
        if actual != layer_runtime_fields:
            missing = sorted(layer_runtime_fields - actual)
            unexpected = sorted(actual - layer_runtime_fields)
            details = []
            if missing:
                details.append(f"missing: {missing}")
            if unexpected:
                details.append(f"unexpected: {unexpected}")
            raise RuntimeError(
                "Layer runtime fields must be initialized consistently by _init_layer_state()"
                + (f" ({'; '.join(details)})" if details else "")
            )

    def _save_active_layer_state(self) -> None:
        layers = self.__dict__.get("_layers")
        active_layer_id = self.__dict__.get("_active_layer_id")
        if layers is None or active_layer_id not in layers:
            return
        layer = layers[active_layer_id]
        obj_dict = self.__dict__
        layer_runtime_fields = self.__dict__.get("_layer_runtime_fields")
        if layer_runtime_fields is None:
            layer_runtime_fields = self._snapshot_layer_runtime_fields(layer)
        for name in layer_runtime_fields:
            if name in obj_dict:
                setattr(layer, name, obj_dict[name])

    def _load_layer_state(self, layer: Layer) -> None:
        layer_runtime_fields = self.__dict__.get("_layer_runtime_fields")
        if layer_runtime_fields is None:
            layer_runtime_fields = self._snapshot_layer_runtime_fields(layer)
        for name in layer_runtime_fields:
            object.__setattr__(self, name, getattr(layer, name))

    # ------------------------------------------------------------------
    # Layer management
    # ------------------------------------------------------------------

    @property
    def layer(self) -> Layer:
        """The currently active :class:`Layer`.

        Returns:
            Layer: The layer that subsequent ``set_model`` / ``log_*``
            calls will be routed into. Always non-None: the default layer
            is created automatically.
        """
        return self._layers[self._active_layer_id]

    @property
    def layers(self) -> dict[str, Layer]:
        """All registered layers keyed by layer id.

        Returns:
            dict[str, Layer]: Mapping from layer id to layer object.
            Includes the internal default layer; callers iterating for UI
            display typically want to filter it out via
            :attr:`Layer.layer_id`.
        """
        return self._layers

    def activate(self, layer_id: str) -> Layer:
        """Activate a layer; create it on first use.

        Switches the "current write target" of the viewer. After this call,
        every subsequent :meth:`set_model`, :meth:`log_state`,
        :meth:`log_contacts`, and other ``log_*`` invocation is routed into
        the activated layer without changing call sites. Object names sent
        to backends are automatically prefixed with ``/layers/<layer_id>``
        so multiple layers can render simultaneously without name clashes.

        The state of each layer (model, shape batches, caches, visibility
        toggles) lives on the :class:`Layer` object and remains available
        when the layer is activated again.

        A typo creates a new layer. Use :attr:`layers` to inspect registered
        ids when activating user-provided names.

        Args:
            layer_id: Stable identifier for the layer. Re-activates an
                existing layer when the id is already known.

        Returns:
            Layer: The activated layer object.
        """
        if not isinstance(layer_id, str) or not layer_id:
            raise ValueError("layer_id must be a non-empty string")
        if layer_id == _DEFAULT_LAYER_ID:
            raise ValueError(f"{_DEFAULT_LAYER_ID!r} is reserved for the viewer's internal default layer")
        if layer_id == self._active_layer_id and layer_id in self._layers:
            return self._layers[layer_id]

        self._save_active_layer_state()
        if layer_id not in self._layers:
            layer = Layer(layer_id)
            self._init_layer_state(layer)
            self._validate_layer_runtime_fields(layer)
            self._layers[layer_id] = layer

        self._active_layer_id = layer_id
        self._load_layer_state(self._layers[layer_id])
        return self._layers[layer_id]

    def remove_layer(self, layer_id: str) -> None:
        """Remove a layer and all its associated render state.

        Destroys every backend object (meshes, instancers, lines, arrows,
        wireframes, …) that the removed layer owns so the layer stops
        rendering immediately and no GPU resources leak. If the removed
        layer is currently active, the default layer is re-activated. The
        internal default layer cannot be removed.

        Args:
            layer_id: Identifier of the layer to remove.

        Raises:
            KeyError: If the layer id is not registered.
        """
        if layer_id == _DEFAULT_LAYER_ID:
            raise ValueError("Cannot remove the default layer")
        if layer_id not in self._layers:
            raise KeyError(f"Unknown layer: {layer_id}")

        prev_active = self._active_layer_id
        if prev_active == layer_id:
            prev_active = _DEFAULT_LAYER_ID

        # Activate the to-be-removed layer so ``_is_layer_owned_path``
        # matches its objects, then drop its model — backend ``clear_model``
        # overrides destroy only resources owned by the active layer.
        if self._active_layer_id != layer_id:
            self.activate(layer_id)
        # ``clear_model`` is the canonical "free everything this layer
        # owns" entry point and is overridden by backends (e.g. ViewerGL)
        # to destroy GL handles for meshes/instancers/lines/wireframes.
        self.clear_model()

        # Move off the removed layer before deleting its registry entry.
        if prev_active == _DEFAULT_LAYER_ID:
            self._active_layer_id = _DEFAULT_LAYER_ID
            self._load_layer_state(self._layers[_DEFAULT_LAYER_ID])
        else:
            self.activate(prev_active)
        del self._layers[layer_id]

    def clear_all_layers(self) -> None:
        """Reset all model-dependent state across every registered layer.

        This is the whole-scene counterpart to :meth:`clear_model`, which is
        intentionally scoped to the active layer. Use this when discarding an
        entire viewer scene, such as when the example browser switches to a
        different example.
        """
        for layer_id in [lid for lid in self._layers if lid != _DEFAULT_LAYER_ID]:
            self.remove_layer(layer_id)
        self.clear_model()

    def set_layer_visible(self, layer_id: str, visible: bool) -> None:
        """Set the visibility of a layer.

        When a layer is hidden, every object it owns is sent to the backend
        with ``hidden=True`` on the next ``log_state`` / ``log_contacts``
        cycle. The layer state is preserved so toggling back on restores
        the previous rendering.

        Args:
            layer_id: Identifier of the layer to toggle.
            visible: ``True`` to show the layer, ``False`` to hide it.
        """
        if layer_id not in self._layers:
            raise KeyError(f"Unknown layer: {layer_id}")
        self._layers[layer_id].visible = bool(visible)
        # Re-send appearance data for the active layer on its next log_state;
        # visibility itself is emitted by the regular per-frame log_* calls.
        if layer_id == self._active_layer_id:
            self.model_changed = True

    def set_layer_transform(
        self,
        layer_id: str,
        xform: wp.transform | tuple[float, float, float] | list[float] | wp.vec3,
    ) -> None:
        """Set a per-layer rendering transform.

        The transform is applied to every drawn position/orientation in the
        layer (shapes, contacts, joints, COM markers, inertia boxes,
        hydroelastic contact surfaces, visual meshes, gaussians, SDF margin wireframes).
        It is independent of the per-world spacing controlled by
        :meth:`set_world_offsets`: layer transforms reposition a whole
        layer (e.g. an entire solver's view in a multi-solver comparison)
        while world offsets space worlds *within* a model. The two compose
        — the world offset is applied first, then the layer transform.

        Pass :func:`wp.transform_identity` to make a layer overlay with the
        others (the default). Pass a translated transform to lay layers
        out side-by-side, or include a rotation to compare from different
        viewing angles. As a convenience, a plain vec3/tuple/list is
        accepted and treated as a pure translation.

        Args:
            layer_id: Identifier of the layer to position.
            xform: Layer transform, or a translation [m] as a tuple, list, or
                :class:`wp.vec3` (pure translation, identity rotation).

        Raises:
            KeyError: If the layer id is not registered.
            TypeError: If ``xform`` is not a :class:`wp.transform`,
                :class:`wp.vec3`, or 3-element translation.
        """
        if layer_id not in self._layers:
            raise KeyError(f"Unknown layer: {layer_id}")
        type_error = "xform must be a wp.transform, wp.vec3, or 3-element translation tuple/list"
        if isinstance(xform, (list, tuple)):
            if len(xform) != 3:
                raise TypeError(type_error)
            xform = wp.transform(
                wp.vec3(float(xform[0]), float(xform[1]), float(xform[2])),
                wp.quat_identity(),
            )
        elif isinstance(xform, wp.vec3):
            xform = wp.transform(xform, wp.quat_identity())
        elif not isinstance(xform, wp.transform):
            raise TypeError(type_error)
        self._layers[layer_id].xform = xform
        self._layers[layer_id].model_changed = True
        if layer_id == self._active_layer_id:
            self.model_changed = True

    @staticmethod
    def _is_identity_transform(xform: wp.transform) -> bool:
        return (
            xform.p[0] == 0.0
            and xform.p[1] == 0.0
            and xform.p[2] == 0.0
            and xform.q[0] == 0.0
            and xform.q[1] == 0.0
            and xform.q[2] == 0.0
            and xform.q[3] == 1.0
        )

    def _apply_layer_transform_to_points(self, points: wp.array[wp.vec3]) -> wp.array[wp.vec3]:
        if self._is_identity_transform(self.layer.xform):
            return points
        transformed = wp.empty(len(points), dtype=wp.vec3, device=self.device)
        wp.launch(
            transform_points,
            dim=len(points),
            inputs=[points, self.layer.xform],
            outputs=[transformed],
            device=self.device,
        )
        return transformed

    def _qualify(self, name: str | None) -> str | None:
        """Prefix a backend object name with the active layer's namespace.

        Idempotent: when the name is already qualified with the active
        layer's prefix (e.g. because an internal caller already qualified
        it before forwarding through a public ``log_*`` method), the name
        is returned unchanged. Names targeting a *different* layer's
        namespace (``/layers/<other>/...``) are also returned unchanged,
        which lets layer-aware backends address other layers explicitly.

        Returns ``name`` unchanged when no user-defined layer is active so
        legacy code paths (and existing snapshot files / USD layers / Rerun
        entity paths) remain identical.

        Args:
            name: Object path/name. ``None`` is passed through unchanged.

        Returns:
            The qualified name, or ``None`` if ``name`` was ``None``.
        """
        if name is None:
            return None
        prefix = self.layer.name_prefix
        if not prefix:
            return name
        # Already qualified (with the active layer's prefix or any other
        # layer's prefix) — do not double-qualify.
        if name == prefix or name.startswith(prefix + "/") or name.startswith("/layers/"):
            return name
        return f"{prefix}{name}" if name.startswith("/") else f"{prefix}/{name}"

    def _layer_force_hidden(self) -> bool:
        """Return True when objects of the active layer must be force-hidden."""
        return not self.layer.visible

    def is_running(self) -> bool:
        """Report whether the viewer backend should keep running.

        Returns:
            bool: True while the viewer should continue rendering.
        """
        return True

    def is_paused(self) -> bool:
        """Report whether the viewer is currently paused.

        Returns:
            bool: True when simulation stepping is paused.
        """
        return False

    def should_step(self) -> bool:
        """Report whether the loop should advance one step.

        Returns:
            bool: True when the simulation should step forward.
        """
        return not self.is_paused()

    def is_rendering_paused(self) -> bool:
        """Report whether updates to the displayed image are paused.

        This is independent of simulation pause (:meth:`is_paused`). Backends
        without rendering-pause support always return ``False``.

        Returns:
            bool: True when updates to the displayed image are paused.
        """
        return self._rendering_paused

    def set_rendering_paused(self, paused: bool) -> None:
        """Freeze or resume the displayed image without changing simulation pause.

        Supported by :class:`~newton.viewer.ViewerGL`,
        :class:`~newton.viewer.ViewerRTX`, and :class:`~newton.viewer.ViewerOptix`,
        including headless mode. Press ``V`` to toggle it in their windows.
        Continue calling :meth:`begin_frame`, logging state,
        and :meth:`end_frame` while paused to process events and UI. Resume
        displays the latest state, without replaying intermediate updates.

        Paused capture returns the frozen image; before an image exists it
        raises ``RuntimeError``. Frame budgets still count viewer-loop frames.
        Clearing the model invalidates the image but preserves rendering pause.

        Backends without rendering-pause support ignore this method.

        Args:
            paused: Whether to pause rendering.
        """
        return None

    def is_key_down(self, key: str | int) -> bool:
        """Default key query API. Concrete viewers can override.

        Args:
            key: Key identifier (string or backend-specific code)

        Returns:
            bool: Always False by default.
        """
        return False

    def clear_model(self) -> None:
        """Reset all model-dependent state to defaults.

        Called from ``__init__`` to establish initial values and whenever the
        current model needs to be discarded (e.g. before :meth:`set_model` or
        when switching examples).

        When more than one layer is active, only resources owned by the
        currently active layer are released — other layers remain intact.
        """
        self._init_layer_state(self.layer)
        self._validate_layer_runtime_fields(self.layer)
        self._load_layer_state(self.layer)

    def _is_layer_owned_path(self, name: str) -> bool:
        """Return True when ``name`` was generated by the active layer.

        Backend ``clear_model`` overrides use this predicate to decide which
        cached backend objects belong to the active layer and may be safely
        destroyed when the layer's model is cleared. Names emitted from the
        default sentinel layer (which has no prefix) are matched by
        excluding any ``/layers/...`` prefix.

        Args:
            name: Backend object name (path).

        Returns:
            bool: True if the object belongs to the active layer.
        """
        prefix = self.layer.name_prefix
        if prefix:
            return name.startswith(prefix + "/") or name == prefix
        # Default layer: own unprefixed names and any orphaned "/layers/..."
        # path that no registered named layer claims.
        return not any(
            layer_id != _DEFAULT_LAYER_ID and (name == layer.name_prefix or name.startswith(layer.name_prefix + "/"))
            for layer_id, layer in self._layers.items()
        )

    def _init_layer_state(self, layer: Layer) -> None:
        """Initialize all per-model attributes to defaults on ``layer``.

        Split out from :meth:`clear_model` so :meth:`activate` can spin up a
        fresh layer's state without invoking backend-specific overrides of
        ``clear_model`` (which destroy resources that belong to other,
        still-live layers).
        """
        layer.model = None
        layer._inspection_components: dict[str, Any] = {}
        layer.model_changed = True
        layer._last_state = None

        # Shape instance batches (shape hash -> ShapeInstances)
        layer._shape_instances = {}
        layer._triangle_appearance_groups: (
            list[tuple[str, wp.array[wp.int32], tuple[float, float, float], float]] | None
        ) = None
        layer._triangle_appearance_signature: tuple[int, str] | None = None
        layer._triangle_color_cached: wp.array[wp.vec3] | None = None
        layer._triangle_opacity_cached: wp.array[wp.float32] | None = None
        layer._triangle_color_change_flag: wp.array[wp.int32] | None = None
        layer._triangle_opacity_change_flag: wp.array[wp.int32] | None = None
        # Inertia box wireframe line vertices (12 lines per body)
        layer._inertia_box_points0 = None
        layer._inertia_box_points1 = None
        layer._inertia_box_colors = None

        # Geometry mesh cache (geometry hash -> mesh path)
        layer._geometry_cache: dict[int, str] = {}

        # Contact normal vertices
        layer._contact_points0 = None
        layer._contact_points1 = None
        layer._contact_opposing_points = None
        layer._last_contacts = None
        layer._last_contact_state = None
        layer._last_contact_observables = None
        layer._last_observables = None

        # Contact disks (for contact mode color-coding)
        layer._contact_disk_mesh: str | None = None
        layer._contact_disk_xforms: wp.array | None = None
        layer._contact_disk_scales: wp.array | None = None
        layer._contact_disk_colors: wp.array | None = None

        # Contact force vertices
        layer._contact_force_starts: wp.array | None = None
        layer._contact_force_ends: wp.array | None = None

        # Joint basis line vertices (3 lines per joint)
        layer._joint_points0 = None
        layer._joint_points1 = None
        layer._joint_colors = None

        # Center-of-mass visualization
        layer._com_positions = None
        layer._com_colors = None

        # World offset support
        layer.world_offsets = None
        # Deformable visual data and transformed viewer buffers.
        layer._deformable_visuals: newton.geometry.DeformableVisuals | None = None
        layer._deformable_visuals_explicit = False
        layer._deformable_visual_mesh_names: dict[int, str] = {}
        layer._deformable_visual_textures: dict[str, np.ndarray | None] = {}
        layer._deformable_visual_mesh_scratch: dict[int, tuple[wp.array, wp.array]] = {}
        layer._user_spacing: tuple[float, float, float] | None = None
        layer._visible_worlds: set[int] | None = None
        layer._visible_worlds_mask: wp.array | None = None

        # Characteristic body size in world units, used to auto-scale
        # visualization helpers (contact arrows, joint axes, COM markers).
        # Set in :meth:`set_model` from :meth:`_estimate_scene_scale`; falls
        # back to 1.0 when no dynamic shapes are present.
        layer.scene_scale: float = 1.0

        # Display options
        layer.show_joints = False
        layer.show_com = False
        layer.show_particles = False
        layer.show_contacts = False
        layer.show_contact_normals = True
        layer.show_contact_disks = True  # Contact modes use CONTACT_F solver observable when available.
        layer.show_contact_forces = True  # Force arrows require CONTACT_F solver observable.
        layer.show_springs = False
        layer.show_triangles = True
        layer.show_deformable_visual_meshes = self._supports_deformable_visual_meshes
        layer.show_gaussians = False
        layer.show_collision = False
        layer.show_visual = True
        layer.show_ground = True
        layer.show_static = False
        layer.show_inertia_boxes = False
        layer.show_hydro_contact_surface = False
        layer.sdf_margin_mode: ViewerBase.SDFMarginMode = ViewerBase.SDFMarginMode.OFF

        # Thresholds for contact disk coloring (determining open/sticking/sliding contact modes)
        layer.contact_mode_eps_force = 1e-4
        layer.contact_mode_eps_velocity = 1e-3

        # Scaling parameters for the contact visualization
        # Note: contact_viz_scale is relative to the smaller shape in each contact pair.
        layer.contact_viz_scale = 1.0
        layer.contact_normal_scale = 1.0
        layer.contact_force_scale = 0.5  # Length of contact force arrows, w.r.t. contact normal arrows
        layer._contact_viz_scale_default = layer.contact_viz_scale
        layer._contact_force_scale_default = layer.contact_force_scale

        layer.gaussians_max_points = 100_000  # Max number of points to visualize per gaussian

        # Hydroelastic contact surface line cache
        layer._hydro_surface_line_starts: wp.array | None = None
        layer._hydro_surface_line_ends: wp.array | None = None
        layer._hydro_surface_line_colors: wp.array | None = None

        # Per-shape color buffer and indexing
        layer.model_shape_color: wp.array[wp.vec3] = None
        layer.model_shape_opacity: wp.array[wp.float32] = None
        layer._shape_to_slot: np.ndarray | None = None
        layer._slot_to_shape: np.ndarray | None = None
        layer._slot_to_shape_wp: wp.array | None = None
        layer._shape_instance_arrays: dict[str, wp.array] = {}
        layer._shape_to_batch: list[ViewerBase.ShapeInstances | None] | None = None
        # Render geometry of each variant shape and the variant rows, cached for variant selections.
        layer._variant_shape_render: dict[int, tuple[int, str, int, wp.vec4, bool]] | None = None
        layer._variant_shape_render_args: tuple[np.ndarray, ...] = ()
        layer._variant_shape_types: np.ndarray | None = None
        layer._variant_row_shapes: np.ndarray | None = None
        layer._variant_row_body: np.ndarray | None = None
        layer._variant_row_world: np.ndarray | None = None
        layer._texture_sdf_host: np.ndarray | None = None
        layer._shape_transparent_mask: np.ndarray | None = None
        layer._shape_batches_have_transparency: bool = False

        # Isomesh cache for SDF collision visualization
        layer._isomesh_cache: dict[int, newton.Mesh | None] = {}

        # Gaussian shapes rendered as point clouds (skipped by the mesh instancing pipeline).
        # Each entry is (name, gaussian, parent_body, shape_xform, world_index, flags, is_static).
        layer._gaussian_instances: list[tuple[str, newton.Gaussian, int, wp.transform, int, int, bool]] = []
        layer._sdf_isomesh_instances: dict[int, ViewerBase.ShapeInstances] = {}
        layer._sdf_isomesh_populated: bool = False
        layer._shape_sdf_index_host: np.ndarray | None = None

        # SDF margin visualization (wireframe edges).
        # Mesh cache: keyed by (geo_type, geo_scale, geo_src_id, offset).
        # Vertex-data cache: keyed by (id(mesh), color) — avoids redundant
        #   edge extraction when the same mesh appears on multiple shapes.
        # Edge caches: per-mode dict of
        #   {shape_idx: (vertex_data, body_idx, shape_xf, world_idx)}.
        # Keeping separate per-mode caches lets mode toggling reuse GPU VBOs.
        layer._sdf_margin_mesh_cache: dict[tuple, newton.Mesh | None] = {}
        layer._sdf_margin_vdata_cache: dict[tuple, np.ndarray] = {}
        layer._sdf_margin_edge_caches: dict[
            ViewerBase.SDFMarginMode, dict[int, tuple[np.ndarray, int, np.ndarray, int]]
        ] = {}

        self._init_extra_layer_state(layer)

    def _init_extra_layer_state(self, layer: Layer) -> None:
        """Hook for backends to initialize additional per-layer attributes."""
        return

    def set_control(self, control: newton.Control | None) -> None:
        """Set the Control inspected in the active viewer layer.

        Call after :meth:`set_model`. Retains a reference without copying arrays
        or changing other inspected components. Clearing or replacing the Model
        clears this reference. ViewerGL exposes the inputs in its inspector;
        other backends retain the reference without adding a GUI.

        Args:
            control: Application-owned inputs, or None to clear them. Supported
                inputs are editable while running or paused at the live frame.

        Raises:
            RuntimeError: No model has been set.
            ValueError: An array declared by the active Model has a different
                row count or device, for example because ``control`` was
                created by another Model.

        .. experimental::
        """
        if control is not None:
            self._check_control_layout(control)
        self._set_inspection_component("control", control)

    def _check_control_layout(self, control: newton.Control) -> None:
        """Reject a Control whose declared arrays do not match the active Model's rows and device."""
        model = self.model
        if model is None:
            raise RuntimeError("Call set_model() before setting inspection components.")
        from .viewer_history import _component_arrays  # noqa: PLC0415

        for name, array in _component_arrays(control, model=model).items():
            spec = model._attribute_spec(name)
            rows = model._attribute_frequency_count(spec.frequency) * spec.row_width
            if array.shape[0] != rows:
                raise ValueError(
                    f"control.{name} has {array.shape[0]} rows, but the active model expects {rows}; "
                    "pass a Control created by this model's control()"
                )
            if array.device != model.device:
                raise ValueError(f"control.{name} is on {array.device}, but the active model is on {model.device}")

    def set_solver(self, solver: SolverBase | None) -> None:
        """Set the solver inspected in the active viewer layer.

        Call after :meth:`set_model`. Retains a reference for ViewerGL metadata,
        collision schedule, and observable inspection; the application still
        owns and steps the solver.
        Other components are unchanged. Clearing or replacing the Model clears
        this reference. Other backends retain it without adding a GUI.

        Args:
            solver: Solver using the active Model, or None to clear it.

        Raises:
            RuntimeError: No model has been set.
            ValueError: The solver uses another model.

        .. experimental::
        """
        self._set_inspection_component("solver", solver)

    def set_collision_pipeline(self, pipeline: newton.CollisionPipeline | None) -> None:
        """Set the collision pipeline inspected in the active viewer layer.

        Call after :meth:`set_model`. Retains a reference for ViewerGL broadphase
        and narrowphase inspection without running collision detection. Supply
        the resulting contact buffer through :meth:`log_contacts`. Other
        components are unchanged. Clearing or replacing the Model clears this
        reference. Other backends retain it without adding a GUI.

        Args:
            pipeline: Pipeline using the active Model, or None to clear it.

        Raises:
            RuntimeError: No model has been set.
            ValueError: The pipeline uses another model.

        .. experimental::
        """
        self._set_inspection_component("collision_pipeline", pipeline)

    def _set_inspection_component(self, name: str, component: object | None) -> None:
        """Replace one layer-owned reference and invalidate inspection discovery.

        Replace the mapping so cached inspection bindings retain their old
        references and can detect when solver or pipeline resources change.
        """
        if self.model is None:
            raise RuntimeError("Call set_model() before setting inspection components.")
        if (
            name in ("solver", "collision_pipeline")
            and component is not None
            and getattr(component, "model", None) is not self.model
        ):
            raise ValueError(f"{name} must belong to the viewer's active model")
        if name not in self._inspection_components or self._inspection_components[name] is not component:
            self._inspection_components = {**self._inspection_components, name: component}

    def set_model(self, model: newton.Model | None):
        """Set the model to be visualized.

        Args:
            model: The Newton model to visualize.
        """
        if self.model is not None:
            self.clear_model()

        self.model = model
        self._last_state = None

        self._visible_worlds = None

        if model is not None:
            self.device = model.device
            self._shape_sdf_index_host = model._shape_sdf_index.numpy() if model._shape_sdf_index is not None else None
            self._build_visible_worlds_mask()
            self._populate_shapes()

            self.scene_scale = self._estimate_scene_scale() or 1.0

            # Auto-compute world offsets if not already set
            if self.world_offsets is None:
                self._auto_compute_world_offsets()

            # Adapt contact-visualization scales to the model.
            self._auto_compute_contact_scales()

    def set_deformable_visuals(self, visuals: newton.geometry.DeformableVisuals | None) -> None:
        """Use precomputed deformable visuals when logging model states.

        Passing shared visual data lets the viewer reuse the same evaluated
        points and normals as other viewers or external renderers. Pass
        ``None`` to restore automatic evaluation during :meth:`log_state`.
        Update or replay before logging the corresponding state. The viewer waits
        for the output but does not check which State produced it or its freshness.
        Backends that do not draw skinned meshes keep the reference and never
        read it.

        Args:
            visuals: Updated visual data for the current model, or ``None``.

        Raises:
            RuntimeError: If no model has been set.
            TypeError: If ``visuals`` is not :class:`newton.geometry.DeformableVisuals`.
            ValueError: If ``visuals`` belongs to another model.

        .. experimental::
        """
        if visuals is None:
            self._deformable_visuals = None
            self._deformable_visuals_explicit = False
            return
        if self.model is None:
            raise RuntimeError("Model must be set before calling set_deformable_visuals()")
        if not isinstance(visuals, newton.geometry.DeformableVisuals):
            raise TypeError(f"visuals must be DeformableVisuals, got {type(visuals).__name__}")
        if visuals.model is not self.model:
            raise ValueError("DeformableVisuals was created for another model.")
        self._deformable_visuals = visuals
        self._deformable_visuals_explicit = True

    def _should_render_world(self, world_idx: int) -> bool:
        """Check if a world should be rendered based on visible worlds."""
        if world_idx == -1:  # Global entities always rendered
            return True
        if self._visible_worlds is None:
            return True
        return world_idx in self._visible_worlds

    def _get_render_world_count(self) -> int:
        """Get the number of worlds to render."""
        if self.model is None:
            return 0
        if self._visible_worlds is None:
            return self.model.world_count
        return len(self._visible_worlds)

    def set_visible_worlds(self, worlds: Sequence[int] | None, *, reflow: bool = True) -> None:
        """Set which worlds are rendered.

        Only shapes, joints, contacts, and other visualization elements
        belonging to the specified worlds will be sent to the viewer backend.
        Call with ``None`` to show all worlds (the default).

        This method can be called between frames to dynamically change which
        worlds are visualized without recreating the model.

        Args:
            worlds: Sequence of world indices to render, or ``None`` for all.
            reflow: Recompute a compact layout for visible worlds. If False,
                retain every world's existing offset, including hidden worlds,
                so visibility changes do not move the scene.

        Raises:
            RuntimeError: If the model has not been set yet.
        """
        if self.model is None:
            raise RuntimeError("Model must be set before calling set_visible_worlds()")

        if worlds is not None:
            wc = self.model.world_count
            self._visible_worlds = {w for w in worlds if 0 <= w < wc}
        else:
            self._visible_worlds = None
        self._build_visible_worlds_mask()
        prev_gaussian_instances = list(self._gaussian_instances)
        self._rebuild_shapes()
        # Hide Gaussian handles for worlds that are no longer visible.
        new_gaussian_names = {name for name, *_ in self._gaussian_instances}
        for name, gaussian, *_ in prev_gaussian_instances:
            if name not in new_gaussian_names:
                self.log_gaussian(name, gaussian, hidden=True)
        if reflow:
            if self._user_spacing is not None:
                self.set_world_offsets(self._user_spacing)
            else:
                self._auto_compute_world_offsets()
        self.model_changed = True

    def notify_model_changed(self, flags: newton.ModelFlags | int) -> None:
        """Notify the viewer that parts of its :class:`~newton.Model` were modified.

        The viewer refreshes the cached data affected by ``flags``. It currently handles only
        :attr:`ModelFlags.SHAPE_TYPE_AND_SOURCE <newton.ModelFlags.SHAPE_TYPE_AND_SOURCE>`, such as a body variant
        selection by :meth:`~newton.Model.select_body_variants`, by regrouping the variant rows by
        the variant shape they hold, without recompiling geometry. Other flags are ignored; call
        :meth:`set_model` again after changing shape data such as transforms, scales, or sources.

        .. experimental::

            Viewer model-change notification may change without a deprecation period.

        Args:
            flags: Bit-mask of :class:`~newton.ModelFlags` indicating which model properties changed.
        """
        if self.model is None or not flags & newton.ModelFlags.SHAPE_TYPE_AND_SOURCE:
            return
        if self.model._shape_sdf_index is not None:
            self._shape_sdf_index_host = self.model._shape_sdf_index.numpy()
        self._select_shape_instances()
        if self._sdf_isomesh_populated:
            self._select_isomesh_instances()
        # Margin wireframes are cached per shape; hide them before they are rebuilt for the new geometry.
        for mode, edges in self._sdf_margin_edge_caches.items():
            for s in edges:
                self.log_wireframe_shape(
                    self._qualify(f"/model/sdf_margin_wf/{mode.value}/{s}"), None, None, hidden=True
                )
        self._sdf_margin_edge_caches.clear()
        self.model_changed = True

    def _shape_geometry_changed(self) -> bool:
        """Whether the model's shapes may differ from their finalized geometry, i.e. it has variant rows."""
        return self.model is not None and self.model._has_variant_rows

    def _rebuild_shapes(self) -> None:
        """Regroup the model shapes into instance batches, preserving the geometry cache."""
        self._shape_instances = {}
        self._shape_instance_arrays = {}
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
        self._triangle_appearance_groups = None
        self._triangle_appearance_signature = None
        self._triangle_color_cached = None
        self._triangle_opacity_cached = None
        self._triangle_color_change_flag = None
        self._triangle_opacity_change_flag = None

        self._populate_shapes()

    def _build_visible_worlds_mask(self) -> None:
        """Build a GPU mask array from :attr:`_visible_worlds`."""
        if self.model is None:
            self._visible_worlds_mask = None
            return
        if self._visible_worlds is None:
            self._visible_worlds_mask = None
            return
        mask = np.zeros(self.model.world_count, dtype=np.int32)
        for w in self._visible_worlds:
            if 0 <= w < self.model.world_count:
                mask[w] = 1
        self._visible_worlds_mask = wp.array(mask, dtype=int, device=self.device)

    def _get_sdf_isomesh(self, sdf_idx: int) -> newton.Mesh | None:
        """Get the isomesh of a texture SDF.

        Computes the marching-cubes isosurface from the texture SDF and caches it
        by SDF table index.

        Args:
            sdf_idx: Index into the model's texture SDF table.

        Returns:
            Mesh object for the isomesh, or ``None`` if there is no texture SDF.
        """
        if self.model is None or sdf_idx < 0 or self.model._texture_sdf_data is None:
            return None

        if sdf_idx in self._isomesh_cache:
            return self._isomesh_cache[sdf_idx]

        slots = (
            self.model._texture_sdf_subgrid_start_slots[sdf_idx]
            if self.model._texture_sdf_subgrid_start_slots
            else None
        )
        if slots is None:
            self._isomesh_cache[sdf_idx] = None
            return None

        from ..geometry.sdf_texture import compute_isomesh_from_texture_sdf  # noqa: PLC0415

        coarse_tex = self.model._texture_sdf_coarse_textures[sdf_idx]
        coarse_dims = (coarse_tex.width - 1, coarse_tex.height - 1, coarse_tex.depth - 1)
        isomesh = compute_isomesh_from_texture_sdf(
            self.model._texture_sdf_data, sdf_idx, slots, coarse_dims, device=self.device
        )
        self._isomesh_cache[sdf_idx] = isomesh
        return isomesh

    @property
    def camera_speed(self) -> float:
        """Keyboard camera translation speed [m/s]."""
        return self._camera_speed

    @camera_speed.setter
    def camera_speed(self, value: float) -> None:
        value = float(value)
        if not math.isfinite(value) or value < 0.0:
            raise ValueError("camera_speed must be finite and nonnegative")
        self._camera_speed = value

    def set_camera(self, pos: wp.vec3, pitch: float | None = None, yaw: float | None = None):
        """Set the camera position and orientation.

        Args:
            pos: The position of the camera [m].
            pitch: The pitch of the camera [deg]. If None, the current pitch is kept.
            yaw: The yaw of the camera [deg]. If None, the current yaw is kept.
        """
        return

    def set_world_offsets(self, spacing: tuple[float, float, float] | list[float] | wp.vec3):
        """Set world offsets for visual separation of multiple worlds.

        When :meth:`set_visible_worlds` restricts rendering to a subset, only
        the visible worlds receive compact grid positions. Hidden worlds get
        separate positions beside that grid, so revealing them without reflow
        does not overlap existing worlds.

        Args:
            spacing: Spacing between worlds along each axis as a tuple, list, or wp.vec3.
                     Example: (5.0, 5.0, 0.0) for 5 units spacing in X and Y.

        Raises:
            RuntimeError: If model has not been set yet.
        """
        if self.model is None:
            raise RuntimeError("Model must be set before calling set_world_offsets()")

        render_count = self._get_render_world_count()

        # Get up axis from model
        up_axis = self.model.up_axis

        # Convert to tuple if needed
        if isinstance(spacing, (list, wp.vec3)):
            spacing = (float(spacing[0]), float(spacing[1]), float(spacing[2]))

        self._user_spacing = spacing

        # Compute compact grid offsets for the visible world count
        compact_offsets = compute_world_offsets(render_count, spacing, up_axis)

        # Map compact grid positions back to original world indices
        full_offsets = np.zeros((self.model.world_count, 3), dtype=np.float32)
        if self._visible_worlds is None:
            full_offsets = compact_offsets
        else:
            for grid_idx, world_idx in enumerate(sorted(self._visible_worlds)):
                if world_idx < self.model.world_count and grid_idx < len(compact_offsets):
                    full_offsets[world_idx] = compact_offsets[grid_idx]
            hidden = sorted(set(range(self.model.world_count)) - self._visible_worlds)
            hidden_offsets = compute_world_offsets(len(hidden), spacing, up_axis)
            axes = np.flatnonzero(spacing)
            if hidden and render_count and len(axes):
                # Reserve a disjoint grid for hidden worlds without changing
                # the compact layout promised by set_visible_worlds().
                axis = axes[0]
                hidden_offsets[:, axis] += (
                    compact_offsets[:, axis].max() + abs(spacing[axis]) - hidden_offsets[:, axis].min()
                )
            full_offsets[hidden] = hidden_offsets

        # Convert to warp array
        self.world_offsets = wp.array(full_offsets, dtype=wp.vec3, device=self.device)
        self.model_changed = True

    def _estimate_scene_scale(self) -> float:
        """Estimate a characteristic body size in world units.

        Returns ``median(collision_radius)`` over shapes attached to a body
        (``shape_body >= 0``). Static, world-attached shapes (heightfields,
        ground planes, fixtures) carry ``shape_body == -1`` and are excluded,
        so the scale tracks the bodies that actually move in the scene, not
        the world they move in.

        Returns:
            float: Characteristic body size, or 0.0 if no body-attached shapes.
        """
        if self.model is None or self.model.shape_count == 0:
            return 0.0

        radii = self.model.shape_collision_radius.numpy()
        shape_body = self.model.shape_body.numpy()
        keep = (shape_body >= 0) & (radii > 0.0) & (radii < 1.0e5)
        if not keep.any():
            return 0.0
        return float(np.median(radii[keep]))

    def _joint_scale(self) -> float:
        """User multiplier on joint-axis line length. Default 1.0."""
        return 1.0

    def _com_scale(self) -> float:
        """User multiplier on COM sphere radius. Default 1.0."""
        return 1.0

    def _get_world_extents(self) -> tuple[float, float, float] | None:
        """Get the maximum extents of all worlds in the model."""
        if self.model is None:
            return None

        world_count = self.model.world_count

        # Initialize bounds arrays for all worlds
        world_bounds_min = wp.full((world_count, 3), MAXVAL, dtype=wp.float32, device=self.device)
        world_bounds_max = wp.full((world_count, 3), -MAXVAL, dtype=wp.float32, device=self.device)

        # Get initial state for body transforms
        state = self.model.state()

        # Launch kernel to compute bounds for all worlds
        wp.launch(
            kernel=estimate_world_extents,
            dim=self.model.shape_count,
            inputs=[
                self.model.shape_transform,
                self.model.shape_body,
                self.model.shape_collision_radius,
                self.model.shape_world,
                state.body_q,
                world_count,
            ],
            outputs=[world_bounds_min, world_bounds_max],
            device=self.device,
        )

        # Get bounds back to CPU
        bounds_min_np = world_bounds_min.numpy()
        bounds_max_np = world_bounds_max.numpy()

        # Find maximum extents across all worlds. Empty worlds retain the
        # finite MAXVAL/-MAXVAL sentinels used to initialize the buffers.
        valid_mask = (
            np.all(np.isfinite(bounds_min_np), axis=1)
            & np.all(np.isfinite(bounds_max_np), axis=1)
            & np.all(bounds_min_np <= bounds_max_np, axis=1)
        )

        if not valid_mask.any():
            # No valid worlds found
            return None

        # Compute extents for valid worlds and take maximum
        valid_min = bounds_min_np[valid_mask]
        valid_max = bounds_max_np[valid_mask]
        world_extents = valid_max - valid_min
        max_extents = np.max(world_extents, axis=0)

        return tuple(max_extents)

    def _auto_compute_world_offsets(self):
        """Automatically compute world offsets based on model extents."""
        max_extents = self._get_world_extents()
        if max_extents is None:
            return

        # Add margin
        margin = 1.5  # 50% margin between worlds

        # Default to 2D square grid arrangement perpendicular to up axis
        spacing = [np.ceil(max(max_extents) * margin)] * 3
        spacing[self.model.up_axis] = 0.0

        # Set world offsets with computed spacing
        self.set_world_offsets(tuple(spacing))

    def _auto_compute_contact_scales(self):
        """Adapt contact-visualization scales to the current model.

        Sets the relative ``contact_viz_scale`` default and adapts
        ``contact_force_scale`` to the mean dynamic mass of populated local
        worlds plus shared global dynamic mass, multiplied by the first
        gravity vector's magnitude.

        Uses nominal gravity when gravity is zero or unavailable, and a unit
        characteristic force when no dynamic mass is available.
        """
        # Save the previous defaults so we can detect user overrides set
        # before the model was attached (rare but possible).
        prev_default_scale = self._contact_viz_scale_default
        prev_default_force_scale = self._contact_force_scale_default

        # Replicating identical worlds must not change force-arrow lengths.
        F_char = 0.0
        if (
            self.model is not None
            and self.model.body_mass is not None
            and self.model.body_inv_mass is not None
            and self.model.body_count > 0
        ):
            mass_np = self.model.body_mass.numpy()
            inv_mass_np = self.model.body_inv_mass.numpy()
            dyn_mask = np.isfinite(mass_np) & (inv_mass_np > 0.0)
            dynamic_mass = mass_np[dyn_mask]
            mean_mass = float(dynamic_mass.sum())
            if self.model.body_world is not None:
                worlds = self.model.body_world.numpy()[dyn_mask]
                local_mask = worlds >= 0
                # Global bodies are shared by local worlds, not another replica.
                mean_mass = float(dynamic_mass[~local_mask].sum())
                mean_mass += float(dynamic_mass[local_mask].sum()) / max(1, len(np.unique(worlds[local_mask])))
            g_mag = 9.81
            if self.model.gravity is not None:
                g_np = self.model.gravity.numpy()
                if g_np.size > 0:
                    g0 = np.asarray(g_np[0], dtype=np.float64).reshape(-1)
                    g_mag = float(np.linalg.norm(g0))
                    if not np.isfinite(g_mag) or g_mag <= 0.0:
                        g_mag = 9.81
            F_char = mean_mass * g_mag
        if not np.isfinite(F_char) or F_char <= 0.0:
            F_char = 1.0

        # Normal arrows use half the smaller shape's collision radius when
        # contact_viz_scale is at its default value of 1.0.
        self._contact_viz_scale_default = 1.0
        self._contact_force_scale_default = 5.0 / F_char if F_char > 0.0 else 0.5

        # Reset live attributes to new defaults, if values were still default
        if self.contact_viz_scale == prev_default_scale:
            self.contact_viz_scale = self._contact_viz_scale_default
        if self.contact_force_scale == prev_default_force_scale:
            self.contact_force_scale = self._contact_force_scale_default

    def begin_frame(self, time: float):
        """Begin a new frame.

        Args:
            time: The current frame time.
        """
        self.time = time

    @abstractmethod
    def end_frame(self):
        """
        End the current frame.
        """
        pass

    def get_frame(self, *, output: wp.array3d[wp.uint8] | None = None, render_ui: bool = False) -> wp.array3d[wp.uint8]:
        """Retrieve the last rendered frame as RGB image data.

        Call after :meth:`end_frame`. Supported by :class:`ViewerGL` and
        :class:`ViewerRTX` in both headless and windowed modes. Call
        ``.numpy()`` on the result to obtain a NumPy array.

        Args:
            output: Optional pre-allocated Warp array on the viewer
                device with shape ``(height, width, 3)`` and dtype ``wp.uint8``.
                If ``None``, a new array is created.
            render_ui: Whether to include UI overlays. Support depends on
                the viewer backend.

        Returns:
            RGB image data on the viewer device with shape
            ``(height, width, 3)``, dtype ``wp.uint8``, and a top-left origin.
            If supplied, returns ``output``.

        Raises:
            NotImplementedError: The viewer backend does not support frame
                capture or the requested UI capture option.
        """
        raise NotImplementedError(f"{type(self).__name__} does not support frame capture")

    def log_state(self, state: newton.State):
        """Update the viewer with the given state of the simulation.

        Args:
            state: The current state of the simulation.
        """

        self._last_state = state
        if self.model is None:
            return

        self._log_shapes(state)
        self._log_gaussian_shapes(state)
        self._log_non_shape_state(state)
        self.model_changed = False

    def _log_shapes(self, state: newton.State) -> None:
        """Update model shape transforms and appearance for one frame."""
        self._sync_shape_colors_from_model()
        self._sync_shape_opacities_from_model()

        layer_hidden = self._layer_force_hidden()

        # compute shape transforms and render
        for shapes in self._shape_instances.values():
            visible = (
                self._should_show_shape(shapes.flags, shapes.static, shapes.geo_type)
                and not layer_hidden
                and len(shapes.model_shapes) > 0
            )

            if visible:
                shapes.update(state, world_offsets=self.world_offsets, layer_xform=self.layer.xform)

            colors = shapes.colors if self.model_changed or shapes.colors_changed else None
            opacities = shapes.opacities if self.model_changed or shapes.opacities_changed else None
            materials = shapes.materials if self.model_changed else None

            # Capsules may be rendered via a specialized path by the concrete viewer/backend
            # (e.g., deforming a shared capsule prototype to batch different dimensions).
            # The base implementation of log_capsules() falls back to log_instances().
            if shapes.geo_type == newton.GeoType.CAPSULE:
                self.log_capsules(
                    shapes.name,
                    shapes.mesh,
                    shapes.world_xforms,
                    shapes.scales,
                    colors,
                    materials,
                    opacities=opacities,
                    hidden=not visible,
                )
            else:
                self.log_instances(
                    shapes.name,
                    shapes.mesh,
                    shapes.world_xforms,
                    shapes.scales,  # Always pass scales - needed for transform matrix calculation
                    colors,
                    materials,
                    opacities=opacities,
                    hidden=not visible,
                )

            shapes.colors_changed = False
            shapes.opacities_changed = False

    def _sync_shape_colors_from_model(self):
        """Propagate model-owned shape colors into viewer batches.

        Always launches a GPU kernel to repack colors from model order into
        viewer batch order.  This is cheaper than a D2H transfer + host-side
        comparison every frame.
        """
        if (
            self.model is None
            or self.model.shape_color is None
            or self.model_shape_color is None
            or self._slot_to_shape_wp is None
        ):
            return

        wp.launch(
            kernel=repack_shape_colors,
            dim=len(self.model_shape_color),
            inputs=[self.model.shape_color, self._slot_to_shape_wp],
            outputs=[self.model_shape_color],
            device=self.device,
            record_tape=False,
        )
        for batch_ref in self._shape_instances.values():
            batch_ref.colors_changed = True

    def _sync_shape_opacities_from_model(self):
        """Propagate model-owned shape opacities into viewer batches."""
        if (
            self.model is None
            or self.model.shape_opacity is None
            or self.model_shape_opacity is None
            or self._slot_to_shape_wp is None
        ):
            return

        wp.launch(
            kernel=repack_shape_opacities,
            dim=len(self.model_shape_opacity),
            inputs=[self.model.shape_opacity, self._slot_to_shape_wp],
            outputs=[self.model_shape_opacity],
            device=self.device,
            record_tape=False,
        )
        for batch_ref in self._shape_instances.values():
            batch_ref.opacities_changed = True

    def _log_gaussian_shapes(self, state: newton.State):
        """Render Gaussian shapes as point clouds with current body transforms."""
        if not self._gaussian_instances:
            return

        body_q_np = None
        offsets_np = None
        layer_hidden = self._layer_force_hidden()

        for gname, gaussian, parent, shape_xform, world_idx, flags, is_static in self._gaussian_instances:
            visible = (
                self._should_show_shape(flags, is_static) and self._should_render_world(world_idx) and not layer_hidden
            )
            if not visible or not self.show_gaussians:
                self.log_gaussian(gname, gaussian, hidden=True)
                continue
            if parent >= 0:
                if body_q_np is None:
                    body_q_np = state.body_q.numpy()

                body_xform = transform_from_array(body_q_np[parent])
                world_xform = transform_multiply(body_xform, shape_xform)
            else:
                world_xform = shape_xform

            if self.world_offsets is not None and world_idx >= 0:
                if offsets_np is None:
                    offsets_np = self.world_offsets.numpy()
                offset = offsets_np[world_idx]
                world_xform = transform_add_translation(world_xform, offset)
            world_xform = transform_multiply(self.layer.xform, world_xform)
            self.log_gaussian(gname, gaussian, xform=world_xform, hidden=False)

    def _log_non_shape_state(self, state: newton.State):
        """Log SDF isomeshes, inertia boxes, triangles, particles, joints, COM."""

        sdf_isomesh_just_populated = False
        if self.show_collision and not self._sdf_isomesh_populated:
            self._populate_sdf_isomesh_instances()
            self._sdf_isomesh_populated = True
            sdf_isomesh_just_populated = True

        layer_hidden = self._layer_force_hidden()

        for shapes in self._sdf_isomesh_instances.values():
            visible = self.show_collision and not layer_hidden and len(shapes.model_shapes) > 0
            if visible:
                shapes.update(state, world_offsets=self.world_offsets, layer_xform=self.layer.xform)
            send_appearance = self.model_changed or sdf_isomesh_just_populated
            self.log_instances(
                shapes.name,
                shapes.mesh,
                shapes.world_xforms,
                shapes.scales,
                shapes.colors if send_appearance else None,
                shapes.materials if send_appearance else None,
                opacities=shapes.opacities if send_appearance else None,
                hidden=not visible,
            )

        self._log_inertia_boxes(state)
        self._log_sdf_margin_wireframes(state)

        self._log_deformable_visual_meshes(state)
        self._log_triangles(state)
        self._log_particles(state)
        self._log_joints(state)
        self._log_com(state)

    def _log_picking_line(self):
        """Log the line from the picked body point to the mouse picking target.

        Viewers that support picking call this from :meth:`log_state` so the
        line is drawn consistently through :meth:`log_lines`. The line is
        cleared while nothing is picked.
        """
        picking = getattr(self, "picking", None)
        if not self.picking_enabled or picking is None or not picking.is_picking():
            self.log_lines("picking_line", None, None, None)
            return

        # Pick points are in physics space; shift them by the picked body's world offset.
        pick_target = picking.pick_target
        picked_point = picking.pick_point
        if self.world_offsets is not None and self.world_offsets.shape[0] > 0 and self.model.body_world is not None:
            body_world_idx = self.model.body_world.numpy()[picking.pick_body]
            if 0 <= body_world_idx < self.world_offsets.shape[0]:
                world_offset = wp.vec3(*self.world_offsets.numpy()[body_world_idx])
                pick_target = pick_target + world_offset
                picked_point = picked_point + world_offset

        starts = wp.array([picked_point], dtype=wp.vec3, device=self.device)
        ends = wp.array([pick_target], dtype=wp.vec3, device=self.device)
        colors = wp.array([wp.vec3(0.0, 1.0, 1.0)], dtype=wp.vec3, device=self.device)
        self.log_lines("picking_line", starts, ends, colors, hidden=False)

    def _get_contact_shape_mask(self) -> wp.array[int] | None:
        """Return the backend's selected-shape mask, or show contacts from every shape."""
        return None

    def log_contacts(
        self,
        contacts: newton.Contacts,
        state: newton.State,
        *,
        observables: newton.solvers.SolverBase.Observables | None = None,
    ):
        """Render contact visualizations.

        The visualization is split into three layers, each of which can be
        toggled independently:

        * ``"/contacts/normals"`` — arrows along ``rigid_contact_normal``
          (gated on :attr:`show_contact_normals`).
        * ``"/contacts/modes"`` — thin oriented disks at each contact, color
          coded by inferred contact mode (open / stick / slip) when contact
          force output is available, else amber to indicate an unknown mode
          (gated on :attr:`show_contact_disks`).
        * ``"/contacts/forces"`` — arrows along the linear part of
          the contact-force output (gated on :attr:`show_contact_forces`;
          hidden if no output is available).

        Sub-toggles are themselves gated by the master :attr:`show_contacts`
        flag; setting it to ``False`` hides everything.  When sub-toggles are
        all enabled (default) the master flag behaves exactly like the
        previous single-layer ``"Show Contacts"`` checkbox.

        With :attr:`show_contact_pairs` enabled, mode disks mark both bodies'
        contact points. :attr:`show_contact_lines` connects these points with a
        yellow line. Normal and force arrows remain one per contact.

        Mode colors distinguish unloaded (gray), loaded sticking (green),
        loaded sliding (blue), and unavailable force data (amber). ViewerGL
        draws unloaded contacts as hollow rings and unavailable modes as
        dashed rings; only measured loaded contacts have filled disks.

        Args:
            contacts: The contacts to render.
            state: The state in whose body frames the contact points are expressed.
                For contacts detected before a solver step, pass its input state.
                Required to compute
                world-space contact positions and (for mode coloring) body
                velocities at the contact points.
            observables: Optional solver observables containing ``contact_f``. If
                omitted, contact forces are not drawn.
                ``contacts`` must be the buffer that produced ``contact_f``
                (``observables.contacts``); newly allocated forces are zero until the
                solver updates them. See :ref:`solver_observables`.

                .. experimental::
                    The solver observable API may change without prior notice.
        """

        # Retain references for on-demand inspection, including hidden glyphs.
        # This does not read or copy any device buffers.
        self._last_contacts = contacts
        self._last_contact_state = state
        self._last_contact_observables = observables
        if not self.show_contacts or self._layer_force_hidden():
            self.log_arrows(self._qualify("/contacts/normals"), None, None, None)
            self.log_lines(self._qualify("/contacts/witnesses"), None, None, None)
            if self._contact_disk_mesh is not None:
                self.log_instances(
                    self._qualify("/contacts/modes"), self._contact_disk_mesh, None, None, None, None, hidden=True
                )
            self.log_arrows(self._qualify("/contacts/forces"), None, None, None)
            return

        contact_f = observables.contact_f if observables is not None else None
        if observables is not None:
            if observables.model is not self.model:
                raise ValueError("Solver observables must belong to the viewer's model.")
            if contact_f is not None and observables.contacts is not contacts:
                raise ValueError(
                    "Contact solver observables were produced with a different Contacts instance; "
                    "pass the Contacts used by the step that produced them."
                )

        # Get contact count, clamped to buffer size (counter may exceed max on overflow)
        max_contacts = contacts.rigid_contact_max
        num_contacts = min(int(contacts.rigid_contact_count.numpy()[0]), max_contacts)

        if max_contacts == 0:
            self.log_arrows(self._qualify("/contacts/normals"), None, None, None)
            self.log_lines(self._qualify("/contacts/witnesses"), None, None, None)
            if self._contact_disk_mesh is not None:
                self.log_instances(
                    self._qualify("/contacts/modes"), self._contact_disk_mesh, None, None, None, None, hidden=True
                )
            self.log_arrows(self._qualify("/contacts/forces"), None, None, None)
            return

        # Base glyph size as a multiplier of the smaller shape's collision
        # radius. Disks and force arrows preserve their existing proportions.
        contact_scale = 0.5 * float(self.contact_viz_scale)
        # Mask glyphs in place: inspector labels and selection rings use the
        # original contact slots, including when the simulation reorders them.
        contact_shape_mask = self._get_contact_shape_mask()
        sides = 2 if self.show_contact_pairs else 1
        max_glyphs = sides * max_contacts

        # ---- Contact-normal arrows -------------------------------
        connect_points = self.show_contact_pairs and self.show_contact_lines
        if self.show_contact_normals or connect_points:
            if self._contact_points0 is None or len(self._contact_points0) < max_contacts:
                self._contact_points0 = wp.zeros(max_contacts, dtype=wp.vec3, device=self.device)
                self._contact_points1 = wp.zeros(max_contacts, dtype=wp.vec3, device=self.device)
                self._contact_opposing_points = wp.zeros(max_contacts, dtype=wp.vec3, device=self.device)

            from .kernels import compute_contact_lines  # noqa: PLC0415

            wp.launch(
                kernel=compute_contact_lines,
                dim=max_contacts,
                inputs=[
                    state.body_q,
                    self.model.shape_body,
                    self.model.shape_world,
                    self.model.shape_collision_radius,
                    self.world_offsets,
                    self.layer.xform,
                    self._visible_worlds_mask,
                    contact_shape_mask,
                    contacts.rigid_contact_count,
                    contacts.rigid_contact_shape0,
                    contacts.rigid_contact_shape1,
                    contacts.rigid_contact_point0,
                    contacts.rigid_contact_point1,
                    contacts.rigid_contact_offset0,
                    contacts.rigid_contact_offset1,
                    contacts.rigid_contact_normal,
                    contact_scale * float(self.contact_normal_scale),
                ],
                outputs=[
                    self._contact_points0,  # line start points
                    self._contact_points1,  # line end points
                    self._contact_opposing_points,
                ],
                device=self.device,
            )

            if num_contacts > 0 and self.show_contact_normals:
                self.log_arrows(
                    self._qualify("/contacts/normals"),
                    self._contact_points0[:num_contacts],
                    self._contact_points1[:num_contacts],
                    (0.0, 1.0, 0.0),  # green
                )
            else:
                self.log_arrows(self._qualify("/contacts/normals"), None, None, None)
        else:
            self.log_arrows(self._qualify("/contacts/normals"), None, None, None)

        if connect_points and num_contacts:
            self.log_lines(
                self._qualify("/contacts/witnesses"),
                self._contact_points0[:num_contacts],
                self._contact_opposing_points[:num_contacts],
                (1.0, 0.86, 0.12),
            )
        else:
            self.log_lines(self._qualify("/contacts/witnesses"), None, None, None)

        # ---- Contact mode disks ----------------------------------
        if self.show_contact_disks:
            if self._contact_disk_mesh is None:
                # Unit cylinder (radius=1, half_height=1); per-instance scaling
                # produces the actual disk dimensions.
                self._contact_disk_mesh = self._populate_geometry(
                    int(newton.GeoType.CYLINDER), (1.0, 1.0), 0.0, True, geo_src=None
                )

            if self._contact_disk_xforms is None or len(self._contact_disk_xforms) < max_glyphs:
                self._contact_disk_xforms = wp.zeros(max_glyphs, dtype=wp.transform, device=self.device)
                self._contact_disk_scales = wp.zeros(max_glyphs, dtype=wp.vec3, device=self.device)
                self._contact_disk_colors = wp.zeros(max_glyphs, dtype=wp.vec3, device=self.device)

            from .kernels import _CONTACT_MODE_COLORS, compute_contact_disk_transforms  # noqa: PLC0415

            wp.launch(
                kernel=compute_contact_disk_transforms,
                dim=max_glyphs,
                inputs=[
                    state.body_q,
                    state.body_qd,
                    self.model.body_com,
                    self.model.shape_body,
                    self.model.shape_world,
                    self.model.shape_collision_radius,
                    self.world_offsets,
                    self.layer.xform,
                    self._visible_worlds_mask,
                    contact_shape_mask,
                    contacts.rigid_contact_count,
                    contacts.rigid_contact_shape0,
                    contacts.rigid_contact_shape1,
                    contacts.rigid_contact_point0,
                    contacts.rigid_contact_point1,
                    contacts.rigid_contact_offset0,
                    contacts.rigid_contact_offset1,
                    contacts.rigid_contact_normal,
                    contact_f,  # may be None — kernel uses the unknown-mode color
                    contact_scale * 0.2,
                    contact_scale * 0.004,  # cylinder half-height
                    float(self.contact_mode_eps_force),
                    float(self.contact_mode_eps_velocity),
                    wp.vec3(*_CONTACT_MODE_COLORS["open"]),
                    wp.vec3(*_CONTACT_MODE_COLORS["stick"]),
                    wp.vec3(*_CONTACT_MODE_COLORS["slip"]),
                    wp.vec3(*_CONTACT_MODE_COLORS["unknown"]),
                    self.show_contact_pairs,
                ],
                outputs=[self._contact_disk_xforms, self._contact_disk_scales, self._contact_disk_colors],
                device=self.device,
            )

            self.log_instances(
                self._qualify("/contacts/modes"),
                self._contact_disk_mesh,
                # Keep capacity stable for backends that retain instanced
                # meshes. The kernel gives unused slots zero scale.
                self._contact_disk_xforms[:max_glyphs],
                self._contact_disk_scales[:max_glyphs],
                self._contact_disk_colors[:max_glyphs],
                None,
                hidden=False,
            )
        elif self._contact_disk_mesh is not None:
            self.log_instances(
                self._qualify("/contacts/modes"), self._contact_disk_mesh, None, None, None, None, hidden=True
            )

        # ---- Layer C: contact force arrows --------------------------------
        if self.show_contact_forces and contact_f is not None:
            if self._contact_force_starts is None or len(self._contact_force_starts) < max_contacts:
                self._contact_force_starts = wp.zeros(max_contacts, dtype=wp.vec3, device=self.device)
                self._contact_force_ends = wp.zeros(max_contacts, dtype=wp.vec3, device=self.device)

            from .kernels import compute_contact_force_arrows  # noqa: PLC0415

            wp.launch(
                kernel=compute_contact_force_arrows,
                dim=max_contacts,
                inputs=[
                    state.body_q,
                    self.model.shape_body,
                    self.model.shape_world,
                    self.model.shape_collision_radius,
                    self.world_offsets,
                    self.layer.xform,
                    self._visible_worlds_mask,
                    contact_shape_mask,
                    contacts.rigid_contact_count,
                    contacts.rigid_contact_shape0,
                    contacts.rigid_contact_shape1,
                    contacts.rigid_contact_point0,
                    contacts.rigid_contact_offset0,
                    contact_f,
                    contact_scale * float(self.contact_force_scale),
                ],
                outputs=[self._contact_force_starts, self._contact_force_ends],
                device=self.device,
            )

            if num_contacts > 0:
                self.log_arrows(
                    self._qualify("/contacts/forces"),
                    self._contact_force_starts[:num_contacts],
                    self._contact_force_ends[:num_contacts],
                    (1.0, 0.0, 1.0),  # magenta
                )
            else:
                self.log_arrows(self._qualify("/contacts/forces"), None, None, None)
        else:
            self.log_arrows(self._qualify("/contacts/forces"), None, None, None)

    def log_observables(self, observables: newton.solvers.SolverBase.Observables | None) -> None:
        """Log solver observables for inspection in the active viewer layer.

        Call after :meth:`set_model` (typically between :meth:`begin_frame` and
        :meth:`end_frame`) to expose requested solver observables in the
        :class:`ViewerGL` inspector without requiring :meth:`log_contacts`.
        Retains a reference without copying device buffers unless frame history
        recording is enabled. Passing ``None`` clears previously logged
        observables for this layer; clearing or replacing the Model also clears
        this reference. Other viewer backends retain the reference without
        adding a GUI.

        Args:
            observables: Solver observables belonging to the active Model, or
                ``None`` to clear them. See :ref:`solver_observables`.

        Raises:
            RuntimeError: If no model has been set on the active layer.
            TypeError: If ``observables`` is neither ``None`` nor a
                :class:`~newton.solvers.SolverBase.Observables` instance.
            ValueError: If ``observables`` belongs to another Model.

        .. experimental::
            ``ViewerBase.log_observables`` and the solver observable API may
            change without the normal deprecation period.
        """
        if self.model is None:
            raise RuntimeError("Call set_model() before logging solver observables.")
        if observables is not None:
            from ..solvers.solver import SolverBase  # noqa: PLC0415

            if not isinstance(observables, SolverBase.Observables):
                raise TypeError("observables must be a SolverBase.Observables instance or None.")
            if observables.model is not self.model:
                raise ValueError("Solver observables must belong to the viewer's model.")
        self._last_observables = observables

    def log_hydro_contact_surface(
        self,
        contact_surface_data: newton.geometry.HydroelasticSDF.ContactSurfaceData | None,
        penetrating_only: bool = True,
    ):
        """
        Render the hydroelastic contact surface triangles as wireframe lines.

        Args:
            contact_surface_data: A :class:`newton.geometry.HydroelasticSDF.ContactSurfaceData`
                instance containing vertex arrays for visualization, or None if hydroelastic
                collision is not enabled.
            penetrating_only: If True, only render penetrating contacts (depth < 0).
        """
        if not self.show_hydro_contact_surface or self._layer_force_hidden():
            self.log_lines(self._qualify("/hydro_contact_surface"), None, None, None)
            return

        if contact_surface_data is None:
            self.log_lines(self._qualify("/hydro_contact_surface"), None, None, None)
            return

        # Get the number of face contacts (triangles)
        num_contacts = int(contact_surface_data.face_contact_count.numpy()[0])

        if num_contacts == 0:
            self.log_lines(self._qualify("/hydro_contact_surface"), None, None, None)
            return

        # Each triangle has 3 edges -> 3 line segments per contact
        num_lines = 3 * num_contacts
        max_lines = 3 * contact_surface_data.max_num_face_contacts

        # Pre-allocate line buffers (only once, to max capacity)
        if self._hydro_surface_line_starts is None or len(self._hydro_surface_line_starts) < max_lines:
            self._hydro_surface_line_starts = wp.zeros(max_lines, dtype=wp.vec3, device=self.device)
            self._hydro_surface_line_ends = wp.zeros(max_lines, dtype=wp.vec3, device=self.device)
            self._hydro_surface_line_colors = wp.zeros(max_lines, dtype=wp.vec3, device=self.device)

        # Get depth range for colormap
        depths = contact_surface_data.contact_surface_depth[:num_contacts]

        # Convert triangles to line segments with depth-based colors
        vertices = contact_surface_data.contact_surface_point
        shape_pairs = contact_surface_data.contact_surface_shape_pair
        wp.launch(
            compute_hydro_contact_surface_lines,
            dim=num_contacts,
            inputs=[
                vertices,
                depths,
                shape_pairs,
                self.model.shape_world,
                self.world_offsets,
                self.layer.xform,
                self._visible_worlds_mask,
                num_contacts,
                0.0,
                0.0005,
                penetrating_only,
            ],
            outputs=[self._hydro_surface_line_starts, self._hydro_surface_line_ends, self._hydro_surface_line_colors],
            device=self.device,
        )

        # Render as lines
        self.log_lines(
            self._qualify("/hydro_contact_surface"),
            self._hydro_surface_line_starts[:num_lines],
            self._hydro_surface_line_ends[:num_lines],
            self._hydro_surface_line_colors[:num_lines],
        )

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
        geo_src: newton.Mesh | newton.Heightfield | None = None,
        hidden: bool = False,
        opacities: wp.array[wp.float32] | None = None,
    ):
        """
        Convenience helper to create/cache a prototype of a given geometry and
        render a batch of instances with the provided transforms/colors/materials.

        Args:
            name: Instance path/name (e.g., "/world/spheres").
            geo_type: Geometry type value from :class:`newton.GeoType`.
            geo_scale: Geometry scale parameters:
                - Sphere: float radius [m]
                - Capsule/Cone: (radius [m], half-height [m])
                - Cylinder: (end radius [m], half-height [m], barrel radius [m])
                - Plane: (width [m], length [m]) or float [m] for both
                - Box: (x_extent [m], y_extent [m], z_extent [m]) or float [m] for all
            xforms: wp.array[wp.transform] of instance transforms
            colors: wp.array[wp.vec3] or None (broadcasted if length 1)
            materials: wp.array[wp.vec4] or None (broadcasted if length 1)
            geo_thickness: Optional thickness used for hashing and solidification.
            geo_is_solid: If False, use shell-thickening for mesh-based geometry.
            geo_src: Source geometry to use only when ``geo_type`` is
                :attr:`newton.GeoType.MESH`.
            hidden: If True, the shape will not be rendered
            opacities: wp.array[wp.float32] or None (broadcasted if length 1)
        """

        # normalize geo_scale to a list for hashing + mesh creation
        def _as_float_list(value):
            if isinstance(value, tuple | list | np.ndarray):
                return [float(v) for v in value]
            else:
                return [float(value)]

        geo_scale = _as_float_list(geo_scale)

        # Route user-supplied object names through the active layer so two
        # layers can call ``log_shapes`` with the same path without colliding.
        name = self._qualify(name)

        # ensure mesh exists (shared with populate path)
        mesh_path = self._populate_geometry(
            int(geo_type),
            tuple(geo_scale),
            float(geo_thickness),
            bool(geo_is_solid),
            geo_src=geo_src,
        )

        # prepare instance properties
        num_instances = len(xforms)

        # scales default to ones
        scales = wp.array([wp.vec3(1.0, 1.0, 1.0)] * num_instances, dtype=wp.vec3, device=self.device)

        # broadcast helpers
        def _ensure_vec3_array(arr, default):
            if arr is None:
                return wp.array([default] * num_instances, dtype=wp.vec3, device=self.device)
            if len(arr) == 1 and num_instances > 1:
                val = wp.vec3(*arr.numpy()[0])
                return wp.array([val] * num_instances, dtype=wp.vec3, device=self.device)
            return arr

        def _ensure_vec4_array(arr, default):
            if arr is None:
                return wp.array([default] * num_instances, dtype=wp.vec4, device=self.device)
            if len(arr) == 1 and num_instances > 1:
                val = wp.vec4(*arr.numpy()[0])
                return wp.array([val] * num_instances, dtype=wp.vec4, device=self.device)
            return arr

        def _ensure_float_array(arr, default):
            if arr is None:
                return wp.array([default] * num_instances, dtype=wp.float32, device=self.device)
            if len(arr) == 1 and num_instances > 1:
                val = float(arr.numpy()[0])
                return wp.array([val] * num_instances, dtype=wp.float32, device=self.device)
            return arr

        # defaults
        default_color = wp.vec3(0.3, 0.8, 0.9)
        default_material = wp.vec4(0.5, 0.0, 0.0, 0.0)
        default_opacity = 1.0

        # planes default to checkerboard and mid-gray if not overridden
        if geo_type == newton.GeoType.PLANE:
            default_color = wp.vec3(0.125, 0.125, 0.25)
            # default_material = wp.vec4(0.5, 0.0, 1.0, 0.0)

        colors = _ensure_vec3_array(colors, default_color)
        materials = _ensure_vec4_array(materials, default_material)
        opacities = _ensure_float_array(opacities, default_opacity)

        # finally, log the instances
        self.log_instances(name, mesh_path, xforms, scales, colors, materials, opacities=opacities, hidden=hidden)

    def log_geo(
        self,
        name: str,
        geo_type: int,
        geo_scale: tuple[float, ...],
        geo_thickness: float,
        geo_is_solid: bool,
        geo_src: newton.Mesh | newton.Heightfield | None = None,
        hidden: bool = False,
    ):
        """
        Create a primitive mesh and upload it via :meth:`log_mesh`.

        Expects mesh generators to return interleaved vertices [x, y, z, nx, ny, nz, u, v]
        and an index buffer. Slices them into separate arrays and forwards to log_mesh.

        Args:
            name: Unique path/name used to register the mesh.
            geo_type: Geometry type value from :class:`newton.GeoType`.
            geo_scale: Geometry scale tuple, interpreted per geometry type.
            geo_thickness: Shell thickness for non-solid mesh generation.
            geo_is_solid: Whether to render mesh geometry as a solid.
            geo_src: Source :class:`newton.Mesh` or
                :class:`newton.Heightfield` data when required
                by ``geo_type``.
            hidden: Whether the created mesh should be hidden.
        """
        # Route user-supplied object names through the active layer.
        name = self._qualify(name)

        if geo_type == newton.GeoType.GAUSSIAN:
            if geo_src is None:
                raise ValueError(f"log_geo requires geo_src for GAUSSIAN (name={name})")
            if not isinstance(geo_src, newton.Gaussian):
                raise TypeError(f"log_geo expected newton.Gaussian for GAUSSIAN (name={name})")
            if not self.show_gaussians:
                hidden = True
            self.log_gaussian(name, geo_src, hidden=hidden)
            return

        # Heightfield: convert to mesh for rendering
        if geo_type == newton.GeoType.HFIELD:
            if geo_src is None:
                raise ValueError(f"log_geo requires geo_src for HFIELD (name={name})")
            assert isinstance(geo_src, newton.Heightfield)

            # Denormalize elevation data to actual Z heights.
            # Transpose because create_mesh_heightfield uses ij indexing (i=X, j=Y)
            # while Heightfield uses row-major (row=Y, col=X).
            actual_heights = geo_src.min_z + geo_src.data * (geo_src.max_z - geo_src.min_z)
            mesh = newton.Mesh.create_heightfield(
                heightfield=actual_heights.T,
                extent_x=geo_src.hx * 2.0,
                extent_y=geo_src.hy * 2.0,
                ground_z=geo_src.min_z,
                compute_inertia=False,
            )
            points = wp.array(mesh.vertices, dtype=wp.vec3, device=self.device)
            indices = wp.array(mesh.indices, dtype=wp.int32, device=self.device)
            self.log_mesh(name, points, indices, hidden=hidden)
            return

        # GEO_MESH handled by provided source geometry
        if geo_type in (newton.GeoType.MESH, newton.GeoType.CONVEX_MESH):
            if geo_src is None:
                raise ValueError(f"log_geo requires geo_src for MESH or CONVEX_MESH (name={name})")
            assert isinstance(geo_src, newton.Mesh)

            # resolve points/indices from source, solidify if requested
            if not geo_is_solid:
                indices, points = solidify_mesh(geo_src.indices, geo_src.vertices, geo_thickness)
            else:
                indices, points = geo_src.indices, geo_src.vertices

            # prepare warp arrays; synthesize normals/uvs
            points = wp.array(points, dtype=wp.vec3, device=self.device)
            indices = wp.array(indices, dtype=wp.int32, device=self.device)
            normals = None
            uvs = None
            texture = None

            if geo_src._normals is not None:
                normals = wp.array(geo_src._normals, dtype=wp.vec3, device=self.device)

            transformed_uvs = _mesh_texture_uvs(geo_src)
            if transformed_uvs is not None:
                uvs = wp.array(transformed_uvs, dtype=wp.vec2, device=self.device)

            if hasattr(geo_src, "texture"):
                texture = geo_src.texture

            self.log_mesh(
                name,
                points,
                indices,
                normals,
                uvs,
                hidden=hidden,
                texture=texture,
            )
            return

        # Generate vertices/indices for supported primitive types
        if geo_type == newton.GeoType.PLANE:
            # Handle "infinite" planes encoded with non-positive scales
            width = geo_scale[0] if geo_scale and geo_scale[0] > 0.0 else 1000.0
            length = geo_scale[1] if len(geo_scale) > 1 and geo_scale[1] > 0.0 else 1000.0
            mesh = newton.Mesh.create_plane(width, length, compute_inertia=False)

        elif geo_type == newton.GeoType.SPHERE:
            radius = geo_scale[0]
            mesh = newton.Mesh.create_sphere(radius, compute_inertia=False)

        elif geo_type == newton.GeoType.CAPSULE:
            radius, half_height = geo_scale[:2]
            mesh = newton.Mesh.create_capsule(radius, half_height, up_axis=newton.Axis.Z, compute_inertia=False)

        elif geo_type == newton.GeoType.CYLINDER:
            radius, half_height = geo_scale[:2]
            barrel_radius = geo_scale[2] if len(geo_scale) > 2 else 0.0
            mesh = newton.Mesh.create_cylinder(
                radius,
                half_height,
                up_axis=newton.Axis.Z,
                barrel_radius=barrel_radius,
                compute_inertia=False,
            )

        elif geo_type == newton.GeoType.CONE:
            radius, half_height = geo_scale[:2]
            mesh = newton.Mesh.create_cone(radius, half_height, up_axis=newton.Axis.Z, compute_inertia=False)

        elif geo_type == newton.GeoType.BOX:
            if len(geo_scale) == 1:
                ext = (geo_scale[0],) * 3
            else:
                ext = tuple(geo_scale[:3])
            mesh = newton.Mesh.create_box(ext[0], ext[1], ext[2], duplicate_vertices=True, compute_inertia=False)

        elif geo_type == newton.GeoType.ELLIPSOID:
            # geo_scale contains (rx, ry, rz) semi-axes
            rx = geo_scale[0] if len(geo_scale) > 0 else 1.0
            ry = geo_scale[1] if len(geo_scale) > 1 else rx
            rz = geo_scale[2] if len(geo_scale) > 2 else rx
            mesh = newton.Mesh.create_ellipsoid(rx, ry, rz, compute_inertia=False)
        else:
            raise ValueError(f"log_geo does not support geo_type={geo_type} (name={name})")

        # Convert to Warp arrays and forward to log_mesh
        points = wp.array(mesh.vertices, dtype=wp.vec3, device=self.device)
        normals = wp.array(mesh.normals, dtype=wp.vec3, device=self.device)
        uvs = wp.array(mesh.uvs, dtype=wp.vec2, device=self.device)
        indices = wp.array(mesh.indices, dtype=wp.int32, device=self.device)

        self.log_mesh(name, points, indices, normals, uvs, hidden=hidden, texture=None)

    def log_gizmo(
        self,
        name: str,
        transform: wp.transform,
        *,
        translate: Sequence[Axis] | None = None,
        rotate: Sequence[Axis] | None = None,
        snap_to: wp.transform | None = None,
    ):
        """Log a gizmo GUI element for the given name and transform.

        Args:
            name: The name of the gizmo.
            transform: Gizmo transform with translation [m] and a unitless
                rotation quaternion.
            translate: Axes on which the translation handles are shown.
                Defaults to all axes when ``None``. Pass an empty sequence
                to hide all translation handles.
            rotate: Axes on which the rotation rings are shown.
                Defaults to all axes when ``None``. Pass an empty sequence
                to hide all rotation rings.
            snap_to: Optional world transform with translation [m] and a
                unitless rotation quaternion to apply when this gizmo is
                released by the user.
        """
        return

    @abstractmethod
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
        Register or update a mesh prototype in the viewer backend.

        Backends that support :meth:`activate` must route ``name`` through
        :meth:`_qualify` so that two layers logging the same path receive
        distinct backend objects. ``_qualify`` is idempotent and a no-op
        on the default layer.

        Args:
            name: Unique path/name for the mesh asset.
            points: Vertex positions as a Warp vec3 array.
            indices: Triangle index buffer as a Warp integer array.
            normals: Optional vertex normals as a Warp vec3 array.
            uvs: Optional texture coordinates as a Warp vec2 array.
            texture: Optional texture image array or path.
            hidden: Whether the mesh should be hidden.
            backface_culling: Whether back-face culling should be enabled.
            color: Optional base color as an RGB tuple with values in
                [0, 1]. Used when no texture is provided.
            roughness: Surface roughness in ``[0, 1]``. ``0`` is perfectly
                smooth, ``1`` is fully rough.
            metallic: Metallicity in ``[0, 1]``. ``0`` is dielectric, ``1``
                is metal.
            dynamic: Whether mesh topology may change between frames.
            opacity: Optional display opacity in [0, 1].
        """
        pass

    @abstractmethod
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
        Log a batch of mesh instances.

        Backends that support :meth:`activate` must route ``name`` and
        ``mesh`` through :meth:`_qualify` so that two layers logging the
        same path receive distinct backend objects.

        Args:
            name: Unique path/name for the instance batch.
            mesh: Path/name of a mesh previously registered via :meth:`log_mesh`.
            xforms: Optional per-instance transforms as a Warp transform array.
            scales: Optional per-instance scales as a Warp vec3 array.
            colors: Optional per-instance colors as a Warp vec3 array.
            materials: Optional per-instance material parameters as a Warp vec4 array.
            hidden: Whether the instance batch should be hidden.
            opacities: Optional per-instance opacity values as a Warp float array.
        """
        pass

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
    ):
        """
        Log capsules as instances. This is a specialized path for rendering capsules.
        If the viewer backend does not specialize this path, it will fall back to
        :meth:`log_instances`.

        Args:
            name: Unique path/name for the capsule batch.
            mesh: Path/name of a mesh previously registered via
                :meth:`log_mesh`.
            xforms: Optional per-capsule transforms as a Warp transform array.
            scales: Optional per-capsule scales as a Warp vec3 array.
            colors: Optional per-capsule colors as a Warp vec3 array.
            materials: Optional per-capsule material parameters as a Warp vec4 array.
            hidden: Whether the capsule batch should be hidden.
            opacities: Optional per-capsule opacity values as a Warp float array.
        """
        self.log_instances(
            self._qualify(name),
            mesh,
            xforms,
            scales,
            colors,
            materials,
            opacities=opacities,
            hidden=hidden,
        )

    @abstractmethod
    def log_lines(
        self,
        name: str,
        starts: wp.array[wp.vec3] | None,
        ends: wp.array[wp.vec3] | None,
        colors: (wp.array[wp.vec3] | wp.array[wp.float32] | tuple[float, float, float] | list[float] | None),
        width: float = 0.01,
        hidden: bool = False,
    ):
        """Log line segments for rendering.

        Lines are rendered as screen-space quads whose pixel width is
        controlled by the renderer (e.g. ``RendererGL.line_width``).
        The *width* parameter is currently unused and reserved for
        future world-space width support.

        Args:
            name: Unique path/name for the line batch.
            starts: Optional line start points as a Warp vec3 array.
            ends: Optional line end points as a Warp vec3 array.
            colors: Per-line colors as a Warp array, or a single RGB triplet.
            width: Reserved for future use (world-space line width).
                Currently ignored; line width is set in screen-space pixels
                via the renderer.
            hidden: Whether the line batch should be hidden.
        """
        pass

    def log_arrows(
        self,
        name: str,
        starts: wp.array[wp.vec3] | None,
        ends: wp.array[wp.vec3] | None,
        colors: (wp.array[wp.vec3] | wp.array[wp.float32] | tuple[float, float, float] | list[float] | None),
        width: float = 0.01,
        hidden: bool = False,
    ):
        """Log arrow segments (line + arrowhead) for rendering.

        The GL viewer renders these with a dedicated arrow shader that draws
        a screen-space quad line body plus a triangular arrowhead per segment.
        The RTX viewer renders cylinder shafts with cone heads in world space.
        Other backends fall back to :meth:`log_lines`.

        Args:
            name: Unique path/name for the arrow batch.
            starts: Optional arrow start points as a Warp vec3 array.
            ends: Optional arrow end points (arrowhead tip) as a Warp vec3 array.
            colors: Per-arrow colors as a Warp array, or a single RGB triplet.
            width: Shaft radius [m] in the RTX viewer. Ignored by the GL viewer,
                where arrow size is set in screen-space pixels via
                ``RendererGL.arrow_scale``.
            hidden: Whether the arrow batch should be hidden.
        """
        self.log_lines(self._qualify(name), starts, ends, colors, width=width, hidden=hidden)

    def log_wireframe_shape(  # noqa: B027
        self,
        name: str,
        vertex_data: np.ndarray | None,
        world_matrix: np.ndarray | None,
        hidden: bool = False,
    ):
        """Log a wireframe shape for rendering via the geometry-shader line pipeline.

        Args:
            name: Unique path/name for the wireframe shape.
            vertex_data: ``(N, 6)`` float32 array of interleaved ``[px,py,pz, cr,cg,cb]``
                line-segment vertices (pairs).  Pass ``None`` to keep existing
                geometry and only update the transform.
                An ``(N, 12)`` array may append the two adjacent face normals
                to enable silhouette-aware offset envelopes in X-ray mode.
            world_matrix: 4x4 float32 model-to-world matrix, or ``None`` to
                keep the current matrix.
            hidden: Whether the wireframe shape should be hidden.
        """
        pass

    def clear_wireframe_vbo_cache(self):  # noqa: B027
        """Clear the shared wireframe VBO cache (overridden by GL viewer)."""
        pass

    @abstractmethod
    def log_points(
        self,
        name: str,
        points: wp.array[wp.vec3] | None,
        radii: wp.array[wp.float32] | float | None = None,
        colors: (wp.array[wp.vec3] | wp.array[wp.float32] | tuple[float, float, float] | list[float] | None) = None,
        hidden: bool = False,
    ):
        """
        Log a point cloud for rendering.

        Args:
            name: Unique path/name for the point batch.
            points: Optional point positions as a Warp vec3 array.
            radii: Optional per-point radii array or a single radius value.
            colors: Optional per-point colors or a single RGB triplet.
            hidden: Whether the points should be hidden.
        """
        pass

    def log_gaussian(
        self,
        name: str,
        gaussian: newton.Gaussian,
        xform: wp.transformf | None = None,
        hidden: bool = False,
    ):
        """
        Log a :class:`newton.Gaussian` splat asset as a point cloud of spheres.

        Each Gaussian is rendered as a sphere positioned at its center, with
        radius equal to the largest per-axis scale and color derived from the
        DC spherical-harmonics coefficients.

        The default implementation is a no-op.  Override in viewer backends
        that support point-cloud rendering.

        Args:
            name: Unique path/name for the Gaussian point cloud.
            gaussian: The :class:`newton.Gaussian` asset to visualize.
            xform: Optional world-space transform applied to all splat centers.
            hidden: Whether the point cloud should be hidden.
        """
        return

    def log_image(self, name: str, image: wp.array[Any] | np.ndarray, *, fullscreen: bool = False) -> None:
        """
        Log an image (or batch of images) for display in the viewer.

        Args:
            name: Stable identifier. Subsequent calls with the same *name*
                update in place. In :class:`~newton.viewer.ViewerGL` and
                :class:`~newton.viewer.ViewerRTX`, each name gets one
                dockable window.
            image: Image array. Accepted shapes:

                * ``(H, W)`` -- single grayscale image
                * ``(H, W, C)`` -- single color image, ``C in (1, 3, 4)``
                * ``(N, H, W)`` -- batch of N grayscale images
                * ``(N, H, W, C)`` -- batch of N color images, ``C in (1, 3, 4)``

                Accepted dtypes: ``uint8`` (values in ``[0, 255]``) or
                ``float32`` (values in ``[0, 1]``). Values outside the range
                are clipped.
            fullscreen: In :class:`~newton.viewer.ViewerGL` and
                :class:`~newton.viewer.ViewerRTX`, display the image as the
                main viewer surface for the current frame instead of
                rendering the 3D scene. Other backends ignore this option.

        The base implementation is a no-op. Backends that render images,
        including :class:`~newton.viewer.ViewerGL`, :class:`~newton.viewer.ViewerRTX`,
        and :class:`~newton.viewer.ViewerViser`, override this method.
        """
        return

    @abstractmethod
    def log_array(self, name: str, array: wp.array[Any] | np.ndarray):
        """
        Log a numeric array for backend-specific visualization utilities.

        Args:
            name: Unique path/name for the array signal.
            array: Array data as a Warp array or NumPy array.
        """
        pass

    @abstractmethod
    def log_scalar(
        self,
        name: str,
        value: int | float | bool | np.number,
        *,
        clear: bool = False,
        smoothing: int = 1,
    ):
        """
        Log a scalar signal for backend-specific visualization utilities.

        Args:
            name: Unique path/name for the scalar signal.
            value: Scalar value to record.
            clear: If ``True``, discard previously recorded samples for
                *name* before logging the new value.
            smoothing: Number of raw samples to average before committing
                a point to the plot history.  Defaults to ``1`` (no smoothing).
        """
        pass

    @abstractmethod
    def apply_forces(self, state: newton.State):
        """
        Apply forces to the state from picking and wind (if available).

        Args:
            state: The current state of the simulation.
        """
        pass

    @property
    def supports_simulation_render_overlap(self) -> bool:
        """Whether this viewer can overlap a CUDA step with rendering."""
        return False

    def _supports_cuda_simulation_render_overlap(self) -> bool:
        """Return whether nonblocking CUDA streams are available."""
        if not self.device.is_cuda:
            return False
        try:
            from cuda.bindings import runtime as cuda_runtime  # noqa: PLC0415
        except ImportError:
            return False
        return hasattr(cuda_runtime, "cudaStreamCreateWithPriority")

    def synchronize_simulation_step(self) -> None:
        """Wait for a previously deferred simulation step to complete."""
        if self._deferred_simulation_in_flight:
            error = self._deferred_simulation_cuda_runtime.cudaStreamSynchronize(self._deferred_simulation_raw_stream)[
                0
            ]
            if int(error) != 0:
                raise RuntimeError(f"Failed to synchronize the deferred simulation stream: {error}")
            self._deferred_simulation_in_flight = False

    def _destroy_simulation_stream(self) -> None:
        """Drain and release the nonblocking simulation stream."""
        self.synchronize_simulation_step()
        stream = self._deferred_simulation_stream
        if stream is None:
            return
        stream.device.runtime.core.wp_cuda_stream_unregister(stream.device.context, stream.cuda_stream)
        stream.cuda_stream = None
        self._deferred_simulation_stream = None
        error = self._deferred_simulation_cuda_runtime.cudaStreamDestroy(self._deferred_simulation_raw_stream)[0]
        self._deferred_simulation_raw_stream = None
        self._deferred_simulation_cuda_runtime = None
        if int(error) != 0:
            raise RuntimeError(f"Failed to destroy the nonblocking CUDA stream: {error}")

    def launch_simulation_step(
        self,
        callback: Callable[[], None],
        *,
        prepare_render_state: Callable[[], None] | None = None,
    ) -> None:
        """Launch a simulation step concurrently with subsequent rendering.

        The simulation stream has higher scheduling priority than the default
        render stream. Priorities do not preempt running GPU work.

        When supplied, the callback copies a render snapshot on the simulation
        stream. It must wait for the last reader before reusing a snapshot buffer.
        Rendering waits only for that copy; the simulation step then
        continues on the same stream without waiting for rendering.

        Args:
            callback: Simulation step to enqueue on a nonblocking CUDA stream.
            prepare_render_state: Optional render-state snapshot callback.
        """
        if not self.supports_simulation_render_overlap:
            raise RuntimeError(f"Simulation/render overlap is unavailable for {type(self).__name__}.")
        if self._deferred_simulation_in_flight:
            raise RuntimeError("The previous deferred simulation step must be synchronized first.")
        if self._deferred_simulation_stream is None:
            from cuda.bindings import runtime as cuda_runtime  # noqa: PLC0415

            with wp.ScopedDevice(self.device):
                error, _least_priority, greatest_priority = cuda_runtime.cudaDeviceGetStreamPriorityRange()
                if int(error) != 0:
                    raise RuntimeError(f"Failed to query CUDA stream priorities: {error}")
                error, raw_stream = cuda_runtime.cudaStreamCreateWithPriority(
                    cuda_runtime.cudaStreamNonBlocking, greatest_priority
                )
                if int(error) != 0:
                    raise RuntimeError(f"Failed to create a nonblocking CUDA stream: {error}")
                try:
                    self._deferred_simulation_stream = wp.Stream(self.device, cuda_stream=int(raw_stream))
                except Exception:
                    cuda_runtime.cudaStreamDestroy(raw_stream)
                    raise
            self._deferred_simulation_raw_stream = raw_stream
            self._deferred_simulation_cuda_runtime = cuda_runtime

        render_stream = wp.get_stream(self.device)
        simulation_stream = self._deferred_simulation_stream
        # A snapshot or step callback can raise after enqueueing GPU work.
        self._deferred_simulation_in_flight = True
        if prepare_render_state is not None:
            with wp.ScopedStream(simulation_stream, sync_enter=False, sync_exit=False):
                prepare_render_state()
            wp.wait_stream(simulation_stream)
        else:
            # Preserve the original API for callers that snapshot on the
            # render stream before launching the deferred step.
            with wp.ScopedStream(simulation_stream, sync_enter=False, sync_exit=False):
                wp.wait_stream(render_stream)

        with wp.ScopedStream(simulation_stream, sync_enter=False, sync_exit=False):
            callback()

    @abstractmethod
    def close(self):
        """
        Close the viewer.
        """
        pass

    # handles a batch of mesh instances attached to bodies in the Newton Model
    class ShapeInstances:
        """
        A batch of shape instances.
        """

        def __init__(self, name: str, static: bool, flags: int, mesh: str, device: wp.Device):
            """
            Initialize the ShapeInstances.
            """
            self.name = name
            self.static = static
            self.flags = flags
            self.mesh = mesh
            self.device = device
            # Optional geometry type for specialized rendering paths (e.g., capsules).
            # -1 means "unknown / not set".
            self.geo_type = -1

            self.parents = []
            self.xforms = []
            self.scales = []
            self.colors = []
            """Color (vec3f) per instance."""
            self.opacities = []
            """Opacity (float) per instance."""
            self.transparent: bool = False
            """Whether this render batch belongs to the transparent pass."""
            self.materials = []
            self.worlds = []  # World index for each shape

            self.model_shapes = []

            self.world_xforms = None
            self._local_bounds: tuple[np.ndarray, np.ndarray] | None = None
            self.colors_changed: bool = False
            """Indicates that finalized
            ``ShapeInstances.colors`` changed and
            should be included in
            :meth:`~newton.viewer.ViewerBase.log_instances`.
            """
            self.opacities_changed: bool = False
            """Indicates that finalized
            ``ShapeInstances.opacities`` changed and should be included in
            :meth:`~newton.viewer.ViewerBase.log_instances`.
            """

        def add(
            self,
            parent: int,
            xform: wp.transform,
            scale: wp.vec3,
            color: wp.vec3,
            material: wp.vec4,
            shape_index: int,
            world: int = -1,
            opacity: float = 1.0,
        ):
            """
            Add an instance of the geometry to the batch.

            Args:
                parent: The parent body index.
                xform: The transform of the instance.
                scale: The scale of the instance.
                color: The color of the instance.
                material: The material of the instance.
                shape_index: The shape index.
                world: The world index.
                opacity: The opacity of the instance.
            """
            self.parents.append(parent)
            self.xforms.append(xform)
            self.scales.append(scale)
            self.colors.append(color)
            self.opacities.append(float(opacity))
            self.materials.append(material)
            self.worlds.append(world)
            self.model_shapes.append(shape_index)

        def _freeze_populated(self):
            """Store the instances added at population; variant rows are added to them on every selection."""
            self._populated = {
                "parents": np.asarray(self.parents, dtype=np.int32),
                "xforms": np.asarray(self.xforms, dtype=np.float32).reshape(-1, 7),
                "scales": np.asarray(self.scales, dtype=np.float32).reshape(-1, 3),
                "colors": np.asarray(self.colors, dtype=np.float32).reshape(-1, 3),
                "opacities": np.asarray(self.opacities, dtype=np.float32),
                "materials": np.asarray(self.materials, dtype=np.float32).reshape(-1, 4),
                "worlds": np.asarray(self.worlds, dtype=np.int32),
                "model_shapes": np.asarray(self.model_shapes, dtype=np.int32),
            }
            self.model_shapes = self._populated["model_shapes"]

        @property
        def _populated_count(self) -> int:
            """Number of instances added at population."""
            return len(self._populated["model_shapes"])

        def finalize(
            self,
            shape_colors: wp.array[wp.vec3] | None = None,
            shape_opacities: wp.array[wp.float32] | None = None,
        ):
            """
            Allocates the batch of shape instances as Warp arrays.

            Args:
                shape_colors: The colors of the shapes.
                shape_opacities: The opacities of the shapes.
            """
            self.parents = wp.array(self.parents, dtype=int, device=self.device)
            self.xforms = wp.array(self.xforms, dtype=wp.transform, device=self.device)
            self.scales = wp.array(self.scales, dtype=wp.vec3, device=self.device)
            if shape_colors is not None:
                assert len(shape_colors) == len(self.scales), "shape_colors length mismatch"
                self.colors = shape_colors
            else:
                self.colors = wp.array(self.colors, dtype=wp.vec3, device=self.device)
            if shape_opacities is not None:
                assert len(shape_opacities) == len(self.scales), "shape_opacities length mismatch"
                self.opacities = shape_opacities
            else:
                self.opacities = wp.array(self.opacities, dtype=wp.float32, device=self.device)
            self.materials = wp.array(self.materials, dtype=wp.vec4, device=self.device)
            self.worlds = wp.array(self.worlds, dtype=int, device=self.device)

            self.world_xforms = wp.zeros_like(self.xforms)

        def update(
            self,
            state: newton.State,
            world_offsets: wp.array[wp.vec3],
            layer_xform: wp.transform,
        ):
            """
            Update the world transforms of the shape instances.

            Args:
                state: The current state of the simulation.
                world_offsets: The world offsets.
                layer_xform: The per-layer rendering transform applied on top
                    of the per-world offsets.
            """
            from .kernels import update_shape_xforms  # noqa: PLC0415

            wp.launch(
                kernel=update_shape_xforms,
                dim=len(self.xforms),
                inputs=[
                    self.xforms,
                    self.parents,
                    state.body_q,
                    self.worlds,
                    world_offsets,
                    layer_xform,
                ],
                outputs=[self.world_xforms],
                device=self.device,
            )

    # returns a unique (non-stable) identifier for a geometry configuration
    def _hash_geometry(
        self, geo_type: int, geo_scale, thickness: float, is_solid: bool, geo_src=None, mirror: bool = False
    ) -> int:
        source_hash = geo_src._get_render_hash() if isinstance(geo_src, newton.Mesh) else geo_src
        geometry_hash = hash((int(geo_type), source_hash, *geo_scale, float(thickness), bool(is_solid), bool(mirror)))
        if isinstance(geo_src, newton.Mesh) and geo_src.texture is not None:
            geometry_hash = hash((geometry_hash, geo_src.texture_transform))
        return geometry_hash

    def _hash_shape(self, geo_hash, shape_static, shape_flags, shape_transparent: bool = False) -> int:
        return hash((geo_hash, shape_static, shape_flags, bool(shape_transparent)))

    def _get_scene_bounds(self) -> tuple[np.ndarray, np.ndarray] | None:
        """Bound displayed model geometry, excluding infinite planes.

        Read device data only on demand when framing the camera. Shape batches
        apply body, shape, world and layer transforms, and their model indices
        already exclude hidden worlds.
        """
        self._save_active_layer_state()
        lower = np.full(3, np.inf)
        upper = np.full(3, -np.inf)
        corners = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], dtype=np.float32)

        def include(points, radii=0.0):
            nonlocal lower, upper
            finite = np.isfinite(points).all(axis=1)
            radii = np.broadcast_to(radii, points.shape)[finite]
            points = points[finite]
            if len(points):
                lower = np.minimum(lower, (points - radii).min(axis=0))
                upper = np.maximum(upper, (points + radii).max(axis=0))

        for layer in self.layers.values():
            model = layer.model
            if model is None or not layer.visible:
                continue
            state = layer._last_state
            if state is None:
                state = model.state()
            if model.shape_count:
                local_lower = model.shape_collision_aabb_lower.numpy()
                local_upper = model.shape_collision_aabb_upper.numpy()
                shape_scales = model.shape_scale.numpy()
                shape_margins = model.shape_margin.numpy()
                shape_is_solid = model.shape_is_solid.numpy()
                batches = [
                    shapes
                    for shapes in layer._shape_instances.values()
                    if self._should_show_shape(shapes.flags, shapes.static, shapes.geo_type, layer=layer)
                ]
                if layer.show_collision:
                    batches.extend(layer._sdf_isomesh_instances.values())
                for shapes in batches:
                    if not len(shapes.model_shapes):
                        continue
                    # Some backends update their own packed transforms instead
                    # of these batches during rendering. Refresh only on F.
                    shapes.update(state, layer.world_offsets, layer.xform)
                    indices = np.asarray(shapes.model_shapes, dtype=np.int32)
                    visible = shapes.opacities.numpy() > 0.0
                    if shapes.geo_type == newton.GeoType.PLANE:
                        visible &= (shape_scales[indices, 0] > 0.0) & (shape_scales[indices, 1] > 0.0)
                    indices = indices[visible]
                    if not len(indices):
                        continue
                    transforms = shapes.world_xforms.numpy()[visible]
                    displayed_bounds = self._get_shape_framing_bounds(shapes)
                    if displayed_bounds is not None:
                        lo, hi = (bound[visible] for bound in displayed_bounds)
                        points = lo[:, None, :] + corners * (hi - lo)[:, None, :]
                    elif shapes._local_bounds is not None:
                        lo, hi = shapes._local_bounds
                        points = (lo + corners * (hi - lo))[None] * shapes.scales.numpy()[visible, None, :]
                    else:
                        lo, hi = local_lower[indices], local_upper[indices]
                        if shapes.geo_type == newton.GeoType.PLANE:
                            # Finite rendered planes use full width/length.
                            hi = shape_scales[indices].copy() * 0.5
                            hi[:, 2] = 0.0
                            lo = -hi
                        elif shapes.geo_type in (newton.GeoType.MESH, newton.GeoType.CONVEX_MESH):
                            # Solidification extrudes along unit normals before instance scaling.
                            shell = np.abs(shape_scales[indices] * shape_margins[indices, None])
                            shell *= ~shape_is_solid[indices, None]
                            lo, hi = lo - shell, hi + shell
                        points = lo[:, None, :] + corners * (hi - lo)[:, None, :]
                    points = quat_rotate_rows(transforms[:, None, 3:], points) + transforms[:, None, :3]
                    include(points.reshape(-1, 3))

            def world_visible(world, worlds=layer._visible_worlds):
                return world < 0 or worlds is None or world in worlds

            if layer.show_com or (layer.show_gaussians and layer._gaussian_instances):
                body_poses = state.body_q.numpy() if model.body_count else None
                offsets = layer.world_offsets.numpy() if layer.world_offsets is not None else None

                def world_matrix(
                    parent, xform, world, *, poses=body_poses, world_offsets=offsets, layer_xform=layer.xform
                ):
                    if parent >= 0:
                        xform = transform_multiply(transform_from_array(poses[parent]), xform)
                    if world_offsets is not None and 0 <= world < len(world_offsets):
                        xform = transform_add_translation(xform, world_offsets[world])
                    return transform_to_matrix(transform_multiply(layer_xform, xform))

                if layer.show_com and model.body_count:
                    coms = model.body_com.numpy()
                    radius = 0.5 * layer.scene_scale * self._com_scale()
                    for body, world in enumerate(model.body_world.numpy()):
                        if world_visible(world):
                            matrix = world_matrix(body, wp.transform(coms[body], wp.quat_identity()), world)
                            include(matrix[None, :3, 3], radius)

                if layer.show_gaussians:
                    for _, gaussian, parent, xform, world, flags, static in layer._gaussian_instances:
                        if not world_visible(world) or not self._should_show_shape(flags, static, layer=layer):
                            continue
                        indices = np.linspace(
                            0, gaussian.count - 1, min(gaussian.count, layer.gaussians_max_points), dtype=np.intp
                        )
                        matrix = world_matrix(parent, xform, world)
                        points = gaussian.positions[indices] @ matrix[:3, :3].T + matrix[:3, 3]
                        # Match the spheres used by ViewerGL.log_gaussian().
                        include(points, np.abs(np.mean(gaussian.scales[indices], axis=1))[:, None])

            for points, radii in self._get_deformable_framing_points(layer, state):
                include(points, radii)

            if layer.show_deformable_visual_meshes:
                for mesh in model.deformable_visual_meshes:
                    scratch = layer._deformable_visual_mesh_scratch.get(mesh.index)
                    if scratch is not None and world_visible(mesh.world):
                        # These evaluated vertices already include world and layer placement.
                        include(scratch[0].numpy())

        return (lower, upper) if np.isfinite(lower).all() else None

    def _get_shape_framing_bounds(self, shapes: ViewerBase.ShapeInstances) -> tuple[np.ndarray, np.ndarray] | None:
        """Return displayed per-instance local bounds, or use the model bounds.

        Backends can account for geometry displayed in different units from
        the collision model. Bounds include instance scale but exclude pose.
        """
        return None

    def _get_deformable_framing_points(
        self, layer: Layer, state: newton.State
    ) -> Iterator[tuple[np.ndarray, np.ndarray | float]]:
        """Yield displayed particle/surface points and radii for on-demand camera bounds.

        Backends with additional display transforms or visibility filtering
        override this hook. Host reads occur only when framing, not per frame.
        """
        model = layer.model
        groups = layer._triangle_appearance_groups or []
        if not model.particle_count or not (layer.show_particles or (layer.show_triangles and groups)):
            return
        points = state.particle_q.numpy()
        matrix = transform_to_matrix(layer.xform)
        points = points @ matrix[:3, :3].T + matrix[:3, 3]
        if layer.show_triangles:
            for _, indices, _, opacity in groups:
                if opacity > 0.0:
                    yield points[indices.numpy().reshape(-1)], 0.0
        if layer.show_particles:
            active = np.ones(model.particle_count, dtype=bool)
            if model.particle_flags is not None:
                active = (model.particle_flags.numpy() & int(newton.ParticleFlags.ACTIVE)) != 0
            yield points[active], model.particle_radius.numpy()[active, None]

    def _should_show_shape(
        self, flags: int, is_static: bool, geo_type: int | None = None, *, layer: Layer | None = None
    ) -> bool:
        """Determine if a shape should be visible based on current settings."""
        settings = self if layer is None else layer

        # A dedicated ground toggle hides plane shapes (e.g. the ground plane).
        if geo_type is not None and int(geo_type) == int(newton.GeoType.PLANE) and not settings.show_ground:
            return False

        has_collide_flag = bool(flags & int(newton.ShapeFlags.COLLIDE_SHAPES))
        has_visible_flag = bool(flags & int(newton.ShapeFlags.VISIBLE))

        # Static shapes override (e.g., for debugging)
        if is_static and settings.show_static:
            return True

        # Shapes can be both collision AND visual (e.g., ground plane).
        # Show if either relevant toggle is enabled.
        if has_collide_flag and settings.show_collision:
            return True

        if has_visible_flag and settings.show_visual:
            return True

        # Hide if shape has no enabled flags
        return False

    def _populate_geometry(
        self,
        geo_type: int,
        geo_scale,
        thickness: float,
        is_solid: bool,
        geo_src=None,
        mirror: bool = False,
    ) -> str:
        """Ensure a geometry mesh exists and return its mesh path.

        Computes a stable hash from the parameters; creates and caches the mesh path if needed.

        When ``mirror`` is True and ``geo_type`` is :class:`newton.GeoType.MESH` or
        :class:`newton.GeoType.CONVEX_MESH`, a winding-flipped variant of the source
        mesh is cached (at most one extra entry per source mesh, regardless of the
        actual signed scale). The instance is still rendered with its signed scale
        so the shader's normal transform stays consistent.
        """

        # normalize
        if isinstance(geo_scale, list | tuple | np.ndarray):
            scale_list = [float(v) for v in geo_scale]
        else:
            scale_list = [float(geo_scale)]

        # include geo_src in hash to match model-driven batching
        geo_hash = self._hash_geometry(
            int(geo_type),
            tuple(scale_list),
            float(thickness),
            bool(is_solid),
            geo_src,
            bool(mirror),
        )

        if geo_hash in self._geometry_cache:
            return self._geometry_cache[geo_hash]

        base_name = {
            newton.GeoType.PLANE: "plane",
            newton.GeoType.SPHERE: "sphere",
            newton.GeoType.CAPSULE: "capsule",
            newton.GeoType.CYLINDER: "cylinder",
            newton.GeoType.CONE: "cone",
            newton.GeoType.BOX: "box",
            newton.GeoType.ELLIPSOID: "ellipsoid",
            newton.GeoType.MESH: "mesh",
            newton.GeoType.CONVEX_MESH: "convex_hull",
            newton.GeoType.HFIELD: "heightfield",
        }.get(geo_type)

        if base_name is None:
            raise ValueError(f"Unsupported geo_type for ensure_geometry: {geo_type}")

        mesh_path = self._qualify(f"/geometry/{base_name}_{len(self._geometry_cache)}")

        if mirror and geo_type in (newton.GeoType.MESH, newton.GeoType.CONVEX_MESH) and geo_src is not None:
            self._log_mesh_winding_flipped(mesh_path, geo_src, thickness, is_solid, hidden=True)
        else:
            self.log_geo(
                mesh_path,
                int(geo_type),
                tuple(scale_list),
                float(thickness),
                bool(is_solid),
                geo_src=geo_src
                if geo_type in (newton.GeoType.MESH, newton.GeoType.CONVEX_MESH, newton.GeoType.HFIELD)
                else None,
                hidden=True,
            )
        self._geometry_cache[geo_hash] = mesh_path
        return mesh_path

    def _log_mesh_winding_flipped(
        self, name: str, src: newton.Mesh, thickness: float, is_solid: bool, hidden: bool
    ) -> None:
        """Upload a winding-flipped copy of ``src`` for use with mirrored (det<0) instances.

        The cached mesh has triangle indices swapped and any explicit per-vertex normals
        negated so back-face culling stays consistent on a mirrored instance and the
        shader's determinant-based normal flip yields outward shading normals.
        """
        if not is_solid:
            indices, points = solidify_mesh(src.indices, src.vertices, thickness)
        else:
            indices, points = src.indices, src.vertices

        idx_flipped = np.asarray(indices, dtype=np.int32).reshape(-1, 3).copy()
        idx_flipped[:, [1, 2]] = idx_flipped[:, [2, 1]]

        points_wp = wp.array(points, dtype=wp.vec3, device=self.device)
        indices_wp = wp.array(idx_flipped.flatten(), dtype=wp.int32, device=self.device)

        normals_wp = None
        if src._normals is not None:
            normals_wp = wp.array(-np.asarray(src._normals, dtype=np.float32), dtype=wp.vec3, device=self.device)

        uvs_wp = None
        transformed_uvs = _mesh_texture_uvs(src)
        if transformed_uvs is not None:
            uvs_wp = wp.array(transformed_uvs, dtype=wp.vec2, device=self.device)

        self.log_mesh(
            name,
            points_wp,
            indices_wp,
            normals_wp,
            uvs_wp,
            hidden=hidden,
            texture=getattr(src, "texture", None),
        )

    def _shape_render_geometry(
        self,
        geo_type: int,
        geo_scale: list[float],
        geo_thickness: float,
        geo_is_solid: bool,
        geo_src,
        flags: int,
        sdf_idx: int,
    ) -> tuple[int, str, int, wp.vec4, bool]:
        """Render geometry of a shape: geometry hash, mesh name, batch flags, material, and whether
        instances carry the shape scale (mesh-class shapes) instead of baking it into the geometry."""
        # Mesh-class shapes can carry signed scale. When det(scale) < 0 the GPU
        # mirrors the geometry, which reverses screen-space triangle winding;
        # cache a single winding-flipped variant per source mesh so back-face
        # culling stays consistent. The signed scale is still applied to the
        # instance so the shader's normal transform mirrors normals correctly.
        mirror = (
            geo_type in (newton.GeoType.MESH, newton.GeoType.CONVEX_MESH)
            and geo_scale[0] * geo_scale[1] * geo_scale[2] < 0.0
        )

        # check whether we can instance an already created shape with the same geometry.
        # For the mirrored variant of a mesh-class shape, the cached geometry is
        # independent of the actual scale magnitude (scale is applied at instance
        # time), so we collapse the magnitude in the cache key. Combined with the
        # ``mirror`` bit this guarantees at most one extra cached entry per source
        # mesh, irrespective of how many distinct signed scales share that source.
        hash_scale = (1.0, 1.0, 1.0) if mirror else tuple(geo_scale)
        geo_hash = self._hash_geometry(
            int(geo_type),
            hash_scale,
            float(geo_thickness),
            bool(geo_is_solid),
            geo_src,
            mirror,
        )

        # ensure geometry exists and get mesh path
        if geo_hash not in self._geometry_cache:
            mesh_name = self._populate_geometry(
                int(geo_type),
                hash_scale,
                float(geo_thickness),
                bool(geo_is_solid),
                geo_src=geo_src
                if geo_type
                in (
                    newton.GeoType.MESH,
                    newton.GeoType.CONVEX_MESH,
                    newton.GeoType.HFIELD,
                )
                else None,
                mirror=mirror,
            )
        else:
            mesh_name = self._geometry_cache[geo_hash]

        # For collision shapes that ALSO have the VISIBLE flag AND have SDF volumes,
        # treat the original mesh as visual geometry (the SDF isomesh will be rendered
        # separately for collision visualization).
        #
        # Shapes that only have COLLIDE_SHAPES (no VISIBLE) should remain as collision
        # shapes - these are typically convex hull approximations where a separate
        # visual-only copy exists.
        is_collision_shape = flags & int(newton.ShapeFlags.COLLIDE_SHAPES)
        is_visible = flags & int(newton.ShapeFlags.VISIBLE)
        # Check for texture SDF existence without computing the isomesh (lazy evaluation)
        has_sdf = sdf_idx >= 0 and self.model._texture_sdf_data is not None
        if is_collision_shape and is_visible and has_sdf:
            # Remove COLLIDE_SHAPES flag so this is treated as a visual shape
            flags = flags & ~int(newton.ShapeFlags.COLLIDE_SHAPES)

        material = wp.vec4(0.5, 0.0, 0.0, 0.0)  # roughness, metallic, checker, texture_enable
        uses_scale = geo_type in (newton.GeoType.MESH, newton.GeoType.CONVEX_MESH)
        if uses_scale:
            if getattr(geo_src, "roughness", None) is not None:
                material = wp.vec4(float(geo_src.roughness), material.y, material.z, material.w)
            if getattr(geo_src, "metallic", None) is not None:
                material = wp.vec4(material.x, float(geo_src.metallic), material.z, material.w)
            if geo_src is not None and geo_src._uvs is not None:
                has_texture = getattr(geo_src, "texture", None) is not None
                if has_texture:
                    material = wp.vec4(material.x, material.y, material.z, 1.0)
        # Planes keep their checkerboard material even when model.shape_color
        # is populated with resolved default colors.
        if geo_type == newton.GeoType.PLANE:
            material = wp.vec4(0.5, 0.0, 1.0, 0.0)
        return geo_hash, mesh_name, int(flags), material, uses_scale

    def _shape_batch(self, geo_hash: int, mesh_name: str, geo_type: int, static: bool, flags: int, transparent: bool):
        """The shape batch of a geometry and render options, created on first use."""
        shape_hash = self._hash_shape(geo_hash, static, flags, transparent)
        batch = self._shape_instances.get(shape_hash)
        if batch is None:
            shape_name = self._qualify(f"/model/shapes/shape_{len(self._shape_instances)}")
            batch = ViewerBase.ShapeInstances(shape_name, static, flags, mesh_name, self.device)
            batch.geo_type = geo_type
            batch.transparent = transparent
            self._shape_instances[shape_hash] = batch
        return batch

    # creates meshes and instances for each shape in the Model
    def _populate_shapes(self):
        """Group the model's shapes into instance batches.

        Shapes that agree on every input of their render geometry and batch form a group, whose geometry and
        batch are resolved once. Groups are visited in the order of their first shape, so geometry and batches
        are created, and named, in the order a pass over the shapes would create them. Each batch lists its
        shapes in index order.
        """
        # convert to NumPy
        shape_body = self.model.shape_body.numpy()
        shape_geo_src = self.model.shape_source
        shape_geo_type = self.model.shape_type.numpy()
        shape_geo_scale = self.model.shape_scale.numpy()
        shape_geo_thickness = self.model.shape_margin.numpy()
        shape_geo_is_solid = self.model.shape_is_solid.numpy()
        shape_transform = self.model.shape_transform.numpy()
        shape_flags = self.model.shape_flags.numpy()
        shape_world = self.model.shape_world.numpy()
        shape_display_color = self.model.shape_color.numpy() if self.model.shape_color is not None else None
        shape_display_opacity = self.model.shape_opacity.numpy() if self.model.shape_opacity is not None else None
        shape_sdf_index = self._shape_sdf_index_host
        shape_count = len(shape_body)
        shape_transparent_mask = np.zeros(shape_count, dtype=bool)
        # Variant rows are instanced per notify from the variant shape they hold, see _variant_instances().
        variant_row = (
            self.model._shape_variant_row.numpy() if self.model._has_variant_rows else np.zeros(shape_count, bool)
        )

        # skip shapes from non-visible worlds and variant rows
        keep = ~variant_row
        if self._visible_worlds is not None:
            keep &= (shape_world == -1) | np.isin(shape_world, list(self._visible_worlds))

        # Gaussians bypass the mesh instancing pipeline; render as point clouds.
        is_gaussian = shape_geo_type == int(newton.GeoType.GAUSSIAN)
        for s in np.flatnonzero(keep & is_gaussian).tolist():
            geo_src = shape_geo_src[s]
            if isinstance(geo_src, newton.Gaussian):
                parent = shape_body[s]
                xform = transform_from_array(shape_transform[s])
                gname = self._qualify(f"/model/gaussians/gaussian_{s}")
                self._gaussian_instances.append(
                    (gname, geo_src, int(parent), xform, int(shape_world[s]), int(shape_flags[s]), parent == -1)
                )
        shapes = np.flatnonzero(keep & ~is_gaussian)

        if shape_display_opacity is None:
            opacity = np.ones(len(shapes))
        else:
            # Clamp as max(0, min(1, x)) does, which maps NaN to 1; adding 0.0 turns -0.0 into 0.0.
            opacity = np.fmax(0.0, np.fmin(1.0, shape_display_opacity[shapes].astype(np.float64))) + 0.0
        transparent = opacity < OPAQUE_OPACITY_THRESHOLD
        shape_transparent_mask[shapes] = transparent

        batches = []
        if len(shapes):
            # One row per shape with every input of its render geometry and batch; adding 0.0 turns -0.0 into 0.0.
            _, source_index = np.unique(
                np.fromiter(map(id, shape_geo_src), dtype=np.uint64, count=shape_count), return_inverse=True
            )
            sdf = shape_sdf_index[shapes] >= 0 if shape_sdf_index is not None else np.zeros(len(shapes), bool)
            key = (
                np.column_stack(
                    (
                        source_index[shapes],
                        shape_geo_type[shapes],
                        shape_geo_scale[shapes],
                        shape_geo_thickness[shapes],
                        shape_geo_is_solid[shapes],
                        shape_flags[shapes],
                        sdf,
                        shape_body[shapes] == -1,
                        transparent,
                    )
                ).astype(np.float64)
                + 0.0
            )
            # Group by a hash of each row, much faster to sort than the rows themselves.
            row_hash = np.full(len(key), 0xCBF29CE484222325, dtype=np.uint64)
            for column in key.view(np.uint64).T:
                row_hash ^= column
                row_hash *= np.uint64(0x100000001B3)
                row_hash ^= row_hash >> np.uint64(29)
            _, first, group = np.unique(row_hash, return_index=True, return_inverse=True)
            if not np.array_equal(key[first[group]], key):
                # Two different rows share a hash, or a row holds NaN.
                _, first, group = np.unique(key, axis=0, return_index=True, return_inverse=True)
            # Number the groups in the order of their first shape.
            order = np.argsort(first, kind="stable")
            rank = np.empty_like(order)
            rank[order] = np.arange(len(order))
            group = rank[group.reshape(-1)]
            first = first[order]

            group_count = len(first)
            group_batch = np.empty(group_count, dtype=np.intp)
            group_material = np.empty((group_count, 4), dtype=np.float32)
            group_uses_scale = np.empty(group_count, dtype=bool)
            group_has_source_color = np.zeros(group_count, dtype=bool)
            group_source_color = np.zeros((group_count, 3), dtype=np.float32)
            batch_ordinals = {}
            for g, i in enumerate(first.tolist()):
                s = int(shapes[i])
                geo_type = shape_geo_type[s]
                geo_src = shape_geo_src[s]
                sdf_idx = int(shape_sdf_index[s]) if shape_sdf_index is not None else -1
                geo_hash, mesh_name, flags, material, uses_scale = self._shape_render_geometry(
                    geo_type,
                    [float(v) for v in shape_geo_scale[s]],
                    float(shape_geo_thickness[s]),
                    bool(shape_geo_is_solid[s]),
                    geo_src,
                    int(shape_flags[s]),
                    sdf_idx,
                )
                batch = self._shape_batch(
                    geo_hash, mesh_name, geo_type, shape_body[s] == -1, flags, bool(transparent[i])
                )
                ordinal = batch_ordinals.get(id(batch))
                if ordinal is None:
                    ordinal = batch_ordinals[id(batch)] = len(batches)
                    batches.append(batch)
                group_batch[g] = ordinal
                group_material[g] = np.asarray(material, dtype=np.float32)
                group_uses_scale[g] = uses_scale
                if uses_scale and shape_display_color is None and geo_src.color is not None:
                    group_has_source_color[g] = True
                    group_source_color[g] = np.asarray(geo_src.color[0:3], dtype=np.float32)

            scales = np.where(group_uses_scale[group][:, None], shape_geo_scale[shapes], np.float32(1.0))
            if shape_display_color is not None:
                colors = shape_display_color[shapes]
            else:
                # Use the shape index for color to ensure each collision shape has a different color
                palette = np.array(
                    [self._shape_color_map(i) for i in range(len(newton.ModelBuilder._SHAPE_COLOR_PALETTE))],
                    dtype=np.float32,
                )
                colors = palette[shapes % len(palette)]
                colors[(shape_flags[shapes] & int(newton.ShapeFlags.COLLIDE_SHAPES)) == 0] = 0.5
                has_source_color = group_has_source_color[group]
                colors[has_source_color] = group_source_color[group][has_source_color]
                colors[shape_geo_type[shapes] == int(newton.GeoType.PLANE)] = (0.125, 0.125, 0.15)

            # Order the instances by batch, keeping shape order within each batch.
            instance_batch = group_batch[group]
            by_batch = np.argsort(instance_batch, kind="stable")
            offsets = np.concatenate(([0], np.cumsum(np.bincount(instance_batch, minlength=len(batches))))).tolist()
            populated = {
                "parents": shape_body[shapes].astype(np.int32),
                "xforms": shape_transform[shapes].astype(np.float32).reshape(-1, 7),
                "scales": scales.astype(np.float32).reshape(-1, 3),
                "colors": colors.astype(np.float32).reshape(-1, 3),
                "opacities": opacity.astype(np.float32),
                "materials": group_material[group].reshape(-1, 4),
                "worlds": shape_world[shapes].astype(np.int32),
                "model_shapes": shapes.astype(np.int32),
            }
            populated = {name: values[by_batch] for name, values in populated.items()}
            for b, batch in enumerate(batches):
                lo, hi = offsets[b], offsets[b + 1]
                batch._populated = {name: values[lo:hi] for name, values in populated.items()}
                batch.model_shapes = batch._populated["model_shapes"]

        self._shape_transparent_mask = shape_transparent_mask
        self._shape_batches_have_transparency = bool(np.any(shape_transparent_mask))

        # Build shape -> batch reference mapping for change signalling
        shape_to_batch = np.full(shape_count, None, dtype=object)
        for batch in batches:
            shape_to_batch[batch.model_shapes] = batch
        self._shape_to_batch = shape_to_batch.tolist()
        self._variant_shape_render = None
        self._select_shape_instances()

    def _variant_shape_render_geometry(self, q: int) -> tuple[int, str, int, wp.vec4, bool]:
        """Render geometry of variant shape ``q``, created on first use."""
        if q not in self._variant_shape_render:
            types, scales, margins, solids, flags, sdf_index = self._variant_shape_render_args
            self._variant_shape_render[q] = self._shape_render_geometry(
                types[q],
                [float(v) for v in scales[q]],
                float(margins[q]),
                bool(solids[q]),
                self.model._variant_shape_source[q],
                int(flags[q]),
                int(sdf_index[q]),
            )
        return self._variant_shape_render[q]

    def _variant_instances(self) -> tuple[dict[str, np.ndarray], np.ndarray] | None:
        """Instances of the variant rows that hold a variant shape, and the batch ordinal of each.

        A variant shape gets its render geometry the first time a row holds it; every call groups
        the rows by the variant shape they hold, creating batches on first use, so its cost does not
        depend on the number of variants.
        """
        model = self.model
        if not model._has_variant_rows:
            return None
        if self._variant_shape_render is None:
            geometry = model._variant_shape_geometry
            types = geometry["shape_type"].numpy()
            scales = geometry["shape_scale"].numpy()
            margins = geometry["shape_margin"].numpy()
            solids = geometry["shape_is_solid"].numpy()
            flags = geometry["shape_flags"].numpy()
            sdf_index = geometry["_shape_sdf_index"].numpy()
            self._variant_shape_render = {}
            self._variant_shape_render_args = (types, scales, margins, solids, flags, sdf_index)
            self._variant_shape_types = types
            rows = model._variant_row_shapes.numpy()
            self._variant_row_shapes = rows
            self._variant_row_body = model.shape_body.numpy()[rows]
            self._variant_row_world = model.shape_world.numpy()[rows]
        rows = self._variant_row_shapes
        held = model._shape_variant_shape.numpy()[rows]
        opacity = np.clip(model.shape_opacity.numpy()[rows], 0.0, 1.0)
        keep = held >= 0
        if self._visible_worlds is not None:
            visible = np.zeros(model.world_count + 1, dtype=bool)
            visible[[w for w in self._visible_worlds if 0 <= w < model.world_count]] = True
            visible[-1] = True
            keep &= visible[self._variant_row_world]
        rows, held, opacity = rows[keep], held[keep], opacity[keep]
        static = self._variant_row_body[keep] < 0
        transparent = opacity < OPAQUE_OPACITY_THRESHOLD

        # One batch per held variant shape and render pass.
        combos, inverse = np.unique(held * 4 + static * 2 + transparent, return_inverse=True)
        batch_index = {id(b): i for i, b in enumerate(self._shape_instances.values())}
        ordinals = np.empty(len(combos), dtype=np.int64)
        materials = np.empty((len(combos), 4), dtype=np.float32)
        uses_scale = np.empty(len(combos), dtype=bool)
        for c, combo in enumerate(combos.tolist()):
            q = combo // 4
            geo_hash, mesh_name, flags, material, scaled = self._variant_shape_render_geometry(q)
            batch = self._shape_batch(
                geo_hash, mesh_name, self._variant_shape_types[q], bool(combo & 2), flags, bool(combo & 1)
            )
            ordinals[c] = batch_index.setdefault(id(batch), len(batch_index))
            materials[c] = np.asarray(material, dtype=np.float32)
            uses_scale[c] = scaled
        scales = np.where(
            uses_scale[inverse][:, None], model.shape_scale.numpy()[rows], np.ones((len(rows), 3), dtype=np.float32)
        )
        self._shape_transparent_mask[rows] = transparent
        instances = {
            "parents": self._variant_row_body[keep].astype(np.int32),
            "xforms": model.shape_transform.numpy()[rows],
            "scales": scales.astype(np.float32),
            "colors": model.shape_color.numpy()[rows],
            "opacities": opacity.astype(np.float32),
            "materials": materials[inverse],
            "worlds": self._variant_row_world[keep].astype(np.int32),
            "model_shapes": rows.astype(np.int32),
        }
        return instances, ordinals[inverse]

    def _select_shape_instances(self) -> None:
        """Upload the instances of every batch and rebuild the instance maps.

        Regular shapes keep the instances added at population. Variant rows are grouped by the
        variant shape they hold on every call, without recompiling geometry. All batches are
        uploaded together with one transfer per attribute; each batch views its slice of the
        packed arrays.
        """
        variant_instances = self._variant_instances()

        batches = list(self._shape_instances.values())
        order = np.argsort([batch.static for batch in batches], kind="stable")
        if variant_instances is not None:
            instances, ordinals = variant_instances
            variant_instances = instances, np.argsort(order)[ordinals]
        batches = [batches[i] for i in order]
        self._shape_instances = dict(sorted(self._shape_instances.items(), key=lambda item: item[1].static))
        for batch in batches:
            if getattr(batch, "_populated", None) is None:
                # Created for variant rows after population.
                batch._freeze_populated()
        if not batches:
            self._shape_instance_arrays = {}
            self.model_shape_color = None
            self.model_shape_opacity = None
            self._shape_to_slot = np.full(len(self._shape_to_batch), -1, dtype=np.int32)
            self._slot_to_shape = np.empty(0, dtype=np.int32)
            self._slot_to_shape_wp = None
            return
        all_instances = {
            name: np.concatenate([batch._populated[name] for batch in batches]) for name in batches[0]._populated
        }
        ordinals = np.repeat(np.arange(len(batches)), [batch._populated_count for batch in batches])
        if variant_instances is not None:
            instances, instance_ordinals = variant_instances
            all_instances = {name: np.concatenate((values, instances[name])) for name, values in all_instances.items()}
            ordinals = np.concatenate((ordinals, instance_ordinals))
            order = np.argsort(ordinals, kind="stable")
            all_instances = {name: values[order] for name, values in all_instances.items()}
        counts = np.bincount(ordinals, minlength=len(batches))
        offsets = np.cumsum([0, *counts]).tolist()
        total_instances = int(offsets[-1])

        def upload(name, dtype):
            return wp.array(all_instances[name], dtype=dtype, device=self.device)

        empty = {
            name: wp.empty(0, dtype=dtype, device=self.device)
            for name, dtype in (("int", int), ("transform", wp.transform), ("vec3", wp.vec3), ("vec4", wp.vec4))
        }
        empty["float32"] = wp.empty(0, dtype=wp.float32, device=self.device)
        packed = {
            "parents": (upload("parents", int), "int"),
            "xforms": (upload("xforms", wp.transform), "transform"),
            "scales": (upload("scales", wp.vec3), "vec3"),
            "colors": (upload("colors", wp.vec3), "vec3"),
            "opacities": (upload("opacities", wp.float32), "float32"),
            "materials": (upload("materials", wp.vec4), "vec4"),
            "worlds": (upload("worlds", int), "int"),
            "world_xforms": (wp.zeros(total_instances, dtype=wp.transform, device=self.device), "transform"),
        }
        self._shape_instance_arrays = {name: values for name, (values, _) in packed.items()}
        self.model_shape_color = packed["colors"][0] if total_instances else None
        self.model_shape_opacity = packed["opacities"][0] if total_instances else None

        shape_to_batch = [None] * len(self._shape_to_batch)
        for b_idx, batch in enumerate(batches):
            lo, hi = offsets[b_idx], offsets[b_idx + 1]
            for name, (values, kind) in packed.items():
                setattr(batch, name, values[lo:hi] if hi > lo else empty[kind])
            batch.model_shapes = all_instances["model_shapes"][lo:hi]
            # Variant rows may move between batches or become empty. Consumers
            # such as selection outlines must follow the displayed instances.
            for shape in batch.model_shapes:
                shape_to_batch[shape] = batch

        self._shape_to_batch = shape_to_batch

        slot_to_shape = all_instances["model_shapes"].astype(np.int32)
        shape_to_slot = np.full(len(self._shape_to_batch), -1, dtype=np.int32)
        shape_to_slot[slot_to_shape] = np.arange(total_instances, dtype=np.int32)
        self._shape_to_slot = shape_to_slot
        self._slot_to_shape = slot_to_shape
        self._slot_to_shape_wp = (
            wp.array(slot_to_shape, dtype=wp.int32, device=self.device) if total_instances else None
        )
        self._shape_batches_have_transparency = bool(np.any(self._shape_transparent_mask))

        # Note: SDF isomesh instances are populated lazily when show_collision is True
        # to avoid GPU memory allocation until actually needed for visualization

    def _isomesh_batch(self, sdf_idx: int, static: bool, flags: int):
        """The SDF isomesh batch of a texture SDF and whether it carries the shape scale, or ``None``."""
        isomesh = self._get_sdf_isomesh(sdf_idx)
        if isomesh is None:
            return None, False
        # Create isomesh geometry (always use (1,1,1) for geometry since isomesh is in SDF space)
        geo_type = newton.GeoType.MESH
        geo_scale = (1.0, 1.0, 1.0)
        geo_hash = self._hash_geometry(int(geo_type), geo_scale, 0.0, True, isomesh)
        # Ensure geometry exists and get mesh path
        if geo_hash not in self._geometry_cache:
            mesh_name = self._populate_geometry(int(geo_type), geo_scale, 0.0, True, geo_src=isomesh)
        else:
            mesh_name = self._geometry_cache[geo_hash]
        # Use the geo_hash as the batch key for SDF isomesh instances
        batch = self._sdf_isomesh_instances.get(geo_hash)
        if batch is None:
            shape_name = self._qualify(f"/model/sdf_isomesh/isomesh_{len(self._sdf_isomesh_instances)}")
            batch = ViewerBase.ShapeInstances(shape_name, static, flags, mesh_name, self.device)
            batch.geo_type = geo_type
            self._sdf_isomesh_instances[geo_hash] = batch
            batch._local_bounds = (isomesh.vertices.min(axis=0), isomesh.vertices.max(axis=0))
        # Apply shape scale if not baked into SDF
        scale_baked = (
            bool(self._texture_sdf_host[sdf_idx]["scale_baked"]) if self._texture_sdf_host is not None else True
        )
        return batch, not scale_baked

    def _populate_sdf_isomesh_instances(self):
        """Create shape instances for SDF isomeshes (marching cubes visualization).

        These are rendered separately based on the show_collision flag to allow
        independent control of visual mesh and SDF collision visualization.
        """
        if self.model is None:
            return

        shape_body = self.model.shape_body.numpy()
        shape_transform = self.model.shape_transform.numpy()
        shape_flags = self.model.shape_flags.numpy()
        shape_world = self.model.shape_world.numpy()
        shape_geo_scale = self.model.shape_scale.numpy()
        self._texture_sdf_host = (
            self.model._texture_sdf_data.numpy() if self.model._texture_sdf_data is not None else None
        )
        shape_sdf_index = self._shape_sdf_index_host
        shape_count = len(shape_body)
        variant_row = (
            self.model._shape_variant_row.numpy() if self.model._has_variant_rows else np.zeros(shape_count, bool)
        )

        for s in range(shape_count):
            # skip shapes from non-visible worlds; variant rows follow their variant shapes
            if not self._should_render_world(int(shape_world[s])) or variant_row[s]:
                continue

            # Only process collision shapes with texture SDFs
            if not shape_flags[s] & int(newton.ShapeFlags.COLLIDE_SHAPES):
                continue
            sdf_idx = int(shape_sdf_index[s]) if shape_sdf_index is not None else -1
            batch, uses_scale = self._isomesh_batch(sdf_idx, shape_body[s] == -1, int(shape_flags[s]))
            if batch is None:
                continue

            batch.add(
                parent=shape_body[s],
                xform=transform_from_array(shape_transform[s]),
                scale=np.asarray(shape_geo_scale[s], dtype=np.float32) if uses_scale else np.array([1.0, 1.0, 1.0]),
                # Use distinct collision color palette (different from visual shapes)
                color=wp.vec3(self._collision_color_map(s)),
                material=wp.vec4(0.3, 0.0, 0.0, 0.0),  # roughness, metallic, checker, texture_enable
                opacity=1.0,
                shape_index=s,
                world=shape_world[s],
            )

        for batch in self._sdf_isomesh_instances.values():
            batch._freeze_populated()
        self._select_isomesh_instances()

    def _select_isomesh_instances(self) -> None:
        """Set the instances of every SDF isomesh batch: its regular shapes plus the variant rows that
        hold a colliding variant shape with a texture SDF."""
        row_instances: dict[int, list[int]] = {}
        uses_scale: dict[int, bool] = {}
        if self.model._has_variant_rows:
            rows = self.model._variant_row_shapes.numpy()
            held = self.model._shape_variant_shape.numpy()
            flags = self.model.shape_flags.numpy()
            sdf_index = self.model._shape_sdf_index.numpy()
            body = self.model.shape_body.numpy()
            world = self.model.shape_world.numpy()
            for s in rows[held[rows] >= 0].tolist():
                if not self._should_render_world(world[s]) or not flags[s] & int(newton.ShapeFlags.COLLIDE_SHAPES):
                    continue
                batch, scaled = self._isomesh_batch(int(sdf_index[s]), body[s] == -1, int(flags[s]))
                if batch is not None:
                    row_instances.setdefault(id(batch), []).append(s)
                    uses_scale[id(batch)] = scaled
        if row_instances:
            shape_body = self.model.shape_body.numpy()
            shape_world = self.model.shape_world.numpy()
            shape_transform = self.model.shape_transform.numpy()
            shape_scale = self.model.shape_scale.numpy()
        for batch in self._sdf_isomesh_instances.values():
            if getattr(batch, "_populated", None) is None:
                # Created for variant rows after population.
                batch._freeze_populated()
            arrays = dict(batch._populated)
            shapes = row_instances.get(id(batch))
            if shapes:
                shapes = np.asarray(shapes, dtype=np.int32)
                extra = {
                    "parents": shape_body[shapes].astype(np.int32),
                    "xforms": shape_transform[shapes],
                    "scales": shape_scale[shapes] if uses_scale[id(batch)] else np.ones((len(shapes), 3), np.float32),
                    "colors": np.asarray([self._collision_color_map(s) for s in shapes.tolist()], dtype=np.float32),
                    "opacities": np.ones(len(shapes), dtype=np.float32),
                    "materials": np.tile(np.array([0.3, 0.0, 0.0, 0.0], dtype=np.float32), (len(shapes), 1)),
                    "worlds": shape_world[shapes].astype(np.int32),
                    "model_shapes": shapes,
                }
                arrays = {name: np.concatenate((values, extra[name])) for name, values in arrays.items()}
            for name, values in arrays.items():
                setattr(batch, name, values)
            batch.finalize()

    def _log_inertia_boxes(self, state: newton.State):
        """Render inertia boxes as wireframe lines."""
        if not self.show_inertia_boxes or self._layer_force_hidden():
            self.log_lines(self._qualify("/model/inertia_boxes"), None, None, None)
            return

        body_count = self.model.body_count
        if body_count == 0:
            return

        # 12 edges per body
        num_lines = body_count * 12

        if self._inertia_box_points0 is None or len(self._inertia_box_points0) < num_lines:
            self._inertia_box_points0 = wp.zeros(num_lines, dtype=wp.vec3, device=self.device)
            self._inertia_box_points1 = wp.zeros(num_lines, dtype=wp.vec3, device=self.device)
            self._inertia_box_colors = wp.zeros(num_lines, dtype=wp.vec3, device=self.device)

        from .kernels import compute_inertia_box_lines  # noqa: PLC0415

        wp.launch(
            kernel=compute_inertia_box_lines,
            dim=num_lines,
            inputs=[
                state.body_q,
                self.model.body_com,
                self.model.body_inertia,
                self.model.body_inv_mass,
                self.model.body_world,
                self.world_offsets,
                self.layer.xform,
                self._visible_worlds_mask,
                wp.vec3(0.5, 0.5, 0.5),  # color
            ],
            outputs=[
                self._inertia_box_points0,
                self._inertia_box_points1,
                self._inertia_box_colors,
            ],
            device=self.device,
        )

        self.log_lines(
            self._qualify("/model/inertia_boxes"),
            self._inertia_box_points0,
            self._inertia_box_points1,
            self._inertia_box_colors,
        )

    def _compute_shape_offset_mesh(
        self,
        shape_idx: int,
        mode: ViewerBase.SDFMarginMode,
        margin_np: np.ndarray,
        gap_np: np.ndarray,
        type_np: np.ndarray,
        scale_np: np.ndarray,
        sources: list[Any] | None = None,
    ) -> newton.Mesh | None:
        """Compute the offset isosurface mesh for a collision shape.

        Args:
            shape_idx: Index of the shape in the model.
            mode: Which offset to use (MARGIN or MARGIN_GAP).
            margin_np: Pre-snapshotted ``shape_margin`` host array.
            gap_np: Pre-snapshotted ``shape_gap`` host array.
            type_np: Pre-snapshotted ``shape_type`` host array.
            scale_np: Pre-snapshotted ``shape_scale`` host array.
            sources: Current shape sources; defaults to :attr:`Model.shape_source <newton.Model.shape_source>`.

        Returns:
            Mesh for the offset surface, or ``None`` if unavailable.
        """
        if self.model is None or mode == self.SDFMarginMode.OFF:
            return None

        shape_margin_val = float(margin_np[shape_idx])

        if mode == self.SDFMarginMode.MARGIN:
            offset = shape_margin_val
        else:
            offset = shape_margin_val + float(gap_np[shape_idx])

        if offset < 0.0:
            return None

        geo_type = int(type_np[shape_idx])
        geo_scale = [float(v) for v in scale_np[shape_idx]]
        geo_src = (self.model.shape_source if sources is None else sources)[shape_idx]

        # Replicated meshes share the same SDF object via Mesh.__deepcopy__,
        # so keying on id(sdf) deduplicates across worlds.
        geo_identity = id(getattr(geo_src, "sdf", None) or geo_src) if geo_src is not None else 0
        cache_key = (geo_type, tuple(geo_scale), geo_identity, offset)

        if cache_key in self._sdf_margin_mesh_cache:
            return self._sdf_margin_mesh_cache[cache_key]

        from ..geometry.sdf_utils import compute_offset_mesh  # noqa: PLC0415

        mesh = compute_offset_mesh(
            shape_type=geo_type,
            shape_geo=geo_src if geo_type in (newton.GeoType.MESH, newton.GeoType.CONVEX_MESH) else None,
            shape_scale=geo_scale,
            offset=offset,
            device=self.device,
        )
        self._sdf_margin_mesh_cache[cache_key] = mesh
        return mesh

    @staticmethod
    def _extract_wireframe_edges(mesh: newton.Mesh, color: tuple[float, float, float]) -> np.ndarray:
        """Extract deduplicated edges from a mesh and return interleaved vertex data.

        Args:
            mesh: Source mesh.
            color: RGB colour tuple applied to every vertex.

        Returns:
            ``(E*2, 12)`` float32 positions, colors, and adjacent face normals.
        """
        verts = np.asarray(mesh.vertices, dtype=np.float32).reshape(-1, 3)
        indices = np.asarray(mesh.indices, dtype=np.int32).reshape(-1, 3)

        # Offset isosurfaces can duplicate vertices at triangle boundaries.
        # Weld coincident positions for adjacency without changing the mesh.
        verts, remap = np.unique(verts, axis=0, return_inverse=True)
        indices = remap[indices]
        # Adjacent face normals let the GPU emphasize silhouettes without any
        # camera-dependent mesh rebuilds or additional device readbacks.
        edges = np.sort(np.concatenate((indices[:, :2], indices[:, 1:], indices[:, ::2])), axis=1)
        unique, first, inverse, counts = np.unique(
            edges, axis=0, return_index=True, return_inverse=True, return_counts=True
        )
        last = np.zeros(len(unique), dtype=int)
        np.maximum.at(last, inverse, np.arange(len(edges)))
        normals = np.cross(verts[indices[:, 1]] - verts[indices[:, 0]], verts[indices[:, 2]] - verts[indices[:, 0]])
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
        n0 = normals[first % len(indices)]
        n1 = normals[last % len(indices)]
        n1[counts == 1] = -n0[counts == 1]
        data = np.empty((len(unique), 2, 12), dtype=np.float32)
        data[:, :, :3] = verts[unique]
        data[:, :, 3:6] = color
        data[:, :, 6:9] = n0[:, None, :]
        data[:, :, 9:12] = n1[:, None, :]
        return data.reshape(-1, 12)

    def _populate_sdf_margin_edges(
        self,
        mode: ViewerBase.SDFMarginMode,
        target: dict[int, tuple[np.ndarray, int, np.ndarray, int]],
    ):
        """Compute offset meshes and extract wireframe edge data for every collision shape.

        Wireframe edge data are written into *target* (keyed by shape index).
        """
        if self.model is None:
            return

        if mode == self.SDFMarginMode.MARGIN:
            color_rgb = (0.25, 0.85, 1.0)  # cyan margin
        else:
            color_rgb = (0.72, 0.55, 1.0)  # violet margin + gap; orange remains selection

        shape_body = self.model.shape_body.numpy()
        shape_flags = self.model.shape_flags.numpy()
        shape_world = self.model.shape_world.numpy()
        shape_transform = self.model.shape_transform.numpy()
        margin_np = self.model.shape_margin.numpy()
        gap_np = self.model.shape_gap.numpy()
        type_np = self.model.shape_type.numpy()
        scale_np = self.model.shape_scale.numpy()
        shape_count = len(shape_body)

        variant_rows = self.model._shape_variant_row.numpy() if self.model._has_variant_rows else None
        held = self.model._shape_variant_shape.numpy() if variant_rows is not None else None
        sources = self.model._shape_current_sources() if variant_rows is not None else None
        for s in range(shape_count):
            if not (shape_flags[s] & int(newton.ShapeFlags.COLLIDE_SHAPES)):
                continue
            if variant_rows is not None and variant_rows[s] and held[s] < 0:
                continue

            offset_mesh = self._compute_shape_offset_mesh(
                s, mode, margin_np, gap_np, type_np, scale_np, sources=sources
            )
            if offset_mesh is None:
                continue

            vd_key = (id(offset_mesh), color_rgb)
            vertex_data = self._sdf_margin_vdata_cache.get(vd_key)
            if vertex_data is None:
                vertex_data = self._extract_wireframe_edges(offset_mesh, color_rgb)
                self._sdf_margin_vdata_cache[vd_key] = vertex_data

            body_idx = int(shape_body[s])
            world_idx = int(shape_world[s])
            shape_xf = shape_transform[s].copy()
            target[s] = (vertex_data, body_idx, shape_xf, world_idx)

    @staticmethod
    def _transform_to_mat44(tf: np.ndarray) -> np.ndarray:
        """Convert a 7-element Warp transform ``[tx,ty,tz, qx,qy,qz,qw]`` to a flat column-major 4x4 matrix.

        Returns a shape ``(16,)`` float32 array laid out column-by-column
        (OpenGL convention), matching the format used by pyglet ``Mat4``.
        """
        px, py, pz = float(tf[0]), float(tf[1]), float(tf[2])
        qx, qy, qz, qw = float(tf[3]), float(tf[4]), float(tf[5]), float(tf[6])
        x2, y2, z2 = 2 * qx * qx, 2 * qy * qy, 2 * qz * qz
        xy, xz, yz = 2 * qx * qy, 2 * qx * qz, 2 * qy * qz
        wx, wy, wz = 2 * qw * qx, 2 * qw * qy, 2 * qw * qz
        # fmt: off
        return np.array([
            1 - y2 - z2,  xy + wz,      xz - wy,      0,   # column 0
            xy - wz,      1 - x2 - z2,  yz + wx,       0,   # column 1
            xz + wy,      yz - wx,       1 - x2 - y2,  0,   # column 2
            px,            py,            pz,            1,   # column 3
        ], dtype=np.float32)
        # fmt: on

    def _log_sdf_margin_wireframes(self, state: newton.State):
        """Update and render SDF margin wireframe edges."""
        mode = self.sdf_margin_mode
        visible = mode != self.SDFMarginMode.OFF and not self._layer_force_hidden()

        if self.model_changed:
            self._sdf_margin_edge_caches.clear()
            self._sdf_margin_mesh_cache.clear()
            self._sdf_margin_vdata_cache.clear()
            self.clear_wireframe_vbo_cache()

        if visible:
            edge_cache = self._sdf_margin_edge_caches.get(mode)
            if edge_cache is None:
                edge_cache = {}
                self._populate_sdf_margin_edges(mode, edge_cache)
                self._sdf_margin_edge_caches[mode] = edge_cache

                identity = np.eye(4, dtype=np.float32).ravel(order="F")
                for s, (vertex_data, _body_idx, _shape_xf, _world_idx) in edge_cache.items():
                    name = self._qualify(f"/model/sdf_margin_wf/{mode.value}/{s}")
                    self.log_wireframe_shape(name, vertex_data, identity, hidden=False)

        # Hide inactive modes, show active mode
        for cached_mode, cached_edges in self._sdf_margin_edge_caches.items():
            hidden = not visible or cached_mode != mode
            for s in cached_edges:
                name = self._qualify(f"/model/sdf_margin_wf/{cached_mode.value}/{s}")
                self.log_wireframe_shape(name, None, None, hidden=hidden)

        if not visible:
            return

        # Update world transforms for the active mode
        body_q = state.body_q.numpy() if state is not None and state.body_q is not None else None
        offsets_np = self.world_offsets.numpy() if self.world_offsets is not None else None
        layer_mat_np = self._transform_to_mat44(self.layer.xform).reshape(4, 4, order="F")

        for s, (_vertex_data, body_idx, shape_xf, world_idx) in edge_cache.items():
            name = self._qualify(f"/model/sdf_margin_wf/{mode.value}/{s}")
            shape_mat = self._transform_to_mat44(shape_xf)
            if body_idx >= 0 and body_q is not None:
                body_mat = self._transform_to_mat44(body_q[body_idx])
                bm = body_mat.reshape(4, 4, order="F")
                sm = shape_mat.reshape(4, 4, order="F")
                world_mat = (bm @ sm).ravel(order="F")
            else:
                world_mat = shape_mat.copy()
            if offsets_np is not None and world_idx >= 0:
                world_mat[12] += offsets_np[world_idx][0]
                world_mat[13] += offsets_np[world_idx][1]
                world_mat[14] += offsets_np[world_idx][2]
            world_mat = (layer_mat_np @ world_mat.reshape(4, 4, order="F")).ravel(order="F")
            self.log_wireframe_shape(name, None, world_mat, hidden=not self._should_render_world(world_idx))

    def _log_joints(self, state: newton.State):
        """
        Creates line segments for joint basis vectors for rendering.
        Args:
            state: Current simulation state
        """
        if not self.show_joints or self._layer_force_hidden():
            self.log_lines(self._qualify("/model/joints"), None, None, None)
            return

        # Get the number of joints
        num_joints = len(self.model.joint_type)
        if num_joints == 0:
            return

        # Each joint produces 3 lines (x, y, z axes)
        max_lines = num_joints * 3

        # Ensure we have buffers for joint line endpoints
        if self._joint_points0 is None or len(self._joint_points0) < max_lines:
            self._joint_points0 = wp.zeros(max_lines, dtype=wp.vec3, device=self.device)
            self._joint_points1 = wp.zeros(max_lines, dtype=wp.vec3, device=self.device)
            self._joint_colors = wp.zeros(max_lines, dtype=wp.vec3, device=self.device)

        # Run the kernel to compute joint basis lines
        # Launch with 3 * num_joints threads (3 lines per joint)
        from .kernels import compute_joint_basis_lines  # noqa: PLC0415

        wp.launch(
            kernel=compute_joint_basis_lines,
            dim=max_lines,
            inputs=[
                self.model.joint_type,
                self.model.joint_parent,
                self.model.joint_child,
                self.model.joint_X_p,
                state.body_q,
                self.model.body_world,
                self.world_offsets,
                self.layer.xform,
                self._visible_worlds_mask,
                self.model.shape_collision_radius,
                self.model.shape_body,
                self.scene_scale * self._joint_scale(),
            ],
            outputs=[
                self._joint_points0,
                self._joint_points1,
                self._joint_colors,
            ],
            device=self.device,
        )

        # Log all joint lines in a single call
        self.log_lines(self._qualify("/model/joints"), self._joint_points0, self._joint_points1, self._joint_colors)

    def _log_com(self, state: newton.State):
        num_bodies = self.model.body_count
        if num_bodies == 0:
            return

        if self._com_positions is None or len(self._com_positions) < num_bodies:
            self._com_positions = wp.zeros(num_bodies, dtype=wp.vec3, device=self.device)
            self._com_colors = wp.full(num_bodies, wp.vec3(1.0, 0.8, 0.0), device=self.device)

        com_radius = 0.5 * self.scene_scale * self._com_scale()

        from .kernels import compute_com_positions  # noqa: PLC0415

        wp.launch(
            kernel=compute_com_positions,
            dim=num_bodies,
            inputs=[
                state.body_q,
                self.model.body_com,
                self.model.body_world,
                self.world_offsets,
                self.layer.xform,
                self._visible_worlds_mask,
            ],
            outputs=[self._com_positions],
            device=self.device,
        )

        self.log_points(
            self._qualify("/model/com"),
            self._com_positions,
            com_radius,
            self._com_colors,
            hidden=not self.show_com or self._layer_force_hidden(),
        )

    def _triangle_opacities_changed(self) -> bool:
        """Detect ``Model.tri_opacity`` mutations without downloading the full array on CUDA."""
        current = self.model.tri_opacity
        cached = self._triangle_opacity_cached
        if cached is None or len(cached) != len(current):
            return True
        if not current.device.is_cuda:
            return not np.array_equal(current.numpy(), cached.numpy())
        if self._triangle_opacity_change_flag is None:
            self._triangle_opacity_change_flag = wp.zeros(1, dtype=wp.int32, device=current.device)
        else:
            self._triangle_opacity_change_flag.zero_()
        wp.launch(
            flag_changed_floats,
            dim=len(current),
            inputs=[current, cached, self._triangle_opacity_change_flag],
            device=current.device,
            record_tape=False,
        )
        return bool(self._triangle_opacity_change_flag.numpy()[0])

    def _triangle_colors_changed(self) -> bool:
        """Detect ``Model.tri_color`` mutations without downloading the full array on CUDA."""
        current = self.model.tri_color
        cached = self._triangle_color_cached
        if cached is None or len(cached) != len(current):
            return True
        if not current.device.is_cuda:
            return not np.array_equal(current.numpy(), cached.numpy())
        if self._triangle_color_change_flag is None:
            self._triangle_color_change_flag = wp.zeros(1, dtype=wp.int32, device=current.device)
        else:
            self._triangle_color_change_flag.zero_()
        wp.launch(
            flag_changed_vec3s,
            dim=len(current),
            inputs=[current, cached, self._triangle_color_change_flag],
            device=current.device,
            record_tape=False,
        )
        return bool(self._triangle_color_change_flag.numpy()[0])

    def _get_triangle_appearance_groups(
        self,
    ) -> tuple[
        list[tuple[str, wp.array[wp.int32], tuple[float, float, float], float]],
        list[tuple[str, wp.array[wp.int32], tuple[float, float, float], float]],
    ]:
        """Return cached triangle index groups split by display color and opacity."""
        if self.model is None or not self.model.tri_count:
            stale_groups = self._triangle_appearance_groups or []
            self._triangle_appearance_groups = []
            self._triangle_appearance_signature = None
            self._triangle_color_cached = None
            self._triangle_opacity_cached = None
            return [], stale_groups

        # Fast path: reuse cached groups unless an appearance array was mutated.
        # The change checks run on device, avoiding per-frame downloads and hashes.
        if self._triangle_appearance_groups is not None and self._triangle_appearance_signature is not None:
            if self.model.tri_color is None:
                color_cache_valid = self._triangle_color_cached is None
            else:
                color_cache_valid = self._triangle_color_cached is not None and not self._triangle_colors_changed()
            if self.model.tri_opacity is None:
                opacity_cache_valid = self._triangle_opacity_cached is None
            else:
                opacity_cache_valid = (
                    self._triangle_opacity_cached is not None and not self._triangle_opacities_changed()
                )
            if color_cache_valid and opacity_cache_valid:
                return self._triangle_appearance_groups, []

        tri_count = self.model.tri_count
        default_color = np.array(_DEFAULT_TRIANGLE_COLOR, dtype=np.float32)
        if self.model.tri_color is None:
            colors = np.broadcast_to(default_color, (tri_count, 3)).copy()
        else:
            colors = self.model.tri_color.numpy().astype(np.float32).reshape(-1, 3)
            if len(colors) == 1:
                colors = np.broadcast_to(colors[0], (tri_count, 3)).copy()
            elif len(colors) != tri_count:
                warnings.warn(
                    f"Model.tri_color has {len(colors)} values for {tri_count} triangles; "
                    "rendering all triangles with the default color.",
                    NewtonWarning,
                    stacklevel=2,
                )
                colors = np.broadcast_to(default_color, (tri_count, 3)).copy()
            elif not np.all(np.isfinite(colors)):
                warnings.warn(
                    "Model.tri_color contains non-finite values; replacing them with display-safe values.",
                    NewtonWarning,
                    stacklevel=2,
                )
                colors = np.nan_to_num(colors, nan=0.0, posinf=1.0, neginf=0.0)
            colors = np.clip(colors, 0.0, 1.0)

        if self.model.tri_opacity is None:
            opacities = np.ones(tri_count, dtype=np.float32)
        else:
            opacities = np.clip(self.model.tri_opacity.numpy().astype(np.float32).reshape(-1), 0.0, 1.0)
            if len(opacities) == 1:
                opacities = np.full(tri_count, float(opacities[0]), dtype=np.float32)
            elif len(opacities) != tri_count:
                warnings.warn(
                    f"Model.tri_opacity has {len(opacities)} values for {tri_count} triangles; "
                    "rendering all triangles as opaque.",
                    NewtonWarning,
                    stacklevel=2,
                )
                opacities = np.ones(tri_count, dtype=np.float32)
            elif not np.all(np.isfinite(opacities)):
                warnings.warn(
                    "Model.tri_opacity contains non-finite values; replacing them with display-safe values.",
                    NewtonWarning,
                    stacklevel=2,
                )
                opacities = np.nan_to_num(opacities, nan=1.0, posinf=1.0, neginf=0.0)

        unique_opacities = np.unique(opacities)
        if len(unique_opacities) > MAX_TRIANGLE_OPACITY_GROUPS:
            warnings.warn(
                f"Model.tri_opacity contains {len(unique_opacities)} unique values; quantizing to at most "
                f"{MAX_TRIANGLE_OPACITY_GROUPS} display-opacity groups.",
                NewtonWarning,
                stacklevel=2,
            )
            opacities = (
                np.rint(opacities * (MAX_TRIANGLE_OPACITY_GROUPS - 1)) / (MAX_TRIANGLE_OPACITY_GROUPS - 1)
            ).astype(np.float32)

        appearances = np.column_stack((colors, opacities))
        unique_appearance_count = len(np.unique(appearances, axis=0))
        if unique_appearance_count > MAX_TRIANGLE_APPEARANCE_GROUPS:
            warnings.warn(
                f"Model triangle appearance contains {unique_appearance_count} unique values; quantizing to at most "
                f"{MAX_TRIANGLE_APPEARANCE_GROUPS} display groups.",
                NewtonWarning,
                stacklevel=2,
            )
            active_channels = np.flatnonzero(np.ptp(appearances, axis=0) > 0.0)
            levels = max(2, int(MAX_TRIANGLE_APPEARANCE_GROUPS ** (1.0 / len(active_channels))))
            for channel in active_channels:
                channel_min = float(np.min(appearances[:, channel]))
                channel_range = float(np.max(appearances[:, channel]) - channel_min)
                normalized = (appearances[:, channel] - channel_min) / channel_range
                appearances[:, channel] = channel_min + (
                    np.rint(normalized * (levels - 1)) / (levels - 1) * channel_range
                )
        signature = (
            tri_count,
            hashlib.blake2s(np.ascontiguousarray(appearances, dtype=np.float32).tobytes(), digest_size=8).hexdigest(),
        )
        if signature == self._triangle_appearance_signature and self._triangle_appearance_groups is not None:
            return self._triangle_appearance_groups, []

        stale_groups = self._triangle_appearance_groups or []
        tri_indices_np = self.model.tri_indices.numpy().astype(np.int32).reshape(-1, 3)

        unique_appearances, appearance_ids = np.unique(appearances, axis=0, return_inverse=True)
        if len(unique_appearances) == 1:
            appearance = unique_appearances[0]
            groups = [
                (
                    "/model/triangles",
                    self.model.tri_indices.flatten(),
                    (float(appearance[0]), float(appearance[1]), float(appearance[2])),
                    float(appearance[3]),
                )
            ]
        else:
            groups = []
            for group_idx, appearance in enumerate(unique_appearances):
                tri_ids = np.flatnonzero(appearance_ids == group_idx)
                group_indices_np = tri_indices_np[tri_ids].reshape(-1)
                digest = hashlib.blake2s(group_indices_np.tobytes(), digest_size=4).hexdigest()
                group_indices = wp.array(group_indices_np, dtype=wp.int32, device=self.device)
                color = (float(appearance[0]), float(appearance[1]), float(appearance[2]))
                groups.append(
                    (f"/model/triangles/appearance_{group_idx}_{digest}", group_indices, color, float(appearance[3]))
                )

        self._triangle_appearance_groups = groups
        self._triangle_appearance_signature = signature
        self._triangle_color_cached = wp.clone(self.model.tri_color) if self.model.tri_color is not None else None
        self._triangle_opacity_cached = wp.clone(self.model.tri_opacity) if self.model.tri_opacity is not None else None
        return groups, stale_groups

    def _log_triangles(self, state: newton.State):
        if self.model.tri_count:
            groups, stale_groups = self._get_triangle_appearance_groups()
            visible_paths = {name for name, _, _, _ in groups}
            points = self._apply_layer_transform_to_points(state.particle_q)
            hidden = not self.show_triangles or self._layer_force_hidden()

            for name, indices, color, opacity in groups:
                self.log_mesh(
                    self._qualify(name),
                    points,
                    indices,
                    hidden=hidden,
                    backface_culling=False,
                    color=color,
                    opacity=opacity,
                )

            for name, indices, color, opacity in stale_groups:
                if name not in visible_paths:
                    self.log_mesh(
                        self._qualify(name),
                        points,
                        indices,
                        hidden=True,
                        backface_culling=False,
                        color=color,
                        opacity=opacity,
                    )

    def _deformable_visual_texture(self, texture):
        """Decode an immutable path texture once per model layer; image arrays pass through."""
        if not isinstance(texture, str):
            return texture
        if texture not in self._deformable_visual_textures:
            from .utils import prepare_viewer_texture  # noqa: PLC0415

            self._deformable_visual_textures[texture] = prepare_viewer_texture(texture)
        return self._deformable_visual_textures[texture]

    def _log_deformable_visual_mesh(self, name, points, indices, **kwargs):
        """Send evaluated geometry to the selected backend."""
        self.log_mesh(name, points, indices, **kwargs)

    def _log_deformable_visual_meshes(self, state: newton.State):
        """Skin and draw the visual meshes embedded in deformables.

        Skinning and normal recomputation run on-device through
        :meth:`newton.geometry.DeformableVisuals.update`; backends receive the
        deformed geometry through the visual-mesh hook.
        Skinned meshes draw in
        addition to the raw simulation triangles; toggle ``show_triangles`` and
        ``show_deformable_visual_meshes`` independently from regular visual
        shapes.
        """
        meshes = self.model.deformable_visual_meshes
        if not meshes:
            return
        show = self.show_deformable_visual_meshes and not self._layer_force_hidden()
        visible = show and any(self._should_render_world(mesh.world) for mesh in meshes)
        if not self._supports_deformable_visual_meshes:
            # Rendering backends without skin support reject the option instead of
            # silently showing nothing; non-rendering backends override this hook.
            if visible:
                raise NotImplementedError(
                    f"{type(self).__name__} does not draw deformable visual meshes yet; set "
                    "show_deformable_visual_meshes to False to display the simulation geometry."
                )
            return

        from .kernels import apply_world_offset_and_layer_transform_normals  # noqa: PLC0415

        visuals = self._deformable_visuals
        if visible:
            if visuals is None:
                visuals = newton.geometry.DeformableVisuals(self.model)
                self._deformable_visuals = visuals
            if not self._deformable_visuals_explicit:
                visuals.update(state)
            visuals.wait()

        for rm in meshes:
            name = self._deformable_visual_mesh_names.get(rm.index)
            if name is None:
                # The invariant index keeps replicated worlds' duplicate labels distinct, and the
                # name is fixed at first use so a later label edit does not strand a stale object.
                # Prefix the component with "mesh" so USD-backed viewers do not receive prim
                # names that start with a digit.
                suffix = f"_{_viewer_path_component(rm.label)}" if rm.label else ""
                name = self._qualify(f"/model/deformable_visual_meshes/mesh_{rm.index}{suffix}")
                self._deformable_visual_mesh_names[rm.index] = name
            if not (show and self._should_render_world(rm.world)):
                # Keep valid geometry registered so visibility can toggle back on.
                self._log_deformable_visual_mesh(
                    name,
                    rm.rest_vertices,
                    rm.indices,
                    uvs=rm.uvs,
                    texture=rm.texture,
                    hidden=True,
                    backface_culling=False,
                )
                continue

            n = rm.vertex_count
            scratch = self._deformable_visual_mesh_scratch.get(rm.index)
            if scratch is None or len(scratch[0]) != n:
                scratch = (
                    wp.empty(n, dtype=wp.vec3, device=self.device),
                    wp.zeros(n, dtype=wp.vec3, device=self.device),
                )
                self._deformable_visual_mesh_scratch[rm.index] = scratch
            points, normals = scratch

            # Without world offsets the kernel receives a null array and skips the add.
            wp.launch(
                apply_world_offset_and_layer_transform_normals,
                dim=n,
                inputs=[
                    visuals.get_points(rm),
                    visuals.get_normals(rm),
                    self.world_offsets,
                    rm.world,
                    self.layer.xform,
                ],
                outputs=[points, normals],
                device=self.device,
            )
            self._log_deformable_visual_mesh(
                name,
                points,
                rm.indices,
                normals=normals,
                uvs=rm.uvs,
                texture=rm.texture,
                hidden=False,
                backface_culling=False,
            )

    def _log_particles(self, state: newton.State):
        if self.model.particle_count:
            points = state.particle_q
            radii = self.model.particle_radius

            # Filter out inactive particles so emitters/culled particles are not rendered.
            # Uses Warp stream compaction to stay on device and avoid GPU→CPU→GPU roundtrips.
            if self.model.particle_flags is not None:
                n = self.model.particle_count
                mask = wp.zeros(n, dtype=wp.int32, device=self.device)
                wp.launch(
                    build_active_particle_mask, dim=n, inputs=[self.model.particle_flags, mask], device=self.device
                )
                offsets = wp.empty(n, dtype=wp.int32, device=self.device)
                wp.utils.array_scan(mask, offsets, inclusive=False)

                # Slice to transfer only the last element instead of the full array.
                active_count = int(offsets[-1:].numpy()[0]) + int(mask[-1:].numpy()[0])
                if active_count == 0:
                    # None is a no-op in some backends, so use an empty array to hide stale geometry.
                    empty_points = wp.empty(0, dtype=wp.vec3, device=self.device)
                    self.log_points(name=self._qualify("/model/particles"), points=empty_points, hidden=True)
                    return
                if active_count < n:
                    points_out = wp.empty(active_count, dtype=wp.vec3, device=self.device)
                    wp.launch(compact, dim=n, inputs=[points, mask, offsets, points_out], device=self.device)
                    points = points_out
                    if isinstance(radii, wp.array):
                        radii_out = wp.empty(active_count, dtype=wp.float32, device=self.device)
                        wp.launch(compact, dim=n, inputs=[radii, mask, offsets, radii_out], device=self.device)
                        radii = radii_out

            points = self._apply_layer_transform_to_points(points)

            if self.model_changed:
                colors = wp.full(shape=len(points), value=wp.vec3(0.7, 0.6, 0.4), device=self.device)
            else:
                colors = None

            self.log_points(
                name=self._qualify("/model/particles"),
                points=points,
                radii=radii,
                colors=colors,
                hidden=not self.show_particles or self._layer_force_hidden(),
            )

    @staticmethod
    def _shape_color_map(i: int) -> list[float]:
        color = newton.ModelBuilder._SHAPE_COLOR_PALETTE[i % len(newton.ModelBuilder._SHAPE_COLOR_PALETTE)]
        return [c / 255.0 for c in color]

    @staticmethod
    def _collision_color_map(i: int) -> list[float]:
        # Distinct palette for collision shapes (semi-transparent wireframe look)
        # Uses cooler, more desaturated tones to contrast with bright visual colors
        colors = [
            [180, 120, 200],  # lavender
            [120, 180, 160],  # sage
            [200, 160, 120],  # tan
            [140, 160, 200],  # steel blue
            [200, 140, 160],  # dusty rose
            [160, 200, 140],  # moss
            [180, 180, 140],  # khaki
            [140, 180, 180],  # slate
            [200, 180, 200],  # mauve
        ]

        num_colors = len(colors)
        return [c / 255.0 for c in colors[i % num_colors]]


def is_jupyter_notebook():
    """
    Detect if we're running inside a Jupyter Notebook.

    Returns:
        True if running in a Jupyter Notebook, False otherwise.
    """
    try:
        # Check if get_ipython is defined (available in IPython environments)
        shell = get_ipython().__class__.__name__
        if shell == "ZMQInteractiveShell":
            # This indicates a Jupyter Notebook or JupyterLab environment
            return True
        elif shell == "TerminalInteractiveShell":
            # This indicates a standard IPython terminal
            return False
        else:
            # Other IPython-like environments
            return False
    except NameError:
        # get_ipython is not defined, so it's likely a standard Python script
        return False


def is_sphinx_build() -> bool:
    """
    Detect if we're running inside a Sphinx documentation build (via nbsphinx).

    Returns:
        True if running in Sphinx/nbsphinx, False if in regular Jupyter session.
    """

    # Check for Newton's custom env var (set in docs/conf.py, inherited by nbsphinx subprocesses)
    if os.environ.get("NEWTON_SPHINX_BUILD"):
        return True

    # nbsphinx sets SPHINXBUILD or we can check for sphinx in the call stack
    if os.environ.get("SPHINXBUILD"):
        return True

    # Check if sphinx is in the module list (imported during doc build)
    if "sphinx" in sys.modules or "nbsphinx" in sys.modules:
        return True

    # Check call stack for sphinx-related frames
    try:
        import traceback  # noqa: PLC0415

        for frame_info in traceback.extract_stack():
            if "sphinx" in frame_info.filename.lower() or "nbsphinx" in frame_info.filename.lower():
                return True
    except Exception:
        pass

    return False
