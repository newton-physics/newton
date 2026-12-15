# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Custom attribute and custom frequency declarations for :class:`~newton.ModelBuilder`.

The classes are exposed as :class:`ModelBuilder.CustomAttribute <newton.ModelBuilder.CustomAttribute>` and
:class:`ModelBuilder.CustomFrequency <newton.ModelBuilder.CustomFrequency>`.
"""

from __future__ import annotations

import ctypes
import operator
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import warp as wp

from ..core.host_transform import join_warp_values
from ..core.types import Devicelike
from .model import Model

if TYPE_CHECKING:
    from pxr import Usd

    from .builder import ModelBuilder


@dataclass
class CustomAttribute:
    """
    Represents a custom attribute definition for the ModelBuilder.
    This is used to define custom attributes that are not part of the standard ModelBuilder API.
    Custom attributes can be defined for the :class:`~newton.Model`, :class:`~newton.State`, :class:`~newton.Control`, or :class:`~newton.Contacts` objects, depending on the :class:`Model.AttributeAssignment` category.
    Custom attributes must be declared before use via the :meth:`newton.ModelBuilder.add_custom_attribute` method.

    See :ref:`custom_attributes` for more information.
    """

    name: str
    """Variable name to expose on the Model. Must be a valid Python identifier."""

    dtype: type
    """Warp dtype (e.g., wp.float32, wp.int32, wp.bool, wp.vec3) that is compatible with Warp arrays,
    or ``str`` for string attributes that remain as Python lists."""

    frequency: Model.AttributeFrequency | str
    """Frequency category that determines how the attribute is indexed in the Model.

    Can be either:
        - A :class:`Model.AttributeFrequency` enum value for built-in frequencies (BODY, SHAPE, JOINT, etc.)
          Uses dict-based storage where keys are entity indices, allowing sparse assignment.
        - A string for custom frequencies using the full frequency key (e.g., ``"mujoco:pair"``).
          Uses list-based storage for sequential data appended via :meth:`~newton.ModelBuilder.add_custom_values`. All attributes
          sharing the same custom frequency must have the same count, validated by
          :meth:`finalize <ModelBuilder.finalize>`."""

    assignment: Model.AttributeAssignment = Model.AttributeAssignment.MODEL
    """Assignment category (see :class:`Model.AttributeAssignment`), defaults to :attr:`Model.AttributeAssignment.MODEL`"""

    namespace: str | None = None
    """Namespace for the attribute. If None, the attribute is added directly to the assigned object without a namespace."""

    references: Model.AttributeFrequency | str | None = None
    """For attributes containing entity indices, specifies how values are transformed during add_builder/add_world/replicate merging.

    Use :class:`Model.AttributeFrequency` for a built-in reference domain, such as
    ``Model.AttributeFrequency.CURVE``, or a string for a custom frequency.
    Unlike :attr:`frequency`, which indexes the attribute's rows, this field
    identifies what its stored integer values refer to.

    Built-in string names are also supported (values are offset by entity count):
        - ``"body"``, ``"shape"``, ``"joint"``, ``"joint_dof"``, ``"joint_coord"``, ``"articulation"``,
          ``"particle"``, ``"edge"``, ``"triangle"``, ``"tetrahedron"``, ``"spring"``,
          ``"tendon"``, ``"tendon_guide"``, ``"tendon_segment"``

    For experimental deformable object types, use ``Model.AttributeFrequency.CURVE``,
    ``SURFACE``, ``VOLUME``, or ``POINT_SET``. The strings ``"curve"``, ``"surface"``,
    ``"volume"``, and ``"point_set"`` refer to custom frequencies, regardless of
    registration order.
    Registration preserves the supplied value of this field.

    Special handling:
        - ``"world"``: Missing custom-frequency row values are initialized from
          :attr:`ModelBuilder.current_world`. During builder merging, values are
          replaced with the destination builder's active world context (not offset).

    Custom frequencies (values are offset by that frequency's count):
        - Any custom frequency string, e.g., ``"mujoco:pair"``
    """

    default: Any = None
    """Default value for the attribute. If None, the default value is determined based on the dtype."""

    notify_flags: int | None = field(default=None, kw_only=True)
    """:class:`~newton.ModelFlags` announcing an edit of a model-assigned attribute in a finalized
    :class:`~newton.Model`, to pass to :meth:`~newton.solvers.SolverBase.notify_model_changed`, or
    ``None`` when no flag covers it, for example because solvers read the attribute only at
    construction. :attr:`ModelFlags.NONE <newton.ModelFlags.NONE>` declares that solvers read the
    attribute at every step. Only attributes assigned to :attr:`Model.AttributeAssignment.MODEL`
    declare it. Solvers set it for the custom attributes they register.
    :meth:`Model.get_attribute_notify_flags() <newton.Model.get_attribute_notify_flags>` returns it.

    A redeclaration of the attribute without flags, for example from an imported asset, is
    compatible with the declared flags and keeps them; two different non-``None`` flags conflict."""

    values: dict[int, Any] | list[Any] | None = None
    """Storage for specific values (overrides).

    For enum frequencies (BODY, SHAPE, etc.): dict[int, Any] mapping entity indices to values.
    For ``WORLD``, keys are world indices, and key ``-1`` is global world ``-1``, whose value is
    also the default of local worlds without one unless the attribute stores
    references through :attr:`references` or :attr:`reference_value_transformer`.
    For string frequencies ("mujoco:pair", etc.): list[Any] for sequential custom data.

    If None, the attribute is not initialized with any values. Values can be assigned in subsequent
    ``ModelBuilder.add_*(..., custom_attributes={...})`` method calls for specific entities after
    the CustomAttribute has been added through the :meth:`ModelBuilder.add_custom_attribute` method."""

    usd_attribute_name: str | None = None
    """Name of the USD attribute to read values from during USD parsing.

    - If ``None`` (default), the name is derived automatically as ``"newton:<key>"``
      where ``<key>`` is ``"<namespace>:<name>"`` or just ``"<name>"`` if no namespace is set.
    - If set to ``"*"``, the :attr:`usd_value_transformer` is called for every prim matching
      the attribute's frequency, regardless of which USD attributes exist on the prim. The transformer
      receives ``None`` as the value argument. This is useful for computing attribute values from
      arbitrary prim data rather than reading a specific USD attribute.
      A :attr:`usd_value_transformer` **must** be provided when using ``"*"``; otherwise,
      :meth:`~newton.ModelBuilder.add_custom_attribute` raises a :class:`ValueError`.
    """

    mjcf_attribute_name: str | None = None
    """Name of the attribute in the MJCF definition. If None, the attribute name is used."""

    urdf_attribute_name: str | None = None
    """Name of the attribute in the URDF definition. If None, the attribute name is used."""

    usd_value_transformer: Callable[[Any, dict[str, Any]], Any] | None = None
    """Transformer function that converts a USD attribute value to a valid Warp dtype. If undefined, the generic converter from :func:`newton.usd.value_to_warp` is used. Receives a context dict with the following keys:
    - ``"prim"``: The USD prim to query.
    - ``"attr"``: The :class:`~newton.ModelBuilder.CustomAttribute` object to get the value for."""

    mjcf_value_transformer: Callable[[str, dict[str, Any] | None], Any] | None = None
    """Transformer function that converts a MJCF attribute value string to a valid Warp dtype. If undefined, the generic converter from :func:`newton.utils.string_to_warp` is used. Receives an optional context dict with parsing-time information (e.g., use_degrees, joint_type)."""

    urdf_value_transformer: Callable[[str, dict[str, Any] | None], Any] | None = None
    """Transformer function that converts a URDF attribute value string to a valid Warp dtype. If undefined, the generic converter from :func:`newton.utils.string_to_warp` is used. Receives an optional context dict with parsing-time information."""

    reference_value_transformer: Callable[[list[Any], dict[str, Any]], list[Any]] | None = None
    """Batch transformer for entity references copied by :meth:`ModelBuilder.add_builder`.

    Use this instead of :attr:`references` when the referenced entity type depends on
    other values in the same row. For each copied builder, the callback is invoked once
    for this attribute if its value container is nonempty. It receives a list of the
    source builder's authored values and a context dictionary with these keys:

    - ``"builder"`` (:class:`ModelBuilder`): Source builder. Companion attribute values
      can be read using ``row_indices``.
    - ``"destination_builder"`` (:class:`ModelBuilder`): Builder receiving the copy.
      It is partway through merging; callbacks must not depend on which other custom
      attributes have already been copied.
    - ``"entity_offsets"`` (``dict[str, int]``): Index offsets for this copy's built-in
      entities. Keys are ``"body"``, ``"shape"``, ``"joint"``, ``"joint_dof"``,
      ``"joint_coord"``, ``"joint_constraint"``, ``"articulation"``, ``"particle"``,
      ``"edge"``, ``"triangle"``, ``"tetrahedron"``, ``"spring"``,
      ``"rod_material"``, ``"tendon"``, ``"tendon_guide"``, ``"tendon_segment"``, and
      ``"attachment_particle_body"``.
    - ``"custom_frequency_offsets"`` (``dict[str, int]``): Destination row counts
      before this copy's custom attributes are merged, keyed by full frequency name
      (for example, ``"mujoco:tendon"``). Missing keys have offset zero.
    - ``"row_indices"`` (``Sequence[int]``): Source index corresponding to each input
      value. Custom-frequency lists use consecutive indices; sparse enum-frequency
      attributes use their authored dictionary keys, which need not be sorted.
    - ``"world"`` (``int``): Destination world for this copy, or ``-1`` for global
      entities. Use this value for world references instead of adding an offset.
    - ``"label_prefix"`` (``str | None``): Optional label prefix for this copy.

    The callback must return a list in the same order and of the same length, preserving
    ``None`` entries for unset rows. Treat the supplied builders, mappings, and source
    values as read-only; create replacement values instead of mutating source objects.
    Replication invokes the callback separately for each copy with its own offsets.

    Mutually exclusive with :attr:`references`; the callback owns reference remapping.
    """

    preserve_referenced_bodies: bool = field(default=False, kw_only=True)
    """Keep the bodies this attribute references out of the world in fixed-joint collapse.

    Applies only to attributes that declare ``references="body"``. When ``True``,
    :meth:`ModelBuilder.collapse_fixed_joints` does not merge a body referenced by
    any row of this attribute into the world, so the reference keeps a body frame
    instead of becoming ``-1``. Use it for rows that store data in a body's local
    frame, such as constraint anchors.
    """

    merge_handler: Callable[[ModelBuilder, dict[str, Any]], None] | None = field(default=None, kw_only=True)
    """Callback that fixes up merged rows after :meth:`ModelBuilder.add_builder`,
    :meth:`ModelBuilder.add_world`, or :meth:`ModelBuilder.replicate`.

    Use this for merge behavior that :attr:`references` and
    :attr:`reference_value_transformer` cannot express, such as placing
    world-frame data with each copy's transform or renumbering IDs against
    the destination's existing rows. The destination builder invokes
    ``merge_handler(destination, context)`` once per merge call, after every
    entity and custom attribute of all copies was merged. Each distinct
    handler runs once per call, even when several attributes of the source
    builder declare it. All arrays in ``context`` have one entry per copy, in
    copy order:

    - ``"builder"`` (:class:`ModelBuilder`): The source builder. Treat it as
      read-only.
    - ``"copy_count"`` (``int``): Number of copies merged by this call.
    - ``"worlds"`` (``np.ndarray[int64]``): Destination world of each copy,
      ``-1`` for global copies.
    - ``"label_prefixes"`` (``Sequence[str | None]``): Label prefix of each copy.
    - ``"entity_counts"`` (``dict[str, int]``): Number of entities each copy
      adds, per built-in entity kind.
    - ``"entity_starts"`` (``dict[str, np.ndarray[int64]]``): Destination index
      of the first row of each copy, per built-in entity kind. The keys match
      ``"entity_offsets"`` of :attr:`reference_value_transformer`.
    - ``"custom_frequency_counts"`` (``dict[str, int]``): Number of rows each
      copy adds, per custom frequency of the source builder.
    - ``"custom_frequency_starts"`` (``dict[str, np.ndarray[int64]]``):
      Destination index of the first row of each copy, per custom frequency
      of the source builder.
    - ``"moved_copies"`` (``np.ndarray[int64]``): Indices of the copies placed
      with a non-identity transform.
    - ``"moved_xforms"`` (``np.ndarray[float32]``, shape ``[len(moved_copies), 7]``):
      The placement transform of each moved copy as ``(px, py, pz, qx, qy, qz, qw)``.
    """

    collapse_fixed_joints_handler: Callable[[ModelBuilder, dict[str, Any]], None] | None = field(
        default=None, kw_only=True
    )
    """Callback that fixes up rows when :meth:`ModelBuilder.collapse_fixed_joints` merges bodies.

    Use this when rows store data that depends on body frames or on the
    existence of joints, for example a point expressed in a body's local frame.
    The builder invokes ``collapse_fixed_joints_handler(builder, context)``
    once per call, for every distinct handler its attributes declare. The
    callback runs after bodies, joints, and built-in-frequency custom
    attributes were rebuilt, but before values of attributes that declare
    ``references="body"`` or ``references="joint"`` are rewritten, so those
    values still hold the original indices. ``context`` contains:

    - ``"body_remap"`` (``dict[int, int]``): New index of every retained
      original body. ``-1`` maps to ``-1``.
    - ``"joint_remap"`` (``dict[int, int]``): New index of every retained
      original joint. Removed joints are absent.
    - ``"articulation_remap"`` (``dict[int, int]``): New index of every
      retained original articulation.
    - ``"body_merged_parent"`` (``dict[int, int]``): For every removed original
      body, the original index of the retained body it was merged into, or
      ``-1`` for the world. Look up its new index in ``body_remap``.
    - ``"body_merged_transform"`` (``dict[int, wp.transform]``): For every
      removed original body, the transform from its frame to the frame of the
      body it was merged into.
    - ``"verbose"`` (``bool``): The ``verbose`` argument of the call.

    After the callback returns, references to bodies follow merges to the
    surviving body and references to removed joints become ``-1``.
    """

    loop_joint_resolver: Callable[[ModelBuilder], Iterable[int]] | None = field(default=None, kw_only=True)
    """Callback that returns the joints this attribute's rows mark as loop closures.

    Such joints close a kinematic loop and never place a body, even when they
    are a body's first joint to the world. :class:`ModelBuilder` keeps them out
    of the kinematic tree that forms the weld groups of its parent-child
    collision filter, and :meth:`ModelBuilder.collapse_fixed_joints` does not
    warn that collapsing opens their loops; the rows that declare them handle
    removed joints in their :attr:`collapse_fixed_joints_handler`. The builder
    calls ``loop_joint_resolver(builder)`` and expects joint indices in
    ``[0, builder.joint_count)``.
    """

    def __post_init__(self):
        """Initialize default values and validate dtype compatibility."""
        if self.references is not None and self.reference_value_transformer is not None:
            raise ValueError("references and reference_value_transformer cannot both be specified.")
        for name in ("merge_handler", "collapse_fixed_joints_handler", "loop_joint_resolver"):
            callback = getattr(self, name)
            if callback is not None and not callable(callback):
                raise TypeError(f"{name} must be callable or None, got {type(callback).__name__}")
        if (
            self.preserve_referenced_bodies
            and Model._normalize_attribute_reference(self.references) != Model.AttributeFrequency.BODY
        ):
            raise ValueError("preserve_referenced_bodies requires references='body'.")
        # Allow str dtype for string attributes (stored as Python lists, not warp arrays)
        if self.dtype is not str:
            # ensure dtype is a valid Warp dtype
            try:
                _size = wp.types.type_size_in_bytes(self.dtype)
            except TypeError as e:
                raise ValueError(f"Invalid dtype: {self.dtype}. Must be a valid Warp dtype or str.") from e

        # Set dtype-specific default value if none was provided
        if self.default is None:
            self.default = self._default_for_dtype(self.dtype)

        # Initialize values with correct container type based on frequency
        if self.__dict__.get("values") is None:
            if self.is_custom_frequency:
                self.values = []
            else:
                # Hold the new dict privately until it is read, so replication can
                # defer rows into it while no caller can hold a reference to it.
                del self.__dict__["values"]
                self.__dict__["_deferred_values"] = _DeferredCustomAttributeValues({})
        if self.usd_attribute_name is None:
            self.usd_attribute_name = f"newton:{self.key}"
        if self.mjcf_attribute_name is None:
            self.mjcf_attribute_name = self.name
        if self.urdf_attribute_name is None:
            self.urdf_attribute_name = self.name

    @staticmethod
    def _default_for_dtype(dtype: object) -> Any:
        """Get default value for dtype when not specified."""
        # string type gets empty string
        if dtype is str:
            return ""
        # quaternions get identity quaternion
        if wp.types.type_is_quaternion(dtype):
            return wp.quat_identity(dtype._wp_scalar_type_)
        if dtype is wp.bool or dtype is bool:
            return False
        # vectors, matrices, scalars
        return dtype(0)

    @property
    def key(self) -> str:
        """Return the full name of the attribute, formatted as "namespace:name" or "name" if no namespace is specified."""
        return f"{self.namespace}:{self.name}" if self.namespace else self.name

    @property
    def is_custom_frequency(self) -> bool:
        """Check if this attribute uses a custom (string) frequency.

        Returns:
            True if the frequency is a string (custom frequency), False if it's a
            Model.AttributeFrequency enum (built-in frequency like BODY, SHAPE, etc.).
        """
        return isinstance(self.frequency, str)

    def _create_empty_values_container(self) -> list | dict:
        """Create appropriate empty container based on frequency type."""
        return [] if self.is_custom_frequency else {}

    def __setattr__(self, name: str, value: Any) -> None:
        if name == "values":
            # Assigned values replace this declaration's deferred rows. Shallow copies
            # that share the deferred rows keep them.
            self.__dict__.pop("_deferred_values", None)
        object.__setattr__(self, name, value)

    def __delattr__(self, name: str) -> None:
        if name == "values" and "_deferred_values" in self.__dict__:
            del self.__dict__["_deferred_values"]
            return
        object.__delattr__(self, name)

    def _value_state(self) -> tuple[dict[int, Any] | list[Any] | None, Sequence[_TiledCustomValues]]:
        """Return stored values and deferred tiled rows without materializing them.

        Rows in the deferred blocks are applied after the stored values, in block order.
        """
        instance_dict = self.__dict__
        deferred = instance_dict.get("_deferred_values")
        if deferred is None:
            return instance_dict.get("values"), ()
        return deferred.values, deferred.blocks

    def _ensure_values_container(self) -> None:
        """Create an empty values container if none exists, keeping deferred rows deferred."""
        instance_dict = self.__dict__
        if instance_dict.get("values") is None and "_deferred_values" not in instance_dict:
            self.values = self._create_empty_values_container()

    def _defer_tiled_values(self, starts: np.ndarray, keys: np.ndarray, values: list[Any]) -> bool:
        """Record ``values[j]`` at rows ``starts[i] + keys[j]`` without per-row dictionary entries.

        Replication repeats the same source rows in every copy. Deferring them avoids building
        one dictionary entry per copied row, which :meth:`build_array` would immediately
        unpack again. Reading :attr:`values` writes the rows into the dict in recording order.

        Rows are deferred only while the values dict has not been read. Once a caller can hold
        a reference to the dict, the caller must write the rows into it directly.

        Args:
            starts: Destination row offset of each copy.
            keys: Source row indices. Rows of different copies must not overlap.
            values: Source values, one per key.

        Returns:
            Whether the rows were deferred.
        """
        deferred = self.__dict__.get("_deferred_values")
        if deferred is None or deferred.exposed:
            return False
        deferred.blocks.append((starts, keys, values))
        return True

    def _values_with_defaults(self, count: int) -> dict[int, Any] | list[Any]:
        """Return explicit values for existing rows without changing this declaration."""
        if self.is_custom_frequency:
            values = list(self.values or [])
            values.extend([None] * max(0, count - len(values)))
            return [self.default if value is None else value for value in values]
        return {**dict.fromkeys(range(count), self.default), **(self.values or {})}

    def _build_default_array(
        self, count: int, device: Devicelike | None = None, requires_grad: bool = False
    ) -> wp.array[Any] | list:
        """Build an attribute array when every entry is the default value."""
        if self.dtype is str:
            return [self.default] * count

        if isinstance(self.default, (list, tuple, np.ndarray)):
            arr = [self.default] * count
            return wp.array(arr, dtype=self.dtype, requires_grad=requires_grad, device=device)

        # Empty numeric custom attributes are common for registered solver
        # defaults. Let Warp fill the array directly instead of first
        # allocating a large Python list of repeated default values.
        return wp.full(
            count,
            self.default,
            dtype=self.dtype,
            requires_grad=requires_grad,
            device=device,
        )

    def build_array(
        self, count: int, device: Devicelike | None = None, requires_grad: bool = False
    ) -> wp.array[Any] | list:
        """Build wp.array (or list for string dtype) from count, dtype, default and overrides.

        For string dtype, returns a Python list[str] instead of a Warp array.
        """
        stored_values, deferred_blocks = self._value_state()
        if not stored_values and not deferred_blocks:
            return self._build_default_array(count, device=device, requires_grad=requires_grad)

        is_string = self.dtype is str
        # Strings take the NumPy path only to expand deferred replicated rows; otherwise the
        # list path below is faster than packing them into an object array.
        if not is_string or (deferred_blocks and count > 0):
            warp_dtype = {int: wp.int32, float: wp.float32, bool: wp.bool}.get(self.dtype, self.dtype)
            if is_string or not wp.types.type_is_struct(warp_dtype):
                try:
                    elem_shape = () if is_string else tuple(getattr(warp_dtype, "_shape_", ()) or ())
                    elem_size = int(np.prod(elem_shape))
                    scalar_type = getattr(warp_dtype, "_wp_scalar_type_", None) or warp_dtype
                    # wp.dtype_to_numpy(wp.bfloat16) returns np.uint16 (raw bits), so
                    # NumPy would cast floats to integers instead of bfloat16 values.
                    if is_string:
                        scalar_np_dtype = object
                    elif scalar_type is wp.bfloat16:
                        scalar_np_dtype = None
                    else:
                        scalar_np_dtype = wp.dtype_to_numpy(scalar_type)
                except TypeError:
                    scalar_np_dtype = None
                    elem_shape = ()
                    elem_size = 1
                if scalar_np_dtype is not None:
                    if count <= 0:
                        return wp.zeros(0, dtype=self.dtype, requires_grad=requires_grad, device=device)

                    def _pack_items(items: Sequence[Any]) -> np.ndarray:
                        if scalar_np_dtype is object:
                            # Keep each item as one element, even if it is a sequence.
                            return np.fromiter(items, dtype=object, count=len(items))
                        if not elem_shape:
                            packed = np.asarray(items, dtype=scalar_np_dtype)
                        else:
                            packed = join_warp_values(items, warp_dtype)
                            if packed is None:
                                packed = np.asarray(_warp_values_as_numpy(items, elem_shape), dtype=scalar_np_dtype)
                                if packed.shape == (len(items), elem_size):
                                    # Matrix rows may be given as flat sequences.
                                    packed = packed.reshape((len(items), *elem_shape))
                        if packed.shape != (len(items), *elem_shape):
                            raise ValueError("Custom attribute rows have mismatched shape")
                        return packed

                    try:
                        if elem_shape:
                            default_np = _pack_items([self.default])[0]
                        else:
                            default_np = np.asarray(self.default, dtype=scalar_np_dtype)
                            if default_np.ndim != 0:
                                # Scalar dtypes also support array-valued rows through the general path.
                                raise ValueError("Scalar attribute default has trailing dimensions")

                        if self.is_custom_frequency:
                            src = stored_values if len(stored_values) <= count else stored_values[:count]
                            n = len(src)
                            out = np.empty((count, *elem_shape), dtype=scalar_np_dtype)
                            if n < count:
                                out[n:] = default_np
                            if n > 0:
                                if not any(v is None for v in src):
                                    out[:n] = _pack_items(src)
                                else:
                                    out[:n] = default_np
                                    present_idx = [i for i, v in enumerate(src) if v is not None]
                                    if present_idx:
                                        out[np.asarray(present_idx, dtype=np.intp)] = _pack_items(
                                            [src[i] for i in present_idx]
                                        )
                        else:
                            fill_default = default_np
                            has_world_global = self.frequency == Model.AttributeFrequency.WORLD and -1 in stored_values
                            global_np = None
                            upper = count
                            if has_world_global:
                                if elem_shape:
                                    global_np = _pack_items([stored_values[-1]])[0]
                                else:
                                    global_np = np.asarray(stored_values[-1], dtype=scalar_np_dtype)
                                    if global_np.ndim != 0:
                                        raise ValueError("Scalar attribute global value has trailing dimensions")
                                if self.references is None and self.reference_value_transformer is None:
                                    fill_default = global_np
                                    upper = count - 1
                            out = np.empty((count, *elem_shape), dtype=scalar_np_dtype)
                            out[:] = fill_default
                            if stored_values:
                                keys = np.fromiter(
                                    map(operator.index, stored_values), dtype=np.int64, count=len(stored_values)
                                )
                                valid_mask = (keys >= 0) & (keys < upper)
                                if np.any(valid_mask):
                                    vals_list = list(stored_values.values())
                                    if bool(np.all(valid_mask)):
                                        out[keys] = _pack_items(vals_list)
                                    else:
                                        valid_pos = np.flatnonzero(valid_mask)
                                        out[keys[valid_pos]] = _pack_items([vals_list[p] for p in valid_pos.tolist()])
                            for block_starts, block_keys, block_values in deferred_blocks:
                                # Later rows overwrite earlier ones, as in sequential dict updates.
                                rows = block_starts[:, None] + block_keys[None, :]
                                if rows.size == 0:
                                    continue
                                packed = _pack_items(block_values)
                                if int(rows.min()) >= 0 and int(rows.max()) < upper:
                                    out[rows] = packed[None]
                                else:
                                    copy_pos, key_pos = np.nonzero((rows >= 0) & (rows < upper))
                                    out[rows[copy_pos, key_pos]] = packed[key_pos]
                            if has_world_global:
                                out[-1] = global_np

                        if is_string:
                            return out.tolist()
                        return wp.array(out, dtype=self.dtype, requires_grad=requires_grad, device=device)
                    except (TypeError, ValueError, OverflowError):
                        pass

        if self.is_custom_frequency:
            # Custom frequency: vals is a list, replace None with defaults and pad/truncate as needed
            arr = [val if val is not None else self.default for val in self.values]
            arr = arr + [self.default] * max(0, count - len(arr))
            arr = arr[:count]  # Truncate if needed
        else:
            # Enum frequency: vals is a dict, use get() to fill gaps with defaults
            arr = [self.values.get(i, self.default) for i in range(count)]
            if self.frequency == Model.AttributeFrequency.WORLD and count > 0 and -1 in self.values:
                # Key -1 is global world -1, stored after the local worlds. Like builder
                # gravity, it is also the default of local worlds without their own value.
                global_value = self.values[-1]
                if self.references is None and self.reference_value_transformer is None:
                    arr = [self.values.get(i, global_value) for i in range(count - 1)]
                    arr.append(global_value)
                else:
                    arr[-1] = global_value

        # String dtype: return as Python list instead of warp array
        if self.dtype is str:
            return arr

        if _is_warp_value_type(self.dtype):
            arr = _warp_values_as_numpy(arr, self.dtype._shape_)
        return wp.array(arr, dtype=self.dtype, requires_grad=requires_grad, device=device)


@dataclass
class CustomFrequency:
    """
    Represents a custom frequency definition for the ModelBuilder.

    Custom frequencies allow defining entity types beyond the built-in ones (BODY, SHAPE, JOINT, etc.).
    They must be registered via :meth:`ModelBuilder.add_custom_frequency` before assigning them
    to an attribute's :attr:`CustomAttribute.frequency` field.

    The optional ``usd_prim_filter`` callback enables automatic USD parsing for this frequency.
    When provided, :meth:`ModelBuilder.add_usd` will call this function for each prim in the USD
    stage to determine whether custom attribute values with this frequency should be extracted from it.

    See :ref:`custom_attributes` for more information on custom frequencies.

    Example:

        .. code-block:: python

            # Define a custom frequency for MuJoCo actuators with USD parsing support
            def is_actuator_prim(prim: Usd.Prim, context: dict[str, Any]) -> bool:
                return prim.GetTypeName() == "MjcActuator"


            builder.add_custom_frequency(
                ModelBuilder.CustomFrequency(
                    name="actuator",
                    namespace="mujoco",
                    usd_prim_filter=is_actuator_prim,
                )
            )
    """

    name: str
    """The name of the custom frequency (e.g., ``"actuator"``, ``"pair"``)."""

    namespace: str | None = None
    """Namespace for the custom frequency. If provided, the frequency key becomes ``"namespace:name"``.
    If None, the custom frequency is registered without a namespace."""

    usd_prim_filter: Callable[[Usd.Prim, dict[str, Any]], bool] | None = None
    """Select which USD prims are used for this frequency.

    Called by :meth:`newton.ModelBuilder.add_usd` for each visited prim with:

    - ``prim``: current ``Usd.Prim``
    - ``context``: callback context dictionary with ``prim``, ``result``,
      and ``builder``

    Return ``True`` to parse this prim for the frequency, or ``False`` to skip it.
    If this is ``None``, the frequency is not parsed automatically from USD.

    Example:

        .. code-block:: python

            def is_actuator_prim(prim: Usd.Prim, context: dict[str, Any]) -> bool:
                return prim.GetTypeName() == "MjcActuator"
    """

    usd_entry_expander: Callable[[Usd.Prim, dict[str, Any]], Iterable[dict[str, Any]]] | None = None
    """Build row entries for a matching USD prim.

    Called by :meth:`newton.ModelBuilder.add_usd` after :attr:`usd_prim_filter`
    returns ``True``. Return an iterable of dictionaries; each dictionary is one
    row passed to :meth:`newton.ModelBuilder.add_custom_values`.

    Use this when one prim should produce multiple rows. Missing keys in a row are
    filled with ``None`` so defaults still apply. Returning an empty iterable adds
    no rows.

    See also:
        When this callback is set, :meth:`newton.ModelBuilder.add_usd` does not run
        default per-attribute extraction for this frequency on matched prims
        (``usd_attribute_name`` / ``usd_value_transformer``).

    Example:

        .. code-block:: python

            def expand_tendon_rows(prim: Usd.Prim, context: dict[str, Any]) -> Iterable[dict[str, Any]]:
                for joint_path in prim.GetCustomDataByKey("joint_paths") or []:
                    yield {"joint": joint_path, "stiffness": prim.GetCustomDataByKey("stiffness")}
    """

    articulation_owner_attribute: str | None = None
    """Full key of the attribute that assigns each row to an articulation.

    The key must be named ``<frequency>_articulation``.
    The attribute must use this custom frequency, be assigned to the model,
    and declare ``references="articulation"``. When provided,
    :class:`~newton.selection.ArticulationView` automatically exposes every
    array that uses this frequency.
    """

    articulation_owner_resolver: Callable[[ModelBuilder], Sequence[int]] | None = None
    """Optional callback that computes the articulation owner for every row.

    The callback runs before this builder is merged or finalized and its
    results populate :attr:`articulation_owner_attribute`. This keeps
    solver-specific ownership logic local to the custom-frequency
    registration while preserving ordinary reference remapping. Rows whose
    ownership was already remapped by a merge are preserved when later rows
    are appended and resolved.
    """

    label_attribute: str | None = None
    """Optional full key of a string attribute containing row labels.

    The key must be named ``<frequency>_label``.
    The attribute must use this custom frequency and be assigned to the model.
    :class:`~newton.selection.ArticulationView` uses it to expose labels for
    the template articulation. Builder merging applies ``label_prefix`` to
    these values like other entity labels.
    """

    world_attribute: str | None = field(default=None, kw_only=True)
    """Optional full key of the attribute that assigns each row to a world.

    The key must be named ``<frequency>_world``.
    The attribute must use this custom frequency, be assigned to the model,
    use a signed integer dtype, and declare ``references="world"``.

    When provided, the rows of this frequency are treated like built-in
    per-world entities such as bodies:

    - :meth:`ModelBuilder.finalize` validates that the world indices are
      in ``[-1, world_count - 1]``, are grouped by world in ascending
      order, and that global rows (world ``-1``) only appear at the
      beginning or end.
    - The finalized model exposes ``<name>_count`` (an ``int``) and
      ``<name>_world_start`` (a ``wp.array[wp.int32]`` with
      ``world_count + 2`` entries, laid out like
      :attr:`Model.body_world_start <newton.Model.body_world_start>`) in
      the frequency's namespace, or directly on the model if the
      frequency has no namespace. Both are published even when the
      frequency has no rows.

    For example, a frequency named ``"constraint"`` in namespace
    ``"my_solver"`` with ``world_attribute="my_solver:constraint_world"``
    produces ``model.my_solver.constraint_count`` and
    ``model.my_solver.constraint_world_start``.
    """

    publish_empty: bool = field(default=False, kw_only=True)
    """Whether the finalized model exposes this frequency's attributes when it has no rows.

    By default, :meth:`ModelBuilder.finalize` omits the arrays of a custom
    frequency without rows. When ``True``, every model-assigned attribute of
    this frequency is published as a zero-length array with its per-row shape,
    so consumers can read it without checking the row count first.
    """

    def __post_init__(self):
        """Validate frequency naming and callback relationships."""
        if not self.name or ":" in self.name:
            raise ValueError(f"name must be non-empty and colon-free, got '{self.name}'")
        if self.namespace is not None and (not self.namespace or ":" in self.namespace):
            raise ValueError(f"namespace must be non-empty and colon-free, got '{self.namespace}'")
        if self.usd_entry_expander is not None and self.usd_prim_filter is None:
            raise ValueError("usd_entry_expander requires usd_prim_filter")
        if self.articulation_owner_resolver is not None and self.articulation_owner_attribute is None:
            raise ValueError("articulation_owner_resolver requires articulation_owner_attribute")
        for field_name, attribute_key, expected_key in (
            (
                "articulation_owner_attribute",
                self.articulation_owner_attribute,
                f"{self.key}_articulation",
            ),
            ("label_attribute", self.label_attribute, f"{self.key}_label"),
            ("world_attribute", self.world_attribute, f"{self.key}_world"),
        ):
            if attribute_key is not None and attribute_key != expected_key:
                raise ValueError(
                    f"{field_name} for custom frequency '{self.key}' must be '{expected_key}', got '{attribute_key}'"
                )

    @property
    def key(self) -> str:
        """The key of the custom frequency (e.g., ``"mujoco:actuator"`` or ``"pair"``)."""
        return f"{self.namespace}:{self.name}" if self.namespace else self.name


def _is_warp_value_type(value_type: type) -> bool:
    """Return whether ``value_type`` is a Warp vector, matrix, quaternion, or transform type."""
    return (
        getattr(value_type, "_wp_scalar_type_", None) is not None and getattr(value_type, "_shape_", None) is not None
    )


def _warp_value_as_numpy(value: Any) -> np.ndarray:
    """Return the components of a Warp vector, matrix, quaternion, or transform with its shape."""
    value_type = type(value)
    raw = ctypes.string_at(ctypes.addressof(value), ctypes.sizeof(value))
    scalar_type = value_type._wp_scalar_type_
    if scalar_type is wp.bfloat16:
        # bfloat16 is the upper half of a float32.
        components = (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
    else:
        components = np.frombuffer(raw, dtype=wp.dtype_to_numpy(scalar_type))
    return components.reshape(value_type._shape_)


def _warp_values_as_numpy(values: Sequence[Any], shape: tuple[int, ...]) -> Sequence[Any]:
    """Return ``values`` with Warp vector, matrix, quaternion, and transform objects as NumPy arrays.

    NumPy and :func:`warp.array` read such objects through their buffers, which flattens
    matrices and, before Warp 1.20, yields the bit patterns of half-precision components
    instead of their values. When ``values`` contains such objects, every row is converted
    to ``shape``, so a :class:`warp.vec2h` next to a list, or a Warp matrix next to a flat
    or nested sequence, packs like rows of one type. Rows of another size are kept as given.
    """
    if not any(_is_warp_value_type(value_type) for value_type in set(map(type, values))):
        return values
    size = int(np.prod(shape))
    rows = []
    for value in values:
        row = _warp_value_as_numpy(value) if _is_warp_value_type(type(value)) else np.asarray(value)
        rows.append(row.reshape(shape) if row.size == size else row)
    return rows


_TiledCustomValues = tuple[np.ndarray, np.ndarray, list[Any]]
"""Custom attribute rows ``values[j]`` at ``starts[i] + keys[j]``, as ``(starts, keys, values)``."""


class _DeferredCustomAttributeValues:
    """Custom attribute values with replicated rows not yet written into the values dict."""

    __slots__ = ("blocks", "exposed", "values")

    def __init__(self, values: dict[int, Any]):
        self.values = values
        self.blocks: list[_TiledCustomValues] = []
        # Whether a caller has read ``values``; rows can no longer be deferred then.
        self.exposed = False

    def materialize(self) -> dict[int, Any]:
        """Write the deferred rows into :attr:`values` and return it.

        Shallow copies of an attribute share this object, so clearing the blocks keeps
        them sharing one values dict, as they would without deferral.
        """
        values = self.values
        for starts, keys, block_values in self.blocks:
            rows = (starts[:, None] + keys[None, :]).ravel().tolist()
            values.update(zip(rows, block_values * len(starts), strict=True))
        self.blocks.clear()
        return values


class _CustomAttributeValuesAccess:
    """Materialize :attr:`CustomAttribute.values` while its rows are deferred."""

    def __get__(self, instance: CustomAttribute | None, owner: type) -> Any:
        if instance is None:
            # Keep the dataclass field default visible on the class.
            return None
        instance_dict = instance.__dict__
        deferred = instance_dict.get("_deferred_values")
        if deferred is None:
            # ``values`` was deleted; report the dataclass field default.
            return None
        values = deferred.materialize()
        deferred.exposed = True
        instance_dict["values"] = values
        del instance_dict["_deferred_values"]
        return values


# A non-data descriptor: instances read ``values`` from their __dict__ unless rows are deferred.
CustomAttribute.values = _CustomAttributeValuesAccess()
