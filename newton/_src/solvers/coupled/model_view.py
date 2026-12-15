# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""ModelView: a lightweight proxy over a Model with attribute overrides."""

from __future__ import annotations

import weakref
from functools import partial
from typing import TYPE_CHECKING, Any

import numpy as np
import warp as wp

from ...geometry import ParticleFlags
from ...sim import BodyFlags, JointType, Model

if TYPE_CHECKING:
    from ...sim import Control, State


def _types_compatible(current, value) -> bool:
    """Return True iff *value* is type-compatible with *current* for an override."""
    if isinstance(current, wp.array):
        return (
            isinstance(value, wp.array)
            and value.dtype == current.dtype
            and value.ndim == current.ndim
            and value.device == current.device
        )
    if isinstance(current, Model.AttributeNamespace):
        return isinstance(value, Model.AttributeNamespace)
    if isinstance(current, np.ndarray):
        return isinstance(value, np.ndarray) and value.dtype == current.dtype and value.ndim == current.ndim
    if isinstance(current, float) and isinstance(value, (int, float)) and not isinstance(value, bool):
        return True
    return isinstance(value, type(current))


def _arrays_overlap(a: wp.array[Any], b: wp.array[Any] | None) -> bool:
    """Check whether two one-dimensional model buffers can write to the same bytes."""
    if b is None or a.device != b.device or not a.size or not b.size:
        return False

    def bounds(array):
        offset = (array.shape[0] - 1) * array.strides[0]
        return array.ptr + min(offset, 0), array.ptr + max(offset, 0) + wp.types.type_size_in_bytes(array.dtype)

    start_a, end_a = bounds(a)
    start_b, end_b = bounds(b)
    return start_a < end_b and start_b < end_a


def _type_summary(value) -> str:
    if isinstance(value, wp.array):
        return f"wp.array[dtype={value.dtype}, ndim={value.ndim}, device={value.device}]"
    if isinstance(value, np.ndarray):
        return f"numpy.ndarray[dtype={value.dtype}, ndim={value.ndim}]"
    return type(value).__name__


class _AttributeNamespaceView(Model.AttributeNamespace):
    """Copy-on-write namespace overlay used by model views."""

    _INTERNAL = frozenset({"_name", "_deprecated_aliases", "_parent_namespace", "_view_ref", "_raw_value"})

    def __init__(self, parent: Model.AttributeNamespace, view: ModelView, name: str) -> None:
        super().__init__(name)
        object.__setattr__(self, "_parent_namespace", parent)
        object.__setattr__(self, "_view_ref", weakref.ref(view))
        for name, (getter, message) in parent._deprecated_aliases.items():
            spec = view.parent._attribute_spec(f"{self._name}:{name}")
            view_getter = (
                partial(getattr, weakref.proxy(view), spec.alias_of)
                if spec is not None and spec.alias_of is not None
                else getter
            )
            self._add_deprecated_alias(name, view_getter, message)

    def _raw_value(self, name: str):
        """Read a member in the projection's source row order."""
        members = vars(self)
        if name in members:
            return members[name]
        if name in members["_deprecated_aliases"]:
            return super().__getattr__(name)
        return getattr(members["_parent_namespace"], name)

    def __getattribute__(self, name: str):
        if name in _AttributeNamespaceView._INTERNAL or name in Model.AttributeNamespace.__dict__:
            return object.__getattribute__(self, name)
        view = self._view_ref()
        full_name = f"{self._name}:{name}"
        spec = view.parent._attribute_spec(full_name) if view is not None else None
        # Registered attributes may start with an underscore. Keep other private members local.
        if name.startswith("_") and spec is None:
            return object.__getattribute__(self, name)
        value = self._raw_value(name)
        if isinstance(value, (wp.array, np.ndarray, list)):
            if view is None:
                raise ReferenceError("Keep the ModelView alive while using its namespace arrays.")
            return view._count_limited_attribute(full_name, value, spec)
        return value

    def __setattr__(self, name: str, value) -> None:
        if name in _AttributeNamespaceView._INTERNAL:
            raise AttributeError(f"Cannot override namespace member {name!r}")
        super().__setattr__(name, value)
        view = self._view_ref()
        if view is not None and view._namespaces.get(self._name) is self:
            if name.startswith("_") and view.parent._attribute_spec(f"{self._name}:{name}") is None:
                return
            view._overrides[self._name] = view._namespaces.pop(self._name)


class ModelView:
    """A read-through view over a :class:`~newton.Model` that overrides a subset of attributes.

    Attribute access falls back to the parent Model for anything not explicitly
    overridden on this view.  This allows coupled solvers to present a per-solver
    "model" (e.g. with zeroed masses for non-owned bodies) without duplicating
    the full Model. Keep the view alive while using its namespace arrays or aliases.

    Default shape contact pairs and their summaries use the parent Model's
    finalized collision topology. To change the view's pairs, assign
    ``shape_contact_pairs`` on the view; its read-only count follows the array length.

    A ``ModelView`` is intended to duck-type as a :class:`~newton.Model` for the
    purpose of constructing solvers (``SolverFoo(model=view)``).

    Example::

        view = ModelView(model, "vbd")
        view.body_inv_mass = zeroed_inv_mass  # override
        view.body_count  # delegates to model.body_count
        solver = SolverVBD(model=view)
    """

    def __init__(self, parent: Model, name: str) -> None:
        object.__setattr__(self, "_parent", parent)
        object.__setattr__(self, "_name", name)
        object.__setattr__(self, "_overrides", {})
        object.__setattr__(self, "_cache", {})
        object.__setattr__(self, "_namespaces", {})

    # ------------------------------------------------------------------
    # Attribute delegation
    # ------------------------------------------------------------------

    def __getattr__(self, name: str):
        parent = self._parent
        overrides = self._overrides
        value = overrides[name] if name in overrides else getattr(parent, name)
        if isinstance(value, Model.AttributeNamespace):
            if name in overrides:
                return value
            namespaces = self._namespaces
            if name not in namespaces or namespaces[name]._parent_namespace is not value:
                namespaces[name] = _AttributeNamespaceView(value, self, name)
            return namespaces[name]

        spec = parent._attribute_spec(name)
        if spec is not None and spec.alias_of is not None:
            return getattr(self, spec.alias_of)
        return self._count_limited_attribute(name, value, spec)

    def __setattr__(self, name: str, value) -> None:
        if name == "shape_contact_pair_count":
            raise AttributeError("shape_contact_pair_count is read-only; replace shape_contact_pairs instead")
        parent = object.__getattribute__(self, "_parent")
        if parent.tendon_count and name in {"body_count", "tendon_count", "tendon_guide_count", "tendon_segment_count"}:
            if value != getattr(parent, name):
                raise ValueError("Partial model views containing tendons are unsupported; use a complete tendon model")
        spec = parent._attribute_spec(name)
        if spec is not None and spec.alias_of is not None:
            getattr(parent, name)  # Validate availability and emit the deprecation warning.
            setattr(self, spec.alias_of, value)
            return

        if name == "shape_contact_pairs":
            if value is not None and not (
                isinstance(value, wp.array)
                and value.dtype == wp.vec2i
                and value.ndim == 1
                and value.device == parent.device
            ):
                raise TypeError(
                    f"ModelView {self.name!r} override for {name!r}: expected "
                    f"wp.array[dtype={wp.vec2i}, ndim=1, device={parent.device}], got {_type_summary(value)}"
                )
        else:
            if not hasattr(parent, name):
                raise AttributeError(
                    f"ModelView {self.name!r} cannot override {name!r}: {type(parent).__name__} has no such attribute"
                )
            current = getattr(parent, name)
            if current is not None and value is not None and not _types_compatible(current, value):
                raise TypeError(
                    f"ModelView {self.name!r} override for {name!r}: expected "
                    f"{_type_summary(current)}, got {_type_summary(value)}"
                )
        if isinstance(value, Model.AttributeNamespace) and (
            not isinstance(value, _AttributeNamespaceView) or value._view_ref() is not self
        ):
            value = _AttributeNamespaceView(value, self, name)
        if isinstance(value, Model.AttributeNamespace):
            self._namespaces.pop(name, None)
        if name.endswith("_count") or name == "shape_contact_pairs":
            object.__getattribute__(self, "_cache").clear()
        object.__getattribute__(self, "_overrides")[name] = value

    def __delattr__(self, name: str) -> None:
        overrides = object.__getattribute__(self, "_overrides")
        if name in overrides:
            del overrides[name]
            self._namespaces.pop(name, None)
            self._cache.clear()
        else:
            raise AttributeError(f"ModelView '{self._name}' has no override '{name}'")

    # ------------------------------------------------------------------
    # Introspection helpers
    # ------------------------------------------------------------------

    @property
    def name(self) -> str:
        """Name of this view (e.g. ``"vbd"``, ``"mjc"``)."""
        return object.__getattribute__(self, "_name")

    @property
    def parent(self) -> Model:
        """The underlying :class:`~newton.Model`."""
        return object.__getattribute__(self, "_parent")

    @property
    def shape_contact_pair_count(self) -> int:
        """Read-only pair count inherited from the parent or derived from the replacement array."""
        overrides = object.__getattribute__(self, "_overrides")
        if "shape_contact_pairs" in overrides:
            pairs = overrides["shape_contact_pairs"]
            return len(pairs) if pairs is not None else 0
        return object.__getattribute__(self, "_parent").shape_contact_pair_count

    @property
    def joint_target_q_start(self) -> wp.array | None:
        """View-local start indices for :attr:`~newton.Model.joint_target_q`."""
        return self.joint_q_start

    @property
    def overrides(self) -> dict[str, object]:
        """Dictionary of attribute names that are overridden on this view."""
        return dict(object.__getattribute__(self, "_overrides"))

    def __repr__(self) -> str:
        overrides = object.__getattribute__(self, "_overrides")
        attrs = list(overrides.keys())
        return f"ModelView('{self.name}', overrides={attrs})"

    def _count_limited_attribute(self, name: str, value, spec):
        """Return *value* sliced to the view-local frequency count when needed."""
        if spec is None or spec.compaction_policy == "passthrough":
            return value

        if spec.compaction_policy == "color_groups":
            return self._count_limited_color_groups(
                name,
                value,
                spec.frequency,
                self._attribute_frequency_count(spec.frequency),
            )

        if not isinstance(value, (wp.array, np.ndarray)) and not (
            isinstance(value, list)
            and spec.compaction_policy == "generic"
            and (":" in name or spec.assignment in (Model.AttributeAssignment.STATE, Model.AttributeAssignment.CONTROL))
        ):
            return value

        if spec.compaction_policy == "start":
            start_count = self._attribute_frequency_count(spec.frequency) + 1
            if value.shape[0] == start_count:
                return value
            if value.shape[0] < start_count:
                raise ValueError(
                    f"ModelView '{self.name}' has {name} with length {value.shape[0]}, below count {start_count}"
                )
            return value[:start_count]

        if spec.compaction_policy == "world_start":
            return self._count_limited_world_start(
                name,
                value,
                self._attribute_frequency_count(spec.frequency),
            )

        try:
            count = self._attribute_frequency_count(spec.frequency) * spec.row_width
        except KeyError:
            return value
        if len(value) == count:
            return value
        if len(value) < count:
            raise ValueError(f"ModelView '{self.name}' has {name} with length {len(value)}, below count {count}")
        if isinstance(value, list):
            return value[:count]
        cache_key = ("prefix", name)
        cached = self._cache.get(cache_key)
        if cached is None or cached[0] is not value or cached[1] != count:
            cached = (value, count, value[:count])
            self._cache[cache_key] = cached
        return cached[2]

    def _count_limited_world_start(self, name: str, value, count: int):
        """Return a world-start array whose offsets do not exceed *count*."""
        if value.shape[0] == 0:
            return value
        host = value.numpy() if isinstance(value, wp.array) else value
        clipped = np.minimum(host, count).astype(host.dtype, copy=False)
        if np.array_equal(clipped, host):
            return value

        cache_name = f"__count_limited_{name}"
        cache = object.__getattribute__(self, "_cache")
        cached = cache.get(cache_name)
        if cached is not None:
            return cached
        if isinstance(value, wp.array):
            cached = wp.array(clipped, dtype=value.dtype, device=value.device)
        else:
            cached = np.array(clipped, dtype=value.dtype)
        cache[cache_name] = cached
        return cached

    def _count_limited_color_groups(
        self,
        name: str,
        value,
        frequency: Model.AttributeFrequency | str,
        count: int,
    ):
        """Return color groups filtered to ids visible in a prefix-limited view."""
        if not isinstance(value, list):
            return value
        parent = object.__getattribute__(self, "_parent")
        if count >= parent._attribute_frequency_count(frequency):
            return value

        cache_name = f"__count_limited_{name}_{count}"
        cache = object.__getattribute__(self, "_cache")
        cached = cache.get(cache_name)
        if cached is not None:
            return cached

        filtered_groups = []
        changed = False
        for group in value:
            if not isinstance(group, wp.array):
                filtered_groups.append(group)
                continue
            host = group.numpy()
            filtered = host[host < count]
            changed = changed or filtered.shape[0] != host.shape[0]
            if filtered.shape[0] == host.shape[0]:
                filtered_groups.append(group)
            else:
                filtered_groups.append(wp.array(filtered, dtype=group.dtype, device=parent.device))

        result = value if not changed else filtered_groups
        cache[cache_name] = result
        return result

    # ------------------------------------------------------------------
    # State creation - reuses Model.state() through this view
    # ------------------------------------------------------------------

    def state(self, requires_grad: bool | None = None) -> State:
        """Create a :class:`~newton.State` using view-local state overrides.

        This calls the normal :meth:`~newton.Model.state` implementation with
        this view as the model object, so allocation follows the attributes and
        counts visible through the view.
        """
        from ...sim import Model  # noqa: PLC0415

        with self._temporary_state_array_overrides():
            return Model.state(self, requires_grad=requires_grad)

    def control(self, requires_grad: bool | None = None, clone_variables: bool = True) -> Control:
        """Create a :class:`~newton.Control` from view-local control defaults.

        This calls the normal :meth:`~newton.Model.control` implementation with
        this view as the model object, so the control arrays follow the joint
        rows and counts visible through the view.
        """
        from ...sim import Model  # noqa: PLC0415

        return Model.control(self, requires_grad=requires_grad, clone_variables=clone_variables)

    def get_requested_state_attributes(self) -> list[str]:
        """Return requested state attributes using view-local counts."""
        from ...sim import Model  # noqa: PLC0415

        return Model.get_requested_state_attributes(self)

    def _attribute_frequency_count(self, frequency: Model.AttributeFrequency | str) -> int:
        """Return an attribute frequency count using this view's overrides."""
        from ...sim import Model  # noqa: PLC0415

        return Model._attribute_frequency_count(self, frequency)

    def _temporary_state_array_overrides(self):
        """Temporarily slice state source arrays to match view-local counts."""
        return _TemporaryStateArrayOverrides(self)

    def _state_source_arrays(self):
        """Yield core model arrays consumed by :meth:`newton.Model.state`."""
        yield "particle_q", self.particle_count
        yield "particle_qd", self.particle_count
        yield "body_q", self.body_count
        yield "body_qd", self.body_count
        yield "joint_q", self.joint_coord_count
        yield "joint_qd", self.joint_dof_count

    def _add_custom_attributes(
        self,
        destination: object,
        assignment,
        requires_grad: bool = False,
        clone_arrays: bool = True,
    ) -> None:
        """Delegate custom attribute creation with this view as the model."""
        from ...sim import Model  # noqa: PLC0415

        Model._add_custom_attributes(self, destination, assignment, requires_grad, clone_arrays)

    # ------------------------------------------------------------------
    # Helpers for common overrides
    # ------------------------------------------------------------------

    def _cow_array(self, name: str) -> wp.array[Any]:
        """Return a view-local mutable copy of a parent model array.

        ``ModelView`` uses copy-on-write overlay semantics for explicit
        mutator methods. Reads fall through to the parent model; the first
        mutator for an array clones the parent array into this view's
        overrides. Direct writes through a returned Warp array are not
        intercepted.
        """
        source = parent = self.parent
        overrides = self._overrides
        if ":" in name:
            namespace_name, name = name.split(":", 1)
            parent = getattr(parent, namespace_name)
            namespace = getattr(self, namespace_name)
            overrides[namespace_name] = namespace
            source = namespace
            overrides = vars(namespace)

        array = overrides.get(name)
        if array is None:
            value = source._raw_value(name) if isinstance(source, _AttributeNamespaceView) else getattr(source, name)
            array = wp.clone(value)
            overrides[name] = array
        else:
            parent_array = (
                parent._raw_value(name) if isinstance(parent, _AttributeNamespaceView) else getattr(parent, name)
            )
            if _arrays_overlap(array, parent_array):
                array = wp.clone(array)
                overrides[name] = array
        return array

    def _refresh_body_inertial_properties(self, body_local_to_global: wp.array[int]) -> None:
        """Refresh view-local body inertial properties copied from the parent model."""
        if body_local_to_global.shape[0] == 0:
            return

        parent = object.__getattribute__(self, "_parent")
        mass = self._cow_array("body_mass")
        inertia = self._cow_array("body_inertia")
        inv_mass = self._cow_array("body_inv_mass")
        inv_inertia = self._cow_array("body_inv_inertia")

        wp.launch(
            _copy_body_inertial_properties_kernel,
            dim=body_local_to_global.shape[0],
            inputs=[
                body_local_to_global,
                parent.body_mass,
                parent.body_inertia,
                parent.body_inv_mass,
                parent.body_inv_inertia,
                mass,
                inertia,
                inv_mass,
                inv_inertia,
            ],
            device=parent.device,
        )

    def _refresh_particle_mass_properties(self, particle_local_to_global: wp.array[int]) -> None:
        """Refresh view-local particle mass properties copied from the parent model."""
        if particle_local_to_global.shape[0] == 0:
            return

        parent = object.__getattribute__(self, "_parent")
        mass = self._cow_array("particle_mass")
        inv_mass = self._cow_array("particle_inv_mass")

        wp.launch(
            _copy_particle_mass_properties_kernel,
            dim=particle_local_to_global.shape[0],
            inputs=[
                particle_local_to_global,
                parent.particle_mass,
                parent.particle_inv_mass,
                mass,
                inv_mass,
            ],
            device=parent.device,
        )

    def disable_body_dynamics(self, body_indices: wp.array[int]) -> None:
        """Disable dynamics for the given body indices in this view.

        Creates overridden copies of ``body_inv_mass`` and
        ``body_inv_inertia``. Inverse inertial properties are zeroed, while
        forward mass, inertia, and body flags are left intact as metadata for
        solver conversion.

        Args:
            body_indices: 1-D int array of body indices to immobilize.
        """
        parent = object.__getattribute__(self, "_parent")
        if body_indices.shape[0] == 0:
            return

        inv_mass = self._cow_array("body_inv_mass")
        inv_inertia = self._cow_array("body_inv_inertia")

        wp.launch(
            _zero_body_inverse_dynamics_kernel,
            dim=body_indices.shape[0],
            inputs=[
                body_indices,
                inv_mass,
                inv_inertia,
            ],
            device=parent.device,
        )

    def scale_body_mass(self, body_indices: wp.array[int], factor: float) -> None:
        """Scale mass and inertia for the given body indices.

        Multiplying mass by *factor* means dividing ``body_inv_mass`` and
        ``body_inv_inertia`` by *factor*, and multiplying ``body_mass`` and
        ``body_inertia`` by *factor*.

        If overrides for these arrays already exist on this view they are
        modified in-place; otherwise fresh clones are created.

        Args:
            body_indices: 1-D int array of body indices to scale.
            factor: Multiplicative scale applied to mass / inertia.
                Values < 1 make proxy bodies lighter (softer coupling);
                values > 1 make them heavier.
        """
        if factor <= 0.0:
            raise ValueError(f"Body mass scale factor must be > 0, got {factor}")

        parent = object.__getattribute__(self, "_parent")
        if body_indices.shape[0] == 0:
            return

        inv_mass = self._cow_array("body_inv_mass")
        inv_inertia = self._cow_array("body_inv_inertia")
        mass = self._cow_array("body_mass")
        inertia = self._cow_array("body_inertia")

        wp.launch(
            _scale_body_mass_kernel,
            dim=body_indices.shape[0],
            inputs=[body_indices, float(factor), inv_mass, inv_inertia, mass, inertia],
            device=parent.device,
        )

    def scale_body_mass_mask(self, body_mask: wp.array[int], factor: float) -> None:
        """Scale mass and inertia for bodies whose mask entry is non-zero."""
        if factor <= 0.0:
            raise ValueError(f"Body mass scale factor must be > 0, got {factor}")

        parent = object.__getattribute__(self, "_parent")
        if body_mask.shape[0] == 0:
            return

        inv_mass = self._cow_array("body_inv_mass")
        inv_inertia = self._cow_array("body_inv_inertia")
        mass = self._cow_array("body_mass")
        inertia = self._cow_array("body_inertia")

        wp.launch(
            _scale_body_mass_mask_kernel,
            dim=body_mask.shape[0],
            inputs=[body_mask, float(factor), inv_mass, inv_inertia, mass, inertia],
            device=parent.device,
        )

    def add_body_lumped_inertia(
        self,
        body_mass_lump: wp.array[float],
        body_inertia_lump: wp.array[float],
    ) -> None:
        """Add diagonal lumped mass and isotropic inertia to body properties."""
        parent = object.__getattribute__(self, "_parent")
        if body_mass_lump.shape[0] == 0:
            return

        inv_mass = self._cow_array("body_inv_mass")
        inv_inertia = self._cow_array("body_inv_inertia")
        mass = self._cow_array("body_mass")
        inertia = self._cow_array("body_inertia")

        wp.launch(
            _add_body_lumped_inertia_kernel,
            dim=body_mass_lump.shape[0],
            inputs=[body_mass_lump, body_inertia_lump, inv_mass, inv_inertia, mass, inertia],
            device=parent.device,
        )

    def set_body_mass(self, body_indices: wp.array[int], body_mass: wp.array[float]) -> None:
        """Set mass for the given body indices and scale inertia consistently.

        Existing body inertia tensors are scaled by the ratio between the new
        and current mass. This preserves the inertia shape while allowing
        couplers to install scalar effective masses. Bodies with non-positive
        current mass cannot be assigned a positive scalar mass this way because
        there is no finite inertia tensor to scale; use
        :meth:`set_body_inertial_properties` for that transition.

        Args:
            body_indices: Body ids whose mass should be replaced.
            body_mass: Replacement body masses [kg], indexed like
                ``body_indices``.
        """
        parent = object.__getattribute__(self, "_parent")
        if body_indices.shape[0] == 0:
            return

        inv_mass = self._cow_array("body_inv_mass")
        inv_inertia = self._cow_array("body_inv_inertia")
        mass = self._cow_array("body_mass")
        inertia = self._cow_array("body_inertia")

        invalid = wp.zeros(1, dtype=wp.int32, device=parent.device)
        wp.launch(
            _check_body_mass_update_kernel,
            dim=body_indices.shape[0],
            inputs=[body_indices, body_mass, mass, invalid],
            device=parent.device,
        )
        if int(invalid.numpy()[0]) != 0:
            raise ValueError(
                "Cannot assign a positive scalar body mass to a body with non-positive current mass; "
                "use set_body_inertial_properties() to provide a finite inertia tensor."
            )

        wp.launch(
            _set_body_mass_kernel,
            dim=body_indices.shape[0],
            inputs=[body_indices, body_mass, inv_mass, inv_inertia, mass, inertia],
            device=parent.device,
        )

    def set_body_inertial_properties(
        self,
        body_indices: wp.array[int],
        body_mass: wp.array[float],
        body_inertia: wp.array[wp.mat33],
    ) -> None:
        """Set mass and full inertia tensors for the given body indices.

        This replaces both the scalar mass and local body-frame inertia tensor
        for each selected body, updating inverse mass and inverse inertia
        consistently.

        Args:
            body_indices: Body ids whose inertial properties should be
                replaced.
            body_mass: Replacement body masses [kg], indexed like
                ``body_indices``.
            body_inertia: Replacement body inertia tensors [kg*m^2], indexed
                like ``body_indices``.
        """
        parent = object.__getattribute__(self, "_parent")
        if body_indices.shape[0] == 0:
            return

        inv_mass = self._cow_array("body_inv_mass")
        inv_inertia = self._cow_array("body_inv_inertia")
        mass = self._cow_array("body_mass")
        inertia = self._cow_array("body_inertia")

        wp.launch(
            _set_body_inertial_properties_kernel,
            dim=body_indices.shape[0],
            inputs=[body_indices, body_mass, body_inertia, inv_mass, inv_inertia, mass, inertia],
            device=parent.device,
        )

    def mark_proxy_bodies(self, body_indices: wp.array[int]) -> None:
        """Mark the given body indices as proxy bodies in this view.

        Creates a view-local copy of ``body_flags`` on first write and ORs the
        :attr:`~newton.BodyFlags.PROXY` bit into the selected bodies. The parent
        model is never mutated.

        Args:
            body_indices: 1-D int array of body indices to mark as proxies.
        """
        parent = object.__getattribute__(self, "_parent")
        if body_indices.shape[0] == 0:
            return

        body_flags = self._cow_array("body_flags")
        wp.launch(
            _mark_body_flag_kernel,
            dim=body_indices.shape[0],
            inputs=[body_indices, int(BodyFlags.PROXY), body_flags],
            device=parent.device,
        )

    def mark_proxy_particles(self, particle_indices: wp.array[int]) -> None:
        """Mark the given particle indices as proxy particles in this view.

        Creates a view-local copy of ``particle_flags`` on first write and ORs
        the :attr:`~newton.ParticleFlags.PROXY` bit into the selected particles.
        The parent model is never mutated.

        Args:
            particle_indices: 1-D int array of particle indices to mark.

        Raises:
            ValueError: If any selected particle sets :attr:`~newton.ParticleFlags.KINEMATIC`.
        """
        parent = object.__getattribute__(self, "_parent")
        if particle_indices.shape[0] == 0:
            return

        flags = self.particle_flags.numpy()[particle_indices.numpy()]
        if (flags & int(ParticleFlags.KINEMATIC)).any():
            raise ValueError("ParticleFlags.KINEMATIC particles cannot be marked as coupling proxies.")

        particle_flags = self._cow_array("particle_flags")
        wp.launch(
            _mark_particle_flag_kernel,
            dim=particle_indices.shape[0],
            inputs=[particle_indices, int(ParticleFlags.PROXY), particle_flags],
            device=parent.device,
        )

    def disable_particles(self, particle_indices: wp.array[int]) -> None:
        """Clear the active flag for the given particle indices in this view.

        Creates a view-local copy of ``particle_flags`` on first write. The
        parent model is never mutated.

        Args:
            particle_indices: 1-D int array of particle indices to disable.
        """
        parent = object.__getattribute__(self, "_parent")
        if parent.particle_count == 0 or particle_indices.shape[0] == 0:
            return

        particle_flags = self._cow_array("particle_flags")
        wp.launch(
            _clear_particle_flag_kernel,
            dim=particle_indices.shape[0],
            inputs=[particle_indices, int(ParticleFlags.ACTIVE), particle_flags],
            device=parent.device,
        )

    def disable_joints(self, joint_indices: wp.array[int]) -> None:
        """Disable the given joints in this view.

        Creates view-local copies of ``joint_enabled``, ``joint_type``, and
        ``joint_rod_material_id`` (when rod materials are present) on first write.
        The parent model is never mutated.

        Args:
            joint_indices: 1-D int array of joint indices to disable.
        """
        parent = object.__getattribute__(self, "_parent")
        if parent.joint_count == 0 or joint_indices.shape[0] == 0:
            return

        joint_enabled = self._cow_array("joint_enabled")
        wp.launch(
            _disable_joints_kernel,
            dim=joint_indices.shape[0],
            inputs=[joint_indices, joint_enabled],
            device=parent.device,
        )
        joint_type = self._cow_array("joint_type")
        wp.launch(
            _replace_joint_type_kernel,
            dim=joint_indices.shape[0],
            inputs=[joint_indices, joint_type, int(JointType.ROD), int(JointType.FREE)],
            device=parent.device,
        )
        if self.joint_rod_material_id is not None:
            wp.launch(
                _fill_indexed_int_kernel,
                dim=joint_indices.shape[0],
                inputs=[joint_indices, -1, self._cow_array("joint_rod_material_id")],
                device=parent.device,
            )
        if parent._has_rod_joints:  # pyright: ignore[reportPrivateUsage]
            self._has_rod_joints = bool(np.any(self.joint_type.numpy() == int(JointType.ROD)))

    def zero_particle_mass(self, particle_indices: wp.array[int]) -> None:
        """Zero mass and inverse mass for the given particle indices.

        Creates view-local copies of ``particle_mass`` and
        ``particle_inv_mass`` on first write and sets the selected particles to
        zero mass. The parent model is never mutated.

        Args:
            particle_indices: 1-D int array of particle indices to zero.
        """
        parent = object.__getattribute__(self, "_parent")
        if parent.particle_count == 0 or particle_indices.shape[0] == 0:
            return

        inv_mass = self._cow_array("particle_inv_mass")
        mass = self._cow_array("particle_mass")
        wp.launch(
            _zero_particle_mass_kernel,
            dim=particle_indices.shape[0],
            inputs=[particle_indices, inv_mass, mass],
            device=parent.device,
        )

    def scale_particle_mass(self, particle_indices: wp.array[int] | None, factor: float) -> None:
        """Scale mass for particles on this view by ``factor``.

        Multiplying mass by ``factor`` means dividing ``particle_inv_mass`` by
        ``factor`` and multiplying ``particle_mass`` by ``factor``. Used by
        the ADMM coupler to inject the proximal term as a mass rescaling.

        If overrides for these arrays already exist on this view they are
        modified in-place; otherwise fresh clones are created. The parent
        model is never mutated.

        Args:
            particle_indices: Optional 1-D int array of particle indices to
                scale. When ``None``, all particles are scaled.
            factor: Multiplicative scale applied to particle masses.
        """
        if factor <= 0.0:
            raise ValueError(f"Particle mass scale factor must be > 0, got {factor}")

        parent = object.__getattribute__(self, "_parent")

        if parent.particle_count == 0:
            return

        inv_mass = self._cow_array("particle_inv_mass")
        mass = self._cow_array("particle_mass")

        if particle_indices is None:
            wp.launch(
                _scale_particle_mass_kernel,
                dim=parent.particle_count,
                inputs=[float(factor), inv_mass, mass],
                device=parent.device,
            )
        elif particle_indices.shape[0] > 0:
            wp.launch(
                _scale_particle_mass_indices_kernel,
                dim=particle_indices.shape[0],
                inputs=[particle_indices, float(factor), inv_mass, mass],
                device=parent.device,
            )

    def scale_particle_mass_mask(self, particle_mask: wp.array[int], factor: float) -> None:
        """Scale mass for particles whose mask entry is non-zero."""
        if factor <= 0.0:
            raise ValueError(f"Particle mass scale factor must be > 0, got {factor}")

        parent = object.__getattribute__(self, "_parent")
        if parent.particle_count == 0 or particle_mask.shape[0] == 0:
            return

        inv_mass = self._cow_array("particle_inv_mass")
        mass = self._cow_array("particle_mass")

        wp.launch(
            _scale_particle_mass_mask_kernel,
            dim=particle_mask.shape[0],
            inputs=[particle_mask, float(factor), inv_mass, mass],
            device=parent.device,
        )

    def add_particle_lumped_mass(self, particle_mass_lump: wp.array[float]) -> None:
        """Add diagonal lumped mass to particles on this view."""
        parent = object.__getattribute__(self, "_parent")
        if parent.particle_count == 0 or particle_mass_lump.shape[0] == 0:
            return

        inv_mass = self._cow_array("particle_inv_mass")
        mass = self._cow_array("particle_mass")

        wp.launch(
            _add_particle_lumped_mass_kernel,
            dim=particle_mass_lump.shape[0],
            inputs=[particle_mass_lump, inv_mass, mass],
            device=parent.device,
        )

    def set_particle_mass(self, particle_indices: wp.array[int], particle_mass: wp.array[float]) -> None:
        """Set mass for the given particle indices.

        Args:
            particle_indices: Particle ids whose mass should be replaced.
            particle_mass: Replacement particle masses [kg], indexed like
                ``particle_indices``.
        """
        parent = object.__getattribute__(self, "_parent")
        if parent.particle_count == 0 or particle_indices.shape[0] == 0:
            return

        inv_mass = self._cow_array("particle_inv_mass")
        mass = self._cow_array("particle_mass")
        wp.launch(
            _set_particle_mass_kernel,
            dim=particle_indices.shape[0],
            inputs=[particle_indices, particle_mass, inv_mass, mass],
            device=parent.device,
        )


class _TemporaryStateArrayOverrides:
    """Context manager that exposes view-sized arrays during State creation."""

    _missing = object()

    def __init__(self, view: ModelView) -> None:
        self.view = view
        self.saved: dict[str, object] = {}

    def __enter__(self):
        overrides = object.__getattribute__(self.view, "_overrides")
        for name, count in self.view._state_source_arrays():
            source = getattr(self.view, name, None)
            if source is None:
                continue
            if source.shape[0] < count:
                raise ValueError(
                    f"ModelView '{self.view.name}' has {name} with length {source.shape[0]}, below count {count}"
                )
            if source.shape[0] != count:
                self.saved[name] = overrides.get(name, self._missing)
                overrides[name] = source[:count]
        return self.view

    def __exit__(self, exc_type, exc, tb):
        overrides = object.__getattribute__(self.view, "_overrides")
        for name, value in self.saved.items():
            if value is self._missing:
                del overrides[name]
            else:
                overrides[name] = value
        return False


@wp.kernel(enable_backward=False)
def _zero_body_inverse_dynamics_kernel(
    indices: wp.array[int],
    inv_mass: wp.array[float],
    inv_inertia: wp.array[wp.mat33],
):
    i = wp.tid()
    idx = indices[i]
    inv_mass[idx] = 0.0
    inv_inertia[idx] = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


@wp.kernel(enable_backward=False)
def _copy_body_inertial_properties_kernel(
    local_to_global: wp.array[int],
    parent_mass: wp.array[float],
    parent_inertia: wp.array[wp.mat33],
    parent_inv_mass: wp.array[float],
    parent_inv_inertia: wp.array[wp.mat33],
    mass: wp.array[float],
    inertia: wp.array[wp.mat33],
    inv_mass: wp.array[float],
    inv_inertia: wp.array[wp.mat33],
):
    local_id = wp.tid()
    global_id = local_to_global[local_id]
    mass[local_id] = parent_mass[global_id]
    inertia[local_id] = parent_inertia[global_id]
    inv_mass[local_id] = parent_inv_mass[global_id]
    inv_inertia[local_id] = parent_inv_inertia[global_id]


@wp.kernel(enable_backward=False)
def _copy_particle_mass_properties_kernel(
    local_to_global: wp.array[int],
    parent_mass: wp.array[float],
    parent_inv_mass: wp.array[float],
    mass: wp.array[float],
    inv_mass: wp.array[float],
):
    local_id = wp.tid()
    global_id = local_to_global[local_id]
    mass[local_id] = parent_mass[global_id]
    inv_mass[local_id] = parent_inv_mass[global_id]


@wp.kernel(enable_backward=False)
def _zero_particle_mass_kernel(
    indices: wp.array[int],
    inv_mass: wp.array[float],
    mass: wp.array[float],
):
    i = wp.tid()
    idx = indices[i]
    inv_mass[idx] = 0.0
    mass[idx] = 0.0


@wp.kernel(enable_backward=False)
def _mark_body_flag_kernel(
    indices: wp.array[int],
    flag: int,
    body_flags: wp.array[wp.int32],
):
    i = wp.tid()
    idx = indices[i]
    body_flags[idx] = body_flags[idx] | flag


@wp.kernel(enable_backward=False)
def _mark_particle_flag_kernel(
    indices: wp.array[int],
    flag: int,
    particle_flags: wp.array[wp.int32],
):
    i = wp.tid()
    idx = indices[i]
    particle_flags[idx] = particle_flags[idx] | flag


@wp.kernel(enable_backward=False)
def _clear_particle_flag_kernel(
    indices: wp.array[int],
    flag: int,
    particle_flags: wp.array[wp.int32],
):
    i = wp.tid()
    idx = indices[i]
    particle_flags[idx] = particle_flags[idx] & (~flag)


@wp.kernel(enable_backward=False)
def _disable_joints_kernel(
    indices: wp.array[int],
    joint_enabled: wp.array[bool],
):
    i = wp.tid()
    idx = indices[i]
    joint_enabled[idx] = False


@wp.kernel(enable_backward=False)
def _replace_joint_type_kernel(
    indices: wp.array[int],
    joint_type: wp.array[int],
    from_type: int,
    to_type: int,
):
    i = wp.tid()
    idx = indices[i]
    if joint_type[idx] == from_type:
        joint_type[idx] = to_type


@wp.kernel(enable_backward=False)
def _fill_indexed_int_kernel(
    indices: wp.array[int],
    value: int,
    target: wp.array[int],
):
    i = wp.tid()
    target[indices[i]] = value


@wp.kernel(enable_backward=False)
def _scale_body_mass_kernel(
    indices: wp.array[int],
    factor: float,
    inv_mass: wp.array[float],
    inv_inertia: wp.array[wp.mat33],
    mass: wp.array[float],
    inertia: wp.array[wp.mat33],
):
    i = wp.tid()
    idx = indices[i]
    inv_factor = 1.0 / factor
    inv_mass[idx] = inv_mass[idx] * inv_factor
    inv_inertia[idx] = inv_inertia[idx] * inv_factor
    mass[idx] = mass[idx] * factor
    inertia[idx] = inertia[idx] * factor


@wp.kernel(enable_backward=False)
def _scale_body_mass_mask_kernel(
    mask: wp.array[int],
    factor: float,
    inv_mass: wp.array[float],
    inv_inertia: wp.array[wp.mat33],
    mass: wp.array[float],
    inertia: wp.array[wp.mat33],
):
    i = wp.tid()
    if mask[i] == 0:
        return
    inv_factor = 1.0 / factor
    inv_mass[i] = inv_mass[i] * inv_factor
    inv_inertia[i] = inv_inertia[i] * inv_factor
    mass[i] = mass[i] * factor
    inertia[i] = inertia[i] * factor


@wp.kernel(enable_backward=False)
def _add_body_lumped_inertia_kernel(
    mass_lump: wp.array[float],
    inertia_lump: wp.array[float],
    inv_mass: wp.array[float],
    inv_inertia: wp.array[wp.mat33],
    mass: wp.array[float],
    inertia: wp.array[wp.mat33],
):
    i = wp.tid()
    dm = mass_lump[i]
    if dm > 0.0 and inv_mass[i] > 0.0:
        new_mass = mass[i] + dm
        mass[i] = new_mass
        inv_mass[i] = 1.0 / new_mass

    di = inertia_lump[i]
    if di > 0.0 and wp.trace(inv_inertia[i]) > 0.0:
        new_inertia = inertia[i] + wp.mat33(di, 0.0, 0.0, 0.0, di, 0.0, 0.0, 0.0, di)
        inertia[i] = new_inertia
        inv_inertia[i] = wp.inverse(new_inertia)


@wp.kernel(enable_backward=False)
def _check_body_mass_update_kernel(
    indices: wp.array[int],
    target_mass: wp.array[float],
    mass: wp.array[float],
    invalid: wp.array[wp.int32],
):
    i = wp.tid()
    idx = indices[i]
    if target_mass[i] > 0.0 and mass[idx] <= 0.0:
        invalid[0] = 1


@wp.kernel(enable_backward=False)
def _set_body_mass_kernel(
    indices: wp.array[int],
    target_mass: wp.array[float],
    inv_mass: wp.array[float],
    inv_inertia: wp.array[wp.mat33],
    mass: wp.array[float],
    inertia: wp.array[wp.mat33],
):
    i = wp.tid()
    idx = indices[i]
    new_mass = target_mass[i]
    old_mass = mass[idx]

    if new_mass > 0.0:
        inv_mass[idx] = 1.0 / new_mass
        if old_mass > 0.0:
            factor = new_mass / old_mass
            inertia[idx] = inertia[idx] * factor
            inv_inertia[idx] = inv_inertia[idx] * (1.0 / factor)
    else:
        inv_mass[idx] = 0.0
        inv_inertia[idx] = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    mass[idx] = new_mass


@wp.kernel(enable_backward=False)
def _set_body_inertial_properties_kernel(
    indices: wp.array[int],
    target_mass: wp.array[float],
    target_inertia: wp.array[wp.mat33],
    inv_mass: wp.array[float],
    inv_inertia: wp.array[wp.mat33],
    mass: wp.array[float],
    inertia: wp.array[wp.mat33],
):
    i = wp.tid()
    idx = indices[i]
    new_mass = target_mass[i]
    new_inertia = target_inertia[i]

    if new_mass > 0.0:
        inv_mass[idx] = 1.0 / new_mass
        inv_inertia[idx] = wp.inverse(new_inertia)
    else:
        inv_mass[idx] = 0.0
        inv_inertia[idx] = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        new_inertia = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    mass[idx] = new_mass
    inertia[idx] = new_inertia


@wp.kernel(enable_backward=False)
def _scale_particle_mass_kernel(
    factor: float,
    inv_mass: wp.array[float],
    mass: wp.array[float],
):
    i = wp.tid()
    inv_factor = 1.0 / factor
    inv_mass[i] = inv_mass[i] * inv_factor
    mass[i] = mass[i] * factor


@wp.kernel(enable_backward=False)
def _scale_particle_mass_indices_kernel(
    indices: wp.array[int],
    factor: float,
    inv_mass: wp.array[float],
    mass: wp.array[float],
):
    i = wp.tid()
    idx = indices[i]
    inv_factor = 1.0 / factor
    inv_mass[idx] = inv_mass[idx] * inv_factor
    mass[idx] = mass[idx] * factor


@wp.kernel(enable_backward=False)
def _scale_particle_mass_mask_kernel(
    mask: wp.array[int],
    factor: float,
    inv_mass: wp.array[float],
    mass: wp.array[float],
):
    i = wp.tid()
    if mask[i] == 0:
        return
    inv_factor = 1.0 / factor
    inv_mass[i] = inv_mass[i] * inv_factor
    mass[i] = mass[i] * factor


@wp.kernel(enable_backward=False)
def _add_particle_lumped_mass_kernel(
    mass_lump: wp.array[float],
    inv_mass: wp.array[float],
    mass: wp.array[float],
):
    i = wp.tid()
    dm = mass_lump[i]
    if dm <= 0.0 or inv_mass[i] <= 0.0:
        return
    new_mass = mass[i] + dm
    mass[i] = new_mass
    inv_mass[i] = 1.0 / new_mass


@wp.kernel(enable_backward=False)
def _set_particle_mass_kernel(
    indices: wp.array[int],
    target_mass: wp.array[float],
    inv_mass: wp.array[float],
    mass: wp.array[float],
):
    i = wp.tid()
    idx = indices[i]
    new_mass = target_mass[i]
    mass[idx] = new_mass
    if new_mass > 0.0:
        inv_mass[idx] = 1.0 / new_mass
    else:
        inv_mass[idx] = 0.0
