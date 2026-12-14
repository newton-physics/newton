# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Resolve rigid-body mass properties from collider geometry and ``UsdPhysics.MassAPI`` values.

This module does not import ``pxr``. A USD reader converts each prim's mass schema into
:class:`MassAPIValues`; :func:`resolve_mass_properties` documents the rules.
"""

from __future__ import annotations

import logging
import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import warp as wp

from ..core._warnings import _external_warning_stacklevel
from ..core.types import Transform, Vec3
from ..exceptions import NewtonWarning
from ..geometry import GeoType, Heightfield, Mesh, compute_inertia_shape
from ..geometry.inertia import _inverse_inertia

if TYPE_CHECKING:
    from ..sim.builder import ModelBuilder

logger = logging.getLogger(__name__)

# OpenUSD gives a body with authored mass and no collider a solid sphere of this radius [m].
_NO_COLLIDER_SPHERE_RADIUS = 0.1


@dataclass(frozen=True, kw_only=True)
class MassAPIValues:
    """Values of one prim's ``UsdPhysics.MassAPI`` and ``NewtonMassAPI`` attributes.

    .. experimental::

    A USD reader fills one instance per prim that applies ``MassAPI`` and passes it to
    :func:`resolve_mass_properties` through :class:`MassInputBody` or
    :class:`MassInputCollider`. Use ``None`` for an attribute that holds no value, such
    as a blocked attribute. Schema fallback values, such as zero mass or a non-finite
    center of mass, also mean "unspecified", so a reader may pass populated fallbacks
    through unchanged without knowing whether they were authored.

    Values are in stage units; the importer does not convert units.
    """

    mass: float | None = None
    """``physics:mass`` [kg]."""
    density: float | None = None
    """``physics:density`` [kg/m^3]."""
    center_of_mass: Sequence[float] | None = None
    """``physics:centerOfMass`` in the prim's local frame [m]."""
    diagonal_inertia: Sequence[float] | None = None
    """``physics:diagonalInertia`` about the principal axes [kg*m^2]."""
    principal_axes: Sequence[float] | None = None
    """``physics:principalAxes`` as a quaternion in ``(x, y, z, w)`` order."""
    inertia: Sequence[float] | None = None
    """``newton:inertia`` as ``(Ixx, Iyy, Izz, Ixy, Ixz, Iyz)`` [kg*m^2].

    Set only when ``NewtonMassAPI`` is applied. It takes precedence over
    :attr:`diagonal_inertia` and :attr:`principal_axes`.
    """


@dataclass(frozen=True, kw_only=True)
class MassInputBody:
    """Mass inputs of one rigid body, for :func:`resolve_mass_properties`.

    .. experimental::
    """

    body: int
    """Body index in the builder."""
    label: str
    """Prim path of the body, used in warnings."""
    mass_api: MassAPIValues | None = None
    """The body's mass schema values, or ``None`` when ``MassAPI`` is not applied."""
    scale: Vec3 = (1.0, 1.0, 1.0)
    """Scale of the body frame, applied to the authored center of mass."""


@dataclass(frozen=True, kw_only=True)
class MassInputCollider:
    """Mass inputs of one collider that contributes to a body's mass, for :func:`resolve_mass_properties`.

    .. experimental::

    The geometry fields match the arguments of :meth:`~newton.ModelBuilder.add_shape`.
    Use :meth:`from_shape` to capture them from a shape added with zero density, so that
    the builder does not also accumulate its mass. Geometry is captured when the record
    is created, so later edits of the shape, such as
    :meth:`~newton.ModelBuilder.approximate_meshes`, do not change its mass.
    """

    body: int
    """Body index in the builder."""
    label: str
    """Prim path of the collider, used in warnings."""
    type: int
    """:class:`~newton.GeoType` of the collider geometry."""
    xform: Transform
    """Shape transform in the body frame."""
    scale: Vec3
    """Shape scale."""
    src: Mesh | Heightfield | None = None
    """Source geometry of mesh-like shapes, or ``None`` for analytic shapes."""
    density: float
    """Material or default density, used when neither the collider nor its body authors one [kg/m^3]."""
    is_solid: bool = True
    """Whether the geometry is solid. Hollow geometry uses :attr:`thickness`."""
    thickness: float = 0.0
    """Shell thickness of hollow geometry [m]."""
    mass_api: MassAPIValues | None = None
    """The collider's mass schema values, or ``None`` when ``MassAPI`` is not applied."""
    prim_xform: Transform | None = None
    """Collider prim transform in the body frame, for the collider's authored mass properties.

    Defaults to :attr:`xform`. The two differ for capsules, cylinders, and cones whose
    canonical +Z axis the shape transform rotates onto the authored axis.
    """
    prim_scale: Vec3 = (1.0, 1.0, 1.0)
    """Scale of the collider prim frame, applied to the collider's authored center of mass."""

    @classmethod
    def from_shape(
        cls,
        builder: ModelBuilder,
        shape: int,
        *,
        label: str,
        density: float,
        thickness: float | None = None,
        mass_api: MassAPIValues | None = None,
        prim_xform: Transform | None = None,
        prim_scale: Vec3 = (1.0, 1.0, 1.0),
    ) -> MassInputCollider:
        """Capture the geometry of a builder shape.

        Args:
            builder: The builder that owns ``shape``.
            shape: Shape index in the builder.
            label: Prim path of the collider, used in warnings.
            density: Material or default density [kg/m^3].
            thickness: Shell thickness of hollow geometry [m]. Defaults to the shape margin.
            mass_api: The collider's mass schema values.
            prim_xform: Collider prim transform in the body frame. Defaults to the shape transform.
            prim_scale: Scale of the collider prim frame.

        Returns:
            The collider's mass inputs.

        Raises:
            ValueError: If ``shape`` is not a shape index of ``builder``.
        """
        if not 0 <= shape < builder.shape_count:
            raise ValueError(f"Collider {label}: shape index {shape} is out of range.")
        return cls(
            body=builder.shape_body[shape],
            label=label,
            type=builder.shape_type[shape],
            xform=builder.shape_transform[shape],
            scale=builder.shape_scale[shape],
            src=builder.shape_source[shape],
            density=density,
            is_solid=builder.shape_is_solid[shape],
            thickness=builder.shape_margin[shape] if thickness is None else thickness,
            mass_api=mass_api,
            prim_xform=prim_xform,
            prim_scale=prim_scale,
        )


@dataclass(frozen=True)
class _Effective:
    """Mass schema values that specify something, after applying MassAPI semantics."""

    applied: bool
    mass: float | None
    raw_mass: float | None
    density: float | None
    center_of_mass: np.ndarray | None
    diagonal_inertia: np.ndarray | None
    rotation: np.ndarray | None
    """Rotation matrix of the authored principal axes, or ``None``."""
    inertia: np.ndarray | None
    """Validated ``newton:inertia`` tensor, or ``None``."""

    @property
    def has_inertia(self) -> bool:
        return self.inertia is not None or self.diagonal_inertia is not None

    def inertia_tensor(self) -> np.ndarray:
        """Return the authored inertia tensor; requires :attr:`has_inertia`."""
        if self.inertia is not None:
            return self.inertia
        rotation = np.eye(3) if self.rotation is None else self.rotation
        return rotation @ np.diag(self.diagonal_inertia) @ rotation.T


_NOT_APPLIED = _Effective(False, None, None, None, None, None, None, None)


def _quat_matrix(q: Sequence[float]) -> np.ndarray:
    """Return the rotation matrix of a finite, nonzero ``(x, y, z, w)`` quaternion of any magnitude."""
    values = np.asarray(q, dtype=np.float64).reshape(4)
    # Scale by the largest component first so the norm neither overflows nor underflows.
    values = values / np.max(np.abs(values))
    x, y, z, w = (float(v) for v in values / np.linalg.norm(values))
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ]
    )


def _transform_arrays(xform: Transform) -> tuple[np.ndarray, np.ndarray]:
    """Return the translation and rotation matrix of a ``wp.transform`` or ``(p, q)`` pair."""
    if isinstance(xform, (tuple, list)) and len(xform) == 2:
        position, rotation = xform
    else:
        values = np.asarray(xform, dtype=np.float64).reshape(-1)
        position, rotation = values[:3], values[3:]
    return np.asarray(position, dtype=np.float64).reshape(3), _quat_matrix(rotation)


class _MassApiResolver:
    """Apply MassAPI value semantics and warn once per prim about invalid values."""

    def __init__(self):
        self._warned: set[tuple[str, str]] = set()

    def warn_once(self, label: str, kind: str, message: str) -> None:
        if (label, kind) not in self._warned:
            self._warned.add((label, kind))
            warnings.warn(message, NewtonWarning, stacklevel=_external_warning_stacklevel())

    def _sized(self, values: Sequence[float] | None, size: int, label: str, name: str) -> Sequence[float] | None:
        """Return ``values`` if it has ``size`` components; otherwise warn and treat it as unspecified."""
        if values is None or len(values) == size:
            return values
        self.warn_once(
            label,
            name,
            f"{label}: authored MassAPI {name} must have {size} components, got {len(values)}; "
            "treating it as unspecified.",
        )
        return None

    def resolve(self, values: MassAPIValues | None, label: str) -> _Effective:
        if values is None:
            return _NOT_APPLIED

        mass = values.mass
        effective_mass = float(mass) if mass is not None and math.isfinite(mass) and mass > 0.0 else None

        density = values.density
        effective_density = None
        if density is not None and math.isfinite(density) and density > 0.0:
            effective_density = float(density)
        elif density is not None and density != 0.0:
            self.warn_once(
                label,
                "density",
                f"{label}: authored MassAPI density must be positive and finite; treating it as unspecified.",
            )

        diag = self._sized(values.diagonal_inertia, 3, label, "diagonalInertia")
        effective_diag = None
        if diag is not None and any(v != 0.0 for v in diag):
            if all(math.isfinite(v) and v >= 0.0 for v in diag):
                effective_diag = np.array(diag, dtype=np.float64)
            else:
                self.warn_once(
                    label,
                    "diagonal_inertia",
                    f"{label}: authored MassAPI diagonalInertia must have finite, nonnegative components; "
                    "treating it as unspecified.",
                )

        com = self._sized(values.center_of_mass, 3, label, "centerOfMass")
        effective_com = (
            np.array(com, dtype=np.float64) if com is not None and all(math.isfinite(v) for v in com) else None
        )

        axes = self._sized(values.principal_axes, 4, label, "principalAxes")
        rotation = None
        if axes is not None and any(v != 0.0 for v in axes):
            if all(math.isfinite(v) for v in axes):
                rotation = _quat_matrix(axes)
            else:
                self.warn_once(
                    label,
                    "principal_axes",
                    f"{label}: authored MassAPI principalAxes must be finite; treating it as unspecified.",
                )

        tensor = self._newton_inertia(values.inertia, label)
        return _Effective(
            True, effective_mass, mass, effective_density, effective_com, effective_diag, rotation, tensor
        )

    def _newton_inertia(self, values: Sequence[float] | None, label: str) -> np.ndarray | None:
        if values is None or len(values) == 0:
            return None
        problem = None
        # Same tolerance as newton-usd-schemas' InertiaValidator: 1e-9 relative to the largest
        # element, so rounding noise on a rank-deficient tensor is not rejected as negative.
        tolerance = 1e-9 * max((abs(float(v)) for v in values), default=0.0)
        if len(values) != 6:
            problem = f"has {len(values)} elements, expected 6"
        elif not all(math.isfinite(v) for v in values):
            problem = "contains non-finite values"
        elif any(v < -tolerance for v in values[:3]):
            problem = "has negative diagonal elements"
        else:
            ixx, iyy, izz, ixy, ixz, iyz = (float(v) for v in values)
            tensor = np.array([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]], dtype=np.float64)
            if np.any(np.linalg.eigvalsh(tensor) < -tolerance):
                problem = "is not positive semidefinite"
            else:
                return tensor
        self.warn_once(label, "inertia", f"{label}: newton:inertia {problem}. Ignoring.")
        return None


class _UnitGeometry:
    """Cache unit-density mass properties of collider geometry."""

    def __init__(self):
        self._cache: dict[tuple, tuple[float, np.ndarray, np.ndarray]] = {}

    def get(self, collider: MassInputCollider, *, solid: bool = False) -> tuple[float, np.ndarray, np.ndarray]:
        """Return the unit-density volume, center of mass, and inertia in the shape frame.

        With ``solid``, hollow geometry is integrated as solid geometry instead.
        """
        is_solid = True if solid else bool(collider.is_solid)
        key = (
            int(collider.type),
            tuple(float(s) for s in collider.scale),
            id(collider.src),
            is_solid,
            float(collider.thickness),
        )
        cached = self._cache.get(key)
        if cached is None:
            volume, com, inertia = compute_inertia_shape(
                collider.type, collider.scale, collider.src, 1.0, is_solid, collider.thickness
            )
            cached = (
                float(volume),
                np.array(com, dtype=np.float64),
                np.array(inertia, dtype=np.float64).reshape(3, 3),
            )
            self._cache[key] = cached
        return cached


def _resolve_colliders(
    colliders: Sequence[MassInputCollider],
    row_of_body: dict[int, int],
    body_values: list[_Effective],
    strict_rows: set[int],
    resolver: _MassApiResolver,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return each collider's body row, mass, body-frame center of mass, and inertia about it."""
    geometry = _UnitGeometry()
    rows: list[int] = []
    masses: list[float] = []
    centers: list[np.ndarray] = []
    inertias: list[np.ndarray] = []

    for collider in colliders:
        row = row_of_body.get(collider.body)
        if row is None or collider.type == GeoType.PLANE:
            continue
        strict = row in strict_rows
        values = resolver.resolve(collider.mass_api, collider.label)
        if values.applied and values.mass is None and values.raw_mass is not None and values.raw_mass != 0.0:
            resolver.warn_once(
                collider.label,
                "mass",
                f"{collider.label}: authored MassAPI mass must be positive and finite; "
                "deriving the collider mass from its density.",
            )

        # As in OpenUSD, mass, inertia, and center of mass are resolved independently.
        density = None
        if values.mass is None:
            body = body_values[row]
            if values.density is not None:
                density = values.density
            elif body.density is not None and body.mass is None:
                density = body.density
            else:
                density = collider.density
            if density <= 0.0:
                continue

        geometry_volume, geometry_com, geometry_inertia = 0.0, None, None
        if values.mass is not None and values.has_inertia:
            if values.center_of_mass is None:
                # Only the center of mass is needed. A zero-thickness shell has no shell volume,
                # so it uses the center of mass of the solid geometry.
                volume = 0.0
                if collider.is_solid or collider.thickness > 0.0:
                    volume, geometry_com, _ = geometry.get(collider)
                if volume <= 0.0:
                    volume, geometry_com, _ = geometry.get(collider, solid=True)
                if volume <= 0.0:
                    if strict:
                        warnings.warn(
                            f"Skipping collider {collider.label}: unable to derive positive collider volume "
                            "from authored shape parameters.",
                            NewtonWarning,
                            stacklevel=_external_warning_stacklevel(),
                        )
                    continue
        else:
            zero_thickness_shell = not collider.is_solid and collider.thickness == 0.0
            if values.mass is None or not zero_thickness_shell:
                geometry_volume, geometry_com, geometry_inertia = geometry.get(collider)
            if geometry_volume <= 0.0 and values.mass is not None:
                # An authored mass still contributes; a shell without volume uses its solid geometry.
                geometry_volume, geometry_com, geometry_inertia = geometry.get(collider, solid=True)
            if geometry_volume <= 0.0:
                if strict:
                    warnings.warn(
                        f"Skipping collider {collider.label} in mass aggregation: "
                        "unable to derive positive unit-density mass.",
                        NewtonWarning,
                        stacklevel=_external_warning_stacklevel(),
                    )
                continue

        mass = values.mass if values.mass is not None else density * geometry_volume
        shape_position, shape_rotation = _transform_arrays(collider.xform)
        if collider.prim_xform is None:
            prim_position, prim_rotation = shape_position, shape_rotation
        else:
            prim_position, prim_rotation = _transform_arrays(collider.prim_xform)

        if values.center_of_mass is not None:
            authored = values.center_of_mass * np.asarray(collider.prim_scale, dtype=np.float64)
            center = prim_position + prim_rotation @ authored
        else:
            center = shape_position + shape_rotation @ geometry_com

        if values.has_inertia:
            # Authored inertia is about the collider's center of mass, in its prim frame.
            inertia = prim_rotation @ values.inertia_tensor() @ prim_rotation.T
        else:
            inertia = shape_rotation @ (geometry_inertia * (mass / geometry_volume)) @ shape_rotation.T
            if values.center_of_mass is not None:
                # An authored center of mass moves the geometric mass; express its inertia about it.
                offset = center - (shape_position + shape_rotation @ geometry_com)
                inertia = inertia + mass * (np.dot(offset, offset) * np.eye(3) - np.outer(offset, offset))
        rows.append(row)
        masses.append(mass)
        centers.append(center)
        inertias.append(inertia)

    if not rows:
        return np.zeros(0, dtype=np.int64), np.zeros(0), np.zeros((0, 3)), np.zeros((0, 3, 3))
    return np.array(rows), np.array(masses), np.array(centers), np.array(inertias)


def _aggregate(
    count: int, rows: np.ndarray, masses: np.ndarray, centers: np.ndarray, inertias: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Combine point-mass contributions per body with the parallel-axis theorem."""
    total = np.bincount(rows, weights=masses, minlength=count)
    weighted = np.stack([np.bincount(rows, weights=masses * centers[:, i], minlength=count) for i in range(3)], 1)
    com = np.divide(weighted, total[:, None], out=np.zeros((count, 3)), where=total[:, None] > 0.0)
    offset = centers - com[rows]
    shifted = inertias + masses[:, None, None] * (
        np.einsum("ni,ni->n", offset, offset)[:, None, None] * np.eye(3) - np.einsum("ni,nj->nij", offset, offset)
    )
    inertia = np.zeros((count, 3, 3))
    np.add.at(inertia, rows, shifted)
    return total, com, inertia


def _initial_contributions(builder, bodies: Sequence[MassInputBody]):
    """Treat mass already on a body, e.g. from shapes added outside the importer, as one contribution."""
    rows, masses, centers, inertias = [], [], [], []
    for row, body in enumerate(bodies):
        mass = float(builder.body_mass[body.body])
        if mass > 0.0:
            rows.append(row)
            masses.append(mass)
            centers.append(np.array(builder.body_com[body.body], dtype=np.float64))
            inertias.append(np.array(builder.body_inertia[body.body], dtype=np.float64).reshape(3, 3))
    return rows, masses, centers, inertias


def resolve_mass_properties(
    builder: ModelBuilder,
    bodies: Sequence[MassInputBody],
    colliders: Sequence[MassInputCollider],
    *,
    default_density: float,
    meters_per_unit: float = 1.0,
) -> None:
    """Resolve and write the mass, center of mass, and inertia of rigid bodies from USD mass inputs.

    .. experimental::

    A USD importer adds the colliders of these bodies with zero density, records a
    :class:`MassInputCollider` for each collider that contributes mass, and calls this
    function once after all colliders are added. The inputs hold plain values, so
    importers that read a ``pxr`` stage and importers that read another populated
    representation of the stage share the same rules. :meth:`~newton.ModelBuilder.add_usd`
    uses this function for every rigid body it imports.

    The rules follow ``UsdPhysicsRigidBodyAPI::ComputeMassProperties``:

    - A collider's mass comes from its authored mass, else its authored density, else the
      density of its body when the body authors no mass, else its
      :attr:`~MassInputCollider.density`.
    - A collider's mass, inertia, and center of mass are resolved independently. Its
      authored values are in its prim frame; ``newton:inertia`` takes precedence over its
      diagonal inertia and principal axes. Without authored inertia, the inertia comes from
      the collider geometry scaled to its mass, expressed about the authored center of mass
      when there is one. Without an authored center of mass, the geometric one is used.
    - A body's ``newton:inertia`` takes precedence over its diagonal inertia and principal
      axes, which take precedence over the collider aggregate. An authored body mass
      without authored inertia rescales the collider aggregate, or uses a solid sphere of
      radius 0.1 [m] when no collider contributes mass. An authored body center of mass
      replaces the aggregate one, and the aggregate inertia is expressed about it.
    - A body with mass but no inertia gets the inertia of a sphere of ``default_density``
      when its body or one of its colliders applies ``MassAPI``.

    Mass already on a body when this function is called counts as one more contribution,
    so shapes added with a nonzero density are kept.

    Invalid authored values are treated as unspecified and reported with a
    :class:`~newton.NewtonWarning`.

    Args:
        builder: The builder that owns the bodies.
        bodies: The bodies to resolve. Other bodies are not modified.
        colliders: The colliders that contribute mass to these bodies, normally the
            enabled ones. Colliders of other bodies are ignored.
        default_density: Density of the sphere given to a body with mass but no
            inertia [kg/m^3]. It must be positive when such a body exists.
        meters_per_unit: Stage length unit [m], used to size the inertia of a body with
            authored mass and no collider mass.

    Raises:
        ValueError: If a body index is out of range or repeated, a collider density or the
            thickness of a hollow collider is negative or not finite, ``meters_per_unit`` is
            not positive, or a body needs ``default_density`` and it is not positive. The
            builder is not modified.
    """
    if not bodies:
        return
    if not (math.isfinite(meters_per_unit) and meters_per_unit > 0.0):
        raise ValueError(f"meters_per_unit must be finite and positive (got {meters_per_unit}).")
    row_of_body: dict[int, int] = {}
    for row, body in enumerate(bodies):
        if not 0 <= body.body < builder.body_count:
            raise ValueError(f"Body {body.label}: body index {body.body} is out of range.")
        if body.body in row_of_body:
            raise ValueError(f"Body {body.label}: body index {body.body} appears more than once.")
        row_of_body[body.body] = row
    for collider in colliders:
        if collider.body not in row_of_body:
            continue
        if not (math.isfinite(collider.density) and collider.density >= 0.0):
            raise ValueError(f"Collider {collider.label}: density must be finite and >= 0 (got {collider.density}).")
        if not collider.is_solid and not (math.isfinite(collider.thickness) and collider.thickness >= 0.0):
            raise ValueError(
                f"Collider {collider.label}: shell thickness must be finite and >= 0 (got {collider.thickness})."
            )
    resolver = _MassApiResolver()
    body_values = [resolver.resolve(body.mass_api, body.label) for body in bodies]

    collider_mass_api_rows = {
        row_of_body[c.body] for c in colliders if c.mass_api is not None and c.body in row_of_body
    }
    # A body that authors mass, inertia, and center of mass does not need its colliders.
    needs_colliders = [
        not (values.mass is not None and values.has_inertia and values.center_of_mass is not None)
        for values in body_values
    ]
    # Bodies resolved with MassAPI semantics report colliders that cannot contribute.
    strict_rows = {
        row
        for row, values in enumerate(body_values)
        if needs_colliders[row] and (values.applied or row in collider_mass_api_rows)
    }
    active_rows = {row for row, needed in enumerate(needs_colliders) if needed}
    row_of_active_body = {body: row for body, row in row_of_body.items() if row in active_rows}

    rows, masses, centers, inertias = _resolve_colliders(
        colliders, row_of_active_body, body_values, strict_rows, resolver
    )
    initial = _initial_contributions(builder, bodies)
    if initial[0]:
        rows = np.concatenate([np.array(initial[0]), rows]).astype(np.int64)
        masses = np.concatenate([np.array(initial[1]), masses])
        centers = np.concatenate([np.array(initial[2]), centers.reshape(-1, 3)])
        inertias = np.concatenate([np.array(initial[3]), inertias.reshape(-1, 3, 3)])
    derived_mass, derived_com, derived_inertia = _aggregate(len(bodies), rows, masses, centers, inertias)

    # Resolve every body before writing any, so an invalid input leaves the builder unchanged.
    resolved = []
    for row, body in enumerate(bodies):
        values = body_values[row]
        mass, com, inertia = derived_mass[row], derived_com[row], derived_inertia[row]
        if values.applied:
            mass, com, inertia = _apply_body_values(body, values, mass, com, inertia, meters_per_unit)
        if values.applied or row in collider_mass_api_rows:
            inertia = _inertia_for_massive_body(body, values, mass, com, inertia, default_density)
        resolved.append((body.body, mass, com, inertia))
    for body, mass, com, inertia in resolved:
        _write_body(builder, body, mass, com, inertia)


def _apply_body_values(
    body: MassInputBody,
    values: _Effective,
    derived_mass: float,
    derived_com: np.ndarray,
    derived_inertia: np.ndarray,
    meters_per_unit: float,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Apply the body's authored mass properties over the collider aggregate."""
    if values.has_inertia:
        inertia = values.inertia_tensor()
    elif values.mass is None:
        inertia = derived_inertia
    elif derived_mass == 0.0:
        radius = _NO_COLLIDER_SPHERE_RADIUS / meters_per_unit
        inertia = np.eye(3) * (0.4 * values.mass * radius**2)
    else:
        inertia = derived_inertia * (values.mass / derived_mass)

    if values.mass is not None:
        mass = values.mass
        if not values.has_inertia and values.density is not None:
            warnings.warn(
                f"Body {body.label}: authored mass and density without authored diagonalInertia. "
                "Ignoring body-level density.",
                NewtonWarning,
                stacklevel=_external_warning_stacklevel(),
            )
    else:
        if values.raw_mass is not None and values.raw_mass != 0.0:
            warnings.warn(
                f"Body {body.label}: authored mass is not positive and finite. Falling back to mass-computer result.",
                NewtonWarning,
                stacklevel=_external_warning_stacklevel(),
            )
        mass = derived_mass

    if values.center_of_mass is not None:
        com = values.center_of_mass * np.asarray(body.scale, dtype=np.float64)
        if not values.has_inertia and derived_mass > 0.0:
            # The collider inertia is about the collider center of mass; express it about the authored one.
            offset = com - derived_com
            inertia = inertia + mass * (np.dot(offset, offset) * np.eye(3) - np.outer(offset, offset))
    else:
        com = derived_com
    return mass, com, inertia


def _inertia_for_massive_body(
    body: MassInputBody,
    values: _Effective,
    mass: float,
    com: np.ndarray,
    inertia: np.ndarray,
    default_density: float,
) -> np.ndarray:
    """Give a body with mass and no inertia a uniform sphere's inertia so it can be simulated."""
    if np.max(inertia) != 0.0:
        return inertia
    if mass > 0.0:
        if not (math.isfinite(default_density) and default_density > 0.0):
            raise ValueError(
                f"Body {body.label} has mass but no inertia; default_density must be finite and positive "
                f"to derive it (got {default_density})."
            )
        radius = (3.0 * mass / default_density / (4.0 * np.pi)) ** (1.0 / 3.0)
        inertia = np.eye(3) * (0.4 * mass * radius**2)
        # Matches the importer's historical convention: the sphere is shifted to the body origin.
        d_squared = float(np.dot(com, com))
        if math.sqrt(d_squared) > 1e-6:
            inertia = inertia + mass * d_squared * np.eye(3)
        logger.info(
            "Applied default inertia matrix for body %s: diagonal elements = [%s, %s, %s]",
            body.label,
            inertia[0, 0],
            inertia[1, 1],
            inertia[2, 2],
        )
    elif values.applied:
        warnings.warn(
            f"Body {body.label} has zero mass and zero inertia despite having the MassAPI USD schema applied.",
            NewtonWarning,
            stacklevel=_external_warning_stacklevel(),
        )
    return inertia


def _write_body(builder, body: int, mass: float, com: np.ndarray, inertia: np.ndarray) -> None:
    mass = float(mass)
    builder.body_mass[body] = mass
    builder.body_inv_mass[body] = 1.0 / mass if mass > 0.0 else 0.0
    builder.body_com[body] = wp.vec3(*com)
    tensor = wp.mat33(*inertia.reshape(-1))
    builder.body_inertia[body] = tensor
    builder.body_inv_inertia[body] = _inverse_inertia(tensor) if np.any(inertia) else wp.mat33(0.0)
