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
from ..geometry.inertia import _compute_zero_thickness_shell_inertia, _inverse_inertia

if TYPE_CHECKING:
    from ..sim.builder import ModelBuilder

logger = logging.getLogger(__name__)

# OpenUSD gives a body with authored mass and no collider a solid sphere of this radius [m].
_NO_COLLIDER_SPHERE_RADIUS = 0.1

# Match newton-usd-schemas' InertiaValidator for both tensor representations.
_INERTIA_RELATIVE_TOLERANCE = 1e-9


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

    Authored values are in stage units. The SI units below assume a meter/kilogram stage.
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
    """Material or default density in stage units [kg/m^3 on a meter/kilogram stage]."""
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
    mesh_inertia: str | None = None
    """MuJoCo mesh inertia mode (``"legacy"``, ``"exact"``, ``"convex"``, or ``"shell"``), or ``None`` for Newton's default."""
    mesh_inertia_maxhullvert: int = 0
    """Hull vertex limit for ``mesh_inertia`` (0 means no limit)."""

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
        mesh_inertia: str | None = None,
        mesh_inertia_maxhullvert: int = 0,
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
            mesh_inertia: Optional MuJoCo mesh inertia mode (``"legacy"``, ``"exact"``, ``"convex"``, or ``"shell"``).
            mesh_inertia_maxhullvert: Hull vertex limit for ``mesh_inertia`` (0 means no limit).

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
            mesh_inertia=mesh_inertia,
            mesh_inertia_maxhullvert=mesh_inertia_maxhullvert,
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
        if self.rotation is None:
            return np.diag(self.diagonal_inertia)
        return (self.rotation * self.diagonal_inertia) @ self.rotation.T


_NOT_APPLIED = _Effective(False, None, None, None, None, None, None, None)


def _quat_matrix(q: Sequence[float]) -> np.ndarray:
    """Return the rotation matrix of a finite, nonzero ``(x, y, z, w)`` quaternion of any magnitude."""
    x, y, z, w = map(float, q)
    # Scale first so even the square of a subnormal or near-maximal quaternion is safe.
    scale = max(abs(x), abs(y), abs(z), abs(w))
    x, y, z, w = x / scale, y / scale, z / scale, w / scale
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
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

        # OpenUSD accepts positive infinity. A non-finite mass would poison the entire aggregate.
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
        # Only exact zero is unspecified. An absolute tolerance loses small inertias (OpenUSD #4410).
        # Reject negative moments except for rounding noise on a rank-deficient tensor.
        if diag is not None and any(v != 0.0 for v in diag):
            tolerance = _INERTIA_RELATIVE_TOLERANCE * max(map(abs, diag))
            if all(math.isfinite(v) and v >= -tolerance for v in diag):
                effective_diag = np.maximum(np.asarray(diag, dtype=np.float64), 0.0)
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
        tolerance = _INERTIA_RELATIVE_TOLERANCE * max(map(abs, values))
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
        self._orientation_checked: set[int] = set()

    def _get_mjc_mesh_inertia(self, collider: MassInputCollider) -> tuple[float, np.ndarray, np.ndarray]:
        """Compute post-scale unit-density mass properties for a MuJoCo ``mesh_inertia`` mode."""
        from ..utils import import_mjcf  # noqa: PLC0415

        mode = collider.mesh_inertia
        assert mode is not None and isinstance(collider.src, Mesh)
        hullvert = int(collider.mesh_inertia_maxhullvert)
        mesh = collider.src
        scale_np = np.asarray(collider.scale, dtype=np.float64)

        if mode == "exact" and len(mesh.indices) >= 3:
            if id(mesh) not in self._orientation_checked:
                self._orientation_checked.add(id(mesh))
                hull_vertices = np.asarray(mesh.vertices, dtype=np.float64)
                faces = np.asarray(mesh.indices, dtype=np.int64).reshape(-1, 3)
                if import_mjcf._has_inconsistent_orientation(hull_vertices, faces):
                    logger.warning(
                        "USD mesh %r has faces with inconsistent orientation, which MuJoCo rejects for "
                        'mjc:inertia="exact"; Newton uses its exact signed volume anyway.',
                        collider.label,
                    )
            if mesh.has_inertia and mesh.mass > 0.0 and mesh.is_solid:
                volume, com, inertia = compute_inertia_shape(collider.type, collider.scale, mesh, 1.0, True, 0.0)
                if float(volume) >= import_mjcf._MJ_MINVAL:
                    return (
                        float(volume),
                        np.array(com, dtype=np.float64),
                        np.array(inertia, dtype=np.float64).reshape(3, 3),
                    )

        hull_vertices = np.asarray(mesh.vertices, dtype=np.float64)
        faces = np.asarray(mesh.indices, dtype=np.int64).reshape(-1, 3)
        scaled_vertices = hull_vertices * scale_np
        if len(faces) == 0:
            faces = import_mjcf._mesh_hull_faces(scaled_vertices, hullvert, hull_vertices)
        elif scale_np[0] * scale_np[1] * scale_np[2] < 0.0:
            faces = faces[:, [0, 2, 1]]

        properties = (
            None
            if faces is None
            else import_mjcf._mesh_mass_properties(scaled_vertices, faces, mode, hullvert, hull_vertices)
        )
        if properties is None:
            logger.warning(
                'USD mesh %r has too little surface area or volume for mjc:inertia="%s" and adds no mass; '
                "MuJoCo rejects it.%s",
                collider.label,
                mode,
                "" if mode == "shell" else ' Use mjc:inertia="shell" to give a surface mesh mass.',
            )
            return 0.0, np.zeros(3, dtype=np.float64), np.zeros((3, 3), dtype=np.float64)
        return (
            float(properties[0]),
            np.asarray(properties[1], dtype=np.float64),
            np.asarray(properties[2], dtype=np.float64).reshape(3, 3),
        )

    def get(self, collider: MassInputCollider, *, thin_shell: bool = False) -> tuple[float, np.ndarray, np.ndarray]:
        """Return the unit-density volume, center of mass, and inertia in the shape frame.

        With ``thin_shell``, hollow geometry uses its zero-thickness thin-shell limit instead.
        """
        use_mjc_mesh = (
            collider.type == GeoType.MESH and collider.mesh_inertia is not None and isinstance(collider.src, Mesh)
        )
        if use_mjc_mesh:
            key = (
                int(collider.type),
                tuple(float(s) for s in collider.scale),
                id(collider.src),
                collider.mesh_inertia,
                int(collider.mesh_inertia_maxhullvert),
            )
            cached = self._cache.get(key)
            if cached is None:
                cached = self._get_mjc_mesh_inertia(collider)
                self._cache[key] = cached
            return cached

        if thin_shell:
            key = (
                int(collider.type),
                tuple(float(s) for s in collider.scale),
                id(collider.src),
                "thin_shell",
            )
            cached = self._cache.get(key)
            if cached is None:
                cached = _compute_zero_thickness_shell_inertia(collider.type, collider.scale, collider.src)
                self._cache[key] = cached
            return cached

        is_solid = bool(collider.is_solid)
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
    initial_rows: set[int] = frozenset(),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return each collider's body row, mass, body-frame center of mass, and inertia about it."""
    geometry = _UnitGeometry()
    rows: list[int] = []
    masses: list[float] = []
    centers: list[np.ndarray] = []
    inertias: list[np.ndarray] = []
    populated_rows: set[int] = set(initial_rows)
    deferred_zero_shells: list[tuple[int, MassInputCollider, _Effective, float]] = []

    def _record_collider(
        row: int,
        collider: MassInputCollider,
        values: _Effective,
        density: float | None,
        geometry_volume: float,
        geometry_com: np.ndarray,
        geometry_inertia: np.ndarray,
    ) -> None:
        mass = values.mass if values.mass is not None else density * geometry_volume
        shape_position, shape_rotation = _transform_arrays(collider.xform)
        if collider.prim_xform is None or collider.prim_xform is collider.xform:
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
            rotation = shape_rotation
            if values.rotation is not None:
                # Rotate the geometric tensor in the prim frame before shifting its center.
                # The shape frame can include an extra axis correction (e.g. an X capsule).
                rotation = prim_rotation @ values.rotation @ prim_rotation.T @ shape_rotation
            inertia = rotation @ (geometry_inertia * (mass / geometry_volume)) @ rotation.T
            if values.center_of_mass is not None:
                # An authored center of mass moves the geometric mass; express its inertia about it.
                offset = center - (shape_position + shape_rotation @ geometry_com)
                inertia = inertia + mass * (np.dot(offset, offset) * np.eye(3) - np.outer(offset, offset))
        rows.append(row)
        masses.append(mass)
        centers.append(center)
        inertias.append(inertia)
        if mass > 0.0:
            populated_rows.add(row)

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
            elif body.density is not None:
                density = body.density
            else:
                density = collider.density
            if density <= 0.0:
                continue

        # Only a fully specified collider can bypass geometry. A zero-thickness shell with
        # authored mass uses its thin-shell limit (t -> 0+) for whichever quantities are missing.
        # MuJoCo mesh_inertia modes define their own integration (including zero-thickness shell).
        geometry_volume = 0.0
        geometry_com = np.zeros(3, dtype=np.float64)
        geometry_inertia = np.zeros((3, 3), dtype=np.float64)
        if values.mass is None or not values.has_inertia or values.center_of_mass is None:
            is_mjc_mesh = collider.type == GeoType.MESH and collider.mesh_inertia is not None
            is_zero_shell = not is_mjc_mesh and not collider.is_solid and collider.thickness == 0.0
            if (
                is_zero_shell
                and values.mass is None
                and body_values[row].mass is not None
                and not values.has_inertia
                and row not in initial_rows
            ):
                # Body-level authored mass rescales the aggregate; defer so a zero-thickness shell
                # only uses its thin-shell limit when no positive-volume collider contributes.
                deferred_zero_shells.append((row, collider, values, density))
                continue
            use_thin_shell = is_zero_shell and values.mass is not None
            geometry_volume, geometry_com, geometry_inertia = geometry.get(collider, thin_shell=use_thin_shell)
            if (
                geometry_volume <= 0.0
                and not is_mjc_mesh
                and values.mass is not None
                and not collider.is_solid
                and not use_thin_shell
            ):
                geometry_volume, geometry_com, geometry_inertia = geometry.get(collider, thin_shell=True)
            if geometry_volume <= 0.0:
                if strict and not is_mjc_mesh:
                    warnings.warn(
                        f"Skipping collider {collider.label} in mass aggregation: "
                        "unable to derive positive unit-density mass.",
                        NewtonWarning,
                        stacklevel=_external_warning_stacklevel(),
                    )
                continue

        _record_collider(row, collider, values, density, geometry_volume, geometry_com, geometry_inertia)

    # Snapshot rows that already have positive volume/mass before resolving deferred thin shells,
    # so multiple zero-thickness shell colliders on the same body all receive thin-shell treatment.
    base_populated_rows = frozenset(populated_rows)
    for row, collider, values, density in deferred_zero_shells:
        strict = row in strict_rows
        use_thin_shell = row not in base_populated_rows
        geometry_volume, geometry_com, geometry_inertia = geometry.get(collider, thin_shell=use_thin_shell)
        if geometry_volume <= 0.0:
            if strict:
                warnings.warn(
                    f"Skipping collider {collider.label} in mass aggregation: "
                    "unable to derive positive unit-density mass.",
                    NewtonWarning,
                    stacklevel=_external_warning_stacklevel(),
                )
            continue
        _record_collider(row, collider, values, density, geometry_volume, geometry_com, geometry_inertia)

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

    For each collider, mass takes precedence over density. Density comes from the
    collider, then the body, then :attr:`~MassInputCollider.density` (material or
    default). The body density still distributes mass when the body sets the total.
    Collider principal axes rotate the authored diagonal or, if absent, the geometric
    inertia in the prim frame. A center override shifts geometric inertia to that point.

    An authored body mass rescales the aggregate, and an authored center of mass
    shifts its inertia. The body's diagonal inertia and principal axes independently
    replace the corresponding principal moments and axes of that tensor. With mass
    but no collider contribution or authored inertia, the fallback is a solid sphere
    of radius ``0.1 / meters_per_unit`` in stage lengths.

    Mass already on a body counts as one more contribution. If a body with
    ``MassAPI`` on it or a collider still has mass and zero inertia, Newton
    estimates inertia from a sphere of ``default_density`` to keep it simulatable.

    .. rubric:: Differences from OpenUSD

    - Newton honors tiny nonzero moments and normalizes finite nonzero quaternions.
      OpenUSD's absolute threshold can discard valid inertias for small links
      (`OpenUSD #4410 <https://github.com/PixarAnimationStudios/OpenUSD/issues/4410>`_).
      Newton rejects non-finite inputs and
      negative moments to protect the aggregate, clamping negative diagonal roundoff
      within ``1e-9`` of the largest absolute component to zero.
    - If no aggregate is needed or available, missing axes mean identity. OpenUSD
      can leave these axes uninitialized
      (`OpenUSD #4411 <https://github.com/PixarAnimationStudios/OpenUSD/issues/4411>`_).
      Blocked attributes mean unspecified
      (`OpenUSD #4155 <https://github.com/PixarAnimationStudios/OpenUSD/issues/4155>`_).
    - Newton uses the imported colliders to avoid counting rejected shapes
      (`OpenUSD #4246 <https://github.com/PixarAnimationStudios/OpenUSD/issues/4246>`_)
      or missing instance children on older releases
      (`OpenUSD #3845 <https://github.com/PixarAnimationStudios/OpenUSD/issues/3845>`_).
    - When the physics parser omits an inherited material
      (`OpenUSD #4309 <https://github.com/PixarAnimationStudios/OpenUSD/issues/4309>`_),
      the USD importer resolves its density through UsdShade. Other readers should
      include inherited bindings in :attr:`MassInputCollider.density`.
    - Newton supports explicit full tensors (``newton:inertia``, highest priority),
      shell geometry and a configurable default density. Supply densities in stage
      units. See :ref:`usd-mass-differences` for the importer's unit defaults.

    Args:
        builder: The builder that owns the bodies.
        bodies: The bodies to resolve. Other bodies are not modified.
        colliders: The colliders that contribute mass to these bodies, normally the
            enabled ones. Colliders of other bodies are ignored.
        default_density: Fallback sphere density in stage units [kg/m^3 on a
            meter/kilogram stage]. It must be positive when needed.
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
        if collider.mesh_inertia is not None:
            if collider.mesh_inertia not in ("legacy", "exact", "convex", "shell"):
                raise ValueError(
                    f"Collider {collider.label}: unsupported mesh_inertia {collider.mesh_inertia!r}; "
                    "expected one of ['convex', 'exact', 'legacy', 'shell']."
                )
            if collider.mesh_inertia_maxhullvert < 0:
                raise ValueError(
                    f"Collider {collider.label}: mesh_inertia_maxhullvert must be >= 0 "
                    f"(got {collider.mesh_inertia_maxhullvert})."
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

    initial = _initial_contributions(builder, bodies)
    rows, masses, centers, inertias = _resolve_colliders(
        colliders, row_of_active_body, body_values, strict_rows, resolver, set(initial[0])
    )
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


def _principal_frame(inertia: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return moments and axes in OpenUSD's unsorted order for a partial body override.

    A sorted eigensolver can pair the wrong moment with an authored axis. Use the
    largest-pivot Jacobi convention of UsdPhysicsDiagonalize in usdPhysics/massProperties.h,
    including its pivot tie order and positive 45-degree rotation for equal diagonals.
    """
    axes = np.eye(3)
    for _ in range(24):
        # Prefer XY, then ZX, then YZ on equal magnitudes. The cyclic order fixes the
        # orientation of the rotation when the two diagonal entries are equal.
        i, j = max(((0, 1), (2, 0), (1, 2)), key=lambda pair: abs(inertia[pair]))
        cross = 2.0 * inertia[i, j]
        difference = inertia[i, i] - inertia[j, j]
        if cross == 0.0 or abs(difference) > 2e6 * abs(cross):
            break
        angle = 0.5 * math.atan(cross / difference) if difference else math.pi / 4
        c, s = math.cos(angle), math.sin(angle)
        rotation = np.eye(3)
        rotation[i, i] = rotation[j, j] = c
        rotation[i, j], rotation[j, i] = -s, s
        axes = axes @ rotation
        inertia = rotation.T @ inertia @ rotation
    return inertia.diagonal(), axes


def _apply_body_values(
    body: MassInputBody,
    values: _Effective,
    derived_mass: float,
    derived_com: np.ndarray,
    derived_inertia: np.ndarray,
    meters_per_unit: float,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Apply the body's authored mass properties over the collider aggregate."""
    if values.mass is None and values.raw_mass is not None and values.raw_mass != 0.0:
        warnings.warn(
            f"Body {body.label}: authored mass is not positive and finite. Falling back to mass-computer result.",
            NewtonWarning,
            stacklevel=_external_warning_stacklevel(),
        )
    mass = values.mass if values.mass is not None else derived_mass
    com = derived_com if values.center_of_mass is None else values.center_of_mass * np.asarray(body.scale)

    complete = values.mass is not None and values.center_of_mass is not None
    if values.inertia is not None or (
        values.has_inertia and (complete or values.rotation is not None or derived_mass == 0.0)
    ):
        # With no aggregate, use identity for missing axes to avoid an uninitialized rotation (OpenUSD #4411).
        return mass, com, values.inertia_tensor()
    if derived_mass == 0.0:
        radius = _NO_COLLIDER_SPHERE_RADIUS / meters_per_unit
        return mass, com, np.eye(3) * (0.4 * mass * radius**2)

    inertia = derived_inertia
    if values.mass is not None:
        inertia = inertia * (mass / derived_mass)
    if values.center_of_mass is not None:
        offset = com - derived_com
        inertia = inertia + mass * (np.dot(offset, offset) * np.eye(3) - np.outer(offset, offset))

    # The total mass and COM must be applied before extracting the missing moments or axes.
    # No decomposition is necessary when the whole tensor comes from the colliders.
    if values.diagonal_inertia is not None or values.rotation is not None:
        moments, axes = _principal_frame(inertia)
        if values.diagonal_inertia is not None:
            moments = values.diagonal_inertia
        else:
            axes = values.rotation
        inertia = (axes * moments) @ axes.T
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
