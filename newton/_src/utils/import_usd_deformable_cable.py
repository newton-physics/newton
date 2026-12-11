# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""USD cable / curve-deformable import passes.

Imports linear ``UsdGeom.BasisCurves`` deformables as rods (chains of capsule bodies joined
by rod joints, usable by any solver that supports them), welding curve-to-curve
``PhysicsAttachment`` junctions into shared rod graphs first, then importing remaining single
curves. Driven by :func:`.import_usd.parse_usd` via a
:class:`.import_usd_deformable_utils._DeformableImportContext`.
"""

from __future__ import annotations

import logging
import math
import warnings
from dataclasses import dataclass, field, replace
from functools import partial
from itertools import pairwise
from typing import TYPE_CHECKING, Any

import numpy as np
import warp as wp

from ..exceptions import NewtonDeprecationWarning, NewtonWarning
from ..sim.model import Model
from ..sim.rod import (
    _CIRCULAR_SECTION_TRANSVERSE_SHEAR_CORRECTION,
    ROD_MATERIAL_ATTRIBUTES,
    Rod,
    _normalize_rod_material_value,
    _validate_rod_relaxation_branches,
)
from ..usd import utils as usd
from ..usd._resolution_policy import _resolve_shape_contact, _resolve_shape_friction_mode
from ..usd.schema_resolver import PrimType

if TYPE_CHECKING:
    from pxr import Usd

    from ..sim.builder import ModelBuilder

from .import_usd_deformable_utils import (
    _AOUSD_DEFAULT_POISSONS_RATIO,
    _AOUSD_DEFAULT_THICKNESS,
    _AOUSD_DEFAULT_YOUNGS_MODULUS,
    _apply_cable_masses,
    _attachment_vec3_list,
    _bake_world_points,
    _cable_segment_quaternions,
    _CableMassRun,
    _CurveDeformableRecord,
    _deformable_body_skip_reason,
    _deformable_collision_enabled,
    _DeformableImportContext,
    _is_ignored_path,
    _read_deformable_element_array,
    _resolve_attachment_target,
    _resolve_deformable_density,
    _set_cable_body_radius,
    _skip_for_deformable_body_owner,
    _UnionFind,
    _validate_attachment_index_pairs,
    _warn_collision_approximated,
    _warn_dropped_velocities,
    _warn_geometry_authored_material_attrs,
    _warn_subset_material_bindings,
)
from .import_usd_deformable_visual import _record_cable_visual_bind_poses

logger = logging.getLogger(__name__)


def _resolve_cable_contact(ctx: _DeformableImportContext, prim: Usd.Prim) -> dict[str, Any]:
    """Resolve capsule contact properties and friction mode through the rigid collider material policy."""
    material_prim = usd._find_physics_material_prim(prim)
    material_path = str(material_prim.GetPath()) if material_prim is not None else ""
    material = ctx.material_specs.get(material_path, ctx.material_specs[""])
    defaults = ctx.builder.default_shape_cfg
    contact = _resolve_shape_contact(prim, ctx.resolver, material, defaults, verbose=ctx.verbose)
    contact["friction_mode"] = _resolve_shape_friction_mode(
        prim, ctx.resolver, material, defaults, contact, {}, verbose=ctx.verbose
    )
    return contact


def _authored_cable_self_collision(ctx: _DeformableImportContext, prim: Usd.Prim) -> bool | None:
    """Return the cable's authored self-collision flag, or ``None`` to use the import default."""
    value, resolver = ctx.resolver.get_value_with_resolver(
        prim, prim_type=PrimType.ARTICULATION, key="self_collision_enabled", verbose=ctx.verbose
    )
    return None if resolver is None else bool(value)


# Attributes introduced after the family-prefix rename; density is shared and intentionally omitted.
_POST_RENAME_CURVE_MATERIAL_ATTRS = (
    "curvesThickness",
    "youngsModulus",
    "poissonsRatio",
    "curvesStretchStiffness",
    "curvesShearStiffness",
    "curvesBendStiffness",
    "curvesTwistStiffness",
)
_LEGACY_CURVE_MATERIAL_ATTRS = (
    "thickness",
    "stretchStiffness",
    "shearStiffness",
    "bendStiffness",
    "twistStiffness",
)


@dataclass(frozen=True, slots=True)
class _CableArticulationRoot:
    attachment_path: str
    cable_point: int
    parent_body: int
    parent_anchor: wp.vec3


def _add_cable_articulation_root_joint(
    builder,
    articulation_root: _CableArticulationRoot,
    joint_indices: list[int],
    child: int,
    child_xform: wp.transform,
) -> int:
    parent_anchor_xform = wp.transform(articulation_root.parent_anchor, wp.quat_identity())
    joint = builder.add_joint_ball(
        parent=articulation_root.parent_body,
        child=child,
        parent_xform=parent_anchor_xform,
        child_xform=child_xform,
        label=f"{articulation_root.attachment_path}_site0",
        enabled=True,
    )
    parent_body_xform = (
        wp.transform_identity()
        if articulation_root.parent_body == -1
        else builder.body_q[articulation_root.parent_body]
    )
    parent_anchor_world = parent_body_xform * parent_anchor_xform
    child_anchor_world = builder.body_q[child] * child_xform
    initial_rotation = wp.transform_get_rotation(wp.transform_inverse(parent_anchor_world) * child_anchor_world)
    q_start = builder.joint_q_start[joint]
    builder.joint_q[q_start : q_start + 4] = list(initial_rotation)
    joint_indices.append(joint)
    return joint


def _read_cable_attachment_endpoint(prim, deformable_read, point_count: int, closed: bool) -> int | None:
    """Return the attached endpoint when a hard attachment can root an open cable articulation."""
    if closed:
        return None
    if str(deformable_read(prim, "type0") or "") != "point":
        return None
    if str(deformable_read(prim, "type1") or "") != "xform":
        return None
    point_indices = [int(index) for index in (deformable_read(prim, "indices0") or [])]
    if len(point_indices) != 1 or point_indices[0] not in (0, point_count - 1):
        return None
    if deformable_read(prim, "indices1"):
        return None
    if len(_attachment_vec3_list(deformable_read(prim, "coords1"))) > 1:
        return None

    enabled = deformable_read(prim, "attachmentEnabled")
    if enabled is not None and not bool(enabled):
        return None
    try:
        stiffness = deformable_read(prim, "stiffness")
        if stiffness is not None and float(stiffness) != math.inf:
            return None
        damping = deformable_read(prim, "damping")
        if damping is not None and (not math.isfinite(float(damping)) or float(damping) < 0.0):
            return None
    except (TypeError, ValueError):
        return None
    return point_indices[0]


# Removed family-prefixed thickness first, then the earlier unprefixed compatibility name.
_CABLE_THICKNESS_ATTRS = ("curvesThickness", "thickness")
_NEWTON_CURVE_DAMPING_ATTRS = (
    "curvesStretchDamping",
    "curvesShearDamping",
    "curvesBendDamping",
    "curvesTwistDamping",
)


def _curve_thickness_samples(
    authored, vertex_counts: list[int], closed: bool, fallback: float
) -> tuple[list[float], list[float]]:
    """Resolve curve thicknesses at flattened segments and points."""
    segment_counts = [count if closed else max(0, count - 1) for count in vertex_counts]
    if authored is None:
        return [fallback] * sum(segment_counts), [fallback] * sum(vertex_counts)
    if authored.element_type == "constant":
        return [authored.values[0]] * sum(segment_counts), [authored.values[0]] * sum(vertex_counts)
    if authored.element_type == "curve":
        segment_thicknesses = [
            authored.values[curve]
            for curve, segment_count in enumerate(segment_counts)
            for _segment in range(segment_count)
        ]
        point_thicknesses = [
            authored.values[curve] for curve, point_count in enumerate(vertex_counts) for _point in range(point_count)
        ]
        return segment_thicknesses, point_thicknesses
    if authored.element_type == "segment":
        point_thicknesses: list[float] = []
        segment_offset = 0
        for point_count, segment_count in zip(vertex_counts, segment_counts, strict=True):
            values = authored.values[segment_offset : segment_offset + segment_count]
            if point_count == 0:
                pass
            elif segment_count == 0:
                point_thicknesses.extend([fallback] * point_count)
            elif closed:
                point_thicknesses.extend(
                    0.5 * (values[(point - 1) % segment_count] + values[point]) for point in range(point_count)
                )
            else:
                point_thicknesses.append(values[0])
                point_thicknesses.extend(
                    0.5 * (values[point - 1] + values[point]) for point in range(1, point_count - 1)
                )
                point_thicknesses.append(values[-1])
            segment_offset += segment_count
        return list(authored.values), point_thicknesses

    segment_thicknesses: list[float] = []
    point_offset = 0
    for count in vertex_counts:
        values = authored.values[point_offset : point_offset + count]
        if count == 0:
            continue
        segment_thicknesses.extend((values[index] + values[index + 1]) * 0.5 for index in range(count - 1))
        if closed:
            segment_thicknesses.append((values[-1] + values[0]) * 0.5)
        point_offset += count
    return segment_thicknesses, list(authored.values)


def _read_validated_curve_topology(curves, path: str, *, warn: bool = True):
    """Read a cable prim's ``points`` / ``curveVertexCounts`` after validating the partition.

    Counts must be non-negative and sum to exactly ``len(points)``: Python slicing is
    forgiving, so a mismatch would otherwise corrupt every later curve's point offset or
    produce fewer positions than declared (which :class:`Rod` rejects).
    Shared by the graph prepass and the per-curve pass so the two cannot diverge. Returns
    ``(points, counts)`` with counts as Python ints, or ``None`` for a prim that must be
    skipped whole (warned unless ``warn=False``; the prepass passes ``False`` because an
    unconsumed prim always reaches the per-curve pass, which warns).
    """
    points = curves.GetPointsAttr().Get()
    vertex_counts = curves.GetCurveVertexCountsAttr().Get()
    if not points or not vertex_counts:
        if warn:
            warnings.warn(
                f"{path}: cable curve has no points / curveVertexCounts; skipping.", NewtonWarning, stacklevel=2
            )
        return None
    counts = [int(c) for c in vertex_counts]
    for i, count in enumerate(counts):
        if count < 0:
            if warn:
                warnings.warn(
                    f"{path}: curveVertexCounts[{i}] is {count}; counts must be non-negative; "
                    f"skipping malformed cable.",
                    NewtonWarning,
                    stacklevel=2,
                )
            return None
    total = sum(counts)
    if total != len(points):
        if warn:
            warnings.warn(
                f"{path}: curveVertexCounts total {total} does not match points length {len(points)}; "
                f"skipping malformed cable.",
                NewtonWarning,
                stacklevel=2,
            )
        return None
    return points, counts


def _validate_cable_point_array(values, path: str, name: str, point_count: int):
    """Check numeric triples before splitting values among curves."""
    if values is None:
        return None
    try:
        valid = len(values) == point_count and all(len(value) == 3 for value in values)
        if valid:
            for value in values:
                wp.vec3(*value)
    except (TypeError, ValueError, OverflowError):
        valid = False
    if not valid:
        warnings.warn(
            f"{path}: {name} must contain one 3D value per point ({point_count}); ignoring {name}.",
            NewtonWarning,
            stacklevel=2,
        )
        return None
    return values


def _read_cable_shape_arrays(curves, path: str, point_count: int, deformable_read):
    """Read default-time normals and rest arrays, checking their per-point layout."""
    from pxr import UsdGeom

    prim = curves.GetPrim()
    rest_points = _validate_cable_point_array(
        deformable_read(prim, "restShapePoints"), path, "restShapePoints", point_count
    )
    rest_normals = _validate_cable_point_array(deformable_read(prim, "restNormals"), path, "restNormals", point_count)
    primvar = UsdGeom.PrimvarsAPI(prim).GetPrimvar("normals")
    if primvar.HasValue():
        normals = primvar.ComputeFlattened()
        interpolation = primvar.GetInterpolation()
    else:
        normals = curves.GetNormalsAttr().Get()
        interpolation = curves.GetNormalsInterpolation()
    if normals is not None and interpolation not in (UsdGeom.Tokens.vertex, UsdGeom.Tokens.varying):
        warnings.warn(
            f"{path}: normals interpolation '{interpolation}' is not per-point (vertex/varying); ignoring normals.",
            NewtonWarning,
            stacklevel=2,
        )
        normals = None
    normals = _validate_cable_point_array(normals, path, "normals", point_count)
    return normals, rest_points, rest_normals


def _cable_frames_from_normals(positions, normals, world_mat, path: str, name: str, *, reject_curve: bool = True):
    """Build frames, preserving per-segment initial fallbacks or rejecting bad rest directors."""
    if normals is None:
        return None
    # Material directors follow the linear map, not the surface-normal inverse transpose.
    transformed = [wp.transform_vector(world_mat, wp.vec3(*normal)) for normal in normals[: len(positions) - 1]]
    for i, normal in enumerate(transformed):
        tangent = wp.normalize(positions[i + 1] - positions[i])
        perpendicular = normal - wp.dot(normal, tangent) * tangent
        normal_length = float(wp.length(normal))
        perpendicular_length = float(wp.length(perpendicular))
        if (
            not math.isfinite(normal_length)
            or not math.isfinite(perpendicular_length)
            or perpendicular_length <= 1.0e-8
        ):
            if reject_curve:
                warnings.warn(
                    f"{path}: {name} cannot define a rest frame at segment {i} "
                    "(non-finite, zero, or tangent-parallel normal); using fallback frames for this curve.",
                    NewtonWarning,
                    stacklevel=2,
                )
                return None
            # Initial normals historically fall back per segment. Keep all other authored frames.
            transformed[i] = wp.vec3(0.0)
    return _cable_segment_quaternions(positions, transformed)


def _cable_rest_geometry(positions, rest_points, normals, rest_normals, world_mat, path: str, *, closed: bool):
    """Resolve optional rest data; None reuses the initial geometry or native frame transport."""
    rest_positions = rest_lengths = None
    if rest_points is not None:
        candidate = _bake_world_points(rest_points, world_mat)
        if closed:
            candidate = [*candidate, candidate[0]]
        lengths = [float(wp.length(b - a)) for a, b in pairwise(candidate)]
        if any(not math.isfinite(length) or length <= 1.0e-8 for length in lengths):
            warnings.warn(
                f"{path}: restShapePoints has a non-finite or zero-length segment; "
                "ignoring rest shape and using the initial points.",
                NewtonWarning,
                stacklevel=2,
            )
        else:
            rest_positions = candidate
            rest_lengths = lengths
    if rest_positions is None and rest_normals is None:
        return None, None, None
    frame_positions = positions if rest_positions is None else rest_positions
    rest_frames = _cable_frames_from_normals(frame_positions, rest_normals, world_mat, path, "restNormals")
    if rest_frames is None:
        # USD falls back to the initial normal values, interpreted against the rest tangents.
        rest_frames = _cable_frames_from_normals(frame_positions, normals, world_mat, path, "normals")
    return rest_positions, rest_frames, rest_lengths


def _join_cable_rest_points(
    node_count: int, edges: list[tuple[int, int]], rest_vectors: list[wp.vec3]
) -> list[wp.vec3]:
    """Join rest edge vectors in a connected, acyclic cable graph.

    Source curves can have separate rest origins. Starting from one shared origin
    preserves their segment lengths and directions at welded nodes.
    """
    neighbors: list[list[tuple[int, wp.vec3]]] = [[] for _ in range(node_count)]
    for (u, v), vector in zip(edges, rest_vectors, strict=True):
        neighbors[u].append((v, vector))
        neighbors[v].append((u, -vector))
    positions = [wp.vec3(0.0) for _ in range(node_count)]
    visited = {0}
    pending = [0]
    while pending:
        u = pending.pop()
        for v, vector in neighbors[u]:
            if v not in visited:
                positions[v] = positions[u] + vector
                visited.add(v)
                pending.append(v)
    return positions


def _warn_geometry_authored_newton_curve_damping_attrs(prim, path: str) -> None:
    """Warn for Newton curve damping attributes misplaced on curve geometry.

    Args:
        prim: Curve geometry prim to inspect.
        path: Prim path to use in diagnostics.
    """
    for name in _NEWTON_CURVE_DAMPING_ATTRS:
        attr = prim.GetAttribute(f"newton:{name}")
        if attr and attr.HasAuthoredValue():
            warnings.warn(
                f"{path}: deformable material attribute 'newton:{name}' is authored on the geometry; "
                "it belongs on the bound material (NewtonCurvesDeformableMaterialAPI) and is ignored.",
                NewtonWarning,
                stacklevel=2,
            )


def _has_legacy_curve_material(material: dict[str, float]) -> bool:
    """Whether attributes from the earlier AOUSD curve-material revision are authored."""
    return any(name in material for name in _LEGACY_CURVE_MATERIAL_ATTRS)


def _is_legacy_only_curve_material(material: dict[str, float]) -> bool:
    """Whether legacy attributes are authored without any current-revision attributes."""
    return _has_legacy_curve_material(material) and not any(
        name in material for name in _POST_RENAME_CURVE_MATERIAL_ATTRS
    )


def _warn_legacy_curve_material(path: str, material: dict[str, float] | None) -> None:
    """Warn when an earlier curve-material attribute is authored."""
    if material is not None and "curvesThickness" in material:
        warnings.warn(
            f"{path}: physics:curvesThickness on the curve material was removed from the AOUSD "
            "proposal and is deprecated; move diameter d to physics:thicknesses = [d] on the "
            "simulation geometry and set physics:thicknesses:elementType = 'constant'.",
            NewtonDeprecationWarning,
            stacklevel=2,
        )
    if material is not None and _has_legacy_curve_material(material):
        warnings.warn(
            f"{path}: unprefixed curve material attributes follow an earlier AOUSD proposal revision "
            f"and are deprecated; migrate physics:thickness to physics:thicknesses on the simulation "
            f"geometry with physics:thicknesses:elementType, and convert "
            f"all four resolved legacy modes, including the stretch-to-shear and bend-to-twist "
            f"fallbacks, to structural values before authoring physics:curves*Stiffness.",
            NewtonDeprecationWarning,
            stacklevel=2,
        )


def _cable_radius_from_material(material: dict[str, float] | None, linear_unit: float) -> float:
    """Resolve radius from an authored thickness, else the revision-appropriate assumed value.

    Removed material thickness attributes remain compatibility fallbacks; otherwise the proposal's
    one-millimeter diameter default applies in stage units.
    """
    if material is not None:
        for name in _CABLE_THICKNESS_ATTRS:
            if name in material:
                return 0.5 * material[name]
    return 0.5 * _AOUSD_DEFAULT_THICKNESS / linear_unit


def _resolve_cable_structural_stiffnesses(
    material: dict[str, float], radius: float, linear_unit: float
) -> tuple[float | None, float | None, float | None, float | None]:
    """Resolve material-level stretch, shear, bend, and twist structural stiffnesses.

    Per mode, an authored ``physics:curves*Stiffness`` wins, then the deprecated unprefixed
    modulus times its cross-section factor, then the AOUSD derivation from ``E`` and ``nu``.
    A material authoring *only* deprecated attributes keeps its former behavior instead: it
    converts what it authored, inherits shear from stretch and twist from bend, and leaves an
    unresolved mode ``None`` so that the rod-builder default stands.
    """
    area = math.pi * radius**2
    area_moment = 0.25 * math.pi * radius**4
    polar_moment = 0.5 * math.pi * radius**4

    if _is_legacy_only_curve_material(material):
        stretch = material.get("stretchStiffness")
        shear = material.get("shearStiffness")
        bend = material.get("bendStiffness")
        twist = material.get("twistStiffness")
        stretch = stretch * area if stretch is not None else None
        shear = shear * area if shear is not None else stretch
        bend = bend * area_moment if bend is not None else None
        twist = twist * polar_moment if twist is not None else bend
        return stretch, shear, bend, twist

    # Positions and radius use stage distance units. With the supported unit-mass stages, an SI
    # pressure is multiplied by meters-per-unit in stage units; an SI length is divided by it.
    youngs = material.get("youngsModulus", _AOUSD_DEFAULT_YOUNGS_MODULUS * linear_unit)
    poissons = material.get("poissonsRatio", _AOUSD_DEFAULT_POISSONS_RATIO)
    shear_modulus = youngs / (2.0 * (1.0 + poissons))

    def resolve(name: str, legacy_name: str, geometric_factor: float, modulus: float) -> float:
        # A deprecated modulus and the AOUSD derivation both scale the same cross-section factor.
        if name in material:
            return material[name]
        return material.get(legacy_name, modulus) * geometric_factor

    return (
        resolve("curvesStretchStiffness", "stretchStiffness", area, youngs),
        resolve(
            "curvesShearStiffness",
            "shearStiffness",
            area,
            _CIRCULAR_SECTION_TRANSVERSE_SHEAR_CORRECTION * shear_modulus,
        ),
        resolve("curvesBendStiffness", "bendStiffness", area_moment, youngs),
        resolve("curvesTwistStiffness", "twistStiffness", polar_moment, shear_modulus),
    )


def _resolve_cable_structural_dampings(
    material: dict[str, float],
) -> tuple[float | None, float | None, float | None, float | None]:
    """Resolve independently authored Newton stretch, shear, bend, and twist structural damping.

    Args:
        material: Validated curve-material values.
    """
    return tuple(material.get(name) for name in _NEWTON_CURVE_DAMPING_ATTRS)


def _apply_local_rod_material_gains(
    builder: ModelBuilder,
    bodies: list[int],
    joints: list[int],
    segment_rest_lengths: list[float],
    material: dict[str, float] | None,
    segment_radii: list[float],
    joint_radii: list[float],
    linear_unit: float,
) -> None:
    """Discretize cable structural stiffness and damping using each joint's dual rest length.

    A joint spans half of each adjacent segment, so its length is ``0.5 * (L_parent + L_child)``.
    ``segment_rest_lengths[i]`` is the rest length of the segment body ``bodies[i]``. A curve
    material resolves every current AOUSD stiffness independently. Newton damping is independently
    optional per mode, so an unauthored mode leaves the rod-builder default unchanged.

    Args:
        builder: Model builder containing the imported rod joints.
        bodies: Segment body indices corresponding to ``segment_rest_lengths``.
        joints: Rod joint indices to update.
        segment_rest_lengths: Rest length of each segment body.
        material: Validated curve-material values, or ``None`` when no supported material applies.
        segment_radii: Radius of each segment body in stage distance units.
        joint_radii: Radius sampled at each rod joint in stage distance units.
        linear_unit: Meters per stage distance unit.
    """
    if material is None:
        return

    body_rest_lengths = dict(zip(bodies, segment_rest_lengths, strict=True))
    structural_dampings = _resolve_cable_structural_dampings(material)
    if segment_radii and all(radius == segment_radii[0] for radius in segment_radii[1:]):
        uniform_segment_values = _resolve_cable_structural_stiffnesses(material, segment_radii[0], linear_unit)
        body_structural_values = dict.fromkeys(bodies, uniform_segment_values)
    else:
        body_structural_values = {
            body: _resolve_cable_structural_stiffnesses(material, radius, linear_unit)
            for body, radius in zip(bodies, segment_radii, strict=True)
        }
    uniform_joint_values = None
    if joint_radii and all(radius == joint_radii[0] for radius in joint_radii[1:]):
        uniform_joint_values = _resolve_cable_structural_stiffnesses(material, joint_radii[0], linear_unit)

    def series_stiffness(
        parent_value: float | None,
        child_value: float | None,
        parent_segment_length: float,
        child_segment_length: float,
    ) -> float | None:
        if parent_value is None or child_value is None:
            return None
        if parent_value == 0.0 or child_value == 0.0:
            return 0.0
        return 1.0 / (0.5 * parent_segment_length / parent_value + 0.5 * child_segment_length / child_value)

    for joint, joint_radius in zip(joints, joint_radii, strict=True):
        parent = builder.joint_parent[joint]
        child = builder.joint_child[joint]
        parent_length = body_rest_lengths[parent]
        child_length = body_rest_lengths[child]
        parent_values = body_structural_values[parent]
        child_values = body_structural_values[child]

        stretch = series_stiffness(parent_values[0], child_values[0], parent_length, child_length)
        shear = series_stiffness(parent_values[1], child_values[1], parent_length, child_length)
        joint_rest_length = 0.5 * (parent_length + child_length)
        joint_values = (
            uniform_joint_values
            if uniform_joint_values is not None
            else _resolve_cable_structural_stiffnesses(material, joint_radius, linear_unit)
        )
        bend = None if joint_values[2] is None else joint_values[2] / joint_rest_length
        twist = None if joint_values[3] is None else joint_values[3] / joint_rest_length
        stretch_damping, shear_damping, bend_damping, twist_damping = (
            None if damping is None else damping / joint_rest_length for damping in structural_dampings
        )

        builder._set_joint_rod_material_gains(
            joint,
            stretch_stiffness=stretch,
            stretch_damping=stretch_damping,
            shear_stiffness=shear,
            shear_damping=shear_damping,
            bend_stiffness=bend,
            bend_damping=bend_damping,
            twist_stiffness=twist,
            twist_damping=twist_damping,
        )


@dataclass(slots=True)
class _CableRodMaterial:
    coefficients: dict[str, Any]
    index: int | None = field(default=None, compare=False)


@dataclass(slots=True)
class _CableJointSettings:
    custom: dict[str, Any]
    material: _CableRodMaterial | None

    def validate_binding(self, builder: ModelBuilder, path: str) -> None:
        """Validate the effective joint values before adding the cable that will use them."""
        if self.material is None:
            return
        coefficients = self.material.coefficients
        builder._validate_rod_material_namespace(bound_coefficients=coefficients)
        legacy_keys = ("vbd:dahl_eps_max", "vbd:dahl_tau")
        if not all(key in builder.custom_attributes for key in legacy_keys):
            return
        shared = False
        for key in ("dahl_max_persistent_curvature", "dahl_transition_curvature"):
            spec = builder.custom_attributes.get(f"rod:{key}")
            shared |= bool(coefficients.get(key, spec.default if spec else 0.0))
        for key in legacy_keys:
            value = float(self.custom.get(key, builder.custom_attributes[key].default))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{path}: '{key}' must be finite and nonnegative")
            if shared and value:
                raise ValueError(f"{path}: '{key}' conflicts with the Dahl coefficients of its bound material")

    def material_metadata(self, curve_material: dict[str, float] | None) -> dict[str, float | tuple[float, ...]]:
        """Return this curve's authored material values by USD property name, without the namespace."""
        metadata: dict[str, float | tuple[float, ...]] = dict(curve_material or {})
        if self.material is not None:
            for key, value in self.material.coefficients.items():
                name = ROD_MATERIAL_ATTRIBUTES[key].removeprefix("newton:")
                metadata[name] = tuple(value) if isinstance(value, wp.vec4) else value
        return metadata

    def apply(
        self, ctx: _DeformableImportContext, bodies: list[int], joints: list[int], segment_rest_lengths: list[float]
    ) -> None:
        if not joints:
            return
        if self.material is not None:
            if self.material.index is None:
                self.material.index = ctx.builder.add_rod_material(**self.material.coefficients)
            ctx.builder._bind_rod_material(self.material.index, bodies, joints, segment_rest_lengths)
        if self.custom:
            for joint in joints:
                ctx.builder._process_custom_attributes(joint, self.custom, Model.AttributeFrequency.JOINT)  # pyright: ignore[reportPrivateUsage]


def _read_rod_material(material: Usd.Prim) -> _CableRodMaterial | None:
    """Read authored default-time coefficients once per bound material."""
    from pxr import Sdf, Usd

    apis = usd.get_applied_api_schemas(material)
    if "NewtonCurvesDeformableMaterialAPI" not in apis:
        return None
    values = {}
    for key, name in ROD_MATERIAL_ATTRIBUTES.items():
        prop = material.GetAttribute(name)
        # Schema fallbacks, blocked properties, and time samples alone do not select a material.
        if not prop or prop.GetResolveInfo(Usd.TimeCode.Default()).GetSource() != Usd.ResolveInfoSourceDefault:
            continue
        if "PhysicsCurvesDeformableMaterialAPI" not in apis:
            logger.warning(
                "%s: ignoring rod material coefficients. Apply PhysicsCurvesDeformableMaterialAPI.", material.GetPath()
            )
            return None
        # GetTypeName() can report the schema's type even when a contributing layer authored a different one.
        authored = next(
            spec for spec in prop.GetPropertyStack() if isinstance(spec, Sdf.AttributeSpec) and spec.HasDefaultValue()
        )
        scalar = key.startswith("dahl_")
        expected = Sdf.ValueTypeNames.Float if scalar else Sdf.ValueTypeNames.Float4
        # As for the stiffness and damping of the same material, an invalid value counts as unauthored.
        if authored.typeName != expected:
            logger.warning(
                "%s: invalid %s (expected %s, got %s); treating it as unauthored.",
                material.GetPath(),
                name,
                expected,
                authored.typeName,
            )
            continue
        if (value := prop.Get()) is None:
            continue
        try:
            values[key] = _normalize_rod_material_value(key, value)
        except ValueError:
            logger.warning(
                "%s: invalid %s %s (expected %s); treating it as unauthored.",
                material.GetPath(),
                name,
                value,
                "a finite value >= 0" if scalar else "four finite values >= 0",
            )
    if not values:
        return None
    try:
        _validate_rod_relaxation_branches(values, ROD_MATERIAL_ATTRIBUTES)
    except ValueError as error:
        raise ValueError(f"{material.GetPath()}: {error}") from error
    return _CableRodMaterial(values)


def _read_cable_joint_settings(ctx: _DeformableImportContext, prim: Usd.Prim) -> _CableJointSettings:
    """Read joint overrides from the curve and rod coefficients from its bound physics material."""
    # Wildcard readers require actual joint prims.
    curve_specs = [
        spec
        for spec in ctx.builder.get_custom_attributes_by_frequency([Model.AttributeFrequency.JOINT])
        if spec.usd_attribute_name != "*"
    ]
    custom = usd.get_custom_attribute_values(prim, curve_specs, context={"builder": ctx.builder})
    for name in ROD_MATERIAL_ATTRIBUTES.values():
        if (prop := prim.GetAttribute(name)) and prop.HasAuthoredValue():
            logger.warning(
                "%s: rod material property '%s' is ignored. Author it on the bound physics material.",
                prim.GetPath(),
                name,
            )
    bound = usd._find_physics_material_prim(prim)
    if bound is None:
        return _CableJointSettings(custom, None)
    path = str(bound.GetPath())
    if path not in ctx.rod_materials:
        ctx.rod_materials[path] = _read_rod_material(bound)
    return _CableJointSettings(custom, ctx.rod_materials[path])


def _cable_attribute_values_equal(left: Any, right: Any) -> bool:
    # NumPy compares Warp boolean objects by identity unless their scalar values are unwrapped.
    return np.array_equal(getattr(left, "value", left), getattr(right, "value", right))


def _read_cable_articulation_root(
    ctx: _DeformableImportContext,
    prim,
    point_count: int,
    closed: bool,
    target_path: str,
    parent_articulation_bodies: set[int],
) -> _CableArticulationRoot | None:
    """Return an attachment that can connect the cable articulation to its parent.

    The supported case is a hard attachment from a cable endpoint to the world or a
    transform. A rigid-body target must belong to the articulation whose joints will immediately
    precede the cable joints, because articulation joints occupy contiguous ranges.
    """
    deformable_read = ctx.deformable_read
    cable_point = _read_cable_attachment_endpoint(prim, deformable_read, point_count, closed)
    if cable_point is None:
        return None
    target_points = _attachment_vec3_list(deformable_read(prim, "coords1"))

    target_point = target_points[0] if target_points else wp.vec3(0.0, 0.0, 0.0)
    target = _resolve_attachment_target(ctx, target_path, target_point)
    if target is None:
        return None
    parent_body, parent_anchor = target
    if parent_body >= 0 and parent_body not in parent_articulation_bodies:
        return None
    return _CableArticulationRoot(str(prim.GetPath()), cable_point, parent_body, parent_anchor)


def _deformable_prepare_cable_topology(
    ctx: _DeformableImportContext,
) -> tuple[set[str], set[str], dict[str, _CableArticulationRoot]]:
    """Prepare cable connectivity that must be known before creating cable joints.

    Hard attachments between coincident cable points become shared nodes in one rod graph. For an
    open cable with one hard attachment at an endpoint, that attachment connects the cable
    articulation to the world or a rigid body. Other attachments remain separate constraints.

    Returns the cable paths built as shared rod graphs, the attachment paths represented by those
    graphs, and the parent attachment for each remaining cable that can join an articulation.

    A welded graph uses the first curve's stiffness and damping material as representative
    (heterogeneous gains warn), while density and simulation-geometry thickness stay local to each
    segment. Each joint's gains are discretized using its own two adjacent rest lengths, taken per
    curve from ``restShapePoints`` when authored. Each curve's authored material is still reported
    in ``path_cable_attrs``.
    """
    from pxr import UsdGeom

    from ..usd import utils as usd  # noqa: PLC0415

    builder = ctx.builder
    root_prim = ctx.root_prim
    ignore_paths = ctx.ignore_paths
    incoming_world_xform = ctx.incoming_world_xform
    linear_unit = ctx.linear_unit
    verbose = ctx.verbose
    deformable_read = ctx.deformable_read
    get_prim_world_mat = ctx.get_prim_world_mat
    path_cable_map = ctx.path_cable_map
    path_cable_attrs = ctx.path_cable_attrs
    path_cable_segments = ctx.path_cable_segments
    path_cable_point_anchors = ctx.path_cable_point_anchors

    cables_in_shared_graphs: set[str] = set()
    attachments_in_shared_graphs: set[str] = set()
    cable_articulation_roots: dict[str, _CableArticulationRoot] = {}
    if not (root_prim and root_prim.IsValid()):
        return cables_in_shared_graphs, attachments_in_shared_graphs, cable_articulation_roots

    # Collect single-curve curve deformables eligible for graph welding. Junctions reference a
    # whole BasisCurves prim (not an individual curve within it), so a multi-curve prim is left
    # to the per-curve pass.
    curve_recs: dict[str, _CurveDeformableRecord] = {}
    for prim in ctx.prims.cables:
        path = str(prim.GetPath())
        if path in path_cable_map:
            continue
        if _is_ignored_path(path, ignore_paths):
            continue
        # Disabled/kinematic curves must not be welded into a graph; the per-curve pass warns.
        if _deformable_body_skip_reason(prim, deformable_read) is not None:
            continue
        # A non-owner curve under a governed deformable body is skipped by the per-curve pass
        # (which warns); it must not silently join a welded graph either.
        if _skip_for_deformable_body_owner(ctx, prim, path, warn=False):
            continue
        curves = UsdGeom.BasisCurves(prim)
        if curves.GetTypeAttr().Get() != UsdGeom.Tokens.linear:
            continue
        topo = _read_validated_curve_topology(curves, path, warn=False)
        if topo is None:
            continue
        pts, vcounts = topo
        if len(vcounts) != 1 or vcounts[0] < 3:
            continue
        wmat = get_prim_world_mat(prim, None, incoming_world_xform)
        # Apply the full world affine so non-uniform scale, shear, and reflections are exact.
        positions = _bake_world_points(pts, wmat)
        if any(not math.isfinite(float(component)) for point in positions for component in point):
            continue  # The per-curve pass warns and skips invalid source geometry.
        mat = usd._get_curve_deformable_material(prim, deformable_read)
        radius = _cable_radius_from_material(mat, linear_unit)
        closed = curves.GetWrapAttr().Get() == UsdGeom.Tokens.periodic
        segment_count = len(pts) if closed else len(pts) - 1
        thicknesses = _read_deformable_element_array(
            prim,
            "thicknesses",
            {"constant": 1, "curve": 1, "segment": segment_count, "point": len(pts)},
            deformable_read,
        )
        segment_thicknesses, point_thicknesses = _curve_thickness_samples(thicknesses, [len(pts)], closed, 2.0 * radius)
        segment_radii = [0.5 * thickness for thickness in segment_thicknesses]
        density = _resolve_deformable_density(
            prim,
            None if mat is None else mat.get("density"),
            deformable_read,
            linear_unit,
            read_base_material=mat is None,
        )
        curve_recs[path] = _CurveDeformableRecord(
            prim=prim,
            positions=positions,
            closed=closed,
            material=mat,
            segment_radii=segment_radii,
            point_radii=[0.5 * thickness for thickness in point_thicknesses],
            density=density,
            thicknesses=thicknesses,
        )

    if not curve_recs:
        return cables_in_shared_graphs, attachments_in_shared_graphs, cable_articulation_roots

    bodies_in_latest_articulation: set[int] = set()
    if builder.articulation_count:
        articulation = builder.articulation_count - 1
        for joint in range(builder.articulation_start[articulation], builder.articulation_end[articulation]):
            bodies_in_latest_articulation.add(builder.joint_child[joint])
            if builder.joint_parent[joint] >= 0:
                bodies_in_latest_articulation.add(builder.joint_parent[joint])

    # Union-find over curve prim paths; record the per-attachment welded point pairs.
    curve_sets = _UnionFind(curve_recs)

    welds: list[tuple[str, int, str, int]] = []
    weld_attachments: list[tuple[str, str]] = []  # (src0 curve path, attachment prim path)
    attachments_per_cable: dict[str, int] = {}
    articulation_root_candidates: dict[str, _CableArticulationRoot] = {}
    for prim in ctx.prims.attachments:
        attachment_path = str(prim.GetPath())
        if _is_ignored_path(attachment_path, ignore_paths):
            continue
        s0 = prim.GetRelationship("physics:src0").GetTargets()
        s1 = prim.GetRelationship("physics:src1").GetTargets()
        if not s0:
            continue
        src0 = str(s0[0])
        src1 = str(s1[0]) if s1 else ""
        enabled = deformable_read(prim, "attachmentEnabled")
        if enabled is not None and not bool(enabled):
            continue
        if src0 in curve_recs:
            attachments_per_cable[src0] = attachments_per_cable.get(src0, 0) + 1
            articulation_root = _read_cable_articulation_root(
                ctx,
                prim,
                len(curve_recs[src0].positions),
                curve_recs[src0].closed,
                src1,
                bodies_in_latest_articulation,
            )
            if articulation_root is not None:
                articulation_root_candidates[src0] = articulation_root
        if src1 in curve_recs and src1 != src0:
            attachments_per_cable[src1] = attachments_per_cable.get(src1, 0) + 1
        if src0 not in curve_recs or src1 not in curve_recs or src0 == src1:
            continue
        if str(deformable_read(prim, "type0") or "") != "point" or str(deformable_read(prim, "type1") or "") != "point":
            continue
        idx0 = [int(i) for i in (deformable_read(prim, "indices0") or [])]
        idx1 = [int(i) for i in (deformable_read(prim, "indices1") or [])]
        if not _validate_attachment_index_pairs(
            idx0, len(curve_recs[src0].positions), idx1, len(curve_recs[src1].positions), str(prim.GetPath())
        ):
            continue  # malformed junction: leave both curves to the per-curve pass
        # Welding replaces the attachment constraint with shared topology, which is only
        # equivalent for a hard (unauthored / infinite stiffness) attachment whose sites
        # already occupy the same point. A compliant or non-coincident junction is left to
        # the attachment post-pass, which preserves it in path_attachment_attrs as
        # unsupported instead of silently snapping the geometry together.
        stiffness_val = deformable_read(prim, "stiffness")
        damping_val = deformable_read(prim, "damping")
        stiffness, damping = usd._resolve_attachment_gains(prim, stiffness_val, damping_val)
        # Invalid gains must reach the attachment pass instead of being consumed as topology.
        # That pass records one detailed warning and preserves the authored metadata.
        if (
            stiffness is None
            or damping is None
            or math.isnan(stiffness)
            or stiffness < 0.0
            or not (math.isfinite(damping) and damping >= 0.0)
        ):
            continue
        # Hard means the proposal's +inf stiffness sentinel exactly; NaN, -inf, or finite
        # values (compliant or nonconforming) must not weld curves into shared topology.
        # Valid damping does not affect hardness: it only applies when the constraint is not hard.
        hard = stiffness == math.inf
        if not hard:
            warnings.warn(
                f"{prim.GetPath()}: curve-to-curve attachment does not author a hard "
                f"(+inf stiffness) constraint; not welded.",
                NewtonWarning,
                stacklevel=2,
            )
            continue
        # A tenth of the thinner attached point's radius: welding then moves geometry by well
        # under the junction bodies' own overlap, so the weld is equivalent to the authored
        # constraint even when thickness varies along either cable.
        if any(
            float(wp.length(curve_recs[src0].positions[a] - curve_recs[src1].positions[b]))
            > 0.1 * min(curve_recs[src0].point_radii[a], curve_recs[src1].point_radii[b])
            for a, b in zip(idx0, idx1, strict=True)
        ):
            warnings.warn(
                f"{prim.GetPath()}: curve-to-curve attachment sites are not coincident; not welded "
                f"(welding would move the authored geometry).",
                NewtonWarning,
                stacklevel=2,
            )
            continue
        curve_sets.union(src0, src1)
        for a, b in zip(idx0, idx1, strict=True):
            welds.append((src0, a, src1, b))
        # Consumed only after the component actually builds (below): a failed graph falls back
        # to the per-curve pass, and its junction must reach the attachment pass so the authored
        # constraint is preserved instead of silently dropped.
        weld_attachments.append((src0, attachment_path))

    components: dict[str, list[str]] = {}
    for p in curve_recs:
        components.setdefault(curve_sets.find(p), []).append(p)
    welds_by_comp: dict[str, list[tuple[str, int, str, int]]] = {}
    for w in welds:
        welds_by_comp.setdefault(curve_sets.find(w[0]), []).append(w)
    attachments_by_comp: dict[str, set[str]] = {}
    for src0, att_path in weld_attachments:
        attachments_by_comp.setdefault(curve_sets.find(src0), set()).add(att_path)

    def _build_graph_component(cid, comp_paths, comp_welds) -> bool:
        # Merge welded control points into shared graph nodes (union-find over (path, index)).
        nodes = _UnionFind((key, i) for key in comp_paths for i in range(len(curve_recs[key].positions)))
        for s0, i0, s1, i1 in comp_welds:
            nodes.union((s0, i0), (s1, i1))

        node_positions: list[wp.vec3] = []
        node_id: dict[tuple[str, int], int] = {}

        def global_node(local: tuple[str, int]) -> int:
            root = nodes.find(local)
            if root not in node_id:
                node_id[root] = len(node_positions)
                rk, ri = root
                node_positions.append(curve_recs[rk].positions[ri])
            return node_id[root]

        edges: list[tuple[int, int]] = []
        edge_owner: list[tuple[str, int]] = []  # (curve path, local segment index)
        for key in comp_paths:
            rec = curve_recs[key]
            n = len(rec.positions)
            local_edges = [(i, i + 1) for i in range(n - 1)]
            if rec.closed:
                local_edges.append((n - 1, 0))
            for seg, (u, v) in enumerate(local_edges):
                gu, gv = global_node((key, u)), global_node((key, v))
                if gu == gv:
                    # Welding merged both endpoints of an authored segment into one node.
                    # Dropping the segment would silently import different topology than
                    # authored (and desynchronize the segment/attachment mappings); reject
                    # the weld instead so the curves import individually and the junction
                    # reaches the attachment pass, mirroring the cycle rejection below.
                    warnings.warn(
                        f"cable graph '{cid}': welding collapses segment {seg} of '{key}' (both "
                        f"endpoints merge into one node); skipping the weld so its curves import "
                        f"individually.",
                        NewtonWarning,
                        stacklevel=2,
                    )
                    return False
                edges.append((gu, gv))
                edge_owner.append((key, seg))

        if len(node_positions) < 2 or not edges:
            return False
        node_radius_samples: list[list[float]] = [[] for _ in node_positions]
        for key in comp_paths:
            for point, point_radius in enumerate(curve_recs[key].point_radii):
                node_radius_samples[global_node((key, point))].append(point_radius)
        node_radii = [sum(samples) / len(samples) for samples in node_radius_samples]

        # A connected component with as many edges as merged nodes contains a cycle (e.g. a
        # welded periodic curve). Wrapped rod graph assembly builds a spanning tree and cannot close the
        # loop, which would silently change the authored topology; reject the weld instead so
        # the curves import individually (a periodic curve keeps its loop-closing joint) and
        # the junction reaches the attachment pass.
        if len(edges) >= len(node_positions):
            warnings.warn(
                f"cable graph '{cid}': the welded component contains a cycle, which a rod graph "
                f"cannot close; skipping the weld so its curves import individually.",
                NewtonWarning,
                stacklevel=2,
            )
            return False

        # A welded graph would abort during assembly on a degenerate (near-zero-length) edge from
        # duplicate or collapsed points. Reject the component with a warning instead, leaving its curves
        # to the per-curve pass (which warns and skips any individually-degenerate curve).
        edge_lengths = [float(wp.length(node_positions[v] - node_positions[u])) for u, v in edges]
        if any(not math.isfinite(length) or length <= 1.0e-8 for length in edge_lengths):
            warnings.warn(
                f"cable graph '{cid}': a welded curve has a non-finite or zero-length segment (duplicate or collapsed "
                f"points); skipping the welded component so its curves import individually.",
                NewtonWarning,
                stacklevel=2,
            )
            return False

        frames_by_curve = {}
        rest_vectors = []
        material_edge_lengths = []
        has_rest_points = False
        for key in comp_paths:
            rec = curve_recs[key]
            count = len(rec.positions)
            curves = UsdGeom.BasisCurves(rec.prim)
            normals, rest_points, rest_normals = _read_cable_shape_arrays(curves, key, count, deformable_read)
            wmat = get_prim_world_mat(rec.prim, None, incoming_world_xform)
            # Near-coincident welds can move endpoints; frames must follow the merged tangents.
            merged_positions = [node_positions[global_node((key, point))] for point in range(count)]
            initial_frames = _cable_frames_from_normals(
                merged_positions, normals, wmat, key, "normals", reject_curve=False
            )
            rest_positions, rest_frames, rest_lengths = _cable_rest_geometry(
                merged_positions, rest_points, normals, rest_normals, wmat, key, closed=False
            )
            frames_by_curve[key] = (initial_frames, rest_frames)
            edge_start = len(material_edge_lengths)
            material_edge_lengths.extend(
                edge_lengths[edge_start : edge_start + count - 1] if rest_lengths is None else rest_lengths
            )
            has_rest_points |= rest_positions is not None
            if rest_positions is None:
                rest_positions = merged_positions
            rest_vectors.extend(b - a for a, b in pairwise(rest_positions))

        rest_node_positions = (
            _join_cable_rest_points(len(node_positions), edges, rest_vectors) if has_rest_points else None
        )

        rep = curve_recs[comp_paths[0]]
        contact_properties = {p: _resolve_cable_contact(ctx, curve_recs[p].prim) for p in comp_paths}
        for key in comp_paths:
            rec = curve_recs[key]
            _warn_geometry_authored_material_attrs(rec.prim, key, "PhysicsCurvesDeformableMaterialAPI", deformable_read)
            _warn_geometry_authored_newton_curve_damping_attrs(rec.prim, key)
            _warn_legacy_curve_material(key, rec.material)
        # A welded graph flattens stiffness, damping, and contact properties to one representative
        # material. Density and geometry thickness remain per segment.
        if len(comp_paths) > 1:
            sigs = {
                (
                    frozenset(contact_properties[p].items()),
                    curve_recs[p].material is not None,
                    frozenset(
                        (name, value) for name, value in (curve_recs[p].material or {}).items() if name != "density"
                    ),
                )
                for p in comp_paths
            }
            if len(sigs) > 1:
                warnings.warn(
                    f"cable graph '{cid}': welded curves have differing stiffness/damping/contact properties; using "
                    f"'{comp_paths[0]}' as the representative material for the whole component. "
                    "Density remains local to each curve.",
                    NewtonWarning,
                    stacklevel=2,
                )
        radius = rep.segment_radii[0]
        mat = rep.material
        # One rod graph has one shape config, so collision is resolved per component:
        # any collision-enabled member curve makes the whole graph collide.
        collision_states = {p: _deformable_collision_enabled(curve_recs[p].prim, ctx.ignore_paths) for p in comp_paths}
        for p, (_enabled, approximated_from) in collision_states.items():
            _warn_collision_approximated(p, approximated_from)
        collision_enabled = any(enabled for enabled, _src in collision_states.values())
        if collision_enabled and not all(enabled for enabled, _src in collision_states.values()):
            warnings.warn(
                f"cable graph '{cid}': welded cables mix collision-enabled and collision-disabled "
                f"curves; the whole graph collides.",
                NewtonWarning,
                stacklevel=2,
            )
        # The curve schema defines a solid circular section, whatever the builder default.
        # Segment masses are resolved per source curve by _apply_cable_masses below.
        cfg = replace(
            builder.default_shape_cfg,
            **contact_properties[comp_paths[0]],
            density=0.0,
            is_solid=True,
            has_shape_collision=collision_enabled,
            has_particle_collision=collision_enabled,
        )
        # Record the whole graph through the native path; source-curve lookup stays
        # in the per-prim import maps below.
        rod = Rod(node_positions, edges=edges, radius=radius, rest_points=rest_node_positions)
        rest_quaternions = [] if any(rest_frames is not None for _, rest_frames in frames_by_curve.values()) else None
        for edge_index, ((u, v), (key, segment)) in enumerate(zip(edges, edge_owner, strict=True)):
            frames, rest_frames = frames_by_curve[key]
            if frames is not None:
                rod.quaternions[edge_index] = list(frames[segment])
            if rest_quaternions is None:
                continue
            if rest_frames is not None:
                rest_quaternions.append(rest_frames[segment])
            else:
                rest_quaternions.append(
                    builder._transport_rod_frame(
                        "USD cable graph",
                        f"{key}: segment {segment}",
                        rod.quaternions[edge_index],
                        wp.normalize(node_positions[v] - node_positions[u]),
                        wp.normalize(rest_vectors[edge_index]),
                    )
                )
        rod.rest_quaternions = rest_quaternions
        # Convert member attributes before adding topology so a rejected value leaves no partial graph.
        settings = [_read_cable_joint_settings(ctx, curve_recs[p].prim) for p in comp_paths]
        reference = settings[0]
        reference.validate_binding(builder, comp_paths[0])
        body_ids, graph_joint_ids = builder.add_rod(
            rod=rod,
            cfg=cfg,
            label=cid,
            wrap_in_articulation=True,
        )
        point_sources = [[] for _ in node_positions]
        for key in comp_paths:
            for point in range(len(curve_recs[key].positions)):
                point_sources[global_node((key, point))].append((key, point))
        _record_cable_visual_bind_poses(ctx, rod, body_ids, point_sources)
        # Any member disabling self-collision disables it for the shared articulation.
        authored_self_collisions = {
            value for p in comp_paths if (value := _authored_cable_self_collision(ctx, curve_recs[p].prim)) is not None
        }
        if len(authored_self_collisions) > 1:
            logger.warning(
                "cable graph '%s': welded curves author differing self-collision settings; "
                "self-collision is disabled for the whole graph.",
                cid,
            )
        if authored_self_collisions:
            ctx.articulation_has_self_collision[builder.articulation_count - 1] = all(authored_self_collisions)
        edge_radii = [curve_recs[key].segment_radii[segment] for key, segment in edge_owner]
        body_radii = dict(zip(body_ids, edge_radii, strict=True))
        for body, edge_radius in zip(body_ids, edge_radii, strict=True):
            _set_cable_body_radius(builder, body, edge_radius)
        body_nodes = dict(zip(body_ids, edges, strict=True))
        graph_joint_radii = []
        for joint in graph_joint_ids:
            parent = builder.joint_parent[joint]
            child = builder.joint_child[joint]
            shared_nodes = set(body_nodes[parent]).intersection(body_nodes[child])
            if len(shared_nodes) == 1:
                graph_joint_radii.append(node_radii[shared_nodes.pop()])
            else:
                graph_joint_radii.append(0.5 * (body_radii[parent] + body_radii[child]))
        _apply_local_rod_material_gains(
            builder,
            body_ids,
            graph_joint_ids,
            material_edge_lengths,
            mat,
            edge_radii,
            graph_joint_radii,
            linear_unit,
        )
        # Curve-authored joint custom attributes follow the representative curve, as the material does.
        if any(
            other.material != reference.material
            or other.custom.keys() != reference.custom.keys()
            or any(
                not _cable_attribute_values_equal(value, reference.custom[name]) for name, value in other.custom.items()
            )
            for other in settings[1:]
        ):
            logger.warning(
                "cable graph '%s': welded curves author differing rod material or joint custom attributes; using "
                "'%s' for the whole component.",
                cid,
                comp_paths[0],
            )
        reference.apply(ctx, body_ids, graph_joint_ids, material_edge_lengths)

        # Partition graph bodies back to their owning curve, and rebuild the per-prim anchor
        # maps the curve-to-xform attachment pass reads (point index / segment index -> body).
        per_prim_segments: dict[str, dict[int, tuple[int, float]]] = {}
        per_prim_bodies: dict[str, list[int]] = {}
        for ge, (key, seg) in enumerate(edge_owner):
            length = material_edge_lengths[ge]
            per_prim_segments.setdefault(key, {})[seg] = (body_ids[ge], length)
            per_prim_bodies.setdefault(key, []).append(body_ids[ge])

        for key, joint_settings in zip(comp_paths, settings, strict=True):
            rec = curve_recs[key]
            n = len(rec.positions)
            segs = per_prim_segments.get(key, {})
            anchors: dict[int, list[tuple[int, wp.vec3]]] = {}
            for pi in range(n):
                if rec.closed:
                    incident = (((pi - 1) % n, "end"), (pi % n, "start"))
                elif pi == 0:
                    incident = ((0, "start"),)
                elif pi == n - 1:
                    incident = ((n - 2, "end"),)
                else:
                    incident = ((pi - 1, "end"), (pi, "start"))
                for seg, role in incident:
                    if seg in segs:
                        body, length = segs[seg]
                        z = -0.5 * length if role == "start" else 0.5 * length
                        anchors.setdefault(pi, []).append((body, wp.vec3(0.0, 0.0, z)))
            path_cable_point_anchors[key] = anchors
            path_cable_segments[key] = segs
            # The articulation belongs to the complete graph, not to any one source curve.
            path_cable_map[key] = (per_prim_bodies.get(key, []), [])
            path_cable_attrs[key] = {
                "material": joint_settings.material_metadata(rec.material),
                "resolved_density": rec.density,
                "closed": rec.closed,
                "graph_component": cid,
            }
            key_bodies = per_prim_bodies.get(key, [])
            segment_count = n if rec.closed else n - 1
            run = _CableMassRun(
                curve_index=0,
                point_offset=0,
                point_count=n,
                segment_offset=0,
                body_ids=tuple(key_bodies),
                element_volumes=tuple(
                    math.pi * rec.segment_radii[index] ** 2 * segs[index][1] for index in range(segment_count)
                ),
                closed=rec.closed,
            )
            authored_masses = _apply_cable_masses(
                builder,
                rec.prim,
                [run],
                deformable_read,
                n,
                1,
                segment_count,
                rec.density,
            )
            if rec.thicknesses is not None or authored_masses is not None:
                path_cable_attrs[key]["simulation"] = {}
                if rec.thicknesses is not None:
                    path_cable_attrs[key]["simulation"]["thicknesses"] = {
                        "values": list(rec.thicknesses.values),
                        "element_type": rec.thicknesses.element_type,
                    }
                if authored_masses is not None:
                    path_cable_attrs[key]["simulation"]["masses"] = {
                        "values": list(authored_masses.values),
                        "element_type": authored_masses.element_type,
                        "legacy_implicit_type": authored_masses.legacy_implicit_type,
                    }
            cables_in_shared_graphs.add(key)
        if verbose:
            logger.info("Added cable graph %s with %s segments across %s curves.", cid, len(body_ids), len(comp_paths))
        return True

    for cid, comp_curves in components.items():
        comp_paths = sorted(comp_curves)
        comp_welds = welds_by_comp.get(cid, [])
        if len(comp_paths) == 1 and not comp_welds:
            continue  # plain single curve: leave it to the per-curve pass
        if _build_graph_component(cid, comp_paths, comp_welds):
            attachments_in_shared_graphs.update(attachments_by_comp.get(cid, ()))

    cable_articulation_roots = {
        path: articulation_root
        for path, articulation_root in articulation_root_candidates.items()
        if attachments_per_cable.get(path) == 1 and path not in cables_in_shared_graphs
    }
    return cables_in_shared_graphs, attachments_in_shared_graphs, cable_articulation_roots


def _deformable_import_cable(
    ctx: _DeformableImportContext,
    cables_in_shared_graphs: set[str],
    cable_articulation_roots: dict[str, _CableArticulationRoot],
    cable_prims: list | None = None,
) -> None:
    """Import single-curve cable deformables (linear ``GeomBasisCurves`` -> rod via ``add_rod``).

    Curves already built as a rod graph are skipped. Each remaining cable is placed in an
    articulation. A physical attachment at either endpoint provides the root joint when
    possible; otherwise the cable receives a free joint to the world. ``cable_prims`` limits
    the pass when attached cables must be created directly after their rigid articulation.
    """
    from pxr import UsdGeom

    from ..usd import utils as usd  # noqa: PLC0415

    builder = ctx.builder
    root_prim = ctx.root_prim
    ignore_paths = ctx.ignore_paths
    incoming_world_xform = ctx.incoming_world_xform
    linear_unit = ctx.linear_unit
    verbose = ctx.verbose
    deformable_read = ctx.deformable_read
    get_prim_world_mat = ctx.get_prim_world_mat
    path_cable_map = ctx.path_cable_map
    path_cable_attrs = ctx.path_cable_attrs
    path_cable_segments = ctx.path_cable_segments
    path_cable_point_anchors = ctx.path_cable_point_anchors
    path_attachment_map = ctx.path_attachment_map

    if not (root_prim and root_prim.IsValid()):
        return

    def cable_import_priority(prim) -> int:
        articulation_root = cable_articulation_roots.get(str(prim.GetPath()))
        if articulation_root is None:
            return 2
        if articulation_root.parent_body >= 0:
            return 0
        return 1

    # A rigid-target cable extends the current articulation. Create it before a world-target cable
    # starts a new articulation.
    cable_prims = sorted(ctx.prims.cables if cable_prims is None else cable_prims, key=cable_import_priority)
    for prim in cable_prims:
        path = str(prim.GetPath())
        if path in path_cable_map:
            continue
        if path in cables_in_shared_graphs:
            continue  # already built as part of a welded rod graph
        if _is_ignored_path(path, ignore_paths):
            continue
        skip_reason = _deformable_body_skip_reason(prim, deformable_read)
        if skip_reason is not None:
            warnings.warn(f"{path}: {skip_reason}; skipping cable import.", NewtonWarning, stacklevel=2)
            continue
        if _skip_for_deformable_body_owner(ctx, prim, path):
            continue

        curves = UsdGeom.BasisCurves(prim)
        # The proposal scopes curve deformables to linear basis curves; the
        # importer treats the points as a segment polyline, so a non-linear
        # (e.g. cubic) curve would be misinterpreted.
        if curves.GetTypeAttr().Get() != UsdGeom.Tokens.linear:
            warnings.warn(
                f"{path}: only linear BasisCurves import as cables; skipping non-linear curve.",
                NewtonWarning,
                stacklevel=2,
            )
            continue
        topo = _read_validated_curve_topology(curves, path)
        if topo is None:
            continue
        points, vertex_counts = topo
        closed = curves.GetWrapAttr().Get() == UsdGeom.Tokens.periodic
        normals, rest_shape_points, rest_normals = _read_cable_shape_arrays(curves, path, len(points), deformable_read)
        _warn_dropped_velocities(prim, path)
        _warn_geometry_authored_material_attrs(prim, path, "PhysicsCurvesDeformableMaterialAPI", deformable_read)
        _warn_geometry_authored_newton_curve_damping_attrs(prim, path)
        _warn_subset_material_bindings(prim, path)

        world_mat = get_prim_world_mat(prim, None, incoming_world_xform)
        # The current proposal authors structural stiffnesses (EA, kGA, EI, GJ); missing modes
        # derive from E, nu, and the physical curve thickness. Newton damping stays independently
        # optional per mode. Each resolved gain is divided by the joint-local dual rest length
        # after rod construction.
        cable_mat = usd._get_curve_deformable_material(prim, deformable_read)
        _warn_legacy_curve_material(path, cable_mat)
        joint_settings: _CableJointSettings | None = None
        fallback_radius = _cable_radius_from_material(cable_mat, linear_unit)
        vertex_counts_int = [int(count) for count in vertex_counts]
        authored_segment_count = sum(count if closed else max(0, count - 1) for count in vertex_counts_int)
        authored_thicknesses = _read_deformable_element_array(
            prim,
            "thicknesses",
            {
                "constant": 1,
                "curve": len(vertex_counts_int),
                "segment": authored_segment_count,
                "point": len(points),
            },
            deformable_read,
        )
        segment_thicknesses, point_thicknesses = _curve_thickness_samples(
            authored_thicknesses, vertex_counts_int, closed, 2.0 * fallback_radius
        )
        segment_radii = [0.5 * thickness for thickness in segment_thicknesses]
        point_radii = [0.5 * thickness for thickness in point_thicknesses]
        # Density precedence resolved here; total-mass/per-point overrides applied after add_rod.
        cable_density = _resolve_deformable_density(
            prim,
            None if cable_mat is None else cable_mat.get("density"),
            deformable_read,
            linear_unit,
            read_base_material=cable_mat is None,
        )
        resolved_cable_density = cable_density
        collision_enabled, approximated_from = _deformable_collision_enabled(prim, ctx.ignore_paths)
        _warn_collision_approximated(path, approximated_from)
        # The curve schema defines a solid circular section, whatever the builder default.
        # Segment masses are resolved from the stage by _apply_cable_masses below.
        cable_cfg = replace(
            builder.default_shape_cfg,
            **_resolve_cable_contact(ctx, prim),
            density=0.0,
            is_solid=True,
            has_shape_collision=collision_enabled,
            has_particle_collision=collision_enabled,
        )
        self_collision = _authored_cable_self_collision(ctx, prim)

        cable_joint_start = builder.joint_count
        cable_bodies: list[int] = []
        cable_joints: list[int] = []
        # vertex index -> [(segment body, body-local point)]
        cable_point_anchors: dict[int, list[tuple[int, wp.vec3]]] = {}
        # flat segment index -> (segment body, segment length)
        cable_segments: dict[int, tuple[int, float]] = {}
        cable_mass_runs: list[_CableMassRun] = []
        offset = 0
        flat_segment_index = 0
        for ci, vertex_count in enumerate(vertex_counts):
            n = int(vertex_count)
            start = offset
            local_pts = points[start : start + n]
            offset += n
            curve_segment_count = n if closed else max(0, n - 1)
            # add_rod needs >= 2 segments: >= 3 centerline points for an open curve, while a
            # periodic 2-point curve closes into 2 segments and is representable.
            min_points = 2 if closed else 3
            if n < min_points:
                warnings.warn(
                    f"{path}: curve {ci} has {n} points (need >= {min_points}); skipping that curve.",
                    NewtonWarning,
                    stacklevel=2,
                )
                flat_segment_index += curve_segment_count
                continue
            positions = _bake_world_points(local_pts, world_mat)
            # For a periodic curve the closing segment (v[-1] -> v[0]) is a real
            # segment: repeat the first point so Rod includes a body for it;
            # closed=True then adds the loop joint.
            if closed:
                positions = [*positions, positions[0]]
            num_seg = len(positions) - 1
            # A zero-length segment (duplicate consecutive points) can't be oriented or
            # sized; warn and skip just this curve rather than aborting the whole import.
            seg_lengths = [float(wp.length(positions[i + 1] - positions[i])) for i in range(num_seg)]
            if any(not math.isfinite(length) or length <= 1.0e-8 for length in seg_lengths):
                warnings.warn(
                    f"{path}: curve {ci} has non-finite points or duplicate consecutive points (zero-length segment); skipping that curve.",
                    NewtonWarning,
                    stacklevel=2,
                )
                flat_segment_index += curve_segment_count
                continue
            curve_path = path if len(vertex_counts) == 1 else f"{path}: curve {ci}"
            curve_normals = None if normals is None else normals[start : start + n]
            quaternions = _cable_frames_from_normals(
                positions, curve_normals, world_mat, curve_path, "normals", reject_curve=False
            )
            rest_positions, rest_quaternions, material_seg_lengths = _cable_rest_geometry(
                positions,
                None if rest_shape_points is None else rest_shape_points[start : start + n],
                curve_normals,
                None if rest_normals is None else rest_normals[start : start + n],
                world_mat,
                curve_path,
                closed=closed,
            )
            if material_seg_lengths is None:
                material_seg_lengths = seg_lengths
            label = path if len(vertex_counts) == 1 else f"{path}_curve{ci}"
            curve_radii = segment_radii[flat_segment_index : flat_segment_index + num_seg]
            curve_point_radii = point_radii[start : start + n]
            curve_joint_radii = [*curve_point_radii[1:], curve_point_radii[0]] if closed else curve_point_radii[1:-1]
            articulation_root = cable_articulation_roots.get(path) if len(vertex_counts) == 1 and not closed else None
            if articulation_root is not None and articulation_root.cable_point == n - 1:
                curve_joint_radii.reverse()
            rod = Rod(
                positions,
                quaternions=quaternions,
                rest_points=rest_positions,
                rest_quaternions=rest_quaternions,
                radius=curve_radii[0],
                closed=closed,
            )
            if joint_settings is None:
                joint_settings = _read_cable_joint_settings(ctx, prim)
                joint_settings.validate_binding(builder, path)
            if articulation_root is None:
                # One deformable object per USD prim is recorded below; a multi-curve prim spans
                # several add_rod calls, so per-call recording would split it.
                with builder._suppress_curve_object_recording():
                    bodies, joints = builder.add_rod(
                        rod=rod,
                        cfg=cable_cfg,
                        label=label,
                        wrap_in_articulation=True,
                    )
            else:
                articulation_root_joints: list[int] = []

                bodies, joints = builder._add_rod_graph(
                    node_positions=positions,
                    rest_node_positions=rest_positions,
                    rest_quaternions=rest_quaternions,
                    edges=[(index, index + 1) for index in range(num_seg)],
                    quaternions=quaternions,
                    radius=curve_radii[0],
                    cfg=cable_cfg,
                    stretch_stiffness=None,
                    stretch_damping=None,
                    shear_stiffness=None,
                    shear_damping=None,
                    bend_stiffness=None,
                    bend_damping=None,
                    twist_stiffness=None,
                    twist_damping=None,
                    label=label,
                    wrap_in_articulation=True,
                    junction_collision_filter=True,
                    color=None,
                    articulation_root_node=articulation_root.cable_point,
                    articulation_root_joint_factory=partial(
                        _add_cable_articulation_root_joint,
                        builder,
                        articulation_root,
                        articulation_root_joints,
                    ),
                )
                path_attachment_map[articulation_root.attachment_path] = articulation_root_joints
            point_sources = [[(path, start + i)] for i in range(n)]
            if closed:
                point_sources.append([(path, start)])
            _record_cable_visual_bind_poses(ctx, rod, bodies, point_sources)
            # A cable rooted on a rigid articulation keeps that articulation's flag instead.
            if self_collision is not None and (articulation_root is None or articulation_root.parent_body == -1):
                ctx.articulation_has_self_collision[builder.articulation_count - 1] = self_collision
            for body, segment_radius in zip(bodies, curve_radii, strict=True):
                _set_cable_body_radius(builder, body, segment_radius)
            _apply_local_rod_material_gains(
                builder,
                bodies,
                joints,
                material_seg_lengths,
                cable_mat,
                curve_radii,
                curve_joint_radii,
                linear_unit,
            )
            joint_settings.apply(ctx, bodies, joints, material_seg_lengths)
            cable_bodies.extend(bodies)
            cable_joints.extend(joints)
            cable_mass_runs.append(
                _CableMassRun(
                    curve_index=ci,
                    point_offset=start,
                    point_count=n,
                    segment_offset=flat_segment_index,
                    body_ids=tuple(bodies),
                    element_volumes=tuple(
                        math.pi * segment_radius**2 * segment_length
                        for segment_radius, segment_length in zip(curve_radii, material_seg_lengths, strict=True)
                    ),
                    closed=closed,
                )
            )

            for si, body in enumerate(bodies):
                seg_index = flat_segment_index + si
                cable_segments[seg_index] = (body, material_seg_lengths[si])

            for pi in range(n):
                point_index = start + pi
                anchors = cable_point_anchors.setdefault(point_index, [])
                if closed:
                    incident = ((pi - 1) % n, pi)
                elif pi == 0:
                    incident = (0,)
                elif pi == n - 1:
                    incident = (n - 2,)
                else:
                    incident = (pi - 1, pi)
                for si in incident:
                    z = -0.5 * material_seg_lengths[si] if si == pi else 0.5 * material_seg_lengths[si]
                    anchors.append((bodies[si], wp.vec3(0.0, 0.0, z)))

            flat_segment_index += curve_segment_count

        if cable_bodies and joint_settings is not None:
            authored_masses = _apply_cable_masses(
                builder,
                prim,
                cable_mass_runs,
                deformable_read,
                len(points),
                len(vertex_counts_int),
                authored_segment_count,
                resolved_cable_density,
            )
            path_cable_map[path] = (cable_bodies, cable_joints)
            # Include generated roots, as native recording does. The returned rod-joint list
            # excludes roots and can have gaps when the prim contains multiple curves.
            body_range = (cable_bodies[0], cable_bodies[-1] + 1)
            joint_range = (cable_joint_start, builder.joint_count)
            builder._record_curve_deformable_object(path, body_range, joint_range)
            path_cable_point_anchors[path] = cable_point_anchors
            path_cable_segments[path] = cable_segments
            path_cable_attrs[path] = {
                "material": joint_settings.material_metadata(cable_mat),
                "resolved_density": resolved_cable_density,
                "closed": closed,
            }
            if authored_thicknesses is not None or authored_masses is not None:
                path_cable_attrs[path]["simulation"] = {}
                if authored_thicknesses is not None:
                    path_cable_attrs[path]["simulation"]["thicknesses"] = {
                        "values": list(authored_thicknesses.values),
                        "element_type": authored_thicknesses.element_type,
                    }
                if authored_masses is not None:
                    path_cable_attrs[path]["simulation"]["masses"] = {
                        "values": list(authored_masses.values),
                        "element_type": authored_masses.element_type,
                        "legacy_implicit_type": authored_masses.legacy_implicit_type,
                    }
            if verbose:
                logger.info("Added cable %s with %s segments.", path, len(cable_bodies))
